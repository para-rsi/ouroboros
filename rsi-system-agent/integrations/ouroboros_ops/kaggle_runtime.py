"""Kaggle runtime helpers: resume ruler, account pools, judging, mounts, memory, and late reconciliation."""
import csv, json, math, re, time
from pathlib import Path
from ouroboros_harness.contracts import copy_artifact, stored_path
from integrations.ouroboros_ops import launch_memory
from integrations.ouroboros_ops._host import identifier, read_object
from integrations.ouroboros_ops.control_plane import gpu16_only, private_file
from integrations.ouroboros_ops.kaggle_bridge import KaggleBridge, PlatformRejected
from integrations.ouroboros_ops.kaggle_public_fetch import DEFAULT_KAGGLE_POOL_PATH, _entry_is_enabled, _entry_is_main_account, _load_private_pool_entries
from integrations.ouroboros_ops.kaggle_task import KaggleTask
from integrations.ouroboros_ops.public_asset import automatic_rules
from integrations.ouroboros_core import turn0_probe
from integrations.ouroboros_core.assets import AssetDelivery
from integrations.ouroboros_core.board import board_summary, publish_board, write_late_scores
from integrations.ouroboros_core.boundary import DISK4, disjoint, private_directory, private_directory_readonly, writer
from integrations.ouroboros_core.platform import Submissions, check_deployment_parity, kaggle_platform
from integrations.ouroboros_core.profile import MAIN_ACCOUNT_NAME, filter_greenfield_readonly
from integrations.ouroboros_core.progress import is_clean_greenfield_seed
_RULES_BAN = ("platform submission disabled", "do not attempt platform writes", "auto-submission is disabled", "禁止线上提交", "禁止平台提交", "禁用平台提交")
_attr = lambda o, n, d=None: d if o is None else (o.get(n, d) if isinstance(o, dict) else getattr(o, n, d))
_is_published_tree_next_path = lambda path: bool(path) and Path(path).name == "TREE_NEXT.md"
_frozen_seed_is_isolated = lambda st: is_clean_greenfield_seed(st["t0"]) or (st.get("evaluation_anchor") or {}).get("work_startpoint_isolated") is True
_pool_rules = lambda rules, accts: re.sub(r"\(test account `[^`]+`, daily cap", f"(authorized accounts `{' → '.join(accts)}`, daily cap", re.sub(r"Live Kaggle submissions use test account `[^`]+` only", f"Live Kaggle submissions use the authorized account order `{' → '.join(accts)}`", rules))
_resolve_type_c_require_baseline_sources = lambda tc, *, frozen_policy=None: bool(frozen_policy.get("type_c_require_baseline_sources", True)) if frozen_policy is not None else bool((tc if isinstance(tc, dict) else {}).get("require_baseline_sources", False))
def check_resume_ruler(run_dir, state_root):
    rd = run_dir.resolve(strict=True)
    priv = private_directory_readonly(state_root / identifier(rd.name))
    st, cfg = read_object(priv / "RUN.json", "frozen run state"), read_object(priv / "JUDGE.json", "frozen judge policy")
    if st.get("run_path") != str(rd):
        raise ValueError("resume state does not belong to requested run path")
    if cfg["task"] != "kaggle" or cfg["kaggle"]["type"] != "type_c":
        return True
    task = KaggleTask(**cfg["kaggle"])
    lock, doc = task.validation_lock(validate_private=private_directory_readonly)
    locked_sc, seed = task.locked_type_c_t0(doc), st["t0"]
    exp = None if _frozen_seed_is_isolated(st) else locked_sc
    if (inh := seed.get("inherited_delivery")):
        if seed["identity"]["sha256"] != inh["artifact_sha"] or seed["identity"]["entry_sha256"] != inh["entry_sha256"]:
            raise ValueError("resume_t0_ruler_mismatch: inherited artifact changed")
        exp = inh["dev_score"]
    if seed.get("dev_score") != exp or cfg.get("validation_lock_sha256") not in (None, lock.version):
        raise ValueError("resume_t0_ruler_mismatch")
    return locked_sc is not None and not _frozen_seed_is_isolated(st)
def _contract_forbids_platform_submission(task, *, profile=None, rules_path=None, rules_text=None):
    if _attr(task, "workspace_snapshot") is not None:
        return "workspace snapshot forbids platform submissions"
    if task is not None and (_attr(task, "platform_submissions_disabled", False) is True or _attr(task, "online_submit_allowed", None) is False or _attr(task, "enable_platform", None) is False):
        return str(_attr(task, "platform_submissions_disabled_reason", "") or "").strip() or "contract disables platform submissions"
    if isinstance(ps := profile.get("submission") if isinstance(profile, dict) else None, dict) and ps.get("platform_submissions_disabled") is True:
        return str(ps.get("platform_submissions_disabled_reason") or "profile disables platform submissions")
    txt = rules_text if rules_text is not None else (Path(rules_path).read_text("utf-8", errors="ignore") if rules_path and Path(rules_path).is_file() else "")
    return next((f"rules.md declares platform submission disabled ({p})" for p in _RULES_BAN if isinstance(txt, str) and p in txt.lower()), None)
def _resolve_verified_t0_lb(binding, *, isolated_clean_seed):
    if isolated_clean_seed or binding is None:
        return None
    t, sd = getattr(binding, "task", None), getattr(getattr(binding, "schema", None), "document", None)
    vals = [getattr(t, k, None) for k in ("verified_t0_lb", "t0_verified_lb", "baseline_public_lb")] + ([sd.get("t0_verified_lb"), sd.get("verified_t0_lb")] if isinstance(sd, dict) else [])
    return next((float(v) for v in vals if type(v) in (int, float) and math.isfinite(v)), None)
def _bind_submission_pool(task, profile, judge_config, ordered_accounts):
    pa = {str(k).strip().lower() for k in ((_attr(task, "account_policy") or {}).get("accounts") or {}) if str(k).strip()}
    if not ordered_accounts or not profile or profile.get("line") != "kaggle-live" or _attr(task, "type") != "direct_zip" or pa == {MAIN_ACCOUNT_NAME} or profile["startpoint"]["mode"] not in ("warm", "greenfield") or not profile["submission"]["effective_enabled"] or _contract_forbids_platform_submission(task, profile=profile) or not judge_config.get("accounts_file") or not judge_config.get("allowed_accounts") or set(ordered_accounts) <= set(judge_config["allowed_accounts"]):
        return None
    if (pool := _load_private_pool_entries(DEFAULT_KAGGLE_POOL_PATH)) is None:
        raise ValueError("Test submission requires a readable private Kaggle account pool")
    lm, comp = str(judge_config.get("locked_main_account") or MAIN_ACCOUNT_NAME).strip().lower(), _attr(task, "competition")
    elig = {ow: {"role": "test", "owner": ow, "token_file": e.get("token_file")} for e in pool if (ow := str(e.get("owner") or e.get("name") or "").strip().lower()) and _entry_is_enabled(e) and comp.lower() not in {str(c).lower() for c in (e.get("exclude_competitions") or ())} and not _entry_is_main_account(e, main_names={lm, MAIN_ACCOUNT_NAME})}
    if lm in ordered_accounts and lm in (judge_config.get("allowed_accounts") or ()) and lm in (profs := read_object(private_file(judge_config["accounts_file"]), "Kaggle account profiles")["accounts"]):
        elig[lm] = profs[lm]
    sel = {}
    for a in ordered_accounts:
        if a not in elig or not elig[a].get("token_file"):
            raise ValueError(f"kaggle_account_not_allowed:{a}")
        private_file(elig[a]["token_file"])
        sel[a] = elig[a]
    judge_config["allowed_accounts"] = list(sel)
    return sel
def _apply_account_order_to_task_dict(task_dict, ordered_accounts, *, judge_config=None, allow_main_account_explicit_ack=False, account_profiles=None):
    if not ordered_accounts:
        return task_dict
    ap = dict(task_dict.get("account_policy") or {})
    amap, lm = {str(k).lower(): v for k, v in dict(ap.get("accounts") or {}).items()}, str((judge_config or {}).get("locked_main_account") or "zhitaoz").strip().lower()
    amap.setdefault(lm, "main")
    aset = {str(a).strip().lower() for a in acfg if str(a).strip()} if isinstance(acfg := (judge_config or {}).get("allowed_accounts"), (list, tuple, set, frozenset)) else None
    profs = account_profiles if account_profiles is not None else ({str(k).strip().lower(): (v if isinstance(v, dict) else {}) for k, v in (read_object(Path(judge_config["accounts_file"]), "Kaggle account profiles").get("accounts") or {}).items()} if isinstance(judge_config, dict) and judge_config.get("accounts_file") and Path(judge_config["accounts_file"]).is_file() else None)
    if not isinstance(allow_main_account_explicit_ack, bool):
        raise ValueError("allow_main_account_explicit_ack must be a boolean")
    for raw_a in ordered_accounts:
        a = str(raw_a).strip().lower()
        if (aset is not None and a not in aset) or (profs is not None and profs.get(a) is None and a != lm):
            raise ValueError(f"kaggle_account_not_allowed:{a}")
        e = profs.get(a) if profs is not None else None
        ow = next((e[k].strip().lower() for k in ("owner", "username", "kaggle_username", "account") if isinstance(e, dict) and isinstance(e.get(k), str) and e[k].strip()), a)
        if a == lm or ow == lm or (isinstance(e, dict) and str(e.get("role") or "").strip().lower() == "main"):
            amap[a] = "main"
            if allow_main_account_explicit_ack is not True:
                raise ValueError(f"main_account_requires_explicit_ack: {a!r}")
        else:
            amap.setdefault(a, "test")
    return {**task_dict, "account_policy": {**ap, "accounts": amap, "selected_account": str(ordered_accounts[0]).strip().lower()}}
def judge_job(private, cid, stage):
    gpu16_only()
    private_directory(private)
    row, cfg = read_object(private / "host/eval" / f"{identifier(cid)}.json", "eval job"), read_object(private / "JUDGE.json", "judge job policy")
    art = stored_path(private / "host", cid, row["identity"])
    if cfg.get("task") != "kaggle":
        raise ValueError(f"unsupported judge_job task: {cfg.get('task')!r}")
    task = KaggleTask(**cfg["kaggle"])
    binding = task.binding(validate_private=private_directory)
    if task.type == "type_c" and cfg.get("validation_lock_sha256") != binding.lock.version:
        raise ValueError("Type C validation lock differs from frozen launch")
    if stage == "score":
        if task.type == "direct_zip":
            res = binding.score_direct_zip(art, row["identity"].get("entry"))
        else:
            oof_p = private / "host" / row["oof"] if row.get("oof") else None
            tp_p = private / "host" / row["test_pred"] if row.get("test_pred") else None
            ev = binding.evaluator().measure(art, None, row["identity"]["entry"], "target", oof_path=oof_p, test_pred_path=tp_p)
            res = {"dev_score": ev.target, "proxy_score": ev.proxy}
            if oof_p is not None:
                try:
                    res["sample_count"] = binding.schema.check(oof_p, development=True)
                except ValueError:
                    pass
    elif task.type == "direct_zip":
        res = binding.validate_direct_zip_delivery(art, row["identity"].get("entry"))
    elif task.type == "csv":
        try:
            binding.schema.check(private / "host" / row["test_pred"], development=False, submission=True)
        except (ValueError, OSError, csv.Error, UnicodeDecodeError):
            raise PlatformRejected("csv_schema_invalid", public_detail="csv_schema_invalid") from None
        res = {"delivery_ready": True, "csv_schema_passed": True}
    else:
        check_deployment_parity(binding)
        lp = read_object(private / "LAUNCH_POLICY.json", "launch policy") if (private / "LAUNCH_POLICY.json").is_file() else None
        lp_assets = (lp.get("assets") if isinstance(lp.get("assets"), dict) else (read_object(Path(lp["asset_policy"]["asset_policy_path"]), "asset policy") if isinstance(lp.get("asset_policy"), dict) and lp["asset_policy"].get("asset_policy_path") else {})) if lp else {}
        deliv = AssetDelivery(Path((rs := read_object(private / "RUN.json", "run state"))["run_path"]), private, automatic_rules(lp_assets), rs["research_end"], create=False) if (lp and lp.get("mode") == "live" and lp.get("line") in ("kaggle", "kaggle-live") and lp.get("asset_policy", {}).get("automatic") is True) else None
        prep = kaggle_platform(private, cfg["platform"], asset_delivery=deliv).stage({"id": cid, "artifact_path": str(art), "artifact_sha": row["identity"]["sha256"], "account": task.accounts.selected_account, "filename": task.submission_filename, "competition": task.competition, "require_baseline_sources": _resolve_type_c_require_baseline_sources(task.type_c, frozen_policy=lp)}, binding)
        res = {"delivery_ready": True, "type_c_static_and_staged_smoke": True, **prep["smoke_checks"]}
    print(json.dumps(res, allow_nan=False))
def _resolve_kaggle_readonly_mounts(raw_readonly, sp_ctrl, *, frozen_policy_doc=None, explicit_memory=False):
    src = dict(raw_readonly or {})
    if sp_ctrl.get("mode") == "resume" and isinstance(frozen_policy_doc, dict) and isinstance(frozen_policy_doc.get("readonly_mounts"), dict):
        kept = {str(k): str(v) for k, v in frozen_policy_doc["readonly_mounts"].items()}
        return kept, [str(k) for k in src if str(k) not in kept]
    return filter_greenfield_readonly(src, public_data_allowlist=sp_ctrl.get("public_data_allowlist")) if (sp_ctrl.get("mode") in ("warm", "greenfield") and (explicit_memory or sp_ctrl.get("isolate_cache"))) else (src, [])
def _enforce_kaggle_greenfield_seed(sp_ctrl, binding, *, warnings=None, existing=None):
    if existing is not None and _frozen_seed_is_isolated(existing):
        return Path(existing["baseline_source"]), True
    mode, raw = sp_ctrl.get("mode"), sp_ctrl.get("startpoint_path")
    if raw:
        if (rp := Path(raw)).is_symlink():
            raise ValueError(f"kaggle_greenfield_symlink_startpoint_forbidden: {raw}")
        sp = rp.resolve(strict=True)
        if mode == "greenfield" and binding is not None and (sp == binding.t0.resolve() or sp.is_relative_to(binding.t0.resolve()) or sp.is_relative_to(binding.root.resolve())):
            raise ValueError("kaggle_greenfield_startpoint_inside_hot_t0")
        return sp, mode == "greenfield" and binding is not None
    if mode == "greenfield":
        raise ValueError("kaggle_greenfield_missing_independent_clean_seed")
    return (binding.t0 if binding is not None else None), False
def _validate_public_mount_paths(inputs, run, private, *, box=None):
    mounts = {}
    for tgt, src in inputs.items():
        identifier(tgt)
        p = Path(src).resolve(strict=True)
        run is not None and private is not None and disjoint(run, private, p)
        if not p.is_relative_to(DISK4) or p == DISK4 or ({"grader", "truth", "private", "host", "kaggle-outbox"} & set(p.parts)) or (box is not None and box.read(("test", "-e", str(p))).returncode):
            raise ValueError("invalid, private, or inaccessible Kaggle public mount path")
        mounts["/inputs/" + tgt] = p
    return mounts
public_mounts = lambda inputs, run, private, box: _validate_public_mount_paths(inputs, run, private, box=box)
def _kaggle_runtime_mounts(task, public):
    sec = getattr(task, "type_c", None) or getattr(task, "direct_zip", None) or {}
    if (spec := sec.get("turn0")) is None:
        return {}, None
    if not isinstance(spec, dict):
        raise ValueError("Task turn0 must be a mapping")
    aliases = turn0_probe.runtime_aliases(spec, public)
    return aliases, turn0_probe.probe_plan(sec, {**public, **aliases})
def seed_work(source, work):
    tgt = work / ("candidate" if source.is_dir() else source.name)
    copy_artifact(source, tgt)
    [p.chmod(p.stat().st_mode | 0o200) for p in (tgt, *tgt.rglob("*"))]
    return tgt.name
def platform_consumer_join_timeout(bridge, *, now=None):
    if bridge is None:
        return 30.0
    ts, ad = (time.time() if now is None else float(now)), getattr(bridge, "active_op_deadline", None)
    if type(ad) in (int, float) and math.isfinite(ad):
        return max(60.0, max(0.0, float(ad) - ts) + 30.0)
    tt, pl = getattr(getattr(bridge, "task", None), "type", None), getattr(bridge, "platform", None)
    lim = float(getattr(pl, "direct_zip_submit_timeout", 300.0)) if tt == "direct_zip" else (max(float(getattr(pl, "create_dataset_timeout", 900.0)), float(getattr(pl, "push_kernel_timeout", 180.0)), float(getattr(pl, "csv_submit_timeout", 120.0))) if tt == "type_c" else float(getattr(pl, "csv_submit_timeout", 120.0)))
    return max(60.0, lim + 30.0)
def reconcile_platform(run_id, args):
    gpu16_only()
    priv = private_directory(args.state_root / identifier(run_id))
    with writer(priv):
        st, cfg, lp = read_object(priv / "RUN.json", "thin run"), read_object(priv / "JUDGE.json", "judge policy"), read_object(priv / "LAUNCH_POLICY.json", "launch policy")
        if st["phase"] != "sealed" or not st.get("writer_exited_at") or st.get("box_stopped") is not True or cfg["task"] != "kaggle" or not lp.get("platform"):
            raise ValueError("late platform reconciliation requires a stopped, sealed Kaggle platform run")
        rtask = KaggleTask(**cfg["kaggle"])
        if (ban := _contract_forbids_platform_submission(rtask)) is not None:
            raise ValueError(f"platform_submissions_disabled_by_contract: {ban}")
        binding, spol = rtask.binding(validate_private=private_directory, reconcile_only=True), (lp.get("submission") if isinstance(lp.get("submission"), dict) else {})
        lp_ack = spol["allow_main_account_explicit_ack"] if "allow_main_account_explicit_ack" in spol else cfg["platform"].get("allow_main_account_explicit_ack", False)
        if not isinstance(lp_ack, bool):
            raise ValueError("allow_main_account_explicit_ack must be a boolean")
        ack = (getattr(args, "allow_main_account_explicit_ack", False) is True) or (lp_ack is True)
        plat, raccts = kaggle_platform(priv, cfg["platform"], allow_main_account_explicit_ack=ack), list(spol.get("accounts") or [binding.task.accounts.selected_account])
        [plat.resolved_owner(ac) for ac in raccts]
        bridge = KaggleBridge(priv, binding, plat, approvals=cfg["platform"].get("approvals"), account_state=private_directory(args.state_root / "_kaggle-accounts"), allow_test_account_final=bool(cfg["platform"].get("allow_test_account_final", False)), allow_main_account_explicit_ack=ack, research_end=st.get("research_end"), submission_end=st.get("submission_end"))
        def _pub():
            scores, s, now_r = bridge.public_results(), board_summary(priv / "BOARD_SUMMARY.json"), time.time()
            [s.pop(k, None) for k in ("schema", "summary")]
            ver = [{"candidate_id": cid, **r["public_lb_verified"]} for cid, r in scores.items() if r["public_lb_verified"]]
            pf = Submissions(priv, None, st["research_end"], st["submission_end"], bridge=bridge, account_order=raccts, allow_main_account_explicit_ack=ack, locked_main_account=str(cfg["platform"].get("locked_main_account") or "zhitaoz").strip().lower())
            s.update(heartbeat=now_r, reconciled_at=now_r, submissions=pf.status(), public_lb_pending={cid: r["public_lb_pending"] for cid, r in scores.items() if r["public_lb_pending"]}, public_lb_verified=max(ver, default=None, key=lambda r: st["direction"] * r["score"]))
            [publish_board(dst, s) for dst in (priv / "BOARD_SUMMARY.json", Path(st["run_path"]) / "BOARD_SUMMARY.json")]
            return s, scores
        if (rel_id := getattr(args, "release_pending_upload", None)):
            try:
                rel = bridge.release_pending_upload(rel_id)
            finally:
                summary, _ = _pub()
            return {**summary, "release_pending_upload": rel}
        bridge.reconcile_only()
        summary, scores = _pub()
        if args.tree_writeback and not _is_published_tree_next_path(args.tree_writeback):
            if "memory" in lp or (isinstance(sp := lp.get("startpoint"), dict) and sp.get("tree_writeback_enabled") is False):
                raise PermissionError("tree_writeback_forbidden_or_mismatched")
            write_late_scores(args.tree_writeback, run_id, scores, binding.task.metric)
        return summary
def _resolve_memory(args, binding):
    if not (getattr(args, "_profile", None) or {}).get("memory"):
        return launch_memory.Memory()
    if getattr(args, "solver_handoff", None) or getattr(args, "skill", None):
        raise ValueError("explicit memory cannot also supply legacy handoff or skills")
    mem = launch_memory.restore(args, read_object(Path(args.state_root) / args.run_dir.name / "LAUNCH_POLICY.json", "launch policy")) if args.resume else launch_memory.resolve(args, binding, lambda *_: None)
    args._memory_summary, args._memory_cli = mem.summary, (mem.handoff or {}).get("cli")
    return mem
def _memory_mounts(memory, existing, run=None, private=None, docker=None):
    extra = _validate_public_mount_paths({k.removeprefix("/inputs/"): str(v) for k, v in memory.mounts.items()}, run, private, box=docker)
    for dst in list(extra):
        if isinstance(existing, dict) and existing.get(dst) == extra[dst]:
            del extra[dst]
        elif any(Path(k).is_relative_to(dst) or Path(dst).is_relative_to(k) for k in existing):
            raise ValueError("memory mount collision: " + dst)
    return extra
