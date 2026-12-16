#!/usr/bin/env python3
"""Run the Gen 2 Docker Pi arm with GPU16-only judging and platform state."""
import argparse, json, math, os, shutil, signal, subprocess, sys, tempfile, threading, time
from contextlib import ExitStack, suppress
from pathlib import Path
from threading import Event
from uuid import uuid4
REPO = Path(__file__).resolve().parents[1]
RUNNER_CAPABILITIES = {"schema": "ouroboros-runner-capabilities/v1", "memory_v2": True, "memory_context": True, "pool_routing": True, "context_reset": True, "dynamic_gpu_borrow": True, "dynamic_gpu_borrow_concurrency": True}
sys.path[:0] = [str(REPO), str(REPO / "integrations")]
from ouroboros_harness.host_handoff import SITES
from integrations.ouroboros_ops import board_contract as _bc, control_plane as _cp, kaggle_runtime as _kr, kaggle_task as _kt, launch_memory, public_asset as _pa, research_tools as _rt, run_policy as _rp, run_preflight as _rpf, run_routing as _rr, workspace_restore
from integrations.ouroboros_ops._host import read_object, write_object
from integrations.ouroboros_ops.kaggle_bridge import KaggleBridge, PlatformRejected
from integrations.ouroboros_ops.kaggle_task import KaggleTask
from integrations.ouroboros_core import __version__ as GEN2_THIN_VERSION, _gpu, advisor as _adv, assets as _as, batch_llm as _bl, boundary as _bd, box as _bx, context as _cx, deep_research as _dr, egress_gate as _eg, eval_queue as _eq, executor as _ex, gpu_runner as _gr, inbox as _ib, model_relay as _mr, platform as _pl, profile as _pf, progress as _pg, quota_routing as _qr, runner as _rn, service as _sv, snapshot as _sn, telemetry_export as _te
from integrations.ouroboros_ops.kaggle_runtime import *  # noqa: F401,F403
from integrations.ouroboros_ops.run_routing import *  # noqa: F401,F403
from integrations.ouroboros_ops.run_policy import *  # noqa: F401,F403
from integrations.ouroboros_ops.run_preflight import *  # noqa: F401,F403
_resolve_type_c_require_baseline_sources, _validate_alt_worker_max_calls, _validate_gpu_borrow_max_concurrent_jobs, _compare_resume_launch_policy, _resolve_gpu_contract = _kr._resolve_type_c_require_baseline_sources, _rr._validate_alt_worker_max_calls, _rp._validate_gpu_borrow_max_concurrent_jobs, _rp._compare_resume_launch_policy, _rpf._resolve_gpu_contract
def _build_asset_visibility(bind, cfg, priv, plat, locked_main):
    if bind is None:
        return None
    acct = bind.task.accounts.selected_account
    pcfg = cfg.get("platform") if isinstance(cfg.get("platform"), dict) else {}
    reader = plat
    if reader is None and bind.task.type == "type_c" and bind.task.accounts.accounts.get(acct) == "test" and str(acct).strip().lower() != locked_main and all(pcfg.get(k) for k in ("platform_python", "accounts_file")):
        reader = _pl.kaggle_platform(priv, pcfg, allowed_accounts=[acct])
    if reader is None:
        return None
    return lambda account, kind, ref, timeout: bool(reader.call("visibility", {"competition": bind.task.competition, "account": account, "kind": kind, "ref": ref}, timeout=timeout).get("visible"))
def run(args):
    _cp.gpu16_only()
    stop = Event()
    prev, armed = (signal.signal(signal.SIGTERM, lambda *_: stop.set()), True) if threading.current_thread() is threading.main_thread() else (None, False)
    try:
        return _run_impl(args, stop_event=stop)
    finally:
        if armed:
            with suppress(ValueError, OSError):
                signal.signal(signal.SIGTERM, prev)
def _run_impl(args, *, stop_event):
    gbm = str(getattr(args, "gpu_borrow_mode", "dedicated") or "dedicated")
    is_dyn = gbm == "cpu_dynamic_borrow"
    pre_gpu, pre_c = (False if is_dyn else bool(args.gpu or args.task == "kaggle" or (args.gpus or 0) > 1 or args.gpu_indices)), _resolve_gpu_contract(None, args)
    if args.task == "kaggle" and getattr(args, "kaggle_contract", None):
        tk = KaggleTask(**_kt.load_contract(_cp.private_file(args.kaggle_contract)))
        _rp._require_live_network(args, tk)
        pre_c = _resolve_gpu_contract(tk.gpu_contract, args)
    run_p, work, priv = _bd.run_paths(args.run_dir, args.state_root)
    ledger, img = _gpu.GpuLedger(), args.image or _bx.IMAGE_PROFILES[args.image_profile]
    args.worker = _rpf.resolve_worker(args.worker, contract=pre_c, gpu=pre_gpu, ledger=ledger)
    docker = _bx.Docker(img, ssh=() if args.worker == "gpu16" else SITES[args.worker].ssh, python_env=args.python_env, image_profile=args.image_profile)
    ledger.host, ledger.run_id, ledger.probe_fn = args.worker, run_p.name, (lambda _h=None: docker.gpu_inventory())
    img_id = _rpf.verify_worker_image(docker, read_object(args.image_manifest, "image manifest") if args.image_manifest else None, worker=args.worker)
    _rpf._validate_workspace_shared_disk(run_p, worker=args.worker, gpu_borrow_mode=gbm)
    with _bd.writer(priv), ExitStack() as stack:
        sp = priv / "RUN.json"
        ex = read_object(sp, "thin run") if sp.exists() else None
        if bool(ex) != args.resume or (ex and (ex.get("phase") == "sealed" or ex["run_path"] != str(run_p) or ex["host"] != args.worker or ex["image_id"] != img_id)):
            raise ValueError("run ID cannot be resumed or ownership/image differs")
        (priv / "host").mkdir(mode=0o700, exist_ok=True)
        t_start = time.time()
        cfg, mounts, source, entry, direction, ruler, res_end, sub_end, rules, bcfg, bind = _rpf.setup(args, run_p, priv, docker, existing=ex)
        mem = _kr._resolve_memory(args, bind)
        source = mem.champion or source
        if ex:
            res_end, sub_end = ex["research_end"], ex["submission_end"]
            if json.loads(json.dumps(cfg)) != json.loads(json.dumps(read_object(priv / "JUDGE.json", "judge policy"))):
                raise ValueError("resume judge policy differs from frozen launch")
        elif (run_p.exists() and any(c.name != "_host_snapshot" for c in run_p.iterdir())) or time.time() >= res_end:
            raise ValueError("run output exists or research deadline passed")
        bcfg = _rp._apply_profile_budget_caps(bcfg, args)
        model = bcfg["pricing"]
        sm, sth, emods, sexts = resolve_subagent_config(args, bcfg)
        vis = resolve_vision(args, model, bind, subagent_model=sm)
        if sm or (vis and model.get("image_tokens_upper", 0) <= 0):
            model = {**model, "image_tokens_upper": 2048} if (vis and model.get("image_tokens_upper", 0) <= 0) else model
            bcfg = {**bcfg, "pricing": model, **({"subagent_model": sm} if sm else {})}
        sroute, ctrls = resolve_subagent_upstream(args, bcfg, primary_model=model["model"], subagent_model=sm, run_id=run_p.name), resolve_launch_controls(args, binding=bind)
        arules, sp_ctrl, nr_ctrl, sub_ctrl, ws = ctrls["automatic_asset_rules"], ctrls["startpoint"], ctrls["network_research"], ctrls["submission"], None
        if arules is not None and (bind is None or not _gr.is_shared_disk_path(run_p)):
            raise ValueError("automatic assets require live Kaggle run on shared disk4")
        if bind is not None:
            args._gpu_borrow_exclude = bind.task.gpu_borrow_exclude
            if bind.task.workspace_snapshot is not None:
                args._workspace_snapshot, ws = bind.task.workspace_snapshot, (workspace_restore.resolve(args, bind.task, ctrls) if not ex else None)
            _kr._enforce_kaggle_greenfield_seed(sp_ctrl, bind)
        aw_warns = []
        if (aw_route := resolve_alt_worker_route(ctrls, run_id=run_p.name, warnings=aw_warns)) is not None:
            _rr._validate_alt_worker_model_disjoint(aw_route, primary_model=model.get("model"), subagent_model=sm)
        flags, bcfg = extract_launch_feature_flags(args, ctrls, task=bind.task if bind else None, rules_text=rules, has_target=bool(bind), alt_worker_route=aw_route), prepare_hybrid_budget_config(bcfg, sroute, alt_worker_route=aw_route)
        flp = read_object(priv / "LAUNCH_POLICY.json", "frozen launch policy") if args.resume else None
        sk = resolve_skills_and_extensions(args, frozen_lp=flp, memory_skills=mem.skills, public_research_allowed=bool(ctrls.get("public_research_allowed")), subagent_extensions=sexts, alt_worker_route=aw_route, disk4=_rr.DISK4)
        if args.resume:
            _rp._apply_resume_gpu_borrow_share_scope(args, flp)
            _compare_resume_launch_policy(flp, build_launch_policy(args, resolved_vision=vis, resolved_skills=sk.resolved_skills, subagent_model=sm, subagent_thinking=sth, extensions=sk.ext_container_paths, subagent_route=sroute, controls=ctrls))
        if not ex:
            work.mkdir(mode=0o700, parents=True)
            sdir = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=priv))) if ws else work
            seed = seed_work(source, sdir)
            write_object(priv / "JUDGE.json", cfg)
        drv = _rr._director(args, run_p)
        staged = (*sk.all_ext_sources, drv) if drv else sk.all_ext_sources
        edir, exts = stage_extensions(staged, run_p)
        exts, ehash = (exts[:-1] if drv else exts), _ex.pi_extensions_sha256(staged)
        pol = frozen_policy(args, priv, resume=args.resume, resolved_vision=vis, resolved_skills=sk.resolved_skills, subagent_model=sm, subagent_thinking=sth, extensions=exts, subagent_route=sroute, controls=ctrls)
        pub = run_p / "public-config"
        (pub / "inbox").mkdir(mode=0o755, parents=True, exist_ok=True)
        sdir_sk, cskills = stage_skills(sk.resolved_skills, run_p)
        pn_mounts, has_pn = ({}, False) if mem.summary else _rr.resolve_prior_notes_mount(args.tree)
        if has_pn:
            (pub / "prior-notes").mkdir(mode=0o755, exist_ok=True)
        mounts.update({"/inputs/gen2": pub, "/inputs/gen2/inbox": _ib.ensure_inbox_dir(run_p), **pn_mounts, **sk.prior_art_mounts, **({"/inputs/skills": sdir_sk} if sdir_sk else {}), **({"/inputs/pi-extensions": edir} if edir else {})})
        if flags["has_dr"]:
            (pub / "dr").mkdir(mode=0o755, exist_ok=True)
            mounts["/inputs/gen2/dr"] = _dr.ensure_dr_dir(run_p)
        pi = _rr._build_pi(args, model, resolved_vision=vis, subagent_model=sm, subagent_thinking=sth, subagent_route=sroute, alt_worker_route=aw_route, extra_models=emods, skills=cskills, extensions=exts)
        has_tree, has_brief = bool(sp_ctrl["tree_enabled"] and args.tree and ((mem.summary and ex) or Path(args.tree).is_file())), bool(args.dev_brief and mem.summary and ex and (pub / "DEV_BRIEF.md").is_file())
        not ex and _kr._memory_mounts(mem, mounts, run_p, priv, docker)
        with (mem.freeze_lock() if not ex else ExitStack()):
            if args.dev_brief and not (mem.summary and ex) and (vb := _pf.validate_dev_brief_next_path(args.dev_brief)) and Path(vb).is_file():
                not ex and not mem.summary and launch_memory.validate_u_local_artifact_path(Path(vb), part="brief")
                if not (pub / "DEV_BRIEF.md").exists():
                    shutil.copy2(vb, pub / "DEV_BRIEF.md")
                    (pub / "DEV_BRIEF.md").chmod(0o444)
                has_brief = True
            mounts.update(mem.frozen_mounts(run_p, resume=bool(ex)))
            if not ex:
                if has_tree:
                    not mem.summary and launch_memory.validate_u_local_artifact_path(Path(args.tree), part="tree")
                    shutil.copy2(args.tree, pub / "TREE.md")
                    (pub / "TREE.md").chmod(0o444)
                mem.stage(pub)
        gb_idle, gb_conc = bool(getattr(args, "gpu_borrow_allow_idle_serving", False)), _validate_gpu_borrow_max_concurrent_jobs(getattr(args, "gpu_borrow_max_concurrent_jobs", 1))
        ppol = _rp._build_platform_policy(has_platform=flags["has_platform"], task=bind.task if bind else None, account_order=list(sub_ctrl["accounts"]) if flags["has_platform"] else [], allow_test_account_final=bool((cfg.get("platform") or {}).get("allow_test_account_final")), allow_main_account_explicit_ack=bool(sub_ctrl.get("allow_main_account_explicit_ack")), research_end=res_end, submission_end=sub_end)
        not ex and pi.configure(pub, render_opening_from_controls(args, ctrls, flags, sk, task=bind.task if bind else None, rules=rules, deadline=res_end, has_tree=has_tree, has_prior_notes=has_pn, artifact=seed, entry=entry, has_dev_brief=has_brief, subagent_model=sm, platform_policy=ppol, restored=bool(ws), started_at=t_start, gpu_borrow_mode=gbm, gpu_borrow_allow_idle_serving=gb_idle, gpu_borrow_max_concurrent_jobs=gb_conc) + mem.opening(), write_gm_memo=False, goal_text=sk.goal_text)
        sess, socks, smeta = (ex["session_id"] if ex else str(uuid4())), Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="gen2-thin-", dir="/tmp"))), (json.loads(os.environ["GEN2_FROZEN_SNAPSHOT_META"]) if os.environ.get("GEN2_FROZEN_SNAPSHOT_META") else None)
        cdl, mcs = args.competition_deadline_utc or (bind.task.submission_deadline if bind else None), int(getattr(args, "max_concurrent_subagents", _pf.DEFAULT_MAX_CONCURRENT_SUBAGENTS) or _pf.DEFAULT_MAX_CONCURRENT_SUBAGENTS)
        write_object(run_p / "RUN_MANIFEST.json", {"schema": "gen2-run-manifest-v1", "run_id": run_p.name, "task": args.task, "competition": bind.task.competition if bind else args.task, "mode": args.mode, "worker": args.worker, "image": img, "image_id": img_id, "model": model["model"], "thinking_level": args.thinking, "subagent_model": sm, "subagent_thinking": sth, "max_concurrent_subagents": mcs, "allowed_models": list(pi.configured_models()), "extensions": list(exts), "gen2_thin_version": GEN2_THIN_VERSION, "early_finish": args.early_finish, "quota_limit": args.quota_limit, "pi_extensions_sha256": ehash, "skills": list(cskills), "skills_v2": sk.using_skills_v2, "has_tree": has_tree, "has_dev_brief": has_brief, **flags, "asset_policy": {"enabled": pol["asset_policy"]["enabled"]}, "startpoint_mode": sp_ctrl["mode"], "purity_tag": sp_ctrl["purity_tag"], "submission_accounts": list(sub_ctrl["accounts"]) if sub_ctrl["effective_enabled"] else [], "gpus": args.gpus, "gpu_borrow_mode": gbm, "competition_deadline_utc": cdl, "host_snapshot": smeta, "created_at": round(time.time(), 3)})
        href = {"host": None}
        evals = _eq.EvalQueue(priv / "host", work, ruler, res_end, [(st, lim, lambda r, _, st=st: [sys.executable, "-B", str(Path(__file__)), "--judge-job", str(priv), r["id"], st]) for st, lim in (("score", args.score_timeout), ("delivery", args.delivery_timeout))], concurrency=args.eval_concurrency, telemetry_config={"expose_val_residuals": bool(bind.task.expose_val_residuals) if bind else False, "full_test_samples": bind.task.full_test_samples if bind else None, "full_test_scale": bind.task.full_test_scale if bind else None, "inference_budget_sec": bind.task.inference_budget_sec if bind else None, "allowed_metrics": _kt.task_allowed_telemetry_metrics(bind.task) if bind else (), "allowed_salts": _kt.task_allowed_telemetry_salts(bind) if bind else (), "vram_sampler": lambda: None if not (href["host"] and href["host"].lease) else ((lambda s: (s.get("used_mib"), s.get("total_mib")) if s else None)(docker.lease_gpu_stats(href["host"].lease)))}, submission_end=sub_end, eval_intake_margin=args.eval_intake_margin, companion_stage_seconds=900 if bind and bind.task.type == "type_c" else 0)
        stack.callback(evals.close)
        iso = bool(getattr(args, "_isolated_clean_seed", False))
        t0_lb, t0_dev, anc = _kr._resolve_verified_t0_lb(bind, isolated_clean_seed=iso), (None if iso else (bind.t0_dev_score if bind else None)), ({"anchor_kind": "frozen_t0_reference", "t0_source_path": str(bind.t0.resolve()), "t0_entry": bind.task.t0_entry, "t0_dev_score": bind.t0_dev_score, "t0_verified_lb": _kr._resolve_verified_t0_lb(bind, isolated_clean_seed=iso), "work_startpoint_isolated": iso} if bind else None)
        if not ex:
            t0 = evals.artifacts.capture(sdir, {"artifact": seed, "entry": entry}, ruler, float("inf"))
            t0.update(dev_score=t0_dev, delivery={"baseline": "clean_greenfield_skeleton" if iso else "frozen_t0", "prior_delivery": False}, artifact_role="clean_greenfield_seed" if iso else "frozen_t0_baseline", is_clean_greenfield_seed=iso)
            if mem.champion:
                launch_memory.bind_champion(t0, mem.summary["delivery"])
                t0_lb = t0["verified_lb"]
            t0.update(**({"verified_lb": t0_lb} if t0_lb is not None else {}), **({"evaluation_anchor": anc} if anc is not None else {}))
            write_object(sp, dict(**({"scratch": str(workspace_restore.restore(ws, run_p, docker, img_id))} if ws else {}), run_id=run_p.name, run_path=str(run_p), host=args.worker, image_id=img_id, session_id=sess, research_end=res_end, submission_end=sub_end, direction=direction, box_stopped=True, phase="starting", t0=t0, evaluation_anchor=anc, baseline_source=str(source.resolve()), gen2_thin_version=GEN2_THIN_VERSION, early_finish=args.early_finish, quota_limit=args.quota_limit, pi_extensions_sha256=ehash, competition_deadline_utc=cdl, host_snapshot=smeta))
        else:
            t0 = {**ex["t0"], **({"evaluation_anchor": anc, "is_clean_greenfield_seed": iso} if anc is not None else {})}
            t0["dev_score"], t0["verified_lb"] = (t0.get("dev_score") if t0.get("dev_score") is not None else t0_dev), (t0.get("verified_lb") if t0.get("verified_lb") is not None else t0_lb)
        bridge, plat, adel = None, None, (_as.AssetDelivery(run_p, priv, arules, res_end) if arules is not None else None)
        oaccts, amack, lmain, atf = (list(sub_ctrl["accounts"]) if sub_ctrl["effective_enabled"] else []), bool(sub_ctrl.get("allow_main_account_explicit_ack")), str((cfg.get("platform") or {}).get("locked_main_account") or "zhitaoz").strip().lower(), False
        if bind and sub_ctrl["effective_enabled"]:
            plat = _pl.kaggle_platform(priv, cfg["platform"], allow_main_account_explicit_ack=amack, asset_delivery=adel)
            [(plat.resolved_owner(ac), plat.preflight(ac)) for ac in (oaccts or [bind.task.accounts.selected_account])]
            atf, bridge = bool(cfg["platform"].get("allow_test_account_final", False)), KaggleBridge(priv, bind, plat, approvals=cfg["platform"].get("approvals"), account_state=_bd.private_directory(args.state_root / "_kaggle-accounts"), allow_test_account_final=bool(cfg["platform"].get("allow_test_account_final", False)), allow_main_account_explicit_ack=amack, research_end=res_end, submission_end=sub_end)
        subs, (aw_sp, aw_tok) = _pl.Submissions(priv, evals, res_end, sub_end, bridge=bridge, fixture=args.dry_run, tree=ctrls["effective_tree_writeback"], run_dir=run_p, platform_policy=ppol, account_order=oaccts or None, allow_main_account_explicit_ack=amack, locked_main_account=lmain), (_rr._load_or_create_alt_worker_state(priv) if aw_route is not None else (None, None))
        budget, transp, subsc, fb, mgw = _rr.budget_route(args, run_p.name, res_end, bcfg, fixture=None, subagent_route=sroute, alt_worker_route=aw_route, alt_worker_token=aw_tok, alt_worker_state_path=aw_sp, alt_worker_audit_logs=(priv / "advisor-audit.jsonl", priv / "model-relay.jsonl"), warnings=aw_warns)
        asset_pol = pol["assets"]
        av_vis = _build_asset_visibility(bind, cfg, priv, plat, lmain) if adel is not None else None
        av = _pa.PublicAssetVerifier(asset_pol, arules, competition=bind.task.competition, mounts=mounts, approved_sources=(bind.task.type_c or {}).get("approved_sources"), account=bind.task.accounts.selected_account, visibility=av_vis, python=Path(bind.task.env_root) / "bin/python", forbid_patterns=(bind.task.type_c or {}).get("forbid_patterns") or ()) if adel is not None else None
        ralog, pcfg = priv / "research-audit.jsonl", cfg.get("platform") if isinstance(cfg.get("platform"), dict) else {}
        rext = getattr(args, "_relay_pool_extras", None) or {}
        adv_cfg = ctrls.get("alt_worker") or {}
        wf = _rt.WebFetch(max_bytes=int((nr_ctrl.get("fetch") or {}).get("max_bytes", 2097152)), timeout=float((nr_ctrl.get("fetch") or {}).get("timeout_sec", 25.0)), audit_log=ralog, kaggle_pool_path=_kr.DEFAULT_KAGGLE_POOL_PATH if args.mode == "live" else None, kaggle_accounts_file=pcfg.get("accounts_file") if args.mode == "live" else None, kaggle_main_accounts={lmain} if args.mode == "live" else None) if flags["has_fetch"] else None
        drm = _dr.DeepResearchManager(run_p, priv, live=args.mode == "live", web_research_bin=args.web_research_bin, max_per_run=nr_ctrl["l3_dr"]["max_per_run"], max_per_day=nr_ctrl["l3_dr"]["max_per_day"], default_provider=nr_ctrl["l3_dr"]["default_provider"], allowed_providers=nr_ctrl["l3_dr"]["allowed_providers"], allow_follow_up=nr_ctrl["l3_dr"]["allow_follow_up"], daily_ledger_path=args.state_root / "_dr-daily-ledger.json", gateway_health_url=nr_ctrl["l3_dr"]["health_url"], job_timeout_sec=nr_ctrl["l3_dr"]["timeout_sec"], research_end=res_end, min_remaining_sec=nr_ctrl["l3_dr"]["min_remaining_sec"], search_env_file=nr_ctrl["l1_search"].get("search_env_file"), quota_cache=rext.get("quota_cache"), gptr_min_remaining_total_credits=int(adv_cfg.get("min_remaining_total_credits", _pf.DEFAULT_ALT_WORKER_MIN_CREDITS))) if flags["has_dr"] else _dr.DisabledDRAdapter(run_p, priv, reason="l3_dr_disabled_by_launch_policy")
        [stack.callback(obj.close) for obj in (av, wf, drm) if obj is not None]
        shared_aw_budget = rext.get("alt_worker_budget")
        if shared_aw_budget is None and flags.get("has_advisor"):
            shared_aw_budget = _adv.SharedCallBudget(
                max_calls_per_run=int(adv_cfg.get("max_calls_per_run") or _pf.DEFAULT_ALT_WORKER_MAX_CALLS),
                max_concurrent_calls=int(adv_cfg.get("max_concurrent_calls") or _pf.DEFAULT_ALT_WORKER_MAX_CONCURRENT),
                state_path=aw_sp or (priv / "alt-worker-state.json"),
                audit_logs=(priv / "advisor-audit.jsonl",),
                quota_cache=rext.get("quota_cache"),
                personal_reserve_credits=int(adv_cfg.get("min_remaining_total_credits", _pf.DEFAULT_ALT_WORKER_MIN_CREDITS)),
                personal_reserve_explicit=True,
                personal_hysteresis_credits=rext.get("director_hysteresis_credits", _qr.DEFAULT_PERSONAL_HYSTERESIS_CREDITS),
            )
        advisor = _adv.ReadOnlyAdvisor(workspace_root=work, run_id=run_p.name, shared_budget=shared_aw_budget, phanthy_origin=str(adv_cfg.get("origin") or _pf.DEFAULT_ALT_WORKER_ORIGIN), phanthy_key_file=str(adv_cfg.get("key_file") or _pf.DEFAULT_ALT_WORKER_KEY_FILE), audit_log=priv / "advisor-audit.jsonl") if flags.get("has_advisor") else None
        host = _sv.Host(run_p, priv, evals, subs, _as.Assets(priv, args.worker, pol["assets"], enabled=flags["has_assets"], delivery=adel, verifier=av), res_end, direction, is_research_line=ctrls["is_research_line"], batch_llm=(_bl.BatchLLM(run_p, priv, ctrls["batch_llm"], deadline=res_end) if ctrls["batch_llm"]["enabled"] else None), advisor=advisor, live=args.mode == "live", search=_rr.BoundedWebSearch(nr_ctrl["l1_search"]["search_env_file"], max_calls_per_run=nr_ctrl["l1_search"]["max_calls_per_run"], audit_log=ralog).search if flags["has_search"] else None, fetch=wf.fetch if wf else None, paper=_rt.PaperSearch(timeout=float((nr_ctrl.get("paper") or {}).get("timeout_sec", 25.0)), audit_log=ralog).search if flags["has_paper"] else None, budget=budget, submission_end=sub_end, dr=drm, competition_deadline_utc=cdl, host_snapshot=smeta, early_finish=args.early_finish, gpu_borrow_mode=gbm, gpu_borrow_allow_idle_serving=gb_idle, gpu_borrow_max_concurrent_jobs=gb_conc, platform_policy=ppol, max_platform_waits=int(getattr(args, "max_platform_waits", 1)), platform_wait_min_remaining_sec=float(getattr(args, "platform_wait_min_remaining_sec", 600.0)), platform_wait_max_timeout_sec=getattr(args, "platform_wait_max_timeout_sec", None))
        if advisor is not None:
            advisor.on_event = host._append_live_log
        host.gpu_runner.configure_runtime(enabled=flags["has_gpu_borrow"], default_allow_idle_serving=gb_idle, min_free_gib=float(args.min_free_gib) if is_dyn else None, legacy_idle_serving_only=(pol.get("gpu_borrow_share_scope") == "idle_serving_only"), max_concurrent_jobs=gb_conc, image=img, image_profile=args.image_profile, public_mounts=mounts, ledger=ledger)
        stack.callback(host.gpu_runner.close)
        host.task_type, href["host"], drm.on_error, drm.on_log, subs.on_circuit_breaker, subs.on_terminal_result, host.subscription = (bind.task.type if bind else args.task), host, host.record_tool_error, host._append_live_log, host.record_circuit_breaker, host.notify_platform_terminal, subsc
        host.cost_relay = _mr.ModelRelay(socks / "model.sock", transp, priv / "model-relay.jsonl", budget=budget, subscription=subsc, fallback=fb, endpoint=_ex.ENDPOINT[pi.api], session=sess, cost_summary_path=run_p / "COST_SUMMARY.json", model_gateways=mgw, telemetry_export_dir=None if args.dry_run else _te.default_telemetry_dir(), run_id=run_p.name, run_dir=run_p, route_state_path=aw_sp or (priv / "route-state.json"), quota_cache=rext.get("quota_cache"), director_pool_legs=rext.get("director_pool_legs") or (), director_route_mode=rext.get("director_route_mode"), director_reserve_credits=rext.get("director_reserve_credits"), director_hysteresis_credits=rext.get("director_hysteresis_credits", _qr.DEFAULT_PERSONAL_HYSTERESIS_CREDITS), pool_routing_meta=rext.get("pool_routing_meta"))
        ec = pol.get("egress") or {}
        eg_svcs = [_eg.EgressGate(socks / "egress.sock", ec.get("allowed_domains") or ec.get("domains"), allow_public=bool(ec.get("allow_public")), blocked_domains=ec.get("blocked_domains", ()), direct_domains=ec.get("direct_domains", _eg.DEFAULT_DIRECT_DOMAINS), ports=ec.get("ports", [80, 443]), proxy_url=ec.get("proxy_url"), audit_log=priv / "egress-audit.jsonl", on_error=host.record_tool_error)] if flags["has_egress"] else []
        [stack.enter_context(_mr.serve(svc)) for svc in (_sv.HostSocket(socks / "host.sock", host), host.cost_relay, *eg_svcs)]
        args.owner_pid, args.limits, args.final_slots, args.gpu = os.getpid(), _bx.Limits(args.cpus, args.memory_gib, args.shm_gib, args.pids), (args.final_slots if args.final_slots is not None else (2 if args.task == "kaggle" else 1)), (False if is_dyn else (args.gpu or bool(bind) or (args.gpus or 0) > 1 or bool(args.gpu_indices)))
        contract = _resolve_gpu_contract(bind.task.gpu_contract if bind else None, args)
        resolve_worker(args.worker, contract=contract, gpu=args.gpu, ledger=ledger)
        cons, eenv, runner = subs.start(), {"GEN2_MAX_CONCURRENT_SUBAGENTS": str(mcs), **({"GEN2_ALT_WORKER_TOKEN": aw_tok} if aw_tok else {})}, None
        try:
            with _cp.thin_box_sockets(socks, args.worker) as (wsock, tun):
                runner = _rn.Runner(host, docker, args.task, pi, wsock, tun, args, mounts, ledger=ledger, gpu_contract=contract, stop_event=stop_event, extra_env=eenv)
                res = runner.run(t0)
            res, co = _pl.closeout_platform(host, bridge, subs, t0, args.task, final_slots=args.final_slots, submission_end=sub_end, allow_test_account_final=atf, stop_event=stop_event, t0_verified_lb=t0.get("verified_lb")) if bridge else (res, None)
            return {"run": str(run_p), "private_state": str(priv), "session_id": sess, "image_id": img_id, "seal": res, "status": host.status(), **({"closeout": co} if co is not None else {})}
        finally:
            subs.stopped.set()
            cons.join(timeout=10.0 if stop_event.is_set() else platform_consumer_join_timeout(bridge))
            _rpf._finalize_outer_container_cleanup(docker=docker, ledger=ledger, state_path=sp, runner=runner, host=host, run_name=run_p.name, worker_host=args.worker, consumer_alive=cons.is_alive())
def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    [p.add_argument(f, action="store_true") for f in ("--preflight-only", "--turn0-smoke", "--gpu", "--disable-dr", "--resume", "--dry-run", "--no-subagent", "--enable-alt-worker", "--no-default-skills", "--no-follow", "--list-runs", "--egress-allow-public", "--disable-search", "--disable-egress", "--no-tree-writeback", "--enable-platform", "--allow-main-account-explicit-ack")]
    [p.add_argument(f, action=argparse.BooleanOptionalAction, default=d) for f, d in (("--gpu-borrow-allow-idle-serving", False), ("--frozen-snapshot", None), ("--dr-allow-follow-up", True), ("--alt-worker", None), ("--vision", None), ("--asset-auto-enabled", None), ("--asset-allow-remote-fetch", None))]
    [p.add_argument(f, type=Path, default=d) for f, d in (("--state-root", _bd.STATE), ("--web-research-bin", _dr.DEFAULT_WEB_RESEARCH_BIN), *((x, None) for x in ("--profile", "--check-resume-ruler", "--run-dir", "--python-env", "--image-manifest", "--note-file", "--gateway-env-file", "--fallback-gateway-env", "--subagent-gateway-env", "--default-skills-dir", "--dev-brief", "--model-budget", "--egress-policy", "--asset-policy", "--search-env-file", "--rules", "--tree", "--tree-writeback", "--kaggle-contract", "--platform-config", "--relay-socket")))]
    [p.add_argument(f, type=int, default=d) for f, d in (("--seconds", 3600), ("--seal-buffer", 600), ("--score-timeout", 600), ("--delivery-timeout", 240), ("--eval-concurrency", 2), ("--crash-limit", 2), ("--max-platform-waits", 1), ("--cpus", 16), ("--memory-gib", 64), ("--shm-gib", 16), ("--pids", 1024), ("--gpus", None), ("--gpu-index", None), ("--gpu-borrow-max-concurrent-jobs", 1), ("--final-slots", None), ("--l1-max-calls-per-run", _pf.DEFAULT_L1_MAX_CALLS), ("--personal-reserve-credits", None), ("--max-concurrent-subagents", None), ("--alt-worker-max-calls", _pf.DEFAULT_ALT_WORKER_MAX_CALLS), ("--tail", 40))]
    [p.add_argument(f, type=float, default=d) for f, d in (("--eval-intake-margin", 30.0), ("--min-free-gib", 16.0), ("--dr-timeout", _dr.DEFAULT_JOB_TIMEOUT_SEC), ("--dr-min-remaining", _dr.DEFAULT_MIN_REMAINING_SEC), ("--quota-limit", 95.0), ("--subagent-max-cost-usd", None), ("--batch-llm-max-cost-usd", _bl.DEFAULT_BATCH_LLM["max_cost_usd"]))]
    [p.add_argument(f, choices=c, default=d) for f, c, d in (("--task", ("kaggle",), None), ("--mode", ("live", "replay"), "replay"), ("--worker", (*SITES, "auto"), "gpu16"), ("--image-profile", tuple(_bx.IMAGE_PROFILES), "full"), ("--early-finish", _sv.EARLY_FINISH_MODES, "allow"), ("--gpu-borrow-mode", _pf.GPU_BORROW_MODES, "dedicated"), ("--context-reset", ("request", "cancel", "status"), None), ("--auth-mode", ("gateway", "subscription"), "gateway"), ("--auth-header", ("bearer", "x-api-key"), "bearer"), ("--quota-policy", ("pause", "fallback_gateway"), "pause"), ("--pi-api", tuple(_ex.ENDPOINT), None), ("--thinking", _ex.THINKING_LEVELS, "high"), ("--subagent-upstream", ("inherit", "gateway", "subscription", "pool_routing"), "inherit"), ("--subagent-route-mode", _qr.ROUTE_MODES, None), ("--subagent-auth-header", ("bearer", "x-api-key"), "bearer"), ("--subagent-api-style", tuple(SUBAGENT_API_STYLES), "auto"), ("--subagent-thinking", _ex.THINKING_LEVELS, None), ("--alt-worker-model", list(_pf.ALLOWED_ALT_WORKER_MODELS), None))]
    [p.add_argument(f, default=d) for f, d in (("--image", None), ("--gpu-indices", None), ("--competition-deadline-utc", None), ("--dr-default-provider", _dr.LIVE_DEFAULT_DR_PROVIDER), ("--dr-health-url", _dr.DEFAULT_GATEWAY_HEALTH_URL), ("--request-id", None), ("--sender", "owner"), ("--model", None), ("--subagent-model", None), ("--subagent-name", "sol-worker"), ("--alt-worker-key-file", _pf.DEFAULT_ALT_WORKER_KEY_FILE), ("--solver-handoff", None), ("--asset-remote-cache-dir", None), ("--batch-llm-model", _bl.DEFAULT_BATCH_LLM["model"]), ("--watch", None), ("--egress-proxy-url", None), ("--submit-accounts", None), ("--reconcile-platform", None), ("--release-pending-upload", None), ("--relay-id", None))]
    [p.add_argument(*fs, **kw) for fs, kw in ((("--enable-batch-llm",), {"dest": "batch_llm_enabled", "action": argparse.BooleanOptionalAction, "default": False}), (("--platform-wait-min-remaining",), {"dest": "platform_wait_min_remaining_sec", "type": float, "default": 600.0}), (("--platform-wait-max-timeout",), {"dest": "platform_wait_max_timeout_sec", "type": float, "default": None}), (("--dr-max-per-run", "--max-dr-per-run"), {"dest": "max_dr_per_run", "type": int, "default": _dr.LIVE_DEFAULT_MAX_DR_PER_RUN}), (("--dr-max-per-day", "--max-dr-per-day"), {"dest": "max_dr_per_day", "type": int, "default": _dr.DEFAULT_MAX_DR_PER_DAY}), (("--dr-allowed-providers",), {"type": lambda v: [i.strip() for i in v.split(",")], "default": _dr.DR_PROVIDERS}), (("--batch-llm-endpoint",), {"dest": "batch_llm_endpoint_url", "default": _bl.DEFAULT_BATCH_LLM["endpoint_url"]}), (("--batch-llm-key-file",), {"dest": "batch_llm_api_key_file", "default": _bl.DEFAULT_BATCH_LLM["api_key_file"]}), (("--batch-llm-max-requests",), {"dest": "batch_llm_max_requests_per_run", "type": int, "default": _bl.DEFAULT_BATCH_LLM["max_requests_per_run"]}), (("--batch-llm-max-tokens",), {"dest": "batch_llm_max_tokens_per_run", "type": int, "default": _bl.DEFAULT_BATCH_LLM["max_tokens_per_run"]}), (("--note",), {"nargs": "+"}), (("--skill",), {"type": Path, "action": "append", "default": []}), (("--preload-asset",), {"action": "append", "default": []}), (("--judge-job",), {"nargs": 3, "help": argparse.SUPPRESS}), (("--record-asset",), {"nargs": 5}))]
    return p
def parse_and_validate_args(argv=None):
    p = build_parser()
    a = p.parse_args(argv)
    [p.error(m) for bad, m in ((a.turn0_smoke and not a.preflight_only, "--turn0-smoke requires --preflight-only"), (a.release_pending_upload and not a.reconcile_platform, "--release-pending-upload requires --reconcile-platform"), (a.solver_handoff and a.profile is None, "--solver-handoff requires --profile")) if bad]
    cli_cap, a._explicit_max_concurrent_subagents = a.max_concurrent_subagents, a.max_concurrent_subagents is not None
    try:
        if a.profile is not None:
            raw = json.loads(Path(a.profile).read_text(encoding="utf-8"))
            td, ft = _bc.extract_profile_timeout_context(raw, default_state_root=a.state_root)
            apply_profile_to_args(a, _pf.parse_profile(raw, task_timeout_overrides=_bc.TASK_TIMEOUT_COMPAT_TABLE, task_defaults=td, frozen_timeouts=ft))
            a._explicit_max_concurrent_subagents |= "max_concurrent_subagents" in (raw.get("model_routing") or {})
        if (a.profile is not None and (a.disable_search or a.disable_egress)) or (a.disable_search and a.search_env_file is not None) or (a.disable_egress and (a.egress_allow_public or a.egress_policy is not None)):
            raise ValueError("conflicting profile/search/egress flags")
        _validate_alt_worker_max_calls(a.alt_worker_max_calls)
        _validate_gpu_borrow_max_concurrent_jobs(a.gpu_borrow_max_concurrent_jobs)
        if a.gpu_borrow_mode == "cpu_dynamic_borrow":
            if a.mode != "live" or a.gpu or a.gpu_index is not None or a.gpu_indices or (a.gpus is not None and a.gpus > 0):
                raise ValueError("dynamic_gpu_borrow_requires_live_mode")
            a.gpu, a.gpus, a.gpu_indices, a.gpu_index = False, 0, None, None
        elif a.gpu_borrow_max_concurrent_jobs > 1 or (a.gpu_borrow_allow_idle_serving and a.mode != "live"):
            raise ValueError("invalid gpu_borrow settings for dedicated mode")
        a.egress_proxy_url is not None and _eg.parse_proxy_url(a.egress_proxy_url)
    except (OSError, ValueError) as e:
        if a.preflight_only:
            a._profile_load_error = str(e)
            return p, a
        p.error(str(e))
    if a.gpu_borrow_mode != "cpu_dynamic_borrow":
        a.gpus = 1 if a.gpus is None else a.gpus
        if a.gpu_indices is not None and not isinstance(a.gpu_indices, tuple):
            parts = [x.strip() for x in str(a.gpu_indices).split(",") if x.strip()]
            if not parts or not all(x.isdecimal() for x in parts):
                p.error("--gpu-indices must be nonnegative integers")
            a.gpu_indices = tuple(int(x) for x in parts)
            a.gpus = len(a.gpu_indices) if a.gpus == 1 and len(a.gpu_indices) > 1 else a.gpus
            len(a.gpu_indices) != a.gpus and p.error("--gpu-indices count must match --gpus")
        not 1 <= a.gpus <= 8 and p.error("--gpus must be between 1 and 8")
    a.tree_writeback, a.max_concurrent_subagents = (None if a.no_tree_writeback else a.tree_writeback), (cli_cap if cli_cap is not None else (a.max_concurrent_subagents or _pf.DEFAULT_MAX_CONCURRENT_SUBAGENTS))
    [p.error(m) for bad, m in ((not math.isfinite(a.quota_limit) or not 0 <= a.quota_limit <= 100, "--quota-limit out of range"), (a.eval_intake_margin < 0, "--eval-intake-margin must be nonnegative"), (a.dr_timeout <= 0, "--dr-timeout must be positive"), (a.dr_min_remaining < 0, "--dr-min-remaining must be nonnegative"), (a.max_platform_waits < 0, "--max-platform-waits must be nonnegative"), (a.platform_wait_min_remaining_sec < 60, "--platform-wait-min-remaining must be >= 60"), (a.platform_wait_max_timeout_sec is not None and a.platform_wait_max_timeout_sec < 60, "--platform-wait-max-timeout must be >= 60"), (not 1 <= a.max_concurrent_subagents <= 64, "--max-concurrent-subagents must be 1..64"), (a.subagent_upstream in ("gateway", "subscription", "pool_routing") and a.no_subagent, "--subagent-upstream conflicts with --no-subagent"), (a.subagent_upstream == "gateway" and a.subagent_gateway_env is None and not getattr(a, "subagent_route_mode", None), "--subagent-upstream gateway requires --subagent-gateway-env"), (a.subagent_upstream == "inherit" and not getattr(a, "subagent_route_mode", None) and (a.subagent_gateway_env is not None or a.subagent_max_cost_usd is not None), "--subagent-gateway-env/--subagent-max-cost-usd requires --subagent-upstream gateway"), (a.subagent_max_cost_usd is not None and (not math.isfinite(a.subagent_max_cost_usd) or a.subagent_max_cost_usd <= 0), "--subagent-max-cost-usd must be positive finite")) if bad]
    return p, a
def main():
    p, a = parse_and_validate_args()
    os.umask(0o077)
    try:
        if a.context_reset or a.check_resume_ruler:
            try:
                print(json.dumps(_cx.context_command(a.context_reset, a.run_dir, a.state_root, a.request_id) if a.context_reset else {"ok": True, "use_frozen_snapshot": check_resume_ruler(a.check_resume_ruler, a.state_root)}))
            except (OSError, TypeError, ValueError, KeyError) as e:
                print(json.dumps({"ok": False, "error": str(e) if type(e) is ValueError else type(e).__name__}))
                raise SystemExit(1) from None
            return
        if a.preflight_only:
            out = {**_bc.preflight_contract_metadata(), "ok": False, "errors": [a._profile_load_error], "warnings": [], "schema_version": _pf.SCHEMA_VERSION, "line": None, "purity_tag": None, "resolved_policy": None, "mounted_readonly_files": [], "opening_md_preview": None} if getattr(a, "_profile_load_error", None) else preflight_only(a)
            if out["ok"] and a.turn0_smoke:
                try:
                    out["turn0_smoke"] = (sm := run_turn0_smoke(a))
                    out["errors"].extend([] if sm["ok"] else [f"Turn-0 {r}: {e}" for r, rc in sm["roles"].items() for e in rc["errors"]])
                except Exception as e:
                    out["errors"].append(f"Turn-0 smoke failed: {e}")
                out["ok"] = not out["errors"]
            print(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False))
            raise SystemExit(0 if out["ok"] else 1)
        if a.judge_job:
            judge_job(Path(a.judge_job[0]), a.judge_job[1], a.judge_job[2])
        elif a.note:
            txt = a.note[1] if len(a.note) == 2 and a.note_file is None else (a.note_file.read_text("utf-8") if len(a.note) == 1 and a.note_file else None)
            if txt is None:
                raise ValueError("--note expects <run_dir_or_id> <text> or --note-file")
            rd = _pg.resolve_run_dir(a.note[0], state_root=a.state_root)
            print(json.dumps({"ok": True, "run_dir": str(rd), **_ib.append_note(rd, txt, sender=a.sender)}, indent=2, ensure_ascii=False))
        elif a.list_runs:
            print(json.dumps(_pg.list_runs(state_root=a.state_root), indent=2, ensure_ascii=False))
        elif a.watch:
            _pg.watch_run(a.watch, state_root=a.state_root, follow=not a.no_follow, tail=a.tail)
        elif a.record_asset:
            _cp.gpu16_only()
            nm, k, src, lic, path = a.record_asset
            print(_as.record_public_asset(_bd.private_directory(a.state_root / "_asset-intake"), name=nm, kind=k, source=src, license_id=lic, path=path))
        elif a.reconcile_platform:
            print(json.dumps(reconcile_platform(a.reconcile_platform, a), indent=2))
        elif a.relay_socket:
            relay_only(a)
        else:
            if not a.task or not a.run_dir or not 0 < a.seal_buffer < a.seconds or a.crash_limit < 0 or a.dry_run:
                raise ValueError("run requires --task, --run-dir, positive research window, and no --dry-run")
            if (a.frozen_snapshot is True or (a.frozen_snapshot is None and a.seconds >= 1800)) and os.environ.get("GEN2_FROZEN_SNAPSHOT_ACTIVE") != "1":
                sr = Path(a.run_dir).resolve() / "_host_snapshot"
                if sr.exists() and Path(__file__).resolve().is_relative_to(sr):
                    os.environ["GEN2_FROZEN_SNAPSHOT_ACTIVE"] = "1"
                else:
                    has_snap = a.resume and ((sr / "scripts/ouroboros_run.py").is_file() or (sr / "scripts/gen2_run.py").is_file())
                    meta = (json.loads((sr / "SNAPSHOT_META.json").read_text("utf-8")) if (sr / "SNAPSHOT_META.json").is_file() else {"snapshot_path": str(sr)}) if has_snap else _sn.create_host_snapshot(REPO, a.run_dir)
                    sp_dir = Path(meta.get("snapshot_path") or meta.get("snapshot_dir") or sr)
                    entry = sp_dir / ("scripts/ouroboros_run.py" if (sp_dir / "scripts/ouroboros_run.py").is_file() else "scripts/gen2_run.py")
                    os.execve(sys.executable, [sys.executable, "-B", str(entry), *sys.argv[1:]], _sn.snapshot_env(sp_dir, meta))
            print(json.dumps(run(a), indent=2, allow_nan=False))
    except (OSError, TypeError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as err:
        jst = a.judge_job[2] if getattr(a, "judge_job", None) and len(a.judge_job) == 3 else None
        if jst == "score" and isinstance(err, _eq.ScoreSchemaError):
            p.exit(_eq.SCORE_SCHEMA_ERROR_EXIT_CODE, "Gen2 failed: score_schema_error\n")
        if jst == "delivery":
            sd = _eq.parse_public_delivery_diagnostic(getattr(err, "public_detail", None) or str(err)) if isinstance(err, PlatformRejected) else None
            p.exit(1, f"{_eq.DELIVERY_DIAGNOSTIC_PREFIX}{sd or 'delivery_rejected'}\nGen2 failed: {err if isinstance(err, PlatformRejected) else type(err).__name__}\n")
        p.exit(1, f"Gen2 failed: {err if isinstance(err, PlatformRejected) or type(err) is ValueError else type(err).__name__}\n")
if __name__ == "__main__":
    main()
