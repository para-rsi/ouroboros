"""Launch preflight, task setup, worker resolution, container cleanup, and Turn-0 smoke."""
from contextlib import suppress
from dataclasses import asdict
import json, re, shlex, subprocess, tempfile, time
from pathlib import Path
from uuid import uuid4
from ouroboros_harness.cluster_probe import COCKPIT
from ouroboros_harness.host_handoff import SITES, choose_worker_site, cockpit_probe, site_matches_gpu_contract, site_probe
from integrations.ouroboros_ops import board_contract as _bc, control_plane as _cp, kaggle_runtime as _kr, kaggle_task as _kt, launch_memory, run_policy as _rp, run_routing as _rr, workspace_restore
from integrations.ouroboros_ops._host import identifier, read_object, write_object
from integrations.ouroboros_core import _gpu, boundary as _bd, box as _bx, gpu_runner as _gr, platform as _pl, profile as _pf, turn0_probe
_DOCKER_NOT_FOUND_RE = re.compile(r"No such (?:container|object)\b", re.IGNORECASE)
_docker_cmd = lambda docker, *args: list(fn(args)) if callable(fn := getattr(docker, "command", None)) else ([*ssh, shlex.join(args)] if (ssh := tuple(getattr(docker, "ssh", ()))) else list(args))
def _probe_container_removed(docker, name):
    with suppress(OSError, subprocess.SubprocessError):
        r = subprocess.run(_docker_cmd(docker, "docker", "inspect", name), capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL, check=False)
        return "exists" if r.returncode == 0 else ("removed" if r.returncode != 255 and _DOCKER_NOT_FOUND_RE.search(r.stderr or "") else "unknown")
    return "unknown"
def _verify_container_stopped_and_removed(docker, name):
    if not name:
        return True
    with suppress(Exception):
        docker.stop(name)
    if (st := _probe_container_removed(docker, name)) != "exists":
        return st == "removed"
    with suppress(OSError, subprocess.SubprocessError):
        rm = subprocess.run(_docker_cmd(docker, "docker", "rm", "-f", name), capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL, check=False)
        return False if (rm.returncode == 255 or (rm.returncode != 0 and not _DOCKER_NOT_FOUND_RE.search(rm.stderr or ""))) else _probe_container_removed(docker, name) == "removed"
    return False
def _finalize_outer_container_cleanup(*, docker, ledger, state_path, runner, host, run_name, worker_host, consumer_alive):
    cn, saved = getattr(runner, "name", None) or getattr(host, "container", None), {}
    with suppress(Exception):
        saved = read_object(state_path, "thin run state") if state_path.is_file() else {}
    tgt = cn or saved.get("container_name") or saved.get("container_id") or saved.get("container")
    lease = getattr(runner, "lease", None) or getattr(host, "lease", None) or saved.get("lease") or saved.get("gpu_lease")
    cleaned, rel = _verify_container_stopped_and_removed(docker, tgt), True
    if lease is None and ledger is not None and (cn or saved.get("container_name")):
        with suppress(Exception):
            lease = ledger.for_container(saved.get("host") or worker_host, run_name, cn or saved.get("container_name"))
    if lease and ledger is not None:
        rel = False
        with suppress(Exception):
            rel = bool(cleaned and ledger.release_container(lease, docker.inspect if callable(getattr(docker, "inspect", None)) else (lambda c: _probe_container_removed(docker, c)), reason=str(saved.get("research_stop") or saved.get("research_stop_reason") or "outer_cleanup_verified")))
        rel and [setattr(o, "lease", None) for o in (runner, host) if o is not None]
    if not consumer_alive and state_path.is_file():
        st = read_object(state_path, "thin run state")
        bs = bool(cleaned and rel) if tgt else bool(st.get("box_stopped", True))
        kept_cid = None if bs else (st.get("container_id") or st.get("container") or cn)
        kept_cn = None if bs else (cn or st.get("container_name"))
        kept_lease = None if (bs and rel) else (lease or st.get("lease") or st.get("gpu_lease"))
        upd = {**st, "box_stopped": bs, "container": kept_cid, "container_name": kept_cn, "container_id": kept_cid, "lease": kept_lease, "gpu_lease": kept_lease, "writer_exited_at": time.time(), **({"cleanup_verified_by_outer": True} if bs and st.get("cleanup_error") else {})}
        write_object(state_path, upd)
        return upd
    return None
def _validate_workspace_shared_disk(run_dir, *, worker, gpu_borrow_mode):
    if run_dir is not None and not _gr.is_shared_disk_path(run_dir, shared_root=_bd.DISK4) and (worker != "gpu16" or gpu_borrow_mode == "cpu_dynamic_borrow"):
        raise ValueError("remote workspaces or cross-host gpu_borrow require shared disk4")
def _resolve_gpu_contract(base, args):
    mf = float(getattr(args, "min_free_gib", 16.0))
    if getattr(args, "gpu_borrow_mode", "dedicated") == "cpu_dynamic_borrow":
        return base if base is not None else _gpu.GpuContract(max(mf, 1.0), gpu_count=1)
    rg = int(getattr(args, "gpus", 1) or 1)
    if base is None:
        return _gpu.GpuContract(mf, gpu_count=rg)
    if rg < int(base.gpu_count):
        raise ValueError(f"requested gpus={rg} < contract gpu_count={base.gpu_count}")
    return _gpu.GpuContract(min_free_gib=max(float(base.min_free_gib), mf), gpu_model_allowlist=base.gpu_model_allowlist, gpu_count=max(int(base.gpu_count), rg))
_resolve_type_c_require_baseline_sources = _kr._resolve_type_c_require_baseline_sources
_resolve_launch_type_c_baseline_sources = lambda task, flp: None if task is None or task.type != "type_c" else _resolve_type_c_require_baseline_sources(task.type_c or {}, frozen_policy=flp)
def _load_kaggle_for_launch(args, flp, *, validate_private, check_local_private=False):
    rc, jcfg = _kt.load_contract(_cp.private_file(args.kaggle_contract)), (read_object(_cp.private_file(args.platform_config), "platform config") if args.platform_config else {})
    check_local_private and [_bd.local_private(jcfg[n]) for n in ("accounts_file", "selection_evidence", "approvals") if jcfg.get(n)]
    cpre = _rp.resolve_launch_controls(args, task=_kt.KaggleTask(**rc))
    _rp._apply_final_submission_override(jcfg, cpre["submission"])
    oac = cpre["submission"]["accounts"]
    aprofs = _kr._bind_submission_pool(rc, getattr(args, "_profile", None), jcfg, oac)
    rc = _kr._apply_account_order_to_task_dict(rc, oac, judge_config=jcfg, account_profiles=aprofs, allow_main_account_explicit_ack=bool(cpre["submission"].get("allow_main_account_explicit_ack", False))) if oac else rc
    task = _kt.KaggleTask(**rc)
    ok, serr = _kt.check_data_ready_sentinel(task.data_ready_sentinel)
    binding = task.binding(validate_private=validate_private) if ok else None
    _rp._apply_subagent_capacity(args, task, flp)
    args._type_c_require_baseline_sources = _resolve_launch_type_c_baseline_sources(task, flp)
    rro, args._excluded_carryover_mounts = _kr._resolve_kaggle_readonly_mounts(task.readonly or {}, cpre["startpoint"], frozen_policy_doc=flp, explicit_memory="memory" in (getattr(args, "_profile", None) or {}))
    args._effective_readonly_mounts = {k: str(Path(v).resolve()) for k, v in sorted(rro.items())}
    return task, binding, jcfg, cpre, aprofs, oac, rro, ok, serr
def setup(args, run, private, box, *, existing=None):
    if args.task != "kaggle" or args.dry_run or args.mode != "live":
        raise ValueError("Kaggle launch requires explicit live contract")
    flp = read_object(private / "LAUNCH_POLICY.json", "frozen launch policy") if getattr(args, "resume", False) and (private / "LAUNCH_POLICY.json").is_file() else None
    task, binding, jcfg, cpre, aprofs, oac, rro, ok, serr = _load_kaggle_for_launch(args, flp, validate_private=_bd.private_directory, check_local_private=True)
    if (cpre["submission"]["effective_enabled"] and not args.platform_config) or not ok:
        raise ValueError(serr if not ok else "platform_config is required when submission is enabled")
    _pl.check_deployment_parity(binding)
    if args.pi_api not in (None, task.pi_api) or args.auth_mode != task.auth_mode:
        raise ValueError("Kaggle Pi API or auth_mode differs from frozen contract")
    args.pi_api, mounts = task.pi_api, _kr.public_mounts(rro, run, private, box)
    mounts.update(_kr._kaggle_runtime_mounts(task, mounts)[0])
    if not (rules := Path(_cp.private_file(args.rules)).read_text() if args.rules else ""):
        raise ValueError("Kaggle requires frozen competition rules")
    if (ban := _kr._contract_forbids_platform_submission(task, profile=getattr(args, "_profile", None), rules_path=args.rules, rules_text=rules)) is not None and (cpre["submission"]["effective_enabled"] or getattr(args, "enable_platform", False)):
        raise ValueError(f"platform_submissions_disabled_by_contract: {ban}")
    if aprofs is not None:
        write_object(ap := private / "KAGGLE_ACCOUNTS.json", {"accounts": aprofs})
        jcfg["accounts_file"], rules = str(ap), _kr._pool_rules(rules, oac)
    skip = ("workspace_snapshot", "gpu_borrow_exclude", "eval_timeouts", "score_timeout", "delivery_timeout", "enable_platform", "max_concurrent_subagents")
    cfg = {"task": args.task, "kaggle": {k: v for k, v in asdict(task).items() if not (v is None and k in skip)}, "platform": {**jcfg, "allow_main_account_explicit_ack": bool(cpre["submission"].get("allow_main_account_explicit_ack", False))}, **({"validation_lock_sha256": binding.lock.version} if task.type == "type_c" else {})}
    rse = min(task.submission_end, time.time() + args.seconds)
    rre = min(task.research_end, rse - max(args.seal_buffer, task.seal_buffer_sec))
    seed, args._isolated_clean_seed = _kr._enforce_kaggle_greenfield_seed(cpre["startpoint"], binding, existing=existing)
    return cfg, mounts, seed, task.t0_entry, binding.lock.direction, (task.metric, binding.schema.document["fold"], binding.schema.document["seed"]), rre, rse, rules, task.model_budget, binding
def verify_worker_image(docker, expected_manifest, *, worker, local_docker=None):
    iid, exp = docker.verify_image(), (expected_manifest["image_id"] if expected_manifest else None)
    if worker != "gpu16" and not exp:
        raise ValueError("worker image does not match frozen receipt")
    if not exp or iid == exp or (expected_manifest and iid == expected_manifest.get("config_id")):
        return iid
    if worker != "gpu16" and hasattr(docker, "image_rootfs_layers"):
        ref = local_docker or _bx.Docker(docker.image, ssh=(), image_profile=docker.image_profile)
        with suppress(OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            if ref.verify_image() == exp and docker.image_rootfs_layers() and docker.image_rootfs_layers() == ref.image_rootfs_layers():
                return iid
    raise ValueError("worker image does not match frozen receipt")
def resolve_worker(worker, *, contract, gpu, ledger=None, probe=None):
    if worker != "auto":
        if gpu and not site_matches_gpu_contract(s := SITES[worker], min_free_gib=contract.min_free_gib, gpu_model_allowlist=contract.gpu_model_allowlist, gpu_count=contract.gpu_count):
            raise ValueError(f"worker {s.hostname} does not satisfy GPU contract")
        return worker
    try:
        inv = probe() if probe is not None else cockpit_probe(COCKPIT)
    except (OSError, ValueError):
        inv = dict(site_probe(None))
    res = ()
    if ledger is not None:
        with suppress(OSError, ValueError):
            ar, bs = ledger.snapshot() if hasattr(ledger, "snapshot") else ([r for r in ledger._load().get("reservations", {}).values() if r.get("active")], list(ledger._load().get("borrow_slots", {}).values()))
            res = tuple(ar) + tuple({**sl, "active": sl.get("active", True) is not False, "host": str(sl.get("host") or "").lower(), "index": sl.get("gpu_index", sl.get("index")), "uuid": sl.get("gpu_uuid", sl.get("uuid"))} for sl in bs)
    if not (ch := choose_worker_site(inv, min_free_gib=contract.min_free_gib, gpu_count=contract.gpu_count, gpu_model_allowlist=contract.gpu_model_allowlist, reservations=res, gpu=gpu)):
        raise ValueError("no eligible worker available for GPU contract")
    return ch
def preflight_only(args, *, clock=time.time):
    prof, now, is_res = getattr(args, "_profile", None), float(clock()), bool(getattr(args, "resume", False))
    errs, warns, sv, line = [], (list(prof.get("warnings", ())) if isinstance(prof, dict) else []), (_pf.SCHEMA_VERSION if prof is not None else "gen2-launch-policy/v1"), (prof["line"] if prof is not None else ("kaggle-live" if args.task == "kaggle" else args.task))
    task = binding = flp = frozen_op = driver = None
    jcfg, rules, mounted, mem = {}, "", [], launch_memory.Memory()
    def _try(fn):
        try:
            return fn()
        except (OSError, ValueError, KeyError, PermissionError) as e:
            errs.append(str(e))
    _try(lambda: _validate_workspace_shared_disk(args.run_dir, worker=args.worker, gpu_borrow_mode=str(getattr(args, "gpu_borrow_mode", "dedicated") or "dedicated")))
    if is_res and args.run_dir:
        def _load_res():
            nonlocal flp, frozen_op
            priv = _bd.private_directory_readonly(Path(args.state_root) / identifier(Path(args.run_dir).name))
            if (priv / "LAUNCH_POLICY.json").is_file():
                _rp._apply_resume_gpu_borrow_share_scope(args, flp := read_object(priv / "LAUNCH_POLICY.json", "frozen launch policy"))
            frozen_op = op.read_text("utf-8") if (op := Path(args.run_dir) / "public-config/OPENING.md").is_file() else None
        _try(_load_res)
    if args.task == "kaggle" and args.kaggle_contract:
        def _load_k():
            nonlocal task, binding, jcfg, rules, mem
            task, binding, jcfg, _, _, _, rro, ok, serr = _load_kaggle_for_launch(args, flp, validate_private=_bd.private_directory_readonly)
            not ok and errs.append(serr)
            pm = _kr._validate_public_mount_paths(rro, None, None)
            aliases, args._turn0_plan = _kr._kaggle_runtime_mounts(task, pm)
            args._turn0_mounts = {**pm, **aliases}
            mounted.extend({"container_path": k, "host_path": str(v), "kind": "readonly"} for k, v in args._turn0_mounts.items())
            rules = Path(args.rules).read_text("utf-8") if args.rules and Path(args.rules).is_file() else ""
            mem = _kr._resolve_memory(args, binding) if binding is not None else mem
        _try(_load_k)
    try:
        controls = _rp.resolve_launch_controls(args, binding=binding, task=task)
    except (OSError, ValueError, KeyError, PermissionError) as e:
        return _pf.redact_policy_for_output({**_bc.preflight_contract_metadata(), "ok": False, "errors": [*errs, str(e)], "warnings": warns, "schema_version": sv, "line": line})
    errs.extend(_rp._live_network_errors(args, controls["network_research"]))
    with suppress(ValueError):
        args._workspace_snapshot = str(workspace_restore.resolve(args, task, controls) or "") or None if task is not None else None
    bud = _rp._apply_profile_budget_caps(task.model_budget if task else {}, args)
    mdoc = bud.get("pricing") if isinstance(bud, dict) and isinstance(bud.get("pricing"), dict) else {}
    sm, st, _, sext = _rr.resolve_subagent_config(args, bud)
    sr = _try(lambda: _rr.resolve_subagent_upstream(args, bud, primary_model=(task.model if task else args.model), subagent_model=sm)) if (sm and mdoc.get("model")) else None
    aw = None
    def _load_aw():
        nonlocal aw
        _rr._validate_alt_worker_model_disjoint(aw := _rr.resolve_alt_worker_route(controls, warnings=warns), primary_model=(task.model if task else args.model), subagent_model=sm)
    _try(_load_aw)
    sk = _rr.resolve_skills_and_extensions(args, frozen_lp=flp, memory_skills=mem.skills, public_research_allowed=controls["public_research_allowed"], subagent_extensions=sext, alt_worker_route=aw, errors=errs)
    vis = _rr.resolve_vision(args, mdoc or None, binding, subagent_model=sm)
    pol = _rp.build_launch_policy(args, resolved_vision=vis, resolved_skills=sk.resolved_skills, subagent_model=sm, subagent_thinking=st, extensions=sk.ext_container_paths, subagent_route=sr, controls=controls)
    is_res and flp is not None and _try(lambda: _rp._compare_resume_launch_policy(flp, pol))
    flags = _rp.extract_launch_feature_flags(args, controls, task=task, rules_text=rules, has_target=task is not None, alt_worker_route=aw)
    rse = min(task.submission_end, now + args.seconds) if task else now + args.seconds
    rre = min(task.research_end, rse - max(args.seal_buffer, task.seal_buffer_sec)) if task else now + max(1, int(args.seconds) - int(args.seal_buffer))
    if task is not None and now >= rre and not is_res:
        errs.append("research deadline already passed")
    if flags["auto_assets"] and (args.run_dir is None or not _gr.is_shared_disk_path(args.run_dir)):
        errs.append("automatic assets require a live Kaggle run on shared disk4")
    cards = (_try(lambda: _rr._build_pi(args, mdoc, resolved_vision=vis, subagent_model=sm, subagent_thinking=st, subagent_route=sr, alt_worker_route=aw).render_agent_profiles(goal_text=sk.goal_text)) or {}) if (not is_res and mdoc and (sm or aw is not None)) else {}
    pol["platform_policy"] = (ppol := _rp._build_platform_policy(has_platform=flags["has_platform"], task=task, account_order=controls["submission"]["accounts"], allow_test_account_final=bool(jcfg.get("allow_test_account_final", False)), allow_main_account_explicit_ack=bool(controls["submission"].get("allow_main_account_explicit_ack", False)), research_end=rre, submission_end=rse))
    with suppress(ValueError):
        driver = _rr._director(args, args.run_dir or Path("."))
    pn_mounts, has_pn = _rr.resolve_prior_notes_mount(args.tree)
    mounted.extend({"container_path": k, "host_path": str(v), "kind": "readonly"} for k, v in pn_mounts.items())
    op_prev = frozen_op if (is_res and frozen_op is not None) else (_rp.render_opening_from_controls(args, controls, flags, sk, task=task, rules=rules, deadline=rre, has_tree=bool(args.tree), has_prior_notes=has_pn, artifact="candidate", entry=(task.t0_entry if task else "candidate"), has_dev_brief=bool(args.dev_brief), subagent_model=sm, platform_policy=ppol, restored=bool(getattr(args, "_workspace_snapshot", None)), started_at=now, gpu_borrow_mode=str(getattr(args, "gpu_borrow_mode", "dedicated") or "dedicated"), gpu_borrow_allow_idle_serving=bool(getattr(args, "gpu_borrow_allow_idle_serving", False)), gpu_borrow_max_concurrent_jobs=_rp._validate_gpu_borrow_max_concurrent_jobs(getattr(args, "gpu_borrow_max_concurrent_jobs", 1))) + mem.opening())
    if mem.summary:
        try:
            ex = {**(mem.frozen_mounts(Path(args.run_dir)) if is_res else _kr._memory_mounts(mem, {m["container_path"]: Path(m["host_path"]) for m in mounted})), **{"/inputs/gen2/" + rel: p for rel, p in mem.files.items()}, **({"/usr/local/bin/rsi": mem.handoff["cli"]} if mem.handoff else {})}
            mounted.extend({"container_path": k, "host_path": str(v), "kind": "memory"} for k, v in ex.items())
        except (OSError, ValueError) as e:
            errs.append(str(e))
    [pol.pop(k, None) for k in ("memory_bindings", "memory_tree_path", "memory_cli")]
    return _pf.redact_policy_for_output({**_bc.preflight_contract_metadata(), "memory_summary": mem.summary, "post_run_executor": "external_caller_not_scheduled_by_kaggle_runner", "ok": not errs, "errors": errs, "warnings": warns, "schema_version": sv, "line": line, "purity_tag": controls["startpoint"]["purity_tag"], "effective_timeouts": {"score_timeout": int(args.score_timeout), "delivery_timeout": int(args.delivery_timeout)}, "effective_skills_dir": str(sk.eff_default_skills_dir), "pi_runtime_dir": str(_bd.resolve_pi_runtime()), "resolved_policy": pol, "mounted_readonly_files": mounted, "opening_md_preview": op_prev, "agent_cards_preview": cards, "can_context_reset": bool(driver and not errs), "context": getattr(args, "_context", None)})
def run_turn0_smoke(args):
    if (plan := getattr(args, "_turn0_plan", None)) is None or args.worker == "auto":
        raise ValueError("Turn-0 smoke requires a declared Type C environment and an explicit worker")
    img = args.image or _bx.IMAGE_PROFILES[args.image_profile]
    pri = _bx.Docker(img, ssh=() if args.worker == "gpu16" else SITES[args.worker].ssh, python_env=args.python_env, image_profile=args.image_profile)
    iid = verify_worker_image(pri, read_object(args.image_manifest, "image manifest") if args.image_manifest else None, worker=args.worker)
    lims, cmd, mounts, results = _bx.Limits(cpus=2, memory_gib=4, shm_gib=1, pids=128), ["python", "-B", "-c", Path(turn0_probe.__file__).read_text("utf-8"), json.dumps(plan)], args._turn0_mounts, {}
    with tempfile.TemporaryDirectory(prefix="gen2-turn0-", dir=_bd.DISK4 if pri.ssh else _bd.LOCAL) as tmp:
        root = Path(tmp)
        [(root / d).mkdir() for d in ("work", "primary", "borrow", "sockets")]
        brw = _gr.GpuJobRunner(root, root / "private", enabled=False, public_mounts=mounts, limits=lims, image=img, image_profile=args.image_profile, local_host="gpu16", ledger=_gpu.GpuLedger(root / "unused-ledger.json"))
        for role, dk in (("primary", pri), ("borrow", brw._make_docker(args.worker))):
            nm, t0 = f"rsi-turn0-{role}-{uuid4().hex[:12]}", time.monotonic()
            try:
                cid = dk.create(nm, cmd, work=root / "work", scratch=root / role, sockets=root / "sockets", public=mounts, assets={}, limits=lims) if role == "primary" else brw._create_ephemeral_container(dk, host=args.worker, container_name=nm, command=cmd, scratch=root / role, card=None, timeout_sec=90)
                if (fin := dk.read(("docker", "start", "-a", cid), timeout=95)).returncode or not fin.stdout.strip():
                    raise RuntimeError(f"Turn-0 {role} container failed")
                results[role] = {**json.loads(fin.stdout.strip().splitlines()[-1]), "wall_sec": round(time.monotonic() - t0, 3)}
            finally:
                rm_ok, det = _gr.remove_container_fail_closed(dk, nm)
                if not rm_ok:
                    raise RuntimeError(f"Turn-0 {role} cleanup unverified ({nm}): {det}")
    return {"worker": args.worker, "image_id": iid, "gpu_devices_requested": 0, "ok": all(r["ok"] for r in results.values()), "roles": results}
