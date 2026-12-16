"""Unified CLI for trajectory-ops (all 10 subcommands; lazy-imports note_synthesizer only for llm/deterministic)."""
from __future__ import annotations
import argparse, hashlib, json, os, shlex, sys, time, uuid
from pathlib import Path
from typing import Any
from . import auto_housekeeper as _hk, common as _c, memory_merge as _mm, post_run_ledger as _l, sidecar as _sc, u_local as _ul
from .agent_tree import AGENT_TIMEOUT_SEC
from .note_bundle import VALID_TECH_MEMORY_MODES, resolve_tech_memory_mode
from .receipts import inspect_run_receipts
from .rulers import backtrack_run_eval_rulers

CLI_VERSION, CLI_CAPABILITIES_SCHEMA = "0.2.0", "trajectory-ops-capabilities-v1"
CLI_CAPABILITIES = ("u_local_shared_candidate_v2", "u_local_launch_context_v1", "u_local_exit_fact_v1", "u_local_exit_protocol_v2", "u_local_gen_lock_v1", "u_local_publish_from_candidate_v1", "u_local_publish_reverify_v2", "u_local_deadline_budget_v1", "u_local_host_settlement_splice_v1", "u_local_single_repair_v1", "u_local_revocation_v2", "u_local_post_run_hook_v1")
U_LOCAL_V2_FLAGS = ("--launch-context", "--exit-fact", "--gen-lock", "--gen-lock-timeout-sec", "--total-budget-sec", "--publish-run-dir", "--publish-handoff-dir", "--explicit-prior-mode", "--no-explicit-prior-mode", "--frozen-tree-path", "--frozen-memory-manifest", "--attempt-id", "--save-assets", "--no-save-assets", "--agent-timeout-sec")

def _dump(obj: Any, rc: int = 0) -> int:
    print(json.dumps(obj, ensure_ascii=False))
    return rc

def _read_arg_json(path: Path, label: str) -> tuple[dict[str, Any] | None, str | None]:
    if (p := Path(path)).is_symlink() or not p.is_file():
        return None, f"{label}_missing_or_symlink"
    try:
        return _c.read_json_object(p), None
    except Exception:
        return None, f"{label}_invalid_json"

def _llm_cfg(mode: str, a: argparse.Namespace) -> tuple[str | None, str | None, float]:
    if mode in ("agent", "off"):
        return None, None, 180.0
    from .note_synthesizer import resolve_llm_runtime_config
    return resolve_llm_runtime_config(llm_endpoint=a.llm_endpoint, llm_model=a.llm_model, llm_timeout_sec=a.llm_timeout_sec)

def _cmd_capabilities(_a: argparse.Namespace) -> int:
    h = hashlib.sha256()
    for p in sorted(Path(__file__).resolve().parent.glob("*.py")):
        if p.is_file() and not p.is_symlink():
            h.update(f"{p.name}\0".encode("utf-8") + p.read_bytes() + b"\0")
    return _dump({"schema": CLI_CAPABILITIES_SCHEMA, "cli_version": CLI_VERSION, "u_local_contract_version": _ul.U_LOCAL_CONTRACT_VERSION, "u_local_layout": "generations_v1", "current_pointer_schema": "u-local-current-v1", "package_sha256": h.hexdigest(), "capabilities": list(CLI_CAPABILITIES), "u_local_flags": list(U_LOCAL_V2_FLAGS)})

def _cmd_rescue(a: argparse.Namespace) -> int:
    res = _sc.run_sidecar_archive(state_root=a.state_root, live_lake_root=a.live_lake_root, research_lake_root=a.research_lake_root, transport=_sc.LocalAndSshTransport(bwlimit_kbps=a.bwlimit), protected_run_ids=set(a.protect_run_id or ()), lane_filter=None if a.lane == "all" else a.lane, dry_run=a.dry_run, write_manifest=not a.dry_run)
    return _dump(res, 0 if not res.get("errors") else 1)

def _cmd_audit_receipts(a: argparse.Namespace) -> int:
    return _dump([{"run_id": r, "receipts": inspect_run_receipts(r, state_root=a.state_root), "rulers": backtrack_run_eval_rulers(r, state_root=a.state_root)} for r in a.run_id])

def _cmd_u_local_digest(a: argparse.Namespace) -> int:
    doc, err = _read_arg_json(a.launch_context, "launch_context")
    if err or doc is None:
        return _dump({"ok": False, "error_code": err or "launch_context_invalid"}, 2)
    try:
        return _dump({"ok": True, "launch_cfg_digest": _c.compute_launch_cfg_digest(doc)})
    except ValueError as exc:
        return _dump({"ok": False, "error_code": str(exc)}, 2)

def _cmd_u_local_publish(a: argparse.Namespace) -> int:
    (lc, le), (ef, ee) = _read_arg_json(a.launch_context, "launch_context"), _read_arg_json(a.exit_fact, "exit_fact")
    if le or lc is None or ee or ef is None:
        return _dump({"ok": False, "error_code": le or ee or "invalid_input"}, 2)
    res = _ul.publish_candidate_to_run_dir(a.candidate_dir, run_dir=a.run_dir, handoff_dir=a.handoff_dir, state_root=a.state_root, launch_context=lc, exit_fact=ef, expected_generation_id=a.expected_generation_id, allowed_prior_roots=[Path(p) for p in a.allowed_prior_root] if a.allowed_prior_root else None)
    return _dump(res, 0 if res.get("ok") is True else 2)

def _cmd_u_local(a: argparse.Namespace) -> int:
    try:
        mode = resolve_tech_memory_mode(a.tech_memory_mode)
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    priors = [Path(p) for p in a.allowed_prior_root] if a.allowed_prior_root else None
    if a.launch_context is not None:
        lc, le = _read_arg_json(a.launch_context, "launch_context")
        if le or lc is None:
            return _dump({"status": "blocked", "blocked_reason": le or "launch_context_invalid"}, 2)
        if msg := next((m for b, m in ((a.explicit_prior_mode is not None and bool(a.explicit_prior_mode) != lc.get("explicit_prior_mode"), "cli_launch_context_explicit_prior_mode_mismatch"), (a.save_assets is not None and bool(a.save_assets) != lc.get("save_assets"), "cli_launch_context_save_assets_mismatch"), (a.attempt_id is not None and str(a.attempt_id) != str(lc.get("attempt_id") or ""), "cli_launch_context_attempt_id_mismatch"), (a.frozen_tree_path is not None and (not isinstance(lc.get("frozen_tree_path"), str) or _c.norm_abs_path_str(a.frozen_tree_path) != _c.norm_abs_path_str(lc["frozen_tree_path"])), "cli_launch_context_frozen_tree_mismatch"), (a.frozen_memory_manifest is not None and (not isinstance(lc.get("frozen_memory_manifest_path"), str) or _c.norm_abs_path_str(a.frozen_memory_manifest) != _c.norm_abs_path_str(lc["frozen_memory_manifest_path"])), "cli_launch_context_frozen_manifest_mismatch"), (bool(a.prior_u_local_dir) and (not isinstance(lc.get("prior_u_local_dirs"), list) or [_c.norm_abs_path_str(p) for p in a.prior_u_local_dir] != [_c.norm_abs_path_str(p) for p in lc["prior_u_local_dirs"]]), "cli_launch_context_prior_dirs_mismatch")) if b), None):
            return _dump({"status": "blocked", "blocked_reason": msg}, 2)
        if a.exit_fact is None:
            return _dump({"status": "blocked", "blocked_reason": "missing_exit_fact"}, 2)
        ef, ee = _read_arg_json(a.exit_fact, "exit_fact")
        gl = a.gen_lock or (Path(lc["gen_lock_path"]) if isinstance(lc.get("gen_lock_path"), str) and lc["gen_lock_path"].strip() else None)
        if ee or ef is None or gl is None:
            return _dump({"status": "blocked", "blocked_reason": ee or ("missing_gen_lock_path" if gl is None else "exit_fact_invalid")}, 2)
        rep = _ul.ensure_shared_u_local_candidate(run_id=a.run_id, candidate_dir=a.output_dir, gen_lock_path=gl, state_root=a.state_root, launch_context=lc, exit_fact=ef, blocking_timeout_sec=a.gen_lock_timeout_sec, total_budget_sec=a.total_budget_sec, agent_timeout_sec=a.agent_timeout_sec, allowed_prior_roots=priors, darvin_online_receipt_path=a.darvin_online_receipt, deny_list_path=a.deny_list, publish_run_dir=a.publish_run_dir, publish_handoff_dir=a.publish_handoff_dir)
        return _dump(rep, 0 if rep.get("status") in ("ok", "degraded") and (a.publish_run_dir is None or (isinstance(rep.get("publish_result"), dict) and rep["publish_result"].get("ok") is True)) else 2)
    props = None
    if a.proposals_json:
        try:
            if not isinstance(props := _c.strict_json_loads(Path(a.proposals_json).read_text(encoding="utf-8")), list):
                return _dump({"status": "blocked", "blocked_reason": "proposals_json_not_list"}, 2)
        except Exception:
            return _dump({"status": "blocked", "blocked_reason": "proposals_json_parse_failed"}, 2)
    gate = _ul.ResearchArmGate(a.research_arm, Path(a.preregistration_path), a.expected_prereg_sha256, bool(a.u_local_enabled), False, bool(a.allow_fixture_preregistration)) if (a.research_arm and a.preregistration_path and a.expected_prereg_sha256) else None
    ep, md, to = _llm_cfg(mode, a)
    rep = _ul.run_u_local(a.run_id, output_dir=a.output_dir, state_root=a.state_root, expected_lane=a.lane, proposals=props, proposals_path=a.proposals_json, research_arm_gate=gate, research_mounted_paths=[Path(p) for p in (a.research_mount or ())], allow_fixture_preregistration=bool(a.allow_fixture_preregistration), darvin_online_receipt_path=a.darvin_online_receipt, epsilon_dev=a.epsilon_dev, tech_memory_mode=mode, prior_u_local_dirs=[Path(p) for p in (a.prior_u_local_dir or ())], allowed_prior_roots=priors, llm_endpoint=ep, llm_model=md, llm_command_hook=shlex.split(a.llm_cmd) if a.llm_cmd else None, llm_timeout_sec=to, agent_timeout_sec=a.agent_timeout_sec, deny_list_path=a.deny_list, save_assets=a.save_assets, explicit_prior_mode=bool(a.explicit_prior_mode), frozen_tree_path=a.frozen_tree_path, frozen_memory_manifest_path=a.frozen_memory_manifest, attempt_id=a.attempt_id)
    return _dump(rep, 0 if rep.get("status") in ("ok", "degraded") else 2)

def _cmd_housekeep(a: argparse.Namespace) -> int:
    try:
        mode = resolve_tech_memory_mode(a.tech_memory_mode)
        ep, md, to = _llm_cfg(mode, a)
        res = _hk.run_housekeeper_tick(lane=a.lane, state_root=a.state_root, live_lake_root=a.live_lake_root, research_lake_root=a.research_lake_root, worker_hosts=tuple(a.worker_host) if a.worker_host else _hk.DEFAULT_WORKER_HOSTS, extra_protected_run_ids=set(a.protect_run_id or ()), bwlimit_kbps=a.bwlimit, tech_memory_mode=mode, llm_endpoint=ep, llm_model=md, llm_timeout_sec=to, run_u_local_enabled=not a.skip_u_local, dry_run=a.dry_run, execute_cleanup=bool(a.execute_cleanup and not a.cleanup_dry_run), cleanup_min_age_days=a.cleanup_min_age_days, lock_path=a.lock_path, cleanup_lock_root=a.cleanup_lock_root, status_path=a.status_path, audit_log_path=a.audit_log_path, u_local_root=a.u_local_root)
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    return _dump(res, 0 if res.get("status") in ("ok", "degraded", "skipped_locked") else 2)

def _cmd_merge_memory(a: argparse.Namespace) -> int:
    roots, srcs, meta = ([Path(p) for p in a.allowed_source_root] if a.allowed_source_root else None), None, {}
    if a.sources_json is not None:
        try:
            raw = _c.strict_json_loads(Path(a.sources_json).read_text(encoding="utf-8"))
            srcs, meta = (raw, {}) if isinstance(raw, list) else (raw["sources"], raw)
        except Exception as exc:
            return _dump({"ok": False, "status": "blocked", "errors": [str(exc)], "blocked_reason": str(exc)}, 2)
    if a.verify_tree is not None:
        res = _mm.verify_merged_memory_bundle(a.verify_tree, expected_sources=srcs, expected_ruler_id=a.expected_ruler_id or meta.get("expected_ruler_id"), expected_lane=a.expected_lane, expected_task=a.expected_task or meta.get("expected_task"), allowed_roots=roots)
        return _dump({**res, "volumes": {k: str(v) for k, v in (res.get("volumes") or {}).items()}}, 0 if res.get("ok") else 2)
    if srcs is None:
        return _dump({"status": "blocked", "blocked_reason": "missing_sources_json"}, 2)
    res = _mm.merge_memory_from_paths(srcs, expected_lane=a.expected_lane or meta.get("expected_lane", "live"), expected_task=a.expected_task or meta.get("expected_task"), expected_ruler_id=a.expected_ruler_id or meta.get("expected_ruler_id"), state_root=a.state_root, allowed_source_roots=roots, max_tree_bytes=a.max_tree_bytes, output_dir=a.output_dir, allow_single_source_reuse=not a.no_single_source_reuse)
    return _dump({k: v for k, v in res.items() if k not in ("tree_markdown", "volumes")}, 0 if res.get("status") in ("ok", "empty") else 2)

def _cmd_post_run_hook(a: argparse.Namespace) -> int:
    t0, budget = time.monotonic(), max(1.0, float(a.total_budget_sec))
    try:
        if not isinstance(cfg := _c.strict_json_loads(sys.stdin.read() if str(a.config) == "-" else Path(a.config).read_text(encoding="utf-8")), dict):
            return 2
    except Exception:
        return 2
    reuse_ef = bool(a.reuse_existing_exit_fact or os.environ.get("RSI_POST_RUN_HOOK_REUSE_EXIT_FACT") == "1")
    non_block = bool(a.non_blocking or os.environ.get("RSI_POST_RUN_HOOK_NON_BLOCKING") == "1")
    sr, ec, es = os.environ.get("SERVICE_RESULT", ""), os.environ.get("EXIT_CODE", ""), os.environ.get("EXIT_STATUS", "")
    rid, rdir, mdir, sroot = str(cfg["run_id"]), Path(cfg["run_dir"]), Path(cfg["meta_dir"]), Path(cfg["state_root"])
    rd = _c.read_regular_json(sroot / rid / "RUN.json") or {}
    phase, wexit, bstop = str(rd.get("phase") or "unknown"), rd.get("writer_exited_at"), (rd["box_stopped"] if isinstance(rd.get("box_stopped"), bool) else None)
    lc_doc, lc_err = _read_arg_json(Path(cfg.get("launch_context_path") or (mdir / "u_local_launch.json")), "launch_context")
    ef_p, lc_dig, sealed = Path(cfg.get("exit_fact_path") or (mdir / "u_local_exit.json")), cfg.get("launch_cfg_digest") or (lc_doc.get("launch_cfg_digest") if isinstance(lc_doc, dict) else None), bool(rd and phase == "sealed" and bool(wexit))
    if reuse_ef:
        ef_doc, ef_err = _read_arg_json(ef_p, "exit_fact")
        if ef_err or not isinstance(ef_doc, dict) or not sealed:
            return _dump({"ok": False, "status": "blocked:missing_or_invalid_exit_fact"}, 2)
        if not (v := _c.validate_exit_fact(ef_doc, expected_run_id=rid, expected_attempt_id=str(cfg["attempt_id"]), expected_launch_cfg_digest=str(lc_dig or ""), expected_run_dir=rdir, expected_writer_exited_at=wexit, allowed_protocols=frozenset({"shared_v2"})))[0]:
            return _dump({"ok": False, "status": f"blocked:{v[1] or 'invalid_exit_fact'}"}, 2)
        sr, ec, es, status, should_run, exit_fact = str(ef_doc.get("service_result") or "success"), str(ef_doc.get("exit_code") or "exited"), str(ef_doc.get("exit_status") or "0"), "completed", bool(cfg.get("auto_u_local") is True and rdir.is_dir()), ef_doc
    else:
        eok = sr == "success" and es in ("", "0") and ec in ("", "exited")
        status = "completed" if (eok and sealed) else ("stopped" if (ec == "killed" or es in ("15", "SIGTERM", "143")) else "failed")
        should_run = bool(status == "completed" and cfg.get("auto_u_local") is True and rdir.is_dir())
        exit_fact = {"schema": "u-local-exit-fact-v1", "run_id": rid, "attempt_id": cfg["attempt_id"], "unit_name": cfg["unit_name"], "run_dir": _c.norm_abs_path_str(rdir), "state_root": _c.norm_abs_path_str(sroot), "service_result": sr, "exit_code": ec, "exit_status": es, "phase": phase, "box_stopped": bstop, "writer_exited_at": wexit, "exit_ok": eok, "verified_sealed": sealed, "status": status, "generation_protocol": "shared_v2" if (should_run and lc_err is None and isinstance(lc_doc, dict)) else "unknown", "launch_cfg_digest": lc_dig, "recorded_at": round(time.time(), 3)}
        _c.atomic_write_json(ef_p, exit_fact, mode=0o600)
    proto, pub_dir = ("shared_v2" if (should_run and lc_err is None and isinstance(lc_doc, dict)) else "unknown"), rdir / "u-local"
    u_info: dict[str, Any] = {"attempted": False, "engine": "trajectory_ops_scheme_a", "status": "skipped", "contract_version": "v2" if proto == "shared_v2" else None, "generation_protocol": proto, "reused_candidate": False, "generation_id": None, "preserved_existing_generation": False, "publish_pending": False, "lock_busy": False, "revoked": False, "u_local_dir": None, "dev_brief_next_path": None, "published_brief_path": None, "prior_u_local_dir": None, "prior_u_local_dirs": [], "tree_next_path": None, "tree_apply_status": "skipped", "save_assets": bool(cfg.get("save_assets", True) and cfg.get("auto_u_local")), "assets_status": "skipped"}
    if should_run:
        u_info["attempted"] = True
        if proto == "shared_v2" and isinstance(lc_doc, dict):
            if pdirs := [str(p) for p in (lc_doc.get("prior_u_local_dirs") or ()) if str(p)]:
                u_info["prior_u_local_dir"], u_info["prior_u_local_dirs"] = pdirs[0], pdirs
            gl = Path(cfg.get("gen_lock_path") or lc_doc.get("gen_lock_path") or (rdir.parent / f"{rdir.name}.meta/.u-local.gen.lock"))
            gl.parent.mkdir(parents=True, exist_ok=True)
            os.close(os.open(str(gl), os.O_RDWR | os.O_CREAT, 0o600))
            rem, lw = max(1.0, budget - (time.monotonic() - t0)), (float(a.gen_lock_timeout_sec) if a.gen_lock_timeout_sec is not None else max(1.0, budget - (time.monotonic() - t0) - 10.0))
            try:
                cdoc = _ul.ensure_shared_u_local_candidate(run_id=rid, candidate_dir=Path(cfg.get("candidate_dir") or (mdir / "u-local-candidate")), gen_lock_path=gl, state_root=sroot, launch_context=lc_doc, exit_fact=exit_fact, blocking_timeout_sec=(None if non_block else min(lw, rem)), total_budget_sec=rem, non_blocking=non_block, allowed_prior_roots=[Path(cfg["output_root"]).resolve()] if cfg.get("output_root") else None, darvin_online_receipt_path=_ul.discover_protected_darvin_online_receipt(rid, state_root=sroot) if str(cfg.get("task") or "") == "darvin" else None, publish_run_dir=rdir, publish_handoff_dir=mdir)
                if reuse_ef and cdoc.get("lock_busy") is True:
                    return _dump({"status": "skipped_in_progress", "lock_busy": True})
                pres = cdoc.get("publish_result") if isinstance(cdoc.get("publish_result"), dict) else {}
                u_info.update(reused_candidate=bool(cdoc.get("reused_candidate")), generation_id=cdoc.get("generation_id") or pres.get("generation_id"))
                if cdoc.get("status") in ("ok", "degraded") and pres.get("ok") is True:
                    u_info.update({k: pres.get(k) for k in ("dev_brief_next_path", "published_brief_path", "tree_next_path")}, status=str(cdoc.get("status") or "ok"), u_local_dir=pres.get("u_local_dir") or str(pub_dir), tree_apply_status=str(pres.get("tree_apply_status") or "skipped"), assets_status=str(pres.get("assets_status") or "skipped"), preserved_existing_generation=bool(pres.get("preserved_existing_generation")), revoked=bool(pres.get("revoked")), publish_pending=bool(pres.get("publish_pending", False)))
                else:
                    ec_s = str(pres.get("error_code") or cdoc.get("blocked_reason") or "")
                    busy = bool(cdoc.get("lock_busy") or ec_s in ("gen_lock_busy", "gen_lock_busy_timeout"))
                    rev = bool(pres.get("revoked") or cdoc.get("revoked") or ec_s in ("publication_revoked", "revoked", "tree_revoked", "invalid_publish_state_file"))
                    term = rev or ec_s in ("publish_pending_cancelled", "auto_u_local_disabled", "missing_exit_fact") or ec_s.startswith(("invalid_exit_fact:", "invalid_launch_context:", "unsealed_run_rejected:"))
                    u_info.update(publish_pending=False if term else bool(pres.get("publish_pending", cdoc.get("publish_pending", busy))), lock_busy=busy, preserved_existing_generation=bool(pres.get("preserved_existing_generation")), revoked=rev, status=f"blocked:{ec_s}" if ec_s else "blocked:u_local_failed", **{k: str(pres[k]) for k in ("tree_apply_status", "assets_status") if pres.get(k)})
            except Exception as exc:
                u_info.update(publish_pending=False, status=f"error:{type(exc).__name__}")
        else:
            pg = _l.resolve_u_local_generation(pub_dir, allow_legacy_flat=True)
            u_info.update(contract_version="unknown", status="blocked:capabilities_probe_unknown", preserved_existing_generation=((Path(pg["payload_dir"]) if pg["ok"] and pg["payload_dir"] else pub_dir) / "TREE_NEXT.md").is_file())
    rcpt = {"schema": "rsi-post-run-receipt-v1", "attempt_id": cfg["attempt_id"], "run_id": rid, "status": status, "phase": phase, "u_local_contract_version": u_info.get("contract_version"), "generation_protocol": u_info.get("generation_protocol"), "publish_pending": bool(u_info.get("publish_pending")), "lock_busy": bool(u_info.get("lock_busy")), "reused_candidate": bool(u_info.get("reused_candidate")), "generation_id": u_info.get("generation_id"), "preserved_existing_generation": bool(u_info.get("preserved_existing_generation")), "summary": {"enabled": bool(cfg.get("auto_u_local")), "status": u_info["status"]}, "tree_writeback": {"enabled": bool(cfg.get("update_tree_if_uncontested")), "status": u_info["tree_apply_status"]}, "save_assets": {"enabled": bool(cfg.get("save_assets", True) and cfg.get("auto_u_local")), "status": u_info["assets_status"]}, "notify": {"enabled": bool(cfg.get("notify_on_complete")), "status": "sent" if cfg.get("notify_on_complete") else "skipped"}, "recorded_at": round(time.time(), 3)}
    _c.atomic_write_json(mdir / "post_run_receipt.json", rcpt, mode=0o600)
    if cfg.get("notify_on_complete") and not (reuse_ef and (mdir / "completion_event.json").is_file()):
        ev = {"event_id": f"evt-{uuid.uuid4().hex[:10]}", "run_id": rid, "line": cfg["line"], "target_id": cfg["target_id"], "target_name": cfg["target_name"], "attempt_id": cfg["attempt_id"], "unit_name": cfg["unit_name"], "status": status, "phase": phase, "service_result": sr, "exit_code": ec, "exit_status": es, "u_local": u_info, "created_at": round(time.time(), 3), "read": False}
        _c.atomic_write_json(mdir / "completion_event.json", ev, mode=0o600)
        if cfg.get("alerts_path"):
            ap = Path(cfg["alerts_path"])
            with _c.file_lock(ap.parent / f".{ap.name}.lock", chmod_parent=False):
                _c.append_private_jsonl(ap, ev, sort_keys=False)
    return _dump(rcpt)

def _cmd_post_run_revoke(a: argparse.Namespace) -> int:
    return _dump(_l.revoke_post_run_publication(a.u_local_dir, target=a.target, reason=a.reason, attempt_id=a.attempt_id, actor=a.actor))

_CLI_SPECS = (
    ("capabilities", _cmd_capabilities, (), ()),
    ("rescue", _cmd_rescue, (("--state-root", {"type": Path, "default": _c.DEFAULT_STATE_ROOT}), ("--live-lake-root", {"type": Path, "default": _c.DEFAULT_LIVE_LAKE_ROOT}), ("--research-lake-root", {"type": Path, "default": _c.DEFAULT_RESEARCH_LAKE_ROOT}), ("--lane", {"choices": ["live", "research_dev", "all"], "default": "all"}), ("--dry-run", {"action": "store_true"}), ("--bwlimit", {"type": int, "default": 50000}), ("--protect-run-id", {"action": "append", "default": []})), ()),
    ("audit-receipts", _cmd_audit_receipts, (("--run-id", {"action": "append", "required": True}), ("--state-root", {"type": Path, "default": _c.DEFAULT_STATE_ROOT})), ()),
    ("u-local", _cmd_u_local, (("--run-id", {"required": True}), ("--output-dir", {"type": Path, "required": True}), ("--state-root", {"type": Path, "default": _c.DEFAULT_STATE_ROOT}), ("--lane", {"choices": sorted(_c.VALID_LANES), "default": None}), ("--proposals-json", {"type": Path, "default": None}), ("--research-arm", {"choices": ["control", "treatment"], "default": None}), ("--preregistration-path", {"type": Path, "default": None}), ("--expected-prereg-sha256", {"default": None}), ("--u-local-enabled", {"action": "store_true"}), ("--research-mount", {"action": "append", "default": []}), ("--allow-fixture-preregistration", {"action": "store_true"}), ("--darvin-online-receipt", {"type": Path, "default": None}), ("--epsilon-dev", {"type": float, "default": None}), ("--tech-memory-mode", {"choices": sorted(VALID_TECH_MEMORY_MODES)}), ("--prior-u-local-dir", {"action": "append", "default": []}), ("--allowed-prior-root", {"action": "append", "default": []}), ("--llm-endpoint", {"default": None}), ("--llm-model", {"default": None}), ("--llm-cmd", {"default": None}), ("--llm-timeout-sec", {"type": float, "default": None}), ("--agent-timeout-sec", {"type": float, "default": AGENT_TIMEOUT_SEC}), ("--deny-list", {"type": Path, "default": None}), ("--frozen-tree-path", {"type": Path, "default": None}), ("--frozen-memory-manifest", {"type": Path, "default": None}), ("--attempt-id", {"default": None}), ("--launch-context", {"type": Path, "default": None}), ("--exit-fact", {"type": Path, "default": None}), ("--gen-lock", {"type": Path, "default": None}), ("--gen-lock-timeout-sec", {"type": float, "default": None}), ("--total-budget-sec", {"type": float, "default": None}), ("--publish-run-dir", {"type": Path, "default": None}), ("--publish-handoff-dir", {"type": Path, "default": None})), ((("--save-assets", {"dest": "save_assets", "action": "store_true", "default": None}), ("--no-save-assets", {"dest": "save_assets", "action": "store_false"})), (("--explicit-prior-mode", {"dest": "explicit_prior_mode", "action": "store_true", "default": None}), ("--no-explicit-prior-mode", {"dest": "explicit_prior_mode", "action": "store_false"})))),
    ("u-local-publish", _cmd_u_local_publish, (("--candidate-dir", {"type": Path, "required": True}), ("--launch-context", {"type": Path, "required": True}), ("--exit-fact", {"type": Path, "required": True}), ("--state-root", {"type": Path, "default": _c.DEFAULT_STATE_ROOT}), ("--run-dir", {"type": Path, "required": True}), ("--handoff-dir", {"type": Path, "required": True}), ("--allowed-prior-root", {"action": "append", "default": []}), ("--expected-generation-id", {"default": None})), ()),
    ("u-local-digest", _cmd_u_local_digest, (("--launch-context", {"type": Path, "required": True}),), ()),
    ("housekeep", _cmd_housekeep, (("--lane", {"choices": sorted(_c.VALID_LANES), "default": "live"}), ("--state-root", {"type": Path, "default": _c.DEFAULT_STATE_ROOT}), ("--live-lake-root", {"type": Path, "default": _c.DEFAULT_LIVE_LAKE_ROOT}), ("--research-lake-root", {"type": Path, "default": _c.DEFAULT_RESEARCH_LAKE_ROOT}), ("--bwlimit", {"type": int, "default": 50000}), ("--worker-host", {"action": "append", "default": []}), ("--protect-run-id", {"action": "append", "default": []}), ("--tech-memory-mode", {"choices": sorted(VALID_TECH_MEMORY_MODES), "default": None}), ("--llm-endpoint", {"default": None}), ("--llm-model", {"default": None}), ("--llm-timeout-sec", {"type": float, "default": None}), ("--skip-u-local", {"action": "store_true"}), ("--dry-run", {"action": "store_true"}), ("--cleanup-min-age-days", {"type": float, "default": _hk.HARD_MIN_CLEANUP_AGE_DAYS}), ("--lock-path", {"type": Path, "default": None}), ("--cleanup-lock-root", {"type": Path, "default": None}), ("--status-path", {"type": Path, "default": None}), ("--audit-log-path", {"type": Path, "default": None}), ("--u-local-root", {"type": Path, "default": None})), ((("--cleanup-dry-run", {"action": "store_true", "default": False}), ("--execute-cleanup", {"action": "store_true", "default": False})),)),
    ("merge-memory", _cmd_merge_memory, (("--sources-json", {"type": Path, "default": None}), ("--output-dir", {"type": Path, "default": None}), ("--expected-lane", {"default": "live"}), ("--expected-task", {"default": None}), ("--expected-ruler-id", {"default": None}), ("--state-root", {"type": Path, "default": None}), ("--allowed-source-root", {"action": "append", "default": []}), ("--max-tree-bytes", {"type": int, "default": _mm.DEFAULT_MAX_TREE_BYTES}), ("--no-single-source-reuse", {"action": "store_true"}), ("--verify-tree", {"type": Path, "default": None})), ()),
    ("post-run-hook", _cmd_post_run_hook, (("--config", {"required": True}), ("--gen-lock-timeout-sec", {"type": float, "default": None}), ("--total-budget-sec", {"type": float, "default": 240.0}), ("--reuse-existing-exit-fact", {"action": "store_true"}), ("--non-blocking", {"action": "store_true"})), ()),
    ("post-run-revoke", _cmd_post_run_revoke, (("--u-local-dir", {"type": Path, "required": True}), ("--target", {"choices": sorted(_l.VALID_REVOKE_TARGETS), "default": "all"}), ("--reason", {"required": True}), ("--attempt-id", {"default": None}), ("--actor", {"default": "operator"})), ()),
)

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="trajectory-ops", description="Trajectory operations CLI")
    sub = p.add_subparsers(dest="command", required=True)
    for name, fn, args_spec, mut_groups in _CLI_SPECS:
        sp = sub.add_parser(name)
        for flag, kw in args_spec:
            sp.add_argument(flag, **kw)
        for grp in mut_groups:
            mg = sp.add_mutually_exclusive_group()
            for flag, kw in grp:
                mg.add_argument(flag, **kw)
        sp.set_defaults(func=fn)
    return p

def main(argv: list[str] | None = None) -> int:
    return int((args := build_parser().parse_args(argv)).func(args))

if __name__ == "__main__":
    raise SystemExit(main())
