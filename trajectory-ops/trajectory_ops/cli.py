"""Module 5e: Unified CLI entrypoint for trajectory operations (post-Codex hardened).

Hardening implemented:
- Passes `--lane`, `--research-mount`, and G6 Research arm gate args into `u-local`.
- Adds `--lane live|research_dev|all` to `rescue` for physically separated lane archival & manifests.
- Zero plaintext leakage on malformed proposal JSON errors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import time
from typing import Any
import uuid

from .agent_tree import AGENT_TIMEOUT_SEC
from .auto_housekeeper import (
    DEFAULT_WORKER_HOSTS,
    HARD_MIN_CLEANUP_AGE_DAYS,
    run_housekeeper_tick,
    validate_cleanup_min_age_days,
)
from .common import (
    DEFAULT_LIVE_LAKE_ROOT,
    DEFAULT_RESEARCH_LAKE_ROOT,
    DEFAULT_STATE_ROOT,
    VALID_LANES,
    atomic_write_json,
    compute_launch_cfg_digest,
    file_lock,
    norm_abs_path_str,
    read_json_object,
    strict_json_loads,
)
from .memory_merge import (
    DEFAULT_MAX_TREE_BYTES,
    merge_memory_from_paths,
    verify_merged_memory_bundle,
)
from .note_bundle import (
    VALID_TECH_MEMORY_MODES,
    resolve_tech_memory_mode,
)
from .post_run_ledger import VALID_REVOKE_TARGETS, resolve_u_local_generation, revoke_post_run_publication
from .receipts import inspect_run_receipts
from .rulers import backtrack_run_eval_rulers
from .sidecar import LocalAndSshTransport, run_sidecar_archive
from .u_local import (
    U_LOCAL_CONTRACT_VERSION,
    ResearchArmGate,
    discover_protected_darvin_online_receipt,
    ensure_shared_u_local_candidate,
    publish_candidate_to_run_dir,
    run_u_local,
    validate_exit_fact,
)

CLI_VERSION = "0.2.0"
CLI_CAPABILITIES_SCHEMA = "trajectory-ops-capabilities-v1"
CLI_CAPABILITIES: tuple[str, ...] = (
    "u_local_shared_candidate_v2",
    "u_local_launch_context_v1",
    "u_local_exit_fact_v1",
    "u_local_exit_protocol_v2",
    "u_local_gen_lock_v1",
    "u_local_publish_from_candidate_v1",
    "u_local_publish_reverify_v2",
    "u_local_deadline_budget_v1",
    "u_local_host_settlement_splice_v1",
    "u_local_single_repair_v1",
    "u_local_revocation_v2",
    "u_local_post_run_hook_v1",
)
U_LOCAL_V2_FLAGS: tuple[str, ...] = (
    "--launch-context",
    "--exit-fact",
    "--gen-lock",
    "--gen-lock-timeout-sec",
    "--total-budget-sec",
    "--publish-run-dir",
    "--publish-handoff-dir",
    "--explicit-prior-mode",
    "--no-explicit-prior-mode",
    "--frozen-tree-path",
    "--frozen-memory-manifest",
    "--attempt-id",
    "--save-assets",
    "--no-save-assets",
    "--agent-timeout-sec",
)


def _cmd_rescue(args: argparse.Namespace) -> int:
    tx = LocalAndSshTransport(bwlimit_kbps=args.bwlimit)
    lane_filter = None if args.lane == "all" else args.lane
    manifest = run_sidecar_archive(
        state_root=args.state_root,
        live_lake_root=args.live_lake_root,
        research_lake_root=args.research_lake_root,
        transport=tx,
        protected_run_ids=set(args.protect_run_id),
        lane_filter=lane_filter,
        dry_run=args.dry_run,
    )
    print(
        json.dumps(
            {
                "dry_run": manifest["dry_run"],
                "lane_filter": lane_filter,
                "totals": manifest["totals"],
                "error_count": len(manifest["errors"]),
            },
            indent=2,
        )
    )
    return 0 if not manifest["errors"] else 1


def _cmd_audit_receipts(args: argparse.Namespace) -> int:
    results: list[dict[str, Any]] = []
    for rid in args.run_id:
        rec = inspect_run_receipts(rid, state_root=args.state_root)
        rul = backtrack_run_eval_rulers(rid, state_root=args.state_root)
        results.append(
            {
                "run_id": rid,
                "lane": rul["lane"],
                "task": rul["task"],
                "current_ruler_id": rul["current_ruler_id"],
                "receipt": rec,
                "ruler_summary": rul["summary"],
            }
        )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


def _build_research_gate_from_args(args: argparse.Namespace) -> ResearchArmGate | None:
    if args.research_arm and args.preregistration_path and args.expected_prereg_sha256:
        return ResearchArmGate(
            arm=args.research_arm,
            preregistration_path=Path(args.preregistration_path),
            expected_preregistration_sha256=args.expected_prereg_sha256,
            u_local_enabled=bool(args.u_local_enabled),
            allow_live_export=False,
            is_fixture_preregistration=bool(args.allow_fixture_preregistration),
        )
    return None


def _compute_package_sha256() -> str:
    """Deterministic SHA256 digest of trajectory_ops/*.py for exact version binding."""
    pkg_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for p in sorted(pkg_dir.glob("*.py")):
        if p.is_file() and not p.is_symlink():
            h.update(f"{p.name}\0".encode("utf-8"))
            h.update(p.read_bytes())
            h.update(b"\0")
    return h.hexdigest()


def _cmd_capabilities(args: argparse.Namespace) -> int:
    print(
        json.dumps(
            {
                "schema": CLI_CAPABILITIES_SCHEMA,
                "cli_version": CLI_VERSION,
                "u_local_contract_version": U_LOCAL_CONTRACT_VERSION,
                "u_local_layout": "generations_v1",
                "current_pointer_schema": "u-local-current-v1",
                "package_sha256": _compute_package_sha256(),
                "capabilities": list(CLI_CAPABILITIES),
                "u_local_flags": list(U_LOCAL_V2_FLAGS),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _read_non_symlink_json_arg(path: Path, label: str) -> tuple[dict[str, Any] | None, str | None]:
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        return None, f"{label}_missing_or_symlink"
    try:
        return read_json_object(p), None
    except Exception:
        return None, f"{label}_parse_failed"


def _cmd_u_local_digest(args: argparse.Namespace) -> int:
    doc, err = _read_non_symlink_json_arg(args.launch_context, "launch_context")
    if err is not None or doc is None:
        print(json.dumps({"ok": False, "error": err or "launch_context_invalid"}, ensure_ascii=False, indent=2))
        return 2
    try:
        digest = compute_launch_cfg_digest(doc)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2
    print(json.dumps({"ok": True, "launch_cfg_digest": digest}, ensure_ascii=False, indent=2))
    return 0


def _cmd_u_local_publish(args: argparse.Namespace) -> int:
    lc_doc, lc_err = _read_non_symlink_json_arg(args.launch_context, "launch_context")
    if lc_err is not None or lc_doc is None:
        print(json.dumps({"ok": False, "error_code": lc_err or "launch_context_invalid"}, ensure_ascii=False, indent=2))
        return 2
    ef_doc, ef_err = _read_non_symlink_json_arg(args.exit_fact, "exit_fact")
    if ef_err is not None or ef_doc is None:
        print(json.dumps({"ok": False, "error_code": ef_err or "exit_fact_invalid"}, ensure_ascii=False, indent=2))
        return 2
    allowed_priors = [Path(p) for p in args.allowed_prior_root] if args.allowed_prior_root else None
    res = publish_candidate_to_run_dir(
        args.candidate_dir,
        run_dir=args.run_dir,
        handoff_dir=args.handoff_dir,
        state_root=args.state_root,
        launch_context=lc_doc,
        exit_fact=ef_doc,
        allowed_prior_roots=allowed_priors,
        expected_generation_id=args.expected_generation_id,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok") is True else 2


def _resolve_cli_llm_config(mode: str, args: argparse.Namespace) -> tuple[str | None, str | None, float]:
    """Lazy-import legacy LLM runtime config ONLY for llm/deterministic modes (zero note_synthesizer import in agent/off)."""
    if mode in ("agent", "off"):
        return None, None, 180.0
    from .note_synthesizer import resolve_llm_runtime_config

    return resolve_llm_runtime_config(
        llm_endpoint=args.llm_endpoint,
        llm_model=args.llm_model,
        llm_timeout_sec=args.llm_timeout_sec,
    )


def _cross_check_cli_args_against_launch_context(args: argparse.Namespace, lc_doc: dict[str, Any]) -> str | None:
    """NEW-P0-2: Fail closed if explicitly supplied CLI flags conflict with frozen `u_local_launch.json`."""
    if args.explicit_prior_mode is not None and bool(args.explicit_prior_mode) != lc_doc.get("explicit_prior_mode"):
        return "cli_launch_context_explicit_prior_mode_mismatch"
    if args.save_assets is not None and bool(args.save_assets) != lc_doc.get("save_assets"):
        return "cli_launch_context_save_assets_mismatch"
    if args.attempt_id is not None and str(args.attempt_id) != str(lc_doc.get("attempt_id") or ""):
        return "cli_launch_context_attempt_id_mismatch"
    if args.frozen_tree_path is not None:
        lc_ft = lc_doc.get("frozen_tree_path")
        if not isinstance(lc_ft, str) or norm_abs_path_str(args.frozen_tree_path) != norm_abs_path_str(lc_ft):
            return "cli_launch_context_frozen_tree_mismatch"
    if args.frozen_memory_manifest is not None:
        lc_fm = lc_doc.get("frozen_memory_manifest_path")
        if not isinstance(lc_fm, str) or norm_abs_path_str(args.frozen_memory_manifest) != norm_abs_path_str(lc_fm):
            return "cli_launch_context_frozen_manifest_mismatch"
    if args.prior_u_local_dir:
        cli_priors = [norm_abs_path_str(p) for p in args.prior_u_local_dir]
        lc_priors = lc_doc.get("prior_u_local_dirs")
        if not isinstance(lc_priors, list) or cli_priors != [norm_abs_path_str(p) for p in lc_priors]:
            return "cli_launch_context_prior_dirs_mismatch"
    return None


def _cmd_u_local(args: argparse.Namespace) -> int:
    try:
        tech_memory_mode = resolve_tech_memory_mode(args.tech_memory_mode)
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    allowed_priors = [Path(p) for p in args.allowed_prior_root] if args.allowed_prior_root else None

    # v2 shared-candidate path when --launch-context is passed (used by post-run hook)
    if args.launch_context is not None:
        lc_doc, lc_err = _read_non_symlink_json_arg(args.launch_context, "launch_context")
        if lc_err is not None or lc_doc is None:
            print(json.dumps({"status": "blocked", "blocked_reason": lc_err or "launch_context_invalid"}))
            return 2
        mismatch = _cross_check_cli_args_against_launch_context(args, lc_doc)
        if mismatch is not None:
            print(json.dumps({"status": "blocked", "blocked_reason": mismatch}))
            return 2
        if args.exit_fact is None:
            print(json.dumps({"status": "blocked", "blocked_reason": "missing_exit_fact"}))
            return 2
        ef_doc, ef_err = _read_non_symlink_json_arg(args.exit_fact, "exit_fact")
        if ef_err is not None or ef_doc is None:
            print(json.dumps({"status": "blocked", "blocked_reason": ef_err or "exit_fact_invalid"}))
            return 2
        gen_lock_p = args.gen_lock
        if gen_lock_p is None:
            raw_gl = lc_doc.get("gen_lock_path")
            if not isinstance(raw_gl, str) or not raw_gl.strip():
                print(json.dumps({"status": "blocked", "blocked_reason": "missing_gen_lock_path"}))
                return 2
            gen_lock_p = Path(raw_gl)
        report = ensure_shared_u_local_candidate(
            run_id=args.run_id,
            candidate_dir=args.output_dir,
            gen_lock_path=gen_lock_p,
            state_root=args.state_root,
            launch_context=lc_doc,
            exit_fact=ef_doc,
            blocking_timeout_sec=args.gen_lock_timeout_sec,
            total_budget_sec=args.total_budget_sec,
            non_blocking=False,
            agent_timeout_sec=args.agent_timeout_sec,
            allowed_prior_roots=allowed_priors,
            darvin_online_receipt_path=args.darvin_online_receipt,
            deny_list_path=args.deny_list,
            publish_run_dir=args.publish_run_dir,
            publish_handoff_dir=args.publish_handoff_dir,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report.get("status") not in ("ok", "degraded"):
            return 2
        if args.publish_run_dir is not None:
            pub_res = report.get("publish_result")
            if not isinstance(pub_res, dict) or pub_res.get("ok") is not True:
                return 2
        return 0

    proposals = None
    proposals_path: Path | None = None
    if args.proposals_json:
        proposals_path = Path(args.proposals_json)
        try:
            raw = strict_json_loads(proposals_path.read_text(encoding="utf-8"))
        except Exception:
            print(json.dumps({"status": "blocked", "blocked_reason": "proposals_json_parse_failed"}))
            return 2
        if not isinstance(raw, list):
            print(json.dumps({"status": "blocked", "blocked_reason": "proposals_json_not_list"}))
            return 2
        proposals = raw

    arm_gate = _build_research_gate_from_args(args)
    llm_cmd_hook = shlex.split(args.llm_cmd) if args.llm_cmd else None
    eff_llm_endpoint, eff_llm_model, eff_llm_timeout = _resolve_cli_llm_config(tech_memory_mode, args)
    report = run_u_local(
        args.run_id,
        output_dir=args.output_dir,
        state_root=args.state_root,
        expected_lane=args.lane,
        proposals=proposals,
        proposals_path=proposals_path,
        research_arm_gate=arm_gate,
        research_mounted_paths=[Path(p) for p in (args.research_mount or [])],
        allow_fixture_preregistration=bool(args.allow_fixture_preregistration),
        darvin_online_receipt_path=args.darvin_online_receipt,
        epsilon_dev=args.epsilon_dev,
        tech_memory_mode=tech_memory_mode,
        prior_u_local_dirs=[Path(p) for p in (args.prior_u_local_dir or [])],
        allowed_prior_roots=allowed_priors,
        llm_endpoint=eff_llm_endpoint,
        llm_model=eff_llm_model,
        llm_command_hook=llm_cmd_hook,
        llm_timeout_sec=eff_llm_timeout,
        agent_timeout_sec=args.agent_timeout_sec,
        deny_list_path=args.deny_list,
        save_assets=args.save_assets,
        explicit_prior_mode=bool(args.explicit_prior_mode),
        frozen_tree_path=args.frozen_tree_path,
        frozen_memory_manifest_path=args.frozen_memory_manifest,
        attempt_id=args.attempt_id,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report.get("status") in ("ok", "degraded") else 2


def _cmd_housekeep(args: argparse.Namespace) -> int:
    # MF #1: Hard 7.0-day floor & finite check in CLI before touching execution layer
    try:
        validated_days = validate_cleanup_min_age_days(args.cleanup_min_age_days)
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    hosts = tuple(args.worker_host) if args.worker_host else DEFAULT_WORKER_HOSTS
    execute_cleanup = bool(args.execute_cleanup and not args.cleanup_dry_run and not args.dry_run)
    try:
        eff_tech_mode = resolve_tech_memory_mode(args.tech_memory_mode)
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    eff_llm_endpoint, eff_llm_model, eff_llm_timeout = _resolve_cli_llm_config(eff_tech_mode, args)
    status = run_housekeeper_tick(
        lane=args.lane,
        state_root=args.state_root,
        live_lake_root=args.live_lake_root,
        research_lake_root=args.research_lake_root,
        worker_hosts=hosts,
        extra_protected_run_ids=set(args.protect_run_id),
        bwlimit_kbps=args.bwlimit,
        tech_memory_mode=eff_tech_mode,
        llm_endpoint=eff_llm_endpoint,
        llm_model=eff_llm_model,
        llm_timeout_sec=eff_llm_timeout,
        run_u_local_enabled=not args.skip_u_local,
        dry_run=bool(args.dry_run),
        execute_cleanup=execute_cleanup,
        cleanup_min_age_days=validated_days,
        lock_path=args.lock_path,
        cleanup_lock_root=args.cleanup_lock_root,
        status_path=args.status_path,
        audit_log_path=args.audit_log_path,
        u_local_root=args.u_local_root,
    )
    print(json.dumps(status, ensure_ascii=False, indent=2))
    return 0 if status.get("status") in ("ok", "skipped_locked") else 1


def _load_sources_spec(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw = strict_json_loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return raw, {}
    if isinstance(raw, dict) and isinstance(raw.get("sources"), list):
        return raw["sources"], raw
    raise ValueError("sources_json_must_be_list_or_object_with_sources")


def _cmd_merge_memory(args: argparse.Namespace) -> int:
    allowed_roots = [Path(p) for p in args.allowed_source_root] if args.allowed_source_root else None
    if args.verify_tree is not None:
        exp_sources = None
        exp_ruler = args.expected_ruler_id
        exp_task = args.expected_task
        exp_lane = args.expected_lane
        if args.sources_json is not None:
            try:
                exp_sources, meta = _load_sources_spec(args.sources_json)
                if exp_ruler is None and meta.get("expected_ruler_id"):
                    exp_ruler = str(meta["expected_ruler_id"])
                if exp_task is None and meta.get("expected_task"):
                    exp_task = str(meta["expected_task"])
            except Exception as exc:
                print(json.dumps({"ok": False, "errors": [str(exc)]}, ensure_ascii=False, indent=2))
                return 2
        res = verify_merged_memory_bundle(
            args.verify_tree,
            expected_sources=exp_sources,
            expected_ruler_id=exp_ruler,
            expected_lane=exp_lane,
            expected_task=exp_task,
            allowed_roots=allowed_roots,
        )
        out_res = {**res, "volumes": {k: str(v) for k, v in (res.get("volumes") or {}).items()}}
        print(json.dumps(out_res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 2

    if args.sources_json is None:
        print(json.dumps({"status": "blocked", "blocked_reason": "sources_json_required"}))
        return 2
    try:
        sources, meta = _load_sources_spec(args.sources_json)
    except Exception:
        print(json.dumps({"status": "blocked", "blocked_reason": "sources_json_parse_failed"}))
        return 2

    exp_lane = args.expected_lane or str(meta.get("expected_lane") or "live")
    exp_task = args.expected_task if args.expected_task is not None else meta.get("expected_task")
    exp_ruler = args.expected_ruler_id if args.expected_ruler_id is not None else meta.get("expected_ruler_id")
    res = merge_memory_from_paths(
        sources,
        expected_lane=exp_lane,
        expected_task=exp_task,
        expected_ruler_id=exp_ruler,
        state_root=args.state_root,
        allowed_source_roots=allowed_roots,
        max_tree_bytes=args.max_tree_bytes,
        output_dir=args.output_dir,
        allow_single_source_reuse=not bool(args.no_single_source_reuse),
    )
    # Keep stdout structured and concise without dumping huge raw markdown when materialized
    out_doc = dict(res)
    if args.output_dir is not None and "volumes" in out_doc:
        out_doc["volumes"] = [{k: v for k, v in vol.items() if k != "content"} for vol in out_doc["volumes"]]
    print(json.dumps(out_doc, ensure_ascii=False, indent=2))
    return 0 if res.get("status") in ("ok", "empty") else 2


def _cmd_post_run_hook(args: argparse.Namespace) -> int:
    """Unified v2 ExecStopPost executor: exit-fact -> shared candidate/publish -> receipt -> alert."""
    t0 = time.monotonic()
    total_budget = max(1.0, float(args.total_budget_sec))
    try:
        raw_cfg = sys.stdin.read() if str(args.config) == "-" else Path(args.config).read_text(encoding="utf-8")
        cfg = strict_json_loads(raw_cfg)
        if not isinstance(cfg, dict):
            return 2
    except Exception:
        return 2

    reuse_existing_ef = bool(getattr(args, "reuse_existing_exit_fact", False))
    non_blocking_lock = bool(getattr(args, "non_blocking", False))
    svc_res, ex_code, ex_stat = os.environ.get("SERVICE_RESULT", ""), os.environ.get("EXIT_CODE", ""), os.environ.get("EXIT_STATUS", "")
    run_id, run_dir, meta_dir, state_root = str(cfg["run_id"]), Path(cfg["run_dir"]), Path(cfg["meta_dir"]), Path(cfg["state_root"])
    priv_run = state_root / run_id / "RUN.json"
    phase, writer_exited_at, box_stopped = "unknown", None, None
    run_ok = bool(priv_run.is_file() and not priv_run.is_symlink())
    if run_ok:
        try:
            rdoc = read_json_object(priv_run)
            phase, writer_exited_at = str(rdoc.get("phase") or "unknown"), rdoc.get("writer_exited_at")
            if isinstance(rdoc.get("box_stopped"), bool):
                box_stopped = rdoc["box_stopped"]
        except Exception:
            pass

    lc_path = Path(cfg.get("launch_context_path") or (meta_dir / "u_local_launch.json"))
    ef_path = Path(cfg.get("exit_fact_path") or (meta_dir / "u_local_exit.json"))
    lc_doc, lc_err = _read_non_symlink_json_arg(lc_path, "launch_context")
    has_lc = lc_err is None and isinstance(lc_doc, dict)
    lc_digest = cfg.get("launch_cfg_digest") or (lc_doc.get("launch_cfg_digest") if has_lc else None)
    verified_sealed = bool(run_ok and phase == "sealed" and bool(writer_exited_at))

    if reuse_existing_ef:
        ef_existing, ef_err = _read_non_symlink_json_arg(ef_path, "exit_fact")
        if ef_err is not None or not isinstance(ef_existing, dict) or not verified_sealed:
            print(json.dumps({"ok": False, "status": "blocked:missing_or_invalid_exit_fact"}))
            return 2
        ef_ok, ef_v_err = validate_exit_fact(
            ef_existing,
            expected_run_id=run_id,
            expected_attempt_id=str(cfg["attempt_id"]),
            expected_launch_cfg_digest=str(lc_digest or ""),
            expected_run_dir=run_dir,
            expected_writer_exited_at=writer_exited_at,
            allowed_protocols=frozenset({"shared_v2"}),
        )
        if not ef_ok:
            print(json.dumps({"ok": False, "status": f"blocked:{ef_v_err or 'invalid_exit_fact'}"}))
            return 2
        svc_res = str(ef_existing.get("service_result") or "success")
        ex_code = str(ef_existing.get("exit_code") or "exited")
        ex_stat = str(ef_existing.get("exit_status") or "0")
        exit_ok = True
        status = "completed"
        should_run = bool(cfg.get("auto_u_local") is True and run_dir.is_dir())
        gen_proto = "shared_v2" if (should_run and has_lc) else "unknown"
        exit_fact = ef_existing
    else:
        exit_ok = (svc_res == "success" and ex_stat in ("", "0") and ex_code in ("", "exited"))
        status = "completed" if (exit_ok and verified_sealed) else ("stopped" if (ex_code == "killed" or ex_stat in ("15", "SIGTERM", "143")) else "failed")
        should_run = bool(status == "completed" and cfg.get("auto_u_local") is True and run_dir.is_dir())
        gen_proto = "shared_v2" if (should_run and has_lc) else "unknown"
        exit_fact = {
            "schema": "u-local-exit-fact-v1", "run_id": run_id, "attempt_id": cfg["attempt_id"], "unit_name": cfg["unit_name"],
            "run_dir": norm_abs_path_str(run_dir), "state_root": norm_abs_path_str(state_root),
            "service_result": svc_res, "exit_code": ex_code, "exit_status": ex_stat,
            "phase": phase, "box_stopped": box_stopped, "writer_exited_at": writer_exited_at,
            "exit_ok": exit_ok, "verified_sealed": verified_sealed, "status": status,
            "generation_protocol": gen_proto, "launch_cfg_digest": lc_digest, "recorded_at": round(time.time(), 3),
        }
        atomic_write_json(ef_path, exit_fact, mode=0o600)

    pub_dir = run_dir / "u-local"
    u_info: dict[str, Any] = {
        "attempted": False, "engine": "trajectory_ops_scheme_a", "status": "skipped",
        "contract_version": "v2" if gen_proto == "shared_v2" else None, "generation_protocol": gen_proto,
        "reused_candidate": False, "generation_id": None, "preserved_existing_generation": False,
        "publish_pending": False, "revoked": False, "u_local_dir": None, "dev_brief_next_path": None,
        "published_brief_path": None, "prior_u_local_dir": None, "prior_u_local_dirs": [], "tree_next_path": None,
        "tree_apply_status": "skipped", "save_assets": bool(cfg.get("save_assets", True) and cfg.get("auto_u_local")),
        "assets_status": "skipped",
    }

    if should_run:
        u_info["attempted"] = True
        if gen_proto == "shared_v2" and isinstance(lc_doc, dict):
            prior_dirs = [str(p) for p in (lc_doc.get("prior_u_local_dirs") or ()) if str(p)]
            if prior_dirs:
                u_info["prior_u_local_dir"], u_info["prior_u_local_dirs"] = prior_dirs[0], prior_dirs
            cand_dir = Path(cfg.get("candidate_dir") or (meta_dir / "u-local-candidate"))
            glock = Path(cfg.get("gen_lock_path") or lc_doc.get("gen_lock_path") or (run_dir.parent / f"{run_dir.name}.meta" / ".u-local.gen.lock"))
            glock.parent.mkdir(parents=True, exist_ok=True)
            os.close(os.open(str(glock), os.O_RDWR | os.O_CREAT, 0o600))
            rem = max(1.0, total_budget - (time.monotonic() - t0))
            lwait = float(args.gen_lock_timeout_sec) if args.gen_lock_timeout_sec is not None else max(1.0, rem - 10.0)
            try:
                darvin_online_p = (
                    discover_protected_darvin_online_receipt(run_id, state_root=state_root)
                    if str(cfg.get("task") or "") == "darvin"
                    else None
                )
                cdoc = ensure_shared_u_local_candidate(
                    run_id=run_id, candidate_dir=cand_dir, gen_lock_path=glock, state_root=state_root,
                    launch_context=lc_doc, exit_fact=exit_fact,
                    blocking_timeout_sec=(None if non_blocking_lock else min(lwait, rem)),
                    total_budget_sec=rem, non_blocking=non_blocking_lock,
                    allowed_prior_roots=[Path(cfg["output_root"]).resolve()] if cfg.get("output_root") else None,
                    darvin_online_receipt_path=darvin_online_p,
                    publish_run_dir=run_dir, publish_handoff_dir=meta_dir,
                )
                if reuse_existing_ef and cdoc.get("lock_busy") is True:
                    print(json.dumps({"status": "skipped_in_progress", "lock_busy": True}, ensure_ascii=False))
                    return 0
                pres = cdoc.get("publish_result") if isinstance(cdoc.get("publish_result"), dict) else {}
                u_info["reused_candidate"] = bool(cdoc.get("reused_candidate"))
                u_info["generation_id"] = cdoc.get("generation_id") or pres.get("generation_id")
                if cdoc.get("status") in ("ok", "degraded") and pres.get("ok") is True:
                    u_info.update({
                        "status": str(cdoc.get("status") or pres.get("status") or "ok"),
                        "u_local_dir": pres.get("u_local_dir") or str(pub_dir),
                        "dev_brief_next_path": pres.get("dev_brief_next_path"),
                        "published_brief_path": pres.get("published_brief_path"),
                        "tree_next_path": pres.get("tree_next_path"),
                        "tree_apply_status": str(pres.get("tree_apply_status") or "skipped"),
                        "assets_status": str(pres.get("assets_status") or "skipped"),
                        "preserved_existing_generation": bool(pres.get("preserved_existing_generation")),
                        "revoked": bool(pres.get("revoked")),
                        "publish_pending": bool(pres.get("publish_pending", False)),
                    })
                else:
                    busy = bool(
                        cdoc.get("lock_busy") is True
                        or cdoc.get("blocked_reason") == "gen_lock_busy"
                        or pres.get("error_code") == "gen_lock_busy_timeout"
                    )
                    ec = pres.get("error_code") or cdoc.get("blocked_reason") or cdoc.get("error") or cdoc.get("reason")
                    ec_str = str(ec or "")
                    rev = bool(
                        pres.get("revoked")
                        or cdoc.get("revoked")
                        or ec_str in (
                            "publication_revoked",
                            "revoked",
                            "tree_revoked",
                            "source_revoked",
                            "destination_revoked",
                            "invalid_publish_state_file",
                            "destination_invalid_publish_state",
                        )
                    )
                    terminal_no_pending = bool(
                        rev
                        or ec_str in (
                            "publish_pending_cancelled",
                            "destination_pending_cancelled",
                            "auto_u_local_disabled",
                            "missing_exit_fact",
                        )
                        or ec_str.startswith(("invalid_exit_fact:", "invalid_launch_context:", "unsealed_run_rejected:"))
                    )
                    if terminal_no_pending:
                        pub_pending = False
                    elif "publish_pending" in pres:
                        pub_pending = bool(pres["publish_pending"])
                    elif "publish_pending" in cdoc:
                        pub_pending = bool(cdoc["publish_pending"])
                    else:
                        pub_pending = bool(busy)
                    u_info.update({
                        "publish_pending": pub_pending,
                        "preserved_existing_generation": bool(pres.get("preserved_existing_generation")),
                        "revoked": rev, "status": f"blocked:{ec}" if ec else "blocked:u_local_failed",
                    })
                    if pres.get("tree_apply_status"):
                        u_info["tree_apply_status"] = str(pres["tree_apply_status"])
                    if pres.get("assets_status"):
                        u_info["assets_status"] = str(pres["assets_status"])
            except Exception as exc:
                u_info.update({"publish_pending": False, "status": f"error:{type(exc).__name__}"})
        else:
            pub_gen = resolve_u_local_generation(pub_dir, allow_legacy_flat=True)
            pub_payload = Path(pub_gen["payload_dir"]) if (pub_gen["ok"] and pub_gen["payload_dir"] is not None) else pub_dir
            u_info.update({"contract_version": "unknown", "status": "blocked:capabilities_probe_unknown", "preserved_existing_generation": (pub_payload / "TREE_NEXT.md").is_file()})

    post_receipt = {
        "schema": "rsi-post-run-receipt-v1", "attempt_id": cfg["attempt_id"], "run_id": run_id,
        "status": status, "phase": phase, "u_local_contract_version": u_info.get("contract_version"),
        "generation_protocol": u_info.get("generation_protocol"), "publish_pending": bool(u_info.get("publish_pending", False)),
        "reused_candidate": bool(u_info.get("reused_candidate", False)), "generation_id": u_info.get("generation_id"),
        "preserved_existing_generation": bool(u_info.get("preserved_existing_generation", False)),
        "summary": {"enabled": bool(cfg.get("auto_u_local")), "status": u_info["status"]},
        "tree_writeback": {"enabled": bool(cfg.get("update_tree_if_uncontested")), "status": u_info["tree_apply_status"]},
        "save_assets": {"enabled": bool(cfg.get("save_assets", True) and cfg.get("auto_u_local")), "status": u_info["assets_status"]},
        "notify": {"enabled": bool(cfg.get("notify_on_complete")), "status": "sent" if cfg.get("notify_on_complete") else "skipped"},
        "recorded_at": round(time.time(), 3),
    }
    atomic_write_json(meta_dir / "post_run_receipt.json", post_receipt, mode=0o600)

    if cfg.get("notify_on_complete") and not (reuse_existing_ef and (meta_dir / "completion_event.json").is_file()):
        event = {
            "event_id": f"evt-{uuid.uuid4().hex[:10]}", "run_id": run_id, "line": cfg["line"],
            "target_id": cfg["target_id"], "target_name": cfg["target_name"], "attempt_id": cfg["attempt_id"],
            "unit_name": cfg["unit_name"], "status": status, "phase": phase,
            "service_result": svc_res, "exit_code": ex_code, "exit_status": ex_stat,
            "u_local": u_info, "created_at": round(time.time(), 3), "read": False,
        }
        atomic_write_json(meta_dir / "completion_event.json", event, mode=0o600)
        if cfg.get("alerts_path"):
            ap = Path(cfg["alerts_path"])
            ap.parent.mkdir(parents=True, exist_ok=True)
            with file_lock(ap.parent / f".{ap.name}.lock", chmod_parent=False):
                fd = os.open(str(ap), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(event, ensure_ascii=False) + "\n")
                    fh.flush()

    print(json.dumps(post_receipt, ensure_ascii=False, indent=2))
    return 0


def _cmd_post_run_revoke(args: argparse.Namespace) -> int:
    try:
        res = revoke_post_run_publication(
            args.u_local_dir,
            target=args.target,
            reason=args.reason,
            attempt_id=args.attempt_id,
            actor=args.actor,
        )
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="trajectory-ops", description="Trajectory operations CLI")
    sub = p.add_subparsers(dest="command", required=True)

    # capabilities
    p_cap = sub.add_parser("capabilities", help="Report read-only CLI contract version and capabilities JSON")
    p_cap.set_defaults(func=_cmd_capabilities)

    # rescue
    p_res = sub.add_parser("rescue", help="Run G1 external subagent archive sidecar")
    p_res.add_argument("--state-root", type=Path, default=DEFAULT_STATE_ROOT)
    p_res.add_argument("--live-lake-root", type=Path, default=DEFAULT_LIVE_LAKE_ROOT)
    p_res.add_argument("--research-lake-root", type=Path, default=DEFAULT_RESEARCH_LAKE_ROOT)
    p_res.add_argument("--lane", choices=["live", "research_dev", "all"], default="all")
    p_res.add_argument("--dry-run", action="store_true")
    p_res.add_argument("--bwlimit", type=int, default=50000)
    p_res.add_argument("--protect-run-id", action="append", default=[])
    p_res.set_defaults(func=_cmd_rescue)

    # audit-receipts
    p_aud = sub.add_parser("audit-receipts", help="Run G3 receipt & dual-key semantic ruler audit")
    p_aud.add_argument("--run-id", action="append", required=True)
    p_aud.add_argument("--state-root", type=Path, default=DEFAULT_STATE_ROOT)
    p_aud.set_defaults(func=_cmd_audit_receipts)

    # u-local
    p_ul = sub.add_parser("u-local", help="Run structured external U-Local for one run")
    p_ul.add_argument("--run-id", required=True)
    p_ul.add_argument("--output-dir", type=Path, required=True)
    p_ul.add_argument("--state-root", type=Path, default=DEFAULT_STATE_ROOT)
    p_ul.add_argument("--lane", choices=sorted(VALID_LANES), default=None)
    p_ul.add_argument("--proposals-json", type=Path, default=None)
    p_ul.add_argument("--research-arm", choices=["control", "treatment"], default=None)
    p_ul.add_argument("--preregistration-path", type=Path, default=None)
    p_ul.add_argument("--expected-prereg-sha256", default=None)
    p_ul.add_argument("--u-local-enabled", action="store_true")
    p_ul.add_argument("--research-mount", action="append", default=[])
    p_ul.add_argument("--allow-fixture-preregistration", action="store_true")
    p_ul.add_argument("--darvin-online-receipt", type=Path, default=None)
    p_ul.add_argument("--epsilon-dev", type=float, default=None)
    p_ul.add_argument(
        "--tech-memory-mode",
        choices=sorted(VALID_TECH_MEMORY_MODES),
        help="Defaults to TRAJECTORY_OPS_TECH_MEMORY_MODE or deterministic.",
    )
    p_ul.add_argument("--prior-u-local-dir", action="append", default=[])
    p_ul.add_argument("--allowed-prior-root", action="append", default=[])
    p_ul.add_argument("--llm-endpoint", default=None)
    p_ul.add_argument("--llm-model", default=None)
    p_ul.add_argument("--llm-cmd", default=None)
    p_ul.add_argument("--llm-timeout-sec", type=float, default=None)
    p_ul.add_argument(
        "--agent-timeout-sec", type=float, default=AGENT_TIMEOUT_SEC,
        help="Agent wall-clock timeout. TRAJECTORY_OPS_AGENT_CMD may supply a command taking "
        "the prompt on stdin and writing Markdown to {last_message_path}.",
    )
    p_ul.add_argument("--deny-list", type=Path, default=None)
    save_grp = p_ul.add_mutually_exclusive_group()
    save_grp.add_argument("--save-assets", dest="save_assets", action="store_true", default=None)
    save_grp.add_argument("--no-save-assets", dest="save_assets", action="store_false")
    exp_grp = p_ul.add_mutually_exclusive_group()
    exp_grp.add_argument("--explicit-prior-mode", dest="explicit_prior_mode", action="store_true", default=None)
    exp_grp.add_argument("--no-explicit-prior-mode", dest="explicit_prior_mode", action="store_false")
    p_ul.add_argument("--frozen-tree-path", type=Path, default=None)
    p_ul.add_argument("--frozen-memory-manifest", type=Path, default=None)
    p_ul.add_argument("--attempt-id", default=None)
    p_ul.add_argument("--launch-context", type=Path, default=None)
    p_ul.add_argument("--exit-fact", type=Path, default=None)
    p_ul.add_argument("--gen-lock", type=Path, default=None)
    p_ul.add_argument("--gen-lock-timeout-sec", type=float, default=None)
    p_ul.add_argument("--total-budget-sec", type=float, default=None)
    p_ul.add_argument("--publish-run-dir", type=Path, default=None)
    p_ul.add_argument("--publish-handoff-dir", type=Path, default=None)
    p_ul.set_defaults(func=_cmd_u_local)

    # u-local-publish
    p_pub = sub.add_parser(
        "u-local-publish",
        help="Idempotently publish a certified shared U-Local candidate to run_dir/u-local and handoff",
    )
    p_pub.add_argument("--candidate-dir", type=Path, required=True)
    p_pub.add_argument("--launch-context", type=Path, required=True)
    p_pub.add_argument("--exit-fact", type=Path, required=True)
    p_pub.add_argument("--state-root", type=Path, default=DEFAULT_STATE_ROOT)
    p_pub.add_argument("--run-dir", type=Path, required=True)
    p_pub.add_argument("--handoff-dir", type=Path, required=True)
    p_pub.add_argument("--allowed-prior-root", action="append", default=[])
    p_pub.add_argument("--expected-generation-id", default=None)
    p_pub.set_defaults(func=_cmd_u_local_publish)

    # u-local-digest
    p_dig = sub.add_parser(
        "u-local-digest",
        help="Compute canonical launch_cfg_digest for a u_local_launch.json file",
    )
    p_dig.add_argument("--launch-context", type=Path, required=True)
    p_dig.set_defaults(func=_cmd_u_local_digest)

    # housekeep
    p_hk = sub.add_parser(
        "housekeep",
        help="Run low-priority auto-housekeeper tick (active protection, rescue, Scheme A u-local, 7-day cleanup)",
    )
    p_hk.add_argument("--lane", choices=sorted(VALID_LANES), default="live")
    p_hk.add_argument("--state-root", type=Path, default=DEFAULT_STATE_ROOT)
    p_hk.add_argument("--live-lake-root", type=Path, default=DEFAULT_LIVE_LAKE_ROOT)
    p_hk.add_argument("--research-lake-root", type=Path, default=DEFAULT_RESEARCH_LAKE_ROOT)
    p_hk.add_argument("--bwlimit", type=int, default=50000)
    p_hk.add_argument("--worker-host", action="append", default=[])
    p_hk.add_argument("--protect-run-id", action="append", default=[])
    p_hk.add_argument(
        "--tech-memory-mode",
        choices=sorted(VALID_TECH_MEMORY_MODES),
        default=None,
    )
    p_hk.add_argument("--llm-endpoint", default=None)
    p_hk.add_argument("--llm-model", default=None)
    p_hk.add_argument("--llm-timeout-sec", type=float, default=None)
    p_hk.add_argument("--skip-u-local", action="store_true")
    p_hk.add_argument("--dry-run", action="store_true")
    clean_grp = p_hk.add_mutually_exclusive_group()
    clean_grp.add_argument("--cleanup-dry-run", action="store_true", default=False)
    clean_grp.add_argument("--execute-cleanup", action="store_true", default=False)
    p_hk.add_argument("--cleanup-min-age-days", type=float, default=HARD_MIN_CLEANUP_AGE_DAYS)
    p_hk.add_argument("--lock-path", type=Path, default=None)
    p_hk.add_argument("--cleanup-lock-root", type=Path, default=None)
    p_hk.add_argument("--status-path", type=Path, default=None)
    p_hk.add_argument("--audit-log-path", type=Path, default=None)
    p_hk.add_argument("--u-local-root", type=Path, default=None)
    p_hk.set_defaults(func=_cmd_housekeep)

    # merge-memory
    p_mm = sub.add_parser(
        "merge-memory",
        help="Deterministically merge ordered memory sources into TREE.md + volumes/ + MEMORY_MERGE_MANIFEST.json",
    )
    p_mm.add_argument("--sources-json", type=Path, default=None)
    p_mm.add_argument("--output-dir", type=Path, default=None)
    p_mm.add_argument("--expected-lane", default="live")
    p_mm.add_argument("--expected-task", default=None)
    p_mm.add_argument("--expected-ruler-id", default=None)
    p_mm.add_argument("--state-root", type=Path, default=None)
    p_mm.add_argument("--allowed-source-root", action="append", default=[])
    p_mm.add_argument("--max-tree-bytes", type=int, default=DEFAULT_MAX_TREE_BYTES)
    p_mm.add_argument("--no-single-source-reuse", action="store_true")
    p_mm.add_argument("--verify-tree", type=Path, default=None)
    p_mm.set_defaults(func=_cmd_merge_memory)

    # post-run-hook
    p_prh = sub.add_parser(
        "post-run-hook",
        help="Execute unified v2 ExecStopPost lifecycle (exit-fact, shared candidate/publish, receipt, alert)",
    )
    p_prh.add_argument("--config", required=True, help="Frozen hook config JSON path or '-' for stdin")
    p_prh.add_argument("--gen-lock-timeout-sec", type=float, default=None)
    p_prh.add_argument("--total-budget-sec", type=float, default=240.0)
    p_prh.add_argument("--reuse-existing-exit-fact", action="store_true")
    p_prh.add_argument("--non-blocking", action="store_true")
    p_prh.set_defaults(func=_cmd_post_run_hook)

    # post-run-revoke
    p_rev = sub.add_parser(
        "post-run-revoke",
        help="Non-destructively revoke or unlist a post-run publication (tree, assets, pending, or all)",
    )
    p_rev.add_argument("--u-local-dir", type=Path, required=True)
    p_rev.add_argument("--target", choices=sorted(VALID_REVOKE_TARGETS), default="all")
    p_rev.add_argument("--reason", required=True)
    p_rev.add_argument("--attempt-id", default=None)
    p_rev.add_argument("--actor", default="operator")
    p_rev.set_defaults(func=_cmd_post_run_revoke)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
