"""Module 5e: Unified CLI entrypoint for Stage A & Stage B trajectory operations (post-Codex hardened).

Hardening implemented (Must-Fix #2, #5, #9 + Quick-Fix #3):
- Passes `--lane`, `--research-mount`, and G6 Research arm gate args into BOTH `u-local` and `build-stage-b`.
- Rejects empty inputs (neither `--run-id` nor `--legacy-disk3-root`), non-positive limits, and cross-lane mixes.
- Adds `--lane live|research_dev|all` to `rescue` for physically separated lane archival & manifests.
- Zero plaintext leakage on malformed proposal JSON errors.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import sys
from typing import Any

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
    strict_json_loads,
)
from .legacy_pool import DEFAULT_ALLOWED_LEGACY_ROOTS, extract_legacy_disk3_pool
from .memory_merge import (
    DEFAULT_MAX_TREE_BYTES,
    merge_memory_from_paths,
    verify_merged_memory_bundle,
)
from .note_synthesizer import (
    VALID_TECH_MEMORY_MODES,
    resolve_llm_runtime_config,
    resolve_tech_memory_mode,
)
from .pipeline import build_stage_b_pipeline, quarantine_eval_pairs
from .post_run_ledger import VALID_REVOKE_TARGETS, revoke_post_run_publication
from .receipts import inspect_run_receipts
from .rulers import backtrack_run_eval_rulers
from .sidecar import LocalAndSshTransport, run_sidecar_archive
from .u_global import run_u_global
from .u_local import ResearchArmGate, run_u_local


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


def _cmd_u_local(args: argparse.Namespace) -> int:
    try:
        tech_memory_mode = resolve_tech_memory_mode(args.tech_memory_mode)
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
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
    allowed_priors = [Path(p) for p in args.allowed_prior_root] if args.allowed_prior_root else None
    eff_llm_endpoint, eff_llm_model, eff_llm_timeout = resolve_llm_runtime_config(
        llm_endpoint=args.llm_endpoint,
        llm_model=args.llm_model,
        llm_timeout_sec=args.llm_timeout_sec,
    )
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


def _cmd_build_stage_b(args: argparse.Namespace) -> int:
    lane = args.lane
    if not args.run_id and args.legacy_disk3_root is None:
        print(json.dumps({"error": "empty_build_stage_b_inputs_require_run_id_or_legacy_root"}), file=sys.stderr)
        return 2
    if lane == "research_dev" and args.legacy_disk3_root is not None:
        print(json.dumps({"error": "legacy_disk3_root_forbidden_in_research_dev_lane"}), file=sys.stderr)
        return 2
    if args.legacy_disk3_root is not None and (args.legacy_max_files <= 0 or args.legacy_max_lines <= 0):
        print(json.dumps({"error": "legacy_limits_must_be_positive"}), file=sys.stderr)
        return 2
    if args.max_subagent_jobs <= 0:
        print(json.dumps({"error": "max_subagent_jobs_must_be_positive"}), file=sys.stderr)
        return 2

    out: dict[str, Any] = {}
    if args.run_id:
        arm_gate = _build_research_gate_from_args(args)
        out["stage_b_pipeline"] = build_stage_b_pipeline(
            args.run_id,
            lane=lane,
            output_root=args.output_root,
            state_root=args.state_root,
            l0_subagents_root=args.l0_subagents_root,
            u_local_root=args.u_local_root,
            rule0_config_path=args.rule0_config,
            research_arm_gate=arm_gate,
            research_mounted_paths=[Path(p) for p in (args.research_mount or [])],
            allow_fixture_preregistration=bool(args.allow_fixture_preregistration),
            lane_salt=args.lane_salt,
            epsilon_dev=args.epsilon_dev,
            max_subagent_jobs=args.max_subagent_jobs,
            dry_run=args.dry_run,
        )

    if args.legacy_disk3_root is not None:
        allowed_roots = (
            tuple(Path(p) for p in args.allowed_legacy_root)
            if args.allowed_legacy_root
            else DEFAULT_ALLOWED_LEGACY_ROOTS
        )
        out["legacy_pool"] = extract_legacy_disk3_pool(
            args.legacy_disk3_root,
            output_dir=args.output_root / "legacy_pool",
            lane=lane,
            lane_salt=f"{args.lane_salt}-legacy",
            allowed_legacy_roots=allowed_roots,
            max_files=args.legacy_max_files,
            max_lines_per_file=args.legacy_max_lines,
            dry_run=args.dry_run,
        )

    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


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
    eff_llm_endpoint, eff_llm_model, eff_llm_timeout = resolve_llm_runtime_config(
        llm_endpoint=args.llm_endpoint,
        llm_model=args.llm_model,
        llm_timeout_sec=args.llm_timeout_sec,
    )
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
        trigger_stage_b=bool(args.trigger_stage_b),
        rule0_config_path=args.rule0_config,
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


def _cmd_u_global(args: argparse.Namespace) -> int:
    report = run_u_global(
        lane=args.lane,
        stage_b_root=args.stage_b_root,
        output_dir=args.output_dir,
        rule0_config_path=args.rule0_config,
        state_root=args.state_root,
        legacy_pool_dir=args.legacy_pool_dir,
        extra_evidence_paths=[Path(p) for p in (args.extra_evidence or [])],
        lane_salt=args.lane_salt,
        dry_run=args.dry_run,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_quarantine_pairs(args: argparse.Namespace) -> int:
    report = quarantine_eval_pairs(
        args.eval_pairs,
        u_local_root=args.u_local_root,
        state_root=args.state_root,
        run_ids=args.run_id if args.run_id else None,
        invalidated_ruler_ids=args.invalidate_ruler_id,
        output_path=args.output,
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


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
    p = argparse.ArgumentParser(prog="trajectory-ops", description="Stage A/B trajectory operations CLI")
    sub = p.add_subparsers(dest="command", required=True)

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
    p_ul.add_argument("--explicit-prior-mode", action="store_true")
    p_ul.add_argument("--frozen-tree-path", type=Path, default=None)
    p_ul.add_argument("--frozen-memory-manifest", type=Path, default=None)
    p_ul.add_argument("--attempt-id", default=None)
    p_ul.set_defaults(func=_cmd_u_local)

    # build-stage-b
    p_sb = sub.add_parser("build-stage-b", help="Build L1 cache + Stage B L2 views + optional legacy disk3 pool")
    p_sb.add_argument("--lane", choices=sorted(VALID_LANES), required=True)
    p_sb.add_argument("--run-id", action="append", default=[])
    p_sb.add_argument("--output-root", type=Path, required=True)
    p_sb.add_argument("--state-root", type=Path, default=DEFAULT_STATE_ROOT)
    p_sb.add_argument("--l0-subagents-root", type=Path, default=None)
    p_sb.add_argument("--u-local-root", type=Path, default=None)
    p_sb.add_argument("--rule0-config", type=Path, default=None)
    p_sb.add_argument("--research-arm", choices=["control", "treatment"], default=None)
    p_sb.add_argument("--preregistration-path", type=Path, default=None)
    p_sb.add_argument("--expected-prereg-sha256", default=None)
    p_sb.add_argument("--u-local-enabled", action="store_true")
    p_sb.add_argument("--research-mount", action="append", default=[])
    p_sb.add_argument("--allow-fixture-preregistration", action="store_true")
    p_sb.add_argument("--lane-salt", default="stage-b-cli-salt-v1")
    p_sb.add_argument("--epsilon-dev", type=float, default=None)
    p_sb.add_argument("--max-subagent-jobs", type=int, default=64)
    p_sb.add_argument("--legacy-disk3-root", type=Path, default=None)
    p_sb.add_argument("--allowed-legacy-root", action="append", default=[])
    p_sb.add_argument("--legacy-max-files", type=int, default=10)
    p_sb.add_argument("--legacy-max-lines", type=int, default=400)
    p_sb.add_argument("--dry-run", action="store_true")
    p_sb.set_defaults(func=_cmd_build_stage_b)

    # u-global
    p_ug = sub.add_parser("u-global", help="Run cross-problem U-Global engine with compact view & Rule 0 gates")
    p_ug.add_argument("--lane", choices=sorted(VALID_LANES), required=True)
    p_ug.add_argument("--stage-b-root", type=Path, required=True)
    p_ug.add_argument("--output-dir", type=Path, required=True)
    p_ug.add_argument("--rule0-config", type=Path, required=True)
    p_ug.add_argument("--state-root", type=Path, default=DEFAULT_STATE_ROOT)
    p_ug.add_argument("--legacy-pool-dir", type=Path, default=None)
    p_ug.add_argument("--extra-evidence", action="append", default=[])
    p_ug.add_argument("--lane-salt", default="stage-b-u-global-v1")
    p_ug.add_argument("--dry-run", action="store_true")
    p_ug.set_defaults(func=_cmd_u_global)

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
    p_hk.add_argument("--trigger-stage-b", action="store_true")
    p_hk.add_argument("--rule0-config", type=Path, default=None)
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

    # quarantine-pairs
    p_qp = sub.add_parser(
        "quarantine-pairs",
        help="Idempotently & non-destructively quarantine ineligible eval_pairs.jsonl rows",
    )
    p_qp.add_argument("--eval-pairs", type=Path, required=True)
    p_qp.add_argument("--u-local-root", type=Path, default=None)
    p_qp.add_argument("--state-root", type=Path, default=None)
    p_qp.add_argument("--run-id", action="append", default=[])
    p_qp.add_argument("--invalidate-ruler-id", action="append", default=[])
    p_qp.add_argument("--output", type=Path, default=None)
    p_qp.add_argument("--dry-run", action="store_true")
    p_qp.set_defaults(func=_cmd_quarantine_pairs)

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
