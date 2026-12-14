"""Unified CLI for E Agent: init, bootstrap, consume-alerts, seal-prediction, seal-lock-draft, verify-reveal."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Sequence

from .contracts import (
    ContractError,
    atomic_write_json,
    build_sealed_prediction,
    build_validation_lock_draft,
    evaluate_reveal,
    parse_known_anchors_input,
    parse_predictions_input,
    parse_reveals_payload,
    strict_load_json,
    validate_prediction,
)
from .guard import (
    AnchorLeakageError,
    IsolationViolationError,
    OverfitGuardError,
    ProtectedLockTamperError,
    Rule0ViolationError,
    assert_fresh_prediction_eval_ids,
    enforce_lane_policy,
    evaluate_overfit_guard,
)
from .runner import (
    DEFAULT_COOLDOWN_SEC,
    DEFAULT_MAX_BUDGET_USD,
    DEFAULT_TIMEOUT_SEC,
    DEFAULT_WORKSPACE_ROOT,
    AgentExecutionError,
    BudgetExceededError,
    ConcurrentConsumerError,
    consume_alerts,
    run_e_agent_session,
    validate_max_budget_usd,
)


def _parse_max_budget_usd(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"max_budget_usd must be a finite number > 0, got {raw!r}") from exc
    try:
        return validate_max_budget_usd(val)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _print_json(payload: object) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _load_known_anchor_ids(
    design_seen_path: str | None,
    known_anchors_path: str | None,
    extra_ids: Sequence[str],
) -> list[str]:
    ids: list[str] = []
    for path_arg in (design_seen_path, known_anchors_path):
        if path_arg:
            ids.extend(parse_known_anchors_input(strict_load_json(Path(path_arg))))
    for item in extra_ids:
        if item.strip():
            ids.append(item.strip())
    return sorted(set(ids))


def _cmd_init(args: argparse.Namespace) -> int:
    res = run_e_agent_session(
        mode="init",
        lane=args.lane,
        task=args.task,
        out_dir=Path(args.out_dir),
        read_only_paths=args.read_only_path or (),
        protect_locks=args.protect_lock or (),
        workspace_root=Path(args.workspace_root) if args.workspace_root else None,
        from_ruler_id=args.from_ruler_id,
        e_run_id=args.run_id,
        timeout_sec=args.timeout_sec,
        max_budget_usd=args.max_budget_usd,
        agent_cmd=args.agent_cmd,
        env_file=args.env_file,
        allow_isolated_research_arm=args.allow_isolated_research_arm,
        research_arm_declaration=args.research_arm_declaration,
    )
    _print_json(res.to_dict())
    return 0


def _cmd_bootstrap(args: argparse.Namespace) -> int:
    res = run_e_agent_session(
        mode="bootstrap",
        lane=args.lane,
        task=args.task,
        out_dir=Path(args.out_dir),
        spec_paths=args.spec_path or (),
        read_only_paths=args.read_only_path or (),
        protect_locks=args.protect_lock or (),
        workspace_root=Path(args.workspace_root) if args.workspace_root else None,
        ruler_id=args.ruler_id,
        e_run_id=args.run_id,
        timeout_sec=args.timeout_sec,
        max_budget_usd=args.max_budget_usd,
        agent_cmd=args.agent_cmd,
        env_file=args.env_file,
        allow_isolated_research_arm=args.allow_isolated_research_arm,
        research_arm_declaration=args.research_arm_declaration,
    )
    _print_json(res.to_dict())
    return 0


def _cmd_seal_lock_draft(args: argparse.Namespace) -> int:
    e_run_id = (args.e_run_id or os.environ.get("E_AGENT_RUN_ID", "")).strip()
    lane = (args.lane or os.environ.get("E_AGENT_LANE", "")).strip()
    task = (args.task or os.environ.get("E_AGENT_TASK", "")).strip()
    ruler_id = (args.ruler_id or os.environ.get("E_AGENT_RULER_ID", "")).strip() or (f"{task}-v1" if task else "")

    if not e_run_id:
        raise ContractError("--e-run-id is required (or set E_AGENT_RUN_ID in environment)")
    if not lane:
        raise ContractError("--lane is required (or set E_AGENT_LANE in environment)")
    if not task:
        raise ContractError("--task is required (or set E_AGENT_TASK in environment)")
    if not ruler_id:
        raise ContractError("--ruler-id is required (or set E_AGENT_RULER_ID in environment)")

    enforce_lane_policy(
        lane,
        mounted_paths=[args.candidate_dir, args.out],
        allow_isolated_research_arm=args.allow_isolated_research_arm,
        research_arm_declaration=args.research_arm_declaration,
    )

    cand_raw = Path(args.candidate_dir).expanduser()
    out_raw = Path(args.out).expanduser()
    if out_raw.is_symlink():
        raise IsolationViolationError(f"Output path for VALIDATION_LOCK_DRAFT.json must not be a symlink: {out_raw}")
    if out_raw.name != "VALIDATION_LOCK_DRAFT.json":
        raise ContractError(
            f"seal-lock-draft --out filename must be 'VALIDATION_LOCK_DRAFT.json' "
            f"(to prevent overwriting formal locks), got {out_raw.name!r}"
        )
    cand_resolved = cand_raw.resolve()
    out_resolved = out_raw.resolve()
    if out_resolved.name != "VALIDATION_LOCK_DRAFT.json":
        raise ContractError(
            f"seal-lock-draft resolved output filename must be 'VALIDATION_LOCK_DRAFT.json', got {out_resolved.name!r}"
        )
    if out_resolved == cand_resolved or out_resolved.is_relative_to(cand_resolved):
        raise IsolationViolationError(
            f"VALIDATION_LOCK_DRAFT.json output path must be outside candidate_dir: {out_resolved} inside {cand_resolved}"
        )

    draft = build_validation_lock_draft(
        e_run_id=e_run_id,
        lane=lane,
        task=task,
        ruler_id=ruler_id,
        candidate_dir=cand_raw,
    )
    atomic_write_json(out_resolved, draft)
    _print_json(
        {
            "out_path": str(out_resolved),
            "schema_version": draft["schema_version"],
            "e_run_id": draft["e_run_id"],
            "lane": draft["lane"],
            "task": draft["task"],
            "ruler_id": draft["ruler_id"],
            "status": draft["status"],
            "files_count": len(draft["files"]),
            "files": draft["files"],
            "requires_human_signoff": True,
            "auto_activate": False,
        }
    )
    return 0


def _cmd_consume_alerts(args: argparse.Namespace) -> int:
    summary = consume_alerts(
        alerts_dir=Path(args.alerts_dir),
        workspace_root=Path(args.workspace_root),
        cooldown_sec=args.cooldown_sec,
        max_runs=args.max_runs,
        timeout_sec=args.timeout_sec,
        max_budget_usd=args.max_budget_usd,
        read_only_paths=args.read_only_path or (),
        protect_locks=args.protect_lock or (),
        agent_cmd=args.agent_cmd,
        env_file=args.env_file,
        retry_failed=args.retry_failed,
        allow_isolated_research_arm=args.allow_isolated_research_arm,
        research_arm_declaration=args.research_arm_declaration,
    )
    _print_json(summary)
    return 0 if summary["failed"] == 0 else 2


def _cmd_seal_prediction(args: argparse.Namespace) -> int:
    mounted = [
        args.predictions,
        *([args.design_seen_eval_ids] if args.design_seen_eval_ids else []),
        *([args.known_anchors] if args.known_anchors else []),
        args.out,
    ]
    enforce_lane_policy(
        args.lane,
        mounted_paths=mounted,
        allow_isolated_research_arm=args.allow_isolated_research_arm,
        research_arm_declaration=args.research_arm_declaration,
    )

    out_path = Path(args.out).expanduser().resolve()
    if out_path.exists() or out_path.is_symlink():
        raise FileExistsError(
            f"Refusing to overwrite existing PRE_REVEAL_PREDICTION.json (write-once policy): {out_path}"
        )

    preds = parse_predictions_input(strict_load_json(Path(args.predictions)))
    seen_ids = _load_known_anchor_ids(
        args.design_seen_eval_ids,
        args.known_anchors,
        args.known_anchor_id or (),
    )
    if len(seen_ids) != args.n_anchors:
        raise ContractError(
            f"Declared --n-anchors={args.n_anchors} does not match deduplicated design_seen_eval_ids "
            f"count ({len(seen_ids)}): supply the exact design-time seen external anchor IDs."
        )

    assert_fresh_prediction_eval_ids([row["eval_id"] for row in preds], seen_ids)

    overfit = evaluate_overfit_guard(
        len(seen_ids),
        args.m_tried,
        allow_overfit_override=args.acknowledge_overfit_risk,
    )
    if overfit.blocked:
        raise OverfitGuardError(
            f"{overfit.reason} Pass --acknowledge-overfit-risk only if human review explicitly accepts logging "
            "an overfit-flagged prediction."
        )

    pred_id = args.prediction_id or (
        f"pred-{args.task}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    )
    sealed = build_sealed_prediction(
        prediction_id=pred_id,
        task=args.task,
        lane=args.lane,
        from_ruler_id=args.from_ruler_id,
        candidate_ruler_id=args.candidate_ruler_id,
        external_anchor_count_n=len(seen_ids),
        candidate_rulers_tried_m=args.m_tried,
        predictions=preds,
        known_design_eval_ids=seen_ids,
        direction=args.direction,
        overfit_risk_reason=overfit.reason,
    )

    atomic_write_json(out_path, sealed, exclusive=True)
    _print_json(
        {
            "out_path": str(out_path),
            "prediction_id": sealed["prediction_id"],
            "prediction_sha256": sealed["prediction_sha256"],
            "direction": sealed["direction"],
            "external_anchor_count_n": sealed["external_anchor_count_n"],
            "candidate_rulers_tried_m": sealed["candidate_rulers_tried_m"],
            "overfit_risk_flag": sealed["overfit_risk_flag"],
            "overfit_risk_reason": sealed.get("overfit_risk_reason"),
            "predicted_eval_ids": [r["eval_id"] for r in sealed["predictions"]],
            "known_design_eval_ids": sealed["known_design_eval_ids"],
            "requires_human_signoff": True,
            "auto_activate": False,
        }
    )
    return 0


def _cmd_verify_reveal(args: argparse.Namespace) -> int:
    pred_doc = validate_prediction(strict_load_json(Path(args.prediction)), verify_hash=True)

    mounted = [
        args.prediction,
        args.reveals,
        *([args.design_seen_eval_ids] if args.design_seen_eval_ids else []),
        *([args.known_anchors] if args.known_anchors else []),
        *([args.out] if args.out else []),
    ]
    enforce_lane_policy(
        pred_doc["lane"],
        mounted_paths=mounted,
        allow_isolated_research_arm=args.allow_isolated_research_arm,
        research_arm_declaration=args.research_arm_declaration,
    )

    effective_direction = args.direction if args.direction is not None else pred_doc.get("direction", "maximize")
    reveals = parse_reveals_payload(
        strict_load_json(Path(args.reveals)),
        collapse_threshold=args.collapse_threshold,
        direction=effective_direction,
    )
    extra_known = _load_known_anchor_ids(
        args.design_seen_eval_ids,
        args.known_anchors,
        args.known_anchor_id or (),
    )
    report = evaluate_reveal(
        pred_doc,
        reveals,
        extra_known_design_eval_ids=extra_known,
        direction=effective_direction,
        expected_sha256=args.expected_sha256,
        human_override_overfit=args.human_override_overfit,
        min_kendall=args.min_kendall,
        min_concordance=args.min_concordance,
        min_collapse_hit_rate=args.min_collapse_hit_rate,
    )
    if args.out:
        out_path = Path(args.out).expanduser().resolve()
        atomic_write_json(out_path, report)
    _print_json(report)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="e-agent",
        description="Minimal native E Agent CLI (init, bootstrap, consume-alerts, seal-prediction, seal-lock-draft, verify-reveal).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1) init
    p_init = sub.add_parser("init", help="Launch a single-session E Agent to build a v1.0 ruler for a new task.")
    p_init.add_argument("--lane", required=True, help="Target lane: kaggle or darvin (research blocked by Rule 0).")
    p_init.add_argument("--task", required=True, help="Task or competition slug.")
    p_init.add_argument("--read-only-path", action="append", default=[], help="Read-only input path (repeatable).")
    p_init.add_argument(
        "--protect-lock",
        action="append",
        default=[],
        help="Formal lock file or directory protected by pre/post SHA256 snapshot (repeatable).",
    )
    p_init.add_argument(
        "--out-dir",
        required=True,
        help="Fresh (empty or nonexistent) isolated writable output directory for this E Agent run.",
    )
    p_init.add_argument("--workspace-root", default=None, help="Optional confining workspace root for --out-dir.")
    p_init.add_argument("--from-ruler-id", default="none", help="Baseline ruler ID (default: none).")
    p_init.add_argument("--run-id", default=None, help="Optional explicit e_run_id bound to this run.")
    p_init.add_argument("--timeout-sec", type=int, default=DEFAULT_TIMEOUT_SEC, help="Hard timeout in seconds.")
    p_init.add_argument("--max-budget-usd", type=_parse_max_budget_usd, default=DEFAULT_MAX_BUDGET_USD, help="Budget cap USD.")
    p_init.add_argument(
        "--agent-cmd",
        default=None,
        help=(
            "Override CLI agent runner command "
            "(default: codex exec --skip-git-repo-check --sandbox workspace-write --output-last-message {last_message_path} -)."
        ),
    )
    p_init.add_argument(
        "--env-file",
        default=None,
        help="Optional KEY=VALUE env file loaded into the agent subprocess only (defaults to ~/.codex/.env for codex).",
    )
    p_init.add_argument("--allow-isolated-research-arm", action="store_true", help=argparse.SUPPRESS)
    p_init.add_argument("--research-arm-declaration", default=None, help=argparse.SUPPRESS)
    p_init.set_defaults(func=_cmd_init)

    # 1b) bootstrap (cold-start new-leaderboard ruler creation with zero historical anchors)
    p_boot = sub.add_parser(
        "bootstrap",
        help="Launch a cold-start E Agent to build & smoke-verify a v1 ruler for a new task (0 historical anchors).",
    )
    p_boot.add_argument("--lane", required=True, help="Target lane: kaggle or darvin (research blocked by Rule 0).")
    p_boot.add_argument("--task", required=True, help="Task or competition slug.")
    p_boot.add_argument(
        "--spec-path",
        action="append",
        default=[],
        help="Read-only competition spec/protocol/sample/contract path (repeatable).",
    )
    p_boot.add_argument("--read-only-path", action="append", default=[], help="Additional read-only path (repeatable).")
    p_boot.add_argument(
        "--protect-lock",
        action="append",
        default=[],
        help="Formal lock file or directory protected by pre/post SHA256 snapshot (repeatable).",
    )
    p_boot.add_argument(
        "--out-dir",
        required=True,
        help="Fresh (empty or nonexistent) isolated writable output directory for this E Agent run.",
    )
    p_boot.add_argument("--workspace-root", default=None, help="Optional confining workspace root for --out-dir.")
    p_boot.add_argument("--ruler-id", default=None, help="Optional explicit candidate ruler ID to enforce.")
    p_boot.add_argument("--run-id", default=None, help="Optional explicit e_run_id bound to this run.")
    p_boot.add_argument("--timeout-sec", type=int, default=DEFAULT_TIMEOUT_SEC, help="Hard timeout in seconds.")
    p_boot.add_argument("--max-budget-usd", type=_parse_max_budget_usd, default=DEFAULT_MAX_BUDGET_USD, help="Budget cap USD.")
    p_boot.add_argument(
        "--agent-cmd",
        default=None,
        help=(
            "Override CLI agent runner command "
            "(default: codex exec --skip-git-repo-check --sandbox workspace-write --output-last-message {last_message_path} -)."
        ),
    )
    p_boot.add_argument(
        "--env-file",
        default=None,
        help="Optional KEY=VALUE env file loaded into the agent subprocess only (defaults to ~/.codex/.env for codex).",
    )
    p_boot.add_argument("--allow-isolated-research-arm", action="store_true", help=argparse.SUPPRESS)
    p_boot.add_argument("--research-arm-declaration", default=None, help=argparse.SUPPRESS)
    p_boot.set_defaults(func=_cmd_bootstrap)

    # 3b) seal-lock-draft (mechanical SHA256 manifest builder for candidate/ files)
    p_lock_draft = sub.add_parser(
        "seal-lock-draft",
        help="Compute real SHA256 hashes of candidate/ files and write VALIDATION_LOCK_DRAFT.json atomically.",
    )
    p_lock_draft.add_argument("--candidate-dir", required=True, help="Directory containing candidate ruler files.")
    p_lock_draft.add_argument("--out", required=True, help="Output path for VALIDATION_LOCK_DRAFT.json.")
    p_lock_draft.add_argument("--e-run-id", default=None, help="Run ID (defaults to E_AGENT_RUN_ID).")
    p_lock_draft.add_argument("--lane", default=None, help="Lane: kaggle or darvin (defaults to E_AGENT_LANE).")
    p_lock_draft.add_argument("--task", default=None, help="Task slug (defaults to E_AGENT_TASK).")
    p_lock_draft.add_argument("--ruler-id", default=None, help="Candidate ruler ID (defaults to E_AGENT_RULER_ID or <task>-v1).")
    p_lock_draft.add_argument("--allow-isolated-research-arm", action="store_true", help=argparse.SUPPRESS)
    p_lock_draft.add_argument("--research-arm-declaration", default=None, help=argparse.SUPPRESS)
    p_lock_draft.set_defaults(func=_cmd_seal_lock_draft)

    # 2) consume-alerts
    p_consume = sub.add_parser("consume-alerts", help="Consume open ruler-alert-v1 alerts from trajectory-ops.")
    p_consume.add_argument("--alerts-dir", required=True, help="Directory containing ruler-alert-v1 JSON files.")
    p_consume.add_argument(
        "--workspace-root",
        default=str(DEFAULT_WORKSPACE_ROOT),
        help=f"Isolated root for E Agent runs and consumer sidecar state (default: {DEFAULT_WORKSPACE_ROOT}).",
    )
    p_consume.add_argument("--cooldown-sec", type=int, default=DEFAULT_COOLDOWN_SEC, help="Per-(lane, task) cooldown.")
    p_consume.add_argument("--max-runs", type=int, default=1, help="Maximum alerts to process in one invocation.")
    p_consume.add_argument("--timeout-sec", type=int, default=DEFAULT_TIMEOUT_SEC, help="Hard timeout per run.")
    p_consume.add_argument("--max-budget-usd", type=_parse_max_budget_usd, default=DEFAULT_MAX_BUDGET_USD, help="Budget cap per run.")
    p_consume.add_argument("--read-only-path", action="append", default=[], help="Extra read-only path (repeatable).")
    p_consume.add_argument(
        "--protect-lock",
        action="append",
        default=[],
        help="Protected formal lock file/dir checked via SHA256 before and after every run (repeatable).",
    )
    p_consume.add_argument("--agent-cmd", default=None, help="Override CLI agent runner command (default: codex exec).")
    p_consume.add_argument(
        "--env-file",
        default=None,
        help="Optional KEY=VALUE env file loaded into each agent subprocess only (defaults to ~/.codex/.env for codex).",
    )
    p_consume.add_argument(
        "--retry-failed",
        action="store_true",
        help="Allow retrying previously failed retryable alerts recorded in sidecar state after cooldown.",
    )
    p_consume.add_argument("--allow-isolated-research-arm", action="store_true", help=argparse.SUPPRESS)
    p_consume.add_argument("--research-arm-declaration", default=None, help=argparse.SUPPRESS)
    p_consume.set_defaults(func=_cmd_consume_alerts)

    # 3) seal-prediction
    p_seal = sub.add_parser("seal-prediction", help="Seal write-once PRE_REVEAL_PREDICTION.json before fresh reveal.")
    p_seal.add_argument("--task", required=True, help="Task slug.")
    p_seal.add_argument("--lane", required=True, help="Lane: kaggle or darvin.")
    p_seal.add_argument("--from-ruler-id", required=True, help="Current baseline ruler ID.")
    p_seal.add_argument("--candidate-ruler-id", required=True, help="Proposed candidate ruler ID.")
    p_seal.add_argument("--n-anchors", type=int, required=True, help="Known external anchor count N (must match seen IDs).")
    p_seal.add_argument("--m-tried", type=int, required=True, help="Candidate rulers tried M.")
    p_seal.add_argument("--direction", choices=("maximize", "minimize"), default="maximize", help="Score direction.")
    p_seal.add_argument("--predictions", required=True, help="JSON file with fresh candidate predictions.")
    p_seal.add_argument(
        "--design-seen-eval-ids",
        default=None,
        help="JSON file listing deduplicated design-time seen external anchor eval_ids.",
    )
    p_seal.add_argument("--known-anchors", default=None, help="Alias for --design-seen-eval-ids.")
    p_seal.add_argument("--known-anchor-id", action="append", default=[], help="Design-seen anchor eval_id (repeatable).")
    p_seal.add_argument("--prediction-id", default=None, help="Optional explicit prediction_id.")
    p_seal.add_argument("--out", required=True, help="Write-once output path for PRE_REVEAL_PREDICTION.json.")
    p_seal.add_argument(
        "--acknowledge-overfit-risk",
        action="store_true",
        help="Allow sealing with overfit_risk_flag=true when N<15 and M>3 (permanently flagged for human override).",
    )
    p_seal.add_argument("--allow-isolated-research-arm", action="store_true", help=argparse.SUPPRESS)
    p_seal.add_argument("--research-arm-declaration", default=None, help=argparse.SUPPRESS)
    p_seal.set_defaults(func=_cmd_seal_prediction)

    # 4) verify-reveal
    p_verify = sub.add_parser("verify-reveal", help="Verify a sealed prediction against fresh external reveals.")
    p_verify.add_argument("--prediction", required=True, help="Path to sealed PRE_REVEAL_PREDICTION.json.")
    p_verify.add_argument("--reveals", required=True, help="Path to reveals JSON.")
    p_verify.add_argument(
        "--expected-sha256",
        default=None,
        help="Externally recorded initial prediction_sha256 to prevent post-reveal re-sealing.",
    )
    p_verify.add_argument("--design-seen-eval-ids", default=None, help="Optional extra design-seen anchors JSON.")
    p_verify.add_argument("--known-anchors", default=None, help="Alias for --design-seen-eval-ids.")
    p_verify.add_argument("--known-anchor-id", action="append", default=[], help="Extra design-seen anchor eval_id.")
    p_verify.add_argument(
        "--direction",
        choices=("maximize", "minimize"),
        default=None,
        help="Score direction (defaults to sealed prediction direction).",
    )
    p_verify.add_argument(
        "--collapse-threshold",
        type=float,
        default=None,
        help="Optional threshold to infer collapse_passed when omitted (maximize: >=, minimize: <=).",
    )
    p_verify.add_argument(
        "--human-override-overfit",
        action="store_true",
        help="Explicit human override when overfit_risk_flag=true (N<15, M>3).",
    )
    p_verify.add_argument("--min-kendall", type=float, default=0.6, help="Minimum Kendall tau for pass_for_human_signoff.")
    p_verify.add_argument("--min-concordance", type=float, default=0.75, help="Minimum pairwise concordance rate.")
    p_verify.add_argument("--min-collapse-hit-rate", type=float, default=0.8, help="Minimum collapse hit rate.")
    p_verify.add_argument("--out", default=None, help="Optional output path for verification report JSON.")
    p_verify.add_argument("--allow-isolated-research-arm", action="store_true", help=argparse.SUPPRESS)
    p_verify.add_argument("--research-arm-declaration", default=None, help=argparse.SUPPRESS)
    p_verify.set_defaults(func=_cmd_verify_reveal)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except OverfitGuardError as exc:
        _print_json({"ok": False, "error_type": type(exc).__name__, "overfit_risk_flag": True, "error": str(exc)})
        return 1
    except (
        Rule0ViolationError,
        ProtectedLockTamperError,
        IsolationViolationError,
        AnchorLeakageError,
        ConcurrentConsumerError,
        BudgetExceededError,
        AgentExecutionError,
        ContractError,
        FileExistsError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        _print_json({"ok": False, "error_type": type(exc).__name__, "error": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
