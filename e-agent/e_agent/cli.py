"""Unified CLI for E Agent: init, consume-alerts, seal-prediction, verify-reveal."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Sequence

from .contracts import (
    ContractError,
    atomic_write_json,
    build_sealed_prediction,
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
    ConcurrentConsumerError,
    consume_alerts,
    run_e_agent_session,
)


def _print_json(payload: object) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _load_known_anchor_ids(known_anchors_path: str | None, extra_ids: Sequence[str]) -> list[str]:
    ids: list[str] = []
    if known_anchors_path:
        ids.extend(parse_known_anchors_input(strict_load_json(Path(known_anchors_path))))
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
        timeout_sec=args.timeout_sec,
        max_budget_usd=args.max_budget_usd,
        agent_cmd=args.agent_cmd,
        allow_isolated_research_arm=args.allow_isolated_research_arm,
        research_arm_declaration=args.research_arm_declaration,
    )
    _print_json(res.to_dict())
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
        allow_isolated_research_arm=args.allow_isolated_research_arm,
        research_arm_declaration=args.research_arm_declaration,
    )
    _print_json(summary)
    return 0 if summary["failed"] == 0 else 2


def _cmd_seal_prediction(args: argparse.Namespace) -> int:
    enforce_lane_policy(
        args.lane,
        mounted_paths=[args.predictions, *( [args.known_anchors] if args.known_anchors else [] ), args.out],
        allow_isolated_research_arm=args.allow_isolated_research_arm,
        research_arm_declaration=args.research_arm_declaration,
    )
    preds = parse_predictions_input(strict_load_json(Path(args.predictions)))
    known_ids = _load_known_anchor_ids(args.known_anchors, args.known_anchor_id or ())
    assert_fresh_prediction_eval_ids([row["eval_id"] for row in preds], known_ids)

    overfit = evaluate_overfit_guard(
        args.n_anchors,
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
        external_anchor_count_n=args.n_anchors,
        candidate_rulers_tried_m=args.m_tried,
        predictions=preds,
        known_design_eval_ids=known_ids,
        overfit_risk_flag=overfit.overfit_risk_flag,
        overfit_risk_reason=overfit.reason,
    )

    out_path = Path(args.out).expanduser().resolve()
    atomic_write_json(out_path, sealed)
    _print_json(
        {
            "out_path": str(out_path),
            "prediction_id": sealed["prediction_id"],
            "prediction_sha256": sealed["prediction_sha256"],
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
    reveals = parse_reveals_payload(
        strict_load_json(Path(args.reveals)),
        collapse_threshold=args.collapse_threshold,
    )
    extra_known = _load_known_anchor_ids(args.known_anchors, args.known_anchor_id or ())
    report = evaluate_reveal(
        pred_doc,
        reveals,
        extra_known_design_eval_ids=extra_known,
        direction=args.direction,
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
        description="Minimal native E Agent CLI (init, consume-alerts, seal-prediction, verify-reveal).",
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
    p_init.add_argument("--out-dir", required=True, help="Isolated writable output directory for this E Agent run.")
    p_init.add_argument("--workspace-root", default=None, help="Optional confining workspace root for --out-dir.")
    p_init.add_argument("--from-ruler-id", default="none", help="Baseline ruler ID (default: none).")
    p_init.add_argument("--timeout-sec", type=int, default=DEFAULT_TIMEOUT_SEC, help="Hard timeout in seconds.")
    p_init.add_argument("--max-budget-usd", type=float, default=DEFAULT_MAX_BUDGET_USD, help="Budget cap metadata USD.")
    p_init.add_argument("--agent-cmd", default=None, help="Override CLI agent runner command (default: codex exec).")
    p_init.add_argument("--allow-isolated-research-arm", action="store_true", help=argparse.SUPPRESS)
    p_init.add_argument("--research-arm-declaration", default=None, help=argparse.SUPPRESS)
    p_init.set_defaults(func=_cmd_init)

    # 2) consume-alerts
    p_consume = sub.add_parser("consume-alerts", help="Consume open ruler-alert-v1 alerts from trajectory-ops.")
    p_consume.add_argument("--alerts-dir", required=True, help="Directory containing ruler-alert-v1 JSON files.")
    p_consume.add_argument(
        "--workspace-root",
        default=str(DEFAULT_WORKSPACE_ROOT),
        help=f"Isolated root for E Agent runs (default: {DEFAULT_WORKSPACE_ROOT}).",
    )
    p_consume.add_argument("--cooldown-sec", type=int, default=DEFAULT_COOLDOWN_SEC, help="Per-(lane, task) cooldown.")
    p_consume.add_argument("--max-runs", type=int, default=1, help="Maximum alerts to process in one invocation.")
    p_consume.add_argument("--timeout-sec", type=int, default=DEFAULT_TIMEOUT_SEC, help="Hard timeout per run.")
    p_consume.add_argument("--max-budget-usd", type=float, default=DEFAULT_MAX_BUDGET_USD, help="Budget cap per run.")
    p_consume.add_argument("--read-only-path", action="append", default=[], help="Extra read-only path (repeatable).")
    p_consume.add_argument(
        "--protect-lock",
        action="append",
        default=[],
        help="Protected formal lock file/dir checked via SHA256 before and after every run (repeatable).",
    )
    p_consume.add_argument("--agent-cmd", default=None, help="Override CLI agent runner command (default: codex exec).")
    p_consume.add_argument("--allow-isolated-research-arm", action="store_true", help=argparse.SUPPRESS)
    p_consume.add_argument("--research-arm-declaration", default=None, help=argparse.SUPPRESS)
    p_consume.set_defaults(func=_cmd_consume_alerts)

    # 3) seal-prediction
    p_seal = sub.add_parser("seal-prediction", help="Seal PRE_REVEAL_PREDICTION.json before fresh reveal.")
    p_seal.add_argument("--task", required=True, help="Task slug.")
    p_seal.add_argument("--lane", required=True, help="Lane: kaggle or darvin.")
    p_seal.add_argument("--from-ruler-id", required=True, help="Current baseline ruler ID.")
    p_seal.add_argument("--candidate-ruler-id", required=True, help="Proposed candidate ruler ID.")
    p_seal.add_argument("--n-anchors", type=int, required=True, help="Known external anchor count N.")
    p_seal.add_argument("--m-tried", type=int, required=True, help="Candidate rulers tried M.")
    p_seal.add_argument("--predictions", required=True, help="JSON file with fresh candidate predictions.")
    p_seal.add_argument("--known-anchors", default=None, help="Optional JSON file listing known design-time anchors.")
    p_seal.add_argument("--known-anchor-id", action="append", default=[], help="Known design anchor eval_id (repeatable).")
    p_seal.add_argument("--prediction-id", default=None, help="Optional explicit prediction_id.")
    p_seal.add_argument("--out", required=True, help="Output path for sealed PRE_REVEAL_PREDICTION.json.")
    p_seal.add_argument(
        "--acknowledge-overfit-risk",
        action="store_true",
        help="Allow sealing with overfit_risk_flag=true when N<15 and M>3 (still permanently flagged for human review).",
    )
    p_seal.add_argument("--allow-isolated-research-arm", action="store_true", help=argparse.SUPPRESS)
    p_seal.add_argument("--research-arm-declaration", default=None, help=argparse.SUPPRESS)
    p_seal.set_defaults(func=_cmd_seal_prediction)

    # 4) verify-reveal
    p_verify = sub.add_parser("verify-reveal", help="Verify a sealed prediction against fresh external reveals.")
    p_verify.add_argument("--prediction", required=True, help="Path to sealed PRE_REVEAL_PREDICTION.json.")
    p_verify.add_argument("--reveals", required=True, help="Path to reveals JSON.")
    p_verify.add_argument("--known-anchors", default=None, help="Optional extra known design-time anchors JSON.")
    p_verify.add_argument("--known-anchor-id", action="append", default=[], help="Extra known design anchor eval_id.")
    p_verify.add_argument("--direction", choices=("maximize", "minimize"), default="maximize", help="Score direction.")
    p_verify.add_argument(
        "--collapse-threshold",
        type=float,
        default=None,
        help="Optional threshold to infer collapse_passed when omitted in reveals JSON.",
    )
    p_verify.add_argument("--min-kendall", type=float, default=0.6, help="Minimum Kendall tau for pass_for_human_signoff.")
    p_verify.add_argument("--min-concordance", type=float, default=0.75, help="Minimum pairwise concordance rate.")
    p_verify.add_argument("--min-collapse-hit-rate", type=float, default=0.8, help="Minimum collapse hit rate.")
    p_verify.add_argument("--out", default=None, help="Optional output path for verification report JSON.")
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
        AgentExecutionError,
        ContractError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        _print_json({"ok": False, "error_type": type(exc).__name__, "error": str(exc)})
        return 1
