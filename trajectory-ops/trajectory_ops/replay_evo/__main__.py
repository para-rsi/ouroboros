"""CLI entrypoint for `python -m trajectory_ops.replay_evo`."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from . import (
    DEFAULT_EVAL_MODEL,
    DEFAULT_EVOLVE_MODEL,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_MAX_COST_USD,
    DEFAULT_RULE0_CONFIG,
    DEFAULT_SKILLS_ROOT,
    DEFAULT_STAGE_B_ROOT,
    DEFAULT_TRIAL_ROOT,
)
from .evolve import run_evolution
from .gate import evaluate_ab_gate
from .llm_client import GatewayLLMClient
from .replay_eval import run_ab_replay


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m trajectory_ops.replay_evo",
        description="Research decision-fork replay arena & isolated trial evolution MVP.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_evo = sub.add_parser("evolve", help="Mine anonymized stage_b trajectories and generate trial artifacts.")
    p_evo.add_argument("--stage-b-root", default=DEFAULT_STAGE_B_ROOT)
    p_evo.add_argument("--trial-root", default=DEFAULT_TRIAL_ROOT)
    p_evo.add_argument("--rule0-config", default=DEFAULT_RULE0_CONFIG)
    p_evo.add_argument("--evolve-model", default=DEFAULT_EVOLVE_MODEL)
    p_evo.add_argument("--max-cost-usd", type=float, default=DEFAULT_MAX_COST_USD)

    p_rep = sub.add_parser("replay", help="Run 12-case Baseline vs Trial A/B replay evaluation.")
    p_rep.add_argument("--trial-root", default=DEFAULT_TRIAL_ROOT)
    p_rep.add_argument("--skills-root", default=DEFAULT_SKILLS_ROOT)
    p_rep.add_argument("--rule0-config", default=DEFAULT_RULE0_CONFIG)
    p_rep.add_argument("--cases", default=None)
    p_rep.add_argument("--eval-model", default=DEFAULT_EVAL_MODEL)
    p_rep.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    p_rep.add_argument(
        "--allow-same-model-debug",
        action="store_true",
        default=False,
        help="Allow same eval/judge model for debug only (gate will always REFUSE promotion).",
    )
    p_rep.add_argument("--max-workers", type=int, default=4)
    p_rep.add_argument("--retrieval-min-score", type=float, default=4.5)
    p_rep.add_argument("--max-cost-usd", type=float, default=DEFAULT_MAX_COST_USD)

    p_gate = sub.add_parser("gate", help="Run fail-closed A/B promotion gate and emit reports.")
    p_gate.add_argument("--trial-root", default=DEFAULT_TRIAL_ROOT)
    p_gate.add_argument("--rule0-config", default=DEFAULT_RULE0_CONFIG)
    p_gate.add_argument("--cases", default=None)
    p_gate.add_argument("--dry-run", action="store_true", default=True)

    p_all = sub.add_parser("run-all", help="Run evolve -> replay -> gate --dry-run end-to-end.")
    p_all.add_argument("--stage-b-root", default=DEFAULT_STAGE_B_ROOT)
    p_all.add_argument("--trial-root", default=DEFAULT_TRIAL_ROOT)
    p_all.add_argument("--skills-root", default=DEFAULT_SKILLS_ROOT)
    p_all.add_argument("--rule0-config", default=DEFAULT_RULE0_CONFIG)
    p_all.add_argument("--cases", default=None)
    p_all.add_argument("--evolve-model", default=DEFAULT_EVOLVE_MODEL)
    p_all.add_argument("--eval-model", default=DEFAULT_EVAL_MODEL)
    p_all.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    p_all.add_argument(
        "--allow-same-model-debug",
        action="store_true",
        default=False,
        help="Allow same eval/judge model for debug only (gate will always REFUSE promotion).",
    )
    p_all.add_argument("--max-workers", type=int, default=4)
    p_all.add_argument("--retrieval-min-score", type=float, default=4.5)
    p_all.add_argument("--max-cost-usd", type=float, default=DEFAULT_MAX_COST_USD)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    out: dict[str, Any]
    exit_code = 0

    if args.cmd == "evolve":
        out = run_evolution(
            stage_b_root=args.stage_b_root,
            trial_root=args.trial_root,
            rule0_config_path=args.rule0_config,
            evolve_model=args.evolve_model,
            max_cost_usd=args.max_cost_usd,
        )
        exit_code = 0 if out.get("status") == "ready" else 2
    elif args.cmd == "replay":
        out = run_ab_replay(
            trial_root=args.trial_root,
            skills_root=args.skills_root,
            cases_path=args.cases,
            rule0_config_path=args.rule0_config,
            eval_model=args.eval_model,
            judge_model=args.judge_model,
            allow_same_model_debug=args.allow_same_model_debug,
            max_workers=args.max_workers,
            retrieval_min_score=args.retrieval_min_score,
            max_cost_usd=args.max_cost_usd,
        )
        exit_code = 0
    elif args.cmd == "gate":
        out = evaluate_ab_gate(
            trial_root=args.trial_root,
            rule0_config_path=args.rule0_config,
            cases_path=args.cases,
            dry_run=args.dry_run,
        )
        exit_code = 0 if out.get("verdict") == "PASS" else 1
    elif args.cmd == "run-all":
        llm = GatewayLLMClient(max_cost_usd=args.max_cost_usd)
        evo = run_evolution(
            stage_b_root=args.stage_b_root,
            trial_root=args.trial_root,
            rule0_config_path=args.rule0_config,
            evolve_model=args.evolve_model,
            llm_client=llm,
            max_cost_usd=args.max_cost_usd,
        )
        if evo.get("status") != "ready":
            print(json.dumps({"stage": "evolve", "status": "rejected", "evolve": evo}, ensure_ascii=False, indent=2))
            return 2
        rep = run_ab_replay(
            trial_root=args.trial_root,
            skills_root=args.skills_root,
            cases_path=args.cases,
            rule0_config_path=args.rule0_config,
            eval_model=args.eval_model,
            judge_model=args.judge_model,
            allow_same_model_debug=args.allow_same_model_debug,
            llm_client=llm,
            max_workers=args.max_workers,
            retrieval_min_score=args.retrieval_min_score,
            max_cost_usd=args.max_cost_usd,
        )
        gate = evaluate_ab_gate(
            trial_root=args.trial_root,
            rule0_config_path=args.rule0_config,
            cases_path=args.cases,
            dry_run=True,
        )
        out = {
            "evolve_status": evo["status"],
            "replay_elapsed_s": rep["elapsed_s"],
            "gate_verdict": gate["verdict"],
            "metrics": gate["metrics"],
            "cost_summary": gate["cost_summary"],
            "report_paths": gate["report_paths"],
        }
        exit_code = 0 if gate.get("verdict") == "PASS" else 1
    else:
        return 2

    print(json.dumps(out, ensure_ascii=False, indent=2))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
