#!/usr/bin/env python3
"""Gen 2 Outer-U CLI: Host-authoritative T0 promotion, CPU-only Pi synthesis, and CAS apply."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_thin.boundary import STATE
from integrations.gen2_thin.box import DEFAULT_IMAGE, Limits
from integrations.gen2_thin.executor import ENDPOINT, THINKING_LEVELS
from integrations.gen2_thin.outer_u import (
    DEFAULT_MAX_REQUESTS,
    DEFAULT_TIMEOUT_SEC,
    apply_outer_u,
    run_outer_u,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("local", "global"), default="local",
                        help="Outer-U mode ('local' active; 'global' fails closed with unsupported_mode)")
    parser.add_argument("--run-id", default=None, help="Completed Gen 2 run ID")
    parser.add_argument("--run-dir", type=Path, default=None, help="Path to completed Gen 2 run directory")
    parser.add_argument("--state-root", type=Path, default=STATE, help="Private Host state root")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for prepared Outer-U handoff")
    parser.add_argument("--prior-tree", type=Path, default=None, help="Prior canonical TREE.md")
    parser.add_argument("--prior-certs", type=Path, default=None, help="Prior canonical CERTS.jsonl")
    parser.add_argument("--prior-promotion", type=Path, default=None, help="Optional prior T0_PROMOTION.json")
    parser.add_argument("--verifier-dir", type=Path, default=None,
                        help="Optional read-only official verifier file or directory to mount at /inputs/verifier")
    parser.add_argument("--advisory-note", type=Path, action="append", default=[],
                        help="Optional operator advisory note (display-only late_claim_unverified; ZERO promotion authority)")
    parser.add_argument("--epsilon-dev", default=None,
                        help="Meaningful dev gain threshold (>= task min_effect > 0; e.g. 0.0001)")
    parser.add_argument("--lb-subscore-salt", default=None,
                        help="Optional salt ID for per-competition lb_dev_subscore_consistency diagnostic")
    parser.add_argument("--lb-subscore-tol", default=None,
                        help="Tolerance for lb_dev_subscore_consistency (default 0.0001 when salt set)")
    parser.add_argument("--apply", type=Path, default=None, metavar="NEXT_INPUTS_ROOT",
                        help="Separate CAS apply command: publish prepared --out-dir into NEXT_INPUTS_ROOT")

    # Model relay & CPU-only Docker Box options (reusing gen2_run.py conventions).
    parser.add_argument("--no-pi", action="store_true", help="Host-only deterministic mechanical mode (skip Pi)")
    parser.add_argument("--dry-run", action="store_true", help="Alias for --no-pi (Host-only deterministic mode)")
    parser.add_argument("--auth-mode", choices=("subscription", "gateway"), default="subscription")
    parser.add_argument("--auth-header", choices=("bearer", "x-api-key"), default="bearer")
    parser.add_argument("--gateway-env-file", type=Path, default=None)
    parser.add_argument("--fallback-gateway-env", type=Path, default=None)
    parser.add_argument("--quota-policy", choices=("pause", "fallback_gateway"), default="pause")
    parser.add_argument("--quota-limit", type=float, default=95.0,
                        help="Preemptive subscription used-percent brake in (0, 100], or 0 to disable percentage brake (429-only)")
    parser.add_argument("--pi-api", choices=tuple(ENDPOINT), default="openai-responses")
    parser.add_argument("--model", default=None, help="Pi model ID (default from run JUDGE.json or gpt-6.2-astra)")
    parser.add_argument("--thinking", choices=THINKING_LEVELS, default="high")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SEC,
                        help=f"Bounded Pi timeout in seconds (default: {DEFAULT_TIMEOUT_SEC})")
    parser.add_argument("--max-requests", type=int, default=DEFAULT_MAX_REQUESTS,
                        help=f"Max model requests including retries (default: {DEFAULT_MAX_REQUESTS})")
    parser.add_argument("--max-cost-usd", default="0", help="Max spend cap in USD (default: 0 for subscription)")
    parser.add_argument("--image", default=DEFAULT_IMAGE, help=f"Docker image (default: {DEFAULT_IMAGE})")
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--memory-gib", type=int, default=8)
    parser.add_argument("--shm-gib", type=int, default=2)
    parser.add_argument("--pids", type=int, default=256)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not math.isfinite(args.quota_limit) or not (0 <= args.quota_limit <= 100):
        parser.error("--quota-limit must be 0 (disable percentage brake) or in (0, 100]")
    os.umask(0o077)

    # P1-7: Fail-closed immediately on unsupported mode BEFORE opening inputs or model routes.
    if args.mode != "local":
        res = {
            "schema": "gen2-outer-u-report-v1",
            "mode": args.mode,
            "status": "blocked",
            "error": "unsupported_mode",
            "blocked_reason": "unsupported_mode",
        }
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 2

    if args.apply is not None:
        if args.out_dir is None:
            parser.error("--apply requires --out-dir pointing to a prepared Outer-U handoff")
        res = apply_outer_u(args.out_dir, args.apply)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("ok") else 1

    if args.out_dir is None:
        parser.error("--out-dir is required")
    if args.run_id is None and args.run_dir is None:
        parser.error("either --run-id or --run-dir is required")

    try:
        report = run_outer_u(
            mode=args.mode,
            run_id=args.run_id,
            run_dir=args.run_dir,
            state_root=args.state_root,
            out_dir=args.out_dir,
            prior_tree=args.prior_tree,
            prior_certs=args.prior_certs,
            prior_promotion=args.prior_promotion,
            verifier_dir=args.verifier_dir,
            advisory_notes=args.advisory_note,
            epsilon_dev=args.epsilon_dev,
            lb_subscore_salt=args.lb_subscore_salt,
            lb_subscore_tol=args.lb_subscore_tol,
            no_pi=bool(args.no_pi or args.dry_run),
            model=args.model,
            pi_api=args.pi_api,
            thinking=args.thinking,
            auth_mode=args.auth_mode,
            auth_header=args.auth_header,
            gateway_env_file=args.gateway_env_file,
            fallback_gateway_env=args.fallback_gateway_env,
            quota_policy=args.quota_policy,
            quota_limit=args.quota_limit,
            timeout_sec=args.timeout,
            max_requests=args.max_requests,
            max_cost_usd=args.max_cost_usd,
            image=args.image,
            limits=Limits(args.cpus, args.memory_gib, args.shm_gib, args.pids),
        )
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        err_doc = {
            "schema": "gen2-outer-u-report-v1",
            "mode": args.mode,
            "status": "blocked",
            "error": str(exc) if type(exc) is ValueError else type(exc).__name__,
        }
        print(json.dumps(err_doc, indent=2, ensure_ascii=False))
        return 1

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("status") in ("ready", "degraded") else 1


if __name__ == "__main__":
    raise SystemExit(main())
