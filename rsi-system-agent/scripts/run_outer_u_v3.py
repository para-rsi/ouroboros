#!/usr/bin/env python3
"""Thin CLI for Autonomous Outer Agent U (V3): `run`, `intake`, and `workspace`."""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
KA_DIR = REPO_ROOT / "integrations" / "kaggle-auto"


def parse_args(argv: list[str] | None = None, defaults=None) -> argparse.Namespace:
    """Parse legacy flags without loading or running the Outer U engine."""
    def default(name):
        return getattr(defaults, f"DEFAULT_{name}", None)

    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run one versioned Outer U V3 turn")
    for flag, kw in (
        ("--competition", dict(required=True)), ("--round-id", dict(required=True)), ("--evidence-rev", dict(required=True)),
        ("--out-dir", dict(type=Path, required=True)), ("--u-workspace", dict(type=Path, required=True)),
        ("--baseline-dir", dict(type=Path, required=True)), ("--run-dir", dict(type=Path, default=None)),
        ("--next-run-dir", dict(type=Path, default=None)), ("--staging-dir", dict(type=Path, default=None)),
        ("--forbid-pattern", dict(action="append", default=[])), ("--holdout-fingerprints", dict(type=Path, default=None)),
        ("--late-lb-json", dict(type=Path, default=None)), ("--base-launch-spec", dict(type=Path, default=None)),
        ("--readonly-path", dict(action="append", default=[])), ("--forbidden-root", dict(action="append", default=[])),
        ("--public-hosts", dict(default="")),
        # Host MCP is on by default for live turns (`--offline` bypasses it); `--no-host-mcp` degrades explicitly.
        ("--enable-host-mcp", dict(dest="enable_host_mcp", action="store_true", default=True)),
        ("--no-host-mcp", dict(dest="enable_host_mcp", action="store_false")),
        ("--no-web-research-mcp", dict(dest="enable_web_research_mcp", action="store_false", default=True)),
        ("--offline", dict(action="store_true")),
        ("--prior-tree", dict(type=Path, default=None)), ("--competition-tree-out", dict(type=Path, default=None)),
        ("--timeout-seconds", dict(type=float, default=default("TURN_TIMEOUT_SEC"))),
        ("--max-turns", dict(type=int, default=default("MAX_TURNS"))),
        ("--executor", dict(choices=("codex", "claude"), default="codex")), ("--model", dict(default="gpt-6.2-astra")),
        ("--auth-mode", dict(choices=("chatgpt", "gateway"), default="chatgpt")),
        ("--host-source", dict(type=Path, default=default("HOST_SOURCE"))),
        ("--host-python", dict(type=Path, default=default("HOST_PYTHON"))),
        ("--agent-python", dict(type=Path, default=default("AGENT_PYTHON"))),
        ("--host-env-file", dict(type=Path, default=None)), ("--gateway-port", dict(type=int, default=None)),
    ):
        p_run.add_argument(flag, **kw)

    p_in = sub.add_parser("intake", help="Run fail-closed staging/ -> Host delivery/ intake gate")
    p_in.add_argument("--staging-dir", type=Path, required=True)
    p_in.add_argument("--delivery-dir", type=Path, required=True)
    p_in.add_argument("--forbid-pattern", action="append", default=[])
    p_in.add_argument("--holdout-fingerprints", type=Path, default=None)
    p_in.add_argument("--host-python", type=Path, default=default("HOST_PYTHON"))

    p_ws = sub.add_parser("workspace", help="Manage standalone u-workspace Git repo")
    p_ws.add_argument("action", choices=("init", "status", "promote", "rollback"))
    p_ws.add_argument("--u-workspace", type=Path, required=True)
    p_ws.add_argument("--branch", default="")
    p_ws.add_argument("--steps", type=int, default=1)

    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if str(KA_DIR) not in sys.path:
        sys.path.insert(0, str(KA_DIR))
    import outer_u_v3

    outer_u_v3.ensure_checkout_import_binding(REPO_ROOT)
    args = parse_args(argv, outer_u_v3)
    if args.cmd == "run":
        res = outer_u_v3.run_outer_u_turn(
            competition=args.competition, round_id=args.round_id, evidence_rev=args.evidence_rev,
            out_dir=args.out_dir, u_workspace_dir=args.u_workspace, baseline_dir=args.baseline_dir,
            run_dir=args.run_dir, next_run_dir=args.next_run_dir, staging_dir=args.staging_dir,
            forbid_patterns=args.forbid_pattern, holdout_fingerprints=args.holdout_fingerprints,
            late_lb_updates=json.loads(args.late_lb_json.read_text(encoding="utf-8")) if args.late_lb_json else None,
            base_launch_spec=json.loads(args.base_launch_spec.read_text(encoding="utf-8")) if args.base_launch_spec else None,
            readonly_paths=args.readonly_path, forbidden_roots=args.forbidden_root, offline=args.offline,
            public_hosts=[h.strip() for h in args.public_hosts.split(",") if h.strip()] if args.public_hosts else None,
            enable_host_mcp=args.enable_host_mcp, enable_web_research_mcp=args.enable_web_research_mcp,
            prior_tree=args.prior_tree, competition_tree_out=args.competition_tree_out,
            timeout_seconds=args.timeout_seconds, max_turns=args.max_turns,
            executor=args.executor, model_name=args.model, auth_mode=args.auth_mode,
            host_source=args.host_source, host_python=args.host_python, agent_python=args.agent_python,
            host_env_file=args.host_env_file, gateway_port=args.gateway_port,
        )
    elif args.cmd == "intake":
        res = outer_u_v3.intake_staging_to_delivery(
            args.staging_dir, args.delivery_dir, forbid_patterns=args.forbid_pattern,
            holdout_fingerprints=args.holdout_fingerprints, host_python=args.host_python,
        )
    else:
        mgr = outer_u_v3.UWorkspace(args.u_workspace)
        res = {"init": mgr.init, "status": mgr.status, "promote": lambda: mgr.promote(args.branch),
               "rollback": lambda: mgr.rollback(steps=args.steps)}[args.action]()
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("status") != "failed" else int(res.get("exit_code") or 1)


if __name__ == "__main__":
    raise SystemExit(main())
