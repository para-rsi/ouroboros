"""Unified CLI for E Agent: init, bootstrap, consume-alerts, seal-prediction, seal-lock-draft, verify-reveal."""
from __future__ import annotations

import argparse, json, os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from . import contracts as C, guard as G, runner as R

_LANE = ("allow_isolated_research_arm", "research_arm_declaration")
_SESS = ("lane", "task", "timeout_sec", "max_budget_usd", "agent_cmd", "env_file", *_LANE)
_CONS = ("cooldown_sec", "max_runs", "timeout_sec", "max_budget_usd", "agent_cmd", "env_file", "retry_failed", *_LANE)
def _pick(a: argparse.Namespace, keys: Sequence[str]) -> dict[str, Any]:
    return {k: getattr(a, k) for k in keys}
def _parse_budget(raw: str) -> float:
    try:
        return R.validate_max_budget_usd(float(raw))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc) if "max_budget_usd" in str(exc) else f"max_budget_usd must be finite > 0, got {raw!r}") from exc
def _print_json(payload: object) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))
def _load_anchors(a: argparse.Namespace) -> list[str]:
    ids = [x.strip() for x in (a.known_anchor_id or ()) if x.strip()]
    for p in filter(None, (a.design_seen_eval_ids, a.known_anchors)):
        ids.extend(C.parse_known_anchors_input(C.strict_load_json(Path(p))))
    return sorted(set(ids))
def _run_session(a: argparse.Namespace, mode: str, **extra: Any) -> int:
    res = R.run_e_agent_session(mode=mode, out_dir=Path(a.out_dir), read_only_paths=a.read_only_path or (), protect_locks=a.protect_lock or (), workspace_root=Path(a.workspace_root) if a.workspace_root else None, e_run_id=a.run_id, **_pick(a, _SESS), **extra)
    _print_json(res.to_dict())
    return 0
def _cmd_seal_lock_draft(a: argparse.Namespace) -> int:
    vals = {k: (getattr(a, k) or os.environ.get(ek, "")).strip() for k, ek in (("e_run_id", "E_AGENT_RUN_ID"), ("lane", "E_AGENT_LANE"), ("task", "E_AGENT_TASK"))}
    vals["ruler_id"] = (a.ruler_id or os.environ.get("E_AGENT_RULER_ID", "")).strip() or (f"{vals['task']}-v1" if vals["task"] else "")
    for k, v in vals.items():
        C._chk(bool(v), f"--{k.replace('_', '-')} is required")
    G.enforce_lane_policy(vals["lane"], mounted_paths=[a.candidate_dir, a.out], **_pick(a, _LANE))
    cand_raw, out_raw = Path(a.candidate_dir).expanduser(), Path(a.out).expanduser()
    if out_raw.is_symlink():
        raise G.IsolationViolationError(f"VALIDATION_LOCK_DRAFT.json path must not be a symlink: {out_raw}")
    cand_res, out_res = cand_raw.resolve(), out_raw.resolve()
    C._chk(out_raw.name == out_res.name == "VALIDATION_LOCK_DRAFT.json", f"seal-lock-draft --out must be 'VALIDATION_LOCK_DRAFT.json', got {out_raw.name!r}")
    if out_res == cand_res or out_res.is_relative_to(cand_res):
        raise G.IsolationViolationError(f"VALIDATION_LOCK_DRAFT.json must be outside candidate_dir: {out_res}")
    draft = C.build_validation_lock_draft(**vals, candidate_dir=cand_raw)
    C.atomic_write_json(out_res, draft)
    ks = ("schema_version", "e_run_id", "lane", "task", "ruler_id", "status", "files")
    _print_json({"out_path": str(out_res), **{k: draft[k] for k in ks}, "files_count": len(draft["files"]), "requires_human_signoff": True, "auto_activate": False})
    return 0
def _cmd_consume_alerts(a: argparse.Namespace) -> int:
    summary = R.consume_alerts(alerts_dir=Path(a.alerts_dir), workspace_root=Path(a.workspace_root), read_only_paths=a.read_only_path or (), protect_locks=a.protect_lock or (), **_pick(a, _CONS))
    _print_json(summary)
    return 0 if summary["failed"] == 0 else 2
def _cmd_seal_prediction(a: argparse.Namespace) -> int:
    G.enforce_lane_policy(a.lane, mounted_paths=[a.predictions, *filter(None, (a.design_seen_eval_ids, a.known_anchors)), a.out], **_pick(a, _LANE))
    out_p = Path(a.out).expanduser().resolve()
    if out_p.exists() or out_p.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing PRE_REVEAL_PREDICTION.json: {out_p}")
    preds, seen = C.parse_predictions_input(C.strict_load_json(Path(a.predictions))), _load_anchors(a)
    C._chk(len(seen) == a.n_anchors, f"--n-anchors={a.n_anchors} does not match deduplicated design_seen_eval_ids count ({len(seen)})")
    G.assert_fresh_prediction_eval_ids([r["eval_id"] for r in preds], seen)
    ov = G.evaluate_overfit_guard(len(seen), a.m_tried, allow_overfit_override=a.acknowledge_overfit_risk)
    if ov.blocked:
        raise G.OverfitGuardError(f"{ov.reason} Pass --acknowledge-overfit-risk only after human review.")
    pid = a.prediction_id or f"pred-{a.task}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    sealed = C.build_sealed_prediction(prediction_id=pid, external_anchor_count_n=len(seen), candidate_rulers_tried_m=a.m_tried, predictions=preds, known_design_eval_ids=seen, overfit_risk_reason=ov.reason, **_pick(a, ("task", "lane", "from_ruler_id", "candidate_ruler_id", "direction")))
    C.atomic_write_json(out_p, sealed, exclusive=True)
    ks = ("prediction_id", "prediction_sha256", "direction", "external_anchor_count_n", "candidate_rulers_tried_m", "overfit_risk_flag", "overfit_risk_reason", "known_design_eval_ids")
    _print_json({"out_path": str(out_p), **{k: sealed.get(k) for k in ks}, "predicted_eval_ids": [r["eval_id"] for r in sealed["predictions"]], "requires_human_signoff": True, "auto_activate": False})
    return 0
def _cmd_verify_reveal(a: argparse.Namespace) -> int:
    pred_doc = C.validate_prediction(C.strict_load_json(Path(a.prediction)), verify_hash=True)
    G.enforce_lane_policy(pred_doc["lane"], mounted_paths=[a.prediction, a.reveals, *filter(None, (a.design_seen_eval_ids, a.known_anchors, a.out))], **_pick(a, _LANE))
    eff_dir = a.direction if a.direction is not None else pred_doc.get("direction", "maximize")
    reveals = C.parse_reveals_payload(C.strict_load_json(Path(a.reveals)), collapse_threshold=a.collapse_threshold, direction=eff_dir)
    rk = ("expected_sha256", "human_override_overfit", "min_kendall", "min_concordance", "min_collapse_hit_rate")
    report = C.evaluate_reveal(pred_doc, reveals, extra_known_design_eval_ids=_load_anchors(a), direction=eff_dir, **_pick(a, rk))
    if a.out:
        C.atomic_write_json(Path(a.out).expanduser().resolve(), report)
    _print_json(report)
    return 0
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="e-agent", description="Minimal native E Agent CLI.")
    sub = parser.add_subparsers(dest="command", required=True)
    run_o = ["+read-only-path", "+protect-lock", "agent-cmd", "env-file", ("--timeout-sec", int, R.DEFAULT_TIMEOUT_SEC), ("--max-budget-usd", _parse_budget, R.DEFAULT_MAX_BUDGET_USD)]
    sess, anc = ["!lane", "!task", "!out-dir", "workspace-root", "run-id", *run_o], ["design-seen-eval-ids", "known-anchors", "+known-anchor-id"]
    specs = [
        ("init", "Build v1.0 ruler.", [*sess, ("--from-ruler-id", str, "none")], lambda a: _run_session(a, "init", from_ruler_id=a.from_ruler_id)),
        ("bootstrap", "Cold-start build & smoke-verify v1 ruler.", [*sess, "+spec-path", "ruler-id"], lambda a: _run_session(a, "bootstrap", spec_paths=a.spec_path or (), ruler_id=a.ruler_id)),
        ("seal-lock-draft", "Build VALIDATION_LOCK_DRAFT.json.", ["!candidate-dir", "!out", "e-run-id", "lane", "task", "ruler-id"], _cmd_seal_lock_draft),
        ("consume-alerts", "Consume open ruler-alert-v1 alerts.", ["!alerts-dir", ("--workspace-root", str, str(R.DEFAULT_WORKSPACE_ROOT)), ("--cooldown-sec", int, R.DEFAULT_COOLDOWN_SEC), ("--max-runs", int, 1), *run_o, "?retry-failed"], _cmd_consume_alerts),
        ("seal-prediction", "Seal write-once PRE_REVEAL_PREDICTION.json.", ["!task", "!lane", "!from-ruler-id", "!candidate-ruler-id", ("--n-anchors", {"type": int, "required": True}), ("--m-tried", {"type": int, "required": True}), ("--direction", {"choices": ("maximize", "minimize"), "default": "maximize"}), "!predictions", *anc, "prediction-id", "!out", "?acknowledge-overfit-risk"], _cmd_seal_prediction),
        ("verify-reveal", "Verify sealed prediction against reveals.", ["!prediction", "!reveals", "expected-sha256", *anc, ("--direction", {"choices": ("maximize", "minimize"), "default": None}), ("--collapse-threshold", float, None), "?human-override-overfit", ("--min-kendall", float, 0.6), ("--min-concordance", float, 0.75), ("--min-collapse-hit-rate", float, 0.8), "out"], _cmd_verify_reveal),
    ]
    modes = {"!": {"required": True}, "+": {"action": "append", "default": []}, "?": {"action": "store_true"}}
    for name, help_txt, items, fn in specs:
        sp = sub.add_parser(name, help=help_txt)
        for it in items:
            if isinstance(it, tuple):
                sp.add_argument(it[0], **(it[1] if len(it) == 2 else {"type": it[1], "default": it[2]}))
            else:
                sp.add_argument(f"--{it[1:]}" if it[0] in modes else f"--{it}", **(modes[it[0]] if it[0] in modes else {"default": None}))
        sp.add_argument("--allow-isolated-research-arm", action="store_true", help=argparse.SUPPRESS)
        sp.add_argument("--research-arm-declaration", default=None, help=argparse.SUPPRESS)
        sp.set_defaults(func=fn)
    return parser
def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handled = (*R._RUN_ERRORS, R.ConcurrentConsumerError, R.AgentExecutionError, FileExistsError, FileNotFoundError)
    try:
        return int(args.func(args))
    except handled as exc:
        _print_json({"ok": False, "error_type": type(exc).__name__, "error": str(exc), **({"overfit_risk_flag": True} if isinstance(exc, G.OverfitGuardError) else {})})
        return 1
if __name__ == "__main__":
    raise SystemExit(main())
