#!/usr/bin/env python3
"""Zero-token read-only Gen 2 watch & state-transition alert script."""
from __future__ import annotations
import argparse, json, sys, time
from contextlib import suppress
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]
from integrations.ouroboros_core._host import write_object
from integrations.ouroboros_core.board_adapter import discover_gen2_run_dirs, parse_gen2_run
from integrations.ouroboros_core.boundary import STATE
EXIT_OK, EXIT_INFO, EXIT_ALERT = 0, 10, 20
def evaluate_alerts(*, run_dirs=(), runs_roots=(), state_root=None, state_file=None, now=None):
    now_ts, prev_runs, alerts = (time.time() if now is None else float(now)), {}, []
    if state_file and state_file.is_file():
        with suppress(OSError, ValueError):
            if isinstance(doc := json.loads(state_file.read_text("utf-8")), dict) and isinstance(doc.get("runs"), dict):
                prev_runs = dict(doc["runs"])
    for rdir, pdir in discover_gen2_run_dirs(state_root=state_root, runs_roots=runs_roots, explicit_run_dirs=run_dirs):
        d = parse_gen2_run(rdir, private_dir=pdir, now=now_ts, log_tail_lines=40)
        rid, prev, ph, lerr, brk = d["run_id"], prev_runs.get(d["run_id"]) or {}, str(d.get("phase") or "unknown"), d.get("last_error"), d.get("submit_circuit_breaker") or {}
        terrs, best, bcid, fst, finf, bdir = sum(int(v) for v in (d.get("tool_errors") or {}).values() if isinstance(v, int)), d.get("best_local_score"), d.get("best_local_candidate_id"), str(d.get("final_selection_status") or "not_applicable"), d.get("final_selection") or {}, (d.get("board_summary") or {}).get("direction")
        sign, reasons = (-1 if isinstance(bdir, (int, float)) and bdir < 0 else 1), ([f"phase=fault ({lerr or 'unknown'})"] if ph == "fault" else ([f"sealed_with_error={lerr}"] if lerr and ph == "sealed" else [])) + ([f"submit_circuit_breaker_open:{brk.get('reason') or 'revoked'}"] if brk.get("open") is True else []) + ([f"repeated_tool_errors={terrs}"] if terrs >= 3 else [])
        esig = "|".join(sorted(reasons))
        esig and esig != prev.get("error_sig") and alerts.append({"code": "RUN_ERROR", "severity": "error", "run_id": rid, "run_dir": str(rdir), "phase": ph, "detail": "; ".join(reasons)})
        ph == "sealed" and not lerr and prev.get("phase") != "sealed" and alerts.append({"code": "RUN_FINISHED", "severity": "info", "run_id": rid, "run_dir": str(rdir), "phase": ph, "best_score": best, "detail": f"run sealed cleanly (best_dev={best})"})
        isinstance(best, (int, float)) and (prev.get("best_score") is None or sign * float(best) > sign * float(prev["best_score"])) and (prev.get("best_score") is not None or prev.get("best_cid") != bcid) and alerts.append({"code": "NEW_BEST_SCORE", "severity": "info", "run_id": rid, "run_dir": str(rdir), "best_score": best, "previous_best": prev.get("best_score"), "candidate_id": bcid, "detail": f"new best dev_score={best}"})
        fst in {"urgent_24h", "critical_6h"} and prev.get("final_selection_status") != fst and alerts.append({"code": "NEEDS_MANUAL_FINAL_SELECTION", "severity": "critical" if fst == "critical_6h" else "warning", "run_id": rid, "run_dir": str(rdir), "final_selection_status": fst, "hours_to_deadline": finf.get("hours_to_deadline"), "competition_deadline_utc": finf.get("competition_deadline_utc"), "warnings": list(finf.get("warnings") or ()), "detail": f"final selection unconfirmed ({fst})"})
        prev_runs[rid] = {"phase": ph, "error_sig": esig, "best_score": best if isinstance(best, (int, float)) else prev.get("best_score"), "best_cid": bcid or prev.get("best_cid"), "final_selection_status": fst, "updated_at": round(now_ts, 3)}
    if state_file is not None:
        state_file.parent.mkdir(parents=True, exist_ok=True), write_object(state_file, {"runs": prev_runs, "updated_at": round(now_ts, 3)})
    return alerts, (EXIT_ALERT if any(a["code"] in {"RUN_ERROR", "NEEDS_MANUAL_FINAL_SELECTION"} for a in alerts) else (EXIT_INFO if alerts else EXIT_OK))
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    [ap.add_argument(f, type=Path, action="append", default=[]) for f in ("--run-dir", "--runs-root")]
    [ap.add_argument(f, type=Path, default=None) for f in ("--state-root", "--state-file")]
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    alerts, code = evaluate_alerts(run_dirs=tuple(a.run_dir), runs_roots=tuple(a.runs_root), state_root=STATE if not a.run_dir and not a.runs_root and a.state_root is None else a.state_root, state_file=a.state_file)
    print(json.dumps({"ok": True, "exit_code": code, "alert_count": len(alerts), "alerts": alerts}, ensure_ascii=False, indent=2) if a.json else ("\n".join(f"[{x['code']}] ({x['severity']}) {x['run_id']}: {x['detail']}" for x in alerts) if alerts else "OK: no new alerts"))
    raise SystemExit(code)
if __name__ == "__main__":
    main()
