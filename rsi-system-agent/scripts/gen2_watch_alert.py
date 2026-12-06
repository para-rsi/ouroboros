#!/usr/bin/env python3
"""Zero-token read-only Gen 2 watch & state-transition alert script (local/SSH friendly).

Exit codes:
  0  - No new alerts (healthy / no transitions)
  10 - Informational transition alert (RUN_FINISHED, NEW_BEST_SCORE)
  20 - Error or action-required alert (RUN_ERROR, NEEDS_MANUAL_FINAL_SELECTION)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_thin.board_adapter import discover_gen2_run_dirs, parse_gen2_run
from integrations.gen2_thin.boundary import STATE

EXIT_OK = 0
EXIT_INFO = 10
EXIT_ALERT = 20


def _load_state(path: Path | None) -> dict:
    if path is None or not path.is_file():
        return {"runs": {}}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and isinstance(doc.get("runs"), dict):
            return doc
    except (OSError, ValueError):
        pass
    return {"runs": {}}


def _save_state(path: Path | None, state: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".watch-state-", delete=False) as fh:
        tmp = Path(fh.name)
        try:
            json.dump(state, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            fh.flush()
            fh.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def evaluate_alerts(
    *,
    run_dirs: tuple[Path, ...] = (),
    runs_roots: tuple[Path, ...] = (),
    state_root: Path | None = None,
    state_file: Path | None = None,
    now: float | None = None,
) -> tuple[list[dict], int]:
    """Inspect runs read-only, deduplicate against state_file, and return (alerts, exit_code)."""
    now_ts = time.time() if now is None else float(now)
    discovered = discover_gen2_run_dirs(
        state_root=state_root,
        runs_roots=runs_roots,
        explicit_run_dirs=run_dirs,
    )
    prev_state = _load_state(state_file)
    next_runs = dict(prev_state.get("runs") or {})
    alerts: list[dict] = []

    for run_dir, priv_dir in discovered:
        detail = parse_gen2_run(run_dir, private_dir=priv_dir, now=now_ts, log_tail_lines=40)
        rid = detail["run_id"]
        prev = next_runs.get(rid) if isinstance(next_runs.get(rid), dict) else {}

        phase = str(detail.get("phase") or "unknown")
        last_error = detail.get("last_error")
        breaker = detail.get("submit_circuit_breaker") or {}
        tool_errors = detail.get("tool_errors") or {}
        total_tool_errs = sum(int(v) for v in tool_errors.values() if isinstance(v, int))
        best_score = detail.get("best_local_score")
        best_cid = detail.get("best_local_candidate_id")
        fs_status = str(detail.get("final_selection_status") or "not_applicable")
        fs_info = detail.get("final_selection") or {}
        direction = 1
        board = detail.get("board_summary") or {}
        if isinstance(board.get("direction"), (int, float)) and board["direction"] < 0:
            direction = -1

        # 1. RUN_ERROR: abnormal exit, circuit breaker tripped, or repeated tool/egress failures
        err_reasons = []
        if phase == "fault":
            err_reasons.append(f"phase=fault ({last_error or 'unknown'})")
        elif last_error and phase == "sealed":
            err_reasons.append(f"sealed_with_error={last_error}")
        if breaker.get("open") is True:
            err_reasons.append(f"submit_circuit_breaker_open:{breaker.get('reason') or 'revoked'}")
        if total_tool_errs >= 3:
            err_reasons.append(f"repeated_tool_errors={total_tool_errs}")
        err_sig = "|".join(sorted(err_reasons))
        if err_sig and err_sig != prev.get("error_sig"):
            alerts.append({
                "code": "RUN_ERROR",
                "severity": "error",
                "run_id": rid,
                "run_dir": str(run_dir),
                "phase": phase,
                "detail": "; ".join(err_reasons),
            })

        # 2. RUN_FINISHED: clean sealed transition
        if phase == "sealed" and not last_error and prev.get("phase") != "sealed":
            alerts.append({
                "code": "RUN_FINISHED",
                "severity": "info",
                "run_id": rid,
                "run_dir": str(run_dir),
                "phase": phase,
                "best_score": best_score,
                "detail": f"run sealed cleanly (best_dev={best_score})",
            })

        # 3. NEW_BEST_SCORE: strictly improved over previous seen best score
        if isinstance(best_score, (int, float)):
            prev_best = prev.get("best_score")
            improved = (
                prev_best is None
                or (direction * float(best_score)) > (direction * float(prev_best))
            )
            if improved and (prev_best is not None or prev.get("best_cid") != best_cid):
                alerts.append({
                    "code": "NEW_BEST_SCORE",
                    "severity": "info",
                    "run_id": rid,
                    "run_dir": str(run_dir),
                    "best_score": best_score,
                    "previous_best": prev_best,
                    "candidate_id": best_cid,
                    "detail": f"new best dev_score={best_score} (prev={prev_best}, cand={best_cid})",
                })

        # 4. NEEDS_MANUAL_FINAL_SELECTION: deadline within 24h / 6h and unconfirmed
        if fs_status in {"urgent_24h", "critical_6h"} and prev.get("final_selection_status") != fs_status:
            alerts.append({
                "code": "NEEDS_MANUAL_FINAL_SELECTION",
                "severity": "critical" if fs_status == "critical_6h" else "warning",
                "run_id": rid,
                "run_dir": str(run_dir),
                "final_selection_status": fs_status,
                "hours_to_deadline": fs_info.get("hours_to_deadline"),
                "competition_deadline_utc": fs_info.get("competition_deadline_utc"),
                "detail": (
                    f"final selection unconfirmed ({fs_status}, "
                    f"hours_left={fs_info.get('hours_to_deadline')}, "
                    f"deadline={fs_info.get('competition_deadline_utc')})"
                ),
            })

        next_runs[rid] = {
            "phase": phase,
            "error_sig": err_sig,
            "best_score": best_score if isinstance(best_score, (int, float)) else prev.get("best_score"),
            "best_cid": best_cid or prev.get("best_cid"),
            "final_selection_status": fs_status,
            "updated_at": round(now_ts, 3),
        }

    _save_state(state_file, {"runs": next_runs, "updated_at": round(now_ts, 3)})

    if any(a["code"] in {"RUN_ERROR", "NEEDS_MANUAL_FINAL_SELECTION"} for a in alerts):
        code = EXIT_ALERT
    elif alerts:
        code = EXIT_INFO
    else:
        code = EXIT_OK
    return alerts, code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, action="append", default=[], help="Inspect specific run directory")
    parser.add_argument("--runs-root", type=Path, action="append", default=[], help="Scan parent directory of runs")
    parser.add_argument("--state-root", type=Path, default=None, help=f"Optional Gen 2 state root (e.g. {STATE})")
    parser.add_argument("--state-file", type=Path, default=None, help="Dedup state JSON file for state transitions")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args()

    state_root = args.state_root
    if not args.run_dir and not args.runs_root and state_root is None:
        state_root = STATE

    alerts, exit_code = evaluate_alerts(
        run_dirs=tuple(args.run_dir),
        runs_roots=tuple(args.runs_root),
        state_root=state_root,
        state_file=args.state_file,
    )
    if args.json:
        print(json.dumps({"ok": True, "exit_code": exit_code, "alert_count": len(alerts), "alerts": alerts}, ensure_ascii=False, indent=2))
    else:
        if not alerts:
            print("OK: no new alerts")
        else:
            for item in alerts:
                print(f"[{item['code']}] ({item['severity']}) {item['run_id']}: {item['detail']}")
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
