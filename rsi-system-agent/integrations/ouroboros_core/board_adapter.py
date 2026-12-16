"""Normalize Gen2 run directories and lifecycle/final-selection status for Experiment Board."""
from datetime import datetime, timezone
from pathlib import Path
import time
from ._host import read_json_safe

ACTIVE_PHASES = frozenset({"starting", "research", "running", "closing"})
WAITING_PHASES = frozenset({"waiting", "paused", "platform_wait", "quota_pause"})
TERMINAL_PHASES = frozenset({"done", "completed", "failed", "stopped", "cancelled"})
FINAL_SELECTION_STATUSES = ("confirmed", "unconfirmed", "missing", "overdue", "not_applicable")
URGENT_FINAL_SELECTION_STATUSES = frozenset({"unconfirmed", "missing", "overdue"})
FINAL_SELECTION_URGENT_HOURS, FINAL_SELECTION_CRITICAL_HOURS, HEARTBEAT_STALE_WARN_SEC = 12.0, 3.0, 180.0
def _parse_utc(value: str | None) -> float | None:
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00")) if value else None
        return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp() if dt else None
    except ValueError:
        return None
def evaluate_final_selection_status(run_dir: Path, *, deadline_utc: str | None = None, private_dir: Path | None = None, now: float | None = None) -> dict:
    rd, cur, dl = Path(run_dir), time.time() if now is None else float(now), _parse_utc(deadline_utc)
    hrs = round((dl - cur) / 3600.0, 2) if dl is not None else None
    conf = next((c for b in filter(None, (private_dir, rd)) for rel in ("host/PLATFORM_FINAL_CONFIRMATION.json", "PLATFORM_FINAL_CONFIRMATION.json") if isinstance(c := read_json_safe(Path(b) / rel), dict)), None)
    st = "confirmed" if (isinstance(conf, dict) and any(isinstance(v, dict) and v.get("confirmed") is True and v.get("refs") for v in conf.values())) else ("overdue" if (dl is not None and hrs is not None and hrs <= 0) else ("unconfirmed" if (isinstance(conf, dict) or (rd / "FINAL_SELECTION_RECEIPT.json").is_file()) else ("missing" if dl is not None else "not_applicable")))
    return {"status": st, "competition_deadline_utc": deadline_utc, "hours_to_deadline": hrs}
def classify_lifecycle(phase: str, *, last_error: str | None = None, box_stopped: bool = False, gpu_lease=None, heartbeat_age_sec: float | None = None) -> dict:
    p = str(phase or "unknown").lower()
    st, eff = (("terminal", "failed" if (p == "failed" or last_error) else "completed") if p in TERMINAL_PHASES else (("waiting", "waiting") if p in WAITING_PHASES else (("active", "stalled" if (box_stopped and p == "research") else ("stale" if (heartbeat_age_sec is not None and heartbeat_age_sec > HEARTBEAT_STALE_WARN_SEC) else "running")) if p in ACTIVE_PHASES else ("unknown", p))))
    return {"lifecycle_state": st, "effective_status": eff, "holds_gpu_lease": bool(gpu_lease)}
_is_run_dir = lambda p: p.is_dir() and any((p / m).is_file() for m in ("BOARD_SUMMARY.json", "RUN_MANIFEST.json", "FINAL_SELECTION_RECEIPT.json"))
def discover_gen2_run_dirs(root: Path | None = None, *, state_root: Path | None = None, runs_roots=(), explicit_run_dirs=()):
    if root is not None:
        return [p for p in sorted(Path(root).iterdir()) if _is_run_dir(p)] if Path(root).is_dir() else []
    seen = {p: None for raw in (explicit_run_dirs or ()) if (p := Path(raw).resolve()).is_dir()}
    if state_root is not None and (sr := Path(state_root)).is_dir():
        for rj in sorted(sr.glob("*/RUN.json")):
            if isinstance(st := read_json_safe(rj), dict) and st.get("run_path") and (rp := Path(str(st["run_path"]))).is_dir():
                seen[rp.resolve()] = rj.parent.resolve()
    for rr in runs_roots or ():
        if (base := Path(rr)).is_dir():
            [seen.setdefault(p.resolve(), None) for p in sorted(base.iterdir()) if _is_run_dir(p)]
    return list(seen.items())
def parse_gen2_run(run_dir: Path, *, private_dir: Path | None = None, now: float | None = None, log_tail_lines: int = 0) -> dict:
    rd, cur = Path(run_dir), time.time() if now is None else float(now)
    s, m, r = read_json_safe(rd / "BOARD_SUMMARY.json", {}) or {}, read_json_safe(rd / "RUN_MANIFEST.json", {}) or {}, read_json_safe(rd / "FINAL_SELECTION_RECEIPT.json", {}) or {}
    hb, phase = s.get("heartbeat"), str(s.get("phase") or ("done" if r else "unknown"))
    hb_age = max(0.0, cur - float(hb)) if isinstance(hb, (int, float)) else None
    lc = classify_lifecycle(phase, last_error=s.get("last_error"), box_stopped=bool(s.get("box_stopped", False)), gpu_lease=s.get("gpu_lease"), heartbeat_age_sec=hb_age)
    fs = evaluate_final_selection_status(rd, deadline_utc=s.get("competition_deadline_utc") or m.get("competition_deadline_utc"), private_dir=private_dir, now=cur)
    return {"run_id": s.get("run_id") or rd.name, "run_dir": str(rd), "phase": phase, **lc, "heartbeat_age_sec": round(hb_age, 1) if hb_age is not None else None, "dev_champion": s.get("dev_champion"), "public_lb_verified": s.get("public_lb_verified"), "cost_summary": s.get("cost_summary"), "eval_queue": s.get("eval_queue"), "final_selection_status": fs["status"], "hours_to_competition_deadline": fs["hours_to_deadline"], "diagnostics": s.get("diagnostics", []), "last_error": s.get("last_error")}
