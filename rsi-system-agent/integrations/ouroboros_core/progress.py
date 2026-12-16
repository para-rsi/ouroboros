"""Run progress tracker, delivery helpers, and CLI run resolution/listing/watch."""
import sys, time
from pathlib import Path
from ._host import atomic_text, read_json_safe, redact_text, utc_iso
from .board_adapter import discover_gen2_run_dirs, parse_gen2_run
from .boundary import STATE

sanitize_line = lambda text, *, max_len=200: redact_text(str(text or "").replace("\r", " ").replace("\n", " "), max_len=max_len).strip()
is_clean_greenfield_seed = lambda t0: isinstance(t0, dict) and str(t0.get("startpoint_kind") or t0.get("purity_tag") or "").lower() in ("clean_skeleton", "greenfield_pure", "greenfield_clean")
delivery_passed = lambda delivery: isinstance(delivery, dict) and any(delivery.get(k) is True for k in ("delivery_ready", "ok", "passed", "platform_verified"))
def delivery_with_platform_result(delivery, platform_result) -> dict:
    out = dict(delivery) if isinstance(delivery, dict) else {}
    if isinstance(platform_result, dict) and platform_result.get("public_lb_verified"):
        out["platform_verified"], out["public_lb_score"] = True, platform_result["public_lb_verified"].get("score")
    return out
def public_scores(sub_status: dict | None) -> dict:
    out = {}
    for row in ((sub_status.get("jobs") or []) + (sub_status.get("items") or [])) if isinstance(sub_status, dict) else ():
        if isinstance(row, dict) and (cid := row.get("candidate") or row.get("candidate_id")):
            rec = out.setdefault(str(cid), {"public_lb_verified": None, "public_lb_pending": []})
            if row.get("phase") == "scored" and isinstance(row.get("public_score"), (int, float)):
                rec["public_lb_verified"] = {"score": float(row["public_score"]), "ref": row.get("ref") or row.get("id")}
            elif row.get("phase") not in ("failed", "scored", "confirmed_final"):
                rec["public_lb_pending"].append({"id": row.get("id"), "phase": row.get("phase"), "action": row.get("action")})
    return out
class ProgressTracker:
    def __init__(self, run_dir: Path, private_dir: Path, *, started_at: float | None = None, direction: int = 1, summary_interval_sec: float = 60.0):
        self.run_dir, self.private_dir, self.started_at, self.direction, self.summary_interval_sec, self.summary_md = Path(run_dir), Path(private_dir), float(time.time() if started_at is None else started_at), int(direction), float(summary_interval_sec), Path(run_dir) / "PROGRESS.md"
    def poll(self, *, force_summary: bool = False) -> dict:
        s, elapsed = read_json_safe(self.run_dir / "BOARD_SUMMARY.json", {}) or {}, max(0.0, time.time() - self.started_at)
        champ = s.get("dev_champion") or {}
        if force_summary or not self.summary_md.is_file():
            atomic_text(self.summary_md, f"# Run Progress: {self.run_dir.name}\n- Updated: {utc_iso()} (elapsed {int(elapsed)}s)\n- Phase: {s.get('phase', 'unknown')}\n- Best Dev: {champ.get('id')} score={champ.get('dev_score')}\n", mode=0o644)
        return {"run_id": self.run_dir.name, "elapsed_sec": round(elapsed, 1), "phase": s.get("phase"), "dev_champion": champ}
def resolve_run_dir(target: str | Path, *, state_root: Path = STATE) -> Path:
    if (p := Path(target).expanduser()).is_file() or p.is_dir():
        return (p.parent if p.is_file() else p).resolve()
    for base in (Path(state_root), Path(state_root) / "runs"):
        if (cand := base / str(target)).is_dir():
            doc = read_json_safe(cand / "RUN.json", {})
            return Path(doc["run_path"]).resolve() if (isinstance(doc, dict) and doc.get("run_path") and Path(doc["run_path"]).is_dir()) else cand.resolve()
    raise ValueError(f"run dir not found: {target}")
def list_runs(*, state_root: Path = STATE) -> list[dict]:
    root = Path(state_root)
    dirs = discover_gen2_run_dirs(root) + (discover_gen2_run_dirs(root / "runs") if (root / "runs").is_dir() else [])
    for child in (sorted(root.iterdir()) if root.is_dir() else ()):
        if child.is_dir() and (child / "RUN.json").is_file():
            doc = read_json_safe(child / "RUN.json", {})
            dirs.append(rp if (isinstance(doc, dict) and doc.get("run_path") and (rp := Path(doc["run_path"])).is_dir()) else child)
    return [parse_gen2_run(rd) for rd in dict.fromkeys(d.resolve() for d in dirs)]
def watch_run(target: str | Path, *, state_root: Path = STATE, follow: bool = True, tail: int = 40, poll_sec: float = 1.0, max_seconds: float | None = None, stream=None) -> dict:
    rd, out, end, last = resolve_run_dir(target, state_root=state_root), stream or sys.stdout, (time.time() + float(max_seconds) if max_seconds is not None else None), {}
    while True:
        last = parse_gen2_run(rd)
        out.write(f"[{utc_iso()}] {last.get('run_id')} phase={last.get('phase')} status={last.get('effective_status')}\n")
        out.flush()
        if not follow or last.get("lifecycle_state") == "terminal" or (end is not None and time.time() >= end):
            break
        time.sleep(max(0.05, float(poll_sec)))
    return last
