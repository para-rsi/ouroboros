"""Read-only Gen 2 run discovery and experiment-board compatible feed adapter."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

from .boundary import STATE


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _read_text_safe(path: Path, *, max_bytes: int = 128 * 1024) -> str | None:
    if not path.is_file():
        return None
    try:
        raw = path.read_bytes()
        if len(raw) > max_bytes:
            raw = raw[-max_bytes:]
        return raw.decode("utf-8", errors="replace")
    except OSError:
        return None


def _parse_iso_utc(value: str | None) -> float | None:
    if not value or not isinstance(value, str):
        return None
    try:
        raw = value.strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def evaluate_final_selection_status(
    run_dir: Path,
    *,
    deadline_utc: str | None = None,
    private_dir: Path | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Compute pre-deadline manual final-selection confirmation status (read-only)."""
    now_ts = time.time() if now is None else float(now)
    run_dir = Path(run_dir)
    manifest = _read_json_safe(run_dir / "RUN_MANIFEST.json") or {}
    dl_str = deadline_utc or manifest.get("competition_deadline_utc")
    dl_epoch = _parse_iso_utc(dl_str)

    conf_doc = None
    conf_paths = [run_dir / "PLATFORM_FINAL_CONFIRMATION.json"]
    if private_dir is not None:
        conf_paths.append(Path(private_dir) / "host/PLATFORM_FINAL_CONFIRMATION.json")
    for candidate in conf_paths:
        doc = _read_json_safe(candidate)
        if doc is not None:
            conf_doc = doc
            break

    confirmed = False
    confirmed_ids: list[str] = []
    operator = None
    confirmed_at_utc = None
    if isinstance(conf_doc, dict):
        if conf_doc.get("confirmed") is True:
            confirmed = True
            confirmed_ids = [str(x) for x in (conf_doc.get("confirmed_submission_ids") or []) if str(x).strip()]
            operator = conf_doc.get("operator")
            confirmed_at_utc = conf_doc.get("confirmed_at_utc")
        elif isinstance(conf_doc.get("accounts"), list):
            accts = [a for a in conf_doc["accounts"] if isinstance(a, dict)]
            if accts and all(not a.get("unconfirmed_seats") and a.get("confirmed_refs") for a in accts):
                confirmed = True
                confirmed_ids = [str(r) for a in accts for r in (a.get("confirmed_refs") or [])]

    hours_left = round((dl_epoch - now_ts) / 3600.0, 2) if dl_epoch is not None else None
    if confirmed:
        status = "confirmed"
    elif dl_epoch is None:
        status = "not_applicable"
    elif hours_left is not None and hours_left <= 6.0:
        status = "critical_6h"
    elif hours_left is not None and hours_left <= 24.0:
        status = "urgent_24h"
    else:
        status = "pending_manual_confirmation"

    return {
        "status": status,
        "confirmed": confirmed,
        "confirmed_submission_ids": confirmed_ids,
        "confirmed_at_utc": confirmed_at_utc,
        "operator": operator,
        "competition_deadline_utc": dl_str,
        "hours_to_deadline": hours_left,
    }


def _effective_status(phase: str, last_error: str | None) -> str:
    p = (phase or "unknown").strip().lower()
    if p in {"research", "starting", "waiting_for_help", "waiting_for_quota", "waiting_for_platform", "platform_followup"}:
        return "running"
    if p == "sealed":
        return "completed" if not last_error else "completed_with_error"
    if p == "fault":
        return "crashed"
    return p or "unknown"


def discover_gen2_run_dirs(
    *,
    state_root: Path | None = STATE,
    runs_roots: list[Path] | tuple[Path, ...] = (),
    explicit_run_dirs: list[Path] | tuple[Path, ...] = (),
) -> list[tuple[Path, Path | None]]:
    """Discover Gen 2 thin run directories from state_root and/or explicit disk roots."""
    seen: dict[Path, Path | None] = {}

    for raw in explicit_run_dirs:
        p = Path(raw).resolve()
        if p.is_dir():
            seen[p] = None

    if state_root is not None:
        sroot = Path(state_root)
        if sroot.is_dir():
            for run_json in sorted(sroot.glob("*/RUN.json")):
                state = _read_json_safe(run_json)
                if not state or not state.get("run_path"):
                    continue
                rpath = Path(str(state["run_path"]))
                if rpath.is_dir():
                    seen[rpath.resolve()] = run_json.parent.resolve()

    for root in runs_roots:
        r = Path(root)
        if not r.is_dir():
            continue
        candidates = [r] if any((r / f).is_file() for f in ("LIVE_STATUS.json", "BOARD_SUMMARY.json")) else []
        for child in sorted(r.iterdir()):
            if child.is_dir() and any((child / f).is_file() for f in ("LIVE_STATUS.json", "BOARD_SUMMARY.json")):
                candidates.append(child)
        for cand in candidates:
            resolved = cand.resolve()
            if resolved not in seen:
                seen[resolved] = None

    return list(seen.items())


def parse_gen2_run(
    run_dir: Path,
    *,
    private_dir: Path | None = None,
    now: float | None = None,
    log_tail_lines: int = 120,
) -> dict[str, Any]:
    """Parse one Gen 2 run directory read-only into experiment-board compatible summary + detail."""
    now_ts = time.time() if now is None else float(now)
    run_dir = Path(run_dir).resolve()
    live = _read_json_safe(run_dir / "LIVE_STATUS.json") or {}
    board = _read_json_safe(run_dir / "BOARD_SUMMARY.json") or {}
    cost = _read_json_safe(run_dir / "COST_SUMMARY.json") or live.get("cost_summary") or board.get("cost_summary") or {}
    manifest = _read_json_safe(run_dir / "RUN_MANIFEST.json") or {}
    seal = _read_json_safe(run_dir / "FINAL_SELECTION_RECEIPT.json") or _read_json_safe(run_dir / "trajectory/FINAL_SELECTION_RECEIPT.json")
    if seal is None and private_dir is not None:
        seal = _read_json_safe(Path(private_dir) / "host/FINAL_SELECTION_RECEIPT.json")

    run_id = str(live.get("run_id") or board.get("run_id") or manifest.get("run_id") or run_dir.name)
    phase = str(live.get("phase") or board.get("phase") or "unknown")
    last_error = live.get("last_error") or board.get("last_error")
    raw_champ = live["dev_champion"] if "dev_champion" in live else board.get("dev_champion")
    champ = raw_champ if isinstance(raw_champ, dict) else {}
    pub_lb = live.get("public_lb_verified") or board.get("public_lb_verified")
    budget = live.get("budget") or board.get("budget") or {}
    eval_q = live.get("eval_queue") or board.get("eval_queue") or {}
    breaker = live.get("submit_circuit_breaker") or board.get("submit_circuit_breaker") or {"open": False}
    tool_errors = live.get("tool_errors") or board.get("tool_errors") or {}

    fs_info = evaluate_final_selection_status(
        run_dir,
        deadline_utc=live.get("competition_deadline_utc") or board.get("competition_deadline_utc") or manifest.get("competition_deadline_utc"),
        private_dir=private_dir,
        now=now_ts,
    )

    log_text = _read_text_safe(run_dir / "LIVE_PROGRESS.log") or ""
    log_lines = log_text.splitlines()[-log_tail_lines:] if log_text else []
    inbox_md = _read_text_safe(run_dir / "inbox/INBOX.md") or _read_text_safe(run_dir / "trajectory/INBOX.md") or ""
    traj_md = _read_text_safe(run_dir / "trajectory/TRAJECTORY.md") or ""

    updated_at = live.get("updated_at") or board.get("heartbeat")
    if updated_at is None:
        for fname in ("LIVE_STATUS.json", "BOARD_SUMMARY.json", "LIVE_PROGRESS.log"):
            p = run_dir / fname
            if p.is_file():
                updated_at = p.stat().st_mtime
                break

    spent_usd = cost.get("usd_spent")
    if spent_usd is None:
        spent_usd = budget.get("spent")

    summary = {
        "schema": "gen2-board-adapter-v1",
        "run_id": run_id,
        "batch": "gen2-thin",
        "name": run_dir.name,
        "exp_dir": str(run_dir),
        "competition": str(manifest.get("competition") or (seal or {}).get("task") or "gen2"),
        "profile": "gen2_thin",
        "raw_status": phase,
        "effective_status": _effective_status(phase, last_error),
        "phase": phase,
        "elapsed_seconds": live.get("elapsed_sec"),
        "remaining_seconds": live.get("remaining_sec") if live.get("remaining_sec") is not None else board.get("remaining_sec"),
        "last_activity_epoch": updated_at,
        "best_local_score": champ.get("dev_score") if isinstance(champ, dict) else None,
        "best_local_candidate_id": champ.get("id") if isinstance(champ, dict) else None,
        "best_public_score": pub_lb.get("score") if isinstance(pub_lb, dict) else None,
        "candidate_count": sum(int(v) for v in eval_q.values() if isinstance(v, int)),
        "valid_candidate_count": int(eval_q.get("scored") or 0),
        "spent_usd": spent_usd,
        "upstream_mode": cost.get("upstream_mode"),
        "unread_notes_count": int(live.get("unread_notes_count") or board.get("unread_notes_count") or 0),
        "last_error": last_error,
        "submit_circuit_breaker": breaker,
        "tool_errors": tool_errors,
        "final_selection_status": fs_info["status"],
        "final_selection": fs_info,
        "trajectory_ready": bool(traj_md),
        "has_inbox": bool(inbox_md),
        "host_snapshot": manifest.get("host_snapshot") or live.get("host_snapshot"),
    }
    detail = {
        **summary,
        "live_status": live,
        "board_summary": board,
        "cost_summary": cost,
        "seal": seal,
        "inbox_md": inbox_md,
        "trajectory_md": traj_md,
        "live_progress_tail": log_lines,
    }
    return detail


def load_gen2_board_overview(
    *,
    state_root: Path | None = STATE,
    runs_roots: list[Path] | tuple[Path, ...] = (),
    explicit_run_dirs: list[Path] | tuple[Path, ...] = (),
    now: float | None = None,
) -> dict[str, Any]:
    """Return an experiment-board compatible overview payload for all discovered Gen 2 runs."""
    now_ts = time.time() if now is None else float(now)
    discovered = discover_gen2_run_dirs(
        state_root=state_root,
        runs_roots=runs_roots,
        explicit_run_dirs=explicit_run_dirs,
    )
    runs = []
    for run_dir, priv_dir in discovered:
        detail = parse_gen2_run(run_dir, private_dir=priv_dir, now=now_ts, log_tail_lines=30)
        summary = {k: v for k, v in detail.items() if k not in {"live_status", "board_summary", "inbox_md", "trajectory_md"}}
        runs.append(summary)
    runs.sort(key=lambda r: float(r.get("last_activity_epoch") or 0), reverse=True)
    return {
        "schema": "gen2-board-overview-v1",
        "generated_at": round(now_ts, 3),
        "run_count": len(runs),
        "runs": runs,
    }
