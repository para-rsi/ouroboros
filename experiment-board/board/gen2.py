"""Read-only Gen 2 / Pi 1.8.0 run discovery, status parsing, and secure NOTES.md reader."""

from __future__ import annotations

import json
import os
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from board.contract import load_board_contract
from board.io_utils import is_within_root as _is_within_root
from board.io_utils import read_json_dict_tolerant as _read_json_safe

_SKIP_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    "archive",
    "archive-gpu81",
    "archives",
    "approved-public-assets",
    "asset-catalog",
    "trajectory-lake",
    "runtimes",
    "runtimes-manifests",
    "_host_snapshot",
    "work",
    "native",
    "development",
    "briefs",
    "host",
    "inbox",
    "dr",
    "p",
    "trajectory",
    "candidates",
    "evaluations",
    "workspaces",
    "gpu-runtime",
    "gpu-evidence",
    "repo_isolated",
}

_MARKER_FILES = ("BOARD_SUMMARY.json", "LIVE_STATUS.json", "RUN_MANIFEST.json")
_CONTRACT_LC = load_board_contract()["lifecycle"]
GEN2_ACTIVE_PHASES = frozenset(_CONTRACT_LC["active_phases"]) | {"submission"}
GEN2_TERMINAL_PHASES = frozenset(_CONTRACT_LC["terminal_phases"])
_ACTIVE_PHASES = set(GEN2_ACTIVE_PHASES)
_HEARTBEAT_STALE_SEC = float(_CONTRACT_LC["heartbeat_stale_warn_sec"])
MAX_NOTES_BYTES = 262144  # 256 KB hard cap


def classify_gen2_line(
    run_id: str,
    *,
    task: Optional[str] = None,
    competition: Optional[str] = None,
    run_dir: Optional[Path] = None,
    explicit_line: Optional[str] = None,
) -> str:
    """Single authoritative Gen 2 business-line classifier: kaggle | darvin | research."""
    exp = str(explicit_line or "").strip().lower()
    if exp in ("kaggle", "darvin", "research"):
        return exp
    tk = str(task or "").strip().lower()
    if tk == "darvin":
        return "darvin"
    if tk == "traffic":
        return "research"
    if tk == "kaggle":
        return "kaggle"
    low_id = str(run_id or "").lower()
    low_task = str(task or competition or "").lower()
    low_dir = str(run_dir or "").lower()
    if "darvin" in low_id or "darvin" in low_task or "ppt322" in low_id or "word" in low_id:
        return "darvin"
    if (
        "traffic" in low_id
        or "traffic" in low_task
        or "mlebench" in low_id
        or "mle" in low_task
        or "rsi-research" in low_id
        or "rsi-research" in low_task
        or "research" in low_id
        or "/rsi-research/" in low_dir
    ):
        return "research"
    return "kaggle"


def _parse_iso_utc(value: Any) -> Optional[float]:
    if not value or not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


_STOP_TO_EXP_STATUS = {
    "subscription_pause": "paused",
    "owner_stop_requested": "cancelled",
    **{k: "failed" for k in (
        "native_crashed", "auth_hard_error", "route_mismatch",
        "control_tunnel_lost", "gpu16_reboot_orphan_cleaned", "box_start_or_watch_RuntimeError",
    )},
}
_PHASE_TO_EXP_STATUS = {
    "fault": "failed", "crashed": "failed", "exited": "failed", "expired": "failed", "error": "failed", "failed": "failed",
    "stopped": "cancelled", "cancelled": "cancelled", "withdrawn": "cancelled", "cancelled_unlaunched": "cancelled",
    "paused": "paused",
    "sealed": "completed", "completed": "completed", "scored": "completed", "passed": "completed",
}


def _effective_status(phase: str, last_error: Any) -> str:
    p = (phase or "unknown").strip().lower()
    if p in GEN2_ACTIVE_PHASES:
        return "running"
    if p == "sealed":
        return "completed" if not last_error else "completed_with_error"
    if p in ("fault", "crashed"):
        return "crashed"
    return p or "unknown"


def _lifecycle_state_for_status(
    phase: str,
    eff_status: str,
    *,
    host_lifecycle: Optional[str] = None,
) -> str:
    p = (phase or "unknown").strip().lower()
    if eff_status == "crashed":
        return "fault" if p == "fault" else "crashed"
    if eff_status in ("completed", "completed_with_error") or p == "sealed":
        return "sealed"
    if eff_status == "running" or p in GEN2_ACTIVE_PHASES:
        return "active"
    if isinstance(host_lifecycle, str) and host_lifecycle.strip():
        return host_lifecycle.strip().lower()
    return "unknown"


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def resolve_gen2_lifecycle(
    board: Optional[Dict[str, Any]],
    run_state: Optional[Dict[str, Any]],
    live: Optional[Dict[str, Any]] = None,
    *,
    private_dir: Optional[Path] = None,
    now_ts: Optional[float] = None,
    updated_at: Any = None,
    held_locks: Optional[Set[Tuple[int, int, int]]] = None,
) -> Dict[str, Any]:
    """Single authoritative Gen 2 lifecycle, lease, crash, and experiment-status resolver."""
    now_val = time.time() if now_ts is None else float(now_ts)
    board_doc = board if isinstance(board, dict) else {}
    live_doc = live if isinstance(live, dict) else {}
    state_doc = run_state if isinstance(run_state, dict) else {}

    live_phase = str(live_doc.get("phase") or "").strip()
    board_phase = str(board_doc.get("phase") or "").strip()
    run_phase = str(state_doc.get("phase") or "").strip()
    live_ts, board_ts = live_doc.get("updated_at"), board_doc.get("heartbeat")
    board_newer_than_live = _is_num(board_ts) and (not _is_num(live_ts) or float(board_ts) > float(live_ts))
    run_is_terminal = run_phase.lower() in GEN2_TERMINAL_PHASES
    board_is_terminal = board_phase.lower() in GEN2_TERMINAL_PHASES

    # BASE-P1-4: Authoritative RUN.json / newer BOARD_SUMMARY terminal state overrides stale LIVE active phase.
    if run_phase.lower() == "sealed" and (
        board_phase.lower() == "sealed" or not live_phase or live_phase.lower() in GEN2_ACTIVE_PHASES
    ):
        phase = run_phase
    elif board_is_terminal and (run_is_terminal or board_newer_than_live):
        phase = board_phase
    elif (run_is_terminal and state_doc.get("writer_exited_at") is not None) or run_phase.lower() == "fault":
        phase = run_phase
    else:
        phase = live_phase or board_phase or run_phase or "unknown"

    last_error = live_doc.get("last_error") if "last_error" in live_doc else board_doc.get("last_error")
    raw_box_stopped: Optional[bool] = None
    if state_doc.get("box_stopped") is True:
        raw_box_stopped = True
    elif board_newer_than_live and isinstance(board_doc.get("box_stopped"), bool):
        raw_box_stopped = board_doc["box_stopped"]
    else:
        raw_box_stopped = next((s["box_stopped"] for s in (live_doc, board_doc, state_doc) if isinstance(s.get("box_stopped"), bool)), None)
    container_confirmed_removed = bool(
        raw_box_stopped is True or any(s.get("container_removed") is True for s in (state_doc, live_doc, board_doc))
    )
    host_lifecycle_state = live_doc.get("lifecycle_state") or board_doc.get("lifecycle_state")
    host_holds_gpu_lease = next((s["holds_gpu_lease"] for s in (live_doc, board_doc) if isinstance(s.get("holds_gpu_lease"), bool)), None)

    is_active_phase = phase.strip().lower() in GEN2_ACTIVE_PHASES
    st_lease = state_doc.get("lease") if isinstance(state_doc.get("lease"), dict) else {}
    gpu_lease = live_doc.get("gpu_lease") or board_doc.get("gpu_lease") or (state_doc.get("lease") if is_active_phase else None)
    gl = gpu_lease if isinstance(gpu_lease, dict) else {}
    container_id = live_doc.get("container_id") or board_doc.get("container_id") or gl.get("container_id") or (state_doc.get("container_id") if is_active_phase else None)
    container_name = gl.get("container_name") or (state_doc.get("container_name") if is_active_phase else None)

    if updated_at is None:
        updated_at = live_doc.get("updated_at") or board_doc.get("heartbeat")
    remaining_sec = live_doc.get("remaining_sec")
    if remaining_sec is None:
        remaining_sec = board_doc.get("remaining_sec")

    controller_pid = gl.get("controller_pid") or state_doc.get("controller_pid") or st_lease.get("controller_pid") or live_doc.get("controller_pid") or board_doc.get("controller_pid")
    lease_until = gl.get("lease_until") or gl.get("deadline_epoch") or st_lease.get("lease_until") or st_lease.get("deadline_epoch")
    run_deadline = live_doc.get("submission_end") or board_doc.get("submission_end") or live_doc.get("research_end") or board_doc.get("research_end")
    if not _is_num(run_deadline):
        run_deadline = (float(updated_at) + max(0.0, float(remaining_sec))) if (_is_num(updated_at) and _is_num(remaining_sec)) else None

    writer_exited_at = state_doc.get("writer_exited_at")
    research_stop = state_doc.get("research_stop")
    eff_status = _effective_status(phase, last_error)
    heartbeat_age = (now_val - float(updated_at)) if _is_num(updated_at) else None
    heartbeat_stale = False
    if eff_status == "running":
        pid_alive = _pid_is_alive(controller_pid)
        writer_alive = _writer_lock_is_held(private_dir, held_locks=held_locks)
        heartbeat_stale = heartbeat_age is not None and heartbeat_age > _HEARTBEAT_STALE_SEC
        crash_phase: Optional[str] = None
        crash_reason: Optional[str] = None
        if writer_exited_at is not None and writer_alive is not True:
            crash_phase, crash_reason = "exited", "writer exited without sealing"
        elif pid_alive is False and writer_alive is not True:
            crash_phase, crash_reason = "exited", f"controller_pid {controller_pid} exited without sealing"
        elif writer_alive is False:
            crash_phase, crash_reason = "exited", "writer.lock not held (controller exited without sealing)"
        elif writer_alive is not True and _is_num(lease_until) and now_val > float(lease_until) + 120.0 and heartbeat_age is not None and heartbeat_age > 600.0:
            crash_phase, crash_reason = "expired", "gpu_lease expired without sealing"
        elif writer_alive is not True and pid_alive is not True and _is_num(run_deadline) and now_val > float(run_deadline) + 120.0 and heartbeat_age is not None and heartbeat_age > 600.0:
            crash_phase, crash_reason = "expired", "run deadline expired without sealing"

        if crash_phase is not None:
            eff_status, phase, remaining_sec = "crashed", crash_phase, None
            if crash_phase == "expired" or container_confirmed_removed:
                gpu_lease = container_id = container_name = None
            last_error = last_error or crash_reason

    has_active_lease_doc = isinstance(gpu_lease, dict) and bool(gpu_lease.get("active", True))
    if (phase.strip().lower() == "platform_followup" and raw_box_stopped is True) or container_confirmed_removed or eff_status in ("completed", "completed_with_error") or phase == "expired":
        holds_gpu_lease = False
    elif eff_status == "crashed":
        holds_gpu_lease = has_active_lease_doc
    elif host_holds_gpu_lease is not None:
        holds_gpu_lease = bool(host_holds_gpu_lease)
    else:
        holds_gpu_lease = has_active_lease_doc and eff_status == "running"

    if eff_status == "running":
        experiment_status = "running"
    else:
        experiment_status = (
            _STOP_TO_EXP_STATUS.get(str(research_stop or "").strip())
            or ("failed" if eff_status == "crashed" else None)
            or ("completed" if eff_status in ("completed", "completed_with_error") else None)
            or _PHASE_TO_EXP_STATUS.get(phase.strip().lower(), "unknown")
        )

    return {
        "phase": phase,
        "effective_status": eff_status,
        "lifecycle_state": _lifecycle_state_for_status(
            phase, eff_status, host_lifecycle=host_lifecycle_state if isinstance(host_lifecycle_state, str) else None
        ),
        "experiment_status": experiment_status,
        "holds_gpu_lease": holds_gpu_lease,
        "box_stopped": raw_box_stopped,
        "heartbeat_stale": heartbeat_stale,
        "writer_exited_at": writer_exited_at,
        "research_stop": research_stop,
        "last_error": last_error,
        "remaining_sec": remaining_sec,
        "gpu_lease": gpu_lease,
        "container_id": container_id,
        "container_name": container_name,
    }


def resolve_gen2_experiment_status(
    summary: Optional[Dict[str, Any]],
    state: Optional[Dict[str, Any]] = None,
    live: Optional[Dict[str, Any]] = None,
) -> str:
    """Resolve Experiment-page status via the single authoritative Gen 2 lifecycle engine."""
    return resolve_gen2_lifecycle(summary, state, live)["experiment_status"]


def _pid_is_alive(pid: Any) -> Optional[bool]:
    if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
        try:
            os.kill(pid, 0)
            return True
        except PermissionError:
            return True
        except ProcessLookupError:
            return False
        except OSError:
            return None
    return None


def _read_proc_flock_writes(
    proc_locks_path: Path = Path("/proc/locks"),
) -> Optional[Set[Tuple[int, int, int]]]:
    """Read active kernel FLOCK WRITE (dev_major, dev_minor, inode) tuples without locking."""
    try:
        text = proc_locks_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    held: Set[Tuple[int, int, int]] = set()
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 6 or parts[1] != "FLOCK" or parts[3] != "WRITE":
            continue
        dev_ino = parts[5].split(":")
        if len(dev_ino) != 3:
            continue
        try:
            held.add((int(dev_ino[0], 16), int(dev_ino[1], 16), int(dev_ino[2])))
        except ValueError:
            continue
    return held


def _writer_lock_is_held(
    private_dir: Optional[Path],
    *,
    held_locks: Optional[Set[Tuple[int, int, int]]] = None,
) -> Optional[bool]:
    """Check whether private_dir/writer.lock currently holds a kernel FLOCK WRITE lock."""
    if private_dir is None:
        return None
    lock_path = private_dir / "writer.lock"
    try:
        if not lock_path.is_file():
            return None
        st = lock_path.stat()
    except OSError:
        return None
    locks = held_locks if held_locks is not None else _read_proc_flock_writes()
    if locks is None:
        return None
    return (os.major(st.st_dev), os.minor(st.st_dev), st.st_ino) in locks


def _safe_int(val: Any, default: Optional[int] = 0) -> Optional[int]:
    if isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if s and (s.isdigit() or (s[0] in "+-" and s[1:].isdigit())):
            try:
                return int(s)
            except ValueError:
                return default
    return default


def _extract_notes_meta(run_dir: Path, raw_notes: Any, now: float) -> Dict[str, Any]:
    meta: Dict[str, Any] = dict(raw_notes) if isinstance(raw_notes, dict) else {}
    notes_path = None
    rel_path = None
    for rel in ("work/NOTES.md", "trajectory/NOTES.md"):
        cand = run_dir / rel
        if cand.is_file() and _is_within_root(cand, run_dir):
            notes_path = cand
            rel_path = rel
            break

    if notes_path is None:
        raw_heading = meta.get("latest_heading")
        return {
            "exists": bool(meta.get("exists", False)),
            "size_bytes": _safe_int(meta.get("size_bytes"), 0) or 0,
            "age_sec": _safe_int(meta.get("age_sec"), None),
            "lines": _safe_int(meta.get("lines"), 0) or 0,
            "latest_heading": str(raw_heading)[:120] if isinstance(raw_heading, str) else None,
            "relative_path": None,
        }

    try:
        st = notes_path.stat()
        size_bytes = int(st.st_size)
        age_sec = max(0, int(round(now - st.st_mtime)))
        raw_bytes = notes_path.read_bytes()[:MAX_NOTES_BYTES]
        text = raw_bytes.decode("utf-8", errors="replace")
        lines = text.splitlines()
        latest_heading = None
        for line in reversed(lines):
            stripped = line.strip()
            if stripped.startswith("#"):
                latest_heading = stripped.lstrip("#").strip()[:120]
                break
        fallback_heading = meta.get("latest_heading")
        return {
            "exists": True,
            "size_bytes": size_bytes,
            "age_sec": age_sec,
            "lines": len(lines),
            "latest_heading": latest_heading or (str(fallback_heading)[:120] if isinstance(fallback_heading, str) else None),
            "relative_path": rel_path,
        }
    except OSError:
        raw_heading = meta.get("latest_heading")
        return {
            "exists": bool(meta.get("exists", False)),
            "size_bytes": _safe_int(meta.get("size_bytes"), 0) or 0,
            "age_sec": _safe_int(meta.get("age_sec"), None),
            "lines": _safe_int(meta.get("lines"), 0) or 0,
            "latest_heading": str(raw_heading)[:120] if isinstance(raw_heading, str) else None,
            "relative_path": rel_path,
        }


def _parse_confirmation_doc(
    doc: Dict[str, Any],
    *,
    expected_accounts: Optional[Sequence[str]] = None,
) -> Tuple[bool, List[str], Optional[str], Optional[str], Optional[str]]:
    """Validate a PLATFORM_FINAL_CONFIRMATION.json document.

    Returns (confirmed, confirmed_ids, operator, confirmed_at_utc, reason).
    """
    operator = doc.get("operator")
    confirmed_at_utc = doc.get("confirmed_at_utc")
    missing_accts = [str(x).strip() for x in (doc.get("missing_accounts") or []) if str(x).strip()]
    if missing_accts:
        return False, [], operator, confirmed_at_utc, f"missing_accounts:{','.join(missing_accts)}"

    if isinstance(doc.get("accounts"), list):
        accts = [a for a in doc["accounts"] if isinstance(a, dict)]
        if not accts:
            return False, [], operator, confirmed_at_utc, "empty_accounts"
        if doc.get("confirmed") is False:
            return False, [], operator, confirmed_at_utc, "explicitly_unconfirmed"
        seen_names: Set[str] = set()
        confirmed_ids: List[str] = []
        for acct in accts:
            aname = str(acct.get("account") or acct.get("owner") or acct.get("name") or "").strip().lower()
            if aname:
                seen_names.add(aname)
            if acct.get("missing") is True or acct.get("absent") is True:
                return False, [], operator, confirmed_at_utc, f"account_missing:{aname or 'unknown'}"
            if acct.get("unconfirmed_seats"):
                return False, [], operator, confirmed_at_utc, f"unconfirmed_seats:{aname or 'unknown'}"
            refs = [str(r).strip() for r in (acct.get("confirmed_refs") or []) if str(r).strip()]
            if not refs:
                return False, [], operator, confirmed_at_utc, f"missing_refs:{aname or 'unknown'}"
            confirmed_ids.extend(refs)
        if expected_accounts:
            exp_set = {str(a).strip().lower() for a in expected_accounts if str(a).strip()}
            absent = sorted(exp_set - seen_names)
            if absent:
                return False, [], operator, confirmed_at_utc, f"missing_expected_accounts:{','.join(absent)}"
        return True, confirmed_ids, operator, confirmed_at_utc, None

    if doc.get("confirmed") is True:
        if doc.get("unconfirmed_seats"):
            return False, [], operator, confirmed_at_utc, "unconfirmed_seats"
        raw_ids = doc.get("confirmed_submission_ids")
        if raw_ids is None:
            raw_ids = doc.get("confirmed_refs")
        confirmed_ids = [str(x).strip() for x in (raw_ids or []) if str(x).strip()]
        if not confirmed_ids:
            return False, [], operator, confirmed_at_utc, "missing_confirmed_refs"
        return True, confirmed_ids, operator, confirmed_at_utc, None

    return False, [], operator, confirmed_at_utc, "not_confirmed"


def _extract_account_refs_map(doc: Dict[str, Any]) -> Optional[Dict[str, frozenset[str]]]:
    """Extract normalized `{account_name: frozenset(confirmed_refs)}` when `accounts` list is present (NEW-P1-7)."""
    if not isinstance(doc.get("accounts"), list):
        return None
    accts = [a for a in doc["accounts"] if isinstance(a, dict)]
    if not accts:
        return None
    out: Dict[str, frozenset[str]] = {}
    for idx, acct in enumerate(accts):
        aname = str(acct.get("account") or acct.get("owner") or acct.get("name") or f"__acct_{idx}").strip().lower()
        refs = frozenset(str(r).strip() for r in (acct.get("confirmed_refs") or []) if str(r).strip())
        out[aname] = out.get(aname, frozenset()) | refs
    return out


def _final_selection_result(status: str, deadline_utc: Optional[str], **extra: Any) -> Dict[str, Any]:
    source = extra.get("source")
    return {
        "status": status,
        "confirmed": False,
        "confirmed_submission_ids": [],
        "confirmed_at_utc": None,
        "operator": None,
        "competition_deadline_utc": deadline_utc,
        "hours_to_deadline": None,
        "confirmation_source": source if source in ("private_host", "run_root") else None,
        "confirmation_conflict": bool(extra.get("conflict", False)),
        "legacy_private_root_hint": False,
        "deadline_missing": False,
        "warnings": [],
        "source": source,
        "conflict": bool(extra.get("conflict", False)),
        **extra,
    }


def evaluate_gen2_final_selection(
    run_dir: Path,
    *,
    deadline_utc: Optional[str],
    private_dir: Optional[Path],
    now: float,
    existing_status: Optional[str] = None,
    line: Optional[str] = None,
    expected_accounts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    norm_line = str(line or "").strip().lower() if line is not None else ""
    if norm_line and norm_line != "kaggle":
        return _final_selection_result("not_applicable", deadline_utc)

    dl_epoch = _parse_iso_utc(deadline_utc)
    warnings: List[str] = []

    host_path = (private_dir / "host" / "PLATFORM_FINAL_CONFIRMATION.json") if private_dir is not None else None
    run_path = run_dir / "PLATFORM_FINAL_CONFIRMATION.json"
    legacy_priv_path = (private_dir / "PLATFORM_FINAL_CONFIRMATION.json") if private_dir is not None else None

    host_doc = _read_json_safe(host_path) if host_path is not None else None
    run_doc = _read_json_safe(run_path)
    legacy_priv_doc = _read_json_safe(legacy_priv_path) if legacy_priv_path is not None else None

    confirmed = False
    confirmed_ids: List[str] = []
    operator = None
    confirmed_at_utc = None
    source: Optional[str] = None
    conflict = False
    legacy_hint = False

    if host_doc is not None and run_doc is not None:
        h_ok, h_ids, h_op, h_at, _ = _parse_confirmation_doc(host_doc, expected_accounts=expected_accounts)
        r_ok, r_ids, r_op, r_at, _ = _parse_confirmation_doc(run_doc, expected_accounts=expected_accounts)
        h_acct_map = _extract_account_refs_map(host_doc)
        r_acct_map = _extract_account_refs_map(run_doc)
        if h_ok and r_ok:
            if h_acct_map is not None and r_acct_map is not None:
                ids_conflict = h_acct_map != r_acct_map
            else:
                ids_conflict = bool(h_ids) and bool(r_ids) and set(h_ids) != set(r_ids)
        else:
            ids_conflict = False
        if h_ok != r_ok or ids_conflict:
            conflict = True
            confirmed = False
            warnings.append("private/host 与 run_dir 的终选确认回执存在冲突，冲突不抵消告警")
            source = "conflict:private_host_vs_run_dir"
        else:
            confirmed = h_ok
            confirmed_ids = h_ids
            operator = h_op or r_op
            confirmed_at_utc = h_at or r_at
            source = "private_host"
    elif host_doc is not None:
        confirmed, confirmed_ids, operator, confirmed_at_utc, _ = _parse_confirmation_doc(
            host_doc, expected_accounts=expected_accounts
        )
        source = "private_host"
    elif run_doc is not None:
        confirmed, confirmed_ids, operator, confirmed_at_utc, _ = _parse_confirmation_doc(
            run_doc, expected_accounts=expected_accounts
        )
        source = "run_root"

    if legacy_priv_doc is not None:
        legacy_hint = True
        if not confirmed:
            warnings.append("检测到旧路径 private/PLATFORM_FINAL_CONFIRMATION.json（仅作提示，不视为权威确认）")

    hours_left = round((dl_epoch - now) / 3600.0, 2) if dl_epoch is not None else None
    norm_existing = str(existing_status or "").strip().lower()
    deadline_missing = dl_epoch is None
    if confirmed:
        status = "confirmed"
    elif deadline_missing:
        warnings.append("缺少 competition_deadline_utc，无法计算截榜倒计时")
        if norm_existing in ("critical_6h", "urgent_24h"):
            status = norm_existing
        else:
            status = "unknown"
    elif hours_left is not None and hours_left <= 6.0:
        status = "critical_6h"
    elif hours_left is not None and hours_left <= 24.0:
        status = "urgent_24h"
    else:
        status = "pending_manual_confirmation"

    return _final_selection_result(
        status,
        deadline_utc,
        confirmed=confirmed,
        confirmed_submission_ids=confirmed_ids,
        confirmed_at_utc=confirmed_at_utc,
        operator=operator,
        hours_to_deadline=hours_left,
        legacy_private_root_hint=legacy_hint,
        deadline_missing=deadline_missing,
        warnings=warnings,
        source=source,
        conflict=conflict,
    )


def _extract_deploy_probe(dev_champ: Any) -> Tuple[Optional[bool], Optional[bool], Optional[str]]:
    if not isinstance(dev_champ, dict):
        return None, None, None
    delivery = dev_champ.get("delivery") if isinstance(dev_champ.get("delivery"), dict) else {}
    probe_ok: Optional[bool] = None
    if isinstance(delivery.get("probe_ok"), bool):
        probe_ok = delivery["probe_ok"]
    elif isinstance(dev_champ.get("delivery_probe_ok"), bool):
        probe_ok = dev_champ["delivery_probe_ok"]
    elif isinstance(delivery.get("delivery_probe_ok"), bool):
        probe_ok = delivery["delivery_probe_ok"]

    official_5fold: Optional[bool] = None
    for src in (delivery, dev_champ):
        val = src.get("official_5fold_delivery")
        if isinstance(val, bool):
            official_5fold = val
            break

    failure_reason = delivery.get("failure_reason") or dev_champ.get("failure_reason")
    if failure_reason is not None:
        failure_reason = str(failure_reason)
    return probe_ok, official_5fold, failure_reason


def _compute_run_delivery_guard(
    *,
    seal: Optional[Dict[str, Any]],
    fs_info: Dict[str, Any],
    deploy_probe_ok: Optional[bool],
    breaker: Dict[str, Any],
) -> Dict[str, Any]:
    artifact_sha256s: List[str] = []
    dedup_cands: List[Any] = []
    heterogeneous_pair_ok: Optional[bool] = None

    if isinstance(seal, dict):
        raw_shas = seal.get("artifact_sha256s")
        if isinstance(raw_shas, list):
            artifact_sha256s = [str(x).strip() for x in raw_shas if str(x).strip()]
        elif isinstance(raw_shas, dict):
            artifact_sha256s = [str(v).strip() for v in raw_shas.values() if str(v).strip()]
        raw_dedup = seal.get("deduplicated_candidates")
        if isinstance(raw_dedup, list):
            dedup_cands = raw_dedup

        if len(artifact_sha256s) >= 2:
            uniq_shas = set(artifact_sha256s)
            heterogeneous_pair_ok = len(uniq_shas) >= 2
        elif len(dedup_cands) >= 2:
            heterogeneous_pair_ok = True
        else:
            heterogeneous_pair_ok = None

    cb_open = bool(breaker.get("open"))
    manual_status = str(fs_info.get("status") or "not_applicable")
    hours_left = fs_info.get("hours_to_deadline")

    if cb_open or manual_status == "critical_6h":
        overall = "crit"
    elif (
        manual_status == "urgent_24h"
        or deploy_probe_ok is False
        or heterogeneous_pair_ok is False
    ):
        overall = "warn"
    else:
        overall = "ok"

    return {
        "heterogeneous_pair_ok": heterogeneous_pair_ok,
        "artifact_sha256_count": len(set(artifact_sha256s)),
        "deduplicated_candidates_count": len(dedup_cands),
        "manual_selection_status": manual_status,
        "deploy_probe_ok": deploy_probe_ok,
        "circuit_breaker_open": cb_open,
        "circuit_breaker_reason": breaker.get("reason"),
        "hours_to_deadline": hours_left,
        "overall_level": overall,
    }


def _private_dir_matches_run_dir(
    priv_dir: Path,
    real_run_dir: Path,
    expected_run_id: Optional[str] = None,
) -> Tuple[bool, bool, Dict[str, Any]]:
    """Return `(compatible, strictly_verified, run_json)` for `priv_dir/RUN.json` vs `real_run_dir`."""
    try:
        if priv_dir.is_symlink() or not priv_dir.is_dir():
            return False, False, {}
    except OSError:
        return False, False, {}
    run_json = _read_json_safe(priv_dir / "RUN.json") or {}
    if not run_json:
        return True, False, {}
    st_rid = str(run_json.get("run_id") or "").strip()
    if expected_run_id and st_rid and st_rid != expected_run_id:
        return False, False, {}
    raw_rp = run_json.get("run_path")
    if isinstance(raw_rp, str) and raw_rp.strip():
        try:
            st_rp = Path(raw_rp.strip()).resolve()
        except OSError:
            return False, False, {}
        if st_rp != real_run_dir:
            return False, False, {}
        return True, bool(not expected_run_id or st_rid == expected_run_id), run_json
    return True, False, run_json


def resolve_verified_gen2_private_dir(
    run_dir: Path,
    run_id: str,
    state_dir: Optional[Path],
) -> Tuple[Optional[Path], Dict[str, Any]]:
    """O(1) verified lookup of `state_dir/<run_id>` requiring matching `run_path` and `run_id`."""
    if state_dir is None or not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
        return None, {}
    try:
        real_run = Path(run_dir).resolve()
    except OSError:
        return None, {}
    cand = Path(state_dir) / run_id
    _, strict, run_json = _private_dir_matches_run_dir(cand, real_run, run_id)
    return (cand, run_json) if strict else (None, {})


def _probe_gen2_dir(cur: Path) -> Tuple[bool, Optional[str]]:
    """Confirm directory is a Gen 2 run and return `(is_gen2, parsed_run_id)` in a single pass."""
    if cur.name.endswith(".meta"):
        return False, None
    found_id: Optional[str] = None
    is_gen2 = False
    for fname in ("RUN_MANIFEST.json", "LIVE_STATUS.json", "BOARD_SUMMARY.json"):
        p = cur / fname
        if not p.is_file() or p.is_symlink():
            continue
        doc = _read_json_safe(p)
        if not doc:
            continue
        rid = str(doc.get("run_id") or "").strip()
        if rid and not found_id:
            found_id = rid
        schema = str(doc.get("schema") or "").lower()
        if schema.startswith("gen2") or "protocol_version" in doc:
            is_gen2 = True
        elif fname == "RUN_MANIFEST.json" and rid and (doc.get("competition") or doc.get("task")):
            is_gen2 = True
        elif fname != "RUN_MANIFEST.json" and rid and "phase" in doc:
            is_gen2 = True
        if is_gen2 and found_id:
            return True, found_id
    return is_gen2, found_id


def _is_gen2_dir(cur: Path) -> bool:
    return _probe_gen2_dir(cur)[0]


def discover_gen2_run_dirs(
    roots: Sequence[str],
    *,
    state_dir: Optional[Path] = None,
    max_depth: int = 5,
) -> List[Tuple[Path, Optional[Path]]]:
    """Read-only discovery of Gen 2 run dirs across configured roots and state_dir."""
    seen: Dict[Path, Optional[Path]] = {}
    state_meta_by_id: Dict[str, Tuple[Path, Optional[Path], str]] = {}

    if state_dir is not None and state_dir.is_dir():
        try:
            for entry in sorted(state_dir.iterdir()):
                if entry.is_symlink() or not entry.is_dir() or entry.name.startswith("_"):
                    continue
                resolved_entry = entry.resolve()
                run_json = _read_json_safe(entry / "RUN.json") or {}
                st_rid = str(run_json.get("run_id") or "").strip()
                st_rp: Optional[Path] = None
                if isinstance(run_json.get("run_path"), str) and run_json["run_path"].strip():
                    rp = Path(run_json["run_path"].strip())
                    try:
                        st_rp = rp.resolve()
                    except OSError:
                        st_rp = None
                    if st_rp is not None and rp.is_dir():
                        seen[st_rp] = resolved_entry
                state_meta_by_id[entry.name] = (resolved_entry, st_rp, st_rid)
        except OSError:
            pass

    for raw_root in roots:
        if not raw_root:
            continue
        root_p = Path(raw_root)
        if not root_p.is_dir():
            continue
        queue: deque[Tuple[Path, int]] = deque([(root_p, 0)])
        visited_real: set[Path] = set()
        while queue:
            cur, depth = queue.popleft()
            try:
                real_cur = cur.resolve()
            except OSError:
                continue
            if real_cur in visited_real:
                continue
            visited_real.add(real_cur)

            is_g2, parsed_rid = _probe_gen2_dir(cur)
            if is_g2:
                meta = (state_meta_by_id.get(parsed_rid) if parsed_rid else None) or state_meta_by_id.get(cur.name)
                cand_priv: Optional[Path] = None
                if meta is not None:
                    p_entry, st_rp, st_rid = meta
                    exp_rid = parsed_rid or cur.name
                    if (not st_rid or st_rid == exp_rid) and (st_rp is None or st_rp == real_cur):
                        cand_priv = p_entry
                if real_cur not in seen or (seen[real_cur] is None and cand_priv is not None):
                    seen[real_cur] = cand_priv
                continue

            if depth >= max_depth:
                continue
            try:
                children = list(cur.iterdir())
            except OSError:
                continue
            for child in children:
                try:
                    if child.is_symlink() or not child.is_dir():
                        continue
                except OSError:
                    continue
                cname = child.name
                if cname in _SKIP_DIRS or cname.startswith(
                    (".", "_", "state-", "kaggle-submit-staging-", "gen2-unified-alias-")
                ):
                    continue
                queue.append((child, depth + 1))

    return list(seen.items())


def _normalize_pool_routing_stats(raw: Any) -> Optional[Dict[str, Any]]:
    """Align real ModelRelay COST_SUMMARY.json pool_routing_stats (by_pool/by_role) for UI & API consumers."""
    if not isinstance(raw, dict):
        return None
    out = dict(raw)
    calls_by_pool: Dict[str, int] = {}
    by_pool = raw.get("by_pool")
    if isinstance(by_pool, dict):
        for pool_id, pdoc in by_pool.items():
            if isinstance(pdoc, dict):
                calls_by_pool[str(pool_id)] = int(pdoc.get("requests") or 0)
    elif isinstance(raw.get("calls_by_pool"), dict):
        for pool_id, cnt in raw["calls_by_pool"].items():
            calls_by_pool[str(pool_id)] = int(cnt or 0)

    by_role = raw.get("by_role")
    total_fallbacks = 0
    last_reason = raw.get("last_fallback_reason")
    if isinstance(by_role, dict):
        for rdoc in by_role.values():
            if not isinstance(rdoc, dict):
                continue
            total_fallbacks += int(rdoc.get("fallbacks") or 0)
            if not last_reason and rdoc.get("last_fallback_reason"):
                last_reason = rdoc.get("last_fallback_reason")
            if not calls_by_pool and isinstance(rdoc.get("calls_by_pool"), dict):
                for pid, cnt in rdoc["calls_by_pool"].items():
                    calls_by_pool[str(pid)] = calls_by_pool.get(str(pid), 0) + int(cnt or 0)
    else:
        total_fallbacks = int(raw.get("fallbacks") or raw.get("total_fallbacks") or 0)

    out["calls_by_pool"] = calls_by_pool
    out["fallbacks"] = total_fallbacks
    out["total_fallbacks"] = total_fallbacks
    if last_reason is not None:
        out["last_fallback_reason"] = last_reason
    return out


def parse_gen2_run(
    run_dir: Path,
    *,
    private_dir: Optional[Path] = None,
    now: Optional[float] = None,
    held_locks: Optional[Set[Tuple[int, int, int]]] = None,
) -> Dict[str, Any]:
    now_ts = time.time() if now is None else float(now)
    run_dir = Path(run_dir).resolve()

    manifest = _read_json_safe(run_dir / "RUN_MANIFEST.json") or {}
    manifest_rid = str(manifest.get("run_id") or "").strip()

    live = _read_json_safe(run_dir / "LIVE_STATUS.json") or {}
    if manifest_rid and live.get("run_id") and str(live.get("run_id")).strip() != manifest_rid:
        live = {}

    board = _read_json_safe(run_dir / "BOARD_SUMMARY.json") or {}
    if manifest_rid and board.get("run_id") and str(board.get("run_id")).strip() != manifest_rid:
        board = {}

    run_id = manifest_rid or str(live.get("run_id") or board.get("run_id") or run_dir.name)

    verified_private: Optional[Path] = None
    run_state: Optional[Dict[str, Any]] = None
    if private_dir is not None:
        ok_bind, _, loaded_state = _private_dir_matches_run_dir(private_dir, run_dir, run_id)
        if ok_bind:
            verified_private = private_dir
            run_state = loaded_state or None

    if not board and verified_private is not None:
        cand_board = _read_json_safe(verified_private / "BOARD_SUMMARY.json") or {}
        if not (manifest_rid and cand_board.get("run_id") and str(cand_board.get("run_id")).strip() != manifest_rid):
            board = cand_board

    cost = (
        _read_json_safe(run_dir / "COST_SUMMARY.json")
        or (live.get("cost_summary") if isinstance(live.get("cost_summary"), dict) else None)
        or (board.get("cost_summary") if isinstance(board.get("cost_summary"), dict) else None)
        or {}
    )

    seal = (
        _read_json_safe(run_dir / "FINAL_SELECTION_RECEIPT.json")
        or _read_json_safe(run_dir / "trajectory" / "FINAL_SELECTION_RECEIPT.json")
    )
    if seal is None and verified_private is not None:
        seal = (
            _read_json_safe(verified_private / "host" / "FINAL_SELECTION_RECEIPT.json")
            or _read_json_safe(verified_private / "FINAL_SELECTION_RECEIPT.json")
        )

    # Merge circuit breaker from run_dir / board / live / private state dir
    breaker: Dict[str, Any] = {"open": False, "reason": None, "ts_utc": None, "submission_id": None}
    for cand_b in (
        board.get("submit_circuit_breaker"),
        live.get("submit_circuit_breaker"),
        (board.get("submissions") or {}).get("circuit_breaker") if isinstance(board.get("submissions"), dict) else None,
        _read_json_safe(run_dir / "SUBMIT_CIRCUIT_BREAKER.json"),
        _read_json_safe(verified_private / "SUBMIT_CIRCUIT_BREAKER.json") if verified_private else None,
        _read_json_safe(verified_private / "host" / "SUBMIT_CIRCUIT_BREAKER.json") if verified_private else None,
    ):
        if isinstance(cand_b, dict):
            if cand_b.get("open") is True or not breaker.get("open"):
                breaker = {
                    "open": bool(cand_b.get("open")),
                    "reason": cand_b.get("reason"),
                    "ts_utc": cand_b.get("ts_utc"),
                    "submission_id": cand_b.get("submission_id"),
                }

    updated_at = live.get("updated_at") or board.get("heartbeat")
    if updated_at is None:
        for fname in _MARKER_FILES:
            fp = run_dir / fname
            if fp.is_file():
                try:
                    updated_at = fp.stat().st_mtime
                    break
                except OSError:
                    pass

    lc = resolve_gen2_lifecycle(
        board,
        run_state,
        live,
        private_dir=verified_private,
        now_ts=now_ts,
        updated_at=updated_at,
        held_locks=held_locks,
    )
    phase = lc["phase"]
    eff_status = lc["effective_status"]
    lifecycle_state = lc["lifecycle_state"]
    experiment_status = lc["experiment_status"]
    holds_gpu_lease = lc["holds_gpu_lease"]
    raw_box_stopped = lc["box_stopped"]
    heartbeat_stale = lc["heartbeat_stale"]
    writer_exited_at = lc["writer_exited_at"]
    research_stop = lc["research_stop"]
    last_error = lc["last_error"]
    remaining_sec = lc["remaining_sec"]
    gpu_lease = lc["gpu_lease"]
    container_id = lc["container_id"]
    container_name = lc["container_name"]

    mode = str(manifest.get("mode") or live.get("mode") or board.get("mode") or "replay")
    worker = manifest.get("worker") or (run_state or {}).get("host")
    competition = str(
        manifest.get("competition")
        or manifest.get("task")
        or (seal or {}).get("task")
        or live.get("competition")
        or board.get("competition")
        or "gen2"
    )
    task_name = str(manifest.get("task") or competition)
    inferred_line = classify_gen2_line(
        run_id,
        task=manifest.get("task"),
        competition=competition,
        run_dir=run_dir,
        explicit_line=manifest.get("line") or live.get("line") or board.get("line"),
    )

    gpu_indices = manifest.get("gpu_indices")
    if gpu_indices is None and isinstance(gpu_lease, dict):
        if isinstance(gpu_lease.get("gpu_indices"), list):
            gpu_indices = gpu_lease["gpu_indices"]
        elif gpu_lease.get("gpu_index") is not None:
            gpu_indices = [gpu_lease["gpu_index"]]
        elif gpu_lease.get("index") is not None:
            gpu_indices = [gpu_lease["index"]]

    def _plb_ts(plb_obj: Any, fallback_ts: Optional[float]) -> Optional[float]:
        if isinstance(plb_obj, dict):
            for k in ("verified_at", "observed_at", "scored_at", "updated_at"):
                v = plb_obj.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    return float(v)
                iso_ts = _parse_iso_utc(v)
                if iso_ts is not None:
                    return iso_ts
        return fallback_ts

    def _num_ts(val: Any) -> Optional[float]:
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
        return _parse_iso_utc(val)

    # ⑥ Field-level LIVE vs BOARD semantics:
    # - dev_champion: LIVE key presence wins (null clears stale BOARD value)
    if "dev_champion" in live:
        dev_champ = live["dev_champion"] if isinstance(live["dev_champion"], dict) else {}
    else:
        dev_champ = board.get("dev_champion") if isinstance(board.get("dev_champion"), dict) else {}
    probe_ok, official_5fold, failure_reason = _extract_deploy_probe(dev_champ)

    # - public_lb_verified: LIVE key presence in normal same-gen/same-time,
    #   EXCEPT newer verified BOARD receipt (late score / post-seal refresh) overrides older LIVE.
    live_ts_val = _num_ts(live.get("updated_at"))
    board_ts_val = _num_ts(board.get("reconciled_at") or board.get("heartbeat") or board.get("updated_at"))
    if "public_lb_verified" in live:
        live_plb = live["public_lb_verified"]
        board_plb = board.get("public_lb_verified")
        board_plb_valid = isinstance(board_plb, dict) and board_plb.get("score") is not None
        live_plb_ts = _plb_ts(live_plb, live_ts_val)
        board_plb_ts = _plb_ts(board_plb, board_ts_val)
        board_is_post_seal = (
            str(board.get("phase") or "").strip().lower() == "sealed"
            and str(live.get("phase") or "").strip().lower() != "sealed"
        )
        board_is_newer = (
            board_plb_valid
            and (
                (board_plb_ts is not None and live_plb_ts is not None and board_plb_ts > live_plb_ts)
                or (board_ts_val is not None and live_ts_val is not None and board_ts_val > live_ts_val)
                or board_is_post_seal
            )
        )
        pub_lb_verified = board_plb if board_is_newer else live_plb
    else:
        pub_lb_verified = board.get("public_lb_verified")

    # - public_lb_pending & subscription_quota: BOARD primary (LIVE does not produce these)
    raw_pending = board.get("public_lb_pending") if "public_lb_pending" in board else live.get("public_lb_pending")
    pub_lb_pending = dict(raw_pending) if isinstance(raw_pending, dict) else {}

    raw_sub_quota = board.get("subscription_quota") if "subscription_quota" in board else live.get("subscription_quota")
    sub_quota = raw_sub_quota if isinstance(raw_sub_quota, dict) else {}

    # - eval_queue & tool_errors: count dicts; {} in LIVE clears stale BOARD value
    if "eval_queue" in live:
        raw_eq = live["eval_queue"]
    else:
        raw_eq = board.get("eval_queue")
    if isinstance(raw_eq, dict) and raw_eq:
        eval_queue = {
            "scored": _safe_int(raw_eq.get("scored"), 0) or 0,
            "running": _safe_int(raw_eq.get("running"), 0) or 0,
            "queued": _safe_int(raw_eq.get("queued"), 0) or 0,
            "failed": _safe_int(raw_eq.get("failed"), 0) or 0,
        }
    else:
        eval_queue = {}

    if "tool_errors" in live:
        raw_te = live["tool_errors"]
    else:
        raw_te = board.get("tool_errors")
    tool_errors = dict(raw_te) if isinstance(raw_te, dict) else {}

    # - budget: object or null, never overwrites independent COST_SUMMARY truth
    if "budget" in live:
        raw_budget = live["budget"]
    else:
        raw_budget = board.get("budget")
    budget = raw_budget if isinstance(raw_budget, dict) else {}

    diagnostics = board.get("diagnostics") or live.get("diagnostics") or []

    deadline_utc = (
        live.get("competition_deadline_utc")
        or board.get("competition_deadline_utc")
        or manifest.get("competition_deadline_utc")
    )
    # BASE-P1-5: When deadline is missing, preserve highest trusted urgent state across LIVE and BOARD
    # (critical_6h > urgent_24h) so stale LIVE `not_applicable` never masks BOARD `critical_6h`.
    _fs_urgency_rank = {"critical_6h": 2, "urgent_24h": 1}
    existing_fs: Optional[str] = None
    best_rank = 0
    for cand_fs in (live.get("final_selection_status"), board.get("final_selection_status")):
        s_fs = str(cand_fs or "").strip().lower()
        r_fs = _fs_urgency_rank.get(s_fs, 0)
        if r_fs > best_rank:
            best_rank = r_fs
            existing_fs = s_fs
    if existing_fs is None:
        raw_ef = live.get("final_selection_status") or board.get("final_selection_status")
        existing_fs = str(raw_ef).strip().lower() if raw_ef else None
    fs_info = evaluate_gen2_final_selection(
        run_dir,
        deadline_utc=deadline_utc,
        private_dir=verified_private,
        now=now_ts,
        existing_status=existing_fs,
        line=inferred_line,
    )
    hours_to_deadline = (
        live.get("hours_to_competition_deadline")
        if live.get("hours_to_competition_deadline") is not None
        else board.get("hours_to_competition_deadline")
        if board.get("hours_to_competition_deadline") is not None
        else fs_info.get("hours_to_deadline")
    )
    fs_info["hours_to_deadline"] = hours_to_deadline

    notes_meta = _extract_notes_meta(run_dir, live.get("notes") or board.get("notes"), now_ts)
    delivery_guard = _compute_run_delivery_guard(
        seal=seal,
        fs_info=fs_info,
        deploy_probe_ok=probe_ok,
        breaker=breaker,
    )

    elapsed_sec = live.get("elapsed_sec")
    if elapsed_sec is None and manifest.get("created_at") and updated_at:
        try:
            elapsed_sec = max(0.0, float(updated_at) - float(manifest["created_at"]))
        except (TypeError, ValueError):
            elapsed_sec = None

    recent_events = live.get("recent_events") if isinstance(live.get("recent_events"), list) else []

    return {
        "schema": str(board.get("schema") or live.get("schema") or "gen2-thin-board-v1"),
        "run_id": run_id,
        "line": inferred_line,
        "name": run_dir.name,
        "run_dir": str(run_dir),
        "competition": competition,
        "task": task_name,
        "phase": phase,
        "effective_status": eff_status,
        "lifecycle_state": lifecycle_state,
        "experiment_status": experiment_status,
        "holds_gpu_lease": holds_gpu_lease,
        "box_stopped": raw_box_stopped,
        "heartbeat_stale": heartbeat_stale,
        "writer_exited_at": writer_exited_at,
        "research_stop": research_stop,
        "mode": mode,
        "worker": worker,
        "gpus": manifest.get("gpus") or (len(gpu_indices) if isinstance(gpu_indices, list) else None),
        "gpu_indices": gpu_indices,
        "image": manifest.get("image"),
        "remaining_sec": remaining_sec,
        "elapsed_sec": elapsed_sec,
        "container_id": container_id,
        "container_name": container_name,
        "gpu_lease": gpu_lease,
        "updated_at": updated_at,
        "summary_text": (
            last_error
            if phase in {"exited", "expired"} and last_error
            else (board.get("summary") or f"{phase}")
        ),
        "direction": "max" if (board.get("direction", 1) or 1) >= 0 else "min",
        "cost_summary": {
            "upstream_mode": cost.get("upstream_mode"),
            "model": cost.get("model"),
            "requests": cost.get("requests") if cost.get("requests") is not None else budget.get("requests"),
            "errors": cost.get("errors", 0),
            "usd_spent": cost.get("usd_spent") if cost.get("usd_spent") is not None else budget.get("spent"),
            "usd_budget": cost.get("usd_budget"),
            "input_tokens": cost.get("input_tokens"),
            "output_tokens": cost.get("output_tokens"),
            "cached_tokens": cost.get("cached_tokens"),
            "rate_limit_headers": cost.get("rate_limit_headers") or {},
        },
        "pool_routing": (
            manifest.get("pool_routing")
            if isinstance(manifest.get("pool_routing"), dict)
            else None
        ),
        "pool_routing_stats": _normalize_pool_routing_stats(
            cost.get("pool_routing_stats")
            if isinstance(cost.get("pool_routing_stats"), dict)
            else (
                live.get("pool_routing_stats")
                if isinstance(live.get("pool_routing_stats"), dict)
                else None
            )
        ),
        "subscription_quota": {
            "policy": sub_quota.get("policy"),
            "used_percent": sub_quota.get("used_percent"),
            "pause_until": sub_quota.get("pause_until"),
            "low": bool(sub_quota.get("low")),
        },
        "dev_champion": {
            "id": dev_champ.get("id") if isinstance(dev_champ, dict) else None,
            "dev_score": dev_champ.get("dev_score") if isinstance(dev_champ, dict) else None,
            "proxy_score": dev_champ.get("proxy_score") if isinstance(dev_champ, dict) else None,
            "state": dev_champ.get("state") if isinstance(dev_champ, dict) else None,
            "delivery_probe_ok": probe_ok,
            "official_5fold_delivery": official_5fold,
            "failure_reason": failure_reason,
            "delivery": dev_champ.get("delivery") if isinstance(dev_champ, dict) else None,
        },
        "public_lb_verified": pub_lb_verified,
        "public_lb_pending": pub_lb_pending,
        "eval_queue": eval_queue,
        "submit_circuit_breaker": breaker,
        "final_selection_receipt": {
            "exists": seal is not None,
            "artifact_sha256s": (seal or {}).get("artifact_sha256s"),
            "deduplicated_candidates": (seal or {}).get("deduplicated_candidates"),
        },
        "final_selection_status": fs_info["status"],
        "final_selection": fs_info,
        "hours_to_competition_deadline": hours_to_deadline,
        "tool_errors": tool_errors,
        "last_error": last_error,
        "diagnostics": diagnostics[:10] if isinstance(diagnostics, list) else [],
        "notes": notes_meta,
        "delivery_guard": delivery_guard,
        "recent_events": recent_events[-8:],
    }


def load_gen2_runs(
    roots: Sequence[str],
    *,
    state_dir: Optional[Path] = None,
    now: Optional[float] = None,
) -> List[Dict[str, Any]]:
    now_ts = time.time() if now is None else float(now)
    discovered = discover_gen2_run_dirs(roots, state_dir=state_dir)
    held_locks = _read_proc_flock_writes()

    # Deduplicate alias dirs sharing the same canonical `(line, run_id)` without re-reading RUN.json.
    best_by_key: Dict[Tuple[str, str], Tuple[Tuple[Any, ...], Dict[str, Any]]] = {}
    for rdir, pdir in discovered:
        parsed = parse_gen2_run(rdir, private_dir=pdir, now=now_ts, held_locks=held_locks)
        rid = str(parsed.get("run_id") or "").strip()
        key = (str(parsed.get("line") or "kaggle").strip().lower(), rid or str(rdir))
        rank = (
            1 if pdir is not None else 0,
            0 if str(parsed.get("name") or "").startswith("_aborted") else 1,
            1 if parsed.get("competition") and parsed.get("competition") != "gen2" else 0,
            float(parsed.get("updated_at") or 0.0),
            1 if str(parsed.get("name") or "") == rid else 0,
            str(parsed.get("run_dir") or ""),
        )
        if key not in best_by_key or rank > best_by_key[key][0]:
            best_by_key[key] = (rank, parsed)

    out = [item[1] for item in best_by_key.values()]
    out.sort(key=lambda r: (0 if r.get("effective_status") == "running" else 1, -(float(r.get("updated_at") or 0.0)), str(r.get("run_id") or "")))
    return out


def resolve_gen2_run_dir_fast(
    rid: str,
    allowed_roots: Sequence[Path],
    *,
    state_dir: Optional[Path] = None,
    known_run_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Resolve a Gen 2 run directory via O(1) cache or state_dir/<run_id>/RUN.json before full discovery."""
    candidates: List[Path] = []
    if known_run_dir is not None:
        candidates.append(known_run_dir)
    if state_dir is not None:
        run_meta = _read_json_safe(state_dir / rid / "RUN.json")
        raw_path = run_meta.get("run_path") if isinstance(run_meta, dict) else None
        if isinstance(raw_path, str) and raw_path.strip():
            candidates.append(Path(raw_path.strip()))
    for cand in candidates:
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        if resolved.is_dir() and any(_is_within_root(resolved, ar) for ar in allowed_roots):
            return resolved
    return None


def read_gen2_notes(
    run_id: str,
    roots: Sequence[str],
    *,
    state_dir: Optional[Path] = None,
    known_run_dir: Optional[Path] = None,
    max_bytes: int = MAX_NOTES_BYTES,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Securely read <run_dir>/work/NOTES.md (fallback trajectory/NOTES.md) for a discovered Gen 2 run."""
    rid = (run_id or "").strip()
    if not rid or "/" in rid or "\\" in rid or ".." in rid or "\x00" in rid:
        return None, "invalid_run_id"

    allowed_roots = [Path(r).resolve() for r in roots if r and Path(r).exists()]
    if state_dir is not None and state_dir.exists():
        allowed_roots.append(state_dir.resolve())

    target_dir = resolve_gen2_run_dir_fast(
        rid,
        allowed_roots,
        state_dir=state_dir,
        known_run_dir=known_run_dir,
    )
    if target_dir is None:
        discovered = discover_gen2_run_dirs(roots, state_dir=state_dir)
        for rdir, pdir in discovered:
            parsed_id = None
            for fname in ("LIVE_STATUS.json", "BOARD_SUMMARY.json", "RUN_MANIFEST.json"):
                doc = _read_json_safe(rdir / fname)
                if doc and doc.get("run_id"):
                    parsed_id = str(doc["run_id"])
                    break
            if rid in {rdir.name, parsed_id}:
                target_dir = rdir.resolve()
                break

    if target_dir is None:
        return None, "run_not_found"

    # Enforce run_dir stays strictly inside allowed roots
    if not any(_is_within_root(target_dir, ar) for ar in allowed_roots):
        return None, "forbidden_path"

    notes_path: Optional[Path] = None
    rel_path: Optional[str] = None
    for rel in ("work/NOTES.md", "trajectory/NOTES.md"):
        cand = target_dir / rel
        if not cand.exists():
            continue
        try:
            resolved_cand = cand.resolve(strict=True)
        except OSError:
            continue
        if resolved_cand.name != "NOTES.md":
            return None, "forbidden_path"
        if not _is_within_root(resolved_cand, target_dir):
            return None, "forbidden_path"
        if not any(_is_within_root(resolved_cand, ar) for ar in allowed_roots):
            return None, "forbidden_path"
        if resolved_cand.is_file():
            notes_path = resolved_cand
            rel_path = rel
            break

    if notes_path is None:
        return None, "notes_not_found"

    try:
        st = notes_path.stat()
        size_bytes = int(st.st_size)
        cap = max(1024, min(int(max_bytes), MAX_NOTES_BYTES))
        with notes_path.open("rb") as fh:
            raw = fh.read(cap + 1)
        truncated = len(raw) > cap
        if truncated:
            raw = raw[:cap]
        content = raw.decode("utf-8", errors="replace")
        lines = content.splitlines()
        latest_heading = None
        for line in reversed(lines):
            s = line.strip()
            if s.startswith("#"):
                latest_heading = s.lstrip("#").strip()[:120]
                break
        return (
            {
                "run_id": rid,
                "relative_path": rel_path,
                "size_bytes": size_bytes,
                "truncated": truncated,
                "updated_at": st.st_mtime,
                "lines": len(lines),
                "latest_heading": latest_heading,
                "content": content,
            },
            None,
        )
    except OSError:
        return None, "read_error"
