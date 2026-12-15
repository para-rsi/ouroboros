"""Read-only Gen 2 run discovery and experiment-board compatible feed adapter."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
import time
from typing import Any

from .boundary import STATE

ACTIVE_PHASES: tuple[str, ...] = (
    "init",
    "starting",
    "research",
    "waiting_for_help",
    "waiting_for_quota",
    "waiting_for_platform",
    "platform_followup",
)
WAITING_PHASES: tuple[str, ...] = (
    "waiting_for_help",
    "waiting_for_quota",
    "waiting_for_platform",
)
TERMINAL_PHASES: tuple[str, ...] = (
    "sealed",
    "fault",
    "exited",
    "expired",
    "stopped",
)
HEARTBEAT_STALE_WARN_SEC: float = 300.0
FINAL_SELECTION_CRITICAL_HOURS: float = 6.0
FINAL_SELECTION_URGENT_HOURS: float = 24.0
FINAL_SELECTION_STATUSES: tuple[str, ...] = (
    "confirmed",
    "critical_6h",
    "urgent_24h",
    "pending_manual_confirmation",
    "unknown",
    "not_applicable",
)
URGENT_FINAL_SELECTION_STATUSES: tuple[str, ...] = ("critical_6h", "urgent_24h")
_URGENT_FINAL_SELECTION_STATUSES = frozenset(URGENT_FINAL_SELECTION_STATUSES)
_ACTIVE_PHASE_SET = frozenset(ACTIVE_PHASES)
_NON_APPLICABLE_LINES = frozenset({"darvin", "rsi-research"})
_NON_APPLICABLE_TASKS = frozenset({"darvin", "research", "traffic"})


def _as_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    return fval if isfinite(fval) else None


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


def _has_unconfirmed_seats(value: Any) -> bool:
    if isinstance(value, (list, tuple, set)):
        return len(value) > 0
    return value is not None


def _validate_confirmation_doc(
    doc: dict[str, Any],
    *,
    expected_accounts: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Validate a PLATFORM_FINAL_CONFIRMATION.json document strictly.

    Requires complete account refs with zero unconfirmed/missing seats for accounts-based receipts,
    or confirmed=True with non-empty confirmed submission IDs and no unconfirmed seats for trusted
    legacy receipts. Returns normalized account->refs map for cross-source conflict detection.
    """
    empty = {
        "confirmed": False,
        "confirmed_ids": [],
        "account_refs": None,
        "operator": None,
        "confirmed_at_utc": None,
        "explicitly_unconfirmed": False,
    }
    if not isinstance(doc, dict):
        return empty

    operator = doc.get("operator")
    confirmed_at_utc = doc.get("confirmed_at_utc")

    def _unconfirmed() -> dict[str, Any]:
        return {**empty, "operator": operator, "confirmed_at_utc": confirmed_at_utc, "explicitly_unconfirmed": True}

    if "accounts" in doc and isinstance(doc.get("accounts"), list):
        raw_accts = doc["accounts"]
        if not raw_accts or any(not isinstance(a, dict) for a in raw_accts):
            return _unconfirmed()
        all_ids: list[str] = []
        account_refs: dict[str, set[str]] = {}
        for acct in raw_accts:
            if acct.get("missing") is True or acct.get("absent") is True:
                return _unconfirmed()
            acct_status = str(acct.get("status") or "").strip().lower()
            if acct_status and acct_status != "confirmed":
                return _unconfirmed()
            if _has_unconfirmed_seats(acct.get("unconfirmed_seats")):
                return _unconfirmed()
            raw_refs = acct.get("confirmed_refs")
            if not isinstance(raw_refs, list):
                return _unconfirmed()
            refs = [str(r).strip() for r in raw_refs if str(r).strip()]
            if not refs:
                return _unconfirmed()
            acct_name = str(acct.get("account") or "").strip().lower()
            account_refs.setdefault(acct_name, set()).update(refs)
            all_ids.extend(refs)
        if expected_accounts:
            exp_set = {str(a).strip().lower() for a in expected_accounts if str(a).strip()}
            if exp_set - set(account_refs.keys()):
                return _unconfirmed()
        return {
            "confirmed": True,
            "confirmed_ids": all_ids,
            "account_refs": {k: frozenset(v) for k, v in account_refs.items()},
            "operator": operator,
            "confirmed_at_utc": confirmed_at_utc,
            "explicitly_unconfirmed": False,
        }

    if doc.get("confirmed") is True:
        if _has_unconfirmed_seats(doc.get("unconfirmed_seats")):
            return _unconfirmed()
        raw_ids = doc.get("confirmed_submission_ids")
        if not isinstance(raw_ids, list):
            raw_ids = doc.get("confirmed_refs")
        ids = [str(x).strip() for x in raw_ids if str(x).strip()] if isinstance(raw_ids, list) else []
        if ids:
            acct_raw = doc.get("account")
            acct_refs = (
                {str(acct_raw).strip().lower(): frozenset(ids)}
                if isinstance(acct_raw, str) and acct_raw.strip()
                else None
            )
            return {
                "confirmed": True,
                "confirmed_ids": ids,
                "account_refs": acct_refs,
                "operator": operator,
                "confirmed_at_utc": confirmed_at_utc,
                "explicitly_unconfirmed": False,
            }
        return _unconfirmed()

    if doc.get("confirmed") is False:
        return _unconfirmed()

    return empty


def _confirmation_pair_conflicts(ph_eval: dict[str, Any], rr_eval: dict[str, Any]) -> str | None:
    """Detect any mismatch between authoritative private/host and compat run_root confirmation receipts."""
    if ph_eval["confirmed"] and rr_eval["confirmed"]:
        ph_accts = ph_eval["account_refs"]
        rr_accts = rr_eval["account_refs"]
        if ph_accts is not None and rr_accts is not None:
            if set(ph_accts.keys()) != set(rr_accts.keys()):
                return "confirmation_conflict: private_host_and_run_root_accounts_mismatch"
            if ph_accts != rr_accts:
                return "confirmation_conflict: private_host_and_run_root_refs_mismatch"
            return None
        if frozenset(ph_eval["confirmed_ids"]) != frozenset(rr_eval["confirmed_ids"]):
            return "confirmation_conflict: private_host_and_run_root_refs_mismatch"
        return None
    if ph_eval["confirmed"] and not rr_eval["confirmed"]:
        return "confirmation_conflict: run_root_unconfirmed_conflicts_with_private_host"
    if not ph_eval["confirmed"] and rr_eval["confirmed"]:
        return "confirmation_conflict: private_host_unconfirmed_overrides_run_root"
    return None


def evaluate_final_selection_status(
    run_dir: Path,
    *,
    deadline_utc: str | None = None,
    private_dir: Path | None = None,
    now: float | None = None,
    line: str | None = None,
    task: str | None = None,
    existing_status: str | None = None,
    expected_accounts: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Compute pre-deadline manual final-selection confirmation status (read-only).

    Source priority:
      1. Authoritative: private_dir/host/PLATFORM_FINAL_CONFIRMATION.json
      2. Compatible: run_dir/PLATFORM_FINAL_CONFIRMATION.json
      3. Hint-only (never confirms): private_dir/PLATFORM_FINAL_CONFIRMATION.json
    Conflicts between authoritative and compatible sources (including differing accounts or refs
    when both claim confirmed) never cancel unconfirmed alerts.
    """
    now_ts = time.time() if now is None else float(now)
    run_dir = Path(run_dir)
    manifest = _read_json_safe(run_dir / "RUN_MANIFEST.json") or {}
    dl_str = deadline_utc or manifest.get("competition_deadline_utc")
    dl_epoch = _parse_iso_utc(dl_str)

    warnings: list[str] = []
    ph_doc = _read_json_safe(Path(private_dir) / "host" / "PLATFORM_FINAL_CONFIRMATION.json") if private_dir is not None else None
    rr_doc = _read_json_safe(run_dir / "PLATFORM_FINAL_CONFIRMATION.json")
    pr_doc = _read_json_safe(Path(private_dir) / "PLATFORM_FINAL_CONFIRMATION.json") if private_dir is not None else None

    legacy_private_root_hint = pr_doc is not None
    if legacy_private_root_hint:
        warnings.append("legacy_private_root_confirmation_unverified")

    ph_eval = _validate_confirmation_doc(ph_doc, expected_accounts=expected_accounts) if ph_doc is not None else None
    rr_eval = _validate_confirmation_doc(rr_doc, expected_accounts=expected_accounts) if rr_doc is not None else None

    confirmed = False
    confirmed_ids: list[str] = []
    operator = None
    confirmed_at_utc = None
    confirmation_source: str | None = None
    confirmation_conflict = False

    chosen_eval: dict[str, Any] | None = None
    fallback_eval: dict[str, Any] | None = None
    if ph_eval is not None and rr_eval is not None:
        conflict_reason = _confirmation_pair_conflicts(ph_eval, rr_eval)
        if conflict_reason is not None:
            confirmation_conflict = True
            warnings.append(conflict_reason)
        elif ph_eval["confirmed"]:
            chosen_eval, fallback_eval, confirmation_source = ph_eval, rr_eval, "private_host"
    elif ph_eval is not None and ph_eval["confirmed"]:
        chosen_eval, confirmation_source = ph_eval, "private_host"
    elif rr_eval is not None and rr_eval["confirmed"]:
        chosen_eval, confirmation_source = rr_eval, "run_root"

    if chosen_eval is not None:
        confirmed = True
        confirmed_ids = chosen_eval["confirmed_ids"]
        operator = chosen_eval["operator"] or (fallback_eval["operator"] if fallback_eval else None)
        confirmed_at_utc = chosen_eval["confirmed_at_utc"] or (fallback_eval["confirmed_at_utc"] if fallback_eval else None)

    eff_line = str(line or manifest.get("line") or "").strip().lower()
    eff_task = str(task or manifest.get("task") or "").strip().lower()
    eff_mode = str(manifest.get("mode") or "").strip().lower()
    explicitly_non_applicable = (
        eff_line in _NON_APPLICABLE_LINES
        or eff_task in _NON_APPLICABLE_TASKS
        or (eff_line != "kaggle-live" and eff_mode == "replay" and eff_task != "kaggle")
    )
    is_kaggle_line = (not explicitly_non_applicable) and (
        eff_line == "kaggle-live"
        or eff_task == "kaggle"
        or (bool(manifest.get("competition")) and eff_mode != "replay")
    )

    hours_left = round((dl_epoch - now_ts) / 3600.0, 2) if dl_epoch is not None else None
    deadline_missing = False
    if explicitly_non_applicable:
        status = "not_applicable"
    elif confirmed:
        status = "confirmed"
    elif dl_epoch is not None:
        if hours_left is not None and hours_left <= FINAL_SELECTION_CRITICAL_HOURS:
            status = "critical_6h"
        elif hours_left is not None and hours_left <= FINAL_SELECTION_URGENT_HOURS:
            status = "urgent_24h"
        else:
            status = "pending_manual_confirmation"
    else:
        norm_existing = str(existing_status or "").strip().lower()
        if norm_existing in _URGENT_FINAL_SELECTION_STATUSES:
            status = norm_existing
            deadline_missing = True
            warnings.append("missing_competition_deadline_utc: preserved_existing_urgent_status")
        elif is_kaggle_line:
            status = "unknown"
            deadline_missing = True
            warnings.append("missing_competition_deadline_utc")
        else:
            status = "not_applicable"

    return {
        "status": status,
        "confirmed": confirmed,
        "confirmed_submission_ids": confirmed_ids,
        "confirmed_at_utc": confirmed_at_utc,
        "operator": operator,
        "competition_deadline_utc": dl_str,
        "hours_to_deadline": hours_left,
        "confirmation_source": confirmation_source,
        "confirmation_conflict": confirmation_conflict,
        "legacy_private_root_hint": legacy_private_root_hint,
        "deadline_missing": deadline_missing,
        "warnings": warnings,
    }


def classify_lifecycle(
    phase: str | None,
    *,
    last_error: str | None = None,
    writer_exited_at: Any = None,
    box_stopped: bool | None = None,
    gpu_lease: Any = None,
) -> dict[str, Any]:
    """Classify canonical Gen 2 phase, lifecycle_state, effective_status, and GPU lease occupancy."""
    p = (phase or "unknown").strip().lower() or "unknown"
    eff_phase = p
    eff_error = last_error

    if writer_exited_at is not None and p in _ACTIVE_PHASE_SET:
        eff_phase = "exited"
        eff_status = "crashed"
        lifecycle_state = "crashed"
        eff_error = last_error or "writer exited without sealing"
    elif p in _ACTIVE_PHASE_SET:
        eff_status = "running"
        lifecycle_state = "active"
    elif p == "sealed":
        eff_status = "completed" if not last_error else "completed_with_error"
        lifecycle_state = "sealed"
    elif p == "fault":
        eff_status = "crashed"
        lifecycle_state = "fault"
    elif p == "exited":
        eff_status = "crashed"
        lifecycle_state = "crashed"
    else:
        eff_status = p or "unknown"
        lifecycle_state = "unknown"

    holds_gpu_lease = bool(isinstance(gpu_lease, dict) and gpu_lease)
    return {
        "phase": eff_phase,
        "lifecycle_state": lifecycle_state,
        "effective_status": eff_status,
        "box_stopped": box_stopped if isinstance(box_stopped, bool) else None,
        "holds_gpu_lease": holds_gpu_lease,
        "last_error": eff_error,
    }


def _effective_status(phase: str, last_error: str | None) -> str:
    return classify_lifecycle(phase, last_error=last_error)["effective_status"]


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


def _pick_existing_urgent_status(board: dict[str, Any], live: dict[str, Any]) -> str | None:
    """Prefer the most urgent prior final_selection_status without letting default not_applicable erase it."""
    candidates = [
        str(src.get("final_selection_status") or "").strip().lower()
        for src in (board, live)
        if isinstance(src, dict)
    ]
    for urgent in URGENT_FINAL_SELECTION_STATUSES:
        if urgent in candidates:
            return urgent
    for cand in candidates:
        if cand and cand != "not_applicable":
            return cand
    return None


def _pick_dict_field(primary: dict[str, Any], secondary: dict[str, Any], key: str) -> dict[str, Any]:
    if key in primary and isinstance(primary[key], dict):
        return primary[key]
    if isinstance(secondary.get(key), dict):
        return secondary[key]
    return {}


def _pick_nullable_dict(primary: dict[str, Any], secondary: dict[str, Any], key: str) -> dict[str, Any] | None:
    raw = primary[key] if key in primary else secondary.get(key)
    return raw if isinstance(raw, dict) else None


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
    run_state = _read_json_safe(Path(private_dir) / "RUN.json") if private_dir is not None else None
    cost_file = _read_json_safe(run_dir / "COST_SUMMARY.json")
    cost = cost_file if cost_file is not None else (
        live["cost_summary"] if ("cost_summary" in live and isinstance(live["cost_summary"], dict))
        else (board.get("cost_summary") if isinstance(board.get("cost_summary"), dict) else {})
    )
    manifest = _read_json_safe(run_dir / "RUN_MANIFEST.json") or {}
    seal = _read_json_safe(run_dir / "FINAL_SELECTION_RECEIPT.json") or _read_json_safe(run_dir / "trajectory/FINAL_SELECTION_RECEIPT.json")
    if seal is None and private_dir is not None:
        seal = _read_json_safe(Path(private_dir) / "host/FINAL_SELECTION_RECEIPT.json")

    live_ts = _as_finite_float(live.get("updated_at"))
    board_reconciled_ts = _as_finite_float(board.get("reconciled_at"))
    board_hb_ts = _as_finite_float(board.get("heartbeat"))
    board_ts = board_reconciled_ts if board_reconciled_ts is not None else board_hb_ts
    live_phase_norm = str(live.get("phase") or "").strip().lower()
    board_phase_norm = str(board.get("phase") or "").strip().lower()
    board_is_newer_receipt = bool(
        (board_reconciled_ts is not None and (live_ts is None or board_reconciled_ts > live_ts))
        or (board_ts is not None and live_ts is not None and board_ts > live_ts)
        or (board_phase_norm == "sealed" and live_phase_norm != "sealed")
    )

    run_state_phase_norm = str((run_state or {}).get("phase") or "").strip().lower()
    run_id = str(live.get("run_id") or board.get("run_id") or manifest.get("run_id") or run_dir.name)
    if board_phase_norm in {"sealed", "fault"} and (
        board_is_newer_receipt or run_state_phase_norm == board_phase_norm
    ):
        raw_phase = str(board.get("phase"))
    elif run_state_phase_norm in {"sealed", "fault"} and live_phase_norm in _ACTIVE_PHASE_SET:
        raw_phase = str((run_state or {}).get("phase"))
    else:
        raw_phase = str(live.get("phase") or board.get("phase") or (run_state or {}).get("phase") or "unknown")
    raw_last_error = live["last_error"] if "last_error" in live else board.get("last_error")
    if raw_last_error is None and board_is_newer_receipt and board.get("last_error") is not None:
        raw_last_error = board.get("last_error")

    box_stopped: bool | None = None
    for candidate_src in (live, board, run_state or {}):
        if isinstance(candidate_src.get("box_stopped"), bool):
            box_stopped = candidate_src["box_stopped"]
            break

    if "gpu_lease" in live:
        gpu_lease = live["gpu_lease"]
    elif "gpu_lease" in board:
        gpu_lease = board["gpu_lease"]
    else:
        gpu_lease = None
    if gpu_lease is None and isinstance(run_state, dict) and isinstance(run_state.get("lease"), dict):
        if box_stopped is False or (raw_phase.strip().lower() in _ACTIVE_PHASE_SET and box_stopped is not True):
            gpu_lease = run_state["lease"]

    lc = classify_lifecycle(
        raw_phase,
        last_error=raw_last_error,
        writer_exited_at=(run_state or {}).get("writer_exited_at") if isinstance(run_state, dict) else None,
        box_stopped=box_stopped,
        gpu_lease=gpu_lease,
    )
    phase = lc["phase"]
    last_error = lc["last_error"]

    # Item ⑥ field contract: explicit key presence in LIVE clears stale BOARD; newer verified BOARD receipt wins for public_lb_verified.
    raw_champ = _pick_nullable_dict(live, board, "dev_champion")
    champ = raw_champ or {}

    if board_is_newer_receipt and isinstance(board.get("public_lb_verified"), dict):
        pub_lb = board["public_lb_verified"]
    else:
        pub_lb = _pick_nullable_dict(live, board, "public_lb_verified")

    pub_lb_pending = _pick_dict_field(board, live, "public_lb_pending")
    sub_quota = _pick_nullable_dict(board, live, "subscription_quota")
    raw_budget = _pick_nullable_dict(live, board, "budget")
    budget = raw_budget or {}
    eval_q = _pick_dict_field(live, board, "eval_queue")
    tool_errors = _pick_dict_field(live, board, "tool_errors")

    if board_is_newer_receipt and isinstance(board.get("submit_circuit_breaker"), dict):
        breaker = board["submit_circuit_breaker"]
    else:
        breaker = _pick_dict_field(live, board, "submit_circuit_breaker") or {"open": False}

    fs_info = evaluate_final_selection_status(
        run_dir,
        deadline_utc=live.get("competition_deadline_utc") or board.get("competition_deadline_utc") or manifest.get("competition_deadline_utc"),
        private_dir=private_dir,
        now=now_ts,
        line=manifest.get("line"),
        task=manifest.get("task"),
        existing_status=_pick_existing_urgent_status(board, live),
    )

    log_text = _read_text_safe(run_dir / "LIVE_PROGRESS.log") or ""
    log_lines = log_text.splitlines()[-log_tail_lines:] if log_text else []
    inbox_md = _read_text_safe(run_dir / "inbox/INBOX.md") or _read_text_safe(run_dir / "trajectory/INBOX.md") or ""
    traj_md = _read_text_safe(run_dir / "trajectory/TRAJECTORY.md") or ""

    updated_at = max((t for t in (live_ts, board_ts) if t is not None), default=None)
    if updated_at is None:
        for fname in ("LIVE_STATUS.json", "BOARD_SUMMARY.json", "LIVE_PROGRESS.log"):
            p = run_dir / fname
            if p.is_file():
                updated_at = p.stat().st_mtime
                break

    is_active = lc["lifecycle_state"] == "active"
    heartbeat_stale = bool(
        is_active and isinstance(updated_at, (int, float)) and (now_ts - float(updated_at)) > HEARTBEAT_STALE_WARN_SEC
    )
    telemetry_freshness = ("stale" if heartbeat_stale else "fresh") if is_active else "ended"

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
        "raw_status": raw_phase,
        "effective_status": lc["effective_status"],
        "lifecycle_state": lc["lifecycle_state"],
        "phase": phase,
        "box_stopped": lc["box_stopped"],
        "holds_gpu_lease": lc["holds_gpu_lease"],
        "gpu_lease": gpu_lease if isinstance(gpu_lease, dict) else None,
        "heartbeat_stale": heartbeat_stale,
        "telemetry_freshness": telemetry_freshness,
        "elapsed_seconds": live.get("elapsed_sec"),
        "remaining_seconds": live.get("remaining_sec") if live.get("remaining_sec") is not None else board.get("remaining_sec"),
        "last_activity_epoch": updated_at,
        "best_local_score": champ.get("dev_score") if isinstance(champ, dict) else None,
        "best_local_candidate_id": champ.get("id") if isinstance(champ, dict) else None,
        "best_public_score": pub_lb.get("score") if isinstance(pub_lb, dict) else None,
        "dev_champion": raw_champ if isinstance(raw_champ, dict) else None,
        "public_lb_verified": pub_lb,
        "public_lb_pending": pub_lb_pending,
        "subscription_quota": sub_quota,
        "eval_queue": eval_q,
        "budget": raw_budget if isinstance(raw_budget, dict) else None,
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
