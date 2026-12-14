"""Read-only Gen 2 / Pi 1.8.0 run discovery, status parsing, and secure NOTES.md reader."""

from __future__ import annotations

import json
import os
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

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
_ACTIVE_PHASES = {"init", "starting", "research", "waiting_for_help", "waiting_for_quota", "platform_followup"}
MAX_NOTES_BYTES = 262144  # 256 KB hard cap


def _read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if not path.is_file():
            return None
        raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return raw if isinstance(raw, dict) else None
    except (OSError, ValueError):
        return None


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


def _effective_status(phase: str, last_error: Any) -> str:
    p = (phase or "unknown").strip().lower()
    if p in _ACTIVE_PHASES:
        return "running"
    if p == "sealed":
        return "completed" if not last_error else "completed_with_error"
    if p == "fault":
        return "crashed"
    return p or "unknown"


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


def _is_within_root(target: Path, root: Path) -> bool:
    try:
        target.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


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


def evaluate_gen2_final_selection(
    run_dir: Path,
    *,
    deadline_utc: Optional[str],
    private_dir: Optional[Path],
    now: float,
    existing_status: Optional[str] = None,
) -> Dict[str, Any]:
    dl_epoch = _parse_iso_utc(deadline_utc)
    conf_doc = None
    conf_paths = [run_dir / "PLATFORM_FINAL_CONFIRMATION.json"]
    if private_dir is not None:
        conf_paths.append(private_dir / "host" / "PLATFORM_FINAL_CONFIRMATION.json")
        conf_paths.append(private_dir / "PLATFORM_FINAL_CONFIRMATION.json")
    for cand in conf_paths:
        doc = _read_json_safe(cand)
        if doc is not None:
            conf_doc = doc
            break

    confirmed = False
    confirmed_ids: List[str] = []
    operator = None
    confirmed_at_utc = None
    if isinstance(conf_doc, dict):
        if conf_doc.get("confirmed") is True:
            confirmed = True
            confirmed_ids = [
                str(x) for x in (conf_doc.get("confirmed_submission_ids") or []) if str(x).strip()
            ]
            operator = conf_doc.get("operator")
            confirmed_at_utc = conf_doc.get("confirmed_at_utc")
        elif isinstance(conf_doc.get("accounts"), list):
            accts = [a for a in conf_doc["accounts"] if isinstance(a, dict)]
            if accts and all(not a.get("unconfirmed_seats") and a.get("confirmed_refs") for a in accts):
                confirmed = True
                confirmed_ids = [str(r) for a in accts for r in (a.get("confirmed_refs") or [])]

    hours_left = round((dl_epoch - now) / 3600.0, 2) if dl_epoch is not None else None
    if confirmed:
        status = "confirmed"
    elif dl_epoch is None:
        status = existing_status or "not_applicable"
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
        "competition_deadline_utc": deadline_utc,
        "hours_to_deadline": hours_left,
    }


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


def _is_gen2_dir(cur: Path) -> bool:
    """Confirm directory is a Gen 2 / Pi 1.8.0 run, excluding legacy non-Gen-2 LIVE_STATUS.json."""
    for fname in ("BOARD_SUMMARY.json", "LIVE_STATUS.json"):
        p = cur / fname
        if p.is_file():
            doc = _read_json_safe(p)
            if doc:
                schema = str(doc.get("schema") or "").lower()
                if schema.startswith("gen2") or "protocol_version" in doc:
                    return True
                if "run_id" in doc and "phase" in doc:
                    return True
    mf_path = cur / "RUN_MANIFEST.json"
    if mf_path.is_file():
        mf = _read_json_safe(mf_path)
        if mf:
            schema = str(mf.get("schema") or "").lower()
            if schema.startswith("gen2") or "protocol_version" in mf:
                return True
    return False


def discover_gen2_run_dirs(
    roots: Sequence[str],
    *,
    state_dir: Optional[Path] = None,
    max_depth: int = 5,
) -> List[Tuple[Path, Optional[Path]]]:
    """Read-only discovery of Gen 2 run dirs across configured roots and state_dir."""
    seen: Dict[Path, Optional[Path]] = {}
    state_by_run_id: Dict[str, Path] = {}

    if state_dir is not None and state_dir.is_dir():
        try:
            for entry in sorted(state_dir.iterdir()):
                if not entry.is_dir() or entry.name.startswith("_"):
                    continue
                state_by_run_id[entry.name] = entry.resolve()
                run_json = _read_json_safe(entry / "RUN.json")
                if run_json and run_json.get("run_path"):
                    rp = Path(str(run_json["run_path"]))
                    if rp.is_dir():
                        seen[rp.resolve()] = entry.resolve()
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

            if _is_gen2_dir(cur):
                priv = state_by_run_id.get(cur.name)
                if real_cur not in seen or (seen[real_cur] is None and priv is not None):
                    seen[real_cur] = priv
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

    board = _read_json_safe(run_dir / "BOARD_SUMMARY.json") or {}
    if not board and private_dir is not None:
        board = _read_json_safe(private_dir / "BOARD_SUMMARY.json") or {}
    live = _read_json_safe(run_dir / "LIVE_STATUS.json") or {}
    manifest = _read_json_safe(run_dir / "RUN_MANIFEST.json") or {}
    run_state = _read_json_safe(private_dir / "RUN.json") if private_dir is not None else None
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
    if seal is None and private_dir is not None:
        seal = (
            _read_json_safe(private_dir / "host" / "FINAL_SELECTION_RECEIPT.json")
            or _read_json_safe(private_dir / "FINAL_SELECTION_RECEIPT.json")
        )

    # Merge circuit breaker from run_dir / board / live / private state dir
    breaker: Dict[str, Any] = {"open": False, "reason": None, "ts_utc": None, "submission_id": None}
    for cand_b in (
        board.get("submit_circuit_breaker"),
        live.get("submit_circuit_breaker"),
        (board.get("submissions") or {}).get("circuit_breaker") if isinstance(board.get("submissions"), dict) else None,
        _read_json_safe(run_dir / "SUBMIT_CIRCUIT_BREAKER.json"),
        _read_json_safe(private_dir / "SUBMIT_CIRCUIT_BREAKER.json") if private_dir else None,
        _read_json_safe(private_dir / "host" / "SUBMIT_CIRCUIT_BREAKER.json") if private_dir else None,
    ):
        if isinstance(cand_b, dict):
            if cand_b.get("open") is True or not breaker.get("open"):
                breaker = {
                    "open": bool(cand_b.get("open")),
                    "reason": cand_b.get("reason"),
                    "ts_utc": cand_b.get("ts_utc"),
                    "submission_id": cand_b.get("submission_id"),
                }

    run_id = str(live.get("run_id") or board.get("run_id") or manifest.get("run_id") or run_dir.name)
    phase = str(live.get("phase") or board.get("phase") or (run_state or {}).get("phase") or "unknown")
    last_error = live.get("last_error") or board.get("last_error")
    mode = str(manifest.get("mode") or live.get("mode") or board.get("mode") or "replay")
    worker = manifest.get("worker") or (run_state or {}).get("host")
    competition = str(manifest.get("competition") or manifest.get("task") or (seal or {}).get("task") or "gen2")
    task_name = str(manifest.get("task") or competition)

    gpu_lease = live.get("gpu_lease") or board.get("gpu_lease") or ((run_state or {}).get("lease") if phase in _ACTIVE_PHASES else None)
    gpu_indices = manifest.get("gpu_indices")
    if gpu_indices is None and isinstance(gpu_lease, dict):
        if isinstance(gpu_lease.get("gpu_indices"), list):
            gpu_indices = gpu_lease["gpu_indices"]
        elif gpu_lease.get("gpu_index") is not None:
            gpu_indices = [gpu_lease["gpu_index"]]
        elif gpu_lease.get("index") is not None:
            gpu_indices = [gpu_lease["index"]]

    container_id = (
        live.get("container_id")
        or board.get("container_id")
        or (gpu_lease.get("container_id") if isinstance(gpu_lease, dict) else None)
        or ((run_state or {}).get("container_id") if phase in _ACTIVE_PHASES else None)
    )
    container_name = (
        (gpu_lease.get("container_name") if isinstance(gpu_lease, dict) else None)
        or ((run_state or {}).get("container_name") if phase in _ACTIVE_PHASES else None)
    )

    dev_champ = live.get("dev_champion") or board.get("dev_champion") or {}
    probe_ok, official_5fold, failure_reason = _extract_deploy_probe(dev_champ)
    pub_lb_verified = live.get("public_lb_verified") or board.get("public_lb_verified")
    pub_lb_pending = live.get("public_lb_pending") or board.get("public_lb_pending") or {}
    raw_eq = live.get("eval_queue") or board.get("eval_queue") or {}
    eval_queue = (
        {
            "scored": _safe_int(raw_eq.get("scored"), 0) or 0,
            "running": _safe_int(raw_eq.get("running"), 0) or 0,
            "queued": _safe_int(raw_eq.get("queued"), 0) or 0,
            "failed": _safe_int(raw_eq.get("failed"), 0) or 0,
        }
        if isinstance(raw_eq, dict)
        else {}
    )
    budget = live.get("budget") or board.get("budget") or {}
    sub_quota = live.get("subscription_quota") or board.get("subscription_quota") or {}
    tool_errors = live.get("tool_errors") or board.get("tool_errors") or {}
    diagnostics = board.get("diagnostics") or live.get("diagnostics") or []

    deadline_utc = (
        live.get("competition_deadline_utc")
        or board.get("competition_deadline_utc")
        or manifest.get("competition_deadline_utc")
    )
    existing_fs = live.get("final_selection_status") or board.get("final_selection_status")
    fs_info = evaluate_gen2_final_selection(
        run_dir,
        deadline_utc=deadline_utc,
        private_dir=private_dir,
        now=now_ts,
        existing_status=str(existing_fs) if existing_fs else None,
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

    remaining_sec = live.get("remaining_sec")
    if remaining_sec is None:
        remaining_sec = board.get("remaining_sec")

    controller_pid = (
        (gpu_lease.get("controller_pid") if isinstance(gpu_lease, dict) else None)
        or (run_state.get("controller_pid") if isinstance(run_state, dict) else None)
        or (
            ((run_state or {}).get("lease") or {}).get("controller_pid")
            if isinstance((run_state or {}).get("lease"), dict)
            else None
        )
        or live.get("controller_pid")
        or board.get("controller_pid")
    )
    lease_until = (
        (gpu_lease.get("lease_until") if isinstance(gpu_lease, dict) else None)
        or (gpu_lease.get("deadline_epoch") if isinstance(gpu_lease, dict) else None)
        or (
            ((run_state or {}).get("lease") or {}).get("lease_until")
            if isinstance((run_state or {}).get("lease"), dict)
            else None
        )
        or (
            ((run_state or {}).get("lease") or {}).get("deadline_epoch")
            if isinstance((run_state or {}).get("lease"), dict)
            else None
        )
    )

    run_deadline = (
        live.get("submission_end")
        or board.get("submission_end")
        or live.get("research_end")
        or board.get("research_end")
    )
    if not isinstance(run_deadline, (int, float)) or isinstance(run_deadline, bool):
        if (
            isinstance(updated_at, (int, float))
            and not isinstance(updated_at, bool)
            and isinstance(remaining_sec, (int, float))
            and not isinstance(remaining_sec, bool)
        ):
            run_deadline = float(updated_at) + max(0.0, float(remaining_sec))
        else:
            run_deadline = None

    writer_exited_at = (run_state or {}).get("writer_exited_at")
    eff_status = _effective_status(phase, last_error)
    if eff_status == "running":
        pid_alive = _pid_is_alive(controller_pid)
        writer_alive = _writer_lock_is_held(private_dir, held_locks=held_locks)
        heartbeat_age = (
            (now_ts - float(updated_at))
            if isinstance(updated_at, (int, float)) and not isinstance(updated_at, bool)
            else None
        )
        if writer_exited_at is not None and writer_alive is not True:
            eff_status = "crashed"
            phase = "exited"
            gpu_lease = None
            container_id = None
            container_name = None
            remaining_sec = None
            if not last_error:
                last_error = "writer exited without sealing"
        elif pid_alive is False and writer_alive is not True:
            eff_status = "crashed"
            phase = "exited"
            gpu_lease = None
            container_id = None
            container_name = None
            remaining_sec = None
            if not last_error:
                last_error = f"controller_pid {controller_pid} exited without sealing"
        elif writer_alive is False:
            eff_status = "crashed"
            phase = "exited"
            gpu_lease = None
            container_id = None
            container_name = None
            remaining_sec = None
            if not last_error:
                last_error = "writer.lock not held (controller exited without sealing)"
        elif (
            writer_alive is not True
            and isinstance(lease_until, (int, float))
            and not isinstance(lease_until, bool)
            and now_ts > float(lease_until) + 120.0
            and heartbeat_age is not None
            and heartbeat_age > 600.0
        ):
            eff_status = "crashed"
            phase = "expired"
            gpu_lease = None
            container_id = None
            container_name = None
            remaining_sec = None
            if not last_error:
                last_error = "gpu_lease expired without sealing"
        elif (
            writer_alive is not True
            and pid_alive is not True
            and isinstance(run_deadline, (int, float))
            and now_ts > float(run_deadline) + 120.0
            and heartbeat_age is not None
            and heartbeat_age > 600.0
        ):
            eff_status = "crashed"
            phase = "expired"
            gpu_lease = None
            container_id = None
            container_name = None
            remaining_sec = None
            if not last_error:
                last_error = "run deadline expired without sealing"

    elapsed_sec = live.get("elapsed_sec")
    if elapsed_sec is None and manifest.get("created_at") and updated_at:
        try:
            elapsed_sec = max(0.0, float(updated_at) - float(manifest["created_at"]))
        except (TypeError, ValueError):
            elapsed_sec = None

    recent_events = live.get("recent_events") if isinstance(live.get("recent_events"), list) else []

    low_id = run_id.lower()
    low_task = task_name.lower()
    low_dir = str(run_dir).lower()
    if "darvin" in low_id or "darvin" in low_task or "ppt322" in low_id or "word" in low_id:
        inferred_line = "darvin"
    elif (
        "traffic" in low_id
        or "traffic" in low_task
        or "mlebench" in low_id
        or "rsi-research" in low_id
        or "research" in low_id
        or "/rsi-research/" in low_dir
    ):
        inferred_line = "research"
    else:
        inferred_line = "kaggle"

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
        "writer_exited_at": writer_exited_at,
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
    out = [
        parse_gen2_run(rdir, private_dir=pdir, now=now_ts, held_locks=held_locks)
        for rdir, pdir in discovered
    ]
    out.sort(
        key=lambda r: (
            0 if r.get("effective_status") == "running" else 1,
            -(float(r.get("updated_at") or 0.0)),
            str(r.get("run_id") or ""),
        )
    )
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
