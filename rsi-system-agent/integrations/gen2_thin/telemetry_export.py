"""Unified Gen 2 telemetry export in Pi-compatible JSONL format for tokscale & rd-cockpit.

Every completed Host ModelRelay request with non-zero token usage is converted into a
canonical Pi session assistant-message JSONL record with exact uncached/cached token math:

    usage.input      = max(0, input_tokens - cached_input_tokens - cache_write_input_tokens)
    usage.cacheRead  = cached_input_tokens
    usage.cacheWrite = cache_write_input_tokens
    usage.output     = output_tokens
    usage.reasoning  = 0   (OpenAI Responses reasoning_output_tokens is a subset of output_tokens)
    usage.totalTokens = usage.input + usage.output + usage.cacheRead + usage.cacheWrite

Verified against tokscale 4.23.1 (`--client pi --json` & `graph --client pi`) and
rd-cockpit (`usage_requests`) so `input + cacheRead + cacheWrite + output` equals exact
total tokens with zero off-by-cache inflation and zero double-counting.
"""

from __future__ import annotations

from contextlib import contextmanager, suppress
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
from threading import Lock
import time
from typing import Any, Iterable

DEFAULT_TELEMETRY_PI_SESSIONS_DIR = Path("/mnt/zt/disk4/.telemetry/pi-sessions")
TELEMETRY_DIR_ENV = "GEN2_TELEMETRY_PI_SESSIONS_DIR"
DEFAULT_CWD_FALLBACK = "/mnt/disk1/zengzhitao/rsi-lab"

_PHANROUTER_MODEL_RE = re.compile(r"^phanrouter-PR-O-([0-9][A-Za-z0-9._-]*)$", re.IGNORECASE)
_SAFE_RUN_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_FIXTURE_MODELS = frozenset({"gen2-fixture", "fixture", "test-fixture"})


def default_telemetry_dir() -> Path | None:
    """Resolve canonical Pi telemetry export directory (overrideable via env)."""
    raw = os.environ.get(TELEMETRY_DIR_ENV)
    if raw is not None:
        cleaned = raw.strip()
        return Path(cleaned) if cleaned else None
    return DEFAULT_TELEMETRY_PI_SESSIONS_DIR


def safe_run_id(run_id: str) -> str:
    """Sanitize a run_id into a safe single filename stem."""
    cleaned = _SAFE_RUN_ID_RE.sub("_", str(run_id or "").strip()).strip("._")
    return cleaned or "gen2-unknown-run"


def _iso_utc(ts: Any) -> str:
    if isinstance(ts, (int, float)) and ts > 0:
        dt = datetime.fromtimestamp(float(ts), tz=timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"
    if isinstance(ts, str) and ts.strip():
        return ts.strip()
    dt = datetime.now(tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


def _epoch_ms(ts: Any) -> int:
    if isinstance(ts, (int, float)) and ts > 0:
        return int(round(float(ts) * 1000))
    return int(round(time.time() * 1000))


def normalize_model(row: dict[str, Any]) -> str | None:
    """Return canonical upstream model ID suitable for tokscale pricing and aggregation."""
    upstream = str(row.get("upstream_model") or "").strip()
    requested = str(row.get("requested_model") or "").strip()
    candidate = upstream or requested
    if not candidate:
        return None
    low = candidate.lower()
    if low in _FIXTURE_MODELS or low.startswith("gen2-fixture"):
        return None
    match = _PHANROUTER_MODEL_RE.match(candidate)
    if match:
        return f"gpt-{match.group(1)}"
    return candidate


def resolve_provider(row: dict[str, Any]) -> str:
    """Distinguish subscription (`openai-codex`), personal Phanthy (`phanthy_local_api`), RSI (`phanrouter`), and gateway."""
    pool = str(row.get("upstream_pool") or "").strip().lower()
    if pool == "subscription":
        return "openai-codex"
    if pool == "personal":
        return "phanthy_local_api"
    if pool == "rsi_api":
        return "phanrouter"
    mode = str(row.get("upstream_mode") or "").strip().lower()
    requested = str(row.get("requested_model") or "").strip().lower()
    service = str(row.get("upstream_service") or "").strip().lower()
    if mode == "subscription" or service == "openai_codex_subscription":
        return "openai-codex"
    if service in ("phanthy", "phanthy_local_api"):
        return "phanthy_local_api"
    if service == "phanrouter" or "phanrouter" in requested:
        return "phanrouter"
    if mode == "gateway":
        return "gateway"
    return "gen2"


def extract_pi_usage(usage: Any) -> dict[str, Any] | None:
    """Convert ModelRelay usage dict into Pi JSONL usage dict with exact uncached input math."""
    if not isinstance(usage, dict):
        return None
    try:
        raw_input = max(0, int(usage.get("input_tokens") or 0))
        output_tokens = max(0, int(usage.get("output_tokens") or 0))
        cache_read = max(0, int(usage.get("cached_input_tokens") or 0))
        cache_write = max(0, int(usage.get("cache_write_input_tokens") or 0))
    except (TypeError, ValueError):
        return None
    uncached_input = max(0, raw_input - cache_read - cache_write)
    total_tokens = uncached_input + output_tokens + cache_read + cache_write
    if total_tokens <= 0:
        return None
    return {
        "input": uncached_input,
        "output": output_tokens,
        "cacheRead": cache_read,
        "cacheWrite": cache_write,
        "reasoning": 0,
        "totalTokens": total_tokens,
        "cost": {
            "input": 0,
            "output": 0,
            "cacheRead": 0,
            "cacheWrite": 0,
            "total": 0,
            "totalFromProvider": False,
        },
    }


def deterministic_entry_id(run_id: str, row: dict[str, Any]) -> str:
    """Compute a stable deterministic Pi message entry ID shared by live dual-write and backfill."""
    usage = row.get("usage") if isinstance(row.get("usage"), dict) else {}
    ts = row.get("timestamp")
    started = row.get("request_started_at")
    key_payload = {
        "run_id": safe_run_id(run_id),
        "ts": round(float(ts), 6) if isinstance(ts, (int, float)) else str(ts or ""),
        "started": round(float(started), 6) if isinstance(started, (int, float)) else str(started or ""),
        "path": str(row.get("path") or ""),
        "mode": str(row.get("upstream_mode") or ""),
        "req_model": str(row.get("requested_model") or ""),
        "up_model": str(row.get("upstream_model") or ""),
        "resp_id": str(row.get("upstream_response_id") or ""),
        "in": int(usage.get("input_tokens") or 0),
        "out": int(usage.get("output_tokens") or 0),
        "cr": int(usage.get("cached_input_tokens") or 0),
        "cw": int(usage.get("cache_write_input_tokens") or 0),
    }
    digest = hashlib.sha256(
        json.dumps(key_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return f"g2-{digest[:16]}"


def build_session_header(run_id: str, *, run_dir: Path | str | None = None, timestamp: Any = None) -> dict[str, Any]:
    cwd = str(run_dir) if run_dir else DEFAULT_CWD_FALLBACK
    return {
        "type": "session",
        "version": 3,
        "id": safe_run_id(run_id),
        "timestamp": _iso_utc(timestamp),
        "cwd": cwd,
    }


def _resolve_api_label(path: Any) -> str:
    if path == "/v1/messages":
        return "anthropic-messages"
    if path == "/v1/chat/completions":
        return "openai-completions"
    return "openai-responses"


def relay_row_to_pi_record(
    run_id: str,
    row: dict[str, Any],
    *,
    parent_id: str | None = None,
) -> dict[str, Any] | None:
    """Convert one ModelRelay audit row into a Pi assistant-message JSONL record.

    Returns None for rejected/unbilled/unmetered/0-token/fixture requests.
    Metered partial or errored streams that were delivered to the client are
    tagged with `stopReason = "error"`.
    """
    if not isinstance(row, dict):
        return None
    status = row.get("status")
    error = row.get("error")
    stream_complete = row.get("stream_complete")
    # Skip rejected / unbilled requests (HTTP >= 400, route_mismatch cap/model rejection,
    # or non-200 errored partial streams).
    if isinstance(status, int) and status >= 400:
        return None
    if error == "route_mismatch":
        return None
    if error and stream_complete is False and status != 200:
        return None
    pi_usage = extract_pi_usage(row.get("usage"))
    if pi_usage is None:
        return None
    model = normalize_model(row)
    if not model:
        return None
    provider = resolve_provider(row)
    ts = row.get("timestamp") or row.get("request_started_at")
    entry_id = deterministic_entry_id(run_id, row)
    api = _resolve_api_label(row.get("path"))
    stop_reason = "error" if (bool(error) or stream_complete is False) else "stop"
    message: dict[str, Any] = {
        "role": "assistant",
        "content": [],
        "api": api,
        "provider": provider,
        "model": model,
        "usage": pi_usage,
        "stopReason": stop_reason,
        "timestamp": _epoch_ms(ts),
    }
    resp_id = row.get("upstream_response_id")
    if isinstance(resp_id, str) and resp_id.strip():
        message["responseId"] = resp_id.strip()
    elapsed_ms = row.get("elapsed_ms")
    if isinstance(elapsed_ms, (int, float)) and elapsed_ms >= 0:
        message["durationMs"] = int(elapsed_ms)
    return {
        "type": "message",
        "id": entry_id,
        "parentId": parent_id,
        "timestamp": _iso_utc(ts),
        "message": message,
    }


def _ensure_private_dir(path: Path) -> None:
    """Create directory (and any parent `.telemetry` dir) with mode 0700."""
    path.mkdir(parents=True, exist_ok=True)
    with suppress(OSError):
        os.chmod(path, 0o700)
    if path.parent.name == ".telemetry":
        with suppress(OSError):
            os.chmod(path.parent, 0o700)


def _open_private_fd(path: Path, flags: int) -> int:
    """Open/create a file with mode 0600 and enforce 0600 permissions."""
    fd = os.open(path, flags, 0o600)
    with suppress(OSError):
        os.fchmod(fd, 0o600)
    return fd


@contextmanager
def _advisory_lock(lock_path: Path, *, nonblocking: bool = False):
    _ensure_private_dir(lock_path.parent)
    fd = _open_private_fd(lock_path, os.O_CREAT | os.O_RDWR)
    fh = os.fdopen(fd, "a+", encoding="utf-8")
    acquired = False
    try:
        lock_flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0)
        try:
            fcntl.flock(fh.fileno(), lock_flags)
            acquired = True
        except BlockingIOError:
            acquired = False
        yield acquired
    finally:
        if acquired:
            with suppress(OSError):
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()


def _parse_message_id(raw_line: bytes) -> str | None:
    text = raw_line.decode("utf-8", errors="replace").strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    if isinstance(obj, dict) and obj.get("type") == "message":
        eid = obj.get("id")
        if isinstance(eid, str) and eid:
            return eid
    return None


def _inspect_and_repair_jsonl_tail(path: Path, *, repair: bool) -> tuple[set[str], str | None, bool]:
    """Read committed newline-terminated Pi message IDs and optionally repair an unterminated tail.

    When `repair=True` (must be called under the file lock):
    - If the file does not end with `\\n`:
      - If the trailing fragment parses as a valid JSON object, append `\\n` to commit it
        and include its message ID in the returned set.
      - Otherwise (truncated/corrupted partial JSON or bare whitespace), truncate back to
        the last `\\n` boundary so subsequent appends never glue onto corrupted bytes.
    When `repair=False` (e.g. dry-run): only newline-terminated lines count as committed.

    Returns `(ids, last_id, has_committed_content)`.
    """
    ids: set[str] = set()
    last_id: str | None = None
    if not path.is_file():
        return ids, last_id, False

    mode = "r+b" if repair else "rb"
    with path.open(mode) as fh:
        raw = fh.read()
        if not raw:
            return ids, last_id, False
        if raw.endswith(b"\n"):
            committed = raw
            tail = b""
        else:
            last_nl = raw.rfind(b"\n")
            committed = raw[: last_nl + 1] if last_nl >= 0 else b""
            tail = raw[last_nl + 1 :]

        for line in committed.splitlines():
            eid = _parse_message_id(line)
            if eid is not None:
                ids.add(eid)
                last_id = eid

        final_size = len(committed)
        if tail:
            tail_text = tail.decode("utf-8", errors="replace").strip()
            valid_tail_obj: dict[str, Any] | None = None
            if tail_text:
                with suppress(ValueError):
                    parsed = json.loads(tail_text)
                    if isinstance(parsed, dict):
                        valid_tail_obj = parsed
            if repair:
                if valid_tail_obj is not None:
                    fh.seek(0, os.SEEK_END)
                    fh.write(b"\n")
                    fh.flush()
                    final_size = len(raw) + 1
                    if valid_tail_obj.get("type") == "message":
                        eid = valid_tail_obj.get("id")
                        if isinstance(eid, str) and eid:
                            ids.add(eid)
                            last_id = eid
                else:
                    fh.seek(len(committed))
                    fh.truncate(len(committed))
                    fh.flush()
                    final_size = len(committed)
    return ids, last_id, final_size > 0


def _read_existing_ids(path: Path) -> tuple[set[str], str | None]:
    """Read committed newline-terminated Pi message entry IDs and last ID."""
    ids, last_id, _ = _inspect_and_repair_jsonl_tail(path, repair=False)
    return ids, last_id


class PiTelemetryExporter:
    """Thread-safe, non-blocking, fail-open live dual-writer for Host ModelRelay -> Pi JSONL."""

    def __init__(
        self,
        run_id: str,
        *,
        run_dir: Path | str | None = None,
        export_dir: Path | str | None = None,
    ) -> None:
        self.run_id = safe_run_id(run_id)
        self.run_dir = str(run_dir) if run_dir is not None else None
        resolved_dir = Path(export_dir) if export_dir is not None else default_telemetry_dir()
        self.export_dir: Path | None = resolved_dir
        self.session_path: Path | None = (
            resolved_dir / f"{self.run_id}.jsonl" if resolved_dir is not None else None
        )
        self._lock_path: Path | None = (
            resolved_dir / ".locks" / f"{self.run_id}.lock" if resolved_dir is not None else None
        )
        self._thread_lock = Lock()
        self._seen_ids: set[str] = set()
        self._last_id: str | None = None
        self._last_stat: tuple[int, int] | None = None
        self._initialized = False

    def _current_stat(self) -> tuple[int, int] | None:
        if self.session_path is None:
            return None
        try:
            st = self.session_path.stat()
            return (st.st_size, st.st_mtime_ns)
        except OSError:
            return None

    def _refresh_from_disk_if_needed(self) -> bool:
        """Reload seen_ids/last_id (and repair clipped tail) if uninitialized or changed externally.

        Returns True if the session file currently has committed content.
        """
        if self.session_path is None:
            return False
        cur_stat = self._current_stat()
        if not self._initialized or cur_stat != self._last_stat:
            if cur_stat is None:
                self._seen_ids = set()
                self._last_id = None
                self._last_stat = None
                self._initialized = True
                return False
            self._seen_ids, self._last_id, has_content = _inspect_and_repair_jsonl_tail(
                self.session_path, repair=True
            )
            self._last_stat = self._current_stat()
            self._initialized = True
            return has_content
        return cur_stat is not None and cur_stat[0] > 0

    def record(self, row: dict[str, Any]) -> bool:
        """Append one ModelRelay row as a Pi JSONL message (non-blocking & fail-open: never raises)."""
        if self.export_dir is None or self.session_path is None or self._lock_path is None:
            return False
        # Fast pre-check before touching filesystem/locks for non-exportable rows
        if relay_row_to_pi_record(self.run_id, row) is None:
            return False
        try:
            with self._thread_lock:
                _ensure_private_dir(self.export_dir)
                with _advisory_lock(self._lock_path, nonblocking=True) as acquired:
                    if not acquired:
                        # Contended with background sync timer: skip immediately so relay never stalls;
                        # the 2-minute sync or next write reconciles cleanly.
                        return False
                    has_content = self._refresh_from_disk_if_needed()
                    candidate = relay_row_to_pi_record(self.run_id, row, parent_id=self._last_id)
                    if candidate is None:
                        return False
                    entry_id = candidate["id"]
                    if entry_id in self._seen_ids:
                        return False
                    lines: list[str] = []
                    if not has_content:
                        header = build_session_header(
                            self.run_id,
                            run_dir=self.run_dir,
                            timestamp=row.get("request_started_at") or row.get("timestamp"),
                        )
                        lines.append(json.dumps(header, ensure_ascii=False, separators=(",", ":")) + "\n")
                    lines.append(json.dumps(candidate, ensure_ascii=False, separators=(",", ":")) + "\n")
                    fd = _open_private_fd(self.session_path, os.O_CREAT | os.O_WRONLY | os.O_APPEND)
                    with os.fdopen(fd, "a", encoding="utf-8") as fh:
                        fh.writelines(lines)
                        fh.flush()
                    self._seen_ids.add(entry_id)
                    self._last_id = entry_id
                    self._last_stat = self._current_stat()
                    return True
        except Exception:
            return False


def sync_relay_rows_to_pi_session(
    run_id: str,
    rows: Iterable[dict[str, Any]],
    *,
    run_dir: Path | str | None = None,
    export_dir: Path | str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Idempotently sync relay rows into `<export_dir>/<safe_run_id>.jsonl`.

    - Never duplicates existing entry IDs (safe alongside live ModelRelay dual-write).
    - Leaves unchanged files untouched (preserves mtime for downstream watchers).
    - Repairs clipped/unterminated tails under lock before appending.
    - Enforces 0700 directory and 0600 file permissions.
    """
    rid = safe_run_id(run_id)
    resolved_dir = Path(export_dir) if export_dir is not None else default_telemetry_dir()
    if resolved_dir is None:
        return {"run_id": rid, "skipped": True, "reason": "export_dir_disabled", "written": 0}
    target = resolved_dir / f"{rid}.jsonl"
    lock_path = resolved_dir / ".locks" / f"{rid}.lock"

    # Build deduplicated ordered list of Pi records from all supplied rows
    dedup_records: list[dict[str, Any]] = []
    batch_ids: set[str] = set()
    first_ts: Any = None
    for row in rows:
        rec = relay_row_to_pi_record(rid, row)
        if rec is None:
            continue
        eid = rec["id"]
        if eid in batch_ids:
            continue
        batch_ids.add(eid)
        if first_ts is None:
            first_ts = row.get("request_started_at") or row.get("timestamp")
        dedup_records.append(rec)

    if not dedup_records:
        return {
            "run_id": rid,
            "target": str(target),
            "existing": 0,
            "written": 0,
            "total_records": 0,
            "action": "skip_empty",
        }

    if dry_run:
        existing_ids, _ = _read_existing_ids(target)
        missing = [r for r in dedup_records if r["id"] not in existing_ids]
        return {
            "run_id": rid,
            "target": str(target),
            "existing": len(existing_ids),
            "written": len(missing),
            "total_records": len(existing_ids) + len(missing),
            "action": "would_create" if not target.is_file() else ("would_append" if missing else "unchanged"),
        }

    _ensure_private_dir(resolved_dir)
    with _advisory_lock(lock_path, nonblocking=False):
        existing_ids, last_id, has_content = (
            _inspect_and_repair_jsonl_tail(target, repair=True)
            if target.is_file()
            else (set(), None, False)
        )
        missing = [r for r in dedup_records if r["id"] not in existing_ids]
        if not missing:
            if has_content:
                with suppress(OSError):
                    if (target.stat().st_mode & 0o777) != 0o600:
                        os.chmod(target, 0o600)
            return {
                "run_id": rid,
                "target": str(target),
                "existing": len(existing_ids),
                "written": 0,
                "total_records": len(existing_ids),
                "action": "unchanged",
            }
        # Chain parentId cleanly
        prev = last_id
        serialized_missing: list[str] = []
        for rec in missing:
            rec_copy = dict(rec)
            rec_copy["parentId"] = prev
            prev = rec_copy["id"]
            serialized_missing.append(json.dumps(rec_copy, ensure_ascii=False, separators=(",", ":")) + "\n")

        if not has_content:
            header = build_session_header(rid, run_dir=run_dir, timestamp=first_ts)
            tmp_path = resolved_dir / f".{rid}.{os.getpid()}.tmp"
            try:
                fd = _open_private_fd(tmp_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(header, ensure_ascii=False, separators=(",", ":")) + "\n")
                    fh.writelines(serialized_missing)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_path, target)
                with suppress(OSError):
                    os.chmod(target, 0o600)
            finally:
                with suppress(OSError):
                    if tmp_path.exists():
                        tmp_path.unlink()
            action = "created"
        else:
            fd = _open_private_fd(target, os.O_CREAT | os.O_WRONLY | os.O_APPEND)
            with os.fdopen(fd, "a", encoding="utf-8") as fh:
                fh.writelines(serialized_missing)
                fh.flush()
            action = "appended"

        return {
            "run_id": rid,
            "target": str(target),
            "existing": len(existing_ids),
            "written": len(missing),
            "total_records": len(existing_ids) + len(missing),
            "action": action,
        }


def iter_relay_jsonl_rows(paths: Iterable[Path]) -> list[dict[str, Any]]:
    """Read all valid JSON dict rows from one or more relay JSONL files."""
    rows: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            continue
        with suppress(OSError):
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for raw in fh:
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        obj = json.loads(raw)
                    except ValueError:
                        continue
                    if isinstance(obj, dict):
                        rows.append(obj)
    return rows
