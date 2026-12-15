"""Live human-readable progress stream and status snapshots for Gen 2 Docker boxes."""

from __future__ import annotations

from collections import deque
from contextlib import suppress
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
import time

from ._host import identifier, read_object, redact_text

from .board_adapter import classify_lifecycle
from .boundary import STATE, atomic_line

SECRET_RE = re.compile(
    r"(?i)(sk-[A-Za-z0-9_-]{12,}|Bearer\s+[A-Za-z0-9._~+/-]{10,}|"
    r"(?:api[_-]?key|token|secret|password|authorization)\s*[:=]\s*['\"]?[^\s'\",;]{6,})"
)


def sanitize_line(text: str, *, max_len: int = 200) -> str:
    cleaned = redact_text(str(text or ""), max_len=max_len * 2)
    cleaned = SECRET_RE.sub("[REDACTED]", cleaned)
    cleaned = " ".join(cleaned.replace("\r", " ").replace("\n", " ").split())
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    return cleaned


def _utc_stamp(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _fmt_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    hours, rem = divmod(sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    return f"{minutes}m{secs:02d}s"


def _notes_summary(work_dir: Path) -> dict:
    notes = work_dir / "NOTES.md"
    if not notes.is_file() or notes.is_symlink():
        return {"exists": False, "lines": 0, "bytes": 0, "latest_heading": None}
    try:
        raw = notes.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {"exists": False, "lines": 0, "bytes": 0, "latest_heading": None}
    lines = raw.splitlines()
    heading = None
    for line in reversed(lines):
        stripped = line.strip()
        if stripped.startswith("#"):
            heading = sanitize_line(stripped.lstrip("#").strip(), max_len=80)
            break
    return {"exists": True, "lines": len(lines), "bytes": len(raw.encode("utf-8")), "latest_heading": heading}


def _summarize_tool_args(name: str, args) -> str:
    if not isinstance(args, dict):
        return sanitize_line(str(args or ""), max_len=140)
    if name == "bash":
        cmd = args.get("command") or args.get("cmd") or ""
        return sanitize_line(cmd, max_len=140)
    if name in ("edit", "write", "read"):
        path = args.get("path") or args.get("file_path") or ""
        return sanitize_line(path, max_len=140)
    if name in ("grep", "find", "ls"):
        target = args.get("pattern") or args.get("path") or ""
        return sanitize_line(target, max_len=120)
    compact = ", ".join(f"{k}={args[k]}" for k in list(args)[:3])
    return sanitize_line(compact, max_len=140)


def _summarize_tool_result(event: dict) -> str:
    is_error = bool(event.get("isError"))
    result = event.get("result")
    text = ""
    exit_code = None
    if isinstance(result, dict):
        details = result.get("details") if isinstance(result.get("details"), dict) else {}
        if "exitCode" in details:
            exit_code = details["exitCode"]
        elif "exit_code" in result:
            exit_code = result["exit_code"]
        content = result.get("content")
        if isinstance(content, list):
            parts = [item.get("text", "") for item in content if isinstance(item, dict) and item.get("type") == "text"]
            text = "\n".join(parts)
        elif isinstance(content, str):
            text = content
        elif "text" in result:
            text = str(result["text"])
    elif isinstance(result, str):
        text = result
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    tail = sanitize_line(lines[-1] if lines else "", max_len=110)
    status = "ERR" if is_error else "ok"
    if exit_code is not None:
        status += f"(exit={exit_code})"
    return f"{status} | {tail}" if tail else status


def is_clean_greenfield_seed(t0: dict) -> bool:
    anchor = t0.get("evaluation_anchor") or {}
    return (
        t0.get("is_clean_greenfield_seed") is True
        or t0.get("artifact_role") == "clean_greenfield_seed"
        or anchor.get("work_startpoint_isolated") is True
    )


def delivery_with_platform_result(delivery, platform_result):
    verified = bool((platform_result or {}).get("public_lb_verified"))
    if isinstance(delivery, dict) and (verified or "platform_verified" in delivery):
        return {**delivery, "platform_verified": verified}
    return delivery


def delivery_passed(delivery) -> bool:
    if not delivery:
        return False
    if isinstance(delivery, dict):
        if delivery.get("failure_reason"):
            return False
        if "probe_ok" in delivery or "delivery_probe_ok" in delivery or "official_5fold_delivery" in delivery:
            if delivery.get("probe_ok") is False or delivery.get("delivery_probe_ok") is False:
                return False
            if delivery.get("queue_prefix_invariant") is False:
                return False
            return bool(delivery.get("probe_ok") is True or delivery.get("delivery_probe_ok") is True)
        if delivery.get("delivery_ready") is False:
            return False
        return True
    return True


def _delivery_label(row: dict) -> str:
    delivery = row.get("delivery")
    if not delivery:
        return "NONE"
    if isinstance(delivery, dict):
        is_probe = (
            "probe_ok" in delivery
            or "delivery_probe_ok" in delivery
            or "official_5fold_delivery" in delivery
        )
        if is_probe:
            return "probe=OK" if delivery_passed(delivery) else "probe=FAIL"
        return "PASS" if delivery_passed(delivery) else "FAIL"
    return "PASS"


_SLICE_SUMMARY_METRIC_ORDER = (
    "score", "primary", "metric", "balanced_accuracy", "f1", "macro_f1",
    "accuracy", "auc", "roc_auc", "mrr", "pq", "rmse", "mae", "logloss", "log_loss",
)


def _pick_slice_metric_value(entry: dict) -> float | None:
    if not isinstance(entry, dict):
        return None
    for key in _SLICE_SUMMARY_METRIC_ORDER:
        val = entry.get(key)
        if type(val) in (int, float) and math.isfinite(val):
            return float(val)
    for key in sorted(entry):
        if key in ("n", "count"):
            continue
        val = entry.get(key)
        if type(val) in (int, float) and math.isfinite(val):
            return float(val)
    return None


def _format_slice_summary(telem: dict) -> str:
    slices = telem.get("error_slices")
    if not isinstance(slices, dict):
        return ""
    parts = []
    by_group = slices.get("by_group")
    if isinstance(by_group, dict) and by_group:
        group_bits = []
        for k in sorted(by_group):
            val = _pick_slice_metric_value(by_group[k])
            if val is not None:
                group_bits.append(f"{k}={val:.4f}")
        if group_bits:
            parts.append(",".join(group_bits))
    worst = slices.get("worst_slices")
    if isinstance(worst, list) and worst and isinstance(worst[0], dict):
        w = worst[0]
        label = w.get("slice") or w.get("name") or w.get("group") or w.get("bucket") or w.get("split") or "slice"
        group = w.get("group") if label != w.get("group") else None
        s_val = _pick_slice_metric_value(w)
        if s_val is not None:
            parts.append(f"worst={label}/{group}:{s_val:.4f}" if group else f"worst={label}:{s_val:.4f}")
    return f" slices({'; '.join(parts)})" if parts else ""


class ProgressTracker:
    """Incrementally parses Pi JSON events + Host telemetry into LIVE_PROGRESS.log and LIVE_STATUS.json."""

    def __init__(
        self,
        run_dir: Path,
        private_dir: Path,
        *,
        started_at: float | None = None,
        direction: int = 1,
        summary_interval_sec: float = 60.0,
    ):
        self.run_dir = Path(run_dir)
        self.private_dir = Path(private_dir)
        self.log_path = self.run_dir / "LIVE_PROGRESS.log"
        self.status_path = self.run_dir / "LIVE_STATUS.json"
        self.pi_log = self.private_dir / "pi.log"
        self.started_at = time.time() if started_at is None else float(started_at)
        self.direction = 1 if direction >= 0 else -1
        self.summary_interval_sec = float(summary_interval_sec)
        self._pi_offset = 0
        self._last_phase: str | None = None
        self._seen_evals: dict[str, str] = {}
        self._best_score: float | None = None
        self._best_deliverable = False
        self._last_summary_at = 0.0
        self._tool_calls = 0
        self._last_tool: str | None = None
        self._recent: deque[str] = deque(maxlen=25)

    def _emit(self, lines: list[str], tag: str, message: str, ts: float | None = None) -> None:
        entry = f"[{_utc_stamp(ts)}] [{tag}] {sanitize_line(message, max_len=280)}"
        lines.append(entry)
        self._recent.append(entry)

    def _read_new_pi_events(self) -> list[dict]:
        if not self.pi_log.is_file():
            return []
        try:
            size = self.pi_log.stat().st_size
            if size < self._pi_offset:
                self._pi_offset = 0
            if size == self._pi_offset:
                return []
            with self.pi_log.open("rb") as stream:
                stream.seek(self._pi_offset)
                chunk = stream.read()
        except OSError:
            return []
        if not chunk:
            return []
        last_nl = chunk.rfind(b"\n")
        if last_nl < 0:
            return []
        self._pi_offset += last_nl + 1
        events = []
        for raw in chunk[: last_nl + 1].splitlines():
            raw = raw.strip()
            if not raw or not raw.startswith(b"{"):
                continue
            try:
                obj = json.loads(raw)
            except (ValueError, RecursionError):
                continue
            if isinstance(obj, dict):
                events.append(obj)
        return events

    def poll(
        self,
        host_status: dict,
        *,
        eval_rows: list[dict] | tuple[dict, ...] = (),
        gpu_stats: dict | None = None,
        force_summary: bool = False,
        now: float | None = None,
    ) -> list[str]:
        now = time.time() if now is None else float(now)
        new_lines: list[str] = []
        key_event = False

        # 1. Phase transitions
        phase = str(host_status.get("phase") or "unknown")
        if phase != self._last_phase:
            prev = self._last_phase or "init"
            self._emit(new_lines, "PHASE", f"{prev} -> {phase}", now)
            self._last_phase = phase
            key_event = True

        # 2. Incremental Pi JSON events
        for event in self._read_new_pi_events():
            kind = event.get("type")
            if kind == "tool_execution_start":
                tool = str(event.get("toolName") or "tool")
                summary = _summarize_tool_args(tool, event.get("args"))
                self._tool_calls += 1
                self._last_tool = f"{tool}: {summary}" if summary else tool
                self._emit(new_lines, "TOOL", self._last_tool, now)
            elif kind == "tool_execution_end":
                tool = str(event.get("toolName") or "tool")
                result_summary = _summarize_tool_result(event)
                self._emit(new_lines, "RESULT", f"{tool} -> {result_summary}", now)
            elif kind == "message_end":
                msg = event.get("message")
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    stop = msg.get("stopReason")
                    content = msg.get("content")
                    text_parts = []
                    if isinstance(content, list):
                        text_parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
                    elif isinstance(content, str):
                        text_parts = [content]
                    excerpt = sanitize_line(" ".join(text_parts), max_len=160)
                    if stop in {"error", "aborted"}:
                        err = sanitize_line(msg.get("errorMessage") or excerpt or stop, max_len=160)
                        self._emit(new_lines, "AGENT_ERR", f"stop={stop} {err}", now)
                        key_event = True
                    elif stop in {"stop", "end_turn"} and excerpt:
                        self._emit(new_lines, "AGENT", excerpt, now)

        # 3. Completed evaluations
        for row in sorted(eval_rows, key=lambda r: r.get("finished_at") or r.get("queued_at") or 0):
            cid = str(row.get("id") or "")
            state = str(row.get("state") or "")
            if not cid or state not in {"scored", "error", "timeout", "cancelled"}:
                continue
            if self._seen_evals.get(cid) == state:
                continue
            self._seen_evals[cid] = state
            key_event = True
            score = row.get("dev_score")
            delivery = _delivery_label(row)
            deliv_field = delivery if "=" in delivery else f"delivery={delivery}"
            deliv_obj = row.get("delivery") if isinstance(row.get("delivery"), dict) else {}
            fail_reason = deliv_obj.get("failure_reason")
            reason_suffix = f" reason={sanitize_line(str(fail_reason), max_len=100)}" if fail_reason else ""
            telem = row.get("telemetry") if isinstance(row.get("telemetry"), dict) else {}
            wall_sec = telem.get("eval_wall_sec")
            wall_suffix = f" wall={float(wall_sec):.1f}s" if isinstance(wall_sec, (int, float)) else ""
            slice_suffix = _format_slice_summary(telem)
            if type(score) in (int, float) and math.isfinite(score):
                if state == "scored":
                    is_deliverable = delivery_passed(row.get("delivery"))
                    if self._best_score is None:
                        delta_str = "baseline"
                        self._best_score = float(score)
                        self._best_deliverable = is_deliverable
                    elif self._best_deliverable and not is_deliverable:
                        raw_delta = float(score) - self._best_score
                        delta_str = f"{raw_delta:+.6g}"
                    elif not self._best_deliverable and is_deliverable:
                        raw_delta = float(score) - self._best_score
                        self._best_score = float(score)
                        self._best_deliverable = True
                        delta_str = f"{raw_delta:+.6g} (NEW BEST)"
                    else:
                        raw_delta = float(score) - self._best_score
                        improved = (self.direction * float(score)) > (self.direction * self._best_score)
                        delta_str = f"{raw_delta:+.6g}" + (" (NEW BEST)" if improved else "")
                        if improved:
                            self._best_score = float(score)
                    msg = f"{cid[:14]} state={state} dev={score:.6g} delta={delta_str} {deliv_field}{wall_suffix}{slice_suffix}{reason_suffix}"
                else:
                    err = row.get("error") or state
                    msg = f"{cid[:14]} state={state} dev={score:.6g} {deliv_field}{wall_suffix} err={err}{reason_suffix}"
            else:
                err = row.get("error") or state
                msg = f"{cid[:14]} state={state} {deliv_field}{wall_suffix} err={err}{reason_suffix}"
            self._emit(new_lines, "EVAL", msg, now)

        # 4. Periodic or key-event summary line
        notes = _notes_summary(self.run_dir / "work")
        elapsed = max(0.0, now - self.started_at)
        remaining = host_status.get("remaining_sec")
        if remaining is None and host_status.get("research_end"):
            remaining = max(0, round(float(host_status["research_end"]) - now))
        budget = host_status.get("budget") or {}
        spent = float(budget.get("spent") or 0.0)
        reserved = float(budget.get("reserved") or 0.0)
        gpu_part = "cpu"
        if gpu_stats:
            used_mib = gpu_stats.get("used_mib")
            total_mib = gpu_stats.get("total_mib")
            util = gpu_stats.get("util_pct")
            idx = gpu_stats.get("gpu_index")
            prefix = f"gpu{idx}" if idx is not None else "gpu"
            if used_mib is not None and total_mib:
                gpu_part = f"{prefix} {used_mib}/{total_mib}MiB"
                if util is not None:
                    gpu_part += f" {util}%"
            elif util is not None:
                gpu_part = f"{prefix} util={util}%"
        elif host_status.get("gpu_lease"):
            lease = host_status["gpu_lease"]
            gpu_part = f"gpu{lease.get('gpu_index', '?')}"

        if force_summary or key_event or (now - self._last_summary_at >= self.summary_interval_sec):
            self._last_summary_at = now
            ev_q = host_status.get("eval_queue") or {}
            notes_str = f"{notes['lines']}L" + (f" ({notes['latest_heading']})" if notes["latest_heading"] else "")
            self._emit(
                new_lines,
                "SUMMARY",
                f"elapsed={_fmt_duration(elapsed)} rem={_fmt_duration(remaining or 0)} phase={phase} "
                f"evals={ev_q.get('scored', 0)}ok/{ev_q.get('running', 0)}run "
                f"cost=${spent:.4f}(res=${reserved:.4f}) {gpu_part} notes={notes_str}",
                now,
            )

        if new_lines:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as stream:
                stream.write("\n".join(new_lines) + "\n")
                stream.flush()

        raw_box_stopped = host_status.get("box_stopped")
        box_stopped = raw_box_stopped if isinstance(raw_box_stopped, bool) else None
        gpu_lease = host_status.get("gpu_lease")
        lc = classify_lifecycle(
            phase,
            last_error=host_status.get("last_error"),
            box_stopped=box_stopped,
            gpu_lease=gpu_lease,
        )
        lifecycle_state = host_status.get("lifecycle_state") or lc["lifecycle_state"]
        effective_status = host_status.get("effective_status") or lc["effective_status"]
        holds_gpu_lease = (
            host_status["holds_gpu_lease"]
            if isinstance(host_status.get("holds_gpu_lease"), bool)
            else lc["holds_gpu_lease"]
        )
        status_doc = {
            "schema": "gen2-live-status-v1",
            "run_id": host_status.get("run_id") or self.run_dir.name,
            "run_dir": str(self.run_dir),
            "phase": phase,
            "lifecycle_state": lifecycle_state,
            "effective_status": effective_status,
            "box_stopped": box_stopped,
            "holds_gpu_lease": holds_gpu_lease,
            "gpu_lease": gpu_lease,
            "container_id": host_status.get("container_id"),
            "updated_at": round(now, 3),
            "elapsed_sec": round(elapsed, 1),
            "remaining_sec": remaining,
            "eval_intake_open": host_status.get("eval_intake_open"),
            "eval_intake_closes_at": host_status.get("eval_intake_closes_at"),
            "eval_intake_closes_in_sec": host_status.get("eval_intake_closes_in_sec"),
            "tool_calls": self._tool_calls,
            "last_tool": self._last_tool,
            "eval_queue": host_status["eval_queue"] if isinstance(host_status.get("eval_queue"), dict) else {},
            "dev_champion": host_status.get("dev_champion"),
            "public_lb_verified": host_status.get("public_lb_verified"),
            "budget": budget or None,
            "cost_summary": host_status.get("cost_summary"),
            "gpu": gpu_stats or gpu_lease,
            "notes": notes,
            "unread_notes_count": host_status.get("unread_notes_count", 0),
            "submit_circuit_breaker": host_status.get("submit_circuit_breaker"),
            "tool_errors": host_status["tool_errors"] if isinstance(host_status.get("tool_errors"), dict) else {},
            "final_selection_status": host_status.get("final_selection_status", "not_applicable"),
            "competition_deadline_utc": host_status.get("competition_deadline_utc"),
            "host_snapshot": host_status.get("host_snapshot"),
            "last_error": host_status.get("last_error"),
            "diagnostics": host_status.get("diagnostics") or [],
            "recent_events": list(self._recent)[-10:],
        }
        with suppress(OSError):
            atomic_line(self.status_path, status_doc)
        return new_lines


def resolve_run_dir(target: str | Path, *, state_root: Path = STATE) -> Path:
    candidate = Path(target)
    if candidate.is_dir():
        return candidate.resolve()
    private = Path(state_root) / identifier(str(target))
    run_json = private / "RUN.json"
    if run_json.is_file():
        state = read_object(run_json, "thin run state")
        run_path = Path(state["run_path"])
        if run_path.is_dir():
            return run_path
    raise ValueError(f"run directory or run_id not found: {target}")


def list_runs(*, state_root: Path = STATE) -> list[dict]:
    root = Path(state_root)
    if not root.is_dir():
        return []
    rows = []
    for run_json in root.glob("*/RUN.json"):
        try:
            state = read_object(run_json, "thin run state")
        except (OSError, ValueError):
            continue
        run_path = Path(state.get("run_path") or "")
        board = {}
        for candidate in (run_path / "LIVE_STATUS.json", run_path / "BOARD_SUMMARY.json", run_json.parent / "BOARD_SUMMARY.json"):
            if candidate.is_file():
                try:
                    board = read_object(candidate, "status")
                    break
                except (OSError, ValueError):
                    pass
        budget = board.get("budget") or {}
        rows.append({
            "run_id": state.get("run_id") or run_json.parent.name,
            "host": state.get("host"),
            "phase": board.get("phase") or state.get("phase"),
            "run_path": str(run_path),
            "remaining_sec": board.get("remaining_sec"),
            "dev_champion": board.get("dev_champion"),
            "spent_usd": budget.get("spent"),
            "trajectory_ready": (run_path / "trajectory/TRAJECTORY.md").is_file(),
            "updated_at": board.get("updated_at") or board.get("heartbeat") or run_json.stat().st_mtime,
        })
    rows.sort(key=lambda r: float(r.get("updated_at") or 0), reverse=True)
    return rows


def watch_run(
    target: str | Path,
    *,
    state_root: Path = STATE,
    follow: bool = True,
    tail: int = 40,
    poll_sec: float = 1.0,
    max_seconds: float | None = None,
    stream=None,
) -> dict:
    out = sys.stdout if stream is None else stream
    run_dir = resolve_run_dir(target, state_root=state_root)
    log_path = run_dir / "LIVE_PROGRESS.log"
    status_path = run_dir / "LIVE_STATUS.json"
    board_path = run_dir / "BOARD_SUMMARY.json"

    def read_status():
        for path in (status_path, board_path):
            if path.is_file():
                try:
                    return read_object(path, "live status")
                except (OSError, ValueError):
                    pass
        return {}

    status = read_status()
    phase = status.get("phase", "unknown")
    champ = status.get("dev_champion") or {}
    budget = status.get("budget") or {}
    out.write(
        f"=== Gen2 Watch: {run_dir.name} ({run_dir}) ===\n"
        f"phase={phase} | remaining={status.get('remaining_sec', '?')}s | "
        f"spent=${float(budget.get('spent') or 0):.4f} | "
        f"champion={champ.get('id', '-')[:14] if champ else '-'} ({champ.get('dev_score', '-')})\n"
    )
    offset = 0
    if log_path.is_file():
        raw = log_path.read_text(encoding="utf-8", errors="replace")
        lines = raw.splitlines()
        for line in lines[-tail:]:
            out.write(line + "\n")
        offset = len(raw.encode("utf-8"))
    else:
        out.write("(waiting for LIVE_PROGRESS.log...)\n")
    out.flush()

    started = time.monotonic()
    while follow and phase not in {"sealed", "fault"}:
        if max_seconds is not None and (time.monotonic() - started) >= max_seconds:
            break
        if log_path.is_file():
            try:
                size = log_path.stat().st_size
                if size > offset:
                    with log_path.open("rb") as fh:
                        fh.seek(offset)
                        chunk = fh.read()
                    offset += len(chunk)
                    out.write(chunk.decode("utf-8", errors="replace"))
                    out.flush()
            except OSError:
                pass
        status = read_status()
        phase = status.get("phase", phase)
        if phase in {"sealed", "fault"}:
            out.write(f"=== Run reached terminal phase: {phase} ===\n")
            out.flush()
            break
        try:
            time.sleep(poll_sec)
        except KeyboardInterrupt:
            break
    return {"run_dir": str(run_dir), "phase": phase, "status": status}
