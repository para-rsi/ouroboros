"""Research-only Host RPC & HTTP control endpoints. Worker-side callers receive no scoring or platform authority."""

from collections import Counter
from contextlib import suppress
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
from socketserver import StreamRequestHandler, ThreadingUnixStreamServer
from threading import Lock
import time
import urllib.parse
from uuid import uuid4

from ._errors import SearchTransportError, SubmitCircuitBreakerError, is_search_transport_error
from ._host import identifier, mask_sensitive_paths, read_object, redact_text, write_object

from .board import publish_board
from .assets import ASSET_REQUEST_SECONDS, AssetDeferred
from .board_adapter import classify_lifecycle, evaluate_final_selection_status
from .boundary import notes_health
from .batch_llm import BatchLLMError
from .deep_research import DeepResearchError, DeepResearchManager, DisabledDRAdapter
from .eval_queue import parse_public_delivery_diagnostic, sanitize_public_telemetry
from .gpu_runner import GpuJobRunner
from .inbox import InboxStore, append_note
from .progress import delivery_passed, delivery_with_platform_result, sanitize_line

EARLY_FINISH_MODES = ("allow", "deny")
PLATFORM_TERMINAL_PHASES = frozenset({"scored", "failed", "stalled_timeout", "confirmed_final"})
DEFAULT_MAX_PLATFORM_WAITS = 1
DEFAULT_PLATFORM_WAIT_MIN_REMAINING_SEC = 600.0


def is_platform_job_terminal(job: dict) -> bool:
    """Return True iff a registered submission job has reached a platform terminal state."""
    if not isinstance(job, dict):
        return True
    stage = str(job.get("stage") or "").strip().lower()
    phase = str(job.get("phase") or "").strip().lower()
    if stage in PLATFORM_TERMINAL_PHASES or phase in PLATFORM_TERMINAL_PHASES:
        return True
    if job.get("source") == "local_fixture" and phase == "accepted":
        return True
    return False


def is_platform_job_active(job: dict) -> bool:
    """Return True iff a registered submission job is real, reconcilable, and still non-terminal."""
    if not isinstance(job, dict):
        return False
    has_identity = bool(job.get("id") or job.get("platform_job_id") or job.get("ref"))
    if not has_identity:
        return False
    if is_platform_job_terminal(job):
        return False
    action = str(job.get("action") or "").strip().lower()
    phase = str(job.get("phase") or "").strip().lower()
    stage = str(job.get("stage") or "").strip().lower()
    has_platform_binding = bool(job.get("platform_job_id") or job.get("ref"))
    # Pre-seal local `final` intents are never forwarded until FINAL_SELECTION_RECEIPT.json exists.
    if action == "final" and not has_platform_binding and (phase == "queued" or (not phase and not stage)):
        return False
    return True


def _utc_log_stamp(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _utc_iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _row_artifact_sha(row: dict, *, task_type: str | None = None) -> str | None:
    pred_sha = row.get("prediction_sha")
    if isinstance(pred_sha, dict) and pred_sha.get("test_pred"):
        return str(pred_sha["test_pred"])
    ident = row.get("identity")
    if isinstance(ident, dict):
        entry_sha = ident.get("entry_sha256")
        entry_name = str(ident.get("entry") or "").lower()
        if entry_sha and (task_type in ("direct_zip", "csv") or entry_name.endswith((".zip", ".csv"))):
            return str(entry_sha)
        if ident.get("sha256"):
            return str(ident["sha256"])
        if entry_sha:
            return str(entry_sha)
    return None


def _select_dev_champion(rows, direction: int):
    scored = [
        row for row in rows
        if row.get("state") == "scored"
        and type(row.get("dev_score")) in (int, float)
        and isfinite(row["dev_score"])
    ]
    if not scored:
        return None
    deliverable = [row for row in scored if delivery_passed(row.get("delivery"))]
    pool = deliverable if deliverable else scored
    return max(pool, key=lambda row: direction * row["dev_score"])


def _structured_error(error_code: str, message: str, *, http_status: int = 400, retryable: bool | None = None) -> dict:
    clean = sanitize_line(str(message or error_code), max_len=300)
    doc = {
        "ok": False,
        "error": clean,
        "error_code": str(error_code),
        "http_status": int(http_status),
        "message": clean,
    }
    if retryable is not None:
        doc["retryable"] = bool(retryable)
    return doc


def _has_authorized_final_account(
    account_order,
    policy_accounts,
    *,
    selected_account: str | None = None,
    allow_test_account_final: bool = False,
    allow_main_account_explicit_ack: bool = False,
    locked_main_account: str = "zhitaoz",
) -> bool:
    """Return True iff at least one effective account in account_order is authorized for FINAL."""
    ordered = [str(a).strip().lower() for a in (account_order or ()) if str(a).strip()]
    if not ordered and selected_account:
        sel = str(selected_account).strip().lower()
        if sel:
            ordered = [sel]
    if not ordered:
        return False
    locked_main = str(locked_main_account or "zhitaoz").strip().lower()
    roles = {
        str(k).strip().lower(): str(v).strip().lower()
        for k, v in (policy_accounts or {}).items()
        if str(k).strip()
    }
    for acct in ordered:
        raw_role = roles.get(acct) if roles else ("main" if acct == locked_main else "test")
        if raw_role is None:
            continue
        role = "main" if acct == locked_main else raw_role
        if (role == "test" and allow_test_account_final) or (role == "main" and allow_main_account_explicit_ack):
            return True
    return False


class Host:
    def __init__(self, run, private, evals, submit, assets, deadline, direction, *, live=False,
                 search=None, fetch=None, paper=None, budget=None, submission_end=None, clock=time.time,
                 dr=None, competition_deadline_utc=None, host_snapshot=None,
                 early_finish="allow", started_at=None, gpu_runner=None,
                 gpu_borrow_mode="dedicated", gpu_borrow_allow_idle_serving=False,
                 gpu_borrow_max_concurrent_jobs=1,
                 platform_policy=None, max_platform_waits=DEFAULT_MAX_PLATFORM_WAITS,
                 platform_wait_min_remaining_sec=DEFAULT_PLATFORM_WAIT_MIN_REMAINING_SEC,
                 platform_wait_max_timeout_sec=None, is_research_line=False, batch_llm=None):
        if early_finish not in EARLY_FINISH_MODES:
            raise ValueError(f"early_finish must be one of {EARLY_FINISH_MODES}, got {early_finish!r}")
        self.run, self.private, self.evals, self.submit, self.assets = run, private, evals, submit, assets
        self.deadline, self.submission_end, self.direction = deadline, submission_end, direction
        self.live, self.search, self.fetch, self.paper = live, search, fetch, paper
        self.external_tools_allowed = bool(live and not is_research_line)
        self.batch_llm = batch_llm if self.external_tools_allowed and batch_llm is not None and batch_llm.config["enabled"] else None
        self.budget, self.clock = budget, clock
        self.early_finish = early_finish
        self.gpu_borrow_mode = str(gpu_borrow_mode or "dedicated")
        self.platform_policy = dict(platform_policy) if isinstance(platform_policy, dict) else None
        self.max_platform_waits = max(0, int(max_platform_waits))
        self.platform_wait_min_remaining_sec = max(60.0, float(platform_wait_min_remaining_sec))
        self.platform_wait_max_timeout_sec = (
            float(platform_wait_max_timeout_sec) if platform_wait_max_timeout_sec is not None else None
        )
        self.started_at = float(clock()) if started_at is None else float(started_at)
        self.phase = "starting"
        self.box_stopped = True
        self.activity = self.subscription = None
        self.cost_relay = None
        self.lease = self.container = self.last_error = None
        self.actions = {}
        self.mounted_assets = set()
        self.active_workload_check = None
        self.lock = Lock()
        self.help = private / "help"
        self.help.mkdir(mode=0o700, exist_ok=True)
        self.errors = Counter()
        self.tool_errors = Counter()
        self.diagnostics = set()
        self.status_path = private / "BOARD_SUMMARY.json"
        self.inbox = InboxStore(Path(run), Path(private), clock=clock)
        if dr is None and not self.external_tools_allowed:
            dr = DisabledDRAdapter()
        self.dr = dr if dr is not None else DeepResearchManager(
            Path(run), Path(private), live=live, clock=clock,
            research_end=deadline,
            on_error=self.record_tool_error, on_log=self._append_live_log,
        )
        self.gpu_runner = gpu_runner if gpu_runner is not None else GpuJobRunner(
            Path(run), Path(private), enabled=bool(live),
            default_allow_idle_serving=bool(gpu_borrow_allow_idle_serving),
            max_concurrent_jobs=int(gpu_borrow_max_concurrent_jobs),
            assets=assets, deadline=deadline, clock=clock, on_log=self._append_live_log,
        )
        self.competition_deadline_utc = competition_deadline_utc
        self.host_snapshot = host_snapshot
        self.agent_requested_finish = None
        self.finish_anchor = None
        self.finish_denied_count = 0
        self.first_finish_denied_at = None
        self.platform_waits_used = 0
        self.active_platform_wait = None
        run_json = Path(private) / "RUN.json"
        if run_json.is_file():
            with suppress(OSError, ValueError):
                saved = read_object(run_json, "run state")
                if isinstance(saved.get("finish_anchor"), dict):
                    self.finish_anchor = saved["finish_anchor"]
                if isinstance(saved.get("finish_denied_count"), int) and saved["finish_denied_count"] > 0:
                    self.finish_denied_count = saved["finish_denied_count"]
                if saved.get("first_finish_denied_at") is not None:
                    self.first_finish_denied_at = saved["first_finish_denied_at"]
                if isinstance(saved.get("platform_waits_used"), int) and saved["platform_waits_used"] > 0:
                    self.platform_waits_used = saved["platform_waits_used"]
                if isinstance(saved.get("platform_wait"), dict):
                    self.active_platform_wait = dict(saved["platform_wait"])
                if isinstance(saved.get("box_stopped"), bool):
                    self.box_stopped = saved["box_stopped"]

    @property
    def finish_requested(self) -> bool:
        return self.agent_requested_finish is not None

    def _build_finish_anchor(self, now: float, clean_reason: str) -> dict:
        rows = []
        with suppress(OSError, ValueError, RuntimeError):
            rows = list(self.evals.rows())
        champion = _select_dev_champion(rows, self.direction)
        best_dev_candidate = None
        if champion is not None:
            best_dev_candidate = {
                "eval_id": champion.get("id"),
                "dev_score": champion.get("dev_score"),
                "artifact_sha": _row_artifact_sha(champion, task_type=getattr(self, "task_type", None)),
                "delivery_ready": bool(delivery_passed(champion.get("delivery"))),
            }
        best_lb = None
        with suppress(OSError, ValueError, RuntimeError):
            scores = self.public_scores()
            lb = [
                {"candidate_id": cid, **row["public_lb_verified"]}
                for cid, row in scores.items()
                if isinstance(row, dict) and row.get("public_lb_verified")
            ]
            best_lb = max(lb, default=None, key=lambda row: self.direction * row["score"])
        cost_snapshot = None
        with suppress(OSError, ValueError, RuntimeError):
            cost_snapshot = self._cost_summary()
        pi_log_path = Path(self.private) / "pi.log"
        pi_log_offset = 0
        with suppress(OSError):
            if pi_log_path.is_file():
                pi_log_offset = int(pi_log_path.stat().st_size)
        return {
            "requested_at": _utc_iso(now),
            "requested_at_epoch": round(now, 3),
            "reason": clean_reason,
            "elapsed_sec": round(max(0.0, now - self.started_at), 3),
            "remaining_sec": round(max(0.0, self.deadline - now), 3),
            "best_dev_candidate": best_dev_candidate,
            "public_lb_verified": best_lb,
            "eval_counts": dict(Counter(row.get("state", "unknown") for row in rows)),
            "cost_summary_snapshot": cost_snapshot,
            "pi_log_offset": pi_log_offset,
        }

    def _persist_finish_state_locked(self, *, write_anchor_file: bool = False) -> None:
        if write_anchor_file and self.finish_anchor is not None:
            with suppress(OSError):
                write_object(Path(self.run) / "FINISH_ANCHOR.json", self.finish_anchor)
        run_json = Path(self.private) / "RUN.json"
        if run_json.is_file():
            with suppress(OSError, ValueError):
                state = read_object(run_json, "run state")
                state["early_finish"] = self.early_finish
                state["finish_anchor"] = self.finish_anchor
                state["finish_denied_count"] = self.finish_denied_count
                state["first_finish_denied_at"] = self.first_finish_denied_at
                write_object(run_json, state)

    def request_finish(self, reason: str = "") -> dict:
        now = self.clock()
        clean_reason = redact_text(str(reason or "").strip(), max_len=1000) or "unspecified"
        if self.early_finish == "deny":
            with self.lock:
                first_call = self.finish_anchor is None
                if first_call:
                    self.finish_anchor = self._build_finish_anchor(now, clean_reason)
                    self.first_finish_denied_at = self.finish_anchor["requested_at"]
                self.finish_denied_count += 1
                denied_count = self.finish_denied_count
                first_denied_at = self.first_finish_denied_at
                anchor_copy = dict(self.finish_anchor) if isinstance(self.finish_anchor, dict) else None
                self._persist_finish_state_locked(write_anchor_file=first_call)
            remaining = max(0, int(round(self.deadline - now)))
            self._append_live_log(
                "FINISH_DENIED",
                f"count={denied_count} remaining={remaining}s reason={clean_reason}",
            )
            return {
                "ok": True,
                "finish_status": "ignored",
                "finish_requested": False,
                "early_finish": "deny",
                "reason": clean_reason,
                "first_denied_at": first_denied_at,
                "denied_count": denied_count,
                "anchor": anchor_copy,
            }
        record = {
            "ts_utc": _utc_log_stamp(now),
            "ts": round(now, 3),
            "reason": clean_reason,
        }
        with self.lock:
            self.agent_requested_finish = record
        self._append_live_log("FINISH_REQUESTED", f"reason={clean_reason}")
        return {"ok": True, "finish_requested": True, **record}

    def _append_live_log(self, tag: str, message: str) -> None:
        masked = mask_sensitive_paths(message, private_roots=(self.private,))
        line = f"[{_utc_log_stamp(self.clock())}] [{tag}] {sanitize_line(masked, max_len=280)}\n"
        with suppress(OSError):
            log_path = Path(self.run) / "LIVE_PROGRESS.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()

    def record_tool_error(self, tool: str, error_code: str, message: str, *, http_status: int | None = None) -> None:
        key = str(tool or "tool")[:40]
        self.tool_errors[key] += 1
        code_str = f"http={http_status} " if http_status is not None else ""
        self._append_live_log("TOOL_ERROR", f"tool={key} code={error_code} {code_str}{message}")
        if self.tool_errors[key] >= 3:
            self.degrade(f"repeated_tool_error:{key}")

    def record_circuit_breaker(self, state: dict) -> None:
        reason = state.get("reason") or "platform_revocation"
        sid = state.get("submission_id")
        self._append_live_log("CIRCUIT_BREAKER", f"submit_circuit_breaker OPEN reason={reason} submission_id={sid}")
        self.degrade("submit_circuit_breaker_open")

    def notify_platform_terminal(self, event: dict) -> dict | None:
        """Append a concise, objective, idempotent platform terminal receipt into the run inbox."""
        if not isinstance(event, dict):
            return None
        phase = sanitize_line(str(event.get("phase") or event.get("status") or "unknown"), max_len=40)
        cid = sanitize_line(str(event.get("candidate_id") or "-"), max_len=80)
        action = sanitize_line(str(event.get("action") or "-"), max_len=24)
        account = sanitize_line(str(event.get("account") or "-"), max_len=64)
        ref = sanitize_line(str(event.get("ref") or ""), max_len=80) or None
        sub_id = sanitize_line(str(event.get("submission_id") or ""), max_len=80) or None
        score = event.get("public_score")
        err = event.get("error_summary")
        parts = [
            f"phase={phase}",
            f"candidate_id={cid}",
            f"action={action}",
            f"account={account}",
        ]
        if ref:
            parts.append(f"ref={ref}")
        elif sub_id:
            parts.append(f"submission_id={sub_id}")
        if type(score) in (int, float) and isfinite(score):
            parts.append(f"public_score={score}")
        if err:
            clean_err = sanitize_line(
                mask_sensitive_paths(redact_text(str(err), max_len=240), private_roots=(self.private,)),
                max_len=200,
            )
            if clean_err:
                parts.append(f"error={clean_err}")
        text = "平台提交终态：" + " | ".join(parts)
        dedup_key = str(event.get("dedup_key") or f"platform:{ref or sub_id or cid}:{phase}")
        return append_note(
            Path(self.run),
            text,
            sender="platform",
            kind="platform_result",
            dedup_key=dedup_key,
            now=self.clock(),
        )

    def _enrich_submission_status(self, sub_status) -> dict:
        base = dict(sub_status) if isinstance(sub_status, dict) else {"jobs": []}
        pol = self.platform_policy if isinstance(self.platform_policy, dict) else {}
        if "mid_allowed" in pol:
            mid_allowed = bool(pol["mid_allowed"])
        elif "mid_allowed" in base:
            mid_allowed = bool(base["mid_allowed"])
        else:
            mid_allowed = bool(
                getattr(self.submit, "bridge", None) is not None
                or getattr(self.submit, "fixture", False)
            )
        if "account_order" in pol:
            account_order = [str(a) for a in (pol.get("account_order") or ()) if str(a).strip()]
        elif "account_order" in base:
            account_order = [str(a) for a in (base.get("account_order") or ()) if str(a).strip()]
        else:
            account_order = [str(a) for a in (getattr(self.submit, "account_order", None) or ()) if str(a).strip()]
        if "final_allowed" in pol:
            final_allowed = bool(pol["final_allowed"])
        elif "final_allowed" in base:
            final_allowed = bool(base["final_allowed"])
        else:
            bridge = getattr(self.submit, "bridge", None)
            bridge_policy = getattr(bridge, "policy", None) if bridge is not None else None
            final_allowed = bool(
                bridge is not None
                and _has_authorized_final_account(
                    account_order,
                    getattr(bridge_policy, "accounts", None),
                    selected_account=getattr(bridge_policy, "selected_account", None),
                    allow_test_account_final=bool(getattr(bridge, "allow_test_account_final", False)),
                    allow_main_account_explicit_ack=bool(
                        getattr(self.submit, "allow_main_account_explicit_ack", False)
                        and getattr(bridge, "allow_main_account_explicit_ack", False)
                    ),
                    locked_main_account=str(getattr(self.submit, "locked_main_account", "zhitaoz") or "zhitaoz"),
                )
            )
        if pol.get("reserve_final") is not None:
            reserve_final = int(pol["reserve_final"])
        elif base.get("reserve_final") is not None:
            reserve_final = int(base["reserve_final"])
        else:
            reserve_final = 1 if mid_allowed else 0
        if "type_c_preview_submits" in pol:
            type_c_preview_submits = bool(pol["type_c_preview_submits"])
        elif "type_c_preview_submits" in base:
            type_c_preview_submits = bool(base["type_c_preview_submits"])
        else:
            type_c_preview_submits = getattr(self, "task_type", None) == "type_c"
        base["mid_allowed"] = mid_allowed
        base["final_allowed"] = final_allowed
        base["account_order"] = account_order
        base["reserve_final"] = reserve_final
        base["research_end"] = base.get("research_end") if base.get("research_end") is not None else self.deadline
        base["submission_end"] = (
            base.get("submission_end") if base.get("submission_end") is not None else self.submission_end
        )
        base["type_c_preview_submits"] = type_c_preview_submits
        return base

    def _active_local_jobs(self) -> tuple[list[str], list[str]]:
        active_evals = []
        with suppress(OSError, ValueError, RuntimeError):
            for row in self.evals.rows():
                if isinstance(row, dict) and row.get("state") in ("queued", "running"):
                    active_evals.append(str(row.get("id") or "eval"))
        active_gpu = []
        if getattr(self, "gpu_runner", None) is not None and hasattr(self.gpu_runner, "list_jobs"):
            with suppress(OSError, ValueError, RuntimeError):
                for row in (self.gpu_runner.list_jobs() or {}).get("jobs", []):
                    if isinstance(row, dict) and row.get("state") in ("queued", "running"):
                        active_gpu.append(str(row.get("job_id") or "gpu"))
        return active_evals, active_gpu

    def _persist_platform_wait_count_locked(self) -> None:
        run_json = Path(self.private) / "RUN.json"
        if run_json.is_file():
            with suppress(OSError, ValueError):
                state = read_object(run_json, "run state")
                state["platform_waits_used"] = self.platform_waits_used
                write_object(run_json, state)

    def request_platform_wait(self, data: dict | None = None) -> dict:
        payload = data if isinstance(data, dict) else {}
        mode = str(payload.get("mode") or "any").strip().lower()
        if mode not in ("any", "all"):
            return _structured_error("invalid_platform_wait_request", f"mode must be 'any' or 'all', got {mode!r}", http_status=400, retryable=False)
        raw_timeout = payload.get("timeout_seconds")
        if raw_timeout is None and "timeout_sec" in payload:
            raw_timeout = payload.get("timeout_sec")
        req_timeout = None
        if raw_timeout is not None:
            if type(raw_timeout) not in (int, float) or not isfinite(raw_timeout) or raw_timeout <= 0:
                return _structured_error("invalid_platform_wait_request", "timeout_seconds must be a positive number", http_status=400, retryable=False)
            req_timeout = float(raw_timeout)

        raw_refs = payload.get("refs")
        raw_job_ids = payload.get("job_ids")
        req_refs = [str(x).strip() for x in (raw_refs or ()) if str(x).strip()] if isinstance(raw_refs, (list, tuple)) else ([str(raw_refs).strip()] if raw_refs else [])
        req_job_ids = [str(x).strip() for x in (raw_job_ids or ()) if str(x).strip()] if isinstance(raw_job_ids, (list, tuple)) else ([str(raw_job_ids).strip()] if raw_job_ids else [])

        # Guardrail 1: per-run wait limit
        if self.platform_waits_used >= self.max_platform_waits:
            return _structured_error(
                "platform_wait_limit_reached",
                f"platform_wait limit reached ({self.platform_waits_used}/{self.max_platform_waits})",
                http_status=400,
                retryable=False,
            )

        # Guardrail 2: remaining research_end window > min_remaining_sec
        now = float(self.clock())
        remaining = float(self.deadline) - now
        min_rem = float(self.platform_wait_min_remaining_sec)
        if remaining <= min_rem:
            return _structured_error(
                "insufficient_remaining_window",
                f"remaining research window ({int(max(0, remaining))}s) must exceed min_remaining_sec ({int(min_rem)}s)",
                http_status=400,
                retryable=False,
            )
        max_wait_sec = remaining - min_rem
        if self.platform_wait_max_timeout_sec is not None:
            max_wait_sec = min(max_wait_sec, float(self.platform_wait_max_timeout_sec))
        eff_timeout = max_wait_sec if req_timeout is None else min(req_timeout, max_wait_sec)
        until = min(float(self.deadline) - min_rem, now + eff_timeout)

        # Guardrail 3: reject if active eval_queue or gpu_runner jobs exist (never call irreversible close())
        active_evals, active_gpu = self._active_local_jobs()
        if active_evals or active_gpu:
            err = _structured_error(
                "active_local_jobs_running",
                f"active local jobs running (evals={active_evals}, gpu={active_gpu}); wait for completion or cancel them before platform_wait",
                http_status=409,
                retryable=True,
            )
            err["active_eval_jobs"] = active_evals
            err["active_gpu_jobs"] = active_gpu
            return err

        # Guardrail 4: require real, reconcilable, non-terminal registered platform submission(s)
        sub_status = self.submit.status() if self.submit is not None else {}
        jobs = sub_status.get("jobs", []) if isinstance(sub_status, dict) else []
        active_jobs = [row for row in jobs if is_platform_job_active(row)]
        if not active_jobs:
            return _structured_error(
                "no_active_platform_submission",
                "no active non-terminal platform submission found to wait on",
                http_status=400,
                retryable=False,
            )

        matched: list[dict] = []
        if req_refs or req_job_ids:
            seen_keys: set[str] = set()
            for r in req_refs:
                hit = next((j for j in active_jobs if j.get("ref") is not None and str(j.get("ref")) == r), None)
                if hit is None:
                    return _structured_error(
                        "no_active_platform_submission",
                        f"requested ref {r!r} is not an active non-terminal platform submission",
                        http_status=400,
                        retryable=False,
                    )
                k = str(hit.get("id") or hit.get("platform_job_id") or hit.get("ref"))
                if k not in seen_keys:
                    seen_keys.add(k)
                    matched.append(hit)
            for jid in req_job_ids:
                hit = next(
                    (
                        j for j in active_jobs
                        if str(j.get("id") or "") == jid or str(j.get("platform_job_id") or "") == jid
                    ),
                    None,
                )
                if hit is None:
                    return _structured_error(
                        "no_active_platform_submission",
                        f"requested job_id {jid!r} is not an active non-terminal platform submission",
                        http_status=400,
                        retryable=False,
                    )
                k = str(hit.get("id") or hit.get("platform_job_id") or hit.get("ref"))
                if k not in seen_keys:
                    seen_keys.add(k)
                    matched.append(hit)
        else:
            matched = list(active_jobs)

        targets = [
            {
                "job_id": j.get("id"),
                "platform_job_id": j.get("platform_job_id"),
                "candidate_id": j.get("candidate_id"),
                "ref": str(j["ref"]) if j.get("ref") is not None else None,
                "action": j.get("action"),
            }
            for j in matched
        ]
        wait_spec = {
            "wait_id": "pwait-" + uuid4().hex[:12],
            "mode": mode,
            "targets": targets,
            "job_ids": [t["job_id"] for t in targets if t.get("job_id")],
            "refs": [t["ref"] for t in targets if t.get("ref")],
            "requested_at": round(now, 3),
            "until": round(until, 3),
            "timeout_seconds": round(eff_timeout, 3),
        }
        with self.lock:
            if self.platform_waits_used >= self.max_platform_waits:
                return _structured_error(
                    "platform_wait_limit_reached",
                    f"platform_wait limit reached ({self.platform_waits_used}/{self.max_platform_waits})",
                    http_status=400,
                    retryable=False,
                )
            if "platform_wait" in self.actions or self.phase == "waiting_for_platform":
                return _structured_error(
                    "platform_wait_already_pending",
                    "a platform_wait request is already pending or active",
                    http_status=409,
                    retryable=False,
                )
            self.platform_waits_used += 1
            self.active_platform_wait = dict(wait_spec)
            self.actions["platform_wait"] = dict(wait_spec)
            self._persist_platform_wait_count_locked()
            used = self.platform_waits_used
        self._append_live_log(
            "PLATFORM_WAIT_REQUESTED",
            f"wait_id={wait_spec['wait_id']} mode={mode} targets={len(targets)} timeout={int(round(eff_timeout))}s used={used}/{self.max_platform_waits}",
        )
        return {
            "ok": True,
            "state": "platform_wait_pending",
            **wait_spec,
            "waits_used": used,
            "max_waits": self.max_platform_waits,
        }

    def public_scores(self):
        return self.submit.bridge.public_results() if self.submit.bridge else {}

    def help_status(self, now):
        rows = []
        for file in self.help.glob("help-*.json"):
            if file.name.endswith(".reply.json"):
                continue
            request = read_object(file, "help request")
            answered = (self.help / (request["id"] + ".reply.json")).is_file()
            phase = "answered" if answered else "expired" if request["expires"] <= now else "open"
            if phase == "open" or request["blocking"]:
                rows.append({"id": request["id"], "phase": phase, "blocking": request["blocking"],
                             "expires": request["expires"]})
        return rows

    def _cost_summary(self):
        if self.cost_relay is not None and hasattr(self.cost_relay, "cost_summary"):
            return self.cost_relay.cost_summary()
        path = Path(self.run) / "COST_SUMMARY.json"
        if path.is_file():
            with suppress(OSError, ValueError):
                return read_object(path, "cost summary")
        return None

    def _eval_intake_status(self, now: float) -> dict:
        if hasattr(self.evals, "intake_status"):
            return self.evals.intake_status(now)
        closes_at = float(getattr(self.evals, "latest_start", self.deadline))
        is_closed = bool(getattr(self.evals, "closed", False))
        return {
            "eval_intake_open": (not is_closed) and (now < closes_at),
            "eval_intake_closes_at": closes_at,
            "eval_intake_closes_in_sec": max(0, int(round(closes_at - now))),
        }

    @staticmethod
    def _top_worst_slices(row: dict, limit: int = 3) -> list[dict]:
        telem = row.get("telemetry")
        if not isinstance(telem, dict):
            return []
        slices = telem.get("error_slices")
        if not isinstance(slices, dict):
            return []
        worst = slices.get("worst_slices")
        if not isinstance(worst, list):
            return []
        out = []
        for item in worst[:limit]:
            if isinstance(item, dict):
                out.append(dict(item))
        return out

    def _public_eval_row(self, row: dict) -> dict:
        # Return judge receipts + sanitized telemetry, never internal paths, scorer stderr, or hidden labels.
        public = {
            k: row[k]
            for k in (
                "id", "state", "stage", "dev_score", "proxy_score",
                "delivery", "delivery_error", "error", "telemetry", "queued_at", "finished_at", "note",
            )
            if k in row
        }
        if "delivery_error" in public:
            safe_diag = parse_public_delivery_diagnostic(public.get("delivery_error")) or "delivery_rejected"
            public["delivery_error"] = safe_diag
            if isinstance(public.get("error"), str) and public["error"].startswith("delivery_failed"):
                public["error"] = f"delivery_failed: {safe_diag}"
        if "telemetry" in public:
            tcfg = getattr(getattr(self, "evals", None), "telemetry_config", None) or {}
            safe_telem = sanitize_public_telemetry(public.get("telemetry"), telemetry_config=tcfg)
            if safe_telem is not None:
                public["telemetry"] = safe_telem
            else:
                public.pop("telemetry", None)
        worst = self._top_worst_slices(public, limit=3)
        if worst:
            public["worst_slices"] = worst
        scores = self.public_scores().get(row["id"], dict(public_lb_pending=[], public_lb_verified=None))
        if "delivery" in public:
            public["delivery"] = delivery_with_platform_result(public["delivery"], scores)
        return {**public, **scores}

    def status(self):
        now = self.clock()
        rows = self.evals.rows()
        scores = self.public_scores()
        champion_row = _select_dev_champion(rows, self.direction)
        champion = None
        if champion_row:
            champion = {key: champion_row[key] for key in ("id", "dev_score", "proxy_score", "state", "delivery")}
            champion["delivery"] = delivery_with_platform_result(champion["delivery"], scores.get(champion["id"]))
            worst = self._top_worst_slices(champion_row, limit=3)
            if worst:
                champion["worst_slices"] = worst
        lb = [{"candidate_id": cid, **row["public_lb_verified"]} for cid, row in scores.items()
              if row["public_lb_verified"]]
        unread = self.inbox.unread_count()
        sub_status = self._enrich_submission_status(self.submit.status())
        breaker = sub_status.get("circuit_breaker") if isinstance(sub_status, dict) else None
        if breaker is None and hasattr(self.submit, "circuit_breaker"):
            breaker = self.submit.circuit_breaker()
        fs_info = evaluate_final_selection_status(
            Path(self.run),
            deadline_utc=self.competition_deadline_utc,
            private_dir=Path(self.private),
            now=now,
        )
        intake = self._eval_intake_status(now)
        lc = classify_lifecycle(
            self.phase,
            last_error=self.last_error,
            box_stopped=bool(self.box_stopped),
            gpu_lease=self.lease,
        )
        out = {
            "run_id": self.run.name, "phase": self.phase, "heartbeat": now,
            "lifecycle_state": lc["lifecycle_state"],
            "effective_status": lc["effective_status"],
            "box_stopped": bool(self.box_stopped),
            "holds_gpu_lease": lc["holds_gpu_lease"],
            "direction": self.direction,
            "research_end": self.deadline, "submission_end": self.submission_end,
            "remaining_sec": max(0, round(self.deadline - now)),
            "eval_intake_open": intake["eval_intake_open"],
            "eval_intake_closes_at": intake["eval_intake_closes_at"],
            "eval_intake_closes_in_sec": intake["eval_intake_closes_in_sec"],
            "budget": self.budget.status() if self.budget else None,
            "cost_summary": self._cost_summary(),
            "subscription_quota": self.subscription.quota() if self.subscription else None,
            "gpu_lease": self.lease.copy() if self.lease else None, "container_id": self.container,
            "eval_queue": dict(Counter(row["state"] for row in rows)), "submissions": sub_status,
            "platform_wait": {
                "supported": True,
                "max_waits": self.max_platform_waits,
                "waits_used": self.platform_waits_used,
                "remaining_waits": max(0, self.max_platform_waits - self.platform_waits_used),
                "min_remaining_sec": self.platform_wait_min_remaining_sec,
                "active": dict(self.active_platform_wait) if isinstance(self.active_platform_wait, dict) else None,
            },
            "submit_circuit_breaker": breaker or {"open": False, "reason": None, "ts_utc": None, "submission_id": None},
            "dev_champion": champion, "public_lb_verified": max(lb, default=None,
                                                                key=lambda row: self.direction * row["score"]),
            "public_lb_pending": {cid: row["public_lb_pending"] for cid, row in scores.items()
                                  if row["public_lb_pending"]},
            "help": self.help_status(now), "notes": notes_health(self.run / "work", now),
            "unread_notes_count": unread,
            "tool_errors": dict(self.tool_errors),
            "final_selection_status": fs_info["status"],
            "competition_deadline_utc": fs_info["competition_deadline_utc"],
            "hours_to_competition_deadline": fs_info["hours_to_deadline"],
            "host_snapshot": self.host_snapshot,
            "early_finish": self.early_finish,
            "agent_requested_finish": self.agent_requested_finish,
            "finish_denied_count": self.finish_denied_count,
            "first_finish_denied_at": self.first_finish_denied_at,
            "finish_anchor": self.finish_anchor,
            "last_error": (
                mask_sensitive_paths(self.last_error, private_roots=(self.private,))
                if self.last_error is not None
                else None
            ),
            "diagnostics": sorted(self.diagnostics),
        }
        if getattr(self, "context", None) is not None:
            out["context"] = self.context.status()
        if unread > 0:
            out["unread_notes_notice"] = (
                f"{unread} unread owner note(s): run 'rsi inbox' or read /inputs/gen2/inbox/INBOX.md"
            )
        return out

    def degrade(self, name):
        if name in self.diagnostics:
            return
        self.diagnostics.add(name)
        with (self.private / "LEDGER.jsonl").open("a") as file:
            file.write(json.dumps({"event": "degradation", "reason": name, "time": self.clock()}) + "\n")

    def heartbeat(self):
        status = self.status()
        notes, count = status["notes"], status["eval_queue"].get("scored", 0)
        if count >= 3 and (not notes["exists"] or notes["age_sec"] > 900):
            self.degrade("notes_stale")
        for error, occurrences in self.errors.copy().items():
            if occurrences >= 3:
                self.degrade("repeated_tool_error:" + error)
        publish_board(self.status_path, status)
        publish_board(self.run / "BOARD_SUMMARY.json", status)

    def action(self):
        with self.lock:
            actions, self.actions = self.actions, {}
            return actions

    def dispatch(self, op, data):
        if op in {"context.poll", "context.prepare", "context.commit", "context.fail"}:
            if getattr(self, "context", None) is None:
                raise PermissionError("context reset unavailable")
            return self.context.dispatch(op, data)
        if op == "status":
            status = self.status()
            return _compact_status(status) if data.get("compact") is True else status
        if op in ("inbox", "inbox.list"):
            return self.inbox.list_notes(include_all=bool(data.get("include_all") or data.get("all")))
        if op == "inbox.ack":
            return self.inbox.ack(note_id=data.get("note_id"), ack_all=bool(data.get("ack_all")))
        if op in {"dr.submit", "dr.finish", "dr.status", "dr.list"}:
            if not self.external_tools_allowed:
                return _structured_error(
                    "dr_disabled_in_replay" if not self.live else "dr_disabled",
                    "web research is disabled in replay or on the research line", http_status=403,
                )
            try:
                if op == "dr.submit":
                    options = {key: data[key] for key in ("keep_open", "conversation_url", "model") if key in data}
                    return self.dr.submit(data.get("topic"), provider=data.get("provider", "auto"), **options)
                if op == "dr.finish":
                    return self.dr.finish(data.get("job_id_or_url"), provider=data.get("provider", "auto"),
                                          model=data.get("model"))
                if op == "dr.status":
                    return self.dr.status(data.get("job_id"))
                return self.dr.list_jobs()
            except DeepResearchError as exc:
                if op in {"dr.submit", "dr.finish"} and not exc._recorded:
                    self.record_tool_error("dr", exc.error_code, exc.message, http_status=exc.http_status)
                return _structured_error(exc.error_code, exc.message, http_status=exc.http_status)
        if op in {"batch_llm.status", "batch_llm.run"}:
            if not self.external_tools_allowed or self.batch_llm is None:
                return _structured_error("batch_llm_disabled", "batch LLM is disabled for this run", http_status=403)
            try:
                return self.batch_llm.status() if op == "batch_llm.status" else self.batch_llm.run(data)
            except BatchLLMError as exc:
                return _structured_error(exc.code, str(exc), http_status=exc.status)
        if op == "eval.submit":
            return self.evals.submit(data)
        if op == "eval.cancel":
            return self.evals.cancel(data.get("id"))
        if op == "eval.status":
            row = self.evals.status(data.get("id"))
            return self._public_eval_row(row)
        if op == "eval.list":
            rows = sorted(
                self.evals.rows(),
                key=lambda r: float(r.get("queued_at") or r.get("finished_at") or 0.0),
            )
            return {"ok": True, "evals": [self._public_eval_row(r) for r in rows]}
        if op == "submit":
            try:
                return self.submit.request(data.get("candidate"), data.get("kind"))
            except SubmitCircuitBreakerError as exc:
                self.record_tool_error("submit", exc.error_code, str(exc), http_status=403)
                return _structured_error(exc.error_code, str(exc), http_status=403, retryable=False)
            except (PermissionError, ValueError, RuntimeError, OSError) as exc:
                if hasattr(self.submit, "inspect_platform_response"):
                    tripped = self.submit.inspect_platform_response(exc)
                    if tripped:
                        self.record_tool_error("submit", "submit_circuit_breaker_open", str(exc), http_status=403)
                        return _structured_error("submit_circuit_breaker_open", str(exc), http_status=403, retryable=False)
                code = "submit_forbidden" if isinstance(exc, PermissionError) else "submit_error"
                http_code = 403 if isinstance(exc, PermissionError) else 400
                self.record_tool_error("submit", code, str(exc), http_status=http_code)
                raise
        if op == "gpu":
            if stage := data.get("stage"):
                if stage not in ("cpu", "gpu"):
                    raise ValueError("invalid resource stage")
                self.activity = stage
            desired = data.get("switch")
            if desired:
                if desired not in ("cpu", "auto") and not identifier(desired).startswith("GPU-"):
                    raise ValueError("switch expects a GPU UUID, auto or cpu")
                if getattr(self, "gpu_borrow_mode", "dedicated") == "cpu_dynamic_borrow" and desired != "cpu":
                    msg = (
                        "gpu.switch to whole GPU is disabled in cpu_dynamic_borrow mode: "
                        "main container stays CPU-only; use `rsi gpu probe` / `rsi gpu run` for cross-host dynamic GPU borrowing"
                    )
                    self.record_tool_error("gpu", "gpu_switch_disabled_in_cpu_dynamic_borrow", msg, http_status=403)
                    return _structured_error("gpu_switch_disabled_in_cpu_dynamic_borrow", msg, http_status=403, retryable=False)
                with self.lock:
                    self.actions["gpu"] = desired
            return {"lease": self.lease, "requested": desired}
        if op == "gpu.probe":
            if not self.live or not getattr(self.gpu_runner, "enabled", False):
                msg = "gpu.probe is disabled in offline/replay mode or when GPU borrowing is disabled"
                self.record_tool_error("gpu", "gpu_probe_disabled_offline", msg, http_status=403)
                return _structured_error("gpu_probe_disabled_offline", msg, http_status=403, retryable=False)
            if "self_user" in data and data.get("self_user") is not None:
                raise ValueError("self_user is host-managed and cannot be overridden by request")
            return self.gpu_runner.probe(
                need_gb=data.get("need_gb", 0.0),
                reserve_gb=data.get("reserve_gb"),
                max_gb=data.get("max_gb"),
                allow_idle_serving=data.get("allow_idle_serving"),
                allow_active_share=data.get("allow_active_share", False),
                allow_self_share=data.get("allow_self_share"),
                allow_other_share=data.get("allow_other_share"),
                hosts=data.get("hosts"),
                exclude_gpus=data.get("exclude_gpus"),
            )
        if op == "gpu.run":
            return self.gpu_runner.submit(data)
        if op == "gpu.status":
            return self.gpu_runner.status(
                data.get("job_id"),
                log_offset=data.get("log_offset"),
                log_max_bytes=data.get("log_max_bytes", 65536),
            )
        if op == "gpu.cancel":
            return self.gpu_runner.cancel(data.get("job_id"))
        if op == "gpu.list":
            return self.gpu_runner.list_jobs()
        if op == "help":
            reason = redact_text(data.get("reason") or "", max_len=2000)
            limit = data.get("timeout_sec")
            if not reason or type(limit) is not int or not 1 <= limit <= 3600:
                raise ValueError("help requires a reason and a time limit between 1 and 3600 seconds")
            rid = "help-" + uuid4().hex[:20]
            blocking = data.get("blocking") is True
            until = min(self.deadline, self.clock() + limit)
            write_object(self.help / f"{rid}.json",
                         {"id": rid, "reason": reason, "blocking": blocking, "expires": until})
            if blocking:
                with self.lock:
                    self.actions["help"] = (rid, until)
            return {"request_id": rid, "state": "blocking" if blocking else "open", "expires": until}
        if op == "finish":
            return self.request_finish(data.get("reason") or "")
        if op == "platform.wait":
            return self.request_platform_wait(data)
        if op == "asset.search":
            if not (self.external_tools_allowed and self.assets.enabled):
                raise PermissionError("asset discovery is disabled for this run")
            return self.assets.search(data.get("query", ""))
        if op == "asset.request":
            if not (self.external_tools_allowed and self.assets.enabled):
                raise PermissionError("asset requests are disabled for this run")
            if self.clock() >= self.deadline:
                raise PermissionError("asset request is past the research deadline")
            apply_mode = data.get("apply", "next")
            if apply_mode not in ("next", "now"):
                raise ValueError("asset apply mode must be 'next' or 'now'")
            reattach = bool(data.get("reattach", False))
            try:
                options = {"kind": data["kind"]} if data.get("kind") is not None else {}
                result = self.assets.request(data.get("asset_id"), source=data.get("source"),
                                             kaggle_ref=data.get("kaggle_ref"), **options)
            except AssetDeferred as exc:
                reason, _, message = str(exc).partition(": ")
                return {**_structured_error(reason, message or reason, http_status=422), "state": "deferred"}
            except (PermissionError, ValueError, OSError) as exc:
                self.record_tool_error("asset", "asset_request_failed", str(exc), http_status=403 if isinstance(exc, PermissionError) else 400)
                raise
            if result["state"] == "ready":
                return result
            with self.lock:
                if result["path"] in self.mounted_assets:
                    result["state"] = "mounted"
                    result["apply"] = apply_mode
                elif apply_mode == "next":
                    result["state"] = "queued_for_next_start"
                    result["apply"] = "next"
                else:
                    active_jobs = self.active_workload_check() if self.active_workload_check else []
                    if active_jobs and not reattach:
                        result["state"] = "deferred_active_jobs"
                        result["apply"] = "next"
                        result["active_jobs"] = active_jobs
                        result["warning"] = (
                            "active background/tmux jobs detected; re-run with --apply now --reattach "
                            "after checkpointing, or wait for next container start"
                        )
                    else:
                        result["state"] = "reattach_pending"
                        result["apply"] = "now"
                        self.actions["asset"] = True
            return result
        if op == "search":
            if not (self.external_tools_allowed and self.search):
                self.record_tool_error("search", "search_unavailable", "search is unavailable in this run", http_status=403)
                return _structured_error("search_unavailable", "search is unavailable in this run", http_status=403)
            try:
                res = self.search(data.get("provider"), data.get("query"))
            except Exception as exc:
                if is_search_transport_error(exc):
                    code = str(getattr(exc, "error_code", None) or "search_transport_error")
                    msg = str(getattr(exc, "message", None) or exc)
                    http_code = getattr(exc, "http_status", None) or 502
                    self.record_tool_error("search", code, msg, http_status=http_code)
                    return _structured_error(code, msg, http_status=http_code)
                if isinstance(exc, (OSError, RuntimeError, ValueError)):
                    code = "search_timeout" if isinstance(exc, TimeoutError) else "search_upstream_error"
                    http_code = 504 if isinstance(exc, TimeoutError) else 502
                    self.record_tool_error("search", code, str(exc), http_status=http_code)
                    return _structured_error(code, str(exc), http_status=http_code)
                raise
            if isinstance(res, dict) and res.get("ok") is False:
                self.record_tool_error(
                    "search",
                    str(res.get("error_code") or "search_error"),
                    str(res.get("message") or res.get("status") or "search failed"),
                    http_status=res.get("http_status") or 502,
                )
                return {**res, "error": res.get("message") or res.get("error_code") or "search failed"}
            return res
        if op == "fetch":
            if not (self.external_tools_allowed and self.fetch):
                self.record_tool_error("fetch", "fetch_unavailable", "fetch is unavailable in this run", http_status=403)
                return _structured_error("fetch_unavailable", "fetch is unavailable in this run", http_status=403)
            try:
                max_chars = data.get("max_chars", 12000)
                res = self.fetch(data.get("url"), max_chars=max_chars)
            except PermissionError as exc:
                self.record_tool_error("fetch", "fetch_forbidden", str(exc), http_status=403)
                return _structured_error("fetch_forbidden", str(exc), http_status=403, retryable=False)
            except ValueError as exc:
                self.record_tool_error("fetch", "fetch_invalid_request", str(exc), http_status=400)
                return _structured_error("fetch_invalid_request", str(exc), http_status=400, retryable=False)
            except Exception as exc:
                if is_search_transport_error(exc):
                    code = str(getattr(exc, "error_code", None) or "fetch_transport_error")
                    msg = str(getattr(exc, "message", None) or exc)
                    http_code = getattr(exc, "http_status", None) or 502
                    self.record_tool_error("fetch", code, msg, http_status=http_code)
                    return _structured_error(code, msg, http_status=http_code)
                if isinstance(exc, (OSError, RuntimeError)):
                    code = "fetch_timeout" if isinstance(exc, TimeoutError) else "fetch_upstream_error"
                    http_code = 504 if isinstance(exc, TimeoutError) else 502
                    self.record_tool_error("fetch", code, str(exc), http_status=http_code)
                    return _structured_error(code, str(exc), http_status=http_code)
                raise
            if isinstance(res, dict) and res.get("ok") is False:
                self.record_tool_error(
                    "fetch",
                    str(res.get("error_code") or "fetch_error"),
                    str(res.get("message") or res.get("status") or "fetch failed"),
                    http_status=res.get("http_status") or 502,
                )
                return {**res, "error": res.get("message") or res.get("error_code") or "fetch failed"}
            return res
        if op == "paper":
            if not (self.external_tools_allowed and self.paper):
                self.record_tool_error("paper", "paper_unavailable", "paper search is unavailable in this run", http_status=403)
                return _structured_error("paper_unavailable", "paper search is unavailable in this run", http_status=403)
            try:
                res = self.paper(
                    query=data.get("query", ""),
                    citations_of=data.get("citations_of"),
                    limit=data.get("limit", 8),
                    sort=data.get("sort", "relevance"),
                    year_from=data.get("year_from"),
                )
            except PermissionError as exc:
                self.record_tool_error("paper", "paper_forbidden", str(exc), http_status=403)
                return _structured_error("paper_forbidden", str(exc), http_status=403, retryable=False)
            except ValueError as exc:
                self.record_tool_error("paper", "paper_invalid_request", str(exc), http_status=400)
                return _structured_error("paper_invalid_request", str(exc), http_status=400, retryable=False)
            except Exception as exc:
                if is_search_transport_error(exc):
                    code = str(getattr(exc, "error_code", None) or "paper_transport_error")
                    msg = str(getattr(exc, "message", None) or exc)
                    http_code = getattr(exc, "http_status", None) or 502
                    self.record_tool_error("paper", code, msg, http_status=http_code)
                    return _structured_error(code, msg, http_status=http_code)
                if isinstance(exc, (OSError, RuntimeError)):
                    code = "paper_timeout" if isinstance(exc, TimeoutError) else "paper_upstream_error"
                    http_code = 504 if isinstance(exc, TimeoutError) else 502
                    self.record_tool_error("paper", code, str(exc), http_status=http_code)
                    return _structured_error(code, str(exc), http_status=http_code)
                raise
            if isinstance(res, dict) and res.get("ok") is False:
                self.record_tool_error(
                    "paper",
                    str(res.get("error_code") or "paper_error"),
                    str(res.get("message") or res.get("status") or "paper search failed"),
                    http_status=res.get("http_status") or 502,
                )
                return {**res, "error": res.get("message") or res.get("error_code") or "paper search failed"}
            return res
        raise ValueError("tool is unavailable in this run")

    def http_dispatch(self, method: str, target: str, body: dict | None = None) -> tuple[int, dict]:
        """Route HTTP REST endpoints over Host socket (GET/POST /v1/inbox, /v1/dr/*, /v1/status)."""
        parsed = urllib.parse.urlsplit(target)
        path = parsed.path.rstrip("/") or "/"
        query = urllib.parse.parse_qs(parsed.query)
        payload = body if isinstance(body, dict) else {}

        try:
            if method == "GET" and path == "/v1/status":
                return 200, self.status()
            if method == "GET" and path == "/v1/eval/list":
                return 200, self.dispatch("eval.list", {})
            if method == "GET" and path == "/v1/inbox":
                include_all = (query.get("all") or ["0"])[0].lower() in {"1", "true", "yes"}
                return 200, self.inbox.list_notes(include_all=include_all)
            if method == "POST" and path == "/v1/inbox/ack":
                return 200, self.inbox.ack(
                    note_id=payload.get("note_id"),
                    ack_all=bool(payload.get("ack_all")),
                )
            if method == "POST" and path == "/v1/finish":
                return 200, self.request_finish(payload.get("reason") or "")
            if method == "POST" and path == "/v1/platform/wait":
                res = self.request_platform_wait(payload)
                return (200 if res.get("ok") else int(res.get("http_status") or 400)), res
            if method == "POST" and path in {"/v1/dr/submit", "/v1/dr/finish"}:
                res = self.dispatch("dr." + path.rsplit("/", 1)[1], payload)
                return (200 if res.get("ok") else int(res.get("http_status") or 400)), res
            if method == "GET" and path == "/v1/dr/list":
                res = self.dispatch("dr.list", {})
                return (200 if res.get("ok") else int(res.get("http_status") or 400)), res
            if method == "GET" and path.startswith("/v1/dr/status/"):
                job_id = urllib.parse.unquote(path[len("/v1/dr/status/"):])
                res = self.dispatch("dr.status", {"job_id": job_id})
                code = 200 if res.get("ok") or res.get("status") in {"failed", "infra_failed"} else int(res.get("http_status") or 400)
                return code, res
            if method == "GET" and path == "/v1/gpu/probe":
                res = self.dispatch("gpu.probe", {})
                return (200 if res.get("ok") is not False else int(res.get("http_status") or 400)), res
            if method == "POST" and path == "/v1/gpu/run":
                return 200, self.dispatch("gpu.run", payload)
            if method == "GET" and path == "/v1/gpu/list":
                return 200, self.dispatch("gpu.list", {})
            if method == "GET" and path.startswith("/v1/gpu/status/"):
                job_id = urllib.parse.unquote(path[len("/v1/gpu/status/"):])
                return 200, self.dispatch("gpu.status", {"job_id": job_id})
            if method == "POST" and path == "/v1/gpu/cancel":
                return 200, self.dispatch("gpu.cancel", payload)
            if method == "POST" and path in {"/batch_llm/status", "/batch_llm/run", "/v1/batch_llm/status", "/v1/batch_llm/run"}:
                result = self.dispatch("batch_llm." + path.rsplit("/", 1)[1], payload)
                return result.get("http_status", 200), result
            if method == "POST" and path in ("/v1/asset/request", "/v1/asset/search"):
                result = self.dispatch("asset." + path.rsplit("/", 1)[1], payload)
                return result.get("http_status", 200), result
            return 404, _structured_error("not_found", f"unknown endpoint {method} {path}", http_status=404)
        except ValueError as exc:
            return 400, _structured_error(
                "bad_request", mask_sensitive_paths(str(exc), private_roots=(self.private,)), http_status=400
            )
        except PermissionError as exc:
            return 403, _structured_error(
                "forbidden", mask_sensitive_paths(str(exc), private_roots=(self.private,)), http_status=403
            )


class HostRequest(StreamRequestHandler):
    timeout = 45

    def _handle_http(self, first_line: bytes):
        try:
            req_line = first_line.decode("ascii").strip()
            parts = req_line.split(" ")
            if len(parts) < 2:
                raise ValueError("invalid http request line")
            method, target = parts[0].upper(), parts[1]
            content_length = 0
            while True:
                hdr = self.rfile.readline(8192)
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
                name, _, val = hdr.decode("latin-1").partition(":")
                if name.strip().lower() == "content-length":
                    content_length = int(val.strip())
            body_obj = {}
            if content_length > 0:
                if content_length > 65536:
                    raise ValueError("request body too large")
                raw_body = self.rfile.read(content_length)
                body_obj = json.loads(raw_body.decode("utf-8")) if raw_body.strip() else {}
            if method == "POST" and target.split("?", 1)[0] == "/v1/asset/request":
                self.connection.settimeout(ASSET_REQUEST_SECONDS)
            code, payload = self.server.host.http_dispatch(method, target, body_obj)
        except (OSError, ValueError, TypeError) as exc:
            code, payload = 400, _structured_error(
                "invalid_http_request",
                mask_sensitive_paths(str(exc), private_roots=(self.server.host.private,)),
                http_status=400,
            )
        except Exception as exc:
            self.server.host.errors[f"http:{type(exc).__name__}"] += 1
            code, payload = 500, _structured_error("internal_error", type(exc).__name__, http_status=500)
        body_bytes = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        reasons = {
            200: "OK", 400: "Bad Request", 403: "Forbidden", 404: "Not Found",
            422: "Unprocessable Content", 429: "Too Many Requests", 500: "Internal Server Error",
            502: "Bad Gateway", 503: "Service Unavailable", 504: "Gateway Timeout",
        }
        reason = reasons.get(code, "Error")
        resp = (
            f"HTTP/1.1 {code} {reason}\r\n"
            f"Content-Type: application/json; charset=utf-8\r\n"
            f"Content-Length: {len(body_bytes)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii") + body_bytes
        with suppress(OSError):
            self.wfile.write(resp)

    def handle(self):
        op = "protocol"
        try:
            line = self.rfile.readline(32769)
            if not line:
                return
            if line.startswith((b"GET ", b"POST ", b"HEAD ")):
                self._handle_http(line)
                return
            if len(line) > 32768:
                raise ValueError("oversized host request")
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("operation"), str) or not isinstance(row.get("data"), dict):
                raise ValueError("invalid host request")
            op = row["operation"]
            if op == "asset.request":
                self.connection.settimeout(ASSET_REQUEST_SECONDS)
            result = self.server.host.dispatch(op, row["data"])
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            name = f"{op[:80]}:{type(error).__name__}"
            self.server.host.errors[name] += 1
            raw_msg = str(error) if isinstance(error, (ValueError, PermissionError)) and not isinstance(error, UnicodeError) else type(error).__name__
            msg = mask_sensitive_paths(raw_msg, private_roots=(self.server.host.private,))
            http_status = 403 if isinstance(error, PermissionError) else 400
            result = _structured_error(type(error).__name__, msg, http_status=http_status)
        except Exception as error:
            name = f"{op[:80]}:{type(error).__name__}"
            self.server.host.errors[name] += 1
            result = _structured_error("internal_error", type(error).__name__, http_status=500)
        try:
            self.wfile.write(json.dumps(result, allow_nan=False).encode() + b"\n")
        except OSError:
            pass


def _compact_status(status: dict) -> dict:
    """Keep routine CLI status small while the full view retains delivery history."""
    out = {**status}
    out.pop("host_snapshot", None)
    out["public_lb_pending_count"] = sum(len(items) for items in out.pop("public_lb_pending", {}).values())
    if isinstance(cost := out.get("cost_summary"), dict):
        out["cost_summary"] = {key: cost[key] for key in ("requests", "errors", "usd_spent", "usd_budget") if key in cost}
    if isinstance(champion := out.get("dev_champion"), dict) and isinstance(delivery := champion.get("delivery"), dict):
        keys = ("delivery_ready", "probe_ok", "static_check", "candidate_replay", "platform_verified")
        out["dev_champion"] = {**champion, "delivery": {key: delivery[key] for key in keys if key in delivery}}
    if isinstance(submissions := out.get("submissions"), dict):
        jobs = submissions.get("jobs") or []
        pending = [row for row in jobs if row.get("phase") not in ("failed", "scored", "confirmed_final")]
        pending.sort(key=lambda row: row.get("created_at") or 0, reverse=True)
        job_keys = ("id", "candidate_id", "action", "phase", "stage", "ref", "blocked_reason")
        out["submissions"] = {
            **{key: submissions[key] for key in ("mid_allowed", "final_allowed", "reserve_final") if key in submissions},
            "phase_counts": dict(Counter(row.get("phase") for row in jobs)),
            "active_jobs": [{key: row[key] for key in job_keys if key in row} for row in pending[:5]],
        }
    return out


class HostSocket(ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, path, host):
        self.host = host
        super().__init__(str(path), HostRequest)
        Path(path).chmod(0o600)
