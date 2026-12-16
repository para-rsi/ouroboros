"""Host service exposed over a private Unix socket inside the thin box."""
from collections import Counter
from contextlib import suppress
import json, time, urllib.parse
from math import isfinite
from pathlib import Path
from socketserver import StreamRequestHandler, ThreadingUnixStreamServer
from threading import Lock
from uuid import uuid4
from ._errors import SubmitCircuitBreakerError, is_search_transport_error
from ._host import identifier, mask_sensitive_paths, read_json_safe, redact_text, utc_iso, write_object
from .advisor import AdvisorError, advisor_socket_timeout_sec
from .assets import ASSET_REQUEST_SECONDS, AssetDeferred
from .batch_llm import BatchLLMError
from .board import publish_board
from .board_adapter import classify_lifecycle, evaluate_final_selection_status
from .boundary import notes_health
from .deep_research import DeepResearchError, DeepResearchManager, DisabledDRAdapter
from .gpu_runner import GpuJobRunner
from .inbox import InboxStore
from .progress import delivery_with_platform_result, public_scores

EARLY_FINISH_MODES, DEFAULT_MAX_PLATFORM_WAITS, DEFAULT_PLATFORM_WAIT_MIN_REMAINING_SEC = ("allow", "deny"), 1, 600.0
PLATFORM_TERMINAL_PHASES = frozenset({"scored", "failed", "stalled_timeout", "confirmed_final"})
_REASONS = {200: "OK", 400: "Bad Request", 403: "Forbidden", 404: "Not Found", 422: "Unprocessable", 429: "Too Many Requests", 500: "Internal Server Error", 502: "Bad Gateway", 504: "Gateway Timeout"}
_HTTP_ROUTES = {("GET", "/v1/status"): "status", ("GET", "/v1/eval/list"): "eval.list", ("POST", "/v1/inbox/ack"): "inbox.ack", ("POST", "/v1/finish"): "finish", ("POST", "/v1/platform/wait"): "platform.wait", ("POST", "/v1/dr/submit"): "dr.submit", ("POST", "/v1/dr/finish"): "dr.finish", ("GET", "/v1/dr/list"): "dr.list", ("GET", "/v1/gpu/probe"): "gpu.probe", ("POST", "/v1/gpu/run"): "gpu.run", ("GET", "/v1/gpu/list"): "gpu.list", ("POST", "/v1/gpu/cancel"): "gpu.cancel", ("POST", "/v1/batch_llm/status"): "batch_llm.status", ("POST", "/v1/batch_llm/run"): "batch_llm.run", ("POST", "/batch_llm/status"): "batch_llm.status", ("POST", "/batch_llm/run"): "batch_llm.run", ("POST", "/v1/asset/request"): "asset.request", ("POST", "/v1/asset/search"): "asset.search", ("POST", "/v1/advisor/consult"): "advisor.consult", ("GET", "/v1/advisor/status"): "advisor.status"}
is_platform_job_terminal = lambda job: not isinstance(job, dict) or job.get("phase") in PLATFORM_TERMINAL_PHASES or str(job.get("status") or "").lower() in {"complete", "completed", "error", "failed", "cancelled"}
is_platform_job_active = lambda job: isinstance(job, dict) and not is_platform_job_terminal(job)
def _err(code: str, msg: str, *, http_status: int = 400, retryable: bool | None = None) -> dict:
    return {"ok": False, "error": msg, "error_code": code, "message": msg, "http_status": http_status, **({"retryable": bool(retryable)} if retryable is not None else {})}
def _has_authorized_final_account(account_order, policy_accounts, *, selected_account=None, allow_test_account_final=False, allow_main_account_explicit_ack=False, locked_main_account="zhitaoz") -> bool:
    ordered = [str(a).strip().lower() for a in (account_order or ()) if str(a).strip()] or ([str(selected_account).strip().lower()] if selected_account and str(selected_account).strip() else [])
    locked, roles = str(locked_main_account or "zhitaoz").strip().lower(), {str(k).strip().lower(): str(v).strip().lower() for k, v in (policy_accounts or {}).items() if str(k).strip()}
    return any(((r := "main" if a == locked else (roles.get(a) if roles else "test")) == "test" and allow_test_account_final) or (r == "main" and allow_main_account_explicit_ack) for a in ordered)

class Host:
    def __init__(self, run, private, evals, submit, assets, deadline, direction, *, live=False, search=None, fetch=None, paper=None, budget=None, submission_end=None, clock=time.time, dr=None, competition_deadline_utc=None, host_snapshot=None, early_finish="allow", started_at=None, gpu_runner=None, gpu_borrow_mode="dedicated", gpu_borrow_allow_idle_serving=False, gpu_borrow_max_concurrent_jobs=1, platform_policy=None, max_platform_waits=DEFAULT_MAX_PLATFORM_WAITS, platform_wait_min_remaining_sec=DEFAULT_PLATFORM_WAIT_MIN_REMAINING_SEC, platform_wait_max_timeout_sec=None, is_research_line=False, batch_llm=None, advisor=None):
        if early_finish not in EARLY_FINISH_MODES:
            raise ValueError(f"early_finish must be one of {EARLY_FINISH_MODES}")
        self.run, self.private, self.evals, self.submit, self.assets, self.deadline, self.submission_end, self.direction, self.live, self.clock = Path(run), Path(private), evals, submit, assets, deadline, submission_end, direction, live, clock
        self.search, self.fetch, self.paper, self.budget, self.external_tools_allowed = search, fetch, paper, budget, bool(live and not is_research_line)
        self.batch_llm = batch_llm if self.external_tools_allowed and batch_llm and batch_llm.config["enabled"] else None
        self.advisor = advisor if self.external_tools_allowed else None
        self.early_finish, self.gpu_borrow_mode, self.platform_policy = early_finish, str(gpu_borrow_mode or "dedicated"), (dict(platform_policy) if isinstance(platform_policy, dict) else None)
        self.max_platform_waits, self.platform_wait_min_remaining_sec, self.platform_wait_max_timeout_sec = max(0, int(max_platform_waits)), max(60.0, float(platform_wait_min_remaining_sec)), (float(platform_wait_max_timeout_sec) if platform_wait_max_timeout_sec is not None else None)
        self.started_at, self.phase, self.competition_deadline_utc, self.host_snapshot = float(clock() if started_at is None else started_at), "starting", competition_deadline_utc, host_snapshot
        self.activity = self.subscription = self.cost_relay = self.lease = self.container = self.last_error = self.agent_requested_finish = self.active_workload_check = None
        self.actions, self.mounted_assets, self.lock, self.errors, self.tool_errors, self.diagnostics = {}, set(), Lock(), Counter(), Counter(), set()
        self.help, self.status_path, self.inbox = self.private / "help", self.private / "BOARD_SUMMARY.json", InboxStore(self.run, self.private, clock=clock)
        self.help.mkdir(mode=0o700, exist_ok=True)
        self.dr = dr if dr is not None else (DisabledDRAdapter() if not self.external_tools_allowed else DeepResearchManager(self.run, self.private, live=live, clock=clock, research_end=deadline, on_error=self.record_tool_error, on_log=self._append_live_log))
        self.gpu_runner = gpu_runner if gpu_runner is not None else GpuJobRunner(self.run, self.private, enabled=bool(live), default_allow_idle_serving=bool(gpu_borrow_allow_idle_serving), max_concurrent_jobs=int(gpu_borrow_max_concurrent_jobs), assets=assets, deadline=deadline, clock=clock, on_log=self._append_live_log)
        s = read_json_safe(self.private / "RUN.json", {}) or {}
        self.finish_anchor, self.finish_denied_count, self.first_finish_denied_at = (s.get("finish_anchor") if isinstance(s.get("finish_anchor"), dict) else None), max(0, int(s.get("finish_denied_count") or 0)), s.get("first_finish_denied_at")
        self.platform_waits_used, self.active_platform_wait, self.box_stopped = max(0, int(s.get("platform_waits_used") or 0)), (dict(s["platform_wait"]) if isinstance(s.get("platform_wait"), dict) else None), (s["box_stopped"] if isinstance(s.get("box_stopped"), bool) else True)
    finish_requested = property(lambda self: self.agent_requested_finish is not None)
    public_scores = lambda self: public_scores(self.submit.status()) if self.submit else {}
    def _append_live_log(self, tag: str, message: str) -> None:
        with suppress(OSError), (self.private / "host_events.log").open("a", encoding="utf-8") as f:
            f.write(f"[{utc_iso(self.clock())}] {tag} {mask_sensitive_paths(str(message), private_roots=(self.private,))}\n")
    def record_tool_error(self, tool: str, code: str, message: str, *, http_status: int | None = None) -> None:
        key = f"{tool}:{code}"
        self.tool_errors[key], self.errors[key] = self.tool_errors[key] + 1, self.errors[key] + 1
        self._append_live_log("TOOL_ERROR", f"{tool} {code} ({http_status}) {message}")
    record_circuit_breaker = lambda self, state: self._append_live_log("CIRCUIT_BREAKER", json.dumps(state, sort_keys=True))
    def notify_platform_terminal(self, event: dict) -> None:
        if isinstance(event, dict):
            msg = f"Platform {event.get('action', 'sub')} {event.get('candidate') or '?'}: phase={event.get('phase')} score={event.get('public_score')}"
            self._append_live_log("PLATFORM_TERMINAL", msg)
            with suppress(OSError, ValueError):
                self.inbox.append(msg, source="platform", title=f"Platform {event.get('phase')}")
    def request_finish(self, reason: str = "") -> dict:
        now, clean = self.clock(), redact_text(str(reason or "").strip(), max_len=1000) or "unspecified"
        with self.lock:
            if self.early_finish == "deny":
                if self.finish_anchor is None:
                    self.finish_anchor = {"requested_at": utc_iso(now), "reason": clean, "remaining_sec": round(max(0.0, self.deadline - now), 3)}
                    self.first_finish_denied_at = self.finish_anchor["requested_at"]
                    with suppress(OSError):
                        write_object(self.run / "FINISH_ANCHOR.json", self.finish_anchor)
                self.finish_denied_count += 1
                return {"ok": True, "finish_status": "ignored", "finish_requested": False, "early_finish": "deny", "reason": clean, "first_denied_at": self.first_finish_denied_at, "denied_count": self.finish_denied_count, "anchor": dict(self.finish_anchor)}
            self.agent_requested_finish = {"ts_utc": utc_iso(now), "ts": round(now, 3), "reason": clean}
            return {"ok": True, "finish_requested": True, **self.agent_requested_finish}
    def request_platform_wait(self, data: dict) -> dict:
        now, sub = self.clock(), (self.submit.status() if self.submit else {})
        if self.platform_waits_used >= self.max_platform_waits:
            return _err("platform_wait_limit_reached", "max platform waits exhausted", http_status=429)
        if self.deadline - now < self.platform_wait_min_remaining_sec:
            return _err("platform_wait_insufficient_budget", "remaining budget below minimum")
        active = [j for j in (sub.get("jobs") or []) + (sub.get("items") or []) if is_platform_job_active(j)]
        if not active and not data.get("force"):
            return _err("no_active_platform_jobs", "no active platform jobs")
        spec = {"id": "pwait-" + uuid4().hex[:12], "requested_at": now, "until": min(self.deadline - 60.0, now + max(30.0, min(float(data.get("timeout_sec") or 1800), self.platform_wait_max_timeout_sec or 1e9))), "reason": redact_text(str(data.get("reason") or "waiting"), max_len=500), "job_ids": [j.get("id") or j.get("ref") for j in active if j.get("id") or j.get("ref")]}
        with self.lock:
            self.platform_waits_used += 1
            self.active_platform_wait = self.actions["platform_wait"] = spec
        return {"ok": True, "wait": spec, "remaining_waits": max(0, self.max_platform_waits - self.platform_waits_used)}
    def help_status(self, now):
        items = [r for p in sorted(self.help.glob("help-*.json")) if isinstance(r := read_json_safe(p), dict) and r.get("expires", 0) > now and not r.get("resolved")]
        return {"open": len(items), "requests": items}
    def _pub_eval(self, row: dict) -> dict:
        out = {k: v for k, v in row.items() if k not in ("private_error", "internal_traceback")}
        return {**out, "delivery": delivery_with_platform_result(out["delivery"], scores[row["id"]])} if ("delivery" in out and row.get("id") in (scores := self.public_scores())) else out
    def status(self):
        now, rows, scores = self.clock(), self.evals.rows(), self.public_scores()
        cr = max([r for r in rows if r.get("state") == "scored" and type(r.get("dev_score")) in (int, float) and isfinite(r["dev_score"])], default=None, key=lambda r: (self.direction * r["dev_score"], float(r.get("finished_at") or 0)))
        champ = ({**{k: cr.get(k) for k in ("id", "dev_score", "proxy_score", "state")}, "delivery": delivery_with_platform_result(cr.get("delivery"), scores.get(cr["id"]))} if cr else None)
        lb, unread, sub = [{"candidate_id": c, **r["public_lb_verified"]} for c, r in scores.items() if r.get("public_lb_verified")], self.inbox.unread_count(), (self.submit.status() if self.submit else {})
        fs, lc, closes = evaluate_final_selection_status(self.run, deadline_utc=self.competition_deadline_utc, private_dir=self.private, now=now), classify_lifecycle(self.phase, last_error=self.last_error, box_stopped=bool(self.box_stopped), gpu_lease=self.lease), self.deadline - float(getattr(self.evals, "intake_margin", 0.0) or 0.0)
        return {"run_id": self.run.name, "phase": self.phase, "heartbeat": now, **lc, "box_stopped": bool(self.box_stopped), "direction": self.direction, "research_end": self.deadline, "submission_end": self.submission_end, "remaining_sec": max(0, round(self.deadline - now)), "eval_intake_open": now < closes, "eval_intake_closes_at": closes, "eval_intake_closes_in_sec": max(0, round(closes - now)), "budget": self.budget.status() if self.budget else None, "cost_summary": self.cost_relay.summary() if self.cost_relay and hasattr(self.cost_relay, "summary") else None, "subscription_quota": self.subscription.quota() if self.subscription else None, "gpu_lease": self.lease.copy() if self.lease else None, "container_id": self.container, "eval_queue": dict(Counter(r.get("state") for r in rows)), "submissions": sub, "platform_wait": {"supported": True, "max_waits": self.max_platform_waits, "waits_used": self.platform_waits_used, "remaining_waits": max(0, self.max_platform_waits - self.platform_waits_used), "min_remaining_sec": self.platform_wait_min_remaining_sec, "active": self.active_platform_wait}, "submit_circuit_breaker": (sub.get("circuit_breaker") if isinstance(sub, dict) else None) or {"open": False, "tripped": False}, "dev_champion": champ, "public_lb_verified": max(lb, default=None, key=lambda r: self.direction * r["score"]), "public_lb_pending": {c: r["public_lb_pending"] for c, r in scores.items() if r.get("public_lb_pending")}, "help": self.help_status(now), "notes": notes_health(self.run / "work", now), "unread_notes_count": unread, "tool_errors": dict(self.tool_errors), "final_selection_status": fs["status"], "competition_deadline_utc": fs["competition_deadline_utc"], "hours_to_competition_deadline": fs["hours_to_deadline"], "host_snapshot": self.host_snapshot, "early_finish": self.early_finish, "agent_requested_finish": self.agent_requested_finish, "finish_denied_count": self.finish_denied_count, "first_finish_denied_at": self.first_finish_denied_at, "finish_anchor": self.finish_anchor, "last_error": mask_sensitive_paths(self.last_error, private_roots=(self.private,)) if self.last_error is not None else None, "diagnostics": sorted(self.diagnostics), **({"advisor": self.advisor.lightweight_status()} if getattr(self, "advisor", None) is not None else {}), **({"context": self.context.status()} if getattr(self, "context", None) is not None else {}), **({"unread_notes_notice": f"{unread} unread owner note(s): run 'rsi inbox'"} if unread > 0 else {})}
    def degrade(self, name):
        if name not in self.diagnostics:
            self.diagnostics.add(name)
            with (self.private / "LEDGER.jsonl").open("a") as f:
                f.write(json.dumps({"event": "degradation", "reason": name, "time": self.clock()}) + "\n")
    def heartbeat(self):
        st = self.status()
        if st["eval_queue"].get("scored", 0) >= 3 and (not st["notes"]["exists"] or st["notes"]["age_sec"] > 900):
            self.degrade("notes_stale")
        for err, n in self.errors.copy().items():
            if n >= 3:
                self.degrade("repeated_tool_error:" + err)
        for p in (self.status_path, self.run / "BOARD_SUMMARY.json"):
            publish_board(p, st)
    def action(self):
        with self.lock:
            acts, self.actions = self.actions, {}
            return acts
    def _call_ext(self, tool: str, fn, *args, **kwargs):
        if not (self.external_tools_allowed and fn):
            self.record_tool_error(tool, f"{tool}_unavailable", f"{tool} unavailable", http_status=403)
            return _err(f"{tool}_unavailable", f"{tool} unavailable", http_status=403)
        try:
            res = fn(*args, **kwargs)
        except Exception as exc:
            if not isinstance(exc, (PermissionError, ValueError, OSError, RuntimeError)) and not is_search_transport_error(exc):
                raise
            h = 403 if isinstance(exc, PermissionError) else (400 if isinstance(exc, ValueError) else (getattr(exc, "http_status", None) or (504 if isinstance(exc, TimeoutError) else 502)))
            c = str(getattr(exc, "error_code", None) or f"{tool}_{'forbidden' if h == 403 else ('invalid_request' if h == 400 else ('timeout' if h == 504 else 'upstream_error'))}")
            self.record_tool_error(tool, c, str(exc), http_status=h)
            return _err(c, str(exc), http_status=h, retryable=(h >= 500))
        if isinstance(res, dict) and res.get("ok") is False:
            self.record_tool_error(tool, str(res.get("error_code") or f"{tool}_error"), str(res.get("message") or f"{tool} failed"), http_status=res.get("http_status") or 502)
            return {**res, "error": res.get("message") or res.get("error_code") or f"{tool} failed"}
        return res
    def _op_asset(self, op: str, d: dict):
        if not (self.external_tools_allowed and self.assets.enabled):
            raise PermissionError("assets disabled for this run")
        if op == "asset.search":
            try:
                return self.assets.search(d.get("query", ""), remote=d.get("remote"), kind=d.get("kind"), limit=d.get("limit", 10))
            except PermissionError as exc:
                msg = mask_sensitive_paths(str(exc), private_roots=(self.private,))
                code = msg.split(":", 1)[0].strip() if msg and " " not in msg.split(":", 1)[0].strip() else "asset_search_forbidden"
                self.record_tool_error("asset_search", code, msg, http_status=403)
                return _err(code, msg, http_status=403, retryable=False)
            except Exception as exc:
                if not is_search_transport_error(exc) and not isinstance(exc, (OSError, TimeoutError)):
                    raise
                h = getattr(exc, "http_status", None) or (504 if isinstance(exc, TimeoutError) else 502)
                c = str(getattr(exc, "error_code", None) or ("hf_search_timeout" if h == 504 else "hf_search_unavailable"))
                msg = mask_sensitive_paths(str(exc), private_roots=(self.private,))
                self.record_tool_error("asset_search", c, msg, http_status=h)
                return _err(c, msg, http_status=h, retryable=(h >= 500))
        if self.clock() >= self.deadline or (mode := d.get("apply", "next")) not in ("next", "now"):
            raise (PermissionError("asset request past deadline") if self.clock() >= self.deadline else ValueError("apply must be 'next' or 'now'"))
        try:
            res = self.assets.request(d.get("asset_id"), source=d.get("source"), kaggle_ref=d.get("kaggle_ref"), **({"kind": d["kind"]} if d.get("kind") is not None else {}))
        except AssetDeferred as exc:
            r, _, m = str(exc).partition(": ")
            return {**_err(r, m or r, http_status=422), "state": "deferred"}
        if res["state"] != "ready":
            with self.lock:
                active = (self.active_workload_check() if self.active_workload_check else []) if mode == "now" else []
                res.update({"state": "mounted", "apply": mode} if res["path"] in self.mounted_assets else ({"state": "queued_for_next_start", "apply": "next"} if mode == "next" else ({"state": "deferred_active_jobs", "apply": "next", "active_jobs": active} if active and not d.get("reattach") else {"state": "reattach_pending", "apply": "now"})))
                if res["state"] == "reattach_pending":
                    self.actions["asset"] = True
        return res
    def _op_gpu(self, op: str, d: dict):
        if op == "gpu":
            if (stg := d.get("stage")) and stg not in ("cpu", "gpu"):
                raise ValueError("invalid resource stage")
            self.activity = stg or self.activity
            if desired := d.get("switch"):
                if desired not in ("cpu", "auto") and not identifier(desired).startswith("GPU-"):
                    raise ValueError("switch expects GPU UUID, auto or cpu")
                if self.gpu_borrow_mode == "cpu_dynamic_borrow" and desired != "cpu":
                    return _err("gpu_switch_disabled_in_cpu_dynamic_borrow", "whole GPU switch disabled", http_status=403, retryable=False)
                with self.lock:
                    self.actions["gpu"] = desired
            return {"lease": self.lease, "requested": d.get("switch")}
        if op == "gpu.probe":
            if not self.live or not getattr(self.gpu_runner, "enabled", False):
                return _err("gpu_probe_disabled_offline", "gpu.probe disabled", http_status=403, retryable=False)
            if d.get("self_user") is not None:
                raise ValueError("self_user is host-managed")
            return self.gpu_runner.probe(**{k: d[k] for k in ("need_gb", "reserve_gb", "max_gb", "allow_idle_serving", "allow_active_share", "allow_self_share", "allow_other_share", "hosts", "exclude_gpus") if k in d})
        return self.gpu_runner.submit(d) if op == "gpu.run" else (self.gpu_runner.status(d.get("job_id"), log_offset=d.get("log_offset"), log_max_bytes=d.get("log_max_bytes", 65536)) if op == "gpu.status" else (self.gpu_runner.cancel(d.get("job_id")) if op == "gpu.cancel" else self.gpu_runner.list_jobs()))
    def dispatch(self, op, data):
        if op in {"context.poll", "context.prepare", "context.commit", "context.fail"}:
            if getattr(self, "context", None) is None:
                raise PermissionError("context reset unavailable")
            return self.context.dispatch(op, data)
        if op.startswith("dr."):
            if not self.external_tools_allowed:
                return _err("dr_disabled_in_replay" if not self.live else "dr_disabled", "web research disabled", http_status=403)
            try:
                return self.dr.submit(data.get("topic"), provider=data.get("provider", "auto"), **{k: data[k] for k in ("keep_open", "conversation_url", "model") if k in data}) if op == "dr.submit" else (self.dr.finish(data.get("job_id_or_url"), provider=data.get("provider", "auto"), model=data.get("model")) if op == "dr.finish" else (self.dr.status(data.get("job_id")) if op == "dr.status" else self.dr.list_jobs()))
            except DeepResearchError as exc:
                if op in {"dr.submit", "dr.finish"} and not exc._recorded:
                    self.record_tool_error("dr", exc.error_code, exc.message, http_status=exc.http_status)
                return _err(exc.error_code, exc.message, http_status=exc.http_status)
        if op == "gpu" or op.startswith("gpu."):
            return self._op_gpu(op, data)
        if op in ("asset.search", "asset.request"):
            return self._op_asset(op, data)
        if op in {"batch_llm.status", "batch_llm.run"}:
            if not self.external_tools_allowed or self.batch_llm is None:
                return _err("batch_llm_disabled", "batch LLM disabled", http_status=403)
            try:
                return self.batch_llm.status() if op == "batch_llm.status" else self.batch_llm.run(data)
            except BatchLLMError as exc:
                return _err(exc.code, str(exc), http_status=exc.status)
        if op in {"advisor.status", "advisor.consult"}:
            if not self.external_tools_allowed or self.advisor is None:
                return _err("advisor_disabled", "read-only heterogeneous advisor disabled", http_status=403)
            try:
                if op == "advisor.status":
                    return self.advisor.status(force_refresh=bool(data.get("force")))
                res = self.advisor.consult(
                    data.get("prompt") or "",
                    model=data.get("model"),
                    workdir=data.get("workdir"),
                    thinking=data.get("thinking") or "high",
                    timeout_sec=data.get("timeout_sec"),
                    caller=str(data.get("caller") or "solver"),
                )
                if res.get("degraded"):
                    self.degrade(f"advisor_fallback:{res.get('fallback_reason') or 'unknown'}")
                return res
            except AdvisorError as exc:
                self.record_tool_error("advisor", exc.error_code, exc.message, http_status=exc.http_status)
                return _err(exc.error_code, exc.message, http_status=exc.http_status, retryable=exc.retryable)
        if op == "submit":
            try:
                return self.submit.request(data.get("candidate"), data.get("kind"))
            except SubmitCircuitBreakerError as exc:
                self.record_tool_error("submit", exc.error_code, str(exc), http_status=403)
                return _err(exc.error_code, str(exc), http_status=403, retryable=False)
            except (PermissionError, ValueError, RuntimeError, OSError) as exc:
                if hasattr(self.submit, "inspect_platform_response") and self.submit.inspect_platform_response(exc):
                    return _err("submit_circuit_breaker_open", str(exc), http_status=403, retryable=False)
                self.record_tool_error("submit", "submit_forbidden" if isinstance(exc, PermissionError) else "submit_error", str(exc))
                raise
        if op == "help":
            reason, limit = redact_text(data.get("reason") or "", max_len=2000), data.get("timeout_sec")
            if not reason or type(limit) is not int or not 1 <= limit <= 3600:
                raise ValueError("help requires reason and timeout_sec in [1, 3600]")
            rid, blocking, until = "help-" + uuid4().hex[:20], data.get("blocking") is True, min(self.deadline, self.clock() + limit)
            write_object(self.help / f"{rid}.json", {"id": rid, "reason": reason, "blocking": blocking, "expires": until})
            if blocking:
                with self.lock:
                    self.actions["help"] = (rid, until)
            return {"request_id": rid, "state": "blocking" if blocking else "open", "expires": until}
        table = {"status": lambda d: _compact_status(self.status()) if d.get("compact") is True else self.status(), "inbox": lambda d: self.inbox.list_notes(include_all=bool(d.get("include_all") or d.get("all"))), "inbox.list": lambda d: self.inbox.list_notes(include_all=bool(d.get("include_all") or d.get("all"))), "inbox.ack": lambda d: self.inbox.ack(note_id=d.get("note_id"), ack_all=bool(d.get("ack_all"))), "eval.submit": self.evals.submit, "eval.cancel": lambda d: self.evals.cancel(d.get("id")), "eval.status": lambda d: self._pub_eval(self.evals.status(d.get("id"))), "eval.list": lambda d: {"ok": True, "evals": [self._pub_eval(r) for r in sorted(self.evals.rows(), key=lambda r: float(r.get("queued_at") or r.get("finished_at") or 0.0))]}, "finish": lambda d: self.request_finish(d.get("reason") or ""), "platform.wait": self.request_platform_wait, "search": lambda d: self._call_ext("search", self.search, d.get("provider"), d.get("query"), **({"limit": d["limit"]} if d.get("limit") is not None else {})), "fetch": lambda d: self._call_ext("fetch", self.fetch, d.get("url"), max_chars=d.get("max_chars", 12000)), "paper": lambda d: self._call_ext("paper", self.paper, query=d.get("query", ""), citations_of=d.get("citations_of"), limit=d.get("limit", 8), sort=d.get("sort", "relevance"), year_from=d.get("year_from"))}
        if op in table:
            return table[op](data)
        raise ValueError("tool is unavailable in this run")
    def http_dispatch(self, method: str, target: str, body: dict | None = None) -> tuple[int, dict]:
        parsed = urllib.parse.urlsplit(target)
        path, q, pl = parsed.path.rstrip("/") or "/", urllib.parse.parse_qs(parsed.query), (body if isinstance(body, dict) else {})
        try:
            if (method, path) == ("GET", "/v1/inbox"):
                return 200, self.dispatch("inbox.list", {"all": (q.get("all") or ["0"])[0].lower() in {"1", "true", "yes"}})
            if (op := _HTTP_ROUTES.get((method, path))) is not None:
                res = self.dispatch(op, pl if method == "POST" else {})
                return (200 if res.get("ok") is not False else int(res.get("http_status") or 400)), res
            if method == "GET" and path.startswith(("/v1/dr/status/", "/v1/gpu/status/")):
                is_dr = path.startswith("/v1/dr/status/")
                res = self.dispatch("dr.status" if is_dr else "gpu.status", {"job_id": urllib.parse.unquote(path[14 if is_dr else 15:])})
                return (200 if (not is_dr or res.get("ok") or res.get("status") in {"failed", "infra_failed"}) else int(res.get("http_status") or 400)), res
            return 404, _err("not_found", f"unknown endpoint {method} {path}", http_status=404)
        except (ValueError, PermissionError) as exc:
            h = 403 if isinstance(exc, PermissionError) else 400
            return h, _err("forbidden" if h == 403 else "bad_request", mask_sensitive_paths(str(exc), private_roots=(self.private,)), http_status=h)
class HostRequest(StreamRequestHandler):
    timeout = 45
    def _http_read_body(self) -> tuple[str, str, dict]:
        method, target, cl = *self._first_line.decode("ascii").strip().split(" ")[:2], 0
        while (hdr := self.rfile.readline(8192)) and hdr not in (b"\r\n", b"\n"):
            k, _, v = hdr.decode("latin-1").partition(":")
            if k.strip().lower() == "content-length":
                cl = int(v.strip())
        if cl > 65536:
            raise ValueError("request body too large")
        return method, target, (json.loads(raw.decode("utf-8")) if cl > 0 and (raw := self.rfile.read(cl)).strip() else {})
    def handle(self):
        op = "protocol"
        try:
            if not (line := self.rfile.readline(32769)):
                return
            if line.startswith((b"GET ", b"POST ", b"HEAD ")):
                self._first_line = line
                method, target, body = self._http_read_body()
                if method == "POST" and target.split("?", 1)[0] == "/v1/asset/request":
                    self.connection.settimeout(ASSET_REQUEST_SECONDS)
                elif method == "POST" and target.split("?", 1)[0] == "/v1/advisor/consult":
                    self.connection.settimeout(advisor_socket_timeout_sec(body.get("timeout_sec")))
                code, payload = self.server.host.http_dispatch(method, target, body)
                b = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
                with suppress(OSError):
                    self.wfile.write(f"HTTP/1.1 {code} {_REASONS.get(code, 'Error')}\r\nContent-Type: application/json\r\nContent-Length: {len(b)}\r\nConnection: close\r\n\r\n".encode("ascii") + b)
                return
            if len(line) > 32768 or not isinstance(row := json.loads(line), dict) or not isinstance(row.get("operation"), str) or not isinstance(row.get("data"), dict):
                raise ValueError("invalid host request")
            op = row["operation"]
            if op == "asset.request":
                self.connection.settimeout(ASSET_REQUEST_SECONDS)
            elif op == "advisor.consult":
                self.connection.settimeout(advisor_socket_timeout_sec(row["data"].get("timeout_sec")))
            res = self.server.host.dispatch(op, row["data"])
        except Exception as exc:
            self.server.host.errors[f"{op[:80]}:{type(exc).__name__}"] += 1
            h = 403 if isinstance(exc, PermissionError) else (400 if isinstance(exc, (OSError, ValueError, KeyError, TypeError, RuntimeError)) else 500)
            msg = mask_sensitive_paths(str(exc), private_roots=(self.server.host.private,)) if (isinstance(exc, (ValueError, PermissionError)) and not isinstance(exc, UnicodeError)) else type(exc).__name__
            res = _err(type(exc).__name__ if h < 500 else "internal_error", msg, http_status=h)
        with suppress(OSError):
            self.wfile.write(json.dumps(res, allow_nan=False).encode() + b"\n")
def _compact_status(status: dict) -> dict:
    out = {k: v for k, v in status.items() if k not in ("host_snapshot", "public_lb_pending")}
    out["public_lb_pending_count"] = sum(len(v) for v in (status.get("public_lb_pending") or {}).values())
    if isinstance(cost := out.get("cost_summary"), dict):
        out["cost_summary"] = {k: cost[k] for k in ("requests", "errors", "usd_spent", "usd_budget") if k in cost}
    if isinstance(sub := out.get("submissions"), dict):
        jobs = sub.get("jobs") or []
        pend = sorted([r for r in jobs if r.get("phase") not in ("failed", "scored", "confirmed_final")], key=lambda r: r.get("created_at") or 0, reverse=True)
        out["submissions"] = {**{k: sub[k] for k in ("mid_allowed", "final_allowed", "reserve_final") if k in sub}, "phase_counts": dict(Counter(r.get("phase") for r in jobs)), "active_jobs": [{k: r[k] for k in ("id", "candidate_id", "action", "phase", "stage", "ref", "blocked_reason") if k in r} for r in pend[:5]]}
    return out
class HostSocket(ThreadingUnixStreamServer):
    daemon_threads = True
    def __init__(self, path, host):
        self.host = host
        super().__init__(str(path), HostRequest)
        Path(path).chmod(0o600)
