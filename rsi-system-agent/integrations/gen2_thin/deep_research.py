"""Live-only asynchronous Deep Research wrapper (Mac 18795 / web-research CLI)."""

from __future__ import annotations

from contextlib import suppress
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
from threading import Event, Lock, Thread
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from uuid import uuid4

from ._host import identifier, locked, read_object, write_object

from .progress import sanitize_line

DEFAULT_WEB_RESEARCH_BIN = Path("/home/zengzhitao/.local/bin/web-research")
DEFAULT_GATEWAY_HEALTH_URL = "http://127.0.0.1:18795/health"
DEFAULT_HEALTH_TIMEOUT_SEC = 3.0
DEFAULT_JOB_TIMEOUT_SEC = 2400.0
DEFAULT_MIN_REMAINING_SEC = 600.0
DEFAULT_MAX_DR_PER_RUN = 10
LIVE_DEFAULT_MAX_DR_PER_RUN = DEFAULT_MAX_DR_PER_RUN
LIVE_DEFAULT_DR_PROVIDER = "chatgpt_dr"
DEFAULT_MAX_DR_PER_DAY = 50
DEFAULT_TRANSIENT_BACKOFF_SEC = (5.0, 15.0)
DEFAULT_TRANSIENT_MAX_ELAPSED_SEC = 60.0
DEFAULT_KILL_GRACE_SEC = 3.0

DR_PROVIDERS = ("chatgpt_dr", "chatgpt_pro", "gemini_dr", "gemini_chat")
DR_PROVIDER_ALIASES = {"chatgpt": "chatgpt_dr", "gemini": "gemini_dr"}
_FORBIDDEN_PROVIDERS = {"instant", "chatgpt_instant", "chatgpt_chat"}


def normalize_dr_provider(value, *, default=LIVE_DEFAULT_DR_PROVIDER):
    name = str(value or "").strip().lower()
    if name in {"", "auto"}:
        name = default
    name = DR_PROVIDER_ALIASES.get(name, name)
    if name in _FORBIDDEN_PROVIDERS:
        raise DeepResearchError("dr_provider_instant_forbidden", "this research channel is forbidden", http_status=403)
    if name not in DR_PROVIDERS:
        raise DeepResearchError("dr_provider_not_allowed", f"research provider must be one of {', '.join(DR_PROVIDERS)}",
                                http_status=403)
    return name


def resolve_dr_providers(default, allowed):
    if not isinstance(allowed, (list, tuple)) or not allowed:
        raise ValueError("dr_provider_not_allowed: allowed_providers must be a non-empty list")
    for provider in allowed:
        if isinstance(provider, str) and provider.strip().lower() in _FORBIDDEN_PROVIDERS:
            raise ValueError("dr_provider_instant_forbidden: forbidden provider in allowed_providers")
        if provider not in DR_PROVIDERS:
            raise ValueError("dr_provider_not_allowed: allowed_providers must contain canonical provider names")
    if not isinstance(default, str) or default.strip().lower() in {"", "auto"}:
        raise ValueError("dr_provider_not_allowed: default_provider must select a channel")
    default = normalize_dr_provider(default)
    if default not in allowed:
        raise ValueError("dr_provider_not_allowed: default_provider must be in allowed_providers")
    return default, list(dict.fromkeys(allowed))


_NEEDS_LOGIN_RE = re.compile(
    r"\bneeds_login\b|login[_\s-]*required|not logged in|re-?authenticate|session expired.*login",
    re.IGNORECASE,
)
_QUOTA_EXHAUSTED_RE = re.compile(
    r"daily[_\s-]*quota|quota[_\s-]*exhausted|quota exceeded|limit reached|too many requests|\bhttp\s*429\b|\bstatus[=:\s]+429\b",
    re.IGNORECASE,
)
_CONNECTION_ERROR_RE = re.compile(
    r"cannot reach|connection refused|connection reset|broken pipe|remote end closed|"
    r"unexpected eof|tunnel|urlerror|name or service not known|"
    r"temporary failure in name resolution|network is unreachable|dr_gateway_unavailable",
    re.IGNORECASE,
)
_TRANSIENT_5XX_RE = re.compile(
    r"\bhttp\s*50[0234]\b|\bstatus[=:\s]+50[0234]\b|"
    r"\b50[0234]\b[^\n]{0,40}(?:bad gateway|service unavailable|gateway timeout|overloaded|internal server error)|"
    r"(?:bad gateway|service unavailable|gateway timeout)",
    re.IGNORECASE,
)


class DeepResearchError(ValueError):
    def __init__(self, error_code: str, message: str, *, http_status: int = 400, recorded: bool = False):
        super().__init__(f"{error_code}: {message}")
        self.error_code = error_code
        self.http_status = http_status
        self.message = message
        self._recorded = recorded


def _utc_iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc_day(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc).strftime("%Y-%m-%d")


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", str(text or "").strip().lower()).strip("-")
    return (slug[:40] or "topic")


def _provider_family(provider: str) -> str:
    return "chatgpt" if str(provider).startswith("chatgpt") else "gemini"


def _num_int(val) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return int(val)
    return None


def _provider_has_quota(health: dict | None, family: str) -> bool | None:
    """Return True if remaining quota > 0, False if exhausted, or None if unknown."""
    if not isinstance(health, dict):
        return None
    usage = health.get("daily_usage")
    if not isinstance(usage, dict):
        return None
    entry = usage.get(family)
    if entry is None:
        entry = usage.get(f"{family}_dr")
    if entry is None:
        return None
    if isinstance(entry, dict):
        remaining = _num_int(entry.get("remaining"))
        if remaining is not None:
            return remaining > 0
        used = next((n for k in ("used", "count", "consumed") if (n := _num_int(entry.get(k))) is not None), None)
        limit = next((n for k in ("limit", "max", "quota", "daily_limit", "cap") if (n := _num_int(entry.get(k))) is not None), None)
        if used is not None and limit is not None:
            return used < limit
        return None
    return None


def _terminate_process_group(proc: subprocess.Popen, *, grace_sec: float = DEFAULT_KILL_GRACE_SEC) -> None:
    """Terminate an entire subprocess group (SIGTERM -> SIGKILL after grace_sec)."""
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        pgid = None
    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGTERM)
        else:
            proc.terminate()
    except OSError:
        pass
    try:
        proc.wait(timeout=max(0.05, float(grace_sec)))
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGKILL)
        else:
            proc.kill()
    except OSError:
        pass
    with suppress(subprocess.TimeoutExpired, OSError):
        proc.wait(timeout=2.0)


def ensure_dr_dir(run_dir: Path) -> Path:
    dr_dir = Path(run_dir) / "dr"
    dr_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
    return dr_dir


class DeepResearchManager:
    """Host-side async manager for `rsi dr`, enforcing replay off, health checks, session ownership, timeouts, retries, and quota refunds."""

    def __init__(
        self,
        run_dir: Path,
        private_dir: Path,
        *,
        live: bool = False,
        web_research_bin: str | Path = DEFAULT_WEB_RESEARCH_BIN,
        max_per_run: int = DEFAULT_MAX_DR_PER_RUN,
        max_per_day: int = DEFAULT_MAX_DR_PER_DAY,
        max_concurrent: int = 1,
        default_provider: str = LIVE_DEFAULT_DR_PROVIDER,
        allowed_providers=DR_PROVIDERS,
        allow_follow_up: bool = True,
        daily_ledger_path: Path | None = None,
        gateway_health_url: str | None = DEFAULT_GATEWAY_HEALTH_URL,
        health_timeout_sec: float = DEFAULT_HEALTH_TIMEOUT_SEC,
        job_timeout_sec: float = DEFAULT_JOB_TIMEOUT_SEC,
        research_end: float | None = None,
        min_remaining_sec: float = DEFAULT_MIN_REMAINING_SEC,
        transient_retry_backoffs: tuple[float, ...] = DEFAULT_TRANSIENT_BACKOFF_SEC,
        transient_max_elapsed_sec: float = DEFAULT_TRANSIENT_MAX_ELAPSED_SEC,
        kill_grace_sec: float = DEFAULT_KILL_GRACE_SEC,
        clock=time.time,
        sleep=time.sleep,
        on_error=None,
        on_log=None,
    ):
        self.run_dir = Path(run_dir)
        self.private_dir = Path(private_dir)
        self.live = bool(live)
        self.web_research_bin = Path(web_research_bin)
        self.max_per_run = int(max_per_run)
        self.max_per_day = int(max_per_day)
        self.max_concurrent = int(max_concurrent)
        self.default_provider, self.allowed_providers = resolve_dr_providers(default_provider, allowed_providers)
        self.allow_follow_up = allow_follow_up
        self.daily_ledger_path = Path(daily_ledger_path) if daily_ledger_path else (self.private_dir.parent / "_dr-daily-ledger.json")
        self.gateway_health_url = str(gateway_health_url).strip() if gateway_health_url else None
        self.health_timeout_sec = max(0.1, float(health_timeout_sec))
        self.job_timeout_sec = max(0.1, float(job_timeout_sec))
        self.research_end = float(research_end) if research_end is not None else None
        self.min_remaining_sec = max(0.0, float(min_remaining_sec))
        self.transient_retry_backoffs = tuple(max(0.0, float(b)) for b in (transient_retry_backoffs or ()))
        self.transient_max_elapsed_sec = max(0.0, float(transient_max_elapsed_sec))
        self.kill_grace_sec = max(0.05, float(kill_grace_sec))
        self.clock = clock
        self.sleep = sleep
        self.on_error = on_error
        self.on_log = on_log
        self.dr_dir = ensure_dr_dir(self.run_dir)
        self.jobs_dir = self.private_dir / "dr-jobs"
        self.jobs_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = Lock()
        self._closing = Event()
        self._threads: dict[str, Thread] = {}
        self._active_procs: dict[tuple[str, str], subprocess.Popen] = {}

    def _job_private_path(self, job_id: str) -> Path:
        return self.jobs_dir / f"{identifier(job_id)}.json"

    def _job_public_dir(self, job_id: str) -> Path:
        return self.dr_dir / identifier(job_id)

    def _write_job(self, record: dict) -> None:
        job_id = record["job_id"]
        write_object(self._job_private_path(job_id), record)
        pub_dir = self._job_public_dir(job_id)
        pub_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
        pub_status = pub_dir / "status.json"
        pub_status.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        pub_status.chmod(0o644)

    def _all_jobs(self) -> list[dict]:
        rows = []
        for path in sorted(self.jobs_dir.glob("*.json")):
            try:
                rows.append(read_object(path, "dr job"))
            except (OSError, ValueError):
                continue
        rows.sort(key=lambda r: float(r.get("created_at_epoch") or 0))
        return rows

    @staticmethod
    def _counted_run_jobs(jobs: list[dict]) -> list[dict]:
        return [j for j in jobs if j.get("action") != "finish" and j.get("status") != "infra_failed"]

    def _read_daily_count(self, day: str) -> int:
        if not self.daily_ledger_path.is_file():
            return 0
        try:
            doc = read_object(self.daily_ledger_path, "dr daily ledger")
        except (OSError, ValueError):
            return 0
        days = doc.get("days") if isinstance(doc.get("days"), dict) else {}
        entries = days.get(day)
        return len(entries) if isinstance(entries, list) else 0

    def _reserve_daily_slot(self, day: str, job_id: str) -> int:
        self.daily_ledger_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with locked(self.daily_ledger_path.with_suffix(".lock")):
            doc = {"days": {}}
            if self.daily_ledger_path.is_file():
                try:
                    loaded = read_object(self.daily_ledger_path, "dr daily ledger")
                    if isinstance(loaded.get("days"), dict):
                        doc = loaded
                except (OSError, ValueError):
                    doc = {"days": {}}
            entries = list(doc["days"].get(day) or [])
            if len(entries) >= self.max_per_day:
                raise DeepResearchError(
                    "dr_daily_quota_exceeded",
                    f"daily deep research quota reached ({len(entries)}/{self.max_per_day} for {day})",
                    http_status=429,
                )
            entries.append({"job_id": job_id, "run_id": self.run_dir.name, "ts_utc": _utc_iso(self.clock())})
            doc["days"][day] = entries
            write_object(self.daily_ledger_path, doc)
            return len(entries)

    def _release_daily_slot(self, day: str, job_id: str) -> bool:
        self.daily_ledger_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with locked(self.daily_ledger_path.with_suffix(".lock")):
            if not self.daily_ledger_path.is_file():
                return False
            try:
                doc = read_object(self.daily_ledger_path, "dr daily ledger")
            except (OSError, ValueError):
                return False
            days = doc.get("days")
            if not isinstance(days, dict):
                return False
            entries = list(days.get(day) or [])
            kept = [e for e in entries if not (isinstance(e, dict) and e.get("job_id") == job_id)]
            if len(kept) == len(entries):
                return False
            days[day] = kept
            doc["days"] = days
            write_object(self.daily_ledger_path, doc)
            return True

    def _record_error(self, code: str, message: str, *, http_status: int | None = None) -> None:
        if self.on_error is not None:
            self.on_error("dr", code, message, http_status=http_status)

    def _log(self, tag: str, message: str) -> None:
        if self.on_log is not None:
            with suppress(Exception):
                self.on_log(tag, message)

    def _sleep_backoff(self, seconds: float) -> bool:
        """Sleep for backoff; returns False if manager is closing."""
        if seconds <= 0:
            return not self._closing.is_set()
        if self.sleep is time.sleep:
            return not self._closing.wait(seconds)
        self.sleep(seconds)
        return not self._closing.is_set()

    def _check_gateway_health(self, *, record_on_fail: bool = True) -> dict | None:
        """Query /health bypassing all proxies with a strict timeout."""
        if not self.gateway_health_url:
            return None
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(
            self.gateway_health_url,
            headers={"Accept": "application/json"},
            method="GET",
        )
        try:
            with opener.open(req, timeout=self.health_timeout_sec) as resp:
                status_code = getattr(resp, "status", None) or resp.getcode()
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            msg = sanitize_line(f"deep research gateway /health returned HTTP {exc.code}", max_len=240)
            if record_on_fail:
                self._record_error("dr_gateway_unavailable", msg, http_status=503)
            raise DeepResearchError("dr_gateway_unavailable", msg, http_status=503, recorded=record_on_fail) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            msg = sanitize_line(f"deep research gateway /health unreachable: {reason}", max_len=240)
            if record_on_fail:
                self._record_error("dr_gateway_unavailable", msg, http_status=503)
            raise DeepResearchError("dr_gateway_unavailable", msg, http_status=503, recorded=record_on_fail) from None

        try:
            data = json.loads(raw) if raw.strip() else None
        except ValueError:
            data = None
        if status_code != 200 or not isinstance(data, dict) or data.get("ok") is not True:
            msg = sanitize_line(
                f"deep research gateway /health unhealthy (status={status_code}, ok={data.get('ok') if isinstance(data, dict) else None})",
                max_len=240,
            )
            if record_on_fail:
                self._record_error("dr_gateway_unavailable", msg, http_status=503)
            raise DeepResearchError("dr_gateway_unavailable", msg, http_status=503, recorded=record_on_fail)
        return data

    def _require_live(self):
        if not self.live:
            raise DeepResearchError("dr_disabled_in_replay", "deep research is disabled", http_status=403)

    def _resolve_provider(self, value):
        provider = normalize_dr_provider(value, default=self.default_provider)
        if provider not in self.allowed_providers:
            raise DeepResearchError("dr_provider_not_allowed", "research provider is disabled for this run",
                                    http_status=403)
        return provider

    def _require_follow_up(self):
        if not self.allow_follow_up:
            raise DeepResearchError("dr_follow_up_disabled", "research follow-ups are disabled for this run",
                                    http_status=403)

    @staticmethod
    def _owned_conversation(jobs, reference, provider, *, allow_job_id=False):
        if allow_job_id:
            job = next((j for j in jobs if j["job_id"] == reference and j.get("action") != "finish"), None)
            if job is not None:
                reference = job.get("conversation_url")
        if not isinstance(reference, str) or not reference:
            raise DeepResearchError("dr_conversation_not_owned", "no open research conversation matches this reference",
                                    http_status=403)
        matches = [j for j in jobs if j.get("conversation_url") == reference and j.get("provider") == provider]
        if (not any(j.get("kept_open") for j in matches)
                or any(j.get("action") == "finish" and j.get("status") == "done" for j in matches)):
            raise DeepResearchError("dr_conversation_not_owned", "no open research conversation matches this reference and provider",
                                    http_status=403)
        if any(j.get("status") in {"queued", "running"} for j in matches):
            raise DeepResearchError("dr_conversation_busy", "this research conversation already has an active job",
                                    http_status=429)
        return reference

    @staticmethod
    def _reject_model_override(model):
        if model is not None:
            if isinstance(model, str) and model.strip().lower() in _FORBIDDEN_PROVIDERS:
                raise DeepResearchError("dr_provider_instant_forbidden", "this research model is forbidden",
                                        http_status=403)
            raise DeepResearchError("dr_provider_not_allowed", "choose a research provider to select the model",
                                    http_status=403)

    def submit(self, topic: str, *, provider: str = "auto", keep_open=False, conversation_url=None, model=None) -> dict:
        self._require_live()
        self._reject_model_override(model)
        selected = self._resolve_provider(provider)
        clean_topic = str(topic or "").strip()
        if not clean_topic or len(clean_topic) > 4000:
            raise DeepResearchError("dr_invalid_topic", "deep research topic must be 1..4000 characters")
        if type(keep_open) is not bool or (conversation_url is not None and not isinstance(conversation_url, str)):
            raise DeepResearchError("dr_invalid_conversation", "invalid research conversation options")
        if keep_open or conversation_url is not None:
            self._require_follow_up()

        now = float(self.clock())
        if self.research_end is not None and self.research_end - now < self.min_remaining_sec:
            remaining = max(0.0, self.research_end - now)
            raise DeepResearchError(
                "dr_insufficient_time_remaining",
                f"insufficient time remaining for deep research ({remaining:.0f}s < {self.min_remaining_sec:.0f}s)",
            )
        return self._start("submit", selected, topic=clean_topic, keep_open=keep_open,
                           reference=conversation_url, provider_requested=provider)

    def finish(self, reference: str, *, provider: str = "auto", model=None) -> dict:
        self._require_live()
        self._reject_model_override(model)
        self._require_follow_up()
        return self._start("finish", self._resolve_provider(provider), reference=reference,
                           provider_requested=provider)

    def _start(self, action, provider, *, topic="", keep_open=False, reference=None, provider_requested):
        with self.lock:
            if self._closing.is_set():
                raise DeepResearchError("dr_disabled", "deep research service is closing", http_status=403)
            jobs = self._all_jobs()
            conversation_url = (
                self._owned_conversation(jobs, reference, provider, allow_job_id=action == "finish")
                if reference is not None or action == "finish" else None
            )
            active = sum(j.get("status") in {"queued", "running"} for j in jobs)
            if active >= self.max_concurrent:
                raise DeepResearchError("dr_concurrency_limit", "max concurrent deep research jobs reached",
                                        http_status=429)
            now = float(self.clock())
            job_id = "dr-" + uuid4().hex[:12]
            day = None
            if action == "submit":
                used = len(self._counted_run_jobs(jobs))
                if used >= self.max_per_run:
                    raise DeepResearchError("dr_run_quota_exceeded",
                                            f"per-run deep research quota reached ({used}/{self.max_per_run})",
                                            http_status=429)
                health = self._check_gateway_health(record_on_fail=True)
                family = _provider_family(provider)
                if _provider_has_quota(health, provider) is False or (
                        provider.endswith("_dr") and _provider_has_quota(health, family) is False):
                    raise DeepResearchError("dr_gateway_daily_quota_exhausted",
                                            f"deep research gateway daily quota exhausted for {provider}",
                                            http_status=429)
                day = _utc_day(now)
                self._reserve_daily_slot(day, job_id)
            record = {
                "job_id": job_id,
                "request_id": job_id,
                "action": action,
                "status": "running",
                "topic": sanitize_line(topic, max_len=240),
                "provider_requested": provider_requested,
                "provider": provider,
                "providers": {provider: {"provider": provider, "status": "running"}},
                "created_at_utc": _utc_iso(now),
                "created_at_epoch": round(now, 3),
                "finished_at_utc": None,
                "report_path": None,
                "report_paths": {},
                "ledger_day": day,
                "conversation_url": conversation_url,
                "output_dir": f"/inputs/gen2/dr/{job_id}",
            }
            try:
                self._write_job(record)
                thread = Thread(target=self._run_worker, args=(record, topic, keep_open),
                                name=f"gen2-dr-{job_id}", daemon=True)
                self._threads[job_id] = thread
                thread.start()
            except (OSError, RuntimeError):
                if day is not None:
                    self._release_daily_slot(day, job_id)
                self._job_private_path(job_id).unlink(missing_ok=True)
                raise
        return {"ok": True, "job_id": job_id, "request_id": job_id, "status": "running",
                "provider": provider, "providers": [provider], "conversation_url": conversation_url,
                "output_dir": record["output_dir"]}

    def _effective_timeout(self) -> float:
        timeout = float(self.job_timeout_sec)
        if self.research_end is not None:
            remaining = max(0.1, float(self.research_end) - float(self.clock()))
            timeout = min(timeout, remaining)
        return max(0.1, timeout)

    def _execute_single_attempt(
        self,
        job_id: str,
        topic: str,
        provider: str,
        slug: str,
        target_dir: Path,
        attempt_num: int,
        *, action, keep_open, conversation_url,
    ) -> dict:
        target_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
        started = float(self.clock())
        effective_timeout = self._effective_timeout()
        max_minutes = max(5, min(60, int(math.ceil(effective_timeout / 60.0))))
        cmd = [str(self.web_research_bin), "finish" if action == "finish" else "run",
               "--provider", provider, "--request-id", job_id, "--wait", "--json"]
        if action == "submit":
            cmd.extend(("--prompt", topic, "--slug", slug, "--remote-dir", str(target_dir),
                        "--max-minutes", str(max_minutes)))
            if provider in {"gemini_dr", "gemini_chat"}:
                cmd.extend(("--model", "4 Neon", "--thinking", "high", "--cleanup", "auto"))
            if keep_open or conversation_url:
                cmd.append("--keep-open")
        if conversation_url:
            cmd.extend(("--conversation-url", conversation_url))
        exit_code: int | None = None
        stdout_text = ""
        stderr_text = ""
        parsed = None
        error_msg = None
        status = "failed"
        report_container_path = None
        timed_out = False
        os_error = False

        proc_key = (job_id, provider)
        proc = None
        try:
            with self.lock:
                if self._closing.is_set():
                    raise OSError("research service is closing")
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
                self._active_procs[proc_key] = proc
            try:
                stdout_text, stderr_text = proc.communicate(timeout=effective_timeout)
                exit_code = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                _terminate_process_group(proc, grace_sec=self.kill_grace_sec)
                try:
                    out_part, err_part = proc.communicate(timeout=2.0)
                except (subprocess.TimeoutExpired, OSError, ValueError):
                    out_part, err_part = "", ""
                stdout_text = out_part or ""
                stderr_text = err_part or ""
                exit_code = proc.returncode if proc.returncode is not None else -9
                error_msg = "dr_timeout"
        except OSError as exc:
            os_error = True
            exit_code = -1
            error_msg = sanitize_line(f"failed to launch web-research: {exc}", max_len=300)
            stderr_text = str(exc)
        finally:
            if proc is not None:
                with self.lock:
                    if self._active_procs.get(proc_key) is proc:
                        self._active_procs.pop(proc_key, None)

        elapsed_sec = round(max(0.0, float(self.clock()) - started), 3)

        if stdout_text.strip():
            with suppress(OSError):
                (target_dir / "stdout.json").write_text(stdout_text, encoding="utf-8")
                (target_dir / "stdout.json").chmod(0o644)
            try:
                parsed = json.loads(stdout_text)
            except ValueError:
                parsed = None
        if stderr_text.strip():
            with suppress(OSError):
                (target_dir / "stderr.log").write_text(sanitize_line(stderr_text, max_len=4000) + "\n", encoding="utf-8")
                (target_dir / "stderr.log").chmod(0o644)

        parsed_status = str(parsed.get("status") or "").strip().lower() if isinstance(parsed, dict) else ""
        parsed_error = str(parsed.get("error") or "") if isinstance(parsed, dict) else ""
        combined_text = "\n".join(part for part in (parsed_status, parsed_error, stdout_text, stderr_text, error_msg or "") if part)

        if not timed_out and not os_error and exit_code == 0 and (not isinstance(parsed, dict) or parsed.get("status", "done") == "done"):
            status = "done"
            md_files = sorted(target_dir.glob("*.md"))
            if md_files:
                report_container_path = f"/inputs/gen2/dr/{job_id}/{md_files[0].name}"
            elif isinstance(parsed, dict) and parsed.get("gpu16_path"):
                gp = str(parsed["gpu16_path"])
                if ":" in gp:
                    gp = gp.split(":", 1)[1]
                src_file = Path(gp)
                if src_file.is_file():
                    dest_file = target_dir / src_file.name
                    if dest_file.resolve() != src_file.resolve():
                        dest_file.write_bytes(src_file.read_bytes())
                        dest_file.chmod(0o644)
                    report_container_path = f"/inputs/gen2/dr/{job_id}/{dest_file.name}"
            elif isinstance(parsed, dict) and parsed.get("report_markdown"):
                rep = target_dir / "report.md"
                rep.write_text(str(parsed["report_markdown"]), encoding="utf-8")
                rep.chmod(0o644)
                report_container_path = f"/inputs/gen2/dr/{job_id}/report.md"
        elif not timed_out and not os_error:
            if parsed_error:
                error_msg = sanitize_line(parsed_error, max_len=300)
            elif parsed_status and parsed_status != "done":
                error_msg = sanitize_line(f"web-research returned status={parsed_status}", max_len=300)
            elif stderr_text.strip():
                error_msg = sanitize_line(stderr_text.strip().splitlines()[-1], max_len=300)
            else:
                error_msg = f"web-research exited with code {exit_code}"

        needs_login = (status != "done") and (
            parsed_status == "needs_login" or bool(_NEEDS_LOGIN_RE.search(combined_text))
        )
        quota_exhausted = (status != "done") and (not needs_login) and (
            parsed_status in {"quota_exhausted", "rate_limited"} or bool(_QUOTA_EXHAUSTED_RE.search(combined_text))
        )
        connection_error = (status != "done") and (
            os_error or bool(_CONNECTION_ERROR_RE.search(combined_text))
        )
        transient_5xx = (status != "done") and (not needs_login) and (not quota_exhausted) and (
            (isinstance(parsed, dict) and parsed.get("http_status") in {500, 502, 503, 504})
            or bool(_TRANSIENT_5XX_RE.search(combined_text))
        )

        # Classify whether this attempt failed purely due to infra/login/unreachable issues
        # before the gateway actually burned a deep-research job slot.
        combined_lower = combined_text.lower()
        pre_accept_infra = (
            exit_code == 1
            and not quota_exhausted
            and not timed_out
            and (transient_5xx or "token file not found" in combined_lower or "timed out" in combined_lower)
        )
        infra_failed = (status != "done") and (needs_login or connection_error or pre_accept_infra)
        if needs_login and error_msg and "needs_login" not in error_msg.lower():
            error_msg = sanitize_line(f"needs_login: {error_msg}", max_len=300)
        elif needs_login and not error_msg:
            error_msg = "needs_login: re-authentication required"

        retryable_transient = (
            status != "done"
            and not timed_out
            and not needs_login
            and not quota_exhausted
            and elapsed_sec <= self.transient_max_elapsed_sec
            and (connection_error or transient_5xx)
        )

        stderr_snippet = sanitize_line(stderr_text, max_len=400) if stderr_text.strip() else None
        return {
            "provider": provider,
            "attempt": attempt_num,
            "status": status,
            "exit_code": exit_code,
            "elapsed_sec": elapsed_sec,
            "error": error_msg,
            "stderr_snippet": stderr_snippet,
            "report_path": report_container_path,
            "remote_job_id": parsed.get("job_id") if isinstance(parsed, dict) else None,
            "conversation_url": parsed.get("conversation_url") if isinstance(parsed, dict) else None,
            "needs_login": needs_login,
            "quota_exhausted": quota_exhausted,
            "connection_error": connection_error,
            "transient_5xx": transient_5xx,
            "timed_out": timed_out,
            "infra_failed": infra_failed,
            "retryable_transient": retryable_transient,
        }

    @staticmethod
    def _public_attempt(attempt: dict) -> dict:
        return {
            "provider": attempt["provider"],
            "attempt": attempt["attempt"],
            "status": attempt["status"],
            "exit_code": attempt["exit_code"],
            "elapsed_sec": attempt["elapsed_sec"],
            "error": attempt["error"],
            "needs_login": attempt["needs_login"],
            "timed_out": attempt["timed_out"],
            "infra_failed": attempt["infra_failed"],
            "remote_job_id": attempt["remote_job_id"],
        }

    def _run_provider_with_retries(
        self,
        job_id: str,
        topic: str,
        provider: str,
        slug: str,
        target_dir: Path,
        **options,
    ) -> tuple[dict, list[dict]]:
        """Run one sub-provider with up to len(transient_retry_backoffs) short-backoff retries on immediate transient 5xx/connection errors."""
        attempts: list[dict] = []
        last = self._execute_single_attempt(job_id, topic, provider, slug, target_dir, 1, **options)
        attempts.append(last)

        retry_idx = 0
        while (
            last["status"] != "done"
            and last["retryable_transient"]
            and retry_idx < len(self.transient_retry_backoffs)
            and not self._closing.is_set()
        ):
            backoff = float(self.transient_retry_backoffs[retry_idx])
            if self.research_end is not None and (float(self.clock()) + backoff) >= float(self.research_end):
                break
            retry_idx += 1
            self._log(
                "DR_RETRY",
                f"job={job_id} provider={provider} retry={retry_idx}/{len(self.transient_retry_backoffs)} "
                f"backoff={backoff:.1f}s reason={last.get('error') or 'transient_error'}",
            )
            if not self._sleep_backoff(backoff):
                break
            last = self._execute_single_attempt(job_id, topic, provider, slug, target_dir, retry_idx + 1, **options)
            attempts.append(last)

        return last, attempts

    def _provider_summary(self, final_attempt: dict, attempts: list[dict]) -> dict:
        return {
            "provider": final_attempt["provider"],
            "status": "done" if final_attempt["status"] == "done" else ("infra_failed" if final_attempt["infra_failed"] else "failed"),
            "exit_code": final_attempt["exit_code"],
            "elapsed_sec": final_attempt["elapsed_sec"],
            "error": final_attempt["error"],
            "stderr_snippet": final_attempt["stderr_snippet"],
            "report_path": final_attempt["report_path"],
            "needs_login": final_attempt["needs_login"],
            "timed_out": final_attempt["timed_out"],
            "infra_failed": final_attempt["infra_failed"],
            "quota_exhausted": final_attempt["quota_exhausted"],
            "remote_job_id": final_attempt["remote_job_id"],
            "attempts": [self._public_attempt(a) for a in attempts],
        }

    def _emit_provider_error(self, job_id: str, attempt: dict) -> None:
        prov = attempt["provider"]
        if attempt["needs_login"]:
            self._record_error(
                "dr_needs_login",
                f"job={job_id} provider={prov} needs_login=true re-authentication required ({attempt.get('error') or 'needs_login'})",
                http_status=503,
            )
        elif attempt["timed_out"]:
            self._record_error(
                "dr_timeout",
                f"job={job_id} provider={prov} dr_timeout after {attempt['elapsed_sec']:.1f}s",
                http_status=504,
            )
        elif attempt["infra_failed"]:
            self._record_error(
                "dr_infra_failed",
                f"job={job_id} provider={prov} exit={attempt['exit_code']} {attempt.get('error') or 'infra_failed'}",
                http_status=503,
            )
        else:
            self._record_error(
                "dr_job_failed",
                f"job={job_id} provider={prov} exit={attempt['exit_code']} {attempt.get('error') or 'failed'}",
                http_status=502,
            )

    def _run_worker(self, record, topic, keep_open):
        job_id, provider, action = record["job_id"], record["provider"], record["action"]
        url = record["conversation_url"]
        final, attempts = self._run_provider_with_retries(
            job_id, topic, provider, f"{job_id}-{_slugify(topic)}", self._job_public_dir(job_id),
            action=action, keep_open=keep_open, conversation_url=url,
        )
        summary = self._provider_summary(final, attempts)
        success = final["status"] == "done"
        retained = success and action == "submit" and (keep_open or url is not None)
        if retained and url is None:
            candidate = final["conversation_url"]
            if isinstance(candidate, str):
                try:
                    parsed = urlsplit(candidate)
                    if parsed.scheme == "https" and parsed.hostname and not parsed.username:
                        url = candidate
                except ValueError:
                    pass
        refunded = bool(final["infra_failed"] and record["ledger_day"]
                        and self._release_daily_slot(record["ledger_day"], job_id))
        if not success:
            self._emit_provider_error(job_id, final)
        report = final["report_path"]
        with self.lock:
            record.update(
                status=summary["status"],
                providers={provider: summary},
                finished_at_utc=_utc_iso(self.clock()),
                exit_code=final["exit_code"],
                error=final["error"],
                stderr_snippet=final["stderr_snippet"],
                report_path=report,
                report_paths={provider: report} if report else {},
                partial_failure=False,
                succeeded_providers=[provider] if success else [],
                failed_providers={} if success else {provider: summary},
                needs_login=final["needs_login"],
                needs_login_providers=[provider] if final["needs_login"] else [],
                timed_out=final["timed_out"],
                fallback_used=False,
                fallback_from=None,
                quota_refunded=refunded,
                attempts=[self._public_attempt(attempt) for attempt in attempts],
                remote_job_id=final["remote_job_id"],
                conversation_url=url,
                kept_open=bool(retained and url),
            )
            self._write_job(record)

    def wait_all(self, timeout: float = 10.0) -> None:
        for thread in list(self._threads.values()):
            thread.join(timeout=timeout)

    def close(self, timeout: float = 5.0) -> None:
        """Cleanly terminate all active web-research subprocess groups and join worker threads."""
        self._closing.set()
        with self.lock:
            procs = list(self._active_procs.values())
        for proc in procs:
            _terminate_process_group(proc, grace_sec=self.kill_grace_sec)
        for thread in list(self._threads.values()):
            thread.join(timeout=timeout)

    def status(self, job_id: str) -> dict:
        if not self.live:
            raise DeepResearchError(
                "dr_disabled_in_replay",
                "mode=replay, deep research disabled",
                http_status=403,
            )
        path = self._job_private_path(job_id)
        if not path.is_file():
            raise DeepResearchError("dr_job_not_found", f"unknown deep research job_id: {job_id}", http_status=404)
        record = read_object(path, "dr job")
        public = {k: v for k, v in record.items() if k != "host_output_dir"}
        if record.get("status") in {"failed", "infra_failed"}:
            if record.get("needs_login"):
                err_code = "dr_needs_login"
                http_code = 503
            elif record.get("error") == "dr_timeout" or record.get("timed_out"):
                err_code = "dr_timeout"
                http_code = 504
            elif record.get("status") == "infra_failed":
                err_code = "dr_infra_failed"
                http_code = 503
            else:
                err_code = "dr_job_failed"
                http_code = 502
            return {
                "ok": False,
                "error_code": err_code,
                "http_status": http_code,
                "message": record.get("error") or "deep research job failed",
                **public,
            }
        return {"ok": True, **public}

    def list_jobs(self) -> dict:
        if not self.live:
            raise DeepResearchError(
                "dr_disabled_in_replay",
                "mode=replay, deep research disabled",
                http_status=403,
            )
        jobs = self._all_jobs()
        day = _utc_day(self.clock())
        active = sum(1 for j in jobs if j.get("status") in {"queued", "running"})
        counted = self._counted_run_jobs(jobs)
        public_jobs = [{k: v for k, v in j.items() if k != "host_output_dir"} for j in jobs]
        return {
            "ok": True,
            "jobs": public_jobs,
            "quota": {
                "run_used": len(counted),
                "run_limit": self.max_per_run,
                "day_used": self._read_daily_count(day),
                "day_limit": self.max_per_day,
                "active": active,
                "max_concurrent": self.max_concurrent,
            },
        }


class DisabledDRAdapter:
    """Explicit fail-closed DR adapter when l3_dr.enabled=False or max_per_run<=0.

    Never probes gateway /health, never spawns threads/subprocesses, and rejects all DR submits.
    """

    enabled = False

    def __init__(
        self,
        run_dir: Path | None = None,
        private_dir: Path | None = None,
        *,
        reason: str = "deep_research_disabled_by_policy",
        on_error=None,
        on_log=None,
    ):
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.private_dir = Path(private_dir) if private_dir is not None else None
        self.reason = str(reason or "deep_research_disabled_by_policy")
        self.live = False
        self.max_per_run = 0
        self.max_per_day = 0
        self.gateway_health_url = None
        self.on_error = on_error
        self.on_log = on_log

    def submit(self, topic: str, **options) -> dict:
        raise DeepResearchError(
            "dr_disabled",
            f"Deep Research is disabled for this run ({self.reason})",
            http_status=403,
        )

    def finish(self, reference: str, **options) -> dict:
        return self.submit("")

    def status(self, job_id: str) -> dict:
        raise DeepResearchError(
            "dr_disabled",
            f"Deep Research is disabled for this run ({self.reason})",
            http_status=403,
        )

    def list_jobs(self) -> dict:
        return {
            "ok": True,
            "enabled": False,
            "reason": self.reason,
            "jobs": [],
            "quota": {
                "run_used": 0,
                "run_limit": 0,
                "day_used": 0,
                "day_limit": 0,
                "active": 0,
                "max_concurrent": 0,
            },
        }

    def wait_all(self, timeout: float = 10.0) -> None:
        return None

    def close(self, timeout: float = 5.0) -> None:
        return None
