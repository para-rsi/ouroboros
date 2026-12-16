"""Host-side Deep Research manager supporting dual parallel jobs, gpt_researcher fast DR, URL liveness checks, quota guards, and safe auto fallback."""
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import suppress
import ipaddress
import json, os, re, shlex, signal, ssl, subprocess, time
from pathlib import Path
from threading import Lock, Thread
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from uuid import uuid4
from ._host import atomic_text, identifier, locked, read_json_safe, redact_text, utc_iso, write_object
from .quota_routing import (
    DEFAULT_PERSONAL_HYSTERESIS_CREDITS,
    DEFAULT_PERSONAL_ORIGIN,
    DEFAULT_PERSONAL_QUOTA_URL,
    PhanthyQuotaCache,
    reject_agy_identifier,
)

DEFAULT_WEB_RESEARCH_BIN, DEFAULT_GATEWAY_HEALTH_URL = "web-research", "http://127.0.0.1:18795/health"
DEFAULT_MAX_DR_PER_RUN, LIVE_DEFAULT_MAX_DR_PER_RUN, DEFAULT_MAX_DR_PER_DAY = 4, 4, 12
DEFAULT_MIN_REMAINING_SEC, DEFAULT_JOB_TIMEOUT_SEC, DEFAULT_HEALTH_TIMEOUT_SEC = 600.0, 1800.0, 5.0
DEFAULT_GPTR_MIN_REMAINING_SEC, DEFAULT_AUTO_WEB_MIN_REMAINING_SEC = 240.0, 1800.0
DEFAULT_GPTR_MIN_REMAINING_TOTAL_CREDITS = 3000
DEFAULT_WEB_SUBMIT_TIMEOUT_SEC = 45.0
DEFAULT_URL_LIVENESS_TIMEOUT_SEC, DEFAULT_URL_PROBE_TIMEOUT_SEC = 10.0, 5.0
DEFAULT_TRANSIENT_MAX_ELAPSED_SEC, DEFAULT_KILL_GRACE_SEC = 30.0, 5.0
DEFAULT_TRANSIENT_BACKOFF_SEC, LIVE_DEFAULT_DR_PROVIDER = (1.0, 2.0, 4.0), "auto"
DEFAULT_GPTR_PYTHON = Path.home() / ".local/share/rsi-runtime/gpt-researcher-venv/bin/python"
DEFAULT_GPTR_OPENAI_BASE_URL, DEFAULT_GPTR_MODEL = "http://127.0.0.1:8789/v1", "gpt-6.2-sol"
DEFAULT_GPTR_API_KEY_FILE = Path.home() / ".config/phanthy-local-api/api-key"
DEFAULT_GPTR_SEARCH_ENV_FILE = Path.home() / ".config/rsi-secrets/rsi-lab-provider.env"
DEFAULT_GPTR_PROXY = "http://127.0.0.1:17891"
DEFAULT_GPTR_NO_PROXY = "localhost,127.0.0.1,::1,.phanthy.com"
_GPTR_WORKER_SCRIPT = Path(__file__).resolve().with_name("_gptr_worker.py")
_URL_RE = re.compile(r'https?://[^\s<>"\'\)\]]+')
_LIVENESS_UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
_FORBIDDEN_PROXY_PORTS = frozenset({17890, 7890, 47890})

DR_PROVIDERS = ("auto", "chatgpt_dr", "chatgpt_pro", "gemini_dr", "gemini_chat", "gpt_researcher")
DR_PROVIDER_ALIASES = {"chatgpt": "chatgpt_dr", "openai_dr": "chatgpt_dr", "gemini": "gemini_dr", "pro": "chatgpt_pro", "gptr": "gpt_researcher", "gpt-researcher": "gpt_researcher"}


class DeepResearchError(RuntimeError):
    def __init__(self, error_code: str, message: str, *, http_status: int = 400, recorded: bool = False, accepted: bool = False):
        super().__init__(message)
        self.error_code, self.message, self.http_status, self._recorded, self.accepted = error_code, message, int(http_status), bool(recorded), bool(accepted)


def normalize_dr_provider(value, *, default=LIVE_DEFAULT_DR_PROVIDER) -> str:
    if (p := DR_PROVIDER_ALIASES.get(raw := str(value or default).strip().lower(), raw)) not in DR_PROVIDERS:
        raise DeepResearchError("invalid_dr_provider", f"unsupported DR provider: {value!r}", http_status=400)
    return p


def resolve_dr_providers(default, allowed) -> tuple[tuple[str, ...], str]:
    provs, d = tuple(dict.fromkeys(normalize_dr_provider(p) for p in (allowed or DR_PROVIDERS))), normalize_dr_provider(default)
    if d != "auto" and d not in provs:
        raise DeepResearchError("invalid_dr_provider", f"default provider {d!r} not in allowed {provs}", http_status=400)
    return provs, d


def ensure_dr_dir(run_dir: Path) -> Path:
    (pub := Path(run_dir) / "dr").mkdir(parents=True, exist_ok=True)
    return pub


def _scrub_secrets(text: str, *secrets: str | None) -> str:
    out = str(text or "")
    for sec in secrets:
        if sec and len(sec) >= 6:
            out = out.replace(sec, "[redacted]")
    return out


def _terminate_process_group(proc: subprocess.Popen, *, grace_sec: float = DEFAULT_KILL_GRACE_SEC) -> None:
    if proc is None or proc.poll() is not None:
        return
    grace = max(0.05, float(grace_sec))
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except OSError:
        with suppress(OSError):
            proc.terminate()
    try:
        proc.wait(timeout=grace)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except OSError:
        with suppress(OSError):
            proc.kill()
    with suppress(OSError, subprocess.TimeoutExpired):
        proc.wait(timeout=max(1.0, grace))


def _is_personal_phanthy_base_url(base_url: str) -> bool:
    p = urlsplit(str(base_url or "").strip())
    ref = urlsplit(DEFAULT_PERSONAL_ORIGIN)
    return (p.scheme.lower(), (p.hostname or "").lower(), p.port) == (ref.scheme.lower(), (ref.hostname or "").lower(), ref.port)


def _validate_gptr_target(model: str, base_url: str, proxy: str) -> None:
    try:
        reject_agy_identifier(model, "gpt_researcher.model")
        reject_agy_identifier(base_url, "gpt_researcher.base_url")
    except ValueError as exc:
        raise DeepResearchError("gptr_forbidden_target", str(exc), http_status=403) from None
    parsed_base = urlsplit(str(base_url or "").strip())
    if parsed_base.scheme not in ("http", "https") or not parsed_base.hostname:
        raise DeepResearchError("gptr_invalid_base_url", f"invalid gpt_researcher base_url: {base_url!r}", http_status=400)
    parsed_proxy = urlsplit(str(proxy or "").strip())
    if parsed_proxy.scheme not in ("http", "https") or not parsed_proxy.hostname or parsed_proxy.port in _FORBIDDEN_PROXY_PORTS:
        raise DeepResearchError("gptr_invalid_proxy", f"invalid or forbidden proxy: {proxy!r}", http_status=403)


def _read_dotenv_vars(path: Path, allowed: set[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    p = Path(path).expanduser()
    if p.is_symlink() or not p.is_file():
        return out
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#"):
            continue
        name, sep, val = raw.removeprefix("export ").partition("=")
        if sep and (key := name.strip()) in allowed:
            with suppress(ValueError):
                words = shlex.split(val, comments=True)
                if len(words) == 1 and words[0]:
                    out[key] = words[0]
    return out


def _load_gptr_api_key(key_file: Path) -> str:
    if env_key := str(os.environ.get("RSI_GPTR_API_KEY") or "").strip():
        return env_key
    p = Path(key_file).expanduser()
    if p.is_symlink() or not p.is_file():
        raise DeepResearchError("gptr_missing_api_key", f"missing gpt_researcher API key file: {p.name}", http_status=502)
    if p.suffix == ".env":
        vals = _read_dotenv_vars(p, {"OPENAI_API_KEY", "RSI_MODEL_API_KEY", "KAGGLE_PHANROUTER_API_KEY", "PHANROUTER_API_KEY"})
        for k in ("OPENAI_API_KEY", "RSI_MODEL_API_KEY", "KAGGLE_PHANROUTER_API_KEY", "PHANROUTER_API_KEY"):
            if vals.get(k):
                return vals[k]
        raise DeepResearchError("gptr_missing_api_key", f"no API key found in {p.name}", http_status=502)
    lines = [ln.strip() for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if len(lines) != 1:
        raise DeepResearchError("gptr_invalid_api_key", f"invalid API key file: {p.name}", http_status=502)
    return lines[0]


def _clean_extracted_url(url: str) -> str:
    while url and url[-1] in ".,;:!?`*_)'>]}":
        if url[-1] == ")" and url.count("(") >= url.count(")"):
            break
        url = url[:-1]
    return url


def _is_public_check_url(url: str) -> bool:
    with suppress(ValueError):
        p = urlsplit(url)
        if p.scheme not in ("http", "https") or not p.hostname or p.username is not None:
            return False
        host = p.hostname.strip().casefold().rstrip(".")
        if host in ("localhost", "localhost.localdomain") or host.endswith((".local", ".internal", ".lan", ".home.arpa")):
            return False
        with suppress(ValueError):
            ip = ipaddress.ip_address(host.strip("[]"))
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return False
        return "." in host
    return False


def extract_report_urls(markdown: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in _URL_RE.findall(markdown or ""):
        u = _clean_extracted_url(raw)
        if len(u) > 10 and u not in seen and _is_public_check_url(u):
            seen.add(u)
            out.append(u)
    return out


def _probe_single_url(url: str, *, proxy: str, timeout: float) -> dict:
    ctx = ssl.create_default_context()
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": proxy, "https": proxy}),
        urllib.request.HTTPSHandler(context=ctx),
    )
    for method in ("HEAD", "GET"):
        try:
            headers = {"User-Agent": _LIVENESS_UA, "Accept": "text/html,application/json,*/*;q=0.8"}
            if method == "GET":
                headers["Range"] = "bytes=0-4096"
            req = urllib.request.Request(url, headers=headers, method=method)
            with opener.open(req, timeout=timeout) as resp:
                return {"url": url, "status": int(resp.status), "bucket": "live", "method": method}
        except urllib.error.HTTPError as exc:
            code = int(exc.code)
            if method == "HEAD" and code in (400, 403, 405, 406, 429, 500, 501, 503):
                continue
            if code in (404, 410):
                return {"url": url, "status": code, "bucket": "dead_404", "method": method}
            if code in (401, 403, 429):
                return {"url": url, "status": code, "bucket": "anti_bot", "method": method}
            return {"url": url, "status": code, "bucket": "error", "method": method}
        except Exception as exc:
            if method == "HEAD":
                continue
            return {"url": url, "status": 0, "bucket": "error", "error": redact_text(str(exc), max_len=120), "method": method}
    return {"url": url, "status": 0, "bucket": "error", "method": "GET"}


def verify_report_urls(
    markdown: str,
    *,
    proxy: str = DEFAULT_GPTR_PROXY,
    total_timeout_sec: float = DEFAULT_URL_LIVENESS_TIMEOUT_SEC,
    per_url_timeout_sec: float = DEFAULT_URL_PROBE_TIMEOUT_SEC,
    max_workers: int = 12,
    probe_fn=None,
) -> dict:
    urls = extract_report_urls(markdown)
    if not urls:
        return {"checked": 0, "live": 0, "anti_bot": 0, "dead_404": 0, "error": 0, "dead_404_urls": [], "elapsed_s": 0.0}
    t0 = time.monotonic()
    budget = max(0.2, float(total_timeout_sec))
    per_to = max(0.2, min(float(per_url_timeout_sec), budget))
    probe = probe_fn or (lambda u: _probe_single_url(u, proxy=proxy, timeout=per_to))
    results: dict[str, dict] = {}
    pool = ThreadPoolExecutor(max_workers=max(1, min(int(max_workers), len(urls))))
    try:
        fut_to_url = {pool.submit(probe, u): u for u in urls}
        done, not_done = wait(fut_to_url.keys(), timeout=budget)
        for fut in done:
            u = fut_to_url[fut]
            try:
                res = fut.result()
                results[u] = res if isinstance(res, dict) else {"url": u, "status": 0, "bucket": "error"}
            except Exception as exc:
                results[u] = {"url": u, "status": 0, "bucket": "error", "error": redact_text(str(exc), max_len=120)}
        for fut in not_done:
            fut.cancel()
            u = fut_to_url[fut]
            results[u] = {"url": u, "status": 0, "bucket": "error", "error": "liveness_budget_timeout"}
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    live = [u for u in urls if results[u].get("bucket") == "live"]
    anti_bot = [u for u in urls if results[u].get("bucket") == "anti_bot"]
    dead_404 = [u for u in urls if results[u].get("bucket") == "dead_404"]
    err = [u for u in urls if results[u].get("bucket") not in ("live", "anti_bot", "dead_404")]
    return {
        "checked": len(urls),
        "live": len(live),
        "anti_bot": len(anti_bot),
        "dead_404": len(dead_404),
        "error": len(err),
        "dead_404_urls": dead_404,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def _append_dead_url_note(report: str, url_liveness: dict) -> str:
    dead = url_liveness.get("dead_404_urls") or []
    if not dead:
        return report
    note = (
        f"\n\n> [Host URL 校验注记] 共核验 {url_liveness.get('checked', 0)} 条引用链接："
        f"存活 {url_liveness.get('live', 0)}、反爬(403/429) {url_liveness.get('anti_bot', 0)}、"
        f"失效(404/410) {url_liveness.get('dead_404', len(dead))}、错误 {url_liveness.get('error', 0)}；"
        f"404 链接: {', '.join(dead)}\n"
    )
    return (report or "").rstrip() + note


class DisabledDRAdapter:
    enabled = False
    def __init__(self, run_dir=None, private_dir=None, *, reason: str = "deep_research_disabled_by_policy", on_error=None, on_log=None):
        self.run_dir, self.private_dir, self.reason, self.on_error, self.on_log = run_dir, private_dir, reason, on_error, on_log
    def _deny(self, *a, **kw):
        raise DeepResearchError("dr_disabled", self.reason, http_status=403)
    submit = finish = status = _deny
    list_jobs = lambda self: {"ok": True, "jobs": [], "enabled": False}
    wait_all = lambda self, timeout=None: []
    close = lambda self: None


class DeepResearchManager:
    enabled = True
    def __init__(
        self,
        run_dir: Path,
        private_dir: Path,
        *,
        live: bool = False,
        web_research_bin=DEFAULT_WEB_RESEARCH_BIN,
        max_per_run=DEFAULT_MAX_DR_PER_RUN,
        max_per_day=DEFAULT_MAX_DR_PER_DAY,
        max_concurrent: int = 2,
        default_provider=LIVE_DEFAULT_DR_PROVIDER,
        allowed_providers=DR_PROVIDERS,
        allow_follow_up: bool = True,
        daily_ledger_path=None,
        gateway_health_url=DEFAULT_GATEWAY_HEALTH_URL,
        health_timeout_sec=DEFAULT_HEALTH_TIMEOUT_SEC,
        job_timeout_sec=DEFAULT_JOB_TIMEOUT_SEC,
        research_end=None,
        min_remaining_sec=DEFAULT_MIN_REMAINING_SEC,
        gptr_min_remaining_sec=DEFAULT_GPTR_MIN_REMAINING_SEC,
        auto_web_min_remaining_sec=DEFAULT_AUTO_WEB_MIN_REMAINING_SEC,
        search_env_file=None,
        gptr_python=None,
        gptr_base_url=None,
        gptr_model=None,
        gptr_api_key_file=None,
        gptr_proxy=DEFAULT_GPTR_PROXY,
        gptr_min_remaining_total_credits=DEFAULT_GPTR_MIN_REMAINING_TOTAL_CREDITS,
        gptr_quota_url=DEFAULT_PERSONAL_QUOTA_URL,
        quota_cache: PhanthyQuotaCache | None = None,
        url_liveness_timeout_sec=DEFAULT_URL_LIVENESS_TIMEOUT_SEC,
        transient_retry_backoffs=DEFAULT_TRANSIENT_BACKOFF_SEC,
        transient_max_elapsed_sec=DEFAULT_TRANSIENT_MAX_ELAPSED_SEC,
        kill_grace_sec=DEFAULT_KILL_GRACE_SEC,
        clock=time.time,
        sleep=time.sleep,
        on_error=None,
        on_log=None,
        runner=None,
        gptr_runner=None,
        health_checker=None,
        url_verifier=None,
    ):
        self.run_dir, self.private_dir, self.live, self.binary, self.clock, self.sleep = Path(run_dir), Path(private_dir), bool(live), str(web_research_bin), clock, sleep
        self.pub, self.priv = ensure_dr_dir(self.run_dir), self.private_dir / "dr"
        self.priv.mkdir(parents=True, mode=0o700, exist_ok=True)
        self.daily_ledger_path = Path(daily_ledger_path) if daily_ledger_path else (self.private_dir.parent / "dr_daily_ledger.json")
        self.max_per_run, self.max_per_day, self.max_concurrent = max(0, int(max_per_run)), max(0, int(max_per_day)), max(1, int(max_concurrent))
        self.allowed_providers, self.default_provider = resolve_dr_providers(default_provider, allowed_providers)
        self.allow_follow_up, self.timeout_sec, self.min_remaining_sec, self.research_end = bool(allow_follow_up), float(job_timeout_sec), float(min_remaining_sec), (float(research_end) if research_end is not None else None)
        self.gateway_health_url, self.health_timeout_sec = str(gateway_health_url or DEFAULT_GATEWAY_HEALTH_URL), float(health_timeout_sec)
        self.gptr_min_remaining_sec, self.auto_web_min_remaining_sec = float(gptr_min_remaining_sec), float(auto_web_min_remaining_sec)
        self.kill_grace_sec = max(0.05, float(kill_grace_sec))
        self.search_env_file = Path(search_env_file) if search_env_file else Path(os.environ.get("RSI_GPTR_SEARCH_ENV_FILE") or DEFAULT_GPTR_SEARCH_ENV_FILE)
        self.gptr_python = Path(gptr_python) if gptr_python else None
        self.gptr_base_url = str(gptr_base_url) if gptr_base_url else None
        self.gptr_model = str(gptr_model) if gptr_model else None
        self.gptr_api_key_file = Path(gptr_api_key_file) if gptr_api_key_file else None
        self.gptr_proxy = str(gptr_proxy or DEFAULT_GPTR_PROXY)
        self.gptr_min_remaining_total_credits = (int(gptr_min_remaining_total_credits) if gptr_min_remaining_total_credits is not None else None)
        self.gptr_quota_url = str(gptr_quota_url or DEFAULT_PERSONAL_QUOTA_URL)
        self.quota_cache = quota_cache
        self._lazy_quota_cache: PhanthyQuotaCache | None = None
        self.url_liveness_timeout_sec = float(url_liveness_timeout_sec)
        self.runner, self.gptr_runner, self.health_checker, self.url_verifier = runner, gptr_runner, health_checker, url_verifier
        self.on_error, self.on_log, self.state_path, self._lock, self._threads = on_error, on_log, self.priv / "DR_STATE.json", Lock(), []
        self._active_procs: dict[str, subprocess.Popen] = {}
        self._closing = False
        self._state = read_json_safe(self.state_path) or {"used": 0, "refunded": 0, "jobs": {}}

    def _remaining_for_job(self, job: dict) -> float:
        dl = job.get("deadline")
        if dl is None:
            return float(self.timeout_sec)
        return float(dl) - float(self.clock())

    def _pick_concrete_web_provider(self) -> str | None:
        if self.default_provider not in ("auto", "gpt_researcher") and self.default_provider in self.allowed_providers:
            return self.default_provider
        for p in self.allowed_providers:
            if p not in ("auto", "gpt_researcher"):
                return p
        return None

    def _persist_job_locked(self, jid: str, tdir: Path | None = None) -> dict:
        j = self._state["jobs"][jid]
        write_object(self.state_path, self._state)
        if tdir is not None:
            tdir.mkdir(mode=0o755, parents=True, exist_ok=True)
            atomic_text(tdir / "status.json", json.dumps(j, ensure_ascii=False, indent=2) + "\n", mode=0o644)
        return dict(j)

    def _run_subprocess(
        self,
        jid: str,
        cmd: list[str],
        *,
        timeout: float,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_code: str = "dr_timeout",
        timeout_msg: str = "DR timed out",
        timeout_accepted: bool = True,
    ) -> tuple[int, str, str]:
        if timeout <= 0:
            raise DeepResearchError(timeout_code, timeout_msg, http_status=504, accepted=timeout_accepted)
        with self._lock:
            if self._closing:
                raise DeepResearchError("dr_closed", "DR manager closing", http_status=503, accepted=False)
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=cwd, env=env, start_new_session=True)
            self._active_procs[jid] = proc
        try:
            try:
                out, err = proc.communicate(timeout=float(timeout))
                return int(proc.returncode), out, err
            except subprocess.TimeoutExpired:
                _terminate_process_group(proc, grace_sec=self.kill_grace_sec)
                raise DeepResearchError(timeout_code, timeout_msg, http_status=504, accepted=timeout_accepted) from None
        finally:
            _terminate_process_group(proc, grace_sec=self.kill_grace_sec)
            with self._lock:
                if self._active_procs.get(jid) is proc:
                    self._active_procs.pop(jid, None)

    def _check_gateway_health(self) -> tuple[bool, str]:
        if self.health_checker is not None:
            res = self.health_checker()
            return (bool(res[0]), str(res[1])) if isinstance(res, tuple) else (bool(res), "ok" if res else "health_check_failed")
        url = self.gateway_health_url
        if not url:
            return False, "missing_health_url"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(urllib.request.Request(url, method="GET"), timeout=self.health_timeout_sec) as resp:
                code = int(resp.status)
                raw = resp.read(16384).decode("utf-8", errors="replace").strip()
                if code != 200:
                    return False, f"http_{code}"
                if raw.startswith("{"):
                    with suppress(ValueError):
                        doc = json.loads(raw)
                        if isinstance(doc, dict) and (doc.get("ok") is False or str(doc.get("status") or "").lower() in ("error", "unhealthy", "down")):
                            return False, redact_text(str(doc.get("error") or doc.get("status") or "unhealthy"), max_len=80)
                return True, "ok"
        except urllib.error.HTTPError as exc:
            return False, f"http_{exc.code}"
        except Exception as exc:
            return False, redact_text(f"{type(exc).__name__}:{exc}", max_len=80)

    def _check_gptr_personal_quota(self, *, base_url: str, api_key: str | None = None) -> None:
        reserve = self.gptr_min_remaining_total_credits
        if reserve is None:
            return
        qc = self.quota_cache
        if qc is None:
            if not _is_personal_phanthy_base_url(base_url):
                return
            with self._lock:
                if self._lazy_quota_cache is None:
                    self._lazy_quota_cache = PhanthyQuotaCache(quota_url=self.gptr_quota_url, key=api_key, clock=self.clock)
                elif api_key and not self._lazy_quota_cache._key:
                    self._lazy_quota_cache._key = api_key
                qc = self._lazy_quota_cache
        allowed, reason, _snap = qc.should_use_personal(
            reserve_credits=reserve,
            reserve_explicit=True,
            hysteresis_credits=DEFAULT_PERSONAL_HYSTERESIS_CREDITS,
            route_key="gpt_researcher",
            has_backup=False,
        )
        if not allowed:
            raise DeepResearchError(
                "gptr_personal_quota_low",
                f"gpt_researcher blocked by personal quota reserve ({reason or 'below_reserve'})",
                http_status=503,
                accepted=False,
            )

    def _daily_update(self, day: str, delta_used: int = 0, delta_ref: int = 0) -> None:
        self.daily_ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with locked(self.daily_ledger_path.with_suffix(".lock")):
            doc = read_json_safe(self.daily_ledger_path, {}) or {}
            rec = doc.get(day) if isinstance(doc.get(day), dict) else {"used": 0, "refunded": 0}
            if delta_used > 0 and (int(rec.get("used", 0)) - int(rec.get("refunded", 0))) >= self.max_per_day:
                raise DeepResearchError("dr_daily_quota_exhausted", f"daily DR quota exhausted ({self.max_per_day}/day)", http_status=429)
            rec["used"], rec["refunded"] = int(rec.get("used", 0)) + delta_used, int(rec.get("refunded", 0)) + delta_ref
            doc[day] = rec
            write_object(self.daily_ledger_path, doc)

    def _resolve_submit_route(self, req_prov: str, *, now: float, conversation_url: str | None) -> tuple[str, str | None]:
        rem = (self.research_end - now) if self.research_end is not None else None
        gptr_allowed = "gpt_researcher" in self.allowed_providers
        if conversation_url and not self.allow_follow_up:
            raise DeepResearchError("follow_up_disabled", "follow-up not allowed", http_status=403)
        if req_prov == "gpt_researcher" or (req_prov == "auto" and self.default_provider == "gpt_researcher"):
            if not gptr_allowed:
                raise DeepResearchError("provider_not_allowed", "provider gpt_researcher not allowed", http_status=403)
            if conversation_url:
                raise DeepResearchError("follow_up_not_supported", "gpt_researcher does not support conversation_url follow-up", http_status=400)
            if rem is not None and rem < self.gptr_min_remaining_sec:
                raise DeepResearchError("dr_insufficient_time", f"remaining budget below gpt_researcher minimum ({int(self.gptr_min_remaining_sec)}s)", http_status=400)
            return "gpt_researcher", None
        if req_prov == "auto":
            web_prov = self._pick_concrete_web_provider()
            if gptr_allowed and not conversation_url:
                if web_prov is None:
                    if rem is not None and rem < self.gptr_min_remaining_sec:
                        raise DeepResearchError("dr_insufficient_time", f"remaining budget below gpt_researcher minimum ({int(self.gptr_min_remaining_sec)}s)", http_status=400)
                    return "gpt_researcher", None
                if rem is not None and rem < self.gptr_min_remaining_sec:
                    raise DeepResearchError("dr_insufficient_time", f"remaining budget below DR minimum ({int(self.gptr_min_remaining_sec)}s)", http_status=400)
                web_min = max(self.min_remaining_sec, self.auto_web_min_remaining_sec)
                if rem is not None and rem < web_min:
                    return "gpt_researcher", f"remaining_time_below_{int(web_min)}s"
                health_ok, h_reason = self._check_gateway_health()
                if not health_ok:
                    return "gpt_researcher", f"web_dr_health_failed:{h_reason}"
                return web_prov, None
            if web_prov is None:
                raise DeepResearchError("provider_not_allowed", "no concrete web DR provider in allowed_providers", http_status=403)
            if rem is not None and rem < self.min_remaining_sec:
                raise DeepResearchError("dr_insufficient_time", "remaining budget below DR minimum", http_status=400)
            return web_prov, None
        if req_prov not in self.allowed_providers:
            raise DeepResearchError("provider_not_allowed", f"provider {req_prov} not allowed", http_status=403)
        if rem is not None and rem < self.min_remaining_sec:
            raise DeepResearchError("dr_insufficient_time", "remaining budget below DR minimum", http_status=400)
        return req_prov, None

    def submit(self, topic: str, *, provider: str = "auto", conversation_url: str | None = None, keep_open: bool = False, model: str | None = None) -> dict:
        if not self.live:
            raise DeepResearchError("dr_disabled_in_replay", "DR disabled in replay", http_status=403)
        if not (clean := redact_text(str(topic or "").strip(), max_len=4000)):
            raise DeepResearchError("invalid_topic", "topic is required", http_status=400)
        req_prov = normalize_dr_provider(provider)
        now = self.clock()
        actual_prov, fallback_reason = self._resolve_submit_route(req_prov, now=now, conversation_url=conversation_url)
        deadline = (now + self.timeout_sec) if self.research_end is None else min(now + self.timeout_sec, self.research_end)
        with self._lock:
            if self._closing:
                raise DeepResearchError("dr_closed", "DR manager is closing", http_status=503)
            if sum(1 for j in self._state["jobs"].values() if j.get("status") in ("queued", "running")) >= self.max_concurrent:
                raise DeepResearchError("dr_concurrency_limit", "max concurrent DR jobs reached", http_status=429)
            if (self._state["used"] - self._state["refunded"]) >= self.max_per_run:
                raise DeepResearchError("dr_quota_exhausted", "per-run DR quota exhausted", http_status=429)
            self._daily_update(day := time.strftime("%Y-%m-%d", time.gmtime(now)), delta_used=1)
            jid = "dr-" + uuid4().hex[:10]
            self._state["used"] += 1
            self._state["jobs"][jid] = {
                "id": jid,
                "operation": "submit",
                "topic": clean,
                "provider": actual_prov,
                "requested_provider": req_prov,
                "actual_provider": actual_prov,
                "fallback_reason": fallback_reason,
                "remote_job_id": None,
                "web_accepted": False,
                "search_provider": None,
                "search_fallback_reason": None,
                "search_calls": None,
                "url_liveness": None,
                "conversation_url": conversation_url,
                "keep_open": bool(keep_open),
                "model": model,
                "status": "running",
                "created_at": utc_iso(now),
                "started_at": now,
                "deadline": deadline,
                "day": day,
                "consumes_quota": True,
                "report_path": None,
                "error": None,
                "refunded": False,
            }
            write_object(self.state_path, self._state)
        if fallback_reason and self.on_log:
            with suppress(Exception):
                self.on_log("DR_FALLBACK", f"{jid} requested={req_prov} actual={actual_prov} reason={fallback_reason}")
        self._threads.append(t := Thread(target=self._exec, args=(jid,), daemon=True))
        t.start()
        return {"ok": True, "job_id": jid, "status": "running", "provider": actual_prov, "requested_provider": req_prov, "actual_provider": actual_prov, "fallback_reason": fallback_reason}

    def _run_web_dr(self, jid: str, job: dict, tdir: Path) -> dict:
        actual_prov = job["actual_provider"]
        if actual_prov == "auto":
            raise DeepResearchError("invalid_dr_provider", "concrete web DR provider required before CLI invocation", http_status=400, accepted=False)
        if self.runner is not None:
            res = self.runner(job)
            return res if isinstance(res, dict) else {"report": str(res or "")}
        rem = self._remaining_for_job(job)
        if rem <= 0:
            raise DeepResearchError("dr_timeout", "DR job deadline reached", http_status=504, accepted=False)
        if job.get("operation") == "finish":
            cmd = [self.binary, "finish", "--provider", actual_prov, "--request-id", jid, "--wait", "--json"]
            job.get("conversation_url") and cmd.extend(["--conversation-url", str(job["conversation_url"])])
            rc, out, err = self._run_subprocess(jid, cmd, timeout=rem, timeout_code="dr_timeout", timeout_msg="DR finish timed out", timeout_accepted=True)
            if rc != 0:
                raise DeepResearchError("dr_infra_failed", redact_text(err or out, max_len=300), http_status=502, accepted=True)
            parsed = json.loads(out) if out.strip().startswith("{") else None
            return {"report": (parsed.get("report_markdown") if isinstance(parsed, dict) else None) or out, "conversation_url": (parsed.get("conversation_url") if isinstance(parsed, dict) else None) or job.get("conversation_url")}

        # Phase 1: submit without --wait so unaccepted submit failures are cleanly distinguished from post-acceptance wait failures.
        max_m = max(5, min(60, int(rem // 60) or 5))
        submit_cmd = [self.binary, "run", "--provider", actual_prov, "--request-id", jid, "--prompt", job["topic"], "--slug", jid, "--remote-dir", str(tdir), "--max-minutes", str(max_m), "--json"]
        if job.get("keep_open") or job.get("conversation_url"):
            submit_cmd.append("--keep-open")
        job.get("conversation_url") and submit_cmd.extend(["--conversation-url", str(job["conversation_url"])])
        job.get("model") and submit_cmd.extend(["--model", str(job["model"])])

        rc, out, err = self._run_subprocess(
            jid,
            submit_cmd,
            timeout=min(DEFAULT_WEB_SUBMIT_TIMEOUT_SEC, rem),
            timeout_code="dr_submission_uncertain",
            timeout_msg="web-research submit timed out; remote acceptance uncertain",
            timeout_accepted=True,
        )
        parsed = None
        if out.strip().startswith("{"):
            with suppress(ValueError):
                parsed = json.loads(out)
        if rc != 0:
            remote_id = (parsed.get("job_id") if isinstance(parsed, dict) else None)
            if remote_id:
                with self._lock:
                    self._state["jobs"][jid].update({"remote_job_id": str(remote_id), "web_accepted": True})
                    self._persist_job_locked(jid, tdir)
                raise DeepResearchError("dr_wait_failed", redact_text(err or out, max_len=300), http_status=502, accepted=True)
            raise DeepResearchError("dr_submit_rejected", redact_text(err or out, max_len=300), http_status=502, accepted=False)

        remote_id = str(parsed["job_id"]) if isinstance(parsed, dict) and parsed.get("job_id") else None
        if remote_id:
            with self._lock:
                self._state["jobs"][jid].update({"remote_job_id": remote_id, "web_accepted": True})
                self._persist_job_locked(jid, tdir)
            job["remote_job_id"], job["web_accepted"] = remote_id, True
            if str(parsed.get("status") or "").lower() != "done" and not parsed.get("report_markdown"):
                rem_wait = self._remaining_for_job(job)
                wait_cmd = [self.binary, "get", remote_id, "--wait", "--json"]
                rc2, out2, err2 = self._run_subprocess(
                    jid,
                    wait_cmd,
                    timeout=rem_wait,
                    timeout_code="dr_timeout",
                    timeout_msg=f"web-research wait timed out for remote job {remote_id}",
                    timeout_accepted=True,
                )
                if rc2 != 0:
                    raise DeepResearchError("dr_wait_failed", redact_text(err2 or out2, max_len=300), http_status=502, accepted=True)
                parsed = json.loads(out2) if out2.strip().startswith("{") else None
                out = out2
        return {"report": (parsed.get("report_markdown") if isinstance(parsed, dict) else None) or out, "conversation_url": (parsed.get("conversation_url") if isinstance(parsed, dict) else None) or job.get("conversation_url")}

    def _record_gptr_meta_locked(self, jid: str, meta: dict) -> None:
        if not isinstance(meta, dict):
            return
        j = self._state["jobs"][jid]
        for k in ("search_provider", "search_fallback_reason", "search_calls"):
            if meta.get(k) is not None:
                j[k] = meta[k]

    def _run_gpt_researcher(self, jid: str, job: dict, tdir: Path) -> dict:
        base_url = str(self.gptr_base_url or os.environ.get("RSI_GPTR_OPENAI_BASE_URL") or DEFAULT_GPTR_OPENAI_BASE_URL).strip()
        if self.gptr_runner is not None:
            if self.quota_cache is not None:
                self._check_gptr_personal_quota(base_url=base_url)
            rem = self._remaining_for_job(job)
            if rem <= 0:
                raise DeepResearchError("dr_timeout", "DR job deadline reached before gpt_researcher", http_status=504, accepted=False)
            res = self.gptr_runner(job)
            res = res if isinstance(res, dict) else {"report": str(res or "")}
            if not str(res.get("report") or "").strip():
                raise DeepResearchError("gptr_empty_report", "gpt_researcher produced empty report", http_status=502, accepted=False)
        else:
            py = Path(self.gptr_python or os.environ.get("RSI_GPTR_PYTHON") or DEFAULT_GPTR_PYTHON).expanduser()
            if not py.is_file() or not os.access(py, os.X_OK):
                raise DeepResearchError("gptr_runtime_missing", f"gpt_researcher python missing or not executable: {py}", http_status=502, accepted=False)
            model = str(job.get("model") or self.gptr_model or os.environ.get("RSI_GPTR_MODEL") or DEFAULT_GPTR_MODEL).strip()
            _validate_gptr_target(model, base_url, self.gptr_proxy)
            key_file = Path(self.gptr_api_key_file or os.environ.get("RSI_GPTR_API_KEY_FILE") or DEFAULT_GPTR_API_KEY_FILE).expanduser()
            api_key = _load_gptr_api_key(key_file)
            self._check_gptr_personal_quota(base_url=base_url, api_key=api_key)
            search_keys = _read_dotenv_vars(self.search_env_file, {"TAVILY_API_KEY", "SERPER_API_KEY"})
            tavily_key = search_keys.get("TAVILY_API_KEY") or str(os.environ.get("TAVILY_API_KEY") or "").strip()
            serper_key = search_keys.get("SERPER_API_KEY") or str(os.environ.get("SERPER_API_KEY") or "").strip()
            if not (tavily_key or serper_key):
                raise DeepResearchError("gptr_missing_search_key", "missing TAVILY_API_KEY and SERPER_API_KEY for gpt_researcher", http_status=502, accepted=False)
            rem = self._remaining_for_job(job)
            if rem <= 0:
                raise DeepResearchError("dr_timeout", "DR job deadline reached before gpt_researcher", http_status=504, accepted=False)
            work_priv = self.priv / jid
            work_priv.mkdir(parents=True, mode=0o700, exist_ok=True)
            topic_file, out_md, out_meta = work_priv / "topic.txt", work_priv / "report.md", work_priv / "meta.json"
            atomic_text(topic_file, job["topic"], mode=0o600)
            env = {k: os.environ[k] for k in ("HOME", "PATH", "LANG", "TZ", "SSL_CERT_FILE", "SSL_CERT_DIR") if k in os.environ}
            env.update({
                "OPENAI_API_KEY": api_key,
                "OPENAI_BASE_URL": base_url,
                "RSI_GPTR_MODEL": model,
                "CONTEXT_FILTER": "keyword",
                "HTTP_PROXY": self.gptr_proxy,
                "HTTPS_PROXY": self.gptr_proxy,
                "ALL_PROXY": self.gptr_proxy,
                "http_proxy": self.gptr_proxy,
                "https_proxy": self.gptr_proxy,
                "all_proxy": self.gptr_proxy,
                "NO_PROXY": DEFAULT_GPTR_NO_PROXY,
                "no_proxy": DEFAULT_GPTR_NO_PROXY,
            })
            if tavily_key:
                env["TAVILY_API_KEY"] = tavily_key
            if serper_key:
                env["SERPER_API_KEY"] = serper_key
            liveness_reserve = min(self.url_liveness_timeout_sec, rem * 0.2) if rem > 20.0 else 0.0
            sub_timeout = max(0.5, rem - liveness_reserve)
            cmd = [str(py), "-I", "-B", str(_GPTR_WORKER_SCRIPT), "--topic-file", str(topic_file), "--out-md", str(out_md), "--out-meta", str(out_meta)]
            try:
                rc, out, err = self._run_subprocess(
                    jid,
                    cmd,
                    timeout=sub_timeout,
                    cwd=str(work_priv),
                    env=env,
                    timeout_code="dr_timeout",
                    timeout_msg="gpt_researcher timed out",
                    timeout_accepted=False,
                )
            finally:
                if meta := read_json_safe(out_meta):
                    with self._lock:
                        self._record_gptr_meta_locked(jid, meta)
                        self._persist_job_locked(jid, tdir)
            meta = read_json_safe(out_meta, {}) or {}
            if rc != 0 or not out_md.is_file():
                detail = redact_text(_scrub_secrets(err or out or meta.get("error") or "", api_key, tavily_key, serper_key), max_len=300)
                raise DeepResearchError("dr_infra_failed", detail or f"gpt_researcher failed rc={rc}", http_status=502, accepted=False)
            report = _scrub_secrets(out_md.read_text(encoding="utf-8", errors="replace"), api_key, tavily_key, serper_key)
            if not report.strip():
                raise DeepResearchError("gptr_empty_report", "gpt_researcher produced empty report", http_status=502, accepted=False)
            res = {
                "report": report,
                "search_provider": meta.get("search_provider"),
                "search_fallback_reason": meta.get("search_fallback_reason"),
                "search_calls": meta.get("search_calls"),
            }
        report_text = str(res.get("report") or "")
        rem_liveness = self._remaining_for_job(job)
        liveness_budget = min(self.url_liveness_timeout_sec, max(0.0, rem_liveness))
        if self.url_verifier is not None:
            liveness = self.url_verifier(report_text)
        elif liveness_budget < 0.5:
            liveness = {"checked": 0, "live": 0, "anti_bot": 0, "dead_404": 0, "error": 0, "dead_404_urls": [], "elapsed_s": 0.0, "skipped_reason": "job_deadline_exhausted"}
        else:
            liveness = verify_report_urls(report_text, proxy=self.gptr_proxy, total_timeout_sec=liveness_budget, per_url_timeout_sec=min(DEFAULT_URL_PROBE_TIMEOUT_SEC, liveness_budget))
        report_text = _append_dead_url_note(report_text, liveness)
        res["report"] = report_text
        res["url_liveness"] = liveness
        return res

    def _exec(self, jid: str) -> None:
        with self._lock:
            job = dict(self._state["jobs"][jid])
        tdir = self.pub / jid
        tdir.mkdir(mode=0o755, parents=True, exist_ok=True)
        try:
            actual_prov = job.get("actual_provider") or job["provider"]
            fallback_reason = job.get("fallback_reason")
            if actual_prov == "gpt_researcher":
                res = self._run_gpt_researcher(jid, job, tdir)
            else:
                try:
                    res = self._run_web_dr(jid, job, tdir)
                except Exception as web_exc:
                    with self._lock:
                        web_accepted = bool(self._state["jobs"][jid].get("web_accepted")) or bool(getattr(web_exc, "accepted", False))
                    rem_job = self._remaining_for_job(job)
                    can_fb = (
                        not web_accepted
                        and job.get("operation") != "finish"
                        and job.get("requested_provider") == "auto"
                        and "gpt_researcher" in self.allowed_providers
                        and not job.get("conversation_url")
                        and rem_job > 0
                        and (self.research_end is None or (self.research_end - self.clock()) >= self.gptr_min_remaining_sec)
                    )
                    if not can_fb:
                        raise
                    err_tag = getattr(web_exc, "error_code", None) or type(web_exc).__name__
                    fallback_reason = f"web_dr_submit_failed:{err_tag}"
                    actual_prov = "gpt_researcher"
                    job["actual_provider"] = job["provider"] = actual_prov
                    job["fallback_reason"] = fallback_reason
                    # Persist switched provider & fallback reason BEFORE running GPTR so subsequent GPTR failures retain it.
                    with self._lock:
                        self._state["jobs"][jid].update({
                            "provider": actual_prov,
                            "actual_provider": actual_prov,
                            "fallback_reason": fallback_reason,
                        })
                        self._persist_job_locked(jid, tdir)
                    if self.on_log:
                        with suppress(Exception):
                            self.on_log("DR_FALLBACK", f"{jid} requested=auto actual=gpt_researcher reason={fallback_reason}")
                    res = self._run_gpt_researcher(jid, job, tdir)
            if actual_prov == "gpt_researcher":
                atomic_text(rp := tdir / f"{jid}.md", str(res.get("report") if isinstance(res, dict) else res or ""), mode=0o644)
                mds = [rp]
            else:
                mds = sorted(tdir.glob("*.md"))
                if not mds:
                    atomic_text(rp := tdir / f"{jid}.md", str(res.get("report") if isinstance(res, dict) else res or ""), mode=0o644)
                    mds = [rp]
            cpath = f"/inputs/gen2/dr/{jid}/{mds[0].name}"
            with self._lock:
                j = self._state["jobs"][jid]
                j.update({
                    "status": "done",
                    "provider": actual_prov,
                    "actual_provider": actual_prov,
                    "fallback_reason": fallback_reason,
                    "report_path": cpath,
                    "report_paths": {actual_prov: cpath},
                    "succeeded_providers": [actual_prov],
                    "providers": {actual_prov: {"status": "done", "report_path": cpath}},
                    "finished_at": utc_iso(self.clock()),
                    **({"conversation_url": res["conversation_url"]} if isinstance(res, dict) and res.get("conversation_url") else {}),
                    **({"search_provider": res["search_provider"]} if isinstance(res, dict) and res.get("search_provider") is not None else {}),
                    **({"search_fallback_reason": res["search_fallback_reason"]} if isinstance(res, dict) and res.get("search_fallback_reason") is not None else {}),
                    **({"search_calls": res["search_calls"]} if isinstance(res, dict) and res.get("search_calls") is not None else {}),
                    **({"url_liveness": res["url_liveness"]} if isinstance(res, dict) and res.get("url_liveness") is not None else {}),
                })
                self._persist_job_locked(jid, tdir)
        except Exception as exc:
            infra = isinstance(exc, DeepResearchError) and exc.http_status >= 500
            exc_accepted = bool(getattr(exc, "accepted", False))
            refund_day = None
            with self._lock:
                j = self._state["jobs"][jid]
                accepted = bool(j.get("web_accepted")) or exc_accepted
                j.update({
                    "status": "infra_failed" if infra else "failed",
                    "web_accepted": accepted,
                    "error": redact_text(str(exc), max_len=400),
                    "finished_at": utc_iso(self.clock()),
                })
                if infra and not accepted and j.get("consumes_quota") and not j.get("refunded"):
                    j["refunded"], self._state["refunded"], refund_day = True, self._state["refunded"] + 1, j.get("day")
                self._persist_job_locked(jid, tdir)
            refund_day and self._daily_update(refund_day, delta_ref=1)

    def finish(self, job_id_or_url: str, *, provider: str = "auto", model: str | None = None) -> dict:
        if not self.live:
            raise DeepResearchError("dr_disabled_in_replay", "DR disabled in replay", http_status=403)
        if not (key := str(job_id_or_url or "").strip()):
            raise DeepResearchError("invalid_job", "job_id_or_url required", http_status=400)
        with self._lock:
            if key in self._state["jobs"]:
                return {"ok": True, **self._state["jobs"][key]}
        req_prov = normalize_dr_provider(provider)
        prov = self._pick_concrete_web_provider() if req_prov == "auto" else req_prov
        if prov is None or prov not in self.allowed_providers:
            raise DeepResearchError("provider_not_allowed", f"provider {prov or req_prov} not allowed", http_status=403)
        if prov == "gpt_researcher":
            raise DeepResearchError("follow_up_not_supported", "gpt_researcher does not support finish by URL", http_status=400)
        now, jid = self.clock(), "dr-fin-" + uuid4().hex[:8]
        deadline = (now + self.timeout_sec) if self.research_end is None else min(now + self.timeout_sec, self.research_end)
        with self._lock:
            self._state["jobs"][jid] = {"id": jid, "operation": "finish", "topic": "", "provider": prov, "requested_provider": req_prov, "actual_provider": prov, "fallback_reason": None, "remote_job_id": None, "web_accepted": True, "conversation_url": key, "keep_open": False, "model": model, "status": "running", "created_at": utc_iso(now), "started_at": now, "deadline": deadline, "consumes_quota": False, "report_path": None, "error": None, "refunded": False}
            write_object(self.state_path, self._state)
        self._threads.append(t := Thread(target=self._exec, args=(jid,), daemon=True))
        t.start()
        return {"ok": True, "job_id": jid, "operation": "finish", "consumes_quota": False, "status": "running", "provider": prov}

    def status(self, job_id: str) -> dict:
        jid = identifier(str(job_id or ""), "job_id")
        with self._lock:
            if not (job := self._state["jobs"].get(jid)):
                raise DeepResearchError("dr_not_found", f"unknown DR job: {jid}", http_status=404)
        return {"ok": job.get("status") not in ("failed", "infra_failed"), **job}

    def list_jobs(self) -> dict:
        with self._lock:
            jobs, used, ref = list(self._state["jobs"].values()), self._state["used"], self._state["refunded"]
        rem = max(0, self.max_per_run - (used - ref))
        return {"ok": True, "jobs": jobs, "used": used, "refunded": ref, "remaining": rem, "quota": {"run_limit": self.max_per_run, "used": used, "refunded": ref, "remaining": rem, "daily_limit": self.max_per_day}}

    def wait_all(self, timeout=None) -> list[dict]:
        for t in list(self._threads):
            t.join(timeout=timeout)
        return self.list_jobs()["jobs"]

    def close(self) -> None:
        with self._lock:
            self._closing = True
            procs = list(self._active_procs.values())
        for proc in procs:
            _terminate_process_group(proc, grace_sec=self.kill_grace_sec)
        self.wait_all(timeout=max(1.0, self.kill_grace_sec + 1.0))
