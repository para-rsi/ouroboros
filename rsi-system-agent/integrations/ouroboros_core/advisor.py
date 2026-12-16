"""Host-side read-only heterogeneous advisor & red-team runner (Pi Ultra primary + AGY fallback).

Serves both Solver (via Host Unix socket `rsi advisor`) and U-RSI (via Python/CLI on host).
Strictly host-only: credentials never enter containers, never log secret fields, never downgrade
to lower-tier same-family models, and enforce zero-restart auto-recovery when Pi Ultra re-logs in.
"""
from __future__ import annotations

import argparse
from contextlib import suppress
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import urllib.parse

from ._host import locked, read_json_safe, redact_text, utc_iso, write_object
from .boundary import resolve_pi_runtime
from .model_budget import RelayError, SharedCallBudget
from .quota_routing import DEFAULT_PERSONAL_HYSTERESIS_CREDITS

DEFAULT_ADVISOR_PROXY_URL = "http://127.0.0.1:17891"
DEFAULT_AGY_BIN = Path("/home/zengzhitao/.local/bin/agy")
DEFAULT_PI_ULTRA_STATE_PATH = Path("~/.local/state/rsi-pi-ultra-auth-state.json")
DEFAULT_PHANTHY_ORIGIN = "http://127.0.0.1:8789"
DEFAULT_PHANTHY_KEY_FILE = Path("~/.config/phanthy-local-api/api-key")
PI_ULTRA_PROVIDER = "google-ai-ultra"
PI_ULTRA_WINDOW_DAYS = 7.0
PI_ULTRA_WARN_AFTER_DAYS = 6.0
DEFAULT_STATUS_CACHE_TTL_SEC = 60.0
DEFAULT_PROBE_TIMEOUT_SEC = 15.0
DEFAULT_ADVISOR_MAX_CALLS = 10
MAX_ADVISOR_CALLS_CAP = 30
DEFAULT_ADVISOR_MAX_CONCURRENT = 2
MIN_ADVISOR_TIMEOUT_SEC = 15
MAX_ADVISOR_TIMEOUT_SEC = 900
DEFAULT_ADVISOR_TIMEOUT_SEC = 240
ADVISOR_SOCKET_MARGIN_SEC = 60.0
READ_ONLY_PI_TOOLS = "read,grep,find,ls"

MODEL_GEMINI_4_NEON = "gemini-4-neon"
MODEL_CLAUDE_OPUS_5_5 = "claude-opus-5-5"
MODEL_CLAUDE_FABLE_5_2 = "claude-fable-5-2"
MODEL_KIMI_K3_1_PRO = "kimi-k3.1-pro"

ALLOWED_FRONTIER_MODELS = (
    MODEL_GEMINI_4_NEON,
    MODEL_CLAUDE_OPUS_5_5,
    MODEL_CLAUDE_FABLE_5_2,
    MODEL_KIMI_K3_1_PRO,
)
DEFAULT_ADVISOR_MODEL = MODEL_GEMINI_4_NEON

_MODEL_ALIASES = {
    "gemini": MODEL_GEMINI_4_NEON,
    "gemini-4": MODEL_GEMINI_4_NEON,
    "gemini-4-neon": MODEL_GEMINI_4_NEON,
    "gemini-4-neon-high": MODEL_GEMINI_4_NEON,
    "gemini-4-neon-low": MODEL_GEMINI_4_NEON,
    "claude": MODEL_CLAUDE_OPUS_5_5,
    "opus": MODEL_CLAUDE_OPUS_5_5,
    "opus-5.5": MODEL_CLAUDE_OPUS_5_5,
    "claude-opus-5-5": MODEL_CLAUDE_OPUS_5_5,
    "claude-opus-5-5-high": MODEL_CLAUDE_OPUS_5_5,
    "fable": MODEL_CLAUDE_FABLE_5_2,
    "fable-5.2": MODEL_CLAUDE_FABLE_5_2,
    "claude-fable-5-2": MODEL_CLAUDE_FABLE_5_2,
    "kimi": MODEL_KIMI_K3_1_PRO,
    "kimi-k3.1-pro": MODEL_KIMI_K3_1_PRO,
    "kimi-k3-1-pro": MODEL_KIMI_K3_1_PRO,
}

_FORBIDDEN_DOWNGRADE_RE = re.compile(
    r"(?:sonnet|deepseek|flash|haiku|(?<![a-z0-9])(?:mini|nano|lite)(?![a-z0-9]))",
    re.IGNORECASE,
)
_AGY_DIRECT_RE = re.compile(r"(?:antigravity|\bagy\b|agy[-_/]|[-_/]agy)", re.IGNORECASE)
_MONTHLY_QUOTA_EXHAUSTED_RE = re.compile(
    r"(?:monthly[_\s-]?(?:quota|allowance|limit)[_\s-]?(?:exceeded|exhausted|reached)|"
    r"(?:quota|allowance)[_\s-]?(?:exhausted|exceeded|depleted)|"
    r"insufficient[_\s-]?(?:quota|credits|allowance)|"
    r"out[_\s-]+of[_\s-]+(?:quota|credits|allowance)|"
    r"billing[_\s-]?(?:hard[_\s-]?)?limit|\b402\b)",
    re.IGNORECASE,
)
_TRANSIENT_RATE_LIMIT_RE = re.compile(
    r"(?:rate[_\s-]?limit|too\s+many\s+requests|requests?\s+per\s+minute|tokens?\s+per\s+minute|"
    r"\brpm\b|\btpm\b|retry[_\s-]?after|try\s+again\s+in|\b429\b)",
    re.IGNORECASE,
)
_AUTH_EXPIRED_RE = re.compile(
    r"(?:invalid_grant|unauthorized_client|not_ready|credentials_not_configured|"
    r"sign[\s-]*in\s+again|re-?login|(?:token|auth(?:entication)?|session|oauth)[_\s-]*(?:expired|invalid|failed)|"
    r"unauthenticated|invalid[_\s-]*(?:token|credentials)|\b401\b|\b403\b)",
    re.IGNORECASE,
)
_HTTP_STATUS_RE = re.compile(r"\b(?:http[\s/:_-]*)?(401|402|403|408|429|500|502|503|504|529)\b", re.IGNORECASE)
_GEMINI_AGY_FALLBACK_REASONS = frozenset({"pi_ultra_auth_expired", "pi_ultra_quota_exhausted"})
_ALLOWED_THINKING = ("low", "medium", "high")


def advisor_total_budget_sec(timeout_sec: int | float | None, *, default: int = DEFAULT_ADVISOR_TIMEOUT_SEC) -> int:
    raw = default if timeout_sec is None else int(timeout_sec)
    return max(MIN_ADVISOR_TIMEOUT_SEC, min(MAX_ADVISOR_TIMEOUT_SEC, raw))


def advisor_socket_timeout_sec(timeout_sec: int | float | None, *, default: int = DEFAULT_ADVISOR_TIMEOUT_SEC) -> float:
    return float(advisor_total_budget_sec(timeout_sec, default=default)) + ADVISOR_SOCKET_MARGIN_SEC


class AdvisorError(RuntimeError):
    def __init__(self, error_code: str, message: str, *, http_status: int = 400, retryable: bool = False):
        super().__init__(message)
        self.error_code = str(error_code)
        self.message = str(message)
        self.http_status = int(http_status)
        self.retryable = bool(retryable)


def resolve_pi_bin(pi_bin: Path | str | None = None) -> Path:
    if pi_bin is not None:
        return Path(pi_bin).expanduser()
    return resolve_pi_runtime() / "bin" / "pi"


def resolve_agy_bin(agy_bin: Path | str | None = None) -> Path:
    if agy_bin is not None:
        return Path(agy_bin).expanduser()
    raw = (os.environ.get("RSI_AGY_BIN") or "").strip()
    return Path(raw).expanduser() if raw else DEFAULT_AGY_BIN


def resolve_pi_auth_path(auth_path: Path | str | None = None) -> Path:
    if auth_path is not None:
        return Path(auth_path).expanduser()
    agent_dir = (os.environ.get("PI_CODING_AGENT_DIR") or "").strip()
    if agent_dir:
        return Path(agent_dir).expanduser() / "auth.json"
    return Path("~/.pi/agent/auth.json").expanduser()


def resolve_advisor_proxy_url(proxy_url: str | None = None) -> str:
    raw = str(proxy_url if proxy_url is not None else (os.environ.get("RSI_ADVISOR_PROXY_URL") or DEFAULT_ADVISOR_PROXY_URL)).strip()
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.port is None:
        raise AdvisorError("invalid_advisor_proxy", f"invalid advisor proxy URL: {raw!r}", http_status=400)
    if parsed.port in (17890, 17910):
        raise AdvisorError(
            "forbidden_advisor_proxy_port",
            f"advisor proxy port {parsed.port} is forbidden (use 17891; never 17890 or 17910)",
            http_status=400,
        )
    return f"{parsed.scheme}://{parsed.hostname}:{parsed.port}"


def relogin_command_for(pi_bin: Path | str | None = None) -> str:
    return f"{resolve_pi_bin(pi_bin)} auth login {PI_ULTRA_PROVIDER} --no-browser"


def validate_advisor_model(model: str | None) -> str:
    raw = str(model or DEFAULT_ADVISOR_MODEL).strip()
    if not raw:
        return DEFAULT_ADVISOR_MODEL
    if _AGY_DIRECT_RE.search(raw):
        raise AdvisorError(
            "advisor_agy_primary_forbidden",
            f"AGY is fallback-only and cannot be requested directly as primary advisor model: {raw!r}",
            http_status=400,
        )
    if _FORBIDDEN_DOWNGRADE_RE.search(raw):
        raise AdvisorError(
            "advisor_downgrade_forbidden",
            f"same-family lower-tier model forbidden in heterogeneous advisor chain: {raw!r}",
            http_status=400,
        )
    canon = _MODEL_ALIASES.get(raw.lower(), raw)
    if canon not in ALLOWED_FRONTIER_MODELS:
        raise AdvisorError(
            "advisor_model_not_allowed",
            f"model {raw!r} not in frontier advisor allowlist {ALLOWED_FRONTIER_MODELS}",
            http_status=400,
        )
    return canon


def _normalize_thinking(thinking: str | None) -> str:
    val = str(thinking or "high").strip().lower()
    if val not in _ALLOWED_THINKING:
        raise AdvisorError("invalid_thinking", f"thinking must be one of {_ALLOWED_THINKING}, got {thinking!r}")
    return val


def _agy_model_for(canon_model: str, thinking: str) -> str:
    if canon_model == MODEL_GEMINI_4_NEON:
        tier = "low" if thinking == "low" else "high"
        return f"gemini-4-neon-{tier}"
    if canon_model in (MODEL_CLAUDE_OPUS_5_5, MODEL_CLAUDE_FABLE_5_2):
        return "claude-opus-5-5-high"
    raise AdvisorError("advisor_fallback_unavailable", f"no AGY fallback for {canon_model!r}", http_status=503)


def _file_sig(path: Path) -> tuple[int, int, int] | None:
    try:
        st = path.stat()
        return (int(st.st_mtime_ns), int(st.st_size), int(st.st_ino))
    except OSError:
        return None


def extract_dpop_public_fingerprint(auth_path: Path | str | None = None) -> tuple[str | None, tuple[int, int, int] | None]:
    """Compute sha256 of ONLY the public EC coordinates (x, y) of google-ai-ultra.dpopKey.

    Never reads, hashes, copies, or logs private scalar `d`, `access`, `refresh`, or `dpopNonce`.
    """
    p = resolve_pi_auth_path(auth_path)
    sig = _file_sig(p)
    if sig is None:
        return None, None
    doc = read_json_safe(p)
    if not isinstance(doc, dict):
        return None, sig
    entry = doc.get(PI_ULTRA_PROVIDER)
    if not isinstance(entry, dict):
        return None, sig
    dpop = entry.get("dpopKey")
    if not isinstance(dpop, dict):
        return None, sig
    x = dpop.get("x")
    y = dpop.get("y")
    if not isinstance(x, str) or not x.strip() or not isinstance(y, str) or not y.strip():
        return None, sig
    fp = sha256(f"{x.strip()}:{y.strip()}".encode("utf-8")).hexdigest()
    return fp, sig


def _proxy_env(proxy_url: str, *, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["http_proxy"] = proxy_url
    env["https_proxy"] = proxy_url
    env["HTTP_PROXY"] = proxy_url
    env["HTTPS_PROXY"] = proxy_url
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    if extra:
        env.update(extra)
    return env


def _direct_local_env(*, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(k, None)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    if extra:
        env.update(extra)
    return env


def _default_pi_auth_probe(
    pi_bin: Path,
    *,
    proxy_url: str,
    auth_path: Path,
    timeout_sec: float = DEFAULT_PROBE_TIMEOUT_SEC,
) -> tuple[int, dict[str, Any]]:
    extra = {"PI_CODING_AGENT_DIR": str(auth_path.parent)} if auth_path.parent.name else None
    cmd = [str(pi_bin), "auth", "check", "--provider", PI_ULTRA_PROVIDER, "--json"]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=_proxy_env(proxy_url, extra=extra),
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return 124, {
            "status": "probe_timeout",
            "provider": PI_ULTRA_PROVIDER,
            "reason": f"probe_timeout_{int(timeout_sec)}s",
            "probe_transient": True,
        }
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, {
            "status": "probe_error",
            "provider": PI_ULTRA_PROVIDER,
            "reason": redact_text(type(exc).__name__, max_len=160),
            "probe_transient": True,
        }
    parsed: dict[str, Any] = {}
    for line in reversed((proc.stdout or "").splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            with suppress(ValueError):
                obj = json.loads(line)
                if isinstance(obj, dict):
                    parsed = obj
                    break
    if not parsed:
        parsed = {
            "status": "ready" if proc.returncode == 0 else "not_ready",
            "provider": PI_ULTRA_PROVIDER,
            "reason": redact_text((proc.stderr or proc.stdout or "").strip(), max_len=160) or ("ok" if proc.returncode == 0 else f"exit_{proc.returncode}"),
        }
    return int(proc.returncode), parsed


def _write_state_0600(path: Path, doc: dict[str, Any]) -> None:
    write_object(path, doc, mode=0o600)
    with suppress(OSError):
        os.chmod(path, 0o600)


class PiUltraAuthTracker:
    """Singleflight 60s-cached tracker for Pi Google AI Ultra 7-day OAuth age via public dpopKey (x, y) sha256."""

    def __init__(
        self,
        *,
        auth_path: Path | str | None = None,
        state_path: Path | str | None = None,
        pi_bin: Path | str | None = None,
        proxy_url: str | None = None,
        ttl_sec: float = DEFAULT_STATUS_CACHE_TTL_SEC,
        timeout_sec: float = DEFAULT_PROBE_TIMEOUT_SEC,
        probe_fn: Callable[[], tuple[int, dict[str, Any]]] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.auth_path = resolve_pi_auth_path(auth_path)
        self.state_path = Path(state_path).expanduser() if state_path is not None else DEFAULT_PI_ULTRA_STATE_PATH.expanduser()
        self.pi_bin = resolve_pi_bin(pi_bin)
        self.proxy_url = resolve_advisor_proxy_url(proxy_url)
        self.ttl_sec = max(1.0, float(ttl_sec))
        self.timeout_sec = max(0.5, float(timeout_sec))
        self._probe_fn = probe_fn
        self._clock = clock
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._inflight = False
        self._cached: dict[str, Any] | None = None
        self._cached_at = 0.0
        self._cached_auth_sig: tuple[int, int, int] | None = None
        self._cached_state_sig: tuple[int, int, int] | None = None

    def _run_probe(self) -> tuple[int, dict[str, Any]]:
        if self._probe_fn is not None:
            return self._probe_fn()
        return _default_pi_auth_probe(
            self.pi_bin,
            proxy_url=self.proxy_url,
            auth_path=self.auth_path,
            timeout_sec=self.timeout_sec,
        )

    def _read_state_unlocked(self) -> dict[str, Any]:
        doc = read_json_safe(self.state_path)
        return dict(doc) if isinstance(doc, dict) else {}

    def _lock_path(self) -> Path:
        return self.state_path.with_suffix(self.state_path.suffix + ".lock")

    def _cache_valid_unlocked(
        self,
        now: float,
        auth_sig: tuple[int, int, int] | None,
        state_sig: tuple[int, int, int] | None,
    ) -> bool:
        if (
            self._cached is None
            or (now - self._cached_at) >= self.ttl_sec
            or auth_sig != self._cached_auth_sig
            or state_sig != self._cached_state_sig
        ):
            return False
        first = self._cached.get("first_seen_at")
        if isinstance(first, (int, float)):
            raw_elapsed = max(0.0, (now - float(first)) / 86400.0)
            st = str(self._cached.get("state") or "")
            if raw_elapsed >= PI_ULTRA_WINDOW_DAYS and st != "expired":
                return False
            if raw_elapsed >= PI_ULTRA_WARN_AFTER_DAYS and st == "ok":
                return False
        return True

    def check(self, *, force_refresh: bool = False) -> dict[str, Any]:
        now = float(self._clock())
        cur_auth_sig = _file_sig(self.auth_path)
        cur_state_sig = _file_sig(self.state_path)
        with self._cond:
            if not force_refresh and self._cache_valid_unlocked(now, cur_auth_sig, cur_state_sig):
                return {**self._cached, "cached": True, "age_sec": round(max(0.0, now - self._cached_at), 1)}
            while self._inflight:
                self._cond.wait(timeout=self.timeout_sec + 1.0)
                now = float(self._clock())
                cur_auth_sig = _file_sig(self.auth_path)
                cur_state_sig = _file_sig(self.state_path)
                if not force_refresh and self._cache_valid_unlocked(now, cur_auth_sig, cur_state_sig):
                    return {**self._cached, "cached": True, "age_sec": round(max(0.0, now - self._cached_at), 1)}
            self._inflight = True

        fetched_at = float(self._clock())
        try:
            fp, auth_sig = extract_dpop_public_fingerprint(self.auth_path)
            rc, payload = self._run_probe()
            check_status = str(payload.get("status") or ("ready" if rc == 0 else "not_ready")).strip().lower()
            check_reason = str(payload.get("reason") or "").strip() or None
            probe_ready = (rc == 0) and (check_status == "ready")
            is_probe_transient = bool(payload.get("probe_transient")) or check_status in ("probe_timeout", "probe_error", "timeout", "error") or rc == 124

            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            with locked(self._lock_path()):
                state = self._read_state_unlocked()
                prev_fp = state.get("dpop_pub_fingerprint") if isinstance(state.get("dpop_pub_fingerprint"), str) else None
                prev_first = state.get("first_seen_at")
                relogged_in = False

                if fp is not None:
                    if fp != prev_fp or not isinstance(prev_first, (int, float)):
                        first_seen_at: float | None = round(fetched_at, 3)
                        relogged_in = bool(prev_fp is not None or state.get("active_fallback_alert"))
                    else:
                        first_seen_at = float(prev_first)
                elif probe_ready:
                    # Ready even if auth.json wasn't present in standard path (e.g. test mock)
                    first_seen_at = float(prev_first) if isinstance(prev_first, (int, float)) else round(fetched_at, 3)
                elif is_probe_transient:
                    first_seen_at = float(prev_first) if isinstance(prev_first, (int, float)) else None
                else:
                    first_seen_at = None

                raw_elapsed_days: float | None = None
                elapsed_days: float | None = None
                remaining_days: float | None = None
                if first_seen_at is not None:
                    raw_elapsed_days = max(0.0, (fetched_at - first_seen_at) / 86400.0)
                    elapsed_days = round(raw_elapsed_days, 3)
                    remaining_days = round(max(0.0, PI_ULTRA_WINDOW_DAYS - raw_elapsed_days), 3)

                prev_confirmed_valid = bool(
                    fp is not None
                    and fp == prev_fp
                    and state.get("ready") is True
                    and str(state.get("state") or "") in ("ok", "expiring_soon")
                )
                probe_stale = False

                if raw_elapsed_days is not None and raw_elapsed_days >= PI_ULTRA_WINDOW_DAYS:
                    auth_state = "expired"
                    ready = False
                    remaining_days = 0.0
                    probe_stale = bool(is_probe_transient)
                    if probe_ready or not check_reason:
                        check_reason = "hard_7d_window_expired"
                elif probe_ready:
                    ready = True
                    auth_state = (
                        "expiring_soon"
                        if (raw_elapsed_days is not None and raw_elapsed_days >= PI_ULTRA_WARN_AFTER_DAYS)
                        else "ok"
                    )
                elif is_probe_transient:
                    probe_stale = True
                    if prev_confirmed_valid:
                        ready = True
                        auth_state = (
                            "expiring_soon"
                            if (raw_elapsed_days is not None and raw_elapsed_days >= PI_ULTRA_WARN_AFTER_DAYS)
                            else "ok"
                        )
                    else:
                        ready = False
                        auth_state = "probe_error"
                else:
                    ready = False
                    auth_state = "expired_or_unlinked"
                    if remaining_days is not None:
                        remaining_days = 0.0

                active_alert = state.get("active_fallback_alert") if isinstance(state.get("active_fallback_alert"), dict) else None
                # Only a genuine new dpopKey (x, y) login with confirmed ready auth clears active fallback alerts during passive probes.
                # Same-key passive probes MUST NOT clear inference-confirmed pi_ultra_auth_* alerts; record_pi_ultra_success() handles real inference recovery.
                if ready and probe_ready and relogged_in and active_alert is not None:
                    active_alert = None
                    state["last_recovered_at"] = round(fetched_at, 3)
                    state["last_recovered_at_iso"] = utc_iso(fetched_at)

                events = state.get("fallback_events") if isinstance(state.get("fallback_events"), list) else []
                new_state = {
                    "schema": "rsi-pi-ultra-auth-state/v1",
                    "provider": PI_ULTRA_PROVIDER,
                    "dpop_pub_fingerprint": fp,
                    "first_seen_at": first_seen_at,
                    "first_seen_at_iso": utc_iso(first_seen_at) if first_seen_at is not None else None,
                    "last_check_at": round(fetched_at, 3),
                    "last_check_at_iso": utc_iso(fetched_at),
                    "last_check_status": check_status,
                    "last_check_reason": check_reason,
                    "probe_stale": probe_stale,
                    "last_probe_error": check_reason if is_probe_transient else None,
                    "state": auth_state,
                    "ready": ready,
                    "elapsed_days": elapsed_days,
                    "remaining_days": remaining_days,
                    "window_days": PI_ULTRA_WINDOW_DAYS,
                    "warn_after_days": PI_ULTRA_WARN_AFTER_DAYS,
                    "relogin_command": relogin_command_for(self.pi_bin),
                    "active_fallback_alert": active_alert,
                    "last_recovered_at": state.get("last_recovered_at"),
                    "last_recovered_at_iso": state.get("last_recovered_at_iso"),
                    "last_pi_ultra_success_at": state.get("last_pi_ultra_success_at"),
                    "fallback_events": events[-20:],
                }
                _write_state_0600(self.state_path, new_state)
                after_state_sig = _file_sig(self.state_path)

            snap = {
                "ok": True,
                **{k: new_state[k] for k in (
                    "provider",
                    "state",
                    "ready",
                    "dpop_pub_fingerprint",
                    "first_seen_at",
                    "first_seen_at_iso",
                    "elapsed_days",
                    "remaining_days",
                    "window_days",
                    "warn_after_days",
                    "relogin_command",
                    "active_fallback_alert",
                    "last_recovered_at_iso",
                    "last_pi_ultra_success_at",
                    "probe_stale",
                    "last_probe_error",
                )},
                "check_status": check_status,
                "check_reason": check_reason,
                "fallback_active": bool(active_alert),
                "recent_fallback_count": len(new_state["fallback_events"]),
                "fetched_at": round(fetched_at, 3),
            }
        finally:
            with self._cond:
                if "snap" in locals():
                    self._cached = dict(snap)
                    self._cached_at = fetched_at
                    self._cached_auth_sig = auth_sig
                    self._cached_state_sig = after_state_sig
                self._inflight = False
                self._cond.notify_all()
        return {**snap, "cached": False, "age_sec": 0.0}

    get_snapshot = check

    def refresh_snapshot_from_disk(self, base_snap: dict[str, Any] | None) -> dict[str, Any] | None:
        if not isinstance(base_snap, dict):
            return base_snap
        state = read_json_safe(self.state_path)
        if not isinstance(state, dict):
            return dict(base_snap)
        out = dict(base_snap)
        alert = state.get("active_fallback_alert") if isinstance(state.get("active_fallback_alert"), dict) else None
        events = state.get("fallback_events") if isinstance(state.get("fallback_events"), list) else []
        out["active_fallback_alert"] = alert
        out["fallback_active"] = bool(alert)
        out["recent_fallback_count"] = len(events)
        out["last_recovered_at_iso"] = state.get("last_recovered_at_iso")
        out["last_pi_ultra_success_at"] = state.get("last_pi_ultra_success_at")
        if isinstance(state.get("state"), str):
            out["state"] = state["state"]
        if isinstance(state.get("ready"), bool):
            out["ready"] = state["ready"]
        return out

    def record_fallback_alert(
        self,
        *,
        reason: str,
        detail: str = "",
        run_id: str | None = None,
        caller: str = "solver",
        requested_model: str = MODEL_GEMINI_4_NEON,
        fallback_model: str = "gemini-4-neon-high",
        fallback_channel: str = "agy_fallback",
    ) -> dict[str, Any]:
        now = float(self._clock())
        ev = {
            "ts": round(now, 3),
            "ts_iso": utc_iso(now),
            "run_id": str(run_id or "").strip() or None,
            "caller": str(caller or "solver").strip(),
            "requested_model": requested_model,
            "fallback_model": fallback_model,
            "fallback_channel": fallback_channel,
            "reason": str(reason or "pi_ultra_unavailable").strip(),
            "detail": redact_text(str(detail or ""), max_len=240) or None,
            "relogin_command": relogin_command_for(self.pi_bin),
            "active": True,
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with locked(self._lock_path()):
            state = self._read_state_unlocked()
            events = list(state.get("fallback_events") or []) if isinstance(state.get("fallback_events"), list) else []
            events.append(ev)
            state["schema"] = "rsi-pi-ultra-auth-state/v1"
            state["provider"] = PI_ULTRA_PROVIDER
            state["relogin_command"] = relogin_command_for(self.pi_bin)
            state["active_fallback_alert"] = ev
            state["fallback_events"] = events[-20:]
            _write_state_0600(self.state_path, state)
        with self._lock:
            self._cached = None
        return ev

    def record_pi_ultra_success(self) -> None:
        now = float(self._clock())
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with locked(self._lock_path()):
            state = self._read_state_unlocked()
            had_alert = isinstance(state.get("active_fallback_alert"), dict)
            state["schema"] = "rsi-pi-ultra-auth-state/v1"
            state["provider"] = PI_ULTRA_PROVIDER
            state["last_pi_ultra_success_at"] = round(now, 3)
            state["last_pi_ultra_success_at_iso"] = utc_iso(now)
            if had_alert:
                state["active_fallback_alert"] = None
                state["last_recovered_at"] = round(now, 3)
                state["last_recovered_at_iso"] = utc_iso(now)
            _write_state_0600(self.state_path, state)
        with self._lock:
            self._cached = None


def _extract_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            str(item.get("text") or "")
            for item in content
            if isinstance(item, dict) and item.get("type") in ("text", "output_text") and item.get("text")
        ]
        return "\n".join(parts).strip()
    return ""


def _parse_pi_json_output(stdout: str, stderr: str = "") -> dict[str, Any]:
    texts: list[str] = []
    usage = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "cache_write_tokens": 0, "total_tokens": 0}
    err_msg: str | None = None
    saw_json = False
    for raw in (stdout or "").splitlines():
        line = raw.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        saw_json = True
        et = ev.get("type")
        if et == "message_end" and isinstance(msg := ev.get("message"), dict) and msg.get("role") == "assistant":
            if txt := _extract_content_text(msg.get("content")):
                texts.append(txt)
            if isinstance(u := msg.get("usage"), dict):
                inp = int(u.get("input") or u.get("input_tokens") or 0)
                out = int(u.get("output") or u.get("output_tokens") or 0)
                cr = int(u.get("cacheRead") or u.get("cached_tokens") or 0)
                cw = int(u.get("cacheWrite") or u.get("cache_write_tokens") or 0)
                usage["input_tokens"] += inp
                usage["output_tokens"] += out
                usage["cached_tokens"] += cr
                usage["cache_write_tokens"] += cw
                usage["total_tokens"] += int(u.get("totalTokens") or (inp + out + cr + cw))
            if msg.get("stopReason") == "error":
                err_msg = str(msg.get("errorMessage") or "pi_assistant_error")
        elif et == "error" and (em := ev.get("error") or ev.get("message")):
            err_msg = str(em)
    final_text = texts[-1] if texts else ("" if saw_json else (stdout or "").strip())
    if not err_msg and not final_text and stderr.strip():
        err_msg = stderr.strip()
    return {"text": final_text, "usage": usage, "error": redact_text(err_msg, max_len=300) if err_msg else None}


def _extract_agy_usage(obj: dict[str, Any]) -> dict[str, int]:
    u = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
    if not u and isinstance(obj.get("stats"), dict) and isinstance(obj["stats"].get("usage"), dict):
        u = obj["stats"]["usage"]
    inp = int(u.get("input_tokens") or u.get("prompt_tokens") or u.get("input") or 0)
    out = int(u.get("output_tokens") or u.get("completion_tokens") or u.get("output") or 0)
    cr = int(u.get("cached_tokens") or u.get("cache_read_input_tokens") or u.get("cacheRead") or 0)
    cw = int(u.get("cache_write_tokens") or u.get("cache_creation_input_tokens") or u.get("cacheWrite") or 0)
    tot = int(u.get("total_tokens") or u.get("totalTokens") or (inp + out + cr + cw))
    return {"input_tokens": inp, "output_tokens": out, "cached_tokens": cr, "cache_write_tokens": cw, "total_tokens": tot}


def _parse_agy_json_output(stdout: str, stderr: str = "") -> dict[str, Any]:
    raw = (stdout or "").strip()
    usage = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "cache_write_tokens": 0, "total_tokens": 0}
    if not raw:
        return {"text": "", "usage": usage, "error": redact_text(stderr.strip(), max_len=300) or "empty_output"}
    try:
        doc = json.loads(raw)
        if isinstance(doc, dict):
            usage = _extract_agy_usage(doc)
            if doc.get("is_error") or (isinstance(doc.get("error"), (str, dict)) and doc.get("error")):
                return {"text": "", "usage": usage, "error": redact_text(str(doc.get("error") or doc.get("result") or "agy_error"), max_len=300)}
            text = ""
            for k in ("result", "response", "text", "output"):
                if isinstance(doc.get(k), str) and doc[k].strip():
                    text = doc[k].strip()
                    break
            if not text and isinstance(doc.get("message"), dict):
                text = _extract_content_text(doc["message"].get("content"))
            if not text and "content" in doc:
                text = _extract_content_text(doc.get("content"))
            return {"text": text, "usage": usage, "error": None if text else redact_text(stderr.strip(), max_len=300) or None}
    except ValueError:
        pass
    # Fallback: NDJSON lines
    last_text = ""
    err_msg = None
    for line in raw.splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        with suppress(ValueError):
            ev = json.loads(s)
            if not isinstance(ev, dict):
                continue
            if any(k in ev for k in ("usage", "stats")):
                usage = _extract_agy_usage(ev)
            for k in ("result", "response", "text"):
                if isinstance(ev.get(k), str) and ev[k].strip():
                    last_text = ev[k].strip()
            if isinstance(ev.get("message"), dict) and (t := _extract_content_text(ev["message"].get("content"))):
                last_text = t
            if ev.get("is_error") or ev.get("error"):
                err_msg = str(ev.get("error") or ev.get("result") or "agy_error")
    return {"text": last_text or (raw if not err_msg else ""), "usage": usage, "error": redact_text(err_msg, max_len=300) if err_msg else None}


def _classify_pi_ultra_failure(detail: str, *, returncode: int | None = None) -> str:
    txt = str(detail or "")
    low = txt.lower()
    if returncode == 124 or "timeout_after_" in low or "timed out" in low or "deadline" in low:
        return "pi_ultra_timeout"
    if _AUTH_EXPIRED_RE.search(txt):
        return "pi_ultra_auth_expired"
    if _MONTHLY_QUOTA_EXHAUSTED_RE.search(txt):
        return "pi_ultra_quota_exhausted"
    if _TRANSIENT_RATE_LIMIT_RE.search(txt):
        return "pi_ultra_rate_limited"
    return "pi_ultra_runtime_error"


def _extract_http_status(detail: str) -> int | None:
    m = _HTTP_STATUS_RE.search(str(detail or ""))
    return int(m.group(1)) if m else None


def _read_single_line_secret(path: Path) -> str | None:
    try:
        if not path.is_file() or path.is_symlink():
            return None
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
        return lines[0] if len(lines) == 1 else None
    except OSError:
        return None


def _run_subprocess(cmd: list[str], *, cwd: Path, env: dict[str, str], timeout_sec: float) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            stdin=subprocess.DEVNULL,
            check=False,
        )
        return int(proc.returncode), proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout_after_{int(timeout_sec)}s"
    except OSError as exc:
        return 127, "", str(exc)


class ReadOnlyAdvisor:
    """Host-side read-only heterogeneous advisor & red-team runner shared by Solver and U-RSI."""

    def __init__(
        self,
        *,
        workspace_root: Path | str | None = None,
        run_id: str | None = None,
        max_calls_per_run: int = DEFAULT_ADVISOR_MAX_CALLS,
        max_concurrent_calls: int = DEFAULT_ADVISOR_MAX_CONCURRENT,
        default_timeout_sec: int = DEFAULT_ADVISOR_TIMEOUT_SEC,
        pi_bin: Path | str | None = None,
        agy_bin: Path | str | None = None,
        proxy_url: str | None = None,
        phanthy_origin: str = DEFAULT_PHANTHY_ORIGIN,
        phanthy_key_file: Path | str = DEFAULT_PHANTHY_KEY_FILE,
        kimi_origin: str | None = None,
        kimi_key_file: Path | str | None = None,
        auth_tracker: PiUltraAuthTracker | None = None,
        audit_log: Path | str | None = None,
        budget_state_path: Path | str | None = None,
        shared_budget: SharedCallBudget | None = None,
        quota_cache: Any = None,
        personal_reserve_credits: int | None = None,
        personal_reserve_explicit: bool = True,
        personal_hysteresis_credits: int = DEFAULT_PERSONAL_HYSTERESIS_CREDITS,
        personal_route_key: str = "alt_worker",
        on_event: Callable[[str, str], None] | None = None,
        exec_fn: Callable[[list[str], Path, dict[str, str], float], tuple[int, str, str]] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if shared_budget is not None:
            eff_max_calls = int(shared_budget.max_calls_per_run)
            eff_max_conc = int(shared_budget.max_concurrent_calls)
        else:
            eff_max_calls = max_calls_per_run
            eff_max_conc = max_concurrent_calls
        if isinstance(eff_max_calls, bool) or not isinstance(eff_max_calls, int) or not 1 <= eff_max_calls <= MAX_ADVISOR_CALLS_CAP:
            raise ValueError(f"max_calls_per_run must be 1..{MAX_ADVISOR_CALLS_CAP}, got {eff_max_calls!r}")
        if isinstance(eff_max_conc, bool) or not isinstance(eff_max_conc, int) or not 1 <= eff_max_conc <= 8:
            raise ValueError(f"max_concurrent_calls must be 1..8, got {eff_max_conc!r}")
        self.workspace_root = Path(workspace_root).expanduser().resolve() if workspace_root is not None else None
        self.run_id = str(run_id).strip() if run_id else None
        self.max_calls_per_run = int(eff_max_calls)
        self.max_concurrent_calls = int(eff_max_conc)
        self.default_timeout_sec = advisor_total_budget_sec(default_timeout_sec)
        self.pi_bin = resolve_pi_bin(pi_bin)
        self.agy_bin = resolve_agy_bin(agy_bin)
        self.proxy_url = resolve_advisor_proxy_url(proxy_url)
        self.phanthy_origin = str(phanthy_origin or DEFAULT_PHANTHY_ORIGIN).rstrip("/")
        self.phanthy_key_file = Path(phanthy_key_file).expanduser()
        self.kimi_origin = (kimi_origin or os.environ.get("RSI_KIMI_BASE_URL") or "").strip().rstrip("/") or None
        raw_kkf = kimi_key_file if kimi_key_file is not None else (os.environ.get("RSI_KIMI_API_KEY_FILE") or "").strip() or None
        self.kimi_key_file = Path(raw_kkf).expanduser() if raw_kkf else None
        self.auth_tracker = auth_tracker if auth_tracker is not None else PiUltraAuthTracker(pi_bin=self.pi_bin, proxy_url=self.proxy_url, clock=clock)
        self.audit_log = Path(audit_log).expanduser() if audit_log is not None else None
        self.shared_budget = (
            shared_budget
            if shared_budget is not None
            else SharedCallBudget(
                max_calls_per_run=self.max_calls_per_run,
                max_concurrent_calls=self.max_concurrent_calls,
                state_path=budget_state_path,
                audit_logs=(self.audit_log,) if self.audit_log is not None else (),
                quota_cache=quota_cache,
                personal_reserve_credits=personal_reserve_credits,
                personal_reserve_explicit=personal_reserve_explicit,
                personal_hysteresis_credits=personal_hysteresis_credits,
                personal_route_key=personal_route_key,
            )
        )
        self.on_event = on_event
        self._exec_fn = exec_fn
        self._clock = clock
        self._lock = threading.Lock()
        self._degraded_calls = 0
        self._last_fallback: dict[str, Any] | None = None

    def _exec(self, cmd: list[str], cwd: Path, env: dict[str, str], timeout_sec: float) -> tuple[int, str, str]:
        if self._exec_fn is not None:
            return self._exec_fn(cmd, cwd, env, timeout_sec)
        return _run_subprocess(cmd, cwd=cwd, env=env, timeout_sec=timeout_sec)

    def _emit_event(self, tag: str, message: str) -> None:
        if callable(self.on_event):
            with suppress(Exception):
                self.on_event(tag, message)

    def _append_audit(self, row: dict[str, Any]) -> None:
        if self.audit_log is None:
            return
        with suppress(OSError):
            self.audit_log.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _resolve_target_dir(self, workdir: str | Path | None) -> Path:
        if self.workspace_root is not None:
            if not workdir:
                target = self.workspace_root
            else:
                raw = str(workdir).strip()
                # Container callers often pass "/work" or "/work/sub"
                if raw == "/work":
                    target = self.workspace_root
                elif raw.startswith("/work/"):
                    target = (self.workspace_root / raw[len("/work/"):]).resolve()
                else:
                    p = Path(raw)
                    target = p.resolve() if p.is_absolute() else (self.workspace_root / p).resolve()
            if not target.is_relative_to(self.workspace_root):
                raise AdvisorError("advisor_workdir_forbidden", f"workdir outside allowed workspace root: {workdir!r}", http_status=403)
        else:
            if not workdir:
                target = Path.cwd().resolve()
            else:
                target = Path(workdir).expanduser().resolve()
        if not target.is_dir():
            raise AdvisorError("advisor_workdir_missing", f"target directory not found: {target}", http_status=400)
        return target

    def _acquire_slot(self) -> None:
        try:
            self.shared_budget.acquire()
        except RelayError as exc:
            st = self.shared_budget.status()
            if exc.code == "route_call_limit_exceeded":
                raise AdvisorError(
                    "advisor_call_limit_exceeded",
                    f"advisor call cap reached ({st['calls_used']}/{st['max_calls_per_run']})",
                    http_status=429,
                ) from None
            raise AdvisorError(
                "advisor_concurrency_limit",
                f"max concurrent advisor calls reached ({st['in_flight']}/{st['max_concurrent_calls']})",
                http_status=429,
                retryable=True,
            ) from None

    def _release_slot(self, *, count_call: bool, degraded: bool = False, fallback_info: dict[str, Any] | None = None) -> int:
        used = self.shared_budget.release(count_call=count_call)
        with self._lock:
            if degraded:
                self._degraded_calls += 1
            if fallback_info is not None:
                self._last_fallback = dict(fallback_info)
        return used

    def _run_pi_ultra(self, *, prompt: str, target_dir: Path, thinking: str, timeout_sec: float) -> tuple[bool, dict[str, Any]]:
        cmd = [
            str(self.pi_bin),
            "--print",
            "--no-session",
            "--no-extensions",
            "--no-mcp",
            "--tools",
            READ_ONLY_PI_TOOLS,
            "--provider",
            PI_ULTRA_PROVIDER,
            "--model",
            MODEL_GEMINI_4_NEON,
            "--thinking",
            thinking,
            "--mode",
            "json",
            prompt,
        ]
        extra = {"PI_CODING_AGENT_DIR": str(self.auth_tracker.auth_path.parent)} if self.auth_tracker.auth_path.parent.name else None
        rc, out, err = self._exec(cmd, target_dir, _proxy_env(self.proxy_url, extra=extra), max(1.0, float(timeout_sec)))
        parsed = _parse_pi_json_output(out, err)
        ok = rc == 0 and bool(parsed["text"]) and not parsed["error"]
        return ok, {**parsed, "returncode": rc, "stderr": redact_text(err, max_len=240)}

    def _run_agy_fallback(self, *, agy_model: str, prompt: str, target_dir: Path, timeout_sec: float) -> tuple[bool, dict[str, Any]]:
        # Verified GPU16 agy 1.5.25 flags: tier encoded in --model (NO --effort!), --mode plan --sandbox --print-timeout <Ns> --output-format json --print=<prompt>
        # Constrained strictly within the caller's remaining deadline: subprocess hard timeout == timeout_sec,
        # and --print-timeout leaves a 5s flush grace when budget allows so agy exits cleanly before hard kill.
        hard_timeout = max(1.0, float(timeout_sec))
        print_timeout = max(1, int(hard_timeout - 5.0)) if hard_timeout >= 15.0 else max(1, int(hard_timeout))
        cmd = [
            str(self.agy_bin),
            "--model",
            agy_model,
            "--mode",
            "plan",
            "--sandbox",
            "--print-timeout",
            f"{print_timeout}s",
            "--output-format",
            "json",
            f"--print={prompt}",
        ]
        rc, out, err = self._exec(cmd, target_dir, _proxy_env(self.proxy_url), hard_timeout)
        parsed = _parse_agy_json_output(out, err)
        ok = rc == 0 and bool(parsed["text"]) and not parsed["error"]
        return ok, {**parsed, "returncode": rc, "stderr": redact_text(err, max_len=240)}

    def _run_pi_ephemeral_provider(
        self,
        *,
        provider_name: str,
        base_url: str,
        api: str,
        api_key: str,
        model: str,
        prompt: str,
        target_dir: Path,
        thinking: str,
        timeout_sec: float,
        direct_local: bool = True,
    ) -> tuple[bool, dict[str, Any]]:
        with tempfile.TemporaryDirectory(prefix="rsi-advisor-ephemeral-") as td:
            adir = Path(td)
            os.chmod(adir, 0o700)
            models_doc = {
                "providers": {
                    provider_name: {
                        "baseUrl": base_url,
                        "api": api,
                        "apiKey": api_key,
                        "models": [
                            {
                                "id": model,
                                "name": model,
                                "api": api,
                                "baseUrl": base_url,
                                "contextWindow": 200_000,
                                "maxTokens": 16_384,
                                "input": ["text"],
                                "reasoning": True,
                                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                            }
                        ],
                    }
                }
            }
            write_object(adir / "models.json", models_doc, mode=0o600)
            write_object(adir / "settings.json", {"defaultProvider": provider_name, "defaultModel": model, "defaultThinkingLevel": thinking}, mode=0o600)
            cmd = [
                str(self.pi_bin),
                "--print",
                "--no-session",
                "--no-extensions",
                "--no-mcp",
                "--no-skills",
                "--no-context-files",
                "--no-prompt-templates",
                "--no-themes",
                "--tools",
                READ_ONLY_PI_TOOLS,
                "--agent-dir",
                str(adir),
                "--provider",
                provider_name,
                "--model",
                model,
                "--thinking",
                thinking,
                "--mode",
                "json",
                prompt,
            ]
            env = _direct_local_env(extra={"PI_CODING_AGENT_DIR": str(adir)}) if direct_local else _proxy_env(self.proxy_url, extra={"PI_CODING_AGENT_DIR": str(adir)})
            rc, out, err = self._exec(cmd, target_dir, env, max(1.0, float(timeout_sec)))
        parsed = _parse_pi_json_output(out, err)
        ok = rc == 0 and bool(parsed["text"]) and not parsed["error"]
        return ok, {**parsed, "returncode": rc, "stderr": redact_text(err, max_len=240)}

    def consult(
        self,
        prompt: str,
        *,
        model: str | None = None,
        workdir: str | Path | None = None,
        thinking: str = "high",
        timeout_sec: int | None = None,
        caller: str = "solver",
    ) -> dict[str, Any]:
        clean_prompt = str(prompt or "").strip()
        if not clean_prompt:
            raise AdvisorError("invalid_prompt", "advisor prompt is required", http_status=400)
        canon_model = validate_advisor_model(model)
        eff_thinking = _normalize_thinking(thinking)
        total_budget = advisor_total_budget_sec(timeout_sec, default=self.default_timeout_sec)
        target_dir = self._resolve_target_dir(workdir)

        self._acquire_slot()
        released = False
        upstream_attempted = False
        t0 = float(self._clock())
        deadline = t0 + float(total_budget)
        degraded = False
        fallback_reason: str | None = None
        fallback_ev: dict[str, Any] | None = None
        channel = ""
        actual_model = canon_model
        auth_snap: dict[str, Any] | None = None
        res_data: dict[str, Any] = {}
        ok = False

        def _remaining_sec() -> float:
            return max(0.0, deadline - float(self._clock()))

        def _finalize_and_audit(err_text: str | None) -> tuple[int, float, dict[str, Any]]:
            nonlocal released
            now_end = float(self._clock())
            el = round(max(0.0, now_end - t0), 3)
            used_cnt = self._release_slot(count_call=upstream_attempted, degraded=degraded and ok, fallback_info=fallback_ev)
            released = True
            usage = res_data.get("usage") if isinstance(res_data.get("usage"), dict) else {}
            if upstream_attempted:
                self._append_audit(
                    {
                        "ts": round(now_end, 3),
                        "ts_iso": utc_iso(now_end),
                        "run_id": self.run_id,
                        "caller": caller,
                        "ok": ok,
                        "upstream_attempted": True,
                        "counted_call": True,
                        "requested_model": canon_model,
                        "actual_model": actual_model,
                        "channel": channel,
                        "degraded": degraded,
                        "fallback_reason": fallback_reason,
                        "elapsed_sec": el,
                        "usage": usage,
                        "calls_used": used_cnt,
                        "max_calls_per_run": self.max_calls_per_run,
                        "error": err_text,
                    }
                )
            return used_cnt, el, usage

        try:
            if canon_model == MODEL_GEMINI_4_NEON:
                auth_snap = self.auth_tracker.check()
                if auth_snap.get("ready"):
                    rem = _remaining_sec()
                    if rem < 1.0:
                        raise AdvisorError("advisor_deadline_exceeded", "advisor deadline exceeded before Pi Ultra call", http_status=504, retryable=True)
                    upstream_attempted = True
                    channel = "pi_google_ai_ultra"
                    actual_model = MODEL_GEMINI_4_NEON
                    ok, res_data = self._run_pi_ultra(prompt=clean_prompt, target_dir=target_dir, thinking=eff_thinking, timeout_sec=rem)
                    if ok:
                        self.auth_tracker.record_pi_ultra_success()
                        auth_snap = self.auth_tracker.refresh_snapshot_from_disk(auth_snap)
                    else:
                        detail = res_data.get("error") or res_data.get("stderr") or f"exit_{res_data.get('returncode')}"
                        failure_kind = _classify_pi_ultra_failure(detail, returncode=res_data.get("returncode"))
                        if failure_kind in _GEMINI_AGY_FALLBACK_REASONS:
                            fallback_reason = failure_kind
                            degraded = True
                        else:
                            http_st = 504 if failure_kind == "pi_ultra_timeout" else (429 if failure_kind == "pi_ultra_rate_limited" else 502)
                            raise AdvisorError(
                                failure_kind,
                                f"pi_google_ai_ultra failed without AGY fallback ({failure_kind}): {detail}",
                                http_status=http_st,
                                retryable=True,
                            )
                else:
                    auth_state = str(auth_snap.get("state") or "").strip().lower()
                    if auth_state in ("expired", "expired_or_unlinked"):
                        fallback_reason = str(
                            auth_snap.get("check_reason")
                            or auth_snap.get("check_status")
                            or ("hard_7d_window_expired" if auth_state == "expired" else "pi_ultra_not_ready")
                        )
                        detail = f"pi auth check {auth_snap.get('check_status')}: {fallback_reason}"
                        degraded = True
                    else:
                        raise AdvisorError(
                            "pi_ultra_probe_error",
                            f"pi auth probe failed transiently ({auth_snap.get('check_reason') or auth_state}); not falling back to AGY",
                            http_status=503,
                            retryable=True,
                        )

                if degraded:
                    agy_model = _agy_model_for(canon_model, eff_thinking)
                    fallback_ev = self.auth_tracker.record_fallback_alert(
                        reason=fallback_reason or "pi_ultra_unavailable",
                        detail=detail,
                        run_id=self.run_id,
                        caller=caller,
                        requested_model=canon_model,
                        fallback_model=agy_model,
                        fallback_channel="agy_fallback",
                    )
                    auth_snap = self.auth_tracker.refresh_snapshot_from_disk(auth_snap)
                    self._emit_event(
                        "ADVISOR_FALLBACK",
                        f"gemini_advisor degraded to {agy_model} (reason={fallback_reason}; relogin={relogin_command_for(self.pi_bin)})",
                    )
                    rem = _remaining_sec()
                    if rem < 5.0:
                        raise AdvisorError(
                            "advisor_deadline_exceeded",
                            f"insufficient remaining deadline ({rem:.1f}s) for AGY fallback after {fallback_reason}",
                            http_status=504,
                            retryable=True,
                        )
                    upstream_attempted = True
                    channel = "agy_fallback"
                    actual_model = agy_model
                    ok, res_data = self._run_agy_fallback(agy_model=agy_model, prompt=clean_prompt, target_dir=target_dir, timeout_sec=rem)
            elif canon_model in (MODEL_CLAUDE_OPUS_5_5, MODEL_CLAUDE_FABLE_5_2):
                allowed, deny_reason, _ = self.shared_budget.check_personal_quota(has_backup=False)
                if not allowed:
                    raise AdvisorError(
                        "advisor_personal_quota_paused",
                        f"personal Phanthy 8789 quota protection active ({deny_reason})",
                        http_status=503,
                        retryable=True,
                    )
                api_key = _read_single_line_secret(self.phanthy_key_file)
                if api_key:
                    rem = _remaining_sec()
                    if rem < 1.0:
                        raise AdvisorError("advisor_deadline_exceeded", "advisor deadline exceeded before Phanthy call", http_status=504, retryable=True)
                    upstream_attempted = True
                    channel = "phanthy_local_api"
                    actual_model = canon_model
                    ok, res_data = self._run_pi_ephemeral_provider(
                        provider_name="phanthy",
                        base_url=self.phanthy_origin,
                        api="anthropic-messages",
                        api_key=api_key,
                        model=canon_model,
                        prompt=clean_prompt,
                        target_dir=target_dir,
                        thinking=eff_thinking,
                        timeout_sec=rem,
                        direct_local=True,
                    )
                    if not ok:
                        err_detail = str(res_data.get("error") or res_data.get("stderr") or res_data.get("returncode") or "")
                        self.shared_budget.record_personal_failure(
                            status=_extract_http_status(err_detail),
                            summary=err_detail,
                            is_connection_error="connection" in err_detail.lower(),
                        )
                        fallback_reason = f"phanthy_failed:{res_data.get('error') or res_data.get('returncode')}"
                        degraded = True
                else:
                    fallback_reason = "phanthy_key_unavailable"
                    degraded = True

                if degraded:
                    agy_model = _agy_model_for(canon_model, eff_thinking)
                    self._emit_event("ADVISOR_FALLBACK", f"claude_advisor degraded to {agy_model} (reason={fallback_reason})")
                    rem = _remaining_sec()
                    if rem < 5.0:
                        raise AdvisorError(
                            "advisor_deadline_exceeded",
                            f"insufficient remaining deadline ({rem:.1f}s) for AGY fallback after {fallback_reason}",
                            http_status=504,
                            retryable=True,
                        )
                    upstream_attempted = True
                    channel = "agy_fallback"
                    actual_model = agy_model
                    ok, res_data = self._run_agy_fallback(agy_model=agy_model, prompt=clean_prompt, target_dir=target_dir, timeout_sec=rem)
            elif canon_model == MODEL_KIMI_K3_1_PRO:
                api_key = _read_single_line_secret(self.kimi_key_file) if self.kimi_key_file else None
                if not (self.kimi_origin and api_key):
                    raise AdvisorError(
                        "kimi_channel_not_configured",
                        "kimi-k3.1-pro channel requires RSI_KIMI_BASE_URL and RSI_KIMI_API_KEY_FILE (never downgrades to Flash/Sonnet)",
                        http_status=503,
                    )
                rem = _remaining_sec()
                if rem < 1.0:
                    raise AdvisorError("advisor_deadline_exceeded", "advisor deadline exceeded before Kimi call", http_status=504, retryable=True)
                upstream_attempted = True
                channel = "kimi_channel"
                actual_model = canon_model
                ok, res_data = self._run_pi_ephemeral_provider(
                    provider_name="kimi",
                    base_url=self.kimi_origin,
                    api="openai-completions",
                    api_key=api_key,
                    model=canon_model,
                    prompt=clean_prompt,
                    target_dir=target_dir,
                    thinking=eff_thinking,
                    timeout_sec=rem,
                    direct_local=self.kimi_origin.startswith(("http://127.0.0.1", "http://localhost", "http://172.")),
                )

            err_text = None if ok else (res_data.get("error") or f"exit_{res_data.get('returncode')}")
            used, elapsed_sec, usage = _finalize_and_audit(err_text)
            if not ok:
                raise AdvisorError(
                    "advisor_invocation_failed",
                    f"advisor call failed on {channel} ({actual_model}): {err_text}",
                    http_status=502,
                    retryable=True,
                )
            return {
                "ok": True,
                "text": res_data["text"],
                "requested_model": canon_model,
                "actual_model": actual_model,
                "channel": channel,
                "degraded": degraded,
                "fallback_reason": fallback_reason,
                "relogin_command": relogin_command_for(self.pi_bin) if (degraded and canon_model == MODEL_GEMINI_4_NEON) else None,
                "usage": usage,
                "elapsed_sec": elapsed_sec,
                "calls_used": used,
                "remaining_calls": max(0, self.max_calls_per_run - used),
                "max_calls_per_run": self.max_calls_per_run,
                "pi_ultra_auth": auth_snap,
            }
        except AdvisorError as exc:
            if not released:
                _finalize_and_audit(exc.message)
            raise
        except Exception as exc:
            if not released:
                _finalize_and_audit(redact_text(str(exc), max_len=240))
            raise AdvisorError("advisor_internal_error", redact_text(str(exc), max_len=240), http_status=502) from exc

    def status(self, *, force_refresh: bool = False) -> dict[str, Any]:
        bst = self.shared_budget.status()
        with self._lock:
            deg, last_fb = self._degraded_calls, dict(self._last_fallback) if self._last_fallback else None
        auth_snap = self.auth_tracker.check(force_refresh=force_refresh)
        return {
            "ok": True,
            "allowed_models": list(ALLOWED_FRONTIER_MODELS),
            "default_model": DEFAULT_ADVISOR_MODEL,
            "calls_used": bst["calls_used"],
            "in_flight": bst["in_flight"],
            "remaining_calls": bst["remaining_calls"],
            "max_calls_per_run": bst["max_calls_per_run"],
            "max_concurrent_calls": bst["max_concurrent_calls"],
            "degraded_calls": deg,
            "last_fallback": last_fb or auth_snap.get("active_fallback_alert"),
            "pi_ultra": auth_snap,
        }

    def lightweight_status(self) -> dict[str, Any]:
        """Non-blocking status snapshot for Host heartbeats (reads cached/disk state only)."""
        bst = self.shared_budget.status()
        with self._lock:
            deg, last_fb = self._degraded_calls, dict(self._last_fallback) if self._last_fallback else None
        disk = read_json_safe(self.auth_tracker.state_path)
        pi_state = {
            k: disk.get(k)
            for k in ("state", "ready", "remaining_days", "elapsed_days", "relogin_command", "active_fallback_alert", "probe_stale")
        } if isinstance(disk, dict) else None
        return {
            "allowed_models": list(ALLOWED_FRONTIER_MODELS),
            "calls_used": bst["calls_used"],
            "in_flight": bst["in_flight"],
            "remaining_calls": bst["remaining_calls"],
            "max_calls_per_run": bst["max_calls_per_run"],
            "degraded_calls": deg,
            "last_fallback": last_fb or (pi_state.get("active_fallback_alert") if isinstance(pi_state, dict) else None),
            "pi_ultra": pi_state,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ouroboros-advisor", description="Host-side read-only heterogeneous advisor & Pi Ultra auth tracker")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_st = sub.add_parser("auth-status", help="Inspect Pi Google AI Ultra 7-day auth status")
    p_st.add_argument("--force", action="store_true")
    p_st.add_argument("--state-path", default=None)
    p_st.add_argument("--auth-path", default=None)
    p_st.add_argument("--proxy-url", default=None)

    p_co = sub.add_parser("consult", help="Run a read-only heterogeneous advisor/red-team query on a target directory")
    p_co.add_argument("--prompt", required=True)
    p_co.add_argument("--workdir", default=".")
    p_co.add_argument("--model", default=DEFAULT_ADVISOR_MODEL)
    p_co.add_argument("--thinking", default="high", choices=_ALLOWED_THINKING)
    p_co.add_argument("--timeout", type=int, default=DEFAULT_ADVISOR_TIMEOUT_SEC)
    p_co.add_argument("--caller", default="u-rsi")
    p_co.add_argument("--run-id", default=None)
    p_co.add_argument("--state-path", default=None)
    p_co.add_argument("--proxy-url", default=None)

    ns = ap.parse_args(argv)
    try:
        if ns.cmd == "auth-status":
            tracker = PiUltraAuthTracker(auth_path=ns.auth_path, state_path=ns.state_path, proxy_url=ns.proxy_url)
            print(json.dumps(tracker.check(force_refresh=ns.force), ensure_ascii=False, indent=2))
            return 0
        resolved_workdir = Path(ns.workdir).expanduser().resolve()
        tracker = PiUltraAuthTracker(state_path=ns.state_path, proxy_url=ns.proxy_url)
        adv = ReadOnlyAdvisor(
            workspace_root=resolved_workdir,
            run_id=ns.run_id,
            proxy_url=ns.proxy_url,
            auth_tracker=tracker,
        )
        res = adv.consult(ns.prompt, model=ns.model, workdir=resolved_workdir, thinking=ns.thinking, timeout_sec=ns.timeout, caller=ns.caller)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    except AdvisorError as exc:
        print(json.dumps({"ok": False, "error_code": exc.error_code, "error": exc.message}, ensure_ascii=False, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
