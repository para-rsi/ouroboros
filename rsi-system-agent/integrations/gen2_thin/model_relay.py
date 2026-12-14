"""GPU16 model relay with reserved spend and verified streamed routes."""

from contextlib import closing, contextmanager, nullcontext, suppress
from dataclasses import dataclass, replace as dc_replace
import hmac
from http import client
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import re
import socket
from socketserver import ThreadingUnixStreamServer
from threading import Lock, Thread
import time
from urllib.parse import urlsplit

from ._errors import SubscriptionAuthError, is_subscription_auth_error
from ._relay_support import StreamUsage, cancel_on_disconnect

from .boundary import atomic_line
from .model_budget import OUTPUT_FIELDS, Pricing, RelayError, RequestBudget, default_accepted_upstream_models
from .quota_routing import (
    DEFAULT_PERSONAL_HYSTERESIS_CREDITS,
    DEFAULT_PERSONAL_RESERVE_CREDITS,
    DEFAULT_QUOTA_CACHE_TTL_SEC,
    POOL_PERSONAL,
    POOL_RSI_API,
    POOL_SERVICE_LABELS,
    POOL_SUBSCRIPTION,
    PhanthyQuotaCache,
    is_failover_trigger,
    sanitize_cross_pool_responses_body,
)
from .telemetry_export import PiTelemetryExporter

MAX_ROUTE_PREFIX = 1024 * 1024
DEFAULT_RETRY_BACKOFFS = (2.0, 6.0, 15.0)
DEFAULT_AUTH_RETRIES = 2
DEFAULT_AUTH_RETRY_BACKOFFS = (1.0, 3.0)
HYBRID_PRIMARY_TERMINAL_STREAK = 2
TRANSIENT_HTTP_STATUSES = frozenset({502, 503, 504})
DEFAULT_ALT_WORKER_MAX_TRANSIENT_REFUNDS = 2
_ALT_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_NON_RETRYABLE_ERROR_CODES = frozenset({
    "alt_worker_call_cap_reached",
    "alt_worker_director_only",
    "alt_worker_endpoint_forbidden",
    "alt_worker_quota_low",
    "alt_worker_insufficient_credits",
    "personal_quota_low",
    "subagent_fallback_quota_low",
    "subagent_fallback_insufficient_credits",
    "subagent_fallback_unauthorized",
    "subagent_fallback_same_route",
    "budget_exhausted",
    "auth_hard_error",
    "route_mismatch",
    "unsupported_endpoint",
    "method_not_allowed",
    "invalid_model_request",
})
_PERMANENT_SSE_ERROR_RE = re.compile(
    r'"(?:type|code)"\s*:\s*"(?:invalid_request_error|authentication_error|permission_error|'
    r'not_found_error|request_too_large|billing_error|unsupported_value|context_length_exceeded)"',
    re.IGNORECASE,
)
_EXPLICIT_UPSTREAM_QUOTA_EXHAUSTED_RE = re.compile(
    r"(?:insufficient_quota|insufficient_credits|budget\s+has\s+been\s+exceeded|"
    r"exceeded\s+your\s+current\s+quota|credit\s+balance\s+is\s+too\s+low|"
    r"quota_exceeded|out\s+of\s+credits)",
    re.IGNORECASE,
)


def _primary_fallback_trigger(status: int, summary: str | None) -> str | None:
    """Return a sanitized failover reason ONLY for primary HTTP 401 or explicit upstream quota exhaustion."""
    if status == 401:
        return "primary_http_401"
    if status == 402:
        return "primary_http_402"
    if status in (400, 403, 429) and summary and _EXPLICIT_UPSTREAM_QUOTA_EXHAUSTED_RE.search(summary):
        return f"primary_quota_exhausted_http_{status}"
    return None
_SSE_FRAME_SEP = re.compile(rb"(?:\r\n|\n)(?:\r\n|\n)")
SAFE_RATE_LIMIT_HEADERS = (
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-reset-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-tokens",
    "x-codex-primary-used-percent",
    "x-codex-primary-reset-after-seconds",
    "x-codex-secondary-used-percent",
    "x-codex-secondary-reset-after-seconds",
    "retry-after",
)


def _extract_safe_rate_headers(response) -> dict[str, str]:
    if response is None or not hasattr(response, "getheader"):
        return {}
    out = {}
    for name in SAFE_RATE_LIMIT_HEADERS:
        val = response.getheader(name)
        if val is not None:
            clean = str(val).strip()
            if clean and len(clean) <= 120 and re.fullmatch(r"[A-Za-z0-9._:/ -]+", clean):
                out[name] = clean
    return out


def _redact_string(text: str, secret_keys: tuple[str, ...]) -> str:
    for key in secret_keys:
        if not key:
            continue
        escaped = json.dumps(key)[1:-1]
        for variant in dict.fromkeys((key, escaped, escaped.replace("/", r"\/"))):
            text = text.replace(variant, "[REDACTED]")
    text = re.sub(r"(?i)(bearer\s+)\S+", r"\1[REDACTED]", text)
    text = re.sub(r"\b(?:sk-|eyJ)[A-Za-z0-9._-]{8,}", "[REDACTED]", text)
    return text


def _redact_json_value(value, secret_keys: tuple[str, ...]):
    if isinstance(value, str):
        return _redact_string(value, secret_keys)
    if isinstance(value, list):
        return [_redact_json_value(item, secret_keys) for item in value]
    if isinstance(value, dict):
        return {
            (_redact_string(k, secret_keys) if isinstance(k, str) else k): _redact_json_value(v, secret_keys)
            for k, v in value.items()
        }
    return value


def _sanitize_error_text(raw: bytes | bytearray | str, secret_keys: tuple[str, ...] = (), *, max_chars: int = 240) -> str | None:
    if not raw:
        return None
    raw_text = bytes(raw).decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
    text = raw_text
    if secret_keys:
        with suppress(ValueError, RecursionError):
            parsed = json.loads(raw_text)
            text = json.dumps(_redact_json_value(parsed, secret_keys), separators=(",", ":"), ensure_ascii=False)
    text = _redact_string(" ".join(text.split()), secret_keys).strip()
    if not text:
        return None
    return text[:max_chars]


def _extract_safe_error_summary(response, secret_keys: tuple[str, ...] = (), *, max_chars: int = 240) -> str | None:
    if response is None:
        return None
    raw = b""
    reader = getattr(response, "read", None) or getattr(response, "read1", None)
    if callable(reader):
        with suppress(Exception):
            chunk = reader(2048)
            if isinstance(chunk, (bytes, bytearray)):
                raw = bytes(chunk)
            elif isinstance(chunk, str):
                raw = chunk.encode("utf-8", errors="replace")
    return _sanitize_error_text(raw, secret_keys, max_chars=max_chars)


def _inspect_sse_frame(
    frame_raw: bytes,
    endpoint: str,
    secret_keys: tuple[str, ...] = (),
) -> tuple[str | None, str | None]:
    """Return (redacted_sse_error_detail, model_id) for one SSE frame."""
    if not frame_raw.strip():
        return None, None
    event_name = ""
    data_lines: list[bytes] = []
    for line in frame_raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n").split(b"\n"):
        if not line or line.startswith(b":"):
            continue
        field, _, value = line.partition(b":")
        if field == b"event":
            event_name = value.strip().decode("utf-8", errors="replace").lower()
        elif field == b"data":
            data_lines.append(value.removeprefix(b" "))
    data_bytes = b"\n".join(data_lines)
    doc = None
    if data_bytes and data_bytes != b"[DONE]":
        with suppress(ValueError, RecursionError):
            parsed = json.loads(data_bytes)
            if isinstance(parsed, dict):
                doc = parsed
    model = None
    is_error = event_name in ("error", "response.failed")
    if doc is not None:
        kind = str(doc.get("type") or event_name).lower()
        if endpoint == "/v1/responses":
            resp = doc.get("response")
            if isinstance(resp, dict):
                if isinstance(resp.get("model"), str) and resp["model"]:
                    model = resp["model"]
                if resp.get("status") == "failed" or isinstance(resp.get("error"), dict):
                    is_error = True
        elif endpoint == "/v1/chat/completions":
            if isinstance(doc.get("model"), str) and doc["model"]:
                model = doc["model"]
        else:
            msg = doc.get("message")
            if kind == "message_start" and isinstance(msg, dict) and isinstance(msg.get("model"), str) and msg["model"]:
                model = msg["model"]
        if kind in ("error", "response.failed") or isinstance(doc.get("error"), dict):
            is_error = True
    if not is_error:
        return None, model
    summary = _sanitize_error_text(data_bytes or frame_raw, secret_keys)
    return (f"sse_error: {summary}" if summary else "sse_error"), model


def _is_permanent_sse_error(detail: str | None) -> bool:
    return bool(detail and _PERMANENT_SSE_ERROR_RE.search(detail))


def _safe_request_path(raw_target: str) -> tuple[str, bool]:
    try:
        parsed = urlsplit(raw_target)
    except ValueError:
        return "", False
    return (parsed.path or raw_target), True


def _parse_expected_content_length(response) -> int | None:
    if response is None or getattr(response, "chunked", False):
        return None
    if not hasattr(response, "getheader"):
        return None
    raw = response.getheader("Content-Length")
    if raw is None:
        return None
    text = str(raw).strip()
    if text.isdigit():
        return int(text)
    return None


def _is_terminal_sse_frame(frame_raw: bytes, endpoint: str) -> bool:
    """Return True if an SSE frame carries terminal completion/final-usage state that must be validated before delivery."""
    if not frame_raw.strip():
        return False
    event_name = ""
    data_lines: list[bytes] = []
    for line in frame_raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n").split(b"\n"):
        if not line or line.startswith(b":"):
            continue
        field, _, value = line.partition(b":")
        if field == b"event":
            event_name = value.strip().decode("utf-8", errors="replace").lower()
        elif field == b"data":
            data_lines.append(value.removeprefix(b" "))
    data_bytes = b"\n".join(data_lines)
    if data_bytes == b"[DONE]":
        return True
    if endpoint == "/v1/responses" and event_name == "response.completed":
        return True
    if endpoint == "/v1/messages" and event_name in ("message_delta", "message_stop"):
        return True
    if not data_bytes:
        return False
    with suppress(ValueError, RecursionError):
        doc = json.loads(data_bytes)
        if not isinstance(doc, dict):
            return False
        kind = str(doc.get("type") or event_name).lower()
        if endpoint == "/v1/responses":
            return kind == "response.completed"
        if endpoint == "/v1/messages":
            return kind in ("message_delta", "message_stop")
        if endpoint == "/v1/chat/completions":
            if doc.get("usage") is not None:
                return True
            choices = doc.get("choices")
            if isinstance(choices, list) and any(
                isinstance(c, dict) and bool(c.get("finish_reason")) for c in choices
            ):
                return True
    return False


def _settle_prestart_cost(observed, pricing, subscription, input_cap: int, output_cap: int) -> int | None:
    """Return 0 only for verified 0-token, 0-generation failures; otherwise price complete valid usage or hold unknown (None)."""
    if getattr(observed, "usage_invalid", False):
        return None
    if not any(observed.usage.values()):
        return None if getattr(observed, "generated_output", False) else 0
    if subscription:
        return 0
    if {"input_tokens", "output_tokens"} <= observed.usage.keys():
        inputs, outputs = observed.usage["input_tokens"], observed.usage["output_tokens"]
        cache = observed.usage.get("cached_input_tokens", 0)
        writes = observed.usage.get("cache_write_input_tokens", 0)
        if inputs <= input_cap and outputs <= output_cap and cache + writes <= inputs:
            return pricing.price(inputs, outputs, cache, writes)
    return None


def _reload_route_credentials(route) -> None:
    reload_fn = getattr(route, "reload_credentials", None)
    if callable(reload_fn):
        try:
            reload_fn()
        except Exception as exc:
            if not (isinstance(exc, OSError) or is_subscription_auth_error(exc)):
                raise
        return
    store = getattr(route, "store", None)
    creds_fn = getattr(store, "credentials", None)
    if callable(creds_fn):
        try:
            creds_fn()
        except Exception as exc:
            if not (isinstance(exc, OSError) or is_subscription_auth_error(exc)):
                raise


class UnixHTTPConnection(client.HTTPConnection):
    def __init__(self, path, timeout=45):
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        try:
            self.sock.connect(str(self.path))
        except OSError:
            self.close()
            raise


class SocketTransport:
    """Host-created fixture or an explicitly trusted preconfigured Unix model route."""
    key = None

    def __init__(self, path):
        self.path = path

    def request(self, endpoint, body, session, timeout):
        connection = UnixHTTPConnection(self.path, timeout)
        try:
            connection.request("POST", endpoint, body, {"Content-Type": "application/json"})
            return connection, connection.getresponse()
        except BaseException:
            connection.close()
            raise


class GatewayTransport:
    def __init__(self, origin, key, auth_header="bearer"):
        self.url = urlsplit(origin)
        self.key = key
        if (self.url.scheme not in {"http", "https"} or not self.url.hostname or self.url.username
                or self.url.path not in ("", "/") or self.url.query or self.url.fragment
                or not key or not key.isascii() or not key.isprintable() or auth_header not in ("bearer", "x-api-key")):
            raise ValueError("invalid frozen gateway route")
        self.auth = {"Authorization": f"Bearer {key}"} if auth_header == "bearer" else {"x-api-key": key}

    def request(self, endpoint, body, session, timeout):
        factory = client.HTTPSConnection if self.url.scheme == "https" else client.HTTPConnection
        conn = factory(self.url.hostname, self.url.port, timeout=timeout)
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream", "Connection": "close",
                   **self.auth}
        if endpoint == "/v1/messages":
            headers["Anthropic-Version"] = "2023-06-01"
        try:
            conn.request("POST", endpoint, body, headers)
            return conn, conn.getresponse()
        except BaseException:
            conn.close()
            raise


def read_single_line_key_file(path) -> str:
    """Read a single-line local API key file (e.g. ~/.config/phanthy-local-api/api-key) without ever leaking its value."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"key file not found: {p}")
    lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) != 1:
        raise ValueError(f"key file must contain a single non-empty line: {p}")
    key = lines[0]
    if not key.isascii() or not key.isprintable() or any(ch.isspace() for ch in key):
        raise ValueError(f"key file contains invalid characters: {p}")
    return key


class _QuotaProbeHTTPError(OSError):
    def __init__(self, status: int):
        self.status = int(status)
        super().__init__(f"quota probe returned HTTP {self.status}")


def probe_phanthy_quota(quota_url: str, key: str, *, timeout: float = 3.0) -> dict:
    """Direct local HTTP GET to Phanthy /v1/quota (bypasses all HTTP_PROXY/HTTPS_PROXY env vars)."""
    parsed = urlsplit(quota_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("invalid quota_probe_url")
    factory = client.HTTPSConnection if parsed.scheme == "https" else client.HTTPConnection
    conn = factory(parsed.hostname, parsed.port, timeout=timeout)
    path_q = (parsed.path or "/") + ("?" + parsed.query if parsed.query else "")
    try:
        conn.request(
            "GET",
            path_q,
            headers={"Authorization": f"Bearer {key}", "Connection": "close"},
        )
        with conn.getresponse() as resp:
            if resp.status != 200:
                raise _QuotaProbeHTTPError(resp.status)
            raw = resp.read(65536)
    finally:
        conn.close()
    doc = json.loads(raw.decode("utf-8", errors="replace"))
    total_remaining = 0
    pools: dict[str, int] = {}
    env_quotas = doc.get("environment_quotas")
    if isinstance(env_quotas, dict):
        for name, info in env_quotas.items():
            if isinstance(info, dict) and isinstance(info.get("remaining_credits"), (int, float)):
                rem = int(info["remaining_credits"])
                pools[str(name)] = rem
                total_remaining += rem
    elif isinstance(doc.get("remaining_credits"), (int, float)):
        total_remaining = int(doc["remaining_credits"])
    return {"total_remaining_credits": total_remaining, "pools": pools}


def _transport_origin_key(transport) -> tuple[str, str, int] | None:
    if transport is None:
        return None
    if isinstance(transport, SocketTransport):
        return ("unix", str(Path(transport.path).resolve(strict=False)), 0)
    parsed = getattr(transport, "url", None)
    if parsed is None:
        raw_origin = getattr(transport, "origin", None)
        if isinstance(raw_origin, str) and raw_origin.strip():
            with suppress(ValueError):
                parsed = urlsplit(raw_origin.strip())
    if parsed is not None and getattr(parsed, "scheme", None) and getattr(parsed, "hostname", None):
        scheme = str(parsed.scheme).lower()
        host = str(parsed.hostname).lower()
        port = parsed.port or (443 if scheme == "https" else 80)
        return (scheme, host, int(port))
    return None


def is_same_transport_route(primary, fallback) -> bool:
    """Return True if two transports point to the same upstream endpoint/object."""
    if primary is None or fallback is None:
        return False
    if primary is fallback:
        return True
    left = _transport_origin_key(primary)
    right = _transport_origin_key(fallback)
    return left is not None and right is not None and left == right


def _rewrite_request_model_body(body: bytes, target_model: str) -> bytes:
    """Rewrite only the top-level JSON model ID while preserving all other request fields."""
    try:
        doc = json.loads(body)
    except (ValueError, TypeError):
        raise RelayError("invalid_budget_request") from None
    if not isinstance(doc, dict):
        raise RelayError("invalid_budget_request")
    doc["model"] = target_model
    return json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("utf-8")


@dataclass(frozen=True)
class PoolLeg:
    """One concrete upstream leg in an ordered multi-pool route chain."""
    pool: str
    transport: object
    upstream_model: str | None = None
    pricing: Pricing | None = None
    account: str | None = None
    endpoint: str | None = None
    service_label: str | None = None
    is_subscription: bool = False
    max_concurrent_calls: int | None = None


@dataclass(frozen=True)
class GatewayAuthFallback:
    """Independent authorized fallback gateway route activated strictly on pre-output primary 401."""
    transport: object
    service_label: str = "phanthy_local_api"
    upstream_model: str | None = None
    pricing: Pricing | None = None
    account: str | None = None
    endpoint: str | None = None
    max_concurrent_calls: int | None = None
    min_remaining_total_credits: int | None = None
    quota_probe_url: str | None = None
    quota_probe_fn: object | None = None


@dataclass(frozen=True)
class ModelGatewayRoute:
    """Explicit gateway/multi-pool upstream route for a specific requested model ID."""
    transport: object | None = None
    pricing: Pricing | None = None
    account: str | None = None
    endpoint: str | None = None
    caller_scope: str | None = None
    max_calls_per_run: int | None = None
    max_concurrent_calls: int | None = None
    min_remaining_total_credits: int | None = None
    quota_probe_url: str | None = None
    quota_probe_fn: object | None = None
    forbidden_endpoints: tuple[str, ...] = ()
    non_terminal_on_failure: bool = False
    is_alt_worker: bool = False
    director_token: str | None = None
    max_transient_refunds: int | None = None
    service_label: str | None = None
    auth_fallback: GatewayAuthFallback | None = None
    auth_fallback_error: str | None = None
    role: str | None = None
    route_mode: str | None = None
    pool_legs: tuple[PoolLeg, ...] = ()
    personal_reserve_credits: int | None = None
    personal_reserve_explicit: bool = True
    personal_hysteresis_credits: int = DEFAULT_PERSONAL_HYSTERESIS_CREDITS
    quota_cache: PhanthyQuotaCache | None = None


def _extract_alt_session_id(headers) -> str | None:
    if headers is None:
        return None
    raw = (headers.get("X-RSI-Alt-Session-Id") or "").strip()
    if not raw or not _ALT_SESSION_ID_RE.fullmatch(raw):
        return None
    return raw


@contextmanager
def serve(server):
    with server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def _infer_transport_pool(
    route_obj: object,
    *,
    is_subscription: bool = False,
    gw_route: ModelGatewayRoute | None = None,
) -> str:
    """Infer canonical pool ID (personal / rsi_api / subscription) for legacy or single-leg routes."""
    if is_subscription or callable(getattr(route_obj, "quota", None)):
        return POOL_SUBSCRIPTION
    if gw_route is not None and gw_route.is_alt_worker:
        return POOL_PERSONAL
    origin = str(getattr(route_obj, "origin", "") or "").strip().lower()
    if "127.0.0.1:8789" in origin or "localhost:8789" in origin or "[::1]:8789" in origin:
        return POOL_PERSONAL
    return POOL_RSI_API


class RelayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 45

    def log_message(self, *_):
        pass

    def _drain_unread_body(self, max_bytes: int = 1024 * 1024) -> int:
        """Bounded drain of a small rejected request body so clients receive 4xx instead of BrokenPipeError."""
        headers = getattr(self, "headers", None)
        if headers is None:
            return 0
        sizes = headers.get_all("Content-Length", [])
        if len(sizes) != 1 or headers.get("Transfer-Encoding"):
            return 0
        try:
            length = int(sizes[0])
        except ValueError:
            return 0
        if not (0 < length <= max_bytes):
            return 0
        prev_timeout = None
        with suppress(OSError):
            prev_timeout = self.connection.gettimeout()
            self.connection.settimeout(1.0)
        drained = 0
        try:
            remaining = length
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 65536))
                if not chunk:
                    break
                drained += len(chunk)
                remaining -= len(chunk)
        except OSError:
            pass
        finally:
            with suppress(OSError):
                self.connection.settimeout(prev_timeout)
        return drained

    def _log_local_rejection(
        self,
        start: float,
        *,
        method: str,
        path: str,
        status: int,
        error_code: str,
        request_bytes: int = 0,
    ) -> None:
        self.server.log(
            dict(
                timestamp=time.time(),
                request_started_at=start,
                method=method,
                path=path,
                status=status,
                elapsed_ms=round(1000 * (time.time() - start)),
                request_bytes=request_bytes,
                response_bytes=0,
                attempts=0,
                upstream_mode=self.server.upstream_mode,
                requested_model=None,
                usd_cost=0.0,
                error=error_code,
                upstream_model=None,
                upstream_response_id=None,
                stream_complete=False,
                usage=None,
            )
        )

    def send_error(self, code, *_):
        start = time.time()
        if code == 501:
            self.close_connection = True
            drained = self._drain_unread_body()
            raw_path, ok = _safe_request_path(getattr(self, "path", "") or "")
            self.failure(RelayError("method_not_allowed", 405, terminal=False))
            self._log_local_rejection(
                start,
                method=str(getattr(self, "command", "UNKNOWN") or "UNKNOWN"),
                path=raw_path if ok else "<malformed_uri>",
                status=405,
                error_code="method_not_allowed",
                request_bytes=drained,
            )
            return
        self.failure(RelayError("invalid_model_request", code, terminal=False))

    def _reject_method(self):
        self.close_connection = True
        start = time.time()
        drained = self._drain_unread_body()
        raw_path, ok = _safe_request_path(self.path)
        if not ok:
            self.failure(RelayError("invalid_model_request", 400, terminal=False))
            self._log_local_rejection(
                start,
                method=self.command,
                path="<malformed_uri>",
                status=400,
                error_code="invalid_model_request",
                request_bytes=drained,
            )
            return
        self.failure(RelayError("method_not_allowed", 405, terminal=False))
        self._log_local_rejection(
            start,
            method=self.command,
            path=raw_path,
            status=405,
            error_code="method_not_allowed",
            request_bytes=drained,
        )

    do_GET = do_HEAD = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _reject_method

    def failure(self, error):
        is_head = getattr(self, "command", None) == "HEAD"
        body = b"" if is_head else json.dumps({"error": {"type": error.code, "code": error.code, "message": error.code}}).encode()
        with suppress(OSError):
            self.send_response_only(error.status)
            self.send_header("Connection", "close")
            if error.status == 405:
                self.send_header("Allow", "POST")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if error.terminal or error.code in _NON_RETRYABLE_ERROR_CODES:
                self.send_header("X-Should-Retry", "false")
            self.end_headers()
            if body:
                self.wfile.write(body)
            self.wfile.flush()
            with suppress(OSError):
                self.connection.shutdown(socket.SHUT_WR)

    def do_POST(self):
        self.close_connection = True
        start = time.time()
        raw_path, path_ok = _safe_request_path(self.path)
        if not path_ok:
            drained = self._drain_unread_body()
            self.failure(RelayError("invalid_model_request", 400, terminal=False))
            self._log_local_rejection(
                start,
                method="POST",
                path="<malformed_uri>",
                status=400,
                error_code="invalid_model_request",
                request_bytes=drained,
            )
            return
        endpoint = "/v1/responses" if raw_path == "/v1/codex/responses" else raw_path
        if endpoint == "/v1/messages/count_tokens":
            # Never hit Phanthy /v1/messages/count_tokens (returns 404 HTML) and never kill the main run budget.
            drained = self._drain_unread_body()
            self.failure(RelayError("alt_worker_endpoint_forbidden", 403, terminal=False))
            self._log_local_rejection(
                start,
                method="POST",
                path=endpoint,
                status=403,
                error_code="alt_worker_endpoint_forbidden",
                request_bytes=drained,
            )
            return
        if endpoint not in OUTPUT_FIELDS or (self.server.allowed_endpoints and endpoint not in self.server.allowed_endpoints):
            drained = self._drain_unread_body()
            self.failure(RelayError("unsupported_endpoint", 404, terminal=False))
            self._log_local_rejection(
                start,
                method="POST",
                path=endpoint,
                status=404,
                error_code="unsupported_endpoint",
                request_bytes=drained,
            )
            return
        status, error, attempts = 400, None, 0
        observed = StreamUsage(endpoint)
        wire_bytes = 0
        started = False
        body = b""
        used_subscription = self.server.subscription is not None
        rate_headers: dict[str, str] = {}
        settled_usd = 0.0
        requested_model = None
        upstream_error_detail: str | None = None
        upstream_status: int | None = None
        token_limit_exceeded_info: dict | None = None
        auth_failures = 0
        max_auth_retries = min(self.server.auth_retries, self.server.retries)
        is_subagent_gateway = False
        gw_route: ModelGatewayRoute | None = None
        acquired_route_slot = False
        acquired_fallback_slot = False
        alt_session_id: str | None = None
        using_auth_fallback = False
        auth_fallback_attempted = False
        auth_fallback_reason: str | None = None
        upstream_service: str | None = None
        planned_pool: str | None = None
        upstream_pool: str | None = None
        upstream_dispatched = False
        route_role: str | None = None
        route_mode_label: str | None = None
        pool_fallback_used = False
        pool_fallback_reason: str | None = None
        primary_upstream_status: int | None = None
        primary_upstream_error_detail: str | None = None
        try:
            sizes = self.headers.get_all("Content-Length", [])
            if len(sizes) != 1 or self.headers.get("Transfer-Encoding"):
                raise RelayError("invalid_model_framing")
            length = int(sizes[0])
            if not 0 < length <= self.server.max_body_bytes:
                raise RelayError("request_too_large", 413)
            body = self.rfile.read(length)
            if len(body) != length:
                raise RelayError("incomplete_model_request")
            with suppress(ValueError, TypeError):
                parsed_req = json.loads(body)
                if isinstance(parsed_req, dict) and isinstance(parsed_req.get("model"), str):
                    requested_model = parsed_req["model"]
            if requested_model and requested_model in self.server.model_gateways:
                used_subscription = False
                is_subagent_gateway = True
                gw_route = self.server.model_gateways[requested_model]
                alt_session_id = _extract_alt_session_id(self.headers) if gw_route.is_alt_worker else None
                self.server.acquire_route_slot(
                    requested_model,
                    gw_route,
                    endpoint=endpoint,
                    headers=self.headers,
                    session_id=alt_session_id,
                )
                acquired_route_slot = True
            non_terminal_route = bool(gw_route and (gw_route.non_terminal_on_failure or gw_route.is_alt_worker))
            # Validate static route endpoint BEFORE checking subscription quota pause (P2-2)
            if gw_route is not None:
                static_ep = gw_route.endpoint or self.server.endpoint
                if static_ep and endpoint != static_ep:
                    raise RelayError("route_mismatch", 409, route_mismatch_reason="endpoint_mismatch")
            else:
                if (self.server.endpoint and endpoint != self.server.endpoint) or (
                    self.server.subscription is not None
                    and self.server.gateway is None
                    and self.server.fallback is None
                    and endpoint != "/v1/responses"
                ):
                    raise RelayError("route_mismatch", 409, route_mismatch_reason="endpoint_mismatch")
            active_pool_legs: tuple[PoolLeg, ...] = ()
            active_qcache: PhanthyQuotaCache | None = None
            active_reserve_credits: int | None = None
            active_reserve_explicit: bool = False
            active_hysteresis_credits: int = DEFAULT_PERSONAL_HYSTERESIS_CREDITS
            if gw_route is not None and gw_route.pool_legs:
                active_pool_legs = gw_route.pool_legs
                route_role = gw_route.role or ("alt_worker" if gw_route.is_alt_worker else "subagent")
                route_mode_label = gw_route.route_mode
                active_qcache = gw_route.quota_cache or self.server.quota_cache
                if gw_route.personal_reserve_credits is not None:
                    active_reserve_credits = int(gw_route.personal_reserve_credits)
                    active_reserve_explicit = bool(gw_route.personal_reserve_explicit)
                elif gw_route.min_remaining_total_credits is not None:
                    active_reserve_credits = int(gw_route.min_remaining_total_credits)
                    active_reserve_explicit = bool(gw_route.personal_reserve_explicit)
                else:
                    active_reserve_credits = None
                    active_reserve_explicit = False
                active_hysteresis_credits = int(gw_route.personal_hysteresis_credits)
            elif gw_route is None and self.server.director_pool_legs:
                active_pool_legs = self.server.director_pool_legs
                route_role = "director"
                route_mode_label = self.server.director_route_mode
                active_qcache = self.server.quota_cache
                if self.server.director_reserve_credits is not None:
                    active_reserve_credits = int(self.server.director_reserve_credits)
                    active_reserve_explicit = bool(self.server.director_reserve_explicit)
                else:
                    active_reserve_credits = None
                    active_reserve_explicit = False
                active_hysteresis_credits = int(self.server.director_hysteresis_credits)

            sub_job_id = (self.headers.get("X-RSI-Subagent-Job-Id") or "").strip() if self.headers else ""
            session_pool_key = (
                f"{route_role or 'route'}:{requested_model or ''}:{sub_job_id or 'main'}"
            )
            candidate_legs = list(active_pool_legs)
            leg_idx = 0

            # Pre-request quota/cooldown selection when pool_legs is configured
            if candidate_legs:
                if candidate_legs[0].pool == POOL_PERSONAL and active_qcache is not None:
                    use_p, skip_reason, _ = active_qcache.should_use_personal(
                        reserve_credits=active_reserve_credits,
                        reserve_explicit=active_reserve_explicit,
                        hysteresis_credits=active_hysteresis_credits,
                        route_key=f"{route_role}:{requested_model or ''}",
                        has_backup=(len(candidate_legs) > 1),
                    )
                    if not use_p:
                        if len(candidate_legs) > 1:
                            leg_idx = 1
                            pool_fallback_used = True
                            pool_fallback_reason = skip_reason
                        else:
                            is_quota = bool(skip_reason and (skip_reason.startswith("quota_") or "402" in skip_reason))
                            if is_quota:
                                code = "alt_worker_quota_low" if (gw_route and gw_route.is_alt_worker) else "personal_quota_low"
                                raise RelayError(code, 402, terminal=False)
                            code = "alt_worker_unavailable" if (gw_route and gw_route.is_alt_worker) else "upstream_disconnected"
                            raise RelayError(code, 503, terminal=False)
                while leg_idx < len(candidate_legs) and candidate_legs[leg_idx].pool == POOL_SUBSCRIPTION:
                    sub_q = candidate_legs[leg_idx].transport.quota()
                    if not sub_q.get("low"):
                        break
                    if leg_idx + 1 < len(candidate_legs):
                        leg_idx += 1
                        pool_fallback_used = True
                        pool_fallback_reason = pool_fallback_reason or "subscription_quota_low"
                    elif route_role == "director" and self.server.fallback is not None:
                        fb_pool = _infer_transport_pool(self.server.fallback)
                        candidate_legs.append(
                            PoolLeg(
                                pool=fb_pool,
                                transport=self.server.fallback,
                                upstream_model=self.server.budget.pricing.model,
                                pricing=self.server.budget.pricing,
                                account=self.server.budget.fallback_account,
                                endpoint=self.server.endpoint,
                                service_label=POOL_SERVICE_LABELS.get(fb_pool),
                                is_subscription=False,
                            )
                        )
                        leg_idx += 1
                        pool_fallback_used = True
                        pool_fallback_reason = pool_fallback_reason or "subscription_quota_low"
                    else:
                        raise RelayError("subscription_quota_paused", 429, terminal=False)

            if (
                not candidate_legs
                and gw_route is not None
                and not gw_route.is_alt_worker
                and gw_route.auth_fallback is not None
                and requested_model
                and self.server.is_primary_auth_disabled(requested_model)
            ):
                using_auth_fallback = True
                auth_fallback_attempted = True
                auth_fallback_reason = "primary_auth_disabled_cached"
            retry_attempt = 0
            while True:
                attempt = retry_attempt
                attempts += 1
                upstream_status = None
                upstream_error_detail = None
                upstream_dispatched = False
                upstream_pool = None
                planned_pool = None
                cur_leg: PoolLeg | None = candidate_legs[leg_idx] if candidate_legs else None
                has_next_leg = bool(candidate_legs and (leg_idx + 1 < len(candidate_legs)))
                effective_non_terminal = non_terminal_route or using_auth_fallback or (cur_leg is not None and route_role in ("subagent", "alt_worker"))
                unavail_code = (
                    "subagent_fallback_unavailable"
                    if using_auth_fallback
                    else ("alt_worker_unavailable" if non_terminal_route else "upstream_disconnected")
                )
                if cur_leg is not None:
                    route = cur_leg.transport
                    account = cur_leg.account
                    subscription = bool(cur_leg.is_subscription or cur_leg.pool == POOL_SUBSCRIPTION)
                    pricing = cur_leg.pricing
                    route_endpoint = cur_leg.endpoint or (gw_route.endpoint if gw_route else self.server.endpoint)
                    used_subscription = subscription
                    planned_pool = cur_leg.pool
                    upstream_service = cur_leg.service_label or POOL_SERVICE_LABELS.get(cur_leg.pool)
                    route_key = f"pool:{route_role or 'route'}:{cur_leg.pool}:{requested_model or ''}"
                    if (route_endpoint and endpoint != route_endpoint) or (subscription and endpoint != "/v1/responses"):
                        raise RelayError("route_mismatch", 409, terminal=not effective_non_terminal, route_mismatch_reason="endpoint_mismatch")
                    prev_pool = self.server.last_session_pool(session_pool_key)
                    strip_enc = (endpoint == "/v1/responses") and (
                        leg_idx > 0 or (prev_pool is not None and prev_pool != cur_leg.pool)
                    )
                    try:
                        req_body = sanitize_cross_pool_responses_body(
                            body,
                            target_model=cur_leg.upstream_model,
                            strip_encrypted_reasoning=strip_enc,
                        )
                    except (ValueError, TypeError):
                        raise RelayError("invalid_budget_request") from None
                    safe_body, maximum, input_cap, output_cap = pricing.prepare(
                        req_body, endpoint, uncapped_provider=subscription
                    )
                    base_accepted = set(pricing.allowed_upstream_models)
                    if cur_leg.upstream_model:
                        base_accepted.add(cur_leg.upstream_model)
                        base_accepted.update(default_accepted_upstream_models(cur_leg.upstream_model))
                    if requested_model:
                        base_accepted.add(requested_model)
                        base_accepted.update(default_accepted_upstream_models(requested_model))
                    accepted_upstream = base_accepted
                elif using_auth_fallback:
                    fb = gw_route.auth_fallback if gw_route is not None else None
                    if fb is None or is_same_transport_route(gw_route.transport, fb.transport):
                        raise RelayError("subagent_fallback_same_route", 401, terminal=False)
                    upstream_service = fb.service_label
                    if not acquired_fallback_slot and requested_model:
                        self.server.acquire_fallback_slot(requested_model, fb)
                        acquired_fallback_slot = True
                    route = fb.transport
                    account = fb.account
                    subscription = False
                    pricing = fb.pricing
                    route_endpoint = fb.endpoint or gw_route.endpoint or self.server.endpoint
                    used_subscription = False
                    planned_pool = _infer_transport_pool(route, is_subscription=False, gw_route=gw_route)
                    if route_role is None:
                        route_role = gw_route.role if (gw_route and gw_route.role) else "subagent"
                    route_key = f"gateway_fallback:{requested_model}"
                    if route_endpoint and endpoint != route_endpoint:
                        raise RelayError("route_mismatch", 409, terminal=False, route_mismatch_reason="endpoint_mismatch")
                    req_body = (
                        _rewrite_request_model_body(body, fb.upstream_model)
                        if fb.upstream_model and fb.upstream_model != requested_model
                        else body
                    )
                    safe_body, maximum, input_cap, output_cap = pricing.prepare(
                        req_body, endpoint, uncapped_provider=False
                    )
                    accepted_upstream = (
                        {fb.upstream_model}
                        if fb.upstream_model
                        else (
                            {requested_model, *pricing.accepted_models, *default_accepted_upstream_models(requested_model)}
                            if requested_model
                            else set(pricing.allowed_upstream_models)
                        )
                    )
                else:
                    route, account, subscription, pricing, route_endpoint = self.server.route(requested_model)
                    upstream_service = gw_route.service_label if (gw_route is not None and gw_route.service_label) else None
                    used_subscription = bool(subscription)
                    planned_pool = _infer_transport_pool(route, is_subscription=used_subscription, gw_route=gw_route)
                    if route_role is None:
                        if gw_route is not None:
                            route_role = gw_route.role or ("alt_worker" if gw_route.is_alt_worker else "subagent")
                        else:
                            route_role = "director"
                    if route_mode_label is None and gw_route is not None and gw_route.route_mode:
                        route_mode_label = gw_route.route_mode
                    if gw_route is None and self.server.fallback is not None and route is self.server.fallback:
                        pool_fallback_used = True
                        pool_fallback_reason = pool_fallback_reason or "subscription_quota_low"
                    route_key = (
                        f"gateway:{requested_model}"
                        if is_subagent_gateway
                        else ("subscription" if subscription else "gateway")
                    )
                    if (route_endpoint and endpoint != route_endpoint) or (subscription and endpoint != "/v1/responses"):
                        raise RelayError("route_mismatch", 409, route_mismatch_reason="endpoint_mismatch")
                    safe_body, maximum, input_cap, output_cap = pricing.prepare(body, endpoint,
                                                                              uncapped_provider=subscription)
                    accepted_upstream = (
                        {requested_model, *pricing.accepted_models, *default_accepted_upstream_models(requested_model)}
                        if requested_model
                        else set(pricing.allowed_upstream_models)
                    )
                ticket = self.server.budget.reserve(maximum, account)
                actual = None
                charged_attempt = False

                def settle_now(val=None):
                    nonlocal ticket
                    if ticket is not None:
                        self.server.budget.settle(ticket, val)
                        ticket = None

                try:
                    left = self.server.budget.deadline - time.time()
                    if left <= 0:
                        actual = 0
                        raise RelayError("budget_exhausted", 429, terminal=True)
                    if using_auth_fallback and gw_route is not None and gw_route.auth_fallback is not None:
                        try:
                            self.server.check_fallback_quota(gw_route.auth_fallback)
                        except RelayError:
                            actual = 0
                            raise
                    elif gw_route is not None and requested_model:
                        try:
                            charged_attempt = self.server.charge_upstream_attempt(
                                requested_model,
                                gw_route,
                                session_id=alt_session_id,
                            )
                        except RelayError:
                            actual = 0
                            raise
                    upstream_pool = planned_pool
                    upstream_dispatched = True
                    conn, response = route.request(endpoint, safe_body, self.server.session, min(left, 60))
                    with closing(conn), response:
                        status = response.status
                        hdrs = _extract_safe_rate_headers(response)
                        if hdrs:
                            rate_headers.update(hdrs)
                        prefetched_summary: str | None = None
                        summary_prefetched = False
                        can_retry_auth = bool(
                            subscription or callable(getattr(route, "reload_credentials", None))
                        )
                        if (
                            cur_leg is not None
                            and has_next_leg
                            and status != 200
                            and not started
                            and wire_bytes == 0
                            and not observed.generated_output
                            and not any(observed.usage.values())
                        ):
                            prefetched_summary = _extract_safe_error_summary(response, self.server._secret_keys())
                            summary_prefetched = True
                            trigger = is_failover_trigger(status, prefetched_summary)
                            if trigger is not None:
                                actual = 0
                                upstream_status = status
                                detail = f"http_{status}: {prefetched_summary}" if prefetched_summary else f"http_{status}"
                                primary_upstream_status = status
                                primary_upstream_error_detail = detail
                                if cur_leg.pool == POOL_PERSONAL and active_qcache is not None:
                                    active_qcache.record_failure(status=status, summary=prefetched_summary)
                                settle_now(0)
                                leg_idx += 1
                                pool_fallback_used = True
                                pool_fallback_reason = f"{cur_leg.pool}_{trigger}"
                                retry_attempt = 0
                                observed = StreamUsage(endpoint)
                                continue
                        if (
                            cur_leg is None
                            and status in (400, 401, 402, 403, 429)
                            and not can_retry_auth
                            and gw_route is not None
                            and not gw_route.is_alt_worker
                            and not using_auth_fallback
                            and not auth_fallback_attempted
                            and not started
                            and wire_bytes == 0
                            and not observed.generated_output
                            and not any(observed.usage.values())
                            and (gw_route.auth_fallback is not None or gw_route.auth_fallback_error)
                        ):
                            prefetched_summary = _extract_safe_error_summary(response, self.server._secret_keys())
                            summary_prefetched = True
                            trigger_reason = _primary_fallback_trigger(status, prefetched_summary)
                            if trigger_reason is not None:
                                actual = 0
                                upstream_status = status
                                detail = (
                                    f"http_{status}: {prefetched_summary}"
                                    if prefetched_summary
                                    else f"http_{status}"
                                )
                                if gw_route.auth_fallback is not None:
                                    primary_upstream_status = status
                                    primary_upstream_error_detail = detail
                                    if requested_model:
                                        self.server.mark_primary_auth_disabled(
                                            requested_model, reason=detail
                                        )
                                    settle_now(0)
                                    using_auth_fallback = True
                                    auth_fallback_attempted = True
                                    auth_fallback_reason = trigger_reason
                                    retry_attempt = 0
                                    observed = StreamUsage(endpoint)
                                    continue
                                upstream_error_detail = f"{detail}; auth_fallback_rejected={gw_route.auth_fallback_error}"
                                should_terminal = self.server.record_auth_exhausted(
                                    route_key,
                                    is_subagent_gateway=is_subagent_gateway,
                                )
                                raise RelayError(
                                    gw_route.auth_fallback_error, status, terminal=should_terminal
                                )
                        if status == 402 and effective_non_terminal:
                            actual = 0
                            upstream_status = status
                            summary = (
                                prefetched_summary
                                if summary_prefetched
                                else _extract_safe_error_summary(response, self.server._secret_keys())
                            )
                            upstream_error_detail = f"http_402: {summary}" if summary else "http_402"
                            if (
                                cur_leg is not None
                                and cur_leg.pool == POOL_PERSONAL
                                and active_qcache is not None
                            ):
                                active_qcache.record_failure(status=402, summary=summary)
                            code_402 = (
                                "subagent_fallback_insufficient_credits"
                                if using_auth_fallback
                                else (
                                    "alt_worker_insufficient_credits"
                                    if (gw_route and gw_route.is_alt_worker)
                                    else "personal_quota_low"
                                )
                            )
                            raise RelayError(code_402, 402, terminal=False)
                        if status in (401, 403):
                            actual = 0
                            upstream_status = status
                            summary = (
                                prefetched_summary
                                if summary_prefetched
                                else _extract_safe_error_summary(response, self.server._secret_keys())
                            )
                            upstream_error_detail = f"http_{status}: {summary}" if summary else f"http_{status}"
                            if using_auth_fallback:
                                raise RelayError("subagent_fallback_unauthorized", status, terminal=False)
                            if non_terminal_route:
                                raise RelayError("alt_worker_unavailable", status, terminal=False)
                            if can_retry_auth:
                                auth_failures += 1
                                if auth_failures <= max_auth_retries and attempt < self.server.retries:
                                    settle_now(actual)
                                    if self.retry_auth(route, auth_failures):
                                        observed = StreamUsage(endpoint)
                                        retry_attempt += 1
                                        continue
                            should_terminal = (
                                False
                                if (cur_leg is not None and route_role in ("subagent", "alt_worker"))
                                else self.server.record_auth_exhausted(
                                    route_key,
                                    is_subagent_gateway=is_subagent_gateway,
                                )
                            )
                            raise RelayError("auth_hard_error", status, terminal=should_terminal)
                        if status == 429:
                            actual = 0
                            if (charged_attempt and gw_route is not None and gw_route.is_alt_worker
                                    and requested_model and not started and wire_bytes == 0
                                    and not any(observed.usage.values())):
                                self.server.refund_transient_attempt(
                                    requested_model, gw_route, session_id=alt_session_id
                                )
                                charged_attempt = False
                            if cur_leg is not None and subscription and not has_next_leg:
                                raise RelayError("subscription_quota_paused", 429, terminal=False)
                            if attempt < self.server.retries and (
                                using_auth_fallback
                                or self.server.can_retry_route_attempt(
                                    requested_model, gw_route, session_id=alt_session_id
                                )
                            ):
                                settle_now(actual)
                                if self.retry(response, subscription, attempt=attempt, transient=False):
                                    observed = StreamUsage(endpoint)
                                    retry_attempt += 1
                                    continue
                            code = (
                                "subagent_fallback_rate_limited"
                                if using_auth_fallback
                                else (
                                    "alt_worker_rate_limited" if non_terminal_route
                                    else ("subscription_quota_paused" if subscription else "upstream_rate_limited")
                                )
                            )
                            raise RelayError(code, 429, terminal=False)
                        if status in TRANSIENT_HTTP_STATUSES:
                            actual = 0
                            if (charged_attempt and gw_route is not None and gw_route.is_alt_worker
                                    and requested_model and not started and wire_bytes == 0
                                    and not any(observed.usage.values())):
                                self.server.refund_transient_attempt(
                                    requested_model, gw_route, session_id=alt_session_id
                                )
                                charged_attempt = False
                            if attempt < self.server.retries and (
                                using_auth_fallback
                                or self.server.can_retry_route_attempt(
                                    requested_model, gw_route, session_id=alt_session_id
                                )
                            ):
                                settle_now(actual)
                                if self.retry(response, subscription, attempt=attempt, transient=True):
                                    observed = StreamUsage(endpoint)
                                    retry_attempt += 1
                                    continue
                            raise RelayError(
                                "subagent_fallback_unavailable"
                                if using_auth_fallback
                                else ("alt_worker_unavailable" if non_terminal_route else "gateway_rejected"),
                                503 if effective_non_terminal else 502,
                                terminal=False,
                            )
                        ct = (response.getheader("Content-Type") or "").lower()
                        sse_ok = ("text/event-stream" in ct) or (subscription and not ct)
                        if status != 200 or not sse_ok:
                            upstream_status = status
                            summary = (
                                prefetched_summary
                                if summary_prefetched
                                else _extract_safe_error_summary(response, self.server._secret_keys())
                            )
                            if summary:
                                upstream_error_detail = f"http_{status}: {summary}"
                            if effective_non_terminal:
                                raise RelayError(
                                    "subagent_fallback_unavailable" if using_auth_fallback else "alt_worker_unavailable",
                                    503,
                                    terminal=False,
                                )
                            if status in (200, 404, 405, 301, 302, 307, 308):
                                reason = "upstream_content_type_mismatch" if status == 200 else "upstream_route_status"
                                raise RelayError("route_mismatch", 502, terminal=True, route_mismatch_reason=reason)
                            raise RelayError("gateway_rejected", 502)
                        expected_content_length = _parse_expected_content_length(response)
                        route_error_detail: list[str] = []
                        try:
                            prefix = self.read_route(
                                response,
                                observed,
                                pricing,
                                accepted_models=accepted_upstream,
                                non_terminal_route=effective_non_terminal,
                                secret_keys=self.server._secret_keys(),
                                error_detail=route_error_detail,
                                unavailable_code=unavail_code,
                            )
                        except RelayError as route_err:
                            if route_err.code in ("alt_worker_unavailable", "subagent_fallback_unavailable", "upstream_disconnected"):
                                actual = _settle_prestart_cost(observed, pricing, subscription, input_cap, output_cap)
                                if actual and not subscription:
                                    settled_usd += actual / 1_000_000
                                upstream_status = status
                                if route_error_detail:
                                    upstream_error_detail = route_error_detail[0]
                                permanent_sse = _is_permanent_sse_error(upstream_error_detail)
                                if (not permanent_sse and charged_attempt and gw_route is not None
                                        and gw_route.is_alt_worker and requested_model and not started
                                        and wire_bytes == 0 and not any(observed.usage.values())
                                        and not observed.generated_output and not observed.usage_invalid):
                                    self.server.refund_transient_attempt(
                                        requested_model, gw_route, session_id=alt_session_id
                                    )
                                    charged_attempt = False
                                if (
                                    cur_leg is not None
                                    and has_next_leg
                                    and not permanent_sse
                                    and not started
                                    and wire_bytes == 0
                                    and not observed.generated_output
                                    and not any(observed.usage.values())
                                ):
                                    if cur_leg.pool == POOL_PERSONAL and active_qcache is not None:
                                        active_qcache.record_failure(status=502)
                                    settle_now(actual)
                                    leg_idx += 1
                                    pool_fallback_used = True
                                    pool_fallback_reason = f"{cur_leg.pool}_sse_prestart_error"
                                    retry_attempt = 0
                                    observed = StreamUsage(endpoint)
                                    continue
                                if (not permanent_sse and attempt < self.server.retries
                                        and (
                                            using_auth_fallback
                                            or self.server.can_retry_route_attempt(
                                                requested_model, gw_route, session_id=alt_session_id
                                            )
                                        )):
                                    settle_now(actual)
                                    if self.retry(None, subscription, attempt=attempt, transient=True):
                                        observed = StreamUsage(endpoint)
                                        retry_attempt += 1
                                        continue
                            raise
                        if observed.has_model_mismatch(accepted_upstream):
                            raise RelayError("route_mismatch", 409, terminal=not effective_non_terminal,
                                             route_mismatch_reason="model_mismatch")
                        self.server.record_auth_success(route_key)
                        if cur_leg is not None:
                            self.server.set_session_pool(session_pool_key, cur_leg.pool)
                        upstream_bytes_read = len(prefix)
                        pending_buf = bytearray(prefix)
                        held_frames: list[bytes] = []
                        held_bytes = 0
                        deadline_hit = False

                        def ensure_response_started() -> None:
                            nonlocal started
                            if not started:
                                started = True
                                self.send_response_only(200)
                                self.send_header("Content-Type", "text/event-stream")
                                self.send_header("Connection", "close")
                                self.end_headers()

                        def process_pending_frames() -> None:
                            nonlocal wire_bytes, held_bytes
                            scan_pos = 0
                            for match in _SSE_FRAME_SEP.finditer(pending_buf):
                                frame_raw = bytes(pending_buf[scan_pos:match.end()])
                                scan_pos = match.end()
                                if held_frames or _is_terminal_sse_frame(frame_raw, endpoint):
                                    if held_bytes + len(frame_raw) > MAX_ROUTE_PREFIX:
                                        raise RelayError("route_mismatch", 409, terminal=not effective_non_terminal,
                                                         route_mismatch_reason="terminal_frames_too_large")
                                    held_frames.append(frame_raw)
                                    held_bytes += len(frame_raw)
                                else:
                                    ensure_response_started()
                                    self.wfile.write(frame_raw)
                                    wire_bytes += len(frame_raw)
                            if scan_pos:
                                del pending_buf[:scan_pos]

                        process_pending_frames()
                        guard = (cancel_on_disconnect(self.connection, response)
                                 if not response.isclosed() else nullcontext())
                        with guard:
                            while data := response.read1(65536):
                                upstream_bytes_read += len(data)
                                observed.feed(data)
                                if observed.has_model_mismatch(accepted_upstream):
                                    raise RelayError("route_mismatch", 409, terminal=not effective_non_terminal,
                                                     route_mismatch_reason="model_mismatch")
                                pending_buf.extend(data)
                                process_pending_frames()
                                if time.time() >= self.server.budget.deadline:
                                    deadline_hit = True
                                    break
                        http_complete = not deadline_hit and not bytes(pending_buf).strip()
                        if expected_content_length is not None and upstream_bytes_read != expected_content_length:
                            http_complete = False
                        if (not getattr(response, "chunked", False)
                                and type(getattr(response, "length", None)) is int
                                and response.length > 0):
                            http_complete = False
                        report = observed.receipt(False, http_complete=http_complete)
                        usage = report["usage"] or {}
                        if observed.usage_invalid:
                            raise RelayError("route_mismatch", 409, terminal=not effective_non_terminal,
                                             route_mismatch_reason="usage_invalid")
                        if report["stream_complete"] and {"input_tokens", "output_tokens"} <= usage.keys():
                            inputs, outputs = usage["input_tokens"], usage["output_tokens"]
                            cache = usage.get("cached_input_tokens", 0)
                            writes = usage.get("cache_write_input_tokens", 0)
                            if (
                                any(type(v) is not int or v < 0 for v in (inputs, outputs, cache, writes))
                                or cache + writes > inputs
                            ):
                                raise RelayError("route_mismatch", 409, terminal=not effective_non_terminal,
                                                 route_mismatch_reason="usage_invalid")
                            if inputs > pricing.context_window or outputs > pricing.context_window:
                                reason = ("input_context_window_exceeded" if inputs > pricing.context_window
                                          else "output_context_window_exceeded")
                                raise RelayError("route_mismatch", 409, terminal=not effective_non_terminal,
                                                 route_mismatch_reason=reason)
                            computed_actual = 0 if subscription else pricing.price(inputs, outputs, cache, writes)
                            if computed_actual > maximum:
                                if inputs > input_cap:
                                    reason = "input_cap_exceeded_over_budget"
                                elif outputs > output_cap:
                                    reason = "output_cap_exceeded_over_budget"
                                else:
                                    reason = "usage_exceeds_reservation"
                                raise RelayError("route_mismatch", 409, terminal=not effective_non_terminal,
                                                 route_mismatch_reason=reason)
                            if inputs > input_cap or outputs > output_cap:
                                token_limit_exceeded_info = {
                                    "actual_usd": computed_actual / 1_000_000,
                                    "reserved_usd": maximum / 1_000_000,
                                }
                                if inputs > input_cap:
                                    token_limit_exceeded_info.update({
                                        "input_cap": input_cap,
                                        "observed_input_tokens": inputs,
                                    })
                                if outputs > output_cap:
                                    token_limit_exceeded_info.update({
                                        "requested_output_cap": output_cap,
                                        "observed_output_tokens": outputs,
                                    })
                            actual = computed_actual
                            settled_usd += actual / 1_000_000
                            if held_frames:
                                ensure_response_started()
                                for hframe in held_frames:
                                    self.wfile.write(hframe)
                                    wire_bytes += len(hframe)
                        elif not started:
                            raise RelayError(
                                unavail_code,
                                503 if effective_non_terminal else 502,
                                terminal=False,
                            )
                        return
                except ValueError as auth_exc:
                    if not is_subscription_auth_error(auth_exc):
                        raise
                    actual = 0
                    upstream_status = 401
                    msg = " ".join(str(auth_exc).split())[:200]
                    upstream_error_detail = f"SubscriptionAuthError: {msg}" if msg else "SubscriptionAuthError"
                    if (
                        cur_leg is not None
                        and has_next_leg
                        and not started
                        and wire_bytes == 0
                        and not observed.generated_output
                        and not any(observed.usage.values())
                    ):
                        settle_now(0)
                        leg_idx += 1
                        pool_fallback_used = True
                        pool_fallback_reason = f"{cur_leg.pool}_http_401"
                        retry_attempt = 0
                        observed = StreamUsage(endpoint)
                        continue
                    auth_failures += 1
                    if auth_failures <= max_auth_retries and attempt < self.server.retries:
                        settle_now(actual)
                        if self.retry_auth(route, auth_failures):
                            observed = StreamUsage(endpoint)
                            retry_attempt += 1
                            continue
                    should_terminal = self.server.record_auth_exhausted(
                        route_key,
                        is_subagent_gateway=is_subagent_gateway,
                    )
                    raise RelayError("auth_hard_error", 401, terminal=should_terminal) from None
                except (OSError, client.HTTPException):
                    if not started:
                        actual = _settle_prestart_cost(observed, pricing, subscription, input_cap, output_cap)
                        if actual and not subscription:
                            settled_usd += actual / 1_000_000
                        if (charged_attempt and gw_route is not None and gw_route.is_alt_worker
                                and requested_model and wire_bytes == 0
                                and not any(observed.usage.values())
                                and not observed.generated_output and not observed.usage_invalid):
                            self.server.refund_transient_attempt(
                                requested_model, gw_route, session_id=alt_session_id
                            )
                            charged_attempt = False
                        if (
                            cur_leg is not None
                            and has_next_leg
                            and wire_bytes == 0
                            and not any(observed.usage.values())
                            and not observed.generated_output
                        ):
                            if cur_leg.pool == POOL_PERSONAL and active_qcache is not None:
                                active_qcache.record_failure(is_connection_error=True)
                            settle_now(actual)
                            leg_idx += 1
                            pool_fallback_used = True
                            pool_fallback_reason = f"{cur_leg.pool}_upstream_connection_error"
                            retry_attempt = 0
                            observed = StreamUsage(endpoint)
                            continue
                    if (started or attempt >= self.server.retries
                            or (
                                not using_auth_fallback
                                and not self.server.can_retry_route_attempt(
                                    requested_model, gw_route, session_id=alt_session_id
                                )
                            )):
                        raise RelayError(
                            unavail_code,
                            503 if effective_non_terminal else 502,
                            terminal=False,
                        ) from None
                    settle_now(actual)
                    if not self.retry(None, subscription, attempt=attempt, transient=True):
                        raise RelayError(
                            unavail_code,
                            503 if effective_non_terminal else 502,
                            terminal=False,
                        ) from None
                    observed = StreamUsage(endpoint)
                    retry_attempt += 1
                finally:
                    settle_now(actual)
        except (ValueError, OSError, client.HTTPException) as failure:
            error = failure if isinstance(failure, RelayError) else RelayError("model_request_unavailable", 502)
            if ((gw_route and (gw_route.non_terminal_on_failure or gw_route.is_alt_worker)) or using_auth_fallback) and error.code != "budget_exhausted":
                error = RelayError(error.code, error.status, route_mismatch_reason=error.route_mismatch_reason)
            if error.terminal:
                self.server.budget.terminal(error.code)
            if not started:
                status = error.status
                self.failure(error)
        finally:
            if acquired_fallback_slot and requested_model:
                self.server.release_fallback_slot(requested_model)
            if acquired_route_slot and requested_model:
                self.server.release_route_slot(requested_model)
            mode = "subscription" if used_subscription else "gateway"
            log_row = dict(timestamp=time.time(), request_started_at=start, method="POST", path=endpoint,
                           status=status, elapsed_ms=round(1000 * (time.time() - start)),
                           request_bytes=len(body), response_bytes=wire_bytes, attempts=attempts,
                           upstream_mode=mode, requested_model=requested_model, usd_cost=round(settled_usd, 6),
                           error=error.code if error else None, **observed.receipt(False))
            if upstream_service is not None:
                log_row["upstream_service"] = upstream_service
            log_row["upstream_dispatched"] = upstream_dispatched
            if upstream_dispatched and upstream_pool is not None:
                log_row["upstream_pool"] = upstream_pool
            elif planned_pool is not None:
                log_row["planned_pool"] = planned_pool
            if route_role is not None:
                log_row["route_role"] = route_role
            if route_mode_label is not None:
                log_row["route_mode"] = route_mode_label
            if pool_fallback_used:
                log_row["pool_fallback_used"] = True
                if pool_fallback_reason is not None:
                    log_row["pool_fallback_reason"] = pool_fallback_reason
            if using_auth_fallback:
                log_row["auth_fallback_used"] = True
                if auth_fallback_reason is not None:
                    log_row["auth_fallback_reason"] = auth_fallback_reason
            if primary_upstream_status is not None:
                log_row["primary_upstream_status"] = primary_upstream_status
            if primary_upstream_error_detail is not None:
                log_row["primary_upstream_error_detail"] = primary_upstream_error_detail
            if upstream_status is not None and error is not None:
                log_row["upstream_status"] = upstream_status
            if upstream_error_detail is not None and error is not None:
                log_row["upstream_error_detail"] = upstream_error_detail
            if error is not None and error.route_mismatch_reason is not None:
                log_row["route_mismatch_reason"] = error.route_mismatch_reason
            if token_limit_exceeded_info is not None:
                log_row["warning"] = "token_limit_exceeded_within_reservation"
                log_row["token_limit_exceeded"] = token_limit_exceeded_info
            self.server.log(log_row, rate_headers=rate_headers)

    def retry_auth(self, route, auth_failure_count: int) -> bool:
        backoffs = self.server.auth_retry_backoffs
        delay = float(backoffs[min(auth_failure_count - 1, len(backoffs) - 1)]) if backoffs else 0.0
        if time.time() + delay >= self.server.budget.deadline:
            return False
        if delay > 0:
            self.server.sleep(delay)
        _reload_route_credentials(route)
        return True

    def retry(self, response, subscription, *, attempt=0, transient=False):
        if transient:
            backoffs = self.server.retry_backoffs
            delay = float(backoffs[min(attempt, len(backoffs) - 1)]) if backoffs else 0.0
            if time.time() + delay >= self.server.budget.deadline:
                return False
            if delay > 0:
                self.server.sleep(delay)
            return True
        if subscription and response is not None:
            return self.server.fallback is not None
        delay = .25
        if response is not None:
            try:
                delay = max(delay, float(response.getheader("Retry-After") or 0))
            except ValueError:
                return False
        if delay > 3 or time.time() + delay >= self.server.budget.deadline:
            return False
        self.server.sleep(delay)
        return True

    @staticmethod
    def read_route(
        response,
        observed,
        pricing,
        *,
        accepted_models=None,
        non_terminal_route=False,
        secret_keys=(),
        error_detail=None,
        unavailable_code=None,
    ):
        prefix = bytearray()
        accepted = set(accepted_models) if accepted_models is not None else set(pricing.allowed_upstream_models)
        scan_pos = 0
        sse_error = None
        while len(prefix) < MAX_ROUTE_PREFIX:
            data = response.read1(65536)
            if not data:
                if scan_pos < len(prefix):
                    tail_raw = bytes(prefix[scan_pos:])
                    err_detail, frame_model = _inspect_sse_frame(tail_raw, observed.endpoint, secret_keys)
                    observed.feed(tail_raw)
                    observed.feed(b"\n\n")
                    if frame_model is not None and frame_model not in accepted:
                        raise RelayError("route_mismatch", 409, terminal=not non_terminal_route,
                                         route_mismatch_reason="model_mismatch")
                    if err_detail is not None and sse_error is None:
                        sse_error = err_detail
                break
            prefix.extend(data)
            confirmed = False
            for match in _SSE_FRAME_SEP.finditer(prefix, scan_pos):
                frame_raw = bytes(prefix[scan_pos:match.end()])
                scan_pos = match.end()
                err_detail, frame_model = _inspect_sse_frame(frame_raw, observed.endpoint, secret_keys)
                observed.feed(frame_raw)
                if frame_model is not None and frame_model not in accepted:
                    raise RelayError("route_mismatch", 409, terminal=not non_terminal_route,
                                     route_mismatch_reason="model_mismatch")
                if err_detail is not None and not confirmed:
                    sse_error = err_detail
                    break
                if frame_model is not None:
                    confirmed = True
            if sse_error is not None:
                break
            if confirmed:
                if scan_pos < len(prefix):
                    observed.feed(bytes(prefix[scan_pos:]))
                return bytes(prefix)
        if error_detail is not None:
            if sse_error is not None:
                error_detail.append(f"http_200_{sse_error}")
            elif not prefix:
                error_detail.append("http_200_empty_sse")
            elif observed.model:
                error_detail.append("http_200_truncated_sse")
            else:
                error_detail.append("http_200_no_model_in_sse")
        if non_terminal_route:
            raise RelayError(unavailable_code or "alt_worker_unavailable", 503, terminal=False)
        raise RelayError("upstream_disconnected", 502, terminal=False)


class ModelRelay(ThreadingUnixStreamServer):
    daemon_threads = True

    @staticmethod
    def _coerce_pool_leg(model_id, leg, *, default_pricing, default_account, default_endpoint, budget):
        if not isinstance(leg, PoolLeg):
            raise ValueError("pool_legs entries must be PoolLeg instances")
        if leg.pool not in (POOL_PERSONAL, POOL_RSI_API, POOL_SUBSCRIPTION):
            raise ValueError(f"unsupported pool leg: {leg.pool!r}")
        if leg.transport is None:
            raise ValueError(f"pool leg {leg.pool!r} requires a transport")
        leg_ep = leg.endpoint or default_endpoint
        if leg_ep is not None and leg_ep not in OUTPUT_FIELDS:
            raise ValueError(f"unsupported pool leg endpoint: {leg_ep!r}")
        is_sub = bool(leg.is_subscription or leg.pool == POOL_SUBSCRIPTION)
        if is_sub and leg_ep is not None and leg_ep != "/v1/responses":
            raise ValueError("subscription pool leg requires /v1/responses endpoint")
        up_model = leg.upstream_model.strip() if isinstance(leg.upstream_model, str) and leg.upstream_model.strip() else None
        leg_pricing = leg.pricing
        if isinstance(leg_pricing, dict):
            leg_pricing = Pricing(**leg_pricing)
        elif leg_pricing is not None and not isinstance(leg_pricing, Pricing):
            raise ValueError("pool leg pricing must be a Pricing instance or mapping")
        if leg_pricing is None:
            leg_pricing = default_pricing
            target_m = up_model or model_id
            if target_m and target_m not in leg_pricing.allowed_request_models:
                leg_pricing = dc_replace(
                    leg_pricing,
                    allowed_models=tuple(dict.fromkeys((*leg_pricing.allowed_models, target_m))),
                    accepted_models=tuple(dict.fromkeys((*leg_pricing.accepted_models, target_m))),
                )
        else:
            target_m = up_model or model_id
            if target_m and target_m not in leg_pricing.allowed_request_models:
                leg_pricing = dc_replace(
                    leg_pricing,
                    allowed_models=tuple(dict.fromkeys((*leg_pricing.allowed_models, target_m))),
                    accepted_models=tuple(dict.fromkeys((*leg_pricing.accepted_models, target_m))),
                )
        leg_account = leg.account or default_account
        if leg_account not in budget.account_limit:
            raise ValueError(f"pool leg account {leg_account!r} is not registered in budget")
        return PoolLeg(
            pool=leg.pool,
            transport=leg.transport,
            upstream_model=up_model,
            pricing=leg_pricing,
            account=leg_account,
            endpoint=leg_ep,
            service_label=leg.service_label or POOL_SERVICE_LABELS.get(leg.pool),
            is_subscription=is_sub,
            max_concurrent_calls=leg.max_concurrent_calls,
        )

    @staticmethod
    def _coerce_gateway_route(model_id, spec, budget):
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("routed gateway model ID must be a non-empty string")
        raw_pool_legs: tuple[PoolLeg, ...] = ()
        if isinstance(spec, ModelGatewayRoute):
            raw_pool_legs = tuple(spec.pool_legs or ())
            transport = spec.transport if spec.transport is not None else (raw_pool_legs[0].transport if raw_pool_legs else None)
            pricing, account, route_endpoint = spec.pricing, spec.account, spec.endpoint
            if spec.max_transient_refunds is not None and (
                type(spec.max_transient_refunds) is not int or spec.max_transient_refunds < 0
            ):
                raise ValueError("max_transient_refunds must be a nonnegative integer")
            extra_route_kwargs = {
                "caller_scope": spec.caller_scope,
                "max_calls_per_run": spec.max_calls_per_run,
                "max_concurrent_calls": spec.max_concurrent_calls,
                "min_remaining_total_credits": spec.min_remaining_total_credits,
                "quota_probe_url": spec.quota_probe_url,
                "quota_probe_fn": spec.quota_probe_fn,
                "forbidden_endpoints": tuple(spec.forbidden_endpoints or ()),
                "non_terminal_on_failure": bool(spec.non_terminal_on_failure or spec.is_alt_worker),
                "is_alt_worker": bool(spec.is_alt_worker),
                "director_token": spec.director_token,
                "max_transient_refunds": spec.max_transient_refunds,
                "service_label": spec.service_label,
                "auth_fallback": spec.auth_fallback,
                "auth_fallback_error": spec.auth_fallback_error,
                "role": spec.role,
                "route_mode": spec.route_mode,
                "personal_reserve_credits": spec.personal_reserve_credits,
                "personal_reserve_explicit": bool(spec.personal_reserve_explicit),
                "personal_hysteresis_credits": int(spec.personal_hysteresis_credits),
                "quota_cache": spec.quota_cache,
            }
        elif isinstance(spec, tuple) and 1 <= len(spec) <= 4:
            padded = (*spec, None, None, None)[:4]
            transport, pricing, account, route_endpoint = padded
            extra_route_kwargs = {}
        else:
            raise ValueError("model_gateways values must be ModelGatewayRoute or (transport[, pricing[, account[, endpoint]]])")
        if transport is None:
            raise ValueError("routed gateway model requires a transport")
        if isinstance(pricing, dict):
            pricing = Pricing(**pricing)
        elif pricing is not None and not isinstance(pricing, Pricing):
            raise ValueError("routed gateway pricing must be a Pricing instance or mapping")
        if pricing is None:
            if model_id in budget.pricing.allowed_request_models:
                pricing = budget.pricing
            else:
                pricing = dc_replace(budget.pricing, allowed_models=(*budget.pricing.allowed_models, model_id))
        elif model_id not in pricing.allowed_request_models:
            raise ValueError(f"routed gateway pricing does not allow model {model_id!r}")
        resolved_account = account or budget.subagent_account or budget.account
        if resolved_account not in budget.account_limit:
            raise ValueError(f"routed gateway account {resolved_account!r} is not registered in budget")
        if route_endpoint is not None and route_endpoint not in OUTPUT_FIELDS:
            raise ValueError(f"unsupported routed gateway endpoint: {route_endpoint!r}")
        if raw_pool_legs:
            extra_route_kwargs["pool_legs"] = tuple(
                ModelRelay._coerce_pool_leg(
                    model_id,
                    leg,
                    default_pricing=pricing,
                    default_account=resolved_account,
                    default_endpoint=route_endpoint,
                    budget=budget,
                )
                for leg in raw_pool_legs
            )
        raw_fb = extra_route_kwargs.get("auth_fallback")
        if raw_fb is not None:
            if not isinstance(raw_fb, GatewayAuthFallback):
                raise ValueError("auth_fallback must be a GatewayAuthFallback instance")
            if raw_fb.transport is None:
                raise ValueError("auth_fallback requires a transport")
            if isinstance(raw_fb.transport, GatewayTransport) and not raw_fb.transport.key:
                raise ValueError("auth_fallback_unauthorized: fallback gateway requires an authorization key")
            if is_same_transport_route(transport, raw_fb.transport):
                raise ValueError("auth_fallback_same_route: fallback route must be distinct from primary gateway")
            fb_endpoint = raw_fb.endpoint or route_endpoint
            if fb_endpoint is not None and fb_endpoint not in OUTPUT_FIELDS:
                raise ValueError(f"unsupported auth_fallback endpoint: {fb_endpoint!r}")
            if route_endpoint is not None and fb_endpoint is not None and fb_endpoint != route_endpoint:
                raise ValueError("auth_fallback endpoint must match primary route endpoint")
            fb_model = raw_fb.upstream_model
            if fb_model is not None and (not isinstance(fb_model, str) or not fb_model.strip()):
                raise ValueError("auth_fallback.upstream_model must be a non-empty string or None")
            fb_pricing = raw_fb.pricing
            if isinstance(fb_pricing, dict):
                fb_pricing = Pricing(**fb_pricing)
            elif fb_pricing is not None and not isinstance(fb_pricing, Pricing):
                raise ValueError("auth_fallback pricing must be a Pricing instance or mapping")
            if fb_pricing is None:
                fb_pricing = pricing
                if fb_model and fb_model not in fb_pricing.allowed_request_models:
                    fb_pricing = dc_replace(
                        fb_pricing,
                        allowed_models=(*fb_pricing.allowed_models, fb_model),
                        accepted_models=tuple(dict.fromkeys((*fb_pricing.accepted_models, fb_model))),
                    )
            else:
                expected_fb_model = fb_model or model_id
                if expected_fb_model not in fb_pricing.allowed_request_models:
                    raise ValueError(f"auth_fallback pricing does not allow model {expected_fb_model!r}")
            fb_account = raw_fb.account or resolved_account
            if fb_account not in budget.account_limit:
                raise ValueError(f"auth_fallback account {fb_account!r} is not registered in budget")
            if raw_fb.max_concurrent_calls is not None and (
                type(raw_fb.max_concurrent_calls) is not int or raw_fb.max_concurrent_calls < 1
            ):
                raise ValueError("auth_fallback.max_concurrent_calls must be a positive integer")
            if raw_fb.min_remaining_total_credits is not None and (
                type(raw_fb.min_remaining_total_credits) is not int or raw_fb.min_remaining_total_credits < 0
            ):
                raise ValueError("auth_fallback.min_remaining_total_credits must be a nonnegative integer")
            extra_route_kwargs["auth_fallback"] = GatewayAuthFallback(
                transport=raw_fb.transport,
                service_label=str(raw_fb.service_label or "phanthy_local_api"),
                upstream_model=fb_model.strip() if isinstance(fb_model, str) else None,
                pricing=fb_pricing,
                account=fb_account,
                endpoint=fb_endpoint,
                max_concurrent_calls=raw_fb.max_concurrent_calls,
                min_remaining_total_credits=raw_fb.min_remaining_total_credits,
                quota_probe_url=raw_fb.quota_probe_url,
                quota_probe_fn=raw_fb.quota_probe_fn,
            )
        return ModelGatewayRoute(
            transport=transport,
            pricing=pricing,
            account=resolved_account,
            endpoint=route_endpoint,
            **extra_route_kwargs,
        )

    def __init__(self, path, gateway, audit_log, *, budget, subscription=None, fallback=None,
                 endpoint=None, retries=3, retry_backoffs=DEFAULT_RETRY_BACKOFFS,
                 auth_retries=DEFAULT_AUTH_RETRIES, auth_retry_backoffs=DEFAULT_AUTH_RETRY_BACKOFFS,
                 hybrid_terminal_auth_streak=HYBRID_PRIMARY_TERMINAL_STREAK,
                 sleep=time.sleep, session="gen2", cost_summary_path=None,
                 model_gateways=None, subagent_gateway=None, subagent_models=(),
                 subagent_pricing=None, subagent_account=None, subagent_endpoint=None,
                 telemetry_export_dir=None, run_id=None, run_dir=None,
                 route_state_path=None, quota_cache: PhanthyQuotaCache | None = None,
                 director_pool_legs: tuple[PoolLeg, ...] = (),
                 director_route_mode: str | None = None,
                 director_reserve_credits: int | None = None,
                 director_reserve_explicit: bool = True,
                 director_hysteresis_credits: int = DEFAULT_PERSONAL_HYSTERESIS_CREDITS,
                 pool_routing_meta: dict | None = None):
        has_director_legs = bool(director_pool_legs)
        if (not has_director_legs and (gateway is None) == (subscription is None)) or not 0 <= retries <= 5:
            raise ValueError("expected exactly one main upstream and a bounded retry count")
        if not 0 <= auth_retries <= 5 or hybrid_terminal_auth_streak < 1:
            raise ValueError("auth_retries must be in 0..5 and hybrid_terminal_auth_streak >= 1")
        if fallback and (not subscription or subscription.policy != "fallback_gateway" or not budget.fallback_account):
            raise ValueError("fallback requires an explicit gateway and budget account")
        if endpoint is not None and endpoint not in OUTPUT_FIELDS:
            raise ValueError("unsupported relay endpoint")
        parsed_backoffs = tuple(float(b) for b in (retry_backoffs or ()))
        if any(b < 0 or b != b for b in parsed_backoffs):
            raise ValueError("retry_backoffs must be nonnegative numbers")
        parsed_auth_backoffs = tuple(float(b) for b in (auth_retry_backoffs or ()))
        if any(b < 0 or b != b for b in parsed_auth_backoffs):
            raise ValueError("auth_retry_backoffs must be nonnegative numbers")
        self.gateway, self.subscription, self.fallback = gateway, subscription, fallback
        self.budget, self.endpoint, self.retries, self.session = budget, endpoint, retries, session
        self.quota_cache = quota_cache
        self.director_pool_legs: tuple[PoolLeg, ...] = tuple(
            self._coerce_pool_leg(
                budget.pricing.model,
                leg,
                default_pricing=budget.pricing,
                default_account=budget.account,
                default_endpoint=endpoint,
                budget=budget,
            )
            for leg in (director_pool_legs or ())
        )
        self.director_route_mode = director_route_mode
        self.director_reserve_credits = director_reserve_credits
        self.director_reserve_explicit = bool(director_reserve_explicit)
        self.director_hysteresis_credits = int(director_hysteresis_credits)
        self.pool_routing_meta = dict(pool_routing_meta) if isinstance(pool_routing_meta, dict) else None
        self.retry_backoffs = parsed_backoffs
        self.auth_retries = int(auth_retries)
        self.auth_retry_backoffs = parsed_auth_backoffs
        self.hybrid_terminal_auth_streak = int(hybrid_terminal_auth_streak)
        self._auth_failure_streaks: dict[str, int] = {}
        self.route_state_path = Path(route_state_path) if route_state_path is not None else None
        self._route_calls: dict[str, int] = self._load_persisted_route_calls(self.route_state_path)
        self._route_transient_refunds: dict[str, int] = self._load_persisted_int_map(
            self.route_state_path, "transient_refunds"
        )
        self._route_session_turns: dict[str, dict[str, int]] = self._load_persisted_session_turns(
            self.route_state_path
        )
        self._pool_routing_stats: dict = self._load_persisted_pool_stats(
            self.route_state_path,
            default_reserve=(
                int(self.pool_routing_meta["personal_reserve_credits"])
                if isinstance(self.pool_routing_meta, dict) and self.pool_routing_meta.get("personal_reserve_credits") is not None
                else (int(director_reserve_credits) if director_reserve_credits is not None else DEFAULT_PERSONAL_RESERVE_CREDITS)
            ),
        )
        self._session_last_pool: dict[str, str] = {}
        self._route_in_flight: dict[str, int] = {}
        self._fallback_in_flight: dict[str, int] = {}
        self._primary_auth_disabled: dict[str, str] = {}
        self._legacy_below_reserve_routes: set[str] = set()
        self._legacy_route_qcaches: dict[str, PhanthyQuotaCache] = {}
        self.sleep = sleep
        routes: dict[str, ModelGatewayRoute] = {}
        if model_gateways:
            if not isinstance(model_gateways, dict):
                raise ValueError("model_gateways must be a dict mapping model ID to route")
            for mid, spec in model_gateways.items():
                routes[mid] = self._coerce_gateway_route(mid, spec, budget)
        if subagent_gateway is not None:
            models = (subagent_models,) if isinstance(subagent_models, str) else tuple(subagent_models or ())
            if not models:
                raise ValueError("subagent_gateway requires at least one model in subagent_models")
            for mid in models:
                routes[mid] = self._coerce_gateway_route(
                    mid,
                    ModelGatewayRoute(
                        transport=subagent_gateway,
                        pricing=subagent_pricing,
                        account=subagent_account,
                        endpoint=subagent_endpoint,
                    ),
                    budget,
                )
        self.model_gateways = routes
        if self.endpoint is None:
            self.allowed_endpoints = None
        else:
            leg_eps = {
                leg.endpoint
                for gw in self.model_gateways.values()
                for leg in gw.pool_legs
                if leg.endpoint
            } | {leg.endpoint for leg in self.director_pool_legs if leg.endpoint}
            self.allowed_endpoints = frozenset(
                {self.endpoint, *(gw.endpoint for gw in self.model_gateways.values() if gw.endpoint), *leg_eps}
            )
        self.max_body_bytes = max(
            [budget.pricing.max_body_bytes]
            + [gw.pricing.max_body_bytes for gw in self.model_gateways.values() if gw.pricing]
            + [leg.pricing.max_body_bytes for leg in self.director_pool_legs if leg.pricing]
        )
        self.audit_log, self.lock = Path(audit_log), Lock()
        self.cost_summary_path = Path(cost_summary_path) if cost_summary_path is not None else None
        self._telemetry_exporter = (
            PiTelemetryExporter(
                run_id or budget.run_id,
                run_dir=run_dir,
                export_dir=telemetry_export_dir,
            )
            if telemetry_export_dir is not None
            else None
        )
        any_sub_leg = any(leg.is_subscription for leg in self.director_pool_legs) or any(
            leg.is_subscription for gw in self.model_gateways.values() for leg in gw.pool_legs
        )
        if (subscription is not None or any_sub_leg) and (self.model_gateways or gateway is not None or any(not leg.is_subscription for leg in self.director_pool_legs)):
            self.upstream_mode = "hybrid"
        elif subscription is not None or any_sub_leg:
            self.upstream_mode = "subscription"
        else:
            self.upstream_mode = "gateway"
        allowed_models = sorted(set(budget.pricing.allowed_request_models) | set(self.model_gateways.keys()))
        self._cost_state = {
            "schema": "gen2-cost-summary-v1",
            "run_id": budget.run_id,
            "upstream_mode": self.upstream_mode,
            "model": budget.pricing.model,
            "allowed_models": allowed_models,
            "requests": 0,
            "errors": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_tokens": 0,
            "cache_write_tokens": 0,
            "usd_spent": 0.0,
            "usd_budget": round(budget.max_cost / 1_000_000, 6),
            "by_model": {},
            "rate_limit_headers": {},
            "updated_at": round(time.time(), 3),
        }
        if self.pool_routing_meta is not None or self.director_pool_legs or any(gw.pool_legs for gw in self.model_gateways.values()):
            self._cost_state["pool_routing_stats"] = self._snapshot_pool_stats_locked()
        if self.cost_summary_path is not None:
            self.cost_summary_path.parent.mkdir(parents=True, exist_ok=True)
            with suppress(OSError):
                atomic_line(self.cost_summary_path, self._cost_state)
        super().__init__(str(path), RelayHandler)
        Path(path).chmod(0o600)

    @staticmethod
    def _load_persisted_pool_stats(state_path: Path | None, *, default_reserve: int = DEFAULT_PERSONAL_RESERVE_CREDITS) -> dict:
        base = {
            "reserve_credits": int(default_reserve),
            "by_role": {},
            "by_pool": {},
        }
        if state_path is None or not state_path.is_file():
            return base
        try:
            doc = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return base
        raw = doc.get("pool_routing_stats") if isinstance(doc, dict) else None
        if not isinstance(raw, dict):
            return base
        if isinstance(raw.get("by_role"), dict):
            base["by_role"] = json.loads(json.dumps(raw["by_role"]))
        if isinstance(raw.get("by_pool"), dict):
            base["by_pool"] = json.loads(json.dumps(raw["by_pool"]))
        return base

    def _snapshot_pool_stats_locked(self) -> dict:
        return json.loads(json.dumps(self._pool_routing_stats))

    def last_session_pool(self, key: str) -> str | None:
        with self.lock:
            return self._session_last_pool.get(key)

    def set_session_pool(self, key: str, pool: str) -> None:
        with self.lock:
            self._session_last_pool[key] = pool

    def record_auth_success(self, route_key: str) -> None:
        with self.lock:
            self._auth_failure_streaks[route_key] = 0

    @staticmethod
    def _load_persisted_int_map(state_path: Path | None, field: str) -> dict[str, int]:
        if state_path is None or not state_path.is_file():
            return {}
        try:
            doc = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        mapping = doc.get(field) if isinstance(doc, dict) else None
        if not isinstance(mapping, dict):
            return {}
        loaded: dict[str, int] = {}
        for key, val in mapping.items():
            if isinstance(key, str) and key and type(val) is int and val >= 0:
                loaded[key] = val
        return loaded

    @classmethod
    def _load_persisted_route_calls(cls, state_path: Path | None) -> dict[str, int]:
        return cls._load_persisted_int_map(state_path, "calls")

    @staticmethod
    def _load_persisted_session_turns(state_path: Path | None) -> dict[str, dict[str, int]]:
        if state_path is None or not state_path.is_file():
            return {}
        try:
            doc = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        raw = doc.get("session_turns") if isinstance(doc, dict) else None
        if not isinstance(raw, dict):
            return {}
        loaded: dict[str, dict[str, int]] = {}
        for model_id, sessions in raw.items():
            if not isinstance(model_id, str) or not model_id or not isinstance(sessions, dict):
                continue
            cleaned: dict[str, int] = {}
            for sid, turns in sessions.items():
                if isinstance(sid, str) and _ALT_SESSION_ID_RE.fullmatch(sid) and type(turns) is int and turns > 0:
                    cleaned[sid] = turns
            if cleaned:
                loaded[model_id] = cleaned
        return loaded

    def _persist_route_calls_locked(self) -> None:
        if self.route_state_path is None:
            return
        payload: dict[str, object] = {}
        if self.route_state_path.is_file():
            with suppress(OSError, ValueError):
                prev = json.loads(self.route_state_path.read_text(encoding="utf-8"))
                if isinstance(prev, dict):
                    payload.update(prev)
        payload["calls"] = dict(self._route_calls)
        payload["transient_refunds"] = dict(self._route_transient_refunds)
        payload["session_turns"] = {
            mid: dict(sessions) for mid, sessions in self._route_session_turns.items() if sessions
        }
        if self._pool_routing_stats.get("by_role") or self._pool_routing_stats.get("by_pool"):
            payload["pool_routing_stats"] = self._snapshot_pool_stats_locked()
        payload["updated_at"] = round(time.time(), 3)
        self.route_state_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_line(self.route_state_path, payload)
        with suppress(OSError):
            os.chmod(self.route_state_path, 0o600)

    def acquire_route_slot(
        self, model_id: str, gw: ModelGatewayRoute, *, endpoint: str, headers, session_id: str | None = None
    ) -> None:
        """Host-side admission check + concurrency slot acquisition for gated gateway routes."""
        if gw.forbidden_endpoints and endpoint in gw.forbidden_endpoints:
            raise RelayError("alt_worker_endpoint_forbidden", 403, terminal=False)
        if gw.caller_scope == "director_only":
            caller_role = (headers.get("X-RSI-Caller-Role") or "").strip().lower()
            subagent_job_id = (headers.get("X-RSI-Subagent-Job-Id") or "").strip()
            if caller_role.startswith(("subagent", "worker")) or bool(subagent_job_id):
                raise RelayError("alt_worker_director_only", 403, terminal=False)
            if gw.director_token:
                provided = (headers.get("X-RSI-Alt-Token") or "").strip()
                if not provided or not hmac.compare_digest(provided, gw.director_token):
                    raise RelayError("alt_worker_director_only", 403, terminal=False)
        eff_session_id = session_id if gw.is_alt_worker else None
        with self.lock:
            used_calls = self._route_calls.get(model_id, 0)
            sessions = self._route_session_turns.get(model_id, {})
            session_turns = sessions.get(eff_session_id, 0) if eff_session_id else 0
            is_existing_session = bool(eff_session_id and session_turns > 0)
            if not is_existing_session and gw.max_calls_per_run is not None and used_calls >= int(gw.max_calls_per_run):
                raise RelayError("alt_worker_call_cap_reached", 429, terminal=False)
            in_flight = self._route_in_flight.get(model_id, 0)
            if gw.max_concurrent_calls is not None and in_flight >= int(gw.max_concurrent_calls):
                raise RelayError("alt_worker_concurrency_limit", 429, terminal=False)
            self._route_in_flight[model_id] = in_flight + 1

    def can_retry_route_attempt(
        self, model_id: str | None, gw: ModelGatewayRoute | None, *, session_id: str | None = None
    ) -> bool:
        if gw is None or not model_id:
            return True
        eff_session_id = session_id if gw.is_alt_worker else None
        with self.lock:
            if eff_session_id:
                session_turns = self._route_session_turns.get(model_id, {}).get(eff_session_id, 0)
                if session_turns > 0:
                    return True
            if gw.max_calls_per_run is None:
                return True
            return self._route_calls.get(model_id, 0) < int(gw.max_calls_per_run)

    def charge_upstream_attempt(
        self, model_id: str, gw: ModelGatewayRoute, *, session_id: str | None = None
    ) -> bool:
        """Per-upstream-attempt /v1/quota probe + durable session/call cap charge (covers retries and Host resumes)."""
        if not gw.pool_legs and gw.min_remaining_total_credits is not None and gw.min_remaining_total_credits > 0:
            reserve = int(gw.min_remaining_total_credits)
            hyst = int(gw.personal_hysteresis_credits)
            r_key = f"{gw.role or 'alt_worker'}:{model_id}"
            if callable(gw.quota_probe_fn):
                try:
                    probe_info = gw.quota_probe_fn()
                except (OSError, ValueError, client.HTTPException):
                    raise RelayError("alt_worker_unavailable", 503, terminal=False) from None
                if isinstance(probe_info, dict) and probe_info.get("total_remaining_credits") is not None:
                    rem = int(probe_info["total_remaining_credits"])
                    with self.lock:
                        was_below = r_key in self._legacy_below_reserve_routes
                        if was_below:
                            if rem > reserve + hyst:
                                self._legacy_below_reserve_routes.discard(r_key)
                            else:
                                raise RelayError("alt_worker_quota_low", 402, terminal=False)
                        elif rem <= reserve:
                            self._legacy_below_reserve_routes.add(r_key)
                            raise RelayError("alt_worker_quota_low", 402, terminal=False)
            else:
                qcache = gw.quota_cache or self.quota_cache
                if qcache is None and gw.quota_probe_url and getattr(gw.transport, "key", None):
                    with self.lock:
                        qcache = self._legacy_route_qcaches.get(model_id)
                        if qcache is None:
                            qcache = PhanthyQuotaCache(
                                quota_url=gw.quota_probe_url,
                                key=gw.transport.key,
                                ttl_sec=DEFAULT_QUOTA_CACHE_TTL_SEC,
                            )
                            self._legacy_route_qcaches[model_id] = qcache
                if qcache is not None:
                    use_p, skip_reason, _ = qcache.should_use_personal(
                        reserve_credits=reserve,
                        reserve_explicit=bool(gw.personal_reserve_explicit),
                        hysteresis_credits=hyst,
                        route_key=r_key,
                        has_backup=False,
                    )
                    if not use_p:
                        is_quota = bool(skip_reason and (skip_reason.startswith("quota_") or "402" in skip_reason))
                        if is_quota:
                            raise RelayError("alt_worker_quota_low", 402, terminal=False)
                        raise RelayError("alt_worker_unavailable", 503, terminal=False)
        if gw.max_calls_per_run is None and not gw.is_alt_worker:
            return False
        eff_session_id = session_id if gw.is_alt_worker else None
        with self.lock:
            used_calls = self._route_calls.get(model_id, 0)
            if eff_session_id:
                sessions = self._route_session_turns.setdefault(model_id, {})
                prev_turns = sessions.get(eff_session_id, 0)
                is_new_session = prev_turns == 0
                if is_new_session and gw.max_calls_per_run is not None and used_calls >= int(gw.max_calls_per_run):
                    if not sessions:
                        self._route_session_turns.pop(model_id, None)
                    raise RelayError("alt_worker_call_cap_reached", 429, terminal=False)
                sessions[eff_session_id] = prev_turns + 1
                if is_new_session:
                    self._route_calls[model_id] = used_calls + 1
                try:
                    self._persist_route_calls_locked()
                except OSError:
                    if prev_turns:
                        sessions[eff_session_id] = prev_turns
                    else:
                        sessions.pop(eff_session_id, None)
                        if not sessions:
                            self._route_session_turns.pop(model_id, None)
                    if is_new_session:
                        if used_calls:
                            self._route_calls[model_id] = used_calls
                        else:
                            self._route_calls.pop(model_id, None)
                    raise RelayError("alt_worker_unavailable", 503, terminal=False) from None
                return True
            if gw.max_calls_per_run is not None and used_calls >= int(gw.max_calls_per_run):
                raise RelayError("alt_worker_call_cap_reached", 429, terminal=False)
            self._route_calls[model_id] = used_calls + 1
            try:
                self._persist_route_calls_locked()
            except OSError:
                if used_calls:
                    self._route_calls[model_id] = used_calls
                else:
                    self._route_calls.pop(model_id, None)
                raise RelayError("alt_worker_unavailable", 503, terminal=False) from None
            return True

    def refund_transient_attempt(
        self, model_id: str, gw: ModelGatewayRoute, *, session_id: str | None = None
    ) -> bool:
        """Refund one pre-first-packet 0-token transient failure up to the durable per-run cap."""
        if not gw.is_alt_worker:
            return False
        refund_cap = (
            DEFAULT_ALT_WORKER_MAX_TRANSIENT_REFUNDS
            if gw.max_transient_refunds is None
            else int(gw.max_transient_refunds)
        )
        if refund_cap <= 0:
            return False
        with self.lock:
            refunds_used = self._route_transient_refunds.get(model_id, 0)
            used_calls = self._route_calls.get(model_id, 0)
            if refunds_used >= refund_cap:
                return False
            if session_id:
                sessions = self._route_session_turns.get(model_id)
                prev_turns = sessions.get(session_id, 0) if sessions else 0
                if prev_turns <= 0:
                    return False
                new_turns = prev_turns - 1
                decrement_call = new_turns == 0 and used_calls > 0
                if new_turns > 0:
                    sessions[session_id] = new_turns
                else:
                    sessions.pop(session_id, None)
                    if not sessions:
                        self._route_session_turns.pop(model_id, None)
                if decrement_call:
                    self._route_calls[model_id] = used_calls - 1
                self._route_transient_refunds[model_id] = refunds_used + 1
                try:
                    self._persist_route_calls_locked()
                except OSError:
                    self._route_session_turns.setdefault(model_id, {})[session_id] = prev_turns
                    if decrement_call:
                        self._route_calls[model_id] = used_calls
                    if refunds_used:
                        self._route_transient_refunds[model_id] = refunds_used
                    else:
                        self._route_transient_refunds.pop(model_id, None)
                    return False
                return True
            if used_calls <= 0:
                return False
            self._route_calls[model_id] = used_calls - 1
            self._route_transient_refunds[model_id] = refunds_used + 1
            try:
                self._persist_route_calls_locked()
            except OSError:
                self._route_calls[model_id] = used_calls
                if refunds_used:
                    self._route_transient_refunds[model_id] = refunds_used
                else:
                    self._route_transient_refunds.pop(model_id, None)
                return False
            return True

    def release_route_slot(self, model_id: str) -> None:
        with self.lock:
            cur = self._route_in_flight.get(model_id, 0)
            if cur > 0:
                self._route_in_flight[model_id] = cur - 1

    def is_primary_auth_disabled(self, model_id: str) -> bool:
        with self.lock:
            return model_id in self._primary_auth_disabled

    def mark_primary_auth_disabled(self, model_id: str, *, reason: str | None = None) -> None:
        with self.lock:
            self._primary_auth_disabled[model_id] = str(reason or "http_401")

    def acquire_fallback_slot(self, model_id: str, fb: GatewayAuthFallback) -> None:
        with self.lock:
            in_flight = self._fallback_in_flight.get(model_id, 0)
            if fb.max_concurrent_calls is not None and in_flight >= int(fb.max_concurrent_calls):
                raise RelayError("subagent_fallback_concurrency_limit", 429, terminal=False)
            self._fallback_in_flight[model_id] = in_flight + 1

    def release_fallback_slot(self, model_id: str) -> None:
        with self.lock:
            cur = self._fallback_in_flight.get(model_id, 0)
            if cur > 0:
                self._fallback_in_flight[model_id] = cur - 1

    def check_fallback_quota(self, fb: GatewayAuthFallback) -> None:
        if fb.min_remaining_total_credits is None or fb.min_remaining_total_credits <= 0:
            return
        probe_info = None
        try:
            if callable(fb.quota_probe_fn):
                probe_info = fb.quota_probe_fn()
            elif fb.quota_probe_url and getattr(fb.transport, "key", None):
                probe_info = probe_phanthy_quota(fb.quota_probe_url, fb.transport.key)
        except _QuotaProbeHTTPError as exc:
            if exc.status in (401, 403):
                raise RelayError("subagent_fallback_unauthorized", exc.status, terminal=False) from None
            raise RelayError("subagent_fallback_unavailable", 503, terminal=False) from None
        except (OSError, ValueError, client.HTTPException):
            raise RelayError("subagent_fallback_unavailable", 503, terminal=False) from None
        if isinstance(probe_info, dict) and probe_info.get("total_remaining_credits") is not None:
            rem = int(probe_info["total_remaining_credits"])
            if rem < int(fb.min_remaining_total_credits):
                raise RelayError("subagent_fallback_quota_low", 402, terminal=False)

    def route_call_counts(self) -> dict[str, int]:
        with self.lock:
            return dict(self._route_calls)

    def route_session_turns(self) -> dict[str, dict[str, int]]:
        with self.lock:
            return {mid: dict(sessions) for mid, sessions in self._route_session_turns.items()}

    def route_transient_refund_counts(self) -> dict[str, int]:
        with self.lock:
            return dict(self._route_transient_refunds)

    def record_auth_exhausted(self, route_key: str, *, is_subagent_gateway: bool = False) -> bool:
        with self.lock:
            streak = self._auth_failure_streaks.get(route_key, 0) + 1
            self._auth_failure_streaks[route_key] = streak
        if self.upstream_mode == "hybrid":
            if is_subagent_gateway:
                return False
            return streak >= self.hybrid_terminal_auth_streak
        return True

    def _secret_keys(self) -> tuple[str, ...]:
        transports = [
            self.gateway,
            self.fallback,
            *(leg.transport for leg in self.director_pool_legs),
            *(gw.transport for gw in self.model_gateways.values()),
            *(leg.transport for gw in self.model_gateways.values() for leg in gw.pool_legs),
            *(gw.auth_fallback.transport for gw in self.model_gateways.values() if gw.auth_fallback is not None),
        ]
        secrets_list = [
            transport.key for transport in transports
            if transport is not None and getattr(transport, "key", None)
        ]
        secrets_list.extend(
            gw.director_token for gw in self.model_gateways.values()
            if gw.director_token
        )
        return tuple(dict.fromkeys(secrets_list))

    def cost_summary(self):
        with self.lock:
            out = {
                **self._cost_state,
                "allowed_models": list(self._cost_state["allowed_models"]),
                "by_model": {k: dict(v) for k, v in self._cost_state["by_model"].items()},
                "rate_limit_headers": dict(self._cost_state["rate_limit_headers"]),
            }
            if "pool_routing_stats" in self._cost_state:
                out["pool_routing_stats"] = self._snapshot_pool_stats_locked()
            return out

    def route(self, requested_model=None):
        if requested_model and requested_model in self.model_gateways:
            gw = self.model_gateways[requested_model]
            return gw.transport, gw.account, False, gw.pricing, gw.endpoint or self.endpoint
        if self.gateway:
            return self.gateway, self.budget.account, False, self.budget.pricing, self.endpoint
        if not self.subscription.quota()["low"]:
            return self.subscription, self.budget.account, True, self.budget.pricing, self.endpoint
        if self.fallback:
            return self.fallback, self.budget.fallback_account, False, self.budget.pricing, self.endpoint
        raise RelayError("subscription_quota_paused", 429)

    def log(self, row, *, rate_headers=None):
        secret_keys = self._secret_keys()
        for name in ("requested_model", "upstream_model", "upstream_response_id"):
            value = row.get(name)
            if value and not re.fullmatch(r"[A-Za-z0-9_.:/-]{1,200}", value):
                row[name] = None
            elif value and any(key in value for key in secret_keys):
                row[name] = None
        telemetry_snapshot = None
        with self.lock:
            with self.audit_log.open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            model_key = row.get("requested_model") or row.get("upstream_model") or self._cost_state["model"]
            row_mode = row.get("upstream_mode") or self.upstream_mode
            bucket = self._cost_state["by_model"].setdefault(
                model_key,
                {
                    "upstream_mode": row_mode,
                    "requests": 0,
                    "errors": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cached_tokens": 0,
                    "cache_write_tokens": 0,
                    "usd_spent": 0.0,
                },
            )
            if row.get("upstream_mode"):
                bucket["upstream_mode"] = row["upstream_mode"]
                if self.upstream_mode != "hybrid":
                    self._cost_state["upstream_mode"] = row["upstream_mode"]
            self._cost_state["requests"] += 1
            bucket["requests"] += 1
            if row.get("error"):
                self._cost_state["errors"] += 1
                bucket["errors"] += 1
            usage = row.get("usage")
            if isinstance(usage, dict):
                in_t = int(usage.get("input_tokens") or 0)
                out_t = int(usage.get("output_tokens") or 0)
                cached_t = int(usage.get("cached_input_tokens") or 0)
                write_t = int(usage.get("cache_write_input_tokens") or 0)
                self._cost_state["input_tokens"] += in_t
                self._cost_state["output_tokens"] += out_t
                self._cost_state["cached_tokens"] += cached_t
                self._cost_state["cache_write_tokens"] += write_t
                bucket["input_tokens"] += in_t
                bucket["output_tokens"] += out_t
                bucket["cached_tokens"] += cached_t
                bucket["cache_write_tokens"] += write_t
            usd_cost = float(row.get("usd_cost") or 0.0)
            self._cost_state["usd_spent"] = round(self._cost_state["usd_spent"] + usd_cost, 6)
            bucket["usd_spent"] = round(bucket["usd_spent"] + usd_cost, 6)
            row_pool = row.get("upstream_pool")
            row_role = row.get("route_role")
            row_dispatched = bool(row.get("upstream_dispatched", True))
            if (row_pool and row_dispatched) or row_role:
                if row_pool and row_dispatched:
                    p_bucket = self._pool_routing_stats["by_pool"].setdefault(
                        str(row_pool),
                        {"requests": 0, "errors": 0, "input_tokens": 0, "output_tokens": 0, "usd_spent": 0.0},
                    )
                    p_bucket["requests"] += 1
                    if row.get("error"):
                        p_bucket["errors"] += 1
                    if isinstance(usage, dict):
                        p_bucket["input_tokens"] += int(usage.get("input_tokens") or 0)
                        p_bucket["output_tokens"] += int(usage.get("output_tokens") or 0)
                    p_bucket["usd_spent"] = round(p_bucket["usd_spent"] + usd_cost, 6)
                if row_role:
                    r_bucket = self._pool_routing_stats["by_role"].setdefault(
                        str(row_role),
                        {
                            "route_mode": row.get("route_mode"),
                            "active_pool": row_pool if row_dispatched else None,
                            "calls_by_pool": {},
                            "fallbacks": 0,
                            "last_fallback_reason": None,
                            "local_rejected": 0,
                        },
                    )
                    if row.get("route_mode"):
                        r_bucket["route_mode"] = row["route_mode"]
                    if row_dispatched and row_pool:
                        r_bucket["active_pool"] = str(row_pool)
                        r_bucket["calls_by_pool"][str(row_pool)] = r_bucket["calls_by_pool"].get(str(row_pool), 0) + 1
                    elif not row_dispatched:
                        r_bucket["local_rejected"] = int(r_bucket.get("local_rejected") or 0) + 1
                    if row_dispatched and row.get("pool_fallback_used"):
                        r_bucket["fallbacks"] = int(r_bucket.get("fallbacks") or 0) + 1
                        if row.get("pool_fallback_reason"):
                            r_bucket["last_fallback_reason"] = str(row["pool_fallback_reason"])
                self._cost_state["pool_routing_stats"] = self._snapshot_pool_stats_locked()
                if self.route_state_path is not None:
                    with suppress(OSError):
                        self._persist_route_calls_locked()
            if rate_headers:
                clean_headers = {
                    k: v for k, v in rate_headers.items()
                    if not any(key in v for key in secret_keys)
                }
                if clean_headers:
                    self._cost_state["rate_limit_headers"].update(clean_headers)
            self._cost_state["updated_at"] = round(time.time(), 3)
            if self.cost_summary_path is not None:
                with suppress(OSError):
                    atomic_line(self.cost_summary_path, self._cost_state)
            if self._telemetry_exporter is not None and isinstance(usage, dict):
                telemetry_snapshot = {**row, "usage": dict(usage)}
        if telemetry_snapshot is not None:
            self._telemetry_exporter.record(telemetry_snapshot)
