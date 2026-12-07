"""GPU16 model relay with reserved spend and verified streamed routes."""

from contextlib import closing, contextmanager, nullcontext, suppress
from dataclasses import dataclass, replace as dc_replace
from http import client
from http.server import BaseHTTPRequestHandler
import json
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
from .telemetry_export import PiTelemetryExporter

MAX_ROUTE_PREFIX = 1024 * 1024
DEFAULT_RETRY_BACKOFFS = (2.0, 6.0, 15.0)
DEFAULT_AUTH_RETRIES = 2
DEFAULT_AUTH_RETRY_BACKOFFS = (1.0, 3.0)
HYBRID_PRIMARY_TERMINAL_STREAK = 2
TRANSIENT_HTTP_STATUSES = frozenset({502, 503, 504})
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
    if not raw:
        return None
    text = " ".join(raw.decode("utf-8", errors="replace").split())
    for key in secret_keys:
        if key:
            text = text.replace(key, "[REDACTED]")
    text = re.sub(r"(?i)(bearer\s+)\S+", r"\1[REDACTED]", text)
    text = re.sub(r"\b(?:sk-|eyJ)[A-Za-z0-9._-]{8,}", "[REDACTED]", text)
    text = text.strip()
    if not text:
        return None
    return text[:max_chars]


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


@dataclass(frozen=True)
class ModelGatewayRoute:
    """Explicit gateway upstream route for a specific requested model ID."""
    transport: object
    pricing: Pricing | None = None
    account: str | None = None
    endpoint: str | None = None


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


class RelayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 45

    def log_message(self, *_):
        pass

    def send_error(self, code, *_):
        self.failure(RelayError("invalid_model_request", code))

    def failure(self, error):
        body = json.dumps({"error": {"type": error.code, "code": error.code, "message": error.code}}).encode()
        with suppress(OSError):
            self.send_response_only(error.status)
            self.send_header("Connection", "close")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def do_POST(self):
        self.close_connection = True
        start = time.time()
        endpoint = "/v1/responses" if self.path == "/v1/codex/responses" else self.path
        if endpoint not in OUTPUT_FIELDS or (self.server.allowed_endpoints and endpoint not in self.server.allowed_endpoints):
            self.failure(RelayError("route_mismatch", 409, terminal=True))
            self.server.budget.terminal("route_mismatch")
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
        auth_failures = 0
        max_auth_retries = min(self.server.auth_retries, self.server.retries)
        is_subagent_gateway = False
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
            for attempt in range(self.server.retries + 1):
                attempts = attempt + 1
                route, account, subscription, pricing, route_endpoint = self.server.route(requested_model)
                used_subscription = bool(subscription)
                route_key = (
                    f"gateway:{requested_model}"
                    if is_subagent_gateway
                    else ("subscription" if subscription else "gateway")
                )
                if (route_endpoint and endpoint != route_endpoint) or (subscription and endpoint != "/v1/responses"):
                    raise RelayError("route_mismatch", 409, terminal=True)
                safe_body, maximum, input_cap, output_cap = pricing.prepare(body, endpoint,
                                                                          uncapped_provider=subscription)
                accepted_upstream = (
                    {requested_model, *pricing.accepted_models, *default_accepted_upstream_models(requested_model)}
                    if requested_model
                    else set(pricing.allowed_upstream_models)
                )
                ticket = self.server.budget.reserve(maximum, account)
                actual = None
                try:
                    left = self.server.budget.deadline - time.time()
                    if left <= 0:
                        actual = 0
                        raise RelayError("budget_exhausted", 429, terminal=True)
                    conn, response = route.request(endpoint, safe_body, self.server.session, min(left, 60))
                    with closing(conn), response:
                        status = response.status
                        hdrs = _extract_safe_rate_headers(response)
                        if hdrs:
                            rate_headers.update(hdrs)
                        if status in (401, 403):
                            actual = 0
                            upstream_status = status
                            summary = _extract_safe_error_summary(response, self.server._secret_keys())
                            upstream_error_detail = f"http_{status}: {summary}" if summary else f"http_{status}"
                            can_retry_auth = bool(
                                subscription or callable(getattr(route, "reload_credentials", None))
                            )
                            if can_retry_auth:
                                auth_failures += 1
                                if (auth_failures <= max_auth_retries
                                        and attempt < self.server.retries
                                        and self.retry_auth(route, auth_failures)):
                                    observed = StreamUsage(endpoint)
                                    continue
                            should_terminal = self.server.record_auth_exhausted(
                                route_key,
                                is_subagent_gateway=is_subagent_gateway,
                            )
                            raise RelayError("auth_hard_error", status, terminal=should_terminal)
                        if status == 429:
                            actual = 0
                            if attempt < self.server.retries and self.retry(response, subscription, attempt=attempt, transient=False):
                                observed = StreamUsage(endpoint)
                                continue
                            code = "subscription_quota_paused" if subscription else "upstream_rate_limited"
                            raise RelayError(code, 429)
                        if status in TRANSIENT_HTTP_STATUSES:
                            actual = 0
                            if attempt < self.server.retries and self.retry(response, subscription, attempt=attempt, transient=True):
                                observed = StreamUsage(endpoint)
                                continue
                            raise RelayError("gateway_rejected", 502)
                        ct = (response.getheader("Content-Type") or "").lower()
                        sse_ok = ("text/event-stream" in ct) or (subscription and not ct)
                        if status != 200 or not sse_ok:
                            upstream_status = status
                            summary = _extract_safe_error_summary(response, self.server._secret_keys())
                            if summary:
                                upstream_error_detail = f"http_{status}: {summary}"
                            raise RelayError("route_mismatch" if status in (200, 404, 405, 301, 302, 307, 308)
                                             else "gateway_rejected", 502,
                                             terminal=status in (200, 404, 405, 301, 302, 307, 308))
                        prefix = self.read_route(response, observed, pricing, accepted_models=accepted_upstream)
                        self.server.record_auth_success(route_key)
                        started = True
                        self.send_response_only(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(prefix)
                        wire_bytes += len(prefix)
                        guard = (cancel_on_disconnect(self.connection, response)
                                 if not response.isclosed() else nullcontext())
                        with guard:
                            while data := response.read1(65536):
                                observed.feed(data)
                                if observed.model not in accepted_upstream:
                                    raise RelayError("route_mismatch", 409, terminal=True)
                                self.wfile.write(data)
                                wire_bytes += len(data)
                                if time.time() >= self.server.budget.deadline:
                                    break
                        report = observed.receipt(False)
                        usage = report["usage"] or {}
                        if report["stream_complete"] and {"input_tokens", "output_tokens"} <= usage.keys():
                            inputs, outputs = usage["input_tokens"], usage["output_tokens"]
                            cache = usage.get("cached_input_tokens", 0)
                            writes = usage.get("cache_write_input_tokens", 0)
                            if inputs > input_cap or outputs > output_cap or cache + writes > inputs:
                                raise RelayError("route_mismatch", 409, terminal=True)
                            actual = 0 if subscription else pricing.price(inputs, outputs, cache, writes)
                            settled_usd = 0.0 if subscription else (actual / 1_000_000)
                        return
                except ValueError as auth_exc:
                    if not is_subscription_auth_error(auth_exc):
                        raise
                    actual = 0
                    upstream_status = 401
                    msg = " ".join(str(auth_exc).split())[:200]
                    upstream_error_detail = f"SubscriptionAuthError: {msg}" if msg else "SubscriptionAuthError"
                    auth_failures += 1
                    if (auth_failures <= max_auth_retries
                            and attempt < self.server.retries
                            and self.retry_auth(route, auth_failures)):
                        observed = StreamUsage(endpoint)
                        continue
                    should_terminal = self.server.record_auth_exhausted(
                        route_key,
                        is_subagent_gateway=is_subagent_gateway,
                    )
                    raise RelayError("auth_hard_error", 401, terminal=should_terminal) from None
                except (OSError, client.HTTPException):
                    if not started:
                        actual = 0
                    if started or attempt >= self.server.retries or not self.retry(None, subscription, attempt=attempt, transient=True):
                        raise RelayError("upstream_disconnected", 502) from None
                    observed = StreamUsage(endpoint)
                finally:
                    self.server.budget.settle(ticket, actual)
        except (ValueError, OSError, client.HTTPException) as failure:
            error = failure if isinstance(failure, RelayError) else RelayError("model_request_unavailable", 502)
            if error.terminal:
                self.server.budget.terminal(error.code)
            if not started:
                status = error.status
                self.failure(error)
        finally:
            mode = "subscription" if used_subscription else "gateway"
            log_row = dict(timestamp=time.time(), request_started_at=start, method="POST", path=endpoint,
                           status=status, elapsed_ms=round(1000 * (time.time() - start)),
                           request_bytes=len(body), response_bytes=wire_bytes, attempts=attempts,
                           upstream_mode=mode, requested_model=requested_model, usd_cost=round(settled_usd, 6),
                           error=error.code if error else None, **observed.receipt(False))
            if upstream_status is not None and error is not None:
                log_row["upstream_status"] = upstream_status
            if upstream_error_detail is not None and error is not None:
                log_row["upstream_error_detail"] = upstream_error_detail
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
    def read_route(response, observed, pricing, *, accepted_models=None):
        prefix = bytearray()
        accepted = set(accepted_models) if accepted_models is not None else set(pricing.allowed_upstream_models)
        while len(prefix) < MAX_ROUTE_PREFIX:
            data = response.read1(65536)
            if not data:
                break
            prefix.extend(data)
            observed.feed(data)
            if observed.model:
                if observed.model not in accepted:
                    raise RelayError("route_mismatch", 409, terminal=True)
                return bytes(prefix)
        raise RelayError("route_mismatch", 409, terminal=True)


class ModelRelay(ThreadingUnixStreamServer):
    daemon_threads = True

    @staticmethod
    def _coerce_gateway_route(model_id, spec, budget):
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("routed gateway model ID must be a non-empty string")
        if isinstance(spec, ModelGatewayRoute):
            transport, pricing, account, route_endpoint = spec.transport, spec.pricing, spec.account, spec.endpoint
        elif isinstance(spec, tuple) and 1 <= len(spec) <= 4:
            padded = (*spec, None, None, None)[:4]
            transport, pricing, account, route_endpoint = padded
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
        return ModelGatewayRoute(transport=transport, pricing=pricing, account=resolved_account, endpoint=route_endpoint)

    def __init__(self, path, gateway, audit_log, *, budget, subscription=None, fallback=None,
                 endpoint=None, retries=3, retry_backoffs=DEFAULT_RETRY_BACKOFFS,
                 auth_retries=DEFAULT_AUTH_RETRIES, auth_retry_backoffs=DEFAULT_AUTH_RETRY_BACKOFFS,
                 hybrid_terminal_auth_streak=HYBRID_PRIMARY_TERMINAL_STREAK,
                 sleep=time.sleep, session="gen2", cost_summary_path=None,
                 model_gateways=None, subagent_gateway=None, subagent_models=(),
                 subagent_pricing=None, subagent_account=None, subagent_endpoint=None,
                 telemetry_export_dir=None, run_id=None, run_dir=None):
        if (gateway is None) == (subscription is None) or not 0 <= retries <= 5:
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
        self.retry_backoffs = parsed_backoffs
        self.auth_retries = int(auth_retries)
        self.auth_retry_backoffs = parsed_auth_backoffs
        self.hybrid_terminal_auth_streak = int(hybrid_terminal_auth_streak)
        self._auth_failure_streaks: dict[str, int] = {}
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
            self.allowed_endpoints = frozenset(
                {self.endpoint, *(gw.endpoint for gw in self.model_gateways.values() if gw.endpoint)}
            )
        self.max_body_bytes = max(
            [budget.pricing.max_body_bytes]
            + [gw.pricing.max_body_bytes for gw in self.model_gateways.values() if gw.pricing]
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
        if subscription is not None and self.model_gateways:
            self.upstream_mode = "hybrid"
        elif subscription is not None:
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
        if self.cost_summary_path is not None:
            self.cost_summary_path.parent.mkdir(parents=True, exist_ok=True)
            with suppress(OSError):
                atomic_line(self.cost_summary_path, self._cost_state)
        super().__init__(str(path), RelayHandler)
        Path(path).chmod(0o600)

    def record_auth_success(self, route_key: str) -> None:
        with self.lock:
            self._auth_failure_streaks[route_key] = 0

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
        transports = [self.gateway, self.fallback, *(gw.transport for gw in self.model_gateways.values())]
        return tuple(dict.fromkeys(
            transport.key for transport in transports
            if transport is not None and getattr(transport, "key", None)
        ))

    def cost_summary(self):
        with self.lock:
            return {
                **self._cost_state,
                "allowed_models": list(self._cost_state["allowed_models"]),
                "by_model": {k: dict(v) for k, v in self._cost_state["by_model"].items()},
                "rate_limit_headers": dict(self._cost_state["rate_limit_headers"]),
            }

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
