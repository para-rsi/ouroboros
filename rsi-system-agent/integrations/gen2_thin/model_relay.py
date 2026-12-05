"""GPU16 model relay with reserved spend and verified streamed routes."""

from contextlib import closing, contextmanager, nullcontext, suppress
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

from gen2_harness.model_relay import cancel_on_disconnect
from gen2_harness.relay_stream import StreamUsage

from integrations.gen2_ops.subscription_auth import SubscriptionAuthError

from .model_budget import OUTPUT_FIELDS, RelayError, RequestBudget

MAX_ROUTE_PREFIX = 1024 * 1024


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
        if endpoint not in OUTPUT_FIELDS or (self.server.endpoint and endpoint != self.server.endpoint):
            self.failure(RelayError("route_mismatch", 409, terminal=True))
            self.server.budget.terminal("route_mismatch")
            return
        status, error, attempts = 400, None, 0
        observed = StreamUsage(endpoint)
        wire_bytes = 0
        started = False
        body = b""
        try:
            sizes = self.headers.get_all("Content-Length", [])
            if len(sizes) != 1 or self.headers.get("Transfer-Encoding"):
                raise RelayError("invalid_model_framing")
            length = int(sizes[0])
            if not 0 < length <= self.server.budget.pricing.max_body_bytes:
                raise RelayError("request_too_large", 413)
            body = self.rfile.read(length)
            if len(body) != length:
                raise RelayError("incomplete_model_request")
            for attempt in range(self.server.retries + 1):
                attempts = attempt + 1
                route, account, subscription = self.server.route()
                pricing = self.server.budget.pricing
                if subscription and endpoint != "/v1/responses":
                    raise RelayError("route_mismatch", 409, terminal=True)
                safe_body, maximum, input_cap, output_cap = pricing.prepare(body, endpoint,
                                                                          uncapped_provider=subscription)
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
                        if status in (401, 403):
                            actual = 0
                            raise RelayError("auth_hard_error", status, terminal=True)
                        if status == 429:
                            actual = 0
                            if attempt < self.server.retries and self.retry(response, subscription):
                                continue
                            code = "subscription_quota_paused" if subscription else "upstream_rate_limited"
                            raise RelayError(code, 429)
                        if status != 200 or "text/event-stream" not in response.getheader("Content-Type", "").lower():
                            raise RelayError("route_mismatch" if status in (200, 404, 405, 301, 302, 307, 308)
                                             else "gateway_rejected", 502,
                                             terminal=status in (200, 404, 405, 301, 302, 307, 308))
                        prefix = self.read_route(response, observed, pricing)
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
                                if observed.model not in {pricing.model, *pricing.accepted_models}:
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
                            actual = pricing.price(inputs, outputs, cache, writes)
                        return
                except SubscriptionAuthError:
                    actual = 0
                    raise RelayError("auth_hard_error", 401, terminal=True) from None
                except (OSError, client.HTTPException):
                    if started or attempt >= self.server.retries or not self.retry(None, subscription):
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
            self.server.log(dict(timestamp=time.time(), request_started_at=start, method="POST", path=endpoint,
                                 status=status, elapsed_ms=round(1000 * (time.time() - start)),
                                 request_bytes=len(body), response_bytes=wire_bytes, attempts=attempts,
                                 error=error.code if error else None, **observed.receipt(False)))

    def retry(self, response, subscription):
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
        time.sleep(delay)
        return True

    @staticmethod
    def read_route(response, observed, pricing):
        prefix = bytearray()
        accepted = {pricing.model, *pricing.accepted_models}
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

    def __init__(self, path, gateway, audit_log, *, budget, subscription=None, fallback=None,
                 endpoint=None, retries=1, session="gen2"):
        if (gateway is None) == (subscription is None) or not 0 <= retries <= 2:
            raise ValueError("expected exactly one main upstream and a bounded retry count")
        if fallback and (not subscription or subscription.policy != "fallback_gateway" or not budget.fallback_account):
            raise ValueError("fallback requires an explicit gateway and budget account")
        self.gateway, self.subscription, self.fallback = gateway, subscription, fallback
        self.budget, self.endpoint, self.retries, self.session = budget, endpoint, retries, session
        self.audit_log, self.lock = Path(audit_log), Lock()
        super().__init__(str(path), RelayHandler)
        Path(path).chmod(0o600)

    def route(self):
        if self.gateway:
            return self.gateway, self.budget.account, False
        if not self.subscription.quota()["low"]:
            return self.subscription, self.budget.account, True
        if self.fallback:
            return self.fallback, self.budget.fallback_account, False
        raise RelayError("subscription_quota_paused", 429)

    def log(self, row):
        for name in ("upstream_model", "upstream_response_id"):
            value = row.get(name)
            if value and not re.fullmatch(r"[A-Za-z0-9_.:/-]{1,200}", value):
                row[name] = None
            if value and any(transport.key in value for transport in (self.gateway, self.fallback) if transport and transport.key):
                row[name] = None
        with self.lock, self.audit_log.open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
