"""Host-side LLM Unix-socket HTTP/SSE reverse proxy with 3-pool failover, cooldowns, and budget."""
from contextlib import contextmanager, suppress
from dataclasses import make_dataclass
import http.client, json, socket, threading, time, urllib.parse
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socketserver import ThreadingUnixStreamServer
from ._host import locked, read_json_safe, redact_text, write_object
from ._relay_support import StreamUsage
from .telemetry_export import PiTelemetryExporter
from .model_budget import Pricing, RelayError, RequestBudget
from .quota_routing import DEFAULT_PERSONAL_HYSTERESIS_CREDITS, POOL_PERSONAL, POOL_RSI_API, POOL_SUBSCRIPTION, PhanthyQuotaCache, fetch_phanthy_quota_raw, is_failover_trigger, sanitize_cross_pool_responses_body

MAX_ROUTE_PREFIX, DEFAULT_AUTH_RETRIES, HYBRID_PRIMARY_TERMINAL_STREAK = 64, 2, 2
DEFAULT_RETRY_BACKOFFS, DEFAULT_AUTH_RETRY_BACKOFFS = (0.5, 1.5, 3.0), (0.2, 0.5)
TRANSIENT_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504, 529})
SAFE_RATE_LIMIT_HEADERS = ("retry-after", "x-ratelimit-remaining-requests", "x-ratelimit-reset-requests", "x-codex-primary-used-percent")
def read_single_line_key_file(path) -> str:
    if len(lines := [ln.strip() for ln in Path(path).expanduser().read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]) != 1:
        raise ValueError(f"key file must contain exactly one non-empty line: {path}")
    return lines[0]
probe_phanthy_quota = lambda quota_url, key, *, timeout=3.0: fetch_phanthy_quota_raw(quota_url, key, timeout=timeout)
is_same_transport_route = lambda primary, fallback: getattr(primary, "origin", str(primary)).rstrip("/").lower() == getattr(fallback, "origin", str(fallback)).rstrip("/").lower()
PoolLeg = make_dataclass("PoolLeg", [("pool", str), ("transport", object), ("upstream_model", str | None, None), ("pricing", Pricing | None, None), ("account", str | None, None), ("endpoint", str | None, None), ("service_label", str | None, None), ("is_subscription", bool, False), ("max_concurrent_calls", int | None, None)], frozen=True)
GatewayAuthFallback = make_dataclass("GatewayAuthFallback", [("transport", object), ("service_label", str, "phanthy_local_api"), ("upstream_model", str | None, None), ("pricing", Pricing | None, None), ("account", str | None, None), ("endpoint", str | None, None), ("max_concurrent_calls", int | None, None), ("min_remaining_total_credits", int | None, None), ("quota_probe_url", str | None, None), ("quota_probe_fn", object | None, None)], frozen=True)
ModelGatewayRoute = make_dataclass("ModelGatewayRoute", [("transport", object | None, None), ("pricing", Pricing | None, None), ("account", str | None, None), ("endpoint", str | None, None), ("caller_scope", str | None, None), ("max_calls_per_run", int | None, None), ("max_concurrent_calls", int | None, None), ("min_remaining_total_credits", int | None, None), ("quota_probe_url", str | None, None), ("quota_probe_fn", object | None, None), ("forbidden_endpoints", tuple, ()), ("non_terminal_on_failure", bool, False), ("is_alt_worker", bool, False), ("director_token", str | None, None), ("max_transient_refunds", int | None, None), ("service_label", str | None, None), ("auth_fallback", GatewayAuthFallback | None, None), ("auth_fallback_error", str | None, None), ("role", str | None, None), ("route_mode", str | None, None), ("pool_legs", tuple, ()), ("personal_reserve_credits", int | None, None), ("personal_reserve_explicit", bool, True), ("personal_hysteresis_credits", int, DEFAULT_PERSONAL_HYSTERESIS_CREDITS), ("quota_cache", PhanthyQuotaCache | None, None), ("shared_budget", object | None, None)], frozen=True)
class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path, timeout=45):
        super().__init__("localhost", timeout=timeout)
        self.socket_path = str(path)
    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.socket_path)
class SocketTransport:
    key = None
    def __init__(self, path):
        self.path, self.origin = str(path), f"unix://{path}"
    def request(self, endpoint, body, session, timeout):
        conn = UnixHTTPConnection(self.path, timeout=timeout)
        conn.request("POST", endpoint, body=body, headers={"Content-Type": "application/json", "X-Gen2-Session": str(session or "")})
        return conn, conn.getresponse()
class GatewayTransport:
    def __init__(self, origin, key, auth_header="bearer"):
        p = urllib.parse.urlsplit(str(origin).rstrip("/"))
        if p.scheme not in ("http", "https") or not p.hostname:
            raise ValueError(f"invalid gateway origin: {origin!r}")
        self.origin, self.key, self.auth_header = str(origin).rstrip("/"), str(key or ""), str(auth_header or "bearer")
        self.scheme, self.host, self.port, self.base_path = p.scheme, p.hostname, p.port or (443 if p.scheme == "https" else 80), (p.path or "").rstrip("/")
    def request(self, endpoint, body, session, timeout):
        conn = (http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection)(self.host, self.port, timeout=timeout)
        is_x = self.auth_header.lower() == "x-api-key"
        conn.request("POST", self.base_path + endpoint, body=body, headers={"Content-Type": "application/json", **({"x-api-key" if is_x else "Authorization": self.key if is_x else f"Bearer {self.key}"} if self.key else {})})
        return conn, conn.getresponse()
class RelayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    log_message = lambda self, fmt, *args: None
    def failure(self, status: int, code: str, message: str = "") -> None:
        raw = json.dumps({"error": {"code": code, "message": message or code}}).encode("utf-8")
        self.send_response(status)
        for k, v in (("Content-Type", "application/json"), ("Content-Length", str(len(raw)))):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)
    def _stream_or_read(self, resp, *, subscription=False):
        self.send_response(resp.status)
        for hk, hv in resp.getheaders():
            if hk.lower() not in ("transfer-encoding", "connection", "content-length"):
                self.send_header(hk, hv)
        media = resp.getheader("Content-Type", "").lower()
        usage = StreamUsage()
        if "text/event-stream" in media or (subscription and not media):
            if not media:
                self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            while chunk := getattr(resp, "read1", resp.read)(8192):
                usage.feed(chunk)
                self.wfile.write(chunk)
                self.wfile.flush()
        else:
            raw = resp.read()
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            try:
                doc = json.loads(raw)
            except ValueError:
                # Gateways sometimes forward SSE under a generic media type.
                usage.feed(raw)
            else:
                if isinstance(doc, dict):
                    usage.observe(doc)
        u = usage.finalize()
        error = None
        if not u["events"]:
            error = "http_200_empty_sse"
        elif u["error"]:
            error = f"http_200_sse_error:{u['error']}"
        elif not (u["input_tokens"] or u["output_tokens"]):
            error = "http_200_missing_usage"
        return error, u["input_tokens"], u["output_tokens"], u["cached_tokens"], u["cache_write_tokens"]

    def do_POST(self) -> None:
        t0, srv, slot_key, slot_route, upstream_attempted = time.time(), self.server, None, None, False
        body = self.rfile.read(cl) if (cl := int(self.headers.get("Content-Length") or 0)) > 0 else b""
        try:
            rkey, route, ep, req_m = srv._route_request(self.path, body)
            srv._authorize_and_acquire_route(rkey, route, ep, self.headers)
            slot_key, slot_route = rkey, route
            if not (legs := srv._legs_for(rkey, route, req_m=req_m)):
                return self.failure(503, "pool_quota_paused", "all pools unavailable")
            last_st, last_err = 502, "upstream_error"
            for idx, leg in enumerate(legs):
                pr = leg.pricing or (route.pricing if route else None) or srv.budget.pricing
                routed = sanitize_cross_pool_responses_body(body, target_model=leg.upstream_model) if route and leg.upstream_model == pr.model else body
                prep_b, est, rm = pr.prepare(routed, leg.endpoint or ep, uncapped_provider=leg.is_subscription)
                if idx or leg.upstream_model:
                    prep_b = sanitize_cross_pool_responses_body(prep_b, target_model=leg.upstream_model, strip_encrypted_reasoning=idx > 0)
                max_att = (srv.retries + 1) if (len(legs) == 1 or idx == len(legs) - 1) else 1
                for att in range(max_att):
                    tkt, conn, settled = srv.budget.reserve(0 if leg.is_subscription else est, leg.account or (route.account if route else None)), None, False
                    try:
                        upstream_attempted = True
                        conn, resp = leg.transport.request("POST", ep, prep_b, {"Session-Id": srv.session, "X-Client-Request-Id": srv.session}) if leg.is_subscription else leg.transport.request(leg.endpoint or ep, prep_b, srv.session, 180.0)
                        if resp.status >= 400:
                            txt = redact_text(resp.read().decode("utf-8", "replace"), max_len=300)
                            srv.budget.settle(tkt, 0)
                            settled, last_st, last_err = True, resp.status, txt
                            if leg.pool == POOL_PERSONAL and srv.quota_cache and is_failover_trigger(resp.status, txt):
                                srv.quota_cache.record_failure(status=resp.status, summary=txt)
                            if idx + 1 < len(legs) and is_failover_trigger(resp.status, txt):
                                break
                            if resp.status in TRANSIENT_HTTP_STATUSES and att + 1 < max_att:
                                ra = resp.getheader("Retry-After") if hasattr(resp, "getheader") else None
                                srv.sleep(min(30.0, max(0.0, float(ra) if (ra and str(ra).replace(".", "", 1).isdigit()) else srv.retry_backoffs[min(att, len(srv.retry_backoffs) - 1)])))
                                continue
                            srv.log({"ts": round(t0, 3), "route": rkey, "pool": leg.pool, "model": rm, "status": resp.status, "error": txt})
                            return self.failure(resp.status, f"http_{resp.status}", txt)
                        err, inp, out, cached, cwrite = self._stream_or_read(resp, subscription=leg.is_subscription)
                        cost_m = 0 if leg.is_subscription else pr.price(inp, out, cached, cwrite)
                        srv.budget.settle(tkt, None if err and not leg.is_subscription and not (inp or out) else cost_m)
                        settled = True
                        srv.set_session_pool(rkey, leg.pool)
                        srv.log({
                            "ts": round(t0, 3), "route": rkey, "pool": leg.pool,
                            "model": leg.upstream_model or rm, "status": resp.status,
                            "input_tokens": inp, "output_tokens": out,
                            "cached_tokens": cached, "cache_write_tokens": cwrite,
                            "usage": {
                                "input_tokens": inp, "output_tokens": out,
                                "cached_input_tokens": cached, "cache_write_input_tokens": cwrite,
                                "cache_creation_input_tokens": cwrite,
                            },
                            "cost_usd": round(cost_m / 1e6, 6), "upstream_error_detail": err, "error": err,
                        })
                        return
                    finally:
                        if not settled:
                            with suppress(Exception):
                                srv.budget.settle(tkt, None)
                        if conn is not None:
                            with suppress(OSError):
                                conn.close()
            self.failure(last_st, "failover_exhausted", last_err)
        except RelayError as exc:
            self.failure(exc.status, exc.code, str(exc))
        except Exception as exc:
            self.failure(502, "relay_error", redact_text(str(exc), max_len=240))
        finally:
            if slot_key is not None:
                srv._release_route_slot(slot_key, route=slot_route, count_call=upstream_attempted)
class ModelRelay(ThreadingUnixStreamServer):
    daemon_threads = True
    def __init__(self, path, gateway, audit_log, *, budget, subscription=None, fallback=None, endpoint=None, retries=3, retry_backoffs=DEFAULT_RETRY_BACKOFFS, auth_retries=DEFAULT_AUTH_RETRIES, auth_retry_backoffs=DEFAULT_AUTH_RETRY_BACKOFFS, hybrid_terminal_auth_streak=HYBRID_PRIMARY_TERMINAL_STREAK, sleep=time.sleep, session="gen2", cost_summary_path=None, model_gateways=None, subagent_gateway=None, subagent_models=(), subagent_pricing=None, subagent_account=None, subagent_endpoint=None, telemetry_export_dir=None, run_id=None, run_dir=None, route_state_path=None, quota_cache=None, director_pool_legs=(), director_route_mode=None, director_reserve_credits=None, director_reserve_explicit=True, director_hysteresis_credits=DEFAULT_PERSONAL_HYSTERESIS_CREDITS, pool_routing_meta=None):
        self.socket_path, self.gateway, self.audit_log, self.budget, self.subscription, self.fallback, self.endpoint, self.sleep, self.session = Path(path), gateway, Path(audit_log), budget, subscription, fallback, endpoint, sleep, session
        self.retries, self.retry_backoffs = max(0, int(retries)), tuple(retry_backoffs or DEFAULT_RETRY_BACKOFFS)
        self.cost_summary_path, self.model_gateways = (Path(cost_summary_path) if cost_summary_path else None), dict(model_gateways or {})
        self.subagent_gateway, self.subagent_models, self.subagent_pricing, self.subagent_account, self.subagent_endpoint = subagent_gateway, tuple(subagent_models or ()), subagent_pricing, subagent_account, subagent_endpoint
        self.route_state_path, self.quota_cache, self.director_pool_legs = (Path(route_state_path) if route_state_path else None), quota_cache, tuple(director_pool_legs or ())
        self.director_route_mode, self.director_reserve_credits, self.director_reserve_explicit, self.director_hysteresis_credits = director_route_mode, director_reserve_credits, bool(director_reserve_explicit), int(director_hysteresis_credits)
        self.pool_routing_meta, self._lock, self._session_pools, self._route_calls, self._route_in_flight, self._primary_disabled = dict(pool_routing_meta or {}), threading.RLock(), {}, {}, {}, False
        self._stats = {"requests": 0, "errors": 0, "input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "cache_write_tokens": 0, "cost_usd": 0.0}
        self.exporter = PiTelemetryExporter(run_id, out_dir=telemetry_export_dir, run_dir=run_dir) if run_id and telemetry_export_dir else None
        self.socket_path.unlink(missing_ok=True)
        super().__init__(str(self.socket_path), RelayHandler)
        self.socket_path.chmod(0o600)
    get_request = lambda self: (super().get_request()[0], ("127.0.0.1", 0))
    last_session_pool = lambda self, key="director": self._session_pools.get(key)
    def set_session_pool(self, key: str, pool: str) -> None:
        self._session_pools[key] = pool
        if self.route_state_path:
            lp = self.route_state_path.with_suffix(self.route_state_path.suffix + ".lock")
            with locked(lp):
                cur = cur if isinstance(cur := read_json_safe(self.route_state_path, {}), dict) else {}
                cur.setdefault("session_pools", {})[key] = pool
                write_object(self.route_state_path, cur)
    is_primary_auth_disabled = lambda self: self._primary_disabled
    mark_primary_auth_disabled = lambda self: setattr(self, "_primary_disabled", True)
    record_auth_success = lambda self: setattr(self, "_primary_disabled", False)
    def route_call_counts(self) -> dict[str, int]:
        with self._lock:
            out = dict(self._route_calls)
        for k, g in self.model_gateways.items():
            if (sb := getattr(g, "shared_budget", None)) is not None:
                out[k] = sb.calls_used
        return out
    def _authorize_and_acquire_route(self, rkey: str, route: ModelGatewayRoute | None, ep: str, headers) -> None:
        if route is not None:
            if route.forbidden_endpoints and ep in route.forbidden_endpoints:
                raise RelayError("forbidden_endpoint", 403)
            if route.caller_scope == "director_only" or route.director_token:
                tok = (headers.get("X-Gen2-Director-Token") or headers.get("X-Gen2-Alt-Worker-Token") or "").strip()
                if not route.director_token or tok != route.director_token:
                    raise RelayError("unauthorized_caller_scope", 403)
            if route.shared_budget is not None:
                route.shared_budget.acquire()
                return
        with self._lock:
            inf = self._route_in_flight.get(rkey, 0)
            if route is not None and route.max_calls_per_run is not None and (self._route_calls.get(rkey, 0) + inf) >= int(route.max_calls_per_run):
                raise RelayError("route_call_limit_exceeded", 429)
            if route is not None and route.max_concurrent_calls is not None and inf >= int(route.max_concurrent_calls):
                raise RelayError("route_concurrency_limit_exceeded", 429)
            self._route_in_flight[rkey] = inf + 1
    def _release_route_slot(self, rkey: str, *, route: ModelGatewayRoute | None = None, count_call: bool = False) -> None:
        if route is not None and route.shared_budget is not None:
            route.shared_budget.release(count_call=count_call)
            return
        with self._lock:
            if (cur := self._route_in_flight.get(rkey, 0)) > 1:
                self._route_in_flight[rkey] = cur - 1
            else:
                self._route_in_flight.pop(rkey, None)
    def route(self, requested_model=None):
        if requested_model and requested_model in self.model_gateways:
            gw = self.model_gateways[requested_model]
            return gw.transport, gw.account, False, gw.pricing, gw.endpoint or self.endpoint
        if requested_model and requested_model in self.subagent_models and self.subagent_gateway:
            return self.subagent_gateway, self.subagent_account, False, self.subagent_pricing, self.subagent_endpoint or self.endpoint
        if self.gateway:
            return self.gateway, self.budget.account, False, self.budget.pricing, self.endpoint
        if self.subscription and not self.subscription.quota().get("low"):
            return self.subscription, self.budget.account, True, self.budget.pricing, self.endpoint
        if self.fallback:
            return self.fallback, self.budget.fallback_account, False, self.budget.pricing, self.endpoint
        raise RelayError("subscription_quota_paused", 429)
    def _route_request(self, path: str, body: bytes):
        req_m = ""
        with suppress(Exception):
            req_m = str(json.loads((body or b"{}").decode("utf-8")).get("model") or "").strip()
        if req_m and req_m in self.model_gateways:
            return req_m, self.model_gateways[req_m], path, req_m
        if req_m and req_m in self.subagent_models and self.subagent_gateway:
            return "subagent", ModelGatewayRoute(transport=self.subagent_gateway, pricing=self.subagent_pricing, account=self.subagent_account, endpoint=self.subagent_endpoint), path, req_m
        return "director", None, path, req_m
    def _legs_for(self, rkey: str, route: ModelGatewayRoute | None, *, req_m: str | None = None) -> list[PoolLeg]:
        legs, sub_low = list(route.pool_legs if (route and route.pool_legs) else (self.director_pool_legs if rkey == "director" else ())), bool(self.subscription is not None and self.subscription.quota().get("low"))
        if not legs:
            tr, acct, is_sub, pr, ep = self.route(req_m or None)
            legs = [PoolLeg(pool=POOL_SUBSCRIPTION if is_sub else POOL_RSI_API, transport=tr, pricing=pr, account=acct, endpoint=ep, is_subscription=is_sub)]
            if self.fallback and tr is not self.fallback:
                legs.append(PoolLeg(pool=POOL_PERSONAL if not is_sub else POOL_RSI_API, transport=getattr(self.fallback, "transport", self.fallback), upstream_model=getattr(self.fallback, "upstream_model", None), pricing=getattr(self.fallback, "pricing", None), account=getattr(self.fallback, "account", None) or self.budget.fallback_account))
        qc = route.quota_cache if (route and route.quota_cache) else self.quota_cache
        res, rexp, hyst = (route.personal_reserve_credits, route.personal_reserve_explicit, route.personal_hysteresis_credits) if route else (self.director_reserve_credits, self.director_reserve_explicit, self.director_hysteresis_credits)
        return [leg for leg in legs if not (leg.is_subscription and sub_low) and not (leg.pool == POOL_PERSONAL and qc and not qc.should_use_personal(reserve_credits=res, reserve_explicit=rexp, hysteresis_credits=hyst, route_key=rkey, has_backup=(len(legs) > 1))[0])]
    def log(self, row: dict, *, rate_headers=None, **extra) -> None:
        row = {**row, **extra, **({"rate_headers": rate_headers} if rate_headers else {})}
        with self._lock:
            self._stats["requests"] += 1
            self._route_calls[row.get("route", "director")] = self._route_calls.get(row.get("route", "director"), 0) + 1
            for k in ("input_tokens", "output_tokens", "cached_tokens", "cache_write_tokens"):
                self._stats[k] += int(row.get(k) or 0)
            self._stats["cost_usd"] = round(self._stats["cost_usd"] + float(row.get("cost_usd") or 0.0), 6)
            if row.get("error") or int(row.get("status") or 200) >= 400:
                self._stats["errors"] += 1
            self.audit_log.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.cost_summary_path and write_object(self.cost_summary_path, self.cost_summary())
            if self.exporter and row.get("usage"):
                with suppress(OSError):
                    self.exporter.append_row(row)
    def cost_summary(self) -> dict:
        with self._lock:
            st = dict(self._stats)
        bst = self.budget.status() if self.budget else {}
        return {**st, "usd_spent": bst.get("usd_spent", st["cost_usd"]), "usd_budget": bst.get("usd_budget")}
    summary = cost_summary
@contextmanager
def serve(server):
    t = threading.Thread(target=server.serve_forever, daemon=True, name="gen2-model-relay")
    t.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2)
