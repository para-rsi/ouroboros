"""Regression tests for Item #356: Kaggle default Sol subagent 401 -> Phanthy 8789 fallback."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_thin.model_budget import Pricing, RequestBudget
from integrations.gen2_thin.model_relay import (
    GatewayAuthFallback,
    GatewayTransport,
    ModelGatewayRoute,
    ModelRelay,
    UnixHTTPConnection,
    is_same_transport_route,
    serve,
)
from integrations.gen2_thin.telemetry_export import relay_row_to_pi_record
import scripts.gen2_run as gen2_run


def _responses_sse(
    model_id: str,
    response_id: str = "resp_sol_1",
    *,
    input_tokens: int = 4352,
    output_tokens: int = 12,
    cached_tokens: int = 3840,
    text: str = "OK",
) -> bytes:
    return (
        f'data: {{"type":"response.created","response":{{"id":"{response_id}","model":"{model_id}","status":"in_progress"}}}}\n\n'
        f'data: {{"type":"response.output_text.delta","delta":"{text}"}}\n\n'
        f'data: {{"type":"response.completed","response":{{"id":"{response_id}","model":"{model_id}","status":"completed",'
        f'"usage":{{"input_tokens":{input_tokens},"output_tokens":{output_tokens},'
        f'"input_tokens_details":{{"cached_tokens":{cached_tokens},"cache_write_tokens":0}},'
        f'"output_tokens_details":{{"reasoning_tokens":0}}}}}}}}\n\n'
    ).encode("utf-8")


class _StubResp:
    def __init__(self, status: int, chunks: list[bytes], *, headers: dict[str, str] | None = None, on_mid_read=None):
        self.status = status
        self._chunks = list(chunks)
        self._headers = {k.lower(): v for k, v in (headers or {"content-type": "text/event-stream"}).items()}
        self._on_mid_read = on_mid_read
        self._read_count = 0

    def getheader(self, name, default=None):
        return self._headers.get(name.lower(), default)

    def isclosed(self):
        return not self._chunks

    def read(self, n=-1):
        data = b"".join(self._chunks)
        self._chunks.clear()
        return data if n < 0 else data[:n]

    def read1(self, n):
        self._read_count += 1
        if self._on_mid_read is not None and self._read_count == 2:
            self._on_mid_read()
        return self._chunks.pop(0) if self._chunks else b""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._chunks.clear()


class _ScriptedTransport:
    def __init__(self, origin: str, key: str, handler):
        self.origin = origin
        self.key = key
        self._handler = handler
        self.calls: list[tuple[str, dict]] = []

    def request(self, endpoint, body, session, timeout):
        parsed = json.loads(body.decode("utf-8"))
        self.calls.append((endpoint, parsed))
        return SimpleNamespace(close=lambda: None), self._handler(endpoint, parsed, len(self.calls))


class _FakeDirectorSub:
    key = None
    policy = "pause"

    def __init__(self):
        self.calls = 0

    def quota(self):
        return {"policy": "pause", "used_percent": 10.0, "pause_until": None, "low": False}

    def request(self, endpoint, body, session, timeout):
        self.calls += 1
        return SimpleNamespace(close=lambda: None), _StubResp(200, [_responses_sse("gpt-6.3-astra", f"resp_dir_{self.calls}", input_tokens=100, output_tokens=20, cached_tokens=50)])


def _post_unix(sock: Path, endpoint: str, payload: dict) -> tuple[int, dict[str, str], bytes]:
    conn = UnixHTTPConnection(sock, timeout=10)
    raw = json.dumps(payload).encode("utf-8")
    try:
        conn.request("POST", endpoint, raw, {"Content-Type": "application/json", "Content-Length": str(len(raw))})
        resp = conn.getresponse()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, resp.read()
    finally:
        conn.close()


def _make_budget(tmp_path: Path, run_id: str, *, subagent_model: str = "gpt-6.2-sol", max_requests: int = 30, deadline_offset: float = 120.0) -> RequestBudget:
    return RequestBudget(
        tmp_path / f"budget-{run_id}.sqlite",
        run_id,
        time.time() + deadline_offset,
        max_requests=max_requests,
        max_cost_usd="25.0",
        account="chatgpt-subscription",
        account_max_cost_usd="0",
        subagent_account=f"subagent-gw:{run_id}",
        subagent_account_max_cost_usd="25.0",
        max_in_flight=6,
        account_max_in_flight=6,
        subagent_model=subagent_model,
        pricing={
            "model": "gpt-6.3-astra",
            "context_window": 272000,
            "max_output_tokens": 32768,
            "input_per_million": "0",
            "output_per_million": "0",
        },
    )


def _sol_primary_pricing(model_id: str) -> Pricing:
    return Pricing(
        model=model_id,
        context_window=272000,
        max_output_tokens=32768,
        input_per_million="2.50",
        output_per_million="15.00",
        cached_input_per_million="0.25",
        cache_write_per_million="2.50",
        accepted_models=("gpt-6.2-sol",),
    )


def _sol_fallback_pricing() -> Pricing:
    return Pricing(
        model="gpt-6.2-sol",
        context_window=272000,
        max_output_tokens=32768,
        input_per_million="0",
        output_per_million="0",
        cached_input_per_million="0",
        cache_write_per_million="0",
        accepted_models=("gpt-6.2-sol",),
    )


@pytest.mark.parametrize("requested_model", ["gpt-6.2-sol", "phanrouter-PR-O-6.2-sol"])
def test_sol_primary_401_fails_over_once_and_skips_disabled_primary(tmp_path, requested_model):
    """Both bare gpt-6.2-sol and prefixed phanrouter-PR-O-6.2-sol fail over once on 401, keep model=gpt-6.2-sol, and skip disabled primary afterward."""
    budget = _make_budget(tmp_path, f"sol401-{requested_model}", subagent_model=requested_model)
    director = _FakeDirectorSub()
    primary_key = "sk-primary-blocked-key-secret-111"
    fallback_key = "phanthy-local-secret-key-222"

    primary_tx = _ScriptedTransport(
        "http://172.28.4.3:4000",
        primary_key,
        lambda _ep, _doc, _n: _StubResp(
            401,
            [f'{{"error":{{"message":"Authentication Error, Key is blocked ({primary_key})","code":"401"}}}}'.encode()],
            headers={"content-type": "application/json"},
        ),
    )
    fallback_tx = _ScriptedTransport(
        "http://127.0.0.1:8789",
        fallback_key,
        lambda _ep, doc, n: _StubResp(200, [_responses_sse(doc["model"], f"resp_phanthy_{n}")]),
    )
    quota_probes = []
    audit_log = tmp_path / "model-relay.jsonl"
    cost_path = tmp_path / "COST_SUMMARY.json"

    with TemporaryDirectory(prefix="g2-356-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock,
            None,
            audit_log,
            budget=budget,
            subscription=director,
            endpoint="/v1/responses",
            retries=0,  # Must fail over even when retries=0!
            cost_summary_path=cost_path,
            model_gateways={
                requested_model: ModelGatewayRoute(
                    transport=primary_tx,
                    pricing=_sol_primary_pricing(requested_model),
                    account=budget.subagent_account,
                    endpoint="/v1/responses",
                    service_label="primary_gateway",
                    auth_fallback=GatewayAuthFallback(
                        transport=fallback_tx,
                        service_label="phanthy_local_api",
                        upstream_model="gpt-6.2-sol",
                        pricing=_sol_fallback_pricing(),
                        account=budget.subagent_account,
                        endpoint="/v1/responses",
                        max_concurrent_calls=4,
                        min_remaining_total_credits=3000,
                        quota_probe_fn=lambda: quota_probes.append(1) or {"total_remaining_credits": 28000, "pools": {"cloud_desktop": 28000}},
                    ),
                )
            },
        )
        with serve(relay):
            # Request 1: primary 401 -> fails over once to Phanthy 8789
            s1, _, b1 = _post_unix(sock, "/v1/responses", {"model": requested_model, "stream": True, "input": "turn 1"})
            assert s1 == 200
            assert b"resp_phanthy_1" in b1

            # Request 2 & 3: confirmed-disabled primary is skipped (no repeated 401 hits!)
            s2, _, b2 = _post_unix(sock, "/v1/responses", {"model": requested_model, "stream": True, "input": "turn 2"})
            s3, _, b3 = _post_unix(sock, "/v1/responses", {"model": requested_model, "stream": True, "input": "turn 3"})
            assert s2 == 200 and b"resp_phanthy_2" in b2
            assert s3 == 200 and b"resp_phanthy_3" in b3

            # Director subscription route remains completely unaffected
            sd, _, bd = _post_unix(sock, "/v1/responses", {"model": "gpt-6.3-astra", "stream": True, "input": "director"})
            assert sd == 200 and b"resp_dir_1" in bd

    assert len(primary_tx.calls) == 1, "Primary must only be hit once, then skipped while confirmed 401-disabled"
    assert len(fallback_tx.calls) == 3
    assert all(call_doc["model"] == "gpt-6.2-sol" for _, call_doc in fallback_tx.calls)
    assert len(quota_probes) == 3
    assert budget.status()["terminal"] is None
    assert budget.status()["spent"] == 0.0  # Zero USD charged on blocked primary or credit-based Phanthy

    raw_log = audit_log.read_text(encoding="utf-8")
    assert primary_key not in raw_log
    assert fallback_key not in raw_log
    rows = [json.loads(ln) for ln in raw_log.splitlines()]
    assert rows[0]["status"] == 200
    assert rows[0]["attempts"] == 2
    assert rows[0]["requested_model"] == requested_model
    assert rows[0]["upstream_model"] == "gpt-6.2-sol"
    assert rows[0]["upstream_service"] == "phanthy_local_api"
    assert rows[0]["auth_fallback_used"] is True
    assert rows[0]["auth_fallback_reason"] == "primary_http_401"
    assert rows[0]["primary_upstream_status"] == 401
    assert "Key is blocked" in rows[0]["primary_upstream_error_detail"]
    assert "[REDACTED]" in rows[0]["primary_upstream_error_detail"]

    assert rows[1]["attempts"] == 1
    assert rows[1]["auth_fallback_used"] is True
    assert rows[1]["auth_fallback_reason"] == "primary_auth_disabled_cached"
    assert "primary_upstream_status" not in rows[1]

    # Telemetry export attributes accurately to phanthy_local_api & gpt-6.2-sol
    pi_rec = relay_row_to_pi_record("run-356", rows[0])
    assert pi_rec is not None
    assert pi_rec["message"]["provider"] == "phanthy_local_api"
    assert pi_rec["message"]["model"] == "gpt-6.2-sol"
    assert pi_rec["message"]["usage"]["totalTokens"] == 4352 + 12


def test_healthy_primary_never_invokes_fallback(tmp_path):
    """When primary succeeds with 200, fallback transport and quota probe are never called."""
    budget = _make_budget(tmp_path, "healthy-primary", subagent_model="phanrouter-PR-O-6.2-sol")
    director = _FakeDirectorSub()
    primary_tx = _ScriptedTransport(
        "http://172.28.4.3:4000",
        "sk-primary-ok",
        lambda _ep, _doc, n: _StubResp(200, [_responses_sse("gpt-6.2-sol", f"resp_primary_{n}", input_tokens=200, output_tokens=30, cached_tokens=40)]),
    )
    fallback_tx = _ScriptedTransport(
        "http://127.0.0.1:8789",
        "phanthy-key-unused",
        lambda _ep, _doc, n: _StubResp(200, [_responses_sse("gpt-6.2-sol", f"resp_fb_{n}")]),
    )
    quota_called = []
    audit_log = tmp_path / "model-relay.jsonl"

    with TemporaryDirectory(prefix="g2-356-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock,
            None,
            audit_log,
            budget=budget,
            subscription=director,
            endpoint="/v1/responses",
            model_gateways={
                "phanrouter-PR-O-6.2-sol": ModelGatewayRoute(
                    transport=primary_tx,
                    pricing=_sol_primary_pricing("phanrouter-PR-O-6.2-sol"),
                    account=budget.subagent_account,
                    endpoint="/v1/responses",
                    service_label="primary_gateway",
                    auth_fallback=GatewayAuthFallback(
                        transport=fallback_tx,
                        service_label="phanthy_local_api",
                        upstream_model="gpt-6.2-sol",
                        pricing=_sol_fallback_pricing(),
                        account=budget.subagent_account,
                        endpoint="/v1/responses",
                        min_remaining_total_credits=3000,
                        quota_probe_fn=lambda: quota_called.append(1) or {"total_remaining_credits": 28000},
                    ),
                )
            },
        )
        with serve(relay):
            st, _, body = _post_unix(sock, "/v1/responses", {"model": "phanrouter-PR-O-6.2-sol", "stream": True, "input": "ok"})
            assert st == 200
            assert b"resp_primary_1" in body

    assert len(primary_tx.calls) == 1
    assert primary_tx.calls[0][1]["model"] == "phanrouter-PR-O-6.2-sol"
    assert len(fallback_tx.calls) == 0
    assert len(quota_called) == 0
    row = json.loads(audit_log.read_text(encoding="utf-8").strip())
    assert row["upstream_service"] == "primary_gateway"
    assert "auth_fallback_used" not in row


def test_real_http_auth_header_isolation_and_secret_redaction(tmp_path):
    """Real GatewayTransport HTTP test: primary auth header never leaks to fallback; fallback uses its own key only."""
    primary_key = "sk-primary-secret-token-AAA111"
    fallback_key = "phanthy-local-secret-token-BBB222"
    seen_primary_auth: list[str | None] = []
    seen_fallback_auth: list[str | None] = []
    seen_fallback_models: list[str] = []

    class _PrimaryHandler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            seen_primary_auth.append(self.headers.get("Authorization"))
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            payload = json.dumps({"error": {"message": f"Key is blocked {primary_key}", "code": "401"}}).encode()
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    class _FallbackHandler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            if self.path == "/v1/quota":
                assert self.headers.get("Authorization") == f"Bearer {fallback_key}"
                payload = json.dumps({"environment_quotas": {"cloud_desktop": {"remaining_credits": 25000}}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            seen_fallback_auth.append(self.headers.get("Authorization"))
            length = int(self.headers.get("Content-Length", "0"))
            doc = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_fallback_models.append(doc["model"])
            sse = _responses_sse("gpt-6.2-sol", "resp_real_http_1")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)

    srv_primary = ThreadingHTTPServer(("127.0.0.1", 0), _PrimaryHandler)
    srv_fallback = ThreadingHTTPServer(("127.0.0.1", 0), _FallbackHandler)
    p_port = srv_primary.server_address[1]
    f_port = srv_fallback.server_address[1]
    t1 = threading.Thread(target=srv_primary.serve_forever, daemon=True)
    t2 = threading.Thread(target=srv_fallback.serve_forever, daemon=True)
    t1.start()
    t2.start()
    try:
        budget = _make_budget(tmp_path, "real-http-iso", subagent_model="phanrouter-PR-O-6.2-sol")
        audit_log = tmp_path / "model-relay.jsonl"
        with TemporaryDirectory(prefix="g2-356-", dir="/tmp") as sdir:
            sock = Path(sdir) / "model.sock"
            relay = ModelRelay(
                sock,
                None,
                audit_log,
                budget=budget,
                subscription=_FakeDirectorSub(),
                endpoint="/v1/responses",
                model_gateways={
                    "phanrouter-PR-O-6.2-sol": ModelGatewayRoute(
                        transport=GatewayTransport(f"http://127.0.0.1:{p_port}", primary_key, auth_header="bearer"),
                        pricing=_sol_primary_pricing("phanrouter-PR-O-6.2-sol"),
                        account=budget.subagent_account,
                        endpoint="/v1/responses",
                        service_label="primary_gateway",
                        auth_fallback=GatewayAuthFallback(
                            transport=GatewayTransport(f"http://127.0.0.1:{f_port}", fallback_key, auth_header="bearer"),
                            service_label="phanthy_local_api",
                            upstream_model="gpt-6.2-sol",
                            pricing=_sol_fallback_pricing(),
                            account=budget.subagent_account,
                            endpoint="/v1/responses",
                            min_remaining_total_credits=3000,
                            quota_probe_url=f"http://127.0.0.1:{f_port}/v1/quota",
                        ),
                    )
                },
            )
            with serve(relay):
                st, _, body = _post_unix(sock, "/v1/responses", {"model": "phanrouter-PR-O-6.2-sol", "stream": True, "input": "hi"})
                assert st == 200
                assert b"resp_real_http_1" in body
        assert seen_primary_auth == [f"Bearer {primary_key}"]
        assert seen_fallback_auth == [f"Bearer {fallback_key}"]
        assert seen_fallback_models == ["gpt-6.2-sol"]
        raw = audit_log.read_text(encoding="utf-8")
        assert primary_key not in raw
        assert fallback_key not in raw
    finally:
        srv_primary.shutdown()
        srv_fallback.shutdown()
        srv_primary.server_close()
        srv_fallback.server_close()


def test_same_route_rejected_explicitly(tmp_path):
    """Fallback pointing to the same upstream origin as primary is explicitly rejected."""
    budget = _make_budget(tmp_path, "same-route", subagent_model="gpt-6.2-sol")
    tx1 = GatewayTransport("http://127.0.0.1:8789", "key-a", auth_header="bearer")
    tx2 = GatewayTransport("http://127.0.0.1:8789", "key-b", auth_header="bearer")
    assert is_same_transport_route(tx1, tx2) is True

    with TemporaryDirectory(prefix="g2-356-", dir="/tmp") as sdir:
        with pytest.raises(ValueError, match="auth_fallback_same_route"):
            ModelRelay(
                Path(sdir) / "model.sock",
                None,
                tmp_path / "relay.jsonl",
                budget=budget,
                subscription=_FakeDirectorSub(),
                endpoint="/v1/responses",
                model_gateways={
                    "gpt-6.2-sol": ModelGatewayRoute(
                        transport=tx1,
                        pricing=_sol_primary_pricing("gpt-6.2-sol"),
                        account=budget.subagent_account,
                        endpoint="/v1/responses",
                        auth_fallback=GatewayAuthFallback(
                            transport=tx2,
                            upstream_model="gpt-6.2-sol",
                            pricing=_sol_fallback_pricing(),
                            account=budget.subagent_account,
                            endpoint="/v1/responses",
                        ),
                    )
                },
            )


def test_fallback_failures_and_resource_limits(tmp_path):
    """Verify unauthorized fallback, quota floor, 402 insufficient credits, concurrency cap, model mismatch, and non-401/post-output non-switch."""
    # 1. Fallback 401 unauthorized -> explicit failure, non-terminal to Director
    budget1 = _make_budget(tmp_path, "fb-401", subagent_model="gpt-6.2-sol")
    primary_401 = _ScriptedTransport("http://172.28.4.3:4000", "sk-p", lambda _ep, _d, _n: _StubResp(401, [b'{"error":"blocked"}'], headers={"content-type": "application/json"}))
    fb_401 = _ScriptedTransport("http://127.0.0.1:8789", "sk-f-bad", lambda _ep, _d, _n: _StubResp(401, [b'{"error":"Invalid local API key sk-f-bad"}'], headers={"content-type": "application/json"}))
    audit1 = tmp_path / "relay1.jsonl"
    with TemporaryDirectory(prefix="g2-356-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock, None, audit1, budget=budget1, subscription=_FakeDirectorSub(), endpoint="/v1/responses",
            model_gateways={
                "gpt-6.2-sol": ModelGatewayRoute(
                    transport=primary_401,
                    pricing=_sol_primary_pricing("gpt-6.2-sol"),
                    account=budget1.subagent_account,
                    endpoint="/v1/responses",
                    service_label="primary_gateway",
                    auth_fallback=GatewayAuthFallback(
                        transport=fb_401, upstream_model="gpt-6.2-sol", pricing=_sol_fallback_pricing(),
                        account=budget1.subagent_account, endpoint="/v1/responses",
                    ),
                )
            },
        )
        with serve(relay):
            st, hdrs, body = _post_unix(sock, "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "x"})
            assert st == 401
            assert json.loads(body)["error"]["code"] == "subagent_fallback_unauthorized"
            assert hdrs.get("x-should-retry") == "false"
            assert budget1.status()["terminal"] is None
    assert "sk-f-bad" not in audit1.read_text(encoding="utf-8")

    # 2. Quota floor (< 3000 credits) blocks BEFORE calling fallback inference
    budget2 = _make_budget(tmp_path, "fb-quota", subagent_model="gpt-6.2-sol")
    primary_401_2 = _ScriptedTransport("http://172.28.4.3:4000", "sk-p", lambda _ep, _d, _n: _StubResp(401, [b'{"error":"blocked"}'], headers={"content-type": "application/json"}))
    fb_ok = _ScriptedTransport("http://127.0.0.1:8789", "sk-f", lambda _ep, _d, _n: _StubResp(200, [_responses_sse("gpt-6.2-sol")]))
    with TemporaryDirectory(prefix="g2-356-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock, None, tmp_path / "relay2.jsonl", budget=budget2, subscription=_FakeDirectorSub(), endpoint="/v1/responses",
            model_gateways={
                "gpt-6.2-sol": ModelGatewayRoute(
                    transport=primary_401_2,
                    pricing=_sol_primary_pricing("gpt-6.2-sol"),
                    account=budget2.subagent_account,
                    endpoint="/v1/responses",
                    auth_fallback=GatewayAuthFallback(
                        transport=fb_ok, upstream_model="gpt-6.2-sol", pricing=_sol_fallback_pricing(),
                        account=budget2.subagent_account, endpoint="/v1/responses",
                        min_remaining_total_credits=3000,
                        quota_probe_fn=lambda: {"total_remaining_credits": 2999},
                    ),
                )
            },
        )
        with serve(relay):
            st, hdrs, body = _post_unix(sock, "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "x"})
            assert st == 402
            assert json.loads(body)["error"]["code"] == "subagent_fallback_quota_low"
            assert hdrs.get("x-should-retry") == "false"
            assert len(fb_ok.calls) == 0
            assert budget2.status()["terminal"] is None

    # 3. Fallback concurrency limit (=1) rejects 2nd in-flight request with 429 and releases cleanly
    budget3 = _make_budget(tmp_path, "fb-conc", subagent_model="gpt-6.2-sol")
    gate_entered = threading.Event()
    gate_release = threading.Event()
    primary_401_3 = _ScriptedTransport("http://172.28.4.3:4000", "sk-p", lambda _ep, _d, _n: _StubResp(401, [b'{"error":"blocked"}'], headers={"content-type": "application/json"}))

    def _slow_fb(_ep, _d, n):
        if n == 1:
            gate_entered.set()
            gate_release.wait(timeout=5.0)
        return _StubResp(200, [_responses_sse("gpt-6.2-sol", f"resp_conc_{n}")])

    fb_slow = _ScriptedTransport("http://127.0.0.1:8789", "sk-f", _slow_fb)
    with TemporaryDirectory(prefix="g2-356-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock, None, tmp_path / "relay3.jsonl", budget=budget3, subscription=_FakeDirectorSub(), endpoint="/v1/responses",
            model_gateways={
                "gpt-6.2-sol": ModelGatewayRoute(
                    transport=primary_401_3,
                    pricing=_sol_primary_pricing("gpt-6.2-sol"),
                    account=budget3.subagent_account,
                    endpoint="/v1/responses",
                    auth_fallback=GatewayAuthFallback(
                        transport=fb_slow, upstream_model="gpt-6.2-sol", pricing=_sol_fallback_pricing(),
                        account=budget3.subagent_account, endpoint="/v1/responses",
                        max_concurrent_calls=1,
                    ),
                )
            },
        )
        with serve(relay), ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_post_unix, sock, "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "r1"})
            assert gate_entered.wait(timeout=5.0)
            s2, _, b2 = _post_unix(sock, "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "r2"})
            assert s2 == 429
            assert json.loads(b2)["error"]["code"] == "subagent_fallback_concurrency_limit"
            gate_release.set()
            s1, _, b1 = f1.result(timeout=5.0)
            assert s1 == 200 and b"resp_conc_1" in b1
            # Slot released cleanly -> next request succeeds
            s3, _, b3 = _post_unix(sock, "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "r3"})
            assert s3 == 200 and b"resp_conc_2" in b3

    # 4. Primary 403 (non-401) and mid-stream disconnect after output started NEVER trigger fallback
    budget4 = _make_budget(tmp_path, "no-switch", subagent_model="gpt-6.2-sol")
    fb_never = _ScriptedTransport("http://127.0.0.1:8789", "sk-f", lambda _ep, _d, _n: _StubResp(200, [_responses_sse("gpt-6.2-sol")]))

    def _primary_403_then_midstream(_ep, _d, n):
        if n == 1:
            return _StubResp(403, [b'{"error":"forbidden"}'], headers={"content-type": "application/json"})
        first_chunk = (
            b'data: {"type":"response.created","response":{"id":"resp_part","model":"gpt-6.2-sol","status":"in_progress"}}\n\n'
            b'data: {"type":"response.output_text.delta","delta":"partial"}\n\n'
        )
        return _StubResp(200, [first_chunk, b""], on_mid_read=lambda: (_ for _ in ()).throw(OSError("mid-stream drop")))

    primary_ns = _ScriptedTransport("http://172.28.4.3:4000", "sk-p", _primary_403_then_midstream)
    with TemporaryDirectory(prefix="g2-356-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock, None, tmp_path / "relay4.jsonl", budget=budget4, subscription=_FakeDirectorSub(), endpoint="/v1/responses",
            retries=1, retry_backoffs=(0.0,),
            model_gateways={
                "gpt-6.2-sol": ModelGatewayRoute(
                    transport=primary_ns,
                    pricing=_sol_primary_pricing("gpt-6.2-sol"),
                    account=budget4.subagent_account,
                    endpoint="/v1/responses",
                    auth_fallback=GatewayAuthFallback(
                        transport=fb_never, upstream_model="gpt-6.2-sol", pricing=_sol_fallback_pricing(),
                        account=budget4.subagent_account, endpoint="/v1/responses",
                    ),
                )
            },
        )
        with serve(relay):
            s_403, _, b_403 = _post_unix(sock, "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "403"})
            assert s_403 == 403 and json.loads(b_403)["error"]["code"] == "auth_hard_error"
            s_mid, _, b_mid = _post_unix(sock, "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "mid"})
            assert s_mid == 200 and b"partial" in b_mid
    assert len(fb_never.calls) == 0, "Neither primary 403 nor mid-stream post-output error may switch to fallback"

    # 5. Fallback HTTP 402 insufficient credits, wrong upstream model, budget max_requests, and pre-wired auth_fallback_error
    budget5 = _make_budget(tmp_path, "fb-402-mm", subagent_model="gpt-6.2-sol")
    primary_401_5 = _ScriptedTransport("http://172.28.4.3:4000", "sk-p", lambda _ep, _d, _n: _StubResp(401, [b'{"error":"blocked"}'], headers={"content-type": "application/json"}))
    fb_402_then_wrong = _ScriptedTransport(
        "http://127.0.0.1:8789",
        "sk-f",
        lambda _ep, _d, n: (
            _StubResp(402, [b'{"error":{"code":"insufficient_credits"}}'], headers={"content-type": "application/json"})
            if n == 1
            else _StubResp(200, [_responses_sse("glm-5.3-flash", "resp_wrong")])
        ),
    )
    with TemporaryDirectory(prefix="g2-356-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock, None, tmp_path / "relay5.jsonl", budget=budget5, subscription=_FakeDirectorSub(), endpoint="/v1/responses",
            model_gateways={
                "gpt-6.2-sol": ModelGatewayRoute(
                    transport=primary_401_5,
                    pricing=_sol_primary_pricing("gpt-6.2-sol"),
                    account=budget5.subagent_account,
                    endpoint="/v1/responses",
                    auth_fallback=GatewayAuthFallback(
                        transport=fb_402_then_wrong, upstream_model="gpt-6.2-sol", pricing=_sol_fallback_pricing(),
                        account=budget5.subagent_account, endpoint="/v1/responses",
                    ),
                )
            },
        )
        with serve(relay):
            s_402, h_402, b_402 = _post_unix(sock, "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "c402"})
            assert s_402 == 402
            assert json.loads(b_402)["error"]["code"] == "subagent_fallback_insufficient_credits"
            assert h_402.get("x-should-retry") == "false"
            assert budget5.status()["terminal"] is None

            s_mm, _, b_mm = _post_unix(sock, "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "mm"})
            assert s_mm == 409
            assert json.loads(b_mm)["error"]["code"] == "route_mismatch"
            assert budget5.status()["terminal"] is None

    # 6. Pre-wired auth_fallback_error fails explicitly on primary 401; budget max_requests=1 enforced on failover
    budget6 = _make_budget(tmp_path, "fb-err-cap", subagent_model="gpt-6.2-sol", max_requests=1)
    primary_401_6 = _ScriptedTransport("http://172.28.4.3:4000", "sk-p", lambda _ep, _d, _n: _StubResp(401, [b'{"error":"blocked"}'], headers={"content-type": "application/json"}))
    fb_unused = _ScriptedTransport("http://127.0.0.1:8789", "sk-f", lambda _ep, _d, _n: _StubResp(200, [_responses_sse("gpt-6.2-sol")]))
    with TemporaryDirectory(prefix="g2-356-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock, None, tmp_path / "relay6.jsonl", budget=budget6, subscription=_FakeDirectorSub(), endpoint="/v1/responses",
            model_gateways={
                "gpt-6.2-sol": ModelGatewayRoute(
                    transport=primary_401_6,
                    pricing=_sol_primary_pricing("gpt-6.2-sol"),
                    account=budget6.subagent_account,
                    endpoint="/v1/responses",
                    auth_fallback=GatewayAuthFallback(
                        transport=fb_unused, upstream_model="gpt-6.2-sol", pricing=_sol_fallback_pricing(),
                        account=budget6.subagent_account, endpoint="/v1/responses",
                    ),
                )
            },
        )
        with serve(relay):
            s_cap, _, b_cap = _post_unix(sock, "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "cap"})
            assert s_cap == 429
            assert json.loads(b_cap)["error"]["code"] == "budget_exhausted"
            assert len(fb_unused.calls) == 0

    budget7 = _make_budget(tmp_path, "fb-pre-err", subagent_model="gpt-6.2-sol")
    primary_401_7 = _ScriptedTransport("http://172.28.4.3:4000", "sk-p", lambda _ep, _d, _n: _StubResp(401, [b'{"error":"blocked"}'], headers={"content-type": "application/json"}))
    with TemporaryDirectory(prefix="g2-356-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock, None, tmp_path / "relay7.jsonl", budget=budget7, subscription=_FakeDirectorSub(), endpoint="/v1/responses",
            model_gateways={
                "gpt-6.2-sol": ModelGatewayRoute(
                    transport=primary_401_7,
                    pricing=_sol_primary_pricing("gpt-6.2-sol"),
                    account=budget7.subagent_account,
                    endpoint="/v1/responses",
                    auth_fallback=None,
                    auth_fallback_error="subagent_fallback_unauthorized",
                )
            },
        )
        with serve(relay):
            s_ue, h_ue, b_ue = _post_unix(sock, "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "unauth"})
            assert s_ue == 401
            assert json.loads(b_ue)["error"]["code"] == "subagent_fallback_unauthorized"
            assert h_ue.get("x-should-retry") == "false"
            assert budget7.status()["terminal"] is None


def test_gen2_run_scoping_budget_route_and_resume_compat(tmp_path, monkeypatch):
    """Verify exact scoping in gen2_run.py: only Kaggle live default Sol gets fallback; other routes untouched; legacy resume compatible."""
    default_env = tmp_path / "rsi-lab-kaggle-provider.env"
    default_env.write_text("RSI_MODEL_BASE_URL=http://172.28.4.3:4000\nKAGGLE_PHANROUTER_API_KEY=sk-old-test-key\n", encoding="utf-8")
    os.chmod(default_env, 0o600)

    other_env = tmp_path / "rsi-research-provider.env"
    other_env.write_text("RSI_MODEL_BASE_URL=http://172.28.4.3:4000\nKAGGLE_PHANROUTER_API_KEY=sk-other-test-key\n", encoding="utf-8")
    os.chmod(other_env, 0o600)

    phanthy_key_file = tmp_path / "api-key"
    phanthy_key_file.write_text("phanthy-test-key-999\n", encoding="utf-8")
    os.chmod(phanthy_key_file, 0o600)

    monkeypatch.setattr(gen2_run, "DEFAULT_KAGGLE_SUBAGENT_GATEWAY_ENV", default_env)
    monkeypatch.setattr(gen2_run, "DEFAULT_SOL_FALLBACK_KEY_FILE", str(phanthy_key_file))
    monkeypatch.setattr(gen2_run, "validate_alt_worker_key_file_path", lambda p: str(p))

    budget_cfg = {
        "max_requests": 20,
        "max_cost_usd": "0",
        "account": "chatgpt-subscription",
        "account_max_cost_usd": "0",
        "max_in_flight": 4,
        "account_max_in_flight": 4,
        "pricing": {
            "model": "gpt-6.3-astra",
            "context_window": 272000,
            "max_output_tokens": 32768,
            "input_per_million": "0",
            "output_per_million": "0",
        },
    }

    def _args(**overrides):
        base = dict(
            task="kaggle",
            mode="live",
            _profile={"line": "kaggle-live"},
            subagent_upstream="gateway",
            subagent_gateway_env=default_env,
            subagent_auth_header="bearer",
            subagent_api_style="auto",
            subagent_max_cost_usd=250.0,
            max_concurrent_subagents=5,
            no_subagent=False,
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    # Positive: Kaggle live + default env + bare gpt-6.2-sol and prefixed phanrouter-PR-O-6.2-sol
    for sol_model in ("gpt-6.2-sol", "phanrouter-PR-O-6.2-sol"):
        route = gen2_run.resolve_subagent_upstream(
            _args(), budget_cfg, primary_model="gpt-6.3-astra", subagent_model=sol_model, run_id="r356"
        )
        fb = route.get("auth_fallback")
        assert fb is not None and fb["enabled"] is True
        assert fb["origin"] == "http://127.0.0.1:8789"
        assert fb["endpoint"] == "/v1/responses"
        assert fb["upstream_model"] == "gpt-6.2-sol"
        assert fb["key_file_ready"] is True
        assert fb["max_concurrent_calls"] == 5
        assert fb["min_remaining_total_credits"] == 3000

    # Negative scope checks: all must yield auth_fallback=None
    neg_cases = [
        ("other_gateway_env", _args(subagent_gateway_env=other_env), "gpt-6.2-sol"),
        ("non_sol_model", _args(), "phanrouter-deepseek-v4.1-flash-1017"),
        ("completions_api", _args(subagent_api_style="completions"), "gpt-6.2-sol"),
        ("darvin_line", _args(_profile={"line": "darvin"}), "gpt-6.2-sol"),
        ("research_line", _args(_profile={"line": "rsi-research"}), "gpt-6.2-sol"),
        ("replay_mode", _args(mode="replay"), "gpt-6.2-sol"),
        ("traffic_task", _args(task="traffic"), "gpt-6.2-sol"),
    ]
    for label, a, m in neg_cases:
        route = gen2_run.resolve_subagent_upstream(a, budget_cfg, primary_model="gpt-6.3-astra", subagent_model=m, run_id="r356")
        assert "auth_fallback" not in route, f"Scope leak: {label} should not enable Sol Phanthy fallback"

    # Legacy resume compatibility: frozen LAUNCH_POLICY.json without subagent_auth_fallback must NOT drift
    frozen_lp = {"mode": "live", "subagent_model": "gpt-6.2-sol", "subagent_upstream": "gateway"}
    candidate_lp = {**frozen_lp, "subagent_auth_fallback": {"enabled": True, "origin": "http://127.0.0.1:8789"}}
    gen2_run._compare_resume_launch_policy(frozen_lp, candidate_lp)

    # budget_route explicit failure wiring for same-route and missing key file
    same_origin_env = tmp_path / "same-origin.env"
    same_origin_env.write_text("RSI_MODEL_BASE_URL=http://127.0.0.1:8789\nKAGGLE_PHANROUTER_API_KEY=sk-same\n", encoding="utf-8")
    os.chmod(same_origin_env, 0o600)
    monkeypatch.setattr(gen2_run, "DEFAULT_KAGGLE_SUBAGENT_GATEWAY_ENV", same_origin_env)
    same_route = gen2_run.resolve_subagent_upstream(
        _args(subagent_gateway_env=same_origin_env), budget_cfg, primary_model="gpt-6.3-astra", subagent_model="gpt-6.2-sol", run_id="r-same"
    )
    hybrid_cfg = gen2_run.prepare_hybrid_budget_config(budget_cfg, same_route)
    br_args = SimpleNamespace(
        state_root=tmp_path / "state",
        auth_mode="gateway",
        gateway_env_file=other_env,
        auth_header="bearer",
        quota_policy="pause",
        quota_limit=0.0,
        fallback_gateway_env=None,
    )
    warns: list[str] = []
    _, _, _, _, mgw = gen2_run.budget_route(
        br_args, "r-same", time.time() + 120, hybrid_cfg,
        fixture=SimpleNamespace(key=None), subagent_route=same_route, warnings=warns,
    )
    assert mgw["gpt-6.2-sol"].auth_fallback is None
    assert mgw["gpt-6.2-sol"].auth_fallback_error == "subagent_fallback_same_route"
    assert any("matches primary" in w for w in warns)

    # Missing fallback key file -> auth_fallback_error = subagent_fallback_unauthorized
    monkeypatch.setattr(gen2_run, "DEFAULT_KAGGLE_SUBAGENT_GATEWAY_ENV", default_env)
    monkeypatch.setattr(gen2_run, "DEFAULT_SOL_FALLBACK_KEY_FILE", str(tmp_path / "missing-key"))
    unauth_route = gen2_run.resolve_subagent_upstream(
        _args(subagent_gateway_env=default_env), budget_cfg, primary_model="gpt-6.3-astra", subagent_model="gpt-6.2-sol", run_id="r-unauth"
    )
    assert unauth_route["auth_fallback"]["key_file_ready"] is False
    warns2: list[str] = []
    _, _, _, _, mgw2 = gen2_run.budget_route(
        br_args, "r-unauth", time.time() + 120, gen2_run.prepare_hybrid_budget_config(budget_cfg, unauth_route),
        fixture=SimpleNamespace(key=None), subagent_route=unauth_route, warnings=warns2,
    )
    assert mgw2["gpt-6.2-sol"].auth_fallback is None
    assert mgw2["gpt-6.2-sol"].auth_fallback_error == "subagent_fallback_unauthorized"


@pytest.mark.parametrize(
    "status,body_bytes,expected_reason",
    [
        (402, b'{"error":{"message":"insufficient_credits","code":"402"}}', "primary_http_402"),
        (400, b'{"error":{"message":"Budget has been exceeded! Current cost: 100, Max budget: 100"}}', "primary_quota_exhausted_http_400"),
        (429, b'{"error":{"code":"insufficient_quota","message":"You exceeded your current quota"}}', "primary_quota_exhausted_http_429"),
    ],
)
def test_primary_explicit_quota_exhausted_fails_over_once_and_counts_once(tmp_path, status, body_bytes, expected_reason):
    """Explicit upstream quota exhaustion (402, LiteLLM budget exceeded, insufficient_quota) fails over once and counts once."""
    budget = _make_budget(tmp_path, f"qex-{status}", subagent_model="phanrouter-PR-O-6.2-sol")
    primary_tx = _ScriptedTransport(
        "http://172.28.4.3:4000",
        "sk-p-qex",
        lambda _ep, _d, _n: _StubResp(status, [body_bytes], headers={"content-type": "application/json"}),
    )
    fallback_tx = _ScriptedTransport(
        "http://127.0.0.1:8789",
        "sk-f-qex",
        lambda _ep, doc, n: _StubResp(200, [_responses_sse(doc["model"], f"resp_qex_{n}")]),
    )
    audit_log = tmp_path / f"relay-qex-{status}.jsonl"
    cost_path = tmp_path / f"cost-qex-{status}.json"
    with TemporaryDirectory(prefix="g2-356-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock,
            None,
            audit_log,
            budget=budget,
            subscription=_FakeDirectorSub(),
            endpoint="/v1/responses",
            retries=0,
            cost_summary_path=cost_path,
            model_gateways={
                "phanrouter-PR-O-6.2-sol": ModelGatewayRoute(
                    transport=primary_tx,
                    pricing=_sol_primary_pricing("phanrouter-PR-O-6.2-sol"),
                    account=budget.subagent_account,
                    endpoint="/v1/responses",
                    service_label="primary_gateway",
                    auth_fallback=GatewayAuthFallback(
                        transport=fallback_tx,
                        service_label="phanthy_local_api",
                        upstream_model="gpt-6.2-sol",
                        pricing=_sol_fallback_pricing(),
                        account=budget.subagent_account,
                        endpoint="/v1/responses",
                        min_remaining_total_credits=3000,
                        quota_probe_fn=lambda: {"total_remaining_credits": 25000},
                    ),
                )
            },
        )
        with serve(relay):
            s1, _, b1 = _post_unix(sock, "/v1/responses", {"model": "phanrouter-PR-O-6.2-sol", "stream": True, "input": "q1"})
            assert s1 == 200 and b"resp_qex_1" in b1
            s2, _, b2 = _post_unix(sock, "/v1/responses", {"model": "phanrouter-PR-O-6.2-sol", "stream": True, "input": "q2"})
            assert s2 == 200 and b"resp_qex_2" in b2

    assert len(primary_tx.calls) == 1
    assert len(fallback_tx.calls) == 2
    assert all(doc["model"] == "gpt-6.2-sol" for _, doc in fallback_tx.calls)
    rows = [json.loads(ln) for ln in audit_log.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert rows[0]["auth_fallback_reason"] == expected_reason
    assert rows[0]["primary_upstream_status"] == status
    assert rows[1]["auth_fallback_reason"] == "primary_auth_disabled_cached"
    cost_doc = json.loads(cost_path.read_text(encoding="utf-8"))
    assert cost_doc["requests"] == 2
    assert cost_doc["usd_spent"] == 0.0
    assert cost_doc["by_model"]["phanrouter-PR-O-6.2-sol"]["requests"] == 2


def test_rate_limit_timeout_policy_reject_and_host_budget_never_switch_to_fallback(tmp_path):
    """Ordinary 429 rate limit, 503/timeout, 403/400 policy rejection, and Host budget exhaustion NEVER switch to fallback."""
    outcomes = [
        _StubResp(429, [b'{"error":{"code":"rate_limit_exceeded","message":"Too Many Requests"}}'], headers={"content-type": "application/json"}),
        _StubResp(403, [b'{"error":{"type":"permission_error","message":"policy rejected"}}'], headers={"content-type": "application/json"}),
        _StubResp(400, [b'{"error":{"type":"invalid_request_error","message":"content_policy_violation"}}'], headers={"content-type": "application/json"}),
        _StubResp(503, [b'{"error":"service overloaded"}'], headers={"content-type": "application/json"}),
        TimeoutError("upstream read timed out"),
    ]
    idx = {"i": 0}

    def _primary_handler(_ep, _doc, _n):
        item = outcomes[idx["i"]]
        idx["i"] += 1
        if isinstance(item, BaseException):
            raise item
        return item

    budget = _make_budget(tmp_path, "neg-triggers", subagent_model="gpt-6.2-sol")
    primary_tx = _ScriptedTransport("http://172.28.4.3:4000", "sk-p", _primary_handler)
    fallback_tx = _ScriptedTransport("http://127.0.0.1:8789", "sk-f", lambda _ep, _d, _n: _StubResp(200, [_responses_sse("gpt-6.2-sol")]))
    audit_log = tmp_path / "relay-neg.jsonl"

    with TemporaryDirectory(prefix="g2-356-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock,
            None,
            audit_log,
            budget=budget,
            subscription=_FakeDirectorSub(),
            endpoint="/v1/responses",
            retries=0,
            model_gateways={
                "gpt-6.2-sol": ModelGatewayRoute(
                    transport=primary_tx,
                    pricing=_sol_primary_pricing("gpt-6.2-sol"),
                    account=budget.subagent_account,
                    endpoint="/v1/responses",
                    service_label="primary_gateway",
                    auth_fallback=GatewayAuthFallback(
                        transport=fallback_tx,
                        service_label="phanthy_local_api",
                        upstream_model="gpt-6.2-sol",
                        pricing=_sol_fallback_pricing(),
                        account=budget.subagent_account,
                        endpoint="/v1/responses",
                    ),
                )
            },
        )
        with serve(relay):
            s_429, _, b_429 = _post_unix(sock, "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "rl"})
            assert s_429 == 429 and json.loads(b_429)["error"]["code"] == "upstream_rate_limited"

            s_403, _, b_403 = _post_unix(sock, "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "pol403"})
            assert s_403 == 403 and json.loads(b_403)["error"]["code"] == "auth_hard_error"

            s_400, _, b_400 = _post_unix(sock, "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "pol400"})
            assert s_400 == 502 and json.loads(b_400)["error"]["code"] == "gateway_rejected"

            s_503, _, b_503 = _post_unix(sock, "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "503"})
            assert s_503 == 502 and json.loads(b_503)["error"]["code"] == "gateway_rejected"

            s_to, _, b_to = _post_unix(sock, "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "to"})
            assert s_to == 502 and json.loads(b_to)["error"]["code"] == "upstream_disconnected"

    assert len(fallback_tx.calls) == 0, "None of rate-limit, policy rejection, 503, or timeout may switch to fallback"
    rows = [json.loads(ln) for ln in audit_log.read_text(encoding="utf-8").splitlines()]
    assert "policy rejected" in (rows[1].get("upstream_error_detail") or "")
    assert "content_policy_violation" in (rows[2].get("upstream_error_detail") or "")

    # Host budget deadline exhausted -> never calls primary or fallback
    expired_budget = _make_budget(tmp_path, "expired-host", subagent_model="gpt-6.2-sol", deadline_offset=-10.0)
    p_unused = _ScriptedTransport("http://172.28.4.3:4000", "sk-p", lambda _ep, _d, _n: _StubResp(401, [b'{"error":"blocked"}']))
    f_unused = _ScriptedTransport("http://127.0.0.1:8789", "sk-f", lambda _ep, _d, _n: _StubResp(200, [_responses_sse("gpt-6.2-sol")]))
    with TemporaryDirectory(prefix="g2-356-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock,
            None,
            tmp_path / "relay-exp.jsonl",
            budget=expired_budget,
            subscription=_FakeDirectorSub(),
            endpoint="/v1/responses",
            model_gateways={
                "gpt-6.2-sol": ModelGatewayRoute(
                    transport=p_unused,
                    pricing=_sol_primary_pricing("gpt-6.2-sol"),
                    account=expired_budget.subagent_account,
                    endpoint="/v1/responses",
                    auth_fallback=GatewayAuthFallback(
                        transport=f_unused,
                        upstream_model="gpt-6.2-sol",
                        pricing=_sol_fallback_pricing(),
                        account=expired_budget.subagent_account,
                        endpoint="/v1/responses",
                    ),
                )
            },
        )
        with serve(relay):
            st, _, body = _post_unix(sock, "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "exp"})
            assert st == 429 and json.loads(body)["error"]["code"] == "budget_exhausted"
    assert len(p_unused.calls) == 0 and len(f_unused.calls) == 0

