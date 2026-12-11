"""V5 regression tests for Item #177 upstream ModelRelay R1 (misrouted endpoint/method isolation) & R2 (output cap within reservation)."""

from __future__ import annotations

import json
from pathlib import Path
import socket
import sys
import time
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "integrations") not in sys.path:
    sys.path.insert(0, str(REPO / "integrations"))

from integrations.gen2_thin.model_budget import Pricing, RequestBudget
from integrations.gen2_thin.model_relay import (
    ModelGatewayRoute,
    ModelRelay,
    UnixHTTPConnection,
    serve,
)


class _ScriptedSSEResp:
    def __init__(self, chunks: list[bytes], status: int = 200):
        self.status = status
        self._r, w = socket.socketpair()
        try:
            for chunk in chunks:
                if chunk:
                    w.sendall(chunk)
        finally:
            w.close()
        self._closed = False

    def fileno(self):
        return self._r.fileno()

    def getheader(self, name, default=None):
        return "text/event-stream" if name.lower() == "content-type" else default

    def read1(self, n=65536):
        if self._closed:
            return b""
        data = self._r.recv(n if n and n > 0 else 65536)
        if not data:
            self._closed = True
        return data

    def read(self, n=65536):
        return self.read1(n)

    def isclosed(self):
        return self._closed

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self._closed = True
        self._r.close()


class _ScriptedTx:
    key = "sk-test-item177"

    def __init__(self, responses: list[list[bytes]]):
        self._responses = list(responses)
        self.calls = 0

    def request(self, endpoint, body, session, timeout):
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return SimpleNamespace(close=lambda: None), _ScriptedSSEResp(self._responses[idx])


def _responses_sse(
    model: str,
    *,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    cache_write_tokens: int = 0,
    text: str = "final answer",
    complete: bool = True,
) -> list[bytes]:
    created = (
        f'event: response.created\n'
        f'data: {{"type":"response.created","response":{{"id":"resp_177","model":"{model}"}}}}\n\n'
    ).encode("utf-8")
    delta = (
        f'event: response.output_text.delta\n'
        f'data: {{"type":"response.output_text.delta","delta":{json.dumps(text)}}}\n\n'
    ).encode("utf-8")
    if not complete:
        return [created, delta]
    completed = (
        f'event: response.completed\n'
        f'data: {{"type":"response.completed","response":{{"id":"resp_177","model":"{model}",'
        f'"usage":{{"input_tokens":{input_tokens},"output_tokens":{output_tokens},'
        f'"input_tokens_details":{{"cached_tokens":{cached_tokens},"cache_write_tokens":{cache_write_tokens}}}}}}}}}\n\n'
    ).encode("utf-8")
    return [created, delta, completed]


def _raw_unix_request(sock: Path, method: str, path: str, body: dict | bytes | None = None):
    conn = UnixHTTPConnection(sock, timeout=5)
    try:
        if body is None:
            conn.request(method, path, headers={"Connection": "close"})
        else:
            raw = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
            conn.request(
                method,
                path,
                raw,
                {"Content-Type": "application/json", "Connection": "close"},
            )
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


# ==============================================================================
# V5.1 — R1: Misrouted endpoints & illegal HTTP methods never set budget.terminal
# ==============================================================================


def test_v5_r1_misrouted_endpoints_and_methods_never_kill_session(tmp_path):
    """Valid 200 -> 3+ misrouted POST/GET/unknown-verb calls return local 4xx with $0 reserve & no terminal -> next valid POST succeeds 200."""
    pricing_doc = {
        "model": "gpt-6.2-sol",
        "context_window": 200000,
        "max_output_tokens": 4096,
        "input_per_million": "1.25",
        "output_per_million": "10.00",
    }
    budget = RequestBudget(
        tmp_path / "r1.sqlite",
        "r1-isolation-run",
        time.time() + 600,
        account="main",
        max_cost_usd="5.00",
        account_max_cost_usd="5.00",
        max_requests=20,
        max_in_flight=4,
        account_max_in_flight=4,
        pricing=pricing_doc,
    )
    tx = _ScriptedTx([
        _responses_sse("gpt-6.2-sol", input_tokens=100, output_tokens=20, text="ok-1"),
        _responses_sse("gpt-6.2-sol", input_tokens=120, output_tokens=30, text="ok-2"),
    ])
    sock = tmp_path / "r1.sock"
    audit = tmp_path / "r1.jsonl"
    relay = ModelRelay(sock, tx, audit, budget=budget, endpoint="/v1/responses", retries=0)

    valid_req = {"model": "gpt-6.2-sol", "stream": True, "input": "hello", "max_output_tokens": 512}
    with serve(relay):
        # 1. Valid request succeeds 200
        st1, _, b1 = _raw_unix_request(sock, "POST", "/v1/responses", valid_req)
        assert st1 == 200 and b"ok-1" in b1
        after_ok1 = budget.status()
        assert after_ok1["requests"] == 1
        assert after_ok1["terminal"] is None
        assert tx.calls == 1

        # 2. Misrouted POST to unconfigured /v1/chat/completions -> local 404, 0 reserve, no terminal
        st_chat, hdr_chat, b_chat = _raw_unix_request(
            sock, "POST", "/v1/chat/completions", {"model": "gpt-6.2-sol", "stream": True, "messages": []}
        )
        assert st_chat == 404
        assert json.loads(b_chat)["error"]["code"] == "unsupported_endpoint"
        assert hdr_chat.get("x-should-retry") == "false"

        # 3. Misrouted POST to random unknown path /v1/foo -> local 404, 0 reserve, no terminal
        st_foo, hdr_foo, b_foo = _raw_unix_request(sock, "POST", "/v1/foo", {"hello": "world"})
        assert st_foo == 404
        assert json.loads(b_foo)["error"]["code"] == "unsupported_endpoint"
        assert hdr_foo.get("x-should-retry") == "false"

        # 4. Illegal HTTP method GET /v1/responses -> local 405, 0 reserve, no terminal
        st_get, hdr_get, b_get = _raw_unix_request(sock, "GET", "/v1/responses")
        assert st_get == 405
        assert json.loads(b_get)["error"]["code"] == "method_not_allowed"
        assert hdr_get.get("x-should-retry") == "false"

        # 5. Unknown HTTP verb BREW /v1/responses -> local 405, 0 reserve, no terminal
        st_brew, hdr_brew, b_brew = _raw_unix_request(sock, "BREW", "/v1/responses")
        assert st_brew == 405
        assert json.loads(b_brew)["error"]["code"] == "method_not_allowed"
        assert hdr_brew.get("x-should-retry") == "false"

        # Verify ZERO reservations, ZERO upstream calls, ZERO terminal state from all 4 bad calls
        after_bad = budget.status()
        assert after_bad["requests"] == 1
        assert after_bad["spent"] == after_ok1["spent"]
        assert after_bad["reserved"] == 0.0
        assert after_bad["unknown"] == 0.0
        assert after_bad["terminal"] is None
        assert tx.calls == 1

        # 6. Next valid request continues returning HTTP 200 cleanly!
        st2, _, b2 = _raw_unix_request(sock, "POST", "/v1/responses", valid_req)
        assert st2 == 200 and b"ok-2" in b2
        assert tx.calls == 2
        assert budget.status()["requests"] == 2
        assert budget.status()["terminal"] is None


def test_v5_r1_hybrid_per_model_endpoint_mismatch_non_terminal(tmp_path):
    """In hybrid mode where both /v1/responses and /v1/chat/completions are enabled, wrong model-endpoint pair returns 409 non-terminally."""
    pricing_doc = {
        "model": "gpt-6.2-astra",
        "context_window": 200000,
        "max_output_tokens": 4096,
        "input_per_million": "1.25",
        "output_per_million": "10.00",
    }
    sub_pricing = Pricing(
        model="gpt-6.2-sol",
        context_window=200000,
        max_output_tokens=4096,
        input_per_million="1.25",
        output_per_million="10.00",
    )
    budget = RequestBudget(
        tmp_path / "r1h.sqlite",
        "r1-hybrid-run",
        time.time() + 600,
        account="main",
        max_cost_usd="5.00",
        account_max_cost_usd="5.00",
        max_requests=20,
        max_in_flight=4,
        account_max_in_flight=4,
        pricing=pricing_doc,
        subagent_account="sub",
        subagent_account_max_cost_usd="5.00",
    )
    tx_main = _ScriptedTx([_responses_sse("gpt-6.2-astra", input_tokens=100, output_tokens=20, text="still-alive")])
    tx_sub = _ScriptedTx([])
    sock = tmp_path / "r1h.sock"
    relay = ModelRelay(
        sock,
        tx_main,
        tmp_path / "r1h.jsonl",
        budget=budget,
        endpoint="/v1/responses",
        retries=0,
        model_gateways={
            "gpt-6.2-sol": ModelGatewayRoute(
                transport=tx_sub,
                pricing=sub_pricing,
                account="sub",
                endpoint="/v1/chat/completions",
            )
        },
    )
    with serve(relay):
        # Main model mistakenly hits /v1/chat/completions -> 409 route_mismatch, $0 reserve, terminal stays None
        st_bad, hdr_bad, b_bad = _raw_unix_request(
            sock,
            "POST",
            "/v1/chat/completions",
            {"model": "gpt-6.2-astra", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert st_bad == 409
        assert json.loads(b_bad)["error"]["code"] == "route_mismatch"
        assert hdr_bad.get("x-should-retry") == "false"
        assert budget.status()["requests"] == 0
        assert budget.status()["terminal"] is None

        # Next valid /v1/responses request succeeds 200!
        st_ok, _, b_ok = _raw_unix_request(
            sock,
            "POST",
            "/v1/responses",
            {"model": "gpt-6.2-astra", "stream": True, "input": "hello", "max_output_tokens": 256},
        )
        assert st_ok == 200 and b"still-alive" in b_ok
        assert budget.status()["terminal"] is None


# ==============================================================================
# V5.2 — R2: Word R4 exact replay (output > derived cap, actual <= reservation)
# ==============================================================================


def test_v5_r2_word_r4_output_exceeds_derived_cap_within_reservation_keeps_session_alive(tmp_path):
    """Word R4 replay: derived max_output_tokens=4096, reserve ~$0.290960, upstream returns 79,075 in / 4,584 out ($0.144684 <= reserve).

    Client receives complete response, audit records token_limit_exceeded_within_reservation,
    budget settles exact $0.144684 with $0 unknown, terminal remains None, next call succeeds 200.
    """
    pricing_doc = {
        "model": "gpt-6.2-sol",
        "context_window": 272000,
        "max_output_tokens": 4096,
        "input_per_million": "1.25",
        "output_per_million": "10.00",
    }
    pricing = Pricing(**pricing_doc)
    # Craft an input payload whose worst-case input_cap yields reserved == $0.290960 (290960 micro-USD):
    # output reservation = 4096 * 10 = 40960 micro-USD -> need input_cap = 200000 tokens (200000 * 1.25 = 250000 -> total 290960!)
    large_input = "x" * 198846
    req_r4 = {
        "model": "gpt-6.2-sol",
        "stream": True,
        "input": large_input,
        "max_output_tokens": 4096,
    }
    _, reserved_micro, input_cap, output_cap = pricing.prepare(
        json.dumps(req_r4).encode("utf-8"), "/v1/responses", uncapped_provider=False
    )
    assert output_cap == 4096
    assert reserved_micro == 290960  # exact $0.290960 single-request reservation from Word R4
    assert input_cap >= 79075

    budget = RequestBudget(
        tmp_path / "r2.sqlite",
        "word-r4-replay",
        time.time() + 600,
        account="main",
        max_cost_usd="5.00",
        account_max_cost_usd="5.00",
        max_requests=20,
        max_in_flight=4,
        account_max_in_flight=4,
        pricing=pricing_doc,
    )
    tx = _ScriptedTx([
        _responses_sse(
            "gpt-6.2-sol",
            input_tokens=79075,
            output_tokens=4584,
            cached_tokens=0,
            text="word-r4-complete-payload",
        ),
        _responses_sse(
            "gpt-6.2-sol",
            input_tokens=1000,
            output_tokens=200,
            cached_tokens=0,
            text="follow-up-turn-alive",
        ),
    ])
    sock = tmp_path / "r2.sock"
    audit = tmp_path / "r2.jsonl"
    relay = ModelRelay(sock, tx, audit, budget=budget, endpoint="/v1/responses", retries=0)

    with serve(relay):
        st1, _, b1 = _raw_unix_request(sock, "POST", "/v1/responses", req_r4)
        assert st1 == 200
        assert b"word-r4-complete-payload" in b1
        assert b"response.completed" in b1

        bstat1 = budget.status()
        assert bstat1["terminal"] is None
        assert bstat1["unknown"] == 0.0
        assert bstat1["reserved"] == 0.0
        assert bstat1["spent"] == pytest.approx(0.144684, abs=1e-6)
        assert bstat1["requests"] == 1

        # Audit log records objective warning & exact numbers, with error=None
        rows = [json.loads(ln) for ln in audit.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 1
        assert rows[0]["error"] is None
        assert rows[0]["warning"] == "token_limit_exceeded_within_reservation"
        assert rows[0]["token_limit_exceeded"]["requested_output_cap"] == 4096
        assert rows[0]["token_limit_exceeded"]["observed_output_tokens"] == 4584
        assert rows[0]["token_limit_exceeded"]["actual_usd"] == pytest.approx(0.144684, abs=1e-6)
        assert rows[0]["token_limit_exceeded"]["reserved_usd"] == pytest.approx(reserved_micro / 1_000_000, abs=1e-6)

        # Follow-up request continues returning HTTP 200 cleanly
        st2, _, b2 = _raw_unix_request(
            sock,
            "POST",
            "/v1/responses",
            {"model": "gpt-6.2-sol", "stream": True, "input": "next turn", "max_output_tokens": 512},
        )
        assert st2 == 200 and b"follow-up-turn-alive" in b2
        assert budget.status()["terminal"] is None
        assert budget.status()["unknown"] == 0.0
        assert budget.status()["requests"] == 2


# ==============================================================================
# V5.3 — R2 Fail-closed redlines (cost > reservation, model spoof, bad usage)
# ==============================================================================


def _ntl_relay(tmp_path, response, output_cap=32768):
    model = "phanrouter-PR-O-6.2-sol"
    endpoint = "/v1/responses"
    pricing_doc = {
        "model": model,
        "context_window": 272000,
        "max_output_tokens": 32768,
        "input_per_million": "2.50",
        "output_per_million": "15.00",
        "cached_input_per_million": "0.25",
        "cache_write_per_million": "2.50",
    }
    request = {
        "model": model,
        "stream": True,
        "input": [{"role": "user", "content": ""} for _ in range(81)],
        "max_output_tokens": output_cap,
    }
    # Synthetic content with the same wire length and reservation input cap as 003519.
    compact_length = len(json.dumps(request, separators=(",", ":")).encode())
    request["input"][0]["content"] = "x" * (25185 - compact_length - 19)
    raw = json.dumps(request, separators=(",", ":")).encode() + b" " * 19
    budget = RequestBudget(
        tmp_path / "ntl.sqlite", "ntl-replay", time.time() + 600,
        account="main", max_cost_usd="5.00", account_max_cost_usd="5.00",
        max_requests=10, max_in_flight=4, account_max_in_flight=4, pricing=pricing_doc,
    )
    _, maximum, input_cap, prepared_output_cap = budget.pricing.prepare(raw, endpoint)
    assert (len(raw), input_cap, prepared_output_cap) == (25185, 28839, output_cap)
    audit = tmp_path / "model-relay.jsonl"
    relay = ModelRelay(tmp_path / "ntl.sock", _ScriptedTx([response]), audit,
                       budget=budget, endpoint=endpoint, retries=0)
    return relay, budget, audit, raw, maximum


@pytest.mark.parametrize("output_cap", [32768, 1800], ids=["003519", "both-caps"])
def test_ntl_003519_sol_input_above_estimate_settles_within_reservation(tmp_path, output_cap):
    response = _responses_sse("gpt-6.2-sol", input_tokens=34595, output_tokens=1908, cached_tokens=13409)
    relay, budget, audit, request, maximum = _ntl_relay(tmp_path, response, output_cap)
    assert 84938 <= maximum

    with serve(relay):
        status, _, body = _raw_unix_request(relay.server_address, "POST", "/v1/responses", request)
    assert status == 200
    assert b"response.completed" in body
    summary = budget.status()
    assert summary["terminal"] is None
    assert summary["spent"] == 0.084938
    assert summary["reserved"] == summary["unknown"] == 0

    row = json.loads(audit.read_text())
    assert row["request_bytes"] == 25185
    assert row["error"] is None and row["stream_complete"] is True
    assert row["usd_cost"] == 0.084938
    assert row["warning"] == "token_limit_exceeded_within_reservation"
    warning = {
        "input_cap": 28839, "observed_input_tokens": 34595,
        "actual_usd": 0.084938, "reserved_usd": maximum / 1_000_000,
    }
    if output_cap == 1800:
        warning.update(requested_output_cap=1800, observed_output_tokens=1908)
    assert row["token_limit_exceeded"] == warning


@pytest.mark.parametrize(("inputs", "outputs", "cache", "writes", "reason"), [
    (272001, 1908, 272001, 0, "input_context_window_exceeded"),
    (34595, 272001, 13409, 0, "output_context_window_exceeded"),
    (250000, 1908, 0, 0, "input_cap_exceeded_over_budget"),
    (34595, 1908, 34000, 596, "usage_invalid"),
    (34595.5, 1908, 13409, 0, "usage_invalid"),
    (34595, -1, 13409, 0, "usage_invalid"),
])
def test_ntl_sol_invalid_usage_keeps_reservation_and_withholds_completion(tmp_path, inputs, outputs, cache, writes, reason):
    *_, completed = _responses_sse("gpt-6.2-sol", input_tokens=inputs, output_tokens=outputs,
                                   cached_tokens=cache, cache_write_tokens=writes)
    relay, budget, audit, request, maximum = _ntl_relay(tmp_path, [completed])

    with serve(relay):
        status, _, body = _raw_unix_request(relay.server_address, "POST", "/v1/responses", request)
    assert status == 409 and json.loads(body)["error"]["code"] == "route_mismatch"
    summary = budget.status()
    assert summary["terminal"] == "route_mismatch"
    assert summary["spent"] == summary["reserved"] == 0
    assert summary["unknown"] == maximum / 1_000_000
    row = json.loads(audit.read_text())
    assert row["error"] == "route_mismatch"
    assert row["route_mismatch_reason"] == reason
    assert "warning" not in row


def test_v5_r2_fail_closed_when_actual_cost_exceeds_reservation(tmp_path):
    """If output_tokens exceeds cap AND actual USD cost > single-request reservation, MUST fail closed."""
    pricing_doc = {
        "model": "gpt-6.2-sol",
        "context_window": 272000,
        "max_output_tokens": 1000,
        "input_per_million": "1.00",
        "output_per_million": "10.00",
    }
    pricing = Pricing(**pricing_doc)
    req = {"model": "gpt-6.2-sol", "stream": True, "input": "tiny prompt", "max_output_tokens": 100}
    _, reserved_micro, _, output_cap = pricing.prepare(
        json.dumps(req).encode("utf-8"), "/v1/responses", uncapped_provider=False
    )
    assert output_cap == 100
    # Actual cost with 20,000 output tokens = $0.20 >> reserved (~$0.002)
    actual_over = pricing.price(50, 20000, 0, 0)
    assert actual_over > reserved_micro

    budget = RequestBudget(
        tmp_path / "r2_over.sqlite",
        "r2-over-run",
        time.time() + 600,
        account="main",
        max_cost_usd="5.00",
        account_max_cost_usd="5.00",
        max_requests=20,
        max_in_flight=4,
        account_max_in_flight=4,
        pricing=pricing_doc,
    )
    tx = _ScriptedTx([
        _responses_sse("gpt-6.2-sol", input_tokens=50, output_tokens=20000, text="over-budget"),
    ])
    sock = tmp_path / "r2_over.sock"
    audit = tmp_path / "r2_over.jsonl"
    relay = ModelRelay(sock, tx, audit, budget=budget, endpoint="/v1/responses", retries=0)

    with serve(relay):
        st1, _, body = _raw_unix_request(sock, "POST", "/v1/responses", req)
        assert st1 == 200  # already started streaming before tail usage arrived
        assert b"response.completed" not in body
        bstat = budget.status()
        assert bstat["terminal"] == "route_mismatch"
        assert bstat["unknown"] == pytest.approx(reserved_micro / 1_000_000, abs=1e-6)
        assert bstat["spent"] == 0.0

        # Subsequent request MUST be blocked because route is now terminal!
        st2, _, b2 = _raw_unix_request(sock, "POST", "/v1/responses", req)
        assert st2 == 429 and b"route_mismatch" in b2
    first, second = map(json.loads, audit.read_text().splitlines())
    assert first["route_mismatch_reason"] == "output_cap_exceeded_over_budget"
    assert second["route_mismatch_reason"] == "run_budget_terminal"


def test_v5_r2_fail_closed_on_model_spoof_invalid_usage_and_incomplete_stream(tmp_path):
    """Model mismatch, impossible cache > input, or incomplete stream MUST stay fail-closed."""
    pricing_doc = {
        "model": "gpt-6.2-sol",
        "context_window": 272000,
        "max_output_tokens": 4096,
        "input_per_million": "1.25",
        "output_per_million": "10.00",
    }
    req = {"model": "gpt-6.2-sol", "stream": True, "input": "x" * 10000, "max_output_tokens": 1000}

    # 1. Spoofed upstream model identity -> 409 route_mismatch, terminal
    b_spoof = RequestBudget(
        tmp_path / "spoof.sqlite", "spoof-run", time.time() + 600,
        account="main", max_cost_usd="5.00", account_max_cost_usd="5.00",
        max_requests=10, max_in_flight=4, account_max_in_flight=4, pricing=pricing_doc,
    )
    tx_spoof = _ScriptedTx([_responses_sse("evil-model-9000", input_tokens=100, output_tokens=20)])
    sock_spoof = tmp_path / "spoof.sock"
    audit_spoof = tmp_path / "spoof.jsonl"
    with serve(ModelRelay(sock_spoof, tx_spoof, audit_spoof, budget=b_spoof, endpoint="/v1/responses", retries=0)):
        st, _, body = _raw_unix_request(sock_spoof, "POST", "/v1/responses", req)
        assert st == 409 and b"route_mismatch" in body
        assert b_spoof.status()["terminal"] == "route_mismatch"
    assert json.loads(audit_spoof.read_text())["route_mismatch_reason"] == "model_mismatch"

    # 2. Impossible usage (cached_tokens > input_tokens) even when cost <= reserve -> terminal route_mismatch + unknown held
    b_badu = RequestBudget(
        tmp_path / "badu.sqlite", "badu-run", time.time() + 600,
        account="main", max_cost_usd="5.00", account_max_cost_usd="5.00",
        max_requests=10, max_in_flight=4, account_max_in_flight=4, pricing=pricing_doc,
    )
    tx_badu = _ScriptedTx([_responses_sse("gpt-6.2-sol", input_tokens=100, output_tokens=50, cached_tokens=500)])
    sock_badu = tmp_path / "badu.sock"
    with serve(ModelRelay(sock_badu, tx_badu, tmp_path / "badu.jsonl", budget=b_badu, endpoint="/v1/responses", retries=0)):
        _raw_unix_request(sock_badu, "POST", "/v1/responses", req)
        assert b_badu.status()["terminal"] == "route_mismatch"
        assert b_badu.status()["unknown"] > 0.0
        assert b_badu.status()["spent"] == 0.0

    # 3. Incomplete stream (no response.completed / missing usage) -> reservation stays unknown (never settled as $0)
    b_inc = RequestBudget(
        tmp_path / "inc.sqlite", "inc-run", time.time() + 600,
        account="main", max_cost_usd="5.00", account_max_cost_usd="5.00",
        max_requests=10, max_in_flight=4, account_max_in_flight=4, pricing=pricing_doc,
    )
    tx_inc = _ScriptedTx([_responses_sse("gpt-6.2-sol", input_tokens=100, output_tokens=50, complete=False)])
    sock_inc = tmp_path / "inc.sock"
    with serve(ModelRelay(sock_inc, tx_inc, tmp_path / "inc.jsonl", budget=b_inc, endpoint="/v1/responses", retries=0)):
        _raw_unix_request(sock_inc, "POST", "/v1/responses", req)
        assert b_inc.status()["unknown"] > 0.0
        assert b_inc.status()["spent"] == 0.0


# ==============================================================================
# Step 1E — Codex Review Closures (P1-1..P1-5, P2-1..P2-4, P3)
# ==============================================================================


class _HeaderedSSEResp(_ScriptedSSEResp):
    def __init__(self, chunks: list[bytes], *, status: int = 200, extra_headers: dict[str, str] | None = None):
        super().__init__(chunks, status=status)
        self._extra_headers = {k.lower(): v for k, v in (extra_headers or {}).items()}

    def getheader(self, name, default=None):
        low = name.lower()
        if low in self._extra_headers:
            return self._extra_headers[low]
        return super().getheader(name, default)


class _FactoryTx:
    key = "sk-test-factory"

    def __init__(self, factories):
        self._factories = list(factories)
        self.calls = 0

    def request(self, endpoint, body, session, timeout):
        idx = min(self.calls, len(self._factories) - 1)
        self.calls += 1
        return SimpleNamespace(close=lambda: None), self._factories[idx]()


def test_step1e_p1_1_invalid_cache_and_missing_messages_delta_output_fail_closed(tmp_path):
    """P1-1: Invalid cache fields are never silently dropped; Anthropic missing/invalid message_delta output_tokens never falls back to 1."""
    pricing_doc = {
        "model": "gpt-6.2-sol",
        "context_window": 200000,
        "max_output_tokens": 4096,
        "input_per_million": "1.25",
        "output_per_million": "10.00",
    }
    req_resp = {"model": "gpt-6.2-sol", "stream": True, "input": "x" * 4000, "max_output_tokens": 1000}

    # Case A: OpenAI Responses with negative/bool/string cached_tokens -> fail-closed unknown, completed withheld
    for bad_cache in (-5, True, "bad"):
        b = RequestBudget(
            tmp_path / f"p11_cache_{bad_cache}.sqlite", f"p11-c-{bad_cache}", time.time() + 600,
            account="main", max_cost_usd="5.00", account_max_cost_usd="5.00",
            max_requests=10, max_in_flight=4, account_max_in_flight=4, pricing=pricing_doc,
        )
        sse_bad_cache = [
            b'event: response.created\ndata: {"type":"response.created","response":{"id":"r1","model":"gpt-6.2-sol"}}\n\n',
            (
                b'event: response.completed\ndata: '
                + json.dumps({
                    "type": "response.completed",
                    "response": {
                        "id": "r1",
                        "model": "gpt-6.2-sol",
                        "usage": {
                            "input_tokens": 100,
                            "output_tokens": 50,
                            "input_tokens_details": {"cached_tokens": bad_cache},
                        },
                    },
                }).encode("utf-8")
                + b'\n\n'
            ),
        ]
        sock = tmp_path / f"p11_c_{bad_cache}.sock"
        with serve(ModelRelay(sock, _ScriptedTx([sse_bad_cache]), tmp_path / f"p11_c_{bad_cache}.jsonl", budget=b, endpoint="/v1/responses", retries=0)):
            _, _, body = _raw_unix_request(sock, "POST", "/v1/responses", req_resp)
            assert b"response.completed" not in body
            assert b.status()["terminal"] == "route_mismatch"
            assert b.status()["spent"] == 0.0
            assert b.status()["unknown"] > 0.0

    # Case B: Anthropic Messages with missing output_tokens in message_delta, invalid output_tokens, or missing message_delta entirely
    msg_pricing = {
        "model": "claude-opus-5-5",
        "context_window": 200000,
        "max_output_tokens": 4096,
        "input_per_million": "1.00",
        "output_per_million": "10.00",
    }
    req_msg = {
        "model": "claude-opus-5-5",
        "stream": True,
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": "hi"}],
    }
    msg_start = (
        b'event: message_start\n'
        b'data: {"type":"message_start","message":{"id":"m1","model":"claude-opus-5-5","usage":{"input_tokens":100,"output_tokens":1}}}\n\n'
    )
    msg_stop = b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
    bad_streams = [
        ("missing_delta", [msg_start, msg_stop]),
        ("delta_no_output", [msg_start, b'event: message_delta\ndata: {"type":"message_delta","usage":{}}\n\n', msg_stop]),
        ("delta_bool_output", [msg_start, b'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":true}}\n\n', msg_stop]),
        ("delta_neg_output", [msg_start, b'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":-3}}\n\n', msg_stop]),
    ]
    for label, chunks in bad_streams:
        b = RequestBudget(
            tmp_path / f"p11_{label}.sqlite", f"p11-{label}", time.time() + 600,
            account="main", max_cost_usd="5.00", account_max_cost_usd="5.00",
            max_requests=10, max_in_flight=4, account_max_in_flight=4, pricing=msg_pricing,
        )
        sock = tmp_path / f"p11_{label}.sock"
        with serve(ModelRelay(sock, _ScriptedTx([chunks]), tmp_path / f"p11_{label}.jsonl", budget=b, endpoint="/v1/messages", retries=0)):
            _, _, body = _raw_unix_request(sock, "POST", "/v1/messages", req_msg)
            assert b"message_stop" not in body, label
            assert b.status()["spent"] == 0.0, label
            assert b.status()["unknown"] > 0.0, label
            assert b.status()["terminal"] == "route_mismatch", label


def test_step1e_p1_2_generated_output_without_usage_never_settles_zero_or_refunds_alt_worker(tmp_path):
    """P1-2: Once upstream emits output/generation events, missing usage holds unknown (not $0) and never refunds alt_worker."""
    pricing_doc = {
        "model": "gpt-6.2-sol",
        "context_window": 200000,
        "max_output_tokens": 4096,
        "input_per_million": "1.25",
        "output_per_million": "10.00",
    }
    alt_pricing = Pricing(
        model="claude-opus-5-5",
        context_window=200000,
        max_output_tokens=4096,
        input_per_million="1.00",
        output_per_million="10.00",
        accepted_models=("claude-opus-5-5",),
    )
    budget = RequestBudget(
        tmp_path / "p12.sqlite", "p12-run", time.time() + 600,
        account="main", max_cost_usd="5.00", account_max_cost_usd="5.00",
        max_requests=10, max_in_flight=4, account_max_in_flight=4, pricing=pricing_doc,
        alt_worker_account="alt-gw", alt_worker_account_max_cost_usd="5.00", alt_worker_model="claude-opus-5-5",
    )
    # Main emits output delta without model/usage then drops
    main_gen_drop = [
        b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"partial work"}\n\n',
    ]
    # Alt-worker emits content_block_delta without model/usage then drops
    alt_gen_drop = [
        b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"partial"}}\n\n',
    ]
    sock = tmp_path / "p12.sock"
    relay = ModelRelay(
        sock,
        _ScriptedTx([main_gen_drop]),
        tmp_path / "p12.jsonl",
        budget=budget,
        endpoint="/v1/responses",
        retries=0,
        model_gateways={
            "claude-opus-5-5": ModelGatewayRoute(
                transport=_ScriptedTx([alt_gen_drop]),
                pricing=alt_pricing,
                account="alt-gw",
                endpoint="/v1/messages",
                caller_scope="director_only",
                max_calls_per_run=3,
                max_concurrent_calls=1,
                max_transient_refunds=2,
                non_terminal_on_failure=True,
                is_alt_worker=True,
            )
        },
    )
    with serve(relay):
        # 1. Main route generated output without usage -> 502 upstream_disconnected, unknown > 0 (NOT $0!)
        st_m, _, _ = _raw_unix_request(
            sock, "POST", "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "hi", "max_output_tokens": 512}
        )
        assert st_m == 502
        b1 = budget.status()
        assert b1["spent"] == 0.0
        assert b1["unknown"] > 0.0

        # 2. Alt-worker generated output without usage -> 503 alt_worker_unavailable, NOT refunded, unknown increased!
        conn = UnixHTTPConnection(sock, timeout=5)
        try:
            conn.request(
                "POST",
                "/v1/messages",
                json.dumps({"model": "claude-opus-5-5", "stream": True, "max_tokens": 512, "messages": [{"role": "user", "content": "hi"}]}).encode(),
                {"Content-Type": "application/json", "X-RSI-Caller-Role": "director", "X-RSI-Alt-Session-Id": "sub-p12:r1"},
            )
            r = conn.getresponse()
            r.read()
            assert r.status == 503
        finally:
            conn.close()
        assert relay.route_call_counts()["claude-opus-5-5"] == 1
        assert relay.route_transient_refund_counts().get("claude-opus-5-5", 0) == 0
        assert budget.status()["unknown"] > b1["unknown"]


def test_step1e_p1_3_missing_sse_delimiter_and_content_length_short_read_fail_closed(tmp_path):
    """P1-3: Unterminated SSE tail (missing \\n\\n) and HTTP Content-Length short read never settle."""
    pricing_doc = {
        "model": "gpt-6.2-sol",
        "context_window": 200000,
        "max_output_tokens": 4096,
        "input_per_million": "1.25",
        "output_per_million": "10.00",
    }
    req = {"model": "gpt-6.2-sol", "stream": True, "input": "x" * 2000, "max_output_tokens": 512}

    # Case A: Missing trailing \n\n on response.completed
    b_delim = RequestBudget(
        tmp_path / "p13_delim.sqlite", "p13-delim", time.time() + 600,
        account="main", max_cost_usd="5.00", account_max_cost_usd="5.00",
        max_requests=10, max_in_flight=4, account_max_in_flight=4, pricing=pricing_doc,
    )
    no_delim = [
        b'event: response.created\ndata: {"type":"response.created","response":{"id":"r1","model":"gpt-6.2-sol"}}\n\n',
        b'event: response.completed\ndata: {"type":"response.completed","response":{"id":"r1","model":"gpt-6.2-sol","usage":{"input_tokens":50,"output_tokens":20}}}',
    ]
    sock_d = tmp_path / "p13_d.sock"
    with serve(ModelRelay(sock_d, _ScriptedTx([no_delim]), tmp_path / "p13_d.jsonl", budget=b_delim, endpoint="/v1/responses", retries=0)):
        _, _, body_d = _raw_unix_request(sock_d, "POST", "/v1/responses", req)
        assert b"response.completed" not in body_d
        assert b_delim.status()["spent"] == 0.0
        assert b_delim.status()["unknown"] > 0.0

    # Case B: HTTP Content-Length header promises 5000 bytes, stream ends after ~250 bytes
    b_cl = RequestBudget(
        tmp_path / "p13_cl.sqlite", "p13-cl", time.time() + 600,
        account="main", max_cost_usd="5.00", account_max_cost_usd="5.00",
        max_requests=10, max_in_flight=4, account_max_in_flight=4, pricing=pricing_doc,
    )
    full_sse = _responses_sse("gpt-6.2-sol", input_tokens=50, output_tokens=20, text="short-read")
    tx_cl = _FactoryTx([lambda: _HeaderedSSEResp(full_sse, extra_headers={"Content-Length": "5000"})])
    sock_cl = tmp_path / "p13_cl.sock"
    with serve(ModelRelay(sock_cl, tx_cl, tmp_path / "p13_cl.jsonl", budget=b_cl, endpoint="/v1/responses", retries=0)):
        _, _, body_cl = _raw_unix_request(sock_cl, "POST", "/v1/responses", req)
        assert b"response.completed" not in body_cl
        assert b_cl.status()["spent"] == 0.0
        assert b_cl.status()["unknown"] > 0.0


def test_step1e_p1_4_per_frame_sticky_model_mismatch_in_single_read1_chunk(tmp_path):
    """P1-4: Wrong model frame followed by valid model frame in the SAME read1() chunk still fails closed."""
    pricing_doc = {
        "model": "gpt-6.2-sol",
        "context_window": 200000,
        "max_output_tokens": 4096,
        "input_per_million": "1.25",
        "output_per_million": "10.00",
    }
    budget = RequestBudget(
        tmp_path / "p14.sqlite", "p14-run", time.time() + 600,
        account="main", max_cost_usd="5.00", account_max_cost_usd="5.00",
        max_requests=10, max_in_flight=4, account_max_in_flight=4, pricing=pricing_doc,
    )

    class _TwoReadResp:
        status = 200
        def __init__(self):
            self._r, self._w = socket.socketpair()
            self._parts = [
                b'event: response.created\ndata: {"type":"response.created","response":{"id":"r1","model":"gpt-6.2-sol"}}\n\n',
                (
                    b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","response":{"model":"evil-spoof"},"delta":"x"}\n\n'
                    b'event: response.completed\ndata: {"type":"response.completed","response":{"id":"r1","model":"gpt-6.2-sol","usage":{"input_tokens":50,"output_tokens":20}}}\n\n'
                ),
            ]
            self._idx = 0
        def fileno(self):
            return self._r.fileno()
        def getheader(self, name, default=None):
            return "text/event-stream" if name.lower() == "content-type" else default
        def read1(self, n=65536):
            if self._idx >= len(self._parts):
                return b""
            p = self._parts[self._idx]
            self._idx += 1
            return p
        def read(self, n=65536):
            return self.read1(n)
        def isclosed(self):
            return self._idx >= len(self._parts)
        def __enter__(self):
            return self
        def __exit__(self, *a):
            self._r.close()
            self._w.close()

    sock = tmp_path / "p14.sock"
    tx = _FactoryTx([_TwoReadResp])
    with serve(ModelRelay(sock, tx, tmp_path / "p14.jsonl", budget=budget, endpoint="/v1/responses", retries=0)):
        _, _, body = _raw_unix_request(
            sock, "POST", "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "hi", "max_output_tokens": 512}
        )
        assert b"response.completed" not in body
        assert b"evil-spoof" not in body
        assert budget.status()["terminal"] == "route_mismatch"
        assert budget.status()["spent"] == 0.0
        assert budget.status()["unknown"] > 0.0


def test_step1e_p1_5_over_reservation_withholds_terminal_completion_frame_from_client(tmp_path):
    """P1-5: Both main route and alt_worker withhold terminal completion frame when actual cost > single-request reservation."""
    pricing_doc = {
        "model": "gpt-6.2-sol",
        "context_window": 272000,
        "max_output_tokens": 1000,
        "input_per_million": "1.00",
        "output_per_million": "10.00",
    }
    alt_pricing = Pricing(
        model="claude-opus-5-5",
        context_window=272000,
        max_output_tokens=1000,
        input_per_million="1.00",
        output_per_million="10.00",
        accepted_models=("claude-opus-5-5",),
    )
    budget = RequestBudget(
        tmp_path / "p15.sqlite", "p15-run", time.time() + 600,
        account="main", max_cost_usd="5.00", account_max_cost_usd="5.00",
        max_requests=10, max_in_flight=4, account_max_in_flight=4, pricing=pricing_doc,
        alt_worker_account="alt-gw", alt_worker_account_max_cost_usd="5.00", alt_worker_model="claude-opus-5-5",
    )
    alt_over_sse = [
        b'event: message_start\ndata: {"type":"message_start","message":{"id":"m1","model":"claude-opus-5-5","usage":{"input_tokens":50,"output_tokens":1}}}\n\n',
        b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}\n\n',
        b'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":20000}}\n\n',
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    ]
    main_over_sse = _responses_sse("gpt-6.2-sol", input_tokens=50, output_tokens=20000, text="too-expensive")
    sock = tmp_path / "p15.sock"
    relay = ModelRelay(
        sock,
        _ScriptedTx([main_over_sse]),
        tmp_path / "p15.jsonl",
        budget=budget,
        endpoint="/v1/responses",
        retries=0,
        model_gateways={
            "claude-opus-5-5": ModelGatewayRoute(
                transport=_ScriptedTx([alt_over_sse]),
                pricing=alt_pricing,
                account="alt-gw",
                endpoint="/v1/messages",
                caller_scope="director_only",
                max_calls_per_run=3,
                max_concurrent_calls=1,
                non_terminal_on_failure=True,
                is_alt_worker=True,
            )
        },
    )
    with serve(relay):
        # 1. Alt-worker over-reservation -> message_stop withheld, unknown held, main terminal remains None!
        conn = UnixHTTPConnection(sock, timeout=5)
        try:
            conn.request(
                "POST",
                "/v1/messages",
                json.dumps({"model": "claude-opus-5-5", "stream": True, "max_tokens": 100, "messages": [{"role": "user", "content": "hi"}]}).encode(),
                {"Content-Type": "application/json", "X-RSI-Caller-Role": "director", "X-RSI-Alt-Session-Id": "sub-p15:r1"},
            )
            r = conn.getresponse()
            alt_body = r.read()
        finally:
            conn.close()
        assert b"message_stop" not in alt_body
        assert budget.status()["terminal"] is None  # alt_worker isolation preserved
        assert budget.status()["unknown"] > 0.0
        assert budget.status()["spent"] == 0.0

        # 2. Main route over-reservation -> response.completed withheld, unknown held, terminal == route_mismatch!
        _, _, main_body = _raw_unix_request(
            sock, "POST", "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "tiny", "max_output_tokens": 100}
        )
        assert b"response.completed" not in main_body
        assert budget.status()["terminal"] == "route_mismatch"
        assert budget.status()["spent"] == 0.0


def test_step1e_p2_1_to_p2_4_and_p3_large_post_quota_order_head_malformed_uri_audit(tmp_path):
    """P2-1 (256KiB 404 no BrokenPipe), P2-2 (endpoint before quota pause), P2-3 (HEAD 0-byte & Allow: POST), P2-4 (malformed URI 400), P3 (audit rows)."""
    pricing_doc = {
        "model": "gpt-6.2-astra",
        "context_window": 200000,
        "max_output_tokens": 4096,
        "input_per_million": "0",
        "output_per_million": "0",
    }
    sub_pricing = Pricing(
        model="gpt-6.2-sol",
        context_window=200000,
        max_output_tokens=4096,
        input_per_million="1.25",
        output_per_million="10.00",
    )
    budget = RequestBudget(
        tmp_path / "p2.sqlite", "p2-run", time.time() + 600,
        account="main", max_cost_usd="5.00", account_max_cost_usd="5.00",
        max_requests=20, max_in_flight=4, account_max_in_flight=4, pricing=pricing_doc,
        subagent_account="sub", subagent_account_max_cost_usd="5.00",
    )

    class _PausedSubscription:
        policy = "pause"
        def quota(self):
            return {"low": True, "policy": "pause", "pause_until": time.time() + 300}

    sock = tmp_path / "p2.sock"
    audit = tmp_path / "p2.jsonl"
    relay = ModelRelay(
        sock,
        None,
        audit,
        budget=budget,
        subscription=_PausedSubscription(),
        endpoint="/v1/responses",
        retries=0,
        model_gateways={
            "gpt-6.2-sol": ModelGatewayRoute(
                transport=_ScriptedTx([]),
                pricing=sub_pricing,
                account="sub",
                endpoint="/v1/chat/completions",
            )
        },
    )
    with serve(relay):
        # P2-1: 256 KiB POST to unknown endpoint gets clean 404 JSON without BrokenPipeError
        big_payload = {"blob": "A" * (256 * 1024)}
        st_big, hdr_big, b_big = _raw_unix_request(sock, "POST", "/v1/foo", big_payload)
        assert st_big == 404
        assert json.loads(b_big)["error"]["code"] == "unsupported_endpoint"
        assert hdr_big.get("x-should-retry") == "false"

        # P2-2: Misrouted main model to /v1/chat/completions during subscription quota pause -> 409 route_mismatch (NOT 429!)
        st_q, hdr_q, b_q = _raw_unix_request(
            sock,
            "POST",
            "/v1/chat/completions",
            {"model": "gpt-6.2-astra", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert st_q == 409
        assert json.loads(b_q)["error"]["code"] == "route_mismatch"
        assert hdr_q.get("x-should-retry") == "false"

        # P2-3: HEAD returns 405 with Allow: POST, Content-Length: 0, and exact 0-byte body; GET has Allow: POST
        st_head, hdr_head, b_head = _raw_unix_request(sock, "HEAD", "/v1/responses")
        assert st_head == 405
        assert hdr_head.get("allow") == "POST"
        assert hdr_head.get("x-should-retry") == "false"
        assert hdr_head.get("content-length") == "0"
        assert b_head == b""

        st_get, hdr_get, b_get = _raw_unix_request(sock, "GET", "/v1/responses")
        assert st_get == 405 and hdr_get.get("allow") == "POST"
        assert json.loads(b_get)["error"]["code"] == "method_not_allowed"

        # P2-4: Malformed absolute URI (unmatched IPv6 bracket triggers ValueError in urlsplit) -> clean non-terminal 400
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as raw_s:
            raw_s.connect(str(sock))
            raw_s.sendall(b"POST http://[::1/v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
            raw_resp = b""
            while chunk := raw_s.recv(4096):
                raw_resp += chunk
        assert b"HTTP/1.1 400" in raw_resp
        assert b"X-Should-Retry: false" in raw_resp
        assert b"invalid_model_request" in raw_resp

        # P3: Unknown HTTP verb (BREW) & /v1/messages/count_tokens both log audit rows cleanly
        st_brew, hdr_brew, _ = _raw_unix_request(sock, "BREW", "/v1/responses")
        assert st_brew == 405 and hdr_brew.get("allow") == "POST"
        st_ct, hdr_ct, _ = _raw_unix_request(sock, "POST", "/v1/messages/count_tokens", {"model": "claude-opus-5-5"})
        assert st_ct == 403 and hdr_ct.get("x-should-retry") == "false"

        assert budget.status()["requests"] == 0
        assert budget.status()["terminal"] is None

    audit_rows = [json.loads(ln) for ln in audit.read_text(encoding="utf-8").splitlines() if ln.strip()]
    errors_logged = [(r["method"], r["status"], r["error"]) for r in audit_rows]
    assert ("POST", 404, "unsupported_endpoint") in errors_logged
    assert ("HEAD", 405, "method_not_allowed") in errors_logged
    assert ("GET", 405, "method_not_allowed") in errors_logged
    assert ("POST", 400, "invalid_model_request") in errors_logged
    assert ("BREW", 405, "method_not_allowed") in errors_logged
    assert ("POST", 403, "alt_worker_endpoint_forbidden") in errors_logged

