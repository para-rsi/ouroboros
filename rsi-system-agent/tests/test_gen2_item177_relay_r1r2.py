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
        f'"input_tokens_details":{{"cached_tokens":{cached_tokens}}}}}}}}}\n\n'
    ).encode("utf-8")
    return [created, delta, completed]


def _raw_unix_request(sock: Path, method: str, path: str, body: dict | None = None):
    conn = UnixHTTPConnection(sock, timeout=5)
    try:
        if body is None:
            conn.request(method, path, headers={"Connection": "close"})
        else:
            raw = json.dumps(body).encode("utf-8")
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
        st1, _, _ = _raw_unix_request(sock, "POST", "/v1/responses", req)
        assert st1 == 200  # already started streaming before tail usage arrived
        bstat = budget.status()
        assert bstat["terminal"] == "route_mismatch"
        assert bstat["unknown"] == pytest.approx(reserved_micro / 1_000_000, abs=1e-6)
        assert bstat["spent"] == 0.0

        # Subsequent request MUST be blocked because route is now terminal!
        st2, _, b2 = _raw_unix_request(sock, "POST", "/v1/responses", req)
        assert st2 == 429 and b"route_mismatch" in b2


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
    with serve(ModelRelay(sock_spoof, tx_spoof, tmp_path / "spoof.jsonl", budget=b_spoof, endpoint="/v1/responses", retries=0)):
        st, _, body = _raw_unix_request(sock_spoof, "POST", "/v1/responses", req)
        assert st == 409 and b"route_mismatch" in body
        assert b_spoof.status()["terminal"] == "route_mismatch"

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
