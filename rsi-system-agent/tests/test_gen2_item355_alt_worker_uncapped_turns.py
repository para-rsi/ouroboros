"""Regression tests for Item #355: removing the fixed per-session turn cap on heterogeneous alt-worker sessions."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "integrations") not in sys.path:
    sys.path.insert(0, str(REPO / "integrations"))

from integrations.gen2_thin import model_relay, profile as profile_mod
from integrations.gen2_thin.model_budget import Pricing, RequestBudget
from integrations.gen2_thin.model_relay import ModelGatewayRoute, ModelRelay, UnixHTTPConnection, serve
from integrations.gen2_thin.profile import parse_profile, validate_resume_policy
import scripts.gen2_run as gen2_run


def _anthropic_sse(model_id: str, text: str = "ok") -> bytes:
    return (
        f'event: message_start\ndata: {{"type":"message_start","message":{{"id":"msg_1","model":"{model_id}",'
        f'"usage":{{"input_tokens":120,"cache_read_input_tokens":0,"output_tokens":1}}}}}}\n\n'
        f'event: content_block_start\ndata: {{"type":"content_block_start","index":0,"content_block":{{"type":"text","text":""}}}}\n\n'
        f'event: content_block_delta\ndata: {{"type":"content_block_delta","index":0,"delta":{{"type":"text_delta","text":"{text}"}}}}\n\n'
        f'event: content_block_stop\ndata: {{"type":"content_block_stop","index":0}}\n\n'
        f'event: message_delta\ndata: {{"type":"message_delta","delta":{{"stop_reason":"end_turn"}},"usage":{{"output_tokens":20}}}}\n\n'
        f'event: message_stop\ndata: {{"type":"message_stop"}}\n\n'
    ).encode("utf-8")


def _responses_sse(model_id: str) -> bytes:
    return (
        f'event: response.created\ndata: {{"type":"response.created","response":{{"id":"resp_1","model":"{model_id}","status":"in_progress"}}}}\n\n'
        f'event: response.completed\ndata: {{"type":"response.completed","response":{{"id":"resp_1","model":"{model_id}","status":"completed",'
        f'"usage":{{"input_tokens":40,"output_tokens":10,"total_tokens":50}}}}}}\n\n'
    ).encode("utf-8")


class _ScriptedOkResp:
    status = 200

    def __init__(self, payload: bytes):
        self._payload = payload
        self._sent = False

    def getheader(self, name, default=None):
        return "text/event-stream" if name.lower() == "content-type" else default

    def read1(self, n=-1):
        if self._sent:
            return b""
        self._sent = True
        return self._payload

    def read(self, n=-1):
        return self.read1(n)

    def isclosed(self):
        return self._sent

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class _StubTransport:
    def __init__(self, payload_fn, key="sk-test"):
        self.key = key
        self._payload_fn = payload_fn
        self.calls = 0

    def request(self, endpoint, body, session, timeout):
        self.calls += 1
        return SimpleNamespace(close=lambda: None), _ScriptedOkResp(self._payload_fn(endpoint, self.calls))


def _post_json(sock: Path, endpoint: str, payload: dict, headers: dict[str, str] | None = None):
    conn = UnixHTTPConnection(sock, timeout=5)
    try:
        req_headers = {"Content-Type": "application/json", **(headers or {})}
        conn.request("POST", endpoint, json.dumps(payload).encode("utf-8"), req_headers)
        r = conn.getresponse()
        return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
    finally:
        conn.close()


def _minimal_profile(tmp_path: Path, alt_worker: dict | None = None) -> dict:
    dev_dir = tmp_path / "dev"
    dev_dir.mkdir(exist_ok=True)
    sp = tmp_path / "sp"
    sp.mkdir(exist_ok=True)
    contract_p = tmp_path / "contract.json"
    contract_p.write_text("{}", encoding="utf-8")
    rules_p = tmp_path / "rules.md"
    rules_p.write_text("# rules\n", encoding="utf-8")
    doc = {
        "schema_version": "gen2-profile/v1",
        "line": "kaggle-live",
        "target": {
            "competition_or_board": "google-verifiable-quantum-circuit-compilation",
            "mode": "live",
            "contract_path": str(contract_p),
            "rules_path": str(rules_p),
            "dev_dir": str(dev_dir),
            "truth_path": str(tmp_path / "truth.csv"),
        },
        "startpoint": {"mode": "greenfield", "startpoint_path": str(sp)},
        "resources": {"worker": "local", "gpu_enabled": False},
        "timing_budget": {"seconds": 600, "seal_buffer": 60},
        "model_routing": {"auth_mode": "subscription", "model": "gpt-6.3-astra"},
        "network_research": {
            "l1_search": {"enabled": False},
            "l2_egress": {"enabled": False},
            "l3_dr": {"enabled": False},
            "fetch": {"enabled": False},
            "paper": {"enabled": False},
        },
        "submission": {"enabled": False},
        "post_run": {},
    }
    if alt_worker is not None:
        doc["alt_worker"] = alt_worker
    return doc


def test_item355_no_default_or_implicit_turn_cap_in_relay_profile_or_runner(tmp_path, monkeypatch):
    assert not hasattr(model_relay, "DEFAULT_ALT_WORKER_MAX_TURNS_PER_SESSION")
    assert not hasattr(profile_mod, "DEFAULT_ALT_WORKER_MAX_TURNS_PER_SESSION")
    assert "max_turns_per_session" not in ModelGatewayRoute.__dataclass_fields__
    assert "alt_worker_session_turn_cap_reached" not in model_relay._NON_RETRYABLE_ERROR_CODES

    # 1) Profile parsing drops retired max_turns_per_session from top-level, rate_limits, and model_routing.alt_worker
    for raw_alt in (
        {"enabled": True, "model": "claude-opus-5-5", "max_calls_per_run": 10},
        {"enabled": True, "model": "claude-opus-5-5", "max_calls_per_run": 10, "max_turns_per_session": 20},
        {"enabled": True, "model": "claude-opus-5-5", "max_calls_per_run": 10, "max_turns_per_session": 0},
        {"enabled": True, "model": "claude-opus-5-5", "rate_limits": {"max_calls_per_run": 10, "max_turns_per_session": 20}},
    ):
        parsed = parse_profile(_minimal_profile(tmp_path, alt_worker=raw_alt))
        assert "max_turns_per_session" not in parsed["alt_worker"]
        assert parsed["alt_worker"]["max_calls_per_run"] == 10

    nested_doc = _minimal_profile(tmp_path)
    nested_doc["model_routing"]["alt_worker"] = {
        "enabled": True,
        "model": "claude-opus-5-5",
        "max_calls_per_run": 8,
        "max_turns_per_session": 20,
    }
    nested_parsed = parse_profile(nested_doc)
    assert "max_turns_per_session" not in nested_parsed["alt_worker"]
    assert nested_parsed["alt_worker"]["max_calls_per_run"] == 8

    # 2) Unknown keys in alt_worker / rate_limits are still strictly rejected
    with pytest.raises(ValueError, match="unknown"):
        parse_profile(_minimal_profile(tmp_path, alt_worker={"enabled": True, "bogus": 1}))
    with pytest.raises(ValueError, match="unknown"):
        parse_profile(_minimal_profile(tmp_path, alt_worker={"enabled": True, "rate_limits": {"bogus": 1}}))

    # 3) gen2_run resolve_alt_worker_route and _enforce_locked_alt_worker_cfg never emit max_turns_per_session
    key_dir = tmp_path / ".config" / "phanthy-local-api"
    key_dir.mkdir(parents=True)
    key_file = key_dir / "api-key"
    key_file.write_text("sk-phanthy-test-key\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path))

    route = gen2_run.resolve_alt_worker_route(
        {
            "alt_worker": {
                "enabled": True,
                "model": "claude-opus-5-5",
                "max_calls_per_run": 10,
                "max_turns_per_session": 20,
                "key_file": "~/.config/phanthy-local-api/api-key",
            }
        },
        run_id="r-test",
    )
    assert route is not None
    assert "max_turns_per_session" not in route
    assert route["max_calls_per_run"] == 10


def test_item355_resume_policy_compat_with_r18_frozen_launch_policy():
    r18_frozen_alt = {
        "accepted_upstream_models": ["claude-opus-5-5"],
        "anthropic_version": "2023-06-01",
        "auth_header": "x-api-key",
        "caller_scope": "director_only",
        "context_window": 1000000,
        "effort": "high",
        "enabled": True,
        "endpoint": "/v1/messages",
        "forbidden_endpoints": ["/v1/messages/count_tokens"],
        "key_file": "~/.config/phanthy-local-api/api-key",
        "max_calls_per_run": 10,
        "max_concurrent_calls": 1,
        "max_output_tokens": "[REDACTED]",
        "max_turns_per_session": 20,
        "min_remaining_total_credits": 3000,
        "model": "claude-opus-5-5",
        "name": "alt-worker",
        "origin": "http://127.0.0.1:8789",
        "pi_api": "anthropic-messages",
        "quota_probe_url": "http://127.0.0.1:8789/v1/quota",
        "upstream": "gateway",
    }
    current_alt = {k: v for k, v in r18_frozen_alt.items() if k != "max_turns_per_session"}
    frozen = {"mode": "live", "alt_worker": r18_frozen_alt, "startpoint": {"mode": "warm"}}
    current = {"mode": "live", "alt_worker": current_alt, "startpoint": {"mode": "resume"}}

    # Frozen R18 policy with max_turns_per_session=20 matches new policy without it
    validate_resume_policy(frozen, current)

    # Drift on active fields still fails closed
    for field, new_val in (
        ("max_calls_per_run", 11),
        ("enabled", False),
        ("model", "claude-fable-5-2"),
        ("min_remaining_total_credits", 1000),
    ):
        drifted = json.loads(json.dumps(current))
        drifted["alt_worker"][field] = new_val
        with pytest.raises(ValueError, match="drifted field\\(s\\): alt_worker"):
            validate_resume_policy(frozen, drifted)


def test_item355_single_session_past_25_turns_restart_and_all_guardrails_intact(tmp_path):
    """Single session crosses turns 20, 24, 25+ across restart with 1 call charged while all other guardrails hold."""
    alt_token = "tok-director-only-355"
    credits = [50000]
    alt_tx = _StubTransport(lambda _ep, n: _anthropic_sse("claude-opus-5-5", f"turn-{n}"))
    primary_tx = _StubTransport(lambda _ep, _n: _responses_sse("gpt-6.3-astra"))
    sub_tx = _StubTransport(lambda _ep, _n: _responses_sse("gpt-6.2-sol"))
    state_path = tmp_path / "alt-worker-state.json"

    def _build_relay(tag: str, *, deadline_offset: float = 600.0, max_calls: int = 2, max_requests: int = 80):
        primary_doc = {
            "model": "gpt-6.3-astra",
            "context_window": 400000,
            "max_output_tokens": 16384,
            "input_per_million": "0",
            "output_per_million": "0",
        }
        sub_pricing = Pricing(
            model="gpt-6.2-sol",
            context_window=400000,
            max_output_tokens=16384,
            input_per_million="0",
            output_per_million="0",
            accepted_models=("gpt-6.2-sol",),
        )
        alt_pricing = Pricing(
            model="claude-opus-5-5",
            context_window=1000000,
            max_output_tokens=16384,
            input_per_million="0",
            output_per_million="0",
            accepted_models=("claude-opus-5-5",),
        )
        budget = RequestBudget(
            tmp_path / f"budget-{tag}.sqlite",
            f"run-{tag}",
            time.time() + deadline_offset,
            account="main",
            max_cost_usd="10",
            account_max_cost_usd="10",
            max_requests=max_requests,
            max_in_flight=4,
            account_max_in_flight=4,
            pricing=primary_doc,
            subagent_account="sub-gw",
            subagent_account_max_cost_usd="10",
            subagent_model="gpt-6.2-sol",
            alt_worker_account="alt-gw",
            alt_worker_account_max_cost_usd="0",
            alt_worker_model="claude-opus-5-5",
        )
        sock = tmp_path / f"relay-{tag}.sock"
        relay = ModelRelay(
            sock,
            primary_tx,
            tmp_path / f"relay-{tag}.jsonl",
            budget=budget,
            endpoint="/v1/responses",
            retries=0,
            route_state_path=state_path,
            model_gateways={
                "gpt-6.2-sol": ModelGatewayRoute(
                    transport=sub_tx,
                    pricing=sub_pricing,
                    account="sub-gw",
                    endpoint="/v1/responses",
                ),
                "claude-opus-5-5": ModelGatewayRoute(
                    transport=alt_tx,
                    pricing=alt_pricing,
                    account="alt-gw",
                    endpoint="/v1/messages",
                    caller_scope="director_only",
                    max_calls_per_run=max_calls,
                    max_concurrent_calls=1,
                    min_remaining_total_credits=3000,
                    quota_probe_fn=lambda: {"total_remaining_credits": credits[0], "pools": []},
                    forbidden_endpoints=("/v1/messages/count_tokens",),
                    non_terminal_on_failure=True,
                    is_alt_worker=True,
                    director_token=alt_token,
                ),
            },
        )
        return sock, relay, budget

    alt_req = {"model": "claude-opus-5-5", "max_tokens": 128, "stream": True, "messages": [{"role": "user", "content": "x"}]}
    dir_hdrs = {
        "X-RSI-Caller-Role": "director",
        "X-RSI-Alt-Token": alt_token,
        "X-RSI-Alt-Session-Id": "sub-s1:r1",
    }

    # Phase 1: Run 22 turns in session 1 (crossing old 20-turn cap), verify guardrails + other routes
    sock1, relay1, budget1 = _build_relay("p1", max_calls=2)
    with serve(relay1):
        for turn in range(1, 23):
            st, _, body = _post_json(sock1, "/v1/messages", alt_req, dir_hdrs)
            assert st == 200 and f"turn-{turn}".encode() in body
            assert relay1.route_call_counts()["claude-opus-5-5"] == 1
            assert relay1.route_session_turns()["claude-opus-5-5"]["sub-s1:r1"] == turn

        # Primary and normal subagent routes remain completely unaffected
        st_p, _, _ = _post_json(sock1, "/v1/responses", {"model": "gpt-6.3-astra", "stream": True, "input": "hi"})
        assert st_p == 200
        st_s, _, _ = _post_json(sock1, "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "hi"})
        assert st_s == 200

        # Director-only permission & token guardrails still hold
        st_sub, _, b_sub = _post_json(
            sock1,
            "/v1/messages",
            alt_req,
            {"X-RSI-Caller-Role": "subagent", "X-RSI-Subagent-Job-Id": "j1", "X-RSI-Alt-Token": alt_token, "X-RSI-Alt-Session-Id": "sub-s1:r1"},
        )
        assert st_sub == 403 and b"alt_worker_director_only" in b_sub
        st_badtok, _, b_badtok = _post_json(
            sock1, "/v1/messages", alt_req, {"X-RSI-Caller-Role": "director", "X-RSI-Alt-Token": "wrong", "X-RSI-Alt-Session-Id": "sub-s1:r1"}
        )
        assert st_badtok == 403 and b"alt_worker_director_only" in b_badtok
        st_ep, _, b_ep = _post_json(sock1, "/v1/messages/count_tokens", alt_req, dir_hdrs)
        assert st_ep == 403 and b"alt_worker_endpoint_forbidden" in b_ep
        assert budget1.status()["terminal"] is None

    # Phase 2: Restart relay reading persisted alt-worker-state.json; continue turns 23..26 on same session!
    sock2, relay2, budget2 = _build_relay("p2", max_calls=2)
    assert relay2.route_call_counts()["claude-opus-5-5"] == 1
    assert relay2.route_session_turns()["claude-opus-5-5"] == {"sub-s1:r1": 22}
    with serve(relay2):
        for turn in range(23, 27):
            st, _, body = _post_json(sock2, "/v1/messages", alt_req, dir_hdrs)
            assert st == 200 and f"turn-{turn}".encode() in body
            assert relay2.route_call_counts()["claude-opus-5-5"] == 1
            assert relay2.route_session_turns()["claude-opus-5-5"]["sub-s1:r1"] == turn

        # Quota credit reserve (< 3000) still blocks turn 27 non-terminally
        credits[0] = 2999
        st_q, _, b_q = _post_json(sock2, "/v1/messages", alt_req, dir_hdrs)
        assert st_q == 402 and b"alt_worker_quota_low" in b_q
        assert budget2.status()["terminal"] is None
        credits[0] = 50000

        # Session 2 consumes call #2; Session 3 hits max_calls_per_run=2 with X-Should-Retry: false
        st_s2, _, _ = _post_json(sock2, "/v1/messages", alt_req, {**dir_hdrs, "X-RSI-Alt-Session-Id": "sub-s2:r1"})
        assert st_s2 == 200
        assert relay2.route_call_counts()["claude-opus-5-5"] == 2
        st_s3, hdrs_s3, b_s3 = _post_json(sock2, "/v1/messages", alt_req, {**dir_hdrs, "X-RSI-Alt-Session-Id": "sub-s3:r1"})
        assert st_s3 == 429 and b"alt_worker_call_cap_reached" in b_s3
        assert hdrs_s3.get("x-should-retry") == "false"
        assert budget2.status()["terminal"] is None

    # Phase 3: Run deadline still terminates requests past deadline even for existing session
    sock3, relay3, budget3 = _build_relay("p3", deadline_offset=-5.0, max_calls=2)
    with serve(relay3):
        st_dl, _, b_dl = _post_json(sock3, "/v1/messages", alt_req, dir_hdrs)
        assert st_dl == 429 and b"budget_exhausted" in b_dl
        assert budget3.status()["terminal"] == "budget_exhausted"
