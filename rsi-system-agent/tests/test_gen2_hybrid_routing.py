"""Unit tests for Gen 2 hybrid model upstream routing (Director subscription + Subagent SOL gateway)."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import pytest

from integrations.gen2_thin._relay_support import StreamUsage
from integrations.gen2_ops import run_routing
from integrations.gen2_ops.control_plane import PreflightBlocked, auth_preflight
from integrations.gen2_thin.executor import Pi
from integrations.gen2_thin.model_budget import Pricing, RequestBudget, default_accepted_upstream_models
from integrations.gen2_thin.model_relay import (
    GatewayTransport,
    ModelGatewayRoute,
    ModelRelay,
    UnixHTTPConnection,
    serve,
)
from scripts.gen2_run import (
    DEFAULT_SUBAGENT_MAX_COST_USD,
    budget_route,
    frozen_policy,
    parse_and_validate_args,
    prepare_hybrid_budget_config,
    resolve_subagent_config,
    resolve_subagent_upstream,
)


class _FakeSSEResponse:
    def __init__(self, chunks: list[bytes], *, status: int = 200, headers: dict[str, str] | None = None):
        self.status = status
        self._chunks = list(chunks)
        self._headers = {k.lower(): v for k, v in (headers or {"content-type": "text/event-stream"}).items()}

    def getheader(self, name, default=None):
        return self._headers.get(name.lower(), default)

    def isclosed(self):
        return not self._chunks

    def read1(self, n):
        return self._chunks.pop(0) if self._chunks else b""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._chunks.clear()


class _FakeSubscription:
    key = None
    policy = "pause"

    def __init__(self, *, low: bool = False, response_model: str = "gpt-6.2-astra"):
        self.low = low
        self.response_model = response_model
        self.quota_calls = 0
        self.requests: list[tuple[str, dict]] = []

    def quota(self):
        self.quota_calls += 1
        return {"policy": self.policy, "used_percent": 99.0 if self.low else 15.0, "pause_until": None, "low": self.low}

    def request(self, endpoint, body, session, timeout):
        parsed = json.loads(body.decode("utf-8"))
        self.requests.append((endpoint, parsed))
        sse = (
            f'data: {{"type":"response.created","response":{{"id":"resp_sub_1","model":"{self.response_model}"}}}}\n\n'
            f'data: {{"type":"response.completed","response":{{"id":"resp_sub_1","model":"{self.response_model}",'
            f'"status":"completed","usage":{{"input_tokens":100,"output_tokens":40,'
            f'"input_tokens_details":{{"cached_tokens":20}}}}}}}}\n\n'
        ).encode("utf-8")
        return SimpleNamespace(close=lambda: None), _FakeSSEResponse(
            [sse],
            headers={
                "content-type": "text/event-stream",
                "x-codex-primary-used-percent": "15.0",
            },
        )


class _FakeGateway:
    def __init__(
        self,
        *,
        key: str = "sk-subagent-secret-token-xyz",
        upstream_model: str = "gpt-6.2-sol",
        response_id: str = "resp_gw_1",
        input_tokens: int = 200,
        output_tokens: int = 50,
        cached_tokens: int = 40,
        cache_write_tokens: int = 10,
        extra_headers: dict[str, str] | None = None,
    ):
        self.key = key
        self.upstream_model = upstream_model
        self.response_id = response_id
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.cached_tokens = cached_tokens
        self.cache_write_tokens = cache_write_tokens
        self.extra_headers = extra_headers or {}
        self.requests: list[tuple[str, dict]] = []

    def request(self, endpoint, body, session, timeout):
        parsed = json.loads(body.decode("utf-8"))
        self.requests.append((endpoint, parsed))
        if endpoint == "/v1/chat/completions":
            sse = (
                f'data: {{"id":"{self.response_id}","model":"{self.upstream_model}","object":"chat.completion.chunk",'
                f'"choices":[{{"index":0,"delta":{{"content":"OK"}},"finish_reason":"stop"}}]}}\n\n'
                f'data: {{"id":"{self.response_id}","model":"{self.upstream_model}","object":"chat.completion.chunk",'
                f'"choices":[],"usage":{{"prompt_tokens":{self.input_tokens},"completion_tokens":{self.output_tokens},'
                f'"prompt_tokens_details":{{"cached_tokens":{self.cached_tokens}}}}}}}\n\n'
                "data: [DONE]\n\n"
            ).encode("utf-8")
        else:
            sse = (
                f'data: {{"type":"response.created","model":"{parsed["model"]}",'
                f'"response":{{"id":"{self.response_id}","model":"{self.upstream_model}","status":"in_progress"}}}}\n\n'
                f'data: {{"type":"response.completed","model":"{parsed["model"]}",'
                f'"response":{{"id":"{self.response_id}","model":"{self.upstream_model}","status":"completed",'
                f'"usage":{{"input_tokens":{self.input_tokens},"output_tokens":{self.output_tokens},'
                f'"input_tokens_details":{{"cached_tokens":{self.cached_tokens},'
                f'"cache_write_tokens":{self.cache_write_tokens}}},'
                f'"output_tokens_details":{{"reasoning_tokens":5}}}}}}}}\n\n'
                "data: [DONE]\n\n"
            ).encode("utf-8")
        headers = {"content-type": "text/event-stream; charset=utf-8", **self.extra_headers}
        return SimpleNamespace(close=lambda: None), _FakeSSEResponse([sse], headers=headers)


def _post_unix(sock: Path, endpoint: str, payload: dict) -> tuple[int, bytes]:
    conn = UnixHTTPConnection(sock, timeout=10)
    raw = json.dumps(payload).encode("utf-8")
    try:
        conn.request("POST", endpoint, raw, {"Content-Type": "application/json", "Content-Length": str(len(raw))})
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def _hybrid_budget_spec(*, subagent_cap: str = "5.0") -> dict:
    return {
        "max_requests": 20,
        "max_cost_usd": subagent_cap,
        "account": "chatgpt-subscription",
        "account_max_cost_usd": "0",
        "subagent_account": "subagent-gw:test-run",
        "subagent_account_max_cost_usd": subagent_cap,
        "max_in_flight": 4,
        "account_max_in_flight": 4,
        "subagent_model": "phanrouter-PR-O-6.2-sol",
        "pricing": {
            "model": "gpt-6.2-astra",
            "context_window": 272000,
            "max_output_tokens": 32768,
            "input_per_million": "0",
            "output_per_million": "0",
        },
    }


def test_stream_usage_parses_litellm_responses_and_completions_usage():
    # PhanRouter /v1/responses emits cached_tokens, cache_write_tokens, reasoning_tokens
    su_resp = StreamUsage("/v1/responses")
    su_resp.feed(
        b'data: {"type":"response.completed","model":"phanrouter-PR-O-6.2-sol","response":'
        b'{"id":"resp_1","status":"completed","model":"gpt-6.2-sol","usage":'
        b'{"input_tokens":100,"output_tokens":25,'
        b'"input_tokens_details":{"cached_tokens":30,"cache_write_tokens":10},'
        b'"output_tokens_details":{"reasoning_tokens":7}}}}\n\n'
    )
    receipt = su_resp.receipt(False)
    assert receipt["stream_complete"] is True
    assert receipt["upstream_model"] == "gpt-6.2-sol"
    assert receipt["usage"] == {
        "input_tokens": 100,
        "output_tokens": 25,
        "cached_input_tokens": 30,
        "cache_write_input_tokens": 10,
        "reasoning_output_tokens": 7,
    }

    # LiteLLM /v1/chat/completions emits prompt_tokens / completion_tokens
    su_chat = StreamUsage("/v1/chat/completions")
    su_chat.feed(
        b'data: {"id":"resp_2","model":"phanrouter-PR-O-6.2-sol","choices":[{"finish_reason":"stop"}]}\n\n'
        b'data: {"id":"resp_2","model":"phanrouter-PR-O-6.2-sol","choices":[],'
        b'"usage":{"prompt_tokens":12,"completion_tokens":6,"prompt_tokens_details":{"cached_tokens":4},'
        b'"completion_tokens_details":{"reasoning_tokens":2}}}\n\n'
        b"data: [DONE]\n\n"
    )
    chat_receipt = su_chat.receipt(False)
    assert chat_receipt["stream_complete"] is True
    assert chat_receipt["upstream_model"] == "phanrouter-PR-O-6.2-sol"
    assert chat_receipt["usage"] == {
        "input_tokens": 12,
        "output_tokens": 6,
        "cached_input_tokens": 4,
        "reasoning_output_tokens": 2,
    }
    assert default_accepted_upstream_models("phanrouter-PR-O-6.2-sol") == ("gpt-6.2-sol",)
    assert default_accepted_upstream_models("gpt-6.2-astra") == ()


def test_hybrid_relay_routes_director_to_subscription_and_subagent_to_gateway(tmp_path):
    budget = RequestBudget(tmp_path / "budget.sqlite", "run-hybrid", time.time() + 120, **_hybrid_budget_spec())
    fake_sub = _FakeSubscription(low=False)
    fake_gw = _FakeGateway(
        upstream_model="gpt-6.2-sol",
        input_tokens=200,
        output_tokens=50,
        cached_tokens=40,
        cache_write_tokens=10,
    )
    sol_pricing = Pricing(
        model="phanrouter-PR-O-6.2-sol",
        context_window=272000,
        max_output_tokens=32768,
        input_per_million="2.50",
        output_per_million="15.00",
        cached_input_per_million="0.25",
        cache_write_per_million="2.50",
        accepted_models=("gpt-6.2-sol",),
    )
    audit_log = tmp_path / "model-relay.jsonl"
    cost_path = tmp_path / "COST_SUMMARY.json"

    with TemporaryDirectory(prefix="g2hyb-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock,
            None,
            audit_log,
            budget=budget,
            subscription=fake_sub,
            endpoint="/v1/responses",
            cost_summary_path=cost_path,
            subagent_gateway=fake_gw,
            subagent_models=("phanrouter-PR-O-6.2-sol",),
            subagent_pricing=sol_pricing,
            subagent_account="subagent-gw:test-run",
        )
        with serve(relay):
            # 1. Subagent call works WITHOUT ever consulting subscription quota
            fake_sub.low = True
            status_sub, _ = _post_unix(
                sock,
                "/v1/responses",
                {"model": "phanrouter-PR-O-6.2-sol", "stream": True, "input": "hello", "max_output_tokens": 64},
            )
            assert status_sub == 200
            assert fake_sub.quota_calls == 0
            assert len(fake_sub.requests) == 0
            assert len(fake_gw.requests) == 1
            assert fake_gw.requests[0][1]["model"] == "phanrouter-PR-O-6.2-sol"
            assert fake_gw.requests[0][1]["max_output_tokens"] == 64

            # 2. Director call routes to subscription ($0.00) and records rate-limit headers
            fake_sub.low = False
            status_dir, _ = _post_unix(
                sock,
                "/v1/responses",
                {"model": "gpt-6.2-astra", "stream": True, "input": "plan"},
            )
            assert status_dir == 200
            assert fake_sub.quota_calls == 1
            assert len(fake_sub.requests) == 1
            assert len(fake_gw.requests) == 1
            assert fake_sub.requests[0][1]["model"] == "gpt-6.2-astra"
            assert fake_sub.requests[0][1]["store"] is False

            # 3. Unknown model is rejected with 409 route_mismatch
            status_bad, bad_body = _post_unix(
                sock,
                "/v1/responses",
                {"model": "unauthorized-model", "stream": True, "input": "nope"},
            )
            assert status_bad == 409
            assert json.loads(bad_body)["error"]["code"] == "route_mismatch"

    summary = json.loads(cost_path.read_text(encoding="utf-8"))
    assert summary["upstream_mode"] == "hybrid"
    assert summary["allowed_models"] == ["gpt-6.2-astra", "phanrouter-PR-O-6.2-sol"]
    assert summary["rate_limit_headers"]["x-codex-primary-used-percent"] == "15.0"

    # Expected gateway cost: (200 - 40 - 10)*2.50 + 50*15.00 + 40*0.25 + 10*2.50
    # = 375 + 750 + 10 + 25 = 1160 micro-USD = 0.00116 USD
    expected_gw_usd = round(sol_pricing.price(200, 50, 40, 10) / 1_000_000, 6)
    assert expected_gw_usd == pytest.approx(0.00116)
    assert summary["usd_spent"] == pytest.approx(expected_gw_usd)

    dir_bucket = summary["by_model"]["gpt-6.2-astra"]
    assert dir_bucket["upstream_mode"] == "subscription"
    assert dir_bucket["requests"] == 1
    assert dir_bucket["errors"] == 0
    assert dir_bucket["input_tokens"] == 100
    assert dir_bucket["output_tokens"] == 40
    assert dir_bucket["cached_tokens"] == 20
    assert dir_bucket["usd_spent"] == 0.0

    sub_bucket = summary["by_model"]["phanrouter-PR-O-6.2-sol"]
    assert sub_bucket["upstream_mode"] == "gateway"
    assert sub_bucket["requests"] == 1
    assert sub_bucket["errors"] == 0
    assert sub_bucket["input_tokens"] == 200
    assert sub_bucket["output_tokens"] == 50
    assert sub_bucket["cached_tokens"] == 40
    assert sub_bucket["cache_write_tokens"] == 10
    assert sub_bucket["usd_spent"] == pytest.approx(expected_gw_usd)


def test_hybrid_relay_enforces_subagent_budget_cap_and_redacts_secrets(tmp_path):
    # Tiny cap: allows 1 request with max_output_tokens=16 (~$0.004 reservation), blocks once spent+reserved exceeds cap
    budget = RequestBudget(tmp_path / "budget.sqlite", "run-cap", time.time() + 120, **_hybrid_budget_spec(subagent_cap="0.006"))
    secret = "sk-live-SUPERSECRET-KEY-987654"
    fake_sub = _FakeSubscription(low=False)
    fake_gw = _FakeGateway(
        key=secret,
        upstream_model="gpt-6.2-sol",
        response_id=f"resp_{secret}_leak",
        input_tokens=1000,
        output_tokens=200,
        cached_tokens=0,
        cache_write_tokens=0,
        extra_headers={"retry-after": secret},
    )
    sol_pricing = Pricing(
        model="phanrouter-PR-O-6.2-sol",
        context_window=272000,
        max_output_tokens=32768,
        input_per_million="2.50",
        output_per_million="15.00",
        accepted_models=("gpt-6.2-sol",),
    )
    audit_log = tmp_path / "model-relay.jsonl"
    cost_path = tmp_path / "COST_SUMMARY.json"

    with TemporaryDirectory(prefix="g2cap-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock,
            None,
            audit_log,
            budget=budget,
            subscription=fake_sub,
            endpoint="/v1/responses",
            cost_summary_path=cost_path,
            model_gateways={
                "phanrouter-PR-O-6.2-sol": ModelGatewayRoute(
                    transport=fake_gw,
                    pricing=sol_pricing,
                    account="subagent-gw:test-run",
                    endpoint="/v1/responses",
                )
            },
        )
        with serve(relay):
            # Request 1 succeeds (spends 1000*2.5 + 200*15 = 5500 micro-USD = $0.0055 out of $0.006 cap)
            s1, _ = _post_unix(
                sock,
                "/v1/responses",
                {"model": "phanrouter-PR-O-6.2-sol", "stream": True, "input": "ok", "max_output_tokens": 200},
            )
            assert s1 == 200
            # Request 2 exceeds $0.006 cap and is blocked with 429 budget_exhausted before reaching gateway
            s2, b2 = _post_unix(
                sock,
                "/v1/responses",
                {"model": "phanrouter-PR-O-6.2-sol", "stream": True, "input": "over", "max_output_tokens": 200},
            )
            assert s2 == 429
            assert json.loads(b2)["error"]["code"] == "budget_exhausted"
            assert len(fake_gw.requests) == 1
            assert fake_sub.quota_calls == 0

    assert secret not in audit_log.read_text(encoding="utf-8")
    assert secret not in cost_path.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in audit_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows[0]["upstream_response_id"] is None
    assert rows[1]["upstream_mode"] == "gateway"
    assert rows[1]["error"] == "budget_exhausted"


def test_hybrid_relay_supports_completions_subagent_alongside_responses_director(tmp_path):
    budget = RequestBudget(tmp_path / "budget.sqlite", "run-mixed-ep", time.time() + 120, **_hybrid_budget_spec())
    fake_sub = _FakeSubscription(low=False)
    fake_gw = _FakeGateway(upstream_model="phanrouter-PR-O-6.2-sol", input_tokens=80, output_tokens=20, cached_tokens=10)
    sol_pricing = Pricing(
        model="phanrouter-PR-O-6.2-sol",
        context_window=272000,
        max_output_tokens=32768,
        input_per_million="2.00",
        output_per_million="10.00",
    )
    cost_path = tmp_path / "COST_SUMMARY.json"

    with TemporaryDirectory(prefix="g2mix-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock,
            None,
            tmp_path / "relay.jsonl",
            budget=budget,
            subscription=fake_sub,
            endpoint="/v1/responses",
            cost_summary_path=cost_path,
            subagent_gateway=fake_gw,
            subagent_models=("phanrouter-PR-O-6.2-sol",),
            subagent_pricing=sol_pricing,
            subagent_account="subagent-gw:test-run",
            subagent_endpoint="/v1/chat/completions",
        )
        with serve(relay):
            # Director on /v1/responses -> subscription
            s_dir, _ = _post_unix(sock, "/v1/responses", {"model": "gpt-6.2-astra", "stream": True, "input": "hi"})
            assert s_dir == 200
            # Subagent on /v1/chat/completions -> gateway
            s_sub, _ = _post_unix(
                sock,
                "/v1/chat/completions",
                {"model": "phanrouter-PR-O-6.2-sol", "stream": True, "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 32},
            )
            assert s_sub == 200
            assert fake_gw.requests[0][0] == "/v1/chat/completions"
            assert fake_gw.requests[0][1]["stream_options"] == {"include_usage": True}
            # Director attempting /v1/chat/completions -> rejected 409 route_mismatch
            s_wrong, body_wrong = _post_unix(
                sock,
                "/v1/chat/completions",
                {"model": "gpt-6.2-astra", "stream": True, "messages": [{"role": "user", "content": "bad"}]},
            )
            assert s_wrong == 409
            assert json.loads(body_wrong)["error"]["code"] == "route_mismatch"

    summary = json.loads(cost_path.read_text(encoding="utf-8"))
    assert summary["upstream_mode"] == "hybrid"
    assert summary["by_model"]["gpt-6.2-astra"]["upstream_mode"] == "subscription"
    assert summary["by_model"]["phanrouter-PR-O-6.2-sol"]["upstream_mode"] == "gateway"
    assert summary["by_model"]["phanrouter-PR-O-6.2-sol"]["usd_spent"] > 0


def test_gen2_run_cli_validation_hybrid_budget_and_pi_models_json(tmp_path):
    env_file = tmp_path / "gw.env"
    env_file.write_text("RSI_MODEL_BASE_URL=http://172.28.4.3:4000\nKAGGLE_PHANROUTER_API_KEY=sk-test-key\n", encoding="utf-8")
    env_file.chmod(0o600)

    # Valid hybrid CLI flags parse cleanly
    _, args = parse_and_validate_args([
        "--auth-mode", "subscription",
        "--model", "gpt-6.2-astra",
        "--subagent-model", "phanrouter-PR-O-6.2-sol",
        "--subagent-upstream", "gateway",
        "--subagent-gateway-env", str(env_file),
        "--subagent-max-cost-usd", "12.5",
        "--subagent-api-style", "responses",
    ])
    assert args.model == "gpt-6.2-astra"
    assert args.subagent_upstream == "gateway"
    assert args.subagent_gateway_env == env_file
    assert args.subagent_auth_header == "bearer"
    assert args.subagent_max_cost_usd == 12.5
    assert args.subagent_api_style == "responses"

    # Invalid CLI combinations fail fast
    with pytest.raises(SystemExit):
        parse_and_validate_args(["--subagent-upstream", "gateway", "--subagent-model", "phanrouter-PR-O-6.2-sol"])
    with pytest.raises(SystemExit):
        parse_and_validate_args(["--subagent-upstream", "inherit", "--subagent-gateway-env", str(env_file)])
    with pytest.raises(SystemExit):
        parse_and_validate_args(["--subagent-upstream", "gateway", "--subagent-gateway-env", str(env_file), "--no-subagent"])
    with pytest.raises(SystemExit):
        parse_and_validate_args([
            "--subagent-upstream", "gateway",
            "--subagent-gateway-env", str(env_file),
            "--subagent-max-cost-usd", "-5",
        ])

    # Subscription $0 contract gets real gateway fallback pricing & subagent account without mutating subscription account
    sub_budget_cfg = {
        "max_requests": 100,
        "max_cost_usd": "0",
        "account": "chatgpt-subscription",
        "account_max_cost_usd": "0",
        "max_in_flight": 4,
        "account_max_in_flight": 4,
        "pricing": {
            "model": "gpt-6.2-astra",
            "context_window": 272000,
            "max_output_tokens": 32768,
            "input_per_million": "0",
            "output_per_million": "0",
        },
    }
    sub_model, sub_think, extra_models, _ = resolve_subagent_config(args, sub_budget_cfg)
    assert sub_model == "phanrouter-PR-O-6.2-sol" and extra_models == ("phanrouter-PR-O-6.2-sol",)
    route = resolve_subagent_upstream(args, sub_budget_cfg, primary_model="gpt-6.2-astra", subagent_model=sub_model, run_id="ntl-1")
    assert route["api"] == "openai-responses"
    assert route["endpoint"] == "/v1/responses"
    assert route["max_cost_usd"] == "12.5"
    assert route["account"] == "subagent-gw:ntl-1"
    assert "gpt-6.2-sol" in route["pricing"].accepted_models
    assert float(route["pricing"].input_per_million) > 0 and float(route["pricing"].output_per_million) > 0

    # Default cap when --subagent-max-cost-usd omitted on $0 subscription contract
    _, args_default_cap = parse_and_validate_args([
        "--auth-mode", "subscription",
        "--subagent-model", "phanrouter-PR-O-6.2-sol",
        "--subagent-upstream", "gateway",
        "--subagent-gateway-env", str(env_file),
    ])
    route_def = resolve_subagent_upstream(
        args_default_cap, sub_budget_cfg, primary_model="gpt-6.2-astra", subagent_model="phanrouter-PR-O-6.2-sol", run_id="ntl-2",
    )
    assert route_def["max_cost_usd"] == DEFAULT_SUBAGENT_MAX_COST_USD

    prepared_cfg = prepare_hybrid_budget_config(sub_budget_cfg, route)
    assert prepared_cfg["max_cost_usd"] == "12.5"
    assert prepared_cfg["account_max_cost_usd"] == "0"
    assert prepared_cfg["subagent_account"] == "subagent-gw:ntl-1"
    assert prepared_cfg["subagent_account_max_cost_usd"] == "12.5"

    # Backward compatibility: inherit mode returns None and leaves budget & LAUNCH_POLICY untouched
    _, args_inherit = parse_and_validate_args(["--auth-mode", "subscription", "--subagent-model", "gpt-6.2-sol"])
    assert resolve_subagent_upstream(args_inherit, sub_budget_cfg, primary_model="gpt-6.2-astra", subagent_model="gpt-6.2-sol") is None
    priv_inherit = tmp_path / "priv-inherit"
    priv_inherit.mkdir()
    pol_inherit = frozen_policy(args_inherit, priv_inherit, resume=False, resolved_vision=True, subagent_model="gpt-6.2-sol")
    assert "subagent_upstream" not in pol_inherit

    # Pi models.json generation for responses & completions subagent API styles
    pub_resp = tmp_path / "pub-resp"
    pub_resp.mkdir()
    pi_resp = Pi(
        "gpt-6.2-astra", "openai-responses", 272000, 32768, True,
        extra_models=("phanrouter-PR-O-6.2-sol",),
        subagent_model="phanrouter-PR-O-6.2-sol",
        subagent_thinking="high",
        subagent_name="sol-worker",
        subagent_api="openai-responses",
    )
    pi_resp.configure(pub_resp, "# Opening\n")
    doc_resp = json.loads((pub_resp / "models.json").read_text(encoding="utf-8"))
    assert doc_resp["providers"]["gen2"]["baseUrl"] == "http://127.0.0.1:17889/v1"
    assert doc_resp["providers"]["gen2"]["api"] == "openai-responses"
    assert [m["id"] for m in doc_resp["providers"]["gen2"]["models"]] == ["gpt-6.2-astra", "phanrouter-PR-O-6.2-sol"]
    assert "model: gen2/phanrouter-PR-O-6.2-sol:high" in (pub_resp / "agents/sol-worker.md").read_text(encoding="utf-8")

    pub_comp = tmp_path / "pub-comp"
    pub_comp.mkdir()
    pi_comp = Pi(
        "gpt-6.2-astra", "openai-responses", 272000, 32768, True,
        extra_models=("phanrouter-PR-O-6.2-sol",),
        subagent_model="phanrouter-PR-O-6.2-sol",
        subagent_thinking="high",
        subagent_name="sol-worker",
        subagent_api="openai-completions",
    )
    pi_comp.configure(pub_comp, "# Opening\n")
    doc_comp = json.loads((pub_comp / "models.json").read_text(encoding="utf-8"))
    by_id = {m["id"]: m for m in doc_comp["providers"]["gen2"]["models"]}
    assert "api" not in by_id["gpt-6.2-astra"]  # inherits openai-responses
    assert by_id["phanrouter-PR-O-6.2-sol"]["api"] == "openai-completions"
    assert by_id["phanrouter-PR-O-6.2-sol"]["baseUrl"] == "http://127.0.0.1:17889/v1"
    assert by_id["phanrouter-PR-O-6.2-sol"]["compat"]["supportsUsageInStreaming"] is True


def test_budget_route_preflights_both_subscription_and_subagent_gateway(tmp_path, monkeypatch):
    import scripts.gen2_run as gen2_run_mod

    state_root = tmp_path / "state"
    state_root.mkdir(mode=0o700)
    gw_env = tmp_path / "provider.env"
    gw_env.write_text("RSI_MODEL_BASE_URL=http://172.28.4.3:4000\nKAGGLE_PHANROUTER_API_KEY=sk-test-preflight-123\n", encoding="utf-8")
    gw_env.chmod(0o600)

    # Confirm auth_preflight parses RSI_MODEL_BASE_URL + KAGGLE_PHANROUTER_API_KEY cleanly
    monkeypatch.setattr("integrations.gen2_ops.control_plane.current_host", lambda: "gpu16")
    monkeypatch.setattr("integrations.gen2_ops.control_plane.local_private", lambda p: p)
    parsed_gw = auth_preflight("gateway", gw_env, header="bearer")
    assert parsed_gw.origin == "http://172.28.4.3:4000"
    assert parsed_gw.header == "bearer"

    calls = {"token_validate": 0, "gateway": []}

    class _FakeTokenStore:
        def validate(self):
            calls["token_validate"] += 1
            return "acct-test"

    monkeypatch.setattr(run_routing, "local_private", lambda p: p)
    monkeypatch.setattr(run_routing, "private_directory", lambda p: (Path(p).mkdir(parents=True, exist_ok=True), Path(p))[1])
    monkeypatch.setattr(run_routing, "TokenStore", _FakeTokenStore)

    real_gateway = run_routing.gateway

    def _spy_gateway(path, header):
        calls["gateway"].append((Path(path), header))
        return real_gateway(path, header)

    monkeypatch.setattr(run_routing, "gateway", _spy_gateway)

    args = SimpleNamespace(
        state_root=state_root,
        auth_mode="subscription",
        auth_header="bearer",
        quota_policy="pause",
        quota_limit=95,
        gateway_env_file=None,
        fallback_gateway_env=None,
        subagent_upstream="gateway",
        subagent_gateway_env=gw_env,
        subagent_auth_header="bearer",
        subagent_max_cost_usd=10.0,
        subagent_api_style="auto",
        no_subagent=False,
    )
    cfg = {
        "max_requests": 20,
        "max_cost_usd": "0",
        "account": "chatgpt-subscription",
        "account_max_cost_usd": "0",
        "max_in_flight": 4,
        "account_max_in_flight": 4,
        "subagent_model": "phanrouter-PR-O-6.2-sol",
        "pricing": {
            "model": "gpt-6.2-astra",
            "context_window": 272000,
            "max_output_tokens": 32768,
            "input_per_million": "0",
            "output_per_million": "0",
        },
    }
    sub_route = resolve_subagent_upstream(
        args, cfg, primary_model="gpt-6.2-astra", subagent_model="phanrouter-PR-O-6.2-sol", run_id="preflight-run",
    )
    clean_cfg = prepare_hybrid_budget_config(cfg, sub_route)
    deadline = time.time() + 120
    budget, transport, subscription, fallback, model_gateways = budget_route(
        args, "preflight-run", deadline, clean_cfg, subagent_route=sub_route,
    )
    assert calls["token_validate"] == 1
    assert calls["gateway"] == [(gw_env, "bearer")]
    assert transport is None and subscription is not None and fallback is None
    assert "phanrouter-PR-O-6.2-sol" in model_gateways
    assert isinstance(model_gateways["phanrouter-PR-O-6.2-sol"].transport, GatewayTransport)
    assert budget.subagent_account == "subagent-gw:preflight-run"

    # Missing subagent gateway env fails preflight cleanly
    bad_route = {**sub_route, "gateway_env": tmp_path / "missing.env"}
    with pytest.raises(PreflightBlocked):
        budget_route(args, "preflight-run", deadline, clean_cfg, subagent_route=bad_route)
