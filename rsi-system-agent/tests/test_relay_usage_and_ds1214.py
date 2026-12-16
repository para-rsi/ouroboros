"""Exercise real HTTP framing, ledger settlement, audit and Pi export together."""
import io
import json
import time
from types import SimpleNamespace

import pytest

from integrations.ouroboros_core import quota_routing as routing
from integrations.ouroboros_core.executor import Pi
from integrations.ouroboros_core.model_budget import Pricing, RequestBudget
from integrations.ouroboros_core.model_relay import ModelRelay, UnixHTTPConnection, serve
from integrations.ouroboros_ops import run_routing


class Stream(io.BytesIO):
    status = 200

    def __init__(self, data, media):
        super().__init__(data)
        self.media = media

    def getheaders(self):
        return [("Content-Type", self.media)] if self.media else []

    def getheader(self, key, default=None):
        return dict(self.getheaders()).get(key, default)

    def read1(self, size):
        return self.read(7)


RESPONSES = {
    "type": "response.completed",
    "response": {"usage": {"input_tokens": 120, "output_tokens": 33, "input_tokens_details": {"cached_tokens": 20}}},
}
CHAT = {"choices": [], "usage": {
    "prompt_tokens": 120, "completion_tokens": 33, "prompt_tokens_details": {"cached_tokens": 20},
}}
ANTHROPIC = [
    {"type": "message_start", "message": {"usage": {
        "input_tokens": 90, "cache_read_input_tokens": 20, "cache_creation_input_tokens": 10, "output_tokens": 1,
    }}},
    {"type": "message_delta", "usage": {"output_tokens": 33}},
]


@pytest.mark.parametrize("endpoint,events,media", [
    ("responses", [RESPONSES], "text/event-stream"),
    ("responses", [RESPONSES], "application/octet-stream"),
    ("responses", [RESPONSES], ""),
    ("chat/completions", [CHAT], "text/event-stream"),
    ("messages", ANTHROPIC, "text/event-stream"),
])
def test_usage(tmp_path, endpoint, events, media):
    wire = "".join("data: " + json.dumps(event) + "\r\n\r\n" for event in events).encode()
    if not media:
        wire = wire.replace(b', "response":', b',\r\ndata: "response":')
    upstream = SimpleNamespace(request=lambda *args: (None, Stream(wire, media)), quota=lambda: {})
    pricing = Pricing("gpt-6.3-astra", 32000, 100, "2", "10", cached_input_per_million="1", cache_write_per_million="5")
    budget = RequestBudget(tmp_path / "ledger", "run", time.time() + 60, pricing=pricing, max_requests=5,
                           max_cost_usd=1, account="test", account_max_cost_usd=2, max_in_flight=1, account_max_in_flight=1)
    audit, summary = tmp_path / "model_audit.jsonl", tmp_path / "cost_summary.json"
    sock = tmp_path / "s"
    relay = ModelRelay(sock, upstream if media else None, audit, budget=budget,
                       subscription=None if media else upstream, cost_summary_path=summary,
                       telemetry_export_dir=tmp_path, run_id="run")
    with serve(relay):
        client = UnixHTTPConnection(sock)
        client.request("POST", "/v1/" + endpoint, json.dumps({"model": pricing.model, "stream": True}))
        assert client.getresponse().read() == wire
        client.close()
    writes = 10 if endpoint == "messages" else 0
    cost = (550 + 3 * writes) / 1e6 if media else 0
    for row in (json.loads(audit.read_text()), json.loads(summary.read_text())):
        assert [row[k] for k in ("input_tokens", "output_tokens", "cached_tokens", "cache_write_tokens")] == [120, 33, 20, writes]
        assert row["cost_usd"] == cost
    assert row["errors"] == 0 and row["usd_spent"] == cost
    usage = json.loads((tmp_path / "run.jsonl").read_text().splitlines()[-1])["message"]["usage"]
    assert (usage["input"], usage["cacheRead"], usage["cacheWrite"], usage["totalTokens"]) == (100 - writes, 20, writes, 153)


def test_ds1214_direct_and_overflow(tmp_path):
    model = routing.DS1214
    shared = "phanrouter-" + routing.DS1017
    pricing = Pricing(model, 32000, 100, "2", "10")
    direct = run_routing._direct_rsi_legs(SimpleNamespace(origin=routing.DEFAULT_RSI_API_ORIGIN + "/v1"), pricing, "a")
    assert direct[0].upstream_model == shared
    assert not run_routing._direct_rsi_legs(SimpleNamespace(origin=routing.DEFAULT_PERSONAL_ORIGIN), pricing, "a")
    for role in ("director", "subagent", "visual_judge"):
        legs = routing.resolve_route_legs(role, model, "personal_then_rsi")
        assert [leg["upstream_model"] for leg in legs] == [model, shared]
    body = json.dumps({"model": model, "reasoning": {"effort": "none"}, "reasoning_effort": "xhigh"}).encode()
    for prepared in (pricing.prepare(body, "/v1/responses")[0], routing.sanitize_cross_pool_responses_body(body, target_model=shared)):
        doc = json.loads(prepared)
        assert doc["reasoning"]["effort"] == "low" and doc["reasoning_effort"] == "high"
    assert routing.normalize_reasoning_effort(shared, "medium") == "medium"
    Pi(model).configure(tmp_path)
    entry = json.loads((tmp_path / "models.json").read_text())["providers"]["gen2"]["models"][0]
    assert {k for k, v in entry["thinkingLevelMap"].items() if v} == {"low", "high", "max"}


def test_personal_only_never_falls_through(tmp_path, monkeypatch):
    cfg = run_routing.fixture_budget()
    cfg["pricing"]["model"] = routing.DS1214
    role = {"model": routing.DS1214, "route_mode": "personal_only"}
    args = SimpleNamespace(state_root=tmp_path, auth_mode="gateway", auth_header="bearer", gateway_env_file=None,
                           _pool_routing={"roles": {"director": role}})
    monkeypatch.setattr(run_routing, "gateway", lambda *args: object())
    def unavailable():
        raise OSError("unavailable")
    monkeypatch.setattr(run_routing, "_personal_tx", unavailable)
    with pytest.raises(ValueError, match="no available transport legs"):
        run_routing.budget_route(args, "run", time.time() + 60, cfg)
