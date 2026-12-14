"""Comprehensive tests for Item #385 unified 3-pool quota-aware routing in gen2_thin & gen2_run."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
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
    ModelGatewayRoute,
    ModelRelay,
    PoolLeg,
    UnixHTTPConnection,
    serve,
)
from integrations.gen2_thin.profile import load_profile
from integrations.gen2_thin.quota_routing import (
    DEFAULT_PERSONAL_RESERVE_CREDITS,
    POOL_PERSONAL,
    POOL_RSI_API,
    POOL_SUBSCRIPTION,
    PhanthyQuotaCache,
    ROUTE_MODE_PERSONAL_ONLY,
    ROUTE_MODE_PERSONAL_THEN_RSI,
    ROUTE_MODE_PERSONAL_THEN_SUBSCRIPTION,
    ROUTE_MODE_RSI_ONLY,
    ROUTE_MODE_SUBSCRIPTION_ONLY,
    allowed_route_modes,
    canonical_model_id,
    parse_pool_routing_block,
    reject_agy_identifier,
    resolve_route_legs,
    sanitize_cross_pool_responses_body,
)
from integrations.gen2_ops import run_routing
from integrations.gen2_thin.telemetry_export import relay_row_to_pi_record
import scripts.gen2_run as gen2_run


def _responses_sse(model_id: str, resp_id: str = "resp_1", *, in_tok: int = 120, out_tok: int = 20, cached: int = 40) -> bytes:
    return (
        f'data: {{"type":"response.created","response":{{"id":"{resp_id}","model":"{model_id}","status":"in_progress"}}}}\n\n'
        f'data: {{"type":"response.output_text.delta","delta":"OK"}}\n\n'
        f'data: {{"type":"response.completed","response":{{"id":"{resp_id}","model":"{model_id}","status":"completed",'
        f'"usage":{{"input_tokens":{in_tok},"output_tokens":{out_tok},'
        f'"input_tokens_details":{{"cached_tokens":{cached},"cache_write_tokens":0}}}}}}}}\n\n'
    ).encode("utf-8")


def _chat_sse(model_id: str, resp_id: str = "chatcmpl_1", *, in_tok: int = 100, out_tok: int = 15) -> bytes:
    return (
        f'data: {{"id":"{resp_id}","object":"chat.completion.chunk","model":"{model_id}","choices":[{{"index":0,"delta":{{"content":"OK"}},"finish_reason":null}}]}}\n\n'
        f'data: {{"id":"{resp_id}","object":"chat.completion.chunk","model":"{model_id}","choices":[{{"index":0,"delta":{{}},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":{in_tok},"completion_tokens":{out_tok},"total_tokens":{in_tok + out_tok}}}}}\n\n'
        'data: [DONE]\n\n'
    ).encode("utf-8")


def _anthropic_sse(model_id: str, resp_id: str = "msg_1", *, in_tok: int = 90, out_tok: int = 18) -> bytes:
    return (
        f'event: message_start\ndata: {{"type":"message_start","message":{{"id":"{resp_id}","type":"message","role":"assistant","model":"{model_id}","usage":{{"input_tokens":{in_tok},"output_tokens":0}}}}}}\n\n'
        f'event: content_block_delta\ndata: {{"type":"content_block_delta","index":0,"delta":{{"type":"text_delta","text":"OK"}}}}\n\n'
        f'event: message_delta\ndata: {{"type":"message_delta","delta":{{"stop_reason":"end_turn"}},"usage":{{"output_tokens":{out_tok}}}}}\n\n'
        f'event: message_stop\ndata: {{"type":"message_stop"}}\n\n'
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


class _ScriptedTx:
    def __init__(self, origin: str, key: str | None, handler):
        self.origin = origin
        self.key = key
        self._handler = handler
        self.calls: list[tuple[str, dict]] = []

    def request(self, endpoint, body, session, timeout):
        parsed = json.loads(body.decode("utf-8"))
        self.calls.append((endpoint, parsed))
        res = self._handler(endpoint, parsed, len(self.calls))
        if isinstance(res, BaseException):
            raise res
        return SimpleNamespace(close=lambda: None), res


class _FakeSubTx:
    key = None
    policy = "pause"

    def __init__(self, *, handler=None):
        self.calls: list[tuple[str, dict]] = []
        self._low = False
        self._handler = handler

    def quota(self):
        return {"policy": "pause", "used_percent": 99.0 if self._low else 15.0, "pause_until": (time.time() + 60) if self._low else None, "low": self._low}

    def request(self, endpoint, body, session, timeout):
        parsed = json.loads(body.decode("utf-8"))
        self.calls.append((endpoint, parsed))
        if self._handler is not None:
            res = self._handler(endpoint, parsed, len(self.calls))
            if isinstance(res, BaseException):
                raise res
            return SimpleNamespace(close=lambda: None), res
        return SimpleNamespace(close=lambda: None), _StubResp(200, [_responses_sse(parsed["model"], f"sub_{len(self.calls)}")])


def _post(sock: Path, endpoint: str, payload: dict, extra_headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
    conn = UnixHTTPConnection(sock, timeout=10)
    raw = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Content-Length": str(len(raw)), **(extra_headers or {})}
    try:
        conn.request("POST", endpoint, raw, headers)
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


def _make_budget(tmp_path: Path, run_id: str, *, primary_model: str = "gpt-6.3-astra", sub_model: str = "gpt-6.2-sol", alt_model: str | None = None) -> RequestBudget:
    return RequestBudget(
        tmp_path / f"budget-{run_id}.sqlite",
        run_id,
        time.time() + 180,
        max_requests=50,
        max_cost_usd="50.0",
        account="main-acct",
        account_max_cost_usd="50.0",
        subagent_account=f"sub:{run_id}",
        subagent_account_max_cost_usd="50.0",
        alt_worker_account=f"alt:{run_id}" if alt_model else None,
        alt_worker_account_max_cost_usd="0" if alt_model else None,
        max_in_flight=8,
        account_max_in_flight=8,
        subagent_model=sub_model,
        alt_worker_model=alt_model,
        pricing={
            "model": primary_model,
            "context_window": 272000,
            "max_output_tokens": 32768,
            "input_per_million": "0",
            "output_per_million": "0",
        },
    )


def _pricing(model_id: str, *, inp: str = "0", out: str = "0", accepted: tuple[str, ...] = ()) -> Pricing:
    return Pricing(
        model=model_id,
        context_window=272000,
        max_output_tokens=32768,
        input_per_million=inp,
        output_per_million=out,
        cached_input_per_million="0",
        cache_write_per_million="0",
        accepted_models=accepted or (model_id,),
    )


def test_quota_cache_singleflight_and_hysteresis_and_reset():
    """60s singleflight deduplicates concurrent probes; 8000 reserve + 500 hysteresis prevents flap and auto-recovers after reset."""
    now = [1000.0]
    probe_calls = []
    quota_state = {"cloud": 24000, "non_cloud": 5000}
    barrier_entered = threading.Event()

    def _probe():
        probe_calls.append(1)
        barrier_entered.set()
        time.sleep(0.05)
        return {
            "environment_quotas": {
                "cloud_desktop": {"remaining_credits": quota_state["cloud"], "total_credits": 30000, "used_credits": 30000 - quota_state["cloud"], "resets_at": "2026-12-14T16:00:00.000Z"},
                "non_cloud": {"remaining_credits": quota_state["non_cloud"], "total_credits": 5000, "used_credits": 5000 - quota_state["non_cloud"], "resets_at": "2026-12-14T16:00:00.000Z"},
            }
        }

    cache = PhanthyQuotaCache(probe_fn=_probe, ttl_sec=60.0, clock=lambda: now[0])
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(cache.get_quota) for _ in range(10)]
        snaps = [f.result() for f in futs]
    assert len(probe_calls) == 1, f"Singleflight must collapse 10 concurrent callers to 1 probe, got {len(probe_calls)}"
    assert all(s["total_remaining_credits"] == 29000 and s["total_credits"] == 35000 for s in snaps)

    # Still cached at +30s
    now[0] += 30.0
    ok, reason, _ = cache.should_use_personal(reserve_credits=8000, hysteresis_credits=500, route_key="subagent")
    assert ok is True and reason is None and len(probe_calls) == 1

    # Drop below 8000 at +65s -> switches to fallback
    now[0] += 35.0
    quota_state["cloud"] = 3000
    quota_state["non_cloud"] = 5000  # total == 8000 <= 8000
    ok, reason, _ = cache.should_use_personal(reserve_credits=8000, hysteresis_credits=500, route_key="subagent")
    assert ok is False and reason == "quota_below_reserve" and len(probe_calls) == 2

    # Slight recovery to 8300 (<= 8000 + 500) -> hysteresis holds on fallback
    now[0] += 65.0
    quota_state["cloud"] = 3300
    ok, reason, _ = cache.should_use_personal(reserve_credits=8000, hysteresis_credits=500, route_key="subagent")
    assert ok is False and reason == "quota_hysteresis_hold" and len(probe_calls) == 3

    # Daily 00:00 reset to 35000 -> auto failback to Pool A
    now[0] += 65.0
    quota_state["cloud"] = 30000
    quota_state["non_cloud"] = 5000
    ok, reason, snap = cache.should_use_personal(reserve_credits=8000, hysteresis_credits=500, route_key="subagent")
    assert ok is True and reason is None and snap["total_remaining_credits"] == 35000


def test_agy_forbidden_and_compat_matrix():
    """AGY is rejected everywhere and role x model matrix rejects illegal combinations."""
    for bad in ("agy-pro", "antigravity-gemini", "my_agy_model"):
        with pytest.raises(ValueError, match="agy_forbidden_in_gen2"):
            reject_agy_identifier(bad)
    with pytest.raises(ValueError, match="incompatible_pool_route"):
        resolve_route_legs("subagent", "deepseek-v4.1-flash-1017", ROUTE_MODE_SUBSCRIPTION_ONLY)
    with pytest.raises(ValueError, match="incompatible_pool_route"):
        resolve_route_legs("visual_judge", "gpt-6.2-sol", ROUTE_MODE_SUBSCRIPTION_ONLY)
    with pytest.raises(ValueError, match="incompatible_pool_route"):
        resolve_route_legs("alt_worker", "claude-opus-5-5", ROUTE_MODE_PERSONAL_THEN_RSI)

    # Subagent supports subscription for gpt-6.2-sol and gpt-6.2-astra
    assert ROUTE_MODE_PERSONAL_THEN_SUBSCRIPTION in allowed_route_modes("subagent", "gpt-6.2-sol")
    assert ROUTE_MODE_SUBSCRIPTION_ONLY in allowed_route_modes("subagent", "gpt-6.2-sol")
    assert ROUTE_MODE_PERSONAL_THEN_SUBSCRIPTION in allowed_route_modes("subagent", "gpt-6.2-astra")
    assert canonical_model_id("phanrouter-PR-O-6.2-sol") == "gpt-6.2-sol"
    legs = resolve_route_legs("subagent", "gpt-6.2-sol", ROUTE_MODE_PERSONAL_THEN_RSI)
    assert [(l["pool"], l["upstream_model"]) for l in legs] == [
        (POOL_PERSONAL, "gpt-6.2-sol"),
        (POOL_RSI_API, "phanrouter-PR-O-6.2-sol"),
    ]


@pytest.mark.parametrize(
    "fail_kind,fail_status,fail_body,expect_failover,expect_cooldown_min",
    [
        ("http", 402, b'{"error":{"code":"insufficient_credits"}}', True, 30.0),
        ("http", 401, b'{"error":{"message":"invalid local key"}}', True, 300.0),
        ("http", 429, b'{"error":{"message":"rate limited"}}', True, 60.0),
        ("http", 502, b'{"error":{"message":"bad gateway"}}', True, 60.0),
        ("http", 503, b'{"error":{"message":"unavailable"}}', True, 60.0),
        ("http", 504, b'{"error":{"message":"timeout"}}', True, 60.0),
        ("http", 400, b'{"error":{"message":"You exceeded your current quota"}}', True, 30.0),
        ("conn", None, b"", True, 60.0),
        ("http", 400, b'{"error":{"message":"invalid parameter foo"}}', False, 0.0),
        ("http", 403, b'{"error":{"message":"forbidden model permission"}}', False, 0.0),
    ],
)
def test_pre_output_failover_matrix_and_cooldowns(tmp_path, fail_kind, fail_status, fail_body, expect_failover, expect_cooldown_min):
    """Pre-output 402/401/429/502/503/504/conn/quota-400 failover cleanly with cooldown; non-quota 400/403 do NOT failover."""
    now = [2000.0]
    p_secret = "pk-personal-secret-99999999"
    r_secret = "sk-rsi-secret-88888888"
    qcache = PhanthyQuotaCache(
        probe_fn=lambda: {"total_remaining_credits": 25000, "total_credits": 35000},
        ttl_sec=60.0,
        clock=lambda: now[0],
    )

    def _p_handler(_ep, _doc, _n):
        if fail_kind == "conn":
            return ConnectionRefusedError("connection refused")
        return _StubResp(fail_status, [fail_body], headers={"content-type": "application/json"})

    p_tx = _ScriptedTx("http://127.0.0.1:8789", p_secret, _p_handler)
    r_tx = _ScriptedTx(
        "http://172.28.4.3:4000",
        r_secret,
        lambda _ep, doc, n: _StubResp(200, [_responses_sse("gpt-6.2-sol", f"rsi_{n}")]),
    )
    dir_sub = _FakeSubTx()
    budget = _make_budget(tmp_path, f"fo-{fail_kind}-{fail_status}-{expect_failover}")
    audit = tmp_path / "audit.jsonl"
    cost_p = tmp_path / "COST_SUMMARY.json"
    state_p = tmp_path / "route-state.json"

    with TemporaryDirectory(prefix="g2-385-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock, None, audit,
            budget=budget,
            subscription=dir_sub,
            endpoint="/v1/responses",
            retries=0,
            cost_summary_path=cost_p,
            route_state_path=state_p,
            quota_cache=qcache,
            model_gateways={
                "gpt-6.2-sol": ModelGatewayRoute(
                    pricing=_pricing("gpt-6.2-sol", inp="2.5", out="15.0"),
                    account=budget.subagent_account,
                    endpoint="/v1/responses",
                    role="subagent",
                    route_mode=ROUTE_MODE_PERSONAL_THEN_RSI,
                    personal_reserve_credits=8000,
                    quota_cache=qcache,
                    pool_legs=(
                        PoolLeg(POOL_PERSONAL, p_tx, upstream_model="gpt-6.2-sol", pricing=_pricing("gpt-6.2-sol")),
                        PoolLeg(POOL_RSI_API, r_tx, upstream_model="phanrouter-PR-O-6.2-sol", pricing=_pricing("phanrouter-PR-O-6.2-sol", inp="2.5", out="15.0", accepted=("gpt-6.2-sol", "phanrouter-PR-O-6.2-sol"))),
                    ),
                )
            },
        )
        with serve(relay):
            st, _, body = _post(sock, "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "hello"})

    if expect_failover:
        assert st == 200
        assert b"rsi_1" in body
        assert r_tx.calls[0][1]["model"] == "phanrouter-PR-O-6.2-sol"
        in_cd, _, rem = qcache.cooldown_status()
        assert in_cd is True and rem >= expect_cooldown_min - 1.0
        rows = [json.loads(ln) for ln in audit.read_text().splitlines()]
        assert rows[0]["upstream_pool"] == POOL_RSI_API
        assert rows[0]["pool_fallback_used"] is True
        pi_rec = relay_row_to_pi_record("run-fo", rows[0])
        assert pi_rec["message"]["provider"] == "phanrouter"
        # Check persisted stats & 0600 perms & zero secret leaks
        assert (state_p.stat().st_mode & 0o777) == 0o600
        for p in (audit, cost_p, state_p):
            txt = p.read_text()
            assert p_secret not in txt and r_secret not in txt
    else:
        assert st != 200
        assert len(r_tx.calls) == 0
        in_cd, _, _ = qcache.cooldown_status()
        assert in_cd is False


def test_post_output_mid_stream_never_replays_to_fallback(tmp_path):
    """Once first SSE bytes are emitted to the client (wire_bytes>0), mid-stream disconnect MUST NOT replay to Pool B."""
    qcache = PhanthyQuotaCache(probe_fn=lambda: {"total_remaining_credits": 25000, "total_credits": 35000})

    def _drop_mid():
        raise ConnectionResetError("mid-stream reset")

    chunks = [
        b'data: {"type":"response.created","response":{"id":"resp_mid","model":"gpt-6.2-sol","status":"in_progress"}}\n\n',
        b'data: {"type":"response.output_text.delta","delta":"partial"}\n\n',
    ]
    p_tx = _ScriptedTx("http://127.0.0.1:8789", "pk-1", lambda _ep, _d, _n: _StubResp(200, chunks, on_mid_read=_drop_mid))
    r_tx = _ScriptedTx("http://172.28.4.3:4000", "sk-2", lambda _ep, _d, _n: _StubResp(200, [_responses_sse("gpt-6.2-sol", "never")]))
    budget = _make_budget(tmp_path, "midstream")
    with TemporaryDirectory(prefix="g2-mid-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock, None, tmp_path / "audit.jsonl",
            budget=budget,
            subscription=_FakeSubTx(),
            endpoint="/v1/responses",
            retries=0,
            quota_cache=qcache,
            model_gateways={
                "gpt-6.2-sol": ModelGatewayRoute(
                    pricing=_pricing("gpt-6.2-sol"),
                    account=budget.subagent_account,
                    endpoint="/v1/responses",
                    role="subagent",
                    route_mode=ROUTE_MODE_PERSONAL_THEN_RSI,
                    quota_cache=qcache,
                    pool_legs=(
                        PoolLeg(POOL_PERSONAL, p_tx, upstream_model="gpt-6.2-sol", pricing=_pricing("gpt-6.2-sol")),
                        PoolLeg(POOL_RSI_API, r_tx, upstream_model="phanrouter-PR-O-6.2-sol", pricing=_pricing("phanrouter-PR-O-6.2-sol")),
                    ),
                )
            },
        )
        with serve(relay):
            _post(sock, "/v1/responses", {"model": "gpt-6.2-sol", "stream": True, "input": "hi"})
    assert len(p_tx.calls) == 1
    assert len(r_tx.calls) == 0, "Post-output failure must NEVER replay onto fallback pool"


def test_subagent_personal_then_subscription_shared_singleton_and_encrypted_content_strip(tmp_path):
    """Subagent shares Director's Subscription singleton, strips foreign reasoning.encrypted_content on pool switch, and isolates subagent 429."""
    now = [5000.0]
    credits = [20000]
    qcache = PhanthyQuotaCache(
        probe_fn=lambda: {"total_remaining_credits": credits[0], "total_credits": 35000},
        ttl_sec=60.0,
        clock=lambda: now[0],
    )
    shared_sub = _FakeSubTx()
    p_tx = _ScriptedTx("http://127.0.0.1:8789", "pk-local", lambda _ep, doc, n: _StubResp(200, [_responses_sse(doc["model"], f"p_{n}")]))
    budget = _make_budget(tmp_path, "sub-pool", sub_model="gpt-6.2-sol")
    audit = tmp_path / "audit.jsonl"
    cost_p = tmp_path / "COST_SUMMARY.json"
    state_p = tmp_path / "route-state.json"

    with TemporaryDirectory(prefix="g2-subpool-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock, None, audit,
            budget=budget,
            subscription=shared_sub,
            endpoint="/v1/responses",
            retries=0,
            cost_summary_path=cost_p,
            route_state_path=state_p,
            quota_cache=qcache,
            model_gateways={
                "gpt-6.2-sol": ModelGatewayRoute(
                    pricing=_pricing("gpt-6.2-sol"),
                    account=budget.subagent_account,
                    endpoint="/v1/responses",
                    role="subagent",
                    route_mode=ROUTE_MODE_PERSONAL_THEN_SUBSCRIPTION,
                    personal_reserve_credits=8000,
                    quota_cache=qcache,
                    pool_legs=(
                        PoolLeg(POOL_PERSONAL, p_tx, upstream_model="gpt-6.2-sol", pricing=_pricing("gpt-6.2-sol")),
                        PoolLeg(POOL_SUBSCRIPTION, shared_sub, upstream_model="gpt-6.2-sol", pricing=_pricing("gpt-6.2-sol"), is_subscription=True),
                    ),
                )
            },
        )
        with serve(relay):
            # Turn 1: credits 20000 > 8000 -> Pool A (personal)
            s1, _, b1 = _post(
                sock, "/v1/responses",
                {"model": "gpt-6.2-sol", "stream": True, "input": [{"role": "user", "content": "turn 1"}]},
                {"X-RSI-Caller-Role": "subagent", "X-RSI-Subagent-Job-Id": "job-42"},
            )
            assert s1 == 200 and b"p_1" in b1

            # Turn 2: credits drop to 7000 -> switches to Pool C (shared Subscription), must strip foreign encrypted_content!
            now[0] += 65.0
            credits[0] = 7000
            s2, _, b2 = _post(
                sock, "/v1/responses",
                {
                    "model": "gpt-6.2-sol",
                    "stream": True,
                    "input": [
                        {"type": "reasoning", "id": "rs_1", "encrypted_content": "gAAAAA_foreign_org_blob"},
                        {"role": "user", "content": "turn 2"},
                    ],
                },
                {"X-RSI-Caller-Role": "subagent", "X-RSI-Subagent-Job-Id": "job-42"},
            )
            assert s2 == 200 and b"sub_1" in b2
            # Verify encrypted_content was stripped and uncapped_provider prepared store=False
            sub_req_body = shared_sub.calls[0][1]
            assert sub_req_body["store"] is False
            assert "max_output_tokens" not in sub_req_body
            assert all(not (isinstance(x, dict) and x.get("type") == "reasoning") for x in sub_req_body["input"])

            # Turn 3: Subscription hits low/429 on subagent -> returns 429 non-terminal; Director budget NOT terminal
            shared_sub._low = True
            s3, _, _ = _post(
                sock, "/v1/responses",
                {"model": "gpt-6.2-sol", "stream": True, "input": "turn 3"},
                {"X-RSI-Caller-Role": "subagent", "X-RSI-Subagent-Job-Id": "job-42"},
            )
            assert s3 == 429
            assert budget.status()["terminal"] is None

            # Director resumes cleanly when subscription recovers
            shared_sub._low = False
            sd, _, bd = _post(sock, "/v1/responses", {"model": "gpt-6.3-astra", "stream": True, "input": "dir turn"})
            assert sd == 200 and b"sub_2" in bd

    rows = [json.loads(ln) for ln in audit.read_text().splitlines()]
    assert relay_row_to_pi_record("run-sub", rows[0])["message"]["provider"] == "phanthy_local_api"
    assert relay_row_to_pi_record("run-sub", rows[1])["message"]["provider"] == "openai-codex"
    cost_doc = json.loads(cost_p.read_text())
    stats = cost_doc["pool_routing_stats"]
    assert stats["by_role"]["subagent"]["calls_by_pool"]["personal"] == 1
    assert stats["by_role"]["subagent"]["calls_by_pool"]["subscription"] == 1
    assert stats["by_role"]["subagent"]["fallbacks"] >= 1

    # Restart / resume persistence check: reload ModelRelay with same route_state_path
    with TemporaryDirectory(prefix="g2-resume-", dir="/tmp") as sdir2:
        relay2 = ModelRelay(
            Path(sdir2) / "model.sock", None, tmp_path / "audit2.jsonl",
            budget=budget,
            subscription=shared_sub,
            endpoint="/v1/responses",
            retries=0,
            cost_summary_path=tmp_path / "COST2.json",
            route_state_path=state_p,
            quota_cache=qcache,
            pool_routing_meta={"personal_reserve_credits": 8000},
        )
        reloaded = relay2.cost_summary()["pool_routing_stats"]
        assert reloaded["by_role"]["subagent"]["calls_by_pool"]["personal"] == 1
        assert reloaded["by_role"]["subagent"]["calls_by_pool"]["subscription"] == 1


@pytest.mark.parametrize(
    "endpoint,sse_fn",
    [
        ("/v1/responses", _responses_sse),
        ("/v1/chat/completions", _chat_sse),
        ("/v1/messages", _anthropic_sse),
    ],
)
def test_deepseek_failover_across_all_wire_protocols(tmp_path, endpoint, sse_fn):
    """DeepSeek Pool A (8789) -> Pool B (GPU03 4000 phanrouter-deepseek-v4.1-flash-1017) works on Responses, Chat, and Messages."""
    qcache = PhanthyQuotaCache(probe_fn=lambda: {"total_remaining_credits": 5000, "total_credits": 35000})
    p_tx = _ScriptedTx("http://127.0.0.1:8789", "pk-ds", lambda _ep, _d, _n: _StubResp(200, [sse_fn("deepseek-v4.1-flash-1017", "p_never")]))
    r_tx = _ScriptedTx("http://172.28.4.3:4000", "sk-ds", lambda _ep, doc, n: _StubResp(200, [sse_fn(doc["model"], f"ds_rsi_{n}")]))
    budget = _make_budget(tmp_path, f"ds-{endpoint.strip('/').replace('/', '_')}", sub_model="deepseek-v4.1-flash-1017")
    payload = (
        {"model": "deepseek-v4.1-flash-1017", "stream": True, "input": "hi"}
        if endpoint == "/v1/responses"
        else {"model": "deepseek-v4.1-flash-1017", "stream": True, "max_tokens": 256, "messages": [{"role": "user", "content": "hi"}]}
    )
    with TemporaryDirectory(prefix="g2-ds-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock, None, tmp_path / "audit.jsonl",
            budget=budget,
            subscription=_FakeSubTx(),
            endpoint="/v1/responses",
            retries=0,
            quota_cache=qcache,
            model_gateways={
                "deepseek-v4.1-flash-1017": ModelGatewayRoute(
                    pricing=_pricing("deepseek-v4.1-flash-1017", inp="0.3", out="1.2"),
                    account=budget.subagent_account,
                    endpoint=endpoint,
                    role="subagent",
                    route_mode=ROUTE_MODE_PERSONAL_THEN_RSI,
                    personal_reserve_credits=8000,
                    quota_cache=qcache,
                    pool_legs=(
                        PoolLeg(POOL_PERSONAL, p_tx, upstream_model="deepseek-v4.1-flash-1017", pricing=_pricing("deepseek-v4.1-flash-1017"), endpoint=endpoint),
                        PoolLeg(POOL_RSI_API, r_tx, upstream_model="phanrouter-deepseek-v4.1-flash-1017", pricing=_pricing("phanrouter-deepseek-v4.1-flash-1017", inp="0.3", out="1.2", accepted=("deepseek-v4.1-flash-1017", "phanrouter-deepseek-v4.1-flash-1017")), endpoint=endpoint),
                    ),
                )
            },
        )
        with serve(relay):
            st, _, body = _post(sock, endpoint, payload)
    assert st == 200
    assert len(p_tx.calls) == 0
    assert len(r_tx.calls) == 1
    assert r_tx.calls[0][0] == endpoint
    assert r_tx.calls[0][1]["model"] == "phanrouter-deepseek-v4.1-flash-1017"
    assert b"ds_rsi_1" in body


def test_profile_pool_routing_and_legacy_resume_compat(tmp_path):
    """Profile validates pool_routing, propagates 8000 reserve to alt_worker, rejects AGY, and keeps old LAUNCH_POLICY resume compatible."""
    contract = tmp_path / "contract.json"
    contract.write_text("{}", encoding="utf-8")
    platform_cfg = tmp_path / "platform.json"
    platform_cfg.write_text("{}", encoding="utf-8")
    rules_file = tmp_path / "rules.md"
    rules_file.write_text("# rules\n", encoding="utf-8")
    prof = {
        "schema_version": "gen2-profile/v1",
        "line": "kaggle-live",
        "target": {
            "competition_or_board": "enveda",
            "mode": "live",
            "contract_path": str(contract),
            "platform_config_path": str(platform_cfg),
            "rules_path": str(rules_file),
        },
        "startpoint": {"mode": "warm", "startpoint_id": "sp1", "startpoint_kind": "history_carryover", "tree_enabled": False},
        "resources": {"worker": "gpu16", "gpu_enabled": False, "gpus": 1, "cpus": 4, "memory_gib": 16, "shm_gib": 4, "pids": 256},
        "timing_budget": {"seconds": 3600, "seal_buffer": 300, "score_timeout": 120, "delivery_timeout": 120, "early_finish": "deny"},
        "model_routing": {
            "auth_mode": "subscription",
            "model": "gpt-6.3-astra",
            "pi_api": "openai-responses",
            "thinking": "high",
            "subagent_enabled": True,
            "subagent_model": "gpt-6.2-sol",
            "subagent_upstream": "pool_routing",
        },
        "pool_routing": {
            "personal_reserve_credits": 8000,
            "quota_cache_ttl_sec": 60,
            "roles": {
                "director": {"model": "gpt-6.3-astra", "route_mode": "subscription_only"},
                "subagent": {"model": "gpt-6.2-sol", "route_mode": "personal_then_subscription"},
                "alt_worker": {"model": "claude-opus-5-5", "route_mode": "personal_only"},
            },
        },
        "network_research": {
            "l1_search": {"enabled": False},
            "l2_egress": {"enabled": False},
            "l3_dr": {"enabled": False},
            "fetch": {"enabled": False},
            "paper": {"enabled": False},
        },
        "alt_worker": {"enabled": True, "model": "claude-opus-5-5", "max_calls_per_run": 5},
        "submission": {"enabled": False, "accounts": []},
        "post_run": {"auto_u_local": False, "update_tree_if_uncontested": False, "notify_on_complete": False},
    }
    pfile = tmp_path / "profile.json"
    pfile.write_text(json.dumps(prof), encoding="utf-8")
    parsed = load_profile(pfile)
    assert parsed["pool_routing"]["personal_reserve_credits"] == 8000
    assert parsed["alt_worker"]["min_remaining_total_credits"] == 8000
    assert parsed["pool_routing"]["roles"]["subagent"]["route_mode"] == "personal_then_subscription"

    # Legacy frozen LAUNCH_POLICY without pool_routing must NOT drift on resume
    frozen_lp = {"mode": "live", "subagent_model": "gpt-6.2-sol", "subagent_upstream": "gateway"}
    cand_lp = {**frozen_lp, "pool_routing": parsed["pool_routing"]}
    gen2_run._compare_resume_launch_policy(frozen_lp, cand_lp)

    # AGY model in pool_routing is rejected fail-closed
    bad_prof = json.loads(json.dumps(prof))
    bad_prof["pool_routing"]["roles"]["subagent"] = {"model": "agy-pro", "route_mode": "personal_only"}
    bad_file = tmp_path / "bad.json"
    bad_file.write_text(json.dumps(bad_prof), encoding="utf-8")
    with pytest.raises(ValueError, match="agy_forbidden_in_gen2"):
        load_profile(bad_file)


def test_sanitize_cross_pool_responses_body_preserves_normal_items():
    raw = json.dumps({
        "model": "gpt-6.2-sol",
        "input": [
            {"type": "reasoning", "id": "r1", "encrypted_content": "secret_blob"},
            {"type": "message", "role": "user", "content": "hello"},
        ],
    }).encode()
    cleaned = json.loads(sanitize_cross_pool_responses_body(raw, target_model="phanrouter-PR-O-6.2-sol", strip_encrypted_reasoning=True))
    assert cleaned["model"] == "phanrouter-PR-O-6.2-sol"
    assert len(cleaned["input"]) == 1 and cleaned["input"][0]["role"] == "user"


def test_p1_5_alt_worker_legacy_no_legs_enforces_exact_reserve_and_hysteresis(tmp_path):
    """P1-5: Alt-worker without pool_legs blocks at <=8000, holds hysteresis at 8200, recovers at 8501."""
    rem_box = [8000]
    alt_tx = _ScriptedTx("http://127.0.0.1:8789", "k-alt", lambda ep, b, n: _StubResp(200, [_anthropic_sse("claude-opus-5-5", "msg_alt")]))
    budget = _make_budget(tmp_path, "p1_5_alt", primary_model="gpt-6.3-astra", alt_model="claude-opus-5-5")
    sock = tmp_path / "alt_hyst.sock"
    relay = ModelRelay(
        sock,
        _ScriptedTx("http://172.28.4.3:4000", "k-dir", lambda ep, b, n: _StubResp(200, [_responses_sse("gpt-6.3-astra")])),
        tmp_path / "audit.jsonl",
        budget=budget,
        endpoint="/v1/responses",
        cost_summary_path=tmp_path / "COST_SUMMARY.json",
        model_gateways={
            "claude-opus-5-5": ModelGatewayRoute(
                transport=alt_tx,
                pricing=_pricing("claude-opus-5-5", inp="0", out="0"),
                account="alt:p1_5_alt",
                endpoint="/v1/messages",
                caller_scope="director_only",
                max_calls_per_run=5,
                max_concurrent_calls=1,
                min_remaining_total_credits=8000,
                quota_probe_fn=lambda: {"total_remaining_credits": rem_box[0]},
                non_terminal_on_failure=True,
                is_alt_worker=True,
            )
        },
    )
    payload = {"model": "claude-opus-5-5", "max_tokens": 64, "stream": True, "messages": [{"role": "user", "content": "hi"}]}
    hdrs = {"X-RSI-Caller-Role": "director"}
    with serve(relay):
        # Exactly 8000 -> blocked (<= reserve)
        st1, _, _ = _post(sock, "/v1/messages", payload, hdrs)
        assert st1 == 402
        assert len(alt_tx.calls) == 0
        # 8200 -> still blocked by +500 hysteresis
        rem_box[0] = 8200
        st2, _, _ = _post(sock, "/v1/messages", payload, hdrs)
        assert st2 == 402
        assert len(alt_tx.calls) == 0
        # 8501 -> recovered!
        rem_box[0] = 8501
        st3, _, _ = _post(sock, "/v1/messages", payload, hdrs)
        assert st3 == 200
        assert len(alt_tx.calls) == 1


def test_p1_7_legacy_535e618d_sol_resume_zero_drift_and_restores_fallback(tmp_path):
    """P1-7: Resuming an old 535e618d frozen LAUNCH_POLICY with subagent_auth_fallback has 0 drift and restores GatewayAuthFallback."""
    private = tmp_path / "private"
    private.mkdir()
    gw_env = tmp_path / "kaggle-gw.env"
    gw_env.write_text("RSI_MODEL_BASE_URL=http://172.28.4.3:4000/v1\nKAGGLE_PHANROUTER_API_KEY=sk-test-dummy-1\n", encoding="utf-8")
    gw_env.chmod(0o600)
    p_key = tmp_path / "phanthy-key"
    p_key.write_text("phanthy-dummy-key-1\n", encoding="utf-8")
    p_key.chmod(0o600)

    frozen_lp = {
        "mode": "live",
        "subagent_model": "phanrouter-PR-O-6.2-sol",
        "subagent_upstream": "gateway",
        "subagent_gateway_env": str(gw_env.resolve()),
        "subagent_auth_header": "bearer",
        "subagent_api_style": "responses",
        "subagent_max_cost_usd": "10.0",
        "subagent_auth_fallback": {
            "enabled": True,
            "origin": "http://127.0.0.1:8789",
            "upstream_model": "gpt-6.2-sol",
            "endpoint": "/v1/responses",
            "min_remaining_total_credits": 3000,
            "key_file": str(p_key),
            "quota_probe_url": "http://127.0.0.1:8789/v1/quota",
        },
    }
    cand_lp = {k: v for k, v in frozen_lp.items() if k != "subagent_auth_fallback"}
    # Zero drift on identical legacy resume (no pool_routing)
    gen2_run._compare_resume_launch_policy(frozen_lp, cand_lp)

    # budget_route restores GatewayAuthFallback when legacy_auth_fallback is present
    sub_route = {
        "model": "phanrouter-PR-O-6.2-sol",
        "upstream": "gateway",
        "gateway_env": gw_env,
        "auth_header": "bearer",
        "api_style": "responses",
        "endpoint": "/v1/responses",
        "account": "subagent-sol",
        "max_cost_usd": "10.0",
        "pricing": _pricing("phanrouter-PR-O-6.2-sol"),
        "legacy_auth_fallback": frozen_lp["subagent_auth_fallback"],
    }
    args = type("A", (), {
        "state_root": tmp_path / "state",
        "auth_mode": "gateway",
        "gateway_env_file": gw_env,
        "auth_header": "bearer",
        "quota_policy": "pause",
        "pi_api": "openai-responses",
        "_profile": None,
        "_pool_routing": None,
        "subagent_route_mode": None,
        "personal_reserve_credits": None,
    })()
    cfg = {
        "max_requests": 20,
        "max_cost_usd": "20",
        "account": "primary",
        "account_max_cost_usd": "20",
        "account_max_in_flight": 4,
        "max_in_flight": 4,
        "pricing": {
            "model": "gpt-6.2-sol",
            "context_window": 200000,
            "max_output_tokens": 16384,
            "input_per_million": "1.25",
            "output_per_million": "10.0",
        },
        "subagent_model": "phanrouter-PR-O-6.2-sol",
        "subagent_account": "subagent-sol",
        "subagent_account_max_cost_usd": "10.0",
    }
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(run_routing, "validate_alt_worker_key_file_path", lambda p: Path(p))
        _b, _tx, _sub, _fb, mgs = gen2_run.budget_route(
            args, "legacy-resume-01", time.time() + 3600, cfg, subagent_route=sub_route,
        )
    gw_r = mgs["phanrouter-PR-O-6.2-sol"]
    assert gw_r.auth_fallback is not None
    assert gw_r.auth_fallback.upstream_model == "gpt-6.2-sol"
    assert gw_r.auth_fallback.min_remaining_total_credits == 3000


def test_p1_8_director_subscription_fallback_gateway_not_shadowed_by_subscription_only(tmp_path):
    """P1-8: Director subscription + quota_policy=fallback_gateway still reaches fallback_gateway & fallback_account on quota low/429."""
    sub_tx = _FakeSubTx(handler=lambda ep, b, n: _StubResp(429, [b'{"error":"rate_limit"}']))
    sub_tx.policy = "fallback_gateway"
    sub_tx._low = True
    fb_tx = _ScriptedTx("http://172.28.4.3:4000", "k-fb", lambda ep, b, n: _StubResp(200, [_responses_sse("gpt-6.2-astra", "resp_fb_1")]))
    budget = RequestBudget(
        tmp_path / "budget-p1_8.sqlite",
        "p1_8",
        time.time() + 180,
        max_requests=50,
        max_cost_usd="50.0",
        account="primary",
        account_max_cost_usd="50.0",
        fallback_account="fallback-gateway",
        fallback_account_max_cost_usd="10.0",
        max_in_flight=4,
        account_max_in_flight=4,
        pricing={"model": "gpt-6.2-astra", "context_window": 272000, "max_output_tokens": 32768, "input_per_million": "1.0", "output_per_million": "2.0"},
    )
    sock = tmp_path / "p1_8_fb.sock"
    relay = ModelRelay(
        sock,
        None,
        tmp_path / "audit.jsonl",
        budget=budget,
        subscription=sub_tx,
        fallback=fb_tx,
        endpoint="/v1/responses",
        cost_summary_path=tmp_path / "COST_SUMMARY.json",
        director_pool_legs=(
            PoolLeg(
                POOL_SUBSCRIPTION,
                sub_tx,
                upstream_model="gpt-6.2-astra",
                pricing=_pricing("gpt-6.2-astra", inp="0", out="0"),
                account="primary",
                endpoint="/v1/responses",
                is_subscription=True,
            ),
        ),
        director_route_mode="subscription_only",
    )
    with serve(relay):
        st, _, body = _post(sock, "/v1/responses", {"model": "gpt-6.2-astra", "input": "hello", "stream": True})
    assert st == 200
    assert b"resp_fb_1" in body
    assert len(fb_tx.calls) == 1
    assert len(sub_tx.calls) == 0  # quota low jumped straight to fallback_gateway


def test_p1_9_and_p1_10_legacy_pool_stats_and_local_reserve_rejection_not_counted(tmp_path):
    """P1-9 & P1-10: Director/gateway subagent/alt without pool_legs record pool stats; local reserve() rejection is NOT counted as pool request."""
    dir_tx = _ScriptedTx("http://172.28.4.3:4000", "k-dir", lambda ep, b, n: _StubResp(200, [_responses_sse("gpt-6.2-sol", "resp_dir")]))
    sub_tx = _ScriptedTx("http://172.28.4.3:4000", "k-sub", lambda ep, b, n: _StubResp(200, [_responses_sse("phanrouter-deepseek-v4.1-flash-1017", "resp_sub")]))
    alt_tx = _ScriptedTx("http://127.0.0.1:8789", "k-alt", lambda ep, b, n: _StubResp(200, [_anthropic_sse("claude-opus-5-5", "msg_alt")]))

    # Subagent account has tiny budget so subagent reserve() rejects locally before upstream dispatch!
    budget = RequestBudget(
        tmp_path / "budget-p1_9_10.sqlite",
        "p1_9_10",
        time.time() + 180,
        max_requests=50,
        max_cost_usd="50.0",
        account="primary",
        account_max_cost_usd="50.0",
        subagent_model="phanrouter-deepseek-v4.1-flash-1017",
        subagent_account="sub-gw",
        subagent_account_max_cost_usd="0.0001",
        alt_worker_account="alt-gw",
        alt_worker_account_max_cost_usd="0",
        alt_worker_model="claude-opus-5-5",
        max_in_flight=4,
        account_max_in_flight=4,
        pricing={"model": "gpt-6.2-sol", "context_window": 272000, "max_output_tokens": 32768, "input_per_million": "1.25", "output_per_million": "10.0"},
    )
    sock = tmp_path / "p1_9_10.sock"
    cost_path = tmp_path / "COST_SUMMARY.json"
    state_path = tmp_path / "route-state.json"
    relay = ModelRelay(
        sock,
        dir_tx,
        tmp_path / "audit.jsonl",
        budget=budget,
        endpoint="/v1/responses",
        cost_summary_path=cost_path,
        route_state_path=state_path,
        model_gateways={
            "phanrouter-deepseek-v4.1-flash-1017": ModelGatewayRoute(
                transport=sub_tx,
                pricing=_pricing("phanrouter-deepseek-v4.1-flash-1017", inp="0.3", out="1.2"),
                account="sub-gw",
                endpoint="/v1/responses",
                role="subagent",
                non_terminal_on_failure=True,
            ),
            "claude-opus-5-5": ModelGatewayRoute(
                transport=alt_tx,
                pricing=_pricing("claude-opus-5-5", inp="0", out="0"),
                account="alt-gw",
                endpoint="/v1/messages",
                caller_scope="director_only",
                max_calls_per_run=5,
                max_concurrent_calls=1,
                non_terminal_on_failure=True,
                is_alt_worker=True,
                role="alt_worker",
            ),
        },
    )
    with serve(relay):
        # 1) Director (no director_pool_legs) succeeds -> counted under rsi_api & role=director
        st_dir, _, _ = _post(sock, "/v1/responses", {"model": "gpt-6.2-sol", "input": "hello", "stream": True})
        assert st_dir == 200

        # 2) Alt-worker (no pool_legs) succeeds -> counted under personal & role=alt_worker
        st_alt, _, _ = _post(
            sock,
            "/v1/messages",
            {"model": "claude-opus-5-5", "max_tokens": 64, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            {"X-RSI-Caller-Role": "director"},
        )
        assert st_alt == 200

        # 3) Local reserve() rejects subagent call before upstream dispatch -> MUST NOT count as rsi_api pool call!
        st_rej, _, _ = _post(sock, "/v1/responses", {"model": "phanrouter-deepseek-v4.1-flash-1017", "input": "work", "stream": True})
        assert st_rej == 429
        assert len(sub_tx.calls) == 0

    cost_doc = json.loads(cost_path.read_text(encoding="utf-8"))
    prs = cost_doc["pool_routing_stats"]
    # Rejected subagent call MUST NOT inflate rsi_api requests (only 1 director call hit rsi_api!)
    assert prs["by_pool"]["rsi_api"]["requests"] == 1
    assert prs["by_pool"]["personal"]["requests"] == 1
    assert prs["by_role"]["director"]["calls_by_pool"] == {"rsi_api": 1}
    assert prs["by_role"]["alt_worker"]["calls_by_pool"] == {"personal": 1}
    assert prs["by_role"]["subagent"]["calls_by_pool"] == {}
    assert prs["by_role"]["subagent"]["local_rejected"] == 1


def test_monthly_pool_1050000_window_kind_reserve_150000_hysteresis_and_402_cooldown():
    from integrations.gen2_thin.quota_routing import (
        MAX_PERSONAL_RESERVE_CREDITS,
        PhanthyQuotaCache,
        parse_pool_routing_block,
    )

    assert MAX_PERSONAL_RESERVE_CREDITS == 1_050_000

    # 1) Monthly reserve threshold 150,000 accepted; > 1,050,000 rejected
    parsed = parse_pool_routing_block({
        "personal_reserve_credits": 150_000,
        "roles": {
            "subagent": {"model": "gpt-6.2-sol", "route_mode": "personal_then_rsi", "reserve_credits": 150_000},
        },
    })
    assert parsed["personal_reserve_credits"] == 150_000
    assert parsed["roles"]["subagent"]["reserve_credits"] == 150_000
    with pytest.raises(ValueError, match="1050000"):
        parse_pool_routing_block({"personal_reserve_credits": 1_050_001})

    # 2) Monthly 900k + 150k = 1,050,000 payload parsing + window_kind propagation + reserve=150,000 hysteresis
    now = [1797240000.0]  # 2026-12-14
    state = {"cd_rem": 661_079, "nc_rem": 142_576}

    def monthly_probe():
        return {
            "environment_quotas": {
                "cloud_desktop": {
                    "window_kind": "monthly",
                    "used_credits": 900_000 - state["cd_rem"],
                    "remaining_credits": state["cd_rem"],
                    "total_credits": 900_000,
                    "resets_at": "2026-12-31T16:00:00.000Z",
                },
                "non_cloud": {
                    "window_kind": "monthly",
                    "used_credits": 150_000 - state["nc_rem"],
                    "remaining_credits": state["nc_rem"],
                    "total_credits": 150_000,
                    "resets_at": "2026-12-31T16:00:00.000Z",
                },
            }
        }

    qcache = PhanthyQuotaCache(ttl_sec=60.0, probe_fn=monthly_probe, clock=lambda: now[0])
    ok, reason, snap = qcache.should_use_personal(reserve_credits=150_000, hysteresis_credits=500, route_key="sub")
    assert ok is True and reason is None
    assert snap["window_kind"] == "monthly"
    assert snap["total_credits"] == 1_050_000
    assert snap["total_remaining_credits"] == 803_655
    assert snap["buckets"]["cloud_desktop"]["window_kind"] == "monthly"
    assert snap["buckets"]["non_cloud"]["window_kind"] == "monthly"

    # Drop to exact boundary 150,000 -> blocked
    now[0] += 65.0
    state["cd_rem"], state["nc_rem"] = 100_000, 50_000
    ok2, reason2, _ = qcache.should_use_personal(reserve_credits=150_000, hysteresis_credits=500, route_key="sub")
    assert ok2 is False and reason2 == "quota_below_reserve"

    # Rise to 150,400 (within +500 hysteresis) -> still held
    now[0] += 65.0
    state["cd_rem"], state["nc_rem"] = 100_400, 50_000
    ok3, reason3, _ = qcache.should_use_personal(reserve_credits=150_000, hysteresis_credits=500, route_key="sub")
    assert ok3 is False and reason3 == "quota_hysteresis_hold"

    # Rise to 150,501 (> reserve + 500) -> recovered automatically
    now[0] += 65.0
    state["cd_rem"], state["nc_rem"] = 100_501, 50_000
    ok4, reason4, _ = qcache.should_use_personal(reserve_credits=150_000, hysteresis_credits=500, route_key="sub")
    assert ok4 is True and reason4 is None

    # 3) 402 cooldown with 17-day monthly resets_at safely clamps to 300s (never 17 days!)
    cd_res = qcache.record_failure(status=402, summary="insufficient_quota")
    assert cd_res is not None
    cd_sec, cd_reason = cd_res
    assert cd_sec == pytest.approx(300.0)
    assert "402" in cd_reason

    # 4) Offline snapshot does NOT fabricate 35000
    def failing_probe():
        raise OSError("connection refused")

    offline_cache = PhanthyQuotaCache(ttl_sec=60.0, probe_fn=failing_probe, clock=lambda: now[0])
    off_snap = offline_cache.get_quota()
    assert off_snap["available"] is False
    assert off_snap["total_credits"] is None
    assert off_snap["window_kind"] is None


def test_monthly_default_reserve_150k_daily_8k_explicit_override_and_daily_pacing(tmp_path):
    from datetime import datetime, timedelta, timezone
    import os
    from integrations.gen2_thin.quota_routing import (
        DEFAULT_PERSONAL_MONTHLY_RESERVE_CREDITS,
        DEFAULT_PERSONAL_RESERVE_CREDITS,
        PhanthyQuotaCache,
        parse_pool_routing_block,
    )

    cst = timezone(timedelta(hours=8))
    assert DEFAULT_PERSONAL_MONTHLY_RESERVE_CREDITS == 150_000
    assert DEFAULT_PERSONAL_RESERVE_CREDITS == 8_000

    # 1) parse_pool_routing_block tracks explicit vs default & monthly pacing defaults
    pr_auto = parse_pool_routing_block({"roles": {"subagent": {"model": "gpt-6.2-sol", "route_mode": "personal_then_rsi"}}})
    assert pr_auto["personal_reserve_credits_explicit"] is False
    assert pr_auto["roles"]["subagent"]["reserve_credits_explicit"] is False
    assert pr_auto["monthly_daily_pacing_enabled"] is True
    assert pr_auto["monthly_daily_pacing_multiplier"] == pytest.approx(1.5)
    assert pr_auto["monthly_sprint_days"] == 5

    pr_exp = parse_pool_routing_block({
        "personal_reserve_credits": 25_000,
        "monthly_daily_pacing_enabled": False,
        "monthly_daily_pacing_multiplier": 2.0,
        "monthly_sprint_days": 3,
    })
    assert pr_exp["personal_reserve_credits"] == 25_000
    assert pr_exp["personal_reserve_credits_explicit"] is True
    assert pr_exp["monthly_daily_pacing_enabled"] is False
    assert pr_exp["monthly_daily_pacing_multiplier"] == pytest.approx(2.0)
    assert pr_exp["monthly_sprint_days"] == 3

    # 2) Monthly default 150k vs daily default 8k vs explicit override NOT overwritten
    t_day1 = datetime(2026, 12, 14, 18, 0, 0, tzinfo=cst).timestamp()
    clock = [t_day1]
    quota_state = {
        "window_kind": "monthly",
        "cd_rem": 100_000,
        "cd_tot": 900_000,
        "nc_rem": 40_000,
        "nc_tot": 150_000,
        "resets_at": "2026-12-31T16:00:00.000Z",
    }

    def probe():
        return {
            "environment_quotas": {
                "cloud_desktop": {
                    "window_kind": quota_state["window_kind"],
                    "used_credits": quota_state["cd_tot"] - quota_state["cd_rem"],
                    "remaining_credits": quota_state["cd_rem"],
                    "total_credits": quota_state["cd_tot"],
                    "resets_at": quota_state["resets_at"],
                },
                "non_cloud": {
                    "window_kind": quota_state["window_kind"],
                    "used_credits": quota_state["nc_tot"] - quota_state["nc_rem"],
                    "remaining_credits": quota_state["nc_rem"],
                    "total_credits": quota_state["nc_tot"],
                    "resets_at": quota_state["resets_at"],
                },
            }
        }

    pacing_file = tmp_path / "rsi-phanthy-pacing.json"
    qcache = PhanthyQuotaCache(
        ttl_sec=60.0,
        probe_fn=probe,
        clock=lambda: clock[0],
        pacing_state_path=pacing_file,
    )
    # Monthly total_rem = 140,000 <= 150,000 -> auto blocked, explicit 8,000 allowed!
    ok_auto, reason_auto, _ = qcache.should_use_personal(reserve_credits=None, reserve_explicit=False, route_key="r_auto")
    assert ok_auto is False and reason_auto == "quota_below_reserve"
    ok_exp, reason_exp, _ = qcache.should_use_personal(reserve_credits=8_000, reserve_explicit=True, route_key="r_exp")
    assert ok_exp is True and reason_exp is None

    # Switch to daily pool (total_rem = 12,000 > 8,000) -> auto uses 8,000 and allows!
    clock[0] += 65.0
    quota_state.update({"window_kind": "daily", "cd_rem": 9_000, "cd_tot": 30_000, "nc_rem": 3_000, "nc_tot": 5_000})
    ok_daily, reason_daily, _ = qcache.should_use_personal(reserve_credits=None, reserve_explicit=False, route_key="r_daily")
    assert ok_daily is True and reason_daily is None

    # 3) Non-sprint monthly 1.5x daily pacing soft cap + personal_only immune + CST 00:00 reset + <=5d sprint
    # Start on 2026-12-14 18:00 CST (~17.25 days before 2026-12-31T16:00Z = 2027-01-01 00:00 CST -> days_left = 18)
    clock[0] = datetime(2026, 12, 14, 18, 0, 0, tzinfo=cst).timestamp()
    quota_state.update({
        "window_kind": "monthly",
        "cd_rem": 660_000,
        "cd_tot": 900_000,
        "nc_rem": 150_000,
        "nc_tot": 150_000,
        "resets_at": "2026-12-31T16:00:00.000Z",
    })
    qcache2 = PhanthyQuotaCache(
        ttl_sec=60.0,
        probe_fn=probe,
        clock=lambda: clock[0],
        pacing_state_path=tmp_path / "pacing2.json",
    )
    # Initial anchor locked: day_start_remaining = 810,000, days_left = 18 -> daily_soft_cap = int(810000/18 * 1.5) = 67,500
    ok_s1, reason_s1, snap_s1 = qcache2.should_use_personal(reserve_credits=None, reserve_explicit=False, route_key="sub", has_backup=True)
    assert ok_s1 is True and reason_s1 is None
    assert snap_s1["daily_pacing"]["days_left"] == 18
    assert snap_s1["daily_pacing"]["daily_soft_cap"] == 67_500
    assert snap_s1["daily_pacing"]["today_spent"] == 0
    assert (os.stat(tmp_path / "pacing2.json").st_mode & 0o777) == 0o600

    # Spend 70,000 today (>= 67,500 soft cap, remaining 740,000 >> 150,000 hard floor):
    # - dual-pool (has_backup=True) MUST overflow with monthly_daily_pacing_cap
    # - personal_only (has_backup=False) MUST STILL BE ALLOWED!
    clock[0] += 65.0
    quota_state["cd_rem"] = 590_000  # spent 70,000 today
    ok_dual, reason_dual, snap_dual = qcache2.should_use_personal(reserve_credits=None, reserve_explicit=False, route_key="sub", has_backup=True)
    assert ok_dual is False and reason_dual == "monthly_daily_pacing_cap"
    assert snap_dual["daily_pacing"]["today_spent"] == 70_000
    assert snap_dual["daily_pacing"]["soft_capped"] is True

    ok_only, reason_only, _ = qcache2.should_use_personal(reserve_credits=None, reserve_explicit=False, route_key="alt", has_backup=False)
    assert ok_only is True and reason_only is None

    # Cross 00:00 CST to 2026-12-15 00:05 CST -> anchor resets automatically, dual-pool recovers!
    clock[0] = datetime(2026, 12, 15, 0, 5, 0, tzinfo=cst).timestamp()
    ok_nextday, reason_nextday, snap_nextday = qcache2.should_use_personal(reserve_credits=None, reserve_explicit=False, route_key="sub", has_backup=True)
    assert ok_nextday is True and reason_nextday is None
    assert snap_nextday["daily_pacing"]["date_cst"] == "2026-12-15"
    assert snap_nextday["daily_pacing"]["today_spent"] == 0

    # Enter sprint window: 2026-12-27 12:00 CST (4.5 days left -> days_left = 5 <= 5) -> soft cap lifted even after 200k spent!
    clock[0] = datetime(2026, 12, 27, 12, 0, 0, tzinfo=cst).timestamp()
    qcache2.should_use_personal(reserve_credits=None, reserve_explicit=False, route_key="sub", has_backup=True)  # lock Dec 27 anchor
    clock[0] += 65.0
    quota_state["cd_rem"] = 390_000  # spent 200,000 in one sprint day (still 540k > 150k hard floor)
    ok_sprint, reason_sprint, snap_sprint = qcache2.should_use_personal(reserve_credits=None, reserve_explicit=False, route_key="sub", has_backup=True)
    assert ok_sprint is True and reason_sprint is None
    assert snap_sprint["daily_pacing"]["in_sprint"] is True
    assert snap_sprint["daily_pacing"]["soft_capped"] is False



