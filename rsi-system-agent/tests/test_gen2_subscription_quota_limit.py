"""Tests for subscription --quota-limit 0 / None (429-only mode) and default 95% brake."""

from __future__ import annotations

import base64
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from http import client
import json
from pathlib import Path
import tempfile
import time

import pytest

from integrations.gen2_ops.subscription_auth import (
    Subscription as OpsSubscription,
    TokenStore as OpsTokenStore,
)
from integrations.gen2_thin._subscription_auth import (
    Subscription as ThinSubscription,
    TokenStore as ThinTokenStore,
)
from integrations.gen2_thin.model_budget import RequestBudget
from integrations.gen2_thin.model_relay import (
    GatewayTransport,
    ModelRelay,
    UnixHTTPConnection,
    serve,
)
from scripts import gen2_outer_u, gen2_run


class _FakeClock:
    def __init__(self, start: float = 1_700_000_000.0):
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


class _FakeResponse:
    def __init__(self, status: int = 200, headers: dict[str, str] | None = None):
        self.status = status
        self._headers = {k.lower(): str(v) for k, v in (headers or {}).items()}

    def getheader(self, name: str, default=None):
        return self._headers.get(name.lower(), default)


class _DummyStore:
    def credentials(self, *, force_refresh: bool = False):
        return "tok", "acct-test"


def _fake_jwt(account: str = "acct-test-001") -> str:
    hdr = base64.urlsafe_b64encode(b'{"alg":"none"}').decode().rstrip("=")
    payload = base64.urlsafe_b64encode(
        json.dumps({"https://api.openai.com/auth": {"chatgpt_account_id": account}}).encode()
    ).decode().rstrip("=")
    return f"{hdr}.{payload}.sig"


def _sse_response_events(model: str = "gpt-6.2-astra") -> list[dict]:
    return [
        {
            "type": "response.created",
            "response": {"id": "resp_ok_1", "model": model, "status": "in_progress"},
        },
        {
            "type": "response.output_text.delta",
            "delta": "ok",
        },
        {
            "type": "response.completed",
            "response": {
                "id": "resp_ok_1",
                "model": model,
                "status": "completed",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        },
    ]


@pytest.mark.parametrize("sub_cls", [ThinSubscription, OpsSubscription])
@pytest.mark.parametrize("disabled_limit", [0, 0.0, None])
def test_quota_limit_disabled_allows_95_and_100_percent_on_http_200(sub_cls, disabled_limit):
    clock = _FakeClock()
    sub = sub_cls(_DummyStore(), policy="pause", used_percent_limit=disabled_limit, clock=clock)
    assert sub.limit is None
    assert sub.quota() == {
        "policy": "pause",
        "used_percent": None,
        "quota_limit": 0,
        "pause_until": None,
        "low": False,
    }

    for pct in (95, 100):
        resp = _FakeResponse(
            status=200,
            headers={
                "x-codex-primary-used-percent": str(pct),
                "x-codex-primary-reset-after-seconds": "345600",
                "x-codex-secondary-used-percent": str(pct),
                "x-codex-secondary-reset-after-seconds": "345600",
            },
        )
        sub.observe_quota(resp)
        q = sub.quota()
        assert q["used_percent"] == float(pct)
        assert q["quota_limit"] == 0
        assert q["low"] is False
        assert q["pause_until"] is None
        assert sub.until == 0


@pytest.mark.parametrize("sub_cls", [ThinSubscription, OpsSubscription])
@pytest.mark.parametrize("disabled_limit", [0, None])
def test_quota_limit_disabled_pauses_only_on_429_and_recovers_after_retry_after(sub_cls, disabled_limit):
    clock = _FakeClock()
    sub = sub_cls(_DummyStore(), policy="pause", used_percent_limit=disabled_limit, clock=clock)

    # 429 without Retry-After defaults to 60s, ignoring 4-day window reset header.
    resp_429_default = _FakeResponse(
        status=429,
        headers={
            "x-codex-primary-used-percent": "100",
            "x-codex-primary-reset-after-seconds": "345600",
        },
    )
    sub.observe_quota(resp_429_default)
    q = sub.quota()
    assert q["used_percent"] == 100.0
    assert q["low"] is True
    assert q["pause_until"] == pytest.approx(clock.now + 60.0)

    # Still paused at +59s, auto-recovers at +60s.
    clock.advance(59.0)
    assert sub.quota()["low"] is True
    clock.advance(1.5)
    q_recovered = sub.quota()
    assert q_recovered["low"] is False
    assert q_recovered["pause_until"] is None

    # Subsequent HTTP 200 with 100% used keeps low=False.
    sub.observe_quota(
        _FakeResponse(
            status=200,
            headers={"x-codex-primary-used-percent": "100", "x-codex-primary-reset-after-seconds": "345600"},
        )
    )
    assert sub.quota()["low"] is False
    assert sub.quota()["pause_until"] is None

    # Explicit Retry-After respected and huge Retry-After capped cleanly.
    sub.observe_quota(_FakeResponse(status=429, headers={"Retry-After": "15"}))
    assert sub.quota()["low"] is True
    assert sub.quota()["pause_until"] == pytest.approx(clock.now + 15.0)
    clock.advance(20.0)
    assert sub.quota()["low"] is False

    sub.observe_quota(_FakeResponse(status=429, headers={"Retry-After": "999999"}))
    assert sub.quota()["low"] is True
    assert sub.quota()["pause_until"] == pytest.approx(clock.now + 3600.0)


@pytest.mark.parametrize("sub_cls", [ThinSubscription, OpsSubscription])
def test_default_quota_limit_95_behavior_unchanged(sub_cls):
    clock = _FakeClock()
    sub = sub_cls(_DummyStore(), policy="pause", clock=clock)
    assert sub.limit == 95

    # Below threshold: no pause.
    sub.observe_quota(
        _FakeResponse(
            status=200,
            headers={"x-codex-primary-used-percent": "94", "x-codex-primary-reset-after-seconds": "180"},
        )
    )
    q = sub.quota()
    assert q["used_percent"] == 94.0
    assert q["quota_limit"] == 95
    assert q["low"] is False
    assert q["pause_until"] is None

    # At 95%: preemptive brake still engages.
    sub.observe_quota(
        _FakeResponse(
            status=200,
            headers={"x-codex-primary-used-percent": "95", "x-codex-primary-reset-after-seconds": "180"},
        )
    )
    q_low = sub.quota()
    assert q_low["used_percent"] == 95.0
    assert q_low["low"] is True
    assert q_low["pause_until"] == pytest.approx(clock.now + 180.0)


@pytest.mark.parametrize("sub_cls", [ThinSubscription, OpsSubscription])
@pytest.mark.parametrize("bad_limit", [-1, -0.1, 100.1, float("nan"), float("inf"), True, False, "95"])
def test_invalid_quota_limits_rejected(sub_cls, bad_limit):
    with pytest.raises(ValueError, match="invalid subscription quota policy"):
        sub_cls(_DummyStore(), policy="pause", used_percent_limit=bad_limit)


@pytest.mark.parametrize("store_cls,sub_cls", [(ThinTokenStore, ThinSubscription), (OpsTokenStore, OpsSubscription)])
def test_model_relay_429_only_pass_through_pause_and_fallback_recovery(tmp_path: Path, store_cls, sub_cls):
    clock = _FakeClock(time.time())
    script = [
        (200, {"x-codex-primary-used-percent": "95", "x-codex-primary-reset-after-seconds": "345600"}),
        (200, {"x-codex-primary-used-percent": "100", "x-codex-primary-reset-after-seconds": "345600"}),
        (429, {"x-codex-primary-used-percent": "100", "x-codex-primary-reset-after-seconds": "345600"}),
        (200, {"x-codex-primary-used-percent": "100", "x-codex-primary-reset-after-seconds": "345600"}),
    ]
    seen_paths: list[str] = []

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            seen_paths.append(self.path)
            if self.path == "/v1/responses":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for ev in _sse_response_events():
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                return
            status, extra_headers = script.pop(0)
            self.send_response(status)
            for k, v in extra_headers.items():
                self.send_header(k, v)
            if status == 200:
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for ev in _sse_response_events():
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
            else:
                payload = b'{"error":{"message":"rate limit"}}'
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

    token_path = tmp_path / "sub.json"
    store = store_cls(token_path)
    store.save_login({"access": _fake_jwt(), "refresh": "r", "expires": (clock.now + 3600) * 1000})

    with serve(ThreadingHTTPServer(("127.0.0.1", 0), Upstream)) as upstream:
        def connect(_host, timeout=30):
            return client.HTTPConnection("127.0.0.1", upstream.server_port, timeout=timeout)

        # 1) policy="pause" with limit=0: 95% and 100% HTTP 200 pass through, 429 pauses 60s, then auto-recovers.
        sub = sub_cls(store, policy="pause", used_percent_limit=0, connect=connect, clock=clock)
        budget = RequestBudget(
            tmp_path / "budget-pause.sqlite",
            "run-pause",
            time.time() + 120,
            max_requests=20,
            max_cost_usd="0",
            account="sub",
            account_max_cost_usd="0",
            max_in_flight=4,
            account_max_in_flight=4,
            pricing={
                "model": "gpt-6.2-astra",
                "context_window": 272000,
                "max_output_tokens": 1024,
                "input_per_million": "0",
                "output_per_million": "0",
            },
        )
        with tempfile.TemporaryDirectory(prefix="g2q-", dir="/tmp") as sock_dir:
            sock = Path(sock_dir) / "p.sock"
            req_body = json.dumps({"model": "gpt-6.2-astra", "input": "hi", "stream": True}).encode()
            with serve(ModelRelay(sock, None, tmp_path / "audit-pause.jsonl", budget=budget, subscription=sub)):
                def call():
                    with closing(UnixHTTPConnection(sock)) as conn:
                        conn.request("POST", "/v1/responses", req_body, {"Content-Type": "application/json"})
                        with conn.getresponse() as resp:
                            return resp.status, resp.read()

                st1, body1 = call()
                assert st1 == 200 and b"response.completed" in body1
                assert sub.quota()["used_percent"] == 95.0 and sub.quota()["low"] is False

                st2, body2 = call()
                assert st2 == 200 and b"response.completed" in body2
                assert sub.quota()["used_percent"] == 100.0 and sub.quota()["low"] is False

                # 3rd call hits real 429 -> paused for 60s.
                st3, body3 = call()
                assert st3 == 429 and b"subscription_quota_paused" in body3
                assert sub.quota()["low"] is True

                # Immediate 4th call blocked locally without hitting upstream.
                st4, body4 = call()
                assert st4 == 429 and b"subscription_quota_paused" in body4
                assert len(seen_paths) == 3

                # Advance clock by 61s -> auto-reprobes subscription and succeeds!
                clock.advance(61.0)
                st5, body5 = call()
                assert st5 == 200 and b"response.completed" in body5
                assert sub.quota()["low"] is False
                assert len(seen_paths) == 4

            # 2) policy="fallback_gateway" with limit=0: 429 falls back immediately, then returns to subscription after 60s.
            script.extend([
                (429, {"x-codex-primary-used-percent": "100", "Retry-After": "60"}),
                (200, {"x-codex-primary-used-percent": "100"}),
            ])
            seen_paths.clear()
            sub_fb = sub_cls(store, policy="fallback_gateway", used_percent_limit=0, connect=connect, clock=clock)
            fb_transport = GatewayTransport(f"http://127.0.0.1:{upstream.server_port}", "local-fb-key")
            budget_fb = RequestBudget(
                tmp_path / "budget-fb.sqlite",
                "run-fb",
                time.time() + 120,
                max_requests=20,
                max_cost_usd="5",
                account="sub",
                account_max_cost_usd="5",
                fallback_account="fb",
                fallback_account_max_cost_usd="5",
                max_in_flight=4,
                account_max_in_flight=4,
                pricing={
                    "model": "gpt-6.2-astra",
                    "context_window": 272000,
                    "max_output_tokens": 1024,
                    "input_per_million": "1",
                    "output_per_million": "2",
                },
            )
            sock_fb = Path(sock_dir) / "fb.sock"
            with serve(ModelRelay(sock_fb, None, tmp_path / "audit-fb.jsonl", budget=budget_fb,
                                  subscription=sub_fb, fallback=fb_transport)):
                with closing(UnixHTTPConnection(sock_fb)) as conn:
                    conn.request("POST", "/v1/responses", req_body, {"Content-Type": "application/json"})
                    with conn.getresponse() as resp:
                        assert resp.status == 200
                        assert b"response.completed" in resp.read()
                assert seen_paths == ["/backend-api/codex/responses", "/v1/responses"]
                assert sub_fb.quota()["low"] is True

                clock.advance(61.0)
                with closing(UnixHTTPConnection(sock_fb)) as conn:
                    conn.request("POST", "/v1/responses", req_body, {"Content-Type": "application/json"})
                    with conn.getresponse() as resp:
                        assert resp.status == 200
                        assert b"response.completed" in resp.read()
                assert seen_paths == ["/backend-api/codex/responses", "/v1/responses", "/backend-api/codex/responses"]
                assert sub_fb.quota()["low"] is False


def test_cli_quota_limit_validation_and_default():
    _, default_args = gen2_run.parse_and_validate_args([])
    assert default_args.quota_limit == 95

    _, zero_args = gen2_run.parse_and_validate_args(["--quota-limit", "0"])
    assert zero_args.quota_limit == 0.0

    for bad in ("-1", "101", "nan"):
        with pytest.raises(SystemExit):
            gen2_run.parse_and_validate_args(["--quota-limit", bad])

    outer_default = gen2_outer_u.build_parser().parse_args([])
    assert outer_default.quota_limit == 95.0
    outer_zero = gen2_outer_u.build_parser().parse_args(["--quota-limit", "0"])
    assert outer_zero.quota_limit == 0.0
    with pytest.raises(SystemExit):
        gen2_outer_u.main(["--quota-limit", "-5"])
