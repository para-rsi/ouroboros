"""Regression tests for ModelRelay 401/403 retry + hybrid isolation and Type C visibility/SHA atomicity."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import ssl
import sys
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
RESEARCH_HOST = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host")
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_ops import kaggle_account
from integrations.gen2_ops.kaggle_account import KaggleProcess, _sdk
from integrations.gen2_ops.kaggle_bridge import KaggleBridge, PlatformUnavailable
from integrations.gen2_ops.subscription_auth import SubscriptionAuthError
from integrations.gen2_thin.model_budget import Pricing, RequestBudget
from integrations.gen2_thin.model_relay import ModelRelay, UnixHTTPConnection, serve
from test_gen2_hybrid_routing import _FakeGateway, _FakeSSEResponse, _hybrid_budget_spec, _post_unix
from test_gen2_thin_ops import FIXTURE_HOST, MockKaggle, fixture_task, setup_delivery


class _ErrorResponse:
    def __init__(self, status: int, body: bytes = b"", headers: dict[str, str] | None = None):
        self.status = status
        self._body = body
        self._headers = {k.lower(): v for k, v in (headers or {}).items()}

    def getheader(self, name, default=None):
        return self._headers.get(name.lower(), default)

    def read(self, n=-1):
        return self._body if n < 0 else self._body[:n]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


class _ScriptedSubscription:
    key = None
    policy = "pause"

    def __init__(self, outcomes: list, *, response_model: str = "gpt-6.2-astra"):
        self.outcomes = list(outcomes)
        self.response_model = response_model
        self.calls = 0
        self.reload_calls = 0

    def quota(self):
        return {"policy": self.policy, "used_percent": 15.0, "pause_until": None, "low": False}

    def reload_credentials(self):
        self.reload_calls += 1

    def request(self, endpoint, body, session, timeout):
        self.calls += 1
        outcome = self.outcomes.pop(0) if self.outcomes else 200
        if isinstance(outcome, BaseException):
            raise outcome
        if isinstance(outcome, tuple):
            status, err_body = outcome
            return SimpleNamespace(close=lambda: None), _ErrorResponse(status, err_body)
        if outcome in (401, 403):
            return SimpleNamespace(close=lambda: None), _ErrorResponse(
                outcome,
                b'{"error":{"message":"invalid bearer token Bearer eyJhbGciOiJSUzI1NiJ9.secret.sig"}}',
            )
        sse = (
            f'data: {{"type":"response.created","response":{{"id":"resp_sub_{self.calls}","model":"{self.response_model}"}}}}\n\n'
            f'data: {{"type":"response.completed","response":{{"id":"resp_sub_{self.calls}","model":"{self.response_model}",'
            f'"status":"completed","usage":{{"input_tokens":50,"output_tokens":20,'
            f'"input_tokens_details":{{"cached_tokens":10}}}}}}}}\n\n'
        ).encode("utf-8")
        return SimpleNamespace(close=lambda: None), _FakeSSEResponse(
            [sse], headers={"content-type": "text/event-stream"}
        )


def _sol_pricing() -> Pricing:
    return Pricing(
        model="phanrouter-PR-O-6.2-sol",
        context_window=272000,
        max_output_tokens=32768,
        input_per_million="2.50",
        output_per_million="15.00",
        cached_input_per_million="0.25",
        cache_write_per_million="2.50",
        accepted_models=("gpt-6.2-sol",),
    )


def test_subscription_transient_401_reloads_credentials_and_recovers_without_terminal(tmp_path):
    budget = RequestBudget(tmp_path / "budget.sqlite", "run-401-ok", time.time() + 120, **_hybrid_budget_spec())
    sub = _ScriptedSubscription([401, 200])
    gw = _FakeGateway()
    sleeps: list[float] = []
    audit_log = tmp_path / "model-relay.jsonl"

    with TemporaryDirectory(prefix="g2auth-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock,
            None,
            audit_log,
            budget=budget,
            subscription=sub,
            endpoint="/v1/responses",
            subagent_gateway=gw,
            subagent_models=("phanrouter-PR-O-6.2-sol",),
            subagent_pricing=_sol_pricing(),
            sleep=sleeps.append,
        )
        with serve(relay):
            status, body = _post_unix(
                sock,
                "/v1/responses",
                {"model": "gpt-6.2-astra", "stream": True, "input": "hello"},
            )
    assert status == 200
    assert b"response.completed" in body
    assert sub.calls == 2
    assert sub.reload_calls == 1
    assert sleeps == [1.0]
    assert budget.status()["terminal"] is None
    row = json.loads(audit_log.read_text(encoding="utf-8").strip())
    assert row["status"] == 200
    assert row["attempts"] == 2
    assert row["error"] is None


def test_subscription_auth_error_exception_reloads_and_recovers(tmp_path):
    budget = RequestBudget(tmp_path / "budget.sqlite", "run-sub-exc", time.time() + 120, **_hybrid_budget_spec())
    sub = _ScriptedSubscription([SubscriptionAuthError("transient read race"), 200])
    sleeps: list[float] = []
    audit_log = tmp_path / "model-relay.jsonl"

    with TemporaryDirectory(prefix="g2auth-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock,
            None,
            audit_log,
            budget=budget,
            subscription=sub,
            endpoint="/v1/responses",
            sleep=sleeps.append,
        )
        with serve(relay):
            status, _ = _post_unix(
                sock,
                "/v1/responses",
                {"model": "gpt-6.2-astra", "stream": True, "input": "hello"},
            )
    assert status == 200
    assert sub.calls == 2
    assert sub.reload_calls == 1
    assert sleeps == [1.0]
    assert budget.status()["terminal"] is None


def test_hybrid_single_exhausted_401_isolates_gateway_and_persistent_streak_triggers_terminal(tmp_path):
    budget = RequestBudget(tmp_path / "budget.sqlite", "run-hyb-iso", time.time() + 120, **_hybrid_budget_spec())
    # 6 consecutive 401s = 2 full requests x (1 initial + 2 retries)
    sub = _ScriptedSubscription([401, 401, 401, 401, 401, 401])
    gw = _FakeGateway(upstream_model="gpt-6.2-sol")
    sleeps: list[float] = []
    audit_log = tmp_path / "model-relay.jsonl"

    with TemporaryDirectory(prefix="g2auth-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock,
            None,
            audit_log,
            budget=budget,
            subscription=sub,
            endpoint="/v1/responses",
            subagent_gateway=gw,
            subagent_models=("phanrouter-PR-O-6.2-sol",),
            subagent_pricing=_sol_pricing(),
            sleep=sleeps.append,
        )
        with serve(relay):
            # Request 1 on subscription exhausts all 3 attempts -> 401 auth_hard_error, NOT global terminal yet
            s1, b1 = _post_unix(
                sock,
                "/v1/responses",
                {"model": "gpt-6.2-astra", "stream": True, "input": "req1"},
            )
            assert s1 == 401
            assert json.loads(b1)["error"]["code"] == "auth_hard_error"
            assert budget.status()["terminal"] is None

            # Healthy gateway subagent request still succeeds with 200!
            s_gw, b_gw = _post_unix(
                sock,
                "/v1/responses",
                {"model": "phanrouter-PR-O-6.2-sol", "stream": True, "input": "subagent"},
            )
            assert s_gw == 200
            assert b"response.completed" in b_gw
            assert budget.status()["terminal"] is None

            # Request 2 on subscription ALSO exhausts all 3 attempts -> confirmed persistent -> sets terminal
            s2, b2 = _post_unix(
                sock,
                "/v1/responses",
                {"model": "gpt-6.2-astra", "stream": True, "input": "req2"},
            )
            assert s2 == 401
            assert json.loads(b2)["error"]["code"] == "auth_hard_error"
            assert budget.status()["terminal"] == "auth_hard_error"

    assert sub.calls == 6
    assert sub.reload_calls == 4
    assert sleeps == [1.0, 3.0, 1.0, 3.0]
    rows = [json.loads(line) for line in audit_log.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["attempts"] == 3
    assert rows[0]["upstream_status"] == 401
    assert "http_401:" in rows[0]["upstream_error_detail"]
    assert "eyJhbGciOiJSUzI1NiJ9" not in rows[0]["upstream_error_detail"]
    assert "[REDACTED]" in rows[0]["upstream_error_detail"]


def test_hybrid_subagent_gateway_persistent_401_never_kills_director_subscription(tmp_path):
    budget = RequestBudget(tmp_path / "budget.sqlite", "run-hyb-gw401", time.time() + 120, **_hybrid_budget_spec())
    sub = _ScriptedSubscription([200, 200])

    class _BadGateway:
        key = "sk-subagent-secret"
        calls = 0

        def request(self, endpoint, body, session, timeout):
            self.calls += 1
            return SimpleNamespace(close=lambda: None), _ErrorResponse(401, b"bad subagent key sk-subagent-secret")

    gw = _BadGateway()
    sleeps: list[float] = []
    audit_log = tmp_path / "model-relay.jsonl"

    with TemporaryDirectory(prefix="g2auth-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock,
            None,
            audit_log,
            budget=budget,
            subscription=sub,
            endpoint="/v1/responses",
            subagent_gateway=gw,
            subagent_models=("phanrouter-PR-O-6.2-sol",),
            subagent_pricing=_sol_pricing(),
            sleep=sleeps.append,
        )
        with serve(relay):
            for _ in range(3):
                s_gw, _ = _post_unix(
                    sock,
                    "/v1/responses",
                    {"model": "phanrouter-PR-O-6.2-sol", "stream": True, "input": "sub"},
                )
                assert s_gw == 401
            assert budget.status()["terminal"] is None
            s_dir, _ = _post_unix(
                sock,
                "/v1/responses",
                {"model": "gpt-6.2-astra", "stream": True, "input": "director"},
            )
            assert s_dir == 200
            assert budget.status()["terminal"] is None


def test_non_hybrid_persistent_401_sets_terminal_after_bounded_retries(tmp_path):
    budget = RequestBudget(tmp_path / "budget.sqlite", "run-single-401", time.time() + 120, **_hybrid_budget_spec())
    sub = _ScriptedSubscription([401, 401, 401])
    sleeps: list[float] = []
    audit_log = tmp_path / "model-relay.jsonl"

    with TemporaryDirectory(prefix="g2auth-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock,
            None,
            audit_log,
            budget=budget,
            subscription=sub,
            endpoint="/v1/responses",
            sleep=sleeps.append,
        )
        with serve(relay):
            status, body = _post_unix(
                sock,
                "/v1/responses",
                {"model": "gpt-6.2-astra", "stream": True, "input": "req1"},
            )
    assert status == 401
    assert json.loads(body)["error"]["code"] == "auth_hard_error"
    assert sub.calls == 3
    assert sub.reload_calls == 2
    assert sleeps == [1.0, 3.0]
    assert budget.status()["terminal"] == "auth_hard_error"


def test_type_c_visibility_timeout_then_second_tick_recovers_to_dataset_wait(tmp_path, monkeypatch):
    monkeypatch.setattr("integrations.gen2_ops.control_plane.current_host", lambda: "gpu16")
    binding = fixture_task(tmp_path, kind="type_c")
    run, identity = setup_delivery(tmp_path, binding)
    real_stage = KaggleProcess(
        FIXTURE_HOST / ".venv/bin/python",
        FIXTURE_HOST,
        tmp_path / "unused",
        outbox=run / "kaggle-outbox",
    )

    stage_calls = 0
    vis_calls = 0

    class FlakyVisibilityPlatform(MockKaggle):
        def stage(self, row, b):
            nonlocal stage_calls
            stage_calls += 1
            return super().stage(row, b)

        def call(self, operation, row):
            nonlocal vis_calls
            if operation == "visibility":
                vis_calls += 1
                if vis_calls == 1:
                    raise TimeoutError("visibility subprocess timed out")
                return {"status": "ready"}
            return super().call(operation, row)

    platform = FlakyVisibilityPlatform(real_stage=real_stage)
    bridge = KaggleBridge(run, binding, platform)
    queued = bridge.enqueue("candidate", "mid", identity)
    item_path = run / "kaggle-outbox/items" / f"{queued['id']}.json"

    # Tick 1: stage succeeds, visibility raises TimeoutError -> row MUST already persist *_sha
    bridge.tick()
    persisted = json.loads(item_path.read_text(encoding="utf-8"))
    assert persisted["phase"] == "queued"
    assert persisted["last_poll_error"] == "platform_or_storage_unavailable"
    assert "TimeoutError" in persisted["last_poll_error_detail"]
    assert persisted.get("kernel_dir") and persisted.get("kernel_dir_sha")
    if persisted.get("dataset_dir"):
        assert persisted.get("dataset_dir_sha")
    assert stage_calls == 1

    # Tick 2: visibility succeeds -> no KeyError, no redundant stage(), transitions to dataset_wait
    bridge.tick()
    status_row = bridge.submission_status()["items"][0]
    assert status_row["phase"] == "dataset_wait"
    assert "failure" not in status_row
    assert "last_poll_error" not in status_row
    assert stage_calls == 1
    assert vis_calls == 2


def test_type_c_legacy_half_baked_queued_row_recovers_without_keyerror(tmp_path, monkeypatch):
    monkeypatch.setattr("integrations.gen2_ops.control_plane.current_host", lambda: "gpu16")
    binding = fixture_task(tmp_path, kind="type_c")
    run, identity = setup_delivery(tmp_path, binding)
    real_stage = KaggleProcess(
        FIXTURE_HOST / ".venv/bin/python",
        FIXTURE_HOST,
        tmp_path / "unused",
        outbox=run / "kaggle-outbox",
    )
    platform = MockKaggle(real_stage=real_stage)
    bridge = KaggleBridge(run, binding, platform)
    queued = bridge.enqueue("candidate", "mid", identity)
    item_path = run / "kaggle-outbox/items" / f"{queued['id']}.json"

    # Simulate legacy pre-fix half-baked queued row (dataset_dir/kernel_dir written, *_sha missing)
    row = json.loads(item_path.read_text(encoding="utf-8"))
    row["dataset_dir"] = str(tmp_path / "stale-dir")
    row["kernel_dir"] = str(tmp_path / "stale-kdir")
    item_path.write_text(json.dumps(row), encoding="utf-8")

    bridge.tick()
    status_row = bridge.submission_status()["items"][0]
    assert status_row["phase"] == "dataset_wait"
    assert "failure" not in status_row


def test_kaggle_bridge_preserves_failure_detail_on_value_error(tmp_path):
    binding = fixture_task(tmp_path)
    run, identity = setup_delivery(tmp_path, binding)

    class BrokenPlatform(MockKaggle):
        def call(self, operation, row):
            if operation == "quota":
                raise ValueError("unexpected_schema_boom")
            return super().call(operation, row)

    bridge = KaggleBridge(run, binding, BrokenPlatform())
    bridge.enqueue("candidate", "mid", identity)
    bridge.tick()  # queued -> submit
    bridge.tick()  # submit -> quota raises ValueError
    item = bridge.submission_status()["items"][0]
    assert item["phase"] == "failed"
    assert item["failure"] == "invalid_delivery_or_platform_response"
    assert item["failure_detail"] == "ValueError: unexpected_schema_boom"


def test_visibility_concurrent_multitype_sources_dedup_retry_and_timeout(tmp_path, monkeypatch):
    if RESEARCH_HOST.is_dir():
        monkeypatch.syspath_prepend(str(RESEARCH_HOST / "src"))
    real_sleep = time.sleep
    sleeps = []
    monkeypatch.setattr(kaggle_account.time, "sleep", sleeps.append)

    proc = KaggleProcess(Path(sys.executable), RESEARCH_HOST, tmp_path / "accounts.json", outbox=tmp_path / "outbox")
    assert proc._timeout_for("visibility", {}) >= 180.0
    assert proc._timeout_for("push_kernel", {}) >= 180.0

    seen_threads: set[int] = set()
    lock = threading.Lock()
    flaky_once = {"hit": False}
    dataset_calls: list[str] = []

    def list_dataset(ref, *, page_size):
        with lock:
            seen_threads.add(threading.get_ident())
            dataset_calls.append(ref)
            if ref == "owner/ds-0" and not flaky_once["hit"]:
                flaky_once["hit"] = True
                raise ssl.SSLEOFError("transient EOF")
        real_sleep(0.03)
        return SimpleNamespace(dataset_files=[SimpleNamespace(name="a.bin")])

    def list_model_v(ref, *, page_size):
        with lock:
            seen_threads.add(threading.get_ident())
        real_sleep(0.03)
        return SimpleNamespace(files=[SimpleNamespace(name="model.bin")])

    def parse_kernel(ref):
        owner, slug = ref.split("/", 1)
        return owner, slug, None

    import rsi_ml.mid_publisher as mid_pub

    monkeypatch.setattr(mid_pub, "_fetch_owner_kernel_metadata", lambda api, ref: {"ref": ref})

    fake_api = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: "lilac1996",
        dataset_list_files=list_dataset,
        model_instance_version_files=list_model_v,
        model_instance_files=list_model_v,
        parse_kernel_string=parse_kernel,
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=fake_api))

    item = {
        "account": "lilac1996",
        "competition": "name-that-llm",
        "sources": {
            "dataset_sources": [f"owner/ds-{i}" for i in range(16)] + ["owner/ds-0"],  # includes duplicate
            "model_sources": [f"owner/m-{i}/Transformers/default/1" for i in range(4)],
            "kernel_sources": [f"owner/k-{i}" for i in range(4)],
        },
    }
    t0 = time.monotonic()
    res = _sdk("visibility", item)
    elapsed = time.monotonic() - t0
    assert res == {"status": "ready"}
    # 16 unique datasets + 1 retry for ds-0 = 17 calls (duplicate deduplicated!)
    assert len(dataset_calls) == 17
    assert len(seen_threads) > 1
    assert sleeps == [1.0]
    assert elapsed < 2.0  # concurrent (would be > 0.7s serial + 1s retry)

    # Persistent transport error returns retryable unavailable (NOT rejection)
    sleeps.clear()
    broken_api = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: "lilac1996",
        dataset_list_files=lambda *_a, **_kw: (_ for _ in ()).throw(ssl.SSLEOFError("proxy reset")),
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=broken_api))
    res_unavail = _sdk(
        "visibility",
        {"account": "lilac1996", "competition": "name-that-llm",
         "sources": {"dataset_sources": ["owner/ds-0"], "model_sources": [], "kernel_sources": []}},
    )
    assert "unavailable" in res_unavail
    assert "rejection" not in res_unavail
