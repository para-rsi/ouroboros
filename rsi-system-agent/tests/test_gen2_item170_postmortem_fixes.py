"""Regression tests for Item #170 Gen 2 postmortem foundation fixes (4 empirical bugs)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
RESEARCH_HOST = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "integrations") not in sys.path:
    sys.path.insert(0, str(REPO / "integrations"))

from integrations.gen2_ops import kaggle_account
from integrations.gen2_thin._gpu import Card, GpuContract, GpuLedger
from integrations.gen2_thin._host import read_object
from integrations.gen2_thin.model_budget import Pricing, RequestBudget
from integrations.gen2_thin.model_relay import (
    ModelGatewayRoute,
    ModelRelay,
    UnixHTTPConnection,
    serve,
)
from integrations.gen2_thin.profile import DEFAULT_ALT_WORKER_MAX_TURNS_PER_SESSION, load_profile
from integrations.gen2_thin.progress import ProgressTracker
from integrations.gen2_thin.service import Host
from tests.test_gen2_tunnel_diag import _make_runner


# ==============================================================================
# Bug 1: runner.py control_tunnel_lost + transient stop() failure rebuilds & recovers
# ==============================================================================


def test_bug1_control_tunnel_lost_transient_stop_failure_rebuilds_and_recovers(tmp_path):
    """Reproduces Enveda 969e: stop() fails during the same SSH blip that dropped the tunnel.

    Runner must NOT prematurely break and skip remaining rebuild attempts (2/3); once rebuild
    recovers SSH, it must re-verify container stop/removal, release the GPU lease, clear the
    transient docker_stop_unverified error, and resume cleanly to agent_finished.
    """
    ledger = GpuLedger(tmp_path / "gpu-sched.json")
    host_box = {}
    state = {"alive": True, "ssh_ok": True, "rebuild_calls": 0, "stop_calls": 0}

    class _FlakyTunnel:
        socket_names = ("host.sock", "model.sock")

        def __call__(self):
            return state["alive"]

        def rebuild(self):
            state["rebuild_calls"] += 1
            if state["rebuild_calls"] == 1:
                raise RuntimeError("transient ssh channel blip")
            # Second rebuild attempt succeeds and restores SSH connectivity
            state["ssh_ok"] = True
            state["alive"] = True
            return Path(f"/tmp/gen2-box.REC{state['rebuild_calls']:05d}")

    def blip_ssh():
        state["alive"] = False
        state["ssh_ok"] = False

    def finish():
        host_box["host"].request_finish("done after transient ssh blip recovery")

    runner, host, docker, run_dir, private, t0 = _make_runner(
        tmp_path,
        [{"rc": 0, "on_run": blip_ssh}, {"rc": 0, "on_run": finish}],
        ssh=("ssh", "gpu52"),
        sockets=Path("/tmp/gen2-box.INIT0000"),
        tunnel_up=_FlakyTunnel(),
        tunnel_rebuild_limit=3,
    )
    host_box["host"] = host
    runner._tunnel_rebuild_retry_delays = (0.0, 0.0)
    # Simulate 1 prior rebuild already used earlier in the run (attempts 2 and 3 remain)
    runner._tunnel_rebuilds = 1
    runner.persist(tunnel_rebuilds=1)
    runner.args.gpu = True
    runner.ledger = ledger
    runner.gpu_contract = GpuContract(min_free_gib=10.0)
    docker.gpu_inventory = lambda: {0: Card(0, "GPU-5200", "NVIDIA RTX 4090", 24576, 24000, 0)}

    def _stop(cid):
        state["stop_calls"] += 1
        return "removed" if state["ssh_ok"] else "unknown"

    docker.stop = _stop
    docker.inspect = lambda cid: "removed" if state["ssh_ok"] else "unknown"

    runner.run(t0)

    assert state["rebuild_calls"] == 2  # attempt 2 failed transiently, attempt 3 succeeded
    assert state["stop_calls"] >= 2  # 1st failed during blip, 2nd succeeded post-rebuild
    assert docker.created_sockets == [Path("/tmp/gen2-box.INIT0000"), Path("/tmp/gen2-box.REC00002")]
    final = read_object(private / "RUN.json", "run state")
    assert final["research_stop"] == "agent_finished"
    assert final["tunnel_rebuilds"] == 3
    assert final["box_stopped"] is True
    assert final.get("last_error") is None
    assert ledger.snapshot()[0] == []
    live_log = (run_dir / "LIVE_PROGRESS.log").read_text(encoding="utf-8")
    assert "TUNNEL_REBUILD_RETRY" in live_log
    assert "[TUNNEL_REBUILD]" in live_log


def test_bug1_control_tunnel_lost_exhausted_budget_fails_closed_safely(tmp_path):
    """When rebuild budget is exhausted while SSH stays down, fail closed cleanly without leaks."""
    ledger = GpuLedger(tmp_path / "gpu-sched.json")
    state = {"alive": True, "ssh_ok": True, "rebuild_calls": 0}

    class _DeadTunnel:
        socket_names = ("host.sock", "model.sock")

        def __call__(self):
            return state["alive"]

        def rebuild(self):
            state["rebuild_calls"] += 1
            raise RuntimeError("ssh unreachable")

    def drop_all():
        state["alive"] = False
        state["ssh_ok"] = False

    runner, host, docker, run_dir, private, t0 = _make_runner(
        tmp_path,
        [{"rc": 0, "on_run": drop_all}],
        ssh=("ssh", "gpu52"),
        tunnel_up=_DeadTunnel(),
        tunnel_rebuild_limit=3,
    )
    runner._tunnel_rebuild_retry_delays = (0.0, 0.0)
    runner.args.gpu = True
    runner.ledger = ledger
    runner.gpu_contract = GpuContract(min_free_gib=10.0)
    docker.gpu_inventory = lambda: {0: Card(0, "GPU-5200", "NVIDIA RTX 4090", 24576, 24000, 0)}
    docker.stop = lambda cid: "unknown"
    docker.inspect = lambda cid: "unknown"

    with pytest.raises(RuntimeError, match="container stop is unverified"):
        runner.run(t0)

    assert state["rebuild_calls"] == 3
    final = read_object(private / "RUN.json", "run state")
    assert final["tunnel_rebuilds"] == 3
    assert final["phase"] == "fault"
    assert final["box_stopped"] is False
    assert final["research_stop"] == "control_tunnel_lost"
    assert final["cleanup_error"] == "docker_stop_unverified"
    assert len(ledger.snapshot()[0]) == 1  # fail-closed: lease retained until container stop verified


def test_bug1_post_rebuild_stop_still_unverified_never_starts_duplicate_container(tmp_path):
    """If tunnel rebuild succeeds but container stop STILL cannot be verified, never spawn a 2nd box."""
    state = {"alive": True, "rebuild_calls": 0}

    class _RebuildOkTunnel:
        socket_names = ("host.sock", "model.sock")

        def __call__(self):
            return state["alive"]

        def rebuild(self):
            state["rebuild_calls"] += 1
            state["alive"] = True
            return Path("/tmp/gen2-box.REC00001")

    runner, host, docker, run_dir, private, t0 = _make_runner(
        tmp_path,
        [{"rc": 0, "on_run": lambda: state.__setitem__("alive", False)}, {"rc": 0}],
        ssh=("ssh", "gpu52"),
        tunnel_up=_RebuildOkTunnel(),
        tunnel_rebuild_limit=3,
    )
    runner._tunnel_rebuild_retry_delays = (0.0, 0.0)
    docker.stop = lambda cid: "unknown"
    docker.inspect = lambda cid: "unknown"

    with pytest.raises(RuntimeError, match="container stop is unverified"):
        runner.run(t0)

    assert state["rebuild_calls"] == 1
    assert len(docker.commands) == 1  # never created a second container while old one is unverified


# ==============================================================================
# Bug 2: service.py & progress.py dev_champion must filter state == "scored"
# ==============================================================================


def _make_host(tmp_path, rows, *, direction=1):
    run = tmp_path / "run"
    priv = tmp_path / "priv"
    run.mkdir(parents=True, exist_ok=True)
    priv.mkdir(mode=0o700, parents=True, exist_ok=True)
    by_id = {r["id"]: r for r in rows}
    fake_evals = SimpleNamespace(
        rows=lambda: list(rows),
        status=lambda cid: by_id[cid],
        intake_status=lambda now: {"eval_intake_open": True, "eval_intake_closes_at": now + 60, "eval_intake_closes_in_sec": 60},
    )
    fake_submit = SimpleNamespace(bridge=None, status=lambda: {})
    return Host(run, priv, fake_evals, fake_submit, None, time.time() + 3600, direction, live=False)


def test_bug2_dev_champion_skips_error_tie_and_selects_scored_deliverable(tmp_path):
    """Reproduces NTL e76e: earlier state='error' row with tied dev_score must never win dev_champion."""
    rows = [
        {
            "id": "e-458d90fd",
            "state": "error",
            "stage": "done",
            "dev_score": 0.699065,
            "proxy_score": 0.699065,
            "delivery": None,
            "error": "delivery_failed: type_c_source_too_large",
        },
        {
            "id": "e-59a12dd6",
            "state": "scored",
            "stage": "done",
            "dev_score": 0.699065,
            "proxy_score": 0.699065,
            "delivery": {"delivery_ready": True},
        },
    ]
    host = _make_host(tmp_path, rows, direction=1)
    st = host.status()
    assert st["dev_champion"] is not None
    assert st["dev_champion"]["id"] == "e-59a12dd6"
    assert st["dev_champion"]["state"] == "scored"
    assert st["dev_champion"]["delivery"] == {"delivery_ready": True}

    anchor = host._build_finish_anchor(time.time(), "done")
    assert anchor["best_dev_candidate"]["eval_id"] == "e-59a12dd6"
    assert anchor["best_dev_candidate"]["delivery_ready"] is True


def test_bug2_dev_champion_edge_cases_and_progress_tracker_guard(tmp_path):
    """Only failed rows -> None; higher error row ignored; deliverable scored preferred over non-deliverable."""
    # Case A: only failed/running rows with numeric dev_score -> dev_champion is None
    failed_only = [
        {"id": "e-err1", "state": "error", "dev_score": 0.91, "proxy_score": None, "delivery": None},
        {"id": "e-tmo1", "state": "timeout", "dev_score": 0.85, "proxy_score": None, "delivery": None},
        {"id": "e-run1", "state": "running", "dev_score": 0.99, "proxy_score": None, "delivery": None},
    ]
    host_a = _make_host(tmp_path / "case_a", failed_only)
    assert host_a.status()["dev_champion"] is None
    assert host_a._build_finish_anchor(time.time(), "done")["best_dev_candidate"] is None

    # Case B: higher error row ignored; deliverable scored preferred over non-deliverable scored (aligns with select())
    mixed = [
        {"id": "e-err-hi", "state": "error", "dev_score": 0.95, "proxy_score": None, "delivery": None},
        {"id": "e-scored-nodeliv", "state": "scored", "dev_score": 0.80, "proxy_score": None, "delivery": {"delivery_ready": False}},
        {"id": "e-scored-ok", "state": "scored", "dev_score": 0.75, "proxy_score": None, "delivery": {"delivery_ready": True}},
    ]
    host_b = _make_host(tmp_path / "case_b", mixed)
    assert host_b.status()["dev_champion"]["id"] == "e-scored-ok"
    assert host_b._build_finish_anchor(time.time(), "done")["best_dev_candidate"]["eval_id"] == "e-scored-ok"

    # Case C: ProgressTracker does not let state='error' poison _best_score or emit (NEW BEST)
    run_c = tmp_path / "case_c" / "run"
    priv_c = tmp_path / "case_c" / "priv"
    run_c.mkdir(parents=True)
    priv_c.mkdir(parents=True)
    tracker = ProgressTracker(run_c, priv_c, started_at=time.time(), direction=1)
    tracker.poll(
        {"remaining_sec": 1000, "phase": "research", "dev_champion": None},
        eval_rows=[
            {"id": "e-err-99", "state": "error", "dev_score": 0.99, "delivery": None, "error": "delivery_failed"},
            {"id": "e-ok-70", "state": "scored", "dev_score": 0.70, "delivery": {"delivery_ready": True}},
        ],
    )
    assert tracker._best_score == pytest.approx(0.70)
    log_text = (run_c / "LIVE_PROGRESS.log").read_text(encoding="utf-8")
    assert "e-err-99 state=error" in log_text
    assert "e-ok-70 state=scored dev=0.7 delta=baseline" in log_text


# ==============================================================================
# Bug 3A: gpt-6.2-astra reasoning.effort="none" -> "low" normalization
# ==============================================================================


def test_bug3a_gpt62_astra_normalizes_reasoning_effort_none_to_low(tmp_path):
    """Normalize reasoning.effort='none' -> 'low' on gpt-6.2-astra while preserving other efforts/models."""
    astra_pricing = Pricing(
        model="gpt-6.2-astra",
        context_window=272000,
        max_output_tokens=16384,
        input_per_million="0",
        output_per_million="0",
    )
    # 1. /v1/responses (subscription & gateway) with effort="none" / "NONE" -> "low"
    for uncapped in (True, False):
        for raw_eff in ("none", "NONE", " None "):
            body = json.dumps({
                "model": "gpt-6.2-astra",
                "stream": True,
                "input": "hello",
                "reasoning": {"effort": raw_eff, "summary": "auto"},
            }).encode("utf-8")
            prepared, _, _, _ = astra_pricing.prepare(body, "/v1/responses", uncapped_provider=uncapped)
            out = json.loads(prepared)
            assert out["reasoning"]["effort"] == "low"
            assert out["reasoning"]["summary"] == "auto"

    # 2. /v1/chat/completions with reasoning_effort="none" -> "low"
    chat_body = json.dumps({
        "model": "gpt-6.2-astra",
        "stream": True,
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "none",
    }).encode("utf-8")
    chat_prep, _, _, _ = astra_pricing.prepare(chat_body, "/v1/chat/completions", uncapped_provider=False)
    assert json.loads(chat_prep)["reasoning_effort"] == "low"

    # 3. Other valid efforts on gpt-6.2-astra are preserved unchanged
    for valid_eff in ("low", "medium", "high", "xhigh"):
        body = json.dumps({
            "model": "gpt-6.2-astra",
            "stream": True,
            "input": "hello",
            "reasoning": {"effort": valid_eff},
        }).encode("utf-8")
        prepared, _, _, _ = astra_pricing.prepare(body, "/v1/responses", uncapped_provider=True)
        assert json.loads(prepared)["reasoning"]["effort"] == valid_eff

    # 4. Models that support effort="none" (e.g. gpt-6.2-sol, gpt-5.2) are NOT rewritten
    for other_model in ("gpt-6.2-sol", "gpt-5.2"):
        p_other = Pricing(
            model=other_model,
            context_window=200000,
            max_output_tokens=16384,
            input_per_million="1",
            output_per_million="2",
        )
        body = json.dumps({
            "model": other_model,
            "stream": True,
            "input": "hello",
            "reasoning": {"effort": "none"},
        }).encode("utf-8")
        prepared, _, _, _ = p_other.prepare(body, "/v1/responses", uncapped_provider=False)
        assert json.loads(prepared)["reasoning"]["effort"] == "none"

    # 5. End-to-end through ModelRelay: upstream sees normalized effort="low"
    seen_bodies: list[dict] = []
    sse_ok = (
        b'data: {"type":"response.created","response":{"id":"resp_1","model":"gpt-6.2-astra"}}\n\n'
        b'data: {"type":"response.completed","response":{"id":"resp_1","model":"gpt-6.2-astra",'
        b'"usage":{"input_tokens":10,"output_tokens":5}}}\n\n'
    )

    class _Resp:
        status = 200
        def __init__(self):
            self._sent = False
        def getheader(self, name, default=None):
            return "text/event-stream" if name.lower() == "content-type" else default
        def read1(self, n=-1):
            if self._sent:
                return b""
            self._sent = True
            return sse_ok
        def read(self, n=-1):
            return self.read1(n)
        def isclosed(self):
            return self._sent
        def __enter__(self):
            return self
        def __exit__(self, *a):
            pass

    class _Tx:
        key = "sk-test-astra"
        def request(self, endpoint, body, session, timeout):
            seen_bodies.append(json.loads(body))
            return SimpleNamespace(close=lambda: None), _Resp()

    budget = RequestBudget(
        tmp_path / "b.sqlite",
        "astra-effort-run",
        time.time() + 600,
        account="main",
        max_cost_usd="0",
        account_max_cost_usd="0",
        max_requests=10,
        max_in_flight=4,
        account_max_in_flight=4,
        pricing={"model": "gpt-6.2-astra", "context_window": 272000, "max_output_tokens": 16384,
                 "input_per_million": "0", "output_per_million": "0"},
    )
    sock = tmp_path / "m.sock"
    relay = ModelRelay(sock, _Tx(), tmp_path / "r.jsonl", budget=budget, endpoint="/v1/responses", retries=0)
    with serve(relay):
        conn = UnixHTTPConnection(sock, timeout=5)
        try:
            payload = json.dumps({
                "model": "gpt-6.2-astra",
                "stream": True,
                "input": "plan",
                "reasoning": {"effort": "none"},
            }).encode("utf-8")
            conn.request("POST", "/v1/responses", payload, {"Content-Type": "application/json"})
            resp = conn.getresponse()
            assert resp.status == 200
            resp.read()
        finally:
            conn.close()
    assert len(seen_bodies) == 1
    assert seen_bodies[0]["reasoning"]["effort"] == "low"


# ==============================================================================
# Bug 3B: alt_worker_call_cap per-session counting, turn safety valve & TS header
# ==============================================================================


def _anthropic_sse(model_id: str) -> bytes:
    return (
        f'event: message_start\ndata: {{"type":"message_start","message":{{"id":"msg_1","model":"{model_id}",'
        f'"usage":{{"input_tokens":100,"cache_read_input_tokens":0,"output_tokens":1}}}}}}\n\n'
        f'event: message_delta\ndata: {{"type":"message_delta","usage":{{"output_tokens":25}}}}\n\n'
        f'event: message_stop\ndata: {{"type":"message_stop"}}\n\n'
    ).encode("utf-8")


def _make_alt_relay(tmp_path, name: str, *, state_path: Path, tx, max_calls=2, max_turns=4, retries=0, max_refunds=2):
    primary_doc = {
        "model": "gpt-6.2-astra",
        "context_window": 272000,
        "max_output_tokens": 16384,
        "input_per_million": "0",
        "output_per_million": "0",
    }
    alt_pricing = Pricing(
        model="claude-opus-5-5",
        context_window=1000000,
        max_output_tokens=16384,
        input_per_million="0",
        output_per_million="0",
        accepted_models=("claude-opus-5-5",),
    )
    budget = RequestBudget(
        tmp_path / f"{name}.sqlite",
        f"alt-{name}",
        time.time() + 600,
        account="main",
        max_cost_usd="0",
        account_max_cost_usd="0",
        max_requests=50,
        max_in_flight=4,
        account_max_in_flight=4,
        pricing=primary_doc,
        alt_worker_account="alt-gw",
        alt_worker_account_max_cost_usd="0",
        alt_worker_model="claude-opus-5-5",
    )
    sock = tmp_path / f"{name}.sock"
    relay = ModelRelay(
        sock,
        tx,
        tmp_path / f"{name}.jsonl",
        budget=budget,
        endpoint="/v1/responses",
        retries=retries,
        retry_backoffs=(0.0, 0.0),
        sleep=lambda _s: None,
        route_state_path=state_path,
        model_gateways={
            "claude-opus-5-5": ModelGatewayRoute(
                transport=tx,
                pricing=alt_pricing,
                account="alt-gw",
                endpoint="/v1/messages",
                caller_scope="director_only",
                max_calls_per_run=max_calls,
                max_concurrent_calls=1,
                max_turns_per_session=max_turns,
                max_transient_refunds=max_refunds,
                non_terminal_on_failure=True,
                is_alt_worker=True,
            )
        },
    )
    return sock, relay, budget


def _post_alt(sock: Path, headers: dict[str, str]):
    conn = UnixHTTPConnection(sock, timeout=5)
    try:
        req = {
            "model": "claude-opus-5-5",
            "max_tokens": 128,
            "stream": True,
            "messages": [{"role": "user", "content": "audit"}],
        }
        conn.request(
            "POST",
            "/v1/messages",
            json.dumps(req).encode("utf-8"),
            {"Content-Type": "application/json", "X-RSI-Caller-Role": "director", **headers},
        )
        r = conn.getresponse()
        return r.status, r.read()
    finally:
        conn.close()


def test_bug3b_alt_worker_call_cap_counts_per_session_with_turn_valve_and_persistence(tmp_path):
    """Multi-turn tool use inside one alt-worker session counts as 1 call, bounded by max_turns_per_session."""
    sse = _anthropic_sse("claude-opus-5-5")

    class _OkResp:
        status = 200
        def __init__(self):
            self._sent = False
        def getheader(self, name, default=None):
            return "text/event-stream" if name.lower() == "content-type" else default
        def read1(self, n=-1):
            if self._sent:
                return b""
            self._sent = True
            return sse
        def read(self, n=-1):
            return self.read1(n)
        def isclosed(self):
            return self._sent
        def __enter__(self):
            return self
        def __exit__(self, *a):
            pass

    class _OkTx:
        key = "sk-test-opus"
        def request(self, endpoint, body, session, timeout):
            return SimpleNamespace(close=lambda: None), _OkResp()

    state_path = tmp_path / "alt-worker-state.json"
    sock1, relay1, budget1 = _make_alt_relay(tmp_path, "s1", state_path=state_path, tx=_OkTx(), max_calls=2, max_turns=4)
    with serve(relay1):
        # Session 1 does 4 consecutive tool-use LLM turns -> all 200, only 1 call charged!
        for turn in range(1, 5):
            st, body = _post_alt(sock1, {"X-RSI-Alt-Session-Id": "sub-aaa:r1"})
            assert st == 200 and b"message_stop" in body
            assert relay1.route_call_counts()["claude-opus-5-5"] == 1
            assert relay1.route_session_turns()["claude-opus-5-5"]["sub-aaa:r1"] == turn

        # Turn 5 of session 1 hits per-session safety valve (non-terminal 429)
        st5, b5 = _post_alt(sock1, {"X-RSI-Alt-Session-Id": "sub-aaa:r1"})
        assert st5 == 429 and b"alt_worker_session_turn_cap_reached" in b5
        assert budget1.status()["terminal"] is None

        # Session 2 starts -> calls becomes 2 (at max_calls=2), and turn 2 of session 2 STILL succeeds!
        st_s2_1, _ = _post_alt(sock1, {"X-RSI-Alt-Session-Id": "sub-bbb:r1"})
        assert st_s2_1 == 200
        assert relay1.route_call_counts()["claude-opus-5-5"] == 2
        st_s2_2, _ = _post_alt(sock1, {"X-RSI-Alt-Session-Id": "sub-bbb:r1"})
        assert st_s2_2 == 200
        assert relay1.route_call_counts()["claude-opus-5-5"] == 2
        assert relay1.route_session_turns()["claude-opus-5-5"]["sub-bbb:r1"] == 2

        # New session 3 OR follow-up round 2 on sub-bbb hits max_calls_per_run=2!
        st_s3, b_s3 = _post_alt(sock1, {"X-RSI-Alt-Session-Id": "sub-ccc:r1"})
        assert st_s3 == 429 and b"alt_worker_call_cap_reached" in b_s3
        st_r2, b_r2 = _post_alt(sock1, {"X-RSI-Alt-Session-Id": "sub-bbb:r2"})
        assert st_r2 == 429 and b"alt_worker_call_cap_reached" in b_r2
        assert budget1.status()["terminal"] is None

    # Simulated Host restart reading persisted alt-worker-state.json
    sock2, relay2, budget2 = _make_alt_relay(tmp_path, "s2", state_path=state_path, tx=_OkTx(), max_calls=2, max_turns=4)
    assert relay2.route_call_counts()["claude-opus-5-5"] == 2
    assert relay2.route_session_turns()["claude-opus-5-5"] == {"sub-aaa:r1": 4, "sub-bbb:r1": 2}
    with serve(relay2):
        # New session still rejected across restart
        st_new, b_new = _post_alt(sock2, {"X-RSI-Alt-Session-Id": "sub-ddd:r1"})
        assert st_new == 429 and b"alt_worker_call_cap_reached" in b_new
        # Existing sub-bbb:r1 can complete turns 3 and 4, then hits turn cap at turn 5
        assert _post_alt(sock2, {"X-RSI-Alt-Session-Id": "sub-bbb:r1"})[0] == 200
        assert _post_alt(sock2, {"X-RSI-Alt-Session-Id": "sub-bbb:r1"})[0] == 200
        st_cap, b_cap = _post_alt(sock2, {"X-RSI-Alt-Session-Id": "sub-bbb:r1"})
        assert st_cap == 429 and b"alt_worker_session_turn_cap_reached" in b_cap
        assert budget2.status()["terminal"] is None


def test_bug3b_alt_worker_fallback_without_session_header_and_transient_refund(tmp_path):
    """Missing/invalid session header falls back to per-attempt counting; pre-first-packet refunds keep counts exact."""
    sse = _anthropic_sse("claude-opus-5-5")
    outcomes = ["drop", "ok", "drop", "ok"]
    idx = [0]

    class _Resp:
        status = 200
        def __init__(self, mode):
            self._mode = mode
            self._sent = False
        def getheader(self, name, default=None):
            return "text/event-stream" if name.lower() == "content-type" else default
        def read1(self, n=-1):
            if self._sent:
                return b""
            self._sent = True
            return b"" if self._mode == "drop" else sse
        def read(self, n=-1):
            return self.read1(n)
        def isclosed(self):
            return self._sent
        def __enter__(self):
            return self
        def __exit__(self, *a):
            pass

    class _FlakyTx:
        key = "sk-test-opus"
        def request(self, endpoint, body, session, timeout):
            mode = outcomes[min(idx[0], len(outcomes) - 1)]
            idx[0] += 1
            return SimpleNamespace(close=lambda: None), _Resp(mode)

    state_path = tmp_path / "alt-refund-state.json"
    sock, relay, _ = _make_alt_relay(
        tmp_path, "rf", state_path=state_path, tx=_FlakyTx(), max_calls=2, max_turns=4, retries=1, max_refunds=2
    )
    with serve(relay):
        # Turn 1 drops before first packet -> refunded (call & turn), retry succeeds -> calls=1, turns=1
        st1, _ = _post_alt(sock, {"X-RSI-Alt-Session-Id": "sub-rf:r1"})
        assert st1 == 200
        assert relay.route_call_counts()["claude-opus-5-5"] == 1
        assert relay.route_session_turns()["claude-opus-5-5"]["sub-rf:r1"] == 1
        assert relay.route_transient_refund_counts()["claude-opus-5-5"] == 1

        # Turn 2 drops before first packet -> refunds turn only (call stays 1), retry succeeds -> calls=1, turns=2
        st2, _ = _post_alt(sock, {"X-RSI-Alt-Session-Id": "sub-rf:r1"})
        assert st2 == 200
        assert relay.route_call_counts()["claude-opus-5-5"] == 1
        assert relay.route_session_turns()["claude-opus-5-5"]["sub-rf:r1"] == 2
        assert relay.route_transient_refund_counts()["claude-opus-5-5"] == 2

        # Fallback: request WITHOUT X-RSI-Alt-Session-Id charges call 2; next request hits cap!
        st3, _ = _post_alt(sock, {})
        assert st3 == 200
        assert relay.route_call_counts()["claude-opus-5-5"] == 2
        st4, b4 = _post_alt(sock, {"X-RSI-Alt-Session-Id": "bad header with spaces!"})
        assert st4 == 429 and b"alt_worker_call_cap_reached" in b4


def test_bug3b_async_subagent_ts_and_profile_contract(tmp_path):
    """async-subagent.ts injects X-RSI-Alt-Session-Id for director-only jobs & profile accepts max_turns_per_session."""
    sub_ts = (REPO / "integrations/gen2_thin/pi_extensions/async-subagent.ts").read_text(encoding="utf-8")
    assert 'delete prevHeaders["X-RSI-Alt-Session-Id"]' in sub_ts
    assert 'prevHeaders["X-RSI-Alt-Session-Id"] = `${job.jobId}:r${job.round}`' in sub_ts
    assert "alt_worker_session_turn_cap_reached" in sub_ts

    # Verify profile.py supports default and custom alt_worker.max_turns_per_session
    assert DEFAULT_ALT_WORKER_MAX_TURNS_PER_SESSION == 20
    dev_dir = tmp_path / "dev"
    dev_dir.mkdir()
    sp = tmp_path / "startpoint"
    sp.mkdir()
    contract_p = tmp_path / "contract.json"
    contract_p.write_text("{}", encoding="utf-8")
    rules_p = tmp_path / "rules.md"
    rules_p.write_text("# rules\n", encoding="utf-8")
    pfile = tmp_path / "profile.json"
    doc = {
        "schema_version": "gen2-profile/v1",
        "line": "kaggle-live",
        "target": {
            "competition_or_board": "demo-comp",
            "mode": "live",
            "contract_path": str(contract_p),
            "rules_path": str(rules_p),
            "dev_dir": str(dev_dir),
            "truth_path": str(tmp_path / "truth.csv"),
        },
        "startpoint": {"mode": "greenfield", "startpoint_path": str(sp)},
        "resources": {"worker": "local", "gpu_enabled": False},
        "timing_budget": {"seconds": 600, "seal_buffer": 60},
        "model_routing": {"auth_mode": "subscription", "model": "gpt-6.2-astra"},
        "alt_worker": {"enabled": True, "model": "claude-opus-5-5", "max_calls_per_run": 3, "max_turns_per_session": 12},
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
    pfile.write_text(json.dumps(doc), encoding="utf-8")
    loaded = load_profile(pfile)
    assert loaded["alt_worker"]["max_turns_per_session"] == 12
    # Out-of-range max_turns_per_session rejected
    doc["alt_worker"]["max_turns_per_session"] = 0
    pfile.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="max_turns_per_session"):
        load_profile(pfile)


# ==============================================================================
# Bug 4: kaggle_account.py single-subdir companion dataset layout manifest
# ==============================================================================


def _install_fake_kaggle(monkeypatch, fake_api):
    if RESEARCH_HOST.is_dir():
        monkeypatch.syspath_prepend(str(RESEARCH_HOST / "src"))
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=fake_api))


def test_bug4_single_subdir_dataset_adds_layout_manifest_in_isolated_temp_dir(tmp_path, monkeypatch):
    """Single-subdir dataset gets _rsi_layout_manifest.json in a temp dir without mutating source dir."""
    ds_dir = tmp_path / "companion-assets"
    (ds_dir / "weights" / "fold0").mkdir(parents=True)
    (ds_dir / "dataset-metadata.json").write_text(
        json.dumps({"id": "lilac1996/gen2-demo-assets", "title": "demo"}),
        encoding="utf-8",
    )
    payload_bytes = b"binary-model-weights-v1"
    (ds_dir / "weights" / "fold0" / "model.bin").write_bytes(payload_bytes)

    observed: dict = {}

    def fake_create_new(folder, **kwargs):
        p = Path(folder)
        observed["upload_dir"] = folder
        observed["dir_mode"] = kwargs.get("dir_mode")
        observed["children"] = sorted(c.name for c in p.iterdir())
        manifest_path = p / "_rsi_layout_manifest.json"
        observed["manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
        observed["nested_bytes"] = (p / "weights" / "fold0" / "model.bin").read_bytes()
        observed["meta_exists"] = (p / "dataset-metadata.json").is_file()
        return SimpleNamespace(error="", id=9001)

    fake_api = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: "lilac1996",
        dataset_create_new=fake_create_new,
    )
    _install_fake_kaggle(monkeypatch, fake_api)

    res = kaggle_account._sdk(
        "create_dataset",
        {
            "account": "lilac1996",
            "competition": "demo-comp",
            "dataset_dir": str(ds_dir),
            "dataset_ref": "lilac1996/gen2-demo-assets",
        },
    )
    assert res == {"created": True, "dataset_id": 9001}
    assert observed["upload_dir"] != str(ds_dir)
    assert observed["dir_mode"] == "zip"
    assert observed["children"] == ["_rsi_layout_manifest.json", "dataset-metadata.json", "weights"]
    assert observed["manifest"]["top_level_dirs"] == ["weights"]
    assert observed["nested_bytes"] == payload_bytes
    assert observed["meta_exists"] is True

    # Isolated staging dir was cleaned up AND original frozen source dir is untouched!
    assert not Path(observed["upload_dir"]).exists()
    assert not (ds_dir / "_rsi_layout_manifest.json").exists()
    assert sorted(c.name for c in ds_dir.iterdir()) == ["dataset-metadata.json", "weights"]
    assert (ds_dir / "weights" / "fold0" / "model.bin").read_bytes() == payload_bytes


def test_bug4_multi_entry_root_file_and_existing_manifest_untouched(tmp_path, monkeypatch):
    """Datasets with root files, 2+ subdirs, or an existing manifest pass through untouched."""
    cases = []

    # Case A: single subdir + root regular file
    d_root_file = tmp_path / "has-root-file"
    (d_root_file / "weights").mkdir(parents=True)
    (d_root_file / "dataset-metadata.json").write_text("{}", encoding="utf-8")
    (d_root_file / "config.json").write_text('{"k":1}', encoding="utf-8")
    cases.append(("root_file", d_root_file, None))

    # Case B: two subdirs
    d_two_dirs = tmp_path / "two-dirs"
    (d_two_dirs / "weights").mkdir(parents=True)
    (d_two_dirs / "tokenizer").mkdir(parents=True)
    (d_two_dirs / "dataset-metadata.json").write_text("{}", encoding="utf-8")
    cases.append(("two_dirs", d_two_dirs, None))

    # Case C: existing custom _rsi_layout_manifest.json alongside single subdir
    d_existing = tmp_path / "existing-manifest"
    (d_existing / "weights").mkdir(parents=True)
    (d_existing / "dataset-metadata.json").write_text("{}", encoding="utf-8")
    custom_manifest = '{"custom": true}\n'
    (d_existing / "_rsi_layout_manifest.json").write_text(custom_manifest, encoding="utf-8")
    cases.append(("existing_manifest", d_existing, custom_manifest))

    for label, ds_dir, expected_manifest in cases:
        seen_folder = []

        def fake_create_new(folder, **kwargs):
            seen_folder.append(folder)
            return SimpleNamespace(error="")

        fake_api = SimpleNamespace(
            CONFIG_NAME_USER="username",
            get_config_value=lambda _k: "lilac1996",
            dataset_create_new=fake_create_new,
        )
        _install_fake_kaggle(monkeypatch, fake_api)

        res = kaggle_account._sdk(
            "create_dataset",
            {
                "account": "lilac1996",
                "competition": "demo-comp",
                "dataset_dir": str(ds_dir),
                "dataset_ref": f"lilac1996/gen2-{label}",
            },
        )
        assert res == {"created": True}, label
        assert seen_folder == [str(ds_dir)], f"{label} should upload directly without restaging"
        if expected_manifest is None:
            assert not (ds_dir / "_rsi_layout_manifest.json").exists(), label
        else:
            assert (ds_dir / "_rsi_layout_manifest.json").read_text(encoding="utf-8") == expected_manifest


# ==============================================================================
# Step 1C Codex Review Closures (P1-01..P1-05, P2-01..P2-04)
# ==============================================================================


def test_codex_p1_01_second_disconnect_during_post_rebuild_stop_uses_remaining_budget(tmp_path):
    """P1-01 repro 1: If SSH drops AGAIN during post-rebuild stop(), consume remaining rebuild budget and recover."""
    ledger = GpuLedger(tmp_path / "gpu-sched.json")
    host_box = {}
    state = {"alive": True, "ssh_ok": True, "rebuild_calls": 0, "stop_calls": 0}

    class _DoubleBlipTunnel:
        socket_names = ("host.sock", "model.sock")

        def __call__(self):
            return state["alive"]

        def rebuild(self):
            state["rebuild_calls"] += 1
            if state["rebuild_calls"] == 1:
                # First rebuild brings tunnel back briefly, then SSH drops again during stop()
                state["alive"] = True
                state["ssh_ok"] = False
                return Path("/tmp/gen2-box.REC1")
            # Second rebuild restores SSH cleanly
            state["alive"] = True
            state["ssh_ok"] = True
            return Path("/tmp/gen2-box.REC2")

    def first_blip():
        state["alive"] = False
        state["ssh_ok"] = False

    def finish():
        host_box["host"].request_finish("done after double blip")

    runner, host, docker, run_dir, private, t0 = _make_runner(
        tmp_path,
        [{"rc": 0, "on_run": first_blip}, {"rc": 0, "on_run": finish}],
        ssh=("ssh", "gpu52"),
        sockets=Path("/tmp/gen2-box.INIT"),
        tunnel_up=_DoubleBlipTunnel(),
        tunnel_rebuild_limit=3,
    )
    host_box["host"] = host
    runner._tunnel_rebuild_retry_delays = (0.0, 0.0)
    runner.args.gpu = True
    runner.ledger = ledger
    runner.gpu_contract = GpuContract(min_free_gib=10.0)
    docker.gpu_inventory = lambda: {0: Card(0, "GPU-5200", "NVIDIA RTX 4090", 24576, 24000, 0)}
    docker.stop = lambda cid: (
        state.__setitem__("stop_calls", state["stop_calls"] + 1)
        or ("removed" if state["ssh_ok"] else "unknown")
    )
    docker.inspect = lambda cid: "removed" if state["ssh_ok"] else "unknown"
    runner._remote_sockets_healthy = lambda timeout=None: (True, "ok") if state["ssh_ok"] else (False, "ssh_255")

    runner.run(t0)

    assert state["rebuild_calls"] == 2
    assert state["stop_calls"] >= 3  # fail #1 -> rebuild #1 -> fail #2 -> rebuild #2 -> ok
    final = read_object(private / "RUN.json", "run state")
    assert final["research_stop"] == "agent_finished"
    assert final["tunnel_rebuilds"] == 2
    assert final["box_stopped"] is True
    assert final.get("last_error") is None
    assert ledger.snapshot()[0] == []


def test_codex_p1_01_remote_attach_ssh_255_recovers_while_healthy_exit_255_crashes(tmp_path):
    """P1-01 repro 2: Remote docker attach rc=255 with unhealthy SSH triggers tunnel recovery; healthy rc=255 stays native_crashed."""
    # Case A: attach returns 255 while reverse tunnel process hasn't exited yet, but SSH probe fails -> recovers!
    host_box = {}
    state = {"ssh_ok": True, "rebuilds": 0}

    class _Tunnel:
        socket_names = ("host.sock", "model.sock")

        def __call__(self):
            return True  # reverse tunnel process hasn't exited yet when attach hits SSH 255

        def rebuild(self):
            state["rebuilds"] += 1
            state["ssh_ok"] = True
            return Path(f"/tmp/gen2-box.SSH255_{state['rebuilds']}")

    runner, host, docker, _, private, t0 = _make_runner(
        tmp_path / "ssh255",
        [
            {"rc": 255, "on_run": lambda: state.__setitem__("ssh_ok", False)},
            {"rc": 0, "on_run": lambda: host_box["host"].request_finish("recovered from ssh 255")},
        ],
        ssh=("ssh", "gpu52"),
        tunnel_up=_Tunnel(),
        tunnel_rebuild_limit=3,
    )
    host_box["host"] = host
    runner._tunnel_rebuild_retry_delays = (0.0, 0.0)
    docker.stop = lambda cid: "removed" if state["ssh_ok"] else "unknown"
    docker.inspect = lambda cid: "removed" if state["ssh_ok"] else "unknown"
    runner._remote_sockets_healthy = lambda timeout=None: (True, "ok") if state["ssh_ok"] else (False, "ssh_255:conn_reset")

    runner.run(t0)

    final = read_object(private / "RUN.json", "run state")
    assert state["rebuilds"] == 1
    assert final["research_stop"] == "agent_finished"
    assert final.get("crashes", 0) == 0

    # Case B: container genuinely exits 255 while SSH & remote sockets are healthy -> counts as native_crashed, 0 rebuilds!
    rebuilds_b = [0]

    class _HealthyTunnel:
        socket_names = ("host.sock", "model.sock")

        def __call__(self):
            return True

        def rebuild(self):
            rebuilds_b[0] += 1
            return Path("/tmp/gen2-box.UNUSED")

    runner_b, host_b, _, _, private_b, t0_b = _make_runner(
        tmp_path / "real255",
        [{"rc": 255}],
        ssh=("ssh", "gpu52"),
        tunnel_up=_HealthyTunnel(),
        tunnel_rebuild_limit=3,
    )
    runner_b.args.crash_limit = 0
    runner_b._remote_sockets_healthy = lambda timeout=None: (True, "ok")
    runner_b.run(t0_b)

    final_b = read_object(private_b / "RUN.json", "run state")
    assert rebuilds_b[0] == 0
    assert final_b["research_stop"] == "native_crashed"


def test_codex_p1_02_resume_policy_compat_missing_max_turns_per_session():
    """P1-02: Legacy LAUNCH_POLICY.json lacking alt_worker.max_turns_per_session resumes when current uses default 20."""
    from integrations.gen2_thin.profile import validate_resume_policy

    for enabled in (False, True):
        frozen = {
            "mode": "live",
            "alt_worker": {
                "enabled": enabled,
                "model": "claude-opus-5-5",
                "max_calls_per_run": 3,
                "max_concurrent_calls": 1,
            },
            "startpoint": {"mode": "warm"},
        }
        current_default = {
            "mode": "live",
            "alt_worker": {
                "enabled": enabled,
                "model": "claude-opus-5-5",
                "max_calls_per_run": 3,
                "max_concurrent_calls": 1,
                "max_turns_per_session": DEFAULT_ALT_WORKER_MAX_TURNS_PER_SESSION,
            },
            "startpoint": {"mode": "resume"},
        }
        # Legacy receipt with missing max_turns_per_session + current default (20) -> allowed!
        validate_resume_policy(frozen, current_default)

        # Explicit non-default override -> still rejected as drift!
        current_override = json.loads(json.dumps(current_default))
        current_override["alt_worker"]["max_turns_per_session"] = 12
        with pytest.raises(ValueError, match="drifted field\\(s\\): alt_worker"):
            validate_resume_policy(frozen, current_override)

        # Changing another alt_worker field -> still rejected!
        current_other = json.loads(json.dumps(current_default))
        current_other["alt_worker"]["max_calls_per_run"] = 5
        with pytest.raises(ValueError, match="drifted field\\(s\\): alt_worker"):
            validate_resume_policy(frozen, current_other)


def test_codex_p1_03_async_subagent_cleans_up_director_models_json():
    """P1-03: async-subagent.ts writes 0o600 models.json and cleans it up on finalize & spawn error."""
    sub_ts = (REPO / "integrations/gen2_thin/pi_extensions/async-subagent.ts").read_text(encoding="utf-8")
    assert "function cleanupDirectorModelsFile(" in sub_ts
    assert 'fs.rmSync(path.join(childAgentDir, "models.json"), { force: true })' in sub_ts
    assert sub_ts.count("cleanupDirectorModelsFile(job, childAgentDir)") >= 2


def test_codex_p1_04_non_alt_worker_route_ignores_alt_session_header(tmp_path):
    """P1-04: A normal capped route (is_alt_worker=False, max_calls_per_run=1) must NEVER honor X-RSI-Alt-Session-Id."""
    sse = _anthropic_sse("claude-opus-5-5")

    class _OkResp:
        status = 200
        def __init__(self):
            self._sent = False
        def getheader(self, name, default=None):
            return "text/event-stream" if name.lower() == "content-type" else default
        def read1(self, n=-1):
            if self._sent:
                return b""
            self._sent = True
            return sse
        def read(self, n=-1):
            return self.read1(n)
        def isclosed(self):
            return self._sent
        def __enter__(self):
            return self
        def __exit__(self, *a):
            pass

    class _OkTx:
        key = "sk-test-normal-capped"
        def request(self, endpoint, body, session, timeout):
            return SimpleNamespace(close=lambda: None), _OkResp()

    primary_doc = {
        "model": "gpt-6.2-astra",
        "context_window": 272000,
        "max_output_tokens": 16384,
        "input_per_million": "0",
        "output_per_million": "0",
    }
    capped_pricing = Pricing(
        model="claude-opus-5-5",
        context_window=1000000,
        max_output_tokens=16384,
        input_per_million="0",
        output_per_million="0",
        accepted_models=("claude-opus-5-5",),
    )
    budget = RequestBudget(
        tmp_path / "b_p104.sqlite",
        "p104-run",
        time.time() + 600,
        account="main",
        max_cost_usd="0",
        account_max_cost_usd="0",
        max_requests=20,
        max_in_flight=4,
        account_max_in_flight=4,
        pricing=primary_doc,
        subagent_account="sub-gw",
        subagent_account_max_cost_usd="0",
    )
    sock = tmp_path / "m_p104.sock"
    relay = ModelRelay(
        sock,
        _OkTx(),
        tmp_path / "r_p104.jsonl",
        budget=budget,
        endpoint="/v1/responses",
        retries=0,
        model_gateways={
            "claude-opus-5-5": ModelGatewayRoute(
                transport=_OkTx(),
                pricing=capped_pricing,
                account="sub-gw",
                endpoint="/v1/messages",
                max_calls_per_run=1,
                is_alt_worker=False,
            )
        },
    )
    with serve(relay):
        st1, _ = _post_alt(sock, {"X-RSI-Alt-Session-Id": "forged-session:r1"})
        assert st1 == 200
        assert relay.route_call_counts()["claude-opus-5-5"] == 1
        assert relay.route_session_turns() == {}
        # Second request with SAME X-RSI-Alt-Session-Id MUST be blocked by max_calls_per_run=1!
        st2, b2 = _post_alt(sock, {"X-RSI-Alt-Session-Id": "forged-session:r1"})
        assert st2 == 429 and b"alt_worker_call_cap_reached" in b2


def test_codex_p1_05_and_p2_04_kaggle_ignore_patterns_and_parent_timeout_cleanup(tmp_path, monkeypatch):
    """P1-05: Ignored dirs/files (.cache/, .git/, cover image) still trigger layout manifest; P2-04: parent cleans staging dir on TimeoutExpired."""
    import subprocess
    from integrations.gen2_ops.kaggle_account import KaggleProcess
    from integrations.gen2_ops.kaggle_bridge import PlatformUnavailable

    ds_dir = tmp_path / "assets-with-cache"
    (ds_dir / "models").mkdir(parents=True)
    (ds_dir / "models" / "w.bin").write_bytes(b"weights")
    (ds_dir / ".cache").mkdir()
    (ds_dir / ".cache" / "junk.tmp").write_text("x", encoding="utf-8")
    (ds_dir / ".git").mkdir()
    (ds_dir / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (ds_dir / "dataset-cover-image.png").write_bytes(b"\x89PNG")
    (ds_dir / "dataset-metadata.json").write_text('{"id":"u/ds","title":"t"}', encoding="utf-8")

    # P1-05: _single_top_level_subdir ignores .cache/, .git/, dataset-cover-image.png -> detects 'models'
    assert kaggle_account._single_top_level_subdir(ds_dir) == "models"

    # P2-04: Parent KaggleProcess._invoke stages BEFORE runner() and deletes staging dir even on TimeoutExpired!
    token_file = tmp_path / "u.token"
    token_file.write_text("KGAT_dummy_12345\n", encoding="utf-8")
    token_file.chmod(0o600)
    accts_file = tmp_path / "accounts.json"
    accts_file.write_text(json.dumps({"accounts": {"u": {"token_file": str(token_file)}}}), encoding="utf-8")
    accts_file.chmod(0o600)
    monkeypatch.setattr(kaggle_account, "gpu16_only", lambda: None)

    captured_stage_dir: list[Path] = []

    def timeout_runner(cmd, **kwargs):
        payload = json.loads(kwargs["input"])
        staged = Path(payload["dataset_dir"])
        captured_stage_dir.append(staged)
        assert staged != ds_dir
        assert (staged / "_rsi_layout_manifest.json").is_file()
        assert (staged / "models" / "w.bin").read_bytes() == b"weights"
        raise subprocess.TimeoutExpired(cmd, timeout=5)

    proc = KaggleProcess(
        python=Path(sys.executable),
        research_host=RESEARCH_HOST,
        accounts_file=accts_file,
        outbox=tmp_path / "outbox",
        runner=timeout_runner,
    )
    with pytest.raises(PlatformUnavailable, match="kaggle_subprocess_timeout:create_dataset"):
        proc.call("create_dataset", {"account": "u", "competition": "c", "dataset_dir": str(ds_dir)})

    assert len(captured_stage_dir) == 1
    assert not captured_stage_dir[0].exists()  # cleaned up by parent even after TimeoutExpired!
    assert not (ds_dir / "_rsi_layout_manifest.json").exists()  # source dir untouched!


def test_codex_p2_01_and_p2_02_non_retryable_429_header_and_refund_classification(tmp_path):
    """P2-01: Permanent 429 caps emit X-Should-Retry: false; P2-02: 503 refunds last turn while permanent SSE error does not."""
    sse_ok = _anthropic_sse("claude-opus-5-5")
    perm_sse = (
        b'event: error\n'
        b'data: {"type":"error","error":{"type":"invalid_request_error","message":"bad tool schema"}}\n\n'
    )
    script = [
        ("http", 503, b"service unavailable"),
        ("sse", 200, sse_ok),
        ("sse", 200, perm_sse),
    ]
    pos = [0]

    class _Resp:
        def __init__(self, kind, status, buf):
            self._kind = kind
            self.status = status
            self._buf = buf
            self._sent = False
        def getheader(self, name, default=None):
            if name.lower() == "content-type":
                return "text/event-stream" if self._kind == "sse" else "text/plain"
            return default
        def read1(self, n=-1):
            if self._sent:
                return b""
            self._sent = True
            return self._buf
        def read(self, n=-1):
            return self.read1(n)
        def isclosed(self):
            return self._sent
        def __enter__(self):
            return self
        def __exit__(self, *a):
            pass

    class _ScriptTx:
        key = "sk-test-p202"
        def request(self, endpoint, body, session, timeout):
            kind, status, buf = script[min(pos[0], len(script) - 1)]
            pos[0] += 1
            return SimpleNamespace(close=lambda: None), _Resp(kind, status, buf)

    def _post_with_headers(sock: Path, headers: dict[str, str]):
        conn = UnixHTTPConnection(sock, timeout=5)
        try:
            req = {
                "model": "claude-opus-5-5",
                "max_tokens": 128,
                "stream": True,
                "messages": [{"role": "user", "content": "check"}],
            }
            conn.request(
                "POST",
                "/v1/messages",
                json.dumps(req).encode("utf-8"),
                {"Content-Type": "application/json", "X-RSI-Caller-Role": "director", **headers},
            )
            r = conn.getresponse()
            return r.status, dict(r.getheaders()), r.read()
        finally:
            conn.close()

    state_path = tmp_path / "p202-state.json"
    # max_calls=1, max_turns=2:
    # - Turn 1: HTTP 503 (refunded!) -> internal retry gets 200 OK -> calls=1, turns=1, refunds=1
    # - Turn 2: HTTP 200 permanent SSE invalid_request_error -> NOT refunded, NOT retried -> calls=1, turns=2, refunds=1
    # - Turn 3: hits max_turns=2 -> 429 alt_worker_session_turn_cap_reached WITH X-Should-Retry: false!
    # - Session 2: hits max_calls=1 -> 429 alt_worker_call_cap_reached WITH X-Should-Retry: false!
    sock, relay, budget = _make_alt_relay(
        tmp_path, "p202", state_path=state_path, tx=_ScriptTx(), max_calls=1, max_turns=2, retries=1, max_refunds=2
    )
    with serve(relay):
        st1, _, b1 = _post_with_headers(sock, {"X-RSI-Alt-Session-Id": "sub-p2:r1"})
        assert st1 == 200 and b"message_stop" in b1
        assert pos[0] == 2
        assert relay.route_call_counts()["claude-opus-5-5"] == 1
        assert relay.route_session_turns()["claude-opus-5-5"]["sub-p2:r1"] == 1
        assert relay.route_transient_refund_counts()["claude-opus-5-5"] == 1

        st2, _, _ = _post_with_headers(sock, {"X-RSI-Alt-Session-Id": "sub-p2:r1"})
        assert st2 == 503
        assert pos[0] == 3  # permanent SSE invalid_request_error was NOT retried!
        assert relay.route_session_turns()["claude-opus-5-5"]["sub-p2:r1"] == 2  # NOT refunded!
        assert relay.route_transient_refund_counts()["claude-opus-5-5"] == 1

        st3, hdrs3, b3 = _post_with_headers(sock, {"X-RSI-Alt-Session-Id": "sub-p2:r1"})
        assert st3 == 429 and b"alt_worker_session_turn_cap_reached" in b3
        assert {k.lower(): v for k, v in hdrs3.items()}.get("x-should-retry") == "false"

        st4, hdrs4, b4 = _post_with_headers(sock, {"X-RSI-Alt-Session-Id": "sub-p2-other:r1"})
        assert st4 == 429 and b"alt_worker_call_cap_reached" in b4
        assert {k.lower(): v for k, v in hdrs4.items()}.get("x-should-retry") == "false"
        assert budget.status()["terminal"] is None


def test_codex_p2_03_progress_deliverable_priority_and_board_adapter_explicit_none(tmp_path):
    """P2-03: ProgressTracker prefers deliverable scored rows; board_adapter honors explicit LIVE_STATUS dev_champion=None."""
    from integrations.gen2_thin.board_adapter import parse_gen2_run

    run_dir = tmp_path / "run"
    priv_dir = tmp_path / "priv"
    run_dir.mkdir()
    priv_dir.mkdir()

    # 1. ProgressTracker: undeliverable 0.95 does not block deliverable 0.90 from becoming best, and later undeliverable 0.98 does not poison _best_score
    tracker = ProgressTracker(run_dir, priv_dir, started_at=time.time(), direction=1)
    tracker.poll(
        {"remaining_sec": 1000, "phase": "research", "dev_champion": None},
        eval_rows=[
            {"id": "e-nodeliv-95", "state": "scored", "dev_score": 0.95, "delivery": {"delivery_ready": False}},
            {"id": "e-deliv-90", "state": "scored", "dev_score": 0.90, "delivery": {"delivery_ready": True}},
            {"id": "e-nodeliv-98", "state": "scored", "dev_score": 0.98, "delivery": {"delivery_ready": False}},
            {"id": "e-deliv-92", "state": "scored", "dev_score": 0.92, "delivery": {"delivery_ready": True}},
        ],
    )
    assert tracker._best_score == pytest.approx(0.92)
    assert tracker._best_deliverable is True
    log_text = (run_dir / "LIVE_PROGRESS.log").read_text(encoding="utf-8")
    assert "e-deliv-92 state=scored dev=0.92 delta=+0.02 (NEW BEST)" in log_text
    assert "e-nodeliv-98 state=scored dev=0.98 delta=+0.08" in log_text
    assert "e-nodeliv-98 state=scored dev=0.98 delta=+0.08 (NEW BEST)" not in log_text

    # 2. board_adapter: explicit LIVE_STATUS dev_champion=None must NOT fall back to stale BOARD_SUMMARY dev_champion
    (run_dir / "BOARD_SUMMARY.json").write_text(
        json.dumps({"run_id": "demo", "phase": "research", "dev_champion": {"id": "e-stale-err", "dev_score": 0.99}}),
        encoding="utf-8",
    )
    (run_dir / "LIVE_STATUS.json").write_text(
        json.dumps({"run_id": "demo", "phase": "research", "dev_champion": None}),
        encoding="utf-8",
    )
    parsed = parse_gen2_run(run_dir)
    assert parsed["best_local_score"] is None
    assert parsed["best_local_candidate_id"] is None

    # When LIVE_STATUS omits dev_champion key entirely, still falls back to BOARD_SUMMARY
    (run_dir / "LIVE_STATUS.json").write_text(
        json.dumps({"run_id": "demo", "phase": "research"}),
        encoding="utf-8",
    )
    parsed_fallback = parse_gen2_run(run_dir)
    assert parsed_fallback["best_local_score"] == 0.99
    assert parsed_fallback["best_local_candidate_id"] == "e-stale-err"

