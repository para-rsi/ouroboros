"""Unit tests for gen2_thin v0.1.1 early_finish contract, paired finish_anchor, OPENING decoupling, and V6 traceability."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_ops._host import read_object, write_object
from integrations.gen2_thin import __version__ as GEN2_THIN_VERSION
from integrations.gen2_thin.cli import call as rpc_call
from integrations.gen2_thin.executor import (
    ASYNC_RUNTIME_EXTENSION,
    DEFAULT_RUNTIME_EXTENSIONS,
    Pi,
    opening,
    pi_extensions_sha256,
)
from integrations.gen2_thin.model_relay import UnixHTTPConnection, serve
from integrations.gen2_thin.platform import Submissions
from integrations.gen2_thin.runner import Runner
from integrations.gen2_thin.service import EARLY_FINISH_MODES, Host, HostSocket
from integrations.gen2_thin.traffic import format_probe_delivery
from scripts.gen2_run import budget_route, frozen_policy, parse_and_validate_args

V010_ASYNC_RUNTIME_SHA256 = "779560536c250fd3efa20fe1d30c784daadfbf06306d9acb63963958e8900002"


def _unix_http(sock_path: Path, method: str, target: str, body: dict | None = None) -> tuple[int, dict]:
    conn = UnixHTTPConnection(sock_path, timeout=10)
    try:
        headers = {}
        raw = b""
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(raw))
        conn.request(method, target, body=raw if body is not None else None, headers=headers)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read().decode("utf-8"))
    finally:
        conn.close()


class _FakeProc:
    def __init__(self, rc=0):
        self._rc = rc

    def poll(self):
        return self._rc

    def wait(self, timeout=None):
        return self._rc

    def terminate(self):
        pass


class _FakeDocker:
    def __init__(self, run_dir: Path, session_id: str, turns: list[dict]):
        self.run_dir = run_dir
        self.session_id = session_id
        self.turns = list(turns)
        self.commands: list[list[str]] = []
        self.image = "gen2-dev:full"
        self.image_profile = "full"
        self.cuda_source = Path("/usr/local/cuda-12.9")
        self._turn_idx = 0

    def worker_user(self):
        return 1005, 1005

    def resolve_python_env(self):
        return Path("/mnt/zt/local/runtimes/ml-py311-full")

    def resolve_cuda_source(self):
        return self.cuda_source

    def stage_scratch(self, run_id):
        p = self.run_dir / "scratch"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def active_jobs(self, container):
        return []

    def create(self, name, command, **kwargs):
        self.commands.append(list(command))
        return "b" * 64

    def attach(self, container, log):
        turn = self.turns[self._turn_idx]
        self._turn_idx += 1
        sessions_dir = self.run_dir / "work/.pi/sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True)
        session_file = sessions_dir / f"2026-12-07T06-00-00-000Z_{self.session_id}.jsonl"
        with session_file.open("a", encoding="utf-8") as sf:
            sf.write(json.dumps({"type": "turn", "turn": self._turn_idx}) + "\n")
        events = []
        for i in range(turn.get("tool_calls", 0)):
            events.append({"type": "tool_execution_start", "toolName": "bash", "args": {"command": f"echo {i}"}})
            events.append({
                "type": "tool_execution_end",
                "toolName": "bash",
                "isError": False,
                "result": {"content": [{"type": "text", "text": "ok"}]},
            })
        events.append({
            "type": "message_end",
            "message": {
                "role": "assistant",
                "stopReason": "stop",
                "content": [{"type": "text", "text": turn.get("text", f"Turn {self._turn_idx}")}],
            },
        })
        for ev in events:
            log.write((json.dumps(ev) + "\n").encode("utf-8"))
        log.flush()
        if hook := turn.get("on_run"):
            hook()
        return _FakeProc(rc=turn.get("rc", 0))

    def stop(self, container):
        return "not_running"

    def remove(self, container):
        pass


class _FakeEvals:
    def __init__(self, rows: list[dict], *, events: dict | None = None):
        self._rows = list(rows)
        self.events = dict(events or {})
        self.intake_stopped = False
        self.closed = False

    def rows(self):
        return list(self._rows)

    def stop_intake(self):
        self.intake_stopped = True

    def close(self):
        self.closed = True


def _make_runner_env(
    tmp_path: Path,
    turns: list[dict],
    *,
    early_finish: str = "allow",
    remaining_sec: float = 2400.0,
    budget=None,
    tunnel_up=None,
    eval_events: dict | None = None,
    extensions: tuple[str, ...] = DEFAULT_RUNTIME_EXTENSIONS,
):
    run_dir = tmp_path / f"run-{early_finish}"
    private = tmp_path / f"private-{early_finish}"
    (run_dir / "work").mkdir(parents=True)
    (private / "host").mkdir(parents=True)
    session_id = "22222222-3333-4444-5555-666666666666"
    now = time.time()
    deadline = now + remaining_sec
    evals = _FakeEvals(
        [
            {
                "id": "e-cand1",
                "state": "scored",
                "dev_score": 0.9412,
                "proxy_score": None,
                "delivery": format_probe_delivery({"probe_ok": True, "queue_prefix_invariant": True, "blackout_rows_checked": 10}),
                "identity": {"sha256": "deadbeef1234", "entry": "replay.py"},
            }
        ],
        events=eval_events,
    )
    sub = Submissions(private, evals, deadline, deadline + 600, fixture=True)
    assets = SimpleNamespace(search=lambda q: {}, mounts=lambda: {})
    t0 = {"id": "t0", "identity": {"sha256": "t0"}}
    write_object(private / "RUN.json", {
        "run_id": run_dir.name,
        "run_path": str(run_dir),
        "host": "gpu52",
        "image_id": "sha256:abc",
        "session_id": session_id,
        "research_end": deadline,
        "submission_end": deadline + 600,
        "direction": 1,
        "box_stopped": True,
        "phase": "starting",
        "t0": t0,
    })
    host = Host(
        run_dir, private, evals, sub, assets, deadline, 1,
        live=False, budget=budget, submission_end=deadline + 600,
        early_finish=early_finish,
    )
    docker = _FakeDocker(run_dir, session_id, turns)
    pi = Pi("gpt-6-luna", "openai-responses", 200000, 16000, False, extensions=extensions)
    args = SimpleNamespace(
        gpu=False, owner_pid=12345, gpu_index=None, gpu_indices=None, gpus=1,
        limits=None, crash_limit=2, final_slots=1, early_finish=early_finish,
    )
    runner = Runner(host, docker, "traffic", pi, tmp_path / "socks", tunnel_up or (lambda: True), args, {})
    return runner, host, evals, docker, run_dir, private, t0


def test_cli_early_finish_flag_defaults_to_allow_and_policy_compat(tmp_path):
    assert EARLY_FINISH_MODES == ("allow", "deny")
    _, args_default = parse_and_validate_args([])
    assert args_default.early_finish == "allow"

    _, args_deny = parse_and_validate_args(["--early-finish", "deny"])
    assert args_deny.early_finish == "deny"

    with pytest.raises(SystemExit):
        parse_and_validate_args(["--early-finish", "invalid"])

    priv_allow = tmp_path / "priv-allow"
    priv_allow.mkdir()
    pol_allow = frozen_policy(args_default, priv_allow, resume=False, resolved_vision=False)
    assert "early_finish" not in pol_allow

    priv_deny = tmp_path / "priv-deny"
    priv_deny.mkdir()
    pol_deny = frozen_policy(args_deny, priv_deny, resume=False, resolved_vision=False)
    assert pol_deny["early_finish"] == "deny"

    with pytest.raises(ValueError, match="resume policy differs"):
        frozen_policy(args_default, priv_deny, resume=True, resolved_vision=False)


def test_default_allow_preserves_short_smoke_and_offline_behavior(tmp_path):
    host_box = {}
    turns = [
        {
            "tool_calls": 1,
            "text": "Short offline smoke finished.",
            "on_run": lambda: host_box["host"].request_finish("short smoke done"),
        },
    ]
    runner, host, _, docker, run_dir, private, t0 = _make_runner_env(
        tmp_path, turns, early_finish="allow", remaining_sec=600.0,
    )
    host_box["host"] = host

    runner.run(t0)

    assert len(docker.commands) == 1
    assert host.finish_requested is True
    assert host.finish_denied_count == 0
    assert not (run_dir / "FINISH_ANCHOR.json").exists()
    state = read_object(private / "RUN.json", "run state")
    assert state["research_stop"] == "agent_finished"
    assert state["early_finish"] == "allow"
    assert state["gen2_thin_version"] == "0.1.2"
    assert "denied_then_idle_exit" not in state
    assert state["pi_extensions_sha256"]["async-runtime.ts"] == V010_ASYNC_RUNTIME_SHA256


def test_deny_finish_unix_and_http_ignore_idempotent_anchor_and_no_ts_trigger(tmp_path):
    run = tmp_path / "run-deny-rpc"
    private = tmp_path / "priv-deny-rpc"
    (run / "work").mkdir(parents=True)
    (run / "work" / "large_file.txt").write_text("do-not-copy\n", encoding="utf-8")
    (private / "host").mkdir(parents=True)
    pi_log = private / "pi.log"
    pi_log.write_bytes(b'{"type":"message_end"}\n' * 4)
    initial_pi_log_bytes = pi_log.stat().st_size

    cost_doc = {"total_cost_usd": 1.25, "requests": 14}
    write_object(run / "COST_SUMMARY.json", cost_doc)
    write_object(private / "RUN.json", {"run_id": run.name, "phase": "research"})

    clock_now = [1_796_620_000.0]
    rows_state = [
        {
            "id": "e-best-1",
            "state": "scored",
            "dev_score": 0.9123,
            "delivery": {"delivery_ready": True},
            "identity": {"sha256": "abc123def456", "entry": "solution.py"},
        },
        {
            "id": "e-run-2",
            "state": "running",
            "dev_score": None,
            "delivery": None,
            "identity": {"sha256": "999999", "entry": "solution.py"},
        },
    ]
    evals = SimpleNamespace(rows=lambda: list(rows_state), events={}, close=lambda: None)
    bridge = SimpleNamespace(
        public_results=lambda: {
            "e-best-1": {
                "public_lb_pending": [],
                "public_lb_verified": {"score": 33.42, "submission_id": "sub-1"},
            }
        }
    )
    sub = SimpleNamespace(bridge=bridge, status=lambda: {"mid_used": 1, "mid_limit": 2})
    assets = SimpleNamespace(search=lambda q: {}, mounts=lambda: {})

    host = Host(
        run, private, evals, sub, assets,
        deadline=clock_now[0] + 3600.0,
        direction=1,
        clock=lambda: clock_now[0],
        early_finish="deny",
        started_at=clock_now[0] - 1200.0,
    )
    with pytest.raises(ValueError):
        Host(run, private, evals, sub, assets, deadline=clock_now[0] + 60, direction=1, early_finish="maybe")

    with TemporaryDirectory(prefix="g2deny-", dir="/tmp") as sdir:
        sock = Path(sdir) / "host.sock"
        with serve(HostSocket(sock, host)):
            res1 = rpc_call("finish", {"reason": "thought we were done"}, path=sock)
            assert res1["ok"] is True
            assert res1["finish_status"] == "ignored"
            assert res1["finish_requested"] is False
            assert res1["early_finish"] == "deny"
            assert res1["denied_count"] == 1
            assert res1["first_denied_at"] == res1["anchor"]["requested_at"]
            assert host.finish_requested is False
            assert host.agent_requested_finish is None

            # Verify serialized response cannot trigger async-runtime.ts finishRequested match
            for serialized in (json.dumps(res1), json.dumps(res1, separators=(",", ":"))):
                assert '"finish_requested": true' not in serialized
                assert '"finish_requested":true' not in serialized

            anchor1 = res1["anchor"]
            assert anchor1["reason"] == "thought we were done"
            assert anchor1["elapsed_sec"] == pytest.approx(1200.0, abs=0.01)
            assert anchor1["remaining_sec"] == pytest.approx(3600.0, abs=0.01)
            assert anchor1["best_dev_candidate"] == {
                "eval_id": "e-best-1",
                "dev_score": 0.9123,
                "artifact_sha": "abc123def456",
                "delivery_ready": True,
            }
            assert anchor1["public_lb_verified"]["candidate_id"] == "e-best-1"
            assert anchor1["public_lb_verified"]["score"] == 33.42
            assert anchor1["eval_counts"] == {"scored": 1, "running": 1}
            assert anchor1["cost_summary_snapshot"] == cost_doc
            assert anchor1["pi_log_offset"] == initial_pi_log_bytes

            anchor_file = run / "FINISH_ANCHOR.json"
            assert anchor_file.is_file()
            assert read_object(anchor_file, "finish anchor") == anchor1
            # Ensure work/ was never copied
            assert not any("work" in p.name and p != run / "work" for p in run.iterdir())

            # Advance clock, add better eval, grow pi.log -> second call via HTTP keeps FIRST anchor immutable!
            clock_now[0] += 300.0
            rows_state.append({
                "id": "e-later-3",
                "state": "scored",
                "dev_score": 0.9999,
                "delivery": {"delivery_ready": True},
                "identity": {"sha256": "later999", "entry": "solution.py"},
            })
            pi_log.write_bytes(pi_log.read_bytes() + b'{"type":"extra"}\n' * 10)

            code, res2 = _unix_http(sock, "POST", "/v1/finish", {"reason": "second try"})
            assert code == 200
            assert res2["ok"] is True
            assert res2["finish_status"] == "ignored"
            assert res2["finish_requested"] is False
            assert res2["early_finish"] == "deny"
            assert res2["denied_count"] == 2
            assert res2["first_denied_at"] == res1["first_denied_at"]
            assert res2["anchor"] == anchor1
            assert host.finish_requested is False
            assert host.agent_requested_finish is None

            for serialized in (json.dumps(res2), json.dumps(res2, separators=(",", ":"))):
                assert '"finish_requested": true' not in serialized
                assert '"finish_requested":true' not in serialized

    assert read_object(run / "FINISH_ANCHOR.json", "finish anchor") == anchor1
    run_state = read_object(private / "RUN.json", "run state")
    assert run_state["finish_anchor"] == anchor1
    assert run_state["finish_denied_count"] == 2
    assert run_state["first_finish_denied_at"] == anchor1["requested_at"]

    live_log = (run / "LIVE_PROGRESS.log").read_text(encoding="utf-8")
    assert "[FINISH_DENIED]" in live_log
    assert "[FINISH_REQUESTED]" not in live_log


def test_opening_and_continuation_prompt_decoupling_and_concurrency_guidance(tmp_path):
    prompt_deny = opening(
        rules="# Competition Rules",
        deadline=time.time() + 7200,
        has_tree=False,
        has_platform=True,
        artifact="candidate",
        entry="run.py",
        subagent_info=("sol-worker", "gpt-6.2-sol"),
        early_finish="deny",
    )
    assert "early_finish=deny" in prompt_deny
    assert "ignored" in prompt_deny
    assert "- `rsi finish" not in prompt_deny
    assert "Submission quota and research time are independent resources" in prompt_deny
    assert "MID" in prompt_deny
    assert "falsifiable structural or architectural hypothesis" in prompt_deny
    assert "coverage scope and verification boundary" in prompt_deny
    assert "<= 6" in prompt_deny
    assert "429 budget_in_flight" in prompt_deny
    assert "NOT a scientific negative result" in prompt_deny
    assert "bounded re-dispatch" in prompt_deny

    prompt_allow = opening(
        rules="# Competition Rules",
        deadline=time.time() + 7200,
        has_tree=False,
        has_platform=True,
        artifact="candidate",
        entry="run.py",
        early_finish="allow",
    )
    assert "Submission quota and research time are independent resources" in prompt_allow
    assert "<= 6" in prompt_allow
    assert "429 budget_in_flight" in prompt_allow
    assert "rsi finish" in prompt_allow
    assert "if you intentionally want to end the run early" not in prompt_allow

    runner_deny, *_ = _make_runner_env(tmp_path / "c-deny", [], early_finish="deny")
    cont_deny = runner_deny._continuation_prompt(1800.0)
    assert "rsi finish" not in cont_deny
    assert "early_finish=deny is active for this run (remaining 30 min)" in cont_deny
    assert "/work/NOTES.md" in cont_deny and "/work/FALSIFIED.md" in cont_deny
    assert "falsifiable structural or architectural hypothesis" not in cont_deny

    runner_allow, *_ = _make_runner_env(tmp_path / "c-allow", [], early_finish="allow")
    cont_allow = runner_allow._continuation_prompt(1800.0)
    assert "rsi finish" in cont_allow


def test_deny_then_3_empty_exits_marks_denied_then_idle_exit_in_run_json(tmp_path):
    host_box = {}
    turns = [
        {"tool_calls": 1, "text": "Try early finish.", "on_run": lambda: host_box["host"].request_finish("want to quit")},
        {"tool_calls": 0, "text": "Idle 1"},
        {"tool_calls": 0, "text": "Idle 2"},
        {"tool_calls": 0, "text": "Idle 3"},
        {"tool_calls": 0, "text": "Must never run"},
    ]
    runner, host, _, docker, run_dir, private, t0 = _make_runner_env(
        tmp_path, turns, early_finish="deny", remaining_sec=2400.0,
    )
    host_box["host"] = host

    runner.run(t0)

    assert len(docker.commands) == 4
    # Turn 2 continuation prompt must not offer rsi finish
    assert "rsi finish" not in docker.commands[1][-1]
    assert "early_finish=deny is active" in docker.commands[1][-1]

    state = read_object(private / "RUN.json", "run state")
    assert state["research_stop"] == "repeated_idle_exit"
    assert state["denied_then_idle_exit"] is True
    assert state["finish_denied_count"] == 1
    assert state["finish_anchor"]["reason"] == "want to quit"
    assert state["gen2_thin_version"] == "0.1.2"
    assert state["early_finish"] == "deny"
    assert state["pi_extensions_sha256"]["async-runtime.ts"] == V010_ASYNC_RUNTIME_SHA256
    assert (run_dir / "FINISH_ANCHOR.json").is_file()
    assert "repeated_idle_exit" in host.diagnostics
    assert host.last_error is None


def test_deny_idle_exit_without_prior_finish_denial_does_not_flag_denied_then_idle(tmp_path):
    turns = [
        {"tool_calls": 0, "text": "Idle 1"},
        {"tool_calls": 0, "text": "Idle 2"},
        {"tool_calls": 0, "text": "Idle 3"},
    ]
    runner, host, _, docker, _, private, t0 = _make_runner_env(
        tmp_path, turns, early_finish="deny", remaining_sec=2400.0,
    )
    runner.run(t0)
    state = read_object(private / "RUN.json", "run state")
    assert state["research_stop"] == "repeated_idle_exit"
    assert not state.get("denied_then_idle_exit")


def test_deny_preserves_priority_of_deadline_budget_tunnel_and_inflight_drain(tmp_path):
    # 1. Budget terminal takes highest priority under deny
    budget_state = {"terminal": None}
    fake_budget = SimpleNamespace(status=lambda: {"terminal": budget_state["terminal"]})
    host_box = {}

    def deny_then_exhaust_budget():
        host_box["host"].request_finish("try stop")
        budget_state["terminal"] = "budget_cost_limit_reached"

    runner_b, host_b, _, docker_b, _, private_b, t0_b = _make_runner_env(
        tmp_path / "budget",
        [{"tool_calls": 1, "text": "work", "on_run": deny_then_exhaust_budget}],
        early_finish="deny",
        budget=fake_budget,
    )
    host_box["host"] = host_b
    runner_b.run(t0_b)
    assert len(docker_b.commands) == 1
    assert read_object(private_b / "RUN.json", "run state")["research_stop"] == "budget_cost_limit_reached"

    # 2. Tunnel loss takes priority under deny
    tunnel_flag = [True]

    def drop_tunnel():
        tunnel_flag[0] = False

    runner_t, _, _, docker_t, _, private_t, t0_t = _make_runner_env(
        tmp_path / "tunnel",
        [{"tool_calls": 1, "text": "work", "on_run": drop_tunnel}],
        early_finish="deny",
        tunnel_up=lambda: tunnel_flag[0],
    )
    runner_t.run(t0_t)
    assert len(docker_t.commands) == 1
    assert read_object(private_t / "RUN.json", "run state")["research_stop"] == "control_tunnel_lost"

    # 3. Hard deadline + in-flight eval drain works cleanly under deny
    drain_observed = {"drained_before_close": False}
    host_d_box = {}

    def expire_deadline_with_inflight():
        host_d_box["host"].request_finish("try stop before deadline")
        host_d_box["host"].deadline = time.time() - 1.0
        host_d_box["evals"].events["e-inflight"] = object()

        def finish_eval_soon():
            time.sleep(0.15)
            host_d_box["evals"].events.pop("e-inflight", None)

        threading.Thread(target=finish_eval_soon, daemon=True).start()

    runner_d, host_d, evals_d, _, _, private_d, t0_d = _make_runner_env(
        tmp_path / "deadline-drain",
        [{"tool_calls": 1, "text": "work", "on_run": expire_deadline_with_inflight}],
        early_finish="deny",
        remaining_sec=600.0,
    )
    host_d_box["host"] = host_d
    host_d_box["evals"] = evals_d
    orig_close = evals_d.close

    def checked_close():
        drain_observed["drained_before_close"] = (len(evals_d.events) == 0 and evals_d.intake_stopped)
        orig_close()

    evals_d.close = checked_close
    runner_d.run(t0_d)

    state_d = read_object(private_d / "RUN.json", "run state")
    assert state_d["research_stop"] == "research_deadline"
    assert drain_observed["drained_before_close"] is True
    assert evals_d.closed is True


def test_version_and_async_runtime_hash_match_v010_baseline():
    assert GEN2_THIN_VERSION == "0.1.2"
    hashes = pi_extensions_sha256((ASYNC_RUNTIME_EXTENSION,))
    assert hashes["async-runtime.ts"] == V010_ASYNC_RUNTIME_SHA256

    v010_manifest = Path("/mnt/zt/disk4/gen2-thin-releases/v0.1.0/MANIFEST.json")
    if v010_manifest.is_file():
        doc = json.loads(v010_manifest.read_text(encoding="utf-8"))
        by_path = {row["path"]: row["sha256"] for row in doc["files"]}
        assert by_path["gen2_thin/pi_extensions/async-runtime.ts"] == V010_ASYNC_RUNTIME_SHA256
        assert hashes["async-runtime.ts"] == by_path["gen2_thin/pi_extensions/async-runtime.ts"]


def test_budget_route_with_early_finish_deny(tmp_path):
    """Regression: budget_route() must not reference undefined `policy` when --early-finish deny is set."""
    args = SimpleNamespace(
        state_root=tmp_path / "state",
        auth_mode="subscription",
        auth_header="bearer",
        early_finish="deny",
        quota_policy="pause",
        quota_limit=95.0,
        gateway_env_file=None,
        fallback_gateway_env=None,
    )
    pricing = dict(
        model="gpt-6.2-astra",
        context_window=272000,
        max_output_tokens=32768,
        input_per_million="0",
        output_per_million="0",
        cached_input_per_million="0",
        cache_write_per_million="0",
        image_tokens_upper=2048,
    )
    config = dict(
        account="test-acct",
        max_requests=100,
        max_cost_usd="0",
        account_max_cost_usd="0",
        max_in_flight=4,
        account_max_in_flight=8,
        pricing=pricing,
    )
    fixture = object()
    budget, transport, subscription, fallback, model_gateways = budget_route(
        args, "run-deny-test", time.time() + 3600, config, fixture=fixture,
    )
    assert transport is fixture
    assert subscription is None
    assert fallback is None
    assert model_gateways is None
    assert budget.run_id == "run-deny-test"
