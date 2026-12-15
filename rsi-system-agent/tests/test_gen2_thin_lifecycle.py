"""Unit tests for Gen2 thin contract briefing, honest probe telemetry, and headless session lifecycle."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_ops._host import read_object, write_object
from integrations.gen2_thin.cli import call as rpc_call
from integrations.gen2_thin.executor import Pi, opening
from integrations.gen2_thin.model_relay import UnixHTTPConnection, serve
from integrations.gen2_thin.platform import Submissions
from integrations.gen2_thin.progress import ProgressTracker, _delivery_label, delivery_passed
from integrations.gen2_thin.runner import Runner, select
from integrations.gen2_thin.service import Host, HostSocket
from integrations.gen2_thin.trajectory import assemble_trajectory


from tests._gen2_test_helpers import (
    FakeProc as _FakeProc,
    ScriptedTurnDocker as _FakeDocker,
    unix_http as _unix_http,
)


# ==============================================================================
# Fix 1: Task Contract & rsi CLI Briefing
# ==============================================================================

def test_opening_includes_contract_metric_and_rsi_cli_reference(tmp_path):
    rules = (
        "## Task Briefing (Replay Mode)\n"
        "- **Task Contract (read-only)**: `/inputs/CANDIDATE_CONTRACT.md`\n"
        "- **Primary Metric (Ruler)**: `primary_score` (**maximize**).\n"
        "- Writable candidate bundle: `/work/candidate/` (entry point `/work/candidate/predict.py`).\n"
    )
    prompt = opening(
        rules=rules,
        deadline=time.time() + 3000,
        has_tree=False,
        has_platform=False,
        artifact="candidate",
        entry="predict.py",
    )
    assert "/inputs/CANDIDATE_CONTRACT.md" in prompt
    assert "primary_score" in prompt
    assert "/work/candidate/" in prompt
    assert "rsi status" in prompt
    assert "rsi eval submit --artifact candidate --entry predict.py" in prompt
    assert "rsi eval status <eval_id>" in prompt
    assert "rsi inbox" in prompt
    assert "rsi env freeze" in prompt
    assert "rsi finish" in prompt
    assert "## 会话契约" in prompt


# ==============================================================================
# Fix 2: Honest Factual Judge Delivery Telemetry (probe=OK, never delivery=FAIL)
# ==============================================================================

def test_delivery_probe_honest_pass_and_failure_reason(tmp_path):
    passing = {
        "probe_ok": True,
        "delivery_probe_ok": True,
        "queue_prefix_invariant": True,
        "blackout_rows_checked": 6087,
        "delivery_note": "Dev delivery probe PASSED; full delivery runs after session seals.",
    }
    assert delivery_passed(passing) is True
    assert _delivery_label({"delivery": passing}) == "probe=OK"

    failing = {
        "probe_ok": False,
        "delivery_probe_ok": False,
        "queue_prefix_invariant": False,
        "blackout_rows_checked": 0,
        "failure_reason": "Queue prefix invariance violated at [host-private]/secret/file.py",
        "delivery_note": "Dev delivery probe FAILED: Queue prefix invariance violated",
    }
    assert delivery_passed(failing) is False
    assert _delivery_label({"delivery": failing}) == "probe=FAIL"

    # ProgressTracker logs probe=OK (never delivery=FAIL) for passing dev probes
    # and logs probe=FAIL + reason=... for failing probes.
    run_dir = tmp_path / "run"
    private = tmp_path / "private"
    (run_dir / "work").mkdir(parents=True)
    (private / "host/eval").mkdir(parents=True)
    tracker = ProgressTracker(run_dir, private, direction=1, summary_interval_sec=600.0)
    rows = [
        {
            "id": "e-pass1234567890",
            "state": "scored",
            "dev_score": 0.928534,
            "delivery": passing,
            "telemetry": {"eval_wall_sec": 101.5, "sample_count": 1370847},
            "queued_at": 1.0,
            "finished_at": 2.0,
        },
        {
            "id": "e-fail1234567890",
            "state": "scored",
            "dev_score": 0.950000,
            "delivery": failing,
            "telemetry": {"eval_wall_sec": 88.2, "sample_count": 1370847},
            "queued_at": 3.0,
            "finished_at": 4.0,
        },
    ]
    lines = tracker.poll(
        {"run_id": "run", "phase": "research", "remaining_sec": 2000, "eval_queue": {"scored": 2}},
        eval_rows=rows,
    )
    pass_lines = [ln for ln in lines if "e-pass12345678" in ln]
    fail_lines = [ln for ln in lines if "e-fail12345678" in ln]
    assert pass_lines and "probe=OK" in pass_lines[0] and "delivery=FAIL" not in pass_lines[0] and "wall=101.5s" in pass_lines[0]
    assert fail_lines and "probe=FAIL" in fail_lines[0] and "reason=Queue prefix invariance violated" in fail_lines[0]

    # select() must pick only passing delivery candidate (ignore higher-scoring failed probe!)
    host_view = SimpleNamespace(
        private=private,
        run=run_dir,
        direction=1,
        evals=SimpleNamespace(rows=lambda: [
            {**rows[0], "identity": {"sha256": "aaa"}},
            {**rows[1], "identity": {"sha256": "bbb"}},
        ]),
        public_scores=lambda: {},
    )
    seal = select(host_view, {"id": "t0", "identity": {"sha256": "t0"}}, "kaggle")
    assert seal["refs"] == ["e-pass1234567890"]

    # TRAJECTORY.md renders probe=OK and probe=FAIL cleanly, and eval-ledger.jsonl preserves telemetry
    write_object(private / "RUN.json", {"run_id": "run", "host": "gpu52", "phase": "sealed", "direction": 1})
    write_object(private / "host/eval/e-pass1234567890.json", rows[0])
    write_object(private / "host/eval/e-fail1234567890.json", rows[1])
    assemble_trajectory(run_dir, private, research_stop="agent_finished", task="kaggle")
    traj_md = (run_dir / "trajectory/TRAJECTORY.md").read_text(encoding="utf-8")
    assert "`probe=OK`" in traj_md
    assert "`probe=FAIL`" in traj_md
    ledger_lines = [json.loads(ln) for ln in (run_dir / "trajectory/eval-ledger.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert ledger_lines[0]["telemetry"]["eval_wall_sec"] == 101.5


# ==============================================================================
# Fix 3: Headless Session Lifecycle Continuity & Explicit `rsi finish`
# ==============================================================================

def test_finish_endpoint_rpc_and_http_logs_event(tmp_path):
    run = tmp_path / "run"
    private = tmp_path / "private"
    (run / "work").mkdir(parents=True)
    (private / "host").mkdir(parents=True)
    evals = SimpleNamespace(rows=lambda: [], events={}, close=lambda: None)
    sub = Submissions(private, evals, time.time() + 600, time.time() + 900, fixture=True)
    assets = SimpleNamespace(search=lambda q: {}, mounts=lambda: {})
    host = Host(run, private, evals, sub, assets, time.time() + 600, 1)
    assert host.finish_requested is False

    with TemporaryDirectory(prefix="g2fin-", dir="/tmp") as sdir:
        sock = Path(sdir) / "host.sock"
        with serve(HostSocket(sock, host)):
            res = rpc_call("finish", {"reason": "converged after 10 experiments"}, path=sock)
            assert res["ok"] is True and res["finish_requested"] is True
            assert host.finish_requested is True
            assert host.status()["agent_requested_finish"]["reason"] == "converged after 10 experiments"

            code, http_res = _unix_http(sock, "POST", "/v1/finish", {"reason": "http finish"})
            assert code == 200 and http_res["finish_requested"] is True
            assert host.agent_requested_finish["reason"] == "http finish"

    live_log = (run / "LIVE_PROGRESS.log").read_text(encoding="utf-8")
    assert "[FINISH_REQUESTED] reason=converged after 10 experiments" in live_log
    assert "[FINISH_REQUESTED] reason=http finish" in live_log


def test_cli_finish_subcommand_parses_and_dispatches(monkeypatch, capsys):
    from integrations.gen2_thin import cli

    captured = {}

    def fake_call(op, data, **kwargs):
        captured["op"] = op
        captured["data"] = data
        return {"ok": True, "finish_requested": True, "reason": data.get("reason") or "unspecified"}

    monkeypatch.setattr(cli, "call", fake_call)
    monkeypatch.setattr(sys, "argv", ["rsi", "finish", "--reason", "all goals met"])
    assert cli.main() == 0
    assert captured == {"op": "finish", "data": {"reason": "all goals met"}}
    out = json.loads(capsys.readouterr().out)
    assert out["finish_requested"] is True


def _make_runner_env(tmp_path: Path, turns: list[dict], *, remaining_sec: float = 2400.0):
    run_dir = tmp_path / "run-life"
    private = tmp_path / "private-life"
    (run_dir / "work").mkdir(parents=True)
    (private / "host").mkdir(parents=True)
    session_id = "11111111-2222-3333-4444-555555555555"
    deadline = time.time() + remaining_sec
    evals = SimpleNamespace(
        rows=lambda: [
            {
                "id": "e-cand1",
                "state": "scored",
                "dev_score": 0.9312,
                "proxy_score": None,
                "delivery": {"probe_ok": True, "delivery_probe_ok": True, "delivery_ready": True},
                "identity": {"sha256": "sha1"},
            }
        ],
        events={},
        close=lambda: None,
    )
    sub = Submissions(private, evals, deadline, deadline + 600, fixture=True)
    assets = SimpleNamespace(search=lambda q: {}, mounts=lambda: {})
    host = Host(run_dir, private, evals, sub, assets, deadline, 1)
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
    docker = _FakeDocker(run_dir, session_id, turns)
    pi = Pi("gpt-6-luna", "openai-responses", 200000, 16000, False)
    args = SimpleNamespace(gpu=False, owner_pid=12345, gpu_index=None, gpu_indices=None, gpus=1,
                           limits=None, crash_limit=2, final_slots=1)
    runner = Runner(host, docker, "kaggle", pi, tmp_path / "socks", lambda: True, args, {})
    return runner, host, docker, run_dir, private, session_id, t0


def test_headless_resume_on_same_session_file_then_agent_finish(tmp_path):
    host_box = {}

    def call_finish():
        host_box["host"].request_finish("verified best candidate")

    turns = [
        {"tool_calls": 3, "text": "Scored Q1 at 0.9312."},
        {"tool_calls": 2, "text": "Finished and called rsi finish.", "on_run": call_finish},
    ]
    runner, host, docker, run_dir, private, session_id, t0 = _make_runner_env(tmp_path, turns, remaining_sec=2400.0)
    host_box["host"] = host

    runner.run(t0)

    # Turn 1 exited rc=0 without rsi finish -> MUST resume on the EXACT SAME session file via --session!
    assert len(docker.commands) == 2
    cmd1, cmd2 = docker.commands
    assert "--session-id" in cmd1 and session_id in cmd1
    assert "--session" in cmd2 and "--session-id" not in cmd2
    sess_arg = cmd2[cmd2.index("--session") + 1]
    assert sess_arg == f"/work/.pi/sessions/2026-12-06T06-00-00-000Z_{session_id}.jsonl"

    # Continuation prompt must be strictly neutral clock/score + rsi finish escape hatch (ZERO research hints)
    cont_prompt = cmd2[-1]
    assert "距研究截止还剩" in cont_prompt
    assert "0.9312" in cont_prompt
    assert "rsi finish" in cont_prompt

    state = read_object(private / "RUN.json", "run state")
    assert state["research_stop"] == "agent_finished"
    assert host.last_error is None
    live_log = (run_dir / "LIVE_PROGRESS.log").read_text(encoding="utf-8")
    assert "[SESSION_RESUME]" in live_log
    assert "[FINISH_REQUESTED]" in live_log
    assert (run_dir / "trajectory/pi-session.jsonl").is_file()
    assert len((run_dir / "trajectory/pi-session.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_headless_finish_immediately_without_resume(tmp_path):
    host_box = {}

    turns = [
        {"tool_calls": 1, "text": "Done.", "on_run": lambda: host_box["host"].request_finish("intentional stop")},
    ]
    runner, host, docker, run_dir, private, _, t0 = _make_runner_env(tmp_path, turns, remaining_sec=2400.0)
    host_box["host"] = host

    runner.run(t0)

    assert len(docker.commands) == 1
    state = read_object(private / "RUN.json", "run state")
    assert state["research_stop"] == "agent_finished"
    assert host.last_error is None


def test_headless_repeated_idle_exit_stops_after_3_empty_exits(tmp_path):
    turns = [
        {"tool_calls": 0, "text": "Idle 1"},
        {"tool_calls": 0, "text": "Idle 2"},
        {"tool_calls": 0, "text": "Idle 3"},
        {"tool_calls": 0, "text": "Should never execute"},
    ]
    runner, host, docker, run_dir, private, _, t0 = _make_runner_env(tmp_path, turns, remaining_sec=2400.0)

    runner.run(t0)

    assert len(docker.commands) == 3
    state = read_object(private / "RUN.json", "run state")
    assert state["research_stop"] == "repeated_idle_exit"
    assert "repeated_idle_exit" in host.diagnostics
    assert host.last_error is None
