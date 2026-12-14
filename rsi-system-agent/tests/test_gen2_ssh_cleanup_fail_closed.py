"""Targeted fail-closed regression tests for remote SSH rc=255 container cleanup verification."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_thin.box import Docker
from integrations.gen2_thin.runner import Runner
from integrations.gen2_ops import run_preflight
from scripts import gen2_run


def test_verify_container_ssh_255_on_inspect_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(
            cmd,
            returncode=255,
            stdout="",
            stderr="ssh: connect to host 172.28.4.52 port 22: Connection timed out\n",
        )

    monkeypatch.setattr(run_preflight.subprocess, "run", fake_run)
    docker = SimpleNamespace(ssh=("ssh", "gpu52"), stop=lambda name: "unknown")

    assert gen2_run._verify_container_stopped_and_removed(docker, "gen2-box-1") is False
    assert len(calls) == 1
    assert "inspect" in " ".join(calls[0])


def test_verify_container_ssh_255_on_rm_or_recheck_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    # Case A: inspect says exists (rc=0), then rm -f fails with SSH rc=255
    seq_a = iter([
        subprocess.CompletedProcess(["docker", "inspect"], 0, stdout='[{"Id":"abc"}]', stderr=""),
        subprocess.CompletedProcess(["docker", "rm"], 255, stdout="", stderr="Connection reset by peer\n"),
    ])
    monkeypatch.setattr(run_preflight.subprocess, "run", lambda cmd, **kw: next(seq_a))
    docker = SimpleNamespace(ssh=("ssh", "gpu52"), stop=lambda name: "running")
    assert gen2_run._verify_container_stopped_and_removed(docker, "gen2-box-a") is False

    # Case B: inspect says exists (rc=0), rm -f rc=0, re-verify inspect fails with SSH rc=255
    seq_b = iter([
        subprocess.CompletedProcess(["docker", "inspect"], 0, stdout='[{"Id":"abc"}]', stderr=""),
        subprocess.CompletedProcess(["docker", "rm"], 0, stdout="gen2-box-b\n", stderr=""),
        subprocess.CompletedProcess(["docker", "inspect"], 255, stdout="", stderr="ssh: connect failed\n"),
    ])
    monkeypatch.setattr(run_preflight.subprocess, "run", lambda cmd, **kw: next(seq_b))
    assert gen2_run._verify_container_stopped_and_removed(docker, "gen2-box-b") is False


def test_verify_container_timeout_and_daemon_error_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    docker = SimpleNamespace(ssh=("ssh", "gpu52"), stop=lambda name: "unknown")

    def raise_timeout(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=15)

    monkeypatch.setattr(run_preflight.subprocess, "run", raise_timeout)
    assert gen2_run._verify_container_stopped_and_removed(docker, "gen2-box-timeout") is False

    monkeypatch.setattr(
        gen2_run.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 1, stdout="", stderr="Cannot connect to the Docker daemon at unix:///var/run/docker.sock\n"
        ),
    )
    assert gen2_run._verify_container_stopped_and_removed(docker, "gen2-box-daemon-down") is False


def test_verify_container_confirmed_removed_returns_true(monkeypatch: pytest.MonkeyPatch) -> None:
    docker = SimpleNamespace(ssh=("ssh", "gpu52"), stop=lambda name: "removed")

    # Direct No such object on inspect
    monkeypatch.setattr(
        gen2_run.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 1, stdout="", stderr="Error: No such object: gen2-box-gone\n"
        ),
    )
    assert gen2_run._verify_container_stopped_and_removed(docker, "gen2-box-gone") is True

    # Exists -> rm -f -> confirmed No such container
    seq = iter([
        subprocess.CompletedProcess(["docker", "inspect"], 0, stdout='[{"Id":"abc"}]', stderr=""),
        subprocess.CompletedProcess(["docker", "rm"], 0, stdout="gen2-box-rm\n", stderr=""),
        subprocess.CompletedProcess(
            ["docker", "inspect"], 1, stdout="", stderr="Error response from daemon: No such container: gen2-box-rm\n"
        ),
    ])
    monkeypatch.setattr(run_preflight.subprocess, "run", lambda cmd, **kw: next(seq))
    assert gen2_run._verify_container_stopped_and_removed(docker, "gen2-box-rm") is True


def test_docker_inspect_ssh_255_and_resume_recovery_fail_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    docker = Docker("gen2-dev:full", ssh=("ssh", "gpu52"))
    monkeypatch.setattr(
        "integrations.gen2_thin.box.subprocess.run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 255, stdout="", stderr="ssh: connect to host 172.28.4.52: No route to host\n"
        ),
    )
    assert docker.inspect("gen2-box-ssh255") == "unknown"

    # Simulate persisted teardown state after fail-closed SSH 255 cleanup: box_stopped=False.
    # On --resume, Runner.recover() MUST inspect/stop the old container and refuse to proceed while unknown.
    runner = Runner.__new__(Runner)
    runner.state = {
        "box_stopped": False,
        "container_name": "gen2-box-ssh255",
        "container_id": "a" * 64,
        "host": "gpu52",
        "lease": None,
    }
    runner.path = tmp_path / "thin_state.json"
    runner.docker = docker
    runner.ledger = None
    runner.proc = None
    runner.host = SimpleNamespace(
        run=tmp_path,
        container=None,
        lease=None,
        last_error=None,
        mounted_assets=set(),
        lock=None,
        finish_reason=None,
        finish_detail=None,
    )
    runner.name = None
    runner.lease = None
    runner.last_gpu_stats = None
    runner._sync_host_finish_state = lambda: None

    with pytest.raises(RuntimeError, match="previous container state is unknown"):
        runner.recover()
    assert runner.state["box_stopped"] is False


def _make_stop_runner(tmp_path: Path, docker, *, name: str, cid: str) -> Runner:
    runner = Runner.__new__(Runner)
    runner.state = {
        "box_stopped": False,
        "container_name": name,
        "container_id": cid,
        "host": "gpu52",
        "lease": None,
    }
    runner.path = tmp_path / f"{name}-state.json"
    runner.docker = docker
    runner.ledger = None
    runner.proc = None
    runner.host = SimpleNamespace(
        run=tmp_path,
        container=cid,
        lease=None,
        last_error=None,
        mounted_assets=set(),
        lock=None,
        finish_reason=None,
        finish_detail=None,
    )
    runner.name = name
    runner.lease = None
    runner.last_gpu_stats = None
    runner._sync_host_finish_state = lambda: None
    return runner


def test_runner_stop_ssh_255_before_remove_preserves_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    exited_json = json.dumps({"Running": False, "Restarting": False, "Dead": False, "Status": "exited"})
    seq_no_freeze = iter([
        subprocess.CompletedProcess(["ssh"], 0, stdout=exited_json, stderr=""),
        subprocess.CompletedProcess(["ssh"], 0, stdout=exited_json, stderr=""),
        subprocess.CompletedProcess(["ssh"], 255, stdout="", stderr="ssh: connect to host 172.28.4.52: Connection timed out\n"),
    ])
    monkeypatch.setattr("integrations.gen2_thin.runner.freeze_in_container", lambda d, c: None)
    monkeypatch.setattr("integrations.gen2_thin.box.subprocess.run", lambda cmd, **kw: next(seq_no_freeze))

    docker = Docker("gen2-dev:full", ssh=("ssh", "gpu52"))
    cid = "b" * 64
    runner = _make_stop_runner(tmp_path, docker, name="gen2-box-rm255", cid=cid)

    assert runner.stop("finished") is False
    assert runner.state["box_stopped"] is False
    assert runner.state["container_name"] == "gen2-box-rm255"
    assert runner.state["container_id"] == cid
    assert runner.name == "gen2-box-rm255"
    assert runner.host.container == cid
    persisted = json.loads(runner.path.read_text(encoding="utf-8"))
    assert persisted["box_stopped"] is False
    assert persisted["container_name"] == "gen2-box-rm255"
    assert persisted["container_id"] == cid


def test_runner_stop_ssh_255_during_rm_or_post_check_or_timeout_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    exited_json = json.dumps({"Running": False, "Restarting": False, "Dead": False, "Status": "exited"})
    monkeypatch.setattr("integrations.gen2_thin.runner.freeze_in_container", lambda d, c: None)
    docker = Docker("gen2-dev:full", ssh=("ssh", "gpu52"))

    # Case A: docker rm itself returns SSH rc=255
    seq_a = iter([
        subprocess.CompletedProcess(["ssh"], 0, stdout=exited_json, stderr=""),
        subprocess.CompletedProcess(["ssh"], 0, stdout=exited_json, stderr=""),
        subprocess.CompletedProcess(["ssh"], 0, stdout=exited_json, stderr=""),
        subprocess.CompletedProcess(["ssh"], 255, stdout="", stderr="Connection reset by peer\n"),
    ])
    monkeypatch.setattr("integrations.gen2_thin.box.subprocess.run", lambda cmd, **kw: next(seq_a))
    runner_a = _make_stop_runner(tmp_path, docker, name="gen2-box-rma", cid="c" * 64)
    assert runner_a.stop("finished") is False
    assert runner_a.state["box_stopped"] is False
    assert runner_a.state["container_name"] == "gen2-box-rma"
    assert runner_a.state["container_id"] == "c" * 64

    # Case B: docker rm returns rc=0, then post-rm inspect returns SSH rc=255
    seq_b = iter([
        subprocess.CompletedProcess(["ssh"], 0, stdout=exited_json, stderr=""),
        subprocess.CompletedProcess(["ssh"], 0, stdout=exited_json, stderr=""),
        subprocess.CompletedProcess(["ssh"], 0, stdout=exited_json, stderr=""),
        subprocess.CompletedProcess(["ssh"], 0, stdout="gen2-box-rmb\n", stderr=""),
        subprocess.CompletedProcess(["ssh"], 255, stdout="", stderr="ssh: connect failed\n"),
    ])
    monkeypatch.setattr("integrations.gen2_thin.box.subprocess.run", lambda cmd, **kw: next(seq_b))
    runner_b = _make_stop_runner(tmp_path, docker, name="gen2-box-rmb", cid="d" * 64)
    assert runner_b.stop("finished") is False
    assert runner_b.state["box_stopped"] is False
    assert runner_b.state["container_name"] == "gen2-box-rmb"

    # Case C: docker rm raises TimeoutExpired
    def _timeout_on_rm(cmd, **kw):
        if "rm " in " ".join(cmd):
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=20)
        return subprocess.CompletedProcess(cmd, 0, stdout=exited_json, stderr="")

    monkeypatch.setattr("integrations.gen2_thin.box.subprocess.run", _timeout_on_rm)
    runner_c = _make_stop_runner(tmp_path, docker, name="gen2-box-rmc", cid="e" * 64)
    assert runner_c.stop("finished") is False
    assert runner_c.state["box_stopped"] is False
    assert runner_c.state["container_name"] == "gen2-box-rmc"


def test_runner_stop_confirmed_removed_clears_identity_and_sets_box_stopped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    exited_json = json.dumps({"Running": False, "Restarting": False, "Dead": False, "Status": "exited"})
    monkeypatch.setattr("integrations.gen2_thin.runner.freeze_in_container", lambda d, c: None)
    seq = iter([
        subprocess.CompletedProcess(["ssh"], 0, stdout=exited_json, stderr=""),
        subprocess.CompletedProcess(["ssh"], 0, stdout=exited_json, stderr=""),
        subprocess.CompletedProcess(["ssh"], 0, stdout=exited_json, stderr=""),
        subprocess.CompletedProcess(["ssh"], 0, stdout="gen2-box-ok\n", stderr=""),
        subprocess.CompletedProcess(["ssh"], 1, stdout="", stderr="Error response from daemon: No such container: gen2-box-ok\n"),
    ])
    monkeypatch.setattr("integrations.gen2_thin.box.subprocess.run", lambda cmd, **kw: next(seq))

    docker = Docker("gen2-dev:full", ssh=("ssh", "gpu52"))
    runner = _make_stop_runner(tmp_path, docker, name="gen2-box-ok", cid="f" * 64)
    assert runner.stop("finished") is True
    assert runner.state["box_stopped"] is True
    assert runner.state["container_name"] is None
    assert runner.state["container_id"] is None
    assert runner.name is None
    assert runner.host.container is None
