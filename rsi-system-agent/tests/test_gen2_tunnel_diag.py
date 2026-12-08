"""Targeted unit tests for Item #150: Docker error diagnostics, Runner error persistence, and remote tunnel rebuild."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_ops import control_plane as ops_control_plane
from integrations.gen2_thin import _control_plane as thin_control_plane
from integrations.gen2_thin._host import read_object, write_object
from integrations.gen2_thin.box import Docker
from integrations.gen2_thin.executor import Pi
from integrations.gen2_thin.model_relay import serve
from integrations.gen2_thin.platform import Submissions
from integrations.gen2_thin.runner import Runner
from integrations.gen2_thin.service import Host
from integrations.gen2_thin.traffic import format_probe_delivery


# ==============================================================================
# 1. box.py Docker.call stderr preservation, stdout fallback, and sanitization
# ==============================================================================

def test_docker_call_preserves_sanitized_stderr_and_truncates():
    class _FakeReadDocker(Docker):
        def __init__(self, result):
            super().__init__("gen2-dev:full")
            self._result = result

        def read(self, args, timeout=15):
            return self._result

    raw_stderr = (
        "\x1b[31mError response from daemon:\x1b[0m\n"
        "invalid mount config for type \"bind\":\x00\x07 "
        "bind source path does not exist: /tmp/gen2-box.abc12345\r\n"
        "Authorization: Bearer sk-secret1234567890abcdef"
    )
    docker = _FakeReadDocker(SimpleNamespace(returncode=125, stderr=raw_stderr, stdout="ignored"))
    with pytest.raises(RuntimeError) as exc_info:
        docker.call("create", "--name", "box-1")
    msg = str(exc_info.value)
    assert msg.startswith("Docker create failed: ")
    assert "invalid mount config" in msg
    assert "/tmp/gen2-box.abc12345" in msg
    assert "\n" not in msg and "\r" not in msg and "\x00" not in msg and "\x1b" not in msg and "\x07" not in msg
    assert "sk-secret1234567890abcdef" not in msg
    assert "[REDACTED]" in msg

    # Truncation cap around 400 chars for very long stderr
    long_stderr = "E" * 900
    docker_long = _FakeReadDocker(SimpleNamespace(returncode=1, stderr=long_stderr, stdout=""))
    with pytest.raises(RuntimeError) as long_exc:
        docker_long.call("create")
    long_msg = str(long_exc.value)
    assert long_msg.startswith("Docker create failed: ")
    detail = long_msg.removeprefix("Docker create failed: ")
    assert len(detail) <= 400
    assert detail.endswith("...")

    # Fallback to stdout when stderr is empty or control-only
    docker_stdout = _FakeReadDocker(SimpleNamespace(returncode=1, stderr=" \n\x00\r ", stdout="daemon unavailable\nline2"))
    with pytest.raises(RuntimeError) as out_exc:
        docker_stdout.call("inspect", "cid")
    assert str(out_exc.value) == "Docker inspect failed: daemon unavailable line2"

    # Keep bare prefix when both stderr and stdout are empty
    docker_empty = _FakeReadDocker(SimpleNamespace(returncode=1, stderr="", stdout=""))
    with pytest.raises(RuntimeError) as empty_exc:
        docker_empty.call("start", "cid")
    assert str(empty_exc.value) == "Docker start failed"


# ==============================================================================
# 2. reverse_sockets rebuild, failure cleanup, and gen2_ops alignment
# ==============================================================================

def test_gen2_ops_and_gen2_thin_reverse_sockets_aligned():
    assert ops_control_plane.reverse_sockets is thin_control_plane.reverse_sockets


def test_reverse_sockets_rebuild_and_finally_cleanup_mocked(monkeypatch, tmp_path):
    local_dir = tmp_path / "socks"
    local_dir.mkdir()
    (local_dir / "host.sock").write_text("", encoding="utf-8")
    (local_dir / "model.sock").write_text("", encoding="utf-8")

    created_folders = ["/tmp/gen2-box.AAA11111", "/tmp/gen2-box.BBB22222", "/tmp/gen2-box.CCC33333"]
    mktemp_idx = [0]
    removed_folders: list[str] = []
    ready_probes: list[str] = []
    procs: list[_FakeTunnelProc] = []

    class _FakeTunnelProc:
        def __init__(self, argv):
            self.argv = list(argv)
            self.alive = True
            self.terminated = False
            self.killed = False
            self.waited = False

        def poll(self):
            return None if self.alive else 0

        def terminate(self):
            self.terminated = True
            self.alive = False

        def kill(self):
            self.killed = True
            self.alive = False

        def wait(self, timeout=None):
            self.waited = True
            return 0

    def fake_check_output(cmd, **kwargs):
        out = created_folders[mktemp_idx[0]]
        mktemp_idx[0] += 1
        return out + "\n"

    def fake_popen(cmd, **kwargs):
        p = _FakeTunnelProc(cmd)
        procs.append(p)
        return p

    def fake_run(cmd, **kwargs):
        remote_cmd = cmd[-1]
        if remote_cmd.startswith("rm -rf -- "):
            removed_folders.append(remote_cmd.split("rm -rf -- ", 1)[1].strip("'\""))
            return SimpleNamespace(returncode=0)
        ready_probes.append(remote_cmd)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(thin_control_plane.subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(thin_control_plane.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(thin_control_plane.subprocess, "run", fake_run)

    ssh = ("/usr/bin/ssh", "user@gpu03")
    with thin_control_plane.reverse_sockets(local_dir, ssh) as (folder1, tunnel_up):
        assert folder1 == Path("/tmp/gen2-box.AAA11111")
        assert tunnel_up() is True
        assert tunnel_up.socket_names == ("host.sock", "model.sock")
        assert len(procs) == 1

        # Simulate ssh process dying before rebuild #1
        procs[0].alive = False
        assert tunnel_up() is False

        folder2 = tunnel_up.rebuild()
        assert folder2 == Path("/tmp/gen2-box.BBB22222")
        assert tunnel_up() is True
        assert removed_folders == ["/tmp/gen2-box.AAA11111"]
        assert len(procs) == 2

        # Rebuild #2 while proc2 is still alive -> must terminate proc2 & clean BBB22222
        folder3 = tunnel_up.rebuild()
        assert folder3 == Path("/tmp/gen2-box.CCC33333")
        assert procs[1].terminated is True and procs[1].waited is True
        assert removed_folders == ["/tmp/gen2-box.AAA11111", "/tmp/gen2-box.BBB22222"]
        assert tunnel_up() is True
        assert len(procs) == 3

    # Exiting context cleans the LATEST tunnel (proc3 + CCC33333), no duplicates
    assert procs[2].terminated is True and procs[2].waited is True
    assert removed_folders == [
        "/tmp/gen2-box.AAA11111",
        "/tmp/gen2-box.BBB22222",
        "/tmp/gen2-box.CCC33333",
    ]
    assert tunnel_up() is False


def test_reverse_sockets_rebuild_failure_cleans_old_and_partial_new(monkeypatch, tmp_path):
    local_dir = tmp_path / "socks"
    local_dir.mkdir()
    (local_dir / "host.sock").write_text("", encoding="utf-8")

    created_folders = ["/tmp/gen2-box.OLD11111", "/tmp/gen2-box.BAD22222"]
    mktemp_idx = [0]
    removed_folders: list[str] = []
    procs: list[object] = []

    class _FakeTunnelProc:
        def __init__(self, fail_fast: bool):
            self.alive = not fail_fast
            self.terminated = False
            self.waited = False

        def poll(self):
            return None if self.alive else 255

        def terminate(self):
            self.terminated = True
            self.alive = False

        def wait(self, timeout=None):
            self.waited = True
            return 0

    def fake_check_output(cmd, **kwargs):
        out = created_folders[mktemp_idx[0]]
        mktemp_idx[0] += 1
        return out + "\n"

    def fake_popen(cmd, **kwargs):
        # First open succeeds; second open (rebuild) exits immediately so readiness fails.
        p = _FakeTunnelProc(fail_fast=(len(procs) == 1))
        procs.append(p)
        return p

    def fake_run(cmd, **kwargs):
        remote_cmd = cmd[-1]
        if remote_cmd.startswith("rm -rf -- "):
            removed_folders.append(remote_cmd.split("rm -rf -- ", 1)[1].strip("'\""))
            return SimpleNamespace(returncode=0)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(thin_control_plane.subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(thin_control_plane.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(thin_control_plane.subprocess, "run", fake_run)

    with thin_control_plane.reverse_sockets(local_dir, ("/usr/bin/ssh", "user@gpu03")) as (folder1, tunnel_up):
        assert folder1 == Path("/tmp/gen2-box.OLD11111")
        assert tunnel_up() is True
        with pytest.raises(RuntimeError, match="box control tunnel failed"):
            tunnel_up.rebuild()
        assert tunnel_up() is False
        assert procs[0].terminated is True
        assert removed_folders == ["/tmp/gen2-box.OLD11111", "/tmp/gen2-box.BAD22222"]

    # Exiting context after failed rebuild must not double-remove anything
    assert removed_folders == ["/tmp/gen2-box.OLD11111", "/tmp/gen2-box.BAD22222"]


@pytest.mark.skipif(not Path("/usr/sbin/sshd").is_file(), reason="requires local OpenSSH server")
def test_reverse_sockets_real_sshd_rebuild_and_cleanup(tmp_path):
    from socketserver import BaseRequestHandler, ThreadingUnixStreamServer
    from tests.test_gen2_thin_ops import local_sshd

    class Reply(BaseRequestHandler):
        def handle(self):
            self.request.sendall(b"rebuilt-ok")

    with tempfile.TemporaryDirectory(prefix="g2-ssh-rb-", dir="/tmp") as directory:
        local = Path(directory)
        with local_sshd(tmp_path) as ssh, serve(ThreadingUnixStreamServer(str(local / "host.sock"), Reply)):
            with thin_control_plane.reverse_sockets(local, ssh) as (folder1, tunnel_up):
                assert tunnel_up() is True
                assert tunnel_up.socket_names == ("host.sock",)
                # Simulate remote /tmp/gen2-box.* vanishing while ssh is still alive
                shutil.rmtree(folder1)
                assert not folder1.exists()
                assert tunnel_up() is True

                folder2 = tunnel_up.rebuild()
                assert folder2 != folder1
                assert folder2.is_dir()
                assert tunnel_up() is True
                with socket.socket(socket.AF_UNIX) as conn:
                    conn.connect(str(folder2 / "host.sock"))
                    assert conn.recv(64) == b"rebuilt-ok"
            assert not folder1.exists()
            assert not folder2.exists()


# ==============================================================================
# 3. Runner error detail logging & remote tunnel rebuild recovery
# ==============================================================================

class _FakeProc:
    def __init__(self, rc=0):
        self._rc = rc

    def poll(self):
        return self._rc

    def wait(self, timeout=None):
        return self._rc

    def terminate(self):
        pass


class _FakeRemoteDocker:
    def __init__(
        self,
        run_dir: Path,
        session_id: str,
        turns: list[dict],
        *,
        ssh=("ssh", "gpu03"),
        create_error: BaseException | None = None,
        remote_probe=None,
    ):
        self.run_dir = run_dir
        self.session_id = session_id
        self.turns = list(turns)
        self.ssh = tuple(ssh)
        self.create_error = create_error
        self.remote_probe = remote_probe
        self.image = "gen2-dev:full"
        self.image_profile = "full"
        self.cuda_source = Path("/usr/local/cuda-12.9")
        self.commands: list[list[str]] = []
        self.created_sockets: list[Path] = []
        self.read_calls: list[tuple[str, ...]] = []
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

    def read(self, args, timeout=15):
        self.read_calls.append(tuple(args))
        if self.remote_probe is not None:
            return self.remote_probe(args)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def create(self, name, command, **kwargs):
        self.created_sockets.append(Path(kwargs["sockets"]))
        self.commands.append(list(command))
        if self.create_error is not None:
            raise self.create_error
        return "b" * 64

    def attach(self, container, log):
        turn = self.turns[self._turn_idx]
        self._turn_idx += 1
        sessions_dir = self.run_dir / "work/.pi/sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True)
        session_file = sessions_dir / f"2026-12-08T18-00-00-000Z_{self.session_id}.jsonl"
        with session_file.open("a", encoding="utf-8") as sf:
            sf.write(json.dumps({"type": "turn", "turn": self._turn_idx}) + "\n")
        if turn.get("rc", 0) == 0:
            ev = {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "stopReason": "stop",
                    "content": [{"type": "text", "text": turn.get("text", f"turn-{self._turn_idx}")}],
                },
            }
            log.write((json.dumps(ev) + "\n").encode("utf-8"))
            log.flush()
        if hook := turn.get("on_run"):
            hook()
        return _FakeProc(rc=turn.get("rc", 0))

    def stop(self, container):
        return "not_running"

    def remove(self, container):
        return True


def _make_runner(
    tmp_path: Path,
    turns: list[dict],
    *,
    ssh=("ssh", "gpu03"),
    sockets: Path | None = None,
    tunnel_up=None,
    rebuild_sockets=None,
    create_error: BaseException | None = None,
    remote_probe=None,
    crash_limit: int = 2,
    tunnel_rebuild_limit: int | None = None,
):
    run_dir = tmp_path / "run"
    private = tmp_path / "private"
    (run_dir / "work").mkdir(parents=True)
    (private / "host").mkdir(parents=True)
    session_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    deadline = time.time() + 1800.0
    evals = SimpleNamespace(
        rows=lambda: [
            {
                "id": "e-cand1",
                "state": "scored",
                "dev_score": 0.91,
                "proxy_score": None,
                "delivery": format_probe_delivery({"probe_ok": True, "queue_prefix_invariant": True, "blackout_rows_checked": 5}),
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
        "host": "gpu03",
        "image_id": "sha256:abc",
        "session_id": session_id,
        "research_end": deadline,
        "submission_end": deadline + 600,
        "direction": 1,
        "box_stopped": True,
        "phase": "starting",
        "t0": t0,
    })
    docker = _FakeRemoteDocker(
        run_dir,
        session_id,
        turns,
        ssh=ssh,
        create_error=create_error,
        remote_probe=remote_probe,
    )
    pi = Pi("gpt-6-luna", "openai-responses", 200000, 16000, False)
    args = SimpleNamespace(
        gpu=False,
        owner_pid=12345,
        gpu_index=None,
        gpu_indices=None,
        gpus=1,
        limits=None,
        crash_limit=crash_limit,
        final_slots=1,
        tunnel_rebuild_limit=tunnel_rebuild_limit,
    )
    runner = Runner(
        host,
        docker,
        "traffic",
        pi,
        sockets or Path("/tmp/gen2-box.INIT0000"),
        tunnel_up or (lambda: True),
        args,
        {},
        rebuild_sockets=rebuild_sockets,
    )
    return runner, host, docker, run_dir, private, t0


def test_runner_persists_and_logs_box_start_or_watch_error_detail(tmp_path):
    err = RuntimeError(
        "Docker create failed: Error response from daemon:\n"
        "bind source path does not exist: /tmp/gen2-box.DEAD0000\x00 "
        "Authorization: Bearer sk-1234567890abcdef1234"
    )
    runner, host, _, run_dir, private, t0 = _make_runner(
        tmp_path,
        turns=[],
        ssh=(),
        create_error=err,
    )
    runner.run(t0)

    state = read_object(private / "RUN.json", "run state")
    assert state["research_stop"] == "box_start_or_watch_RuntimeError"
    assert state["research_stop_detail"].startswith("RuntimeError: Docker create failed: Error response from daemon:")
    assert "/tmp/gen2-box.DEAD0000" in state["research_stop_detail"]
    assert "\n" not in state["research_stop_detail"] and "\x00" not in state["research_stop_detail"]
    assert "sk-1234567890abcdef1234" not in state["research_stop_detail"]
    assert state["last_error"] == state["research_stop_detail"]
    assert host.last_error == state["research_stop_detail"]

    live_log = (run_dir / "LIVE_PROGRESS.log").read_text(encoding="utf-8")
    assert "[ERROR]" in live_log
    assert "box_start_or_watch_RuntimeError" in live_log
    assert "Docker create failed" in live_log


def test_runner_rebuilds_remote_sockets_when_remote_dir_missing_despite_live_ssh(tmp_path):
    """Exact NTL v0.1.2 scenario: ssh process stays alive, remote /tmp/gen2-box.* disappears after crash."""
    host_box = {}
    present_dirs = {Path("/tmp/gen2-box.OLD11111")}
    rebuild_calls = []

    class _MockTunnel:
        socket_names = ("host.sock", "model.sock")

        def __call__(self):
            return True

        def rebuild(self):
            new_dir = Path("/tmp/gen2-box.NEW22222")
            present_dirs.clear()
            present_dirs.add(new_dir)
            rebuild_calls.append(new_dir)
            return new_dir

    def remote_probe(args):
        cmd = args[-1]
        for d in present_dirs:
            if str(d) in cmd:
                return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=1, stdout="", stderr="")

    def vanish_remote_dir_on_turn1():
        present_dirs.clear()

    def finish_on_turn2():
        host_box["host"].request_finish("recovered after tunnel rebuild")

    turns = [
        {"rc": 1, "on_run": vanish_remote_dir_on_turn1},
        {"rc": 0, "on_run": finish_on_turn2},
    ]
    runner, host, docker, run_dir, private, t0 = _make_runner(
        tmp_path,
        turns,
        ssh=("ssh", "gpu03"),
        sockets=Path("/tmp/gen2-box.OLD11111"),
        tunnel_up=_MockTunnel(),
        remote_probe=remote_probe,
        crash_limit=2,
    )
    host_box["host"] = host
    runner.run(t0)

    assert len(rebuild_calls) == 1
    assert docker.created_sockets == [Path("/tmp/gen2-box.OLD11111"), Path("/tmp/gen2-box.NEW22222")]
    assert runner.sockets == Path("/tmp/gen2-box.NEW22222")

    state = read_object(private / "RUN.json", "run state")
    assert state["research_stop"] == "agent_finished"
    assert state["crashes"] == 1
    assert state["tunnel_rebuilds"] == 1
    assert host.last_error is None

    live_log = (run_dir / "LIVE_PROGRESS.log").read_text(encoding="utf-8")
    assert "[TUNNEL_REBUILD]" in live_log
    assert "trigger=pre_start" in live_log
    assert "/tmp/gen2-box.NEW22222" in live_log


def test_runner_recovers_from_control_tunnel_lost_and_enforces_rebuild_limit(tmp_path):
    # Case 1: Single control_tunnel_lost -> rebuilds tunnel and recovers to agent_finished
    host_box = {}
    alive = [True]
    rebuilt_paths = []

    class _RecoveringTunnel:
        socket_names = ("host.sock", "model.sock")

        def __call__(self):
            return alive[0]

        def rebuild(self):
            new_dir = Path(f"/tmp/gen2-box.REC{len(rebuilt_paths) + 1:05d}")
            rebuilt_paths.append(new_dir)
            alive[0] = True
            return new_dir

    def drop_tunnel():
        alive[0] = False

    def finish():
        host_box["host"].request_finish("done after tunnel recovery")

    runner, host, docker, run_dir, private, t0 = _make_runner(
        tmp_path / "recover",
        [{"rc": 0, "on_run": drop_tunnel}, {"rc": 0, "on_run": finish}],
        ssh=("ssh", "gpu03"),
        sockets=Path("/tmp/gen2-box.INIT0000"),
        tunnel_up=_RecoveringTunnel(),
        tunnel_rebuild_limit=2,
    )
    host_box["host"] = host
    runner.run(t0)

    assert len(rebuilt_paths) == 1
    assert docker.created_sockets == [Path("/tmp/gen2-box.INIT0000"), Path("/tmp/gen2-box.REC00001")]
    state = read_object(private / "RUN.json", "run state")
    assert state["research_stop"] == "agent_finished"
    assert state["tunnel_rebuilds"] == 1
    assert state.get("crashes", 0) == 0
    assert "[TUNNEL_REBUILD]" in (run_dir / "LIVE_PROGRESS.log").read_text(encoding="utf-8")

    # Case 2: Repeated control_tunnel_lost hits bounded limit (no infinite loop)
    alive2 = [True]
    rebuilt2 = []

    class _LoopingDropTunnel:
        socket_names = ("host.sock", "model.sock")

        def __call__(self):
            return alive2[0]

        def rebuild(self):
            new_dir = Path(f"/tmp/gen2-box.LIM{len(rebuilt2) + 1:05d}")
            rebuilt2.append(new_dir)
            alive2[0] = True
            return new_dir

    def drop2():
        alive2[0] = False

    runner2, host2, docker2, run_dir2, private2, t0_2 = _make_runner(
        tmp_path / "limit",
        [{"rc": 0, "on_run": drop2} for _ in range(6)],
        ssh=("ssh", "gpu03"),
        sockets=Path("/tmp/gen2-box.INIT0000"),
        tunnel_up=_LoopingDropTunnel(),
        tunnel_rebuild_limit=2,
    )
    runner2.run(t0_2)

    assert len(rebuilt2) == 2
    assert len(docker2.commands) == 3  # initial + 2 rebuilds, then stops on 3rd loss
    state2 = read_object(private2 / "RUN.json", "run state")
    assert state2["research_stop"] == "control_tunnel_lost"
    assert state2["tunnel_rebuilds"] == 2
    assert "rebuild limit (2) reached" in (state2.get("research_stop_detail") or "")
    assert "[ERROR]" in (run_dir2 / "LIVE_PROGRESS.log").read_text(encoding="utf-8")


def test_runner_control_tunnel_lost_rebuild_failure_logs_error_and_seals(tmp_path):
    alive = [True]

    class _FailingRebuildTunnel:
        socket_names = ("host.sock", "model.sock")

        def __call__(self):
            return alive[0]

        def rebuild(self):
            raise RuntimeError("box control tunnel failed")

    runner, host, _, run_dir, private, t0 = _make_runner(
        tmp_path,
        [{"rc": 0, "on_run": lambda: alive.__setitem__(0, False)}],
        ssh=("ssh", "gpu03"),
        tunnel_up=_FailingRebuildTunnel(),
    )
    runner.run(t0)

    state = read_object(private / "RUN.json", "run state")
    assert state["research_stop"] == "control_tunnel_lost"
    assert state["research_stop_detail"] == "RuntimeError: box control tunnel failed"
    assert state["last_error"] == "RuntimeError: box control tunnel failed"
    assert host.last_error == "RuntimeError: box control tunnel failed"
    assert "[ERROR]" in (run_dir / "LIVE_PROGRESS.log").read_text(encoding="utf-8")


def test_runner_local_worker_skips_remote_socket_probe(tmp_path):
    host_box = {}
    runner, host, docker, _, private, t0 = _make_runner(
        tmp_path,
        [{"rc": 0, "on_run": lambda: host_box["host"].request_finish("local ok")}],
        ssh=(),
    )
    host_box["host"] = host
    runner.run(t0)

    assert not any(call[:2] == ("sh", "-c") and "test -S" in call[-1] for call in docker.read_calls)
    assert read_object(private / "RUN.json", "run state")["research_stop"] == "agent_finished"


def test_runner_rebuilds_when_tunnel_dies_between_crash_and_restart(tmp_path):
    """If ssh exits while stop() is running after native_crashed, loop top rebuilds via rebuild_sockets."""
    host_box = {}
    alive = [True]
    rebuilt = []

    def rebuild_cb():
        new_dir = Path("/tmp/gen2-box.RACE0001")
        rebuilt.append(new_dir)
        alive[0] = True
        return new_dir

    runner, host, docker, run_dir, private, t0 = _make_runner(
        tmp_path,
        [
            {"rc": 1},
            {"rc": 0, "on_run": lambda: host_box["host"].request_finish("recovered after race")},
        ],
        ssh=("ssh", "gpu03"),
        sockets=Path("/tmp/gen2-box.INIT0000"),
        tunnel_up=lambda: alive[0],
        rebuild_sockets=rebuild_cb,
        crash_limit=2,
    )
    host_box["host"] = host
    orig_stop = docker.stop

    def stop_and_drop_tunnel(container):
        if len(docker.commands) == 1:
            alive[0] = False
        return orig_stop(container)

    docker.stop = stop_and_drop_tunnel
    runner.run(t0)

    assert rebuilt == [Path("/tmp/gen2-box.RACE0001")]
    assert docker.created_sockets == [Path("/tmp/gen2-box.INIT0000"), Path("/tmp/gen2-box.RACE0001")]
    state = read_object(private / "RUN.json", "run state")
    assert state["research_stop"] == "agent_finished"
    assert state["crashes"] == 1
    assert state["tunnel_rebuilds"] == 1
    assert "[TUNNEL_REBUILD]" in (run_dir / "LIVE_PROGRESS.log").read_text(encoding="utf-8")
