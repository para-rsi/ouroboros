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
    runner._tunnel_rebuild_retry_delays = (0.0,)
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


# ==============================================================================
# 4. Codex Review Findings Regression Suite (Findings #1-#6 + Minor #1)
# ==============================================================================

def test_runner_watch_heartbeat_recovers_when_remote_sockets_vanish_mid_run(tmp_path):
    """Finding #1A: SSH alive + container stays running while remote sockets vanish -> watch() heartbeat recovers."""
    host_box = {}
    present_dirs = {Path("/tmp/gen2-box.OLD11111")}
    rebuilt = []

    class _MockTunnel:
        socket_names = ("host.sock", "model.sock")

        def __call__(self):
            return True

        def rebuild(self, *, timeout=None):
            new_dir = Path("/tmp/gen2-box.NEW22222")
            present_dirs.clear()
            present_dirs.add(new_dir)
            rebuilt.append(new_dir)
            return new_dir

    def remote_probe(args):
        cmd = args[-1]
        for d in present_dirs:
            if str(d) in cmd:
                return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=1, stdout="", stderr="")

    class _AliveThenStopProc:
        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            pass

    runner, host, docker, run_dir, private, t0 = _make_runner(
        tmp_path,
        [
            {"rc": 0},
            {"rc": 0, "on_run": lambda: host_box["host"].request_finish("recovered from watch heartbeat")},
        ],
        ssh=("ssh", "gpu03"),
        sockets=Path("/tmp/gen2-box.OLD11111"),
        tunnel_up=_MockTunnel(),
        remote_probe=remote_probe,
        crash_limit=0,
    )
    host_box["host"] = host
    orig_attach = docker.attach

    def attach_with_vanishing_socket(container, log):
        if docker._turn_idx == 0:
            # First container stays alive (poll() is None), remote dir vanishes mid-run!
            docker._turn_idx += 1
            present_dirs.clear()
            return _AliveThenStopProc()
        return orig_attach(container, log)

    docker.attach = attach_with_vanishing_socket
    runner.run(t0)

    assert rebuilt == [Path("/tmp/gen2-box.NEW22222")]
    assert docker.created_sockets == [Path("/tmp/gen2-box.OLD11111"), Path("/tmp/gen2-box.NEW22222")]
    state = read_object(private / "RUN.json", "run state")
    assert state["research_stop"] == "agent_finished"
    assert state["tunnel_rebuilds"] == 1
    assert "[TUNNEL_REBUILD]" in (run_dir / "LIVE_PROGRESS.log").read_text(encoding="utf-8")


def test_runner_docker_create_race_reprobes_releases_lease_and_recovers(tmp_path):
    """Finding #1B: Remote dir vanishes between pre-start probe and docker.create -> re-probe, release GPU lease, rebuild."""
    from integrations.gen2_thin._gpu import Card, GpuContract, GpuLedger

    host_box = {}
    present_dirs = {Path("/tmp/gen2-box.OLD11111")}
    rebuilt = []
    ledger = GpuLedger(tmp_path / "gpu-sched.json")

    class _MockTunnel:
        socket_names = ("host.sock", "model.sock")

        def __call__(self):
            return True

        def rebuild(self, *, timeout=None):
            new_dir = Path("/tmp/gen2-box.NEW22222")
            present_dirs.clear()
            present_dirs.add(new_dir)
            rebuilt.append(new_dir)
            return new_dir

    def remote_probe(args):
        cmd = args[-1]
        for d in present_dirs:
            if str(d) in cmd:
                return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=1, stdout="", stderr="")

    runner, host, docker, run_dir, private, t0 = _make_runner(
        tmp_path,
        [{"rc": 0, "on_run": lambda: host_box["host"].request_finish("recovered from create race")}],
        ssh=("ssh", "gpu03"),
        sockets=Path("/tmp/gen2-box.OLD11111"),
        tunnel_up=_MockTunnel(),
        remote_probe=remote_probe,
        crash_limit=0,
    )
    host_box["host"] = host
    runner.args.gpu = True
    runner.ledger = ledger
    runner.gpu_contract = GpuContract(min_free_gib=10.0)
    docker.gpu_inventory = lambda: {0: Card(0, "GPU-1111", "NVIDIA RTX 4090", 24576, 24000, 0)}
    docker.inspect = lambda cid: "removed"

    orig_create = docker.create
    create_calls = [0]

    def racing_create(name, command, **kwargs):
        create_calls[0] += 1
        if create_calls[0] == 1:
            # Simulate directory vanishing between pre-start probe and docker create
            present_dirs.clear()
            raise RuntimeError("Docker create failed: bind source path does not exist: /tmp/gen2-box.OLD11111")
        return orig_create(name, command, **kwargs)

    docker.create = racing_create
    runner.run(t0)

    assert create_calls[0] == 2
    assert rebuilt == [Path("/tmp/gen2-box.NEW22222")]
    assert docker.created_sockets == [Path("/tmp/gen2-box.NEW22222")]
    active_res, _ = ledger.snapshot()
    assert active_res == []
    state = read_object(private / "RUN.json", "run state")
    assert state["research_stop"] == "agent_finished"
    assert state["tunnel_rebuilds"] == 1
    assert "trigger=docker_create" in (run_dir / "LIVE_PROGRESS.log").read_text(encoding="utf-8")


def test_runner_native_crashed_at_crash_limit_recovers_only_when_sockets_unhealthy(tmp_path):
    """Finding #1C: Exhausted crash_limit still recovers via tunnel rebuild if remote sockets disappeared."""
    host_box = {}
    present_dirs = {Path("/tmp/gen2-box.OLD11111")}
    rebuilt = []

    class _MockTunnel:
        socket_names = ("host.sock", "model.sock")

        def __call__(self):
            return True

        def rebuild(self, *, timeout=None):
            new_dir = Path("/tmp/gen2-box.NEW22222")
            present_dirs.clear()
            present_dirs.add(new_dir)
            rebuilt.append(new_dir)
            return new_dir

    def remote_probe(args):
        cmd = args[-1]
        for d in present_dirs:
            if str(d) in cmd:
                return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=1, stdout="", stderr="")

    runner, host, docker, run_dir, private, t0 = _make_runner(
        tmp_path / "recover",
        [
            {"rc": 1, "on_run": lambda: present_dirs.clear()},
            {"rc": 0, "on_run": lambda: host_box["host"].request_finish("recovered at crash limit")},
        ],
        ssh=("ssh", "gpu03"),
        sockets=Path("/tmp/gen2-box.OLD11111"),
        tunnel_up=_MockTunnel(),
        remote_probe=remote_probe,
        crash_limit=0,
    )
    host_box["host"] = host
    runner.run(t0)

    assert rebuilt == [Path("/tmp/gen2-box.NEW22222")]
    state = read_object(private / "RUN.json", "run state")
    assert state["research_stop"] == "agent_finished"
    assert state["tunnel_rebuilds"] == 1
    assert state.get("crashes", 0) == 0

    # Contrast: crash_limit=0 with healthy sockets stays native_crashed with 0 rebuilds
    rebuilt_healthy = []

    class _HealthyTunnel:
        socket_names = ("host.sock", "model.sock")

        def __call__(self):
            return True

        def rebuild(self, *, timeout=None):
            rebuilt_healthy.append(True)
            return Path("/tmp/gen2-box.NEVER000")

    runner_h, _, _, _, private_h, t0_h = _make_runner(
        tmp_path / "healthy-crash",
        [{"rc": 1}],
        ssh=("ssh", "gpu03"),
        sockets=Path("/tmp/gen2-box.OK000000"),
        tunnel_up=_HealthyTunnel(),
        crash_limit=0,
    )
    runner_h.run(t0_h)
    assert rebuilt_healthy == []
    assert read_object(private_h / "RUN.json", "run state")["research_stop"] == "native_crashed"


def test_runner_pre_start_rebuild_past_deadline_or_stop_never_creates_or_attaches(tmp_path):
    """Finding #2: Re-check deadline and stop_event after probe/rebuild and before create/attach."""
    import threading

    # Subcase A: Deadline expires during pre-start rebuild -> never calls docker.create or attach
    observed_timeouts = []
    alive = [False]

    def slow_rebuild(*, timeout=None):
        observed_timeouts.append(timeout)
        time.sleep(0.3)
        alive[0] = True
        return Path("/tmp/gen2-box.LATE0001")

    runner_d, host_d, docker_d, _, private_d, t0_d = _make_runner(
        tmp_path / "deadline",
        [],
        ssh=("ssh", "gpu03"),
        tunnel_up=lambda: alive[0],
        rebuild_sockets=slow_rebuild,
    )
    host_d.deadline = time.time() + 0.2
    runner_d.run(t0_d)

    assert len(observed_timeouts) == 1 and observed_timeouts[0] is not None and observed_timeouts[0] <= 0.25
    assert docker_d.commands == []
    assert read_object(private_d / "RUN.json", "run state")["research_stop"] == "research_deadline"

    # Subcase B: stop_event set during pre-start rebuild -> never calls docker.create or attach
    stop_ev = threading.Event()
    alive_s = [True]

    def rebuild_sets_stop(*, timeout=None):
        stop_ev.set()
        return Path("/tmp/gen2-box.STOP0001")

    runner_s, _, docker_s, _, private_s, t0_s = _make_runner(
        tmp_path / "stop-in-rebuild",
        [],
        ssh=("ssh", "gpu03"),
        tunnel_up=lambda: alive_s[0],
        rebuild_sockets=rebuild_sets_stop,
        remote_probe=lambda args: SimpleNamespace(returncode=1, stdout="", stderr=""),
    )
    runner_s.stop_event = stop_ev
    runner_s.run(t0_s)

    assert docker_s.commands == []
    assert read_object(private_s / "RUN.json", "run state")["research_stop"] == "owner_stop_requested"

    # Subcase C: stop_event set during docker.create -> never calls attach, stops/removes container cleanly
    stop_ev_c = threading.Event()
    attach_called = [False]
    stopped_containers = []
    runner_c, _, docker_c, _, private_c, t0_c = _make_runner(
        tmp_path / "stop-in-create",
        [],
        ssh=(),
    )
    runner_c.stop_event = stop_ev_c
    orig_create = docker_c.create

    def create_sets_stop(name, command, **kwargs):
        cid = orig_create(name, command, **kwargs)
        stop_ev_c.set()
        return cid

    def fail_if_attached(container, log):
        attach_called[0] = True
        raise AssertionError("attach must not be called after stop_event is set")

    def track_stop(container):
        stopped_containers.append(container)
        return "not_running"

    docker_c.create = create_sets_stop
    docker_c.attach = fail_if_attached
    docker_c.stop = track_stop
    runner_c.run(t0_c)

    assert attach_called[0] is False
    assert len(stopped_containers) == 1
    assert read_object(private_c / "RUN.json", "run state")["research_stop"] == "owner_stop_requested"


def test_reverse_sockets_rebuild_clamps_ssh_timeouts_to_budget(monkeypatch, tmp_path):
    """Finding #2B: _ReverseSocketTunnel.rebuild(timeout=...) clamps mktemp and readiness probe timeouts."""
    local_dir = tmp_path / "socks"
    local_dir.mkdir()
    (local_dir / "host.sock").write_text("", encoding="utf-8")

    mktemp_timeouts = []
    probe_timeouts = []
    folders = ["/tmp/gen2-box.BUD00001", "/tmp/gen2-box.BUD00002"]
    idx = [0]

    class _SlowReadyProc:
        def __init__(self):
            self.alive = True

        def poll(self):
            return None if self.alive else 0

        def terminate(self):
            self.alive = False

        def wait(self, timeout=None):
            return 0

    def fake_check_output(cmd, **kwargs):
        mktemp_timeouts.append(kwargs.get("timeout"))
        out = folders[idx[0]]
        idx[0] += 1
        return out + "\n"

    def fake_run(cmd, **kwargs):
        if cmd[-1].startswith("rm -rf -- "):
            return SimpleNamespace(returncode=0)
        probe_timeouts.append(kwargs.get("timeout"))
        # First open succeeds immediately; second open (rebuild) never becomes ready so deadline clamps it.
        return SimpleNamespace(returncode=0 if idx[0] == 1 else 1)

    monkeypatch.setattr(thin_control_plane.subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(thin_control_plane.subprocess, "Popen", lambda *a, **kw: _SlowReadyProc())
    monkeypatch.setattr(thin_control_plane.subprocess, "run", fake_run)

    with thin_control_plane.reverse_sockets(local_dir, ("/usr/bin/ssh", "user@gpu03")) as (_, tunnel_up):
        started = time.monotonic()
        with pytest.raises(TimeoutError, match="deadline exceeded"):
            tunnel_up.rebuild(timeout=0.35)
        elapsed = time.monotonic() - started
        assert elapsed < 2.0
        assert mktemp_timeouts[-1] <= 0.35
        assert probe_timeouts[-1] <= 0.35


def test_late_ssh_recovery_outer_verifier_releases_gpu_lease_and_preserves_stop_reason(monkeypatch, tmp_path):
    """Finding #3: Real GpuLedger lease released by outer cleanup when SSH recovers late; research_stop preserved."""
    from integrations.gen2_thin._gpu import Card, GpuContract, GpuLedger
    from scripts import gen2_run

    ledger = GpuLedger(tmp_path / "gpu-sched.json")
    alive = [True]
    ssh_recovered = [False]

    runner, host, docker, run_dir, private, t0 = _make_runner(
        tmp_path,
        [{"rc": 0, "on_run": lambda: alive.__setitem__(0, False)}],
        ssh=("ssh", "gpu03"),
        tunnel_up=lambda: alive[0],
        rebuild_sockets=None,
    )
    runner.args.gpu = True
    runner.ledger = ledger
    runner.gpu_contract = GpuContract(min_free_gib=10.0)
    docker.gpu_inventory = lambda: {0: Card(0, "GPU-1111", "NVIDIA RTX 4090", 24576, 24000, 0)}
    docker.inspect = lambda cid: "removed" if ssh_recovered[0] else "unknown"
    docker.stop = lambda cid: "removed" if ssh_recovered[0] else "unknown"

    with pytest.raises(RuntimeError, match="container stop is unverified"):
        runner.run(t0)

    # Before SSH recovery: active lease remains fail-closed, and original research_stop is preserved
    active_before, _ = ledger.snapshot()
    assert len(active_before) == 1
    fault_state = read_object(private / "RUN.json", "run state")
    assert fault_state["phase"] == "fault"
    assert fault_state["box_stopped"] is False
    assert fault_state["research_stop"] == "control_tunnel_lost"
    assert fault_state["cleanup_error"] == "docker_stop_unverified"
    assert fault_state["container_name"] and fault_state["container_id"] and fault_state["lease"]

    # Fail-closed check if outer verifier runs while SSH is still down
    monkeypatch.setattr(gen2_run, "_verify_container_stopped_and_removed", lambda d, c: ssh_recovered[0])
    still_fault = gen2_run._finalize_outer_container_cleanup(
        docker=docker,
        ledger=ledger,
        state_path=private / "RUN.json",
        runner=runner,
        host=host,
        run_name=run_dir.name,
        worker_host="gpu03",
        consumer_alive=False,
    )
    assert still_fault["box_stopped"] is False
    assert len(ledger.snapshot()[0]) == 1

    # SSH recovers late -> outer verifier confirms removed -> releases GpuLedger lease & preserves research_stop
    ssh_recovered[0] = True
    final_state = gen2_run._finalize_outer_container_cleanup(
        docker=docker,
        ledger=ledger,
        state_path=private / "RUN.json",
        runner=runner,
        host=host,
        run_name=run_dir.name,
        worker_host="gpu03",
        consumer_alive=False,
    )
    active_after, _ = ledger.snapshot()
    assert active_after == []
    assert final_state["box_stopped"] is True
    assert final_state["container_name"] is None
    assert final_state["container_id"] is None
    assert final_state["lease"] is None
    assert final_state["research_stop"] == "control_tunnel_lost"
    assert final_state["cleanup_error"] == "docker_stop_unverified"
    assert final_state["cleanup_verified_by_outer"] is True


def test_blocking_help_preserved_across_tunnel_loss_and_rebuild(tmp_path):
    """Finding #4A: Tunnel drop during blocking_help must not launch box 2 before reply/expiry."""
    import threading

    host_box = {}
    alive = [True]
    rebuilt = []
    reply_written_at = [0.0]
    box_start_times = []

    class _MockTunnel:
        socket_names = ("host.sock", "model.sock")

        def __call__(self):
            return alive[0]

        def rebuild(self, *, timeout=None):
            new_dir = Path("/tmp/gen2-box.HLP00001")
            rebuilt.append(new_dir)
            alive[0] = True
            return new_dir

    def request_help_and_drop():
        resp = host_box["host"].dispatch("help", {"reason": "need guidance", "timeout_sec": 120, "blocking": True})
        rid = resp["request_id"]
        alive[0] = False

        def reply_later():
            time.sleep(0.25)
            reply_written_at[0] = time.time()
            write_object(host_box["host"].help / f"{rid}.reply.json", {"id": rid, "reply": "go ahead"})

        threading.Thread(target=reply_later, daemon=True).start()

    runner, host, docker, _, private, t0 = _make_runner(
        tmp_path / "drop-before-watch",
        [
            {"rc": 0, "on_run": request_help_and_drop},
            {"rc": 0, "on_run": lambda: host_box["host"].request_finish("after help reply")},
        ],
        ssh=("ssh", "gpu03"),
        tunnel_up=_MockTunnel(),
    )
    host_box["host"] = host
    orig_create = docker.create

    def timed_create(name, command, **kwargs):
        box_start_times.append(time.time())
        return orig_create(name, command, **kwargs)

    docker.create = timed_create
    runner.run(t0)

    assert len(rebuilt) == 1
    assert len(box_start_times) == 2
    assert reply_written_at[0] > 0.0
    assert box_start_times[1] >= reply_written_at[0]
    state = read_object(private / "RUN.json", "run state")
    assert state["research_stop"] == "agent_finished"
    assert state.get("blocking_help") is None

    # Subcase B: watch() returns reattach(help), then SSH drops during stop("reattach") before reply arrives
    host_box2 = {}
    alive2 = [True]
    rebuilt2 = []
    reply_written_at2 = [0.0]
    box_start_times2 = []
    dropped_on_stop = [False]

    class _MockTunnel2:
        socket_names = ("host.sock", "model.sock")

        def __call__(self):
            return alive2[0]

        def rebuild(self, *, timeout=None):
            new_dir = Path("/tmp/gen2-box.HLP00002")
            rebuilt2.append(new_dir)
            alive2[0] = True
            return new_dir

    def request_help_only():
        resp = host_box2["host"].dispatch("help", {"reason": "need guidance 2", "timeout_sec": 120, "blocking": True})
        rid = resp["request_id"]

        def reply_later2():
            time.sleep(0.25)
            reply_written_at2[0] = time.time()
            write_object(host_box2["host"].help / f"{rid}.reply.json", {"id": rid, "reply": "go ahead 2"})

        threading.Thread(target=reply_later2, daemon=True).start()

    runner2, host2, docker2, _, private2, t0_2 = _make_runner(
        tmp_path / "drop-during-stop",
        [
            {"rc": 0, "on_run": request_help_only},
            {"rc": 0, "on_run": lambda: host_box2["host"].request_finish("after help reply 2")},
        ],
        ssh=("ssh", "gpu03"),
        tunnel_up=_MockTunnel2(),
    )
    host_box2["host"] = host2
    orig_create2 = docker2.create
    orig_stop2 = docker2.stop

    def timed_create2(name, command, **kwargs):
        box_start_times2.append(time.time())
        return orig_create2(name, command, **kwargs)

    def stop_drops_tunnel(container):
        if len(box_start_times2) == 1 and not dropped_on_stop[0]:
            dropped_on_stop[0] = True
            alive2[0] = False
        return orig_stop2(container)

    docker2.create = timed_create2
    docker2.stop = stop_drops_tunnel
    runner2.run(t0_2)

    assert len(rebuilt2) == 1
    assert len(box_start_times2) == 2
    assert reply_written_at2[0] > 0.0
    assert box_start_times2[1] >= reply_written_at2[0]
    state2 = read_object(private2 / "RUN.json", "run state")
    assert state2["research_stop"] == "agent_finished"
    assert state2.get("blocking_help") is None


def test_quota_pause_preserved_across_tunnel_loss_and_rebuild(tmp_path):
    """Finding #4B: Tunnel drop during low-quota policy=pause must keep waiting until original pause_until."""
    host_box = {}
    alive = [True]
    rebuilt = []
    box_start_times = []
    pause_until = [0.0]
    dropped_once = [False]

    class _MockTunnel:
        socket_names = ("host.sock", "model.sock")

        def __call__(self):
            return alive[0]

        def rebuild(self, *, timeout=None):
            new_dir = Path("/tmp/gen2-box.QTA00001")
            rebuilt.append(new_dir)
            alive[0] = True
            return new_dir

    class _FakeSub:
        def quota(self):
            if pause_until[0] and time.time() < pause_until[0]:
                return {"low": True, "policy": "pause", "pause_until": pause_until[0]}
            return {"low": False, "policy": "pause", "pause_until": 0.0}

    def trigger_low_quota():
        pause_until[0] = time.time() + 0.35

    runner, host, docker, _, private, t0 = _make_runner(
        tmp_path,
        [
            {"rc": 0, "on_run": trigger_low_quota},
            {"rc": 0, "on_run": lambda: host_box["host"].request_finish("after quota wait")},
        ],
        ssh=("ssh", "gpu03"),
        tunnel_up=_MockTunnel(),
    )
    host_box["host"] = host
    host.subscription = _FakeSub()
    orig_create = docker.create
    orig_stop = docker.stop

    def timed_create(name, command, **kwargs):
        box_start_times.append(time.time())
        return orig_create(name, command, **kwargs)

    def stop_drops_tunnel_once(container):
        if len(box_start_times) == 1 and not dropped_once[0]:
            dropped_once[0] = True
            alive[0] = False
        return orig_stop(container)

    docker.create = timed_create
    docker.stop = stop_drops_tunnel_once
    runner.run(t0)

    assert len(rebuilt) == 1
    assert len(box_start_times) == 2
    assert box_start_times[1] >= pause_until[0]
    state = read_object(private / "RUN.json", "run state")
    assert state["research_stop"] == "agent_finished"
    assert state.get("quota_pause_until") is None


def test_reverse_sockets_retries_failed_remote_rm_on_reconnect_and_close(monkeypatch, tmp_path):
    """Finding #5: Remote rm returning SSH rc=255 is tracked and cleaned on reconnect or final close."""
    local_dir = tmp_path / "socks"
    local_dir.mkdir()
    (local_dir / "host.sock").write_text("", encoding="utf-8")

    # Case 1: rm fails (rc=255) during rebuild close, then succeeds on reconnect flush after new tunnel opens
    folders = ["/tmp/gen2-box.OLD11111", "/tmp/gen2-box.NEW22222"]
    idx = [0]
    rm_attempts: list[tuple[str, int]] = []
    fail_first_old_rm = [True]

    class _FakeProc2:
        def __init__(self):
            self.alive = True

        def poll(self):
            return None if self.alive else 0

        def terminate(self):
            self.alive = False

        def wait(self, timeout=None):
            return 0

    def fake_check_output(cmd, **kwargs):
        out = folders[idx[0]]
        idx[0] += 1
        return out + "\n"

    def fake_run(cmd, **kwargs):
        remote_cmd = cmd[-1]
        if remote_cmd.startswith("rm -rf -- "):
            target = remote_cmd.split("rm -rf -- ", 1)[1].strip("'\"")
            if target == "/tmp/gen2-box.OLD11111" and fail_first_old_rm[0]:
                fail_first_old_rm[0] = False
                rm_attempts.append((target, 255))
                return SimpleNamespace(returncode=255)
            rm_attempts.append((target, 0))
            return SimpleNamespace(returncode=0)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(thin_control_plane.subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(thin_control_plane.subprocess, "Popen", lambda *a, **kw: _FakeProc2())
    monkeypatch.setattr(thin_control_plane.subprocess, "run", fake_run)

    with thin_control_plane.reverse_sockets(local_dir, ("/usr/bin/ssh", "user@gpu03")) as (f1, tunnel_up):
        assert f1 == Path("/tmp/gen2-box.OLD11111")
        f2 = tunnel_up.rebuild()
        assert f2 == Path("/tmp/gen2-box.NEW22222")
        assert tunnel_up.pending_cleanup == ()
        assert rm_attempts == [
            ("/tmp/gen2-box.OLD11111", 255),
            ("/tmp/gen2-box.OLD11111", 0),
        ]
    assert rm_attempts[-1] == ("/tmp/gen2-box.NEW22222", 0)

    # Case 2: OLD11111 fails twice during rebuild, stays pending, then cleaned on final close()
    folders2 = ["/tmp/gen2-box.OLD33333", "/tmp/gen2-box.NEW44444"]
    idx2 = [0]
    rm_attempts2: list[tuple[str, int]] = []
    fail_count = [2]

    def fake_check_output2(cmd, **kwargs):
        out = folders2[idx2[0]]
        idx2[0] += 1
        return out + "\n"

    def fake_run2(cmd, **kwargs):
        remote_cmd = cmd[-1]
        if remote_cmd.startswith("rm -rf -- "):
            target = remote_cmd.split("rm -rf -- ", 1)[1].strip("'\"")
            if target == "/tmp/gen2-box.OLD33333" and fail_count[0] > 0:
                fail_count[0] -= 1
                rm_attempts2.append((target, 255))
                return SimpleNamespace(returncode=255)
            rm_attempts2.append((target, 0))
            return SimpleNamespace(returncode=0)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(thin_control_plane.subprocess, "check_output", fake_check_output2)
    monkeypatch.setattr(thin_control_plane.subprocess, "run", fake_run2)

    with thin_control_plane.reverse_sockets(local_dir, ("/usr/bin/ssh", "user@gpu03")) as (_, tunnel_up2):
        tunnel_up2.rebuild()
        assert tunnel_up2.pending_cleanup == (Path("/tmp/gen2-box.OLD33333"),)
    assert tunnel_up2.pending_cleanup == ()
    assert ("/tmp/gen2-box.NEW44444", 0) in rm_attempts2
    assert ("/tmp/gen2-box.OLD33333", 0) in rm_attempts2


def test_shared_outputs_mask_private_paths_docker_config_and_timeout_cmd(tmp_path):
    """Finding #6: Mask Host private paths, Docker credential config paths, and TimeoutExpired cmdlines."""
    # 1. box.py masks Docker client credential config paths while keeping /tmp/gen2-box.*
    class _FakeReadDocker(Docker):
        def __init__(self, result):
            super().__init__("gen2-dev:full")
            self._result = result

        def read(self, args, timeout=15):
            return self._result

    stderr = (
        "WARNING: Error loading config file: /home/alice/.docker/config.json: permission denied; "
        "DOCKER_CONFIG=/root/.secret-docker; bind missing /tmp/gen2-box.KEEP1234"
    )
    dk = _FakeReadDocker(SimpleNamespace(returncode=125, stderr=stderr, stdout=""))
    with pytest.raises(RuntimeError) as dk_exc:
        dk.call("create")
    dk_msg = str(dk_exc.value)
    assert "/home/alice/.docker/config.json" not in dk_msg
    assert "/root/.secret-docker" not in dk_msg
    assert "[docker-config]" in dk_msg
    assert "DOCKER_CONFIG=[REDACTED]" in dk_msg
    assert "/tmp/gen2-box.KEEP1234" in dk_msg

    # 2. Runner masks Host private root (RUN.json path) in LIVE_PROGRESS.log, BOARD_SUMMARY.json, and RUN.json
    runner_p, host_p, _, run_p, private_p, t0_p = _make_runner(
        tmp_path / "perm",
        [],
        ssh=(),
        create_error=PermissionError(13, "Permission denied", str(tmp_path / "perm/private/RUN.json")),
    )
    runner_p.run(t0_p)

    live_log = (run_p / "LIVE_PROGRESS.log").read_text(encoding="utf-8")
    board = read_object(run_p / "BOARD_SUMMARY.json", "board")
    state = read_object(private_p / "RUN.json", "run state")
    for text in (live_log, str(board.get("last_error") or ""), state["research_stop_detail"], state["last_error"]):
        assert str(private_p) not in text
        assert "RUN.json" not in text
        assert "[host-private]" in text

    # 3. subprocess.TimeoutExpired logs only op name & timeout, never full argv with private paths
    to_err = subprocess.TimeoutExpired(
        cmd=["/usr/bin/ssh", "-i", str(tmp_path / "to/private/id_ed25519"), "user@gpu03", "docker create /mnt/zt/local/gen2-private/secret"],
        timeout=15,
    )
    runner_t, host_t, _, run_t, private_t, t0_t = _make_runner(
        tmp_path / "to",
        [],
        ssh=(),
        create_error=to_err,
    )
    runner_t.run(t0_t)

    state_t = read_object(private_t / "RUN.json", "run state")
    live_t = (run_t / "LIVE_PROGRESS.log").read_text(encoding="utf-8")
    assert state_t["research_stop"] == "box_start_or_watch_TimeoutExpired"
    assert state_t["research_stop_detail"] == "TimeoutExpired: ssh timed out after 15s"
    assert "id_ed25519" not in live_t and "gen2-private" not in live_t


def test_minor1_ssh_255_distinct_detail_and_unified_limit_stop_reason(tmp_path):
    """Minor #1: Distinguish SSH rc=255 from missing dir, and unify rebuild-limit stop reason as control_tunnel_lost."""
    class _AliveTunnel:
        socket_names = ("host.sock", "model.sock")

        def __call__(self):
            return True

        def rebuild(self, *, timeout=None):
            raise AssertionError("should not rebuild when tunnel_rebuild_limit=0")

    runner, _, _, run_dir, private, t0 = _make_runner(
        tmp_path,
        [],
        ssh=("ssh", "gpu03"),
        tunnel_up=_AliveTunnel(),
        remote_probe=lambda args: SimpleNamespace(returncode=255, stdout="", stderr="Connection reset"),
        tunnel_rebuild_limit=0,
    )
    runner.run(t0)

    state = read_object(private / "RUN.json", "run state")
    assert state["research_stop"] == "control_tunnel_lost"
    assert "ssh_transport_error:rc=255" in state["research_stop_detail"]
    assert "remote_sockets_missing" not in state["research_stop_detail"]
    assert "[ERROR]" in (run_dir / "LIVE_PROGRESS.log").read_text(encoding="utf-8")
