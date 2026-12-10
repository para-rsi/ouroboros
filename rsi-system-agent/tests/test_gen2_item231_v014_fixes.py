"""Regression tests for Item #231 (gen2_thin v0.1.4):

1. native_finished(rc): reverse-chunk scan past >2 MiB trailing agent_end lines
   with fast-skip and strict self.log_offset boundary.
2. Tunnel rebuild resilience: DEFAULT_TUNNEL_REBUILD_LIMIT == 5 and default
   backoff schedule (5.0, 15.0, 30.0, 60.0), interruptible by stop_event / deadline.
3. Fail-closed GEN2_CONTROL_PLANE_HOST opt-in in _control_plane.py & retention.py.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest

from integrations.gen2_thin import __version__ as GEN2_THIN_VERSION
from integrations.gen2_thin import _control_plane as cp
from integrations.gen2_thin._errors import PreflightBlocked
from integrations.gen2_thin._gpu import SITES
from integrations.gen2_thin import runner as runner_mod
from integrations.gen2_thin.runner import (
    DEFAULT_TUNNEL_REBUILD_LIMIT,
    DEFAULT_TUNNEL_REBUILD_RETRY_DELAYS,
    Runner,
    _LoopAbort,
)


def _bare_runner(private: Path, *, log_offset: int = 0) -> Runner:
    r = object.__new__(Runner)
    r.host = SimpleNamespace(private=private)
    r.log_offset = log_offset
    return r


def _big_agent_end_line(target_bytes: int = int(3.5 * 1024 * 1024)) -> bytes:
    """Build a valid Pi-style agent_end JSONL line exceeding the old 2 MiB tail seek."""
    prefix = b'{"type":"agent_end","messages":[{"role":"assistant","content":"'
    suffix = b'"}]}\n'
    pad_len = max(1, target_bytes - len(prefix) - len(suffix))
    line = prefix + (b"x" * pad_len) + suffix
    assert len(line) >= target_bytes
    assert b"message_end" not in line
    return line


# ==============================================================================
# Bug 1: native_finished(rc) reverse-chunk scan past >2 MiB agent_end lines
# ==============================================================================


def test_bug1_native_finished_handles_3_5_mib_trailing_agent_end_line(tmp_path, monkeypatch):
    log = tmp_path / "pi.log"
    msg_stop = json.dumps(
        {"type": "message_end", "message": {"role": "assistant", "stopReason": "stop"}}
    ).encode() + b"\n"
    big_agent_end = _big_agent_end_line(int(3.5 * 1024 * 1024))
    log.write_bytes(msg_stop + big_agent_end)

    # Verify multi-megabyte agent_end line is fast-skipped without json.loads
    loaded_sizes: list[int] = []
    real_loads = json.loads

    def _spy_loads(raw, *args, **kwargs):
        loaded_sizes.append(len(raw))
        return real_loads(raw, *args, **kwargs)

    monkeypatch.setattr(runner_mod.json, "loads", _spy_loads)

    r = _bare_runner(tmp_path, log_offset=0)
    assert r.native_finished(0) is True
    assert loaded_sizes == [len(msg_stop) - 1]  # only message_end parsed, 3.5 MiB line skipped!

    # end_turn also counts as finished; non-zero rc always returns False
    msg_end_turn = json.dumps(
        {"type": "message_end", "message": {"role": "assistant", "stopReason": "end_turn"}}
    ).encode() + b"\n"
    log.write_bytes(msg_end_turn + big_agent_end)
    assert r.native_finished(0) is True
    assert r.native_finished(1) is False


def test_bug1_native_finished_error_before_3_5_mib_line_returns_false(tmp_path):
    log = tmp_path / "pi.log"
    earlier_stop = json.dumps(
        {"type": "message_end", "message": {"role": "assistant", "stopReason": "stop"}}
    ).encode() + b"\n"
    latest_error = json.dumps(
        {"type": "message_end", "message": {"role": "assistant", "stopReason": "error"}}
    ).encode() + b"\n"
    big_agent_end = _big_agent_end_line(int(3.5 * 1024 * 1024))
    log.write_bytes(earlier_stop + latest_error + big_agent_end)

    r = _bare_runner(tmp_path, log_offset=0)
    assert r.native_finished(0) is False


def test_bug1_native_finished_strictly_respects_log_offset_boundary(tmp_path):
    log = tmp_path / "pi.log"
    turn1 = (
        json.dumps({"type": "message_end", "message": {"role": "assistant", "stopReason": "stop"}}).encode()
        + b"\n"
    )
    turn2_without_message_end = (
        json.dumps({"type": "turn_start"}).encode()
        + b"\n"
        + _big_agent_end_line(int(3.5 * 1024 * 1024))
    )
    log.write_bytes(turn1 + turn2_without_message_end)

    # Current turn starts at len(turn1): must NOT bleed back into turn1's stopReason="stop"!
    r = _bare_runner(tmp_path, log_offset=len(turn1))
    assert r.native_finished(0) is False

    # Missing file, empty file, and log_offset >= file_size all return False cleanly
    assert _bare_runner(tmp_path, log_offset=len(turn1) + len(turn2_without_message_end)).native_finished(0) is False
    assert _bare_runner(tmp_path / "nonexistent").native_finished(0) is False
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    (empty_dir / "pi.log").write_bytes(b"")
    assert _bare_runner(empty_dir).native_finished(0) is False


def test_bug1_native_finished_skips_malformed_and_non_assistant_message_end_across_small_chunks(
    tmp_path, monkeypatch
):
    # Force tiny chunk size so lines and newlines split right across chunk boundaries
    monkeypatch.setattr(runner_mod, "_NATIVE_FINISHED_CHUNK_BYTES", 37)
    log = tmp_path / "pi.log"
    lines = [
        json.dumps({"type": "message_end", "message": {"role": "assistant", "stopReason": "stop"}}),
        json.dumps("message_end string"),
        json.dumps(["message_end", 123]),
        json.dumps({"type": "message_end", "message": "not-a-dict"}),
        json.dumps({"type": "message_end"}),
        json.dumps({"type": "message_end", "message": {"role": "user", "stopReason": "error"}}),
        "{broken message_end json",
        json.dumps({"type": "agent_end", "messages": [{"content": "tail" * 50}]}),
    ]
    log.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))

    r = _bare_runner(tmp_path, log_offset=0)
    assert r.native_finished(0) is True


# ==============================================================================
# Bug 2: Tunnel rebuild default limit=5, backoff=(5, 15, 30, 60), interruptible
# ==============================================================================


def _tunnel_runner(
    tmp_path: Path,
    *,
    rebuild_fn,
    tunnel_up=None,
    deadline_in: float = 3600.0,
    stop_event: threading.Event | None = None,
    limit: int | None = None,
    retry_delays: tuple[float, ...] | None = None,
) -> Runner:
    from tests.test_gen2_tunnel_diag import _make_runner

    runner, host, _, _, _, _ = _make_runner(
        tmp_path,
        [{"rc": 0}],
        ssh=("ssh", "gpu03"),
        tunnel_up=tunnel_up or (lambda: True),
        rebuild_sockets=rebuild_fn,
        tunnel_rebuild_limit=limit,
    )
    host.deadline = time.time() + deadline_in
    runner.stop_event = stop_event
    if retry_delays is not None:
        runner._tunnel_rebuild_retry_delays = retry_delays
    return runner


def test_bug2_tunnel_rebuild_defaults_and_5th_attempt_recovery_with_110s_schedule(tmp_path):
    assert DEFAULT_TUNNEL_REBUILD_LIMIT == 5
    assert DEFAULT_TUNNEL_REBUILD_RETRY_DELAYS == (5.0, 15.0, 30.0, 60.0)
    assert sum(DEFAULT_TUNNEL_REBUILD_RETRY_DELAYS) == 110.0

    attempts = [0]
    recorded_delays: list[float] = []

    def flaky_rebuild(*, timeout=None):
        attempts[0] += 1
        if attempts[0] < 5:
            raise RuntimeError(f"transient gpu03 load spike #{attempts[0]}")
        return Path("/tmp/gen2-box.OK000005")

    r = _tunnel_runner(tmp_path, rebuild_fn=flaky_rebuild)
    assert r._tunnel_rebuild_limit == 5
    assert r._tunnel_rebuild_retry_delays == (5.0, 15.0, 30.0, 60.0)
    r._sleep_interruptible = lambda d: (recorded_delays.append(d) or True)

    result = r._rebuild_remote_sockets(trigger="watch", detail="tunnel_process_down")
    assert result == Path("/tmp/gen2-box.OK000005")
    assert attempts[0] == 5
    assert r._tunnel_rebuilds == 5
    assert recorded_delays == [5.0, 15.0, 30.0, 60.0]


def test_bug2_tunnel_rebuild_args_retry_delays_override(tmp_path):
    from tests.test_gen2_tunnel_diag import _make_runner

    runner, _, _, _, _, _ = _make_runner(tmp_path, [{"rc": 0}], ssh=("ssh", "gpu03"))
    runner.args.tunnel_rebuild_retry_delays = (0.25, 0.5)
    r2 = Runner(
        runner.host,
        runner.docker,
        runner.task,
        runner.pi,
        runner.sockets,
        runner.tunnel_up,
        runner.args,
        runner.mounts,
    )
    assert r2._tunnel_rebuild_retry_delays == (0.25, 0.5)


def test_bug2_stop_event_and_deadline_abort_backoff_immediately(tmp_path):
    # Case A: stop_event fires during 60s backoff -> aborts immediately with owner_stop_requested
    stop_ev = threading.Event()
    calls_a = [0]

    def fail_then_trigger_stop(*, timeout=None):
        calls_a[0] += 1
        threading.Timer(0.05, stop_ev.set).start()
        raise RuntimeError("ssh down")

    r_stop = _tunnel_runner(
        tmp_path / "stop",
        rebuild_fn=fail_then_trigger_stop,
        deadline_in=3600.0,
        stop_event=stop_ev,
    )
    t0 = time.monotonic()
    with pytest.raises(_LoopAbort) as exc_stop:
        r_stop._rebuild_remote_sockets(trigger="watch", detail="tunnel_process_down")
    elapsed_stop = time.monotonic() - t0
    assert exc_stop.value.reason == "owner_stop_requested"
    assert calls_a[0] == 1
    assert elapsed_stop < 1.0

    # Case B: deadline expires 0.08s from now during 5s+ backoff -> aborts immediately with research_deadline
    calls_b = [0]

    def fail_always(*, timeout=None):
        calls_b[0] += 1
        raise RuntimeError("ssh down")

    r_deadline = _tunnel_runner(
        tmp_path / "deadline",
        rebuild_fn=fail_always,
        deadline_in=0.08,
        stop_event=threading.Event(),
    )
    t1 = time.monotonic()
    with pytest.raises(_LoopAbort) as exc_dl:
        r_deadline._rebuild_remote_sockets(trigger="watch", detail="tunnel_process_down")
    elapsed_dl = time.monotonic() - t1
    assert exc_dl.value.reason == "research_deadline"
    assert calls_b[0] == 1
    assert elapsed_dl < 1.0


# ==============================================================================
# Bug 3: Fail-closed GEN2_CONTROL_PLANE_HOST standby opt-in
# ==============================================================================


def test_bug3_control_plane_default_fail_closed_and_standby_opt_in(tmp_path, monkeypatch):
    # Default (env unset): gpu52 is rejected, gpu16 is accepted
    monkeypatch.delenv("GEN2_CONTROL_PLANE_HOST", raising=False)
    monkeypatch.setattr(cp, "current_host", lambda: "gpu52")
    assert cp.control_plane_host() == "gpu16"
    with pytest.raises(PreflightBlocked, match="gpu16_control_plane_required"):
        cp.gpu16_only()

    monkeypatch.setattr(cp, "current_host", lambda: "gpu16")
    cp.gpu16_only()  # passes

    # Empty / whitespace env behaves identically to unset (fail-closed to gpu16)
    monkeypatch.setenv("GEN2_CONTROL_PLANE_HOST", "   ")
    monkeypatch.setattr(cp, "current_host", lambda: "gpu52")
    assert cp.control_plane_host() == "gpu16"
    with pytest.raises(PreflightBlocked, match="gpu16_control_plane_required"):
        cp.gpu16_only()

    # Authorized standby opt-in on gpu52: passes gpu16_only(), local socket for gpu52, SSH for gpu03
    monkeypatch.setenv("GEN2_CONTROL_PLANE_HOST", " GPU52 ")
    monkeypatch.setattr(cp, "current_host", lambda: "gpu52")
    assert cp.control_plane_host() == "gpu52"
    cp.gpu16_only()

    seen_calls: list[tuple[Path, object]] = []

    @contextmanager
    def _fake_reverse_sockets(directory: Path, ssh):
        seen_calls.append((directory, ssh))
        yield directory, (lambda: True)

    monkeypatch.setattr(cp, "reverse_sockets", _fake_reverse_sockets)
    with cp.thin_box_sockets(tmp_path, "gpu52"):
        pass
    with cp.thin_box_sockets(tmp_path, "gpu03"):
        pass
    assert seen_calls == [
        (tmp_path, None),
        (tmp_path, SITES["gpu03"].ssh),
    ]


def test_bug3_control_plane_invalid_or_mismatched_host_fails_closed(monkeypatch):
    # Invalid unregistered site fails closed even on gpu16 or gpu52
    monkeypatch.setenv("GEN2_CONTROL_PLANE_HOST", "evil")
    for actual in ("gpu16", "gpu52", "evil"):
        monkeypatch.setattr(cp, "current_host", lambda h=actual: h)
        with pytest.raises(PreflightBlocked, match="gpu16_control_plane_required"):
            cp.control_plane_host()
        with pytest.raises(PreflightBlocked, match="gpu16_control_plane_required"):
            cp.gpu16_only()

    # Valid site in env (gpu52) but running on mismatched host (gpu03 or gpu16) fails closed
    monkeypatch.setenv("GEN2_CONTROL_PLANE_HOST", "gpu52")
    for actual in ("gpu03", "gpu16"):
        monkeypatch.setattr(cp, "current_host", lambda h=actual: h)
        with pytest.raises(PreflightBlocked, match="gpu16_control_plane_required"):
            cp.gpu16_only()


def test_bug3_standby_zero_nfs_path_checks_never_stat_disk4(tmp_path):
    from integrations.gen2_thin.box import Docker
    from integrations.gen2_thin.gpu_runner import is_shared_disk_path

    # Must return False / None purely from local path resolution without stat'ing /mnt/zt/disk4
    local_work = tmp_path / "work"
    local_work.mkdir()
    assert is_shared_disk_path(local_work) is False
    docker = Docker("gen2-dev:full", ssh=("ssh", "gpu03"))
    src = tmp_path / "cli.py"
    src.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    assert docker._stage_shared_host_bin(src, "rsi", work=local_work, public={}) is None


def test_v014_version_string():
    assert GEN2_THIN_VERSION == "0.1.4"
