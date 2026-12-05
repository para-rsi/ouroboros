"""Exercise GPU selection, CPU lanes, scratch mounts and namespace init offline."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integrations'))

from gen2_harness import gpu_switch, resources
from gen2_harness.gpu_switch import GpuSwitch
from gen2_harness.sandbox import Sandbox, SandboxConfig


@pytest.fixture
def mock_smi(monkeypatch):
    gpu_rows = [
        '0, GPU-card0, NVIDIA H100, 81920, 23000',
        '1, GPU-card1, NVIDIA H100, 81920, 78000',
        '2, GPU-card2, NVIDIA H100, 81920, 78000',
        '3, GPU-card3, NVIDIA H100, 81920, 78000',
        '4, GPU-card4, NVIDIA H100, 81920, 78000',
    ]
    apps = ['222, GPU-card0, 48000', '555, GPU-card0, 9000', '777, GPU-card1, 2048']

    def output(command, *, text, timeout, stderr):
        assert command[0] == 'nvidia-smi' and command[-1] == '--format=csv,noheader,nounits'
        if command[1] == '--query-gpu=index,uuid,name,memory.total,memory.free':
            return '\n'.join(gpu_rows)
        assert command[1] == '--query-compute-apps=pid,gpu_uuid,used_memory'
        return '\n'.join(apps)

    monkeypatch.setattr(gpu_switch.subprocess, 'check_output', output)
    monkeypatch.delenv('RSI_GPU_ALLOWED_INDICES', raising=False)
    return SimpleNamespace(gpu_rows=gpu_rows, apps=apps)


def test_busy_reserved_and_locked_cards_cannot_be_claimed(tmp_path, mock_smi, monkeypatch):
    scheduler = tmp_path / 'scheduler.json'
    scheduler.write_text(json.dumps({'reservations': {
        'teammate': dict(index=4, host='gpu52', active=True),
        'different-host': dict(index=2, host='gpu81', active=True),
    }}))
    monkeypatch.setattr(gpu_switch, 'sandbox_pids', lambda pid: {222} if pid == 123 else set())
    leases = tmp_path / 'leases'
    with GpuSwitch(0, 'gpu52', leases=leases, scheduler=scheduler) as current, \
            GpuSwitch(3, 'gpu52', leases=leases, scheduler=scheduler):
        status = current.status(123)
        assert status == dict(gpu_index=0, gpu_foreign_used_mib=9000, gpu_free_mib=23000,
                              gpu_contention=True, available_free_gpus=[2])
        result = current.request('checkpoint saved after OOM', 123)
        assert result['status'] == 'switch_scheduled' and result['new_gpu_index'] == 2
        with pytest.raises(BlockingIOError):
            with GpuSwitch(2, 'gpu52', leases=leases, scheduler=scheduler):
                pytest.fail('another run acquired the pending replacement')
        mock_smi.apps.append('999, GPU-card2, 2100')
        assert current.advance()['status'] == 'replacement_busy'
        assert current.index == 0
        assert current.request('still contended', 123) == dict(status='no_free_gpu', available_free_gpus=[])
        mock_smi.apps.pop()
        assert current.request('replacement is idle now', 123)['status'] == 'switch_scheduled'
        assert current.advance() == dict(status='switched', old_gpu_index=0, new_gpu_index=2,
                                         reason='replacement is idle now')
        with GpuSwitch(0, 'gpu52', leases=leases, scheduler=scheduler):
            assert current.index == 2


def test_gpu_telemetry_fails_closed(tmp_path, mock_smi):
    scheduler = tmp_path / 'scheduler.json'
    scheduler.write_text('bad JSON')
    with GpuSwitch(0, 'gpu52', leases=tmp_path / 'leases', scheduler=scheduler) as current:
        assert current.status(222)['available_free_gpus'] == []
        mock_smi.apps.append('invalid response')
        assert current.status(222)['gpu_free_mib'] is None
        assert current.request('OOM')['status'] == 'no_free_gpu'


@pytest.mark.parametrize('scope', ((False, False), (True, False), (True, True)))
def test_taskset_lanes_use_physical_indices_even_with_a_cpu_scope(monkeypatch, scope):
    monkeypatch.setattr(resources, '_scope_limits', lambda limits: scope)
    monkeypatch.setattr(resources.os, 'sched_getaffinity', lambda pid: {3, 7, 8, 11, 16, 19, 21, 28, 42})
    limits = resources.ResourceLimits()
    records = [resources.limited_command(['/bin/true'], limits, 2, index) for index in (0, 1, 2)]
    assert [row['cpu_affinity'] for _, row in records] == [[3, 7, 8, 11], [16, 19, 21, 28], [3, 7, 8, 11]]
    assert all('/usr/bin/taskset' in argv and row['cpu_affinity_locked'] for argv, row in records)


@pytest.mark.parametrize('preferred', (True, False))
def test_scratch_mount_persists_and_is_removed_at_run_exit(tmp_path, preferred):
    local = tmp_path / 'local'
    if preferred:
        local.mkdir()
    work = tmp_path / 'work'
    work.mkdir()
    with resources.run_scratch('run-1', local=local, fallback=tmp_path) as scratch:
        assert scratch.parent == (local / 'gen2-scratch' if preferred else tmp_path)
        assert scratch.stat().st_mode & 0o777 == 0o700
        box = Sandbox(SandboxConfig(work, tmp_path / 'state', {}, scratch=scratch))
        assert box.selfcheck()['persistent_scratch']
        command = ['/bin/sh', '-ec', 'echo cached >/scratch/features; touch /tmp/ephemeral']
        assert box.run(command, timeout=5).returncode == 0
        command = ['/bin/sh', '-ec', 'test "$(cat /scratch/features)" = cached; test ! -e /tmp/ephemeral']
        assert box.run(command, timeout=5).returncode == 0
        env = json.loads((box.home / 'policy/RUNTIME_ENV.json').read_text())
        assert env['scratch'] == '/scratch' and env['cpu_cores'] >= 1 and env['gpu_index'] is None
    assert not scratch.exists()


def test_namespace_init_reaps_adopted_zombies_and_preserves_main_exit(tmp_path):
    work = tmp_path / 'work'
    work.mkdir()
    box = Sandbox(SandboxConfig(work, tmp_path / 'state', {}))
    script = """
import os, time
from pathlib import Path
child = os.fork()
if not child:
    if not os.fork():
        until = time.monotonic() + 2
        while os.getppid() != 1 and time.monotonic() < until:
            time.sleep(.01)
        assert os.getppid() == 1
        Path('adopted').write_text(str(os.getpid()))
        os._exit(0)
    os._exit(0)
os.waitpid(child, 0)
until = time.monotonic() + 3
while time.monotonic() < until:
    if Path('adopted').exists():
        pid = Path('adopted').read_text()
        if pid and not Path('/proc/' + pid).exists():
            raise SystemExit(23)
    time.sleep(.01)
raise AssertionError('adopted PID still present')
"""
    done = box.run(['/usr/bin/python3', '-I', '-B', '-c', script], timeout=5)
    assert done.returncode == 23, done.stderr
