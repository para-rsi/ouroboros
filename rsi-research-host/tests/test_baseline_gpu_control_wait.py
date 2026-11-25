"""Tests for Host-side quiet polling (`wait_seconds`) in baseline_gpu_control."""
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest

from rsi_ml.baseline_gpu_control import process_control


class GPUControlWaitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.ws = Path(self.temp.name) / 'owned-run'
        (self.ws / 'control').mkdir(parents=True)
        (self.ws / 'artifacts').mkdir()
        (self.ws / 'control/BASELINE_SUPPORT.json').write_text(
            json.dumps({'deadline_epoch': time.time() + 600, 'gpu_mib': 4096})
        )

    def test_remote_wait_wakes_immediately_on_terminal_and_attaches_sanitized_tails(self):
        row = {
            'job_id': 'job-remote', 'cid': self.ws.name, 'host': 'gpu52',
            'index': 0, 'active': True, 'unit': 'owned-unit',
            'deadline_epoch': time.time() + 300,
        }
        backend = SimpleNamespace(binding=lambda job: row)
        calls = []

        def remote(b, r, op, extra=None):
            calls.append(op)
            if op == 'status':
                status_idx = sum(1 for c in calls if c == 'status')
                if status_idx == 1:
                    return {'ok': True, 'ActiveState': 'active', 'SubState': 'running'}
                return {'ok': True, 'ActiveState': 'inactive', 'SubState': 'dead', 'ExecMainStatus': '0'}
            if op == 'logs':
                return {
                    'ok': True,
                    'stdout': 'epoch 1 loss=0.42\nAuthorization: Bearer secret-xyz\nfinal val=0.91\n',
                    'stderr': 'warning: minor\n',
                }
            raise AssertionError(f'unexpected op: {op}')

        (self.ws / 'GPU_CONTROL_REQUEST.json').write_text(json.dumps({
            'id': 'w1', 'job_id': 'job-remote', 'action': 'status', 'wait_seconds': 30,
        }))
        t0 = time.time()
        result = process_control(self.ws, backend, remote=remote, poll_interval=0.05)
        elapsed = time.time() - t0
        self.assertEqual(result['status'], 'observed')
        self.assertEqual(result['job']['ActiveState'], 'inactive')
        self.assertEqual(result['job']['ExecMainStatus'], '0')
        self.assertEqual(result['job']['wait_polls'], 2)
        self.assertLess(elapsed, 2.0)
        self.assertIn('final val=0.91', result['job']['stdout_tail'])
        self.assertNotIn('secret-xyz', result['job']['stdout_tail'])
        self.assertIn('[credential-like log line omitted]', result['job']['stdout_tail'])
        self.assertIn('warning: minor', result['job']['stderr_tail'])
        self.assertEqual(calls, ['status', 'status', 'logs'])

    def test_local_gpu16_wait_wakes_on_exit_and_attaches_evidence_tails(self):
        ev = self.ws / 'artifacts/local-ev'
        ev.mkdir(parents=True)
        (ev / 'stdout.log').write_text('train done score=0.777\n')
        (ev / 'stderr.log').write_text('stderr-ok\n')
        row = {
            'job_id': 'job-local', 'cid': self.ws.name, 'host': 'gpu16',
            'local_pid': 99999, 'active': True, 'evidence': str(ev),
            'deadline_epoch': time.time() + 300,
        }
        alive_seq = iter([True, True, False])
        backend = SimpleNamespace(
            binding=lambda job: row,
            _alive=lambda pid: next(alive_seq, False),
        )
        (self.ws / 'GPU_CONTROL_REQUEST.json').write_text(json.dumps({
            'id': 'w-local', 'job_id': 'job-local', 'action': 'status', 'wait_seconds': 10,
        }))
        result = process_control(self.ws, backend, poll_interval=0.03)
        self.assertEqual(result['status'], 'observed')
        self.assertFalse(result['job']['process_alive'])
        self.assertEqual(result['job']['wait_polls'], 3)
        self.assertIn('score=0.777', result['job']['stdout_tail'])
        self.assertIn('stderr-ok', result['job']['stderr_tail'])

    def test_remote_wait_times_out_cleanly_while_still_active(self):
        row = {
            'job_id': 'job-slow', 'cid': self.ws.name, 'host': 'gpu52',
            'index': 0, 'active': True, 'unit': 'owned-unit',
            'deadline_epoch': time.time() + 300,
        }
        backend = SimpleNamespace(binding=lambda job: row)
        calls = []

        def remote(b, r, op):
            calls.append(op)
            return {'ok': True, 'ActiveState': 'active', 'SubState': 'running'}

        (self.ws / 'GPU_CONTROL_REQUEST.json').write_text(json.dumps({
            'id': 'w-timeout', 'job_id': 'job-slow', 'action': 'status', 'wait_seconds': 0.12,
        }))
        result = process_control(self.ws, backend, remote=remote, poll_interval=0.04)
        self.assertEqual(result['status'], 'observed')
        self.assertEqual(result['job']['ActiveState'], 'active')
        self.assertGreaterEqual(result['job']['wait_polls'], 2)
        self.assertNotIn('stdout_tail', result['job'])
        self.assertTrue(all(c == 'status' for c in calls))

    def test_wait_zero_preserves_single_shot_status(self):
        row = {
            'job_id': 'job-once', 'cid': self.ws.name, 'host': 'gpu52',
            'index': 0, 'active': True, 'unit': 'owned-unit',
            'deadline_epoch': time.time() + 300,
        }
        backend = SimpleNamespace(binding=lambda job: row)
        calls = []
        (self.ws / 'GPU_CONTROL_REQUEST.json').write_text(json.dumps({
            'id': 'w-zero', 'job_id': 'job-once', 'action': 'status',
        }))
        result = process_control(
            self.ws, backend,
            remote=lambda b, r, op: calls.append(op) or {'ok': True, 'ActiveState': 'active'},
            poll_interval=0.05,
        )
        self.assertEqual(result['status'], 'observed')
        self.assertEqual(calls, ['status'])
        self.assertNotIn('wait_polls', result['job'])

    def test_wait_bridges_allocated_but_not_yet_started_remote_job(self):
        poll_idx = {'n': 0}

        def get_binding(job):
            poll_idx['n'] += 1
            if poll_idx['n'] == 1:
                return {'job_id': job, 'cid': self.ws.name, 'host': 'gpu52', 'index': 0, 'active': True, 'unit': None, 'deadline_epoch': time.time() + 300}
            return {'job_id': job, 'cid': self.ws.name, 'host': 'gpu52', 'index': 0, 'active': True, 'unit': 'u-started', 'deadline_epoch': time.time() + 300}

        backend = SimpleNamespace(binding=get_binding)
        (self.ws / 'GPU_CONTROL_REQUEST.json').write_text(json.dumps({
            'id': 'w-alloc', 'job_id': 'job-alloc', 'action': 'status', 'wait_seconds': 5,
        }))
        result = process_control(
            self.ws, backend,
            remote=lambda b, r, op: {'ok': True, 'ActiveState': 'inactive', 'ExecMainStatus': '0'} if op == 'status' else {'ok': True, 'stdout': 'ok', 'stderr': ''},
            poll_interval=0.03,
        )
        self.assertEqual(result['status'], 'observed')
        self.assertEqual(result['job']['ActiveState'], 'inactive')
        self.assertEqual(result['job']['wait_polls'], 2)


if __name__ == '__main__':
    unittest.main()
