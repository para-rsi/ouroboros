"""Regression tests for U3 L2 Host-Ops fixes in gpu_sched.py (F-15 / F-12)."""
from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

HOST_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST_ROOT / 'src'))
sys.path.insert(0, str(HOST_ROOT / 'control' / 'kaggle19-baseline-20261024'))


class U3L2GpuSchedRegressionTests(unittest.TestCase):
    def test_gpu_sched_not_started_does_not_fabricate_rc0(self):
        import gpu_sched
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ev, ws = root / 'ev', root / 'ws-1'
            ev.mkdir(); ws.mkdir()
            ops = []

            class FakeBridge:
                def __init__(self, settings, workspace, evidence):
                    self.settings = settings
                def handle(self, payload):
                    ops.append(payload['op'])
                    if payload['op'] == 'status' and len(ops) == 1:
                        return {'ok': False, 'error': 'Unknown job; it was not started by this arm'}
                    if payload['op'] == 'start':
                        return {'ok': False, 'not_started': True, 'error': 'systemd-run failed (rc=1): ENOENT'}
                    raise AssertionError(f'Must not poll status after not_started: {payload}')

            releases = []
            alloc = {'host': 'gpu81', 'gpu': 0, 'remote': {'host': '127.0.0.1', 'base': '/tmp/x'}}
            with patch('rsi_ml.remote_gpu.RemoteGPU', FakeBridge), \
                 patch.object(gpu_sched, '_mark_started', return_value=None), \
                 patch.object(gpu_sched, 'release', side_effect=lambda j, info: releases.append(info) or {'ok': True}):
                res = gpu_sched._shared_remote(
                    'job-ns', alloc, ['python3', 'x.py'], ws, ev, time.time() + 60, {'outputs': ['out.txt']},
                )
            self.assertEqual(ops, ['status', 'start'])
            self.assertTrue(res['terminal'])
            self.assertFalse(res['turn']['completed'])
            self.assertEqual(res['turn']['returncode'], 1)
            self.assertEqual(releases[0]['rc'], 1)
            self.assertIn('ENOENT', (ev / 'stderr.log').read_text())

    def test_gpu_sched_handles_deactivating_and_transient_ssh_timeout(self):
        import gpu_sched
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ev, ws = root / 'ev', root / 'ws-2'
            ev.mkdir(); ws.mkdir()
            status_seq = iter([
                {'ok': False, 'error': 'Unknown job; it was not started by this arm'},
                {'ok': False, 'error': 'ssh timed out'},
                {'ok': True, 'ActiveState': 'deactivating', 'ExecMainStatus': '0'},
                {'ok': True, 'ActiveState': 'inactive', 'ExecMainStatus': '0'},
            ])

            class FakeBridge:
                def __init__(self, settings, workspace, evidence):
                    self.settings = settings
                def handle(self, payload):
                    op = payload['op']
                    if op == 'start':
                        return {'ok': True, 'ActiveState': 'active', 'ExecMainStatus': '0'}
                    if op == 'status':
                        return next(status_seq)
                    if op == 'logs':
                        return {'ok': True, 'stdout': 'done-ok\n', 'stderr': ''}
                    if op == 'pull':
                        return {'ok': True, 'pulled': []}
                    raise AssertionError(f'Unexpected op {op}')

            alloc = {'host': 'gpu52', 'gpu': 0, 'remote': {'host': '127.0.0.1', 'base': '/tmp/x'}}
            with patch('rsi_ml.remote_gpu.RemoteGPU', FakeBridge), \
                 patch.object(gpu_sched, 'release', return_value={'ok': True}), \
                 patch.object(gpu_sched, '_mark_started', return_value=None), \
                 patch.object(gpu_sched.time, 'sleep', return_value=None):
                res = gpu_sched._shared_remote(
                    'job-deact', alloc, ['python3', 'x.py'], ws, ev, time.time() + 60, {'outputs': []},
                )
            self.assertTrue(res['terminal'])
            self.assertTrue(res['turn']['completed'])
            self.assertEqual((ev / 'stdout.log').read_text(), 'done-ok\n')


if __name__ == '__main__':
    unittest.main()
