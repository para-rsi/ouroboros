"""Regression tests for U3 L4 Host-Core fixes in gpu52_job.py and mid_publisher.py."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

HOST_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST_ROOT / 'src'))
sys.path.insert(0, str(HOST_ROOT / 'tests'))

from rsi_ml import mid_publisher
from test_mid_publisher import FakeKaggleApi


def _load_gpu52_job():
    spec = importlib.util.spec_from_file_location('gpu52_job_u3l4', HOST_ROOT / 'remote-runtime' / 'gpu52_job.py')
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class U3L4HostCoreTests(unittest.TestCase):
    def test_gpu52_job_systemd_run_failure_unlinks_spec_and_returns_not_started(self):
        gpu52_job = _load_gpu52_job()
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / 'mounts.json').write_text('[]')
            (base / 'data').mkdir()
            with patch.object(gpu52_job, 'BASE', base), \
                 patch.object(gpu52_job, 'manager', side_effect=lambda cmd: [cmd]), \
                 patch.object(
                     gpu52_job.subprocess,
                     'run',
                     side_effect=subprocess.CalledProcessError(
                         1, ['systemd-run'], output='', stderr='Failed to start transient service unit: File exists\n'
                     ),
                 ):
                res = gpu52_job.handle({
                    'cid': 'camp-1',
                    'op': 'start',
                    'name': 'job1',
                    'deadline_epoch': time.time() + 120,
                    'command': ['python3', 'train.py'],
                })
            self.assertFalse(res['ok'])
            self.assertTrue(res['not_started'])
            self.assertIn('systemd-run failed (rc=1)', res['error'])
            self.assertIn('File exists', res['error'])
            self.assertFalse((base / 'jobs' / 'camp-1' / 'job1.json').exists())

    def _make_type_c_request(self, root: Path):
        run_dir = root / 'run'
        ws = run_dir / 'tasks' / 't1' / 'workspace'
        bundle = ws / 'bundle'
        bundle.mkdir(parents=True)
        (bundle / 'run.py').write_text('print("ok")\n')
        (bundle / 'weights.bin').write_bytes(b'abc123')
        (bundle / 'kernel-metadata.json').write_text(json.dumps({
            'id': 'owner/test-k', 'title': 'test-k', 'code_file': 'run.py',
            'language': 'python', 'kernel_type': 'script', 'is_private': True,
            'enable_gpu': False, 'enable_internet': False,
            'competition_sources': ['typec-comp'], 'dataset_sources': [], 'kernel_sources': [],
        }))
        req_dir = run_dir / 'control' / 'mid-director-requests'
        req_dir.mkdir(parents=True)
        (req_dir / 't1-1.json').write_text(json.dumps({
            'task_id': 't1', 'workspace': str(ws), 'candidate': 't1-1',
            'submission_csv': '', 'bundle_dir': str(bundle),
            'replay_argv': [], 'replay_gpu_mib': 0, 'development_evidence': [], 'source_references': [],
        }))
        quota = {
            'status': 'ready', 'competition': 'typec-comp', 'max_mid': 2,
            'reserve_final': 1, 'is_kernels_only': True,
        }
        settings = {
            'enabled': True, 'competition': 'typec-comp', 'prefix': 'pushretry',
            'is_kernels_only': True, 'owner': 'owner', 'max_push_net_retries': 2,
        }
        return run_dir, ws, quota, settings

    def test_mid_publisher_retries_transient_dataset_and_kernel_push_resets(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir, ws, quota, settings = self._make_type_c_request(Path(td))

            class FlakyPushApi(FakeKaggleApi):
                def __init__(self):
                    super().__init__(daily_limit=5, is_kernels=True)
                    self.ds_attempts = 0
                    self.k_attempts = 0

                def dataset_create_new(self, folder, **kwargs):
                    self.ds_attempts += 1
                    if self.ds_attempts == 1:
                        raise ConnectionResetError(104, 'Connection reset by peer')
                    return super().dataset_create_new(folder, **kwargs)

                def kernels_push(self, folder, **kwargs):
                    self.k_attempts += 1
                    if self.k_attempts == 1:
                        raise ConnectionResetError(104, 'Connection reset by peer')
                    return super().kernels_push(folder, **kwargs)

            api = FlakyPushApi()
            # Tick 1: local check -> dataset_push
            fb1 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb1['items'][0]['phase'], 'dataset_push')
            # Tick 2: dataset_push hits ECONNRESET -> stays in dataset_push
            fb2 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb2['items'][0]['phase'], 'dataset_push')
            # Tick 3: dataset_push succeeds -> dataset_wait
            fb3 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb3['items'][0]['phase'], 'dataset_wait')
            # Tick 4: dataset_wait ready -> kernel_push
            fb4 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb4['items'][0]['phase'], 'kernel_push')
            # Tick 5: kernel_push hits ECONNRESET -> stays in kernel_push
            fb5 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb5['items'][0]['phase'], 'kernel_push')
            # Tick 6: kernel_push succeeds -> kernel_wait
            fb6 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb6['items'][0]['phase'], 'kernel_wait')
            self.assertEqual(api.ds_attempts, 2)
            self.assertEqual(api.k_attempts, 2)

    def test_mid_publisher_fails_after_exceeding_max_push_net_retries(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir, ws, quota, settings = self._make_type_c_request(Path(td))

            class AlwaysResetDatasetApi(FakeKaggleApi):
                def dataset_create_new(self, folder, **kwargs):
                    raise ConnectionResetError(104, 'Connection reset by peer')

            api = AlwaysResetDatasetApi(daily_limit=5, is_kernels=True)
            mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)  # -> dataset_push
            fb1 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb1['items'][0]['phase'], 'dataset_push')
            fb2 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb2['items'][0]['phase'], 'dataset_push')
            fb3 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb3['items'][0]['phase'], 'failed')
            self.assertIn('Connection reset by peer', fb3['items'][0]['error'])

    def test_mid_publisher_blocks_oversized_kernel_source_before_push(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir, ws, quota, settings = self._make_type_c_request(Path(td))
            settings['max_kernel_source_bytes'] = 512
            # Make kernel script exceed limit
            (ws / 'bundle' / 'run.py').write_text('x = "' + ('a' * 1024) + '"\n')

            class CountingApi(FakeKaggleApi):
                def __init__(self):
                    super().__init__(daily_limit=5, is_kernels=True)
                    self.push_calls = 0

                def kernels_push(self, folder, **kwargs):
                    self.push_calls += 1
                    return super().kernels_push(folder, **kwargs)

            api = CountingApi()
            mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)  # -> dataset_push
            mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)  # -> dataset_wait
            mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)  # -> kernel_push
            fb = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb['items'][0]['phase'], 'failed')
            self.assertIn('SaveKernel limit', fb['items'][0]['error'])
            self.assertEqual(api.push_calls, 0)

    def test_mid_publisher_times_out_stalled_score_wait_preserving_ref(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / 'run'
            (run_dir / 'control').mkdir(parents=True)
            settings = {
                'enabled': True,
                'competition': 'quantum-demo',
                'max_score_wait_seconds': 60,
                'reserve_final': 0,
            }
            quota = {'status': 'ready', 'remaining_today': 5, 'max_mid': 5, 'daily_limit': 5, 'used_today': 0}
            ledger = {
                'schema_version': 1,
                'items': {
                    't1::t1-1': {
                        'key': 't1::t1-1',
                        'task_id': 't1',
                        'workspace': str(td),
                        'candidate': 't1:1',
                        'phase': 'score_wait',
                        'submission_ref': '59099718',
                        'quota_consumed': True,
                        'score_wait_started_epoch': 1000.0,
                        'is_kernels_only': False,
                    }
                },
            }
            (run_dir / 'control' / 'MID_LEDGER.json').write_text(json.dumps(ledger))

            class PendingScoreApi(FakeKaggleApi):
                def competition_submissions(self, comp, page_size=50):
                    return [type('Sub', (), {'ref': '59099718', 'status': 'PENDING', 'public_score': None, 'error_description': ''})()]

            fb = mid_publisher.step_once(run_dir, settings, {}, api=PendingScoreApi(daily_limit=5), quota=quota)
            item = fb['items'][0]
            self.assertEqual(item['phase'], 'stalled_timeout')
            self.assertEqual(item['submission_ref'], '59099718')
            self.assertIn('score_wait exceeded', item['error'])


if __name__ == '__main__':
    unittest.main()
