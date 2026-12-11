"""Shared GPU task inputs must not depend on an unrelated competition case key."""
import importlib.util
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / 'control/kaggle19-baseline-20261024/gpu_sched.py'


class SharedDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        spec = importlib.util.spec_from_file_location('shared_data_fixture', SOURCE)
        self.pool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.pool)
        self.pool.SHARED_WORKSPACE = True
        self.pool.LOCAL_BASE = self.base
        self.pool.GPU52_BASE = '/remote/runtime'
        self.pool.EVIDENCE_ROOT = self.base / 'evidence'
        self.work = self.base / 'workspaces/owned'
        (self.work / 'control').mkdir(parents=True)
        self.data = self.base / 'official-eeg'
        self.data.mkdir()
        (self.data / 'sample.csv').write_text('signal\n1\n')
        (self.work / 'data').symlink_to(self.data, target_is_directory=True)
        (self.work / 'control/JOB.json').write_text(json.dumps({'threads':16, 'memory_gib':128}))

    def test_case_free_request_reaches_remote_with_actual_task_data(self):
        allocation = {'status':'reserved', 'host':'gpu3', 'index':1, 'mib':2048}
        with patch.object(self.pool, '_runtime'), patch.object(self.pool, 'wait_alloc', return_value=allocation), patch.object(self.pool, '_shared_remote', return_value={'turn':{'completed':True}}) as remote:
            result = self.pool.route('data-test', 2048, ['artifacts/python','probe.py'],
                time.time()+60, workspace=self.work, data_view=str(self.work/'data'), host='gpu3')
        self.assertTrue(result['turn']['completed'])
        settings = remote.call_args.args[-1]
        self.assertEqual(settings['data_view'], '/remote/runtime/data/owned')
        self.assertEqual(settings['threads'], 16)
        self.assertEqual((self.base/'data/owned').resolve(), self.data)
        self.assertEqual((self.data/'sample.csv').read_text(), 'signal\n1\n')

    def test_existing_matching_view_is_reused(self):
        first = self.pool._shared_data_view(self.work, self.data)
        second = self.pool._shared_data_view(self.work, self.data)
        self.assertEqual(first, second)

    def test_conflicting_input_fails_before_gpu_reservation(self):
        other = self.base/'other-data';other.mkdir()
        (self.base/'data').mkdir()
        (self.base/'data/owned').symlink_to(other, target_is_directory=True)
        with patch.object(self.pool, 'wait_alloc') as allocate:
            with self.assertRaisesRegex(ValueError, 'differs'):
                self.pool.route('data-test', 2048, ['fixture'], time.time()+60,
                    workspace=self.work, data_view=str(self.work/'data'), host='gpu3')
        allocate.assert_not_called()
        self.assertEqual((self.base/'data/owned').resolve(), other)

    def test_missing_input_fails_before_gpu_reservation(self):
        with patch.object(self.pool, 'wait_alloc') as allocate:
            with self.assertRaisesRegex(ValueError, 'missing'):
                self.pool.route('data-test', 2048, ['fixture'], time.time()+60,
                    workspace=self.work, data_view=str(self.base/'missing'), host='gpu3')
        allocate.assert_not_called()

    def test_shared_cache_mount_under_local_base_maps_to_remote_base(self):
        shared_cache = self.base / 'shared-cache'
        shared_cache.mkdir()
        (self.work / 'control/RESOURCE_MOUNTS.json').write_text(json.dumps([
            {'source': str(shared_cache), 'target': str(shared_cache)}
        ]))
        allocation = {'status': 'reserved', 'host': 'gpu3', 'index': 1, 'mib': 2048}
        with patch.object(self.pool, '_runtime'), patch.object(self.pool, 'wait_alloc', return_value=allocation), patch.object(self.pool, '_shared_remote', return_value={'turn': {'completed': True}}) as remote:
            result = self.pool.route(
                'job-sc', 2048, ['artifacts/python', 'train.py'],
                time.time() + 60, workspace=self.work, data_view=str(self.work / 'data'), host='gpu3',
            )
        self.assertTrue(result['turn']['completed'])
        settings = remote.call_args.args[-1]
        self.assertEqual(settings['readonly_paths'], [
            {'source': '/remote/runtime/shared-cache', 'target': str(shared_cache)},
            '/remote/runtime/shared-cache',
        ])


if __name__ == '__main__':
    unittest.main()
