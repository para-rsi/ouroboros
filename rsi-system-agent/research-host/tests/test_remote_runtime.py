import importlib.util
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ported_gpu_worker', ROOT / 'remote-runtime/gpu52_job.py')
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class RemoteRuntimeTests(unittest.TestCase):
    def test_registered_deadline_and_deployment_limits_reach_the_real_job(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            (base / 'mounts.json').write_text('[]')
            deadline = time.time() + 60
            request = {'cid': 'fixture', 'name': 'train', 'op': 'start',
                       'gpu': '0', 'gpu_limit_mib': 1024, 'deadline_epoch': deadline,
                       'command': ['/usr/bin/python3', 'artifacts/train.py']}
            with patch.object(worker, 'BASE', base), patch.object(worker, 'MEMORY_GIB', 32), \
                    patch.object(worker, 'CPU_THREADS', 8), patch.object(worker, 'SHELL_MEMORY_GIB', 8), \
                    patch.object(worker, 'status', return_value={'ActiveState': 'active'}), \
                    patch.object(worker.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as execute:
                reply = worker.handle(request)
            self.assertTrue(reply['ok'])
            job = json.loads((base / 'jobs/fixture/train.json').read_text())
            self.assertEqual(job['deadline_epoch'], deadline)
            self.assertEqual(job['tool_memory_gib'], 32)
            self.assertEqual(job['threads'], 8)
            self.assertEqual(job['command'], request['command'])
            unit = execute.call_args_list[0].args[0]
            self.assertIn('--property=MemoryMax=32G', unit)
            self.assertIn('--property=CPUQuota=800%', unit)
            self.assertIn('8*1024**3', (base / 'jobs/fixture/train-bash').read_text())


if __name__ == '__main__':
    unittest.main()
