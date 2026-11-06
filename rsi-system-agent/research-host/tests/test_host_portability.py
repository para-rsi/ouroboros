import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class PortabilityTests(unittest.TestCase):
    def test_traffic_delivery_works_without_the_original_control_tree(self):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d) / 'data'
            (data / 'kaggle_public').mkdir(parents=True)
            content = 'submission_id,task,speed_kmh,flow_vph,queue_pred,path_flow\ns1,state,1,2,0,0\nq1,queue,0,0,1,0\n'
            (data / 'kaggle_public/sample_submission.csv').write_text(content)
            candidate = Path(d) / 'candidate.csv'
            candidate.write_text(content)
            code = 'import sys,json;sys.path.insert(0,sys.argv[1]);from delivery_formats import validate;print(json.dumps(validate("traffic",sys.argv[2],sys.argv[3])))'
            result = subprocess.run([sys.executable, '-c', code,
                                     str(ROOT / 'control/baseline-completion-20261026'),
                                     str(candidate), str(data)],
                                    capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout)['rows'], 2)

    def test_fresh_source_checkout_imports_without_original_project(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / 'moved-host'
            shutil.copytree(ROOT, target, ignore=shutil.ignore_patterns(
                'var', 'evidence', 'campaigns', 'jobs', '__pycache__', '*.pyc', '*.lock', '.venv'))
            for parent in ['baseline-completion-20261026', 'kaggle19-baseline-20261024']:
                for path in (target / 'control' / parent).glob('*.json'):
                    path.unlink()
            environment = {**os.environ, 'PYTHONPATH': str(target / 'src')}
            initialized = subprocess.run([sys.executable, str(target / 'rsi-host'), 'init'],
                                         env=environment, capture_output=True, text=True, check=True)
            self.assertTrue(json.loads(initialized.stdout)['created'])
            workspaces = target / 'control/baseline-completion-20261026/WORKSPACES.json'
            workspaces.write_text('[{"task":"preserved"}]')
            subprocess.run([sys.executable, str(target / 'rsi-host'), 'init'],
                           env=environment, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(workspaces.read_text()), [{'task': 'preserved'}])
            checked = subprocess.run([sys.executable, str(target / 'rsi-host'), 'check'],
                                     env=environment, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(checked.stdout)['root'], str(target))

    def test_native_replay_needs_no_model_key_and_keeps_python_alias_mounts(self):
        required = ['unshare', 'mount', 'ip']
        if any(not shutil.which(name) for name in required):
            self.skipTest('Linux namespace tools unavailable')
        probe = subprocess.run(['unshare', '--user', '--map-root-user', 'true'], capture_output=True)
        if probe.returncode:
            self.skipTest('This runner disallows unprivileged namespaces')
        sys.path.insert(0, str(ROOT / 'control/housing-v3-ds41-20261023'))
        import ds41_runtime
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            workspace = root / 'workspace'
            (workspace / 'control').mkdir(parents=True)
            with patch.object(ds41_runtime, 'provider_key', side_effect=AssertionError('No model in frozen replay')):
                result = ds41_runtime.run_turn(
                    workspace, root / 'evidence', 'offline replay', 'offline-replay', False,
                    time.time() + 20, threads=1, memory_gib=2, cpu_slot=0,
                    command_override=[sys.executable, '-c',
                                      "from pathlib import Path; Path('artifacts/result.txt').write_text('replayed')"])
            self.assertEqual(result['exit_code'], 0)
            self.assertIsNone(result['result_event'])
            self.assertEqual((workspace / 'artifacts/result.txt').read_text(), 'replayed')


if __name__ == '__main__':
    unittest.main()
