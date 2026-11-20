"""Contract tests for explicit rsi-host CLI subcommands."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from rsi_ml import host_cli

HOST_CLI = Path(__file__).resolve().parents[1] / 'rsi-host'


class HostCLIContractTests(unittest.TestCase):
    def test_implementation_snapshot_output_and_verify_all_scopes(self):
        expected_files = {
            'native': {
                'ds41_namespace.py',
                'host_proxy.py',
                'host_native_execution.py',
                'host_ds41_runtime.py',
            },
            'evaluation': {'host_candidate_evaluation.py'},
            'all': {
                'ds41_namespace.py',
                'host_proxy.py',
                'host_native_execution.py',
                'host_ds41_runtime.py',
                'host_candidate_evaluation.py',
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for scope, names in expected_files.items():
                out = root / f'impl-{scope}'
                proc = subprocess.run(
                    [sys.executable, '-B', str(HOST_CLI), 'implementation-snapshot',
                     '--output', str(out), '--scope', scope],
                    capture_output=True, text=True, check=True,
                )
                payload = json.loads(proc.stdout)
                self.assertEqual(payload['scope'], scope)
                self.assertEqual(payload['host_source'], str(HOST_CLI.parent))
                self.assertTrue(payload['host_commit'])
                self.assertEqual(
                    payload['readonly_helper_paths'],
                    [str(HOST_CLI.parent / 'src'), str(HOST_CLI)],
                )
                self.assertEqual(set(payload['files']), names)
                for name in names:
                    self.assertTrue((out / name).is_file())
                manifest = json.loads((out / 'HOST_IMPLEMENTATION.json').read_text())
                self.assertEqual(manifest, payload)

                verify = subprocess.run(
                    [sys.executable, '-B', str(HOST_CLI), 'implementation-snapshot',
                     '--verify', str(out)],
                    capture_output=True, text=True,
                )
                self.assertEqual(verify.returncode, 0, verify.stderr)

            # Mutated frozen file is rejected.
            tampered = root / 'impl-native' / 'host_proxy.py'
            tampered.write_text('# mutated\n')
            bad = subprocess.run(
                [sys.executable, '-B', str(HOST_CLI), 'implementation-snapshot',
                 '--verify', str(root / 'impl-native')],
                capture_output=True, text=True,
            )
            self.assertEqual(bad.returncode, 1)

            # Missing frozen file is rejected.
            (root / 'impl-evaluation' / 'host_candidate_evaluation.py').unlink()
            missing = subprocess.run(
                [sys.executable, '-B', str(HOST_CLI), 'implementation-snapshot',
                 '--verify', str(root / 'impl-evaluation')],
                capture_output=True, text=True,
            )
            self.assertEqual(missing.returncode, 1)

    def test_candidate_gains_cli_matches_gain_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt = {
                'metric': 'rmse',
                'mode': 'min',
                'protocol': 'cv5',
                'value': 0.80,
            }
            manifest = {
                'baselines': {
                    'initial': {'evaluation': {'metric': 'rmse', 'mode': 'min', 'protocol': 'cv5', 'value': 1.00}},
                    'public': {'evaluation': {'metric': 'rmse', 'mode': 'min', 'protocol': 'cv5', 'value': 0.90}},
                },
                'selected': {'evaluation': {'metric': 'rmse', 'mode': 'min', 'protocol': 'cv5', 'value': 0.85}},
            }
            receipt_path = root / 'RECEIPT.json'
            manifest_path = root / 'STARTPOINT.json'
            out_path = root / 'GAINS.json'
            receipt_path.write_text(json.dumps(receipt))
            manifest_path.write_text(json.dumps(manifest))

            proc = subprocess.run(
                [sys.executable, '-B', str(HOST_CLI), 'candidate-gains',
                 '--receipt', str(receipt_path),
                 '--manifest', str(manifest_path),
                 '--output', str(out_path)],
                capture_output=True, text=True, check=True,
            )
            report = json.loads(proc.stdout)
            self.assertEqual(json.loads(out_path.read_text()), report)
            self.assertEqual(report['status'], 'comparable_development_scores')
            self.assertAlmostEqual(report['total_gain'], 0.20)
            self.assertAlmostEqual(report['research_gain'], 0.10)
            self.assertAlmostEqual(report['gain_over_startpoint'], 0.05)

    def test_terminate_tree_cli_kills_subprocess_session(self):
        child = subprocess.Popen(
            [sys.executable, '-c', 'import time; time.sleep(60)'],
            start_new_session=True,
        )
        try:
            proc = subprocess.run(
                [sys.executable, '-B', str(HOST_CLI), 'terminate-tree', '--pid', str(child.pid)],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(proc.returncode, 0)
            code = child.wait(timeout=5)
            self.assertNotEqual(code, 0)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=3)

    def test_gpu_job_status_cli_ok_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / 'work'
            work.mkdir()
            rows_path = root / 'rows.json'
            out_path = root / 'status.json'
            rows_path.write_text(json.dumps([
                {'job_id': 'own', 'index': 1, 'mib': 1024, 'deadline_epoch': time.time() + 60},
            ]))
            seen = []

            class StubRemoteGPU:
                ok_value = True

                def __init__(self, settings, workspace, evidence):
                    seen.append((settings, workspace, evidence))

                def request(self, command):
                    seen.append(('request', command))
                    return {'ok': self.ok_value, 'ActiveState': 'active'}

            env = {
                'RSI_GPU_REMOTE_HOST': 'gpu-host',
                'RSI_GPU_LOGIN_USER': 'tester',
                'RSI_REMOTE_BASE': '/remote/base',
            }
            with patch.dict(os.environ, env, clear=False), patch('rsi_ml.remote_gpu.RemoteGPU', StubRemoteGPU):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    code = host_cli.main([
                        'gpu-job-status',
                        '--rows-json', str(rows_path),
                        '--workspace', str(work),
                        '--output', str(out_path),
                    ])
                self.assertEqual(code, 0)
                payload = json.loads(out_path.read_text())
                self.assertEqual(json.loads(buf.getvalue()), payload)
                self.assertEqual([item['job_id'] for item in payload['jobs']], ['own'])
                self.assertEqual(seen[0][0]['host'], 'gpu-host')
                self.assertEqual(seen[1], ('request', {'op': 'status', 'name': 'own'}))

                StubRemoteGPU.ok_value = False
                fail_code = host_cli.main([
                    'gpu-job-status',
                    '--rows-json', str(rows_path),
                    '--workspace', str(work),
                ])
                self.assertEqual(fail_code, 1)

    def test_resources_subcommand_dispatches_to_resources_module(self):
        proc = subprocess.run(
            [sys.executable, '-B', str(HOST_CLI), 'resources', '--help'],
            capture_output=True, text=True, check=True,
        )
        self.assertIn('--registry', proc.stdout)


if __name__ == '__main__':
    unittest.main()
