"""Host-side unit tests for the pluggable thin_loop native executor."""
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

from rsi_ml import native_execution, preflight


class ThinLoopHostTests(unittest.TestCase):
    def test_build_thin_loop_cli_writes_spec_and_checks_required_mcp(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ws = tmp / 'ws'
            ev = tmp / 'ev'
            ws.mkdir()
            ev.mkdir()
            script = tmp / 'thin_loop_runtime.py'
            script.write_text('# stub\n')
            mcp_path = ws / 'mcp.json'
            mcp_path.write_text(json.dumps({'mcpServers': {'research': {'command': sys.executable, 'args': []}}}))
            req = {
                'workspace': str(ws),
                'evidence': str(ev),
                'session': 's-1',
                'resume': False,
                'deadline_epoch': time.time() + 120,
                'native': {
                    'executor': 'thin_loop',
                    'python': sys.executable,
                    'thin_loop_script': str(script),
                    'protocol': 'responses',
                    'thin_loop_middlewares': ['compaction', 'anti_spin'],
                },
                'cli': {
                    'model': 'test-model',
                    'tools': 'Read,Edit,Bash',
                    'max_output_tokens': 4096,
                    'max_turns': 12,
                    'json_schema': {'type': 'object'},
                    'output_path': str(ws / 'RETURN.json'),
                },
                'mcp': {'config_path': str(mcp_path), 'required_servers': ['research']},
            }
            argv = native_execution.build_cli(req, ws / 'settings.json')
            self.assertEqual(argv[0], str(Path(sys.executable).resolve()))
            self.assertEqual(argv[2], str(script.resolve()))
            spec_path = Path(argv[4])
            self.assertTrue(spec_path.is_file())
            spec = json.loads(spec_path.read_text())
            self.assertEqual(spec['protocol'], 'responses')
            self.assertEqual(spec['middlewares'], ['compaction', 'anti_spin'])
            self.assertEqual(spec['required_servers'], ['research'])

            # Missing required MCP server still fails fast.
            req_missing = {**req, 'mcp': {'config_path': str(mcp_path), 'required_servers': ['missing']}}
            with self.assertRaisesRegex(ValueError, 'Required MCP server is absent'):
                native_execution.build_cli(req_missing, ws / 'settings.json')

    def test_preflight_accepts_thin_loop_using_native_python(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for d in ('P', 'M', 'sp', 'ws/control'):
                (tmp / d).mkdir(parents=True)
            cfg = {
                'backend': 'native',
                'condition': 'D',
                'inputs': {'p_path': str(tmp / 'P'), 'm_path': str(tmp / 'M'), 'history_paths': []},
                'task': {'startpoint': str(tmp / 'sp'), 'rules': ['r'], 'metrics': {'primary': 'm'}},
                'model': {'name': 'm1'},
                'budget': {
                    'deadline_epoch': time.time() + 600,
                    'model_requests': None, 'request_bytes': None,
                    'max_output_tokens': 4096, 'gpu_seconds': 0,
                },
                'native': {
                    'executor': 'thin_loop',
                    'host_source': str(preflight.ROOT),
                    'python': sys.executable,
                },
            }
            cfg_path = tmp / 'CONFIG.json'
            cfg_path.write_text(json.dumps(cfg))
            report = preflight.check(cfg_path, tmp / 'ws', native=False)
            checks = {c['name']: c['status'] for c in report['checks']}
            self.assertEqual(checks['native_cli'], 'pass')
            self.assertEqual(report['blockers'], [])


if __name__ == '__main__':
    unittest.main()
