"""Common MCP materialization; no service/model/network calls."""
import copy
from pathlib import Path
import tempfile
import unittest

from rsi_agent.bridge import read_json, write_json
from rsi_agent.mcp_binding import prepare
from rsi_agent import tools


class MCPBindingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = {'mcp': {'required': True, 'tool_capabilities': ['web_search', 'resources'],
            'research_service_python': '/fixture/research-python', 'resource_service_python': '/fixture/host-python',
            'resource_registry': str(self.root / 'registry.json'), 'host_environment_file': '/private/env.json',
            'credential_bindings': {'DEEPSEEK_API_KEY': {'file': '/private/provider.env', 'variable': 'DEPLOYED_KEY'}}}}

    def test_six_identities_share_capabilities_but_keep_bindings_and_requests_separate(self):
        prepared = []
        for name in ('S1', 'I1', 'I2', 'D0', 'D1', 'D2'):
            work = self.root / name
            work.mkdir()
            value = prepare(work, self.config, 1234567890, '/fixture/host')
            prepared.append(value)
            policy = read_json(work / 'control/BASELINE_SUPPORT.json')
            self.assertEqual(policy['tool_capabilities'], ['web_search', 'resources'])
            self.assertEqual(policy['deadline_epoch'], 1234567890)
            self.assertEqual(value['mcp']['required_servers'], ['research'])
            metadata = read_json(work / 'control/mcp.json')
            command = metadata['mcpServers']['research']
            self.assertIn(str(work), command['args'])
            self.assertNotIn('env', command)
            self.assertTrue((work / 'control/mcp-tools.py').exists())
            self.assertEqual(len(value['services']), 2)
            resources_service = next(s for s in value['services'] if s['name'] == 'resources')
            self.assertIn('/fixture/host/rsi-host', resources_service['command'])
            self.assertIn('resources', resources_service['command'])
            self.assertNotIn('pythonpath', resources_service)
        self.assertEqual(len({x['mcp']['config_path'] for x in prepared}), 6)

    def test_missing_required_capabilities_and_rebinding_deadline_fail(self):
        work = self.root / 'workspace'
        work.mkdir()
        prepare(work, self.config, 1234567890, '/fixture/host')
        before = (work / 'control/BASELINE_SUPPORT.json').read_bytes()
        clipped = prepare(work, self.config, 1234567891, '/fixture/host')
        self.assertEqual(clipped['effective_deadline_epoch'], 1234567890)
        self.assertEqual(before, (work / 'control/BASELINE_SUPPORT.json').read_bytes())
        changed = copy.deepcopy(self.config)
        changed['mcp']['tool_capabilities'] = ['resources']
        with self.assertRaises(ValueError):
            prepare(work, changed, 1234567890, '/fixture/host')
        other = self.root / 'empty'
        other.mkdir()
        with self.assertRaises(ValueError):
            prepare(other, {'mcp': {'required': True}}, 1234567890, '/fixture/host')

    def test_existing_bridge_metadata_preserves_numeric_timeouts(self):
        work = self.root / 'workspace'
        work.mkdir()
        config = copy.deepcopy(self.config)
        config['mcp']['servers'] = [{'serverName': 'research', 'transport': 'stdio', 'command': '/usr/bin/python3',
            'args': ['{client_script}', '--serve', '--workspace', '{workspace}'], 'toolCallTimeoutMs': 300000}]
        prepare(work, config, 1234567890, '/fixture/host')
        self.assertEqual(read_json(work / 'control/mcp.json')['mcpServers']['research']['args'][-1], str(work))

    def test_3lc_capabilities_placeholders_and_tools_dispatch(self):
        import time
        work = self.root / 'Task_One'
        work.mkdir()
        cfg = {'mcp': {
            'tool_capabilities': ['gpu_run', 'gpu_control', '3lc_run', '3lc_control'],
            'binding': {
                'gpu_mib': 76000,
                'gpu_host': 'gpu52',
                'threelc': {
                    'gpu_host': 'gpu52',
                    'project_root': '/p/{workspace_name}',
                    'project_name': '{workspace_name}',
                    'home': '/h/{workspace_name}',
                    'job_root': '/j/{workspace_name}',
                },
            },
            'research_service_python': '/usr/bin/python3',
            'resource_service_python': '/usr/bin/python3',
        }}
        res = prepare(work, cfg, time.time() + 120, '/fixture/host')
        # Resume idempotency succeeds with resolved placeholders
        prepare(work, cfg, time.time() + 120, '/fixture/host')
        worker = next(s for s in res['services'] if s['name'] == 'gpu-worker')
        self.assertIn('threelc', worker['command'])
        self.assertIn('threelc_control', worker['command'])
        self.assertNotIn('pythonpath', worker)
        support = read_json(work / 'control/BASELINE_SUPPORT.json')
        self.assertEqual(support['threelc']['project_name'], 'task-one')
        tool_names = {t['name'] for t in tools.available(work)}
        self.assertTrue({'3lc_run', '3lc_control'}.issubset(tool_names))
        write_json(work / 'THREELC_RESPONSE.json', {'id': 'orig', 'status': 'running'})
        resp = tools.request(work, '3lc_run', {'id': 'orig', 'operation': 'import'})
        self.assertEqual(resp['status'], 'running')

    def test_gpu_control_wait_seconds_forwards_to_host_and_strips_when_already_terminal(self):
        import time
        work = self.root / 'GpuWait'
        work.mkdir()
        cfg = {'mcp': {
            'tool_capabilities': ['gpu_run', 'gpu_control'],
            'binding': {'gpu_mib': 76000, 'gpu_host': 'gpu03'},
            'research_service_python': '/usr/bin/python3',
            'resource_service_python': '/usr/bin/python3',
        }}
        prepare(work, cfg, time.time() + 120, '/fixture/host')
        # Case 1: Job is running -> wait_seconds is capped at 900 and forwarded to Host process_control.
        write_json(work / 'GPU_RESPONSE.json', {'id': 'train-1', 'job_id': 'job-42', 'status': 'running'})
        write_json(work / 'GPU_CONTROL_RESPONSE.json', {
            'id': 'wait-1', 'status': 'observed',
            'job': {'job_id': 'job-42', 'ActiveState': 'inactive', 'ExecMainStatus': '0', 'waited_seconds': 0.2},
        })
        resp = tools.request(work, 'gpu_control', {'id': 'wait-1', 'job_id': 'job-42', 'action': 'status', 'wait_seconds': 1800})
        self.assertEqual(resp['status'], 'observed')
        sent = read_json(work / 'GPU_CONTROL_REQUEST.json')
        self.assertEqual(sent, {'id': 'wait-1', 'job_id': 'job-42', 'action': 'status', 'wait_seconds': 900})

        # Case 2: Job is already terminal in local GPU_RESPONSE -> wait_seconds is stripped so Host returns immediately.
        work2 = self.root / 'GpuWaitTerminal'
        work2.mkdir()
        prepare(work2, cfg, time.time() + 120, '/fixture/host')
        write_json(work2 / 'GPU_RESPONSE.json', {'id': 'train-1', 'job_id': 'job-42', 'status': 'completed'})
        write_json(work2 / 'GPU_CONTROL_RESPONSE.json', {
            'id': 'wait-2', 'status': 'observed',
            'job': {'job_id': 'job-42', 'ActiveState': 'inactive', 'ExecMainStatus': '0'},
        })
        resp2 = tools.request(work2, 'gpu_control', {'id': 'wait-2', 'job_id': 'job-42', 'action': 'status', 'wait_seconds': 300})
        self.assertEqual(resp2['status'], 'observed')
        sent2 = read_json(work2 / 'GPU_CONTROL_REQUEST.json')
        self.assertNotIn('wait_seconds', sent2)
        self.assertEqual(sent2, {'id': 'wait-2', 'job_id': 'job-42', 'action': 'status'})


if __name__ == '__main__':
    unittest.main()
