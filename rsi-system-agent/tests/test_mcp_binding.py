"""Common MCP materialization; no service/model/network calls."""
import copy
from pathlib import Path
import tempfile
import unittest

from rsi_agent.bridge import read_json
from rsi_agent.mcp_binding import prepare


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


if __name__ == '__main__':
    unittest.main()
