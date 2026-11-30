"""Previously failing supported tool uses; no model, GPU or platform writes."""
import importlib.util
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsi_agent import tools
from rsi_agent.host_tools import assets, service, sources
from rsi_agent.host_tools import assets_cache


class ToolRepairTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.end = time.time() + 120

    def bind(self, names):
        tools.write(self.root/'control/BASELINE_SUPPORT.json',
                    {'deadline_epoch': self.end, 'tool_capabilities': names})

    def receipt(self, args, status='ready'):
        record = {'id': args['id'], 'status': status, 'request': args}
        tools.write(self.root/'control/support-receipts/public_asset'/(args['id']+'.json'), record)
        return record

    def test_service_restores_old_completed_receipt_without_relaunch(self):
        self.bind(['public_asset'])
        args = {'id': 'one', 'kind': 'model', 'ref': 'owner/model/PyTorch/main', 'version': '1'}
        expected = self.receipt(args)
        tools.write(self.root/'PUBLIC_ASSET_REQUEST.json', args)
        tools.write(self.root/'PUBLIC_ASSET_RESPONSE.json', {'id': 'two', 'status': 'ready'})
        with patch.object(service, 'run_bounded', side_effect=AssertionError('already completed')):
            service.serve_assets(self.root)
        self.assertEqual(tools.read(self.root/'PUBLIC_ASSET_RESPONSE.json'), expected)

    def test_client_can_query_old_receipt_while_another_request_is_running(self):
        self.bind(['public_asset'])
        tools.write(self.root/'artifacts/mcp-search/service.json',
                    {'status': 'running', 'checked_epoch': time.time()})
        args = {'id': 'one', 'kind': 'model', 'ref': 'owner/first/PyTorch/main', 'version': '1'}
        expected = self.receipt(args)
        active = {'id': 'two', 'kind': 'model', 'ref': 'owner/second/PyTorch/main', 'version': '1'}
        tools.write(self.root/'PUBLIC_ASSET_REQUEST.json', active)
        tools.write(self.root/'PUBLIC_ASSET_RESPONSE.json', {'id': 'two', 'status': 'running'})
        with patch.object(tools, 'wait_response', side_effect=AssertionError('receipt is already stored')):
            self.assertEqual(tools.request(self.root, 'public_asset', args), expected)
        self.assertEqual(tools.read(self.root/'PUBLIC_ASSET_REQUEST.json'), active)
        self.assertEqual(tools.read(self.root/'PUBLIC_ASSET_RESPONSE.json')['id'], 'two')

    def test_old_request_id_cannot_be_reused_for_different_asset(self):
        self.bind(['public_asset'])
        tools.write(self.root/'artifacts/mcp-search/service.json',
                    {'status': 'running', 'checked_epoch': time.time()})
        old = {'id': 'one', 'kind': 'model', 'ref': 'owner/first/PyTorch/main'}
        self.receipt(old)
        tools.write(self.root/'PUBLIC_ASSET_REQUEST.json', {'id': 'two'})
        tools.write(self.root/'PUBLIC_ASSET_RESPONSE.json', {'id': 'two', 'status': 'ready'})
        with patch.object(tools, 'wait_response', side_effect=AssertionError('reused id must be rejected')), self.assertRaisesRegex(ValueError, 'different work'):
            tools.request(self.root, 'public_asset', {**old, 'ref': 'owner/changed/PyTorch/main'})

    def test_small_prepared_cache_does_not_require_ten_gib(self):
        cache = self.root/'cache'; cache.mkdir(); (cache/'weights.pt').write_bytes(b'8 bytes!')
        index = self.root/'index.json'
        tools.write(index, {'model:owner/model/PyTorch/main/1': {
            'files_directory': str(cache), 'source_url': 'https://www.kaggle.com/models/owner/model'}})
        result = self.root/'result.json'
        with patch.object(assets_cache, 'CACHE_INDEX', index), \
             patch('shutil.disk_usage', return_value=SimpleNamespace(free=5*1024**3)), \
             patch.object(sources, 'host_kaggle_api', side_effect=AssertionError('use prepared cache')):
            assets.download('model', 'owner/model/PyTorch/main/1', self.root/'out', result)
        value = tools.read(result)
        self.assertEqual(value['status'], 'ready')
        self.assertEqual((Path(value['files_directory'])/'weights.pt').read_bytes(), b'8 bytes!')

    def test_gpu_only_registration_can_read_completed_job_without_research_service(self):
        self.bind(['gpu_run'])
        args = {'id': 'owned-job', 'command': ['python', 'train.py']}
        tools.write(self.root/'GPU_REQUEST.json', args)
        tools.write(self.root/'GPU_RESPONSE.json', {'id': 'owned-job', 'status': 'completed'})
        self.assertEqual(tools.request(self.root, 'gpu_run', args)['status'], 'completed')
        self.assertEqual([item['name'] for item in tools.available(self.root)], ['gpu_run'])

    def test_mid_only_registration_can_read_own_feedback_without_research_service(self):
        self.bind(['mid_status'])
        tools.write(self.root/'MID_FEEDBACK.json', {'status': 'scored', 'public_score': .5})
        self.assertEqual(tools.request(self.root, 'mid_status', {})['public_score'], .5)

    def test_mixed_registration_does_not_tie_gpu_status_to_failed_public_service(self):
        self.bind(['gpu_run', 'kaggle_read'])
        args = {'id': 'owned-job', 'command': ['python', 'train.py']}
        tools.write(self.root/'GPU_REQUEST.json', args)
        tools.write(self.root/'GPU_RESPONSE.json', {'id': 'owned-job', 'status': 'completed'})
        self.assertEqual(tools.request(self.root, 'gpu_run', args)['status'], 'completed')
        with self.assertRaisesRegex(ValueError, 'not running'):
            tools.available(self.root)  # MCP startup must still reject missing required public tools.

    def test_discussion_list_uses_canonical_sdk_entry_and_preserves_paging(self):
        response = {'status': 'ok', 'topics': [{'title': 'synthetic'}]}
        arguments = {'action': 'discussion_list', 'competition': 'synthetic',
                     'sort': 'updated', 'page': 2, 'limit': 30}
        with patch.object(service.subprocess, 'run', return_value=SimpleNamespace(
                stdout=json.dumps(response), returncode=0)) as call:
            self.assertEqual(service.execute('kaggle_read', arguments, self.root, self.end), response)
        argv = call.call_args.args[0]
        module = argv[argv.index('-m')+1]
        self.assertEqual(module, 'rsi_agent.host_tools.discussions')
        self.assertIsNotNone(importlib.util.find_spec(module))
        self.assertEqual(argv[argv.index('--page')+1], '2')
        self.assertEqual(argv[argv.index('--limit')+1], '30')


if __name__ == '__main__':
    unittest.main()
