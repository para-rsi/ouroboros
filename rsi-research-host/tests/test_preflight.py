"""Preflight keeps missing authorization and untested execution visible."""
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from rsi_ml.preflight import ROOT, check, native_probe


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = self.root / 'inputs'
        self.input.mkdir()
        (self.input / 'INDEX.md').write_text('fixture')
        # Fixture values test validation only, never authorize a model call.
        self.config = {'task': {'rules': ['fixture'], 'metrics': ['fixture'],
                                'startpoint': 'inputs'},
                       'budget': {'deadline_epoch': time.time()+60, 'model_requests': 1,
                                  'request_bytes': 1024, 'max_output_tokens': 16, 'gpu_seconds': 0},
                       'inputs': {'p_path': 'inputs', 'm_path': 'inputs', 'history_paths': []},
                       'native': {'host_source': str(ROOT), 'python': sys.executable,
                                  'claude': '/bin/true', 'readonly_paths': []}}
        self.config_path = self.root / 'CONFIG.json'

    def run_check(self):
        self.config_path.write_text(json.dumps(self.config))
        return check(self.config_path, self.root / 'new-workspace')

    def test_existing_inputs_are_not_reported_as_executable(self):
        result = self.run_check()
        self.assertEqual(result['status'], 'untested')
        self.assertIn('asset_load_execution', result['untested'])
        self.assertIn('namespace', result['untested'])
        self.assertEqual(result['identity']['scope'], 'host')

    def test_missing_budget_is_blocked_instead_of_reusing_old_budget(self):
        self.config['budget']['deadline_epoch'] = None
        result = self.run_check()
        self.assertEqual(result['status'], 'blocked')
        self.assertIn('budget.deadline_epoch', result['blockers'])

    def test_missing_input_blocks_before_native_launch(self):
        self.config['inputs']['p_path'] = 'missing'
        result = self.run_check()
        self.assertIn('exists:' + str(self.root/'missing'), result['blockers'])

    def test_mapped_readonly_source_is_checked_and_target_is_passed_to_native(self):
        workspace = self.root / 'workspace'
        (workspace / 'control').mkdir(parents=True)
        mapping = {'source': str(self.input), 'target': '/task-only-input'}
        self.config['native']['readonly_paths'] = [mapping]
        self.config_path.write_text(json.dumps(self.config))
        sys.path.insert(0, str(ROOT/'control/housing-v3-ds41-20261023'))
        import ds41_runtime
        with patch.object(ds41_runtime, 'run_turn', return_value={'exit_code': 1}) as run:
            result = check(self.config_path, workspace, native=True)
        self.assertIn(mapping, run.call_args.kwargs['readonly_extra'])
        self.assertIn('/task-only-input', run.call_args.kwargs['command_override'][-1])
        self.assertFalse(any(name.startswith('exists:/task-only-input') for name in result['blockers']))

    def test_expired_budget_and_nonzero_gpu_are_blocked(self):
        self.config['budget'].update(deadline_epoch=time.time()-1, gpu_seconds=1)
        result = self.run_check()
        self.assertIn('budget.deadline_epoch', result['blockers'])
        self.assertIn('budget.gpu_seconds', result['blockers'])

    def test_cpu_only_preflight_rejects_a_stale_gpu_service_allocation(self):
        self.config['mcp']={'binding':{'gpu_mib':80000,'gpu_seconds_budget':100}}
        self.assertIn('budget.gpu_seconds',self.run_check()['blockers'])
        self.config['mcp']['binding']['gpu_seconds_budget']=0
        self.assertNotIn('budget.gpu_seconds',self.run_check()['blockers'])

    def test_native_payload_reports_read_failure_and_missing_import(self):
        output = self.root/'probe.json'
        native_probe([str(self.root/'missing')], ['_rsi_missing_dependency_fixture'], str(output))
        result = json.loads(output.read_text())
        self.assertFalse(result['paths'][0]['accessible'])
        self.assertEqual(result['imports'][0]['status'], 'fail')
        self.assertTrue(result['cpu_execution'])

    def test_workspace_python_wrapper_is_not_mounted_readonly_as_whole_workspace(self):
        # Regression: treating artifacts/python as bin/python made the whole
        # research workspace read-only and prevented writing the probe result.
        workspace = self.root/'workspace'
        (workspace/'control').mkdir(parents=True)
        python = workspace/'artifacts/python'
        python.parent.mkdir()
        python.write_text('#!/bin/sh\n')
        python.chmod(0o700)
        self.config['native']['python'] = str(python)
        self.config_path.write_text(json.dumps(self.config))
        sys.path.insert(0, str(ROOT/'control/housing-v3-ds41-20261023'))
        import ds41_runtime
        with patch.object(ds41_runtime, 'run_turn', return_value={'exit_code':1}) as run:
            check(self.config_path, workspace, native=True)
        self.assertNotIn(workspace, run.call_args.kwargs['readonly_extra'])

    def test_declared_native_dollar_budget_requires_valid_price_and_closeout_dollars(self):
        self.config.update(backend='native', condition='D', model={'name': 'fixture-model'},
                           closeout={'seconds': 60, 'model_requests': 2})
        self.config['budget']['api_usd_limit'] = -1
        blocked = self.run_check()
        self.assertEqual(blocked['status'], 'blocked')
        self.assertIn('budget.api_usd_limit', blocked['blockers'])
        self.assertIn('api_pricing', blocked['blockers'])
        self.assertIn('closeout.api_usd', blocked['blockers'])
        self.config['budget']['api_usd_limit'] = 10.0
        self.config['closeout']['api_usd'] = 2.0
        self.config['api_pricing'] = {'fixture-model': {
            'input_usd_per_million': 1.0, 'output_usd_per_million': 2.0,
            'max_input_tokens': 32768, 'max_output_tokens': 8192,
            'usage_semantics': 'total_tokens', 'source': 'fixture'}}
        ready = self.run_check()
        self.assertNotIn('budget.api_usd_limit', ready['blockers'])
        self.assertNotIn('api_pricing', ready['blockers'])
        self.assertNotIn('closeout.api_usd', ready['blockers'])

    def test_time_only_native_preflight_does_not_require_money_or_request_caps(self):
        for condition in ('S','I','D'):
            with self.subTest(condition=condition):
                self.config.update(backend='native', condition=condition,
                                   model={'name':'fixture-model'}, closeout={'seconds':5} if condition=='D' else {})
                for key in ('model_requests','request_bytes','api_usd_limit'):
                    self.config['budget'].pop(key,None)
                result = self.run_check()
                self.assertFalse(any(k in result['blockers'] for k in
                    ('budget.model_requests','budget.request_bytes','budget.api_usd_limit','api_pricing','closeout.api_usd')))
                checks = {r['name']:r for r in result['checks']}
                self.assertIsNone(checks['budget.model_requests']['evidence'])
                self.assertEqual(checks['budget.model_requests']['status'],'pass')
                self.config['budget'].update(model_requests=None,request_bytes=None)
                nullable=self.run_check()
                self.assertNotIn('budget.model_requests',nullable['blockers'])
                self.assertNotIn('budget.request_bytes',nullable['blockers'])

    def test_gpu_runtime_script_drift_is_blocked_in_preflight_until_synced(self):
        local_rt = self.root / 'shared-gpu3-runtime'
        local_rt.mkdir()
        (local_rt / 'gpu52_job.py').write_text('# outdated worker\n')
        (local_rt / 'namespace.py').write_bytes((ROOT / 'remote-runtime/namespace.py').read_bytes())
        env_file = self.root / 'host-env.json'
        env_file.write_text(json.dumps({'RSI_GPU_REMOTE_POOLS': {
            'gpu52': {'host': '172.28.4.52', 'base': '/remote/only/runtime', 'indices': [0]},
            'gpu3': {'host': '172.28.4.3', 'base': str(local_rt), 'local_base': str(local_rt), 'indices': [1]}}}))
        self.config['budget']['gpu_seconds'] = 60
        self.config['mcp'] = {'host_environment_file': str(env_file),
                              'binding': {'gpu_seconds_budget': 60, 'gpu_mib': 2048, 'gpu_hosts': ['gpu52', 'gpu3']}}
        drifted = self.run_check()
        self.assertEqual(drifted['status'], 'blocked')
        self.assertIn('gpu_runtime_sync:gpu3:gpu52_job.py', drifted['blockers'])
        self.assertIn('gpu_runtime_sync:gpu52', drifted['untested'])
        (local_rt / 'gpu52_job.py').write_bytes((ROOT / 'remote-runtime/gpu52_job.py').read_bytes())
        synced = self.run_check()
        self.assertEqual(synced['blockers'], [])
        checks = {item['name']: item['status'] for item in synced['checks']}
        self.assertEqual(checks['gpu_runtime_sync:gpu3:gpu52_job.py'], 'pass')
        self.assertEqual(checks['gpu_runtime_sync:gpu3:namespace.py'], 'pass')


if __name__ == '__main__':
    unittest.main()
