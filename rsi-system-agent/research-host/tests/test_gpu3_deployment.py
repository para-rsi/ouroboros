import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rsi_ml.remote_gpu import RemoteGPU

ROOT = Path(__file__).resolve().parents[1]


class GPU3DeploymentTests(unittest.TestCase):
    def test_gpu3_only_pool_never_scans_other_hosts(self):
        spec = importlib.util.spec_from_file_location('gpu3_pool_under_test', ROOT / 'control/kaggle19-baseline-20261024/gpu_sched.py')
        with patch.dict(os.environ, {'RSI_GPU_REMOTE_LABEL': 'gpu3', 'RSI_GPU_SCAN_HOSTS': 'gpu3'}):
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        with patch.object(module, '_nvidia', return_value=[]) as scan:
            module.scan()
        self.assertEqual([c.args[0] for c in scan.call_args_list], ['gpu3'])

    def test_mid_replay_waits_for_the_same_arms_training_allocation(self):
        spec = importlib.util.spec_from_file_location('gpu3_shared_budget', ROOT / 'control/kaggle19-baseline-20261024/gpu_sched.py')
        module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        state={'reservations':{'training':{'job_id':'training','active':True,'cid':'arm-a','resource_owner':'arm-a','mib':32768,'host':'gpu3','index':1}}}
        with tempfile.TemporaryDirectory() as d, patch.object(module,'STATE',Path(d)/'state.json'),patch.object(module,'LOCK',Path(d)/'lock'),patch.object(module,'_load',return_value=state),patch.object(module,'scan') as scan:
            result=module.allocate('mid-replay',32768,9999999999,cid='arm-a-mid',resource_owner='arm-a')
        self.assertEqual(result['status'],'queued_workspace_busy')
        scan.assert_not_called()

    def test_renamed_remote_pool_is_used_by_the_default_scan(self):
        spec=importlib.util.spec_from_file_location('renamed_default_pool',ROOT/'control/kaggle19-baseline-20261024/gpu_sched.py')
        environment=dict(os.environ);environment.pop('RSI_GPU_SCAN_HOSTS',None);environment['RSI_GPU_REMOTE_LABEL']='gpu-custom'
        with patch.dict(os.environ,environment,clear=True):
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.assertEqual(module.SCAN_HOSTS,('gpu16','gpu-custom'))
        with patch.object(module.subprocess,'run',side_effect=AssertionError('Unknown label must not use the local GPU')):
            with self.assertRaises(ValueError):module._nvidia('gpu-typo')

    def test_data_mount_mapping_is_explicit_and_prefix_scoped(self):
        spec = importlib.util.spec_from_file_location('configured_data_paths', ROOT / 'control/kaggle19-baseline-20261024/gpu_sched.py')
        module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.assertEqual(module.map_data_path('/remote/data/train','/remote/data','/local/data'),'/local/data/train')
        self.assertEqual(module.map_data_path('/remote/database/train','/remote/data','/local/data'),'/remote/database/train')
        self.assertEqual(module.map_data_path('/remote/data/train','',''),'/remote/data/train')

    def test_confirmed_shared_workspace_does_not_rsync_the_same_files(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            workspace = base / 'workspaces' / 'demo-task'
            (workspace / 'artifacts').mkdir(parents=True)
            (workspace / 'artifacts/file.txt').write_text('shared')
            settings = {'host': 'gpu3', 'base': str(base), 'gpu': '1',
                        'gpu_limit_mib': 1024, 'deadline_epoch': 1,
                        'shared_workspace': True}
            client = RemoteGPU(settings, workspace, base)
            with patch('rsi_ml.remote_gpu.subprocess.run', side_effect=AssertionError('Do not copy an already shared workspace')):
                result = client.transfer('push', ['artifacts/file.txt'])
            self.assertTrue(result['ok'])
            self.assertEqual(result['transport'], 'shared_workspace')


if __name__ == '__main__':
    unittest.main()
