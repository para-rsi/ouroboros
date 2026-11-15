import importlib.util
import json
from pathlib import Path
import tempfile
import socket
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ported_gpu_worker', ROOT / 'remote-runtime/gpu52_job.py')
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class RemoteRuntimeTests(unittest.TestCase):
    def test_compiler_caches_use_writable_workspace_instead_of_small_rootfs(self):
        spec=importlib.util.spec_from_file_location('cache_namespace', ROOT/'remote-runtime/namespace.py')
        namespace=importlib.util.module_from_spec(spec);spec.loader.exec_module(namespace)
        with tempfile.TemporaryDirectory() as d:
            work=Path(d)/'owned'
            env=namespace.temporary_environment(str(work))
            for name in ['VLLM_CACHE_ROOT','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','FLASHINFER_WORKSPACE_BASE']:
                cache=Path(env[name])
                self.assertTrue(cache.is_relative_to(work))
                cache.mkdir(parents=True,exist_ok=True)
                (cache/'compiled-result').write_bytes(b'actual writable cache')
            self.assertNotEqual(env['VLLM_RPC_BASE_PATH'],env['VLLM_CACHE_ROOT'])

    def test_long_workspaces_still_allow_the_real_vllm_style_unix_socket(self):
        spec=importlib.util.spec_from_file_location('gpu_namespace', ROOT/'remote-runtime/namespace.py')
        namespace=importlib.util.module_from_spec(spec);spec.loader.exec_module(namespace)
        with tempfile.TemporaryDirectory() as d:
            work=str(Path(d)/('long-owned-workspace-'+'a'*90))
            env=namespace.temporary_environment(work)
            Path(env['TMPDIR']).mkdir(parents=True)
            self.assertTrue(Path(env['TMPDIR']).is_relative_to(work))
            rpc=Path(env.get('VLLM_RPC_BASE_PATH',env['TMPDIR']))/('rsi-test-'+Path(d).name)
            try:
                with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as channel:
                    channel.bind(str(rpc))
            finally:
                rpc.unlink(missing_ok=True)

    def test_system_manager_keeps_ordinary_identity_and_controls_the_same_units(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)
            (base/'deployment.json').write_text(json.dumps({'systemd_manager':'system'}))
            with patch.object(worker,'BASE',base),patch.object(worker.os,'getuid',return_value=1005),patch.object(worker.os,'getgid',return_value=1004):
                launch=worker.manager('systemd-run')
                control=worker.manager('systemctl')
            self.assertEqual(launch,['sudo','-n','systemd-run','--property=User=1005','--property=Group=1004'])
            self.assertEqual(control,['sudo','-n','systemctl'])
            self.assertNotIn('--user',launch+control)

    def test_absolute_workspace_data_symlink_gets_a_visible_readonly_target(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)/'runtime';base.mkdir()
            actual=Path(d)/'official-eeg';actual.mkdir()
            (actual/'sample.csv').write_text('signal\n1\n')
            work=base/'workspaces/fixture';work.mkdir(parents=True)
            (work/'data').symlink_to(actual,target_is_directory=True)
            view=base/'data/fixture';view.parent.mkdir();view.symlink_to(actual,target_is_directory=True)
            (base/'mounts.json').write_text('[]')
            request={'cid':'fixture','name':'probe','op':'start','gpu':'1','gpu_limit_mib':2048,
                     'deadline_epoch':time.time()+60,'data_view':str(view),'command':['python','probe.py']}
            with patch.object(worker,'BASE',base),patch.object(worker,'status',return_value={'ActiveState':'active'}),patch.object(worker.subprocess,'run',return_value=SimpleNamespace(returncode=0)):
                reply=worker.handle(request)
            self.assertTrue(reply['ok'])
            job=json.loads((base/'jobs/fixture/probe.json').read_text())
            self.assertIn({'source':str(view),'target':str(actual)},job['readonly'])
            self.assertEqual((work/'data').resolve(),actual)
            self.assertEqual((actual/'sample.csv').read_text(),'signal\n1\n')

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

    def test_dataset_alias_is_visible_without_rewriting_the_workspace_symlink(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)/'runtime';base.mkdir()
            actual=Path(d)/'actual';actual.mkdir();(actual/'train.csv').write_text('trace_id\n1\n')
            alias=Path(d)/'official-data';alias.symlink_to(actual,target_is_directory=True)
            work=base/'workspaces/fixture';work.mkdir(parents=True)
            (work/'data').symlink_to(alias,target_is_directory=True)
            view=base/'data/math';view.parent.mkdir();view.symlink_to(actual,target_is_directory=True)
            (base/'mounts.json').write_text('[]')
            request={'cid':'fixture','name':'alias','op':'start','gpu':'0','gpu_limit_mib':2048,
                     'deadline_epoch':time.time()+60,'data_view':str(view),'command':['python3','train.py']}
            with patch.object(worker,'BASE',base),patch.object(worker,'status',return_value={}), \
                 patch.object(worker.subprocess,'run',return_value=SimpleNamespace(returncode=0)):
                worker.handle(request)
            job=json.loads((base/'jobs/fixture/alias.json').read_text())
            self.assertIn({'source':str(view),'target':str(alias)},job['readonly'])
            self.assertEqual((work/'data').readlink(),alias)
            self.assertEqual(alias.readlink(),actual)


if __name__ == '__main__':
    unittest.main()
