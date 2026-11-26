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

    def test_ds41_namespace_temporary_environment_keeps_compiler_caches_off_tmpfs(self):
        spec=importlib.util.spec_from_file_location('local_ds41_namespace', ROOT/'control/housing-v3-ds41-20261023/ds41_namespace.py')
        namespace=importlib.util.module_from_spec(spec);spec.loader.exec_module(namespace)
        with tempfile.TemporaryDirectory() as d:
            work=Path(d)/'owned'
            env=namespace.temporary_environment(work)
            for name in ['VLLM_CACHE_ROOT','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','FLASHINFER_WORKSPACE_BASE','UV_CACHE_DIR','TMPDIR']:
                self.assertTrue(Path(env[name]).is_relative_to(work/'artifacts'))
            self.assertEqual(env['VLLM_RPC_BASE_PATH'],'/tmp')

    def test_start_honors_explicit_readonly_paths_external_data_view_and_registered_venv(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)/'runtime';base.mkdir()
            work=base/'workspaces/fixture';(work/'control').mkdir(parents=True)
            gpu16_target=Path(d)/'gpu16-data';gpu16_target.mkdir()
            (work/'data').symlink_to(gpu16_target,target_is_directory=True)
            (work/'control/RESOURCE_MOUNTS.json').write_text(json.dumps(['/unmapped/gpu16/only/model']))
            ext_view=Path(d)/'shared-eeg-dataset';ext_view.mkdir()
            mapped_asset=Path(d)/'shared-model';mapped_asset.mkdir()
            venv=Path(d)/'remote-venv';(venv/'bin').mkdir(parents=True);(venv/'pyvenv.cfg').write_text('home = /usr/bin\n')
            (venv/'bin/python').write_text('#!/bin/sh\n');(venv/'bin/python').chmod(0o755)
            (base/'mounts.json').write_text(json.dumps([str(venv)]))
            request={'cid':'fixture','name':'train','op':'start','gpu':'0','gpu_limit_mib':2048,
                     'deadline_epoch':time.time()+60,'resource_owner':'owner-line-a',
                     'data_view':str(ext_view),
                     'readonly_paths':[{'source':str(mapped_asset),'target':'/unmapped/gpu16/only/model'}],
                     'command':['python','train.py']}
            with patch.object(worker,'BASE',base),patch.object(worker,'status',return_value={'ActiveState':'active'}), \
                 patch.object(worker.subprocess,'run',return_value=SimpleNamespace(returncode=0)):
                reply=worker.handle(request)
            self.assertTrue(reply['ok'])
            job=json.loads((base/'jobs/fixture/train.json').read_text())
            self.assertEqual(job['resource_owner'],'owner-line-a')
            self.assertEqual(job['python_bin'],str(venv/'bin'))
            self.assertNotIn('/unmapped/gpu16/only/model',job['readonly'])
            self.assertIn({'source':str(mapped_asset),'target':'/unmapped/gpu16/only/model'},job['readonly'])
            self.assertIn({'source':str(ext_view),'target':str(gpu16_target)},job['readonly'])

    def test_logs_op_reads_requested_workspace_artifact_tails(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)/'runtime';(base/'jobs/fixture').mkdir(parents=True)
            (base/'jobs/fixture/train.json').write_text('{}')
            (base/'jobs/fixture/train.out').write_text('stdout line\n')
            (base/'jobs/fixture/train.err').write_text('')
            art=base/'workspaces/fixture/artifacts';art.mkdir(parents=True)
            (art/'train.log').write_text('epoch=1 loss=0.42\n')
            with patch.object(worker,'BASE',base),patch.object(worker,'status',return_value={'ActiveState':'active'}):
                reply=worker.handle({'cid':'fixture','name':'train','op':'logs','paths':['artifacts/train.log']})
                with self.assertRaisesRegex(ValueError,'artifacts/'):
                    worker.handle({'cid':'fixture','name':'train','op':'logs','paths':['../secret']})
            self.assertTrue(reply['ok'])
            self.assertEqual(len(reply['files']),1)
            self.assertIn('loss=0.42',reply['files'][0]['tail'])

    def test_namespace_mounts_only_allocated_gpu_devices_and_resolves_uv_interpreter_backing(self):
        for rel in ('control/housing-v3-ds41-20261023/ds41_namespace.py','remote-runtime/namespace.py'):
            with self.subTest(namespace=rel):
                spec=importlib.util.spec_from_file_location('ns_'+Path(rel).stem,ROOT/rel)
                ns=importlib.util.module_from_spec(spec);spec.loader.exec_module(ns)
                with tempfile.TemporaryDirectory() as d:
                    dev=Path(d)/'dev';dev.mkdir()
                    for name in ('nvidia0','nvidia1','nvidia2','nvidia3','nvidiactl','nvidia-uvm','nvidia-modeset'):
                        (dev/name).write_text('')
                    (dev/'nvidia-caps').mkdir()
                    self.assertEqual(ns.gpu_device_names('',dev),[])
                    self.assertEqual(ns.gpu_device_names('2',dev),['nvidia-modeset','nvidia-uvm','nvidia2','nvidiactl'])
                    self.assertEqual(ns.gpu_device_names('0,3',dev),['nvidia-modeset','nvidia-uvm','nvidia0','nvidia3','nvidiactl'])
                    self.assertEqual(ns.visible_cuda_devices('',[]),'')
                    self.assertEqual(ns.visible_cuda_devices('0',ns.gpu_device_names('0',dev)),'0')
                    self.assertEqual(ns.visible_cuda_devices('2',ns.gpu_device_names('2',dev)),'0')
                    self.assertEqual(ns.visible_cuda_devices('0,3',ns.gpu_device_names('0,3',dev)),'0,1')
                    self.assertEqual(ns.visible_cuda_devices('7',ns.gpu_device_names('7',dev)),'')
                    rootfs=Path(d)/'rootfs';venv_bin=rootfs/'mnt/venv/bin';venv_bin.mkdir(parents=True)
                    (venv_bin/'python').symlink_to('python3')
                    (venv_bin/'python3').symlink_to('/opt/uv-python/cpython-3.12/bin/python3.12')
                    self.assertEqual(ns.python_backing_prefixes('/mnt/venv/bin',rootfs,'/mnt/work'),
                                     [Path('/opt/uv-python/cpython-3.12')])
                    mounted_py=rootfs/'opt/uv-python/cpython-3.12/bin/python3.12'
                    mounted_py.parent.mkdir(parents=True);mounted_py.write_text('#!/bin/sh\n')
                    self.assertEqual(ns.python_backing_prefixes('/mnt/venv/bin',rootfs,'/mnt/work'),[])

    def test_start_does_not_shadow_opt_rsi_scientific_python_wrapper_with_backing_interpreter(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)/'runtime';(base/'data').mkdir(parents=True)
            work=base/'workspaces/fixture';work.mkdir(parents=True)
            backing=Path(d)/'backing-python';(backing/'bin').mkdir(parents=True)
            (backing/'bin/python3').write_text('#!/bin/sh\n');(backing/'bin/python3').chmod(0o755)
            wrapper=base/'scientific-python';wrapper.write_text('#!/bin/sh\n');wrapper.chmod(0o755)
            (base/'mounts.json').write_text(json.dumps([
                str(backing),
                {'source':str(wrapper),'target':'/opt/rsi/python'},
                {'source':str(wrapper),'target':'/opt/rsi/python3'},
            ]))
            request={'cid':'fixture','name':'probe','op':'start','gpu':'0','gpu_limit_mib':2048,
                     'deadline_epoch':time.time()+60,'command':['python3','probe.py']}
            with patch.object(worker,'BASE',base),patch.object(worker,'status',return_value={'ActiveState':'active'}), \
                 patch.object(worker.subprocess,'run',return_value=SimpleNamespace(returncode=0)):
                reply=worker.handle(request)
            self.assertTrue(reply['ok'])
            job=json.loads((base/'jobs/fixture/probe.json').read_text())
            self.assertEqual(job['python_bin'],str(work/'.venv/bin'))

    def test_owner_slice_flattens_hyphens_and_matches_gpu_sample(self):
        long_owner = 'r1-t01-sota-rerank-df5b9d4a-1453-49f6-9e9e-3acbd54746a0'
        s = worker.owner_slice(long_owner)
        self.assertEqual(s, 'rsi-g52-r1_t01_sota_rerank_df5b9d4a_1453_49f6_9e9e_3acbd54746a0.slice')
        # Only 2 hyphens (rsi-g52-<flat>) so systemd creates 3 slices instead of 14 nested slices
        self.assertEqual(s.count('-'), 2)
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            (base / 'mounts.json').write_text('[]')
            request = {'cid': 'fixture', 'name': 'train', 'op': 'start',
                       'gpu': '0', 'gpu_limit_mib': 1024, 'deadline_epoch': time.time() + 60,
                       'resource_owner': long_owner, 'command': ['/usr/bin/python3', 'train.py']}
            with patch.object(worker, 'BASE', base), \
                 patch.object(worker, 'status', return_value={'ActiveState': 'active'}), \
                 patch.object(worker.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as execute:
                reply = worker.handle(request)
            self.assertTrue(reply['ok'])
            cmd = execute.call_args_list[0].args[0]
            self.assertIn('--slice=' + s, cmd)


if __name__ == '__main__':
    unittest.main()
