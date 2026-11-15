"""Two real scheduler destinations, synthetic device/RPC data only."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SOURCE=Path(__file__).resolve().parents[1]/'control/kaggle19-baseline-20261024/gpu_sched.py'


class MultiHostTests(unittest.TestCase):
    def test_pull_accepts_normal_workspace_results_but_preserves_control_files(self):
        from rsi_ml.remote_gpu import RemoteGPU
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp)/'owned';work.mkdir();(work/'control').mkdir();(work/'control/JOB.json').write_text('{}')
            bridge=RemoteGPU({'host':'fixture52','base':'/remote'},work,Path(tmp))
            with patch('rsi_ml.remote_gpu.subprocess.run') as rsync:
                result=bridge.transfer('pull',['result.csv','work/result.json'])
                self.assertTrue(result['ok']);self.assertEqual(rsync.call_count,2)
                with self.assertRaisesRegex(ValueError,'Host control'):bridge.transfer('pull',['control/JOB.json'])
                self.assertEqual(rsync.call_count,2)
            self.assertEqual((work/'control/JOB.json').read_text(),'{}')

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.pools={'gpu52':{'host':'fixture52','base':'/host52/runtime','indices':[0,1]},
                    'gpu3':{'host':'fixture3','base':'/host3/runtime','indices':[1,2]}}
        spec=importlib.util.spec_from_file_location('multi_gpu_pool',SOURCE)
        with patch.dict(os.environ,{'RSI_GPU_REMOTE_POOLS':json.dumps(self.pools),'RSI_GPU_SCAN_HOSTS':'gpu52,gpu3'}):
            self.pool=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.pool)
        self.pool.STATE=self.root/'leases.json';self.pool.LOCK=self.root/'leases.lock'

    def cards(self, host):
        return [{'host':host,'index':i,'uuid':host+'-'+str(i),'free_mib':70000,
                 'used_mib':0,'processes':[],'utilization_percent':0} for i in range(4)]

    def test_each_card_keeps_its_host_deployment_and_release_evidence(self):
        with patch.object(self.pool,'_nvidia',side_effect=self.cards):
            cards=self.pool.scan()
            self.assertEqual({(c['host'],c['index']) for c in cards},{('gpu52',0),('gpu52',1),('gpu3',1),('gpu3',2)})
            a=self.pool.allocate('a',2048,time.time()+30,host='gpu52',avoid_shared=True)
            b=self.pool.allocate('b',2048,time.time()+30,host='gpu3',avoid_shared=True)
        self.assertEqual(a['remote_deployment']['base'],'/host52/runtime')
        self.assertEqual(b['remote_deployment']['base'],'/host3/runtime')
        self.assertIn('fixture3',self.pool.remote_command(b))
        self.assertIn('/host3/runtime/gpu52_job.py',self.pool.remote_command(b)[-1])
        self.assertEqual(self.pool.release('b',{'kind':'gpu52','rc':0})['status'],'refused_bad_evidence')
        self.assertEqual(self.pool.release('b',{'kind':'gpu3','rc':0})['status'],'released')

    def test_compute_busy_card_is_rejected_even_when_memory_is_free(self):
        busy={**self.cards('gpu52')[0],'utilization_percent':100}
        with patch.object(self.pool,'scan',return_value=[busy]),patch.object(self.pool,'_nvidia',return_value=[busy]):
            self.assertEqual(self.pool.allocate('busy',2048,time.time()+30,avoid_shared=True)['status'],'queued_no_card')
        with patch.object(self.pool,'scan',return_value=[self.cards('gpu52')[0]]),patch.object(self.pool,'_nvidia',return_value=[busy]):
            self.assertEqual(self.pool.allocate('changed',2048,time.time()+30,avoid_shared=True)['status'],'raced_out')

    def test_remote_probe_uses_each_ssh_target(self):
        with patch.object(self.pool.subprocess,'run',return_value=SimpleNamespace(stdout='[]')) as run:
            self.pool._nvidia('gpu52');self.pool._nvidia('gpu3')
        self.assertEqual([c.args[0][-2] for c in run.call_args_list],['fixture52','fixture3'])

    def test_real_uppercase_campaign_failure_is_terminal_and_releases_both_hosts(self):
        work=self.root/'math-D-20261114-t01-27b-letter-readout';work.mkdir()
        for host in self.pools:
            job='bad-'+host
            with patch.object(self.pool,'_nvidia',side_effect=self.cards):
                allocation=self.pool.allocate(job,1024,time.time()+30,host=host,cid=work.name)
            with patch('rsi_ml.remote_gpu.RemoteGPU',side_effect=AssertionError('No RPC for a locally invalid identity')):
                result=self.pool._shared_remote(job,allocation,['probe'],work,self.root/job,time.time()+30,self.pools[host])
            self.assertTrue(result['terminal']);self.assertTrue(result['remote']['not_started'])
            self.assertEqual(result['release']['status'],'released')
            self.assertFalse(self.pool.binding(job)['active'])

    def test_queue_cancel_does_not_wait_out_the_whole_deadline(self):
        stop=self.root/'cancel.json'
        def busy(*args,**kwargs):stop.write_text('{}');return {'status':'queued_no_card'}
        with patch.object(self.pool,'allocate',side_effect=busy) as allocate:
            result=self.pool.wait_alloc('queued',2048,time.time()+30,poll=.001,cancel_path=stop)
        self.assertEqual(result['status'],'stopped_while_queued');self.assertEqual(allocate.call_count,1)

    def test_resource_probe_and_job_mount_use_explicit_target_paths(self):
        from rsi_ml.resources import target_probe
        target={'ssh':'fixture52','path_mappings':[{'source':'/mnt/disk2','target':'/mnt/shared/disk2'}]}
        with patch('rsi_ml.resources.subprocess.run',return_value=SimpleNamespace(returncode=0,stdout='{"readable":true}')) as run:
            target_probe('/mnt/disk2/weights/model',target)
        self.assertIn('/mnt/shared/disk2/weights/model',run.call_args.args[0][-1])
        work=self.root/'owned';(work/'control').mkdir(parents=True);(work/'data').mkdir()
        (work/'control/RESOURCE_MOUNTS.json').write_text(json.dumps(['/mnt/disk2/weights/model']))
        allocation={'index':0,'host':'gpu52','mib':1024,'remote_deployment':{
            **self.pools['gpu52'],'path_mappings':target['path_mappings'],'data_view':'/host52/runtime/data/math'}}
        with patch.object(self.pool,'_runtime'),patch.object(self.pool,'_shared_remote',return_value={}) as execute:
            self.pool._remote('mapped',allocation,['probe'],work,self.root/'evidence',time.time()+30,None,[],[])
        settings=execute.call_args.args[-1]
        self.assertIn({'source':'/mnt/shared/disk2/weights/model','target':'/mnt/disk2/weights/model'},settings['readonly_paths'])
        self.assertEqual(settings['data_view'],'/host52/runtime/data/math')

    def test_nonshared_prepared_dependencies_are_transferred_to_the_actual_workspace(self):
        work=self.root/'owned';dep=work/'artifacts/packages/overlay';dep.mkdir(parents=True)
        (dep/'module.py').write_text('value=1')
        (work/'control').mkdir();(work/'data').mkdir()
        (work/'control/RESOURCE_MOUNTS.json').write_text(json.dumps([str(dep)]))
        allocation={'index':0,'host':'gpu52','mib':1024,'remote_deployment':self.pools['gpu52']}
        with patch.object(self.pool,'_runtime'),patch.object(self.pool,'_shared_remote',return_value={}) as execute:
            self.pool._remote('deps',allocation,['probe'],work,self.root/'evidence',time.time()+30,None,[],[])
        settings=execute.call_args.args[-1]
        self.assertIn('artifacts/packages/overlay',settings['push_paths'])
        self.assertIn({'source':'/host52/runtime/workspaces/owned/artifacts/packages/overlay','target':str(dep)},settings['readonly_paths'])

    def test_shared_workspace_transfer_allows_distinct_local_and_remote_mount_prefixes(self):
        from rsi_ml.remote_gpu import RemoteGPU
        local_base=self.root/'gpu16-shared';work=local_base/'workspaces/cid1';(work/'artifacts').mkdir(parents=True)
        (work/'artifacts/out.csv').write_text('1\n')
        bridge=RemoteGPU({'host':'fixture52','base':'/mnt/nfs/gpu52-shared','local_base':str(local_base),'shared_workspace':True},
                         work,self.root/'evidence')
        with patch('rsi_ml.remote_gpu.subprocess.run',side_effect=AssertionError('Shared workspace must not rsync')):
            self.assertEqual(bridge.transfer('pull',['artifacts/out.csv'])['transport'],'shared_workspace')
        wrong=RemoteGPU({'host':'fixture52','base':'/mnt/nfs/gpu52-shared','local_base':str(local_base),'shared_workspace':True},
                        self.root/'wrong-place/cid1',self.root/'evidence2')
        with self.assertRaisesRegex(ValueError,'Shared workspace'):
            wrong.transfer('push',[])

    def test_nonshared_remote_pushes_public_assets_and_mounts_translated_resource_aliases(self):
        work=self.root/'owned';(work/'control').mkdir(parents=True);(work/'data').mkdir()
        (work/'artifacts/public-assets/python/dep1/files').mkdir(parents=True)
        (work/'control/RESOURCE_REFERENCES.json').write_text(json.dumps({
            'm1':{'asset_id':'m1','alias':'qwen','source_path':'/mnt/disk2/models/qwen','workspace_path':'artifacts/resources/qwen'}}))
        allocation={'index':0,'host':'gpu52','mib':1024,'remote_deployment':{
            **self.pools['gpu52'],'path_mappings':[{'source':'/mnt/disk2','target':'/mnt/shared/disk2'}]}}
        with patch.object(self.pool,'_runtime'),patch.object(self.pool,'_shared_remote',return_value={}) as execute:
            self.pool._remote('pub',allocation,['probe'],work,self.root/'evidence',time.time()+30,None,[],[])
        settings=execute.call_args.args[-1]
        self.assertIn('artifacts/public-assets',settings['push_paths'])
        self.assertIn({'source':'/host52/runtime/workspaces/owned/artifacts/public-assets',
                       'target':str((work/'artifacts/public-assets').resolve())},settings['readonly_paths'])
        self.assertIn({'source':'/mnt/shared/disk2/models/qwen',
                       'target':'/host52/runtime/workspaces/owned/artifacts/resources/qwen'},settings['readonly_paths'])

    def test_local_job_honors_job_threads_memory_and_unpinned_cpu_slot(self):
        work=self.root/'local-owned';(work/'control').mkdir(parents=True);(work/'data').mkdir()
        (work/'control/JOB.json').write_text(json.dumps({'resource_owner':'local-owned','threads':12,'memory_gib':64,'cpu_slot':None}))
        env_prefix=self.root/'extra-env';(env_prefix/'bin').mkdir(parents=True)
        (env_prefix/'bin/python').write_text('#!/bin/sh\n')
        reg=self.root/'registry.json';reg.write_text(json.dumps({'execution_environments':[
            {'host':'gpu16','python':str(env_prefix/'bin/python'),'pythonpath':[str(self.root/'overlay')]}]}))
        (self.root/'overlay').mkdir()
        (work/'control/RESOURCE_BINDING.json').write_text(json.dumps({'registry_path':str(reg)}))
        fake_rt=SimpleNamespace(PYTHON=env_prefix,ENV=env_prefix,EXTRA_ENV=env_prefix,UV=env_prefix,HERE=self.root)
        fake_proc=SimpleNamespace(pid=4321,poll=lambda:0,wait=lambda timeout=None:0)
        ev=self.root/'ev'
        with patch.object(self.pool,'_runtime',return_value=fake_rt), \
             patch.object(self.pool.subprocess,'Popen',return_value=fake_proc), \
             patch.object(self.pool,'_mark_started'), \
             patch.object(self.pool,'release',return_value={'status':'released'}):
            self.pool._local('j1',{'index':0,'mib':2048,'uuid':'GPU-0'},['python','train.py'],work,ev,time.time()+30,None)
        ns_cfg=json.loads((ev/'namespace.json').read_text())
        self.assertEqual(ns_cfg['threads'],12)
        self.assertEqual(ns_cfg['tool_memory_gib'],64)
        self.assertIsNone(ns_cfg['cpu_slot'])
        self.assertIn(str(env_prefix.resolve()),ns_cfg['readonly'])
        self.assertIn(str((self.root/'overlay').resolve()),ns_cfg['readonly'])


if __name__=='__main__':unittest.main()
