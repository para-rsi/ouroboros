"""Shared ledger admission and recovery of owned remote jobs, without CUDA/SSH."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from rsi_ml import baseline_requests

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'control/kaggle19-baseline-20261024/gpu_sched.py'
CARD={'host':'gpu3','index':1,'uuid':'fixture-gpu','free_mib':70000,'used_mib':0,'processes':[]}


class PoolRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        spec=importlib.util.spec_from_file_location('pool_recovery_fixture',SOURCE)
        self.pool=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.pool)
        self.pool.STATE=self.root/'ledger.json';self.pool.LOCK=self.root/'ledger.lock'
        self.pool.REMOTE_LABEL='gpu3'
        self.pool.SHARED_WORKSPACE=True

    def reserve(self,name,**kwargs):
        with patch.object(self.pool,'scan',return_value=[dict(CARD)]),patch.object(self.pool,'_nvidia',return_value=[dict(CARD)]):
            return self.pool.allocate(name,2048,time.time()+30,cid=kwargs.pop('cid','fixture-'+name),**kwargs)

    def test_exclusive_reservation_blocks_other_work_before_cuda_is_loaded(self):
        self.assertEqual(self.reserve('first',avoid_shared=True)['status'],'reserved')
        self.assertEqual(self.reserve('second')['status'],'queued_no_card')

    def test_exclusive_request_does_not_share_an_existing_pending_reservation(self):
        self.assertEqual(self.reserve('first')['status'],'reserved')
        self.assertEqual(self.reserve('second',avoid_shared=True)['status'],'queued_no_card')

    def test_external_process_appearing_on_final_scan_prevents_exclusive_admission(self):
        busy={**CARD,'processes':[{'pid':123,'mib':1000,'cgroup':'other-project'}]}
        with patch.object(self.pool,'scan',return_value=[dict(CARD)]),patch.object(self.pool,'_nvidia',return_value=[busy]):
            result=self.pool.allocate('raced',2048,time.time()+30,cid='fixture',avoid_shared=True)
        self.assertEqual(result['status'],'raced_out')

    def test_reaping_another_batch_uses_that_jobs_original_remote_deployment(self):
        row={'job_id':'old-job','cid':'old-arm','remote_deployment':{'host':'old-host','base':'/old/runtime','login_user':'old-user'}}
        answer=SimpleNamespace(stdout='{"ok":true,"ActiveState":"inactive"}')
        with patch.object(self.pool.subprocess,'run',return_value=answer) as run:
            self.assertTrue(self.pool._remote_state(row)['ok'])
        argv=run.call_args.args[0]
        self.assertEqual(argv[-2],'old-host')
        self.assertIn('/old/runtime/gpu52_job.py',argv[-1])
        self.assertIn('old-user',argv[-1])

    def test_two_independent_controllers_cannot_reserve_the_same_free_memory(self):
        script="""import importlib.util,json,sys,time
from pathlib import Path
spec=importlib.util.spec_from_file_location('pool',sys.argv[1]);p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
p.STATE=Path(sys.argv[2]);p.LOCK=p.STATE.with_suffix('.lock');p.REMOTE_LABEL='gpu3'
card={'host':'gpu3','index':1,'uuid':'fixture-gpu','free_mib':70000,'used_mib':0,'processes':[]}
p.scan=lambda:[dict(card)];p._nvidia=lambda host:[dict(card)]
print(json.dumps(p.allocate(sys.argv[3],50000,time.time()+30)))
"""
        procs=[subprocess.Popen([sys.executable,'-c',script,str(SOURCE),str(self.pool.STATE),name],stdout=subprocess.PIPE,text=True) for name in ['one','two']]
        values=[json.loads(p.communicate(timeout=5)[0]) for p in procs]
        self.assertEqual(sorted(v['status'] for v in values),['queued_no_card','reserved'])

    def remote(self,replies):
        self.reserve('job',cid='fixture-arm')
        workspace=self.root/'workspaces/fixture-arm';workspace.mkdir(parents=True,exist_ok=True)
        evidence=self.root/'evidence';evidence.mkdir(exist_ok=True)
        calls=[]
        class Remote:
            def __init__(self,*args):pass
            def handle(self,value):
                calls.append(value)
                if value['op']=='logs':return {'ok':True,'stdout':'fixture','stderr':''}
                return replies.pop(0)
        allocation=self.pool.binding('job')
        with patch('rsi_ml.remote_gpu.RemoteGPU',Remote):
            result=self.pool._shared_remote('job',allocation,['fixture'],workspace,evidence,time.time()+30,{})
        return result,calls

    def test_finished_remote_job_is_collected_without_starting_it_again(self):
        result,calls=self.remote([{'ok':True,'ActiveState':'inactive','ExecMainStatus':'0'}])
        self.assertTrue(result['turn']['completed'])
        self.assertEqual([x['op'] for x in calls],['status','logs'])
        self.assertFalse(self.pool.binding('job')['active'])

    def test_unknown_remote_status_keeps_the_lease_and_never_starts_a_duplicate(self):
        result,calls=self.remote([{'ok':False,'error':'Connection unavailable'}])
        self.assertEqual(result['status'],'unknown')
        self.assertEqual([x['op'] for x in calls],['status'])
        self.assertTrue(self.pool.binding('job')['active'])

    def test_lost_start_reply_is_reconciled_by_status(self):
        result,calls=self.remote([{'ok':False,'error':'Unknown job; it was not started by this arm'},
                                  {'ok':False,'error':'Connection lost after start'},
                                  {'ok':True,'ActiveState':'inactive','ExecMainStatus':'0'}])
        self.assertTrue(result['turn']['completed'])
        self.assertEqual([x['op'] for x in calls],['status','start','status','logs'])

    def test_confirmed_prelaunch_expiry_releases_without_unknown_job_polling(self):
        result,calls=self.remote([{'ok':False,'error':'Unknown job; it was not started by this arm'},
                                  {'ok':False,'error':'Original research deadline expired','not_started':True}])
        self.assertTrue(result['terminal'])
        self.assertEqual([x['op'] for x in calls],['status','start'])
        self.assertFalse(self.pool.binding('job')['active'])

    def workspace(self):
        w=self.root/'owned';(w/'control/support-receipts/gpu').mkdir(parents=True)
        (w/'data').mkdir()
        request={'id':'request-one','command':['fixture'],'mib':1024,'seconds':20}
        binding={'deadline_epoch':time.time()+60,'gpu_mib':2048,'gpu_host':'gpu3','gpu_avoid_shared':True}
        record=w/'control/support-receipts/gpu/request-one.json'
        receipt={'id':'request-one','request':request,'status':'running','started_epoch':time.time()-10,
                 'job_id':'base-original','controller_pid':123456789,'deadline_epoch':time.time()+8}
        for p,d in [(w/'GPU_REQUEST.json',request),(w/'control/BASELINE_SUPPORT.json',binding),(record,receipt)]:p.write_text(json.dumps(d))
        return w,receipt

    def test_dead_controller_reuses_job_id_and_original_request_deadline(self):
        w,old=self.workspace();calls=[]
        def route(job,mib,command,**kwargs):
            calls.append((job,kwargs));return {'turn':{'completed':True}}
        with patch('rsi_ml.baseline_requests.os.kill',side_effect=ProcessLookupError):
            result=baseline_requests.process_gpu(w,route=route)
        self.assertEqual(result['status'],'completed')
        self.assertEqual(calls[0][0],'base-original')
        self.assertEqual(calls[0][1]['deadline_epoch'],old['deadline_epoch'])
        self.assertTrue(calls[0][1]['avoid_shared'])
        self.assertEqual(result['started_epoch'],old['started_epoch'])

    def test_live_controller_is_not_duplicated(self):
        w,old=self.workspace()
        with patch('rsi_ml.baseline_requests.os.kill'),patch.object(baseline_requests,'gpu_route') as route:
            self.assertIsNone(baseline_requests.process_gpu(w,route=route))
        route.assert_not_called()

    def test_unknown_status_is_polled_under_the_original_job_and_deadline(self):
        w,old=self.workspace();calls=[]
        def route(job,mib,command,**kwargs):
            calls.append((job,kwargs['deadline_epoch']))
            return {'status':'unknown'} if len(calls)==1 else {'turn':{'completed':True}}
        with patch('rsi_ml.baseline_requests.os.kill',side_effect=ProcessLookupError):
            first=baseline_requests.process_gpu(w,route=route)
        self.assertEqual(first['status'],'running')
        self.assertNotIn('ended_epoch',first)
        with patch('rsi_ml.baseline_requests.time.time',return_value=time.time()+6):
            second=baseline_requests.process_gpu(w,route=route)
        self.assertEqual(second['status'],'completed')
        self.assertEqual(calls,[('base-original',old['deadline_epoch'])]*2)


if __name__=='__main__':unittest.main()
