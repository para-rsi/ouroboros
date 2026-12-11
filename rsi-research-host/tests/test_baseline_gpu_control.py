import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsi_ml.baseline_gpu_control import process_control, close_owned_jobs
from rsi_ml.baseline_requests import process_gpu

ROOT = Path(__file__).resolve().parents[1]


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


class GPUControlTests(unittest.TestCase):
    def test_allocation_timeout_preserves_workspace_busy_reason(self):
        backend=module(ROOT/'control/kaggle19-baseline-20261024/gpu_sched.py','queue_reason_test')
        busy={'status':'queued_workspace_busy','blocking_jobs':['owned-plugin-run']}
        with patch.object(backend,'allocate',return_value=busy), \
             patch.object(backend.time,'time',side_effect=[1,1,1,3]), \
             patch.object(backend.time,'sleep'):
            result=backend.wait_alloc('probe',2048,2)
        self.assertEqual(result['status'],'deadline_exceeded')
        self.assertEqual(result['last_queue_state']['blocking_jobs'],['owned-plugin-run'])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.ws = Path(self.temp.name) / 'owned-run';(self.ws / 'control').mkdir(parents=True)
        (self.ws / 'artifacts').mkdir();(self.ws / 'data').mkdir()
        (self.ws / 'control/BASELINE_SUPPORT.json').write_text(json.dumps({'deadline_epoch':time.time()+120,'gpu_mib':4096}))

    def test_live_child_log_is_readable_before_job_finishes(self):
        (self.ws / 'artifacts/train.log').write_text('epoch1\nOSError: AF_UNIX path too long\n')
        row={'job_id':'job1','cid':self.ws.name,'host':'gpu16','local_pid':123,'active':True}
        backend=SimpleNamespace(binding=lambda job:row,_alive=lambda pid:True)
        (self.ws / 'GPU_CONTROL_REQUEST.json').write_text(json.dumps({'id':'read1','job_id':'job1','action':'logs','paths':['artifacts/train.log']}))
        result=process_control(self.ws,backend)
        self.assertTrue(result['job']['process_alive'])
        self.assertIn('AF_UNIX',result['job']['files'][0]['tail'])

    def test_other_workspaces_job_cannot_be_stopped(self):
        backend=SimpleNamespace(binding=lambda job:{'cid':'another-task','host':'gpu52'})
        (self.ws / 'GPU_CONTROL_REQUEST.json').write_text(json.dumps({'id':'stop1','job_id':'foreign','action':'stop'}))
        result=process_control(self.ws,backend,remote=lambda *args:self.fail('foreign operation'))
        self.assertEqual(result['status'],'failed')

    def test_owned_queued_request_can_be_cancelled(self):
        (self.ws/'GPU_RESPONSE.json').write_text(json.dumps({'job_id':'queued-job','status':'running'}))
        (self.ws/'GPU_CONTROL_REQUEST.json').write_text(json.dumps({'id':'cancel','job_id':'queued-job','action':'stop'}))
        result=process_control(self.ws,SimpleNamespace(binding=lambda job:None))
        self.assertEqual(result['stop'],'requested_while_queued')
        self.assertTrue((self.ws/'control/gpu-stop-requests/queued-job.json').is_file())

    def test_closed_worker_jobs_stop_and_release_shared_time_CPU_and_RAM(self):
        from rsi_ml import gpu_budget
        binding={'deadline_epoch':time.time()-1,'gpu_mib':4096,'gpu_seconds_budget':100,
                 'gpu_job_threads_budget':8,'gpu_job_memory_gib_budget':96}
        (self.ws/'control/BASELINE_SUPPORT.json').write_text(json.dumps(binding))
        gpu_budget.reserve(self.ws,binding,'job1',30,resources={'threads':4,'memory_gib':48})
        row={'job_id':'job1','cid':self.ws.name,'host':'gpu52','index':0,'active':True}
        released=[];backend=SimpleNamespace(binding=lambda job:row,
            release=lambda job,**kw:released.append(job) or {'status':'released'})
        stopped=False
        def remote(backend,row,op):
            nonlocal stopped
            if op=='stop':stopped=True
            return {'ok':True,'ActiveState':'inactive' if stopped else 'active','ExecMainStatus':'137'}
        records=self.ws/'control/support-receipts/gpu';records.mkdir(parents=True)
        (records/'run.json').write_text(json.dumps({'id':'run','job_id':'job1','status':'running'}))
        result=close_owned_jobs(self.ws,backend,remote)
        self.assertEqual(result[0]['status'],'stopped');self.assertEqual(released,['job1'])
        settled=gpu_budget.snapshot(self.ws,binding)['jobs']['job1']
        self.assertEqual(settled['reserved_seconds'],0);self.assertEqual(settled['reserved_resources'],{})
        self.assertEqual(json.loads((records/'run.json').read_text())['status'],'stopped')
        self.assertEqual(close_owned_jobs(self.ws,backend,remote),[])

    def test_shutdown_retains_unknown_state_and_cannot_stop_other_workspace(self):
        from rsi_ml import gpu_budget
        binding={'deadline_epoch':time.time()-1,'gpu_mib':4096,'gpu_seconds_budget':100}
        (self.ws/'control/BASELINE_SUPPORT.json').write_text(json.dumps(binding))
        gpu_budget.reserve(self.ws,binding,'job1',30)
        row={'job_id':'job1','cid':self.ws.name,'host':'gpu52','index':0}
        backend=SimpleNamespace(binding=lambda job:row,release=lambda *a,**k:self.fail('unknown job released'))
        result=close_owned_jobs(self.ws,backend,lambda *args:{'ok':False})
        self.assertEqual(result[0]['status'],'unknown')
        self.assertEqual(gpu_budget.snapshot(self.ws,binding)['jobs']['job1']['reserved_seconds'],30)
        row['cid']='another-task'
        result=close_owned_jobs(self.ws,backend,lambda *args:self.fail('foreign job touched'))
        self.assertIn('another workspace',result[0]['reason'])

    def test_shutdown_cancels_allocated_but_never_started_job_after_owner_exit(self):
        from rsi_ml import gpu_budget
        binding={'deadline_epoch':time.time()-1,'gpu_mib':4096,'gpu_seconds_budget':100}
        (self.ws/'control/BASELINE_SUPPORT.json').write_text(json.dumps(binding))
        gpu_budget.reserve(self.ws,binding,'job1',30)
        row={'job_id':'job1','cid':self.ws.name,'host':'gpu52','owner_pid':123,'index':0}
        released=[]
        backend=SimpleNamespace(binding=lambda job:row,_alive=lambda pid:False,
            release=lambda job,**kw:released.append(job))
        result=close_owned_jobs(self.ws,backend,lambda *args:{'ok':False,'error':'Unknown job; start first'})
        self.assertEqual(result[0]['status'],'stopped');self.assertEqual(released,['job1'])
        self.assertEqual(gpu_budget.snapshot(self.ws,binding)['jobs']['job1']['reserved_seconds'],0)

    def test_local_stop_terminates_namespace_pid1(self):
        import signal
        row={'job_id':'job1','cid':self.ws.name,'host':'gpu16','local_pid':123,'pgid':123,'active':True}
        backend=SimpleNamespace(binding=lambda job:row,_alive=lambda pid:True)
        (self.ws / 'GPU_CONTROL_REQUEST.json').write_text(json.dumps({'id':'stop-local','job_id':'job1','action':'stop'}))
        with patch('rsi_ml.baseline_gpu_control.os.getpgid',return_value=123), patch('rsi_ml.baseline_gpu_control.os.killpg') as kill:
            result=process_control(self.ws,backend)
        kill.assert_called_once_with(123,signal.SIGKILL)
        self.assertEqual(result['job']['stop'],'requested')

    def test_stop_receipt_does_not_turn_zero_exit_into_training_success(self):
        (self.ws / 'GPU_REQUEST.json').write_text(json.dumps({'id':'run1','command':['python','train.py']}))
        def route(job,*args,**kwargs):
            path=self.ws / 'control/gpu-stop-requests' / (job+'.json');path.parent.mkdir();path.write_text('{}')
            return {'local':{'rc':0}}
        self.assertEqual(process_gpu(self.ws,route)['status'],'stopped')

    def test_control_lane_runs_while_gpu_lane_is_blocked(self):
        worker=module(ROOT/'control/kaggle19-baseline-20261024/search_worker.py','parallel_support_test')
        started=threading.Event();observed=threading.Event()
        def gpu(ws):
            started.set();self.assertTrue(observed.wait(2))
        def control(ws):
            self.assertTrue(started.wait(2));observed.set()
        worker.serve_once([self.ws],{'gpu':gpu,'control':control})

    def test_failed_execution_still_recovers_available_outputs(self):
        client=module(ROOT/'control/gpu-pool-acceptance-20261026/remote_client.py','partial_output_test')
        pulls=[]
        def call(request):
            op=request['op']
            if op=='start':return {'unit':'owned-unit'}
            if op=='status':return {'ActiveState':'inactive','ExecMainStatus':'1'}
            if op=='logs':return {'stdout':'child failed','stderr':''}
            if op=='pull':
                pulls.extend(request['paths'])
                if request['paths']==['artifacts/missing.pt']:raise FileNotFoundError('missing')
            return {'ok':True}
        result=client.run({'job':'job1','push_paths':[],'command':['python','train.py'],
                           'deadline':time.time()+60,'outputs':['artifacts/missing.pt','artifacts/checkpoint.pt','artifacts/train.log']},call=call,report=lambda event:None)
        self.assertTrue(result['is_error']);self.assertFalse(result['execution_ok'])
        self.assertEqual(result['outputs_pulled'],['artifacts/checkpoint.pt','artifacts/train.log'])
        self.assertEqual(len(pulls),3)

    def test_local_close_owned_jobs_releases_local_kind_and_never_marks_dead_failure_completed(self):
        from rsi_ml import gpu_budget
        binding={'deadline_epoch':time.time()-1,'gpu_mib':4096,'gpu_seconds_budget':120}
        (self.ws/'control/BASELINE_SUPPORT.json').write_text(json.dumps(binding))
        for jid in ('unstarted','crashed','refused'):
            gpu_budget.reserve(self.ws,binding,jid,30)
        rows={
            'unstarted':{'job_id':'unstarted','cid':self.ws.name,'host':'gpu16','local_pid':None,'active':True},
            'crashed':{'job_id':'crashed','cid':self.ws.name,'host':'gpu16','local_pid':99999,'active':True},
            'refused':{'job_id':'refused','cid':self.ws.name,'host':'gpu16','local_pid':99998,'active':True},
        }
        calls=[]
        def release(job,ended=None):
            calls.append((job,ended))
            return {'status':'refused_bad_evidence'} if job=='refused' else {'status':'released'}
        backend=SimpleNamespace(binding=lambda job:rows[job],_alive=lambda pid:False,release=release)
        outcomes={item['job_id']:item for item in close_owned_jobs(self.ws,backend)}
        self.assertEqual(outcomes['unstarted']['status'],'stopped')
        self.assertEqual(outcomes['crashed']['status'],'failed')
        self.assertEqual(outcomes['refused']['status'],'unknown')
        self.assertIn(('unstarted',{'kind':'local','rc':124,'reason':'controller_closed'}),calls)
        self.assertIn(('crashed',{'kind':'local','rc':1,'reason':'controller_closed'}),calls)
        jobs=gpu_budget.snapshot(self.ws,binding)['jobs']
        self.assertEqual(jobs['unstarted']['reserved_seconds'],0)
        self.assertEqual(jobs['crashed']['reserved_seconds'],0)
        self.assertEqual(jobs['refused']['reserved_seconds'],30)

    def test_remote_logs_control_forwards_artifact_paths_and_returns_live_files(self):
        row={'job_id':'job-remote','cid':self.ws.name,'host':'gpu52','index':0,'active':True,'unit':'owned-unit'}
        backend=SimpleNamespace(binding=lambda job:row)
        seen={}
        def remote(b,r,op,extra=None):
            seen['op']=op;seen['extra']=extra
            return {'ok':True,'stdout':'ok','stderr':'','files':[{'path':'artifacts/train.log','exists':True,'tail':'step=10'}]}
        (self.ws/'GPU_CONTROL_REQUEST.json').write_text(json.dumps(
            {'id':'logs-remote','job_id':'job-remote','action':'logs','paths':['artifacts/train.log']}))
        result=process_control(self.ws,backend,remote=remote)
        self.assertEqual(seen,{'op':'logs','extra':{'paths':['artifacts/train.log']}})
        self.assertEqual(result['job']['files'][0]['tail'],'step=10')

    def test_stop_releases_already_inactive_remote_reservation(self):
        row={'job_id':'stale-job','cid':self.ws.name,'host':'gpu52','index':0,'active':True,'unit':'owned-unit'}
        released=[]
        backend=SimpleNamespace(binding=lambda job:row,
                                release=lambda job,ended=None:released.append((job,ended)) or {'status':'released'})
        (self.ws/'GPU_CONTROL_REQUEST.json').write_text(json.dumps({'id':'stop-stale','job_id':'stale-job','action':'stop'}))
        result=process_control(self.ws,backend,remote=lambda b,r,op:{'ok':True,'ActiveState':'inactive','ExecMainStatus':'1'})
        self.assertEqual(result['status'],'observed')
        self.assertEqual(result['job']['stop'],'no_running_process')
        self.assertFalse(result['job']['active'])
        self.assertEqual(len(released),1)
        self.assertEqual(released[0][0],'stale-job')

    def test_reap_finished_releases_retained_unknown_even_while_owner_alive(self):
        backend=module(ROOT/'control/kaggle19-baseline-20261024/gpu_sched.py','reap_retained_test')
        state={'reservations':{'z1':{'job_id':'z1','host':'gpu52','cid':self.ws.name,'unit':'u1',
                                     'owner_pid':12345,'active':True,'retained_unknown':True,
                                     'deadline_epoch':time.time()+600}}}
        saved=[]
        with patch.object(backend,'_alive',return_value=True), \
             patch.object(backend,'_remote_state',return_value={'ok':True,'ActiveState':'inactive','ExecMainStatus':'0'}), \
             patch.object(backend,'_save',side_effect=lambda s:saved.append(s)):
            backend._reap_finished(state)
        self.assertFalse(state['reservations']['z1']['active'])
        self.assertEqual(len(saved),1)

    def test_process_gpu_allows_missing_workspace_data_when_readonly_mounts_used(self):
        (self.ws/'data').rmdir()
        (self.ws/'GPU_REQUEST.json').write_text(json.dumps({'id':'nodata-1','command':['echo','ok'],'mib':1024,'seconds':30}))
        seen={}
        def fake_route(job,mib,cmd,**kw):
            seen['data_view']=kw.get('data_view')
            return {'local':{'rc':0}}
        result=process_gpu(self.ws,route=fake_route)
        self.assertEqual(result['status'],'completed')
        self.assertIsNone(seen['data_view'])


if __name__ == '__main__':
    unittest.main()
