import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsi_ml.baseline_gpu_control import process_control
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


if __name__ == '__main__':
    unittest.main()
