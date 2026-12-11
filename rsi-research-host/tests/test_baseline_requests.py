import json
from pathlib import Path
import tempfile
import time
import unittest
from rsi_ml.baseline_requests import configure, process_research, process_sources, process_gpu


class RequestsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.ws = Path(self.temp.name)
        (self.ws / 'control').mkdir()
        (self.ws / 'data').mkdir()
        self.binding = {'competition': 'example', 'direction': 'higher',
                        'deadline_epoch': time.time() + 60, 'gpu_mib': 1024}
        self.write('control/BASELINE_SUPPORT.json', self.binding)

    def write(self, path, value):
        (self.ws / path).write_text(json.dumps(value))

    def test_gpu_job_wall_budget_is_preserved_across_requests(self):
        self.binding['gpu_seconds_budget']=5
        self.write('control/BASELINE_SUPPORT.json',self.binding)
        calls=[]
        def route(*args,**kwargs):
            calls.append(args)
            time.sleep(.01)
            return {'local':{'rc':0}}
        for ident in ('first','second'):
            self.write('GPU_REQUEST.json',{'id':ident,'command':['python','probe.py'],'mib':512,'seconds':3})
            receipt=process_gpu(self.ws,route=route)
            self.assertEqual(receipt['status'],'completed')
        ledger=json.loads((self.ws/'control/GPU_BUDGET.json').read_text())
        self.assertEqual(len(ledger['jobs']),2)
        self.assertTrue(all(row['reserved_seconds']==0 for row in ledger['jobs'].values()))
        self.write('GPU_REQUEST.json',{'id':'over','command':['python','probe.py'],'mib':512,'seconds':5})
        result=process_gpu(self.ws,route=route)
        self.assertEqual(result['status'],'failed')
        self.assertIn('remaining',result['detail'])
        self.assertEqual(len(calls),2)

    def test_registered_host_and_job_resources_reach_the_same_ledger_and_route(self):
        self.binding.update(gpu_seconds_budget=30,gpu_hosts=['gpu52','gpu3'],
            gpu_job_threads_budget=8,gpu_job_memory_gib_budget=96)
        self.write('control/BASELINE_SUPPORT.json',self.binding)
        self.write('GPU_REQUEST.json',{'id':'target','command':['probe'],'seconds':5,'host':'gpu52','threads':4,'memory_gib':64})
        calls=[]
        def route(*args,**kwargs):calls.append(kwargs);return {'turn':{'completed':True}}
        result=process_gpu(self.ws,route=route)
        self.assertEqual(result['status'],'completed');self.assertEqual(calls[0]['host'],'gpu52')
        self.assertEqual(calls[0]['threads'],4);self.assertEqual(calls[0]['memory_gib'],64)
        ledger=json.loads((self.ws/'control/GPU_BUDGET.json').read_text())
        self.assertEqual(ledger['jobs'][result['job_id']]['allocated_resources'],{'threads':4,'memory_gib':64})
        self.assertEqual(ledger['jobs'][result['job_id']]['reserved_resources'],{})
        self.write('GPU_REQUEST.json',{'id':'foreign-host','command':['probe'],'host':'not-registered'})
        self.assertEqual(process_gpu(self.ws,route=route)['status'],'failed');self.assertEqual(len(calls),1)

    def test_any_registered_workspace_can_use_writable_root_request(self):
        (self.ws / 'RESEARCH_REQUEST.md').write_text('What is the metric?')
        calls = []
        def answer(text):
            calls.append(text)
            return 'Accuracy, official reference URL', 0
        result = process_research(self.ws, answer)
        self.assertEqual(result['status'], 'answered')
        self.assertTrue((self.ws / 'RESEARCH_ASSIST.md').exists())
        process_research(self.ws, answer)
        self.assertEqual(len(calls), 1)

    def test_failed_search_keeps_request_and_failure(self):
        (self.ws / 'RESEARCH_REQUEST.md').write_text('question')
        result = process_research(self.ws, lambda text: ('', 1))
        self.assertEqual(result['status'], 'failed')
        self.assertTrue((self.ws / 'RESEARCH_REQUEST.md').exists())

    def test_gpu_is_capped_and_same_request_not_relaunched(self):
        self.binding['gpu_push_paths'] = ['artifacts/deps']
        self.write('control/BASELINE_SUPPORT.json', self.binding)
        self.write('GPU_REQUEST.json', {'id': 'one', 'mib': 512, 'seconds': 99999,
                                        'command': ['python', 'artifacts/probe.py']})
        calls = []
        def run(*args, **kwargs):
            calls.append((args, kwargs))
            return {'local': {'rc': 0}}
        self.assertEqual(process_gpu(self.ws, run)['status'], 'completed')
        process_gpu(self.ws, run)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1]['deadline_epoch'], self.binding['deadline_epoch'])
        self.assertEqual(calls[0][1]['push_paths'], ['artifacts/deps'])

    def test_gpu_error_is_not_cpu_research_success(self):
        self.write('GPU_REQUEST.json', {'id': 'bad', 'mib': 2048, 'command': ['python']})
        calls = []
        result = process_gpu(self.ws, lambda *a, **k: calls.append(a))
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(calls, [])

    def test_source_request_returns_actual_source_packet(self):
        self.write('PUBLIC_SOURCE_REQUEST.json', {'id': 'refresh1'})
        calls = []
        def prepare(slug, output, **kwargs):
            calls.append((slug, kwargs))
            return {'status': 'readable_sources', 'packet': str(output / 'fresh')}
        result = process_sources(self.ws, prepare)
        self.assertEqual(result['status'], 'readable_sources')
        self.assertEqual(calls[0][1]['direction'], 'higher')
        process_sources(self.ws, prepare)
        self.assertEqual(len(calls), 1)

    def test_expired_policy_cannot_restart_gpu(self):
        self.binding['deadline_epoch'] = time.time() - 1
        self.write('control/BASELINE_SUPPORT.json', self.binding)
        self.write('GPU_REQUEST.json', {'id': 'late', 'command': ['python']})
        with self.assertRaises(TimeoutError):
            process_gpu(self.ws)

    def test_configuration_does_not_renew_existing_deadline(self):
        configure(self.ws, self.binding)
        changed = {**self.binding, 'deadline_epoch': self.binding['deadline_epoch'] + 100}
        with self.assertRaisesRegex(ValueError, 'renew'):
            configure(self.ws, changed)
        self.assertEqual(json.loads((self.ws / 'control/BASELINE_SUPPORT.json').read_text()), self.binding)


if __name__ == '__main__':
    unittest.main()
