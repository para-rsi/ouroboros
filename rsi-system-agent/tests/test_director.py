"""Controller fixtures and loopback metering checks, with no model/GPU calls."""
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

from rsi_agent.bridge import read_json, write_json
from rsi_agent.director import Controller, failure, validate
from rsi_agent.director_budget import ModelBudget
from rsi_agent.director_native import argv


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        for name in ('p', 'm', 'start', 'history'):
            (self.base / name).mkdir()
            (self.base / name / 'INDEX.md').write_text(name)
        (self.base / 'start/solver.py').write_text('print(42)\n')
        self.root = self.base / 'run'
        self.config = {'schema_version': 1, 'condition': 'D', 'backend': 'simulation', 'max_executors': 2,
            'budget': {'deadline_epoch': time.time() + 30, 'model_requests': 20,
                       'request_bytes': 100000, 'max_output_tokens': 256, 'gpu_seconds': 0},
            'model': {'name': 'fixture', 'base_url': 'http://127.0.0.1:9'},
            'inputs': {'p_path': str(self.base / 'p'), 'm_path': str(self.base / 'm'),
                       'history_paths': [str(self.base / 'history')], 'p_version': 'fixture-p', 'm_version': 'fixture-m'},
            'task': {'question': 'CPU fixture', 'hypothesis': 'fixture', 'startpoint': str(self.base / 'start'),
                     'metrics': {'metric': 'dev'}, 'rules': ['CPU fixture'], 'return_conditions': ['fixture'], 'boundaries': []},
            'simulation': {'decisions': [], 'tasks': {}}}

    def task(self, name, seconds=10):
        return dict(self.config['task'], id=name, budget={'seconds': seconds})

    def result(self, name, score=1):
        result = failure(name, '')
        result.update(status='completed', conclusion='Explicit synthetic fixture', evidence_level='simulation',
                      evaluation={'config': {'metric': 'dev', 'fixture': True}, 'results': {'dev': score}},
                      candidate={'path': 'solver.py'})
        return result

    def controller(self):
        return Controller(self.root, self.config)

    def test_two_returns_drive_followup_and_explicit_final_selection(self):
        first, second, followup = self.task('a'), self.task('b'), self.task('integrate')
        self.config['simulation'] = {'tasks': {
            'a': {'output': self.result('a'), 'delay_seconds': .05},
            'b': {'output': failure('b', 'fixture execution failure'), 'delay_seconds': .05},
            'integrate': {'output': self.result('integrate', 2)}}, 'decisions': [
                {'output': {'id': 'd0', 'action': 'dispatch', 'reason': 'Different questions', 'evidence_refs': [], 'tasks': [first, second]}},
                {'output': {'id': 'd1', 'action': 'dispatch', 'reason': 'Actual failure and successful return require integration',
                            'evidence_refs': ['tasks/a/RETURN.json', 'tasks/b/RETURN.json'], 'tasks': [followup]}},
                {'output': {'id': 'd2', 'action': 'finish', 'reason': 'Returned and rechecked fixture',
                            'evidence_refs': ['tasks/integrate/RETURN.json'],
                            'candidate': {'task_id': 'integrate', 'path': str(self.root / 'tasks/integrate/workspace/solver.py')}}}]}
        controller = self.controller()
        controller.run()
        self.assertEqual(controller.state['status'], 'completed')
        self.assertEqual(controller.state['tasks']['b']['status'], 'failed')
        self.assertEqual(controller.state['selection']['task_id'], 'integrate')
        self.assertNotEqual(controller.state['tasks']['a']['workspace'], controller.state['tasks']['b']['workspace'])
        self.assertFalse(read_json(self.root / 'RESULT.json')['real_minimal_loop_verified'])
        self.assertEqual(read_json(self.root / 'COST.json')['model_requests'], 0)
        self.assertIsNone(read_json(self.root / 'COST.json')['cost_usd'])
        context = read_json(self.root / 'native/director-1/SPEC.json')['prompt']
        self.assertIn('fixture execution failure', context)

    def test_duplicate_dispatch_and_decision_do_not_restart(self):
        controller = self.controller()
        decision = {'id': 'same', 'action': 'dispatch', 'reason': 'fixture', 'evidence_refs': [], 'tasks': [self.task('a')]}
        controller.apply_decision(decision)
        session = controller.state['tasks']['a']['session']
        controller.apply_decision(decision)
        controller.dispatch(self.task('a'))
        self.assertEqual(len(controller.state['tasks']), 1)
        self.assertEqual(controller.state['tasks']['a']['session'], session)
        changed = dict(decision, reason='different action using same id')
        with self.assertRaises(ValueError):
            controller.apply_decision(changed)

    def test_interrupted_return_recovered_without_repeat_launch(self):
        controller = self.controller()
        controller.dispatch(self.task('a'))
        entry = controller.state['tasks']['a']
        work = Path(entry['workspace'])
        work.mkdir(parents=True)
        (work / 'solver.py').write_text('42')
        write_json(work / 'RETURN.json', self.result('a'))
        entry.update(status='running', pid=99999999, process_identity='dead', output=str(work / 'RETURN.json'),
                     evidence=str(self.root / 'native/a'))
        write_json(Path(entry['evidence']) / 'EXIT.json', {'exit_code': 0})
        controller.save()
        resumed = Controller(self.root, resume=True)
        resumed.recover()
        self.assertEqual(resumed.state['tasks']['a']['status'], 'completed')
        self.assertFalse(resumed.processes)
        resumed.dispatch(self.task('a'))
        self.assertEqual(resumed.state['tasks']['a']['status'], 'completed')

    def test_limit_and_shared_source_enforced(self):
        controller = self.controller()
        controller.dispatch(self.task('a'))
        controller.dispatch(self.task('b'))
        with self.assertRaises(ValueError):
            controller.dispatch(self.task('c'))
        self.assertFalse((self.root / 'tasks/c').exists())

    def test_budget_deadline_stops_owned_instance_only(self):
        self.config.update(condition='S', independent_tasks=[self.task('a', .1)])
        self.config['simulation']['tasks']['a'] = {'omit_output': True, 'delay_seconds': 10}
        unrelated = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(30)'])
        try:
            controller = self.controller()
            controller.run()
            self.assertEqual(controller.state['tasks']['a']['status'], 'budget_exhausted')
            self.assertIsNone(unrelated.poll())
        finally:
            unrelated.terminate()
            unrelated.wait()

    def test_failed_native_return_is_not_success(self):
        self.config.update(condition='S', independent_tasks=[self.task('a')])
        self.config['simulation']['tasks']['a'] = {'output': self.result('a'), 'exit_code': 1}
        controller = self.controller()
        controller.run()
        self.assertEqual(controller.state['status'], 'failed')
        self.assertIsNone(controller.state['tasks']['a']['return']['candidate'])
        self.assertTrue((self.root / 'tasks/a/workspace/RETURN.json').exists())

    def test_unevaluated_candidate_is_not_a_valid_final_delivery(self):
        self.config.update(condition='S', independent_tasks=[self.task('a')])
        result = self.result('a')
        result['evaluation'] = {'config': None, 'results': None}
        self.config['simulation']['tasks']['a'] = {'output': result}
        controller = self.controller()
        controller.run()
        self.assertEqual(controller.state['status'], 'failed')
        self.assertIn('no recorded evaluation', controller.state['tasks']['a']['return']['reason'])
        self.assertTrue((self.root / 'tasks/a/workspace/RETURN.json').exists())

    def test_independent_selection_uses_only_development_metric(self):
        self.config.update(condition='I', selection={'metric': 'dev', 'mode': 'max'},
                           independent_tasks=[dict(self.task(n), budget={'seconds': 10, 'model_requests': 10, 'request_bytes': 50000}) for n in ('a', 'b')])
        self.config['simulation']['tasks'] = {n: {'output': self.result(n, score)} for n, score in [('a', 2), ('b', 1)]}
        controller = self.controller()
        controller.run()
        self.assertEqual(controller.state['selection']['task_id'], 'a')
        spec = read_json(self.root / 'native/b/SPEC.json')
        self.assertNotIn('feedback', spec['prompt'])
        self.assertEqual(controller.budget.owner_limits['a']['model_requests'], 10)

    def test_resume_keeps_deadline_and_rejects_changed_inputs(self):
        controller = self.controller()
        changed = copy.deepcopy(self.config)
        changed['budget']['deadline_epoch'] += 100
        with self.assertRaises(ValueError):
            Controller(self.root, changed, resume=True)
        self.assertEqual(controller.config['budget']['deadline_epoch'], self.config['budget']['deadline_epoch'])

    def test_nonzero_gpu_or_unknown_budget_rejected(self):
        for key, value in [('gpu_seconds', 1), ('model_requests', None)]:
            config = copy.deepcopy(self.config)
            config['budget'][key] = value
            with self.assertRaises(ValueError):
                validate(config)

    def test_native_has_no_recursive_agent_tools(self):
        command = argv({'native': {'claude': '/fixture/claude'}, 'role': 'executor', 'session': 'fixture', 'model': 'fixture', 'prompt': 'fixture'})
        self.assertEqual(command[command.index('--tools') + 1], 'Read,Edit,Bash')
        self.assertIn('Agent,Task,TeamCreate,TeamDelete,SendMessage', command)
        self.assertIn('--json-schema', command)

    def test_exact_input_paths_and_budget_limits_are_visible(self):
        controller = self.controller()
        manifest = read_json(self.root / 'inputs/manifest.json')
        self.assertTrue((Path(manifest['p_path']) / 'INDEX.md').exists())
        self.assertTrue((Path(manifest['startpoint']) / 'solver.py').exists())
        context = controller.budget_context()
        self.assertEqual(context['limits']['model_requests'], 20)
        self.assertEqual(context['remaining']['model_requests'], 20)
        task = dict(self.task('a'), startpoint=manifest['startpoint'])
        controller.dispatch(task)

    def test_stop_marker_does_not_claim_deadline_exhaustion(self):
        controller = self.controller()
        write_json(self.root / 'STOP', {'requested': True})
        controller.run()
        self.assertEqual(controller.state['status'], 'failed')
        self.assertEqual(controller.state['reason'], 'User stop requested')

    def test_director_can_navigate_without_experiment_command_permission(self):
        command = argv({'native': {'claude': '/fixture'}, 'role': 'director', 'session': 'fixture', 'model': 'fixture', 'prompt': 'fixture'})
        self.assertEqual(command[command.index('--tools') + 1], 'Read,Bash')
        permissions = command[command.index('--allowedTools') + 1]
        self.assertIn('Bash(ls:*)', permissions)
        self.assertNotIn('Bash(python', permissions)

    def test_untested_model_does_not_block_first_authorized_native_validation(self):
        config = copy.deepcopy(self.config)
        config.update(backend='native', authorization_ref='test-only authorization fixture',
                      native={'host_source': str(self.base), 'claude': sys.executable, 'python': sys.executable},
                      preflight_path=str(self.base / 'PREFLIGHT.json'))
        preflight = {'status': 'untested', 'blockers': [], 'versions': {'host_source': str(self.base)},
                     'checks': [{'name': 'namespace', 'status': 'pass'}] + [
                         {'name': 'budget.' + k, 'status': 'pass', 'evidence': v} for k, v in config['budget'].items()],
                     'untested': ['model_backend', 'asset_load_execution']}
        write_json(config['preflight_path'], preflight)
        validate(config)  # No native process or model call is made by validation.
        preflight['blockers'] = ['missing_budget']
        write_json(config['preflight_path'], preflight)
        with self.assertRaises(ValueError):
            validate(config)


class BudgetTests(unittest.TestCase):
    def test_concurrent_admission_shared_caps_and_unknown_usage(self):
        with tempfile.TemporaryDirectory() as folder:
            config = {'started_epoch': time.time(), 'budget': {'deadline_epoch': time.time() + 10,
                      'model_requests': 3, 'request_bytes': 100}, 'model': {}}
            budget = ModelBudget(folder, config)
            budget.owner_limits['a'] = {'model_requests': 1}
            self.assertIsNotNone(budget.reserve('a', 10))
            self.assertIsNone(budget.reserve('a', 10))
            results = []
            threads = [threading.Thread(target=lambda: results.append(budget.reserve('b', 10))) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(sum(r is not None for r in results), 2)
            self.assertEqual(read_json(Path(folder) / 'COST.json')['model_requests'], 3)
            self.assertIsNone(budget.data['input_tokens'])
            reopened = ModelBudget(folder, config)
            self.assertIsNone(reopened.reserve('b', 1))

    def test_loopback_gateway_captures_real_http_usage_and_retry(self):
        class Upstream(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                self.server.seen.append((self.path, request['max_tokens']))
                body = b'data: {"message":{"model":"synthetic-actual","usage":{"input_tokens":7,"cache_read_input_tokens":2}}}\n\ndata: {"usage":{"output_tokens":3}}\n\n'
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                self.wfile.write(body)
        upstream = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
        upstream.seen = []
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        self.addCleanup(upstream.server_close)
        self.addCleanup(upstream.shutdown)
        with tempfile.TemporaryDirectory() as folder:
            config = {'started_epoch': time.time(), 'model': {'name': 'fixture', 'base_url': f'http://127.0.0.1:{upstream.server_port}'},
                      'budget': {'deadline_epoch': time.time() + 10, 'model_requests': 1,
                                 'request_bytes': 10000, 'max_output_tokens': 256}}
            budget = ModelBudget(folder, config)
            port = budget.start('synthetic-only-key')
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            request = urllib.request.Request(f'http://127.0.0.1:{port}/v1/messages',
                      data=json.dumps({'model': 'fixture', 'max_tokens': 1000}).encode(), headers={'X-RSI-Owner': 'a'})
            try:
                with opener.open(request) as response:
                    self.assertIn(b'synthetic-actual', response.read())
                with self.assertRaises(urllib.error.HTTPError) as error:
                    opener.open(request)
                self.assertEqual(error.exception.code, 429)
            finally:
                budget.close()
            self.assertEqual(upstream.seen, [('/v1/messages', 256)])
            self.assertEqual(budget.data['input_tokens'], 7)
            self.assertEqual(budget.data['output_tokens'], 3)
            self.assertIsNone(budget.data['cost_usd'])
            self.assertEqual(budget.data['requests'][0]['usage']['cache_read_input_tokens'], 2)


if __name__ == '__main__':
    unittest.main()
