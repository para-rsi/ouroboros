"""Actual Host namespaces with a synthetic CLI, never a research-model call."""
import json
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import re
import uuid

from rsi_agent.bridge import read_json, write_json
from rsi_agent.director_budget import ModelBudget


HOST = os.environ.get('RSI_TEST_HOST_SOURCE', '')


@unittest.skipUnless(HOST and Path(HOST).is_dir(), 'Set RSI_TEST_HOST_SOURCE to test the separately deployed Host namespace')
class NativeNamespaceTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('RSI_TEST_CLAUDE'), 'Set RSI_TEST_CLAUDE for pinned CLI with localhost synthetic provider')
    def test_actual_cli_reads_late_atomic_live_update_with_real_compound_navigation(self):
        output = os.environ.get('RSI_CLI_LIVE_TEST_OUTPUT')
        if output:
            Path(output).mkdir(parents=True, exist_ok=False)
        with nullcontext(output) if output else tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            live = root / 'live'
            live.mkdir()
            write_json(live / 'STATE.json', {'revision': 0, 'status': 'old'})
            write_json(live / 'COST.json', {'remaining': {'seconds': 446}, 'view_only': True})
            records = []

            class Provider(BaseHTTPRequestHandler):
                def log_message(self, *_):
                    pass

                def do_POST(self):
                    request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                    records.append(request)
                    write_json(root / (str(len(records)) + '.request.json'), request)
                    if len(records) == 1:
                        # Replace files after namespace startup: binding one inode
                        # would hide this update; binding the view directory must not.
                        write_json(live / 'STATE.json', {'revision': 2, 'status': 'late-return-fixture'})
                        write_json(live / 'COST.json', {'remaining': {'seconds': 77, 'model_requests': 8}, 'view_only': True})
                        name = 'Bash'
                        args = {'command': 'cd ' + str(live) + '; pwd; ls -la; echo ---; date +%s; cat COST.json 2>/dev/null | head -40; cat STATE.json; '
                                'if echo changed >STATE.json 2>/dev/null; then echo READONLY_BROKEN; exit 1; else echo READONLY_ENFORCED; fi',
                                'description': 'Read-only time and latest feedback inspection'}
                    else:
                        name = 'StructuredOutput'
                        args = {'id': 'fixture-final', 'based_on_revision': 2, 'action': 'finish',
                                'reason': 'Synthetic live navigation check, not research', 'evidence_refs': [], 'candidate': None}
                    values = [
                        ('message_start', {'type': 'message_start', 'message': {'id': 'fixture-' + str(len(records)), 'type': 'message',
                            'role': 'assistant', 'content': [], 'model': request['model'], 'stop_reason': None, 'stop_sequence': None,
                            'usage': {'input_tokens': 1, 'output_tokens': 0}}}),
                        ('content_block_start', {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'tool_use', 'id': 'tool-' + str(len(records)), 'name': name, 'input': {}}}),
                        ('content_block_delta', {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'input_json_delta', 'partial_json': json.dumps(args)}}),
                        ('content_block_stop', {'type': 'content_block_stop', 'index': 0}),
                        ('message_delta', {'type': 'message_delta', 'delta': {'stop_reason': 'tool_use', 'stop_sequence': None}, 'usage': {'output_tokens': 1}}),
                        ('message_stop', {'type': 'message_stop'})]
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream')
                    self.end_headers()
                    for kind, value in values:
                        self.wfile.write(('event: ' + kind + '\ndata: ' + json.dumps(value) + '\n\n').encode())
                    self.wfile.flush()

            server = ThreadingHTTPServer(('127.0.0.1', 0), Provider)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
            work = root / 'workspace'
            work.mkdir()
            prompt = 'Synthetic protocol test: inspect and return the requested decision.\n' + '研究记录' * 16000
            spec = {'backend': 'native', 'owner': 'director-live-fixture', 'role': 'director',
                    'workspace': str(work), 'evidence': str(root / 'native'), 'output': str(work / 'DECISION.json'),
                    'session': str(uuid.uuid4()), 'model': 'deepseek-v4.1-flash-1017',
                    'native': {'host_source': HOST, 'claude': os.environ['RSI_TEST_CLAUDE'], 'python': sys.executable},
                    'prompt': prompt,
                    'gateway_port': server.server_port, 'max_output_tokens': 256,
                    'deadline_epoch': time.time() + 25, 'readonly': [str(live)]}
            path = root / 'SPEC.json'
            write_json(path, spec)
            process = subprocess.run([sys.executable, '-m', 'rsi_agent.director_native', str(path)],
                                     capture_output=True, timeout=35, start_new_session=True)
            self.assertEqual(process.returncode, 0, (process.stderr, (root / 'native/stderr.log').read_text()))
            job = read_json(root / 'native/namespace.json')
            self.assertNotIn(prompt, job['command'])
            self.assertEqual(job['prompt'], prompt)
            texts = [block.get('text', '') for message in records[0]['messages']
                     for block in message['content'] if isinstance(block, dict)]
            self.assertTrue(any(prompt in text for text in texts))
            results = [item for request in records for message in request.get('messages', [])
                       for item in (message.get('content', []) if isinstance(message.get('content'), list) else [])
                       if isinstance(item, dict) and item.get('type') == 'tool_result']
            self.assertTrue(results)
            self.assertFalse(results[-1].get('is_error'), results[-1])
            text = str(results[-1].get('content'))
            self.assertIn('late-return-fixture', text)
            self.assertIn('77', text)
            self.assertIn('READONLY_ENFORCED', text)
            self.assertEqual(read_json(live / 'STATE.json')['revision'], 2)
            stamps = re.findall(r'(?m)^([0-9]{10})$', text)
            self.assertTrue(stamps, text)
            self.assertLess(abs(time.time() - int(stamps[-1])), 30)
            self.assertEqual(read_json(work / 'DECISION.json')['based_on_revision'], 2)
            self.assertEqual(len(records), 2)

    def test_two_isolated_cpu_payloads_preserve_readonly_inputs_and_structured_returns(self):
        class SyntheticProvider(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                self.wfile.write(b'data: {"message":{"model":"synthetic-no-model","usage":{"input_tokens":7}}}\n\ndata: {"usage":{"output_tokens":3}}\n\n')
        upstream = ThreadingHTTPServer(('127.0.0.1', 0), SyntheticProvider)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        self.addCleanup(upstream.server_close)
        self.addCleanup(upstream.shutdown)
        output = os.environ.get('RSI_NATIVE_TEST_OUTPUT')
        if output:
            Path(output).mkdir(parents=True, exist_ok=False)
        with nullcontext(output) if output else tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            budget = ModelBudget(root, {'started_epoch': time.time(), 'backend': 'synthetic_http_fixture',
                'budget': {'deadline_epoch': time.time() + 30, 'model_requests': 2,
                           'request_bytes': 100000, 'max_output_tokens': 256},
                'model': {'name': 'synthetic-no-model', 'base_url': f'http://127.0.0.1:{upstream.server_port}'}})
            port = budget.start('synthetic-fixture-key')
            (root / 'bin').mkdir()
            (root / 'inputs').mkdir()
            (root / 'inputs/P.md').write_text('frozen method')
            fake = root / 'bin/claude-fixture'
            fake.write_text('''#!/usr/bin/python3
import json,sys,urllib.request
from pathlib import Path
context=json.loads(sys.stdin.read() or sys.argv[sys.argv.index('-p')+1])
frozen=Path(context['input'])
assert frozen.read_text()=='frozen method'
try:
    frozen.write_text('changed')
    raise AssertionError('frozen method was writable')
except OSError:
    pass
assert not Path(context['sibling']).exists(), 'sibling workspace leaked'
assert not Path('/dev/nvidia0').exists(), 'GPU unexpectedly exposed'
request=urllib.request.Request('http://model.rsi/v1/messages',data=json.dumps({'model':'synthetic-no-model','max_tokens':256}).encode())
with urllib.request.urlopen(request) as response:
    assert b'synthetic-no-model' in response.read()
Path('solver.py').write_text('print(42)\\n')
Path('artifacts/CPU.json').write_text(json.dumps({'fixture':True,'cpu':sum(range(1024)),'readonly':True,'sibling_hidden':True}))
result={'schema_version':1,'task_id':context['id'],'status':'completed','conclusion':'CPU namespace fixture',
 'reason':'','evidence_level':'native_cpu_fixture','evaluation':{'config':{'fixture':True},'results':{'dev':1}},
 'negative_findings':[],'artifacts':['solver.py'],'raw_records':['artifacts/CPU.json'],'candidate':{'path':'solver.py'}}
print(json.dumps({'type':'result','is_error':False,'structured_output':result}))
''')
            fake.chmod(0o700)
            processes = []
            for name, sibling in [('a', 'b'), ('b', 'a')]:
                workspace = root / name
                workspace.mkdir()
                spec = {'backend': 'native', 'owner': name, 'role': 'executor',
                    'workspace': str(workspace), 'evidence': str(root / 'evidence' / name),
                    'output': str(workspace / 'RETURN.json'), 'session': '00000000-0000-4000-8000-000000000001',
                    'model': 'synthetic-no-model', 'native': {'host_source': HOST, 'claude': str(fake), 'python': sys.executable},
                    'prompt': json.dumps({'id': name, 'input': str(root / 'inputs/P.md'), 'sibling': str(root / sibling)}),
                    'gateway_port': port, 'max_output_tokens': 256, 'deadline_epoch': time.time() + 20,
                    'readonly': [str(root / 'inputs')]}
                path = root / f'{name}.json'
                write_json(path, spec)
                processes.append(subprocess.Popen([sys.executable, '-m', 'rsi_agent.director_native', str(path)],
                                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True))
            for index, process in enumerate(processes):
                out, err = process.communicate(timeout=30)
                name = 'ab'[index]
                if process.returncode and b'Operation not permitted' in (root / 'evidence' / name / 'stderr.log').read_bytes():
                    self.skipTest('Host forbids supported Linux user namespaces')
                self.assertEqual(process.returncode, 0, (out, err, (root / 'evidence' / name / 'stderr.log').read_text()))
                result = read_json(root / name / 'RETURN.json')
                self.assertEqual(result['task_id'], name)
                self.assertEqual(result['evidence_level'], 'native_cpu_fixture')
                self.assertEqual(read_json(root / 'evidence' / name / 'PAYLOAD_EXIT.json')['exit_code'], 0)
                self.assertTrue(read_json(root / name / 'artifacts/CPU.json')['sibling_hidden'])
            self.assertEqual((root / 'inputs/P.md').read_text(), 'frozen method')
            budget.close()
            self.assertEqual(budget.data['model_requests'], 2)
            self.assertEqual(budget.data['input_tokens'], 14)
            self.assertEqual(budget.data['output_tokens'], 6)
            self.assertEqual({r['owner'] for r in budget.data['requests']}, {'a', 'b'})


if __name__ == '__main__':
    unittest.main()
