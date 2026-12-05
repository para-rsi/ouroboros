"""Local protocol fixture for the installed Pi and Codex CLIs."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path
import shutil
import socketserver
import threading

from gen2_harness.model_relay import ModelRelay
from gen2_harness.contracts import copy_artifact

RUNTIMES = Path('/mnt/zt/disk4/runtimes')
NATIVE_PROMPTS = ('GEN2-NATIVE-START: reply with fixture text', 'GEN2-NATIVE-RESUME: reply again')
HTTP_400_PROMPT = 'GEN2-PROBE-REJECT-MESSAGE'
FIXTURE_MODEL = 'gen2-fixture'


def traffic_fixture(work, *, stream):
    replay = """
import argparse
from pathlib import Path
import runpy
import sys

if sys.argv[1] != 'state':
    runpy.run_path(str(Path(__file__).with_name('baseline.py')), run_name='__main__')
else:
    import pandas as pd

    cli = argparse.ArgumentParser()
    cli.add_argument('task')
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    keys = pd.read_parquet(args.data / 'key.parquet')
    keys.assign(speed_kmh=40.0, flow_vph=500.0).to_parquet(args.out, index=False)
"""
    path = work / 'candidate/replay.py'
    path.rename(path.with_name('baseline.py'))
    path.write_text(replay)
    if not stream:
        return ()
    copy_artifact(work / 'candidate', work / 'candidate-v2')
    (work / 'candidate-v2/replay.py').write_text(replay.replace('40.0', '42.0'))
    return [('budget_status', {}), *[('evaluate_candidate', {'artifact': name, 'entry': 'replay.py'})
                                     for name in ('candidate', 'candidate-v2')]]


def stage_codex(root, codex=None):
    source = Path(codex or shutil.which('codex') or '/nonexistent/codex').resolve(strict=True)
    with source.open('rb') as stream:
        if stream.read(4) != b'\x7fELF':
            raise ValueError('use --codex-bin with the standalone Codex executable')
    standalone = root / 'codex-bin'
    shutil.copy2(source, standalone)
    return standalone


def stage_runtimes(root, codex=None, runtimes=RUNTIMES):
    return {'codex-bin': stage_codex(root, codex), 'node': runtimes / 'node-v24.21.0',
            'pi-runtime': runtimes / 'pi-1.8.0'}


def responses_events(model, number, step=None, text='local fixture response', input_tokens=3):
    item = {'id': f'msg_{number}', 'type': 'message', 'role': 'assistant', 'status': 'completed',
            'content': [{'type': 'output_text', 'text': text, 'annotations': []}]}
    if step:
        name, parameters = step
        item = {'id': f'fc_{number}', 'type': 'function_call', 'call_id': f'call_{number}',
                'name': name, 'arguments': json.dumps(parameters), 'status': 'completed'}
    response = {'id': f'resp_{number}', 'object': 'response', 'model': model, 'output': [], 'status': 'in_progress'}
    yield {'type': 'response.created', 'response': response}
    yield {'type': 'response.output_item.added', 'output_index': 0, 'item': item}
    yield {'type': 'response.output_item.done', 'output_index': 0, 'item': item}
    yield {'type': 'response.completed', 'response': {**response, 'status': 'completed', 'output': [item],
                                                     'usage': {'input_tokens': input_tokens, 'output_tokens': 2,
                                                               'total_tokens': input_tokens + 2}}}


def messages_events(model, number, step=None, text='local fixture response', input_tokens=3):
    yield {'type': 'message_start', 'message': {'id': f'msg_{number}', 'type': 'message', 'role': 'assistant',
           'model': model, 'content': [], 'stop_reason': None, 'stop_sequence': None,
           'usage': {'input_tokens': input_tokens, 'output_tokens': 0}}}
    block, delta = {'type': 'text', 'text': ''}, {'type': 'text_delta', 'text': text}
    if step:
        name, parameters = step
        block = {'type': 'tool_use', 'id': f'toolu_{number}', 'name': name, 'input': {}}
        delta = {'type': 'input_json_delta', 'partial_json': json.dumps(parameters)}
    yield {'type': 'content_block_start', 'index': 0, 'content_block': block}
    yield {'type': 'content_block_delta', 'index': 0, 'delta': delta}
    yield {'type': 'content_block_stop', 'index': 0}
    yield {'type': 'message_delta', 'delta': {'stop_reason': 'tool_use' if step else 'end_turn', 'stop_sequence': None},
           'usage': {'output_tokens': 2}}
    yield {'type': 'message_stop'}


def codex_tools(requests):
    def names(tools, prefix=''):
        for tool in tools:
            if tool.get('type') == 'namespace':
                yield from names(tool['tools'], prefix + tool['name'] + '.')
            elif tool.get('name'):
                yield prefix + tool['name']
            elif tool.get('type'):
                yield tool['type']

    req = next((body for endpoint, body in reversed(requests) if endpoint == '/v1/responses'), {})
    return list(names(req.get('tools', [])))


@contextmanager
def running(server):
    with server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


@contextmanager
def fake_gateway(path, *, on_request=None, relay_audit=None, steps=(), terminal_text=None, token_counts=()):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def address_string(self):
            return 'local'

        def log_message(self, *_):
            pass

        def do_GET(self):
            requests.append(('GET', {}))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'mock relay')

        def do_POST(self):
            endpoint = self.path.split('?', 1)[0]
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append((endpoint, body))
            if endpoint not in {'/v1/responses', '/v1/chat/completions', '/v1/messages'}:
                self.send_error(404)
                return
            if HTTP_400_PROMPT in json.dumps(body):
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(b'{"type":"error","error":{"type":"invalid_request_error","message":"fixture 400"}}')
                return
            if on_request is not None:
                on_request()
            number = len(requests)
            step = steps[number - 1] if number <= len(steps) else None
            input_tokens = token_counts[number - 1] if number <= len(token_counts) else 3
            text = terminal_text or 'local fixture response'
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            if endpoint == '/v1/chat/completions':
                delta = {'content': text}
                if step:
                    name, parameters = step
                    delta = {'tool_calls': [{'index': 0, 'id': f'call_{number}', 'type': 'function',
                                             'function': {'name': name, 'arguments': json.dumps(parameters)}}]}
                chunk = {'id': 'chatcmpl_fixture', 'object': 'chat.completion.chunk', 'created': 0, 'model': body['model'],
                         'choices': [{'index': 0, 'delta': delta, 'finish_reason': 'tool_calls' if step else 'stop'}],
                         'usage': {'prompt_tokens': input_tokens, 'completion_tokens': 2, 'total_tokens': input_tokens + 2}}
                self.wfile.write(f'data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n'.encode())
                return
            events = responses_events if endpoint == '/v1/responses' else messages_events
            for event in events(body['model'], number, step, text, input_tokens):
                self.wfile.write(('event: ' + event['type'] + '\ndata: ' + json.dumps(event) + '\n\n').encode())

    if relay_audit is None:
        with running(socketserver.UnixStreamServer(str(path), Handler)):
            yield requests
        return
    with running(socketserver.TCPServer(('127.0.0.1', 0), Handler)) as server:
        with running(ModelRelay(path, f'http://127.0.0.1:{server.server_address[1]}', 'bearer', 'fixture-only', relay_audit)):
            yield requests


def resumed_context(requests, engine):
    endpoint = '/v1/responses' if engine == 'codex' else '/v1/messages'
    bodies = [body for path, body in requests if path == endpoint]
    return (len(bodies) == 2 and NATIVE_PROMPTS[0] in json.dumps(bodies[0]) and
            all(prompt in json.dumps(bodies[1]) for prompt in NATIVE_PROMPTS))
