"""Local protocol fixture for the installed Pi and Codex CLIs."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path
import shutil
import socketserver
import threading

from gen2_harness.model_relay import ModelRelay

RUNTIMES = Path('/mnt/zt/disk4/runtimes')
NATIVE_PROMPTS = ('GEN2-NATIVE-START: reply with fixture text', 'GEN2-NATIVE-RESUME: reply again')
HTTP_400_PROMPT = 'GEN2-PROBE-REJECT-MESSAGE'
FIXTURE_MODEL = 'gen2-fixture'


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


def responses_events(model, number):
    item = {'id': f'msg_{number}', 'type': 'message', 'role': 'assistant', 'status': 'completed',
            'content': [{'type': 'output_text', 'text': 'local fixture response', 'annotations': []}]}
    response = {'id': f'resp_{number}', 'object': 'response', 'model': model, 'output': [], 'status': 'in_progress'}
    yield {'type': 'response.created', 'response': response}
    yield {'type': 'response.output_item.added', 'output_index': 0, 'item': item}
    yield {'type': 'response.output_item.done', 'output_index': 0, 'item': item}
    yield {'type': 'response.completed', 'response': {**response, 'status': 'completed', 'output': [item],
                                                     'usage': {'input_tokens': 3, 'output_tokens': 2, 'total_tokens': 5}}}


def messages_events(model, number):
    yield {'type': 'message_start', 'message': {'id': f'msg_{number}', 'type': 'message', 'role': 'assistant',
           'model': model, 'content': [], 'stop_reason': None, 'stop_sequence': None,
           'usage': {'input_tokens': 3, 'output_tokens': 0}}}
    yield {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}}
    yield {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'local fixture response'}}
    yield {'type': 'content_block_stop', 'index': 0}
    yield {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn', 'stop_sequence': None},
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
def fake_gateway(path, *, on_request=None, relay_audit=None):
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
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            if endpoint == '/v1/chat/completions':
                chunk = {'id': 'chatcmpl_fixture', 'object': 'chat.completion.chunk', 'created': 0, 'model': body['model'],
                         'choices': [{'index': 0, 'delta': {'content': 'local fixture response'}, 'finish_reason': 'stop'}],
                         'usage': {'prompt_tokens': 3, 'completion_tokens': 2, 'total_tokens': 5}}
                self.wfile.write(f'data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n'.encode())
                return
            events = responses_events if endpoint == '/v1/responses' else messages_events
            for event in events(body['model'], len(requests)):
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
