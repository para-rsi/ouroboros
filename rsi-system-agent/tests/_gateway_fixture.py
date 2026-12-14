"""Test-only local SSE gateway fixture (no legacy gen2_harness.model_relay dependency)."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
import json
import socketserver
import threading

HTTP_400_PROMPT = 'GEN2-PROBE-REJECT-MESSAGE'
FIXTURE_MODEL = 'gen2-fixture'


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
def fake_gateway(path, *, on_request=None, steps=(), terminal_text=None, token_counts=(), sequence_start=0):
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
            index = len(requests) - 1
            step = steps[index] if index < len(steps) else None
            input_tokens = token_counts[index] if index < len(token_counts) else 3
            number = index + 1 + sequence_start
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

    with running(socketserver.UnixStreamServer(str(path), Handler)):
        yield requests
