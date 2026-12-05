"""Offline contract checks for the Host relay and frozen Pi CLI."""
from contextlib import suppress
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import select
import socket
import subprocess
import sys
from threading import Event
import time

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'integrations'))

from gen2_harness.executor import PI_COMMAND, NativeExecutor, RoleSpec
from gen2_harness.model_relay import ModelRelay
from gen2_harness.relay_stream import StreamUsage
from gen2_harness.sandbox import GATEWAY_URL, Sandbox, SandboxConfig
from scripts.gen2_native_precheck import FIXTURE_MODEL, RUNTIMES, fake_gateway, running


class UnixConnection(HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.host)


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *_):
        pass


def wait_for(condition, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(.01)
    return False


def post(path, target, body, headers, method='POST'):
    conn = UnixConnection(str(path), timeout=5)
    try:
        conn.request(method, target, body, headers)
        with conn.getresponse() as response:
            return response.status, response.read()
    finally:
        conn.close()


@pytest.mark.parametrize('auth', ['bearer', 'x-api-key'])
def test_relay_cli_first_stdin_line_permissions_auth_and_audit(tmp_path, auth):
    path, audit, ready = (tmp_path / name for name in ('relay.sock', 'audit.jsonl', 'ready'))
    key = secrets.token_hex(16)
    body, answer = b'private fixture body', b'fixture response body'
    calls = []

    class Upstream(GatewayHandler):
        def do_POST(self):
            calls.append((self.path, self.headers, self.rfile.read(int(self.headers['Content-Length']))))
            self.send_response(201)
            self.send_header('x-request-id', 'fixture-id')
            self.send_header('Connection', 'close')
            self.end_headers()
            self.wfile.write(answer)

    with socket.socket(socket.AF_UNIX) as stale:
        stale.bind(str(path))
    with running(ThreadingHTTPServer(('127.0.0.1', 0), Upstream)) as gateway:
        address = f'127.0.0.1:{gateway.server_port}'
        cmd = [sys.executable, '-B', '-m', 'gen2_harness.model_relay', '--socket', str(path),
               '--upstream', f'http://{address}', '--auth-header', auth, '--audit-log', str(audit)]
        if auth == 'x-api-key':
            cmd += ['--ready-file', str(ready)]
        with subprocess.Popen(cmd, env={'PYTHONPATH': str(REPO / 'integrations')}, bufsize=0,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
            try:
                process.stdin.write((key + '\nignored line\n').encode())
                if auth == 'bearer':
                    assert select.select([process.stdout], [], [], 5)[0] and process.stdout.readline() == b'READY\n'
                else:
                    assert wait_for(lambda: ready.is_file() and ready.read_text() == 'READY\n')
                assert path.is_socket() and path.stat().st_mode & 0o777 == 0o600
                for name in ('environ', 'cmdline'):
                    assert key.encode() not in Path(f'/proc/{process.pid}/{name}').read_bytes()
                with pytest.raises(BrokenPipeError):
                    process.stdin.write(b'closed stdin probe\n')
                assert post(path, '/v1/./%72esponses/?q=sensitive-query', body,
                            {'Authorization': 'forged-bearer', 'X-API-KEY': 'forged-api-key', 'Host': 'forged-host',
                             'Connection': 'X-Private', 'X-Private': 'drop-me'}) == (201, answer)
            finally:
                process.terminate()
                process.wait(timeout=5)
            assert key.encode() not in process.stdout.read() + process.stderr.read()
    (endpoint, headers, received), = calls
    assert (endpoint, received) == ('/v1/responses?q=sensitive-query', body)
    assert headers['Host'] == address and headers['X-Private'] is None
    assert headers.get_all('Authorization') == (['Bearer ' + key] if auth == 'bearer' else None)
    assert headers.get_all('x-api-key') == ([key] if auth == 'x-api-key' else None)
    log = audit.read_text()
    assert all(value not in log for value in (key, body.decode(), answer.decode(), 'forged', 'sensitive-query'))
    row = json.loads(log)
    assert row.pop('elapsed_ms') >= 0 and row.pop('timestamp') > 0
    assert row.pop('request_started_at') > 0
    assert row == dict(method='POST', path='/v1/responses', status=201, upstream_request_id='fixture-id',
                       request_bytes=len(body), response_bytes=len(answer), upstream_response_id=None,
                       upstream_model=None, usage=None, stream_complete=False)


def test_relay_denies_every_method_and_route_outside_allowlist(tmp_path):
    path, audit = tmp_path / 'relay.sock', tmp_path / 'audit.jsonl'
    denied = [('GET', '/v1/responses'), ('PUT', '/v1/messages'), ('BREW', '/v1/chat/completions'),
              ('POST', '/v1/models'), ('POST', '/v1/responses/../models'), ('POST', '/private-path-must-stay-private')]
    with running(ModelRelay(path, 'http://127.0.0.1:1', 'bearer', secrets.token_hex(16), audit)):
        for method, target in denied:
            assert post(path, target, b'', {}, method) == (403, b'')
        assert wait_for(lambda: audit.is_file() and len(audit.read_text().splitlines()) == len(denied))
    rows = [json.loads(line) for line in audit.read_text().splitlines()]
    assert {row['method'] for row in rows} == {method for method, _ in denied}
    assert all(row['status'] == 403 and row['response_bytes'] == 0 for row in rows)
    assert {row['path'] for row in rows if row['method'] == 'POST'} == {None}


@pytest.mark.parametrize('framing', ['chunked', 'length', 'close'])
def test_sse_first_event_crosses_unix_relay_and_namespace_before_second(tmp_path, framing):
    path, audit = tmp_path / 'relay.sock', tmp_path / 'audit.jsonl'
    work = tmp_path / 'work'
    work.mkdir()
    first, second = b'data: first\n\n', b'data: second\n\n'

    class Upstream(GatewayHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            if self.path == '/v1/chat/completions':
                self.send_response(204)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            if framing == 'chunked':
                self.send_header('Transfer-Encoding', 'chunked')
            elif framing == 'length':
                self.send_header('Content-Length', str(len(first) + len(second)))
            else:
                self.send_header('Connection', 'close')
            self.end_headers()
            for data in (first, second):
                self.wfile.write(f'{len(data):x}\r\n'.encode() + data + b'\r\n' if framing == 'chunked' else data)
                if data == first and not wait_for((work / 'first-event').exists):
                    return
            if framing == 'chunked':
                self.wfile.write(b'0\r\n\r\n')

    script = f'''
from http.client import HTTPConnection
from pathlib import Path
import socket
conn = HTTPConnection('127.0.0.1', {GATEWAY_URL.rsplit(':', 1)[1]}, timeout=8)
conn.request('POST', '/v1/responses', b'{{}}')
conn.sock.shutdown(socket.SHUT_WR)
response = conn.getresponse()
assert response.status == 200 and response.read({len(first)}) == {first!r}
other = HTTPConnection('127.0.0.1', {GATEWAY_URL.rsplit(':', 1)[1]}, timeout=3)
other.request('POST', '/v1/chat/completions', b'{{}}')
assert other.getresponse().status == 204
other.close()
Path('/work/first-event').touch()
assert response.read() == {second!r}
'''
    with running(ThreadingHTTPServer(('127.0.0.1', 0), Upstream)) as gateway:
        with running(ModelRelay(path, f'http://127.0.0.1:{gateway.server_port}', 'bearer', secrets.token_hex(16), audit)):
            box = Sandbox(SandboxConfig(work, tmp_path / 'state', {}, path))
            result = box.run(('/usr/bin/python3', '-I', '-Bc', script), timeout=15)
            assert result.returncode == 0, result.stderr.decode()
    rows = {row['path']: row for row in map(json.loads, audit.read_text().splitlines())}
    assert rows['/v1/responses']['response_bytes'] == len(first) + len(second)
    assert rows['/v1/chat/completions']['status'] == 204


@pytest.mark.parametrize('api,endpoint', [('openai-responses', '/v1/responses'),
                                          ('openai-completions', '/v1/chat/completions')])
def test_frozen_pi_180_uses_openai_protocol_through_host_relay(tmp_path, api, endpoint):
    work, path, audit = (tmp_path / name for name in ('work', 'relay.sock', 'audit.jsonl'))
    work.mkdir()
    mounts = {'node': RUNTIMES / 'node-v24.21.0', 'pi-runtime': RUNTIMES / 'pi-1.8.0'}
    adapter = NativeExecutor('pi', tmp_path / 'native')
    with fake_gateway(path, relay_audit=audit) as requests:
        receipt = adapter.isolated_launch(RoleSpec('fixture', 'reply with fixture text', PI_COMMAND, FIXTURE_MODEL, 25, pi_api=api),
                                          SandboxConfig(work, tmp_path / 'state', mounts, path))
    assert receipt['status'] == 'ok' and receipt['input_tokens'] == 3
    assert receipt['isolation']['network_closed'] and receipt['isolation']['gpu_devices_match']
    assert 'local fixture response' in Path(receipt['transcript']).read_text()
    assert [url for url, _ in requests] == [endpoint]
    assert json.loads(audit.read_text())['path'] == endpoint
    provider = json.loads((adapter.box.home / 'policy/models.json').read_text())['providers']['gen2']
    assert provider['baseUrl'] == GATEWAY_URL + '/v1' and provider['api'] == api
    assert provider['models'] == [dict(id=FIXTURE_MODEL, name=FIXTURE_MODEL, api=api, reasoning=True, input=['text'],
                                       cost=dict(input=0, output=0, cacheRead=0, cacheWrite=0), contextWindow=200000,
                                       maxTokens=16384, compat={'supportsMaxOutputTokens': True})]


def test_role_rejects_unknown_pi_api():
    with pytest.raises(ValueError, match='unknown Pi API'):
        RoleSpec('fixture', 'test', PI_COMMAND, FIXTURE_MODEL, 10, pi_api='unsupported')


@pytest.mark.parametrize('endpoint,events,count', (
    ('responses', [
        {'type': 'response.created', 'response': {'id': 'response-42', 'model': 'served-42'}},
        {'type': 'response.completed', 'response': {'id': 'response-42', 'model': 'served-42',
         'usage': {'input_tokens': 21, 'output_tokens': 10, 'input_tokens_details': {'cached_tokens': 6},
                   'output_tokens_details': {'reasoning_tokens': 2}}}},
    ], dict(input_tokens=21, output_tokens=10, cached_input_tokens=6, reasoning_output_tokens=2)),
    ('chat/completions', [
        {'id': 'response-42', 'model': 'served-42', 'choices': [{'finish_reason': 'stop'}]},
        {'id': 'response-42', 'model': 'served-42', 'choices': [],
         'usage': {'prompt_tokens': 21, 'completion_tokens': 10, 'prompt_tokens_details': {'cached_tokens': 6},
                   'completion_tokens_details': {'reasoning_tokens': 2}}},
    ], dict(input_tokens=21, output_tokens=10, cached_input_tokens=6, reasoning_output_tokens=2)),
    ('messages', [
        {'type': 'message_start', 'message': {'id': 'response-42', 'model': 'served-42',
         'usage': {'input_tokens': 11, 'cache_read_input_tokens': 6, 'cache_creation_input_tokens': 4,
                   'output_tokens': 1}}},
        {'type': 'message_delta', 'usage': {'output_tokens': 10}},
        {'type': 'message_stop'},
    ], dict(input_tokens=21, output_tokens=10, cached_input_tokens=6, cache_write_input_tokens=4)),
))
def test_fragmented_sse_terminal_reports_upstream_id_model_and_provider_usage(endpoint, events, count):
    payload = b''.join(b'data: ' + json.dumps(event).encode() + b'\r\n\r\n' for event in events)
    upstream = StreamUsage('/v1/' + endpoint)
    for offset in range(0, len(payload), 7):
        upstream.feed(payload[offset:offset + 7])
    assert upstream.receipt(clean=True) == dict(upstream_response_id='response-42', upstream_model='served-42',
                                                stream_complete=True, usage=count)


def test_cancelled_sse_is_audited_without_waiting_for_next_upstream_chunk(tmp_path):
    path, audit = tmp_path / 'relay.sock', tmp_path / 'relay.jsonl'
    release = Event()
    initial = b'data: {"type":"response.created","response":{"id":"cancelled","model":"fixture"}}\n\n'

    class Upstream(GatewayHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Connection', 'close')
            self.end_headers()
            self.wfile.write(initial)
            release.wait(10)
            with suppress(OSError):
                self.wfile.write(b'data: {"type":"response.completed","response":{}}\n\n')

    with running(ThreadingHTTPServer(('127.0.0.1', 0), Upstream)) as gateway:
        try:
            with running(ModelRelay(path, f'http://127.0.0.1:{gateway.server_port}', 'bearer', 'fixture-auth', audit)):
                conn = UnixConnection(str(path), timeout=5)
                conn.request('POST', '/v1/responses', '{}')
                with conn.getresponse() as response:
                    assert response.read(len(initial)) == initial
                conn.close()
                assert wait_for(audit.is_file, timeout=3)
                assert wait_for(lambda: audit.stat().st_size > 0, timeout=3)
                row = json.loads(audit.read_text())
                assert row['upstream_response_id'] == 'cancelled' and row['stream_complete'] is False
                assert row['client_disconnected'] is True and row['usage'] is None
        finally:
            release.set()


def test_codex_inventory_is_published_and_invalid_tools_are_rejected_before_upstream(tmp_path):
    path, audit, inventory = (tmp_path / name for name in ('relay.sock', 'relay.jsonl', 'tools.json'))
    calls = []

    class Upstream(GatewayHandler):
        def do_POST(self):
            calls.append(self.rfile.read(int(self.headers['Content-Length'])))
            self.send_response(204)
            self.end_headers()

    with running(ThreadingHTTPServer(('127.0.0.1', 0), Upstream)) as gateway:
        with running(ModelRelay(path, f'http://127.0.0.1:{gateway.server_port}', 'bearer', 'fixture-auth', audit,
                                tool_inventory=inventory)):
            assert json.loads(inventory.read_text()) == []
            forbidden = [{'name': 'nested', 'type': 'namespace', 'tools': [{'name': 'mcp__forbidden'}]}]
            assert post(path, '/v1/responses', json.dumps({'tools': forbidden}), {})[0] == 403
            assert calls == []
            tools = [{'name': 'shell', 'type': 'namespace', 'tools': [{'name': 'exec_command'}]}]
            assert post(path, '/v1/responses', json.dumps({'tools': tools}), {})[0] == 204
            assert json.loads(inventory.read_text()) == ['shell.exec_command']
            assert len(calls) == 1
