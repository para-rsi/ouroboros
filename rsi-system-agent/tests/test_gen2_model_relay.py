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


# ==============================================================================
# Item #142: gen2_thin ModelRelay pre-first-packet empty/SSE-error & alt-worker refund
# ==============================================================================


def _thin_sse_anthropic(model_id: str) -> bytes:
    return (
        'event: message_start\n'
        f'data: {json.dumps({"type": "message_start", "message": {"id": "msg_142", "model": model_id, "usage": {"input_tokens": 50, "output_tokens": 1}}})}\n\n'
        'event: message_delta\n'
        'data: {"type":"message_delta","usage":{"output_tokens":12}}\n\n'
        'event: message_stop\n'
        'data: {"type":"message_stop"}\n\n'
    ).encode('utf-8')


def _thin_sse_responses(model_id: str) -> bytes:
    return (
        f'data: {json.dumps({"type": "response.created", "response": {"id": "resp_142", "model": model_id}})}\n\n'
        f'data: {json.dumps({"type": "response.completed", "response": {"id": "resp_142", "model": model_id, "usage": {"input_tokens": 20, "output_tokens": 8}}})}\n\n'
    ).encode('utf-8')


class _ScriptedConn:
    def close(self):
        pass


class _ScriptedResp:
    def __init__(self, status: int, chunks, *, content_type: str = 'text/event-stream', fail_after_chunks: Exception | None = None):
        self.status = status
        self._chunks = list(chunks)
        self._content_type = content_type
        self._fail_after_chunks = fail_after_chunks
        self._closed = False
        self._sock_a, self._sock_b = socket.socketpair()

    def fileno(self):
        return self._sock_a.fileno()

    def getheader(self, name, default=None):
        if name.lower() == 'content-type':
            return self._content_type
        return default

    def read1(self, n=-1):
        if self._chunks:
            return self._chunks.pop(0)
        if self._fail_after_chunks is not None:
            exc = self._fail_after_chunks
            self._fail_after_chunks = None
            raise exc
        self._closed = True
        return b''

    def read(self, n=-1):
        return self.read1(n)

    def isclosed(self):
        return self._closed

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self._closed = True
        for s in (self._sock_a, self._sock_b):
            with suppress(OSError):
                s.close()


class _ScriptedTransport:
    def __init__(self, script, *, key: str = 'sk-test-secret-142'):
        self.script = list(script)
        self.key = key
        self.calls = 0

    def request(self, endpoint, body, session, timeout):
        idx = min(self.calls, len(self.script) - 1)
        self.calls += 1
        item = self.script[idx]
        if isinstance(item, Exception):
            raise item
        return _ScriptedConn(), item() if callable(item) else item


def _thin_post(sock_path, endpoint, payload, extra_headers=None):
    from integrations.gen2_thin.model_relay import UnixHTTPConnection

    conn = UnixHTTPConnection(sock_path, timeout=5)
    try:
        headers = {'Content-Type': 'application/json', **(extra_headers or {})}
        conn.request('POST', endpoint, json.dumps(payload).encode('utf-8'), headers)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def _make_thin_relay(
    tmp_path,
    name,
    main_tx,
    alt_tx=None,
    *,
    retries=1,
    state_path=None,
    max_calls=3,
    max_refunds=None,
    sock_dir=None,
    max_cost_usd='5.00',
    sleep=None,
    retry_backoffs=(0.0, 0.0, 0.0),
):
    from integrations.gen2_thin.model_budget import Pricing, RequestBudget
    from integrations.gen2_thin.model_relay import ModelGatewayRoute, ModelRelay as ThinModelRelay

    budget = RequestBudget(
        tmp_path / f'{name}.sqlite',
        f'run-{name}',
        time.time() + 600,
        account='main',
        max_cost_usd=max_cost_usd,
        account_max_cost_usd=max_cost_usd,
        max_requests=50,
        max_in_flight=4,
        account_max_in_flight=4,
        pricing={
            'model': 'gpt-6.2-astra',
            'context_window': 272000,
            'max_output_tokens': 16384,
            'input_per_million': '1',
            'output_per_million': '2',
        },
        alt_worker_account='alt-gw',
        alt_worker_account_max_cost_usd='0',
        alt_worker_model='claude-fable-5-2',
    )
    gateways = {}
    if alt_tx is not None:
        alt_pricing = Pricing(
            model='claude-fable-5-2',
            context_window=1000000,
            max_output_tokens=16384,
            input_per_million='0',
            output_per_million='0',
            accepted_models=('claude-fable-5-2',),
        )
        gateways['claude-fable-5-2'] = ModelGatewayRoute(
            transport=alt_tx,
            pricing=alt_pricing,
            account='alt-gw',
            endpoint='/v1/messages',
            caller_scope='director_only',
            max_calls_per_run=max_calls,
            max_concurrent_calls=1,
            non_terminal_on_failure=True,
            is_alt_worker=True,
            max_transient_refunds=max_refunds,
        )
    sock = (Path(sock_dir) if sock_dir is not None else tmp_path) / f'{name}.sock'
    audit = tmp_path / f'{name}.jsonl'
    handler_errors: list[tuple] = []

    class _CheckedThinRelay(ThinModelRelay):
        def handle_error(self, request, client_address):
            handler_errors.append(sys.exc_info())

    relay = _CheckedThinRelay(
        sock,
        main_tx,
        audit,
        budget=budget,
        endpoint='/v1/responses',
        retries=retries,
        retry_backoffs=retry_backoffs,
        sleep=(lambda _s: None) if sleep is None else sleep,
        route_state_path=state_path,
        model_gateways=gateways or None,
    )
    relay.handler_errors = handler_errors
    return relay, budget, sock, audit


def test_gen2_thin_pre_first_packet_empty_and_sse_error_retry_and_status(tmp_path):
    from tempfile import TemporaryDirectory
    from integrations.gen2_thin.model_relay import serve

    with TemporaryDirectory(prefix='r142-', dir='/tmp') as sock_dir:
        # 1. Normal route: empty 200 SSE retries cleanly and returns non-terminal 502 (no budget.terminal, 0 unknown cost)
        main_empty = _ScriptedTransport([lambda: _ScriptedResp(200, [])])
        relay, budget, sock, audit = _make_thin_relay(tmp_path, 'm1', main_empty, retries=1, sock_dir=sock_dir)
        with serve(relay):
            st, raw = _thin_post(sock, '/v1/responses', {'model': 'gpt-6.2-astra', 'stream': True, 'input': 'hi'})
        assert relay.handler_errors == []
        assert st == 502 and json.loads(raw)['error']['code'] == 'upstream_disconnected'
        assert main_empty.calls == 2
        assert budget.status()['terminal'] is None
        assert budget.status()['unknown'] == 0.0
        row = json.loads(audit.read_text().splitlines()[-1])
        assert row['upstream_status'] == 200 and row['upstream_error_detail'] == 'http_200_empty_sse'

        # 2. Normal route: chunked SSE event: error breaks immediately without hanging, redacts secrets, and retries to 200
        secret_key = 'sk-supersecretkey123456789'
        sse_err_chunks = [
            b'event: error\n',
            f'data: {{"type":"error","error":{{"type":"api_error","message":"upstream_sse_error {secret_key}"}}}}\n\n'.encode('utf-8'),
        ]
        main_recover = _ScriptedTransport(
            [
                lambda: _ScriptedResp(200, sse_err_chunks, fail_after_chunks=AssertionError('must stop on complete SSE error frame')),
                lambda: _ScriptedResp(200, [b': keepalive\n\nevent: ping\ndata: {"type":"ping"}\n\n', _thin_sse_responses('gpt-6.2-astra')]),
            ],
            key=secret_key,
        )
        relay2, budget2, sock2, _ = _make_thin_relay(tmp_path, 'm2', main_recover, retries=1, sock_dir=sock_dir)
        with serve(relay2):
            st2, raw2 = _thin_post(sock2, '/v1/responses', {'model': 'gpt-6.2-astra', 'stream': True, 'input': 'hi'})
        assert relay2.handler_errors == []
        assert st2 == 200 and b'response.completed' in raw2
        assert main_recover.calls == 2
        assert budget2.status()['terminal'] is None

        # 3. JSON-escaped / unicode-escaped secret key in SSE error & HTTP error is fully redacted in audit log
        special_secret = 'k"ey\\with/slash'
        json_escaped = json.dumps(special_secret)[1:-1]
        slash_escaped = json_escaped.replace('/', r'\/')
        unicode_escaped = r'k\u0022ey\\with/slash'
        sse_escaped = (
            b'event: error\n'
            + f'data: {{"type":"error","error":{{"message":"leaked {json_escaped} and {slash_escaped} and {unicode_escaped}"}}}}\n\n'.encode('utf-8')
        )
        main_err_all = _ScriptedTransport([lambda: _ScriptedResp(200, [sse_escaped])], key=special_secret)
        relay3, budget3, sock3, audit3 = _make_thin_relay(tmp_path, 'm3', main_err_all, retries=0, sock_dir=sock_dir)
        with serve(relay3):
            st3, raw3 = _thin_post(sock3, '/v1/responses', {'model': 'gpt-6.2-astra', 'stream': True, 'input': 'hi'})
        assert relay3.handler_errors == []
        assert st3 == 502 and json.loads(raw3)['error']['code'] == 'upstream_disconnected'
        assert budget3.status()['terminal'] is None
        audit3_text = audit3.read_text()
        for leaked in (special_secret, json_escaped, slash_escaped, unicode_escaped):
            assert leaked not in audit3_text
        row3 = json.loads(audit3_text.splitlines()[-1])
        assert row3['upstream_error_detail'].startswith('http_200_sse_error:') and '[REDACTED]' in row3['upstream_error_detail']


def test_gen2_thin_frame_validation_response_failed_same_chunk_mismatch_and_truncated_eof(tmp_path):
    from tempfile import TemporaryDirectory
    from integrations.gen2_thin.model_relay import serve

    with TemporaryDirectory(prefix='r142-', dir='/tmp') as sock_dir:
        # 1. First frame response.failed carrying VALID model must NOT return 200 (must return 502 upstream_disconnected)
        failed_with_valid_model = (
            b'event: response.failed\n'
            b'data: {"type":"response.failed","response":{"id":"r_fail","model":"gpt-6.2-astra","status":"failed","error":{"message":"backend failure"}}}\n\n'
        )
        tx_failed = _ScriptedTransport([lambda: _ScriptedResp(200, [failed_with_valid_model])])
        r_fail, b_fail, s_fail, a_fail = _make_thin_relay(tmp_path, 'rf', tx_failed, retries=0, sock_dir=sock_dir)
        with serve(r_fail):
            st_f, raw_f = _thin_post(s_fail, '/v1/responses', {'model': 'gpt-6.2-astra', 'stream': True, 'input': 'hi'})
        assert r_fail.handler_errors == []
        assert st_f == 502 and json.loads(raw_f)['error']['code'] == 'upstream_disconnected'
        assert b_fail.status()['terminal'] is None
        assert json.loads(a_fail.read_text().splitlines()[-1])['upstream_error_detail'].startswith('http_200_sse_error:')

        # 2. Same read1() chunk containing [wrong-model frame, valid-model frame] must trigger 409 route_mismatch immediately
        mixed_chunk = (
            b'data: {"type":"response.created","response":{"id":"r_bad","model":"wrong-model"}}\n\n'
            b'data: {"type":"response.completed","response":{"id":"r_bad","model":"gpt-6.2-astra","usage":{"input_tokens":5,"output_tokens":5}}}\n\n'
        )
        tx_mixed = _ScriptedTransport([lambda: _ScriptedResp(200, [mixed_chunk])])
        r_mix, b_mix, s_mix, _ = _make_thin_relay(tmp_path, 'mx', tx_mixed, retries=2, sock_dir=sock_dir)
        with serve(r_mix):
            st_m, raw_m = _thin_post(s_mix, '/v1/responses', {'model': 'gpt-6.2-astra', 'stream': True, 'input': 'hi'})
        assert r_mix.handler_errors == []
        assert st_m == 409 and json.loads(raw_m)['error']['code'] == 'route_mismatch'
        assert tx_mixed.calls == 1
        assert b_mix.status()['terminal'] == 'route_mismatch'

        # 3. Truncated EOF lacking SSE frame separator (\n\n) must NOT return 200 even with valid model
        truncated = b'data: {"type":"response.created","response":{"id":"r_trunc","model":"gpt-6.2-astra"}}\n'
        tx_trunc = _ScriptedTransport([lambda: _ScriptedResp(200, [truncated])])
        r_tr, b_tr, s_tr, a_tr = _make_thin_relay(tmp_path, 'tr', tx_trunc, retries=0, sock_dir=sock_dir)
        with serve(r_tr):
            st_t, raw_t = _thin_post(s_tr, '/v1/responses', {'model': 'gpt-6.2-astra', 'stream': True, 'input': 'hi'})
        assert r_tr.handler_errors == []
        assert st_t == 502 and json.loads(raw_t)['error']['code'] == 'upstream_disconnected'
        assert b_tr.status()['terminal'] is None
        assert json.loads(a_tr.read_text().splitlines()[-1])['upstream_error_detail'] == 'http_200_truncated_sse'


def test_gen2_thin_budget_settlement_with_usage_and_release_before_backoff(tmp_path):
    from tempfile import TemporaryDirectory
    from integrations.gen2_thin.model_relay import serve

    with TemporaryDirectory(prefix='r142-', dir='/tmp') as sock_dir:
        # 1. Missing-model SSE stream carrying usage must NOT settle to 0:
        #    - complete usage prices into spent > 0; partial usage falls back to unknown > 0;
        #    - alt-worker with usage does NOT refund call cap.
        delta_only = b'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":150}}\n\n'
        resp_usage_no_model = (
            b'data: {"type":"response.completed","response":{"id":"r_u","status":"completed","usage":{"input_tokens":100,"output_tokens":50}}}\n\n'
        )
        resp_partial_usage_no_model = (
            b'data: {"type":"response.completed","response":{"id":"r_p","status":"completed","usage":{"output_tokens":50}}}\n\n'
        )
        tx_main_usage = _ScriptedTransport([
            lambda: _ScriptedResp(200, [resp_usage_no_model]),
            lambda: _ScriptedResp(200, [resp_partial_usage_no_model]),
        ])
        tx_alt_usage = _ScriptedTransport([lambda: _ScriptedResp(200, [delta_only])])
        r_u, b_u, s_u, _ = _make_thin_relay(tmp_path, 'bu', tx_main_usage, tx_alt_usage, retries=0, sock_dir=sock_dir)
        with serve(r_u):
            st_a, raw_a = _thin_post(
                s_u,
                '/v1/messages',
                {'model': 'claude-fable-5-2', 'max_tokens': 128, 'stream': True, 'messages': [{'role': 'user', 'content': 'hi'}]},
                {'X-RSI-Caller-Role': 'director'},
            )
            assert st_a == 503 and json.loads(raw_a)['error']['code'] == 'alt_worker_unavailable'
            assert r_u.route_call_counts()['claude-fable-5-2'] == 1
            assert r_u.route_transient_refund_counts().get('claude-fable-5-2', 0) == 0

            st_m, raw_m = _thin_post(s_u, '/v1/responses', {'model': 'gpt-6.2-astra', 'stream': True, 'input': 'hi'})
            assert st_m == 502 and json.loads(raw_m)['error']['code'] == 'upstream_disconnected'
            assert b_u.status()['spent'] > 0.0 and b_u.status()['unknown'] == 0.0

            st_p, raw_p = _thin_post(s_u, '/v1/responses', {'model': 'gpt-6.2-astra', 'stream': True, 'input': 'hi'})
            assert st_p == 502 and json.loads(raw_p)['error']['code'] == 'upstream_disconnected'
            assert b_u.status()['unknown'] > 0.0  # partial usage falls back to reserved unknown cost, never 0
        assert r_u.handler_errors == []

        # 2. Reservation ticket must be settled & released BEFORE entering backoff sleep so concurrent requests succeed
        #    even when max_cost_usd only fits 1 reservation at a time.
        reserved_during_sleep: list[float] = []
        concurrent_result: list[tuple[int, bytes]] = []
        tx_backoff = _ScriptedTransport([
            lambda: _ScriptedResp(200, []),
            lambda: _ScriptedResp(200, [_thin_sse_responses('gpt-6.2-astra')]),
            lambda: _ScriptedResp(200, [_thin_sse_responses('gpt-6.2-astra')]),
        ])
        budget_box: dict = {}
        sock_box: dict = {}

        def _sleep_probe(delay):
            reserved_during_sleep.append(budget_box['b'].status()['reserved'])
            if not concurrent_result:
                concurrent_result.append(
                    _thin_post(sock_box['s'], '/v1/responses', {'model': 'gpt-6.2-astra', 'stream': True, 'input': 'peer'})
                )

        # Reserve upper bound for small input + 16384 max_output_tokens at $1/$2 per 1M is ~$0.034; $0.05 fits 1, NOT 2!
        r_sl, b_sl, s_sl, _ = _make_thin_relay(
            tmp_path,
            'sl',
            tx_backoff,
            retries=1,
            sock_dir=sock_dir,
            max_cost_usd='0.05',
            retry_backoffs=(0.01,),
            sleep=_sleep_probe,
        )
        budget_box['b'] = b_sl
        sock_box['s'] = s_sl
        with serve(r_sl):
            st_first, raw_first = _thin_post(s_sl, '/v1/responses', {'model': 'gpt-6.2-astra', 'stream': True, 'input': 'hi'})
        assert r_sl.handler_errors == []
        assert reserved_during_sleep == [0.0]
        assert st_first == 200 and b'response.completed' in raw_first
        assert len(concurrent_result) == 1 and concurrent_result[0][0] == 200
        assert b_sl.status()['terminal'] is None


def test_gen2_thin_real_model_mismatch_remains_409_and_respects_non_terminal(tmp_path):
    from tempfile import TemporaryDirectory
    from integrations.gen2_thin.model_relay import serve

    with TemporaryDirectory(prefix='r142-', dir='/tmp') as sock_dir:
        # Normal route: observed.model != accepted -> terminal 409 route_mismatch without retry
        main_wrong = _ScriptedTransport([lambda: _ScriptedResp(200, [_thin_sse_responses('wrong-model')])])
        alt_wrong = _ScriptedTransport([lambda: _ScriptedResp(200, [_thin_sse_anthropic('wrong-alt-model')])])
        relay, budget, sock, _ = _make_thin_relay(tmp_path, 'mm', main_wrong, alt_wrong, retries=2, sock_dir=sock_dir)
        with serve(relay):
            # First test alt-worker real mismatch -> 409 route_mismatch, non-terminal, NOT retried, NOT refunded
            st_alt, raw_alt = _thin_post(
                sock,
                '/v1/messages',
                {'model': 'claude-fable-5-2', 'max_tokens': 128, 'stream': True, 'messages': [{'role': 'user', 'content': 'hi'}]},
                {'X-RSI-Caller-Role': 'director'},
            )
            assert st_alt == 409 and json.loads(raw_alt)['error']['code'] == 'route_mismatch'
            assert alt_wrong.calls == 1
            assert relay.route_call_counts()['claude-fable-5-2'] == 1
            assert relay.route_transient_refund_counts().get('claude-fable-5-2', 0) == 0
            assert budget.status()['terminal'] is None

            # Next test normal route real mismatch -> 409 route_mismatch, terminal=True, NOT retried
            st_main, raw_main = _thin_post(sock, '/v1/responses', {'model': 'gpt-6.2-astra', 'stream': True, 'input': 'hi'})
            assert st_main == 409 and json.loads(raw_main)['error']['code'] == 'route_mismatch'
            assert main_wrong.calls == 1
            assert budget.status()['terminal'] == 'route_mismatch'
        assert relay.handler_errors == []


def test_gen2_thin_alt_worker_transient_refund_durable_cap_and_503_boundary(tmp_path, monkeypatch):
    from tempfile import TemporaryDirectory
    from integrations.gen2_thin import model_relay as thin_mr
    from integrations.gen2_thin.model_relay import GatewayTransport, serve

    state_path = tmp_path / 'alt-worker-state.json'
    state_path.write_text(json.dumps({'token': 't' * 48, 'calls': {}}), encoding='utf-8')
    os.chmod(state_path, 0o600)

    sse_err = b'event: error\ndata: {"type":"error","error":{"type":"api_error","message":"upstream_sse_error"}}\n\n'
    alt_ok = _thin_sse_anthropic('claude-fable-5-2')
    main_noop = _ScriptedTransport([lambda: _ScriptedResp(200, [_thin_sse_responses('gpt-6.2-astra')])])
    req_alt = {'model': 'claude-fable-5-2', 'max_tokens': 128, 'stream': True, 'messages': [{'role': 'user', 'content': 'hi'}]}

    with TemporaryDirectory(prefix='r142-', dir='/tmp') as sock_dir:
        # Relay 1:
        # - Req 1: attempt 1 gets 200 SSE event: error (0 token, refund #1), attempt 2 gets 200 OK -> calls=1, refunds=1
        # - Req 2: attempt 1 gets pre-first-packet ConnectionResetError (refund #2), attempt 2 gets 200 OK -> calls=2, refunds=2
        alt_tx1 = _ScriptedTransport([
            lambda: _ScriptedResp(200, [sse_err]),
            lambda: _ScriptedResp(200, [alt_ok]),
            ConnectionResetError('upstream dropped before first byte'),
            lambda: _ScriptedResp(200, [alt_ok]),
        ])
        r1, b1, sock1, _ = _make_thin_relay(tmp_path, 'r1', main_noop, alt_tx1, retries=1, state_path=state_path, max_calls=3, sock_dir=sock_dir)
        with serve(r1):
            st1, body1 = _thin_post(sock1, '/v1/messages', req_alt, {'X-RSI-Caller-Role': 'director'})
            assert st1 == 200 and b'message_stop' in body1
            assert r1.route_call_counts()['claude-fable-5-2'] == 1
            assert r1.route_transient_refund_counts()['claude-fable-5-2'] == 1

            st2, body2 = _thin_post(sock1, '/v1/messages', req_alt, {'X-RSI-Caller-Role': 'director'})
            assert st2 == 200 and b'message_stop' in body2
            assert r1.route_call_counts()['claude-fable-5-2'] == 2
            assert r1.route_transient_refund_counts()['claude-fable-5-2'] == 2
            assert b1.status()['terminal'] is None
        assert r1.handler_errors == []

        persisted = json.loads(state_path.read_text(encoding='utf-8'))
        assert persisted['token'] == 't' * 48
        assert persisted['calls']['claude-fable-5-2'] == 2
        assert persisted['transient_refunds']['claude-fable-5-2'] == 2
        assert state_path.stat().st_mode & 0o777 == 0o600

        # Relay 2 (simulated Host restart loading the same alt-worker-state.json, retries=2):
        # Refund cap (2) already exhausted -> attempt 1 empty SSE permanently charges call #3;
        # internal retry sees cap reached, does NOT loop/burn extra global request slot, and returns 503 (NOT 429)!
        # Subsequent new request is blocked before upstream with 429 alt_worker_call_cap_reached!
        alt_tx2 = _ScriptedTransport([lambda: _ScriptedResp(200, [])])
        r2, b2, sock2, _ = _make_thin_relay(tmp_path, 'r2', main_noop, alt_tx2, retries=2, state_path=state_path, max_calls=3, sock_dir=sock_dir)
        assert r2.route_call_counts()['claude-fable-5-2'] == 2
        assert r2.route_transient_refund_counts()['claude-fable-5-2'] == 2
        with serve(r2):
            st3, body3 = _thin_post(sock2, '/v1/messages', req_alt, {'X-RSI-Caller-Role': 'director'})
            assert st3 == 503 and json.loads(body3)['error']['code'] == 'alt_worker_unavailable'
            assert alt_tx2.calls == 1
            assert b2.status()['requests'] == 1  # did not reserve a doomed retry slot
            assert r2.route_call_counts()['claude-fable-5-2'] == 3
            assert r2.route_transient_refund_counts()['claude-fable-5-2'] == 2
            assert b2.status()['terminal'] is None

            st4, body4 = _thin_post(sock2, '/v1/messages', req_alt, {'X-RSI-Caller-Role': 'director'})
            assert st4 == 429 and json.loads(body4)['error']['code'] == 'alt_worker_call_cap_reached'
            assert alt_tx2.calls == 1  # never hit upstream after cap reached
        assert r2.handler_errors == []

        # Persistence fail-closed (Finding 3): if writing alt-worker-state.json fails (ENOSPC/EACCES),
        # refund_transient_attempt MUST fail closed (no refund) and charge_upstream_attempt MUST fail closed (503, no upstream hit).
        persist_path = tmp_path / 'alt-failclosed.json'
        alt_tx_fc = _ScriptedTransport([lambda: _ScriptedResp(200, [])])
        r_fc, _, sock_fc, _ = _make_thin_relay(tmp_path, 'fc', main_noop, alt_tx_fc, retries=0, state_path=persist_path, max_calls=3, sock_dir=sock_dir)
        orig_atomic_line = thin_mr.atomic_line
        fail_writes = {'on': False}

        def _flaky_atomic_line(path, obj):
            if fail_writes['on'] and Path(path) == persist_path:
                raise OSError('No space left on device')
            return orig_atomic_line(path, obj)

        monkeypatch.setattr(thin_mr, 'atomic_line', _flaky_atomic_line)
        # Charge succeeds (writes calls=1), then write fails on refund -> refund MUST NOT happen
        gw_fc = r_fc.model_gateways['claude-fable-5-2']
        assert r_fc.charge_upstream_attempt('claude-fable-5-2', gw_fc) is True
        assert r_fc.route_call_counts()['claude-fable-5-2'] == 1
        fail_writes['on'] = True
        assert r_fc.refund_transient_attempt('claude-fable-5-2', gw_fc) is False
        assert r_fc.route_call_counts()['claude-fable-5-2'] == 1
        assert r_fc.route_transient_refund_counts().get('claude-fable-5-2', 0) == 0
        # Charge during disk failure MUST fail closed with 503 without hitting upstream or mutating calls
        with serve(r_fc):
            st_fc, body_fc = _thin_post(sock_fc, '/v1/messages', req_alt, {'X-RSI-Caller-Role': 'director'})
        assert st_fc == 503 and json.loads(body_fc)['error']['code'] == 'alt_worker_unavailable'
        assert alt_tx_fc.calls == 0
        assert r_fc.route_call_counts()['claude-fable-5-2'] == 1
        assert r_fc.handler_errors == []
        monkeypatch.setattr(thin_mr, 'atomic_line', orig_atomic_line)

        # P2-02 boundary 1: Pre-stream HTTP 503 (TRANSIENT_HTTP_STATUSES) refunds within durable cap (0-token confirmed)
        alt_http503 = _ScriptedTransport([
            lambda: _ScriptedResp(503, [b'upstream unavailable'], content_type='text/plain'),
            lambda: _ScriptedResp(200, [alt_ok]),
        ])
        r3, _, sock3, _ = _make_thin_relay(tmp_path, 'r3', main_noop, alt_http503, retries=1, max_calls=2, sock_dir=sock_dir)
        with serve(r3):
            st5, _ = _thin_post(sock3, '/v1/messages', req_alt, {'X-RSI-Caller-Role': 'director'})
            assert st5 == 200
            assert alt_http503.calls == 2
            assert r3.route_call_counts()['claude-fable-5-2'] == 1
            assert r3.route_transient_refund_counts().get('claude-fable-5-2', 0) == 1
        assert r3.handler_errors == []

        # Plan A boundary 2: REAL TCP loopback socket mid-stream drop AFTER started=True does NOT refund & raises 0 thread errors
        first_chunk = (
            'event: message_start\n'
            f'data: {json.dumps({"type": "message_start", "message": {"id": "msg_mid", "model": "claude-fable-5-2", "usage": {"input_tokens": 50, "output_tokens": 1}}})}\n\n'
        ).encode('utf-8')
        real_hits = [0]

        class _MidDropServer(GatewayHandler):
            def do_POST(self):
                real_hits[0] += 1
                self.rfile.read(int(self.headers.get('Content-Length', '0')))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Transfer-Encoding', 'chunked')
                self.end_headers()
                self.wfile.write(f'{len(first_chunk):x}\r\n'.encode() + first_chunk + b'\r\n')
                self.wfile.flush()
                # Abruptly drop socket without terminating chunked encoding
                self.connection.close()

        with running(ThreadingHTTPServer(('127.0.0.1', 0), _MidDropServer)) as gw_srv:
            real_tx = GatewayTransport(f'http://127.0.0.1:{gw_srv.server_port}', 'sk-real-mid-drop-key', auth_header='x-api-key')
            r4, b4, sock4, _ = _make_thin_relay(tmp_path, 'r4', main_noop, real_tx, retries=1, max_calls=3, sock_dir=sock_dir)
            with serve(r4):
                st6, body6 = _thin_post(sock4, '/v1/messages', req_alt, {'X-RSI-Caller-Role': 'director'})
                assert st6 == 200 and b'msg_mid' in body6
                assert real_hits[0] == 1  # never retried after started=True
                assert r4.route_call_counts()['claude-fable-5-2'] == 1
                assert r4.route_transient_refund_counts().get('claude-fable-5-2', 0) == 0
                assert b4.status()['terminal'] is None
            assert r4.handler_errors == []
