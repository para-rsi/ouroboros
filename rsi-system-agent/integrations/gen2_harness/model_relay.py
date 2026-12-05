"""Host-only model gateway with stdin credentials and streaming HTTP over Unix sockets."""
import argparse
from contextlib import closing, contextmanager, nullcontext, suppress
from http import client
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path
from posixpath import normpath
import os
import select
import socket
from socketserver import ThreadingUnixStreamServer
from threading import Event, Lock, Thread
import time
from urllib.parse import unquote, urlsplit

from .ledger import write_json
from .relay_stream import StreamUsage

ENDPOINTS = {'/v1/responses', '/v1/chat/completions', '/v1/messages'}
HOP_HEADERS = set('connection keep-alive proxy-connection proxy-authenticate proxy-authorization '
                  'te trailer transfer-encoding upgrade'.split())


def forwarded(headers, drop):
    excluded = HOP_HEADERS | drop | {name.strip().lower() for value in headers.get_all('Connection', ())
                                     for name in value.split(',')}
    return [(name, value) for name, value in headers.items() if name.lower() not in excluded]


def tool_names(tools, prefix=''):
    for tool in tools:
        if tool.get('type') == 'namespace':
            yield from tool_names(tool['tools'], prefix + tool['name'] + '.')
        else:
            yield prefix + (tool.get('name') or tool['type'])


def disabled_tool(name):
    leaf = name.rsplit('.', 1)[-1]
    return leaf.startswith(('mcp__', 'multi_agent', 'web_search')) or 'funes' in name.lower()


@contextmanager
def cancel_on_disconnect(downstream, response):
    """Interrupt a stalled upstream read if the downstream connection closes."""
    cancelled = Event()
    stop, wake = socket.socketpair()
    with socket.socket(fileno=os.dup(response.fileno())) as upstream, stop, wake:
        poll = select.poll()
        poll.register(downstream, select.POLLHUP | select.POLLERR)
        poll.register(stop, select.POLLIN)

        def watch():
            if downstream.fileno() in dict(poll.poll()):
                cancelled.set()
                with suppress(OSError):
                    upstream.shutdown(socket.SHUT_RDWR)

        thread = Thread(target=watch, daemon=True)
        thread.start()
        try:
            yield cancelled
        finally:
            wake.sendall(b'x')
            thread.join()


class RelayHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    timeout = 480

    def log_message(self, *_):
        pass

    def parse_request(self):
        if not super().parse_request():
            return False
        self.close_connection = True
        self.started = time.monotonic()
        self.started_at = time.time()
        path, _, query = self.path.partition('?')
        normalized = normpath('/' + unquote(path).lstrip('/')) if path.startswith('/') else ''
        self.endpoint = normalized if normalized in ENDPOINTS else None
        self.query = '?' + query if query else ''
        if self.command == 'POST' and self.endpoint:
            return True
        self.reject(403)
        self.audit(403)
        return False

    def reject(self, status):
        with suppress(OSError):
            self.send_response_only(status)
            self.send_header('Connection', 'close')
            self.send_header('Content-Length', '0')
            self.end_headers()

    def do_POST(self):
        status, request_id, received, sent = 400, None, 0, 0
        started_response = clean = False
        cancelled = None
        observed = StreamUsage(self.endpoint)
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length < 0 or self.headers.get('Transfer-Encoding'):
                raise ValueError('unsupported request framing')
            body = self.rfile.read(length)
            received = len(body)
            if received != length:
                raise ValueError('incomplete request')
            if self.server.tool_inventory:
                try:
                    names = sorted(set(tool_names(json.loads(body)['tools'])))
                    if not names or any(disabled_tool(name) for name in names):
                        raise ValueError('unexpected Codex tools')
                except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
                    status = 403
                    self.reject(status)
                    return
                with self.server.audit_lock:
                    write_json(self.server.tool_inventory, names)
            status = 502
            headers = dict(forwarded(self.headers, {'authorization', 'x-api-key', 'host', 'expect', 'content-length',
                                                    'accept-encoding'}))
            with closing(self.server.connect()) as upstream:
                upstream.request('POST', self.endpoint + self.query, body, {**headers, **self.server.auth, 'Connection': 'close'})
                with upstream.getresponse() as response:
                    status = response.status
                    request_id = response.getheader('x-request-id') or response.getheader('request-id')
                    sse = status == 200 and 'text/event-stream' in response.getheader('Content-Type', '').lower()
                    chunked = response.chunked and self.request_version == 'HTTP/1.1'
                    drop = {'content-length'} if response.chunked else set()
                    started_response = True
                    self.send_response_only(status)
                    for name, value in forwarded(response.headers, drop):
                        self.send_header(name, value)
                    self.send_header('Connection', 'close')
                    if chunked:
                        self.send_header('Transfer-Encoding', 'chunked')
                    self.end_headers()
                    guard = cancel_on_disconnect(self.connection, response) if sse and not response.isclosed() else nullcontext()
                    with guard as cancelled:
                        # read1 returns available data for every upstream HTTP framing, even mid-event.
                        while data := response.read1(65536):
                            self.wfile.write(f'{len(data):x}\r\n'.encode() + data + b'\r\n' if chunked else data)
                            sent += len(data)
                            if sse:
                                observed.feed(data)
                    if chunked:
                        self.wfile.write(b'0\r\n\r\n')
                    clean = not response.length and not (cancelled and cancelled.is_set())
        except (OSError, ValueError, client.HTTPException):
            if not started_response:
                self.reject(status)
        finally:
            report = observed.receipt(clean)
            if not report['stream_complete'] and cancelled and cancelled.is_set():
                report['client_disconnected'] = True
            self.audit(status, request_id, received, sent, report)

    def audit(self, status, request_id=None, received=0, sent=0, observed=None):
        key = self.server.key
        row = dict(timestamp=time.time(), request_started_at=self.started_at,
                   method=self.command.replace(key, '[redacted]'), path=self.endpoint,
                   status=status, elapsed_ms=round((time.monotonic() - self.started) * 1000),
                   upstream_request_id=request_id.replace(key, '[redacted]') if request_id else None,
                   request_bytes=received, response_bytes=sent)
        if observed:
            for name in ('upstream_response_id', 'upstream_model'):
                value = observed[name]
                observed[name] = value[:512].replace(key, '[redacted]') if value else None
        row.update(observed or StreamUsage(self.endpoint).receipt(False))
        with self.server.audit_lock, self.server.audit_log.open('a', encoding='utf-8') as log:
            log.write(json.dumps(row) + '\n')


class ModelRelay(ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, path: Path, upstream: str, auth_header: str, key: str, audit_log: Path, *, tool_inventory=None):
        url = urlsplit(upstream)
        if (url.scheme not in ('http', 'https') or not url.hostname or url.username is not None
                or url.path not in ('', '/') or url.query or url.fragment):
            raise ValueError('upstream must be an HTTP(S) origin')
        if not key or not key.isascii() or not key.isprintable() or auth_header not in ('bearer', 'x-api-key'):
            raise ValueError('expected a printable API key and supported auth header')
        connection = client.HTTPSConnection if url.scheme == 'https' else client.HTTPConnection
        port = url.port
        self.connect = lambda: connection(url.hostname, port, timeout=480)
        self.key = key
        self.auth = {'Authorization': 'Bearer ' + key} if auth_header == 'bearer' else {'x-api-key': key}
        self.audit_log, self.audit_lock = audit_log, Lock()
        self.tool_inventory = tool_inventory
        if path.is_socket():
            with socket.socket(socket.AF_UNIX) as probe:
                probe.settimeout(1)
                try:
                    probe.connect(str(path))
                except ConnectionRefusedError:
                    path.unlink()
                else:
                    raise FileExistsError('relay socket already live')
        super().__init__(str(path), RelayHandler)
        if tool_inventory is not None:
            write_json(tool_inventory, [])
            write_json(tool_inventory.with_suffix('.producer.json'), {'socket': str(path.resolve())})

    def server_bind(self):
        super().server_bind()
        Path(self.server_address).chmod(0o600)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--socket', type=Path, required=True)
    parser.add_argument('--upstream', required=True)
    parser.add_argument('--auth-header', choices=('bearer', 'x-api-key'), required=True)
    parser.add_argument('--audit-log', type=Path, required=True)
    parser.add_argument('--codex-tools-json', type=Path, help='Publish the validated tools from a dedicated Codex relay')
    parser.add_argument('--ready-file', type=Path)
    args = parser.parse_args()
    with open(0, 'rb', buffering=0) as stdin:
        key = stdin.readline().rstrip(b'\r\n').decode('ascii', errors='replace')
    with ModelRelay(args.socket, args.upstream, args.auth_header, key, args.audit_log,
                    tool_inventory=args.codex_tools_json) as relay:
        try:
            if args.ready_file:
                args.ready_file.write_text('READY\n', encoding='ascii')
            else:
                print('READY', flush=True)
            relay.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            args.socket.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
