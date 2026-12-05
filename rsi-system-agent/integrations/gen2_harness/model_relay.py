"""Host-only model gateway with stdin credentials and streaming HTTP over Unix sockets."""
import argparse
from contextlib import closing, suppress
from http import client
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path
from posixpath import normpath
import socket
from socketserver import ThreadingUnixStreamServer
from threading import Lock
import time
from urllib.parse import unquote, urlsplit

ENDPOINTS = {'/v1/responses', '/v1/chat/completions', '/v1/messages'}
HOP_HEADERS = set('connection keep-alive proxy-connection proxy-authenticate proxy-authorization '
                  'te trailer transfer-encoding upgrade'.split())


def forwarded(headers, drop):
    excluded = HOP_HEADERS | drop | {name.strip().lower() for value in headers.get_all('Connection', ())
                                     for name in value.split(',')}
    return [(name, value) for name, value in headers.items() if name.lower() not in excluded]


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
        started_response = False
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length < 0 or self.headers.get('Transfer-Encoding'):
                raise ValueError('unsupported request framing')
            body = self.rfile.read(length)
            received = len(body)
            if received != length:
                raise ValueError('incomplete request')
            status = 502
            headers = dict(forwarded(self.headers, {'authorization', 'x-api-key', 'host', 'expect', 'content-length'}))
            with closing(self.server.connect()) as upstream:
                upstream.request('POST', self.endpoint + self.query, body, {**headers, **self.server.auth, 'Connection': 'close'})
                with upstream.getresponse() as response:
                    status, request_id = response.status, response.getheader('x-request-id')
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
                    # read1 returns available data for every upstream HTTP framing, even mid-event.
                    while data := response.read1(65536):
                        self.wfile.write(f'{len(data):x}\r\n'.encode() + data + b'\r\n' if chunked else data)
                        sent += len(data)
                    if chunked:
                        self.wfile.write(b'0\r\n\r\n')
        except (OSError, ValueError, client.HTTPException):
            if not started_response:
                self.reject(status)
        finally:
            self.audit(status, request_id, received, sent)

    def audit(self, status, request_id=None, received=0, sent=0):
        key = self.server.key
        row = dict(timestamp=time.time(), method=self.command.replace(key, '[redacted]'), path=self.endpoint,
                   status=status, elapsed_ms=round((time.monotonic() - self.started) * 1000),
                   upstream_request_id=request_id.replace(key, '[redacted]') if request_id else None,
                   request_bytes=received, response_bytes=sent)
        with self.server.audit_lock, self.server.audit_log.open('a', encoding='utf-8') as log:
            log.write(json.dumps(row) + '\n')


class ModelRelay(ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, path: Path, upstream: str, auth_header: str, key: str, audit_log: Path):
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

    def server_bind(self):
        super().server_bind()
        Path(self.server_address).chmod(0o600)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--socket', type=Path, required=True)
    parser.add_argument('--upstream', required=True)
    parser.add_argument('--auth-header', choices=('bearer', 'x-api-key'), required=True)
    parser.add_argument('--audit-log', type=Path, required=True)
    parser.add_argument('--ready-file', type=Path)
    args = parser.parse_args()
    with open(0, 'rb', buffering=0) as stdin:
        key = stdin.readline().rstrip(b'\r\n').decode('ascii', errors='replace')
    with ModelRelay(args.socket, args.upstream, args.auth_header, key, args.audit_log) as relay:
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
