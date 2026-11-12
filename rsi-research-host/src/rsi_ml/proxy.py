"""Opaque CONNECT forwarding; model traffic and public packages keep separate proxies."""
from pathlib import Path
import ipaddress
import json
import select
import socket
import socketserver
import sys
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

B = Path(__file__).resolve().parents[2]
OPENAI = {'chatgpt.com', 'auth.openai.com', 'api.openai.com'}
PUBLIC = set()  # Acceptance tasks are preinstalled; no research internet.
PRIVATE_SUFFIX = ('.rsi', '.local', '.internal')
LOCK = threading.Lock()


def private_target(host):
    """Sandbox must not reach this host's own or internal services by name or IP."""
    host = (host or '').lower().rstrip('.')
    if host == 'localhost' or host.endswith(PRIVATE_SUFFIX):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved


class Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        line = self.rfile.readline(8192)
        try:
            method, target, _ = line.decode('ascii').strip().split(' ', 2)
            if method == 'CONNECT':
                host, port = target.rsplit(':', 1)
                port = int(port)
            else:
                parsed = urlsplit(target)
                host, port = parsed.hostname, parsed.port or 80
                if parsed.username or parsed.password:
                    return
            host = (host or '').lower().rstrip('.')
        except (ValueError, UnicodeError):
            return
        headers = bytearray()
        while True:
            h = self.rfile.readline(8192)
            if not h or h == b'\r\n':
                break
            headers.extend(h)
        if method == 'POST' and host == 'model.rsi' and hasattr(self.server, 'model_gateway'):
            values = {}
            for item in headers.split(b'\r\n'):
                if b':' in item:
                    name, value = item.decode().split(':', 1)
                    values[name.lower()] = value.strip()
            body = self.rfile.read(int(values.get('content-length', 0)))
            forwarded = {k: v for k, v in values.items() if k in ('content-type', 'anthropic-version', 'anthropic-beta')}
            gateway = self.server.model_gateway
            forwarded['X-RSI-Owner'] = gateway['owner']
            url = 'http://127.0.0.1:' + str(gateway['port']) + urlsplit(target).path
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                try:
                    remote = opener.open(urllib.request.Request(url, data=body, headers=forwarded), timeout=130)
                except urllib.error.HTTPError as error:
                    remote = error
                self.wfile.write(('HTTP/1.1 ' + str(remote.status) + ' Response\r\nContent-Type: ' +
                    remote.headers.get('Content-Type', 'text/event-stream') + '\r\nConnection: close\r\n\r\n').encode())
                with remote:
                    for row in remote:
                        self.wfile.write(row)
                        self.wfile.flush()
            except (OSError, urllib.error.URLError):
                return
            return
        if method=='POST' and host=='gpu52.rsi' and hasattr(self.server,'remote_gpu'):
            try:
                lengths=[int(h.split(b':',1)[1]) for h in headers.split(b'\r\n') if h.lower().startswith(b'content-length:')]
                size=lengths[0] if lengths else 0
                if not 0<size<=1048576:raise ValueError('Invalid GPU control request size')
                result=self.server.remote_gpu.handle(json.loads(self.rfile.read(size)))
            except (ValueError,IndexError) as e:result={'ok':False,'error':str(e)}
            body=json.dumps(result).encode()
            self.wfile.write(b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: '+str(len(body)).encode()+b'\r\nConnection: close\r\n\r\n'+body)
            return
        open_internet = (host in getattr(self.server, 'public_hosts', PUBLIC)
                         or getattr(self.server, 'allow_all_public', False)) and not private_target(host)
        upstream_port = 17890 if host in OPENAI else 17891 if open_internet else None
        allowed = upstream_port is not None and port in [80, 443]
        with LOCK:
            with (getattr(self.server, 'evidence_dir', B/'evidence'/self.server.run)/'network.jsonl').open('a') as log:
                log.write(json.dumps(dict(epoch=time.time(), host=host, port=port,
                                          allowed=allowed, upstream_port=upstream_port))+'\n')
        if not allowed:
            self.wfile.write(b'HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n')
            return
        try:
            with socket.create_connection(('127.0.0.1', upstream_port), timeout=20) as upstream:
                if method == 'CONNECT':
                    upstream.sendall(f'CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n'.encode())
                    reply = bytearray()
                    while not reply.endswith(b'\r\n\r\n'):
                        h = upstream.recv(1)
                        if not h:
                            return
                        reply.extend(h)
                    self.wfile.write(reply)
                    self.wfile.flush()
                    if b' 200 ' not in bytes(reply).split(b'\r\n', 1)[0]:
                        return
                else:
                    upstream.sendall(line+headers+b'\r\n')
                upstream.settimeout(None)
                while True:
                    ready, _, _ = select.select([self.connection, upstream], [], [], 60)
                    for source in ready:
                        data = source.recv(65536)
                        if not data:
                            return
                        (upstream if source is self.connection else self.connection).sendall(data)
        except OSError:
            return


if __name__ == '__main__':
    rid = sys.argv[1]
    path = B/'private/sockets'/(rid+'.sock')
    if path.exists():
        path.unlink()
    server = Server(str(path), Handler)
    path.chmod(0o600)
    server.run = rid
    server.serve_forever()
