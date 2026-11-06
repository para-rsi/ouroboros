"""Opaque CONNECT forwarding; model traffic and public packages keep separate proxies."""
from pathlib import Path
import ipaddress
import json
import os
import select
import socket
import socketserver
import sys
import threading
import time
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


def upstream_proxy(host,open_internet):
    if host in OPENAI:
        value=os.environ.get('RSI_CODEX_PROXY') or os.environ.get('RSI_CODEX_HTTPS_PROXY') or 'http://127.0.0.1:17890'
    elif open_internet:
        value=(os.environ.get('RSI_PUBLIC_PROXY') or os.environ.get('https_proxy')
               or os.environ.get('HTTPS_PROXY') or 'http://127.0.0.1:17891')
    else:
        return None
    parsed=urlsplit(value)
    if parsed.scheme!='http' or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError('Configure an unauthenticated HTTP upstream proxy endpoint')
    return parsed.hostname,parsed.port or 80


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
        route=upstream_proxy(host,open_internet)
        upstream_port=route[1] if route else None
        allowed = upstream_port is not None and port in [80, 443]
        with LOCK:
            with (B/'evidence'/self.server.run/'network.jsonl').open('a') as log:
                log.write(json.dumps(dict(epoch=time.time(), host=host, port=port,
                                          allowed=allowed, upstream_port=upstream_port))+'\n')
        if not allowed:
            self.wfile.write(b'HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n')
            return
        try:
            with socket.create_connection(route, timeout=20) as upstream:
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
