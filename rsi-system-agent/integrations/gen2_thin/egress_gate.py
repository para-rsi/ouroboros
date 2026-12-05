"""GPU16 public egress through the Yunti download listener."""

from contextlib import suppress
from http.client import parse_headers
import io
import ipaddress
import json
from pathlib import Path
import re
import socket
from socketserver import BaseRequestHandler, ThreadingUnixStreamServer
import subprocess
from urllib.parse import urlsplit

from .egress_shim import relay

UPSTREAM = ("127.0.0.1", 17891)
MAX_HEADER = 32768
DOMAIN = re.compile(r"(?=.{1,253}$)[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?", re.ASCII)


def host_addresses():
    interfaces = json.loads(subprocess.check_output(["ip", "-j", "address", "show"]))
    return {ipaddress.ip_address(row["local"]) for device in interfaces for row in device.get("addr_info", [])}


def read_head(sock):
    # Avoid read-ahead into the TLS stream on either side of CONNECT.
    with sock.makefile("rb", buffering=0) as stream:
        lines = []
        size = 0
        while size < MAX_HEADER:
            line = stream.readline(MAX_HEADER - size)
            size += len(line)
            if line == b"\r\n" and lines:
                return lines[0].decode("ascii").rstrip("\r\n"), b"".join(lines[1:]) + line
            if not line.endswith(b"\r\n"):
                break
            lines.append(line)
    raise ValueError("invalid proxy framing")


def target(method, raw):
    url = urlsplit("//" + raw if method == "CONNECT" else raw)
    if (not url.hostname or url.username is not None or url.fragment or
            (method == "CONNECT" and (url.path or url.query or url.port is None)) or
            (method != "CONNECT" and url.scheme != "http")):
        raise ValueError("invalid proxy target")
    port = url.port if url.port is not None else 80
    path = url.path or "/"
    return url.hostname, port, path + ("?" + url.query if url.query else "")


def approved_address(host, port, domains, ports, denied, resolve=socket.getaddrinfo):
    if port not in ports or port in {17890, 17891, 7890}:
        raise PermissionError("destination port refused")
    if not DOMAIN.fullmatch(host) or not any(
            host == domain or (domain.startswith("*.") and host.endswith(domain[1:])) for domain in domains):
        raise PermissionError("destination host refused")
    answers = list(dict.fromkeys(ipaddress.ip_address(row[4][0])
                                for row in resolve(host, port, type=socket.SOCK_STREAM)))
    if not answers or any(not ip.is_global or ip.is_multicast or ip in denied
                          or getattr(ip, "ipv4_mapped", None) for ip in answers):
        raise PermissionError("destination address refused")
    # DNS is resolved once. A literal CONNECT prevents the upstream proxy from resolving it again.
    return next((ip for ip in answers if ip.version == 4), answers[0])


class EgressRequest(BaseRequestHandler):
    def handle(self):
        self.request.settimeout(15)
        code = 403
        try:
            line, raw_headers = read_head(self.request)
            method, raw, protocol = line.split(" ")
            if method not in {"CONNECT", "GET", "HEAD"} or protocol not in {"HTTP/1.0", "HTTP/1.1"}:
                raise PermissionError
            host, port, path = target(method, raw)
            headers = parse_headers(io.BytesIO(raw_headers))
            if (headers.get("Transfer-Encoding") or headers.get_all("Content-Length", []) not in ([], ["0"])
                    or headers.defects):
                raise ValueError
            ip = approved_address(host, port, self.server.domains, self.server.ports,
                                  self.server.denied, self.server.resolve)
            authority = f"[{ip}]:{port}" if ip.version == 6 else f"{ip}:{port}"
            code = 502
            with socket.create_connection(UPSTREAM, timeout=15) as upstream:
                upstream.sendall(f"CONNECT {authority} HTTP/1.1\r\nHost: {authority}\r\n\r\n".encode("ascii"))
                line, _ = read_head(upstream)
                if line.split(" ", 2)[1] != "200":
                    raise ConnectionError
                if method == "CONNECT":
                    self.request.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                else:
                    # Forward one bodyless origin request. The client opens a new checked connection for redirects.
                    name = host if port == 80 else f"{host}:{port}"
                    keep = {"accept", "accept-encoding", "if-modified-since", "if-none-match",
                            "range", "user-agent"}
                    request = f"{method} {path} HTTP/1.1\r\nHost: {name}\r\nConnection: close\r\n"
                    request += "".join(f"{key}: {value}\r\n" for key, value in headers.items()
                                       if key.lower() in keep and "\r" not in value and "\n" not in value)
                    upstream.sendall((request + "\r\n").encode("latin-1"))
                code = None
                self.request.settimeout(180)
                upstream.settimeout(180)
                if method == "CONNECT":
                    relay(self.request, upstream)
                else:
                    while data := upstream.recv(65536):
                        self.request.sendall(data)
        except (OSError, ValueError, IndexError):
            if code:
                with suppress(OSError):
                    self.request.sendall(f"HTTP/1.1 {code} Proxy Refused\r\nConnection: close\r\n"
                                         "Content-Length: 0\r\n\r\n".encode("ascii"))


class EgressGate(ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, path, domains, *, ports=(80, 443), resolve=socket.getaddrinfo, denied=None):
        self.domains = tuple(domain.casefold() for domain in domains)
        if not self.domains or any(not DOMAIN.fullmatch(domain.removeprefix("*.")) for domain in self.domains):
            raise ValueError("live egress requires a frozen public domain allowlist")
        self.ports = frozenset(ports)
        if self.ports & {17890, 17891, 7890} or not all(type(p) is int and 0 < p < 65536 for p in self.ports):
            raise ValueError("invalid egress ports")
        self.resolve = resolve
        self.denied = host_addresses() if denied is None else denied
        super().__init__(str(path), EgressRequest)
        Path(path).chmod(0o600)
