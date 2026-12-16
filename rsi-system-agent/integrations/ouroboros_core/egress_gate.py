"""Host-side HTTP/CONNECT egress proxy gate with domain allowlist and internal-IP blocking."""
from contextlib import suppress
from dataclasses import make_dataclass
import ipaddress, json, re, socket, threading, urllib.parse
from pathlib import Path
from socketserver import StreamRequestHandler, ThreadingUnixStreamServer
from .egress_shim import STREAM_TIMEOUT, relay

UPSTREAM = DEFAULT_PROXY_URL = "http://127.0.0.1:17891"
FORBIDDEN_PORTS, RESERVED_UPSTREAM_PROXY_PORTS, MAX_HEADER = frozenset({22, 23, 25, 445, 3306, 5432, 6379, 27017}), frozenset({17890}), 32768
DOMAIN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*$")
INTERNAL_SUFFIXES = (".local", ".internal", ".lan", ".corp", ".home", ".localhost")
DEFAULT_BLOCKED_DOMAINS = ("mobile.events.data.microsoft.com",)
DEFAULT_DIRECT_DOMAINS = ("*.cn", "mirrors.tuna.tsinghua.edu.cn", "pypi.tuna.tsinghua.edu.cn", "mirrors.aliyun.com", "mirrors.ustc.edu.cn", "hf-mirror.com", "*.aliyuncs.com", "*.tencent.com", "*.baidu.com", "*.huaweicloud.com", "*.volces.com")
Route = make_dataclass("Route", [("host", str), ("port", int), ("via_proxy", bool), ("proxy_url", str | None, None)], frozen=True)
class DefaultBlockedDomainError(PermissionError):
    pass
class UpstreamProxyError(RuntimeError):
    def __init__(self, message, *, http_status=502, error_code="egress_upstream_error"):
        super().__init__(message)
        self.http_status, self.error_code = int(http_status), str(error_code)
def parse_proxy_url(proxy_url: str) -> tuple[str, str, int]:
    p = urllib.parse.urlsplit(str(proxy_url or "").strip())
    if p.scheme not in ("http", "https") or not p.hostname or not p.port or p.port in RESERVED_UPSTREAM_PROXY_PORTS:
        raise ValueError(f"invalid or reserved proxy url: {proxy_url!r}")
    return p.scheme, p.hostname, int(p.port)
format_proxy_url = lambda scheme, host, port: f"{scheme}://{host}:{int(port)}"
def _validate_domain_list(domains, label: str = "domains") -> tuple[str, ...]:
    out = []
    for raw in domains or ():
        s = str(raw or "").strip().lower().rstrip(".")
        d = s[2:] if s.startswith("*.") else s
        if not d or not DOMAIN.match(d):
            raise ValueError(f"invalid domain in {label}: {raw!r}")
        out.append(s)
    return tuple(dict.fromkeys(out))
domain_matches = lambda host, patterns: any((h := str(host or "").strip().lower().rstrip(".")) == (p := str(pat).strip().lower().rstrip(".")) or h.endswith("." + (p[2:] if p.startswith("*.") else p)) for pat in patterns)
_bad_ip = lambda ip: bool(ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified)
def is_internal_host(host: str) -> bool:
    if not (h := str(host or "").strip().lower().rstrip(".")) or h == "localhost" or any(h.endswith(s) for s in INTERNAL_SUFFIXES):
        return True
    with suppress(ValueError):
        return _bad_ip(ipaddress.ip_address(h.strip("[]")))
    return False
def host_addresses(host: str = "localhost", port: int = 80) -> list[str]:
    ips = [info[4][0] for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]
    if any(_bad_ip(ipaddress.ip_address(a)) for a in ips):
        raise PermissionError(f"blocked internal address for {host}")
    return ips
def read_head(sock) -> tuple[bytes, list[bytes]]:
    rf = sock if hasattr(sock, "readline") else sock.makefile("rb")
    if not (first := rf.readline(MAX_HEADER + 1)) or len(first) > MAX_HEADER:
        raise ValueError("invalid or oversized request line")
    hdrs, total = [], len(first)
    while (line := rf.readline(MAX_HEADER + 1)) and line not in (b"\r\n", b"\n"):
        if (total := total + len(line)) > MAX_HEADER:
            raise ValueError("oversized headers")
        hdrs.append(line)
    return first, hdrs
def target(method: str, raw: str) -> tuple[str, int]:
    if method == "CONNECT":
        h, _, ps = raw.rpartition(":")
        return h.strip("[]"), int(ps or 443)
    p = urllib.parse.urlsplit(raw)
    return (p.hostname or ""), int(p.port or (443 if p.scheme == "https" else 80))
def resolve_route(host, port, *, allowed_domains=None, allow_public=False, blocked_domains=(), direct_domains=DEFAULT_DIRECT_DOMAINS, ports=(80, 443), denied=frozenset(), resolve=socket.getaddrinfo) -> Route:
    h = str(host or "").strip().lower().rstrip(".")
    if port in FORBIDDEN_PORTS or (ports and port not in ports) or is_internal_host(h):
        raise PermissionError(f"blocked egress target: {h}:{port}")
    if domain_matches(h, set(DEFAULT_BLOCKED_DOMAINS) | set(blocked_domains or ())):
        raise DefaultBlockedDomainError(f"blocked domain: {h}")
    if not allow_public and not domain_matches(h, allowed_domains or ()):
        raise PermissionError(f"domain not in allowlist: {h}")
    use_proxy = not domain_matches(h, direct_domains or ())
    if not use_proxy and any(_bad_ip(ipaddress.ip_address(i[4][0])) or i[4][0] in denied for i in resolve(h, port, type=socket.SOCK_STREAM)):
        raise PermissionError(f"blocked resolved address for {h}")
    return Route(host=h, port=int(port), via_proxy=use_proxy)
class EgressRequest(StreamRequestHandler):
    def handle(self) -> None:
        try:
            first, hdrs = read_head(self.rfile)
            method, raw_t = first.decode("ascii").strip().split(" ")[:2]
            m_up, (host, port) = method.upper(), target(method.upper(), raw_t)
            rt = resolve_route(host, port, allowed_domains=self.server.domains, allow_public=self.server.allow_public, blocked_domains=self.server.blocked_domains, direct_domains=self.server.direct_domains, ports=self.server.ports, denied=self.server.denied, resolve=self.server.resolve)
            up = socket.create_connection((parse_proxy_url(self.server.proxy_url)[1:]) if rt.via_proxy else (rt.host, rt.port), timeout=self.server.stream_timeout)
            try:
                if rt.via_proxy and m_up == "CONNECT":
                    up.sendall(f"CONNECT {rt.host}:{rt.port} HTTP/1.1\r\nHost: {rt.host}:{rt.port}\r\n\r\n".encode("ascii"))
                    if b" 200 " not in read_head(up)[0]:
                        raise UpstreamProxyError("upstream proxy rejected CONNECT")
                self.wfile.write(b"HTTP/1.1 200 Connection Established\r\n\r\n") if m_up == "CONNECT" else up.sendall(first + b"".join(hdrs) + b"\r\n")
                (t := threading.Thread(target=relay, args=(up, self.connection), daemon=True)).start()
                relay(self.connection, up)
                t.join(timeout=5.0)
            finally:
                with suppress(OSError):
                    up.close()
        except Exception as exc:
            code = 403 if isinstance(exc, PermissionError) else 502
            self.server.record_audit({"error": str(exc), "code": code})
            with suppress(OSError):
                self.wfile.write(f"HTTP/1.1 {code} Blocked\r\nContent-Length: 0\r\n\r\n".encode("ascii"))
class EgressGate(ThreadingUnixStreamServer):
    daemon_threads = True
    def __init__(self, path, domains=None, *, allow_public=False, blocked_domains=(), direct_domains=DEFAULT_DIRECT_DOMAINS, ports=(80, 443), resolve=socket.getaddrinfo, denied=None, audit_log=None, upstream=UPSTREAM, proxy_url=None, stream_timeout=STREAM_TIMEOUT, on_error=None):
        self.domains, self.allow_public = _validate_domain_list(domains or (), "domains"), bool(allow_public)
        self.blocked_domains, self.direct_domains = _validate_domain_list(blocked_domains or (), "blocked_domains"), _validate_domain_list(direct_domains or (), "direct_domains")
        self.ports, self.resolve, self.denied = tuple(ports or (80, 443)), resolve, frozenset(denied or ())
        self.audit_log, self.stream_timeout, self.on_error, self.proxy_url = (Path(audit_log) if audit_log else None), float(stream_timeout), on_error, str(proxy_url or upstream)
        parse_proxy_url(self.proxy_url)
        super().__init__(str(path), EgressRequest)
        Path(path).chmod(0o600)
    def record_audit(self, entry: dict) -> None:
        if self.audit_log:
            with suppress(OSError), self.audit_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
