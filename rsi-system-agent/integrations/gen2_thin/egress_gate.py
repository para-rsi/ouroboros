"""GPU16 public egress with unconditional LAN/host wall and Direct/17891 split routing."""

from contextlib import suppress
from dataclasses import dataclass
from http.client import parse_headers
import io
import ipaddress
import json
from pathlib import Path
import re
import socket
from socketserver import BaseRequestHandler, ThreadingUnixStreamServer
import ssl
import subprocess
from threading import Lock
import time
from urllib.parse import urlsplit

from .egress_shim import STREAM_TIMEOUT, relay

UPSTREAM = ("127.0.0.1", 17891)
DEFAULT_PROXY_URL = "http://127.0.0.1:17891"
FORBIDDEN_PORTS = frozenset({17890, 17891, 7890})
RESERVED_UPSTREAM_PROXY_PORTS = frozenset({17890})
MAX_HEADER = 32768
DOMAIN = re.compile(r"(?=.{1,253}$)[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?", re.ASCII)
INTERNAL_SUFFIXES = ("localhost", ".local", ".internal", ".4pd.io", ".lan", ".home.arpa")
DEFAULT_BLOCKED_DOMAINS = (
    "mobile.events.data.microsoft.com",
)
DEFAULT_DIRECT_DOMAINS = (
    "*.cn",
    "mirrors.tuna.tsinghua.edu.cn",
    "pypi.tuna.tsinghua.edu.cn",
    "mirrors.aliyun.com",
    "mirrors.ustc.edu.cn",
    "hf-mirror.com",
    "*.aliyuncs.com",
    "*.tencent.com",
    "*.baidu.com",
    "*.huaweicloud.com",
    "*.volces.com",
)


@dataclass(frozen=True)
class Route:
    mode: str  # "direct" | "proxy_17891" | "proxy_17891_fallback"
    host: str
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None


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


def domain_matches(host, patterns):
    host = host.casefold().rstrip(".")
    for raw in patterns:
        pattern = raw.casefold().rstrip(".")
        if not pattern:
            continue
        if pattern.startswith("*."):
            suffix = pattern[1:]
            if host.endswith(suffix):
                return True
        elif host == pattern:
            return True
    return False


def is_internal_host(host):
    host = host.casefold().rstrip(".")
    for suffix in INTERNAL_SUFFIXES:
        bare = suffix.lstrip(".")
        if host == bare or host.endswith("." + bare):
            return True
    return False


def _is_disallowed_ip(ip, denied):
    return (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or bool(getattr(ip, "ipv4_mapped", None))
        or bool(getattr(ip, "sixtofour", None))
        or bool(getattr(ip, "teredo", None))
        or ip in denied
    )


def _parse_literal_ip(host):
    try:
        return ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return None


def format_proxy_url(scheme: str, host: str, port: int) -> str:
    host_part = f"[{host}]" if ":" in host and not host.startswith("[") else host
    return f"{scheme}://{host_part}:{port}"


def parse_proxy_url(proxy_url: str) -> tuple[str, str, int]:
    """Validate and parse an explicit upstream HTTP(S) proxy URL (http(s)://host:port)."""
    if not isinstance(proxy_url, str) or not proxy_url:
        raise ValueError("proxy_url must be a non-empty string")
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in proxy_url):
        raise ValueError("proxy_url must not contain whitespace or control characters")
    parsed = urlsplit(proxy_url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError("proxy_url scheme must be http or https")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("proxy_url must not embed credentials")
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise ValueError("proxy_url must not include path, query, or fragment")
    host = (parsed.hostname or "").strip().casefold()
    if not host:
        raise ValueError("proxy_url missing host")
    literal = _parse_literal_ip(host)
    if literal is None and host != "localhost" and not DOMAIN.fullmatch(host):
        raise ValueError("proxy_url contains invalid host")
    try:
        port = parsed.port
    except ValueError:
        raise ValueError("proxy_url contains invalid port") from None
    if port is None or type(port) is not int or not (0 < port < 65536):
        raise ValueError("proxy_url must specify an explicit valid port (1..65535)")
    if port in RESERVED_UPSTREAM_PROXY_PORTS:
        raise ValueError(f"proxy_url port {port} is reserved and forbidden for egress")
    return scheme, (str(literal) if literal is not None else host), port


def resolve_route(
    host,
    port,
    *,
    allowed_domains=None,
    allow_public=False,
    blocked_domains=(),
    direct_domains=DEFAULT_DIRECT_DOMAINS,
    ports=(80, 443),
    denied=frozenset(),
    resolve=socket.getaddrinfo,
):
    """Apply Step A fail-closed security wall, then Step B Direct vs upstream proxy split routing."""
    if port not in ports or port in FORBIDDEN_PORTS:
        raise PermissionError("destination port refused")
    effective_blocked = tuple(dict.fromkeys((*DEFAULT_BLOCKED_DOMAINS, *(blocked_domains or ()))))
    normalized = host.casefold().rstrip(".")
    literal = _parse_literal_ip(normalized)
    if literal is not None:
        if _is_disallowed_ip(literal, denied):
            raise PermissionError("destination address refused")
        if effective_blocked and domain_matches(str(literal), effective_blocked):
            raise PermissionError("destination host blocked")
        if not allow_public and (not allowed_domains or not domain_matches(str(literal), allowed_domains)):
            raise PermissionError("destination host refused")
        mode = "direct" if (direct_domains and domain_matches(str(literal), direct_domains)) else "proxy_17891"
        return Route(mode, str(literal), literal)

    if not DOMAIN.fullmatch(normalized) or "." not in normalized:
        raise PermissionError("destination host refused")
    if is_internal_host(normalized):
        raise PermissionError("internal host refused")
    if effective_blocked and domain_matches(normalized, effective_blocked):
        raise PermissionError("destination host blocked")
    if not allow_public and (not allowed_domains or not domain_matches(normalized, allowed_domains)):
        raise PermissionError("destination host refused")

    # Fail-closed DNS verification: every target (direct or proxied) must resolve exclusively to non-private global IPs.
    try:
        answers = list(dict.fromkeys(
            ipaddress.ip_address(row[4][0])
            for row in resolve(normalized, port, type=socket.SOCK_STREAM)
        ))
    except OSError:
        raise PermissionError("destination DNS verification failed; fail-closed") from None
    if not answers or any(_is_disallowed_ip(ip, denied) for ip in answers):
        raise PermissionError("destination address refused")

    ip = next((addr for addr in answers if addr.version == 4), answers[0])
    if direct_domains and domain_matches(normalized, direct_domains):
        return Route("direct", normalized, ip)
    return Route("proxy_17891", normalized, ip)


def approved_address(host, port, domains, ports, denied, resolve=socket.getaddrinfo):
    """Legacy allowlist + single-IP resolver preserved for existing unit callers."""
    if port not in ports or port in FORBIDDEN_PORTS:
        raise PermissionError("destination port refused")
    normalized = host.casefold().rstrip(".")
    if not DOMAIN.fullmatch(normalized) or is_internal_host(normalized) or not domain_matches(normalized, domains):
        raise PermissionError("destination host refused")
    answers = list(dict.fromkeys(
        ipaddress.ip_address(row[4][0])
        for row in resolve(normalized, port, type=socket.SOCK_STREAM)
    ))
    if not answers or any(_is_disallowed_ip(ip, denied) for ip in answers):
        raise PermissionError("destination address refused")
    return next((ip for ip in answers if ip.version == 4), answers[0])


class UpstreamProxyError(ConnectionError):
    def __init__(self, message, *, http_status=502, error_code="egress_upstream_error"):
        super().__init__(message)
        self.http_status = http_status
        self.error_code = error_code


def _open_via_17891(host, port, upstream_addr=UPSTREAM, *, upstream_scheme="http"):
    authority = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    try:
        sock = socket.create_connection(upstream_addr, timeout=15)
        if upstream_scheme == "https":
            ctx = ssl.create_default_context()
            sock = ctx.wrap_socket(sock, server_hostname=upstream_addr[0])
    except TimeoutError as exc:
        raise UpstreamProxyError(f"upstream proxy timeout: {exc}", http_status=504, error_code="egress_proxy_timeout") from None
    except OSError as exc:
        raise UpstreamProxyError(f"upstream proxy unreachable: {exc}", http_status=502, error_code="egress_proxy_unreachable") from None
    try:
        sock.sendall(f"CONNECT {authority} HTTP/1.1\r\nHost: {authority}\r\n\r\n".encode("ascii"))
        line, _ = read_head(sock)
        parts = line.split(" ", 2)
        status_str = parts[1] if len(parts) >= 2 else ""
        if status_str != "200":
            code = int(status_str) if status_str.isdecimal() and 400 <= int(status_str) <= 599 else 502
            raise UpstreamProxyError(
                f"upstream proxy returned {line}",
                http_status=code,
                error_code=f"egress_upstream_http_{code}",
            )
        return sock
    except BaseException:
        sock.close()
        raise


def _send_origin_request(upstream, method, host, port, path, headers):
    host_hdr = f"[{host}]" if ":" in host and not host.startswith("[") else host
    name = host_hdr if port == 80 else f"{host_hdr}:{port}"
    keep = {"accept", "accept-encoding", "if-modified-since", "if-none-match", "range", "user-agent"}
    request = f"{method} {path} HTTP/1.1\r\nHost: {name}\r\nConnection: close\r\n"
    request += "".join(
        f"{key}: {value}\r\n"
        for key, value in headers.items()
        if key.lower() in keep and "\r" not in value and "\n" not in value
    )
    upstream.sendall((request + "\r\n").encode("latin-1"))


class EgressRequest(BaseRequestHandler):
    def handle(self):
        self.request.settimeout(15)
        code = 403
        method, host, port = "", "", 0
        used_route = "denied"
        fallback = False
        err_note = None
        try:
            line, raw_headers = read_head(self.request)
            method, raw, protocol = line.split(" ")
            if method not in {"CONNECT", "GET", "HEAD"} or protocol not in {"HTTP/1.0", "HTTP/1.1"}:
                raise PermissionError("method refused")
            host, port, path = target(method, raw)
            headers = parse_headers(io.BytesIO(raw_headers))
            if (headers.get("Transfer-Encoding") or headers.get_all("Content-Length", []) not in ([], ["0"])
                    or headers.defects):
                raise ValueError("invalid headers")
            route = resolve_route(
                host,
                port,
                allowed_domains=self.server.domains,
                allow_public=self.server.allow_public,
                blocked_domains=self.server.blocked_domains,
                direct_domains=self.server.direct_domains,
                ports=self.server.ports,
                denied=self.server.denied,
                resolve=self.server.resolve,
            )
            if route.ip is None:
                raise PermissionError("destination validated IP missing; fail-closed")
            validated_ip = str(route.ip)
            code = 502
            upstream = None
            if route.mode == "direct":
                try:
                    upstream = socket.create_connection((validated_ip, port), timeout=15)
                    used_route = "direct"
                except OSError:
                    fallback = True
                    used_route = "proxy_17891_fallback"
                    upstream = _open_via_17891(
                        validated_ip,
                        port,
                        self.server.upstream,
                        upstream_scheme=self.server.upstream_scheme,
                    )
            else:
                fallback = route.mode == "proxy_17891_fallback"
                used_route = route.mode
                upstream = _open_via_17891(
                    validated_ip,
                    port,
                    self.server.upstream,
                    upstream_scheme=self.server.upstream_scheme,
                )

            with upstream:
                if method == "CONNECT":
                    self.request.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                else:
                    _send_origin_request(upstream, method, route.host, port, path, headers)
                code = None
                self.request.settimeout(self.server.stream_timeout)
                upstream.settimeout(self.server.stream_timeout)
                if method == "CONNECT":
                    relay(self.request, upstream, timeout=self.server.stream_timeout)
                else:
                    while data := upstream.recv(65536):
                        self.request.sendall(data)
        except (OSError, ValueError, IndexError) as exc:
            err_note = str(exc) or type(exc).__name__
            err_code = getattr(exc, "error_code", None)
            if isinstance(exc, UpstreamProxyError):
                code = exc.http_status
            elif isinstance(exc, TimeoutError) and code == 502:
                code = 504
                err_code = "egress_timeout"
            elif isinstance(exc, PermissionError):
                code = 403
                err_code = "egress_policy_denied"
            elif not err_code:
                err_code = f"egress_http_{code or 502}"
            if code:
                payload = json.dumps({
                    "ok": False,
                    "error_code": err_code,
                    "http_status": code,
                    "message": err_note[:240],
                }, ensure_ascii=False).encode("utf-8")
                reason = "Proxy Refused" if code == 403 else "Upstream Error"
                with suppress(OSError):
                    self.request.sendall(
                        f"HTTP/1.1 {code} {reason}\r\nConnection: close\r\n"
                        f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n\r\n".encode("ascii")
                        + payload
                    )
                if self.server.on_error is not None and code >= 400:
                    with suppress(Exception):
                        self.server.on_error("egress", err_code, f"{host}:{port} -> {err_note}", http_status=code)
        finally:
            self.server.record_audit({
                "timestamp": round(time.time(), 3),
                "method": method,
                "host": host.casefold() if host else "",
                "port": port,
                "route": used_route,
                "status": 200 if code is None else code,
                "fallback": fallback,
                "error": err_note,
            })


def _validate_domain_list(items, label):
    normalized = tuple(item.casefold().rstrip(".") for item in items)
    if any(not DOMAIN.fullmatch(item.removeprefix("*.")) for item in normalized):
        raise ValueError(f"invalid {label} pattern")
    return normalized


class EgressGate(ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(
        self,
        path,
        domains=None,
        *,
        allow_public=False,
        blocked_domains=(),
        direct_domains=DEFAULT_DIRECT_DOMAINS,
        ports=(80, 443),
        resolve=socket.getaddrinfo,
        denied=None,
        audit_log=None,
        upstream=UPSTREAM,
        proxy_url=None,
        stream_timeout=STREAM_TIMEOUT,
        on_error=None,
    ):
        self.allow_public = bool(allow_public)
        self.domains = _validate_domain_list(domains, "allowed domain") if domains else ()
        merged_blocked = tuple(dict.fromkeys((*DEFAULT_BLOCKED_DOMAINS, *(blocked_domains or ()))))
        self.blocked_domains = _validate_domain_list(merged_blocked, "blocked domain")
        self.direct_domains = _validate_domain_list(direct_domains, "direct domain") if direct_domains else ()
        self.ports = frozenset(ports)
        if self.ports & FORBIDDEN_PORTS or not all(type(p) is int and 0 < p < 65536 for p in self.ports):
            raise ValueError("invalid egress ports")
        self.resolve = resolve
        self.denied = host_addresses() if denied is None else denied
        self.audit_log = Path(audit_log) if audit_log is not None else None
        if proxy_url is not None:
            scheme, host, port = parse_proxy_url(proxy_url)
            self.upstream_scheme = scheme
            self.upstream = (host, port)
            self.proxy_url = format_proxy_url(scheme, host, port)
        else:
            self.upstream_scheme = "http"
            self.upstream = upstream
            self.proxy_url = format_proxy_url("http", upstream[0], upstream[1])
        self.stream_timeout = stream_timeout
        self.on_error = on_error
        self._audit_lock = Lock()
        self.audit_records = []
        super().__init__(str(path), EgressRequest)
        Path(path).chmod(0o600)

    def record_audit(self, row):
        with self._audit_lock:
            self.audit_records.append(row)
            if len(self.audit_records) > 2000:
                del self.audit_records[:500]
            if self.audit_log is not None:
                with suppress(OSError):
                    self.audit_log.parent.mkdir(parents=True, exist_ok=True)
                    with self.audit_log.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
