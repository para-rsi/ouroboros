"""Public downloads use GPU16's dedicated HTTPS CONNECT proxy."""
from http.client import HTTPConnection, HTTPSConnection
import ipaddress
import json
import os
import posixpath
import re
import socket
import ssl
import subprocess
from urllib.parse import unquote, urljoin, urlsplit

from .control_plane import gpu16_only

DOWNLOAD_PROXY = 'http://127.0.0.1:17891'
PROXY_NAMES = ('http_proxy', 'https_proxy', 'all_proxy')
DIRECT = 'localhost,127.0.0.1,::1,.phanthy.com'
SEARCH_HOSTS = ('api.tavily.com', 'google.serper.dev')
PAPER_HOSTS = ('export.arxiv.org', 'api.openalex.org', 'arxiv.org')
FORBIDDEN_PORTS = frozenset({17890, 17891, 7890})
INTERNAL_SUFFIXES = ('localhost', '.local', '.internal', '.4pd.io', '.lan', '.home.arpa')
DEFAULT_BLOCKED_HOSTS = ('mobile.events.data.microsoft.com',)
_DOMAIN_RE = re.compile(r'(?=.{1,253}$)[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?', re.ASCII)
_REDIRECT_CODES = frozenset({301, 302, 303, 307, 308})
DEFAULT_FETCH_TIMEOUT = 25.0
DEFAULT_FETCH_MAX_BYTES = 2 * 1024 * 1024
DEFAULT_FETCH_MAX_REDIRECTS = 5
KAGGLE_DOMAIN = 'kaggle.com'
KAGGLE_API_HOST = 'api.kaggle.com'
KAGGLE_FORBIDDEN_FIRST_SEGMENTS = frozenset({
    'submissions', 'account', 'settings', 'me', 'notifications', 'messages', 'api',
})
KAGGLE_FORBIDDEN_SUBSEGMENTS = frozenset({
    'submissions', 'settings', 'edit', 'collaborators', 'delete',
})


def is_kaggle_host(hostname: str) -> bool:
    norm = (hostname or '').strip().casefold().rstrip('.')
    return norm == KAGGLE_DOMAIN or norm.endswith('.' + KAGGLE_DOMAIN)


def check_kaggle_forbidden_url(parsed, *, allow_kaggle_api: bool = False) -> None:
    """Fail-closed check blocking private/account/submission/API paths on kaggle.com and all *.kaggle.com subdomains."""
    hostname = (parsed.hostname or '').strip().casefold().rstrip('.')
    if not is_kaggle_host(hostname):
        return
    scheme = (parsed.scheme or '').lower()
    if scheme != 'https':
        raise PermissionError('kaggle_https_required: only https://kaggle.com URLs are allowed')
    if hostname == KAGGLE_API_HOST or hostname.endswith('.' + KAGGLE_API_HOST):
        if allow_kaggle_api:
            return
        raise PermissionError('kaggle_private_path_forbidden: Kaggle API host is forbidden for direct web fetch')

    raw_path = parsed.path or '/'
    decoded_once = unquote(raw_path)
    decoded_twice = unquote(decoded_once)
    for variant in (raw_path, decoded_once, decoded_twice):
        if '\\' in variant or '\x00' in variant:
            raise PermissionError('kaggle_path_traversal_forbidden: path traversal in Kaggle URL is forbidden')

    for candidate in (raw_path, decoded_once, decoded_twice):
        norm_path = posixpath.normpath('/' + candidate.lstrip('/'))
        segments = [seg.lower() for seg in norm_path.split('/') if seg and seg != '.']
        if not segments:
            continue
        first = segments[0]
        if first in KAGGLE_FORBIDDEN_FIRST_SEGMENTS:
            raise PermissionError(f'kaggle_private_path_forbidden: Kaggle path /{first} is forbidden')
        if first in ('competitions', 'c') and len(segments) >= 3 and segments[2] in KAGGLE_FORBIDDEN_SUBSEGMENTS:
            raise PermissionError(
                f'kaggle_private_path_forbidden: Kaggle competition path /{segments[2]} is forbidden'
            )
        if first in ('code', 'kernels', 'datasets') and len(segments) >= 4 and segments[3] in KAGGLE_FORBIDDEN_SUBSEGMENTS:
            raise PermissionError(
                f'kaggle_private_path_forbidden: Kaggle resource path /{segments[3]} is forbidden'
            )
        if 'submissions' in segments:
            raise PermissionError('kaggle_private_path_forbidden: Kaggle submissions path is forbidden')

    for variant in (raw_path, decoded_once, decoded_twice):
        if any(seg == '..' for seg in variant.split('/')):
            raise PermissionError('kaggle_path_traversal_forbidden: path traversal in Kaggle URL is forbidden')


def enforce_proxy(proxy):
    if proxy != DOWNLOAD_PROXY:
        raise PermissionError('public downloads require the GPU16 17891 proxy')
    return proxy


def download_environment(proxy=DOWNLOAD_PROXY, *, inherited=None):
    proxy = enforce_proxy(proxy)
    source = os.environ if inherited is None else inherited
    env = {name: source[name] for name in ('HOME', 'PATH', 'LANG', 'TZ', 'SSL_CERT_FILE', 'SSL_CERT_DIR') if name in source}
    for name in PROXY_NAMES:
        env[name] = env[name.upper()] = proxy
    env.update(NO_PROXY=DIRECT, no_proxy=DIRECT, PIP_CONFIG_FILE=os.devnull,
               PIP_DISABLE_PIP_VERSION_CHECK='1', PIP_NO_INPUT='1', HF_HUB_DISABLE_XET='1')
    return env


def public_url(url, domains):
    parsed = urlsplit(url)
    hostname = parsed.hostname
    if (parsed.scheme != 'https' or not hostname or parsed.username is not None or parsed.port not in (None, 443)
            or not any(hostname == name or hostname.endswith('.' + name) for name in domains)):
        raise PermissionError('public URL is outside the approved HTTPS sources')
    return parsed


class SearchTransportError(RuntimeError):
    def __init__(self, error_code, message, *, http_status=None):
        super().__init__(message)
        self.error_code = error_code
        self.http_status = http_status
        self.message = message


class SearchTransport:
    def __init__(self, proxy=DOWNLOAD_PROXY, *, connection=HTTPSConnection):
        self.proxy = urlsplit(enforce_proxy(proxy))
        self.connection = connection

    def post_json(self, url, data, headers):
        gpu16_only()
        target = public_url(url, SEARCH_HOSTS)
        connection = self.connection(self.proxy.hostname, self.proxy.port, timeout=12)
        try:
            connection.set_tunnel(target.hostname, 443)
            connection.request('POST', target.path, body=json.dumps(data),
                               headers={'Host': target.hostname, 'Content-Type': 'application/json', **headers})
            with connection.getresponse() as response:
                if response.status != 200:
                    raise SearchTransportError(
                        f'search_provider_http_{response.status}',
                        f'search_provider_http_{response.status}: search upstream returned HTTP {response.status}',
                        http_status=response.status,
                    )
                raw = response.read(1024 * 1024 + 1)
        except SearchTransportError:
            raise
        except TimeoutError as exc:
            raise SearchTransportError('search_timeout', f'search upstream timed out: {exc}', http_status=504) from None
        except OSError as exc:
            raise SearchTransportError('search_transport_error', f'search upstream unreachable: {exc}', http_status=502) from None
        finally:
            connection.close()
        if len(raw) > 1024 * 1024:
            raise ValueError('search response is too large')
        return json.loads(raw)


def _host_addresses():
    try:
        interfaces = json.loads(subprocess.check_output(['ip', '-j', 'address', 'show'], timeout=5))
        addrs = frozenset(
            ipaddress.ip_address(str(row['local']).split('%', 1)[0])
            for device in interfaces
            for row in device.get('addr_info', [])
            if row.get('local')
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        raise PermissionError('host interface enumeration failed; fail-closed') from None
    if not addrs:
        raise PermissionError('host interface enumeration returned empty address set; fail-closed')
    return addrs


def _is_disallowed_ip(ip, denied=frozenset()):
    return (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or bool(getattr(ip, 'ipv4_mapped', None))
        or bool(getattr(ip, 'sixtofour', None))
        or bool(getattr(ip, 'teredo', None))
        or ip in denied
    )


def _is_internal_host(host):
    normalized = host.casefold().rstrip('.')
    for suffix in INTERNAL_SUFFIXES:
        bare = suffix.lstrip('.')
        if normalized == bare or normalized.endswith('.' + bare):
            return True
    return False


def _host_matches(host, patterns):
    normalized = host.casefold().rstrip('.')
    for raw in patterns:
        pat = raw.casefold().rstrip('.')
        if not pat:
            continue
        if pat.startswith('*.'):
            if normalized.endswith(pat[1:]):
                return True
        elif normalized == pat or normalized.endswith('.' + pat):
            return True
    return False


def validate_public_fetch_url(
    url,
    *,
    allowed_domains=None,
    blocked_domains=DEFAULT_BLOCKED_HOSTS,
    denied=None,
    resolve=socket.getaddrinfo,
    allow_kaggle_api=False,
):
    """Fail-closed validation for a single HTTP/HTTPS URL hop (blocks private/loopback/host IPs and internal names)."""
    if not isinstance(url, str) or not url.strip() or len(url) > 2048:
        raise ValueError('invalid fetch URL')
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in url):
        raise ValueError('fetch URL contains whitespace or control characters')
    parsed = urlsplit(url)
    scheme = (parsed.scheme or '').lower()
    if scheme not in ('http', 'https'):
        raise PermissionError('only http/https public URLs are allowed')
    if parsed.username is not None or parsed.password is not None:
        raise PermissionError('embedded URL credentials are forbidden')
    hostname = (parsed.hostname or '').strip().casefold().rstrip('.')
    if not hostname:
        raise PermissionError('fetch URL missing hostname')
    try:
        port = parsed.port
    except ValueError:
        raise PermissionError('fetch URL contains invalid port') from None
    effective_port = port if port is not None else (443 if scheme == 'https' else 80)
    if effective_port not in (80, 443) or effective_port in FORBIDDEN_PORTS:
        raise PermissionError(f'fetch destination port {effective_port} refused')

    denied_ips = _host_addresses() if denied is None else denied
    literal = None
    try:
        literal = ipaddress.ip_address(hostname.strip('[]'))
    except ValueError:
        literal = None

    if literal is not None:
        if _is_disallowed_ip(literal, denied_ips):
            raise PermissionError('private, loopback, or host IP destination refused')
        if blocked_domains and _host_matches(str(literal), blocked_domains):
            raise PermissionError('destination host blocked')
        if allowed_domains is not None and not _host_matches(str(literal), allowed_domains):
            raise PermissionError('destination host outside allowed domains')
        return parsed, effective_port

    if not _DOMAIN_RE.fullmatch(hostname) or '.' not in hostname:
        raise PermissionError('invalid or non-public destination hostname')
    if _is_internal_host(hostname):
        raise PermissionError('internal or loopback hostname refused')
    if blocked_domains and _host_matches(hostname, blocked_domains):
        raise PermissionError('destination host blocked')
    if allowed_domains is not None and not _host_matches(hostname, allowed_domains):
        raise PermissionError('destination host outside allowed domains')
    check_kaggle_forbidden_url(parsed, allow_kaggle_api=allow_kaggle_api)

    try:
        answers = list(dict.fromkeys(
            ipaddress.ip_address(row[4][0])
            for row in resolve(hostname, effective_port, type=socket.SOCK_STREAM)
        ))
    except OSError:
        raise PermissionError('destination DNS verification failed; fail-closed') from None
    if not answers or any(_is_disallowed_ip(ip, denied_ips) for ip in answers):
        raise PermissionError('destination resolved to private, loopback, or host IP; refused')
    return parsed, effective_port


class ProxyFetchTransport:
    """Strictly 17891-proxied read-only GET fetcher with per-hop private/host IP fail-closed checks."""

    def __init__(
        self,
        proxy=DOWNLOAD_PROXY,
        *,
        allowed_domains=None,
        blocked_domains=DEFAULT_BLOCKED_HOSTS,
        max_bytes=DEFAULT_FETCH_MAX_BYTES,
        timeout=DEFAULT_FETCH_TIMEOUT,
        max_redirects=DEFAULT_FETCH_MAX_REDIRECTS,
        http_connection=HTTPConnection,
        https_connection=HTTPSConnection,
        resolve=socket.getaddrinfo,
        denied=None,
    ):
        self.proxy = urlsplit(enforce_proxy(proxy))
        self.allowed_domains = tuple(allowed_domains) if allowed_domains is not None else None
        self.blocked_domains = tuple(blocked_domains or ())
        self.max_bytes = int(max_bytes)
        self.timeout = float(timeout)
        self.max_redirects = int(max_redirects)
        self.http_connection = http_connection
        self.https_connection = https_connection
        self.resolve = resolve
        self.denied = denied

    def get(self, url, *, headers=None, timeout=None, max_bytes=None):
        return self._get(url, headers=headers, timeout=timeout, max_bytes=max_bytes)

    def download(self, url, consume, *, timeout=None):
        """Stream a fixed HTTPS release through the same guarded proxy and redirect checks."""
        return self._get(url, timeout=timeout, consume=consume)

    def _get(self, url, *, headers=None, timeout=None, max_bytes=None, consume=None):
        gpu16_only()
        eff_timeout = float(self.timeout if timeout is None else timeout)
        eff_max_bytes = int(self.max_bytes if max_bytes is None else max_bytes)
        req_headers = {
            'User-Agent': 'rsi-lab-fetch/1.0 (read-only research)',
            'Accept': 'text/html,application/xhtml+xml,application/xml,application/pdf,text/plain,application/json;q=0.9,*/*;q=0.5',
            'Accept-Encoding': 'identity',
            'Connection': 'close',
        }
        if headers:
            req_headers.update(headers)

        current_url = url
        hops = 0
        while True:
            parsed, port = validate_public_fetch_url(
                current_url,
                allowed_domains=self.allowed_domains,
                blocked_domains=self.blocked_domains,
                denied=self.denied,
                resolve=self.resolve,
            )
            scheme = parsed.scheme.lower()
            if consume is not None and scheme != 'https':
                raise PermissionError('asset download requires HTTPS on every hop')
            hostname = parsed.hostname
            path_q = (parsed.path or '/') + ('?' + parsed.query if parsed.query else '')
            host_header = hostname if (port == 443 and scheme == 'https') or (port == 80 and scheme == 'http') else f'{hostname}:{port}'
            if scheme == 'https':
                req_target = path_q
            else:
                req_target = current_url
            tls_retry = False
            while True:
                if scheme == 'https':
                    if self.https_connection is HTTPSConnection:
                        ctx = ssl.create_default_context()
                        ctx.options |= getattr(ssl, 'OP_IGNORE_UNEXPECTED_EOF', 0)
                        if tls_retry:
                            ctx.maximum_version = ssl.TLSVersion.TLSv1_2
                        conn = self.https_connection(self.proxy.hostname, self.proxy.port, timeout=eff_timeout, context=ctx)
                    else:
                        conn = self.https_connection(self.proxy.hostname, self.proxy.port, timeout=eff_timeout)
                else:
                    conn = self.http_connection(self.proxy.hostname, self.proxy.port, timeout=eff_timeout)
                streaming = False
                try:
                    if scheme == 'https':
                        conn.set_tunnel(hostname, port)
                    conn.request('GET', req_target, headers={'Host': host_header, **req_headers})
                    with conn.getresponse() as resp:
                        status = int(resp.status)
                        content_type = (resp.getheader('Content-Type') or '').strip()
                        location = resp.getheader('Location')
                        if status in _REDIRECT_CODES and location:
                            if hops >= self.max_redirects:
                                raise SearchTransportError(
                                    'fetch_too_many_redirects',
                                    f'fetch exceeded max redirects ({self.max_redirects})',
                                    http_status=502,
                                )
                            current_url = urljoin(current_url, location.strip())
                            hops += 1
                            break
                        if status >= 400 or (consume is not None and status != 200):
                            raise SearchTransportError(
                                f'fetch_http_{status}',
                                f'fetch_http_{status}: upstream returned HTTP {status}',
                                http_status=status,
                            )
                        if consume is not None:
                            streaming = True
                            return consume(resp)
                        raw = resp.read(eff_max_bytes + 1)
                        truncated = len(raw) > eff_max_bytes
                        if truncated:
                            raw = raw[:eff_max_bytes]
                        return {
                            'url': url,
                            'final_url': current_url,
                            'status': status,
                            'content_type': content_type,
                            'body': raw,
                            'bytes': len(raw),
                            'truncated': truncated,
                            'redirects': hops,
                        }
                except (PermissionError, ValueError, SearchTransportError):
                    raise
                except ssl.SSLError as exc:
                    if scheme == 'https' and not streaming and not tls_retry and self.https_connection is HTTPSConnection:
                        tls_retry = True
                        continue
                    raise SearchTransportError('fetch_transport_error', f'fetch TLS error: {exc}', http_status=502) from None
                except TimeoutError as exc:
                    raise SearchTransportError('fetch_timeout', f'fetch timed out: {exc}', http_status=504) from None
                except OSError as exc:
                    raise SearchTransportError('fetch_transport_error', f'fetch unreachable: {exc}', http_status=502) from None
                finally:
                    conn.close()
