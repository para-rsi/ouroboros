"""Public downloads use GPU16's dedicated HTTPS CONNECT proxy."""
from http.client import HTTPSConnection
import json
import os
from urllib.parse import urlsplit

from .control_plane import gpu16_only

DOWNLOAD_PROXY = 'http://127.0.0.1:17891'
PROXY_NAMES = ('http_proxy', 'https_proxy', 'all_proxy')
DIRECT = 'localhost,127.0.0.1,::1,.phanthy.com'
SEARCH_HOSTS = ('api.tavily.com', 'google.serper.dev')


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
