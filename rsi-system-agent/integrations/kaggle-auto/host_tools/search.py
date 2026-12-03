"""Host-side multi-provider Web Search/Fetch client with strict proxy & SSRF guards.

Search failover (RSI_SEARCH_PROVIDERS): serper -> tavily -> deepseek
Fetch failover  (RSI_FETCH_PROVIDERS):  jina -> tavily -> deepseek
Never print, log, or return API keys; never route search/fetch via Codex proxy port 17890.
"""
import base64, ipaddress, json, os, re, socket, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

BASE = 'https://api.deepseek.com'
KEY_FILE = os.environ.get('RSI_SEARCH_PROVIDER_FILE')
DEFAULT_ENV_FILE = Path.home() / '.config/rsi/search-provider.env'
DEFAULT_FALLBACK_PROXY = 'http://127.0.0.1:17891'
_FORBIDDEN_PORT, _TIMEOUT, _MAX_FETCH_CHARS = 17890, 60, 200000
_RETRY_HTTP_CODES = {429, 500, 502, 503, 504}
_ALLOWED_FETCH_PORTS = {80, 443}
_AUTH_HEADERS = {'authorization', 'x-api-key', 'proxy-authorization'}
_ENV_RE = re.compile(r'^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$')
_IPV6_HP_RE = re.compile(r'^\[([0-9a-fA-F:.]+)\](?::([0-9]+))?$')
_HOST_RE = re.compile(r'^[A-Za-z0-9.-]+$')


class SearchError(RuntimeError):
    def __init__(self, message, errors=None, status=None):
        super().__init__(message)
        self.errors, self.status = list(errors or []), status


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, 'Redirect blocked', headers, fp)

    def http_error_302(self, req, fp, code, msg, headers):
        raise urllib.error.HTTPError(req.full_url, code, 'Redirect blocked', headers, fp)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


class _ExplicitProxyHandler(urllib.request.ProxyHandler):
    """Explicit proxy handler that ignores ambient NO_PROXY and never unquotes hostport."""

    def proxy_open(self, req, proxy, type):
        orig_type = req.type
        proxy_type, user, password, hostport = urllib.request._parse_proxy(proxy)
        if proxy_type is None:
            proxy_type = orig_type
        if user and password:
            raw = f'{urllib.parse.unquote(user)}:{urllib.parse.unquote(password)}'.encode('utf-8')
            req.add_unredirected_header('Proxy-authorization', 'Basic ' + base64.b64encode(raw).decode('ascii'))
        req.set_proxy(hostport, proxy_type)
        return None if orig_type in (proxy_type, 'https') else self.parent.open(req, timeout=req.timeout)


def _parse_dotenv_value(raw):
    v = raw.strip()
    if not v or v.startswith('#'):
        return ''
    if v[0] in ('"', "'"):
        q, buf, i, n = v[0], [], 1, len(v)
        while i < n:
            ch = v[i]
            if q == '"' and ch == '\\' and i + 1 < n:
                nxt = v[i + 1]
                buf.append({'n': '\n', 'r': '\r', 't': '\t'}.get(nxt, nxt))
                i += 2
                continue
            if ch == q:
                rest = v[i + 1:].strip()
                return ''.join(buf) if (not rest or rest.startswith('#')) else None
            buf.append(ch)
            i += 1
        return None
    return re.split(r'[ \t]+#', v, maxsplit=1)[0].strip()


def _load_env_file(path=None):
    p = Path(path or os.environ.get('RSI_SEARCH_PROVIDER_ENV') or os.environ.get('RSI_SEARCH_PROVIDER_FILE') or KEY_FILE or DEFAULT_ENV_FILE).expanduser()
    try:
        if not p.is_file():
            return {}
        lines = p.read_text(encoding='utf-8').splitlines()
    except (OSError, UnicodeDecodeError):
        return {}
    out = {}
    for s in (ln.strip() for ln in lines):
        m = _ENV_RE.match(s) if s and not s.startswith('#') else None
        if not m:
            continue
        parsed = _parse_dotenv_value(m.group(2))
        if parsed is not None:
            out[m.group(1)] = parsed
    return out


def _get_env(*names):
    for n in names:
        if (v := (os.environ.get(n) or '').strip()):
            return v
    loaded = _load_env_file()
    return next(((loaded.get(n) or '').strip() for n in names if (loaded.get(n) or '').strip()), '')


def _key():
    if (key := _get_env('DEEPSEEK_API_KEY', 'DSH_SMOKE_DEEPSEEK_API_KEY')):
        return key
    raise RuntimeError('No DeepSeek API key (set DEEPSEEK_API_KEY)')


def _fallback_proxy():
    raw = os.environ.get('RSI_SEARCH_FALLBACK_PROXY')
    if raw is None:
        raw = _load_env_file().get('RSI_SEARCH_FALLBACK_PROXY', DEFAULT_FALLBACK_PROXY)
    val = str(raw or '').strip()
    if not val or val.lower() in ('none', 'off', 'false', '0'):
        return None
    if any(ord(c) <= 32 or ord(c) == 127 or c == '\\' for c in val):
        raise ValueError('Invalid search fallback proxy configuration')
    p = urllib.parse.urlsplit(val if '://' in val else 'http://' + val)
    scheme, netloc = p.scheme.lower(), p.netloc
    if not netloc or p.path not in ('', '/') or p.query or p.fragment:
        raise ValueError('Invalid search fallback proxy configuration')
    if '@' in netloc:
        userinfo, hostport = netloc.rsplit('@', 1)
        if '@' in userinfo:
            raise ValueError('Invalid search fallback proxy configuration')
    else:
        userinfo, hostport = None, netloc
    if '%' in hostport:
        if f':{_FORBIDDEN_PORT}' in urllib.parse.unquote(hostport):
            raise ValueError(f'Forbidden proxy port {_FORBIDDEN_PORT} for search/fetch traffic')
        raise ValueError('Invalid search fallback proxy configuration')
    if hostport.startswith('['):
        m = _IPV6_HP_RE.match(hostport)
        if not m:
            raise ValueError('Invalid search fallback proxy configuration')
        host, port_str = m.group(1), m.group(2)
        try:
            host = str(ipaddress.ip_address(host))
        except ValueError:
            raise ValueError('Invalid search fallback proxy configuration') from None
    else:
        if '[' in hostport or ']' in hostport or hostport.count(':') > 1:
            raise ValueError('Invalid search fallback proxy configuration')
        host, port_str = hostport.split(':', 1) if ':' in hostport else (hostport, None)
        if not host or not _HOST_RE.match(host) or (port_str is not None and not port_str.isdigit()):
            raise ValueError('Invalid search fallback proxy configuration')
    port = int(port_str) if port_str is not None else (443 if scheme == 'https' else 80)
    if not (1 <= port <= 65535):
        raise ValueError('Invalid search fallback proxy configuration')
    if port == _FORBIDDEN_PORT:
        raise ValueError(f'Forbidden proxy port {_FORBIDDEN_PORT} for search/fetch traffic')
    if scheme not in ('http', 'https'):
        raise ValueError('Invalid search fallback proxy configuration')
    auth = ''
    if userinfo is not None:
        if any(c in userinfo for c in ('/', '\\', '@')):
            raise ValueError('Invalid search fallback proxy configuration')
        if ':' in userinfo:
            u, pw = userinfo.split(':', 1)
            auth = urllib.parse.quote(urllib.parse.unquote(u), safe='') + ':' + urllib.parse.quote(urllib.parse.unquote(pw), safe='') + '@'
        else:
            auth = urllib.parse.quote(urllib.parse.unquote(userinfo), safe='') + '@'
    canon_host = f'[{host}]' if ':' in host else host
    return f'{scheme}://{auth}{canon_host}:{port}'


def _open_bytes(url, data=None, headers=None, timeout=_TIMEOUT, method='GET', deadline=None):
    proxy = _fallback_proxy()
    dl = deadline if deadline is not None else (time.monotonic() + max(0.1, float(timeout)))
    rem = dl - time.monotonic()
    if rem <= 0:
        raise TimeoutError('deadline_exhausted')

    def _req():
        req = urllib.request.Request(url, data=data, method=method)
        for k, v in (headers or {}).items():
            if k.lower() in _AUTH_HEADERS:
                req.add_unredirected_header(k, v)
            else:
                req.add_header(k, v)
        return req

    direct_t = max(0.1, min(rem * 0.5, 12.0)) if proxy else max(0.1, rem)
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
        with opener.open(_req(), timeout=direct_t) as resp:
            return resp.read()
    except urllib.error.HTTPError:
        raise
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
        if not proxy:
            raise
        rem2 = dl - time.monotonic()
        if rem2 <= 0.05:
            raise TimeoutError('deadline_exhausted')
        opener = urllib.request.build_opener(_ExplicitProxyHandler({'http': proxy, 'https': proxy}), _NoRedirectHandler())
        with opener.open(_req(), timeout=max(0.1, rem2)) as resp:
            return resp.read()


def _post_json(url, payload, headers, timeout=_TIMEOUT, deadline=None):
    hdrs = {'Content-Type': 'application/json', 'Accept': 'application/json', **headers}
    return json.loads(_open_bytes(url, json.dumps(payload).encode('utf-8'), hdrs, timeout, 'POST', deadline=deadline).decode('utf-8', 'replace'))


def _post(path, payload, timeout=_TIMEOUT, attempts=4, deadline=None):
    hdrs, last_exc = {'Authorization': 'Bearer ' + _key()}, None
    dl = deadline if deadline is not None else (time.monotonic() + max(0.1, float(timeout)))
    n_att = max(1, attempts)
    for attempt in range(n_att):
        rem = dl - time.monotonic()
        if rem <= 0.05:
            break
        att_dl = dl if attempt + 1 >= n_att else min(dl, time.monotonic() + max(0.2, min(rem * 0.5, 15.0)))
        try:
            return _post_json(BASE + path, payload, hdrs, timeout=rem, deadline=att_dl)
        except urllib.error.HTTPError as exc:
            if exc.code not in _RETRY_HTTP_CODES or attempt + 1 >= n_att:
                raise
            last_exc = exc
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
            if attempt + 1 >= n_att:
                raise
            last_exc = exc
        sleep_s = min(4.0, 0.5 * (2 ** attempt), max(0.0, dl - time.monotonic() - 0.1))
        if sleep_s <= 0:
            break
        time.sleep(sleep_s)
    raise last_exc if last_exc is not None else TimeoutError('deadline_exhausted')


def _err(provider, exc=None, etype='Error', reason='error'):
    if exc is None:
        return {'provider': provider, 'http_status': None, 'error_type': etype, 'reason': reason}
    if isinstance(exc, urllib.error.HTTPError):
        return {'provider': provider, 'http_status': int(exc.code), 'error_type': 'HTTPError', 'reason': f'HTTP {int(exc.code)}'}
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return {'provider': provider, 'http_status': None, 'error_type': 'TimeoutError', 'reason': 'timeout'}
    r = type(exc.reason).__name__ if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, BaseException) else type(exc).__name__
    return {'provider': provider, 'http_status': None, 'error_type': type(exc).__name__, 'reason': r}


def _validate_fetch_url(url):
    def _bad(ip):
        ip = getattr(ip, 'ipv4_mapped', None) or ip
        return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified or not ip.is_global

    u = str(url or '').strip()
    if not u or any(ord(c) <= 32 or ord(c) == 127 or c in ('\\', '#') for c in u):
        raise ValueError('Invalid or ambiguous fetch URL')
    p = urllib.parse.urlsplit(u)
    scheme = p.scheme.lower()
    if scheme not in ('http', 'https') or not p.hostname:
        raise ValueError('Only http:// and https:// URLs with a valid host are allowed')
    if p.username is not None or p.password is not None or '@' in p.netloc:
        raise ValueError('Blocked fetch URL with userinfo')
    if p.fragment:
        raise ValueError('Blocked fetch URL with fragment')
    try:
        explicit_port = p.port
    except ValueError:
        raise ValueError('Invalid fetch URL port') from None
    port = explicit_port if explicit_port is not None else (443 if scheme == 'https' else 80)
    if port not in _ALLOWED_FETCH_PORTS:
        raise ValueError('Blocked non-standard fetch port')
    if '..' in urllib.parse.unquote(p.path).split('/'):
        raise ValueError('Blocked fetch URL path traversal')
    host = p.hostname.lower().rstrip('.')
    if not host or host in ('localhost', 'localhost.localdomain') or host.endswith(('.localhost', '.local', '.internal')):
        raise ValueError('Blocked local fetch host')
    is_ip_literal = False
    try:
        ip_obj = ipaddress.ip_address(host)
        if _bad(ip_obj):
            raise ValueError('Blocked non-public fetch IP')
        host, is_ip_literal = str(ip_obj), True
    except ValueError as exc:
        if 'Blocked' in str(exc):
            raise
    if not is_ip_literal and re.fullmatch(r'[0-9.xXa-fA-F]+', host):
        try:
            if _bad(ipaddress.IPv4Address(socket.inet_aton(host))):
                raise ValueError('Blocked non-public fetch IP')
        except OSError:
            pass
    if not is_ip_literal:
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except (socket.gaierror, OSError):
            raise ValueError('Blocked unresolvable fetch host') from None
        if not infos:
            raise ValueError('Blocked unresolvable fetch host')
        if any(_bad(ipaddress.ip_address(i[4][0])) for i in infos):
            raise ValueError('Blocked non-public resolved fetch IP')
    host_fmt = f'[{host}]' if ':' in host else host
    default_port = 443 if scheme == 'https' else 80
    netloc = host_fmt if port == default_port else f'{host_fmt}:{port}'
    safe_path = urllib.parse.quote(p.path, safe="/%+-._~:@!$&'()*,;=")
    safe_query = urllib.parse.quote(p.query, safe="=&%+-._~:@!$'()*,;/")
    return urllib.parse.urlunsplit((scheme, netloc, safe_path, safe_query, ''))


def _req_str(val, *, default=''):
    if val is None:
        return default
    if not isinstance(val, str):
        raise ValueError('Malformed non-string field')
    return val


def _norm_search_item(provider, title, url, snippet, score, date='', authority=None):
    t = _req_str(title)
    u = _req_str(url)
    s = _req_str(snippet)
    d = _req_str(date)
    if not u.strip():
        raise ValueError('Malformed search result missing url')
    if authority is not None and not isinstance(authority, (str, int, float)):
        raise ValueError('Malformed authority field')
    return {
        'title': t, 'url': u, 'summary': s, 'snippet': s,
        'rerank_score': float(score), 'authority': authority, 'date': d, 'provider': provider,
    }


def _run_failover(env_name, default_providers, runner, deadline, *, allow_empty_ok=False):
    raw = (os.environ.get(env_name) or '').strip()
    provs = [p.strip().lower() for p in raw.split(',') if p.strip()] if raw else list(default_providers)
    errors, empty_prov = [], None
    for idx, prov in enumerate(provs):
        rem = deadline - time.monotonic()
        if rem <= 0.05:
            errors.append(_err(prov, etype='TimeoutError', reason='deadline_exhausted'))
            break
        n_left = len(provs) - idx
        prov_dl = deadline if n_left <= 1 else min(deadline, time.monotonic() + max(0.2, rem * 0.55))
        try:
            res, err = runner(prov, prov_dl)
            if err is not None:
                errors.append(err)
                if err.get('error_type') == 'EmptyResults' and empty_prov is None:
                    empty_prov = prov
                continue
            return prov, res, errors, ''
        except ValueError as exc:
            if 'Forbidden proxy port' in str(exc) or 'Invalid search fallback proxy' in str(exc):
                raise
            errors.append(_err(prov, exc))
        except Exception as exc:
            errors.append(_err(prov, exc))
    if allow_empty_ok and empty_prov is not None and not any(e['error_type'] not in ('EmptyResults', 'MissingKey') for e in errors):
        return empty_prov, [], errors, ''
    summary = '; '.join(f"{e['provider']}:{e['http_status'] or e['error_type']}" for e in errors) or 'no_providers'
    return None, None, errors, summary


def web_search(query, max_results=10, *, count=None, need_content=False, ori_question=None, timeout=_TIMEOUT):
    _fallback_proxy()
    limit = max(1, min(50, int(count if count is not None else max_results)))
    deadline = time.monotonic() + max(0.1, float(timeout))

    def _one(prov, prov_dl):
        if prov == 'tavily':
            if not (key := _get_env('TAVILY_API_KEY')):
                return None, _err(prov, etype='MissingKey', reason='missing_key')
            data = _post_json('https://api.tavily.com/search', {'api_key': key, 'query': query, 'max_results': limit, 'search_depth': 'basic'}, {}, timeout, deadline=prov_dl)
            if not isinstance(data, dict) or not isinstance(data.get('results'), list):
                return None, _err(prov, etype='MalformedResponse', reason='malformed')
            items = []
            for r in data['results'][:limit]:
                if not isinstance(r, dict):
                    return None, _err(prov, etype='MalformedResponse', reason='malformed')
                items.append(_norm_search_item('tavily', r.get('title'), r.get('url'), r.get('content'), r.get('score') or 0.0, r.get('published_date')))
            return (items, None) if items else (None, _err(prov, etype='EmptyResults', reason='empty_results'))
        if prov == 'serper':
            if not (key := _get_env('SERPER_API_KEY')):
                return None, _err(prov, etype='MissingKey', reason='missing_key')
            data = _post_json('https://google.serper.dev/search', {'q': query, 'num': limit}, {'X-API-KEY': key}, timeout, deadline=prov_dl)
            if not isinstance(data, dict):
                return None, _err(prov, etype='MalformedResponse', reason='malformed')
            raw_list = data.get('organic', [])
            if raw_list is None:
                raw_list = []
            if not isinstance(raw_list, list):
                return None, _err(prov, etype='MalformedResponse', reason='malformed')
            items = []
            for i, r in enumerate(raw_list[:limit], 1):
                if not isinstance(r, dict):
                    return None, _err(prov, etype='MalformedResponse', reason='malformed')
                link = r.get('link') if r.get('link') is not None else r.get('url')
                items.append(_norm_search_item('serper', r.get('title'), link, r.get('snippet'), round(1.0 / max(1, int(r.get('position') or i)), 4), r.get('date')))
            return (items, None) if items else (None, _err(prov, etype='EmptyResults', reason='empty_results'))
        if prov == 'deepseek':
            try:
                _key()
            except RuntimeError:
                return None, _err(prov, etype='MissingKey', reason='missing_key')
            payload = {'query': query, 'count': limit, 'need_content': bool(need_content), **({'ori_question': ori_question} if ori_question else {})}
            data = _post('/v1/tools/search', payload, timeout=timeout, deadline=prov_dl)
            if not isinstance(data, dict) or not isinstance(data.get('results'), list):
                return None, _err(prov, etype='MalformedResponse', reason='malformed')
            items = []
            for r in data['results'][:limit]:
                if not isinstance(r, dict):
                    return None, _err(prov, etype='MalformedResponse', reason='malformed')
                snip = r.get('summary') if r.get('summary') is not None else r.get('snippet')
                p_name = _req_str(r.get('provider'), default='deepseek') or 'deepseek'
                items.append(_norm_search_item(p_name, r.get('title'), r.get('url'), snip, r.get('rerank_score') or 0.0, r.get('date'), r.get('authority')))
            return (items, None) if items else (None, _err(prov, etype='EmptyResults', reason='empty_results'))
        return None, _err('unknown_provider', etype='UnknownProvider', reason='unknown')

    prov, items, errors, summary = _run_failover('RSI_SEARCH_PROVIDERS', ('serper', 'tavily', 'deepseek'), _one, deadline, allow_empty_ok=True)
    if prov:
        return {'status': 'ok', 'provider': prov, 'n_results': len(items), 'results': items, 'errors': errors}
    return {'status': 'error', 'provider': None, 'n_results': 0, 'results': [], 'errors': errors, 'error': summary}


def web_fetch(url, timeout=_TIMEOUT, max_chars=_MAX_FETCH_CHARS):
    _fallback_proxy()
    clean_url = _validate_fetch_url(url)
    deadline = time.monotonic() + max(0.1, float(timeout))

    def _one(prov, prov_dl):
        if prov == 'tavily':
            if not (key := _get_env('TAVILY_API_KEY')):
                return None, _err(prov, etype='MissingKey', reason='missing_key')
            data = _post_json('https://api.tavily.com/extract', {'api_key': key, 'urls': [clean_url]}, {}, timeout, deadline=prov_dl)
            if not isinstance(data, dict) or not isinstance(data.get('results'), list):
                return None, _err(prov, etype='MalformedResponse', reason='malformed')
            malformed = False
            for r in data['results']:
                if not isinstance(r, dict):
                    malformed = True
                    continue
                rc, ct, tt = r.get('raw_content'), r.get('content'), r.get('title')
                if (rc is not None and not isinstance(rc, str)) or (ct is not None and not isinstance(ct, str)) or (tt is not None and not isinstance(tt, str)):
                    malformed = True
                    continue
                body = rc if (isinstance(rc, str) and rc.strip()) else (ct if (isinstance(ct, str) and ct.strip()) else '')
                if body:
                    return (tt or '', body), None
            return None, _err(prov, etype='MalformedResponse' if malformed else 'EmptyContent', reason='malformed' if malformed else 'empty')
        if prov == 'jina':
            txt = _open_bytes('https://r.jina.ai/' + clean_url, headers={'Accept': 'text/markdown', 'User-Agent': 'rsi-agent-host-tools/1.0'}, timeout=timeout, deadline=prov_dl).decode('utf-8', 'replace').strip()
            if not txt:
                return None, _err(prov, etype='EmptyContent', reason='empty')
            m = re.search(r'^Title:[ \t]*([^\r\n]+)$', txt, re.M)
            return (m.group(1).strip() if m else '', txt), None
        if prov == 'deepseek':
            try:
                _key()
            except RuntimeError:
                return None, _err(prov, etype='MissingKey', reason='missing_key')
            data = _post('/v1/tools/fetch', {'url': clean_url}, timeout=timeout, deadline=prov_dl)
            if not isinstance(data, dict):
                return None, _err(prov, etype='MalformedResponse', reason='malformed')
            tt, ct = data.get('title'), data.get('content')
            if (tt is not None and not isinstance(tt, str)) or (ct is not None and not isinstance(ct, str)):
                return None, _err(prov, etype='MalformedResponse', reason='malformed')
            if not ct or not ct.strip():
                return None, _err(prov, etype='EmptyContent', reason='empty')
            return (tt or '', ct), None
        return None, _err('unknown_provider', etype='UnknownProvider', reason='unknown')

    prov, pair, errors, summary = _run_failover('RSI_FETCH_PROVIDERS', ('jina', 'tavily', 'deepseek'), _one, deadline)
    if prov:
        title, raw_content = pair
        content = raw_content[:max_chars] if (max_chars is not None and max_chars > 0 and len(raw_content) > max_chars) else raw_content
        return {'status': 'ok', 'provider': prov, 'url': clean_url, 'title': title, 'content': content, 'text': content, 'errors': errors}
    return {'status': 'error', 'provider': None, 'url': clean_url, 'title': '', 'content': '', 'text': '', 'errors': errors, 'error': summary}


def _aggregate_http_status(errors):
    statuses = [e['http_status'] for e in errors if isinstance(e.get('http_status'), int)]
    if not statuses:
        return None
    rank = lambda s: 0 if s == 429 else (1 if 500 <= s < 600 else (2 if s == 402 else (3 if s in (401, 403) else 4)))
    return min(statuses, key=rank)


def _raise_all_failed(kind, res):
    raise SearchError(f'All {kind} providers failed: ' + res['error'], errors=res['errors'], status=_aggregate_http_status(res['errors']))


def search(query, count=10, need_content=False, ori_question=None, timeout=_TIMEOUT):
    res = web_search(query, max_results=count, need_content=need_content, ori_question=ori_question, timeout=timeout)
    return res['results'] if res['status'] == 'ok' else _raise_all_failed('search', res)


def fetch(url, timeout=_TIMEOUT):
    res = web_fetch(url, timeout=timeout, max_chars=None)
    return (res['title'], res['content']) if res['status'] == 'ok' else _raise_all_failed('fetch', res)


def facts_block(results, max_items=6, max_chars=1200):
    """Facts-only rendering for research assists: sources + snippets, no methods."""
    lines = []
    for r in results[:max_items]:
        lines.append('- %s\n  %s\n  authority=%s rerank=%.2f%s%s' % (
            r.get('title', ''), r.get('url', ''), r.get('authority'), float(r.get('rerank_score') or 0),
            (' date=' + str(r.get('date'))) if r.get('date') else '',
            (' provider=' + str(r.get('provider'))) if r.get('provider') else ''))
        raw_s = r.get('summary') if isinstance(r.get('summary'), str) else (r.get('snippet') if isinstance(r.get('snippet'), str) else '')
        if (summary := raw_s.strip()):
            lines.append('  ' + summary[:max_chars].replace('\n', ' '))
    return '\n'.join(lines)
