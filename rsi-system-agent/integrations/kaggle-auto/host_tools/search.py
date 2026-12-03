"""Host-side multi-provider Web Search/Fetch client with strict proxy & SSRF guards.

Search failover (RSI_SEARCH_PROVIDERS): serper -> tavily -> deepseek
Fetch failover  (RSI_FETCH_PROVIDERS):  jina -> tavily -> deepseek
Never print, log, or return API keys; never route search/fetch via Codex proxy port 17890.
"""
import ipaddress, json, os, re, socket, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

BASE = 'https://api.deepseek.com'
KEY_FILE = os.environ.get('RSI_SEARCH_PROVIDER_FILE')
DEFAULT_ENV_FILE = Path.home() / '.config/rsi/search-provider.env'
DEFAULT_FALLBACK_PROXY = 'http://127.0.0.1:17891'
_FORBIDDEN_PORT, _TIMEOUT, _MAX_FETCH_CHARS = 17890, 60, 200000
_RETRY_HTTP_CODES = {429, 500, 502, 503, 504}
_ENV_RE = re.compile(r'^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$')


class SearchError(RuntimeError):
    def __init__(self, message, errors=None, status=None):
        super().__init__(message)
        self.errors, self.status = list(errors or []), status


def _load_env_file(path=None):
    p = Path(path or os.environ.get('RSI_SEARCH_PROVIDER_ENV') or os.environ.get('RSI_SEARCH_PROVIDER_FILE') or KEY_FILE or DEFAULT_ENV_FILE).expanduser()
    if not p.is_file(): return {}
    try: lines = p.read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError: return {}
    out = {}
    for s in (ln.strip() for ln in lines):
        m = _ENV_RE.match(s) if s and not s.startswith('#') else None
        if not m: continue
        v = m.group(2).strip()
        out[m.group(1)] = v[1:-1] if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'") else v.split(' #', 1)[0].strip()
    return out


def _get_env(*names):
    for n in names:
        if (v := (os.environ.get(n) or '').strip()): return v
    loaded = _load_env_file()
    return next(((loaded.get(n) or '').strip() for n in names if (loaded.get(n) or '').strip()), '')

def _key():
    if (key := _get_env('DEEPSEEK_API_KEY', 'DSH_SMOKE_DEEPSEEK_API_KEY')): return key
    raise RuntimeError('No DeepSeek API key (set DEEPSEEK_API_KEY)')

def _fallback_proxy():
    raw = os.environ.get('RSI_SEARCH_FALLBACK_PROXY')
    if raw is None: raw = _load_env_file().get('RSI_SEARCH_FALLBACK_PROXY', DEFAULT_FALLBACK_PROXY)
    val = str(raw or '').strip()
    if not val or val.lower() in ('none', 'off', 'false', '0'): return None
    parsed = urllib.parse.urlparse(val if '://' in val else 'http://' + val)
    if parsed.port == _FORBIDDEN_PORT or f':{_FORBIDDEN_PORT}' in (parsed.netloc or ''):
        raise ValueError(f'Forbidden proxy port {_FORBIDDEN_PORT} for search/fetch traffic')
    return val

def _open_bytes(url, data=None, headers=None, timeout=_TIMEOUT, method='GET'):
    proxy = _fallback_proxy()
    def _req():
        req = urllib.request.Request(url, data=data, method=method)
        for k, v in (headers or {}).items(): req.add_header(k, v)
        return req
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(_req(), timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError: raise
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
        if not proxy: raise
        with urllib.request.build_opener(urllib.request.ProxyHandler({'http': proxy, 'https': proxy})).open(_req(), timeout=timeout) as resp:
            return resp.read()

def _post_json(url, payload, headers, timeout=_TIMEOUT):
    hdrs = {'Content-Type': 'application/json', 'Accept': 'application/json', **headers}
    return json.loads(_open_bytes(url, json.dumps(payload).encode('utf-8'), hdrs, timeout, 'POST').decode('utf-8', 'replace'))

def _post(path, payload, timeout=_TIMEOUT, attempts=4):
    hdrs, last_exc = {'Authorization': 'Bearer ' + _key()}, None
    for attempt in range(max(1, attempts)):
        try: return _post_json(BASE + path, payload, hdrs, timeout)
        except urllib.error.HTTPError as exc:
            if exc.code not in _RETRY_HTTP_CODES or attempt + 1 >= attempts: raise
            last_exc = exc
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
            if attempt + 1 >= attempts: raise
            last_exc = exc
        time.sleep(min(4.0, 0.5 * (2 ** attempt)))
    raise last_exc

def _err(provider, exc=None, etype='Error', reason='error'):
    if exc is None: return {'provider': provider, 'http_status': None, 'error_type': etype, 'reason': reason}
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
    p = urllib.parse.urlparse(u)
    if p.scheme.lower() not in ('http', 'https') or not p.hostname:
        raise ValueError('Only http:// and https:// URLs with a valid host are allowed')
    host = p.hostname.lower().rstrip('.')
    if host in ('localhost', 'localhost.localdomain') or host.endswith(('.localhost', '.local', '.internal')):
        raise ValueError('Blocked local fetch host')
    try:
        if _bad(ipaddress.ip_address(host)): raise ValueError('Blocked non-public fetch IP')
        return u
    except ValueError as exc:
        if 'Blocked' in str(exc): raise
    if re.fullmatch(r'[0-9.xXa-fA-F]+', host):
        try:
            if _bad(ipaddress.IPv4Address(socket.inet_aton(host))): raise ValueError('Blocked non-public fetch IP')
        except OSError: pass
    try: infos = socket.getaddrinfo(host, p.port or (443 if p.scheme == 'https' else 80), type=socket.SOCK_STREAM)
    except socket.gaierror: return u
    if any(_bad(ipaddress.ip_address(i[4][0])) for i in infos):
        raise ValueError('Blocked non-public resolved fetch IP')
    return u


def _run_failover(env_name, default_providers, runner):
    raw = (os.environ.get(env_name) or '').strip()
    provs = [p.strip().lower() for p in raw.split(',') if p.strip()] if raw else list(default_providers)
    errors = []
    for prov in provs:
        try:
            res, err = runner(prov)
            if err is not None: errors.append(err); continue
            return prov, res, errors, ''
        except ValueError as exc:
            if 'Forbidden proxy port' in str(exc): raise
            errors.append(_err(prov, exc))
        except Exception as exc:
            errors.append(_err(prov, exc))
    summary = '; '.join(f"{e['provider']}:{e['http_status'] or e['error_type']}" for e in errors) or 'no_providers'
    return None, None, errors, summary


def web_search(query, max_results=10, *, count=None, need_content=False, ori_question=None, timeout=_TIMEOUT):
    _fallback_proxy()
    limit = max(1, min(50, int(count if count is not None else max_results)))
    def _one(prov):
        if prov == 'tavily':
            if not (key := _get_env('TAVILY_API_KEY')): return None, _err(prov, etype='MissingKey', reason='missing_key')
            data = _post_json('https://api.tavily.com/search', {'api_key': key, 'query': query, 'max_results': limit, 'search_depth': 'basic'}, {}, timeout)
            return ([{'title': r.get('title') or '', 'url': r.get('url') or '', 'summary': r.get('content') or '', 'snippet': r.get('content') or '', 'rerank_score': float(r.get('score') or 0.0), 'authority': None, 'date': r.get('published_date') or '', 'provider': 'tavily'} for r in (data.get('results') or [])[:limit]], None)
        if prov == 'serper':
            if not (key := _get_env('SERPER_API_KEY')): return None, _err(prov, etype='MissingKey', reason='missing_key')
            data = _post_json('https://google.serper.dev/search', {'q': query, 'num': limit}, {'X-API-KEY': key}, timeout)
            return ([{'title': r.get('title') or '', 'url': r.get('link') or r.get('url') or '', 'summary': r.get('snippet') or '', 'snippet': r.get('snippet') or '', 'rerank_score': round(1.0 / max(1, int(r.get('position') or i)), 4), 'authority': None, 'date': r.get('date') or '', 'provider': 'serper'} for i, r in enumerate((data.get('organic') or [])[:limit], 1)], None)
        if prov == 'deepseek':
            try: _key()
            except RuntimeError: return None, _err(prov, etype='MissingKey', reason='missing_key')
            payload = {'query': query, 'count': limit, 'need_content': bool(need_content), **({'ori_question': ori_question} if ori_question else {})}
            return ([{**r, 'provider': r.get('provider') or 'deepseek'} for r in (_post('/v1/tools/search', payload, timeout=timeout).get('results') or [])], None)
        return None, _err(prov, etype='UnknownProvider', reason='unknown')
    prov, items, errors, summary = _run_failover('RSI_SEARCH_PROVIDERS', ('serper', 'tavily', 'deepseek'), _one)
    if prov: return {'status': 'ok', 'provider': prov, 'n_results': len(items), 'results': items, 'errors': errors}
    return {'status': 'error', 'provider': None, 'n_results': 0, 'results': [], 'errors': errors, 'error': summary}


def web_fetch(url, timeout=_TIMEOUT, max_chars=_MAX_FETCH_CHARS):
    _fallback_proxy()
    clean_url = _validate_fetch_url(url)
    def _one(prov):
        if prov == 'tavily':
            if not (key := _get_env('TAVILY_API_KEY')): return None, _err(prov, etype='MissingKey', reason='missing_key')
            data = _post_json('https://api.tavily.com/extract', {'api_key': key, 'urls': [clean_url]}, {}, timeout)
            first = next((r for r in (data.get('results') or []) if (r.get('raw_content') or r.get('content'))), None)
            return ((str(first.get('title') or ''), str(first.get('raw_content') or first.get('content') or '')), None) if first else (None, _err(prov, etype='EmptyContent', reason='empty'))
        if prov == 'jina':
            txt = _open_bytes('https://r.jina.ai/' + clean_url, headers={'Accept': 'text/markdown', 'User-Agent': 'rsi-agent-host-tools/1.0'}, timeout=timeout).decode('utf-8', 'replace').strip()
            if not txt: return None, _err(prov, etype='EmptyContent', reason='empty')
            m = re.search(r'^Title:\s*(.+)$', txt, re.M)
            return (m.group(1).strip() if m else '', txt), None
        if prov == 'deepseek':
            try: _key()
            except RuntimeError: return None, _err(prov, etype='MissingKey', reason='missing_key')
            data = _post('/v1/tools/fetch', {'url': clean_url}, timeout=timeout)
            title, content = str(data.get('title') or ''), str(data.get('content') or '')
            return ((title, content), None) if content else (None, _err(prov, etype='EmptyContent', reason='empty'))
        return None, _err(prov, etype='UnknownProvider', reason='unknown')
    prov, pair, errors, summary = _run_failover('RSI_FETCH_PROVIDERS', ('jina', 'tavily', 'deepseek'), _one)
    if prov:
        title, content = pair[0], (pair[1][:max_chars] if max_chars and len(pair[1]) > max_chars else pair[1])
        return {'status': 'ok', 'provider': prov, 'url': clean_url, 'title': title, 'content': content, 'text': content, 'errors': errors}
    return {'status': 'error', 'provider': None, 'url': clean_url, 'title': '', 'content': '', 'text': '', 'errors': errors, 'error': summary}


def _raise_all_failed(kind, res):
    statuses = [e['http_status'] for e in res['errors'] if isinstance(e.get('http_status'), int)]
    raise SearchError(f'All {kind} providers failed: ' + res['error'], errors=res['errors'], status=(statuses[-1] if statuses else None))

def search(query, count=10, need_content=False, ori_question=None, timeout=_TIMEOUT):
    res = web_search(query, max_results=count, need_content=need_content, ori_question=ori_question, timeout=timeout)
    return res['results'] if res['status'] == 'ok' else _raise_all_failed('search', res)

def fetch(url, timeout=_TIMEOUT):
    res = web_fetch(url, timeout=timeout)
    return (res['title'], res['content']) if res['status'] == 'ok' else _raise_all_failed('fetch', res)


def facts_block(results, max_items=6, max_chars=1200):
    """Facts-only rendering for research assists: sources + snippets, no methods."""
    lines = []
    for r in results[:max_items]:
        lines.append('- %s\n  %s\n  authority=%s rerank=%.2f%s%s' % (
            r.get('title', ''), r.get('url', ''), r.get('authority'), float(r.get('rerank_score') or 0),
            (' date=' + str(r.get('date'))) if r.get('date') else '',
            (' provider=' + str(r.get('provider'))) if r.get('provider') else ''))
        if (summary := (r.get('summary') or r.get('snippet') or '').strip()):
            lines.append('  ' + summary[:max_chars].replace('\n', ' '))
    return '\n'.join(lines)
