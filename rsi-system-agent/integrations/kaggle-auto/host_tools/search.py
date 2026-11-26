"""DeepSeek official Search/Fetch API client (host-side only).

Docs: POST https://api.deepseek.com/v1/tools/search | /v1/tools/fetch
- Bearer auth (DeepSeek API key); $0.75 per 1k successful searches.
- Key resolution: DEEPSEEK_API_KEY or an explicitly configured RSI_SEARCH_PROVIDER_FILE.
Never print or persist the key; this module runs on the host, not in sandboxes.
"""
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = 'https://api.deepseek.com'
KEY_FILE = os.environ.get('RSI_SEARCH_PROVIDER_FILE')
_TIMEOUT = 60
_RETRY_HTTP_CODES = {429, 500, 502, 503, 504}


def _key():
    key = os.environ.get('DEEPSEEK_API_KEY') or os.environ.get('DSH_SMOKE_DEEPSEEK_API_KEY')
    if key:
        return key.strip()
    key_file = os.environ.get('RSI_SEARCH_PROVIDER_FILE') or KEY_FILE
    if key_file:
        for line in Path(key_file).read_text().splitlines():
            m = re.match(r'\s*(?:export\s+)?(?:DSH_SMOKE_)?DEEPSEEK_API_KEY\s*=\s*(.*)', line)
            if m:
                return m.group(1).strip().strip('"').strip("'")
    raise RuntimeError('No DeepSeek API key (set DEEPSEEK_API_KEY)')


def _post(path, payload, timeout=_TIMEOUT, attempts=4):
    body = json.dumps(payload).encode()
    api_key = _key()
    opener = urllib.request.build_opener()
    last_exc = None
    for attempt in range(max(1, attempts)):
        req = urllib.request.Request(BASE + path, data=body, method='POST')
        req.add_header('Authorization', 'Bearer ' + api_key)
        req.add_header('Content-Type', 'application/json')
        try:
            with opener.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode('utf-8', 'replace'))
        except urllib.error.HTTPError as exc:
            if exc.code not in _RETRY_HTTP_CODES or attempt + 1 >= attempts:
                raise
            last_exc = exc
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
            if attempt + 1 >= attempts:
                raise
            last_exc = exc
        time.sleep(min(4.0, 0.5 * (2 ** attempt)))
    raise last_exc


def search(query, count=10, need_content=False, ori_question=None, timeout=_TIMEOUT):
    payload = {'query': query, 'count': max(1, min(50, count)), 'need_content': bool(need_content)}
    if ori_question:
        payload['ori_question'] = ori_question
    data = _post('/v1/tools/search', payload, timeout=timeout)
    return data.get('results', [])


def fetch(url, timeout=_TIMEOUT):
    data = _post('/v1/tools/fetch', {'url': url}, timeout=timeout)
    return data.get('title', ''), data.get('content', '')


def facts_block(results, max_items=6, max_chars=1200):
    """Facts-only rendering for research assists: sources + snippets, no methods."""
    lines = []
    for r in results[:max_items]:
        lines.append('- %s\n  %s\n  authority=%s rerank=%.2f%s' % (
            r.get('title', ''), r.get('url', ''), r.get('authority'),
            float(r.get('rerank_score') or 0),
            (' date=' + str(r.get('date'))) if r.get('date') else ''))
        summary = (r.get('summary') or r.get('snippet') or '').strip()
        if summary:
            lines.append('  ' + summary[:max_chars].replace('\n', ' '))
    return '\n'.join(lines)
