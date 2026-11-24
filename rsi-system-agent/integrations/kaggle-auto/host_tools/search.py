"""DeepSeek official Search/Fetch API client (host-side only).

Docs: POST https://api.deepseek.com/v1/tools/search | /v1/tools/fetch
- Bearer auth (DeepSeek API key); $0.75 per 1k successful searches.
- Key resolution: DEEPSEEK_API_KEY or an explicitly configured RSI_SEARCH_PROVIDER_FILE.
Never print or persist the key; this module runs on the host, not in sandboxes.
"""
import json
import os
import re
import urllib.request
from pathlib import Path

BASE = 'https://api.deepseek.com'
KEY_FILE = os.environ.get('RSI_SEARCH_PROVIDER_FILE')
_TIMEOUT = 60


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


def _post(path, payload, timeout=_TIMEOUT):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(), method='POST')
    req.add_header('Authorization', 'Bearer ' + _key())
    req.add_header('Content-Type', 'application/json')
    opener = urllib.request.build_opener()
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8', 'replace'))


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
