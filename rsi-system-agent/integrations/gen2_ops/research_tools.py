"""Explicit GPU16 research-provider adapter."""
from urllib.parse import urlsplit, urlunsplit

from .control_plane import env_file, gpu16_only
from .help_bridge import redact_text
from .proxy_guard import SearchTransport

SEARCH_KEYS = {'tavily': 'TAVILY_API_KEY', 'serper': 'SERPER_API_KEY'}


def compact_url(value):
    try:
        url = urlsplit(value or '')
        if url.scheme in ('http', 'https') and url.hostname and url.username is None:
            return urlunsplit((url.scheme, url.netloc, url.path, '', ''))[:1200]
    except ValueError:
        pass
    return ''


class WebSearch:
    def __init__(self, env_path, *, fetch=None):
        self.env_path, self.fetch = env_path, fetch or SearchTransport()

    def search(self, provider, query, limit=5):
        if (provider not in SEARCH_KEYS or not isinstance(query, str)
                or not 0 < len(query.strip()) <= 1200 or type(limit) is not int or not 1 <= limit <= 10):
            raise ValueError('invalid explicit search provider, query, or result limit')
        gpu16_only()
        key_name = SEARCH_KEYS[provider]
        key = env_file(self.env_path, {key_name}).get(key_name)
        if not key:
            return {
                'ok': False,
                'provider': provider,
                'status': 'missing_provider_credential',
                'error_code': 'missing_provider_credential',
                'http_status': 401,
                'message': f'missing credential {key_name} for {provider}',
                'results': [],
            }
        if provider == 'tavily':
            data = self.fetch.post_json('https://api.tavily.com/search',
                                        {'query': query, 'max_results': limit, 'search_depth': 'basic'},
                                        {'Authorization': 'Bearer ' + key})
            rows, link, snippet = data.get('results') or [], 'url', 'content'
        else:
            data = self.fetch.post_json('https://google.serper.dev/search', {'q': query, 'num': limit}, {'X-API-KEY': key})
            rows, link, snippet = data.get('organic') or [], 'link', 'snippet'
        if not isinstance(rows, list):
            raise ValueError('invalid search response')
        results = []
        for row in rows[:limit]:
            if not isinstance(row, dict) or not isinstance(row.get(link), str):
                continue
            url = compact_url(row[link].replace(key, ''))
            if url:
                title = row.get('title') if isinstance(row.get('title'), str) else ''
                text = row.get(snippet) if isinstance(row.get(snippet), str) else ''
                results.append({'title': redact_text(title.replace(key, '[redacted]'), max_len=180),
                                'snippet': redact_text(text.replace(key, '[redacted]'), max_len=600), 'url': url})
        return {'ok': True, 'provider': provider, 'status': 'ok', 'results': results}
