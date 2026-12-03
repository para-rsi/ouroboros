"""Unit tests for multi-provider search/fetch failover, proxy guards, and SSRF protection."""
import io
import json
import os
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

from rsi_agent.host_tools import search


class _FakeResp:
    def __init__(self, payload):
        self._raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode('utf-8')

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self._raw


class HostToolsSearchTests(unittest.TestCase):
    def _clean_env(self, extra=None):
        base = {
            'TAVILY_API_KEY': '',
            'SERPER_API_KEY': '',
            'DEEPSEEK_API_KEY': '',
            'DSH_SMOKE_DEEPSEEK_API_KEY': '',
            'RSI_SEARCH_PROVIDER_ENV': '/nonexistent/rsi-test-provider.env',
            'RSI_SEARCH_PROVIDER_FILE': '',
            'RSI_SEARCH_PROVIDERS': '',
            'RSI_FETCH_PROVIDERS': '',
            'RSI_SEARCH_FALLBACK_PROXY': 'http://127.0.0.1:17891',
        }
        if extra:
            base.update(extra)
        return base

    def test_env_file_parsing_quotes_exports_precedence_and_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / 'provider.env'
            env_file.write_text(
                '# comment line\n'
                'export TAVILY_API_KEY="tvly-file-secret"\n'
                "SERPER_API_KEY='serper-file-secret'\n"
                'DSH_SMOKE_DEEPSEEK_API_KEY=ds-file-secret # inline note\n',
                encoding='utf-8',
            )
            with patch.dict(os.environ, self._clean_env({'RSI_SEARCH_PROVIDER_ENV': str(env_file)})):
                self.assertEqual(search._get_env('TAVILY_API_KEY'), 'tvly-file-secret')
                self.assertEqual(search._get_env('SERPER_API_KEY'), 'serper-file-secret')
                self.assertEqual(search._key(), 'ds-file-secret')

            # Process os.environ overrides file value
            with patch.dict(os.environ, self._clean_env({
                'RSI_SEARCH_PROVIDER_ENV': str(env_file),
                'TAVILY_API_KEY': 'tvly-env-override',
            })):
                self.assertEqual(search._get_env('TAVILY_API_KEY'), 'tvly-env-override')

            # Missing env file does not crash
            with patch.dict(os.environ, self._clean_env({'RSI_SEARCH_PROVIDER_ENV': str(Path(tmp) / 'missing.env')})):
                self.assertEqual(search._load_env_file(), {})
                self.assertEqual(search._get_env('TAVILY_API_KEY'), '')

    def test_default_serper_then_tavily_then_deepseek_failover_without_key_leak(self):
        secrets = {
            'SERPER_API_KEY': 'serper-SUPER-SECRET-TOKEN-222',
            'TAVILY_API_KEY': 'tvly-SUPER-SECRET-TOKEN-111',
            'DSH_SMOKE_DEEPSEEK_API_KEY': 'deepseek-SUPER-SECRET-TOKEN-333',
        }

        # 1. Default chain starts with Serper
        seen_urls = []
        class SerperOkOpener:
            def open(self, req, timeout=60):
                seen_urls.append(req.full_url)
                return _FakeResp({
                    'organic': [
                        {'title': 'PyTorch', 'link': 'https://pytorch.org/', 'snippet': 'Deep learning framework', 'position': 1},
                    ]
                })

        with patch.dict(os.environ, self._clean_env(secrets)), \
             patch.object(search.urllib.request, 'build_opener', return_value=SerperOkOpener()):
            res = search.web_search('PyTorch', max_results=2)
        self.assertEqual(res['status'], 'ok')
        self.assertEqual(res['provider'], 'serper')
        self.assertEqual(res['n_results'], 1)
        self.assertEqual(res['results'][0]['provider'], 'serper')
        self.assertEqual(res['results'][0]['url'], 'https://pytorch.org/')
        self.assertEqual(res['results'][0]['summary'], 'Deep learning framework')
        self.assertEqual(seen_urls, ['https://google.serper.dev/search'])

        # 2. Serper 402 -> Tavily failover (and RSI_SEARCH_PROVIDERS=tavily override)
        class Serper402ToTavilyOpener:
            def open(self, req, timeout=60):
                if 'serper.dev' in req.full_url:
                    raise urllib.error.HTTPError(req.full_url, 402, 'Quota ' + secrets['SERPER_API_KEY'], {}, io.BytesIO(b''))
                return _FakeResp({
                    'results': [{'title': 'Tavily Hit', 'url': 'https://example.org/t', 'content': 'From tavily', 'score': 0.95, 'published_date': '2026-01-01'}]
                })

        with patch.dict(os.environ, self._clean_env(secrets)), \
             patch.object(search.urllib.request, 'build_opener', return_value=Serper402ToTavilyOpener()):
            res = search.web_search('PyTorch', max_results=2)
        self.assertEqual(res['status'], 'ok')
        self.assertEqual(res['provider'], 'tavily')
        self.assertEqual(res['results'][0]['url'], 'https://example.org/t')
        self.assertEqual(res['errors'][0]['provider'], 'serper')
        self.assertEqual(res['errors'][0]['http_status'], 402)
        self.assertNotIn(secrets['SERPER_API_KEY'], json.dumps(res))

        # 2b. Explicit RSI_SEARCH_PROVIDERS=tavily,serper,deepseek override
        class Tavily500ToSerperOpener:
            def open(self, req, timeout=60):
                if 'tavily.com' in req.full_url:
                    raise urllib.error.HTTPError(req.full_url, 500, 'Server Error', {}, io.BytesIO(b''))
                return _FakeResp({'organic': [{'title': 'Serper Fallback', 'link': 'https://example.org/s', 'snippet': 'ok', 'position': 1}]})

        with patch.dict(os.environ, self._clean_env({**secrets, 'RSI_SEARCH_PROVIDERS': 'tavily,serper,deepseek'})), \
             patch.object(search.urllib.request, 'build_opener', return_value=Tavily500ToSerperOpener()):
            res = search.web_search('PyTorch', max_results=2)
        self.assertEqual(res['status'], 'ok')
        self.assertEqual(res['provider'], 'serper')
        self.assertEqual(res['errors'][0]['provider'], 'tavily')
        self.assertEqual(res['errors'][0]['http_status'], 500)

        # 3. Serper 500 -> Tavily 429 -> DeepSeek failover
        class ToDeepSeekOpener:
            def open(self, req, timeout=60):
                if 'serper.dev' in req.full_url:
                    raise urllib.error.HTTPError(req.full_url, 500, 'Server Error', {}, io.BytesIO(b''))
                if 'tavily.com' in req.full_url:
                    raise urllib.error.HTTPError(req.full_url, 429, 'Rate Limit', {}, io.BytesIO(b''))
                return _FakeResp({'results': [{'title': 'DS Hit', 'url': 'https://example.org/ds', 'summary': 'From deepseek'}]})

        with patch.dict(os.environ, self._clean_env(secrets)), \
             patch.object(search.urllib.request, 'build_opener', return_value=ToDeepSeekOpener()):
            res = search.web_search('PyTorch', max_results=2)
        self.assertEqual(res['status'], 'ok')
        self.assertEqual(res['provider'], 'deepseek')
        self.assertEqual([e['provider'] for e in res['errors']], ['serper', 'tavily'])
        self.assertEqual([e['http_status'] for e in res['errors']], [500, 429])

        # 4. All providers fail -> explicit sanitized error, zero secret leakage
        class AllFailOpener:
            def open(self, req, timeout=60):
                if 'serper.dev' in req.full_url:
                    raise urllib.error.HTTPError(req.full_url, 503, secrets['SERPER_API_KEY'], {}, io.BytesIO(b''))
                if 'tavily.com' in req.full_url:
                    raise urllib.error.HTTPError(req.full_url, 402, secrets['TAVILY_API_KEY'], {}, io.BytesIO(b''))
                raise urllib.error.HTTPError(req.full_url, 401, secrets['DSH_SMOKE_DEEPSEEK_API_KEY'], {}, io.BytesIO(b''))

        with patch.dict(os.environ, self._clean_env(secrets)), \
             patch.object(search.urllib.request, 'build_opener', return_value=AllFailOpener()), \
             patch.object(search.time, 'sleep', return_value=None):
            res = search.web_search('PyTorch', max_results=2)
            self.assertEqual(res['status'], 'error')
            self.assertEqual([e['provider'] for e in res['errors']], ['serper', 'tavily', 'deepseek'])
            self.assertEqual([e['http_status'] for e in res['errors']], [503, 402, 401])
            dumped = json.dumps(res)
            for secret in secrets.values():
                self.assertNotIn(secret, dumped)

            with self.assertRaises(search.SearchError) as ctx:
                search.search('PyTorch', count=2)
            exc_text = str(ctx.exception) + json.dumps(ctx.exception.errors)
            for secret in secrets.values():
                self.assertNotIn(secret, exc_text)

    def test_proxy_routing_direct_first_17891_fallback_and_17890_hard_reject(self):
        handlers_seen = []

        def fake_build_opener(handler):
            handlers_seen.append(dict(handler.proxies))
            class _Opener:
                def open(self, req, timeout=60):
                    if not handler.proxies:
                        return _FakeResp({'organic': [{'title': 'Direct', 'link': 'https://example.com', 'snippet': 'ok', 'position': 1}]})
                    raise AssertionError('Fallback proxy should not be called when direct succeeds')
            return _Opener()

        # Ambient HTTP_PROXY=17890 is ignored; direct uses ProxyHandler({})
        with patch.dict(os.environ, self._clean_env({
            'SERPER_API_KEY': 'serper-test',
            'HTTP_PROXY': 'http://127.0.0.1:17890',
            'HTTPS_PROXY': 'http://127.0.0.1:17890',
        })), patch.object(search.urllib.request, 'build_opener', side_effect=fake_build_opener):
            res = search.web_search('PyTorch', max_results=1)
        self.assertEqual(res['status'], 'ok')
        self.assertEqual(handlers_seen, [{}])

        # Direct timeout automatically falls back to 17891 once
        handlers_fb = []
        def fake_fallback_opener(handler):
            handlers_fb.append(dict(handler.proxies))
            class _Opener:
                def open(self, req, timeout=60):
                    if not handler.proxies:
                        raise TimeoutError('direct timed out')
                    return _FakeResp({'organic': [{'title': 'Via17891', 'link': 'https://example.com', 'snippet': 'ok', 'position': 1}]})
            return _Opener()

        with patch.dict(os.environ, self._clean_env({'SERPER_API_KEY': 'serper-test'})), \
             patch.object(search.urllib.request, 'build_opener', side_effect=fake_fallback_opener):
            res = search.web_search('PyTorch', max_results=1)
        self.assertEqual(res['status'], 'ok')
        self.assertEqual(handlers_fb, [{}, {'http': 'http://127.0.0.1:17891', 'https': 'http://127.0.0.1:17891'}])

        # Explicit 17890 proxy configuration is hard-rejected before any request
        for bad_proxy in ('http://127.0.0.1:17890', 'socks5://localhost:17890', '127.0.0.1:17890'):
            with patch.dict(os.environ, self._clean_env({'RSI_SEARCH_FALLBACK_PROXY': bad_proxy})), \
                 patch.object(search.urllib.request, 'build_opener', side_effect=AssertionError('must not open')):
                with self.assertRaisesRegex(ValueError, '17890'):
                    search.web_search('PyTorch', max_results=1)
                with self.assertRaisesRegex(ValueError, '17890'):
                    search.web_fetch('https://example.com')

    def test_web_fetch_default_jina_then_tavily_then_deepseek_and_ssrf_guard(self):
        # SSRF blocked URLs must raise ValueError before any network call
        blocked_urls = [
            'http://127.0.0.1:8080/secret',
            'http://localhost/admin',
            'http://[::1]/secret',
            'http://169.254.169.254/latest/meta-data/',
            'http://10.0.0.1/internal',
            'http://172.16.0.5/internal',
            'http://192.168.1.10/router',
            'http://0x7f000001/hex',
            'file:///etc/passwd',
            'ftp://example.com/file',
        ]
        with patch.dict(os.environ, self._clean_env({'TAVILY_API_KEY': 'tvly-test'})), \
             patch.object(search.urllib.request, 'build_opener', side_effect=AssertionError('SSRF must not open')):
            for bad in blocked_urls:
                with self.subTest(url=bad):
                    with self.assertRaises(ValueError):
                        search.web_fetch(bad)

        # DNS resolving to loopback is also blocked
        with patch.dict(os.environ, self._clean_env({'TAVILY_API_KEY': 'tvly-test'})), \
             patch.object(search.socket, 'getaddrinfo', return_value=[(2, 1, 6, '', ('127.0.0.1', 443))]), \
             patch.object(search.urllib.request, 'build_opener', side_effect=AssertionError('DNS SSRF must not open')):
            with self.assertRaises(ValueError):
                search.web_fetch('https://rebind.example.test/page')

        # 1. Default chain starts with Jina Reader
        class JinaOkOpener:
            def open(self, req, timeout=60):
                assert req.full_url == 'https://r.jina.ai/https://example.com'
                return _FakeResp(b'Title: Example Domain\n\nHello from Jina Reader')

        with patch.dict(os.environ, self._clean_env({'TAVILY_API_KEY': 'tvly-test'})), \
             patch.object(search.socket, 'getaddrinfo', return_value=[(2, 1, 6, '', ('93.184.216.34', 443))]), \
             patch.object(search.urllib.request, 'build_opener', return_value=JinaOkOpener()):
            res = search.web_fetch('https://example.com')
        self.assertEqual(res['status'], 'ok')
        self.assertEqual(res['provider'], 'jina')
        self.assertEqual(res['title'], 'Example Domain')
        self.assertIn('Hello from Jina Reader', res['content'])
        self.assertEqual(res['errors'], [])

        # 2. Jina HTTP 503 -> Tavily Extract failover
        class JinaFailToTavilyOpener:
            def open(self, req, timeout=60):
                if 'r.jina.ai' in req.full_url:
                    raise urllib.error.HTTPError(req.full_url, 503, 'Down', {}, io.BytesIO(b''))
                return _FakeResp({'results': [{'title': 'Tavily Page', 'raw_content': 'From Tavily Extract'}]})

        with patch.dict(os.environ, self._clean_env({'TAVILY_API_KEY': 'tvly-test'})), \
             patch.object(search.socket, 'getaddrinfo', return_value=[(2, 1, 6, '', ('93.184.216.34', 443))]), \
             patch.object(search.urllib.request, 'build_opener', return_value=JinaFailToTavilyOpener()):
            res = search.web_fetch('https://example.com')
        self.assertEqual(res['status'], 'ok')
        self.assertEqual(res['provider'], 'tavily')
        self.assertEqual(res['title'], 'Tavily Page')
        self.assertEqual(res['errors'][0]['provider'], 'jina')
        self.assertEqual(res['errors'][0]['http_status'], 503)

        # 3. Jina 503 -> Tavily 402 -> DeepSeek Fetch failover + truncation
        class ToDeepSeekFetchOpener:
            def open(self, req, timeout=60):
                if 'r.jina.ai' in req.full_url:
                    raise urllib.error.HTTPError(req.full_url, 503, 'Down', {}, io.BytesIO(b''))
                if 'tavily.com' in req.full_url:
                    raise urllib.error.HTTPError(req.full_url, 402, 'Quota', {}, io.BytesIO(b''))
                return _FakeResp({'title': 'DS Page', 'content': 'ABCDEFGHIJ'})

        with patch.dict(os.environ, self._clean_env({
            'TAVILY_API_KEY': 'tvly-test',
            'DSH_SMOKE_DEEPSEEK_API_KEY': 'ds-test',
        })), patch.object(search.socket, 'getaddrinfo', return_value=[(2, 1, 6, '', ('93.184.216.34', 443))]), \
             patch.object(search.urllib.request, 'build_opener', return_value=ToDeepSeekFetchOpener()):
            res = search.web_fetch('https://example.com', max_chars=5)
            self.assertEqual(res['status'], 'ok')
            self.assertEqual(res['provider'], 'deepseek')
            self.assertEqual([e['provider'] for e in res['errors']], ['jina', 'tavily'])
            self.assertEqual([e['http_status'] for e in res['errors']], [503, 402])
            self.assertEqual(res['content'], 'ABCDE')
            title, body = search.fetch('https://example.com')
            self.assertEqual((title, body), ('DS Page', 'ABCDEFGHIJ'))


if __name__ == '__main__':
    unittest.main()
