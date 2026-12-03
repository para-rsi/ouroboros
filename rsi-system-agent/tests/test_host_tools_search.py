"""Unit tests for multi-provider search/fetch failover, proxy guards, and SSRF protection."""
import email.message
import io
import json
import os
import socket
import tempfile
import time
import unittest
import urllib.error
import urllib.request
import urllib.response
from pathlib import Path
from unittest.mock import patch

from rsi_agent.host_tools import deep_research, search, service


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
            'RSI_DEEP_RESEARCH_LLM_URL': '',
            'RSI_DEEP_RESEARCH_LLM_KEY': '',
            'NO_PROXY': '',
            'no_proxy': '',
        }
        if extra:
            base.update(extra)
        return base

    def test_env_file_parsing_quotes_comments_permissions_and_bad_utf8(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / 'provider.env'
            env_file.write_text(
                '# comment line\n'
                'export TAVILY_API_KEY="tvly-file-secret"\n'
                "SERPER_API_KEY='serper-file-secret'\n"
                'DSH_SMOKE_DEEPSEEK_API_KEY=ds-file-secret # inline note\n'
                'DEMO_VALUE="alpha=beta" # note\n'
                'HASH_DQ="val # keep" # trailing\n'
                "HASH_SQ='sq # keep'\t# tab trailing\n"
                'TAB_PLAIN=plain-tab\t# tab inline\n',
                encoding='utf-8',
            )
            with patch.dict(os.environ, self._clean_env({'RSI_SEARCH_PROVIDER_ENV': str(env_file)})):
                self.assertEqual(search._get_env('TAVILY_API_KEY'), 'tvly-file-secret')
                self.assertEqual(search._get_env('SERPER_API_KEY'), 'serper-file-secret')
                self.assertEqual(search._key(), 'ds-file-secret')
                self.assertEqual(search._get_env('DEMO_VALUE'), 'alpha=beta')
                self.assertEqual(search._get_env('HASH_DQ'), 'val # keep')
                self.assertEqual(search._get_env('HASH_SQ'), 'sq # keep')
                self.assertEqual(search._get_env('TAB_PLAIN'), 'plain-tab')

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

            # PermissionError on parent traversal/is_file does NOT block process env credentials
            with patch.dict(os.environ, self._clean_env({
                'RSI_SEARCH_PROVIDER_ENV': str(env_file),
                'SERPER_API_KEY': 'serper-from-env',
            })), patch.object(Path, 'is_file', side_effect=PermissionError('no traverse')):
                self.assertEqual(search._load_env_file(), {})
                self.assertEqual(search._get_env('SERPER_API_KEY'), 'serper-from-env')
                self.assertEqual(search._fallback_proxy(), 'http://127.0.0.1:17891')

            # Invalid UTF-8 bytes do NOT silently corrupt credentials via replacement char
            bad_utf8 = Path(tmp) / 'bad.env'
            bad_utf8.write_bytes(b'TAVILY_API_KEY=\xff\xfe\n')
            with patch.dict(os.environ, self._clean_env({'RSI_SEARCH_PROVIDER_ENV': str(bad_utf8)})):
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

        # 2. Serper 402 -> Tavily failover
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
                return _FakeResp({'results': [{'title': 'DS Hit', 'url': 'https://example.org/ds', 'summary': 'From deepseek', 'extra_noise': 999}]})

        with patch.dict(os.environ, self._clean_env(secrets)), \
             patch.object(search.urllib.request, 'build_opener', return_value=ToDeepSeekOpener()):
            res = search.web_search('PyTorch', max_results=2)
        self.assertEqual(res['status'], 'ok')
        self.assertEqual(res['provider'], 'deepseek')
        self.assertNotIn('extra_noise', res['results'][0])
        self.assertEqual([e['provider'] for e in res['errors']], ['serper', 'tavily'])
        self.assertEqual([e['http_status'] for e in res['errors']], [500, 429])

        # 4. All providers fail -> explicit sanitized error, priority status (503 over 401), zero secret leakage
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
            self.assertEqual(ctx.exception.status, 503)
            exc_text = str(ctx.exception) + json.dumps(ctx.exception.errors)
            for secret in secrets.values():
                self.assertNotIn(secret, exc_text)

        # 5. Aggregate HTTP status prioritizes 429 over 402/401 and sanitizes unknown provider names
        self.assertEqual(search._aggregate_http_status([
            {'http_status': 429}, {'http_status': 402}, {'http_status': 401},
        ]), 429)
        self.assertEqual(search._aggregate_http_status([
            {'http_status': 402}, {'http_status': 401},
        ]), 402)
        with patch.dict(os.environ, self._clean_env({'RSI_SEARCH_PROVIDERS': 'secret_custom_prov'})):
            res_u = search.web_search('PyTorch', max_results=1)
        self.assertEqual(res_u['status'], 'error')
        self.assertEqual(res_u['errors'][0]['provider'], 'unknown_provider')
        self.assertNotIn('secret_custom_prov', json.dumps(res_u))

    def test_empty_results_failover_malformed_fields_and_valid_empty_contract(self):
        secrets = {
            'SERPER_API_KEY': 'serper-k',
            'TAVILY_API_KEY': 'tavily-k',
            'DSH_SMOKE_DEEPSEEK_API_KEY': 'ds-k',
        }

        # 1. Serper empty [] -> does NOT short-circuit, fails over to Tavily hit
        class SerperEmptyToTavily:
            def open(self, req, timeout=60):
                if 'serper.dev' in req.full_url:
                    return _FakeResp({'organic': []})
                return _FakeResp({'results': [{'title': 'Tavily Found', 'url': 'https://example.org/found', 'content': 'good', 'score': 0.9}]})

        with patch.dict(os.environ, self._clean_env(secrets)), \
             patch.object(search.urllib.request, 'build_opener', return_value=SerperEmptyToTavily()):
            res = search.web_search('rare query', max_results=3)
        self.assertEqual(res['status'], 'ok')
        self.assertEqual(res['provider'], 'tavily')
        self.assertEqual(res['errors'][0]['error_type'], 'EmptyResults')
        self.assertEqual(res['errors'][0]['reason'], 'empty_results')

        # 2. All available providers legitimately return empty [] -> valid empty result (status=ok, results=[])
        class AllEmpty:
            def open(self, req, timeout=60):
                if 'serper.dev' in req.full_url:
                    return _FakeResp({'organic': []})
                return _FakeResp({'results': []})

        with patch.dict(os.environ, self._clean_env({'SERPER_API_KEY': 'k1', 'TAVILY_API_KEY': 'k2'})), \
             patch.object(search.urllib.request, 'build_opener', return_value=AllEmpty()):
            res = search.web_search('zero hits query', max_results=3)
            self.assertEqual(res['status'], 'ok')
            self.assertEqual(res['results'], [])
            self.assertEqual(search.search('zero hits query', count=3), [])

        # 3. Serper empty + Tavily HTTP 500 -> returns error (not masked as valid empty)
        class EmptyThenFail:
            def open(self, req, timeout=60):
                if 'serper.dev' in req.full_url:
                    return _FakeResp({'organic': []})
                raise urllib.error.HTTPError(req.full_url, 500, 'Boom', {}, io.BytesIO(b''))

        with patch.dict(os.environ, self._clean_env({'SERPER_API_KEY': 'k1', 'TAVILY_API_KEY': 'k2'})), \
             patch.object(search.urllib.request, 'build_opener', return_value=EmptyThenFail()):
            res = search.web_search('partial fail', max_results=3)
            self.assertEqual(res['status'], 'error')

        # 4. Malformed numeric content in Tavily is rejected and fails over to DeepSeek; facts_block stays safe
        class MalformedTavilyToDeepSeek:
            def open(self, req, timeout=60):
                if 'serper.dev' in req.full_url:
                    return _FakeResp({'organic': [{'title': 123, 'link': 'https://bad.test', 'snippet': 'x'}]})
                if 'tavily.com' in req.full_url:
                    return _FakeResp({'results': [{'title': 'Bad', 'url': 'https://bad.test', 'content': 12345}]})
                return _FakeResp({'results': [{'title': 'Good DS', 'url': 'https://example.org/good', 'summary': 'valid text'}]})

        with patch.dict(os.environ, self._clean_env(secrets)), \
             patch.object(search.urllib.request, 'build_opener', return_value=MalformedTavilyToDeepSeek()):
            items = search.search('PyTorch', count=2)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]['provider'], 'deepseek')
        block = search.facts_block(items)
        self.assertIn('valid text', block)

    def test_proxy_routing_direct_first_17891_fallback_no_proxy_immunity_and_17890_hard_reject(self):
        handlers_seen = []

        def fake_build_opener(*handlers):
            proxy_h = next(h for h in handlers if isinstance(h, urllib.request.ProxyHandler))
            self.assertTrue(any(isinstance(h, search._NoRedirectHandler) for h in handlers))
            handlers_seen.append(dict(proxy_h.proxies))
            class _Opener:
                def open(self, req, timeout=60):
                    if not proxy_h.proxies:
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

        # Direct timeout falls back to 17891 AND explicit proxy handler ignores NO_PROXY='*'
        handlers_fb = []
        def fake_fallback_opener(*handlers):
            proxy_h = next(h for h in handlers if isinstance(h, urllib.request.ProxyHandler))
            handlers_fb.append((type(proxy_h).__name__, dict(proxy_h.proxies)))
            class _Opener:
                def open(self, req, timeout=60):
                    if not proxy_h.proxies:
                        raise TimeoutError('direct timed out')
                    return _FakeResp({'organic': [{'title': 'Via17891', 'link': 'https://example.com', 'snippet': 'ok', 'position': 1}]})
            return _Opener()

        with patch.dict(os.environ, self._clean_env({'SERPER_API_KEY': 'serper-test', 'NO_PROXY': '*'})), \
             patch.object(search.urllib.request, 'build_opener', side_effect=fake_fallback_opener):
            res = search.web_search('PyTorch', max_results=1)
        self.assertEqual(res['status'], 'ok')
        self.assertEqual(handlers_fb, [
            ('ProxyHandler', {}),
            ('_ExplicitProxyHandler', {'http': 'http://127.0.0.1:17891', 'https': 'http://127.0.0.1:17891'}),
        ])

        # Real _ExplicitProxyHandler sets proxy even when NO_PROXY='*' matches host
        with patch.dict(os.environ, {'NO_PROXY': '*', 'no_proxy': '*'}):
            ep = search._ExplicitProxyHandler({'https': 'http://127.0.0.1:17891'})
            req = urllib.request.Request('https://google.serper.dev/search', method='POST')
            ep.https_open(req)
            self.assertEqual(req.host, '127.0.0.1:17891')

        # Explicit 17890 (including percent-escaped %3a17890, IPv6, userinfo) hard-rejected without leaking creds
        for bad_proxy in (
            'http://127.0.0.1:17890',
            'socks5://localhost:17890',
            '127.0.0.1:17890',
            'http://127.0.0.1%3a17890',
            'http://127.0.0.1%3A17890',
            'http://[::1]:17890',
            'http://user:TOPSECRET@127.0.0.1:17890',
            'http://user:TOPSECRET@127.0.0.1%3a17890',
        ):
            with self.subTest(bad_proxy=bad_proxy):
                with patch.dict(os.environ, self._clean_env({'RSI_SEARCH_FALLBACK_PROXY': bad_proxy})), \
                     patch.object(search.urllib.request, 'build_opener', side_effect=AssertionError('must not open')):
                    with self.assertRaisesRegex(ValueError, '17890') as ctx:
                        search.web_search('PyTorch', max_results=1)
                    self.assertNotIn('TOPSECRET', str(ctx.exception))

        # Ambiguous non-17890 escaped/malformed proxy rejected with fixed sanitized error
        for ambig in ('http://127.0.0.1%3a17891', 'http://127.0.0.1:17891/path', 'http://127.0.0.1\\17891'):
            with self.subTest(ambig=ambig):
                with patch.dict(os.environ, self._clean_env({'RSI_SEARCH_FALLBACK_PROXY': ambig})):
                    with self.assertRaisesRegex(ValueError, 'Invalid search fallback proxy'):
                        search._fallback_proxy()

    def test_real_no_redirect_handler_blocks_30x_and_protects_auth_headers(self):
        # Test REAL OpenerDirector with _NoRedirectHandler + fake HTTPSHandler returning 302
        requests_seen = []

        class _RedirectingHTTPSHandler(urllib.request.HTTPSHandler):
            def https_open(self, req):
                requests_seen.append((req.full_url, dict(req.header_items()), dict(req.headers), dict(req.unredirected_hdrs)))
                if 'serper.dev' in req.full_url:
                    hdrs = email.message.Message()
                    hdrs['Location'] = 'http://127.0.0.1:8080/steal'
                    resp = urllib.response.addinfourl(io.BytesIO(b''), hdrs, req.full_url, 302)
                    resp.msg = 'Found'
                    return resp
                hdrs = email.message.Message()
                hdrs['Content-Type'] = 'application/json'
                body = json.dumps({'results': [{'title': 'Safe', 'url': 'https://example.org/ok', 'content': 'ok', 'score': 1.0}]}).encode()
                resp = urllib.response.addinfourl(io.BytesIO(body), hdrs, req.full_url, 200)
                resp.msg = 'OK'
                return resp

        orig_build = urllib.request.build_opener

        def build_with_fake_https(*handlers):
            return orig_build(*handlers, _RedirectingHTTPSHandler())

        with patch.dict(os.environ, self._clean_env({'SERPER_API_KEY': 'serper-key-secret', 'TAVILY_API_KEY': 'tvly-key'})), \
             patch.object(search.urllib.request, 'build_opener', side_effect=build_with_fake_https):
            res = search.web_search('PyTorch', max_results=1)

        self.assertEqual(res['status'], 'ok')
        self.assertEqual(res['provider'], 'tavily')
        self.assertEqual(res['errors'][0]['provider'], 'serper')
        self.assertEqual(res['errors'][0]['http_status'], 302)
        # Ensure redirect target 127.0.0.1 was NEVER contacted
        self.assertEqual([u for u, _, _, _ in requests_seen], [
            'https://google.serper.dev/search',
            'https://api.tavily.com/search',
        ])
        # Verify X-API-KEY was added via add_unredirected_header (not req.headers)
        _, _, serper_hdrs, serper_unred = requests_seen[0]
        self.assertNotIn('X-api-key', serper_hdrs)
        self.assertEqual(serper_unred.get('X-api-key'), 'serper-key-secret')

        # Also verify DeepSeek Authorization is in unredirected_hdrs
        ds_seen = []
        class _DSInspectOpener:
            def open(self, req, timeout=60):
                ds_seen.append((dict(req.headers), dict(req.unredirected_hdrs)))
                return _FakeResp({'results': [{'title': 'DS', 'url': 'https://example.org/d', 'summary': 'ok'}]})

        with patch.dict(os.environ, self._clean_env({'DSH_SMOKE_DEEPSEEK_API_KEY': 'ds-secret', 'RSI_SEARCH_PROVIDERS': 'deepseek'})), \
             patch.object(search.urllib.request, 'build_opener', return_value=_DSInspectOpener()):
            search.web_search('test', max_results=1)
        self.assertNotIn('Authorization', ds_seen[0][0])
        self.assertEqual(ds_seen[0][1].get('Authorization'), 'Bearer ds-secret')

    def test_monotonic_total_deadline_caps_multi_provider_and_retries(self):
        timeouts_seen = []

        class SlowFailOpener:
            def open(self, req, timeout=60):
                timeouts_seen.append((req.full_url, timeout))
                time.sleep(0.15)
                raise TimeoutError('slow')

        t0 = time.monotonic()
        with patch.dict(os.environ, self._clean_env({
            'SERPER_API_KEY': 'k1',
            'TAVILY_API_KEY': 'k2',
            'DSH_SMOKE_DEEPSEEK_API_KEY': 'k3',
        })), patch.object(search.urllib.request, 'build_opener', return_value=SlowFailOpener()):
            res = search.web_search('slow query', max_results=1, timeout=0.6)
        elapsed = time.monotonic() - t0
        self.assertEqual(res['status'], 'error')
        self.assertLess(elapsed, 1.3)
        self.assertTrue(all(t <= 0.65 for _, t in timeouts_seen), timeouts_seen)

    def test_web_fetch_default_jina_then_tavily_then_deepseek_and_ssrf_guard(self):
        # SSRF blocked URLs (including userinfo, fragment, backslash, non-standard port, path traversal)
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
            'https://user:pass@example.com/path',
            'https://example.com/path#frag',
            'https://example.com\\path',
            'https://example.com:8443/path',
            'https://example.com/a/../../secret',
        ]
        with patch.dict(os.environ, self._clean_env({'TAVILY_API_KEY': 'tvly-test'})), \
             patch.object(search.urllib.request, 'build_opener', side_effect=AssertionError('SSRF must not open')):
            for bad in blocked_urls:
                with self.subTest(url=bad):
                    with self.assertRaises(ValueError):
                        search.web_fetch(bad)

        # DNS gaierror and empty DNS result MUST fail-closed (never open!)
        with patch.dict(os.environ, self._clean_env({'TAVILY_API_KEY': 'tvly-test'})), \
             patch.object(search.socket, 'getaddrinfo', side_effect=socket.gaierror('unresolvable')), \
             patch.object(search.urllib.request, 'build_opener', side_effect=AssertionError('gaierror must fail closed')):
            with self.assertRaisesRegex(ValueError, 'unresolvable'):
                search.web_fetch('https://unresolvable.invalid/page')

        with patch.dict(os.environ, self._clean_env({'TAVILY_API_KEY': 'tvly-test'})), \
             patch.object(search.socket, 'getaddrinfo', return_value=[]), \
             patch.object(search.urllib.request, 'build_opener', side_effect=AssertionError('empty DNS must fail closed')):
            with self.assertRaisesRegex(ValueError, 'unresolvable'):
                search.web_fetch('https://empty-dns.invalid/page')

        # DNS resolving to loopback is blocked
        with patch.dict(os.environ, self._clean_env({'TAVILY_API_KEY': 'tvly-test'})), \
             patch.object(search.socket, 'getaddrinfo', return_value=[(2, 1, 6, '', ('127.0.0.1', 443))]), \
             patch.object(search.urllib.request, 'build_opener', side_effect=AssertionError('DNS SSRF must not open')):
            with self.assertRaises(ValueError):
                search.web_fetch('https://rebind.example.test/page')

        # 1. Default chain starts with Jina Reader; normalized URL & empty Title regex does NOT cross newline
        class JinaOkOpener:
            def open(self, req, timeout=60):
                assert req.full_url == 'https://r.jina.ai/https://example.com'
                return _FakeResp(b'Title:   \nURL Source: https://example.com\n\nHello from Jina Reader')

        with patch.dict(os.environ, self._clean_env({'TAVILY_API_KEY': 'tvly-test'})), \
             patch.object(search.socket, 'getaddrinfo', return_value=[(2, 1, 6, '', ('93.184.216.34', 443))]), \
             patch.object(search.urllib.request, 'build_opener', return_value=JinaOkOpener()):
            res = search.web_fetch('https://EXAMPLE.COM:443')
        self.assertEqual(res['status'], 'ok')
        self.assertEqual(res['provider'], 'jina')
        self.assertEqual(res['title'], '')  # Must NOT swallow "URL Source: ..."
        self.assertIn('Hello from Jina Reader', res['content'])
        self.assertEqual(res['errors'], [])

        # 2. Jina HTTP 503 -> Tavily whitespace/non-str rejected -> DeepSeek Fetch failover + truncation
        class ToDeepSeekFetchOpener:
            def open(self, req, timeout=60):
                if 'r.jina.ai' in req.full_url:
                    raise urllib.error.HTTPError(req.full_url, 503, 'Down', {}, io.BytesIO(b''))
                if 'tavily.com' in req.full_url:
                    return _FakeResp({'results': [{'title': 'Blank', 'raw_content': '   \n\t  '}]})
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
            self.assertEqual(res['errors'][1]['error_type'], 'EmptyContent')
            self.assertEqual(res['content'], 'ABCDE')
            title, body = search.fetch('https://example.com')
            self.assertEqual((title, body), ('DS Page', 'ABCDEFGHIJ'))

    def test_fetch_preserves_full_200k_plus_body_for_service_pagination(self):
        big_body = ('A' * 200000) + 'ZZZZ'

        class BigJinaOpener:
            def open(self, req, timeout=60):
                return _FakeResp(big_body.encode('utf-8'))

        with patch.dict(os.environ, self._clean_env()), \
             patch.object(search.socket, 'getaddrinfo', return_value=[(2, 1, 6, '', ('93.184.216.34', 443))]), \
             patch.object(search.urllib.request, 'build_opener', return_value=BigJinaOpener()):
            first = service.execute('web_fetch', {'url': 'https://example.com/big', 'max_chars': 200000}, Path('/unused'), time.time() + 20)
            second = service.execute('web_fetch', {'url': 'https://example.com/big', 'offset': first['next_offset'], 'max_chars': 200000}, Path('/unused'), time.time() + 20)
        self.assertEqual(first['total_chars'], 200004)
        self.assertEqual(first['next_offset'], 200000)
        self.assertTrue(first['truncated'])
        self.assertEqual(len(first['text']), 200000)
        self.assertEqual(second['total_chars'], 200004)
        self.assertIsNone(second['next_offset'])
        self.assertFalse(second['truncated'])
        self.assertEqual(second['text'], 'ZZZZ')

    def test_deep_research_custom_url_does_not_reuse_search_file_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / 'provider.env'
            env_file.write_text('DSH_SMOKE_DEEPSEEK_API_KEY="file-only-ds-secret"\n', encoding='utf-8')
            # Custom URL without RSI_DEEP_RESEARCH_LLM_KEY -> must NOT inherit search file key
            with patch.dict(os.environ, self._clean_env({
                'RSI_SEARCH_PROVIDER_ENV': str(env_file),
                'RSI_DEEP_RESEARCH_LLM_URL': 'https://custom-llm.example.org/v1/chat/completions',
            })):
                _, _, key = deep_research._llm_config()
                self.assertEqual(key, '')
            # Standard DeepSeek URL -> safely reuses search._key()
            with patch.dict(os.environ, self._clean_env({
                'RSI_SEARCH_PROVIDER_ENV': str(env_file),
                'RSI_DEEP_RESEARCH_LLM_URL': 'https://api.deepseek.com/chat/completions',
            })):
                _, _, key = deep_research._llm_config()
                self.assertEqual(key, 'file-only-ds-secret')
            # External synthesis ignores ambient HTTP_PROXY=17890 and blocks 302 without leaking Authorization
            seen_ext = []

            class _Ext302HTTPS(urllib.request.HTTPSHandler):
                def https_open(self, req):
                    seen_ext.append((req.full_url, dict(req.headers), dict(req.unredirected_hdrs)))
                    hdrs = email.message.Message()
                    hdrs['Location'] = 'http://127.0.0.1:9999/leak'
                    resp = urllib.response.addinfourl(io.BytesIO(b''), hdrs, req.full_url, 302)
                    resp.msg = 'Found'
                    return resp

            orig_build = urllib.request.build_opener
            with patch.dict(os.environ, self._clean_env({
                'RSI_SEARCH_PROVIDER_ENV': str(env_file),
                'HTTP_PROXY': 'http://127.0.0.1:17890',
                'HTTPS_PROXY': 'http://127.0.0.1:17890',
            })), patch.object(search.urllib.request, 'build_opener', side_effect=lambda *h: orig_build(*h, _Ext302HTTPS())):
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    deep_research._chat_completion([{'role': 'user', 'content': 'hi'}], attempts=1)
            self.assertEqual(ctx.exception.code, 302)
            self.assertEqual([u for u, _, _ in seen_ext], ['https://api.deepseek.com/chat/completions'])
            self.assertNotIn('Authorization', seen_ext[0][1])
            self.assertEqual(seen_ext[0][2].get('Authorization'), 'Bearer file-only-ds-secret')

    def test_director_native_forwards_web_search_and_offline_flags(self):
        from rsi_agent import director_native

        captured = {}

        def fake_run_native_turn(host_source, request, evidence, host_python=None):
            captured['request'] = request
            return 0

        spec = {
            'backend': 'native',
            'role': 'director',
            'workspace': '/tmp/ws',
            'evidence': '/tmp/ev',
            'prompt': 'hi',
            'session': 's1',
            'deadline_epoch': time.time() + 60,
            'model': 'gpt-6.2-sol',
            'max_output_tokens': 1024,
            'output': '/tmp/ws/out.json',
            'readonly': [],
            'gateway_port': 0,
            'owner': 'test',
            'web_search': 'disabled',
            'offline': True,
            'native': {'executor': 'codex', 'host_source': '/tmp/host', 'python': '/usr/bin/python3', 'readonly_paths': []},
        }
        with patch.object(director_native, 'run_native_turn', side_effect=fake_run_native_turn):
            rc = director_native.run(spec)
        self.assertEqual(rc, 0)
        self.assertEqual(captured['request']['web_search'], 'disabled')
        self.assertIs(captured['request']['offline'], True)


if __name__ == '__main__':
    unittest.main()
