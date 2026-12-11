import importlib.util
import json
import subprocess
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rsi_ml import baseline_assets as assets, baseline_sources as sources

ROOT = Path(__file__).resolve().parents[1]


def module(relative, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


class AssetVersionsTests(unittest.TestCase):
    def test_download_routes_do_not_inherit_session_proxy(self):
        with patch.dict(assets.os.environ, {'HTTPS_PROXY': 'http://session-proxy', 'http_proxy': 'http://session-proxy',
                                            'NO_PROXY': '172.28.4.3,cloud.phanthy.com'}):
            kaggle = assets.public_download_environment('model')
            kern = assets.public_download_environment('kernel')
            gh = assets.public_download_environment('github')
            hf = assets.public_download_environment('hf')
        self.assertEqual(kaggle['HTTPS_PROXY'], 'http://127.0.0.1:17891')
        self.assertEqual(kern['HTTPS_PROXY'], 'http://127.0.0.1:17891')
        self.assertEqual(gh['HTTPS_PROXY'], 'http://127.0.0.1:17891')
        self.assertIn('api.kaggle.com', kaggle['NO_PROXY'].split(','))
        self.assertIn('172.28.4.3', kaggle['NO_PROXY'].split(','))
        self.assertEqual(kaggle['http_proxy'], 'http://127.0.0.1:17891')
        self.assertNotIn('HTTPS_PROXY', hf)
        self.assertNotIn('http_proxy', hf)

    def test_prepared_hf_revision_reuses_cache_without_network_or_shared_writes(self):
        cache=self.root/'public-cache';cache.mkdir();(cache/'weights').write_text('original')
        index=self.root/'cache-index.json';sha='c'*40
        put(index,{'hf:owner/model@'+sha:{'files_directory':str(cache),'version':sha}})
        with patch.object(assets,'CACHE_INDEX',index),patch.object(assets,'HF_CLI','must-not-run-hf'):
            assets.download('hf','owner/model@'+sha,self.root/'out',self.root/'result.json')
        r=json.loads((self.root/'result.json').read_text());self.assertEqual(r['status'],'ready');self.assertTrue(r['prepared_cache_used'])
        target=Path(r['files_directory'])/'weights';target.write_text('own changes')
        self.assertEqual((cache/'weights').read_text(),'original')

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ws = self.root / 'ws'
        put(self.ws / 'control/BASELINE_SUPPORT.json', {'deadline_epoch': time.time() + 120, 'gpu_mib': 0})

    def request(self, **kwargs):
        put(self.ws / 'PUBLIC_ASSET_REQUEST.json', {'id': 'read-' + str(time.time_ns()), **kwargs})

    def test_pinned_dataset_version_reaches_download(self):
        self.request(kind='dataset', ref='owner/data', version='3')
        calls = []
        class API:
            def dataset_download_files(_, ref, dest, **kwargs):
                calls.append(ref)
                with zipfile.ZipFile(Path(dest) / 'data.zip', 'w') as f:
                    f.writestr('VERSION.txt', ref)
        def child(command, **kwargs):
            assets.download(*command[2:])
            return SimpleNamespace(returncode=0)
        with patch.object(assets.subprocess, 'run', side_effect=child), \
             patch.object(sources, 'host_kaggle_api', return_value=API()), \
             patch.object(assets, 'CACHE_INDEX', self.root / 'empty-index'):
            r = assets.process_assets(self.ws)['result']
        self.assertEqual(calls, ['owner/data/3'])
        self.assertEqual(r['resolved_version'], '3')
        self.assertEqual((Path(r['files_directory']) / 'VERSION.txt').read_text(), 'owner/data/3')

    def test_hf_latest_does_not_call_unknown_legacy_version_a_match(self):
        base = self.ws / 'artifacts/public-assets/owner__model'
        (base / 'files').mkdir(parents=True)
        (base / 'files/weights').write_text('old')
        put(base / 'SOURCE.json', {'status': 'ready', 'revision': 'main', 'files_directory': str(base / 'files')})
        original = (base / 'SOURCE.json').read_bytes()
        downloads = []
        def child(command, **kwargs):
            if len(command) > 1 and command[1].endswith('baseline_assets.py'):
                assets.download(*command[2:])
            else:
                downloads.append(command)
                p = Path(command[command.index('--local-dir') + 1])
                p.mkdir(parents=True, exist_ok=True)
                (p / 'weights').write_text('new')
            return SimpleNamespace(returncode=0)
        self.request(kind='hf', ref='owner/model', mode='latest')
        with patch.object(assets, '_hf_sha', return_value='a' * 40), \
             patch.object(assets.subprocess, 'run', side_effect=child):
            result = assets.process_assets(self.ws)['result']
        self.assertEqual(result['resolved_version'], 'a' * 40)
        self.assertNotEqual(result['files_directory'], str(base / 'files'))
        self.assertEqual(downloads[0][-2:], ['--revision', 'a' * 40])
        self.assertEqual((base / 'SOURCE.json').read_bytes(), original)
        self.assertEqual((base / 'files/weights').read_text(), 'old')

    def test_latest_resolution_failure_preserves_last_usable(self):
        base = self.ws / 'artifacts/public-assets/owner__model'
        put(base / 'LATEST.json', {'last_usable_snapshot': 'old-good', 'last_usable_at': 12})
        self.request(kind='hf', ref='owner/model', mode='latest')
        with patch.object(assets, '_hf_sha', return_value=None), \
             patch.object(assets.subprocess, 'run', side_effect=AssertionError('do not download an unknown version')):
            result = assets.process_assets(self.ws)
        self.assertEqual(result['status'], 'failed')
        state = json.loads((base / 'LATEST.json').read_text())
        self.assertEqual(state['last_usable_snapshot'], 'old-good')
        self.assertEqual(state['last_usable_at'], 12)
        self.assertEqual(json.loads((base / 'FAILED.json').read_text())['status'], 'failed')

    def test_hf_pinned_revision_reaches_cli(self):
        out = self.root / 'hf'
        calls = []
        def cli(command, **kwargs):
            calls.append(command)
            p = Path(command[command.index('--local-dir') + 1])
            (p / 'weights').write_text('pinned')
            return SimpleNamespace(returncode=0)
        with patch.object(assets.subprocess, 'run', side_effect=cli):
            assets.download('hf', 'owner/model@' + 'b' * 40, out, self.root / 'result.json')
        self.assertEqual(calls[0][-2:], ['--revision', 'b' * 40])
        self.assertEqual(json.loads((out / 'SOURCE.json').read_text())['resolved_version'], 'b' * 40)

    def test_latest_dataset_keeps_old_version_and_reuses_only_the_resolved_one(self):
        calls = []
        class API:
            def dataset_download_files(_, ref, dest, **kwargs):
                calls.append(ref)
                with zipfile.ZipFile(Path(dest) / 'data.zip', 'w') as f: f.writestr('VERSION.txt', ref)
        def child(command, **kwargs):
            assets.download(*command[2:])
            return SimpleNamespace(returncode=0)
        results = []
        with patch.object(assets, '_latest_kaggle_version', side_effect=['1', '2', '2']), \
             patch.object(assets.subprocess, 'run', side_effect=child), \
             patch.object(sources, 'host_kaggle_api', return_value=API()), \
             patch.object(assets, 'CACHE_INDEX', self.root / 'empty-index'):
            for _ in range(3):
                self.request(kind='dataset', ref='owner/data', mode='latest')
                results.append(assets.process_assets(self.ws)['result'])
        self.assertEqual(calls, ['owner/data/1', 'owner/data/2'])
        self.assertNotEqual(results[0]['files_directory'], results[1]['files_directory'])
        self.assertEqual(results[1]['files_directory'], results[2]['files_directory'])
        self.assertTrue(results[2]['cache_reused'])
        self.assertEqual((Path(results[0]['files_directory']) / 'VERSION.txt').read_text(), 'owner/data/1')

    def test_model_pin_and_embedded_pin_are_equivalent(self):
        a = assets._resolve_asset('model', 'owner/model/PyTorch/main', '3')
        b = assets._resolve_asset('model', 'owner/model/PyTorch/main/3')
        self.assertEqual(a, b)
        self.assertEqual(a[1], 'owner/model/PyTorch/main/3')
        with self.assertRaisesRegex(ValueError, 'conflict'):
            assets._resolve_asset('dataset', 'owner/data/2', '3')
        with self.assertRaisesRegex(ValueError, 'unversioned'):
            assets._resolve_asset('dataset', 'owner/data/2', mode='latest')

    def test_failed_latest_lookup_still_indexes_legacy_snapshot(self):
        base = self.ws / 'artifacts/public-assets/owner__model'
        put(base / 'SOURCE.json', {'status': 'ready', 'retrieved_epoch': 12})
        original = (base / 'SOURCE.json').read_bytes()
        self.request(kind='hf', ref='owner/model', mode='latest')
        with patch.object(assets, '_hf_sha', return_value=None):
            r = assets.process_assets(self.ws)
        self.assertEqual(r['status'], 'failed')
        latest = json.loads((base / 'LATEST.json').read_text())
        self.assertEqual(latest['last_usable_snapshot'], str(base))
        self.assertEqual(latest['last_usable_at'], 12)
        self.assertEqual((base / 'SOURCE.json').read_bytes(), original)

    def test_policy_allowed_asset_kinds_and_blocked_substrings_enforced(self):
        put(self.ws / 'control/BASELINE_SUPPORT.json', {
            'deadline_epoch': 9999999999, 'gpu_mib': 0,
            'allowed_asset_kinds': ['hf'],
            'blocked_asset_substrings': ['spooky-author'],
        })
        self.request(id='g1', kind='github', ref='a/b')
        r1 = assets.process_assets(self.ws)
        self.assertEqual(r1['status'], 'failed')
        self.assertIn('disabled by policy', r1['detail'])
        self.request(id='h1', kind='hf', ref='user/spooky-author-bert')
        r2 = assets.process_assets(self.ws)
        self.assertEqual(r2['status'], 'failed')
        self.assertIn('blocked by policy', r2['detail'])


class SourceRecordsTests(unittest.TestCase):
    class Client:
        def discover(self, *args, **kwargs):
            return {'competition': 'example', 'direction': 'higher', 'fetched_at': 'today',
                    'candidates': [{'ref': 'a/b', 'public_score': .7, 'code_url': 'https://www.kaggle.com/code/a/b'}]}

    def test_failed_pulls_keep_last_usable_and_mark_failure(self):
        class API:
            def kernels_pull(self, *args, **kwargs):
                raise ConnectionError('source unavailable')
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            put(p / 'LATEST.json', {'packet': 'old-good', 'fetched_at': 'yesterday',
                                   'last_usable_packet': 'old-good', 'last_usable_at': 'yesterday'})
            r = sources.prepare_sources('example', p, direction='higher', client=self.Client(), api=API())
            state = json.loads((p / 'LATEST.json').read_text())
            self.assertEqual(r['status'], 'source_access_blocked')
            self.assertEqual(state['last_attempt_status'], 'failed')
            self.assertEqual(state['last_usable_packet'], 'old-good')
            self.assertEqual(state['last_usable_at'], 'yesterday')

    def test_explicit_code_version_does_not_prove_score_attribution(self):
        class API:
            def kernels_pull(self, ref, path, **kwargs):
                Path(path, 'a.py').write_text('print(1)')
        with tempfile.TemporaryDirectory() as d:
            r = sources.prepare_sources('example', Path(d), direction='higher', client=self.Client(),
                                        api=API(), versions={'a/b': 3})
            c = r['candidates'][0]
            self.assertEqual(c['code_version'], '3')
            self.assertEqual(c['score_evidence']['source'], 'bestPublicScore badge')
            self.assertEqual(c['score_evidence']['version_binding'], 'not_verified')
            self.assertEqual(c['public_score_role'], 'badge_only')

    def test_notebook_output_dependencies_survive_both_metadata_views(self):
        code = module('control/kaggle19-baseline-20261024/kaggle_code.py', 'code_metadata_test')
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            put(p / 'kernel-metadata.json', {'kernel_sources': ['owner/encoder/7'], 'code_file': 'a.py'})
            (p / 'a.py').write_text('print(1)')
            self.assertEqual(sources._source_manifest(p)['kernel_sources'], ['owner/encoder/7'])
            self.assertEqual(code._metadata(p)['kernel_sources'], ['owner/encoder/7'])

    def test_repeated_failures_never_turn_a_failed_packet_into_last_good(self):
        class API:
            def kernels_pull(self, *args, **kwargs): raise ConnectionError('unavailable')
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            for _ in range(2):
                sources.prepare_sources('example', p, direction='higher', client=self.Client(), api=API())
            self.assertIsNone(json.loads((p / 'LATEST.json').read_text())['last_usable_packet'])

    def test_discovery_fallback_passes_the_verified_direction(self):
        with patch.object(subprocess, 'run',
                          return_value=SimpleNamespace(returncode=0, stdout='{"rows": []}', stderr='')) as run:
            sources._web_code_list('example', direction='lower')
        command = run.call_args.args[0]
        self.assertEqual(command[command.index('--direction') + 1], 'lower')


class CodeListTests(unittest.TestCase):
    def setUp(self):
        self.reader = module('control/kaggle19-baseline-20261024/kaggle_read.py', 'code_list_test')

    @staticmethod
    def card(ref, score):
        return {'href': '/code/' + ref + '/comments', 'title': ref, 'score': str(score), 'votes': '1 votes'}

    def read(self, batches, **kwargs):
        body = kwargs.pop('body', 'No notebooks found')
        class Page:
            def __init__(self):
                self.calls = 0
                self.mouse = SimpleNamespace(wheel=lambda *a: None)
            def eval_on_selector_all(self, *args):
                value = batches[min(self.calls, len(batches) - 1)]
                self.calls += 1
                return value
            def wait_for_timeout(self, *args):
                pass
            def inner_text(self, *args):
                return body
        page = Page()
        browser = SimpleNamespace(close=lambda: None)
        with patch.object(self.reader, 'open_page', return_value=(SimpleNamespace(stop=lambda: None), browser, page)) as open_page:
            result = self.reader.code_list('example', **kwargs)
        return result, open_page.call_args.args[0]

    def test_blank_code_page_is_not_an_empty_competition(self):
        with self.assertRaisesRegex(ValueError, 'confirmed empty'):
            self.read([[]], direction='higher', body='')
        with self.assertRaisesRegex(ValueError, 'confirmed empty'):
            self.read([[]], direction='higher', body='Something went wrong: Failed to fetch')

    def test_lower_is_better_on_server_and_in_result(self):
        r, url = self.read([[self.card('a/best', 23), self.card('b/worse', 50)]], direction='lower', limit=2)
        self.assertIn('scoreAscending', url)
        self.assertEqual([x['ref'] for x in r['rows']], ['a/best', 'b/worse'])

    def test_reads_new_dom_after_scroll(self):
        r, _ = self.read([[self.card('a/first', .8)],
                          [self.card('a/first', .8), self.card('b/second', .7)]], direction='higher', limit=2)
        self.assertEqual(len(r['rows']), 2)

    def test_pages_return_distinct_slices(self):
        cards = [self.card('a/n' + str(n), 1 - n / 100) for n in range(6)]
        first, _ = self.read([cards], direction='higher', page=1, limit=3)
        second, _ = self.read([cards], direction='higher', page=2, limit=3)
        self.assertEqual(len(second['rows']), 3)
        self.assertFalse(set(x['ref'] for x in first['rows']) & set(x['ref'] for x in second['rows']))


class SearchDeadlineTests(unittest.TestCase):
    def test_discussion_read_uses_url_when_competition_is_also_supplied(self):
        worker=module('control/kaggle19-baseline-20261024/search_worker.py','discussion_target_test')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);url='https://www.kaggle.com/competitions/owned/discussion/123'
            put(p/'control/BASELINE_SUPPORT.json',{'deadline_epoch':time.time()+100,'direction':'higher'})
            put(p/'artifacts/mcp-search/req-one.json',{'id':'one','tool':'kaggle_read',
                'arguments':{'action':'discussion_read','competition':'owned','url':url}})
            with patch.object(worker.subprocess,'run',return_value=SimpleNamespace(returncode=0,stdout='{"status":"ok"}',stderr='')) as run:
                worker.serve_mcp_search(p)
            self.assertEqual(run.call_args.args[0][-1],url)
            self.assertTrue(run.call_args.args[0][1].endswith('kaggle_discussions.py'))

    def test_mcp_request_carries_remaining_task_deadline(self):
        with tempfile.TemporaryDirectory() as d, patch.dict('os.environ', {'MCP_WORKSPACE': d}):
            mcp = module('control/skills/kaggle-baseline-pipeline/templates/mcp_search_server.py', 'mcp_deadline_test')
            deadline = time.time() + 200
            put(Path(d) / 'control/BASELINE_SUPPORT.json', {'deadline_epoch': deadline})
            def response(_):
                req = next(mcp.DIR.glob('req-*.json'))
                data = json.loads(req.read_text())
                self.assertLessEqual(data['deadline_epoch'], deadline)
                self.assertGreater(data['deadline_epoch'], time.time() + 120)
                put(mcp.DIR / ('resp-' + data['id'] + '.json'), {'status': 'ok', 'text': 'ready'})
            with patch.object(mcp.time, 'sleep', side_effect=response):
                text, ok = mcp.call_host('kaggle_read', {'action': 'code_read', 'ref': 'a/b'})
            self.assertTrue(ok)
            self.assertEqual(text, 'ready')

    def test_expired_request_never_launches_a_worker_child(self):
        worker = module('control/kaggle19-baseline-20261024/search_worker.py', 'expired_read_test')
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            put(p / 'control/BASELINE_SUPPORT.json', {'deadline_epoch': time.time()+100, 'direction': 'higher'})
            put(p / 'artifacts/mcp-search/req-one.json', {'id': 'one', 'tool': 'kaggle_read',
                'arguments': {'action': 'code_read', 'ref': 'a/b'}, 'deadline_epoch': time.time()-1})
            with patch.object(worker.subprocess, 'run', side_effect=AssertionError('expired request must not execute')):
                worker.serve_mcp_search(p)
            r = json.loads((p / 'artifacts/mcp-search/resp-one.json').read_text())
            self.assertEqual(r['status'], 'error')
            self.assertIn('TimeoutError', r['text'])

    def test_worker_web_fetch_supports_offset_and_max_chars(self):
        worker = module('control/kaggle19-baseline-20261024/search_worker.py', 'fetch_offset_test')
        body = 'X' * 60000 + 'Y' * 25000
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            put(p / 'control/BASELINE_SUPPORT.json', {'deadline_epoch': time.time() + 100})
            put(p / 'artifacts/mcp-search/req-1.json', {'id': '1', 'tool': 'web_fetch', 'arguments': {'url': 'https://example.test/f', 'offset': 60000, 'max_chars': 30000}})
            with patch('rsi_ml.baseline_search.fetch', return_value=('Cert', body)):
                worker.serve_mcp_search(p)
            r = json.loads((p / 'artifacts/mcp-search/resp-1.json').read_text())
            self.assertEqual(r['status'], 'ok')
            self.assertIn('offset=60000..85000/85000', r['text'])
            self.assertTrue(r['text'].endswith('Y' * 25000))

    def test_host_kernel_output_and_github_assets_resolve_and_extract(self):
        import io, sys, tarfile, types
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); ws = root / 'ws'
            put(ws / 'control/BASELINE_SUPPORT.json', {'deadline_epoch': time.time() + 120, 'gpu_mib': 0})
            put(ws / 'PUBLIC_ASSET_REQUEST.json', {'id': 'ko1', 'kind': 'kernel', 'ref': 'owner/nb', 'mode': 'latest'})
            class FakeKernelsClient:
                def list_kernel_session_output(_, req):
                    return SimpleNamespace(files=[SimpleNamespace(file_name='submission.zip', url='https://example.test/s.zip')], log=None, next_page_token=None)
            class FakeClientCtx:
                def __enter__(self): return SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=FakeKernelsClient()))
                def __exit__(self, *a): return False
            fake_kt = types.ModuleType('kagglesdk.kernels.types.kernels_api_service')
            fake_kt.ApiListKernelSessionOutputRequest = SimpleNamespace
            def child(command, **kw):
                assets.download(*command[2:])
                return SimpleNamespace(returncode=0)
            with patch.dict(sys.modules, {'kagglesdk': types.ModuleType('kagglesdk'),
                                          'kagglesdk.kernels': types.ModuleType('kagglesdk.kernels'),
                                          'kagglesdk.kernels.types': types.ModuleType('kagglesdk.kernels.types'),
                                          'kagglesdk.kernels.types.kernels_api_service': fake_kt}), \
                 patch.object(sources, 'host_kaggle_api', return_value=SimpleNamespace(build_kaggle_client=lambda: FakeClientCtx())), \
                 patch.object(sources, 'current_kernel_version', return_value=9), \
                 patch('urllib.request.build_opener', return_value=SimpleNamespace(open=lambda req, timeout=300: io.BytesIO(b'ZIPDATA'))), \
                 patch.object(assets.subprocess, 'run', side_effect=child), \
                 patch.object(assets, 'CACHE_INDEX', root / 'empty-index'):
                rec = assets.process_assets(ws)
            self.assertEqual(rec['status'], 'ready')
            self.assertEqual(rec['result']['kind'], 'kernel_output')
            self.assertEqual(rec['result']['resolved_version'], '9')
            self.assertEqual((Path(rec['result']['files_directory']) / 'submission.zip').read_bytes(), b'ZIPDATA')

            sha = 'e' * 40
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode='w:gz') as tf:
                payload = ('z' * 70000).encode()
                info = tarfile.TarInfo(name=f'repo-{sha}/data/full.cert')
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
            gh_bytes = buf.getvalue()
            with patch.object(assets, '_github_sha', return_value=sha), \
                 patch('urllib.request.build_opener', return_value=SimpleNamespace(open=lambda req, timeout=300: io.BytesIO(gh_bytes))), \
                 patch.object(assets, 'CACHE_INDEX', root / 'empty-index'):
                assets.download('github', 'owner/repo', root / 'gh-out', root / 'gh-res.json')
            gh_res = json.loads((root / 'gh-res.json').read_text())
            self.assertEqual(gh_res['status'], 'ready')
            self.assertEqual((Path(gh_res['files_directory']) / 'data/full.cert').stat().st_size, 70000)


if __name__ == '__main__':
    unittest.main()
