from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from contextlib import nullcontext

from rsi_agent.host_tools.sources import metric_direction, ranked_candidates, prepare_sources
from rsi_agent.host_tools import sources


class SourcesTests(unittest.TestCase):
    def setUp(self):
        def pull(api, ref, folder, version=None):
            return api.kernels_pull(ref + ('/' + str(version) if version is not None else ''),
                                    str(folder), metadata=True, quiet=True)
        patcher = patch.object(sources, 'pull_kernel', side_effect=pull)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_metric_uses_verified_direction_when_false_is_omitted(self):
        self.assertEqual(metric_direction({'evaluationAlgorithm': {}}, 'lower'), 'lower')
        with self.assertRaisesRegex(ValueError, 'direction'):
            metric_direction({'evaluationAlgorithm': {}}, None)
        with self.assertRaisesRegex(ValueError, 'conflict'):
            metric_direction({'evaluationAlgorithm': {'isMax': True}}, 'lower')

    def test_actual_score_beats_votes_and_preserves_zero(self):
        rows = [dict(scriptUrl='/code/a/popular', bestPublicScore=0.3, totalVotes=999),
                dict(scriptUrl='/code/b/best', bestPublicScore=0.8, totalVotes=1),
                dict(scriptUrl='/code/c/zero', bestPublicScore=0.0),
                dict(scriptUrl='/code/d/unknown')]
        payload = {'kernels': rows, 'pinnedKernels': [rows[0]], 'totalCount': 0}
        result = ranked_candidates([payload], 'higher')
        self.assertEqual([r['ref'] for r in result], ['b/best', 'a/popular', 'c/zero'])
        self.assertIsNone(result[0]['best_score_version_id'])
        self.assertEqual(result[0]['score_version_binding'], 'unverified')
        self.assertEqual(result[0]['public_score_role'], 'badge_only')

    def test_prepare_sources_does_not_bind_score_to_current_code(self):
        class Client:
            def discover(self, *args, **kwargs):
                return {'competition': 'example', 'direction': 'higher', 'fetched_at': 'now',
                        'candidates': [{'ref': 'a/b', 'public_score': 0.7,
                                        'code_url': 'https://www.kaggle.com/code/a/b'}]}
        class Api:
            def __init__(self):
                self.calls = []
            def kernels_pull(self, kernel, path, metadata=False, quiet=True):
                self.calls.append(kernel)
                Path(path, 'notebook.ipynb').write_text('{}')
        api = Api()
        with tempfile.TemporaryDirectory() as d:
            result = prepare_sources('example', Path(d), direction='higher', client=Client(), api=api)
            self.assertEqual(api.calls, ['a/b'])
            candidate = result['candidates'][0]
            self.assertEqual(candidate['code_version'], 'current')
            self.assertEqual(candidate['code_version_binding'], 'unverified_current_version')
            self.assertEqual(candidate['score_version_binding'], 'not_verified')
            self.assertEqual(candidate['public_score_role'], 'badge_only')
            self.assertEqual(result['score_version_binding'], 'not_verified')
            index = next(Path(d).glob('*/INDEX.md')).read_text()
            self.assertIn('score badge; current code; version binding unverified', index)

    def test_prepare_sources_uses_explicit_version(self):
        class Client:
            def discover(self, *args, **kwargs):
                return {'competition': 'example', 'direction': 'higher', 'fetched_at': 'now',
                        'candidates': [{'ref': 'a/b', 'public_score': 0.7,
                                        'code_url': 'https://www.kaggle.com/code/a/b'}]}
        class Api:
            def __init__(self):
                self.calls = []
            def kernels_pull(self, kernel, path, metadata=False, quiet=True):
                self.calls.append(kernel)
                Path(path, 'notebook.ipynb').write_text('{}')
        api = Api()
        with tempfile.TemporaryDirectory() as d:
            result = prepare_sources('example', Path(d), direction='higher', client=Client(), api=api,
                                     versions={'a/b': 3})
            self.assertEqual(api.calls, ['a/b/3'])
            candidate = result['candidates'][0]
            self.assertEqual(candidate['code_version'], '3')
            self.assertEqual(candidate['code_version_binding'], 'explicit_version')
            self.assertEqual(candidate['score_version_binding'], 'not_verified')
            self.assertEqual(candidate['public_score_role'], 'badge_only')
            self.assertEqual(result['score_version_binding'], 'not_verified')
            index = next(Path(d).glob('*/INDEX.md')).read_text()
            self.assertIn('explicit code version 3', index)

    def test_resolved_current_version_is_pinned_without_binding_historical_score(self):
        class Client:
            def discover(self, *args, **kwargs):
                return {'competition': 'example', 'direction': 'higher', 'fetched_at': 'now',
                        'candidates': [{'ref': 'a/b', 'public_score': 0.7,
                                        'code_url': 'https://www.kaggle.com/code/a/b'}]}
        class Api:
            def __init__(self):self.calls=[]
            def kernels_pull(self,kernel,path,**kwargs):
                self.calls.append(kernel);Path(path,'source.py').write_text('answer=42')
        api=Api()
        with tempfile.TemporaryDirectory() as directory, patch.object(sources,'current_kernel_version',return_value=7):
            result=prepare_sources('example',Path(directory),direction='higher',client=Client(),api=api)
            index=next(Path(directory).glob('*/INDEX.md')).read_text()
        self.assertEqual(api.calls,['a/b/7'])
        self.assertEqual(result['candidates'][0]['code_version'],'7')
        self.assertEqual(result['candidates'][0]['code_version_binding'],'resolved_current_version')
        self.assertEqual(result['candidates'][0]['score_version_binding'],'not_verified')
        self.assertIn('resolved current code version 7',index)

    def test_failed_download_is_explicit_and_does_not_erase_old_packet(self):
        class Client:
            def discover(self, *args, **kwargs):
                return {'competition': 'example', 'direction': 'higher', 'fetched_at': 'now',
                        'candidates': [{'ref': 'a/b', 'public_score': 0.7,
                                        'code_url': 'https://www.kaggle.com/code/a/b'}]}
        class Api:
            def kernels_pull(self, *args, **kwargs):
                raise RuntimeError('unavailable')
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            old = root / 'old.ipynb'; old.write_text('keep')
            result = prepare_sources('example', root, direction='higher', client=Client(), api=Api())
            self.assertEqual(result['status'], 'source_access_blocked')
            self.assertEqual(result['candidates'][0]['source_status'], 'failed')
            self.assertEqual(old.read_text(), 'keep')


class KernelVersionTransportTests(unittest.TestCase):
    def test_pinned_version_is_sent_in_the_sdk_version_label_field(self):
        received = []
        def get(request):
            received.append(request)
            return SimpleNamespace(blob=SimpleNamespace(language='Python', kernel_type='script', source='answer=42'),
                                   metadata=SimpleNamespace(ref='owner/kernel', language='python',
                                                            kernel_type='script', dataset_data_sources=['owner/data']))
        api = SimpleNamespace(build_kaggle_client=lambda: nullcontext(
            SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=SimpleNamespace(get_kernel=get)))))
        with tempfile.TemporaryDirectory() as folder, patch.object(sources, 'kernel_request', side_effect=SimpleNamespace):
            source = sources.pull_kernel(api, 'owner/kernel', Path(folder), '40')
            self.assertEqual(received[0].kernel_slug, 'kernel')
            self.assertEqual(received[0].version_label, 'v40')
            self.assertEqual(source.read_text(), 'answer=42')
            import json
            meta = json.loads((Path(folder) / 'kernel-metadata.json').read_text())
            self.assertEqual(meta['dataset_sources'], ['owner/data'])
