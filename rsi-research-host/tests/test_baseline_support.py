from pathlib import Path
import tempfile
import unittest

from rsi_ml.baseline_sources import (
    PublicCodeClient,
    metric_direction,
    ranked_candidates,
    unscored_vote_candidates,
    prepare_sources,
)
from rsi_ml.baseline_status import submission_view, summarize


class SourcesTests(unittest.TestCase):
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

    def test_unscored_high_vote_candidates_discovered_and_preserved(self):
        rows = [
            dict(scriptUrl='/code/a/scored', bestPublicScore=1.018, totalVotes=10),
            dict(scriptUrl='/code/arsen123/s27-mit', bestPublicScore=None, totalVotes=85, title='S27 MIT 1.00359'),
            dict(scriptUrl='/code/b/low-vote', totalVotes=2),
        ]
        payload = {'kernels': rows, 'pinnedKernels': [], 'totalCount': 3}
        scored = ranked_candidates([payload], 'lower')
        unscored = unscored_vote_candidates([payload], exclude_refs={c['ref'] for c in scored}, limit=5)
        self.assertEqual([c['ref'] for c in scored], ['a/scored'])
        self.assertEqual([c['ref'] for c in unscored], ['arsen123/s27-mit', 'b/low-vote'])
        self.assertEqual(unscored[0]['public_score_role'], 'unscored_high_votes')
        self.assertIsNone(unscored[0]['public_score'])

        class FakeClient:
            def discover(self, *args, **kwargs):
                return {
                    'competition': 'obscura',
                    'direction': 'lower',
                    'fetched_at': 'now',
                    'candidates': scored,
                    'unscored_candidates': unscored,
                }

        class FakeApi:
            def __init__(self):
                self.calls = []

            def kernels_pull(self, kernel, path, metadata=False, quiet=True):
                self.calls.append(kernel)
                Path(path, 'train.py').write_text('print(1)\n')

        api = FakeApi()
        with tempfile.TemporaryDirectory() as d:
            result = prepare_sources('obscura', Path(d), direction='lower', limit=1, include_unscored=1, client=FakeClient(), api=api)
            self.assertEqual(api.calls, ['a/scored', 'arsen123/s27-mit'])
            self.assertEqual(result['candidates'][1]['public_score_role'], 'unscored_high_votes')
            index = next(Path(d).glob('*/INDEX.md')).read_text()
            self.assertIn('unscored high-vote notebook', index)


class StatusTests(unittest.TestCase):
    def test_complete_with_error_or_empty_score_is_not_scored(self):
        self.assertEqual(submission_view({'status': 'COMPLETE', 'public_score': '',
                                         'error_description': 'hidden rerun failed'})['stage'], 'failed')
        self.assertEqual(submission_view({'status': 'COMPLETE', 'public_score': ''})['stage'], 'awaiting_score')
        self.assertEqual(submission_view({'status': 'COMPLETE', 'public_score': '0'})['stage'], 'scored')
        self.assertNotIn('private_score', submission_view({'private_score': 0.9}))

    def test_full_slug_keys_and_best_direction(self):
        single = 'low-cost-motor-imagery-decoding-for-rehab'
        cross = single + '-cross-subject'
        result = summarize([
            {'competition': single, 'direction': 'higher', 'submissions': [
                {'status': 'COMPLETE', 'public_score': 0.76}, {'status': 'COMPLETE', 'public_score': 0.74}]},
            {'competition': cross, 'direction': 'higher', 'submissions': [
                {'status': 'COMPLETE', 'public_score': 0.79}]},
            {'competition': 'lower-is-better', 'direction': 'lower', 'submissions': [
                {'status': 'COMPLETE', 'public_score': 2}, {'status': 'COMPLETE', 'public_score': 1}]}])
        self.assertEqual(len(result['competitions']), 3)
        self.assertEqual(result['competitions'][single]['best']['public_score'], 0.76)
        self.assertEqual(result['competitions']['lower-is-better']['best']['public_score'], 1)
        self.assertEqual(result['total_submissions'], 5)
        self.assertFalse(result['competitions'][single]['baseline_round_verified'])


if __name__ == '__main__':
    unittest.main()
