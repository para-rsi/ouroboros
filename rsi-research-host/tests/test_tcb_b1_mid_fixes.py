"""Focused regression tests for TCB-B1-1A MID fixes (429 backoff, safe retry+adopt, errorDescription, owner privacy)."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsi_ml import mid_publisher
from test_kaggle_account_pool import _write_pool, FakePoolKaggleApi
from test_mid_publisher import FakeKaggleApi


def _make_type_c_bundle(root: Path, content: str = "print('ok')\n", *, with_payload: bool = True):
    bundle = root / 'bundle'
    bundle.mkdir(parents=True, exist_ok=True)
    if with_payload:
        (bundle / 'weights').mkdir(exist_ok=True)
        (bundle / 'weights' / 'w.bin').write_bytes(b'abc')
    (bundle / 'infer.py').write_text(content, encoding='utf-8')
    (bundle / 'kernel-metadata.json').write_text(json.dumps({
        'id': 'orig/demo', 'code_file': 'infer.py', 'language': 'python',
        'kernel_type': 'script', 'is_private': True, 'enable_internet': False,
    }), encoding='utf-8')
    return bundle


def _write_req(ws: Path, cand: str, *, bundle_dir: str = 'bundle', sub_csv: str = '', extra: dict | None = None):
    req_dir = ws / 'control' / 'mid-requests'
    req_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        'candidate': cand, 'bundle_dir': bundle_dir, 'submission_csv': sub_csv,
        'replay_argv': [], 'replay_gpu_mib': 0, 'development_evidence': [], 'source_references': [],
        **(extra or {}),
    }
    p = req_dir / f'{cand}.json'
    p.write_text(json.dumps(payload), encoding='utf-8')
    return p


class TcbB1MidFixesTests(unittest.TestCase):
    def setUp(self):
        self._old_delays = os.environ.get('RSI_MID_NET_RETRY_DELAYS')
        os.environ['RSI_MID_NET_RETRY_DELAYS'] = '0'

    def tearDown(self):
        if self._old_delays is None:
            os.environ.pop('RSI_MID_NET_RETRY_DELAYS', None)
        else:
            os.environ['RSI_MID_NET_RETRY_DELAYS'] = self._old_delays

    # --- Fix 1: score_wait HTTP 429 structured backoff, non-429 fails, dedup alias single slot/release ---

    def test_score_wait_structured_429_backs_off_30s_zero_api_calls_then_scores(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / 'run'
            (run_dir / 'control').mkdir(parents=True)
            settings = {'enabled': True, 'competition': 'q-comp', 'max_score_wait_seconds': 300, 'reserve_final': 1}
            quota = {'status': 'ready', 'max_mid': 2, 'is_kernels_only': False}
            ledger = {
                'schema_version': 1, 'competition': 'q-comp', 'max_mid': 2, 'is_kernels_only': False,
                'items': {
                    't1::c1': {
                        'key': 't1::c1', 'task_id': 't1', 'workspace': td, 'candidate': 'c1',
                        'phase': 'score_wait', 'submission_ref': '59279944', 'account_name': 'acc1',
                        'quota_consumed': True, 'score_wait_started_epoch': 1000.0, 'updated_epoch': 1000.0,
                        'is_kernels_only': False, 'request': {'candidate': 'c1'},
                    }
                },
            }
            (run_dir / 'control' / 'MID_LEDGER.json').write_text(json.dumps(ledger))

            class Fake429ThenCompleteApi(FakeKaggleApi):
                def __init__(self):
                    super().__init__(daily_limit=5, is_kernels=False)
                    self.poll_calls = 0

                def competition_submissions(self, comp, page_size=50):
                    self.poll_calls += 1
                    if self.poll_calls == 1:
                        inner = RuntimeError('Too Many Requests')
                        inner.response = SimpleNamespace(status_code=429)
                        outer = ValueError('SDK wrapper error')
                        outer.__cause__ = inner
                        raise outer
                    return [SimpleNamespace(ref='59279944', status='COMPLETE', public_score='33.62555', error_description='')]

            api = Fake429ThenCompleteApi()
            with patch('rsi_ml.mid_publisher.time.time', return_value=1010.0):
                fb1 = mid_publisher.step_once(run_dir, settings, {}, api=api, quota=quota)
            self.assertEqual(fb1['items'][0]['phase'], 'score_wait')
            self.assertEqual(fb1['items'][0]['submission_ref'], '59279944')
            self.assertEqual(fb1['items'][0]['account_name'], 'acc1')
            self.assertTrue(fb1['items'][0]['quota_consumed'])
            self.assertEqual(api.poll_calls, 1)
            saved = json.loads((run_dir / 'control' / 'MID_LEDGER.json').read_text())['items']['t1::c1']
            self.assertEqual(saved['score_wait_started_epoch'], 1000.0)
            self.assertEqual(saved['next_poll_epoch'], 1040.0)

            # During 30s backoff window: zero API calls!
            with patch('rsi_ml.mid_publisher.time.time', return_value=1025.0):
                fb2 = mid_publisher.step_once(run_dir, settings, {}, api=api, quota=quota)
            self.assertEqual(fb2['items'][0]['phase'], 'score_wait')
            self.assertEqual(api.poll_calls, 1)

            # After 30s backoff window: polls again and scores.
            with patch('rsi_ml.mid_publisher.time.time', return_value=1041.0):
                fb3 = mid_publisher.step_once(run_dir, settings, {}, api=api, quota=quota)
            self.assertEqual(fb3['items'][0]['phase'], 'scored')
            self.assertAlmostEqual(fb3['items'][0]['public_score'], 33.62555)
            self.assertEqual(api.poll_calls, 2)

    def test_score_wait_403_with_429_text_and_scoring_error_with_429_still_fail(self):
        for case in ('http_403_with_429_text', 'scoring_error_with_429_text'):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as td:
                run_dir = Path(td) / 'run'
                (run_dir / 'control').mkdir(parents=True)
                settings = {'enabled': True, 'competition': 'q-comp', 'max_score_wait_seconds': 300}
                quota = {'status': 'ready', 'max_mid': 2, 'is_kernels_only': False}
                ledger = {
                    'schema_version': 1, 'competition': 'q-comp', 'max_mid': 2, 'is_kernels_only': False,
                    'items': {
                        't1::c1': {
                            'key': 't1::c1', 'task_id': 't1', 'workspace': td, 'candidate': 'c1',
                            'phase': 'score_wait', 'submission_ref': '59279944',
                            'quota_consumed': True, 'score_wait_started_epoch': 1000.0, 'updated_epoch': 1000.0,
                            'is_kernels_only': False, 'request': {'candidate': 'c1'},
                        }
                    },
                }
                (run_dir / 'control' / 'MID_LEDGER.json').write_text(json.dumps(ledger))

                class CaseApi(FakeKaggleApi):
                    def competition_submissions(self, comp, page_size=50):
                        if case == 'http_403_with_429_text':
                            err = RuntimeError('HTTP 403 Forbidden: mention 429 in message')
                            err.status = 403
                            raise err
                        return [SimpleNamespace(ref='59279944', status='ERROR', public_score=None,
                                                error_description='User notebook got 429 from local mock')]

                with patch('rsi_ml.mid_publisher.time.time', return_value=1010.0):
                    fb = mid_publisher.step_once(run_dir, settings, {}, api=CaseApi(), quota=quota)
                self.assertEqual(fb['items'][0]['phase'], 'failed')
                self.assertIn('429', fb['items'][0]['error'])

    def test_persistent_429_hits_original_timeout_and_dedup_alias_single_slot_single_release(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / 'run'
            ws = root / 'ws'
            _make_type_c_bundle(ws, with_payload=False)
            _write_req(ws, 'c1')
            _write_req(ws, 'c2')
            pool_path = _write_pool(root, [{'name': 'acc1', 'owner': 'owner1', 'priority': 1}])

            class Always429OnScoreWaitApi(FakePoolKaggleApi):
                def __init__(self):
                    super().__init__('owner1', daily_limit=5, is_kernels=True)
                    self.rate_limit_poll = False

                def competition_submit_code(self, file_name, message, competition, kernel, kernel_version, quiet=True):
                    self.rate_limit_poll = True
                    return SimpleNamespace(ref='59990001', message='ok')

                def competition_submissions(self, competition, page_size=20):
                    if self.rate_limit_poll:
                        e = RuntimeError('Rate limited')
                        e.status = 429
                        raise e
                    return super().competition_submissions(competition, page_size=page_size)

            acc_api = Always429OnScoreWaitApi()
            settings = {
                'enabled': True, 'competition': 'q-comp', 'prefix': 'qrun',
                'account_pool_file': str(pool_path), 'max_score_wait_seconds': 50, 'max_in_flight': 2,
            }
            quota = {
                'status': 'ready', 'competition': 'q-comp', 'max_mid': 2,
                'is_kernels_only': True, 'pool_mode': True,
                'pool_accounts': [{'name': 'acc1', 'owner': 'owner1', 'eligible': True, 'available_for_mid': 2}],
            }

            release_tc_calls = []
            orig_release = mid_publisher.kaggle_pool.KaggleAccountPool.release_claim

            def _counting_release(self_pool, comp, acc_name, ckey, *, utc_today=None, release_type_c=False):
                if release_type_c:
                    release_tc_calls.append((acc_name, ckey))
                return orig_release(self_pool, comp, acc_name, ckey, utc_today=utc_today, release_type_c=release_type_c)

            now = [1000.0]
            with patch('rsi_ml.mid_publisher.time.time', side_effect=lambda: now[0]), \
                 patch('rsi_ml.mid_publisher.kaggle_pool.KaggleAccountPool.release_claim', _counting_release):
                # Advance c1 through queued->kernel_push->kernel_wait->submit_pending->score_wait; c2 enters dedup_wait.
                for _ in range(5):
                    fb = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, quota=quota, api_factory=lambda _: acc_api)
                    now[0] += 1.0
                by_cand = {r['candidate']: r for r in fb['items']}
                self.assertEqual(by_cand['c1']['phase'], 'score_wait')
                self.assertEqual(by_cand['c1']['submission_ref'], '59990001')
                self.assertEqual(by_cand['c2']['phase'], 'dedup_wait')
                self.assertEqual(fb['used_mid'], 1)

                # Persistent 429 at +10s keeps score_wait without extending original started_wait.
                now[0] += 10.0
                fb_429 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, quota=quota, api_factory=lambda _: acc_api)
                self.assertEqual({r['candidate']: r['phase'] for r in fb_429['items']}['c1'], 'score_wait')
                self.assertEqual(len(release_tc_calls), 0)

                # Advance past original max_score_wait_seconds (50s): both c1 and dedup alias c2 -> stalled_timeout,
                # sharing 1 slot total and releasing Type C pool claim exactly ONCE.
                now[0] += 60.0
                fb_to = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, quota=quota, api_factory=lambda _: acc_api)
                by_cand = {r['candidate']: r for r in fb_to['items']}
                self.assertEqual(by_cand['c1']['phase'], 'stalled_timeout')
                self.assertEqual(by_cand['c2']['phase'], 'stalled_timeout')
                self.assertEqual(by_cand['c2']['submission_ref'], '59990001')
                self.assertTrue(by_cand['c1']['quota_consumed'])
                self.assertFalse(by_cand['c2']['quota_consumed'])
                self.assertEqual(fb_to['used_mid'], 1)
                self.assertEqual(fb_to['remaining_mid'], 1)
                self.assertEqual(len(release_tc_calls), 1)

    # --- Fix 2: rejected_quota & push ConnectionResetError(104) safe same-key retry + read-only adopt ---

    def test_rejected_quota_allows_explicit_same_key_retry_respecting_max_mid_and_deadline(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / 'run'
            ws = root / 'ws'
            ws.mkdir()
            (ws / 'sub.csv').write_text('id,y\n1,0.5\n')
            req_path = _write_req(ws, 'c1', bundle_dir='', sub_csv='sub.csv')
            pool_path = _write_pool(root, [{'name': 'acc1', 'owner': 'owner1', 'priority': 1}])

            acc_api = FakePoolKaggleApi(
                'owner1', daily_limit=1, is_kernels=False,
                subs=[SimpleNamespace(ref='0', date=datetime.now(timezone.utc))],
            )
            settings = {'enabled': True, 'competition': 'csv-comp', 'prefix': 'csvrun', 'account_pool_file': str(pool_path)}
            quota = {'status': 'ready', 'competition': 'csv-comp', 'max_mid': 1, 'is_kernels_only': False, 'pool_mode': True}

            # Initial attempt: pool account exhausted -> rejected_quota
            fb = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, quota=quota, api_factory=lambda _: acc_api)
            self.assertEqual(fb['items'][0]['phase'], 'rejected_quota')

            # Account recovers, but NO explicit retry request yet -> stays rejected_quota
            acc_api.daily_limit = 5
            fb_idle = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, quota=quota, api_factory=lambda _: acc_api)
            self.assertEqual(fb_idle['items'][0]['phase'], 'rejected_quota')

            # Explicit retry past deadline -> still rejected_quota (never breaks deadline)
            _write_req(ws, 'c1', bundle_dir='', sub_csv='sub.csv', extra={'retry_attempt': 1})
            fb_dead = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, quota=quota,
                                              api_factory=lambda _: acc_api, deadline_epoch=time.time() - 5)
            self.assertEqual(fb_dead['items'][0]['phase'], 'rejected_quota')

            # Explicit retry with valid deadline -> re-admitted and scores!
            _write_req(ws, 'c1', bundle_dir='', sub_csv='sub.csv', extra={'retry_attempt': 2})
            for _ in range(3):
                fb_ok = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, quota=quota,
                                                api_factory=lambda _: acc_api, deadline_epoch=time.time() + 300)
            self.assertEqual(fb_ok['items'][0]['phase'], 'scored')
            self.assertEqual(fb_ok['used_mid'], 1)

            # Second candidate hitting max_mid=1 stays rejected_quota even after explicit retry (never exceeds max_mid!)
            (ws / 'sub2.csv').write_text('id,y\n1,0.9\n')
            _write_req(ws, 'c2', bundle_dir='', sub_csv='sub2.csv')
            fb_cap1 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, quota=quota, api_factory=lambda _: acc_api)
            self.assertEqual({r['candidate']: r['phase'] for r in fb_cap1['items']}['c2'], 'rejected_quota')
            _write_req(ws, 'c2', bundle_dir='', sub_csv='sub2.csv', extra={'retry_attempt': 1})
            fb_cap2 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, quota=quota, api_factory=lambda _: acc_api)
            self.assertEqual({r['candidate']: r['phase'] for r in fb_cap2['items']}['c2'], 'rejected_quota')
            self.assertEqual(fb_cap2['used_mid'], 1)

    def test_push_connection_reset_104_retry_adopts_existing_kernel_and_submission_without_duplicate(self):
        # Case A: kernel already exists on server after ConnectionResetError(104) -> adopts into kernel_wait (0 extra push)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / 'run'
            ws = root / 'ws'
            _make_type_c_bundle(ws, with_payload=False)
            _write_req(ws, 't10-5')
            settings = {'enabled': True, 'competition': 'ntl-comp', 'prefix': 'ntl', 'max_push_net_retries': 1}
            quota = {'status': 'ready', 'competition': 'ntl-comp', 'max_mid': 2, 'is_kernels_only': True}

            class ResetAfterServerCreateKernelApi(FakeKaggleApi):
                def __init__(self):
                    super().__init__(daily_limit=5, is_kernels=True)
                    self.push_calls = 0

                def kernels_push(self, folder, timeout='3600'):
                    self.push_calls += 1
                    meta = json.loads((Path(folder) / 'kernel-metadata.json').read_text())
                    if self.push_calls == 1:
                        # Simulate server created kernel v1 right before TCP reset!
                        self.pushed_kernels[meta['id']] = meta
                        raise ConnectionResetError(104, 'Connection reset by peer')
                    return super().kernels_push(folder, timeout=timeout)

            api = ResetAfterServerCreateKernelApi()
            # Force initial ledger into failed state from push reset (exhausted retries) to test explicit same-key retry
            mid_publisher.step_once(run_dir, settings, {'t10': str(ws)}, api=api, quota=quota)  # queued -> kernel_push
            # Simulate failed ledger directly after push created kernel on server then reset:
            ledger_path = run_dir / 'control' / 'MID_LEDGER.json'
            # Call push once (creates kernel on server, raises ECONNRESET -> stays kernel_push with retry_adopt_pending=True)
            mid_publisher.step_once(run_dir, settings, {'t10': str(ws)}, api=api, quota=quota)
            self.assertEqual(api.push_calls, 1)
            # Force it to failed (as if max_push_net_retries exhausted) and verify explicit same-key retry adopts!
            led = json.loads(ledger_path.read_text())
            led['items']['t10::t10-5'].update(phase='failed', failed_phase='kernel_push', retryable_push_error=True,
                                              error='ConnectionResetError: [Errno 104] Connection reset by peer', quota_consumed=False)
            ledger_path.write_text(json.dumps(led))

            _write_req(ws, 't10-5', extra={'retry_attempt': 1})
            fb_adopt = mid_publisher.step_once(run_dir, settings, {'t10': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb_adopt['items'][0]['phase'], 'kernel_wait')
            self.assertEqual(api.push_calls, 1)  # Adopted! Zero duplicate kernels_push!
            for _ in range(3):
                fb_done = mid_publisher.step_once(run_dir, settings, {'t10': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb_done['items'][0]['phase'], 'scored')
            self.assertEqual(api.push_calls, 1)

        # Case B: submission already exists on server after disconnect -> adopts straight into score_wait (0 duplicate submit!)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / 'run'
            ws = root / 'ws'
            ws.mkdir()
            (ws / 'sub.csv').write_text('id,y\n1,0.5\n')
            _write_req(ws, 'cand-sub', bundle_dir='', sub_csv='sub.csv')
            settings = {'enabled': True, 'competition': 'csv-comp', 'prefix': 'run1'}
            quota = {'status': 'ready', 'competition': 'csv-comp', 'max_mid': 2, 'is_kernels_only': False}

            class AlreadySubmittedApi(FakeKaggleApi):
                def __init__(self):
                    super().__init__(daily_limit=5, is_kernels=False)
                    self.submit_calls = 0
                    self.subs = [SimpleNamespace(
                        ref='88881', description='rsi-mid run1 t1 cand-sub abcdef1234',
                        status='COMPLETE', public_score='0.732', error_description='',
                        date=datetime.now(timezone.utc),
                    )]

                def competition_submit(self, *args, **kwargs):
                    self.submit_calls += 1
                    return super().competition_submit(*args, **kwargs)

            api = AlreadySubmittedApi()
            mid_publisher.sync_requests(run_dir, {'t1': str(ws)}, settings, quota=quota)
            ledger_path = run_dir / 'control' / 'MID_LEDGER.json'
            led = json.loads(ledger_path.read_text())
            led['items']['t1::cand-sub'].update(phase='failed', failed_phase='submit_pending', retryable_push_error=True,
                                                error='ConnectionResetError(104)', quota_consumed=False)
            ledger_path.write_text(json.dumps(led))

            _write_req(ws, 'cand-sub', bundle_dir='', sub_csv='sub.csv', extra={'retry_attempt': 1})
            fb1 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb1['items'][0]['phase'], 'score_wait')
            self.assertEqual(fb1['items'][0]['submission_ref'], '88881')
            self.assertEqual(api.submit_calls, 0)
            fb2 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb2['items'][0]['phase'], 'scored')
            self.assertAlmostEqual(fb2['items'][0]['public_score'], 0.732)
            self.assertEqual(api.submit_calls, 0)

    # --- Fix 3: COMPLETE with empty/missing score preserves Kaggle errorDescription ---

    def test_complete_without_score_preserves_error_description_camel_and_snake(self):
        cases = [
            ({'ref': '59101936', 'status': 'COMPLETE', 'publicScore': '', 'errorDescription': 'Notebook Threw Exception: OOM on hidden rerun'},
             'Notebook Threw Exception: OOM on hidden rerun'),
            (SimpleNamespace(ref='59101936', status='SubmissionStatus.COMPLETE', public_score=None,
                             error_description='Submission CSV Not Found'),
             'Submission CSV Not Found'),
        ]
        for sub_obj, expected_desc in cases:
            with self.subTest(expected=expected_desc), tempfile.TemporaryDirectory() as td:
                run_dir = Path(td) / 'run'
                (run_dir / 'control').mkdir(parents=True)
                settings = {'enabled': True, 'competition': 'ntl-comp', 'max_score_wait_seconds': 300}
                quota = {'status': 'ready', 'max_mid': 2, 'is_kernels_only': True}
                ledger = {
                    'schema_version': 1, 'competition': 'ntl-comp', 'max_mid': 2, 'is_kernels_only': True,
                    'items': {
                        't6::9': {
                            'key': 't6::9', 'task_id': 't6', 'workspace': td, 'candidate': '9',
                            'phase': 'score_wait', 'submission_ref': '59101936',
                            'quota_consumed': True, 'score_wait_started_epoch': time.time(),
                            'is_kernels_only': True, 'request': {'candidate': '9'},
                        }
                    },
                }
                (run_dir / 'control' / 'MID_LEDGER.json').write_text(json.dumps(ledger))

                class CompleteEmptyScoreApi(FakeKaggleApi):
                    def competition_submissions(self, comp, page_size=50):
                        return [sub_obj]

                fb = mid_publisher.step_once(run_dir, settings, {}, api=CompleteEmptyScoreApi(), quota=quota)
                item = fb['items'][0]
                self.assertEqual(item['phase'], 'failed')
                self.assertEqual(item['error_description'], expected_desc)
                self.assertIn(expected_desc, item['error'])
                saved = json.loads((run_dir / 'control' / 'MID_LEDGER.json').read_text())['items']['t6::9']
                self.assertEqual(saved['error_description'], expected_desc)
                self.assertIn(expected_desc, saved['error'])

    # --- Fix 4: Host TCB authenticated owner kernel privacy check (fail-closed) ---

    def test_owner_kernel_privacy_check_fail_closed_and_sdk_get_kernel_path(self):
        fail_cases = [
            ('is_private_false', lambda ref: [{'ref': ref, 'isPrivate': False, 'currentVersionNumber': 1}], 'isPrivate=False'),
            ('is_private_missing', lambda ref: [{'ref': ref, 'currentVersionNumber': 1}], 'isPrivate=None'),
            ('sdk_omitted_private', lambda ref: [SimpleNamespace(ref=ref, _is_private=None, is_private=False, current_version_number=1)], 'isPrivate=None'),
            ('version_mismatch', lambda ref: [{'ref': ref, 'isPrivate': True, 'currentVersionNumber': 2}], 'version mismatch'),
            ('metadata_not_found', lambda ref: [], 'metadata not found'),
        ]
        for label, meta_fn, expected_err in fail_cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                run_dir, ws = root / 'run', root / 'ws'
                _make_type_c_bundle(ws, with_payload=False)
                _write_req(ws, 'priv-test')
                settings = {'enabled': True, 'competition': 'q-comp', 'prefix': 'qpriv'}
                quota = {'status': 'ready', 'competition': 'q-comp', 'max_mid': 2, 'is_kernels_only': True}

                class BadPrivacyApi(FakeKaggleApi):
                    def __init__(self):
                        super().__init__(daily_limit=5, is_kernels=True)
                        self.submit_code_calls = 0

                    def kernels_list(self, mine=True, search=None, page_size=20):
                        ref = next(iter(self.pushed_kernels))
                        return meta_fn(ref)

                    def competition_submit_code(self, *args, **kwargs):
                        self.submit_code_calls += 1
                        return super().competition_submit_code(*args, **kwargs)

                api = BadPrivacyApi()
                for _ in range(5):
                    fb = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
                self.assertEqual(fb['items'][0]['phase'], 'failed')
                self.assertIn(expected_err, fb['items'][0]['error'])
                self.assertEqual(api.submit_code_calls, 0)

        # Positive path + ref mismatch via build_kaggle_client().kernels.kernels_api_client.get_kernel
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir, ws = root / 'run', root / 'ws'
            _make_type_c_bundle(ws, with_payload=False)
            _write_req(ws, 'sdk-ok')
            settings = {'enabled': True, 'competition': 'q-comp', 'prefix': 'qpriv'}
            quota = {'status': 'ready', 'competition': 'q-comp', 'max_mid': 2, 'is_kernels_only': True}

            class SdkGetKernelApi(FakeKaggleApi):
                def __init__(self):
                    super().__init__(daily_limit=5, is_kernels=True)
                    self.get_kernel_calls = 0

                @contextmanager
                def build_kaggle_client(self):
                    outer = self

                    class _KernelsApi:
                        def get_kernel(self, req):
                            outer.get_kernel_calls += 1
                            ref = f'{req.user_name}/{req.kernel_slug}'
                            return SimpleNamespace(metadata=SimpleNamespace(
                                ref=ref, _is_private=True, is_private=True, current_version_number=1,
                            ))

                    yield SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=_KernelsApi()))

            api = SdkGetKernelApi()
            for _ in range(6):
                fb = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb['items'][0]['phase'], 'scored')
            self.assertEqual(api.get_kernel_calls, 1)


if __name__ == '__main__':
    unittest.main()
