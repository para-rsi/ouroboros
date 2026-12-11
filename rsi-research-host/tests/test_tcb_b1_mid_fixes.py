"""Focused regression tests for TCB-B1-1A MID fixes (including Codex R1 3 P0 + 6 P1 counterexamples)."""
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


def _write_req(ws: Path, cand: str, *, bundle_dir: str = 'bundle', sub_csv: str = '', extra: dict | None = None, bump_ns: int = 0):
    req_dir = ws / 'control' / 'mid-requests'
    req_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        'candidate': cand, 'bundle_dir': bundle_dir, 'submission_csv': sub_csv,
        'replay_argv': [], 'replay_gpu_mib': 0, 'development_evidence': [], 'source_references': [],
        **(extra or {}),
    }
    p = req_dir / f'{cand}.json'
    prev_ns = p.stat().st_mtime_ns if p.exists() else 0
    p.write_text(json.dumps(payload), encoding='utf-8')
    if bump_ns > 0 or prev_ns > 0:
        target_ns = max(p.stat().st_mtime_ns, prev_ns) + (bump_ns or 10_000_000)
        os.utime(p, ns=(target_ns, target_ns))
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

    # --- Fix 1 + P1-4: score_wait HTTP 429 single-poll backoff, error text direct terminal, pool backoff skip ---

    def test_score_wait_structured_429_single_poll_backs_off_30s_zero_api_calls_then_scores(self):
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

            class Fake429WrappedInTransportApi(FakeKaggleApi):
                def __init__(self):
                    super().__init__(daily_limit=5, is_kernels=False)
                    self.poll_calls = 0

                def competition_submissions(self, comp, page_size=50):
                    self.poll_calls += 1
                    if self.poll_calls == 1:
                        inner = RuntimeError('Too Many Requests')
                        inner.response = SimpleNamespace(status_code=429)
                        outer = ConnectionError('MaxRetryError wrapper around 429')
                        outer.__cause__ = inner
                        raise outer
                    return [SimpleNamespace(ref='59279944', status='COMPLETE', public_score='33.62555', error_description='')]

            api = Fake429WrappedInTransportApi()
            with patch('rsi_ml.mid_publisher.time.time', return_value=1010.0):
                fb1 = mid_publisher.step_once(run_dir, settings, {}, api=api, quota=quota)
            self.assertEqual(fb1['items'][0]['phase'], 'score_wait')
            self.assertEqual(fb1['items'][0]['submission_ref'], '59279944')
            self.assertEqual(api.poll_calls, 1)  # P1-4: strictly 1 call even when 429 wrapped in transport error!
            saved = json.loads((run_dir / 'control' / 'MID_LEDGER.json').read_text())['items']['t1::c1']
            self.assertEqual(saved['score_wait_started_epoch'], 1000.0)
            self.assertEqual(saved['next_poll_epoch'], 1040.0)

            with patch('rsi_ml.mid_publisher.time.time', return_value=1025.0):
                fb2 = mid_publisher.step_once(run_dir, settings, {}, api=api, quota=quota)
            self.assertEqual(fb2['items'][0]['phase'], 'score_wait')
            self.assertEqual(api.poll_calls, 1)

            with patch('rsi_ml.mid_publisher.time.time', return_value=1041.0):
                fb3 = mid_publisher.step_once(run_dir, settings, {}, api=api, quota=quota)
            self.assertEqual(fb3['items'][0]['phase'], 'scored')
            self.assertAlmostEqual(fb3['items'][0]['public_score'], 33.62555)
            self.assertEqual(api.poll_calls, 2)

    def test_score_wait_403_and_scoring_errors_with_timeout_or_429_text_still_fail_immediately(self):
        cases = (
            'http_403_with_timeout_429_text',
            'scoring_error_with_timeout_429_text',
            'complete_empty_score_with_timed_out_text',
        )
        for case in cases:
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
                        if case == 'http_403_with_timeout_429_text':
                            err = RuntimeError('HTTP 403 Forbidden: TimeoutError (429)')
                            err.status = 403
                            raise err
                        if case == 'scoring_error_with_timeout_429_text':
                            return [SimpleNamespace(ref='59279944', status='ERROR', public_score=None,
                                                    error_description='TimeoutError (429) in notebook')]
                        return [{'ref': '59279944', 'status': 'COMPLETE', 'publicScore': '',
                                 'errorDescription': 'hidden Notebook timed out'}]

                with patch('rsi_ml.mid_publisher.time.time', return_value=1010.0):
                    fb = mid_publisher.step_once(run_dir, settings, {}, api=CaseApi(), quota=quota)
                self.assertEqual(fb['items'][0]['phase'], 'failed')
                if case != 'http_403_with_timeout_429_text':
                    self.assertTrue(fb['items'][0].get('error_description'))

    def test_persistent_429_hits_original_timeout_and_dedup_alias_single_slot_single_release_and_backoff_skips_probe(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / 'run'
            ws = root / 'ws'
            _make_type_c_bundle(ws, with_payload=False)
            _write_req(ws, 'c1')
            _write_req(ws, 'c2')
            pool_path = _write_pool(root, [
                {'name': 'acc1', 'owner': 'owner1', 'priority': 1},
                {'name': 'acc2', 'owner': 'owner2', 'priority': 2},
            ])

            class Always429OnScoreWaitApi(FakePoolKaggleApi):
                def __init__(self, owner):
                    super().__init__(owner, daily_limit=5, is_kernels=True)
                    self.rate_limit_poll = False
                    self.probe_calls = 0

                def competition_submit_code(self, file_name, message, competition, kernel, kernel_version, quiet=True):
                    self.rate_limit_poll = True
                    return SimpleNamespace(ref='59990001', message='ok')

                def competitions_list(self, search=''):
                    self.probe_calls += 1
                    return super().competitions_list(search=search)

                def competition_submissions(self, competition, page_size=20):
                    if self.rate_limit_poll:
                        e = RuntimeError('Rate limited')
                        e.status = 429
                        raise e
                    return super().competition_submissions(competition, page_size=page_size)

            apis = {'acc1': Always429OnScoreWaitApi('owner1'), 'acc2': FakePoolKaggleApi('owner2', daily_limit=5, is_kernels=True)}
            settings = {
                'enabled': True, 'competition': 'q-comp', 'prefix': 'qrun',
                'account_pool_file': str(pool_path), 'max_score_wait_seconds': 50, 'max_in_flight': 2,
            }
            quota = {
                'status': 'ready', 'competition': 'q-comp', 'max_mid': 3,
                'is_kernels_only': True, 'pool_mode': True,
                'pool_accounts': [
                    {'name': 'acc1', 'owner': 'owner1', 'eligible': True, 'available_for_mid': 2},
                    {'name': 'acc2', 'owner': 'owner2', 'eligible': True, 'available_for_mid': 2},
                ],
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
                for _ in range(5):
                    fb = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, quota=quota, api_factory=lambda a: apis[a['name']])
                    now[0] += 1.0
                by_cand = {r['candidate']: r for r in fb['items']}
                self.assertEqual(by_cand['c1']['phase'], 'score_wait')
                self.assertEqual(by_cand['c2']['phase'], 'dedup_wait')

                # Trigger 429 on acc1 -> acc1 enters 30s backoff.
                now[0] += 10.0
                mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, quota=quota, api_factory=lambda a: apis[a['name']])
                probes_before = apis['acc1'].probe_calls

                # P1-4: New distinct candidate c3 enters queued during acc1's backoff window -> acc1 gets 0 probe calls, acc2 is claimed!
                ws2 = root / 'ws2'
                _make_type_c_bundle(ws2, content="print('distinct')\n", with_payload=False)
                _write_req(ws2, 'c3')
                now[0] += 1.0
                fb_b = mid_publisher.step_once(run_dir, settings, {'t1': str(ws), 't2': str(ws2)}, quota=quota, api_factory=lambda a: apis[a['name']])
                self.assertEqual(apis['acc1'].probe_calls, probes_before)
                self.assertEqual({r['candidate']: r.get('account_name') for r in fb_b['items']}['c3'], 'acc2')

                # Advance past original max_score_wait_seconds (50s): c1 + alias c2 -> stalled_timeout, 1 slot total, 1 release.
                now[0] += 60.0
                fb_to = mid_publisher.step_once(run_dir, settings, {'t1': str(ws), 't2': str(ws2)}, quota=quota, api_factory=lambda a: apis[a['name']])
                by_cand = {r['candidate']: r for r in fb_to['items']}
                self.assertEqual(by_cand['c1']['phase'], 'stalled_timeout')
                self.assertEqual(by_cand['c2']['phase'], 'stalled_timeout')
                self.assertEqual(by_cand['c2']['submission_ref'], '59990001')
                self.assertTrue(by_cand['c1']['quota_consumed'])
                self.assertFalse(by_cand['c2']['quota_consumed'])
                self.assertEqual(len([c for c in release_tc_calls if c[0] == 'acc1']), 1)

    # --- P0-1: Real kagglesdk metadata missing version / zero version / empty ref -> fail-closed ---

    def test_p0_1_owner_kernel_privacy_blocks_missing_version_zero_version_empty_ref_and_public(self):
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelResponse, ApiKernelMetadata

        def _sdk_meta(*, ref=None, is_private=None, ver=None):
            m = ApiKernelMetadata()
            if ref is not None:
                m.ref = ref
            if is_private is not None:
                m.is_private = is_private
            if ver is not None:
                m.current_version_number = ver
            resp = ApiGetKernelResponse()
            resp.metadata = m
            return resp

        fail_cases = [
            ('missing_version', lambda ref: _sdk_meta(ref=ref, is_private=True, ver=None), 'version mismatch'),
            ('zero_version', lambda ref: _sdk_meta(ref=ref, is_private=True, ver=0), 'version mismatch'),
            ('stale_version', lambda ref: _sdk_meta(ref=ref, is_private=True, ver=2), 'version mismatch'),
            ('empty_ref', lambda ref: _sdk_meta(ref='', is_private=True, ver=1), 'ref mismatch'),
            ('wrong_ref', lambda ref: _sdk_meta(ref='other/wrong', is_private=True, ver=1), 'ref mismatch'),
            ('is_private_false', lambda ref: _sdk_meta(ref=ref, is_private=False, ver=1), 'isPrivate=False'),
            ('is_private_omitted', lambda ref: _sdk_meta(ref=ref, is_private=None, ver=1), 'isPrivate=None'),
            ('metadata_none', lambda ref: ApiGetKernelResponse(), 'metadata not found'),
        ]
        for label, resp_fn, expected_err in fail_cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                run_dir, ws = root / 'run', root / 'ws'
                _make_type_c_bundle(ws, with_payload=False)
                _write_req(ws, 'p01')
                settings = {'enabled': True, 'competition': 'q-comp', 'prefix': 'qpriv'}
                quota = {'status': 'ready', 'competition': 'q-comp', 'max_mid': 2, 'is_kernels_only': True}

                class SdkBadApi(FakeKaggleApi):
                    def __init__(self):
                        super().__init__(daily_limit=5, is_kernels=True)
                        self.submit_code_calls = 0

                    @contextmanager
                    def build_kaggle_client(self):
                        class _KApi:
                            def get_kernel(self, req):
                                return resp_fn(f'{req.user_name}/{req.kernel_slug}')
                        yield SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=_KApi()))

                    def competition_submit_code(self, *args, **kwargs):
                        self.submit_code_calls += 1
                        return super().competition_submit_code(*args, **kwargs)

                api = SdkBadApi()
                for _ in range(5):
                    fb = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
                self.assertEqual(fb['items'][0]['phase'], 'failed')
                self.assertIn(expected_err, fb['items'][0]['error'])
                self.assertEqual(api.submit_code_calls, 0)

        # Exact positive control with real ApiKernelMetadata: ref + is_private=True + ver=1 -> passes!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir, ws = root / 'run', root / 'ws'
            _make_type_c_bundle(ws, with_payload=False)
            _write_req(ws, 'p01-ok')
            settings = {'enabled': True, 'competition': 'q-comp', 'prefix': 'qpriv'}
            quota = {'status': 'ready', 'competition': 'q-comp', 'max_mid': 2, 'is_kernels_only': True}

            class SdkOkApi(FakeKaggleApi):
                @contextmanager
                def build_kaggle_client(self):
                    class _KApi:
                        def get_kernel(self, req):
                            return _sdk_meta(ref=f'{req.user_name}/{req.kernel_slug}', is_private=True, ver=1)
                    yield SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=_KApi()))

            api = SdkOkApi(daily_limit=5, is_kernels=True)
            for _ in range(6):
                fb = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb['items'][0]['phase'], 'scored')

    # --- P0-2: dedup_wait re-entry enforces max_mid + single-account quota 429 protects reserve_final ---

    def test_p0_2_dedup_wait_reentry_respects_max_mid_and_quota_429_protects_reserve_final(self):
        # Part 1: dedup_wait wake-up MUST NOT exceed max_mid=2 when original consumed a slot and errored!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir, ws = root / 'run', root / 'ws'
            ws.mkdir()
            (ws / 'ab.csv').write_text('id,y\n1,0.5\n')
            (ws / 'c.csv').write_text('id,y\n1,0.9\n')
            _write_req(ws, 'a', bundle_dir='', sub_csv='ab.csv')
            _write_req(ws, 'b', bundle_dir='', sub_csv='ab.csv')
            req_c = _write_req(ws, 'c', bundle_dir='', sub_csv='c.csv')

            class ErrorFirstApi(FakeKaggleApi):
                def __init__(self):
                    super().__init__(daily_limit=10, is_kernels=False)
                    self.submit_count = 0

                def competition_submit(self, file_name, message, competition, quiet=True):
                    self.submit_count += 1
                    ref = str(9100 + self.submit_count)
                    st = 'ERROR' if self.submit_count == 1 else 'COMPLETE'
                    self.subs.append(SimpleNamespace(
                        ref=ref, description=message, status=st,
                        public_score='' if st == 'ERROR' else '0.800',
                        error_description='bad format' if st == 'ERROR' else '',
                        date=datetime.now(timezone.utc),
                    ))
                    return SimpleNamespace(ref=ref, message='ok')

            api = ErrorFirstApi()
            settings = {'enabled': True, 'competition': 'csv-comp', 'prefix': 'cap', 'dedup_by_content': True}
            quota = {'status': 'ready', 'competition': 'csv-comp', 'max_mid': 2, 'is_kernels_only': False}
            # Tick 1: a->submit_pending, b->dedup_wait, c->rejected_quota (max_mid=2 saw a+b initially queued)
            mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            # Retry c now that b is in dedup_wait (used_mid=1 < 2) -> c enters queued/submit_pending
            _write_req(ws, 'c', bundle_dir='', sub_csv='c.csv', bump_ns=20_000_000)
            for _ in range(5):
                fb = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            by_cand = {r['candidate']: r for r in fb['items']}
            self.assertEqual(by_cand['a']['phase'], 'failed')
            self.assertEqual(by_cand['c']['phase'], 'scored')
            self.assertEqual(by_cand['b']['phase'], 'rejected_quota')
            self.assertEqual(api.submit_count, 2)
            self.assertEqual(fb['used_mid'], 2)

        # Part 2: Single-account quota check 429 MUST NOT burn reserve_final slot!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir, ws = root / 'run', root / 'ws'
            ws.mkdir()
            (ws / 'sub.csv').write_text('id,y\n1,0.5\n')
            _write_req(ws, 'r1', bundle_dir='', sub_csv='sub.csv')

            class Quota429Api(FakeKaggleApi):
                def __init__(self):
                    super().__init__(daily_limit=2, is_kernels=False,
                                     subs=[SimpleNamespace(ref='1', date=datetime.now(timezone.utc))])
                    self.submit_calls = 0

                def competition_submissions(self, competition, page_size=20):
                    e = RuntimeError('Rate limit')
                    e.response = SimpleNamespace(status_code=429)
                    raise e

                def competition_submit(self, *args, **kwargs):
                    self.submit_calls += 1
                    return super().competition_submit(*args, **kwargs)

            api = Quota429Api()
            settings = {'enabled': True, 'competition': 'csv-comp', 'reserve_final': 1}
            quota = {'status': 'ready', 'competition': 'csv-comp', 'max_mid': 1, 'reserve_final': 1, 'is_kernels_only': False}
            mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)  # queued -> submit_pending
            fb = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb['items'][0]['phase'], 'submit_pending')
            self.assertEqual(api.submit_calls, 0)

    # --- P0-3: Deadline checks before every irreversible write and outer API init ---

    def test_p0_3_deadline_blocks_writes_after_privacy_check_staging_and_outer_api_init(self):
        # 1) Clock passes deadline during privacy check -> 0 competition_submit_code calls!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir, ws = root / 'run', root / 'ws'
            _make_type_c_bundle(ws, with_payload=False)
            _write_req(ws, 'dl1')
            now = [100.0]

            class SlowPrivacyApi(FakeKaggleApi):
                def __init__(self):
                    super().__init__(daily_limit=5, is_kernels=True)
                    self.submit_calls = 0

                def kernels_list(self, mine=True, search=None, page_size=20):
                    now[0] = 120.0  # Crosses deadline 110 during metadata query!
                    return super().kernels_list(mine=mine, search=search, page_size=page_size)

                def competition_submit_code(self, *args, **kwargs):
                    self.submit_calls += 1
                    return super().competition_submit_code(*args, **kwargs)

            api = SlowPrivacyApi()
            settings = {'enabled': True, 'competition': 'q-comp', 'prefix': 'dl'}
            quota = {'status': 'ready', 'competition': 'q-comp', 'max_mid': 2, 'is_kernels_only': True}
            with patch('rsi_ml.mid_publisher.time.time', side_effect=lambda: now[0]):
                for _ in range(3):  # queued -> kernel_push -> kernel_wait -> submit_pending
                    mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota, deadline_epoch=110.0)
                fb = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota, deadline_epoch=110.0)
            self.assertEqual(fb['items'][0]['phase'], 'submit_pending')
            self.assertEqual(api.submit_calls, 0)

        # 2) Clock passes deadline during dataset_push staging (and 409 branch) -> 0 writes!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir, ws = root / 'run', root / 'ws'
            _make_type_c_bundle(ws, with_payload=True)
            _write_req(ws, 'dl2')
            now = [100.0]

            class TrackingDsApi(FakeKaggleApi):
                def __init__(self):
                    super().__init__(daily_limit=5, is_kernels=True)
                    self.ds_writes = 0

                def dataset_create_new(self, *args, **kwargs):
                    self.ds_writes += 1
                    return super().dataset_create_new(*args, **kwargs)

            orig_stage = mid_publisher._stage_dataset_and_kernel

            def _slow_stage(*args, **kwargs):
                res = orig_stage(*args, **kwargs)
                now[0] = 120.0
                return res

            api = TrackingDsApi()
            settings = {'enabled': True, 'competition': 'q-comp', 'prefix': 'dl'}
            quota = {'status': 'ready', 'competition': 'q-comp', 'max_mid': 2, 'is_kernels_only': True}
            with patch('rsi_ml.mid_publisher.time.time', side_effect=lambda: now[0]):
                mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota, deadline_epoch=110.0)
                with patch('rsi_ml.mid_publisher._stage_dataset_and_kernel', side_effect=_slow_stage):
                    fb = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota, deadline_epoch=110.0)
            self.assertEqual(fb['items'][0]['phase'], 'dataset_push')
            self.assertEqual(api.ds_writes, 0)

        # 3) Outer host_kaggle_api() NOT initialized past deadline!
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / 'run'
            (run_dir / 'control').mkdir(parents=True)
            (run_dir / 'control' / 'MID_LEDGER.json').write_text(json.dumps({
                'schema_version': 1, 'competition': 'q-comp', 'max_mid': 1, 'is_kernels_only': False,
                'items': {'t1::c1': {'key': 't1::c1', 'task_id': 't1', 'workspace': td, 'candidate': 'c1',
                                     'phase': 'score_wait', 'submission_ref': '1', 'quota_consumed': True}},
            }))
            with patch('rsi_ml.baseline_sources.host_kaggle_api') as mock_init:
                mid_publisher.step_once(run_dir, {'enabled': True, 'competition': 'q-comp'}, {}, deadline_epoch=time.time() - 5)
            mock_init.assert_not_called()

    # --- P1-1 + P1-2: Exact adopt only (no old prefix/v1 hijack), fingerprint lock, pre-write persist, rejected_quota preserves retry_adopt_pending ---

    def test_p1_1_and_p1_2_exact_adopt_no_old_hijack_fingerprint_guard_and_prewrite_persist(self):
        # 1) Old 8-day submission with same prefix & candidate MUST NOT be adopted when item has no submit_message!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir, ws = root / 'run', root / 'ws'
            _make_type_c_bundle(ws, with_payload=False)
            _write_req(ws, 'same')
            settings = {'enabled': True, 'competition': 'ntl', 'prefix': 'same-prefix'}
            quota = {'status': 'ready', 'competition': 'ntl', 'max_mid': 2, 'is_kernels_only': True}

            class OldSubOnAccountApi(FakeKaggleApi):
                def __init__(self):
                    super().__init__(daily_limit=5, is_kernels=True)
                    self.subs = [SimpleNamespace(
                        ref='123', description='rsi-mid same-prefix t same kv7',
                        status='COMPLETE', public_score='0.999', error_description='',
                        date=datetime(2026, 11, 25, tzinfo=timezone.utc),
                    )]

            api = OldSubOnAccountApi()
            mid_publisher.sync_requests(run_dir, {'t': str(ws)}, settings, quota=quota)
            ledger_path = run_dir / 'control' / 'MID_LEDGER.json'
            led = json.loads(ledger_path.read_text())
            led['items']['t::same'].update(phase='failed', failed_phase='kernel_push', retryable_push_error=True,
                                           error='ConnectionResetError(104)', quota_consumed=False)
            ledger_path.write_text(json.dumps(led))
            _write_req(ws, 'same', bump_ns=20_000_000)
            mid_publisher.step_once(run_dir, settings, {'t': str(ws)}, api=api, quota=quota)  # queued -> kernel_push
            fb = mid_publisher.step_once(run_dir, settings, {'t': str(ws)}, api=api, quota=quota)
            self.assertNotEqual(fb['items'][0].get('submission_ref'), '123')
            self.assertEqual(fb['items'][0]['phase'], 'kernel_wait')

        # 2) Editing workspace file after staging fails closed instead of pushing stale kernel_dir!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir, ws = root / 'run', root / 'ws'
            _make_type_c_bundle(ws, content="print('v1')\n", with_payload=False)
            _write_req(ws, 'mut')
            settings = {'enabled': True, 'competition': 'ntl', 'prefix': 'p11', 'max_push_net_retries': 1}
            quota = {'status': 'ready', 'competition': 'ntl', 'max_mid': 2, 'is_kernels_only': True}

            class ResetPushApi(FakeKaggleApi):
                def kernels_push(self, folder, timeout='3600'):
                    raise ConnectionResetError(104, 'reset')

            api = ResetPushApi(daily_limit=5, is_kernels=True)
            for _ in range(3):  # queued -> kernel_push -> reset -> failed
                mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            (ws / 'bundle' / 'infer.py').write_text("print('MUTATED')\n", encoding='utf-8')
            _write_req(ws, 'mut', bump_ns=20_000_000)
            fb = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb['items'][0]['phase'], 'failed')
            self.assertIn('fingerprint changed', fb['items'][0]['error'])

        # 3) P1-2: retry_adopt_pending survives temporary rejected_quota + pre-write persist prevents duplicate submit on crash!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir, ws = root / 'run', root / 'ws'
            _make_type_c_bundle(ws, with_payload=False)
            _write_req(ws, 'a')
            settings = {'enabled': True, 'competition': 'ntl', 'prefix': 'p12', 'max_push_net_retries': 1}
            quota = {'status': 'ready', 'competition': 'ntl', 'max_mid': 1, 'is_kernels_only': True}

            class ServerCreatedThenResetApi(FakeKaggleApi):
                def __init__(self):
                    super().__init__(daily_limit=5, is_kernels=True)
                    self.push_calls = 0

                def kernels_push(self, folder, timeout='3600'):
                    self.push_calls += 1
                    meta = json.loads((Path(folder) / 'kernel-metadata.json').read_text())
                    if self.push_calls == 1:
                        self.pushed_kernels[meta['id']] = meta
                        raise ConnectionResetError(104, 'reset after server write')
                    return super().kernels_push(folder, timeout=timeout)

            api = ServerCreatedThenResetApi()
            mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)  # queued -> kernel_push
            mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)  # push #1 creates v1, raises 104
            self.assertEqual(api.push_calls, 1)
            # Force failed after reconcile retries exhausted, then occupy slot with B so retrying A hits rejected_quota!
            ledger_path = run_dir / 'control' / 'MID_LEDGER.json'
            led = json.loads(ledger_path.read_text())
            led['items']['t1::a'].update(phase='failed', failed_phase='kernel_push', retryable_push_error=True, retry_adopt_pending=True, quota_consumed=False)
            led['items']['t2::b'] = {'key': 't2::b', 'task_id': 't2', 'candidate': 'b', 'phase': 'score_wait', 'quota_consumed': True}
            ledger_path.write_text(json.dumps(led))
            _write_req(ws, 'a', bump_ns=20_000_000)
            mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            led = json.loads(ledger_path.read_text())
            self.assertEqual(led['items']['t1::a']['phase'], 'rejected_quota')
            self.assertTrue(led['items']['t1::a']['retry_adopt_pending'])  # Preserved across rejected_quota!
            # B fails without consuming quota -> retry A -> MUST adopt existing v1 with 0 second kernels_push!
            led['items']['t2::b'].update(phase='failed', quota_consumed=False)
            ledger_path.write_text(json.dumps(led))
            _write_req(ws, 'a', bump_ns=20_000_000)
            mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)  # queued -> kernel_push
            fb_adopt = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual({r['candidate']: r['phase'] for r in fb_adopt['items']}['a'], 'kernel_wait')
            self.assertEqual(api.push_calls, 1)

        # 4) P1-2 crash right after competition_submit -> ledger ALREADY persisted submit_attempted + submit_message -> restart reconciles with 0 duplicate submits!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir, ws = root / 'run', root / 'ws'
            ws.mkdir()
            (ws / 'sub.csv').write_text('id,y\n1,0.5\n')
            _write_req(ws, 'crash', bundle_dir='', sub_csv='sub.csv')
            settings = {'enabled': True, 'competition': 'csv-comp', 'prefix': 'cr'}
            quota = {'status': 'ready', 'competition': 'csv-comp', 'max_mid': 2, 'is_kernels_only': False}

            class CrashAfterAcceptApi(FakeKaggleApi):
                def __init__(self):
                    super().__init__(daily_limit=5, is_kernels=False)
                    self.submit_calls = 0

                def competition_submit(self, file_name, message, competition, quiet=True):
                    self.submit_calls += 1
                    super().competition_submit(file_name, message, competition, quiet=quiet)
                    raise BaseException('Simulated SIGKILL right after server accept')

            api = CrashAfterAcceptApi()
            mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)  # queued -> submit_pending
            with self.assertRaises(BaseException):
                mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(api.submit_calls, 1)
            # Restart after SIGKILL: must reconcile without calling competition_submit again!
            fb = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb['items'][0]['phase'], 'score_wait')
            self.assertEqual(api.submit_calls, 1)

    # --- P1-3: Retry adopt respects pool claim_account lease + reconcile 429 never fails over to second account ---

    def test_p1_3_retry_respects_cross_run_pool_lease_and_reconcile_429_does_not_failover(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_a, run_b = root / 'run-a', root / 'run-b'
            ws_a = root / 'ws-a'
            _make_type_c_bundle(ws_a, with_payload=False)
            _write_req(ws_a, 'a1')
            pool_path = _write_pool(root, [
                {'name': 'acc1', 'owner': 'owner1', 'priority': 1},
                {'name': 'acc2', 'owner': 'owner2', 'priority': 2},
            ])
            apis = {
                'acc1': FakePoolKaggleApi('owner1', daily_limit=5, is_kernels=True),
                'acc2': FakePoolKaggleApi('owner2', daily_limit=5, is_kernels=True),
            }
            settings = {'enabled': True, 'competition': 'q-comp', 'prefix': 'ra', 'account_pool_file': str(pool_path)}
            quota = {'status': 'ready', 'competition': 'q-comp', 'max_mid': 2, 'is_kernels_only': True, 'pool_mode': True}

            # Run A stages and simulates failed push on acc1 (releasing lease)
            mid_publisher.step_once(run_a, settings, {'t1': str(ws_a)}, quota=quota, api_factory=lambda a: apis[a['name']])
            ledger_a = run_a / 'control' / 'MID_LEDGER.json'
            led = json.loads(ledger_a.read_text())
            led['items']['t1::a1'].update(phase='failed', failed_phase='kernel_push', retryable_push_error=True,
                                          kernel_push_attempted=True, kernel='owner1/some-k', quota_consumed=False)
            ledger_a.write_text(json.dumps(led))
            pool = mid_publisher.kaggle_pool.KaggleAccountPool(pool_path, api_factory=lambda a: apis[a['name']])
            pool.release_claim('q-comp', 'acc1', f'{run_a.resolve()}::t1::a1', release_type_c=True)

            # Run B now claims acc1's Type C lease!
            chosen_b, _ = pool.claim_account(
                'q-comp', f'{run_b.resolve()}::t1::b1',
                retry_net=mid_publisher._retry_net, find_competition=mid_publisher._find_competition,
                field_getter=mid_publisher._field, count_today=mid_publisher.count_utc_today_submissions,
                preferred_account='acc1', type_c_exclusive=True,
            )
            self.assertEqual(chosen_b['name'], 'acc1')

            # Run A retries while Run B holds acc1 -> Run A MUST stay queued (does NOT bypass lease or switch to acc2)!
            _write_req(ws_a, 'a1', bump_ns=20_000_000)
            fb_wait = mid_publisher.step_once(run_a, settings, {'t1': str(ws_a)}, quota=quota, api_factory=lambda a: apis[a['name']])
            self.assertEqual(fb_wait['items'][0]['phase'], 'queued')
            self.assertEqual(fb_wait['items'][0]['account_name'], 'acc1')

            # Release Run B's lease -> Run A re-claims acc1 and enters kernel_push; inject 429 ("429 Client Error") during reconcile!
            pool.release_claim('q-comp', 'acc1', f'{run_b.resolve()}::t1::b1', release_type_c=True)
            mid_publisher.step_once(run_a, settings, {'t1': str(ws_a)}, quota=quota, api_factory=lambda a: apis[a['name']])

            def _raise_429(*args, **kwargs):
                e = RuntimeError('429 Client Error: Too Many Requests')
                e.response = SimpleNamespace(status_code=429)
                raise e

            with patch.object(apis['acc1'], 'kernels_list', side_effect=_raise_429):
                fb_429 = mid_publisher.step_once(run_a, settings, {'t1': str(ws_a)}, quota=quota, api_factory=lambda a: apis[a['name']])
            self.assertEqual(fb_429['items'][0]['phase'], 'kernel_push')
            self.assertEqual(fb_429['items'][0]['account_name'], 'acc1')  # NO failover to acc2!
            self.assertEqual(len(apis['acc2'].pushed_kernels), 0)

    # --- P1-6: Permanent failures with "503" not misclassified as retryable + conflict advances request_mtime_ns ---

    def test_p1_6_permanent_503_size_or_privacy_errors_never_retry_and_conflict_advances_mtime(self):
        # 1) Source size 1,050,390 bytes (contains "503") -> permanent failure, mtime bump MUST NOT retry!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir, ws = root / 'run', root / 'ws'
            _make_type_c_bundle(ws, content='x = "' + ('a' * 1050) + '"\n', with_payload=False)
            _write_req(ws, 'sz503')
            settings = {'enabled': True, 'competition': 'q-comp', 'prefix': 'p16', 'max_kernel_source_bytes': 503}
            quota = {'status': 'ready', 'competition': 'q-comp', 'max_mid': 2, 'is_kernels_only': True}
            api = FakeKaggleApi(daily_limit=5, is_kernels=True)
            mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)  # queued -> kernel_push
            fb1 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)  # fails with 503 in msg
            self.assertEqual(fb1['items'][0]['phase'], 'failed')
            self.assertIn('503', fb1['items'][0]['error'])

            # Rewrite with different payload + newer mtime (simulating Director conflict retry) -> stays failed, mtime advances!
            req_p = _write_req(ws, 'sz503', extra={'extra_director_field': True}, bump_ns=50_000_000)
            req_ns = req_p.stat().st_mtime_ns
            fb2 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb2['items'][0]['phase'], 'failed')
            saved = json.loads((run_dir / 'control' / 'MID_LEDGER.json').read_text())['items']['t1::sz503']
            self.assertTrue(saved['conflict_detected'])
            self.assertFalse(saved['retryable_push_error'])
            self.assertGreaterEqual(saved['request_mtime_ns'], req_ns)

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

    # --- R2 P0-A: submit_attempted reconcile 429 preserves submit_pending + run slot (max_mid=1 never submits 2) ---

    def test_r2_p0_a_submit_attempted_reconcile_429_preserves_slot_and_blocks_second_submit(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir, ws = root / 'run', root / 'ws'
            ws.mkdir()
            (ws / 'a.csv').write_text('id,y\n1,0.5\n')
            (ws / 'b.csv').write_text('id,y\n1,0.9\n')
            _write_req(ws, 'a', bundle_dir='', sub_csv='a.csv')
            settings = {'enabled': True, 'competition': 'csv-comp', 'prefix': 'p0a'}
            quota = {'status': 'ready', 'competition': 'csv-comp', 'max_mid': 1, 'is_kernels_only': False}

            class CrashThen429Api(FakeKaggleApi):
                def __init__(self):
                    super().__init__(daily_limit=5, is_kernels=False)
                    self.submit_calls = 0
                    self.fail_429 = False

                def competition_submit(self, file_name, message, competition, quiet=True):
                    self.submit_calls += 1
                    super().competition_submit(file_name, message, competition, quiet=quiet)
                    if self.submit_calls == 1:
                        raise BaseException('SIGKILL after server accept')
                    return SimpleNamespace(ref=self.subs[-1].ref, message='ok')

                def competition_submissions(self, competition, page_size=20):
                    if self.fail_429:
                        e = RuntimeError('429 Too Many Requests')
                        e.response = SimpleNamespace(status_code=429)
                        raise e
                    return super().competition_submissions(competition, page_size=page_size)

            api = CrashThen429Api()
            now = [1000.0]
            with patch('rsi_ml.mid_publisher.time.time', side_effect=lambda: now[0]):
                mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)  # queued -> submit_pending
                with self.assertRaises(BaseException):
                    mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
                self.assertEqual(api.submit_calls, 1)

                # Restart with 429 on reconcile -> A stays submit_pending, used_mid=1!
                api.fail_429 = True
                fb_429 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
                self.assertEqual(fb_429['items'][0]['phase'], 'submit_pending')
                self.assertEqual(fb_429['used_mid'], 1)

                # B arrives while A is in 429 backoff -> B MUST be rejected_quota; 0 second submit!
                _write_req(ws, 'b', bundle_dir='', sub_csv='b.csv')
                now[0] = 1010.0
                fb_b = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
                by_c = {r['candidate']: r for r in fb_b['items']}
                self.assertEqual(by_c['a']['phase'], 'submit_pending')
                self.assertEqual(by_c['b']['phase'], 'rejected_quota')
                self.assertEqual(api.submit_calls, 1)

                # After 30s backoff, A reconciles its ref without re-submitting!
                api.fail_429 = False
                now[0] = 1040.0
                fb_rec = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
                self.assertEqual({r['candidate']: r['phase'] for r in fb_rec['items']}['a'], 'score_wait')
                self.assertEqual(api.submit_calls, 1)

    # --- R2 P0-B: deadline checked AFTER save(MID_LEDGER), before empty _load_ledger, and inside outer auth retry ---

    def test_r2_p0_b_deadline_checked_after_prewrite_save_empty_load_ledger_and_outer_auth_retry(self):
        # 1) Clock crosses deadline during pre-write save(MID_LEDGER) -> 0 competition_submit calls!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir, ws = root / 'run', root / 'ws'
            ws.mkdir()
            (ws / 'sub.csv').write_text('id,y\n1,0.5\n')
            _write_req(ws, 'p0b', bundle_dir='', sub_csv='sub.csv')
            now = [100.0]

            class CountSubApi(FakeKaggleApi):
                def __init__(self):
                    super().__init__(daily_limit=5, is_kernels=False)
                    self.sub_calls = 0

                def competition_submit(self, *args, **kwargs):
                    self.sub_calls += 1
                    return super().competition_submit(*args, **kwargs)

            api = CountSubApi()
            settings = {'enabled': True, 'competition': 'csv-comp', 'prefix': 'p0b'}
            quota = {'status': 'ready', 'competition': 'csv-comp', 'max_mid': 2, 'is_kernels_only': False}
            orig_save = mid_publisher.save

            def _slow_save(path, data):
                res = orig_save(path, data)
                if Path(path).name == 'MID_LEDGER.json' and any(v.get('submit_attempted') for v in (data.get('items') or {}).values()):
                    now[0] = 120.0  # Crosses deadline 110 during pre-write save!
                return res

            with patch('rsi_ml.mid_publisher.time.time', side_effect=lambda: now[0]):
                mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota, deadline_epoch=110.0)
                with patch('rsi_ml.mid_publisher.save', side_effect=_slow_save):
                    fb = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota, deadline_epoch=110.0)
            self.assertEqual(fb['items'][0]['phase'], 'submit_pending')
            self.assertEqual(api.sub_calls, 0)

        # 2) Empty run_dir + no quota + past deadline -> 0 resolve_mid_quota / auth calls!
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / 'empty-run'
            with patch('rsi_ml.mid_publisher.resolve_mid_quota') as mock_q:
                mid_publisher.step_once(run_dir, {'enabled': True, 'competition': 'q-comp', 'mode': 'dynamic'}, {}, deadline_epoch=time.time() - 5)
            mock_q.assert_not_called()

        # 3) Outer host_kaggle_api() retry stops if attempt 1 crosses deadline!
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / 'run'
            (run_dir / 'control').mkdir(parents=True)
            (run_dir / 'control' / 'MID_LEDGER.json').write_text(json.dumps({
                'schema_version': 1, 'competition': 'q-comp', 'max_mid': 1, 'is_kernels_only': False,
                'items': {'t1::c1': {'key': 't1::c1', 'task_id': 't1', 'workspace': td, 'candidate': 'c1',
                                     'phase': 'score_wait', 'submission_ref': '1', 'quota_consumed': True}},
            }))
            now = [100.0]
            auth_times = []

            def _flaky_auth():
                auth_times.append(now[0])
                now[0] = 120.0
                raise ConnectionResetError(104, 'reset during auth')

            with patch('rsi_ml.mid_publisher.time.time', side_effect=lambda: now[0]), \
                 patch('rsi_ml.mid_quota._net_retry_delays', return_value=(0.0, 0.0)), \
                 patch('rsi_ml.baseline_sources.host_kaggle_api', side_effect=_flaky_auth):
                mid_publisher.step_once(run_dir, {'enabled': True, 'competition': 'q-comp'}, {}, deadline_epoch=110.0)
            self.assertEqual(auth_times, [100.0])

    # --- R2 P1-A + R2 P1-B: long IDs unique msg, CSV fingerprint drift blocked, legacy staging isolated, SaveKernel crash adopt ---

    def test_r2_p1_a_and_p1_b_long_id_msg_csv_drift_legacy_staging_and_savekernel_crash_adopt(self):
        # 1) Long 54-char task_id + 64-char candidate across 2 runs -> distinct 120-char submit_message!
        tid, cid = 't' + 'a' * 53, 'c' + 'b' * 63
        m1 = mid_publisher._mid_submit_message({'task_id': tid, 'candidate': cid, 'is_kernels_only': True, 'kernel_version': 1, 'run_item_id': f'run1:1:{tid}::{cid}'}, {'prefix': 'sameprefix'})
        m2 = mid_publisher._mid_submit_message({'task_id': tid, 'candidate': cid, 'is_kernels_only': True, 'kernel_version': 1, 'run_item_id': f'run2:2:{tid}::{cid}'}, {'prefix': 'sameprefix'})
        self.assertLessEqual(len(m1), 120)
        self.assertNotEqual(m1, m2)

        # 2) CSV edited after submit_attempted transient failure -> blocked by staged_fingerprint!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir, ws = root / 'run', root / 'ws'
            ws.mkdir()
            (ws / 'sub.csv').write_text('id,y\n1,0.5\n')
            _write_req(ws, 'csvdrift', bundle_dir='', sub_csv='sub.csv')
            settings = {'enabled': True, 'competition': 'csv-comp', 'prefix': 'dr', 'max_submit_net_retries': 1}
            quota = {'status': 'ready', 'competition': 'csv-comp', 'max_mid': 2, 'is_kernels_only': False}

            class ResetSubApi(FakeKaggleApi):
                def competition_submit(self, *args, **kwargs):
                    raise ConnectionResetError(104, 'reset')

            api = ResetSubApi(daily_limit=5, is_kernels=False)
            for _ in range(3):  # queued -> submit_pending -> reset x2 -> failed
                mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            (ws / 'sub.csv').write_text('id,y\n1,0.9\n')
            _write_req(ws, 'csvdrift', bundle_dir='', sub_csv='sub.csv', bump_ns=20_000_000)
            fb = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb['items'][0]['phase'], 'failed')
            self.assertIn('fingerprint changed', fb['items'][0]['error'])

        # 3) Legacy ledger without run_item_id does NOT auto-adopt unrelated old v1!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir, ws = root / 'run', root / 'ws'
            _make_type_c_bundle(ws, with_payload=False)
            _write_req(ws, 'leg')
            old_kdir = run_dir / 'mid-staging' / 'old-k'
            old_kdir.mkdir(parents=True)
            (old_kdir / 'infer.py').write_text("print('ok')\n")
            (old_kdir / 'kernel-metadata.json').write_text(json.dumps({'id': 'testowner/legacy-slug', 'code_file': 'infer.py', 'is_private': True}))
            (run_dir / 'control').mkdir(parents=True)
            (run_dir / 'control' / 'MID_LEDGER.json').write_text(json.dumps({
                'schema_version': 1, 'competition': 'q-comp', 'max_mid': 2, 'is_kernels_only': True,
                'items': {'t1::leg': {
                    'key': 't1::leg', 'task_id': 't1', 'workspace': str(ws), 'candidate': 'leg',
                    'phase': 'kernel_push', 'is_kernels_only': True, 'bundle_dir': str(ws / 'bundle'),
                    'kernel': 'testowner/legacy-slug', 'kernel_dir': str(old_kdir),
                    'kernel_push_attempted': True, 'retry_adopt_pending': True,
                    'request': {'candidate': 'leg', 'bundle_dir': 'bundle'},
                }},
            }))

            class OldSlugExistsApi(FakeKaggleApi):
                def kernels_list(self, mine=True, search=None, page_size=20):
                    return [SimpleNamespace(ref='testowner/legacy-slug', is_private=True, current_version_number=1)]

            api = OldSlugExistsApi(daily_limit=5, is_kernels=True)
            # Because run_item_id is missing, _adopt_existing_remote does NOT adopt unrelated old v1!
            adopted = mid_publisher._adopt_existing_remote(
                json.loads((run_dir / 'control' / 'MID_LEDGER.json').read_text())['items']['t1::leg'],
                'q-comp', api,
            )
            self.assertIsNone(adopted)

        # 4) R2 P1-B: SIGKILL right after kernels_push creates v1 -> restart adopts v1 with 0 second kernels_push!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir, ws = root / 'run', root / 'ws'
            _make_type_c_bundle(ws, with_payload=False)
            _write_req(ws, 'kcrash')
            settings = {'enabled': True, 'competition': 'q-comp', 'prefix': 'p1b'}
            quota = {'status': 'ready', 'competition': 'q-comp', 'max_mid': 2, 'is_kernels_only': True}

            class CrashAfterSaveKernelApi(FakeKaggleApi):
                def __init__(self):
                    super().__init__(daily_limit=5, is_kernels=True)
                    self.push_calls = 0

                def kernels_push(self, folder, timeout='3600'):
                    self.push_calls += 1
                    meta = json.loads((Path(folder) / 'kernel-metadata.json').read_text())
                    self.pushed_kernels[meta['id']] = meta
                    raise BaseException('SIGKILL right after SaveKernel created v1')

            api = CrashAfterSaveKernelApi()
            mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)  # queued -> kernel_push
            with self.assertRaises(BaseException):
                mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(api.push_calls, 1)
            # Restart: consumes persisted retry_adopt_pending + kernel_push_attempted -> adopts v1, 0 second push!
            fb = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb['items'][0]['phase'], 'kernel_wait')
            self.assertEqual(fb['items'][0]['kernel_version'], 1)
            self.assertEqual(api.push_calls, 1)

    # --- R2 P1-C + P2-1: failover skips backed-off account + HTTP 408 stays transient in score_wait ---

    def test_r2_p1_c_failover_skips_backoff_account_and_p2_1_http_408_stays_transient(self):
        # 1) R2 P1-C: Account A is in 429 backoff; B triggers failover -> A gets 0 probe calls, B defers to queued!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir, ws = root / 'run', root / 'ws'
            ws.mkdir()
            (ws / 'b.csv').write_text('id,y\n1,0.5\n')
            pool_path = _write_pool(root, [
                {'name': 'accA', 'owner': 'ownerA', 'priority': 1},
                {'name': 'accB', 'owner': 'ownerB', 'priority': 2},
            ])

            class CountingProbeApi(FakePoolKaggleApi):
                def __init__(self, owner, daily_limit=5, subs=None):
                    super().__init__(owner, daily_limit=daily_limit, is_kernels=False, subs=subs)
                    self.probe_calls = 0

                def competitions_list(self, search=''):
                    self.probe_calls += 1
                    return super().competitions_list(search=search)

            now_dt = datetime.now(timezone.utc)
            apis = {
                'accA': CountingProbeApi('ownerA', daily_limit=5),
                'accB': CountingProbeApi('ownerB', daily_limit=1, subs=[SimpleNamespace(ref='0', date=now_dt)]),
            }
            (run_dir / 'control').mkdir(parents=True)
            (run_dir / 'control' / 'MID_LEDGER.json').write_text(json.dumps({
                'schema_version': 1, 'competition': 'csv-comp', 'max_mid': 2, 'is_kernels_only': False,
                'items': {
                    't1::a': {'key': 't1::a', 'task_id': 't1', 'workspace': str(ws), 'candidate': 'a',
                              'phase': 'score_wait', 'submission_ref': '100', 'account_name': 'accA',
                              'next_poll_epoch': 2000.0, 'score_wait_started_epoch': 1000.0, 'quota_consumed': True},
                    't2::b': {'key': 't2::b', 'task_id': 't2', 'workspace': str(ws), 'candidate': 'b',
                              'phase': 'submit_pending', 'account_name': 'accB', 'account_reserve_final': 0,
                              'submission_csv': str(ws / 'b.csv'), 'is_kernels_only': False, 'quota_consumed': False},
                },
            }))
            settings = {'enabled': True, 'competition': 'csv-comp', 'account_pool_file': str(pool_path)}
            quota = {'status': 'ready', 'competition': 'csv-comp', 'max_mid': 2, 'is_kernels_only': False, 'pool_mode': True}
            with patch('rsi_ml.mid_publisher.time.time', return_value=1010.0):
                fb = mid_publisher.step_once(run_dir, settings, {'t2': str(ws)}, quota=quota, api_factory=lambda a: apis[a['name']])
            self.assertEqual(apis['accA'].probe_calls, 0)
            self.assertEqual({r['candidate']: r['phase'] for r in fb['items']}['b'], 'queued')

        # 2) P2-1: HTTP 408 Request Timeout stays transient in score_wait, then scores on next tick!
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / 'run'
            (run_dir / 'control').mkdir(parents=True)
            (run_dir / 'control' / 'MID_LEDGER.json').write_text(json.dumps({
                'schema_version': 1, 'competition': 'q-comp', 'max_mid': 1, 'is_kernels_only': False,
                'items': {'t1::c1': {'key': 't1::c1', 'task_id': 't1', 'workspace': td, 'candidate': 'c1',
                                     'phase': 'score_wait', 'submission_ref': '59279944', 'quota_consumed': True,
                                     'score_wait_started_epoch': time.time()}},
            }))

            class Http408ThenOkApi(FakeKaggleApi):
                def __init__(self):
                    super().__init__(daily_limit=5, is_kernels=False)
                    self.n = 0

                def competition_submissions(self, comp, page_size=50):
                    self.n += 1
                    if self.n <= 2:
                        e = RuntimeError('408 Request Timeout')
                        e.response = SimpleNamespace(status_code=408)
                        raise e
                    return [SimpleNamespace(ref='59279944', status='COMPLETE', public_score='0.888', error_description='')]

            api = Http408ThenOkApi()
            fb1 = mid_publisher.step_once(run_dir, {'enabled': True, 'competition': 'q-comp'}, {}, api=api)
            self.assertEqual(fb1['items'][0]['phase'], 'score_wait')
            fb2 = mid_publisher.step_once(run_dir, {'enabled': True, 'competition': 'q-comp'}, {}, api=api)
            self.assertEqual(fb2['items'][0]['phase'], 'scored')
            self.assertAlmostEqual(fb2['items'][0]['public_score'], 0.888)


if __name__ == '__main__':
    unittest.main()
