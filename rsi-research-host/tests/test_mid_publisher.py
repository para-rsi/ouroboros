"""Tests for dynamic Kaggle MID quota calculation and async Host MID publisher."""
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import ssl
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsi_ml import mid_publisher


class FakeKaggleApi:
    def __init__(self, *, daily_limit=5, is_kernels=False, disabled=False, subs=None, kernel_status='COMPLETE'):
        self.daily_limit = daily_limit
        self.is_kernels = is_kernels
        self.disabled = disabled
        self.subs = list(subs or [])
        self.kernel_status = kernel_status
        self.calls = []
        self.pushed_datasets = {}
        self.pushed_kernels = {}

    def get_config_value(self, key):
        return 'testowner' if 'user' in str(key).lower() else None

    def competitions_list(self, search=''):
        self.calls.append(('competitions_list', search))
        return SimpleNamespace(competitions=[SimpleNamespace(
            ref=f'https://www.kaggle.com/competitions/{search}',
            max_daily_submissions=self.daily_limit,
            is_kernels_submissions_only=self.is_kernels,
            submissions_disabled=self.disabled,
        )])

    def competition_submissions(self, competition, page_size=20):
        self.calls.append(('competition_submissions', competition))
        return list(self.subs)

    def dataset_create_new(self, folder, public=False, quiet=True, convert_to_csv=False, dir_mode='zip'):
        meta = json.loads((Path(folder) / 'dataset-metadata.json').read_text())
        self.pushed_datasets[meta['id']] = {'folder': folder, 'public': public, 'files': [p.name for p in Path(folder).iterdir()]}
        self.calls.append(('dataset_create_new', meta['id'], public))
        return SimpleNamespace(ref=meta['id'], error='', status='ok')

    def dataset_status(self, dataset):
        self.calls.append(('dataset_status', dataset))
        return 'ready'

    def kernels_push(self, folder, timeout='3600'):
        meta = json.loads((Path(folder) / 'kernel-metadata.json').read_text())
        self.pushed_kernels[meta['id']] = meta
        self.calls.append(('kernels_push', meta['id'], meta.get('enable_internet'), meta.get('is_private')))
        return SimpleNamespace(ref=meta['id'], version_number=1, error='')

    def kernels_list(self, mine=True, search=None, page_size=20):
        self.calls.append(('kernels_list', search))
        return [
            SimpleNamespace(ref=ref, is_private=bool(meta.get('is_private')), current_version_number=1)
            for ref, meta in self.pushed_kernels.items()
            if not search or search in ref
        ]

    def kernels_status(self, kernel):
        self.calls.append(('kernels_status', kernel))
        return SimpleNamespace(status=self.kernel_status, failure_message='')

    def kernels_output(self, kernel, path, file_pattern=None, force=True, quiet=True, page_size=50):
        self.calls.append(('kernels_output', kernel))
        out = Path(path) / 'submission.csv'
        out.write_text('id,target\n1,0.5\n')
        return [str(out)], ''

    def competition_submit(self, file_name, message, competition, quiet=True):
        self.calls.append(('competition_submit', file_name, competition))
        ref = str(9000 + len(self.subs) + 1)
        self.subs.append(SimpleNamespace(
            ref=ref, description=message, status='SubmissionStatus.COMPLETE', public_score='0.612',
            private_score='0.999-SECRET', error_description='', date=datetime.now(timezone.utc),
        ))
        return SimpleNamespace(ref=ref, message='ok')

    def competition_submit_code(self, file_name, message, competition, kernel, kernel_version, quiet=True):
        self.calls.append(('competition_submit_code', kernel, kernel_version, competition))
        ref = str(9500 + len(self.subs) + 1)
        self.subs.append(SimpleNamespace(
            ref=ref, description=message, status='SubmissionStatus.COMPLETE', public_score='0.498',
            private_score='0.888-SECRET', error_description='', date=datetime.now(timezone.utc),
        ))
        return SimpleNamespace(ref=ref, message='ok')


class MidPublisherTests(unittest.TestCase):
    def test_dynamic_budget_scales_with_daily_limit_and_reserves_final(self):
        self.assertEqual(mid_publisher.compute_mid_budget(daily_limit=1)['max_mid'], 0)
        self.assertEqual(mid_publisher.compute_mid_budget(daily_limit=2)['max_mid'], 1)
        self.assertEqual(mid_publisher.compute_mid_budget(daily_limit=5, is_kernels_only=True)['max_mid'], 2)
        self.assertEqual(mid_publisher.compute_mid_budget(daily_limit=10, is_kernels_only=True)['max_mid'], 5)
        self.assertEqual(mid_publisher.compute_mid_budget(daily_limit=10, is_kernels_only=False)['max_mid'], 2)
        self.assertEqual(mid_publisher.compute_mid_budget(daily_limit=10, mid_cap=3)['max_mid'], 3)
        self.assertEqual(mid_publisher.compute_mid_budget(daily_limit=5, used_today=4)['max_mid'], 0)
        self.assertEqual(mid_publisher.compute_mid_budget(daily_limit=5, submissions_disabled=True)['max_mid'], 0)

    def test_resolve_mid_quota_counts_utc_today_and_fails_closed(self):
        today = date(2026, 11, 18)
        subs = [
            SimpleNamespace(ref='1', date=datetime(2026, 11, 18, 10, 0, tzinfo=timezone.utc)),
            SimpleNamespace(ref='2', date=datetime(2026, 11, 17, 23, 59, tzinfo=timezone.utc)),
        ]
        api = FakeKaggleApi(daily_limit=5, is_kernels=True, subs=subs)
        quota = mid_publisher.resolve_mid_quota('synthetic-comp', api=api, settings={'enabled': True}, utc_today=today)
        self.assertEqual(quota['status'], 'ready')
        self.assertEqual(quota['used_today'], 1)
        self.assertEqual(quota['remaining_today'], 4)
        self.assertEqual(quota['max_mid'], 2)

        class BrokenApi:
            def competitions_list(self, **_):
                raise ConnectionError('offline')

        closed = mid_publisher.resolve_mid_quota('synthetic-comp', api=BrokenApi(), settings={'enabled': True})
        self.assertEqual(closed['status'], 'quota_unavailable')
        self.assertEqual(closed['max_mid'], 0)

        fallback = mid_publisher.resolve_mid_quota(
            'synthetic-comp', api=BrokenApi(),
            settings={'enabled': True, 'fallback_daily_submissions': 4},
        )
        self.assertEqual(fallback['status'], 'ready')
        self.assertEqual(fallback['source'], 'config_fallback')

    def test_direct_csv_shared_quota_strips_private_score_and_protects_final(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run_dir = root / 'run'
            workspaces = {}
            for tid in ('t1', 't2', 't3'):
                ws = run_dir / 'tasks' / tid
                ws.mkdir(parents=True)
                (ws / 'sub.csv').write_text('id,y\n1,0.5\n')
                (ws / 'MID.json').write_text(json.dumps({
                    'candidate': f'{tid}-cand', 'bundle_dir': '', 'submission_csv': 'sub.csv',
                    'replay_argv': [], 'replay_gpu_mib': 0,
                    'development_evidence': ['0.8'], 'source_references': [],
                }))
                workspaces[tid] = str(ws)
            api = FakeKaggleApi(daily_limit=5, is_kernels=False)
            quota = {'status': 'ready', 'competition': 'csv-comp', 'max_mid': 2,
                     'reserve_final': 1, 'is_kernels_only': False}
            settings = {'enabled': True, 'competition': 'csv-comp', 'prefix': 'csvrun'}
            for _ in range(3):
                fb = mid_publisher.step_once(run_dir, settings, workspaces, api=api, quota=quota)
            by_task = {row['task_id']: row for row in fb['items']}
            self.assertEqual(by_task['t1']['phase'], 'scored')
            self.assertEqual(by_task['t1']['public_score'], 0.612)
            self.assertEqual(by_task['t2']['phase'], 'scored')
            self.assertEqual(by_task['t3']['phase'], 'rejected_quota')
            raw_feedback = (run_dir / 'live/MID_FEEDBACK.json').read_text()
            self.assertNotIn('private_score', raw_feedback)
            self.assertNotIn('SECRET', raw_feedback)
            ws1_fb = json.loads((Path(workspaces['t1']) / 'MID_FEEDBACK.json').read_text())
            self.assertEqual(len(ws1_fb['items']), 1)
            self.assertEqual(ws1_fb['remaining_mid'], 0)

    def test_live_reserve_final_blocks_submit_when_external_submissions_consume_quota(self):
        with tempfile.TemporaryDirectory() as d:
            run_dir = Path(d) / 'run'
            ws = Path(d) / 'ws'
            ws.mkdir(parents=True)
            (ws / 'sub.csv').write_text('id,y\n1,0.5\n')
            (ws / 'MID.json').write_text(json.dumps({
                'candidate': 'late', 'bundle_dir': '', 'submission_csv': 'sub.csv',
                'replay_argv': [], 'replay_gpu_mib': 0,
                'development_evidence': [], 'source_references': [],
            }))
            now = datetime.now(timezone.utc)
            api = FakeKaggleApi(
                daily_limit=5,
                is_kernels=False,
                subs=[SimpleNamespace(ref=str(i), date=now, status='SubmissionStatus.COMPLETE') for i in range(4)],
            )
            quota = {'status': 'ready', 'competition': 'csv-comp', 'max_mid': 2,
                     'reserve_final': 1, 'is_kernels_only': False}
            for _ in range(2):
                fb = mid_publisher.step_once(run_dir, {'enabled': True, 'competition': 'csv-comp'},
                                             {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb['items'][0]['phase'], 'failed')
            self.assertIn('reserving final', fb['items'][0]['error'])

    def test_kernels_only_pipeline_and_precheck_failure_does_not_burn_quota(self):
        with tempfile.TemporaryDirectory() as d:
            run_dir = Path(d) / 'run'
            ws = Path(d) / 'ws'
            bundle = ws / 'bundle'
            (bundle / 'weights').mkdir(parents=True)
            (bundle / 'weights/model.bin').write_bytes(b'weights')
            (bundle / 'infer.py').write_text("from pathlib import Path\nPath('submission.csv').write_text('id,y\\n1,0.2\\n')\n")
            (bundle / 'kernel-metadata.json').write_text(json.dumps({
                'code_file': 'infer.py', 'language': 'python', 'kernel_type': 'script',
                'enable_gpu': True, 'machine_shape': 'NvidiaTeslaT4', 'enable_internet': True,
            }))
            # Broken first request should fail precheck without eating the 1 MID slot.
            (ws / 'control/mid-requests').mkdir(parents=True)
            (ws / 'control/mid-requests/bad.json').write_text(json.dumps({
                'candidate': 'bad', 'bundle_dir': 'bundle', 'submission_csv': 'missing.csv',
                'replay_argv': [], 'replay_gpu_mib': 0, 'development_evidence': [], 'source_references': [],
            }))
            api = FakeKaggleApi(daily_limit=2, is_kernels=True)
            quota = {'status': 'ready', 'competition': 'code-comp', 'max_mid': 1,
                     'reserve_final': 1, 'is_kernels_only': True}
            settings = {'enabled': True, 'competition': 'code-comp', 'prefix': 'coderun'}
            fb = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb['items'][0]['phase'], 'failed')
            self.assertEqual(fb['remaining_mid'], 1)

            (ws / 'control/mid-requests/good.json').write_text(json.dumps({
                'candidate': 'good', 'bundle_dir': 'bundle', 'submission_csv': 'bundle/submission.csv',
                'replay_argv': [sys.executable, 'infer.py'], 'replay_gpu_mib': 0,
                'development_evidence': [], 'source_references': [],
            }))
            for _ in range(7):
                fb = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            good = next(r for r in fb['items'] if r['candidate'] == 'good')
            self.assertEqual(good['phase'], 'scored')
            self.assertEqual(good['public_score'], 0.498)
            pushed_meta = next(iter(api.pushed_kernels.values()))
            self.assertFalse(pushed_meta['enable_internet'])
            self.assertTrue(pushed_meta['is_private'])
            self.assertEqual(pushed_meta['competition_sources'], ['code-comp'])
            self.assertIn(good['dataset'], pushed_meta['dataset_sources'])

    def test_preflight_validates_mid_submissions_config(self):
        from rsi_ml import preflight
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ('p', 'm', 'start'):
                (root / name).mkdir()
            py = root / 'py'
            py.write_text('#!/bin/sh\nexit 0\n')
            py.chmod(0o755)
            cfg = {
                'schema_version': 1, 'condition': 'D', 'backend': 'native', 'max_executors': 1,
                'budget': {'deadline_epoch': 4000000000.0, 'model_requests': None, 'request_bytes': None,
                           'max_output_tokens': 4096, 'gpu_seconds': 0},
                'inputs': {'p_path': str(root / 'p'), 'm_path': str(root / 'm')},
                'task': {'rules': ['r'], 'metrics': {'primary': 'm'}, 'startpoint': str(root / 'start')},
                'native': {'host_source': str(preflight.ROOT), 'python': str(py), 'claude': str(py), 'readonly_paths': []},
                'mcp': {'binding': {'competition': 'comp'}},
                'mid_submissions': {'enabled': True, 'mode': 'dynamic', 'reserve_final': 0},
            }
            cfg_path = root / 'cfg.json'
            cfg_path.write_text(json.dumps(cfg))
            rep = preflight.check(cfg_path, root)
            self.assertIn('mid_submissions', rep['blockers'])
            cfg['mid_submissions']['reserve_final'] = 1
            cfg_path.write_text(json.dumps(cfg))
            rep_ok = preflight.check(cfg_path, root)
            self.assertNotIn('mid_submissions', rep_ok['blockers'])

    def test_resolve_owned_accepts_run_candidates_and_rejects_outside_paths(self):
        with tempfile.TemporaryDirectory() as d:
            run_dir = Path(d) / 'run'
            ws = run_dir / 'tasks' / 't1' / 'workspace'
            ws.mkdir(parents=True)
            frozen_sub = run_dir / 'candidates' / 't1-0' / 'submission.csv'
            frozen_sub.parent.mkdir(parents=True)
            frozen_sub.write_text('id,y\n1,0.5\n')
            outside = Path(d) / 'outside.csv'
            outside.write_text('id,y\n1,0.5\n')
            with self.assertRaises(ValueError):
                mid_publisher._resolve_owned(ws, str(outside), run_dir=run_dir)
            (ws / 'MID.json').write_text(json.dumps({
                'candidate': 'frozen-cand', 'bundle_dir': '', 'submission_csv': str(frozen_sub),
                'replay_argv': [], 'replay_gpu_mib': 0, 'development_evidence': [], 'source_references': [],
            }))
            api = FakeKaggleApi(daily_limit=5, is_kernels=False)
            quota = {'status': 'ready', 'competition': 'csv-comp', 'max_mid': 1,
                     'reserve_final': 1, 'is_kernels_only': False}
            for _ in range(3):
                fb = mid_publisher.step_once(run_dir, {'enabled': True, 'competition': 'csv-comp'},
                                             {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb['items'][0]['phase'], 'scored')
            self.assertEqual(fb['items'][0]['public_score'], 0.612)

    def test_transient_submit_reset_retries_without_burning_quota(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {'RSI_MID_NET_RETRY_DELAYS': '0.01,0.01'}):
            run_dir = Path(d) / 'run'
            ws = run_dir / 'tasks' / 't1' / 'workspace'
            ws.mkdir(parents=True)
            (ws / 'sub.csv').write_text('id,y\n1,0.5\n')
            (ws / 'MID.json').write_text(json.dumps({
                'candidate': 'reset-retry', 'bundle_dir': '', 'submission_csv': 'sub.csv',
                'replay_argv': [], 'replay_gpu_mib': 0, 'development_evidence': [], 'source_references': [],
            }))

            class FlakySubmitApi(FakeKaggleApi):
                def __init__(self):
                    super().__init__(daily_limit=5, is_kernels=False)
                    self.submit_attempts = 0

                def competition_submit(self, file_name, message, competition, quiet=True):
                    self.submit_attempts += 1
                    if self.submit_attempts == 1:
                        raise ConnectionResetError(104, 'Connection reset by peer')
                    return super().competition_submit(file_name, message, competition, quiet=quiet)

            api = FlakySubmitApi()
            quota = {'status': 'ready', 'competition': 'csv-comp', 'max_mid': 1,
                     'reserve_final': 1, 'is_kernels_only': False}
            settings = {'enabled': True, 'competition': 'csv-comp', 'prefix': 'retryrun'}
            mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            fb_after_reset = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb_after_reset['items'][0]['phase'], 'submit_pending')
            self.assertFalse(fb_after_reset['items'][0]['quota_consumed'])
            # While still in submit_pending retry, the slot remains reserved against parallel requests.
            self.assertEqual(fb_after_reset['used_mid'], 1)
            self.assertEqual(fb_after_reset['remaining_mid'], 0)

            fb_submit_ok = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb_submit_ok['items'][0]['phase'], 'score_wait')
            self.assertTrue(fb_submit_ok['items'][0]['quota_consumed'])
            fb_scored = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb_scored['items'][0]['phase'], 'scored')
            self.assertEqual(fb_scored['items'][0]['public_score'], 0.612)
            self.assertEqual(api.submit_attempts, 2)

            # When all network retries are exhausted, failure does NOT falsely burn MID quota.
            run_dir_2 = Path(d) / 'run2'
            ws2 = run_dir_2 / 'tasks' / 't1' / 'workspace'
            ws2.mkdir(parents=True)
            (ws2 / 'sub.csv').write_text('id,y\n1,0.5\n')
            (ws2 / 'MID.json').write_text(json.dumps({
                'candidate': 'reset-exhaust', 'bundle_dir': '', 'submission_csv': 'sub.csv',
                'replay_argv': [], 'replay_gpu_mib': 0, 'development_evidence': [], 'source_references': [],
            }))

            class AlwaysResetApi(FakeKaggleApi):
                def competition_submit(self, file_name, message, competition, quiet=True):
                    raise ConnectionResetError(104, 'Connection reset by peer')

            settings2 = {'enabled': True, 'competition': 'csv-comp', 'prefix': 'retryexhaust', 'max_submit_net_retries': 1}
            api2 = AlwaysResetApi(daily_limit=5, is_kernels=False)
            mid_publisher.step_once(run_dir_2, settings2, {'t1': str(ws2)}, api=api2, quota=quota)
            mid_publisher.step_once(run_dir_2, settings2, {'t1': str(ws2)}, api=api2, quota=quota)
            fb_exhausted = mid_publisher.step_once(run_dir_2, settings2, {'t1': str(ws2)}, api=api2, quota=quota)
            self.assertEqual(fb_exhausted['items'][0]['phase'], 'failed')
            self.assertFalse(fb_exhausted['items'][0]['quota_consumed'])
            self.assertEqual(fb_exhausted['used_mid'], 0)
            self.assertEqual(fb_exhausted['remaining_mid'], 1)

    def test_transient_eof_after_remote_accept_reconciles_without_duplicate_submit(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {'RSI_MID_NET_RETRY_DELAYS': '0.01,0.01'}):
            run_dir = Path(d) / 'run'
            ws = run_dir / 'tasks' / 't1' / 'workspace'
            ws.mkdir(parents=True)
            (ws / 'sub.csv').write_text('id,y\n1,0.5\n')
            (ws / 'MID.json').write_text(json.dumps({
                'candidate': 'eof-reconcile', 'bundle_dir': '', 'submission_csv': 'sub.csv',
                'replay_argv': [], 'replay_gpu_mib': 0, 'development_evidence': [], 'source_references': [],
            }))

            class EofAfterAcceptApi(FakeKaggleApi):
                def __init__(self):
                    super().__init__(daily_limit=5, is_kernels=False)
                    self.submit_attempts = 0

                def competition_submit(self, file_name, message, competition, quiet=True):
                    self.submit_attempts += 1
                    super().competition_submit(file_name, message, competition, quiet=quiet)
                    raise ssl.SSLEOFError('EOF occurred in violation of protocol')

            api = EofAfterAcceptApi()
            quota = {'status': 'ready', 'competition': 'csv-comp', 'max_mid': 1,
                     'reserve_final': 1, 'is_kernels_only': False}
            settings = {'enabled': True, 'competition': 'csv-comp', 'prefix': 'reconcilerun'}
            mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            fb_wait = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb_wait['items'][0]['phase'], 'score_wait')
            self.assertTrue(fb_wait['items'][0]['quota_consumed'])
            self.assertEqual(fb_wait['items'][0]['submission_ref'], '9001')
            self.assertEqual(api.submit_attempts, 1)
            fb_scored = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb_scored['items'][0]['phase'], 'scored')
            self.assertEqual(api.submit_attempts, 1)

    def test_transient_error_in_score_wait_preserves_phase(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {'RSI_MID_NET_RETRY_DELAYS': '0.01'}):
            run_dir = Path(d) / 'run'
            ws = run_dir / 'tasks' / 't1' / 'workspace'
            ws.mkdir(parents=True)
            (ws / 'sub.csv').write_text('id,y\n1,0.5\n')
            (ws / 'MID.json').write_text(json.dumps({
                'candidate': 'wait-blip', 'bundle_dir': '', 'submission_csv': 'sub.csv',
                'replay_argv': [], 'replay_gpu_mib': 0, 'development_evidence': [], 'source_references': [],
            }))

            class BlipOnWaitApi(FakeKaggleApi):
                def __init__(self):
                    super().__init__(daily_limit=5, is_kernels=False)
                    self.blip_once = False

                def competition_submissions(self, competition, page_size=20):
                    if self.subs and not self.blip_once:
                        self.blip_once = True
                        raise ConnectionResetError(104, 'Connection reset by peer')
                    if self.blip_once and page_size == 50 and len(self.calls) < 10:
                        pass
                    return super().competition_submissions(competition, page_size=page_size)

            api = BlipOnWaitApi()
            quota = {'status': 'ready', 'competition': 'csv-comp', 'max_mid': 1,
                     'reserve_final': 1, 'is_kernels_only': False}
            settings = {'enabled': True, 'competition': 'csv-comp', 'prefix': 'waitrun'}
            mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            # Simulate persistent poll failure spanning both attempts of one _retry_net call:
            with patch.object(api, 'competition_submissions', side_effect=ConnectionResetError(104, 'Connection reset by peer')):
                fb_blip = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb_blip['items'][0]['phase'], 'score_wait')
            fb_ok = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb_ok['items'][0]['phase'], 'scored')
            self.assertEqual(fb_ok['items'][0]['public_score'], 0.612)

    def test_mid_delivery_validation_resolves_paired_development_candidate(self):
        with tempfile.TemporaryDirectory() as d:
            run_dir = Path(d) / 'run'
            ws = run_dir / 'tasks' / 't1' / 'workspace'
            ws.mkdir(parents=True)
            cand_dir = run_dir / 'candidates' / 't1-1'
            cand_dir.mkdir(parents=True)
            sub_csv = cand_dir / 'submission.csv'
            dev_csv = cand_dir / 'dev_oof.csv'
            sub_csv.write_text('id,y\ntest1,0.5\n')
            dev_csv.write_text('id,y\ntrain1,0.4\n')
            (run_dir / 'STATE.json').write_text(json.dumps({
                'candidates': [{
                    'id': 't1:1',
                    'task_id': 't1',
                    'return': {'candidate': {'path': str(dev_csv), 'delivery_path': str(sub_csv)}},
                }]
            }))
            req_dir = run_dir / 'control' / 'mid-director-requests'
            req_dir.mkdir(parents=True)
            (req_dir / 't1-1.json').write_text(json.dumps({
                'task_id': 't1', 'workspace': str(ws), 'candidate': 't1-1',
                'submission_csv': str(sub_csv), 'bundle_dir': '',
                'replay_argv': [], 'replay_gpu_mib': 0, 'development_evidence': [], 'source_references': [],
            }))
            validator = Path(d) / 'val.py'
            validator.write_text(
                'import json, pathlib, sys\n'
                'cand = pathlib.Path(sys.argv[1]).read_text()\n'
                'dev = pathlib.Path(sys.argv[2]).read_text()\n'
                'out = pathlib.Path(sys.argv[3])\n'
                'ok = ("test1" in cand) and ("train1" in dev)\n'
                'out.write_text(json.dumps({"valid": ok, "delivery_valid": 1 if ok else 0}))\n'
                'raise SystemExit(0 if ok else 1)\n'
            )
            api = FakeKaggleApi(daily_limit=5, is_kernels=False)
            quota = {'status': 'ready', 'competition': 'csv-comp', 'max_mid': 2,
                     'reserve_final': 1, 'is_kernels_only': False}
            settings = {
                'enabled': True, 'competition': 'csv-comp', 'prefix': 'devpair',
                'delivery_validation': {
                    'metric': 'delivery_valid', 'mode': 'max',
                    'command': [sys.executable, str(validator), '{candidate}', '{development_candidate}', '{output}'],
                    'timeout_seconds': 30,
                },
            }
            fb = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb['items'][0]['phase'], 'submit_pending')
            fb2 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb2['items'][0]['phase'], 'score_wait')
            fb3 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb3['items'][0]['phase'], 'scored')

    def test_pool_probe_transient_network_error_stays_queued_instead_of_rejected_quota(self):
        with tempfile.TemporaryDirectory() as d:
            run_dir = Path(d) / 'run'
            ws = run_dir / 'tasks' / 't1' / 'workspace'
            ws.mkdir(parents=True)
            sub_csv = ws / 'submission.csv'
            sub_csv.write_text('id,y\n1,0.5\n')
            req_dir = run_dir / 'control' / 'mid-director-requests'
            req_dir.mkdir(parents=True)
            (req_dir / 't1-1.json').write_text(json.dumps({
                'task_id': 't1', 'workspace': str(ws), 'candidate': 't1-1',
                'submission_csv': str(sub_csv), 'bundle_dir': '',
                'replay_argv': [], 'replay_gpu_mib': 0, 'development_evidence': [], 'source_references': [],
            }))
            api = FakeKaggleApi(daily_limit=5, is_kernels=False)
            pool_file = Path(d) / 'pool.json'
            pool_file.write_text(json.dumps({
                'accounts': [{'name': 'acc1', 'owner': 'owner1', 'reserve_final': 0}]
            }))
            fail_flag = {'on': True}

            def flaky_factory(acc):
                if fail_flag['on']:
                    raise ConnectionResetError(104, 'Connection reset by peer')
                return api

            quota = {'status': 'ready', 'competition': 'csv-comp', 'max_mid': 2,
                     'reserve_final': 1, 'is_kernels_only': False, 'pool_mode': True}
            settings = {'enabled': True, 'competition': 'csv-comp', 'prefix': 'proberetry',
                        'account_pool_file': str(pool_file)}
            # Tick 1: transient proxy blip spanning all _retry_net attempts -> MUST stay queued, NOT rejected_quota!
            fb1 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, quota=quota, api_factory=flaky_factory)
            self.assertEqual(fb1['items'][0]['phase'], 'queued')
            # Tick 2: network recovers -> claims account and advances to submit_pending!
            fail_flag['on'] = False
            fb2 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, quota=quota, api_factory=flaky_factory)
            self.assertEqual(fb2['items'][0]['phase'], 'submit_pending')
            self.assertEqual(fb2['items'][0]['account_name'], 'acc1')

    def test_dataset_wait_transient_403_propagation_retries_then_succeeds(self):
        with tempfile.TemporaryDirectory() as d:
            run_dir = Path(d) / 'run'
            ws = run_dir / 'tasks' / 't1' / 'workspace'
            bundle = ws / 'bundle'
            bundle.mkdir(parents=True)
            (bundle / 'run.py').write_text('print("ok")\n')
            (bundle / 'weights.bin').write_bytes(b'abc123')
            (bundle / 'kernel-metadata.json').write_text(json.dumps({
                'id': 'owner/test-k', 'title': 'test-k', 'code_file': 'run.py',
                'language': 'python', 'kernel_type': 'script', 'is_private': True,
                'enable_gpu': False, 'enable_internet': False,
                'competition_sources': ['typec-comp'], 'dataset_sources': [], 'kernel_sources': [],
            }))
            req_dir = run_dir / 'control' / 'mid-director-requests'
            req_dir.mkdir(parents=True)
            (req_dir / 't1-1.json').write_text(json.dumps({
                'task_id': 't1', 'workspace': str(ws), 'candidate': 't1-1',
                'submission_csv': '', 'bundle_dir': str(bundle),
                'replay_argv': [], 'replay_gpu_mib': 0, 'development_evidence': [], 'source_references': [],
            }))

            class Prop403Api(FakeKaggleApi):
                def __init__(self):
                    super().__init__(daily_limit=5, is_kernels=True)
                    self.ds_checks = 0

                def dataset_status(self, dataset):
                    self.ds_checks += 1
                    if self.ds_checks <= 2:
                        raise RuntimeError(
                            "403 Client Error: Forbidden for url: https://api.kaggle.com/v1/datasets.DatasetApiService/GetDatasetStatus | "
                            'body={"error":{"code":403,"message":"Permission \'datasets.get\' was denied","status":"PERMISSION_DENIED"}}'
                        )
                    return 'ready'

            api = Prop403Api()
            quota = {'status': 'ready', 'competition': 'typec-comp', 'max_mid': 2,
                     'reserve_final': 1, 'is_kernels_only': True}
            settings = {'enabled': True, 'competition': 'typec-comp', 'prefix': 'envedatest',
                        'is_kernels_only': True, 'owner': 'owner'}
            # Tick 1: local check -> dataset_push
            fb1 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb1['items'][0]['phase'], 'dataset_push')
            # Tick 2: dataset_push -> dataset_wait
            fb2 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb2['items'][0]['phase'], 'dataset_wait')
            # Tick 3 & 4: transient 403 datasets.get -> stays in dataset_wait (NOT failed!)
            fb3 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb3['items'][0]['phase'], 'dataset_wait')
            fb4 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb4['items'][0]['phase'], 'dataset_wait')
            # Tick 5: ACL propagated -> returns 'ready' -> advances to kernel_push!
            fb5 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb5['items'][0]['phase'], 'kernel_push')

    def test_submit_pending_pre_submit_connection_reset_retries_cleanly(self):
        with tempfile.TemporaryDirectory() as d:
            run_dir = Path(d) / 'run'
            ws = run_dir / 'tasks' / 't1' / 'workspace'
            ws.mkdir(parents=True)
            sub_csv = ws / 'submission.csv'
            sub_csv.write_text('id,y\n1,0.5\n')
            req_dir = run_dir / 'control' / 'mid-director-requests'
            req_dir.mkdir(parents=True)
            (req_dir / 't1-1.json').write_text(json.dumps({
                'task_id': 't1', 'workspace': str(ws), 'candidate': 't1-1',
                'submission_csv': str(sub_csv), 'bundle_dir': '',
                'replay_argv': [], 'replay_gpu_mib': 0, 'development_evidence': [], 'source_references': [],
            }))
            api = FakeKaggleApi(daily_limit=5, is_kernels=False)
            quota = {'status': 'ready', 'competition': 'csv-comp', 'max_mid': 2,
                     'reserve_final': 1, 'is_kernels_only': False}
            settings = {'enabled': True, 'competition': 'csv-comp', 'prefix': 'netreset'}
            fb1 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb1['items'][0]['phase'], 'submit_pending')
            # Simulate ConnectionResetError during pre-submit quota check (before competition_submit is called)
            with patch.object(mid_publisher, '_live_remaining_before_submit',
                              side_effect=ConnectionResetError(104, 'Connection reset by peer')):
                fb2 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb2['items'][0]['phase'], 'submit_pending')
            # Next tick succeeds cleanly
            fb3 = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api=api, quota=quota)
            self.assertEqual(fb3['items'][0]['phase'], 'score_wait')


if __name__ == '__main__':
    unittest.main()
