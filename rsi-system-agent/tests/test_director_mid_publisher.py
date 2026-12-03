"""Controller integration tests for dynamic max_mid and async Host MID polling."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import test_director_regressions as fixtures
from rsi_agent.bridge import read_json, write_json
from rsi_agent.director import Controller

def _detect_host_source():
    candidates = [
        os.environ.get('RSI_TEST_HOST_SOURCE', ''),
        str(Path(__file__).resolve().parents[1] / 'research-host'),
        str(Path(__file__).resolve().parents[2].parent / 'host/research-host'),
    ]
    for cand in candidates:
        if cand and (Path(cand) / 'rsi-host').is_file():
            return cand
    return ''


HOST = _detect_host_source()


class DirectorMidPublisherTests(unittest.TestCase):
    def _mid_fixture(self, daily_limit=5, is_kernels_only=False):
        owner = fixtures.DirectorRegressionTests('test_director_prompt_projects_large_records_but_preserves_full_live_evidence')
        self.addCleanup(owner.doCleanups)
        f, c = owner.fixture()
        c.config['native'] = {
            **c.config.get('native', {}),
            'host_source': HOST,
            'host_python': sys.executable,
            'python': sys.executable,
        }
        c.config['mid_submissions'] = {
            'enabled': True,
            'mode': 'fixed',
            'competition': 'synthetic-comp',
            'daily_limit': daily_limit,
            'is_kernels_only': is_kernels_only,
            'poll_interval_seconds': 0.1,
        }
        write_json(c.root / 'CONFIG.json', c.config)
        c.state.pop('mid_quota', None)
        c._ensure_mid_quota()
        return f, c

    def test_dynamic_quota_flows_to_job_json_and_director_context(self):
        _, c_five = self._mid_fixture(daily_limit=5, is_kernels_only=True)
        self.assertEqual(c_five.mid_max_slots(), 2)
        c_five.dispatch({
            'id': 't1', 'question': 'q', 'hypothesis': 'h',
            'startpoint': str(c_five.root / 'inputs/startpoint'),
            'metrics': c_five.config['task']['metrics'], 'rules': [],
            'budget': {'seconds': 100}, 'return_conditions': [], 'boundaries': [],
        })
        # Prevent start() from spawning a simulation turn that finishes immediately; only inspect JOB.json staging.
        from unittest.mock import patch
        with patch.object(c_five, 'start'):
            c_five.start_pending()
        ws = Path(c_five.state['tasks']['t1']['workspace'])
        self.assertEqual(read_json(ws / 'control/JOB.json')['max_mid'], 2)
        live = read_json(c_five.root / 'live/STATE.json')
        self.assertEqual(live['mid_submissions']['max_mid'], 2)

        _, c_one = self._mid_fixture(daily_limit=1, is_kernels_only=True)
        self.assertEqual(c_one.mid_max_slots(), 0)

    def test_director_mid_submit_queues_and_terminal_feedback_bumps_revision(self):
        f, c = self._mid_fixture(daily_limit=5, is_kernels_only=False)
        e, ws = owner_entry = (None, None)
        f.root = c.root
        c.state['tasks']['t1'] = {
            'task': {'id': 't1', 'budget': {'seconds': 100}},
            'status': 'completed',
            'workspace': str(c.root / 'tasks/t1'),
        }
        ws = Path(c.state['tasks']['t1']['workspace'])
        ws.mkdir(parents=True)
        (ws / 'sub.csv').write_text('id,y\n1,0.5\n')
        c.apply_decision({
            'id': 'd-mid', 'action': 'wait', 'based_on_revision': c.state['revision'],
            'reason': 'Trigger calibration mid submission', 'evidence_refs': [],
            'mid_submit': {'task_id': 't1', 'candidate': 'mid01', 'submission_csv': 'sub.csv'},
        })
        req_file = c.root / 'control/mid-director-requests/mid01.json'
        self.assertTrue(req_file.is_file())
        self.assertEqual(read_json(req_file)['candidate'], 'mid01')

        class DummyDone:
            def poll(self):
                return 0

        rev_before = c.state['revision']
        write_json(c.root / 'live/MID_FEEDBACK.json', {
            'max_mid': 2, 'used_mid': 1, 'remaining_mid': 1,
            'items': [{'task_id': 't1', 'candidate': 'mid01', 'phase': 'scored', 'public_score': 0.777}],
        })
        c.mid_process = DummyDone()
        c.poll_mid_publisher()
        self.assertEqual(c.state['revision'], rev_before + 1)
        self.assertIn('t1::mid01', c.state['mid_seen_terminal'])
        c.poll_mid_publisher()  # Duplicate terminal feedback does not re-bump revision.
        self.assertEqual(c.state['revision'], rev_before + 1)

    def test_real_rsi_host_mid_step_subprocess_updates_feedback_and_bumps_revision(self):
        if not HOST or not (Path(HOST) / 'rsi-host').is_file():
            self.skipTest('Set RSI_TEST_HOST_SOURCE for real rsi-host mid-step subprocess integration check')
        f, c = self._mid_fixture(daily_limit=5, is_kernels_only=True)
        ws = c.root / 'tasks/t1'
        ws.mkdir(parents=True)
        c.state['tasks']['t1'] = {'task': {'id': 't1', 'budget': {'seconds': 100}}, 'status': 'running', 'workspace': str(ws)}
        write_json(ws / 'MID.json', {
            'candidate': 'precheck-fail', 'bundle_dir': 'bundle', 'submission_csv': 'missing.csv',
            'replay_argv': [], 'replay_gpu_mib': 0, 'development_evidence': [], 'source_references': [],
        })
        rev_before = c.state['revision']
        c.poll_mid_publisher()
        self.assertIsNotNone(c.mid_process)
        c.mid_process.wait(timeout=15)
        c.poll_mid_publisher()
        self.assertIsNone(c.mid_process)
        self.assertEqual(c.state['revision'], rev_before + 1)
        fb = read_json(ws / 'MID_FEEDBACK.json')
        self.assertEqual(fb['items'][0]['phase'], 'failed')
        self.assertEqual(fb['used_mid'], 0)
        self.assertEqual(fb['remaining_mid'], 2)

    def test_queue_director_mid_normalizes_colon_dict_and_run_candidates_path(self):
        f, c = self._mid_fixture(daily_limit=5, is_kernels_only=False)
        ws = c.root / 'tasks/t1/workspace'
        ws.mkdir(parents=True)
        (ws / 'sub.csv').write_text('id,y\n1,0.5\n')
        cand_dir_1 = c.root / 'candidates/t-phys-gbdt-001-1'
        cand_dir_1.mkdir(parents=True)
        (cand_dir_1 / 'submission.csv').write_text('id,y\n1,0.6\n')
        cand_dir_2 = c.root / 'candidates/lineB-1'
        cand_dir_2.mkdir(parents=True)
        (cand_dir_2 / 'submission.csv').write_text('id,y\n1,0.7\n')

        c.state['tasks']['t-phys-gbdt-001'] = {
            'task': {'id': 't-phys-gbdt-001', 'budget': {'seconds': 100}},
            'status': 'completed',
            'workspace': str(ws),
        }

        # 1) Colon in candidate ID + path inside run/candidates/
        c.apply_decision({
            'id': 'd-colon', 'action': 'wait', 'based_on_revision': c.state['revision'],
            'reason': 'Stage colon candidate inside run/candidates', 'evidence_refs': [],
            'mid_submit': {
                'task_id': 't-phys-gbdt-001',
                'candidate': 't-phys-gbdt-001:1',
                'submission_csv': str(cand_dir_1 / 'submission.csv'),
            },
        })
        req_colon = read_json(c.root / 'control/mid-director-requests/t-phys-gbdt-001-1.json')
        self.assertEqual(req_colon['candidate'], 't-phys-gbdt-001-1')
        self.assertEqual(req_colon['submission_csv'], str((cand_dir_1 / 'submission.csv').resolve()))

        # 2) Structured candidate dict (as in DECISION.finish)
        c.apply_decision({
            'id': 'd-dict', 'action': 'wait', 'based_on_revision': c.state['revision'],
            'reason': 'Stage structured dict candidate', 'evidence_refs': [],
            'mid_submit': {
                'task_id': 't-phys-gbdt-001',
                'candidate': {'id': 'B-hub:1', 'delivery_path': str(cand_dir_2 / 'submission.csv')},
            },
        })
        req_dict = read_json(c.root / 'control/mid-director-requests/B-hub-1.json')
        self.assertEqual(req_dict['candidate'], 'B-hub-1')
        self.assertEqual(req_dict['submission_csv'], str((cand_dir_2 / 'submission.csv').resolve()))

        # 3) Direct path passed in candidate field
        c.apply_decision({
            'id': 'd-path', 'action': 'wait', 'based_on_revision': c.state['revision'],
            'reason': 'Stage path passed as candidate string', 'evidence_refs': [],
            'mid_submit': {
                'task_id': 't-phys-gbdt-001',
                'candidate': str(ws / 'sub.csv'),
            },
        })
        self.assertTrue((c.root / 'control/mid-director-requests/sub.json').is_file())

    def test_queue_director_mid_omitted_csv_prefers_delivery_over_dev_oof(self):
        f, c = self._mid_fixture(daily_limit=5, is_kernels_only=False)
        ws = c.root / 'tasks/t1/workspace'
        (ws / 'candidate').mkdir(parents=True)
        oof_path = ws / 'candidate/dev_oof.csv'
        sub_path = ws / 'candidate/submission.csv'
        oof_path.write_text('id,oof\n1,0.1\n')
        sub_path.write_text('id,y\n1,0.9\n')
        frozen_dir = c.root / 'candidates/t1-0'
        frozen_dir.mkdir(parents=True)
        frozen_sub = frozen_dir / 'submission.csv'
        frozen_sub.write_text('id,y\n1,0.9\n')

        c.state['tasks']['t1'] = {
            'task': {'id': 't1', 'budget': {'seconds': 100}},
            'status': 'completed',
            'workspace': str(ws),
            'return': {
                'status': 'completed',
                'artifacts': ['candidate/dev_oof.csv', 'candidate/submission.csv'],
                'candidate': {'path': str(oof_path), 'delivery_path': str(frozen_sub)},
                'delivery_validation': {'valid': True, 'candidate': str(frozen_sub)},
            },
        }
        c.apply_decision({
            'id': 'd-auto', 'action': 'wait', 'based_on_revision': c.state['revision'],
            'reason': 'Omit submission_csv and rely on delivery validation', 'evidence_refs': [],
            'mid_submit': {'task_id': 't1', 'candidate': 't1:0'},
        })
        req = read_json(c.root / 'control/mid-director-requests/t1-0.json')
        self.assertEqual(req['submission_csv'], str(frozen_sub.resolve()))

        # If only dev_oof.csv exists (no test submission), omitting submission_csv must fail rather than submit OOF.
        c.state['tasks']['t2'] = {
            'task': {'id': 't2', 'budget': {'seconds': 100}},
            'status': 'completed',
            'workspace': str(ws),
            'return': {
                'status': 'completed',
                'artifacts': ['candidate/dev_oof.csv'],
                'candidate': {'path': str(oof_path)},
            },
        }
        with self.assertRaises(ValueError):
            c.queue_director_mid({'task_id': 't2', 'candidate': 't2:0'})

    def test_startup_quota_unavailable_retries_after_cooldown(self):
        f, c = self._mid_fixture(daily_limit=5, is_kernels_only=False)
        c.config['mid_submissions'] = {
            'enabled': True, 'mode': 'fixed', 'competition': 'synthetic-comp',
            'daily_limit': 5, 'is_kernels_only': False, 'quota_retry_seconds': 60,
        }
        c.state['mid_quota'] = {
            'status': 'quota_unavailable', 'max_mid': 0,
            'source': 'live_kaggle_api_error', 'checked_epoch': 0,
        }
        c.save()
        self.assertEqual(c.mid_max_slots(), 0)
        rev_before = c.state['revision']
        c.poll_mid_publisher()
        self.assertEqual(c.state['mid_quota']['status'], 'ready')
        self.assertEqual(c.mid_max_slots(), 1)
        self.assertEqual(c.state['revision'], rev_before + 1)
        self.assertTrue((c.root / 'live/MID_FEEDBACK.json').is_file())

    def test_type_c_bundle_dir_clears_dev_script_passed_in_submission_csv(self):
        f, c = self._mid_fixture(daily_limit=5, is_kernels_only=True)
        ws = c.root / 'tasks/t1-port-ctrl-y/workspace'
        bundle_dir = ws / 'delivery/kaggle_bundle'
        bundle_dir.mkdir(parents=True)
        (bundle_dir / 'kernel-metadata.json').write_text('{"id": "u/k"}\n')
        cand_dir = c.root / 'candidates/t1-port-ctrl-y-1'
        cand_dir.mkdir(parents=True)
        policy_py = cand_dir / 'submission_policy.py'
        policy_py.write_text('def act(obs): return 0\n')
        c.state['tasks']['t1-port-ctrl-y'] = {
            'task': {'id': 't1-port-ctrl-y', 'budget': {'seconds': 100}},
            'status': 'completed',
            'workspace': str(ws),
            'return': {
                'status': 'completed',
                'candidate': {'path': str(policy_py), 'delivery_path': str(bundle_dir)},
                'delivery_validation': {'valid': True, 'candidate': str(bundle_dir)},
            },
        }
        c.apply_decision({
            'id': 'd-typec-bundle', 'action': 'wait', 'based_on_revision': c.state['revision'],
            'reason': 'Stage Type C bundle_dir even when submission_csv holds dev policy script',
            'evidence_refs': [],
            'mid_submit': {
                'task_id': 't1-port-ctrl-y',
                'candidate': 't1-port-ctrl-y:1',
                'submission_csv': str(policy_py),
                'bundle_dir': str(bundle_dir),
            },
        })
        req = read_json(c.root / 'control/mid-director-requests/t1-port-ctrl-y-1.json')
        self.assertEqual(req['bundle_dir'], str(bundle_dir.resolve()))
        self.assertEqual(req['submission_csv'], '')
        self.assertEqual(req['development_candidate'], str(policy_py.resolve()))

    def test_type_c_bundle_dir_preserves_explicit_submission_csv_and_dev_oof(self):
        f, c = self._mid_fixture(daily_limit=5, is_kernels_only=True)
        ws = c.root / 'tasks/t2-csv-typec/workspace'
        bundle_dir = ws / 'delivery/kaggle_bundle'
        bundle_dir.mkdir(parents=True)
        (bundle_dir / 'kernel-metadata.json').write_text('{"id": "u/k"}\n')
        oof_csv = ws / 'dev_oof.csv'
        oof_csv.write_text('id,pred\n1,0.5\n')
        sub_csv = ws / 'submission.csv'
        sub_csv.write_text('id,y\n1,0.5\n')
        c.state['tasks']['t2-csv-typec'] = {
            'task': {'id': 't2-csv-typec', 'budget': {'seconds': 100}},
            'status': 'completed',
            'workspace': str(ws),
            'return': {
                'status': 'completed',
                'evaluation': {'config': {'metric': 'score', 'mode': 'max'}, 'results': {'score': 0.8}},
                'candidate': {'path': str(oof_csv), 'delivery_path': str(sub_csv)},
                'delivery_validation': {'valid': True, 'candidate': str(sub_csv)},
            },
        }
        c.state['candidates'].append({
            'id': 't2-csv-typec:1', 'task_id': 't2-csv-typec',
            'return': c.state['tasks']['t2-csv-typec']['return'],
        })
        c.apply_decision({
            'id': 'd-typec-csv', 'action': 'wait', 'based_on_revision': c.state['revision'],
            'reason': 'Keep explicit submission.csv and dev_oof.csv pairing on custom Type C validator',
            'evidence_refs': [],
            'mid_submit': {
                'task_id': 't2-csv-typec',
                'candidate': 't2-csv-typec:1',
                'submission_csv': str(sub_csv),
                'bundle_dir': str(bundle_dir),
            },
        })
        req = read_json(c.root / 'control/mid-director-requests/t2-csv-typec-1.json')
        self.assertEqual(req['bundle_dir'], str(bundle_dir.resolve()))
        self.assertEqual(req['submission_csv'], str(sub_csv.resolve()))
        self.assertEqual(req['development_candidate'], str(oof_csv.resolve()))

    def test_stalled_timeout_is_terminal_and_real_resume_projects_last_terminal_idempotently(self):
        _, c = self._mid_fixture(daily_limit=5, is_kernels_only=True)
        write_json(c.root / 'control/MID_LEDGER.json', {
            'schema_version': 1,
            'items': {
                't1::c1': {'task_id': 't1', 'candidate': 'c1', 'phase': 'stalled_timeout',
                           'submission_ref': '59279944', 'error': 'score_wait exceeded 5400s'},
            },
        })
        write_json(c.root / 'live/MID_FEEDBACK.json', {
            'max_mid': 2, 'used_mid': 1, 'remaining_mid': 1,
            'items': [{'task_id': 't1', 'candidate': 'c1', 'phase': 'stalled_timeout',
                       'submission_ref': '59279944', 'error': 'score_wait exceeded 5400s'}],
        })
        c.save()

        # P1-5: Real Controller(root, resume=True) with NO mid_process handle projects the final terminal item once!
        rev_before = c.state['revision']
        resumed1 = Controller(c.root, resume=True)
        from rsi_agent.plugins.mid_publisher import MidPublisherPlugin
        plugin1 = resumed1._mid_plugin() if hasattr(resumed1, '_mid_plugin') else next(p for p in getattr(resumed1, '_plugins', ()) if isinstance(p, MidPublisherPlugin))
        self.assertEqual(plugin1._has_pending_mid_work(resumed1), (False, False))
        resumed1.poll_mid_publisher()
        self.assertIsNone(resumed1.mid_process)
        self.assertEqual(resumed1.state['revision'], rev_before + 1)
        self.assertEqual(resumed1.state['mid_seen_terminal']['t1::c1']['phase'], 'stalled_timeout')

        # Second resume after STATE saved must be strictly idempotent (0 new events, 0 revision bump).
        resumed2 = Controller(c.root, resume=True)
        resumed2.poll_mid_publisher()
        self.assertIsNone(resumed2.mid_process)
        self.assertEqual(resumed2.state['revision'], rev_before + 1)

        # P1-6: Conflict request with acknowledged request_mtime_ns causes zero busy-loop!
        req_p = c.root / 'control/mid-director-requests/c2.json'
        write_json(req_p, {'task_id': 't1', 'candidate': 'c2', 'bundle_dir': 'b'})
        write_json(c.root / 'control/MID_LEDGER.json', {
            'schema_version': 1,
            'items': {
                't1::c2': {'task_id': 't1', 'candidate': 'c2', 'phase': 'failed',
                           'conflict_detected': True, 'request_mtime_ns': req_p.stat().st_mtime_ns},
            },
        })
        plugin2 = resumed2._mid_plugin() if hasattr(resumed2, '_mid_plugin') else next(p for p in getattr(resumed2, '_plugins', ()) if isinstance(p, MidPublisherPlugin))
        self.assertEqual(plugin2._has_pending_mid_work(resumed2), (False, False))

        # R2 P1-D: Host persisted scored terminal in MID_LEDGER.json before MID_FEEDBACK.json updated (stale score_wait) ->
        # real Controller(root, resume=True) projects scored (0.812) once and is idempotent on subsequent resume!
        write_json(c.root / 'control/MID_LEDGER.json', {
            'schema_version': 1,
            'items': {
                't1::c3': {'task_id': 't1', 'candidate': 'c3', 'phase': 'scored', 'public_score': 0.812, 'submission_ref': '59991111'},
            },
        })
        write_json(c.root / 'live/MID_FEEDBACK.json', {
            'max_mid': 2, 'used_mid': 1, 'remaining_mid': 1,
            'items': [{'task_id': 't1', 'candidate': 'c3', 'phase': 'score_wait', 'submission_ref': '59991111'}],
        })
        rev_p1d = resumed2.state['revision']
        resumed3 = Controller(c.root, resume=True)
        resumed3.poll_mid_publisher()
        self.assertEqual(resumed3.state['revision'], rev_p1d + 1)
        self.assertEqual(resumed3.state['mid_seen_terminal']['t1::c3']['phase'], 'scored')
        self.assertAlmostEqual(resumed3.state['mid_public_scores']['t1::c3'], 0.812)
        resumed4 = Controller(c.root, resume=True)
        resumed4.poll_mid_publisher()
        self.assertEqual(resumed4.state['revision'], rev_p1d + 1)

    def test_delivery_validation_requires_explicit_valid_true_fail_closed(self):
        _, c = self._mid_fixture(daily_limit=5, is_kernels_only=False)
        ws = c.root / 'tasks/t-dv/workspace'
        ws.mkdir(parents=True)
        sub_path = ws / 'sub.csv'
        sub_path.write_text('id,y\n1,0.5\n')
        c.state['tasks']['t-dv'] = {
            'task': {'id': 't-dv', 'budget': {'seconds': 100}},
            'status': 'completed',
            'workspace': str(ws),
            'return': {
                'status': 'completed',
                'artifacts': [],
                'delivery_validation': {'candidate': str(sub_path)},  # missing valid -> must NOT pass!
            },
        }
        with self.assertRaises(ValueError):
            c.queue_director_mid({'task_id': 't-dv', 'candidate': 't-dv:1'})

        c.state['tasks']['t-dv']['return']['delivery_validation']['valid'] = True
        c.queue_director_mid({'task_id': 't-dv', 'candidate': 't-dv:1'})
        req = read_json(c.root / 'control/mid-director-requests/t-dv-1.json')
        self.assertEqual(req['submission_csv'], str(sub_path.resolve()))


if __name__ == '__main__':
    unittest.main()
