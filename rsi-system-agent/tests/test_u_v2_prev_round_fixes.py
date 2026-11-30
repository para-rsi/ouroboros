"""Regression tests for Track A L1 Director fixes diagnosed by U v2 postmortem:
1. Relative startpoint path (`inputs/startpoint`) resolves against `self.root` (no Turn-0 decision.rejected).
2. Non-Type-C CSV competition unwraps directory delivery_path containing submission.csv (fixes F-16 UnicodeDecodeError).
3. `--resume` cleanly reopens `status='stopped'` before deadline & clears COST.json `closed_epoch` without touching L3 director_budget.py.
4. ORIENTATION.md capped <= 2048 bytes (fixes F-18) & BOARD.md replaces stale pending placeholder with verified dev score.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
import unittest
from unittest import mock

import test_director_regressions as fixtures
from rsi_agent import director


class UV2PrevRoundDirectorFixesTests(unittest.TestCase):
    def _make_controller(self):
        owner = fixtures.DirectorRegressionTests(
            'test_director_prompt_projects_large_records_but_preserves_full_live_evidence'
        )
        self.addCleanup(owner.doCleanups)
        return owner.fixture()

    def test_relative_startpoint_resolves_against_run_root(self):
        f, c = self._make_controller()
        c.apply_decision({
            'id': 'd-rel-sp', 'action': 'dispatch', 'based_on_revision': c.state['revision'],
            'reason': 'Dispatch using relative inputs/startpoint', 'evidence_refs': [],
            'tasks': [{
                'id': 't-rel-01',
                'question': 'Does relative startpoint dispatch cleanly?',
                'hypothesis': 'Relative inputs/startpoint resolves against run root',
                'startpoint': 'inputs/startpoint',
                'metrics': {'primary': 'score', 'direction': 'max'},
                'rules': ['keep leak-free'],
                'budget': {'seconds': 60},
                'return_conditions': ['return once verified'],
                'boundaries': ['stay inside workspace'],
            }],
        })
        self.assertIn('t-rel-01', c.state['tasks'])

    def test_non_kernels_competition_unwraps_csv_delivery_directory(self):
        f, c = self._make_controller()
        c.config['profile'] = 'competition'
        c.config['evaluation'] = {'metric': 'score', 'mode': 'max', 'command': ['python3', '-c', 'print(1)']}
        c.config['delivery_validation'] = {
            'metric': 'delivery_valid', 'mode': 'max',
            'command': ['python3', '-c', 'print(1)'],
        }
        c.config['mid_submissions'] = {'enabled': False, 'is_kernels_only': False, 'submission_filename': 'submission.csv'}
        fake_host = c.root.parent / 'fake_host'
        fake_host.mkdir(exist_ok=True)
        c.config['native'] = {**c.config.get('native', {}), 'host_source': str(fake_host)}

        ws = c.root / 'tasks/t1/workspace'
        deliv_dir = ws / 'delivery'
        deliv_dir.mkdir(parents=True)
        sub_csv = deliv_dir / 'submission.csv'
        sub_csv.write_text('id,x\n1,0.5\n', encoding='utf-8')
        (deliv_dir / 'submission_slice20.csv').write_text('id,x\n1,0.5\n', encoding='utf-8')
        dev_file = ws / 'pred.csv'
        dev_file.write_text('id,x\n1,0.5\n', encoding='utf-8')

        entry = {
            'workspace': str(ws),
            'deadline_epoch': time.time() + 300,
            'task': {'id': 't1', 'budget': {'seconds': 300}},
        }
        result = {
            'status': 'completed',
            'candidate': {'path': str(dev_file), 'delivery_path': str(deliv_dir)},
            'evaluation': {},
        }
        fake_proc = mock.MagicMock(pid=99999)
        with mock.patch.object(director.subprocess, 'Popen', return_value=fake_proc), \
             mock.patch('rsi_agent.director_evaluation.process_identity', return_value='fake'):
            c.start_evaluation('t1', entry, result)
        req = json.loads((Path(entry['evaluation']['folder']) / 'REQUEST.json').read_text(encoding='utf-8'))
        self.assertEqual(req['delivery_candidate'], str(sub_csv.resolve()))

    def test_resume_reopens_stopped_run_and_clears_cost_closed_epoch(self):
        f, c = self._make_controller()
        c.state['status'] = 'stopped'
        c.state['reason'] = 'User stop requested'
        c.state['ended_epoch'] = time.time() - 5
        c.state['last_director_revision'] = c.state['revision']
        prev_rev = c.state['revision']
        cand_file = c.root / 'inputs/startpoint/solution.py'
        cand_file.parent.mkdir(parents=True, exist_ok=True)
        cand_file.write_text('print(1)\n', encoding='utf-8')
        # Seed an older saved_selection so we verify --resume promotes the fresher stopped selection over it!
        c.state['saved_selection'] = {
            'task_id': 't-older', 'candidate_id': 't-older:1',
            'path': str(cand_file), 'source': str(cand_file),
            'evaluation': {'config': {'metric': 'score', 'mode': 'max'}, 'results': {'score': 0.7}},
            'saved_epoch': time.time() - 60,
        }
        c.state['selection'] = {
            'task_id': 't0', 'candidate_id': 't0:1',
            'path': str(cand_file), 'source': str(cand_file),
            'evaluation': {'config': {'metric': 'score', 'mode': 'max'}, 'results': {'score': 0.9}},
            'locked_epoch': time.time() - 5,
        }
        c.save()
        (c.root / 'RESULT.json').write_text(json.dumps({'status': 'stopped', 'reason': 'User stop requested'}), encoding='utf-8')
        (c.root / 'STOP').write_text('stop\n', encoding='utf-8')
        cost_p = c.root / 'COST.json'
        cost_d = json.loads(cost_p.read_text(encoding='utf-8')) if cost_p.is_file() else {'model_requests': 1}
        cost_d['closed_epoch'] = time.time() - 10
        cost_p.write_text(json.dumps(cost_d), encoding='utf-8')

        c2 = director.Controller(c.root, resume=True)
        self.assertEqual(c2.state['status'], 'running')
        self.assertFalse((c2.root / 'RESULT.json').exists())
        self.assertNotIn('selection', c2.state)
        self.assertNotIn('reason', c2.state)
        self.assertNotIn('ended_epoch', c2.state)
        # Bumps revision so scheduler triggers a fresh Director turn rather than failing idle
        self.assertGreater(c2.state['revision'], prev_rev)
        self.assertNotEqual(c2.state['revision'], c2.state['last_director_revision'])
        # Preserves prior selection as saved_selection fallback
        self.assertEqual(c2.state['saved_selection']['task_id'], 't0')
        self.assertEqual(c2.state['saved_selection']['source'], str(cand_file))
        self.assertFalse((c2.root / 'STOP').exists())
        self.assertNotIn('closed_epoch', json.loads(cost_p.read_text(encoding='utf-8')))

    def test_direct_submission_extracts_exact_csv_member_when_zip_matches_scored_sha(self):
        import hashlib
        import zipfile
        f, c = self._make_controller()
        c.config['profile'] = 'competition'
        c.config['evaluation'] = {'metric': 'score', 'mode': 'max', 'command': ['python3', '-c', 'print(1)']}
        c.config['delivery_validation'] = {'metric': 'delivery_valid', 'mode': 'max', 'command': ['python3', '-c', 'print(1)']}
        c.config['mid_submissions'] = {'enabled': True, 'is_kernels_only': False, 'submission_filename': 'submission.csv'}
        ws = c.root / 'tasks/t1/workspace'
        ws.mkdir(parents=True, exist_ok=True)
        dev_p = ws / 'dev_oof.csv'
        dev_p.write_text('id,y\n1,0.9\n', encoding='utf-8')
        sub_bytes = b'id,y\n1,0.95\n'
        sub_sha = hashlib.sha256(sub_bytes).hexdigest()
        zip_p = ws / 'delivery.zip'
        with zipfile.ZipFile(zip_p, 'w') as zf:
            zf.writestr('submission.csv', sub_bytes)
        (c.root / 'control').mkdir(parents=True, exist_ok=True)
        (c.root / 'control/MID_LEDGER.json').write_text(json.dumps({
            'schema_version': 1, 'is_kernels_only': False,
            'items': {
                't1::t1-1': {
                    'task_id': 't1', 'candidate': 't1-1', 'candidate_record_id': 't1:1',
                    'phase': 'scored', 'public_score': 0.95, 'bundle_fingerprint': sub_sha,
                    'scored_file': 'submission.csv', 'is_kernels_only': False,
                }
            },
        }), encoding='utf-8')
        c.state['candidates'].append({
            'id': 't1:1', 'task_id': 't1', 'family': 'fam-a',
            'return': {
                'status': 'completed',
                'candidate': {'path': str(dev_p), 'delivery_path': str(zip_p)},
                'evaluation': {'config': {'metric': 'score', 'mode': 'max'}, 'results': {'score': 0.91}},
                'delivery_validation': {'valid': True, 'candidate': str(zip_p)},
            },
        })
        c.choose('t1:1', str(dev_p), final=True)
        locked = Path(c.state['selection']['path'])
        self.assertEqual(locked.name, 'submission.csv')
        self.assertEqual(hashlib.sha256(locked.read_bytes()).hexdigest(), sub_sha)

    def test_orientation_capped_at_2kb_and_board_replaces_stale_pending_placeholder(self):
        f, c = self._make_controller()
        c.config['profile'] = 'competition'
        c._append_orientation_env_facts('t1', [f'fact-{i} ' + ('x' * 140) for i in range(40)])
        orient = c.root / 'live' / 'ORIENTATION.md'
        self.assertLessEqual(orient.stat().st_size, 2048)

        c.state['candidates'].append({
            'id': 't1:1', 'task_id': 't1', 'family': 'fam-a',
            'return': {
                'status': 'completed',
                'conclusion': 'Candidate files registered; Host scoring and delivery qualification pending.',
                'evaluation': {'config': {'metric': 'score', 'mode': 'max'}, 'results': {'score': 0.881234}},
                'delivery_validation': {'valid': True},
            },
        })
        c.refresh_shared_board()
        board_txt = (c.root / 'live' / 'BOARD.md').read_text(encoding='utf-8')
        self.assertIn('Host-verified dev=0.881234', board_txt)
        self.assertNotIn('Host scoring and delivery qualification pending', board_txt)


if __name__ == '__main__':
    unittest.main()
