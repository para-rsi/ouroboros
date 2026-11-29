"""Regression tests for Director session reuse, 100K proactive rotation, handbook handoff,
and real-time Codex compaction loop detection/recovery (including enveda_r3 replay)."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

AGENT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_ROOT / 'integrations/kaggle-auto'))

import director as director_mod
from director import (
    Controller,
    _find_codex_rollout_file,
    _inspect_codex_rollout,
    _is_codex_compaction_error,
    _live_codex_session_id,
    write_json,
)

REAL_ENVEDA_R3_ROLLOUT = Path(
    '/mnt/disk3/zengzhitao/rsi-v3-sprint-20261123/enveda_r3_run/run/director/workspace/'
    '.agent-home/sessions/2026/11/26/rollout-2026-11-26T07-34-19-01a2150f-62da-78d3-8bff-a398ab547f86.jsonl'
)
REAL_ENVEDA_R3_D20_EVIDENCE = Path(
    '/mnt/disk3/zengzhitao/rsi-v3-sprint-20261123/enveda_r3_run/run/native/director-20'
)


def _make_competition_config(root: Path, *, reuse=None) -> dict:
    p_dir = root / 'p'
    m_dir = root / 'm'
    sp_dir = root / 'startpoint'
    for d in (p_dir, m_dir, sp_dir):
        d.mkdir(parents=True, exist_ok=True)
    (p_dir / 'SKILL.md').write_text('# Skill\nTest competition skill.\n', encoding='utf-8')
    (m_dir / 'INDEX.md').write_text('# Memory\nTest memory.\n', encoding='utf-8')
    (sp_dir / 'baseline.py').write_text('print("ok")\n', encoding='utf-8')
    goal = root / 'GOAL.md'
    goal.write_text('# Goal\nBeat public SOTA.\n', encoding='utf-8')
    cfg = {
        'schema_version': 1,
        'profile': 'competition',
        'condition': 'D',
        'backend': 'simulation',
        'max_executors': 2,
        'research_stop_policy': 'fixed-deadline',
        'closeout': {'seconds': 60},
        'delivery_reserve_seconds': 60,
        'model': {'name': 'deepseek-v4.1-flash-1017', 'base_url': 'http://127.0.0.1:9'},
        'director_model': {'name': 'gpt-6.2-astra', 'auth_mode': 'chatgpt', 'base_url': 'http://127.0.0.1:9'},
        'inputs': {
            'p_version': 'u1',
            'p_path': str(p_dir),
            'm_version': 'competition',
            'm_path': str(m_dir),
            'goal_md': str(goal),
            'history_paths': [],
        },
        'task': {
            'question': 'Beat SOTA',
            'hypothesis': 'Iterate cleanly',
            'startpoint': str(sp_dir),
            'metrics': {'primary': 'dev_score', 'direction': 'max'},
            'rules': ['Stay compliant'],
        },
        'budget': {
            'deadline_epoch': time.time() + 3600,
            'model_requests': None,
            'request_bytes': None,
            'max_output_tokens': 32768,
            'gpu_seconds': 0,
        },
        'simulation': {'decisions': {str(i): {'action': 'wait', 'based_on_revision': i, 'reason': f'turn {i}'} for i in range(12)}},
    }
    if reuse is not None:
        cfg['director_session_reuse'] = reuse
    return cfg


def _write_rollout(workspace: Path, session_id: str, events: list[dict]) -> Path:
    sess_dir = workspace / '.agent-home' / 'sessions' / '2026' / '11' / '27'
    sess_dir.mkdir(parents=True, exist_ok=True)
    path = sess_dir / f'rollout-2026-11-27T12-00-00-{session_id}.jsonl'
    lines = [json.dumps(ev, ensure_ascii=False) for ev in events]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


def _tc_event(input_tokens: int, cached: int = 0, window: int = 186777) -> dict:
    return {
        'timestamp': '2026-11-27T12:00:00.000Z',
        'type': 'event_msg',
        'payload': {
            'type': 'token_count',
            'info': {
                'last_token_usage': {
                    'input_tokens': input_tokens,
                    'cached_input_tokens': cached,
                    'output_tokens': 500,
                    'total_tokens': input_tokens + 500,
                },
                'model_context_window': window,
            },
        },
    }


def _compact_event(win_num: int) -> dict:
    return {
        'timestamp': f'2026-11-27T12:0{win_num}:00.000Z',
        'type': 'compacted',
        'payload': {'message': '', 'window_number': win_num, 'replacement_history': []},
    }


class DirectorSessionReuseTests(unittest.TestCase):
    def test_competition_native_defaults_to_session_reuse_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_competition_config(root)
            ctrl = Controller(root / 'run', cfg)
            self.addCleanup(ctrl.budget.close)
            self.assertFalse(ctrl._director_session_reuse_enabled())

            ctrl.config['backend'] = 'native'
            self.assertTrue(ctrl._director_session_reuse_enabled())

            ctrl.config['director_session_reuse'] = False
            self.assertFalse(ctrl._director_session_reuse_enabled())

    def test_enveda_r3_trajectory_proactively_rotates_before_director_20_with_handbook_hint(self):
        """Replay enveda_r3 director-13..20 token counts (66.9K..118.8K..251.4K) on its 186,777 window:
        - 0.60 * 186,777 = 112,066 auto-tightens below the 500K 1M-window default
        - consolidates handbook at >=80% (89,652 -> d16 after 96,702 & d17 after 109,718)
        - proactively rotates right after d17 (118,792 >= 112,066), 3 turns before director-20!
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_competition_config(root, reuse=True)
            ctrl = Controller(root / 'run', cfg)
            self.addCleanup(ctrl.budget.close)

            # Seed Director handbook notes (DIRECTOR_NOTES.md) via real API so we verify full-handbook handoff on rotation.
            ctrl.state['revision'] = 1
            ctrl._record_director_notes_delta({'id': 'd-seed', 'notes_delta': [
                {'kind': 'hypothesis', 'text': 'Keep rank-1 donor blend as floor', 'refs': ['t1:1']},
                {'kind': 'regime_dead_end', 'text': 'Avoid narrow static subpool without fallback', 'refs': ['t2:1']},
            ]})
            ctrl.state['revision'] = 0

            captured = []

            def fake_start(owner, role, workspace, prompt, output, entry, fixture=None):
                captured.append({
                    'owner': owner,
                    'workspace': Path(workspace),
                    'prompt': prompt,
                    'resume': entry.get('resume'),
                    'session': entry.get('session'),
                })
                entry.update(owner=owner, status='running', workspace=str(workspace), output=str(output),
                             evidence=str(root / 'run/native' / owner))
                Path(entry['evidence']).mkdir(parents=True, exist_ok=True)

            ctrl.start = fake_start

            # Simulate director-13..17 using real enveda_r3 single-request input_tokens
            # (66876, 85760, 96702, 109718, 118792) with model_context_window=186777 (limit=112066).
            enveda_seq = [66876, 85760, 96702, 109718, 118792]
            for idx, req_in in enumerate(enveda_seq):
                ctrl.state['revision'] = idx
                ctrl.start_director()
                turn = captured[-1]
                ws = turn['workspace']
                sess = turn['session']
                meta = ctrl.state['director']['_snapshot_meta']
                _write_rollout(ws, sess, [_tc_event(req_in, cached=max(0, req_in - 4000), window=186777)])
                tele = ctrl._collect_director_session_telemetry(ctrl.state['director'], sess)
                ctrl.state['director_session'] = {
                    'session': sess,
                    'turns': idx + 1,
                    'last_revision': idx,
                    'seen_candidate_ids': [],
                    'task_sigs': {},
                    'research_count': 0,
                    'model': meta['model'],
                    'auth_mode': meta['auth_mode'],
                    'workspace': meta['workspace'],
                    'last_input_tokens': tele['last_input_tokens'],
                    'max_input_tokens': tele['max_input_tokens'],
                    'model_context_window': tele['model_context_window'],
                    'compaction_count': tele['compaction_count'],
                    'compacted_in_turn': tele['compacted_in_turn'],
                }

            # Turn 0 (d13): fresh
            self.assertFalse(captured[0]['resume'])
            # Turn 1 (d14, after 66,876 < 89,652): resumes, no consolidation hint yet
            self.assertTrue(captured[1]['resume'])
            self.assertEqual(captured[1]['session'], captured[0]['session'])
            self.assertNotIn('handbook_consolidation_hint', captured[1]['prompt'])
            self.assertIn('director_notes_path', captured[1]['prompt'])
            # Turn 2 (d15, after 85,760 < 89,652): resumes, no consolidation hint yet
            self.assertTrue(captured[2]['resume'])
            self.assertEqual(captured[2]['session'], captured[0]['session'])
            self.assertNotIn('handbook_consolidation_hint', captured[2]['prompt'])
            # Turn 3 (d16, after 96,702 >= 89,652): resumes WITH handbook consolidation hint!
            self.assertTrue(captured[3]['resume'])
            self.assertEqual(captured[3]['session'], captured[0]['session'])
            self.assertIn('handbook_consolidation_hint', captured[3]['prompt'])
            # Turn 4 (d17, after 109,718 < 112,066): still resumes WITH handbook consolidation hint!
            self.assertTrue(captured[4]['resume'])
            self.assertEqual(captured[4]['session'], captured[0]['session'])
            self.assertIn('handbook_consolidation_hint', captured[4]['prompt'])

            # Turn 5 (d18, after 118,792 >= 112,066): MUST proactively rotate to fresh session with full handbook!
            ctrl.state['revision'] = 5
            ctrl.start_director()
            self.assertFalse(captured[5]['resume'])
            self.assertNotEqual(captured[5]['session'], captured[0]['session'])
            self.assertNotIn('"delta_update": true', captured[5]['prompt'])
            self.assertIn('DIRECTOR_NOTES.md', captured[5]['prompt'])
            self.assertIn('Keep rank-1 donor blend as floor', captured[5]['prompt'])
            self.assertIn('Avoid narrow static subpool without fallback', captured[5]['prompt'])

            events = [json.loads(l) for l in (root / 'run/events.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
            rot_events = [e for e in events if e.get('type') == 'director.session_rotated']
            self.assertEqual(len(rot_events), 1)
            self.assertEqual(rot_events[0]['reason'], 'input_tokens_threshold')
            self.assertEqual(rot_events[0]['last_input_tokens'], 118792)
            self.assertEqual(rot_events[0]['token_limit'], 112066)

    def test_1m_window_and_smaller_window_rotation_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_competition_config(root, reuse=True)
            ctrl = Controller(root / 'run', cfg)
            self.addCleanup(ctrl.budget.close)
            # 128K * 0.60 = 76,800 < 500,000 -> tightens automatically.
            self.assertEqual(ctrl._director_session_token_limit(128_000), 76_800)
            # 186,777 * 0.60 = 112,066 -> tightens automatically.
            self.assertEqual(ctrl._director_session_token_limit(186_777), 112_066)
            # 1M mode effective window 828,400 (872K * 0.95) * 0.60 = 497,040 (~500K)
            self.assertEqual(ctrl._director_session_token_limit(828_400), 497_040)
            # 1,000,000 * 0.60 = 600,000 -> capped at 500,000 default.
            self.assertEqual(ctrl._director_session_token_limit(1_000_000), 500_000)

            # On 1M window, a 25-turn 6h run at 280K stays in ONE continuous session (no premature rotation).
            reason_stay, limit_1m = ctrl._director_rotation_reason({
                'turns': 25, 'last_input_tokens': 280_000, 'max_input_tokens': 280_000,
                'model_context_window': 828_400, 'compaction_count': 0, 'compacted_in_turn': False,
            }, max_reuse_turns=64)
            self.assertIsNone(reason_stay)
            self.assertEqual(limit_1m, 497_040)

            # Once 1M session crosses 497,040 (~500K), rotates proactively well before 750K compaction.
            reason_rot, _ = ctrl._director_rotation_reason({
                'turns': 35, 'last_input_tokens': 502_000, 'max_input_tokens': 502_000,
                'model_context_window': 828_400, 'compaction_count': 0, 'compacted_in_turn': False,
            }, max_reuse_turns=64)
            self.assertEqual(reason_rot, 'input_tokens_threshold')

            reason_sm, limit_sm = ctrl._director_rotation_reason({
                'turns': 2, 'last_input_tokens': 77_000, 'max_input_tokens': 77_000,
                'model_context_window': 128_000, 'compaction_count': 0, 'compacted_in_turn': False,
            }, max_reuse_turns=64)
            self.assertEqual(reason_sm, 'input_tokens_threshold')
            self.assertEqual(limit_sm, 76_800)

    def test_single_compaction_rotates_immediately_on_next_decision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_competition_config(root, reuse=True)
            ctrl = Controller(root / 'run', cfg)
            self.addCleanup(ctrl.budget.close)
            reason, _ = ctrl._director_rotation_reason({
                'turns': 2, 'last_input_tokens': 55_000, 'max_input_tokens': 55_000,
                'model_context_window': 186_777, 'compaction_count': 1, 'compacted_in_turn': True,
            }, max_reuse_turns=12)
            self.assertEqual(reason, 'codex_compacted')

    def test_realtime_compaction_loop_detection_and_abort(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_competition_config(root, reuse=True)
            ctrl = Controller(root / 'run', cfg)
            self.addCleanup(ctrl.budget.close)

            ws = root / 'run/director/workspace'
            ev = root / 'run/native/director-0'
            ws.mkdir(parents=True, exist_ok=True)
            ev.mkdir(parents=True, exist_ok=True)
            sess = 'sess-loop-1234'
            director_entry = {
                'owner': 'director-0',
                'status': 'running',
                'session': sess,
                'resume': True,
                'baseline_compacts': 0,
                'workspace': str(ws),
                'evidence': str(ev),
                'feedback_revision': 0,
                'phase': 'research',
            }

            # 1 compaction -> not yet a loop (limit=2)
            _write_rollout(ws, sess, [_tc_event(140_000), _compact_event(1), _tc_event(0), _tc_event(183_606)])
            self.assertIsNone(ctrl._director_compaction_loop_check(director_entry, throttle_seconds=0.0))

            # 2nd compaction inside same turn -> immediately detected!
            _write_rollout(ws, sess, [
                _tc_event(140_000), _compact_event(1), _tc_event(0), _tc_event(183_606),
                _compact_event(2), _tc_event(0), _tc_event(183_641),
            ])
            hit = ctrl._director_compaction_loop_check(director_entry, throttle_seconds=0.0)
            self.assertIsNotNone(hit)
            self.assertEqual(hit['new_compacts'], 2)
            self.assertEqual(hit['limit'], 2)
            self.assertEqual(hit['last_input_tokens'], 183_641)

            # Verify interrupt_director('compaction_loop') clears director_session & forces immediate fresh retry.
            ctrl.state['director'] = director_entry
            ctrl.state['director_session'] = {'session': sess, 'turns': 5}
            ctrl.state['last_director_revision'] = 0
            ctrl.interrupt_director('compaction_loop')
            self.assertIsNone(ctrl.state['director_session'])
            self.assertEqual(ctrl.state['last_director_revision'], -1)
            self.assertEqual(ctrl.state['director']['status'], 'superseded')
            self.assertEqual(ctrl.state['director']['reason'], 'compaction_loop')

    def test_remote_compact_error_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            ev = Path(tmp)
            (ev / 'events.jsonl').write_text(
                '{"type":"turn.started"}\n'
                '{"type":"error","message":"Error running remote compact task: Invalid prompt"}\n',
                encoding='utf-8',
            )
            self.assertTrue(_is_codex_compaction_error(ev))
            (ev / 'events.jsonl').write_text('{"type":"turn.completed"}\n', encoding='utf-8')
            self.assertFalse(_is_codex_compaction_error(ev))

    def test_run_loop_aborts_compaction_loop_and_retries_fresh_session(self):
        """End-to-end run() poll test: running resumed Director hits 2 compactions -> aborted & retried fresh."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_competition_config(root, reuse=True)
            cfg['research_stop_policy'] = 'agent-decides'
            cfg['closeout'] = {'seconds': 0}
            cfg['delivery_reserve_seconds'] = 0
            cfg['budget']['deadline_epoch'] = time.time() + 10
            ctrl = Controller(root / 'run', cfg)
            self.addCleanup(ctrl.budget.close)

            ws = root / 'run/director/workspace'
            ws.mkdir(parents=True, exist_ok=True)
            cand_file = ws / 'cand.csv'
            cand_file.write_text('id,y\n1,0.5\n', encoding='utf-8')
            ctrl.state['tasks']['t1'] = {
                'task': {'id': 't1', 'question': 'test q', 'hypothesis': 'test h', 'startpoint': str(ws), 'budget': {'seconds': 60}},
                'status': 'completed',
                'workspace': str(ws),
                'return': {
                    'status': 'completed',
                    'candidate': {'path': str(cand_file)},
                    'evaluation': {'config': {'metric': 'dev_score', 'mode': 'max'}, 'results': {'dev_score': 0.9}},
                },
            }
            # Pre-seed a resumable session so first invocation in run() is resume=True.
            meta_model = ctrl._resolve_model_cfg('director', {'director_invocation': 0, 'phase': 'research'})
            old_sess = 'sess-enveda-stuck-999'
            ctrl.state['director_session'] = {
                'session': old_sess, 'turns': 3, 'last_revision': -1,
                'seen_candidate_ids': [], 'task_sigs': {}, 'research_count': 0,
                'model': meta_model['name'], 'auth_mode': meta_model.get('auth_mode'),
                'workspace': str(ws), 'last_input_tokens': 92_000, 'max_input_tokens': 92_000,
                'model_context_window': 186_777, 'compaction_count': 0, 'compacted_in_turn': False,
            }

            class FakeProc:
                def __init__(self, finish_immediately=False):
                    self.pid = 999999
                    self.terminated = False
                    self._done = finish_immediately
                def poll(self):
                    return 0 if (self._done or self.terminated) else None
                def wait(self, timeout=None):
                    return 0

            starts = []
            def fake_start(owner, role, workspace, prompt, output, entry, fixture=None):
                starts.append({'owner': owner, 'resume': entry.get('resume'), 'session': entry.get('session')})
                ev_dir = root / 'run/native' / owner
                ev_dir.mkdir(parents=True, exist_ok=True)
                entry.update(owner=owner, status='running', workspace=str(workspace), output=str(output), evidence=str(ev_dir))
                if len(starts) == 1:
                    # Resumed turn hangs while emitting 2 Codex compactions in rollout!
                    _write_rollout(Path(workspace), entry['session'], [
                        _tc_event(142_000), _compact_event(1), _tc_event(0), _tc_event(183_606),
                        _compact_event(2), _tc_event(0), _tc_event(183_641),
                    ])
                    entry['_last_compaction_poll'] = 0.0
                    ctrl.processes[owner] = FakeProc(finish_immediately=False)
                else:
                    # Retried fresh session completes cleanly with finish!
                    write_json(ev_dir / 'EXIT.json', {'exit_code': 0})
                    write_json(Path(output), {
                        'id': 'd-recover-loop', 'action': 'finish',
                        'based_on_revision': ctrl.state['revision'],
                        'reason': 'recovered on fresh session', 'evidence_refs': [],
                        'candidate': {'task_id': 't1', 'path': str(cand_file)},
                    })
                    ctrl.processes[owner] = FakeProc(finish_immediately=True)

            orig_stop = director_mod.stop_owned
            director_mod.stop_owned = lambda entry, proc: setattr(proc, 'terminated', True) if proc else None
            self.addCleanup(lambda: setattr(director_mod, 'stop_owned', orig_stop))
            ctrl.start = fake_start
            ctrl.run()

            self.assertEqual(len(starts), 2)
            self.assertTrue(starts[0]['resume'])
            self.assertEqual(starts[0]['session'], old_sess)
            self.assertFalse(starts[1]['resume'])
            self.assertNotEqual(starts[1]['session'], old_sess)
            self.assertEqual(ctrl.state['status'], 'completed')
            events = [json.loads(l) for l in (root / 'run/events.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
            self.assertTrue(any(e.get('type') == 'director.compaction_loop_aborted' for e in events))

    def test_run_loop_recovers_from_remote_compact_exit_failure_on_resumed_session(self):
        """End-to-end run() test: resumed Director exits 1 with 'Error running remote compact task' -> retries fresh."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_competition_config(root, reuse=True)
            cfg['research_stop_policy'] = 'agent-decides'
            cfg['closeout'] = {'seconds': 0}
            cfg['delivery_reserve_seconds'] = 0
            cfg['budget']['deadline_epoch'] = time.time() + 10
            ctrl = Controller(root / 'run', cfg)
            self.addCleanup(ctrl.budget.close)

            ws = root / 'run/director/workspace'
            ws.mkdir(parents=True, exist_ok=True)
            cand_file = ws / 'cand.csv'
            cand_file.write_text('id,y\n1,0.5\n', encoding='utf-8')
            ctrl.state['tasks']['t1'] = {
                'task': {'id': 't1', 'question': 'test q', 'hypothesis': 'test h', 'startpoint': str(ws), 'budget': {'seconds': 60}},
                'status': 'completed',
                'workspace': str(ws),
                'return': {
                    'status': 'completed',
                    'candidate': {'path': str(cand_file)},
                    'evaluation': {'config': {'metric': 'dev_score', 'mode': 'max'}, 'results': {'dev_score': 0.9}},
                },
            }
            meta_model = ctrl._resolve_model_cfg('director', {'director_invocation': 0, 'phase': 'research'})
            old_sess = 'sess-enveda-d20-fail'
            ctrl.state['director_session'] = {
                'session': old_sess, 'turns': 5, 'last_revision': -1,
                'seen_candidate_ids': [], 'task_sigs': {}, 'research_count': 0,
                'model': meta_model['name'], 'auth_mode': meta_model.get('auth_mode'),
                'workspace': str(ws), 'last_input_tokens': 95_000, 'max_input_tokens': 95_000,
                'model_context_window': 186_777, 'compaction_count': 0, 'compacted_in_turn': False,
            }

            class DoneProc:
                def __init__(self, rc=0): self._rc = rc
                def poll(self): return self._rc
                def wait(self, timeout=None): return self._rc

            starts = []
            def fake_start(owner, role, workspace, prompt, output, entry, fixture=None):
                starts.append({'owner': owner, 'resume': entry.get('resume'), 'session': entry.get('session')})
                ev_dir = root / 'run/native' / owner
                ev_dir.mkdir(parents=True, exist_ok=True)
                entry.update(owner=owner, status='running', workspace=str(workspace), output=str(output), evidence=str(ev_dir))
                if len(starts) == 1:
                    write_json(ev_dir / 'EXIT.json', {'exit_code': 1})
                    (ev_dir / 'events.jsonl').write_text(
                        '{"type":"error","message":"Error running remote compact task: Invalid prompt"}\n',
                        encoding='utf-8',
                    )
                    ctrl.processes[owner] = DoneProc(rc=1)
                else:
                    write_json(ev_dir / 'EXIT.json', {'exit_code': 0})
                    write_json(Path(output), {
                        'id': 'd-recover-compact-err', 'action': 'finish',
                        'based_on_revision': ctrl.state['revision'],
                        'reason': 'recovered after compact error', 'evidence_refs': [],
                        'candidate': {'task_id': 't1', 'path': str(cand_file)},
                    })
                    ctrl.processes[owner] = DoneProc(rc=0)

            ctrl.start = fake_start
            ctrl.run()

            self.assertEqual(len(starts), 2)
            self.assertTrue(starts[0]['resume'])
            self.assertFalse(starts[1]['resume'])
            self.assertEqual(ctrl.state['status'], 'completed')
            events = [json.loads(l) for l in (root / 'run/events.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
            self.assertTrue(any(e.get('type') == 'director.compaction_failure_retry' for e in events))

    @unittest.skipUnless(REAL_ENVEDA_R3_ROLLOUT.is_file(), 'enveda_r3 live rollout log not mounted on this host')
    def test_real_enveda_r3_rollout_and_director_20_evidence_regression(self):
        ws = REAL_ENVEDA_R3_ROLLOUT.parents[5]  # .../director/workspace
        found = _find_codex_rollout_file(ws, '01a2150f-62da-78d3-8bff-a398ab547f86')
        self.assertEqual(found, REAL_ENVEDA_R3_ROLLOUT)

        info = _inspect_codex_rollout(REAL_ENVEDA_R3_ROLLOUT)
        self.assertEqual(info['compaction_count'], 8)
        self.assertEqual(info['model_context_window'], 186_777)
        self.assertEqual(info['max_input_tokens'], 251_354)
        self.assertEqual(info['last_input_tokens'], 183_666)

        if REAL_ENVEDA_R3_D20_EVIDENCE.is_dir():
            self.assertTrue(_is_codex_compaction_error(REAL_ENVEDA_R3_D20_EVIDENCE))

        # Also verify live thread.started session extraction works BEFORE EXIT.json exists (fresh turn monitoring).
        with tempfile.TemporaryDirectory() as tmp:
            ev = Path(tmp)
            (ev / 'events.jsonl').write_text(
                '{"type":"thread.started","thread_id":"01a2150f-62da-78d3-8bff-a398ab547f86"}\n',
                encoding='utf-8',
            )
            self.assertEqual(
                _live_codex_session_id(ev, 'synthetic-uuid-fallback'),
                '01a2150f-62da-78d3-8bff-a398ab547f86',
            )

    def test_claude_idle_review_resumes_persisted_session_or_rotates_uuid(self):
        from rsi_agent.plugins.transport_recovery import native_session

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_competition_config(root, reuse=True)
            ctrl = Controller(root / 'run', cfg)
            self.addCleanup(ctrl.budget.close)

            ws = root / 'run/director/workspace'
            proj = ws / '.agent-home/projects/proj-test'
            proj.mkdir(parents=True, exist_ok=True)
            started = []
            ctrl.start = lambda owner, role, workspace, prompt, output, entry, fixture=None: started.append(dict(entry))

            # Case 1: Round 1 killed mid-flight (no EXIT.json), Claude .jsonl already persisted -> MUST resume=True
            ev1 = root / 'run/native/director-0'
            ev1.mkdir(parents=True, exist_ok=True)
            sid1 = '11111111-2222-3333-4444-555555555555'
            write_json(ev1 / 'SPEC.json', {'workspace': str(ws), 'session': sid1, 'prompt': 'P0'})
            (ev1 / 'events.jsonl').write_text(json.dumps({'type': 'system', 'session_id': sid1}) + '\n', encoding='utf-8')
            (proj / f'{sid1}.jsonl').write_text('{}\n', encoding='utf-8')
            self.assertEqual(native_session(ev1), sid1)

            entry1 = {'owner': 'director-0', 'evidence': str(ev1), 'output': str(root / 'out1.json'), 'session': sid1, 'resume': False}
            ctrl.review_idle_director(entry1)
            self.assertEqual(started[-1]['session'], sid1)
            self.assertTrue(started[-1]['resume'])

            # Case 2: Round 1 killed before Claude persisted any .jsonl -> MUST rotate to a fresh UUID with resume=False
            ev2 = root / 'run/native/director-1'
            ev2.mkdir(parents=True, exist_ok=True)
            sid2 = '66666666-7777-8888-9999-aaaaaaaaaaaa'
            write_json(ev2 / 'SPEC.json', {'workspace': str(ws), 'session': sid2, 'prompt': 'P0'})
            self.assertIsNone(native_session(ev2))

            entry2 = {'owner': 'director-1', 'evidence': str(ev2), 'output': str(root / 'out2.json'), 'session': sid2, 'resume': False}
            ctrl.review_idle_director(entry2)
            self.assertNotEqual(started[-1]['session'], sid2)
            self.assertFalse(started[-1]['resume'])

            # Case 3: Anthropic prompt-cache tokens counted toward director context telemetry
            ctrl.budget.data['requests'].append({
                'owner': 'director-0',
                'usage': {
                    'input_tokens': 2,
                    'cache_read_input_tokens': 51867,
                    'cache_creation_input_tokens': 2567,
                },
            })
            tele = ctrl._collect_director_session_telemetry({'owner': 'director-0', 'workspace': str(ws)}, sid1)
            self.assertEqual(tele['last_input_tokens'], 54436)
            self.assertEqual(tele['max_input_tokens'], 54436)


if __name__ == '__main__':
    unittest.main()
