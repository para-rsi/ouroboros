"""Comprehensive unit tests for Batch 2A final closure (2 P0 + 6 P1 + P2)."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from rsi_agent import director, director_research, director_views
from rsi_agent.bridge import read_json, write_json


def _make_comp_cfg(root: Path, *, director_view: str | None = None, reuse: bool = True,
                   mode: str = 'max', eval_mode: str | None = None, extra_ro: list | None = None,
                   residual_diag: Path | None = None, mid_enabled: bool = False) -> dict:
    p_dir, m_dir, sp_dir = root / 'p_src', root / 'm_src', root / 'sp_src'
    for d in (p_dir, m_dir, sp_dir):
        d.mkdir(parents=True, exist_ok=True)
    (p_dir / 'SKILL.md').write_text('# Slim P\n', encoding='utf-8')
    (m_dir / 'INDEX.md').write_text('# Clean M\n', encoding='utf-8')
    (sp_dir / 'solve.py').write_text('print(1)\n', encoding='utf-8')
    goal = root / 'GOAL.md'
    goal.write_text('# Goal\nBeat 0.562\n', encoding='utf-8')
    inputs = {
        'p_version': 'competition', 'p_path': str(p_dir),
        'm_version': 'competition', 'm_path': str(m_dir),
        'goal_md': str(goal), 'history_paths': [],
    }
    if residual_diag is not None:
        inputs['residual_diagnosis'] = str(residual_diag)
    cfg = {
        'schema_version': 1, 'condition': 'D', 'profile': 'competition',
        'backend': 'simulation', 'max_executors': 2, 'director_session_reuse': reuse,
        'model': {'name': 'sim-director', 'auth_mode': 'gateway'},
        'inputs': inputs,
        'task': {'question': 'Beat 0.562', 'hypothesis': 'H', 'startpoint': str(sp_dir),
                 'metrics': {'primary': 'dev_score', 'direction': mode}, 'rules': ['r1']},
        'budget': {'deadline_epoch': 9999999999.0, 'model_requests': 100,
                   'request_bytes': None, 'max_output_tokens': 4096, 'gpu_seconds': 0},
        'simulation': {'decisions': {}, 'tasks': {}},
    }
    if eval_mode is not None:
        cfg['evaluation'] = {'metric': 'dev_score', 'mode': eval_mode}
    else:
        cfg['selection'] = {'metric': 'dev_score', 'mode': mode, 'target_sota': 0.562}
    if extra_ro:
        cfg['native'] = {'readonly_paths': list(extra_ro)}
    if mid_enabled:
        cfg['mid_submissions'] = {'enabled': True, 'mode': 'fixed', 'max_mid': 3, 'competition': 'demo-comp'}
    if director_view is not None:
        cfg['director_view'] = director_view
    return cfg


class TestTwoAnchorBriefAndBudgetContract(unittest.TestCase):
    def test_decoupled_champ_lb_and_pending_leader_across_retrieval_lb_only_and_dev_only(self):
        # Case 1: Cross-file retrieval — candidate:1 has dev=None, LB=0.58, scored_sha=69183e11 != default_sha=e3cc57e1;
        # candidate:2 has dev=0.74, LB=None -> NEVER mix 0.74 or e3cc57e1 into CHAMP-LB!
        rk_cross = {
            'mode': 'max',
            'by_id': {
                't0-baseline': {'id': 't0-baseline', 'dev_score': 0.501, 'public_score': 0.509},
                'candidate:1': {'id': 'candidate:1', 'dev_score': None, 'public_score': 0.58,
                                'scored_sha256': '69183e11aaaa', 'default_delivery_sha256': 'e3cc57e1bbbb',
                                'file_match': False, 'scored_file_available': True},
                'candidate:2': {'id': 'candidate:2', 'dev_score': 0.74, 'public_score': None},
            },
            'eligible': [
                {'id': 'candidate:1', 'dev_score': None, 'public_score': 0.58,
                 'scored_sha256': '69183e11aaaa', 'default_delivery_sha256': 'e3cc57e1bbbb',
                 'file_match': False, 'scored_file_available': True},
                {'id': 't0-baseline', 'dev_score': 0.501, 'public_score': 0.509},
                {'id': 'candidate:2', 'dev_score': 0.74, 'public_score': None},
            ],
        }
        brief = director_views.render_two_anchor_brief(
            config={'max_executors': 2, 'selection': {'mode': 'max'}},
            state={'revision': 7, 'phase': 'research', 'tasks': {}},
            ranking=rk_cross,
            health={'best_candidate': 'candidate:1', 't0_dev': 0.501, 't0_lb': 0.509, 'best_dev': 0.74, 'our_best_lb': 0.58, 'target_sota': 0.65},
            budget={'research_remaining': {'seconds': 5400, 'model_requests': 42}},
        )
        self.assertIn('- **CHAMP-LB**: id=candidate:1 | dev=- | LB=0.580000 | sha=69183e11', brief)
        self.assertNotIn('e3cc57e1', brief)
        self.assertIn('- **PENDING-LEADER**: id=candidate:2 | dev=0.740000', brief)

        # Case 2: LB-only (no pending unscored candidates)
        rk_lb_only = {
            'mode': 'max',
            'eligible': [{'id': 't3:1', 'dev_score': 0.542, 'public_score': 0.51842, 'scored_sha256': 'deadbeef0000'}],
        }
        b_lb = director_views.render_two_anchor_brief(ranking=rk_lb_only)
        self.assertIn('- **CHAMP-LB**: id=t3:1 | dev=0.542000 | LB=0.518420 | sha=deadbeef', b_lb)
        self.assertIn('- **PENDING-LEADER**: none', b_lb)

        # Case 3: DEV-only (no LB calibrated yet) -> CHAMP-LB must be pending, never pretend dev leader is CHAMP-LB
        rk_dev_only = {
            'mode': 'max',
            'eligible': [{'id': 't4:1', 'dev_score': 0.565, 'public_score': None}],
        }
        b_dev = director_views.render_two_anchor_brief(ranking=rk_dev_only, health={'best_dev': 0.565})
        self.assertIn('- **CHAMP-LB**: pending', b_dev)
        self.assertIn('- **PENDING-LEADER**: id=t4:1 | dev=0.565000', b_dev)

    def test_strict_1536_byte_ceiling_under_all_three_extreme_overflow_inputs_and_ledger_ahead_of_live(self):
        with tempfile.TemporaryDirectory() as td:
            run_root = Path(td) / 'run'
            (run_root / 'live').mkdir(parents=True)
            (run_root / 'control').mkdir(parents=True)
            rk_base = {
                'mode': 'max',
                'by_id': {'t0-baseline': {'id': 't0-baseline', 'dev_score': 0.501, 'public_score': 0.509}},
                'eligible': [
                    {'id': 't12:1', 'dev_score': 0.612345, 'public_score': 0.51842, 'scored_sha256': 'cafebabe9999'},
                    {'id': 't0-baseline', 'dev_score': 0.501, 'public_score': 0.509},
                ],
            }
            hl_base = {'t0_dev': 0.501, 't0_lb': 0.509, 'target_sota': 0.562}

            # Extreme 1: Single 1,800-byte CJK active MID ref stored ONLY in MID_LEDGER (ahead of stale MID_FEEDBACK)
            huge_ref = '提交' * 300
            write_json(run_root / 'live/MID_FEEDBACK.json', {'items': []})
            write_json(run_root / 'control/MID_LEDGER.json', {
                'items': {'t1::c1': {'task_id': 't1', 'candidate': 'c1', 'phase': 'score_wait', 'submission_ref': huge_ref, 'updated_epoch': 200}},
            })
            b1 = director_views.render_two_anchor_brief(
                config={'max_executors': 4}, state={'revision': 9, 'phase': 'research', 'tasks': {}},
                ranking=rk_base, health=hl_base, mid_feedback={'items': []}, root=run_root,
            )
            self.assertLessEqual(len(b1.encode('utf-8')), 1536)
            self.assertIn('dev=0.501000 | LB=0.509000 | target=0.562', b1)
            self.assertIn('dev=0.612345 | LB=0.518420 | sha=cafebabe', b1)
            self.assertIn('1 active; see live/ACTIVE_MID.json & live/MID_FEEDBACK.json', b1)
            # Mounted live/ACTIVE_MID.json preserves the full raw ref even though MID_FEEDBACK lagged behind MID_LEDGER!
            active_snap = read_json(run_root / 'live/ACTIVE_MID.json')
            self.assertEqual(active_snap['items'][0]['ref'], huge_ref)

            # Extreme 2: Two 400-CJK-character anchor IDs (2,400+ B raw IDs) -> numeric values MUST stay 100% intact
            long_t0, long_ch = '锚' * 400, '冠' * 400
            rk_long = {
                'mode': 'max',
                'by_id': {'t0-baseline': {'id': long_t0, 'dev_score': 0.501, 'public_score': 0.509}},
                'eligible': [
                    {'id': long_ch, 'dev_score': 0.612345, 'public_score': 0.51842, 'scored_sha256': 'cafebabe9999'},
                    {'id': '待' * 400, 'dev_score': 0.777777, 'public_score': None},
                ],
            }
            b2 = director_views.render_two_anchor_brief(ranking=rk_long, health=hl_base)
            self.assertLessEqual(len(b2.encode('utf-8')), 1536)
            self.assertIn('dev=0.501000 | LB=0.509000 | target=0.562', b2)
            self.assertIn('dev=0.612345 | LB=0.518420 | sha=cafebabe', b2)
            self.assertIn('dev=0.777777', b2)

            # Extreme 3: 40 active MID refs -> packs complete items + (+N more; see ...), <= 1536 B, all 40 in ACTIVE_MID.json
            forty = {f't{i}::c{i}': {'task_id': f't{i}', 'candidate': f'c{i}', 'phase': 'score_wait', 'submission_ref': f'sub-ref-enveda-r6-item-{i:02d}-abcdef'} for i in range(40)}
            write_json(run_root / 'control/MID_LEDGER.json', {'items': forty})
            b3 = director_views.render_two_anchor_brief(
                ranking=rk_base, health=hl_base, root=run_root,
                extra_notes=['超长备注' * 100 for _ in range(10)],
            )
            self.assertLessEqual(len(b3.encode('utf-8')), 1536)
            self.assertIn('more; see live/ACTIVE_MID.json & live/MID_FEEDBACK.json)', b3)
            self.assertEqual(read_json(run_root / 'live/ACTIVE_MID.json')['active_count'], 40)

    def test_active_mid_protocol_merge_kernel_wait_score_wait_stalled_timeout_fresh_and_resume(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_cfg(root, reuse=True, mid_enabled=True)
            cfg['simulation']['decisions'] = {
                '0': {'output': {'id': 'd0', 'action': 'wait', 'based_on_revision': 0, 'reason': 'ok', 'evidence_refs': [], 'mid_submit': None}},
                '1': {'output': {'id': 'd1', 'action': 'wait', 'based_on_revision': 1, 'reason': 'ok', 'evidence_refs': [], 'mid_submit': None}},
            }
            ctrl = director.Controller(root / 'run', cfg)
            self.addCleanup(ctrl.budget.close)

            # Seed real MidPublisherPlugin live/MID_FEEDBACK.json (with 3 active items + 1 stale item) and newer MID_LEDGER.json
            write_json(ctrl.root / 'live/MID_FEEDBACK.json', {
                'schema_version': 1, 'max_mid': 5, 'used_mid': 4, 'remaining_mid': 1,
                'items': [
                    {'task_id': 't1', 'candidate': 'c1', 'phase': 'score_wait', 'submission_ref': 'sub-live-1', 'updated_epoch': 10},
                    {'task_id': 't2', 'candidate': 'c2', 'phase': 'kernel_wait', 'kernel': 'u/nb-enveda', 'kernel_version': 4, 'updated_epoch': 10},
                    {'task_id': 't3', 'candidate': 'c3', 'phase': 'submit_pending', 'kernel': 'u/nb-alt', 'kernel_version': 2, 'updated_epoch': 10},
                    {'task_id': 't4', 'candidate': 'c4', 'phase': 'score_wait', 'submission_ref': 'sub-now-scored', 'updated_epoch': 10},
                    {'task_id': 't5', 'candidate': 'c5', 'phase': 'stalled_timeout', 'submission_ref': 'sub-stalled', 'updated_epoch': 10},
                ],
            })
            # Ledger marks t4 as scored (newer!) and adds t6 queued -> must override t4 out of ACTIVE_MID and include all 4 active!
            write_json(ctrl.root / 'control/MID_LEDGER.json', {
                'items': {
                    't4::c4': {'task_id': 't4', 'candidate': 'c4', 'phase': 'scored', 'submission_ref': 'sub-now-scored', 'public_score': 0.55, 'updated_epoch': 20},
                    't6::c6': {'task_id': 't6', 'candidate': 'c6', 'phase': 'queued', 'submission_ref': 'sub-ledger-q', 'updated_epoch': 20},
                },
            })

            # Turn 0 (fresh)
            ctrl.start_director()
            for proc in ctrl.processes.values():
                proc.wait(timeout=5)
            p0 = read_json(ctrl.root / 'native/director-0/SPEC.json')['prompt']
            for expected in ('sub-live-1(score_wait)', 'u/nb-enveda:v4(kernel_wait)', 'u/nb-alt:v2(submit_pending)', 'sub-ledger-q(queued)'):
                self.assertIn(expected, p0)
            self.assertNotIn('sub-now-scored(score_wait)', p0)
            self.assertNotIn('sub-stalled(stalled_timeout)', p0)

            # Turn 1 (resume=True) — active MID refs MUST remain visible on resume too!
            d0 = ctrl.state['director']
            ctrl.state['director_session'] = {
                'session': d0['session'], 'turns': 1, 'last_revision': 0,
                'seen_candidate_ids': [], 'seen_research_ids': [], 'task_sigs': {}, 'research_count': 0,
                'model': 'sim-director', 'auth_mode': 'gateway', 'workspace': str(ctrl.root / 'director/workspace'),
                'last_input_tokens': 10000, 'max_input_tokens': 10000, 'model_context_window': 872000,
                'compaction_count': 0, 'compacted_in_turn': False,
            }
            ctrl.state['revision'] = 1
            ctrl.start_director()
            for proc in ctrl.processes.values():
                proc.wait(timeout=5)
            p1 = read_json(ctrl.root / 'native/director-1/SPEC.json')['prompt']
            for expected in ('sub-live-1(score_wait)', 'u/nb-enveda:v4(kernel_wait)', 'u/nb-alt:v2(submit_pending)', 'sub-ledger-q(queued)'):
                self.assertIn(expected, p1)
            self.assertNotIn('sub-now-scored(score_wait)', p1)
            self.assertNotIn('sub-stalled(stalled_timeout)', p1)


class TestDiscreditedPinDirectionIdentityAndIsolation(unittest.TestCase):
    def test_direction_min_vs_max_same_id_multi_delivery_score_wait_flags_cap_and_list_ledger(self):
        # 1. evaluation.mode='min' overriding default task direction='max': T0=22, 22.5 regresses (>22), 21.5 improves!
        cfg_min = {'evaluation': {'mode': 'min'}, 'task': {'metrics': {'direction': 'max'}}}
        rk_min = {
            'mode': 'min',
            'eligible': [
                {'id': 'good:1', 'dev_score': 21.0, 'public_score': 21.5},
                {'id': 't0-baseline', 'dev_score': 22.0, 'public_score': 22.0},
                {'id': 'bad:1', 'dev_score': 23.0, 'public_score': 22.5, 'scored_sha256': 'abcd1234ef'},
                {'id': 'pend_low:1', 'dev_score': 20.1, 'public_score': None},
                {'id': 'pend_high:1', 'dev_score': 24.5, 'public_score': None},
            ],
        }
        brief_min = director_views.render_two_anchor_brief(config=cfg_min, ranking=rk_min, health={'t0_lb': 22.0, 't0_dev': 22.0})
        self.assertIn('bad:1#abcd1234 LB=22.5 (>22)', brief_min)
        self.assertNotIn('(<22)', brief_min)
        self.assertNotIn('good:1', brief_min.splitlines()[1])
        self.assertIn('- **PENDING-LEADER**: id=pend_low:1 | dev=20.100000', brief_min)

        # 2. Same candidate:1 has retrievable .58 in ranking AND old unretrievable .40 in MID_LEDGER + score_wait .10
        # -> MUST NOT smear candidate:1 as DO NOT REUSE/SUBMIT!
        rk_multi = {
            'mode': 'max',
            'eligible': [
                {'id': 'candidate:1', 'dev_score': 0.55, 'public_score': 0.58, 'scored_sha256': 'goodsha1111', 'scored_file_available': True},
                {'id': 't0-baseline', 'dev_score': 0.50, 'public_score': 0.50},
            ],
        }
        ldg_multi = {
            'items': {
                'old': {'task_id': 't1', 'candidate_record_id': 'candidate:1', 'phase': 'scored', 'public_score': 0.40, 'bundle_fingerprint': 'oldsha0000'},
                'wait': {'task_id': 't2', 'candidate_record_id': 'waiter:1', 'phase': 'score_wait', 'public_score': 0.10},
                'rb': {'task_id': 't3', 'candidate_record_id': 'rb_cand:1', 'phase': 'scored', 'rolled_back': True, 'bundle_fingerprint': 'deadbeef99', 'reason': 'leak'},
            }
        }
        pin = director_views.collect_discredited_block(ranking=rk_multi, ledger=ldg_multi, baseline_lb=0.50, mode='max')
        self.assertNotIn('candidate:1', pin)
        self.assertNotIn('waiter:1', pin)
        self.assertIn('rb_cand:1#deadbeef (leak)', pin)

        # 3. 240 B cap, max_items=0, tiny max_bytes=20, long first item with hidden count, and [] ledger safety
        with tempfile.TemporaryDirectory() as td:
            t_path = Path(td) / 'TREE.md'
            t_path.write_text(
                '\ufeff# Tree\n'
                '```markdown\n### [DISCREDITED]\n- CODE_FENCE_MUST_BE_SKIPPED\n```\n'
                '## Active Notes\n'
                '- inline_bad_branch [DISCREDITED] leaked_split\n'
                '### [DISCREDITED]\n'
                '#### [DISCREDITED] OuterA\n'
                '- 0.485 regressed_detail_a\n'
                '#### OuterB\n'
                '- sibling_detail_b\n'
                '## Safe Section\n'
                '- SAFE_MUST_NOT_APPEAR\n',
                encoding='utf-8',
            )
            list_ledger = Path(td) / 'MID_LEDGER.json'
            list_ledger.write_text('[]\n', encoding='utf-8')
            full = director_views.collect_discredited_block(tree_paths=[t_path], ledger_path=list_ledger, max_items=10, max_bytes=400)
            self.assertIn('inline_bad_branch leaked_split', full)
            self.assertIn('OuterA: 0.485 regressed_detail_a', full)
            self.assertIn('OuterB: sibling_detail_b', full)
            self.assertNotIn('CODE_FENCE_MUST_BE_SKIPPED', full)
            self.assertNotIn('SAFE_MUST_NOT_APPEAR', full)

            # Default 240 B cap on 6 CJK items
            cjk_tree = Path(td) / 'CJK.md'
            cjk_tree.write_text('### [DISCREDITED]\n' + '\n'.join(f'- 退化实验条目_{i}_验证泄漏复现失败说明' for i in range(6)) + '\n', encoding='utf-8')
            cjk_pin = director_views.collect_discredited_block(tree_paths=[cjk_tree])
            self.assertLessEqual(len(cjk_pin.encode('utf-8')), 240)
            self.assertEqual(director_views.collect_discredited_block(tree_paths=[cjk_tree], max_items=0), '')
            self.assertEqual(director_views.collect_discredited_block(tree_paths=[cjk_tree], max_bytes=20), '')
            long_first = director_views.collect_discredited_block(tree_paths=[cjk_tree], max_bytes=80)
            self.assertLessEqual(len(long_first.encode('utf-8')), 80)
            self.assertIn('(+5)', long_first)

    def test_frozen_residual_diagnosis_collected_and_anchor_startpoint_trees_never_leak_into_cold_start(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            env_tree = root / 'ENVEDA_TREE.md'
            env_tree.write_text('### [DISCREDITED]\n#### Enveda-R4-Bad\n- 1773_overlap_bug\n', encoding='utf-8')
            anchor_dir = root / 'anchor_old_round'
            anchor_dir.mkdir()
            (anchor_dir / 'TREE.md').write_text('### [DISCREDITED]\n- SECRET_ANCHOR_TREE_MARKER\n', encoding='utf-8')
            cfg = _make_comp_cfg(
                root, residual_diag=env_tree,
                extra_ro=[{'source': str(anchor_dir), 'anchor': True}],
            )
            (root / 'sp_src' / 'TREE.md').write_text('### [DISCREDITED]\n- SECRET_STARTPOINT_TREE_MARKER\n', encoding='utf-8')
            cfg['simulation']['decisions'] = {
                '0': {'output': {'id': 'd0', 'action': 'wait', 'based_on_revision': 0, 'reason': 'ok', 'evidence_refs': []}},
                '1': {'output': {'id': 'd1', 'action': 'wait', 'based_on_revision': 1, 'reason': 'ok', 'evidence_refs': []}},
            }
            cfg['simulation']['tasks'] = {
                't_cold': {'output': {'schema_version': 1, 'task_id': 't_cold', 'status': 'completed', 'conclusion': 'ok',
                                      'reason': 'ok', 'evidence_level': 'local', 'evaluation': {'config': {}, 'results': {'dev_score': 0.51}},
                                      'negative_findings': [], 'artifacts': [], 'raw_records': [], 'candidate': None}},
            }
            ctrl = director.Controller(root / 'run', cfg)
            self.addCleanup(ctrl.budget.close)

            board_txt = (ctrl.root / 'live/BOARD.md').read_text(encoding='utf-8')
            self.assertIn('Enveda-R4-Bad', board_txt)
            self.assertNotIn('SECRET_ANCHOR_TREE_MARKER', board_txt)
            self.assertNotIn('SECRET_STARTPOINT_TREE_MARKER', board_txt)
            board_disc_line = next(ln for ln in board_txt.splitlines() if ln.startswith('> **[DISCREDITED]**'))
            self.assertLessEqual(len(board_disc_line.encode('utf-8')), 240)

            # Fresh & resume Director see frozen RESIDUAL_DIAGNOSIS discredited entry, zero anchor/startpoint leaks
            ctrl.start_director()
            for proc in ctrl.processes.values():
                proc.wait(timeout=5)
            d0_prompt = read_json(ctrl.root / 'native/director-0/SPEC.json')['prompt']
            self.assertIn('Enveda-R4-Bad', d0_prompt)
            self.assertNotIn('SECRET_ANCHOR_TREE_MARKER', d0_prompt)
            self.assertNotIn('SECRET_STARTPOINT_TREE_MARKER', d0_prompt)

            ctrl.state['director_session'] = {
                'session': ctrl.state['director']['session'], 'turns': 1, 'last_revision': 0,
                'seen_candidate_ids': [], 'seen_research_ids': [], 'task_sigs': {}, 'research_count': 0,
                'model': 'sim-director', 'auth_mode': 'gateway', 'workspace': str(ctrl.root / 'director/workspace'),
                'last_input_tokens': 5000, 'max_input_tokens': 5000, 'model_context_window': 872000,
                'compaction_count': 0, 'compacted_in_turn': False,
            }
            ctrl.state['revision'] = 1
            ctrl.start_director()
            for proc in ctrl.processes.values():
                proc.wait(timeout=5)
            d1_prompt = read_json(ctrl.root / 'native/director-1/SPEC.json')['prompt']
            self.assertIn('Enveda-R4-Bad', d1_prompt)
            self.assertNotIn('SECRET_ANCHOR_TREE_MARKER', d1_prompt)
            self.assertNotIn('SECRET_STARTPOINT_TREE_MARKER', d1_prompt)

            # Dispatch a deanchor=True cold-start Executor -> its SPEC prompt & BOARD MUST NOT contain anchor/startpoint markers!
            ctrl.dispatch({
                'id': 't_cold', 'line_id': 'cold', 'family': 'cold', 'question': 'Greenfield explore',
                'hypothesis': 'H', 'startpoint': str(ctrl.root / 'inputs/startpoint'),
                'deanchor': True, 'inspiration_ids': [], 'required_artifacts': None,
                'followup_candidate_id': None, 'executor_tier': None,
                'metrics': {'primary': 'dev_score', 'direction': 'max'}, 'rules': ['r1'],
                'budget': {'seconds': 60}, 'return_conditions': [], 'boundaries': [],
            })
            ctrl.start_pending()
            for proc in ctrl.processes.values():
                proc.wait(timeout=5)
            cold_spec = read_json(ctrl.root / 'native/t_cold/SPEC.json')
            self.assertNotIn('SECRET_ANCHOR_TREE_MARKER', cold_spec['prompt'])
            self.assertNotIn('SECRET_STARTPOINT_TREE_MARKER', cold_spec['prompt'])

    def test_best_dev_host_t0_priority_regression_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_cfg(root, mode='min')
            cfg['task']['metrics']['threshold_reference'] = 20.0
            cfg['selection'] = {'metric': 'dev_score', 'mode': 'min', 'target_sota': 19.0}
            ctrl = director.Controller(root / 'run', cfg)
            self.addCleanup(ctrl.budget.close)
            ctrl.state['candidates'] = [{
                'id': 't0-baseline', 'task_id': 't0-baseline', 'source': 'host_qualified_startpoint',
                'return': {'evaluation': {'results': {'dev_score': 22.0, 'valid': True}}},
            }]
            hl = ctrl._exploration_health()
            self.assertEqual(hl['best_dev'], 22.0)
            self.assertEqual(hl['dev_delta_vs_t0'], -2.0)
            self.assertEqual(hl['remaining_gap'], 3.0)


class TestResumeDedupPrefixAndLegacyCleanup(unittest.TestCase):
    def test_double_resume_has_stable_fixed_prefix_dedupes_active_tasks_and_slims_payload(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_cfg(root, director_view='score-plateau', reuse=True)
            cfg['simulation']['decisions'] = {
                '0': {'output': {'id': 'd0', 'action': 'wait', 'based_on_revision': 0, 'reason': 'ok', 'evidence_refs': []}},
                '1': {'output': {'id': 'd1', 'action': 'wait', 'based_on_revision': 1, 'reason': 'ok', 'evidence_refs': []}},
                '2': {'output': {'id': 'd2', 'action': 'wait', 'based_on_revision': 2, 'reason': 'ok', 'evidence_refs': []}},
            }
            ctrl = director.Controller(root / 'run', cfg)
            self.addCleanup(ctrl.budget.close)

            # Seed one running task so both active_tasks and changed_tids fire on resume
            ws1 = ctrl.root / 'tasks/t1/workspace'
            ws1.mkdir(parents=True)
            ctrl.state['tasks']['t1'] = {
                'status': 'running', 'workspace': str(ws1), 'native_invocations': 1,
                'task': {'id': 't1', 'question': 'Run model A', 'hypothesis': 'H1', 'budget': {'seconds': 600}},
            }

            ctrl.start_director()
            for proc in ctrl.processes.values():
                proc.wait(timeout=5)
            d0 = ctrl.state['director']

            # Two consecutive resume turns (rev 1 & rev 2)
            prompts = []
            for rev in (1, 2):
                ctrl.state['tasks']['t1']['native_invocations'] = rev + 1
                ctrl.state['director_session'] = {
                    'session': d0['session'], 'turns': rev, 'last_revision': rev - 1,
                    'seen_candidate_ids': [], 'seen_research_ids': [],
                    'task_sigs': {'t1': ['running', rev, None]}, 'research_count': 0,
                    'model': 'sim-director', 'auth_mode': 'gateway',
                    'workspace': str(ctrl.root / 'director/workspace'),
                    'last_input_tokens': 12000, 'max_input_tokens': 12000, 'model_context_window': 872000,
                    'compaction_count': 0, 'compacted_in_turn': False,
                }
                ctrl.state['revision'] = rev
                ctrl.start_director()
                for proc in ctrl.processes.values():
                    proc.wait(timeout=5)
                prompts.append(read_json(ctrl.root / f'native/director-{rev}/SPEC.json')['prompt'])

            # 1. Long byte-identical fixed instruction prefix across the two resume prompts (>= 200 UTF-8 bytes!)
            common = os.path.commonprefix(prompts)
            self.assertGreaterEqual(len(common.encode('utf-8')), 200)
            # 2. Active task t1 is NOT duplicated into changed_tasks, and bulk snapshots are omitted!
            for p in prompts:
                self.assertIn('# Two-Anchor Brief', p)
                self.assertIn('"delta_update": true', p)
                self.assertIn('"active_tasks":', p)
                self.assertNotIn('"changed_tasks":', p)
                self.assertNotIn('"exploration_health":', p)
                self.assertNotIn('"remaining_budget":', p)
                self.assertNotIn('"research_capacity":', p)
                self.assertLess(len(p.encode('utf-8')), 2500)

            # 3. Turning reuse=False produces a fresh full prompt cleanly (not delta_update)
            ctrl.config['director_session_reuse'] = False
            ctrl.config['simulation']['decisions']['3'] = {'output': {'id': 'd3', 'action': 'wait', 'based_on_revision': 3, 'reason': 'ok', 'evidence_refs': []}}
            ctrl.state['revision'] = 3
            ctrl.start_director()
            for proc in ctrl.processes.values():
                proc.wait(timeout=5)
            p_fresh = read_json(ctrl.root / 'native/director-3/SPEC.json')['prompt']
            self.assertNotIn('"delta_update": true', p_fresh)
            self.assertIn('# Two-Anchor Brief (rev=3 | research)', p_fresh)

    def test_legacy_view_fallback_and_role_cleanup(self):
        for name in ('deanchor', 'score-plateau', 'score_plateau', 'principle_collapse', 'board', 'unknown', '', None):
            self.assertEqual(director_views.resolve_director_view(name), 'two_anchor')
        self.assertFalse(hasattr(director_research, '_validate_dual_island_dispatch'))
        self.assertFalse(hasattr(director_research, '_has_fresh_deep_research_ref'))
        self.assertFalse(hasattr(director.Controller, '_validate_dual_island_dispatch'))
        role_txt = (Path(director_views.__file__).resolve().parent / 'competition_director_role.md').read_text(encoding='utf-8')
        self.assertNotIn('PLATEAU_ADVISORY', role_txt)
        self.assertNotIn('principle_collapse', role_txt)


class TestDeterministicTrainDevZeroOverlapHardened(unittest.TestCase):
    def _write_csv(self, path: Path, headers: list[str], rows: list[list[object]], *, encoding: str = 'utf-8') -> Path:
        with path.open('w', encoding=encoding, newline='') as fh:
            w = csv.writer(fh)
            w.writerow(headers)
            w.writerows(rows)
        return path

    def test_1773_reexported_numeric_equivalence_scientific_notation_nested_json_bom_and_jsonl_later_cols(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            # 1. 1,773 rows re-exported with trailing decimals stripped (`1000.00,10.000` vs `1000,10`) + renamed IDs -> 1773/1773!
            tr_rows = [[f'tr_{i}', f'{1000 + i}.00', f'{10 + (i % 5)}.000'] for i in range(2000)]
            dv_rows = [[f'dv_{i}', f'{1000 + i}', f'{10 + (i % 5)}'] for i in range(1773)]
            res = director_views.check_train_dev_zero_overlap(
                self._write_csv(p / 'tr.csv', ['spectrum_id', 'mz', 'intensity'], tr_rows),
                self._write_csv(p / 'dv.csv', ['spectrum_id', 'mz', 'intensity'], dv_rows),
            )
            self.assertFalse(res['ok'])
            self.assertEqual(res['overlap_count'], 1773)
            self.assertEqual(res['reason'], 'feature_hash_overlap')

            # 2. CSV `1e-2` / `-0.0` vs JSON `0.01` / `0` -> caught!
            tr_sci = self._write_csv(p / 'sci.csv', ['x', 'y'], [['1e-2', '-0.0']])
            dv_sci = p / 'sci.json'
            dv_sci.write_text(json.dumps([{'x': 0.01, 'y': 0}]), encoding='utf-8')
            self.assertFalse(director_views.check_train_dev_zero_overlap(tr_sci, dv_sci)['ok'])

            # 3. Leading-zero text ID (`"0012"` vs `"12"`) and case-sensitive SMILES (`c1ccccc1` vs `C1CCCCC1`) -> NOT conflated!
            tr_txt = self._write_csv(p / 'tr_txt.csv', ['smiles', 'code'], [['c1ccccc1', '0012']])
            dv_txt = self._write_csv(p / 'dv_txt.csv', ['smiles', 'code'], [['C1CCCCC1', '12']])
            self.assertTrue(director_views.check_train_dev_zero_overlap(tr_txt, dv_txt)['ok'])

            # 4. Nested JSON inner key order independence -> caught!
            j1, j2 = p / 'n1.json', p / 'n2.json'
            j1.write_text(json.dumps([{'meta': {'b': 1.00, 'a': 2}}]), encoding='utf-8')
            j2.write_text(json.dumps([{'meta': {'a': 2.0, 'b': 1}}]), encoding='utf-8')
            self.assertFalse(director_views.check_train_dev_zero_overlap(j1, j2)['ok'])

            # 5. No \u001f flattening ambiguity!
            u1, u2 = p / 'u1.json', p / 'u2.json'
            u1.write_text(json.dumps([{'f1': 'a\u001fb', 'f2': 'c'}]), encoding='utf-8')
            u2.write_text(json.dumps([{'f1': 'a', 'f2': 'b\u001fc'}]), encoding='utf-8')
            self.assertTrue(director_views.check_train_dev_zero_overlap(u1, u2)['ok'])

            # 6. BOM CSV vs non-BOM CSV shares `id` column -> ID overlap caught!
            tr_bom = self._write_csv(p / 'bom.csv', ['id', 'mz'], [['S1', '100']], encoding='utf-8-sig')
            dv_nob = self._write_csv(p / 'nob.csv', ['id', 'mz'], [['S1', '999']], encoding='utf-8')
            r_bom = director_views.check_train_dev_zero_overlap(tr_bom, dv_nob)
            self.assertFalse(r_bom['ok'])
            self.assertEqual(r_bom['reason'], 'id_overlap')

            # 7. BOM JSON parses cleanly!
            jb1, jb2 = p / 'jb1.json', p / 'jb2.json'
            jb1.write_text('[{"id": "1", "x": 1}]', encoding='utf-8-sig')
            jb2.write_text('[{"id": "2", "x": 2}]', encoding='utf-8-sig')
            self.assertTrue(director_views.check_train_dev_zero_overlap(jb1, jb2)['ok'])

            # 8. JSONL later-line columns -> caught!
            jl1, jl2 = p / 'jl1.jsonl', p / 'jl2.jsonl'
            jl1.write_text('{"group": "g1"}\n{"spectrum_id": "S", "mz": 100}\n', encoding='utf-8')
            jl2.write_text('{"group": "g2"}\n{"spectrum_id": "S", "mz": 100}\n', encoding='utf-8')
            self.assertFalse(director_views.check_train_dev_zero_overlap(jl1, jl2)['ok'])

    def test_fail_closed_edge_cases_id_null_fold_only_id_only_and_module_cli_contract(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            tr = self._write_csv(p / 'tr.csv', ['id', 'f1'], [['a1', 1]])
            dv_ok = self._write_csv(p / 'dv.csv', ['id', 'f1'], [['b1', 2]])
            dv_bad = self._write_csv(p / 'dv_bad.csv', ['id', 'f1'], [['a1', 9]])

            # NaN JSON -> fail-closed
            nan_j = p / 'nan.json'
            nan_j.write_text('[{"id": "x", "f1": NaN}]', encoding='utf-8')
            self.assertFalse(director_views.check_train_dev_zero_overlap(tr, nan_j)['ok'])

            # Bad UTF-8 -> fail-closed
            bad_utf8 = p / 'bad_utf8.csv'
            bad_utf8.write_bytes(b'id,f1\n\xff\xfe,1\n')
            self.assertFalse(director_views.check_train_dev_zero_overlap(tr, bad_utf8)['ok'])

            # Duplicate CSV header -> fail-closed
            dup_hdr = p / 'dup.csv'
            dup_hdr.write_text('id,f1,id\na1,1,a2\n', encoding='utf-8')
            self.assertEqual(director_views.check_train_dev_zero_overlap(tr, dup_hdr)['reason'], 'duplicate_header')

            # Malformed CSV row (missing cell or extra cell) -> fail-closed
            short_row = p / 'short.csv'
            short_row.write_text('id,f1\nb1\n', encoding='utf-8')
            self.assertEqual(director_views.check_train_dev_zero_overlap(tr, short_row)['reason'], 'malformed_row')
            extra_row = p / 'extra.csv'
            extra_row.write_text('id,f1\nb1,2,3\n', encoding='utf-8')
            self.assertEqual(director_views.check_train_dev_zero_overlap(tr, extra_row)['reason'], 'malformed_row')

            # Unsupported extension -> fail-closed
            txt_f = p / 'x.txt'
            txt_f.write_text('id,f1\nb1,2\n', encoding='utf-8')
            self.assertEqual(director_views.check_train_dev_zero_overlap(tr, txt_f)['reason'], 'unsupported_split_format')

            # id: null in JSON is NOT treated as shared ID 'None'
            n1, n2 = p / 'null1.json', p / 'null2.json'
            n1.write_text(json.dumps([{'id': None, 'mz': 100}]), encoding='utf-8')
            n2.write_text(json.dumps([{'id': None, 'mz': 200}]), encoding='utf-8')
            self.assertTrue(director_views.check_train_dev_zero_overlap(n1, n2)['ok'])

            # Fold-only shared column -> no_comparable_columns (NOT treated as feature!)
            f1 = self._write_csv(p / 'fold1.csv', ['fold', 'a'], [['0', '1']])
            f2 = self._write_csv(p / 'fold2.csv', ['fold', 'b'], [['0', '2']])
            self.assertEqual(director_views.check_train_dev_zero_overlap(f1, f2)['reason'], 'no_comparable_columns')

            # ID-only table -> reports id_overlap (NOT id_and_feature_hash_overlap!)
            i1 = self._write_csv(p / 'id1.csv', ['id'], [['k1']])
            i2 = self._write_csv(p / 'id2.csv', ['id'], [['k1']])
            r_id = director_views.check_train_dev_zero_overlap(i1, i2)
            self.assertFalse(r_id['ok'])
            self.assertEqual(r_id['reason'], 'id_overlap')

            # Real `python -m rsi_agent.director_views` CLI contract (using worktree shim!)
            shim = p / '_shim'
            shim.mkdir()
            (shim / 'rsi_agent').symlink_to(Path(director_views.__file__).resolve().parent)
            env = {**os.environ, 'PYTHONPATH': str(shim), 'PYTHONDONTWRITEBYTECODE': '1'}
            run_cli = lambda *args: subprocess.run([sys.executable, '-B', '-m', 'rsi_agent.director_views', *args], capture_output=True, text=True, env=env)
            self.assertEqual(run_cli(str(tr), str(dv_ok)).returncode, 0)
            self.assertEqual(run_cli(str(tr), str(dv_bad)).returncode, 1)
            self.assertEqual(run_cli(str(tr), str(p / 'missing.csv')).returncode, 1)
            self.assertEqual(run_cli(str(tr)).returncode, 1)
            self.assertEqual(run_cli(str(tr), str(dv_ok), 'id', 'extra_arg').returncode, 1)
            self.assertEqual(run_cli(str(tr), str(dv_ok), 'id,,f1').returncode, 1)
            self.assertEqual(run_cli(str(tr), str(txt_f)).returncode, 1)


if __name__ == '__main__':
    unittest.main()
