"""Unit tests for Kaggle TCB Batch 2A: two-anchor brief, [DISCREDITED] pin, 0-overlap guard, and legacy view cleanup."""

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


def _make_comp_cfg(root: Path, *, director_view: str | None = None, reuse: bool = True) -> dict:
    p_dir, m_dir, sp_dir = root / 'p_src', root / 'm_src', root / 'sp_src'
    for d in (p_dir, m_dir, sp_dir):
        d.mkdir(parents=True, exist_ok=True)
    (p_dir / 'SKILL.md').write_text('# Slim P\n', encoding='utf-8')
    (m_dir / 'INDEX.md').write_text('# Clean M\n', encoding='utf-8')
    (sp_dir / 'solve.py').write_text('print(1)\n', encoding='utf-8')
    goal = root / 'GOAL.md'
    goal.write_text('# Goal\nBeat 0.562\n', encoding='utf-8')
    cfg = {
        'schema_version': 1, 'condition': 'D', 'profile': 'competition',
        'backend': 'simulation', 'max_executors': 2, 'director_session_reuse': reuse,
        'model': {'name': 'sim-director', 'auth_mode': 'gateway'},
        'inputs': {'p_version': 'competition', 'p_path': str(p_dir),
                   'm_version': 'competition', 'm_path': str(m_dir),
                   'goal_md': str(goal), 'history_paths': []},
        'task': {'question': 'Beat 0.562', 'hypothesis': 'H',
                 'startpoint': str(sp_dir),
                 'metrics': {'primary': 'dev_score', 'direction': 'max'}, 'rules': ['r1']},
        'budget': {'deadline_epoch': 9999999999.0, 'model_requests': 100,
                   'request_bytes': None, 'max_output_tokens': 4096, 'gpu_seconds': 0},
        'selection': {'metric': 'dev_score', 'mode': 'max', 'target_sota': 0.562},
        'simulation': {'decisions': {}, 'tasks': {}},
    }
    if director_view is not None:
        cfg['director_view'] = director_view
    return cfg


class TestTwoAnchorBriefAndDiscredited(unittest.TestCase):
    def test_normal_two_anchor_brief_renders_anchors_pending_mid_and_resources(self):
        ranking = {
            'by_id': {
                't0-baseline': {'id': 't0-baseline', 'task_id': 't0-baseline', 'dev_score': 0.501, 'public_score': 0.509},
                't3:1': {'id': 't3:1', 'task_id': 't3', 'dev_score': 0.542, 'public_score': 0.51842, 'default_delivery_sha256': 'deadbeef12345678'},
                't4:1': {'id': 't4:1', 'task_id': 't4', 'dev_score': 0.565, 'public_score': None},
            },
            'eligible': [
                {'id': 't3:1', 'task_id': 't3', 'dev_score': 0.542, 'public_score': 0.51842, 'default_delivery_sha256': 'deadbeef12345678'},
                {'id': 't4:1', 'task_id': 't4', 'dev_score': 0.565, 'public_score': None},
                {'id': 't0-baseline', 'task_id': 't0-baseline', 'dev_score': 0.501, 'public_score': 0.509},
            ],
        }
        health = {'best_candidate': 't3:1', 't0_dev': 0.501, 't0_lb': 0.509, 'best_dev': 0.565, 'our_best_lb': 0.51842, 'target_sota': 0.562}
        budget = {'research_remaining': {'seconds': 5400, 'model_requests': 42}, 'gpu_job_wall': {'charged_seconds': 300, 'limit_seconds': 3600}}
        state = {'revision': 7, 'phase': 'research', 'tasks': {'t5': {'status': 'running'}}}
        mid_fb = {'active_submission_ref': 'sub-ref-enveda-r6-v12', 'items': [{'submission_ref': 'sub-ref-enveda-r6-v12', 'phase': 'scoring'}]}

        brief = director_views.render_two_anchor_brief(
            config={'max_executors': 2, 'selection': {'mode': 'max'}},
            state=state, ranking=ranking, health=health, budget=budget, mid_feedback=mid_fb,
        )
        self.assertLessEqual(len(brief.encode('utf-8')), 1536)
        self.assertIn('# Two-Anchor Brief (rev=7 | research)', brief)
        self.assertIn('- **T0**: id=t0-baseline | dev=0.501000 | LB=0.509000 | target=0.562', brief)
        self.assertIn('- **CHAMP**: id=t3:1 | dev=0.542000 | LB=0.518420 | sha=deadbeef | pending_dev=t4:1(0.565000)', brief)
        self.assertIn('sub-ref-enveda-r6-v12', brief)
        self.assertIn('- **RES**: wall=90.0m | req=42 | gpu=300/3600s | slots=1/2', brief)

    def test_overflow_stress_strict_1536_bytes_never_truncates_anchors_or_active_mid_ref(self):
        with tempfile.TemporaryDirectory() as td:
            tree = Path(td) / 'TREE.md'
            discredited_lines = ['### [DISCREDITED]'] + [
                f'#### Regressed-Run-{i} LB=0.4{i:02d}\n- 超长中文退化描述与错误日志细节重复填充数据_{i}_' + ('验证泄漏' * 20)
                for i in range(1, 16)
            ]
            tree.write_text('\n'.join(discredited_lines) + '\n', encoding='utf-8')
            active_ref = 'kaggle-sub-ref-enveda-r6-v99-active-0123456789abcdef'
            ranking = {
                'by_id': {
                    't0-baseline': {'id': 't0-baseline', 'dev_score': 0.501, 'public_score': 0.509},
                    't12:1': {'id': 't12:1', 'dev_score': 0.612345, 'public_score': 0.51842, 'default_delivery_sha256': 'cafebabe9999'},
                },
                'eligible': [
                    {'id': 't12:1', 'dev_score': 0.612345, 'public_score': 0.51842, 'default_delivery_sha256': 'cafebabe9999'},
                    {'id': 't0-baseline', 'dev_score': 0.501, 'public_score': 0.509},
                ],
            }
            huge_notes = [f'history-tail-{i}: ' + ('极长历史描述尾巴' * 60) for i in range(25)]
            brief = director_views.render_two_anchor_brief(
                config={'max_executors': 4, 'selection': {'mode': 'max'}},
                state={'revision': 99, 'phase': 'research', 'tasks': {}},
                ranking=ranking,
                health={'t0_dev': 0.501, 't0_lb': 0.509, 'best_dev': 0.612345, 'our_best_lb': 0.51842, 'target_sota': 0.562},
                budget={'research_remaining': {'seconds': 1800, 'model_requests': 12}},
                mid_feedback={'active_submission_ref': active_ref},
                tree_paths=[tree],
                extra_notes=huge_notes,
            )
            raw_bytes = brief.encode('utf-8')
            self.assertLessEqual(len(raw_bytes), 1536)
            # Core double anchors and active MID ref MUST be 100% intact.
            self.assertIn('- **T0**: id=t0-baseline | dev=0.501000 | LB=0.509000 | target=0.562', brief)
            self.assertIn('- **CHAMP**: id=t12:1 | dev=0.612345 | LB=0.518420 | sha=cafebabe', brief)
            self.assertIn(f'- **ACTIVE_MID**: {active_ref}', brief)
            self.assertIn('- **RES**: wall=30.0m | req=12 | gpu=cpu | slots=0/4', brief)
            # Top-pinned [DISCREDITED] appears right below the title and is strictly capped.
            lines = brief.splitlines()
            self.assertTrue(lines[0].startswith('# Two-Anchor Brief'))
            self.assertTrue(lines[1].startswith('> **[DISCREDITED]**'))
            self.assertLessEqual(len(lines[1].encode('utf-8')), 320)

    def test_discredited_block_parses_markdown_hierarchy_and_mid_ledger_ntl_enveda(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tree = root / 'TREE.md'
            tree.write_text(
                '# Competition Tree\n\n'
                '### [DISCREDITED]\n'
                '#### NTL 0.683\n'
                '- Regressed from 0.700 due to bad temperature scaling\n'
                '#### Enveda 0.485\n'
                '- dev_r4 1773/1773 train overlap self-deception\n\n'
                '## Active Branches\n'
                '- SAFE_ACTIVE_LINE_MUST_NOT_BE_FLAGGED\n',
                encoding='utf-8',
            )
            ledger = {
                'items': {
                    't0': {'task_id': 't0-baseline', 'candidate': 't0-baseline', 'phase': 'scored', 'public_score': 0.509},
                    'env_bad': {'task_id': 't9', 'candidate_record_id': 'enveda-r4:1', 'phase': 'rolled_back', 'public_score': 0.485, 'reason': 'dev_r4_overlap'},
                    'ntl_reg': {'task_id': 't8', 'candidate_record_id': 'ntl-bad:1', 'phase': 'scored', 'public_score': 0.490},
                    'good': {'task_id': 't10', 'candidate_record_id': 'good-cand:1', 'phase': 'scored', 'public_score': 0.525},
                }
            }
            block = director_views.collect_discredited_block(
                tree_paths=[tree], ledger=ledger, baseline_lb=0.509, mode='max', max_items=6, max_bytes=420,
            )
            self.assertTrue(block.startswith('> **[DISCREDITED]** DO NOT REUSE/SUBMIT: '))
            self.assertIn('NTL 0.683', block)
            self.assertIn('Enveda 0.485', block)
            self.assertIn('enveda-r4:1 LB=0.485', block)
            self.assertIn('ntl-bad:1 LB=0.49', block)
            self.assertNotIn('SAFE_ACTIVE_LINE_MUST_NOT_BE_FLAGGED', block)
            self.assertNotIn('good-cand:1', block)
            self.assertNotIn('t0-baseline', block)

            # Enforce strict item & byte cap anti-blowup (with CJK multibyte safety).
            capped = director_views.collect_discredited_block(
                tree_paths=[tree], ledger=ledger, baseline_lb=0.509, mode='max', max_items=2, max_bytes=160,
            )
            self.assertLessEqual(len(capped.encode('utf-8')), 160)
            self.assertIn('(+', capped)


class TestDeterministicTrainDevZeroOverlap(unittest.TestCase):
    def _write_csv(self, path: Path, headers: list[str], rows: list[list[object]]) -> Path:
        with path.open('w', encoding='utf-8', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(headers)
            w.writerows(rows)
        return path

    def test_id_overlap_detected_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            tr = self._write_csv(Path(td) / 'train.csv', ['id', 'x1', 'x2'], [['s1', 1, 2], ['s2', 3, 4], ['s3', 5, 6]])
            dv = self._write_csv(Path(td) / 'dev.csv', ['id', 'x1', 'x2'], [['s2', 99, 88], ['s3', 77, 66], ['s9', 11, 12]])
            res = director_views.check_train_dev_zero_overlap(tr, dv)
            self.assertFalse(res['ok'])
            self.assertEqual(res['overlap_count'], 2)
            self.assertEqual(res['reason'], 'id_overlap')
            self.assertEqual(res['sample_keys'], ['id:s2', 'id:s3'])

    def test_enveda_dev_r4_1773_full_feature_overlap_without_ids_and_with_renamed_ids(self):
        with tempfile.TemporaryDirectory() as td:
            # Case A: No ID column — 1,773/1,773 exact row feature signature overlap
            train_rows = [[f'{100.0 + i * 0.1:.2f}', f'{0.5 + (i % 7) * 0.05:.3f}', f'C{i % 20}H{i % 30}'] for i in range(2500)]
            dev_rows = list(train_rows[:1773])
            tr = self._write_csv(Path(td) / 'train_noid.csv', ['mz', 'intensity', 'formula'], train_rows)
            dv = self._write_csv(Path(td) / 'dev_r4.csv', ['mz', 'intensity', 'formula'], dev_rows)
            res = director_views.check_train_dev_zero_overlap(tr, dv)
            self.assertFalse(res['ok'])
            self.assertEqual(res['overlap_count'], 1773)
            self.assertEqual(res['reason'], 'feature_hash_overlap')
            self.assertEqual(len(res['sample_keys']), 5)
            self.assertTrue(all(k.startswith('sha256:') for k in res['sample_keys']))

            # Case B: Renamed IDs (`tr_i` vs `dev_i`) but identical 1,773 feature rows -> STILL caught!
            tr2 = self._write_csv(Path(td) / 'train_ren.csv', ['spectrum_id', 'mz', 'intensity', 'formula'], [[f'tr_{i}', *r] for i, r in enumerate(train_rows)])
            dv2 = self._write_csv(Path(td) / 'dev_ren.csv', ['spectrum_id', 'mz', 'intensity', 'formula'], [[f'dev_{i}', *r] for i, r in enumerate(dev_rows)])
            res2 = director_views.check_train_dev_zero_overlap(tr2, dv2)
            self.assertFalse(res2['ok'])
            self.assertEqual(res2['overlap_count'], 1773)
            self.assertEqual(res2['reason'], 'feature_hash_overlap')

    def test_clean_disjoint_splits_pass_csv_and_jsonl_and_cli(self):
        with tempfile.TemporaryDirectory() as td:
            tr = self._write_csv(Path(td) / 'train.csv', ['id', 'f1', 'f2'], [['a1', 1, 10], ['a2', 2, 20]])
            dv = self._write_csv(Path(td) / 'dev.csv', ['id', 'f1', 'f2'], [['b1', 3, 30], ['b2', 4, 40]])
            res = director_views.check_train_dev_zero_overlap(tr, dv)
            self.assertTrue(res['ok'])
            self.assertEqual(res['overlap_count'], 0)
            self.assertEqual(res['sample_keys'], [])
            self.assertEqual(res['reason'], 'ok')

            # JSONL support
            tr_j = Path(td) / 'train.jsonl'
            dv_j = Path(td) / 'dev.jsonl'
            tr_j.write_text('{"id": "1", "text": "alpha"}\n{"id": "2", "text": "beta"}\n', encoding='utf-8')
            dv_j.write_text('{"id": "3", "text": "gamma"}\n', encoding='utf-8')
            self.assertTrue(director_views.check_train_dev_zero_overlap(tr_j, dv_j)['ok'])

            # CLI exit code 0 on clean split, 1 on overlap
            env = dict(os.environ)
            env['PYTHONPATH'] = f"{Path(director_views.__file__).resolve().parent}:{env.get('PYTHONPATH', '')}"
            p_ok = subprocess.run([sys.executable, str(director_views.__file__), str(tr), str(dv)], capture_output=True, text=True, env=env)
            self.assertEqual(p_ok.returncode, 0, p_ok.stderr)
            self.assertTrue(json.loads(p_ok.stdout)['ok'])

            dv_bad = self._write_csv(Path(td) / 'dev_bad.csv', ['id', 'f1', 'f2'], [['a1', 9, 99]])
            p_bad = subprocess.run([sys.executable, str(director_views.__file__), str(tr), str(dv_bad)], capture_output=True, text=True, env=env)
            self.assertEqual(p_bad.returncode, 1)
            self.assertFalse(json.loads(p_bad.stdout)['ok'])

    def test_fail_closed_on_missing_empty_corrupt_or_mismatched_columns(self):
        with tempfile.TemporaryDirectory() as td:
            tr = self._write_csv(Path(td) / 'train.csv', ['id', 'f1'], [['a1', 1]])
            empty = self._write_csv(Path(td) / 'empty.csv', ['id', 'f1'], [])
            zero = Path(td) / 'zero.csv'
            zero.write_text('', encoding='utf-8')
            corrupt = Path(td) / 'bad.jsonl'
            corrupt.write_text('{not-json\n', encoding='utf-8')
            disjoint_cols = self._write_csv(Path(td) / 'other.csv', ['col_x', 'col_y'], [['1', '2']])

            self.assertEqual(director_views.check_train_dev_zero_overlap(tr, Path(td) / 'nope.csv')['reason'], 'missing_split_file')
            self.assertFalse(director_views.check_train_dev_zero_overlap(tr, Path(td) / 'nope.csv')['ok'])
            self.assertEqual(director_views.check_train_dev_zero_overlap(tr, empty)['reason'], 'empty_or_invalid_split')
            self.assertEqual(director_views.check_train_dev_zero_overlap(zero, tr)['reason'], 'empty_or_invalid_split')
            self.assertTrue(director_views.check_train_dev_zero_overlap(tr, corrupt)['reason'].startswith('unreadable_split:'))
            self.assertEqual(director_views.check_train_dev_zero_overlap(tr, disjoint_cols)['reason'], 'no_shared_columns')
            self.assertEqual(director_views.check_train_dev_zero_overlap(tr, tr, id_cols=['nonexistent'])['reason'], 'missing_specified_column')


class TestLegacyViewsRemovedAndSafeFallback(unittest.TestCase):
    def test_legacy_view_names_removed_and_safely_fallback_without_crashing(self):
        for legacy in ('deanchor', 'score-plateau', 'score_plateau', 'principle_collapse', 'unknown_view', '', None):
            self.assertEqual(director_views.resolve_director_view(legacy), 'two_anchor')
            brief = director_views.render_two_anchor_brief(view=legacy)
            self.assertIn('# Two-Anchor Brief', brief)
            self.assertLessEqual(len(brief.encode('utf-8')), 1536)

        self.assertFalse(hasattr(director_research, '_validate_dual_island_dispatch'))
        self.assertFalse(hasattr(director_research, '_has_fresh_deep_research_ref'))
        self.assertFalse(hasattr(director.Controller, '_validate_dual_island_dispatch'))

    def test_controller_wiring_with_legacy_director_view_config_and_discredited_tree(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_cfg(root, director_view='score-plateau', reuse=True)
            cfg['simulation']['decisions'] = {
                '0': {'output': {'id': 'd0', 'action': 'wait', 'based_on_revision': 0, 'reason': 'ok', 'evidence_refs': []}},
                '1': {'output': {'id': 'd1', 'action': 'wait', 'based_on_revision': 1, 'reason': 'ok', 'evidence_refs': []}},
            }
            (root / 'm_src' / 'TREE.md').write_text('### [DISCREDITED]\n#### Enveda 0.485\n- dev_r4 overlap\n', encoding='utf-8')
            ctrl = director.Controller(root / 'run', cfg)
            self.addCleanup(ctrl.budget.close)

            # BOARD.md pins [DISCREDITED] and omits deleted strategy views.
            board_txt = (ctrl.root / 'live/BOARD.md').read_text(encoding='utf-8')
            self.assertIn('**[DISCREDITED]**', board_txt)
            self.assertIn('Enveda 0.485', board_txt)
            self.assertNotIn('PLATEAU_ADVISORY', board_txt)
            self.assertNotIn('stepping_stones=', board_txt)

            # Turn 0 (fresh): Two-Anchor Brief + [DISCREDITED] wired cleanly even with legacy director_view='score-plateau'.
            ctrl.start_director()
            for proc in ctrl.processes.values():
                proc.wait(timeout=5)
            spec0 = read_json(ctrl.root / 'native/director-0/SPEC.json')
            self.assertIn('# Two-Anchor Brief (rev=0 | research)', spec0['prompt'])
            self.assertIn('Enveda 0.485', spec0['prompt'])

            # Turn 1 (resume=True): Two-Anchor Brief prepended cleanly with delta_update intact.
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
            spec1 = read_json(ctrl.root / 'native/director-1/SPEC.json')
            self.assertTrue(spec1['prompt'].startswith('# Two-Anchor Brief (rev=1 | research)'))
            self.assertIn('**[DISCREDITED]**', spec1['prompt'])
            self.assertIn('"delta_update": true', spec1['prompt'])


if __name__ == '__main__':
    unittest.main()
