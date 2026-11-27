import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'integrations/kaggle-auto'))
import director as director_mod  # noqa: E402
from director import Controller, read_json, write_json  # noqa: E402


def _make_comp_cfg(root: Path, *, target_sota=None, min_closure=None, reuse=True, discussions=None, residual=None):
    for d in ('p', 'm', 'startpoint'):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / 'p/SKILL.md').write_text('# P\nCompetition method.\n', encoding='utf-8')
    (root / 'm/INDEX.md').write_text('# M\nClean memory.\n', encoding='utf-8')
    (root / 'startpoint/submission.csv').write_text('id,val\n1,ANCHOR_SECRET_COORDS\n', encoding='utf-8')
    (root / 'startpoint/PRIOR_FINDINGS_ANCHOR.md').write_text('# Anchor Prior\nANCHOR_ONLY_NOTE\n', encoding='utf-8')
    goal = root / 'GOAL.md'
    goal.write_text('# Goal\nBeat open-source SOTA and escape local optima.\n', encoding='utf-8')

    inputs_cfg = {
        'p_version': 'competition',
        'p_path': str(root / 'p'),
        'm_version': 'empty',
        'm_path': str(root / 'm'),
        'goal_md': str(goal),
        'history_paths': [],
    }
    if discussions:
        inputs_cfg['discussions_brief'] = str(discussions)
    if residual:
        inputs_cfg['residual_diagnosis'] = str(residual)

    sel_cfg = {'metric': 'score', 'mode': 'min'}
    if target_sota is not None:
        sel_cfg['target_sota'] = target_sota
    if min_closure is not None:
        sel_cfg['min_gap_closure_ratio'] = min_closure

    return {
        'schema_version': 1,
        'profile': 'competition',
        'condition': 'D',
        'backend': 'simulation',
        'director_session_reuse': reuse,
        'max_executors': 2,
        'research_stop_policy': 'fixed-deadline',
        'closeout': {'seconds': 60},
        'delivery_reserve_seconds': 60,
        'model': {'name': 'sim-worker'},
        'director_model': {'name': 'sim-director', 'auth_mode': 'chatgpt'},
        'inputs': inputs_cfg,
        'task': {
            'question': 'Minimize packing excess.',
            'hypothesis': 'Break local optimum.',
            'startpoint': str(root / 'startpoint'),
            'metrics': {'primary': 'score', 'direction': 'min'},
            'rules': ['r'],
        },
        'budget': {
            'deadline_epoch': time.time() + 3600,
            'max_output_tokens': 4096,
            'gpu_seconds': 0,
        },
        'selection': sel_cfg,
        'native': {'python': sys.executable},
        'simulation': {'decisions': {}, 'tasks': {}},
    }


def _mk_task(tid: str, startpoint: str, *, deanchor: bool = False, family: str = 'anchored-polish'):
    return {
        'id': tid,
        'line_id': family,
        'family': family,
        'question': f'Solve {tid}',
        'hypothesis': f'Hyp {tid}',
        'startpoint': startpoint,
        'deanchor': deanchor,
        'inspiration_ids': [],
        'required_artifacts': None,
        'followup_candidate_id': None,
        'executor_tier': None,
        'metrics': {'primary': 'score', 'direction': 'min'},
        'rules': ['r'],
        'budget': {'seconds': 120},
        'return_conditions': [],
        'boundaries': [],
    }


class ParadigmBreakTests(unittest.TestCase):
    def test_true_cold_start_deanchor_hides_anchor_startpoint_and_inlines_briefs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            disc = root / 'DISCUSSIONS_BRIEF.md'
            diag = root / 'RESIDUAL_DIAGNOSIS.md'
            disc.write_text('# Discussions\nDEAD_END_DELETE_ONE\n', encoding='utf-8')
            diag.write_text('# Residual Diagnosis\nTARGET_SLICE_N730\n', encoding='utf-8')
            cfg = _make_comp_cfg(root, discussions=disc, residual=diag)
            cfg['simulation']['tasks']['t_cold'] = {
                'output': {
                    'schema_version': 1, 'task_id': 't_cold', 'status': 'completed',
                    'conclusion': 'cold start prototype', 'reason': 'ok', 'evidence_level': 'local',
                    'evaluation': {'config': {}, 'results': {'score': 22.15}},
                    'negative_findings': [], 'artifacts': [], 'raw_records': [], 'candidate': None,
                }
            }
            ctrl = Controller(root / 'run', cfg)
            # Auto-created cold-start directory in competition profile
            self.assertTrue((ctrl.root / 'inputs/deanchor_startpoint/COLD_START.md').is_file())
            self.assertTrue((ctrl.root / 'inputs/DISCUSSIONS_BRIEF.md').is_file())
            self.assertTrue((ctrl.root / 'inputs/RESIDUAL_DIAGNOSIS.md').is_file())

            # Dispatch deanchor=True pointing at common inputs/startpoint
            sp = str(ctrl.root / 'inputs/startpoint')
            ctrl.dispatch(_mk_task('t_cold', sp, deanchor=True, family='cold-pinwheel'))
            ctrl.start_pending()
            for proc in ctrl.processes.values():
                proc.wait(timeout=5)

            ws = Path(ctrl.state['tasks']['t_cold']['workspace'])
            # Anchor submission.csv MUST NOT be copied into cold-start workspace!
            self.assertFalse((ws / 'submission.csv').exists())
            self.assertTrue((ws / 'COLD_START.md').is_file())

            spec = read_json(ctrl.root / 'native/t_cold/SPEC.json')
            sp_raw = str(ctrl.root / 'inputs/startpoint')
            sp_res = str((ctrl.root / 'inputs/startpoint').resolve())
            self.assertNotIn(sp_raw, spec['readonly'])
            self.assertNotIn(sp_res, spec['readonly'])
            # Briefs MUST be inlined in prompt, while anchor PRIOR_FINDINGS in startpoint MUST NOT leak!
            self.assertIn('DEAD_END_DELETE_ONE', spec['prompt'])
            self.assertIn('TARGET_SLICE_N730', spec['prompt'])
            self.assertNotIn('ANCHOR_ONLY_NOTE', spec['prompt'])

    def test_headroom_normalized_principle_collapse_triggers_on_micro_gains(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Open-source SOTA ~22.0895, LB #1 target_sota = 22.03995 (remaining gap ~0.04955)
            # 1% closure threshold = ~0.0004955. Three micro-gains of 1e-5 each (~0.02% closure) MUST trigger collapse!
            cfg = _make_comp_cfg(root, target_sota=22.03995, min_closure=0.01)
            ctrl = Controller(root / 'run', cfg)
            sp = str(ctrl.root / 'inputs/startpoint')

            # Seed T0 baseline score
            ctrl.state['candidates'].append({
                'id': 't0-baseline', 'task_id': 't0-baseline', 'source': 'host_qualified_startpoint',
                'family': 'baseline', 'deanchored': False,
                'return': {'evaluation': {'results': {'score': 22.08950}}},
            })

            # Simulate 3 consecutive anchored tasks with tiny micro-gains (1e-5 each, < 0.03% of remaining gap)
            for idx, sc in enumerate([22.08949, 22.08948, 22.08947], 1):
                tid = f't_micro_{idx}'
                ws = ctrl.root / 'tasks' / tid / 'workspace'
                ws.mkdir(parents=True, exist_ok=True)
                ctrl.state['tasks'][tid] = {
                    'status': 'completed', 'source': sp, 'workspace': str(ws),
                    'deanchor': False, 'task': {'id': tid, 'startpoint': sp, 'deanchor': False, 'line_id': 'slp'},
                }
                ctrl.state['candidates'].append({
                    'id': f'{tid}:1', 'task_id': tid, 'family': 'slp', 'deanchored': False,
                    'candidate_sha256': f'sha_{idx}',
                    'return': {'status': 'completed', 'evaluation': {'results': {'score': sc}}},
                })

            health = ctrl._exploration_health()
            self.assertEqual(health['anchor_no_gain_streak'], 3)
            self.assertEqual(health['micro_gain_count'], 3)
            self.assertTrue(health['principle_collapse'])
            self.assertTrue(health['dual_island_gate_active'])
            self.assertAlmostEqual(health['remaining_gap'], 22.08947 - 22.03995, places=5)

            # Dual-island gate MUST reject a 4th anchored dispatch!
            with self.assertRaisesRegex(ValueError, 'PRINCIPLE_COLLAPSE'):
                ctrl._validate_dual_island_dispatch({
                    'action': 'dispatch',
                    'tasks': [{'id': 't4', 'startpoint': sp, 'deanchor': False}],
                })
            # Allowing a deanchor=True task passes the gate
            ctrl._validate_dual_island_dispatch({
                'action': 'dispatch',
                'tasks': [{'id': 't4', 'startpoint': sp, 'deanchor': True}],
            })

            # Now simulate a genuine breakthrough (>1% gap closure, e.g. -0.002 -> ~4% closure): streak MUST reset to 0!
            tid_big = 't_big'
            ws_big = ctrl.root / 'tasks' / tid_big / 'workspace'
            ws_big.mkdir(parents=True, exist_ok=True)
            ctrl.state['tasks'][tid_big] = {
                'status': 'completed', 'source': sp, 'workspace': str(ws_big),
                'deanchor': False, 'task': {'id': tid_big, 'startpoint': sp, 'deanchor': False, 'line_id': 'new-fam'},
            }
            ctrl.state['candidates'].append({
                'id': 't_big:1', 'task_id': tid_big, 'family': 'new-fam', 'deanchored': False,
                'candidate_sha256': 'sha_big',
                'return': {'status': 'completed', 'evaluation': {'results': {'score': 22.08740}}},
            })
            health2 = ctrl._exploration_health()
            self.assertEqual(health2['anchor_no_gain_streak'], 0)
            self.assertFalse(health2['principle_collapse'])
            self.assertGreater(health2['last_gap_closure_pct'], 4.0)

    def test_director_session_reuse_pushes_new_external_research_archive_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_cfg(root, reuse=True)
            cfg['simulation']['decisions'] = {
                '0': {'output': {'id': 'd0', 'action': 'wait', 'based_on_revision': 0, 'reason': 'ok', 'evidence_refs': []}},
                '1': {'output': {'id': 'd1', 'action': 'wait', 'based_on_revision': 1, 'reason': 'ok', 'evidence_refs': []}},
            }
            ctrl = Controller(root / 'run', cfg)
            # First director turn (fresh session)
            ctrl.start_director()
            for proc in ctrl.processes.values():
                proc.wait(timeout=5)
            d0 = ctrl.state['director']
            work = d0['workspace'] if 'workspace' in d0 else str(ctrl.root / 'director/workspace')
            # Simulate completed session state after turn 0 (with empty seen_research_ids)
            ctrl.state['director_session'] = {
                'session': d0['session'],
                'turns': 1,
                'last_revision': 0,
                'seen_candidate_ids': [],
                'seen_research_ids': [],
                'task_sigs': {},
                'research_count': 0,
                'model': 'sim-director',
                'auth_mode': 'chatgpt',
                'workspace': str(ctrl.root / 'director/workspace'),
                'last_input_tokens': 20000,
                'max_input_tokens': 20000,
                'model_context_window': 872000,
                'compaction_count': 0,
                'compacted_in_turn': False,
            }
            ctrl.state['revision'] = 1

            # External job appends a new research report into live/research/INDEX.json without touching async_research_jobs
            r_dir = ctrl.root / 'live/research'
            r_dir.mkdir(parents=True, exist_ok=True)
            rep = r_dir / 'prior-art-santa2025.md'
            rep.write_text('# Santa 2025 Prior Art\nSparrow + GLS.\n', encoding='utf-8')
            write_json(r_dir / 'INDEX.json', {
                'schema_version': 1,
                'items': [{
                    'id': 'prior-art-santa2025',
                    'question': 'Prior art for packing squares',
                    'report_file': 'prior-art-santa2025.md',
                    'report_path': str(rep),
                    'summary_lines': ['Sparrow GLS + Billiard + n+-1 ripple'],
                }],
            })

            ctrl.start_director()
            for proc in ctrl.processes.values():
                proc.wait(timeout=5)
            spec1 = read_json(ctrl.root / 'native/director-1/SPEC.json')
            self.assertIn('"delta_update": true', spec1['prompt'])
            self.assertIn('prior-art-santa2025', spec1['prompt'])
            self.assertIn('new_research_ids', spec1['prompt'])
            self.assertIn('Sparrow GLS + Billiard', spec1['prompt'])


if __name__ == '__main__':
    unittest.main()
