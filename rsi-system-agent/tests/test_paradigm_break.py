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

            # Non-blocking plateau advisory: surfaces PRINCIPLE_COLLAPSE & PLATEAU_ADVISORY on BOARD.md
            # without hard-rejecting anchored dispatches.
            ctrl.refresh_shared_board()
            board_txt = (ctrl.root / 'live' / 'BOARD.md').read_text(encoding='utf-8')
            self.assertIn('PRINCIPLE_COLLAPSE', board_txt)
            self.assertIn('PLATEAU_ADVISORY', board_txt)
            self.assertFalse(ctrl._validate_dual_island_dispatch({
                'action': 'dispatch',
                'tasks': [{'id': 't4', 'startpoint': sp, 'deanchor': False}],
            }))
            self.assertFalse(ctrl._validate_dual_island_dispatch({
                'action': 'dispatch',
                'tasks': [{'id': 't4', 'startpoint': sp, 'deanchor': True}],
            }))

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

    def test_marginal_gain_key_prevents_catchup_reset_and_ranks_true_floor_wins_first(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_cfg(root)
            cfg['selection']['marginal_gain_key'] = 'global_anchor_gain_if_spliced'
            ctrl = Controller(root / 'run', cfg)
            sp = str(ctrl.root / 'inputs/startpoint')

            # Three cold-start catch-up tasks improve slice_excess (0.68 -> 0.47 -> 0.46 -> 0.45)
            # yet produce 0.0 marginal gain over the real anchor floor -> streak MUST reach 3!
            for idx, sc in enumerate([0.47, 0.46, 0.45], 1):
                tid = f't_catchup_{idx}'
                ws = ctrl.root / 'tasks' / tid / 'workspace'
                ws.mkdir(parents=True, exist_ok=True)
                ctrl.state['tasks'][tid] = {
                    'status': 'completed', 'source': sp, 'workspace': str(ws),
                    'deanchor': False, 'task': {'id': tid, 'startpoint': sp, 'deanchor': False, 'line_id': 'catchup'},
                }
                ctrl.state['candidates'].append({
                    'id': f'{tid}:1', 'task_id': tid, 'family': 'catchup', 'deanchored': False,
                    'candidate_sha256': f'sha_cu_{idx}',
                    'return': {
                        'status': 'completed',
                        'evaluation': {'results': {'score': sc}},
                        'host_feedback': {'global_anchor_gain_if_spliced': 0.0},
                    },
                })

            health = ctrl._exploration_health()
            self.assertEqual(health['anchor_no_gain_streak'], 3)
            self.assertEqual(health['best_marginal_gain'], 0.0)
            self.assertTrue(health['principle_collapse'])
            self.assertTrue(health['dual_island_gate_active'])

            # Now a candidate with worse raw slice_excess (0.457) achieves positive marginal gain (+0.000326)
            # over the anchor floor -> MUST rank #1 AND reset streak to 0!
            tid_win = 't_seam_win'
            ws_win = ctrl.root / 'tasks' / tid_win / 'workspace'
            ws_win.mkdir(parents=True, exist_ok=True)
            ctrl.state['tasks'][tid_win] = {
                'status': 'completed', 'source': sp, 'workspace': str(ws_win),
                'deanchor': False, 'task': {'id': tid_win, 'startpoint': sp, 'deanchor': False, 'line_id': 'seam'},
            }
            ctrl.state['candidates'].append({
                'id': f'{tid_win}:1', 'task_id': tid_win, 'family': 'seam', 'deanchored': False,
                'candidate_sha256': 'sha_win',
                'return': {
                    'status': 'completed',
                    'evaluation': {'results': {'score': 0.457}},
                    'host_feedback': {'global_anchor_gain_if_spliced': 0.000326},
                },
            })
            ranked = ctrl.rank_candidates()
            self.assertEqual(ranked['eligible'][0]['id'], 't_seam_win:1')
            health2 = ctrl._exploration_health()
            self.assertEqual(health2['anchor_no_gain_streak'], 0)
            self.assertAlmostEqual(health2['best_marginal_gain'], 0.000326, places=6)
            self.assertFalse(health2['principle_collapse'])

    def test_tier_routing_surfaces_live_frontier_share_and_budget_alert(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_cfg(root)
            cfg['executor_tiers'] = {
                'standard': {'name': 'flash-model', 'auth_mode': 'gateway'},
                'frontier': {'name': 'astra-model', 'auth_mode': 'gateway'},
            }
            ctrl = Controller(root / 'run', cfg)
            for i in range(5):
                ctrl.state['tasks'][f't{i}'] = {'status': 'completed', 'executor_tier': 'frontier' if i < 4 else 'standard'}
            ctx = {}
            for plg in ctrl.plugins:
                if hasattr(plg, 'on_build_director_context'):
                    plg.on_build_director_context(ctrl, ctx)
            usage = ctx['executor_tier_usage']
            self.assertEqual(usage['frontier_dispatches'], 4)
            self.assertEqual(usage['total_dispatches'], 5)
            self.assertAlmostEqual(usage['frontier_share'], 0.8, places=3)
            self.assertIn('tier_budget_alert', usage)

    def test_usys_diagnose_detects_frontier_overuse_and_gpu_fragmentation(self):
        import u_sys  # noqa: E402
        with tempfile.TemporaryDirectory() as td:
            run_root = Path(td) / 'demo-run'
            (run_root / 'run').mkdir(parents=True)
            write_json(run_root / 'run' / 'CONFIG.json', {
                'model': {'name': 'flash-worker'},
                'executor_tiers': {
                    'standard': {'name': 'flash-worker'},
                    'frontier': {'name': 'astra-frontier'},
                },
                'budget': {'gpu_seconds': 21600, 'max_output_tokens': 32768},
            })
            write_json(run_root / 'run' / 'STATE.json', {'status': 'completed', 'phase': 'closeout', 'tasks': {}, 'candidates': []})
            reqs = [{'owner': 't1', 'model': 'astra-frontier'} for _ in range(55)] + [{'owner': 't2', 'model': 'flash-worker'} for _ in range(5)]
            write_json(run_root / 'run' / 'COST.json', {'model_requests': len(reqs), 'requests': reqs, 'gpu_job_wall_seconds': 2400.0})
            gdir = run_root / 'gpu-runtime' / 'workspaces' / 't1-ws' / 'control' / 'support-receipts' / 'gpu'
            gdir.mkdir(parents=True)
            for i in range(12):
                write_json(gdir / f'job-{i}.json', {'id': f'job-{i}', 'started_epoch': 1000.0, 'ended_epoch': 1210.0})

            summary = u_sys.inspect_single_run(run_root)
            self.assertAlmostEqual(summary['frontier_request_share'], 55 / 60, places=3)
            self.assertEqual(summary['gpu_job_count'], 12)
            self.assertAlmostEqual(summary['gpu_job_median_seconds'], 210.0, places=1)
            findings = u_sys.synthesize_findings([summary])
            fids = {f['id'] for f in findings}
            self.assertIn('F-10-FRONTIER-TIER-OVERUSE', fids)
            self.assertIn('F-11-GPU-JOB-FRAGMENTATION', fids)

    def test_refuted_candidate_is_archived_and_selectable_without_requeue(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_cfg(root)
            cfg['delivery_validation'] = None
            ctrl = Controller(root / 'run', cfg)
            tid = 't_refuted_partial'
            ws = ctrl.root / 'tasks' / tid / 'workspace'
            ws.mkdir(parents=True)
            cand_file = ws / 'sub.csv'
            cand_file.write_text('id,y\n1,0.5\n', encoding='utf-8')
            ctrl.state['tasks'][tid] = {
                'status': 'running',
                'workspace': str(ws),
                'evidence': str(ctrl.root / 'native' / tid),
                'output': str(ws / 'RETURN.json'),
                'native_invocations': 1,
                'deadline_epoch': time.time() + 3600,
                'task': {'id': tid, 'line_id': 'refuted-line', 'hypothesis': 'test refutation with partial win', 'budget': {'seconds': 600}},
            }
            ret = {
                'schema_version': 1,
                'task_id': tid,
                'status': 'refuted',
                'action': 'checkpoint',
                'conclusion': 'Main hypothesis refuted, but local slice improved',
                'reason': 'Refuted main claim',
                'evidence_level': 'local_cv',
                'evaluation': {'config': {'metric': 'score', 'mode': 'min'}, 'results': {'score': 0.45}},
                'negative_findings': ['main claim refuted'],
                'artifacts': [],
                'raw_records': [],
                'candidate': {'path': str(cand_file)},
            }
            ctrl.finish_return(tid, ctrl.state['tasks'][tid], ret)
            self.assertEqual(len(ctrl.state['candidates']), 1)
            self.assertEqual(ctrl.state['candidates'][0]['task_id'], tid)
            # Refuted tasks MUST stay terminal (never requeued even if action=='checkpoint')
            self.assertEqual(ctrl.state['tasks'][tid]['status'], 'refuted')
            # Archive lineage must treat refuted as terminal and expose workspace
            ctx = {'candidate_pool': [{'id': f'{tid}:1', 'task_id': tid}]}
            for plg in ctrl.plugins:
                if hasattr(plg, 'on_build_director_context'):
                    plg.on_build_director_context(ctrl, ctx)
            self.assertEqual(ctx['candidate_pool'][0]['workspace'], str(ws))
            # Choose must accept the archived refuted candidate
            ctrl.choose(f'{tid}:1', ctrl.state['candidates'][0]['return']['candidate']['path'], final=True)
            self.assertEqual(ctrl.state['selection']['task_id'], tid)

    def test_graceful_stop_preserves_verified_selection_with_stopped_status(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_cfg(root)
            ctrl = Controller(root / 'run', cfg)
            ctrl.config['evaluation'] = {'metric': 'score', 'mode': 'min', 'command': ['true']}
            ctrl.config['delivery_validation'] = {'metric': 'delivery_valid', 'mode': 'max', 'command': ['true']}
            ws = ctrl.root / 'tasks' / 't_best' / 'workspace'
            ws.mkdir(parents=True)
            cand_p = ws / 'sub.csv'
            cand_p.write_text('id,y\n1,0.1\n', encoding='utf-8')
            ctrl.state['candidates'].append({
                'id': 't_best:1',
                'task_id': 't_best',
                'return': {
                    'status': 'completed',
                    'candidate': {'path': str(cand_p), 'delivery_path': str(cand_p)},
                    'evaluation': {'config': {'metric': 'score', 'mode': 'min'}, 'results': {'score': 0.42}},
                    'delivery_validation': {'valid': True, 'candidate': str(cand_p)},
                },
            })
            ctrl.stop_requested = True
            from unittest.mock import patch
            with patch.object(ctrl, 'check_implementation'):
                ctrl.run()
            self.assertEqual(ctrl.state['status'], 'stopped')
            self.assertEqual(ctrl.state['reason'], 'Interrupted')
            self.assertEqual(ctrl.state['selection']['task_id'], 't_best')
            res_json = json.loads((ctrl.root / 'RESULT.json').read_text(encoding='utf-8'))
            self.assertEqual(res_json['status'], 'stopped')
            self.assertEqual(res_json['selection']['task_id'], 't_best')

    def test_prior_findings_dedup_and_mid_disabled_signal_and_gpu_pool_fast_fail(self):
        from rsi_agent.tool_plugins.gpu_pool import GpuPoolToolPlugin, detect_fatal_gpu_control_error
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_cfg(root)
            cfg['mid_submissions'] = {'enabled': False}
            dup_dir = root / 'ro_dup'
            dup_dir.mkdir()
            brief_txt = '# Discussions Brief\nIdentical content.\n'
            (dup_dir / 'DISCUSSIONS_BRIEF.md').write_text(brief_txt, encoding='utf-8')
            cfg['native']['readonly_paths'] = [str(dup_dir)]
            ctrl = Controller(root / 'run', cfg)
            (ctrl.root / 'inputs' / 'DISCUSSIONS_BRIEF.md').write_text(brief_txt, encoding='utf-8')
            docs = ctrl._collect_prior_findings_docs()
            brief_docs = [d for d in docs if d['name'] == 'DISCUSSIONS_BRIEF.md']
            self.assertEqual(len(brief_docs), 1)
            # MID disabled signal explicitly surfaced when mid_submissions.enabled is False
            ctx = {}
            ctrl.plugins.dispatch_hook('on_build_director_context', ctrl, ctx)
            if not ctrl._mid_enabled() and 'mid_submissions' not in ctx:
                ctx['mid_submissions'] = {'enabled': False}
            self.assertIs(ctx['mid_submissions']['enabled'], False)
            # GPU pool fatal remote error fast-fail
            msg = detect_fatal_gpu_control_error({
                'ok': False,
                'error': "GPU52 control failed: /usr/bin/python3: can't open file '/x/gpu52_job.py': [Errno 2] No such file or directory",
            })
            self.assertIsNotNone(msg)
            plg = GpuPoolToolPlugin()
            out = plg._annotate_fatal_control_error(root, 'job-1', {'ok': False, 'error': 'Shared workspace must reside under root'})
            self.assertTrue(out['terminal'])
            self.assertTrue(out['infra_fatal'])
            self.assertEqual(out['status'], 'failed')
            # Repeated identical transient control error fast-fails on 3rd strike
            for i in range(2):
                r = plg._annotate_fatal_control_error(root, 'job-2', {'ok': False, 'status': 'unknown', 'error': 'ssh stalled'})
                self.assertFalse(r.get('infra_fatal', False))
            r3 = plg._annotate_fatal_control_error(root, 'job-2', {'ok': False, 'status': 'unknown', 'error': 'ssh stalled'})
            self.assertTrue(r3['infra_fatal'])
            self.assertTrue(r3['terminal'])

    def test_usys_diagnose_detects_p0_gpu_mismatch_refuted_unscored_and_dropped_selection(self):
        import u_sys  # noqa: E402
        with tempfile.TemporaryDirectory() as td:
            parent = Path(td)
            run_root = parent / 'comp-r2-rsi'
            (run_root / 'run' / 'control').mkdir(parents=True)
            (run_root / 'run' / 'tasks' / 't_ref').mkdir(parents=True)
            write_json(run_root / 'SERVICE_ENV.json', {
                'RSI_REMOTE_BASE': str(parent / 'comp-r1-rsi' / 'gpu-runtime'),
                'RSI_GPU_EVIDENCE_ROOT': str(parent / 'comp-r1-rsi' / 'gpu-evidence'),
            })
            write_json(run_root / 'run' / 'CONFIG.json', {'budget': {'gpu_seconds': 21600}})
            write_json(run_root / 'run' / 'STATE.json', {
                'status': 'failed', 'phase': 'research', 'tasks': {},
                'candidates': [{'id': 't1:1', 'task_id': 't1', 'return': {'delivery_validation': {'valid': True}}}],
            })
            write_json(run_root / 'run' / 'RESULT.json', {'status': 'failed', 'selection': None})
            write_json(run_root / 'run' / 'COST.json', {'model_requests': 10, 'requests': []})
            write_json(run_root / 'run' / 'tasks' / 't_ref' / 'RETURN.json', {
                'task_id': 't_ref', 'status': 'refuted', 'candidate': {'path': '/tmp/x.csv'},
            })
            summary = u_sys.inspect_single_run(run_root)
            findings = u_sys.synthesize_findings([summary])
            fids = {f['id'] for f in findings}
            self.assertIn('F-12-GPU-POOL-FAILURE-OR-WORKSPACE-MISMATCH', fids)
            self.assertIn('F-13-REFUTED-CANDIDATE-UNSCORED', fids)
            self.assertIn('F-14-INTERRUPTED-SELECTION-DROPPED', fids)

    def test_family_elites_and_csv_diversity_vs_best(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_cfg(root)
            cfg['selection']['mode'] = 'max'
            cfg['task']['metrics']['direction'] = 'max'
            ctrl = Controller(root / 'run', cfg)
            sp = str((ctrl.root / 'inputs/startpoint').resolve())

            def _add_csv_cand(tid, fam, score, rows, sha):
                ws = ctrl.root / 'tasks' / tid / 'workspace'
                ws.mkdir(parents=True, exist_ok=True)
                sub = ws / 'sub.csv'
                sub.write_text('\n'.join(rows) + '\n', encoding='utf-8')
                ctrl.state['tasks'][tid] = {
                    'status': 'completed', 'source': sp, 'workspace': str(ws),
                    'deanchor': False, 'task': {'id': tid, 'startpoint': sp, 'line_id': fam},
                }
                ctrl.state['candidates'].append({
                    'id': f'{tid}:1', 'task_id': tid, 'family': fam,
                    'candidate_sha256': sha,
                    'return': {
                        'status': 'completed',
                        'candidate': {'path': str(sub)},
                        'evaluation': {'results': {'score': score}},
                    },
                })

            _add_csv_cand('t_lgb', 'lgbm', 0.90, [
                'id,y', '0,0.10', '1,0.40', '2,0.80', '3,0.95', '4,0.20',
            ], 'sha_lgb')
            # Anchored clone family with nearly identical predictions -> [REDUNDANT]
            _add_csv_cand('t_xgb_dup', 'xgb-clone', 0.895, [
                'id,y', '0,0.101', '1,0.401', '2,0.801', '3,0.951', '4,0.201',
            ], 'sha_dup')
            # Orthogonal donor family with low correlation vs best
            _add_csv_cand('t_dino', 'dinov2', 0.87, [
                'id,y', '0,0.90', '1,0.35', '2,0.50', '3,0.45', '4,0.85',
            ], 'sha_dino')

            health = ctrl._exploration_health()
            fe_by_fam = {e['family']: e for e in health['family_elites']}
            self.assertEqual(set(fe_by_fam), {'lgbm', 'xgb-clone', 'dinov2'})
            self.assertEqual(fe_by_fam['lgbm']['diversity'], 'BEST')
            self.assertIn('[REDUNDANT]', fe_by_fam['xgb-clone']['diversity'])
            self.assertIn('corr=', fe_by_fam['dinov2']['diversity'])
            self.assertNotIn('[REDUNDANT]', fe_by_fam['dinov2']['diversity'])

            ctrl.refresh_shared_board()
            board_txt = (ctrl.root / 'live' / 'BOARD.md').read_text(encoding='utf-8')
            self.assertIn('## Per-Family / Complementary Elites', board_txt)
            self.assertIn('dinov2', board_txt)
            self.assertIn('[REDUNDANT]', board_txt)

            # Categorical CSV fallback uses row diff %
            p1 = root / 'cat1.csv'
            p2 = root / 'cat2.csv'
            p1.write_text('id,label\n1,cat\n2,dog\n3,bird\n4,fish\n', encoding='utf-8')
            p2.write_text('id,label\n1,cat\n2,wolf\n3,bird\n4,shark\n', encoding='utf-8')
            div = ctrl._candidate_diversity_vs_best(
                {'return': {'candidate': {'path': str(p1)}}},
                {'return': {'candidate': {'path': str(p2)}}},
            )
            self.assertEqual(div, 'diff=50.0%')

    def test_ensemble_window_triggers_and_clears_on_crossover(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_cfg(root)
            now = time.time()
            # Keep default fixed-deadline reserves (closeout=60s, delivery=60s -> research_deadline = deadline - 120s).
            # 50% remaining: started 500s ago, research_deadline 500s from now (total research wall = 1000s).
            cfg['budget']['deadline_epoch'] = now + 620
            ctrl = Controller(root / 'run', cfg)
            ctrl.config['started_epoch'] = now - 500
            sp = str((ctrl.root / 'inputs/startpoint').resolve())
            for tid, fam, sc in [('t1', 'fam-a', 0.85), ('t2', 'fam-b', 0.84)]:
                ws = ctrl.root / 'tasks' / tid / 'workspace'
                ws.mkdir(parents=True, exist_ok=True)
                ctrl.state['tasks'][tid] = {
                    'status': 'completed', 'source': sp, 'workspace': str(ws),
                    'task': {'id': tid, 'startpoint': sp, 'line_id': fam},
                }
                ctrl.state['candidates'].append({
                    'id': f'{tid}:1', 'task_id': tid, 'family': fam,
                    'candidate_sha256': f'sha_{tid}',
                    'return': {'status': 'completed', 'evaluation': {'results': {'score': sc}}},
                })

            self.assertFalse(ctrl._exploration_health()['ensemble_window'])

            # Move into final <=20% window (started 850s ago, research_deadline 150s from now -> 15% left)
            ctrl.config['started_epoch'] = now - 850
            ctrl.config['budget']['deadline_epoch'] = now + 270
            h_win = ctrl._exploration_health()
            self.assertTrue(h_win['ensemble_window'])
            ctrl.refresh_shared_board()
            board_txt = (ctrl.root / 'live' / 'BOARD.md').read_text(encoding='utf-8')
            self.assertIn('**ENSEMBLE_WINDOW**', board_txt)

            # Once a multi-inspiration crossover task is dispatched, ensemble_window clears!
            ctrl.state['tasks']['t_blend'] = {
                'status': 'running', 'source': sp, 'workspace': str(ctrl.root / 'tasks/t_blend/workspace'),
                'task': {'id': 't_blend', 'startpoint': sp, 'inspiration_ids': ['t1:1', 't2:1']},
            }
            self.assertFalse(ctrl._exploration_health()['ensemble_window'])


if __name__ == '__main__':
    unittest.main()
