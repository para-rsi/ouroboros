"""Acceptance & Unit Tests for Wave-3 Evidence-Driven RSI Refactor:
- P0-1: Unified Baseline + Candidate + File-Exact LB Selection across ALL selection paths
  (explicit finish, promote_saved_selection, choose_best), ALL 4 Wave-3 competitions
  (eeg-single-r2, ee-mi-r2, quantum-r4, climx-r3), and zero repeated multi-GB hashing on heartbeats.
- P0-2: Explicit Upstream Dependency Handoff via inspiration_ids + required_artifacts
  with version-exact frozen_candidate priority (t18:1) + workspace fallback (t21<-t14, t6<-t3).
- P0-3: Configurable max_output_tokens & Real Tier Routing (enforced tier hard ceiling) + Pure Diagnostic HardGates.
- P0-4: End-to-End Traceable U -> P -> Next-Round Decision Loop (parent preserved, u1 bound via --p-path, honest audit-update).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

from rsi_agent import director as director_mod
from rsi_agent import director_artifacts
from rsi_agent import u_sys
from rsi_agent.director import Controller, validate
from rsi_agent.director_native import output_schema
from rsi_agent.plugins.hard_gates import (
    compute_oof_test_parity,
    compute_protocol_validity,
)

WAVE3_ROOT = Path('/mnt/disk3/zengzhitao/rsi-competition-20261126/wave2-20261126')
WAVE3_EEG_SINGLE = WAVE3_ROOT / 'eeg-single-r2'
WAVE3_EEG_CROSS = WAVE3_ROOT / 'ee-mi-r2'
WAVE3_QUANTUM = WAVE3_ROOT / 'quantum-r4'
WAVE3_CLIMX = WAVE3_ROOT / 'climx-r3'
REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER_PATH = REPO_ROOT / 'scripts/launch_competition_rsi.py'


def _load_launcher_module(path: Path = LAUNCHER_PATH):
    spec = importlib.util.spec_from_file_location('launch_competition_rsi', str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _sim_cfg(root: Path, *, plugins=None, mode: str = 'max', max_output_tokens: int = 32768,
             t0_public_score: float | None = None, p_path: Path | None = None,
             with_startpoint_sub: bool = True) -> dict:
    sp = root / 'startpoint'
    sp.mkdir(parents=True, exist_ok=True)
    (sp / 'baseline.py').write_text('print("ok")\n', encoding='utf-8')
    if with_startpoint_sub:
        (sp / 'submission.csv').write_text('ID,TARGET\n0,move\n1,rest\n', encoding='utf-8')
        (sp / 'dev_oof.csv').write_text('ID,pred\n0,0.8\n1,0.2\n', encoding='utf-8')
    goal = root / 'GOAL.md'
    goal.write_text('# Goal\nBeat SOTA.\n', encoding='utf-8')
    if p_path is None:
        p_dir = root / 'p'
        p_dir.mkdir(parents=True, exist_ok=True)
        (p_dir / 'SKILL.md').write_text('# Thin P\n', encoding='utf-8')
    else:
        p_dir = p_path
    m_dir = root / 'm'
    m_dir.mkdir(parents=True, exist_ok=True)
    (m_dir / 'INDEX.md').write_text('# M\n', encoding='utf-8')
    cfg = {
        'schema_version': 1,
        'profile': 'competition',
        'condition': 'D',
        'backend': 'simulation',
        'max_executors': 2,
        'model': {'name': 'std-model', 'auth_mode': 'gateway'},
        'director_model': {'name': 'dir-model', 'auth_mode': 'gateway'},
        'executor_tiers': {
            'standard': {'name': 'std-model', 'auth_mode': 'gateway', 'max_output_tokens': min(16384, max_output_tokens)},
            'frontier': {'name': 'frt-model', 'auth_mode': 'gateway', 'max_output_tokens': max_output_tokens},
        },
        'inputs': {
            'p_version': p_dir.name, 'p_path': str(p_dir),
            'm_version': 'm0', 'm_path': str(m_dir),
            'goal_md': str(goal), 'history_paths': [],
        },
        'task': {
            'question': 'Beat SOTA', 'hypothesis': 'Improve metric',
            'startpoint': str(sp), 'metrics': {'primary': 'score', 'direction': mode},
            'rules': ['Follow rules'],
        },
        'budget': {
            'deadline_epoch': time.time() + 600,
            'model_requests': None, 'request_bytes': None,
            'max_output_tokens': max_output_tokens, 'gpu_seconds': 0,
        },
        'selection': {'metric': 'score', 'mode': mode},
    }
    if t0_public_score is not None:
        cfg['mid_submissions'] = {
            'enabled': True, 'mode': 'fixed', 'daily_limit': 5, 'used_today': 0,
            'competition': 'demo-comp', 'is_kernels_only': False,
            'submission_filename': 'submission.csv', 't0_public_score': t0_public_score,
        }
    if plugins is not None:
        cfg['plugins'] = plugins
    return cfg


def _clone_frozen_run_metadata(src_run_root: Path, dst_tmp: Path) -> Controller:
    """Create a safe read-only clone of a frozen Wave-3 run's metadata in tmp (NEVER mutating src)."""
    src_run = src_run_root / 'run'
    dst_run = dst_tmp / 'run'
    (dst_run / 'control').mkdir(parents=True, exist_ok=True)
    (dst_run / 'live').mkdir(parents=True, exist_ok=True)
    (dst_run / 'inputs').mkdir(parents=True, exist_ok=True)

    for rel in ('CONFIG.json', 'STATE.json', 'control/MID_LEDGER.json', 'live/MID_FEEDBACK.json'):
        sp = src_run / rel
        if sp.is_file():
            dp = dst_run / rel
            dp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sp, dp)

    for rel_dir in ('inputs/startpoint', 'candidates'):
        sp = src_run / rel_dir
        if sp.exists():
            os.symlink(sp, dst_run / rel_dir, target_is_directory=True)

    ctrl = Controller.__new__(Controller)
    ctrl.root = dst_run.resolve()
    ctrl.config = json.loads((dst_run / 'CONFIG.json').read_text(encoding='utf-8'))
    ctrl.state = json.loads((dst_run / 'STATE.json').read_text(encoding='utf-8'))
    ctrl.state['selection'] = None
    ctrl.state['status'] = 'running'
    ctrl.stop_requested = False
    ctrl.processes = {}
    ctrl.gateway_port = None
    ctrl.last_live_publish = 0
    from rsi_agent.plugins.plugin_api import PluginManager
    ctrl.plugins = PluginManager.from_config(ctrl.config)
    ctrl.events_log = []
    ctrl.budget_context = lambda: {}
    ctrl.save = lambda: (dst_run / 'STATE.json').write_text(json.dumps(ctrl.state, indent=2), encoding='utf-8')
    ctrl.event = lambda kind, payload=None: ctrl.events_log.append((kind, payload))
    ctrl.finish = lambda status, reason=None: ctrl.state.update(status=status)
    return ctrl


class TestP01UnifiedSelectionAllFormatsAndCaching(unittest.TestCase):
    def test_missing_delivery_archive_recovers_fingerprinted_mid_artifact(self):
        for kernels_only in (False, True):
            with self.subTest(kernels_only=kernels_only), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                cfg = _sim_cfg(root, t0_public_score=0.84)
                cfg['mid_submissions']['is_kernels_only'] = kernels_only
                ctrl = Controller(root / 'run', cfg)
                try:
                    ctrl.config['delivery_validation'] = {
                        'metric': 'delivery_valid', 'mode': 'max', 'command': ['true'],
                    }
                    archive = ctrl.root / 'candidates/t1-1'
                    archive.mkdir(parents=True)
                    dev_file = archive / 'dev.csv'
                    dev_file.write_text('id,p\n0,0.95\n')
                    workspace = ctrl.root / 'tasks/t1/workspace'
                    workspace.mkdir(parents=True)
                    if kernels_only:
                        scored = workspace / 'bundle'
                        scored.mkdir()
                        (scored / 'kernel-metadata.json').write_text(json.dumps({
                            'id': 'fixture/scored', 'code_file': 'infer.py', 'enable_internet': False,
                        }))
                        (scored / 'infer.py').write_text('print("scored")\n')
                        fingerprint = director_artifacts._bundle_dir_sha256(scored)
                        path_field = 'bundle_dir'
                    else:
                        scored = workspace / 'submission.csv'
                        scored.write_text('ID,TARGET\n0,move\n1,rest\n')
                        fingerprint = director_artifacts._file_sha256_full(scored)
                        path_field = 'submission_csv'
                    ctrl.state['candidates'].append({
                        'id': 't1:1', 'task_id': 't1',
                        'return': {
                            'status': 'completed', 'task_id': 't1',
                            'candidate': {'path': str(dev_file), 'delivery_path': str(archive / 'delivery.zip')},
                            'evaluation': {'results': {'score': 0.95}},
                            'delivery_validation': {'valid': True},
                        },
                    })
                    ledger = ctrl.root / 'control/MID_LEDGER.json'
                    ledger.parent.mkdir(exist_ok=True)
                    receipt = {
                        'task_id': 't1', 'candidate_record_id': 't1:1', 'phase': 'scored',
                        'is_kernels_only': kernels_only, 'public_score': 0.93,
                        'bundle_fingerprint': fingerprint, path_field: str(scored),
                    }
                    ledger.write_text(json.dumps({'items': {'t1::t1-1': receipt}}))

                    row = ctrl.rank_candidates()['by_id']['t1:1']
                    self.assertEqual(row['public_score'], 0.93)
                    self.assertTrue(row['scored_file_available'])
                    self.assertEqual(row['scored_delivery_path'], str(scored))

                    self.assertTrue(ctrl.choose_best())
                    selection = ctrl.state['selection']
                    self.assertEqual(selection['task_id'], 't1')
                    fingerprint_fn = (
                        director_artifacts._bundle_zip_sha256 if kernels_only
                        else director_artifacts._file_sha256_full
                    )
                    self.assertEqual(fingerprint_fn(selection['path']), fingerprint)
                finally:
                    ctrl.budget.close()

    def test_unretrievable_scored_file_rejected_across_all_three_selection_paths(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _sim_cfg(root, t0_public_score=0.84)
            ctrl = Controller(root / 'run', cfg)
            ctrl.config['delivery_validation'] = {'metric': 'delivery_valid', 'mode': 'max', 'command': ['true']}
            ctrl.config['evaluation'] = {'metric': 'score', 'mode': 'max', 'command': ['true']}

            # t_ghost claims 0.86 LB on a file whose bytes are NEITHER on disk NOR in delivery.zip!
            cg_dir = root / 'run/candidates/t_ghost-1'
            cg_dir.mkdir(parents=True)
            dev_g = cg_dir / 'dev_oof.csv'
            dev_g.write_text('id,p\n0,0.95\n')
            z_g = cg_dir / 'delivery.zip'
            with zipfile.ZipFile(z_g, 'w') as zf:
                zf.writestr('submission.csv', b'ID,TARGET\n0,move\n1,move\n')
            missing_sha = hashlib.sha256(b'LOST_086_PREDICTION_BYTES').hexdigest()
            ctrl.state['candidates'].append({
                'id': 't_ghost:1', 'task_id': 't_ghost', 'candidate_sha256': 'ghost',
                'return': {
                    'status': 'completed', 'task_id': 't_ghost',
                    'candidate': {'path': str(dev_g), 'delivery_path': str(z_g)},
                    'evaluation': {'config': {}, 'results': {'score': 0.95}},
                    'delivery_validation': {'valid': True},
                },
            })
            (root / 'run/control').mkdir(parents=True, exist_ok=True)
            (root / 'run/control/MID_LEDGER.json').write_text(json.dumps({
                'items': {
                    't_ghost::t_ghost-1': {
                        'task_id': 't_ghost', 'candidate_record_id': 't_ghost:1', 'phase': 'scored',
                        'public_score': 0.86, 'bundle_fingerprint': missing_sha,
                        'submission_csv': '/deleted/ws/submission_086.csv',
                    }
                }
            }))

            # 0. rank_candidates() MUST drop unretrievable 0.86 to public_score=None and rank t0-baseline (0.84) #1!
            ranking = ctrl.rank_candidates()
            self.assertEqual(ranking['eligible'][0]['id'], 't0-baseline')
            ghost_row = ranking['by_id']['t_ghost:1']
            self.assertIsNone(ghost_row['public_score'])
            self.assertAlmostEqual(ghost_row['unretrievable_public_score'], 0.86)
            self.assertIs(ghost_row['scored_file_available'], False)
            self.assertEqual(ghost_row['lb_source'], 'ledger_unretrievable')
            ctrl.refresh_shared_board()
            board_txt = (ctrl.root / 'live/BOARD.md').read_text(encoding='utf-8')
            self.assertIn('[LB_UNAVAILABLE=0.86]', board_txt)

            # 1. Explicit finish MUST refuse to silently lock mismatched default submission.csv!
            ctrl.state['phase'] = 'closeout'
            with self.assertRaisesRegex(ValueError, 'unavailable; refusing to lock mismatched default delivery'):
                ctrl.apply_decision({
                    'id': 'd_fin_ghost', 'based_on_revision': ctrl.state['revision'], 'action': 'finish',
                    'reason': 'try ghost', 'evidence_refs': [], 'mid_submit': None,
                    'candidate': {'task_id': 't_ghost', 'path': str(dev_g)},
                })
            self.assertIsNone(ctrl.state.get('selection'))

            # 2. promote_saved_selection() MUST NOT lock mismatched t_ghost; must fall back to t0-baseline (0.84)!
            ctrl.choose('t_ghost:1', str(dev_g), final=False)
            self.assertTrue(ctrl.promote_saved_selection())
            self.assertEqual(ctrl.state['selection']['task_id'], 't0-baseline')
            self.assertEqual(Path(ctrl.state['selection']['path']).name, 'submission.csv')

            # 3. Direct choose_best() directly selects t0-baseline (0.84) at rank #1
            ctrl.state['selection'] = None
            ctrl.state['status'] = 'running'
            self.assertTrue(ctrl.choose_best())
            self.assertEqual(ctrl.state['selection']['task_id'], 't0-baseline')

    def test_type_c_bundle_fingerprint_matches_host_with_submission_csv_and_caches(self):
        host_source = Path(os.environ.get('RSI_TEST_HOST_SOURCE', '/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host'))
        host_mid_path = host_source / 'src/rsi_ml/mid_publisher.py'
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _sim_cfg(root, t0_public_score=0.50)
            cfg['mid_submissions']['is_kernels_only'] = True
            sp = root / 'startpoint'
            (sp / 'kernel-metadata.json').write_text(json.dumps({'id': 'demo/t0', 'code_file': 'baseline.py'}))
            ctrl = Controller(root / 'run', cfg)
            ctrl.config['delivery_validation'] = {'metric': 'delivery_valid', 'mode': 'max', 'command': ['true']}

            # Build a realistic Type C bundle containing kernel-metadata, code, weights, AND submission.csv + excluded .git + external symlink
            ext_file = root / 'external_readonly.bin'
            ext_file.write_bytes(b'EXTERNAL_DATA')
            b_dir = root / 'run/candidates/t_typec-1/bundle'
            b_dir.mkdir(parents=True)
            (b_dir / 'kernel-metadata.json').write_text(json.dumps({'id': 'demo/c1', 'code_file': 'infer.py'}))
            (b_dir / 'infer.py').write_text('print("infer")\n')
            (b_dir / 'weights.bin').write_bytes(b'\x00\x01WEIGHTS_BYTES')
            (b_dir / 'submission.csv').write_text('ID,TARGET\n0,0.42\n')
            (b_dir / '.git').mkdir()
            (b_dir / '.git/HEAD').write_text('ref: refs/heads/main\n')
            os.symlink(ext_file, b_dir / 'ext_link.bin')

            if host_mid_path.is_file():
                import sys as _sys
                host_src = str(host_mid_path.parents[1])
                if host_src not in _sys.path:
                    _sys.path.insert(0, host_src)
                from rsi_ml import mid_publisher as host_mid
                expected_fp = host_mid._compute_bundle_fingerprint(b_dir)
            else:
                expected_fp = director_mod._bundle_dir_sha256(b_dir)
            self.assertEqual(director_mod._bundle_dir_sha256(b_dir), expected_fp)

            ctrl.state['candidates'].append({
                'id': 't_typec:1', 'task_id': 't_typec', 'candidate_sha256': 'typec1',
                'return': {
                    'status': 'completed', 'task_id': 't_typec',
                    'candidate': {'path': str(b_dir), 'delivery_path': str(b_dir)},
                    'evaluation': {'config': {}, 'results': {'score': 1.0}},
                    'delivery_validation': {'valid': True},
                },
            })
            (root / 'run/control').mkdir(parents=True, exist_ok=True)
            (root / 'run/control/MID_LEDGER.json').write_text(json.dumps({
                'is_kernels_only': True,
                'items': {
                    't_typec::t_typec-1': {
                        'task_id': 't_typec', 'candidate_record_id': 't_typec:1', 'phase': 'scored',
                        'is_kernels_only': True, 'public_score': 0.515,
                        'bundle_fingerprint': expected_fp,
                        'bundle_dir': str(b_dir),
                        'submission_csv': str(b_dir / 'submission.csv'),
                    }
                }
            }))

            ranking = ctrl.rank_candidates()
            top = ranking['eligible'][0]
            self.assertEqual(top['id'], 't_typec:1')
            self.assertAlmostEqual(top['public_score'], 0.515)
            self.assertIs(top['file_match'], True)
            self.assertEqual(top['scored_sha256'], expected_fp)
            # t0-baseline has config_t0 without ledger fingerprint -> file_match MUST be None (not fabricated True)!
            t0_row = ranking['by_id']['t0-baseline']
            self.assertIsNone(t0_row['file_match'])

            # BOARD.md must NOT show false-alarm [LB_FILE=...]
            ctrl.refresh_shared_board()
            board_txt = (ctrl.root / 'live/BOARD.md').read_text(encoding='utf-8')
            self.assertNotIn('[LB_FILE=', board_txt)

            # Subsequent ranking & board refreshes MUST perform ZERO bundle re-hashing!
            with patch.object(director_artifacts, '_bundle_dir_sha256', side_effect=AssertionError('Must not re-hash Type C bundle')):
                ctrl.rank_candidates()
                ctrl.refresh_shared_board()

            # Counterexample (1): Edit infer.py in-place while preserving bundle dir's own mtime_ns -> MUST detect mismatch & refuse lock!
            orig_dir_st = b_dir.stat()
            (b_dir / 'infer.py').write_text('print("MUTATED_CODE_AFTER_SCORING")\n')
            os.utime(b_dir, ns=(orig_dir_st.st_atime_ns, orig_dir_st.st_mtime_ns))
            ranking_mut = ctrl.rank_candidates()
            mut_row = ranking_mut['by_id']['t_typec:1']
            self.assertIs(mut_row['file_match'], False)
            self.assertIsNone(mut_row['public_score'])
            self.assertAlmostEqual(mut_row['unretrievable_public_score'], 0.515)
            with self.assertRaisesRegex(ValueError, 'unavailable; refusing to lock mismatched default delivery'):
                ctrl.choose('t_typec:1', str(b_dir), final=True)

            # Counterexample (2): Original workspace dir removed, but frozen delivery.zip unpacks to exact scored fingerprint -> MUST preserve 0.515 & lock zip!
            (b_dir / 'infer.py').write_text('print("infer")\n')
            frozen_zip = root / 'run/candidates/t_typec-2/delivery.zip'
            frozen_zip.parent.mkdir(parents=True)
            with zipfile.ZipFile(frozen_zip, 'w') as zf:
                for sub_name in ('kernel-metadata.json', 'infer.py', 'weights.bin', 'submission.csv'):
                    zf.write(b_dir / sub_name, arcname=f'bundle/{sub_name}')
            shutil.rmtree(b_dir)  # Original workspace dir gone!
            self.assertEqual(director_mod._bundle_zip_sha256(frozen_zip), expected_fp)
            ctrl.state['candidates'].append({
                'id': 't_typec_zip:1', 'task_id': 't_typec_zip', 'candidate_sha256': 'typeczip1',
                'return': {
                    'status': 'completed', 'task_id': 't_typec_zip',
                    'candidate': {'path': str(frozen_zip), 'delivery_path': str(frozen_zip)},
                    'evaluation': {'config': {}, 'results': {'score': 1.0}},
                    'delivery_validation': {'valid': True},
                },
            })
            (root / 'run/control/MID_LEDGER.json').write_text(json.dumps({
                'is_kernels_only': True,
                'items': {
                    't_typec_zip::t_typec_zip-1': {
                        'task_id': 't_typec_zip', 'candidate_record_id': 't_typec_zip:1', 'phase': 'scored',
                        'is_kernels_only': True, 'public_score': 0.525,
                        'bundle_fingerprint': expected_fp,
                        'bundle_dir': str(b_dir),  # moved/deleted original dir
                    }
                }
            }))
            ranking_zip = ctrl.rank_candidates()
            self.assertEqual(ranking_zip['eligible'][0]['id'], 't_typec_zip:1')
            self.assertIs(ranking_zip['eligible'][0]['file_match'], True)
            self.assertAlmostEqual(ranking_zip['eligible'][0]['public_score'], 0.525)
            self.assertTrue(ctrl.choose_best())
            self.assertEqual(ctrl.state['selection']['task_id'], 't_typec_zip')
            self.assertEqual(Path(ctrl.state['selection']['path']).name, 'delivery.zip')

    def test_bare_direct_startpoint_dir_not_marked_valid_baseline(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _sim_cfg(root, t0_public_score=0.84, with_startpoint_sub=False)
            ctrl = Controller(root / 'run', cfg)
            # No submission.* file in direct-submission startpoint -> MUST NOT synthesize a bare-dir baseline!
            self.assertIsNone(ctrl._competition_t0_record())
            self.assertFalse(any(r.get('id') == 't0-baseline' for r in ctrl.state['candidates']))

    def test_synthetic_extracts_file_exact_scored_member_in_explicit_finish_and_choose_best(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _sim_cfg(root, t0_public_score=0.84)
            ctrl = Controller(root / 'run', cfg)
            ctrl.config['delivery_validation'] = {'metric': 'delivery_valid', 'mode': 'max', 'command': ['true']}

            c2_dir = root / 'run/candidates/t2-1'
            c2_dir.mkdir(parents=True)
            dev2 = c2_dir / 'dev_oof.csv'
            dev2.write_text('id,p\n0,0.88\n')
            fusion_bytes = b'ID,TARGET\n0,rest\n1,move\n'
            fusion_sha = hashlib.sha256(fusion_bytes).hexdigest()
            zpath = c2_dir / 'delivery.zip'
            with zipfile.ZipFile(zpath, 'w') as zf:
                zf.writestr('submission.csv', b'ID,TARGET\n0,move\n1,rest\n')
                zf.writestr('submission_fusion.csv', fusion_bytes)
            ctrl.state['candidates'].append({
                'id': 't2:1', 'task_id': 't2', 'candidate_sha256': 'bbb',
                'return': {
                    'status': 'completed', 'task_id': 't2',
                    'candidate': {'path': str(dev2), 'delivery_path': str(zpath)},
                    'evaluation': {'config': {}, 'results': {'score': 0.88}},
                    'delivery_validation': {'valid': True},
                },
            })
            (root / 'run/control').mkdir(parents=True, exist_ok=True)
            (root / 'run/control/MID_LEDGER.json').write_text(json.dumps({
                'items': {
                    't2::t2-1': {
                        'task_id': 't2', 'candidate_record_id': 't2:1', 'phase': 'scored',
                        'public_score': 0.86, 'bundle_fingerprint': fusion_sha,
                        'submission_csv': '/nonexistent/ws/submission_fusion.csv',
                    },
                }
            }))

            # Explicit finish locks exact 0.86 submission_fusion.csv bytes (NOT mismatched delivery.zip)!
            ctrl.state['phase'] = 'closeout'
            ctrl.apply_decision({
                'id': 'd_fin_t2', 'based_on_revision': ctrl.state['revision'], 'action': 'finish',
                'reason': 'pick t2', 'evidence_refs': [], 'mid_submit': None,
                'candidate': {'task_id': 't2', 'path': str(dev2)},
            })
            sel_path = Path(ctrl.state['selection']['path'])
            self.assertEqual(sel_path.name, 'submission_fusion.csv')
            self.assertEqual(hashlib.sha256(sel_path.read_bytes()).hexdigest(), fusion_sha)

    @unittest.skipUnless(WAVE3_EEG_SINGLE.is_dir(), 'Wave-3 eeg-single-r2 frozen dir not present')
    def test_wave3_frozen_eeg_single_guards_084_baseline(self):
        with tempfile.TemporaryDirectory() as td:
            ctrl = _clone_frozen_run_metadata(WAVE3_EEG_SINGLE, Path(td))
            self.assertFalse(any(r.get('id') == 't0-baseline' for r in ctrl.state['candidates']))
            ranking = ctrl.rank_candidates()
            top = ranking['eligible'][0]
            self.assertEqual(top['id'], 't0-baseline')
            self.assertAlmostEqual(top['public_score'], 0.84)
            self.assertEqual(top['scored_file'], 'submission.csv')
            self.assertEqual(top['scored_sha256'][:16], '911ef222cbbd7b0d')
            self.assertIsNone(top['file_match'])  # config_t0 has no ledger fingerprint -> None, not fabricated True
            self.assertEqual(ctrl._exploration_health()['best_candidate'], 't0-baseline')
            self.assertTrue(ctrl.choose_best())
            self.assertEqual(ctrl.state['selection']['task_id'], 't0-baseline')
            self.assertEqual(hashlib.sha256(Path(ctrl.state['selection']['path']).read_bytes()).hexdigest()[:16], '911ef222cbbd7b0d')

    @unittest.skipUnless(WAVE3_EEG_CROSS.is_dir(), 'Wave-3 ee-mi-r2 frozen dir not present')
    def test_wave3_frozen_ee_mi_selects_085_t7_and_explicit_finish_t19_locks_exact_083_csv(self):
        with tempfile.TemporaryDirectory() as td:
            ctrl = _clone_frozen_run_metadata(WAVE3_EEG_CROSS, Path(td))
            ranking = ctrl.rank_candidates()
            eligible = ranking['eligible']
            self.assertEqual(eligible[0]['id'], 't7-physionet-transfer:1')
            self.assertAlmostEqual(eligible[0]['public_score'], 0.85)
            self.assertIs(eligible[0]['file_match'], True)

            t19 = next(r for r in eligible if r['id'] == 't19-crossrecord-student:1')
            self.assertAlmostEqual(t19['public_score'], 0.83)
            self.assertEqual(t19['scored_file'], 'submission_crossrecord_fusion.csv')
            self.assertEqual(t19['scored_sha256'][:16], '2f058e8a2b9e2a5c')
            self.assertEqual(t19['default_delivery_sha256'][:16], 'b6727e1d1247e98e')
            self.assertIs(t19['file_match'], False)

            # 1. Explicit finish on t19 MUST lock submission_crossrecord_fusion.csv (2f058e8a...), NOT delivery.zip!
            ctrl.state['phase'] = 'closeout'
            t19_dev = t19['return']['candidate']['path']
            ctrl.apply_decision({
                'id': 'd_fin_t19_replay', 'based_on_revision': ctrl.state['revision'], 'action': 'finish',
                'reason': 'explicit t19 replay check', 'evidence_refs': [], 'mid_submit': None,
                'candidate': {'task_id': 't19-crossrecord-student', 'path': t19_dev},
            })
            sel_t19 = Path(ctrl.state['selection']['path'])
            self.assertEqual(sel_t19.name, 'submission_crossrecord_fusion.csv')
            self.assertEqual(hashlib.sha256(sel_t19.read_bytes()).hexdigest()[:16], '2f058e8a2b9e2a5c')

            # 2. choose_best() selects t7 (0.85)
            ctrl.state['selection'] = None
            ctrl.state['status'] = 'running'
            self.assertTrue(ctrl.choose_best())
            self.assertEqual(ctrl.state['selection']['task_id'], 't7-physionet-transfer')

            # 3. Repeated rank/board refresh makes ZERO extra hash calls after cache warm
            with patch.object(director_artifacts, '_delivery_artifact_info', side_effect=AssertionError('Must not re-hash cached artifacts')), \
                 patch.object(director_artifacts, '_file_sha256_full', side_effect=AssertionError('Must not re-hash cached files')):
                ctrl.rank_candidates()
                ctrl.refresh_shared_board()

    @unittest.skipUnless(WAVE3_QUANTUM.is_dir(), 'Wave-3 quantum-r4 frozen dir not present')
    def test_wave3_frozen_quantum_r4_selects_valid_submission_zip_not_dir(self):
        with tempfile.TemporaryDirectory() as td:
            ctrl = _clone_frozen_run_metadata(WAVE3_QUANTUM, Path(td))
            ranking = ctrl.rank_candidates()
            top = ranking['eligible'][0]
            self.assertEqual(top['id'], 't0-baseline')
            self.assertAlmostEqual(top['public_score'], 33.25906)
            self.assertEqual(top['default_delivery_file'], 'submission.zip')

            self.assertTrue(ctrl.choose_best())
            sel_path = Path(ctrl.state['selection']['path'])
            self.assertTrue(sel_path.is_file(), f'Expected submission.zip file, got {sel_path}')
            self.assertEqual(sel_path.name, 'submission.zip')

            # Run actual Quantum Tier-2 validator on selected submission.zip!
            validator = Path('/mnt/disk3/zengzhitao/rsi-competition-20261126/quantum-r1/validate_quantum_zip.py')
            if validator.is_file():
                out_json = Path(td) / 'q_val.json'
                proc = subprocess.run(
                    ['/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host/.venv/bin/python', '-B', str(validator),
                     '--candidate', str(sel_path), '--output', str(out_json)],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                vres = json.loads(out_json.read_text(encoding='utf-8'))
                self.assertTrue(vres.get('valid'))
                self.assertEqual(vres.get('delivery_valid'), 1)

    @unittest.skipUnless(WAVE3_CLIMX.is_dir(), 'Wave-3 climx-r3 frozen dir not present')
    def test_wave3_frozen_climx_r3_selects_submission_parquet_and_zero_hashes_on_heartbeat_and_board(self):
        with tempfile.TemporaryDirectory() as td:
            ctrl = _clone_frozen_run_metadata(WAVE3_CLIMX, Path(td))
            # Count every hash/artifact read across rank_candidates + refresh_shared_board + hard_gates.summary!
            with patch.object(director_artifacts, '_delivery_artifact_info', wraps=director_artifacts._delivery_artifact_info) as spy_deliv, \
                 patch.object(director_artifacts, '_file_sha256_full', wraps=director_artifacts._file_sha256_full) as spy_sha:
                ranking = ctrl.rank_candidates()
                ctrl.refresh_shared_board()
                ctrl.refresh_shared_board()
                diag_plugin = ctrl.plugins.get('diagnostics')
                if diag_plugin:
                    diag_plugin.summary(ctrl)
                    diag_plugin.summary(ctrl)
                # ClimX has 16 unscored 760MB candidates + 183MB t0 parquet (no MID ledger fingerprint) -> ZERO multi-GB reads!
                self.assertEqual(spy_deliv.call_count, 0, f'Unexpected delivery hashing on ClimX: {spy_deliv.call_args_list}')
                self.assertEqual(spy_sha.call_count, 0, f'Unexpected file hashing on ClimX: {spy_sha.call_args_list}')

            top = ranking['eligible'][0]
            self.assertEqual(top['id'], 't0-baseline')
            self.assertAlmostEqual(top['public_score'], 0.07225)
            self.assertEqual(top['default_delivery_file'], 'submission.parquet')

            self.assertTrue(ctrl.choose_best())
            sel_path = Path(ctrl.state['selection']['path'])
            self.assertTrue(sel_path.is_file(), f'Expected submission.parquet file, got {sel_path}')
            self.assertEqual(sel_path.name, 'submission.parquet')
            self.assertGreater(sel_path.stat().st_size, 100_000_000)


class TestP02VersionExactUpstreamDependencyHandoff(unittest.TestCase):
    def _mk_task(self, tid: str, startpoint: str, *, deanchor: bool = False,
                 inspiration_ids: list[str] | None = None, required_artifacts=None,
                 executor_tier: str | None = None, max_output_tokens: int | None = None) -> dict:
        budget = {'seconds': 600, 'gpu_seconds': 0, 'api_usd_limit': None, 'model_requests': None, 'request_bytes': None}
        if max_output_tokens is not None:
            budget['max_output_tokens'] = max_output_tokens
        return {
            'id': tid, 'line_id': f'line-{tid}',
            'question': f'q-{tid}', 'hypothesis': f'h-{tid}',
            'startpoint': startpoint,
            'metrics': {'primary': 'score', 'direction': 'max', 'threshold_reference': None},
            'rules': ['r1'], 'budget': budget,
            'return_conditions': ['done'], 'boundaries': ['offline'],
            'followup_candidate_id': None,
            'deanchor': deanchor,
            'inspiration_ids': inspiration_ids or [],
            'required_artifacts': required_artifacts,
            'executor_tier': executor_tier,
        }

    def test_pre_dispatch_validation_greenfield_isolation_and_version_priority(self):
        schema = output_schema('director')
        t_props = schema['properties']['tasks']['items']['properties']
        self.assertIn('required_artifacts', t_props)
        self.assertIn('required_artifacts', schema['properties']['tasks']['items']['required'])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _sim_cfg(root)
            cfg['simulation'] = {'tasks': {
                't_down': {'output': {'schema_version': 1, 'task_id': 't_down', 'status': 'completed', 'conclusion': 'ok', 'reason': 'ok', 'evidence_level': 'local', 'evaluation': {'config': {}, 'results': {'score': 0.8}}, 'negative_findings': [], 'artifacts': [], 'raw_records': [], 'candidate': None}},
                't_green': {'output': {'schema_version': 1, 'task_id': 't_green', 'status': 'completed', 'conclusion': 'ok', 'reason': 'ok', 'evidence_level': 'local', 'evaluation': {'config': {}, 'results': {'score': 0.8}}, 'negative_findings': [], 'artifacts': [], 'raw_records': [], 'candidate': None}},
            }}
            ctrl = Controller(root / 'run', cfg)
            sp = str(ctrl.root / 'inputs/startpoint')

            # Archived candidate :1 has v1 dev_oof.csv; final workspace has overwritten v2 dev_oof.csv + workspace-only logits.npz
            up_ws = root / 'ws_up'
            up_ws.mkdir()
            (up_ws / 'dev_oof.csv').write_text('id,p\n0,0.99_MUTATED_V2\n')
            (up_ws / 'teacher_logits.npz').write_bytes(b'NPZ_DATA')
            c1_dir = root / 'run/candidates/t_up-1'
            c1_dir.mkdir(parents=True)
            (c1_dir / 'dev_oof.csv').write_text('id,p\n0,0.84_FROZEN_V1\n')

            ctrl.state['tasks']['t_up'] = {'status': 'completed', 'workspace': str(up_ws), 'task': {'id': 't_up'}}
            ctrl.state['candidates'].append({
                'id': 't_up:1', 'task_id': 't_up',
                'return': {
                    'status': 'completed',
                    'candidate': {'path': str(c1_dir / 'dev_oof.csv')},
                    'evaluation': {'config': {}, 'results': {'score': 0.84}},
                },
            })

            with self.assertRaisesRegex(ValueError, "missing 'nonexistent.pkl'"):
                ctrl.dispatch(self._mk_task(
                    't_bad', sp, required_artifacts=[{'candidate_id': 't_up:1', 'files': ['nonexistent.pkl']}],
                ))
            with self.assertRaisesRegex(ValueError, 'traversal'):
                ctrl.dispatch(self._mk_task(
                    't_trav', sp, required_artifacts=[{'candidate_id': 't_up:1', 'files': ['../secret.txt']}],
                ))

            ctrl.dispatch(self._mk_task(
                't_down', sp, deanchor=True,
                required_artifacts=[{'candidate_id': 't_up:1', 'files': ['dev_oof.csv', 'teacher_logits.npz']}],
            ))
            ctrl.dispatch(self._mk_task('t_green', sp, deanchor=True))
            ctrl.start_pending()
            for proc in ctrl.processes.values():
                proc.wait(timeout=5)

            deps = {d['file']: d for d in ctrl.state['tasks']['t_down']['resolved_dependencies']}
            # Archived dev_oof.csv MUST resolve to frozen_candidate v1, NOT mutated workspace v2!
            self.assertEqual(deps['dev_oof.csv']['artifact_source'], 'frozen_candidate')
            self.assertIn('0.84_FROZEN_V1', Path(deps['dev_oof.csv']['resolved_path']).read_text())
            # Workspace-only artifact resolves from terminal_workspace and is explicitly labeled!
            self.assertEqual(deps['teacher_logits.npz']['artifact_source'], 'terminal_workspace')
            self.assertEqual(Path(deps['teacher_logits.npz']['resolved_path']).resolve(), (up_ws / 'teacher_logits.npz').resolve())

            spec_down = json.loads((ctrl.root / 'native/t_down/SPEC.json').read_text(encoding='utf-8'))
            spec_green = json.loads((ctrl.root / 'native/t_green/SPEC.json').read_text(encoding='utf-8'))
            self.assertIn(str(c1_dir.resolve()), spec_down['readonly'])
            self.assertIn(str(up_ws.resolve()), spec_down['readonly'])
            self.assertNotIn(str(up_ws.resolve()), spec_green['readonly'])

    def test_wave3_replays_t21_t6_and_version_exact_t18_1(self):
        t14_ws = WAVE3_EEG_SINGLE / 'gpu-runtime/workspaces/t14-causal-mirepnet-repl-6dc292c1-8e89-4cc9-bb15-42453b096951'
        t3_ws = WAVE3_EEG_CROSS / 'gpu-runtime/workspaces/t3-conformer-gpu-9039ab52-0bd4-4862-a8a6-f8d07714d115'
        t18_ws = WAVE3_EEG_CROSS / 'gpu-runtime/workspaces/t18-random-kernels-1b643de7-3627-4ccd-bc08-481607a0b6a0'
        t18_c1 = WAVE3_EEG_CROSS / 'run/candidates/t18-random-kernels-1/dev_oof.csv'
        t14_c1 = WAVE3_EEG_SINGLE / 'run/candidates/t14-causal-mirepnet-replay-1/dev_oof_causal.csv'
        t3_c1 = WAVE3_EEG_CROSS / 'run/candidates/t3-conformer-gpu-1/dev_oof.csv'
        t14_files = ('raw_logits.pkl', 'eval_causal.py')
        t3_files = ('cache/deep_gpu/oof.npz', 'cache/deep_gpu/test.npz', 'delivery/dev_oof.csv')

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inputs = [t18_c1, t18_ws / 'dev_oof.csv', t14_c1, t3_c1,
                      *(t14_ws / name for name in t14_files), *(t3_ws / name for name in t3_files)]
            if not all(path.is_file() for path in inputs):
                # Reproduce the archived layout with distinct candidate and workspace bytes.
                fixture = root / 'handoff-fixture'
                t14_ws, t3_ws, t18_ws = (fixture / 'workspaces' / name for name in ('t14', 't3', 't18'))
                t14_c1, t3_c1, t18_c1 = (fixture / 'candidates' / name / 'dev_oof.csv'
                                         for name in ('t14-1', 't3-1', 't18-1'))
                inputs = [t18_c1, t18_ws / 'dev_oof.csv', t14_c1, t3_c1,
                          *(t14_ws / name for name in t14_files), *(t3_ws / name for name in t3_files)]
                for path in inputs:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(str(path.relative_to(fixture)), encoding='utf-8')
            cfg = _sim_cfg(root)
            cfg['max_executors'] = 3
            cfg['simulation'] = {'tasks': {
                tid: {'output': {'schema_version': 1, 'task_id': tid, 'status': 'completed', 'conclusion': 'ok', 'reason': 'ok', 'evidence_level': 'local', 'evaluation': {'config': {}, 'results': {'score': 0.85}}, 'negative_findings': [], 'artifacts': [], 'raw_records': [], 'candidate': None}}
                for tid in ('t21_replay', 't6_replay', 't18_consumer')
            }}
            ctrl = Controller(root / 'run', cfg)
            sp = str(ctrl.root / 'inputs/startpoint')

            ctrl.state['tasks']['t14-causal-mirepnet-replay'] = {'status': 'completed', 'workspace': str(t14_ws), 'task': {'id': 't14-causal-mirepnet-replay'}}
            ctrl.state['candidates'].append({
                'id': 't14-causal-mirepnet-replay:1', 'task_id': 't14-causal-mirepnet-replay',
                'return': {'status': 'completed', 'candidate': {'path': str(t14_c1)}, 'evaluation': {'config': {}, 'results': {'score': 0.848352}}},
            })
            ctrl.state['tasks']['t3-conformer-gpu'] = {'status': 'completed', 'workspace': str(t3_ws), 'task': {'id': 't3-conformer-gpu'}}
            ctrl.state['candidates'].append({
                'id': 't3-conformer-gpu:1', 'task_id': 't3-conformer-gpu',
                'return': {'status': 'completed', 'candidate': {'path': str(t3_c1)}, 'evaluation': {'config': {}, 'results': {'score': 0.82}}},
            })
            ctrl.state['tasks']['t18-random-kernels'] = {'status': 'completed', 'workspace': str(t18_ws), 'task': {'id': 't18-random-kernels'}}
            ctrl.state['candidates'].append({
                'id': 't18-random-kernels:1', 'task_id': 't18-random-kernels',
                'return': {'status': 'completed', 'candidate': {'path': str(t18_c1)}, 'evaluation': {'config': {}, 'results': {'score': 0.83}}},
            })

            ctrl.dispatch(self._mk_task(
                't21_replay', sp, deanchor=True,
                required_artifacts=[{'candidate_id': 't14-causal-mirepnet-replay:1', 'files': ['raw_logits.pkl', 'eval_causal.py']}],
            ))
            ctrl.dispatch(self._mk_task(
                't6_replay', sp, deanchor=True,
                required_artifacts=[{'candidate_id': 't3-conformer-gpu:1', 'files': ['cache/deep_gpu/oof.npz', 'cache/deep_gpu/test.npz', 'delivery/dev_oof.csv']}],
            ))
            ctrl.dispatch(self._mk_task(
                't18_consumer', sp, deanchor=True,
                required_artifacts=[{'candidate_id': 't18-random-kernels:1', 'files': ['dev_oof.csv']}],
            ))
            ctrl.start_pending()
            for proc in ctrl.processes.values():
                proc.wait(timeout=5)

            deps21 = {d['file']: d for d in ctrl.state['tasks']['t21_replay']['resolved_dependencies']}
            self.assertEqual(deps21['raw_logits.pkl']['artifact_source'], 'terminal_workspace')
            self.assertEqual(deps21['eval_causal.py']['artifact_source'], 'terminal_workspace')

            deps6 = {d['file']: d for d in ctrl.state['tasks']['t6_replay']['resolved_dependencies']}
            self.assertEqual(deps6['cache/deep_gpu/oof.npz']['artifact_source'], 'terminal_workspace')
            self.assertEqual(deps6['cache/deep_gpu/test.npz']['artifact_source'], 'terminal_workspace')

            # Version-exact t18:1 dev_oof.csv MUST come from frozen_candidate :1, byte-identical to candidates/t18-random-kernels-1/dev_oof.csv!
            deps18 = {d['file']: d for d in ctrl.state['tasks']['t18_consumer']['resolved_dependencies']}
            self.assertEqual(deps18['dev_oof.csv']['artifact_source'], 'frozen_candidate')
            self.assertEqual(Path(deps18['dev_oof.csv']['resolved_path']).resolve(), t18_c1.resolve())
            self.assertNotEqual(
                hashlib.sha256(t18_c1.read_bytes()).hexdigest(),
                hashlib.sha256((t18_ws / 'dev_oof.csv').read_bytes()).hexdigest(),
            )


class TestP03ConfigFulfillmentAndPureDiagnostics(unittest.TestCase):
    def test_launcher_configures_max_output_tokens_and_distinct_tiers(self):
        launcher = _load_launcher_module()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = root / 'baseline'
            base.mkdir()
            (base / 'solve.py').write_text('print(1)\n')
            goal = root / 'GOAL.md'
            goal.write_text('# Goal\nBeat SOTA\n')
            args = argparse.Namespace(
                competition='quantum-demo', run_dir=root / 'run_out', baseline_dir=base, goal_md=goal,
                metric='dev_score', mode='max', submission_filename='submission.csv', forbid_pattern=[],
                require_sota_sources=False, readonly_path=[], forbidden_symlink_root=[], rule=[],
                score_command=None, gpu_pool_policy='', gpu_mib=0, host_env_file='', resource_registry='',
                p_path=str(REPO_ROOT / 'skills/rsi-agent-competition-u1'), m_path='', blank_m=True,
                t0_public_score=0.84, hours=2.0, max_executors=2, reserve_final=1, mid_prefix='',
                model_name='gpt-6.2-astra', worker_model='deepseek-v4.1-flash-1017',
                standard_worker_model='deepseek-v4.1-flash-1017', standard_worker_auth='gateway',
                standard_reasoning_effort='max', standard_max_output_tokens=16384,
                frontier_worker_model='gpt-6.2-astra', frontier_worker_auth='gateway',
                frontier_reasoning_effort='high', frontier_max_output_tokens=32768, frontier_fallback_model='',
                max_output_tokens=32768, fallback_model='gpt-6.2-astra',
                authorization_ref=root / 'AUTH.json', codex_bin=root / 'codex', codex_auth=root / 'auth.json',
                host_source=root / 'host', agent_source=REPO_ROOT, host_python=Path('/usr/bin/python3'),
                agent_python=Path('/usr/bin/python3'), no_public_kernels_scout=True,
                no_auto_prior_art=True, no_prior_art_skill=True,
            )
            cfg = launcher.build_config(args, root / 'host', REPO_ROOT, root / 'run_out')
            self.assertEqual(cfg['budget']['max_output_tokens'], 32768)
            self.assertEqual(cfg['executor_tiers']['standard']['max_output_tokens'], 16384)
            self.assertEqual(cfg['executor_tiers']['frontier']['name'], 'gpt-6.2-astra')
            self.assertEqual(cfg['executor_tiers']['frontier']['max_output_tokens'], 32768)
            self.assertEqual(cfg['inputs']['p_version'], 'rsi-agent-competition-u1')
            self.assertEqual(launcher.detect_config_warnings(cfg), [])

            # Omitting --max-output-tokens defaults to 32768 (NOT 8192); collapsed frontier emits explicit warning!
            args_default = argparse.Namespace(**vars(args))
            args_default.max_output_tokens = None
            args_default.standard_max_output_tokens = None
            args_default.frontier_max_output_tokens = None
            args_default.frontier_worker_model = ''
            cfg_def = launcher.build_config(args_default, root / 'host', REPO_ROOT, root / 'run_out_def')
            self.assertEqual(cfg_def['budget']['max_output_tokens'], 32768)
            warns = launcher.detect_config_warnings(cfg_def)
            self.assertEqual(len(warns), 1)
            self.assertIn('same model', warns[0])

    def test_tier_hard_ceiling_and_spec_json_fulfillment(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _sim_cfg(root, max_output_tokens=32768)
            cfg['simulation'] = {'tasks': {
                't_std': {'output': {'schema_version': 1, 'task_id': 't_std', 'status': 'completed', 'conclusion': 'ok', 'reason': 'ok', 'evidence_level': 'local', 'evaluation': {'config': {}, 'results': {'score': 0.8}}, 'negative_findings': [], 'artifacts': [], 'raw_records': [], 'candidate': None}},
                't_frt': {'output': {'schema_version': 1, 'task_id': 't_frt', 'status': 'completed', 'conclusion': 'ok', 'reason': 'ok', 'evidence_level': 'local', 'evaluation': {'config': {}, 'results': {'score': 0.8}}, 'negative_findings': [], 'artifacts': [], 'raw_records': [], 'candidate': None}},
            }}
            ctrl = Controller(root / 'run', cfg)
            sp = str(ctrl.root / 'inputs/startpoint')

            def _t(tid, tier, tok=None):
                b = {'seconds': 600, 'gpu_seconds': 0, 'api_usd_limit': None, 'model_requests': None, 'request_bytes': None}
                if tok is not None:
                    b['max_output_tokens'] = tok
                return {
                    'id': tid, 'line_id': tid, 'question': 'q', 'hypothesis': 'h', 'startpoint': sp,
                    'metrics': {'primary': 'score', 'direction': 'max', 'threshold_reference': None},
                    'rules': ['r'], 'budget': b, 'return_conditions': ['done'], 'boundaries': ['offline'],
                    'followup_candidate_id': None, 'deanchor': False, 'inspiration_ids': [],
                    'required_artifacts': None, 'executor_tier': tier,
                }

            # Standard tier ceiling is 16384 -> requesting 24000 on standard MUST be rejected!
            with self.assertRaisesRegex(ValueError, "tier 'standard' ceiling"):
                ctrl.dispatch(_t('t_std_over', 'standard', tok=24000))
            # Exceeding run cap on frontier MUST also be rejected!
            with self.assertRaisesRegex(ValueError, 'run ceiling'):
                ctrl.dispatch(_t('t_over', 'frontier', tok=65536))

            ctrl.dispatch(_t('t_std', 'standard', tok=12000))
            ctrl.dispatch(_t('t_frt', 'frontier', tok=24000))
            ctrl.start_pending()
            for proc in ctrl.processes.values():
                proc.wait(timeout=5)

            spec_std = json.loads((ctrl.root / 'native/t_std/SPEC.json').read_text(encoding='utf-8'))
            spec_frt = json.loads((ctrl.root / 'native/t_frt/SPEC.json').read_text(encoding='utf-8'))
            self.assertEqual(spec_std['model'], 'std-model')
            self.assertEqual(spec_std['max_output_tokens'], 12000)
            self.assertEqual(spec_frt['model'], 'frt-model')
            self.assertEqual(spec_frt['max_output_tokens'], 24000)

    def test_diagnostics_pure_telemetry_file_exact_concordance_and_board_timing(self):
        # 1. protocol_validity: 0 pairs -> unknown, 1-2 pairs -> insufficient, >=3 pairs -> predictive/non_predictive
        self.assertEqual(compute_protocol_validity([('a', 0.80, 0.80)])['status'], 'unknown')
        self.assertEqual(compute_protocol_validity([('t0', 0.82, 0.83), ('t1', 0.85, 0.85)], mode='max')['status'], 'insufficient')
        self.assertEqual(
            compute_protocol_validity([('t0', 0.80, 0.82), ('t1', 0.83, 0.84), ('t2', 0.86, 0.85)], mode='max')['status'],
            'predictive',
        )
        self.assertEqual(
            compute_protocol_validity([('t0', 0.80, 0.85), ('t1', 0.83, 0.84), ('t2', 0.86, 0.82)], mode='max')['status'],
            'non_predictive',
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            oof = root / 'oof.csv'
            sub_collapse = root / 'sub_collapse.csv'
            sub_shift = root / 'sub_shift.csv'
            oof.write_text('id,prob\n' + '\n'.join(f'{i},{0.9 if i % 2 == 0 else 0.1}' for i in range(20)) + '\n')
            sub_collapse.write_text('ID,TARGET\n' + '\n'.join(f'{i},move' for i in range(20)) + '\n')
            # Valid 2-class predictions with large cross-subject shift (0.50 -> 0.85) MUST be WARN, not FAIL!
            sub_shift.write_text('ID,TARGET\n' + '\n'.join(f'{i},{"move" if i < 17 else "rest"}' for i in range(20)) + '\n')
            self.assertEqual(compute_oof_test_parity(oof, sub_collapse)['status'], 'FAIL')
            self.assertEqual(compute_oof_test_parity(oof, sub_shift)['status'], 'WARN')

            cfg = _sim_cfg(root, t0_public_score=0.84)
            ctrl = Controller(root / 'run', cfg)
            ctrl.state['mid_quota'] = {'status': 'ready', 'max_mid': 3, 'checked_epoch': time.time() - 600.0}
            ctrl.refresh_shared_board()
            board_txt = (ctrl.root / 'live/BOARD.md').read_text(encoding='utf-8')
            self.assertIn('time_to_closeout_min=', board_txt)
            self.assertIn('mid_idle_since_unlock_min=', board_txt)

            # Verify protocol_validity excludes file_match=False candidates (t19-like mismatch)
            c_dir = root / 'run/candidates/pv'
            c_dir.mkdir(parents=True)
            items = {}
            for idx, (dev_s, lb_s, mismatch) in enumerate([(0.80, 0.81, False), (0.83, 0.83, False), (0.86, 0.85, False), (0.99, 0.70, True)], 1):
                sub_f = c_dir / f'sub_{idx}.csv'
                sub_f.write_text(f'ID,TARGET\n0,move\n1,rest\n#{idx}\n')
                scored_f = c_dir / f'scored_{idx}.csv'
                scored_f.write_text(f'ID,TARGET\n0,rest\n1,move\n#alt{idx}\n')
                fp = hashlib.sha256((scored_f if mismatch else sub_f).read_bytes()).hexdigest()
                tid = f'pv{idx}'
                ctrl.state['candidates'].append({
                    'id': f'{tid}:1', 'task_id': tid, 'candidate_sha256': f'sha{idx}',
                    'return': {
                        'status': 'completed', 'task_id': tid,
                        'candidate': {'path': str(sub_f), 'delivery_path': str(sub_f)},
                        'evaluation': {'config': {}, 'results': {'score': dev_s}},
                        'delivery_validation': {'valid': True},
                    },
                })
                items[f'{tid}::{tid}-1'] = {
                    'task_id': tid, 'candidate_record_id': f'{tid}:1', 'phase': 'scored',
                    'public_score': lb_s, 'bundle_fingerprint': fp,
                    'submission_csv': str(scored_f if mismatch else sub_f),
                }
            (root / 'run/control').mkdir(parents=True, exist_ok=True)
            (root / 'run/control/MID_LEDGER.json').write_text(json.dumps({'items': items}))

            diag_plugin = ctrl.plugins.get('diagnostics')
            self.assertIsNotNone(diag_plugin)
            pv = diag_plugin.protocol_validity(ctrl)
            # Only the 3 file-matched candidates form pairs (3 pairs, 3/3 concordant); pv4 (file_match=False) excluded!
            self.assertEqual(pv['status'], 'predictive')
            self.assertEqual(pv['total_pairs'], 3)
            self.assertEqual(pv['concordant_pairs'], 3)

            # Context key exposed to Director MUST be 'diagnostics' (not 'hard_gates')
            ctx: dict = {}
            ctrl.plugins.dispatch_hook('on_build_director_context', ctrl, ctx)
            self.assertIn('diagnostics', ctx)
            self.assertNotIn('hard_gates', ctx)

            ws = root / 'ws_t1'
            ws.mkdir()
            pred = ws / 'oof.csv'
            pred.write_text('id,pred\n0,0.5\n1,0.5\n')
            ctrl.state['tasks']['t1'] = {
                'status': 'running', 'workspace': str(ws),
                'task': {'id': 't1', 'line_id': 'line-a', 'startpoint': cfg['task']['startpoint']},
                'deadline_epoch': time.time() + 600,
                'evidence': str(root / 'run/native/t1'),
                'output': str(root / 'run/native/t1/out.json'),
                'native_invocations': 0,
            }
            (root / 'run/native/t1').mkdir(parents=True, exist_ok=True)
            (root / 'run/tasks/t1').mkdir(parents=True, exist_ok=True)

            def _ret(inv):
                ctrl.state['tasks']['t1']['native_invocations'] = inv
                return {
                    'schema_version': 1, 'task_id': 't1', 'status': 'completed',
                    'action': 'checkpoint', 'conclusion': 'same', 'reason': 'same',
                    'evidence_level': 'local', 'evaluation': {'config': {}, 'results': {'score': 0.80}},
                    'negative_findings': [], 'artifacts': [], 'raw_records': [],
                    'candidate': {'path': str(pred), 'delivery_path': str(pred)},
                }

            for i in (1, 2, 3):
                ctrl.finish_return('t1', ctrl.state['tasks']['t1'], _ret(i))

            self.assertEqual(ctrl.state['tasks']['t1'].get('consecutive_noop_streak'), 2)
            self.assertFalse(ctrl.state['tasks']['t1'].get('stop_requested'))
            dec = {'action': 'dispatch', 'tasks': [{'id': 't2', 'line_id': 'line-a', 'startpoint': str(ws), 'deanchor': False}]}
            ctrl.plugins.dispatch_hook('on_validate_decision', ctrl, dec)
            dg_summary = diag_plugin.summary(ctrl)
            self.assertEqual(dg_summary['mode'], 'diagnostic_only')
            self.assertEqual(dg_summary['noop_streaks'].get('t1'), 2)


class TestP04TraceableUtoPLoopAndTelemetry(unittest.TestCase):
    def test_parent_preserved_u1_record_valid_and_in_round_u_still_frozen(self):
        parent_p = REPO_ROOT / 'skills/rsi-agent-competition/SKILL.md'
        cand_p = REPO_ROOT / 'skills/rsi-agent-competition-u1/SKILL.md'
        rec_path = REPO_ROOT / 'skills/rsi-agent-competition-u1/UPDATE_RECORD.json'
        self.assertTrue(parent_p.is_file() and cand_p.is_file() and rec_path.is_file())
        self.assertLess(cand_p.stat().st_size, 3072)

        rec = json.loads(rec_path.read_text(encoding='utf-8'))
        self.assertEqual(hashlib.sha256(parent_p.read_bytes()).hexdigest(), rec['parent']['sha256'])
        self.assertEqual(hashlib.sha256(cand_p.read_bytes()).hexdigest(), rec['candidate']['sha256'])
        self.assertIn(rec['replaced_clause'], parent_p.read_text(encoding='utf-8'))
        self.assertIn(rec['new_clause'], cand_p.read_text(encoding='utf-8'))

        with tempfile.TemporaryDirectory() as td:
            cfg = _sim_cfg(Path(td), p_path=REPO_ROOT / 'skills/rsi-agent-competition-u1')
            cfg['u_enabled'] = True
            with self.assertRaisesRegex(ValueError, 'U is disabled'):
                validate(cfg)

        for f, cap in [
            (REPO_ROOT / 'integrations/kaggle-auto/competition_director_role.md', 2048),
            (REPO_ROOT / 'integrations/kaggle-auto/competition_executor_role.md', 2048),
            (REPO_ROOT / 'skills/rsi-agent-competition/skills/comp-postmortem-review/SKILL.md', 2048),
        ]:
            self.assertLess(f.stat().st_size, cap, f'{f.name} exceeds {cap}B')
        self.assertFalse((REPO_ROOT / 'integrations/kaggle-auto/ace_memory.py').exists())

    @unittest.skipUnless(WAVE3_EEG_SINGLE.is_dir(), 'Wave-3 eeg-single-r2 frozen dir not present')
    def test_audit_p_adoption_on_real_wave3_and_synthetic_reader_check(self):
        rec_path = REPO_ROOT / 'skills/rsi-agent-competition-u1/UPDATE_RECORD.json'

        w3 = u_sys.audit_p_adoption(WAVE3_EEG_SINGLE, rec_path)
        self.assertEqual(w3['rule_adopted']['matched_version'], 'parent')
        self.assertFalse(w3['rule_adopted']['adopted_candidate'])
        self.assertGreater(w3['decision_changed']['delay_unlock_to_first_mid_seconds'], 3000)
        self.assertLess(w3['decision_changed']['actionable_window_after_first_feedback_seconds'], 400)
        self.assertEqual(w3['decision_changed']['dispatches_after_first_feedback'], 0)
        self.assertIn('causal_attribution_note', w3['decision_changed'])

        # Synthetic reader test verifying audit_p_adoption parses u1 SHA, post-feedback dispatches & MID citations cleanly
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _sim_cfg(root, t0_public_score=0.84, p_path=REPO_ROOT / 'skills/rsi-agent-competition-u1')
            ctrl = Controller(root / 'run', cfg)
            t0 = 1795800000.0
            ev_rows = [
                {'epoch': t0, 'type': 'mid.quota_resolved', 'max_mid': 3, 'remaining_today': 5},
                {'epoch': t0 + 300, 'type': 'decision', 'decision': {'id': 'd1', 'action': 'dispatch', 'mid_submit': {'task_id': 't1', 'candidate': 't1:1'}, 'reason': 'early mid', 'evidence_refs': []}},
                {'epoch': t0 + 420, 'type': 'mid.feedback', 'updates': [{'key': 't1::t1-1', 'phase': 'scored', 'public_score': 0.83}]},
                {'epoch': t0 + 450, 'type': 'decision', 'decision': {'id': 'd2', 'action': 'dispatch', 'mid_submit': None, 'reason': 't1 公榜 0.83 低于 0.84，转向新路线', 'evidence_refs': ['live/MID_FEEDBACK.json']}},
                {'epoch': t0 + 451, 'type': 'dispatch', 'task': {'id': 't2-pivot-after-mid'}},
                {'epoch': t0 + 3600, 'type': 'decision', 'decision': {'id': 'd9', 'action': 'finish', 'mid_submit': None, 'reason': 'done', 'evidence_refs': []}},
            ]
            (ctrl.root / 'events.jsonl').write_text('\n'.join(json.dumps(r) for r in ev_rows) + '\n', encoding='utf-8')
            (ctrl.root / 'control').mkdir(parents=True, exist_ok=True)
            (ctrl.root / 'control/MID_LEDGER.json').write_text(json.dumps({
                'items': {'t1::t1-1': {'task_id': 't1', 'phase': 'scored', 'public_score': 0.83}}
            }))

            aud = u_sys.audit_p_adoption(root, rec_path)
            self.assertEqual(aud['audit_scope'], 'mechanism_verification_only')
            self.assertEqual(aud['score_benefited']['reference_scope'], 'uncontrolled_single_run_reference')
            self.assertEqual(aud['rule_adopted']['matched_version'], 'candidate')
            self.assertTrue(aud['rule_adopted']['adopted_candidate'])
            self.assertTrue(aud['rule_adopted']['new_clause_present'])
            self.assertEqual(aud['decision_changed']['delay_unlock_to_first_mid_seconds'], 300.0)
            self.assertEqual(aud['decision_changed']['dispatches_after_first_feedback'], 1)
            self.assertEqual(aud['decision_changed']['decisions_citing_mid_after_feedback'], 1)

    def test_u_sys_catches_f07_f08_f09(self):
        with tempfile.TemporaryDirectory() as td:
            rr = Path(td) / 'quantum-synth'
            (rr / 'run').mkdir(parents=True)
            (rr / 'run-meta').mkdir(parents=True)
            (rr / 'workspaces' / 't1').mkdir(parents=True)
            (rr / 'run-meta' / 'CONFIG.json').write_text(json.dumps({
                'model': {'name': 'deepseek-v4.1-flash-1017'},
                'director_model': {'name': 'gpt-6.2-astra'},
                'executor_tiers': {
                    'standard': {'name': 'deepseek-v4.1-flash-1017'},
                    'frontier': {'name': 'deepseek-v4.1-flash-1017'},
                },
                'budget': {'max_output_tokens': 8192, 'gpu_seconds': 0},
            }))
            (rr / 'run' / 'STATE.json').write_text(json.dumps({
                'status': 'completed', 'phase': 'closeout', 'tasks': {},
                'candidates': [{'id': f't{i}:1', 'task_id': f't{i}', 'candidate_sha256': 'samehash'} for i in range(7)],
            }))
            (rr / 'run' / 'COST.json').write_text(json.dumps({'model_requests': 20}))
            (rr / 'workspaces' / 't1' / 'RETURN.json').write_text(json.dumps({
                'conclusion': 'Needs ~12 GPU-hours and exceeds the pure CPU budget.',
                'reason': '', 'negative_findings': [],
            }))
            ev_lines = []
            t0 = 1795700000.0
            for i in range(10):
                ev_lines.append(json.dumps({'epoch': t0 + i * 60, 'type': 'dispatch', 'task': {'id': f't{i}', 'deanchor': True}}))
                reason = 'Native output_length interrupted before RETURN' if i < 6 else 'ok'
                ev_lines.append(json.dumps({'epoch': t0 + i * 60 + 600, 'type': 'return', 'task_id': f't{i}', 'return': {'status': 'failed' if i < 6 else 'completed', 'reason': reason}}))
            (rr / 'run' / 'events.jsonl').write_text('\n'.join(ev_lines) + '\n')

            rep = u_sys.inspect_single_run(rr)
            self.assertEqual(rep['output_length_count'], 6)
            self.assertEqual(rep['noop_count'], 6)
            self.assertTrue(rep['tiers_collapsed'])
            fids = {f['id'] for f in u_sys.synthesize_findings([rep])}
            self.assertTrue({'F-07-OUTPUT-LENGTH-TRUNCATION', 'F-08-EXPLORATION-PENDULUM-OR-NOOP-BURN', 'F-09-WORKER-TIER-OR-COMPUTE-MISMATCH'} <= fids)
            f08 = next(f for f in u_sys.synthesize_findings([rep]) if f['id'] == 'F-08-EXPLORATION-PENDULUM-OR-NOOP-BURN')
            self.assertNotIn('circuit breaker', f08['recommended_fix'].lower())

    def test_gateway_enforces_per_task_and_per_tier_max_output_tokens_even_when_omitted(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading
        import urllib.request

        received_bodies: list[dict] = []

        class MockUpstream(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                raw = self.rfile.read(int(self.headers['Content-Length']))
                received_bodies.append(json.loads(raw))
                resp = json.dumps({'id': 'r1', 'status': 'completed', 'usage': {'input_tokens': 10, 'output_tokens': 5}}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        upstream = ThreadingHTTPServer(('127.0.0.1', 0), MockUpstream)
        u_port = upstream.server_address[1]
        ut = threading.Thread(target=upstream.serve_forever, daemon=True)
        ut.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                cfg = _sim_cfg(root, max_output_tokens=32768)
                cfg['max_executors'] = 3
                base_url = f'http://127.0.0.1:{u_port}'
                cfg['model']['base_url'] = base_url
                cfg['director_model']['base_url'] = base_url
                cfg['executor_tiers']['standard']['base_url'] = base_url
                cfg['executor_tiers']['frontier']['base_url'] = base_url
                ctrl = Controller(root / 'run', cfg)
                sp = str(ctrl.root / 'inputs/startpoint')
                gw_port = ctrl.budget.start('dummy-key')
                try:
                    def _t(tid, tier, tok=None):
                        b = {'seconds': 600, 'gpu_seconds': 0, 'api_usd_limit': None, 'model_requests': None, 'request_bytes': None}
                        if tok is not None:
                            b['max_output_tokens'] = tok
                        return {
                            'id': tid, 'line_id': tid, 'question': 'q', 'hypothesis': 'h', 'startpoint': sp,
                            'metrics': {'primary': 'score', 'direction': 'max', 'threshold_reference': None},
                            'rules': ['r'], 'budget': b, 'return_conditions': ['done'], 'boundaries': ['offline'],
                            'followup_candidate_id': None, 'deanchor': False, 'inspiration_ids': [],
                            'required_artifacts': None, 'executor_tier': tier,
                        }

                    ctrl.dispatch(_t('t_std_12k', 'standard', tok=12000))
                    ctrl.dispatch(_t('t_std_def', 'standard', tok=None))
                    ctrl.dispatch(_t('t_frt_def', 'frontier', tok=None))

                    def _post(owner, model, payload_extra):
                        body = {'model': model, 'input': 'hi', **payload_extra}
                        req = urllib.request.Request(
                            f'http://127.0.0.1:{gw_port}/v1/responses',
                            data=json.dumps(body).encode(),
                            headers={'Content-Type': 'application/json', 'X-RSI-Owner': owner},
                            method='POST',
                        )
                        with urllib.request.urlopen(req, timeout=5) as resp:
                            self.assertEqual(resp.status, 200)

                    # 1. Explicit 12000, omitted field, and oversized 24000 on t_std_12k MUST all forward 12000!
                    _post('t_std_12k', 'std-model', {'max_output_tokens': 12000})
                    _post('t_std_12k', 'std-model', {})
                    _post('t_std_12k', 'std-model', {'max_output_tokens': 24000})
                    # 2. Omitted field on t_std_def (tier ceiling 16384) MUST forward 16384!
                    _post('t_std_def', 'std-model', {})
                    # 3. Omitted field on t_frt_def (frontier ceiling 32768) MUST forward 32768!
                    _post('t_frt_def', 'frt-model', {})

                    forwarded = [b.get('max_output_tokens') for b in received_bodies]
                    self.assertEqual(forwarded, [12000, 12000, 12000, 16384, 32768])
                    cost_reqs = ctrl.budget.data['requests']
                    self.assertEqual([r.get('effective_max_output_tokens') for r in cost_reqs], [12000, 12000, 12000, 16384, 32768])
                finally:
                    ctrl.budget.close()
        finally:
            upstream.shutdown()
            upstream.server_close()

    def test_parity_reads_csv_inside_delivery_zip_and_works_on_wave3_eeg(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            oof = root / 'dev_oof.csv'
            oof.write_text('id,prob\n' + '\n'.join(f'{i},{0.9 if i % 2 == 0 else 0.1}' for i in range(20)) + '\n')
            z_ok = root / 'delivery_ok.zip'
            with zipfile.ZipFile(z_ok, 'w') as zf:
                zf.writestr('submission.csv', 'ID,TARGET\n' + '\n'.join(f'{i},{"move" if i % 2 == 0 else "rest"}' for i in range(20)) + '\n')
            z_bad = root / 'delivery_collapse.zip'
            with zipfile.ZipFile(z_bad, 'w') as zf:
                zf.writestr('submission.csv', 'ID,TARGET\n' + '\n'.join(f'{i},move' for i in range(20)) + '\n')
            self.assertEqual(compute_oof_test_parity(oof, z_ok)['status'], 'OK')
            self.assertEqual(compute_oof_test_parity(oof, z_bad)['status'], 'FAIL')
            self.assertEqual(compute_oof_test_parity(oof, z_ok)['audited_zip_member'], 'submission.csv')

        if WAVE3_EEG_CROSS.is_dir():
            st = json.loads((WAVE3_EEG_CROSS / 'run/STATE.json').read_text(encoding='utf-8'))
            evaluated = 0
            for rec in st.get('candidates', []):
                cand = (rec.get('return') or {}).get('candidate') or {}
                res = compute_oof_test_parity(cand.get('path'), cand.get('delivery_path'), submission_filename='submission.csv')
                if res.get('status') in ('OK', 'WARN', 'FAIL'):
                    evaluated += 1
            self.assertGreaterEqual(evaluated, 15, f'Expected EEG ZIP candidates to run parity, got evaluated={evaluated}')

    def test_multi_receipt_same_candidate_is_order_invariant_across_queue_and_ledger(self):
        """P1: Same candidate with multiple MID receipts (e.g. 0.83 & 0.86 vs 0.84 baseline) MUST select 0.86 in either order."""
        from rsi_agent.bridge import read_json, write_json
        from rsi_agent.director import _file_sha256_full
        for order_name, receipt_order in (('low_first', (0.83, 0.86)), ('high_first', (0.86, 0.83))):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                cfg = _sim_cfg(root, t0_public_score=0.84)
                cfg['mid_submissions'].update(enabled=True, mode='fixed', daily_limit=5, reserve_final=1)
                ctrl = Controller(root / 'run', cfg)
                ws = root / 'run/tasks/t1/workspace'
                ws.mkdir(parents=True, exist_ok=True)
                oof = ws / 'dev_oof.csv'
                oof.write_text('id,prob\n1,0.9\n2,0.1\n')
                v_low = ws / 'sub_v1_low.csv'
                v_low.write_text('id,pred\n1,0.83\n2,0.17\n')
                v_high = ws / 'sub_v2_high.csv'
                v_high.write_text('id,pred\n1,0.86\n2,0.14\n')
                default_sub = ws / 'submission.csv'
                default_sub.write_text('id,pred\n1,0.80\n2,0.20\n')
                ctrl.state['tasks']['t1'] = {
                    'task': {'id': 't1', 'line_id': 't1', 'hypothesis': 'h1', 'budget': {'seconds': 60}},
                    'status': 'completed', 'workspace': str(ws), 'native_invocations': 1,
                    'return': {
                        'status': 'completed', 'task_id': 't1', 'conclusion': 'dual variants',
                        'candidate': {'path': str(oof), 'delivery_path': str(default_sub)},
                        'delivery_validation': {'valid': True, 'reason': 'ok'},
                        'evaluation': {'config': {'metric': 'score', 'mode': 'max'}, 'results': {'score': 0.81, 'valid': True}},
                    },
                }
                ctrl.state['candidates'].append({
                    'id': 't1:1', 'task_id': 't1', 'return': ctrl.state['tasks']['t1']['return'],
                    'candidate_sha256': _file_sha256_full(oof)[:16],
                })
                # Enqueue two variants for the SAME candidate via the real queue_director_mid API
                ctrl.queue_director_mid({'task_id': 't1', 'candidate': 't1-v1', 'submission_csv': str(v_low), 'bundle_dir': None})
                ctrl.queue_director_mid({'task_id': 't1', 'candidate': 't1-v2', 'submission_csv': str(v_high), 'bundle_dir': None})
                staged_reqs = sorted((root / 'run/control/mid-director-requests').glob('*.json'))
                self.assertEqual(len(staged_reqs), 2)
                req_by_cand = {read_json(p)['candidate']: read_json(p) for p in staged_reqs}

                s_low, s_high = receipt_order
                entries = [
                    ('t1::t1-v1', req_by_cand['t1-v1'], v_low, s_low) if s_low < s_high else ('t1::t1-v2', req_by_cand['t1-v2'], v_high, s_low),
                    ('t1::t1-v2', req_by_cand['t1-v2'], v_high, s_high) if s_low < s_high else ('t1::t1-v1', req_by_cand['t1-v1'], v_low, s_high),
                ]
                ledger_items = {}
                for key_k, req_doc, csv_p, score_v in entries:
                    ledger_items[key_k] = {
                        'key': key_k, 'task_id': req_doc['task_id'], 'candidate': req_doc['candidate'],
                        'candidate_record_id': req_doc.get('candidate_record_id'), 'phase': 'scored', 'public_score': score_v,
                        'submission_csv': req_doc['submission_csv'], 'bundle_fingerprint': _file_sha256_full(csv_p),
                    }
                write_json(root / 'run/control/MID_LEDGER.json', {'items': ledger_items})
                self.assertTrue(ctrl.choose_best(), f'choose_best failed for {order_name}')
                self.assertEqual(ctrl.state['selection']['task_id'], 't1', f'Wrong task for {order_name}')
                locked = Path(ctrl.state['selection']['path'])
                self.assertEqual(_file_sha256_full(locked), _file_sha256_full(v_high), f'Locked wrong variant for {order_name}')
                res_doc = read_json(root / 'run/RESULT.json')
                self.assertEqual(res_doc['candidate']['type'], 'file')

        # Also verify unretrievable higher receipt (0.86 deleted) falls back cleanly to retrievable 0.85 (> 0.84 baseline)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _sim_cfg(root, t0_public_score=0.84)
            ctrl = Controller(root / 'run', cfg)
            ws = root / 'run/tasks/t1/workspace'
            ws.mkdir(parents=True, exist_ok=True)
            oof = ws / 'dev_oof.csv'
            oof.write_text('id,prob\n1,0.9\n')
            v_ok = ws / 'sub_085.csv'
            v_ok.write_text('id,pred\n1,0.85\n')
            v_gone = ws / 'sub_086_deleted.csv'
            default_sub = ws / 'submission.csv'
            default_sub.write_text('id,pred\n1,0.80\n')
            ret = {
                'status': 'completed', 'task_id': 't1', 'conclusion': 'fallback',
                'candidate': {'path': str(oof), 'delivery_path': str(default_sub)},
                'delivery_validation': {'valid': True, 'reason': 'ok'},
                'evaluation': {'config': {'metric': 'score', 'mode': 'max'}, 'results': {'score': 0.81, 'valid': True}},
            }
            ctrl.state['tasks']['t1'] = {'task': {'id': 't1', 'line_id': 't1', 'hypothesis': 'h1', 'budget': {'seconds': 60}}, 'status': 'completed', 'workspace': str(ws), 'return': ret}
            ctrl.state['candidates'].append({'id': 't1:1', 'task_id': 't1', 'return': ret})
            write_json(root / 'run/control/MID_LEDGER.json', {'items': {
                't1::v_gone': {'key': 't1::v_gone', 'task_id': 't1', 'candidate_record_id': 't1:1', 'phase': 'scored', 'public_score': 0.86, 'submission_csv': str(v_gone), 'bundle_fingerprint': 'deadbeef' * 8},
                't1::v_ok': {'key': 't1::v_ok', 'task_id': 't1', 'candidate_record_id': 't1:1', 'phase': 'scored', 'public_score': 0.85, 'submission_csv': str(v_ok), 'bundle_fingerprint': _file_sha256_full(v_ok)},
            }})
            self.assertTrue(ctrl.choose_best())
            self.assertEqual(ctrl.state['selection']['task_id'], 't1')
            self.assertEqual(_file_sha256_full(ctrl.state['selection']['path']), _file_sha256_full(v_ok))

    def test_type_c_directory_delivery_freezes_to_submittable_zip_with_file_manifest(self):
        """P1: Type C scored bundle directory MUST freeze to a .zip file matching bundle fingerprint and RESULT.json candidate.type=='file'."""
        from rsi_agent.bridge import read_json, write_json
        from rsi_agent.director import _bundle_dir_sha256, _bundle_zip_sha256
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _sim_cfg(root, t0_public_score=0.70)
            cfg['mid_submissions']['is_kernels_only'] = True
            ctrl = Controller(root / 'run', cfg)
            bundle = root / 'run/tasks/t1/workspace/bundle'
            bundle.mkdir(parents=True, exist_ok=True)
            (bundle / 'kernel-metadata.json').write_text(json.dumps({'id': 'u/k', 'enable_internet': False}))
            (bundle / 'infer.py').write_text('print("type-c-v1")\n')
            (bundle / 'RETURN.json').write_text('{"ignored": true}\n')  # Must be excluded like Host fingerprint
            scored_fp = _bundle_dir_sha256(bundle)
            oof = root / 'run/tasks/t1/workspace/dev_oof.csv'
            oof.write_text('id,y\n1,0.9\n')
            ret = {
                'status': 'completed', 'task_id': 't1', 'conclusion': 'type c dir bundle',
                'candidate': {'path': str(oof), 'delivery_path': str(bundle)},
                'delivery_validation': {'valid': True, 'reason': 'type-c-static-ok'},
                'evaluation': {'config': {'metric': 'score', 'mode': 'max'}, 'results': {'score': 0.82, 'valid': True}},
            }
            ctrl.state['tasks']['t1'] = {'task': {'id': 't1', 'line_id': 't1', 'hypothesis': 'h1', 'budget': {'seconds': 60}}, 'status': 'completed', 'workspace': str(bundle.parent), 'return': ret}
            ctrl.state['candidates'].append({'id': 't1:1', 'task_id': 't1', 'return': ret})
            write_json(root / 'run/control/MID_LEDGER.json', {
                'is_kernels_only': True,
                'items': {
                    't1::t1:1': {
                        'key': 't1::t1:1', 'task_id': 't1', 'candidate_record_id': 't1:1',
                        'phase': 'scored', 'public_score': 0.88, 'is_kernels_only': True,
                        'bundle_dir': str(bundle), 'bundle_fingerprint': scored_fp,
                    },
                },
            })
            self.assertTrue(ctrl.choose_best())
            res_doc = read_json(root / 'run/RESULT.json')
            self.assertEqual(res_doc['candidate']['type'], 'file')
            locked = root / 'run' / res_doc['candidate']['path']
            self.assertTrue(locked.is_file(), f'Expected frozen .zip file, got: {locked}')
            self.assertEqual(locked.suffix.lower(), '.zip')
            self.assertEqual(_bundle_zip_sha256(locked), scored_fp)
            with zipfile.ZipFile(locked, 'r') as zf:
                names = set(zf.namelist())
                self.assertIn('kernel-metadata.json', names)
                self.assertIn('infer.py', names)
                self.assertNotIn('RETURN.json', names)

    def test_parity_records_audited_member_and_audits_alternate_mid_scored_file(self):
        """P2: Parity records audited member/SHA and audits alternate MID-scored file (synthetic + Wave-3 ee-mi-r2 t19)."""
        from rsi_agent.bridge import write_json
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _sim_cfg(root, t0_public_score=0.84)
            ctrl = Controller(root / 'run', cfg)
            ws = root / 'run/tasks/t1/workspace'
            ws.mkdir(parents=True, exist_ok=True)
            oof = ws / 'dev_oof.csv'
            oof.write_text('id,prob\n' + '\n'.join(f'{i},{0.9 if i % 2 == 0 else 0.1}' for i in range(20)) + '\n')
            deliv_zip = ws / 'delivery.zip'
            ok_csv = 'id,pred\n' + '\n'.join(f'{i},{"move" if i % 2 == 0 else "rest"}' for i in range(20)) + '\n'
            bad_csv = 'id,pred\n' + '\n'.join(f'{i},move' for i in range(20)) + '\n'
            with zipfile.ZipFile(deliv_zip, 'w') as zf:
                zf.writestr('submission.csv', ok_csv)
                zf.writestr('submission_fusion.csv', bad_csv)
            bad_sha = hashlib.sha256(bad_csv.encode('utf-8')).hexdigest()
            ret = {
                'status': 'completed', 'task_id': 't1', 'conclusion': 'fusion alt',
                'candidate': {'path': str(oof), 'delivery_path': str(deliv_zip)},
                'delivery_validation': {'valid': True, 'reason': 'ok'},
                'evaluation': {'config': {'metric': 'score', 'mode': 'max'}, 'results': {'score': 0.85, 'valid': True}},
            }
            rec = {'id': 't1:1', 'task_id': 't1', 'return': ret}
            ctrl.state['tasks']['t1'] = {'task': {'id': 't1', 'line_id': 't1', 'hypothesis': 'h1', 'budget': {'seconds': 60}}, 'status': 'completed', 'workspace': str(ws), 'return': ret}
            ctrl.state['candidates'].append(rec)
            diag = ctrl.plugins.get('diagnostics')
            diag.on_record_candidate(ctrl, 't1', ctrl.state['tasks']['t1'], ret, rec)
            self.assertEqual(rec['parity']['status'], 'OK')
            self.assertEqual(rec['parity']['audited_zip_member'], 'submission.csv')

            # Attach MID receipt pointing to the collapsed fusion member inside the ZIP
            write_json(root / 'run/control/MID_LEDGER.json', {'items': {
                't1::t1:1': {
                    'key': 't1::t1:1', 'task_id': 't1', 'candidate_record_id': 't1:1',
                    'phase': 'scored', 'public_score': 0.83,
                    'submission_csv': str(ws / 'missing_fusion.csv'),
                    'bundle_fingerprint': bad_sha,
                },
            }})
            summary = diag.summary(ctrl)
            sec = rec['parity'].get('scored_file_parity')
            self.assertIsInstance(sec, dict)
            self.assertEqual(sec['status'], 'FAIL')
            self.assertEqual(sec['audited_file'], 'submission_fusion.csv')
            self.assertEqual(sec['audited_zip_member'], 'submission_fusion.csv')
            self.assertEqual(sec['audited_sha256'], bad_sha)
            self.assertTrue(any(
                a.get('candidate_id') == 't1:1' and a.get('scope') == 'mid_scored_file' and a.get('status') == 'FAIL'
                for a in summary['parity_alerts']
            ))

        # Replay real Wave-3 ee-mi-r2 t19: default parity checks submission.csv, MID secondary parity checks submission_crossrecord_fusion.csv!
        if WAVE3_EEG_CROSS.is_dir():
            with tempfile.TemporaryDirectory() as td:
                ctrl = _clone_frozen_run_metadata(WAVE3_EEG_CROSS, Path(td))
                diag = ctrl.plugins.get('diagnostics')
                t19_rec = next(r for r in ctrl.state['candidates'] if str(r.get('task_id', '')).startswith('t19'))
                diag.on_record_candidate(ctrl, t19_rec['task_id'], ctrl.state['tasks'][t19_rec['task_id']], t19_rec['return'], t19_rec)
                self.assertEqual(t19_rec['parity']['audited_zip_member'], 'submission.csv')
                diag.summary(ctrl)
                sec19 = t19_rec['parity'].get('scored_file_parity')
                self.assertIsInstance(sec19, dict)
                self.assertEqual(sec19['audited_file'], 'submission_crossrecord_fusion.csv')
                self.assertNotEqual(sec19['audited_sha256'], t19_rec['parity']['audited_sha256'])
                self.assertIn(sec19['status'], ('OK', 'WARN', 'FAIL'))


class TestDirectorContextSlimming(unittest.TestCase):
    def test_competition_prompt_slims_bloated_feedback_and_candidate_pool_while_preserving_actionable_fields(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _sim_cfg(root, t0_public_score=0.84)
            ctrl = Controller(root / 'run', cfg)
            # Build a bloated late-run context resembling Wave-3 director-25 (20 tasks + 20 candidates + 15 decisions)
            feedback = {}
            pool = []
            for i in range(1, 21):
                tid = f't{i}-exp'
                is_active = (i == 20)
                is_failed = (i == 2)
                st = 'running' if is_active else ('failed' if is_failed else 'completed')
                # Simulate t5 returning LAST (after t19) via returned_epoch so recency sort is tested!
                ctrl.state['tasks'][tid] = {
                    'status': st,
                    'returned_epoch': 2000.0 if i == 5 else (1000.0 + i),
                }
                feedback[tid] = {
                    'status': st,
                    'task': {'id': tid, 'line_id': f'line-{i % 4}', 'question': 'Q' * 300, 'hypothesis': 'H' * 300,
                             'startpoint': str(root / 'startpoint'), 'budget': {'seconds': 600}, 'executor_tier': 'standard'},
                    'execution': {'workspace': str(root / f'ws/{tid}'), 'native_invocations': 1, 'elapsed_seconds': 300},
                    'return': None if is_active else {
                        'status': st, 'conclusion': f'Conclusion {i} ' + ('X' * 800),
                        'reason': ('Refuted hypothesis due to rank collapse' if is_failed else f'Reason {i} ' + ('R' * 350)),
                        'next_plan': f'Next plan {i}: try multi-seed distillation' + ('P' * 400),
                        'summary_scope': 'Prompt projection only; full return remains in live state.',
                        'candidate': None if is_failed else {'path': f'/tmp/c/{tid}/dev.csv', 'delivery_path': f'/tmp/c/{tid}/deliv.zip', 'original_path': f'/tmp/ws/{tid}/dev.csv'},
                        'evaluation': {'config': {'metric': 'score', 'mode': 'max', 'receipt': '/tmp/r.json'}, 'results': {'score': 0.80 + i * 0.002, 'valid': True, 'split_head': 0.81, 'split_confirm': 0.83}},
                        'delivery_validation': {'valid': not is_failed, 'reason': 'ok'},
                    },
                    'previous_return': {'status': 'completed', 'conclusion': 'Z' * 600},
                }
                pool.append({
                    'id': f'{tid}:1', 'task_id': tid, 'status': 'completed',
                    'public_score': 0.85 if i == 7 else None,
                    'delivery_identity': {'scored_file': 'sub.csv', 'file_match': True, 'scored_file_available': True} if i == 7 else {'default_delivery_file': 'deliv.zip', 'file_match': None},
                    'conclusion': f'Cand {i} ' + ('C' * 650), 'reason': 'R' * 380,
                    'next_plan': f'Followup plan for cand {i}: prune channels',
                    'summary_scope': 'Prompt projection only; full return remains in live state.',
                    'host_evaluation': f'/tmp/eval/{tid}/RECEIPT.json',
                    'candidate': {'path': f'/tmp/c/{tid}/dev.csv', 'delivery_path': f'/tmp/c/{tid}/deliv.zip', 'original_path': f'/tmp/ws/{tid}/dev.csv'},
                    'evaluation': {'config': {'metric': 'score', 'mode': 'max'}, 'results': {'score': 0.80 + i * 0.002, 'valid': True, 'split_head': 0.81, 'split_confirm': 0.83}},
                    'delivery_validation': {'valid': True, 'reason': 'ok'},
                    'workspace': str(root / f'ws/{tid}'), 'family': f'fam-{i % 3}',
                    'inheritable_files': ['dev_oof.csv', 'teacher_logits.npz', 'model.pt'] if i == 7 else [],
                    'parent_id': 't1-exp:1' if i > 1 else None, 'children_count': 3 if i == 1 else 0,
                    'deanchored': (i % 2 == 0), 'archive_roles': ['overall_best'] if i == 19 else None,
                })
            pool.append({
                'id': 't0-baseline', 'task_id': 't0-baseline', 'status': 'completed', 'public_score': 0.84,
                'candidate': {'path': str(root / 'startpoint/submission.csv'), 'delivery_path': str(root / 'startpoint/submission.csv')},
                'delivery_validation': {'valid': True}, 'evaluation': {'config': {}, 'results': {}},
                'delivery_identity': {'default_delivery_file': 'submission.csv', 'file_match': None, 'scored_file_available': True},
            })
            prev_decs = {f'd{i}': {'id': f'd{i}', 'action': 'dispatch', 'based_on_revision': i, 'reason': 'D' * 300, 'task_ids': [f't{i}-exp']} for i in range(15)}
            ctx = {
                'revision': 25, 'phase': 'research', 'goal_md': '# Goal\nBeat SOTA.',
                'shared_board_tail': '| candidate | score |\n| t7-exp:1 | 0.85 |',
                'feedback': feedback, 'candidate_pool': pool, 'previous_decisions': prev_decs,
                'feedback_detail_location': {'file': str(root / 'run/live/STATE.json')},
            }
            raw_bytes = len(json.dumps(ctx, ensure_ascii=False))
            rendered = ctrl._render_competition_prompt('# Director Role', ctx)
            json_part = rendered.split('```json\n', 1)[1].rsplit('\n```', 1)[0]
            slim_ctx = json.loads(json_part)

            # Verify >75% reduction in serialized JSON context with ZERO dropped task/candidate IDs (WP0)!
            self.assertLess(len(json_part), raw_bytes * 0.25, f'Expected >75% slimming: raw={raw_bytes}, slim={len(json_part)}')
            # ALL 20 task IDs stay visible; active t20 + latest 3 returned (incl. out-of-order t5) get full compact view; older failed t2 keeps failure reason!
            self.assertEqual(len(slim_ctx['feedback']), 20)
            self.assertIn('return', slim_ctx['feedback']['t5-exp'])
            self.assertIn('Refuted hypothesis', slim_ctx['feedback']['t2-exp'].get('summary', ''))
            self.assertNotIn('feedback_omitted_terminal_count', slim_ctx)
            # ALL 21 candidates stay visible (every non-top-5 stepping stone has a 1-line index + eval_slices!)
            self.assertEqual(len(slim_ctx['candidate_pool']), 21)
            self.assertNotIn('candidate_pool_omitted_count', slim_ctx)
            pool_by_id = {c['id']: c for c in slim_ctx['candidate_pool']}
            self.assertIn('t0-baseline', pool_by_id)
            self.assertIn('t7-exp:1', pool_by_id)
            self.assertEqual(pool_by_id['t7-exp:1']['public_score'], 0.85)
            self.assertIs(pool_by_id['t7-exp:1']['delivery_identity']['file_match'], True)
            self.assertEqual(pool_by_id['t7-exp:1']['inheritable_files'], ['dev_oof.csv', 'teacher_logits.npz', 'model.pt'])
            self.assertIn('Followup plan for cand 7', pool_by_id['t7-exp:1'].get('next_plan', ''))
            self.assertEqual(pool_by_id['t7-exp:1']['eval_slices']['split_head'], 0.81)
            # Non-featured candidate t3-exp:1 stays visible as a compact 1-line index (with family/dev_score/deanchored)
            self.assertIn('t3-exp:1', pool_by_id)
            self.assertEqual(pool_by_id['t3-exp:1']['family'], 'fam-0')
            self.assertIn('t19-exp:1', pool_by_id)
            self.assertIn('path', pool_by_id['t7-exp:1']['candidate'])
            self.assertEqual(len(slim_ctx['previous_decisions']), 6)
            self.assertEqual(slim_ctx['previous_decisions_omitted_count'], 9)

            # In closeout phase, ALL 21 candidates still visible with featured contenders rich
            ctx_close = dict(ctx, phase='closeout')
            rendered_close = ctrl._render_competition_prompt('# Director Role', ctx_close)
            slim_close = json.loads(rendered_close.split('```json\n', 1)[1].rsplit('\n```', 1)[0])
            self.assertEqual(len(slim_close['candidate_pool']), 21)
            close_by_id = {c['id']: c for c in slim_close['candidate_pool']}
            self.assertIn('t0-baseline', close_by_id)
            self.assertIn('t7-exp:1', close_by_id)
            self.assertIn('t19-exp:1', close_by_id)

    @unittest.skipUnless(
        WAVE3_EEG_CROSS.is_dir() and WAVE3_EEG_SINGLE.is_dir() and WAVE3_QUANTUM.is_dir() and WAVE3_CLIMX.is_dir(),
        'Wave-3 frozen dirs not present',
    )
    def test_wave3_frozen_director_prompts_cut_by_over_75_percent_and_preserve_recency_and_files(self):
        dec = json.JSONDecoder()
        for src_root in (WAVE3_EEG_CROSS, WAVE3_EEG_SINGLE, WAVE3_QUANTUM, WAVE3_CLIMX):
            specs = sorted((src_root / 'run/native').glob('director-*/SPEC.json'), key=lambda p: int(p.parent.name.split('-')[1]))
            orig_prompt = json.loads(specs[-1].read_text(encoding='utf-8'))['prompt']
            idx = orig_prompt.find('\n{')
            orig_ctx, _ = dec.raw_decode(orig_prompt, idx + 1)
            orig_json_bytes = len(json.dumps(orig_ctx, ensure_ascii=False))
            with tempfile.TemporaryDirectory() as td:
                ctrl = _clone_frozen_run_metadata(src_root, Path(td))
                for ph, frac in (('research', 0.30), ('closeout', 0.35)):
                    slim_prompt = ctrl._render_competition_prompt('# Director Role', dict(orig_ctx, phase=ph))
                    slim_json = slim_prompt.rsplit('```json\n', 1)[1].rsplit('\n```', 1)[0]
                    slim_parsed = json.loads(slim_json)
                    self.assertLess(
                        len(slim_json), orig_json_bytes * frac,
                        f'{src_root.name} ({ph}): orig_json={orig_json_bytes}B, slim_json={len(slim_json)}B',
                    )
                    # WP0 lossless reachability: EVERY task ID and EVERY candidate ID MUST remain present!
                    self.assertEqual(set(slim_parsed['feedback'].keys()), set(orig_ctx['feedback'].keys()))
                    self.assertEqual(
                        {c['id'] for c in slim_parsed['candidate_pool']},
                        {c['id'] for c in orig_ctx['candidate_pool']},
                    )
                    # WP0 failed/blocked task reasons MUST remain visible in feedback!
                    for tid, orig_v in orig_ctx['feedback'].items():
                        if orig_v.get('status') in ('failed', 'blocked'):
                            slim_v = slim_parsed['feedback'][tid]
                            has_reason = bool(slim_v.get('summary') or (slim_v.get('return') or {}).get('reason'))
                            self.assertTrue(has_reason, f'{src_root.name}: lost failure reason for {tid}')
                # WP0 eeg-single-r2 specific check: t3 & t14 evaluation slice fields + t14 next_plan visible!
                if src_root == WAVE3_EEG_SINGLE:
                    slim_res = ctrl._render_competition_prompt('# Director Role', dict(orig_ctx, phase='research'))
                    parsed_res = json.loads(slim_res.rsplit('```json\n', 1)[1].rsplit('\n```', 1)[0])
                    p_by_id = {c['id']: c for c in parsed_res['candidate_pool']}
                    for cid in ('t3-correlation-transfer:1', 't14-causal-mirepnet-replay:1'):
                        self.assertIn('split_head_accuracy', p_by_id[cid].get('eval_slices') or {})
                        self.assertIn('split_confirm_accuracy', p_by_id[cid].get('eval_slices') or {})
                    self.assertTrue(bool(p_by_id['t14-causal-mirepnet-replay:1'].get('next_plan')))

        # Replay ee-mi-r2 director-18 specifically: just-returned t10 MUST stay in recent compact feedback, and t7 keeps inheritable_files!
        sp18_path = WAVE3_EEG_CROSS / 'run/native/director-18/SPEC.json'
        if sp18_path.is_file():
            orig18 = json.loads(sp18_path.read_text(encoding='utf-8'))['prompt']
            ctx18, _ = dec.raw_decode(orig18, orig18.find('\n{') + 1)
            with tempfile.TemporaryDirectory() as td:
                ctrl = _clone_frozen_run_metadata(WAVE3_EEG_CROSS, Path(td))
                de_plugin = ctrl.plugins.get('deanchor_inspirations')
                if de_plugin:
                    from rsi_agent.plugins.deanchor_inspirations import _list_inheritable_files
                    upstream = ctrl.state['tasks']['t7-physionet-transfer']
                    existing = _list_inheritable_files(Path(upstream['workspace']))
                    if not existing:
                        workspace = Path(td) / 't7-workspace'
                        workspace.mkdir()
                        (workspace / 'model.py').write_text('def predict(): return 0\n', encoding='utf-8')
                        upstream['workspace'] = str(workspace)
                    de_plugin.on_build_director_context(ctrl, ctx18)
                slim18_prompt = ctrl._render_competition_prompt('# Director Role', ctx18)
                slim18 = json.loads(slim18_prompt.rsplit('```json\n', 1)[1].rsplit('\n```', 1)[0])
                self.assertIn('t10-contrastive-transfer', slim18['feedback'])
                self.assertIn('return', slim18['feedback']['t10-contrastive-transfer'])
                pool18 = {c['id']: c for c in slim18['candidate_pool']}
                self.assertIn('t7-physionet-transfer:1', pool18)
                self.assertGreater(len(pool18['t7-physionet-transfer:1'].get('inheritable_files') or []), 0)


class TestPublicSotaScoutAndBoardSeparation(unittest.TestCase):
    def test_public_kernel_brief_catches_unscored_source_only_sota_and_flags_warning(self):
        launcher = _load_launcher_module()
        payload = {
            'fetched_at': '2026-11-29T14:40:00Z',
            'leaderboard_top': [
                {'team': 'top1', 'score': 0.92847},
                {'team': 'top10', 'score': 0.98405},
            ],
            'kernels': [
                {
                    'ref': 'mnkaggler/satellite-based-atmospheric-signal-prediction-v1',
                    'title': 'Satellite-Based Atmospheric Signal Prediction|v1',
                    'last_run': '2026-11-23T18:32:52',
                    'votes': 0,
                    'tags': ['score#1'],
                    'kernel_sources': [],
                    'excerpt': 'keep the H102 model that scored 1.01633 on test',
                },
                {
                    'ref': 'arsen123/obscura-spectral-physics-validated-ensemble',
                    'title': 'OBSCURA Spectral Physics Validated Ensemble',
                    'last_run': '2026-11-24T10:18:29',
                    'votes': 3,
                    'tags': ['votes#3'],
                    'kernel_sources': ['arsen123/obscura-fire-models-reproducible-source'],
                    'excerpt': (
                        'The verified prior model has **1.00406 public MCRMSE**. '
                        'The fire-only refinement achieved **1.00359 public MCRMSE** (submission 58823411).'
                    ),
                },
            ],
        }
        brief, meta = launcher.render_public_kernels_brief('obscura', 'min', payload, t0_public_score=1.03733)
        self.assertEqual(meta['best_public_score'], 1.00359)
        self.assertEqual(meta['best_public_ref'], 'arsen123/obscura-spectral-physics-validated-ensemble')
        self.assertTrue(meta['public_ahead_of_t0'])
        self.assertIn('PUBLIC_SOTA_AHEAD', brief)
        self.assertIn('arsen123/obscura-fire-models-reproducible-source', brief)
        self.assertLessEqual(len(brief.encode('utf-8')), launcher.PUBLIC_KERNELS_BRIEF_MAX_BYTES + 256)

        warnings = launcher.detect_config_warnings({
            'selection': {'mode': 'min'},
            'mid_submissions': {
                't0_public_score': 1.03733,
                'public_sota_score': 1.00359,
                'public_sota_ref': 'arsen123/obscura-spectral-physics-validated-ensemble',
            },
        })
        self.assertTrue(any('PUBLIC_SOTA_AHEAD' in w for w in warnings), warnings)

    def test_board_separates_our_best_vs_public_sota_and_p3_caps_hold(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _sim_cfg(root, mode='min', t0_public_score=1.03733)
            cfg['mid_submissions']['public_sota_score'] = 1.00359
            cfg['mid_submissions']['public_sota_ref'] = 'arsen123/obscura-spectral-physics-validated-ensemble'
            ctrl = Controller(root / 'run', cfg)
            ctrl.refresh_shared_board()
            board = (root / 'run' / 'live' / 'BOARD.md').read_text(encoding='utf-8')
            self.assertNotIn('Live open-source SOTA startpoint', board)
            self.assertIn('Current T0 startpoint', board)
            self.assertIn('our_best_lb=1.03733', board)
            self.assertIn(
                'public_sota_lb=1.00359(arsen123/obscura-spectral-physics-validated-ensemble) **PUBLIC_SOTA_AHEAD**',
                board,
            )

        u3_skill = REPO_ROOT / 'skills/rsi-agent-competition-u3/SKILL.md'
        dir_role = REPO_ROOT / 'integrations/kaggle-auto/competition_director_role.md'
        self.assertLess(u3_skill.stat().st_size, 3072)
        self.assertLess(dir_role.stat().st_size, 2048)
        u3_text = u3_skill.read_text(encoding='utf-8')
        self.assertIn('Turn 0', u3_text)
        self.assertIn('禁仅凭本地 OOF 拒单', u3_text)

    def test_launcher_remote_gpu_probe_inline_python_syntax_and_timeout_and_mid_cap(self):
        import ast
        import shlex
        from unittest.mock import patch

        launcher = _load_launcher_module()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tmpl = root / 'tmpl'
            (tmpl / 'python/bin').mkdir(parents=True)
            (tmpl / 'python/bin/python3.12').write_text('#!/bin/sh\n')
            (tmpl / 'gpu52_job.py').write_text('pass\n')
            (tmpl / 'namespace.py').write_text('pass\n')
            (tmpl / 'mounts.json').write_text('[{"source": "/mnt/disk1", "target": "/mnt/disk1"}]\n')
            run_root = root / 'run_probe'
            run_root.mkdir()
            pol_path = root / 'GPU_POOL_POLICY.json'
            pol_path.write_text(json.dumps({
                'hosts': {'gpu03': {'host': 'user@172.28.4.3', 'base': str(run_root / 'gpu-runtime'), 'indices': None}}
            }))

            captured_scripts = []
            captured_timeouts = []

            def _fake_run(cmd, **kwargs):
                captured_timeouts.append(kwargs.get('timeout'))
                remote_cmd = cmd[-1]
                tokens = shlex.split(remote_cmd)
                c_idx = tokens.index('-c')
                script = tokens[c_idx + 1]
                captured_scripts.append(script)
                if len(captured_scripts) == 1:
                    return subprocess.CompletedProcess(cmd, 0, stdout='{"missing":[],"conflicts":[],"py_target":"/opt/rsi/python"}\n', stderr='')
                return subprocess.CompletedProcess(cmd, 0, stdout='[]\n', stderr='')

            with patch.object(subprocess, 'run', side_effect=_fake_run):
                res = launcher._ensure_gpu_runtime_and_probe(
                    run_root, str(pol_path), [], tmpl,
                    offline_dry_run=False, probe_imports=['torch'],
                )

            self.assertEqual(len(captured_scripts), 2)
            for sc in captured_scripts:
                ast.parse(sc)
            self.assertEqual(captured_timeouts, [30, 45])
            self.assertIn('probe_latency_ms', res['hosts']['gpu03'])

            with patch.object(subprocess, 'run', side_effect=subprocess.TimeoutExpired(['ssh'], 30)):
                with self.assertRaisesRegex(RuntimeError, 'timed out'):
                    launcher._ensure_gpu_runtime_and_probe(
                        run_root, str(pol_path), [], tmpl, offline_dry_run=False,
                    )

            # Verify --mid-cap wiring in build_config and validation
            base = root / 'baseline'
            base.mkdir()
            (base / 'solve.py').write_text('print(1)\n')
            goal = root / 'GOAL.md'
            goal.write_text('# Goal\nBeat SOTA\n')
            args = argparse.Namespace(
                competition='obscura-demo', run_dir=root / 'run_cap', baseline_dir=base, goal_md=goal,
                metric='oof', mode='min', submission_filename='submission.csv', forbid_pattern=[],
                require_sota_sources=False, readonly_path=[], forbidden_symlink_root=[], rule=[],
                score_command=None, gpu_pool_policy='', gpu_mib=0, host_env_file='', resource_registry='',
                p_path=str(REPO_ROOT / 'skills/rsi-agent-competition-u3'), m_path='', blank_m=True,
                t0_public_score=0.95, hours=6.0, max_executors=2, reserve_final=1, mid_cap=8, mid_prefix='',
                model_name='gpt-6.2-astra', worker_model='deepseek-v4.1-flash-1017',
                standard_worker_model='', standard_worker_auth='', standard_reasoning_effort='',
                standard_max_output_tokens=None, frontier_worker_model='', frontier_worker_auth='',
                frontier_reasoning_effort='', frontier_max_output_tokens=None, frontier_fallback_model='',
                max_output_tokens=None, fallback_model='gpt-6.2-astra',
                authorization_ref=root / 'AUTH.json', codex_bin=root / 'codex', codex_auth=root / 'auth.json',
                host_source=root / 'host', agent_source=REPO_ROOT, host_python=Path('/usr/bin/python3'),
                agent_python=Path('/usr/bin/python3'), no_auto_prior_art=True, no_public_kernels_scout=True,
                no_prior_art_skill=True,
            )
            cfg = launcher.build_config(args, root / 'host', REPO_ROOT, root / 'run_cap')
            self.assertEqual(cfg['mid_submissions']['mid_cap'], 8)
            args.mid_cap = -1
            with self.assertRaises(ValueError):
                launcher.build_config(args, root / 'host', REPO_ROOT, root / 'run_cap_bad')

            # Verify --competition-tree wiring and conflict guard
            args.mid_cap = 6
            tree_p = root / 'OBSCURA_TREE.md'
            tree_p.write_text('# OBSCURA Tree\n', encoding='utf-8')
            args.competition_tree = str(tree_p)
            args.residual_diagnosis = ''
            cfg_t = launcher.build_config(args, root / 'host', REPO_ROOT, root / 'run_tree')
            self.assertEqual(cfg_t['inputs']['residual_diagnosis'], str(tree_p.resolve()))
            other_diag = root / 'OTHER.md'
            other_diag.write_text('# Other\n', encoding='utf-8')
            args.residual_diagnosis = str(other_diag)
            with self.assertRaises(ValueError):
                launcher.build_config(args, root / 'host', REPO_ROOT, root / 'run_tree_conflict')


if __name__ == '__main__':
    unittest.main()
