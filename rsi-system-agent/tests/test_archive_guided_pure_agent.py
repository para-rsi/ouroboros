"""Tests for the 4-layer Archive-Guided Pure Agent primitives."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

from rsi_agent.bridge import read_json, write_json
from rsi_agent.director import Controller, validate
from rsi_agent.director_native import output_schema
from test_director_model_routing_and_failover import _assert_openai_strict_schema, _post_gateway


def _make_run_fixture(tmp_path, *, executor_tiers=None, anchor_dir=None, sdk_dir=None):
    tmp = Path(tmp_path)
    p_dir = tmp / 'P'
    m_dir = tmp / 'M'
    h_dir = tmp / 'H'
    sp_dir = tmp / 'startpoint'
    p_dir.mkdir()
    m_dir.mkdir()
    h_dir.mkdir()
    sp_dir.mkdir()
    (p_dir / 'SKILL.md').write_text('# P\n')
    (m_dir / 'INDEX.md').write_text('# M\n')
    (h_dir / 'old_patch.md').write_text('legacy patch note\n')
    (sp_dir / 'TASK.md').write_text('# Task\n')
    (sp_dir / 'baseline.txt').write_text('base\n')

    ro = []
    if anchor_dir is not None:
        ro.append({'source': str(anchor_dir), 'target': '/study/materials', 'anchor': True})
    if sdk_dir is not None:
        ro.append({'source': str(sdk_dir), 'target': '/study/sdk'})

    cfg = {
        'schema_version': 1,
        'condition': 'D',
        'backend': 'simulation',
        'max_executors': 2,
        'model': {'name': 'std-model', 'base_url': 'http://127.0.0.1:1'},
        'director_model': {'name': 'dir-model'},
        'inputs': {
            'p_path': str(p_dir),
            'm_path': str(m_dir),
            'p_version': 'p-test',
            'm_version': 'm-test',
            'history_paths': [str(h_dir)],
        },
        'task': {
            'question': 'Solve test task',
            'hypothesis': 'Test hypothesis',
            'startpoint': str(sp_dir),
            'metrics': {'primary': 'dev_score', 'direction': 'max'},
            'rules': ['rule'],
            'return_conditions': ['return'],
            'boundaries': ['boundary'],
        },
        'native': {'readonly_paths': ro},
        'budget': {
            'deadline_epoch': int(time.time()) + 600,
            'max_output_tokens': 512,
            'gpu_seconds': 0,
        },
        'selection': {'metric': 'dev_score', 'mode': 'max'},
        'simulation': {'decisions': {}, 'tasks': {}},
    }
    if executor_tiers is not None:
        cfg['executor_tiers'] = executor_tiers
    return cfg, sp_dir


def _task_spec(tid, startpoint, **extra):
    spec = {
        'id': tid,
        'line_id': tid,
        'question': f'Q {tid}',
        'hypothesis': f'H {tid}',
        'startpoint': str(startpoint),
        'metrics': {'primary': 'dev_score', 'direction': 'max', 'threshold_reference': None},
        'rules': ['r'],
        'budget': {'seconds': 120, 'gpu_seconds': 0},
        'return_conditions': ['c'],
        'boundaries': ['b'],
    }
    spec.update(extra)
    return spec


class ArchiveGuidedPureAgentTests(unittest.TestCase):
    def test_output_schema_remains_openai_strict_with_archive_fields(self):
        d_schema = output_schema('director')
        e_schema = output_schema('executor')
        _assert_openai_strict_schema(self, d_schema, 'director')
        _assert_openai_strict_schema(self, e_schema, 'executor')
        task_props = d_schema['properties']['tasks']['items']['properties']
        for field in ('executor_tier', 'family', 'deanchor', 'inspiration_ids'):
            self.assertIn(field, task_props)
        self.assertIn('family', e_schema['properties'])

    def test_executor_tiers_validation_routing_and_resume(self):
        seen = []

        class Upstream(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                seen.append(data['model'])
                body = json.dumps({'type': 'response.completed', 'response': {'model': data['model'], 'usage': {'input_tokens': 5, 'output_tokens': 3}}}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tiers = {'standard': {'name': 'std-model'}, 'frontier': {'name': 'frontier-model'}}
                cfg, sp_dir = _make_run_fixture(tmp, executor_tiers=tiers)
                cfg['model']['base_url'] = f'http://127.0.0.1:{srv.server_address[1]}'

                # Reject malformed executor_tiers
                bad = dict(cfg, executor_tiers={'standard': {}})
                with self.assertRaises(ValueError):
                    validate(bad)

                run_dir = Path(tmp) / 'run'
                ctrl = Controller(run_dir, cfg)
                try:
                    # Unknown tier fails dispatch
                    with self.assertRaisesRegex(ValueError, 'Unknown executor_tier'):
                        ctrl.dispatch(_task_spec('t-bad', sp_dir, executor_tier='nonexistent'))

                    ctrl.dispatch(_task_spec('t-std', sp_dir, executor_tier='standard'))
                    ctrl.dispatch(_task_spec('t-frt', sp_dir, executor_tier='frontier'))

                    port = ctrl.budget.start('k')
                    # Standard owner allowed std-model, rejected frontier-model
                    self.assertEqual(_post_gateway(port, 't-std', {'model': 'std-model', 'max_output_tokens': 64})[0], 200)
                    self.assertEqual(_post_gateway(port, 't-std', {'model': 'frontier-model', 'max_output_tokens': 64})[0], 400)
                    # Frontier owner allowed frontier-model, rejected std-model
                    self.assertEqual(_post_gateway(port, 't-frt', {'model': 'frontier-model', 'max_output_tokens': 64})[0], 200)
                    self.assertEqual(_post_gateway(port, 't-frt', {'model': 'std-model', 'max_output_tokens': 64})[0], 400)
                    # Director owner routed to director_model
                    self.assertEqual(_post_gateway(port, 'director-0', {'model': 'dir-model', 'max_output_tokens': 64})[0], 200)
                    self.assertEqual(seen, ['std-model', 'frontier-model', 'dir-model'])
                finally:
                    ctrl.budget.close()

                # Resume restores owner_models automatically
                resumed = Controller(run_dir, resume=True)
                try:
                    self.assertEqual(resumed.budget.owner_models['t-std']['name'], 'std-model')
                    self.assertEqual(resumed.budget.owner_models['t-frt']['name'], 'frontier-model')
                    self.assertEqual(resumed._resolve_model_cfg('executor', resumed.state['tasks']['t-frt'])['name'], 'frontier-model')
                finally:
                    resumed.budget.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_deanchor_hides_anchor_mounts_history_and_unrelated_workspaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            anchor_dir = Path(tmp) / 'materials'
            sdk_dir = Path(tmp) / 'sdk'
            anchor_dir.mkdir()
            sdk_dir.mkdir()
            cfg, sp_dir = _make_run_fixture(tmp, anchor_dir=anchor_dir, sdk_dir=sdk_dir)
            run_dir = Path(tmp) / 'run'
            ctrl = Controller(run_dir, cfg)
            try:
                # Seed a prior finished task workspace
                prior_ws = run_dir / 'tasks' / 't0-prior' / 'workspace'
                prior_ws.mkdir(parents=True)
                (prior_ws / 'old.py').write_text('x=1\n')
                ctrl.state['tasks']['t0-prior'] = {
                    'task': _task_spec('t0-prior', sp_dir),
                    'status': 'completed',
                    'workspace': str(prior_ws),
                }

                # Dispatch one normal task and one de-anchored task
                cfg_tasks = ctrl.config['simulation']['tasks']
                for tid in ('t-normal', 't-clean'):
                    cfg_tasks[tid] = {'output': {
                        'schema_version': 1, 'task_id': tid, 'action': 'finish', 'status': 'completed',
                        'conclusion': 'ok', 'reason': 'ok', 'evidence_level': 'sim',
                        'evaluation': {'config': {}, 'results': {'dev_score': 1.0}},
                        'negative_findings': [], 'artifacts': [], 'raw_records': [], 'candidate': None,
                    }}
                ctrl.dispatch(_task_spec('t-normal', sp_dir, deanchor=False))
                ctrl.dispatch(_task_spec('t-clean', sp_dir, deanchor=True, family='greenfield-x'))
                ctrl.start_pending()

                spec_normal = read_json(run_dir / 'native/t-normal/SPEC.json')
                spec_clean = read_json(run_dir / 'native/t-clean/SPEC.json')

                # Normal task sees /study/materials (without 'anchor' key), inputs/, and prior_ws
                normal_targets = [r['target'] for r in spec_normal['native']['readonly_paths']]
                self.assertIn('/study/materials', normal_targets)
                self.assertIn('/study/sdk', normal_targets)
                self.assertTrue(all('anchor' not in r for r in spec_normal['native']['readonly_paths']))
                self.assertIn(str(run_dir / 'inputs'), spec_normal['readonly'])
                self.assertIn(str(prior_ws), spec_normal['readonly'])

                # De-anchored task hides /study/materials, inputs/history, and prior_ws
                clean_targets = [r['target'] for r in spec_clean['native']['readonly_paths']]
                self.assertNotIn('/study/materials', clean_targets)
                self.assertIn('/study/sdk', clean_targets)
                self.assertNotIn(str(run_dir / 'inputs'), spec_clean['readonly'])
                self.assertNotIn(str(run_dir / 'inputs/history'), spec_clean['readonly'])
                self.assertIn(str(run_dir / 'inputs/p_path'), spec_clean['readonly'])
                self.assertNotIn(str(prior_ws), spec_clean['readonly'])
                self.assertIn('"deanchor": true', spec_clean['prompt'])
                self.assertIn('"history_paths": []', spec_clean['prompt'])

                for p in ctrl.processes.values():
                    p.wait(timeout=5)
            finally:
                ctrl.budget.close()

    def test_unified_archive_stepping_stone_relay_and_inspirations(self):
        with tempfile.TemporaryDirectory() as tmp:
            tiers = {'standard': {'name': 'std-model'}, 'frontier': {'name': 'frontier-model'}}
            cfg, sp_dir = _make_run_fixture(tmp, executor_tiers=tiers)
            run_dir = Path(tmp) / 'run'
            ctrl = Controller(run_dir, cfg)
            try:
                # Register baseline T0 (score 27.11)
                base_file = run_dir / 'inputs/startpoint/baseline.txt'
                ctrl.state['candidates'].append({
                    'id': 'baseline-t0', 'task_id': 'baseline-t0', 'source': 'host_qualified_startpoint',
                    'family': 'baseline', 'code_parent_candidate_id': None, 'deanchored': False,
                    'inspiration_ids': [], 'followups': [],
                    'return': {
                        'status': 'completed', 'task_id': 'baseline-t0',
                        'candidate': {'path': str(base_file)},
                        'evaluation': {'config': {'metric': 'dev_score', 'mode': 'max'}, 'results': {'dev_score': 27.11}},
                    },
                })

                # Stage 1A: greenfield prototype t1 (score 25.0 < baseline 27.11)
                ctrl.dispatch(_task_spec('t1', sp_dir, deanchor=True, family='packed-consumer', executor_tier='frontier'))
                ws1 = Path(ctrl.state['tasks']['t1']['workspace'])
                ws1.mkdir(parents=True)
                cand1 = ws1 / 'v1.bin'
                cand1.write_text('v1-packed')
                ctrl.state['tasks']['t1']['native_invocations'] = 1
                ctrl.finish_return('t1', ctrl.state['tasks']['t1'], {
                    'schema_version': 1, 'task_id': 't1', 'action': 'finish', 'status': 'completed',
                    'conclusion': 'Greenfield V1 verified at 25.0', 'reason': 'stepping stone',
                    'evidence_level': 'host', 'family': 'packed-consumer',
                    'evaluation': {'config': {'metric': 'dev_score', 'mode': 'max'}, 'results': {'dev_score': 25.0}},
                    'negative_findings': [], 'artifacts': [], 'raw_records': [],
                    'candidate': {'path': str(cand1)},
                })

                # Stage 1B: second orthogonal family t2 (score 25.5)
                ctrl.dispatch(_task_spec('t2', sp_dir, deanchor=True, family='alt-family', executor_tier='frontier'))
                ws2 = Path(ctrl.state['tasks']['t2']['workspace'])
                ws2.mkdir(parents=True)
                cand2 = ws2 / 'v1_alt.bin'
                cand2.write_text('v1-alt')
                ctrl.state['tasks']['t2']['native_invocations'] = 1
                ctrl.finish_return('t2', ctrl.state['tasks']['t2'], {
                    'schema_version': 1, 'task_id': 't2', 'action': 'finish', 'status': 'completed',
                    'conclusion': 'Alt family verified at 25.5', 'reason': 'stepping stone',
                    'evidence_level': 'host', 'family': 'alt-family',
                    'evaluation': {'config': {'metric': 'dev_score', 'mode': 'max'}, 'results': {'dev_score': 25.5}},
                    'negative_findings': [], 'artifacts': [], 'raw_records': [],
                    'candidate': {'path': str(cand2)},
                })

                # Verify archive metadata before Stage 2: children_count == 0 for both new families
                counts = ctrl._archive_children_counts()
                self.assertEqual(counts.get('t1:1', 0), 0)
                self.assertEqual(counts.get('t2:1', 0), 0)
                t1_rec = next(r for r in ctrl.state['candidates'] if r['id'] == 't1:1')
                self.assertEqual(t1_rec['family'], 'packed-consumer')
                self.assertIsNone(t1_rec['code_parent_candidate_id'])
                self.assertTrue(t1_rec['deanchored'])

                # Verify Stage 2 refine on t1:1 with inspiration t2:1
                ctrl.config['simulation']['tasks']['t3'] = {'output': {
                    'schema_version': 1, 'task_id': 't3', 'action': 'finish', 'status': 'completed',
                    'conclusion': 'ok', 'reason': 'ok', 'evidence_level': 'sim',
                    'evaluation': {'config': {}, 'results': {'dev_score': 29.5}},
                    'negative_findings': [], 'artifacts': [], 'raw_records': [], 'candidate': None,
                }}
                # Unknown inspiration_id rejected
                with self.assertRaisesRegex(ValueError, 'Unknown inspiration candidate_id'):
                    ctrl.dispatch(_task_spec('t-bad-insp', ws1, inspiration_ids=['missing:1']))

                ctrl.dispatch(_task_spec(
                    't3', ws1, followup_candidate_id='t1:1',
                    deanchor=True, family='packed-consumer',
                    inspiration_ids=['t2:1'], executor_tier='frontier',
                ))
                ctrl.start_pending()

                # children_count for t1:1 incremented to 1, while t2:1 stays 0
                counts2 = ctrl._archive_children_counts()
                self.assertEqual(counts2.get('t1:1', 0), 1)
                self.assertEqual(counts2.get('t2:1', 0), 0)

                # t3 SPEC mounts t2 workspace read-only even though deanchor=True, and uses frontier-model
                spec3 = read_json(run_dir / 'native/t3/SPEC.json')
                self.assertEqual(spec3['model'], 'frontier-model')
                self.assertIn(str(ws2), spec3['readonly'])
                self.assertIn('"alt-family"', spec3['prompt'])
                self.assertIn('"t2:1"', spec3['prompt'])

                # Complete t3 with winning candidate (score 29.5 > baseline 27.11)
                for p in ctrl.processes.values():
                    p.wait(timeout=5)
                ws3 = Path(ctrl.state['tasks']['t3']['workspace'])
                cand3 = ws3 / 'v2.bin'
                cand3.write_text('v2-refined')
                ctrl.finish_return('t3', ctrl.state['tasks']['t3'], {
                    'schema_version': 1, 'task_id': 't3', 'action': 'finish', 'status': 'completed',
                    'conclusion': 'Stage-2 refined packed-consumer hits 29.5', 'reason': 'beat baseline',
                    'evidence_level': 'host', 'family': 'packed-consumer',
                    'evaluation': {'config': {'metric': 'dev_score', 'mode': 'max'}, 'results': {'dev_score': 29.5}},
                    'negative_findings': [], 'artifacts': [], 'raw_records': [],
                    'candidate': {'path': str(cand3)},
                })
                t3_rec = next(r for r in ctrl.state['candidates'] if r['id'] == 't3:1')
                self.assertEqual(t3_rec['code_parent_candidate_id'], 't1:1')
                self.assertEqual(t3_rec['inspiration_ids'], ['t2:1'])

                # Director prompt exposes candidate_pool with lineage & executor_tiers
                ctrl.config['simulation']['decisions'][str(ctrl.state['revision'])] = {
                    'output': {'id': 'd0', 'action': 'wait', 'based_on_revision': ctrl.state['revision'],
                               'reason': 'check', 'evidence_refs': []}
                }
                ctrl.start_director()
                d_spec = read_json(run_dir / 'native/director-0/SPEC.json')
                self.assertIn('"children_count": 1', d_spec['prompt'])
                self.assertIn('"parent_id": "t1:1"', d_spec['prompt'])
                self.assertIn('"executor_tiers"', d_spec['prompt'])
                for p in ctrl.processes.values():
                    p.wait(timeout=5)

                # Delivery selection picks best score (29.5), ignoring lower stepping stones
                self.assertTrue(ctrl.choose_best())
                self.assertEqual(ctrl.state['selection']['task_id'], 't3')
            finally:
                ctrl.budget.close()


if __name__ == '__main__':
    unittest.main()
