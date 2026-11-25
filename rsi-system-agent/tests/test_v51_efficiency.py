"""Unit tests for v5.1 per-epoch efficiency optimizations (no live model/GPU calls)."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from rsi_agent.bridge import read_json, write_json
from rsi_agent.director import Controller, failure
from rsi_agent.director_budget import ModelBudget, _compact_usage
from rsi_agent.host_tools import assets
from rsi_agent.plugins.tier_routing import TierRoutingPlugin


class V51EfficiencyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        for name in ('p', 'm', 'start', 'history'):
            (self.base / name).mkdir()
            (self.base / name / 'INDEX.md').write_text(name)
        (self.base / 'start/solver.py').write_text('print(42)\n')
        (self.base / 'p/SKILL.md').write_text('Frozen method fixture')
        self.root = self.base / 'run'
        self.config = {
            'schema_version': 1, 'condition': 'D', 'backend': 'simulation', 'max_executors': 2,
            'budget': {
                'deadline_epoch': time.time() + 600, 'model_requests': 50,
                'request_bytes': 1000000, 'max_output_tokens': 256, 'gpu_seconds': 0,
            },
            'model': {'name': 'fixture', 'base_url': 'http://127.0.0.1:9'},
            'inputs': {
                'p_path': str(self.base / 'p'), 'm_path': str(self.base / 'm'),
                'history_paths': [str(self.base / 'history')], 'p_version': 'fixture-p', 'm_version': 'fixture-m',
            },
            'task': {
                'question': 'CPU fixture', 'hypothesis': 'fixture', 'startpoint': str(self.base / 'start'),
                'metrics': {'metric': 'dev', 'direction': 'max'}, 'rules': ['CPU fixture'],
                'return_conditions': ['fixture'], 'boundaries': [],
            },
            'simulation': {'decisions': {}, 'tasks': {}},
        }

    def _task(self, name, seconds=300):
        return dict(self.config['task'], id=name, budget={'seconds': seconds})

    def _result(self, name, score=1.0, action='checkpoint'):
        res = failure(name, '')
        res.update(
            status='completed', action=action, conclusion='ok', evidence_level='simulation',
            evaluation={'config': {'metric': 'dev', 'mode': 'max'}, 'results': {'dev': score}},
            candidate={'path': 'solver.py'},
        )
        return res

    # --- 1. COST.json attribution stripping & lock contention ---
    def test_budget_strips_usage_attribution_and_keeps_lock_fast_under_concurrency(self):
        raw_usage = {
            'input_tokens': 12000,
            'output_tokens': 350,
            'input_tokens_details': {'cached_tokens': 9500},
            'attribution': {'items': [{'key': f'k{i}', 'tokens': i} for i in range(500)]},
            'extra_blob': 'x' * 5000,
        }
        compact = _compact_usage(raw_usage)
        self.assertEqual(compact['input_tokens'], 12000)
        self.assertEqual(compact['output_tokens'], 350)
        self.assertEqual(compact['input_tokens_details'], {'cached_tokens': 9500})
        self.assertNotIn('attribution', compact)
        self.assertNotIn('extra_blob', compact)

        budget_dir = self.base / 'budget-run'
        budget_dir.mkdir()
        b_cfg = copy.deepcopy(self.config)
        b_cfg['started_epoch'] = time.time()
        b_cfg['budget'].update(model_requests=1000, request_bytes=100_000_000, max_output_tokens=1024)
        b_cfg['model'] = {'name': 'gpt-5.4', 'base_url': 'http://127.0.0.1:9'}
        budget = ModelBudget(budget_dir, b_cfg)
        waits = []

        def worker(idx):
            for j in range(30):
                t0 = time.monotonic()
                budget.record_external_usage(
                    f't-{idx}', 'gpt-5.4',
                    {'input_tokens': 1000 + j, 'cached_input_tokens': 800, 'output_tokens': 120},
                )
                waits.append(time.monotonic() - t0)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        budget.close()

        cost_doc = read_json(budget_dir / 'COST.json')
        self.assertEqual(cost_doc['model_requests'], 240)
        self.assertEqual(len(cost_doc['requests']), 240)
        for req in cost_doc['requests']:
            self.assertNotIn('attribution', req.get('usage') or {})
        waits.sort()
        p95 = waits[int(0.95 * len(waits))]
        self.assertLess(p95, 0.25, f'p95 record_external_usage latency too high: {p95:.4f}s')

    # --- 2. publish_live throttles GPU_BUDGET sync ---
    def test_publish_live_throttles_unchanged_gpu_budget_saves(self):
        c = Controller(self.root, self.config)
        self.addCleanup(c.budget.close)
        c.config['budget']['gpu_seconds'] = 600
        ledger = self.root / 'control/GPU_BUDGET.json'
        ledger.parent.mkdir(parents=True, exist_ok=True)
        write_json(ledger, {'jobs': {'j1': {'charged_seconds': 12.5, 'reserved_seconds': 0}}})

        save_calls = []
        orig_save = c.budget.save

        def count_save(*a, **kw):
            save_calls.append(1)
            return orig_save(*a, **kw)

        c.budget.save = count_save
        c.publish_live(force=True)
        self.assertEqual(len(save_calls), 1)
        # Unchanged file + repeated publish_live -> zero extra budget.save() calls.
        c.publish_live(force=True)
        c.publish_live(force=False)
        self.assertEqual(len(save_calls), 1)

        # Updating GPU_BUDGET.json changes mtime/size -> triggers sync on force=True.
        time.sleep(0.02)
        write_json(ledger, {'jobs': {'j1': {'charged_seconds': 45.0, 'reserved_seconds': 0}}})
        c.publish_live(force=True)
        self.assertEqual(len(save_calls), 2)
        self.assertEqual(c.budget.data['gpu_job_wall_seconds'], 45.0)

    # --- 3. Director full-slot checkpoint wake gating & flush ---
    def test_full_slot_checkpoint_defers_director_wake_until_slot_frees_or_mid_best(self):
        cfg = copy.deepcopy(self.config)
        cfg['director_checkpoint_coalesce_seconds'] = 1500
        cfg['max_executors'] = 2
        c = Controller(self.root, cfg)
        self.addCleanup(c.budget.close)
        c.state['last_director_completed_epoch'] = time.time()
        c.dispatch(self._task('t1'))
        c.dispatch(self._task('t2'))
        for tid in ('t1', 't2'):
            e = c.state['tasks'][tid]
            work = Path(e['workspace'])
            work.mkdir(parents=True, exist_ok=True)
            (work / 'solver.py').write_text('print(1)\n')
            e['status'] = 'running'
            e['deadline_epoch'] = time.time() + 300
            e['evidence'] = str(self.root / 'native' / tid)
            e['output'] = str(work / 'RETURN.json')
            Path(e['evidence']).mkdir(parents=True, exist_ok=True)

        rev_before = c.state['revision']
        res1 = self._result('t1', score=0.5, action='checkpoint')
        res1['candidate']['path'] = str(Path(c.state['tasks']['t1']['workspace']) / 'solver.py')
        c.finish_return('t1', c.state['tasks']['t1'], res1)
        # Both slots are still occupied (t1 requeued pending, t2 running) -> wake deferred!
        self.assertEqual(c.state['revision'], rev_before)
        self.assertTrue(c.state['deferred_director_wake'])
        self.assertEqual(c.state['tasks']['t1']['status'], 'pending')

        # When t2 finishes (frees a slot), wake is NOT deferred and revision advances!
        res2 = self._result('t2', score=0.4, action='finish')
        res2['candidate']['path'] = str(Path(c.state['tasks']['t2']['workspace']) / 'solver.py')
        c.finish_return('t2', c.state['tasks']['t2'], res2)
        self.assertEqual(c.state['revision'], rev_before + 1)
        self.assertFalse(c.state['deferred_director_wake'])

    def test_full_slot_checkpoint_wakes_immediately_when_mid_enabled_and_new_best(self):
        cfg = copy.deepcopy(self.config)
        cfg['director_checkpoint_coalesce_seconds'] = 1500
        cfg['max_executors'] = 2
        cfg['mid_submissions'] = {'enabled': True, 'max_submissions': 3}
        c = Controller(self.root, cfg)
        self.addCleanup(c.budget.close)
        c.state['last_director_completed_epoch'] = time.time()
        c.dispatch(self._task('t1'))
        c.dispatch(self._task('t2'))
        for tid in ('t1', 't2'):
            e = c.state['tasks'][tid]
            work = Path(e['workspace'])
            work.mkdir(parents=True, exist_ok=True)
            (work / 'solver.py').write_text('print(1)\n')
            e['status'] = 'running'
            e['deadline_epoch'] = time.time() + 300
            e['evidence'] = str(self.root / 'native' / tid)
            e['output'] = str(work / 'RETURN.json')
            Path(e['evidence']).mkdir(parents=True, exist_ok=True)

        rev_before = c.state['revision']
        res1 = self._result('t1', score=0.9, action='checkpoint')
        res1['candidate']['path'] = str(Path(c.state['tasks']['t1']['workspace']) / 'solver.py')
        c.finish_return('t1', c.state['tasks']['t1'], res1)
        # New best + mid_submissions enabled -> must wake Director immediately!
        self.assertEqual(c.state['revision'], rev_before + 1)
        self.assertFalse(c.state['deferred_director_wake'])

    # --- 4. Director session reuse & Model Zoo prompt guidance ---
    def test_director_session_reuse_uses_shared_workspace_delta_prompt_and_archives_decision(self):
        cfg = copy.deepcopy(self.config)
        cfg['director_session_reuse'] = True
        cfg['director_session_max_turns'] = 2
        cfg['simulation']['decisions'] = {
            '0': {'action': 'wait', 'based_on_revision': 0, 'reason': 'turn 0'},
            '1': {'action': 'wait', 'based_on_revision': 1, 'reason': 'turn 1'},
            '2': {'action': 'wait', 'based_on_revision': 2, 'reason': 'turn 2'},
        }
        c = Controller(self.root, cfg)
        self.addCleanup(c.budget.close)

        # Populate a Model Zoo snapshot to verify prompt_guidance injection on Turn 0.
        zoo_dir = self.root / 'inputs/zoo'
        zoo_dir.mkdir(parents=True, exist_ok=True)
        write_json(zoo_dir / 'INDEX.json', {
            'metric': 'dev', 'mode': 'max',
            'families': [{'family': 'gnn', 'value': 0.55, 'candidate_id': 't1:1', 'workspace_rel': 'gnn/ws'}],
        })

        captured = []
        orig_start = c.start

        def fake_start(owner, role, workspace, prompt, output, entry, fixture=None):
            captured.append({'owner': owner, 'workspace': Path(workspace), 'prompt': prompt, 'output': Path(output), 'resume': entry.get('resume'), 'session': entry.get('session')})
            entry.update(owner=owner, status='running', workspace=str(workspace), output=str(output),
                         evidence=str(self.root / 'native' / owner))
            Path(entry['evidence']).mkdir(parents=True, exist_ok=True)

        c.start = fake_start

        # Turn 0: fresh session in director/workspace with Model Zoo hot-resume guidance.
        c.start_director()
        self.assertFalse(captured[0]['resume'])
        self.assertEqual(captured[0]['workspace'], self.root / 'director/workspace')
        self.assertEqual(captured[0]['output'], self.root / 'director/workspace/DECISION-0.json')
        self.assertIn('model_zoo.families[*].resumable_startpoint', captured[0]['prompt'])

        # Simulate clean completion of director-0 -> populates state['director_session'].
        meta0 = c.state['director']['_snapshot_meta']
        c.state['director_session'] = {
            'session': captured[0]['session'], 'turns': 1, 'last_revision': 0,
            'seen_candidate_ids': [], 'task_sigs': {},
            'model': meta0['model'], 'auth_mode': meta0['auth_mode'], 'workspace': meta0['workspace'],
        }
        c.state['revision'] = 1

        # Turn 1: resumes same session with compact delta_update prompt!
        c.start_director()
        self.assertTrue(captured[1]['resume'])
        self.assertEqual(captured[1]['session'], captured[0]['session'])
        self.assertEqual(captured[1]['output'], self.root / 'director/workspace/DECISION-1.json')
        self.assertIn('"delta_update": true', captured[1]['prompt'])
        self.assertLess(len(captured[1]['prompt']), len(captured[0]['prompt']))

        # Turn 2: turns == max_reuse_turns (2) -> cleanly starts a fresh full-context session!
        c.state['director_session']['turns'] = 2
        c.state['revision'] = 2
        c.start_director()
        self.assertFalse(captured[2]['resume'])
        self.assertNotEqual(captured[2]['session'], captured[0]['session'])
        self.assertNotIn('"delta_update": true', captured[2]['prompt'])

        # Turn 3 (closeout): resumed turn includes full candidate_pool!
        c.state['director_session']['turns'] = 1
        c.state['phase'] = 'closeout'
        c.state['revision'] = 3
        c.config['simulation']['decisions']['3'] = {'action': 'wait', 'based_on_revision': 3, 'reason': 'closeout'}
        c.start_director()
        self.assertTrue(captured[3]['resume'])
        self.assertIn('"candidate_pool":', captured[3]['prompt'])

        # interrupt_director clears director_session cleanly.
        c.state['director']['status'] = 'pending'
        c.interrupt_director('test_reset')
        self.assertIsNone(c.state['director_session'])

    # --- 5. TierRoutingPlugin routine_reasoning_effort ---
    def test_tier_routing_applies_routine_reasoning_effort_only_on_mid_epoch_research_director_turns(self):
        cfg = copy.deepcopy(self.config)
        cfg['director_model'] = {
            'name': 'gpt-5.4', 'base_url': 'http://127.0.0.1:9',
            'reasoning_effort': 'xhigh', 'routine_reasoning_effort': 'medium',
        }
        c = Controller(self.root, cfg)
        self.addCleanup(c.budget.close)
        plugin = TierRoutingPlugin()

        spec0 = {}
        plugin.on_start_turn(c, 'director-0', 'director', self.root, {'director_invocation': 0, 'phase': 'research'}, spec0)
        self.assertEqual(spec0['reasoning_effort'], 'xhigh')

        spec1 = {}
        plugin.on_start_turn(c, 'director-1', 'director', self.root, {'director_invocation': 1, 'phase': 'research'}, spec1)
        self.assertEqual(spec1['reasoning_effort'], 'medium')

        spec_close = {}
        plugin.on_start_turn(c, 'director-5', 'director', self.root, {'director_invocation': 5, 'phase': 'closeout'}, spec_close)
        self.assertEqual(spec_close['reasoning_effort'], 'xhigh')

    # --- 6. Multi-slot GPU thread & memory budget splitting ---
    def test_start_pending_splits_gpu_thread_and_memory_budgets_across_slots(self):
        cfg = copy.deepcopy(self.config)
        cfg['max_executors'] = 3
        cfg['split_gpu_job_budget_by_executors'] = True
        cfg['budget']['gpu_seconds'] = 3600
        cfg['mcp'] = {
            'tool_capabilities': ['gpu_run', 'gpu_control'],
            'binding': {
                'gpu_mib': 76000, 'gpu_host': 'gpu03', 'gpu_seconds_budget': 3600,
                'gpu_job_threads_budget': 24, 'gpu_job_memory_gib_budget': 192,
            },
            'research_service_python': '/usr/bin/python3',
            'resource_service_python': '/usr/bin/python3',
        }
        c = Controller(self.root, cfg)
        self.addCleanup(c.budget.close)
        c.dispatch(self._task('t1'))
        c.start = lambda *a, **kw: None
        c.start_pending()
        job_doc = read_json(Path(c.state['tasks']['t1']['workspace']) / 'control/JOB.json')
        self.assertEqual(job_doc['threads'], 8)
        self.assertEqual(job_doc['memory_gib'], 64)

    # --- 7. Optional early_stop (disabled by default; GPU exhausted / plateau when enabled) ---
    def test_early_stop_disabled_by_default_and_triggers_when_configured(self):
        c = Controller(self.root, self.config)
        self.addCleanup(c.budget.close)
        c.config['started_epoch'] = time.time() - 7200
        c.state['candidates'].append({'id': 't1:1', 'task_id': 't1', 'return': self._result('t1', 0.5)})
        c.state['last_best_epoch'] = time.time() - 7200
        self.assertFalse(c._check_early_stop())
        self.assertEqual(c.state['phase'], 'research')

        # Plateau trigger when enabled.
        c.config['early_stop'] = {'enabled': True, 'plateau_seconds': 3600}
        self.assertTrue(c._check_early_stop())
        self.assertEqual(c.state['phase'], 'closeout')

        # GPU-exhausted trigger when enabled.
        cfg2 = copy.deepcopy(self.config)
        cfg2['budget']['gpu_seconds'] = 1000
        cfg2['mcp'] = {
            'tool_capabilities': ['gpu_run', 'gpu_control'],
            'binding': {'gpu_mib': 76000, 'gpu_host': 'gpu03', 'gpu_seconds_budget': 1000},
            'research_service_python': '/usr/bin/python3',
            'resource_service_python': '/usr/bin/python3',
        }
        cfg2['early_stop'] = {'enabled': True, 'on_gpu_exhausted_min_seconds': 180}
        c2 = Controller(self.base / 'run2', cfg2)
        self.addCleanup(c2.budget.close)
        c2.state['candidates'].append({'id': 't1:1', 'task_id': 't1', 'return': self._result('t1', 0.5)})
        ledger = self.base / 'run2/control/GPU_BUDGET.json'
        ledger.parent.mkdir(parents=True, exist_ok=True)
        write_json(ledger, {'jobs': {'j1': {'charged_seconds': 900, 'reserved_seconds': 0}}})
        self.assertTrue(c2._check_early_stop())
        self.assertEqual(c2.state['phase'], 'closeout')

    # --- 8. Multi-package parsing & shared asset cache (zero-symlink reflink reuse) ---
    def test_split_requirement_specs_and_shared_github_cache_reuse(self):
        self.assertEqual(
            assets._split_requirement_specs('rdkit, mordred, numpy>=1.26,<2.0'),
            ['rdkit', 'mordred', 'numpy>=1.26,<2.0'],
        )
        self.assertEqual(
            assets._split_requirement_specs('pkg[a,b]>=1.0\nscipy==1.14.0 lightgbm'),
            ['pkg[a,b]>=1.0', 'scipy==1.14.0', 'lightgbm'],
        )
        self.assertEqual(
            assets._split_requirement_specs('pkg @ https://example.com/pkg.whl'),
            ['pkg @ https://example.com/pkg.whl'],
        )

        # Shared GitHub cache reuse copies files without symlinks and skips network fetch.
        shared_cache = self.base / 'shared-cache'
        sha = 'a' * 40
        cached_files = shared_cache / 'github/org__repo' / sha / 'files'
        cached_files.mkdir(parents=True)
        (cached_files / 'README.md').write_text('cached repo')
        write_json(shared_cache / 'github/org__repo' / sha / 'SOURCE.json', {'status': 'ready', 'resolved_version': sha})

        out = self.base / 'gh-out'
        res_path = self.base / 'gh-res.json'
        with patch.dict(os.environ, {'RSI_SHARED_ASSET_CACHE': str(shared_cache)}):
            assets._download_github(f'org/repo@{sha}', out, res_path)
        res = read_json(res_path)
        self.assertEqual(res['status'], 'ready')
        self.assertTrue(res['shared_cache_used'])
        self.assertEqual((out / 'files/README.md').read_text(), 'cached repo')
        self.assertFalse((out / 'files/README.md').is_symlink())

    # --- 9. Codex subscription session-cumulative usage delta (prevents O(k^2) overcount) ---
    def test_subscription_usage_records_per_turn_delta_for_resumed_sessions(self):
        c = Controller(self.root, self.config)
        self.addCleanup(c.budget.close)
        sess_a = '01a2129c-49df-73e0-aa7c-84966233f936'
        sess_b = '01a212d3-1111-2222-3333-444444444444'
        turns = [
            ('director-0', sess_a, {'input_tokens': 1000, 'cached_input_tokens': 800, 'output_tokens': 100, 'reasoning_output_tokens': 40}),
            ('director-1', sess_a, {'input_tokens': 2500, 'cached_input_tokens': 2100, 'output_tokens': 250, 'reasoning_output_tokens': 90}),
            ('director-2', sess_a, {'input_tokens': 4000, 'cached_input_tokens': 3500, 'output_tokens': 400, 'reasoning_output_tokens': 120}),
            ('director-3', sess_b, {'input_tokens': 600, 'cached_input_tokens': 400, 'output_tokens': 60, 'reasoning_output_tokens': 10}),
        ]
        for owner, sid, usage in turns:
            ev_dir = self.root / 'native' / owner
            ev_dir.mkdir(parents=True, exist_ok=True)
            write_json(ev_dir / 'SPEC.json', {'model': 'gpt-6.2-sol'})
            write_json(ev_dir / 'EXIT.json', {
                'exit_code': 0, 'auth_mode': 'chatgpt', 'session_id': sid,
                'seconds': 12.0, 'usage': usage,
            })
            c._record_subscription_usage(owner, ev_dir)

        reqs = c.budget.data['requests']
        self.assertEqual([r['usage']['input_tokens'] for r in reqs], [1000, 1500, 1500, 600])
        self.assertEqual([r['usage']['output_tokens'] for r in reqs], [100, 150, 150, 60])
        self.assertEqual([r['usage']['input_tokens_details']['cached_tokens'] for r in reqs], [800, 1300, 1400, 400])
        self.assertEqual([r['usage']['output_tokens_details']['reasoning_tokens'] for r in reqs], [40, 50, 30, 10])
        # Total across sess_a + sess_b equals final watermarks (4000 + 600 = 4600), not quadratic sum.
        self.assertEqual(c.budget.data['input_tokens'], 4600)
        self.assertEqual(c.budget.data['output_tokens'], 460)

    # --- 10. Agent mid_publisher resolves OOF development_candidate for hyphenated task IDs ---
    def test_mid_publisher_resolves_oof_development_candidate_for_hyphenated_task_id(self):
        from rsi_agent.plugins.mid_publisher import MidPublisherPlugin

        cfg = copy.deepcopy(self.config)
        cfg['mid_submissions'] = {'enabled': True, 'competition': 'soil-grain-size-from-photos'}
        c = Controller(self.root, cfg)
        self.addCleanup(c.budget.close)
        c.state['mid_quota'] = {'status': 'ready', 'max_mid': 3}
        tid = 'soil-spectrum-v1'
        ws = self.root / 'tasks' / tid / 'workspace'
        cand_dir = self.root / 'candidates' / 'soil-spectrum-v1-1'
        eval_deliv = self.root / 'evaluations' / 'soil-spectrum-v1-1' / 'delivery' / 'candidate'
        ws.mkdir(parents=True)
        cand_dir.mkdir(parents=True)
        eval_deliv.mkdir(parents=True)
        dev_oof = cand_dir / 'dev_oof.csv'
        sub_csv = eval_deliv / 'submission.csv'
        dev_oof.write_text('id,y\ntrain1,0.4\n')
        sub_csv.write_text('id,y\ntest1,0.5\n')
        c.state['tasks'][tid] = {'workspace': str(ws), 'status': 'running', 'return': {}}
        c.state['candidates'].append({
            'id': 'soil-spectrum-v1:1',
            'task_id': tid,
            'return': {
                'candidate': {'path': str(dev_oof), 'delivery_path': str(sub_csv)},
                'delivery_validation': {'valid': True, 'candidate': str(sub_csv)},
            },
        })
        plugin = MidPublisherPlugin()
        plugin.queue_director_mid(c, {
            'task_id': tid,
            'candidate': 'soil-spectrum-v1-1',
            'submission_csv': None,
            'bundle_dir': None,
        })
        staged = read_json(self.root / 'control' / 'mid-director-requests' / 'soil-spectrum-v1-1.json')
        self.assertEqual(staged['submission_csv'], str(sub_csv.resolve()))
        self.assertEqual(staged['development_candidate'], str(dev_oof.resolve()))

    # --- 11. Shared asset cache handles cp CalledProcessError & cleans tmp dir ---
    def test_shared_asset_cache_handles_cp_error_and_cleans_tmp_on_race(self):
        import io
        import tarfile

        shared_cache = self.base / 'shared-cache-err'
        sha = 'b' * 40
        tar_buf = io.BytesIO()
        with tarfile.open(fileobj=tar_buf, mode='w:gz') as tf:
            content = b'hello repo\n'
            info = tarfile.TarInfo(name='org-repo-' + sha + '/README.md')
            info.size = len(content)
            tf.addfile(info, io.BytesIO(content))
        tar_bytes = tar_buf.getvalue()

        class _FakeResp:
            def __init__(self, payload):
                self._buf = io.BytesIO(payload)
            def read(self, n=-1):
                return self._buf.read(n)
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False

        class _FakeOpener:
            def open(self, req, timeout=None):
                return _FakeResp(tar_bytes)

        out = self.base / 'gh-cp-err'
        res_path = self.base / 'gh-cp-err.json'
        with patch.dict(os.environ, {'RSI_SHARED_ASSET_CACHE': str(shared_cache)}), \
             patch('urllib.request.build_opener', return_value=_FakeOpener()), \
             patch.object(assets.subprocess, 'run', side_effect=subprocess.CalledProcessError(1, ['cp'])):
            assets._download_github(f'org/repo@{sha}', out, res_path)
        res = read_json(res_path)
        self.assertEqual(res['status'], 'ready')
        self.assertFalse(res['shared_cache_used'])
        self.assertEqual((out / 'files/README.md').read_text(), 'hello repo\n')
        gh_parent = shared_cache / 'github/org__repo'
        leftover_tmps = list(gh_parent.glob('.*.tmp')) if gh_parent.exists() else []
        self.assertEqual(leftover_tmps, [])

    # --- 12. Stale CANDIDATE_CHECKPOINT.json is not re-harvested on a failed subsequent round ---
    def test_stale_candidate_checkpoint_not_reharvested_on_failed_round(self):
        cfg = copy.deepcopy(self.config)
        ctrl = Controller(self.root, cfg)
        self.addCleanup(ctrl.budget.close)
        ctrl.config['evaluation'] = {'metric': 'score', 'mode': 'min', 'command': ['true']}
        ws = self.base / 'ws-stale-ckpt'
        ws.mkdir(parents=True, exist_ok=True)
        cand_file = ws / 'pred.csv'
        cand_file.write_text('a,b\n1,2\n')
        ckpt = ws / 'CANDIDATE_CHECKPOINT.json'
        ckpt_doc = {
            'schema_version': 1,
            'task_id': 't-stale',
            'action': 'checkpoint',
            'status': 'completed',
            'conclusion': 'ok',
            'reason': 'saved',
            'evidence_level': 'local',
            'evaluation': {'config': {}, 'results': {}},
            'negative_findings': [],
            'artifacts': [],
            'raw_records': [],
            'candidate': {'path': str(cand_file)},
        }
        ckpt.write_text(json.dumps(ckpt_doc))
        ev1 = self.root / 'native/t-stale/round-1'
        ev1.mkdir(parents=True, exist_ok=True)
        (ev1 / 'EXIT.json').write_text(json.dumps({'exit_code': 1, 'failure': 'ValueError'}))
        entry = {
            'task': {'id': 't-stale', 'budget': {}},
            'workspace': str(ws),
            'output': str(ws / 'RETURN.json'),
            'evidence': str(ev1),
            'deadline_epoch': time.time() + 600,
            'native_invocations': 1,
            'status': 'running',
        }
        ctrl.state['tasks']['t-stale'] = entry
        with patch.object(ctrl, 'start_evaluation') as mock_eval, \
             patch.object(ctrl, 'finish_return') as mock_finish:
            ctrl.collect_return('t-stale', entry)
            self.assertEqual(mock_eval.call_count, 1)
            self.assertEqual(mock_finish.call_count, 0)

        # Round 2 fails immediately without updating CANDIDATE_CHECKPOINT.json -> must fail, not spin!
        ev2 = self.root / 'native/t-stale/round-2'
        ev2.mkdir(parents=True, exist_ok=True)
        (ev2 / 'EXIT.json').write_text(json.dumps({'exit_code': 1, 'failure': 'ValueError'}))
        entry['evidence'] = str(ev2)
        entry['native_invocations'] = 2
        with patch.object(ctrl, 'start_evaluation') as mock_eval, \
             patch.object(ctrl, 'finish_return') as mock_finish:
            ctrl.collect_return('t-stale', entry)
            self.assertEqual(mock_eval.call_count, 0)
            self.assertEqual(mock_finish.call_count, 1)
            res = mock_finish.call_args[0][2]
            self.assertEqual(res['status'], 'failed')

    # --- 13. Archive lineage annotates Quality-Diversity frontier & slice stepping stones ---
    def test_archive_lineage_annotates_quality_diversity_frontier(self):
        cfg = copy.deepcopy(self.config)
        cfg['selection'] = {'metric': 'weighted_emd', 'mode': 'min'}
        ctrl = Controller(self.root, cfg)
        self.addCleanup(ctrl.budget.close)
        ctrl.state['candidates'] = [
            {
                'id': 'c1', 'task_id': 't1', 'family': 'fusion',
                'return': {'evaluation': {'results': {'valid': True, 'weighted_emd': 33.1, 'worst_fold_emd': 60.2, 'mid_band_emd': 13.3}}},
            },
            {
                'id': 'c2', 'task_id': 't2', 'family': 'paired-camera',
                'return': {'evaluation': {'results': {'valid': True, 'weighted_emd': 34.2, 'worst_fold_emd': 52.3, 'mid_band_emd': 14.0}}},
            },
        ]
        ctx = {'candidate_pool': [{'id': 'c1', 'task_id': 't1'}, {'id': 'c2', 'task_id': 't2'}]}
        plugin = ctrl.plugins.get('archive_lineage')
        plugin.on_build_director_context(ctrl, ctx)
        by_id = {x['id']: x for x in ctx['candidate_pool']}
        self.assertIn('overall_best', by_id['c1']['archive_roles'])
        self.assertIn('family_best:fusion', by_id['c1']['archive_roles'])
        self.assertIn('slice_best:mid_band_emd', by_id['c1']['archive_roles'])
        self.assertIn('family_best:paired-camera', by_id['c2']['archive_roles'])
        self.assertIn('slice_best:worst_fold_emd', by_id['c2']['archive_roles'])
        self.assertEqual(ctx['archive_frontier']['overall_best']['id'], 'c1')
        self.assertEqual(ctx['archive_frontier']['by_slice']['worst_fold_emd']['id'], 'c2')


if __name__ == '__main__':
    unittest.main()
