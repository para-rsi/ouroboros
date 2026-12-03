import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from rsi_agent.host_tools import assets
from rsi_agent.host_tools import assets_cache


class FakeKaggleSingleFileAPI:
    def __init__(self, fail_once=True):
        self.fail_once = fail_once
        self.file_calls = []
        self.whole_calls = []

    def dataset_download_file(self, dataset, file_name, path=None, force=True, quiet=True):
        self.file_calls.append((dataset, file_name))
        if self.fail_once:
            self.fail_once = False
            raise ConnectionResetError(104, 'Connection reset by peer')
        dest = Path(path)
        if file_name.endswith('.pt'):
            # Simulate Kaggle wrapping a single file in a .zip archive
            zpath = dest / (Path(file_name).name + '.zip')
            with zipfile.ZipFile(zpath, 'w') as zf:
                zf.writestr(Path(file_name).name, b'PT_WEIGHTS_BYTES')
        else:
            (dest / Path(file_name).name).write_text('# aligned helper\n', encoding='utf-8')
        # Also leave a partial file that must be ignored
        (dest / (Path(file_name).name + '.kaggle-partial')).write_text('partial')

    def dataset_download_files(self, *args, **kwargs):
        self.whole_calls.append(args)
        raise AssertionError('Whole-dataset download must not be called when files are specified')


class CompetitionHardeningTests(unittest.TestCase):
    def test_single_file_kaggle_dataset_download_retries_unpacks_and_caches(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cache_idx = tmp_path / 'public-assets-cache.json'
            out1 = tmp_path / 'run1'
            res1 = tmp_path / 'res1.json'
            fake_api = FakeKaggleSingleFileAPI(fail_once=True)

            env_patch = {'RSI_KAGGLE_FILES': json.dumps(['fpnet_fold0.pt', 'sub/aligned_public_priors.py'])}
            with patch.object(assets_cache, 'CACHE_INDEX', cache_idx), \
                 patch.dict(os.environ, env_patch, clear=False), \
                 patch('rsi_agent.host_tools.sources.host_kaggle_api', return_value=fake_api), \
                 patch('rsi_agent.host_tools.assets.time.sleep', return_value=None):
                assets.download('dataset', 'dmitriigluzdov/casmi26-fold-safe-fpnet/5', out1, res1)

            r1 = json.loads(res1.read_text(encoding='utf-8'))
            self.assertEqual(r1['status'], 'ready', r1)
            self.assertEqual(r1['file_count'], 2)
            self.assertEqual(r1['selected_files'], ['fpnet_fold0.pt', 'sub/aligned_public_priors.py'])
            self.assertEqual((out1 / 'files/fpnet_fold0.pt').read_bytes(), b'PT_WEIGHTS_BYTES')
            self.assertIn('aligned helper', (out1 / 'files/sub/aligned_public_priors.py').read_text())
            # First file failed once (Errno 104) then succeeded, second succeeded -> 3 calls total
            self.assertEqual(len(fake_api.file_calls), 3)
            self.assertEqual(fake_api.whole_calls, [])
            self.assertTrue(cache_idx.is_file())

            # Second download to a different workspace must hit CACHE_INDEX with zero API calls
            out2 = tmp_path / 'run2'
            res2 = tmp_path / 'res2.json'
            with patch.object(assets_cache, 'CACHE_INDEX', cache_idx), \
                 patch.dict(os.environ, env_patch, clear=False), \
                 patch('rsi_agent.host_tools.sources.host_kaggle_api', side_effect=AssertionError('Must reuse cache')):
                assets.download('dataset', 'dmitriigluzdov/casmi26-fold-safe-fpnet/5', out2, res2)

            r2 = json.loads(res2.read_text(encoding='utf-8'))
            self.assertEqual(r2['status'], 'ready', r2)
            self.assertTrue(r2['prepared_cache_used'])
            self.assertEqual((out2 / 'files/fpnet_fold0.pt').read_bytes(), b'PT_WEIGHTS_BYTES')

    def test_normalize_kaggle_files_rejects_traversal(self):
        self.assertEqual(assets._normalize_kaggle_files(['./a.pt', 'dir/b.npy', 'a.pt']), ['a.pt', 'dir/b.npy'])
        with self.assertRaises(ValueError):
            assets._normalize_kaggle_files(['../secret.txt'])
        with self.assertRaises(ValueError):
            assets._normalize_kaggle_files(['/etc/passwd'])

    def test_slim_competition_roles_and_skill_stay_under_budget_with_hardening_rules(self):
        repo = Path(__file__).resolve().parents[1]
        d_role = repo / 'integrations/kaggle-auto/competition_director_role.md'
        e_role = repo / 'integrations/kaggle-auto/competition_executor_role.md'
        skill = repo / 'skills/rsi-agent-competition/SKILL.md'
        self.assertLess(d_role.stat().st_size, 2048, f'director role too big: {d_role.stat().st_size}B')
        self.assertLess(e_role.stat().st_size, 2048, f'executor role too big: {e_role.stat().st_size}B')
        self.assertLess(skill.stat().st_size, 3072, f'skill too big: {skill.stat().st_size}B')
        self.assertIn('inputs/startpoint', d_role.read_text(encoding='utf-8'))
        self.assertIn('checkpoint', e_role.read_text(encoding='utf-8'))
        self.assertIn('.agents/skills/', e_role.read_text(encoding='utf-8'))
        self.assertIn('arXiv', skill.read_text(encoding='utf-8'))
        self.assertIn('600–1200s', skill.read_text(encoding='utf-8'))
        self.assertIn('files', skill.read_text(encoding='utf-8'))
        research_sub = repo / 'skills/rsi-agent-competition/skills/comp-literature-public-research/SKILL.md'
        self.assertTrue(research_sub.is_file())
        self.assertLess(research_sub.stat().st_size, 2048)
        r_txt = research_sub.read_text(encoding='utf-8')
        self.assertIn('public_asset', r_txt)
        self.assertIn('二阶段', r_txt)
        self.assertIn('4–7', r_txt)

    def test_search_post_retries_transient_connection_reset_and_fails_fast_on_401(self):
        import io
        import urllib.error
        from rsi_agent.host_tools import search

        calls = {'n': 0}

        class FakeResp:
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def read(self):
                return b'{"results": [{"title": "ok"}]}'

        class FakeOpener:
            def open(self, req, timeout=60):
                calls['n'] += 1
                if calls['n'] < 3:
                    raise urllib.error.URLError(ConnectionResetError(104, 'Connection reset by peer'))
                return FakeResp()

        with patch.dict(os.environ, {'RSI_SEARCH_FALLBACK_PROXY': ''}), \
             patch.object(search, '_key', return_value='dummy'), \
             patch.object(search.urllib.request, 'build_opener', return_value=FakeOpener()), \
             patch.object(search.time, 'sleep', return_value=None):
            res = search._post('/v1/tools/search', {'query': 'fewer Toffoli gates 2026', 'count': 3})
        self.assertEqual(res.get('results'), [{'title': 'ok'}])
        self.assertEqual(calls['n'], 3)

        # 401 must NOT retry
        calls_401 = {'n': 0}
        class AuthFailOpener:
            def open(self, req, timeout=60):
                calls_401['n'] += 1
                raise urllib.error.HTTPError('https://api.deepseek.com/v1/tools/search', 401, 'Unauthorized', {}, io.BytesIO(b''))

        with patch.dict(os.environ, {'RSI_SEARCH_FALLBACK_PROXY': ''}), \
             patch.object(search, '_key', return_value='bad'), \
             patch.object(search.urllib.request, 'build_opener', return_value=AuthFailOpener()), \
             patch.object(search.time, 'sleep', return_value=None):
            with self.assertRaises(urllib.error.HTTPError):
                search._post('/v1/tools/search', {'query': 'test', 'count': 1})
        self.assertEqual(calls_401['n'], 1)

    def test_competition_prompt_renders_markdown_and_mounts_native_skills(self):
        from rsi_agent import director
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_dir = root / 'p_src'
            m_dir = root / 'm_src'
            sp_dir = root / 'sp_src'
            for d in (p_dir, m_dir, sp_dir):
                d.mkdir(parents=True)
            (p_dir / 'SKILL.md').write_text(
                '---\nname: rsi-agent-competition\ndescription: test\n---\n\n# Slim P\nUse arXiv primitives.\n',
                encoding='utf-8',
            )
            (m_dir / 'INDEX.md').write_text('# Warm M\n- G1 check ruler.\n', encoding='utf-8')
            skill_sub = m_dir / 'skills' / 'comp-demo'
            skill_sub.mkdir(parents=True)
            (skill_sub / 'SKILL.md').write_text(
                '---\nname: comp-demo\ndescription: Demo paradigm skill.\n---\n# Demo\nRule 1.\n',
                encoding='utf-8',
            )
            (sp_dir / 'solve.py').write_text('print(1)\n', encoding='utf-8')
            goal = root / 'GOAL.md'
            goal.write_text('# Goal\nBeat SOTA 0.724.\n', encoding='utf-8')
            cfg = {
                'schema_version': 1, 'condition': 'D', 'profile': 'competition',
                'backend': 'simulation', 'max_executors': 1,
                'inputs': {'p_version': 'competition', 'p_path': str(p_dir),
                           'm_version': 'competition', 'm_path': str(m_dir),
                           'goal_md': str(goal), 'history_paths': []},
                'task': {'question': 'Beat SOTA', 'hypothesis': 'H',
                         'startpoint': str(sp_dir),
                         'metrics': {'primary': 'dev_score', 'direction': 'max'}, 'rules': ['r1']},
                'budget': {'deadline_epoch': 9999999999.0, 'model_requests': None,
                           'request_bytes': None, 'max_output_tokens': 4096, 'gpu_seconds': 0},
                'selection': {'metric': 'dev_score', 'mode': 'max'},
                'simulation': {'decisions': {}, 'tasks': {}},
            }
            run_dir = root / 'run'
            ctrl = director.Controller(run_dir, cfg)
            # 1. Verify native skill mounting into any workspace (idempotent)
            ws = root / 'fake_ws'
            ws.mkdir()
            mounted = ctrl._install_native_skills(ws)
            self.assertEqual(mounted, ['comp-demo'])
            self.assertTrue((ws / '.agents/skills/comp-demo/SKILL.md').is_file())
            self.assertEqual(ctrl._install_native_skills(ws), ['comp-demo'])
            # 2. Verify clean Markdown prompt rendering with zero escaped prose in JSON
            ctx = {
                'goal_md': goal.read_text(encoding='utf-8'),
                'shared_board_tail': '| task | score |\n| t1 | 0.8 |',
                'frozen_method_entries': ctrl.method_entries(),
                'revision': 3,
            }
            rendered = ctrl._render_competition_prompt('# Role Header', ctx)
            self.assertIn('## 本场目标 (GOAL)\n\n# Goal\nBeat SOTA 0.724.', rendered)
            self.assertIn('## 研究方法 (P: competition)\n\n# Slim P\nUse arXiv primitives.', rendered)
            self.assertNotIn('description: test', rendered)  # YAML frontmatter stripped from inline P
            self.assertIn('## 跨赛经验索引 (M: competition)\n\n# Warm M', rendered)
            self.assertIn('## 共享进展板摘要 (BOARD.md)', rendered)
            json_part = rendered.split('```json\n', 1)[1].rsplit('\n```', 1)[0]
            parsed = json.loads(json_part)
            self.assertNotIn('goal_md', parsed)
            self.assertNotIn('shared_board_tail', parsed)
            self.assertNotIn('content', parsed['frozen_method_entries']['P'])
            self.assertNotIn('content', parsed['frozen_method_entries']['M'])
            self.assertEqual(parsed['frozen_method_entries']['P']['version'], 'competition')
            self.assertEqual(parsed['revision'], 3)

    def test_dual_island_noop_detection_stepping_stones_and_anti_anchoring_gate(self):
        from rsi_agent import director
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_dir, m_dir, sp_dir = root / 'p_src', root / 'm_src', root / 'sp_src'
            for d in (p_dir, m_dir, sp_dir):
                d.mkdir(parents=True)
            (p_dir / 'SKILL.md').write_text('# Slim P\n', encoding='utf-8')
            (m_dir / 'INDEX.md').write_text('# Clean M\n', encoding='utf-8')
            (sp_dir / 'solve.py').write_text('print(1)\n', encoding='utf-8')
            goal = root / 'GOAL.md'
            goal.write_text('# Goal\nBeat 0.80\n', encoding='utf-8')
            cfg = {
                'schema_version': 1, 'condition': 'D', 'profile': 'competition',
                'backend': 'simulation', 'max_executors': 2,
                'inputs': {'p_version': 'competition', 'p_path': str(p_dir),
                           'm_version': 'competition', 'm_path': str(m_dir),
                           'goal_md': str(goal), 'history_paths': []},
                'task': {'question': 'Beat 0.80', 'hypothesis': 'H',
                         'startpoint': str(sp_dir),
                         'metrics': {'primary': 'dev_score', 'direction': 'max'}, 'rules': ['r1']},
                'budget': {'deadline_epoch': 9999999999.0, 'model_requests': None,
                           'request_bytes': None, 'max_output_tokens': 4096, 'gpu_seconds': 0},
                'selection': {'metric': 'dev_score', 'mode': 'max'},
                'simulation': {'decisions': {}, 'tasks': {}},
            }
            ctrl = director.Controller(root / 'run', cfg)
            sp_in = str(ctrl.root / 'inputs/startpoint')

            def _mk_task(tid, startpoint, *, line_id=None, family=None, deanchor=False):
                return {
                    'id': tid, 'line_id': line_id or tid, 'family': family or tid,
                    'deanchor': deanchor, 'inspiration_ids': [],
                    'question': f'q-{tid}', 'hypothesis': f'h-{tid}',
                    'startpoint': startpoint,
                    'metrics': {'primary': 'dev_score', 'direction': 'max'},
                    'rules': ['r1'], 'budget': {'seconds': 600},
                    'return_conditions': ['done'], 'boundaries': ['offline'],
                }

            def _complete(tid, score, payload_bytes, family=None):
                entry = ctrl.state['tasks'][tid]
                ws = Path(entry['workspace'])
                ws.mkdir(parents=True, exist_ok=True)
                pred = ws / 'pred.csv'
                pred.write_bytes(payload_bytes)
                entry['native_invocations'] = 1
                res = {
                    'schema_version': 1, 'task_id': tid, 'status': 'completed',
                    'conclusion': f'{tid} score {score}', 'reason': 'ok',
                    'evidence_level': 'measured', 'family': family or tid,
                    'evaluation': {'config': {'metric': 'dev_score', 'mode': 'max'}, 'results': {'dev_score': score}},
                    'negative_findings': [], 'artifacts': [], 'raw_records': [],
                    'candidate': {'path': str(pred)},
                }
                ctrl.finish_return(tid, entry, res)

            # 1. t1 establishes the best floor (0.84)
            ctrl.apply_decision({
                'id': 'd1', 'based_on_revision': ctrl.state['revision'], 'action': 'dispatch',
                'reason': 'start', 'evidence_refs': [], 'mid_submit': None,
                'tasks': [_mk_task('t1', sp_in, family='conv')],
            })
            _complete('t1', 0.84, b'BEST_PRED_BYTES', family='conv')
            best_ws = ctrl.state['tasks']['t1']['workspace']

            # 2. Three consecutive anchored no-gain tasks (t2 exact NO-OP, t3 slight tweak, t4 failed tweak)
            for idx, (tid, sc, raw) in enumerate([
                ('t2', 0.84, b'BEST_PRED_BYTES'),   # exact byte NO-OP copy of t1
                ('t3', 0.835, b'SLIGHT_TWEAK_T3'),  # anchored child of t1 -> NOT a stepping stone
                ('t4', 0.830, b'SLIGHT_TWEAK_T4'),
            ], start=2):
                ctrl.apply_decision({
                    'id': f'd{idx}', 'based_on_revision': ctrl.state['revision'], 'action': 'dispatch',
                    'reason': 'anchored tweak', 'evidence_refs': [], 'mid_submit': None,
                    'tasks': [_mk_task(tid, best_ws, family=f'fake-fam-{tid}')],
                })
                _complete(tid, sc, raw, family=f'fake-fam-{tid}')

            health = ctrl._exploration_health()
            self.assertEqual(health['best_candidate'], 't1:1')
            self.assertEqual(health['noop_count'], 1)
            self.assertEqual(health['noop_of'].get('t2:1'), 't1:1')
            self.assertEqual(health['anchor_no_gain_streak'], 3)
            self.assertEqual(health['stepping_stones'], [])  # t3/t4 are anchored children of best_ws
            self.assertTrue(health['dual_island_gate_active'])
            board_txt = (ctrl.root / 'live/BOARD.md').read_text(encoding='utf-8')
            self.assertIn('[NO-OP=t1:1]', board_txt)
            self.assertIn('PLATEAU_ADVISORY', board_txt)

            # 3. Plateau advisory is non-blocking: anchored dispatch is allowed without raising ValueError,
            #    while continuing to track anchor_no_gain_streak (does NOT mark research_explore).
            ctrl.apply_decision({
                'id': 'd5-anchored', 'based_on_revision': ctrl.state['revision'], 'action': 'dispatch',
                'reason': 'targeted subproblem tweak', 'evidence_refs': [], 'mid_submit': None,
                'tasks': [_mk_task('t5-anchored', best_ws, deanchor=False)],
            })
            self.assertFalse(ctrl.state['tasks']['t5-anchored'].get('research_explore'))
            _complete('t5-anchored', 0.831, b'SLIGHT_TWEAK_T5', family='fake-fam-t5')
            self.assertEqual(ctrl._exploration_health()['anchor_no_gain_streak'], 4)
            self.assertTrue(ctrl._exploration_health()['dual_island_gate_active'])

            # 4. Dispatching a deanchor=True explore task (even alongside an anchored task) MUST succeed
            ctrl.apply_decision({
                'id': 'd5-ok', 'based_on_revision': ctrl.state['revision'], 'action': 'dispatch',
                'reason': 'dual island', 'evidence_refs': [], 'mid_submit': None,
                'tasks': [
                    _mk_task('t5-explore', sp_in, family='riemann', deanchor=True),
                    _mk_task('t5-exploit', best_ws, family='conv-b', deanchor=False),
                ],
            })
            # While t5-explore is active, dual_island_gate_active is False
            self.assertTrue(ctrl._exploration_health()['active_explore_slot'])
            self.assertFalse(ctrl._exploration_health()['dual_island_gate_active'])

            # Complete t5-explore with a valid lower-score stepping stone (0.81) -> resets streak & creates stepping stone!
            _complete('t5-explore', 0.81, b'RIEMANN_STEPPING_STONE', family='riemann')
            _complete('t5-exploit', 0.838, b'CONV_B_BYTES', family='conv-b')
            h2 = ctrl._exploration_health()
            self.assertEqual(len(h2['stepping_stones']), 1)
            self.assertEqual(h2['stepping_stones'][0]['family'], 'riemann')
            stone_ws = h2['stepping_stones'][0]['workspace']

            # Push streak back to 3 with anchored tasks
            for idx, tid in enumerate(['t6', 't7'], start=6):
                ctrl.apply_decision({
                    'id': f'd{idx}', 'based_on_revision': ctrl.state['revision'], 'action': 'dispatch',
                    'reason': 'tweak', 'evidence_refs': [], 'mid_submit': None,
                    'tasks': [_mk_task(tid, best_ws)],
                })
                _complete(tid, 0.83, f'TWEAK_{tid}'.encode())
            self.assertTrue(ctrl._exploration_health()['dual_island_gate_active'])

            # 5. Branching from the non-best stepping-stone workspace MUST satisfy the gate!
            ctrl.apply_decision({
                'id': 'd8-stone', 'based_on_revision': ctrl.state['revision'], 'action': 'dispatch',
                'reason': 'refine stepping stone', 'evidence_refs': [], 'mid_submit': None,
                'tasks': [_mk_task('t8-stone', stone_ws, family='riemann', deanchor=False)],
            })
            _complete('t8-stone', 0.825, b'RIEMANN_V2', family='riemann')
            self.assertEqual(ctrl._exploration_health()['anchor_no_gain_streak'], 0)

            # 6. Push streak to 3 again -> fresh deep-research report satisfies gate ONCE, not twice
            for idx, tid in enumerate(['t9', 't10', 't11'], start=9):
                ctrl.apply_decision({
                    'id': f'd{idx}', 'based_on_revision': ctrl.state['revision'], 'action': 'dispatch',
                    'reason': 'tweak', 'evidence_refs': [], 'mid_submit': None,
                    'tasks': [_mk_task(tid, best_ws)],
                })
                _complete(tid, 0.82, f'TWEAK_{tid}'.encode())
            self.assertTrue(ctrl._exploration_health()['dual_island_gate_active'])
            dr_report = root / 'deep-research-20261127.md'
            dr_report.write_text('# Deep Research\nNew paper insight.\n', encoding='utf-8')
            ctrl.apply_decision({
                'id': 'd12-dr', 'based_on_revision': ctrl.state['revision'], 'action': 'dispatch',
                'reason': 'implement deep research', 'evidence_refs': [str(dr_report)], 'mid_submit': None,
                'tasks': [_mk_task('t12-dr', best_ws)],
            })
            self.assertTrue(ctrl.state['tasks']['t12-dr'].get('research_explore'))
            _complete('t12-dr', 0.839, b'DR_ATTEMPT')
            self.assertEqual(ctrl._exploration_health()['anchor_no_gain_streak'], 0)
            for idx, tid in enumerate(['t13', 't14', 't15'], start=13):
                ctrl.apply_decision({
                    'id': f'd{idx}', 'based_on_revision': ctrl.state['revision'], 'action': 'dispatch',
                    'reason': 'tweak', 'evidence_refs': [], 'mid_submit': None,
                    'tasks': [_mk_task(tid, best_ws)],
                })
                _complete(tid, 0.82, f'TWEAK_{tid}'.encode())
            # Re-citing the exact same old deep-research report MUST NOT mark research_explore again!
            ctrl.apply_decision({
                'id': 'd16-stale-dr', 'based_on_revision': ctrl.state['revision'], 'action': 'dispatch',
                'reason': 'reuse old report', 'evidence_refs': [str(dr_report)], 'mid_submit': None,
                'tasks': [_mk_task('t16', best_ws)],
            })
            self.assertFalse(ctrl.state['tasks']['t16'].get('research_explore'))
            _complete('t16', 0.82, b'STALE_DR_ATTEMPT')
            self.assertGreaterEqual(ctrl._exploration_health()['anchor_no_gain_streak'], 4)


if __name__ == '__main__':
    unittest.main()
