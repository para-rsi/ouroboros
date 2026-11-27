"""Verification suite for v2 Token Efficiency & Director Memory Refactor (WP0-WP5)."""
import hashlib
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from rsi_agent import director_native, tools, u_sys
from rsi_agent.bridge import read_json, write_json
from rsi_agent.director import Controller
from rsi_agent.harnesses.middlewares import AntiSpinMiddleware
from rsi_agent.host_tools import academic, deep_research, service


def _assert_openai_strict(schema, path='$'):
    if not isinstance(schema, dict):
        return
    if schema.get('type') == 'object':
        assert schema.get('additionalProperties') is False, f'{path} missing additionalProperties=False'
        props = schema.get('properties') or {}
        req = schema.get('required') or []
        assert set(props.keys()) == set(req), f'{path} required mismatch: {set(props) ^ set(req)}'
        for k, v in props.items():
            _assert_openai_strict(v, f'{path}.{k}')
    if 'items' in schema:
        _assert_openai_strict(schema['items'], f'{path}[]')
    for branch in schema.get('anyOf') or []:
        _assert_openai_strict(branch, f'{path}.anyOf')


def _make_comp_config(tmp: Path, *, extra_ro=None, goal_text=None):
    for name in ('P', 'M', 'startpoint'):
        (tmp / name).mkdir(parents=True, exist_ok=True)
    (tmp / 'P/SKILL.md').write_text('# P\nCompetition method body.\n' + ('P_DETAIL ' * 100) + '\nP_TAIL_MARKER\n', encoding='utf-8')
    (tmp / 'M/INDEX.md').write_text('# M\nCross-task index.\nM_TAIL_MARKER\n', encoding='utf-8')
    (tmp / 'startpoint/train.py').write_text('print("baseline")\n', encoding='utf-8')
    (tmp / 'startpoint/submission.csv').write_text('id,y\n1,0.5\n', encoding='utf-8')
    goal_p = tmp / 'GOAL.md'
    goal_p.write_text(goal_text or ('# Competition Goal\n' + ('RULE_BODY ' * 600) + '\nGOAL_TAIL_MARKER_6KB\n'), encoding='utf-8')
    cfg = {
        'schema_version': 1,
        'profile': 'competition',
        'condition': 'D',
        'backend': 'simulation',
        'max_executors': 2,
        'inputs': {
            'p_path': str(tmp / 'P'), 'p_version': 'p-comp-v1',
            'm_path': str(tmp / 'M'), 'm_version': 'm-comp-v1',
            'goal_md': str(goal_p),
            'history_paths': [],
        },
        'task': {
            'question': 'Beat open-source SOTA on LB',
            'hypothesis': 'Systematic improvement',
            'startpoint': str(tmp / 'startpoint'),
            'metrics': {'primary': 'accuracy', 'direction': 'max'},
            'rules': ['no external leaks'], 'boundaries': [], 'return_conditions': [],
        },
        'model': {'name': 'mock-model', 'base_url': 'http://127.0.0.1:9', 'protocol': 'responses'},
        'budget': {
            'deadline_epoch': time.time() + 3600,
            'model_requests': 50, 'request_bytes': 5_000_000,
            'max_output_tokens': 32768, 'gpu_seconds': 0,
        },
        'native': {
            'readonly_paths': list(extra_ro or []),
        },
        'mcp': {
            'tool_capabilities': ['paper_search', 'deep_research', 'web_search'],
            'binding': {'competition': 'demo-comp', 'direction': 'max'},
        },
        'simulation': {
            'decisions': {
                '0': {'output': {'id': 'd0', 'action': 'wait', 'based_on_revision': 0, 'reason': 'init', 'evidence_refs': []}},
                '1': {'output': {'id': 'd1', 'action': 'wait', 'based_on_revision': 1, 'reason': 'next', 'evidence_refs': []}},
                '2': {'output': {'id': 'd2', 'action': 'wait', 'based_on_revision': 2, 'reason': 'third', 'evidence_refs': []}},
            },
            'tasks': {
                't1': {'output': {'schema_version': 1, 'task_id': 't1', 'status': 'completed',
                                  'conclusion': 'ok', 'reason': 'ok', 'evidence_level': 'local',
                                  'evaluation': {'config': {'metric': 'accuracy', 'mode': 'max', 'notes': ''},
                                                 'results': {'dev_score': 0.85, 'summary': 'good'}},
                                  'negative_findings': [], 'artifacts': [], 'raw_records': [], 'candidate': None}},
                't2': {'output': {'schema_version': 1, 'task_id': 't2', 'status': 'completed',
                                  'conclusion': 'ok', 'reason': 'ok', 'evidence_level': 'local',
                                  'evaluation': {'config': {'metric': 'accuracy', 'mode': 'max', 'notes': ''},
                                                 'results': {'dev_score': 0.86, 'summary': 'better'}},
                                  'negative_findings': [], 'artifacts': [], 'raw_records': [], 'candidate': None}},
                't3': {'output': {'schema_version': 1, 'task_id': 't3', 'status': 'completed',
                                  'conclusion': 'ok', 'reason': 'ok', 'evidence_level': 'local',
                                  'evaluation': {'config': {'metric': 'accuracy', 'mode': 'max', 'notes': ''},
                                                 'results': {'dev_score': 0.87, 'summary': 'deanchored'}},
                                  'negative_findings': [], 'artifacts': [], 'raw_records': [], 'candidate': None}},
            },
        },
    }
    return cfg


class TestWP1StablePrefixNotesAndResearch(unittest.TestCase):
    def test_wp1a_static_prefix_is_byte_identical_across_turns_and_never_truncates(self):
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            shared = tmp / 'shared-resources'
            shared.mkdir()
            pf = shared / 'PRIOR_FINDINGS_R1.md'
            pf.write_text('# Prior Findings R1\n' + ('FINDING_LINE ' * 500) + '\nPRIOR_FINDINGS_TAIL_MARKER\n', encoding='utf-8')
            cfg = _make_comp_config(tmp, extra_ro=[{'source': str(shared)}])
            ctrl = Controller(tmp / 'run', cfg)

            # Turn 0
            ctrl.start_director()
            ctrl.processes['director-0'].wait(timeout=5)
            p0 = read_json(tmp / 'run/native/director-0/SPEC.json')['prompt']

            # Mutate dynamic state: add notes, research report, task + revision bump
            ctrl.apply_decision({
                'id': 'd0', 'action': 'wait', 'based_on_revision': 0,
                'reason': 'record notes', 'evidence_refs': [],
                'notes_delta': [{'kind': 'finding', 'text': 'Bandpass 8-30Hz beat raw', 'refs': ['t0']}],
            })
            r_dir = tmp / 'run/live/research'
            r_dir.mkdir(parents=True, exist_ok=True)
            (r_dir / 'dr-1.md').write_text('# Report\n- Finding A\n', encoding='utf-8')
            write_json(r_dir / 'INDEX.json', {'version': 1, 'items': [{
                'id': 'dr-1', 'question': 'EEG decoding SOTA', 'normalized_key': 'k1',
                'summary_lines': ['Use multi-scale temporal conv'], 'report_file': 'dr-1.md',
                'report_path': str(r_dir / 'dr-1.md'), 'created_utc': '2026-11-27T00:00:00Z',
            }]})
            ctrl.state['revision'] = 1
            ctrl.start_director()
            ctrl.processes['director-1'].wait(timeout=5)
            p1 = read_json(tmp / 'run/native/director-1/SPEC.json')['prompt']

            # Full-text verification (GOAL > 6KB, P, M, PRIOR_FINDINGS all untruncated)
            for marker in ('GOAL_TAIL_MARKER_6KB', 'P_TAIL_MARKER', 'M_TAIL_MARKER', 'PRIOR_FINDINGS_TAIL_MARKER'):
                self.assertIn(marker, p0)
                self.assertIn(marker, p1)

            # Split right before the first dynamic section; static prefix must be 100% byte-identical
            dyn_markers = ('\n\n## 研究档案索引', '\n\n## Director 外部记忆', '\n\n## 共享进展板摘要', '\n\n## 运行态上下文')
            def _extract_prefix(prompt_text):
                idxs = [prompt_text.find(m) for m in dyn_markers if prompt_text.find(m) != -1]
                self.assertTrue(idxs)
                return prompt_text[:min(idxs)]

            pref0 = _extract_prefix(p0)
            pref1 = _extract_prefix(p1)
            self.assertEqual(
                hashlib.sha256(pref0.encode('utf-8')).hexdigest(),
                hashlib.sha256(pref1.encode('utf-8')).hexdigest(),
                'Director static prefix changed between consecutive turns!',
            )
            # Dynamic sections appear strictly AFTER prefix on Turn 1
            self.assertIn('## 研究档案索引 (live/research)', p1[len(pref1):])
            self.assertIn('## Director 外部记忆 (DIRECTOR_NOTES.md)', p1[len(pref1):])
            self.assertIn('Bandpass 8-30Hz beat raw', p1[len(pref1):])

    def test_wp1b_director_notes_append_only_and_retains_open_hypotheses(self):
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            ctrl = Controller(tmp / 'run', _make_comp_config(tmp))
            # Append 1 open hypothesis first, then 14 findings across revisions
            ctrl.apply_decision({
                'id': 'd0', 'action': 'wait', 'based_on_revision': 0, 'reason': 'r0', 'evidence_refs': [],
                'notes_delta': [{'kind': 'hypothesis', 'text': 'H0: Riemann tangent space + CSP', 'refs': ['r0']}],
            })
            notes_file = tmp / 'run/live/DIRECTOR_NOTES.md'
            first_snapshot = notes_file.read_text(encoding='utf-8')
            self.assertIn('[N1]', first_snapshot)

            ctrl.state['revision'] = 1
            ctrl.apply_decision({
                'id': 'd1', 'action': 'wait', 'based_on_revision': 1, 'reason': 'r1', 'evidence_refs': [],
                'notes_delta': [{'kind': 'finding', 'text': f'Finding #{i}', 'refs': [f't{i}']} for i in range(1, 15)],
            })
            after_snapshot = notes_file.read_text(encoding='utf-8')
            # Append-only invariant: exact original bytes preserved as prefix
            self.assertTrue(after_snapshot.startswith(first_snapshot))
            self.assertIn('[N15]', after_snapshot)

            rendered = ctrl._director_notes_markdown()
            # Open hypothesis N1 is retained even though 14 newer entries exist (window=12)
            self.assertIn('[N1]', rendered)
            self.assertIn('H0: Riemann tangent space + CSP', rendered)
            self.assertIn('[N15]', rendered)
            self.assertNotIn('[N2]', rendered)

            # Invalid kind rejected
            ctrl.state['revision'] = 2
            with self.assertRaisesRegex(ValueError, 'Invalid notes_delta.kind'):
                ctrl.apply_decision({
                    'id': 'd2', 'action': 'wait', 'based_on_revision': 2, 'reason': 'bad', 'evidence_refs': [],
                    'notes_delta': [{'kind': 'invalid_kind', 'text': 'oops', 'refs': []}],
                })

    def test_wp1d_paper_search_shared_cache_dedupes_and_skips_partial_warnings(self):
        with tempfile.TemporaryDirectory() as tmp_s:
            cache_dir = Path(tmp_s) / 'paper-cache'
            sample = [{'title': 'Paper X', 'arxiv_id': '2611.12345v1', 'bare_arxiv_id': '2611.12345',
                       'openalex_id': '', 'published': '2026-11-01', 'year': 2026, 'authors': ['A'],
                       'cited_by_count': 5, 'url': 'https://arxiv.org/abs/2611.12345v1',
                       'categories': [], 'abstract': 'test', 'sources': ['arxiv']}]
            calls = {'n': 0}

            def fake_ax(*args, **kwargs):
                calls['n'] += 1
                return list(sample)

            with patch.object(academic, 'search_arxiv', side_effect=fake_ax), \
                 patch.object(academic, 'search_openalex', return_value=[]):
                r1 = academic.paper_search('EEG   Motor Imagery', count=5, cache_dir=cache_dir)
                r2 = academic.paper_search('eeg motor imagery', count=5, cache_dir=cache_dir)
            self.assertEqual(calls['n'], 1)
            self.assertFalse(r1.get('cached', False))
            self.assertTrue(r2.get('cached', False))
            self.assertEqual(r1['papers'][0]['title'], r2['papers'][0]['title'])

            # Partial source warning must NOT poison cache
            warn_calls = {'n': 0}
            def fake_ax_warn(*args, **kwargs):
                warn_calls['n'] += 1
                return list(sample)

            with patch.object(academic, 'search_arxiv', side_effect=fake_ax_warn), \
                 patch.object(academic, 'search_openalex', side_effect=TimeoutError('oa down')):
                academic.paper_search('transient warning query', count=5, cache_dir=cache_dir)
                academic.paper_search('transient warning query', count=5, cache_dir=cache_dir)
            self.assertEqual(warn_calls['n'], 2)

    def test_wp1c_deep_research_persistence_dedup_mcp_binding_and_async_wake(self):
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            store_dir = tmp / 'live/research'
            ws = tmp / 'ws'
            ws.mkdir()
            plan_json = json.dumps({'arxiv_queries': ['EEG CSP'], 'web_queries': ['EEG 2026'], 'anchor_papers': []})
            synth_md = '## 1. Breakthroughs\n- Use covariance tangent space (arXiv:2611.12345)\n- Combine with multi-scale conv\n'
            fake_paper = {'title': 'EEG Tangent Net', 'arxiv_id': '2611.12345v1', 'bare_arxiv_id': '2611.12345',
                          'openalex_id': '', 'published': '2026-11-10', 'year': 2026, 'authors': ['A'],
                          'cited_by_count': 4, 'url': 'https://arxiv.org/abs/2611.12345v1',
                          'categories': [], 'abstract': 'test', 'sources': ['arxiv']}
            llm_calls = {'n': 0}
            def fake_llm(*args, **kwargs):
                llm_calls['n'] += 1
                return plan_json if llm_calls['n'] % 2 == 1 else synth_md

            with patch.object(deep_research, '_chat_completion', side_effect=fake_llm), \
                 patch.object(academic, 'search_arxiv', return_value=[fake_paper]), \
                 patch.object(academic, 'search_openalex', return_value=[]), \
                 patch.object(deep_research.search, 'search', return_value=[]):
                r1 = deep_research.deep_research('How to improve  EEG decoding?', workspace=ws, fetch_top=0, research_store_dir=store_dir)
                r2 = deep_research.deep_research('how to improve eeg decoding?', workspace=ws, fetch_top=0, research_store_dir=store_dir)

            self.assertEqual(llm_calls['n'], 2)  # Only 1 full run (decompose + synthesize)
            self.assertFalse(r1.get('deduped'))
            self.assertTrue(r2.get('deduped'))
            self.assertEqual(r1['research_id'], r2['research_id'])
            self.assertTrue((store_dir / 'INDEX.json').is_file())
            idx = read_json(store_dir / 'INDEX.json')
            self.assertEqual(len(idx['items']), 1)
            self.assertTrue(Path(idx['items'][0]['report_path']).is_file())

            # Controller MCP binding + Executor readonly mount + async research_requests wake
            ctrl = Controller(tmp / 'run', _make_comp_config(tmp))
            mcp_cfg = ctrl.role_mcp_config('t1', 'executor', {'task': {'budget': {'seconds': 60}}})
            self.assertEqual(mcp_cfg['mcp']['binding']['research_store_dir'], str(tmp / 'run/live/research'))
            self.assertEqual(mcp_cfg['mcp']['binding']['paper_search_cache_dir'], str(tmp / 'run/control/paper-search-cache'))

            class _FakeProc:
                pid = 999999
                def __init__(self, out_p):
                    self._out_p = out_p
                    self._done = False
                def poll(self):
                    return 0 if self._done else None

            spawned = []
            def fake_spawn(job):
                p = _FakeProc(Path(job['output_path']))
                spawned.append((job, p))
                return p

            with patch.object(ctrl, '_start_async_research_process', side_effect=fake_spawn):
                ctrl.apply_decision({
                    'id': 'd0', 'action': 'wait', 'based_on_revision': 0, 'reason': 'async search', 'evidence_refs': [],
                    'research_requests': [
                        {'question': 'Cross-subject EEG domain adaptation', 'domains': ['eeg'], 'year_from': 2025},
                        {'question': 'cross-subject  eeg domain adaptation', 'domains': ['EEG'], 'year_from': 2025},
                    ],
                })
            # Duplicate question deduped before spawning
            self.assertEqual(len(spawned), 1)
            job, proc = spawned[0]
            write_json(Path(job['output_path']), {'status': 'ok', 'research_id': 'dr-async-1', 'store_report_path': str(tmp / 'run/live/research/dr-async-1.md')})
            proc._done = True
            rev_before = ctrl.state['revision']
            ctrl.poll_async_research()
            self.assertEqual(ctrl.state['revision'], rev_before + 1)
            self.assertEqual(ctrl.state['async_research_jobs'][job['id']]['status'], 'completed')

            # Closeout forbids research_requests even on a valid closeout action
            ctrl.state['phase'] = 'closeout'
            with self.assertRaisesRegex(ValueError, 'Closeout forbids new research_requests'):
                ctrl.apply_decision({
                    'id': 'd_close', 'action': 'finish', 'based_on_revision': ctrl.state['revision'],
                    'reason': 'bad', 'evidence_refs': [],
                    'research_requests': [{'question': 'too late', 'domains': [], 'year_from': None}],
                })


class TestWP2OrientationHandoffWP3AndWP4(unittest.TestCase):
    def test_wp2a_orientation_skeleton_env_facts_cap_and_readonly_mount(self):
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            ctrl = Controller(tmp / 'run', _make_comp_config(tmp))
            orient_p = tmp / 'run/live/orientation/ORIENTATION.md'
            mirror_p = tmp / 'run/live/ORIENTATION.md'
            self.assertTrue(orient_p.is_file())
            self.assertTrue(mirror_p.is_file())
            base_text = orient_p.read_text(encoding='utf-8')
            self.assertIn('accuracy', base_text)
            self.assertIn('train.py', base_text)

            # Dispatch a task and verify ORIENTATION.md + live/research mounted readonly and inlined
            ctrl.dispatch({
                'id': 't1', 'question': 'q1', 'hypothesis': 'h1',
                'startpoint': str(tmp / 'run/inputs/startpoint'),
                'metrics': {'primary': 'accuracy', 'direction': 'max'},
                'rules': ['r'], 'budget': {'seconds': 60}, 'return_conditions': [], 'boundaries': [],
            })
            ctrl.start_pending()
            ctrl.processes['t1'].wait(timeout=5)
            spec = read_json(tmp / 'run/native/t1/SPEC.json')
            self.assertIn(str(tmp / 'run/live/orientation'), spec['readonly'])
            self.assertIn(str(tmp / 'run/live/research'), spec['readonly'])
            self.assertIn('## 环境与任务速查 (ORIENTATION.md)', spec['prompt'])

            # Append env_facts with deduplication and <= 4096 B cap
            t1_entry = ctrl.state['tasks']['t1']
            ctrl.finish_return('t1', t1_entry, {
                'schema_version': 1, 'task_id': 't1', 'status': 'completed',
                'conclusion': 'ok', 'reason': 'ok', 'evidence_level': 'local',
                'evaluation': {'config': {'metric': 'accuracy', 'mode': 'max', 'notes': ''},
                               'results': {'dev_score': 0.85, 'summary': 'ok'}},
                'negative_findings': [], 'artifacts': [], 'raw_records': [], 'candidate': None,
                'env_facts': [
                    'data/train.npz has shape (1200, 22, 1000) float32',
                    'DATA/train.npz  has shape (1200, 22, 1000) float32',  # duplicate
                    *[f'Extra fact #{i}: ' + ('x' * 200) for i in range(40)],
                ],
            })
            updated = orient_p.read_text(encoding='utf-8')
            self.assertEqual(updated.lower().count('shape (1200, 22, 1000)'), 1)
            self.assertLessEqual(len(updated.encode('utf-8')), 4096)
            self.assertEqual(updated, mirror_p.read_text(encoding='utf-8'))

    def test_wp2b_handoff_injected_for_continuation_and_inspirations_but_blocked_for_deanchor(self):
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            ctrl = Controller(tmp / 'run', _make_comp_config(tmp))
            ctrl.dispatch({
                'id': 't1', 'question': 'q1', 'hypothesis': 'h1',
                'startpoint': str(tmp / 'run/inputs/startpoint'),
                'metrics': {'primary': 'accuracy', 'direction': 'max'},
                'rules': ['r'], 'budget': {'seconds': 60}, 'return_conditions': [], 'boundaries': [],
            })
            ctrl.start_pending()
            ctrl.processes['t1'].wait(timeout=5)
            ws1 = Path(ctrl.state['tasks']['t1']['workspace'])
            (ws1 / 'HANDOFF.md').write_text('# Handoff t1\nKey feature pipeline in train.py; val=0.85\n', encoding='utf-8')
            pred1 = ws1 / 'submission.csv'
            pred1.write_text('id,y\n1,0.85\n', encoding='utf-8')
            ctrl.finish_return('t1', ctrl.state['tasks']['t1'], {
                'schema_version': 1, 'task_id': 't1', 'status': 'completed',
                'conclusion': 'ok', 'reason': 'ok', 'evidence_level': 'local',
                'evaluation': {'config': {'metric': 'accuracy', 'mode': 'max', 'notes': ''},
                               'results': {'dev_score': 0.85, 'summary': 'ok'}},
                'negative_findings': [], 'artifacts': [], 'raw_records': [],
                'candidate': {'path': str(pred1), 'delivery_path': None},
            })

            # Continuation task t2 (deanchor=False) -> MUST inject HANDOFF.md
            ctrl.dispatch({
                'id': 't2', 'question': 'refine t1', 'hypothesis': 'h2',
                'startpoint': str(ws1),
                'metrics': {'primary': 'accuracy', 'direction': 'max'},
                'rules': ['r'], 'budget': {'seconds': 60}, 'return_conditions': [], 'boundaries': [],
                'deanchor': False, 'inspiration_ids': ['t1:1'],
            })
            # Greenfield deanchor task t3 (deanchor=True) -> MUST NOT inject HANDOFF.md
            ctrl.dispatch({
                'id': 't3', 'question': 'fresh island', 'hypothesis': 'h3',
                'startpoint': str(tmp / 'run/inputs/startpoint'),
                'metrics': {'primary': 'accuracy', 'direction': 'max'},
                'rules': ['r'], 'budget': {'seconds': 60}, 'return_conditions': [], 'boundaries': [],
                'deanchor': True, 'inspiration_ids': ['t1:1'],
            })
            ctrl.start_pending()
            ctrl.processes['t2'].wait(timeout=5)
            ctrl.processes['t3'].wait(timeout=5)

            p2 = read_json(tmp / 'run/native/t2/SPEC.json')['prompt']
            p3 = read_json(tmp / 'run/native/t3/SPEC.json')['prompt']
            self.assertIn('## 上游交接卡片 (HANDOFF.md)', p2)
            self.assertIn('Key feature pipeline in train.py', p2)
            self.assertNotIn('## 上游交接卡片 (HANDOFF.md)', p3)
            self.assertNotIn('Key feature pipeline in train.py', p3)

    def test_wp3_wait_seconds_unified_to_900_including_standalone_end_window(self):
        gpu_tool = next(t for t in tools.TOOLS if t['name'] == 'gpu_control')
        self.assertIn('900', gpu_tool['description'])
        self.assertNotIn('240', gpu_tool['description'])
        mw = AntiSpinMiddleware()
        hinted = mw.after_tool({}, 'gpu_control', {'action': 'status'}, {'status': 'running'})
        self.assertIn('900', hinted['_middleware_hint'])

        with tempfile.TemporaryDirectory() as tmp_s:
            ws = Path(tmp_s)
            tools.write(ws / 'control/BASELINE_SUPPORT.json', {'deadline_epoch': time.time() + 3600})
            tools.write(ws / 'GPU_RESPONSE.json', {'id': 'g1', 'job_id': 'j1', 'status': 'completed'})
            captured = {}

            def fake_wait_response(path, end, request_id=None, terminal=False):
                captured['end'] = end
                return {'id': request_id, 'status': 'completed'}

            t0 = time.time()
            with patch.object(tools, '_registry', return_value=None), \
                 patch.object(tools, 'wait_response', side_effect=fake_wait_response):
                res = tools.request(ws, 'gpu_control', {'id': 'c1', 'job_id': 'j1', 'action': 'status', 'wait_seconds': 700})
            self.assertEqual(res['status'], 'completed')
            # End window must have been extended past the old 300s cap (700 + 60 = 760s)
            self.assertGreater(captured['end'] - t0, 700.0)

    def test_wp4_roles_under_2kb_and_schemas_strict(self):
        repo = Path(__file__).resolve().parents[1]
        d_role = repo / 'integrations/kaggle-auto/competition_director_role.md'
        e_role = repo / 'integrations/kaggle-auto/competition_executor_role.md'
        self.assertLess(d_role.stat().st_size, 2048)
        self.assertLess(e_role.stat().st_size, 2048)
        d_txt = d_role.read_text(encoding='utf-8')
        e_txt = e_role.read_text(encoding='utf-8')
        self.assertIn('notes_delta', d_txt)
        self.assertIn('research_requests', d_txt)
        self.assertIn('HANDOFF.md', e_txt)
        self.assertIn('env_facts', e_txt)
        self.assertIn('ORIENTATION.md', e_txt)
        self.assertIn('tail', e_txt)

        for role in ('director', 'executor'):
            _assert_openai_strict(director_native.output_schema(role))
            _assert_openai_strict(director_native.output_schema(role, plugins=[]))


class TestWP5BoardGranularityAndUSysGuardrails(unittest.TestCase):
    def test_wp5_board_granularity_and_usys_efficiency_guardrails(self):
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            ctrl = Controller(tmp / 'run', _make_comp_config(tmp))
            # Create synthetic task native events with 3 orientation calls before python train.py
            ev_dir = tmp / 'run/native/t1'
            ev_dir.mkdir(parents=True, exist_ok=True)
            (ev_dir / 'events.jsonl').write_text('\n'.join([
                json.dumps({'type': 'item.completed', 'item': {'type': 'command_execution', 'command': 'ls -la'}}),
                json.dumps({'type': 'item.completed', 'item': {'type': 'command_execution', 'command': 'cat GOAL.md'}}),
                json.dumps({'type': 'item.completed', 'item': {'type': 'mcp_tool_call', 'tool': 'paper_search', 'arguments': {'query': 'EEG CSP', 'sort': 'relevance'}}}),
                json.dumps({'type': 'item.completed', 'item': {'type': 'command_execution', 'command': 'python3 train.py'}}),
                json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 1000, 'cached_input_tokens': 800}}),
            ]) + '\n', encoding='utf-8')
            d_ev = tmp / 'run/native/director-0'
            d_ev.mkdir(parents=True, exist_ok=True)
            (d_ev / 'events.jsonl').write_text('\n'.join([
                json.dumps({'type': 'item.completed', 'item': {'type': 'command_execution', 'command': 'cat live/STATE.json'}}),
                json.dumps({'type': 'item.completed', 'item': {'type': 'mcp_tool_call', 'tool': 'paper_search', 'arguments': {'query': 'eeg  csp', 'sort': 'relevance'}}}),
                json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 2000, 'cached_input_tokens': 1800}}),
            ]) + '\n', encoding='utf-8')

            now = time.time()
            ctrl.state['tasks']['t1'] = {
                'task': {'id': 't1', 'line_id': 't1', 'budget': {'seconds': 600}},
                'status': 'completed',
                'workspace': str(tmp / 'run/tasks/t1/workspace'),
                'evidence': str(ev_dir),
                'first_started_epoch': now - 900.0,
                'returned_epoch': now,
                'return': {'status': 'completed', 'conclusion': 'done'},
            }
            ctrl.refresh_shared_board()
            board_text = (tmp / 'run/live/board/BOARD.md').read_text(encoding='utf-8')
            self.assertIn('new_tasks=1', board_text)
            self.assertIn('wall_med=15.0m', board_text)
            self.assertIn('orient_calls_med=3.0', board_text)

            # Verify u_sys inspect_single_run & markdown report
            ctrl.event('decision.rejected', {'reason': 'stale'})
            ctrl.save()
            rs = u_sys.inspect_single_run(tmp)
            self.assertEqual(rs['director_turns'], 1)
            self.assertEqual(rs['director_state_reads_per_turn'], 1.0)
            self.assertEqual(rs['total_paper_search_count'], 2)
            self.assertEqual(rs['repeated_paper_search_count'], 1)
            self.assertEqual(rs['orientation_calls_median'], 3.0)
            self.assertEqual(rs['decision_rejected_count'], 1)
            self.assertAlmostEqual(rs['cache_read_ratio'], 2600 / 3000, places=3)
            md = u_sys.render_diagnosis_md({'generated_utc': '2026-11-27T00:00:00Z', 'runs': [rs], 'findings': []})
            self.assertIn('## 1b. Token Efficiency & Online Capability Guardrails', md)


if __name__ == '__main__':
    unittest.main()
