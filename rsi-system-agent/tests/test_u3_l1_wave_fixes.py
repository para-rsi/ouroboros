"""Regression tests for U3 L1 Agent fixes:
  - F-18: deanchor_inspirations accepts status='refuted' terminal parent for required_artifacts
  - F-18: director._collect_director_session_telemetry & _director_compaction_loop_check fall back to root/director/workspace when director['workspace'] is absent
  - F-02: assets._find_uv fallback, _github_sha git ls-remote fallback on 403, _latest_kaggle_version transient retry
  - F-10/F-04/F-15: u_sys Claude Title-Case orient detection, recovered director round-K EXIT check, host-only traceback filter
"""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

AGENT_ROOT = Path(__file__).resolve().parents[1]
KAGGLE_AUTO = AGENT_ROOT / 'integrations' / 'kaggle-auto'
for p in (str(AGENT_ROOT), str(KAGGLE_AUTO)):
    if p not in sys.path:
        sys.path.insert(0, p)

import director as director_mod
import u_sys
from host_tools import assets
from rsi_agent.host_tools import assets_huggingface
from plugins import deanchor_inspirations


class U3L1AgentRegressionTests(unittest.TestCase):
    def test_deanchor_inspirations_accepts_refuted_terminal_parent(self):
        self.assertIn('refuted', deanchor_inspirations._TERMINAL)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand_dir = root / 'candidates' / 't1-1'
            cand_dir.mkdir(parents=True)
            (cand_dir / 'model.npz').write_bytes(b'ok')
            ws_t1 = root / 'tasks' / 't1' / 'workspace'
            ws_t1.mkdir(parents=True)
            (ws_t1 / 'model.npz').write_bytes(b'ok')
            ctrl = MagicMock()
            ctrl.root = root
            ctrl.config = {'condition': 'E', 'inputs': {}}
            cand_rec = {'id': 't1:1', 'task_id': 't1', 'path': str(ws_t1 / 'model.npz'), 'workspace': str(ws_t1)}
            ctrl.state = {
                'tasks': {'t1': {'status': 'refuted', 'workspace': str(ws_t1)}},
                'candidates': [cand_rec],
                'versions': [],
            }
            ctrl._all_candidate_records.return_value = [cand_rec]
            plugin = deanchor_inspirations.DeanchorInspirationsPlugin()
            task = {
                'id': 't2',
                'inspiration_ids': ['t1:1'],
                'required_artifacts': [{'candidate_id': 't1:1', 'files': ['model.npz']}],
            }
            entry = {'id': 't2'}
            plugin.on_dispatch(ctrl, task, entry, set(), {})
            self.assertEqual(len(entry['required_artifacts']), 1)
            self.assertEqual(entry['resolved_dependencies'][0]['resolved_path'], str((ws_t1 / 'model.npz').resolve()))

    def test_director_telemetry_and_compaction_check_when_workspace_key_absent(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sess_id = '019abcde-1111-2222-3333-444455556666'
            sess_dir = root / 'director' / 'workspace' / '.agent-home' / 'sessions' / '2026' / '11' / '30'
            sess_dir.mkdir(parents=True)
            rollout = sess_dir / f'rollout-2026-11-30-{sess_id}.jsonl'
            rollout.write_text('\n'.join([
                json.dumps({'type': 'event_msg', 'payload': {'type': 'token_count', 'info': {'last_token_usage': {'input_tokens': 42000}}}}),
                json.dumps({'type': 'event_msg', 'payload': {'type': 'context_compacted'}}),
                json.dumps({'type': 'event_msg', 'payload': {'type': 'context_compacted'}}),
            ]) + '\n')
            ctrl = object.__new__(director_mod.Controller)
            ctrl.root = root
            ctrl.config = {'director_compaction_loop_limit': 2}
            ctrl.budget = MagicMock()
            ctrl.budget.data = {'requests': [{'owner': 'director-1', 'usage': {'input_tokens': 1_270_000}}]}

            # Realistic STATE.json director dict WITHOUT 'workspace' key
            d = {'status': 'running', 'owner': 'director-1', 'session': sess_id,
                 'evidence': str(root / 'native' / 'director-1'), 'baseline_compacts': 0}
            tele = ctrl._collect_director_session_telemetry(d, sess_id)
            self.assertEqual(tele['last_input_tokens'], 42000)
            self.assertEqual(tele['compaction_count'], 2)

            hit = ctrl._director_compaction_loop_check(d, throttle_seconds=0.0)
            self.assertIsNotNone(hit)
            self.assertEqual(hit['new_compacts'], 2)

    def test_assets_find_uv_and_github_ls_remote_and_kaggle_retry(self):
        with tempfile.TemporaryDirectory() as td:
            fake_uv = Path(td) / 'uv'
            fake_uv.write_text('#!/bin/sh\necho uv\n')
            fake_uv.chmod(fake_uv.stat().st_mode | stat.S_IXUSR)
            with patch.dict(os.environ, {'RSI_UV_BIN': str(fake_uv), 'PATH': ''}, clear=False):
                self.assertEqual(assets._find_uv(), str(fake_uv))

        sha_hex = 'a' * 40
        fake_done = subprocess.CompletedProcess(['git'], 0, stdout=f'{sha_hex}\tHEAD\n', stderr='')
        with patch('urllib.request.build_opener', side_effect=RuntimeError('403 rate limit')), \
             patch.object(assets.subprocess, 'run', return_value=fake_done):
            self.assertEqual(assets._github_sha('owner/repo', 'HEAD'), sha_hex)

        calls = {'n': 0}

        def flaky_ver(api, ref):
            calls['n'] += 1
            if calls['n'] == 1:
                raise ConnectionResetError(104, 'Connection reset by peer')
            return 7

        fake_sources = MagicMock()
        fake_sources.host_kaggle_api.return_value = MagicMock()
        fake_sources.current_kernel_version.side_effect = flaky_ver
        with patch.dict(sys.modules, {'rsi_agent.host_tools.sources': fake_sources}), \
             patch.object(assets.time, 'sleep', return_value=None):
            self.assertEqual(assets._latest_kaggle_version('kernel_output', 'u/k'), '7')
        self.assertEqual(calls['n'], 2)

    def test_usys_claude_title_case_orient_recovered_round_and_user_traceback(self):
        with tempfile.TemporaryDirectory() as td:
            run_root = Path(td) / 'sample-run'
            run_dir = run_root / 'run'
            (run_dir / 'live').mkdir(parents=True)
            (run_dir / 'STATE.json').write_text(json.dumps({
                'status': 'completed', 'tasks': {}, 'candidates': {}, 'selected': None,
            }))
            (run_dir / 'CONFIG.json').write_text(json.dumps({'task': {}, 'evaluation': {}}))

            # 1. Claude Code Title-Case Read + Write -> orient should be 1, NOT 16!
            exec_dir = run_dir / 'native' / 't1-1'
            exec_dir.mkdir(parents=True)
            (exec_dir / 'events.jsonl').write_text('\n'.join([
                json.dumps({'type': 'assistant', 'message': {'content': [
                    {'type': 'tool_use', 'name': 'Read', 'input': {'file_path': 'x.py'}},
                    {'type': 'tool_use', 'name': 'Write', 'input': {'file_path': 'y.py'}},
                    {'type': 'tool_use', 'name': 'Read', 'input': {'file_path': 'z.py'}},
                ]}}),
            ]) + '\n')

            # 2. Recovered director turn: top-level EXIT.json failed, round-2/EXIT.json succeeded (rc=0)
            ddir = run_dir / 'native' / 'director-1'
            (ddir / 'round-2').mkdir(parents=True)
            (ddir / 'EXIT.json').write_text(json.dumps({'exit_code': 1, 'failure': 'CODEX_TURN_FAILED'}))
            (ddir / 'round-2' / 'EXIT.json').write_text(json.dumps({'exit_code': 0}))

            # 3. User-script ModuleNotFoundError traceback in gpu-evidence RESULT.json should NOT fire F-15
            ge = run_root / 'gpu-evidence' / 'job-user-err'
            ge.mkdir(parents=True)
            (ge / 'RESULT.json').write_text(json.dumps({
                'stderr_tail': 'Traceback (most recent call last):\n  File "train.py", line 1\nModuleNotFoundError: No module named foo',
            }))

            eff = u_sys._inspect_native_efficiency(run_dir)
            self.assertEqual(eff['orientation_calls_median'], 1.0)
            rec = u_sys.inspect_single_run(run_root)
            self.assertEqual(rec['director_native_failures'], [])
            self.assertEqual(rec['gpu_sched_failures'], [])

    def test_hf_list_files_returns_sorted_paths_and_sizes(self):
        payload = json.dumps([
            {'type': 'directory', 'path': 'sub'},
            {'type': 'file', 'path': 'config.json', 'size': 512},
            {'type': 'file', 'path': 'model.safetensors', 'lfs': {'size': 4_000_000_000}},
        ]).encode('utf-8')

        class FakeResp:
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def read(self):
                return payload

        class FakeOpener:
            def open(self, req, timeout=25):
                return FakeResp()

        with patch('urllib.request.build_opener', return_value=FakeOpener()), \
             patch.object(assets_huggingface, '_hf_routes', return_value=[('https://hf-mirror.com', None)]):
            res = assets._hf_list_files('org/demo-model@main', repo_type='model')
        self.assertEqual(res['status'], 'ready')
        self.assertTrue(res['list_only'])
        self.assertEqual(res['file_count'], 2)
        self.assertEqual(res['total_bytes'], 4_000_000_512)
        self.assertEqual(res['files'][0]['path'], 'model.safetensors')
        self.assertEqual(res['files'][1]['path'], 'config.json')


if __name__ == '__main__':
    unittest.main()
