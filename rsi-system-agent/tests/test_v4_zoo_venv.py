"""Unit tests for v4 Phase 1+2 upgrades:
1. Isolated `python_venv` public_asset (0 external symlinks, inherit_runtime_site .pth + full isolation)
2. HF `allow_patterns` / `ignore_patterns` shard filtering + persistent `RSI_HF_SHARED_CACHE` reuse
3. Multi-Family Model Zoo (Map-Elites) export, non-champion greenfield preservation, and Director hot-resume
4. Competition local Git codebase (`comp_repo`) per-family branch archival excluding data/weights
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsi_agent.host_tools import assets
from rsi_agent.host_tools import assets_cache, assets_huggingface
from rsi_agent import model_zoo, comp_repo, director as director_mod


class V4ZooVenvTests(unittest.TestCase):
    def test_python_venv_creates_symlink_free_venv_and_respects_inherit_flag(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ws = root / 'ws'
            base_site = root / 'base_site'
            (base_site / 'torch').mkdir(parents=True)
            (base_site / 'numpy').mkdir(parents=True)
            calls = []

            def fake_run(cmd, **kwargs):
                calls.append(cmd)
                if 'venv' in cmd:
                    vdir = Path(cmd[-1])
                    (vdir / 'bin').mkdir(parents=True, exist_ok=True)
                    real_bin = root / 'real_py'
                    real_bin.write_bytes(b'#!/bin/sh\necho py\n')
                    (vdir / 'bin/python').symlink_to(real_bin)
                    (vdir / 'lib/python3.12/site-packages').mkdir(parents=True, exist_ok=True)
                    return SimpleNamespace(returncode=0)
                if 'install' in cmd:
                    py_path = Path(cmd[cmd.index('--python') + 1])
                    sp = py_path.parent.parent / 'lib/python3.12/site-packages'
                    md = sp / 'demo_lib-1.5.0.dist-info'
                    md.mkdir(parents=True, exist_ok=True)
                    (md / 'METADATA').write_text('Metadata-Version: 2.1\nName: demo-lib\nVersion: 1.5.0\n')
                    return SimpleNamespace(returncode=0)
                return SimpleNamespace(returncode=1)

            assets.save(ws / 'control/BASELINE_SUPPORT.json', {
                'deadline_epoch': time.time() + 60,
                'gpu_mib': 0,
                'tool_capabilities': ['public_asset'],
                'allowed_asset_kinds': ['python'],  # python_venv inherits python policy permission
            })
            assets.save(ws / 'PUBLIC_ASSET_REQUEST.json', {
                'id': 'venv-1',
                'kind': 'python_venv',
                'ref': 'demo-lib>=1.0',
                'inherit_runtime_site': True,
            })
            with patch.dict(os.environ, {'RSI_BASE_SITE_PACKAGES': str(base_site)}, clear=False), \
                 patch.object(assets.shutil, 'which', return_value='/fixture/uv'), \
                 patch.object(assets.subprocess, 'run', side_effect=fake_run):
                rec = assets.process_assets(ws)
            self.assertEqual(rec['status'], 'ready')
            res = rec['result']
            self.assertEqual(res['kind'], 'python_venv')
            self.assertTrue(res['inherit_runtime_site'])
            self.assertEqual(res['workspace_relative_python'], 'artifacts/public-assets/venvs/venv-1/venv/bin/python')
            py_bin = Path(res['python_executable'])
            self.assertTrue(py_bin.is_file() and not py_bin.is_symlink())
            pth = Path(res['site_packages']) / 'rsi_base_fallback.pth'
            self.assertEqual(pth.read_text().strip(), str(base_site))
            self.assertIn('--excludes', calls[1])

            # Pure isolated venv (inherit_runtime_site=False): no .pth and no default --excludes
            calls.clear()
            assets.save(ws / 'PUBLIC_ASSET_REQUEST.json', {
                'id': 'venv-2',
                'kind': 'python_venv',
                'ref': 'demo-lib==1.5.0',
                'inherit_runtime_site': False,
            })
            with patch.dict(os.environ, {'RSI_BASE_SITE_PACKAGES': str(base_site)}, clear=False), \
                 patch.object(assets.shutil, 'which', return_value='/fixture/uv'), \
                 patch.object(assets.subprocess, 'run', side_effect=fake_run):
                rec2 = assets.process_assets(ws)
            self.assertEqual(rec2['status'], 'ready')
            self.assertFalse(rec2['result']['inherit_runtime_site'])
            self.assertFalse((Path(rec2['result']['site_packages']) / 'rsi_base_fallback.pth').exists())
            self.assertNotIn('--excludes', calls[1])

    def test_hf_allow_ignore_patterns_and_shared_cache_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            shared = root / 'hf-shared-cache'
            sha = 'b' * 40
            dl_calls = []

            real_run = subprocess.run

            def fake_run(cmd, env=None, **kwargs):
                if cmd and cmd[0] == 'cp':
                    return real_run(cmd, env=env, **kwargs)
                dl_calls.append(cmd)
                target = Path(cmd[cmd.index('--local-dir') + 1])
                target.mkdir(parents=True, exist_ok=True)
                (target / 'config.json').write_text('{"ok": true}')
                return SimpleNamespace(returncode=0, stdout='ok', stderr='')

            with patch.dict(os.environ, {'RSI_HF_SHARED_CACHE': str(shared)}, clear=False), \
                 patch.object(assets_huggingface, '_hf_sha', return_value=sha), \
                 patch.object(assets_huggingface, '_hf_routes', return_value=[('https://hf-mirror.com', None)]), \
                 patch.object(assets.subprocess, 'run', side_effect=fake_run), \
                 patch.object(assets_cache, 'CACHE_INDEX', root / 'empty-idx'):
                # First call populates shared cache with --include / --exclude
                r1_path = root / 'r1.json'
                assets._download_hf('org/big-repo', root / 'out1', r1_path, repo_type='dataset',
                                    allow_patterns=['*.json'], ignore_patterns=['*.bin'])
                res1 = json.loads(r1_path.read_text())
                self.assertEqual(res1['status'], 'ready')
                self.assertTrue(res1['shared_cache_used'])
                self.assertEqual(len(dl_calls), 1)
                self.assertIn('--include', dl_calls[0])
                self.assertIn('*.json', dl_calls[0])
                self.assertIn('--exclude', dl_calls[0])
                self.assertIn('*.bin', dl_calls[0])

                # Second call into a completely different workspace reuses shared cache with 0 hf downloads!
                r2_path = root / 'r2.json'
                assets._download_hf('org/big-repo', root / 'out2', r2_path, repo_type='dataset',
                                    allow_patterns=['*.json'], ignore_patterns=['*.bin'])
                res2 = json.loads(r2_path.read_text())
                self.assertEqual(res2['status'], 'ready')
                self.assertTrue(res2['shared_cache_used'])
                self.assertEqual(len(dl_calls), 1)  # NO second network call!
                self.assertTrue((root / 'out2/files/config.json').is_file())

    def test_model_zoo_preserves_weaker_deanchor_family_and_comp_repo_commits_code_only(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run_dir = root / 'run_r1'
            zoo_dir = root / 'zoo'
            repo_dir = root / 'comp_repo'

            # Create two distinct family workspaces: strong anchored tree + weaker deanchor neural
            ws_tree = root / 'ws_tree'
            ws_cnn = root / 'ws_cnn'
            for ws, code in [(ws_tree, 'def fit_tree(): return 1\n'), (ws_cnn, 'def fit_cnn(): return 2\n')]:
                ws.mkdir(parents=True)
                (ws / 'train.py').write_text(code)
                (ws / 'data_dump.csv').write_text('a,b\n1,2\n')  # must be excluded from Git!
                (ws / 'artifacts/uv-cache').mkdir(parents=True)
                (ws / 'artifacts/uv-cache/huge.bin').write_bytes(b'x' * 100)
                (ws / 'ext_link').symlink_to('/etc/hosts')  # must NOT enter zoo!

            c_tree = run_dir / 'candidates/t1-1'
            c_cnn = run_dir / 'candidates/t2-1'
            for cdir in (c_tree, c_cnn):
                cdir.mkdir(parents=True)
                (cdir / 'dev_oof.csv').write_text('id,y\n1,0.1\n')
                (cdir / 'delivery.zip').write_bytes(b'PK')

            state = {
                'selection': {'evaluation': {'config': {'metric': 'oof_mcrmse', 'mode': 'min'}}},
                'tasks': {
                    't1': {'family': 'gbdt-anchor', 'deanchor': False, 'workspace': str(ws_tree)},
                    't2': {'family': 'vision-cnn', 'deanchor': True, 'workspace': str(ws_cnn)},
                },
                'candidates': [
                    {
                        'id': 't1:1', 'task_id': 't1', 'family': 'gbdt-anchor', 'deanchored': False,
                        'evaluation': {'valid': True, 'value': 0.820, 'delivery': {'valid': True}},
                        'return': {'candidate': {'path': str(c_tree / 'dev_oof.csv'), 'delivery_path': str(c_tree / 'delivery.zip')}, 'summary': 'Strong GBDT'},
                    },
                    {
                        'id': 't2:1', 'task_id': 't2', 'family': 'vision-cnn', 'deanchored': True,
                        'evaluation': {'valid': True, 'value': 0.880, 'delivery': {'valid': True}},
                        'return': {'candidate': {'path': str(c_cnn / 'dev_oof.csv'), 'delivery_path': str(c_cnn / 'delivery.zip')}, 'summary': 'Deanchor CNN V1'},
                    },
                ],
            }
            (run_dir / 'STATE.json').write_text(json.dumps(state))

            # 1. Export to Model Zoo
            zres = model_zoo.export_run_to_zoo(run_dir, zoo_dir)
            self.assertEqual(zres['status'], 'ok')
            self.assertEqual(set(zres['updated_families']), {'gbdt-anchor', 'vision-cnn'})
            self.assertEqual(zres['total_families'], 2)
            idx = json.loads((zoo_dir / 'INDEX.json').read_text())
            self.assertEqual([f['family'] for f in idx['families']], ['gbdt-anchor', 'vision-cnn'])
            # Zero symlinks & no uv-cache in zoo!
            self.assertEqual([p for p in zoo_dir.rglob('*') if p.is_symlink()], [])
            self.assertFalse((zoo_dir / 'vision-cnn/workspace/artifacts/uv-cache').exists())
            self.assertTrue((zoo_dir / 'vision-cnn/workspace/train.py').is_file())

            # 2. Export to Competition Git Repo
            gres = comp_repo.export_run_to_repo(run_dir, repo_dir, zoo_dir=zoo_dir)
            self.assertEqual(gres['status'], 'ok')
            self.assertEqual(len(gres['commits']), 2)
            for c in gres['commits']:
                self.assertEqual(c['status'], 'committed')
            # Verify data_dump.csv is NOT tracked on exp/vision-cnn, while train.py IS tracked!
            files_cnn = subprocess.run(
                ['git', '-C', str(repo_dir), 'ls-tree', '-r', '--name-only', 'exp/vision-cnn'],
                check=True, text=True, capture_output=True,
            ).stdout.splitlines()
            self.assertIn('train.py', files_cnn)
            self.assertNotIn('data_dump.csv', files_cnn)

            # Re-export unchanged code -> status='unchanged' (no empty commits!)
            gres2 = comp_repo.export_run_to_repo(run_dir, repo_dir, zoo_dir=zoo_dir)
            self.assertTrue(all(c['status'] == 'unchanged' for c in gres2['commits']))

    def test_director_mounts_zoo_and_allows_direct_family_hot_resume_startpoint(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            p_dir = root / 'p'; p_dir.mkdir(); (p_dir / 'SKILL.md').write_text('# P')
            m_dir = root / 'm'; m_dir.mkdir(); (m_dir / 'INDEX.md').write_text('# M')
            sp_dir = root / 'sp'; sp_dir.mkdir(); (sp_dir / 'TASK.md').write_text('# T')
            zoo_dir = root / 'zoo'
            (zoo_dir / 'neural-v1/workspace').mkdir(parents=True)
            (zoo_dir / 'neural-v1/workspace/model.py').write_text('x = 1\n')
            (zoo_dir / 'neural-v1/candidate').mkdir(parents=True)
            (zoo_dir / 'neural-v1/candidate/oof.csv').write_text('a\n1\n')
            (zoo_dir / 'INDEX.json').write_text(json.dumps({
                'metric': 'oof', 'mode': 'min', 'family_count': 1, 'best_value': 0.9,
                'families': [{
                    'family': 'neural-v1', 'value': 0.9, 'deanchored': True,
                    'candidate_id': 'r1:1', 'source_run': 'r1',
                    'candidate_rel': 'neural-v1/candidate/oof.csv',
                    'workspace_rel': 'neural-v1/workspace',
                }],
            }))
            (zoo_dir / 'INDEX.md').write_text('# Zoo')

            cfg = {
                'schema_version': 1, 'condition': 'D', 'backend': 'simulation',
                'inputs': {'p_path': str(p_dir), 'p_version': 'p-v9-test', 'm_path': str(m_dir), 'm_version': 'm-test', 'zoo_path': str(zoo_dir)},
                'task': {
                    'question': 'q', 'hypothesis': 'h', 'startpoint': str(sp_dir),
                    'metrics': {'primary': 'oof', 'direction': 'min'},
                    'rules': ['r'], 'boundaries': ['b'], 'return_conditions': ['c'],
                },
                'selection': {'metric': 'oof', 'mode': 'min'},
                'max_executors': 2,
                'budget': {'deadline_epoch': time.time() + 600, 'model_requests': 10, 'request_bytes': 100000, 'max_output_tokens': 1024, 'gpu_seconds': 0},
                'simulation': {'decisions': {'0': {'action': 'wait', 'reason': 'ok'}}},
            }
            run_dir = root / 'run'
            ctrl = director_mod.Controller(run_dir, cfg)
            # Verify inputs/zoo was snapshotted & manifest updated
            self.assertTrue((run_dir / 'inputs/zoo/neural-v1/workspace/model.py').is_file())
            manifest = json.loads((run_dir / 'inputs/manifest.json').read_text())
            self.assertEqual(manifest['zoo_path'], str(run_dir / 'inputs/zoo'))

            # Dispatch a task hot-resuming from inputs/zoo/neural-v1/workspace!
            resumable_sp = str((run_dir / 'inputs/zoo/neural-v1/workspace').resolve())
            task = {
                'id': 't-resume-neural', 'question': 'q', 'hypothesis': 'h',
                'startpoint': resumable_sp, 'metrics': {'primary': 'oof', 'direction': 'min'},
                'rules': ['r'], 'boundaries': ['b'], 'return_conditions': ['c'],
                'budget': {'seconds': 60}, 'family': 'neural-v1', 'deanchor': True,
            }
            ctrl.dispatch(task)
            entry = ctrl.state['tasks']['t-resume-neural']
            self.assertTrue(entry['workspace_copy'])
            self.assertEqual(entry['source'], resumable_sp)

    def test_f01_python_venv_only_excludes_present_base_pkgs_and_inherits_torch_site(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ws = root / 'ws'
            base_site = root / 'base_site'
            (base_site / 'numpy').mkdir(parents=True)
            torch_site = root / 'torch_site'
            (torch_site / 'torch').mkdir(parents=True)

            def fake_run(cmd, **kwargs):
                if 'venv' in cmd:
                    vdir = Path(cmd[-1])
                    (vdir / 'bin').mkdir(parents=True, exist_ok=True)
                    (vdir / 'bin/python').write_text('#!/bin/sh\n', encoding='utf-8')
                    (vdir / 'lib/python3.12/site-packages').mkdir(parents=True, exist_ok=True)
                return SimpleNamespace(returncode=0, stdout='', stderr='')

            # Case 1: base_site has numpy ONLY (no torch), no RSI_TORCH_SITE_PACKAGES -> torch MUST NOT be excluded!
            out1 = ws / 'artifacts/v_notorch'
            with patch.dict(os.environ, {'RSI_BASE_SITE_PACKAGES': str(base_site), 'RSI_TORCH_SITE_PACKAGES': ''}), \
                 patch.object(assets.shutil, 'which', return_value='/usr/bin/uv'), \
                 patch.object(assets.subprocess, 'run', side_effect=fake_run):
                r1 = assets._prepare_python_venv('tabicl==2.2.0', out1, out1 / 'res.json', time.time() + 60, workspace=ws, inherit_runtime_site=True)
            self.assertEqual(r1['status'], 'ready')
            self.assertIn('numpy', r1['excluded_dependencies'])
            self.assertNotIn('torch', r1['excluded_dependencies'])
            self.assertIn('runtime_capabilities', r1)

            # Case 2: RSI_TORCH_SITE_PACKAGES provided -> torch_site auto-appended to .pth & torch excluded!
            out2 = ws / 'artifacts/v_withtorch'
            with patch.dict(os.environ, {'RSI_BASE_SITE_PACKAGES': str(base_site), 'RSI_TORCH_SITE_PACKAGES': str(torch_site)}), \
                 patch.object(assets.shutil, 'which', return_value='/usr/bin/uv'), \
                 patch.object(assets.subprocess, 'run', side_effect=fake_run):
                r2 = assets._prepare_python_venv('tabicl==2.2.0', out2, out2 / 'res.json', time.time() + 60, workspace=ws, inherit_runtime_site=True)
            self.assertEqual(r2['status'], 'ready')
            self.assertIn(str(torch_site), r2['inherited_site_paths'])
            self.assertIn('torch', r2['excluded_dependencies'])
            pth = (Path(r2['site_packages']) / 'rsi_base_fallback.pth').read_text()
            self.assertIn(str(torch_site), pth)

    def test_f02_retry_transient_recovers_connection_reset_and_hf_retry(self):
        attempts = {'n': 0}
        def flaky():
            attempts['n'] += 1
            if attempts['n'] < 2:
                raise ConnectionResetError(104, 'Connection reset by peer')
            return 'ok'
        self.assertEqual(assets._retry_transient(flaky, attempts=3, backoff=0.01), 'ok')
        self.assertEqual(attempts['n'], 2)

        # Verify _download_hf retries once on transient failure before falling back
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = root / 'hf_out'
            res_p = root / 'res.json'
            calls = {'n': 0}
            def fake_hf_run(cmd, **kwargs):
                calls['n'] += 1
                if calls['n'] == 1:
                    return SimpleNamespace(returncode=1, stdout='', stderr='ConnectionResetError: 104')
                ld = Path(cmd[cmd.index('--local-dir') + 1])
                ld.mkdir(parents=True, exist_ok=True)
                (ld / 'weights.ckpt').write_text('ok', encoding='utf-8')
                return SimpleNamespace(returncode=0, stdout='ok', stderr='')
            sha = 'b' * 40
            with patch.object(assets_huggingface, '_hf_sha', return_value=sha), \
                 patch.object(assets_huggingface, '_hf_routes', return_value=[('https://huggingface.co', 'http://127.0.0.1:17891')]), \
                 patch.object(assets.time, 'sleep', return_value=None), \
                 patch.object(assets.subprocess, 'run', side_effect=fake_hf_run):
                assets._download_hf('owner/repo', out, res_p, allow_patterns=['*weights*.ckpt'])
            res = json.loads(res_p.read_text())
            self.assertEqual(res['status'], 'ready')
            self.assertEqual(calls['n'], 2)


if __name__ == '__main__':
    unittest.main()
