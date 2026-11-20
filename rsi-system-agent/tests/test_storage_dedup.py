"""Tests for Host+Director storage deduplication and shared read-only cache."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from rsi_agent.bridge import read_json
from rsi_agent.director import Controller, failure, freeze_candidate, freeze_file, snapshot


HOST = os.environ.get('RSI_TEST_HOST_SOURCE', '')


class StorageDedupTests(unittest.TestCase):
    def _make_controller(self, base, condition='D', backend='simulation'):
        for name in ('p', 'm', 'start', 'history'):
            (base / name).mkdir(parents=True, exist_ok=True)
            (base / name / 'INDEX.md').write_text(name)
        (base / 'start/solver.py').write_text('print(42)\n')
        (base / 'p/SKILL.md').write_text('Frozen method fixture')
        root = base / 'run'
        base_task = {'question': 'CPU fixture', 'hypothesis': 'fixture', 'startpoint': str(base / 'start'),
                     'metrics': {'metric': 'dev'}, 'rules': ['CPU fixture'], 'return_conditions': ['fixture'], 'boundaries': []}
        config = {
            'schema_version': 1, 'condition': condition, 'backend': backend, 'max_executors': 2,
            'budget': {'deadline_epoch': time.time() + 30, 'model_requests': 20,
                       'request_bytes': 100000, 'max_output_tokens': 256, 'gpu_seconds': 0},
            'model': {'name': 'fixture', 'base_url': 'http://127.0.0.1:9'},
            'inputs': {'p_path': str(base / 'p'), 'm_path': str(base / 'm'),
                       'history_paths': [str(base / 'history')], 'p_version': 'fixture-p', 'm_version': 'fixture-m'},
            'task': base_task,
            'simulation': {'decisions': {}, 'tasks': {}},
        }
        if condition == 'I':
            config['selection'] = {'metric': 'dev', 'mode': 'max'}
            equal_budget = {'seconds': 30, 'model_requests': 10, 'request_bytes': 50000,
                            'max_output_tokens': 256, 'gpu_seconds': 0}
            config['independent_tasks'] = [
                dict(base_task, id='a', budget=dict(equal_budget)),
                dict(base_task, id='b', budget=dict(equal_budget)),
            ]
        c = Controller(root, config)
        self.addCleanup(c.budget.close)
        return base, c

    def _task(self, c, name, seconds=60):
        return dict(c.config['task'], id=name, budget={'seconds': seconds, 'max_output_tokens': 1024})

    def _result(self, name, score=1):
        res = failure(name, '')
        res.update(status='completed', conclusion='Explicit synthetic fixture', evidence_level='simulation',
                   evaluation={'config': {'metric': 'dev', 'fixture': True}, 'results': {'dev': score}},
                   candidate={'path': 'solver.py'})
        return res

    def test_workspace_copy_hardlinks_large_files_readonly_and_copies_small_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / 'parent'
            (parent / 'work/cache').mkdir(parents=True)
            small = parent / 'train.py'
            small.write_text('print("v1")\n')
            large = parent / 'work/cache/tr_base.bin'
            large.write_bytes(b'x' * 4096)

            child = root / 'child'
            snapshot(parent, child, workspace_copy=True, large_file_bytes=1024)

            child_small = child / 'train.py'
            child_large = child / 'work/cache/tr_base.bin'
            self.assertFalse(os.path.samefile(small, child_small))
            self.assertNotEqual(child_small.stat().st_mode & 0o200, 0)
            self.assertTrue(os.path.samefile(large, child_large))
            self.assertEqual(child_large.stat().st_mode & 0o222, 0)

            # Child can unlink and replace a large inherited file without mutating parent.
            child_large.unlink()
            child_large.write_bytes(b'recomputed')
            self.assertEqual(large.read_bytes(), b'x' * 4096)
            self.assertFalse(os.path.samefile(large, child_large))

    def test_freeze_candidate_and_choose_hardlink_frozen_host_snapshots_and_copy_mutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, c = self._make_controller(Path(tmp), condition='D')
            c.config['delivery_validation'] = {'metric': 'delivery_valid', 'mode': 'max', 'command': ['unused']}
            ws = c.root / 'tasks/a/workspace'
            ws.mkdir(parents=True)
            ws_dev = ws / 'dev.csv'
            ws_dev.write_text('mutable dev')
            ws_sub = ws / 'submission.csv'
            ws_sub.write_text('mutable sub')

            # Mutable workspace files are copied, never hardlinked directly to workspace.
            cand_mutable = freeze_candidate({'path': str(ws_dev), 'delivery_path': str(ws_sub)},
                                            c.root / 'candidates/a-0', run_root=c.root)
            self.assertFalse(os.path.samefile(ws_dev, cand_mutable['path']))
            self.assertFalse(os.path.samefile(ws_sub, cand_mutable['delivery_path']))

            # Host-frozen 0o400 files inside evaluations/ are hardlinked across candidates/, checkpoints/, selected/.
            eval_dir = c.root / 'evaluations/a-1/candidate'
            eval_deliv_dir = c.root / 'evaluations/a-1/delivery/candidate'
            eval_dir.mkdir(parents=True)
            eval_deliv_dir.mkdir(parents=True)
            frozen_dev = eval_dir / 'dev.csv'
            frozen_dev.write_text('frozen dev')
            frozen_dev.chmod(0o400)
            frozen_sub = eval_deliv_dir / 'submission.csv'
            frozen_sub.write_text('frozen sub')
            frozen_sub.chmod(0o400)

            frozen = freeze_candidate({'path': str(frozen_dev), 'delivery_path': str(frozen_sub)},
                                      c.root / 'candidates/a-1', run_root=c.root)
            self.assertTrue(os.path.samefile(frozen_dev, frozen['path']))
            self.assertTrue(os.path.samefile(frozen_sub, frozen['delivery_path']))

            ret = self._result('a', 10)
            ret.update(candidate=frozen, evaluation={'config': {'metric': 'dev'}, 'results': {'dev': 10}},
                       delivery_validation={'valid': True, 'delivery_valid': 1, 'candidate': frozen['delivery_path']})
            c.state['tasks']['a'] = {'task': self._task(c, 'a'), 'status': 'completed', 'workspace': str(ws), 'return': ret}
            c.state['candidates'] = [{'id': 'a:1', 'task_id': 'a', 'return': ret}]

            c.choose('a', frozen['path'], final=False)
            self.assertTrue(os.path.samefile(frozen_dev, c.state['saved_selection']['path']))
            c.choose('a', frozen['path'], final=True)
            self.assertTrue(os.path.samefile(frozen_sub, c.state['selection']['path']))

            # Fallback checkpoint freezes into destination even on distinct target name collision.
            extra = c.root / 'selected/other.csv'
            freeze_file(frozen_dev, extra, run_root=c.root)
            self.assertTrue(os.path.samefile(frozen_dev, extra))

    def test_condition_d_mounts_shared_cache_while_condition_i_stays_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, cd = self._make_controller(Path(tmp) / 'run-d', condition='D')
            cd.dispatch(self._task(cd, 'a'))
            with patch.object(cd, 'start') as start_d:
                cd.start_pending()
            mounts_d = read_json(Path(cd.state['tasks']['a']['workspace']) / 'control/RESOURCE_MOUNTS.json')
            expected_shared = str(cd.shared_cache_root().resolve())
            self.assertIn(expected_shared, mounts_d)
            prompt_d = json.loads(start_d.call_args.args[3].splitlines()[-1])
            self.assertEqual(prompt_d['shared_cache']['path'], expected_shared)

            _, ci = self._make_controller(Path(tmp) / 'run-i', condition='I')
            self.assertIsNone(ci.shared_cache_root())
            ci.dispatch(ci.config['independent_tasks'][0])
            with patch.object(ci, 'start') as start_i:
                ci.start_pending()
            ws_i = Path(ci.state['tasks']['a']['workspace'])
            self.assertFalse((ws_i / 'control/RESOURCE_MOUNTS.json').exists())
            prompt_i = json.loads(start_i.call_args.args[3].splitlines()[-1])
            self.assertNotIn('shared_cache', prompt_i)

    @unittest.skipUnless(HOST and Path(HOST).is_dir(), 'Set RSI_TEST_HOST_SOURCE to run paired shared-cache E2E')
    def test_finish_return_publishes_shared_artifacts_via_host_cli_for_sibling_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, c = self._make_controller(Path(tmp) / 'run-e2e', condition='D')
            c.config['backend'] = 'native'
            c.config['evaluation'] = None
            c.config['delivery_validation'] = None
            c.config['native'] = {
                'host_source': HOST,
                'host_python': sys.executable,
                'python': sys.executable,
                'readonly_paths': [],
            }
            t_a = self._task(c, 'a')
            c.dispatch(t_a)
            with patch.object(c, 'start'):
                c.start_pending()
            ea = c.state['tasks']['a']
            wa = Path(ea['workspace'])
            (wa / 'work/feats').mkdir(parents=True)
            feat = wa / 'work/feats/tr_base.bin'
            feat.write_bytes(b'shared-feature-bytes')
            ret = self._result('a', 1)
            ret['shared_artifacts'] = [{'name': 'base_feats', 'path': 'work/feats'}]
            with patch.object(c, 'close_gpu_jobs', return_value=None):
                c.finish_return('a', ea, ret)

            saved_ret = read_json(c.root / 'tasks/a/RETURN.json')
            self.assertEqual(saved_ret['published_shared_artifacts']['status'], 'published')
            shared_feat = c.shared_cache_root() / 'base_feats/tr_base.bin'
            self.assertTrue(shared_feat.is_file())
            self.assertTrue(os.path.samefile(feat, shared_feat))
            self.assertEqual(shared_feat.stat().st_mode & 0o222, 0)

            # Next sibling sees base_feats listed in context['shared_cache']['available'] and mounted via RESOURCE_MOUNTS.
            t_b = self._task(c, 'b')
            c.dispatch(t_b)
            with patch.object(c, 'start') as start_b:
                c.start_pending()
            prompt_b = json.loads(start_b.call_args.args[3].splitlines()[-1])
            self.assertEqual([x['name'] for x in prompt_b['shared_cache']['available']], ['base_feats'])


if __name__ == '__main__':
    unittest.main()
