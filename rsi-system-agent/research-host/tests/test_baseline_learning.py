import json
import shutil
import tempfile
import unittest
from pathlib import Path

from rsi_ml.baseline_learning import install, validate

ROOT = Path(__file__).resolve().parents[1]
P_PACKAGE = ROOT / 'control/baseline-completion-20261026/packages/p0071-autonomy-evidence-m0'


class LearningRoundTests(unittest.TestCase):
    def _workspace(self, root):
        workspace = root / 'ws'
        (workspace / 'control').mkdir(parents=True)
        return workspace

    def _baseline(self, root):
        base = root / 'base'
        base.mkdir()
        (base / 'PROGRESS.md').write_text('# baseline progress\n')
        (base / 'FINAL.json').write_text(json.dumps({'candidate': 'base-candidate'}))
        job = root / 'job'
        job.mkdir()
        (job / 'RESULT.json').write_text(json.dumps({
            'submission': {'ref': 7, 'public_score': 0.5, 'status': 'COMPLETE'}}))
        return base, job

    def _memory(self, root, entries=('case-one.md', 'case-two.md')):
        memory = root / 'm'
        (memory / 'cases').mkdir(parents=True, exist_ok=True)
        (memory / 'INDEX.md').write_text('# learning M\n')
        for name in entries:
            (memory / 'cases' / name).write_text('observed case\n')
        return memory

    def test_install_binds_memory_u_and_named_baseline(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            workspace = self._workspace(root)
            base, job = self._baseline(root)
            info = install(workspace, p_package=P_PACKAGE, m_package=self._memory(root),
                           baseline_workspace=base, baseline_job=job, m_id='m-round-1')
            self.assertEqual(info['M'], 'm-round-1')
            self.assertEqual(info['active_memory_entries'], 2)
            self.assertTrue(info['updates_enabled'])
            self.assertEqual(info['baseline']['submission']['public_score'], 0.5)
            self.assertTrue((workspace / 'history/BASELINE.json').is_file())
            self.assertTrue((workspace / 'history/baseline/PROGRESS.md').is_file())
            self.assertEqual(validate(workspace)['M'], 'm-round-1')

    def test_explicitly_bound_empty_memory_is_allowed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            workspace = self._workspace(root)
            base, job = self._baseline(root)
            info = install(workspace, p_package=P_PACKAGE, m_package=self._memory(root, entries=()),
                           baseline_workspace=base, baseline_job=job, m_id='m-empty')
            self.assertEqual(info['active_memory_entries'], 0)
            self.assertTrue(info['updates_enabled'])

    def test_memory_tamper_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            workspace = self._workspace(root)
            base, job = self._baseline(root)
            install(workspace, p_package=P_PACKAGE, m_package=self._memory(root),
                    baseline_workspace=base, baseline_job=job)
            (workspace / '.agents/skills/rsi-loop/memory/cases/case-one.md').write_text('changed\n')
            with self.assertRaisesRegex(ValueError, 'changed'):
                validate(workspace)

    def test_existing_binding_cannot_be_reopened_in_place(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            workspace = self._workspace(root)
            base, job = self._baseline(root)
            install(workspace, p_package=P_PACKAGE, m_package=self._memory(root),
                    baseline_workspace=base, baseline_job=job)
            with self.assertRaisesRegex(ValueError, 'new workspace'):
                install(workspace, p_package=P_PACKAGE, m_package=self._memory(root),
                        baseline_workspace=base, baseline_job=job)

    def test_missing_baseline_identity_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            workspace = self._workspace(root)
            with self.assertRaisesRegex(ValueError, 'must name its baseline'):
                install(workspace, p_package=P_PACKAGE, m_package=self._memory(root))

    def test_artifacts_notes_sources_is_copied(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            workspace = self._workspace(root)
            base, job = self._baseline(root)
            (base / 'artifacts/notes').mkdir(parents=True)
            (base / 'artifacts/notes/SOURCES.md').write_text('# narrow source record\n')
            install(workspace, p_package=P_PACKAGE, m_package=self._memory(root),
                    baseline_workspace=base, baseline_job=job)
            copied = workspace / 'history/baseline/SOURCES.md'
            self.assertTrue(copied.is_file())
            self.assertIn('narrow source record', copied.read_text())

    def test_memory_replacement_can_retract_parent_case(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            parent = root / 'p-parent'
            shutil.copytree(P_PACKAGE, parent)
            old_case = parent / 'skills/rsi-loop/memory/cases/old.md'
            old_case.parent.mkdir(parents=True)
            old_case.write_text('old parent case\n')
            workspace = self._workspace(root)
            base, job = self._baseline(root)
            info = install(workspace, p_package=parent, m_package=self._memory(root, entries=()),
                           baseline_workspace=base, baseline_job=job)
            self.assertEqual(info['active_memory_entries'], 0)
            self.assertFalse((workspace / '.agents/skills/rsi-loop/memory/cases/old.md').exists())

    def test_agents_instructions_follow_the_learning_binding(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            workspace = self._workspace(root)
            (workspace / 'AGENTS.md').write_text(
                '通用p007.1，独立M空，U关闭。仅官方数据/公开资料/本轮T与H；不得带入私有旧研究。\n')
            base, job = self._baseline(root)
            install(workspace, p_package=P_PACKAGE, m_package=self._memory(root),
                    baseline_workspace=base, baseline_job=job)
            text = (workspace / 'AGENTS.md').read_text()
            self.assertNotIn('独立M空', text)
            self.assertIn('学习轮：', text)
            self.assertIn('history/', text)
            (workspace / 'AGENTS.md').write_text(
                '通用p007.1，独立M空，U关闭。仅官方数据/公开资料/本轮T与H；不得带入私有旧研究。\n')
            with self.assertRaisesRegex(ValueError, 'M0'):
                validate(workspace)

    def test_prepared_never_run_m0_view_can_be_replaced(self):
        from rsi_ml.baseline_m0 import MODE_P0071, install as install_m0
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            workspace = self._workspace(root)
            base, job = self._baseline(root)
            install_m0(workspace, mode=MODE_P0071)
            info = install(workspace, p_package=P_PACKAGE, m_package=self._memory(root),
                           baseline_workspace=base, baseline_job=job, replace_fresh_m0=True)
            self.assertEqual(info['active_memory_entries'], 2)
            self.assertEqual(info['P'], 'p0071-autonomy-evidence-m0')


if __name__ == '__main__':
    unittest.main()
