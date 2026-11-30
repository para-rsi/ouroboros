"""Exercise the local competition launcher's file and CLI entry points."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from test_new_rsi_arch import LAUNCHER_PATH, REPO_ROOT, _load_launcher_module


class CompetitionLauncherTests(unittest.TestCase):
    def setUp(self):
        self.launcher = _load_launcher_module()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.baseline = self.root / 'baseline'
        self.baseline.mkdir()
        self.goal = self.root / 'GOAL.md'
        self.goal.write_text('# Launch fixture\n')
        self.events = []
        self.deadlines = []
        self.reject_at = None
        self.discover_runs = Mock(return_value=[self.root / 'earlier-run'])

    def _check(self, name):
        self.events.append(name)
        if self.reject_at == name:
            raise RuntimeError(f'fixture {name} rejected')
        return {}

    def _compile_tree(self, argv, **kwargs):
        self.assertIn('run-u', argv)
        self.events.append('run-u')
        tree = Path(argv[argv.index('--tree-path') + 1])
        tree.write_text('# Compiled tree fixture\n')
        return subprocess.CompletedProcess(argv, 0)

    def _validate_director(self, cfg, *args):
        self.deadlines.append(cfg['budget']['deadline_epoch'])
        return self._check('director')

    def _run(self, run_dir, *options):
        argv = [
            '--competition', 'fixture-competition', '--run-dir', str(run_dir),
            '--baseline-dir', str(self.baseline), '--goal-md', str(self.goal),
            '--gpu-mib', '0', '--blank-m',
            '--no-prior-art-skill', '--no-auto-prior-art', '--no-public-kernels-scout',
            *options,
        ]
        runner = SimpleNamespace(discover_competition_runs=self.discover_runs)
        with (
            patch.multiple(
                self.launcher,
                _preflight_four_point=lambda *args: self._check('baseline'),
                _ensure_gpu_runtime_and_probe=lambda *args, **kwargs: self._check('runtime'),
                _run_preflight_and_director_validate=self._validate_director,
                time=SimpleNamespace(time=lambda: 120 if 'run-u' in self.events else 0),
            ),
            patch.dict(sys.modules, {'plugins.u_runner': runner}),
            patch.object(sys, 'path', sys.path[:]),
            patch.object(self.launcher.subprocess, 'run', side_effect=self._compile_tree),
            redirect_stdout(StringIO()) as output,
            redirect_stderr(StringIO()),
        ):
            self.assertEqual(self.launcher.main(argv), 0)
        summary = json.loads(output.getvalue())
        self.assertEqual(Path(summary['worktree_shim']).resolve(), REPO_ROOT / 'integrations/kaggle-auto')
        return summary

    def test_post_round_mode_from_spec_yields_only_to_explicit_cli(self):
        tree = self.root / 'TREE.md'
        tree.write_text('# Existing tree fixture\n')
        spec = self.root / 'spec.json'
        spec.write_text(json.dumps({
            'competition_tree': str(tree), 'post_round_u_mode': 'off', 'max_executors': 3,
        }))
        for cli_mode, expected in [(None, None), ('tree-only', 'tree-only'), ('auto', 'full')]:
            with self.subTest(cli_mode=cli_mode):
                run_dir = self.root / (cli_mode or 'spec-only')
                overrides = ['--post-round-u-mode', cli_mode] if cli_mode else []
                summary = self._run(run_dir, '--spec', str(spec), '--offline-dry-run', *overrides)
                hook = summary['post_round_u']
                self.assertEqual(hook['mode'] if hook else None, expected)
                self.assertEqual((run_dir / 'run_post_round_u.sh').is_file(), expected is not None)
                cfg = json.loads((run_dir / 'LAUNCH_CONFIG.json').read_text())
                self.assertEqual(cfg['max_executors'], 3)

    def test_auto_init_tree_runs_after_all_preflight_checks(self):
        for reject_at, expected in [
            ('baseline', ['baseline']),
            ('director', ['baseline', 'runtime', 'director']),
            (None, ['baseline', 'runtime', 'director', 'run-u', 'director']),
        ]:
            with self.subTest(reject_at=reject_at):
                self.events.clear()
                self.deadlines.clear()
                self.reject_at = reject_at
                run_dir = self.root / (reject_at or 'pass')
                tree = self.root / f'{run_dir.name}-tree.md'
                options = ('--competition-tree', str(tree), '--auto-init-tree')
                if reject_at:
                    with self.assertRaisesRegex(RuntimeError, f'fixture {reject_at} rejected'):
                        self._run(run_dir, *options)
                else:
                    self._run(run_dir, *options)
                self.assertEqual(self.events, expected)
                self.assertEqual(tree.is_file(), reject_at is None)
                if reject_at is None:
                    before, after = self.deadlines
                    self.assertEqual(after - before, 120)

    def test_dry_run_defers_tree_compilation_even_with_spec_false(self):
        spec = self.root / 'spec.json'
        spec.write_text(json.dumps({'dry_run': False, 'offline_dry_run': False}))
        for flag in ('--dry-run', '--offline-dry-run'):
            with self.subTest(flag=flag):
                self.events.clear()
                run_dir = self.root / flag.removeprefix('--')
                tree = self.root / f'{run_dir.name}-tree.md'
                summary = self._run(
                    run_dir, '--competition-tree', str(tree), '--auto-init-tree',
                    '--spec', str(spec), flag,
                )
                self.assertEqual(summary['status'], 'dry_run_ready')
                self.assertEqual(self.events, ['baseline', 'runtime', 'director'])
                self.assertFalse(tree.exists())
                self.discover_runs.assert_not_called()
                self.assertTrue(any(str(tree) in warning for warning in summary['warnings']))

    def test_file_loaded_launchers_bind_helpers_to_their_own_checkout(self):
        for label in ('first', 'second'):
            with self.subTest(label=label):
                checkout = self.root / label
                scripts = checkout / 'scripts'
                scripts.mkdir(parents=True)
                for name in ('launch_competition_rsi.py', 'competition_preflight.py', 'competition_public_sources.py'):
                    shutil.copyfile(LAUNCHER_PATH.with_name(name), scripts / name)
                launcher = _load_launcher_module(scripts / LAUNCHER_PATH.name)
                self.assertEqual(launcher.DEFAULT_AGENT_SOURCE, checkout)
                for module in (launcher.competition_preflight, launcher.competition_public_sources):
                    self.assertEqual(Path(module.__file__).resolve().parent, scripts)
