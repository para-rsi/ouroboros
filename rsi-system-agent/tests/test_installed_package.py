"""Exercise real installed wheels outside the checkout; native agents are fixtures."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest
import venv
from datetime import datetime, timezone

from test_dsh_bridge import FAKE as DSH_FIXTURE
from test_pi_bridge import FAKE as PI_FIXTURE
from test_kaggle_auto_bridge import FAKE as CC_FIXTURE
from test_two_skill_contract import assert_two_skill_context

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which('uv'), 'uv is required to build/install the local wheels')
class InstalledPackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='rsi-installed-package-')
        cls.addClassCleanup(cls.temp.cleanup)
        cls.base = Path(cls.temp.name)
        wheels = cls.base/'wheels'
        for project in [ROOT, ROOT/'rsi-skills']:
            # Deleted package data can survive setuptools' incremental build/ tree.
            # Exercise a release from clean sources, independently of local caches.
            source = cls.base / ('source-' + project.name)
            shutil.copytree(project, source, ignore=shutil.ignore_patterns(
                '.git', '.venv', '.local', '__pycache__', 'build', 'dist', '*.egg-info'))
            result = subprocess.run(['uv', 'build', '--offline', '--wheel', '--out-dir', str(wheels), str(source)],
                                    capture_output=True, text=True, timeout=60)
            if result.returncode:
                raise AssertionError(result.stderr)
        target = cls.base/'venv'
        venv.EnvBuilder(with_pip=False).create(target)
        cls.python = target/'bin/python'
        result = subprocess.run(['uv', 'pip', 'install', '--python', str(cls.python), '--no-index', '--no-deps',
                                 *map(str, wheels.glob('*.whl'))], capture_output=True, text=True, timeout=30)
        if result.returncode:
            raise AssertionError(result.stderr)

    def test_cc_wheel_freezes_packaged_methods_and_dependency_without_checkout_config(self):
        work = self.base/'cc-work'; work.mkdir()
        fake = self.base/'fake-cc'; fake.write_text(CC_FIXTURE); fake.chmod(0o755)
        config = self.base/'cc-engine.json'
        generated = subprocess.run([str(self.python), '-I', '-m', 'rsi_agent.bridge',
                                    '--write-engine-config', str(config), '--claude', str(fake)],
                                   cwd=self.base, capture_output=True, text=True, timeout=10)
        self.assertEqual(generated.returncode, 0, generated.stderr)
        engine = json.loads(config.read_text())
        self.assertNotIn('--skills-config', engine['command'])
        (work/'mode').write_text('shared')
        task = self.task(engine, work, 'wheel-cc')
        result = work/'engine-result.json'
        ran = subprocess.run(engine['command'], cwd=self.base, env=self.environment(task, result, work),
                             capture_output=True, text=True, timeout=15)
        self.assertEqual(ran.returncode, 0, ran.stderr)
        self.assertEqual(json.loads(result.read_text())['status'], 'completed')
        self.assertTrue((work/'.engine/frozen/skills/rsi-agent/SKILL.md').is_file())
        assert_two_skill_context(self, work/'.engine/frozen')

    def test_optional_dsh_wheel_runs_without_checkout_config(self):
        work = self.base/'dsh-work'; work.mkdir()
        fake = self.base/'fake-dsh.py'; fake.write_text(DSH_FIXTURE)
        config = self.base/'dsh-engine.json'
        generated = subprocess.run([str(self.python), '-I', '-m', 'rsi_agent.dsh_bridge',
                                    '--write-engine-config', str(config),
                                    '--dsh-command', json.dumps([str(self.python), str(fake)])],
                                   cwd=self.base, capture_output=True, text=True, timeout=10)
        self.assertEqual(generated.returncode, 0, generated.stderr)
        engine = json.loads(config.read_text())
        self.assertNotIn('--skills-config', engine['command'])
        task = self.task(engine, work, 'wheel-dsh')
        result = work/'engine-result.json'
        ran = subprocess.run(engine['command'], cwd=self.base, env=self.environment(task, result, work),
                             capture_output=True, text=True, timeout=15)
        self.assertEqual(ran.returncode, 0, ran.stderr)
        self.assertEqual(json.loads(result.read_text())['status'], 'completed')
        self.assertTrue((work/'.engine/frozen/library/.rsi-runtime.py').is_file())
        assert_two_skill_context(self, work/'.engine/frozen')

    def test_explicit_missing_config_is_reported_instead_of_using_default_library(self):
        result = subprocess.run([str(self.python), '-I', '-m', 'rsi_agent.bridge', '--skills-config',
                                 str(self.base/'missing.json'), '--write-engine-config', str(self.base/'bad.json')],
                                cwd=self.base, capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.base/'bad.json').exists())

    def test_split_cli_modules_load_from_installed_wheel(self):
        for module in ('rsi_agent.director', 'rsi_agent.u_sys'):
            with self.subTest(module=module):
                result = subprocess.run(
                    [str(self.python), '-I', '-m', module, '--help'],
                    cwd=self.base, capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('usage:', result.stdout)

    def test_pi_wheel_runs_without_checkout_config(self):
        work = self.base / 'pi-work'; work.mkdir()
        fake = self.base / 'fake-pi.py'; fake.write_text(PI_FIXTURE)
        config = self.base / 'pi-engine.json'
        generated = subprocess.run([str(self.python), '-I', '-m', 'rsi_agent.pi_bridge',
            '--write-engine-config', str(config), '--pi-command', json.dumps([str(self.python), str(fake)])],
            cwd=self.base, capture_output=True, text=True, timeout=10)
        self.assertEqual(generated.returncode, 0, generated.stderr)
        engine = json.loads(config.read_text())
        task = self.task(engine, work, 'wheel-pi')
        result = work / 'engine-result.json'
        ran = subprocess.run(engine['command'], cwd=self.base, env=self.environment(task, result, work),
                             capture_output=True, text=True, timeout=15)
        self.assertEqual(ran.returncode, 0, ran.stderr)
        self.assertEqual(json.loads(result.read_text())['status'], 'completed')
        assert_two_skill_context(self, work / '.engine/frozen')
        self.assertTrue((self.python.parent / 'rsi-agent-pi').is_file())

    def task(self, engine, work, run_id):
        payload = {
            'engine_protocol_version': 1, 'run_id': run_id, 'commit_id': 'synthetic-wheel-test',
            'strategy_version': engine['strategy_version'], 'kaggle_url': 'synthetic-only',
            'model': {'name': 'synthetic-model', 'base_url': 'http://127.0.0.1:9',
                      'protocol': 'anthropic-messages', 'api_key_env': 'KAGGLE_AUTO_API_KEY'},
            'deadline_at': datetime.fromtimestamp(time.time()+60, timezone.utc).isoformat(),
            'budget': {'time_limit_seconds': 60}, 'task': {'fixture': True}}
        path = work/'TASK.json'; path.write_text(json.dumps(payload))
        return path

    @staticmethod
    def environment(task, result, work):
        return dict(os.environ, KAGGLE_AUTO_TASK=str(task), KAGGLE_AUTO_RESULT=str(result),
                    KAGGLE_AUTO_WORKSPACE=str(work), KAGGLE_AUTO_API_KEY='synthetic-run-key',
                    KAGGLE_AUTO_RESUME='0')
