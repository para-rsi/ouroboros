import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from integrations.gen2_ops.isolated_env import DEFAULT_CACHE, IsolatedEnv, docker_group_diagnostic


class IsolatedEnvTests(unittest.TestCase):
    wheel_name = "ops_fixture-1.2.0-py3-none-any.whl"

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "tasks"
        self.wheels = self.base / "wheelhouse"
        self.wheels.mkdir()

    def make_wheel(self):
        info = "ops_fixture-1.2.0.dist-info"
        with ZipFile(self.wheels / self.wheel_name, "w") as wheel:
            files = {
                "ops_fixture.py": "VERSION = '1.2.0'\n",
                f"{info}/METADATA": "Metadata-Version: 2.1\nName: ops-fixture\nVersion: 1.2.0\n",
                f"{info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
            }
            for name, body in files.items():
                wheel.writestr(name, body)
            wheel.writestr(f"{info}/RECORD", "".join(f"{name},,\n" for name in (*files, f"{info}/RECORD")))

    def test_blind_and_replay_deny_network_before_creating_anything(self):
        for mode in ("blind", "replay"):
            with self.subTest(mode=mode), patch("integrations.gen2_ops.isolated_env._run") as run:
                with self.assertRaises(PermissionError):
                    IsolatedEnv(self.root, mode=mode).freeze("task", ["numpy"], network=True)
                run.assert_not_called()
        self.assertFalse(self.root.exists())

    def test_real_offline_wheel_freezes_task_local_venv(self):
        self.make_wheel()
        installer = IsolatedEnv(self.root, mode="blind", wheelhouse=self.wheels,
                                allowed_wheels=[self.wheel_name])
        receipt = installer.freeze("task", ["Ops.Fixture==1.2.0"])
        interpreter = Path(receipt["python"])
        self.assertTrue(interpreter.is_relative_to(self.root / "task"))
        self.assertEqual(receipt["packages"]["ops-fixture"], "1.2.0")
        self.assertRegex(receipt["environment_sha256"], re.compile(r"^[0-9a-f]{64}$"))
        run = subprocess.run([str(interpreter), "-I", "-B", "-c", "import ops_fixture; print(ops_fixture.VERSION)"],
                             capture_output=True, text=True, check=True)
        self.assertEqual(run.stdout.strip(), "1.2.0")
        (self.wheels / self.wheel_name).unlink()
        self.assertEqual(receipt, installer.freeze("task", ["ops-fixture==1.2.0"]))
        with self.assertRaises(PermissionError):
            installer.freeze("task")

    def test_offline_wheels_require_matching_host_allowlist(self):
        self.make_wheel()
        with self.assertRaises(PermissionError):
            IsolatedEnv(self.root, mode="replay", wheelhouse=self.wheels).freeze("task", ["ops-fixture"])
        with self.assertRaises(ValueError):
            IsolatedEnv(self.root, mode="blind", wheelhouse=self.wheels,
                        allowed_wheels=["../fixture.whl"]).freeze("task", ["ops-fixture"])
        self.assertFalse(self.root.exists())

    def test_dependency_arguments_cannot_inject_pip_flags_or_urls(self):
        installer = IsolatedEnv(self.root, mode="live", index_url="https://example.test/simple")
        for invalid in ("--extra-index-url", "name @ https://example.test/pkg.whl", "./pkg.whl",
                        "name[extra]", "name; requires_python", "name>=1"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                installer.freeze("task", [invalid], network=True)
        self.assertFalse(self.root.exists())

    def test_live_install_uses_explicit_index_proxy_cache_and_minimal_environment(self):
        installer = IsolatedEnv(self.root, mode="live", cache_dir=self.base / "cache",
                                index_url="https://example.test/simple", proxy_url="http://localhost:8123")
        fixture_only = "synthetic-environment-value"
        with patch.dict(os.environ, {"KAGGLE_KEY": fixture_only, "PIP_EXTRA_INDEX_URL": fixture_only}), \
                patch("integrations.gen2_ops.isolated_env._run") as run:
            run.return_value = json.dumps([{"name": "demo", "version": "1.0"}])
            receipt = installer.freeze("task", ["demo==1.0"], network=True)
        install_args, install_env, _, _ = run.call_args_list[1].args
        self.assertIn("https://example.test/simple", install_args)
        self.assertIn(str(self.base / "cache"), install_args)
        self.assertIn("--no-deps", install_args)
        self.assertEqual(install_env["PIP_CONFIG_FILE"], os.devnull)
        self.assertEqual(install_env["HTTPS_PROXY"], "http://localhost:8123")
        self.assertNotIn(fixture_only, str(run.call_args_list))
        self.assertEqual(receipt["packages"], {"demo": "1.0"})
        self.assertEqual(DEFAULT_CACHE, Path("/mnt/zt/local/pip-cache"))

    def test_timeout_removes_unfrozen_venv_for_retry(self):
        installer = IsolatedEnv(self.root, mode="replay")

        def interrupted(*args, **kwargs):
            (self.root / "task" / "venv").mkdir()
            raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

        with patch("integrations.gen2_ops.isolated_env.subprocess.run", side_effect=interrupted):
            with self.assertRaises(TimeoutError):
                installer.freeze("task")
        self.assertFalse((self.root / "task" / "venv").exists())
        self.assertFalse((self.root / "task" / "ENV_RECEIPT.json").exists())

    def test_docker_diagnostic_handles_missing_socket_without_daemon_calls(self):
        result = docker_group_diagnostic(self.base / "missing.sock")
        self.assertFalse(result["socket_exists"])
        self.assertFalse(result["socket_read_write"])
        self.assertIsInstance(result["configured_member"], bool)
