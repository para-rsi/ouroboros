import json
import os
from pathlib import Path
import re
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from integrations.gen2_ops.isolated_env import (
    DEFAULT_CACHE, IsolatedEnv, _package_proxy, _run, _run_isolated, docker_group_diagnostic,
)


class IsolatedEnvTests(unittest.TestCase):
    wheel_name = "ops_fixture-1.2.0-py3-none-any.whl"

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "tasks"
        self.wheels = self.base / "wheelhouse"
        self.wheels.mkdir()

    def make_wheel(self, **extra):
        info = "ops_fixture-1.2.0.dist-info"
        with ZipFile(self.wheels / self.wheel_name, "w") as wheel:
            files = {
                "ops_fixture.py": "VERSION = '1.2.0'\n",
                f"{info}/METADATA": "Metadata-Version: 2.1\nName: ops-fixture\nVersion: 1.2.0\n",
                f"{info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
                **extra,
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
        self.assertEqual((interpreter.parents[1] / "pyvenv.cfg").stat().st_mode & 0o222, 0)
        self.assertEqual(interpreter.parents[1].stat().st_mode & 0o222, 0)
        self.assertRegex(receipt["environment_sha256"], re.compile(r"^[0-9a-f]{64}$"))
        run = subprocess.run([str(interpreter), "-I", "-B", "-c", "import ops_fixture; print(ops_fixture.VERSION)"],
                             capture_output=True, text=True, check=True)
        self.assertEqual(run.stdout.strip(), "1.2.0")
        (self.wheels / self.wheel_name).unlink()
        self.assertEqual(receipt, installer.freeze("task", ["ops-fixture==1.2.0"]))
        with self.assertRaises(PermissionError):
            installer.freeze("task")

    def test_offline_wheel_startup_and_receipt_revalidation_share_the_namespace_boundary(self):
        sentinel = self.base / "host-only"
        sentinel.write_text("synthetic")
        with socket.socket() as mock_server:
            mock_server.bind(("127.0.0.1", 0))
            mock_server.listen()
            port = mock_server.getsockname()[1]
            self.make_wheel(**{
                "ops_probe.pth": "import ops_probe\n",
                "ops_probe.py": f"""
import os
from pathlib import Path
import socket
import sys
import tempfile

try:
    assert not Path({str(sentinel)!r}).exists()
    for readable in (sys.base_prefix, sys.prefix, {str(self.wheels)!r}):
        assert os.statvfs(readable).f_flag & os.ST_RDONLY
    with tempfile.TemporaryFile() as scratch:
        scratch.write(b"fixture")
    with socket.socket() as client:
        client.settimeout(1)
        assert client.connect_ex(("127.0.0.1", {port})) != 0
except BaseException:
    os._exit(97)
if "check" in sys.argv:
    print("fixture startup checked")
""",
            })
            for mode in ("blind", "replay", "live"):
                with self.subTest(mode=mode):
                    installer = IsolatedEnv(self.root, mode=mode, wheelhouse=self.wheels,
                                            allowed_wheels=[self.wheel_name])
                    steps = []

                    def record(argv, env, deadline, step):
                        result = _run(argv, env, deadline, step)
                        steps.append((step, argv, result))
                        return result

                    with patch("integrations.gen2_ops.isolated_env._run", side_effect=record):
                        installed = installer.freeze(mode, ["ops-fixture"])
                        self.assertEqual(installed, installer.freeze(mode, ["ops-fixture"]))
                    self.assertEqual([step for step, _, _ in steps],
                                     ["venv creation", "package install", "dependency check", "inventory", "inventory"])
                    self.assertIn("fixture startup checked", steps[2][2])
                    for _, argv, _ in steps:
                        self.assertEqual(argv[0], "/usr/bin/unshare")
                        self.assertIn("--net", argv)
                    self.assertIn("--no-index", steps[1][1])
                    self.assertIn("--no-deps", steps[1][1])
            self.assertEqual(sentinel.read_text(), "synthetic")

    def test_namespace_setup_failure_has_no_unisolated_fallback(self):
        installer = IsolatedEnv(self.root, mode="blind")
        with patch("integrations.gen2_ops.isolated_env._run", side_effect=RuntimeError("unavailable")) as run:
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                installer.freeze("task")
        run.assert_called_once()
        self.assertFalse((self.root / "task" / "ENV_RECEIPT.json").exists())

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
        self.assertIn("--net", install_args)
        self.assertIn("--only-binary=:all:", install_args)
        self.assertFalse(any(value.startswith("--no-binary") for value in install_args))
        self.assertTrue(all(call.args[0][0] == "/usr/bin/unshare" for call in run.call_args_list))
        self.assertEqual(install_env["PIP_CONFIG_FILE"], os.devnull)
        self.assertNotIn("HTTPS_PROXY", install_env)
        self.assertNotIn(fixture_only, str(run.call_args_list))
        self.assertEqual(receipt["packages"], {"demo": "1.0"})
        self.assertEqual(DEFAULT_CACHE, Path("/mnt/zt/local/pip-cache"))

    def test_only_explicit_source_packages_are_allowed(self):
        installer = IsolatedEnv(self.root, mode="live", cache_dir=self.base / "cache",
                                index_url="https://example.test/simple", allowed_sdists=("Source.Pkg",))
        with patch("integrations.gen2_ops.isolated_env._run", return_value="[]") as run:
            receipt = installer.freeze("task", ["source-pkg", "wheel-pkg"], network=True)
        install_args = run.call_args_list[1].args[0]
        self.assertIn("--only-binary=:all:", install_args)
        self.assertIn("--no-binary=source-pkg", install_args)
        self.assertIn("--no-build-isolation", install_args)
        self.assertEqual(receipt["install"]["allowed_sdists"], ["source-pkg"])

    def test_live_namespace_can_reach_only_approved_proxy_destination(self):
        requests = []

        class Upstream(socketserver.StreamRequestHandler):
            def handle(self):
                requests.append(self.rfile.readline().strip())
                while self.rfile.readline().strip():
                    pass
                self.wfile.write(b'HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n')

        home, cache, sentinel = self.base / "private", self.base / "cache", self.base / "host-only"
        venv = home / "venv"
        venv.mkdir(parents=True)
        cache.mkdir()
        sentinel.touch()
        with socketserver.TCPServer(("127.0.0.1", 0), Upstream) as proxy:
            port = proxy.server_address[1]
            worker = threading.Thread(target=proxy.serve_forever, daemon=True)
            worker.start()
            try:
                with _package_proxy(f"http://127.0.0.1:{port}", "https://example.test/simple", 4) as relay:
                    code = f"""
import http.client, os, socket
from pathlib import Path
from urllib.parse import urlsplit
assert not Path({str(sentinel)!r}).exists()
assert not Path({str(home / 'private-receipt.json')!r}).is_file()
assert os.getenv('HOME') == '/tmp'
proxy = urlsplit(os.environ['HTTPS_PROXY'])
for target, status in [('example.test:443', 200), ('other.test:443', 403)]:
    conn = http.client.HTTPConnection(proxy.hostname, proxy.port, timeout=2)
    conn.request('CONNECT', target)
    assert conn.getresponse().status == status
    conn.close()
with socket.socket() as client:
    assert client.connect_ex(('127.0.0.1', {port})) != 0
Path({str(cache / 'download')!r}).touch()
Path({str(venv / 'installed')!r}).touch()
"""
                    (home / 'private-receipt.json').touch()
                    _run_isolated([str(Path(sys._base_executable).resolve()), "-I", "-S", "-c", code],
                                  {"HOME": str(home), "PATH": "/usr/bin:/bin"}, time.monotonic() + 12,
                                  "local proxy probe", venv=venv, wheelhouse=None, readonly=False,
                                  cache=cache, proxy=relay)
            finally:
                proxy.shutdown()
                worker.join()
        self.assertEqual(requests, [b'CONNECT example.test:443 HTTP/1.1'])
        self.assertTrue((cache / "download").exists() and (venv / "installed").exists())

    def test_timeout_removes_unfrozen_venv_for_retry(self):
        installer = IsolatedEnv(self.root, mode="replay")

        def interrupted(*args, **kwargs):
            (self.root / "task" / "venv" / "partial").touch()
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
