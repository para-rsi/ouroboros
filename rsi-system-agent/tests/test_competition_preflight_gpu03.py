"""Regression tests for gpu03 mount preflight, fail-closed guards, and online probes."""
from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


WORKTREE_ROOT = Path(__file__).resolve().parents[1]
PREFLIGHT_PATH = WORKTREE_ROOT / "scripts" / "competition_preflight.py"


def _load_preflight_module():
    spec = importlib.util.spec_from_file_location("competition_preflight_gpu03_test", PREFLIGHT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_runtime_template(root: Path) -> Path:
    tmpl = root / "tmpl"
    (tmpl / "python" / "bin").mkdir(parents=True, exist_ok=True)
    py_bin = tmpl / "python" / "bin" / "python3.12"
    py_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(py_bin, 0o755)
    (tmpl / "gpu52_job.py").write_text("pass\n", encoding="utf-8")
    (tmpl / "namespace.py").write_text("pass\n", encoding="utf-8")
    return tmpl


def _write_policy(root: Path, label: str, host: str, base: Path) -> Path:
    pol = root / f"GPU_POOL_POLICY_{label}.json"
    pol.write_text(
        json.dumps({"hosts": {label: {"enabled": True, "host": host, "base": str(base), "indices": None}}}),
        encoding="utf-8",
    )
    return pol


def _mount_sources(mounts: list) -> list[str]:
    return [str(m.get("source") or "") if isinstance(m, dict) else str(m) for m in mounts]


class CompetitionPreflightGpu03Tests(unittest.TestCase):
    def setUp(self):
        self.cp = _load_preflight_module()
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.tmpl = _make_runtime_template(self.root)
        self.fake_host_src = self.root / "no-host-src"

    def test_gpu03_uses_gpu03_base_mounts_and_gpu52_keeps_gpu52_base_mounts(self):
        # gpu03 by label
        run03 = self.root / "run-gpu03"
        base03 = run03 / "gpu-runtime"
        pol03 = _write_policy(self.root, "gpu03", "zengzhitao@172.28.4.3", base03)
        res03 = self.cp._ensure_gpu_runtime_and_probe(
            run03, str(pol03), [], self.tmpl, offline_dry_run=True, host_source=self.fake_host_src
        )
        mounts03 = json.loads((base03 / "mounts.json").read_text(encoding="utf-8"))
        self.assertEqual(mounts03, self.cp.DEFAULT_GPU03_BASE_MOUNTS)
        srcs03 = _mount_sources(mounts03)
        self.assertTrue(any("enveda-gpu03-python" in s for s in srcs03))
        self.assertTrue(any("enveda-extra-site" in s for s in srcs03))
        self.assertTrue(any("rsi-shared-hf-cache" in s for s in srcs03))
        self.assertFalse(any("/mnt/disk0" in s for s in srcs03))
        self.assertFalse(any("enveda-gpu52-python" in s for s in srcs03))
        self.assertFalse(res03["ok"])

        # custom label targeting gpu03 IP also selects DEFAULT_GPU03_BASE_MOUNTS
        run03_ip = self.root / "run-gpu03-ip"
        base03_ip = run03_ip / "gpu-runtime"
        pol03_ip = _write_policy(self.root, "custom-node", "zengzhitao@172.28.4.3", base03_ip)
        self.cp._ensure_gpu_runtime_and_probe(
            run03_ip, str(pol03_ip), [], self.tmpl, offline_dry_run=True, host_source=self.fake_host_src
        )
        self.assertEqual(
            json.loads((base03_ip / "mounts.json").read_text(encoding="utf-8")),
            self.cp.DEFAULT_GPU03_BASE_MOUNTS,
        )

        # gpu52 keeps DEFAULT_GPU52_BASE_MOUNTS
        run52 = self.root / "run-gpu52"
        base52 = run52 / "gpu-runtime"
        pol52 = _write_policy(self.root, "gpu52", "zengzhitao@172.28.4.52", base52)
        self.cp._ensure_gpu_runtime_and_probe(
            run52, str(pol52), [], self.tmpl, offline_dry_run=True, host_source=self.fake_host_src
        )
        mounts52 = json.loads((base52 / "mounts.json").read_text(encoding="utf-8"))
        self.assertEqual(mounts52, self.cp.DEFAULT_GPU52_BASE_MOUNTS)
        self.assertTrue(any("enveda-gpu52-python" in s for s in _mount_sources(mounts52)))

    def test_gpu03_rejects_cross_host_gpu52_mounts_fail_closed(self):
        cases = [
            ("readonly_disk0", ["/mnt/disk0/zzt/rsi-lab/enveda-py311-local"], None),
            ("readonly_disk0_root", ["/mnt/disk0"], None),
            ("readonly_gpu52_py", ["/mnt/disk3/foo/enveda-gpu52-python"], None),
            ("existing_disk0", [], ["/mnt/disk0/zzt/fasth3-omni-ab-20261021/env"]),
            (
                "existing_gpu52_py",
                [],
                [{"source": "/mnt/disk3/enveda-gpu52-python", "target": "/opt/rsi/python"}],
            ),
        ]
        for name, ro_paths, existing_mounts in cases:
            for offline in (True, False):
                with self.subTest(case=name, offline=offline):
                    run_root = self.root / f"bad-{name}-{offline}"
                    base = run_root / "gpu-runtime"
                    pol = _write_policy(self.root, f"gpu03_{name}_{offline}", "zengzhitao@172.28.4.3", base)
                    if existing_mounts is not None:
                        base.mkdir(parents=True, exist_ok=True)
                        (base / "mounts.json").write_text(json.dumps(existing_mounts), encoding="utf-8")
                    with patch.object(subprocess, "run") as mock_run:
                        with self.assertRaisesRegex(RuntimeError, "Cross-host GPU52 mount forbidden"):
                            self.cp._ensure_gpu_runtime_and_probe(
                                run_root,
                                str(pol),
                                ro_paths,
                                self.tmpl,
                                offline_dry_run=offline,
                                host_source=self.fake_host_src,
                            )
                        mock_run.assert_not_called()
                    if existing_mounts is None:
                        self.assertFalse((base / "mounts.json").exists())

    def test_online_probe_reports_permission_denied_instead_of_missing(self):
        run_root = self.root / "run-perm"
        base = run_root / "gpu-runtime"
        base.mkdir(parents=True, exist_ok=True)
        locked_dir = self.root / "locked_root"
        locked_dir.mkdir()
        secret_child = locked_dir / "nested"
        secret_child.mkdir()
        os.chmod(locked_dir, 0o000)
        self.addCleanup(lambda: os.chmod(locked_dir, 0o700))

        (base / "mounts.json").write_text(json.dumps([str(secret_child)]), encoding="utf-8")
        pol = _write_policy(self.root, "gpu03", "zengzhitao@172.28.4.3", base)

        real_run = subprocess.run
        captured_probe_output = {}

        def _exec_probe_locally(cmd, **kwargs):
            remote_cmd = cmd[-1]
            tokens = shlex.split(remote_cmd)
            c_idx = tokens.index("-c")
            script = tokens[c_idx + 1]
            ast.parse(script)
            mounts_arg = tokens[c_idx + 2]
            proc = real_run([sys.executable, "-c", script, mounts_arg], capture_output=True, text=True)
            captured_probe_output["stdout"] = proc.stdout
            return subprocess.CompletedProcess(cmd, proc.returncode, stdout=proc.stdout, stderr=proc.stderr)

        with patch.object(subprocess, "run", side_effect=_exec_probe_locally):
            with self.assertRaisesRegex(RuntimeError, "permission_denied"):
                self.cp._ensure_gpu_runtime_and_probe(
                    run_root, str(pol), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src
                )
        parsed = json.loads(captured_probe_output["stdout"].strip().splitlines()[-1])
        self.assertEqual(parsed["permission_denied"], [str(secret_child)])
        self.assertEqual(parsed["missing"], [])

    def test_online_probe_reports_non_executable_py_target_and_missing_imports(self):
        # 1) Non-executable /opt/rsi/python triggers permission_denied
        run_noexec = self.root / "run-noexec"
        base_noexec = run_noexec / "gpu-runtime"
        base_noexec.mkdir(parents=True, exist_ok=True)
        non_exec = self.root / "non-exec-py.sh"
        non_exec.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        os.chmod(non_exec, 0o644)
        (base_noexec / "mounts.json").write_text(
            json.dumps([{"source": str(non_exec), "target": "/opt/rsi/python"}]),
            encoding="utf-8",
        )
        pol_noexec = _write_policy(self.root, "gpu03_noexec", "zengzhitao@172.28.4.3", base_noexec)
        real_run = subprocess.run

        def _run_probe_only(cmd, **kwargs):
            tokens = shlex.split(cmd[-1])
            c_idx = tokens.index("-c")
            proc = real_run([sys.executable, "-c", tokens[c_idx + 1], tokens[c_idx + 2]], capture_output=True, text=True)
            return subprocess.CompletedProcess(cmd, proc.returncode, stdout=proc.stdout, stderr=proc.stderr)

        with patch.object(subprocess, "run", side_effect=_run_probe_only):
            with self.assertRaisesRegex(RuntimeError, "permission_denied"):
                self.cp._ensure_gpu_runtime_and_probe(
                    run_noexec, str(pol_noexec), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src
                )

        # 2) Real python missing required module triggers missing required imports error
        run_miss = self.root / "run-miss-imp"
        base_miss = run_miss / "gpu-runtime"
        base_miss.mkdir(parents=True, exist_ok=True)
        py_wrap = self.root / "real-py-miss.sh"
        py_wrap.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} \"$@\"\n", encoding="utf-8")
        os.chmod(py_wrap, 0o755)
        (base_miss / "mounts.json").write_text(
            json.dumps([{"source": str(py_wrap), "target": "/opt/rsi/python"}]),
            encoding="utf-8",
        )
        pol_miss = _write_policy(self.root, "gpu03_miss", "zengzhitao@172.28.4.3", base_miss)
        step = {"n": 0}

        def _run_both_locally(cmd, **kwargs):
            step["n"] += 1
            tokens = shlex.split(cmd[-1])
            c_idx = tokens.index("-c")
            if step["n"] == 1:
                proc = real_run([sys.executable, "-c", tokens[c_idx + 1], tokens[c_idx + 2]], capture_output=True, text=True)
            else:
                proc = real_run([tokens[0], "-c", tokens[c_idx + 1], *tokens[c_idx + 2 :]], capture_output=True, text=True)
            return subprocess.CompletedProcess(cmd, proc.returncode, stdout=proc.stdout, stderr=proc.stderr)

        with patch.object(subprocess, "run", side_effect=_run_both_locally):
            with self.assertRaisesRegex(RuntimeError, "missing required imports"):
                self.cp._ensure_gpu_runtime_and_probe(
                    run_miss,
                    str(pol_miss),
                    [],
                    self.tmpl,
                    offline_dry_run=False,
                    host_source=self.fake_host_src,
                    probe_imports=["definitely_nonexistent_pkg_xyz_2026"],
                )

    def test_online_probe_runs_real_import_check_and_blocks_broken_wrappers(self):
        for name, script_body, err_pat in [
            ("exit_1_wrapper", "#!/bin/sh\necho 'PermissionError: /mnt/disk0' >&2\nexit 1\n", "import probe failed"),
            ("empty_exit_0_wrapper", "#!/bin/sh\nexit 0\n", "empty import probe output"),
        ]:
            with self.subTest(wrapper=name):
                run_root = self.root / f"run-{name}"
                base = run_root / "gpu-runtime"
                base.mkdir(parents=True, exist_ok=True)
                wrapper = self.root / f"{name}.sh"
                wrapper.write_text(script_body, encoding="utf-8")
                os.chmod(wrapper, 0o755)
                (base / "mounts.json").write_text(
                    json.dumps([{"source": str(wrapper), "target": "/opt/rsi/python"}]),
                    encoding="utf-8",
                )
                pol = _write_policy(self.root, "gpu03", "zengzhitao@172.28.4.3", base)
                real_run = subprocess.run
                call_idx = {"n": 0}
                seen_mods = []

                def _exec_locally(cmd, **kwargs):
                    call_idx["n"] += 1
                    remote_cmd = cmd[-1]
                    tokens = shlex.split(remote_cmd)
                    c_idx = tokens.index("-c")
                    script = tokens[c_idx + 1]
                    ast.parse(script)
                    if call_idx["n"] == 1:
                        proc = real_run(
                            [sys.executable, "-c", script, tokens[c_idx + 2]],
                            capture_output=True,
                            text=True,
                        )
                    else:
                        exe = tokens[0]
                        mods = tokens[c_idx + 2 :]
                        seen_mods.extend(mods)
                        proc = real_run([exe, "-c", script, *mods], capture_output=True, text=True)
                    return subprocess.CompletedProcess(cmd, proc.returncode, stdout=proc.stdout, stderr=proc.stderr)

                with patch.object(subprocess, "run", side_effect=_exec_locally):
                    with self.assertRaisesRegex(RuntimeError, err_pat):
                        # Note: probe_imports=None must STILL run default 'torch' import probe on py_target!
                        self.cp._ensure_gpu_runtime_and_probe(
                            run_root,
                            str(pol),
                            [],
                            self.tmpl,
                            offline_dry_run=False,
                            host_source=self.fake_host_src,
                        )
                self.assertEqual(call_idx["n"], 2)
                self.assertEqual(seen_mods, ["torch"])

    def test_online_probe_merges_default_torch_with_custom_probe_imports(self):
        run_root = self.root / "run-imports"
        base = run_root / "gpu-runtime"
        base.mkdir(parents=True, exist_ok=True)
        py_wrap = self.root / "real-py-wrap.sh"
        py_wrap.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} \"$@\"\n", encoding="utf-8")
        os.chmod(py_wrap, 0o755)
        (base / "mounts.json").write_text(
            json.dumps([{"source": str(py_wrap), "target": "/opt/rsi/python"}]),
            encoding="utf-8",
        )
        pol = _write_policy(self.root, "gpu03", "zengzhitao@172.28.4.3", base)

        real_run = subprocess.run
        seen_imp_mods = []

        def _fake_ssh(cmd, **kwargs):
            tokens = shlex.split(cmd[-1])
            c_idx = tokens.index("-c")
            script = tokens[c_idx + 1]
            ast.parse(script)
            if not seen_imp_mods and "mounts.json" in cmd[-1]:
                proc = real_run([sys.executable, "-c", script, tokens[c_idx + 2]], capture_output=True, text=True)
                return subprocess.CompletedProcess(cmd, proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
            seen_imp_mods.extend(tokens[c_idx + 2 :])
            return subprocess.CompletedProcess(cmd, 0, stdout="[]\n", stderr="")

        with patch.object(subprocess, "run", side_effect=_fake_ssh):
            res = self.cp._ensure_gpu_runtime_and_probe(
                run_root,
                str(pol),
                [],
                self.tmpl,
                offline_dry_run=False,
                host_source=self.fake_host_src,
                probe_imports=["rdkit,lightgbm", "torch"],
            )
        self.assertEqual(seen_imp_mods, ["torch", "rdkit", "lightgbm"])
        self.assertTrue(res["ok"])
        self.assertTrue(res["preflight_ok"])
        self.assertTrue(res["hosts"]["gpu03"]["ok"])
        self.assertTrue(res["hosts"]["gpu03"]["preflight_ok"])
        self.assertEqual(res["hosts"]["gpu03"]["ssh_probe"], "pass")
        self.assertEqual(res["hosts"]["gpu03"]["probed_imports"], ["torch", "rdkit", "lightgbm"])

    def test_offline_dry_run_cannot_grant_launch_green_light_for_remote_gpu_hosts(self):
        for label, host in [("gpu03", "zengzhitao@172.28.4.3"), ("gpu52", "zengzhitao@172.28.4.52")]:
            with self.subTest(label=label):
                run_root = self.root / f"offline-{label}"
                base = run_root / "gpu-runtime"
                pol = _write_policy(self.root, label, host, base)
                with patch.object(subprocess, "run") as mock_run:
                    res = self.cp._ensure_gpu_runtime_and_probe(
                        run_root,
                        str(pol),
                        [],
                        self.tmpl,
                        offline_dry_run=True,
                        host_source=self.fake_host_src,
                    )
                mock_run.assert_not_called()
                self.assertFalse(res["ok"])
                self.assertFalse(res["preflight_ok"])
                self.assertEqual(res["reason"], "offline_dry_run_blocked")
                host_res = res["hosts"][label]
                self.assertFalse(host_res["ok"])
                self.assertFalse(host_res["preflight_ok"])
                self.assertEqual(host_res["ssh_probe"], "offline_dry_run_blocked")


if __name__ == "__main__":
    unittest.main()
