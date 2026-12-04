"""Phase 2 Step 2.2 unit tests for RSI_LOCAL_ROOT, secrets priority, host/ssh alignment, multi-host base, mountinfo, and codex namespace."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
PREFLIGHT_PATH = WORKTREE_ROOT / "scripts" / "competition_preflight.py"
LAUNCHER_PATH = WORKTREE_ROOT / "scripts" / "launch_competition_rsi.py"
CODEX_NS_PATH = WORKTREE_ROOT / "integrations" / "codex" / "namespace.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_template(root: Path) -> Path:
    tmpl = root / "tmpl"
    (tmpl / "python" / "bin").mkdir(parents=True, exist_ok=True)
    py = tmpl / "python" / "bin" / "python3.12"
    py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(py, 0o755)
    (tmpl / "gpu52_job.py").write_text("pass\n", encoding="utf-8")
    (tmpl / "namespace.py").write_text("pass\n", encoding="utf-8")
    return tmpl


def _make_fake_wrapper(path: Path, site_dir: Path) -> Path:
    site_dir.mkdir(parents=True, exist_ok=True)
    (site_dir / "torch.py").write_text("OK = True\n", encoding="utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"#!/bin/sh\nexport PYTHONPATH={shlex.quote(str(site_dir))}\"${{PYTHONPATH:+:$PYTHONPATH}}\"\nexec {shlex.quote(sys.executable)} \"$@\"\n",
        encoding="utf-8",
    )
    os.chmod(path, 0o755)
    return path


def _local_ssh_runner(env_override: dict | None = None, captured_cmds: list | None = None):
    real_run = subprocess.run

    def _exec(cmd, **kwargs):
        remote_cmd = cmd[-1]
        if captured_cmds is not None:
            captured_cmds.append((cmd, remote_cmd))
        tokens = shlex.split(remote_cmd)
        c_idx = tokens.index("-c")
        script = tokens[c_idx + 1]
        args = tokens[c_idx + 2 :]
        if "py_compile" in tokens or tokens[0].endswith("python3"):
            proc = real_run([sys.executable, "-c", script, *args], capture_output=True, text=True, env=env_override)
        else:
            proc = real_run([tokens[0], "-c", script, *args], capture_output=True, text=True, env=env_override)
        return subprocess.CompletedProcess(cmd, proc.returncode, stdout=proc.stdout, stderr=proc.stderr)

    return _exec


class P2LocalRuntimeAndSecretsTests(unittest.TestCase):
    def setUp(self):
        self.cp = _load("cp_p2_test", PREFLIGHT_PATH)
        self.launcher = _load("launcher_p2_test", LAUNCHER_PATH)
        self.codex_ns = _load("codex_ns_p2_test", CODEX_NS_PATH)
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.tmpl = _make_template(self.root)
        self.fake_host = self.root / "no-host"

    def test_rsi_local_root_auto_prefers_new_runtime_and_falls_back_cleanly(self):
        # 1) Custom RSI_LOCAL_ROOT exists with executable ml-py311-python -> auto selects local runtime!
        local_root = self.root / "zt_local"
        wrap = _make_fake_wrapper(local_root / "runtimes/bin/ml-py311-python", self.root / "site_ml")
        mounts = self.cp.build_local_runtime_mounts(local_root)
        self.assertEqual(mounts[0], str(local_root / "runtimes"))
        self.assertEqual(mounts[1], {"source": str(wrap), "target": "/opt/rsi/python"})
        self.assertFalse(any("math-d-20261114" in str(m) or "fasth3-omni-ab" in str(m) for m in self.cp.DEFAULT_GPU52_BASE_MOUNTS))

        run_auto_ok = self.root / "run-auto-local"
        pol = self.root / "pol_52.json"
        pol.write_text(json.dumps({"hosts": {"gpu52": {"enabled": True, "ssh": "zengzhitao@172.28.4.52", "base": str(run_auto_ok / "gpu-runtime")}}}), encoding="utf-8")
        with patch.dict(os.environ, {"RSI_LOCAL_ROOT": str(local_root)}), \
             patch.object(subprocess, "run", side_effect=_local_ssh_runner()):
            res = self.cp._ensure_gpu_runtime_and_probe(run_auto_ok, str(pol), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host)
        self.assertTrue(res["ok"])
        self.assertEqual(res["hosts"]["gpu52"]["selected_runtime"], "local")
        saved_mounts = json.loads((run_auto_ok / "gpu-runtime/mounts.json").read_text(encoding="utf-8"))
        self.assertEqual(saved_mounts[0], str(local_root / "runtimes"))

        # 2) Missing RSI_LOCAL_ROOT/runtimes -> auto falls back cleanly to legacy mounts!
        absent_local_root = self.root / "absent_local"
        legacy_wrap = _make_fake_wrapper(self.root / "legacy_wrap.sh", self.root / "site_leg")
        legacy_dep = self.root / "legacy_dep"
        legacy_dep.mkdir()
        run_auto_leg = self.root / "run-auto-legacy"
        pol_leg = self.root / "pol_leg.json"
        pol_leg.write_text(json.dumps({"hosts": {"gpu52": {"enabled": True, "ssh": "zengzhitao@172.28.4.52", "base": str(run_auto_leg / "gpu-runtime")}}}), encoding="utf-8")
        fake_legacy = [str(legacy_dep), {"source": str(legacy_wrap), "target": "/opt/rsi/python"}]
        with patch.dict(os.environ, {"RSI_LOCAL_ROOT": str(absent_local_root)}), \
             patch.object(self.cp, "LEGACY_GPU52_BASE_MOUNTS", fake_legacy), \
             patch.object(subprocess, "run", side_effect=_local_ssh_runner()):
            res_leg = self.cp._ensure_gpu_runtime_and_probe(run_auto_leg, str(pol_leg), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host)
        self.assertTrue(res_leg["ok"])
        self.assertEqual(res_leg["hosts"]["gpu52"]["selected_runtime"], "legacy")
        saved_leg = json.loads((run_auto_leg / "gpu-runtime/mounts.json").read_text(encoding="utf-8"))
        self.assertEqual(saved_leg, fake_legacy)

        # 3) Explicit runtime_preset='local' fails closed when absent
        run_req_local = self.root / "run-req-local"
        pol_req = self.root / "pol_req.json"
        pol_req.write_text(json.dumps({"hosts": {"gpu52": {"enabled": True, "ssh": "zengzhitao@172.28.4.52", "base": str(run_req_local / "gpu-runtime")}}}), encoding="utf-8")
        with patch.dict(os.environ, {"RSI_LOCAL_ROOT": str(absent_local_root)}), \
             patch.object(subprocess, "run", side_effect=_local_ssh_runner()):
            with self.assertRaisesRegex(RuntimeError, "required mounts missing"):
                self.cp._ensure_gpu_runtime_and_probe(
                    run_req_local, str(pol_req), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host, runtime_preset="local"
                )

    def test_mountinfo_octal_decode_and_fail_closed_anchor_validation(self):
        self.assertEqual(self.cp.unescape_mountinfo(r"/mnt/a\040b\134040c"), r"/mnt/a b\040c")
        mi_text = "\n".join([
            "25 1 259:1 / / rw,relatime - ext4 /dev/nvme0 rw",
            "110 25 0:42 / /mnt/disk3/zengzhitao rw,noatime - nfs4 172.28.4.16:/mnt/disk3/zengzhitao rw",
            "111 25 0:43 / /mnt/zt/disk4 rw,noatime - nfs4 172.28.4.16:/mnt/disk4/zengzhitao rw",
            "112 25 259:2 /local /mnt/zt/local rw,relatime - ext4 /dev/nvme1 rw",
            "113 25 0:50 / /mnt/autofs_mnt rw,relatime - autofs systemd-1 rw",
        ]) + "\n"
        entries = self.cp.parse_mountinfo(mi_text)
        self.assertEqual(self.cp.validate_mount_anchor("/mnt/disk3/zengzhitao/x", expect_kind="remote_nfs", entries=entries, check_access=False)["fs_type"], "nfs4")
        self.assertEqual(self.cp.validate_mount_anchor("/mnt/zt/local/runtimes", expect_kind="remote_local", entries=entries, check_access=False, expected_mountpoint="/mnt/zt/local")["mount_point"], "/mnt/zt/local")
        with self.assertRaisesRegex(RuntimeError, "NOT mounted"):
            self.cp.validate_mount_anchor("/mnt/disk0/empty", expect_kind="remote_local", entries=entries, check_access=False)
        with self.assertRaisesRegex(RuntimeError, "autofs"):
            self.cp.validate_mount_anchor("/mnt/autofs_mnt/sub", expect_kind="remote_nfs", entries=entries, check_access=False)
        with self.assertRaisesRegex(RuntimeError, "expected nfs/nfs4"):
            self.cp.validate_mount_anchor("/mnt/zt/local/sub", expect_kind="remote_nfs", entries=entries, check_access=False)

        # Remote probe_py rejects unmounted /mnt/zt/local (falling back to '/') via RSI_MOUNTINFO_PATH
        bad_mi = self.root / "bad_mountinfo"
        bad_mi.write_text("25 1 259:1 / / rw,relatime - ext4 /dev/nvme0 rw\n", encoding="utf-8")
        run_bad_mi = self.root / "run-bad-mi"
        (run_bad_mi / "gpu-runtime").mkdir(parents=True)
        (run_bad_mi / "gpu-runtime/mounts.json").write_text(json.dumps([
            "/mnt/zt/local/runtimes",
            {"source": "/mnt/zt/local/runtimes/bin/ml-py311-python", "target": "/opt/rsi/python"},
        ]), encoding="utf-8")
        pol = self.root / "pol_bad_mi.json"
        pol.write_text(json.dumps({"hosts": {"gpu52": {"enabled": True, "ssh": "zengzhitao@172.28.4.52", "base": str(run_bad_mi / "gpu-runtime")}}}), encoding="utf-8")
        env_mi = {**os.environ, "RSI_MOUNTINFO_PATH": str(bad_mi)}
        with patch.object(subprocess, "run", side_effect=_local_ssh_runner(env_override=env_mi)):
            with self.assertRaisesRegex(RuntimeError, "mount_anchor_invalid.*unmounted_root_fallback"):
                self.cp._ensure_gpu_runtime_and_probe(run_bad_mi, str(pol), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host)

    def test_host_vs_ssh_alignment_and_shared_multi_host_base_guard(self):
        # 1) pool-policy.json uses `ssh` (no `host`) -> sanitize_host_env_for_run AND anchor probe MUST read `ssh`!
        pol_ssh = self.root / "pool-policy.json"
        pol_ssh.write_text(json.dumps({
            "schema_version": 1,
            "prefer_hosts": ["gpu52", "gpu03", "gpu81", "gpu16"],
            "hosts": {
                "gpu52": {"enabled": True, "ssh": "zengzhitao@172.28.4.52", "indices": [0, 1]},
                "gpu03": {"enabled": True, "ssh": "zengzhitao@172.28.4.3", "indices": [0, 1]},
                "gpu81": {"enabled": True, "ssh": "zengzhitao@172.28.4.81", "indices": [0, 1]},
                "gpu16": {"enabled": True, "indices": [0, 1]},
            },
        }), encoding="utf-8")
        env_in = self.root / "env_in.json"
        env_in.write_text("{}\n", encoding="utf-8")
        (self.root / "run-ssh").mkdir()
        env_out = self.cp.sanitize_host_env_for_run(env_in, self.root / "run-ssh", gpu_pool_policy=str(pol_ssh))
        pools = json.loads(json.loads(env_out.read_text(encoding="utf-8"))["RSI_GPU_REMOTE_POOLS"])
        self.assertEqual(pools["gpu52"]["host"], "zengzhitao@172.28.4.52")
        self.assertEqual(pools["gpu03"]["host"], "zengzhitao@172.28.4.3")
        self.assertEqual(pools["gpu81"]["host"], "zengzhitao@172.28.4.81")
        self.assertNotIn("gpu16", pools)

        # Anchor probe MUST NOT silently skip hosts that declare `ssh` instead of `host`!
        anchor_dir = self.root / "anchor_a"
        anchor_dir.mkdir()
        captured = []
        with patch.object(subprocess, "run", side_effect=_local_ssh_runner(captured_cmds=captured)):
            res_a = self.launcher._probe_remote_anchor_readonly_paths(str(pol_ssh), [str(anchor_dir)], offline_dry_run=False)
        self.assertEqual(sorted(res_a["hosts"].keys()), ["gpu03", "gpu52", "gpu81"])
        self.assertEqual(len(captured), 3)

        # 2) Multi-host shared base guard:
        #    - Unsafe shared base outside /mnt/disk3/zengzhitao -> BLOCKED
        self.assertFalse(self.cp._is_safe_shared_multi_host_base("/tmp/not-shared/gpu-runtime"))
        self.assertFalse(self.cp._is_safe_shared_multi_host_base("/mnt/zt/local/gpu-runtime"))
        #    - Shared base on /mnt/disk3/zengzhitao with unified local runtime -> ALLOWED
        self.assertTrue(self.cp._is_safe_shared_multi_host_base("/mnt/disk3/zengzhitao/test-shared-base-nonexistent", runtime_preset="auto"))
        self.assertTrue(self.cp._is_safe_shared_multi_host_base("/mnt/disk3/zengzhitao/test-shared-base-nonexistent", runtime_preset="local"))
        #    - Shared base on /mnt/disk3/zengzhitao with legacy preset -> BLOCKED
        self.assertFalse(self.cp._is_safe_shared_multi_host_base("/mnt/disk3/zengzhitao/test-shared-base-nonexistent", runtime_preset="legacy"))
        #    - Shared base on /mnt/disk3/zengzhitao with host-specific mounts.json -> BLOCKED
        fake_shared = self.root / "fake_shared"
        fake_shared.mkdir()
        (fake_shared / "mounts.json").write_text(json.dumps(["/mnt/disk0/zzt/bad"]), encoding="utf-8")
        with patch.object(self.cp, "_norm_abs", side_effect=lambda p: "/mnt/disk3/zengzhitao/x" if str(p) == str(fake_shared) else os.path.normpath("/" + str(p).lstrip("/"))), \
             patch.object(Path, "is_file", autospec=True, side_effect=lambda p: str(p).endswith("mounts.json")), \
             patch.object(Path, "read_text", autospec=True, return_value=json.dumps(["/mnt/disk0/zzt/bad"])):
            self.assertFalse(self.cp._is_safe_shared_multi_host_base(str(fake_shared), runtime_preset="auto"))

    def test_credentials_priority_and_zero_secret_leak(self):
        sec_dir = self.root / "rsi-secrets"
        sec_dir.mkdir()
        legacy_dir = self.root / "legacy"
        legacy_dir.mkdir()
        s_primary = "tok_primary_999"
        s_legacy = "tok_legacy_111"
        s_explicit = "tok_explicit_777"

        for name in ("rsi-lab-kaggle-provider.env", "rsi-lab-provider.env", "rsi-lab-dot.env", "rsi-research-provider.env"):
            (sec_dir / name).write_text(f"KAGGLE_PHANROUTER_API_KEY={s_primary}\n", encoding="utf-8")
        leg_file = legacy_dir / "kaggle-provider.env"
        leg_file.write_text(f"KAGGLE_PHANROUTER_API_KEY={s_legacy}\n", encoding="utf-8")

        # 1) Explicit env var beats RSI_SECRETS_DIR and legacy
        vals1 = self.cp.load_secret_env(
            "rsi-lab-kaggle-provider.env",
            keys=("KAGGLE_PHANROUTER_API_KEY",),
            legacy_path=leg_file,
            env={"RSI_SECRETS_DIR": str(sec_dir), "KAGGLE_PHANROUTER_API_KEY": s_explicit},
        )
        self.assertEqual(vals1["KAGGLE_PHANROUTER_API_KEY"], s_explicit)

        # 2) RSI_SECRETS_DIR beats legacy
        vals2 = self.cp.load_secret_env(
            "rsi-lab-kaggle-provider.env",
            keys=("KAGGLE_PHANROUTER_API_KEY",),
            legacy_path=leg_file,
            env={"RSI_SECRETS_DIR": str(sec_dir)},
        )
        self.assertEqual(vals2["KAGGLE_PHANROUTER_API_KEY"], s_primary)

        # 3) Legacy fallback works when RSI_SECRETS_DIR lacks the file
        vals3 = self.cp.load_secret_env(
            "rsi-lab-kaggle-provider.env",
            keys=("KAGGLE_PHANROUTER_API_KEY",),
            legacy_path=leg_file,
            env={"RSI_SECRETS_DIR": str(self.root / "missing-secrets")},
        )
        self.assertEqual(vals3["KAGGLE_PHANROUTER_API_KEY"], s_legacy)

        # 4) Bash snippet test: preserves explicit env, prefers RSI_SECRETS_DIR, falls back to legacy, prints ZERO secrets
        snippet = "\n".join(self.cp.render_secret_loader_bash("rsi-lab-kaggle-provider.env", legacy_path=leg_file))
        script = "#!/usr/bin/env bash\nset -euo pipefail\n" + snippet + '\n[ "$KAGGLE_PHANROUTER_API_KEY" = "$EXPECT_VAL" ]\n'
        for case_env, expect in [
            ({"RSI_SECRETS_DIR": str(sec_dir), "KAGGLE_PHANROUTER_API_KEY": s_explicit}, s_explicit),
            ({"RSI_SECRETS_DIR": str(sec_dir)}, s_primary),
            ({"RSI_SECRETS_DIR": str(self.root / "missing-secrets")}, s_legacy),
        ]:
            proc = subprocess.run(
                ["bash", "-c", script],
                env={"PATH": os.environ["PATH"], "HOME": str(self.root), "EXPECT_VAL": expect, **case_env},
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            for secret in (s_primary, s_legacy, s_explicit):
                self.assertNotIn(secret, proc.stdout + proc.stderr)

    def test_codex_namespace_hardening_and_python_backing_prefixes(self):
        # Verify codex namespace shares recursive RO remount + MNT_LOCKED preservation + verify_sandbox_mounts
        self.assertEqual(
            self.codex_ns.remount_ro_options(("rw", "nosuid", "nodev", "noexec", "noatime", "shared:1")),
            "remount,bind,ro,nosuid,nodev,noexec,noatime",
        )
        mi_file = self.root / "codex_mi"
        mi_file.write_text(
            "1 0 0:1 / / ro,relatime - tmpfs tmpfs rw\n"
            "2 1 0:2 / /work rw,relatime - ext4 /dev/nvme0 rw\n"
            "3 1 0:3 / /ro_root ro,relatime - ext4 /dev/nvme1 ro\n"
            "4 3 0:4 / /ro_root/leak rw,relatime - tmpfs tmpfs rw\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(RuntimeError, "writable descendant mount"):
            self.codex_ns.verify_sandbox_mounts(
                ["/ro_root"], ["/work"],
                mountinfo_path=mi_file,
                statvfs_fn=lambda p: SimpleNamespace(f_flag=0 if p == "/work" else os.ST_RDONLY),
            )
        # python_backing_prefixes handles /mnt/zt/local/runtimes wrapper
        rootfs = self.root / "codex_rootfs"
        host_rt = self.root / "local_rt" / "runtimes"
        tc_py = host_rt / "python-toolchains" / "cpython-3.11.11" / "bin" / "python3.11"
        tc_py.parent.mkdir(parents=True)
        tc_py.write_text("#!/bin/sh\n", encoding="utf-8")
        venv_bin = host_rt / "ml-py311" / "bin"
        venv_bin.mkdir(parents=True)
        (venv_bin / "python").symlink_to(tc_py)
        opt_rsi = rootfs / "opt" / "rsi"
        opt_rsi.mkdir(parents=True)
        (opt_rsi / "python").write_text(f'#!/usr/bin/env bash\n_RT="{host_rt / "ml-py311"}"\nexec "${{_RT}}/bin/python" "$@"\n', encoding="utf-8")
        prefixes = self.codex_ns.python_backing_prefixes("/opt/rsi", rootfs, str(self.root / "ws"))
        self.assertIn(host_rt / "ml-py311", prefixes)
        self.assertIn(host_rt / "python-toolchains" / "cpython-3.11.11", prefixes)


if __name__ == "__main__":
    unittest.main()
