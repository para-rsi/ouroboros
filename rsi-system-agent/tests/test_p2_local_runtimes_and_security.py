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

        # Anchor probe MUST NOT silently skip hosts that declare `ssh` instead of `host`, and also validates local gpu16!
        anchor_dir = self.root / "anchor_a"
        anchor_dir.mkdir()
        captured = []
        with patch.object(subprocess, "run", side_effect=_local_ssh_runner(captured_cmds=captured)):
            res_a = self.launcher._probe_remote_anchor_readonly_paths(str(pol_ssh), [str(anchor_dir)], offline_dry_run=False)
        self.assertEqual(sorted(res_a["hosts"].keys()), ["gpu03", "gpu16", "gpu52", "gpu81"])
        self.assertEqual(res_a["hosts"]["gpu16"]["host"], "local")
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

    def test_p0_4_no_host_env_file_generates_service_env_and_matches_preflight_pools(self):
        # 1) sanitize_host_env_for_run(None, ...) emits exact pools from pool-policy.json (ssh field + per-host base)
        run_dir = self.root / "run-no-host-env"
        run_dir.mkdir()
        pol = self.root / "pool-policy-p04.json"
        custom_b52 = str((run_dir / "custom-rt-52").resolve())
        pol.write_text(json.dumps({
            "schema_version": 1,
            "prefer_hosts": ["gpu52", "gpu03", "gpu81", "gpu16"],
            "hosts": {
                "gpu52": {"enabled": True, "ssh": "zengzhitao@172.28.4.52", "base": custom_b52, "indices": [0, 1]},
                "gpu03": {"enabled": True, "ssh": "zengzhitao@172.28.4.3", "indices": None},
                "gpu81": {"enabled": True, "ssh": "zengzhitao@172.28.4.81", "indices": [0]},
                "gpu16": {"enabled": True, "indices": [0]},
            },
        }), encoding="utf-8")
        svc_env_p = self.cp.sanitize_host_env_for_run(None, run_dir, gpu_pool_policy=str(pol))
        self.assertTrue(svc_env_p.is_file())
        svc_env = json.loads(svc_env_p.read_text(encoding="utf-8"))
        self.assertEqual(svc_env["RSI_GPU_SCAN_HOSTS"], "gpu52,gpu03,gpu81,gpu16")
        pools = json.loads(svc_env["RSI_GPU_REMOTE_POOLS"])
        self.assertEqual(sorted(pools.keys()), ["gpu03", "gpu52", "gpu81"])
        self.assertEqual(pools["gpu52"]["host"], "zengzhitao@172.28.4.52")
        self.assertEqual(pools["gpu52"]["base"], custom_b52)
        self.assertEqual(pools["gpu03"]["host"], "zengzhitao@172.28.4.3")
        self.assertEqual(pools["gpu03"]["base"], str((run_dir / "gpu-runtime").resolve()))
        self.assertEqual(pools["gpu81"]["host"], "zengzhitao@172.28.4.81")
        self.assertEqual(svc_env["RSI_GPU_EVIDENCE_ROOT"], str((run_dir / "gpu-evidence").resolve()))
        self.assertEqual(svc_env["RSI_GPU_SHARED_WORKSPACE"], "1")

        # 2) End-to-end launcher dry-run WITHOUT --host-env-file generates SERVICE_ENV.json and exports pools in run_director.sh
        launch_run = self.root / "launch-no-env"
        baseline = self.root / "baseline"
        baseline.mkdir()
        (baseline / "train.py").write_text("print('ok')\n", encoding="utf-8")
        goal = self.root / "GOAL.md"
        goal.write_text("# Goal\nBeat SOTA\n", encoding="utf-8")
        fake_auth = self.root / "AUTH.json"
        fake_auth.write_text("{}\n", encoding="utf-8")
        fake_codex = self.root / "codex"
        fake_codex.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        os.chmod(fake_codex, 0o755)
        fake_codex_auth = self.root / "codex_auth.json"
        fake_codex_auth.write_text("{}\n", encoding="utf-8")
        p_dir = self.root / "p_dir"
        p_dir.mkdir()
        (p_dir / "SKILL.md").write_text("# P\n", encoding="utf-8")

        argv = [
            "--competition", "demo-comp",
            "--run-dir", str(launch_run),
            "--baseline-dir", str(baseline),
            "--goal-md", str(goal),
            "--gpu-pool-policy", str(pol),
            "--gpu-mib", "40000",
            "--p-path", str(p_dir),
            "--blank-m",
            "--no-prior-art-skill",
            "--no-auto-prior-art",
            "--no-public-kernels-scout",
            "--authorization-ref", str(fake_auth),
            "--codex-bin", str(fake_codex),
            "--codex-auth", str(fake_codex_auth),
            "--offline-dry-run",
        ]
        with patch.object(self.launcher, "_preflight_four_point", return_value={"ok": True}), \
             patch.object(self.launcher, "_ensure_gpu_runtime_and_probe", return_value={"ok": True, "hosts": {}}), \
             patch.object(self.launcher, "_run_preflight_and_director_validate", return_value={"ok": True}), \
             patch.object(self.launcher.competition_preflight, "validate_gpu16_local_anchors", return_value={"ok": True}):
            with patch("sys.stdout"):
                rc = self.launcher.main(argv)
        self.assertEqual(rc, 0)
        cfg = json.loads((launch_run / "LAUNCH_CONFIG.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["mcp"]["host_environment_file"], str((launch_run / "SERVICE_ENV.json").resolve()))
        self.assertTrue((launch_run / "SERVICE_ENV.json").is_file())
        run_sh = (launch_run / "run_director.sh").read_text(encoding="utf-8")
        self.assertIn("export RSI_GPU_SCAN_HOSTS=", run_sh)
        self.assertIn("export RSI_GPU_REMOTE_POOLS=", run_sh)
        self.assertIn("zengzhitao@172.28.4.81", run_sh)

    def test_p0_5_exact_mountinfo_probes_order_phase1b_compat_and_gpu16_binds(self):
        # 1) GPU16 local bind validator rejects wrong root and unmounted /mnt/disk3
        good_g16_mi = self.root / "good_g16_mi"
        good_g16_mi.write_text(
            "25 1 253:0 / / rw,relatime - ext4 /dev/mapper/root rw\n"
            "178 25 259:1 / /mnt/disk3 rw,relatime - ext4 /dev/nvme3 rw\n"
            "3051 25 259:0 /zengzhitao /mnt/zt/disk4 rw,relatime - ext4 /dev/nvme0 rw\n"
            "2331 25 259:0 /zengzhitao-local /mnt/zt/local rw,relatime - ext4 /dev/nvme0 rw\n",
            encoding="utf-8",
        )
        res_g16 = self.cp.validate_gpu16_local_anchors(
            ["/mnt/disk3/zengzhitao/r1"], mountinfo_path=good_g16_mi, check_access=False, require_zt_binds=True, require_disk3=True
        )
        self.assertEqual(res_g16["/mnt/zt/disk4"]["root"], "/zengzhitao")
        self.assertEqual(res_g16["/mnt/zt/local"]["root"], "/zengzhitao-local")
        self.assertEqual(res_g16["/mnt/disk3/zengzhitao/r1"]["mount_point"], "/mnt/disk3")

        bad_g16_root = self.root / "bad_g16_root"
        bad_g16_root.write_text(
            "25 1 253:0 / / rw,relatime - ext4 /dev/mapper/root rw\n"
            "3051 25 259:0 /wrong-root /mnt/zt/disk4 rw,relatime - ext4 /dev/nvme0 rw\n"
            "2331 25 259:0 /zengzhitao-local /mnt/zt/local rw,relatime - ext4 /dev/nvme0 rw\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(RuntimeError, "wrong mountinfo root"):
            self.cp.validate_gpu16_local_anchors(mountinfo_path=bad_g16_root, check_access=False, require_zt_binds=True)

        # 2) Stage 1 SSH command executes mountinfo probe_py FIRST (no leading `ls -la`!)
        local_root = self.root / "zt_local_p05"
        _make_fake_wrapper(local_root / "runtimes/bin/ml-py311-python", self.root / "site_p05")
        run_p05 = self.root / "run-p05"
        pol52 = self.root / "pol52_p05.json"
        pol52.write_text(json.dumps({"hosts": {"gpu52": {"enabled": True, "ssh": "zengzhitao@172.28.4.52", "base": str(run_p05 / "gpu-runtime")}}}), encoding="utf-8")
        captured = []
        with patch.dict(os.environ, {"RSI_LOCAL_ROOT": str(local_root)}), \
             patch.object(subprocess, "run", side_effect=_local_ssh_runner(captured_cmds=captured)):
            res_p05 = self.cp._ensure_gpu_runtime_and_probe(run_p05, str(pol52), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host)
        self.assertTrue(res_p05["ok"])
        self.assertGreaterEqual(len(captured), 1)
        stage1_cmd = captured[0][1]
        self.assertTrue(stage1_cmd.startswith("/usr/bin/python3 -c "), f"Stage 1 must run mountinfo probe FIRST, got: {stage1_cmd[:80]!r}")
        self.assertNotIn("ls -la", stage1_cmd)

        # 3) Remote anchor probe enforces Phase 1B cancelled whole-disk compat on gpu52 ONLY,
        #    rejects whole-disk /mnt/disk3 on gpu03 & gpu81, accepts xfs on gpu81 /mnt/zt/local!
        whole_disk_mi = self.root / "whole_disk_mi"
        whole_disk_mi.write_text(
            "25 1 259:1 / / rw,relatime - ext4 /dev/nvme0 rw\n"
            "110 25 0:42 / /mnt/disk3 rw,noatime - nfs4 172.28.4.16:/mnt/disk3 rw\n"
            "111 25 0:43 / /mnt/zt/disk4 rw,noatime - nfs4 172.28.4.16:/mnt/disk4/zengzhitao/ rw\n"
            "112 25 259:2 /zengzhitao /mnt/zt/local rw,relatime - xfs /dev/nvme1 rw\n",
            encoding="utf-8",
        )
        anchor_probe_py = self.cp._build_remote_anchor_probe_py()
        env_wd = {**os.environ, "RSI_MOUNTINFO_PATH": str(whole_disk_mi)}
        # On GPU52: whole-disk /mnt/disk3 is ACCEPTED (compat)
        p52 = subprocess.run(
            [sys.executable, "-c", anchor_probe_py, json.dumps(["/mnt/disk3/zengzhitao/a", "/mnt/zt/disk4/b", "/mnt/zt/local/c"]), "0", "/mnt/zt/local", "/mnt/zt/disk4", "gpu52"],
            capture_output=True, text=True, env=env_wd,
        )
        # Note: paths may not exist on disk -> test specifically mountinfo verdict by inspecting stderr (not mount_anchor_invalid!)
        self.assertNotIn("mount_anchor_invalid", p52.stderr)

        # On GPU03 and GPU81: whole-disk /mnt/disk3 MUST be rejected with mount_anchor_invalid!
        for strict_h, is_g03 in (("gpu03", "1"), ("gpu81", "0")):
            ps = subprocess.run(
                [sys.executable, "-c", anchor_probe_py, json.dumps(["/mnt/disk3/zengzhitao/a"]), is_g03, "/mnt/zt/local", "/mnt/zt/disk4", strict_h],
                capture_output=True, text=True, env=env_wd,
            )
            self.assertNotEqual(ps.returncode, 0)
            self.assertIn("anchor_mountinfo_invalid", ps.stderr)
            self.assertIn("disk3_anchor_mismatch", ps.stderr)

        # On GPU81: xfs /mnt/zt/local passes mountinfo validation
        p81_xfs = subprocess.run(
            [sys.executable, "-c", anchor_probe_py, json.dumps(["/mnt/zt/local"]), "0", "/mnt/zt/local", "/mnt/zt/disk4", "gpu81"],
            capture_output=True, text=True, env=env_wd,
        )
        self.assertNotIn("mount_anchor_invalid", p81_xfs.stderr)

    def test_p0_6_explicit_runtime_preset_overrides_existing_mounts_and_preserves_extras(self):
        local_root = self.root / "zt_local_p06"
        _make_fake_wrapper(local_root / "runtimes/bin/ml-py311-python", self.root / "site_p06_loc")
        legacy_wrap = _make_fake_wrapper(self.root / "leg_wrap_p06.sh", self.root / "site_p06_leg")
        legacy_dep = self.root / "leg_dep_p06"
        legacy_dep.mkdir()
        extra_ro = self.root / "operator_extra_ro"
        extra_ro.mkdir()
        fake_legacy = [str(legacy_dep), {"source": str(legacy_wrap), "target": "/opt/rsi/python"}]

        run_p06 = self.root / "run-p06"
        rt_dir = run_p06 / "gpu-runtime"
        rt_dir.mkdir(parents=True)
        # Pre-existing auto-generated local mounts.json + operator extra RO mount
        (rt_dir / "mounts.json").write_text(json.dumps([
            str(local_root / "runtimes"),
            {"source": str(local_root / "runtimes/bin/ml-py311-python"), "target": "/opt/rsi/python"},
            str(extra_ro),
        ]), encoding="utf-8")
        pol = self.root / "pol_p06.json"
        pol.write_text(json.dumps({"hosts": {"gpu52": {"enabled": True, "ssh": "zengzhitao@172.28.4.52", "base": str(rt_dir)}}}), encoding="utf-8")

        # 1) Explicit runtime_preset="legacy" MUST override existing local mounts AND keep operator extra_ro!
        with patch.dict(os.environ, {"RSI_LOCAL_ROOT": str(local_root)}), \
             patch.object(self.cp, "LEGACY_GPU52_BASE_MOUNTS", fake_legacy), \
             patch.object(subprocess, "run", side_effect=_local_ssh_runner()):
            res_leg = self.cp._ensure_gpu_runtime_and_probe(
                run_p06, str(pol), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host, runtime_preset="legacy"
            )
        self.assertTrue(res_leg["ok"])
        self.assertEqual(res_leg["hosts"]["gpu52"]["selected_runtime"], "legacy")
        saved_leg = json.loads((rt_dir / "mounts.json").read_text(encoding="utf-8"))
        self.assertIn(str(legacy_dep), saved_leg)
        self.assertIn(str(extra_ro), saved_leg)
        self.assertFalse(any(str(local_root / "runtimes") in str(m) for m in saved_leg))

        # 2) Explicit runtime_preset="local" switches back to local runtime AND preserves operator extra_ro!
        with patch.dict(os.environ, {"RSI_LOCAL_ROOT": str(local_root)}), \
             patch.object(self.cp, "LEGACY_GPU52_BASE_MOUNTS", fake_legacy), \
             patch.object(subprocess, "run", side_effect=_local_ssh_runner()):
            res_loc = self.cp._ensure_gpu_runtime_and_probe(
                run_p06, str(pol), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host, runtime_preset="local"
            )
        self.assertTrue(res_loc["ok"])
        self.assertEqual(res_loc["hosts"]["gpu52"]["selected_runtime"], "local")
        saved_loc = json.loads((rt_dir / "mounts.json").read_text(encoding="utf-8"))
        self.assertIn(str(local_root / "runtimes"), saved_loc)
        self.assertIn(str(extra_ro), saved_loc)

    def test_p0_7_api_key_isolation_and_no_clobber_in_run_director_and_budget(self):
        # 1) director_budget._select_upstream_api_key isolates local vs cloud keys
        budget_mod = _load("director_budget_p07", WORKTREE_ROOT / "integrations" / "kaggle-auto" / "director_budget.py")
        local_k = "sk_local_only_123"
        remote_k = "sk_remote_cloud_456"
        explicit_k = "sk_explicit_override_789"

        with patch.dict(os.environ, {
            "KAGGLE_AUTO_LOCAL_API_KEY": local_k,
            "KAGGLE_AUTO_REMOTE_API_KEY": remote_k,
            "KAGGLE_AUTO_API_KEY": local_k,
            "KAGGLE_AUTO_FALLBACK_API_KEY": "",
        }, clear=False):
            # Cloud URL MUST select remote key, NEVER local key!
            self.assertEqual(
                budget_mod._select_upstream_api_key("https://cloud.phanthy.com/phanrouter/v1/responses", primary_key=local_k),
                remote_k,
            )
            # Localhost URL selects local key
            self.assertEqual(
                budget_mod._select_upstream_api_key("http://127.0.0.1:8789/v1/responses", primary_key=local_k),
                local_k,
            )
            # Explicit caller key wins
            self.assertEqual(
                budget_mod._select_upstream_api_key("https://cloud.phanthy.com/phanrouter/v1/responses", primary_key=explicit_k),
                explicit_k,
            )

        # Cloud URL with ONLY local key set (no remote key) MUST NOT leak local key to cloud!
        with patch.dict(os.environ, {
            "KAGGLE_AUTO_LOCAL_API_KEY": local_k,
            "KAGGLE_AUTO_REMOTE_API_KEY": "",
            "KAGGLE_AUTO_API_KEY": local_k,
            "KAGGLE_AUTO_FALLBACK_API_KEY": "",
            "KAGGLE_PHANROUTER_API_KEY": "",
        }, clear=False):
            self.assertEqual(
                budget_mod._select_upstream_api_key("https://cloud.phanthy.com/phanrouter/v1/responses", primary_key=local_k),
                "",
            )
            self.assertEqual(
                budget_mod._select_upstream_api_key("https://cloud.phanthy.com/phanrouter/v1/responses", primary_key=local_k, is_fallback=True),
                "",
            )

        # 2) Generated run_director.sh NEVER overwrites explicit KAGGLE_AUTO_API_KEY / FALLBACK_API_KEY
        #    and separates local vs remote key slots cleanly!
        fake_home = self.root / "fake_home_p07"
        (fake_home / ".config/phanthy-local-api").mkdir(parents=True)
        (fake_home / ".config/phanthy-local-api/api-key").write_text(local_k + "\n", encoding="utf-8")
        sec_dir = self.root / "sec_p07"
        sec_dir.mkdir()
        (sec_dir / "rsi-lab-kaggle-provider.env").write_text(f"KAGGLE_PHANROUTER_API_KEY={remote_k}\n", encoding="utf-8")

        launch_run = self.root / "launch-p07"
        baseline = self.root / "base-p07"
        baseline.mkdir()
        (baseline / "train.py").write_text("print('ok')\n", encoding="utf-8")
        goal = self.root / "GOAL-p07.md"
        goal.write_text("# Goal\nTest\n", encoding="utf-8")
        fake_auth = self.root / "AUTH-p07.json"
        fake_auth.write_text("{}\n", encoding="utf-8")
        fake_codex = self.root / "codex-p07"
        fake_codex.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        os.chmod(fake_codex, 0o755)
        fake_codex_auth = self.root / "codex_auth_p07.json"
        fake_codex_auth.write_text("{}\n", encoding="utf-8")
        p_dir = self.root / "p_dir_p07"
        p_dir.mkdir()
        (p_dir / "SKILL.md").write_text("# P\n", encoding="utf-8")

        with patch.object(self.launcher, "_preflight_four_point", return_value={"ok": True}), \
             patch.object(self.launcher, "_ensure_gpu_runtime_and_probe", return_value={"ok": True, "hosts": {}}), \
             patch.object(self.launcher, "_run_preflight_and_director_validate", return_value={"ok": True}), \
             patch.object(self.launcher.competition_preflight, "validate_gpu16_local_anchors", return_value={"ok": True}):
            with patch("sys.stdout"):
                rc = self.launcher.main([
                    "--competition", "demo-p07",
                    "--run-dir", str(launch_run),
                    "--baseline-dir", str(baseline),
                    "--goal-md", str(goal),
                    "--gpu-mib", "0",
                    "--p-path", str(p_dir),
                    "--blank-m",
                    "--no-prior-art-skill",
                    "--no-auto-prior-art",
                    "--no-public-kernels-scout",
                    "--authorization-ref", str(fake_auth),
                    "--codex-bin", str(fake_codex),
                    "--codex-auth", str(fake_codex_auth),
                    "--offline-dry-run",
                ])
        self.assertEqual(rc, 0)
        run_lines = (launch_run / "run_director.sh").read_text(encoding="utf-8").splitlines()
        env_setup = "\n".join(ln for ln in run_lines if not ln.startswith("exec "))

        # Case A: explicit KAGGLE_AUTO_API_KEY & KAGGLE_AUTO_FALLBACK_API_KEY must NOT be clobbered
        check_a = env_setup + '\n[ "$KAGGLE_AUTO_API_KEY" = "$EXP_API" ] && [ "$KAGGLE_AUTO_FALLBACK_API_KEY" = "$EXP_FB" ]\n'
        pa = subprocess.run(
            ["bash", "-c", check_a],
            env={
                "PATH": os.environ["PATH"],
                "HOME": str(fake_home),
                "RSI_SECRETS_DIR": str(sec_dir),
                "KAGGLE_AUTO_API_KEY": explicit_k,
                "KAGGLE_AUTO_FALLBACK_API_KEY": "sk_explicit_fb",
                "EXP_API": explicit_k,
                "EXP_FB": "sk_explicit_fb",
            },
            capture_output=True, text=True,
        )
        self.assertEqual(pa.returncode, 0, pa.stderr)

        # Case B: unset -> local slot gets local_k, remote/fallback slot gets remote_k (no cross-bleed, zero leak)
        check_b = env_setup + '\n[ "$KAGGLE_AUTO_LOCAL_API_KEY" = "$EXP_LOC" ] && [ "$KAGGLE_AUTO_REMOTE_API_KEY" = "$EXP_REM" ] && [ "$KAGGLE_AUTO_FALLBACK_API_KEY" = "$EXP_REM" ]\n'
        pb = subprocess.run(
            ["bash", "-c", check_b],
            env={
                "PATH": os.environ["PATH"],
                "HOME": str(fake_home),
                "RSI_SECRETS_DIR": str(sec_dir),
                "EXP_LOC": local_k,
                "EXP_REM": remote_k,
            },
            capture_output=True, text=True,
        )
        self.assertEqual(pb.returncode, 0, pb.stderr)
        for sec in (local_k, remote_k, explicit_k):
            self.assertNotIn(sec, pb.stdout + pb.stderr)

    def test_p0_8_codex_namespace_real_userns_drop_capabilities_blocks_ro_remount(self):
        """P0-8 regression: integrations/codex/namespace.py drops capabilities before payload exec so remount,bind,rw fails."""
        try:
            probe = subprocess.run(["unshare", "--user", "--map-root-user", "--mount", "/bin/true"], capture_output=True, timeout=5)
        except OSError:
            self.skipTest("unshare unavailable")
        if probe.returncode != 0:
            self.skipTest("rootless user namespaces unavailable")

        script = (
            "import importlib.util, os, subprocess, tempfile\n"
            "from pathlib import Path\n"
            f"spec = importlib.util.spec_from_file_location('cns', {str(CODEX_NS_PATH)!r})\n"
            "cns = importlib.util.module_from_spec(spec); spec.loader.exec_module(cns)\n"
            "subprocess.run(['mount', '--make-rprivate', '/'], check=True)\n"
            "d = Path(tempfile.mkdtemp())\n"
            "src = d / 'rw_src'; src.mkdir()\n"
            "subprocess.run(['mount', '-t', 'tmpfs', '-o', 'size=4M', 'tmpfs', str(src)], check=True)\n"
            "root = d / 'root'; root.mkdir()\n"
            "subprocess.run(['mount', '-t', 'tmpfs', '-o', 'size=16M', 'tmpfs', str(root)], check=True)\n"
            "tgt = root / 'ro_tgt'\n"
            "cns.mount(src, tgt, readonly=True)\n"
            "cns._drop_capabilities()\n"
            "st = {k.strip(): v.strip() for ln in Path('/proc/self/status').read_text().splitlines() if ':' in ln for k, v in [ln.split(':', 1)]}\n"
            "assert int(st['CapEff'], 16) == 0, st['CapEff']\n"
            "assert int(st['CapPrm'], 16) == 0, st['CapPrm']\n"
            "assert int(st['CapInh'], 16) == 0, st['CapInh']\n"
            "assert st.get('NoNewPrivs') == '1', st.get('NoNewPrivs')\n"
            "rm = subprocess.run(['mount', '-o', 'remount,bind,rw', str(tgt)], capture_output=True, text=True)\n"
            "assert rm.returncode != 0, f'remount rw unexpectedly succeeded: {rm.stdout} {rm.stderr}'\n"
            "try:\n"
            "  (tgt / 'escape.txt').write_text('pwn')\n"
            "  raise AssertionError('write after dropped caps unexpectedly succeeded')\n"
            "except OSError as e:\n"
            "  assert e.errno == 30, e\n"
            "print('CODEX_CAP_DROP_OK')\n"
        )
        proc = subprocess.run(
            ["unshare", "--user", "--map-root-user", "--mount", sys.executable, "-c", script],
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("CODEX_CAP_DROP_OK", proc.stdout)

    def test_minor_5_codex_namespace_real_userns_chroot_dev_fd_process_substitution(self):
        """Minor-5 regression: codex namespace chroot /dev has /dev/fd -> /proc/self/fd so bash `< <(echo ok)` succeeds."""
        try:
            probe = subprocess.run(["unshare", "--user", "--map-root-user", "--mount", "--pid", "--fork", "/bin/true"], capture_output=True, timeout=5)
        except OSError:
            self.skipTest("unshare unavailable")
        if probe.returncode != 0:
            self.skipTest("rootless user/pid namespaces unavailable")

        script = (
            "import importlib.util, os, subprocess, tempfile\n"
            "from pathlib import Path\n"
            f"spec = importlib.util.spec_from_file_location('cns', {str(CODEX_NS_PATH)!r})\n"
            "cns = importlib.util.module_from_spec(spec); spec.loader.exec_module(cns)\n"
            "subprocess.run(['mount', '--make-rprivate', '/'], check=True)\n"
            "root = Path(tempfile.mkdtemp())\n"
            "subprocess.run(['mount', '-t', 'tmpfs', '-o', 'size=64M', 'tmpfs', str(root)], check=True)\n"
            "for p in ['/usr', '/bin', '/sbin', '/lib', '/lib64', '/etc']:\n"
            "  if Path(p).exists(): cns.mount(p, root / p.lstrip('/'))\n"
            "for p in ['proc', 'dev', 'tmp']:\n"
            "  (root / p).mkdir(parents=True, exist_ok=True)\n"
            "subprocess.run(['mount', '-t', 'proc', 'proc', str(root / 'proc')], check=True)\n"
            "for n in ['null', 'zero', 'random', 'urandom', 'tty']:\n"
            "  if Path('/dev', n).exists(): cns.mount(Path('/dev', n), root / 'dev' / n, False)\n"
            "cns.setup_dev_symlinks(root)\n"
            "os.chroot(root); os.chdir('/')\n"
            "assert os.readlink('/dev/fd') == '/proc/self/fd'\n"
            "assert os.readlink('/dev/stdin') == '/proc/self/fd/0'\n"
            "assert os.readlink('/dev/stdout') == '/proc/self/fd/1'\n"
            "assert os.readlink('/dev/stderr') == '/proc/self/fd/2'\n"
            "res = subprocess.run(['/bin/bash', '-c', 'cat <(echo ok)'], capture_output=True, text=True, check=True)\n"
            "assert res.stdout.strip() == 'ok', repr(res.stdout)\n"
            "assert res.stderr == '', repr(res.stderr)\n"
            "print('CODEX_DEV_FD_CHROOT_OK')\n"
        )
        proc = subprocess.run(
            ["unshare", "--user", "--map-root-user", "--mount", "--pid", "--fork", sys.executable, "-c", script],
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("CODEX_DEV_FD_CHROOT_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
