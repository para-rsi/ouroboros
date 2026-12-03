"""Regression tests for gpu03 mount preflight, fail-closed guards, and online probes."""
from __future__ import annotations

import ast
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
from io import StringIO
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
LAUNCHER_PATH = WORKTREE_ROOT / "scripts" / "launch_competition_rsi.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_runtime_template(root: Path, *, py_target: str | None = None) -> Path:
    tmpl = root / "tmpl"
    tmpl.mkdir(parents=True, exist_ok=True)
    if py_target is not None:
        (tmpl / "python").symlink_to(py_target)
    else:
        (tmpl / "python" / "bin").mkdir(parents=True, exist_ok=True)
        py_bin = tmpl / "python" / "bin" / "python3.12"
        py_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        os.chmod(py_bin, 0o755)
    (tmpl / "gpu52_job.py").write_text("pass\n", encoding="utf-8")
    (tmpl / "namespace.py").write_text("pass\n", encoding="utf-8")
    return tmpl


def _write_policy(root: Path, name: str, hosts: dict) -> Path:
    pol = root / f"GPU_POOL_POLICY_{name}.json"
    pol.write_text(json.dumps({"hosts": hosts}), encoding="utf-8")
    return pol


def _make_real_py_wrapper(root: Path, name: str, *, with_fake_torch: bool = True, extra_before: str = "", extra_atexit: str = "") -> Path:
    """Create a real executable Python wrapper (optionally providing a real importable fake torch)."""
    site = root / f"{name}_site"
    site.mkdir(parents=True, exist_ok=True)
    if with_fake_torch:
        (site / "torch.py").write_text("VERSION = 'stub'\n", encoding="utf-8")
    if extra_before or extra_atexit:
        # Hook via sitecustomize so real python runs pre- and post-atexit noise around imp_py
        lines = []
        if extra_before:
            lines.append(f"print({extra_before!r})")
        if extra_atexit:
            lines.append(f"import atexit; atexit.register(lambda: print({extra_atexit!r}))")
        (site / "sitecustomize.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    wrap = root / f"{name}.sh"
    wrap.write_text(
        f"#!/bin/sh\nexport PYTHONPATH={shlex.quote(str(site))}\"${{PYTHONPATH:+:$PYTHONPATH}}\"\nexec {shlex.quote(sys.executable)} \"$@\"\n",
        encoding="utf-8",
    )
    os.chmod(wrap, 0o755)
    return wrap


def _local_ssh_executor(real_run=subprocess.run, *, captured_cmds: list | None = None, captured_mods: list | None = None, env_override: dict | None = None):
    """Run the remote probe_py and imp_py locally via real Python and real wrappers."""
    def _exec(cmd, **kwargs):
        remote_cmd = cmd[-1]
        if captured_cmds is not None:
            captured_cmds.append(remote_cmd)
        # Validate POSIX sh syntax on every generated SSH command
        sh_chk = real_run(["sh", "-n", "-c", remote_cmd], capture_output=True, text=True)
        assert sh_chk.returncode == 0, f"Invalid remote shell command: {sh_chk.stderr}\n{remote_cmd}"
        tokens = shlex.split(remote_cmd)
        c_idx = tokens.index("-c")
        script = tokens[c_idx + 1]
        ast.parse(script, feature_version=(3, 6))
        if "py_compile" in tokens:
            # Stage 1: run probe_py locally with its exact argv
            args = tokens[c_idx + 2 :]
            proc = real_run([sys.executable, "-c", script, *args], capture_output=True, text=True, env=env_override)
        else:
            # Stage 2: run the actual target wrapper executable with exact modules
            exe = tokens[0]
            mods = tokens[c_idx + 2 :]
            if captured_mods is not None:
                captured_mods.append((exe, mods))
            proc = real_run([exe, "-c", script, *mods], capture_output=True, text=True, env=env_override)
        return subprocess.CompletedProcess(cmd, proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
    return _exec


class CompetitionPreflightGpu03Tests(unittest.TestCase):
    def setUp(self):
        self.cp = _load_module("competition_preflight_gpu03_test", PREFLIGHT_PATH)
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.tmpl = _make_runtime_template(self.root)
        self.fake_host_src = self.root / "no-host-src"

    # --- P0-1: Offline dry-run must hard-stop before launcher writes runner/unit ---

    def test_p0_1_offline_dry_run_hard_stops_launcher_before_runner_and_unit(self):
        launcher = _load_module("launch_competition_rsi_gpu03_test", LAUNCHER_PATH)
        baseline = self.root / "baseline"
        baseline.mkdir()
        (baseline / "solve.py").write_text("print('ok')\n", encoding="utf-8")
        goal = self.root / "GOAL.md"
        goal.write_text("# Goal\nBeat SOTA\n", encoding="utf-8")

        for gpu_host in ("gpu03", "gpu52"):
            with self.subTest(gpu_host=gpu_host):
                run_dir = self.root / f"launch-offline-{gpu_host}"
                unit_path = self.root / f"rsi-{gpu_host}.service"
                argv = [
                    "--competition", "demo-comp",
                    "--run-dir", str(run_dir),
                    "--baseline-dir", str(baseline),
                    "--goal-md", str(goal),
                    "--gpu-host", gpu_host,
                    "--gpu-runtime-template", str(self.tmpl),
                    "--host-source", str(self.fake_host_src),
                    "--systemd-unit-path", str(unit_path),
                    "--offline-dry-run", "--blank-m",
                    "--no-prior-art-skill", "--no-auto-prior-art", "--no-public-kernels-scout",
                ]
                with (
                    patch.object(launcher, "_preflight_four_point", return_value={"ok": True}),
                    patch.object(launcher, "_run_preflight_and_director_validate", return_value={"ok": True}),
                    patch.object(subprocess, "run") as mock_run,
                    redirect_stdout(StringIO()),
                    redirect_stderr(StringIO()),
                ):
                    with self.assertRaisesRegex(RuntimeError, "offline_dry_run_blocked"):
                        launcher.main(argv)
                mock_run.assert_not_called()
                self.assertFalse((run_dir / "run_director.sh").exists())
                self.assertFalse(unit_path.exists())
                self.assertFalse((run_dir / "LAUNCH_CONFIG.json").exists())
                self.assertFalse((run_dir / "gpu-runtime" / "mounts.json").exists())

    def test_p0_1_local_gpu16_and_no_policy_still_pass(self):
        res_none = self.cp._ensure_gpu_runtime_and_probe(
            self.root / "no-pol", "", [], self.tmpl, offline_dry_run=True, host_source=self.fake_host_src
        )
        self.assertTrue(res_none["ok"])
        pol16 = _write_policy(self.root, "gpu16", {"gpu16": {"enabled": True, "indices": None}})
        with patch.object(subprocess, "run") as mock_run:
            res16 = self.cp._ensure_gpu_runtime_and_probe(
                self.root / "run-gpu16", str(pol16), [], self.tmpl, offline_dry_run=True, host_source=self.fake_host_src
            )
        mock_run.assert_not_called()
        self.assertTrue(res16["ok"])
        self.assertEqual(res16["hosts"], {})

    # --- P0-2: Cross-host pollution guard (normalization, relative, symlink, target, reuse) ---

    def test_p0_2_gpu03_rejects_all_cross_host_and_relative_variants(self):
        # Create local symlinks under allowed temp prefix pointing to forbidden paths
        sym_disk0 = self.root / "safe_link_to_disk0"
        sym_disk0.symlink_to("/mnt/disk0/zzt/enveda-py311-local")
        sym_gpu52_py = self.root / "safe_link_to_gpu52_py"
        sym_gpu52_py.symlink_to("/mnt/disk3/foo/enveda-gpu52-python")
        good_wrap = _make_real_py_wrapper(self.root, "clean_wrap")
        clean_existing = [{"source": str(good_wrap), "target": "/opt/rsi/python"}]

        blocked_cases = [
            ("double_slash_disk0", [], ["//mnt/disk0"], "Cross-host GPU52 mount forbidden"),
            ("inner_double_slash", [], ["/mnt//disk0/zzt"], "Cross-host GPU52 mount forbidden"),
            ("dotdot_disk0", [], ["/mnt/disk2/../disk0"], "Cross-host GPU52 mount forbidden"),
            ("trailing_slash_disk0", [], ["/mnt/disk0/"], "Cross-host GPU52 mount forbidden"),
            ("relative_existing", [], ["mnt/disk0/zzt"], "Invalid mount path"),
            ("relative_readonly", ["mnt/disk0/zzt"], clean_existing, "Invalid mount path"),
            ("symlink_to_disk0_existing", [], [str(sym_disk0)], "Cross-host GPU52 mount forbidden"),
            ("symlink_to_gpu52_py_existing", [], [str(sym_gpu52_py)], "Cross-host GPU52 mount forbidden"),
            ("symlink_to_disk0_readonly", [str(sym_disk0)], clean_existing, "Cross-host GPU52 mount forbidden"),
            ("target_disk0", [], [{"source": str(good_wrap), "target": "/mnt/disk0/zzt"}], "Cross-host GPU52 mount forbidden"),
            ("target_dotdot_disk0", [], [{"source": str(good_wrap), "target": "/mnt/disk2/../disk0"}], "Cross-host GPU52 mount forbidden"),
            ("reuse_clean_plus_bad_readonly", ["/mnt/disk0/zzt/rsi-lab/enveda-py311-local"], clean_existing, "Cross-host GPU52 mount forbidden"),
        ]
        for name, ro_paths, existing_mounts, err_pat in blocked_cases:
            for offline in (True, False):
                with self.subTest(case=name, offline=offline):
                    run_root = self.root / f"p02-{name}-{offline}"
                    base = run_root / "gpu-runtime"
                    base.mkdir(parents=True, exist_ok=True)
                    mounts_p = base / "mounts.json"
                    orig_text = json.dumps(existing_mounts)
                    mounts_p.write_text(orig_text, encoding="utf-8")
                    pol = _write_policy(self.root, f"p02_{name}_{offline}", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base)}})
                    with patch.object(subprocess, "run") as mock_run:
                        with self.assertRaisesRegex(RuntimeError, err_pat):
                            self.cp._ensure_gpu_runtime_and_probe(
                                run_root, str(pol), ro_paths, self.tmpl, offline_dry_run=offline, host_source=self.fake_host_src
                            )
                        mock_run.assert_not_called()
                    self.assertEqual(mounts_p.read_text(encoding="utf-8"), orig_text)

    def test_p0_2_gpu03_allows_non_disk0_lookalikes_and_merges_valid_readonly_on_reuse(self):
        # Verify component matching directly on lookalike paths
        self.assertFalse(self.cp._is_gpu52_path("/mnt/disk01/foo"))
        self.assertFalse(self.cp._is_gpu52_path("/mnt/disk3/archive/mnt/disk0/data"))
        self.assertFalse(self.cp._is_gpu52_path("/mnt/disk3/enveda-gpu52-python-notes"))
        self.assertTrue(self.cp._is_gpu52_path("//mnt/disk0"))
        self.assertTrue(self.cp._is_gpu52_path("/mnt//disk0/zzt"))
        self.assertTrue(self.cp._is_gpu52_path("/mnt/disk2/../disk0"))
        self.assertTrue(self.cp._is_gpu52_path("/mnt/disk3/foo/enveda-gpu52-python"))

        # End-to-end online test with real probe_py + real wrapper + lookalike paths + reused mounts + new readonly_path
        good_wrap = _make_real_py_wrapper(self.root, "lookalike_py")
        archive_dir = self.root / "archive" / "mnt" / "disk0" / "data"
        archive_dir.mkdir(parents=True)
        notes_dir = self.root / "enveda-gpu52-python-notes"
        notes_dir.mkdir(parents=True)
        new_ro = self.root / "extra-readonly"
        new_ro.mkdir(parents=True)

        run_root = self.root / "run-lookalike"
        base = run_root / "gpu-runtime"
        base.mkdir(parents=True)
        mounts_p = base / "mounts.json"
        mounts_p.write_text(json.dumps([
            str(archive_dir),
            str(notes_dir),
            {"source": str(good_wrap), "target": "/opt/rsi/python"},
        ]), encoding="utf-8")
        pol = _write_policy(self.root, "lookalike", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base)}})

        with patch.object(subprocess, "run", side_effect=_local_ssh_executor()):
            res = self.cp._ensure_gpu_runtime_and_probe(
                run_root, str(pol), [str(new_ro)], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src
            )
        self.assertTrue(res["ok"])
        saved = json.loads(mounts_p.read_text(encoding="utf-8"))
        self.assertIn(str(new_ro), saved)
        self.assertIn(str(archive_dir), saved)
        self.assertIn(str(notes_dir), saved)

        # /mnt/disk01/foo must pass cross-host guard (only hitting offline_dry_run_blocked, NOT cross-host error)
        run_d01 = self.root / "run-disk01"
        base_d01 = run_d01 / "gpu-runtime"
        base_d01.mkdir(parents=True)
        (base_d01 / "mounts.json").write_text(json.dumps(["/mnt/disk01/foo", {"source": str(good_wrap), "target": "/opt/rsi/python"}]), encoding="utf-8")
        pol_d01 = _write_policy(self.root, "d01", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base_d01)}})
        with self.assertRaisesRegex(RuntimeError, "offline_dry_run_blocked"):
            self.cp._ensure_gpu_runtime_and_probe(run_d01, str(pol_d01), [], self.tmpl, offline_dry_run=True, host_source=self.fake_host_src)

    def test_p0_2_remote_only_symlink_to_disk0_caught_inside_probe_py(self):
        # Simulate a symlink that only exists on remote host (not visible when local check ran)
        good_wrap = _make_real_py_wrapper(self.root, "rem_sym_py")
        sneaky_path = self.root / "remote_only_link"
        run_root = self.root / "run-rem-sym"
        base = run_root / "gpu-runtime"
        base.mkdir(parents=True)
        (base / "mounts.json").write_text(json.dumps([
            str(sneaky_path),
            {"source": str(good_wrap), "target": "/opt/rsi/python"},
        ]), encoding="utf-8")
        pol = _write_policy(self.root, "rem_sym", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base)}})
        local_exec = _local_ssh_executor()

        def _create_remote_symlink_then_exec(cmd, **kwargs):
            if not sneaky_path.is_symlink():
                sneaky_path.symlink_to("/mnt/disk0/zzt/secret")
            return local_exec(cmd, **kwargs)

        with patch.object(subprocess, "run", side_effect=_create_remote_symlink_then_exec):
            with self.assertRaisesRegex(RuntimeError, "Cross-host GPU52 mount forbidden"):
                self.cp._ensure_gpu_runtime_and_probe(run_root, str(pol), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src)

    # --- P0-3: Schema, effective Python targets, multi-interpreter & receipt checks ---

    def test_p0_3_rejects_malformed_manifests_conflicts_and_missing_py_target(self):
        good_wrap = _make_real_py_wrapper(self.root, "p03_good")
        other_wrap = _make_real_py_wrapper(self.root, "p03_other")
        plain_dir = self.root / "plain_dir"
        plain_dir.mkdir()

        static_bad = [
            ("top_level_dict", {"source": str(plain_dir)}, "expected non-empty list"),
            ("empty_list", [], "expected non-empty list"),
            ("missing_source", [{"target": "/opt/rsi/python"}], "Invalid mount path"),
            ("missing_target", [{"source": str(plain_dir)}], "Invalid mount path"),
            ("bad_item_type", [123], "Invalid mount entry"),
            ("target_conflict", [{"source": str(good_wrap), "target": "/opt/rsi/python"}, {"source": str(other_wrap), "target": "/opt/rsi/python/"}], "Conflicting mount target"),
        ]
        for name, content, pat in static_bad:
            with self.subTest(case=name):
                run_root = self.root / f"p03-{name}"
                base = run_root / "gpu-runtime"
                base.mkdir(parents=True)
                (base / "mounts.json").write_text(json.dumps(content), encoding="utf-8")
                pol = _write_policy(self.root, f"p03_{name}", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base)}})
                with patch.object(subprocess, "run") as mock_run:
                    with self.assertRaisesRegex(RuntimeError, pat):
                        self.cp._ensure_gpu_runtime_and_probe(run_root, str(pol), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src)
                    mock_run.assert_not_called()

        # Missing py_target: only plain_dir in mounts.json -> must fail instead of falling back to base/python/bin/python3.12
        run_no_py = self.root / "p03-no-py"
        base_no_py = run_no_py / "gpu-runtime"
        base_no_py.mkdir(parents=True)
        (base_no_py / "mounts.json").write_text(json.dumps([str(plain_dir)]), encoding="utf-8")
        pol_no_py = _write_policy(self.root, "p03_no_py", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base_no_py)}})
        with patch.object(subprocess, "run", side_effect=_local_ssh_executor()):
            with self.assertRaisesRegex(RuntimeError, "missing executable GPU Python target"):
                self.cp._ensure_gpu_runtime_and_probe(run_no_py, str(pol_no_py), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src, probe_imports=["json"])

    def test_p0_3_handles_dir_binding_trailing_slash_dedup_and_second_interpreter_failure(self):
        good_wrap = _make_real_py_wrapper(self.root, "p03_w1")
        bad_wrap = self.root / "p03_w2_bad.sh"
        bad_wrap.write_text("#!/bin/sh\necho 'boom' >&2\nexit 1\n", encoding="utf-8")
        os.chmod(bad_wrap, 0o755)

        # 1) Second interpreter fails -> must block!
        run_dual = self.root / "p03-dual-fail"
        base_dual = run_dual / "gpu-runtime"
        base_dual.mkdir(parents=True)
        (base_dual / "mounts.json").write_text(json.dumps([
            {"source": str(good_wrap), "target": "/opt/rsi/python"},
            {"source": str(bad_wrap), "target": "/opt/rsi/python3"},
        ]), encoding="utf-8")
        pol_dual = _write_policy(self.root, "p03_dual", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base_dual)}})
        seen = []
        with patch.object(subprocess, "run", side_effect=_local_ssh_executor(captured_mods=seen)):
            with self.assertRaisesRegex(RuntimeError, "import probe failed"):
                self.cp._ensure_gpu_runtime_and_probe(run_dual, str(pol_dual), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src)
        self.assertEqual([e for e, _ in seen], [str(good_wrap), str(bad_wrap)])

        # 2) Same source bound to both /opt/rsi/python/ and /opt/rsi/python3 -> probed ONCE
        run_dedup = self.root / "p03-dedup"
        base_dedup = run_dedup / "gpu-runtime"
        base_dedup.mkdir(parents=True)
        (base_dedup / "mounts.json").write_text(json.dumps([
            {"source": str(good_wrap), "target": "/opt/rsi/python/"},
            {"source": str(good_wrap), "target": "/opt/rsi/python3"},
        ]), encoding="utf-8")
        pol_dedup = _write_policy(self.root, "p03_dedup", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base_dedup)}})
        seen_dedup = []
        with patch.object(subprocess, "run", side_effect=_local_ssh_executor(captured_mods=seen_dedup)):
            res = self.cp._ensure_gpu_runtime_and_probe(run_dedup, str(pol_dedup), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src)
        self.assertTrue(res["ok"])
        self.assertEqual(len(seen_dedup), 1)

        # 3) /opt/rsi directory mount containing executable python -> recognized and probed
        opt_dir = self.root / "opt_rsi_dir"
        opt_dir.mkdir()
        (opt_dir / "python").symlink_to(good_wrap)
        run_dir_bind = self.root / "p03-opt-dir"
        base_dir_bind = run_dir_bind / "gpu-runtime"
        base_dir_bind.mkdir(parents=True)
        (base_dir_bind / "mounts.json").write_text(json.dumps([{"source": str(opt_dir), "target": "/opt/rsi"}]), encoding="utf-8")
        pol_dir_bind = _write_policy(self.root, "p03_opt_dir", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base_dir_bind)}})
        seen_dir = []
        with patch.object(subprocess, "run", side_effect=_local_ssh_executor(captured_mods=seen_dir)):
            res_dir = self.cp._ensure_gpu_runtime_and_probe(run_dir_bind, str(pol_dir_bind), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src)
        self.assertTrue(res_dir["ok"])
        self.assertEqual(len(seen_dir), 1)

    def test_p0_3_and_p2_receipt_validation_and_atexit_noise(self):
        good_wrap = _make_real_py_wrapper(self.root, "rcpt_good")

        # Stage 1 bad stdouts: empty, whitespace, {}, null
        for name, fake_out in [("empty", ""), ("whitespace", "  \n \t "), ("empty_dict", "{}\n"), ("null", "null\n")]:
            with self.subTest(stage1=name):
                run_root = self.root / f"rcpt-s1-{name}"
                base = run_root / "gpu-runtime"
                base.mkdir(parents=True)
                (base / "mounts.json").write_text(json.dumps([{"source": str(good_wrap), "target": "/opt/rsi/python"}]), encoding="utf-8")
                pol = _write_policy(self.root, f"s1_{name}", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base)}})
                with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess(["ssh"], 0, stdout=fake_out, stderr="")):
                    with self.assertRaisesRegex(RuntimeError, r"gpu03 \(zengzhitao@172\.28\.4\.3\)"):
                        self.cp._ensure_gpu_runtime_and_probe(run_root, str(pol), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src)

        # Stage 2 bad wrapper outputs (real executable wrappers printing null, {}, empty, whitespace)
        for name, body in [
            ("null_json", "#!/bin/sh\necho null\n"),
            ("dict_json", "#!/bin/sh\necho '{}'\n"),
            ("empty_out", "#!/bin/sh\nexit 0\n"),
            ("spaces_out", "#!/bin/sh\necho '   '\n"),
        ]:
            with self.subTest(stage2=name):
                bad_w = self.root / f"wrap_{name}.sh"
                bad_w.write_text(body, encoding="utf-8")
                os.chmod(bad_w, 0o755)
                run_root = self.root / f"rcpt-s2-{name}"
                base = run_root / "gpu-runtime"
                base.mkdir(parents=True)
                (base / "mounts.json").write_text(json.dumps([{"source": str(bad_w), "target": "/opt/rsi/python"}]), encoding="utf-8")
                pol = _write_policy(self.root, f"s2_{name}", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base)}})
                with patch.object(subprocess, "run", side_effect=_local_ssh_executor()):
                    with self.assertRaisesRegex(RuntimeError, r"gpu03 \(zengzhitao@172\.28\.4\.3"):
                        self.cp._ensure_gpu_runtime_and_probe(run_root, str(pol), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src)

        # Real Python wrapper with leading noise AND trailing atexit noise -> MUST PASS via __RSI_IMP__ marker!
        noisy_wrap = _make_real_py_wrapper(self.root, "noisy_py", extra_before="startup warning", extra_atexit="atexit cleanup log")
        run_noisy = self.root / "rcpt-noisy"
        base_noisy = run_noisy / "gpu-runtime"
        base_noisy.mkdir(parents=True)
        (base_noisy / "mounts.json").write_text(json.dumps([{"source": str(noisy_wrap), "target": "/opt/rsi/python"}]), encoding="utf-8")
        pol_noisy = _write_policy(self.root, "noisy", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base_noisy)}})
        seen_noisy = []
        with patch.object(subprocess, "run", side_effect=_local_ssh_executor(captured_mods=seen_noisy)):
            res = self.cp._ensure_gpu_runtime_and_probe(
                run_noisy, str(pol_noisy), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src, probe_imports="json,math"
            )
        self.assertTrue(res["ok"])
        # Also verifies P2 single-string probe_imports="json,math" is split properly (not into single characters!)
        self.assertEqual(seen_noisy, [(str(noisy_wrap), ["torch", "json", "math"])])
        self.assertEqual(res["hosts"]["gpu03"]["probed_imports"], ["torch", "json", "math"])

    # --- P1-1: Host identity, uppercase GPU03, endpoint priority, unknown host, shared base, boot Python ---

    def test_p1_1_host_identity_case_endpoint_priority_unknown_shared_base_and_boot_py(self):
        # 1) Uppercase hosts.GPU03={} works consistently in sanitize_host_env_for_run AND preflight
        run_upper = self.root / "run-upper"
        run_upper.mkdir()
        pol_upper = _write_policy(self.root, "upper", {"GPU03": {}})
        env_in = self.root / "empty_env.json"
        env_in.write_text("{}\n", encoding="utf-8")
        env_out = self.cp.sanitize_host_env_for_run(env_in, run_upper, gpu_pool_policy=str(pol_upper))
        env_doc = json.loads(env_out.read_text(encoding="utf-8"))
        pools = json.loads(env_doc["RSI_GPU_REMOTE_POOLS"])
        self.assertEqual(pools["GPU03"]["host"], "zengzhitao@172.28.4.3")
        self.assertEqual(env_doc["RSI_GPU_REMOTE_HOST"], "zengzhitao@172.28.4.3")

        # 2) Explicit endpoint overrides label: gpu03 label -> 172.28.4.52 uses GPU52 mounts (allows /mnt/disk0)
        run_ep52 = self.root / "run-ep52"
        base_ep52 = run_ep52 / "gpu-runtime"
        pol_ep52 = _write_policy(self.root, "ep52", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.52", "base": str(base_ep52)}})
        with self.assertRaisesRegex(RuntimeError, "offline_dry_run_blocked"):
            self.cp._ensure_gpu_runtime_and_probe(run_ep52, str(pol_ep52), ["/mnt/disk0/zzt/allowed-on-52"], self.tmpl, offline_dry_run=True, host_source=self.fake_host_src)

        # 3) Explicit endpoint overrides label: gpu52 label -> 172.28.4.3 uses GPU03 guard + shared boot python (not gpu52 /mnt/disk0 template!)
        tmpl_disk0 = _make_runtime_template(self.root / "t_d0", py_target="/mnt/disk0/zzt/math-d-20261114/gpu-runtime/python")
        run_ep03 = self.root / "run-ep03"
        base_ep03 = run_ep03 / "gpu-runtime"
        pol_ep03 = _write_policy(self.root, "ep03", {"gpu52": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base_ep03)}})
        with self.assertRaisesRegex(RuntimeError, "Cross-host GPU52 mount forbidden"):
            self.cp._ensure_gpu_runtime_and_probe(run_ep03, str(pol_ep03), ["/mnt/disk0/zzt/bad"], tmpl_disk0, offline_dry_run=True, host_source=self.fake_host_src)
        # Boot python link must NOT point to /mnt/disk0
        self.assertFalse(self.cp._is_gpu52_path(os.path.realpath(str(base_ep03 / "python"))))

        # 4) Custom label with user@gpu03 endpoint -> treated as gpu03
        run_ug03 = self.root / "run-ug03"
        pol_ug03 = _write_policy(self.root, "ug03", {"custom-a": {"enabled": True, "host": "user@gpu03", "base": str(run_ug03 / "gpu-runtime")}})
        with self.assertRaisesRegex(RuntimeError, "Cross-host GPU52 mount forbidden"):
            self.cp._ensure_gpu_runtime_and_probe(run_ug03, str(pol_ug03), ["/mnt/disk0/zzt/bad"], self.tmpl, offline_dry_run=True, host_source=self.fake_host_src)

        # 5) Unknown label without host endpoint -> hard error
        pol_unk = _write_policy(self.root, "unk", {"gpu03-a": {"enabled": True, "indices": None}})
        with self.assertRaisesRegex(RuntimeError, "missing host endpoint"):
            self.cp._ensure_gpu_runtime_and_probe(self.root / "run-unk", str(pol_unk), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src)

        # 6) Multiple remote hosts omitting base -> blocked before any SSH call instead of sharing run_root/gpu-runtime
        pol_multi = _write_policy(self.root, "multi", {"gpu03": {"enabled": True}, "gpu52": {"enabled": True}})
        with patch.object(subprocess, "run") as mock_run:
            with self.assertRaisesRegex(RuntimeError, "Multiple remote GPU hosts share base"):
                self.cp._ensure_gpu_runtime_and_probe(self.root / "run-multi", str(pol_multi), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src)
            mock_run.assert_not_called()

        # 7) Existing base/python symlink pointing to /mnt/disk0 on gpu03 -> blocked by cross-host guard
        run_bad_boot = self.root / "run-bad-boot"
        base_bad_boot = run_bad_boot / "gpu-runtime"
        base_bad_boot.mkdir(parents=True)
        (base_bad_boot / "python").symlink_to("/mnt/disk0/zzt/math-d-20261114/gpu-runtime/python")
        pol_bad_boot = _write_policy(self.root, "bad_boot", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base_bad_boot)}})
        with self.assertRaisesRegex(RuntimeError, "Cross-host GPU52 mount forbidden"):
            self.cp._ensure_gpu_runtime_and_probe(run_bad_boot, str(pol_bad_boot), [], self.tmpl, offline_dry_run=True, host_source=self.fake_host_src)

        # 8) Missing shared boot Python on gpu03 -> error (no fallback to /mnt/disk0 template)
        run_no_boot = self.root / "run-no-boot"
        pol_no_boot = _write_policy(self.root, "no_boot", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(run_no_boot / "gpu-runtime")}})
        orig_is_file = Path.is_file

        def _hide_shared_py312(p: Path):
            if "host-python312" in str(p):
                return False
            return orig_is_file(p)

        with patch.object(Path, "is_file", _hide_shared_py312):
            with self.assertRaisesRegex(RuntimeError, "Missing shared boot Python"):
                self.cp._ensure_gpu_runtime_and_probe(run_no_boot, str(pol_no_boot), [], tmpl_disk0, offline_dry_run=True, host_source=self.fake_host_src)
        self.assertFalse((run_no_boot / "gpu-runtime" / "python").is_symlink())

    # --- P1-2: Optional mounts, deferred write, GPU52 python non-optional, 0444 dir R_OK|X_OK ---

    def test_p1_2_optional_mounts_deferred_write_and_dir_r_x_permission(self):
        good_wrap = _make_real_py_wrapper(self.root, "opt_good")
        bad_wrap = self.root / "opt_bad.sh"
        bad_wrap.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        os.chmod(bad_wrap, 0o755)
        missing_opt = str(self.root / "optional_does_not_exist")

        # 1) Explicit optional mount pruned ONLY AFTER import succeeds
        run_opt_ok = self.root / "run-opt-ok"
        base_opt_ok = run_opt_ok / "gpu-runtime"
        base_opt_ok.mkdir(parents=True)
        (base_opt_ok / "mounts.json").write_text(json.dumps([
            {"source": missing_opt, "target": missing_opt, "optional": True},
            {"source": str(good_wrap), "target": "/opt/rsi/python"},
        ]), encoding="utf-8")
        pol_ok = _write_policy(self.root, "opt_ok", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base_opt_ok)}})
        with patch.object(subprocess, "run", side_effect=_local_ssh_executor()):
            res = self.cp._ensure_gpu_runtime_and_probe(run_opt_ok, str(pol_ok), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src)
        self.assertTrue(res["ok"])
        self.assertEqual(res["hosts"]["gpu03"]["skipped_missing_optional_mounts"], [missing_opt])
        self.assertEqual(json.loads((base_opt_ok / "mounts.json").read_text(encoding="utf-8")), [{"source": str(good_wrap), "target": "/opt/rsi/python"}])

        # 2) If Stage 2 import fails, mounts.json is NOT mutated
        run_opt_fail = self.root / "run-opt-fail"
        base_opt_fail = run_opt_fail / "gpu-runtime"
        base_opt_fail.mkdir(parents=True)
        orig_doc = [
            {"source": missing_opt, "target": missing_opt, "optional": True},
            {"source": str(bad_wrap), "target": "/opt/rsi/python"},
        ]
        (base_opt_fail / "mounts.json").write_text(json.dumps(orig_doc), encoding="utf-8")
        pol_fail = _write_policy(self.root, "opt_fail", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base_opt_fail)}})
        with patch.object(subprocess, "run", side_effect=_local_ssh_executor()):
            with self.assertRaisesRegex(RuntimeError, "import probe failed"):
                self.cp._ensure_gpu_runtime_and_probe(run_opt_fail, str(pol_fail), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src)
        self.assertEqual(json.loads((base_opt_fail / "mounts.json").read_text(encoding="utf-8")), orig_doc)

        # 3) Missing GPU52 Python wrapper cannot be silently pruned as optional
        run_52_miss = self.root / "run-52-miss-py"
        base_52_miss = run_52_miss / "gpu-runtime"
        pol_52_miss = _write_policy(self.root, "52_miss", {"gpu52": {"enabled": True, "host": "zengzhitao@172.28.4.52", "base": str(base_52_miss)}})
        miss_py = "/mnt/disk3/zengzhitao/rsi-v3-sprint-20261123/enveda_r3/common/gpu-runtime/enveda-gpu52-python"
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess(["ssh"], 0, stdout=f'__RSI_PROBE__{{"missing":["{miss_py}"],"conflicts":[],"py_target":null,"py_targets":[]}}\n', stderr="")):
            with self.assertRaisesRegex(RuntimeError, "required mounts missing"):
                self.cp._ensure_gpu_runtime_and_probe(run_52_miss, str(pol_52_miss), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src)

        # 4) 0444 directory (readable but no X_OK search bit) -> permission_denied
        noexec_dir = self.root / "dir_0444"
        noexec_dir.mkdir()
        os.chmod(noexec_dir, 0o444)
        self.addCleanup(lambda: os.chmod(noexec_dir, 0o700))
        run_0444 = self.root / "run-0444"
        base_0444 = run_0444 / "gpu-runtime"
        base_0444.mkdir(parents=True)
        (base_0444 / "mounts.json").write_text(json.dumps([
            str(noexec_dir),
            {"source": str(good_wrap), "target": "/opt/rsi/python"},
        ]), encoding="utf-8")
        pol_0444 = _write_policy(self.root, "0444", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base_0444)}})
        if os.access(noexec_dir, os.R_OK | os.X_OK):
            # Running with DAC_OVERRIDE (e.g. root): inject os.access denial inside probe subprocess
            site_dac = self.root / "dac_site"
            site_dac.mkdir()
            (site_dac / "sitecustomize.py").write_text(
                f"import os; _orig = os.access; os.access = lambda p, m, **k: False if str(p) == {str(noexec_dir)!r} and (m & os.X_OK) else _orig(p, m, **k)\n",
                encoding="utf-8",
            )
            env_ovr = {**os.environ, "PYTHONPATH": str(site_dac)}
        else:
            env_ovr = None
        with patch.object(subprocess, "run", side_effect=_local_ssh_executor(env_override=env_ovr)):
            with self.assertRaisesRegex(RuntimeError, "permission_denied"):
                self.cp._ensure_gpu_runtime_and_probe(run_0444, str(pol_0444), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src)

        # 5) 0000 locked parent dir (PermissionError on os.stat), 0644 non-exec /opt/rsi/python, and missing import
        locked_parent = self.root / "locked_parent_0000"
        locked_parent.mkdir()
        nested = locked_parent / "child"
        nested.mkdir()
        os.chmod(locked_parent, 0o000)
        self.addCleanup(lambda: os.chmod(locked_parent, 0o700))
        if not os.access(locked_parent, os.X_OK):
            run_lock = self.root / "run-locked"
            base_lock = run_lock / "gpu-runtime"
            base_lock.mkdir(parents=True)
            (base_lock / "mounts.json").write_text(json.dumps([str(nested), {"source": str(good_wrap), "target": "/opt/rsi/python"}]), encoding="utf-8")
            pol_lock = _write_policy(self.root, "lock", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base_lock)}})
            with patch.object(subprocess, "run", side_effect=_local_ssh_executor()):
                with self.assertRaisesRegex(RuntimeError, "permission_denied"):
                    self.cp._ensure_gpu_runtime_and_probe(run_lock, str(pol_lock), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src)

        non_exec = self.root / "non_exec_py.sh"
        non_exec.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        os.chmod(non_exec, 0o644)
        run_noexec = self.root / "run-noexec-py"
        base_noexec = run_noexec / "gpu-runtime"
        base_noexec.mkdir(parents=True)
        (base_noexec / "mounts.json").write_text(json.dumps([{"source": str(non_exec), "target": "/opt/rsi/python"}]), encoding="utf-8")
        pol_noexec = _write_policy(self.root, "noexec", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base_noexec)}})
        with patch.object(subprocess, "run", side_effect=_local_ssh_executor()):
            with self.assertRaisesRegex(RuntimeError, "permission_denied"):
                self.cp._ensure_gpu_runtime_and_probe(run_noexec, str(pol_noexec), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src)

        run_miss_mod = self.root / "run-miss-mod"
        base_miss_mod = run_miss_mod / "gpu-runtime"
        base_miss_mod.mkdir(parents=True)
        (base_miss_mod / "mounts.json").write_text(json.dumps([{"source": str(good_wrap), "target": "/opt/rsi/python"}]), encoding="utf-8")
        pol_miss_mod = _write_policy(self.root, "miss_mod", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base_miss_mod)}})
        with patch.object(subprocess, "run", side_effect=_local_ssh_executor()):
            with self.assertRaisesRegex(RuntimeError, "missing required imports"):
                self.cp._ensure_gpu_runtime_and_probe(
                    run_miss_mod, str(pol_miss_mod), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src,
                    probe_imports=["definitely_nonexistent_pkg_xyz_2026"],
                )

    # --- P1-3: enveda-gpu03-python runtime dependency closure ---

    def test_p1_3_enveda_gpu03_python_requires_runtime_dependency_closure(self):
        g03_py = "/mnt/disk3/zengzhitao/rsi-competition-20261126/gpu03-wave-20261128/shared-runtime/enveda-gpu03-python"
        # Missing all deps
        run_miss_all = self.root / "run-g03-miss-deps"
        base_miss_all = run_miss_all / "gpu-runtime"
        base_miss_all.mkdir(parents=True)
        (base_miss_all / "mounts.json").write_text(json.dumps([
            {"source": g03_py, "target": "/opt/rsi/python"},
        ]), encoding="utf-8")
        pol_all = _write_policy(self.root, "g03_miss_all", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base_miss_all)}})
        with self.assertRaisesRegex(RuntimeError, "Missing enveda-gpu03-python dependency mounts"):
            self.cp._ensure_gpu_runtime_and_probe(run_miss_all, str(pol_all), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src)

        # Missing one dep (enveda-extra-site)
        run_miss_one = self.root / "run-g03-miss-one"
        base_miss_one = run_miss_one / "gpu-runtime"
        base_miss_one.mkdir(parents=True)
        partial = [*self.cp._GPU03_DEPS[:-1], {"source": g03_py, "target": "/opt/rsi/python"}]
        (base_miss_one / "mounts.json").write_text(json.dumps(partial), encoding="utf-8")
        pol_one = _write_policy(self.root, "g03_miss_one", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base_miss_one)}})
        with self.assertRaisesRegex(RuntimeError, "enveda-extra-site"):
            self.cp._ensure_gpu_runtime_and_probe(run_miss_one, str(pol_one), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src)

    # --- P2: Shell quoting with apostrophe in base path (O'Brien) ---

    def test_p2_shell_quoting_handles_apostrophe_in_base_path(self):
        good_wrap = _make_real_py_wrapper(self.root, "obrien_py")
        run_root = self.root / "O'Brien"
        base = run_root / "gpu-runtime"
        base.mkdir(parents=True)
        (base / "mounts.json").write_text(json.dumps([{"source": str(good_wrap), "target": "/opt/rsi/python"}]), encoding="utf-8")
        pol = _write_policy(self.root, "obrien", {"gpu03": {"enabled": True, "host": "zengzhitao@172.28.4.3", "base": str(base)}})
        cmds = []
        with patch.object(subprocess, "run", side_effect=_local_ssh_executor(captured_cmds=cmds)):
            res = self.cp._ensure_gpu_runtime_and_probe(run_root, str(pol), [], self.tmpl, offline_dry_run=False, host_source=self.fake_host_src)
        self.assertTrue(res["ok"])
        self.assertEqual(len(cmds), 2)
        self.assertIn("O", cmds[0])


if __name__ == "__main__":
    unittest.main()
