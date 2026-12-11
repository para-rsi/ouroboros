"""Phase 2 Step 2.2 unit tests for mountinfo, namespace RO hardening, gpu52_job disk4, gpu_sched, sitecustomize, and pool_ctl."""
from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rsi_ml import mountinfo as mi


def _load(name: str, rel: str, env: dict | None = None):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(os.environ, env or {}, clear=False):
        spec.loader.exec_module(mod)
    return mod


SAMPLE_REMOTE_MOUNTINFO = "\n".join([
    "25 1 259:1 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p1 rw",
    "110 25 0:42 / /mnt/disk3/zengzhitao rw,noatime shared:10 - nfs4 172.28.4.16:/mnt/disk3/zengzhitao rw,vers=4.2",
    "111 25 0:43 / /mnt/zt/disk4 rw,noatime shared:11 - nfs4 172.28.4.16:/mnt/disk4/zengzhitao rw,vers=4.2",
    "112 25 259:2 /zengzhitao /mnt/zt/local rw,relatime shared:12 - ext4 /dev/nvme1n1 rw",
    "113 25 0:50 / /mnt/auto_stub rw,relatime shared:13 - autofs systemd-1 rw",
    r"114 25 259:3 / /mnt/with\040space\011tab\134040dir ro,nosuid,nodev,noexec,noatime shared:14 - ext4 /dev/nvme2n1 ro",
    # Overmount on /mnt/over: first rw ext4, second ro nfs4 (last entry must win!)
    "115 25 259:4 / /mnt/over rw,relatime shared:15 - ext4 /dev/nvme3n1 rw",
    "116 115 0:55 / /mnt/over ro,noatime shared:16 - nfs4 172.28.4.16:/mnt/over ro",
]) + "\n"

SAMPLE_GPU16_MOUNTINFO = "\n".join([
    "25 1 253:0 / / rw,relatime shared:1 - ext4 /dev/mapper/root rw",
    "113 25 259:2 / /mnt/disk1 rw,relatime shared:59 - ext4 /dev/nvme1n1 rw",
    "178 25 259:1 / /mnt/disk3 rw,relatime shared:61 - ext4 /dev/nvme3n1 rw",
    "33172 25 259:0 / /mnt/disk4 rw,relatime shared:57 - ext4 /dev/nvme0n1 rw",
    "3051 25 259:0 /zengzhitao /mnt/zt/disk4 rw,relatime shared:57 - ext4 /dev/nvme0n1 rw",
    "2331 25 259:0 /zengzhitao-local /mnt/zt/local rw,relatime shared:57 - ext4 /dev/nvme0n1 rw",
]) + "\n"


def _can_unshare_userns() -> bool:
    try:
        p = subprocess.run(
            ["unshare", "--user", "--map-root-user", "--mount", "/bin/true"],
            capture_output=True,
            timeout=5,
        )
        return p.returncode == 0
    except OSError:
        return False


class MountinfoAndAnchorTests(unittest.TestCase):
    def test_octal_unescape_single_pass_and_longest_prefix_overmount(self):
        self.assertEqual(mi.unescape_mountinfo_field(r"/mnt/a\040b\011c\012d\134e"), "/mnt/a b\tc\nd\\e")
        # Single-pass: \134040 must become \040, NOT a space!
        self.assertEqual(mi.unescape_mountinfo_field(r"/mnt/lit\134040space"), r"/mnt/lit\040space")
        entries = mi.parse_mountinfo(SAMPLE_REMOTE_MOUNTINFO)
        spaced = mi.find_mount_for_path("/mnt/with space\ttab\\040dir/file.txt", entries)
        self.assertIsNotNone(spaced)
        self.assertEqual(spaced.mount_point, "/mnt/with space\ttab\\040dir")
        self.assertTrue(spaced.is_ro)
        # Overmount: last entry wins
        over = mi.find_mount_for_path("/mnt/over/sub", entries)
        self.assertEqual(over.fs_type, "nfs4")
        self.assertTrue(over.is_ro)

    def test_remote_and_gpu16_anchor_fail_closed_validation(self):
        rem_entries = mi.parse_mountinfo(SAMPLE_REMOTE_MOUNTINFO)
        # Valid remote NFS & remote local anchors
        e_d3 = mi.validate_anchor("/mnt/disk3/zengzhitao/run1", role="remote_nfs", entries=rem_entries, check_access=False)
        self.assertEqual(e_d3.fs_type, "nfs4")
        e_d4 = mi.validate_anchor("/mnt/zt/disk4/archive", role="remote_nfs", entries=rem_entries, check_access=False)
        self.assertEqual(e_d4.fs_type, "nfs4")
        e_loc = mi.validate_anchor(
            "/mnt/zt/local/runtimes", role="remote_local", entries=rem_entries, check_access=False, expected_mountpoint="/mnt/zt/local"
        )
        self.assertEqual(e_loc.fs_type, "ext4")

        # Fail-closed: nofail empty dir falling back to '/'
        with self.assertRaisesRegex(RuntimeError, "NOT mounted"):
            mi.validate_anchor("/mnt/disk0/empty_nofail", role="remote_local", entries=rem_entries, check_access=False)
        with self.assertRaisesRegex(RuntimeError, "NOT mounted"):
            mi.validate_anchor("/mnt/unmounted_nfs", role="remote_nfs", entries=rem_entries, check_access=False)
        # Fail-closed: autofs placeholder
        with self.assertRaisesRegex(RuntimeError, "autofs"):
            mi.validate_anchor("/mnt/auto_stub/data", role="remote_nfs", entries=rem_entries, check_access=False)
        # Fail-closed: local path resolved to NFS
        with self.assertRaisesRegex(RuntimeError, "disallowed fstype='nfs4'"):
            mi.validate_anchor("/mnt/zt/disk4/runtimes", role="remote_local", entries=rem_entries, check_access=False)
        # Fail-closed: NFS anchor backed by local ext4
        with self.assertRaisesRegex(RuntimeError, "expected nfs/nfs4"):
            mi.validate_anchor("/mnt/zt/local/fake", role="remote_nfs", entries=rem_entries, check_access=False)

        # GPU16 ext4 non-recursive bind mounts
        g16_entries = mi.parse_mountinfo(SAMPLE_GPU16_MOUNTINFO)
        self.assertEqual(
            mi.validate_anchor("/mnt/zt/disk4", role="gpu16_bind", entries=g16_entries, check_access=False, expected_mountpoint="/mnt/zt/disk4").root,
            "/zengzhitao",
        )
        self.assertEqual(
            mi.validate_anchor("/mnt/zt/local/runtimes", role="gpu16_bind", entries=g16_entries, check_access=False, expected_mountpoint="/mnt/zt/local").root,
            "/zengzhitao-local",
        )
        # Missing independent mountpoint on GPU16 (nested inside /mnt/disk4 instead of /mnt/zt/local) -> fail-closed
        with self.assertRaisesRegex(RuntimeError, "not independently mounted"):
            mi.validate_anchor("/mnt/disk4/zengzhitao-local", role="gpu16_bind", entries=g16_entries, check_access=False, expected_mountpoint="/mnt/zt/local")

    def test_gpu16_live_zt_mounts_pass_if_present(self):
        if Path("/mnt/zt/local").exists() and Path("/mnt/zt/disk4").exists():
            mi.validate_anchor("/mnt/zt/disk4", role="gpu16_bind", expected_mountpoint="/mnt/zt/disk4", expected_root="/zengzhitao", check_access=True)
            mi.validate_anchor("/mnt/zt/local", role="gpu16_bind", expected_mountpoint="/mnt/zt/local", expected_root="/zengzhitao-local", check_access=True)

    def test_exact_mountinfo_anchors_phase1b_cancelled_and_gpu81_xfs(self):
        # Phase 1B cancelled: GPU52 has whole-disk NFS 172.28.4.16:/mnt/disk3 at /mnt/disk3
        gpu52_whole_mi = "\n".join([
            "25 1 259:1 / / rw,relatime - ext4 /dev/nvme0 rw",
            "110 25 0:42 / /mnt/disk3 rw,noatime - nfs4 172.28.4.16:/mnt/disk3 rw,vers=4.2",
            "111 25 0:43 / /mnt/zt/disk4 rw,noatime - nfs4 172.28.4.16:/mnt/disk4/zengzhitao/ rw,vers=4.2",
            "112 25 259:2 /zengzhitao /mnt/zt/local rw,relatime - xfs /dev/nvme1 rw",
        ]) + "\n"
        entries_52 = mi.parse_mountinfo(gpu52_whole_mi)

        # GPU52 accepts whole-disk /mnt/disk3 compat with mount_scope='whole_disk_gpu52_compat'
        e52 = mi.validate_path_anchor("/mnt/disk3/zengzhitao/run1", is_remote=True, host_label="gpu52", entries=entries_52, check_access=False)
        self.assertEqual(e52.mount_scope, "whole_disk_gpu52_compat")
        self.assertEqual(e52.mount_point, "/mnt/disk3")

        # GPU03 & GPU81 MUST REJECT whole-disk /mnt/disk3 (require scoped /mnt/disk3/zengzhitao)!
        for strict_host in ("gpu03", "gpu81"):
            with self.subTest(host=strict_host):
                with self.assertRaisesRegex(RuntimeError, "mismatch"):
                    mi.validate_path_anchor("/mnt/disk3/zengzhitao/run1", is_remote=True, host_label=strict_host, entries=entries_52, check_access=False)

        # GPU81 /mnt/zt/local on xfs MUST be accepted; /mnt/zt/disk4 with trailing slash normalized MUST pass
        e81_loc = mi.validate_path_anchor("/mnt/zt/local/runtimes", is_remote=True, host_label="gpu81", entries=entries_52, check_access=False)
        self.assertEqual(e81_loc.fs_type, "xfs")
        e81_d4 = mi.validate_path_anchor("/mnt/zt/disk4/archive", is_remote=True, host_label="gpu81", entries=entries_52, check_access=False)
        self.assertEqual(e81_d4.mount_scope, "scoped")

        # Wrong NFS server IP or wrong export -> fail-closed
        bad_src_mi = mi.parse_mountinfo(
            "25 1 259:1 / / rw,relatime - ext4 /dev/nvme0 rw\n"
            "110 25 0:42 / /mnt/disk3/zengzhitao rw,noatime - nfs4 10.0.0.99:/mnt/disk3/zengzhitao rw\n"
            "111 25 0:43 / /mnt/zt/disk4 rw,noatime - nfs4 172.28.4.16:/mnt/disk4 rw\n"
        )
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            mi.validate_path_anchor("/mnt/disk3/zengzhitao/run1", is_remote=True, host_label="gpu03", entries=bad_src_mi, check_access=False)
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            mi.validate_path_anchor("/mnt/zt/disk4/sub", is_remote=True, host_label="gpu52", entries=bad_src_mi, check_access=False)

        # GPU16 wrong bind root -> fail-closed
        bad_g16_mi = mi.parse_mountinfo(
            "25 1 253:0 / / rw,relatime - ext4 /dev/mapper/root rw\n"
            "3051 25 259:0 /wrong-root /mnt/zt/disk4 rw,relatime - ext4 /dev/nvme0 rw\n"
            "2331 25 259:0 /wrong-local /mnt/zt/local rw,relatime - ext4 /dev/nvme0 rw\n"
        )
        with self.assertRaisesRegex(RuntimeError, "wrong mountinfo root"):
            mi.validate_path_anchor("/mnt/zt/disk4/x", is_remote=False, host_label="gpu16", entries=bad_g16_mi, check_access=False)
        with self.assertRaisesRegex(RuntimeError, "wrong mountinfo root"):
            mi.validate_path_anchor("/mnt/zt/local/runtimes", is_remote=False, host_label="gpu16", entries=bad_g16_mi, check_access=False)


class NamespaceHardeningTests(unittest.TestCase):
    def _namespaces(self):
        return [
            ("remote-runtime/namespace.py", _load("ns_remote_p2", "remote-runtime/namespace.py")),
            ("control/housing-v3-ds41-20261023/ds41_namespace.py", _load("ns_ds41_p2", "control/housing-v3-ds41-20261023/ds41_namespace.py")),
        ]

    def test_mount_uses_nonrecursive_bind_for_leaf_and_recursive_ro_with_locked_flags_for_submounts(self):
        for name, ns in self._namespaces():
            with self.subTest(module=name), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                src_leaf = root / "leaf_src"
                src_leaf.mkdir()
                tgt_leaf = root / "rootfs" / "leaf_tgt"
                mi_file = root / "mountinfo"
                mi_file.write_text("25 1 259:1 / / rw,relatime - ext4 /dev/nvme0 rw\n", encoding="utf-8")

                calls = []
                def fake_run_leaf(cmd, **kwargs):
                    calls.append(cmd)
                    if cmd[:2] == ["mount", "--bind"]:
                        mi_file.write_text(
                            "25 1 259:1 / / rw,relatime - ext4 /dev/nvme0 rw\n"
                            f"30 25 259:1 /leaf {tgt_leaf} rw,nosuid,nodev,noatime - ext4 /dev/nvme0 rw\n",
                            encoding="utf-8",
                        )
                    elif cmd[:2] == ["mount", "-o"]:
                        mi_file.write_text(
                            "25 1 259:1 / / rw,relatime - ext4 /dev/nvme0 rw\n"
                            f"30 25 259:1 /leaf {tgt_leaf} ro,nosuid,nodev,noatime - ext4 /dev/nvme0 rw\n",
                            encoding="utf-8",
                        )
                    return SimpleNamespace(returncode=0, stdout="", stderr="")

                ns.mount(src_leaf, tgt_leaf, readonly=True, mountinfo_path=mi_file, run_fn=fake_run_leaf)
                self.assertEqual(calls[0][:2], ["mount", "--bind"])
                self.assertEqual(calls[1], ["mount", "-o", "remount,bind,ro,nosuid,nodev,noatime", str(tgt_leaf)])

                # Parent WITH descendant submount -> uses --rbind and remounts BOTH submount and parent preserving MNT_LOCKED flags
                src_parent = root / "parent_src"
                (src_parent / "child sub").mkdir(parents=True)
                tgt_parent = root / "rootfs" / "parent_tgt"
                tgt_child = tgt_parent / "child sub"
                mi_file.write_text(
                    "25 1 259:1 / / rw,relatime - ext4 /dev/nvme0 rw\n"
                    f"40 25 259:2 / {str(src_parent / 'child sub').replace(' ', r'\040')} rw,nosuid,nodev,noexec,relatime - tmpfs tmpfs rw\n",
                    encoding="utf-8",
                )
                sub_calls = []
                def fake_run_sub(cmd, **kwargs):
                    sub_calls.append(cmd)
                    if cmd[:2] == ["mount", "--rbind"]:
                        mi_file.write_text(
                            "25 1 259:1 / / rw,relatime - ext4 /dev/nvme0 rw\n"
                            f"50 25 259:1 /p {tgt_parent} rw,relatime - ext4 /dev/nvme0 rw\n"
                            f"51 50 259:2 / {str(tgt_child).replace(' ', r'\040')} rw,nosuid,nodev,noexec,relatime - tmpfs tmpfs rw\n",
                            encoding="utf-8",
                        )
                    elif cmd[:2] == ["mount", "-o"]:
                        cur = mi_file.read_text(encoding="utf-8")
                        mp_esc = cmd[3].replace(" ", r"\040")
                        lines = []
                        for ln in cur.splitlines():
                            if f" {mp_esc} rw," in ln:
                                ln = ln.replace(f" {mp_esc} rw,", f" {mp_esc} ro,")
                            lines.append(ln)
                        mi_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    return SimpleNamespace(returncode=0, stdout="", stderr="")

                ns.mount(src_parent, tgt_parent, readonly=True, mountinfo_path=mi_file, run_fn=fake_run_sub)
                self.assertEqual(sub_calls[0][:2], ["mount", "--rbind"])
                self.assertEqual(sub_calls[1], ["mount", "-o", "remount,bind,ro,nosuid,nodev,noexec,relatime", str(tgt_child)])
                self.assertEqual(sub_calls[2], ["mount", "-o", "remount,bind,ro,relatime", str(tgt_parent)])

                # Fail-closed if a submount remount returns non-zero (e.g. EPERM)
                def fake_run_fail(cmd, **kwargs):
                    if cmd[:2] == ["mount", "--rbind"]:
                        mi_file.write_text(
                            "25 1 259:1 / / rw,relatime - ext4 /dev/nvme0 rw\n"
                            f"50 25 259:1 /p {tgt_parent} rw,relatime - ext4 /dev/nvme0 rw\n"
                            f"51 50 259:2 / {str(tgt_child).replace(' ', r'\040')} rw,nosuid,nodev - tmpfs tmpfs rw\n",
                            encoding="utf-8",
                        )
                        return SimpleNamespace(returncode=0, stdout="", stderr="")
                    return SimpleNamespace(returncode=32, stdout="", stderr="Operation not permitted")

                mi_file.write_text(
                    "25 1 259:1 / / rw,relatime - ext4 /dev/nvme0 rw\n"
                    f"40 25 259:2 / {str(src_parent / 'child sub').replace(' ', r'\040')} rw,nosuid,nodev - tmpfs tmpfs rw\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(RuntimeError, "Failed to remount readonly mount"):
                    ns.mount(src_parent, tgt_parent, readonly=True, mountinfo_path=mi_file, run_fn=fake_run_fail)

    def test_verify_sandbox_mounts_enforces_ro_descendants_and_rw_workspace(self):
        for name, ns in self._namespaces():
            with self.subTest(module=name), tempfile.TemporaryDirectory() as td:
                mi_file = Path(td) / "mountinfo"
                mi_file.write_text(
                    "1 0 0:1 / / ro,relatime - tmpfs tmpfs rw\n"
                    "2 1 0:2 / /work rw,relatime - ext4 /dev/nvme0 rw\n"
                    "3 1 0:3 / /ro_dir ro,relatime - ext4 /dev/nvme1 ro\n"
                    "4 3 0:4 / /ro_dir/sub ro,nosuid,nodev - tmpfs tmpfs rw\n",
                    encoding="utf-8",
                )
                fake_statvfs = lambda p: SimpleNamespace(f_flag=0 if p == "/work" else os.ST_RDONLY)
                ns.verify_sandbox_mounts(["/ro_dir"], ["/work"], mountinfo_path=mi_file, statvfs_fn=fake_statvfs)

                # Writable descendant leaked under /ro_dir -> MUST fail-closed!
                mi_file.write_text(
                    "1 0 0:1 / / ro,relatime - tmpfs tmpfs rw\n"
                    "2 1 0:2 / /work rw,relatime - ext4 /dev/nvme0 rw\n"
                    "3 1 0:3 / /ro_dir ro,relatime - ext4 /dev/nvme1 ro\n"
                    "4 3 0:4 / /ro_dir/sub rw,nosuid,nodev - tmpfs tmpfs rw\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(RuntimeError, "writable descendant mount"):
                    ns.verify_sandbox_mounts(["/ro_dir"], ["/work"], mountinfo_path=mi_file, statvfs_fn=fake_statvfs)

                # Declared writable path actually ST_RDONLY -> MUST fail-closed!
                with self.assertRaisesRegex(RuntimeError, "read-only"):
                    ns.verify_sandbox_mounts(["/ro_dir"], ["/work"], mountinfo_path=mi_file, statvfs_fn=lambda p: SimpleNamespace(f_flag=os.ST_RDONLY))

    def test_python_backing_prefixes_handles_zt_local_runtimes_wrapper_and_toolchains(self):
        for name, ns in self._namespaces():
            with self.subTest(module=name), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                rootfs = root / "rootfs"
                # 1) Wrapper mounted at /opt/rsi/python pointing to fake host /tmp/.../runtimes/ml-py311
                host_rt = root / "zt_local" / "runtimes"
                tc_py = host_rt / "python-toolchains" / "cpython-3.11.11" / "bin" / "python3.11"
                tc_py.parent.mkdir(parents=True)
                tc_py.write_text("#!/bin/sh\n", encoding="utf-8")
                venv_bin = host_rt / "ml-py311" / "bin"
                venv_bin.mkdir(parents=True)
                (host_rt / "ml-py311" / "pyvenv.cfg").write_text(f"home = {tc_py.parent}\n", encoding="utf-8")
                (venv_bin / "python").symlink_to("python3")
                (venv_bin / "python3").symlink_to(tc_py)

                opt_rsi = rootfs / "opt" / "rsi"
                opt_rsi.mkdir(parents=True)
                (opt_rsi / "python").write_text(
                    f'#!/usr/bin/env bash\n_RT="{host_rt / "ml-py311"}"\nexec "${{_RT}}/bin/python" "$@"\n',
                    encoding="utf-8",
                )
                found = ns.python_backing_prefixes("/opt/rsi", rootfs, str(root / "work"))
                self.assertIn(host_rt / "ml-py311", found)
                self.assertIn(host_rt / "python-toolchains" / "cpython-3.11.11", found)

                # 2) Once single-prefix /runtimes is mounted inside rootfs -> no redundant prefixes needed
                in_root_venv = rootfs / str(venv_bin / "python").lstrip("/")
                in_root_tc = rootfs / str(tc_py).lstrip("/")
                in_root_tc.parent.mkdir(parents=True)
                in_root_tc.write_text("#!/bin/sh\n", encoding="utf-8")
                in_root_venv.parent.mkdir(parents=True)
                (in_root_venv.parent / "python").symlink_to("python3")
                (in_root_venv.parent / "python3").symlink_to(tc_py)
                self.assertEqual(ns.python_backing_prefixes("/opt/rsi", rootfs, str(root / "work")), [])

    @unittest.skipUnless(_can_unshare_userns(), "Requires Linux rootless user namespaces")
    def test_real_userns_recursive_ro_remount_blocks_submount_write_penetration(self):
        script = (
            "import importlib.util, os, subprocess, tempfile\n"
            "from pathlib import Path\n"
            f"spec = importlib.util.spec_from_file_location('ns', {str(ROOT / 'remote-runtime/namespace.py')!r})\n"
            "ns = importlib.util.module_from_spec(spec); spec.loader.exec_module(ns)\n"
            "subprocess.run(['mount', '--make-rprivate', '/'], check=True)\n"
            "d = Path(tempfile.mkdtemp())\n"
            "parent = d / 'parent'; sub = parent / 'sub dir'; sub.mkdir(parents=True)\n"
            "subprocess.run(['mount', '-t', 'tmpfs', '-o', 'size=4M,nosuid,nodev', 'tmpfs', str(sub)], check=True)\n"
            "root = d / 'root'; root.mkdir()\n"
            "subprocess.run(['mount', '-t', 'tmpfs', '-o', 'size=16M', 'tmpfs', str(root)], check=True)\n"
            "tgt = root / 'ro_tree'\n"
            "ns.mount(parent, tgt, readonly=True)\n"
            "assert os.statvfs(tgt).f_flag & os.ST_RDONLY\n"
            "assert os.statvfs(tgt / 'sub dir').f_flag & os.ST_RDONLY\n"
            "try:\n"
            "  (tgt / 'sub dir' / 'escape.txt').write_text('pwn')\n"
            "  raise AssertionError('write to descendant submount unexpectedly succeeded')\n"
            "except OSError as e:\n"
            "  assert e.errno == 30, e\n"
            "rw = root / 'work'; rw.mkdir()\n"
            "ns.verify_sandbox_mounts([str(tgt)], [str(rw)])\n"
            "print('USERNS_OK')\n"
        )
        proc = subprocess.run(
            ["unshare", "--user", "--map-root-user", "--mount", sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("USERNS_OK", proc.stdout)

    @unittest.skipUnless(_can_unshare_userns(), "Requires Linux rootless user namespaces")
    def test_real_userns_drop_capabilities_blocks_ro_remount_escape(self):
        """P0-1 regression: dropping userns capabilities prevents payload from running mount -o remount,bind,rw."""
        for rel in ("remote-runtime/namespace.py", "control/housing-v3-ds41-20261023/ds41_namespace.py"):
            with self.subTest(module=rel):
                script = (
                    "import importlib.util, os, subprocess, tempfile\n"
                    "from pathlib import Path\n"
                    f"spec = importlib.util.spec_from_file_location('ns', {str(ROOT / rel)!r})\n"
                    "ns = importlib.util.module_from_spec(spec); spec.loader.exec_module(ns)\n"
                    "subprocess.run(['mount', '--make-rprivate', '/'], check=True)\n"
                    "d = Path(tempfile.mkdtemp())\n"
                    "src = d / 'rw_src'; src.mkdir()\n"
                    "subprocess.run(['mount', '-t', 'tmpfs', '-o', 'size=4M', 'tmpfs', str(src)], check=True)\n"
                    "root = d / 'root'; root.mkdir()\n"
                    "subprocess.run(['mount', '-t', 'tmpfs', '-o', 'size=16M', 'tmpfs', str(root)], check=True)\n"
                    "tgt = root / 'ro_tgt'\n"
                    "ns.mount(src, tgt, readonly=True)\n"
                    "ns._drop_capabilities()\n"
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
                    "print('CAP_DROP_OK')\n"
                )
                proc = subprocess.run(
                    ["unshare", "--user", "--map-root-user", "--mount", sys.executable, "-c", script],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
                self.assertIn("CAP_DROP_OK", proc.stdout)


class Gpu52JobDisk4AndGpuSchedTests(unittest.TestCase):
    def test_gpu52_job_disk4_default_denied_and_controlled_subdir_whitelist(self):
        worker = _load("gpu52_job_p2", "remote-runtime/gpu52_job.py")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = root / "runtime"
            base.mkdir()
            (base / "mounts.json").write_text("[]", encoding="utf-8")
            d4 = root / "disk4"
            d4.mkdir()
            (base / "deployment.json").write_text(json.dumps({"disk4_writable_allowlist": ["archive-runs"]}), encoding="utf-8")

            # 1) Default: strictly workspace writable, no disk4
            req = {
                "cid": "fixture", "name": "job-def", "op": "start",
                "gpu": "0", "gpu_limit_mib": 1024, "deadline_epoch": time.time() + 60,
                "command": ["/usr/bin/python3", "train.py"],
            }
            with patch.object(worker, "BASE", base), patch.object(worker, "status", return_value={"ActiveState": "active"}), \
                 patch.object(worker.subprocess, "run", return_value=SimpleNamespace(returncode=0)), \
                 patch.dict(os.environ, {"RSI_DISK4_ROOT": str(d4)}):
                rep = worker.handle(req)
            self.assertTrue(rep["ok"])
            job = json.loads((base / "jobs/fixture/job-def.json").read_text(encoding="utf-8"))
            self.assertEqual(job["writable"], [str(base / "workspaces/fixture")])

            # 2) Explicit whitelisted subdir -> allowed and created
            req_ok = {**req, "name": "job-d4ok", "disk4_writable_subdirs": ["archive-runs/enveda-r6"]}
            with patch.object(worker, "BASE", base), patch.object(worker, "status", return_value={"ActiveState": "active"}), \
                 patch.object(worker.subprocess, "run", return_value=SimpleNamespace(returncode=0)), \
                 patch.dict(os.environ, {"RSI_DISK4_ROOT": str(d4)}):
                rep_ok = worker.handle(req_ok)
            self.assertTrue(rep_ok["ok"])
            job_ok = json.loads((base / "jobs/fixture/job-d4ok.json").read_text(encoding="utf-8"))
            self.assertIn(str(d4 / "archive-runs/enveda-r6"), job_ok["writable"])

            # 3) Whole-disk /mnt/zt/disk4, '.', '..', non-allowlisted subdir, symlink escape -> ALL rejected!
            for bad in [[str(d4)], ["."], ["archive-runs/../escape"], ["unlisted-dir"]]:
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        worker.resolve_disk4_writable_mounts(
                            {"disk4_writable_subdirs": bad}, {}, {"disk4_writable_allowlist": ["archive-runs"]}, disk4_root=str(d4)
                        )
            esc_target = root / "outside"
            esc_target.mkdir()
            (d4 / "archive-runs" / "sym").symlink_to(esc_target)
            with self.assertRaisesRegex(ValueError, "Symlink"):
                worker.resolve_disk4_writable_mounts(
                    {"disk4_writable_subdirs": ["archive-runs/sym/sub"]}, {}, {"disk4_writable_allowlist": ["archive-runs"]}, disk4_root=str(d4)
                )

            # 4) P0-2: Missing or empty deployment allowlist MUST fail-closed and MUST NOT mkdir!
            for dep_cfg in ({}, {"disk4_writable_allowlist": []}, {"allowed_disk4_subdirs": []}):
                for field in ("disk4_writable_subdirs", "writable_archive_paths"):
                    target_sub = d4 / "should-not-exist-dir"
                    with self.subTest(dep_cfg=dep_cfg, field=field):
                        with patch.dict(os.environ, {"RSI_DISK4_WRITABLE_ALLOWLIST": ""}, clear=False):
                            with self.assertRaisesRegex(ValueError, "allowlist"):
                                worker.resolve_disk4_writable_mounts(
                                    {field: ["should-not-exist-dir"]}, {}, dep_cfg, disk4_root=str(d4)
                                )
                        self.assertFalse(target_sub.exists())

            # 5) P0-2: Support deployment allowlist aliases + writable_archive_paths request alias
            res_alias1 = worker.resolve_disk4_writable_mounts(
                {"writable_archive_paths": ["exp-out/run1"]},
                {},
                {"allowed_disk4_subdirs": ["exp-out"]},
                disk4_root=str(d4),
            )
            self.assertEqual(res_alias1, [str(d4 / "exp-out/run1")])
            res_alias2 = worker.resolve_disk4_writable_mounts(
                {"writable_archive_paths": ["pref-out/run2"]},
                {},
                {"allowed_archive_prefixes": ["pref-out"]},
                disk4_root=str(d4),
            )
            self.assertEqual(res_alias2, [str(d4 / "pref-out/run2")])
            with patch.dict(os.environ, {"RSI_DISK4_WRITABLE_ALLOWLIST": "env-ok"}, clear=False):
                res_env = worker.resolve_disk4_writable_mounts(
                    {"disk4_writable_subdirs": ["env-ok/r3"]}, {}, {}, disk4_root=str(d4)
                )
                self.assertEqual(res_env, [str(d4 / "env-ok/r3")])

    def test_gpu52_job_handle_validates_mountinfo_before_mkdir(self):
        """P0-3 regression: gpu52_job.handle fails closed on bad /mnt/disk3 mountinfo BEFORE creating workspaces/jobs."""
        worker = _load("gpu52_job_mi_p2", "remote-runtime/gpu52_job.py")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad_mi = root / "bad_mountinfo"
            bad_mi.write_text("25 1 259:1 / / rw,relatime - ext4 /dev/nvme0 rw\n", encoding="utf-8")
            fake_base = Path("/mnt/disk3/zengzhitao/nonexistent-p0-3-check-dir")
            req = {
                "cid": "c-fail-early", "name": "job-mi", "op": "start",
                "gpu": "0", "gpu_limit_mib": 1024, "deadline_epoch": time.time() + 60,
                "command": ["/usr/bin/python3", "train.py"],
            }
            with patch.object(worker, "BASE", fake_base), \
                 patch.dict(os.environ, {"RSI_MOUNTINFO_PATH": str(bad_mi), "RSI_HOST_LABEL": "gpu03"}):
                with self.assertRaisesRegex(RuntimeError, "(?i)not mounted"):
                    worker.handle(req)
            self.assertFalse(fake_base.exists())

    def test_gpu_sched_cleans_invalid_disk2_path_and_supports_ssh_field_and_mountinfo_guard(self):
        sched_src = (ROOT / "control/kaggle19-baseline-20261024/gpu_sched.py").read_text(encoding="utf-8")
        self.assertNotIn("/mnt/zengzhitao/disk2", sched_src)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pol = root / "pool-policy.json"
            pol.write_text(json.dumps({
                "hosts": {
                    "gpu52": {"enabled": True, "ssh": "zengzhitao@172.28.4.52", "base": "/mnt/disk3/zengzhitao/rt"},
                }
            }), encoding="utf-8")
            sched = _load("gpu_sched_p2", "control/kaggle19-baseline-20261024/gpu_sched.py", {
                "RSI_GPU_POOL_POLICY": str(pol),
                "RSI_GPU_REMOTE_POOLS": "{}",
            })
            dep = sched.deployment("gpu52")
            self.assertEqual(dep["host"], "zengzhitao@172.28.4.52")
            self.assertEqual(dep["base"], "/mnt/disk3/zengzhitao/rt")

            # Mountinfo fail-closed check rejects unmounted /mnt/disk0 and autofs
            mi_file = root / "mountinfo"
            mi_file.write_text(SAMPLE_REMOTE_MOUNTINFO, encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "NOT mounted"):
                sched._validate_anchor_path("/mnt/disk0/blocked", is_remote=True, mountinfo_path=mi_file, check_access=False)
            with self.assertRaisesRegex(RuntimeError, "autofs"):
                sched._validate_anchor_path("/mnt/auto_stub/x", is_remote=True, mountinfo_path=mi_file, check_access=False)

    def test_sitecustomize_templates_deprioritize_all_zt_nfs_prefixes(self):
        for rel in ("remote-runtime/sitecustomize.py", "remote-runtime/sdpa_sitecustomize.py"):
            src = (ROOT / rel).read_text(encoding="utf-8")
            for prefix in ("/mnt/disk3", "/mnt/disk2", "/mnt/zt/disk3", "/mnt/zt/disk2", "/mnt/zt/disk4"):
                self.assertIn(prefix, src, f"{rel} missing NFS prefix {prefix}")
        sc = _load("nfs_sc_p2", "remote-runtime/sitecustomize.py")
        orig_path = list(sys.path)
        try:
            sys.path[:] = ["/mnt/zt/disk4/job", "/mnt/zt/local/runtimes/ml-py311/lib/site-packages", "/mnt/disk3/ws"]
            sc._deprioritize_nfs()
            self.assertEqual(sys.path[0], "/mnt/zt/local/runtimes/ml-py311/lib/site-packages")
            self.assertEqual(sys.path[1:], ["/mnt/zt/disk4/job", "/mnt/disk3/ws"])
        finally:
            sys.path[:] = orig_path


class PoolCtlTests(unittest.TestCase):
    def test_pool_ctl_defaults_status_readonly_and_init_runtime_local_runtimes(self):
        pool_ctl = _load("pool_ctl_p2", "control/rsi-gpu-pool/pool_ctl.py")
        self.assertEqual(pool_ctl.DEFAULT_LEDGER, Path("/mnt/disk3/zengzhitao/rsi-global-gpu-sched.json"))
        self.assertEqual(pool_ctl.DEFAULT_LEASES_DIR, Path("/mnt/disk3/zengzhitao/rsi-gpu-leases"))
        self.assertTrue((pool_ctl.DEFAULT_HOST_SOURCE / "control/kaggle19-baseline-20261024/gpu_sched.py").is_file())
        self.assertNotIn("rsi-gpu52-cpu-runtime-20261120", (ROOT / "control/rsi-gpu-pool/pool_ctl.py").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pol = root / "pool-policy.json"
            pol.write_text(json.dumps({
                "schema_version": 1,
                "prefer_hosts": ["gpu52", "gpu03"],
                "hosts": {
                    "gpu52": {"enabled": True, "ssh": "zengzhitao@172.28.4.52", "indices": [0, 1]},
                    "gpu03": {"enabled": True, "ssh": "zengzhitao@172.28.4.3", "indices": [0]},
                },
            }), encoding="utf-8")
            ledger = root / "rsi-global-gpu-sched.json"
            ledger.write_text(json.dumps({
                "reservations": {
                    "j1": {"job_id": "j1", "host": "gpu52", "index": 0, "mib": 40000, "active": True, "cid": "c1", "deadline_epoch": time.time() + 100},
                    "j0": {"job_id": "j0", "host": "gpu52", "index": 1, "mib": 40000, "active": False},
                },
                "waiters": {
                    "w1": {"job_id": "w1", "mib": 20000, "host": "gpu03", "queued_epoch": time.time() - 5},
                },
            }), encoding="utf-8")
            leases_dir = root / "rsi-gpu-leases"
            leases_dir.mkdir()
            (leases_dir / "gpu52_gpu0.lock").write_bytes(b"")
            before_files = set(root.rglob("*"))

            buf = io.StringIO()
            with patch.object(sys, "stdout", buf):
                rc = pool_ctl.main([
                    "--policy", str(pol),
                    "--ledger", str(ledger),
                    "--leases-dir", str(leases_dir),
                    "status", "--no-scan", "--json",
                ])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(len(payload["active_leases"]), 1)
            self.assertEqual(payload["active_leases"][0]["job_id"], "j1")
            self.assertEqual(len(payload["waiters"]), 1)
            self.assertEqual(len(payload["lease_locks"]), 1)
            self.assertEqual(payload["lease_locks"][0]["file"], "gpu52_gpu0.lock")
            # Zero write side-effects on status!
            self.assertEqual(set(root.rglob("*")), before_files)

            # init-runtime uses /mnt/zt/local/runtimes by default (single prefix)
            boot_py = root / "host-python312"
            (boot_py / "bin").mkdir(parents=True)
            (boot_py / "bin/python3.12").write_text("#!/bin/sh\n", encoding="utf-8")
            rt_dir = root / "rt"
            with patch.object(sys, "stdout", io.StringIO()):
                rc_init = pool_ctl.main([
                    "--policy", str(pol),
                    "--ledger", str(ledger),
                    "init-runtime", str(rt_dir),
                    "--boot-python", str(boot_py),
                ])
            self.assertEqual(rc_init, 0)
            mounts = json.loads((rt_dir / "mounts.json").read_text(encoding="utf-8"))
            self.assertEqual(mounts[0], "/mnt/zt/local/runtimes")
            self.assertEqual(mounts[1], {"source": "/mnt/zt/local/runtimes/bin/ml-py311-python", "target": "/opt/rsi/python"})
            self.assertFalse(any("fasth3" in str(m) or "miniconda3" in str(m) for m in mounts))


class CanaryStep23RegressionTests(unittest.TestCase):
    def test_p0_real_1_remote_disk1_disk2_nfs4_and_gpu03_local_exceptions(self):
        """P0-Real-1 regression: /mnt/disk1/zengzhitao and /mnt/disk2/zengzhitao/... are remote NFS,
        while /mnt/disk2/zengzhitao/local-gpu03, /mnt/zt/local, and /mnt/disk0/zzt remain remote local.
        """
        worker = _load("gpu52_job_p0real1", "remote-runtime/gpu52_job.py")
        gpu52_mi = "\n".join([
            "25 1 259:1 / / rw,relatime - ext4 /dev/nvme0 rw",
            "101 25 259:2 / /mnt/disk0 rw,relatime - ext4 /dev/nvme1 rw",
            "102 25 0:41 / /mnt/disk1 ro,noatime - nfs4 172.28.4.16:/mnt/disk1 ro,vers=4.2",
            "103 25 0:42 / /mnt/disk2 ro,noatime - nfs4 172.28.4.16:/mnt/disk2 ro,vers=4.2",
            "104 25 0:43 / /mnt/disk3 rw,noatime - nfs4 172.28.4.16:/mnt/disk3 rw,vers=4.2",
            "105 25 0:44 / /mnt/zt/disk4 rw,noatime - nfs4 172.28.4.16:/mnt/disk4/zengzhitao rw,vers=4.2",
            "106 25 259:3 /zengzhitao /mnt/zt/local rw,relatime - ext4 /dev/nvme2 rw",
        ]) + "\n"
        gpu03_mi = "\n".join([
            "25 1 259:1 / / rw,relatime - ext4 /dev/nvme0 rw",
            "101 25 259:2 / /mnt/disk2 rw,relatime - ext4 /dev/nvme2 rw",
            "102 25 0:42 / /mnt/disk2/zengzhitao/data/kaggle ro,noatime - nfs4 172.28.4.16:/mnt/disk2/zengzhitao/data/kaggle ro,vers=4.2",
            "103 25 0:43 / /mnt/disk3/zengzhitao rw,noatime - nfs4 172.28.4.16:/mnt/disk3/zengzhitao rw,vers=4.2",
            "104 25 0:44 / /mnt/zt/disk4 rw,noatime - nfs4 172.28.4.16:/mnt/disk4/zengzhitao rw,vers=4.2",
            "105 25 259:2 /zengzhitao/local-gpu03 /mnt/zt/local rw,relatime - ext4 /dev/nvme2 rw",
        ]) + "\n"
        gpu81_mi = "\n".join([
            "25 1 259:1 / / rw,relatime - ext4 /dev/nvme0 rw",
            "101 25 0:41 / /mnt/disk1/zengzhitao ro,noatime - nfs4 172.28.4.16:/mnt/disk1/zengzhitao ro,vers=4.2",
            "102 25 0:42 / /mnt/disk2/zengzhitao/data/kaggle ro,noatime - nfs4 172.28.4.16:/mnt/disk2/zengzhitao/data/kaggle ro,vers=4.2",
            "103 25 0:43 / /mnt/disk3/zengzhitao rw,noatime - nfs4 172.28.4.16:/mnt/disk3/zengzhitao rw,vers=4.2",
            "104 25 0:44 / /mnt/zt/disk4 rw,noatime - nfs4 172.28.4.16:/mnt/disk4/zengzhitao rw,vers=4.2",
            "105 25 259:3 /zengzhitao-local /mnt/zt/local rw,relatime - xfs /dev/nvme1 rw",
        ]) + "\n"

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f52, f03, f81 = root / "mi52", root / "mi03", root / "mi81"
            f52.write_text(gpu52_mi, encoding="utf-8")
            f03.write_text(gpu03_mi, encoding="utf-8")
            f81.write_text(gpu81_mi, encoding="utf-8")

            # GPU52: /mnt/disk1/zengzhitao & /mnt/disk2/zengzhitao/data/kaggle pass as nfs4; /mnt/disk0/zzt passes as ext4
            for p in ("/mnt/disk1/zengzhitao", "/mnt/disk2/zengzhitao/data/kaggle"):
                e_mi = mi.validate_path_anchor(p, is_remote=True, host_label="gpu52", mountinfo_path=f52, check_access=False)
                self.assertEqual(e_mi.fs_type, "nfs4")
                e_wk = worker._validate_known_anchor(p, host_label="gpu52", mountinfo_path=f52, check_access=False)
                self.assertEqual(e_wk["fs_type"], "nfs4")
            e_d0 = mi.validate_path_anchor("/mnt/disk0/zzt/rt", is_remote=True, host_label="gpu52", mountinfo_path=f52, check_access=False)
            self.assertEqual(e_d0.fs_type, "ext4")
            self.assertEqual(
                worker._validate_known_anchor("/mnt/disk0/zzt/rt", host_label="gpu52", mountinfo_path=f52, check_access=False)["fs_type"],
                "ext4",
            )

            # GPU03: /mnt/disk2/zengzhitao/data/kaggle passes as nfs4, while /mnt/disk2/zengzhitao/local-gpu03 passes as local ext4!
            self.assertEqual(
                mi.validate_path_anchor("/mnt/disk2/zengzhitao/data/kaggle", is_remote=True, host_label="gpu03", mountinfo_path=f03, check_access=False).fs_type,
                "nfs4",
            )
            self.assertEqual(
                worker._validate_known_anchor("/mnt/disk2/zengzhitao/data/kaggle", host_label="gpu03", mountinfo_path=f03, check_access=False)["fs_type"],
                "nfs4",
            )
            self.assertEqual(
                mi.validate_path_anchor("/mnt/disk2/zengzhitao/local-gpu03/venv", is_remote=True, host_label="gpu03", mountinfo_path=f03, check_access=False).fs_type,
                "ext4",
            )
            self.assertEqual(
                worker._validate_known_anchor("/mnt/disk2/zengzhitao/local-gpu03/venv", host_label="gpu03", mountinfo_path=f03, check_access=False)["fs_type"],
                "ext4",
            )

            # GPU81: /mnt/disk1/zengzhitao & /mnt/disk2/zengzhitao/data/kaggle pass as nfs4; /mnt/zt/local passes as xfs
            for p in ("/mnt/disk1/zengzhitao", "/mnt/disk2/zengzhitao/data/kaggle"):
                self.assertEqual(
                    mi.validate_path_anchor(p, is_remote=True, host_label="gpu81", mountinfo_path=f81, check_access=False).fs_type,
                    "nfs4",
                )
                self.assertEqual(
                    worker._validate_known_anchor(p, host_label="gpu81", mountinfo_path=f81, check_access=False)["fs_type"],
                    "nfs4",
                )
            self.assertEqual(
                worker._validate_known_anchor("/mnt/zt/local/runtimes", host_label="gpu81", mountinfo_path=f81, check_access=False)["fs_type"],
                "xfs",
            )

            # Fail-closed negatives: '/' fallback, autofs, or wrong fstype on disk1/disk2/local-gpu03
            bad_mi = root / "mi_bad"
            bad_mi.write_text(
                "25 1 259:1 / / rw,relatime - ext4 /dev/nvme0 rw\n"
                "101 25 0:50 / /mnt/disk1/zengzhitao rw,relatime - autofs systemd-1 rw\n"
                "102 25 259:2 / /mnt/disk2/zengzhitao/data/kaggle rw,relatime - ext4 /dev/nvme2 rw\n"
                "103 25 0:51 / /mnt/disk2/zengzhitao/local-gpu03 rw,noatime - nfs4 172.28.4.16:/mnt/bad rw\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "autofs"):
                mi.validate_path_anchor("/mnt/disk1/zengzhitao/repo", is_remote=True, host_label="gpu81", mountinfo_path=bad_mi, check_access=False)
            with self.assertRaisesRegex(RuntimeError, "autofs"):
                worker._validate_known_anchor("/mnt/disk1/zengzhitao/repo", host_label="gpu81", mountinfo_path=bad_mi, check_access=False)
            with self.assertRaisesRegex(RuntimeError, "expected nfs/nfs4"):
                mi.validate_path_anchor("/mnt/disk2/zengzhitao/data/kaggle", is_remote=True, host_label="gpu03", mountinfo_path=bad_mi, check_access=False)
            with self.assertRaisesRegex(RuntimeError, "expected nfs/nfs4"):
                worker._validate_known_anchor("/mnt/disk2/zengzhitao/data/kaggle", host_label="gpu03", mountinfo_path=bad_mi, check_access=False)
            with self.assertRaisesRegex(RuntimeError, "disallowed fstype='nfs4'"):
                mi.validate_path_anchor("/mnt/disk2/zengzhitao/local-gpu03/venv", is_remote=True, host_label="gpu03", mountinfo_path=bad_mi, check_access=False)
            with self.assertRaisesRegex(RuntimeError, "disallowed fstype='nfs4'"):
                worker._validate_known_anchor("/mnt/disk2/zengzhitao/local-gpu03/venv", host_label="gpu03", mountinfo_path=bad_mi, check_access=False)
            unmounted_mi = root / "mi_unmounted"
            unmounted_mi.write_text("25 1 259:1 / / rw,relatime - ext4 /dev/nvme0 rw\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "(?i)not mounted"):
                worker._validate_known_anchor("/mnt/disk2/zengzhitao/data/kaggle", host_label="gpu52", mountinfo_path=unmounted_mi, check_access=False)

    def test_p0_real_2_disk4_absolute_path_allowlist_and_escape_rejection(self):
        """P0-Real-2 regression: RSI_DISK4_WRITABLE_ALLOWLIST accepts absolute /mnt/zt/disk4/<subdir> and rejects escapes."""
        worker = _load("gpu52_job_p0real2", "remote-runtime/gpu52_job.py")
        with tempfile.TemporaryDirectory() as td:
            d4 = Path(td) / "disk4"
            d4.mkdir()
            # 1) Absolute allowlist via RSI_DISK4_WRITABLE_ALLOWLIST env var matches relative & absolute subdirs
            with patch.dict(os.environ, {"RSI_DISK4_WRITABLE_ALLOWLIST": f"{d4}/p2-canary-20261204"}, clear=False):
                out_rel = worker.resolve_disk4_writable_mounts(
                    {"disk4_writable_subdirs": ["p2-canary-20261204/gpu52"]}, {}, {}, disk4_root=str(d4)
                )
                self.assertEqual(out_rel, [str(d4 / "p2-canary-20261204/gpu52")])
                out_abs = worker.resolve_disk4_writable_mounts(
                    {"disk4_writable_subdirs": [f"{d4}/p2-canary-20261204/gpu03"]}, {}, {}, disk4_root=str(d4)
                )
                self.assertEqual(out_abs, [str(d4 / "p2-canary-20261204/gpu03")])
                with self.assertRaisesRegex(ValueError, "not in deployment disk4_writable_allowlist"):
                    worker.resolve_disk4_writable_mounts(
                        {"disk4_writable_subdirs": ["other-run/gpu52"]}, {}, {}, disk4_root=str(d4)
                    )

            # 2) Trailing slash + default /mnt/zt/disk4 parsing directly in _parse_deployment_disk4_allowlist
            with patch.dict(os.environ, {"RSI_DISK4_WRITABLE_ALLOWLIST": "/mnt/zt/disk4/p2-canary-20261204/"}, clear=False):
                parsed = worker._parse_deployment_disk4_allowlist({}, disk4_root="/mnt/zt/disk4")
                self.assertEqual(parsed, [Path("p2-canary-20261204")])

            # 3) Deployment.json allowlist with mixed absolute and relative entries
            parsed_mix = worker._parse_deployment_disk4_allowlist(
                {"disk4_writable_allowlist": ["/mnt/zt/disk4/p2-canary-20261204", "archive-runs"]},
                disk4_root="/mnt/zt/disk4",
            )
            self.assertEqual(parsed_mix, [Path("p2-canary-20261204"), Path("archive-runs")])

            # 4) Escape / whole-disk / traversal allowlist entries MUST fail-closed!
            for bad_al in (
                "/mnt/zt/disk4",
                "/mnt/zt/disk4/",
                "/mnt/disk3/zengzhitao/p2-canary-20261204",
                "/tmp/evil",
                "/mnt/zt/disk4/p2-canary-20261204/../../etc",
                "p2-canary-20261204/../escape",
                "..",
                ".",
            ):
                with self.subTest(bad_allowlist=bad_al):
                    with self.assertRaises(ValueError):
                        worker._parse_deployment_disk4_allowlist(
                            {"disk4_writable_allowlist": [bad_al]}, disk4_root="/mnt/zt/disk4"
                        )

    @unittest.skipUnless(_can_unshare_userns(), "Requires Linux rootless user namespaces")
    def test_minor_5_real_userns_chroot_dev_fd_process_substitution(self):
        """Minor-5 regression: chroot /dev has /dev/fd -> /proc/self/fd so bash `< <(echo ok)` succeeds cleanly."""
        for rel in ("remote-runtime/namespace.py", "control/housing-v3-ds41-20261023/ds41_namespace.py"):
            with self.subTest(module=rel):
                script = (
                    "import importlib.util, os, subprocess, tempfile\n"
                    "from pathlib import Path\n"
                    f"spec = importlib.util.spec_from_file_location('ns', {str(ROOT / rel)!r})\n"
                    "ns = importlib.util.module_from_spec(spec); spec.loader.exec_module(ns)\n"
                    "subprocess.run(['mount', '--make-rprivate', '/'], check=True)\n"
                    "root = Path(tempfile.mkdtemp())\n"
                    "subprocess.run(['mount', '-t', 'tmpfs', '-o', 'size=64M', 'tmpfs', str(root)], check=True)\n"
                    "for p in ['/usr', '/bin', '/sbin', '/lib', '/lib64', '/etc']:\n"
                    "  if Path(p).exists(): ns.mount(p, root / p.lstrip('/'))\n"
                    "for p in ['proc', 'dev', 'tmp']:\n"
                    "  (root / p).mkdir(parents=True, exist_ok=True)\n"
                    "subprocess.run(['mount', '-t', 'proc', 'proc', str(root / 'proc')], check=True)\n"
                    "for n in ['null', 'zero', 'random', 'urandom', 'tty']:\n"
                    "  if Path('/dev', n).exists(): ns.mount(Path('/dev', n), root / 'dev' / n, False)\n"
                    "ns.setup_dev_symlinks(root)\n"
                    "os.chroot(root); os.chdir('/')\n"
                    "assert os.readlink('/dev/fd') == '/proc/self/fd'\n"
                    "assert os.readlink('/dev/stdin') == '/proc/self/fd/0'\n"
                    "assert os.readlink('/dev/stdout') == '/proc/self/fd/1'\n"
                    "assert os.readlink('/dev/stderr') == '/proc/self/fd/2'\n"
                    "res = subprocess.run(['/bin/bash', '-c', 'cat <(echo ok)'], capture_output=True, text=True, check=True)\n"
                    "assert res.stdout.strip() == 'ok', repr(res.stdout)\n"
                    "assert res.stderr == '', repr(res.stderr)\n"
                    "print('DEV_FD_CHROOT_OK')\n"
                )
                proc = subprocess.run(
                    ["unshare", "--user", "--map-root-user", "--mount", "--pid", "--fork", sys.executable, "-c", script],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
                self.assertIn("DEV_FD_CHROOT_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
