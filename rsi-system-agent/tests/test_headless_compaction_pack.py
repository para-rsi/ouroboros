"""Tests for R2 zero-network ledger-preserving pack in headless-compaction.ts and pure wheel packaging."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
NODE_BIN = "/mnt/zt/disk4/runtimes/node-v24.21.0/bin/node"


def test_headless_compaction_ledger_pack_node_suite() -> None:
    test_file = REPO_ROOT / "tests" / "fixtures" / "test_headless_compaction_pack.mjs"
    proc = subprocess.run([NODE_BIN, "--test", str(test_file)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"STDOUT={proc.stdout}\nSTDERR={proc.stderr}"


def test_pure_wheel_includes_ledger_pack_with_zero_leaks(tmp_path: Path) -> None:
    out_dir = tmp_path / "dist"
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "build_ouroboros_core_wheel.py"), "--out-dir", str(out_dir)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, f"STDOUT={proc.stdout}\nSTDERR={proc.stderr}"
    wheels = list(out_dir.glob("*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as zf:
        names = set(zf.namelist())
        assert "ouroboros_core/pi_extensions/headless-compaction.ts" in names
        hc_src = zf.read("ouroboros_core/pi_extensions/headless-compaction.ts").decode("utf-8")
        assert "serializeWithLedgerPack" in hc_src
        assert "DEFAULT_LEDGER_PACK_FRACTION" in hc_src
        assert "tiktoken" not in hc_src
