"""Offline real Pi 1.8.0 acceptance tests for the Gen 2 single-process Director SDK driver (#357)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS = REPO_ROOT / "tests" / "fixtures" / "pi_director_reset_harness.mjs"
NODE_24 = Path("/mnt/zt/disk4/runtimes/node-v24.21.0/bin/node")
PI_DIST = Path("/mnt/zt/disk4/runtimes/pi-1.8.0/node_modules/@earendil-works/pi-coding-agent/dist/index.js")


@pytest.mark.skipif(
    not (NODE_24.is_file() and PI_DIST.is_file()),
    reason="Pi 1.8.0 runtime or Node 24 is not installed at /mnt/zt/disk4/runtimes",
)
def test_pi_180_director_sdk_driver_safe_reset_suite(tmp_path: Path) -> None:
    evidence_path = tmp_path / "evidence.json"
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"}
    }
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["PI_OFFLINE"] = "1"
    env["PI_SKIP_VERSION_CHECK"] = "1"
    env["PI_DIRECTOR_EVIDENCE_OUT"] = str(evidence_path)

    proc = subprocess.run(
        [str(NODE_24), str(HARNESS)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, (
        f"Pi 1.8.0 director reset harness failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    report = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert report["allPassed"] is True
    assert report["piVersion"] == "1.8.0"
    assert len(report["results"]) == 6
    for name, detail in report["results"].items():
        assert detail["passed"] is True, f"{name} failed: {detail}"
