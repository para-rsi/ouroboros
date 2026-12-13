"""Wave 2 environment and agent status contracts."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_thin import cli, turn0_probe
from integrations.gen2_thin.service import Host
from scripts.gen2_run import _apply_subagent_capacity, parse_and_validate_args


def test_contract_capacity_is_a_default_below_profile_and_cli():
    _, implicit = parse_and_validate_args(["--preflight-only"])
    _apply_subagent_capacity(implicit, SimpleNamespace(max_concurrent_subagents=3))
    assert implicit.max_concurrent_subagents == 3
    _apply_subagent_capacity(implicit, SimpleNamespace(max_concurrent_subagents=3), {"max_concurrent_subagents": 4})
    assert implicit.max_concurrent_subagents == 4
    _, explicit = parse_and_validate_args(["--preflight-only", "--max-concurrent-subagents", "2"])
    _apply_subagent_capacity(explicit, SimpleNamespace(max_concurrent_subagents=3))
    assert explicit.max_concurrent_subagents == 2
    with pytest.raises(SystemExit):
        parse_and_validate_args(["--preflight-only", "--max-concurrent-subagents", "65"])


def test_turn0_alias_binds_only_declared_public_assets(tmp_path):
    data = tmp_path / "public"
    data.mkdir()
    (data / "test.csv").write_text("id\n1\n")
    secret = tmp_path / "private.csv"
    secret.write_text("private\n")
    (data / "out.csv").symlink_to(secret)
    mounts = {"/inputs/public": data}
    spec = {
        "kaggle_inputs": {"competitions/k": "public"},
        "imports": ["decimal"],
        "files": ["/kaggle/input/competitions/k/test.csv"],
    }
    aliases = turn0_probe.runtime_aliases(spec, mounts)
    assert aliases == {"/kaggle/input/competitions/k": data}
    assert turn0_probe.probe_plan({"runtime": {"python": "3.11"}, "turn0": spec}, {**mounts, **aliases})["files"] == spec["files"]
    with pytest.raises(ValueError, match="escapes"):
        turn0_probe.runtime_aliases({"kaggle_inputs": {"competitions/k/out.csv": "public/out.csv"}}, mounts)
    with pytest.raises(ValueError, match="relative Turn-0 path"):
        turn0_probe.runtime_aliases({"kaggle_inputs": {"bad,alias": "public"}}, mounts)
    with pytest.raises(ValueError, match="outside"):
        turn0_probe.probe_plan({"runtime": {"python": "3.11"}, "turn0": {**spec, "files": ["/grader/truth.csv"]}}, mounts)
    with pytest.raises(ValueError, match="read-only"):
        turn0_probe._read_asset(data / "test.csv")


def test_turn0_reports_wrong_abi_and_failed_import():
    result = turn0_probe.probe({
        "python": "0.0",
        "imports": ["decimal", "rsi_missing_dependency_for_test"],
        "files": [],
        "wheels": [],
    })
    assert result["ok"] is False
    assert "decimal" in result["imports"]
    assert any("differs" in message for message in result["errors"])
    assert any("rsi_missing_dependency_for_test" in message for message in result["errors"])


def test_cli_status_defaults_to_compact_and_keeps_full_view(monkeypatch, capsys):
    status = {
        "remaining_sec": 540,
        "eval_queue": {"scored": 28, "running": 2},
        "dev_champion": {"id": "e-best", "dev_score": 0.73, "delivery": {"static_check": "passed", "verbose": "历史" * 500}},
        "cost_summary": {"usd_spent": 3.2, "by_model": {"name": {"events": "历史" * 500}}},
        "public_lb_pending": {"pending": [{"ref": "x"}]},
        "submissions": {"mid_allowed": True, "jobs": [
            {"id": f"job-{index}", "phase": "scored", "failure_detail": "旧详情" * 100} for index in range(30)
        ] + [{"id": "current", "phase": "kernel_wait", "ref": "n", "failure_detail": "前一阶段" * 200}]},
        "host_snapshot": {"snapshot_path": "/internal/very/long/path"},
    }
    host = SimpleNamespace(status=lambda: status)
    monkeypatch.setattr(cli, "call", lambda op, data, **_opts: Host.dispatch(host, op, data))
    assert cli.main(["status"]) == 0
    compact_text = capsys.readouterr().out
    compact = json.loads(compact_text)
    assert compact["eval_queue"] == status["eval_queue"]
    assert compact["dev_champion"]["delivery"] == {"static_check": "passed"}
    assert compact["submissions"]["phase_counts"] == {"scored": 30, "kernel_wait": 1}
    assert compact["submissions"]["active_jobs"] == [{"id": "current", "phase": "kernel_wait", "ref": "n"}]
    assert compact["public_lb_pending_count"] == 1
    assert cli.main(["status", "--full"]) == 0
    full_text = capsys.readouterr().out
    assert json.loads(full_text) == status
    assert len(compact_text.encode()) < len(full_text.encode()) // 4


NODE = Path("/mnt/zt/disk4/runtimes/node-v24.21.0/bin/node")
PI = Path("/mnt/zt/disk4/runtimes/pi-1.8.0")


@pytest.mark.skipif(not NODE.is_file() or not (PI / "node_modules/jiti").is_dir(), reason="Pi runtime unavailable")
def test_subagent_compact_status_keeps_admission_and_details(tmp_path):
    fixture = Path(__file__).with_name("fixtures") / "wave2_subagent_status.cjs"
    # The SDK entrypoint must never be reused as a child CLI. Explicitly
    # select this test's simulated child instead of falling through to real Pi.
    mock_pi = tmp_path / "mock-pi"
    mock_pi.write_text(f'#!/bin/sh\nexec {shlex.join([str(NODE), str(fixture)])} "$@"\n')
    mock_pi.chmod(0o700)
    env = {**os.environ, "GEN2_MAX_CONCURRENT_SUBAGENTS": "3", "GEN2_PI_CLI_BIN": str(mock_pi)}
    child = subprocess.run([
        str(NODE), str(fixture), str(REPO / "integrations/gen2_thin/pi_extensions/async-subagent.ts"),
        str(tmp_path), str(PI), "check",
    ], env=env, capture_output=True, text=True, timeout=18, check=True)
    sizes = json.loads(child.stdout)
    assert sizes["default_list_bytes"] < sizes["full_list_bytes"] // 4
    assert sizes["default_job_bytes"] < sizes["full_job_bytes"]
    assert sizes["completion_bytes"] < 1600
