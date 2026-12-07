"""Tests for unified Gen 2 Pi telemetry export, fail-open ModelRelay dual-write, and idempotent backfill."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time

import pytest

from integrations.gen2_thin.model_budget import RequestBudget
from integrations.gen2_thin.model_relay import ModelRelay
from integrations.gen2_thin.telemetry_export import (
    TELEMETRY_DIR_ENV,
    PiTelemetryExporter,
    default_telemetry_dir,
    deterministic_entry_id,
    extract_pi_usage,
    normalize_model,
    relay_row_to_pi_record,
    resolve_provider,
    sync_relay_rows_to_pi_session,
)
from scripts.gen2_telemetry_sync import discover_gen2_relay_sources, sync_all_gen2_telemetry


def _sample_rows() -> list[dict]:
    return [
        # Astra subscription row (cached + uncached input)
        {
            "timestamp": 1796585522.325703,
            "request_started_at": 1796585515.663228,
            "method": "POST",
            "path": "/v1/responses",
            "status": 200,
            "elapsed_ms": 6662,
            "error": None,
            "upstream_mode": "subscription",
            "requested_model": "gpt-6.2-astra",
            "upstream_model": "gpt-6.2-astra",
            "upstream_response_id": "resp_astra_001",
            "stream_complete": True,
            "usage": {
                "input_tokens": 115_077_364,
                "output_tokens": 359_314,
                "cached_input_tokens": 113_201_920,
                "cache_write_input_tokens": 0,
                "reasoning_output_tokens": 120_000,
            },
        },
        # SOL gateway row (phanrouter requested -> gpt-6.2-sol upstream)
        {
            "timestamp": 1796585541.255609,
            "request_started_at": 1796585538.571410,
            "method": "POST",
            "path": "/v1/responses",
            "status": 200,
            "elapsed_ms": 2684,
            "error": None,
            "upstream_mode": "gateway",
            "requested_model": "phanrouter-PR-O-6.2-sol",
            "upstream_model": "gpt-6.2-sol",
            "upstream_response_id": None,
            "stream_complete": True,
            "usage": {
                "input_tokens": 456_189_584,
                "output_tokens": 2_448_883,
                "cached_input_tokens": 438_378_070,
                "cache_write_input_tokens": 0,
                "reasoning_output_tokens": 1_292_152,
            },
        },
        # Failed request with usage=None (must be ignored)
        {
            "timestamp": 1796585550.0,
            "request_started_at": 1796585549.0,
            "method": "POST",
            "path": "/v1/responses",
            "status": 429,
            "elapsed_ms": 1000,
            "error": "upstream_rate_limited",
            "upstream_mode": "gateway",
            "requested_model": "phanrouter-PR-O-6.2-sol",
            "upstream_model": None,
            "upstream_response_id": None,
            "stream_complete": False,
            "usage": None,
        },
        # Zero-token row (must be ignored)
        {
            "timestamp": 1796585551.0,
            "request_started_at": 1796585550.5,
            "method": "POST",
            "path": "/v1/responses",
            "status": 502,
            "elapsed_ms": 500,
            "error": "gateway_rejected",
            "upstream_mode": "gateway",
            "requested_model": "phanrouter-PR-O-6.2-sol",
            "upstream_model": "gpt-6.2-sol",
            "upstream_response_id": None,
            "stream_complete": False,
            "usage": {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0, "cache_write_input_tokens": 0},
        },
        # Fixture model row (must be ignored)
        {
            "timestamp": 1796585552.0,
            "request_started_at": 1796585551.9,
            "method": "POST",
            "path": "/v1/responses",
            "status": 200,
            "elapsed_ms": 100,
            "error": None,
            "upstream_mode": "gateway",
            "requested_model": None,
            "upstream_model": "gen2-fixture",
            "upstream_response_id": None,
            "stream_complete": True,
            "usage": {"input_tokens": 6, "output_tokens": 4, "cached_input_tokens": 0, "cache_write_input_tokens": 0},
        },
    ]


def test_exact_token_math_matches_cost_summary():
    """Verify Pi JSONL uncached input + cacheRead + cacheWrite + output matches COST_SUMMARY.json to 0 error."""
    rows = _sample_rows()
    records = [r for r in (relay_row_to_pi_record("gen2-quantum-r14-20261207-0331", row) for row in rows) if r]
    assert len(records) == 2

    astra, sol = records
    assert astra["message"]["model"] == "gpt-6.2-astra"
    assert astra["message"]["provider"] == "openai-codex"
    assert astra["message"]["responseId"] == "resp_astra_001"
    assert astra["message"]["usage"]["input"] == 115_077_364 - 113_201_920
    assert astra["message"]["usage"]["cacheRead"] == 113_201_920
    assert astra["message"]["usage"]["output"] == 359_314
    assert astra["message"]["usage"]["reasoning"] == 0

    assert sol["message"]["model"] == "gpt-6.2-sol"
    assert sol["message"]["provider"] == "phanrouter"
    assert "responseId" not in sol["message"]
    assert sol["message"]["usage"]["input"] == 456_189_584 - 438_378_070
    assert sol["message"]["usage"]["cacheRead"] == 438_378_070
    assert sol["message"]["usage"]["output"] == 2_448_883
    assert sol["message"]["usage"]["reasoning"] == 0

    # Aggregate totals must equal R14 COST_SUMMARY.json exactly
    total_input_incl_cache = sum(r["message"]["usage"]["input"] + r["message"]["usage"]["cacheRead"] for r in records)
    total_cache = sum(r["message"]["usage"]["cacheRead"] for r in records)
    total_output = sum(r["message"]["usage"]["output"] for r in records)
    total_tokens = sum(r["message"]["usage"]["totalTokens"] for r in records)

    assert total_input_incl_cache == 571_266_948
    assert total_cache == 551_579_990
    assert total_output == 2_808_197
    assert total_tokens == 571_266_948 + 2_808_197


def test_model_and_provider_normalization_and_cache_write():
    assert normalize_model({"requested_model": "phanrouter-PR-O-6.2-sol", "upstream_model": None}) == "gpt-6.2-sol"
    assert normalize_model({"requested_model": "gpt-6.2-astra", "upstream_model": "gpt-6.2-astra"}) == "gpt-6.2-astra"
    assert normalize_model({"upstream_model": "gen2-fixture"}) is None
    assert resolve_provider({"upstream_mode": "subscription", "requested_model": "gpt-6.2-astra"}) == "openai-codex"
    assert resolve_provider({"upstream_mode": "gateway", "requested_model": "phanrouter-PR-O-6.2-sol"}) == "phanrouter"
    assert resolve_provider({"upstream_mode": "gateway", "requested_model": "claude-opus-5-5"}) == "gateway"

    usage = extract_pi_usage({
        "input_tokens": 2000,
        "output_tokens": 100,
        "cached_input_tokens": 800,
        "cache_write_input_tokens": 300,
    })
    assert usage is not None
    assert usage["input"] == 900
    assert usage["cacheRead"] == 800
    assert usage["cacheWrite"] == 300
    assert usage["output"] == 100
    assert usage["totalTokens"] == 2100


def test_env_override_and_disable(monkeypatch, tmp_path):
    custom = tmp_path / "custom-pi"
    monkeypatch.setenv(TELEMETRY_DIR_ENV, str(custom))
    assert default_telemetry_dir() == custom
    monkeypatch.setenv(TELEMETRY_DIR_ENV, "")
    assert default_telemetry_dir() is None


def test_fail_open_on_unwritable_export_dir(tmp_path):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("file blocking mkdir", encoding="utf-8")
    exporter = PiTelemetryExporter("gen2-fail-open", run_dir=tmp_path, export_dir=blocker)
    # Must never raise even though export_dir is a regular file
    assert exporter.record(_sample_rows()[0]) is False


def test_live_dual_write_and_idempotent_backfill_zero_double_count(tmp_path):
    export_dir = tmp_path / "telemetry" / "pi-sessions"
    run_id = "gen2-quantum-r99-test"
    run_dir = tmp_path / "disk4" / "rsi-competition-20261126" / run_id
    traj_dir = run_dir / "trajectory"
    traj_dir.mkdir(parents=True)
    state_dir = tmp_path / "state" / run_id
    state_dir.mkdir(parents=True)
    (state_dir / "RUN.json").write_text(json.dumps({"run": str(run_dir)}), encoding="utf-8")

    # 1. Simulate live ModelRelay dual-write for row 0
    rows = _sample_rows()
    exporter = PiTelemetryExporter(run_id, run_dir=run_dir, export_dir=export_dir)
    assert exporter.record(rows[0]) is True
    # Duplicate live record call -> ignored
    assert exporter.record(rows[0]) is False

    out_file = export_dir / f"{run_id}.jsonl"
    assert out_file.is_file()
    lines_after_live = [json.loads(ln) for ln in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines_after_live) == 2  # 1 session header + 1 assistant message
    assert lines_after_live[0]["type"] == "session"
    assert lines_after_live[0]["cwd"] == str(run_dir)
    assert lines_after_live[1]["id"] == deterministic_entry_id(run_id, rows[0])

    # 2. Write BOTH private model-relay.jsonl (rows 0+1+ignored) AND trajectory summary (row 0)
    (state_dir / "model-relay.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    (traj_dir / "model-relay-summary.jsonl").write_text(
        json.dumps(rows[0]) + "\n", encoding="utf-8"
    )

    # 3. Run sync_all_gen2_telemetry -> should append ONLY row 1 (zero duplicate of row 0!)
    res1 = sync_all_gen2_telemetry(
        export_dir=export_dir,
        disk4_roots=[tmp_path / "disk4"],
        state_root=tmp_path / "state",
    )
    assert res1["totals"]["runs_discovered"] == 1
    assert res1["totals"]["appended"] == 1
    assert res1["totals"]["records_written"] == 1

    lines_after_sync1 = [json.loads(ln) for ln in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines_after_sync1) == 3  # 1 header + 2 unique messages
    assert lines_after_sync1[1]["id"] == deterministic_entry_id(run_id, rows[0])
    assert lines_after_sync1[2]["id"] == deterministic_entry_id(run_id, rows[1])
    assert lines_after_sync1[2]["parentId"] == lines_after_sync1[1]["id"]

    # 4. Run sync_all_gen2_telemetry again -> completely unchanged, mtime untouched!
    mtime_before = out_file.stat().st_mtime_ns
    time.sleep(0.01)
    res2 = sync_all_gen2_telemetry(
        export_dir=export_dir,
        disk4_roots=[tmp_path / "disk4"],
        state_root=tmp_path / "state",
    )
    assert res2["totals"]["unchanged"] == 1
    assert res2["totals"]["records_written"] == 0
    assert out_file.stat().st_mtime_ns == mtime_before


def test_model_relay_log_dual_writes_and_fails_open(tmp_path):
    """ModelRelay.log() dual-writes to telemetry_export_dir when configured and stays fail-open."""
    sock_path = tmp_path / "model.sock"
    audit_log = tmp_path / "model-relay.jsonl"
    cost_path = tmp_path / "COST_SUMMARY.json"
    export_dir = tmp_path / "pi-sessions"
    budget = RequestBudget(
        tmp_path / "budget.sqlite",
        "gen2-relay-test-run",
        time.time() + 3600,
        max_requests=100,
        max_cost_usd="10",
        account="test-acct",
        account_max_cost_usd="10",
        account_max_in_flight=4,
        max_in_flight=4,
        pricing={
            "model": "gpt-6.2-astra",
            "context_window": 272000,
            "max_output_tokens": 16384,
            "input_per_million": "0",
            "output_per_million": "0",
        },
    )

    class _DummyTransport:
        key = None

    relay = ModelRelay(
        sock_path,
        _DummyTransport(),
        audit_log,
        budget=budget,
        cost_summary_path=cost_path,
        telemetry_export_dir=export_dir,
        run_id="gen2-relay-test-run",
        run_dir=tmp_path / "run",
    )
    try:
        for row in _sample_rows():
            relay.log(dict(row))
    finally:
        relay.server_close()

    exported = export_dir / "gen2-relay-test-run.jsonl"
    assert exported.is_file()
    records = [json.loads(ln) for ln in exported.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 3  # header + Astra + SOL
    assert {r["message"]["model"] for r in records[1:]} == {"gpt-6.2-astra", "gpt-6.2-sol"}


def test_outer_u_relay_discovery_and_sync(tmp_path):
    outer_dir = tmp_path / "disk4" / "rsi-competition-20261126" / "gen2-outer-u-r14"
    staging = outer_dir / ".host-staging"
    staging.mkdir(parents=True)
    (staging / "outer-u-relay.jsonl").write_text(json.dumps(_sample_rows()[0]) + "\n", encoding="utf-8")

    discovered = discover_gen2_relay_sources(disk4_roots=[tmp_path / "disk4"], state_root=None)
    assert "gen2-outer-u-r14" in discovered
    assert discovered["gen2-outer-u-r14"]["run_dir"] == outer_dir

    export_dir = tmp_path / "pi-out"
    summary = sync_all_gen2_telemetry(export_dir=export_dir, disk4_roots=[tmp_path / "disk4"], state_root=None)
    assert summary["totals"]["created"] == 1
    assert (export_dir / "gen2-outer-u-r14.jsonl").is_file()


def test_tokscale_binary_exact_numeric_parity(tmp_path):
    """If the host tokscale binary is installed, verify 0-error numeric parity on exported Pi JSONL."""
    tokscale_bin = Path(
        "/home/zengzhitao/.local/share/token-monitor/app-0.99.0/node_modules/@tokscale/cli-linux-x64-gnu/bin/tokscale"
    )
    if not tokscale_bin.is_file():
        pytest.skip("tokscale binary not installed on host")

    export_dir = tmp_path / "pi-sessions"
    sync_relay_rows_to_pi_session("gen2-r14-parity", _sample_rows(), run_dir=tmp_path, export_dir=export_dir)

    env = dict(os.environ)
    env["HOME"] = str(tmp_path / "empty-home")
    env["TOKSCALE_EXTRA_DIRS"] = f"pi:{export_dir}"
    proc = subprocess.run(
        [str(tokscale_bin), "--client", "pi", "--json", "--offline"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["totalInput"] == 571_266_948 - 551_579_990
    assert data["totalCacheRead"] == 551_579_990
    assert data["totalCacheWrite"] == 0
    assert data["totalOutput"] == 2_808_197
    assert data["totalInput"] + data["totalCacheRead"] == 571_266_948
    assert data["totalMessages"] == 2
    by_model = {e["model"]: e for e in data["entries"]}
    assert by_model["gpt-6.2-astra"]["provider"] == "openai-codex"
    assert by_model["gpt-6.2-sol"]["provider"] == "phanrouter"
