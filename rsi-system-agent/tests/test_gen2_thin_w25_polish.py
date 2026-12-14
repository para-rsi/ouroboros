"""Tests for Gen 2 w25 pre-A/B polish batch (Part A workflow features + Part B pure-Host guardrails)."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import urllib.request

import pytest

from gen2_harness.gpu_switch import Card, TargetBusy
from integrations.gen2_ops._host import read_object, write_object
from integrations.gen2_thin._gpu import GpuContract, GpuLedger
from integrations.gen2_ops.proxy_guard import SearchTransportError
from integrations.gen2_thin.board_adapter import (
    discover_gen2_run_dirs,
    evaluate_final_selection_status,
    parse_gen2_run,
)
from integrations.gen2_thin.box import Docker, Limits
from integrations.gen2_thin.cli import call as rpc_call
from integrations.gen2_thin.deep_research import DeepResearchManager
from integrations.gen2_thin.egress_gate import EgressGate
from integrations.gen2_thin.env_freeze import CONTAINER_FREEZE_PY, freeze_in_container, write_reproduce_shell
from integrations.gen2_thin.eval_queue import EvalQueue, build_eval_telemetry, summarize_residuals
from integrations.gen2_thin.inbox import append_note, ensure_inbox_dir
from integrations.gen2_thin.model_budget import RequestBudget
from integrations.gen2_thin.model_relay import ModelRelay, UnixHTTPConnection, serve
from integrations.gen2_thin.platform import SubmitCircuitBreakerError, Submissions
from integrations.gen2_thin.progress import ProgressTracker
from integrations.gen2_thin.runner import select
from integrations.gen2_thin.service import Host, HostSocket
from integrations.gen2_thin.snapshot import create_host_snapshot, remove_snapshot, snapshot_env
from integrations.gen2_thin.trajectory import assemble_trajectory
from scripts.gen2_run import fixture_budget
from scripts.gen2_watch_alert import EXIT_ALERT, EXIT_INFO, EXIT_OK, evaluate_alerts


def _make_minimal_host(tmp_path: Path, *, live: bool = False, search=None, dr=None,
                       deadline_utc: str | None = None, evals=None, submit=None):
    run = tmp_path / "run1"
    private = tmp_path / "private"
    (run / "work").mkdir(parents=True)
    (private / "host").mkdir(parents=True)
    ensure_inbox_dir(run)
    if evals is None:
        evals = SimpleNamespace(rows=lambda: [], status=lambda cid: {"id": cid, "state": "scored", "delivery": {"ok": True}})
    if submit is None:
        submit = Submissions(private, evals, time.time() + 600, time.time() + 900, fixture=True)
    assets = SimpleNamespace(search=lambda q: {"matches": 0, "results": []}, mounts=lambda: {})
    host = Host(
        run, private, evals, submit, assets, time.time() + 600, 1,
        live=live, search=search, dr=dr, competition_deadline_utc=deadline_utc,
    )
    submit.on_circuit_breaker = host.record_circuit_breaker
    return host, run, private


def _unix_http(sock_path: Path, method: str, target: str, body: dict | None = None) -> tuple[int, dict]:
    conn = UnixHTTPConnection(sock_path, timeout=10)
    try:
        headers = {}
        raw = b""
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(raw))
        conn.request(method, target, body=raw if body is not None else None, headers=headers)
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf-8"))
        return resp.status, data
    finally:
        conn.close()


# ==============================================================================
# A1: Mid-Run Live Steering (Inbox + HTTP + RPC + Trajectory Archive)
# ==============================================================================

def test_a1_inbox_live_steering_http_rpc_and_trajectory(tmp_path):
    host, run, private = _make_minimal_host(tmp_path)

    n1 = append_note(run, "Focus on feature engineering for blackout windows.", sender="owner")
    n2 = append_note(run, "Try LightGBM + CatBoost blend.", sender="owner")
    assert n1["note_id"] == "note-0001"
    assert n2["note_id"] == "note-0002"
    assert (run / "inbox/notes.jsonl").is_file()
    assert "note-0001" in (run / "inbox/INBOX.md").read_text(encoding="utf-8")
    assert "[OWNER_NOTE] note-0001" in (run / "LIVE_PROGRESS.log").read_text(encoding="utf-8")

    # Status shows unread count + notice
    st = host.status()
    assert st["unread_notes_count"] == 2
    assert "rsi inbox" in st["unread_notes_notice"]

    # Test both HTTP endpoints and JSON-RPC over the same HostSocket
    with TemporaryDirectory(prefix="g2in-", dir="/tmp") as sdir:
        sock = Path(sdir) / "host.sock"
        with serve(HostSocket(sock, host)):
            code, data = _unix_http(sock, "GET", "/v1/inbox")
            assert code == 200 and data["unread_count"] == 2 and len(data["notes"]) == 2

            code, acked = _unix_http(sock, "POST", "/v1/inbox/ack", {"note_id": "note-0001"})
            assert code == 200 and acked["acked"] == ["note-0001"] and acked["unread_count"] == 1

            # JSON-RPC inbox.list only shows unread by default, --all shows both
            rpc_unread = rpc_call("inbox.list", {"include_all": False}, path=sock)
            assert len(rpc_unread["notes"]) == 1 and rpc_unread["notes"][0]["note_id"] == "note-0002"
            rpc_all = rpc_call("inbox.list", {"include_all": True}, path=sock)
            assert len(rpc_all["notes"]) == 2 and rpc_all["notes"][0]["read"] is True

            # Ack remaining via RPC
            rpc_ack = rpc_call("inbox.ack", {"ack_all": True}, path=sock)
            assert rpc_ack["unread_count"] == 0

            st_after = rpc_call("status", {}, path=sock)
            assert st_after["unread_notes_count"] == 0
            assert "unread_notes_notice" not in st_after

    # Trajectory archive preserves INBOX.md and notes.jsonl
    write_object(private / "RUN.json", {"run_id": run.name, "host": "gpu16", "phase": "sealed", "direction": 1})
    assemble_trajectory(run, private, research_stop="native_finished", task="traffic")
    assert (run / "trajectory/INBOX.md").is_file()
    assert (run / "trajectory/notes.jsonl").is_file()
    assert "blackout windows" in (run / "trajectory/INBOX.md").read_text(encoding="utf-8")


# ==============================================================================
# A2: Live-Only Async Deep Research Wrapper (Mock Executable, Replay OFF, Quotas)
# ==============================================================================

def _write_mock_web_research(path: Path, *, mode: str = "ok", sleep_sec: float = 0.05) -> Path:
    script = f"""#!/usr/bin/env python3
import argparse, json, pathlib, sys, time
ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
pr = sub.add_parser("run")
pr.add_argument("--provider", required=True)
pr.add_argument("--prompt", required=True)
pr.add_argument("--slug", default="topic")
pr.add_argument("--remote-dir", required=True)
pr.add_argument("--max-minutes", type=int, default=30)
pr.add_argument("--wait", action="store_true")
pr.add_argument("--json", action="store_true")
pr.add_argument("--request-id", required=True)
pr.add_argument("--model")
pr.add_argument("--thinking")
pr.add_argument("--cleanup")
args = ap.parse_args()
time.sleep({sleep_sec})
out_dir = pathlib.Path(args.remote_dir)
out_dir.mkdir(parents=True, exist_ok=True)
if "{mode}" == "fail":
    sys.stderr.write("ERROR: Mac 18795 gateway returned HTTP 503 overloaded\\n")
    sys.exit(2)
report = out_dir / (args.slug + ".md")
report.write_text("# Deep Research Report\\nProvider: " + args.provider + "\\nTopic: " + args.prompt + "\\n", encoding="utf-8")
print(json.dumps({{"job_id": "mac-job-1", "status": "done", "provider": args.provider, "gpu16_path": str(report)}}))
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)
    return path


def test_a2_deep_research_replay_403_and_live_async_quotas_and_errors(tmp_path):
    # 1. Replay mode MUST unconditionally return HTTP 403
    replay_host, _, _ = _make_minimal_host(tmp_path / "replay", live=False)
    with TemporaryDirectory(prefix="g2dr0-", dir="/tmp") as sdir:
        sock = Path(sdir) / "host.sock"
        with serve(HostSocket(sock, replay_host)):
            code, data = _unix_http(sock, "POST", "/v1/dr/submit", {"topic": "SOTA mass spec", "provider": "auto"})
            assert code == 403
            assert data["ok"] is False and "replay" in data["message"].lower()
            code_l, _ = _unix_http(sock, "GET", "/v1/dr/list")
            assert code_l == 403

    # 2. Live mode with mock executable: async submit, concurrency guard, run & daily quotas, trajectory archive
    mock_ok = _write_mock_web_research(tmp_path / "mock-web-research-ok", mode="ok", sleep_sec=0.15)
    daily_ledger = tmp_path / "daily-dr.json"
    live_root = tmp_path / "live"
    live_host, run, private = _make_minimal_host(live_root, live=True)
    dr = DeepResearchManager(
        run, private, live=True, web_research_bin=mock_ok,
        max_per_run=2, max_per_day=3, max_concurrent=1,
        daily_ledger_path=daily_ledger, gateway_health_url=None,
        transient_retry_backoffs=(), on_error=live_host.record_tool_error,
    )
    live_host.dr = dr

    with TemporaryDirectory(prefix="g2dr1-", dir="/tmp") as sdir:
        sock = Path(sdir) / "host.sock"
        with serve(HostSocket(sock, live_host)):
            code1, r1 = _unix_http(sock, "POST", "/v1/dr/submit", {"topic": "transformer tabular SOTA", "provider": "gemini"})
            assert code1 == 200 and r1["ok"] is True and r1["provider"] == "gemini_dr"
            job1 = r1["job_id"]

            # Immediately submitting a second job while first is running hits max_concurrent=1 (429)
            code_conc, r_conc = _unix_http(sock, "POST", "/v1/dr/submit", {"topic": "second concurrent", "provider": "chatgpt"})
            assert code_conc == 429 and r_conc["error_code"] == "dr_concurrency_limit"

            # Wait for job1 to finish
            dr.wait_all(timeout=5.0)
            code_s1, st1 = _unix_http(sock, "GET", f"/v1/dr/status/{job1}")
            assert code_s1 == 200 and st1["status"] == "done" and st1["report_path"].startswith(f"/inputs/gen2/dr/{job1}/")
            assert any((run / "dr" / job1).glob("*.md"))

            # Submit second job (reaches max_per_run=2)
            code2, r2 = _unix_http(sock, "POST", "/v1/dr/submit", {"topic": "post-processing calibration", "provider": "chatgpt"})
            assert code2 == 200 and r2["provider"] == "chatgpt_dr"
            dr.wait_all(timeout=5.0)

            # Third job in same run hits max_per_run=2 (429)
            code3, r3 = _unix_http(sock, "POST", "/v1/dr/submit", {"topic": "third exceeds run quota", "provider": "auto"})
            assert code3 == 429 and r3["error_code"] == "dr_run_quota_exceeded"

            code_list, listed = _unix_http(sock, "GET", "/v1/dr/list")
            assert code_list == 200 and len(listed["jobs"]) == 2
            assert listed["quota"]["run_used"] == 2 and listed["quota"]["day_used"] == 2

    # Archive DR into trajectory/dr/
    write_object(private / "RUN.json", {"run_id": run.name, "host": "gpu16", "phase": "sealed", "direction": 1})
    assemble_trajectory(run, private, research_stop="native_finished", task="kaggle")
    assert any((run / "trajectory/dr" / job1).glob("*.md"))

    # 3. Second run shares daily ledger (2 used -> 1 left -> 4th hits max_per_day=3) + failure error surfacing
    mock_fail = _write_mock_web_research(tmp_path / "mock-web-research-fail", mode="fail", sleep_sec=0.02)
    live_host2, run2, priv2 = _make_minimal_host(tmp_path / "live2", live=True)
    dr2 = DeepResearchManager(
        run2, priv2, live=True, web_research_bin=mock_fail,
        max_per_run=2, max_per_day=3, max_concurrent=1,
        daily_ledger_path=daily_ledger, gateway_health_url=None,
        transient_retry_backoffs=(), on_error=live_host2.record_tool_error,
    )
    live_host2.dr = dr2
    res_fail_sub = live_host2.dispatch("dr.submit", {"topic": "failing dr test", "provider": "auto"})
    assert res_fail_sub["ok"] is True
    dr2.wait_all(timeout=5.0)
    st_fail = live_host2.dispatch("dr.status", {"job_id": res_fail_sub["job_id"]})
    assert st_fail["ok"] is False and st_fail["status"] == "failed" and st_fail["exit_code"] == 2
    assert "503" in (st_fail["stderr_snippet"] or "")
    assert "[TOOL_ERROR]" in (run2 / "LIVE_PROGRESS.log").read_text(encoding="utf-8")
    assert live_host2.tool_errors["dr"] >= 1

    # Daily quota now 3/3 -> next submit denied with dr_daily_quota_exceeded
    res_daily = live_host2.dispatch("dr.submit", {"topic": "exceeds daily quota", "provider": "auto"})
    assert res_daily["ok"] is False and res_daily["error_code"] == "dr_daily_quota_exceeded" and res_daily["http_status"] == 429


# ==============================================================================
# A3: Extra pip Auto-Freeze + REPRODUCE_SHELL.sh
# ==============================================================================

def _fake_dist(site_dir: Path, name: str, version: str, *, editable: bool = False):
    dist_info = site_dir / f"{name.replace('-', '_')}-{version}.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8")
    if editable:
        (dist_info / "direct_url.json").write_text(
            json.dumps({"url": "file:///scratch/local_pkg", "dir_info": {"editable": True}}),
            encoding="utf-8",
        )


def test_a3_extra_requirements_diff_and_reproduce_shell(tmp_path):
    base_site = tmp_path / "base_site"
    venv_site = tmp_path / "venv_site"
    _fake_dist(base_site, "torch", "2.6.0")
    _fake_dist(base_site, "numpy", "2.1.0")
    _fake_dist(venv_site, "torch", "2.6.0")          # identical to base -> skip
    _fake_dist(venv_site, "optuna", "4.1.0")         # new extra -> keep
    _fake_dist(venv_site, "numpy", "2.2.0")          # upgraded -> keep
    _fake_dist(venv_site, "pip", "24.3")             # base tooling -> skip
    _fake_dist(venv_site, "my-scratch", "0.1.0", editable=True)  # local editable -> skip

    # Execute the actual CONTAINER_FREEZE_PY container script logic with isolated fake site-packages & /work target.
    out_req = tmp_path / "work/.gen2/extra-requirements.txt"
    patched_script = (
        CONTAINER_FREEZE_PY
        .replace(
            '[pathlib.Path(sysconfig.get_path("purelib")), pathlib.Path(sysconfig.get_path("platlib"))]',
            f'[pathlib.Path({str(venv_site)!r})]',
        )
        .replace(
            'for root in (pathlib.Path("/python-env"), pathlib.Path("/opt/ml-runtime")):\n    if root.is_dir():\n        base_dirs.extend(root.glob("lib/python*/site-packages"))',
            f'base_dirs = [pathlib.Path({str(base_site)!r})]',
        )
        .replace('pathlib.Path("/work/.gen2/extra-requirements.txt")', f'pathlib.Path({str(out_req)!r})')
    )
    proc = subprocess.run([sys.executable, "-c", patched_script], check=True, capture_output=True, text=True)
    frozen_payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert frozen_payload["ok"] is True
    assert frozen_payload["packages"] == ["numpy==2.2.0", "optuna==4.1.0"]
    assert out_req.read_text(encoding="utf-8").splitlines()[1:] == ["numpy==2.2.0", "optuna==4.1.0"]

    # Also verify freeze_in_container parses container stdout cleanly.
    fake_docker = SimpleNamespace(
        read=lambda cmd, timeout=15: subprocess.CompletedProcess(cmd, 0, stdout=proc.stdout, stderr="")
    )
    assert freeze_in_container(fake_docker, "fake-box")["packages"] == ["numpy==2.2.0", "optuna==4.1.0"]

    run_dir = tmp_path / "run_repro"
    (run_dir / "work").mkdir(parents=True)
    script = write_reproduce_shell(
        run_dir,
        run_id="demo-run-01",
        host="gpu16",
        image="gen2-dev:full",
        python_env="/mnt/zt/local/runtimes/ml-py311-full",
        work_dir=run_dir / "work",
        trajectory_dir=run_dir / "trajectory",
        uid=1001,
        gid=1001,
        public_mounts={"/inputs/gen2": run_dir / "public-config"},
        snapshot_sha="abc1234",
        snapshot_path=str(run_dir / "_host_snapshot"),
        best_candidate={"id": "e-best123", "dev_score": 0.9123},
    )
    assert script.is_file()
    assert bool(script.stat().st_mode & stat.S_IXUSR)
    text = script.read_text(encoding="utf-8")
    assert "demo-run-01" in text and "e-best123" in text and "--gpu" in text and "--cmd" in text
    check = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert check.returncode == 0, check.stderr


# ==============================================================================
# A4: Single-Host Multi-GPU Atomic Group Lease
# ==============================================================================

def test_a4_multi_gpu_atomic_lease_docker_syntax_and_stop_verified_release(tmp_path):
    ledger = GpuLedger(tmp_path / "gpu_sched.json")
    cards = {
        0: Card(0, "GPU-aaaa", "NVIDIA A100-SXM4-80GB", 81920, 81900, 0),
        1: Card(1, "GPU-bbbb", "NVIDIA A100-SXM4-80GB", 81920, 81900, 0),
        2: Card(2, "GPU-cccc", "NVIDIA A100-SXM4-80GB", 81920, 10000, 60000),  # busy foreign
    }
    probe = lambda: cards
    contract_2 = GpuContract(16, gpu_count=2)

    # Atomic rollback when requesting 3 GPUs but only 2 are free -> 0 reservations leaked
    with pytest.raises(TargetBusy):
        ledger.claim_group("gpu16", "runA", 1234, time.time() + 600, GpuContract(16, gpu_count=3), probe, container_name="box-a")
    assert not (tmp_path / "gpu_sched.json").exists()

    # Atomic rollback when explicit --gpu-indices includes a busy card (0, 2) -> 0 leaked!
    with pytest.raises(TargetBusy):
        ledger.claim_group("gpu16", "runA", 1234, time.time() + 600, contract_2, probe, container_name="box-a", indices=(0, 2))
    assert not (tmp_path / "gpu_sched.json").exists()

    # Acquire 2 GPUs atomically
    lease = ledger.claim_group("gpu16", "runA", 1234, time.time() + 600, contract_2, probe, container_name="box-a", indices=(0, 1))
    assert lease["gpu_count"] == 2
    assert lease["gpu_indices"] == [0, 1]
    assert lease["gpu_uuids"] == ["GPU-aaaa", "GPU-bbbb"]
    assert len(lease["job_ids"]) == 2

    # Concurrent second run cannot steal either leased card
    with pytest.raises(TargetBusy):
        ledger.claim("gpu16", "runB", 5678, time.time() + 600, GpuContract(16, gpu_count=1), probe, container_name="box-b")

    # Docker 29.5.3 exact multi-UUID syntax
    seen = []

    class FakeDocker(Docker):
        def read(self, args, timeout=15):
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        def call(self, *args, timeout=20):
            seen.append(args)
            return "c" * 64

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    dk = FakeDocker("gen2-dev:full", python_env=tmp_path / "py")
    cid = dk.create("box-a", ["true"], work=tmp_path, scratch=scratch, sockets=tmp_path,
                    public={}, assets={}, limits=Limits(8, 16, 4), lease=lease)
    assert '"device=GPU-aaaa,GPU-bbbb"' in seen[0]
    ledger.bind_container(lease, cid)

    # Stop-verified release: refuses while container is still running
    assert ledger.release_container(lease, lambda _: "running", reason="test") is False
    assert ledger.for_container("gpu16", "runA", "box-a")["gpu_count"] == 2

    # Once stopped, BOTH cards are released atomically
    assert ledger.release_container(lease, lambda _: "not_running", reason="finished") is True
    assert ledger.for_container("gpu16", "runA", "box-a") is None
    # Both cards can now be claimed by runB
    lease_b = ledger.claim_group("gpu16", "runB", 5678, time.time() + 600, contract_2, probe, container_name="box-b")
    assert lease_b["gpu_indices"] == [0, 1]


# ==============================================================================
# A5: Board Adapter, Read-Only Preview Server & Zero-Token Watch Alert Script
# ==============================================================================

def test_a5_board_adapter_preview_server_and_watch_alert_dedup(tmp_path):
    runs_root = tmp_path / "runs"
    r1 = runs_root / "demo-gen2-run"
    (r1 / "inbox").mkdir(parents=True)
    (r1 / "trajectory").mkdir(parents=True)
    now = time.time()
    soon_deadline = (datetime.fromtimestamp(now + 4 * 3600, tz=timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")

    write_object(r1 / "RUN_MANIFEST.json", {"run_id": "demo-gen2-run", "competition": "casmi26", "competition_deadline_utc": soon_deadline})
    write_object(r1 / "LIVE_STATUS.json", {
        "run_id": "demo-gen2-run", "phase": "research", "updated_at": now, "elapsed_sec": 120.0,
        "remaining_sec": 1800, "dev_champion": {"id": "e-cand1", "dev_score": 0.75},
        "eval_queue": {"scored": 1}, "unread_notes_count": 1, "last_error": None,
        "submit_circuit_breaker": {"open": False}, "tool_errors": {},
        "competition_deadline_utc": soon_deadline,
    })
    write_object(r1 / "BOARD_SUMMARY.json", {"schema": "gen2-thin-board-v1", "run_id": "demo-gen2-run", "phase": "research", "direction": 1})
    write_object(r1 / "COST_SUMMARY.json", {"schema": "gen2-cost-summary-v1", "upstream_mode": "subscription", "usd_spent": 0.0, "requests": 4})
    (r1 / "LIVE_PROGRESS.log").write_text("[2026-12-06 00:00:00 UTC] [PHASE] init -> research\n", encoding="utf-8")
    (r1 / "inbox/INBOX.md").write_text("# Inbox\nNote 1\n", encoding="utf-8")
    (r1 / "trajectory/TRAJECTORY.md").write_text("# Trajectory\nDone\n", encoding="utf-8")

    # Board adapter discovery + run parser (live watch-alert entrypoint)
    discovered = discover_gen2_run_dirs(state_root=None, runs_roots=(runs_root,))
    assert len(discovered) == 1
    parsed = parse_gen2_run(discovered[0][0], private_dir=discovered[0][1], now=now)
    assert parsed["final_selection_status"] == "critical_6h"

    # Zero-token watch alert script: first poll emits NEW_BEST_SCORE + NEEDS_MANUAL_FINAL_SELECTION (exit 20)
    state_file = tmp_path / "watch-state.json"
    alerts1, code1 = evaluate_alerts(run_dirs=(r1,), state_file=state_file, now=now)
    codes1 = {a["code"] for a in alerts1}
    assert code1 == EXIT_ALERT and "NEEDS_MANUAL_FINAL_SELECTION" in codes1 and "NEW_BEST_SCORE" in codes1

    # Second poll with unchanged state -> deduplicated, exit 0!
    alerts2, code2 = evaluate_alerts(run_dirs=(r1,), state_file=state_file, now=now + 10)
    assert code2 == EXIT_OK and alerts2 == []

    # Score improves + run finishes cleanly -> NEW_BEST_SCORE + RUN_FINISHED (exit 10)
    write_object(r1 / "LIVE_STATUS.json", {
        "run_id": "demo-gen2-run", "phase": "sealed", "updated_at": now + 60,
        "dev_champion": {"id": "e-cand2", "dev_score": 0.88},
        "eval_queue": {"scored": 2}, "last_error": None,
        "submit_circuit_breaker": {"open": False}, "tool_errors": {},
        "competition_deadline_utc": soon_deadline,
    })
    alerts3, code3 = evaluate_alerts(run_dirs=(r1,), state_file=state_file, now=now + 60)
    assert code3 == EXIT_INFO and {a["code"] for a in alerts3} == {"RUN_FINISHED", "NEW_BEST_SCORE"}

    # Circuit breaker opens -> RUN_ERROR (exit 20)
    write_object(r1 / "LIVE_STATUS.json", {
        "run_id": "demo-gen2-run", "phase": "sealed", "updated_at": now + 120,
        "dev_champion": {"id": "e-cand2", "dev_score": 0.88},
        "eval_queue": {"scored": 2}, "last_error": None,
        "submit_circuit_breaker": {"open": True, "reason": "submissions_disabled"}, "tool_errors": {},
        "competition_deadline_utc": soon_deadline,
    })
    alerts4, code4 = evaluate_alerts(run_dirs=(r1,), state_file=state_file, now=now + 120)
    assert code4 == EXIT_ALERT and {a["code"] for a in alerts4} == {"RUN_ERROR"}


# ==============================================================================
# B1: Judge Factual Telemetry + STRICT Anti-Leakage Residual Gate
# ==============================================================================

def test_b1_eval_telemetry_and_strict_secret_label_anti_leakage(tmp_path):
    secret_rows = [
        {"id": "secret_row_1", "y_true": 98765.4321, "y_pred": 98700.0, "error": -65.4321},
        {"id": "secret_row_2", "y_true": 12345.6789, "y_pred": 12345.0, "error": -0.6789},
        {"id": "secret_row_3", "y_true": 55555.0, "y_pred": float("nan"), "error": float("nan")},
    ]

    # 1. Default expose_val_residuals=False MUST NEVER leak y_true or row IDs
    tel_blind = build_eval_telemetry(
        {"dev_score": 0.85, "sample_count": 3, "per_sample_errors": secret_rows},
        eval_wall_sec=0.3,
        vram_peak=(4096, 81920),
        telemetry_config={
            "expose_val_residuals": False,
            "full_test_samples": 3000,
            "inference_budget_sec": 60.0,  # exceeded (300s > 60s), informational ONLY (never blocking)
        },
    )
    serialized = json.dumps(tel_blind)
    assert "98765.4321" not in serialized
    assert "12345.6789" not in serialized
    assert "secret_row_1" not in serialized
    assert "worst_residuals" not in tel_blind
    assert tel_blind["error_quantiles"] is not None
    assert tel_blind["nan_or_inf_count"] == 1
    assert tel_blind["peak_vram_mb"] == 4096 and tel_blind["total_vram_mb"] == 81920
    assert tel_blind["ms_per_sample"] == 100.0
    assert tel_blind["estimated_full_test_sec"] == 300.0
    assert tel_blind["within_inference_budget"] is False

    # 2. When expose_val_residuals=True (public OOF), worst_residuals IS emitted
    tel_open = build_eval_telemetry(
        {"dev_score": 0.85, "sample_count": 3, "per_sample_errors": secret_rows},
        eval_wall_sec=0.3,
        vram_peak=(None, None),
        telemetry_config={"expose_val_residuals": True},
    )
    assert tel_open["peak_vram_mb"] is None and tel_open["total_vram_mb"] is None
    assert len(tel_open["worst_residuals"]) == 2
    assert tel_open["worst_residuals"][0]["id"] == "secret_row_1"
    assert tel_open["worst_residuals"][0]["y_true"] == 98765.4321

    # 3. End-to-end EvalQueue + Host.dispatch("eval.status") anti-leakage proof
    run = tmp_path / "run_eval"
    private = tmp_path / "priv_eval"
    (run / "work/cand").mkdir(parents=True)
    (run / "work/cand/run.py").write_text("print('ok')\n", encoding="utf-8")
    (private / "host").mkdir(parents=True)

    scorer = tmp_path / "scorer.py"
    scorer.write_text(
        "import json\n"
        "print(json.dumps({'dev_score': 0.91, 'sample_count': 2, "
        "'per_sample_errors': [{'id': 'hidden_id_99', 'y_true': 424242.5, 'y_pred': 400000.0, 'error': -24242.5}, "
        "{'id': 'hidden_id_100', 'y_true': 10.0, 'y_pred': 9.0, 'error': -1.0}]}))\n",
        encoding="utf-8",
    )
    stages = [("score", 10, lambda row, art: [sys.executable, str(scorer)])]
    eq = EvalQueue(
        private / "host", run / "work", ("rmse", "val", 0), time.time() + 60, stages,
        telemetry_config={"expose_val_residuals": False, "vram_sampler": lambda: (2048, 81920)},
    )
    try:
        sub_res = eq.submit({"artifact": "cand", "entry": "run.py"})
        cid = sub_res["eval_id"]
        for _ in range(100):
            st = eq.status(cid)
            if st["state"] == "scored":
                break
            time.sleep(0.05)
        assert eq.status(cid)["state"] == "scored"
        submit_stub = Submissions(private, eq, time.time() + 60, time.time() + 120, fixture=True)
        host = Host(run, private, eq, submit_stub, SimpleNamespace(mounts=lambda: {}), time.time() + 60, 1)
        box_view = host.dispatch("eval.status", {"id": cid})
        box_json = json.dumps(box_view)
        assert "424242.5" not in box_json and "hidden_id_99" not in box_json and "worst_residuals" not in box_view["telemetry"]
        assert box_view["telemetry"]["sample_count"] == 2
        assert box_view["telemetry"]["eval_wall_sec"] >= 0.0
        assert box_view["telemetry"]["error_quantiles"]["max"] == 24242.5
    finally:
        eq.close()


# ==============================================================================
# B2: Revocation Circuit Breaker, COST_SUMMARY.json & Honest Tool Errors
# ==============================================================================

def test_b2_revocation_circuit_breaker_cost_summary_and_honest_tool_errors(tmp_path):
    def failing_search(provider, query):
        raise SearchTransportError("search_provider_http_402", "payment required (402)", http_status=402)

    host, run, private = _make_minimal_host(tmp_path, live=True, search=failing_search)

    # 1. Honest search error surfacing (NEVER returns empty [])
    s_err = host.dispatch("search", {"provider": "tavily", "query": "test"})
    assert s_err["ok"] is False and s_err["http_status"] == 402 and s_err["error_code"] == "search_provider_http_402"
    assert host.tool_errors["search"] == 1
    assert "[TOOL_ERROR]" in (run / "LIVE_PROGRESS.log").read_text(encoding="utf-8")

    # 2. Revocation circuit breaker trips permanently and short-circuits subsequent submits
    tripped = host.submit.inspect_platform_response({"blocked_reason": "submissions_disabled (HTTP 403)", "ref": "sub-99"})
    assert tripped is not None and tripped["open"] is True
    assert (private / "SUBMIT_CIRCUIT_BREAKER.json").is_file()
    assert "[CIRCUIT_BREAKER]" in (run / "LIVE_PROGRESS.log").read_text(encoding="utf-8")
    assert host.status()["submit_circuit_breaker"]["open"] is True

    sub_blocked = host.dispatch("submit", {"candidate": "e-cand1", "kind": "mid"})
    assert sub_blocked["ok"] is False
    assert sub_blocked["error_code"] == "submit_circuit_breaker_open"
    assert sub_blocked["retryable"] is False

    # 3. Unified COST_SUMMARY.json export with safe headers only (never leaking secrets)
    class FakeSSE:
        status = 200

        def __init__(self):
            self._chunks = [
                (
                    b'data: {"type":"response.created","response":{"id":"resp_1","model":"gen2-fixture"}}\n\n'
                    b'data: {"type":"response.completed","response":{"id":"resp_1","model":"gen2-fixture","usage":{"input_tokens":120,"output_tokens":30,"input_tokens_details":{"cached_tokens":20}}}}\n\n'
                ),
            ]

        def getheader(self, name, default=None):
            hdrs = {
                "content-type": "text/event-stream",
                "x-ratelimit-remaining-requests": "99",
                "x-codex-primary-used-percent": "12.5",
                "authorization": "Bearer sk-SECRET-DO-NOT-LEAK",
            }
            return hdrs.get(name.lower(), default)

        def isclosed(self):
            return not self._chunks

        def read1(self, n):
            return self._chunks.pop(0) if self._chunks else b""

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self._chunks.clear()

    class FakeSub:
        key = None
        policy = "pause"

        def quota(self):
            return {"policy": "pause", "used_percent": 12.5, "pause_until": None, "low": False}

        def request(self, endpoint, body, session, timeout):
            return SimpleNamespace(close=lambda: None), FakeSSE()

    cost_path = run / "COST_SUMMARY.json"
    budget = RequestBudget(private / "budget.db", run.name, time.time() + 60, **fixture_budget())
    with TemporaryDirectory(prefix="g2cost-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock, None, private / "model-relay.jsonl",
            budget=budget, subscription=FakeSub(), endpoint="/v1/responses",
            cost_summary_path=cost_path,
        )
        host.cost_relay = relay
        with serve(relay):
            conn = UnixHTTPConnection(sock, timeout=10)
            payload = json.dumps({"model": "gen2-fixture", "stream": True, "input": "hi"}).encode()
            conn.request("POST", "/v1/responses", payload, {"Content-Type": "application/json", "Content-Length": str(len(payload))})
            resp = conn.getresponse()
            assert resp.status == 200
            _ = resp.read()
            conn.close()

    cost_doc = read_object(cost_path, "cost summary")
    assert cost_doc["upstream_mode"] == "subscription"
    assert cost_doc["requests"] == 1
    assert cost_doc["input_tokens"] == 120 and cost_doc["output_tokens"] == 30 and cost_doc["cached_tokens"] == 20
    assert cost_doc["usd_spent"] == 0.0
    assert cost_doc["rate_limit_headers"]["x-ratelimit-remaining-requests"] == "99"
    assert "sk-SECRET" not in cost_path.read_text(encoding="utf-8")

    # 3b. Subscription HTTP 200 SSE with omitted Content-Type header (live chatgpt.com behavior)
    class FakeSSEMissingCT(FakeSSE):
        def getheader(self, name, default=None):
            if name.lower() == "content-type":
                return default
            return super().getheader(name, default)

    class FakeSubNoCT(FakeSub):
        def request(self, endpoint, body, session, timeout):
            return SimpleNamespace(close=lambda: None), FakeSSEMissingCT()

    budget2 = RequestBudget(private / "budget2.db", run.name + "-noct", time.time() + 60, **fixture_budget())
    with TemporaryDirectory(prefix="g2noct-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay2 = ModelRelay(sock, None, private / "model-relay-noct.jsonl",
                            budget=budget2, subscription=FakeSubNoCT(), endpoint="/v1/responses")
        with serve(relay2):
            conn = UnixHTTPConnection(sock, timeout=10)
            payload = json.dumps({"model": "gen2-fixture", "stream": True, "input": "hi"}).encode()
            conn.request("POST", "/v1/responses", payload, {"Content-Type": "application/json", "Content-Length": str(len(payload))})
            resp = conn.getresponse()
            assert resp.status == 200
            _ = resp.read()
            conn.close()

    # 4. EgressGate honest structured error body (HTTP 429 from upstream proxy preserved)
    egress_errors = []
    # Bind a dummy TCP server that responds HTTP/1.1 429 Too Many Requests to CONNECT
    fake_proxy = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    fake_proxy.bind(("127.0.0.1", 0))
    fake_proxy.listen(2)
    proxy_port = fake_proxy.getsockname()[1]

    def _serve_429():
        conn, _ = fake_proxy.accept()
        with conn:
            conn.recv(4096)
            conn.sendall(b"HTTP/1.1 429 Too Many Requests\r\nContent-Length: 0\r\n\r\n")

    t = threading.Thread(target=_serve_429, daemon=True)
    t.start()
    try:
        with TemporaryDirectory(prefix="g2eg-", dir="/tmp") as sdir:
            esock = Path(sdir) / "eg.sock"
            with serve(EgressGate(
                esock,
                domains=("pypi.org",),
                denied=frozenset(),
                resolve=lambda h, p, **kw: [(None, None, None, None, ("1.1.1.1", 0))],
                upstream=("127.0.0.1", proxy_port),
                on_error=lambda tool, code, msg, http_status=None: egress_errors.append((tool, code, http_status)),
            )):
                with socket.socket(socket.AF_UNIX) as cs:
                    cs.connect(str(esock))
                    cs.sendall(b"CONNECT pypi.org:443 HTTP/1.1\r\nHost: pypi.org:443\r\n\r\n")
                    raw = cs.recv(4096).decode("utf-8")
                    assert raw.startswith("HTTP/1.1 429")
                    body = json.loads(raw.split("\r\n\r\n", 1)[1])
                    assert body["ok"] is False and body["http_status"] == 429
        assert egress_errors and egress_errors[0][0] == "egress" and egress_errors[0][2] == 429
    finally:
        fake_proxy.close()
        t.join(timeout=2)


# ==============================================================================
# B3: Frozen Read-Only Host Code Snapshot Isolation
# ==============================================================================

def test_b3_frozen_host_snapshot_isolates_from_live_checkout_mutations(tmp_path):
    fake_repo = tmp_path / "repo"
    (fake_repo / "pkg").mkdir(parents=True)
    (fake_repo / "pkg/__init__.py").write_text("", encoding="utf-8")
    (fake_repo / "pkg/mod.py").write_text("VERSION = 'frozen-v1'\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(fake_repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(fake_repo), "config", "user.email", "test@local"], check=True)
    subprocess.run(["git", "-C", str(fake_repo), "config", "user.name", "Tester"], check=True)
    subprocess.run(["git", "-C", str(fake_repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(fake_repo), "commit", "-q", "-m", "init"], check=True)

    run_dir = tmp_path / "long_run"
    meta = create_host_snapshot(fake_repo, run_dir)
    snap_dir = Path(meta["snapshot_path"])
    assert meta["host_git_dirty"] is False
    assert meta["snapshot_method"] == "git_archive"
    assert len(meta["snapshot_sha256"]) == 64

    # Code file inside snapshot is read-only (no write bits)
    snap_mod = snap_dir / "pkg/mod.py"
    assert (snap_mod.stat().st_mode & 0o222) == 0

    # Mutate the live checkout AFTER snapshot creation
    (fake_repo / "pkg/mod.py").write_text("VERSION = 'mutated-v2'\n", encoding="utf-8")

    # Running Python with snapshot_env loads frozen-v1, NOT mutated-v2!
    env = snapshot_env(snap_dir, meta)
    out = subprocess.check_output(
        [sys.executable, "-B", "-c", "import pkg.mod as m; print(m.VERSION, m.__file__)"],
        env=env,
        text=True,
    ).strip()
    assert out.startswith("frozen-v1 ")
    assert str(snap_dir) in out

    # Cleanup helper safely removes read-only snapshot
    remove_snapshot(snap_dir)
    assert not snap_dir.exists()


# ==============================================================================
# B4: Seal Duplicate Artifact SHA-256 Dedup & Pre-Deadline Manual Selection
# ==============================================================================

def test_b4_seal_artifact_sha256_dedup_and_final_selection_statuses(tmp_path):
    private = tmp_path / "private"
    run_dir = tmp_path / "run_seal"
    (private / "host").mkdir(parents=True)
    run_dir.mkdir(parents=True)

    # Three candidates: cand_a (0.95) and cand_b (0.94) have IDENTICAL prediction sha256!
    # cand_c (0.90) has a distinct prediction sha256.
    rows = [
        {"id": "cand_a", "state": "scored", "dev_score": 0.95, "identity": {"sha256": "code_a"},
         "prediction_sha": {"test_pred": "same_pred_sha_111"}, "delivery": {"delivery_ready": True}},
        {"id": "cand_b", "state": "scored", "dev_score": 0.94, "identity": {"sha256": "code_b"},
         "prediction_sha": {"test_pred": "same_pred_sha_111"}, "delivery": {"delivery_ready": True}},
        {"id": "cand_c", "state": "scored", "dev_score": 0.90, "identity": {"sha256": "code_c"},
         "prediction_sha": {"test_pred": "distinct_pred_sha_222"}, "delivery": {"delivery_ready": True}},
    ]
    host_view = SimpleNamespace(
        run=run_dir, private=private, direction=1,
        evals=SimpleNamespace(rows=lambda: rows),
        public_scores=lambda: {},
    )
    receipt = select(host_view, {"id": "t0", "identity": {}}, "kaggle", top_k=2)
    assert receipt["refs"] == ["cand_a", "cand_c"]
    assert len(receipt["deduplicated_candidates"]) == 1
    dup = receipt["deduplicated_candidates"][0]
    assert dup["candidate_id"] == "cand_b" and dup["duplicate_of"] == "cand_a"
    assert dup["artifact_sha256"] == "same_pred_sha_111"
    assert (run_dir / "FINAL_SELECTION_RECEIPT.json").is_file()

    # Pre-deadline manual selection states
    now = 1_800_000_000.0
    iso = lambda delta_h: datetime.fromtimestamp(now + delta_h * 3600, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert evaluate_final_selection_status(run_dir, deadline_utc=None, now=now)["status"] == "not_applicable"
    assert evaluate_final_selection_status(run_dir, deadline_utc=iso(48), now=now)["status"] == "pending_manual_confirmation"
    assert evaluate_final_selection_status(run_dir, deadline_utc=iso(18), now=now)["status"] == "urgent_24h"
    assert evaluate_final_selection_status(run_dir, deadline_utc=iso(3), now=now)["status"] == "critical_6h"

    write_object(run_dir / "PLATFORM_FINAL_CONFIRMATION.json", {
        "confirmed": True,
        "confirmed_at_utc": iso(0),
        "confirmed_submission_ids": ["sub-101", "sub-102"],
        "operator": "zengzhitao",
    })
    conf = evaluate_final_selection_status(run_dir, deadline_utc=iso(3), now=now)
    assert conf["status"] == "confirmed" and conf["confirmed_submission_ids"] == ["sub-101", "sub-102"]


def test_cross_host_snapshot_binds_cli_entrypoint_and_shared_cuda(tmp_path, monkeypatch):
    import integrations.gen2_thin.box as box_mod

    fake_disk4 = tmp_path / "disk4"
    snap_box = fake_disk4 / "run/_host_snapshot/integrations/gen2_thin/box.py"
    snap_cli = fake_disk4 / "run/_host_snapshot/integrations/gen2_thin/cli.py"
    snap_ep = fake_disk4 / "run/_host_snapshot/docker/gen2-dev/entrypoint"
    for p in (snap_box, snap_cli, snap_ep):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("#!/bin/sh\n", encoding="utf-8")
        p.chmod(0o500)

    monkeypatch.setattr(box_mod, "DISK4", fake_disk4)
    monkeypatch.setattr(box_mod, "__file__", str(snap_box))

    seen = []

    class FakeRemoteDocker(box_mod.Docker):
        def read(self, args, timeout=15):
            if args[:2] == ("sh", "-c"):
                return SimpleNamespace(returncode=0, stdout="1005:1005\n", stderr="")
            if args[:2] == ("test", "-x") and str(box_mod.CUDA / "bin/nvcc") in args[2]:
                return SimpleNamespace(returncode=1, stdout="", stderr="")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        def call(self, *args, timeout=20):
            seen.append(args)
            return "c" * 64

    remote = FakeRemoteDocker("gen2-dev:full", ssh=("ssh", "zengzhitao@172.28.4.52"),
                              python_env=tmp_path / "ml-py311-full")
    assert remote.resolve_cuda_source() == box_mod.SHARED_CUDA
    remote.create("box-remote", ["true"], work=tmp_path, scratch=tmp_path, sockets=tmp_path,
                  public={}, assets={}, limits=box_mod.Limits(4, 16, 2),
                  lease={"gpu_uuid": "GPU-27779b79-0a8b-e967-5b6b-0f820aed10c8"})
    args = seen[-1]
    assert any(f"source={snap_cli},target=/usr/local/bin/rsi,readonly" in a for a in args)
    assert any(f"source={snap_ep},target=/usr/local/bin/gen2-entrypoint,readonly" in a for a in args)
    assert any(f"source={box_mod.SHARED_CUDA},target={box_mod.CUDA},readonly" in a for a in args)
