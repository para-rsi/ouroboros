"""Unit tests for Gen 2 discovery, NOTES.md security, Darvin RO SQLite, Delivery Guard, and GPU leases."""

from __future__ import annotations

import fcntl
import json
import os
import sqlite3
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from board.cache import BoardStateStore
from board.config import BoardConfig
from board.gen2 import MAX_NOTES_BYTES, _read_proc_flock_writes, load_gen2_runs, read_gen2_notes
from board.lines import (
    build_unified_delivery_guard,
    enrich_gpu_machines_with_leases,
    load_authoritative_gpu_leases,
    load_darvin_line,
)
from board.server import create_server
from tests.helpers import (
    create_darvin_sqlite_ledger,
    make_isolated_board_config,
    running_board_server,
    write_json as _write_json,
)


def test_gen2_discovery_and_circuit_breaker_from_private_state(tmp_path: Path) -> None:
    disk4 = tmp_path / "disk4"
    run_dir = disk4 / "rsi-replay-eval-20261205" / "traffic-flow" / "gen2-runs" / "20261206T0543Z-gpu52-r3"
    state_dir = tmp_path / "gen2-host"
    priv_dir = state_dir / "20261206T0543Z-gpu52-r3"

    _write_json(
        run_dir / "RUN_MANIFEST.json",
        {
            "schema": "gen2-run-manifest-v1",
            "run_id": "20261206T0543Z-gpu52-r3",
            "competition": "traffic",
            "task": "traffic",
            "mode": "replay",
            "worker": "gpu52",
            "gpus": 1,
            "gpu_indices": [1],
        },
    )
    _write_json(
        run_dir / "BOARD_SUMMARY.json",
        {
            "schema": "gen2-thin-board-v1",
            "run_id": "20261206T0543Z-gpu52-r3",
            "phase": "research",
            "remaining_sec": 1800,
            "cost_summary": {
                "schema": "gen2-cost-summary-v1",
                "upstream_mode": "subscription",
                "model": "gpt-6-luna",
                "usd_spent": 0.0,
                "usd_budget": 10.0,
                "requests": 24,
                "errors": 1,
                "input_tokens": 120000,
                "output_tokens": 4200,
            },
            "subscription_quota": {"policy": "pause", "used_percent": 18.0, "pause_until": None, "low": False},
            "dev_champion": {
                "id": "cand-1",
                "dev_score": 0.9312,
                "delivery": {"probe_ok": True, "official_5fold_delivery": True},
            },
            "tool_errors": {"429": 1},
        },
    )
    _write_json(
        run_dir / "FINAL_SELECTION_RECEIPT.json",
        {
            "artifact_sha256s": ["aaa111", "bbb222"],
            "deduplicated_candidates": ["cand-1", "cand-2"],
        },
    )
    (run_dir / "work").mkdir(parents=True, exist_ok=True)
    (run_dir / "work" / "NOTES.md").write_text("# Iteration 1\nTested feature X.\n## Result\n+0.004\n", encoding="utf-8")

    _write_json(priv_dir / "RUN.json", {"run_id": "20261206T0543Z-gpu52-r3", "run_path": str(run_dir)})
    _write_json(
        priv_dir / "SUBMIT_CIRCUIT_BREAKER.json",
        {"open": True, "reason": "http_409_conflict", "ts_utc": "2026-12-06T05:50:00Z"},
    )

    # Also ensure legacy non-Gen-2 LIVE_STATUS.json (e.g. ASR) is ignored
    asr_dir = disk4 / "asr-experiments" / "jp5-legacy-r01"
    _write_json(asr_dir / "LIVE_STATUS.json", {"status": "ok", "loaded_instances": 3})

    # And single-artifact seal must NOT falsely trigger duplicate fingerprint (heterogeneous_pair_ok=None)
    single_dir = disk4 / "gen2-runs" / "single-seal-r1"
    _write_json(single_dir / "BOARD_SUMMARY.json", {"schema": "gen2-thin-board-v1", "run_id": "single-seal-r1", "phase": "sealed"})
    _write_json(single_dir / "FINAL_SELECTION_RECEIPT.json", {"artifact_sha256s": ["onlyone"]})

    runs = load_gen2_runs([str(disk4)], state_dir=state_dir, now=1796537000.0)
    assert len(runs) == 2
    by_id = {x["run_id"]: x for x in runs}
    assert "jp5-legacy-r01" not in by_id
    assert by_id["single-seal-r1"]["delivery_guard"]["heterogeneous_pair_ok"] is None
    assert by_id["single-seal-r1"]["delivery_guard"]["overall_level"] == "ok"
    r = by_id["20261206T0543Z-gpu52-r3"]
    assert r["run_id"] == "20261206T0543Z-gpu52-r3"
    assert r["effective_status"] == "running"
    assert r["cost_summary"]["upstream_mode"] == "subscription"
    assert r["subscription_quota"]["used_percent"] == 18.0
    assert r["dev_champion"]["delivery_probe_ok"] is True
    assert r["submit_circuit_breaker"]["open"] is True
    assert r["submit_circuit_breaker"]["reason"] == "http_409_conflict"
    assert r["delivery_guard"]["heterogeneous_pair_ok"] is True
    assert r["delivery_guard"]["circuit_breaker_open"] is True
    assert r["delivery_guard"]["overall_level"] == "crit"
    assert r["notes"]["exists"] is True
    assert r["notes"]["latest_heading"] == "Result"


def test_gen2_notes_security_traversal_and_symlink_escape(tmp_path: Path) -> None:
    disk4 = tmp_path / "disk4"
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET_KEY", encoding="utf-8")

    # 1. Valid run with normal NOTES.md
    ok_dir = disk4 / "gen2-runs" / "ok-run"
    _write_json(ok_dir / "BOARD_SUMMARY.json", {"run_id": "ok-run", "phase": "sealed"})
    (ok_dir / "work").mkdir(parents=True, exist_ok=True)
    (ok_dir / "work" / "NOTES.md").write_text("# Hello\nSafe notes\n", encoding="utf-8")

    payload, err = read_gen2_notes("ok-run", [str(disk4)])
    assert err is None and payload is not None
    assert "Safe notes" in payload["content"]
    assert payload["relative_path"] == "work/NOTES.md"

    # 2. Path traversal in run_id must be rejected with invalid_run_id
    for bad_id in ("../secret", "ok-run/../../etc/passwd", "a\\b", "", "ok\x00run"):
        p_bad, e_bad = read_gen2_notes(bad_id, [str(disk4)])
        assert p_bad is None and e_bad == "invalid_run_id"

    # 3. Symlink escape pointing outside run_dir must be forbidden
    esc_dir = disk4 / "gen2-runs" / "esc-run"
    _write_json(esc_dir / "BOARD_SUMMARY.json", {"run_id": "esc-run", "phase": "sealed"})
    (esc_dir / "work").mkdir(parents=True, exist_ok=True)
    (esc_dir / "work" / "NOTES.md").symlink_to(secret)

    p_esc, e_esc = read_gen2_notes("esc-run", [str(disk4)])
    assert p_esc is None and e_esc == "forbidden_path"

    # 4. Large NOTES.md must truncate cleanly at MAX_NOTES_BYTES
    big_dir = disk4 / "gen2-runs" / "big-run"
    _write_json(big_dir / "BOARD_SUMMARY.json", {"run_id": "big-run", "phase": "sealed"})
    (big_dir / "trajectory").mkdir(parents=True, exist_ok=True)
    (big_dir / "trajectory" / "NOTES.md").write_text("A" * (MAX_NOTES_BYTES + 2048), encoding="utf-8")
    p_big, e_big = read_gen2_notes("big-run", [str(disk4)])
    assert e_big is None and p_big is not None
    assert p_big["truncated"] is True
    assert len(p_big["content"]) == MAX_NOTES_BYTES


def test_darvin_sqlite_readonly_aggregation(tmp_path: Path) -> None:
    repo = tmp_path / "darvin-repo"
    (repo / "competitions" / "action314").mkdir(parents=True)
    (repo / "competitions" / "action314" / "MANIFEST.yaml").write_text(
        "subnet_id: 314\nslug: action314\ntitle: 动作识别榜\nonline_best:\n  score: 84.39\n  submission_id: 68\n",
        encoding="utf-8",
    )
    runs_dir = tmp_path / "darvin-runs"
    create_darvin_sqlite_ledger(
        runs_dir / "20261202-action314-r02" / "ledger" / "ledger.sqlite3",
        {"ui_subnet_id": 314, "api_subnet_id": 1000000314, "direction": "max", "title": "动作识别"},
        candidates=[{"id": "c1", "role": "candidate"}],
        bindings=[("c1", 16092, 212)],
        jobs=[
            {
                "job_id": "j1",
                "candidate_id": "c1",
                "task_id": "t1",
                "status": "SUCCEEDED",
                "final_score": 87.32,
                "updated_at": 1796000000,
            }
        ],
        local_results=[("c1", "lr1", "{}")],
    )

    res = load_darvin_line(repo_dir=repo, run_dirs=[str(runs_dir)])
    assert res["board_count"] == 1
    b = res["boards"][0]
    assert b["slug"] == "action314"
    assert b["best_score"] == 87.32
    assert b["online_best"]["score"] == 84.39
    assert b["succeeded_jobs"] == 1
    assert b["candidate_count"] == 1
    assert b["local_results_count"] == 1


def test_delivery_guard_and_gpu52_lease_enrichment(tmp_path: Path) -> None:
    benchmarks = {
        "comp-dup": {
            "group": "board",
            "ended": False,
            "final_selection": {
                "seconds_to_deadline": 12 * 3600,
                "receipt_exists": True,
                "required_accounts": ["zhitaoz"],
                "confirmed_accounts": [],
                "unconfirmed_accounts": ["zhitaoz"],
                "issues": [{"account": "zhitaoz", "reason": "duplicate_fingerprint"}],
                "submissions_url": "https://www.kaggle.com/competitions/comp-dup/submissions",
            },
        },
        "comp-ok": {
            "group": "board",
            "ended": False,
            "kaggle_url": "https://www.kaggle.com/competitions/comp-ok-full",
            "final_selection": {
                "seconds_to_deadline": 120 * 3600,
                "receipt_exists": True,
                "required_accounts": ["zhitaoz"],
                "confirmed_accounts": ["zhitaoz"],
                "unconfirmed_accounts": [],
                "issues": [],
            },
        },
        "comp-ok-full": {
            "group": "board",
            "ended": False,
            "kaggle_url": "https://www.kaggle.com/competitions/comp-ok-full",
            "final_selection": {
                "seconds_to_deadline": 120 * 3600,
                "receipt_exists": True,
                "required_accounts": ["zhitaoz"],
                "confirmed_accounts": ["zhitaoz"],
                "unconfirmed_accounts": [],
                "issues": [],
            },
        },
    }
    gen2_runs = [
        {
            "run_id": "g2-r1",
            "competition": "comp-ok",
            "effective_status": "running",
            "delivery_guard": {
                "heterogeneous_pair_ok": True,
                "manual_selection_status": "confirmed",
                "deploy_probe_ok": False,
                "circuit_breaker_open": False,
                "hours_to_deadline": 120.0,
                "overall_level": "warn",
            },
        }
    ]
    dg = build_unified_delivery_guard(benchmarks, gen2_runs)
    assert len(dg["items"]) == 2  # alias comp-ok-full deduplicated
    assert dg["by_competition"]["comp-ok-full"]["id"] == "comp-ok"
    assert dg["summary"]["duplicate_fp_count"] == 1
    assert dg["summary"]["urgent_manual_count"] == 1
    assert dg["summary"]["probe_failed_count"] == 1
    assert dg["by_competition"]["comp-dup"]["heterogeneous_pair_ok"] is False
    assert dg["by_competition"]["comp-dup"]["overall_level"] == "crit"
    assert dg["by_competition"]["comp-ok"]["deploy_probe_ok"] is False
    assert dg["by_competition"]["comp-ok"]["overall_level"] == "warn"

    sched = tmp_path / "rsi-global-gpu-sched.json"
    _write_json(
        sched,
        {
            "reservations": {
                "r1": {
                    "active": True,
                    "host": "gpu52",
                    "gpu_index": 1,
                    "run_id": "g2-r1",
                    "container_name": "gen2-abc",
                    "lease_until": 2000000000.0,
                },
                "r-old": {"active": False, "host": "gpu03", "gpu_index": 0, "run_id": "old"},
            }
        },
    )
    leases = load_authoritative_gpu_leases(sched, now=1999999000.0)
    assert leases["active_count"] == 1
    assert leases["leases"][0]["host"] == "gpu52"

    machines = [
        {"machine_id": "local", "name": "GPU16", "gpu_total": 7, "gpu_busy": 5, "gpus": [{"index": 0}]},
        {"machine_id": "gpu52", "name": "GPU52", "gpu_total": 6, "gpu_busy": 2, "gpus": [{"index": 0}, {"index": 1}]},
    ]
    enriched = enrich_gpu_machines_with_leases(machines, leases, gen2_runs)
    assert enriched[0]["name"] == "GPU52"
    assert enriched[0]["priority_pool"] is True
    assert enriched[0]["gpus"][1]["lease"]["run_id"] == "g2-r1"


def test_http_api_lines_and_gen2_notes_endpoints(tmp_path: Path) -> None:
    disk4 = tmp_path / "disk4"
    run_dir = disk4 / "gen2-runs" / "demo-r1"
    _write_json(run_dir / "BOARD_SUMMARY.json", {"run_id": "demo-r1", "phase": "sealed"})
    (run_dir / "work").mkdir(parents=True)
    (run_dir / "work" / "NOTES.md").write_text("# Demo\nLine 1\n", encoding="utf-8")

    cfg = make_isolated_board_config(
        tmp_path,
        roots=[str(tmp_path / "empty-r3")],
        gen2_roots=[str(disk4)],
        gen2_state_dir=tmp_path / "no-state",
        darvin_repo_dir=tmp_path / "no-darvin",
        rsi_research_dir=tmp_path / "no-res",
        shared_gpu_sched_path=tmp_path / "no-sched.json",
    )
    store = BoardStateStore(cfg, systemd_discoverer=lambda: [], cockpit_fetcher=lambda u, t: None)
    with running_board_server(store, cfg.web_dir) as (_srv, base_url, _opener):
        with urllib.request.urlopen(f"{base_url}/api/lines", timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert len(data["gen2_runs"]) == 1

        with urllib.request.urlopen(f"{base_url}/api/gen2/notes?run_id=demo-r1", timeout=5) as resp:
            assert resp.status == 200
            notes = json.loads(resp.read().decode("utf-8"))
            assert "Line 1" in notes["content"]

        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"{base_url}/api/gen2/notes?run_id=../bad", timeout=5)
        assert exc.value.code == 400


def test_dead_and_expired_gen2_runs_and_ghost_gpu_leases_filtered(tmp_path: Path) -> None:
    import subprocess
    import sys

    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    dead_pid = proc.pid
    proc.wait()

    disk4 = tmp_path / "disk4"
    t_now = 1800000000.0

    # 1) Gen 2 run whose controller_pid exited without sealing
    dead_dir = disk4 / "gen2-runs" / "dead-run-r1"
    _write_json(
        dead_dir / "BOARD_SUMMARY.json",
        {
            "schema": "gen2-thin-board-v1",
            "run_id": "dead-run-r1",
            "phase": "research",
            "heartbeat": t_now - 30.0,
            "gpu_lease": {
                "host": "gpu52",
                "gpu_index": 0,
                "controller_pid": dead_pid,
                "container_id": "cid-dead",
                "container_name": "gen2-dead",
                "lease_until": t_now + 3600.0,
                "active": True,
            },
        },
    )

    # 2) Gen 2 run with no controller_pid, expired lease_until, and stale updated_at
    exp_dir = disk4 / "gen2-runs" / "expired-run-r2"
    _write_json(
        exp_dir / "BOARD_SUMMARY.json",
        {
            "schema": "gen2-thin-board-v1",
            "run_id": "expired-run-r2",
            "phase": "research",
            "heartbeat": t_now - 1200.0,
            "gpu_lease": {
                "host": "gpu52",
                "gpu_index": 1,
                "lease_until": t_now - 600.0,
                "active": True,
            },
        },
    )

    runs = load_gen2_runs([str(disk4)], now=t_now)
    by_id = {r["run_id"]: r for r in runs}

    assert by_id["dead-run-r1"]["effective_status"] == "crashed"
    assert by_id["dead-run-r1"]["phase"] == "exited"
    # Item #426 v2: without confirmed container removal (box_stopped/container_removed),
    # crashing MUST NOT erase the GPU lease / container record.
    assert by_id["dead-run-r1"]["gpu_lease"] is not None
    assert by_id["dead-run-r1"]["container_id"] == "cid-dead"
    assert by_id["dead-run-r1"]["holds_gpu_lease"] is True

    assert by_id["expired-run-r2"]["effective_status"] == "crashed"
    assert by_id["expired-run-r2"]["phase"] == "expired"
    assert by_id["expired-run-r2"]["gpu_lease"] is None
    assert by_id["expired-run-r2"]["holds_gpu_lease"] is False

    # 3) rsi-global-gpu-sched.json expired and dead-pid reservations excluded from authoritative leases
    sched = tmp_path / "rsi-global-gpu-sched.json"
    _write_json(
        sched,
        {
            "reservations": {
                "res-expired": {
                    "active": True,
                    "host": "gpu52",
                    "gpu_index": 0,
                    "run_id": "expired-run-r2",
                    "lease_until": t_now - 300.0,
                },
                "res-dead-pid": {
                    "active": True,
                    "host": "gpu52",
                    "gpu_index": 1,
                    "run_id": "dead-run-r1",
                    "controller_pid": dead_pid,
                    "lease_until": t_now + 1800.0,
                },
                "res-live": {
                    "active": True,
                    "host": "gpu16",
                    "gpu_index": 0,
                    "run_id": "live-run",
                    "lease_until": t_now + 1800.0,
                },
            }
        },
    )
    # BASE-P1-1: dead-run-r1 crashed WITHOUT confirmed container removal (box_stopped!=True),
    # so its GPU lease MUST remain in authoritative GPU aggregation; expired-run-r2 is filtered out.
    leases = load_authoritative_gpu_leases(sched, gen2_runs=runs, now=t_now)
    lease_by_run = {l["run_id"]: l for l in leases["leases"]}
    assert leases["active_count"] == 2
    assert "live-run" in lease_by_run and lease_by_run["live-run"]["status"] == "running"
    assert "dead-run-r1" in lease_by_run and lease_by_run["dead-run-r1"]["status"] == "crashed_lease_held"
    assert "expired-run-r2" not in lease_by_run
    # Once container removal IS confirmed (box_stopped=True), dead-run-r1 lease is released from aggregation.
    runs_confirmed_stopped = [
        ({**r, "box_stopped": True, "holds_gpu_lease": False} if r["run_id"] == "dead-run-r1" else r)
        for r in runs
    ]
    leases_after = load_authoritative_gpu_leases(sched, gen2_runs=runs_confirmed_stopped, now=t_now)
    assert leases_after["active_count"] == 1
    assert leases_after["leases"][0]["run_id"] == "live-run"


def test_gen2_writer_lock_liveness_without_gpu_lease(tmp_path: Path) -> None:
    disk4 = tmp_path / "disk4"
    state_dir = tmp_path / "gen2-host"
    t_now = 1800000000.0

    # 1) No gpu_lease, writer.lock exists and is NOT locked -> crashed/exited
    dead_run_dir = disk4 / "gen2-runs" / "darvin-dead-nolock"
    dead_priv = state_dir / "darvin-dead-nolock"
    _write_json(
        dead_run_dir / "BOARD_SUMMARY.json",
        {
            "schema": "gen2-thin-board-v1",
            "run_id": "darvin-dead-nolock",
            "phase": "research",
            "heartbeat": t_now - 30.0,
            "remaining_sec": 3600,
            "container_id": "cid-should-clear",
        },
    )
    _write_json(
        dead_priv / "RUN.json",
        {"run_id": "darvin-dead-nolock", "run_path": str(dead_run_dir), "phase": "starting"},
    )
    (dead_priv / "writer.lock").write_text("", encoding="utf-8")

    # 2) No gpu_lease, writer.lock exists and IS actively locked -> running
    live_run_dir = disk4 / "gen2-runs" / "darvin-live-locked"
    live_priv = state_dir / "darvin-live-locked"
    _write_json(
        live_run_dir / "BOARD_SUMMARY.json",
        {
            "schema": "gen2-thin-board-v1",
            "run_id": "darvin-live-locked",
            "phase": "research",
            "heartbeat": t_now - 30.0,
            "remaining_sec": 3600,
            "container_id": "cid-live",
        },
    )
    _write_json(
        live_priv / "RUN.json",
        {"run_id": "darvin-live-locked", "run_path": str(live_run_dir), "phase": "starting"},
    )
    live_lock_path = live_priv / "writer.lock"
    live_lock_path.write_text("", encoding="utf-8")

    # 3) No writer.lock, but RUN.json has writer_exited_at -> crashed/exited
    exited_run_dir = disk4 / "gen2-runs" / "run-writer-exited-at"
    exited_priv = state_dir / "run-writer-exited-at"
    _write_json(
        exited_run_dir / "BOARD_SUMMARY.json",
        {
            "schema": "gen2-thin-board-v1",
            "run_id": "run-writer-exited-at",
            "phase": "research",
            "heartbeat": t_now - 30.0,
            "remaining_sec": 1800,
        },
    )
    _write_json(
        exited_priv / "RUN.json",
        {
            "run_id": "run-writer-exited-at",
            "run_path": str(exited_run_dir),
            "writer_exited_at": t_now - 10.0,
        },
    )

    # 4) Neither writer.lock nor writer_exited_at -> stays running (no false crash on synthetic/archive runs)
    synth_run_dir = disk4 / "gen2-runs" / "synthetic-nolock-file"
    synth_priv = state_dir / "synthetic-nolock-file"
    _write_json(
        synth_run_dir / "BOARD_SUMMARY.json",
        {
            "schema": "gen2-thin-board-v1",
            "run_id": "synthetic-nolock-file",
            "phase": "research",
            "heartbeat": t_now - 30.0,
            "remaining_sec": 1200,
        },
    )
    _write_json(
        synth_priv / "RUN.json",
        {"run_id": "synthetic-nolock-file", "run_path": str(synth_run_dir), "phase": "research"},
    )

    fd = os.open(str(live_lock_path), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runs = load_gen2_runs([str(disk4)], state_dir=state_dir, now=t_now)
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    by_id = {r["run_id"]: r for r in runs}

    assert by_id["darvin-dead-nolock"]["effective_status"] == "crashed"
    assert by_id["darvin-dead-nolock"]["phase"] == "exited"
    # Item #426 v2: container_id is preserved when box_stopped/container_removed is not confirmed.
    assert by_id["darvin-dead-nolock"]["container_id"] == "cid-should-clear"
    assert by_id["darvin-dead-nolock"]["remaining_sec"] is None
    assert "writer.lock" in (by_id["darvin-dead-nolock"]["last_error"] or "")

    assert by_id["darvin-live-locked"]["effective_status"] == "running"
    assert by_id["darvin-live-locked"]["phase"] == "research"
    assert by_id["darvin-live-locked"]["remaining_sec"] == 3600

    assert by_id["run-writer-exited-at"]["effective_status"] == "crashed"
    assert by_id["run-writer-exited-at"]["phase"] == "exited"

    assert by_id["synthetic-nolock-file"]["effective_status"] == "running"
    assert by_id["synthetic-nolock-file"]["phase"] == "research"

    # 5) _read_proc_flock_writes parses only active FLOCK WRITE rows
    mock_locks = tmp_path / "mock_proc_locks"
    mock_locks.write_text(
        "\n".join(
            [
                "1: FLOCK  ADVISORY  WRITE 1234 103:02:99999 0 EOF",
                "2: -> FLOCK  ADVISORY  WRITE 1235 103:02:88888 0 EOF",
                "3: FLOCK  ADVISORY  READ 1236 103:02:77777 0 EOF",
                "4: POSIX  ADVISORY  WRITE 1237 103:02:66666 0 EOF",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    parsed_locks = _read_proc_flock_writes(mock_locks)
    assert parsed_locks == {(0x103, 0x02, 99999)}


def test_gen2_skips_aborted_dirs_and_expires_stale_unleased_runs(tmp_path: Path) -> None:
    disk4 = tmp_path / "disk4"
    evo_runs = disk4 / "rsi-research" / "surface_evo_r1_20261208" / "runs"
    t_now = 1800000000.0

    # 1) Underscore-prefixed aborted scratch directories must be skipped by discovery
    for prefix in ("_aborted-gpu-switch-", "_aborted2-gpu-switch-"):
        _write_json(
            evo_runs / f"{prefix}evo-r1-v0-denoising-dirty-documents-s1337" / "BOARD_SUMMARY.json",
            {
                "schema": "gen2-thin-board-v1",
                "run_id": "evo-r1-v0-denoising-dirty-documents-s1337",
                "phase": "research",
                "heartbeat": t_now - 3600.0,
                "remaining_sec": 486,
            },
        )

    # Normal sealed sibling run under /rsi-research/ must stay discovered and infer line="research"
    _write_json(
        evo_runs / "evo-r1-v0-denoising-dirty-documents-s1337" / "BOARD_SUMMARY.json",
        {
            "schema": "gen2-thin-board-v1",
            "run_id": "evo-r1-v0-denoising-dirty-documents-s1337",
            "phase": "sealed",
            "heartbeat": t_now - 3600.0,
        },
    )

    # 2) Non-underscore run with no gpu_lease / no private_dir and expired research_end/submission_end + stale heartbeat
    _write_json(
        disk4 / "gen2-runs" / "stale-deadline-run" / "BOARD_SUMMARY.json",
        {
            "schema": "gen2-thin-board-v1",
            "run_id": "stale-deadline-run",
            "phase": "research",
            "heartbeat": t_now - 3600.0,
            "research_end": t_now - 1000.0,
            "submission_end": t_now - 950.0,
            "remaining_sec": 500,
            "container_id": "cid-stale-deadline",
        },
    )

    # 3) Non-underscore run without research_end/submission_end whose updated_at + remaining_sec expired
    _write_json(
        disk4 / "gen2-runs" / "stale-rem-run" / "BOARD_SUMMARY.json",
        {
            "schema": "gen2-thin-board-v1",
            "run_id": "stale-rem-run",
            "phase": "research",
            "heartbeat": t_now - 1800.0,
            "remaining_sec": 300,
            "container_id": "cid-stale-rem",
        },
    )

    # 4) Control run with fresh heartbeat and future deadline stays running
    _write_json(
        disk4 / "gen2-runs" / "fresh-run" / "BOARD_SUMMARY.json",
        {
            "schema": "gen2-thin-board-v1",
            "run_id": "fresh-run",
            "phase": "research",
            "heartbeat": t_now - 30.0,
            "research_end": t_now + 1200.0,
            "remaining_sec": 1200,
            "container_id": "cid-fresh",
        },
    )

    runs = load_gen2_runs([str(disk4)], now=t_now)
    by_name = {r["name"]: r for r in runs}

    assert "_aborted-gpu-switch-evo-r1-v0-denoising-dirty-documents-s1337" not in by_name
    assert "_aborted2-gpu-switch-evo-r1-v0-denoising-dirty-documents-s1337" not in by_name
    assert len(runs) == 4

    evo = by_name["evo-r1-v0-denoising-dirty-documents-s1337"]
    assert evo["phase"] == "sealed"
    assert evo["line"] == "research"

    stale_dl = by_name["stale-deadline-run"]
    assert stale_dl["effective_status"] == "crashed"
    assert stale_dl["phase"] == "expired"
    assert stale_dl["remaining_sec"] is None
    assert stale_dl["container_id"] is None
    assert "deadline expired" in (stale_dl["last_error"] or "")

    stale_rem = by_name["stale-rem-run"]
    assert stale_rem["effective_status"] == "crashed"
    assert stale_rem["phase"] == "expired"
    assert stale_rem["remaining_sec"] is None
    assert stale_rem["container_id"] is None

    fresh = by_name["fresh-run"]
    assert fresh["effective_status"] == "running"
    assert fresh["phase"] == "research"
    assert fresh["remaining_sec"] == 1200
    assert fresh["container_id"] == "cid-fresh"

