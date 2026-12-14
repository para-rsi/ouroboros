"""Tests for Item #395: Expanded evidence budget, noise filtering, CPU/work-log blind-spot closure & prompt guardrails."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

from board.run_summaries import (
    MAX_EVIDENCE_CHARS,
    MAX_FALSIFIED_CHARS,
    MAX_LLM_TIMEOUT_SECONDS,
    MAX_NOTES_CHARS,
    MAX_PROGRESS_LOG_CHARS,
    MAX_WORK_LOG_CHARS,
    SINGLE_RUN_SYSTEM_PROMPT,
    _collect_active_work_logs,
    _query_container_active_processes,
    build_run_evidence_digest,
    filter_progress_log_lines,
)


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _make_run(root: Path, run_id: str, *, phase: str = "research") -> Path:
    rdir = root / run_id
    rdir.mkdir(parents=True, exist_ok=True)
    now = time.time()
    _write_json(
        rdir / "BOARD_SUMMARY.json",
        {
            "schema": "gen2-thin-board-v1",
            "run_id": run_id,
            "phase": phase,
            "summary": f"{phase} | 3 scored",
            "heartbeat": now,
            "direction": 1,
            "remaining_sec": 3600,
            "subscription_quota": {
                "policy": "pause",
                "used_percent": 100.0,
                "quota_limit": 0,
                "pause_until": None,
                "low": False,
            },
            "dev_champion": {"id": "e-003", "dev_score": 0.799787, "state": "scored"},
        },
    )
    _write_json(
        rdir / "LIVE_STATUS.json",
        {
            "schema": "gen2-thin-board-v1",
            "run_id": run_id,
            "phase": phase,
            "elapsed_sec": 7200,
            "remaining_sec": 3600,
            "updated_at": now,
            "container_id": "gen2-enveda-box-01",
        },
    )
    _write_json(
        rdir / "RUN_MANIFEST.json",
        {
            "schema": "gen2-thin-manifest-v1",
            "run_id": run_id,
            "competition": "enveda",
            "mode": "live",
            "worker": "gpu16",
        },
    )
    (rdir / "work").mkdir(parents=True, exist_ok=True)
    return rdir


def test_item395_constants_and_prompt_guardrails() -> None:
    assert MAX_EVIDENCE_CHARS == 36000
    assert MAX_NOTES_CHARS == 16000
    assert MAX_FALSIFIED_CHARS == 6000
    assert MAX_PROGRESS_LOG_CHARS == 8000
    assert MAX_LLM_TIMEOUT_SECONDS == 45.0
    assert MAX_WORK_LOG_CHARS == 4000

    # Prompt explicitly guards against both false-positive diagnoses
    assert "container_active_processes" in SINGLE_RUN_SYSTEM_PROMPT
    assert "active_work_logs" in SINGLE_RUN_SYSTEM_PROMPT
    assert "疑似空转" in SINGLE_RUN_SYSTEM_PROMPT
    assert "quota_limit=0" in SINGLE_RUN_SYSTEM_PROMPT
    assert "自动续跑" in SINGLE_RUN_SYSTEM_PROMPT
    assert "暂停风险" in SINGLE_RUN_SYSTEM_PROMPT


def test_item395_progress_log_noise_filtering_and_expanded_limits(tmp_path: Path) -> None:
    rdir = _make_run(tmp_path, "gen2-enveda-expanded")
    long_notes = "# Enveda Plan\n" + ("NOTE_BODY_" * 1400) + "\n# Final Milestone"
    long_falsified = "# Falsified\n" + ("DEAD_END_" * 550) + "\n# Last Entry"
    assert 12000 < len(long_notes) < MAX_NOTES_CHARS
    assert 4500 < len(long_falsified) < MAX_FALSIFIED_CHARS
    (rdir / "work" / "NOTES.md").write_text(long_notes, encoding="utf-8")
    (rdir / "work" / "FALSIFIED.md").write_text(long_falsified, encoding="utf-8")

    # Interleave 200 [SUMMARY] + telemetry noise lines with meaningful events
    prog_lines = []
    for i in range(80):
        prog_lines.append(
            f"[2026-12-14 06:{i % 60:02d}:00 UTC] [SUMMARY] elapsed={i}m rem=5h phase=research gpu1 0/81920MiB 0%"
        )
        prog_lines.append(f"[2026-12-14 06:{i % 60:02d}:01 UTC] [TELEMETRY] cpu=800% mem=12G")
        prog_lines.append(f"[2026-12-14 06:{i % 60:02d}:02 UTC] [HEARTBEAT] tick={i}")
        prog_lines.append(f"[2026-12-14 06:{i % 60:02d}:03 UTC] [EGRESS] silent_block telemetry endpoint")
        if i % 10 == 0:
            prog_lines.append(f"[2026-12-14 06:{i % 60:02d}:05 UTC] [EVAL] candidate e-{i:03d} dev_score=0.{750 + i}")
    (rdir / "LIVE_PROGRESS.log").write_text("\n".join(prog_lines) + "\n", encoding="utf-8")

    with patch("board.run_summaries._query_container_active_processes", return_value=[]):
        digest = build_run_evidence_digest(rdir, run_id="gen2-enveda-expanded")

    # Full long notes & falsified preserved (not truncated at old 2000/1500)
    assert "# Final Milestone" in digest["notes_excerpt"]
    assert len(digest["notes_excerpt"]) == len(long_notes)
    assert "# Last Entry" in digest["falsified_tail"]
    assert len(digest["falsified_tail"]) == len(long_falsified)

    # Pure [SUMMARY] and telemetry lines removed before truncation
    lp = digest["live_progress_tail"]
    assert "[SUMMARY]" not in lp
    assert "[TELEMETRY]" not in lp
    assert "[HEARTBEAT]" not in lp
    assert "silent_block telemetry" not in lp
    assert "[EVAL] candidate e-070" in lp
    assert "[EVAL] candidate e-000" in lp

    # quota_limit=0 exposed cleanly for auto-continue rule
    assert digest["subscription_quota"]["quota_limit"] == 0
    assert digest["subscription_quota"]["policy"] == "pause"
    assert digest["subscription_quota"]["low"] is False
    assert digest["subscription_quota"]["used_percent"] == 100.0

    serialized = json.dumps(digest, ensure_ascii=False, separators=(",", ":"))
    assert len(serialized) <= MAX_EVIDENCE_CHARS

    # Fallback when log contains ONLY [SUMMARY] lines
    only_summary = filter_progress_log_lines([f"[2026-12-14 06:0{i}:00 UTC] [SUMMARY] tick={i}" for i in range(6)])
    assert len(only_summary) == 3
    assert "tick=5" in only_summary[-1]


def test_item395_container_active_processes_and_silent_degradation(tmp_path: Path) -> None:
    fake_top = (
        "PID   %CPU ELAPSED STAT COMMAND\n"
        "101   0.0  01:12:00 Ss  /bin/bash /entrypoint.sh\n"
        "2353 640.5 00:18:44 Rl  python3 search_arc.py --workers 8 --api-key=SUPER_SECRET_123\n"
        "2401  12.3 00:04:10 S   python3 rerank_cpu.py\n"
    )
    ok_res = subprocess.CompletedProcess(args=["docker"], returncode=0, stdout=fake_top, stderr="")
    with patch("board.run_summaries.subprocess.run", return_value=ok_res):
        procs = _query_container_active_processes("gen2-enveda-box-01")
    assert len(procs) == 2
    assert procs[0]["pid"] == "2353"
    assert procs[0]["cpu_pct"] == 640.5
    assert "SUPER_SECRET_123" not in procs[0]["cmd"]
    assert "<redacted>" in procs[0]["cmd"]
    assert procs[1]["pid"] == "2401"

    # Silent degradation: missing docker, timeout, non-zero exit, invalid ref
    with patch("board.run_summaries.subprocess.run", side_effect=FileNotFoundError("no docker")):
        assert _query_container_active_processes("gen2-enveda-box-01") == []
    with patch("board.run_summaries.subprocess.run", side_effect=subprocess.TimeoutExpired("docker", 2.0)):
        assert _query_container_active_processes("gen2-enveda-box-01") == []
    fail_res = subprocess.CompletedProcess(args=["docker"], returncode=1, stdout="", stderr="No such container")
    with patch("board.run_summaries.subprocess.run", return_value=fail_res):
        assert _query_container_active_processes("gen2-enveda-box-01") == []
    assert _query_container_active_processes("../bad;ref") == []

    # Active run includes container_active_processes; sealed run skips querying
    rdir_active = _make_run(tmp_path, "gen2-active-cpu", phase="research")
    with patch("board.run_summaries.subprocess.run", return_value=ok_res) as m_run:
        ev = build_run_evidence_digest(rdir_active, run_id="gen2-active-cpu")
        assert m_run.called
        assert len(ev.get("container_active_processes") or []) == 2

    rdir_sealed = _make_run(tmp_path, "gen2-sealed-cpu", phase="sealed")
    with patch("board.run_summaries.subprocess.run", return_value=ok_res) as m_run2:
        ev2 = build_run_evidence_digest(rdir_sealed, run_id="gen2-sealed-cpu")
        assert not m_run2.called
        assert "container_active_processes" not in ev2


def test_item395_active_work_logs_window_budget_and_lockbox_isolation(tmp_path: Path) -> None:
    now = 1_800_000_000.0
    rdir = _make_run(tmp_path, "gen2-work-logs-test", phase="research")

    # Active log within 5 min
    arc_log = rdir / "work" / "arc.log"
    arc_log.write_text("CELL arc iter=100 score=0.7998\n" * 200, encoding="utf-8")
    os.utime(arc_log, (now - 15, now - 15))

    # Nested active log within 5 min
    nested = rdir / "work" / "mini" / "qf_out.log"
    nested.parent.mkdir(parents=True, exist_ok=True)
    nested.write_text("QF_PROGRESS step=42 cpu_active=true\n", encoding="utf-8")
    os.utime(nested, (now - 60, now - 60))

    # Stale log (> 5 min old) MUST be ignored
    stale = rdir / "work" / "old.log"
    stale.write_text("OLD_STALE_LOG_SHOULD_NOT_APPEAR\n", encoding="utf-8")
    os.utime(stale, (now - 600, now - 600))

    # Forbidden lockbox / truth / host_truth / escaping symlink logs MUST be excluded
    for forbidden_dir, token in (
        ("lockbox", "FORBIDDEN_LOCKBOX_LOG_TOKEN"),
        ("truth", "FORBIDDEN_TRUTH_LOG_TOKEN"),
        ("host_truth", "FORBIDDEN_HOST_TRUTH_LOG_TOKEN"),
        ("sealed", "FORBIDDEN_SEALED_LOG_TOKEN"),
    ):
        fdir = rdir / "work" / forbidden_dir
        fdir.mkdir(parents=True, exist_ok=True)
        fp = fdir / "leak.log"
        fp.write_text(token + "\n", encoding="utf-8")
        os.utime(fp, (now - 5, now - 5))

    outside = tmp_path / "outside_truth.log"
    outside.write_text("OUTSIDE_SYMLINK_LOG_TOKEN\n", encoding="utf-8")
    os.utime(outside, (now - 5, now - 5))
    (rdir / "work" / "escape.log").symlink_to(outside)

    logs = _collect_active_work_logs(rdir, now=now)
    paths = [item["path"] for item in logs]
    assert paths == ["work/arc.log", "work/mini/qf_out.log"]
    total_tail_chars = sum(len(item["tail"]) for item in logs)
    assert total_tail_chars <= MAX_WORK_LOG_CHARS

    with patch("board.run_summaries._query_container_active_processes", return_value=[]):
        ev = build_run_evidence_digest(rdir, run_id="gen2-work-logs-test", now=now)
    serialized = json.dumps(ev, ensure_ascii=False)
    assert "work/arc.log" in serialized
    assert "work/mini/qf_out.log" in serialized
    for forbidden in (
        "OLD_STALE_LOG_SHOULD_NOT_APPEAR",
        "FORBIDDEN_LOCKBOX_LOG_TOKEN",
        "FORBIDDEN_TRUTH_LOG_TOKEN",
        "FORBIDDEN_HOST_TRUTH_LOG_TOKEN",
        "FORBIDDEN_SEALED_LOG_TOKEN",
        "OUTSIDE_SYMLINK_LOG_TOKEN",
    ):
        assert forbidden not in serialized
