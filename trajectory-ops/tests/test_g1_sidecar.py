"""G1 offline fault-injection & Codex Must-Fix #1/#2/#3 + Quick-Fix #4 regression tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
from typing import Any

import pytest

from trajectory_ops.common import sha256_file
from trajectory_ops.sidecar import (
    ARCHIVE_SCHEMA_VERSION,
    LocalAndSshTransport,
    ScratchScanResult,
    SourceFileSpec,
    SourceJobSpec,
    TransportError,
    WorkerTransport,
    run_sidecar_archive,
)


class FakeWorkerTransport(WorkerTransport):
    """In-memory / local-fixture transport with configurable fault & race injection."""

    def __init__(
        self,
        *,
        running_by_host: dict[str, set[str]] | None = None,
        running_sequence: list[dict[str, set[str]]] | None = None,
        mounts_by_host: dict[str, dict[str, set[str]]] | None = None,
        fail_pull_jobs: set[str] | None = None,
        crash_mid_stage_jobs: set[str] | None = None,
        corrupt_transfer_jobs: set[str] | None = None,
        inject_extra_file_jobs: set[str] | None = None,
        fail_scan_hosts: set[str] | None = None,
    ) -> None:
        self.running_by_host = running_by_host or {}
        self.running_sequence = list(running_sequence or [])
        self.mounts_by_host = mounts_by_host or {}
        self._list_calls = 0
        self.fail_pull_jobs = set(fail_pull_jobs or set())
        self.crash_mid_stage_jobs = set(crash_mid_stage_jobs or set())
        self.corrupt_transfer_jobs = set(corrupt_transfer_jobs or set())
        self.inject_extra_file_jobs = set(inject_extra_file_jobs or set())
        self.fail_scan_hosts = set(fail_scan_hosts or set())
        self.inspected_scratches: list[tuple[str, str]] = []
        self.pulled_jobs: list[tuple[str, str, str]] = []
        self.container_filter_checks: list[tuple[str, str]] = []

    def _current_running(self, host: str) -> set[str]:
        if self.running_sequence:
            idx = min(self._list_calls, len(self.running_sequence) - 1)
            snap = self.running_sequence[idx]
            return set(snap.get(host, set()))
        return set(self.running_by_host.get(host, set()))

    def list_running_containers(self, host: str) -> set[str] | None:
        res = self._current_running(host)
        self._list_calls += 1
        return res

    def container_is_running(self, host: str, container_ref: str) -> bool | None:
        self.container_filter_checks.append((host, container_ref))
        return container_ref in self._current_running(host)

    def list_container_mount_sources(self, host: str) -> dict[str, set[str]] | None:
        if host in self.mounts_by_host:
            return self.mounts_by_host[host]
        return {}

    def inspect_scratch_jobs(self, host: str, scratch_path: str) -> ScratchScanResult:
        self.inspected_scratches.append((host, scratch_path))
        if host in self.fail_scan_hosts:
            raise TransportError(f"Simulated SSH transient drop while scanning {host}")
        scratch = Path(scratch_path)
        if not scratch.is_dir():
            return ScratchScanResult(exists=False, has_subagents_dir=False, jobs={})
        extra_top = tuple(sorted(p.name for p in scratch.iterdir() if p.name != "subagents"))
        sub = scratch / "subagents"
        if sub.is_symlink():
            return ScratchScanResult(
                exists=True,
                has_subagents_dir=False,
                jobs={},
                error="subagents_symlink_rejected",
                extra_top_level_entries=extra_top,
            )
        if not sub.is_dir():
            return ScratchScanResult(
                exists=True,
                has_subagents_dir=False,
                jobs={},
                extra_top_level_entries=extra_top,
            )
        jobs: dict[str, SourceJobSpec] = {}
        extra_sub: list[str] = []
        non_reg_by_job: dict[str, tuple[str, ...]] = {}
        for jdir in sorted(sub.iterdir(), key=lambda p: p.name):
            if not jdir.is_dir() or jdir.is_symlink():
                extra_sub.append(jdir.name)
                continue
            files = {}
            non_reg: list[str] = []
            for fp in sorted(jdir.iterdir(), key=lambda p: p.name):
                if fp.is_file() and not fp.is_symlink():
                    files[fp.name] = SourceFileSpec(fp.name, fp.stat().st_size, sha256_file(fp))
                else:
                    non_reg.append(fp.name)
            if non_reg:
                non_reg_by_job[jdir.name] = tuple(non_reg)
            jobs[jdir.name] = SourceJobSpec(jdir.name, files)
        return ScratchScanResult(
            exists=True,
            has_subagents_dir=True,
            jobs=jobs,
            extra_top_level_entries=extra_top,
            extra_subagents_entries=tuple(extra_sub),
            non_regular_job_entries=non_reg_by_job,
        )

    def pull_job_to_staging(
        self,
        host: str,
        scratch_path: str,
        job_id: str,
        staging_dir: Path,
        file_names: list[str],
    ) -> None:
        self.pulled_jobs.append((host, scratch_path, job_id))
        if job_id in self.fail_pull_jobs:
            (staging_dir / "session.jsonl").write_bytes(b'{"partial":true')
            raise TransportError(f"Simulated SSH disconnect on {host}:{job_id}")
        if job_id in self.crash_mid_stage_jobs:
            (staging_dir / "events.jsonl").write_bytes(b'{"half_written":1')
            raise RuntimeError("Simulated SIGKILL / abrupt crash mid-staging")
        src_job = Path(scratch_path) / "subagents" / job_id
        for fname in file_names:
            dst = staging_dir / fname
            shutil.copy2(src_job / fname, dst)
            if job_id in self.corrupt_transfer_jobs and fname == "events.jsonl":
                dst.write_bytes(dst.read_bytes() + b"X")
        if job_id in self.inject_extra_file_jobs:
            (staging_dir / "unexpected_extra.bin").write_bytes(b"sneaky")


from tests._helpers import write_json as _write_json


def _make_job(
    scratch: Path,
    job_id: str,
    *,
    events_bytes: bytes | None = None,
    session_bytes: bytes | None = None,
    stderr_bytes: bytes = b"",
    meta_override: dict[str, Any] | None = None,
    summary_override: dict[str, Any] | None = None,
    include_summary: bool = True,
    include_steering: bool = False,
) -> Path:
    jdir = scratch / "subagents" / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    (jdir / "session.jsonl").write_bytes(
        session_bytes
        if session_bytes is not None
        else b'{"type":"session","id":"s1"}\n{"type":"message","role":"assistant"}\n'
    )
    (jdir / "events.jsonl").write_bytes(
        events_bytes
        if events_bytes is not None
        else b'{"type":"agent_start","ts":1}\n{"type":"agent_end","ts":2}\n'
    )
    (jdir / "stderr.log").write_bytes(stderr_bytes)
    meta = {
        "job_id": job_id,
        "agent": "sol-worker",
        "status": "completed",
        "exit_code": 0,
        "finished_at": 1796600000.0,
    }
    if meta_override:
        meta.update(meta_override)
    _write_json(jdir / "meta.json", meta)
    if include_summary:
        summary = dict(meta)
        if summary_override:
            summary.update(summary_override)
        _write_json(jdir / "summary.json", summary)
    if include_steering:
        (jdir / "steering.jsonl").write_bytes(b'{"type":"steer","text":"check CV"}\n')
    return jdir


def _make_parent_session(run_dir: Path, starts: list[tuple[str, str]], dones: list[str]) -> None:
    lines: list[str] = []
    for tcid, jid in starts:
        lines.append(
            json.dumps(
                {
                    "type": "message",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "toolCall", "id": tcid, "name": "subagent_start", "arguments": {}}],
                    },
                }
            )
        )
        lines.append(
            json.dumps(
                {
                    "type": "message",
                    "message": {
                        "role": "toolResult",
                        "toolName": "subagent_start",
                        "toolCallId": tcid,
                        "details": {"job_id": jid},
                    },
                }
            )
        )
    for jid in dones:
        lines.append(
            json.dumps(
                {
                    "type": "custom_message",
                    "customType": "subagent_done",
                    "details": {"job_id": jid, "status": "completed", "exit_code": 0},
                }
            )
        )
    sp = run_dir / "trajectory/pi-session.jsonl"
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_g1_scenario1_normal_archive_and_idempotent_rerun(tmp_path: Path) -> None:
    state_root = tmp_path / "state"
    run_dir = tmp_path / "runs/gen2-demo-r1"
    scratch = tmp_path / "scratch/gen2-demo-r1.abcd"
    live_lake = tmp_path / "lake-live"
    res_lake = tmp_path / "lake-research"

    _make_job(scratch, "sub-aaa-001", include_summary=True, include_steering=True)
    _make_parent_session(run_dir, starts=[("tc-1", "sub-aaa-001")], dones=["sub-aaa-001"])
    _write_json(run_dir / "SEAL.json", {"refs": ["e-1"]})
    _write_json(
        state_root / "gen2-demo-r1/RUN.json",
        {
            "run_id": "gen2-demo-r1",
            "run_path": str(run_dir),
            "host": "gpu16",
            "phase": "sealed",
            "box_stopped": True,
            "writer_exited_at": 1796600100.0,
            "scratch": str(scratch),
            "container_name": None,
            "container_id": None,
        },
    )
    _write_json(state_root / "gen2-demo-r1/JUDGE.json", {"task": "kaggle"})

    tx = FakeWorkerTransport()
    m1 = run_sidecar_archive(state_root=state_root, live_lake_root=live_lake, research_lake_root=res_lake, transport=tx)
    assert m1["totals"]["archived_ok"] == 1
    assert m1["totals"]["tier_A"] == 1
    assert m1["totals"]["sha_verified_jobs"] == 1
    assert len(tx.pulled_jobs) == 1

    pub_dir = live_lake / "l0/subagents/live/gen2-demo-r1/sub-aaa-001"
    receipt = json.loads((pub_dir / "ARCHIVED.json").read_text(encoding="utf-8"))
    assert receipt["schema"] == ARCHIVE_SCHEMA_VERSION
    assert receipt["tier"] == "A"
    assert receipt["exit_proof"] == "sealed_closeout"
    assert stat.S_IMODE(pub_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE((pub_dir / "ARCHIVED.json").stat().st_mode) == 0o600

    # Idempotent rerun: 0 duplicate transfers
    m2 = run_sidecar_archive(state_root=state_root, live_lake_root=live_lake, research_lake_root=res_lake, transport=tx)
    assert len(tx.pulled_jobs) == 1
    assert m2["totals"]["skipped_already_archived"] == 1
    assert m2["totals"]["total_bytes"] == m1["totals"]["total_bytes"]


def test_g1_scenario2_abrupt_crash_staging_self_heals(tmp_path: Path) -> None:
    state_root = tmp_path / "state"
    run_dir = tmp_path / "runs/gen2-crash-r1"
    scratch = tmp_path / "scratch/gen2-crash-r1.aaaa"
    live_lake = tmp_path / "lake-live"
    res_lake = tmp_path / "lake-research"

    _make_job(scratch, "sub-crash-001")
    _write_json(run_dir / "SEAL.json", {"refs": []})
    _write_json(
        state_root / "gen2-crash-r1/RUN.json",
        {
            "run_id": "gen2-crash-r1",
            "run_path": str(run_dir),
            "host": "gpu81",
            "phase": "sealed",
            "box_stopped": True,
            "writer_exited_at": 1796600200.0,
            "scratch": str(scratch),
            "container_name": None,
            "container_id": None,
        },
    )

    tx_crash = FakeWorkerTransport(crash_mid_stage_jobs={"sub-crash-001"})
    with pytest.raises(RuntimeError, match="SIGKILL"):
        run_sidecar_archive(state_root=state_root, live_lake_root=live_lake, research_lake_root=res_lake, transport=tx_crash)

    pub_dir = live_lake / "l0/subagents/live/gen2-crash-r1/sub-crash-001"
    assert not pub_dir.exists()

    leftover = live_lake / ".staging/gen2-crash-r1__sub-crash-001__stale"
    leftover.mkdir(parents=True, exist_ok=True)
    (leftover / "events.jsonl").write_bytes(b"half")

    m = run_sidecar_archive(state_root=state_root, live_lake_root=live_lake, research_lake_root=res_lake, transport=FakeWorkerTransport())
    assert m["totals"]["archived_ok"] == 1
    assert (pub_dir / "ARCHIVED.json").is_file()


def test_g1_scenario3_ssh_disconnect_keeps_source_and_retries(tmp_path: Path) -> None:
    state_root = tmp_path / "state"
    run_dir = tmp_path / "runs/gen2-ssh-r1"
    scratch = tmp_path / "scratch/gen2-ssh-r1.bbbb"
    live_lake = tmp_path / "lake-live"
    res_lake = tmp_path / "lake-research"

    jdir = _make_job(scratch, "sub-ssh-001")
    src_sha_before = sha256_file(jdir / "events.jsonl")
    _write_json(run_dir / "SEAL.json", {"refs": []})
    _write_json(
        state_root / "gen2-ssh-r1/RUN.json",
        {
            "run_id": "gen2-ssh-r1",
            "run_path": str(run_dir),
            "host": "gpu52",
            "phase": "sealed",
            "box_stopped": True,
            "writer_exited_at": 1796600300.0,
            "scratch": str(scratch),
            "container_name": None,
            "container_id": None,
        },
    )

    m_fail = run_sidecar_archive(
        state_root=state_root,
        live_lake_root=live_lake,
        research_lake_root=res_lake,
        transport=FakeWorkerTransport(fail_pull_jobs={"sub-ssh-001"}),
    )
    assert m_fail["totals"]["failed_retryable"] == 1
    assert not (live_lake / "l0/subagents/live/gen2-ssh-r1/sub-ssh-001").exists()
    assert sha256_file(jdir / "events.jsonl") == src_sha_before

    m_ok = run_sidecar_archive(state_root=state_root, live_lake_root=live_lake, research_lake_root=res_lake, transport=FakeWorkerTransport())
    assert m_ok["totals"]["archived_ok"] == 1


def test_g1_scenario4_and_quickfix4_truncated_tail_vs_newline_corrupt(tmp_path: Path) -> None:
    """Quick-Fix #4: Only a bad final line WITHOUT trailing \\n is Tier B; with trailing \\n is incomplete!"""
    state_root = tmp_path / "state"
    run_dir = tmp_path / "runs/gen2-tier-r1"
    scratch = tmp_path / "scratch/gen2-tier-r1.cccc"
    live_lake = tmp_path / "lake-live"
    res_lake = tmp_path / "lake-research"

    # Job 1: truncated final line WITHOUT trailing \n -> Tier B
    ev_tail_no_nl = b'{"type":"start"}\n{"type":"step","n":1}\n{"type":"partial_cut'
    _make_job(scratch, "sub-tail-001", events_bytes=ev_tail_no_nl, include_summary=True)

    # Job 2: corrupt middle line -> incomplete
    ev_mid = b'{"type":"start"}\n{BROKEN_MID_LINE\n{"type":"end"}\n'
    _make_job(scratch, "sub-mid-002", events_bytes=ev_mid, include_summary=True)

    # Job 3 (Quick-Fix #4): bad final line WITH trailing \n -> incomplete (NOT Tier B!)
    ev_tail_with_nl = b'{"type":"start"}\n{"type":"corrupt_complete_line\n'
    _make_job(scratch, "sub-badnl-003", events_bytes=ev_tail_with_nl, include_summary=True)

    _make_parent_session(run_dir, starts=[("tc-a", "sub-tail-001")], dones=[])
    _write_json(run_dir / "SEAL.json", {"refs": []})
    _write_json(
        state_root / "gen2-tier-r1/RUN.json",
        {
            "run_id": "gen2-tier-r1",
            "run_path": str(run_dir),
            "host": "gpu03",
            "phase": "sealed",
            "box_stopped": True,
            "writer_exited_at": 1796600400.0,
            "scratch": str(scratch),
            "container_name": None,
            "container_id": None,
        },
    )

    m = run_sidecar_archive(state_root=state_root, live_lake_root=live_lake, research_lake_root=res_lake, transport=FakeWorkerTransport())
    assert m["totals"]["archived_ok"] == 3
    assert m["totals"]["tier_B"] == 1
    assert m["totals"]["tier_incomplete"] == 2

    rec_b = json.loads((live_lake / "l0/subagents/live/gen2-tier-r1/sub-tail-001/ARCHIVED.json").read_text())
    assert rec_b["tier"] == "B"
    assert rec_b["jsonl_integrity"]["events.jsonl"]["truncated_tail_line"]["has_trailing_newline"] is False

    rec_badnl = json.loads((live_lake / "l0/subagents/live/gen2-tier-r1/sub-badnl-003/ARCHIVED.json").read_text())
    assert rec_badnl["tier"] == "incomplete"
    assert rec_badnl["jsonl_integrity"]["events.jsonl"]["truncated_tail_line"] is None
    assert len(rec_badnl["jsonl_integrity"]["events.jsonl"]["corrupt_middle_lines"]) == 1


def test_g1_mustfix1_strict_exit_proof_and_live_recheck(tmp_path: Path) -> None:
    """Must-Fix #1: reject weak box_stopped without receipt, reject superseded w/o container ID, re-check container live."""
    state_root = tmp_path / "state"
    live_lake = tmp_path / "lake-live"
    res_lake = tmp_path / "lake-research"

    # 1) Weak exit (like gen2-ntl-r6c): box_stopped=True, phase=starting, no receipt, no container -> pending_verification!
    r_weak_scratch = tmp_path / "scratch/weak-r6c.1111"
    _make_job(r_weak_scratch, "sub-weak-001")
    _write_json(
        state_root / "gen2-weak-r6c/RUN.json",
        {
            "run_id": "gen2-weak-r6c",
            "run_path": str(tmp_path / "runs/gen2-weak-r6c"),
            "host": "gpu81",
            "phase": "starting",
            "box_stopped": True,
            "writer_exited_at": None,
            "scratch": str(r_weak_scratch),
            "container_name": None,
            "container_id": None,
        },
    )
    # Pre-plant an already-archived legacy L0 job on disk to verify it's preserved & reported honestly
    legacy_job = live_lake / "l0/subagents/live/gen2-weak-r6c/sub-weak-001"
    legacy_job.mkdir(parents=True, exist_ok=True)
    _write_json(legacy_job / "ARCHIVED.json", {"schema": ARCHIVE_SCHEMA_VERSION, "job_id": "sub-weak-001"})

    # 2) Superseded run WITHOUT locatable container_name/container_id -> MUST FAIL-CLOSED!
    r_nocid_dir = tmp_path / "runs/sup-nocid-r1"
    r_nocid_scratch = tmp_path / "scratch/sup-nocid-r1.2222"
    _make_job(r_nocid_scratch, "sub-nocid-001")
    _write_json(r_nocid_dir / "RUN_MANIFEST.json", {"run_id": "sup-nocid-r1", "created_at": 100.0})
    _write_json(
        state_root / "sup-nocid-r1/RUN.json",
        {
            "run_id": "sup-nocid-r1",
            "run_path": str(r_nocid_dir),
            "host": "gpu16",
            "phase": "starting",
            "box_stopped": False,
            "scratch": str(r_nocid_scratch),
            "container_name": None,
            "container_id": None,
        },
    )
    r_child_dir = tmp_path / "runs/sup-nocid-r2"
    _write_json(
        r_child_dir / "RUN_MANIFEST.json",
        {"run_id": "sup-nocid-r2", "created_at": 200.0, "resumed_from": {"prior_run_id": "sup-nocid-r1"}},
    )
    _write_json(
        state_root / "sup-nocid-r2/RUN.json",
        {
            "run_id": "sup-nocid-r2",
            "run_path": str(r_child_dir),
            "host": "gpu16",
            "phase": "starting",
            "box_stopped": False,
            "scratch": str(tmp_path / "scratch/sup-nocid-r2.3333"),
            "container_name": "gen2-live-child",
            "container_id": "b" * 64,
        },
    )

    # 3) Superseded run WITH locatable container that REAPPEARS on pre-pull live recheck -> skipped_active!
    r_reapp_dir = tmp_path / "runs/reappear-r1"
    r_reapp_scratch = tmp_path / "scratch/reappear-r1.4444"
    _make_job(r_reapp_scratch, "sub-reapp-001")
    _write_json(r_reapp_dir / "RUN_MANIFEST.json", {"run_id": "reappear-r1", "created_at": 100.0})
    _write_json(
        state_root / "reappear-r1/RUN.json",
        {
            "run_id": "reappear-r1",
            "run_path": str(r_reapp_dir),
            "host": "gpu03",
            "phase": "starting",
            "box_stopped": False,
            "scratch": str(r_reapp_scratch),
            "container_name": "gen2-reappearing",
            "container_id": "c" * 64,
        },
    )
    r_reapp2_dir = tmp_path / "runs/reappear-r2"
    _write_json(
        r_reapp2_dir / "RUN_MANIFEST.json",
        {"run_id": "reappear-r2", "created_at": 200.0, "resumed_from": {"prior_run_id": "reappear-r1"}},
    )
    _write_json(
        state_root / "reappear-r2/RUN.json",
        {
            "run_id": "reappear-r2",
            "run_path": str(r_reapp2_dir),
            "host": "gpu03",
            "phase": "starting",
            "box_stopped": False,
            "scratch": str(tmp_path / "scratch/reappear-r2.5555"),
            "container_name": "gen2-reapp-child",
            "container_id": "d" * 64,
        },
    )

    # Running sequence: absent during discovery (calls 0..4), then REAPPEARS on gpu03 right before pull!
    tx = FakeWorkerTransport(
        running_sequence=[
            {"gpu16": {"gen2-live-child"}, "gpu03": {"gen2-reapp-child"}, "gpu81": set()},
            {"gpu16": {"gen2-live-child"}, "gpu03": {"gen2-reapp-child"}, "gpu81": set()},
            {"gpu16": {"gen2-live-child"}, "gpu03": {"gen2-reapp-child"}, "gpu81": set()},
            {"gpu16": {"gen2-live-child"}, "gpu03": {"gen2-reapp-child"}, "gpu81": set()},
            {"gpu16": {"gen2-live-child"}, "gpu03": {"gen2-reapp-child"}, "gpu81": set()},
            {"gpu16": {"gen2-live-child"}, "gpu03": {"gen2-reapp-child", "gen2-reappearing"}, "gpu81": set()},
        ]
    )
    m = run_sidecar_archive(state_root=state_root, live_lake_root=live_lake, research_lake_root=res_lake, transport=tx)

    assert m["totals"]["archived_ok"] == 0
    assert len(tx.pulled_jobs) == 0

    pend_by_id = {x["run_id"]: x for x in m["pending_verification"]}
    assert pend_by_id["gen2-weak-r6c"]["strict_exit_proof_status"] == "weak_exit_legacy_preserved"
    assert pend_by_id["gen2-weak-r6c"]["preserved_l0_jobs"] == 1
    assert (legacy_job / "ARCHIVED.json").is_file()  # Existing legacy L0 untouched!
    assert pend_by_id["sup-nocid-r1"]["skip_reason"] == "superseded_but_missing_locatable_container_identity"

    skip_by_id = {x["run_id"]: x for x in m["skipped_active"]}
    assert skip_by_id["reappear-r1"]["skip_reason"] == "container_reappeared_on_pre_pull_recheck"


def test_g1_mustfix2_reserved_archived_json_extra_file_and_symlink_escape(tmp_path: Path) -> None:
    """Must-Fix #2: reject source ARCHIVED.json, reject extra staged files, reject symlinked subagents/run_id escape."""
    state_root = tmp_path / "state"
    live_lake = tmp_path / "lake-live"
    res_lake = tmp_path / "lake-research"

    # Case A: source job contains spoofed ARCHIVED.json -> rejected!
    run_a = tmp_path / "runs/gen2-spoof-r1"
    scratch_a = tmp_path / "scratch/gen2-spoof-r1.aaaa"
    j_spoof = _make_job(scratch_a, "sub-spoof-001")
    _write_json(j_spoof / "ARCHIVED.json", {"spoof": True})
    # Case B: transport injects an unexpected extra file into staging -> rejected by exact file-set check!
    _make_job(scratch_a, "sub-extra-002")
    _write_json(run_a / "SEAL.json", {"refs": []})
    _write_json(
        state_root / "gen2-spoof-r1/RUN.json",
        {
            "run_id": "gen2-spoof-r1",
            "run_path": str(run_a),
            "host": "gpu16",
            "phase": "sealed",
            "box_stopped": True,
            "writer_exited_at": 1796600500.0,
            "scratch": str(scratch_a),
            "container_name": None,
            "container_id": None,
        },
    )

    # Case C: malicious multi-segment run_id ('../escape') -> rejected fail-closed!
    _write_json(
        state_root / "bad-run/RUN.json",
        {
            "run_id": "../escape",
            "run_path": str(run_a),
            "host": "gpu16",
            "phase": "sealed",
            "box_stopped": True,
            "writer_exited_at": 1796600500.0,
            "scratch": str(scratch_a),
        },
    )

    tx = FakeWorkerTransport(inject_extra_file_jobs={"sub-extra-002"})
    m = run_sidecar_archive(state_root=state_root, live_lake_root=live_lake, research_lake_root=res_lake, transport=tx)
    assert m["totals"]["archived_ok"] == 0
    assert m["totals"]["failed_retryable"] == 2
    err_msgs = " | ".join(e["error"] for e in m["errors"])
    assert "source_contains_reserved_filename:ARCHIVED.json" in err_msgs
    assert "Exact file set mismatch" in err_msgs
    assert any(p["run_id"] == "../escape" for p in m["pending_verification"])

    # Case D: LocalAndSshTransport rejects scratch outside allowed_scratch_roots & symlinked subagents dir
    outside_scratch = tmp_path / "evil_outside"
    outside_scratch.mkdir()
    local_tx = LocalAndSshTransport(local_host="gpu16", allowed_scratch_roots=(tmp_path / "scratch",))
    res_out = local_tx.inspect_scratch_jobs("gpu16", str(outside_scratch))
    assert res_out.error is not None and "escapes allowed roots" in res_out.error

    sym_scratch = tmp_path / "scratch/sym-run.1234"
    sym_scratch.mkdir(parents=True)
    os.symlink(str(outside_scratch), str(sym_scratch / "subagents"))
    res_sym = local_tx.inspect_scratch_jobs("gpu16", str(sym_scratch))
    assert res_sym.error == "subagents_symlink_rejected"


def test_g1_mustfix3_conflict_preserves_existing_without_orphan_double_rename(tmp_path: Path) -> None:
    """Must-Fix #3: Conflicting published job dir is preserved untouched, conflict audit written, 0 .orphan dirs."""
    state_root = tmp_path / "state"
    run_dir = tmp_path / "runs/gen2-conf-r1"
    scratch = tmp_path / "scratch/gen2-conf-r1.eeee"
    live_lake = tmp_path / "lake-live"
    res_lake = tmp_path / "lake-research"

    _make_job(scratch, "sub-conf-001", events_bytes=b'{"v":1}\n')
    _write_json(run_dir / "SEAL.json", {"refs": []})
    _write_json(
        state_root / "gen2-conf-r1/RUN.json",
        {
            "run_id": "gen2-conf-r1",
            "run_path": str(run_dir),
            "host": "gpu16",
            "phase": "sealed",
            "box_stopped": True,
            "writer_exited_at": 1796600600.0,
            "scratch": str(scratch),
            "container_name": None,
            "container_id": None,
        },
    )

    tx = FakeWorkerTransport()
    m1 = run_sidecar_archive(state_root=state_root, live_lake_root=live_lake, research_lake_root=res_lake, transport=tx)
    assert m1["totals"]["archived_ok"] == 1
    pub_dir = live_lake / "l0/subagents/live/gen2-conf-r1/sub-conf-001"
    orig_events = (pub_dir / "events.jsonl").read_bytes()

    # Source mutates -> rerun MUST preserve existing published dir untouched and record conflict audit!
    (scratch / "subagents/sub-conf-001/events.jsonl").write_bytes(b'{"v":2}\n')
    m2 = run_sidecar_archive(state_root=state_root, live_lake_root=live_lake, research_lake_root=res_lake, transport=tx)
    assert m2["totals"]["conflict_preserved_existing"] == 1
    assert (pub_dir / "events.jsonl").read_bytes() == orig_events
    assert len(list((live_lake / ".conflicts").glob("*.json"))) == 1
    assert not list((live_lake / ".staging").glob(".orphan_*"))


def test_g1_scenario6_sha_mismatch_rejected_and_not_published(tmp_path: Path) -> None:
    state_root = tmp_path / "state"
    run_dir = tmp_path / "runs/gen2-sha-r1"
    scratch = tmp_path / "scratch/gen2-sha-r1.dddd"
    live_lake = tmp_path / "lake-live"
    res_lake = tmp_path / "lake-research"

    _make_job(scratch, "sub-sha-001")
    _write_json(run_dir / "SEAL.json", {"refs": []})
    _write_json(
        state_root / "gen2-sha-r1/RUN.json",
        {
            "run_id": "gen2-sha-r1",
            "run_path": str(run_dir),
            "host": "gpu81",
            "phase": "sealed",
            "box_stopped": True,
            "writer_exited_at": 1796600500.0,
            "scratch": str(scratch),
            "container_name": None,
            "container_id": None,
        },
    )

    m = run_sidecar_archive(
        state_root=state_root,
        live_lake_root=live_lake,
        research_lake_root=res_lake,
        transport=FakeWorkerTransport(corrupt_transfer_jobs={"sub-sha-001"}),
    )
    assert m["totals"]["failed_retryable"] == 1
    assert "SHA/size mismatch" in m["errors"][0]["error"]
    assert not (live_lake / "l0/subagents/live/gen2-sha-r1/sub-sha-001").exists()


def test_g1_scan_transport_error_is_per_host_retryable(tmp_path: Path) -> None:
    """TransportError during inspect_scratch_jobs on one host must NOT abort other hosts."""
    state_root = tmp_path / "state"
    live_lake = tmp_path / "lake-live"
    res_lake = tmp_path / "lake-research"

    for rid, host in (("gen2-flaky-r1", "gpu52"), ("gen2-healthy-r1", "gpu16")):
        run_dir = tmp_path / "runs" / rid
        scratch = tmp_path / "scratch" / f"{rid}.xxxx"
        _make_job(scratch, f"sub-{host}-001")
        _write_json(run_dir / "SEAL.json", {"refs": []})
        _write_json(
            state_root / rid / "RUN.json",
            {
                "run_id": rid,
                "run_path": str(run_dir),
                "host": host,
                "phase": "sealed",
                "box_stopped": True,
                "writer_exited_at": 1796600500.0,
                "scratch": str(scratch),
            },
        )

    m = run_sidecar_archive(
        state_root=state_root,
        live_lake_root=live_lake,
        research_lake_root=res_lake,
        transport=FakeWorkerTransport(fail_scan_hosts={"gpu52"}),
    )
    assert m["totals"]["archived_ok"] == 1
    assert m["totals"]["failed_retryable"] == 1
    assert m["by_host"]["gpu16"]["archived_ok"] == 1
    assert m["by_host"]["gpu52"]["failed_retryable"] == 1
    assert len(m["errors"]) == 1 and m["errors"][0]["host"] == "gpu52"
    assert m["errors"][0]["retryable"] is True
    assert "transport_error_during_scan" in m["errors"][0]["error"]


def test_g1_rescue_manifest_splits_missing_parent_done_and_job_id_bound_corroboration(tmp_path: Path) -> None:
    """RESCUE_MANIFEST splits missing_parent_done_jobs vs strictly job_id-bound corroborated_terminal_jobs."""
    state_root = tmp_path / "state"
    live_lake = tmp_path / "lake-live"
    res_lake = tmp_path / "lake-research"
    run_dir = tmp_path / "runs/gen2-corrob-r1"
    scratch = tmp_path / "scratch/gen2-corrob-r1.aaaa"

    _make_job(scratch, "sub-bound-001", include_summary=True)
    _make_job(scratch, "sub-spoof-002", include_summary=True, summary_override={"job_id": "sub-OTHER-999"})
    _make_job(scratch, "sub-running-003", include_summary=False, meta_override={"status": "running", "exit_code": None})

    _write_json(run_dir / "SEAL.json", {"refs": []})
    _write_json(
        state_root / "gen2-corrob-r1/RUN.json",
        {
            "run_id": "gen2-corrob-r1",
            "run_path": str(run_dir),
            "host": "gpu16",
            "phase": "sealed",
            "box_stopped": True,
            "writer_exited_at": 1796600600.0,
            "scratch": str(scratch),
        },
    )

    tx = FakeWorkerTransport()
    m1 = run_sidecar_archive(state_root=state_root, live_lake_root=live_lake, research_lake_root=res_lake, transport=tx)
    assert m1["totals"]["archived_ok"] == 3
    assert m1["totals"]["missing_parent_done_jobs"] == 3
    assert m1["totals"]["corroborated_terminal_jobs"] == 1
    assert m1["totals"]["uncorroborated_missing_parent_done_jobs"] == 2
    assert m1["by_host"]["gpu16"]["corroborated_terminal_jobs"] == 1
    assert m1["by_host"]["gpu16"]["uncorroborated_missing_parent_done_jobs"] == 2

    rec_spoof = json.loads((live_lake / "l0/subagents/live/gen2-corrob-r1/sub-spoof-002/ARCHIVED.json").read_text())
    assert rec_spoof["parent_link"]["child_terminal_corroborated"] is False
    assert rec_spoof["parent_link"]["child_terminal_proof"]["summary_job_id_mismatch"] is True
    assert rec_spoof["parent_link"]["child_terminal_proof"]["job_id_bound"] is False

    m2 = run_sidecar_archive(state_root=state_root, live_lake_root=live_lake, research_lake_root=res_lake, transport=tx)
    assert m2["totals"]["skipped_already_archived"] == 3
    assert m2["totals"]["corroborated_terminal_jobs"] == 1
    assert m2["totals"]["uncorroborated_missing_parent_done_jobs"] == 2
