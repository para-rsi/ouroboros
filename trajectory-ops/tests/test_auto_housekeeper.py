"""Tests for Module 7: Auto-Housekeeper, Active Protection, v0.1.2 Marker, & 7-Day 6-Gate Cleanup Engine."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import stat
import subprocess
import time
from typing import Any

import pytest

from trajectory_ops.auto_housekeeper import (
    discover_active_protected_run_ids,
    evaluate_and_run_7day_cleanup,
    run_housekeeper_tick,
    validate_cleanup_min_age_days,
    validate_cleanup_scratch_path,
)
from trajectory_ops.cli import main as cli_main
from trajectory_ops.common import detect_local_host_key, sha256_file
from trajectory_ops.sidecar import (
    ARCHIVE_SCHEMA_VERSION,
    RESERVED_ARCHIVE_FILENAME,
    RunDiscoveryRecord,
    SEALED_READY_MARKER_FILENAME,
    discover_runs,
)

from tests._helpers import u_local_payload_dir as _u_payload, write_json as _write_json
from tests.test_g1_sidecar import FakeWorkerTransport
from tests.test_u_local_g5_g6 import _build_synthetic_kaggle_run


def _make_job_files(job_dir: Path, job_id: str) -> None:
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "session.jsonl").write_text('{"type":"session","id":"s1"}\n', encoding="utf-8")
    (job_dir / "events.jsonl").write_text('{"type":"event","ok":true}\n', encoding="utf-8")
    (job_dir / "stderr.log").write_text("clean exit\n", encoding="utf-8")
    _write_json(job_dir / "meta.json", {"job_id": job_id, "status": "completed", "exit_code": 0})


def _seed_archived_job_on_lake(
    lake_root: Path,
    *,
    lane: str,
    run_id: str,
    job_id: str,
    src_job_dir: Path,
    archived_at_utc: str,
    source_host: str = "gpu16",
    source_scratch: str | None = None,
) -> dict[str, str]:
    dst = lake_root / "l0/subagents" / lane / run_id / job_id
    dst.mkdir(parents=True, exist_ok=True)
    files_meta: dict[str, Any] = {}
    shas: dict[str, str] = {}
    for fp in sorted(src_job_dir.iterdir()):
        if not fp.is_file():
            continue
        data = fp.read_bytes()
        (dst / fp.name).write_bytes(data)
        h = sha256_file(dst / fp.name)
        shas[fp.name] = h
        files_meta[fp.name] = {"size": len(data), "sha256": h, "source_sha256": h, "sha_verified": True}
    eff_scratch = source_scratch if source_scratch is not None else str(src_job_dir.parent.parent)
    _write_json(
        dst / RESERVED_ARCHIVE_FILENAME,
        {
            "schema": ARCHIVE_SCHEMA_VERSION,
            "archived_at_utc": archived_at_utc,
            "lane": lane,
            "run_id": run_id,
            "job_id": job_id,
            "source_host": source_host,
            "source_scratch": eff_scratch,
            "sha_all_matched": True,
            "files": files_meta,
        },
    )
    return shas


def test_housekeeper_flock_prevents_concurrent_reentry(tmp_path: Path) -> None:
    """Test 1: Persistent non-blocking flock skips overlapping tick cleanly without side effects."""
    state_root = tmp_path / "state"
    state_root.mkdir()
    lake = tmp_path / "lake"
    lock_file = lake / ".locks/auto_housekeeper_live.lock"
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_file, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        res = run_housekeeper_tick(
            lane="live",
            state_root=state_root,
            live_lake_root=lake,
            transport=FakeWorkerTransport(),
            worker_hosts=("gpu16",),
            process_inspector=lambda: [],
        )
        assert res["status"] == "skipped_locked"
        assert res["reason"] == "previous_housekeeper_tick_running"
        assert not (lake / "HOUSEKEEPER_STATUS.json").exists()
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def test_housekeeper_dynamic_active_protection_zero_touch(tmp_path: Path) -> None:
    """Test 2: Protects active host processes, live Docker containers, and unsealed/missing-exit runs."""
    state_root = tmp_path / "state"
    # Run A: active in host process cmdline (plant corrupt JSON to prove 0-read protection!)
    (state_root / "gen2-proc-active").mkdir(parents=True)
    (state_root / "gen2-proc-active/RUN.json").write_text("{CORRUPT_NEVER_READ", encoding="utf-8")

    # Run B: active Docker container on gpu81
    _write_json(
        state_root / "gen2-docker-active/RUN.json",
        {
            "run_id": "gen2-docker-active",
            "host": "gpu81",
            "scratch": "/mnt/zt/local/gen2-docker-active",
            "container_name": "gen2-box-active-81",
            "box_stopped": False,
            "writer_exited_at": None,
            "phase": "running",
        },
    )

    # Run C: no container, but writer_exited_at=None (unsealed)
    _write_json(
        state_root / "gen2-unsealed-noexit/RUN.json",
        {
            "run_id": "gen2-unsealed-noexit",
            "host": "gpu16",
            "scratch": "/mnt/zt/local/gen2-unsealed-noexit",
            "box_stopped": True,
            "writer_exited_at": None,
            "phase": "running",
        },
    )

    tx = FakeWorkerTransport(running_by_host={"gpu16": set(), "gpu81": {"gen2-box-active-81"}})
    prot = discover_active_protected_run_ids(
        state_root=state_root,
        transport=tx,
        worker_hosts=("gpu16", "gpu81"),
        process_inspector=lambda: ["python3 /app/gen2_run.py --run-id gen2-proc-active"],
    )
    assert "gen2-proc-active" in prot["protected_run_ids"]
    assert "active_host_process" in prot["protection_reasons"]["gen2-proc-active"]
    assert "gen2-docker-active" in prot["protected_run_ids"]
    assert "active_worker_container" in prot["protection_reasons"]["gen2-docker-active"]
    assert "gen2-unsealed-noexit" in prot["protected_run_ids"]
    assert "missing_writer_exited_at_unsealed" in prot["protection_reasons"]["gen2-unsealed-noexit"]


def test_housekeeper_v012_sealed_ready_marker_and_auto_u_local_chain(tmp_path: Path) -> None:
    """Test 3: Recognizes v0.1.2 SEALED_READY_FOR_RESCUE.json (still enforcing writer_exited_at + absent container)
    and auto-runs Scheme A u-local with multi-round prior dead-end inheritance."""
    sr, rid, t0_eid, best_eid = _build_synthetic_kaggle_run(tmp_path)
    run_path = tmp_path / "runs" / rid

    # Place scratch under fixture root
    scratch_root = tmp_path / "local_scratch"
    scratch_dir = scratch_root / f"gen2-{rid}"
    job_dir = scratch_dir / "subagents/sub-v012a1-1111"
    _make_job_files(job_dir, "sub-v012a1-1111")

    # Update RUN.json with scratch + container_name and add v0.1.2 SEALED_READY_FOR_RESCUE.json
    rj_p = sr / rid / "RUN.json"
    rj = json.loads(rj_p.read_text(encoding="utf-8"))
    rj["scratch"] = str(scratch_dir)
    rj["container_name"] = "box-v012-stopped"
    rj["phase"] = "sealed"
    _write_json(rj_p, rj)
    _write_json(
        sr / rid / SEALED_READY_MARKER_FILENAME,
        {"schema": "sealed-ready-v0.1.2", "run_id": rid, "ready": True, "writer_exited_at": rj["writer_exited_at"]},
    )

    # Create trajectory/NOTES.md so Scheme A extracts mechanism changes
    traj = run_path / "trajectory"
    traj.mkdir(parents=True, exist_ok=True)
    (traj / "NOTES.md").write_text(
        f"# Ledger\n\n## M1: v012 marker test ({best_eid})\n- Added deterministic post-calibration.\n",
        encoding="utf-8",
    )

    tx = FakeWorkerTransport(running_by_host={"gpu16": set()})
    lake = tmp_path / "lake"
    status = run_housekeeper_tick(
        lane="live",
        state_root=sr,
        live_lake_root=lake,
        transport=tx,
        worker_hosts=("gpu16",),
        allowed_scratch_roots=(scratch_root,),
        process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
        now_epoch=rj["writer_exited_at"] + 3600.0,  # < 7 days -> must NOT be eligible for cleanup
    )
    assert status["status"] == "ok"
    assert status["newly_rescued_jobs"] == 1
    assert status["u_local_processed_count"] == 1
    assert status["cleanup_summary"]["eligible_count"] == 0
    assert status["cleanup_summary"]["deleted_count"] == 0
    u_payload = _u_payload(lake / "stage_b/u_local" / rid)
    assert (u_payload / "TECH_MEMORY.json").is_file()
    assert (u_payload / "readonly_notes_bundle/BUNDLE_MANIFEST.json").is_file()
    assert stat.S_IMODE((lake / "HOUSEKEEPER_STATUS.json").stat().st_mode) == 0o600

    # Verify v0.1.2 marker STILL fails closed if container is running!
    tx_running = FakeWorkerTransport(running_by_host={"gpu16": {"box-v012-stopped"}})
    prot = discover_active_protected_run_ids(
        state_root=sr,
        transport=tx_running,
        worker_hosts=("gpu16",),
        process_inspector=lambda: [],
    )
    assert rid in prot["protected_run_ids"]


def test_7day_cleanup_all_6_iron_gates_negative_and_positive_fixture(tmp_path: Path) -> None:
    """Test 4: Exhaustive negative tests for ALL 6 iron gates + controlled fixture positive cleanup & audit."""
    now_ts = 1800000000.0
    old_exit = now_ts - 8.0 * 86400.0
    young_exit = now_ts - 3.0 * 86400.0
    old_arch_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ts - 8.0 * 86400.0))
    young_arch_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ts - 2.0 * 86400.0))

    scratch_root = tmp_path / "fixture_local"
    scratch_root.mkdir()
    lake = tmp_path / "lake"

    def _make_run_fixture(name: str, *, job_id: str = "sub-clean01-aaaa") -> tuple[Path, Path]:
        sdir = scratch_root / f"gen2-{name}"
        jdir = sdir / "subagents" / job_id
        _make_job_files(jdir, job_id)
        return sdir, jdir

    # Gate 5 unit checks: forbidden paths, runtime, root, non-gen2, traversal, symlink
    for bad_path in (
        "/",
        "/mnt/disk0/zzt/gen2-legacy",
        "/mnt/disk3/zengzhitao/gen2-foo",
        "/mnt/zt/disk4/gen2-foo",
        "/mnt/disk1/zengzhitao/gen2-foo",
        str(scratch_root / "runtime/gen2-foo"),
        str(scratch_root / "notgen2-foo"),
        str(scratch_root / "gen2-a/../gen2-b"),
        str(scratch_root / "gen2-a/nested"),
    ):
        ok, err = validate_cleanup_scratch_path(bad_path, allowed_scratch_roots=(scratch_root,))
        assert ok is False and err is not None, f"Should have rejected {bad_path}"

    sym_target = tmp_path / "real_outside"
    sym_target.mkdir()
    sym_path = scratch_root / "gen2-symlink-trap"
    sym_path.symlink_to(sym_target)
    ok_sym, err_sym = validate_cleanup_scratch_path(str(sym_path), allowed_scratch_roots=(scratch_root,), check_local_fs=True)
    assert ok_sym is False and err_sym == "path_or_ancestor_is_symlink"

    # Build 6 distinct candidate scenarios:
    # 1) Gate 1 fail: writer_exited_at < 7d
    s1, j1 = _make_run_fixture("young-exit")
    _seed_archived_job_on_lake(lake, lane="live", run_id="r-young-exit", job_id="sub-clean01-aaaa", src_job_dir=j1, archived_at_utc=old_arch_iso)
    # 2) Gate 1 fail: archive < 7d even though exit >= 7d
    s2, j2 = _make_run_fixture("young-arch")
    _seed_archived_job_on_lake(lake, lane="live", run_id="r-young-arch", job_id="sub-clean01-aaaa", src_job_dir=j2, archived_at_utc=young_arch_iso)
    # 3) Gate 2 fail: shared-disk archived file corrupted (SHA mismatch!)
    s3, j3 = _make_run_fixture("corrupt-sha")
    _seed_archived_job_on_lake(lake, lane="live", run_id="r-corrupt-sha", job_id="sub-clean01-aaaa", src_job_dir=j3, archived_at_utc=old_arch_iso)
    (lake / "l0/subagents/live/r-corrupt-sha/sub-clean01-aaaa/stderr.log").write_text("CORRUPTED!", encoding="utf-8")
    # 4) Gate 3 fail: weak_exit_legacy_preserved
    s4, j4 = _make_run_fixture("weak-proof")
    _seed_archived_job_on_lake(lake, lane="live", run_id="r-weak-proof", job_id="sub-clean01-aaaa", src_job_dir=j4, archived_at_utc=old_arch_iso)
    # 5) Gate 4 fail: live container running on source host
    s5, j5 = _make_run_fixture("live-ctr")
    _seed_archived_job_on_lake(lake, lane="live", run_id="r-live-ctr", job_id="sub-clean01-aaaa", src_job_dir=j5, archived_at_utc=old_arch_iso)
    # 6) Positive: ALL 6 iron gates satisfied!
    s6, j6 = _make_run_fixture("ready-ok")
    expected_shas_6 = _seed_archived_job_on_lake(
        lake, lane="live", run_id="r-ready-ok", job_id="sub-clean01-aaaa", src_job_dir=j6, archived_at_utc=old_arch_iso
    )

    def _rec(rid: str, scratch: Path, *, exit_ts: float, status: str = "verified_exited", proof: str | None = "sealed_closeout", cname: str | None = None) -> RunDiscoveryRecord:
        return RunDiscoveryRecord(
            run_id=rid,
            state_dir=tmp_path / "state" / rid,
            run_path=tmp_path / "runs" / rid,
            host="gpu16",
            lane="live",
            scratch=str(scratch),
            phase="sealed",
            box_stopped=True,
            writer_exited_at=exit_ts,
            container_name=cname,
            container_id=None,
            status=status,
            exit_proof=proof,
        )

    recs = [
        _rec("r-young-exit", s1, exit_ts=young_exit),
        _rec("r-young-arch", s2, exit_ts=old_exit),
        _rec("r-corrupt-sha", s3, exit_ts=old_exit),
        _rec("r-weak-proof", s4, exit_ts=old_exit, status="pending_verification", proof="weak_exit_legacy_preserved"),
        _rec("r-live-ctr", s5, exit_ts=old_exit, cname="ctr-still-alive"),
        _rec("r-forbidden-disk0", Path("/mnt/disk0/zzt/gen2-never"), exit_ts=old_exit),
        _rec("r-ready-ok", s6, exit_ts=old_exit, cname="ctr-gone"),
    ]

    tx = FakeWorkerTransport(running_by_host={"gpu16": {"ctr-still-alive"}})

    audit_path = lake / "CLEANUP_AUDIT.jsonl"

    # Pass A: dry-run (default) -> ONLY r-ready-ok eligible, 0 deleted, all 6 dirs intact!
    dry_res = evaluate_and_run_7day_cleanup(
        discovered_runs=recs,
        lane="live",
        lake_root=lake,
        transport=tx,
        protected_run_ids=set(),
        allowed_scratch_roots=(scratch_root,),
        execute_cleanup=False,
        now_epoch=now_ts,
        audit_log_path=audit_path,
        audit_confined_root=lake,
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
    )
    assert dry_res["eligible_count"] == 1
    assert dry_res["deleted_count"] == 0
    by_rid = {c["run_id"]: c for c in dry_res["candidates"]}
    assert by_rid["r-young-exit"]["eligible_for_cleanup"] is False
    assert any("gate1_writer_exit_age_below_7d" in r for r in by_rid["r-young-exit"]["blocking_reasons"])
    assert by_rid["r-young-arch"]["eligible_for_cleanup"] is False
    assert any("gate1_archive_age_below_min_days" in r for r in by_rid["r-young-arch"]["blocking_reasons"])
    assert by_rid["r-corrupt-sha"]["eligible_for_cleanup"] is False
    assert any("gate2_shared_disk_sha_or_size_mismatch" in r for r in by_rid["r-corrupt-sha"]["blocking_reasons"])
    assert by_rid["r-weak-proof"]["eligible_for_cleanup"] is False
    assert any("gate3_weak_or_missing_exit_proof" in r for r in by_rid["r-weak-proof"]["blocking_reasons"])
    assert by_rid["r-live-ctr"]["eligible_for_cleanup"] is False
    assert any("gate4_live_container_still_running" in r for r in by_rid["r-live-ctr"]["blocking_reasons"])
    assert by_rid["r-forbidden-disk0"]["eligible_for_cleanup"] is False
    assert any("gate5_path_rejected" in r for r in by_rid["r-forbidden-disk0"]["blocking_reasons"])
    assert by_rid["r-ready-ok"]["eligible_for_cleanup"] is True
    assert by_rid["r-ready-ok"]["action_taken"] == "dry_run_eligible"
    assert s6.is_dir()  # dry-run MUST NOT delete!

    # Pass B: execute_cleanup=True on fixture deleter -> deletes ONLY s6, preserves s1..s5, appends 0600 audit!
    deleted_targets: list[str] = []

    def _fixture_deleter(_host: str, spath: str, roots: tuple[Path, ...]) -> tuple[str, int, str | None]:
        ok_p, err_p = validate_cleanup_scratch_path(spath, allowed_scratch_roots=roots, check_local_fs=True)
        assert ok_p, f"Deleter guard failed: {err_p}"
        p = Path(spath)
        sz = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        import shutil
        shutil.rmtree(p)
        deleted_targets.append(spath)
        return "deleted", sz, None

    exec_res = evaluate_and_run_7day_cleanup(
        discovered_runs=recs,
        lane="live",
        lake_root=lake,
        transport=tx,
        protected_run_ids=set(),
        allowed_scratch_roots=(scratch_root,),
        execute_cleanup=True,
        now_epoch=now_ts,
        audit_log_path=audit_path,
        audit_confined_root=lake,
        cleanup_lock_root=tmp_path / "cleanup_locks",
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
        scratch_deleter=_fixture_deleter,
    )
    assert exec_res["eligible_count"] == 1
    assert exec_res["deleted_count"] == 1
    assert exec_res["total_freed_bytes"] > 0
    assert deleted_targets == [str(s6)]
    assert not s6.exists()
    for surviving in (s1, s2, s3, s4, s5):
        assert surviving.is_dir()

    # Verify Gate 6 immutable audit log permissions (0600), two-phase delete_intent -> delete_result, and SHA proof!
    assert stat.S_IMODE(audit_path.stat().st_mode) == 0o600
    audit_lines = [json.loads(ln) for ln in audit_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(audit_lines) == 15  # 7 from dry-run + 6 skipped + delete_intent + delete_result
    intent_entries = [a for a in audit_lines if a["event"] == "delete_intent"]
    del_entries = [a for a in audit_lines if a["action_taken"] == "deleted"]
    assert len(intent_entries) == 1 and intent_entries[0]["run_id"] == "r-ready-ok"
    assert len(del_entries) == 1
    assert del_entries[0]["run_id"] == "r-ready-ok"
    assert del_entries[0]["archived_job_shas"]["sub-clean01-aaaa"] == expected_shas_6


def test_cleanup_hard_7day_floor_tz_source_equivalence_mounts_and_two_phase_audit(tmp_path: Path) -> None:
    """Hard 7d floor, strict TZ archived_at_utc, 1:1 source binding, ancestor symlinks, scratch mounts, bad marker, two-phase audit."""
    for bad_days in (0.0, 6.999, -1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            validate_cleanup_min_age_days(bad_days)
    assert cli_main(["housekeep", "--lane", "live", "--dry-run", "--cleanup-min-age-days", "6.5"]) == 2
    assert cli_main(["housekeep", "--lane", "live", "--dry-run", "--cleanup-min-age-days", "nan"]) == 2
    assert detect_local_host_key({}) is None

    now_ts = 1800000000.0
    old_exit = now_ts - 9.0 * 86400.0
    old_arch = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ts - 8.0 * 86400.0))
    scratch_root = tmp_path / "sc"
    lake = tmp_path / "lake"

    # Naive/bare archived_at_utc, extra top-level file, wrong source_host, empty subagents
    s_naive = scratch_root / "gen2-naive"
    j_naive = s_naive / "subagents/sub-t1-0001"
    _make_job_files(j_naive, "sub-t1-0001")
    _seed_archived_job_on_lake(lake, lane="live", run_id="r-naive", job_id="sub-t1-0001", src_job_dir=j_naive, archived_at_utc="2026-11-01T00:00:00")

    s_extra = scratch_root / "gen2-extra-top"
    j_extra = s_extra / "subagents/sub-e1-0001"
    _make_job_files(j_extra, "sub-e1-0001")
    (s_extra / "unarchived_checkpoint.bin").write_bytes(b"precious-data")
    _seed_archived_job_on_lake(lake, lane="live", run_id="r-extra", job_id="sub-e1-0001", src_job_dir=j_extra, archived_at_utc=old_arch)

    s_host = scratch_root / "gen2-wrong-host"
    j_host = s_host / "subagents/sub-h1-0001"
    _make_job_files(j_host, "sub-h1-0001")
    _seed_archived_job_on_lake(lake, lane="live", run_id="r-wrong-host", job_id="sub-h1-0001", src_job_dir=j_host, archived_at_utc=old_arch, source_host="gpu81")

    s_empty = scratch_root / "gen2-empty-sub"
    (s_empty / "subagents").mkdir(parents=True)
    dummy_j = tmp_path / "dummy_j"
    _make_job_files(dummy_j, "sub-d1-0001")
    _seed_archived_job_on_lake(lake, lane="live", run_id="r-empty", job_id="sub-d1-0001", src_job_dir=dummy_j, archived_at_utc=old_arch, source_scratch=str(s_empty))

    recs = [
        RunDiscoveryRecord("r-naive", tmp_path, tmp_path, "gpu16", "live", str(s_naive), "sealed", True, old_exit, "c0", None, "verified_exited", "sealed_closeout"),
        RunDiscoveryRecord("r-extra", tmp_path, tmp_path, "gpu16", "live", str(s_extra), "sealed", True, old_exit, "c1", None, "verified_exited", "sealed_closeout"),
        RunDiscoveryRecord("r-wrong-host", tmp_path, tmp_path, "gpu16", "live", str(s_host), "sealed", True, old_exit, "c2", None, "verified_exited", "sealed_closeout"),
        RunDiscoveryRecord("r-empty", tmp_path, tmp_path, "gpu16", "live", str(s_empty), "sealed", True, old_exit, "c3", None, "verified_exited", "sealed_closeout"),
    ]
    res = evaluate_and_run_7day_cleanup(
        discovered_runs=recs,
        lane="live",
        lake_root=lake,
        transport=FakeWorkerTransport(running_by_host={"gpu16": set()}),
        protected_run_ids=set(),
        allowed_scratch_roots=(scratch_root,),
        now_epoch=now_ts,
        cleanup_lock_root=tmp_path / "clocks",
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
    )
    assert res["eligible_count"] == 0
    by_rid = {c["run_id"]: c["blocking_reasons"] for c in res["candidates"]}
    assert any("missing_or_naive_archived_at_utc" in r for r in by_rid["r-naive"])
    assert any("source_scratch_has_unarchived_top_level_entries" in r for r in by_rid["r-extra"])
    assert any("archived_receipt_identity_or_source_binding_mismatch" in r for r in by_rid["r-wrong-host"])
    assert any("source_scratch_subagents_empty" in r for r in by_rid["r-empty"])

    # Intermediate ancestor symlink rejected
    real_base = tmp_path / "real_base"
    (real_base / "gen2-child").mkdir(parents=True)
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_base)
    ok_mid, err_mid = validate_cleanup_scratch_path(str(sym_parent / "gen2-child"), allowed_scratch_roots=(sym_parent,), check_local_fs=True)
    assert ok_mid is False and err_mid == "path_or_ancestor_is_symlink"

    # Active container scratch mount protects run even if container_name differs; bad v0.1.2 marker fails closed
    st_root = tmp_path / "state_mnt"
    _write_json(st_root / "r-mounted/RUN.json", {"run_id": "r-mounted", "host": "gpu16", "scratch": str(s_extra), "phase": "sealed", "box_stopped": True, "writer_exited_at": old_exit, "container_name": "old-box"})
    _write_json(st_root / "r-mounted/JUDGE.json", {"task": "kaggle"})
    prot = discover_active_protected_run_ids(
        state_root=st_root,
        transport=FakeWorkerTransport(running_by_host={"gpu16": {"unrelated-ctr"}}, mounts_by_host={"gpu16": {"unrelated-ctr": {str(s_extra)}}}),
        worker_hosts=("gpu16",),
        lane_filter="live",
        process_inspector=lambda: [],
    )
    assert "r-mounted" in prot["protected_run_ids"] and "active_worker_container_mount" in prot["protection_reasons"]["r-mounted"]

    st_m5 = tmp_path / "state_m5"
    _write_json(st_m5 / "r-bad-marker/RUN.json", {"run_id": "r-bad-marker", "host": "gpu16", "scratch": str(scratch_root / "gen2-bad-m"), "phase": "closing", "box_stopped": True, "writer_exited_at": old_exit, "container_name": None, "container_id": None})
    _write_json(st_m5 / "r-bad-marker" / SEALED_READY_MARKER_FILENAME, {"schema": "wrong-schema", "run_id": "r-bad-marker", "ready": True, "writer_exited_at": old_exit})
    assert discover_runs(st_m5, transport=FakeWorkerTransport(running_by_host={"gpu16": set()}))[0].status == "pending_verification"

    # Two-phase delete_intent written BEFORE deleter + already_absent not counted + zero host paths in audit
    s_abs = scratch_root / "gen2-already-gone"
    j_abs = s_abs / "subagents/sub-a1-0001"
    _make_job_files(j_abs, "sub-a1-0001")
    _seed_archived_job_on_lake(lake, lane="live", run_id="r-absent", job_id="sub-a1-0001", src_job_dir=j_abs, archived_at_utc=old_arch)
    rec_abs = RunDiscoveryRecord("r-absent", tmp_path, tmp_path, "gpu16", "live", str(s_abs), "sealed", True, old_exit, "c-gone", None, "verified_exited", "sealed_closeout")
    audit_p = lake / "CLEANUP_AUDIT.jsonl"
    lock_root = tmp_path / "canon_locks"
    intent_seen = False

    def _deleter(_h: str, _s: str, _roots: tuple[Path, ...]) -> tuple[str, int, str | None]:
        nonlocal intent_seen
        lines = [json.loads(ln) for ln in audit_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        intent_seen = any(x.get("event") == "delete_intent" and x.get("run_id") == "r-absent" for x in lines)
        return "already_absent", 0, None

    exec_abs = evaluate_and_run_7day_cleanup(
        discovered_runs=[rec_abs],
        lane="live",
        lake_root=lake,
        transport=FakeWorkerTransport(running_by_host={"gpu16": set()}),
        protected_run_ids=set(),
        allowed_scratch_roots=(scratch_root,),
        execute_cleanup=True,
        now_epoch=now_ts,
        audit_log_path=audit_p,
        audit_confined_root=lake,
        cleanup_lock_root=lock_root,
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
        scratch_deleter=_deleter,
    )
    assert intent_seen is True and exec_abs["deleted_count"] == 0 and exec_abs["already_absent_count"] == 1
    assert any(lock_root.glob("cleanup_*.lock"))
    assert str(scratch_root) not in audit_p.read_text(encoding="utf-8")
    assert exec_abs["audit_g2_dual_scan"]["passed"] is True


def test_housekeeper_cli_enum_and_systemd_install_verify_before_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI validates TRAJECTORY_OPS_TECH_MEMORY_MODE enum; install_housekeeper_timer.sh rejects unsafe args & verifies before overwrite."""
    monkeypatch.setenv("TRAJECTORY_OPS_TECH_MEMORY_MODE", "invalid_enum_mode")
    assert cli_main(["housekeep", "--lane", "live", "--dry-run"]) == 2
    monkeypatch.delenv("TRAJECTORY_OPS_TECH_MEMORY_MODE", raising=False)

    script_path = Path(__file__).resolve().parent.parent / "systemd/install_housekeeper_timer.sh"
    assert subprocess.run(["bash", str(script_path), "--verify-only", "--tech-memory-mode", "llm", "--llm-model", "bad model;rm"], capture_output=True, text=True).returncode == 2
    assert subprocess.run(["bash", str(script_path), "--verify-only", "--tech-memory-mode", "llm", "--llm-timeout-sec", "0"], capture_output=True, text=True).returncode == 2

    fake_xdg = tmp_path / "fake_xdg"
    live_svc = fake_xdg / "systemd/user/trajectory-housekeeper.service"
    live_svc.parent.mkdir(parents=True)
    live_svc.write_text("# ORIGINAL LIVE UNIT MUST SURVIVE\n", encoding="utf-8")
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    fake_analyze = fake_bin / "systemd-analyze"
    fake_analyze.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
    fake_analyze.chmod(0o755)
    env_mock = {**os.environ, "XDG_CONFIG_HOME": str(fake_xdg), "TRAJECTORY_OPS_ALLOW_HOST_OVERRIDE": "1", "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"}
    res_fail = subprocess.run(
        ["bash", str(script_path), "--install", "--tech-memory-mode", "llm", "--llm-endpoint", "http://172.28.4.3:4000/v1/chat/completions", "--llm-model", "phanrouter-PR-O-6.2-sol", "--llm-timeout-sec", "180"],
        env=env_mock, capture_output=True, text=True,
    )
    assert res_fail.returncode != 0
    assert live_svc.read_text(encoding="utf-8") == "# ORIGINAL LIVE UNIT MUST SURVIVE\n"


def test_housekeeper_ce123_legacy_mode_switch_run_dir_and_off_zero_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CE-1/CE-2/CE-3: mode switch skips valid legacy lake/run_dir runs, still handles corrupt & late receipts, and off never imports note_synthesizer."""
    import shlex
    import sys
    from trajectory_ops.u_local import compute_external_receipt_fingerprint

    stub_cnt = tmp_path / "cnt.txt"
    stub_cnt.write_text("0", encoding="utf-8")
    stub_py = tmp_path / "stub.py"
    stub_py.write_text(
        "import sys; from pathlib import Path\n"
        "sys.stdin.read()\n"
        "c = Path(sys.argv[2]); c.write_text(str(int(c.read_text()) + 1))\n"
        "Path(sys.argv[1]).write_text('# 树\\n\\n- 局部验证通过（NOTES_REDACTED.md#L1）。\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(stub_py), "{last_message_path}", str(stub_cnt)]))

    def _mk_run(sub: str, *, seed_dir: str | None = None, mode_eff: str = "llm", corrupt_tm: bool = False) -> tuple[Path, str, Path, Path, dict[str, Any]]:
        sr, rid, _, _ = _build_synthetic_kaggle_run(tmp_path / sub)
        rj_p = sr / rid / "RUN.json"
        rj = json.loads(rj_p.read_text(encoding="utf-8"))
        sc_root = tmp_path / sub / "sc"
        sc_dir = sc_root / f"gen2-{rid}"
        _make_job_files(sc_dir / "subagents/sub-a1-0001", "sub-a1-0001")
        rj["scratch"], rj["container_name"] = str(sc_dir), f"ctr-{sub}"
        _write_json(rj_p, rj)
        run_p = Path(rj["run_path"])
        (run_p / "trajectory").mkdir(parents=True, exist_ok=True)
        (run_p / "trajectory/NOTES.md").write_text("# Notes\n- check 0.72\n", encoding="utf-8")
        lake = tmp_path / sub / "lake"
        if seed_dir is not None:
            dst = (lake / "stage_b/u_local" / rid) if seed_dir == "lake" else (run_p / "u-local")
            jdoc = json.loads((sr / rid / "JUDGE.json").read_text(encoding="utf-8"))
            dig = compute_external_receipt_fingerprint(sr / rid, rj, jdoc, state_root=sr, lane="live")["digest"]
            (dst / "readonly_notes_bundle").mkdir(parents=True)
            _write_json(dst / "readonly_notes_bundle/BUNDLE_MANIFEST.json", {"ok": True})
            (dst / "DEV_BRIEF_NEXT.md").write_text("# brief\n- ok\n", encoding="utf-8")
            (dst / "TREE_NEXT.md").write_text("# tree\n- ok\n", encoding="utf-8")
            if mode_eff != "agent":
                if corrupt_tm:
                    (dst / "TECH_MEMORY.json").write_text("{CORRUPT", encoding="utf-8")
                else:
                    _write_json(dst / "TECH_MEMORY.json", {"mode": mode_eff})
            urep: dict[str, Any] = {
                "run_id": rid, "lane": "live", "task": "kaggle", "status": "ok",
                "external_receipt_digest": dig, "settlement_receipt_digest": dig,
                "tech_memory_summary": {"enabled": True, "mode_requested": mode_eff, "mode_effective": mode_eff, "fallback_used": False},
            }
            if mode_eff == "agent":
                urep["agent_tree_verification"] = {"ok": True}
            _write_json(dst / "U_REPORT.json", urep)
        return sr, rid, lake, sc_root, rj

    tx = FakeWorkerTransport(running_by_host={"gpu16": set()})
    # CE-1: valid flat legacy llm lake dir with unchanged receipt -> 0 planned, 0 calls, no CURRENT.json added
    sr1, rid1, lake1, sc1, rj1 = _mk_run("ce1", seed_dir="lake", mode_eff="llm")
    st1 = run_housekeeper_tick(
        lane="live", state_root=sr1, live_lake_root=lake1, transport=tx, worker_hosts=("gpu16",),
        tech_memory_mode="agent", allowed_scratch_roots=(sc1,), process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False, now_epoch=rj1["writer_exited_at"] + 3600.0,
    )
    assert st1["u_local_processed_count"] == 0 and int(stub_cnt.read_text()) == 0
    assert not (lake1 / "stage_b/u_local" / rid1 / "CURRENT.json").exists()

    # CE-2: valid run_dir/u-local with NO lake mirror -> 0 calls, no lake mirror created
    sr2, rid2, lake2, sc2, rj2 = _mk_run("ce2", seed_dir="run_dir", mode_eff="agent")
    st2 = run_housekeeper_tick(
        lane="live", state_root=sr2, live_lake_root=lake2, transport=tx, worker_hosts=("gpu16",),
        tech_memory_mode="agent", allowed_scratch_roots=(sc2,), process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False, now_epoch=rj2["writer_exited_at"] + 3600.0,
    )
    assert st2["u_local_processed_count"] == 0 and int(stub_cnt.read_text()) == 0
    assert not (lake2 / "stage_b/u_local" / rid2).exists()

    # Corrupt TECH_MEMORY.json MUST NOT be skipped
    sr3, _rid3, lake3, sc3, rj3 = _mk_run("corrupt", seed_dir="lake", mode_eff="llm", corrupt_tm=True)
    st3 = run_housekeeper_tick(
        lane="live", state_root=sr3, live_lake_root=lake3, transport=tx, worker_hosts=("gpu16",),
        tech_memory_mode="agent", allowed_scratch_roots=(sc3,), process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False, now_epoch=rj3["writer_exited_at"] + 3600.0,
    )
    assert st3["u_local_processed_count"] == 1 and int(stub_cnt.read_text()) == 1

    # CE-3: off mode via CLI in fresh subprocess with meta_path blocker never imports note_synthesizer
    sr4, _rid4, lake4, _sc4, _rj4 = _mk_run("off_zero", seed_dir=None)
    repo_root = Path(__file__).resolve().parent.parent
    probe = (
        "import importlib.abc, sys\n"
        "class B(importlib.abc.MetaPathFinder):\n"
        "  def find_spec(self, n, p, t=None):\n"
        "    if n == 'trajectory_ops.note_synthesizer' or n.startswith('trajectory_ops.note_synthesizer.'): raise ImportError(n)\n"
        "sys.meta_path.insert(0, B())\n"
        f"sys.path.insert(0, {str(repo_root)!r})\n"
        "import trajectory_ops.cli as c\n"
        "from tests.test_g1_sidecar import FakeWorkerTransport\n"
        "orig = c.run_housekeeper_tick\n"
        "c.run_housekeeper_tick = lambda *a, **kw: orig(*a, **{**kw, 'transport': FakeWorkerTransport(running_by_host={'gpu16': set()}), 'process_inspector': lambda: [], 'host_scratch_in_use_checker': lambda _h,_s,_r: False})\n"
        f"rc = c.main(['housekeep', '--lane', 'live', '--tech-memory-mode', 'off', '--cleanup-dry-run', '--state-root', {str(sr4)!r}, '--live-lake-root', {str(lake4)!r}, '--worker-host', 'gpu16'])\n"
        "assert rc == 0 and 'trajectory_ops.note_synthesizer' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", probe], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"off zero-import failed: {proc.stderr}"
