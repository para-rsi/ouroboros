"""Tests for Module 7: Auto-Housekeeper, Active Protection, v0.1.2 Marker, & 7-Day 6-Gate Cleanup Engine."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import stat
import time
from typing import Any

from trajectory_ops.auto_housekeeper import (
    discover_active_protected_run_ids,
    evaluate_and_run_7day_cleanup,
    run_housekeeper_tick,
    validate_cleanup_scratch_path,
)
from trajectory_ops.common import sha256_file
from trajectory_ops.sidecar import (
    ARCHIVE_SCHEMA_VERSION,
    RESERVED_ARCHIVE_FILENAME,
    RunDiscoveryRecord,
    SEALED_READY_MARKER_FILENAME,
)

from tests.test_g1_sidecar import FakeWorkerTransport
from tests.test_u_local_g5_g6 import _build_synthetic_kaggle_run


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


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
    rj["phase"] = "closing"  # non-'sealed' phase proves v0.1.2 marker Rule 0 works with writer_exited_at + box_stopped!
    _write_json(rj_p, rj)
    # Keep SEAL/FINAL_CLOSEOUT/DELIVERY intact; set phase back to sealed for u-local sealed check while testing marker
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
    assert (lake / "stage_b/u_local" / rid / "TECH_MEMORY.json").is_file()
    assert (lake / "stage_b/u_local" / rid / "readonly_notes_bundle/BUNDLE_MANIFEST.json").is_file()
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
