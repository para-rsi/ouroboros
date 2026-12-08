"""Non-hollow regression tests for all 13 Codex Must-Fix items (dispatch:ctx_5c54d3c023ce)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import os
from pathlib import Path
import threading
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
from trajectory_ops.common import detect_local_host_key, publish_directory_generation
from trajectory_ops.note_synthesizer import (
    SynthesizerBackend,
    SynthesizerRawResult,
)
from trajectory_ops.redactor import (
    ChainRedactionContext,
    IndependentByteEntropyScanner,
    RuleStructuredScanner,
    redact_batch,
)
from trajectory_ops.sidecar import (
    SEALED_READY_MARKER_FILENAME,
    RunDiscoveryRecord,
    discover_runs,
)
from trajectory_ops.u_local import run_u_local, verify_brief_g5

from tests.test_auto_housekeeper import _make_job_files, _seed_archived_job_on_lake
from tests.test_g1_sidecar import FakeWorkerTransport
from tests.test_u_local_g5_g6 import _build_synthetic_kaggle_run


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# MF #1: Hard 7-day floor (CLI + execution) & strict TZ-aware ISO-8601 timestamps
# ---------------------------------------------------------------------------


def test_mf1_hard_7day_floor_and_strict_tz_archived_at(tmp_path: Path) -> None:
    for bad_days in (0.0, 6.999, -1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            validate_cleanup_min_age_days(bad_days)
    assert cli_main(["housekeep", "--lane", "live", "--dry-run", "--cleanup-min-age-days", "6.5"]) == 2
    assert cli_main(["housekeep", "--lane", "live", "--dry-run", "--cleanup-min-age-days", "nan"]) == 2

    # Bare date or naive datetime in ARCHIVED.json.archived_at_utc MUST be rejected fail-closed!
    now_ts = 1800000000.0
    old_exit = now_ts - 9.0 * 86400.0
    scratch_root = tmp_path / "sc"
    lake = tmp_path / "lake"
    for idx, bad_ts in enumerate(("2026-11-01", "2026-11-01T00:00:00")):
        sdir = scratch_root / f"gen2-naive-{idx}"
        jdir = sdir / "subagents/sub-t1-0001"
        _make_job_files(jdir, "sub-t1-0001")
        _seed_archived_job_on_lake(
            lake,
            lane="live",
            run_id=f"r-naive-{idx}",
            job_id="sub-t1-0001",
            src_job_dir=jdir,
            archived_at_utc=bad_ts,
        )
        rec = RunDiscoveryRecord(
            run_id=f"r-naive-{idx}",
            state_dir=tmp_path / "st",
            run_path=tmp_path / "rp",
            host="gpu16",
            lane="live",
            scratch=str(sdir),
            phase="sealed",
            box_stopped=True,
            writer_exited_at=old_exit,
            container_name="ctr-x",
            container_id=None,
            status="verified_exited",
            exit_proof="sealed_closeout",
        )
        res = evaluate_and_run_7day_cleanup(
            discovered_runs=[rec],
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
        assert any("missing_or_naive_archived_at_utc" in r for r in res["candidates"][0]["blocking_reasons"])


# ---------------------------------------------------------------------------
# MF #2 & #3: Exact 1:1 source equivalence (extra files/empty/source binding) + intermediate symlink ancestors
# ---------------------------------------------------------------------------


def test_mf2_and_mf3_exact_source_equivalence_binding_and_ancestor_symlinks(tmp_path: Path) -> None:
    now_ts = 1800000000.0
    old_exit = now_ts - 8.0 * 86400.0
    old_arch = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ts - 8.0 * 86400.0))

    scratch_root = tmp_path / "sc"
    lake = tmp_path / "lake"

    # Case A: Extra unarchived top-level file in source scratch -> MUST NOT be eligible!
    s_extra = scratch_root / "gen2-extra-top"
    j_extra = s_extra / "subagents/sub-e1-0001"
    _make_job_files(j_extra, "sub-e1-0001")
    (s_extra / "unarchived_checkpoint.bin").write_bytes(b"precious-data")
    _seed_archived_job_on_lake(
        lake, lane="live", run_id="r-extra", job_id="sub-e1-0001", src_job_dir=j_extra, archived_at_utc=old_arch
    )

    # Case B: ARCHIVED.json source_host mismatch -> MUST NOT be eligible!
    s_host = scratch_root / "gen2-wrong-host"
    j_host = s_host / "subagents/sub-h1-0001"
    _make_job_files(j_host, "sub-h1-0001")
    _seed_archived_job_on_lake(
        lake,
        lane="live",
        run_id="r-wrong-host",
        job_id="sub-h1-0001",
        src_job_dir=j_host,
        archived_at_utc=old_arch,
        source_host="gpu81",  # mismatch with gpu16!
    )

    # Case C: Empty source subagents dir -> MUST NOT be eligible!
    s_empty = scratch_root / "gen2-empty-sub"
    (s_empty / "subagents").mkdir(parents=True)
    # Seed a dummy job in lake so lake isn't empty, proving empty source itself is rejected
    dummy_j = tmp_path / "dummy_j"
    _make_job_files(dummy_j, "sub-d1-0001")
    _seed_archived_job_on_lake(
        lake,
        lane="live",
        run_id="r-empty",
        job_id="sub-d1-0001",
        src_job_dir=dummy_j,
        archived_at_utc=old_arch,
        source_scratch=str(s_empty),
    )

    recs = [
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
    assert any("source_scratch_has_unarchived_top_level_entries" in r for r in by_rid["r-extra"])
    assert any("archived_receipt_identity_or_source_binding_mismatch" in r for r in by_rid["r-wrong-host"])
    assert any("source_scratch_subagents_empty" in r for r in by_rid["r-empty"])

    # MF #3: Intermediate ancestor directory symlink MUST be rejected!
    real_base = tmp_path / "real_base"
    (real_base / "gen2-child").mkdir(parents=True)
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_base)
    ok_mid, err_mid = validate_cleanup_scratch_path(
        str(sym_parent / "gen2-child"),
        allowed_scratch_roots=(sym_parent,),
        check_local_fs=True,
    )
    assert ok_mid is False and err_mid == "path_or_ancestor_is_symlink"

    # Unknown hostname returns None (never blindly guesses gpu16)
    assert detect_local_host_key({}) is None


# ---------------------------------------------------------------------------
# MF #4, #5, #6, #7: Container Mounts protection, strict v0.1.2 marker, canonical source lock,
# two-phase delete_intent -> delete_result, and already_absent NOT counted in deleted_count
# ---------------------------------------------------------------------------


def test_mf4_5_6_7_mounts_strict_proof_two_phase_audit_and_already_absent(tmp_path: Path) -> None:
    now_ts = 1800000000.0
    old_exit = now_ts - 8.0 * 86400.0
    old_arch = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ts - 8.0 * 86400.0))

    scratch_root = tmp_path / "sc"
    lake = tmp_path / "lake"

    # MF #4: Container name doesn't match RUN.json, BUT container Mounts[].Source mounts scratch -> PROTECTED & BLOCKED!
    s_mnt = scratch_root / "gen2-mounted"
    j_mnt = s_mnt / "subagents/sub-m1-0001"
    _make_job_files(j_mnt, "sub-m1-0001")
    _seed_archived_job_on_lake(
        lake, lane="live", run_id="r-mounted", job_id="sub-m1-0001", src_job_dir=j_mnt, archived_at_utc=old_arch
    )
    tx_mnt = FakeWorkerTransport(
        running_by_host={"gpu16": {"unrelated-container-name"}},
        mounts_by_host={"gpu16": {"unrelated-container-name": {str(s_mnt)}}},
    )
    st_root = tmp_path / "state_mnt"
    _write_json(
        st_root / "r-mounted/RUN.json",
        {
            "run_id": "r-mounted",
            "host": "gpu16",
            "scratch": str(s_mnt),
            "phase": "sealed",
            "box_stopped": True,
            "writer_exited_at": old_exit,
            "container_name": "old-stopped-box",
        },
    )
    _write_json(st_root / "r-mounted/JUDGE.json", {"task": "kaggle"})
    prot = discover_active_protected_run_ids(
        state_root=st_root,
        transport=tx_mnt,
        worker_hosts=("gpu16",),
        lane_filter="live",
        process_inspector=lambda: [],
    )
    assert "r-mounted" in prot["protected_run_ids"]
    assert "active_worker_container_mount" in prot["protection_reasons"]["r-mounted"]

    # MF #5: v0.1.2 SEALED_READY_FOR_RESCUE.json with wrong schema or missing container identity MUST NOT pass!
    st_m5 = tmp_path / "state_m5"
    _write_json(
        st_m5 / "r-bad-marker/RUN.json",
        {
            "run_id": "r-bad-marker",
            "host": "gpu16",
            "scratch": str(scratch_root / "gen2-bad-m"),
            "phase": "closing",
            "box_stopped": True,
            "writer_exited_at": old_exit,
            "container_name": None,
            "container_id": None,
        },
    )
    _write_json(
        st_m5 / "r-bad-marker" / SEALED_READY_MARKER_FILENAME,
        {"schema": "wrong-schema", "run_id": "r-bad-marker", "ready": True, "writer_exited_at": old_exit},
    )
    disc_m5 = discover_runs(st_m5, transport=FakeWorkerTransport(running_by_host={"gpu16": set()}))
    assert disc_m5[0].status == "pending_verification"

    # MF #6 & #7: Two-phase delete_intent written & fsynced BEFORE deleter runs + already_absent NOT counted in deleted_count!
    s_abs = scratch_root / "gen2-already-gone"
    j_abs = s_abs / "subagents/sub-a1-0001"
    _make_job_files(j_abs, "sub-a1-0001")
    _seed_archived_job_on_lake(
        lake, lane="live", run_id="r-absent", job_id="sub-a1-0001", src_job_dir=j_abs, archived_at_utc=old_arch
    )
    rec_abs = RunDiscoveryRecord(
        "r-absent", tmp_path, tmp_path, "gpu16", "live", str(s_abs), "sealed", True, old_exit, "c-gone", None, "verified_exited", "sealed_closeout"
    )
    audit_p = lake / "CLEANUP_AUDIT.jsonl"
    lock_root = tmp_path / "canon_locks"
    intent_seen_before_delete = False

    def _deleter_checking_intent(_h: str, _s: str, _roots: tuple[Path, ...]) -> tuple[str, int, str | None]:
        nonlocal intent_seen_before_delete
        lines = [json.loads(ln) for ln in audit_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        intent_seen_before_delete = any(
            x.get("event") == "delete_intent" and x.get("run_id") == "r-absent" for x in lines
        )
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
        scratch_deleter=_deleter_checking_intent,
    )
    assert intent_seen_before_delete is True
    assert exec_abs["deleted_count"] == 0
    assert exec_abs["already_absent_count"] == 1
    assert any(lock_root.glob("cleanup_*.lock"))
    # MF #11: Verify zero absolute host paths in audit JSONL & 0/0 dual scan!
    audit_txt = audit_p.read_text(encoding="utf-8")
    assert str(scratch_root) not in audit_txt
    assert exec_abs["audit_g2_dual_scan"]["passed"] is True


# ---------------------------------------------------------------------------
# MF #8 & #9: /mnt/data mount path + local username G2, raw diff filename projection,
# unit-suffixed numbers (31s/128MB/2.5x), and G5 strategy redaction inside NOTES_REDACTED.md
# ---------------------------------------------------------------------------


def test_mf8_and_mf9_mount_path_username_raw_diff_name_unit_numbers_and_bundle_g5(tmp_path: Path) -> None:
    # MF #8: R14 L445 `/mnt/data/...` & local username caught by Scanner A & B and redacted cleanly!
    sc_a = RuleStructuredScanner()
    sc_b = IndependentByteEntropyScanner()
    sample_mnt = {"text": "Path('/mnt/data/invsqrt_arch/phase_parent.kmb').read_bytes()"}
    assert sc_a.scan_record(sample_mnt)
    assert sc_b.scan_record(sample_mnt)
    ctx = ChainRedactionContext(lane="live", lane_salt="mf8-test-salt-v1", chain_root="mf8")
    red_mnt = redact_batch([sample_mnt], context=ctx)
    assert red_mnt["status"] == "passed"
    assert "/mnt/data/" not in json.dumps(red_mnt["published_records"])

    uname = Path.home().name
    if len(uname) >= 4 and uname.lower() not in {"root", "user", "admin", "test", "ubuntu", "runner", "nobody", "guest"}:
        sample_u = {"text": f"Owned by {uname} on local box"}
        assert sc_a.scan_record(sample_u)
        assert sc_b.scan_record(sample_u)
        red_u = redact_batch([sample_u], context=ctx)
        assert red_u["status"] == "passed"
        assert uname not in json.dumps(red_u["published_records"])

    # MF #9: Unit-suffixed numbers (`31s`, `128MB`, `2.5x`, `50%`) caught by verify_brief_g5!
    g5_units = verify_brief_g5("Delay 31s using 128MB and 2.5x speedup (+50%).", [31, 128, 2.5, 50])
    assert g5_units["ok"] is False
    assert set(g5_units["unverified_numbers"]) >= {"31s", "128MB", "2.5x", "+50%"}

    # End-to-end Scheme A: raw diff filename anonymized, Word-like `31s` & `prioritize` stripped from bundle!
    sr, rid, _t0, best_eid = _build_synthetic_kaggle_run(tmp_path)
    rp = tmp_path / "runs" / rid
    traj = rp / "trajectory"
    diffs = traj / "candidate_diffs"
    diffs.mkdir(parents=True, exist_ok=True)
    (traj / "NOTES.md").write_text(
        "# Ledger\n\n"
        "## Results\n"
        "- Local replay with 31s injected delay and 128MB buffer failed timeout.\n"
        "- D3-portfolio: prioritize user-specified structure and Suggested starting point: H9.\n",
        encoding="utf-8",
    )
    # Plant a non-eval raw diff filename containing a canary AND a `/mnt/data/...` path inside!
    (diffs / "secret_raw_filename_canary.diff").write_text(
        "--- t0/service/runner.py\n"
        "+++ cand/service/runner.py\n"
        "@@ -1 +1,2 @@\n"
        "+p = '/mnt/data/invsqrt_arch/phase_parent.kmb'\n"
        "+# prioritize next focus on stacking\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "u_out"
    rep = run_u_local(rid, output_dir=out_dir, state_root=sr, tech_memory_mode="deterministic")
    assert rep["status"] == "ok"
    assert rep["g5_verification"]["strategy_hit_count"] == 0
    assert rep["g5_verification"]["unverified_number_count"] == 0
    assert rep["g2_dual_scan_verification"]["scanner_a_hits"] == 0
    assert rep["g2_dual_scan_verification"]["scanner_b_hits"] == 0

    # Raw filename canary MUST NOT appear anywhere in outputs!
    for fp in out_dir.rglob("*"):
        if fp.is_file():
            txt = fp.read_text(encoding="utf-8")
            assert "secret_raw_filename_canary" not in txt
            assert "/mnt/data/" not in txt
    # Bundle NOTES_REDACTED.md MUST have 0 G5 strategy words (`prioritize` / `Suggested starting point` redacted)!
    notes_red = (out_dir / "readonly_notes_bundle/NOTES_REDACTED.md").read_text(encoding="utf-8")
    assert "prioritize" not in notes_red.lower()
    assert "suggested starting point" not in notes_red.lower()
    assert "[REDACTED_STRATEGY_DIRECTIVE]" in notes_red
    # TECH_MEMORY.json MUST NOT contain unverified `31s`!
    assert "31s" not in (out_dir / "TECH_MEMORY.json").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# MF #10, #12, #13: Prior confinement + missing lane reject + output/prior overlap reject +
# identity-checked publish + HTTP slow-drip timeout & oversized response & empty LLM fallback
# ---------------------------------------------------------------------------


def test_mf10_12_13_prior_isolation_overlap_publish_identity_and_llm_slow_drip_fallback(tmp_path: Path) -> None:
    sr, rid, _t0, best_eid = _build_synthetic_kaggle_run(tmp_path)
    rp = tmp_path / "runs" / rid
    traj = rp / "trajectory"
    traj.mkdir(parents=True, exist_ok=True)
    (traj / "NOTES.md").write_text("# Ledger\n\n## H1: clean pipeline\n- Added fold scaler.\n", encoding="utf-8")

    # MF #13: output_dir overlapping prior_u_local_dir MUST be blocked!
    prior_same = tmp_path / "u_shared"
    prior_same.mkdir()
    rep_ov = run_u_local(rid, output_dir=prior_same, state_root=sr, prior_u_local_dir=prior_same)
    assert rep_ov["status"] == "blocked" and rep_ov["blocked_reason"] == "output_dir_overlaps_prior_u_local_dir"

    # MF #13: publish_directory_generation refuses overwriting existing dir with mismatched (run_id, lane)!
    existing_dir = tmp_path / "u_existing"
    _write_json(existing_dir / "U_REPORT.json", {"run_id": "other-run-id", "lane": "live"})
    staging = tmp_path / ".staging_test"
    _write_json(staging / "U_REPORT.json", {"run_id": rid, "lane": "live"})
    with pytest.raises(ValueError, match="marker identity mismatch"):
        publish_directory_generation(
            staging,
            existing_dir,
            confined_root=tmp_path,
            required_existing_marker="U_REPORT.json",
            expected_marker_identity={"run_id": rid, "lane": "live"},
        )

    # MF #10: Prior dir missing explicit `lane` in U_REPORT.json MUST be rejected fail-closed!
    prior_nolane = tmp_path / "u_nolane"
    _write_json(prior_nolane / "U_REPORT.json", {"run_id": "prior-r0", "status": "ok"})  # missing lane!
    _write_json(
        prior_nolane / "TECH_MEMORY.json",
        {
            "run_id": "prior-r0",
            "falsified_dead_ends": [
                {
                    "dead_end_id": "de-should-reject",
                    "hypothesis_tried": "Bad prior",
                    "objective_failure_reason": "Should not inherit without lane",
                    "reopen_condition": "Never",
                    "evidence_ref": "ev:notes/l1",
                    "provenance_run_id": "prior-r0",
                    "carried_forward": False,
                }
            ],
        },
    )
    out_nl = tmp_path / "u_out_nl"
    rep_nl = run_u_local(rid, output_dir=out_nl, state_root=sr, prior_u_local_dir=prior_nolane)
    assert rep_nl["status"] == "ok"
    tm_nl = json.loads((out_nl / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert tm_nl["carried_forward_dead_end_count"] == 0
    assert "prior_u_report_lane_missing_or_mismatch" in tm_nl["diagnostics"]

    # MF #12: Real local HTTP slow-drip server triggers hard wall-clock deadline fallback without blocking!
    class _SlowDripHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            try:
                for _ in range(10):
                    self.wfile.write(b" ")
                    self.wfile.flush()
                    time.sleep(0.25)
            except OSError:
                pass

        def log_message(self, format: str, *args: Any) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), _SlowDripHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.handle_request, daemon=True)
    t.start()
    try:
        out_drip = tmp_path / "u_out_drip"
        t0 = time.monotonic()
        rep_drip = run_u_local(
            rid,
            output_dir=out_drip,
            state_root=sr,
            tech_memory_mode="llm",
            llm_endpoint=f"http://127.0.0.1:{port}/v1/chat/completions",
            llm_timeout_sec=0.7,
        )
        elapsed = time.monotonic() - t0
        assert elapsed < 3.0
        assert rep_drip["status"] == "degraded"
        assert rep_drip["tech_memory_summary"]["fallback_used"] is True
        assert rep_drip["tech_memory_summary"]["fallback_reason_code"] == "llm_timeout_fallback_deterministic"
    finally:
        srv.server_close()

    # MF #12: Empty LLM output `{"mechanism_changes": [], "falsified_dead_ends": []}` triggers explicit fallback!
    class _EmptyBackend(SynthesizerBackend):
        mode_name = "llm"

        def synthesize(self, inputs: Any) -> SynthesizerRawResult:
            return SynthesizerRawResult(mechanism_changes=[], falsified_dead_ends=[], backend_mode="llm")

    out_empty = tmp_path / "u_out_empty_llm"
    rep_empty = run_u_local(
        rid,
        output_dir=out_empty,
        state_root=sr,
        tech_memory_mode="llm",
        synthesizer_backend=_EmptyBackend(),
    )
    assert rep_empty["status"] == "degraded"
    assert rep_empty["tech_memory_summary"]["fallback_used"] is True
    assert rep_empty["tech_memory_summary"]["fallback_reason_code"] == "llm_empty_output_fallback_deterministic"
    assert rep_empty["tech_memory_summary"]["mechanism_change_count"] >= 1
