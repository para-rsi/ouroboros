"""Regression tests for the 4 Stage A review backlog items."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from trajectory_ops.common import sha256_file
from trajectory_ops.receipts import _extract_session_event_refs, inspect_darvin_receipts
from trajectory_ops.redactor import ChainRedactionContext, dry_run_redact_jsonl_sample
from trajectory_ops.sidecar import (
    ScratchScanResult,
    SourceFileSpec,
    SourceJobSpec,
    TransportError,
    WorkerTransport,
    run_sidecar_archive,
)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class _ScanFlakyTransport(WorkerTransport):
    def __init__(self, *, fail_scan_hosts: set[str]) -> None:
        self.fail_scan_hosts = set(fail_scan_hosts)

    def list_running_containers(self, host: str) -> set[str] | None:
        return set()

    def container_is_running(self, host: str, container_ref: str) -> bool | None:
        return False

    def inspect_scratch_jobs(self, host: str, scratch_path: str) -> ScratchScanResult:
        if host in self.fail_scan_hosts:
            raise TransportError(f"Simulated SSH transient drop while scanning {host}")
        scratch = Path(scratch_path)
        sub = scratch / "subagents"
        if not sub.is_dir():
            return ScratchScanResult(exists=True, has_subagents_dir=False, jobs={})
        jobs: dict[str, SourceJobSpec] = {}
        for jdir in sorted(sub.iterdir()):
            if not jdir.is_dir():
                continue
            files = {
                fp.name: SourceFileSpec(fp.name, fp.stat().st_size, sha256_file(fp))
                for fp in sorted(jdir.iterdir())
                if fp.is_file()
            }
            jobs[jdir.name] = SourceJobSpec(jdir.name, files)
        return ScratchScanResult(exists=True, has_subagents_dir=True, jobs=jobs)

    def pull_job_to_staging(
        self, host: str, scratch_path: str, job_id: str, staging_dir: Path, file_names: list[str]
    ) -> None:
        src_job = Path(scratch_path) / "subagents" / job_id
        for fn in file_names:
            (staging_dir / fn).write_bytes((src_job / fn).read_bytes())


def _create_job(
    scratch: Path,
    job_id: str,
    *,
    meta_job_id: str | None = None,
    summary_job_id: str | None = None,
    summary_status: str = "completed",
    include_summary: bool = True,
    meta_status: str = "completed",
    meta_exit_code: int | None = 0,
) -> Path:
    jdir = scratch / "subagents" / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    (jdir / "session.jsonl").write_bytes(b'{"type":"session","id":"s1"}\n{"type":"message","role":"assistant"}\n')
    (jdir / "events.jsonl").write_bytes(b'{"type":"agent_start"}\n{"type":"agent_end"}\n')
    (jdir / "stderr.log").write_bytes(b"")
    meta = {
        "job_id": meta_job_id if meta_job_id is not None else job_id,
        "status": meta_status,
        "exit_code": meta_exit_code,
        "finished_at": 1796600100.0,
    }
    _write_json(jdir / "meta.json", meta)
    if include_summary:
        summary = {
            "job_id": summary_job_id if summary_job_id is not None else job_id,
            "status": summary_status,
            "exit_code": 0,
            "finished_at": 1796600105.0,
        }
        _write_json(jdir / "summary.json", summary)
    return jdir


def test_backlog1_scan_transport_error_is_per_host_retryable(tmp_path: Path) -> None:
    """Backlog #1: TransportError during inspect_scratch_jobs on one host must NOT abort other hosts."""
    state_root = tmp_path / "state"
    live_lake = tmp_path / "lake-live"
    res_lake = tmp_path / "lake-research"

    for rid, host in (("gen2-flaky-r1", "gpu52"), ("gen2-healthy-r1", "gpu16")):
        run_dir = tmp_path / "runs" / rid
        scratch = tmp_path / "scratch" / f"{rid}.xxxx"
        _create_job(scratch, f"sub-{host}-001")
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

    tx = _ScanFlakyTransport(fail_scan_hosts={"gpu52"})
    m = run_sidecar_archive(
        state_root=state_root,
        live_lake_root=live_lake,
        research_lake_root=res_lake,
        transport=tx,
    )
    # Healthy gpu16 archived cleanly; flaky gpu52 recorded as retryable error without crashing!
    assert m["totals"]["archived_ok"] == 1
    assert m["totals"]["failed_retryable"] == 1
    assert m["by_host"]["gpu16"]["archived_ok"] == 1
    assert m["by_host"]["gpu52"]["failed_retryable"] == 1
    assert len(m["errors"]) == 1
    assert m["errors"][0]["host"] == "gpu52"
    assert m["errors"][0]["retryable"] is True
    assert "transport_error_during_scan" in m["errors"][0]["error"]


def test_backlog2_dry_run_redact_jsonl_fails_closed_on_corrupt_lines(tmp_path: Path) -> None:
    """Backlog #2: Corrupt/unparseable JSONL lines in dry_run_redact_jsonl_sample MUST fail-closed."""
    sample = tmp_path / "corrupt.jsonl"
    sample.write_bytes(
        b'{"type":"message","text":"valid line"}\n'
        b'{BROKEN_JSON_LINE_SECRET_sk-proj-NotLeakedInReport12345\n'
        b'\xff\xfe\xfd\n'
        b'[1, 2, 3]\n'
    )
    ctx = ChainRedactionContext(lane="live", lane_salt="backlog2-salt-v1", chain_root="corrupt-test")
    res = dry_run_redact_jsonl_sample(sample, context=ctx, max_lines=50)

    assert res["status"] == "quarantined"
    assert res["bad_line_count"] == 3
    assert res["parse_error_count"] == 3
    assert res["parsed_records"] == 1
    assert res["stats"]["corrupt_jsonl_lines"] == 3
    dumped = json.dumps(res, ensure_ascii=False)
    assert "NotLeakedInReport12345" not in dumped
    assert len(res["quarantine_events"]) == 3
    assert {e["category"] for e in res["quarantine_events"]} == {
        "jsonl_parse_error",
        "jsonl_decode_error",
        "jsonl_non_object_line",
    }


def test_backlog3_rescue_manifest_splits_missing_parent_done_and_job_id_bound_corroboration(tmp_path: Path) -> None:
    """Backlog #3: RESCUE_MANIFEST splits missing_parent_done_jobs vs strictly job_id-bound corroborated_terminal_jobs."""
    state_root = tmp_path / "state"
    live_lake = tmp_path / "lake-live"
    res_lake = tmp_path / "lake-research"
    run_dir = tmp_path / "runs/gen2-corrob-r1"
    scratch = tmp_path / "scratch/gen2-corrob-r1.aaaa"

    # Job 1: missing parent done, valid job_id-bound summary.json -> corroborated!
    _create_job(scratch, "sub-bound-001", summary_job_id="sub-bound-001", summary_status="completed")
    # Job 2: missing parent done, SPOOFED mismatched job_id in summary.json -> NOT corroborated!
    _create_job(scratch, "sub-spoof-002", summary_job_id="sub-OTHER-999", summary_status="completed")
    # Job 3: missing parent done, no summary.json and non-terminal meta.json -> NOT corroborated!
    _create_job(
        scratch,
        "sub-running-003",
        include_summary=False,
        meta_status="running",
        meta_exit_code=None,
    )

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

    tx = _ScanFlakyTransport(fail_scan_hosts=set())
    m1 = run_sidecar_archive(state_root=state_root, live_lake_root=live_lake, research_lake_root=res_lake, transport=tx)
    assert m1["totals"]["archived_ok"] == 3
    assert m1["totals"]["missing_parent_done_jobs"] == 3
    assert m1["totals"]["corroborated_terminal_jobs"] == 1
    assert m1["totals"]["uncorroborated_missing_parent_done_jobs"] == 2
    assert m1["by_host"]["gpu16"]["corroborated_terminal_jobs"] == 1
    assert m1["by_host"]["gpu16"]["uncorroborated_missing_parent_done_jobs"] == 2

    # Check spoofed job receipt explicitly records mismatch and corroborated=False
    rec_spoof = json.loads((live_lake / "l0/subagents/live/gen2-corrob-r1/sub-spoof-002/ARCHIVED.json").read_text())
    assert rec_spoof["parent_link"]["child_terminal_corroborated"] is False
    assert rec_spoof["parent_link"]["child_terminal_proof"]["summary_job_id_mismatch"] is True
    assert rec_spoof["parent_link"]["child_terminal_proof"]["job_id_bound"] is False

    # Idempotent rerun MUST preserve exact split counts!
    m2 = run_sidecar_archive(state_root=state_root, live_lake_root=live_lake, research_lake_root=res_lake, transport=tx)
    assert m2["totals"]["skipped_already_archived"] == 3
    assert m2["totals"]["missing_parent_done_jobs"] == 3
    assert m2["totals"]["corroborated_terminal_jobs"] == 1
    assert m2["totals"]["uncorroborated_missing_parent_done_jobs"] == 2


def test_backlog4_darvin_multi_session_composite_event_key(tmp_path: Path) -> None:
    """Backlog #4: _extract_session_event_refs indexes by (session_id, event_id), preventing multi-session collisions."""
    state_root = tmp_path / "state"
    r1_dir = tmp_path / "runs/darvin-multi-r1"
    r2_dir = tmp_path / "runs/darvin-multi-r2"

    # Segment 1 has two sessions (sess-A, sess-B) that BOTH use event id "ev-1" with different payloads
    s1_dir = r1_dir / "work/.pi/sessions"
    s1_dir.mkdir(parents=True)
    (s1_dir / "01_a.jsonl").write_text(
        '{"type":"session","id":"sess-A"}\n{"type":"message","id":"ev-1","body":"from-session-A"}\n',
        encoding="utf-8",
    )
    (s1_dir / "02_b.jsonl").write_text(
        '{"type":"session","id":"sess-B"}\n{"type":"message","id":"ev-1","body":"from-session-B"}\n',
        encoding="utf-8",
    )

    # Terminal segment 2 has matching sess-A/ev-1 and matching sess-B/ev-1 (zero real conflicts!)
    s2_dir = r2_dir / "work/.pi/sessions"
    s2_dir.mkdir(parents=True)
    (s2_dir / "01_a.jsonl").write_text(
        '{"type":"session","id":"sess-A"}\n{"type":"message","id":"ev-1","body":"from-session-A"}\n',
        encoding="utf-8",
    )
    (s2_dir / "02_b.jsonl").write_text(
        '{"type":"session","id":"sess-B"}\n{"type":"message","id":"ev-1","body":"from-session-B"}\n',
        encoding="utf-8",
    )

    _, digests, refs = _extract_session_event_refs("darvin-multi-r1", r1_dir)
    assert ("sess-A", "ev-1") in digests
    assert ("sess-B", "ev-1") in digests
    assert digests[("sess-A", "ev-1")] != digests[("sess-B", "ev-1")]
    assert len(refs) == 2

    # Wire RUN.json / RESULT.json for inspect_darvin_receipts
    result_doc = {"schema": "darvin-result-v1", "seal": {"refs": [], "dev_score": 0.5}}
    _write_json(r1_dir / "RUN_MANIFEST.json", {"run_id": "darvin-multi-r1"})
    _write_json(r2_dir / "RUN_MANIFEST.json", {"run_id": "darvin-multi-r2", "resumed_from": {"prior_run_id": "darvin-multi-r1"}})
    _write_json(state_root / "darvin-multi-r1/RUN.json", {"run_id": "darvin-multi-r1", "run_path": str(r1_dir)})
    _write_json(
        state_root / "darvin-multi-r2/RUN.json",
        {
            "run_id": "darvin-multi-r2",
            "run_path": str(r2_dir),
            "box_stopped": True,
            "writer_exited_at": 1796600900.0,
        },
    )
    _write_json(state_root / "darvin-multi-r2/JUDGE.json", {"task": "darvin", "darvin": {"subnet_id": 1, "competition": "demo"}})
    _write_json(r2_dir / "RESULT.json", result_doc)
    _write_json(state_root / "darvin-multi-r2/host/RESULT.json", result_doc)

    rep = inspect_darvin_receipts("darvin-multi-r2", state_root=state_root)
    assert rep["local_authority_ok"] is True
    assert rep["session_chain_summary"]["content_conflict_count"] == 0
    assert rep["session_chain_summary"]["side_branch_count"] == 0
