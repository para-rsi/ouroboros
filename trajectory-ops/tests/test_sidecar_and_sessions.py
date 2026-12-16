"""G1 external subagent archive sidecar and multi-generation parent session reader tests."""
from __future__ import annotations
import json
from pathlib import Path
from conftest import FakeTransport, wjson, wtext
from trajectory_ops.redactor import ChainRedactionContext
from trajectory_ops.session_reader import (
    extract_per_generation_facts, inspect_parent_session, iter_parent_session_chunks,
)
from trajectory_ops.sidecar import (
    RESERVED_ARCHIVE_FILENAME, SEALED_READY_MARKER_FILENAME, SEALED_READY_MARKER_SCHEMA,
    discover_runs, run_sidecar_archive,
)


def _setup_sidecar_run(
    tmp_path: Path, run_id: str, scratch: str, *, box_stopped: bool = True,
    phase: str = "sealed", writer_exited_at: float | None = 1797000000.0,
    cname: str | None = "ctr-1",
) -> tuple[Path, Path, Path, Path]:
    sroot, live_lake, res_lake = tmp_path / "state", tmp_path / "live_lake", tmp_path / "res_lake"
    sdir = sroot / run_id
    rdir = tmp_path / "runs" / run_id
    (rdir / "trajectory").mkdir(parents=True, exist_ok=True)
    wjson(sdir / "JUDGE.json", {"task": "kaggle", "kaggle": {"competition": "c1"}})
    wjson(sdir / "RUN.json", {
        "run_id": run_id, "run_path": str(rdir), "host": "gpu16", "scratch": scratch,
        "phase": phase, "box_stopped": box_stopped, "writer_exited_at": writer_exited_at,
        "container_name": cname,
    })
    if phase == "sealed":
        wjson(sdir / "host/SEAL.json", {"refs": ["e-1"], "dev_score": 0.9})
    return sroot, live_lake, res_lake, rdir


def test_g1_sidecar_tiers_idempotency_conflict_and_corroboration(tmp_path: Path) -> None:
    scratch = "/mnt/zt/local/gen2-sc-01"
    sroot, live_lake, res_lake, rdir = _setup_sidecar_run(tmp_path, "gen2-sc-01", scratch)
    # Parent session has start+done for j1, start only for j2 (missing done)
    wtext(rdir / "trajectory/pi-session.jsonl", "\n".join([
        json.dumps({"type": "session", "id": "sess-1"}),
        json.dumps({"message": {"role": "assistant", "content": [{"type": "toolCall", "id": "tc1", "name": "subagent_start"}]}}),
        json.dumps({"message": {"role": "toolResult", "toolName": "subagent_start", "toolCallId": "tc1", "details": {"job_id": "j1"}}}),
        json.dumps({"type": "custom_message", "customType": "subagent_done", "details": {"job_id": "j1", "status": "completed", "exit_code": 0}}),
        json.dumps({"message": {"role": "toolResult", "toolName": "subagent_start", "toolCallId": "tc2", "details": {"job_id": "j2"}}}),
    ]) + "\n")

    tx = FakeTransport()
    tx.add_job("gpu16", scratch, "j1", {
        "session.jsonl": b'{"ok":1}\n', "events.jsonl": b'{"ev":1}\n',
        "stderr.log": b"", "meta.json": json.dumps({"job_id": "j1", "status": "completed"}).encode(),
        "models.json": b'{"secret":"must_exclude"}',
    })
    # j2 has truncated tail -> Tier B, plus job_id-bound summary corroboration
    tx.add_job("gpu16", scratch, "j2", {
        "session.jsonl": b'{"ok":1}\n{"trunc', "events.jsonl": b'{"ev":1}\n',
        "stderr.log": b"", "meta.json": json.dumps({"job_id": "j2"}).encode(),
        "summary.json": json.dumps({"job_id": "j2", "status": "completed", "exit_code": 0}).encode(),
    })
    # j3 has corrupt middle line -> incomplete
    tx.add_job("gpu16", scratch, "j3", {
        "session.jsonl": b'{"ok":1}\n{bad}\n{"ok":2}\n', "events.jsonl": b'{"ev":1}\n',
        "stderr.log": b"", "meta.json": json.dumps({"job_id": "j3"}).encode(),
    })

    m1 = run_sidecar_archive(state_root=sroot, live_lake_root=live_lake, research_lake_root=res_lake, transport=tx)
    assert m1["totals"]["archived_ok"] == 3
    assert m1["totals"]["tier_A"] == 1 and m1["totals"]["tier_B"] == 1 and m1["totals"]["tier_incomplete"] == 1
    assert m1["totals"]["corroborated_terminal_jobs"] == 1
    assert not (live_lake / "l0/subagents/live/gen2-sc-01/j1/models.json").exists()

    # Idempotent rerun
    m2 = run_sidecar_archive(state_root=sroot, live_lake_root=live_lake, research_lake_root=res_lake, transport=tx)
    assert m2["totals"]["skipped_already_archived"] == 3 and m2["totals"]["archived_ok"] == 0

    # Conflict preserves existing archive & writes .conflicts/
    tx.scratches[("gpu16", scratch)]["j1"]["stderr.log"] = b"changed"
    m3 = run_sidecar_archive(state_root=sroot, live_lake_root=live_lake, research_lake_root=res_lake, transport=tx)
    assert m3["totals"]["conflict_preserved_existing"] == 1
    assert any((live_lake / ".conflicts").glob("*.json"))

    # Reserved ARCHIVED.json in source rejected
    tx.add_job("gpu16", scratch, "j_bad", {RESERVED_ARCHIVE_FILENAME: b"{}", "meta.json": b"{}"})
    m4 = run_sidecar_archive(state_root=sroot, live_lake_root=live_lake, research_lake_root=res_lake, transport=tx)
    assert m4["totals"]["failed_retryable"] == 1


def test_g1_strict_exit_proofs_and_live_container_skip(tmp_path: Path) -> None:
    sroot, live_lake, res_lake, _ = _setup_sidecar_run(
        tmp_path, "gen2-active", "/mnt/zt/local/gen2-active", box_stopped=False, phase="running", writer_exited_at=None,
    )
    tx = FakeTransport()
    tx.running["gpu16"] = {"ctr-1"}
    recs = discover_runs(sroot, transport=tx, live_lake_root=live_lake, research_lake_root=res_lake)
    assert recs[0].status == "skipped_active" and recs[0].skip_reason == "container_still_running"

    # Sealed-ready marker proves exit when container absent
    tx.running["gpu16"] = set()
    wjson(sroot / "gen2-active/host" / SEALED_READY_MARKER_FILENAME, {
        "schema": SEALED_READY_MARKER_SCHEMA, "run_id": "gen2-active",
    })
    recs2 = discover_runs(sroot, transport=tx, live_lake_root=live_lake, research_lake_root=res_lake)
    assert recs2[0].status == "verified_exited" and recs2[0].exit_proof == "sealed_ready_for_rescue"


def test_session_reader_multi_generation_anomalies_and_redaction(tmp_path: Path) -> None:
    rdir = tmp_path / "run1"
    eid = "e-" + "a" * 64
    wtext(rdir / "trajectory/pi-session.jsonl", "\n".join([
        json.dumps({"type": "session", "id": "s0"}),
        json.dumps({"id": "ev1", "message": {"role": "assistant", "content": f"Scored {eid} ok"}}),
        json.dumps({"id": "ev2", "isError": True, "error": "OOM at /home/secretuser/work sk-proj-1234567890abcdef"}),
    ]) + "\n")
    wjson(rdir / "trajectory/session-index.json", {
        "run_id": "run1",
        "generations": [
            {"generation": 0, "session_id": "s0", "start_line": 1, "line_count": 2},
            {"generation": 1, "session_id": "s1", "start_line": 3, "line_count": 1},
            {"generation": 2, "session_id": "s2", "missing": True},
        ],
    })
    plan = inspect_parent_session(rdir, expected_run_id="run1")
    assert plan.source_kind == "archived_indexed" and plan.incomplete is True and plan.missing_generations == (2,)
    stats: dict = {}
    chunks = list(iter_parent_session_chunks(rdir, expected_run_id="run1", chunk_size=2, plan_out=stats))
    assert len(chunks) == 2 and stats["total_records"] == 3

    ctx = ChainRedactionContext(lane="live", lane_salt="sess-salt-1234", chain_root="run1")
    ledger = extract_per_generation_facts(
        rdir, context=ctx, eval_rows_by_id={eid: {"state": "scored", "delivery_passed": True, "ruler_id": "r1"}},
        expected_run_id="run1",
    )
    assert ledger["generation_count"] == 3 and ledger["g2_redaction_passed"] is True
    assert ledger["generations"][0]["authoritative_eval_refs"][0]["eval_id"] == eid
    assert "/home/secretuser" not in json.dumps(ledger)
    assert "sk-proj-" not in json.dumps(ledger)
