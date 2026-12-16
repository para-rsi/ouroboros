"""Tests for memory_merge (4 public functions + revocation) and auto_housekeeper (6 gates, v2, alerts)."""
from __future__ import annotations
import json
import os
import stat
from pathlib import Path
import pytest
from conftest import (
    FakeTransport, make_fake_agent_script, make_kaggle_run, make_v2_launch_and_exit,
    wjson, wtext,
)
from trajectory_ops.auto_housekeeper import (
    discover_active_protected_run_ids, discover_authorized_v2_launch_attempt,
    emit_ruler_alert, evaluate_and_run_7day_cleanup, run_housekeeper_tick,
    validate_cleanup_min_age_days, validate_cleanup_scratch_path,
)
from trajectory_ops.common import sha256_file
from trajectory_ops.memory_merge import (
    materialize_merged_memory, merge_memory_from_paths, merge_memory_sources,
    verify_merged_memory_bundle,
)
from trajectory_ops.post_run_ledger import revoke_post_run_publication
from trajectory_ops.sidecar import RunDiscoveryRecord


def test_memory_merge_dedup_conflict_chunked_tamper_and_revocation(tmp_path: Path) -> None:
    # Empty explicit no-backfill & unsupported task block
    emp = merge_memory_sources([], expected_lane="live")
    assert emp["status"] == "empty" and emp["auto_backfill_forbidden"] is True
    assert merge_memory_sources([], expected_task="rsi_research")["status"] == "blocked"

    # Two sources with shared entry, conflicting entry ID, and materials
    t1 = "# T1\n\n## 宿主机结算\n- ok\n\n## 技术\n- [ID: f1] Use log transform.\n- [ID: f2] Depth 6.\n"
    t2 = "# T2\n\n## 技术\n- [ID: f1] Use log transform.\n- [ID: f2] Depth 10.\n"
    s1, s2 = tmp_path / "r1/u-local", tmp_path / "r2/u-local"
    for d, rid, txt in ((s1, "r1", t1), (s2, "r2", t2)):
        wtext(d / "TREE_NEXT.md", txt)
        wjson(d / "U_REPORT.json", {"run_id": rid, "lane": "live", "task": "kaggle", "status": "ok", "semantic_ruler_id": "ruler-1"})
        wtext(d / "readonly_notes_bundle/NOTES_REDACTED.md", f"note {rid}\n")

    merged = merge_memory_from_paths(
        [{"source_id": "r1", "u_local_dir": str(s1), "parts": ["tree", "materials"]},
         {"source_id": "r2", "u_local_dir": str(s2), "parts": ["tree", "materials"]}],
        expected_lane="live", expected_task="kaggle", expected_ruler_id="ruler-1",
        allowed_source_roots=[tmp_path], output_dir=tmp_path / "merged_out",
    )
    assert merged["status"] == "ok" and merged["dedup_summary"]["dedup_merged_count"] == 1
    assert merged["dedup_summary"]["conflict_count"] == 1
    ver = verify_merged_memory_bundle(tmp_path / "merged_out/TREE.md", expected_ruler_id="ruler-1", allowed_roots=[tmp_path])
    assert ver["ok"] is True

    # Chunked volumes when exceeding max_tree_bytes
    big_t = "# Big\n\n" + "\n\n".join(f"- [ID: k{i}] " + ("content " * 30) for i in range(12)) + "\n"
    c_res = merge_memory_sources(
        [{"source_id": "b1", "tree_text": big_t, "semantic_ruler_id": "r1"},
         {"source_id": "b2", "tree_text": big_t.replace("k", "m"), "semantic_ruler_id": "r1"}],
        expected_ruler_id="r1", max_tree_bytes=900, max_volume_bytes=900,
    )
    assert c_res["mode"] == "merged_chunked" and len(c_res["volumes"]) >= 2
    mat = materialize_merged_memory(c_res, tmp_path / "chunked_out")
    assert verify_merged_memory_bundle(Path(mat["tree_path"]), expected_ruler_id="r1")["ok"] is True

    # Tampering a volume fails verification
    (tmp_path / "chunked_out" / c_res["volumes"][0]["path"]).write_text("tampered\n", encoding="utf-8")
    assert verify_merged_memory_bundle(Path(mat["tree_path"]), expected_ruler_id="r1")["ok"] is False

    # Revoking source tree invalidates existing merged bundle AND blocks fresh merge
    revoke_post_run_publication(s1, target="tree", reason="bad")
    ver_rev = verify_merged_memory_bundle(tmp_path / "merged_out/TREE.md", expected_ruler_id="ruler-1")
    assert ver_rev["ok"] is False and any("source_tree_revoked" in e for e in ver_rev["errors"])
    blk = merge_memory_from_paths([{"source_id": "r1", "u_local_dir": str(s1)}], expected_ruler_id="ruler-1")
    assert blk["status"] == "blocked" and blk["blocked_reason"] == "source_tree_revoked"


def test_housekeeper_7day_cleanup_6_iron_gates_and_active_protection(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        validate_cleanup_min_age_days(6.9)
    assert validate_cleanup_min_age_days(7.0) == 7.0

    allowed = (tmp_path / "local",)
    (tmp_path / "local").mkdir()
    assert validate_cleanup_scratch_path("/mnt/zt/disk4/gen2-x", allowed_scratch_roots=allowed)[0] is False
    assert validate_cleanup_scratch_path(str(tmp_path / "local/notgen2"), allowed_scratch_roots=allowed)[0] is False
    sym = tmp_path / "local/gen2-sym"
    sym.symlink_to(tmp_path)
    assert validate_cleanup_scratch_path(str(sym), allowed_scratch_roots=allowed, check_local_fs=True) == (False, "path_or_ancestor_is_symlink")

    # Active protection distinguishes successor u-local handoff vs active run body mount
    sroot = tmp_path / "state"
    r1 = tmp_path / "runs/gen2-old"
    r2 = tmp_path / "runs/gen2-body"
    for rid, rdir in (("gen2-old", r1), ("gen2-body", r2)):
        wjson(sroot / rid / "JUDGE.json", {"task": "kaggle"})
        wjson(sroot / rid / "RUN.json", {"run_id": rid, "run_path": str(rdir), "phase": "sealed", "box_stopped": True, "writer_exited_at": 100.0, "host": "gpu16"})
        for fn in ("SEAL.json", "FINAL_CLOSEOUT.json", "DELIVERY.json"):
            wjson(sroot / rid / "host" / fn, {"ok": True})
            wjson(rdir / fn, {"ok": True})
    tx = FakeTransport()
    tx.mounts["gpu16"] = {"succ": {str(r1 / "u-local"), str(r2 / "work")}}
    prot = discover_active_protected_run_ids(state_root=sroot, transport=tx, worker_hosts=("gpu16",), process_inspector=lambda: [])
    assert "gen2-old" not in prot["protected_run_ids"] and "gen2-body" in prot["protected_run_ids"]

    # 6-gate cleanup positive execute & negative age gate
    lake = tmp_path / "lake"
    sc_ok = tmp_path / "local/gen2-clean-ok"
    (sc_ok / "subagents/j1").mkdir(parents=True)
    fbytes = b'{"ok":1}\n'
    wtext(sc_ok / "subagents/j1/session.jsonl", fbytes.decode())
    l0 = lake / "l0/subagents/live/gen2-clean-ok/j1"
    wtext(l0 / "session.jsonl", fbytes.decode())
    sha = sha256_file(l0 / "session.jsonl")
    wjson(l0 / "ARCHIVED.json", {
        "run_id": "gen2-clean-ok", "lane": "live", "job_id": "j1",
        "source_host": "gpu16", "source_scratch": str(sc_ok),
        "archived_at_utc": "2026-12-01T00:00:00Z",
        "files": [{"name": "session.jsonl", "size": len(fbytes), "sha256": sha}],
    })
    tx.add_job("gpu16", str(sc_ok), "j1", {"session.jsonl": fbytes})
    rec = RunDiscoveryRecord(
        "gen2-clean-ok", sroot / "gen2-clean-ok", None, "gpu16", "live", str(sc_ok),
        "sealed", True, 1796000000.0, "c1", None, "verified_exited", "sealed_closeout",
    )
    now_old = 1797000000.0  # > 11 days after 2026-12-01 & writer_exited_at
    res_exec = evaluate_and_run_7day_cleanup(
        discovered_runs=[rec], lane="live", lake_root=lake, transport=tx, protected_run_ids=set(),
        allowed_scratch_roots=allowed, execute_cleanup=True, now_epoch=now_old,
        cleanup_lock_root=tmp_path / "clocks",
    )
    assert res_exec["deleted_count"] == 1 and not sc_ok.exists() and res_exec["audit_g2_dual_scan"]["passed"] is True


def test_housekeeper_v2_tick_ruler_alerts_and_rule0_suppression(tmp_path: Path, monkeypatch) -> None:
    fx = make_kaggle_run(tmp_path, "gen2-hk-v2", t0_lb=0.90, win_lb=0.80)  # LB regressed -> divergence alert!
    v2 = make_v2_launch_and_exit(fx)
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", make_fake_agent_script(tmp_path, "# 树\n\n- 尝试新特征。\n"))

    disc = discover_authorized_v2_launch_attempt(
        run_id=fx["run_id"], run_path=fx["run_dir"], state_dir=fx["state_dir"],
        run_doc=json.loads((fx["state_dir"] / "RUN.json").read_text()),
        judge_doc=fx["judge"], lane="live",
    )
    assert disc["kind"] == "v2_ready"

    lake = tmp_path / "live_lake"
    tx = FakeTransport()
    st = run_housekeeper_tick(
        lane="live", state_root=fx["state_root"], live_lake_root=lake, research_lake_root=tmp_path / "res_lake",
        transport=tx, worker_hosts=("gpu16",), process_inspector=lambda: [],
    )
    assert st["status"] == "ok" and st["u_local_processed_count"] == 1
    assert st["ruler_alerts_emitted_count"] == 1 and st["g2_dual_scan"]["passed"] is True

    # Rule 0 suppresses research alerts
    sup = emit_ruler_alert(
        alerts_dir=lake / "ruler_alerts", lane="research", task="rsi_research", run_id="rsi-research-1",
        ruler_id="ruler-v1-x", ruler_sha256=None, reason="local_vs_lb_divergence", summary="s", evidence={},
    )
    assert sup["written"] is False and sup["action"] == "suppressed_rule0_research_lane"
