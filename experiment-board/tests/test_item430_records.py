"""Compact regressions for Item #430: unified Gen 2 reading (Item 3) and Gen 1 lazy archive (Item 4)."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from board import gen2 as gen2_mod
from board.cache import BoardStateStore
from board.discovery import discover_disk_runs
from board.gen1_archive import SCHEMA_VERSION, export_gen1_archive, open_gen1_archive, verify_gen1_archive
from tests.helpers import http_json, make_isolated_board_config, running_board_server, write_json as _wjson
from tests.test_gen1_archive import _make_gen1_run


def _iso_store(
    base: Path,
    *,
    roots: list[str],
    gen2_roots: list[str],
    state_dir: Path,
    archive_path: Any,
    now: float,
    disk_discoverer: Any,
    systemd_discoverer: Any = None,
) -> tuple[BoardStateStore, Path]:
    cfg = make_isolated_board_config(
        base,
        roots=roots,
        gen2_roots=gen2_roots,
        gen2_state_dir=state_dir,
        darvin_runs_dirs=[],
        darvin_repo_dir=None,
        bench_ledger_path=None,
        launcher_jobs_path=None,
        rsi_research_dir=base / "no-research",
        gen1_archive_path=archive_path,
    )
    store = BoardStateStore(
        cfg,
        systemd_discoverer=systemd_discoverer or (lambda: []),
        disk_discoverer=disk_discoverer,
        cockpit_fetcher=lambda _u, _t: None,
        clock=lambda: now,
    )
    return store, cfg.web_dir


def test_item430_unified_gen2_dedup_lifecycle_and_single_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shared fixture catches alias double-count, status/lease/clear drift, and extra Gen 2 scans."""
    t_now = 1800000000.0
    g1, g2, st = tmp_path / "g1", tmp_path / "g2", tmp_path / "st"
    g1.mkdir()
    g2.mkdir()

    # Alias dir (waiting_for_platform + >300s heartbeat), starting+box_stopped, followup+box_stopped, crash+lease
    r_wait = g2 / "alias-wait"
    _wjson(r_wait / "RUN_MANIFEST.json", {"schema": "gen2-manifest-v1", "run_id": "g2-wait", "competition": "name-that-llm", "task": "kaggle", "created_at": t_now - 900})
    _wjson(r_wait / "LIVE_STATUS.json", {"schema": "gen2-thin-live-v1", "run_id": "g2-wait", "phase": "waiting_for_platform", "updated_at": t_now - 420})
    _wjson(st / "g2-wait" / "RUN.json", {"run_id": "g2-wait", "run_path": str(r_wait), "phase": "waiting_for_platform", "box_stopped": False, "lease": {"host": "gpu52", "gpu_index": 0, "lease_until": t_now + 3600, "active": True}})

    r_start = g2 / "g2-start"
    _wjson(r_start / "RUN_MANIFEST.json", {"schema": "gen2-manifest-v1", "run_id": "g2-start", "competition": "name-that-llm", "task": "kaggle", "created_at": t_now - 60})
    _wjson(r_start / "LIVE_STATUS.json", {"schema": "gen2-thin-live-v1", "run_id": "g2-start", "phase": "starting", "updated_at": t_now - 5})
    _wjson(st / "g2-start" / "RUN.json", {"run_id": "g2-start", "run_path": str(r_start), "phase": "starting", "box_stopped": True})

    r_fu = g2 / "g2-fu"
    _wjson(r_fu / "RUN_MANIFEST.json", {"schema": "gen2-manifest-v1", "run_id": "g2-fu", "competition": "name-that-llm", "task": "kaggle", "created_at": t_now - 800})
    _wjson(r_fu / "BOARD_SUMMARY.json", {"schema": "gen2-thin-board-v1", "run_id": "g2-fu", "phase": "platform_followup", "heartbeat": t_now - 10, "gpu_lease": {"host": "gpu52", "gpu_index": 1, "lease_until": t_now + 3600, "active": True}})
    _wjson(st / "g2-fu" / "RUN.json", {"run_id": "g2-fu", "run_path": str(r_fu), "phase": "platform_followup", "box_stopped": True})

    r_crash = g2 / "g2-crash"
    _wjson(r_crash / "RUN_MANIFEST.json", {"schema": "gen2-manifest-v1", "run_id": "g2-crash", "competition": "name-that-llm", "task": "kaggle", "created_at": t_now - 700})
    _wjson(r_crash / "LIVE_STATUS.json", {"schema": "gen2-thin-live-v1", "run_id": "g2-crash", "phase": "research", "updated_at": t_now - 40, "container_id": "cid-1", "gpu_lease": {"host": "gpu52", "gpu_index": 2, "lease_until": t_now + 3600, "active": True}})
    _wjson(st / "g2-crash" / "RUN.json", {"run_id": "g2-crash", "run_path": str(r_crash), "phase": "research", "box_stopped": False, "writer_exited_at": t_now - 20})

    # Duplicate run_id alias (stale running vs authoritative sealed + late 0.0) & LIVE explicit clear
    r_dup_stale = g2 / "copied-alias-stale"
    _wjson(r_dup_stale / "RUN_MANIFEST.json", {"schema": "gen2-manifest-v1", "run_id": "g2-dup", "competition": "ntl", "task": "kaggle", "created_at": t_now - 600})
    _wjson(r_dup_stale / "LIVE_STATUS.json", {"schema": "gen2-thin-live-v1", "run_id": "g2-dup", "phase": "research", "updated_at": t_now - 500})

    r_dup = g2 / "g2-dup"
    _wjson(r_dup / "RUN_MANIFEST.json", {"schema": "gen2-manifest-v1", "run_id": "g2-dup", "competition": "name-that-llm", "task": "kaggle", "created_at": t_now - 600})
    _wjson(r_dup / "LIVE_STATUS.json", {"schema": "gen2-thin-live-v1", "run_id": "g2-dup", "phase": "research", "updated_at": t_now - 300, "public_lb_verified": {"score": 0.42, "verified_at": t_now - 300}})
    _wjson(r_dup / "BOARD_SUMMARY.json", {"schema": "gen2-thin-board-v1", "run_id": "g2-dup", "phase": "sealed", "heartbeat": t_now - 10, "public_lb_verified": {"score": 0.0, "verified_at": t_now - 10}})
    _wjson(st / "g2-dup" / "RUN.json", {"run_id": "g2-dup", "run_path": str(r_dup), "phase": "sealed", "box_stopped": True, "research_stop": "subscription_pause"})

    r_clear = g2 / "g2-clear"
    _wjson(r_clear / "RUN_MANIFEST.json", {"schema": "gen2-manifest-v1", "run_id": "g2-clear", "competition": "rogii-2-wellbore-curve-tracing", "task": "kaggle", "created_at": t_now - 400})
    _wjson(r_clear / "BOARD_SUMMARY.json", {"schema": "gen2-thin-board-v1", "run_id": "g2-clear", "phase": "research", "heartbeat": t_now - 20, "dev_champion": {"id": "c1", "dev_score": 0.99}, "eval_queue": {"running": 2}, "tool_errors": {"bash": 3}})
    _wjson(r_clear / "LIVE_STATUS.json", {"schema": "gen2-thin-live-v1", "run_id": "g2-clear", "phase": "research", "updated_at": t_now - 5, "dev_champion": None, "eval_queue": {}, "tool_errors": {}})

    # Darvin & research isolation
    _wjson(g2 / "darvin-rsi" / "darvin-ppt322-r1" / "BOARD_SUMMARY.json", {"schema": "gen2-thin-board-v1", "run_id": "darvin-ppt322-r1", "line": "darvin", "competition": "ppt322", "phase": "research", "heartbeat": t_now - 5})
    _wjson(g2 / "rsi-research" / "res-traffic-r1" / "RUN_MANIFEST.json", {"schema": "gen2-manifest-v1", "run_id": "res-traffic-r1", "competition": "traffic-demo", "task": "traffic", "created_at": t_now - 200})
    _wjson(g2 / "rsi-research" / "res-traffic-r1" / "LIVE_STATUS.json", {"schema": "gen2-thin-live-v1", "run_id": "res-traffic-r1", "phase": "research", "updated_at": t_now - 5})

    scans = [0]
    orig_discover = gen2_mod.discover_gen2_run_dirs
    monkeypatch.setattr(gen2_mod, "discover_gen2_run_dirs", lambda *a, **kw: (scans.__setitem__(0, scans[0] + 1), orig_discover(*a, **kw))[1])

    store, web_dir = _iso_store(tmp_path / "iso", roots=[str(g1)], gen2_roots=[str(g2)], state_dir=st, archive_path=None, now=t_now, disk_discoverer=lambda _r: [])
    with running_board_server(store, web_dir) as (_, url, _):
        _, ov, _ = http_json(url, "/api/overview?window=all")
        _, cmp_doc, _ = http_json(url, "/api/compare?window=all")
        _, evo, _ = http_json(url, "/api/evolution?window=all")
        _, ln, _ = http_json(url, "/api/lines")
        _, exp, _ = http_json(url, "/api/experiments?line=kaggle&limit=100")
        st_alias, det_alias, _ = http_json(url, "/api/experiments/detail?line=kaggle&target=ntl&run_id=g2-dup")

    assert scans[0] == 1  # shared store: zero extra scan from /api/experiments
    g2_by_id = {r["run_id"]: r for r in ov["gen2_runs"]}
    assert len(ov["gen2_runs"]) == len(g2_by_id)  # alias deduplicated
    assert g2_by_id["g2-wait"]["heartbeat_stale"] is True and g2_by_id["g2-fu"]["holds_gpu_lease"] is False
    assert g2_by_id["g2-crash"]["effective_status"] == "crashed" and g2_by_id["g2-crash"]["holds_gpu_lease"] is True
    assert g2_by_id["g2-dup"]["phase"] == "sealed" and g2_by_id["g2-dup"]["public_lb_verified"]["score"] == 0.0
    assert g2_by_id["g2-clear"]["dev_champion"]["dev_score"] is None and g2_by_id["g2-clear"]["eval_queue"] == {}

    assert ov["summary"]["kaggle_running_count"] == 4  # wait, start, fu, clear
    assert ov["summary"]["gen2_active_count"] == evo["lines_summary"]["gen2_runs_active"] == 6
    assert ov["benchmarks"]["name-that-llm"]["active_count"] == next(s["active_count"] for s in cmp_doc["standings"] if s["competition"] == "name-that-llm") == 3
    assert ov["gpu_leases"]["active_count"] == ln["gpu_leases"]["active_count"] == 2
    exp_map = {r["run_id"]: r["status"] for r in exp["items"]}
    assert {rid for rid, s in exp_map.items() if s == "running"} == {"g2-wait", "g2-start", "g2-fu", "g2-clear"}
    assert exp_map["g2-crash"] == "failed" and exp_map["g2-dup"] == "paused"
    assert "darvin-ppt322-r1" not in exp_map and "res-traffic-r1" not in exp_map
    assert st_alias == 200 and det_alias["run"]["run_id"] == "g2-dup"


def test_item430_gen1_archive_lazy_detail_scan_counts_and_explicit_gaps(tmp_path: Path) -> None:
    """Reuses _make_gen1_run to verify zero-scan complete archive, 31+ reports, BASE-2 integrity, and explicit gap fallback."""
    t_now = 1800000000.0
    g1_root = tmp_path / "g1-src"
    for nm in ("obscura-r1", "obscura-r2"):
        rdir = _make_gen1_run(g1_root, batch="rsi-demo", name=nm, comp="obscura")
        (rdir / "events.jsonl").write_text('{"seq":1}\n{"seq":2}\n{"seq":3}\n', encoding="utf-8")
        res_dir = rdir / "live" / "research"
        res_dir.mkdir(parents=True, exist_ok=True)
        for i in range(1, 32 if nm == "obscura-r1" else 2):
            fp = res_dir / f"rep-{i:02d}.md"
            fp.write_text(f"# Report {i:02d}\nBody {i:02d}.\n", encoding="utf-8")
            os.utime(fp, (t_now - 1000 + i, t_now - 1000 + i))
        _wjson(rdir / "evaluations" / "t1-c1" / "RECEIPT.json", {"valid": True, "value": 1.04, "metric": "rmse", "mode": "min", "ended_epoch": t_now - 200})

    arch_path = tmp_path / "archive" / "gen1_runs_snapshot.json"
    exported = export_gen1_archive([str(g1_root)], arch_path, systemd_discoverer=None, disk_discoverer=discover_disk_runs, now=t_now)
    assert exported["archive_mode"] == "complete" and exported["run_count"] == 2
    assert verify_gen1_archive(arch_path, roots=[str(g1_root)], compare_live=True)["cutover_ready"] is True

    # 1. Complete archive serves all 31 reports + detail cap=30 with 0 live scans even when raw dir is absent
    r1_id = next(r["run_id"] for r in exported["runs"] if r["name"] == "obscura-r1")
    moved = tmp_path / "g1-moved"
    shutil.move(str(g1_root), str(moved))
    try:
        forbid = lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("live Gen 1 scan forbidden when archive active"))
        store, web_dir = _iso_store(tmp_path / "arch-iso", roots=[str(g1_root)], gen2_roots=[str(tmp_path / "no-g2")], state_dir=tmp_path / "no-st", archive_path=arch_path, now=t_now, disk_discoverer=forbid, systemd_discoverer=forbid)
        with running_board_server(store, web_dir) as (_, url, _):
            _, ov, _ = http_json(url, "/api/overview?window=all")
            st_d, det, _ = http_json(url, f"/api/run?id={r1_id}")
            st_l, logs, _ = http_json(url, f"/api/run/logs?id={r1_id}&source=events&tail=2")
            st_bad, _, _ = http_json(url, f"/api/run/logs?id={r1_id}&source=bad")
            st_r1, rep1, _ = http_json(url, f"/api/run/research?id={r1_id}&file=rep-01.md")
            st_r31, rep31, _ = http_json(url, f"/api/run/research?id={r1_id}&file=rep-31.md")
            st_r404, _, _ = http_json(url, f"/api/run/research?id={r1_id}&file=nope.md")
            st_tr, _, _ = http_json(url, f"/api/run/research?id={r1_id}&file=../../etc/passwd")
            _, exp_d, _ = http_json(url, f"/api/experiments/detail?line=kaggle&target=obscura&run_id={r1_id}")
        assert ov["gen1_archive"]["status"] == "complete" and ov["gen1_archive"]["live_scan_compat"] is False
        assert (st_d, st_l, st_bad, st_r1, st_r31, st_r404, st_tr) == (200, 200, 400, 200, 200, 404, 400)
        assert det["run"]["run_id"] == r1_id and len(det["research_reports"]) == 30
        assert len(logs["lines"]) == 2 and "Body 01." in rep1["content"] and "Body 31." in rep31["content"]
        assert any(e["stage"] == "acceptance" and e.get("score") == 1.04 for e in exp_d["events"])
    finally:
        shutil.move(str(moved), str(g1_root))

    # 2. Missing, invalid JSON, and malformed-entry/count-mismatch JSON warn and fall back without silent run loss
    bad_entry_arch = tmp_path / "bad-entry.json"
    _wjson(bad_entry_arch, {"schema": SCHEMA_VERSION, "run_count": 2, "runs": [exported["runs"][0], None]})
    mismatch_arch = tmp_path / "mismatch.json"
    _wjson(mismatch_arch, {"schema": SCHEMA_VERSION, "run_count": 2, "runs": [exported["runs"][0]], "discovered": exported["discovered"]})
    assert open_gen1_archive(mismatch_arch).status == "corrupt" and open_gen1_archive(mismatch_arch).error == "run_count_mismatch"
    for label, path_arg, expected_status in (
        ("miss", tmp_path / "absent.json", "missing"),
        ("bad", tmp_path / "bad.json", "corrupt"),
        ("bad-entry", bad_entry_arch, "corrupt"),
    ):
        if label == "bad":
            path_arg.write_text("{broken", encoding="utf-8")
        scans = [0]
        s, _ = _iso_store(tmp_path / label, roots=[str(g1_root)], gen2_roots=[str(tmp_path / "no-g2")], state_dir=tmp_path / "no-st", archive_path=path_arg, now=t_now, disk_discoverer=lambda r: (scans.__setitem__(0, scans[0] + 1), discover_disk_runs(r))[1])
        ov1, _ = s.get_overview("all"), s.get_compare("all")
        assert ov1["gen1_archive"]["status"] == expected_status and ov1["gen1_archive"]["warnings"]
        assert len(ov1["runs"]) == 2 and scans[0] == 1  # compat scan TTL-cached across requests

    # 3. Missing report in incomplete bundle fails verify and falls back to raw dir; corrupt bundle falls back with warning
    r1_bundle = arch_path.parent / exported["details_dir"] / exported["detail_index"][r1_id]["file"]
    bdoc = json.loads(r1_bundle.read_text(encoding="utf-8"))
    bdoc["research_reports_content"].pop("rep-01.md")
    bdoc.pop("research_reports_complete", None)
    _wjson(r1_bundle, bdoc)
    v_rep = verify_gen1_archive(arch_path, roots=[str(g1_root)], compare_live=True)
    assert v_rep["ok"] is False and v_rep["cutover_ready"] is False and "rep-01.md" in v_rep["missing_research_reports"][r1_id]
    fb_rep_store, _ = _iso_store(tmp_path / "rep-fb", roots=[str(g1_root)], gen2_roots=[str(tmp_path / "no-g2")], state_dir=tmp_path / "no-st", archive_path=arch_path, now=t_now, disk_discoverer=lambda _r: (_ for _ in ()).throw(AssertionError("index frozen")))
    rep_fb, err_fb = fb_rep_store.get_run_research_report(r1_id, "rep-01.md")
    _, err_abs = fb_rep_store.get_run_research_report(r1_id, "nope.md")
    assert err_fb is None and rep_fb is not None and "Body 01." in rep_fb["content"] and err_abs == "report_not_found"

    r1_bundle.write_text("{corrupt", encoding="utf-8")
    v_bad = verify_gen1_archive(arch_path)
    assert v_bad["ok"] is False and v_bad["corrupt_detail_run_ids"] == [r1_id]
    ps, _ = _iso_store(tmp_path / "part", roots=[str(g1_root)], gen2_roots=[str(tmp_path / "no-g2")], state_dir=tmp_path / "no-st", archive_path=arch_path, now=t_now, disk_discoverer=lambda _r: (_ for _ in ()).throw(AssertionError("index frozen")))
    fb = ps.get_run_detail(r1_id)
    assert fb is not None and fb.get("archive_fallback") is True and fb.get("archive_warning")


def test_item430_cross_gen_alias_rank_parity(tmp_path: Path) -> None:
    """Overview, experiments, and alias detail share one cross-gen dedup rank on reverse-order and tied epochs."""
    t_now = 1800000000.0
    g1, g2, st = tmp_path / "g1", tmp_path / "g2", tmp_path / "st"
    g1.mkdir()
    for rid, g2_ts, g1_ts in (("r-rev", t_now - 200, t_now - 10), ("r-tie", t_now - 50, t_now - 50)):
        rdir = g2 / rid
        _wjson(rdir / "RUN_MANIFEST.json", {"schema": "gen2-manifest-v1", "run_id": rid, "competition": "name-that-llm", "task": "kaggle", "created_at": g2_ts - 10})
        _wjson(rdir / "LIVE_STATUS.json", {"schema": "gen2-thin-live-v1", "run_id": rid, "phase": "research", "updated_at": g2_ts})
        _wjson(st / rid / "RUN.json", {"run_id": rid, "run_path": str(rdir), "phase": "research", "box_stopped": False})
    arch = tmp_path / "arch.json"
    _wjson(
        arch,
        {
            "schema": SCHEMA_VERSION,
            "run_count": 2,
            "runs": [
                {"run_id": "r-rev", "competition": "ntl", "effective_status": "completed", "last_activity_epoch": t_now - 10},
                {"run_id": "r-tie", "competition": "ntl", "effective_status": "completed", "last_activity_epoch": t_now - 50},
            ],
        },
    )
    store, web_dir = _iso_store(tmp_path / "iso", roots=[str(g1)], gen2_roots=[str(g2)], state_dir=st, archive_path=arch, now=t_now, disk_discoverer=lambda _r: [])
    with running_board_server(store, web_dir) as (_, url, _):
        _, ov, _ = http_json(url, "/api/overview?window=all")
        _, exp, _ = http_json(url, "/api/experiments?line=kaggle&limit=100")
        st_rev, det_rev, _ = http_json(url, "/api/experiments/detail?line=kaggle&target=name-that-llm&run_id=r-rev")
        st_tie, det_tie, _ = http_json(url, "/api/experiments/detail?line=kaggle&target=ntl&run_id=r-tie")
    exp_map = {r["run_id"]: (r["status"], r["source"]) for r in exp["items"]}
    assert ov["summary"]["kaggle_running_count"] == ov["benchmarks"]["name-that-llm"]["active_count"] == 1
    assert sum(1 for r in exp["items"] if r["status"] == "running") == 1
    assert exp_map["r-rev"] == ("completed", "第一代归档") and exp_map["r-tie"] == ("running", "运行清单")
    assert all(t["count"] > 0 for t in exp["targets"] if t["line"] == "kaggle")
    assert st_rev == 200 and det_rev["run"]["status"] == "completed" and st_tie == 200 and det_tie["run"]["status"] == "running"
