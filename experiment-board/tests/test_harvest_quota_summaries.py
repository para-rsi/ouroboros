"""Harvest staging/TCB/late-writeback, Phanthy quota/routing, AI summaries, and benchmarks tests."""

from __future__ import annotations

import json
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any, Dict

import pytest

from board.benchmarks import (
    BenchmarkStore,
    aggregate_kaggle_competition_activity,
    canonical_comp_slug,
    compute_medal_ranks,
    compute_unified_running_summary,
    evaluate_final_selection_status,
)
from board.harvest import (
    MainAccountPromotionError,
    HarvestSubmitManager,
    bridge_item_id_for_job,
    project_bridge_item,
    stage_harvest_artifact,
    sync_late_public_scores,
    validate_main_account_promotion,
)
from board.quota import (
    PhanthyQuotaService,
    allowed_route_modes,
    canonical_model_id,
    default_reserve_for_window,
    export_pool_routing_catalog,
    reject_agy_identifier,
    resolve_route_legs,
)
from board.summaries import (
    RunSummaryStore,
    SummaryStore,
    build_run_evidence_digest,
    compute_run_evidence_signature,
    filter_active_open_helps,
    normalize_chat_endpoint,
    parse_llm_json_object,
)


def _write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def test_harvest_staging_zipslip_and_type_c_submission_resolution(tmp_path: Path) -> None:
    # 1. Direct CSV file staging
    csv_f = tmp_path / "submission.csv"
    csv_f.write_text("id,target\n1,0.5\n", encoding="utf-8")
    res = stage_harvest_artifact(csv_f, is_kernels_only=False, staging_dir=tmp_path / "stage_csv")
    assert Path(res["submission_csv"]).is_file() and res["mode"] == "direct_file"

    # 2. ZipSlip traversal MUST be rejected on both Type C and direct-zip extraction
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../escape.txt", "boom")
    with pytest.raises(ValueError, match="Unsafe zip member path"):
        stage_harvest_artifact(evil_zip, is_kernels_only=True, staging_dir=tmp_path / "stage_evil")
    evil_csv_zip = tmp_path / "evil_csv.zip"
    with zipfile.ZipFile(evil_csv_zip, "w") as zf:
        zf.writestr("../../submission.csv", "id,y\n1,0\n")
    with pytest.raises(ValueError, match="Unsafe zip member path"):
        stage_harvest_artifact(evil_csv_zip, is_kernels_only=False, staging_dir=tmp_path / "stage_evil2")

    # 3. Valid zip resolves preferred_sub_name
    good_zip = tmp_path / "cand.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("pred_custom.parquet", b"PAR1dummy")
    res_z = stage_harvest_artifact(
        good_zip,
        is_kernels_only=False,
        staging_dir=tmp_path / "stage_good",
        preferred_sub_name="pred_custom.parquet",
    )
    assert Path(res_z["submission_csv"]).name == "pred_custom.parquet"


def test_harvest_main_account_promotion_tcb_guard(tmp_path: Path) -> None:
    tree = tmp_path / "TREE.md"
    tree.write_text("# Tree\n- cand-bad [DISCREDITED] leaky\n- cand-ok clean\n", encoding="utf-8")
    base_cand = {
        "candidate_id": "cand-ok",
        "artifact_fingerprint": "aaa111",
        "public_score": 0.92,
        "status": "complete",
        "account": "testacct1",
        "code_sha256": "code1",
    }
    scored_ok = {
        "candidate_id": "cand-ok",
        "artifact_fingerprint": "aaa111",
        "public_score": 0.92,
        "status": "complete",
        "account": "testacct1",
        "code_sha256": "code1",
    }
    # Valid promotion passes
    out = validate_main_account_promotion(
        base_cand,
        target_account="zhitaoz",
        baseline_score=0.85,
        direction="max",
        scored_record=scored_ok,
        tree_path=tree,
    )
    assert out["allowed"] is True

    # Non-main target account in calibration_mode bypasses promotion gate
    out_test = validate_main_account_promotion(
        base_cand, target_account="testacct1", calibration_mode=True
    )
    assert out_test["allowed"] is True

    # Pending / unscored rejected
    with pytest.raises(MainAccountPromotionError):
        validate_main_account_promotion(
            {**base_cand, "status": "pending_verify"},
            target_account="zhitaoz",
            baseline_score=0.85,
            direction="max",
            scored_record=scored_ok,
        )

    # Discredited in TREE.md rejected
    with pytest.raises(MainAccountPromotionError):
        validate_main_account_promotion(
            {**base_cand, "candidate_id": "cand-bad"},
            target_account="zhitaoz",
            baseline_score=0.85,
            direction="max",
            scored_record={**scored_ok, "candidate_id": "cand-bad"},
            tree_path=tree,
        )

    # Does not beat baseline rejected
    with pytest.raises(MainAccountPromotionError):
        validate_main_account_promotion(
            {**base_cand, "public_score": 0.80},
            target_account="zhitaoz",
            baseline_score=0.85,
            direction="max",
            scored_record={**scored_ok, "public_score": 0.80},
        )

    # Hash / identity mismatch rejected
    with pytest.raises(MainAccountPromotionError):
        validate_main_account_promotion(
            {**base_cand, "artifact_fingerprint": "tampered"},
            target_account="zhitaoz",
            baseline_score=0.85,
            direction="max",
            scored_record=scored_ok,
        )


def test_harvest_late_writeback_and_bridge_manager(tmp_path: Path) -> None:
    mid_path = tmp_path / "control" / "MID_LEDGER.json"
    _write_json(
        mid_path,
        {
            "competition": "enveda",
            "max_mid": 5,
            "items": [
                {"submission_ref": "sub-77", "candidate": "c1", "phase": "submitted", "public_score": None}
            ],
        },
    )
    tree = tmp_path / "TREE.md"
    tree.write_text("# Tree\n", encoding="utf-8")
    sync = sync_late_public_scores(
        [{"submission_ref": "sub-77", "status": "complete", "public_score": 0.912, "account": "testacct1"}],
        mid_ledger_path=mid_path,
        tree_path=tree,
        baseline_score=0.85,
        direction="max",
    )
    assert sync["mid_ledger_updated"] == 1 and sync["tree_updated"] == 1
    mid_after = json.loads(mid_path.read_text(encoding="utf-8"))
    assert mid_after["items"][0]["public_score"] == 0.912
    assert "Late Public LB Writebacks" in tree.read_text(encoding="utf-8")

    # Bridge projection & HarvestSubmitManager job lifecycle
    assert bridge_item_id_for_job("job-1") == "job-1"
    proj = project_bridge_item({"item_id": "job-1", "phase": "scored", "public_score": 0.88})
    assert proj["phase"] == "scored" and proj["public_score"] == 0.88

    mgr = HarvestSubmitManager(
        jobs_path=tmp_path / "hjobs.json",
        staging_root=tmp_path / "staging",
        start_background=False,
        worker_runner=lambda *a, **k: {"ok": True, "status": "submitted", "submission_ref": "ref-1"},
    )
    assert mgr.list_jobs() == []


def test_phanthy_quota_pacing_cache_and_pool_routing(tmp_path: Path) -> None:
    # AGY permanently banned
    with pytest.raises(ValueError, match="agy_forbidden_in_gen2"):
        reject_agy_identifier("myagy-test")
    with pytest.raises(ValueError, match="agy_forbidden_in_gen2"):
        reject_agy_identifier("antigravity-pro")
    assert reject_agy_identifier("gpt-6.3-astra") is None
    assert canonical_model_id("pr-o-6.2-sol") == "gpt-6.2-sol"

    assert "personal_then_rsi" in allowed_route_modes("subagent", "gpt-6.2-sol")
    legs = resolve_route_legs("subagent", "gpt-6.2-sol", "personal_then_rsi")
    assert [leg["pool"] for leg in legs] == ["personal", "rsi_api"]
    assert default_reserve_for_window("monthly") == 150000
    assert default_reserve_for_window("daily") == 8000
    cat = export_pool_routing_catalog(window_kind="monthly")
    assert cat["default_reserve_credits"] == 150000 and cat["active_window_kind"] == "monthly"

    # Quota caching + force refresh + pacing
    calls = {"n": 0}
    now = [1000.0]

    def probe() -> Dict[str, Any]:
        calls["n"] += 1
        return {
            "cloud_desktop": {"remaining": 200000, "limit": 500000},
            "non_cloud": {"remaining": 50000, "limit": 100000},
            "resets_at": "2026-12-31T00:00:00Z",
        }

    svc = PhanthyQuotaService(
        ttl_sec=60.0,
        probe_fn=probe,
        clock=lambda: now[0],
        pacing_state_path=tmp_path / "pacing.json",
    )
    q1 = svc.get_snapshot()
    q2 = svc.get_snapshot()
    assert q1["available"] is True and q1["total_remaining_credits"] == 250000 and calls["n"] == 1
    assert q2["total_remaining_credits"] == 250000 and calls["n"] == 1
    q3 = svc.get_snapshot(force_refresh=True)
    assert calls["n"] == 2 and q3["available"] is True


def test_summaries_and_run_ai_summary_anti_stalled_evidence(tmp_path: Path) -> None:
    assert normalize_chat_endpoint("http://172.28.4.3:4000") == "http://172.28.4.3:4000/v1/chat/completions"
    parsed = parse_llm_json_object('<think>hmm</think>\n```json\n{"headline": "OK"}\n```')
    assert parsed == {"headline": "OK"}

    # filter_active_open_helps drops expired & closed entries
    helps = filter_active_open_helps(
        [
            {"id": "h1", "phase": "open", "question": "live?", "expires": 2000.0},
            {"id": "h2", "phase": "open", "question": "old?", "expires": 900.0},
            {"id": "h3", "phase": "closed", "question": "done"},
        ],
        now=1500.0,
    )
    assert [h["id"] for h in helps] == ["h1"]

    # Active process & active work logs included in digest to prevent false stall verdict
    rdir = tmp_path / "gen2-active-1"
    _write_json(rdir / "LIVE_STATUS.json", {"phase": "research", "updated_at": 1500.0, "container_name": "gen2_c1"})
    (rdir / "work").mkdir(parents=True, exist_ok=True)
    log_f = rdir / "work" / "train.log"
    log_f.write_text("epoch 3/10 loss=0.14\n", encoding="utf-8")

    sig1 = compute_run_evidence_signature(rdir, now=1500.0)
    # Volatile field updated_at changing MUST NOT change signature
    _write_json(rdir / "LIVE_STATUS.json", {"phase": "research", "updated_at": 1555.0, "container_name": "gen2_c1"})
    sig2 = compute_run_evidence_signature(rdir, now=1555.0)
    assert sig1 == sig2

    fake_ps = lambda *a, **k: subprocess.CompletedProcess(
        a[0], 0, stdout="123 98.5 12.0 05:10 python train.py --api-key=secret123\n", stderr=""
    )
    ev = build_run_evidence_digest(
        rdir, run_id="gen2-active-1", now=time.time(), proc_runner=fake_ps
    )
    assert len(ev["active_processes"]) == 1
    assert "secret123" not in ev["active_processes"][0]["cmd"]
    assert len(ev["active_work_logs"]) == 1

    # RunSummaryStore generation, caching, and overview digest
    key_f = tmp_path / "phanthy.key"
    key_f.write_text("fake-key\n", encoding="utf-8")
    calls = {"n": 0}

    def fake_transport(ep, key, model, sys_p, usr_p, timeout=25.0):
        calls["n"] += 1
        if "总控战情分析师" in sys_p:
            return json.dumps(
                {
                    "digest": "1 路实验正常训练中",
                    "runs": [{"run_id": "gen2-active-1", "one_liner": "训练正常", "health": "healthy"}],
                }
            ), None
        return json.dumps(
            {
                "headline": "训练正常推进",
                "status_verdict": "正常",
                "health": "healthy",
                "what_it_is_doing": "正在执行 10 epoch 训练",
                "recent_progress": ["epoch 3 loss=0.14"],
                "risks_or_blockers": [],
                "next_likely_action": "完成评测",
            }
        ), None

    rs = RunSummaryStore(
        cache_path=tmp_path / "run_sum.json",
        primary_env_path=tmp_path / "no.env",
        phanthy_api_key_path=key_f,
        transport=fake_transport,
        clock=lambda: 1500.0,
    )
    d1, e1, s1 = rs.generate_run_summary("gen2-active-1", rdir)
    assert s1 == 200 and e1 is None and d1["cached"] is False and d1["summary"]["health"] == "healthy"
    d2, e2, s2 = rs.generate_run_summary("gen2-active-1", rdir)
    assert s2 == 200 and d2["cached"] is True and calls["n"] == 1
    ov_d, ov_e, ov_s = rs.generate_overview_running_summary([({"run_id": "gen2-active-1"}, rdir)])
    assert ov_s == 200 and ov_e is None and ov_d["active_count"] == 1

    # Timeout maps to 504
    rs_to = RunSummaryStore(
        primary_env_path=tmp_path / "no.env",
        phanthy_api_key_path=key_f,
        transport=lambda *a, **k: (None, "timeout"),
    )
    assert rs_to.generate_run_summary("gen2-active-1", rdir)[2] == 504

    # SummaryStore competition summary
    ss = SummaryStore(
        enable_auto=False,
        primary_fn=lambda _p: {
            "status_tag": "冲刺中",
            "strategy": "双模态融合",
            "blocker": "无",
            "next_step": "验证提交",
            "engine": "phanthy",
            "model": "deepseek-v4",
        },
        clock=lambda: 1500.0,
    )
    standings = [{"competition": "enveda", "group": "board", "active_count": 1}]
    snap_s, meta_s = ss.get_snapshot(standings, [], {})
    assert "enveda" in snap_s and meta_s["board_total_count"] == 1


def test_benchmarks_medals_final_selection_and_unified_running(tmp_path: Path) -> None:
    assert canonical_comp_slug("climx_main_track") in ("climx-main-track", "climx_main_track")
    gold, silver, bronze = compute_medal_ranks(1000)
    assert gold == 12 and silver == 50 and bronze == 100

    # Final selection urgency levels: within 24h & needs_confirmation
    fs_crit = evaluate_final_selection_status(
        "enveda",
        deadline_str="2026-12-15T20:00:00Z",
        now=1797350400.0,  # ~4h before 2026-12-15T20:00:00Z
        has_submissions=True,
        observed_accounts=["zhitaoz"],
    )
    assert fs_crit["within_24h"] is True and fs_crit["needs_confirmation"] is True

    # Unified running summary avoids double counting & excludes crashed
    g1 = [{"run_id": "g1-1", "competition": "enveda", "effective_status": "running"}]
    g2 = [
        {"run_id": "g2-1", "competition": "enveda", "line": "kaggle", "effective_status": "running"},
        {"run_id": "g2-2", "competition": "enveda", "line": "kaggle", "effective_status": "crashed"},
        {"run_id": "g2-d1", "competition": "ppt322", "line": "darvin", "effective_status": "running"},
    ]
    act = aggregate_kaggle_competition_activity(g1, g2)
    env_slug = canonical_comp_slug("enveda")
    assert act[env_slug]["active_count"] == 2
    rs = compute_unified_running_summary(g1, g2, kaggle_activity=act)
    assert rs["total_running_count"] == 3 and rs["kaggle_running_count"] == 2

    # BenchmarkStore builds standings without live network
    bs = BenchmarkStore(
        portfolio_dir=tmp_path / "port",
        egguo_registry_path=tmp_path / "no_egguo.json",
        cache_path=tmp_path / "cache.json",
        history_path=tmp_path / "hist.jsonl",
        enable_live_kaggle=False,
        clock=lambda: 1500.0,
    )
    bms, standings, _meta = bs.build_benchmarks(g1, frozenset({"running"}), gen2_runs=g2)
    cgroups = bs.build_curated_groups(bms, g1)
    assert isinstance(bms, dict) and isinstance(standings, list) and len(cgroups) >= 1
