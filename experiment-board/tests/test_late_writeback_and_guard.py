"""Tests for late Kaggle public LB writeback and primary-account promotion TCB guard."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from board.benchmarks import BenchmarkStore
from board.harvest import HarvestSubmitManager, MainAccountPromotionError, validate_main_account_promotion
from board.harvest_worker import _step_job
from board.late_writeback import sync_late_public_scores


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_ntl_late_regression_writeback_idempotent_and_blocks_repromotion(tmp_path: Path) -> None:
    mid_path = tmp_path / "MID_LEDGER.json"
    jobs_path = tmp_path / "harvest_jobs.json"
    tree_path = tmp_path / "TREE.md"

    mid_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "competition": "name-that-llm",
                "quota": {"daily_limit": 20},
                "items": {
                    "t10::t10-5": {
                        "key": "t10::t10-5",
                        "candidate_record_id": "t10-semantic-prompt-links:5",
                        "phase": "score_wait",
                        "status": "pending",
                        "kaggle_owner": "zhitaoz",
                        "kernel": "zhitaoz/hv-name-that-llm-ff8732e1-mid-infer",
                        "kernel_version": 2,
                        "submission_ref": None,
                        "public_score": None,
                        "unrelated_field": "keep-me",
                    }
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    jobs_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "jobs": {
                    "hv-1796146785-a546d1": {
                        "job_id": "hv-1796146785-a546d1",
                        "competition": "name-that-llm",
                        "candidate_id": "t10-semantic-prompt-links:5",
                        "tier": "pending_verify",
                        "phase": "failed",
                        "kaggle_owner": "zhitaoz",
                        "kernel": "zhitaoz/hv-name-that-llm-ff8732e1-mid-infer",
                        "kernel_version": 2,
                        "submission_ref": None,
                        "public_score": None,
                        "submission_status": None,
                        "keep_meta": "untouched",
                    }
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    tree_path.write_text("# Name That LLM\n\nExisting notes.\n", encoding="utf-8")

    receipts = [
        {
            "competition": "name-that-llm",
            "account": "zhitaoz",
            "kernel": "zhitaoz/hv-name-that-llm-ff8732e1-mid-infer",
            "kernel_version": 2,
            "submission_ref": "59246900",
            "public_score": 0.683,
            "date": "2026-12-02",
        }
    ]

    r1 = sync_late_public_scores(
        receipts,
        mid_ledger_path=mid_path,
        harvest_jobs_path=jobs_path,
        tree_path=tree_path,
        baseline_score=0.720,
        direction="max",
    )
    assert r1 == {
        "mid_ledger_updated": 1,
        "harvest_jobs_updated": 1,
        "tree_updated": 1,
        "discredited_refs": ["59246900"],
        "gain_refs": [],
    }

    mid_doc = json.loads(mid_path.read_text(encoding="utf-8"))
    mid_it = mid_doc["items"]["t10::t10-5"]
    assert mid_it["status"] == "scored"
    assert mid_it["phase"] == "scored"
    assert mid_it["public_score"] == pytest.approx(0.683)
    assert mid_it["submission_ref"] == "59246900"
    assert mid_it["scored_at"]
    assert mid_it["unrelated_field"] == "keep-me"
    assert mid_doc["quota"] == {"daily_limit": 20}

    jobs_doc = json.loads(jobs_path.read_text(encoding="utf-8"))
    hv = jobs_doc["jobs"]["hv-1796146785-a546d1"]
    assert hv["phase"] == "scored"
    assert hv["submission_ref"] == "59246900"
    assert hv["public_score"] == pytest.approx(0.683)
    assert hv["submission_status"] == "complete"
    assert hv["verdict"] == "discredited"
    assert hv["discredited"] is True
    assert hv["keep_meta"] == "untouched"

    tree_txt = tree_path.read_text(encoding="utf-8")
    assert "## Late Public LB Writebacks" in tree_txt
    assert "ref `59246900`" in tree_txt
    assert "t10-semantic-prompt-links:5" in tree_txt
    assert "zhitaoz/hv-name-that-llm-ff8732e1-mid-infer@v2" in tree_txt
    assert "delta=-0.037" in tree_txt
    assert "[DISCREDITED]" in tree_txt

    # Second run must be strictly idempotent (zero updates, zero duplicate TREE lines)
    mid_before = mid_path.read_text(encoding="utf-8")
    jobs_before = jobs_path.read_text(encoding="utf-8")
    r2 = sync_late_public_scores(
        receipts,
        mid_ledger_path=mid_path,
        harvest_jobs_path=jobs_path,
        tree_path=tree_path,
        baseline_score=0.720,
        direction="max",
    )
    assert r2["mid_ledger_updated"] == 0
    assert r2["harvest_jobs_updated"] == 0
    assert r2["tree_updated"] == 0
    assert mid_path.read_text(encoding="utf-8") == mid_before
    assert jobs_path.read_text(encoding="utf-8") == jobs_before
    assert tree_path.read_text(encoding="utf-8").count("ref `59246900`") == 1

    # End-to-end closed loop: TREE.md [DISCREDITED] blocks future primary-account promotion
    with pytest.raises(MainAccountPromotionError, match="blocked_discredited_in_tree"):
        validate_main_account_promotion(
            {
                "tier": "confirmed",
                "candidate_id": "t10-semantic-prompt-links:5",
                "public_score": 0.730,
                "primary_public": 0.720,
                "direction": "max",
            },
            target_account="zhitaoz",
            tree_path=tree_path,
        )

    # Distinct candidate with short prefix (e.g. "t1") must NOT false-positive on "t10-semantic-prompt-links:5"
    ok_other = validate_main_account_promotion(
        {
            "tier": "confirmed",
            "candidate_id": "t1",
            "public_score": 0.730,
            "primary_public": 0.720,
            "direction": "max",
        },
        target_account="zhitaoz",
        tree_path=tree_path,
    )
    assert ok_other["allowed"] is True


def test_enveda_r5_late_regressions_writeback_and_idempotency(tmp_path: Path) -> None:
    mid_path = tmp_path / "MID_LEDGER.json"
    jobs_path = tmp_path / "harvest_jobs.json"
    tree_path = tmp_path / "TREE.md"

    mid_path.write_text(
        json.dumps(
            {
                "items": {
                    "v1": {"candidate_record_id": "enveda-r5-v1:1", "phase": "score_wait", "submission_ref": "59274474", "public_score": None},
                    "v2": {"candidate_record_id": "enveda-r5-v2:2", "phase": "score_wait", "submission_ref": "59274747", "public_score": None},
                }
            }
        ),
        encoding="utf-8",
    )
    jobs_path.write_text(
        json.dumps(
            {
                "jobs": {
                    "hv-v1": {"competition": "enveda-CASMI26-molecule-id-mass-spectra", "submission_ref": "59274474", "phase": "score_wait", "public_score": None},
                    "hv-v2": {"competition": "enveda-CASMI26-molecule-id-mass-spectra", "submission_ref": "59274747", "phase": "score_wait", "public_score": None},
                }
            }
        ),
        encoding="utf-8",
    )

    receipts = [
        {"competition": "enveda-CASMI26-molecule-id-mass-spectra", "submission_ref": "59274474", "public_score": 0.485, "kernel": "aodiwang/env-v1", "kernel_version": 1, "date": "2026-12-03"},
        {"competition": "enveda-CASMI26-molecule-id-mass-spectra", "submission_ref": "59274747", "public_score": 0.485, "kernel": "aodiwang/env-v2", "kernel_version": 1, "date": "2026-12-03"},
    ]
    res = sync_late_public_scores(
        receipts,
        mid_ledger_path=mid_path,
        harvest_jobs_path=jobs_path,
        tree_path=tree_path,
        baseline_score=0.509,
        direction="max",
    )
    assert res["mid_ledger_updated"] == 2
    assert res["harvest_jobs_updated"] == 2
    assert res["tree_updated"] == 2
    assert res["discredited_refs"] == ["59274474", "59274747"]

    tree_txt = tree_path.read_text(encoding="utf-8")
    assert tree_txt.count("[DISCREDITED]") == 2
    assert "delta=-0.024" in tree_txt

    again = sync_late_public_scores(
        receipts,
        mid_ledger_path=mid_path,
        harvest_jobs_path=jobs_path,
        tree_path=tree_path,
        baseline_score=0.509,
        direction="max",
    )
    assert again["mid_ledger_updated"] == 0
    assert again["harvest_jobs_updated"] == 0
    assert again["tree_updated"] == 0


def test_smart_buildings_min_metric_late_gain_not_discredited(tmp_path: Path) -> None:
    mid_path = tmp_path / "MID_LEDGER.json"
    jobs_path = tmp_path / "harvest_jobs.json"
    tree_path = tmp_path / "TREE.md"

    mid_path.write_text(
        json.dumps(
            {
                "items": {
                    "sb": {
                        "candidate_record_id": "t5-occupied-cost:5",
                        "phase": "score_wait",
                        "submission_ref": "59243265",
                        "public_score": None,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    jobs_path.write_text(
        json.dumps(
            {
                "jobs": {
                    "hv-sb": {
                        "job_id": "hv-sb",
                        "competition": "neurips-2026-smart-buildings",
                        "candidate_id": "t5-occupied-cost:5",
                        "phase": "score_wait",
                        "kernel": "zhitaoz/hv-neurips-2026-5a81da3a-mid-infer",
                        "kernel_version": 1,
                        "submission_ref": "59243265",
                        "public_score": None,
                        "submission_status": "PENDING",
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    mgr = HarvestSubmitManager(jobs_path=jobs_path, staging_root=tmp_path / "staging", start_background=False)
    res = mgr.reconcile_late_scores(
        [
            {
                "competition": "neurips-2026-smart-buildings",
                "submission_ref": "59243265",
                "public_score": 0.00975,
                "kernel": "zhitaoz/hv-neurips-2026-5a81da3a-mid-infer",
                "kernel_version": 1,
                "date": "2026-12-02",
            }
        ],
        mid_ledger_path=mid_path,
        tree_path=tree_path,
        baseline_score=0.01018,
        direction="min",
    )
    assert res["mid_ledger_updated"] == 1
    assert res["harvest_jobs_updated"] == 1
    assert res["tree_updated"] == 1
    assert res["discredited_refs"] == []
    assert res["gain_refs"] == ["59243265"]

    job = mgr.get_job("hv-sb")
    assert job is not None
    assert job["phase"] == "scored"
    assert job["public_score"] == pytest.approx(0.00975)
    assert job["submission_status"] == "complete"

    tree_txt = tree_path.read_text(encoding="utf-8")
    assert "[CONFIRMED_GAIN]" in tree_txt
    assert "[DISCREDITED]" not in tree_txt
    assert "delta=-0.00043" in tree_txt


def test_main_account_guard_blocks_all_forbidden_and_allows_verified_or_pool(tmp_path: Path) -> None:
    artifact = tmp_path / "sub.csv"
    artifact.write_text("id,y\n1,0.5\n", encoding="utf-8")
    fp = _sha256(artifact)

    # 1. Forbidden statuses/tiers targeting primary zhitaoz
    for bad in (
        {"tier": "pending_verify", "public_score": 0.75, "primary_public": 0.72},
        {"tier": "confirmed", "calibration_status": "CALIBRATE_FIRST", "public_score": 0.75, "primary_public": 0.72},
        {"tier": "confirmed", "status": "[DISCREDITED]", "public_score": 0.75, "primary_public": 0.72},
        {"tier": "confirmed", "discredited": True, "public_score": 0.75, "primary_public": 0.72},
    ):
        with pytest.raises(MainAccountPromotionError):
            validate_main_account_promotion(bad, target_account="zhitaoz", primary_account="zhitaoz")

    # 2. Missing numeric public_score or failing to strictly beat baseline
    for bad_score in (None, "", "N/A", float("nan"), True, 0.720, 0.683):
        with pytest.raises(MainAccountPromotionError):
            validate_main_account_promotion(
                {"tier": "confirmed", "public_score": bad_score, "primary_public": 0.720, "direction": "max"},
                target_account="zhitaoz",
            )
    with pytest.raises(MainAccountPromotionError):
        validate_main_account_promotion(
            {"tier": "confirmed", "public_score": 0.01018, "primary_public": 0.01018, "direction": "min"},
            target_account="zhitaoz",
        )

    # 3. Identity mismatch (kernel_version, artifact_fingerprint, submission_ref) + authoritative scored_record score
    scored = {"public_score": 0.735, "kernel_version": 1, "artifact_fingerprint": fp, "submission_ref": "59043668"}
    with pytest.raises(MainAccountPromotionError, match="blocked_not_beating_baseline"):
        validate_main_account_promotion(
            {"tier": "confirmed", "public_score": 0.750, "primary_public": 0.720, "direction": "max"},
            target_account="zhitaoz",
            scored_record={"public_score": 0.683},
        )
    for field, wrong in (("kernel_version", 2), ("artifact_fingerprint", "deadbeef"), ("submission_ref", "59246900")):
        cand = {
            "tier": "confirmed",
            "public_score": 0.735,
            "primary_public": 0.720,
            "kernel_version": 1,
            "artifact_fingerprint": fp,
            "submission_ref": "59043668",
            field: wrong,
        }
        with pytest.raises(MainAccountPromotionError, match="blocked_identity_mismatch"):
            validate_main_account_promotion(cand, target_account="zhitaoz", scored_record=scored)

    # 4. Mixed mirror/source change + algorithm/code change blocked (explicit flags & source lists)
    with pytest.raises(MainAccountPromotionError, match="blocked_mixed_source_and_code_change"):
        validate_main_account_promotion(
            {"tier": "confirmed", "public_score": 0.735, "primary_public": 0.720, "code_changed": True, "sources_changed": True},
            target_account="zhitaoz",
        )
    with pytest.raises(MainAccountPromotionError, match="blocked_mixed_source_and_code_change"):
        validate_main_account_promotion(
            {
                "tier": "confirmed",
                "public_score": 0.735,
                "primary_public": 0.720,
                "code_changed": True,
                "dataset_sources": ["jinghengwu/glm-mirror-1"],
                "baseline_dataset_sources": ["jamesliebel/glm-mirror-1"],
            },
            target_account="zhitaoz",
        )

    # 5. Primary account CANNOT bypass via calibration_mode=True
    with pytest.raises(MainAccountPromotionError):
        validate_main_account_promotion(
            {"tier": "pending_verify"},
            target_account="zhitaoz",
            primary_account="zhitaoz",
            calibration_mode=True,
        )

    # 6. Single-dimension change with confirmed matching scored record -> ALLOWED
    ok_algo = validate_main_account_promotion(
        {
            "tier": "confirmed",
            "public_score": 0.735,
            "primary_public": 0.720,
            "kernel_version": 1,
            "artifact_fingerprint": fp,
            "submission_ref": "59043668",
            "code_changed": True,
            "sources_changed": False,
        },
        target_account="zhitaoz",
        scored_record=scored,
    )
    assert ok_algo["allowed"] is True
    assert ok_algo["mode"] == "primary_promotion"

    ok_mirror = validate_main_account_promotion(
        {
            "tier": "confirmed",
            "public_score": 0.735,
            "primary_public": 0.720,
            "code_changed": False,
            "sources_changed": True,
        },
        target_account="zhitaoz",
    )
    assert ok_mirror["allowed"] is True

    # 7. Controlled non-primary pool calibration channel -> ALLOWED
    ok_pool = validate_main_account_promotion(
        {"tier": "pending_verify", "calibration_status": "CALIBRATE_FIRST"},
        target_account="aodiwang",
        primary_account="zhitaoz",
        calibration_mode=True,
    )
    assert ok_pool == {"allowed": True, "mode": "pool_calibration", "target_account": "aodiwang"}


def test_harvest_manager_worker_and_benchmarks_enforce_guard(tmp_path: Path) -> None:
    sub_csv = tmp_path / "sub.csv"
    sub_csv.write_text("id,y\n1,0.5\n", encoding="utf-8")
    fp = _sha256(sub_csv)

    mgr = HarvestSubmitManager(
        jobs_path=tmp_path / "harvest_jobs.json",
        staging_root=tmp_path / "staging",
        start_background=False,
    )
    bms = {
        "name-that-llm": {
            "ended": False,
            "kernels_only": False,
            "direction": "max",
            "primary_public": 0.720,
            "submission_quota": {"remaining_today": 4, "daily_limit": 5},
        }
    }
    hq = {
        "confirmed": [
            {
                "competition": "name-that-llm",
                "run_id": "ntl-r3-confirmed",
                "candidate_id": "t-good:1",
                "artifact_path": str(sub_csv),
                "is_kernels_only": False,
                "public_score": 0.731,
                "primary_public": 0.720,
                "direction": "max",
                "artifact_fingerprint": fp,
                "code_changed": True,
                "sources_changed": False,
            },
            {
                "competition": "name-that-llm",
                "run_id": "ntl-r3-stale-fp",
                "candidate_id": "t-stale:1",
                "artifact_path": str(sub_csv),
                "is_kernels_only": False,
                "public_score": 0.731,
                "primary_public": 0.720,
                "direction": "max",
                "artifact_fingerprint": "0000stale",
            },
        ],
        "pending_verify": [
            {
                "competition": "name-that-llm",
                "run_id": "ntl-r3-pending",
                "candidate_id": "t10:5",
                "artifact_path": str(sub_csv),
                "is_kernels_only": False,
            }
        ],
    }

    # pending_verify blocked on primary zhitaoz
    job, err, code = mgr.enqueue_from_harvest(
        competition="name-that-llm",
        run_id="ntl-r3-pending",
        candidate_id="t10:5",
        harvest_queue=hq,
        benchmarks=bms,
    )
    assert job is None and code == 403 and "blocked_unverified" in (err or "")

    # Stale artifact fingerprint blocked on primary zhitaoz
    job, err, code = mgr.enqueue_from_harvest(
        competition="name-that-llm",
        run_id="ntl-r3-stale-fp",
        candidate_id="t-stale:1",
        harvest_queue=hq,
        benchmarks=bms,
    )
    assert job is None and code == 403 and "blocked_identity_mismatch" in (err or "")

    # Controlled pool calibration allowed for pending_verify on non-primary account
    job_pool, err_pool, code_pool = mgr.enqueue_from_harvest(
        competition="name-that-llm",
        run_id="ntl-r3-pending",
        candidate_id="t10:5",
        harvest_queue=hq,
        benchmarks=bms,
        target_account="aodiwang",
        calibration_mode=True,
    )
    assert code_pool == 202 and err_pool is None and job_pool is not None
    assert job_pool["kaggle_owner"] == "aodiwang"

    # Verified confirmed candidate allowed on primary account (use distinct file to avoid dedup with pool job)
    sub_csv2 = tmp_path / "sub2.csv"
    sub_csv2.write_text("id,y\n1,0.9\n", encoding="utf-8")
    hq["confirmed"][0]["artifact_path"] = str(sub_csv2)
    hq["confirmed"][0]["artifact_fingerprint"] = _sha256(sub_csv2)
    job_ok, err_ok, code_ok = mgr.enqueue_from_harvest(
        competition="name-that-llm",
        run_id="ntl-r3-confirmed",
        candidate_id="t-good:1",
        harvest_queue=hq,
        benchmarks=bms,
    )
    assert code_ok == 202 and err_ok is None and job_ok is not None
    assert job_ok["kaggle_owner"] == "zhitaoz"

    # Direct harvest_worker._step_job also fails closed on pending_verify targeting zhitaoz
    with pytest.raises(MainAccountPromotionError, match="blocked_unverified"):
        _step_job(
            {
                "staging_run_dir": str(tmp_path / "run"),
                "settings": {"competition": "name-that-llm", "kaggle_owner": "zhitaoz", "primary_account": "zhitaoz"},
                "item": {"key": "k", "phase": "submit_pending", "tier": "pending_verify", "kaggle_owner": "zhitaoz"},
            }
        )

    # BenchmarkStore.build_harvest_queue tags main_promotion_eligible vs calibration_only
    store = BenchmarkStore(enable_live_kaggle=False)
    queue = store.build_harvest_queue(
        benchmarks={
            "name-that-llm": {"title": "NTL", "direction": "max", "primary_public": 0.720, "ended": False, "kernels_only": True},
            "obscura": {"title": "Obscura", "direction": "min", "primary_public": 1.04, "ended": False, "kernels_only": False},
        },
        all_runs=[
            {
                "run_id": "r-ntl",
                "name": "ntl-r3",
                "competition": "name-that-llm",
                "metric_mode": "max",
                "best_deliverable_score": 0.748,
                "has_non_baseline_deliverable_gain": True,
                "best_deliverable_candidate_id": "t10:5",
                "best_deliverable_artifact_path": str(sub_csv),
                "is_kernels_only": True,
                "last_activity_epoch": 1000.0,
            },
            {
                "run_id": "r-obs",
                "name": "obs-r2",
                "competition": "obscura",
                "metric_mode": "min",
                "best_public_score": 1.01,
                "best_public_candidate_id": "t2:1",
                "best_public_artifact_path": str(sub_csv2),
                "last_activity_epoch": 1000.0,
            },
        ],
        now=1010.0,
    )
    assert queue["confirmed"][0]["main_promotion_eligible"] is True
    assert queue["confirmed"][0]["public_score"] == pytest.approx(1.01)
    assert queue["pending_verify"][0]["main_promotion_eligible"] is False
    assert queue["pending_verify"][0]["calibration_only"] is True
