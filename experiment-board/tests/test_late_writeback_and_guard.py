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
            "status": "complete",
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
        {"competition": "enveda-CASMI26-molecule-id-mass-spectra", "submission_ref": "59274474", "public_score": 0.485, "status": "complete", "kernel": "aodiwang/env-v1", "kernel_version": 1, "date": "2026-12-03"},
        {"competition": "enveda-CASMI26-molecule-id-mass-spectra", "submission_ref": "59274747", "public_score": 0.485, "status": "complete", "kernel": "aodiwang/env-v2", "kernel_version": 1, "date": "2026-12-03"},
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
                "status": "complete",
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
    scored = {"public_score": 0.735, "status": "complete", "kernel_version": 1, "artifact_fingerprint": fp, "submission_ref": "59043668"}
    with pytest.raises(MainAccountPromotionError, match="blocked_not_beating_baseline"):
        validate_main_account_promotion(
            {"tier": "confirmed", "public_score": 0.750, "primary_public": 0.720, "direction": "max"},
            target_account="zhitaoz",
            scored_record={"public_score": 0.683, "status": "complete", "artifact_fingerprint": fp},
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
                "best_public_submission": {
                    "public_score": 1.01,
                    "candidate_id": "t2:1",
                    "artifact_path": str(sub_csv2),
                    "artifact_fingerprint": _sha256(sub_csv2),
                    "phase": "scored",
                    "submission_status": "complete",
                },
                "last_activity_epoch": 1000.0,
            },
        ],
        now=1010.0,
    )
    assert queue["confirmed"][0]["main_promotion_eligible"] is True
    assert queue["confirmed"][0]["public_score"] == pytest.approx(1.01)
    assert queue["pending_verify"][0]["main_promotion_eligible"] is False
    assert queue["pending_verify"][0]["calibration_only"] is True


def test_p0_1_real_http_pipeline_blocks_run_level_mismatch_tree_and_mixed_bundle(tmp_path: Path) -> None:
    import sys
    import threading
    import types
    import urllib.error
    import urllib.request
    import zipfile

    from board.cache import BoardStateStore
    from board.config import BoardConfig
    from board.server import create_server

    # Create real run layout with startpoint.zip vs mixed-change candidate zip
    run_dir = tmp_path / "roots" / "rsi-competition-20261126" / "name-that-llm-r3" / "run"
    (run_dir / "control").mkdir(parents=True)
    (run_dir / "live").mkdir(parents=True)
    (run_dir / "selected").mkdir(parents=True)
    cand_dir = run_dir / "candidates" / "t10-5"
    cand_dir.mkdir(parents=True)

    start_zip = run_dir / "selected" / "startpoint.zip"
    with zipfile.ZipFile(start_zip, "w") as zf:
        zf.writestr("kernel-metadata.json", json.dumps({"code_file": "infer.py", "dataset_sources": ["jamesliebel/m1"]}))
        zf.writestr("infer.py", "print('v0')\n")

    cand_zip = cand_dir / "semantic_delivery.zip"
    with zipfile.ZipFile(cand_zip, "w") as zf:
        zf.writestr("kernel-metadata.json", json.dumps({"code_file": "infer.py", "dataset_sources": ["jinghengwu/m1"]}))
        zf.writestr("infer.py", "print('v1-new-algo')\n")

    (run_dir / "CONFIG.json").write_text(
        json.dumps(
            {
                "competition": "name-that-llm",
                "profile": "competition",
                "selection": {"metric": "bacc", "mode": "max"},
                "task": {"startpoint": str(start_zip)},
                "mid_submissions": {"enabled": True, "is_kernels_only": True},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "STATE.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "candidates": [
                    {
                        "id": "t10-semantic-prompt-links:5",
                        "task_id": "t10-semantic-prompt-links",
                        "return": {
                            "evaluation": {"results": {"valid": True, "bacc": 0.748}},
                            "delivery_validation": {"valid": True},
                            "candidate": {"delivery_path": str(cand_zip)},
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    # Archived candidate scored 0.721 (not in STATE), while t10:5 itself scored 0.683
    (run_dir / "live" / "MID_FEEDBACK.json").write_text(
        json.dumps(
            {
                "items": [
                    {"task_id": "archived-t0", "candidate": "archived-t0-1", "phase": "scored", "public_score": 0.721, "submission_ref": "59043668", "submission_status": "SubmissionStatus.COMPLETE"},
                    {"task_id": "t10-semantic-prompt-links", "candidate": "t10-semantic-prompt-links-5", "candidate_record_id": "t10-semantic-prompt-links:5", "phase": "scored", "public_score": 0.683, "submission_ref": "59246900", "submission_status": "SubmissionStatus.COMPLETE"},
                ]
            }
        ),
        encoding="utf-8",
    )

    pf_dir = tmp_path / "portfolio"
    pf_dir.mkdir()
    (pf_dir / "KAGGLE_PORTFOLIO_DATA.json").write_text(
        json.dumps({"updated_at": "2026-12-03T10:00:00+08:00", "items": [{"slug": "name-that-llm", "title": "NTL", "order": "降序", "baseline": 0.70, "best_score": 0.720, "top1": 0.825, "rank": 500, "total_teams": 7000}]}),
        encoding="utf-8",
    )
    mem_dir = tmp_path / "memory" / "competitions"
    (mem_dir / "name-that-llm").mkdir(parents=True)
    tree_file = mem_dir / "name-that-llm" / "TREE.md"
    tree_file.write_text("# NTL\n\n### [DISCREDITED]\n- t10-semantic-prompt-links:5\n", encoding="utf-8")

    cfg = BoardConfig(
        host="127.0.0.1",
        port=0,
        roots=[str(tmp_path / "roots")],
        portfolio_dir=pf_dir,
        egguo_registry_path=None,
        benchmark_cache_path=None,
        standings_history_path=None,
        summary_cache_path=None,
        harvest_jobs_path=tmp_path / "harvest_jobs.json",
        harvest_staging_dir=tmp_path / "staging",
        enable_live_kaggle=False,
        operator_token="test-op-tok",
    )
    object.__setattr__(cfg, "competition_memory_dir", mem_dir) if hasattr(cfg, "competition_memory_dir") else None
    store = BoardStateStore(cfg, systemd_discoverer=lambda: [], cockpit_fetcher=lambda *_: None)
    # Attach competition_memory_dir via simple wrapper for test isolation on base 464a55a
    cfg_ns = types.SimpleNamespace(**{k: getattr(cfg, k) for k in cfg.__dataclass_fields__ if k != "competition_memory_dir"}, competition_memory_dir=mem_dir)
    store.config = cfg_ns  # type: ignore[assignment]
    srv = create_server(cfg, store=store)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    try:
        port = srv.server_address[1]
        ov = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/overview?window=all", timeout=5).read())
        assert [c for c in ov["harvest_queue"]["confirmed"] if c["competition"] == "name-that-llm"] == []
        rid = ov["runs"][0]["run_id"]

        # 1) POST /api/harvest/submit on t10:5 -> 403 (pending_verify, never falsely confirmed via archived 0.721!)
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/harvest/submit",
            data=json.dumps({"competition": "name-that-llm", "run_id": rid, "candidate_id": "t10-semantic-prompt-links:5"}).encode(),
            headers={"Content-Type": "application/json", "X-RSI-Operator-Token": "test-op-tok"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req, timeout=5)
        assert exc.value.code == 403

        # 2) Even if t10:5 has 0.735 in MID_FEEDBACK (without bundle_fingerprint, matching host sanitize_feedback)
        #    and control/MID_LEDGER.json carries its real bundle_fingerprint, TREE.md [DISCREDITED] blocks -> 403
        from board.late_writeback import _bundle_fp_and_diff
        real_bfp = _bundle_fp_and_diff(cand_zip)["bundle_fingerprint"]
        (run_dir / "control" / "MID_LEDGER.json").write_text(
            json.dumps({"competition": "name-that-llm", "max_mid": 4, "items": {"k1": {"task_id": "t10-semantic-prompt-links", "candidate": "t10-semantic-prompt-links-5", "candidate_record_id": "t10-semantic-prompt-links:5", "phase": "scored", "public_score": 0.735, "kernel_version": 1, "submission_ref": "59299999", "submission_status": "SubmissionStatus.COMPLETE", "bundle_fingerprint": real_bfp, "kaggle_owner": "aodiwang"}}}),
            encoding="utf-8",
        )
        (run_dir / "live" / "MID_FEEDBACK.json").write_text(
            json.dumps({"items": [{"task_id": "t10-semantic-prompt-links", "candidate": "t10-semantic-prompt-links-5", "candidate_record_id": "t10-semantic-prompt-links:5", "phase": "scored", "public_score": 0.735, "kernel_version": 1, "submission_ref": "59299999", "submission_status": "SubmissionStatus.COMPLETE"}]}),
            encoding="utf-8",
        )
        store._sig_cache.clear()
        with pytest.raises(urllib.error.HTTPError) as exc2:
            urllib.request.urlopen(req, timeout=5)
        assert exc2.value.code == 403
        assert "blocked_discredited_in_tree" in exc2.value.read().decode()

        # 3) Clear TREE.md -> now real bundle diff detects mixed mirror+code change vs startpoint.zip -> 403!
        tree_file.write_text("# NTL\n", encoding="utf-8")
        with pytest.raises(urllib.error.HTTPError) as exc3:
            urllib.request.urlopen(req, timeout=5)
        assert exc3.value.code == 403
        assert "blocked_mixed_source_and_code_change" in exc3.value.read().decode()

        # 4) Single-dimension code change (same dataset_sources as startpoint) + in-place zip code tampering -> 403!
        with zipfile.ZipFile(cand_zip, "w") as zf:
            zf.writestr("kernel-metadata.json", json.dumps({"code_file": "infer.py", "dataset_sources": ["jamesliebel/m1"]}))
            zf.writestr("infer.py", "print('v1-clean-algo')\n")
        clean_bfp = _bundle_fp_and_diff(cand_zip)["bundle_fingerprint"]
        (run_dir / "control" / "MID_LEDGER.json").write_text(
            json.dumps({"competition": "name-that-llm", "max_mid": 4, "items": {"k1": {"task_id": "t10-semantic-prompt-links", "candidate": "t10-semantic-prompt-links-5", "candidate_record_id": "t10-semantic-prompt-links:5", "phase": "scored", "public_score": 0.735, "kernel_version": 1, "submission_ref": "59299999", "submission_status": "SubmissionStatus.COMPLETE", "bundle_fingerprint": clean_bfp, "kaggle_owner": "aodiwang"}}}),
            encoding="utf-8",
        )
        # Mutate zip bytes in-place at same path (same candidate_id, version, ref, sources) -> MUST block 403!
        with zipfile.ZipFile(cand_zip, "w") as zf:
            zf.writestr("kernel-metadata.json", json.dumps({"code_file": "infer.py", "dataset_sources": ["jamesliebel/m1"]}))
            zf.writestr("infer.py", "print('v2-tampered-after-scoring')\n")
        store._sig_cache.clear()
        with pytest.raises(urllib.error.HTTPError) as exc4:
            urllib.request.urlopen(req, timeout=5)
        assert exc4.value.code == 403
        assert "blocked_identity_mismatch" in exc4.value.read().decode()

        # 5) Missing bundle_fingerprint in BOTH MID_FEEDBACK and MID_LEDGER -> NOT confirmed & POST blocked 403!
        (run_dir / "control" / "MID_LEDGER.json").write_text(
            json.dumps({"competition": "name-that-llm", "max_mid": 4, "items": {"k1": {"task_id": "t10-semantic-prompt-links", "candidate": "t10-semantic-prompt-links-5", "candidate_record_id": "t10-semantic-prompt-links:5", "phase": "scored", "public_score": 0.735, "kernel_version": 1, "submission_ref": "59299999", "submission_status": "SubmissionStatus.COMPLETE"}}}),
            encoding="utf-8",
        )
        store._sig_cache.clear()
        with pytest.raises(urllib.error.HTTPError) as exc5:
            urllib.request.urlopen(req, timeout=5)
        assert exc5.value.code == 403

        # 6) Restore intact zip matching control/MID_LEDGER.json bundle_fingerprint -> HTTP 202!
        with zipfile.ZipFile(cand_zip, "w") as zf:
            zf.writestr("kernel-metadata.json", json.dumps({"code_file": "infer.py", "dataset_sources": ["jamesliebel/m1"]}))
            zf.writestr("infer.py", "print('v1-clean-algo')\n")
        (run_dir / "control" / "MID_LEDGER.json").write_text(
            json.dumps({"competition": "name-that-llm", "max_mid": 4, "items": {"k1": {"task_id": "t10-semantic-prompt-links", "candidate": "t10-semantic-prompt-links-5", "candidate_record_id": "t10-semantic-prompt-links:5", "phase": "scored", "public_score": 0.735, "kernel_version": 1, "submission_ref": "59299999", "submission_status": "SubmissionStatus.COMPLETE", "bundle_fingerprint": clean_bfp, "kaggle_owner": "aodiwang"}}}),
            encoding="utf-8",
        )
        store._sig_cache.clear()
        resp = urllib.request.urlopen(req, timeout=5)
        assert resp.status == 202
    finally:
        srv.shutdown()
        srv.server_close()

    # Non-terminal scored_record (pending / error) must be rejected even with candidate public_score
    for bad_rec in (
        {"public_score": None, "submission_status": "pending"},
        {"public_score": 0.735, "submission_status": "error"},
        {"public_score": 0.735, "phase": "score_wait"},
    ):
        with pytest.raises(MainAccountPromotionError, match="blocked_unscored_receipt"):
            validate_main_account_promotion(
                {"tier": "confirmed", "public_score": 0.735, "primary_public": 0.720, "direction": "max"},
                scored_record=bad_rec,
            )


def test_p0_2_worker_binds_real_pool_client_and_never_uses_primary_for_pool_or_spoof(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    calls = []

    class FakeApi:
        CONFIG_NAME_USER = "username"
        def __init__(self, user: str) -> None:
            self._u = user
        def get_config_value(self, _k: str) -> str:
            return self._u
        def competitions_list(self, search=None):
            return [types.SimpleNamespace(ref=search or "name-that-llm", maxDailySubmissions=5, submissionsDisabled=False)]
        def competition_submissions(self, comp, page_size=50, page_token=None, page_number=1):
            return []
        def competition_submit(self, file_name, message, competition, quiet=True):
            calls.append((self._u, "submit_pending", self._u))
            return types.SimpleNamespace(ref="59900001")

    pool_file = tmp_path / "pool.json"
    tok_file = tmp_path / "aodi.tok"
    tok_file.write_text("tok-aodi\n", encoding="utf-8")
    pool_file.write_text(json.dumps({"accounts": [{"name": "wangaodi", "owner": "aodiwang", "token_file": str(tok_file)}]}), encoding="utf-8")

    # Stub only at the external Kaggle SDK / pool client boundary; exercise real harvest_worker + gen2_ops path.
    from board.harvest_worker import _ensure_execution_paths
    from board.config import BUILTIN_KAGGLE_DELIVERY_SRC
    worktree_delivery = str(Path(__file__).resolve().parents[2] / "rsi-system-agent" / "integrations" / "kaggle_delivery")
    _ensure_execution_paths(worktree_delivery, BUILTIN_KAGGLE_DELIVERY_SRC)
    from rsi_ml import baseline_sources as real_bs, kaggle_pool as real_kp

    pool_user_box = {"user": "aodiwang"}
    class FakePool:
        def __init__(self, p: Path) -> None:
            self.accounts = json.loads(p.read_text())["accounts"]
        def get_api(self, _name: str):
            return FakeApi(pool_user_box["user"])

    monkeypatch.setattr(real_bs, "host_kaggle_api", lambda: FakeApi("zhitaoz"))
    monkeypatch.setattr(real_kp, "resolve_pool_path", lambda s: Path(s["account_pool_file"]) if s.get("account_pool_file") else None)
    monkeypatch.setattr(real_kp, "KaggleAccountPool", FakePool)

    # 1) Pool target without configured pool -> MUST fail closed, NEVER call host_kaggle_api (zhitaoz)!
    with pytest.raises(MainAccountPromotionError, match="blocked_pool_account_unavailable"):
        _step_job({
            "staging_run_dir": str(tmp_path / "r1"),
            "settings": {"competition": "name-that-llm", "kaggle_owner": "aodiwang", "calibration_mode": True},
            "item": {"key": "k", "phase": "submit_pending", "tier": "pending_verify", "kaggle_owner": "aodiwang"},
        })
    assert calls == []

    # 2) Spoofed stdin primary_account on zhitaoz -> STILL blocked by trusted BoardConfig primary ("zhitaoz")
    with pytest.raises(MainAccountPromotionError, match="blocked_unverified"):
        _step_job({
            "staging_run_dir": str(tmp_path / "r2"),
            "settings": {"competition": "name-that-llm", "kaggle_owner": "zhitaoz", "primary_account": "fake_other", "calibration_mode": True},
            "item": {"key": "k", "phase": "submit_pending", "tier": "pending_verify", "kaggle_owner": "zhitaoz"},
        })
    assert calls == []

    # 3) Misconfigured pool token that actually authenticates as zhitaoz -> blocked_account_mismatch!
    pool_user_box["user"] = "zhitaoz"
    with pytest.raises(MainAccountPromotionError, match="blocked_account_mismatch"):
        _step_job({
            "staging_run_dir": str(tmp_path / "r3"),
            "settings": {"competition": "name-that-llm", "kaggle_owner": "aodiwang", "account_pool_file": str(pool_file), "calibration_mode": True},
            "item": {"key": "k", "phase": "submit_pending", "tier": "pending_verify", "kaggle_owner": "aodiwang"},
        })
    assert calls == []

    # 3b) Even with a valid confirmed NTL receipt, pool alias "wangaodi" MUST fail closed if SDK authenticates as zhitaoz or ""!
    confirmed_promo = {
        "tier": "confirmed",
        "public_score": 0.735,
        "primary_public": 0.720,
        "direction": "max",
        "kernel_version": 1,
        "submission_ref": "59299999",
        "artifact_fingerprint": "abc123",
        "scored_record": {"public_score": 0.735, "phase": "scored", "submission_status": "complete", "kernel_version": 1, "submission_ref": "59299999", "artifact_fingerprint": "abc123"},
    }
    for bad_user in ("zhitaoz", ""):
        pool_user_box["user"] = bad_user
        with pytest.raises(MainAccountPromotionError, match="blocked_account_mismatch"):
            _step_job({
                "staging_run_dir": str(tmp_path / "r3b"),
                "settings": {"competition": "name-that-llm", "kaggle_owner": "wangaodi", "account_pool_file": str(pool_file)},
                "item": {"key": "k", "phase": "submit_pending", "kaggle_owner": "wangaodi"},
                "promotion_meta": confirmed_promo,
            })
    assert calls == []

    # 4) Properly authenticated pool client (aodiwang) with calibration_mode=True -> allowed on aodiwang!
    sub_csv = tmp_path / "submission.csv"
    sub_csv.write_text("id,y\n1,0.5\n", encoding="utf-8")
    acct_state = tmp_path / "_kaggle-accounts"
    pool_user_box["user"] = "aodiwang"
    res = _step_job({
        "staging_run_dir": str(tmp_path / "r4" / "run"),
        "account_state_dir": str(acct_state),
        "settings": {"competition": "name-that-llm", "kaggle_owner": "aodiwang", "account_pool_file": str(pool_file), "calibration_mode": True},
        "item": {"key": "k", "phase": "submit_pending", "tier": "pending_verify", "kaggle_owner": "aodiwang", "submission_csv": str(sub_csv)},
    })
    assert res["ok"] is True
    assert calls[-1] == ("aodiwang", "submit_pending", "aodiwang")

    # 5) Valid confirmed primary promotion with historical promotion_meta (kernel_version=1, ref=59299999)
    #    while new job item has kernel_version=None, submission_ref=None -> SUCCEEDS (no self-inflicted mismatch)!
    res_ok = _step_job({
        "staging_run_dir": str(tmp_path / "r5" / "run"),
        "account_state_dir": str(acct_state),
        "settings": {"competition": "name-that-llm", "kaggle_owner": "zhitaoz"},
        "item": {"key": "k2", "phase": "submit_pending", "kaggle_owner": "zhitaoz", "submission_csv": str(sub_csv), "kernel_version": None, "submission_ref": None},
        "promotion_meta": {
            "tier": "confirmed",
            "public_score": 0.735,
            "primary_public": 0.720,
            "direction": "max",
            "kernel_version": 1,
            "submission_ref": "59299999",
            "artifact_fingerprint": "abc123",
            "scored_record": {"public_score": 0.735, "phase": "scored", "submission_status": "complete", "kernel_version": 1, "submission_ref": "59299999", "artifact_fingerprint": "abc123"},
        },
    })
    assert res_ok["ok"] is True
    assert calls[-1] == ("zhitaoz", "submit_pending", "zhitaoz")


def test_p0_3_p0_4_p0_5_p1_p2_full_regression(tmp_path: Path) -> None:
    import types
    from board.cache import BoardStateStore
    from board.config import BoardConfig
    from board.late_writeback import reconcile_lb_refresh
    from board.parser import parse_mid_and_public

    # P0-4: non-terminal pending/error receipts with finite scores MUST NOT write back;
    # cross-comp/cross-account/different-ref must NOT overwrite; ambiguous empty-ref fallback skipped!
    mid_path = tmp_path / "run" / "control" / "MID_LEDGER.json"
    mid_path.parent.mkdir(parents=True)
    (tmp_path / "run" / "live").mkdir(parents=True)
    mid_path.write_text(
        json.dumps({
            "competition": "enveda-CASMI26-molecule-id-mass-spectra",
            "max_mid": 4,
            "items": {
                "v1": {"task_id": "t1", "candidate": "v1", "phase": "stalled_timeout", "kaggle_owner": "aodiwang", "kernel": "aodiwang/env-v1", "kernel_version": 1, "submission_ref": "59274474", "public_score": None},
            },
        }),
        encoding="utf-8",
    )
    jobs_path = tmp_path / "harvest_jobs.json"
    jobs_path.write_text(
        json.dumps({
            "jobs": {
                "j1": {"competition": "name-that-llm", "phase": "failed", "kernel": "zhitaoz/hv-ntl", "kernel_version": 1, "submission_ref": None, "public_score": None},
                "j2": {"competition": "name-that-llm", "phase": "failed", "kernel": "zhitaoz/hv-ntl", "kernel_version": 2, "submission_ref": None, "public_score": None},
            }
        }),
        encoding="utf-8",
    )
    tree_path = tmp_path / "TREE.md"
    tree_path.write_text(
        "# NTL\n\n## Champion residual map\n\n**Public selection: E T0, .721, ref `59043668`**\n\n## Late Public LB Writebacks\n\n- 2026-12-02 | t10:5 | zhitaoz/hv-ntl@v2 | ref `59246900` | public=0.683 | baseline=0.72 | delta=-0.037 | [DISCREDITED] regressed\n\n## Unexplored frontiers\n\n1. Keep me at bottom.\n",
        encoding="utf-8",
    )

    bad = sync_late_public_scores(
        [
            {"competition": "enveda-CASMI26-molecule-id-mass-spectra", "submission_ref": "59274474", "public_score": 0.20, "status": "pending"},
            {"competition": "enveda-CASMI26-molecule-id-mass-spectra", "submission_ref": "59274474", "public_score": 0.20, "status": "error"},
            {"competition": "wrong-comp", "submission_ref": "59274474", "public_score": 0.485, "status": "complete"},
            {"competition": "enveda-CASMI26-molecule-id-mass-spectra", "account": "wrongacct", "submission_ref": "59274474", "public_score": 0.485, "status": "complete"},
            {"competition": "enveda-CASMI26-molecule-id-mass-spectra", "account": "aodiwang", "kernel": "aodiwang/env-v1", "kernel_version": 1, "submission_ref": "59999999", "public_score": 0.485, "status": "complete"},
            {"competition": "name-that-llm", "kernel": "hv-ntl", "kernel_version": None, "submission_ref": None, "public_score": 0.683, "status": "complete"},
        ],
        mid_ledger_path=mid_path,
        harvest_jobs_path=jobs_path,
        tree_path=tree_path,
        baseline_score=0.509,
        direction="max",
    )
    assert bad["mid_ledger_updated"] == 0
    assert bad["harvest_jobs_updated"] == 0
    assert json.loads(mid_path.read_text())["items"]["v1"]["phase"] == "stalled_timeout"
    assert json.loads(mid_path.read_text())["items"]["v1"]["submission_ref"] == "59274474"
    assert " | @v" not in tree_path.read_text() and "ref `59274474`" not in tree_path.read_text()

    # P0-5: TREE writeback stays inside ## Late Public LB Writebacks, never touches Champion prose,
    # inserts before ## Unexplored frontiers, preserves original date, and ignores older-dated replays!
    sync_late_public_scores(
        [
            {"competition": "name-that-llm", "submission_ref": "59043668", "public_score": 0.721, "candidate_id": "t0", "kernel": "aodiwang/t0", "kernel_version": 1, "date": "2026-12-03", "status": "complete"},
            {"competition": "name-that-llm", "submission_ref": "59246900", "public_score": 0.799, "candidate_id": "t10:5", "kernel": "zhitaoz/hv-ntl", "kernel_version": 2, "date": "2026-12-01", "status": "complete"},
        ],
        tree_path=tree_path,
        baseline_score=0.720,
        direction="max",
    )
    txt = tree_path.read_text()
    assert "**Public selection: E T0, .721, ref `59043668`**" in txt  # prose untouched!
    assert txt.index("ref `59043668` | public=0.721") < txt.index("## Unexplored frontiers")
    assert "public=0.683" in txt and "public=0.799" not in txt  # older date did NOT overwrite newer entry!

    # P0-3 + P0-5: MID_LEDGER.lock + MID_FEEDBACK.json projection via default BoardStateStore refresh
    mem_dir = tmp_path / "mem"
    (mem_dir / "enveda-CASMI26-molecule-id-mass-spectra").mkdir(parents=True)
    cfg = BoardConfig(roots=[], portfolio_dir=None, egguo_registry_path=None, benchmark_cache_path=None, standings_history_path=None, summary_cache_path=None, harvest_jobs_path=jobs_path, harvest_staging_dir=tmp_path / "st", enable_live_kaggle=False)
    store = BoardStateStore(
        cfg,
        systemd_discoverer=lambda: [],
        cockpit_fetcher=lambda *_: None,
        late_receipts_fetcher=lambda slug, acct: [{"submission_ref": "59274474", "account": acct, "status": "SubmissionStatus.COMPLETE", "public_score": 0.485, "date": "2026-12-03"}],
    )
    store.config = types.SimpleNamespace(**{k: getattr(cfg, k) for k in cfg.__dataclass_fields__ if k != "competition_memory_dir"}, competition_memory_dir=mem_dir)  # type: ignore[assignment]
    store._discovered_by_id["enveda-r5"] = types.SimpleNamespace(run_dir=str(tmp_path / "run"))  # type: ignore[assignment]
    reconcile_lb_refresh("enveda-CASMI26-molecule-id-mass-spectra", "max", {"my_public": 0.509, "recent_submissions": []}, store)
    assert (tmp_path / "run" / "control" / "MID_LEDGER.lock").is_file()
    assert (tmp_path / "run" / "live" / "MID_FEEDBACK.json").is_file()
    parsed = parse_mid_and_public(str(tmp_path / "run"), None, "max")
    assert parsed["best_public_score"] == pytest.approx(0.485)
    assert parsed["submissions"][0]["submission_status"] == "SubmissionStatus.COMPLETE"

    # P0-5: Stale worker snapshot MUST NOT overwrite job reconciled to scored while worker was in flight
    sb_jobs = tmp_path / "sb_jobs.json"
    sb_jobs.write_text(
        json.dumps({"jobs": {"hv-sb": {"job_id": "hv-sb", "key": "k", "competition": "neurips-2026-smart-buildings", "phase": "score_wait", "kaggle_owner": "zhitaoz", "submission_ref": "59243265", "public_score": None, "submission_status": "PENDING", "staging_run_dir": str(tmp_path / "sr")}}}),
        encoding="utf-8",
    )
    mgr_race: HarvestSubmitManager
    def _stale_worker(**_kw):
        # Meanwhile reconcile_late_scores advances job to terminal scored!
        mgr_race.reconcile_late_scores([{"competition": "neurips-2026-smart-buildings", "submission_ref": "59243265", "public_score": 0.00975, "status": "complete"}], baseline_score=0.01018, direction="min")
        return {"ok": True, "item": {"phase": "score_wait", "submission_status": "SubmissionStatus.PENDING", "public_score": None}}
    mgr_race = HarvestSubmitManager(jobs_path=sb_jobs, staging_root=tmp_path / "sr", worker_runner=_stale_worker, start_background=False)
    mgr_race.step_active_jobs_once()
    j_after = mgr_race.get_job("hv-sb")
    assert j_after is not None and j_after["phase"] == "scored" and j_after["public_score"] == pytest.approx(0.00975)

    # P1-1: Pool-scored winner does NOT block primary promotion via already_submitted,
    # AND new primary job does NOT display old score while in score_wait!
    art = tmp_path / "climx.csv"
    art.write_text("id,y\n1,0.1\n", encoding="utf-8")
    afp = _sha256(art)
    p1_jobs = tmp_path / "p1_jobs.json"
    p1_jobs.write_text(
        json.dumps({"jobs": {"hv-pool": {"job_id": "hv-pool", "competition": "climx-main-track", "run_id": "r7", "candidate_id": "r7g:2", "artifact_path": str(art), "artifact_fingerprint": afp, "kaggle_owner": "aodiwang", "phase": "scored", "public_score": 0.098, "submission_ref": "59262857", "submission_status": "complete"}}}),
        encoding="utf-8",
    )
    mgr_p1 = HarvestSubmitManager(jobs_path=p1_jobs, staging_root=tmp_path / "p1st", worker_runner=lambda **_kw: {"ok": True, "item": {"phase": "score_wait", "submission_ref": "59300001"}}, start_background=False)
    bm_climx = {"climx-main-track": {"title": "ClimX", "direction": "max", "primary_public": 0.094, "ended": False, "kernels_only": False, "submission_quota": {"remaining_today": 3}}}
    hq_p1 = BenchmarkStore(enable_live_kaggle=False).build_harvest_queue(bm_climx, [], now=1000.0, harvest_jobs=mgr_p1.list_jobs(limit=None))
    assert len(hq_p1["confirmed"]) == 1 and hq_p1["confirmed"][0]["public_score"] == pytest.approx(0.098)
    job_pri, err_pri, code_pri = mgr_p1.enqueue_from_harvest(competition="climx-main-track", run_id="r7", candidate_id="r7g:2", harvest_queue=hq_p1, benchmarks=bm_climx)
    assert code_pri == 202 and err_pri is None and job_pri is not None and job_pri["public_score"] is None
    mgr_p1.step_active_jobs_once()
    assert mgr_p1.get_job(job_pri["job_id"])["public_score"] is None  # type: ignore[index]

    # P1-2 & P2-1: trailing colon [DISCREDITED], heading ### [DISCREDITED], exact numeric ref boundary, & candidate direction="min"
    t_colon = tmp_path / "TREE_colon.md"
    t_colon.write_text("- t10-semantic-prompt-links:5: [DISCREDITED]\n- ref `592469000` | [DISCREDITED]\n", encoding="utf-8")
    with pytest.raises(MainAccountPromotionError, match="blocked_discredited_in_tree"):
        validate_main_account_promotion({"tier": "confirmed", "candidate_id": "t10-semantic-prompt-links:5", "public_score": 0.75, "primary_public": 0.72}, tree_path=t_colon)
    ok_ref = validate_main_account_promotion({"tier": "confirmed", "submission_ref": "59246900", "public_score": 0.00975, "primary_public": 0.01018, "direction": "min"}, tree_path=t_colon)
    assert ok_ref["allowed"] is True



def test_r2_p0_3_pool_from_config_frozen_baseline_error_clear_quota_and_repair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import types
    import urllib.request

    from board.benchmarks import BenchmarkStore
    from board.cache import BoardStateStore
    from board.config import BoardConfig
    from board.late_writeback import reconcile_lb_refresh
    from board.parser import parse_mid_and_public, parse_run_summary

    monkeypatch.delenv("RSI_KAGGLE_ACCOUNT_POOL", raising=False)

    # 1) Pool discovery from run/CONFIG.json without RSI_KAGGLE_ACCOUNT_POOL env var,
    #    clearing stalled_timeout error, preserving used_mid/remaining_mid, kernel_version, and repairing stale MID_FEEDBACK.
    pool_file = tmp_path / "pool.json"
    tok_file = tmp_path / "aodi.tok"
    tok_file.write_text("tok-aodi\n", encoding="utf-8")
    pool_file.write_text(json.dumps({"accounts": [{"name": "wangaodi", "owner": "aodiwang", "token_file": str(tok_file)}]}), encoding="utf-8")

    run_dir = tmp_path / "roots" / "batch" / "enveda-r5" / "run"
    (run_dir / "control").mkdir(parents=True)
    (run_dir / "live").mkdir(parents=True)
    cand_zip = run_dir / "candidates" / "v1" / "bundle.zip"
    cand_zip.parent.mkdir(parents=True)
    cand_zip.write_bytes(b"zip-bytes")
    (run_dir / "CONFIG.json").write_text(
        json.dumps({
            "competition": "enveda-CASMI26-molecule-id-mass-spectra",
            "selection": {"metric": "top1", "mode": "max"},
            "mid_submissions": {"enabled": True, "is_kernels_only": True, "account_pool_file": str(pool_file), "t0_public_score": 0.509},
        }),
        encoding="utf-8",
    )
    (run_dir / "STATE.json").write_text(
        json.dumps({
            "status": "completed",
            "candidates": [{"id": "t1:1", "task_id": "t1", "return": {"evaluation": {"results": {"valid": True, "top1": 0.55}}, "delivery_validation": {"valid": True}, "candidate": {"delivery_path": str(cand_zip)}}}],
        }),
        encoding="utf-8",
    )
    (run_dir / "control" / "MID_LEDGER.json").write_text(
        json.dumps({
            "schema_version": 1,
            "competition": "enveda-CASMI26-molecule-id-mass-spectra",
            "max_mid": 4,
            "items": {
                "i1": {"task_id": "t1", "candidate": "t1-1", "candidate_record_id": "t1:1", "phase": "stalled_timeout", "error": "stalled_timeout waiting score", "kaggle_owner": "aodiwang", "account_name": "wangaodi", "kernel": "aodiwang/env-v1", "kernel_version": 1, "submission_ref": "59274474", "public_score": None, "bundle_fingerprint": "bfp-enveda-1", "quota_consumed": True},
                "i2": {"task_id": "t2", "candidate": "t2-1", "phase": "scored", "public_score": 0.49, "submission_ref": "59270001", "submission_status": "complete", "quota_consumed": True},
                "i3": {"task_id": "t3", "candidate": "t3-1", "phase": "scored", "public_score": 0.48, "submission_ref": "59270002", "submission_status": "complete", "quota_consumed": True},
                "i4": {"task_id": "t4", "candidate": "t4-1", "phase": "scored", "public_score": 0.47, "submission_ref": "59270003", "submission_status": "complete", "quota_consumed": True},
            },
        }),
        encoding="utf-8",
    )

    fetched_urls = []
    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self._body = body
        def read(self) -> bytes:
            return self._body
    class _FakeOpener:
        def open(self, req, timeout=15):
            fetched_urls.append((req.full_url, req.get_header("Authorization")))
            return _FakeResp(json.dumps([
                {"ref": 59274474, "submittedBy": "aodiwang", "status": "SubmissionStatus.COMPLETE", "publicScore": "0.525", "date": "2026-12-03T08:00:00Z", "kernel": "aodiwang/env-v1", "kernelVersion": 1}
            ]).encode())
    monkeypatch.setattr(urllib.request, "build_opener", lambda *_a, **_kw: _FakeOpener())

    mem_dir = tmp_path / "mem"
    (mem_dir / "enveda-CASMI26-molecule-id-mass-spectra").mkdir(parents=True)
    cfg = BoardConfig(roots=[], portfolio_dir=None, egguo_registry_path=None, benchmark_cache_path=None, standings_history_path=None, summary_cache_path=None, harvest_jobs_path=tmp_path / "jobs.json", harvest_staging_dir=tmp_path / "st", enable_live_kaggle=False)
    store = BoardStateStore(cfg, systemd_discoverer=lambda: [], cockpit_fetcher=lambda *_: None, harvest_manager=HarvestSubmitManager(jobs_path=tmp_path / "jobs.json", staging_root=tmp_path / "st", start_background=False))
    store.config = types.SimpleNamespace(**{k: getattr(cfg, k) for k in cfg.__dataclass_fields__ if k != "competition_memory_dir"}, competition_memory_dir=mem_dir)  # type: ignore[assignment]
    store._discovered_by_id["env-r5"] = types.SimpleNamespace(run_dir=str(run_dir))  # type: ignore[assignment]

    reconcile_lb_refresh("enveda-CASMI26-molecule-id-mass-spectra", "max", {"my_public": 0.509, "recent_submissions": []}, store)
    assert len(fetched_urls) == 1 and "enveda-CASMI26-molecule-id-mass-spectra" in fetched_urls[0][0]
    fb = json.loads((run_dir / "live" / "MID_FEEDBACK.json").read_text(encoding="utf-8"))
    assert fb["used_mid"] == 4 and fb["remaining_mid"] == 0
    mid_after = json.loads((run_dir / "control" / "MID_LEDGER.json").read_text(encoding="utf-8"))
    assert mid_after["items"]["i1"]["error"] is None
    assert mid_after["items"]["i1"]["public_score"] == pytest.approx(0.525)

    # Cleared error + enriched bundle_fingerprint -> real parse_run_summary exposes best_public_submission!
    disc = types.SimpleNamespace(run_id="env-r5", batch="batch", name="enveda-r5", run_dir=str(run_dir), exp_dir=str(run_dir.parent), systemd=None)
    summary = parse_run_summary(disc, 1796200000.0)
    assert summary["best_public_submission"] is not None
    assert summary["best_public_submission"]["public_score"] == pytest.approx(0.525)
    assert summary["best_public_submission"]["artifact_fingerprint"] == "bfp-enveda-1"

    # Legacy best_public_score synthetic dict without best_public_submission cannot promote to primary (403),
    # while Type A deterministic path still passes!
    leg_csv = tmp_path / "leg.csv"
    leg_csv.write_text("id,y\n1,0.5\n", encoding="utf-8")
    bms_leg = {
        "obscura": {"title": "Obscura", "direction": "min", "primary_public": 1.04, "ended": False, "kernels_only": False, "submission_quota": {"remaining_today": 3}},
        "squares-in-squares": {"title": "Squares", "direction": "min", "primary_public": 22.10, "ended": False, "kernels_only": False, "submission_quota": {"remaining_today": 3}},
    }
    hq_leg = BenchmarkStore(enable_live_kaggle=False).build_harvest_queue(
        bms_leg,
        [
            {"run_id": "r-leg", "name": "leg", "competition": "obscura", "metric_mode": "min", "best_public_score": 1.01, "best_public_artifact_path": str(leg_csv), "last_activity_epoch": 1000.0},
            {"run_id": "r-sq", "name": "sq", "competition": "squares-in-squares", "metric_mode": "min", "best_deliverable_score": 22.075, "best_deliverable_candidate_id": "sq:1", "best_deliverable_artifact_path": str(leg_csv), "has_non_baseline_deliverable_gain": True, "last_activity_epoch": 1000.0},
        ],
        now=1010.0,
    )
    leg_by_comp = {c["competition"]: c for c in hq_leg["confirmed"]}
    assert leg_by_comp["obscura"]["main_promotion_eligible"] is False
    assert leg_by_comp["squares-in-squares"]["main_promotion_eligible"] is True
    mgr_leg = HarvestSubmitManager(jobs_path=tmp_path / "leg_jobs.json", staging_root=tmp_path / "st_leg", start_background=False)
    _, err_leg, code_leg = mgr_leg.enqueue_from_harvest(competition="obscura", run_id="r-leg", candidate_id=None, harvest_queue=hq_leg, benchmarks=bms_leg)
    assert code_leg == 403 and "blocked_identity_mismatch" in (err_leg or "")
    job_sq, err_sq, code_sq = mgr_leg.enqueue_from_harvest(competition="squares-in-squares", run_id="r-sq", candidate_id="sq:1", harvest_queue=hq_leg, benchmarks=bms_leg)
    assert code_sq == 202 and err_sq is None and job_sq is not None

    # Simulate failed MID_FEEDBACK projection (stale score on disk while MID_LEDGER already has 0.525) -> same receipt repairs it!
    (run_dir / "live" / "MID_FEEDBACK.json").write_text(json.dumps({"schema_version": 1, "competition": "enveda-CASMI26-molecule-id-mass-spectra", "max_mid": 4, "items": []}), encoding="utf-8")
    res_repair = sync_late_public_scores(
        [{"competition": "enveda-CASMI26-molecule-id-mass-spectra", "account": "aodiwang", "submission_ref": "59274474", "public_score": 0.525, "status": "submissionstatus.complete", "scored_at": "2026-12-03T08:00:00Z"}],
        mid_ledger_path=run_dir / "control" / "MID_LEDGER.json",
        baseline_score=0.509,
        direction="max",
    )
    assert res_repair["mid_ledger_updated"] == 0
    fb_repaired = json.loads((run_dir / "live" / "MID_FEEDBACK.json").read_text(encoding="utf-8"))
    assert fb_repaired["used_mid"] == 4 and fb_repaired["remaining_mid"] == 0
    assert any(it.get("submission_ref") == "59274474" and it.get("public_score") == pytest.approx(0.525) for it in fb_repaired["items"])

    # 2) Frozen baseline on Smart Buildings: new my_public=0.00975 vs frozen _prev_my_public=0.01018 -> [CONFIRMED_GAIN] (NOT [TIED]!)
    sb_jobs = tmp_path / "sb_jobs.json"
    sb_jobs.write_text(
        json.dumps({"jobs": {"hv-sb": {"job_id": "hv-sb", "competition": "neurips-2026-smart-buildings", "candidate_id": "t5:5", "phase": "score_wait", "kaggle_owner": "zhitaoz", "kernel": "zhitaoz/hv-sb", "kernel_version": 1, "submission_ref": "59243265", "public_score": None, "promotion_meta": {"primary_public": 0.01018}}}}),
        encoding="utf-8",
    )
    (mem_dir / "neurips-2026-smart-buildings").mkdir(parents=True)
    cfg_sb = BoardConfig(roots=[], portfolio_dir=None, egguo_registry_path=None, benchmark_cache_path=None, standings_history_path=None, summary_cache_path=None, harvest_jobs_path=sb_jobs, harvest_staging_dir=tmp_path / "st_sb", enable_live_kaggle=False)
    store_sb = BoardStateStore(cfg_sb, systemd_discoverer=lambda: [], cockpit_fetcher=lambda *_: None, harvest_manager=HarvestSubmitManager(jobs_path=sb_jobs, staging_root=tmp_path / "st_sb", start_background=False))
    store_sb.config = types.SimpleNamespace(**{k: getattr(cfg_sb, k) for k in cfg_sb.__dataclass_fields__ if k != "competition_memory_dir"}, competition_memory_dir=mem_dir)  # type: ignore[assignment]
    reconcile_lb_refresh(
        "neurips-2026-smart-buildings",
        "min",
        {
            "my_public": 0.00975,
            "_prev_my_public": 0.01018,
            "recent_submissions": [{"submission_ref": "59243265", "account": "zhitaoz", "status": "complete", "public_score": 0.00975, "date": "2026-12-03T08:00:00Z", "kernel": "zhitaoz/hv-sb", "kernel_version": 1}],
        },
        store_sb,
    )
    sb_tree = (mem_dir / "neurips-2026-smart-buildings" / "TREE.md").read_text(encoding="utf-8")
    assert "[CONFIRMED_GAIN]" in sb_tree and "[TIED]" not in sb_tree
    assert json.loads(sb_jobs.read_text(encoding="utf-8"))["jobs"]["hv-sb"]["verdict"] == "gain"


def test_r2_p0_4_p0_5_p1_p2_account_tree_monotonic_alias_headings_and_streaming_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import zipfile
    from board.late_writeback import _bundle_fp_and_diff

    # P0-4a: Harvest account check rejects wrong account even with matching ref/kernel/version
    sb_jobs = tmp_path / "harvest_jobs.json"
    sb_jobs.write_text(
        json.dumps({"jobs": {"hv-sb": {"job_id": "hv-sb", "competition": "neurips-2026-smart-buildings", "phase": "score_wait", "kaggle_owner": "zhitaoz", "kernel": "zhitaoz/hv-sb", "kernel_version": 1, "submission_ref": "59243265", "public_score": None}}}),
        encoding="utf-8",
    )
    sb_tree = tmp_path / "SB_TREE.md"
    sb_tree.write_text("# SB\n", encoding="utf-8")
    r_wrong_acct = sync_late_public_scores(
        [{"competition": "neurips-2026-smart-buildings", "account": "aodiwang", "kernel": "zhitaoz/hv-sb", "kernel_version": 1, "submission_ref": "59243265", "public_score": 0.013, "status": "complete", "date": "2026-12-03"}],
        harvest_jobs_path=sb_jobs,
        tree_path=sb_tree,
        baseline_score=0.01018,
        direction="min",
    )
    assert r_wrong_acct == {"mid_ledger_updated": 0, "harvest_jobs_updated": 0, "tree_updated": 0, "discredited_refs": [], "gain_refs": []}
    assert json.loads(sb_jobs.read_text(encoding="utf-8"))["jobs"]["hv-sb"]["public_score"] is None
    assert sb_tree.read_text(encoding="utf-8") == "# SB\n"

    # P0-4b: Rejected Enveda receipts (wrong comp/acct/kernel/version + status-less) cause ZERO TREE/discredited pollution
    env_run = tmp_path / "env" / "run"
    (env_run / "control").mkdir(parents=True)
    (env_run / "live").mkdir(parents=True)
    env_mid = env_run / "control" / "MID_LEDGER.json"
    env_mid.write_text(
        json.dumps({"competition": "enveda-CASMI26-molecule-id-mass-spectra", "max_mid": 4, "items": {"v1": {"task_id": "t1", "candidate": "v1", "candidate_record_id": "t1:1", "phase": "score_wait", "kaggle_owner": "aodiwang", "kernel": "aodiwang/env-v1", "kernel_version": 1, "submission_ref": "59274474", "public_score": None}}}),
        encoding="utf-8",
    )
    env_tree = tmp_path / "ENV_TREE.md"
    env_tree.write_text("# Enveda\n", encoding="utf-8")
    r_pollute = sync_late_public_scores(
        [
            {"competition": "wrong-comp", "account": "aodiwang", "kernel": "aodiwang/env-v1", "kernel_version": 1, "submission_ref": "59274474", "public_score": 0.40, "status": "complete"},
            {"competition": "enveda-CASMI26-molecule-id-mass-spectra", "account": "zhitaoz", "kernel": "aodiwang/env-v1", "kernel_version": 1, "submission_ref": "59274474", "public_score": 0.40, "status": "complete"},
            {"competition": "enveda-CASMI26-molecule-id-mass-spectra", "account": "aodiwang", "kernel": "aodiwang/other", "kernel_version": 1, "submission_ref": "59274474", "public_score": 0.40, "status": "complete"},
            {"competition": "enveda-CASMI26-molecule-id-mass-spectra", "account": "aodiwang", "kernel": "aodiwang/env-v1", "kernel_version": 9, "submission_ref": "59274474", "public_score": 0.40, "status": "complete"},
            {"competition": "enveda-CASMI26-molecule-id-mass-spectra", "account": "aodiwang", "kernel": "aodiwang/env-v1", "kernel_version": 1, "submission_ref": "59274474", "public_score": 0.40},  # status-less!
        ],
        mid_ledger_path=env_mid,
        tree_path=env_tree,
        baseline_score=0.509,
        direction="max",
    )
    assert r_pollute == {"mid_ledger_updated": 0, "harvest_jobs_updated": 0, "tree_updated": 0, "discredited_refs": [], "gain_refs": []}
    assert env_tree.read_text(encoding="utf-8") == "# Enveda\n"

    # P0-4c: Status-less scored_record AND empty-fingerprint non-Type-A scored_record rejected by guard
    with pytest.raises(MainAccountPromotionError, match="blocked_unscored_receipt"):
        validate_main_account_promotion({"tier": "confirmed", "public_score": 0.75, "primary_public": 0.72, "artifact_fingerprint": "abc"}, scored_record={"public_score": 0.75, "artifact_fingerprint": "abc"})
    with pytest.raises(MainAccountPromotionError, match="blocked_identity_mismatch"):
        validate_main_account_promotion({"tier": "confirmed", "public_score": 0.75, "primary_public": 0.72, "artifact_fingerprint": "abc"}, scored_record={"public_score": 0.75, "status": "complete", "source": "mid_public"})

    # P0-5: Monotonic ISO UTC scored_at ordering across MID_LEDGER, MID_FEEDBACK, harvest_jobs, and TREE + preserve FIRST date
    env_jobs = tmp_path / "env_jobs.json"
    env_jobs.write_text(
        json.dumps({"jobs": {"hv-e1": {"job_id": "hv-e1", "competition": "enveda-CASMI26-molecule-id-mass-spectra", "phase": "score_wait", "kaggle_owner": "aodiwang", "kernel": "aodiwang/env-v1", "kernel_version": 1, "submission_ref": "59274474", "public_score": None}}}),
        encoding="utf-8",
    )
    # 1) First receipt on 2026-12-02: 0.485
    sync_late_public_scores(
        [{"competition": "enveda-CASMI26-molecule-id-mass-spectra", "account": "aodiwang", "kernel": "aodiwang/env-v1", "kernel_version": 1, "submission_ref": "59274474", "public_score": 0.485, "status": "complete", "date": "2026-12-02"}],
        mid_ledger_path=env_mid, harvest_jobs_path=env_jobs, tree_path=env_tree, baseline_score=0.509, direction="max",
    )
    assert "- 2026-12-02 | " in env_tree.read_text(encoding="utf-8")
    # 2) Correction on 2026-12-03T08:00:00Z (ISO date shape): 0.530 -> updates score, PRESERVES first date 2026-12-02!
    sync_late_public_scores(
        [{"competition": "enveda-CASMI26-molecule-id-mass-spectra", "account": "aodiwang", "kernel": "aodiwang/env-v1", "kernel_version": 1, "submission_ref": "59274474", "public_score": 0.530, "status": "complete", "date": "2026-12-03T08:00:00Z"}],
        mid_ledger_path=env_mid, harvest_jobs_path=env_jobs, tree_path=env_tree, baseline_score=0.509, direction="max",
    )
    tree_after_corr = env_tree.read_text(encoding="utf-8")
    assert "- 2026-12-02 | " in tree_after_corr and "public=0.53" in tree_after_corr and "[CONFIRMED_GAIN]" in tree_after_corr
    # 3) Replay older day (2026-12-02) AND same-day earlier timestamp (2026-12-03T06:00:00Z) -> ZERO rollback anywhere!
    for stale_rec in (
        {"competition": "enveda-CASMI26-molecule-id-mass-spectra", "account": "aodiwang", "kernel": "aodiwang/env-v1", "kernel_version": 1, "submission_ref": "59274474", "public_score": 0.485, "status": "complete", "date": "2026-12-02"},
        {"competition": "enveda-CASMI26-molecule-id-mass-spectra", "account": "aodiwang", "kernel": "aodiwang/env-v1", "kernel_version": 1, "submission_ref": "59274474", "public_score": 0.485, "status": "complete", "scored_at": "2026-12-03T06:00:00Z", "date": "2026-12-03"},
    ):
        r_stale = sync_late_public_scores([stale_rec], mid_ledger_path=env_mid, harvest_jobs_path=env_jobs, tree_path=env_tree, baseline_score=0.509, direction="max")
        assert r_stale == {"mid_ledger_updated": 0, "harvest_jobs_updated": 0, "tree_updated": 0, "discredited_refs": [], "gain_refs": []}
    assert json.loads(env_mid.read_text(encoding="utf-8"))["items"]["v1"]["public_score"] == pytest.approx(0.530)
    assert json.loads((env_run / "live" / "MID_FEEDBACK.json").read_text(encoding="utf-8"))["items"][0]["public_score"] == pytest.approx(0.530)
    assert json.loads(env_jobs.read_text(encoding="utf-8"))["jobs"]["hv-e1"]["public_score"] == pytest.approx(0.530)
    assert env_tree.read_text(encoding="utf-8") == tree_after_corr

    # P1-1: Pool alias "wangaodi" deduplicates against existing canonical "aodiwang" scored job -> 409 already_submitted,
    #       and new alias job saves canonical "aodiwang".
    pool_file = tmp_path / "p1_pool.json"
    pool_file.write_text(json.dumps({"accounts": [{"name": "wangaodi", "owner": "aodiwang"}]}), encoding="utf-8")
    monkeypatch.setenv("RSI_KAGGLE_ACCOUNT_POOL", str(pool_file))
    csv1 = tmp_path / "dup.csv"
    csv1.write_text("id,y\n1,0.5\n", encoding="utf-8")
    csv2 = tmp_path / "fresh.csv"
    csv2.write_text("id,y\n1,0.9\n", encoding="utf-8")
    p1_jobs = tmp_path / "p1_alias_jobs.json"
    p1_jobs.write_text(
        json.dumps({"jobs": {"hv-old": {"job_id": "hv-old", "competition": "eeg", "run_id": "r1", "candidate_id": "c1", "artifact_path": str(csv1), "artifact_fingerprint": _sha256(csv1), "kaggle_owner": "aodiwang", "phase": "scored", "public_score": 0.83}}}),
        encoding="utf-8",
    )
    mgr_a = HarvestSubmitManager(jobs_path=p1_jobs, staging_root=tmp_path / "st_a", start_background=False)
    bms_a = {"eeg": {"ended": False, "kernels_only": False, "direction": "max", "primary_public": 0.81, "submission_quota": {"remaining_today": 3}}}
    hq_a = {"confirmed": [], "pending_verify": [{"competition": "eeg", "run_id": "r1", "candidate_id": "c1", "artifact_path": str(csv1)}, {"competition": "eeg", "run_id": "r2", "candidate_id": "c2", "artifact_path": str(csv2)}]}
    _, err_dup, code_dup = mgr_a.enqueue_from_harvest(competition="eeg", run_id="r1", candidate_id="c1", harvest_queue=hq_a, benchmarks=bms_a, target_account="wangaodi", calibration_mode=True)
    assert code_dup == 409 and err_dup == "already_submitted"
    job_new, err_new, code_new = mgr_a.enqueue_from_harvest(competition="eeg", run_id="r2", candidate_id="c2", harvest_queue=hq_a, benchmarks=bms_a, target_account="wangaodi", calibration_mode=True)
    assert code_new == 202 and err_new is None and job_new is not None and job_new["kaggle_owner"] == "aodiwang"

    # P1-2: Subheading #### under ### [DISCREDITED] AND inline heading ### cand [DISCREDITED] both block,
    #       while higher/sibling heading resets discredited scope.
    t_hdr = tmp_path / "TREE_hdr.md"
    t_hdr.write_text(
        "# NTL\n\n### [DISCREDITED]\n#### t10 family\n- t10-semantic-prompt-links:5\n## Valid Winners\n- t11-clean:1\n### t12-inline:2 [DISCREDITED]\n",
        encoding="utf-8",
    )
    for blocked_cid in ("t10-semantic-prompt-links:5", "t12-inline:2"):
        with pytest.raises(MainAccountPromotionError, match="blocked_discredited_in_tree"):
            validate_main_account_promotion({"tier": "confirmed", "candidate_id": blocked_cid, "public_score": 0.75, "primary_public": 0.72}, tree_path=t_hdr)
    assert validate_main_account_promotion({"tier": "confirmed", "candidate_id": "t11-clean:1", "public_score": 0.75, "primary_public": 0.72}, tree_path=t_hdr)["allowed"] is True

    # P2-new: Streaming SHA256 matches exact multi-chunk file & zip hash without calling Path.read_bytes()
    big_bin = tmp_path / "big.bin"
    payload = b"A" * (1 << 20) + b"B" * (1 << 20) + b"C" * 12345
    big_bin.write_bytes(payload)
    big_zip = tmp_path / "big.zip"
    with zipfile.ZipFile(big_zip, "w") as zf:
        zf.writestr("weights.bin", payload)
    orig_read_bytes = Path.read_bytes
    def _forbid_large_read_bytes(self: Path) -> bytes:
        if self.name in ("big.bin", "big.zip"):
            raise AssertionError(f"must stream instead of read_bytes on {self.name}")
        return orig_read_bytes(self)
    monkeypatch.setattr(Path, "read_bytes", _forbid_large_read_bytes)
    assert _bundle_fp_and_diff(big_bin)["artifact_fingerprint"] == hashlib.sha256(payload).hexdigest()
    zinfo = _bundle_fp_and_diff(big_zip)
    assert zinfo["artifact_fingerprint"] == hashlib.sha256(orig_read_bytes(big_zip)).hexdigest()
    assert zinfo["bundle_fingerprint"] == hashlib.sha256(b"weights.bin\0" + payload + b"\0").hexdigest()
