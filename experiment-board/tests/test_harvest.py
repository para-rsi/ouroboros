"""Unit tests for PIN-protected Harvest one-click submission manager & artifact staging."""

from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from board.harvest import HarvestSubmitManager, stage_harvest_artifact


class HarvestStagingAndManagerTests(unittest.TestCase):
    def test_stage_direct_csv_wrapper_zip_native_zip_type_c_and_zipslip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1) Direct CSV
            csv_file = root / "submission.csv"
            csv_file.write_text("id,pred\n1,0.5\n", encoding="utf-8")
            st1 = stage_harvest_artifact(csv_file, is_kernels_only=False, staging_dir=root / "s1")
            self.assertEqual(st1["mode"], "direct_file")
            self.assertEqual(st1["initial_phase"], "submit_pending")
            self.assertEqual(Path(st1["submission_csv"]).resolve(), csv_file.resolve())

            # 2) Wrapper delivery.zip containing dev_oof.csv + submission.csv (e.g. obscura)
            wrap_zip = root / "delivery.zip"
            with zipfile.ZipFile(wrap_zip, "w") as zf:
                zf.writestr("dev_oof.csv", "id,oof\n1,0.2\n")
                zf.writestr("submission.csv", "id,y\n1,0.9\n")
            st2 = stage_harvest_artifact(wrap_zip, is_kernels_only=False, staging_dir=root / "s2")
            self.assertEqual(st2["mode"], "direct_file")
            self.assertEqual(st2["submission_filename"], "submission.csv")
            self.assertTrue(Path(st2["submission_csv"]).is_file())
            self.assertIn("0.9", Path(st2["submission_csv"]).read_text(encoding="utf-8"))

            # 3) Wrapper delivery.zip containing dev_oof.npz + submission.parquet (e.g. climx)
            pq_zip = root / "climx_delivery.zip"
            with zipfile.ZipFile(pq_zip, "w") as zf:
                zf.writestr("dev_oof.npz", b"NPZ")
                zf.writestr("submission.parquet", b"PAR1fake")
            st3 = stage_harvest_artifact(pq_zip, is_kernels_only=False, staging_dir=root / "s3")
            self.assertEqual(st3["submission_filename"], "submission.parquet")
            self.assertEqual(Path(st3["submission_csv"]).read_bytes(), b"PAR1fake")

            # 4) Native submission.zip with no inner submission.csv (e.g. gemma-4-developer-agent)
            native_zip = root / "submission.zip"
            with zipfile.ZipFile(native_zip, "w") as zf:
                zf.writestr("agent.yaml", "name: gemma\n")
                zf.writestr("adapters/main.safetensors", b"BIN")
            st4 = stage_harvest_artifact(native_zip, is_kernels_only=False, staging_dir=root / "s4")
            self.assertEqual(Path(st4["submission_csv"]).resolve(), native_zip.resolve())
            self.assertEqual(st4["submission_filename"], "submission.zip")

            # 5) Type C zip bundle with custom weights -> dataset_push
            tc_zip = root / "semantic_delivery.zip"
            with zipfile.ZipFile(tc_zip, "w") as zf:
                zf.writestr("kernel-metadata.json", json.dumps({"code_file": "infer.ipynb"}))
                zf.writestr("infer.ipynb", json.dumps({"cells": []}))
                zf.writestr("weights.pt", b"PT")
            st5 = stage_harvest_artifact(tc_zip, is_kernels_only=True, staging_dir=root / "s5")
            self.assertEqual(st5["mode"], "type_c_kernel")
            self.assertEqual(st5["initial_phase"], "dataset_push")
            self.assertTrue((Path(st5["bundle_dir"]) / "kernel-metadata.json").is_file())

            # 6) Type C zip bundle with ONLY code + metadata -> kernel_push
            tc_code_only = root / "code_only.zip"
            with zipfile.ZipFile(tc_code_only, "w") as zf:
                zf.writestr("kernel-metadata.json", json.dumps({"code_file": "infer.py"}))
                zf.writestr("infer.py", "print('ok')\n")
            st6 = stage_harvest_artifact(tc_code_only, is_kernels_only=True, staging_dir=root / "s6")
            self.assertEqual(st6["initial_phase"], "kernel_push")

            # 7) ZipSlip traversal rejected
            evil_zip = root / "evil.zip"
            with zipfile.ZipFile(evil_zip, "w") as zf:
                zf.writestr("../escape.txt", "bad")
            with self.assertRaises(ValueError):
                stage_harvest_artifact(evil_zip, is_kernels_only=True, staging_dir=root / "s7")

    def test_allowlist_dedup_quota_and_worker_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs_file = root / "harvest_jobs.json"
            sub_csv = root / "santa.csv"
            sub_csv.write_text("id,val\n1,126629\n", encoding="utf-8")

            scored_comps = []
            step_calls = []

            def fake_worker(*, payload, **_kw):
                step_calls.append(payload["item"]["phase"])
                item = dict(payload["item"])
                if item["phase"] == "submit_pending":
                    item["phase"] = "score_wait"
                    item["submission_ref"] = "555001"
                    item["quota_consumed"] = True
                elif item["phase"] == "score_wait":
                    item["phase"] = "scored"
                    item["public_score"] = 126629.0
                    item["submission_status"] = "complete"
                return {"ok": True, "item": item}

            mgr = HarvestSubmitManager(
                jobs_path=jobs_file,
                staging_root=root / "staging",
                worker_runner=fake_worker,
                on_job_scored=lambda c: scored_comps.append(c),
                clock=lambda: 2000.0,
                start_background=False,
            )

            hq = {
                "confirmed": [
                    {
                        "competition": "santa-2026",
                        "run_id": "b--santa-r4",
                        "run_name": "santa-r4",
                        "candidate_id": "t10-2",
                        "artifact_path": str(sub_csv),
                        "is_kernels_only": False,
                        "direction": "min",
                        "public_score": 126629.0,
                        "primary_public": 127000.0,
                    }
                ],
                "pending_verify": [],
            }
            bms = {
                "santa-2026": {
                    "ended": False,
                    "kernels_only": False,
                    "submission_quota": {"remaining_today": 3, "daily_limit": 5},
                }
            }

            self.assertTrue(mgr.is_enabled())

            # Unlisted candidate -> 404
            _, err, code = mgr.enqueue_from_harvest(
                competition="obscura",
                run_id="b--fake",
                candidate_id="x",
                harvest_queue=hq,
                benchmarks=bms,
            )
            self.assertEqual(code, 404)
            self.assertEqual(err, "harvest_candidate_not_found")

            # Zero quota -> 409
            bms_zero = {
                "santa-2026": {
                    "ended": False,
                    "kernels_only": False,
                    "submission_quota": {"remaining_today": 0, "daily_limit": 5},
                }
            }
            _, err, code = mgr.enqueue_from_harvest(
                competition="santa-2026",
                run_id="b--santa-r4",
                candidate_id="t10-2",
                harvest_queue=hq,
                benchmarks=bms_zero,
            )
            self.assertEqual(code, 409)
            self.assertEqual(err, "daily_quota_exhausted")

            # Valid enqueue -> 202
            job, err, code = mgr.enqueue_from_harvest(
                competition="santa-2026",
                run_id="b--santa-r4",
                candidate_id="t10-2",
                harvest_queue=hq,
                benchmarks=bms,
            )
            self.assertEqual(code, 202)
            self.assertIsNone(err)
            assert job is not None
            self.assertEqual(job["phase"], "submit_pending")

            # Duplicate enqueue while active -> 409 already_in_flight
            _, err, code = mgr.enqueue_from_harvest(
                competition="santa-2026",
                run_id="b--santa-r4",
                candidate_id="t10-2",
                harvest_queue=hq,
                benchmarks=bms,
            )
            self.assertEqual(code, 409)
            self.assertEqual(err, "already_in_flight")

            # Step 1: submit_pending -> score_wait
            self.assertEqual(mgr.step_active_jobs_once(), 1)
            j1 = mgr.get_job(job["job_id"])
            assert j1 is not None
            self.assertEqual(j1["phase"], "score_wait")
            self.assertEqual(j1["submission_ref"], "555001")
            self.assertEqual(scored_comps, [])

            # Step 2: score_wait -> scored + triggers on_job_scored callback
            self.assertEqual(mgr.step_active_jobs_once(), 1)
            j2 = mgr.get_job(job["job_id"])
            assert j2 is not None
            self.assertEqual(j2["phase"], "scored")
            self.assertAlmostEqual(j2["public_score"], 126629.0)
            self.assertEqual(scored_comps, ["santa-2026"])
            self.assertEqual(step_calls, ["submit_pending", "score_wait"])

            # Duplicate after scored -> 409 already_submitted
            _, err, code = mgr.enqueue_from_harvest(
                competition="santa-2026",
                run_id="b--santa-r4",
                candidate_id="t10-2",
                harvest_queue=hq,
                benchmarks=bms,
            )
            self.assertEqual(code, 409)
            self.assertEqual(err, "already_submitted")

            # Persisted jobs reload cleanly from disk
            mgr2 = HarvestSubmitManager(
                jobs_path=jobs_file,
                staging_root=root / "staging",
                start_background=False,
            )
            reloaded = mgr2.get_job(job["job_id"])
            assert reloaded is not None
            self.assertEqual(reloaded["phase"], "scored")
            self.assertEqual(reloaded["submission_ref"], "555001")

    def test_transient_worker_ssl_error_during_score_wait_and_non_transient_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs_file = root / "harvest_jobs.json"
            sub_csv = root / "gemma.zip"
            sub_csv.write_bytes(b"PK\x05\x06" + b"\x00" * 18)

            observed_settings = []
            responses = [
                {"ok": False, "error": "SSLError: HTTPSConnectionPool(host='api.kaggle.com', port=443): EOF (/v1/security.OAuthService/IntrospectToken)"},
                {"ok": True, "item": {"phase": "score_wait", "submission_status": "SubmissionStatus.PENDING", "last_transient_error": None}},
                {"ok": False, "error": "RuntimeError: Kaggle scoring error: Invalid submission format"},
            ]

            def fake_worker(*, payload, **_kw):
                observed_settings.append(dict(payload["settings"]))
                return responses.pop(0)

            jobs_file.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "updated_epoch": 1000.0,
                        "jobs": {
                            "hv-test-1": {
                                "job_id": "hv-test-1",
                                "key": "gemma-4-developer-agent::r8:1::abcd",
                                "competition": "gemma-4-developer-agent",
                                "run_id": "run-gemma-r8",
                                "run_name": "gemma4-r8",
                                "candidate_id": "r8:1",
                                "tier": "pending_verify",
                                "mode": "direct_file",
                                "is_kernels_only": False,
                                "artifact_path": str(sub_csv),
                                "artifact_fingerprint": "abcd",
                                "submission_csv": str(sub_csv),
                                "bundle_dir": "",
                                "submission_filename": "submission.zip",
                                "staging_run_dir": str(root / "staging" / "hv-test-1" / "run"),
                                "kaggle_owner": "zhitaoz",
                                "phase": "score_wait",
                                "submission_ref": "59217011",
                                "submission_status": "SubmissionStatus.PENDING",
                                "submit_attempted": True,
                                "quota_consumed": True,
                                "created_epoch": 900.0,
                                "updated_epoch": 1000.0,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            t_now = 1100.0
            mgr = HarvestSubmitManager(
                jobs_path=jobs_file,
                staging_root=root / "staging",
                worker_runner=fake_worker,
                clock=lambda: t_now,
                start_background=False,
            )

            # 1) Transient SSLError during score_wait stays in score_wait and records last_transient_error
            self.assertEqual(mgr.step_active_jobs_once(), 1)
            self.assertEqual(observed_settings[-1]["max_score_wait_seconds"], 0)
            j1 = mgr.get_job("hv-test-1")
            assert j1 is not None
            self.assertEqual(j1["phase"], "score_wait")
            self.assertIn("SSLError", j1["last_transient_error"] or "")
            self.assertIsNone(j1["error"])

            # 2) Subsequent ok=True poll clears last_transient_error
            t_now = 1200.0
            self.assertEqual(mgr.step_active_jobs_once(), 1)
            j2 = mgr.get_job("hv-test-1")
            assert j2 is not None
            self.assertEqual(j2["phase"], "score_wait")
            self.assertIsNone(j2["last_transient_error"])

            # 3) Non-transient error still marks failed
            t_now = 1300.0
            self.assertEqual(mgr.step_active_jobs_once(), 1)
            j3 = mgr.get_job("hv-test-1")
            assert j3 is not None
            self.assertEqual(j3["phase"], "failed")
            self.assertIn("Invalid submission format", j3["error"] or "")


if __name__ == "__main__":
    unittest.main()
