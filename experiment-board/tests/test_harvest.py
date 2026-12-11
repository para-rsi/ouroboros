"""Unit tests for PIN-protected Harvest one-click submission manager & artifact staging."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest import mock
import zipfile
from pathlib import Path

from board.config import BoardConfig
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

    def test_stage_native_zip_and_direct_file_rename_from_config_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1) Native .zip (delivery-submission.zip with .kmb) + parent CONFIG.json -> submission.zip
            run_dir = root / "quantum-r10"
            cand_dir = run_dir / "run" / "candidates" / "public-component-screen-1"
            cand_dir.mkdir(parents=True)
            (run_dir / "CONFIG.json").write_text(
                json.dumps({"mid_submissions": {"submission_filename": "submission.zip"}}),
                encoding="utf-8",
            )
            q_zip = cand_dir / "delivery-submission.zip"
            with zipfile.ZipFile(q_zip, "w") as zf:
                zf.writestr("circuit_01.kmb", b"KMB01")
                zf.writestr("circuit_02.kmb", b"KMB02")
            orig_bytes = q_zip.read_bytes()

            st_cfg = stage_harvest_artifact(q_zip, is_kernels_only=False, staging_dir=root / "s_cfg")
            staged_cfg = Path(st_cfg["submission_csv"])
            self.assertEqual(st_cfg["mode"], "direct_file")
            self.assertEqual(st_cfg["submission_filename"], "submission.zip")
            self.assertEqual(staged_cfg.name, "submission.zip")
            self.assertEqual(staged_cfg.parent.resolve(), (root / "s_cfg").resolve())
            self.assertEqual(staged_cfg.read_bytes(), orig_bytes)
            self.assertTrue(q_zip.is_file())
            self.assertEqual(q_zip.read_bytes(), orig_bytes)

            # 2) delivery-submission.zip WITHOUT CONFIG.json -> fallback rename to submission.zip
            no_cfg_dir = root / "no-cfg"
            no_cfg_dir.mkdir(parents=True)
            fb_zip = no_cfg_dir / "delivery-submission.zip"
            with zipfile.ZipFile(fb_zip, "w") as zf:
                zf.writestr("circuit_01.kmb", b"KMB_FALLBACK")
            st_fb = stage_harvest_artifact(fb_zip, is_kernels_only=False, staging_dir=root / "s_fb")
            staged_fb = Path(st_fb["submission_csv"])
            self.assertEqual(st_fb["submission_filename"], "submission.zip")
            self.assertEqual(staged_fb.name, "submission.zip")
            self.assertEqual(staged_fb.parent.resolve(), (root / "s_fb").resolve())
            self.assertEqual(staged_fb.read_bytes(), fb_zip.read_bytes())

            # 3) Path traversal in CONFIG.json submission_filename is clamped to staging_dir basename
            trav_dir = root / "trav-run"
            trav_cand = trav_dir / "cand"
            trav_cand.mkdir(parents=True)
            (trav_dir / "CONFIG.json").write_text(
                json.dumps({"mid_submissions": {"submission_filename": "../../escape/submission.zip"}}),
                encoding="utf-8",
            )
            trav_zip = trav_cand / "delivery-submission.zip"
            with zipfile.ZipFile(trav_zip, "w") as zf:
                zf.writestr("a.kmb", b"K")
            st_trav = stage_harvest_artifact(trav_zip, is_kernels_only=False, staging_dir=root / "s_trav")
            staged_trav = Path(st_trav["submission_csv"]).resolve()
            self.assertEqual(staged_trav.parent, (root / "s_trav").resolve())
            self.assertEqual(staged_trav.name, "submission.zip")

            # 4) Non-zip direct file with matching suffix in CONFIG.json -> staged copy with target basename
            pq_run = root / "climx-r1"
            pq_cand = pq_run / "run" / "cand-1"
            pq_cand.mkdir(parents=True)
            (pq_run / "CONFIG.json").write_text(
                json.dumps({"mid_submissions": {"submission_filename": "submission.parquet"}}),
                encoding="utf-8",
            )
            pq_file = pq_cand / "delivery-submission.parquet"
            pq_file.write_bytes(b"PAR1DATA")
            st_pq = stage_harvest_artifact(pq_file, is_kernels_only=False, staging_dir=root / "s_pq")
            staged_pq = Path(st_pq["submission_csv"])
            self.assertEqual(st_pq["submission_filename"], "submission.parquet")
            self.assertEqual(staged_pq.name, "submission.parquet")
            self.assertEqual(staged_pq.parent.resolve(), (root / "s_pq").resolve())
            self.assertEqual(staged_pq.read_bytes(), b"PAR1DATA")
            self.assertTrue(pq_file.is_file())

            # 5) Wrapper delivery.zip containing submission.csv remains unchanged (extracts inner CSV)
            wrap_zip = root / "wrapper_delivery.zip"
            with zipfile.ZipFile(wrap_zip, "w") as zf:
                zf.writestr("dev_oof.csv", "id,oof\n1,0.1\n")
                zf.writestr("submission.csv", "id,pred\n1,0.77\n")
            st_wrap = stage_harvest_artifact(wrap_zip, is_kernels_only=False, staging_dir=root / "s_wrap")
            self.assertEqual(st_wrap["submission_filename"], "submission.csv")
            self.assertIn("0.77", Path(st_wrap["submission_csv"]).read_text(encoding="utf-8"))

    def test_failed_unconsumed_job_does_not_block_resubmit_and_passes_staged_zip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs_file = root / "harvest_jobs.json"
            run_dir = root / "quantum-r10"
            cand_dir = run_dir / "run" / "candidates" / "public-component-screen-1"
            cand_dir.mkdir(parents=True)
            (run_dir / "CONFIG.json").write_text(
                json.dumps({"mid_submissions": {"submission_filename": "submission.zip"}}),
                encoding="utf-8",
            )
            q_zip = cand_dir / "delivery-submission.zip"
            with zipfile.ZipFile(q_zip, "w") as zf:
                zf.writestr("c0.kmb", b"KMB0")

            seen_payloads = []

            def fake_worker(*, payload, **_kw):
                seen_payloads.append(payload)
                item = dict(payload["item"])
                item["phase"] = "score_wait"
                item["submission_ref"] = "600123"
                item["quota_consumed"] = True
                return {"ok": True, "item": item}

            # Seed a prior failed job with quota_consumed=False (matching hv-1796539274-6e2057)
            from board.late_writeback import _bundle_fp_and_diff

            fp = _bundle_fp_and_diff(q_zip)["artifact_fingerprint"]
            jobs_file.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "updated_epoch": 1796539371.0,
                        "jobs": {
                            "hv-1796539274-6e2057": {
                                "job_id": "hv-1796539274-6e2057",
                                "key": f"google-verifiable-quantum-circuit-compilation::public-component-screen:1::{fp[:10]}",
                                "competition": "google-verifiable-quantum-circuit-compilation",
                                "run_id": "rsi-competition-20261126--wave-20261204-quantum-r10--b75c7b",
                                "run_name": "wave-20261204/quantum-r10",
                                "candidate_id": "public-component-screen:1",
                                "tier": "confirmed",
                                "mode": "direct_file",
                                "is_kernels_only": False,
                                "artifact_path": str(q_zip),
                                "artifact_fingerprint": fp,
                                "submission_csv": str(q_zip),
                                "bundle_dir": "",
                                "submission_filename": "delivery-submission.zip",
                                "staging_run_dir": str(root / "staging" / "hv-old" / "run"),
                                "kaggle_owner": "zhitaoz",
                                "phase": "failed",
                                "quota_consumed": False,
                                "error": '400 Submission files must be named "submission.zip"',
                                "created_epoch": 1796539274.0,
                                "updated_epoch": 1796539371.0,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            mgr = HarvestSubmitManager(
                jobs_path=jobs_file,
                staging_root=root / "staging",
                worker_runner=fake_worker,
                clock=lambda: 1796540000.0,
                start_background=False,
            )

            hq = {
                "confirmed": [
                    {
                        "competition": "google-verifiable-quantum-circuit-compilation",
                        "run_id": "rsi-competition-20261126--wave-20261204-quantum-r10--b75c7b",
                        "run_name": "wave-20261204/quantum-r10",
                        "candidate_id": "public-component-screen:1",
                        "artifact_path": str(q_zip),
                        "is_kernels_only": False,
                        "direction": "max",
                        "public_score": 33.62644,
                        "primary_public": 33.40513,
                    }
                ],
                "pending_verify": [],
            }
            bms = {
                "google-verifiable-quantum-circuit-compilation": {
                    "ended": False,
                    "kernels_only": False,
                    "direction": "max",
                    "primary_public": 33.40513,
                    "submission_quota": {"remaining_today": 5, "daily_limit": 5},
                }
            }

            # Re-submitting with retry=False must NOT be blocked by the prior failed(quota_consumed=False) job
            job, err, code = mgr.enqueue_from_harvest(
                competition="google-verifiable-quantum-circuit-compilation",
                run_id="rsi-competition-20261126--wave-20261204-quantum-r10--b75c7b",
                candidate_id="public-component-screen:1",
                harvest_queue=hq,
                benchmarks=bms,
                retry=False,
            )
            self.assertEqual(code, 202)
            self.assertIsNone(err)
            assert job is not None
            self.assertEqual(job["submission_filename"], "submission.zip")
            self.assertEqual(job["phase"], "submit_pending")

            # Worker receives staged submission.zip path (basename == "submission.zip")
            self.assertEqual(mgr.step_active_jobs_once(), 1)
            self.assertEqual(len(seen_payloads), 1)
            staged_sent = Path(seen_payloads[0]["item"]["submission_csv"])
            self.assertEqual(staged_sent.name, "submission.zip")
            self.assertTrue(staged_sent.is_file())
            self.assertEqual(seen_payloads[0]["settings"]["submission_filename"], "submission.zip")

    def test_terminal_job_cleans_up_staging_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            csv_file = root / "submission.csv"
            csv_file.write_text("id,y\n1,0.5\n", encoding="utf-8")

            def fake_worker(**kwargs):
                item = dict(kwargs["payload"]["item"])
                item["phase"] = "scored"
                item["public_score"] = 0.88
                return {"ok": True, "item": item}

            mgr = HarvestSubmitManager(
                jobs_path=root / "harvest_jobs.json",
                staging_root=root / "staging",
                worker_runner=fake_worker,
                clock=lambda: 1796541000.0,
                start_background=False,
            )
            hq = {
                "confirmed": [
                    {
                        "competition": "demo-comp",
                        "run_id": "demo-r1",
                        "run_name": "demo/r1",
                        "candidate_id": "cand-1",
                        "artifact_path": str(csv_file),
                        "is_kernels_only": False,
                        "direction": "max",
                        "public_score": 0.88,
                        "primary_public": 0.80,
                    }
                ],
                "pending_verify": [],
            }
            bms = {
                "demo-comp": {
                    "ended": False,
                    "kernels_only": False,
                    "direction": "max",
                    "primary_public": 0.80,
                    "submission_quota": {"remaining_today": 5, "daily_limit": 5},
                }
            }
            job, err, code = mgr.enqueue_from_harvest(
                competition="demo-comp",
                run_id="demo-r1",
                candidate_id="cand-1",
                harvest_queue=hq,
                benchmarks=bms,
            )
            self.assertEqual(code, 202)
            self.assertIsNone(err)
            assert job is not None
            job_staging = (root / "staging" / job["job_id"]).resolve()
            self.assertTrue(job_staging.is_dir())

            self.assertEqual(mgr.step_active_jobs_once(), 1)
            self.assertFalse(job_staging.exists())

    def test_default_kaggle_python_uses_active_rsi_system_agent_venv(self) -> None:
        expected = "/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/.venv/bin/python"

        cfg = BoardConfig()
        self.assertEqual(cfg.kaggle_python, expected)
        self.assertNotIn("eeg-route-20261111", cfg.kaggle_python)

        clean_env = {k: v for k, v in os.environ.items() if k != "RSI_BOARD_KAGGLE_PYTHON"}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            env_cfg = BoardConfig.from_env()
            self.assertEqual(env_cfg.kaggle_python, expected)
            self.assertNotIn("eeg-route-20261111", env_cfg.kaggle_python)

        override_path = "/custom/venv/bin/python"
        with mock.patch.dict(os.environ, {"RSI_BOARD_KAGGLE_PYTHON": override_path}, clear=False):
            override_cfg = BoardConfig.from_env()
            self.assertEqual(override_cfg.kaggle_python, override_path)

        with tempfile.TemporaryDirectory() as tmp:
            mgr = HarvestSubmitManager(
                jobs_path=None,
                staging_root=Path(tmp) / "staging",
                start_background=False,
            )
            self.assertEqual(mgr._kaggle_python, expected)
            self.assertNotIn("eeg-route-20261111", mgr._kaggle_python)


if __name__ == "__main__":
    unittest.main()
