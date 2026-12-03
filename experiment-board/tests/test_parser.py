"""Unit tests for board.parser."""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest

from board.discovery import DiscoveredRun, SystemdUnitInfo
from board.parser import (
    compute_effective_status,
    parse_cost_tail,
    parse_exploration_health,
    parse_research_reports,
    parse_run_detail,
    parse_run_summary,
    parse_service_env,
    read_log_tail,
    read_research_report,
)


def _write_json(path: str, obj: object) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh)


class ParserTests(unittest.TestCase):
    def test_summary_min_max_and_delivery_valid_and_public_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = os.path.join(tmp, "rsi-batch", "ob_r4_u007")
            run_dir = os.path.join(exp_dir, "run")
            pub_path = os.path.join(exp_dir, "PUBLIC_HISTORY.json")

            _write_json(
                os.path.join(run_dir, "CONFIG.json"),
                {
                    "condition": "D",
                    "u_enabled": True,
                    "started_epoch": 1000.0,
                    "inputs": {"p_version": "p013", "m_version": "m2"},
                    "selection": {"metric": "pinball_loss", "mode": "min"},
                    "budget": {"deadline_epoch": 5000.0, "gpu_seconds": 3600},
                    "mid_submissions": {
                        "enabled": True,
                        "competition": "obscura",
                        "mid_cap": 5,
                        "feedback_path": pub_path,
                    },
                },
            )
            _write_json(
                os.path.join(run_dir, "STATE.json"),
                {
                    "status": "running",
                    "phase": "research",
                    "revision": 3,
                    "tasks": {
                        "baseline-0": {"status": "completed", "family": "baseline"},
                        "t1": {"status": "running", "family": "tree", "pid": os.getpid()},
                    },
                    "candidates": [
                        {
                            "id": "baseline-0",
                            "source": "host_qualified_startpoint",
                            "family": "baseline",
                            "return": {
                                "saved_epoch": 1010.0,
                                "evaluation": {"results": {"valid": True, "pinball_loss": 1.25}},
                                "delivery_validation": {"valid": True},
                            },
                        },
                        {
                            "id": "t1:1",
                            "task_id": "t1",
                            "return": {
                                "saved_epoch": 1100.0,
                                "evaluation": {"results": {"valid": True, "pinball_loss": 0.95}},
                                "delivery_validation": {"valid": False},
                            },
                        },
                        {
                            "id": "t1:2",
                            "task_id": "t1",
                            "return": {
                                "saved_epoch": 1200.0,
                                "evaluation": {"results": {"valid": True, "pinball_loss": 1.05}},
                                "delivery_validation": {"valid": True},
                            },
                        },
                    ],
                },
            )
            _write_json(
                os.path.join(run_dir, "live", "COST.json"),
                {
                    "spent": {"model_requests": 12, "input_tokens": 5000, "output_tokens": 400, "cost_usd": 1.25},
                    "remaining": {"seconds": 3000.0},
                    "gpu_job_wall": {"limit_seconds": 3600, "charged_seconds": 600.0, "reserved_seconds": 0},
                },
            )
            _write_json(
                os.path.join(run_dir, "live", "MID_FEEDBACK.json"),
                {
                    "used_mid": 1,
                    "max_mid": 5,
                    "items": [
                        {"submission_ref": "sub-1", "public_score": 1.18, "updated_epoch": 1150.0},
                    ],
                },
            )
            _write_json(
                pub_path,
                {
                    "items": [
                        {"submission_ref": "sub-1", "public_score": 1.15, "updated_epoch": 1160.0},
                        {"submission_ref": "sub-2", "public_score": 1.09, "updated_epoch": 1250.0},
                    ]
                },
            )

            disc = DiscoveredRun(
                run_id="rsi-batch--ob_r4_u007",
                run_dir=run_dir,
                exp_dir=exp_dir,
                batch="rsi-batch",
                name="ob_r4_u007",
            )
            summary = parse_run_summary(disc, now=2000.0)
            self.assertEqual(summary["competition"], "obscura")
            self.assertEqual(summary["metric_mode"], "min")
            self.assertEqual(summary["baseline_score"], 1.25)
            self.assertEqual(summary["best_local_score"], 0.95)
            self.assertEqual(summary["best_deliverable_score"], 1.05)
            self.assertAlmostEqual(summary["delta_vs_baseline"], 0.30, places=6)
            self.assertTrue(summary["has_non_baseline_deliverable_gain"])
            self.assertEqual(summary["public_submissions_count"], 2)
            self.assertEqual(summary["best_public_score"], 1.09)
            self.assertEqual(summary["effective_status"], "running")

    def test_service_env_strips_secrets_and_urls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_json(
                os.path.join(tmp, "SERVICE_ENV.json"),
                {
                    "OPENAI_API_KEY": "sk-secret-do-not-leak",
                    "RSI_SEARCH_TOKEN": "tok-secret",
                    "HTTP_PROXY": "http://127.0.0.1:17891",
                    "RSI_GPU_REMOTE_LABEL": "gpu52",
                    "RSI_GPU_ALLOWED_INDICES": "0,2",
                    "RSI_GPU_REMOTE_POOLS": json.dumps(
                        {
                            "gpu52": {
                                "host": "zengzhitao@172.28.4.52",
                                "base": "/mnt/disk3/secret/path",
                                "indices": [0, 2],
                                "shared_workspace": True,
                            }
                        }
                    ),
                },
            )
            parsed = parse_service_env(tmp)
            serialized = json.dumps(parsed)
            self.assertNotIn("sk-secret", serialized)
            self.assertNotIn("tok-secret", serialized)
            self.assertNotIn("17891", serialized)
            self.assertNotIn("zengzhitao@172.28.4.52", serialized)
            self.assertNotIn("/mnt/disk3", serialized)
            self.assertEqual(parsed["remote_label"], "gpu52")
            self.assertEqual(parsed["allowed_indices"], [0, 2])
            self.assertEqual(parsed["remote_pools"]["gpu52"]["indices"], [0, 2])

    def test_large_cost_json_tail_slicing_performance_and_http_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cost_path = os.path.join(tmp, "COST.json")
            filler_pad = "x" * 1024
            with open(cost_path, "w", encoding="utf-8") as fh:
                fh.write('{"schema_version": 1, "model_requests": 33000, "input_tokens": 9999, "output_tokens": 111, "requests": [')
                # Write > 34 MB of synthetic request history
                for idx in range(1, 32000):
                    if idx > 1:
                        fh.write(",")
                    fh.write(
                        json.dumps(
                            {
                                "index": idx,
                                "owner": "exec-1",
                                "started_epoch": 1000.0 + idx,
                                "finished": True,
                                "http_status": 200,
                                "pad": filler_pad,
                            }
                        )
                    )
                for offset, code in enumerate([200, 429, 502, 429], start=32000):
                    fh.write(",")
                    fh.write(
                        json.dumps(
                            {
                                "index": offset,
                                "owner": "director-2",
                                "started_epoch": 40000.0 + offset,
                                "ended_epoch": 40001.0 + offset,
                                "finished": True,
                                "http_status": code,
                                "model": "gpt-6.2-astra",
                            }
                        )
                    )
                fh.write(']}')

            self.assertGreater(os.path.getsize(cost_path), 34 * 1024 * 1024)
            t0 = time.monotonic()
            tail_info = parse_cost_tail(cost_path, tail_bytes=262144)
            elapsed = time.monotonic() - t0

            self.assertLess(elapsed, 0.5)
            self.assertEqual(tail_info["head_stats"]["model_requests"], 33000)
            self.assertEqual(tail_info["recent_error_count"], 3)
            self.assertTrue(tail_info["latest_request_error"])
            self.assertEqual(len(tail_info["recent_http_errors"]), 3)

    def test_corrupt_state_falls_back_to_previous_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = os.path.join(tmp, "rsi-batch", "exp1", "run")
            os.makedirs(run_dir)
            _write_json(os.path.join(run_dir, "CONFIG.json"), {"selection": {"metric": "auc", "mode": "max"}})
            with open(os.path.join(run_dir, "STATE.json"), "w", encoding="utf-8") as fh:
                fh.write('{"status": "running", "broken": ')

            disc = DiscoveredRun(
                run_id="rsi-batch--exp1",
                run_dir=run_dir,
                exp_dir=os.path.dirname(run_dir),
                batch="rsi-batch",
                name="exp1",
            )
            prev = {"run_id": disc.run_id, "best_local_score": 0.88, "effective_status": "running"}
            res = parse_run_summary(disc, now=2000.0, prev_summary=prev)
            self.assertEqual(res["best_local_score"], 0.88)
            self.assertIn("JSON decode error", res["parse_warning"])

            # Without prev_summary, returns degraded placeholder rather than raising
            degraded = parse_run_summary(disc, now=2000.0, prev_summary=None)
            self.assertEqual(degraded["effective_status"], "unknown")
            self.assertIn("JSON decode error", degraded["parse_warning"])

    def test_effective_status_crashed_and_closeout_and_receipt_timestamp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = os.path.join(tmp, "rsi-b", "exp")
            run_dir = os.path.join(exp_dir, "run")
            receipt_path = os.path.join(run_dir, "evaluations", "c1", "RECEIPT.json")
            _write_json(receipt_path, {"ok": True})
            os.utime(receipt_path, (1500.0, 1500.0))

            _write_json(os.path.join(run_dir, "CONFIG.json"), {"selection": {"metric": "auc", "mode": "max"}})
            _write_json(
                os.path.join(run_dir, "STATE.json"),
                {
                    "status": "running",
                    "phase": "closeout",
                    "director": {"pid": 999999},
                    "candidates": [
                        {
                            "id": "c1",
                            "task_id": "t1",
                            "return": {
                                "host_evaluation": receipt_path,
                                "evaluation": {"results": {"valid": True, "auc": 0.91}},
                                "delivery_validation": {"valid": True},
                            },
                        }
                    ],
                },
            )
            sd_active = SystemdUnitInfo(
                unit_name="rsi-exp.service",
                description="exp",
                active_state="active",
                sub_state="running",
                main_pid=123,
                working_directory=exp_dir,
                active_enter_ts="",
                inactive_enter_ts="",
                active_enter_epoch=None,
                run_dir=run_dir,
            )
            disc_active = DiscoveredRun("rsi-b--exp", run_dir, exp_dir, "rsi-b", "exp", systemd=sd_active)
            self.assertEqual(
                compute_effective_status({"status": "running", "phase": "closeout"}, disc_active, 1000.0, 2000.0),
                "closeout",
            )

            sd_dead = SystemdUnitInfo(
                unit_name="rsi-exp.service",
                description="exp",
                active_state="inactive",
                sub_state="dead",
                main_pid=None,
                working_directory=exp_dir,
                active_enter_ts="",
                inactive_enter_ts="",
                active_enter_epoch=None,
                run_dir=run_dir,
            )
            disc_dead = DiscoveredRun("rsi-b--exp", run_dir, exp_dir, "rsi-b", "exp", systemd=sd_dead)
            self.assertEqual(
                compute_effective_status(
                    {"status": "running", "director": {"pid": 999999}},
                    disc_dead,
                    1000.0,
                    2000.0,
                    pid_checker=lambda _: False,
                ),
                "crashed",
            )

            summary = parse_run_summary(disc_active, now=2000.0)
            detail = parse_run_detail(disc_active, summary)
            self.assertEqual(detail["candidates"][0]["timestamp_source"], "receipt_mtime")
            self.assertAlmostEqual(detail["candidates"][0]["timestamp_epoch"], 1500.0, places=1)

            log_res, err = read_log_tail(disc_active, "bad", 10)
            self.assertIsNone(log_res)
            self.assertEqual(err, "invalid_log_source")

    def test_competition_profile_board_goal_mid_dedup_qd_lineage_routing_and_waiters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = os.path.join(tmp, "rsi-comp", "ntl_comp_r1")
            run_dir = os.path.join(exp_dir, "run")
            os.makedirs(os.path.join(run_dir, "inputs"), exist_ok=True)
            os.makedirs(os.path.join(run_dir, "live", "board"), exist_ok=True)

            with open(os.path.join(run_dir, "inputs", "GOAL.md"), "w", encoding="utf-8") as fh:
                fh.write("# Goal\nBeat 0.724 public LB on Name That LLM.\n")

            with open(os.path.join(run_dir, "live", "board", "BOARD.md"), "w", encoding="utf-8") as fh:
                fh.write(
                    "# Shared Progress Board (BOARD.md)\n\n"
                    "| candidate | line | status | local_dev | real_LB | summary | workspace |\n"
                    "|---|---|---|---:|---:|---|---|\n"
                    "| t0-baseline | baseline | ready | - | 0.724000 | Live open-source SOTA startpoint | /tmp/startpoint |\n"
                    "| t1:2 | line-a | completed | 0.710000 | 0.735000 | Rerank fusion beats SOTA | /tmp/ws-t1 |\n"
                )

            _write_json(
                os.path.join(exp_dir, "SERVICE_ENV.json"),
                {
                    "RSI_GPU_POOL_POLICY": "/mnt/disk3/zengzhitao/rsi-gpu-pool/policy.json",
                    "RSI_GPU_REMOTE_LABEL": "gpu52",
                    "RSI_GPU_ALLOWED_INDICES": "0,1",
                },
            )
            _write_json(
                os.path.join(exp_dir, "gpu-sched.json"),
                {
                    "reservations": {},
                    "waiters": {
                        "job-fresh": {
                            "job_id": "job-fresh",
                            "queued_epoch": 1880.0,
                            "heartbeat_epoch": 1990.0,
                            "mib": 24576,
                            "host": "gpu52",
                            "hosts": ["gpu52", "gpu81"],
                            "resource_owner": "t2",
                        },
                        "job-stale": {
                            "job_id": "job-stale",
                            "queued_epoch": 1000.0,
                            "heartbeat_epoch": 1200.0,
                            "mib": 24576,
                            "host": "gpu52",
                        },
                    },
                },
            )
            _write_json(
                os.path.join(run_dir, "CONFIG.json"),
                {
                    "profile": "competition",
                    "condition": "C",
                    "started_epoch": 1500.0,
                    "selection": {"metric": "balanced_acc", "mode": "max"},
                    "mid_submissions": {
                        "enabled": True,
                        "competition": "name-that-llm",
                        "is_kernels_only": True,
                        "auto_calibrate_t0": True,
                        "submission_filename": "submission.parquet",
                        "mid_cap": 4,
                    },
                },
            )
            _write_json(
                os.path.join(run_dir, "STATE.json"),
                {
                    "status": "running",
                    "phase": "research",
                    "mid_public_scores": {"t1::t1:2": 0.735},
                    "tasks": {
                        "t1": {"status": "completed", "family": "rerank"},
                        "t2": {"status": "running", "family": "lora", "pid": os.getpid()},
                    },
                    "candidates": [
                        {
                            "id": "t0-baseline",
                            "task_id": "t0-baseline",
                            "family": "baseline",
                            "return": {
                                "saved_epoch": 1510.0,
                                "evaluation": {"results": {"valid": True, "balanced_acc": 0.700, "sparse_slice": 0.65}},
                                "delivery_validation": {"valid": True, "results": {"kernel_sources": 10, "dataset_sources": 27, "model_sources": 9}},
                            },
                        },
                        {
                            "id": "t1:1",
                            "task_id": "t1",
                            "family": "rerank",
                            "code_parent_candidate_id": "t0-baseline",
                            "return": {
                                "saved_epoch": 1600.0,
                                "evaluation": {"results": {"valid": True, "balanced_acc": 0.850, "sparse_slice": 0.62}},
                                "delivery_validation": {"valid": True},
                            },
                        },
                        {
                            "id": "t1:2",
                            "task_id": "t1",
                            "family": "rerank",
                            "code_parent_candidate_id": "t1:1",
                            "return": {
                                "saved_epoch": 1700.0,
                                "evaluation": {"results": {"valid": True, "balanced_acc": 0.710, "sparse_slice": 0.78}},
                                "delivery_validation": {"valid": True},
                            },
                        },
                    ],
                },
            )
            _write_json(
                os.path.join(run_dir, "live", "MID_FEEDBACK.json"),
                {
                    "used_mid": 2,
                    "max_mid": 4,
                    "quota": {"daily_limit": 5, "used_today": 2, "remaining_today": 3, "is_kernels_only": True},
                    "items": [
                        {
                            "task_id": "t0-baseline",
                            "candidate": "t0-baseline",
                            "phase": "scored",
                            "submission_ref": "90001",
                            "public_score": 0.724,
                            "skip_dataset_push": True,
                            "bundle_fingerprint": "abcdef1234567890",
                            "updated_epoch": 1550.0,
                        },
                        {
                            "task_id": "t1",
                            "candidate": "t1:2",
                            "phase": "scored",
                            "submission_ref": "90002",
                            "public_score": 0.735,
                            "has_custom_payload": True,
                            "bundle_fingerprint": "fedcba9876543210",
                            "updated_epoch": 1750.0,
                        },
                        {
                            "task_id": "t2",
                            "candidate": "t2:1",
                            "phase": "deduped_existing",
                            "deduped_from": "t1::t1:2",
                            "public_score": 0.735,
                            "quota_consumed": False,
                            "bundle_fingerprint": "fedcba9876543210",
                            "updated_epoch": 1800.0,
                        },
                    ],
                },
            )
            _write_json(
                os.path.join(run_dir, "COST.json"),
                {
                    "model_requests": 3,
                    "requests": [
                        {
                            "index": 1,
                            "owner": "director",
                            "model": "gpt-6.2-sol",
                            "upstream": "codex_subscription",
                            "http_status": 200,
                            "finished": True,
                            "started_epoch": 1600.0,
                            "ended_epoch": 1612.0,
                            "usage": {
                                "input_tokens": 10000,
                                "output_tokens": 500,
                                "input_tokens_details": {"cached_tokens": 9500},
                                "output_tokens_details": {"reasoning_tokens": 200},
                            },
                        },
                        {
                            "index": 2,
                            "owner": "t1",
                            "model": "gpt-6.2-sol",
                            "upstream": "codex_subscription",
                            "http_status": 200,
                            "finished": True,
                            "started_epoch": 1650.0,
                            "ended_epoch": 1670.0,
                            "usage": {
                                "input_tokens": 10000,
                                "output_tokens": 500,
                                "input_tokens_details": {"cached_tokens": 9000},
                                "output_tokens_details": {"reasoning_tokens": 300},
                            },
                        },
                        {
                            "index": 3,
                            "owner": "t2",
                            "model": "deepseek-v4",
                            "upstream": "fallback",
                            "http_status": 200,
                            "finished": True,
                            "started_epoch": 1700.0,
                            "ended_epoch": 1705.0,
                            "usage": {"input_tokens": 2000, "output_tokens": 100},
                        },
                    ],
                },
            )

            disc = DiscoveredRun("rsi-comp--ntl_comp_r1", run_dir, exp_dir, "rsi-comp", "ntl_comp_r1")
            summary = parse_run_summary(disc, now=2000.0)
            detail = parse_run_detail(disc, summary)

            self.assertEqual(summary["profile"], "competition")
            self.assertTrue(summary["has_shared_board"])
            self.assertTrue(summary["gpu_binding"]["dynamic_gpu_pool"])
            self.assertEqual(len(summary["gpu_waiters"]), 1)
            self.assertEqual(summary["gpu_waiters"][0]["job_id"], "job-fresh")
            self.assertEqual(summary["submission_filename"], "submission.parquet")
            self.assertEqual(summary["mid_deduped_saved"], 1)
            self.assertAlmostEqual(summary["t0_public_score"], 0.724)
            self.assertTrue(summary["has_public_gain_over_t0"])
            # Dual-ruler choose_best: t1:2 (LB 0.735, dev 0.710) outranks t1:1 (no LB, dev 0.850)
            self.assertEqual(summary["chosen_candidate_id"], "t1:2")
            self.assertEqual(summary["routing_tail"]["subscription_count"], 2)
            self.assertEqual(summary["routing_tail"]["fallback_count"], 1)
            self.assertGreater(summary["routing_tail"]["cache_hit_pct"], 80.0)

            self.assertIn("Beat 0.724", detail["config_meta"]["goal_md"])
            self.assertEqual(len(detail["shared_board"]["rows"]), 2)
            self.assertEqual(detail["shared_board"]["rows"][1]["workspace"], "ws-t1")

            c_by_id = {c["id"]: c for c in detail["candidates"]}
            self.assertAlmostEqual(c_by_id["t1:2"]["public_score"], 0.735)
            self.assertIn("overall_best", c_by_id["t1:1"]["qd_roles"])
            self.assertIn("slice_best:sparse_slice", c_by_id["t1:2"]["qd_roles"])
            self.assertEqual(c_by_id["t0-baseline"]["children_count"], 1)
            self.assertEqual(c_by_id["t0-baseline"]["delivery_meta"]["kernel_sources"], 10)
            self.assertEqual(len(detail["routing_summary"]["by_model"]), 2)

    def test_research_reports_containment_and_exploration_health(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = os.path.join(tmp, "rsi-comp", "soil_r1")
            run_dir = os.path.join(exp_dir, "run")
            res_dir = os.path.join(run_dir, "live", "research")
            os.makedirs(res_dir, exist_ok=True)
            os.makedirs(os.path.join(run_dir, "live", "board"), exist_ok=True)

            # Secret outside research dir for traversal test
            with open(os.path.join(run_dir, "secret.md"), "w", encoding="utf-8") as fh:
                fh.write("TOP SECRET")

            with open(os.path.join(res_dir, "dr-20261129-spectral.md"), "w", encoding="utf-8") as fh:
                fh.write(
                    "# Deep Research Report\n\n"
                    "**Question**: How do mid-infrared spectral CNN ensembles beat PLS?\n\n"
                    "- Use SNV + Savitzky-Golay derivative preprocessing.\n"
                )
            with open(os.path.join(run_dir, "live", "board", "BOARD.md"), "w", encoding="utf-8") as fh:
                fh.write(
                    "# Board\n"
                    "status: PRINCIPLE_COLLAPSE anchor_no_gain_streak=3 gap_to_sota=0.042\n"
                )

            reports = parse_research_reports(run_dir)
            self.assertEqual(len(reports), 1)
            self.assertEqual(reports[0]["filename"], "dr-20261129-spectral.md")
            self.assertIn("mid-infrared spectral CNN", reports[0]["title"])

            disc = DiscoveredRun("rsi-comp--soil_r1", run_dir, exp_dir, "rsi-comp", "soil_r1")
            doc, err = read_research_report(disc, "dr-20261129-spectral.md")
            self.assertIsNone(err)
            assert doc is not None
            self.assertIn("Savitzky-Golay", doc["content"])
            self.assertFalse(doc["truncated"])

            # Path traversal and non-.md filenames rejected
            for bad in ("../secret.md", "../../etc/passwd", "sub/a.md", "notes.txt", ""):
                bad_doc, bad_err = read_research_report(disc, bad)
                self.assertIsNone(bad_doc)
                self.assertEqual(bad_err, "invalid_research_filename")

            miss_doc, miss_err = read_research_report(disc, "does-not-exist.md")
            self.assertIsNone(miss_doc)
            self.assertEqual(miss_err, "report_not_found")

            state = {
                "tasks": {
                    "baseline-0": {"family": "baseline"},
                    "t1": {"family": "cnn", "deanchor": True, "evidence_refs": ["live/research/dr-20261129-spectral.md"]},
                    "t2": {"family": "lgbm", "deanchor": False, "hypothesis": "tune anchor"},
                }
            }
            cand_info = {
                "metric_mode": "min",
                "baseline_score": 0.50,
                "candidates": [
                    {"id": "baseline-0", "is_baseline": True, "deanchored": False, "delivery_valid": True, "score": 0.50},
                    {"id": "t1:1", "is_baseline": False, "deanchored": True, "delivery_valid": True, "score": 0.44},
                    {"id": "t1:2", "is_baseline": False, "deanchored": True, "delivery_valid": True, "score": 0.52},
                ],
            }
            eh = parse_exploration_health(run_dir, state, cand_info)
            self.assertEqual(eh["total_nb_tasks"], 2)
            self.assertEqual(eh["deanchor_tasks"], 1)
            self.assertEqual(eh["deanchor_candidates"], 2)
            self.assertEqual(eh["deanchor_beat_baseline"], 1)
            self.assertEqual(eh["research_cited_tasks"], 1)
            self.assertEqual(eh["anchor_no_gain_streak"], 3)
            self.assertTrue(eh["principle_collapse"])
            self.assertAlmostEqual(eh["remaining_gap"], 0.042, places=6)


if __name__ == "__main__":
    unittest.main()
