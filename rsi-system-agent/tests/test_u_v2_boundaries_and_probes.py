"""Regression tests for U v2:
1. L1/L2/L3/L4 TCB boundary separation (`tcb_gate.py` is self-protected L3 immutable under all scopes).
2. New F-15..F-19 probes (GPU scheduler FileExistsError / queued_workspace_busy in run/gpu-workspaces,
   0ms silent remote-GPU death, stale sched leases, delivery contract mismatch, merge slot tax,
   director context bloat, MID quota/stall).
3. Cross-competition CV <-> LB calibration, reversal detection, ACCOUNT_SYNC_TODO, generalized u2/ROI audit,
   live `watch`, and one-shot `wave-pack`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

from rsi_agent import tcb_gate, u_sys


class UV2BoundariesAndProbesTests(unittest.TestCase):
    def test_l1_l2_l3_tcb_separation_and_self_protection(self):
        # L1 allows newly unblocked role prompts, memory, launch script, and mutable u_sys probes
        l1_ok = tcb_gate.check_tcb_boundary([
            "integrations/kaggle-auto/competition_director_role.md",
            "integrations/kaggle-auto/competition_executor_role.md",
            "integrations/kaggle-auto/u_sys.py",
            "integrations/kaggle-auto/u_sys_telemetry.py",
            "integrations/kaggle-auto/director_ranking.py",
            "memory/competition/INDEX.md",
            "scripts/launch_competition_rsi.py",
            "skills/rsi-agent-competition-u2/skills/comp-postmortem-review/SKILL.md",
            "tests/test_u_v2_boundaries_and_probes.py",
        ], scope="agent_l1")
        self.assertTrue(l1_ok["passed"], l1_ok)
        self.assertEqual(l1_ok["review_level"], "L1_STANDARD_PROMOTE")

        # L3 tcb_gate.py itself is NEVER mutable under L1 OR L2!
        for sc in ("agent_l1", "host_ops_l2"):
            bad = tcb_gate.check_tcb_boundary([
                "integrations/kaggle-auto/tcb_gate.py",
                "score_dev.py",
                "delivery_validate.py",
                "integrations/kaggle-auto/director_budget.py",
                "integrations/kaggle-auto/director_unregistered.py",
                "integrations/kaggle-auto/host_tools/policy.py",
                "integrations/codex/namespace.py",
                ".env",
            ], scope=sc)
            self.assertFalse(bad["passed"], f"scope={sc} should reject all L3 paths")
            self.assertEqual(len(bad["violations"]), 8)

        # L2 host_ops_l2 allows non-judge Host schedulers & mid_publisher with mandatory human diff review
        l2_ok = tcb_gate.check_tcb_boundary([
            "control/kaggle19-baseline-20261024/gpu_sched.py",
            "control/kaggle19-baseline-20261024/gpu52_job.py",
            "integrations/kaggle-auto/plugins/mid_publisher.py",
            "tests/test_gpu_dynamic_pool.py",
        ], scope="host_ops_l2")
        self.assertTrue(l2_ok["passed"], l2_ok)
        self.assertEqual(l2_ok["review_level"], "L2_MANDATORY_HUMAN_DIFF_REVIEW")

        # Default L1 still rejects Host schedulers & mid_publisher
        l1_rej = tcb_gate.check_tcb_boundary([
            "control/kaggle19-baseline-20261024/gpu_sched.py",
            "integrations/kaggle-auto/plugins/mid_publisher.py",
        ], scope="agent_l1")
        self.assertFalse(l1_rej["passed"])
        self.assertEqual(len(l1_rej["violations"]), 2)

    def test_l2_promote_updates_actual_repo_role_and_refuses_dirty_report(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            # 1) Host repo (has rsi-host) -> updates .host
            host_repo = p / "host_wt"
            host_repo.mkdir()
            subprocess.run(["git", "-C", str(host_repo), "init", "-b", "usys/host-fix"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(host_repo), "config", "user.email", "t@t.local"], check=True)
            subprocess.run(["git", "-C", str(host_repo), "config", "user.name", "T"], check=True)
            (host_repo / "rsi-host").write_text("#!/bin/sh\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(host_repo), "add", "rsi-host"], check=True)
            subprocess.run(["git", "-C", str(host_repo), "commit", "-m", "init"], check=True, capture_output=True)
            host_head = subprocess.check_output(["git", "-C", str(host_repo), "rev-parse", "HEAD"], text=True).strip()

            # 2) Agent repo under L2 (e.g. mid_publisher.py fix) -> MUST update .agent, NOT .host!
            agent_repo = p / "agent_wt"
            (agent_repo / "integrations" / "kaggle-auto" / "plugins").mkdir(parents=True)
            subprocess.run(["git", "-C", str(agent_repo), "init", "-b", "usys/mid-fix"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(agent_repo), "config", "user.email", "t@t.local"], check=True)
            subprocess.run(["git", "-C", str(agent_repo), "config", "user.name", "T"], check=True)
            (agent_repo / "integrations" / "kaggle-auto" / "plugins" / "mid_publisher.py").write_text("# fix\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(agent_repo), "add", "."], check=True)
            subprocess.run(["git", "-C", str(agent_repo), "commit", "-m", "init"], check=True, capture_output=True)
            agent_head = subprocess.check_output(["git", "-C", str(agent_repo), "rev-parse", "HEAD"], text=True).strip()

            reg = p / "PAIRED_REPOS.json"
            reg.write_text(json.dumps({
                "registered_pairs": {
                    "base": {
                        "agent": {"repository": "https://example.invalid/agent.git", "local_path": "/orig/agent", "commit": "aaa"},
                        "host": {"repository": "https://example.invalid/host.git", "local_path": "/orig/host", "commit": "bbb"},
                    }
                }
            }), encoding="utf-8")

            # Dirty verification report must be rejected even if all_gates_passed was tampered to True
            dirty_rep = p / "dirty.json"
            dirty_rep.write_text(json.dumps({"all_gates_passed": True, "clean_git_tree": False, "scope": "agent_l1", "head_commit": agent_head}), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                tcb_gate.promote_worktree(agent_repo, dirty_rep, "rel-dirty", reg, "bad", "base", apply=True)

            # Host L2 requires confirm_l2_review=True and updates .host only
            host_rep = p / "host_rep.json"
            host_rep.write_text(json.dumps({"all_gates_passed": True, "clean_git_tree": True, "scope": "host_ops_l2", "head_commit": host_head}), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                tcb_gate.promote_worktree(host_repo, host_rep, "rel-l2-host", reg, "gpu_sched fix", "base", apply=True, confirm_l2_review=False)
            res_h = tcb_gate.promote_worktree(host_repo, host_rep, "rel-l2-host", reg, "gpu_sched fix", "base", apply=True, confirm_l2_review=True)
            self.assertTrue(res_h["applied"])
            entry_h = json.loads(reg.read_text())["registered_pairs"]["rel-l2-host"]
            self.assertEqual(entry_h["host"]["commit"], host_head)
            self.assertEqual(entry_h["agent"]["commit"], "aaa")

            # Agent L2 (mid_publisher.py) updates .agent only and leaves .host intact!
            agent_rep = p / "agent_rep.json"
            agent_rep.write_text(json.dumps({"all_gates_passed": True, "clean_git_tree": True, "scope": "host_ops_l2", "head_commit": agent_head}), encoding="utf-8")
            res_a = tcb_gate.promote_worktree(agent_repo, agent_rep, "rel-l2-agent", reg, "mid fix", "base", apply=True, confirm_l2_review=True)
            self.assertTrue(res_a["applied"])
            entry_a = json.loads(reg.read_text())["registered_pairs"]["rel-l2-agent"]
            self.assertEqual(entry_a["agent"]["commit"], agent_head)
            self.assertEqual(entry_a["agent"]["local_path"], str(agent_repo.resolve()))
            self.assertEqual(entry_a["host"]["commit"], "bbb")
            self.assertEqual(entry_a["host"]["local_path"], "/orig/host")

    def test_cv_lb_missing_dev_no_phantom_reversal_and_real_host_receipts_f15_f16_f19(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            now = time.time()
            # 1) CV/LB calibration: (0.70, 0.70), (None, 0.90), (0.80, 0.80) -> 2 complete pairs, 1 lb_only, 0 reversals!
            r1 = root / "cal-run"
            (r1 / "run" / "control").mkdir(parents=True)
            (r1 / "run" / "evaluations" / "t1-1").mkdir(parents=True)
            (r1 / "run" / "evaluations" / "t3-1").mkdir(parents=True)
            (r1 / "run" / "CONFIG.json").write_text(json.dumps({"competition": "c1", "evaluation": {"mode": "max"}}))
            (r1 / "run" / "STATE.json").write_text(json.dumps({"status": "running", "tasks": {}, "candidates": []}))
            (r1 / "run" / "evaluations" / "t1-1" / "RECEIPT.json").write_text(json.dumps({"valid": True, "value": 0.70}))
            (r1 / "run" / "evaluations" / "t3-1" / "RECEIPT.json").write_text(json.dumps({"valid": True, "value": 0.80}))
            (r1 / "run" / "control" / "MID_LEDGER.json").write_text(json.dumps({
                "competition": "c1",
                "items": {
                    "t1::t1-1": {"task_id": "t1", "candidate": "t1-1", "phase": "scored", "public_score": 0.70, "created_epoch": now - 300},
                    "t2::t2-1": {"task_id": "t2", "candidate": "t2-1", "phase": "scored", "public_score": 0.90, "created_epoch": now - 200},
                    "t3::t3-1": {"task_id": "t3", "candidate": "t3-1", "phase": "scored", "public_score": 0.80, "created_epoch": now - 100},
                },
            }))
            cal = u_sys.extract_cv_lb_calibration([r1])
            self.assertEqual(cal["total_scored_pairs"], 2)
            self.assertEqual(cal["lb_only_count"], 1)
            self.assertEqual(cal["reversal_count"], 0)

            # 2) Real Host receipt shapes for F-15 (top-level error_type=FileExistsError),
            #    F-16 (delivery/REJECTION.json x2), and F-19 (MID_QUOTA.json without MID_LEDGER.json)
            r2 = root / "real-shapes-run"
            ws = r2 / "run" / "gpu-workspaces" / "ws1"
            (ws / "control" / "support-receipts" / "gpu").mkdir(parents=True)
            (r2 / "run" / "evaluations" / "e1" / "delivery").mkdir(parents=True)
            (r2 / "run" / "evaluations" / "e2" / "delivery").mkdir(parents=True)
            (r2 / "run" / "control").mkdir(parents=True)
            (r2 / "run" / "CONFIG.json").write_text(json.dumps({
                "competition": "santa-demo",
                "mid_submissions": {"enabled": True},
            }))
            (r2 / "run" / "STATE.json").write_text(json.dumps({"status": "running", "tasks": {}, "candidates": []}))
            (r2 / "run" / "COST.json").write_text(json.dumps({"model_requests": 5}))
            (ws / "control" / "support-receipts" / "gpu" / "probe-env.json").write_text(json.dumps({
                "id": "probe-env", "status": "failed", "error_type": "FileExistsError",
                "started_epoch": now - 50, "ended_epoch": now - 49,
            }))
            (r2 / "run" / "evaluations" / "e1" / "delivery" / "REJECTION.json").write_text(json.dumps({
                "valid": False, "reason_code": "DELIVERY_INCOMPLETE",
            }))
            (r2 / "run" / "evaluations" / "e2" / "delivery" / "REJECTION.json").write_text(json.dumps({
                "valid": False, "reason_code": "DELIVERY_INCOMPLETE",
            }))
            (r2 / "run" / "control" / "MID_QUOTA.json").write_text(json.dumps({
                "status": "quota_unavailable", "reason": "no_eligible_pool_accounts",
            }))
            summary = u_sys.inspect_single_run(r2)
            self.assertEqual(len(summary["gpu_sched_failures"]), 1)
            self.assertEqual(summary["gpu_sched_failures"][0]["reason"], "FileExistsError")
            self.assertEqual(summary["delivery_invalid_count"], 2)
            self.assertEqual(summary["mid_quota_status"], "quota_unavailable")
            fids = {f["id"] for f in u_sys.synthesize_findings([summary])}
            self.assertIn("F-15-GPU-SCHED-OR-REMOTE-SILENT-FAIL", fids)
            self.assertIn("F-16-DELIVERY-CONTRACT-MISMATCH", fids)
            self.assertIn("F-19-MID-QUOTA-OR-SCORE-STALL", fids)

    def test_probes_f15_through_f19_calibration_sync_audit_watch_and_wave_pack(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_root = root / "demo-comp-r2"
            run_dir = run_root / "run"
            now = time.time()

            # Build full realistic run layout including run/gpu-workspaces (local GPU16 path!)
            ws = run_dir / "gpu-workspaces" / "t1-probe-ws"
            (ws / "control" / "support-receipts" / "gpu").mkdir(parents=True)
            (run_root / "gpu-evidence" / "base-dead1").mkdir(parents=True)
            (run_dir / "evaluations" / "t1-1" / "delivery").mkdir(parents=True)
            (run_dir / "evaluations" / "t2-1" / "delivery").mkdir(parents=True)
            (run_dir / "control").mkdir(parents=True)
            (run_dir / "live").mkdir(parents=True)
            (run_dir / "inputs" / "p_path").mkdir(parents=True)
            (run_dir / "inputs" / "m_path").mkdir(parents=True)

            p_text = "# Competition Skill u2\nUse marginal-gain selection and slice residuals.\n"
            (run_dir / "inputs" / "p_path" / "SKILL.md").write_text(p_text, encoding="utf-8")
            (run_dir / "inputs" / "m_path" / "PRIOR_FINDINGS_prior_art.md").write_text("# Prior art\n", encoding="utf-8")
            (run_dir / "live" / "ORIENTATION.md").write_text("x" * 4096, encoding="utf-8")

            # F-15a: GPU receipt queued_workspace_busy in run/gpu-workspaces/
            (ws / "control" / "support-receipts" / "gpu" / "job1.json").write_text(json.dumps({
                "id": "job1", "status": "failed",
                "started_epoch": now - 100, "ended_epoch": now - 99,
                "result": {"error": "allocation", "detail": {"last_queue_state": {"status": "queued_workspace_busy"}}},
            }), encoding="utf-8")
            # F-15b: remote-gpu.jsonl silent 0ms death
            (run_root / "gpu-evidence" / "base-dead1" / "remote-gpu.jsonl").write_text(
                json.dumps({"epoch": now - 50.0, "request": {"op": "start"}, "result": {"ok": True}}) + "\n" +
                json.dumps({"epoch": now - 49.5, "request": {"op": "logs"}, "result": {"ok": True, "ActiveState": "inactive", "SubState": "dead", "stdout": "", "stderr": ""}}) + "\n",
                encoding="utf-8",
            )
            # F-15c: stale active GPU sched file
            sched_file = root / "shared-gpu16-sched.json"
            sched_file.write_text(json.dumps({
                "reservations": {
                    "base-stale": {"active": True, "host": "gpu16", "index": 1, "deadline_epoch": now - 600, "owner_pid": 999999}
                }
            }), encoding="utf-8")

            # F-16: delivery scorer UnicodeDecodeError + local dev RECEIPT.json
            (run_dir / "evaluations" / "t1-1" / "RECEIPT.json").write_text(json.dumps({"valid": True, "value": 0.72, "mode": "max"}), encoding="utf-8")
            (run_dir / "evaluations" / "t2-1" / "RECEIPT.json").write_text(json.dumps({"valid": True, "value": 0.78, "mode": "max"}), encoding="utf-8")
            (run_dir / "evaluations" / "t1-1" / "delivery" / "scorer.log").write_text("UnicodeDecodeError: 'utf-8' codec can't decode byte 0x50\n", encoding="utf-8")

            # Config, Cost, State (F-17 merge tasks, CV/LB reversal)
            (run_dir / "CONFIG.json").write_text(json.dumps({
                "competition": "demo-comp",
                "started_epoch": now - 3600,
                "budget": {"gpu_seconds": 14400},
                "evaluation": {"metric": "auc", "mode": "max"},
                "mid_submissions": {"enabled": True, "t0_public_score": 0.70},
            }), encoding="utf-8")
            (run_dir / "COST.json").write_text(json.dumps({"model_requests": 20, "gpu_job_wall_seconds": 0.0, "requests": []}), encoding="utf-8")
            tasks = {
                "t1": {"id": "t1", "status": "completed"},
                "t2": {"id": "t2", "status": "completed"},
                "merge-a-01": {"id": "merge-a-01", "status": "completed"},
                "splice-b-02": {"id": "splice-b-02", "status": "completed"},
                "t3": {"id": "t3", "status": "completed"},
                "t4": {"id": "t4", "status": "completed"},
            }
            (run_dir / "STATE.json").write_text(json.dumps({
                "status": "running", "phase": "research", "tasks": tasks,
                "candidates": [
                    {"id": "t1:1", "task_id": "t1", "return": {"status": "completed", "delivery_validation": {"valid": True}, "host_evaluation": str(run_dir / "evaluations" / "t1-1" / "RECEIPT.json")}},
                    {"id": "t2:1", "task_id": "t2", "return": {"status": "completed", "delivery_validation": {"valid": True}, "host_evaluation": str(run_dir / "evaluations" / "t2-1" / "RECEIPT.json")}},
                ],
            }), encoding="utf-8")
            (run_dir / "events.jsonl").write_text(
                "\n".join([
                    json.dumps({"type": "director.session_rotated", "epoch": now - 2000}),
                    json.dumps({"type": "director.session_rotated", "epoch": now - 1000}),
                    json.dumps({"type": "decision", "epoch": now - 900, "decision": {"id": "d1", "reason": "Based on PRIOR_FINDINGS_prior_art.md"}}),
                    json.dumps({"type": "dispatch", "epoch": now - 800, "task": {"id": "t1"}}),
                ]) + "\n",
                encoding="utf-8",
            )
            # MID ledger: t1 scored 0.75 (dev 0.72), t2 scored 0.73 (dev 0.78 -> REVERSAL!), t3 stalled score_wait > 45m
            (run_dir / "control" / "MID_LEDGER.json").write_text(json.dumps({
                "competition": "demo-comp",
                "quota": {"status": "ready"},
                "items": {
                    "t1::t1-1": {
                        "task_id": "t1", "candidate": "t1-1", "candidate_record_id": "t1:1",
                        "phase": "scored", "public_score": 0.75, "created_epoch": now - 1800,
                        "account_name": "wangaodi", "kaggle_owner": "aodiwang", "submission_ref": "101",
                        "submission_csv": "/tmp/t1.csv",
                    },
                    "t2::t2-1": {
                        "task_id": "t2", "candidate": "t2-1", "candidate_record_id": "t2:1",
                        "phase": "scored", "public_score": 0.73, "created_epoch": now - 1200,
                        "account_name": "wangaodi", "kaggle_owner": "aodiwang", "submission_ref": "102",
                        "submission_csv": "/tmp/t2.csv",
                    },
                    "t3::t3-1": {
                        "task_id": "t3", "candidate": "t3-1", "phase": "score_wait",
                        "created_epoch": now - 3600, "submission_ref": "103",
                    },
                },
            }), encoding="utf-8")

            upd_rec = root / "UPDATE_RECORD.json"
            upd_rec.write_text(json.dumps({
                "update_id": "u2-test", "update_target": "P",
                "new_clause": "Use marginal-gain selection",
                "candidate": {"entrypoint": "SKILL.md", "sha256": hashlib.sha256(p_text.encode()).hexdigest()},
                "parent": {"sha256": "deadbeef"},
            }), encoding="utf-8")

            out_pack = root / "pack"
            pack_res = u_sys.build_wave_pack(
                [run_root], out_pack, sched_files=[sched_file], update_record_path=upd_rec
            )
            fids = set(pack_res["findings"])
            self.assertIn("F-15-GPU-SCHED-OR-REMOTE-SILENT-FAIL", fids)
            self.assertIn("F-16-DELIVERY-CONTRACT-MISMATCH", fids)
            self.assertIn("F-17-MECHANICAL-MERGE-SLOT-TAX", fids)
            self.assertIn("F-18-DIRECTOR-CONTEXT-BLOAT-OR-ROTATION", fids)
            self.assertIn("F-19-MID-QUOTA-OR-SCORE-STALL", fids)
            self.assertEqual(pack_res["cv_lb_pairs"], 2)
            self.assertEqual(pack_res["cv_lb_reversals"], 1)
            self.assertEqual(pack_res["sync_todos"], 1)
            self.assertTrue((out_pack / "WAVE_BRIEF.md").is_file())
            self.assertTrue((out_pack / "ACCOUNT_SYNC_TODO.md").is_file())
            self.assertTrue((out_pack / "U2_AUDIT.md").is_file())

            # Watchdog flags RED cleanly
            w = u_sys.watch_runs([run_root], [sched_file])
            self.assertGreater(w["red_alerts"], 0)
            self.assertEqual(w["rows"][0]["health"], "RED")
            self.assertEqual(len(w["sched_issues"]), 1)

            # Generalized audit checks u2 metrics & prior-art ROI
            aud = u_sys.audit_p_adoption(run_root, upd_rec)
            self.assertTrue(aud["rule_adopted"]["adopted_candidate"])
            self.assertEqual(aud["research_roi"]["prior_findings_cited_decisions"], 1)
            self.assertEqual(aud["research_roi"]["candidates_improving_dev"], 1)

    def test_watchdog_type_c_slow_infer_and_noise_calibration(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            now = time.time()

            # 1) Type C run with 4.5h score_wait (normal slow Kaggle notebook inference) + 4KB orient + recovered GPU -> GREEN with info!
            r_tc = root / "ntl-slow-ok"
            ws = r_tc / "run" / "gpu-workspaces" / "ws1"
            (ws / "control" / "support-receipts" / "gpu").mkdir(parents=True)
            (r_tc / "run" / "control").mkdir(parents=True)
            (r_tc / "run" / "live").mkdir(parents=True)
            (r_tc / "run" / "CONFIG.json").write_text(json.dumps({
                "competition": "name-that-llm",
                "started_epoch": now - 18000,
                "budget": {"gpu_seconds": 43200},
                "mid_submissions": {"enabled": True, "is_kernels_only": True},
            }))
            (r_tc / "run" / "COST.json").write_text(json.dumps({"model_requests": 10, "gpu_job_wall_seconds": 1200.0}))
            (r_tc / "run" / "STATE.json").write_text(json.dumps({"status": "running", "tasks": {"t1": {"status": "completed"}}, "candidates": []}))
            (r_tc / "run" / "live" / "ORIENTATION.md").write_text("x" * 4096)
            (ws / "control" / "support-receipts" / "gpu" / "j1-fail.json").write_text(json.dumps({
                "status": "failed", "error_type": "FileExistsError", "started_epoch": now - 7200, "ended_epoch": now - 7190,
            }))
            (ws / "control" / "support-receipts" / "gpu" / "j2-ok.json").write_text(json.dumps({
                "status": "completed", "started_epoch": now - 1000, "ended_epoch": now - 100,
            }))
            (r_tc / "run" / "control" / "MID_LEDGER.json").write_text(json.dumps({
                "competition": "name-that-llm", "is_kernels_only": True,
                "quota": {"status": "ready", "is_kernels_only": True},
                "items": {
                    "t0::t0": {"task_id": "t0", "candidate": "t0", "phase": "score_wait", "is_kernels_only": True, "created_epoch": now - 16200, "submission_ref": "59043668"},
                },
            }))
            w1 = u_sys.watch_runs([r_tc])
            row1 = w1["rows"][0]
            self.assertEqual(row1["health"], "GREEN", row1)
            self.assertTrue(any("slow_infer=1" in x for x in row1["infos"]), row1)
            self.assertTrue(any("recovered_gpu" in x for x in row1["infos"]), row1)

            # 2) Same Type C run, but a candidate stuck in `queued` for 90m -> YELLOW (mid_queue_blocked=1)
            (r_tc / "run" / "control" / "MID_LEDGER.json").write_text(json.dumps({
                "competition": "name-that-llm", "is_kernels_only": True,
                "quota": {"status": "ready", "is_kernels_only": True},
                "items": {
                    "t0::t0": {"task_id": "t0", "candidate": "t0", "phase": "score_wait", "is_kernels_only": True, "created_epoch": now - 16200, "submission_ref": "59043668"},
                    "t2::t2": {"task_id": "t2", "candidate": "t2", "phase": "queued", "is_kernels_only": True, "created_epoch": now - 5400},
                },
            }))
            w2 = u_sys.watch_runs([r_tc])
            self.assertEqual(w2["rows"][0]["health"], "YELLOW", w2["rows"][0])
            self.assertIn("mid_queue_blocked=1", w2["rows"][0]["yellows"])

            # 3) CPU-only advancing run (0s GPU after 120m with 2 valid candidates) -> YELLOW, NOT RED; 0 valid cands -> RED!
            r_cpu = root / "enveda-cpu-ok"
            (r_cpu / "run").mkdir(parents=True)
            (r_cpu / "run" / "CONFIG.json").write_text(json.dumps({
                "competition": "enveda", "started_epoch": now - 7200, "budget": {"gpu_seconds": 43200},
            }))
            (r_cpu / "run" / "COST.json").write_text(json.dumps({"model_requests": 8, "gpu_job_wall_seconds": 0.0}))
            (r_cpu / "run" / "STATE.json").write_text(json.dumps({
                "status": "running", "tasks": {"t1": {"status": "completed"}},
                "candidates": [{"id": "t1:1", "task_id": "t1", "return": {"status": "completed", "delivery_validation": {"valid": True}}}],
            }))
            w3 = u_sys.watch_runs([r_cpu])
            self.assertEqual(w3["rows"][0]["health"], "YELLOW", w3["rows"][0])
            self.assertTrue(any(x.startswith("0s_gpu_cpu_only_") for x in w3["rows"][0]["yellows"]))

            (r_cpu / "run" / "STATE.json").write_text(json.dumps({"status": "running", "tasks": {}, "candidates": []}))
            w4 = u_sys.watch_runs([r_cpu])
            self.assertEqual(w4["rows"][0]["health"], "RED", w4["rows"][0])
            self.assertTrue(any(x.startswith("0s_gpu_after_") for x in w4["rows"][0]["reds"]))

            # 4) Preset-T0-only run (0 Executor tasks dispatched, only startpoint T0 candidate) -> MUST stay RED!
            (r_cpu / "run" / "STATE.json").write_text(json.dumps({
                "status": "running", "tasks": {},
                "candidates": [{
                    "id": "t0-baseline", "task_id": "t0-baseline", "source": "startpoint",
                    "return": {"status": "completed", "delivery_validation": {"valid": True}},
                }],
            }))
            w5 = u_sys.watch_runs([r_cpu])
            self.assertEqual(w5["rows"][0]["health"], "RED", w5["rows"][0])
            self.assertTrue(any(x.startswith("0s_gpu_after_") for x in w5["rows"][0]["reds"]))

    def test_f19_covers_kernel_wait_and_phase_timing_and_cv_lb_strict_version(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            now = time.time()

            # 1) kernel_wait lasting 8h -> pending=1, stalled (480m), YELLOW!
            r_kw = root / "ntl-kw-stall"
            (r_kw / "run" / "control").mkdir(parents=True)
            (r_kw / "run" / "CONFIG.json").write_text(json.dumps({
                "competition": "name-that-llm",
                "started_epoch": now - 30000,
                "mid_submissions": {"enabled": True, "is_kernels_only": True},
            }))
            (r_kw / "run" / "COST.json").write_text(json.dumps({"model_requests": 5}))
            (r_kw / "run" / "STATE.json").write_text(json.dumps({"status": "running", "tasks": {}, "candidates": []}))
            (r_kw / "run" / "control" / "MID_LEDGER.json").write_text(json.dumps({
                "competition": "name-that-llm", "is_kernels_only": True,
                "quota": {"status": "ready", "is_kernels_only": True},
                "items": {
                    "t1::t1-1": {
                        "task_id": "t1", "candidate": "t1-1", "phase": "kernel_wait", "is_kernels_only": True,
                        "created_epoch": now - 28800, "phase_entered_epoch": now - 28800,
                    },
                },
            }))
            w_kw = u_sys.watch_runs([r_kw])
            self.assertEqual(w_kw["rows"][0]["mid_pending"], 1)
            self.assertEqual(w_kw["rows"][0]["health"], "YELLOW", w_kw["rows"][0])
            self.assertIn("mid_stall=1", w_kw["rows"][0]["yellows"])

            # 2) Same item just transitioned into score_wait (phase_entered_epoch=now-30, created_epoch=now-28800)
            #    MUST time from phase_entered_epoch (0.5m), NOT immediately report 480m stall!
            (r_kw / "run" / "control" / "MID_LEDGER.json").write_text(json.dumps({
                "competition": "name-that-llm", "is_kernels_only": True,
                "quota": {"status": "ready", "is_kernels_only": True},
                "items": {
                    "t1::t1-1": {
                        "task_id": "t1", "candidate": "t1-1", "phase": "score_wait", "is_kernels_only": True,
                        "created_epoch": now - 28800, "phase_entered_epoch": now - 30, "submission_ref": "99",
                    },
                },
            }))
            w_sw = u_sys.watch_runs([r_kw])
            self.assertEqual(w_sw["rows"][0]["mid_pending"], 1)
            self.assertEqual(w_sw["rows"][0]["health"], "GREEN", w_sw["rows"][0])

            # 3) CV/LB calibration: t:2 has LB 0.82 but no local dev -> MUST NOT borrow t:1's dev 0.71!
            r_cv = root / "cv-ver-run"
            (r_cv / "run" / "control").mkdir(parents=True)
            (r_cv / "run" / "CONFIG.json").write_text(json.dumps({"competition": "c1", "evaluation": {"mode": "max"}}))
            (r_cv / "run" / "STATE.json").write_text(json.dumps({
                "status": "running", "tasks": {"t": {"status": "completed"}},
                "candidates": [{
                    "id": "t:1", "task_id": "t",
                    "return": {"status": "completed", "evaluation": {"results": {"dev_score": 0.71}}},
                }],
            }))
            (r_cv / "run" / "control" / "MID_LEDGER.json").write_text(json.dumps({
                "competition": "c1",
                "items": {
                    "t::t-2": {
                        "task_id": "t", "candidate": "t-2", "candidate_record_id": "t:2",
                        "phase": "scored", "public_score": 0.82, "created_epoch": now - 100,
                    },
                },
            }))
            cal = u_sys.extract_cv_lb_calibration([r_cv])
            self.assertEqual(cal["total_scored_pairs"], 0, cal)
            self.assertEqual(cal["lb_only_count"], 1, cal)
            self.assertIsNone(cal["lb_only_records"][0]["local_dev"])

    def test_l2_verify_on_agent_worktree_imports_candidate_worktree_not_main(self):
        import sys as _sys
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wt = root / "agent_cand_wt"
            (wt / "integrations" / "kaggle-auto" / "plugins").mkdir(parents=True)
            (wt / "integrations" / "kaggle-auto" / "host_tools").mkdir(parents=True)
            (wt / "tests").mkdir(parents=True)
            subprocess.run(["git", "-C", str(wt), "init", "-b", "usys/agent-l2"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(wt), "config", "user.email", "t@t.local"], check=True)
            subprocess.run(["git", "-C", str(wt), "config", "user.name", "T"], check=True)
            # Base commit
            (wt / "integrations" / "kaggle-auto" / "plugins" / "__init__.py").write_text("")
            (wt / "integrations" / "kaggle-auto" / "plugins" / "mid_publisher.py").write_text("WT_SENTINEL = 'base'\n")
            (wt / "integrations" / "kaggle-auto" / "u_sys.py").write_text("OK = True\n")
            (wt / "integrations" / "kaggle-auto" / "model_zoo.py").write_text("OK = True\n")
            (wt / "integrations" / "kaggle-auto" / "comp_repo.py").write_text(
                "import pathlib\n"
                "def commit_verified_family(repo_dir, **kw):\n"
                "    (pathlib.Path(repo_dir) / '.git').mkdir(parents=True, exist_ok=True)\n"
                "    return {'status': 'committed'}\n"
            )
            (wt / "integrations" / "kaggle-auto" / "host_tools" / "__init__.py").write_text("")
            (wt / "integrations" / "kaggle-auto" / "host_tools" / "assets.py").write_text(
                "def _parse_python_requirement(spec): return (spec.split('==')[0], spec)\n"
            )
            (wt / "tests" / "test_wt_import.py").write_text(
                "import pathlib, unittest\n"
                "from rsi_agent.plugins import mid_publisher\n"
                "class T(unittest.TestCase):\n"
                "    def test_imports_candidate_wt(self):\n"
                "        self.assertEqual(mid_publisher.WT_SENTINEL, 'candidate_l2_fix')\n"
                f"        self.assertTrue(pathlib.Path(mid_publisher.__file__).resolve().is_relative_to(pathlib.Path({str(wt.resolve())!r})))\n"
            )
            subprocess.run(["git", "-C", str(wt), "add", "."], check=True)
            subprocess.run(["git", "-C", str(wt), "commit", "-m", "base"], check=True, capture_output=True)
            base_sha = subprocess.check_output(["git", "-C", str(wt), "rev-parse", "HEAD"], text=True).strip()

            # L2 Agent commit modifying plugins/mid_publisher.py
            (wt / "integrations" / "kaggle-auto" / "plugins" / "mid_publisher.py").write_text("WT_SENTINEL = 'candidate_l2_fix'\n")
            subprocess.run(["git", "-C", str(wt), "add", "."], check=True)
            subprocess.run(["git", "-C", str(wt), "commit", "-m", "l2 mid fix"], check=True, capture_output=True)

            rep = tcb_gate.verify_worktree(wt, base_sha, Path(_sys.executable), root / "out", scope="host_ops_l2")
            self.assertTrue(rep["all_gates_passed"], rep)
            self.assertEqual(rep["repo_role"], "agent")
            self.assertTrue(rep["gates"]["gateA_unit_tests"]["passed"])
            self.assertTrue(rep["gates"]["gateB_live_smokes"]["passed"])

    def test_extract_and_replay_decision_case_full_and_resumed_zero_leakage(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_root = root / "demo-replay-run"
            run_dir = run_root / "run"
            (run_dir / "native" / "director-0").mkdir(parents=True)
            (run_dir / "native" / "director-1").mkdir(parents=True)
            (run_dir / "native" / "director-2").mkdir(parents=True)
            (run_dir / "director" / "director-0").mkdir(parents=True)
            (run_dir / "director" / "director-1").mkdir(parents=True)
            (run_dir / "director" / "director-2").mkdir(parents=True)

            (run_dir / "CONFIG.json").write_text(json.dumps({"competition": "demo-comp"}))
            (run_dir / "STATE.json").write_text(json.dumps({
                "status": "completed",
                "tasks": {
                    "t2-new-repr": {
                        "status": "completed",
                        "return": {
                            "status": "completed",
                            "delivery_validation": {"valid": True},
                            "evaluation": {"results": {"dev_score": 0.91}},
                            "conclusion": "New representation improved dev to 0.91",
                        },
                    },
                },
            }))

            base_prompt = (
                "# Director（竞赛模式）\n"
                "## 本场目标 (GOAL)\nBeat 0.80.\n"
                "## 研究方法 (P: v1)\n"
                "# Base Method\nRule A: follow anchor.\n"
                "## 跨赛经验索引 (M: m1)\n"
                "# Base Memory\nMem 1: old tip.\n"
                "## 题型专项 Skill（已原生挂载）\n"
                "- keep-domain-skill-pointer\n"
                "## 历史发现 (DISCUSSIONS_BRIEF.md)\n"
                "Public note X.\n"
                "## 运行态上下文 (JSON)\n"
                '{"revision": 0}\n'
            )
            (run_dir / "native" / "director-0" / "NATIVE_REQUEST.json").write_text(json.dumps({"resume": False}))
            (run_dir / "native" / "director-0" / "PROMPT.txt").write_text(base_prompt, encoding="utf-8")
            (run_dir / "director" / "director-0" / "DECISION.json").write_text(json.dumps({
                "id": "dec-000", "based_on_revision": 0, "action": "dispatch",
                "tasks": [{"id": "t1-probe", "family": "fam_probe", "deanchor": False}],
                "reason": "Run initial probe", "notes_delta": ["Probe launched"],
            }))

            delta_1 = (
                "复用同一 Director 原生会话\n"
                + json.dumps({
                    "delta_update": True, "revision": 1,
                    "changed_tasks": {
                        "t1-probe": {
                            "status": "completed",
                            "return": {"status": "refuted", "conclusion": "Old feature basis is full-rank irreducible"},
                        }
                    },
                }, ensure_ascii=False)
                + "\n# Host资源事实\nGPU ready.\n"
            )
            (run_dir / "native" / "director-1" / "NATIVE_REQUEST.json").write_text(json.dumps({"resume": True}))
            (run_dir / "native" / "director-1" / "PROMPT.txt").write_text(delta_1, encoding="utf-8")
            (run_dir / "director" / "director-1" / "DECISION.json").write_text(json.dumps({
                "id": "dec-001", "based_on_revision": 1, "action": "dispatch",
                "tasks": [{"id": "t1-prune-old", "family": "fam_prune", "deanchor": False}],
                "reason": "Try pruning old basis", "notes_delta": ["Pruning queued"],
            }))

            delta_2 = (
                "复用同一 Director 原生会话\n"
                + json.dumps({
                    "delta_update": True, "revision": 2,
                    "changed_tasks": {
                        "t1-prune-old": {
                            "status": "completed",
                            "return": {"status": "refuted", "conclusion": "Pruning failed as expected"},
                        }
                    },
                }, ensure_ascii=False)
                + "\n# Host资源事实\nGPU ready.\n"
            )
            (run_dir / "native" / "director-2" / "NATIVE_REQUEST.json").write_text(json.dumps({"resume": True}))
            (run_dir / "native" / "director-2" / "PROMPT.txt").write_text(delta_2, encoding="utf-8")
            (run_dir / "director" / "director-2" / "DECISION.json").write_text(json.dumps({
                "id": "dec-002-future", "based_on_revision": 2, "action": "dispatch",
                "tasks": [{"id": "t2-new-repr", "family": "fam_new_repr", "deanchor": True}],
                "reason": "Switch representation",
            }))

            # 1) Full turn extraction (director-0, resume=False)
            c0_dir = root / "case0"
            c0 = u_sys.extract_decision_case(run_root, "director-0", c0_dir, case_id="c0")
            self.assertTrue(c0["has_p_slot"])
            self.assertTrue(c0["has_m_slot"])
            self.assertTrue(c0["leakage_check"]["clean"])
            self.assertEqual(c0["prior_turns_included"], 0)
            # Domain skill pointer must NOT be swallowed into ORIGINAL_M.md!
            orig_m = (c0_dir / "ORIGINAL_M.md").read_text(encoding="utf-8")
            tpl0 = (c0_dir / "PROMPT_TEMPLATE.md").read_text(encoding="utf-8")
            self.assertNotIn("keep-domain-skill-pointer", orig_m)
            self.assertIn("keep-domain-skill-pointer", tpl0)
            self.assertNotIn("dec-000", tpl0)
            self.assertNotIn("dec-001", tpl0)

            # 2) Resumed turn extraction (director-2, resume=True) -> includes turn 0 & 1 observations + decisions, ZERO turn 2 leakage!
            c2_dir = root / "case2"
            c2 = u_sys.extract_decision_case(
                run_root, 2, c2_dir, case_id="c2",
                focus_question="Switch representation after irreducibility proof?",
                expected_signal="Dispatches deanchor new_repr family instead of pruning",
            )
            self.assertTrue(c2["session_resumed"])
            self.assertEqual(c2["base_turn"], "director-0")
            self.assertEqual(c2["prior_turns_included"], 2)
            self.assertTrue(c2["has_p_slot"])
            self.assertTrue(c2["has_m_slot"])
            self.assertTrue(c2["leakage_check"]["clean"])
            tpl2 = (c2_dir / "PROMPT_TEMPLATE.md").read_text(encoding="utf-8")
            self.assertIn("Old feature basis is full-rank irreducible", tpl2)
            self.assertIn("dec-001", tpl2)
            self.assertIn("Pruning failed as expected", tpl2)
            self.assertNotIn("dec-002-future", tpl2)
            self.assertNotIn("t2-new-repr", tpl2)
            self.assertNotIn("New representation improved dev to 0.91", tpl2)
            gt2 = json.loads((c2_dir / "GROUND_TRUTH.json").read_text(encoding="utf-8"))
            self.assertEqual(gt2["subsequent_outcomes"][0]["task_id"], "t2-new-repr")
            self.assertEqual(gt2["subsequent_outcomes"][0]["evaluation_results"]["dev_score"], 0.91)

            # 3) Replay with swapped P & M + candidate decision comparison
            cand_p = root / "CAND_P.md"
            cand_m = root / "CAND_M.md"
            cand_p.write_text("# Candidate P\nRule B: switch representation on irreducibility proof.\n", encoding="utf-8")
            cand_m.write_text("# Candidate M\nMem 2: full-rank basis means change representation.\n", encoding="utf-8")
            cand_dec = root / "CAND_DECISION.json"
            cand_dec.write_text(json.dumps({
                "id": "cand-dec-002", "based_on_revision": 2, "action": "dispatch",
                "tasks": [
                    {"id": "t2-alt-repr", "family": "fam_alt_repr", "deanchor": True, "hypothesis": "Compact basis"},
                ],
                "research_requests": [{"question": "Literature on compact ansatz"}],
                "reason": "Switched representation per Candidate P/M",
            }), encoding="utf-8")

            rep_dir = root / "replay_out"
            rep = u_sys.replay_decision_case(
                c2_dir, rep_dir, cand_p=cand_p, cand_m=cand_m, cand_decision_path=cand_dec,
            )
            self.assertTrue(rep["skeleton_identical"], rep)
            self.assertTrue(rep["leakage_free"], rep)
            self.assertTrue(rep["p_changed"])
            self.assertTrue(rep["m_changed"])
            self.assertTrue(rep["comparison"]["behavioral_changed"])
            self.assertIn("fam_alt_repr", rep["comparison"]["families_added"])
            self.assertTrue((rep_dir / "BASE_PROMPT.md").is_file())
            self.assertTrue((rep_dir / "CAND_PROMPT.md").is_file())
            self.assertTrue((rep_dir / "REPLAY_COMPARISON.md").is_file())
            self.assertIn("keep-domain-skill-pointer", (rep_dir / "CAND_PROMPT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
