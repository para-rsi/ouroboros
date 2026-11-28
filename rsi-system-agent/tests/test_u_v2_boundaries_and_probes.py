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
                "integrations/kaggle-auto/host_tools/policy.py",
                "integrations/codex/namespace.py",
                ".env",
            ], scope=sc)
            self.assertFalse(bad["passed"], f"scope={sc} should reject all L3 paths")
            self.assertEqual(len(bad["violations"]), 7)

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

    def test_l2_promote_requires_explicit_human_review_confirmation(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            repo = p / "host_wt"
            repo.mkdir()
            subprocess.run(["git", "-C", str(repo), "init", "-b", "usys/host-fix"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@t.local"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "T"], check=True)
            (repo / "x.txt").write_text("ok\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "x.txt"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)
            head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

            reg = p / "PAIRED_REPOS.json"
            reg.write_text(json.dumps({
                "registered_pairs": {
                    "base": {
                        "agent": {"repository": "https://example.invalid/agent.git", "commit": "aaa"},
                        "host": {"repository": "https://example.invalid/host.git", "commit": "bbb"},
                    }
                }
            }), encoding="utf-8")
            rep = p / "VERIFICATION_REPORT.json"
            rep.write_text(json.dumps({"all_gates_passed": True, "scope": "host_ops_l2", "head_commit": head}), encoding="utf-8")

            with self.assertRaises(RuntimeError):
                tcb_gate.promote_worktree(repo, rep, "rel-l2", reg, "gpu_sched fix", "base", apply=True, confirm_l2_review=False)

            res = tcb_gate.promote_worktree(repo, rep, "rel-l2", reg, "gpu_sched fix", "base", apply=True, confirm_l2_review=True)
            self.assertTrue(res["applied"])
            self.assertEqual(json.loads(reg.read_text())["registered_pairs"]["rel-l2"]["host"]["commit"], head)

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


if __name__ == "__main__":
    unittest.main()
