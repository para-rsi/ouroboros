"""Regression tests for U L1 fixes (unittest.TestCase for tcb_gate unittest discovery):
1. CodexHarness / classify_transient_error recognizes proxy/routing disconnects as provider_transport.
2. Director transport retry replays full prompt with fresh session on workspace routing failure or missing session,
   while preserving same-session resume for mid-stream disconnects.
3. Abnormal Director failure during research preserves best verified delivery-valid selection (F-14) with status='failed'.
4. u_sys surfaces director_native_failures (F-04), mount_bind_failed detail (F-15), excludes stopped GPU jobs from F-12
   failure denominator, and flags stranded unsubmitted local winners in ACCOUNT_SYNC_TODO.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "integrations" / "kaggle-auto") not in sys.path:
    sys.path.insert(0, str(ROOT / "integrations" / "kaggle-auto"))

from harnesses.base import classify_transient_error
from harnesses.codex import CodexHarness
import u_sys


class UL1TransportF14UsysTests(unittest.TestCase):
    def test_codex_workspace_routing_discovery_is_provider_transport(self):
        self.assertEqual(
            classify_transient_error({"message": "workspace routing discovery failed"}),
            "provider_transport",
        )
        self.assertEqual(
            classify_transient_error({"message": "Transport channel closed, error sending request"}),
            "provider_transport",
        )
        self.assertIsNone(
            classify_transient_error({"status": 401, "message": "workspace routing discovery failed"})
        )

        with tempfile.TemporaryDirectory() as tmp:
            ev = Path(tmp) / "director-5"
            ev.mkdir()
            (ev / "EXIT.json").write_text(json.dumps({
                "exit_code": 1,
                "executor": "codex",
                "auth_mode": "chatgpt",
                "session_id": "01a223fa-d0ce-7182-b367-fe655e292a53",
                "failure": "CODEX_TURN_FAILED",
                "native_error": {"message": "workspace routing discovery failed"},
                "usage": None,
                "response_models": [],
            }), encoding="utf-8")
            self.assertEqual(CodexHarness().classify_interruption(ev), "provider_transport")

    def test_queue_director_transport_fresh_on_routing_fail_and_same_session_on_stream_drop(self):
        import director as director_mod

        class StubBudget:
            denied_owners = set()
            def exhausted(self):
                return False

        class StubController:
            def __init__(self):
                self.budget = StubBudget()
                self.state = {"revision": 5}
                self.events = []
                self.started = []
            def save(self):
                pass
            def event(self, name, payload):
                self.events.append((name, payload))
            def budget_context(self):
                return {"remaining_seconds": 3600}
            def start(self, owner, role, work, prompt, output, entry, fixture=None):
                self.started.append({
                    "owner": owner,
                    "prompt": prompt,
                    "resume": entry.get("resume"),
                    "session": entry.get("session"),
                })

        StubController.queue_director_transport = director_mod.Controller.queue_director_transport
        StubController.resume_director = director_mod.Controller.resume_director

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ev = tmp_path / "director-5"
            ev.mkdir()
            (ev / "SPEC.json").write_text(json.dumps({
                "workspace": str(tmp_path),
                "prompt": "FULL_ORIGINAL_DIRECTOR_PROMPT",
            }), encoding="utf-8")

            # Case 1: Unrouted fresh turn (workspace routing discovery failed) -> fresh UUID + full prompt replay
            (ev / "EXIT.json").write_text(json.dumps({
                "exit_code": 1,
                "session_id": "dead-unrouted-sess",
                "failure": "CODEX_TURN_FAILED",
                "native_error": {"message": "workspace routing discovery failed"},
                "usage": None,
                "response_models": [],
            }), encoding="utf-8")
            ctrl = StubController()
            entry = {
                "owner": "director",
                "evidence": str(ev),
                "output": str(tmp_path / "DECISION.json"),
                "deadline_epoch": time.time() + 1800,
                "resume": False,
                "session": "dead-unrouted-sess",
            }
            self.assertTrue(ctrl.queue_director_transport(entry))
            self.assertEqual(entry["status"], "pending")
            self.assertFalse(entry["resume"])
            self.assertTrue(entry["transport_fresh_retry"])
            self.assertNotEqual(entry["session"], "dead-unrouted-sess")
            ctrl.resume_director(entry, "provider_transport")
            self.assertEqual(ctrl.started[0]["prompt"], "FULL_ORIGINAL_DIRECTOR_PROMPT")
            self.assertFalse(ctrl.started[0]["resume"])

            # Case 2: Mid-stream drop with existing session_id -> preserves same-session resume
            (ev / "EXIT.json").write_text(json.dumps({
                "exit_code": 1,
                "session_id": "same-session",
                "native_error": {"message": "stream disconnected before completion"},
            }), encoding="utf-8")
            entry2 = {
                "owner": "director",
                "evidence": str(ev),
                "output": str(tmp_path / "DECISION.json"),
                "deadline_epoch": time.time() + 1800,
                "resume": False,
                "session": "same-session",
            }
            self.assertTrue(ctrl.queue_director_transport(entry2))
            self.assertTrue(entry2["resume"])
            self.assertEqual(entry2["session"], "same-session")

    def test_usys_catches_director_native_failure_mount_bind_and_stranded_winner(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_root = Path(tmp) / "quantum-r7"
            run_dir = run_root / "run"
            (run_dir / "control").mkdir(parents=True)
            (run_dir / "native" / "director-6").mkdir(parents=True)
            (run_dir / "evaluations" / "cand-a-1").mkdir(parents=True)
            (run_dir / "evaluations" / "cand-b-2").mkdir(parents=True)
            (run_dir / "candidates" / "cand-b-2").mkdir(parents=True)
            (run_root / "gpu-evidence" / "job-1").mkdir(parents=True)

            cand_zip = run_dir / "candidates" / "cand-b-2" / "submission.zip"
            cand_zip.write_bytes(b"PK\x05\x06" + b"\x00" * 18)

            r1 = run_dir / "evaluations" / "cand-a-1" / "RECEIPT.json"
            r2 = run_dir / "evaluations" / "cand-b-2" / "RECEIPT.json"
            r1.write_text(json.dumps({"valid": True, "value": 33.293627}), encoding="utf-8")
            r2.write_text(json.dumps({"valid": True, "value": 33.298701}), encoding="utf-8")

            (run_dir / "CONFIG.json").write_text(json.dumps({
                "competition": "google-verifiable-quantum-circuit-compilation",
                "evaluation": {"metric": "dev_score", "mode": "max"},
                "mid_submissions": {"enabled": True, "t0_public_score": 33.31053},
                "budget": {"gpu_seconds": 3600},
            }), encoding="utf-8")
            (run_dir / "STATE.json").write_text(json.dumps({
                "status": "failed",
                "phase": "research",
                "tasks": {"cand-b": {"status": "stopped"}},
                "candidates": [
                    {
                        "id": "cand-a:1",
                        "task_id": "cand-a",
                        "return": {"host_evaluation": str(r1), "delivery_validation": {"valid": True}},
                    },
                    {
                        "id": "cand-b:2",
                        "task_id": "cand-b",
                        "return": {
                            "host_evaluation": str(r2),
                            "delivery_validation": {"valid": True, "candidate": str(cand_zip)},
                            "candidate": {"delivery_path": str(cand_zip)},
                        },
                    },
                ],
            }), encoding="utf-8")
            (run_dir / "COST.json").write_text(json.dumps({"gpu_job_wall_seconds": 10.0}), encoding="utf-8")
            (run_dir / "native" / "director-6" / "EXIT.json").write_text(json.dumps({
                "exit_code": 1,
                "failure": "CODEX_TURN_FAILED",
                "native_error": {"message": "workspace routing discovery failed"},
            }), encoding="utf-8")
            (run_dir / "native" / "director-6" / "stderr.log").write_text(
                "ERROR rmcp::transport::worker: Transport channel closed\n", encoding="utf-8"
            )
            (run_root / "gpu-evidence" / "job-1" / "POOL_RESULT.json").write_text(json.dumps({
                "stderr_tail": (
                    "Traceback (most recent call last):\n"
                    "  File 'namespace.py', line 11\n"
                    "subprocess.CalledProcessError: Command '['mount', '--bind', '/mnt/disk2/zengzhitao/data/kaggle-prize-corpus-202611', '/tmp/x']' returned non-zero exit status 32."
                )
            }), encoding="utf-8")
            (run_dir / "control" / "GPU_BUDGET.json").write_text(json.dumps({
                "jobs": {
                    "j1": {"status": "completed", "exit_code": 0},
                    "j2": {"status": "completed", "exit_code": 0},
                    "j3": {"status": "stopped", "exit_code": None},
                    "j4": {"status": "stopped", "exit_code": None},
                    "j5": {"status": "stopped", "exit_code": None},
                }
            }), encoding="utf-8")

            summary = u_sys.inspect_single_run(run_root)
            self.assertEqual(len(summary["director_native_failures"]), 1)
            self.assertEqual(summary["director_native_failures"][0]["failure"], "CODEX_TURN_FAILED")
            self.assertIn("workspace routing discovery failed", summary["director_native_failures"][0]["native_error"])
            self.assertEqual(summary["gpu_pool_jobs_stopped"], 3)
            self.assertEqual(summary["gpu_pool_success_rate"], 1.0)
            self.assertEqual(summary["gpu_sched_failures"][0]["reason"], "mount_bind_failed")
            self.assertIn("kaggle-prize-corpus-202611", summary["gpu_sched_failures"][0]["detail"])

            findings = u_sys.synthesize_findings([summary])
            f_by_id = {f["id"]: f for f in findings}
            self.assertIn("F-04-STDERR-OR-TASK-FAILURES", f_by_id)
            self.assertEqual(f_by_id["F-04-STDERR-OR-TASK-FAILURES"]["severity"], "high")
            self.assertIn("F-15-GPU-SCHED-OR-REMOTE-SILENT-FAIL", f_by_id)
            self.assertNotIn("F-12-GPU-POOL-FAILURE-OR-WORKSPACE-MISMATCH", f_by_id)

            cal = u_sys.extract_cv_lb_calibration([run_root])
            sync = u_sys.extract_account_sync_todo(cal, primary_owner="zhitaoz", run_summaries=[summary])
            self.assertEqual(sync["stranded_count"], 1)
            self.assertEqual(sync["stranded_local_winners"][0]["candidate_id"], "cand-b:2")
            self.assertEqual(sync["stranded_local_winners"][0]["artifact_path"], str(cand_zip))
            md = u_sys.render_account_sync_todo_md(sync)
            self.assertIn("Stranded Unsubmitted Local Winners", md)
            self.assertIn("cand-b:2", md)

    def test_director_abnormal_failure_preserves_verified_selection_f14(self):
        src = (ROOT / "integrations" / "kaggle-auto" / "director.py").read_text(encoding="utf-8")
        self.assertIn(
            "elif self.promote_saved_selection(allow_stopped=True, finish_status='failed', finish_reason=str(error)):",
            src,
        )
        self.assertIn(
            "if self.promote_saved_selection(allow_stopped=True, finish_status='failed', finish_reason=fail_reason):",
            src,
        )

    def test_usys_track_d_eval_calibration_gate_verdicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def _mk_run(name, mode, t0_lb, t0_dev, cands, ledger_items, has_disc=False):
                rr = root / name
                rd = rr / "run"
                (rd / "control").mkdir(parents=True)
                (rd / "evaluations").mkdir(parents=True)
                if has_disc:
                    (rd / "inputs").mkdir(parents=True)
                    (rd / "inputs" / "DISCUSSIONS_BRIEF.md").write_text("# disc\n", encoding="utf-8")
                (rd / "CONFIG.json").write_text(json.dumps({
                    "competition": f"comp-{name}",
                    "evaluation": {"mode": mode, "command": ["python3", f"/tmp/{name}/score_dev.py"]},
                    "mid_submissions": {"enabled": True, "t0_public_score": t0_lb},
                }), encoding="utf-8")
                cand_list = []
                if t0_dev is not None:
                    ev0 = rd / "evaluations" / "t0-baseline"
                    ev0.mkdir(parents=True)
                    (ev0 / "RECEIPT.json").write_text(json.dumps({"valid": True, "value": t0_dev}), encoding="utf-8")
                    cand_list.append({
                        "id": "t0-baseline",
                        "task_id": "t0-baseline",
                        "return": {"host_evaluation": str(ev0 / "RECEIPT.json")},
                    })
                for cid, val in cands:
                    ev = rd / "evaluations" / cid.replace(":", "-")
                    ev.mkdir(parents=True)
                    (ev / "RECEIPT.json").write_text(json.dumps({"valid": True, "value": val}), encoding="utf-8")
                    cand_list.append({
                        "id": cid,
                        "task_id": cid.split(":")[0],
                        "return": {"host_evaluation": str(ev / "RECEIPT.json")},
                    })
                (rd / "STATE.json").write_text(json.dumps({"candidates": cand_list}), encoding="utf-8")
                (rd / "control" / "MID_LEDGER.json").write_text(json.dumps({
                    "competition": f"comp-{name}",
                    "items": ledger_items,
                }), encoding="utf-8")
                return rr

            # 1. Exact Type A scorer where candidate is worse than T0 on both dev and LB -> KEEP
            r_exact = _mk_run(
                "exact-type-a", "max", 33.31562, 33.31562,
                [("t1:1", 33.26479)],
                {"i1": {"phase": "scored", "candidate_record_id": "t1:1", "task_id": "t1", "public_score": 33.26479, "created_epoch": 1.0}},
            )
            # 2. Drift + LB regression vs T0 (ee-mi pattern, no t0_dev) -> UPGRADE_EVAL
            r_drift = _mk_run(
                "eemi-drift", "max", 0.85, None,
                [("t1:2", 0.86351)],
                {"i1": {"phase": "scored", "candidate_record_id": "t1:2", "task_id": "t1", "public_score": 0.83, "created_epoch": 1.0}},
                has_disc=True,
            )
            # 3. Beat T0 local dev while regressing T0 LB (t0_dev present) -> UPGRADE_EVAL
            r_t0_rev = _mk_run(
                "t0-rev", "min", 1.037, 0.823,
                [("t1:1", 0.810)],
                {"i1": {"phase": "scored", "candidate_record_id": "t1:1", "task_id": "t1", "public_score": 1.050, "created_epoch": 1.0}},
            )
            # 4. No scored pairs yet (obscura shift pattern) -> CALIBRATE_FIRST with T0 shift reported
            r_cal = _mk_run(
                "obscura-shift", "min", 1.0373, 0.8234,
                [("t1:1", 0.8202)],
                {},
                has_disc=True,
            )

            cal = u_sys.extract_cv_lb_calibration([r_exact, r_drift, r_t0_rev, r_cal])
            by_run = {g["run_name"]: g for g in cal["per_run_eval_gate"]}
            self.assertEqual(by_run["exact-type-a"]["verdict"], "KEEP")
            self.assertEqual(by_run["eemi-drift"]["verdict"], "UPGRADE_EVAL")
            self.assertIn("drift", by_run["eemi-drift"]["reason"])
            self.assertIn("regressed", by_run["eemi-drift"]["reason"])
            self.assertEqual(by_run["t0-rev"]["verdict"], "UPGRADE_EVAL")
            self.assertIn("beat T0", by_run["t0-rev"]["reason"])
            self.assertEqual(by_run["obscura-shift"]["verdict"], "CALIBRATE_FIRST")
            self.assertIn("shift=", by_run["obscura-shift"]["reason"])
            self.assertTrue(by_run["obscura-shift"]["has_discussions_brief"])

            md = u_sys.render_cv_lb_calibration_md(cal)
            self.assertIn("Track D — Per-Run Eval Calibration Gate", md)
            self.assertIn("**UPGRADE_EVAL**", md)
            self.assertIn("**CALIBRATE_FIRST**", md)
            self.assertIn("**KEEP**", md)

    def test_usys_cache_read_ratio_anthropic_vs_openai_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Anthropic Messages schema: input_tokens excludes cache_read & cache_creation
            rr_anth = root / "fable-run"
            ev_anth = rr_anth / "run" / "native" / "director-1" / "events.jsonl"
            ev_anth.parent.mkdir(parents=True)
            ev_anth.write_text(
                json.dumps({
                    "type": "result",
                    "usage": {
                        "input_tokens": 8,
                        "cache_creation_input_tokens": 16500,
                        "cache_read_input_tokens": 287776,
                        "output_tokens": 2105,
                    },
                }) + "\n" + json.dumps({
                    "type": "result",
                    "usage": {
                        "input_tokens": 0,
                        "cache_creation_input_tokens": 1000,
                        "cache_read_input_tokens": 9000,
                        "output_tokens": 500,
                    },
                }) + "\n",
                encoding="utf-8",
            )
            m_anth = u_sys._inspect_native_efficiency(rr_anth / "run")
            # Total input = (8 + 16500 + 287776) + (0 + 1000 + 9000) = 314284; cached = 296776 -> 0.9443
            self.assertEqual(m_anth["total_input_tokens"], 314284)
            self.assertAlmostEqual(m_anth["cache_read_ratio"], round(296776 / 314284, 4), places=4)

            # 2. OpenAI Responses schema: input_tokens already includes cached_input_tokens
            rr_oai = root / "astra-run"
            ev_oai = rr_oai / "run" / "native" / "director-0" / "events.jsonl"
            ev_oai.parent.mkdir(parents=True)
            ev_oai.write_text(
                json.dumps({
                    "type": "turn.completed",
                    "usage": {
                        "input_tokens": 410458,
                        "cached_input_tokens": 369664,
                        "output_tokens": 5234,
                    },
                }) + "\n",
                encoding="utf-8",
            )
            m_oai = u_sys._inspect_native_efficiency(rr_oai / "run")
            self.assertEqual(m_oai["total_input_tokens"], 410458)
            self.assertAlmostEqual(m_oai["cache_read_ratio"], round(369664 / 410458, 4), places=4)


if __name__ == "__main__":
    unittest.main()
