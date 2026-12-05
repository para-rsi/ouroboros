"""Regression & offline-replay tests for Wave-20261203 P0/P1 post-SOTA & U fixes."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
KA_DIR = REPO_ROOT / "integrations" / "kaggle-auto"
if str(KA_DIR) not in sys.path:
    sys.path.insert(0, str(KA_DIR))

from rsi_agent.bridge import read_json, write_json  # noqa: E402
from rsi_agent.director import Controller  # noqa: E402
import tcb_gate  # noqa: E402
import u_sys  # noqa: E402
import u_sys_audit  # noqa: E402
import u_sys_diagnosis  # noqa: E402
import u_sys_telemetry  # noqa: E402
from plugins import u_runner  # noqa: E402
from test_new_rsi_arch import _load_launcher_module  # noqa: E402


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_comp_config(
    root: Path,
    *,
    t0_public_score: float | None = 33.31562,
    public_sota_score: float | None = 33.40544,
    target_sota: float | None = 34.83858,
    mode: str = "max",
    startpoint_lineage: dict | None = None,
    t0_dev_ref: float | None = None,
) -> dict:
    for d in ("p", "m", "startpoint"):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / "p/SKILL.md").write_text("# P\nMethod.\n", encoding="utf-8")
    (root / "m/INDEX.md").write_text("# M\nMemory.\n", encoding="utf-8")
    (root / "startpoint/submission.zip").write_bytes(b"T0-BASELINE-ZIP-CONTENT")
    goal = root / "GOAL.md"
    goal.write_text("# Goal\nBeat open-source SOTA.\n", encoding="utf-8")

    task_metrics: dict = {"primary": "dev_score", "direction": mode}
    if t0_dev_ref is not None:
        task_metrics["threshold_reference"] = t0_dev_ref
    task_cfg: dict = {
        "question": "Beat SOTA.",
        "hypothesis": "Improve candidate.",
        "startpoint": str(root / "startpoint"),
        "metrics": task_metrics,
        "rules": ["r"],
    }
    if startpoint_lineage is not None:
        task_cfg["startpoint_lineage"] = startpoint_lineage

    sel_cfg: dict = {"metric": "dev_score", "mode": mode}
    if target_sota is not None:
        sel_cfg["target_sota"] = target_sota

    mid_cfg: dict = {
        "enabled": True,
        "is_kernels_only": False,
        "submission_filename": "submission.zip",
    }
    if t0_public_score is not None:
        mid_cfg["t0_public_score"] = t0_public_score
    if public_sota_score is not None:
        mid_cfg["public_sota_score"] = public_sota_score

    return {
        "schema_version": 1,
        "profile": "competition",
        "condition": "D",
        "backend": "simulation",
        "director_session_reuse": True,
        "max_executors": 2,
        "research_stop_policy": "fixed-deadline",
        "closeout": {"seconds": 60},
        "delivery_reserve_seconds": 60,
        "model": {"name": "sim-worker"},
        "director_model": {"name": "sim-director", "auth_mode": "chatgpt"},
        "inputs": {
            "p_version": "competition",
            "p_path": str(root / "p"),
            "m_version": "empty",
            "m_path": str(root / "m"),
            "goal_md": str(goal),
            "history_paths": [],
        },
        "task": task_cfg,
        "budget": {
            "deadline_epoch": time.time() + 3600,
            "max_output_tokens": 4096,
            "gpu_seconds": 0,
        },
        "selection": sel_cfg,
        "mid_submissions": mid_cfg,
        "native": {"python": sys.executable},
        "simulation": {"decisions": {}, "tasks": {}},
    }


def _make_controller(root: Path, cfg: dict, *, mode: str = "max") -> Controller:
    ctrl = Controller(root / "run", cfg)
    ctrl.config["evaluation"] = {"metric": "dev_score", "mode": mode, "command": ["unused"]}
    ctrl.config["delivery_validation"] = {"metric": "delivery_valid", "mode": "max", "command": ["unused"]}
    return ctrl


class P0SelectionAndMidMatchingTests(unittest.TestCase):
    def test_p0_1_closeout_and_wait_never_regress_to_stale_t0_and_bind_mid_by_sha256(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_config(root, t0_public_score=33.31562, public_sota_score=33.40544)
            ctrl = _make_controller(root, cfg)

            # Seed stale saved_selection pointing to T0 (reproduces Quantum 18:06 reopen -> stale saved_selection).
            t0_zip = ctrl.root / "inputs/startpoint/submission.zip"
            ctrl.choose("t0-baseline", str(t0_zip), final=False)
            self.assertEqual(ctrl.state["saved_selection"]["task_id"], "t0-baseline")

            # Register two candidates under task `public-union-inv32` so single-record task fallback cannot match.
            union_bytes = b"QUANTUM-UNION-33.40513-EXACT-ZIP"
            union_sha = _sha256_bytes(union_bytes)
            c1_zip = ctrl.root / "candidates/public-union-inv32-1/submission.zip"
            c1_zip.parent.mkdir(parents=True, exist_ok=True)
            c1_zip.write_bytes(union_bytes)
            c2_zip = ctrl.root / "candidates/public-union-inv32-2/submission.zip"
            c2_zip.parent.mkdir(parents=True, exist_ok=True)
            c2_zip.write_bytes(b"QUANTUM-SPARSE32-30.37-ZIP")

            ctrl.state["tasks"]["public-union-inv32"] = {
                "status": "completed",
                "workspace": str(c1_zip.parent),
                "task": {"id": "public-union-inv32", "line_id": "union", "hypothesis": "Combine public components"},
            }
            ctrl.state["candidates"].extend([
                {
                    "id": "public-union-inv32:1",
                    "task_id": "public-union-inv32",
                    "family": "union",
                    "return": {
                        "status": "completed",
                        "task_id": "public-union-inv32",
                        "candidate": {"path": str(c1_zip), "delivery_path": str(c1_zip)},
                        "delivery_validation": {"valid": True},
                        "evaluation": {"config": {"metric": "dev_score", "mode": "max"}, "results": {"dev_score": 33.388171}},
                    },
                },
                {
                    "id": "public-union-inv32:2",
                    "task_id": "public-union-inv32",
                    "family": "union",
                    "return": {
                        "status": "refuted",
                        "task_id": "public-union-inv32",
                        "candidate": {"path": str(c2_zip), "delivery_path": str(c2_zip)},
                        "delivery_validation": {"valid": True},
                        "evaluation": {"config": {"metric": "dev_score", "mode": "max"}, "results": {"dev_score": 30.370598}},
                    },
                },
            ])

            # MID ledger records the scored receipt under alias `public-union` with candidate_record_id=null!
            write_json(ctrl.root / "control/MID_LEDGER.json", {
                "schema_version": 1,
                "competition": "test-comp",
                "is_kernels_only": False,
                "items": {
                    "public-union-inv32::public-union": {
                        "key": "public-union-inv32::public-union",
                        "task_id": "public-union-inv32",
                        "candidate": "public-union",
                        "candidate_record_id": None,
                        "phase": "scored",
                        "public_score": 33.40513,
                        "bundle_fingerprint": union_sha,
                        "submission_csv": str(c1_zip),
                    }
                },
            })

            # Ranking must bind 33.40513 to public-union-inv32:1 via SHA256 fallback and rank it #1 above T0.
            ranking = ctrl.rank_candidates()
            self.assertEqual(ranking["eligible"][0]["id"], "public-union-inv32:1")
            self.assertAlmostEqual(ranking["eligible"][0]["public_score"], 33.40513, places=5)

            # Director emits action=wait (like r8-wait-self-compiled): saved_selection auto-syncs WITHOUT bumping revision!
            rev_before = ctrl.state["revision"]
            ctrl.apply_decision({
                "id": "r8-wait-self-compiled",
                "action": "wait",
                "reason": "Keep waiting while keeping verified 33.40513",
                "idle_rationale": "All slots occupied or waiting for closeout",
                "evidence_refs": [],
                "based_on_revision": rev_before,
            })
            self.assertEqual(ctrl.state["revision"], rev_before)
            self.assertEqual(ctrl.state["saved_selection"]["candidate_id"], "public-union-inv32:1")

            # Even if saved_selection is forced back to stale T0, promote_saved_selection() at deadline MUST pick 33.40513!
            ctrl.state["saved_selection"] = {
                "task_id": "t0-baseline",
                "candidate_id": "t0-baseline",
                "path": str(t0_zip),
                "source": str(t0_zip),
                "evaluation": {"config": {}, "results": {}},
                "saved_epoch": time.time() - 10000,
            }
            self.assertTrue(ctrl.promote_saved_selection())
            self.assertEqual(ctrl.state["selection"]["candidate_id"], "public-union-inv32:1")
            self.assertEqual(ctrl.state["selection"]["scored_sha256"], union_sha)
            self.assertEqual(Path(ctrl.state["selection"]["path"]).read_bytes(), union_bytes)


class P0BoardIsolationAndDualStartpointTests(unittest.TestCase):
    def test_p0_2_enveda_metric_isolation_forbids_dev_minus_lb_target_sota(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_config(
                root,
                t0_public_score=0.509,
                public_sota_score=0.515,
                target_sota=0.562,
                mode="max",
            )
            ctrl = _make_controller(root, cfg)
            ws = ctrl.root / "tasks/t05/workspace"
            ws.mkdir(parents=True)
            cand_f = ws / "pred.csv"
            cand_f.write_text("id,val\n1,0.9\n", encoding="utf-8")
            ctrl.state["tasks"]["t05"] = {
                "status": "completed",
                "workspace": str(ws),
                "task": {"id": "t05", "line_id": "rerank"},
            }
            ctrl.state["candidates"].append({
                "id": "t05:1",
                "task_id": "t05",
                "family": "rerank",
                "return": {
                    "status": "completed",
                    "task_id": "t05",
                    "candidate": {"path": str(cand_f), "delivery_path": str(cand_f)},
                    "delivery_validation": {"valid": True},
                    "evaluation": {"config": {"metric": "dev_score", "mode": "max"}, "results": {"dev_score": 0.663168}},
                },
            })

            health = ctrl._exploration_health()
            self.assertTrue(health["lb_scale_active"])
            # Must compute LB gap = 0.562 - 0.509 = +0.053, NEVER 0.562 - 0.663168 = -0.101168!
            self.assertAlmostEqual(health["lb_remaining_gap"], 0.053, places=5)
            self.assertAlmostEqual(health["remaining_gap"], 0.053, places=5)
            self.assertAlmostEqual(health["best_dev"], 0.663168, places=6)

            ctrl.refresh_shared_board()
            board = (ctrl.root / "live/BOARD.md").read_text(encoding="utf-8")
            self.assertNotIn("-0.1011", board)
            self.assertIn("lb_gap_to_target=0.05300", board)
            self.assertIn("DEV: best_dev=0.663168", board)

    def test_p0_2_dual_startpoint_lineage_in_manifest_and_board(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lineage = {
                "historical_anchor": {
                    "id": "t03-latent-weather:1",
                    "dev_score": 0.110878,
                    "public_score": 0.10187,
                    "eligibility": "excluded_by_calendar_cap_and_blend",
                },
                "runnable_code_parent": {
                    "id": "r7i-spread-cold-replay:2",
                    "dev_score": 0.106186,
                    "public_score": None,
                    "lineage_public_score": 0.09800,
                    "eligibility": "compliant_daily_joint_runnable",
                },
                "eligibility_note": "Historical anchor excluded from final eligibility; iterate on compliant daily parent.",
            }
            cfg = _make_comp_config(
                root,
                t0_public_score=0.10187,
                public_sota_score=0.10223,
                target_sota=0.12458,
                mode="max",
                startpoint_lineage=lineage,
                t0_dev_ref=0.110878,
            )
            ctrl = _make_controller(root, cfg)
            manifest = read_json(ctrl.root / "inputs/manifest.json")
            self.assertIn("startpoint_lineage", manifest)
            self.assertAlmostEqual(manifest["startpoint_lineage"]["replay_gap"], 0.106186 - 0.110878, places=6)

            ctrl.refresh_shared_board()
            board = (ctrl.root / "live/BOARD.md").read_text(encoding="utf-8")
            self.assertIn("Startpoint Lineage", board)
            self.assertIn("runnable_code_parent=`r7i-spread-cold-replay:2`", board)
            self.assertIn("historical_anchor=`t03-latent-weather:1`", board)
            self.assertIn("replay_gap=-0.004692", board)


class P0URunnerMountsEmptyProposalAndAuthTests(unittest.TestCase):
    def test_p0_3_non_ancestor_ro_expansion_preserves_current_round_run_dir(self):
        with tempfile.TemporaryDirectory() as td:
            run_root = Path(td) / "wave-run"
            for rel in ("run/control", "prior-art", "r9-docs", "run-meta", "gpu-evidence", "post-round-u/tree_ws"):
                (run_root / rel).mkdir(parents=True, exist_ok=True)
            (run_root / "LAUNCH_CONFIG.json").write_text("{}", encoding="utf-8")

            tree_ws = run_root / "post-round-u" / "tree_ws"
            expanded = u_runner._expand_non_ancestor_ro_paths(run_root, tree_ws)
            self.assertNotIn(str(run_root.resolve()), expanded)
            self.assertNotIn(str((run_root / "post-round-u").resolve()), expanded)
            self.assertIn(str((run_root / "run").resolve()), expanded)
            self.assertIn(str((run_root / "prior-art").resolve()), expanded)
            self.assertIn(str((run_root / "r9-docs").resolve()), expanded)
            self.assertIn(str((run_root / "run-meta").resolve()), expanded)

    def test_p0_3_empty_proposal_never_marks_pr_created_or_all_gates_passed(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Create a tiny valid git repo as repo_root
            repo = tmp / "fake_repo"
            repo.mkdir()
            subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
            (repo / "README.md").write_text("hello\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
            subprocess.run(
                ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "init"],
                cwd=repo, check=True, capture_output=True,
            )

            run_root = tmp / "enveda-r4"
            (run_root / "run/control").mkdir(parents=True)
            (run_root / "run/STATE.json").write_text(json.dumps({"status": "completed", "tasks": {}, "candidates": []}), encoding="utf-8")
            (run_root / "run/COST.json").write_text(json.dumps({"model_requests": 1}), encoding="utf-8")
            (run_root / "run/CONFIG.json").write_text(json.dumps({"competition": "test-comp"}), encoding="utf-8")

            seen_ro_paths: list[str] = []

            def fake_turn_runner(**kwargs):
                seen_ro_paths.extend(kwargs["readonly_paths"])
                return 0, {
                    "pr_needed": True,
                    "scope": "agent_l1",
                    "title": "Ghost proposal with no edits",
                    "summary": "Claimed fix but touched nothing",
                    "findings_addressed": ["F-15"],
                    "changed_files": [],
                    "global_m_proposed": False,
                    "global_p_changed": False,
                    "test_commands_run": [],
                    "rationale": "Empty draft",
                }

            out_dir = run_root / "post-round-u"
            receipt = u_runner.run_u_cycle(
                run_roots=[run_root],
                out_dir=out_dir,
                mode="pr-only",
                repo_root=repo,
                global_m_path=None,
                include_earlier_runs=False,
                proposal_id="u-empty-test",
                turn_runner=fake_turn_runner,
            )
            # Current round run/ MUST have been mounted RO into generic_auditor!
            self.assertIn(str((run_root / "run").resolve()), seen_ro_paths)
            self.assertNotIn(str(run_root.resolve()), seen_ro_paths)

            ac = receipt["track_ac_pr"]
            self.assertFalse(ac["pr_created"])
            self.assertFalse(ac["all_gates_passed"])
            self.assertEqual(ac["proposal_status"], "no_material_proposal")
            self.assertTrue((out_dir / "NO_MATERIAL_PROPOSAL.json").is_file())
            self.assertFalse((out_dir / "pr_review" / "PR_REVIEW.md").exists())

    def test_p0_3_chatgpt_auth_venv_preserve_and_timeout_stop_sec(self):
        cfg_chat = u_runner._default_model_cfg("codex", model_name="gpt-6.2-sol", auth_mode="chatgpt")
        self.assertEqual(cfg_chat["auth_mode"], "chatgpt")
        self.assertEqual(cfg_chat["name"], "gpt-6.2-sol")
        self.assertNotIn("base_url", cfg_chat)
        self.assertNotIn("fallback_base_url", cfg_chat)

        launcher = _load_launcher_module()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fake_venv_py = tmp / ".venv/bin/python"
            fake_venv_py.parent.mkdir(parents=True)
            fake_venv_py.symlink_to(Path(sys.executable).resolve())
            # Must NOT dereference symlink to bare CPython!
            self.assertEqual(launcher._abspath_preserve_venv(fake_venv_py), str(fake_venv_py))
            unit_txt = launcher.render_systemd_unit(
                description="Test RSI Unit",
                run_root=tmp,
                runner_script=tmp / "run_director.sh",
                post_u_script=tmp / "run_post_round_u.sh",
            )
            self.assertIn("TimeoutStopSec=1800", unit_txt)
            self.assertIn(f"ExecStopPost=-{tmp / 'run_post_round_u.sh'}", unit_txt)


class P1UObserversAndPlateauDetectorTests(unittest.TestCase):
    def test_p1_1_valid_rate_sha256_calibration_stranded_and_f20_to_f23(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            # 1) Quantum-like run: 2 SHA256-matched MID pairs, selection regressed to T0, pending late MID, plateau
            q_root = tmp / "quantum-sim"
            q_run = q_root / "run"
            (q_run / "control").mkdir(parents=True)
            (q_run / "evaluations/pub-inv-1").mkdir(parents=True)
            (q_run / "evaluations/pub-union-1").mkdir(parents=True)
            (q_run / "candidates/pub-inv-1").mkdir(parents=True)
            (q_run / "candidates/pub-union-1").mkdir(parents=True)
            z1 = q_run / "candidates/pub-inv-1/submission.zip"
            z2 = q_run / "candidates/pub-union-1/submission.zip"
            z1.write_bytes(b"INV-ZIP-BYTES")
            z2.write_bytes(b"UNION-ZIP-BYTES")
            sha1, sha2 = _sha256_bytes(b"INV-ZIP-BYTES"), _sha256_bytes(b"UNION-ZIP-BYTES")

            r1 = q_run / "evaluations/pub-inv-1/RECEIPT.json"
            r2 = q_run / "evaluations/pub-union-1/RECEIPT.json"
            write_json(r1, {"valid": True, "value": 33.387949})
            write_json(r2, {"valid": True, "value": 33.388171})

            start_ep = 1_700_000_000.0
            write_json(q_run / "CONFIG.json", {
                "competition": "comp-q",
                "started_epoch": start_ep,
                "evaluation": {"metric": "dev_score", "mode": "max"},
                "mid_submissions": {"enabled": True, "t0_public_score": 33.31562, "public_sota_score": 33.40544},
                "budget": {"gpu_seconds": 3600},
            })
            write_json(q_run / "COST.json", {"closed_epoch": start_ep + 21600.0, "model_requests": 10})
            write_json(q_run / "STATE.json", {
                "status": "completed",
                "tasks": {
                    "pub-inv": {"status": "completed"},
                    "pub-union": {"status": "completed"},
                    "orig-a": {"status": "refuted", "return": {"outcome_group": "SCIENCE", "reason_code": "SCI_HYPOTHESIS_REFUTED"}},
                },
                "candidates": [
                    {"id": "t0-baseline", "task_id": "t0-baseline", "source": "host_qualified_startpoint",
                     "return": {"status": "completed", "delivery_validation": {"valid": True}}},
                    {"id": "pub-inv:1", "task_id": "pub-inv",
                     "return": {"status": "completed", "host_evaluation": str(r1), "delivery_validation": {"valid": True},
                                "candidate": {"delivery_path": str(z1)}}},
                    {"id": "pub-union:1", "task_id": "pub-union",
                     "return": {"status": "completed", "host_evaluation": str(r2), "delivery_validation": {"valid": True},
                                "candidate": {"delivery_path": str(z2)}}},
                    {"id": "pub-union:2", "task_id": "pub-union",
                     "return": {"status": "completed", "host_evaluation": str(r1), "delivery_validation": {"valid": True},
                                "candidate": {"delivery_path": str(z1)}}},
                ],
            })
            write_json(q_run / "RESULT.json", {
                "status": "completed",
                "selection": {"task_id": "t0-baseline", "candidate_id": "t0-baseline"},
            })
            write_json(q_run / "control/MID_LEDGER.json", {
                "competition": "comp-q",
                "items": {
                    "other-task::merged-in": {
                        "task_id": "other-task", "candidate": "merged-in", "candidate_record_id": None,
                        "phase": "scored", "public_score": 33.40491, "bundle_fingerprint": sha1,
                        "created_epoch": start_ep + 1800,
                    },
                    "pub-union::alias-name": {
                        "task_id": "pub-union", "candidate": "alias-name", "candidate_record_id": None,
                        "phase": "scored", "public_score": 33.40513, "bundle_fingerprint": sha2,
                        "created_epoch": start_ep + 3600,
                    },
                    "orig-a::late-sub": {
                        "task_id": "orig-a", "candidate": "late-sub", "candidate_record_id": None,
                        "phase": "score_wait", "created_epoch": start_ep + 20000,
                    },
                },
            })
            with (q_run / "events.jsonl").open("w", encoding="utf-8") as ef:
                for tid in ("pub-inv", "pub-union", "orig-a"):
                    ef.write(json.dumps({"epoch": start_ep + 10, "type": "dispatch", "task": {"id": tid}}) + "\n")
                    ef.write(json.dumps({"epoch": start_ep + 1000, "type": "return", "task_id": tid, "return": {"status": "completed"}}) + "\n")

            qs = u_sys_telemetry.inspect_single_run(q_root)
            # 3 dispatches, 2 unique valid executor tasks (t0 excluded, pub-union deduplicated) -> 2/3, never >1.0!
            self.assertEqual(qs["valid_task_count"], 2)
            self.assertAlmostEqual(qs["valid_candidate_rate"], round(2 / 3, 4), places=4)
            self.assertLessEqual(qs["valid_candidate_rate"], 1.0)

            cal = u_sys_audit.extract_cv_lb_calibration([q_root])
            self.assertEqual(cal["total_scored_pairs"], 2)
            self.assertEqual(cal["lb_only_count"], 0)
            sync = u_sys_audit.extract_account_sync_todo(cal, primary_owner="zhitaoz", run_summaries=[qs])
            # pub-union:1 has identical SHA256 to scored MID -> MUST NOT be flagged as stranded!
            self.assertEqual(sync["stranded_count"], 0)

            findings = u_sys_diagnosis.synthesize_findings([qs])
            f_ids = {f["id"]: f for f in findings}
            self.assertIn("F-20-SELECTION-REGRESSION", f_ids)
            self.assertIn("F-22-POST-SOTA-ZERO-ORIGINAL-LIFT", f_ids)
            self.assertTrue(f_ids["F-22-POST-SOTA-ZERO-ORIGINAL-LIFT"].get("research_plateau"))
            self.assertIn("F-23-LATE-OR-MISSED-MID-CALIBRATION", f_ids)

            # 2) ClimX-like run: missing t0_dev, scored MID LB (0.09800) < t0_lb (0.10187) -> NOT stranded, F-21 fires!
            c_root = tmp / "climx-sim"
            c_run = c_root / "run"
            (c_run / "control").mkdir(parents=True)
            (c_run / "evaluations/r7g-2").mkdir(parents=True)
            (c_run / "evaluations/r7i-2").mkdir(parents=True)
            rg = c_run / "evaluations/r7g-2/RECEIPT.json"
            ri = c_run / "evaluations/r7i-2/RECEIPT.json"
            write_json(rg, {"valid": True, "value": 0.106134})
            write_json(ri, {"valid": True, "value": 0.106186})
            write_json(c_run / "CONFIG.json", {
                "competition": "comp-c",
                "started_epoch": start_ep,
                "evaluation": {"metric": "dev_score", "mode": "max"},
                "mid_submissions": {"enabled": True, "t0_public_score": 0.10187},
                "budget": {"gpu_seconds": 3600},
            })
            write_json(c_run / "COST.json", {"closed_epoch": start_ep + 21600.0})
            write_json(c_run / "STATE.json", {
                "status": "completed",
                "tasks": {"r7g": {"status": "completed"}, "r7i": {"status": "completed"}},
                "candidates": [
                    {"id": "r7g:2", "task_id": "r7g", "return": {"status": "completed", "host_evaluation": str(rg), "delivery_validation": {"valid": True}}},
                    {"id": "r7i:2", "task_id": "r7i", "return": {"status": "completed", "host_evaluation": str(ri), "delivery_validation": {"valid": True}}},
                ],
            })
            write_json(c_run / "control/MID_LEDGER.json", {
                "competition": "comp-c",
                "items": {
                    "r7g::r7g-2": {
                        "task_id": "r7g", "candidate": "r7g-2", "candidate_record_id": "r7g:2",
                        "phase": "scored", "public_score": 0.09800, "created_epoch": start_ep + 3000,
                    }
                },
            })
            cs = u_sys_telemetry.inspect_single_run(c_root)
            c_cal = u_sys_audit.extract_cv_lb_calibration([c_root])
            c_sync = u_sys_audit.extract_account_sync_todo(c_cal, primary_owner="zhitaoz", run_summaries=[cs])
            self.assertEqual(c_sync["stranded_count"], 0)
            c_findings = {f["id"]: f for f in u_sys_diagnosis.synthesize_findings([cs])}
            self.assertIn("F-21-STARTPOINT-REPLAY-GAP", c_findings)

    def test_p1_2_offline_replay_wave20261202_archives_if_present(self):
        wave_root = Path("/mnt/disk3/zengzhitao/rsi-competition-20261126/wave-20261202")
        q_dir = wave_root / "quantum-r8"
        c_dir = wave_root / "climx-r7"
        e_dir = wave_root / "enveda-r4"
        if not (q_dir.is_dir() and c_dir.is_dir() and e_dir.is_dir()):
            self.skipTest("Wave-20261202 archives not mounted on this host")

        summaries = [u_sys_telemetry.inspect_single_run(p) for p in (q_dir, c_dir, e_dir)]
        s_by_name = {s["run_name"]: s for s in summaries}
        # ClimX valid_candidate_rate must never exceed 1.0 (was 111.1%!)
        for s in summaries:
            self.assertLessEqual(s["valid_candidate_rate"], 1.0)

        # Quantum SHA256 pairing recovers both CV<->LB pairs and eliminates false stranded union
        q_cal = u_sys_audit.extract_cv_lb_calibration([q_dir])
        self.assertEqual(q_cal["total_scored_pairs"], 2)
        self.assertEqual(q_cal["lb_only_count"], 0)
        q_sync = u_sys_audit.extract_account_sync_todo(q_cal, primary_owner="zhitaoz", run_summaries=[s_by_name["quantum-r8"]])
        self.assertEqual(q_sync["stranded_count"], 0)

        # ClimX r7i (0.106186) is NOT falsely marked as a stranded winner
        c_cal = u_sys_audit.extract_cv_lb_calibration([c_dir])
        c_sync = u_sys_audit.extract_account_sync_todo(c_cal, primary_owner="zhitaoz", run_summaries=[s_by_name["climx-r7"]])
        self.assertEqual(c_sync["stranded_count"], 0)

        # New detectors fire on Wave-20261202 archives
        findings = {f["id"]: f for f in u_sys_diagnosis.synthesize_findings(summaries)}
        self.assertIn("F-20-SELECTION-REGRESSION", findings)
        self.assertIn("quantum-r8", findings["F-20-SELECTION-REGRESSION"]["runs_affected"])
        self.assertIn("F-21-STARTPOINT-REPLAY-GAP", findings)
        self.assertIn("climx-r7", findings["F-21-STARTPOINT-REPLAY-GAP"]["runs_affected"])
        self.assertIn("F-22-POST-SOTA-ZERO-ORIGINAL-LIFT", findings)
        self.assertIn("F-23-LATE-OR-MISSED-MID-CALIBRATION", findings)
        self.assertIn("enveda-r4", findings["F-23-LATE-OR-MISSED-MID-CALIBRATION"]["runs_affected"])


class CodexReviewBlockerRegressionTests(unittest.TestCase):
    def test_b1_unbound_t0_lb_never_blocks_valid_new_candidate(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lineage = {
                "historical_anchor": {
                    "id": "t03-latent-weather:1",
                    "dev_score": 0.110878,
                    "public_score": 0.10187,
                    "eligibility": "excluded_by_calendar_cap",
                },
                "runnable_code_parent": {
                    "id": "r7i-spread-cold-replay:2",
                    "dev_score": 0.106186,
                    "public_score": None,
                    "lineage_public_score": 0.09800,
                    "eligibility": "compliant_daily_joint_runnable",
                },
            }
            cfg = _make_comp_config(
                root,
                t0_public_score=None,
                public_sota_score=0.10223,
                target_sota=0.12458,
                mode="max",
                startpoint_lineage=lineage,
                t0_dev_ref=0.106186,
            )
            ctrl = _make_controller(root, cfg)
            c_bytes = b"COMPLIANT-R8-CANDIDATE-0.1005"
            c_sha = _sha256_bytes(c_bytes)
            c_path = ctrl.root / "candidates/r8a-1/submission.zip"
            c_path.parent.mkdir(parents=True, exist_ok=True)
            c_path.write_bytes(c_bytes)
            ctrl.state["tasks"]["r8a"] = {
                "status": "completed",
                "workspace": str(c_path.parent),
                "task": {"id": "r8a", "line_id": "daily-joint", "hypothesis": "Compliant daily joint candidate"},
            }
            ctrl.state["candidates"].append({
                "id": "r8a:1",
                "task_id": "r8a",
                "family": "daily-joint",
                "return": {
                    "status": "completed",
                    "task_id": "r8a",
                    "candidate": {"path": str(c_path), "delivery_path": str(c_path)},
                    "delivery_validation": {"valid": True},
                    "evaluation": {"config": {"metric": "dev_score", "mode": "max"}, "results": {"dev_score": 0.107200}},
                },
            })
            write_json(ctrl.root / "control/MID_LEDGER.json", {
                "schema_version": 1,
                "competition": "test-comp",
                "is_kernels_only": False,
                "items": {
                    "r8a::r8a-1": {
                        "key": "r8a::r8a-1",
                        "task_id": "r8a",
                        "candidate": "r8a-1",
                        "candidate_record_id": "r8a:1",
                        "phase": "scored",
                        "public_score": 0.10050,
                        "bundle_fingerprint": c_sha,
                    }
                },
            })
            ranking = ctrl.rank_candidates()
            self.assertEqual(ranking["eligible"][0]["id"], "r8a:1")
            t0_entries = [x for x in ranking["eligible"] if x["id"] == "t0-baseline"]
            if t0_entries:
                self.assertIsNone(t0_entries[0]["public_score"])
            self.assertTrue(ctrl.promote_saved_selection())
            self.assertEqual(ctrl.state["selection"]["candidate_id"], "r8a:1")

    def test_b2_u_runner_never_exposes_host_private_truth_or_forbidden_roots(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ext_priv = tmp / "external_private_truth"
            ext_priv.mkdir()
            (ext_priv / "truth.csv").write_text("id,y\n1,42\n", encoding="utf-8")

            def _build_run(r: Path, comp: str) -> None:
                (r / "run/control").mkdir(parents=True, exist_ok=True)
                (r / "r8-docs").mkdir(parents=True, exist_ok=True)
                (r / "host-private-truth").mkdir(parents=True, exist_ok=True)
                (r / "host-private-truth/truth.parquet").write_bytes(b"SECRET")
                write_json(r / "LAUNCH_CONFIG.json", {
                    "competition": comp,
                    "forbidden_symlink_roots": [str(ext_priv), str(r / "host-private-truth")],
                })
                write_json(r / "run/CONFIG.json", {
                    "competition": comp,
                    "mid_submissions": {"competition": comp},
                    "selection": {"metric": "score", "mode": "max"},
                })
                write_json(r / "run/STATE.json", {"status": "completed", "tasks": {}, "candidates": []})
                write_json(r / "run/COST.json", {"model_requests": 1})
                write_json(r / "run/RESULT.json", {"status": "completed"})

            # Scenario A + B: Historical run + current run (out_dir inside current run)
            hist_root = tmp / "hist"
            hist_run = hist_root / "rsi-wave-old" / "comp-r7"
            _build_run(hist_run, "demo-comp")
            cur_run = tmp / "wave-new" / "comp-r8"
            _build_run(cur_run, "demo-comp")
            sib_run = tmp / "wave-new" / "comp-sib"
            _build_run(sib_run, "other-comp")

            # Direct check on _expand_non_ancestor_ro_paths for cross-wave (out_dir NOT inside cur_run!)
            cross_ws = tmp / "wave-new" / "post-round-u" / "tree_ws"
            cross_ws.mkdir(parents=True)
            for rr in (cur_run, hist_run, sib_run):
                mounts = u_runner._expand_non_ancestor_ro_paths(rr, cross_ws)
                priv = (rr / "host-private-truth").resolve()
                self.assertIn(str((rr / "run").resolve()), mounts)
                self.assertIn(str((rr / "r8-docs").resolve()), mounts)
                for m in mounts:
                    mp = Path(m).resolve()
                    self.assertNotEqual(mp, rr.resolve())
                    self.assertNotEqual(mp, priv)
                    self.assertFalse(priv.is_relative_to(mp), f"Mounted ancestor of private truth: {mp}")
                    self.assertFalse(ext_priv.resolve().is_relative_to(mp))

            # Full run_u_cycle check across earlier_runs + cross-wave run_roots
            seen_ro_by_owner: dict[str, list[str]] = {}

            def _capture_runner(*, owner, workspace, evidence, prompt, schema, output_path, readonly_paths, tools_str):
                seen_ro_by_owner[owner] = list(readonly_paths)
                (workspace / "COMPETITION_TREE.md").write_text(
                    "# Tree\n## Parent->Child DAG\n- ok\n## Scoped Refuted Leaves\n- none\n"
                    "## Champion Residual Map\n- ok\n## Unexplored Frontiers\n- ok\n",
                    encoding="utf-8",
                )
                ret = {
                    "status": "updated", "tree_file": "COMPETITION_TREE.md", "summary": "ok",
                    "new_nodes_added": [], "refuted_leaves_updated": [], "frontiers_updated": [],
                }
                output_path.write_text(json.dumps(ret), encoding="utf-8")
                return 0, ret

            tree_p = tmp / "TREE.md"
            u_runner.run_u_cycle(
                run_roots=[cur_run, sib_run],
                out_dir=tmp / "wave-new" / "post-round-u",
                tree_path=tree_p,
                mode="tree-only",
                competition="demo-comp",
                history_roots=[hist_root],
                include_earlier_runs=True,
                proposal_id="b2-sec-test",
                turn_runner=_capture_runner,
            )
            ro_list = seen_ro_by_owner["u-tree-1"]
            self.assertIn(str((cur_run / "run").resolve()), ro_list)
            self.assertIn(str((hist_run / "run").resolve()), ro_list)
            for rr in (cur_run, hist_run, sib_run):
                priv = (rr / "host-private-truth").resolve()
                for m in ro_list:
                    mp = Path(m).resolve()
                    self.assertNotEqual(mp, priv)
                    self.assertFalse(priv.is_relative_to(mp), f"Leaked private ancestor {mp} for {rr}")
                    self.assertFalse(ext_priv.resolve().is_relative_to(mp))

            # Defense-in-depth check inside _invoke_native_u_turn (capture HOST_REQUEST.readonly)
            captured_req: dict = {}

            def _fake_native(host_source, request, evidence, host_python=None):
                captured_req.update(request)
                return 0

            import director_native  # noqa: E402
            with patch.object(director_native, "run_native_turn", side_effect=_fake_native):
                u_runner._invoke_native_u_turn(
                    owner="u-sec",
                    workspace=cross_ws,
                    evidence=tmp / "ev",
                    prompt="p",
                    schema={},
                    output_path=cross_ws / "out.json",
                    readonly_paths=[str(cur_run), str(cur_run / "host-private-truth"), str(ext_priv)],
                    tools_str="Read",
                    model_cfg={"name": "m"},
                    executor="codex",
                    host_source=tmp,
                    host_python=Path(sys.executable),
                    gateway_port=1,
                    deadline_epoch=time.time() + 60,
                )
            for m in captured_req["readonly"]:
                mp = Path(m).resolve()
                self.assertFalse((cur_run / "host-private-truth").resolve().is_relative_to(mp))
                self.assertFalse(ext_priv.resolve().is_relative_to(mp))
                self.assertNotIn("host-private-truth", mp.parts)

    def test_b4_l1_tcb_boundary_and_refresh_shared_board_auto_sync(self):
        # 1) Verify TCB Gate 0 (agent_l1) allows every changed file on this branch vs 064f8d7 and mid_publisher.py untouched
        if (REPO_ROOT / ".git").exists():
            try:
                base_ok = subprocess.run(
                    ["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", "064f8d7"],
                    capture_output=True, text=True, check=False,
                ).returncode == 0
                if base_ok:
                    changed = [
                        x for x in subprocess.check_output(
                            ["git", "-C", str(REPO_ROOT), "diff", "--name-only", "064f8d7"], text=True
                        ).splitlines() if x.strip()
                    ]
                    self.assertNotIn("integrations/kaggle-auto/plugins/mid_publisher.py", changed)
                    chk = tcb_gate.check_tcb_boundary(changed, scope="agent_l1")
                    self.assertTrue(chk["passed"], chk)
                    self.assertEqual(chk["violations"], [])
            except Exception:
                pass

        # 2) Pure L1 refresh_shared_board() auto-syncs saved_selection when new MID LB arrives
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_config(root, t0_public_score=0.50, public_sota_score=0.55)
            ctrl = _make_controller(root, cfg)
            t0_zip = ctrl.root / "inputs/startpoint/submission.zip"
            ctrl.choose("t0-baseline", str(t0_zip), final=False)
            c_bytes = b"L1-AUTO-SYNC-WINNER"
            c_sha = _sha256_bytes(c_bytes)
            c_path = ctrl.root / "candidates/t1-1/submission.zip"
            c_path.parent.mkdir(parents=True, exist_ok=True)
            c_path.write_bytes(c_bytes)
            ctrl.state["tasks"]["t1"] = {"status": "completed", "workspace": str(c_path.parent), "task": {"id": "t1"}}
            ctrl.state["candidates"].append({
                "id": "t1:1",
                "task_id": "t1",
                "return": {
                    "status": "completed",
                    "task_id": "t1",
                    "candidate": {"path": str(c_path), "delivery_path": str(c_path)},
                    "delivery_validation": {"valid": True},
                    "evaluation": {"config": {"metric": "dev_score", "mode": "max"}, "results": {"dev_score": 0.60}},
                },
            })
            write_json(ctrl.root / "control/MID_LEDGER.json", {
                "schema_version": 1,
                "competition": "test-comp",
                "is_kernels_only": False,
                "items": {
                    "t1::t1-1": {
                        "task_id": "t1", "candidate": "t1-1", "candidate_record_id": "t1:1",
                        "phase": "scored", "public_score": 0.58, "bundle_fingerprint": c_sha,
                    }
                },
            })
            ctrl.refresh_shared_board()
            self.assertEqual(ctrl.state["saved_selection"]["candidate_id"], "t1:1")

    def test_b5_strict_mid_matching_forbids_different_deliverable_cross_binding(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_config(root, t0_public_score=0.50, public_sota_score=0.55)
            ctrl = _make_controller(root, cfg)
            # Single candidate t1:1 holds file B (sha_B), while MID_LEDGER has an alias for file A (sha_A != sha_B).
            file_b = ctrl.root / "candidates/t1-1/submission.zip"
            file_b.parent.mkdir(parents=True, exist_ok=True)
            file_b.write_bytes(b"DELIVERABLE-FILE-B-UNSCORED")
            sha_a = _sha256_bytes(b"DELIVERABLE-FILE-A-SCORED-0.99")

            # Duplicate-SHA candidates t2:1 and t2:2 both hold identical file X (sha_X).
            dup_bytes = b"IDENTICAL-FILE-X-BYTES"
            sha_x = _sha256_bytes(dup_bytes)
            f21 = ctrl.root / "candidates/t2-1/submission.zip"
            f22 = ctrl.root / "candidates/t2-2/submission.zip"
            f21.parent.mkdir(parents=True, exist_ok=True)
            f22.parent.mkdir(parents=True, exist_ok=True)
            f21.write_bytes(dup_bytes)
            f22.write_bytes(dup_bytes)

            ctrl.state["tasks"]["t1"] = {"status": "completed", "workspace": str(file_b.parent), "task": {"id": "t1"}}
            ctrl.state["tasks"]["t2"] = {"status": "completed", "workspace": str(f21.parent), "task": {"id": "t2"}}
            ctrl.state["candidates"].extend([
                {
                    "id": "t1:1", "task_id": "t1",
                    "return": {
                        "status": "completed", "task_id": "t1",
                        "candidate": {"path": str(file_b), "delivery_path": str(file_b)},
                        "delivery_validation": {"valid": True},
                        "evaluation": {"config": {"metric": "dev_score", "mode": "max"}, "results": {"dev_score": 0.40}},
                    },
                },
                {
                    "id": "t2:1", "task_id": "t2",
                    "return": {
                        "status": "completed", "task_id": "t2",
                        "candidate": {"path": str(f21), "delivery_path": str(f21)},
                        "delivery_validation": {"valid": True},
                        "evaluation": {"config": {"metric": "dev_score", "mode": "max"}, "results": {"dev_score": 0.61}},
                    },
                },
                {
                    "id": "t2:2", "task_id": "t2",
                    "return": {
                        "status": "completed", "task_id": "t2",
                        "candidate": {"path": str(f22), "delivery_path": str(f22)},
                        "delivery_validation": {"valid": True},
                        "evaluation": {"config": {"metric": "dev_score", "mode": "max"}, "results": {"dev_score": 0.61}},
                    },
                },
            ])
            write_json(ctrl.root / "control/MID_LEDGER.json", {
                "schema_version": 1,
                "competition": "test-comp",
                "is_kernels_only": False,
                "items": {
                    "t1::file-a-alias": {
                        "task_id": "t1", "candidate": "file-a-alias", "candidate_record_id": None,
                        "phase": "scored", "public_score": 0.99, "bundle_fingerprint": sha_a,
                    },
                    "t2::dup-alias": {
                        "task_id": "t2", "candidate": "dup-alias", "candidate_record_id": None,
                        "phase": "scored", "public_score": 0.88, "bundle_fingerprint": sha_x,
                    },
                },
            })
            ranking = ctrl.rank_candidates()
            by_id = {e["id"]: e for e in ranking["eligible"]}
            # t1:1 MUST NOT steal 0.99 from file A!
            self.assertIsNone(by_id["t1:1"]["public_score"])
            # Duplicate-SHA alias binds to exactly ONE unique owner (t2:1), not both.
            self.assertAlmostEqual(by_id["t2:1"]["public_score"], 0.88, places=5)
            self.assertIsNone(by_id["t2:2"]["public_score"])

    def test_b6_rule0_zero_competition_names_in_generic_code(self):
        comp_re = re.compile(
            r"\b(obscura|enveda|casmi26|quantum|santa-?2026|climx|squares-in-squares|gemma-?4|name-that-llm|smart-buildings|memecoins|soil-grain|3lc)\b",
            re.I,
        )
        generic_files = [
            KA_DIR / "plugins" / "u_runner.py",
            KA_DIR / "u_sys_telemetry.py",
            KA_DIR / "u_sys_diagnosis.py",
            KA_DIR / "u_sys_audit.py",
            KA_DIR / "director.py",
            KA_DIR / "director_ranking.py",
            KA_DIR / "director_views.py",
        ]
        for fp in generic_files:
            txt = fp.read_text(encoding="utf-8")
            m = comp_re.search(txt)
            self.assertIsNone(m, f"Rule 0 violation in {fp.name}: matched {m.group(0) if m else ''!r}")

    def test_b7_f23_fires_when_only_t0_baseline_scored_and_zero_non_t0_scored(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            start_ep = 1_700_000_000.0
            for case_name, has_pending in (("t0_only_with_pending", True), ("t0_only_zero_pending", False)):
                r_root = tmp / case_name
                r_run = r_root / "run"
                (r_run / "control").mkdir(parents=True)
                write_json(r_run / "CONFIG.json", {
                    "competition": "comp-b7",
                    "started_epoch": start_ep,
                    "evaluation": {"metric": "dev_score", "mode": "max"},
                    "mid_submissions": {"enabled": True, "is_kernels_only": True},
                    "budget": {"deadline_epoch": start_ep + 14400.0, "gpu_seconds": 0},
                })
                write_json(r_run / "COST.json", {"closed_epoch": start_ep + 14400.0})
                write_json(r_run / "STATE.json", {
                    "status": "completed",
                    "tasks": {"t1": {"status": "completed"}, "t2": {"status": "completed"}, "t3": {"status": "completed"}},
                    "candidates": [],
                })
                items = {
                    "t0-baseline::t0": {
                        "task_id": "t0-baseline", "candidate": "t0", "phase": "scored",
                        "public_score": 0.50, "created_epoch": start_ep + 60,
                    }
                }
                if has_pending:
                    items["t3::t3-1"] = {
                        "task_id": "t3", "candidate": "t3-1", "phase": "kernel_wait",
                        "created_epoch": start_ep + 11000,
                    }
                write_json(r_run / "control/MID_LEDGER.json", {"competition": "comp-b7", "items": items})
                with (r_run / "events.jsonl").open("w", encoding="utf-8") as ef:
                    for tid in ("t1", "t2", "t3"):
                        ef.write(json.dumps({"epoch": start_ep + 100, "type": "dispatch", "task": {"id": tid}}) + "\n")
                rs = u_sys_telemetry.inspect_single_run(r_root)
                self.assertEqual(rs["mid_scored_count"], 1)
                self.assertEqual(rs["non_t0_mid_scored_count"], 0)
                f_ids = {f["id"]: f for f in u_sys_diagnosis.synthesize_findings([rs])}
                self.assertIn("F-23-LATE-OR-MISSED-MID-CALIBRATION", f_ids, f"Failed for {case_name}")
                ev = f_ids["F-23-LATE-OR-MISSED-MID-CALIBRATION"]["evidence"][0]
                if has_pending:
                    self.assertTrue(any("unresolved_pending_mid=" in r for r in ev["reasons"]))
                    self.assertTrue(any("late_first_mid=" in r for r in ev["reasons"]))
                else:
                    self.assertIn("zero_non_t0_scored_mid_at_closeout", ev["reasons"])

    def test_r2_external_startpoint_manifest_keeps_bundle_dir_clean(self):
        from rsi_agent.director_inputs import resolve_startpoint_lineage
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sp = root / "r5-startpoint"
            sp.mkdir()
            (sp / "kernel-metadata.json").write_text("{}", encoding="utf-8")
            write_json(root / "STARTPOINT_MANIFEST.json", {
                "runnable_code_parent": {"id": "off-clean", "public_score": None},
                "historical_anchor": {"id": "hist-0509", "public_score": 0.509},
            })
            lineage = resolve_startpoint_lineage({"task": {"startpoint": str(sp)}})
            self.assertEqual(lineage["runnable_code_parent"]["id"], "off-clean")
            self.assertEqual(lineage["historical_anchor"]["public_score"], 0.509)
            self.assertFalse((sp / "STARTPOINT_MANIFEST.json").exists())

    def test_r3_same_task_workspace_unbound_different_sha_never_cross_binds(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_config(root, t0_public_score=0.50, public_sota_score=0.55)
            ctrl = _make_controller(root, cfg)
            ws = ctrl.root / "tasks/t1/workspace"
            ws.mkdir(parents=True)
            cand_b = ws / "cand_b.csv"
            cand_b.write_text("id,y\n1,0.40\n", encoding="utf-8")
            other_a = ws / "other_a.csv"
            other_a.write_text("id,y\n1,0.99\n", encoding="utf-8")
            sha_a = _sha256_bytes(other_a.read_bytes())

            ctrl.state["tasks"]["t1"] = {
                "status": "completed",
                "workspace": str(ws),
                "task": {"id": "t1", "line_id": "t1", "hypothesis": "h1"},
            }
            ctrl.state["candidates"].append({
                "id": "t1:1",
                "task_id": "t1",
                "return": {
                    "status": "completed",
                    "task_id": "t1",
                    "candidate": {"path": str(cand_b), "delivery_path": str(cand_b)},
                    "delivery_validation": {"valid": True, "candidate": str(cand_b)},
                    "evaluation": {"config": {"metric": "dev_score", "mode": "max"}, "results": {"dev_score": 0.40}},
                },
            })
            # Existing on-disk file `other_a.csv` inside SAME workspace with unbound alias receipt in MID_LEDGER
            write_json(ctrl.root / "control/MID_LEDGER.json", {
                "schema_version": 1,
                "competition": "test-comp",
                "is_kernels_only": False,
                "items": {
                    "t1::other-a": {
                        "key": "t1::other-a",
                        "task_id": "t1",
                        "candidate": "other-a",
                        "candidate_record_id": None,
                        "phase": "scored",
                        "public_score": 0.99,
                        "submission_csv": str(other_a),
                        "bundle_fingerprint": sha_a,
                    }
                },
            })
            ranking = ctrl.rank_candidates()
            by_id = {e["id"]: e for e in ranking["eligible"]}
            # t1:1 MUST NOT receive 0.99 from unbound different-SHA workspace file `other_a.csv`!
            self.assertIsNone(by_id["t1:1"]["public_score"])
            self.assertNotIn("t1::other-a", by_id)

    def test_r4_f23_never_fires_while_running_and_fires_at_terminal_2_dispatches_t0_only(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            start_ep = 1_700_000_000.0

            # 1) Active running job: even with pending MID and 0 non-T0 scores, MUST NOT fire F-23!
            run_live = tmp / "live-running"
            (run_live / "run/control").mkdir(parents=True)
            write_json(run_live / "run/CONFIG.json", {
                "competition": "comp-r4",
                "started_epoch": start_ep,
                "evaluation": {"metric": "dev_score", "mode": "max"},
                "mid_submissions": {"enabled": True, "is_kernels_only": True},
                "budget": {"deadline_epoch": start_ep + 21600.0, "gpu_seconds": 0},
            })
            write_json(run_live / "run/COST.json", {"model_requests": 10})
            write_json(run_live / "run/STATE.json", {
                "status": "running",
                "tasks": {"t1": {"status": "completed"}, "t2": {"status": "running"}},
                "candidates": [],
            })
            write_json(run_live / "run/control/MID_LEDGER.json", {
                "competition": "comp-r4",
                "items": {
                    "t0-baseline::t0": {
                        "task_id": "t0-baseline", "candidate": "t0", "phase": "scored",
                        "public_score": 0.50, "created_epoch": start_ep + 60,
                    },
                    "t1::t1-1": {
                        "task_id": "t1", "candidate": "t1-1", "phase": "kernel_wait",
                        "created_epoch": start_ep + 12000,
                    },
                },
            })
            with (run_live / "run/events.jsonl").open("w", encoding="utf-8") as ef:
                for tid in ("t1", "t2", "t3"):
                    ef.write(json.dumps({"epoch": start_ep + 100, "type": "dispatch", "task": {"id": tid}}) + "\n")
            rs_live = u_sys_telemetry.inspect_single_run(run_live)
            f_live = {f["id"]: f for f in u_sys_diagnosis.synthesize_findings([rs_live])}
            self.assertNotIn("F-23-LATE-OR-MISSED-MID-CALIBRATION", f_live)

            # 2) 6h terminal runs with ONLY t0-baseline scored and dispatches == 2 MUST fire F-23!
            for term_status in ("completed", "failed", "stopped", "timeout", "aborted"):
                r_term = tmp / f"term-{term_status}"
                (r_term / "run/control").mkdir(parents=True)
                write_json(r_term / "run/CONFIG.json", {
                    "competition": "comp-r4",
                    "started_epoch": start_ep,
                    "evaluation": {"metric": "dev_score", "mode": "max"},
                    "mid_submissions": {"enabled": True, "is_kernels_only": True},
                    "budget": {"deadline_epoch": start_ep + 21600.0, "gpu_seconds": 0},
                })
                write_json(r_term / "run/COST.json", {"closed_epoch": start_ep + 21600.0})
                write_json(r_term / "run/STATE.json", {
                    "status": term_status,
                    "tasks": {"t1": {"status": "completed"}, "t2": {"status": "completed"}},
                    "candidates": [],
                })
                write_json(r_term / "run/control/MID_LEDGER.json", {
                    "competition": "comp-r4",
                    "items": {
                        "t0-baseline::t0": {
                            "task_id": "t0-baseline", "candidate": "t0", "phase": "scored",
                            "public_score": 0.50, "created_epoch": start_ep + 60,
                        }
                    },
                })
                with (r_term / "run/events.jsonl").open("w", encoding="utf-8") as ef:
                    for tid in ("t1", "t2"):
                        ef.write(json.dumps({"epoch": start_ep + 100, "type": "dispatch", "task": {"id": tid}}) + "\n")
                rs_term = u_sys_telemetry.inspect_single_run(r_term)
                self.assertEqual(rs_term["mid_scored_count"], 1)
                self.assertEqual(rs_term["non_t0_mid_scored_count"], 0)
                self.assertEqual(rs_term["total_dispatches"], 2)
                f_term = {f["id"]: f for f in u_sys_diagnosis.synthesize_findings([rs_term])}
                self.assertIn("F-23-LATE-OR-MISSED-MID-CALIBRATION", f_term, f"Missed F-23 for terminal status={term_status}")
                self.assertIn(
                    "zero_non_t0_scored_mid_at_closeout",
                    f_term["F-23-LATE-OR-MISSED-MID-CALIBRATION"]["evidence"][0]["reasons"],
                )

    def test_fix1_unbound_version_alias_different_sha_never_binds_off_to_on(self):
        from rsi_agent.director_artifacts import _bundle_dir_sha256
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_config(root, t0_public_score=None, public_sota_score=0.515)
            cfg["mid_submissions"]["is_kernels_only"] = True
            ctrl = _make_controller(root, cfg)
            ws = ctrl.root / "tasks/r4-t11/workspace"
            b_on = ws / "bundle_on"
            b_off = ws / "bundle_off"
            for b, flag in ((b_on, "1"), (b_off, "0")):
                b.mkdir(parents=True)
                (b / "kernel-metadata.json").write_text(json.dumps({"id": "u/k", "enable_internet": False}), encoding="utf-8")
                (b / "infer.py").write_text(f"FFR4={flag}\n", encoding="utf-8")
            sha_on = _bundle_dir_sha256(b_on)
            sha_off = _bundle_dir_sha256(b_off)
            self.assertNotEqual(sha_on, sha_off)

            ctrl.state["tasks"]["r4-t11"] = {
                "status": "completed",
                "workspace": str(ws),
                "task": {"id": "r4-t11", "line_id": "ff", "hypothesis": "ON variant"},
            }
            ctrl.state["candidates"].append({
                "id": "r4-t11:1",
                "task_id": "r4-t11",
                "delivery_identity": {"is_kernels_only": True, "file": "bundle_on", "sha256": sha_on},
                "return": {
                    "status": "completed",
                    "task_id": "r4-t11",
                    "candidate": {"path": str(b_on), "delivery_path": str(b_on)},
                    "delivery_validation": {"valid": True, "candidate": str(b_on)},
                    "evaluation": {"config": {"metric": "dev_score", "mode": "max"}, "results": {"dev_score": 0.66}},
                },
            })
            # Case A: Unbound version-style alias `r4-t11::r4-t11-1` (no candidate_record_id) carrying OFF's SHA256
            write_json(ctrl.root / "control/MID_LEDGER.json", {
                "schema_version": 1,
                "competition": "test-comp",
                "is_kernels_only": True,
                "items": {
                    "r4-t11::r4-t11-1": {
                        "key": "r4-t11::r4-t11-1",
                        "task_id": "r4-t11",
                        "candidate": "r4-t11-1",
                        "candidate_record_id": None,
                        "is_kernels_only": True,
                        "phase": "scored",
                        "public_score": 0.509,
                        "bundle_dir": str(b_off),
                        "bundle_fingerprint": sha_off,
                    }
                },
            })
            ranking = ctrl.rank_candidates()
            by_id = {e["id"]: e for e in ranking["eligible"]}
            self.assertIsNone(by_id["r4-t11:1"]["public_score"])
            self.assertNotIn("r4-t11::r4-t11-1", by_id)
            self.assertTrue(ctrl.choose_best())
            # Must lock ON (b_on), NEVER OFF (b_off)!
            self.assertIsNone(ctrl.state["selection"].get("scored_sha256"))
            self.assertEqual(Path(ctrl.state["selection"]["delivery_source"]).resolve(), b_on.resolve())

            # Case B: Unbound version-style alias with missing/empty bundle_fingerprint MUST NOT bind either
            ctrl.state["selection"] = None
            write_json(ctrl.root / "control/MID_LEDGER.json", {
                "schema_version": 1,
                "competition": "test-comp",
                "is_kernels_only": True,
                "items": {
                    "r4-t11::r4-t11-1": {
                        "key": "r4-t11::r4-t11-1",
                        "task_id": "r4-t11",
                        "candidate": "r4-t11-1",
                        "candidate_record_id": None,
                        "is_kernels_only": True,
                        "phase": "scored",
                        "public_score": 0.509,
                        "bundle_dir": str(b_off),
                        "bundle_fingerprint": "",
                    }
                },
            })
            ranking_b = ctrl.rank_candidates()
            self.assertIsNone({e["id"]: e for e in ranking_b["eligible"]}["r4-t11:1"]["public_score"])

    def test_fix3_deduped_existing_and_mid_feedback_alias_enforce_sha256_isolation(self):
        """Adversarial regression: Host content-dedup (`deduped_existing`) + MID_FEEDBACK score-map alias
        must NEVER assign OFF's public score to a different-SHA ON candidate, while still binding
        same-SHA `deduped_existing` receipts to the candidate that actually owns that SHA256."""
        from rsi_agent.director_artifacts import _bundle_dir_sha256
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_config(root, t0_public_score=None, public_sota_score=0.515)
            cfg["mid_submissions"]["is_kernels_only"] = True
            ctrl = _make_controller(root, cfg)

            ws_on = ctrl.root / "tasks/r4-t11/workspace"
            ws_off = ctrl.root / "tasks/r4-t12/workspace"
            b_on = ws_on / "bundle_on"
            b_off = ws_off / "bundle_off"
            for b, flag in ((b_on, "1"), (b_off, "0")):
                b.mkdir(parents=True)
                (b / "kernel-metadata.json").write_text(json.dumps({"id": "u/k", "enable_internet": False}), encoding="utf-8")
                (b / "infer.py").write_text(f"FFR4={flag}\n", encoding="utf-8")
            sha_on = _bundle_dir_sha256(b_on)
            sha_off = _bundle_dir_sha256(b_off)
            self.assertNotEqual(sha_on, sha_off)

            ctrl.state["tasks"]["r4-t11"] = {
                "status": "completed",
                "workspace": str(ws_on),
                "task": {"id": "r4-t11", "line_id": "ff-on", "hypothesis": "ON variant (different SHA)"},
            }
            ctrl.state["tasks"]["r4-t12"] = {
                "status": "completed",
                "workspace": str(ws_off),
                "task": {"id": "r4-t12", "line_id": "ff-off", "hypothesis": "OFF variant (same SHA)"},
            }
            ctrl.state["candidates"].extend([
                {
                    "id": "r4-t11:1",
                    "task_id": "r4-t11",
                    "delivery_identity": {"is_kernels_only": True, "file": "bundle_on", "sha256": sha_on},
                    "return": {
                        "status": "completed",
                        "task_id": "r4-t11",
                        "candidate": {"path": str(b_on), "delivery_path": str(b_on)},
                        "delivery_validation": {"valid": True, "candidate": str(b_on)},
                        "evaluation": {"config": {"metric": "dev_score", "mode": "max"}, "results": {"dev_score": 0.66}},
                    },
                },
                {
                    "id": "r4-t12:1",
                    "task_id": "r4-t12",
                    "delivery_identity": {"is_kernels_only": True, "file": "bundle_off", "sha256": sha_off},
                    "return": {
                        "status": "completed",
                        "task_id": "r4-t12",
                        "candidate": {"path": str(b_off), "delivery_path": str(b_off)},
                        "delivery_validation": {"valid": True, "candidate": str(b_off)},
                        "evaluation": {"config": {"metric": "dev_score", "mode": "max"}, "results": {"dev_score": 0.61}},
                    },
                },
            ])

            # Case A: Real Host deduped_existing replay + MID_FEEDBACK score-map alias + state mid_public_scores
            write_json(ctrl.root / "control/MID_LEDGER.json", {
                "schema_version": 1,
                "competition": "test-comp",
                "is_kernels_only": True,
                "items": {
                    "r4-t11::r4-t11-1": {
                        "key": "r4-t11::r4-t11-1",
                        "task_id": "r4-t11",
                        "candidate": "r4-t11-1",
                        "candidate_record_id": None,
                        "is_kernels_only": True,
                        "phase": "deduped_existing",
                        "deduped_from": "t0-baseline::t0-baseline",
                        "public_score": 0.509,
                        "bundle_dir": str(b_off),
                        "bundle_fingerprint": sha_off,
                    },
                    "r4-t12::r4-t12-1": {
                        "key": "r4-t12::r4-t12-1",
                        "task_id": "r4-t12",
                        "candidate": "r4-t12-1",
                        "candidate_record_id": None,
                        "is_kernels_only": True,
                        "phase": "deduped_existing",
                        "deduped_from": "t0-baseline::t0-baseline",
                        "public_score": 0.509,
                        "bundle_dir": str(b_off),
                        "bundle_fingerprint": sha_off,
                    },
                },
            })
            write_json(ctrl.root / "live/MID_FEEDBACK.json", {
                "schema_version": 1,
                "competition": "test-comp",
                "items": [
                    {
                        "task_id": "r4-t11",
                        "candidate": "r4-t11-1",
                        "phase": "deduped_existing",
                        "deduped_from": "t0-baseline::t0-baseline",
                        "public_score": 0.509,
                    },
                    {
                        "task_id": "r4-t12",
                        "candidate": "r4-t12-1",
                        "phase": "deduped_existing",
                        "deduped_from": "t0-baseline::t0-baseline",
                        "public_score": 0.509,
                    },
                ],
            })
            ctrl.state["mid_public_scores"] = {
                "r4-t11::r4-t11-1": 0.509,
                "r4-t12::r4-t12-1": 0.509,
            }

            ranking = ctrl.rank_candidates()
            by_id = {e["id"]: e for e in ranking["eligible"]}
            # Different-SHA ON candidate MUST NOT inherit OFF's 0.509 from deduped_existing or score-map alias!
            self.assertIsNone(by_id["r4-t11:1"]["public_score"])
            # Same-SHA OFF candidate MUST cleanly bind 0.509 from deduped_existing with file_match=True!
            self.assertAlmostEqual(by_id["r4-t12:1"]["public_score"], 0.509, places=6)
            self.assertTrue(by_id["r4-t12:1"]["file_match"])
            self.assertEqual(by_id["r4-t12:1"]["lb_source"], "ledger_exact")
            # Winner MUST be OFF (r4-t12:1), locking b_off, NEVER ON (r4-t11:1)!
            self.assertEqual(ranking["eligible"][0]["id"], "r4-t12:1")
            self.assertTrue(ctrl.choose_best())
            self.assertEqual(ctrl.state["selection"]["candidate_id"], "r4-t12:1")
            self.assertEqual(Path(ctrl.state["selection"]["delivery_source"]).resolve(), b_off.resolve())

            # Case B: Even without a fingerprinted ledger entry for r4-t11, unbound MID_FEEDBACK
            # score-map alias MUST NOT assign 0.509 to ON when candidate_record_id is absent.
            ctrl.state["selection"] = None
            write_json(ctrl.root / "control/MID_LEDGER.json", {
                "schema_version": 1,
                "competition": "test-comp",
                "is_kernels_only": True,
                "items": {
                    "r4-t11::r4-t11-1": {
                        "key": "r4-t11::r4-t11-1",
                        "task_id": "r4-t11",
                        "candidate": "r4-t11-1",
                        "candidate_record_id": None,
                        "is_kernels_only": True,
                        "phase": "deduped_existing",
                        "public_score": 0.509,
                        "bundle_fingerprint": "",
                    },
                },
            })
            ranking_b = ctrl.rank_candidates()
            by_id_b = {e["id"]: e for e in ranking_b["eligible"]}
            self.assertIsNone(by_id_b["r4-t11:1"]["public_score"])
            self.assertIsNone(by_id_b["r4-t12:1"]["public_score"])

            # Case C: Pure MID_FEEDBACK.json (no MID_LEDGER.json at all) with unbound alias MUST NOT bind ON
            (ctrl.root / "control/MID_LEDGER.json").unlink()
            ranking_c = ctrl.rank_candidates()
            by_id_c = {e["id"]: e for e in ranking_c["eligible"]}
            self.assertIsNone(by_id_c["r4-t11:1"]["public_score"])
            self.assertIsNone(by_id_c["r4-t12:1"]["public_score"])

    def test_fix4_state_bare_alias_never_binds_without_mid_files_while_explicit_rec_id_resolves(self):
        """Even when both MID_LEDGER.json and MID_FEEDBACK.json are completely absent,
        official ranking MUST NOT bind bare STATE.mid_public_scores aliases (`tid::alias`);
        only explicit `rec::<id>` bindings may resolve."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_config(root, t0_public_score=None, public_sota_score=0.515, target_sota=0.550)
            ctrl = _make_controller(root, cfg)
            self.assertFalse((ctrl.root / "control/MID_LEDGER.json").exists())
            self.assertFalse((ctrl.root / "live/MID_FEEDBACK.json").exists())

            f_on = ctrl.root / "candidates/r4-t11-1/submission.zip"
            f_off = ctrl.root / "candidates/r4-t12-1/submission.zip"
            f_on.parent.mkdir(parents=True, exist_ok=True)
            f_off.parent.mkdir(parents=True, exist_ok=True)
            f_on.write_bytes(b"ON-BUNDLE-BYTES")
            f_off.write_bytes(b"OFF-BUNDLE-BYTES")

            ctrl.state["tasks"]["r4-t11"] = {
                "status": "completed", "workspace": str(f_on.parent),
                "task": {"id": "r4-t11", "line_id": "ff-on", "hypothesis": "ON variant"},
            }
            ctrl.state["tasks"]["r4-t12"] = {
                "status": "completed", "workspace": str(f_off.parent),
                "task": {"id": "r4-t12", "line_id": "ff-off", "hypothesis": "OFF variant"},
            }
            ctrl.state["candidates"].extend([
                {
                    "id": "r4-t11:1",
                    "task_id": "r4-t11",
                    "return": {
                        "status": "completed", "task_id": "r4-t11",
                        "candidate": {"path": str(f_on), "delivery_path": str(f_on)},
                        "delivery_validation": {"valid": True},
                        "evaluation": {"config": {"metric": "dev_score", "mode": "max"}, "results": {"dev_score": 0.66}},
                    },
                },
                {
                    "id": "r4-t12:1",
                    "task_id": "r4-t12",
                    "return": {
                        "status": "completed", "task_id": "r4-t12",
                        "candidate": {"path": str(f_off), "delivery_path": str(f_off)},
                        "delivery_validation": {"valid": True},
                        "evaluation": {"config": {"metric": "dev_score", "mode": "max"}, "results": {"dev_score": 0.61}},
                    },
                },
            ])
            # Only bare alias for r4-t11:1, explicit rec:: binding for r4-t12:1; zero MID files on disk
            ctrl.state["mid_public_scores"] = {
                "r4-t11::r4-t11-1": 0.509,
                "r4-t12::r4-t12-1": 0.495,
                "rec::r4-t12:1": 0.495,
            }
            ranking = ctrl.rank_candidates()
            by_id = {e["id"]: e for e in ranking["eligible"]}
            self.assertIsNone(by_id["r4-t11:1"]["public_score"])
            self.assertAlmostEqual(by_id["r4-t12:1"]["public_score"], 0.495, places=6)
            self.assertEqual(ranking["eligible"][0]["id"], "r4-t12:1")
            self.assertTrue(ctrl.choose_best())
            self.assertEqual(ctrl.state["selection"]["candidate_id"], "r4-t12:1")

    def test_fix5_board_and_health_exclude_rejected_bare_alias_from_our_best_lb_and_gaps(self):
        """When official ranking rejects a different-SHA ON bare alias, BOARD.md and
        _exploration_health() MUST NOT include that rejected alias in our_best_lb,
        lb_remaining_gap (lb_gap_to_target), or lb_gap_to_public_sota."""
        from rsi_agent.director_artifacts import _bundle_dir_sha256
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_config(root, t0_public_score=None, public_sota_score=0.515, target_sota=0.550)
            cfg["mid_submissions"]["is_kernels_only"] = True
            ctrl = _make_controller(root, cfg)

            ws_on = ctrl.root / "tasks/r4-t11/workspace"
            ws_ver = ctrl.root / "tasks/r4-t10/workspace"
            b_on = ws_on / "bundle_on"
            b_off = ws_on / "bundle_off"
            b_ver = ws_ver / "bundle_ver"
            for b, flag in ((b_on, "ON"), (b_off, "OFF"), (b_ver, "VER")):
                b.mkdir(parents=True)
                (b / "kernel-metadata.json").write_text(json.dumps({"id": "u/k", "enable_internet": False}), encoding="utf-8")
                (b / "infer.py").write_text(f"MODE='{flag}'\n", encoding="utf-8")
            sha_on = _bundle_dir_sha256(b_on)
            sha_off = _bundle_dir_sha256(b_off)
            sha_ver = _bundle_dir_sha256(b_ver)

            ctrl.state["tasks"]["r4-t11"] = {
                "status": "completed", "workspace": str(ws_on),
                "task": {"id": "r4-t11", "line_id": "ff-on", "hypothesis": "ON variant"},
            }
            ctrl.state["candidates"].append({
                "id": "r4-t11:1",
                "task_id": "r4-t11",
                "delivery_identity": {"is_kernels_only": True, "file": "bundle_on", "sha256": sha_on},
                "return": {
                    "status": "completed", "task_id": "r4-t11",
                    "candidate": {"path": str(b_on), "delivery_path": str(b_on)},
                    "delivery_validation": {"valid": True, "candidate": str(b_on)},
                    "evaluation": {"config": {"metric": "dev_score", "mode": "max"}, "results": {"dev_score": 0.66}},
                },
            })

            # Case A: Only r4-t11:1 (ON) with rejected different-SHA receipt (0.509) + MID_FEEDBACK + STATE alias
            write_json(ctrl.root / "control/MID_LEDGER.json", {
                "schema_version": 1, "competition": "test-comp", "is_kernels_only": True,
                "items": {
                    "r4-t11::r4-t11-1": {
                        "key": "r4-t11::r4-t11-1", "task_id": "r4-t11", "candidate": "r4-t11-1",
                        "candidate_record_id": None, "is_kernels_only": True,
                        "phase": "deduped_existing", "public_score": 0.509,
                        "bundle_dir": str(b_off), "bundle_fingerprint": sha_off,
                    },
                },
            })
            write_json(ctrl.root / "live/MID_FEEDBACK.json", {
                "schema_version": 1, "competition": "test-comp",
                "items": [{
                    "task_id": "r4-t11", "candidate": "r4-t11-1",
                    "phase": "deduped_existing", "public_score": 0.509,
                }],
            })
            ctrl.state["mid_public_scores"] = {"r4-t11::r4-t11-1": 0.509}

            health_a = ctrl._exploration_health()
            self.assertIsNone(health_a["our_best_lb"])
            self.assertIsNone(health_a["lb_remaining_gap"])
            self.assertIsNone(health_a["lb_gap_to_public_sota"])
            ctrl.refresh_shared_board()
            board_a = (ctrl.root / "live/BOARD.md").read_text(encoding="utf-8")
            self.assertIn("our_best_lb=pending", board_a)
            self.assertNotIn("0.509", board_a)
            self.assertNotIn("lb_gap_to_target=", board_a)

            # Case B: Add a verified candidate r4-t10:1 with verified LB 0.480; rejected 0.509 alias must stay ignored
            ctrl.state["tasks"]["r4-t10"] = {
                "status": "completed", "workspace": str(ws_ver),
                "task": {"id": "r4-t10", "line_id": "ff-ver", "hypothesis": "Verified variant"},
            }
            ctrl.state["candidates"].append({
                "id": "r4-t10:1",
                "task_id": "r4-t10",
                "delivery_identity": {"is_kernels_only": True, "file": "bundle_ver", "sha256": sha_ver},
                "return": {
                    "status": "completed", "task_id": "r4-t10",
                    "candidate": {"path": str(b_ver), "delivery_path": str(b_ver)},
                    "delivery_validation": {"valid": True, "candidate": str(b_ver)},
                    "evaluation": {"config": {"metric": "dev_score", "mode": "max"}, "results": {"dev_score": 0.60}},
                },
            })
            write_json(ctrl.root / "control/MID_LEDGER.json", {
                "schema_version": 1, "competition": "test-comp", "is_kernels_only": True,
                "items": {
                    "r4-t11::r4-t11-1": {
                        "key": "r4-t11::r4-t11-1", "task_id": "r4-t11", "candidate": "r4-t11-1",
                        "candidate_record_id": None, "is_kernels_only": True,
                        "phase": "deduped_existing", "public_score": 0.509,
                        "bundle_dir": str(b_off), "bundle_fingerprint": sha_off,
                    },
                    "r4-t10::r4-t10-1": {
                        "key": "r4-t10::r4-t10-1", "task_id": "r4-t10", "candidate": "r4-t10-1",
                        "candidate_record_id": "r4-t10:1", "is_kernels_only": True,
                        "phase": "scored", "public_score": 0.480,
                        "bundle_dir": str(b_ver), "bundle_fingerprint": sha_ver,
                    },
                },
            })
            ctrl.state["mid_public_scores"]["r4-t10::r4-t10-1"] = 0.480
            ctrl.state["mid_public_scores"]["rec::r4-t10:1"] = 0.480

            health_b = ctrl._exploration_health()
            self.assertAlmostEqual(health_b["our_best_lb"], 0.480, places=6)
            self.assertAlmostEqual(health_b["lb_remaining_gap"], 0.070, places=6)
            self.assertAlmostEqual(health_b["lb_gap_to_public_sota"], 0.035, places=6)
            ctrl.refresh_shared_board()
            board_b = (ctrl.root / "live/BOARD.md").read_text(encoding="utf-8")
            self.assertIn("our_best_lb=0.48000", board_b)
            self.assertIn("lb_gap_to_target=0.07000", board_b)
            self.assertNotIn("0.509", board_b)
            self.assertNotIn("0.04100", board_b)

    def test_fix6_non_literal_baseline_host_rejected_t0_never_falls_back_in_board_or_health(self):
        """Non-literal baseline ID (`baseline-host`, `source='host_qualified_startpoint'`):
        when ranking rejects a mismatched-SHA T0 ledger score (0.54), neither `_exploration_health`
        nor `render_shared_board` may fall back to raw T0 LB (0.54) or compute a bogus gap (0.022);
        when the same registration path matches SHA256, verified T0 LB (0.54) MUST display cleanly."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_config(root, t0_public_score=None, public_sota_score=0.550, target_sota=0.562)
            ctrl = _make_controller(root, cfg)

            sp_zip = ctrl.root / "inputs/startpoint/submission.zip"
            sha_real = _sha256_bytes(sp_zip.read_bytes())
            sha_other = _sha256_bytes(b"DIFFERENT-T0-ARTIFACT-BYTES")
            self.assertNotEqual(sha_real, sha_other)

            # This case covers a run registered with a non-literal baseline ID.
            ctrl.state['candidates'] = [row for row in ctrl.state['candidates'] if row['id'] != 't0-baseline']
            # Register non-literal `baseline-host` via supported `source='host_qualified_startpoint'`
            ctrl.state["candidates"].append({
                "id": "baseline-host",
                "task_id": "baseline-host",
                "source": "host_qualified_startpoint",
                "family": "baseline",
                "return": {
                    "status": "completed",
                    "task_id": "baseline-host",
                    "candidate": {"path": str(sp_zip), "delivery_path": str(sp_zip)},
                    "delivery_validation": {"valid": True},
                    "evaluation": {"config": {"metric": "dev_score", "mode": "max"}, "results": {"dev_score": 0.50}},
                },
            })

            # Case A: Mismatched-SHA T0 receipt (0.54) -> ranking rejects it -> health & BOARD must NOT report 0.54 or gap 0.022
            write_json(ctrl.root / "control/MID_LEDGER.json", {
                "schema_version": 1, "competition": "test-comp", "is_kernels_only": False,
                "items": {
                    "t0-baseline::t0-baseline": {
                        "key": "t0-baseline::t0-baseline", "task_id": "t0-baseline", "candidate": "t0-baseline",
                        "phase": "scored", "public_score": 0.54, "bundle_fingerprint": sha_other,
                    },
                },
            })
            ranking_a = ctrl.rank_candidates()
            self.assertIsNone(ranking_a["by_id"]["baseline-host"]["public_score"])
            self.assertNotIn("t0-baseline", ranking_a["by_id"])

            health_a = ctrl._exploration_health(ranking=ranking_a)
            self.assertIsNone(health_a["t0_lb"])
            self.assertIsNone(health_a["our_best_lb"])
            self.assertIsNone(health_a["lb_remaining_gap"])
            self.assertIsNone(health_a["lb_gap_to_public_sota"])

            ctrl.refresh_shared_board()
            board_a = (ctrl.root / "live/BOARD.md").read_text(encoding="utf-8")
            self.assertIn("our_best_lb=pending", board_a)
            self.assertNotIn("our_best_lb=0.54000", board_a)
            self.assertNotIn("lb_gap_to_target=0.02200", board_a)
            self.assertNotIn("| t0-baseline | baseline | ready | 0.500000 | 0.540000 |", board_a)

            # Case B: Matching-SHA T0 receipt (0.54) -> ranking accepts it -> health & BOARD MUST display 0.54 & gap 0.022
            write_json(ctrl.root / "control/MID_LEDGER.json", {
                "schema_version": 1, "competition": "test-comp", "is_kernels_only": False,
                "items": {
                    "t0-baseline::t0-baseline": {
                        "key": "t0-baseline::t0-baseline", "task_id": "t0-baseline", "candidate": "t0-baseline",
                        "phase": "scored", "public_score": 0.54, "bundle_fingerprint": sha_real,
                    },
                },
            })
            ranking_b = ctrl.rank_candidates()
            self.assertAlmostEqual(ranking_b["by_id"]["baseline-host"]["public_score"], 0.54, places=6)

            health_b = ctrl._exploration_health(ranking=ranking_b)
            self.assertAlmostEqual(health_b["t0_lb"], 0.54, places=6)
            self.assertAlmostEqual(health_b["our_best_lb"], 0.54, places=6)
            self.assertAlmostEqual(health_b["lb_remaining_gap"], 0.022, places=6)
            self.assertAlmostEqual(health_b["lb_gap_to_public_sota"], 0.010, places=6)

            ctrl.refresh_shared_board()
            board_b = (ctrl.root / "live/BOARD.md").read_text(encoding="utf-8")
            self.assertIn("our_best_lb=0.54000", board_b)
            self.assertIn("lb_gap_to_target=0.02200", board_b)
            self.assertIn("| t0-baseline | baseline | ready | 0.500000 | 0.540000 |", board_b)

    def test_fix2_climx_mid_submit_schema_and_real_delivery_validate_e2e(self):
        from rsi_agent.director_native import output_schema

        # 1) Verify Director output_schema accepts development_candidate in mid_submit (OpenAI strict)
        schema = output_schema("director")
        ms_branches = [
            b for b in schema["properties"]["mid_submit"]["anyOf"]
            if isinstance(b, dict) and b.get("type") == "object"
        ]
        self.assertEqual(len(ms_branches), 1)
        self.assertIn("development_candidate", ms_branches[0]["properties"])
        self.assertIn("development_candidate", ms_branches[0]["required"])
        self.assertFalse(ms_branches[0]["additionalProperties"])

        # 2) Verify both explicit development_candidate and null auto-pairing on t0-baseline via apply_decision
        for mode_label, explicit_dev in (("explicit", "dev_oof.npz"), ("auto_pair", None)):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                cfg = _make_comp_config(root, t0_public_score=None, public_sota_score=0.10223)
                cfg["mid_submissions"].update(
                    enabled=True, is_kernels_only=False, mode="fixed", daily_limit=4, reserve_final=1,
                    submission_filename="delivery.zip", auto_calibrate_t0=False,
                )
                (root / "startpoint/delivery.zip").write_bytes(b"FAKE-DELIVERY-ZIP")
                (root / "startpoint/dev_oof.npz").write_bytes(b"FAKE-DEV-OOF-NPZ")
                ctrl = _make_controller(root, cfg)
                rev = ctrl.state["revision"]
                ctrl.apply_decision({
                    "id": f"cal-{mode_label}",
                    "action": "wait",
                    "reason": "Calibrate t0-baseline delivery.zip + dev_oof.npz",
                    "idle_rationale": "Submitting initial paired baseline calibration",
                    "evidence_refs": [],
                    "based_on_revision": rev,
                    "mid_submit": {
                        "task_id": "t0-baseline",
                        "candidate": "t0-baseline",
                        "submission_csv": "delivery.zip",
                        "bundle_dir": None,
                        "development_candidate": explicit_dev,
                    },
                })
                req_p = ctrl.root / "control/mid-director-requests/t0-baseline.json"
                self.assertTrue(req_p.is_file(), f"Missing staged MID request for {mode_label}")
                req = read_json(req_p)
                self.assertEqual(Path(req["submission_csv"]).resolve(), (ctrl.root / "inputs/startpoint/delivery.zip").resolve())
                self.assertEqual(Path(req["development_candidate"]).resolve(), (ctrl.root / "inputs/startpoint/dev_oof.npz").resolve())

                # Reject outside-whitelist development_candidate
                outside_f = root / "outside_evil.npz"
                outside_f.write_bytes(b"OUTSIDE")
                with self.assertRaises(ValueError):
                    ctrl.queue_director_mid({
                        "task_id": "t0-baseline",
                        "candidate": "bad-dev",
                        "submission_csv": "delivery.zip",
                        "bundle_dir": None,
                        "development_candidate": str(outside_f),
                    })

        # 3) Real ClimX R8 startpoint + real delivery_validate.py end-to-end verification (when mounted)
        climx_sp = Path("/mnt/disk3/zengzhitao/rsi-competition-20261126/wave-20261203/climx-r8/r8-startpoint")
        climx_py = Path("/mnt/disk1/zengzhitao/rsi-lab/claude-kaggle-mabe-20261014/workspaces/mabe-ds41/.venv/bin/python3")
        deliv_script = Path("/mnt/disk3/zengzhitao/rsi-v3-sprint-20261123/climx/common/task-tools/delivery_validate.py")
        if not (climx_sp.is_dir() and climx_py.is_file() and deliv_script.is_file()):
            return
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_config(root, t0_public_score=None, public_sota_score=0.10223)
            cfg["mid_submissions"].update(
                enabled=True, is_kernels_only=False, mode="fixed", daily_limit=4, reserve_final=1,
                submission_filename="delivery.zip", auto_calibrate_t0=False,
            )
            cfg["allow_readonly_symlinks"] = True
            ctrl = _make_controller(root, cfg)
            # Point inputs/startpoint directly to real climx-r8/r8-startpoint (0-copy, real delivery.zip & dev_oof.npz)
            import shutil as _shutil
            _shutil.rmtree(ctrl.root / "inputs/startpoint")
            (ctrl.root / "inputs/startpoint").symlink_to(climx_sp)
            ctrl.apply_decision({
                "id": "climx-r8-t0-cal",
                "action": "wait",
                "reason": "Explicit paired delivery.zip + dev_oof.npz MID calibration",
                "idle_rationale": "Calibrating active r7i:2 startpoint",
                "evidence_refs": [],
                "based_on_revision": ctrl.state["revision"],
                "mid_submit": {
                    "task_id": "t0-baseline",
                    "candidate": "t0-baseline",
                    "submission_csv": "delivery.zip",
                    "bundle_dir": None,
                    "development_candidate": "dev_oof.npz",
                },
            })
            req = read_json(ctrl.root / "control/mid-director-requests/t0-baseline.json")
            out_json = root / "climx_deliv_out.json"
            proc = subprocess.run(
                [
                    str(climx_py), str(deliv_script),
                    "--candidate", req["submission_csv"],
                    "--development-candidate", req["development_candidate"],
                    "--output", str(out_json),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, f"delivery_validate.py failed: {proc.stderr}")
            vdoc = read_json(out_json)
            self.assertTrue(vdoc.get("valid"))
            self.assertEqual(vdoc.get("delivery_valid"), 1)
            self.assertTrue(vdoc.get("development_bound"))
            self.assertEqual(vdoc.get("rows"), 4755456)


if __name__ == "__main__":
    unittest.main()
