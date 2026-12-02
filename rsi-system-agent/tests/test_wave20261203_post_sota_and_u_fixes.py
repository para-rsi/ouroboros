"""Regression & offline-replay tests for Wave-20261203 P0/P1 post-SOTA & U fixes."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
KA_DIR = REPO_ROOT / "integrations" / "kaggle-auto"
if str(KA_DIR) not in sys.path:
    sys.path.insert(0, str(KA_DIR))

from rsi_agent.bridge import read_json, write_json  # noqa: E402
from rsi_agent.director import Controller  # noqa: E402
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


if __name__ == "__main__":
    unittest.main()
