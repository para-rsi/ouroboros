"""Unit tests for self-hosted native U runner (`plugins/u_runner.py` & `u_sys.py run-u / post-round-hook`)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
KA_DIR = REPO_ROOT / "integrations" / "kaggle-auto"
if str(KA_DIR) not in sys.path:
    sys.path.insert(0, str(KA_DIR))

import tcb_gate
from plugins import u_runner


def _make_fake_run(run_root: Path, *, completed: bool = True, ref: str = "59135705") -> Path:
    run_dir = run_root / "run"
    (run_dir / "control").mkdir(parents=True, exist_ok=True)
    (run_dir / "live").mkdir(parents=True, exist_ok=True)
    (run_dir / "inputs" / "startpoint").mkdir(parents=True, exist_ok=True)
    (run_dir / "inputs" / "startpoint" / "submission.csv").write_text(
        "sample_id,t_ch4,t_no2,t_co\n0,0.0,0.1,0.2\n", encoding="utf-8"
    )
    (run_dir / "CONFIG.json").write_text(
        json.dumps({
            "profile": "competition",
            "mid_submissions": {"competition": "obscura", "t0_public_score": 0.96751},
            "selection": {"metric": "oof_mcrmse", "mode": "min"},
        }),
        encoding="utf-8",
    )
    (run_dir / "STATE.json").write_text(
        json.dumps({
            "status": "completed" if completed else "running",
            "phase": "closeout" if completed else "research",
            "revision": 3,
            "tasks": {"t1": {"status": "completed"}},
            "candidates": [
                {"id": "t1:1", "task_id": "t1", "candidate_sha256": "7b7080b127bc73b0"},
            ],
        }),
        encoding="utf-8",
    )
    (run_dir / "control" / "MID_LEDGER.json").write_text(
        json.dumps({"items": {"t1::c1": {"phase": "scored", "submission_ref": ref, "public_score": 0.95021}}}),
        encoding="utf-8",
    )
    if completed:
        (run_dir / "RESULT.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    return run_root


def _init_temp_git_repo(repo_dir: Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(repo_dir), "init", "-b", "main"], check=True, capture_output=True)
    (repo_dir / "integrations" / "kaggle-auto" / "plugins").mkdir(parents=True)
    (repo_dir / "tests").mkdir(parents=True)
    (repo_dir / "integrations" / "kaggle-auto" / "plugins" / "demo_fix.py").write_text(
        "def compute_cap(x):\n    return x\n", encoding="utf-8"
    )
    (repo_dir / "tests" / "test_demo_fix.py").write_text(
        "import unittest\nclass DemoTest(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(1 + 1, 2)\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", str(repo_dir), "add", "-A"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo_dir), "-c", "user.name=tester", "-c", "user.email=t@local", "commit", "-m", "init"],
        check=True, capture_output=True,
    )
    return subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()


class NativeURunnerTests(unittest.TestCase):
    def test_tcb_l1_boundary_allows_u_runner_and_u_sys(self):
        chk = tcb_gate.check_tcb_boundary(
            ["integrations/kaggle-auto/plugins/u_runner.py", "integrations/kaggle-auto/u_sys.py"],
            scope="agent_l1",
        )
        self.assertTrue(chk["passed"], chk)

    def test_tree_validator_and_global_pm_leak_guard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_a = _make_fake_run(root / "run_a", completed=True, ref="59135705")
            grounding = u_runner.extract_grounding_facts([run_a])
            self.assertIn("59135705", grounding["known_refs"])
            self.assertIn("t_no2", grounding["target_columns"])

            good_tree = (
                "# OBSCURA Trajectory Tree\n"
                "## 1. Verified Parent->Child DAG\n"
                "|Node|Parent|LB|Ref|\n|---|---|---|---|\n|B3|B1|0.95021|59135705|\n"
                "## 2. Scoped Refuted / Closed Leaves\n- none\n"
                "## 3. Champion Residual Map\n- B3 oof=0.831521\n"
                "## 4. Unexplored Frontiers\n- EO 12-band\n"
            )
            res_ok = u_runner.validate_competition_tree(good_tree, grounding, max_bytes=8192)
            self.assertTrue(res_ok["passed"], res_ok)

            bad_ref_tree = good_tree.replace("59135705", "99999999")
            res_bad = u_runner.validate_competition_tree(bad_ref_tree, grounding, max_bytes=8192)
            self.assertFalse(res_bad["passed"])
            self.assertTrue(any("99999999" in e for e in res_bad["errors"]))

            res_big = u_runner.validate_competition_tree(good_tree + ("x" * 9000), grounding, max_bytes=8192)
            self.assertFalse(res_big["passed"])
            self.assertTrue(any("byte ceiling" in e for e in res_big["errors"]))

            pm_leak = u_runner.validate_global_pm_update(
                "Always scale t_no2 by 1.15.\n",
                kind="M",
                max_bytes=14800,
                forbidden_terms=grounding["target_columns"],
            )
            self.assertFalse(pm_leak["passed"])
            self.assertIn("t_no2", pm_leak["leaks"])

            pm_ok = u_runner.validate_global_pm_update(
                "Use null-space orthogonal projection onto S.\n",
                kind="P",
                max_bytes=3072,
                forbidden_terms=["obscura", "t_no2"],
            )
            self.assertTrue(pm_ok["passed"], pm_ok)

    def test_run_u_auto_updates_tree_with_repair_and_writes_no_pr_needed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            base_head = _init_temp_git_repo(repo)
            run_a = _make_fake_run(root / "run_a", completed=True, ref="59135705")
            tree_path = root / "docs" / "OBSCURA_TREE.md"
            tree_path.parent.mkdir(parents=True)
            tree_path.write_text("# Old Tree v1\n", encoding="utf-8")
            out_dir = root / "u_out"

            tree_attempts = []

            def _sim_runner(*, owner, workspace, evidence, prompt, schema, output_path, readonly_paths, tools_str):
                if owner.startswith("u-tree-"):
                    tree_attempts.append(owner)
                    if owner == "u-tree-1":
                        # Deliberately emit fabricated ref to verify mechanical rejection + automatic repair!
                        (workspace / "COMPETITION_TREE.md").write_text(
                            "# OBSCURA Trajectory Tree\n## Parent->Child DAG\n|B3|B1|59999999|\n"
                            "## Scoped Refuted Leaves\n- none\n## Champion Residual Map\n- ok\n## Unexplored Frontiers\n- ok\n",
                            encoding="utf-8",
                        )
                    else:
                        self.assertIn("59999999", prompt)
                        (workspace / "COMPETITION_TREE.md").write_text(
                            "# OBSCURA Trajectory Tree (R10)\n## Parent->Child DAG\n|B3|B1|59135705|\n"
                            "## Scoped Refuted Leaves\n- pfn between-site\n## Champion Residual Map\n- B3 0.95021\n## Unexplored Frontiers\n- pc_soft_glob on t_co\n",
                            encoding="utf-8",
                        )
                    ret = {
                        "status": "updated",
                        "tree_file": "COMPETITION_TREE.md",
                        "summary": "updated tree",
                        "new_nodes_added": ["B3"],
                        "refuted_leaves_updated": [],
                        "frontiers_updated": ["pc_soft_glob"],
                    }
                    output_path.write_text(json.dumps(ret), encoding="utf-8")
                    return 0, ret
                # Generic auditor decides NO PR needed
                ret_g = {
                    "pr_needed": False,
                    "scope": "none",
                    "title": "",
                    "summary": "Clean round with zero generic bugs",
                    "findings_addressed": [],
                    "changed_files": [],
                    "global_m_proposed": False,
                    "global_p_changed": False,
                    "test_commands_run": [],
                    "rationale": "No generic bug or cross-competition law warranted a PR",
                }
                output_path.write_text(json.dumps(ret_g), encoding="utf-8")
                return 0, ret_g

            rec = u_runner.run_u_cycle(
                run_roots=[run_a],
                out_dir=out_dir,
                tree_path=tree_path,
                mode="full",
                repo_root=repo,
                base_ref=base_head,
                global_m_path=None,
                include_earlier_runs=False,
                proposal_id="test-clean-round",
                turn_runner=_sim_runner,
            )

            self.assertEqual(tree_attempts, ["u-tree-1", "u-tree-2"])
            self.assertTrue(rec["track_b_tree"]["applied"])
            self.assertIn("59135705", tree_path.read_text(encoding="utf-8"))
            self.assertTrue(Path(rec["track_b_tree"]["archived_prior_path"]).is_file())
            self.assertFalse(rec["track_ac_pr"]["pr_created"])
            self.assertTrue((out_dir / "NO_PR_NEEDED.json").is_file())
            # Unused temporary PR worktree & branch must be cleaned up
            self.assertFalse((out_dir / "pr_worktree").exists())
            branches = subprocess.check_output(["git", "-C", str(repo), "branch", "--list"], text=True)
            self.assertNotIn("usys/test-clean-round", branches)

    def test_run_u_creates_verified_isolated_pr_and_global_m_proposal_without_touching_main(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            base_head = _init_temp_git_repo(repo)
            run_a = _make_fake_run(root / "run_a", completed=True, ref="59135705")
            live_m = root / "live_INDEX.md"
            live_m.write_text("# Global M v1\n- G1 baseline\n", encoding="utf-8")
            out_dir = root / "u_pr_out"

            def _sim_pr_runner(*, owner, workspace, evidence, prompt, schema, output_path, readonly_paths, tools_str):
                # Edit L1 repo file + add sandbox scratch dirs (must be stripped before commit!)
                (workspace / "control").mkdir(exist_ok=True)
                (workspace / "control" / "scratch.json").write_text("{}\n")
                (workspace / "artifacts").mkdir(exist_ok=True)
                (workspace / "integrations" / "kaggle-auto" / "plugins" / "demo_fix.py").write_text(
                    "def compute_cap(x):\n    return max(0, int(x))\n", encoding="utf-8"
                )
                (workspace / "PROPOSED_GLOBAL_M_INDEX.md").write_text(
                    "# Global M v2\n- G1 baseline\n- G12 null-space projection\n", encoding="utf-8"
                )
                ret_g = {
                    "pr_needed": True,
                    "scope": "agent_l1",
                    "title": "fix(demo): clamp negative cap to zero",
                    "summary": "Prevents negative cap values",
                    "findings_addressed": ["F-01"],
                    "changed_files": ["integrations/kaggle-auto/plugins/demo_fix.py"],
                    "global_m_proposed": True,
                    "global_p_changed": False,
                    "test_commands_run": ["unittest tests/test_demo_fix.py"],
                    "rationale": "Reproduced negative cap bug",
                }
                output_path.write_text(json.dumps(ret_g), encoding="utf-8")
                return 0, ret_g

            def _fake_verify(*, worktree, base_ref, venv_python, out_dir, scope="agent_l1", live_network=False):
                out_dir.mkdir(parents=True, exist_ok=True)
                rep_p = out_dir / "VERIFICATION_REPORT.json"
                bnd_p = out_dir / "PR_REVIEW_BUNDLE.md"
                rep_p.write_text(json.dumps({"all_gates_passed": True}), encoding="utf-8")
                bnd_p.write_text("# bundle\n", encoding="utf-8")
                return {
                    "all_gates_passed": True,
                    "scope": scope,
                    "review_level": "L1_SANDBOX_AUTO",
                    "report_json": str(rep_p),
                    "review_bundle_md": str(bnd_p),
                }

            with patch.object(tcb_gate, "verify_worktree", side_effect=_fake_verify):
                rec = u_runner.run_u_cycle(
                    run_roots=[run_a],
                    out_dir=out_dir,
                    mode="pr-only",
                    repo_root=repo,
                    base_ref=base_head,
                    global_m_path=live_m,
                    proposal_id="test-pr-round",
                    turn_runner=_sim_pr_runner,
                )

            pr = rec["track_ac_pr"]
            self.assertTrue(pr["pr_created"])
            self.assertTrue(pr["all_gates_passed"])
            self.assertEqual(pr["branch"], "usys/test-pr-round")
            self.assertNotEqual(pr["head_commit"], base_head)
            # main MUST remain completely untouched!
            main_head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "main"], text=True).strip()
            self.assertEqual(main_head, base_head)
            # Live Global M MUST remain untouched; proposed diff must be staged in pr_review/
            self.assertEqual(live_m.read_text(encoding="utf-8"), "# Global M v1\n- G1 baseline\n")
            self.assertTrue(Path(pr["pr_review_md"]).is_file())
            self.assertIn("READY_FOR_HUMAN_REVIEW", Path(pr["pr_review_md"]).read_text(encoding="utf-8"))
            self.assertTrue(Path(pr["patch_path"]).is_file())
            self.assertTrue((out_dir / "pr_review" / "global_m.patch").is_file())
            # Sandbox scratch files must NOT have been committed to PR branch
            committed = subprocess.check_output(
                ["git", "-C", pr["worktree_dir"], "show", "--name-only", "--pretty=format:", "HEAD"], text=True
            )
            self.assertIn("demo_fix.py", committed)
            self.assertNotIn("scratch.json", committed)
            self.assertNotIn("PROPOSED_GLOBAL_M_INDEX.md", committed)

    def test_post_round_hook_waits_for_siblings_then_executes_once(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            arm_a = _make_fake_run(root / "arm_a", completed=True)
            arm_b = _make_fake_run(root / "arm_b", completed=False)
            out_dir = root / "hook_out"

            calls = []

            def _fake_cycle(**kwargs):
                calls.append(kwargs)
                rec = {"proposal_id": "hook-test", "ok": True}
                (Path(kwargs["out_dir"]) / "RUN_U_RECEIPT.json").write_text(json.dumps(rec), encoding="utf-8")
                return rec

            with patch.object(u_runner, "run_u_cycle", side_effect=_fake_cycle):
                r1 = u_runner.post_round_hook(round_runs=[arm_a, arm_b], out_dir=out_dir)
                self.assertEqual(r1["status"], "waiting_for_siblings")
                self.assertEqual(len(calls), 0)

                # Mark arm_b completed
                _make_fake_run(arm_b, completed=True)
                r2 = u_runner.post_round_hook(round_runs=[arm_a, arm_b], out_dir=out_dir)
                self.assertEqual(r2["status"], "executed")
                self.assertEqual(len(calls), 1)

                # Second trigger (e.g. concurrent sibling exit) is strictly idempotent
                r3 = u_runner.post_round_hook(round_runs=[arm_a, arm_b], out_dir=out_dir)
                self.assertEqual(r3["status"], "already_completed")
                self.assertEqual(len(calls), 1)

    def test_earlier_trajectory_discovery_and_indexing_feeds_tree_without_polluting_wave_pack(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hist_root = root / "hist"
            r1 = _make_fake_run(hist_root / "rsi-wave1" / "ob_r1", completed=True, ref="59100001")
            r2 = _make_fake_run(hist_root / "rsi-wave2" / "ob_r2", completed=True, ref="59100002")
            other = _make_fake_run(hist_root / "rsi-wave2" / "other_comp", completed=True, ref="59888888")
            # Override other_comp competition slug to verify strict filtering
            (other / "run" / "CONFIG.json").write_text(
                json.dumps({"mid_submissions": {"competition": "santa-2026"}, "selection": {"metric": "score", "mode": "min"}}),
                encoding="utf-8",
            )
            # Ensure chronological timestamps r1 < r2
            (r1 / "run" / "CONFIG.json").write_text(
                json.dumps({"started_epoch": 1700000100, "mid_submissions": {"competition": "obscura", "t0_public_score": 1.00358}, "selection": {"metric": "oof_mcrmse", "mode": "min"}}),
                encoding="utf-8",
            )
            (r2 / "run" / "CONFIG.json").write_text(
                json.dumps({"started_epoch": 1700000200, "mid_submissions": {"competition": "obscura", "t0_public_score": 0.96751}, "selection": {"metric": "oof_mcrmse", "mode": "min"}}),
                encoding="utf-8",
            )
            cur = _make_fake_run(root / "cur" / "ob_r3", completed=True, ref="59100003")

            discovered = u_runner.discover_competition_runs("obscura", search_roots=[hist_root], exclude_runs=[cur])
            self.assertEqual([p.name for p in discovered], ["ob_r1", "ob_r2"])

            tree_path = root / "docs" / "OBSCURA_TREE.md"
            out_dir = root / "u_out"
            seen_prompts = {}

            def _sim_runner(*, owner, workspace, evidence, prompt, schema, output_path, readonly_paths, tools_str):
                seen_prompts[owner] = prompt
                # Cite an EARLIER-round ref (59100001) + CURRENT-round ref (59100003) — must validate!
                (workspace / "COMPETITION_TREE.md").write_text(
                    "# OBSCURA Trajectory Tree\n"
                    "## Parent->Child DAG\n|r1|T0|59100001|\n|r3|r1|59100003|\n"
                    "## Scoped Refuted Leaves\n- none\n"
                    "## Champion Residual Map\n- r3\n"
                    "## Unexplored Frontiers\n- next\n",
                    encoding="utf-8",
                )
                ret = {
                    "status": "updated", "tree_file": "COMPETITION_TREE.md", "summary": "ok",
                    "new_nodes_added": ["r1", "r3"], "refuted_leaves_updated": [], "frontiers_updated": [],
                }
                output_path.write_text(json.dumps(ret), encoding="utf-8")
                return 0, ret

            rec = u_runner.run_u_cycle(
                run_roots=[cur],
                out_dir=out_dir,
                tree_path=tree_path,
                mode="tree-only",
                history_roots=[hist_root],
                include_earlier_runs=True,
                proposal_id="test-earlier",
                turn_runner=_sim_runner,
            )
            self.assertEqual(len(rec["earlier_runs_discovered"]), 2)
            self.assertTrue(rec["track_b_tree"]["applied"])
            self.assertIn("EARLIER_TRAJECTORIES_INDEX.md", seen_prompts["u-tree-1"])
            # Wave-pack DIAGNOSIS must only contain the 1 current-round run (never ancient runs)
            diag = json.loads((out_dir / "wave-pack" / "DIAGNOSIS.json").read_text(encoding="utf-8"))
            self.assertEqual(len(diag["runs"]), 1)
            # Earlier trajectories index must live in a subdir (never out_dir parent of tree_ws) and preserve chronology
            eidx_path = Path(rec["earlier_trajectories_index"]["json_path"])
            self.assertEqual(eidx_path.parent, out_dir / "earlier-index")
            eidx = json.loads(eidx_path.read_text(encoding="utf-8"))
            self.assertEqual(eidx["count"], 2)
            self.assertEqual([Path(r["run_root"]).name for r in eidx["runs"]], ["ob_r1", "ob_r2"])


if __name__ == "__main__":
    unittest.main()
