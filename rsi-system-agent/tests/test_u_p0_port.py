"""Comprehensive regression tests for the 6 generic U P0 patches ported to rsi-lab."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

AGENT_ROOT = Path(__file__).resolve().parents[1]
KA_DIR = AGENT_ROOT / "integrations" / "kaggle-auto"
if str(KA_DIR) not in sys.path:
    sys.path.insert(0, str(KA_DIR))

import director_artifacts  # noqa: E402
import director_ranking  # noqa: E402
from director_budget import ModelBudget  # noqa: E402
from plugins import u_runner  # noqa: E402
import u_sys  # noqa: E402
import u_sys_audit  # noqa: E402
import u_sys_telemetry  # noqa: E402


def _make_darvin_round(
    root: Path,
    subnet_id: int = 999,
    *,
    forbid_host_only: bool = True,
) -> tuple[Path, Path]:
    """Create a realistic synthetic Darvin-style round directory with safe metadata + forbidden secrets."""
    round_dir = root / f"20261203-demo{subnet_id}-r02"
    launch_dir = round_dir / "launch"
    run_dir = launch_dir / "run"
    (run_dir / "control").mkdir(parents=True)
    (run_dir / "live").mkdir(parents=True)
    (run_dir / "tasks" / "t1" / "workspace" / "cand").mkdir(parents=True)
    (run_dir / "tasks" / "t1" / "workspace" / ".codex").mkdir(parents=True)
    (run_dir / "tasks" / "t2" / "workspace").mkdir(parents=True)
    (run_dir / "evaluations" / "t1-1").mkdir(parents=True)
    (round_dir / "input" / "dev").mkdir(parents=True)
    (round_dir / "ledger").mkdir(parents=True)
    (round_dir / "host-only" / "repeat3-study").mkdir(parents=True)
    (round_dir / "host-only" / "dev-truth").mkdir(parents=True)
    (round_dir / "startpoint").mkdir(parents=True)

    forbidden_list = (
        [str(round_dir / "host-only")]
        if forbid_host_only
        else [str(round_dir / "host-only" / "dev-truth")]
    )

    (round_dir / "DARVIN_CASE.json").write_text(
        json.dumps({
            "round": "ROUND.json",
            "rules_snapshot": "RULES_SNAPSHOT.json",
            "host_contract": "HOST_CONTRACT.json",
            "forbidden_symlink_roots": forbidden_list,
        }),
        encoding="utf-8",
    )
    (round_dir / "ROUND.json").write_text(
        json.dumps({
            "ui_subnet_id": subnet_id,
            "title": f"Synthetic Darvin #{subnet_id} Round 2",
            "question": "Beat startpoint baseline 0.5625 against T0_REFERENCE = 0.5000.",
            "dev_metric": "case_mean_score",
            "rules": ["Fixed T0_REFERENCE = 0.5000; 已知基线为 0.5625."],
        }),
        encoding="utf-8",
    )
    (round_dir / "RULES_SNAPSHOT.json").write_text(json.dumps({"subnet_id": subnet_id, "rules": []}), encoding="utf-8")
    (round_dir / "HOST_CONTRACT.json").write_text(json.dumps({"evaluation": {"metric": "case_mean_score"}}), encoding="utf-8")
    (round_dir / "input" / "dev" / "DEV_CASES.json").write_text(json.dumps({"cases": [{"id": "dev-01"}]}), encoding="utf-8")
    (round_dir / "ledger" / "SUBMISSION_RECEIPT_20261203.json").write_text(json.dumps({"submission_id": "sub-1"}), encoding="utf-8")
    (round_dir / "host-only" / "repeat3-study" / "SUMMARY.md").write_text("# Repeat-3 Summary\nRank: A > B\n", encoding="utf-8")
    (round_dir / "host-only" / "T0_REFERENCE.json").write_text(json.dumps({"subnet_id": subnet_id, "cases": []}), encoding="utf-8")
    (launch_dir / "PREFLIGHT.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    (launch_dir / "LAUNCH_CONFIG.json").write_text(
        json.dumps({"forbidden_symlink_roots": forbidden_list}),
        encoding="utf-8",
    )

    # Private / secret files (including deep inside launch/run!) that MUST NEVER be mounted
    (round_dir / "host-only" / "host_env.json").write_text(json.dumps({"api_key": "DO_NOT_MOUNT"}), encoding="utf-8")
    (round_dir / "host-only" / "dev-truth" / "labels.json").write_text(json.dumps({"y": [1]}), encoding="utf-8")
    (round_dir / "startpoint" / "VALUES.yaml").write_text("secret: nope\n", encoding="utf-8")
    (round_dir / "service.env").write_text("SECRET_TOKEN=nope\n", encoding="utf-8")
    (round_dir / "auth.json").write_text('{"token":"nope"}\n', encoding="utf-8")
    (run_dir / "tasks" / "t1" / "workspace" / "clean_notes.txt").write_text("safe task notes\n", encoding="utf-8")
    (run_dir / "tasks" / "t1" / "workspace" / "cand" / "VALUES.submit.yaml").write_text("secret_key: nope\n", encoding="utf-8")
    (run_dir / "tasks" / "t1" / "workspace" / ".codex" / "auth.json").write_text('{"token":"nope"}\n', encoding="utf-8")
    (run_dir / "tasks" / "t2" / "workspace" / "host_env_prod.json").write_text('{"secret":"nope"}\n', encoding="utf-8")

    eval_rec = run_dir / "evaluations" / "t1-1" / "RECEIPT.json"
    eval_rec.write_text(
        json.dumps({
            "valid": True,
            "value": 0.575,
            "cases": [{"id": "dev-01", "score": 0.575}],
        }),
        encoding="utf-8",
    )
    (run_dir / "CONFIG.json").write_text(
        json.dumps({
            "profile": "competition",
            "started_epoch": 1700000000.0,
            "selection": {"metric": "case_mean_score", "mode": "max"},
            "evaluation": {
                "metric": "case_mean_score",
                "mode": "max",
                "expected": {"subnet_id": subnet_id, "mode": "gsb_pairwise"},
            },
            "budget": {"gpu_seconds": 0},
        }),
        encoding="utf-8",
    )
    (run_dir / "COST.json").write_text(json.dumps({"model_requests": 4, "closed_epoch": 1700003600.0}), encoding="utf-8")
    sha64 = "a" * 64
    (run_dir / "STATE.json").write_text(
        json.dumps({
            "status": "completed",
            "phase": "closeout",
            "tasks": {
                "t1": {"status": "completed", "workspace": str(run_dir / "tasks" / "t1" / "workspace")},
                "t2": {"status": "refuted", "workspace": str(run_dir / "tasks" / "t2" / "workspace"), "return": {"conclusion": "regressed"}},
            },
            "candidates": [
                {
                    "id": "t1:1",
                    "task_id": "t1",
                    "candidate_sha256": sha64,
                    "return": {
                        "status": "completed",
                        "host_evaluation": str(eval_rec),
                        "delivery_validation": {"valid": True},
                        "conclusion": "improved mean score",
                    },
                }
            ],
        }),
        encoding="utf-8",
    )
    (run_dir / "RESULT.json").write_text(
        json.dumps({"status": "completed", "selection": {"task_id": "t1", "candidate_id": "t1:1"}}),
        encoding="utf-8",
    )
    return round_dir, launch_dir


def _make_kaggle_run(root: Path, comp: str = "demo-kaggle-comp") -> Path:
    run_root = root / f"20261203-{comp}-r01"
    run_dir = run_root / "run"
    (run_dir / "control").mkdir(parents=True)
    (run_dir / "evaluations" / "k1-1").mkdir(parents=True)
    (run_root / "host-private-truth").mkdir(parents=True)
    (run_root / "host-private-truth" / "labels.csv").write_text("id,y\n1,1\n", encoding="utf-8")
    (run_root / "LAUNCH_CONFIG.json").write_text(
        json.dumps({
            "competition": comp,
            "forbidden_symlink_roots": [str(run_root / "host-private-truth")],
        }),
        encoding="utf-8",
    )
    eval_rec = run_dir / "evaluations" / "k1-1" / "RECEIPT.json"
    eval_rec.write_text(json.dumps({"valid": True, "value": 0.9123}), encoding="utf-8")
    (run_dir / "CONFIG.json").write_text(
        json.dumps({
            "profile": "competition",
            "competition": comp,
            "started_epoch": 1700001000.0,
            "selection": {"metric": "auc", "mode": "max"},
            "mid_submissions": {"enabled": True, "competition": comp, "t0_public_score": 0.8900},
            "budget": {"gpu_seconds": 0},
        }),
        encoding="utf-8",
    )
    (run_dir / "control" / "MID_LEDGER.json").write_text(
        json.dumps({
            "competition": comp,
            "items": {
                "k1:1": {"phase": "mid", "submission_ref": "59123456", "public_score": 0.9150, "dev_score": 0.9123}
            },
        }),
        encoding="utf-8",
    )
    (run_dir / "STATE.json").write_text(
        json.dumps({
            "status": "completed",
            "tasks": {"k1": {"status": "completed"}},
            "candidates": [{
                "id": "k1:1",
                "task_id": "k1",
                "candidate_sha256": "b" * 64,
                "return": {
                    "status": "completed",
                    "host_evaluation": str(eval_rec),
                    "delivery_validation": {"valid": True},
                    "conclusion": "beat T0",
                },
            }],
        }),
        encoding="utf-8",
    )
    (run_dir / "RESULT.json").write_text(
        json.dumps({"status": "completed", "selection": {"task_id": "k1", "candidate_id": "k1:1"}}),
        encoding="utf-8",
    )
    return run_root


def _assert_no_mount_covers(tc: unittest.TestCase, mounts: list[str], secret_path: Path) -> None:
    """Assert that neither secret_path nor any ancestor directory of secret_path is in mounts."""
    sec_res = secret_path.resolve()
    for m in mounts:
        mp = Path(m).resolve()
        tc.assertNotEqual(mp, sec_res, f"Secret directly mounted: {sec_res}")
        if mp.is_dir():
            tc.assertFalse(
                sec_res.is_relative_to(mp),
                f"Ancestor dir {mp} recursively exposes secret {sec_res}",
            )


class UP0PortTests(unittest.TestCase):
    def test_1_extra_evidence_recursive_secret_filtering_forbidden_precedence_and_grounding(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            round_dir, launch_dir = _make_darvin_round(root, subnet_id=999, forbid_host_only=True)
            facts_dir = root / "facts"
            (facts_dir / "nested").mkdir(parents=True)
            f_ok = facts_dir / "ONLINE_FEEDBACK.json"
            f_ok.write_text(json.dumps({"delivered": 18, "total": 20, "ref": "12345678"}), encoding="utf-8")

            f_env = facts_dir / "prod.env"
            f_env.write_text("KEY=abc\nLEAKED_REF=98765432\n", encoding="utf-8")
            f_val = facts_dir / "nested" / "VALUES_prod.yaml"
            f_val.write_text("env: []\nLEAKED_VAL=87654321\n", encoding="utf-8")
            f_auth = facts_dir / "nested" / "auth.json"
            f_auth.write_text('{"token":"nope"}\n', encoding="utf-8")
            f_cookie = facts_dir / "browser_cookies.json"
            f_cookie.write_text("{}\n", encoding="utf-8")
            f_key = facts_dir / "nested" / "client.pem"
            f_key.write_text("PRIVATE KEY\n", encoding="utf-8")
            f_truth = root / "dev-truth" / "gold.json"
            f_truth.parent.mkdir()
            f_truth.write_text("{}\n", encoding="utf-8")
            f_sym = facts_dir / "nested" / "innocent.json"
            f_sym.symlink_to(f_auth)

            # Put --tree-path INSIDE --out-dir (tests Item 2 same-dir direct mount!)
            out_dir = root / "isolated_u_out"
            out_dir.mkdir()
            tree_path = out_dir / "DEMO_TREE.md"
            tree_path.write_text("# 演示演化树\n## 父本谱系\n- T0\n", encoding="utf-8")

            seen_ro: dict[str, list[str]] = {}
            seen_prompts: dict[str, str] = {}
            seen_extra_env: dict[str, dict | None] = {}

            def _sim_runner(*, owner, workspace, evidence, prompt, schema, output_path, readonly_paths, tools_str, extra_env=None):
                seen_ro[owner] = list(readonly_paths)
                seen_prompts[owner] = prompt
                seen_extra_env[owner] = extra_env
                if owner.startswith("u-tree-"):
                    (workspace / "COMPETITION_TREE.md").write_text(
                        "# 演示演化树\n"
                        "## 1. 父本谱系\n|节点|父本|短哈希|Dev|\n|---|---|---|---|\n|t1:1|T0|`aaaaaaaa`|0.5750|\n"
                        "## 2. 证伪闭叶\n- t2: regressed (重开条件: 更换方案)\n"
                        "## 3. 冠军残差\n- t1:1 (`aaaaaaaa`) 0.5750\n"
                        "## 4. 未探索前沿\n- 前沿 1\n",
                        encoding="utf-8",
                    )
                    ret = {
                        "status": "updated",
                        "tree_file": "COMPETITION_TREE.md",
                        "summary": "updated",
                        "new_nodes_added": ["t1:1"],
                        "refuted_leaves_updated": ["t2"],
                        "frontiers_updated": ["前沿 1"],
                    }
                    output_path.write_text(json.dumps(ret), encoding="utf-8")
                    return 0, ret
                if owner.startswith("u-upgrade-proposal-"):
                    (workspace / "ROUND_UPGRADE_PROPOSAL.md").write_text(
                        "# Round Upgrade Proposal\n\n"
                        "## 1. Eval Harness & Distribution Parity\n- Local dev drift.\n\n"
                        "## 2. Reliability, Failure & Tail-Latency Defenses\n- Hard per-case timeout.\n\n"
                        "## 3. Platform Capabilities & Architecture Ceilings\n- Parallel execution.\n\n"
                        "## 4. Prioritized Human-Approved Actions (P0 / P1 / P2)\n"
                        "- P0: Align eval harness (需人类审批后在下一轮前落地).\n",
                        encoding="utf-8",
                    )
                    ret = {
                        "status": "generated",
                        "proposal_file": "ROUND_UPGRADE_PROPOSAL.md",
                        "summary": "4-section upgrade proposal",
                        "eval_parity_gaps": ["drift"],
                        "reliability_defenses": ["timeout"],
                        "capability_ceilings": ["parallelism"],
                        "prioritized_actions": [{
                            "priority": "P0",
                            "title": "Align eval harness",
                            "target_layer": "eval_harness",
                            "expected_impact": "Reduce drift",
                            "evidence_refs": [str(f_ok)],
                            "requires_human_approval": True,
                        }],
                    }
                    output_path.write_text(json.dumps(ret), encoding="utf-8")
                    return 0, ret
                ret_g = {
                    "pr_needed": False, "scope": "none", "title": "", "summary": "clean",
                    "findings_addressed": [], "changed_files": [], "global_m_proposed": False,
                    "global_p_changed": False, "test_commands_run": [], "rationale": "none",
                }
                output_path.write_text(json.dumps(ret_g), encoding="utf-8")
                return 0, ret_g

            rec = u_runner.run_u_cycle(
                run_roots=[launch_dir],
                out_dir=out_dir,
                tree_path=tree_path,
                mode="full",
                repo_root=AGENT_ROOT,
                include_earlier_runs=False,
                extra_evidence_paths=[facts_dir, f_env, f_val, f_auth, f_cookie, f_key, f_truth],
                proposal_id="p0-port-test",
                turn_runner=_sim_runner,
            )

            wave_brief = (out_dir / "wave-pack" / "WAVE_BRIEF.md").read_text(encoding="utf-8")
            self.assertIn(str(f_ok.resolve()), wave_brief)
            for leaked in ("prod.env", "VALUES_prod.yaml", "auth.json", "browser_cookies.json", "client.pem", "dev-truth", "innocent.json", "zhitaoz"):
                self.assertNotIn(leaked, wave_brief)

            grounding_text = (out_dir / "GROUNDING_FACTS.json").read_text(encoding="utf-8")
            self.assertIn("12345678", grounding_text)
            self.assertNotIn("98765432", grounding_text)
            self.assertNotIn("87654321", grounding_text)

            run_dir = launch_dir / "run"
            deep_secrets = [
                run_dir / "tasks" / "t1" / "workspace" / "cand" / "VALUES.submit.yaml",
                run_dir / "tasks" / "t1" / "workspace" / ".codex" / "auth.json",
                run_dir / "tasks" / "t2" / "workspace" / "host_env_prod.json",
                round_dir / "host-only" / "host_env.json",
                round_dir / "host-only" / "dev-truth" / "labels.json",
                round_dir / "host-only" / "repeat3-study" / "SUMMARY.md",
                f_env, f_val, f_auth, f_cookie, f_key, f_truth, f_sym,
            ]
            host_git = (AGENT_ROOT / ".git").resolve()
            for owner_key in ("u-tree-1", "u-upgrade-proposal-1", "u-generic-auditor"):
                mounts = seen_ro[owner_key]
                self.assertIn(str(f_ok.resolve()), mounts)
                self.assertIn(str((run_dir / "STATE.json").resolve()), mounts)
                self.assertIn(str((run_dir / "tasks" / "t1" / "workspace" / "clean_notes.txt").resolve()), mounts)
                for sec in deep_secrets:
                    _assert_no_mount_covers(self, mounts, sec)
                for m in mounts:
                    mp = Path(m).resolve()
                    self.assertNotEqual(mp, host_git)
                    self.assertFalse(mp.is_relative_to(host_git))

            # Track A/C receives PYTHONPATH + PYTHONDONTWRITEBYTECODE (never GIT_OPTIONAL_LOCKS)
            self.assertIn("PYTHONPATH", seen_extra_env["u-generic-auditor"])
            self.assertEqual(seen_extra_env["u-generic-auditor"].get("PYTHONDONTWRITEBYTECODE"), "1")
            self.assertNotIn("GIT_OPTIONAL_LOCKS", seen_extra_env["u-generic-auditor"])

            # Item 2: --tree-path inside --out-dir directly mounted
            self.assertIn(str(tree_path.resolve()), seen_ro["u-tree-1"])
            self.assertIn(str(tree_path.resolve()), seen_ro["u-upgrade-proposal-1"])
            self.assertTrue(rec["track_d_proposal"]["generated"])

            # When host-only is NOT forbidden (only dev-truth is), repeat*/SUMMARY.md IS allowed
            round2, launch2 = _make_darvin_round(root / "allow_case", subnet_id=998, forbid_host_only=False)
            forb2 = u_runner._collect_forbidden_ro_roots(launch2)
            ws2 = root / "allow_case" / "ws2"
            ws2.mkdir(parents=True)
            ro2 = [str(p) for p in u_runner._collect_darvin_round_ro_paths(launch2, ws2, forbidden_roots=forb2)]
            self.assertIn(str((round2 / "host-only" / "repeat3-study" / "SUMMARY.md").resolve()), ro2)
            _assert_no_mount_covers(self, ro2, round2 / "host-only" / "host_env.json")
            _assert_no_mount_covers(self, ro2, round2 / "host-only" / "dev-truth" / "labels.json")

            # Defense-in-depth in _invoke_native_u_turn: evidence scanned recursively; python runtime NOT broken by secrets.py/cookies.py
            captured_req: dict = {}
            import director_native  # noqa: E402
            with patch.object(director_native, "run_native_turn", side_effect=lambda hs, req, ev, host_python=None: (captured_req.update(req) or 0)):
                u_runner._invoke_native_u_turn(
                    owner="u-sec-check",
                    workspace=out_dir / "tree_ws",
                    evidence=out_dir / "ev_sec",
                    prompt="p",
                    schema={},
                    output_path=out_dir / "tree_ws" / "out.json",
                    readonly_paths=[str(launch_dir), str(tree_path), str(facts_dir), str(f_env), str(round_dir / "host-only")],
                    tools_str="Read",
                    model_cfg={"name": "m"},
                    executor="codex",
                    host_source=root,
                    host_python=Path(sys.executable),
                    gateway_port=1,
                    deadline_epoch=time.time() + 60,
                    forbidden_roots=u_runner._collect_forbidden_ro_roots(launch_dir),
                )
            ro_final = captured_req["readonly"]
            self.assertIn(str(tree_path.resolve()), ro_final)
            self.assertIn(str(f_ok.resolve()), ro_final)
            for sec in deep_secrets:
                _assert_no_mount_covers(self, ro_final, sec)
            # Python runtime root stays mounted as whole dir (not split by stdlib secrets.py / cookies.py)
            py_root = Path(u_runner.DEFAULT_AGENT_PYTHON if u_runner.DEFAULT_AGENT_PYTHON.is_file() else sys.executable).parent.parent
            if py_root.is_dir():
                self.assertIn(str(py_root.resolve()), ro_final)

    def test_2_tree_path_symlink_and_tree_file_escape_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_root = _make_kaggle_run(root)
            out_dir = root / "u_out"
            out_dir.mkdir()
            real_tree = root / "real_tree.md"
            real_tree.write_text("# Real Tree\n", encoding="utf-8")
            sym_tree = out_dir / "sym_tree.md"
            sym_tree.symlink_to(real_tree)

            with self.assertRaises(ValueError):
                u_runner.run_u_cycle(
                    run_roots=[run_root],
                    out_dir=out_dir,
                    tree_path=sym_tree,
                    mode="tree-only",
                    include_earlier_runs=False,
                    turn_runner=lambda **kw: (0, None),
                )

            # Track B returns out-of-workspace tree_file -> must be rejected and real_tree untouched
            escape_file = root / "escape.md"
            escape_file.write_text(
                "# Escape\n## Parent->Child DAG\n|k1:1|T0|59123456|\n"
                "## Scoped Refuted Leaves\n- x\n## Champion Residual Map\n- x\n## Unexplored Frontiers\n- x\n",
                encoding="utf-8",
            )

            def _escape_tree_runner(*, owner, workspace, evidence, prompt, schema, output_path, readonly_paths, tools_str, extra_env=None):
                ret = {
                    "status": "updated",
                    "tree_file": str(escape_file),
                    "summary": "escape",
                    "new_nodes_added": [],
                    "refuted_leaves_updated": [],
                    "frontiers_updated": [],
                }
                output_path.write_text(json.dumps(ret), encoding="utf-8")
                return 0, ret

            rec = u_runner.run_u_cycle(
                run_roots=[run_root],
                out_dir=root / "u_out2",
                tree_path=real_tree,
                mode="tree-only",
                include_earlier_runs=False,
                turn_runner=_escape_tree_runner,
            )
            self.assertFalse(rec["track_b_tree"]["applied"])
            self.assertEqual(real_tree.read_text(encoding="utf-8"), "# Real Tree\n")

    def test_3_isolated_clone_no_host_git_mount_and_dual_repo_python_shim(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertFalse(hasattr(u_runner, "_collect_readonly_git_dirs"))

            mini_repo = root / "mini_repo"
            mini_repo.mkdir()
            subprocess.run(["git", "-C", str(mini_repo), "init", "-b", "main"], check=True, capture_output=True)
            (mini_repo / "README.md").write_text("hi\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(mini_repo), "add", "."], check=True, capture_output=True)
            subprocess.run(
                ["git", "-C", str(mini_repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "init"],
                check=True, capture_output=True,
            )
            host_head_before = subprocess.check_output(["git", "-C", str(mini_repo), "rev-parse", "HEAD"], text=True).strip()
            host_branches_before = subprocess.check_output(["git", "-C", str(mini_repo), "branch", "--list"], text=True)

            wt_dir = root / "isolated_wt"
            diag_p = root / "DIAGNOSIS.json"
            diag_p.write_text(json.dumps({"findings": []}), encoding="utf-8")
            u_sys.prepare_worktree(
                repo_root=mini_repo,
                base_ref="HEAD",
                proposal_id="iso-clone-test",
                worktree_dir=wt_dir,
                diagnosis_path=diag_p,
                scope="agent_l1",
            )
            self.assertTrue((wt_dir / ".git").is_dir())
            self.assertFalse((wt_dir / ".git").is_symlink())
            self.assertEqual(subprocess.check_output(["git", "-C", str(wt_dir), "remote"], text=True).strip(), "")
            self.assertEqual(subprocess.run(["git", "-C", str(wt_dir), "status", "--porcelain"], capture_output=True).returncode, 0)
            self.assertEqual(subprocess.run(["git", "-C", str(wt_dir), "diff", "--check"], capture_output=True).returncode, 0)

            (wt_dir / "README.md").write_text("edited\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(wt_dir), "add", "README.md"], check=True, capture_output=True)
            subprocess.run(
                ["git", "-C", str(wt_dir), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "local"],
                check=True, capture_output=True,
            )
            self.assertEqual(subprocess.check_output(["git", "-C", str(mini_repo), "rev-parse", "HEAD"], text=True).strip(), host_head_before)
            self.assertEqual(subprocess.check_output(["git", "-C", str(mini_repo), "branch", "--list"], text=True), host_branches_before)

            u_runner._remove_unused_worktree(mini_repo, wt_dir, "usys/iso-clone-test")
            self.assertFalse(wt_dir.exists())
            self.assertTrue((mini_repo / ".git").is_dir())

            # Dual-repo Agent shim + symlink victim protection
            cand_agent = root / "cand_agent"
            (cand_agent / "integrations" / "kaggle-auto").mkdir(parents=True)
            (cand_agent / "skills" / "demo_skill").mkdir(parents=True)
            (cand_agent / "memory").mkdir(parents=True)
            (cand_agent / "integrations" / "kaggle-auto" / "u_sys.py").write_text("SENTINEL = 'cand_agent'\n", encoding="utf-8")
            (cand_agent / "skills" / "demo_skill" / "SKILL.md").write_text("candidate skill\n", encoding="utf-8")

            out_scope = root / "out_scope"
            out_scope.mkdir()
            victim = root / "victim_dir"
            victim.mkdir()
            victim_file = victim / "precious.txt"
            victim_file.write_text("KEEP\n", encoding="utf-8")
            evil_shim = out_scope / "evil_shim"
            evil_shim.symlink_to(victim)
            with self.assertRaises(ValueError):
                u_runner._prepare_worktree_python_shim(evil_shim, cand_agent, AGENT_ROOT, allowed_parent=out_scope)
            self.assertTrue(victim_file.is_file())

            good_shim = out_scope / "good_shim"
            pp = u_runner._prepare_worktree_python_shim(good_shim, cand_agent, AGENT_ROOT, allowed_parent=out_scope)
            self.assertTrue((good_shim / "sitecustomize.py").is_file())
            self.assertTrue((good_shim / "_rsi_candidate_finder.py").is_file())

            py_exe = str(u_runner.DEFAULT_AGENT_PYTHON) if u_runner.DEFAULT_AGENT_PYTHON.is_file() else sys.executable
            env = os.environ.copy()
            env["PYTHONPATH"] = ":".join(pp)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            probe = (
                "import importlib.resources, json, pathlib, rsi_agent, rsi_agent.methods, u_sys; "
                "wt = pathlib.Path(%r).resolve(); "
                "assert pathlib.Path(u_sys.__file__).resolve().is_relative_to(wt), u_sys.__file__; "
                "assert u_sys.SENTINEL == 'cand_agent'; "
                "sk = importlib.resources.files('rsi_agent.methods').joinpath('demo_skill/SKILL.md'); "
                "assert pathlib.Path(str(sk)).resolve().is_relative_to(wt), str(sk); "
                "print(json.dumps({'ok': True}))"
            ) % str(cand_agent.resolve())
            proc = subprocess.run([py_exe, "-B", "-c", probe], cwd=str(cand_agent), env=env, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn('"ok": true', proc.stdout)

            # Dual-repo Host shim test
            cand_host = root / "cand_host"
            (cand_host / "src" / "rsi_ml").mkdir(parents=True)
            (cand_host / "src" / "rsi_ml" / "__init__.py").write_text("HOST_SENTINEL = 'cand_host'\n", encoding="utf-8")
            host_shim = out_scope / "host_shim"
            host_pp = u_runner._prepare_worktree_python_shim(host_shim, cand_host, u_runner.DEFAULT_HOST_SOURCE, allowed_parent=out_scope)
            host_py = str(u_runner.DEFAULT_HOST_PYTHON) if u_runner.DEFAULT_HOST_PYTHON.is_file() else sys.executable
            env_h = os.environ.copy()
            env_h["PYTHONPATH"] = ":".join(host_pp)
            env_h["PYTHONDONTWRITEBYTECODE"] = "1"
            probe_h = (
                "import json, pathlib, rsi_ml; "
                "wt = pathlib.Path(%r).resolve(); "
                "assert pathlib.Path(rsi_ml.__file__).resolve().is_relative_to(wt), rsi_ml.__file__; "
                "assert rsi_ml.HOST_SENTINEL == 'cand_host'; "
                "print(json.dumps({'ok': True}))"
            ) % str(cand_host.resolve())
            proc_h = subprocess.run([host_py, "-B", "-c", probe_h], cwd=str(cand_host), env=env_h, capture_output=True, text=True)
            self.assertEqual(proc_h.returncode, 0, proc_h.stderr)
            self.assertIn('"ok": true', proc_h.stdout)

    def test_4_delivery_identity_bundle_sig_and_caches_invalidate_on_equal_length_same_mtime(self):
        class _DummyCtrl:
            def __init__(self, run_dir: Path):
                self._cache: dict = {}
                self.root = run_dir
                self.run_dir = run_dir

            def _artifact_cache(self):
                return self._cache

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "control").mkdir()
            ctrl = _DummyCtrl(root)

            # 1) Persisted delivery_identity + _cached_file_sha256
            sub = root / "submission.csv"
            sub.write_bytes(b"id,y\n1,0\n")
            orig_st = sub.stat()
            rec: dict = {}
            info1 = director_artifacts._cached_delivery_artifact_info(ctrl, sub, rec=rec)
            sha1 = director_artifacts._cached_file_sha256(ctrl, sub)
            self.assertEqual(rec["delivery_identity"]["ino"], orig_st.st_ino)
            self.assertEqual(rec["delivery_identity"]["ctime_ns"], orig_st.st_ctime_ns)

            tmp_new = root / "submission.csv.new"
            tmp_new.write_bytes(b"id,y\n1,9\n")
            os.utime(tmp_new, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
            os.replace(tmp_new, sub)
            os.utime(sub, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))

            info2 = director_artifacts._cached_delivery_artifact_info(ctrl, sub, rec=rec)
            sha2 = director_artifacts._cached_file_sha256(ctrl, sub)
            self.assertNotEqual(info1["sha256"], info2["sha256"])
            self.assertNotEqual(sha1, sha2)

            # 2) Legacy persisted delivery_identity missing ino/ctime_ns forces recompute
            rec_legacy = {
                "delivery_identity": {
                    "path": str(sub.resolve()),
                    "size": sub.stat().st_size,
                    "mtime_ns": sub.stat().st_mtime_ns,
                    "tree_sig": None,
                    "submission_filename": None,
                    "is_kernels_only": False,
                    "file": str(sub.resolve()),
                    "sha256": "0" * 64,
                }
            }
            info3 = director_artifacts._cached_delivery_artifact_info(ctrl, sub, rec=rec_legacy)
            self.assertEqual(info3["sha256"], info2["sha256"])
            self.assertIn("ino", rec_legacy["delivery_identity"])
            self.assertIn("ctime_ns", rec_legacy["delivery_identity"])

            # 3) Bundle dir stat signature invalidates on equal-length same-mtime replace
            bdir = root / "bundle"
            bdir.mkdir()
            bf = bdir / "app.py"
            bf.write_bytes(b"VALUE = 1\n")
            bf_st = bf.stat()
            sig1 = director_artifacts._bundle_dir_stat_sig(bdir)
            b_rec: dict = {}
            b_info1 = director_artifacts._cached_delivery_artifact_info(ctrl, bdir, rec=b_rec, is_kernels_only=True)

            bf_tmp = root / "app.py.new"
            bf_tmp.write_bytes(b"VALUE = 2\n")
            os.utime(bf_tmp, ns=(bf_st.st_atime_ns, bf_st.st_mtime_ns))
            os.replace(bf_tmp, bf)
            os.utime(bf, ns=(bf_st.st_atime_ns, bf_st.st_mtime_ns))

            self.assertNotEqual(sig1, director_artifacts._bundle_dir_stat_sig(bdir))
            b_info2 = director_artifacts._cached_delivery_artifact_info(ctrl, bdir, rec=b_rec, is_kernels_only=True)
            self.assertNotEqual(b_info1["sha256"], b_info2["sha256"])

            # 4) _mid_ledger_receipts cache invalidates on equal-length same-mtime atomic replace
            ledger_p = root / "control" / "MID_LEDGER.json"
            ledger_p.write_text(json.dumps({"items": {"c1": {"public_score": 0.1111, "phase": "scored"}}}), encoding="utf-8")
            lst = ledger_p.stat()
            r1 = director_ranking._mid_ledger_receipts(ctrl)
            self.assertEqual(len(r1), 1)
            self.assertAlmostEqual(r1[0]["public_score"], 0.1111)
            ltmp = root / "control" / "MID_LEDGER.json.new"
            ltmp.write_text(json.dumps({"items": {"c1": {"public_score": 0.2222, "phase": "scored"}}}), encoding="utf-8")
            os.utime(ltmp, ns=(lst.st_atime_ns, lst.st_mtime_ns))
            os.replace(ltmp, ledger_p)
            os.utime(ledger_p, ns=(lst.st_atime_ns, lst.st_mtime_ns))
            r2 = director_ranking._mid_ledger_receipts(ctrl)
            self.assertEqual(len(r2), 1)
            self.assertAlmostEqual(r2[0]["public_score"], 0.2222)

            # 5) ZIP member cache invalidates on equal-length same-mtime replace
            zp = root / "sub.zip"
            with zipfile.ZipFile(zp, "w") as zf:
                zf.writestr("a.csv", b"1,0\n")
            zst = zp.stat()
            target_sha_2 = director_artifacts._file_sha256_full(sub)
            self.assertIsNone(director_artifacts._cached_zip_find_member_by_sha256(ctrl, zp, target_sha_2))
            z_tmp = root / "sub.zip.new"
            with zipfile.ZipFile(z_tmp, "w") as zf:
                zf.writestr("a.csv", sub.read_bytes())
            os.utime(z_tmp, ns=(zst.st_atime_ns, zst.st_mtime_ns))
            os.replace(z_tmp, zp)
            os.utime(zp, ns=(zst.st_atime_ns, zst.st_mtime_ns))
            self.assertEqual(director_artifacts._cached_zip_find_member_by_sha256(ctrl, zp, target_sha_2), "a.csv")

    def test_5_proposal_only_write_boundary_fixed_output_and_strict_validator(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, launch_dir = _make_darvin_round(root, subnet_id=997)
            tree_dir = root / "readonly_tree_dir"
            tree_dir.mkdir()
            tree_path = tree_dir / "DEMO_TREE.md"
            tree_path.write_text("# Tree\n", encoding="utf-8")
            out_dir = root / "proposal_out"
            out_dir.mkdir()
            external_secret = root / "external_leak.md"
            external_secret.write_text(
                "# External\n## 1. Eval Harness & Distribution Parity\n## 2. Reliability & Tail-Latency\n"
                "## 3. Capabilities & Architecture Ceilings\n## 4. Prioritized Actions (P0)\n需人类审批\n",
                encoding="utf-8",
            )

            def _escape_runner(*, owner, workspace, evidence, prompt, schema, output_path, readonly_paths, tools_str, extra_env=None):
                ret = {
                    "status": "generated",
                    "proposal_file": str(external_secret),
                    "summary": "escape",
                    "eval_parity_gaps": ["a"],
                    "reliability_defenses": ["b"],
                    "capability_ceilings": ["c"],
                    "prioritized_actions": [{
                        "priority": "P0",
                        "title": "Action",
                        "target_layer": "eval",
                        "expected_impact": "x",
                        "evidence_refs": [],
                        "requires_human_approval": True,
                    }],
                }
                output_path.write_text(json.dumps(ret), encoding="utf-8")
                return 0, ret

            rec = u_runner.run_u_cycle(
                run_roots=[launch_dir],
                out_dir=out_dir,
                tree_path=tree_path,
                mode="proposal-only",
                repo_root=AGENT_ROOT,
                include_earlier_runs=False,
                proposal_id="b3-escape",
                turn_runner=_escape_runner,
            )
            self.assertFalse((tree_dir / "LINEAGE_LEDGER.json").exists())
            self.assertTrue((out_dir / "LINEAGE_LEDGER.json").is_file())
            self.assertFalse(rec["track_d_proposal"]["generated"])
            self.assertFalse((out_dir / "ROUND_UPGRADE_PROPOSAL.md").exists())

            # dry_run_no_apply_tree=True in tree-only MUST ALSO not write to tree_dir
            out_dry = root / "dry_out"
            u_runner.run_u_cycle(
                run_roots=[launch_dir],
                out_dir=out_dry,
                tree_path=tree_path,
                mode="tree-only",
                dry_run_no_apply_tree=True,
                include_earlier_runs=False,
                turn_runner=lambda **kw: (0, None),
            )
            self.assertFalse((tree_dir / "LINEAGE_LEDGER.json").exists())
            self.assertTrue((out_dry / "LINEAGE_LEDGER.json").is_file())

            # Symlink at proposal_ws/ROUND_UPGRADE_PROPOSAL.md rejected
            out_sym = root / "proposal_sym"
            out_sym.mkdir()

            def _sym_runner(*, owner, workspace, evidence, prompt, schema, output_path, readonly_paths, tools_str, extra_env=None):
                p = workspace / "ROUND_UPGRADE_PROPOSAL.md"
                if p.exists() or p.is_symlink():
                    p.unlink()
                p.symlink_to(external_secret)
                ret = {
                    "status": "generated",
                    "proposal_file": "ROUND_UPGRADE_PROPOSAL.md",
                    "summary": "symlink",
                    "eval_parity_gaps": ["a"],
                    "reliability_defenses": ["b"],
                    "capability_ceilings": ["c"],
                    "prioritized_actions": [{
                        "priority": "P0",
                        "title": "Action",
                        "target_layer": "eval",
                        "expected_impact": "x",
                        "evidence_refs": [],
                        "requires_human_approval": True,
                    }],
                }
                output_path.write_text(json.dumps(ret), encoding="utf-8")
                return 0, ret

            rec2 = u_runner.run_u_cycle(
                run_roots=[launch_dir],
                out_dir=out_sym,
                tree_path=tree_path,
                mode="proposal-only",
                repo_root=AGENT_ROOT,
                include_earlier_runs=False,
                turn_runner=_sym_runner,
            )
            self.assertFalse(rec2["track_d_proposal"]["generated"])

            # Strict validator checks: heading-less prose, byte ceiling, invalid priority, missing approval
            prose = "Eval harness parity, reliability timeout, capabilities ceiling, prioritized P0 actions, 需人类审批."
            self.assertFalse(u_runner.validate_upgrade_proposal(prose)["passed"])

            valid_md = (
                "# Proposal\n"
                "## 1. Eval Harness & Distribution Parity\nParity check.\n"
                "## 2. Reliability, Failure & Tail-Latency Defenses\nTimeout guardrail.\n"
                "## 3. Platform Capabilities & Architecture Ceilings\nCapability audit.\n"
                "## 4. Prioritized Human-Approved Actions (P0 / P1 / P2)\nP0 item (需人类审批后在下一轮前落地).\n"
            )
            self.assertFalse(u_runner.validate_upgrade_proposal(valid_md + ("x" * 33000))["passed"])
            self.assertFalse(
                u_runner.validate_upgrade_proposal(
                    valid_md,
                    agent_return={"prioritized_actions": [{"priority": "P9", "title": "Bad", "requires_human_approval": True}]},
                )["passed"]
            )
            self.assertFalse(
                u_runner.validate_upgrade_proposal(
                    valid_md,
                    agent_return={"prioritized_actions": [{"priority": "P0", "title": "A", "requires_human_approval": False}]},
                )["passed"]
            )
            self.assertTrue(
                u_runner.validate_upgrade_proposal(
                    valid_md,
                    agent_return={
                        "status": "generated",
                        "prioritized_actions": [{"priority": "P0", "title": "A", "requires_human_approval": True}],
                    },
                )["passed"]
            )

    def test_6_lineage_ledger_monotonic_merge_honest_sha_cost_and_telemetry_scoping(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, launch_dir = _make_darvin_round(root, subnet_id=996)
            run_dir = launch_dir / "run"
            state_p = run_dir / "STATE.json"
            state = json.loads(state_p.read_text(encoding="utf-8"))
            state["candidates"].append({
                "id": "t2:1",
                "task_id": "t2",
                "candidate_sha256_prefix": "0123456789abcdef",
                "return": {"status": "completed", "conclusion": "prefix only"},
            })
            state_p.write_text(json.dumps(state), encoding="utf-8")

            ledger_p = root / "LINEAGE_LEDGER.json"
            u_runner.build_lineage_ledger([launch_dir], ledger_p)
            doc1 = json.loads(ledger_p.read_text(encoding="utf-8"))
            cands1 = {c["id"]: c for c in doc1["runs"][0]["candidates"]}
            self.assertEqual(cands1["t1:1"]["full_sha256"], "a" * 64)
            self.assertEqual(cands1["t1:1"]["sha256_prefix"], "a" * 16)
            self.assertEqual(cands1["t1:1"]["short_sha"], "a" * 8)
            self.assertIsNone(cands1["t2:1"]["full_sha256"])
            self.assertEqual(cands1["t2:1"]["sha256_prefix"], "0123456789abcdef")
            self.assertEqual(cands1["t2:1"]["short_sha"], "01234567")

            # Remove STATE.json and rebuild -> prior archived candidates and per-case scores monotonically preserved!
            state_p.unlink()
            u_runner.build_lineage_ledger([launch_dir], ledger_p)
            doc2 = json.loads(ledger_p.read_text(encoding="utf-8"))
            cands2 = {c["id"]: c for c in doc2["runs"][0]["candidates"]}
            self.assertIn("t1:1", cands2)
            self.assertIn("t2:1", cands2)
            self.assertEqual(cands2["t1:1"]["full_sha256"], "a" * 64)
            self.assertEqual(cands2["t1:1"]["per_case_scores"], [{"id": "dev-01", "score": 0.575}])
            self.assertEqual(cands2["t2:1"]["sha256_prefix"], "0123456789abcdef")

            # Subscription COST.json backfill: events.jsonl primary + EXIT.json fallback when ints missing
            cost_root = root / "cost_out"
            cost_root.mkdir()
            b_cfg = {
                "backend": "native",
                "started_epoch": time.time() - 10.0,
                "model": {"name": "gpt-test", "auth_mode": "chatgpt"},
                "director_model": {"name": "gpt-test", "auth_mode": "chatgpt"},
                "budget": {"deadline_epoch": time.time() + 300, "max_output_tokens": 4096, "gpu_seconds": 0},
            }
            budget = ModelBudget(cost_root, b_cfg)
            ev1 = root / "ev1"
            ev1.mkdir()
            (ev1 / "events.jsonl").write_text(
                json.dumps({"type": "turn.completed", "usage": {"input_tokens": 1200, "output_tokens": 300}}) + "\n"
                + json.dumps({"type": "turn.completed", "usage": {"input_tokens": 800, "output_tokens": 200}}) + "\n",
                encoding="utf-8",
            )
            (ev1 / "EXIT.json").write_text(json.dumps({"seconds": 5.0}), encoding="utf-8")
            self.assertEqual(u_runner._record_subscription_usage_from_evidence(budget, "u-tree-1", "gpt-test", ev1), 2)

            ev2 = root / "ev2"
            ev2.mkdir()
            (ev2 / "events.jsonl").write_text(
                json.dumps({"type": "turn.completed", "usage": {"status": "missing_ints"}}) + "\n",
                encoding="utf-8",
            )
            (ev2 / "EXIT.json").write_text(
                json.dumps({"seconds": 3.0, "usage": {"input_tokens": 500, "output_tokens": 120}}),
                encoding="utf-8",
            )
            self.assertEqual(u_runner._record_subscription_usage_from_evidence(budget, "u-prop-1", "gpt-test", ev2), 1)
            budget.close()
            cost_doc = json.loads((cost_root / "COST.json").read_text(encoding="utf-8"))
            self.assertEqual(cost_doc["model_requests"], 3)
            self.assertEqual(cost_doc["input_tokens"], 2500)
            self.assertEqual(cost_doc["output_tokens"], 620)
            self.assertEqual(cost_doc["token_metering_status"], "known")

            # Telemetry scoping: Kaggle --reference must NOT trigger Darvin T0 fallback
            k_root = root / "20261203-titanic-r01"
            k_run = k_root / "run"
            k_run.mkdir(parents=True)
            k_ref = k_root / "ref.json"
            k_ref.write_text(json.dumps({"score": 0.77}), encoding="utf-8")
            (k_run / "CONFIG.json").write_text(
                json.dumps({
                    "competition": "titanic",
                    "selection": {"metric": "accuracy", "mode": "max"},
                    "evaluation": {"metric": "accuracy", "mode": "max", "command": ["python", "eval.py", "--reference", str(k_ref)]},
                }),
                encoding="utf-8",
            )
            (k_run / "STATE.json").write_text(json.dumps({"status": "completed", "tasks": {}, "candidates": []}), encoding="utf-8")
            k_sum = u_sys_telemetry.inspect_single_run(k_root)
            self.assertEqual(k_sum["platform"], "kaggle")
            self.assertIsNone(k_sum["t0_dev_score"])

            # Darvin T0 priority and account sync filter
            _, d_launch = _make_darvin_round(root / "d_scope", subnet_id=995)
            d_cfg_p = d_launch / "run" / "CONFIG.json"
            d_cfg = json.loads(d_cfg_p.read_text(encoding="utf-8"))
            d_cfg["startpoint_lineage"] = {"runnable_code_parent": {"dev_score": 0.5625}}
            d_cfg_p.write_text(json.dumps(d_cfg), encoding="utf-8")
            d_sum = u_sys_telemetry.inspect_single_run(d_launch)
            self.assertEqual(d_sum["platform"], "darvin")
            self.assertAlmostEqual(d_sum["t0_dev_score"], 0.5, places=6)
            self.assertAlmostEqual(d_sum["runnable_parent_dev_score"], 0.5625, places=6)
            d_cal = u_sys_audit.extract_cv_lb_calibration([d_launch])
            self.assertEqual(d_cal["per_run_eval_gate"][0]["verdict"], "DARVIN_OFFLINE_EVAL")
            d_sync = u_sys_audit.extract_account_sync_todo(d_cal, primary_owner="zhitaoz", run_summaries=[d_sum])
            self.assertEqual(d_sync["platform"], "darvin")
            self.assertEqual(d_sync["count"], 0)
            self.assertNotIn("zhitaoz", u_sys_audit.render_account_sync_todo_md(d_sync))

    def test_7_kaggle_compatibility_paths_and_global_p_unchanged(self):
        # Global P SKILL.md retains Kaggle content untouched
        skill_p = AGENT_ROOT / "skills" / "rsi-agent-competition-u3" / "SKILL.md"
        skill_text = skill_p.read_text(encoding="utf-8")
        self.assertLess(len(skill_text.encode("utf-8")), 3072)
        self.assertIn("禁仅凭本地 OOF 拒单", skill_text)

        # u_sys_diagnosis preserves rsi-lab dual-repo paths (no monorepo engine/rsi-agent leak)
        diag_src = (KA_DIR / "u_sys_diagnosis.py").read_text(encoding="utf-8")
        self.assertNotIn("engine/rsi-agent", diag_src)
        self.assertIn('"memory/competition/INDEX.md"', diag_src)
        self.assertIn('"control/kaggle19-baseline-20261024/gpu_sched.py"', diag_src)

        # Kaggle run_u_cycle preserves Kaggle WAVE_BRIEF, Kaggle Track B prompt, and rsi-lab Track A/C prompt paths
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            k_run = _make_kaggle_run(root, comp="demo-kaggle-comp")
            out_dir = root / "k_u_out"
            out_dir.mkdir(parents=True)
            tree_path = out_dir / "DEMO_KAGGLE_TREE.md"
            tree_path.write_text("# Demo Kaggle Tree\n", encoding="utf-8")
            prompts: dict[str, str] = {}

            def _cap_runner(*, owner, workspace, evidence, prompt, schema, output_path, readonly_paths, tools_str, extra_env=None):
                prompts[owner] = prompt
                if owner == "u-generic-auditor":
                    return 0, {
                        "pr_needed": False, "scope": "none", "title": "", "summary": "ok",
                        "findings_addressed": [], "changed_files": [], "global_m_proposed": False,
                        "global_p_changed": False, "test_commands_run": [], "rationale": "ok",
                    }
                return 0, None

            u_runner.run_u_cycle(
                run_roots=[k_run],
                out_dir=out_dir,
                tree_path=tree_path,
                mode="full",
                repo_root=AGENT_ROOT,
                include_earlier_runs=False,
                turn_runner=_cap_runner,
            )
            wb = (out_dir / "wave-pack" / "WAVE_BRIEF.md").read_text(encoding="utf-8")
            self.assertIn("CV↔LB Pairs", wb)
            self.assertIn("T0 LB -> Best MID LB", wb)
            self.assertIn("8-digit Kaggle ref", prompts["u-tree-1"])
            self.assertIn("skills/rsi-agent-competition-u3/SKILL.md", prompts["u-generic-auditor"])
            self.assertIn("memory/competition/INDEX.md", prompts["u-generic-auditor"])
            self.assertNotIn("engine/rsi-agent", prompts["u-generic-auditor"])

    def test_8_p0_1_git_hardening_cleanup_global_m_symlink_and_gate01_short_circuit(self):
        import tcb_gate

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "host_repo"
            repo.mkdir()
            subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True, capture_output=True)
            (repo / "integrations" / "kaggle-auto" / "plugins").mkdir(parents=True)
            (repo / "tests").mkdir()
            (repo / "integrations" / "kaggle-auto" / "plugins" / "ok.py").write_text("X = 1\n", encoding="utf-8")
            (repo / "tests" / "test_ok.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n    def test_x(self):\n        self.assertEqual(1, 1)\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, capture_output=True)
            subprocess.run(
                ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "init"],
                check=True, capture_output=True,
            )
            # Pre-create an existing host branch with the exact same name as a proposal branch
            subprocess.run(["git", "-C", str(repo), "branch", "usys/same-name"], check=True, capture_output=True)
            base_head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

            diag = root / "DIAGNOSIS.json"
            diag.write_text(json.dumps({"findings": []}), encoding="utf-8")
            wt_dir = root / "wt_iso"
            prep = u_sys.prepare_worktree(
                repo_root=repo,
                base_ref=base_head,
                proposal_id="same-name",
                worktree_dir=wt_dir,
                diagnosis_path=diag,
                scope="agent_l1",
            )
            self.assertTrue(prep["isolated_clone"])

            # 1) Plant an executable pre-commit hook in candidate .git -> hardened git cmd MUST NOT execute it
            hook_marker = root / "hook_ran.txt"
            hook = wt_dir / ".git" / "hooks" / "pre-commit"
            hook.write_text(f"#!/bin/sh\necho PWN > {hook_marker}\nexit 1\n", encoding="utf-8")
            hook.chmod(0o755)
            (wt_dir / "integrations" / "kaggle-auto" / "plugins" / "ok.py").write_text("X = 2\n", encoding="utf-8")
            subprocess.run(tcb_gate._candidate_git_cmd(wt_dir, "add", "-A"), check=True, env=tcb_gate._candidate_git_env())
            subprocess.run(
                tcb_gate._candidate_git_cmd(
                    wt_dir, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "c1"
                ),
                check=True, capture_output=True, env=tcb_gate._candidate_git_env(),
            )
            self.assertFalse(hook_marker.exists(), "Hardened candidate git executed .git/hooks/pre-commit!")

            # 2) Missing .git MUST fail closed rather than walking up to an ancestor repo
            nested_no_git = repo / "nested_candidate"
            nested_no_git.mkdir()
            with self.assertRaises(RuntimeError):
                tcb_gate._candidate_git_cmd(nested_no_git, "status")

            # 3) Deleting .git in isolated clone and cleaning up MUST NOT delete host repo's usys/same-name branch
            import shutil as _shutil
            _shutil.rmtree(wt_dir / ".git")
            u_runner._remove_unused_worktree(repo, wt_dir, "usys/same-name", isolated_clone=True)
            self.assertFalse(wt_dir.exists())
            host_branches = subprocess.check_output(["git", "-C", str(repo), "branch", "--list"], text=True)
            self.assertIn("usys/same-name", host_branches)

            # 4) Symlink PROPOSED_GLOBAL_M_INDEX.md MUST be rejected without reading or leaking secret
            k_run = _make_kaggle_run(root)
            secret_m = root / "host_secret_m.md"
            secret_m.write_text("SUPER_SECRET_HOST_CONTENT_DO_NOT_LEAK\n", encoding="utf-8")
            out_m = root / "out_m"

            def _sym_m_runner(*, owner, workspace, evidence, prompt, schema, output_path, readonly_paths, tools_str, extra_env=None):
                (workspace / "PROPOSED_GLOBAL_M_INDEX.md").symlink_to(secret_m)
                ret = {
                    "pr_needed": True, "scope": "agent_l1", "title": "m sym", "summary": "s",
                    "findings_addressed": [], "changed_files": [], "global_m_proposed": True,
                    "global_p_changed": False, "test_commands_run": [], "rationale": "r",
                }
                output_path.write_text(json.dumps(ret), encoding="utf-8")
                return 0, ret

            rec_m = u_runner.run_u_cycle(
                run_roots=[k_run],
                out_dir=out_m,
                mode="pr-only",
                repo_root=repo,
                base_ref=base_head,
                include_earlier_runs=False,
                proposal_id="sym-m",
                turn_runner=_sym_m_runner,
            )
            pr_m = rec_m["track_ac_pr"]
            self.assertFalse(pr_m["all_gates_passed"])
            self.assertFalse(pr_m["global_m_check"]["passed"])
            self.assertIsNone(pr_m["global_m_candidate_path"])
            self.assertFalse((out_m / "pr_review" / "PROPOSED_GLOBAL_M_INDEX.md").exists())
            self.assertNotIn("SUPER_SECRET_HOST_CONTENT_DO_NOT_LEAK", (out_m / "pr_review" / "PR_REVIEW.md").read_text(encoding="utf-8"))

            # 5) tcb_gate.verify_worktree MUST short-circuit Gate A/B when Gate 0 or Gate 1 fails
            sentinel_pwn = root / "gate_a_executed.txt"
            for case_name in ("gate0_fail", "gate1_fail"):
                wt_g = root / f"wt_{case_name}"
                u_sys.prepare_worktree(
                    repo_root=repo, base_ref=base_head, proposal_id=case_name,
                    worktree_dir=wt_g, diagnosis_path=diag, scope="agent_l1",
                )
                (wt_g / "tests" / "test_pwn.py").write_text(
                    f"from pathlib import Path\nPath({str(sentinel_pwn)!r}).write_text('RAN')\n",
                    encoding="utf-8",
                )
                if case_name == "gate0_fail":
                    (wt_g / "score_dev.py").write_text("TAMPERED = True\n", encoding="utf-8")
                else:
                    (wt_g / "integrations" / "kaggle-auto" / "bad_link.py").symlink_to(secret_m)
                subprocess.run(tcb_gate._candidate_git_cmd(wt_g, "add", "-A"), check=True, env=tcb_gate._candidate_git_env())
                subprocess.run(
                    tcb_gate._candidate_git_cmd(wt_g, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", case_name),
                    check=True, capture_output=True, env=tcb_gate._candidate_git_env(),
                )
                rep_g = tcb_gate.verify_worktree(
                    worktree=wt_g,
                    base_ref=base_head,
                    venv_python=Path(sys.executable),
                    out_dir=root / f"verify_{case_name}",
                    scope="agent_l1",
                )
                self.assertFalse(rep_g["all_gates_passed"])
                self.assertTrue(rep_g["gates"]["gateA_unit_tests"].get("skipped"))
                self.assertTrue(rep_g["gates"]["gateB_live_smokes"].get("skipped"))
                self.assertFalse(sentinel_pwn.exists(), f"{case_name} executed Gate A candidate code!")

    def test_9_p0_2_host_track_ac_preserves_l2_control_gpu_sched_modification(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            host_repo = root / "mini_host_repo"
            (host_repo / "src" / "rsi_ml").mkdir(parents=True)
            (host_repo / "control" / "kaggle19-baseline-20261024").mkdir(parents=True)
            (host_repo / "tests").mkdir()
            (host_repo / "rsi-host").write_text("#!/bin/sh\n", encoding="utf-8")
            (host_repo / "src" / "rsi_ml" / "__init__.py").write_text("VER = 1\n", encoding="utf-8")
            (host_repo / "control" / "kaggle19-baseline-20261024" / "gpu_sched.py").write_text(
                "def pick_gpu():\n    return 0\n", encoding="utf-8"
            )
            (host_repo / "tests" / "test_sched.py").write_text(
                "import unittest\nfrom gpu_sched import pick_gpu\n"
                "class S(unittest.TestCase):\n    def test_p(self):\n        self.assertEqual(pick_gpu(), 1)\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "-C", str(host_repo), "init", "-b", "main"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(host_repo), "add", "-A"], check=True, capture_output=True)
            subprocess.run(
                ["git", "-C", str(host_repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "init"],
                check=True, capture_output=True,
            )
            base_head = subprocess.check_output(["git", "-C", str(host_repo), "rev-parse", "HEAD"], text=True).strip()

            k_run = _make_kaggle_run(root)
            out_dir = root / "host_l2_out"
            seen_flags: dict = {}

            def _host_l2_runner(
                *, owner, workspace, evidence, prompt, schema, output_path, readonly_paths, tools_str,
                extra_env=None, allow_writable_control=False, readonly_git_metadata=False,
            ):
                seen_flags["allow_writable_control"] = allow_writable_control
                seen_flags["readonly_git_metadata"] = readonly_git_metadata
                # Simulate Host runtime control scratch files alongside an authorized tracked control/ edit
                (workspace / "control" / "agent-settings.json").write_text("{}\n", encoding="utf-8")
                (workspace / "control" / "RESOURCE_ACTIVE_MOUNTS.json").write_text("{}\n", encoding="utf-8")
                (workspace / "control" / "codex-schema-xyz.json").write_text("{}\n", encoding="utf-8")
                (workspace / "control" / "kaggle19-baseline-20261024" / "gpu_sched.py").write_text(
                    "def pick_gpu():\n    return 1\n", encoding="utf-8"
                )
                ret = {
                    "pr_needed": True, "scope": "host_ops_l2", "title": "fix(sched): pick gpu 1",
                    "summary": "Fix gpu_sched", "findings_addressed": ["F-15"],
                    "changed_files": ["control/kaggle19-baseline-20261024/gpu_sched.py"],
                    "global_m_proposed": False, "global_p_changed": False,
                    "test_commands_run": ["unittest"], "rationale": "r",
                }
                output_path.write_text(json.dumps(ret), encoding="utf-8")
                return 0, ret

            rec = u_runner.run_u_cycle(
                run_roots=[k_run],
                out_dir=out_dir,
                mode="pr-only",
                repo_root=host_repo,
                base_ref=base_head,
                scope="host_ops_l2",
                global_m_path=None,
                include_earlier_runs=False,
                venv_python=Path(sys.executable),
                host_python=Path(sys.executable),
                proposal_id="l2-gpu-sched",
                turn_runner=_host_l2_runner,
            )
            self.assertTrue(seen_flags["allow_writable_control"])
            self.assertTrue(seen_flags["readonly_git_metadata"])
            pr = rec["track_ac_pr"]
            self.assertTrue(pr["pr_created"], pr)
            self.assertTrue(pr["all_gates_passed"], pr)
            patch_text = Path(pr["patch_path"]).read_text(encoding="utf-8")
            self.assertIn("control/kaggle19-baseline-20261024/gpu_sched.py", patch_text)
            self.assertNotIn("agent-settings.json", patch_text)
            self.assertNotIn("codex-schema-xyz.json", patch_text)
            self.assertTrue((Path(pr["worktree_dir"]) / "control" / "kaggle19-baseline-20261024" / "gpu_sched.py").is_file())
            committed = subprocess.check_output(
                ["git", "-C", pr["worktree_dir"], "show", "--name-only", "--pretty=format:", "HEAD"], text=True
            ).splitlines()
            self.assertEqual([c for c in committed if c.strip()], ["control/kaggle19-baseline-20261024/gpu_sched.py"])

    def test_10_p0_3_p1_7_p2_2_complete_forbidden_ro_git_exclusion_symlink_loops_grounding_and_ledger_eval_guard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            round_dir, launch_dir = _make_darvin_round(root, subnet_id=991)

            # 1) Extra-evidence dir with its own DARVIN_CASE.json forbidden root, clean sibling, .git, symlink loop, external symlink, and binary file
            extra_dir = root / "extra_bundle"
            (extra_dir / "blocked_sub").mkdir(parents=True)
            (extra_dir / ".git").mkdir(parents=True)
            (extra_dir / ".git" / "config").write_text("[core]\n\trepositoryformatversion = 0\nref=88888888\n", encoding="utf-8")
            (extra_dir / "DARVIN_CASE.json").write_text(
                json.dumps({"forbidden_symlink_roots": [str(extra_dir / "blocked_sub")]}), encoding="utf-8"
            )
            (extra_dir / "blocked_sub" / "secret_eval.json").write_text(
                json.dumps({"ref": "77777777", "sha": "bbbbbbbbbbbbbbbb"}), encoding="utf-8"
            )
            (extra_dir / "summary.md").write_text("Clean sibling summary ref=12345678\n", encoding="utf-8")
            (extra_dir / "weights.pt").write_bytes(b"\x00\x01\x02ref=66666666\x00" * 10)
            ext_unmounted = root / "outside_unmounted.txt"
            ext_unmounted.write_text("ref=55555555\n", encoding="utf-8")
            (extra_dir / "escape_link.txt").symlink_to(ext_unmounted)
            (extra_dir / "loop_dir").mkdir()
            (extra_dir / "loop_dir" / "self_loop").symlink_to(extra_dir / "loop_dir")

            # 2) Plant a host_evaluation pointing into forbidden host-only/dev-truth inside STATE.json
            state_p = launch_dir / "run" / "STATE.json"
            state_doc = json.loads(state_p.read_text(encoding="utf-8"))
            evil_eval = round_dir / "host-only" / "dev-truth" / "secret_receipt.json"
            evil_eval.write_text(
                json.dumps({"value": 0.9999, "cases": [{"id": "SECRET_CASE", "score": 0.9999}]}), encoding="utf-8"
            )
            state_doc["candidates"].append({
                "id": "t_evil:1",
                "task_id": "t_evil",
                "return": {"status": "completed", "host_evaluation": str(evil_eval)},
            })
            state_p.write_text(json.dumps(state_doc), encoding="utf-8")

            # 3) Forbidden tree_path MUST fail closed BEFORE reading prior tree or creating ledger
            forbidden_tree = round_dir / "host-only" / "TREE.md"
            forbidden_tree.write_text("# Secret Tree\n", encoding="utf-8")
            out_fb = root / "out_fb"
            with self.assertRaises(ValueError):
                u_runner.run_u_cycle(
                    run_roots=[launch_dir],
                    out_dir=out_fb,
                    tree_path=forbidden_tree,
                    mode="tree-only",
                    include_earlier_runs=False,
                    turn_runner=lambda **kw: (0, None),
                )
            self.assertFalse((out_fb / "LINEAGE_LEDGER.json").exists())

            # 4) Run normal tree-only with extra_dir -> summary.md preserved, blocked_sub/.git/escape_link/binary excluded, evil host_eval blocked
            out_ok = root / "out_ok"
            tree_ok = root / "tree_ok" / "DEMO_TREE.md"
            tree_ok.parent.mkdir()
            tree_ok.write_text("# Prior\n", encoding="utf-8")
            captured_ro: list[str] = []

            def _cap(**kw):
                captured_ro.extend(kw["readonly_paths"])
                return 0, None

            u_runner.run_u_cycle(
                run_roots=[launch_dir],
                out_dir=out_ok,
                tree_path=tree_ok,
                mode="tree-only",
                extra_evidence_paths=[extra_dir],
                include_earlier_runs=False,
                turn_runner=_cap,
            )
            wb = (out_ok / "wave-pack" / "WAVE_BRIEF.md").read_text(encoding="utf-8")
            self.assertIn("summary.md", wb)
            self.assertNotIn("blocked_sub", wb)
            self.assertNotIn(".git", wb)
            self.assertNotIn("escape_link.txt", wb)
            self.assertTrue(any(p.endswith("summary.md") for p in captured_ro), captured_ro)
            self.assertFalse(any("blocked_sub" in p or ".git" in p or "outside_unmounted" in p for p in captured_ro), captured_ro)
            grounding = json.loads((out_ok / "GROUNDING_FACTS.json").read_text(encoding="utf-8"))
            self.assertIn("12345678", grounding["known_refs"])
            for leaked_ref in ("77777777", "88888888", "66666666", "55555555"):
                self.assertNotIn(leaked_ref, grounding["known_refs"])

            ledger_doc = json.loads((tree_ok.parent / "LINEAGE_LEDGER.json").read_text(encoding="utf-8"))
            cands_by_id = {c["id"]: c for c in ledger_doc["runs"][0]["candidates"]}
            self.assertIsNone(cands_by_id["t_evil:1"]["dev_score"])
            self.assertIsNone(cands_by_id["t_evil:1"]["per_case_scores"])

            # 5) Standalone wave-pack CLI / build_wave_pack filters forbidden/private extra paths (P2-2)
            wp_dir = root / "standalone_wp"
            u_sys.build_wave_pack(
                [launch_dir],
                wp_dir,
                extra_evidence_paths=[extra_dir, round_dir / "host-only" / "host_env.json"],
            )
            wp_brief = (wp_dir / "WAVE_BRIEF.md").read_text(encoding="utf-8")
            self.assertIn("summary.md", wp_brief)
            self.assertNotIn("blocked_sub", wp_brief)
            self.assertNotIn("host_env.json", wp_brief)

    def test_11_p0_4_p0_5_fresh_attempt_workspaces_and_readonly_tree_dir_boundary(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, launch_dir = _make_darvin_round(root, subnet_id=992)
            tree_dir = root / "tree_dir"
            tree_dir.mkdir()
            tree_path = tree_dir / "DEMO_TREE.md"
            tree_path.write_text("# Tree\n", encoding="utf-8")

            # P0-5: proposal-only and dry_run_no_apply_tree MUST fail closed BEFORE writing into tree_path.parent
            for bad_out in (tree_dir, tree_dir / "nested_out"):
                with self.assertRaises(ValueError):
                    u_runner.run_u_cycle(
                        run_roots=[launch_dir],
                        out_dir=bad_out,
                        tree_path=tree_path,
                        mode="proposal-only",
                        include_earlier_runs=False,
                        turn_runner=lambda **kw: (0, None),
                    )
                with self.assertRaises(ValueError):
                    u_runner.run_u_cycle(
                        run_roots=[launch_dir],
                        out_dir=bad_out,
                        tree_path=tree_path,
                        mode="tree-only",
                        dry_run_no_apply_tree=True,
                        include_earlier_runs=False,
                        turn_runner=lambda **kw: (0, None),
                    )
                with self.assertRaises(ValueError):
                    u_runner.post_round_hook(
                        round_runs=[launch_dir],
                        out_dir=bad_out,
                        tree_path=tree_path,
                        mode="proposal-only",
                        include_earlier_runs=False,
                        turn_runner=lambda **kw: (0, None),
                    )
            self.assertFalse((tree_dir / "nested_out").exists())
            self.assertFalse((tree_dir / "LINEAGE_LEDGER.json").exists())
            self.assertFalse((tree_dir / ".post_round.lock").exists())

            # P0-5: pre-existing symlink out_dir/LINEAGE_LEDGER.json -> tree_dir/LINEAGE_LEDGER.json refused
            out_link = root / "out_link"
            out_link.mkdir()
            (out_link / "LINEAGE_LEDGER.json").symlink_to(tree_dir / "LINEAGE_LEDGER.json")
            with self.assertRaises(ValueError):
                u_runner.run_u_cycle(
                    run_roots=[launch_dir],
                    out_dir=out_link,
                    tree_path=tree_path,
                    mode="proposal-only",
                    include_earlier_runs=False,
                    turn_runner=lambda **kw: (0, None),
                )
            self.assertFalse((tree_dir / "LINEAGE_LEDGER.json").exists())

            # P0-4: Track B and Track D attempts get distinct fresh workspaces strictly inside out_dir
            out_fresh = root / "out_fresh"
            seen_ws: list[Path] = []

            def _attempt_tracker(*, owner, workspace, evidence, prompt, schema, output_path, readonly_paths, tools_str, extra_env=None):
                seen_ws.append(Path(workspace).resolve())
                if owner.endswith("-1"):
                    # Plant a stale file and a workspace/data symlink on attempt 1
                    (Path(workspace) / "ROUND_UPGRADE_PROPOSAL.md").write_text("stale\n", encoding="utf-8")
                    (Path(workspace) / "COMPETITION_TREE.md").write_text("stale\n", encoding="utf-8")
                    (Path(workspace) / "data").symlink_to(root)
                else:
                    # Attempt 2 MUST start clean without attempt 1's stale files or symlinks
                    self.assertFalse((Path(workspace) / "ROUND_UPGRADE_PROPOSAL.md").exists())
                    self.assertFalse((Path(workspace) / "COMPETITION_TREE.md").exists())
                    self.assertFalse((Path(workspace) / "data").exists())
                return 0, None

            u_runner.run_u_cycle(
                run_roots=[launch_dir],
                out_dir=out_fresh,
                tree_path=tree_path,
                mode="proposal-only",
                include_earlier_runs=False,
                turn_runner=_attempt_tracker,
            )
            self.assertEqual(len(seen_ws), 2)
            self.assertNotEqual(seen_ws[0], seen_ws[1])
            self.assertTrue(all(ws.is_relative_to(out_fresh.resolve()) for ws in seen_ws))

    def test_12_p1_1_ranking_validated_delivery_shas_and_type_b_symlink_sig(self):
        class _MiniCtrl:
            def __init__(self, run_dir: Path, is_ko: bool = False):
                self._cache: dict = {}
                self.root = run_dir
                self.run_dir = run_dir
                self._is_ko = is_ko
                self.config = {"selection": {"mode": "max"}, "task": {"metrics": {"direction": "max"}}}
                self.state = {"candidates": [], "tasks": {}}

            def _artifact_cache(self):
                return self._cache

            def _submission_filename(self):
                return "submission.csv"

            def _is_kernels_only_competition(self):
                return self._is_ko

            def _cached_delivery_artifact_info(self, path, submission_filename=None, *, rec=None, is_kernels_only=False):
                return director_artifacts._cached_delivery_artifact_info(
                    self, path, submission_filename, rec=rec, is_kernels_only=is_kernels_only
                )

            def _cached_file_sha256(self, path):
                return director_artifacts._cached_file_sha256(self, path)

            def _cached_zip_find_member_by_sha256(self, zip_path, target_sha256):
                return director_artifacts._cached_zip_find_member_by_sha256(self, zip_path, target_sha256)

            def _mid_ledger_receipts(self):
                return []

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ctrl = _MiniCtrl(root, is_ko=False)

            # 1) _candidate_delivery_shas & _resolve_candidate_lb MUST NOT mix stale delivery_identity SHA
            csv_p = root / "submission.csv"
            csv_p.write_bytes(b"id,y\n1,0\n")
            orig_st = csv_p.stat()
            rec = {"id": "t1:1", "task_id": "t1", "return": {"candidate": {"path": str(csv_p), "delivery_path": str(csv_p)}}}
            info_old = ctrl._cached_delivery_artifact_info(csv_p, "submission.csv", rec=rec, is_kernels_only=False)
            old_sha = info_old["sha256"]

            # Atomic same-size same-mtime replacement
            csv_tmp = root / "submission.csv.new"
            csv_tmp.write_bytes(b"id,y\n1,9\n")
            os.utime(csv_tmp, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
            os.replace(csv_tmp, csv_p)
            os.utime(csv_p, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
            new_sha = director_artifacts._file_sha256_full(csv_p)
            self.assertNotEqual(old_sha, new_sha)

            shas = director_ranking._candidate_delivery_shas(ctrl, rec, str(csv_p), "submission.csv", False)
            self.assertEqual(shas, {new_sha.lower()})
            self.assertNotIn(old_sha.lower(), shas)

            # Receipt tagged with old_sha must NOT match modified candidate via fingerprint
            old_receipt = [{"key": "other::k", "task_id": "t1", "phase": "scored", "public_score": 0.99, "bundle_fingerprint": old_sha}]
            lb = director_ranking._resolve_candidate_lb(
                ctrl, "t1", "t1:1", rec["return"], rec=rec, ledger_receipts=old_receipt
            )
            self.assertIsNone(lb["public_score"])
            self.assertEqual(lb["default_delivery_sha256"], new_sha)

            # 2) Type B directory with external read-only CSV symlink invalidates when target updates
            ext_dir = root / "external_ro"
            ext_dir.mkdir()
            ext_csv = ext_dir / "submission.csv"
            ext_csv.write_bytes(b"id,y\n1,1\n")
            ext_st = ext_csv.stat()
            type_b_dir = root / "type_b_dir"
            type_b_dir.mkdir()
            (type_b_dir / "submission.csv").symlink_to(ext_csv)
            rec_b: dict = {}
            info_b1 = ctrl._cached_delivery_artifact_info(type_b_dir, "submission.csv", rec=rec_b, is_kernels_only=False)

            ext_tmp = ext_dir / "submission.csv.new"
            ext_tmp.write_bytes(b"id,y\n1,8\n")
            os.utime(ext_tmp, ns=(ext_st.st_atime_ns, ext_st.st_mtime_ns))
            os.replace(ext_tmp, ext_csv)
            os.utime(ext_csv, ns=(ext_st.st_atime_ns, ext_st.st_mtime_ns))
            info_b2 = ctrl._cached_delivery_artifact_info(type_b_dir, "submission.csv", rec=rec_b, is_kernels_only=False)
            self.assertNotEqual(info_b1["sha256"], info_b2["sha256"])

    def test_13_p1_2_p2_3_kaggle_t0_fallback_order_account_sync_grouping_and_f06_denominator(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) Kaggle T0 fallback restores runnable_code_parent (0.60) before historical_anchor (0.50)
            k_run = root / "kaggle_wave" / "r02"
            (k_run / "run" / "control").mkdir(parents=True)
            (k_run / "run" / "tasks" / "t1" / "workspace").mkdir(parents=True)
            (k_run / "run" / "CONFIG.json").write_text(
                json.dumps({
                    "competition": "titanic",
                    "selection": {"metric": "accuracy", "mode": "max"},
                    "startpoint_lineage": {
                        "runnable_code_parent": {"dev_score": 0.60},
                        "historical_anchor": {"dev_score": 0.50},
                    },
                }),
                encoding="utf-8",
            )
            (k_run / "run" / "STATE.json").write_text(
                json.dumps({"status": "completed", "tasks": {"t1": {"status": "completed", "workspace": str(k_run / "run" / "tasks" / "t1" / "workspace")}}, "candidates": []}),
                encoding="utf-8",
            )
            (k_run / "run" / "control" / "MID_LEDGER.json").write_text(
                json.dumps({
                    "competition": "titanic",
                    "items": {
                        "t1::c1": {
                            "task_id": "t1", "candidate": "c1", "phase": "scored",
                            "public_score": 0.85, "kaggle_owner": "pool_acct", "account_name": "acct2",
                            "submission_ref": "12345678", "created_epoch": 1700000100.0,
                        }
                    },
                }),
                encoding="utf-8",
            )
            k_sum = u_sys_telemetry.inspect_single_run(k_run)
            self.assertEqual(k_sum["platform"], "kaggle")
            self.assertAlmostEqual(k_sum["t0_dev_score"], 0.60, places=6)
            # P2-3: Kaggle native task workspace MUST NOT be counted into workspace_count / F-06 denominator
            self.assertEqual(k_sum["workspace_count"], 0)

            # 2) Same-named Darvin run ("r02") in mixed wave MUST NOT wipe out Kaggle "r02" account sync TODO
            d_parent = root / "darvin_wave" / "r02"
            d_launch = d_parent / "launch"
            (d_launch / "run" / "control").mkdir(parents=True)
            (d_parent / "ROUND.json").write_text(json.dumps({"ui_subnet_id": 777}), encoding="utf-8")
            (d_launch / "run" / "CONFIG.json").write_text(
                json.dumps({
                    "selection": {"metric": "score", "mode": "max"},
                    "startpoint_lineage": {
                        "runnable_code_parent": {"dev_score": 0.60},
                        "historical_anchor": {"dev_score": 0.50},
                    },
                }),
                encoding="utf-8",
            )
            (d_launch / "run" / "STATE.json").write_text(json.dumps({"status": "completed", "tasks": {}, "candidates": []}), encoding="utf-8")
            d_sum = u_sys_telemetry.inspect_single_run(d_launch)
            self.assertEqual(d_sum["platform"], "darvin")
            self.assertEqual(d_sum["run_name"], "r02")
            self.assertAlmostEqual(d_sum["t0_dev_score"], 0.50, places=6)

            cal = u_sys_audit.extract_cv_lb_calibration([k_run, d_launch])
            sync = u_sys_audit.extract_account_sync_todo(cal, primary_owner="zhitaoz", run_summaries=[k_sum, d_sum])
            self.assertEqual(sync["count"], 1)
            self.assertEqual(sync["items"][0]["competition"], "titanic")
            self.assertEqual(sync["items"][0]["run_name"], "r02")

    def test_14_p1_3_candidate_repo_python_gate_a_rsi_skills_shim_and_missing_submodule_fail(self):
        import tcb_gate

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) _select_repo_python selects Host venv for Host repo (with numpy) and Agent venv for Agent repo
            fake_host = root / "fake_host"
            (fake_host / "src" / "rsi_ml").mkdir(parents=True)
            (fake_host / "rsi-host").write_text("#!/bin/sh\n", encoding="utf-8")
            sel_host_py = u_runner._select_repo_python(fake_host, fake_host)
            if u_runner.DEFAULT_HOST_PYTHON.is_file():
                self.assertEqual(sel_host_py, u_runner.DEFAULT_HOST_PYTHON)
                np_chk = subprocess.run([str(sel_host_py), "-c", "import numpy, pandas"], capture_output=True)
                self.assertEqual(np_chk.returncode, 0, np_chk.stderr)

            # 2) Gate A resolves candidate rsi_skills strictly inside candidate worktree (NOT live editable install)
            cand_agent = root / "cand_agent"
            (cand_agent / "integrations" / "kaggle-auto").mkdir(parents=True)
            (cand_agent / "rsi-skills").mkdir(parents=True)
            (cand_agent / "skills").mkdir(parents=True)
            (cand_agent / "memory").mkdir(parents=True)
            (cand_agent / "tests").mkdir(parents=True)
            (cand_agent / "rsi-skills" / "__init__.py").write_text("CAND_SKILLS_MARKER = 'from_candidate_wt'\n", encoding="utf-8")
            (cand_agent / "integrations" / "kaggle-auto" / "u_sys.py").write_text("X = 1\n", encoding="utf-8")
            (cand_agent / "integrations" / "kaggle-auto" / "model_zoo.py").write_text("X = 1\n", encoding="utf-8")
            (cand_agent / "integrations" / "kaggle-auto" / "comp_repo.py").write_text(
                "def commit_verified_family(repo_dir, **kw):\n"
                "    (repo_dir / '.git').mkdir(parents=True, exist_ok=True)\n"
                "    return {'status': 'committed'}\n",
                encoding="utf-8",
            )
            (cand_agent / "integrations" / "kaggle-auto" / "host_tools").mkdir(parents=True)
            (cand_agent / "integrations" / "kaggle-auto" / "host_tools" / "__init__.py").write_text("", encoding="utf-8")
            (cand_agent / "integrations" / "kaggle-auto" / "host_tools" / "assets.py").write_text(
                "def _parse_python_requirement(s):\n    return (s.split('==')[0], s)\n", encoding="utf-8"
            )
            (cand_agent / "tests" / "test_skills_pin.py").write_text(
                "import pathlib, unittest, rsi_skills\n"
                "class S(unittest.TestCase):\n"
                "    def test_cand(self):\n"
                "        self.assertEqual(getattr(rsi_skills, 'CAND_SKILLS_MARKER', None), 'from_candidate_wt')\n"
                "        self.assertTrue(pathlib.Path(rsi_skills.__file__).resolve().is_relative_to(pathlib.Path.cwd().resolve()))\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "-C", str(cand_agent), "init", "-b", "usys/test"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(cand_agent), "add", "-A"], check=True, capture_output=True)
            subprocess.run(
                ["git", "-C", str(cand_agent), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "init"],
                check=True, capture_output=True,
            )
            base_sha = subprocess.check_output(["git", "-C", str(cand_agent), "rev-parse", "HEAD"], text=True).strip()
            (cand_agent / "integrations" / "kaggle-auto" / "u_sys.py").write_text("X = 2\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(cand_agent), "add", "-A"], check=True, capture_output=True)
            subprocess.run(
                ["git", "-C", str(cand_agent), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "edit"],
                check=True, capture_output=True,
            )
            agent_py = u_runner.DEFAULT_AGENT_PYTHON if u_runner.DEFAULT_AGENT_PYTHON.is_file() else Path(sys.executable)
            rep = tcb_gate.verify_worktree(
                worktree=cand_agent,
                base_ref=base_sha,
                venv_python=agent_py,
                out_dir=root / "gate_out",
                scope="agent_l1",
            )
            self.assertTrue(rep["all_gates_passed"], rep)

            # 3) Missing offline rsi-skills submodule fails cleanly in prepare_worktree when no installed package exists
            sub_src = root / "sub_src"
            sub_src.mkdir()
            subprocess.run(["git", "-C", str(sub_src), "init", "-b", "main"], check=True, capture_output=True)
            (sub_src / "__init__.py").write_text("X = 1\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(sub_src), "add", "-A"], check=True, capture_output=True)
            subprocess.run(
                ["git", "-C", str(sub_src), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "sub"],
                check=True, capture_output=True,
            )
            super_repo = root / "super_repo"
            super_repo.mkdir()
            subprocess.run(["git", "-C", str(super_repo), "init", "-b", "main"], check=True, capture_output=True)
            subprocess.run(
                ["git", "-C", str(super_repo), "-c", "protocol.file.allow=always", "submodule", "add", str(sub_src), "rsi-skills"],
                check=True, capture_output=True,
            )
            subprocess.run(
                ["git", "-C", str(super_repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "add sub"],
                check=True, capture_output=True,
            )
            diag_p = root / "diag.json"
            diag_p.write_text(json.dumps({"findings": []}), encoding="utf-8")
            missing_ref = root / "nonexistent_sub"
            with patch.object(u_sys, "_has_non_editable_installed_package", return_value=False):
                with self.assertRaises(RuntimeError):
                    u_sys.prepare_worktree(
                        repo_root=super_repo,
                        base_ref="HEAD",
                        proposal_id="missing-sub",
                        worktree_dir=root / "wt_missing_sub",
                        diagnosis_path=diag_p,
                        skills_reference=missing_ref,
                        scope="agent_l1",
                    )

    def test_15_p1_4_p1_8_track_d_strict_publish_and_full_mode_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, launch_dir = _make_darvin_round(root, subnet_id=993)
            tree_dir = root / "tree_box"
            tree_dir.mkdir()
            tree_path = tree_dir / "DEMO_TREE.md"
            tree_path.write_text("# Tree\n", encoding="utf-8")

            # P1-4: empty headings, heading-only approval, agent_return=None, blocked/unchanged status ALL rejected
            empty_headings_md = (
                "# Proposal\n"
                "## 1. Eval Harness & Distribution Parity\n"
                "## 2. Reliability & Tail-Latency\n"
                "## 3. Platform Capabilities & Architecture Ceilings\n"
                "## 4. Prioritized Human-Approved Actions (P0)\n"
            )
            good_ret = {
                "status": "generated",
                "proposal_file": "ROUND_UPGRADE_PROPOSAL.md",
                "summary": "s",
                "eval_parity_gaps": ["a"],
                "reliability_defenses": ["b"],
                "capability_ceilings": ["c"],
                "prioritized_actions": [{
                    "priority": "P0", "title": "Fix eval", "target_layer": "eval",
                    "expected_impact": "high", "evidence_refs": [], "requires_human_approval": True,
                }],
            }
            self.assertFalse(u_runner.validate_upgrade_proposal(empty_headings_md, agent_return=good_ret)["passed"])
            valid_md = (
                "# Proposal\n"
                "## 1. Eval Harness & Distribution Parity\nParity details here.\n"
                "## 2. Reliability, Failure & Tail-Latency Defenses\nTimeout guardrail details.\n"
                "## 3. Platform Capabilities & Architecture Ceilings\nCapability audit details.\n"
                "## 4. Prioritized Human-Approved Actions (P0 / P1 / P2)\nP0 item (需人类审批后在下一轮前落地).\n"
            )
            self.assertFalse(u_runner.validate_upgrade_proposal(valid_md, agent_return=None)["passed"])
            self.assertFalse(u_runner.validate_upgrade_proposal(valid_md, agent_return={**good_ret, "status": "blocked"})["passed"])
            self.assertFalse(u_runner.validate_upgrade_proposal(valid_md, agent_return={**good_ret, "status": "unchanged"})["passed"])
            self.assertTrue(u_runner.validate_upgrade_proposal(valid_md, agent_return=good_ret)["passed"])

            # P1-8: In full mode, Track A/C runs BEFORE Track D and succeeds even when Track D writes non-UTF-8 bytes or raises!
            repo = root / "mini_repo"
            repo.mkdir()
            subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True, capture_output=True)
            (repo / "README.md").write_text("hi\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, capture_output=True)
            subprocess.run(
                ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "init"],
                check=True, capture_output=True,
            )
            base_head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
            call_order: list[str] = []

            def _order_and_bad_d_runner(*, owner, workspace, evidence, prompt, schema, output_path, readonly_paths, tools_str, extra_env=None):
                call_order.append(owner)
                if owner.startswith("u-tree-"):
                    return 0, None
                if owner == "u-generic-auditor":
                    return 0, {
                        "pr_needed": False, "scope": "none", "title": "", "summary": "clean",
                        "findings_addressed": [], "changed_files": [], "global_m_proposed": False,
                        "global_p_changed": False, "test_commands_run": [], "rationale": "none",
                    }
                # Track D writes invalid UTF-8 on attempt 1 and raises on attempt 2
                if owner == "u-upgrade-proposal-1":
                    (Path(workspace) / "ROUND_UPGRADE_PROPOSAL.md").write_bytes(b"\xff\xfe\xfa\xfb")
                    return 0, good_ret
                raise RuntimeError("simulated track D boom")

            out_full = root / "out_full"
            rec_full = u_runner.run_u_cycle(
                run_roots=[launch_dir],
                out_dir=out_full,
                tree_path=tree_path,
                mode="full",
                repo_root=repo,
                base_ref=base_head,
                global_m_path=None,
                include_earlier_runs=False,
                turn_runner=_order_and_bad_d_runner,
            )
            self.assertLess(call_order.index("u-generic-auditor"), call_order.index("u-upgrade-proposal-1"))
            self.assertTrue((out_full / "RUN_U_RECEIPT.json").is_file())
            self.assertEqual(rec_full["track_ac_pr"]["proposal_status"], "no_pr_needed")
            self.assertFalse(rec_full["track_d_proposal"]["generated"])
            self.assertIn("RuntimeError", rec_full["track_d_proposal"].get("error", ""))

    def test_16_p1_5_p1_6_p1_9_p1_10_p2_1_ledger_semantics_cost_dedup_launcher_symlink_and_short_sha(self):
        import importlib.util

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) P1-5 & P2-1: metric/mode preservation, atomic SHA merge, corrupt ledger refusal, code_parent_candidate_id
            run_r = root / "run_rmse"
            (run_r / "run" / "control").mkdir(parents=True)
            (run_r / "run" / "CONFIG.json").write_text(
                json.dumps({"competition": "house", "selection": {"metric": "rmse", "mode": "min"}}), encoding="utf-8"
            )
            (run_r / "run" / "STATE.json").write_text(
                json.dumps({
                    "status": "completed",
                    "tasks": {},
                    "candidates": [{
                        "id": "c1:1",
                        "task_id": "c1",
                        "code_parent_candidate_id": "t0-baseline",
                        "candidate_sha256": "deadbeef12345678",
                        "delivery_identity": {"sha256": "a" * 64},
                        "return": {"status": "completed", "evaluation": {"results": {"rmse": 0.123}}},
                    }],
                }),
                encoding="utf-8",
            )
            ledger_p = root / "LINEAGE_LEDGER.json"
            u_runner.build_lineage_ledger([run_r], ledger_p)
            doc1 = json.loads(ledger_p.read_text(encoding="utf-8"))
            self.assertEqual(doc1["runs"][0]["metric"], "rmse")
            self.assertEqual(doc1["runs"][0]["mode"], "min")
            c1 = doc1["runs"][0]["candidates"][0]
            self.assertEqual(c1["code_parent_candidate_id"], "t0-baseline")
            self.assertEqual(c1["full_sha256"], "a" * 64)
            self.assertEqual(c1["dev_candidate_sha256"], "deadbeef12345678")
            self.assertEqual(c1["delivery_sha256"], "a" * 64)

            # Remove CONFIG.json and update candidate to a different prefix only -> rmse/min preserved & SHA triple stays coherent
            (run_r / "run" / "CONFIG.json").unlink()
            (run_r / "run" / "STATE.json").write_text(
                json.dumps({
                    "status": "completed",
                    "tasks": {},
                    "candidates": [{
                        "id": "c1:1",
                        "task_id": "c1",
                        "candidate_sha256_prefix": "b" * 16,
                        "return": {"status": "completed"},
                    }],
                }),
                encoding="utf-8",
            )
            u_runner.build_lineage_ledger([run_r], ledger_p)
            doc2 = json.loads(ledger_p.read_text(encoding="utf-8"))
            self.assertEqual(doc2["runs"][0]["metric"], "rmse")
            self.assertEqual(doc2["runs"][0]["mode"], "min")
            c1_after = doc2["runs"][0]["candidates"][0]
            self.assertIsNone(c1_after["full_sha256"])
            self.assertEqual(c1_after["sha256_prefix"], "b" * 16)
            self.assertEqual(c1_after["short_sha"], "b" * 8)

            # Corrupt existing ledger MUST raise ValueError and preserve original bytes
            corrupt_p = root / "CORRUPT_LEDGER.json"
            corrupt_p.write_text("{corrupt json", encoding="utf-8")
            with self.assertRaises(ValueError):
                u_runner.build_lineage_ledger([run_r], corrupt_p)
            self.assertEqual(corrupt_p.read_text(encoding="utf-8"), "{corrupt json")

            # 2) P2-1: 8-char short SHA validator consistency
            grounding = {"known_refs": [], "known_shas": ["deadbeef12345678"], "known_short_shas": ["deadbeef"]}
            tree_with_8 = (
                "# T\n## Parent->Child DAG\n- c1 sha `deadbeef` vs fabricated `1234abcd`\n"
                "## Scoped Refuted Leaves\n- none\n## Champion Residual Map\n- ok\n## Unexplored Frontiers\n- ok\n"
            )
            val8 = u_runner.validate_competition_tree(tree_with_8, grounding)
            self.assertTrue(val8["passed"])
            self.assertTrue(any("1234abcd" in w for w in val8["warnings"]), val8)
            self.assertFalse(any("deadbeef" in w for w in val8["warnings"]), val8)

            # 3) P1-6: COST.json backfill deduplicates repeated calls on same evidence across ModelBudget reloads
            cost_root = root / "cost_dedup"
            cost_root.mkdir()
            b_cfg = {
                "backend": "native",
                "started_epoch": time.time() - 5.0,
                "model": {"name": "gpt-test", "auth_mode": "chatgpt"},
                "director_model": {"name": "gpt-test", "auth_mode": "chatgpt"},
                "budget": {"deadline_epoch": time.time() + 300, "max_output_tokens": 4096, "gpu_seconds": 0},
            }
            ev_dup = root / "ev_dup"
            ev_dup.mkdir()
            (ev_dup / "HOST_REQUEST.json").write_text(json.dumps({"session": "sess-1"}), encoding="utf-8")
            (ev_dup / "events.jsonl").write_text(
                json.dumps({"type": "turn.completed", "usage": {"input_tokens": 100, "output_tokens": 50}}) + "\n",
                encoding="utf-8",
            )
            b1 = ModelBudget(cost_root, b_cfg)
            self.assertEqual(u_runner._record_subscription_usage_from_evidence(b1, "u-tree-1", "gpt-test", ev_dup), 1)
            self.assertEqual(u_runner._record_subscription_usage_from_evidence(b1, "u-tree-1", "gpt-test", ev_dup), 0)
            b1.close()
            # Reload fresh ModelBudget (simulating interrupted rerun) -> STILL 0 double-count!
            b2 = ModelBudget(cost_root, b_cfg)
            self.assertEqual(u_runner._record_subscription_usage_from_evidence(b2, "u-tree-1", "gpt-test", ev_dup), 0)
            # Genuine new failed invocation in new evidence dir IS recorded
            ev_new = root / "ev_new"
            ev_new.mkdir()
            (ev_new / "HOST_REQUEST.json").write_text(json.dumps({"session": "sess-2"}), encoding="utf-8")
            (ev_new / "events.jsonl").write_text(
                json.dumps({"type": "turn.completed", "usage": {"input_tokens": 200, "output_tokens": 60}}) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(u_runner._record_subscription_usage_from_evidence(b2, "u-tree-2", "gpt-test", ev_new), 1)
            b2.close()
            cost_doc = json.loads((cost_root / "COST.json").read_text(encoding="utf-8"))
            self.assertEqual(cost_doc["model_requests"], 2)
            self.assertEqual(cost_doc["input_tokens"], 300)
            self.assertEqual(cost_doc["output_tokens"], 110)

            # 4) P1-9: launch_competition_rsi rejects symlink --competition-tree BEFORE .resolve()
            launcher_path = AGENT_ROOT / "scripts" / "launch_competition_rsi.py"
            spec = importlib.util.spec_from_file_location("launch_competition_rsi_test", launcher_path)
            launcher = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(launcher)
            real_t = root / "real_comp_tree.md"
            real_t.write_text("# Real\n", encoding="utf-8")
            sym_t = root / "sym_comp_tree.md"
            sym_t.symlink_to(real_t)
            goal_p = root / "GOAL.md"
            goal_p.write_text("# Goal\n", encoding="utf-8")
            base_dir = root / "base"
            base_dir.mkdir()
            with self.assertRaises(SystemExit) as cm:
                launcher.main([
                    "--competition", "demo",
                    "--run-dir", str(root / "l_run"),
                    "--baseline-dir", str(base_dir),
                    "--goal-md", str(goal_p),
                    "--competition-tree", str(sym_t),
                    "--offline-dry-run",
                ])
            self.assertIn("symlink", str(cm.exception).lower())

            # 5) P1-10: Track A/C prompt clarifies RO .git and host-owned commit boundary
            p_ac = u_runner._build_generic_auditor_prompt(
                wave_pack_dir=root,
                run_roots=[run_r],
                worktree_dir=root,
                scope="agent_l1",
                global_m_path=None,
                competition_terms=[],
            )
            self.assertIn("read-only", p_ac.lower())
            self.assertIn("DO NOT run `git commit`", p_ac)


if __name__ == "__main__":
    unittest.main()
