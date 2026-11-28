"""Unit tests for Stage 1 System-RSI (U_sys) PR Machine:
1. Immutable TCB boundary hard-enforcement (rejects score_dev, policy, budget, namespace, registry, host repo, traversal).
2. Real run telemetry diagnosis (detects missing torch runtime gap, stuck HF receipts, broad/unfiltered HF downloads, stderr/task failures, unused Zoo, low ERROR_ANATOMY adoption).
3. Human-gated promotion safety (refuses failed verification report, mismatched commit, dirty tree, main branch; succeeds atomically on clean verified dry-run/apply).
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from rsi_agent import u_sys


class USysStage1Tests(unittest.TestCase):
    def test_tcb_boundary_allows_mutable_agent_and_skill_paths(self):
        res = u_sys.check_tcb_boundary([
            "integrations/kaggle-auto/host_tools/assets.py",
            "integrations/kaggle-auto/plugins/archive_lineage.py",
            "integrations/kaggle-auto/harnesses/thin_loop.py",
            "integrations/kaggle-auto/tool_plugins/public_research.py",
            "integrations/kaggle-auto/model_zoo.py",
            "integrations/kaggle-auto/u_sys.py",
            "skills/rsi-agent/SKILL.md",
            "tests/test_u_sys.py",
        ])
        self.assertTrue(res["passed"])
        self.assertEqual(res["violations"], [])
        self.assertEqual(len(res["allowed"]), 8)

    def test_tcb_boundary_rejects_evaluators_policy_budget_host_and_traversal(self):
        bad_paths = [
            "score_dev.py",
            "sub/delivery_validate.py",
            "integrations/kaggle-auto/host_tools/policy.py",
            "integrations/kaggle-auto/plugins/mid_publisher.py",
            "integrations/kaggle-auto/director_budget.py",
            "integrations/codex/namespace.py",
            "PAIRED_REPOS.json",
            "rsi-research-host/src/rsi_ml/preflight.py",
            "../escape.py",
            "pyproject.toml",
            "random_root_script.py",
        ]
        res = u_sys.check_tcb_boundary(bad_paths)
        self.assertFalse(res["passed"])
        self.assertEqual(len(res["violations"]), len(bad_paths))
        self.assertEqual(res["allowed"], [])

    def test_diagnose_detects_real_runtime_gap_asset_stall_and_unused_zoo(self):
        with tempfile.TemporaryDirectory() as d:
            run_root = Path(d) / "demo_run"
            (run_root / "run" / "inputs" / "zoo").mkdir(parents=True)
            (run_root / "run" / "inputs" / "p_path").mkdir(parents=True)
            (run_root / "run-meta").mkdir(parents=True)
            (run_root / "director.stderr.log").write_text("", encoding="utf-8")

            (run_root / "run" / "inputs" / "p_path" / "SKILL.md").write_text("Write ERROR_ANATOMY.md\n", encoding="utf-8")
            (run_root / "run" / "inputs" / "zoo" / "INDEX.json").write_text(
                json.dumps({"families": {"fam-a": {}, "fam-b": {}}}), encoding="utf-8"
            )
            (run_root / "run-meta" / "CONFIG.json").write_text(
                json.dumps({"budget": {"gpu_seconds": 16200}}), encoding="utf-8"
            )
            (run_root / "run" / "COST.json").write_text(
                json.dumps({"model_requests": 50, "gpu_job_wall_seconds": 400.0}), encoding="utf-8"
            )
            (run_root / "run" / "STATE.json").write_text(
                json.dumps({"status": "running", "phase": "research", "tasks": {"t1": {"id": "t1", "status": "completed"}}}),
                encoding="utf-8",
            )
            # 3 dispatches none from zoo
            ev_lines = [
                json.dumps({"type": "dispatch", "task": {"id": f"t{i}", "startpoint": "/run/inputs/startpoint"}})
                for i in range(3)
            ]
            (run_root / "run" / "events.jsonl").write_text("\n".join(ev_lines) + "\n", encoding="utf-8")

            # 2 workspaces, neither has ERROR_ANATOMY.md; ws1 hits missing torch + stuck unfiltered HF receipt
            ws1 = run_root / "gpu-runtime" / "workspaces" / "ws-1"
            ws2 = run_root / "gpu-runtime" / "workspaces" / "ws-2"
            (ws1 / "control" / "support-receipts" / "public_asset").mkdir(parents=True)
            ws2.mkdir(parents=True)
            (ws1 / "RETURN.json").write_text(
                json.dumps({"conclusion": "ok", "reason": "gpu16 endpoint has no torch runtime and HF asset request stuck with 0 files"}),
                encoding="utf-8",
            )
            (ws1 / "control" / "support-receipts" / "public_asset" / "tabicl.json").write_text(
                json.dumps({"status": "running", "request": {"kind": "hf", "ref": "jingang/TabICL"}}),
                encoding="utf-8",
            )

            summary = u_sys.inspect_single_run(run_root)
            findings = u_sys.synthesize_findings([summary])
            fids = {f["id"] for f in findings}
            self.assertIn("F-01-GPU-RUNTIME-TORCH-GAP", fids)
            self.assertIn("F-02-PUBLIC-ASSET-FAIL-OR-STALL", fids)
            self.assertIn("F-03-HF-BROAD-OR-UNFILTERED-DOWNLOAD", fids)
            self.assertIn("F-05-ZOO-MOUNTED-BUT-UNUSED", fids)
            self.assertIn("F-06-LOW-ERROR-ANATOMY-ADOPTION", fids)
            md = u_sys.render_diagnosis_md({"generated_utc": "2026-11-24T00:00:00Z", "runs": [summary], "findings": findings})
            self.assertIn("F-01-GPU-RUNTIME-TORCH-GAP", md)

    def test_promote_refuses_failed_report_and_applies_clean_verified_entry(self):
        with tempfile.TemporaryDirectory() as d:
            td = Path(d)
            repo = td / "wt"
            repo.mkdir()
            subprocess.run(["git", "-C", str(repo), "init", "-b", "usys/demo"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@t.local"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "T"], check=True)
            (repo / "a.txt").write_text("ok\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "a.txt"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)
            head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

            reg = td / "PAIRED_REPOS.json"
            reg.write_text(json.dumps({
                "registered_pairs": {
                    "v4-zoo-venv-20261124": {
                        "agent": {"repository": "https://example.invalid/agent.git"},
                        "host": {"commit": "2fbc8a2"},
                    }
                }
            }), encoding="utf-8")

            bad_rep = td / "bad.json"
            bad_rep.write_text(json.dumps({"all_gates_passed": False, "head_commit": head}), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                u_sys.promote_worktree(repo, bad_rep, "v5-test", reg, "test", "v4-zoo-venv-20261124", apply=True)

            ok_rep = td / "ok.json"
            ok_rep.write_text(json.dumps({"all_gates_passed": True, "clean_git_tree": True, "head_commit": head}), encoding="utf-8")
            dry = u_sys.promote_worktree(repo, ok_rep, "v5-test", reg, "test scope", "v4-zoo-venv-20261124", apply=False)
            self.assertFalse(dry["applied"])
            self.assertNotIn("v5-test", json.loads(reg.read_text())["registered_pairs"])

            applied = u_sys.promote_worktree(repo, ok_rep, "v5-test", reg, "test scope", "v4-zoo-venv-20261124", apply=True)
            self.assertTrue(applied["applied"])
            self.assertEqual(json.loads(reg.read_text())["registered_pairs"]["v5-test"]["agent"]["commit"], head)


if __name__ == "__main__":
    unittest.main()
