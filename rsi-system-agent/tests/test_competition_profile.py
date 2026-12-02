import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

AGENT_ROOT = Path(__file__).resolve().parents[1]
KAGGLE_AUTO = AGENT_ROOT / "integrations" / "kaggle-auto"
if str(KAGGLE_AUTO) not in sys.path:
    sys.path.insert(0, str(KAGGLE_AUTO))

from plugins.mid_publisher import MidPublisherPlugin


class CompetitionProfileAssetsAndMidPluginTests(unittest.TestCase):
    def test_slim_role_and_skill_files_exist_and_obey_size_caps(self):
        dir_role = KAGGLE_AUTO / "competition_director_role.md"
        exe_role = KAGGLE_AUTO / "competition_executor_role.md"
        slim_p = AGENT_ROOT / "skills" / "rsi-agent-competition" / "SKILL.md"
        self.assertTrue(dir_role.is_file(), f"Missing {dir_role}")
        self.assertTrue(exe_role.is_file(), f"Missing {exe_role}")
        self.assertTrue(slim_p.is_file(), f"Missing {slim_p}")
        self.assertLess(dir_role.stat().st_size, 2048)
        self.assertLess(exe_role.stat().st_size, 2048)
        self.assertLess(slim_p.stat().st_size, 3072)
        self.assertIn("BOARD.md", dir_role.read_text(encoding="utf-8"))
        self.assertIn("BOARD.md", exe_role.read_text(encoding="utf-8"))
        self.assertIn("15 KB", slim_p.read_text(encoding="utf-8"))

    def test_mid_plugin_accepts_type_c_bundle_dir_without_submission_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            ws = root / "tasks" / "t1" / "workspace"
            bundle = ws / "bundle"
            bundle.mkdir(parents=True)
            (bundle / "kernel-metadata.json").write_text(json.dumps({
                "id": "o/s", "code_file": "solve.py", "enable_internet": False
            }))
            (bundle / "solve.py").write_text("print('ok')\n")

            controller = SimpleNamespace(
                root=root,
                config={
                    "mid_submissions": {
                        "enabled": True,
                        "competition": "name-that-llm",
                        "is_kernels_only": True,
                        "submission_filename": "submission.parquet",
                    },
                    "mcp": {"binding": {"competition": "name-that-llm"}},
                    "delivery_validation": None,
                },
                state={
                    "phase": "research",
                    "mid_quota": {"status": "ready", "max_mid": 2, "is_kernels_only": True},
                    "tasks": {"t1": {"workspace": str(ws), "return": {}}},
                    "candidates": [],
                },
            )
            plugin = MidPublisherPlugin()
            plugin.queue_director_mid(controller, {
                "task_id": "t1",
                "candidate": "t1-v1",
                "submission_csv": None,
                "bundle_dir": str(bundle),
            })
            req_path = root / "control" / "mid-director-requests" / "t1-v1.json"
            self.assertTrue(req_path.is_file())
            payload = json.loads(req_path.read_text())
            self.assertEqual(payload["bundle_dir"], str(bundle.resolve()))
            self.assertEqual(payload["submission_csv"], "")

    def test_auto_calibrate_t0_stages_once_and_is_idempotent_across_restarts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            sp = root / "inputs" / "startpoint"
            sp.mkdir(parents=True)
            (sp / "kernel-metadata.json").write_text(json.dumps({
                "id": "o/sota", "code_file": "sota.py", "enable_internet": False
            }))
            (sp / "sota.py").write_text("print('sota')\n")
            events = []

            class DummyController:
                def __init__(self):
                    self.root = root
                    self.config = {
                        "profile": "competition",
                        "mid_submissions": {
                            "enabled": True,
                            "mode": "fixed",
                            "daily_limit": 5,
                            "used_today": 0,
                            "reserve_final": 1,
                            "competition": "name-that-llm",
                            "is_kernels_only": True,
                            "auto_calibrate_t0": True,
                            "submission_filename": "submission.parquet",
                        },
                        "mcp": {"binding": {"competition": "name-that-llm"}},
                        "native": {"host_source": ""},
                    }
                    self.state = {
                        "phase": "research",
                        "tasks": {},
                        "candidates": [],
                    }

                def event(self, name, data):
                    events.append((name, data))

                def save(self):
                    pass

            ctrl = DummyController()
            plugin = MidPublisherPlugin()
            plugin.on_init(ctrl, resume=False)
            req_path = root / "control" / "mid-director-requests" / "t0-baseline.json"
            self.assertTrue(req_path.is_file())
            first_bytes = req_path.read_bytes()
            payload = json.loads(first_bytes.decode("utf-8"))
            self.assertEqual(payload["task_id"], "t0-baseline")
            self.assertEqual(payload["bundle_dir"], str(sp.resolve()))
            self.assertEqual(payload["submission_csv"], "")

            # Simulate restart after ledger already recorded t0-baseline::t0-baseline
            (root / "control" / "MID_LEDGER.json").write_text(json.dumps({
                "items": {"t0-baseline::t0-baseline": {"phase": "scored", "public_score": 0.724}}
            }))
            req_path.unlink()
            plugin.on_init(ctrl, resume=True)
            self.assertFalse(req_path.exists(), "Restart must NOT re-stage already-recorded t0-baseline")

    def test_mid_quota_refreshes_after_utc_day_rollover(self):
        import time
        from unittest.mock import patch
        plugin = MidPublisherPlugin()
        yesterday = time.time() - 86400.0
        self.assertTrue(plugin._utc_day_rolled_over({'checked_epoch': yesterday, 'source': 'kaggle_api', 'max_mid': 0}))
        self.assertFalse(plugin._utc_day_rolled_over({'checked_epoch': time.time(), 'source': 'kaggle_api', 'max_mid': 0}))
        self.assertFalse(plugin._utc_day_rolled_over({'checked_epoch': yesterday, 'source': 'controller_fixed', 'max_mid': 0}))


class DirectorCompetitionProfileTests(unittest.TestCase):
    def _make_base_config(self, root: Path, *, truth_dir: Path | None = None):
        p_dir = root / "p_src"
        m_dir = root / "m_src"
        sp_dir = root / "startpoint_src"
        for d in (p_dir, m_dir, sp_dir):
            d.mkdir(parents=True, exist_ok=True)
        (p_dir / "SKILL.md").write_text("# Slim P\n")
        (m_dir / "INDEX.md").write_text("# Clean M\n")
        (sp_dir / "solve.py").write_text("print('sota')\n")
        (sp_dir / "kernel-metadata.json").write_text(json.dumps({
            "id": "o/sota", "code_file": "solve.py", "enable_internet": False
        }))
        goal = root / "GOAL.md"
        goal.write_text("# Goal\nBeat SOTA 0.724 on real Kaggle LB.\n")
        cfg = {
            "schema_version": 1,
            "condition": "D",
            "profile": "competition",
            "backend": "simulation",
            "max_executors": 2,
            "inputs": {
                "p_version": "p-comp-v1",
                "p_path": str(p_dir),
                "m_version": "m-comp-clean-r1",
                "m_path": str(m_dir),
                "goal_md": str(goal),
                "history_paths": [],
            },
            "task": {
                "question": "Beat SOTA 0.724",
                "hypothesis": "Start from SOTA",
                "startpoint": str(sp_dir),
                "metrics": {"primary": "dev_score", "direction": "max"},
                "rules": ["zero-nist"],
            },
            "budget": {
                "deadline_epoch": 9999999999.0,
                "model_requests": None,
                "request_bytes": None,
                "max_output_tokens": 4096,
                "gpu_seconds": 0,
            },
            "selection": {"metric": "dev_score", "mode": "max"},
            "forbidden_symlink_roots": [str(truth_dir)] if truth_dir else [],
            "simulation": {"director": [], "tasks": {}},
        }
        return cfg, sp_dir

    def test_snapshot_allows_readonly_symlinks_and_blocks_forbidden_roots(self):
        import os
        import director
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ro_models = root / "ro_models"
            ro_models.mkdir()
            (ro_models / "weights.bin").write_bytes(b"123456")
            truth = root / "host-private-truth"
            truth.mkdir()
            (truth / "truth.csv").write_text("id,y\n1,1\n")

            src = root / "src"
            src.mkdir()
            (src / "code.py").write_text("x = 1\n")
            os.symlink(ro_models, src / "models")

            dst = root / "dst_ok"
            director.snapshot(src, dst, allow_readonly_symlinks=True, forbidden_symlink_roots=[str(truth)])
            self.assertTrue((dst / "models").is_symlink())
            self.assertEqual((dst / "models").resolve(), ro_models.resolve())

            # Now place symlink targeting forbidden truth root
            os.symlink(truth / "truth.csv", src / "leak.csv")
            with self.assertRaises(ValueError) as ctx:
                director.snapshot(src, root / "dst_bad", allow_readonly_symlinks=True, forbidden_symlink_roots=[str(truth)])
            self.assertIn("forbidden", str(ctx.exception).lower())

    def test_competition_profile_loads_slim_roles_goal_board_and_normalizes_api_usd_zero(self):
        import os
        import director
        import u_sys
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ro_models = root / "ro_models"
            ro_models.mkdir()
            (ro_models / "big.pt").write_bytes(b"abc")
            truth = root / "host-private-truth"
            truth.mkdir()

            cfg, sp_dir = self._make_base_config(root, truth_dir=truth)
            os.symlink(ro_models, sp_dir / "models")
            run_dir = root / "run"

            ctrl = director.Controller(run_dir, cfg)
            self.assertTrue(ctrl._is_competition())
            self.assertLess((run_dir / "inputs" / "director_role.md").stat().st_size, 2048)
            self.assertLess((run_dir / "inputs" / "executor_role.md").stat().st_size, 2048)
            self.assertTrue((run_dir / "inputs" / "GOAL.md").is_file())
            self.assertTrue((run_dir / "inputs" / "startpoint" / "models").is_symlink())
            self.assertTrue((run_dir / "live" / "BOARD.md").is_file())
            self.assertFalse(ctrl._director_session_reuse_enabled())

            # api_usd_limit == 0 must be normalized cleanly in competition profile (even for native backend)
            ctrl.config["backend"] = "native"
            self.assertTrue(ctrl._director_session_reuse_enabled())
            ctrl.dispatch({
                "id": "t1",
                "line_id": "line-floor",
                "question": "q1",
                "hypothesis": "h1",
                "startpoint": str(run_dir / "inputs" / "startpoint"),
                "metrics": {"primary": "dev_score", "direction": "max"},
                "rules": ["zero-nist"],
                "budget": {"seconds": 600, "api_usd_limit": 0},
                "return_conditions": ["done"],
                "boundaries": ["offline"],
            })
            self.assertIsNone(ctrl.state["tasks"]["t1"]["task"]["budget"].get("api_usd_limit"))

            # Verify u_sys telemetry compatibility
            report = u_sys.inspect_single_run(root)
            self.assertEqual(report["total_dispatches"], 1)
            self.assertEqual(report["task_status_counts"].get("pending"), 1)
            self.assertFalse(report["p_expects_error_anatomy"])

    def test_dual_ruler_choose_best_prefers_verified_kaggle_public_score(self):
        import director
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, _ = self._make_base_config(root)
            run_dir = root / "run"
            ctrl = director.Controller(run_dir, cfg)

            f_a = run_dir / "cand_a.csv"
            f_b = run_dir / "cand_b.csv"
            f_a.write_text("id,y\n1,0.95\n")
            f_b.write_text("id,y\n1,0.53\n")
            ctrl.state["candidates"] = [
                {
                    "id": "t1:1",
                    "task_id": "t1",
                    "return": {
                        "status": "completed",
                        "candidate": {"path": str(f_a)},
                        "evaluation": {"results": {"dev_score": 0.95}},
                    },
                },
                {
                    "id": "t2:1",
                    "task_id": "t2",
                    "return": {
                        "status": "completed",
                        "candidate": {"path": str(f_b)},
                        "evaluation": {"results": {"dev_score": 0.41}},
                    },
                },
            ]
            ctrl.state["mid_public_scores"] = {"t2::t2-1": 0.530, "rec::t2:1": 0.530}
            ctrl.refresh_shared_board()
            board_text = (run_dir / "live" / "BOARD.md").read_text(encoding="utf-8")
            self.assertIn("0.530", board_text)
            self.assertTrue(ctrl.choose_best())
            self.assertEqual(ctrl.state["selection"]["task_id"], "t2")

    def test_review_regressions_c2_c3_c5_i5_i6_i7(self):
        import os
        import director
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # I6: relative external symlink survives 1st snapshot -> 2nd snapshot!
            ext_models = root / "shared_models"
            ext_models.mkdir()
            (ext_models / "w.bin").write_bytes(b"weights")
            cfg, sp_dir = self._make_base_config(root)
            os.symlink(os.path.relpath(ext_models, sp_dir), sp_dir / "models")
            run_dir = root / "run"
            ctrl = director.Controller(run_dir, cfg)
            # 2nd snapshot from inputs/startpoint -> executor workspace must NOT raise Broken symlink
            ws_dst = run_dir / "tasks" / "t_snap" / "workspace"
            director.snapshot(
                run_dir / "inputs" / "startpoint",
                ws_dst,
                allow_readonly_symlinks=True,
            )
            self.assertTrue((ws_dst / "models" / "w.bin").is_file())

            # C3: dedicated live/board/BOARD.md exists for Executor RO chroot mount
            self.assertTrue((run_dir / "live" / "board" / "BOARD.md").is_file())

            # I5: Turn-0 dispatch in competition profile does NOT require opening directions inventory
            ctrl.config["backend"] = "native"
            ctrl.apply_decision({
                "id": "d0",
                "based_on_revision": ctrl.state["revision"],
                "action": "dispatch",
                "reason": "Launch floor line directly",
                "evidence_refs": ["GOAL.md"],
                "mid_submit": None,
                "tasks": [{
                    "id": "t1",
                    "line_id": "line-floor",
                    "question": "q1",
                    "hypothesis": "h1",
                    "startpoint": str(run_dir / "inputs" / "startpoint"),
                    "metrics": {"primary": "dev_score", "direction": "max"},
                    "rules": ["zero-nist"],
                    "budget": {"seconds": 600},
                    "return_conditions": ["done"],
                    "boundaries": ["offline"],
                }],
            })
            self.assertIn("t1", ctrl.state["tasks"])

            # C2: Type C mid_submit with submission_csv=None, bundle_dir=<dir> must NOT be hijacked by dev_preds.csv
            ws1 = Path(ctrl.state["tasks"]["t1"]["workspace"])
            bundle_v2 = ws1 / "bundle_v2"
            bundle_v2.mkdir(parents=True)
            (bundle_v2 / "solve.py").write_text("print('v2')\n")
            (bundle_v2 / "kernel-metadata.json").write_text(json.dumps({
                "id": "o/s", "code_file": "solve.py", "enable_internet": False
            }))
            dev_csv = ws1 / "dev_preds.csv"
            dev_csv.write_text("id,y\n1,0.5\n")
            ctrl.state["tasks"]["t1"]["return"] = {
                "status": "completed",
                "candidate": {"path": str(dev_csv)},
                "artifacts": [str(dev_csv)],
            }
            ctrl.config["mid_submissions"] = {
                "enabled": True, "competition": "enveda", "is_kernels_only": True,
            }
            ctrl.state["mid_quota"] = {"status": "ready", "max_mid": 2, "is_kernels_only": True}
            plugin = MidPublisherPlugin()
            plugin.queue_director_mid(ctrl, {
                "task_id": "t1",
                "candidate": "t1:2",
                "submission_csv": None,
                "bundle_dir": str(bundle_v2),
            })
            staged = json.loads((run_dir / "control" / "mid-director-requests" / "t1-2.json").read_text())
            self.assertEqual(staged["submission_csv"], "")
            self.assertEqual(staged["bundle_dir"], str(bundle_v2.resolve()))

            # C5: multi-checkpoint same task_id must NOT misattribute LB score to unsubmitted checkpoint!
            f1 = run_dir / "t1_c1.csv"
            f2 = run_dir / "t1_c2.csv"
            f1.write_text("id,y\n1,0.99\n")
            f2.write_text("id,y\n1,0.52\n")
            ctrl.state["candidates"] = [
                {
                    "id": "t1:1", "task_id": "t1",
                    "return": {"status": "completed", "candidate": {"path": str(f1)}, "evaluation": {"results": {"dev_score": 0.99}}},
                },
                {
                    "id": "t1:2", "task_id": "t1",
                    "return": {"status": "completed", "candidate": {"path": str(f2)}, "evaluation": {"results": None}},
                },
            ]
            # Only t1:2 was submitted (even under a custom short slug, tied via rec::t1:2)
            ctrl.state["mid_public_scores"] = {"t1::t1-reg": 0.560, "rec::t1:2": 0.560}
            self.assertIsNone(ctrl._candidate_public_score("t1", "t1:1"))
            self.assertAlmostEqual(ctrl._candidate_public_score("t1", "t1:2"), 0.560)
            self.assertTrue(ctrl.choose_best())
            self.assertEqual(ctrl.state["selection"]["source"], str(f2))

            # I7: failed task without candidate appears in BOARD.md as dead end
            ctrl.state["tasks"]["t_fail"] = {
                "status": "failed",
                "workspace": str(run_dir / "tasks" / "t_fail" / "workspace"),
                "task": {"line_id": "line-breakthrough"},
                "return": {"status": "failed", "reason": "OOM on batch 64"},
            }
            ctrl.refresh_shared_board()
            btxt = (run_dir / "live" / "board" / "BOARD.md").read_text(encoding="utf-8")
            self.assertIn("t_fail", btxt)
            self.assertIn("OOM on batch 64", btxt)

    def test_start_evaluation_skips_seeded_t0_baseline_without_receipt(self):
        """Regression for Wave-4 crash: seeded t0-baseline has delivery_validation.valid=True
        without 'candidate'/'receipt'; start_evaluation() must skip it instead of raising KeyError."""
        import director
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, sp_dir = self._make_base_config(root)
            (sp_dir / "submission.csv").write_text("id,y\n1,0.5\n", encoding="utf-8")
            cfg["mid_submissions"] = {
                "enabled": True,
                "competition": "demo-comp",
                "t0_public_score": 0.50,
            }
            cfg["evaluation"] = {
                "metric": "dev_score",
                "mode": "max",
                "command": ["python3", "score_dev.py"],
            }
            cfg["delivery_validation"] = {
                "metric": "delivery_valid",
                "mode": "max",
                "command": ["python3", "delivery_validate.py"],
            }
            cfg["native"] = {"host_source": str(root / "fake-host")}
            run_dir = root / "run"
            with mock.patch.object(director.subprocess, "run"):
                ctrl = director.Controller(run_dir, cfg)
            self.addCleanup(ctrl.budget.close)

            # Confirm t0-baseline was seeded with delivery_validation.valid=True and no receipt/candidate
            t0_recs = [c for c in ctrl.state["candidates"] if c.get("id") == "t0-baseline"]
            self.assertEqual(len(t0_recs), 1)
            t0_dv = t0_recs[0]["return"]["delivery_validation"]
            self.assertTrue(t0_dv.get("valid"))
            self.assertNotIn("candidate", t0_dv)
            self.assertNotIn("receipt", t0_dv)

            # Also add one genuine Host-validated candidate to ensure real receipts are still forwarded
            ctrl.state["candidates"].append({
                "id": "prev:1",
                "task_id": "prev",
                "return": {
                    "status": "completed",
                    "candidate": {"path": "/tmp/prev_dev.csv", "delivery_path": "/tmp/prev_sub.csv"},
                    "delivery_validation": {
                        "valid": True,
                        "candidate": "/tmp/prev_sub.csv",
                        "receipt": "/tmp/prev_delivery_receipt.json",
                    },
                    "evaluation": {"config": {}, "results": {"dev_score": 0.7}},
                },
            })

            ws = root / "ws"
            ws.mkdir()
            cand = ws / "submission.csv"
            cand.write_text("id,y\n1,0.9\n", encoding="utf-8")
            entry = {
                "workspace": str(ws),
                "native_invocations": 1,
                "deadline_epoch": cfg["budget"]["deadline_epoch"],
            }
            result = {
                "status": "completed",
                "candidate": {"path": str(cand), "delivery_path": str(cand)},
            }

            class DummyProc:
                pid = 424242

            with mock.patch.object(director.subprocess, "Popen", return_value=DummyProc()), \
                 mock.patch('rsi_agent.director_evaluation.process_identity', return_value="dummy-id"):
                ctrl.start_evaluation("t1", entry, result)

            req_path = run_dir / "evaluations" / "t1-1" / "REQUEST.json"
            self.assertTrue(req_path.is_file())
            req = json.loads(req_path.read_text(encoding="utf-8"))
            self.assertEqual(
                req["delivery_validation"]["known_results"],
                [{"candidate": "/tmp/prev_sub.csv", "receipt": "/tmp/prev_delivery_receipt.json"}],
            )


if __name__ == "__main__":
    unittest.main()
