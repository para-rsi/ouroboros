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


if __name__ == "__main__":
    unittest.main()
