"""Regression test for MidPublisherPlugin.ensure_quota timeout resilience (#3 hardening)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "integrations" / "kaggle-auto") not in sys.path:
    sys.path.insert(0, str(ROOT / "integrations" / "kaggle-auto"))

from plugins import mid_publisher as mp
from plugins.mid_publisher import MidPublisherPlugin


class MidQuotaTimeoutResilienceTests(unittest.TestCase):
    def test_ensure_quota_timeout_degrades_gracefully_and_recovers_on_poll(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            run_dir = tmp_path / "run"
            (run_dir / "control").mkdir(parents=True)
            (run_dir / "live").mkdir(parents=True)
            host_dir = tmp_path / "host"
            host_dir.mkdir()
            (host_dir / "rsi-host").write_text("#!/usr/bin/env python3\n", encoding="utf-8")

            events = []
            saved = []

            class StubController:
                def __init__(self):
                    self.root = run_dir
                    self.config = {
                        "mid_submissions": {
                            "enabled": True,
                            "mode": "dynamic",
                            "competition": "squares-in-squares",
                            "quota_retry_seconds": 0.01,
                        },
                        "native": {"host_source": str(host_dir), "host_python": sys.executable},
                        "mcp": {},
                        "budget": {"deadline_epoch": time.time() + 3600},
                    }
                    self.state = {"revision": 0, "tasks": {}}

                def event(self, name, payload):
                    events.append((name, payload))

                def save(self):
                    saved.append(self.state.get("revision"))

            ctrl = StubController()
            plugin = MidPublisherPlugin()

            # 1. Startup timeout must NOT crash Controller.__init__; records retryable quota_unavailable
            with patch.object(mp.subprocess, "run", side_effect=subprocess.TimeoutExpired(["rsi-host"], 60)):
                q1 = plugin.ensure_quota(ctrl)

            self.assertEqual(q1["status"], "quota_unavailable")
            self.assertEqual(q1["source"], "live_kaggle_api_error")
            self.assertEqual(q1["max_mid"], 0)
            self.assertIn("timed out", q1["error"])
            self.assertTrue((run_dir / "control" / "MID_QUOTA.json").is_file())
            self.assertEqual(ctrl.state["mid_quota"]["status"], "quota_unavailable")

            # 2. Once proxy recovers, poll() retries after quota_retry_seconds and enables MID cleanly
            time.sleep(0.02)

            def _ok_quota(argv, **_kwargs):
                out_idx = argv.index("--output") + 1
                Path(argv[out_idx]).write_text(json.dumps({
                    "status": "ready",
                    "competition": "squares-in-squares",
                    "max_mid": 5,
                    "source": "live_kaggle_account_pool",
                }), encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.object(mp.subprocess, "run", side_effect=_ok_quota):
                plugin.poll(ctrl)

            self.assertEqual(ctrl.state["mid_quota"]["status"], "ready")
            self.assertEqual(ctrl.state["mid_quota"]["max_mid"], 5)
            self.assertEqual(ctrl.state["revision"], 1)

    def test_ensure_quota_pool_error_is_retryable_on_poll(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            run_dir = tmp_path / "run"
            (run_dir / "control").mkdir(parents=True)
            (run_dir / "live").mkdir(parents=True)
            host_dir = tmp_path / "host"
            host_dir.mkdir()
            (host_dir / "rsi-host").write_text("#!/usr/bin/env python3\n", encoding="utf-8")

            class StubController:
                def __init__(self):
                    self.root = run_dir
                    self.config = {
                        "mid_submissions": {
                            "enabled": True,
                            "mode": "dynamic",
                            "competition": "obscura-demo",
                            "quota_retry_seconds": 0.01,
                        },
                        "native": {"host_source": str(host_dir), "host_python": sys.executable},
                        "mcp": {},
                        "budget": {"deadline_epoch": time.time() + 3600},
                    }
                    self.state = {
                        "revision": 0,
                        "tasks": {},
                        "mid_quota": {
                            "status": "quota_unavailable",
                            "source": "live_kaggle_account_pool_error",
                            "max_mid": 0,
                            "checked_epoch": time.time() - 5.0,
                        },
                    }

                def event(self, _name, _payload):
                    pass

                def save(self):
                    pass

            ctrl = StubController()
            plugin = MidPublisherPlugin()

            def _ok_quota(argv, **_kwargs):
                out_idx = argv.index("--output") + 1
                Path(argv[out_idx]).write_text(json.dumps({
                    "status": "ready",
                    "competition": "obscura-demo",
                    "max_mid": 8,
                    "source": "live_kaggle_account_pool",
                }), encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.object(mp.subprocess, "run", side_effect=_ok_quota):
                plugin.poll(ctrl)

            self.assertEqual(ctrl.state["mid_quota"]["status"], "ready")
            self.assertEqual(ctrl.state["mid_quota"]["max_mid"], 8)
            self.assertEqual(ctrl.state["revision"], 1)


if __name__ == "__main__":
    unittest.main()
