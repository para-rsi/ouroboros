"""Unit tests for dual-source discovery and competition grouping."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from board.discovery import discover_disk_runs, discover_runs, discover_systemd_runs
from board.grouping import group_runs_by_competition


def _touch_json(path: str, data: object) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh)


class DiscoveryAndGroupingTests(unittest.TestCase):
    def test_disk_discovery_filters_excluded_dirs_and_respects_depth(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Valid run at depth 2: rsi-sprint/climx_r3/run
            valid_run = os.path.join(tmp, "rsi-sprint", "climx_r3", "run")
            _touch_json(os.path.join(valid_run, "STATE.json"), {"status": "completed"})
            _touch_json(os.path.join(valid_run, "CONFIG.json"), {})

            # Excluded noise dir: rsi-sprint/climx_r3/workspaces/fake/run
            noise_run = os.path.join(tmp, "rsi-sprint", "climx_r3", "workspaces", "fake", "run")
            _touch_json(os.path.join(noise_run, "STATE.json"), {"status": "running"})
            _touch_json(os.path.join(noise_run, "CONFIG.json"), {})

            # Non-rsi top-level dir must be ignored
            other_run = os.path.join(tmp, "asr-experiments", "exp1", "run")
            _touch_json(os.path.join(other_run, "STATE.json"), {"status": "running"})
            _touch_json(os.path.join(other_run, "CONFIG.json"), {})

            found = discover_disk_runs([tmp], max_depth=3)
            self.assertEqual(found, [os.path.realpath(valid_run)])

    def test_systemd_discovery_filters_3lc_and_merges_by_realpath(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = os.path.join(tmp, "rsi-sprint", "ob_r4_u007")
            run_dir = os.path.join(exp_dir, "run")
            _touch_json(os.path.join(run_dir, "STATE.json"), {"status": "running"})
            _touch_json(os.path.join(run_dir, "CONFIG.json"), {})

            def fake_runner(cmd, _timeout):
                if "list-units" in cmd:
                    return (
                        0,
                        "\n".join(
                            [
                                "rsi-ob-r4.service loaded active running OB R4",
                                "rsi-3lc-temp.service loaded active running Temp 3LC",
                                "rsi-experiment-board.service loaded active running Board",
                            ]
                        ),
                        "",
                    )
                if "show" in cmd:
                    return (
                        0,
                        "\n".join(
                            [
                                "Id=rsi-ob-r4.service",
                                "Description=OB R4",
                                "ActiveState=active",
                                "SubState=running",
                                "MainPID=4242",
                                f"WorkingDirectory={exp_dir}",
                                "ExecStart=/usr/bin/python3 director.py",
                                "ActiveEnterTimestamp=Tue 2026-11-24 12:00:00 CST",
                                "InactiveEnterTimestamp=",
                            ]
                        ),
                        "",
                    )
                return 1, "", "unexpected"

            sd_units = discover_systemd_runs(runner=fake_runner)
            self.assertEqual(len(sd_units), 1)
            self.assertEqual(sd_units[0].unit_name, "rsi-ob-r4.service")

            disk_runs = discover_disk_runs([tmp])
            merged = discover_runs([tmp], systemd_units=sd_units, disk_run_dirs=disk_runs)
            self.assertEqual(len(merged), 1)
            self.assertEqual(merged[0].run_id, "rsi-sprint--ob_r4_u007")
            self.assertIsNotNone(merged[0].systemd)
            self.assertEqual(merged[0].systemd.main_pid, 4242)

    def test_grouping_orders_rounds_and_prioritizes_active_competitions(self) -> None:
        runs = [
            {
                "run_id": "b1--ob_r2",
                "name": "ob_r2",
                "batch": "b1",
                "competition": "obscura",
                "metric_name": "pinball",
                "metric_mode": "min",
                "effective_status": "completed",
                "started_epoch": 200.0,
                "last_activity_epoch": 300.0,
                "best_local_score": 1.10,
                "best_deliverable_score": 1.10,
                "best_public_score": 1.08,
            },
            {
                "run_id": "b1--ob_v1",
                "name": "ob_v1",
                "batch": "b1",
                "competition": "obscura",
                "metric_name": "pinball",
                "metric_mode": "min",
                "effective_status": "completed",
                "started_epoch": 100.0,
                "last_activity_epoch": 150.0,
                "best_local_score": 1.20,
                "best_deliverable_score": 1.20,
                "best_public_score": None,
            },
            {
                "run_id": "b2--climx_r3",
                "name": "climx_r3",
                "batch": "b2",
                "competition": "climx-main-track",
                "metric_name": "heldout_rnnse",
                "metric_mode": "max",
                "effective_status": "running",
                "started_epoch": 180.0,
                "last_activity_epoch": 250.0,
                "best_local_score": 0.11,
                "best_deliverable_score": 0.11,
                "best_public_score": None,
            },
        ]
        groups = group_runs_by_competition(runs)
        self.assertEqual([g["competition"] for g in groups], ["climx-main-track", "obscura"])
        obscura = groups[1]
        self.assertEqual([r["name"] for r in obscura["runs"]], ["ob_v1", "ob_r2"])
        self.assertEqual(obscura["best_local"]["score"], 1.10)
        self.assertEqual(obscura["best_public"]["score"], 1.08)


if __name__ == "__main__":
    unittest.main()
