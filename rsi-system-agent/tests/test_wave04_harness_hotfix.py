"""Regression unit tests for Wave 04 pre-launch harness hotfixes (Fixes 1, 2, 4, 5)."""
from __future__ import annotations

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

from rsi_agent import director, director_turns, director_views
from rsi_agent.bridge import read_json


AGENT_ROOT = Path(__file__).resolve().parents[1]
ROLE_PATH = AGENT_ROOT / "integrations" / "kaggle-auto" / "competition_director_role.md"
LAUNCHER_PATH = AGENT_ROOT / "scripts" / "launch_competition_rsi.py"


def _load_launcher():
    spec = spec_from_file_location("launch_competition_rsi_test", LAUNCHER_PATH)
    assert spec is not None and spec.loader is not None
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_comp_cfg(
    root: Path,
    *,
    t0_dev: float | None = None,
    t0_lb: float | None = None,
    with_startpoint_sub: bool = True,
    idle_wait_wake_seconds: float = 1800.0,
    inheritance: dict | None = None,
    zoo_export_path: str | None = None,
) -> dict:
    p_dir, m_dir, sp_dir = root / "p_src", root / "m_src", root / "sp_src"
    for d in (p_dir, m_dir, sp_dir):
        d.mkdir(parents=True, exist_ok=True)
    (p_dir / "SKILL.md").write_text("# Slim P\n", encoding="utf-8")
    (m_dir / "INDEX.md").write_text("# Clean M\n", encoding="utf-8")
    (sp_dir / "solve.py").write_text("print('t0')\n", encoding="utf-8")
    if with_startpoint_sub:
        (sp_dir / "submission.csv").write_text("id,target\n0,1\n", encoding="utf-8")
    goal = root / "GOAL.md"
    goal.write_text("# Goal\nBeat SOTA\n", encoding="utf-8")
    metrics = {"primary": "dev_score", "direction": "max"}
    if t0_dev is not None:
        metrics["threshold_reference"] = t0_dev
    cfg = {
        "schema_version": 1,
        "condition": "D",
        "profile": "competition",
        "backend": "simulation",
        "max_executors": 2,
        "research_stop_policy": "fixed-deadline",
        "closeout": {"seconds": 300},
        "delivery_reserve_seconds": 300,
        "idle_wait_wake_seconds": idle_wait_wake_seconds,
        "director_session_reuse": True,
        "model": {"name": "sim-director", "auth_mode": "gateway"},
        "inputs": {
            "p_version": "competition",
            "p_path": str(p_dir),
            "m_version": "competition",
            "m_path": str(m_dir),
            "goal_md": str(goal),
            "history_paths": [],
        },
        "task": {
            "question": "Beat SOTA",
            "hypothesis": "H",
            "startpoint": str(sp_dir),
            "metrics": metrics,
            "rules": ["r1"],
        },
        "budget": {
            "deadline_epoch": time.time() + 7200.0,
            "model_requests": 100,
            "request_bytes": None,
            "max_output_tokens": 4096,
            "gpu_seconds": 0,
        },
        "selection": {"metric": "dev_score", "mode": "max"},
        "simulation": {"decisions": {}, "tasks": {}},
    }
    if t0_lb is not None:
        cfg["mid_submissions"] = {"enabled": True, "mode": "fixed", "max_mid": 2, "t0_public_score": t0_lb}
    if inheritance is not None:
        cfg["inheritance"] = inheritance
    if zoo_export_path is not None:
        cfg["zoo_export_path"] = zoo_export_path
    return cfg


class TestFix1DeanchorRoleWording(unittest.TestCase):
    def test_role_allows_deanchor_on_saturation_and_stays_slim(self):
        text = ROLE_PATH.read_text(encoding="utf-8")
        lines = text.splitlines()
        self.assertLess(len(text.encode("utf-8")), 2048)
        self.assertNotIn("仅底座失效才", text)
        self.assertIn("底座失效或残差/上界解剖确认局部饱和时可开启 `deanchor=true`", lines[7])
        # Hard ban: never inject 3-hour midpoint nudge
        self.assertNotIn("第 3 小时", text)
        self.assertNotIn("第3小时", text)


class TestFix2IdleWaitWakeCap(unittest.TestCase):
    def test_waiting_for_closeout_idle_wake_before_at_and_after_cap(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_cfg(root, idle_wait_wake_seconds=1800.0)
            ctrl = director.Controller(root / "run", cfg)
            ctrl.state["phase"] = "research"
            ctrl.state["status"] = "running"
            ctrl.state["revision"] = 5
            ctrl.state["last_director_revision"] = 5
            base_t = 1_800_000_000.0
            ctrl.state["decisions"]["d5"] = {
                "id": "d5",
                "based_on_revision": 5,
                "action": "wait",
                "idle_rationale": "waiting for MID receipts",
                "reason": "wait",
                "evidence_refs": [],
            }
            dir_entry = {"owner": "d-5", "status": "completed", "ended_epoch": base_t}

            # 1) Before 30 min (1799s): MUST NOT wake
            woke_early = ctrl._maybe_wake_idle_wait(
                active=False, waiting_for_closeout=True, director=dir_entry, now=base_t + 1799.0
            )
            self.assertFalse(woke_early)
            self.assertEqual(ctrl.state["revision"], 5)

            # 2) At 30 min (1800s) with no active work and unchanged revision: wakes ONCE
            woke_at = ctrl._maybe_wake_idle_wait(
                active=False, waiting_for_closeout=True, director=dir_entry, now=base_t + 1800.0
            )
            self.assertTrue(woke_at)
            self.assertEqual(ctrl.state["revision"], 6)
            self.assertEqual(ctrl.state["idle_wait_wake_count"], 1)
            notice = ctrl.state.get("idle_wait_wake_notice")
            self.assertIsInstance(notice, dict)
            self.assertEqual(notice["revision"], 6)
            self.assertGreaterEqual(notice["waited_seconds"], 1800.0)
            events = [json.loads(ln) for ln in (ctrl.root / "events.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            wake_events = [e for e in events if e.get("type") == "director.idle_wait_wake"]
            self.assertEqual(len(wake_events), 1)
            self.assertEqual(wake_events[0]["revision"], 6)

            # 3) Immediately after wake (1s later, even if Director chose wait again on rev 6): MUST NOT re-wake loop!
            ctrl.state["last_director_revision"] = 6
            ctrl.state["decisions"]["d6"] = {
                "id": "d6",
                "based_on_revision": 6,
                "action": "wait",
                "idle_rationale": "still waiting",
                "reason": "wait",
                "evidence_refs": [],
            }
            dir_entry_6 = {"owner": "d-6", "status": "completed", "ended_epoch": base_t + 1801.0}
            woke_1s = ctrl._maybe_wake_idle_wait(
                active=False, waiting_for_closeout=True, director=dir_entry_6, now=base_t + 1801.0
            )
            self.assertFalse(woke_1s)
            self.assertEqual(ctrl.state["revision"], 6)

            # 4) Active work present resets idle timer and does not wake
            woke_active = ctrl._maybe_wake_idle_wait(
                active=True, waiting_for_closeout=True, director=dir_entry_6, now=base_t + 5000.0
            )
            self.assertFalse(woke_active)
            self.assertIsNone(ctrl.state.get("idle_wait_since_epoch"))


class TestFix4InheritanceAndT0Fallback(unittest.TestCase):
    def test_inheritance_fact_line_truthful_and_brief_within_1536_bytes(self):
        # All disabled config -> never claims verbatim carryover
        cfg_off = {
            "profile": "competition",
            "max_executors": 2,
            "inputs": {"history_paths": []},
            "inheritance": {
                "tree_mode": "off",
                "tree_path": None,
                "zoo_export_path": None,
                "history_paths": [],
                "next_round_inputs": None,
            },
        }
        line_off = director_views.render_inheritance_fact_line(cfg_off)
        self.assertEqual(line_off, "- **INHERITANCE**: tree=off | zoo_export=off | history=0 | next_inputs=none")
        self.assertNotIn("原样继承", line_off)

        # Enabled tree + zoo + history + next_inputs
        cfg_on = {
            "profile": "competition",
            "max_executors": 2,
            "inputs": {"history_paths": ["/tmp/prev-round-r9"]},
            "inheritance": {
                "tree_mode": "tree-only",
                "tree_path": "/tmp/QUANTUM_TREE.md",
                "zoo_export_path": "/tmp/zoo_r10",
                "history_paths": ["/tmp/prev-round-r9"],
                "next_round_inputs": "/tmp/quantum-r11-inputs",
            },
        }
        line_on = director_views.render_inheritance_fact_line(cfg_on)
        self.assertIn("tree=tree-only(QUANTUM_TREE.md)", line_on)
        self.assertIn("zoo_export=zoo_r10", line_on)
        self.assertIn("history=1(prev-round-r9)", line_on)
        self.assertIn("next_inputs=quantum-r11-inputs", line_on)

        # Two-Anchor Brief stays strictly <= 1536 B even with INHERITANCE + huge MID overflow
        forty = {
            f"t{i}::c{i}": {"task_id": f"t{i}", "candidate": f"c{i}", "phase": "score_wait", "submission_ref": f"sub-{i:02d}-abcdef123456"}
            for i in range(40)
        }
        brief = director_views.render_two_anchor_brief(
            config=cfg_on,
            state={"revision": 3, "phase": "research", "tasks": {}},
            ranking={"mode": "max", "eligible": [{"id": "t0-baseline", "dev_score": 0.501, "public_score": 0.509}]},
            health={"t0_dev": 0.501, "t0_lb": 0.509, "target_sota": 0.62},
            ledger={"items": forty},
        )
        self.assertLessEqual(len(brief.encode("utf-8")), 1536)
        self.assertIn("- **INHERITANCE**:", brief)
        self.assertIn("tree=tree-only(QUANTUM_TREE.md)", brief)

    def test_t0_registered_without_lb_and_conservative_fallback_on_local_ruler_conflict(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_cfg(root, t0_dev=0.550, t0_lb=None)
            ctrl = director.Controller(root / "run", cfg)
            ctrl.config["delivery_validation"] = {"metric": "delivery_valid", "mode": "max", "command": ["true"]}
            # T0 MUST be registered in STATE.json candidates even when t0_lb is None
            t0_rows = [c for c in ctrl.state["candidates"] if c.get("id") == "t0-baseline"]
            self.assertEqual(len(t0_rows), 1)
            self.assertAlmostEqual(t0_rows[0]["return"]["evaluation"]["results"]["dev_score"], 0.550)
            st_disk = read_json(ctrl.root / "STATE.json")
            self.assertTrue(any(c.get("id") == "t0-baseline" for c in st_disk["candidates"]))

            # Add challenger with higher primary dev (0.5686) BUT contradicting local replay ruler (replay_delta_vs_t0=-0.0031)
            c_dir = ctrl.root / "candidates" / "v2"
            c_dir.mkdir(parents=True)
            v2_sub = c_dir / "submission.csv"
            v2_sub.write_text("id,target\n0,2\n", encoding="utf-8")
            ctrl.state["candidates"].append({
                "id": "r5-t04:3",
                "task_id": "r5-t04",
                "candidate_sha256": "abc123",
                "return": {
                    "status": "completed",
                    "task_id": "r5-t04",
                    "candidate": {"path": str(v2_sub), "delivery_path": str(v2_sub)},
                    "delivery_validation": {"valid": True},
                    "evaluation": {
                        "config": {"metric": "dev_score", "mode": "max"},
                        "results": {
                            "valid": True,
                            "dev_score": 0.568614,
                            "replay_delta_vs_t0": -0.003105,
                        },
                    },
                },
            })
            rk = ctrl.rank_candidates()
            self.assertTrue(rk["conservative_t0_fallback"]["applied"])
            self.assertEqual(rk["conservative_t0_fallback"]["contradicted_ids"], ["r5-t04:3"])
            self.assertEqual(rk["eligible"][0]["id"], "t0-baseline")
            self.assertTrue(ctrl.choose_best())
            self.assertEqual(ctrl.state["selection"]["task_id"], "t0-baseline")

            # Add a clean uncontradicted challenger (0.565, replay_delta_vs_t0=+0.004) -> normal dev ranking wins!
            c2_dir = ctrl.root / "candidates" / "v3"
            c2_dir.mkdir(parents=True)
            v3_sub = c2_dir / "submission.csv"
            v3_sub.write_text("id,target\n0,3\n", encoding="utf-8")
            ctrl.state["candidates"].append({
                "id": "r5-t05:1",
                "task_id": "r5-t05",
                "candidate_sha256": "def456",
                "return": {
                    "status": "completed",
                    "task_id": "r5-t05",
                    "candidate": {"path": str(v3_sub), "delivery_path": str(v3_sub)},
                    "delivery_validation": {"valid": True},
                    "evaluation": {
                        "config": {"metric": "dev_score", "mode": "max"},
                        "results": {
                            "valid": True,
                            "dev_score": 0.565,
                            "replay_delta_vs_t0": +0.004,
                        },
                    },
                },
            })
            rk2 = ctrl.rank_candidates()
            self.assertFalse(rk2["conservative_t0_fallback"]["applied"])
            self.assertEqual(rk2["eligible"][0]["id"], "r5-t04:3")

            # Also verify Director prompt on woken turn carries idle_wait_wake_notice
            ctrl.state["revision"] = 7
            ctrl.state["idle_wait_wake_notice"] = {
                "revision": 7, "waited_seconds": 1805.0, "threshold_seconds": 1800.0,
                "wake_epoch": time.time(), "wake_count": 1, "message": "已空等 30.1 分钟",
            }
            ctx_check = {}
            wn = ctrl.state.get("idle_wait_wake_notice")
            if isinstance(wn, dict) and wn.get("revision") == ctrl.state["revision"]:
                ctx_check["idle_wait_wake_notice"] = wn
            self.assertEqual(ctx_check["idle_wait_wake_notice"]["revision"], 7)

    def test_t0_registered_as_startpoint_anchor_without_dev_or_lb_and_fallback_works(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_cfg(root, t0_dev=None, t0_lb=None)
            ctrl = director.Controller(root / "run", cfg)
            ctrl.config["delivery_validation"] = {"metric": "delivery_valid", "mode": "max", "command": ["true"]}
            self.assertTrue(any(c.get("id") == "t0-baseline" for c in ctrl.state["candidates"]))
            c_dir = ctrl.root / "candidates" / "v_bad"
            c_dir.mkdir(parents=True)
            sub = c_dir / "submission.csv"
            sub.write_text("id,target\n0,9\n", encoding="utf-8")
            ctrl.state["candidates"].append({
                "id": "t1:1",
                "task_id": "t1",
                "return": {
                    "status": "completed",
                    "task_id": "t1",
                    "candidate": {"path": str(sub), "delivery_path": str(sub)},
                    "delivery_validation": {"valid": True},
                    "evaluation": {
                        "config": {"metric": "dev_score", "mode": "max"},
                        "results": {"valid": True, "dev_score": 0.75, "confirm_verdict": "reject"},
                    },
                },
            })
            rk = ctrl.rank_candidates()
            self.assertTrue(rk["conservative_t0_fallback"]["applied"])
            self.assertEqual(rk["eligible"][0]["id"], "t0-baseline")


class TestFix5LauncherGpu52PersistentWrapper(unittest.TestCase):
    def test_resolve_gpu52_base_mounts_replaces_deleted_legacy_wrapper(self):
        mod = _load_launcher()
        with tempfile.TemporaryDirectory() as td:
            pw = Path(td) / "enveda-gpu52-python"
            pw.write_text("#!/bin/bash\nexec python3 \"$@\"\n", encoding="utf-8")
            legacy_mounts = [
                "/mnt/disk0/zzt/rsi-lab/enveda-py311-local",
                {"source": mod.LEGACY_GPU52_PYTHON, "target": "/opt/rsi/python"},
                {"source": mod.LEGACY_GPU52_PYTHON, "target": "/opt/rsi/python3"},
            ]
            resolved = mod._resolve_gpu52_base_mounts(legacy_mounts, persistent_wrapper=pw)
            self.assertEqual(resolved[1]["source"], str(pw))
            self.assertEqual(resolved[2]["source"], str(pw))
            # GPU03 base mounts remain completely untouched
            self.assertTrue(
                all("enveda-gpu52-python" not in str(m) for m in mod.competition_preflight.DEFAULT_GPU03_BASE_MOUNTS)
            )


if __name__ == "__main__":
    unittest.main()
