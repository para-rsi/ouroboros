"""Regression unit tests for Wave 04 pre-launch harness hotfixes (Codex Step 3 aligned)."""
from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import tempfile
import time
import unittest

from rsi_agent import director, director_views
from rsi_agent.bridge import read_json, write_json
from rsi_agent.plugins.deanchor_inspirations import DeanchorInspirationsPlugin
from rsi_agent.plugins.mid_publisher import MidPublisherPlugin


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
    inheritance: dict | None = None,
    zoo_export_path: str | None = None,
    deanchor_startpoint: Path | None = None,
    readonly_paths: list | None = None,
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
    inputs = {
        "p_version": "competition",
        "p_path": str(p_dir),
        "m_version": "competition",
        "m_path": str(m_dir),
        "goal_md": str(goal),
        "history_paths": [],
    }
    if deanchor_startpoint is not None:
        inputs["deanchor_startpoint"] = str(deanchor_startpoint)
    cfg = {
        "schema_version": 1,
        "condition": "D",
        "profile": "competition",
        "backend": "simulation",
        "allow_readonly_symlinks": True,
        "max_executors": 2,
        "research_stop_policy": "fixed-deadline",
        "closeout": {"seconds": 300},
        "delivery_reserve_seconds": 300,
        "director_session_reuse": True,
        "model": {"name": "sim-director", "auth_mode": "gateway"},
        "inputs": inputs,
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
    if readonly_paths is not None:
        cfg["native"] = {"readonly_paths": list(readonly_paths)}
    return cfg


class TestFix1DeanchorRoleWording(unittest.TestCase):
    def test_role_exact_wording_slim_and_no_3h_nudge(self):
        text = ROLE_PATH.read_text(encoding="utf-8")
        lines = text.splitlines()
        self.assertLess(len(text.encode("utf-8")), 2048)
        self.assertNotIn("仅底座失效才", text)
        self.assertIn("有证据支持底座失效或局部饱和时，可考虑 `deanchor=true`（由 Director 自主决定）", lines[7])
        self.assertNotIn("第 3 小时", text)
        self.assertNotIn("第3小时", text)


class TestFix2StalledTimeoutWakeAndPassiveIdleObservation(unittest.TestCase):
    def test_mid_stalled_timeout_bumps_revision_and_idle_wait_only_observes_without_blind_wake(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_cfg(root, t0_lb=0.509)
            ctrl = director.Controller(root / "run", cfg)
            ctrl.state["phase"] = "research"
            ctrl.state["status"] = "running"
            ctrl.state["revision"] = 13
            ctrl.state["last_director_revision"] = 13
            ctrl.state["mid_quota"] = {"status": "ready", "max_mid": 4}
            base_t = 1_800_000_000.0
            dir_entry = {"owner": "d-13", "status": "completed", "ended_epoch": base_t}

            # 1) Entering idle wait records start time without blind wake even after 30+ min
            ctrl._observe_idle_wait(active=False, waiting_for_closeout=True, director=dir_entry, now=base_t + 10.0)
            self.assertEqual(ctrl.state["revision"], 13)
            self.assertEqual(ctrl.state["idle_wait_since_epoch"], base_t)
            ctrl._observe_idle_wait(active=False, waiting_for_closeout=True, director=dir_entry, now=base_t + 2400.0)
            self.assertEqual(ctrl.state["revision"], 13)  # NO blind wake!

            # 2) MID_LEDGER stalled_timeout arrives -> MidPublisherPlugin emits mid.feedback & bumps revision!
            (ctrl.root / "control").mkdir(parents=True, exist_ok=True)
            write_json(ctrl.root / "control" / "MID_LEDGER.json", {
                "items": {
                    "r5-t04::v1": {
                        "task_id": "r5-t04",
                        "candidate": "v1",
                        "phase": "stalled_timeout",
                        "submission_ref": "59270999",
                        "error": "score_wait exceeded 5400s without completion (submission_ref=59270999)",
                    }
                }
            })
            plugin = MidPublisherPlugin()
            plugin.poll(ctrl)
            self.assertEqual(ctrl.state["revision"], 14)
            self.assertEqual(ctrl.state["mid_seen_terminal"]["r5-t04::v1"]["phase"], "stalled_timeout")

            # 3) Next tick observes exit from idle wait via revision_changed -> logs bounded idle_wait_observed once
            ctrl._observe_idle_wait(active=False, waiting_for_closeout=False, director=dir_entry, now=base_t + 3900.0)
            self.assertIsNone(ctrl.state.get("idle_wait_since_epoch"))
            events = [json.loads(ln) for ln in (ctrl.root / "events.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            obs_ev = [e for e in events if e.get("type") == "director.idle_wait_observed"]
            mid_ev = [e for e in events if e.get("type") == "mid.feedback"]
            self.assertEqual(len(mid_ev), 1)
            self.assertEqual(len(obs_ev), 1)
            self.assertEqual(obs_ev[0]["exit_reason"], "revision_changed")
            self.assertAlmostEqual(obs_ev[0]["waited_seconds"], 3900.0)


class TestFix3DeanchorReadOnlyAudit(unittest.TestCase):
    def test_deanchor_keeps_eval_and_data_mounts_for_quantum_and_ntl_and_hides_anchors(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Simulate Quantum R10 + NTL R4 anchor vs required non-anchor readonly mounts
            anchor_dir = root / "anchor_old_baseline"
            eval_dir = root / "common_eval_tools"
            data_dir = root / "ntl_open_data_official"
            docs_dir = root / "docs"
            for d in (anchor_dir, eval_dir, data_dir, docs_dir):
                d.mkdir(parents=True)
            (eval_dir / "score_dev.py").write_text("print('eval')\n", encoding="utf-8")
            (eval_dir / "run_ntl_confirm.py").write_text("print('confirm')\n", encoding="utf-8")
            (data_dir / "train.parquet").write_text("data", encoding="utf-8")

            ro_cfg = [
                {"source": str(anchor_dir), "target": str(anchor_dir), "anchor": True},
                str(eval_dir),
                str(data_dir),
                str(docs_dir),
            ]
            cfg = _make_comp_cfg(root, readonly_paths=ro_cfg)
            ctrl = director.Controller(root / "run", cfg)

            # Auto-generated cold-start deanchor_startpoint exists
            cold_sp = ctrl.root / "inputs" / "deanchor_startpoint"
            self.assertTrue((cold_sp / "COLD_START.md").is_file())

            # Simulate on_start_turn for deanchor=true Executor
            ws = ctrl.root / "tasks" / "t_deanchor" / "workspace"
            ws.mkdir(parents=True)
            spec = {
                "native": {"readonly_paths": list(ro_cfg)},
                "readonly": [str(ctrl.root / "inputs"), str(ctrl.root / "inputs" / "startpoint")],
            }
            plugin = DeanchorInspirationsPlugin()
            plugin.on_start_turn(ctrl, "t_deanchor", "executor", ws, {"deanchor": True, "inspiration_ids": []}, spec)

            # Anchor path & inputs/startpoint MUST be hidden
            self.assertNotIn(str(anchor_dir), [x["source"] if isinstance(x, dict) else x for x in spec["native"]["readonly_paths"]])
            self.assertNotIn(str(ctrl.root / "inputs"), spec["readonly"])
            self.assertNotIn(str(ctrl.root / "inputs" / "startpoint"), spec["readonly"])
            # Cold-start dir, GOAL, eval tools, and data MUST remain readable
            self.assertIn(str(cold_sp), spec["readonly"])
            self.assertIn(str(ctrl.root / "inputs" / "GOAL.md"), spec["readonly"])
            self.assertIn(str(eval_dir), spec["native"]["readonly_paths"])
            self.assertIn(str(data_dir), spec["native"]["readonly_paths"])
            self.assertIn(str(docs_dir), spec["native"]["readonly_paths"])

    def test_deanchor_custom_startpoint_respects_allow_readonly_symlinks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ext_data = root / "ext_readonly.txt"
            ext_data.write_text("ok\n", encoding="utf-8")
            custom_cold = root / "custom_cold"
            custom_cold.mkdir()
            (custom_cold / "README.md").write_text("# Cold\n", encoding="utf-8")
            (custom_cold / "data_link.txt").symlink_to(ext_data)
            cfg = _make_comp_cfg(root, deanchor_startpoint=custom_cold)
            ctrl = director.Controller(root / "run", cfg)
            self.assertTrue((ctrl.root / "inputs" / "deanchor_startpoint" / "data_link.txt").exists())


class TestFix4InheritanceAndT0Fallback(unittest.TestCase):
    def test_inheritance_fact_line_truthful_and_brief_within_1536_bytes(self):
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

        cfg_mounted_no_u = {
            "profile": "competition",
            "max_executors": 2,
            "inputs": {"history_paths": ["/tmp/prev-round-r9"]},
            "inheritance": {
                "tree_mode": "off",
                "tree_path": "/tmp/NTL_TREE.md",
                "zoo_export_path": None,
                "history_paths": [],
                "next_round_inputs": None,
            },
        }
        line_no_u = director_views.render_inheritance_fact_line(cfg_mounted_no_u)
        self.assertIn("tree=mounted(NTL_TREE.md,no-U)", line_no_u)
        self.assertIn("history=1(prev-round-r9)", line_no_u)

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
            t0_rows = [c for c in ctrl.state["candidates"] if c.get("id") == "t0-baseline"]
            self.assertEqual(len(t0_rows), 1)
            self.assertAlmostEqual(t0_rows[0]["return"]["evaluation"]["results"]["dev_score"], 0.550)
            st_disk = read_json(ctrl.root / "STATE.json")
            self.assertTrue(any(c.get("id") == "t0-baseline" for c in st_disk["candidates"]))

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
            audit = director.director_ranking.selection_audit(rk)
            self.assertEqual(audit["conservative_t0_fallback"], rk["conservative_t0_fallback"])

            # Verify promote_saved_selection() CANNOT bypass conservative fallback with stale contradicted checkpoint
            ctrl.state["saved_selection"] = {
                "task_id": "r5-t04",
                "candidate_id": "r5-t04:3",
                "source": str(v2_sub),
                "path": str(v2_sub),
                "dev_score": 0.568614,
            }
            self.assertTrue(ctrl.promote_saved_selection(allow_stopped=True))
            self.assertEqual(ctrl.state["selection"]["task_id"], "t0-baseline")
            self.assertTrue(ctrl.state["selection_audit"]["conservative_t0_fallback"]["applied"])

            # Reset status/selection to verify explicit finish in closeout also CANNOT bypass
            ctrl.state["status"] = "running"
            ctrl.state["phase"] = "closeout"
            ctrl.state.pop("selection", None)
            ctrl.state["revision"] = 5
            ctrl.apply_decision({
                "id": "dec-closeout-fin",
                "action": "finish",
                "reason": "attempt contradicted leader",
                "evidence_refs": ["r5-t04:3"],
                "based_on_revision": 5,
                "candidate": {"task_id": "r5-t04:3", "path": str(v2_sub)},
            })
            self.assertEqual(ctrl.state["selection"]["task_id"], "t0-baseline")

            # Add an uncontradicted runner-up beating T0 -> MUST select runner-up (NOT contradicted leader, NOT T0)
            ctrl.state["status"] = "running"
            ctrl.state.pop("selection", None)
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
            self.assertEqual(rk2["conservative_t0_fallback"]["contradicted_ids"], ["r5-t04:3"])
            self.assertEqual(rk2["eligible"][0]["id"], "r5-t05:1")
            # Stale saved_selection pointing to contradicted r5-t04:3 must promote uncontradicted runner-up r5-t05:1
            ctrl.state["saved_selection"] = {
                "task_id": "r5-t04",
                "candidate_id": "r5-t04:3",
                "source": str(v2_sub),
                "path": str(v2_sub),
                "dev_score": 0.568614,
            }
            self.assertTrue(ctrl.promote_saved_selection(allow_stopped=True))
            self.assertEqual(ctrl.state["selection"]["task_id"], "r5-t05")

    def test_real_ntl_and_quantum_host_evidence_and_no_blanket_warn_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_comp_cfg(root, t0_dev=0.6908, t0_lb=None)
            ctrl = director.Controller(root / "run", cfg)
            ctrl.config["delivery_validation"] = {"metric": "delivery_valid", "mode": "max", "command": ["true"]}

            # 1) Benign NTL WARN (minor single-seed wobble, positive sparse delta, low bijection gap) MUST NOT trigger fallback
            c_benign = ctrl.root / "candidates" / "ntl_benign"
            c_benign.mkdir(parents=True)
            f_benign = c_benign / "submission.csv"
            f_benign.write_text("id,target\n0,1\n", encoding="utf-8")
            ctrl.state["candidates"].append({
                "id": "ntl-benign:1",
                "task_id": "ntl-benign",
                "candidate_sha256": "111",
                "return": {
                    "status": "completed",
                    "task_id": "ntl-benign",
                    "candidate": {"path": str(f_benign), "delivery_path": str(f_benign)},
                    "delivery_validation": {"valid": True},
                    "evaluation": {
                        "config": {"metric": "dev_score", "mode": "max"},
                        "results": {
                            "ok": True,
                            "dev_score": 0.6980,
                            "advisory_verdict": "WARN",
                            "advisory_reasons": ["worst_seed_drop (min_sp=-0.0052, min_mx=+0.0010)"],
                            "regimes": {"full_minus_sparse_gap": 0.011, "excess_bijection_inflation": 0.004},
                            "deltas_vs_anchor": {"sparse_k1_4": +0.0072, "mixed_753053": +0.0050, "singleton_k1": +0.0030},
                        },
                    },
                },
            })
            rk_benign = ctrl.rank_candidates()
            self.assertFalse(rk_benign["conservative_t0_fallback"]["applied"])
            self.assertEqual(rk_benign["eligible"][0]["id"], "ntl-benign:1")

            # 2) Structural bijection inflation + independent confirm ledger regression MUST contradict
            c_bad = ctrl.root / "candidates" / "ntl_bijection"
            c_bad.mkdir(parents=True)
            f_bad = c_bad / "submission.csv"
            f_bad.write_text("id,target\n0,2\n", encoding="utf-8")
            ctrl.state["candidates"].append({
                "id": "ntl-bijection:1",
                "task_id": "ntl-bijection",
                "candidate_sha256": "222",
                "return": {
                    "status": "completed",
                    "task_id": "ntl-bijection",
                    "candidate": {"path": str(f_bad), "delivery_path": str(f_bad)},
                    "delivery_validation": {"valid": True},
                    "evaluation": {
                        "config": {"metric": "dev_score", "mode": "max"},
                        "results": {
                            "ok": True,
                            "dev_score": 0.7150,
                            "candidate_bundle_sha256": "deadbeef1234",
                            "advisory_verdict": "WARN",
                            "advisory_reasons": ["bijection_inflation_collapse (Full-Sparse=+0.0410, excess=+0.0320)"],
                            "regimes": {"full_minus_sparse_gap": 0.041, "excess_bijection_inflation": 0.032},
                            "deltas_vs_anchor": {"sparse_k1_4": -0.005, "mixed_753053": -0.004},
                        },
                    },
                },
            })
            rk_both = ctrl.rank_candidates()
            self.assertEqual(rk_both["eligible"][0]["id"], "ntl-benign:1")
            self.assertIn("ntl-bijection:1", rk_both["conservative_t0_fallback"]["contradicted_ids"])

            # 3) Independent Fold-4 confirm ledger regression contradicts ntl-benign too -> falls back to t0-baseline
            write_json(ctrl.root / "ntl_r4_confirm_ledger.json", {
                "schema_version": "1.0",
                "entries": [
                    {
                        "candidate_id": "ntl-benign:1",
                        "bundle_sha256": "aaa",
                        "verdict": "WARN",
                        "deltas_vs_anchor": {"sparse_k1_4": -0.006, "mixed_753053": -0.004},
                        "full_minus_sparse_gap": 0.015,
                    }
                ],
            })
            rk_ledger = ctrl.rank_candidates()
            self.assertTrue(rk_ledger["conservative_t0_fallback"]["applied"])
            self.assertEqual(rk_ledger["eligible"][0]["id"], "t0-baseline")

            # 4) Quantum replay invalid sample contradicts
            c_q = ctrl.root / "candidates" / "q_bad"
            c_q.mkdir(parents=True)
            f_q = c_q / "submission.csv"
            f_q.write_text("id,target\n0,3\n", encoding="utf-8")
            ctrl.state["candidates"] = [ctrl.state["candidates"][0], {
                "id": "q-bad:1",
                "task_id": "q-bad",
                "candidate_sha256": "333",
                "return": {
                    "status": "completed",
                    "task_id": "q-bad",
                    "candidate": {"path": str(f_q), "delivery_path": str(f_q)},
                    "delivery_validation": {"valid": True},
                    "evaluation": {
                        "config": {"metric": "dev_score", "mode": "max"},
                        "results": {
                            "valid": True,
                            "dev_score": 0.750,
                            "samples": [{"salt": "11", "valid": False, "dqi": {"status": "FAIL"}}],
                        },
                    },
                },
            }]
            rk_q = ctrl.rank_candidates()
            self.assertTrue(rk_q["conservative_t0_fallback"]["applied"])
            self.assertEqual(rk_q["eligible"][0]["id"], "t0-baseline")


class TestFix5LauncherGpu52MountHygiene(unittest.TestCase):
    def test_resolve_gpu52_base_mounts_strips_enveda_only_for_non_enveda_and_fixes_wrapper(self):
        mod = _load_launcher()
        with tempfile.TemporaryDirectory() as td:
            pw = Path(td) / "enveda-gpu52-python"
            pw.write_text("#!/bin/bash\nexec python3 \"$@\"\n", encoding="utf-8")
            legacy_mounts = [
                "/mnt/disk0/zzt/rsi-lab/enveda-py311-local",
                "/mnt/disk0/zzt/rsi-lab/ntl-py311-deps",
                {"source": mod.LEGACY_GPU52_PYTHON, "target": "/opt/rsi/python"},
                {"source": mod.LEGACY_GPU52_PYTHON, "target": "/opt/rsi/python3"},
            ]
            ntl_mounts = mod._resolve_gpu52_base_mounts(legacy_mounts, competition="name-that-llm", persistent_wrapper=pw)
            self.assertNotIn("/mnt/disk0/zzt/rsi-lab/enveda-py311-local", ntl_mounts)
            self.assertIn("/mnt/disk0/zzt/rsi-lab/ntl-py311-deps", ntl_mounts)
            self.assertEqual(ntl_mounts[1]["source"], str(pw))
            self.assertEqual(ntl_mounts[2]["source"], str(pw))

            enveda_mounts = mod._resolve_gpu52_base_mounts(
                legacy_mounts, competition="enveda-CASMI26-molecule-id-mass-spectra", persistent_wrapper=pw
            )
            self.assertIn("/mnt/disk0/zzt/rsi-lab/enveda-py311-local", enveda_mounts)
            self.assertEqual(enveda_mounts[2]["source"], str(pw))

            # GPU03 base mounts never contain /mnt/disk0 or enveda-gpu52-python
            self.assertTrue(
                all("/mnt/disk0" not in str(m) and "enveda-gpu52-python" not in str(m) for m in mod.competition_preflight.DEFAULT_GPU03_BASE_MOUNTS)
            )

    def test_launcher_excludes_anchor_readonly_paths_from_shared_gpu_mounts_and_probes_them_separately(self):
        mod = _load_launcher()
        src = LAUNCHER_PATH.read_text(encoding="utf-8")
        # Regression check: shared _ensure_gpu_runtime_and_probe call must pass readonly_path ONLY, never anchor_readonly_path
        self.assertNotIn("[*args.readonly_path, *args.anchor_readonly_path]", src)
        self.assertIn("list(dict.fromkeys(args.readonly_path))", src)
        self.assertIn("_probe_remote_anchor_readonly_paths", src)
        with tempfile.TemporaryDirectory() as td:
            pol = Path(td) / "GPU_POOL_POLICY.json"
            pol.write_text(json.dumps({
                "schema_version": 1,
                "hosts": {"gpu52": {"enabled": True, "host": "zengzhitao@172.28.4.52", "indices": None}},
            }), encoding="utf-8")
            anchor = Path(td) / "old_anchor"
            anchor.mkdir()
            res = mod._probe_remote_anchor_readonly_paths(str(pol), [str(anchor)], offline_dry_run=True)
            self.assertTrue(res["ok"])
            self.assertEqual(res["checked"], 1)
            self.assertEqual(res["hosts"]["gpu52"]["skipped"], "offline_dry_run")


if __name__ == "__main__":
    unittest.main()
