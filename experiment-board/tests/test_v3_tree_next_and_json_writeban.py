"""Unit tests for v3 TREE_NEXT.md consumption chain and JSON platform write-ban switches."""

from __future__ import annotations

import json
import os
from pathlib import Path

from board.launcher import LauncherManager
from board.launcher.schema import _contract_forbids_platform_submission
from tests.test_launcher import _build_fixture_env


def test_warm_start_consumes_latest_published_tree_next_and_never_falls_back_to_stale_legacy_tree(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    # 1. Fixture has a legacy memory/competitions/name-that-llm/TREE.md, but NO published u-local/TREE_NEXT.md yet.
    legacy_tree = mgr.kaggle_memory_dir / "name-that-llm" / "TREE.md"
    legacy_tree.parent.mkdir(parents=True, exist_ok=True)
    legacy_tree.write_text("# Stale 16KB Legacy TREE\n" + ("legacy line\n" * 1200), encoding="utf-8")

    cat0 = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    ntl0 = next(t for t in cat0["targets"] if t["id"] == "kaggle:name-that-llm")
    assert ntl0["tree_available"] is False
    assert ntl0["tree_source"] == "none"
    assert ntl0["defaults"]["tree_enabled"] is False

    # 2. Seed an UNSEALED running run's TREE_NEXT.md -> MUST be rejected!
    unsealed_rid = "gen2-ntl-unsealed-20261208-0100"
    unsealed_dir = mgr.kaggle_output_root / unsealed_rid / "u-local"
    unsealed_dir.mkdir(parents=True)
    (unsealed_dir / "TREE_NEXT.md").write_text("# Unsealed Tree Next\n", encoding="utf-8")
    (unsealed_dir / "PUBLISH_META.json").write_text(
        json.dumps({"run_id": unsealed_rid, "competition": "name-that-llm", "sealed": False, "phase": "research"}),
        encoding="utf-8",
    )
    priv_u = mgr.gen2_state_dir / unsealed_rid
    priv_u.mkdir(parents=True)
    (priv_u / "RUN.json").write_text(json.dumps({"phase": "research"}), encoding="utf-8")

    # 3. Seed a MISMATCHED METRIC sealed run's TREE_NEXT.md -> MUST be rejected!
    bad_metric_rid = "gen2-ntl-wrong-metric-20261208-0200"
    bad_metric_dir = mgr.kaggle_output_root / bad_metric_rid / "u-local"
    bad_metric_dir.mkdir(parents=True)
    (bad_metric_dir / "TREE_NEXT.md").write_text("# Wrong Metric Tree Next\n", encoding="utf-8")
    (bad_metric_dir / "PUBLISH_META.json").write_text(
        json.dumps({
            "run_id": bad_metric_rid, "competition": "name-that-llm",
            "sealed": True, "phase": "sealed", "metric": "totally_other_metric", "published_at": 2000000000.0,
        }),
        encoding="utf-8",
    )
    priv_bm = mgr.gen2_state_dir / bad_metric_rid
    priv_bm.mkdir(parents=True)
    (priv_bm / "RUN.json").write_text(json.dumps({"phase": "sealed", "writer_exited_at": 1796700000.0}), encoding="utf-8")

    # 4. Seed a DIFFERENT COMPETITION sealed run's TREE_NEXT.md -> MUST be rejected!
    other_comp_rid = "gen2-quantum-sealed-20261208-0300"
    other_comp_dir = mgr.kaggle_output_root / other_comp_rid / "u-local"
    other_comp_dir.mkdir(parents=True)
    (other_comp_dir / "TREE_NEXT.md").write_text("# Quantum Tree Next\n", encoding="utf-8")
    (other_comp_dir / "PUBLISH_META.json").write_text(
        json.dumps({"run_id": other_comp_rid, "competition": "google-verifiable-quantum-circuit-compilation", "sealed": True}),
        encoding="utf-8",
    )

    cat1 = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    ntl1 = next(t for t in cat1["targets"] if t["id"] == "kaggle:name-that-llm")
    assert ntl1["tree_available"] is False
    assert ntl1["tree_source"] == "none"

    # 5. Seed TWO valid sealed same-competition TREE_NEXT.md files -> warm start mounts ONLY the latest one!
    old_ok_rid = "gen2-ntl-sealed-old-20261208-0400"
    old_ok_dir = mgr.kaggle_output_root / old_ok_rid / "u-local"
    old_ok_dir.mkdir(parents=True)
    (old_ok_dir / "TREE_NEXT.md").write_text("# Old Valid Tree Next\n", encoding="utf-8")
    (old_ok_dir / "PUBLISH_META.json").write_text(
        json.dumps({
            "run_id": old_ok_rid, "competition": "name-that-llm",
            "sealed": True, "phase": "sealed", "published_at": 1796700100.0,
        }),
        encoding="utf-8",
    )
    (old_ok_dir / "U_REPORT.json").write_text(json.dumps({"run_id": old_ok_rid, "status": "ok"}), encoding="utf-8")

    new_ok_rid = "gen2-ntl-sealed-new-20261208-0500"
    new_ok_dir = mgr.kaggle_output_root / new_ok_rid / "u-local"
    new_ok_dir.mkdir(parents=True)
    new_tree_file = new_ok_dir / "TREE_NEXT.md"
    new_tree_file.write_text("# Newest Valid Tree Next\n", encoding="utf-8")
    (new_ok_dir / "PUBLISH_META.json").write_text(
        json.dumps({
            "run_id": new_ok_rid, "competition": "name-that-llm",
            "sealed": True, "phase": "sealed", "published_at": 1796700999.0,
        }),
        encoding="utf-8",
    )
    (new_ok_dir / "U_REPORT.json").write_text(json.dumps({"run_id": new_ok_rid, "status": "ok"}), encoding="utf-8")
    priv_ok = mgr.gen2_state_dir / new_ok_rid
    priv_ok.mkdir(parents=True)
    (priv_ok / "RUN.json").write_text(json.dumps({"phase": "sealed", "writer_exited_at": 1796700990.0}), encoding="utf-8")

    # Warm start preflight binds the latest published u-local/TREE_NEXT.md
    pf_warm, err_w, code_w = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"worker": "gpu03", "gpu_indices": "5"}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code_w == 200 and err_w is None and pf_warm is not None
    assert pf_warm["launch_profile_preview"]["startpoint"]["tree_enabled"] is True
    assert pf_warm["launch_profile_preview"]["startpoint"]["tree_path"] == str(new_tree_file.resolve())

    # Greenfield isolation remains untouched (tree_enabled=False, tree_path=None)
    pf_gf, err_g, code_g = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"start_mode": "greenfield", "worker": "gpu03", "gpu_indices": "5"}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code_g == 200 and err_g is None and pf_gf is not None
    assert pf_gf["launch_profile_preview"]["startpoint"]["tree_enabled"] is False
    assert pf_gf["launch_profile_preview"]["startpoint"]["tree_path"] is None


def test_platform_write_ban_json_switches_protect_chinese_rules_and_keep_legacy_compat(tmp_path: Path) -> None:
    cn_rules = tmp_path / "rules_cn.md"
    cn_rules.write_text("# 赛题规则\n- 严守赛题与数据许可要求。\n", encoding="utf-8")

    # JSON switches block online submissions even when rules.md is Chinese with no English ban phrase
    assert _contract_forbids_platform_submission({"platform_submissions_disabled": True}, cn_rules) is not None
    assert _contract_forbids_platform_submission({"online_submit_allowed": False}, cn_rules) is not None
    assert _contract_forbids_platform_submission({"enable_platform": False}, cn_rules) is not None
    assert _contract_forbids_platform_submission({"submission": {"enable_platform": False}}, cn_rules) is not None
    assert _contract_forbids_platform_submission({}, cn_rules, profile_doc={"submission": {"platform_submissions_disabled": True}}) is not None
    assert _contract_forbids_platform_submission({}, cn_rules) is None

    # Legacy packages with English or Chinese write-ban phrases in rules.md remain blocked
    legacy_en = tmp_path / "rules_en.md"
    legacy_en.write_text("# Rules\n- Do not attempt platform writes.\n", encoding="utf-8")
    assert _contract_forbids_platform_submission({}, legacy_en) is not None

    legacy_cn = tmp_path / "rules_cn_ban.md"
    legacy_cn.write_text("# 规则\n- 本轮禁止线上提交。\n", encoding="utf-8")
    assert _contract_forbids_platform_submission({}, legacy_cn) is not None
