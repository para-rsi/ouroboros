"""Comprehensive regression tests for v3 TREE_NEXT.md consumption chain (S1-S4, G1, G5)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from board.launcher import LauncherManager
from board.launcher.schema import _contract_forbids_platform_submission
from board.tree_handoff import discover_latest_published_tree_next
from tests.test_launcher import _build_fixture_env


def _seed_published_tree_run(
    mgr: LauncherManager,
    run_id: str,
    *,
    line: str = "kaggle",
    competition: str = "name-that-llm",
    metric: str = "balanced_accuracy",
    competition_type: str = "type_c",
    fixed_split: str = "fixed_split.json",
    validation_root: Optional[str] = None,
    fold: Optional[Any] = None,
    seed: Optional[Any] = None,
    phase: str = "sealed",
    writer_exited_at: Optional[float] = 1796700990.0,
    u_lane: str = "live",
    u_status: str = "ok",
    publish_authorized: Optional[bool] = True,
    write_handoff: bool = False,
    published_at: Any = 1796700999.0,
    pub_meta_overrides: Optional[Dict[str, Any]] = None,
    judge_overrides: Optional[Dict[str, Any]] = None,
    omit_judge: bool = False,
    tree_text: str = "# Valid Tree Next\n",
) -> Path:
    u_dir = mgr.kaggle_output_root / run_id / "u-local"
    u_dir.mkdir(parents=True, exist_ok=True)
    tree_file = u_dir / "TREE_NEXT.md"
    tree_file.write_text(tree_text, encoding="utf-8")

    pmeta: Dict[str, Any] = {
        "schema": "u-local-publish-meta-v1",
        "run_id": run_id,
        "line": line,
        "competition": competition,
        "target_slug": competition,
        "target_id": f"{line}:{competition}",
        "sealed": phase == "sealed" and bool(writer_exited_at),
        "phase": phase,
        "metric": metric,
        "competition_type": competition_type,
        "fixed_split": fixed_split,
        "published_at": published_at,
    }
    if publish_authorized is not None:
        pmeta["publish_authorized"] = publish_authorized
    if pub_meta_overrides:
        pmeta.update(pub_meta_overrides)
    (u_dir / "PUBLISH_META.json").write_text(json.dumps(pmeta), encoding="utf-8")

    (u_dir / "U_REPORT.json").write_text(
        json.dumps({"run_id": run_id, "task": line, "lane": u_lane, "status": u_status}),
        encoding="utf-8",
    )

    priv = mgr.gen2_state_dir / run_id
    priv.mkdir(parents=True, exist_ok=True)
    run_doc: Dict[str, Any] = {"run_id": run_id, "phase": phase}
    if writer_exited_at is not None:
        run_doc["writer_exited_at"] = writer_exited_at
    (priv / "RUN.json").write_text(json.dumps(run_doc), encoding="utf-8")

    if not omit_judge:
        if line == "kaggle":
            kcfg: Dict[str, Any] = {
                "competition": competition,
                "metric": metric,
                "type": competition_type,
                "fixed_split": fixed_split,
            }
            if validation_root is not None:
                kcfg["validation_root"] = validation_root
            if fold is not None:
                kcfg["fold"] = fold
            if seed is not None:
                kcfg["seed"] = seed
            jdoc: Dict[str, Any] = {"task": "kaggle", "kaggle": kcfg}
        else:
            jdoc = {"task": line, "darvin": {"slug": competition, "metric": metric}}
        if judge_overrides:
            jdoc.update(judge_overrides)
        (priv / "JUDGE.json").write_text(json.dumps(jdoc), encoding="utf-8")

    if write_handoff:
        hdir = mgr.kaggle_output_root / f"{run_id}.meta" / "att-001"
        hdir.mkdir(parents=True, exist_ok=True)
        (hdir / "tree_next_handoff.json").write_text(
            json.dumps({
                "schema": "scheme-a-tree-next-handoff-v1",
                "run_id": run_id,
                "line": line,
                "sealed": phase == "sealed" and bool(writer_exited_at),
                "tree_next_path": str(tree_file.resolve()),
            }),
            encoding="utf-8",
        )
    return tree_file


def _base_ntl_contract(mgr: LauncherManager) -> Dict[str, Any]:
    cp = next(mgr.kaggle_tasks_dir.glob("*/kaggle_contract.json"))
    return json.loads(cp.read_text(encoding="utf-8"))


def test_s1_s2_g5_warm_start_tree_next_round1_auth_sealed_and_bad_timestamp(tmp_path: Path, monkeypatch) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]
    c_doc = _base_ntl_contract(mgr)
    c_metric = str(c_doc.get("metric") or "balanced_accuracy")
    c_type = str(c_doc.get("type") or "type_c")
    c_split = str(c_doc.get("fixed_split") or "")
    c_vr = str(c_doc.get("validation_root") or "")

    # 1. S1: Legacy TREE.md exists, NO published TREE_NEXT.md yet -> tree_enabled=False,
    #    BUT Round 1 warm start STILL defaults tree_writeback_enabled=True to reserve Scheme A publication right!
    legacy_tree = mgr.kaggle_memory_dir / "name-that-llm" / "TREE.md"
    legacy_tree.parent.mkdir(parents=True, exist_ok=True)
    legacy_tree.write_text("# Stale 16KB Legacy TREE\n" + ("legacy line\n" * 1200), encoding="utf-8")

    cat0 = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    ntl0 = next(t for t in cat0["targets"] if t["id"] == "kaggle:name-that-llm")
    assert ntl0["tree_available"] is False
    assert ntl0["tree_source"] == "none"
    assert ntl0["defaults"]["tree_enabled"] is False
    assert ntl0["defaults"]["tree_writeback_enabled"] is True

    pf_r1, err_r1, code_r1 = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"worker": "gpu03", "gpu_indices": "5"}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code_r1 == 200 and err_r1 is None and pf_r1 is not None
    assert pf_r1["launch_profile_preview"]["startpoint"]["tree_enabled"] is False
    assert pf_r1["launch_profile_preview"]["startpoint"]["tree_writeback_enabled"] is True

    # 2. S2: All invalid sealed / lane / authorization / metric / missing-judge candidates MUST be rejected
    #    AND NEVER read via Path.read_bytes() before rejection!
    bad_files = [
        # phase=research with writer_exited_at
        _seed_published_tree_run(
            mgr, "gen2-ntl-research-exited", metric=c_metric, competition_type=c_type, fixed_split=c_split,
            validation_root=c_vr, phase="research", writer_exited_at=1796700001.0, published_at=2000000001.0,
        ),
        # phase=sealed WITHOUT writer_exited_at
        _seed_published_tree_run(
            mgr, "gen2-ntl-sealed-no-exit", metric=c_metric, competition_type=c_type, fixed_split=c_split,
            validation_root=c_vr, phase="sealed", writer_exited_at=None, published_at=2000000002.0,
        ),
        # U_REPORT lane=research_dev
        _seed_published_tree_run(
            mgr, "gen2-ntl-research-dev", metric=c_metric, competition_type=c_type, fixed_split=c_split,
            validation_root=c_vr, u_lane="research_dev", published_at=2000000003.0,
        ),
        # Uncontested/writeback NOT authorized (publish_authorized=False and no tree_next_handoff.json)
        _seed_published_tree_run(
            mgr, "gen2-ntl-unauth", metric=c_metric, competition_type=c_type, fixed_split=c_split,
            validation_root=c_vr, publish_authorized=False, write_handoff=False, published_at=2000000004.0,
        ),
        # Wrong metric
        _seed_published_tree_run(
            mgr, "gen2-ntl-wrong-metric", metric="totally_other_metric", competition_type=c_type, fixed_split=c_split,
            validation_root=c_vr, published_at=2000000005.0,
        ),
        # G5: Unparseable published_at (must be skipped cleanly without aborting directory scan!)
        _seed_published_tree_run(
            mgr, "gen2-ntl-bad-ts", metric=c_metric, competition_type=c_type, fixed_split=c_split,
            validation_root=c_vr, published_at="not-a-float",
        ),
    ]

    read_tree_paths = []
    orig_read_bytes = Path.read_bytes

    def _spy_read_bytes(self: Path) -> bytes:
        if self.name == "TREE_NEXT.md":
            read_tree_paths.append(self.resolve())
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _spy_read_bytes)

    cat1 = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    ntl1 = next(t for t in cat1["targets"] if t["id"] == "kaggle:name-that-llm")
    assert ntl1["tree_available"] is False
    assert read_tree_paths == [], f"Rejected TREE_NEXT.md candidates were read before gate checks: {read_tree_paths}"

    # 3. Seed TWO valid authorized sealed runs -> picks newest; G5 bad-ts sibling did NOT abort discovery!
    _seed_published_tree_run(
        mgr, "gen2-ntl-sealed-old", metric=c_metric, competition_type=c_type, fixed_split=c_split,
        validation_root=c_vr, published_at=1796700100.0, tree_text="# Old Valid\n",
    )
    new_tree_file = _seed_published_tree_run(
        mgr, "gen2-ntl-sealed-new", metric=c_metric, competition_type=c_type, fixed_split=c_split,
        validation_root=c_vr, published_at=1796700999.0, write_handoff=True, tree_text="# Newest Valid\n",
    )

    read_tree_paths.clear()
    pf_warm, err_w, code_w = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"worker": "gpu03", "gpu_indices": "5", "tree_enabled": True, "tree_source_id": "gen2-ntl-sealed-new"}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code_w == 200 and err_w is None and pf_warm is not None
    assert pf_warm["launch_profile_preview"]["startpoint"]["tree_enabled"] is True
    assert pf_warm["launch_profile_preview"]["startpoint"]["tree_path"] == str(new_tree_file.resolve())
    for bf in bad_files:
        assert bf.resolve() not in read_tree_paths

    # 4. S2 TOCTOU: Mutate source RUN.json sealed status AFTER preflight (keep TREE_NEXT.md bytes untouched!)
    #    -> start_run MUST reject with 409!
    monkeypatch.setattr(Path, "read_bytes", orig_read_bytes)
    priv_new = mgr.gen2_state_dir / "gen2-ntl-sealed-new"
    (priv_new / "RUN.json").write_text(json.dumps({"run_id": "gen2-ntl-sealed-new", "phase": "research"}), encoding="utf-8")
    _, start_err, start_code = mgr.start_run(
        {"plan_id": pf_warm["plan_id"], "plan_hash": pf_warm["plan_hash"], "allow_warnings": True},
        machines=fx["machines"], cockpit_available=True,
    )
    assert start_code == 409 and start_err is not None
    assert ("plan_inputs_drifted" in start_err) or ("tree_source_no_longer_eligible" in start_err)

    # 5. Greenfield remains isolated (tree_enabled=False, tree_path=None, tree_writeback_enabled=False)
    pf_gf, err_g, code_g = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"start_mode": "greenfield", "worker": "gpu03", "gpu_indices": "5"}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code_g == 200 and err_g is None and pf_gf is not None
    assert pf_gf["launch_profile_preview"]["startpoint"]["tree_enabled"] is False
    assert pf_gf["launch_profile_preview"]["startpoint"]["tree_path"] is None
    assert pf_gf["launch_profile_preview"]["startpoint"]["tree_writeback_enabled"] is False


def test_s3_strict_identity_ruler_selected_startpoint_and_hook_prior_isolation(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    # Create two real split files with identical filename `fixed_split.json` under different validation roots
    vr_a = tmp_path / "val_a"
    vr_b = tmp_path / "val_b"
    vr_a.mkdir()
    vr_b.mkdir()
    (vr_a / "fixed_split.json").write_text(json.dumps({"fold": 0, "seed": 42}), encoding="utf-8")
    (vr_b / "fixed_split.json").write_text(json.dumps({"fold": 1, "seed": 99}), encoding="utf-8")
    (vr_a / "previous_split.json").write_text(json.dumps({"fold": 0, "seed": 7}), encoding="utf-8")

    # Reject: foreign line `darvin:name-that-llm`, unrelated comp containing `ntl`, missing metric, contradictory JUDGE, different fold/seed split
    _seed_published_tree_run(mgr, "darvin-same-name", line="darvin", competition="name-that-llm", published_at=2000000010.0)
    _seed_published_tree_run(
        mgr, "gen2-ntl-other-comp", competition="other-ntl-benchmark",
        metric="balanced_accuracy", competition_type="type_c", fixed_split="fixed_split.json", validation_root=str(vr_a),
        published_at=2000000011.0,
    )
    _seed_published_tree_run(
        mgr, "gen2-ntl-missing-metric", competition="name-that-llm",
        metric="", competition_type="type_c", fixed_split="fixed_split.json", validation_root=str(vr_a),
        published_at=2000000012.0,
    )
    _seed_published_tree_run(
        mgr, "gen2-ntl-contradict-judge", competition="name-that-llm",
        metric="balanced_accuracy", competition_type="type_c", fixed_split="fixed_split.json", validation_root=str(vr_a),
        judge_overrides={"task": "kaggle", "kaggle": {"competition": "totally-different-comp", "metric": "balanced_accuracy", "type": "type_c", "fixed_split": "fixed_split.json"}},
        published_at=2000000013.0,
    )
    _seed_published_tree_run(
        mgr, "gen2-ntl-diff-fold-same-name", competition="name-that-llm",
        metric="balanced_accuracy", competition_type="type_c", fixed_split="fixed_split.json", validation_root=str(vr_b),
        published_at=2000000014.0,
    )

    expected_a = {
        "competition": "name-that-llm", "metric": "balanced_accuracy", "type": "type_c",
        "validation_root": str(vr_a), "fixed_split": "fixed_split.json",
    }
    assert discover_latest_published_tree_next(
        competition="name-that-llm", output_root=mgr.kaggle_output_root,
        gen2_state_dir=mgr.gen2_state_dir, line="kaggle", expected_contract_doc=expected_a,
    ) is None

    # Now seed a valid tree matching latest contract (`fixed_split.json` under vr_a), AND create an older startpoint using `previous_split.json`!
    latest_cp = next(mgr.kaggle_tasks_dir.glob("*/kaggle_contract.json"))
    latest_doc = json.loads(latest_cp.read_text(encoding="utf-8"))
    latest_doc["validation_root"] = str(vr_a)
    latest_doc["fixed_split"] = "fixed_split.json"
    latest_cp.write_text(json.dumps(latest_doc), encoding="utf-8")

    old_td = mgr.kaggle_tasks_dir / "ntl-old-split"
    old_td.mkdir(parents=True, exist_ok=True)
    old_doc = {**latest_doc, "round_id": "ntl-old-split", "fixed_split": "previous_split.json"}
    (old_td / "kaggle_contract.json").write_text(json.dumps(old_doc), encoding="utf-8")
    (old_td / "platform_config.json").write_text((latest_cp.parent / "platform_config.json").read_text(encoding="utf-8"), encoding="utf-8")
    (old_td / "rules.md").write_text("# Old Split Rules\n", encoding="utf-8")

    valid_latest_tree = _seed_published_tree_run(
        mgr, "gen2-ntl-valid-vr-a", competition="name-that-llm",
        metric=str(latest_doc["metric"]), competition_type=str(latest_doc["type"]),
        fixed_split="fixed_split.json", validation_root=str(vr_a), published_at=2000000020.0,
    )

    # Selecting the OLD startpoint (`previous_split.json`) MUST NOT bind the latest contract's `fixed_split.json` tree!
    cat = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    ntl_t = next(t for t in cat["targets"] if t["id"] == "kaggle:name-that-llm")
    old_sp = next(sp for sp in ntl_t["startpoints"] if "ntl-old-split" in sp["id"])
    pf_old, err_old, code_old = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"startpoint_id": old_sp["id"], "worker": "gpu03", "gpu_indices": "5"}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code_old == 200 and err_old is None and pf_old is not None
    assert pf_old["launch_profile_preview"]["startpoint"]["tree_path"] is None

    # Selecting the matching startpoint (`fixed_split.json`) DOES bind `valid_latest_tree`
    match_sp = next(sp for sp in ntl_t["startpoints"] if latest_cp.parent.name in sp["id"] and sp["startpoint_kind"] == "history_carryover")
    pf_new, err_new, code_new = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"startpoint_id": match_sp["id"], "tree_enabled": True, "tree_source_id": valid_latest_tree.parents[1].name, "worker": "gpu03", "gpu_indices": "5"}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code_new == 200 and err_new is None and pf_new is not None
    assert pf_new["launch_profile_preview"]["startpoint"]["tree_enabled"] is True
    assert pf_new["launch_profile_preview"]["startpoint"]["tree_path"] == str(valid_latest_tree.resolve())

    # Production-side hooks.py: run a real generated hook where an unrelated competition's run name contains `ntl` ->
    # hook MUST NOT select that foreign competition as `prior_u_local_dir`!
    fake_tops = tmp_path / "fake_tops"
    (fake_tops / "trajectory_ops").mkdir(parents=True)
    (fake_tops / "trajectory_ops" / "__init__.py").write_text("", encoding="utf-8")
    (fake_tops / "trajectory_ops" / "cli.py").write_text(
        "import argparse, json, sys\nfrom pathlib import Path\n"
        "if sys.argv[1:] == ['capabilities']:\n"
        "    print(json.dumps({'schema': 'trajectory-ops-capabilities-v1', 'cli_version': '0.3.0', 'u_local_contract_version': 'v2', 'capabilities': ['u_local_shared_candidate_v2'], 'u_local_flags': []}))\n"
        "    raise SystemExit(0)\n"
        "p = argparse.ArgumentParser(); s = p.add_subparsers(); u = s.add_parser('u-local')\n"
        "u.add_argument('--run-id'); u.add_argument('--publish-run-dir'); u.add_argument('--launch-context'); u.add_argument('--prior-u-local-dir')\n"
        "a, _ = p.parse_known_args(); pub = Path(a.publish_run_dir) / 'u-local'; gen = pub / 'generations' / 'att-1-1111111111111111'; gen.mkdir(parents=True, exist_ok=True)\n"
        "lc = json.loads(Path(a.launch_context).read_text(encoding='utf-8'))\n"
        "auth = bool(lc.get('update_tree_if_uncontested') and lc.get('tree_writeback_reserved'))\n"
        "(gen / 'DEV_BRIEF_NEXT.md').write_text('# Brief\\n'); (gen / 'TREE_NEXT.md').write_text('# Tree\\n')\n"
        "(gen / 'U_REPORT.json').write_text(json.dumps({'run_id': a.run_id, 'lane': 'live', 'status': 'ok', 'prior_u_local_dir': a.prior_u_local_dir}))\n"
        "(gen / 'PUBLISH_META.json').write_text(json.dumps({'run_id': a.run_id, 'line': 'kaggle', 'competition': lc.get('target_slug'), 'publish_authorized': auth}))\n"
        "(pub / 'CURRENT.json').write_text(json.dumps({'schema': 'u-local-current-v1', 'generation_id': 'att-1-1111111111111111', 'generation_rel': 'generations/att-1-1111111111111111'}))\n"
        "print(json.dumps({'status': 'ok', 'generation_id': 'att-1-1111111111111111', 'publish_result': {'ok': True, 'status': 'ok', 'u_local_dir': str(pub), 'tree_next_path': str(gen / 'TREE_NEXT.md')}}))\n",
        encoding="utf-8",
    )
    # Clean out other runs under kaggle_output_root except the foreign `other-ntl-benchmark` run
    for child in list(mgr.kaggle_output_root.iterdir()):
        if child.name != "gen2-ntl-other-comp":
            import shutil
            shutil.rmtree(child, ignore_errors=True)

    run2_id = "gen2-ntl-run2-20261208-0900"
    run2_dir = mgr.kaggle_output_root / run2_id
    run2_dir.mkdir(parents=True)
    meta2 = mgr.kaggle_output_root / f"{run2_id}.meta" / "att-1"
    meta2.mkdir(parents=True)
    priv2 = mgr.gen2_state_dir / run2_id
    priv2.mkdir(parents=True)
    (priv2 / "RUN.json").write_text(json.dumps({"phase": "sealed", "writer_exited_at": 1796800000.0}), encoding="utf-8")
    (priv2 / "JUDGE.json").write_text(json.dumps({"task": "kaggle", "kaggle": expected_a}), encoding="utf-8")

    mgr.trajectory_ops_dir = fake_tops
    from board.tree_handoff import build_u_local_launch_context
    cfg2 = mgr._build_post_run_cfg(
        run_id=run2_id, run_dir=run2_dir, meta_dir=meta2, attempt_id="att-1", unit_name="u.service",
        line="kaggle", target_id="kaggle:name-that-llm", target_name="NTL",
        post_run={"auto_u_local": True, "update_tree_if_uncontested": False, "notify_on_complete": True},
        tree_path=None, tree_writeback_reserved=False, python_path=sys.executable, target_slug="name-that-llm",
    )
    lc2 = build_u_local_launch_context(cfg2, launch_status="launched")
    (meta2 / "u_local_launch.json").write_text(json.dumps(lc2), encoding="utf-8")
    hook_src = mgr._build_post_run_hook_script(
        launch_cfg_digest=lc2["launch_cfg_digest"],
        run_id=run2_id, run_dir=run2_dir, meta_dir=meta2, attempt_id="att-1", unit_name="u.service",
        line="kaggle", target_id="kaggle:name-that-llm", target_name="NTL",
        post_run={"auto_u_local": True, "update_tree_if_uncontested": False, "notify_on_complete": True},
        tree_path=None, tree_writeback_reserved=False, python_path=sys.executable, target_slug="name-that-llm",
    )
    hf = meta2 / "hook.py"
    hf.write_text(hook_src, encoding="utf-8")
    res = subprocess.run([sys.executable, "-B", str(hf)], env={**os.environ, "SERVICE_RESULT": "success", "EXIT_CODE": "exited", "EXIT_STATUS": "0"}, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    ev = json.loads((meta2 / "completion_event.json").read_text(encoding="utf-8"))
    # S3: Foreign `other-ntl-benchmark` MUST NOT be picked as prior!
    assert ev["u_local"]["prior_u_local_dir"] is None
    # S2: Because update_tree_if_uncontested=False & tree_writeback_reserved=False, PUBLISH_META records publish_authorized=False
    #     and Board MUST NOT select run2's TREE_NEXT.md!
    cur2 = json.loads((run2_dir / "u-local" / "CURRENT.json").read_text(encoding="utf-8"))
    pm2 = json.loads((run2_dir / "u-local" / cur2["generation_rel"] / "PUBLISH_META.json").read_text(encoding="utf-8"))
    assert pm2["publish_authorized"] is False
    assert not (meta2 / "tree_next_handoff.json").exists()
    assert discover_latest_published_tree_next(
        competition="name-that-llm", output_root=mgr.kaggle_output_root,
        gen2_state_dir=mgr.gen2_state_dir, line="kaggle", expected_contract_doc=expected_a,
    ) is None


def test_s4_resume_uses_only_frozen_public_config_tree_and_fails_closed_when_missing(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    # Seed mutable legacy TREE.md -> resume MUST NEVER fall back to it!
    legacy_tree = mgr.kaggle_memory_dir / "name-that-llm" / "TREE.md"
    legacy_tree.parent.mkdir(parents=True, exist_ok=True)
    legacy_tree.write_text("# Mutable Legacy Tree MUST NOT BE USED ON RESUME\n", encoding="utf-8")

    rid = "gen2-ntl-resume-s4-20261208-0600"
    rdir = mgr.kaggle_output_root / rid
    (rdir / "inbox").mkdir(parents=True)
    (rdir / "public-config").mkdir(parents=True)
    frozen_tree = rdir / "public-config" / "TREE.md"
    frozen_tree.write_text("# Frozen Run Tree Copy\n", encoding="utf-8")

    priv = mgr.gen2_state_dir / rid
    priv.mkdir(parents=True)
    (priv / "RUN.json").write_text(
        json.dumps({"run_id": rid, "run_path": str(rdir), "host": "gpu03", "phase": "research", "writer_exited_at": 1796000000.0, "box_stopped": True}),
        encoding="utf-8",
    )
    (priv / "LAUNCH_POLICY.json").write_text(
        json.dumps({
            "worker": "gpu03", "auth_mode": "subscription", "image_profile": "full",
            "thinking": "high", "gpu": True, "gpus": 1, "gpu_indices": [5],
            "egress": {}, "search_env_file": None, "platform": False,
            "startpoint": {"tree_enabled": True, "tree_path": str(tmp_path / "external_unvalidated.md")},
        }),
        encoding="utf-8",
    )
    (priv / "JUDGE.json").write_text(
        json.dumps({"task": "kaggle", "kaggle": {"competition": "name-that-llm"}}),
        encoding="utf-8",
    )

    # 1. With frozen public-config/TREE.md present, resume binds ONLY that frozen copy (never external_unvalidated.md!)
    pf_ok, err_ok, code_ok = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"start_mode": "resume", "resume_run_id": rid}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code_ok == 200 and err_ok is None and pf_ok is not None
    assert pf_ok["launch_profile_preview"]["startpoint"]["tree_path"] == str(frozen_tree.resolve())

    # 2. Delete frozen public-config/TREE.md -> MUST fail closed (can_start=False), NEVER falling back to legacy TREE.md!
    frozen_tree.unlink()
    pf_miss, err_miss, code_miss = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"start_mode": "resume", "resume_run_id": rid}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code_miss == 200 and err_miss is None and pf_miss is not None
    assert pf_miss["can_start"] is False
    assert pf_miss["launch_profile_preview"]["startpoint"]["tree_path"] is None
    assert any(c["id"] == "kaggle_tree_validation" and c["status"] == "fail" for c in pf_miss["checks"])


def test_g1_platform_write_ban_canonical_json_contract_only(tmp_path: Path) -> None:
    cn_rules = tmp_path / "rules_cn.md"
    cn_rules.write_text("# 赛题规则\n- 严守赛题与数据许可要求。\n", encoding="utf-8")

    # Canonical contract top-level JSON switches (accepted by KaggleTask)
    assert _contract_forbids_platform_submission({"platform_submissions_disabled": True}, cn_rules) is not None
    assert _contract_forbids_platform_submission({"online_submit_allowed": False}, cn_rules) is not None
    assert _contract_forbids_platform_submission({"enable_platform": False}, cn_rules) is not None
    # G1: Unaccepted nested contract["submission"] is NOT probed
    assert _contract_forbids_platform_submission({"submission": {"enable_platform": False}}, cn_rules) is None

    # Canonical profile["submission"] JSON switches (accepted by profile.py)
    assert _contract_forbids_platform_submission({}, cn_rules, profile_doc={"submission": {"platform_submissions_disabled": True}}) is not None
    assert _contract_forbids_platform_submission({}, cn_rules, profile_doc={"submission": {"enable_platform": False}}) is not None
    # G1: Unaccepted top-level profile["enable_platform"] & profile["submission"]["online_submit_allowed"] are NOT probed
    assert _contract_forbids_platform_submission({}, cn_rules, profile_doc={"enable_platform": False}) is None
    assert _contract_forbids_platform_submission({}, cn_rules, profile_doc={"submission": {"online_submit_allowed": False}}) is None
    assert _contract_forbids_platform_submission({}, cn_rules) is None

    # Legacy packages with English or Chinese write-ban phrases in rules.md remain blocked
    legacy_en = tmp_path / "rules_en.md"
    legacy_en.write_text("# Rules\n- Do not attempt platform writes.\n", encoding="utf-8")
    assert _contract_forbids_platform_submission({}, legacy_en) is not None

    legacy_cn = tmp_path / "rules_cn_ban.md"
    legacy_cn.write_text("# 规则\n- 本轮禁止线上提交。\n", encoding="utf-8")
    assert _contract_forbids_platform_submission({}, legacy_cn) is not None
