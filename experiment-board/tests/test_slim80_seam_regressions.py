"""Cross-module seam regression tests for Phase 8 [S16], [S17], and [S18]."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

from board.launcher.manager import LauncherManager
from board.launcher.memory import (
    PUBLISH_STATE_SCHEMA,
    U_LOCAL_CURRENT_SCHEMA,
    build_u_local_launch_context,
    materialize_merged_bundle_via_t,
    merge_trees_via_t,
    render_post_run_hook_script,
    resolve_memory_plan,
)
from board.launcher.store import resolve_runner_capabilities

WORKTREE_ROOT = Path(__file__).resolve().parents[2]
REAL_RSA_DIR = WORKTREE_ROOT / "rsi-system-agent"
REAL_TOPS_DIR = WORKTREE_ROOT / "trajectory-ops"


def _wjson(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _make_ulocal_run(
    out_root: Path,
    run_id: str,
    *,
    tree_md: str,
    brief_md: str = "# Brief\nPrior settlement.\n",
    ruler_id: str = "ruler-enveda-v1",
    notes_file: bool = True,
) -> Dict[str, Any]:
    rdir = out_root / run_id
    udir = rdir / "u-local"
    gdir = udir / "generations" / "gen-0001"
    gdir.mkdir(parents=True, exist_ok=True)
    tp = gdir / "TREE_NEXT.md"
    bp = gdir / "DEV_BRIEF_NEXT.md"
    tp.write_text(tree_md, encoding="utf-8")
    bp.write_text(brief_md, encoding="utf-8")
    if notes_file:
        nb = gdir / "readonly_notes_bundle"
        nb.mkdir(parents=True, exist_ok=True)
        (nb / "NOTES.md").write_text("# Redacted Notes\n", encoding="utf-8")
    _wjson(udir / "CURRENT.json", {"schema": U_LOCAL_CURRENT_SCHEMA, "generation_id": "gen-0001", "generation_rel": "generations/gen-0001"})
    _wjson(gdir / "U_REPORT.json", {"run_id": run_id, "lane": "live", "task": "kaggle", "status": "ok", "semantic_ruler_id": ruler_id})
    _wjson(gdir / "PUBLISH_META.json", {"run_id": run_id, "line": "kaggle", "competition": "enveda", "sealed": True, "publish_authorized": True})
    _wjson(rdir / "RUN_MANIFEST.json", {"run_id": run_id, "competition": "enveda"})
    return {"run_id": run_id, "run_dir": str(rdir), "line": "kaggle", "competition": "enveda", "effective_status": "completed", "updated_at": 1500.0}


def test_s16_runner_capabilities_and_memory_bindings_contract(tmp_path: Path) -> None:
    # 1. Real worktree ouroboros_run.py and gen2_run.py MUST report supports_memory_v2=True
    for script_name in ("ouroboros_run.py", "gen2_run.py"):
        sc = REAL_RSA_DIR / "scripts" / script_name
        caps = resolve_runner_capabilities(sc, workdir=REAL_RSA_DIR, line="kaggle")
        assert caps["source"] == "board_contract_json"
        assert caps["supports_memory_v2"] is True
        assert caps["supports_context_reset"] is True
        assert caps["supports_pool_routing"] is True
        assert caps["supports_dynamic_gpu_borrow"] is True
        snap_caps = resolve_runner_capabilities(sc, workdir=REAL_RSA_DIR, line="kaggle", is_frozen_snapshot=True)
        assert snap_caps["supports_memory_v2"] is True
        assert snap_caps["supports_context_reset"] is True

    # 2. Truly legacy runner MUST report supports_memory_v2=False and block explicit memory selection
    legacy_repo = tmp_path / "legacy-rsa"
    legacy_sc = legacy_repo / "scripts" / "gen2_run.py"
    legacy_sc.parent.mkdir(parents=True, exist_ok=True)
    legacy_sc.write_text("import argparse\np = argparse.ArgumentParser()\np.add_argument('--profile')\n", encoding="utf-8")
    assert resolve_runner_capabilities(legacy_sc, workdir=legacy_repo, line="kaggle")["supports_memory_v2"] is False

    # Setup launcher fixture pointing to real worktree rsi-system-agent & trajectory-ops
    tasks_dir = tmp_path / "tasks"
    _wjson(tasks_dir / "enveda" / "kaggle_contract.json", {"competition": "enveda", "type": "direct_zip", "metric": "cosine", "direction": "max", "t0_entry": "candidate.py", "t0_dev_score": 0.42})
    _wjson(tasks_dir / "enveda" / "platform_config.json", {"allowed_accounts": ["testacct1"]})
    (tasks_dir / "enveda" / "rules.md").write_text("# Rules\n", encoding="utf-8")
    _wjson(tmp_path / "pool.json", {"accounts": [{"name": "testacct1", "role": "test"}]})
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir(parents=True, exist_ok=True)
    (secrets_dir / "pi-chatgpt-subscription.json").write_text("{}\n", encoding="utf-8")
    (secrets_dir / "rsi-lab-kaggle-provider.env").write_text("RSI_MODEL_BASE_URL=http://127.0.0.1:4000\nRSI_MODEL_API_KEY=k\n", encoding="utf-8")
    out_root = tmp_path / "out_kaggle"
    r1 = _make_ulocal_run(out_root, "gen2-enveda-01", tree_md="# Tree 1\n- [ID: feat-01] baseline feature\n")
    r2 = _make_ulocal_run(out_root, "gen2-enveda-02", tree_md="# Tree 2\n- [ID: feat-02] second feature\n")

    captured_profiles = []

    def fake_runner(cmd, **_kwargs):
        s = " ".join(str(x) for x in cmd)
        if "-c" in cmd and "file_digest" in s:
            return subprocess.CompletedProcess(cmd, 0, stdout="3.12.7|1|1\n", stderr="")
        if "--preflight-only" in cmd:
            prof_p = Path(cmd[cmd.index("--profile") + 1])
            captured_profiles.append(json.loads(prof_p.read_text(encoding="utf-8")))
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"ok": True, "errors": [], "warnings": [], "checks": []}), stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="running\n", stderr="")

    def _build_lm(repo_dir: Path) -> LauncherManager:
        venv_py = repo_dir / ".venv" / "bin" / "python"
        if not venv_py.is_file():
            venv_py.parent.mkdir(parents=True, exist_ok=True)
            venv_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            venv_py.chmod(0o755)
        return LauncherManager(
            jobs_path=tmp_path / "state" / "jobs.json",
            kaggle_pool_path=tmp_path / "pool.json",
            kaggle_repo_dir=repo_dir,
            kaggle_tasks_dir=tasks_dir,
            kaggle_output_root=out_root,
            kaggle_memory_dir=tmp_path / "mem",
            gen2_state_dir=tmp_path / "gen2_state",
            gen2_images_dir=tmp_path / "images",
            disk4_root=tmp_path / "disk4",
            darvin_repo_dir=tmp_path / "darvin_repo",
            darvin_workspace_root=tmp_path,
            darvin_output_root=tmp_path / "out_darvin",
            trajectory_ops_dir=REAL_TOPS_DIR,
            secrets_dir=secrets_dir,
            dr_health_fetcher=lambda _u, _t: {"ok": True},
            subprocess_runner=fake_runner,
            clock=lambda: 2000.0,
        )

    # Legacy runner with explicit memory_sources MUST block preflight (no silent drop!)
    lm_legacy = _build_lm(legacy_repo)
    pub_bad, err_bad, code_bad = lm_legacy.preflight(
        {"line": "kaggle", "target_id": "kaggle:enveda", "mode": "manual", "overrides": {"memory_sources": [{"source_id": "run:gen2-enveda-01", "parts": ["tree"]}]}},
        gen2_runs=[r1, r2],
    )
    assert pub_bad is None and code_bad == 400 and err_bad and "runner_unsupported_memory_context" in err_bad

    # Copy minimal real runner tree (so we don't touch REAL_RSA_DIR/.venv) with real board_contract.v1.json + ouroboros_run.py
    rsa_copy = tmp_path / "rsa-real-seam"
    (rsa_copy / "scripts").mkdir(parents=True, exist_ok=True)
    (rsa_copy / "packaging").mkdir(parents=True, exist_ok=True)
    (rsa_copy / "scripts" / "ouroboros_run.py").write_text((REAL_RSA_DIR / "scripts" / "ouroboros_run.py").read_text(encoding="utf-8"), encoding="utf-8")
    (rsa_copy / "packaging" / "board_contract.v1.json").write_text((REAL_RSA_DIR / "packaging" / "board_contract.v1.json").read_text(encoding="utf-8"), encoding="utf-8")

    lm_real = _build_lm(rsa_copy)
    pub_ok, err_ok, code_ok = lm_real.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:enveda",
            "mode": "manual",
            "overrides": {
                "start_mode": "warm",
                "memory_sources": [
                    {"source_id": "run:gen2-enveda-01", "parts": ["tree"]},
                    {"source_id": "run:gen2-enveda-02", "parts": ["brief", "materials"]},
                ],
                "memory_delivery_mode": "manual",
            },
        },
        gen2_runs=[r1, r2],
    )
    assert code_ok == 200 and err_ok is None and pub_ok is not None
    assert len(captured_profiles) == 1
    wire = captured_profiles[0]

    # Strict Host memory contract: ONLY {"sources", "delivery_mode"}, NO mode/mounts/tree_path dirty keys!
    assert set(wire["memory"].keys()) == {"sources", "delivery_mode"}
    assert wire["memory"]["delivery_mode"] == "manual"
    assert [set(s.keys()) for s in wire["memory"]["sources"]] == [{"source_id", "parts"}, {"source_id", "parts"}]
    assert len(wire["memory_bindings"]) == 2
    assert "tree_path" in wire["memory_bindings"][0] and "brief_path" not in wire["memory_bindings"][0]
    assert "brief_path" in wire["memory_bindings"][1] and "materials" in wire["memory_bindings"][1] and "tree_path" not in wire["memory_bindings"][1]
    assert "memory_tree_path" not in wire  # single tree -> no merged memory_tree_path
    assert "memory_bindings" not in pub_ok["launch_profile_preview"]

    # Cross-module E2E verification against REAL ouroboros_core.profile.parse_profile + ouroboros_ops.launch_memory.resolve
    from types import SimpleNamespace

    for rid, rinfo in (("gen2-enveda-01", r1), ("gen2-enveda-02", r2)):
        priv = tmp_path / "gen2_state" / rid
        _wjson(priv / "RUN.json", {"run_id": rid, "run_path": rinfo["run_dir"], "phase": "sealed", "writer_exited_at": 1700000000.0})
        _wjson(priv / "JUDGE.json", {"task": "kaggle", "kaggle": {"competition": "enveda", "type": "direct_zip", "metric": "cosine", "direction": 1, "fixed_split": "cv5", "scorer_entrypoint": "score.py"}})
    extra_paths = [str(REAL_RSA_DIR), str(REAL_RSA_DIR / "integrations")]
    sys.path[:0] = extra_paths
    try:
        from integrations.ouroboros_core.context import normalize_context, normalize_memory
        from integrations.ouroboros_core.profile import parse_profile
        from integrations.ouroboros_ops import launch_memory, run_policy
        from scripts.ouroboros_run import build_parser

        assert normalize_memory(wire) == wire["memory"]
        assert normalize_context(wire["context"])["auto_compact"] is True
        parsed = parse_profile(wire)
        assert parsed["memory"] == wire["memory"] and parsed["memory_bindings"] == wire["memory_bindings"]
        assert parsed["startpoint"]["purity_tag"] == parsed["purity_tag"]
        args = build_parser().parse_args([])
        run_policy.apply_profile_to_args(args, parsed)
        args.state_root = tmp_path / "gen2_state"
        binding = SimpleNamespace(
            task=SimpleNamespace(competition="enveda", type="direct_zip", metric="cosine", direction=1, fixed_split="cv5", scorer_entrypoint="score.py", readonly={}, workspace_snapshot=None, verified_t0_lb=None, t0_entry="candidate.py"),
            lock=SimpleNamespace(direction=1), t0_dev_score=0.42, schema=SimpleNamespace(document={"fold": "cv5", "seed": 42}),
        )
        mplan = launch_memory.resolve(args, binding, lambda *_a: None)
        assert mplan.summary["merged_tree"]["source_ids"] == ["run:gen2-enveda-01"]
        assert any(k.startswith("/inputs/notes-") for k in mplan.mounts)
    finally:
        for p in extra_paths:
            if p in sys.path:
                sys.path.remove(p)


def test_s17_real_trajectory_ops_memory_merge_conflict_revocation_and_fail_closed(tmp_path: Path) -> None:
    out_root = tmp_path / "out_kaggle"
    _make_ulocal_run(out_root, "gen2-enveda-a", tree_md="# Tree A\n- [ID: feat-01] use lgbm depth 6\n- [ID: feat-02] shared feature\n")
    _make_ulocal_run(out_root, "gen2-enveda-b", tree_md="# Tree B\n- [ID: feat-01] use catboost depth 8\n- [ID: feat-02] shared feature\n")
    tp_a = out_root / "gen2-enveda-a" / "u-local" / "generations" / "gen-0001" / "TREE_NEXT.md"
    tp_b = out_root / "gen2-enveda-b" / "u-local" / "generations" / "gen-0001" / "TREE_NEXT.md"
    sources = [
        {"source_id": "run:gen2-enveda-a", "kind": "u_local_run", "run_id": "gen2-enveda-a", "label": "a", "part_details": {"tree": {"path": str(tp_a)}}, "_internal": {"u_local_dir": str(out_root / "gen2-enveda-a" / "u-local"), "tree_path": str(tp_a)}},
        {"source_id": "run:gen2-enveda-b", "kind": "u_local_run", "run_id": "gen2-enveda-b", "label": "b", "part_details": {"tree": {"path": str(tp_b)}}, "_internal": {"u_local_dir": str(out_root / "gen2-enveda-b" / "u-local"), "tree_path": str(tp_b)}},
    ]
    target = {"id": "kaggle:enveda", "line": "kaggle", "slug": "enveda", "output_root": str(out_root), "direction": 1}
    sp = {"id": "task:enveda", "direction": 1}
    resolved = {"start_mode": "warm", "memory_delivery_mode": "manual", "memory_sources": [{"source_id": "run:gen2-enveda-a", "parts": ["tree"]}, {"source_id": "run:gen2-enveda-b", "parts": ["tree"]}]}

    # 1. Real multi-tree merge detects real conflict_count=1 and materializes TREE.md + MEMORY_MERGE_MANIFEST.json
    plan, err = resolve_memory_plan(target=target, startpoint=sp, resolved=resolved, sources=sources, trajectory_ops_dir=REAL_TOPS_DIR)
    assert err is None and plan is not None and plan["merged_bundle"] is not None
    mt = plan["memory_summary"]["merged_tree"]
    assert mt["backend"] == "trajectory_ops.memory_merge.merge_memory_from_paths"
    assert mt["mode"] == "merged_single_file" and mt["conflict_count"] == 1

    mat_dir = tmp_path / "mat_out"
    mat, merr = materialize_merged_bundle_via_t(plan["merged_bundle"], mat_dir, trajectory_ops_dir=REAL_TOPS_DIR)
    assert merr is None and mat is not None
    assert Path(mat["tree_path"]).name == "TREE.md" and Path(mat["manifest_path"]).is_file()

    # Cross-check materialized bundle using real trajectory_ops.memory_merge.verify_merged_memory_bundle
    if str(REAL_TOPS_DIR) not in sys.path:
        sys.path.insert(0, str(REAL_TOPS_DIR))
    from trajectory_ops.memory_merge import verify_merged_memory_bundle

    ver = verify_merged_memory_bundle(Path(mat["tree_path"]), expected_sources=plan["memory"]["sources"], expected_task="kaggle")
    assert ver["ok"] is True and ver["conflict_count"] == 1

    # 2. Broken / missing trajectory-ops MUST fail closed (NO concat fallback!)
    empty_tops = tmp_path / "empty_tops"
    empty_tops.mkdir()
    _, err_broken = resolve_memory_plan(target=target, startpoint=sp, resolved=resolved, sources=sources, trajectory_ops_dir=empty_tops)
    assert err_broken is not None and "trajectory_ops_memory_merge_unavailable" in err_broken

    # 3. Ruler mismatch MUST block merge
    _wjson(out_root / "gen2-enveda-b" / "u-local" / "generations" / "gen-0001" / "U_REPORT.json", {"run_id": "gen2-enveda-b", "lane": "live", "task": "kaggle", "status": "ok", "semantic_ruler_id": "ruler-DIFFERENT"})
    _, err_ruler = merge_trees_via_t(
        [{"source_id": "run:gen2-enveda-a", "run_id": "gen2-enveda-a", "tree_path": str(tp_a), "u_local_dir": str(out_root / "gen2-enveda-a" / "u-local")}, {"source_id": "run:gen2-enveda-b", "run_id": "gen2-enveda-b", "tree_path": str(tp_b), "u_local_dir": str(out_root / "gen2-enveda-b" / "u-local")}],
        expected_lane="live",
        expected_task="kaggle",
        trajectory_ops_dir=REAL_TOPS_DIR,
    )
    assert err_ruler is not None and "ruler_mismatch" in err_ruler

    # 4. Revoked u-local root MUST block both merge_trees_via_t and resolve_memory_plan
    _wjson(out_root / "gen2-enveda-b" / "u-local" / "PUBLISH_STATE.json", {"schema": PUBLISH_STATE_SCHEMA, "revoked": False, "tree_revoked": True, "assets_revoked": False, "pending_cancelled": False})
    _, err_rev_t = merge_trees_via_t(
        [{"source_id": "run:gen2-enveda-a", "run_id": "gen2-enveda-a", "tree_path": str(tp_a), "u_local_dir": str(out_root / "gen2-enveda-a" / "u-local")}, {"source_id": "run:gen2-enveda-b", "run_id": "gen2-enveda-b", "tree_path": str(tp_b), "u_local_dir": str(out_root / "gen2-enveda-b" / "u-local")}],
        expected_lane="live",
        expected_task="kaggle",
        trajectory_ops_dir=REAL_TOPS_DIR,
    )
    assert err_rev_t is not None and "source_tree_revoked" in err_rev_t
    _, err_rev_p = resolve_memory_plan(target=target, startpoint=sp, resolved=resolved, sources=sources, trajectory_ops_dir=REAL_TOPS_DIR)
    assert err_rev_p is not None and "memory_part_revoked" in err_rev_p


def test_s18_real_post_run_hook_exec_against_trajectory_ops_cli_exit_and_lock_busy(tmp_path: Path) -> None:
    if str(REAL_TOPS_DIR) not in sys.path:
        sys.path.insert(0, str(REAL_TOPS_DIR))
    from trajectory_ops.common import validate_launch_context

    # Build a real sealed Kaggle run fixture compatible with trajectory_ops.u_local
    out_root = tmp_path / "out_kaggle"
    state_root = tmp_path / "state_root"
    run_id = "gen2-enveda-s18-01"
    run_dir = out_root / run_id
    meta_root = out_root / f"{run_id}.meta"
    meta_dir = meta_root / "att-s18a"
    priv_dir = state_root / run_id
    (run_dir / "work").mkdir(parents=True, exist_ok=True)
    (run_dir / "work" / "NOTES.md").write_text("# Notes\nTried LGBM baseline with clean CV.\n", encoding="utf-8")
    (priv_dir / "host" / "eval").mkdir(parents=True, exist_ok=True)
    wexit_ts = 1700001234.5
    eid = "e-" + "a" * 64
    ident = {"entry": "candidate.py", "sha256": "b" * 64, "entry_sha256": "c" * 64}
    _wjson(priv_dir / "RUN.json", {"run_id": run_id, "run_path": str(run_dir), "phase": "sealed", "writer_exited_at": wexit_ts, "box_stopped": True, "lane": "live"})
    _wjson(priv_dir / "JUDGE.json", {"task": "kaggle", "lane": "live", "kaggle": {"competition": "enveda", "metric": "cosine", "direction": 1, "fixed_split": "cv5", "scorer_entrypoint": "score.py"}})
    _wjson(priv_dir / "host" / "eval" / f"{eid}.json", {"id": eid, "state": "scored", "dev_score": 0.55, "metric": "cosine", "fold": "cv5", "seed": 42, "delivery": {"delivery_ready": True}, "identity": ident})
    seal = {"refs": [eid], "seats": {eid: ident}, "dev_score": 0.55, "reason": "beats_t0", "artifact_sha256s": {eid: ident["entry_sha256"]}}
    closeout = {"winner_id": eid, "winner_dev_score": 0.55, "final_action": "submit_winner", "submissions": []}
    for fn, doc in (("SEAL.json", seal), ("FINAL_CLOSEOUT.json", closeout), ("DELIVERY.json", {"seal": seal, "closeout": closeout})):
        _wjson(priv_dir / "host" / fn, doc)
        _wjson(run_dir / fn, doc)

    alerts_p = tmp_path / "alerts.jsonl"
    gen_lock = meta_root / ".u-local.gen.lock"
    meta_dir.mkdir(parents=True, exist_ok=True)
    gen_lock.write_text("", encoding="utf-8")

    cfg = {
        "run_id": run_id, "run_dir": str(run_dir), "meta_dir": str(meta_dir),
        "attempt_id": "att-s18a", "unit_name": f"rsi-launch-{run_id}.service",
        "lane": "live", "line": "kaggle", "task": "kaggle",
        "target_id": "kaggle:enveda", "target_slug": "enveda", "target_name": "enveda",
        "output_root": str(out_root), "state_root": str(state_root),
        "alerts_path": str(alerts_p), "trajectory_ops_dir": str(REAL_TOPS_DIR),
        "python_path": sys.executable, "tree_path": None, "frozen_tree_path": None,
        "frozen_memory_manifest_path": None, "prior_u_local_dirs": [], "prior_sources": [],
        "explicit_prior_mode": True, "explicit_memory_mode": True,
        "tree_writeback_reserved": True, "auto_u_local": True, "save_assets": True,
        "tech_memory_mode": "deterministic", "update_tree_if_uncontested": True,
        "notify_on_complete": True, "gen_lock_path": str(gen_lock),
        "candidate_dir": str(meta_dir / "u-local-candidate"),
        "launch_context_path": str(meta_dir / "u_local_launch.json"),
        "exit_fact_path": str(meta_dir / "u_local_exit.json"),
    }
    lctx = build_u_local_launch_context(cfg, launch_status="launched")
    _wjson(meta_dir / "u_local_launch.json", lctx)
    ok_lc, err_lc, _ = validate_launch_context(lctx, expected_run_id=run_id, expected_lane="live", expected_task="kaggle", expected_run_dir=run_dir)
    assert ok_lc is True and err_lc is None

    cfg["launch_cfg_digest"] = lctx["launch_cfg_digest"]
    hook_p = meta_dir / "post_run_hook.py"
    hook_p.write_text(render_post_run_hook_script(cfg), encoding="utf-8")
    hook_p.chmod(0o700)

    # Verify rendered hook script compiles cleanly under Python 3.10 (/usr/bin/python3)
    if Path("/usr/bin/python3").is_file():
        chk310 = subprocess.run(["/usr/bin/python3", "-B", "-c", f"import pathlib; p = pathlib.Path({str(hook_p)!r}); compile(p.read_text(), str(p), 'exec')"], capture_output=True, text=True, check=False)
        assert chk310.returncode == 0, chk310.stderr

    # 1. Execute hook with systemd SERVICE_RESULT=success / EXIT_CODE=exited / EXIT_STATUS=0 (no positional argv!)
    env_ok = {**os.environ, "SERVICE_RESULT": "success", "EXIT_CODE": "exited", "EXIT_STATUS": "0", "TRAJECTORY_OPS_TECH_MEMORY_MODE": "deterministic"}
    p_ok = subprocess.run([sys.executable, "-B", str(hook_p)], env=env_ok, capture_output=True, text=True, timeout=60, check=False)
    assert p_ok.returncode == 0, p_ok.stderr
    ef_doc = json.loads((meta_dir / "u_local_exit.json").read_text(encoding="utf-8"))
    assert ef_doc["exit_status"] == "0" and ef_doc["exit_code"] == "exited" and ef_doc["service_result"] == "success"
    assert ef_doc["exit_ok"] is True and ef_doc["verified_sealed"] is True and ef_doc["status"] == "completed"
    rcpt = json.loads((meta_dir / "post_run_receipt.json").read_text(encoding="utf-8"))
    assert rcpt["status"] == "completed" and rcpt["generation_protocol"] == "shared_v2"
    assert rcpt["summary"]["status"] in ("ok", "degraded")
    assert (run_dir / "u-local" / "CURRENT.json").is_file() and alerts_p.is_file()

    # 2. lock_busy structured JSON stdout protocol (exit code 0, skipped_in_progress + lock_busy=True)
    with gen_lock.open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            env_busy = {**os.environ, "RSI_POST_RUN_HOOK_REUSE_EXIT_FACT": "1", "RSI_POST_RUN_HOOK_NON_BLOCKING": "1"}
            p_busy = subprocess.run([sys.executable, "-B", str(hook_p)], env=env_busy, capture_output=True, text=True, timeout=30, check=False)
            assert p_busy.returncode == 0, p_busy.stderr
            busy_doc = json.loads(p_busy.stdout.strip().splitlines()[-1])
            assert busy_doc["status"] == "skipped_in_progress" and busy_doc["lock_busy"] is True
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    # 3. Non-zero systemd exit (EXIT_STATUS=137) records real exit_status="137" and status="failed" (never -1!)
    meta_fail = meta_root / "att-s18fail"
    meta_fail.mkdir(parents=True, exist_ok=True)
    cfg_fail = {**cfg, "meta_dir": str(meta_fail), "attempt_id": "att-s18fail", "launch_context_path": str(meta_fail / "u_local_launch.json"), "exit_fact_path": str(meta_fail / "u_local_exit.json")}
    lctx_f = build_u_local_launch_context(cfg_fail, launch_status="launched")
    _wjson(meta_fail / "u_local_launch.json", lctx_f)
    cfg_fail["launch_cfg_digest"] = lctx_f["launch_cfg_digest"]
    hook_f = meta_fail / "post_run_hook.py"
    hook_f.write_text(render_post_run_hook_script(cfg_fail), encoding="utf-8")
    hook_f.chmod(0o700)
    p_fail = subprocess.run([sys.executable, "-B", str(hook_f)], env={**os.environ, "SERVICE_RESULT": "exit-code", "EXIT_CODE": "exited", "EXIT_STATUS": "137"}, capture_output=True, text=True, timeout=30, check=False)
    assert p_fail.returncode == 0
    ef_fail = json.loads((meta_fail / "u_local_exit.json").read_text(encoding="utf-8"))
    assert ef_fail["exit_status"] == "137" and ef_fail["status"] == "failed" and ef_fail["exit_ok"] is False
