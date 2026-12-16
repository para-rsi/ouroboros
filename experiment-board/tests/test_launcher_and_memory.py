"""Launcher catalog, preflight, memory/U-Local, post-run hook, CRUD, and CLI tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

from board.launcher.manager import LauncherManager
from board.launcher.memory import (
    PUBLISH_STATE_SCHEMA,
    U_LOCAL_CURRENT_SCHEMA,
    build_u_local_launch_context,
    compute_launch_cfg_digest,
    compute_trajectory_ops_version_binding,
    extract_kaggle_ruler_spec,
    normalize_trusted_direction,
    render_post_run_hook_script,
    resolve_memory_plan,
    resolve_u_local_dir_state,
    u_local_part_revoked,
    verify_published_tree_next_candidate,
)
from board.launcher.schema import astra63, build_param_schema
from board.launcher.store import resolve_runner_capabilities

BOARD_ROOT = Path(__file__).resolve().parent.parent


def _write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _make_launcher(tmp_path: Path, *, pf_ok: bool = True, now: float = 2000.0) -> LauncherManager:
    kaggle_repo = tmp_path / "rsi-system-agent"
    runner_py = kaggle_repo / "scripts" / "gen2_run.py"
    runner_py.parent.mkdir(parents=True, exist_ok=True)
    runner_py.write_text(
        "# supports --profile pool_routing memory_context context_reset gpu_borrow cpu_dynamic_borrow\n",
        encoding="utf-8",
    )
    venv_py = kaggle_repo / ".venv" / "bin" / "python"
    venv_py.parent.mkdir(parents=True, exist_ok=True)
    venv_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    venv_py.chmod(0o755)

    tasks_dir = tmp_path / "gen2-tasks"
    _write_json(
        tasks_dir / "enveda" / "kaggle_contract.json",
        {
            "competition": "enveda",
            "type": "direct_zip",
            "metric": "cosine",
            "direction": "max",
            "t0_entry": "candidate.py",
            "t0_dev_score": 0.42,
        },
    )
    _write_json(
        tasks_dir / "enveda" / "platform_config.json",
        {"allowed_accounts": ["testacct1", "zhitaoz"]},
    )
    (tasks_dir / "enveda" / "rules.md").write_text("# Enveda Rules\n", encoding="utf-8")
    (tasks_dir / "enveda" / "BRIEF.md").write_text("# Enveda Brief\n", encoding="utf-8")
    (tasks_dir / "enveda" / "data").mkdir(parents=True, exist_ok=True)
    _write_json(
        tmp_path / "pool.json",
        {
            "accounts": [
                {"name": "zhitaoz", "role": "main"},
                {"name": "testacct1", "role": "test"},
            ]
        },
    )
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir(parents=True, exist_ok=True)
    (secrets_dir / "phanthy-api-key").write_text("dummy-key\n", encoding="utf-8")
    (secrets_dir / "rsi-research-provider.env").write_text(
        "RSI_MODEL_BASE_URL=http://172.28.4.3:4000\nRSI_MODEL_API_KEY=dummy\n", encoding="utf-8"
    )
    traj_dir = tmp_path / "trajectory-ops"
    (traj_dir / "trajectory_ops").mkdir(parents=True, exist_ok=True)
    (traj_dir / "pyproject.toml").write_text('[project]\nname = "trajectory-ops"\nversion = "0.2.1"\n', encoding="utf-8")
    (traj_dir / "trajectory_ops" / "cli.py").write_text("# cli\n", encoding="utf-8")

    def fake_runner(cmd, **_kwargs):
        s = " ".join(str(x) for x in cmd)
        if "-c" in cmd and "file_digest" in s:
            return subprocess.CompletedProcess(cmd, 0, stdout="3.12.7|1|1\n", stderr="")
        if "--preflight-only" in cmd:
            out = json.dumps({"ok": pf_ok, "errors": [] if pf_ok else ["mock_fail"], "warnings": [], "checks": []})
            return subprocess.CompletedProcess(cmd, 0 if pf_ok else 1, stdout=out, stderr="")
        if "systemd-run" in s:
            return subprocess.CompletedProcess(cmd, 0, stdout="Running as unit: test.service\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    return LauncherManager(
        jobs_path=tmp_path / "state" / "jobs.json",
        plans_path=tmp_path / "state" / "plans.json",
        views_path=tmp_path / "state" / "views.json",
        templates_path=tmp_path / "state" / "templates.json",
        alerts_path=tmp_path / "state" / "alerts.jsonl",
        kaggle_pool_path=tmp_path / "pool.json",
        kaggle_repo_dir=kaggle_repo,
        kaggle_tasks_dir=tasks_dir,
        kaggle_output_root=tmp_path / "out_kaggle",
        kaggle_memory_dir=tmp_path / "memory",
        gen2_state_dir=tmp_path / "gen2_state",
        gen2_images_dir=tmp_path / "images",
        disk4_root=tmp_path / "disk4",
        darvin_repo_dir=tmp_path / "darvin_repo",
        darvin_workspace_root=tmp_path,
        darvin_output_root=tmp_path / "out_darvin",
        trajectory_ops_dir=traj_dir,
        secrets_dir=secrets_dir,
        dr_health_fetcher=lambda _u, _t: {"ok": True},
        subprocess_runner=fake_runner,
        clock=lambda: now,
    )


def test_param_schema_and_astra63_helpers() -> None:
    schema = build_param_schema()
    keys = {p["key"] for p in schema}
    required = {
        "model",
        "start_mode",
        "memory_delivery_mode",
        "memory_sources",
        "post_run_auto_u_local",
        "enable_dr",
        "dr_allowed_providers",
        "l1_search_enabled",
        "l2_egress_enabled",
        "asset_allow_remote_fetch",
        "judge_preset",
        "judge_route_mode",
        "subagent_enabled",
        "subagent_model",
        "subagent_route_mode",
        "alt_worker_enabled",
        "alt_worker_model",
        "personal_reserve_credits",
        "gpu_borrow_mode",
        "submission_accounts",
        "allow_main_account_explicit_ack",
    }
    assert required.issubset(keys)
    assert len(schema) >= 60
    assert astra63.valid_quota(100) is True
    assert astra63.valid_quota(-5) is False
    assert astra63.valid_quota(True) is False


def test_catalog_preflight_purity_and_zhitaoz_fail_closed(tmp_path: Path) -> None:
    lm = _make_launcher(tmp_path)
    cat = lm.get_catalog()
    assert "targets" in cat and "param_schema" in cat and "pool_routing_catalog" in cat
    target = next(t for t in cat["targets"] if t["id"] == "kaggle:enveda")
    assert target["line"] == "kaggle"

    # Pure greenfield preflight succeeds
    res, err, st = lm.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:enveda",
            "mode": "manual",
            "overrides": {
                "start_mode": "greenfield",
                "worker": "gpu16",
                "gpus": 1,
                "submission_accounts": ["testacct1"],
            },
        }
    )
    assert st == 200 and err is None and res is not None
    assert res["purity_tag"] in ("greenfield_pure", "pure", "custom_hybrid")
    assert "plan_id" in res and "launch_profile_preview" in res

    # Main account zhitaoz MUST be fail-closed when enable_platform=True without explicit ack
    res_main, err_main, st_main = lm.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:enveda",
            "mode": "manual",
            "overrides": {
                "start_mode": "greenfield",
                "worker": "gpu16",
                "gpus": 1,
                "enable_platform": True,
                "submission_accounts": ["zhitaoz"],
                "allow_main_account_explicit_ack": False,
            },
        }
    )
    assert st_main == 200 and err_main is None and res_main is not None
    assert res_main["can_start"] is False
    guard_chk = next(c for c in res_main["checks"] if c["id"] == "main_account_guard")
    assert guard_chk["status"] == "fail"

    # Template save MUST strip allow_main_account_explicit_ack and mark includes_main_account=True
    saved, serr, sst = lm.save_template(
        {
            "name": "enveda-main",
            "line": "kaggle",
            "target_id": "kaggle:enveda",
            "mode": "manual",
            "values": {
                "enable_platform": True,
                "submission_accounts": ["zhitaoz"],
                "allow_main_account_explicit_ack": True,
            },
        }
    )
    assert sst == 200 and serr is None and saved is not None
    tpl = saved["template"]
    assert tpl["includes_main_account"] is True
    assert "allow_main_account_explicit_ack" not in tpl["values"]

    rendered, rerr = lm.render_template_profile("enveda-main")
    assert rerr is None and rendered is not None
    assert rendered["includes_main_account"] is True


def test_views_templates_alerts_context_reset_and_stop(tmp_path: Path) -> None:
    lm = _make_launcher(tmp_path)
    # Views CRUD
    res, err, st = lm.save_view({"line": "kaggle", "name": "Compact", "keys": ["model", "gpus"]})
    assert st == 200 and err is None and res is not None
    vid = res["by_line"]["kaggle"]["saved_views"][0]["id"]
    assert res["by_line"]["kaggle"]["active_view_id"] == vid
    _, err_bad, st_bad = lm.save_view({"line": "kaggle", "name": "Bad", "keys": ["no_such_param"]})
    assert st_bad == 400 and err_bad == "unknown_param:no_such_param"
    res_del, err_del, st_del = lm.delete_view({"line": "kaggle", "id": vid})
    assert st_del == 200 and err_del is None and res_del["by_line"]["kaggle"]["saved_views"] == []

    # Templates CRUD & validation
    _, terr, tst = lm.save_template(
        {"name": "t-bad", "line": "kaggle", "target_id": "kaggle:unknown", "values": {}}
    )
    assert tst == 400 and terr == "unknown_target_id"
    tsav, terr2, tst2 = lm.save_template(
        {"name": "t-ok", "line": "kaggle", "target_id": "kaggle:enveda", "values": {"gpus": 1}}
    )
    assert tst2 == 200 and terr2 is None
    tid = tsav["template"]["id"]
    tdel, tderr, tdst = lm.delete_template({"id": tid})
    assert tdst == 200 and tderr is None and tdel["templates"] == []

    # Alerts read / mark-all-read
    alerts_file = tmp_path / "state" / "alerts.jsonl"
    alerts_file.parent.mkdir(parents=True, exist_ok=True)
    alerts_file.write_text(
        json.dumps({"event_id": "ev-1", "created_at": 100.0, "message": "done"}) + "\n"
        + json.dumps({"event_id": "ev-2", "created_at": 200.0, "message": "warn"}) + "\n",
        encoding="utf-8",
    )
    al = lm.get_alerts()
    assert al["unread_count"] == 2
    mres, merr, mst = lm.mark_alerts_read({"event_ids": ["ev-1"]})
    assert mst == 200 and merr is None and mres["unread_count"] == 1
    mres2, _, mst2 = lm.mark_alerts_read({"all": True})
    assert mst2 == 200 and mres2["unread_count"] == 0

    # Stop requires confirm=True
    sres, serr, sst = lm.stop_run(run_id="gen2-x", confirm=False)
    assert sst == 400 and sres is None and serr is not None

    # Context-reset status/request/cancel on a live Gen2 run
    g2_dir = tmp_path / "out_kaggle" / "gen2-enveda-live-1"
    _write_json(g2_dir / "LIVE_STATUS.json", {"run_id": "gen2-enveda-live-1", "phase": "research"})
    g2_runs = [{"run_id": "gen2-enveda-live-1", "run_dir": str(g2_dir), "effective_status": "running"}]
    cres, cerr, cst = lm.context_reset(run_id="gen2-enveda-live-1", action="status", gen2_runs=g2_runs)
    assert cst == 200 and cerr is None and cres is not None


def test_launcher_template_cli_list_and_render(tmp_path: Path) -> None:
    lm = _make_launcher(tmp_path)
    lm.save_template(
        {
            "name": "cli-tpl",
            "description": "CLI test template",
            "line": "kaggle",
            "target_id": "kaggle:enveda",
            "values": {"gpus": 1, "submission_accounts": ["zhitaoz"]},
        }
    )
    script = BOARD_ROOT / "scripts" / "launcher_template_cli.py"
    tpl_path = tmp_path / "state" / "templates.json"
    out_list = subprocess.run(
        [sys.executable, str(script), "--templates-path", str(tpl_path), "--list"],
        cwd=str(BOARD_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert out_list.returncode == 0 and "cli-tpl" in out_list.stdout


def test_u_local_revocation_memory_plan_and_version_bound_hook(tmp_path: Path) -> None:
    # 1. U-Local generations + PUBLISH_STATE + CURRENT.json + revocation
    uloc = tmp_path / "out_kaggle" / "gen2-enveda-01.meta" / "u-local"
    gen1 = uloc / "generations" / "gen-0001"
    (gen1 / "TREE.md").parent.mkdir(parents=True, exist_ok=True)
    (gen1 / "TREE.md").write_text("# Tree Next\n## Strategy\nGNN + XGB\n", encoding="utf-8")
    _write_json(
        uloc / "CURRENT.json",
        {
            "schema": U_LOCAL_CURRENT_SCHEMA,
            "generation_id": "gen-0001",
            "generation_rel": "generations/gen-0001",
        },
    )
    _write_json(
        uloc / "PUBLISH_STATE.json",
        {
            "schema": PUBLISH_STATE_SCHEMA,
            "revoked": False,
            "tree_revoked": False,
            "assets_revoked": True,
            "pending_cancelled": False,
        },
    )
    st = resolve_u_local_dir_state(uloc)
    assert st["payload_dir"] == gen1 and st["generation_id"] == "gen-0001"
    assert u_local_part_revoked(st["publish_state"], "assets") is True
    assert u_local_part_revoked(st["publish_state"], "tree") is False

    # Legacy flat layout fallback
    flat = tmp_path / "legacy-ulocal"
    flat.mkdir(parents=True, exist_ok=True)
    (flat / "TREE.md").write_text("# Flat Tree\n", encoding="utf-8")
    st_flat = resolve_u_local_dir_state(flat)
    assert st_flat["payload_dir"] == flat and st_flat["layout"] == "legacy_flat"

    # verify_published_tree_next_candidate rejects revoked tree
    _write_json(
        uloc / "PUBLISH_STATE.json",
        {
            "schema": PUBLISH_STATE_SCHEMA,
            "revoked": False,
            "tree_revoked": True,
            "assets_revoked": False,
            "pending_cancelled": False,
        },
    )
    assert (
        verify_published_tree_next_candidate(
            gen1 / "TREE.md", output_root=tmp_path / "out_kaggle", competition="enveda"
        )
        is None
    )

    # 2. Ruler spec & direction normalization
    assert normalize_trusted_direction(-1) == -1
    assert normalize_trusted_direction("maximize") == 1
    assert normalize_trusted_direction("weird") is None
    ruler = extract_kaggle_ruler_spec({"metric": "rmse", "direction": "minimize"})
    assert ruler["metric"] == "rmse" and ruler["direction"] == -1

    # 3. No implicit latest-relay auto-pick in resolve_memory_plan
    target = {"id": "kaggle:enveda", "line": "kaggle", "slug": "enveda", "competition": "enveda"}
    sp = {"id": "sp0", "tree_path": None}
    sources = [
        {"id": "ulocal:gen2-enveda-01", "kind": "u_local", "tree_path": str(flat / "TREE.md")},
    ]
    plan, err = resolve_memory_plan(
        target=target,
        startpoint=sp,
        resolved={"start_mode": "warm", "memory_delivery_mode": "manual", "memory_sources": []},
        sources=sources,
    )
    assert err is None and plan is not None
    assert plan["selected_sources"] == []

    # 4. Version-bound post-run hook delegates to trajectory_ops.cli post-run-hook
    traj_dir = tmp_path / "trajectory-ops"
    (traj_dir / "trajectory_ops").mkdir(parents=True, exist_ok=True)
    (traj_dir / "pyproject.toml").write_text('[project]\nname = "trajectory-ops"\nversion = "0.2.1"\n', encoding="utf-8")
    (traj_dir / "trajectory_ops" / "cli.py").write_text("print('hook')\n", encoding="utf-8")
    binding = compute_trajectory_ops_version_binding(traj_dir)
    assert binding["trajectory_ops_dir"] == str(traj_dir) and binding["pkg_sha256"]

    cfg = {
        "run_id": "gen2-enveda-02",
        "run_dir": str(tmp_path / "run2"),
        "meta_dir": str(tmp_path / "run2.meta"),
        "attempt_id": "att-1",
        "unit_name": "gen2-enveda-02.service",
        "line": "kaggle",
        "task": "kaggle",
        "target_id": "kaggle:enveda",
        "target_slug": "enveda",
        "trajectory_ops_dir": str(traj_dir),
        "python_path": sys.executable,
        "auto_u_local": True,
        "gen_lock_path": str(tmp_path / "run2.meta" / ".u-local.gen.lock"),
        "launch_context_path": str(tmp_path / "run2.meta" / "u_local_launch.json"),
        "exit_fact_path": str(tmp_path / "run2.meta" / "u_local_exit.json"),
    }
    lctx = build_u_local_launch_context(cfg)
    assert len(lctx["launch_cfg_digest"]) == 64 and compute_launch_cfg_digest(lctx) == lctx["launch_cfg_digest"]
    cfg["launch_cfg_digest"] = lctx["launch_cfg_digest"]
    script_txt = render_post_run_hook_script(cfg)
    assert "trajectory_ops.cli" in script_txt and "post-run-hook" in script_txt and "--config" in script_txt
    assert "lock_busy" in script_txt

    # Runner capabilities probe
    runner = tmp_path / "runner.py"
    runner.write_text("# --profile pool_routing memory_context\n", encoding="utf-8")
    caps = resolve_runner_capabilities(runner)
    assert caps["supports_host_profile"] and caps["supports_pool_routing"] and caps["supports_memory_v2"]
