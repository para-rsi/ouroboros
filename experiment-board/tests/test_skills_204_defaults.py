"""Tests for rsi-skills-2.0.4 defaults, RSI_SKILLS_DIR / launcher rollback to 2.0.2, and HTTP API schema."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.request

import pytest

from board.cache import BoardStateStore
from board.config import BoardConfig, DEFAULT_SKILLS_DIRS, resolve_default_skills_dir
from board.launcher import schema as S, store as ST
from board.server import create_server

BOARD_ROOT = Path(__file__).resolve().parents[1]
RSA_CONTRACT = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/packaging/board_contract.v1.json")


def test_default_skills_204_and_rollback_resolution(monkeypatch) -> None:
    monkeypatch.delenv("RSI_SKILLS_DIR", raising=False)
    assert DEFAULT_SKILLS_DIRS["kaggle"] == Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.4/skills")
    assert DEFAULT_SKILLS_DIRS["darvin"] == Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.1/skills")
    assert resolve_default_skills_dir("kaggle") == Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.4/skills")
    assert resolve_default_skills_dir("darvin") == Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.1/skills")

    # RSI_SKILLS_DIR rolls back Kaggle cleanly without disturbing Darvin's 2.0.1
    for env_val in (
        "rsi-skills-2.0.2",
        "/mnt/zt/disk4/runtimes/rsi-skills-2.0.2",
        "/mnt/zt/disk4/runtimes/rsi-skills-2.0.2/skills",
    ):
        monkeypatch.setenv("RSI_SKILLS_DIR", env_val)
        assert resolve_default_skills_dir("kaggle") == Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.2/skills")
        assert resolve_default_skills_dir("darvin") == Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.1/skills")

    # Explicit override wins over env
    assert resolve_default_skills_dir("kaggle", override=Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.4")) == Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.4/skills")

    # P1-2: invalid RSI_SKILLS_DIR or invalid explicit override must NOT silently fall back to 2.0.4
    monkeypatch.setenv("RSI_SKILLS_DIR", "rsi-skills-2.0.22")
    assert resolve_default_skills_dir("kaggle") is None
    assert resolve_default_skills_dir("darvin") == Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.1/skills")
    assert resolve_default_skills_dir("kaggle", frozen_dir=Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.2/skills")) == Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.2/skills")
    monkeypatch.delenv("RSI_SKILLS_DIR", raising=False)
    assert resolve_default_skills_dir("kaggle", override=Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.22")) is None


def test_p1_1_env_skills_dir_propagated_to_runner_extra_argv_and_resume_preserves_frozen(monkeypatch) -> None:
    host = ST.LauncherHostMixin()
    target = {"line": "kaggle", "runner_kind": "kaggle_gen2"}

    # Unset env + empty UI override -> no explicit CLI flag
    monkeypatch.delenv("RSI_SKILLS_DIR", raising=False)
    assert host._build_runner_extra_argv(
        target=target,
        startpoint={},
        resume_target=None,
        resolved={"start_mode": "warm", "default_skills": True, "default_skills_dir": ""},
    ) == []

    # Valid RSI_SKILLS_DIR + empty UI override on new launch -> explicit --default-skills-dir for preflight/systemd-run parity
    monkeypatch.setenv("RSI_SKILLS_DIR", "rsi-skills-2.0.2")
    assert host._build_runner_extra_argv(
        target=target,
        startpoint={},
        resume_target=None,
        resolved={"start_mode": "warm", "default_skills": True, "default_skills_dir": ""},
    ) == ["--default-skills-dir", "/mnt/zt/disk4/runtimes/rsi-skills-2.0.2/skills"]

    # Explicit UI override still wins over RSI_SKILLS_DIR
    assert host._build_runner_extra_argv(
        target=target,
        startpoint={},
        resume_target=None,
        resolved={"start_mode": "warm", "default_skills": True, "default_skills_dir": "/mnt/zt/disk4/runtimes/rsi-skills-2.0.4/skills"},
    ) == ["--default-skills-dir", "/mnt/zt/disk4/runtimes/rsi-skills-2.0.4/skills"]

    # Resume preserves frozen skills dir priority (does not inject RSI_SKILLS_DIR over frozen launch policy)
    assert host._build_runner_extra_argv(
        target=target,
        startpoint={},
        resume_target={"run_id": "gen2-frozen-run"},
        resolved={"start_mode": "resume", "default_skills": True, "default_skills_dir": ""},
    ) == []
    assert host._build_runner_extra_argv(
        target=target,
        startpoint={},
        resume_target=None,
        resolved={"start_mode": "resume", "default_skills": True, "default_skills_dir": ""},
    ) == []

    # --no-default-skills still disables default skills cleanly even with RSI_SKILLS_DIR set
    assert host._build_runner_extra_argv(
        target=target,
        startpoint={},
        resume_target=None,
        resolved={"start_mode": "warm", "default_skills": False, "default_skills_dir": ""},
    ) == ["--no-default-skills"]

    # Invalid RSI_SKILLS_DIR is forwarded to runner preflight so typo errors fail closed instead of falling back silently
    monkeypatch.setenv("RSI_SKILLS_DIR", "rsi-skills-2.0.22")
    assert host._build_runner_extra_argv(
        target=target,
        startpoint={},
        resume_target=None,
        resolved={"start_mode": "warm", "default_skills": True, "default_skills_dir": ""},
    ) == ["--default-skills-dir", "rsi-skills-2.0.22"]


def test_board_contract_json_sync_and_launcher_rollback_option() -> None:
    board_contract = json.loads((BOARD_ROOT / "board" / "contracts" / "board_contract.v1.json").read_text(encoding="utf-8"))
    assert board_contract["skills"]["default_skills_dir_by_line"]["kaggle-live"] == "/mnt/zt/disk4/runtimes/rsi-skills-2.0.4/skills"
    assert board_contract["skills"]["default_skills_dir_by_line"]["rsi-research"] == "/mnt/zt/disk4/runtimes/rsi-skills-2.0.4/skills"
    if RSA_CONTRACT.is_file():
        assert board_contract == json.loads(RSA_CONTRACT.read_text(encoding="utf-8"))

    schema_by_key = {p["key"]: p for p in S.build_param_schema()}
    dsd = schema_by_key["default_skills_dir"]
    assert dsd["default"] == ""
    opt_vals = [o["value"] for o in dsd["options"]]
    assert "" in opt_vals
    assert "/mnt/zt/disk4/runtimes/rsi-skills-2.0.4/skills" in opt_vals
    assert "/mnt/zt/disk4/runtimes/rsi-skills-2.0.2/skills" in opt_vals

    assert S._coerce_param(dsd, "/mnt/zt/disk4/runtimes/rsi-skills-2.0.2/skills") == "/mnt/zt/disk4/runtimes/rsi-skills-2.0.2/skills"
    with pytest.raises(ValueError, match="invalid_option:default_skills_dir"):
        S._coerce_param(dsd, "/tmp/unapproved-skills")

    inactive = S._compute_inactive_param_keys({"line": "kaggle", "runner_kind": "kaggle_gen2"}, {"default_skills": False}, {})
    assert "default_skills_dir" in inactive

    host = ST.LauncherHostMixin()
    argv_rb = host._build_runner_extra_argv(
        target={"line": "kaggle", "runner_kind": "kaggle_gen2"},
        startpoint={},
        resume_target=None,
        resolved={"default_skills": True, "default_skills_dir": "/mnt/zt/disk4/runtimes/rsi-skills-2.0.2/skills"},
    )
    assert argv_rb == ["--default-skills-dir", "/mnt/zt/disk4/runtimes/rsi-skills-2.0.2/skills"]
    argv_off = host._build_runner_extra_argv(
        target={"line": "kaggle", "runner_kind": "kaggle_gen2"},
        startpoint={},
        resume_target=None,
        resolved={"default_skills": False, "default_skills_dir": "/mnt/zt/disk4/runtimes/rsi-skills-2.0.2/skills"},
    )
    assert argv_off == ["--no-default-skills"]


def test_board_http_catalog_exposes_skills_204_rollback_option(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cfg = BoardConfig(
        host="127.0.0.1",
        port=0,
        roots=[str(tmp_path / "gen1")],
        gen2_roots=[str(tmp_path / "gen2")],
        gen2_state_dir=tmp_path / "gen2_state",
        darvin_repo_dir=tmp_path / "darvin_repo",
        darvin_runs_dirs=[str(tmp_path / "darvin_runs")],
        rsi_research_dir=tmp_path / "rsi_research",
        portfolio_dir=tmp_path / "portfolio",
        competition_memory_dir=tmp_path / "memory",
        egguo_registry_path=tmp_path / "egguo_missing.json",
        benchmark_cache_path=cache / "kaggle_live.json",
        standings_history_path=cache / "standings.jsonl",
        summary_cache_path=cache / "summaries.json",
        run_summary_cache_path=cache / "run_summaries.json",
        harvest_jobs_path=cache / "harvest_jobs.json",
        harvest_staging_dir=cache / "harvest_staging",
        launcher_jobs_path=cache / "launcher_jobs.json",
        launcher_plans_path=cache / "launcher_plans.json",
        launcher_views_path=cache / "launcher_views.json",
        launcher_templates_path=cache / "launcher_templates.json",
        launcher_alerts_path=cache / "launcher_alerts.jsonl",
        kaggle_tasks_dir=tmp_path / "tasks",
        kaggle_output_root=tmp_path / "kaggle_out",
        darvin_output_root=tmp_path / "darvin_out",
        enable_live_kaggle=False,
        enable_auto_summary=False,
    )
    store = BoardStateStore(cfg)
    srv = create_server(cfg, store)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/launcher/catalog", timeout=10) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))
        by_key = {p["key"]: p for p in body["param_schema"]}
        assert "default_skills_dir" in by_key
        assert any(o["value"] == "/mnt/zt/disk4/runtimes/rsi-skills-2.0.2/skills" for o in by_key["default_skills_dir"]["options"])
        assert "2.0.4" in by_key["default_skills"]["help"]
    finally:
        srv.shutdown()
        srv.server_close()
