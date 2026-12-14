"""Targeted tests for ROGII 2 direct_zip Board integration and zhitaoz main-only compliance."""

from __future__ import annotations

import json
from pathlib import Path

from board.benchmarks import canonical_comp_slug
from board.launcher import LauncherManager
from board.launcher.schema import _resolve_task_timeouts
from board.parser import _COMPETITION_PREFIXES
from board.summaries import _TREE_PREFIX_BY_SLUG


def _make_rogii2_task_dir(base: Path) -> Path:
    tdir = base / "rogii2-r1"
    tdir.mkdir(parents=True, exist_ok=True)
    accounts = {"accounts": {"zhitaoz": {"role": "main"}}}
    (tdir / "accounts.json").write_text(json.dumps(accounts), encoding="utf-8")
    platform = {
        "platform_python": "/usr/bin/python3",
        "research_host": "/tmp/rh",
        "accounts_file": str(tdir / "accounts.json"),
        "allowed_accounts": ["zhitaoz"],
        "role": "main",
        "reserve_final": 1,
        "allow_test_account_final": False,
        "submit_timeout_sec": 300,
    }
    (tdir / "platform_config.json").write_text(json.dumps(platform), encoding="utf-8")
    (tdir / "asset_policy.json").write_text(
        json.dumps({"denied_licenses": [], "denied": [], "approved": {}, "automatic": {"enabled": True, "allow_remote_fetch": True, "classes": {"model": {}, "dataset": {}}}}),
        encoding="utf-8",
    )
    (tdir / "rules.md").write_text(
        "# ROGII 2 Rules\nPlatform submission disabled by default.\n",
        encoding="utf-8",
    )
    contract = {
        "competition": "rogii-2-wellbore-curve-tracing",
        "type": "direct_zip",
        "metric": "Curve-PQ",
        "direction": "maximize",
        "validation_root": str(tdir),
        "fixed_split": None,
        "scorer_entrypoint": "score_candidate.py",
        "t0_mount": "t0",
        "t0_entry": "submission.csv.zip",
        "submission_filename": "submission.csv.zip",
        "env_root": "/mnt/zt/local/runtimes/ml-py311-full",
        "auth_mode": "subscription",
        "pi_api": "openai-responses",
        "research_deadline": "2026-12-20T22:30:00Z",
        "submission_deadline": "2026-12-20T23:00:00Z",
        "seal_buffer_sec": 1800,
        "round_id": "rogii2-r1",
        "platform_submissions_disabled": True,
        "online_submit_allowed": False,
        "enable_platform": False,
        "platform_submissions_disabled_reason": "Default online_submit=false for rogii-2-wellbore-curve-tracing (main account zhitaoz only).",
        "account_policy": {
            "accounts": {"zhitaoz": "main"},
            "selected_account": "zhitaoz",
            "reserve_final": 1,
        },
        "gpu": {"min_free_gib": 16, "gpu_count": 1},
        "model": "gpt-6.3-astra",
        "context_window": 272000,
        "vision_input": True,
        "online_tools": ["web_search"],
        "readonly": {},
        "model_budget": {
            "subagent_model": "phanrouter-PR-O-6.2-sol",
            "allowed_models": ["gpt-6.3-astra", "phanrouter-PR-O-6.2-sol", "gpt-6.2-sol"],
            "pricing": {
                "model": "gpt-6.3-astra",
                "context_window": 272000,
                "max_output_tokens": 32768,
                "input_per_million": "0",
                "output_per_million": "0",
                "cached_input_per_million": "0",
                "cache_write_per_million": "0",
            },
        },
        "direct_zip": {"delivery_entrypoint": "validate_rogii2_zip.py", "fold": "b12_holdout_415", "seed": 0},
        "t0_dev_score": 0.0,
    }
    (tdir / "kaggle_contract.json").write_text(json.dumps(contract), encoding="utf-8")
    return tdir


def test_rogii2_slug_timeouts_and_prefixes():
    assert canonical_comp_slug("rogii2") == "rogii-2-wellbore-curve-tracing"
    assert canonical_comp_slug("rogii-wellbore") == "rogii-2-wellbore-curve-tracing"
    assert _resolve_task_timeouts("rogii-2-wellbore-curve-tracing", "kaggle") == {
        "score_timeout": 300,
        "delivery_timeout": 120,
    }
    assert _TREE_PREFIX_BY_SLUG["rogii-2-wellbore-curve-tracing"] == "rogii2"
    assert ("rogii2", "rogii-2-wellbore-curve-tracing") in _COMPETITION_PREFIXES


def test_rogii2_catalog_main_only_and_online_submit_disabled(tmp_path):
    tasks_dir = tmp_path / "gen2-tasks"
    _make_rogii2_task_dir(tasks_dir)

    # Pool contains test accounts that MUST NOT leak into a main-only contract!
    pool_file = tmp_path / "pool.json"
    pool_file.write_text(
        json.dumps(
            {
                "accounts": [
                    {"name": "wangaodi", "owner": "aodiwang", "priority": 1, "enabled": True},
                    {"name": "maqiancheng", "owner": "maqiancheng93", "priority": 2, "enabled": True},
                ]
            }
        ),
        encoding="utf-8",
    )

    svc = LauncherManager(
        kaggle_tasks_dir=tasks_dir,
        kaggle_pool_path=pool_file,
        gen2_state_dir=tmp_path / "gen2-host",
        kaggle_output_root=tmp_path / "kaggle-out",
        darvin_output_root=tmp_path / "darvin-out",
        plans_path=tmp_path / "plans.json",
        jobs_path=tmp_path / "jobs.json",
        gen2_images_dir=tmp_path / "images",
        secrets_dir=tmp_path / "secrets",
    )
    reg = svc._build_internal_registry()
    tid = "kaggle:rogii-2-wellbore-curve-tracing"
    assert tid in reg["targets"]
    t = reg["targets"][tid]

    assert t["competition_type"] == "direct_zip"
    assert t["metric"] == "Curve-PQ"
    assert t["online_submit_enabled"] is False
    assert t["test_account"] is None
    assert t["main_account_locked"] == "zhitaoz"
    assert [a["account"] for a in t["account_pool"]] == ["zhitaoz"]
    assert all(a["role"] == "main" and a["is_main"] for a in t["account_pool"])
    assert t["capabilities"]["platform_submissions_disabled"] is True
    for sp in t["startpoints"]:
        assert sp["test_pool"] is False
        assert sp["account_allowlist"] == ["zhitaoz"]
        assert sp["platform_submissions_disabled"] is True


def test_data_ready_sentinel_preflight_blocks_missing_and_allows_completed(tmp_path):
    tasks_dir = tmp_path / "gen2-tasks"
    tdir = _make_rogii2_task_dir(tasks_dir)
    sentinel = tmp_path / "MIRROR_COMPLETE.json"

    cpath = tdir / "kaggle_contract.json"
    cdoc = json.loads(cpath.read_text(encoding="utf-8"))
    cdoc["data_ready_sentinel"] = str(sentinel)
    cpath.write_text(json.dumps(cdoc), encoding="utf-8")

    # Minimal valid image receipt + fake secrets so only sentinel determines pass/fail
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    (images_dir / "gen2-dev-full-test.json").write_text(
        json.dumps({"tag": "gen2-dev:full", "image_id": "sha256:" + "a" * 64}),
        encoding="utf-8",
    )
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    (secrets_dir / "pi-chatgpt-subscription.json").write_text("{}", encoding="utf-8")
    (secrets_dir / "rsi-lab-kaggle-provider.env").write_text(
        "RSI_MODEL_BASE_URL=http://127.0.0.1:4000\nRSI_MODEL_API_KEY=dummy\n",
        encoding="utf-8",
    )
    (secrets_dir / "rsi-lab-provider.env").write_text("TAVILY_API_KEY=dummy\n", encoding="utf-8")

    svc = LauncherManager(
        kaggle_tasks_dir=tasks_dir,
        kaggle_pool_path=tmp_path / "missing-pool.json",
        gen2_state_dir=tmp_path / "gen2-host",
        kaggle_output_root=tmp_path / "kaggle-out",
        darvin_output_root=tmp_path / "darvin-out",
        plans_path=tmp_path / "plans.json",
        jobs_path=tmp_path / "jobs.json",
        gen2_images_dir=images_dir,
        secrets_dir=secrets_dir,
    )
    # Stub Host preflight to isolate Board preflight sentinel gate
    svc._run_host_preflight = lambda **_kw: {
        "ok": True, "errors": [], "warnings": [], "purity_tag": "warm_carryover", "mounted_readonly_files": []
    }
    svc._script_supports_profile_flag = lambda _p: True

    payload = {
        "line": "kaggle",
        "target_id": "kaggle:rogii-2-wellbore-curve-tracing",
        "mode": "default",
        "overrides": {"worker": "gpu16"},
    }

    # 1. Missing sentinel -> can_start=False with data_ready_sentinel fail check
    rec_missing, err, status = svc._resolve_plan(payload)
    assert status == 200 and err is None and rec_missing is not None
    assert rec_missing["can_start"] is False
    s_checks = [c for c in rec_missing["public_plan"]["checks"] if c["id"] == "data_ready_sentinel"]
    assert len(s_checks) == 1 and s_checks[0]["status"] == "fail"
    assert "data_ready_sentinel_missing" in s_checks[0]["detail"]

    # 2. Incomplete status in sentinel JSON -> can_start=False
    sentinel.write_text(json.dumps({"status": "copying"}), encoding="utf-8")
    rec_copying, err, status = svc._resolve_plan(payload)
    assert status == 200 and err is None and rec_copying is not None
    assert rec_copying["can_start"] is False
    s_checks = [c for c in rec_copying["public_plan"]["checks"] if c["id"] == "data_ready_sentinel"]
    assert len(s_checks) == 1 and s_checks[0]["status"] == "fail"

    # 3. Completed sentinel JSON -> data_ready_sentinel passes
    sentinel.write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    rec_ok, err, status = svc._resolve_plan(payload)
    assert status == 200 and err is None and rec_ok is not None
    s_checks = [c for c in rec_ok["public_plan"]["checks"] if c["id"] == "data_ready_sentinel"]
    assert len(s_checks) == 1 and s_checks[0]["status"] == "pass"

