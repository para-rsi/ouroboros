"""Consolidated regression & boundary tests for Kaggle dynamic GPU borrow, wide-tier thresholds, and concurrency."""

from __future__ import annotations

import json
from pathlib import Path

from board.launcher import LauncherManager, _PARAM_BY_KEY, build_param_schema
from board.launcher.schema import _summarize_4016_borrow_pool
from tests.test_launcher import _build_fixture_env


def _sample_machines_no_60g_empty() -> list[dict]:
    """Cluster snapshot where NO host has an empty >=60G card (only busy/idle-serving cards)."""
    return [
        {
            "machine_id": "local",
            "name": "GPU16",
            "status": "online",
            "gpu_total": 4,
            "gpu_busy": 4,
            "memory_used_gb": 120,
            "memory_total_gb": 256,
            "gpus": [
                {"index": 0, "name": "A100-80GB", "memory_total_mb": 81920, "memory_used_mb": 50000},
                {"index": 1, "name": "A100-80GB", "memory_total_mb": 81920, "memory_used_mb": 50000},
                {"index": 2, "name": "A100-80GB", "memory_total_mb": 81920, "memory_used_mb": 0},  # bad card
                {"index": 3, "name": "A100-80GB", "memory_total_mb": 81920, "memory_used_mb": 45000},
            ],
        },
        {
            "machine_id": "gpu81",
            "name": "GPU81",
            "status": "online",
            "gpu_total": 4,
            "gpu_busy": 4,
            "memory_used_gb": 100,
            "memory_total_gb": 256,
            "gpus": [
                {"index": 0, "name": "A100-80GB", "memory_total_mb": 81920, "memory_used_mb": 39500},
                {"index": 1, "name": "A100-80GB", "memory_total_mb": 81920, "memory_used_mb": 39500},
            ],
        },
    ]


def test_schema_and_catalog_capabilities_kaggle_vs_darvin(tmp_path: Path) -> None:
    schema = build_param_schema()
    assert "gpu_borrow_mode" in _PARAM_BY_KEY
    assert "gpu_borrow_allow_idle_serving" in _PARAM_BY_KEY
    bm = _PARAM_BY_KEY["gpu_borrow_mode"]
    bi = _PARAM_BY_KEY["gpu_borrow_allow_idle_serving"]
    assert bm["group"] == "compute_gpu" and bm["tier"] == "essential" and bm["default"] == "dedicated"
    assert bi["group"] == "compute_gpu" and bi["tier"] == "essential" and bi["default"] is False
    assert [o["value"] for o in bm["options"]] == ["dedicated", "cpu_dynamic_borrow"]

    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]
    cat = mgr.get_catalog()
    targets = {t["id"]: t for t in cat["targets"]}

    k_targets = [t for t in targets.values() if t["line"] == "kaggle"]
    d_targets = [t for t in targets.values() if t["line"] == "darvin"]
    assert k_targets and d_targets

    for kt in k_targets:
        assert kt["capabilities"]["supports_dynamic_gpu_borrow"] is True
        assert "gpu_borrow_mode" in kt["supported_params"]
        assert "gpu_borrow_allow_idle_serving" in kt["supported_params"]
        assert kt["defaults"]["gpu_borrow_mode"] == "dedicated"
        assert kt["defaults"]["gpu_borrow_allow_idle_serving"] is False

    for dt in d_targets:
        assert dt["capabilities"]["supports_dynamic_gpu_borrow"] is False
        assert "本机专用 GPU" in str(dt["capabilities"].get("dynamic_gpu_borrow_reason") or "")
        assert "gpu_borrow_mode" not in dt["supported_params"]
        assert "gpu_borrow_allow_idle_serving" not in dt["supported_params"]


def test_kaggle_cpu_dynamic_borrow_preflight_passes_without_60g_empty_and_dedicated_regression_free(
    tmp_path: Path,
) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]
    machines = _sample_machines_no_60g_empty()

    # 1. Pure-CPU + dynamic borrow with allow_idle_serving=True passes without any >=60G empty card
    plan_cpu, err, code = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "mode": "default",
            "overrides": {
                "gpu_borrow_mode": "cpu_dynamic_borrow",
                "gpu_borrow_allow_idle_serving": True,
                "worker": "gpu16",
            },
        },
        machines=machines,
        cockpit_available=True,
    )
    assert code == 200 and err is None and plan_cpu is not None
    assert plan_cpu["can_start"] is True
    assert plan_cpu["summary"]["fail"] == 0

    prof_res = plan_cpu["launch_profile_preview"]["resources"]
    assert prof_res["gpu_borrow_mode"] == "cpu_dynamic_borrow"
    assert prof_res["gpu_borrow_allow_idle_serving"] is True
    assert prof_res["gpu_enabled"] is False
    assert prof_res["gpus"] == 0
    assert prof_res["gpu_indices"] is None

    # Whole-GPU-only fields marked inactive in resolved_params; min_free_gib stays active at wide-tier 12 GiB default
    resolved_keys = {p["key"] for p in plan_cpu["resolved_params"]}
    assert "gpu_borrow_mode" in resolved_keys
    assert "gpu_borrow_allow_idle_serving" in resolved_keys
    assert "gpus" not in resolved_keys
    assert "gpu_indices" not in resolved_keys
    assert "min_free_gib" in resolved_keys
    assert prof_res["min_free_gib"] == 12.0

    gpu_chk = next(c for c in plan_cpu["checks"] if c["id"] == "gpu_capacity")
    assert gpu_chk["status"] == "pass"
    assert "纯 CPU 起主容器" in gpu_chk["label"]
    assert "allow_idle_serving=true" in gpu_chk["detail"]
    assert "4016 集群概况" in gpu_chk["detail"]

    # 2. Dedicated mode with allow_idle_serving=False keeps 0 regression & emits default dedicated profile
    plan_ded, err_d, code_d = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "mode": "default",
            "overrides": {"worker": "auto"},
        },
        machines=machines,
        cockpit_available=True,
    )
    assert code_d == 200 and err_d is None and plan_ded is not None
    ded_res = plan_ded["launch_profile_preview"]["resources"]
    assert ded_res["gpu_borrow_mode"] == "dedicated"
    assert ded_res["gpu_borrow_allow_idle_serving"] is False
    assert ded_res["gpu_enabled"] is True
    assert ded_res["gpus"] == 1


def test_darvin_targets_fail_closed_400_on_dynamic_borrow_and_omit_keys_from_profile(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]
    darvin_ids = [t["id"] for t in mgr.get_catalog()["targets"] if t["line"] == "darvin"]
    assert "darvin:ppt322" in darvin_ids and "darvin:word_delivery" in darvin_ids

    for target_id in darvin_ids:
        # Default preflight succeeds and does NOT leak new keys into frozen v0.1.2 Darvin profile
        ok_plan, ok_err, ok_code = mgr.preflight(
            {"line": "darvin", "target_id": target_id, "mode": "default"}
        )
        assert ok_code == 200 and ok_err is None and ok_plan is not None, f"{target_id}: {ok_err}"
        d_res = ok_plan["launch_profile_preview"]["resources"]
        assert "gpu_borrow_mode" not in d_res
        assert "gpu_borrow_allow_idle_serving" not in d_res

        # Passing cpu_dynamic_borrow -> 400 fail-closed
        p1, e1, c1 = mgr.preflight(
            {
                "line": "darvin",
                "target_id": target_id,
                "mode": "default",
                "overrides": {"gpu_borrow_mode": "cpu_dynamic_borrow"},
            }
        )
        assert p1 is None and c1 == 400 and "dynamic_gpu_borrow_not_supported" in str(e1)

        # Passing gpu_borrow_allow_idle_serving=True -> 400 fail-closed
        p2, e2, c2 = mgr.preflight(
            {
                "line": "darvin",
                "target_id": target_id,
                "mode": "manual",
                "values": {"gpu_borrow_allow_idle_serving": True},
            }
        )
        assert p2 is None and c2 == 400 and "dynamic_gpu_borrow_not_supported" in str(e2)


def test_named_templates_save_load_render_and_legacy_compat(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    # 1. Save a Kaggle template with cpu_dynamic_borrow + allow_idle_serving=True (including gpus=0)
    saved, err, code = mgr.save_template(
        {
            "name": "kaggle-cpu-borrow-h3",
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "mode": "manual",
            "values": {
                "gpu_borrow_mode": "cpu_dynamic_borrow",
                "gpu_borrow_allow_idle_serving": True,
                "gpus": 0,
                "worker": "gpu16",
            },
            "overrides": {
                "gpu_borrow_mode": "cpu_dynamic_borrow",
                "gpu_borrow_allow_idle_serving": True,
            },
        }
    )
    assert code == 200 and err is None and saved is not None

    rendered, r_err = mgr.render_template_profile("kaggle-cpu-borrow-h3")
    assert r_err is None and rendered is not None
    r_res = rendered["profile"]["resources"]
    assert r_res["gpu_borrow_mode"] == "cpu_dynamic_borrow"
    assert r_res["gpu_borrow_allow_idle_serving"] is True
    assert r_res["gpu_enabled"] is False
    assert r_res["gpus"] == 0

    # 2. Legacy saved template (without new keys) renders cleanly with dedicated + False defaults
    saved_old, err_old, code_old = mgr.save_template(
        {
            "name": "kaggle-legacy-dedicated",
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "mode": "default",
            "values": {},
            "overrides": {"worker": "auto"},
        }
    )
    assert code_old == 200 and err_old is None and saved_old is not None
    rend_old, r_old_err = mgr.render_template_profile("kaggle-legacy-dedicated")
    assert r_old_err is None and rend_old is not None
    assert rend_old["profile"]["resources"]["gpu_borrow_mode"] == "dedicated"
    assert rend_old["profile"]["resources"]["gpu_borrow_allow_idle_serving"] is False

    # 3. Saving Darvin template with dynamic borrow keys is rejected (400 fail-closed)
    bad_d, bad_err, bad_code = mgr.save_template(
        {
            "name": "darvin-bad-borrow",
            "line": "darvin",
            "target_id": "darvin:ppt322",
            "mode": "default",
            "overrides": {"gpu_borrow_mode": "cpu_dynamic_borrow"},
        }
    )
    assert bad_d is None and bad_code == 400 and bad_err is not None


def test_launcher_template_cli_renders_dynamic_borrow_profile(tmp_path: Path, monkeypatch, capsys) -> None:
    import scripts.launcher_template_cli as tpl_cli

    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]
    saved, err, code = mgr.save_template(
        {
            "name": "cli-cpu-borrow",
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "mode": "manual",
            "values": {
                "gpu_borrow_mode": "cpu_dynamic_borrow",
                "gpu_borrow_allow_idle_serving": True,
                "worker": "gpu16",
            },
            "overrides": {
                "gpu_borrow_mode": "cpu_dynamic_borrow",
                "gpu_borrow_allow_idle_serving": True,
            },
        }
    )
    assert code == 200 and err is None and saved is not None

    monkeypatch.setattr(tpl_cli, "_build_manager", lambda _p=None: mgr)
    out_file = tmp_path / "rendered_profile.json"
    rc = tpl_cli.main(["--render-profile", "cli-cpu-borrow", "--out", str(out_file), "--no-color"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["resources"]["gpu_borrow_mode"] == "cpu_dynamic_borrow"
    assert doc["resources"]["gpu_borrow_allow_idle_serving"] is True
    assert doc["resources"]["gpu_enabled"] is False
    assert doc["resources"]["gpus"] == 0
    assert json.loads(out_file.read_text(encoding="utf-8"))["resources"]["gpu_borrow_mode"] == "cpu_dynamic_borrow"


def test_p1_4_old_profile_snapshot_resume_omits_default_borrow_keys_and_rejects_non_default(
    tmp_path: Path,
) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    run_id = "gen2-ntl-oldprof-20261208-0303"
    run_dir = mgr.kaggle_output_root / run_id
    snap_dir = run_dir / "_host_snapshot"
    snap_scripts = snap_dir / "scripts"
    snap_profile_dir = snap_dir / "integrations" / "gen2_thin"
    snap_scripts.mkdir(parents=True)
    snap_profile_dir.mkdir(parents=True)
    (run_dir / "public-config").mkdir(parents=True)

    # Old frozen snapshot whose gen2_run.py supports --profile, but profile.py rejects unknown dynamic borrow keys!
    (snap_profile_dir / "profile.py").write_text(
        '_RESOURCES_KEYS = frozenset({"worker", "gpu_enabled", "gpus", "gpu_indices", "min_free_gib"})\n',
        encoding="utf-8",
    )
    snap_script = snap_scripts / "gen2_run.py"
    snap_script.write_text(
        "#!/usr/bin/env python3\n"
        "import argparse, json, sys\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--profile')\n"
        "p.add_argument('--preflight-only', action='store_true')\n"
        "p.add_argument('--no-default-skills', action='store_true')\n"
        "args, _ = p.parse_known_args()\n"
        "doc = json.loads(open(args.profile).read())\n"
        "res = doc.get('resources') or {}\n"
        "if 'gpu_borrow_mode' in res or 'gpu_borrow_allow_idle_serving' in res:\n"
        "    print(json.dumps({'ok': False, 'errors': ['unknown keys in resources: gpu_borrow_mode'], 'warnings': [], 'purity_tag': 'resume'}))\n"
        "    sys.exit(1)\n"
        "print(json.dumps({'ok': True, 'errors': [], 'warnings': [], 'purity_tag': 'resume', 'mounted_readonly_files': [], 'opening_md_preview': 'ok'}))\n",
        encoding="utf-8",
    )
    snap_script.chmod(0o755)

    priv_dir = mgr.gen2_state_dir / run_id
    priv_dir.mkdir(parents=True)
    (priv_dir / "RUN.json").write_text(
        json.dumps({
            "run_id": run_id,
            "run_path": str(run_dir),
            "host": "gpu03",
            "phase": "research",
            "session_id": "sess-oldprof",
            "writer_exited_at": 1796500000.0,
            "box_stopped": True,
            "host_snapshot": {"snapshot_path": str(snap_dir)},
        }),
        encoding="utf-8",
    )
    (priv_dir / "LAUNCH_POLICY.json").write_text(
        json.dumps({
            "worker": "gpu03",
            "auth_mode": "subscription",
            "image_profile": "full",
            "thinking": "high",
            "gpu": True,
            "gpus": 1,
            "gpu_indices": [6],
        }),
        encoding="utf-8",
    )
    (priv_dir / "JUDGE.json").write_text(
        json.dumps({"task": "kaggle", "kaggle": {"competition": "name-that-llm"}}),
        encoding="utf-8",
    )

    # 1. Default dedicated resume omits gpu_borrow_mode & gpu_borrow_allow_idle_serving -> passes old snapshot!
    pf_ok, err_ok, code_ok = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"start_mode": "resume", "resume_run_id": run_id},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code_ok == 200 and err_ok is None and pf_ok is not None
    assert pf_ok["can_start"] is True, pf_ok["checks"]
    res_block = pf_ok["launch_profile_preview"]["resources"]
    assert "gpu_borrow_mode" not in res_block
    assert "gpu_borrow_allow_idle_serving" not in res_block

    # 2. Manual resume with untouched default values does NOT trigger false resume_policy_drift (P2-4)
    cat_target = next(t for t in mgr.get_catalog()["targets"] if t["id"] == "kaggle:name-that-llm")
    untouched_vals = dict(cat_target["defaults"])
    untouched_vals["start_mode"] = "resume"
    untouched_vals["resume_run_id"] = run_id
    pf_man, err_man, code_man = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "mode": "manual",
            "values": untouched_vals,
            "overrides": {"start_mode": "resume", "resume_run_id": run_id},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code_man == 200 and err_man is None and pf_man is not None
    assert pf_man["can_start"] is True, pf_man["checks"]
    assert not any(c["id"] == "resume_policy_drift" for c in pf_man["checks"])

    # 3. Forcing non-default dynamic borrow against old snapshot fails closed (400)
    p_bad1, e_bad1, c_bad1 = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {
                "start_mode": "resume",
                "resume_run_id": run_id,
                "gpu_borrow_mode": "cpu_dynamic_borrow",
            },
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert p_bad1 is None and c_bad1 == 400 and "snapshot_unsupported_dynamic_gpu_borrow" in str(e_bad1)

    p_bad2, e_bad2, c_bad2 = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {
                "start_mode": "resume",
                "resume_run_id": run_id,
                "gpu_borrow_allow_idle_serving": True,
            },
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert p_bad2 is None and c_bad2 == 400 and "snapshot_unsupported_dynamic_gpu_borrow" in str(e_bad2)


def test_p2_1_cockpit_offline_warns_and_pool_summary_wide_tier_three_tiers_and_hard_rejects(
    tmp_path: Path,
) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    # 1. Cockpit 4016 offline -> cpu_dynamic_borrow gpu_capacity MUST be warn (not pass)
    plan_off, err_off, code_off = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "mode": "default",
            "overrides": {"gpu_borrow_mode": "cpu_dynamic_borrow", "worker": "gpu16"},
        },
        machines=[],
        cockpit_available=False,
    )
    assert code_off == 200 and err_off is None and plan_off is not None
    gpu_chk = next(c for c in plan_off["checks"] if c["id"] == "gpu_capacity")
    assert gpu_chk["status"] == "warn"

    # 2. Pool summary classifies 3 tiers (纯空 / 自用 / 他人) and rejects bad card #2, out-of-pool gpu224, orphan VRAM, high util, low free, crowded procs
    machines = [
        {
            "machine_id": "local",
            "name": "GPU16",
            "status": "online",
            "gpus": [
                {"index": 0, "memory_total_mb": 81920, "memory_used_mb": 500, "utilization_pct": 0, "processes": []},
                {"index": 1, "memory_total_mb": 81920, "memory_used_mb": 2048, "utilization_pct": 0, "processes": []},
                {"index": 2, "memory_total_mb": 81920, "memory_used_mb": 0, "utilization_pct": 0, "processes": []},  # bad card #2
                {"index": 3, "memory_total_mb": 81920, "memory_used_mb": 81920 - 12 * 1024, "utilization_pct": 64, "processes": [{"owner": "zengzhitao", "used_memory_mb": 69000}]},
                {"index": 4, "memory_total_mb": 81920, "memory_used_mb": 20000, "utilization_pct": 65, "processes": [{"owner": "zengzhitao", "used_memory_mb": 20000}]},
                {"index": 5, "memory_total_mb": 81920, "memory_used_mb": 81920 - int(11.9 * 1024), "utilization_pct": 10, "processes": [{"owner": "zengzhitao", "used_memory_mb": 69000}]},
                {"index": 6, "memory_total_mb": 81920, "memory_used_mb": 20000, "utilization_pct": 10, "processes": [{"owner": "zengzhitao"} for _ in range(4)]},
                {"index": 7, "memory_total_mb": 81920, "memory_used_mb": 40960, "utilization_pct": 20, "processes": [{"owner": "", "user": "root"}]},
            ],
        },
        {
            "machine_id": "gpu224",
            "name": "GPU224",
            "status": "online",
            "gpus": [{"index": 0, "memory_total_mb": 24576, "memory_used_mb": 0, "utilization_pct": 0, "busy": False}],
        },
    ]
    summary = _summarize_4016_borrow_pool(machines)
    assert "80G 借卡池 7 卡有效" in summary
    assert "纯空卡 1 张" in summary
    assert "自用可拼 1 张" in summary
    assert "他人可拼 1 张" in summary
    assert "不可拼/忙卡 4 张" in summary

    # 3. Missing `processes` details -> used>=2G / busy cards fail-closed as 不可拼
    stripped_machines = [
        {
            "machine_id": "gpu81",
            "name": "GPU81",
            "status": "online",
            "gpus": [
                {"index": 0, "memory_total_mb": 81920, "memory_used_mb": 100, "utilization_pct": 0, "busy": False},
                {"index": 1, "memory_total_mb": 81920, "memory_used_mb": 39500, "utilization_pct": 0, "busy": True},
                {"index": 2, "memory_total_mb": 81920, "memory_used_mb": 3000, "utilization_pct": 0, "busy": False},
            ],
        }
    ]
    stripped_sum = _summarize_4016_borrow_pool(stripped_machines)
    assert "纯空卡 1 张" in stripped_sum
    assert "自用可拼 0 张" in stripped_sum
    assert "他人可拼 0 张" in stripped_sum
    assert "不可拼/忙卡 2 张" in stripped_sum
    assert "2 张缺进程明细已按不可拼 fail-closed" in stripped_sum


def test_preflight_wide_tier_min_free_and_concurrency_bounds(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    # Wide-tier capabilities exposed on Kaggle targets
    cat = mgr.get_catalog()
    k_target = next(t for t in cat["targets"] if t["line"] == "kaggle")
    caps = k_target["capabilities"]
    assert (caps["borrow_min_free_large_gib"], caps["borrow_min_free_small_gib"], caps["borrow_large_gpu_threshold_gib"], caps["borrow_max_util_pct"]) == (12.0, 8.0, 40.0, 65.0)
    assert k_target["defaults"]["gpu_borrow_max_concurrent_jobs"] == 1
    assert "gpu_borrow_max_concurrent_jobs" in k_target["supported_params"]

    # cpu_dynamic_borrow defaults to 12 GiB on any CPU host, accepts 8.0 GiB, rejects 7.9 GiB
    for cpu_host in ("gpu16", "gpu224"):
        p_def, err_def, c_def = mgr.preflight(
            {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"gpu_borrow_mode": "cpu_dynamic_borrow", "worker": cpu_host}},
            machines=fx["machines"], cockpit_available=True,
        )
        assert c_def == 200 and err_def is None and p_def is not None and p_def["can_start"] is True
        assert p_def["launch_profile_preview"]["resources"]["min_free_gib"] == 12.0
        assert p_def["launch_profile_preview"]["resources"]["gpu_borrow_max_concurrent_jobs"] == 1

    p_8, err_8, c_8 = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"gpu_borrow_mode": "cpu_dynamic_borrow", "worker": "gpu16", "min_free_gib": 8.0}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert c_8 == 200 and err_8 is None and p_8 is not None and p_8["can_start"] is True
    assert p_8["launch_profile_preview"]["resources"]["min_free_gib"] == 8.0

    p_low, err_low, c_low = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"gpu_borrow_mode": "cpu_dynamic_borrow", "worker": "gpu16", "min_free_gib": 7.9}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert c_low == 200 and err_low is None and p_low is not None and p_low["can_start"] is False
    assert any(c["id"] == "gpu_borrow_min_free_floor" and c["status"] == "fail" for c in p_low["checks"])

    # Dedicated mode keeps contract floor >=16 GiB and rejects concurrency > 1
    p_ded_low, _, c_dl = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"gpu_borrow_mode": "dedicated", "worker": "auto", "min_free_gib": 12}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert c_dl == 200 and p_ded_low is not None and p_ded_low["can_start"] is False
    assert any(c["id"] == "gpu_min_free_contract" and c["status"] == "fail" for c in p_ded_low["checks"])

    # Valid concurrency 2/4/8 pass; invalid 0/9/-1/2.5/True fail closed with 400
    for n in (2, 4, 8):
        p_ok, err_ok, c_ok = mgr.preflight(
            {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"gpu_borrow_mode": "cpu_dynamic_borrow", "gpu_borrow_max_concurrent_jobs": n}},
            machines=fx["machines"], cockpit_available=True,
        )
        assert c_ok == 200 and err_ok is None and p_ok is not None and p_ok["can_start"] is True
        assert p_ok["launch_profile_preview"]["resources"]["gpu_borrow_max_concurrent_jobs"] == n

    for bad_val in (0, 9, -1, 2.5, True):
        p_bad, err_bad, c_bad = mgr.preflight(
            {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"gpu_borrow_mode": "cpu_dynamic_borrow", "gpu_borrow_max_concurrent_jobs": bad_val}},
            machines=fx["machines"], cockpit_available=True,
        )
        assert c_bad == 400 and p_bad is None and "gpu_borrow_max_concurrent_jobs" in str(err_bad)

    p_ded_bad, err_ded_bad, c_ded_bad = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"gpu_borrow_mode": "dedicated", "gpu_borrow_max_concurrent_jobs": 2}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert c_ded_bad == 400 and p_ded_bad is None and err_ded_bad == "gpu_borrow_max_concurrent_jobs_requires_cpu_dynamic_borrow"

    darvin_target = next(t for t in cat["targets"] if t["line"] == "darvin")
    p_darv, err_darv, c_darv = mgr.preflight(
        {"line": "darvin", "target_id": darvin_target["id"], "overrides": {"gpu_borrow_max_concurrent_jobs": 2}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert c_darv == 400 and p_darv is None and err_darv == "dynamic_gpu_borrow_not_supported:gpu_borrow_max_concurrent_jobs"


def test_resume_frozen_concurrency_3_preflight_drift_rejection(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    rid = "gen2-ntl-auto-20261210-120000-r3ab"
    run_dir = mgr.kaggle_output_root / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    priv_dir = mgr.gen2_state_dir / rid
    priv_dir.mkdir(parents=True, exist_ok=True)
    (priv_dir / "RUN.json").write_text(
        json.dumps({"run_id": rid, "run_path": str(run_dir), "task": "kaggle", "phase": "exited", "writer_exited_at": 1765350000.0, "box_stopped": True, "host": "gpu16", "session_id": "sess-1"}),
        encoding="utf-8",
    )
    (priv_dir / "JUDGE.json").write_text(json.dumps({"task": "kaggle", "kaggle": {"competition": "name-that-llm"}}), encoding="utf-8")
    (priv_dir / "LAUNCH_POLICY.json").write_text(
        json.dumps({"mode": "live", "dry_run": False, "worker": "gpu16", "gpu": False, "gpus": 0, "gpu_borrow_mode": "cpu_dynamic_borrow", "gpu_borrow_allow_idle_serving": False, "gpu_borrow_max_concurrent_jobs": 3}),
        encoding="utf-8",
    )

    cat = mgr.get_catalog()
    k_target = next(t for t in cat["targets"] if t["id"] == "kaggle:name-that-llm")
    res_item = next(r for r in k_target["resumable_runs"] if r["run_id"] == rid)
    assert res_item["gpu_borrow_mode"] == "cpu_dynamic_borrow" and res_item["gpu_borrow_max_concurrent_jobs"] == 3

    for payload in (
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"start_mode": "resume", "resume_run_id": rid, "gpu_borrow_max_concurrent_jobs": 1}},
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "mode": "manual", "values": {"start_mode": "resume", "resume_run_id": rid, "gpu_borrow_mode": "cpu_dynamic_borrow", "gpu_borrow_max_concurrent_jobs": 1}},
    ):
        p_drift, err_d, c_d = mgr.preflight(payload, machines=fx["machines"], cockpit_available=True)
        assert c_d == 200 and err_d is None and p_drift is not None and p_drift["can_start"] is False
        assert any(c["id"] == "resume_policy_drift" and c["status"] == "fail" and "gpu_borrow_max_concurrent_jobs" in c["detail"] for c in p_drift["checks"])

    p_ok, err_ok, c_ok = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"start_mode": "resume", "resume_run_id": rid}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert c_ok == 200 and err_ok is None and p_ok is not None
    assert p_ok["launch_profile_preview"]["resources"]["gpu_borrow_max_concurrent_jobs"] == 3
    assert not any(c["id"] == "resume_policy_drift" for c in p_ok["checks"])
