"""Item #206 unit tests: Darvin judge_preset dropdown, preflight validation, argv passthrough, and zero secret exposure."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict

import pytest

from board.launcher import LauncherManager
from tests.test_launcher import _build_fixture_env, _make_fake_venv_python


def _enable_fake_ppt322(tmp_path: Path) -> None:
    ppt_repo = tmp_path / "darvin-rsi-ppt322-office-k3ds-gen2-20261207"
    ppt_repo.mkdir(parents=True, exist_ok=True)
    (ppt_repo / "darvin_service_runner.py").write_text("# fake ppt322 runner\n", encoding="utf-8")
    (ppt_repo / "gen2_thin.lock.json").write_text(json.dumps({"version": "0.1.3"}), encoding="utf-8")
    (ppt_repo / "memory").mkdir(parents=True, exist_ok=True)
    (ppt_repo / "memory/INDEX.md").write_text("# PPT Index\n", encoding="utf-8")
    _make_fake_venv_python(ppt_repo / ".venv/bin/python")


def _flag_value(argv: list[str], flag: str) -> str:
    idx = argv.index(flag)
    return argv[idx + 1]


def test_judge_preset_catalog_and_kaggle_isolation(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    _enable_fake_ppt322(tmp_path)
    mgr: LauncherManager = fx["mgr"]
    cat = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)

    preset_ids = [p["value"] for p in cat["judge_presets"]]
    assert preset_ids == [
        "phanthy_gpt62_sol",
        "phanthy_ds1017",
        "phanthy_sonnet55",
        "gpu03_pr_o_62_sol",
        "gpu03_ds1017",
    ]
    # Frontend catalog options MUST NOT leak key file paths or secrets
    for opt in cat["judge_presets"]:
        assert set(opt.keys()) == {"value", "label"}

    schema_entry = next(p for p in cat["param_schema"] if p["key"] == "judge_preset")
    assert schema_entry["lines"] == ["darvin"]
    assert schema_entry["default"] == "phanthy_gpt62_sol"
    assert schema_entry["group"] == "model_routing"

    wd = next(t for t in cat["targets"] if t["id"] == "darvin:word_delivery")
    ppt = next(t for t in cat["targets"] if t["id"] == "darvin:ppt322")
    kg = next(t for t in cat["targets"] if t["line"] == "kaggle")
    assert "judge_preset" in wd["supported_params"]
    assert wd["defaults"]["judge_preset"] == "phanthy_gpt62_sol"
    assert "judge_preset" in ppt["supported_params"]
    assert ppt["defaults"]["judge_preset"] == "phanthy_gpt62_sol"
    assert "judge_preset" not in kg["supported_params"]

    # Kaggle target MUST reject judge_preset fail-closed
    plan, err, code = mgr.preflight(
        {"line": "kaggle", "target_id": kg["id"], "overrides": {"judge_preset": "phanthy_ds1017"}},
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert plan is None and code == 400 and err == "unsupported_param:judge_preset"


@pytest.mark.parametrize(
    ("preset_id", "exp_model", "exp_url"),
    [
        ("phanthy_gpt62_sol", "gpt-6.2-sol", "http://127.0.0.1:8789/v1"),
        ("phanthy_ds1017", "deepseek-v4.1-flash-1017", "http://127.0.0.1:8789/v1"),
        ("phanthy_sonnet55", "claude-sonnet-5-5", "http://127.0.0.1:8789/v1"),
        ("gpu03_pr_o_62_sol", "phanrouter-PR-O-6.2-sol", "http://172.28.4.3:4000/v1"),
        ("gpu03_ds1017", "phanrouter-deepseek-v4.1-flash-1017", "http://172.28.4.3:4000/v1"),
    ],
)
def test_darvin_judge_preset_preflight_and_argv_without_plaintext_key(
    tmp_path: Path,
    preset_id: str,
    exp_model: str,
    exp_url: str,
) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    phanthy_secret = "sk-phanthy-test-secret-000111222"
    phanthy_key_file = tmp_path / "phanthy-api-key"
    phanthy_key_file.write_text(phanthy_secret + "\n", encoding="utf-8")
    mgr.phanthy_api_key_file = phanthy_key_file  # type: ignore[attr-defined]

    gpu03_secret = "sk-gpu03-test-secret-333444555"
    (mgr.secrets_dir / "rsi-research-provider.env").write_text(
        f"RSI_MODEL_BASE_URL=http://172.28.4.3:4000/v1\nKAGGLE_PHANROUTER_API_KEY={gpu03_secret}\n",
        encoding="utf-8",
    )

    pf, err, code = mgr.preflight(
        {
            "line": "darvin",
            "target_id": "darvin:word_delivery",
            "overrides": {"judge_preset": preset_id},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code == 200 and err is None and pf is not None

    jp_check = next(c for c in pf["checks"] if c["id"] == "judge_preset")
    assert jp_check["status"] == "pass"

    argv = pf["command_preview"]["argv"]
    assert _flag_value(argv, "--judge-preset") == preset_id
    assert _flag_value(argv, "--judge-model") == exp_model
    assert _flag_value(argv, "--judge-base-url") == exp_url
    key_file_arg = _flag_value(argv, "--judge-api-key-file")
    if preset_id.startswith("phanthy_"):
        assert key_file_arg == str(phanthy_key_file)
    else:
        assert key_file_arg == str(mgr.secrets_dir / "rsi-research-provider.env")

    # Plaintext keys MUST NEVER appear anywhere in argv, checks, profile preview, or public plan
    plan_blob = json.dumps(pf, ensure_ascii=False)
    assert phanthy_secret not in plan_blob
    assert gpu03_secret not in plan_blob


def test_darvin_judge_preset_fail_closed_on_missing_or_invalid_key_file(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    _enable_fake_ppt322(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    # 1. Invalid preset ID rejected with HTTP 400
    plan_bad, err_bad, code_bad = mgr.preflight(
        {"line": "darvin", "target_id": "darvin:word_delivery", "overrides": {"judge_preset": "invalid_xyz"}},
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert plan_bad is None and code_bad == 400 and err_bad == "invalid_option:judge_preset"

    # 2. Missing Phanthy key file fails preflight check (can_start=False)
    mgr.phanthy_api_key_file = tmp_path / "does-not-exist-key"  # type: ignore[attr-defined]
    pf_miss, err_miss, code_miss = mgr.preflight(
        {"line": "darvin", "target_id": "darvin:word_delivery", "overrides": {"judge_preset": "phanthy_gpt62_sol"}},
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code_miss == 200 and err_miss is None and pf_miss is not None
    jp_chk = next(c for c in pf_miss["checks"] if c["id"] == "judge_preset")
    assert jp_chk["status"] == "fail"
    assert pf_miss["can_start"] is False

    # 3. Dotenv missing API key var for gpu03_pr_o_62_sol fails preflight check
    (mgr.secrets_dir / "rsi-research-provider.env").write_text(
        "RSI_MODEL_BASE_URL=http://172.28.4.3:4000/v1\n",
        encoding="utf-8",
    )
    pf_dotenv, err_dotenv, code_dotenv = mgr.preflight(
        {"line": "darvin", "target_id": "darvin:ppt322", "overrides": {"judge_preset": "gpu03_pr_o_62_sol"}},
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code_dotenv == 200 and err_dotenv is None and pf_dotenv is not None
    jp_chk2 = next(c for c in pf_dotenv["checks"] if c["id"] == "judge_preset")
    assert jp_chk2["status"] == "fail"
    assert pf_dotenv["can_start"] is False


def test_cross_repo_item206_worktree_argparse_compatibility(tmp_path: Path) -> None:
    """Verify exact extra_argv generated by experiment-board parses cleanly against merged darvin-rsi main."""
    wt = Path("/mnt/disk1/zengzhitao/darvin-rsi")
    venv_py = Path("/mnt/disk1/zengzhitao/darvin-rsi/.venv/bin/python")
    if not (wt / "darvin_service_runner.py").is_file() or not venv_py.is_file():
        pytest.skip("darvin-rsi repo or venv not present")

    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]
    key_file = tmp_path / "phanthy-key"
    key_file.write_text("sk-phanthy-cross-repo-check\n", encoding="utf-8")
    mgr.phanthy_api_key_file = key_file  # type: ignore[attr-defined]

    pf, err, code = mgr.preflight(
        {"line": "darvin", "target_id": "darvin:word_delivery", "overrides": {"judge_preset": "phanthy_ds1017"}},
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code == 200 and err is None and pf is not None

    prof_file = tmp_path / "word_profile.json"
    prof_file.write_text(json.dumps(pf["launch_profile_preview"]), encoding="utf-8")
    argv = pf["command_preview"]["argv"]
    # Extract flags after `--profile <path>`
    p_idx = argv.index("--profile")
    extra_flags = argv[p_idx + 2 :]
    proc = subprocess.run(
        [
            str(venv_py),
            "-B",
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "import darvin_service_runner as m; "
            "ns = m.build_parser().parse_args(sys.argv[2:]); "
            "print(ns.judge_preset, ns.judge_model, ns.judge_base_url, ns.judge_api_key_file)",
            str(wt),
            "--profile",
            str(prof_file),
            *extra_flags,
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert proc.returncode == 0, f"worktree argparse failed: {proc.stderr}"
    assert "phanthy_ds1017 deepseek-v4.1-flash-1017 http://127.0.0.1:8789/v1" in proc.stdout
    assert str(key_file) in proc.stdout
