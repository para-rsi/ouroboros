"""Tests for direct_zip declarative Turn-0 probe mounts and main-only account pool guard."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from scripts import gen2_run
from integrations.gen2_ops.kaggle_task import check_data_ready_sentinel


def test_kaggle_runtime_mounts_supports_direct_zip_turn0(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "train_manifest.csv").write_text("id,part\n", encoding="utf-8")

    task = SimpleNamespace(
        type="direct_zip",
        type_c=None,
        direct_zip={
            "runtime": {"python": "3.11"},
            "turn0": {
                "imports": ["numpy"],
                "files": ["/kaggle/input/competitions/demo-comp/train_manifest.csv"],
                "kaggle_inputs": {"competitions/demo-comp": "demo-data"},
            },
        },
    )
    aliases, plan = gen2_run._kaggle_runtime_mounts(task, {"/inputs/demo-data": data_dir})
    assert aliases == {"/kaggle/input/competitions/demo-comp": data_dir.resolve()}
    assert plan == {
        "python": "3.11",
        "imports": ["numpy"],
        "files": ["/kaggle/input/competitions/demo-comp/train_manifest.csv"],
        "wheels": [],
    }


def test_bind_submission_pool_skips_main_only_direct_zip():
    task = SimpleNamespace(
        competition="rogii-2-wellbore-curve-tracing",
        type="direct_zip",
        round_id="rogii2-r1",
        account_policy={"accounts": {"zhitaoz": "main"}, "selected_account": "zhitaoz", "reserve_final": 1},
        platform_submissions_disabled=False,
        online_submit_allowed=True,
        enable_platform=True,
        platform_submissions_disabled_reason=None,
    )
    profile = {
        "line": "kaggle-live",
        "startpoint": {"mode": "warm"},
        "submission": {"effective_enabled": True},
    }
    judge_config = {"accounts_file": "/tmp/accounts.json", "allowed_accounts": ["zhitaoz"]}
    assert gen2_run._bind_submission_pool(task, profile, judge_config, ["aodiwang"]) is None


def test_check_data_ready_sentinel_variants(tmp_path: Path):
    # Omitted / None -> pass (other competitions unaffected)
    assert check_data_ready_sentinel(None) == (True, None)

    missing = tmp_path / "MIRROR_COMPLETE.json"
    ok, err = check_data_ready_sentinel(str(missing))
    assert not ok and "data_ready_sentinel_missing" in (err or "")

    # Empty file -> fail
    missing.write_text("", encoding="utf-8")
    ok, err = check_data_ready_sentinel(str(missing))
    assert not ok and "data_ready_sentinel_missing" in (err or "")

    # Invalid JSON -> fail
    missing.write_text("{broken", encoding="utf-8")
    ok, err = check_data_ready_sentinel(str(missing))
    assert not ok and "data_ready_sentinel_invalid" in (err or "")

    # Incomplete status -> fail
    missing.write_text('{"status": "copying"}', encoding="utf-8")
    ok, err = check_data_ready_sentinel(str(missing))
    assert not ok and "data_ready_sentinel_missing" in (err or "")

    # Complete / completed / ok -> pass
    for st in ("complete", "completed", "ok"):
        missing.write_text(f'{{"status": "{st}"}}', encoding="utf-8")
        assert check_data_ready_sentinel(str(missing)) == (True, None)

    # Non-JSON non-empty sentinel -> pass
    flag = tmp_path / "READY.flag"
    flag.write_text("ok\n", encoding="utf-8")
    assert check_data_ready_sentinel(str(flag)) == (True, None)

