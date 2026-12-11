"""Regression tests for Item #140 Plan A: 6-module split, dead-code removal, and declarative Darvin manifest."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import board.launcher as launcher_pkg
from board.launcher import (
    LauncherManager,
    _PARAM_BY_KEY,
    _PARAM_GROUPS,
    _PARAM_SCHEMA_LIST,
    _atomic_write_json,
    _compute_gen2_artifact_hash,
    _compute_purity_tag,
    _default_dr_health_fetcher,
    _default_subprocess_runner,
    _probe_python_binary,
    _read_json_safe,
    _read_yaml_safe,
    _safe_resolve_under,
    _validate_proxy_url,
    build_param_schema,
)
from board.launcher import hooks, preflight, registry, runtime, schema, store
from tests.test_launcher import _build_fixture_env, _make_fake_venv_python


_BOARD_DIR = Path(__file__).resolve().parent.parent / "board"
_LAUNCHER_PKG_DIR = _BOARD_DIR / "launcher"


def test_six_module_package_layout_and_reexports() -> None:
    """Verify board/launcher.py was replaced in-place by the 6-module package with complete re-exports."""
    assert not (_BOARD_DIR / "launcher.py").exists(), "legacy monolith board/launcher.py must be removed"
    expected_files = {
        "__init__.py",
        "schema.py",
        "store.py",
        "registry.py",
        "preflight.py",
        "hooks.py",
        "runtime.py",
    }
    actual_files = {p.name for p in _LAUNCHER_PKG_DIR.glob("*.py")}
    assert expected_files == actual_files

    # Re-exported symbols point to their canonical module definitions
    assert build_param_schema is schema.build_param_schema
    assert _PARAM_GROUPS is schema._PARAM_GROUPS
    assert _PARAM_SCHEMA_LIST is schema._PARAM_SCHEMA_LIST
    assert _PARAM_BY_KEY is schema._PARAM_BY_KEY
    assert _compute_gen2_artifact_hash is schema._compute_gen2_artifact_hash
    assert _validate_proxy_url is schema._validate_proxy_url
    assert _compute_purity_tag is schema._compute_purity_tag
    assert _atomic_write_json is store._atomic_write_json
    assert _probe_python_binary is store._probe_python_binary
    assert _safe_resolve_under is store._safe_resolve_under
    assert _read_json_safe is store._read_json_safe
    assert _read_yaml_safe is store._read_yaml_safe
    assert _default_dr_health_fetcher is store._default_dr_health_fetcher
    assert _default_subprocess_runner is store._default_subprocess_runner
    assert issubclass(LauncherManager, store.LauncherStoreMixin)
    assert issubclass(LauncherManager, registry.LauncherRegistryMixin)
    assert issubclass(LauncherManager, preflight.LauncherPreflightMixin)
    assert issubclass(LauncherManager, hooks.LauncherHooksMixin)
    assert issubclass(LauncherManager, runtime.LauncherRuntimeMixin)
    assert launcher_pkg.LauncherManager is LauncherManager

    # The launch schema includes the existing parameters and both Item #256 controls.
    params = build_param_schema()
    assert len(params) == len(_PARAM_BY_KEY) == 72
    assert {"asset_policy", "disable_test_account_final"} <= _PARAM_BY_KEY.keys()


def test_dead_code_removed_zero_20261207_hardcode_and_line_budget() -> None:
    """Verify dead legacy argv/wrapper methods are gone, zero -20261207 hardcodes remain, and line budget met."""
    forbidden_methods = (
        "_build_wrapper_preflight",
        "_assemble_darvin_local_argv",
        "_assemble_darvin_ppt_argv",
        "_assemble_darvin_word_argv",
        "_assemble_kaggle_argv",
    )
    for name in forbidden_methods:
        assert not hasattr(LauncherManager, name), f"dead method {name} must be deleted"

    forbidden_literals = (
        "darvin-rsi-ppt322-office-k3ds-gen2-20261207",
        "darvin-rsi-word-dr-gen2-20261207",
        "darvin-rsi-word-delivery-gen2-20261207",
        "-20261207",
    )
    total_lines = 0
    for py_file in sorted(_LAUNCHER_PKG_DIR.glob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        line_count = len(text.splitlines())
        total_lines += line_count
        assert line_count <= 2150, f"{py_file.name} exceeds single-file line budget ({line_count})"
        for bad in forbidden_literals:
            assert bad not in text, f"hardcoded literal {bad!r} found in {py_file.name}"

    # Original board/launcher.py was 8,805 lines; require >= 920 net line reduction after Item #145 & Item #149 additions
    assert 8805 - total_lines >= 920, f"expected >= 920 net line reduction, got {8805 - total_lines} (total={total_lines})"


def test_production_darvin_launcher_targets_manifest_valid() -> None:
    """Verify real /mnt/disk1/zengzhitao/darvin-rsi/boards/launcher_targets.yaml parses cleanly."""
    manifest_p = Path("/mnt/disk1/zengzhitao/darvin-rsi/boards/launcher_targets.yaml")
    if not manifest_p.is_file():
        pytest.skip("darvin-rsi repo not mounted at default path")
    doc = _read_yaml_safe(manifest_p)
    assert isinstance(doc, dict)
    assert doc.get("schema_version") == "darvin-launcher-targets/v1"
    targets = doc.get("targets")
    assert isinstance(targets, list)
    ids = {t.get("id") for t in targets if isinstance(t, dict)}
    assert {"darvin:ppt322", "darvin:word_delivery"}.issubset(ids)
    for t in targets:
        if isinstance(t, dict) and t.get("id") in {"darvin:ppt322", "darvin:word_delivery"}:
            assert t.get("workdir") == "darvin-rsi"
            assert t.get("python_venv") == "darvin-rsi/.venv/bin/python"
            assert not t.get("fallback_workdir")
            assert not t.get("fallback_python_venvs")
            for k in ("workdir", "python_venv", "default_t0_dir"):
                assert "-20261207" not in str(t.get(k) or ""), f"stale -20261207 path in {t.get('id')}.{k}"


def test_declarative_manifest_rejects_traversal_symlinks_and_handles_missing(tmp_path: Path) -> None:
    """Verify launcher_targets.yaml containment rejects ../ traversal and escaping symlinks, and degrades gracefully."""
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    # Create an external directory outside darvin_workspace_root to test symlink escape
    outside_root = tmp_path.parent / f"outside-escape-{tmp_path.name}"
    outside_root.mkdir(parents=True, exist_ok=True)
    (outside_root / "darvin_word_delivery_runner.py").write_text("# escaped\n", encoding="utf-8")
    (outside_root / "gen2_thin.lock.json").write_text('{"version":"0.1.2"}\n', encoding="utf-8")

    # Symlink inside workspace pointing outside workspace
    sym_workdir = tmp_path / "darvin-symlink-escape"
    sym_workdir.symlink_to(outside_root, target_is_directory=True)

    # Legitimate custom specialized directory inside workspace
    good_dir = tmp_path / "darvin-word-custom-clean"
    good_dir.mkdir(parents=True)
    (good_dir / "darvin_word_delivery_runner.py").write_text("# clean custom word\n", encoding="utf-8")
    (good_dir / "gen2_thin.lock.json").write_text('{"version":"0.1.2"}\n', encoding="utf-8")
    _make_fake_venv_python(good_dir / ".venv/bin/python")

    manifest_file = tmp_path / "custom_targets.yaml"
    manifest_file.write_text(
        (
            'schema_version: "darvin-launcher-targets/v1"\n'
            "targets:\n"
            '  - id: "darvin:evil_traversal"\n'
            '    slug: "evil_trav"\n'
            '    name: "Evil Traversal"\n'
            '    runner_kind: "darvin_word_delivery_gen2"\n'
            '    workdir: "../etc"\n'
            '    runner_script: "passwd"\n'
            '  - id: "darvin:evil_symlink"\n'
            '    slug: "evil_sym"\n'
            '    name: "Evil Symlink"\n'
            '    runner_kind: "darvin_word_delivery_gen2"\n'
            '    workdir: "darvin-symlink-escape"\n'
            '    runner_script: "darvin_word_delivery_runner.py"\n'
            '  - id: "darvin:evil_dev_traversal"\n'
            '    slug: "evil_dev"\n'
            '    name: "Evil Dev Traversal"\n'
            '    runner_kind: "darvin_ppt322_gen2"\n'
            '    workdir: "darvin-word-custom-clean"\n'
            '    runner_script: "darvin_word_delivery_runner.py"\n'
            '    dev_dir: "../../etc"\n'
            '  - id: "darvin:word_delivery"\n'
            '    slug: "word_delivery"\n'
            '    name: "Custom Clean Word Delivery"\n'
            '    runner_kind: "darvin_word_delivery_gen2"\n'
            '    workdir: "darvin-word-custom-clean"\n'
            '    runner_script: "darvin_word_delivery_runner.py"\n'
            '    python_venv: "darvin-word-custom-clean/.venv/bin/python"\n'
            '    lock_file: "gen2_thin.lock.json"\n'
            '    gpu_policy: "disabled"\n'
            '    fixed_worker: "gpu16"\n'
            '    auth_mode_locked: "gateway"\n'
            "    defaults:\n"
            '      start_mode: "warm"\n'
            '      image_profile: "office"\n'
            "      seconds: 3600\n"
            "      seal_buffer: 300\n"
            '      early_finish: "deny"\n'
            '      model: "phanrouter-PR-O-6.2-sol"\n'
        ),
        encoding="utf-8",
    )

    mgr.darvin_targets_manifest = manifest_file
    cat = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    t_ids = {t["id"] for t in cat["targets"]}
    assert "darvin:evil_traversal" not in t_ids
    assert "darvin:evil_symlink" not in t_ids
    assert "darvin:evil_dev_traversal" not in t_ids
    assert "darvin:word_delivery" in t_ids
    wd = next(t for t in cat["targets"] if t["id"] == "darvin:word_delivery")
    assert wd["name"] == "Custom Clean Word Delivery"

    # Missing manifest degrades gracefully without crashing catalog
    mgr.darvin_targets_manifest = tmp_path / "does-not-exist.yaml"
    cat_missing = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    missing_ids = {t["id"] for t in cat_missing["targets"]}
    assert "darvin:word_delivery" not in missing_ids
    assert "darvin:ppt322" not in missing_ids
    assert "darvin:obstacle270" in missing_ids
    assert "kaggle:name-that-llm" in missing_ids


def test_host_preflight_error_passthrough_blocks_start(tmp_path: Path) -> None:
    """Verify Host `--preflight-only` errors are surfaced verbatim and block can_start."""
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]
    orig_runner = mgr._runner

    def failing_host_runner(cmd, **kwargs):
        if "--preflight-only" in cmd:
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout=json.dumps(
                    {
                        "ok": False,
                        "errors": ["host_contract_model_mismatch: requested model forbidden by contract"],
                        "warnings": ["host_minor_warning"],
                        "purity_tag": "warm_carryover",
                        "mounted_readonly_files": [],
                        "opening_md_preview": None,
                    }
                ),
                stderr="",
            )
        return orig_runner(cmd, **kwargs)

    mgr._runner = failing_host_runner
    pf, err, code = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"worker": "gpu03", "gpu_indices": "6"},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code == 200 and err is None and pf is not None
    assert pf["can_start"] is False
    assert "host_contract_model_mismatch: requested model forbidden by contract" in pf["errors"]
    check_ids = {c["id"]: c["status"] for c in pf["checks"]}
    assert check_ids.get("host_preflight_error_0") == "fail"
    assert check_ids.get("host_preflight_warn_0") == "warn"


def test_p1_1_legacy_kaggle_resume_full_safe_argv_and_fail_closed(tmp_path: Path) -> None:
    """P1-1: Legacy pre-`--profile` Kaggle resume restores safe eval/DR/deadline/search flags, handles legacy egress dicts, and blocks unsafe combos."""
    fx = _build_fixture_env(tmp_path, online_tools=("web_search",))
    mgr: LauncherManager = fx["mgr"]

    rid = "gen2-ntl-legacy-p1-1-20261207-0101"
    rdir = mgr.kaggle_output_root / rid
    (rdir / "inbox").mkdir(parents=True)
    (rdir / "public-config").mkdir(parents=True)
    (rdir / "public-config/OPENING.md").write_text("# Legacy NTL\n", encoding="utf-8")
    snap_script = rdir / "_host_snapshot/scripts/gen2_run.py"
    snap_script.parent.mkdir(parents=True)
    snap_script.write_text(
        "import argparse\np = argparse.ArgumentParser()\np.add_argument('--resume', action='store_true')\n",
        encoding="utf-8",
    )
    priv = mgr.gen2_state_dir / rid
    priv.mkdir(parents=True)
    (priv / "RUN.json").write_text(
        json.dumps({
            "run_id": rid, "run_path": str(rdir), "host": "gpu03", "phase": "research",
            "writer_exited_at": 1796000000.0, "box_stopped": True,
            "host_snapshot": {"snapshot_path": str(rdir / "_host_snapshot")},
        }),
        encoding="utf-8",
    )
    # Real pre-v0.1.2 legacy egress structure: {"blocked_domains": [], "domains": null, "ports": [80, 443]}
    (priv / "LAUNCH_POLICY.json").write_text(
        json.dumps({
            "worker": "gpu03", "auth_mode": "subscription", "image_profile": "full",
            "thinking": "high", "gpu": True, "gpus": 1, "gpu_indices": [5],
            "score_timeout": 3600, "delivery_timeout": 420, "eval_concurrency": 1,
            "crash_limit": 2, "final_slots": 2,
            "egress": {"blocked_domains": [], "domains": None, "ports": [80, 443]},
            "search_env_file": str(mgr.secrets_dir / "rsi-lab-provider.env"),
            "platform": False,
        }),
        encoding="utf-8",
    )
    (priv / "JUDGE.json").write_text(
        json.dumps({"task": "kaggle", "kaggle": {"competition": "name-that-llm"}}),
        encoding="utf-8",
    )

    pf, err, code = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"start_mode": "resume", "resume_run_id": rid}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code == 200 and err is None and pf is not None
    assert pf["preflight_mode"] == "legacy_snapshot_compat"
    assert pf["can_start"] is True
    argv = pf["command_preview"]["argv"]
    # Explicit DR cap 0 (never omits --dr-max-per-run so old Host cannot default to 10/auto)
    assert argv[argv.index("--dr-max-per-run") + 1] == "0"
    assert argv[argv.index("--score-timeout") + 1] == "3600"
    assert argv[argv.index("--delivery-timeout") + 1] == "420"
    assert argv[argv.index("--eval-concurrency") + 1] == "1"
    assert argv[argv.index("--crash-limit") + 1] == "2"
    assert argv[argv.index("--final-slots") + 1] == "2"
    assert "--competition-deadline-utc" in argv
    assert "--search-env-file" in argv
    assert "<env-profile:rsi-lab-provider>" in argv

    # Attempting to enable DR or L2 egress on a pre-`--profile` snapshot lacking provider/egress flags fails closed
    pf_bad_dr, _, _ = mgr.preflight(
        {
            "line": "kaggle", "target_id": "kaggle:name-that-llm",
            "overrides": {"start_mode": "resume", "resume_run_id": rid, "enable_dr": True, "dr_max_per_run": 2},
        },
        machines=fx["machines"], cockpit_available=True,
    )
    assert pf_bad_dr is not None and pf_bad_dr["can_start"] is False
    assert any("legacy_snapshot_unsupported_dr_provider" in e for e in pf_bad_dr["errors"])

    pf_bad_l2, _, _ = mgr.preflight(
        {
            "line": "kaggle", "target_id": "kaggle:name-that-llm",
            "overrides": {"start_mode": "resume", "resume_run_id": rid, "l2_egress_enabled": True, "l2_allow_public": True},
        },
        machines=fx["machines"], cockpit_available=True,
    )
    assert pf_bad_l2 is not None and pf_bad_l2["can_start"] is False
    assert any("legacy_snapshot_unsupported_l2_egress" in e for e in pf_bad_l2["errors"])


def test_p1_2_legacy_kaggle_resume_unified_contract_accounts_ban_and_tree_lock(tmp_path: Path) -> None:
    """P1-2: Legacy resume binds original contract (incl. write-ban), actual platform accounts, and TREE writeback lock into one plan."""
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    # Create an older contract round `ntl-r1-orig` whose platform_config binds main account `zhitaoz`
    orig_td = mgr.kaggle_tasks_dir / "ntl-r1-orig"
    orig_td.mkdir(parents=True)
    src_contract_p = next(mgr.kaggle_tasks_dir.glob("*/kaggle_contract.json"))
    orig_contract = json.loads(src_contract_p.read_text(encoding="utf-8"))
    orig_contract["round_id"] = "ntl-r1-orig"
    (orig_td / "kaggle_contract.json").write_text(json.dumps(orig_contract), encoding="utf-8")
    (orig_td / "platform_config.json").write_text(json.dumps({"allowed_accounts": ["zhitaoz"]}), encoding="utf-8")
    (orig_td / "rules.md").write_text("# Original NTL Rules\n", encoding="utf-8")

    rid = "gen2-ntl-legacy-p1-2-20261207-0202"
    rdir = mgr.kaggle_output_root / rid
    (rdir / "inbox").mkdir(parents=True)
    (rdir / "public-config").mkdir(parents=True)
    (rdir / "public-config" / "TREE.md").write_text("# Frozen Legacy Tree\n", encoding="utf-8")
    snap_script = rdir / "_host_snapshot/scripts/gen2_run.py"
    snap_script.parent.mkdir(parents=True)
    snap_script.write_text("import argparse\np = argparse.ArgumentParser()\np.add_argument('--resume', action='store_true')\n", encoding="utf-8")
    priv = mgr.gen2_state_dir / rid
    priv.mkdir(parents=True)
    (priv / "RUN.json").write_text(
        json.dumps({
            "run_id": rid, "run_path": str(rdir), "host": "gpu03", "phase": "research",
            "writer_exited_at": 1796000000.0, "box_stopped": True,
            "host_snapshot": {"snapshot_path": str(rdir / "_host_snapshot")},
        }),
        encoding="utf-8",
    )
    (priv / "LAUNCH_POLICY.json").write_text(
        json.dumps({
            "worker": "gpu03", "auth_mode": "subscription", "image_profile": "full",
            "thinking": "high", "gpu": True, "gpus": 1, "gpu_indices": [5],
            "egress": {}, "search_env_file": None, "platform": True,
        }),
        encoding="utf-8",
    )
    (priv / "JUDGE.json").write_text(
        json.dumps({"task": "kaggle", "kaggle": {"competition": "name-that-llm", "round_id": "ntl-r1-orig"}}),
        encoding="utf-8",
    )

    # Simulate an active sibling run holding TREE.md writeback -> auto-downgrade must ALSO omit --tree-writeback from legacy argv!
    active_gen2 = [{"run_id": "gen2-ntl-active-sibling", "competition": "name-that-llm", "effective_status": "running", "worker": "gpu52"}]
    pf, err, code = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"start_mode": "resume", "resume_run_id": rid}},
        machines=fx["machines"], cockpit_available=True, gen2_runs=active_gen2,
    )
    assert code == 200 and err is None and pf is not None
    # 1. Original contract is bound in BOTH launch_profile and legacy argv
    assert pf["launch_profile_preview"]["target"]["contract_path"] == str(orig_td / "kaggle_contract.json")
    argv = pf["command_preview"]["argv"]
    assert argv[argv.index("--kaggle-contract") + 1] == str(orig_td / "kaggle_contract.json")
    # 2. TREE writeback auto-downgraded: ledger has tree_writeback_reserved=False AND legacy argv omits --tree-writeback!
    assert pf["tree_writeback_auto_downgraded"] is True
    assert "--tree" in argv and "--tree-writeback" not in argv
    # 3. Actual legacy platform account (`zhitaoz`) detected & blocked by main_account_guard (fail-closed)
    assert pf["includes_main_account"] is True
    assert pf["requires_main_account_ack"] is True
    assert pf["can_start"] is False
    assert any(c["id"] == "main_account_guard" and c["status"] == "fail" for c in pf["checks"])

    # 4. If original contract forbids platform submission (write-ban), resuming with platform=True returns 400!
    (orig_td / "rules.md").write_text("Platform submission disabled — 禁止线上提交\n", encoding="utf-8")
    pf_ban, err_ban, code_ban = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"start_mode": "resume", "resume_run_id": rid}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert pf_ban is None and code_ban == 400 and err_ban is not None
    assert err_ban.startswith("platform_submissions_disabled_by_contract:")


def test_p1_3_legacy_compat_restricted_to_kaggle_resume_and_word_fallback_fail_closed(tmp_path: Path) -> None:
    """P1-3: Non-`--profile` Darvin fallback (e.g. Word base dir) never enters legacy_snapshot_compat or returns broken can_start=True."""
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    # Point Word runner to a pre-`--profile` fallback script using argparse without --profile
    word_dr_script = tmp_path / "darvin-rsi-word-dr-gen2-20261207" / "darvin_word_delivery_runner.py"
    word_dr_script.write_text(
        "import argparse\nap = argparse.ArgumentParser()\nap.add_argument('--expected-image-id', default='')\n",
        encoding="utf-8",
    )
    pf, err, code = mgr.preflight(
        {"line": "darvin", "target_id": "darvin:word_delivery"},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code == 200 and err is None and pf is not None
    assert pf["preflight_mode"] != "legacy_snapshot_compat"
    assert pf["can_start"] is False
    assert any(c["id"] == "unsupported_runner_protocol" and c["status"] == "fail" for c in pf["checks"])
    assert any("runner_missing_profile_support" in e for e in pf["errors"])


def test_p1_4_manifest_lock_tree_fail_closed_and_trusted_venv_python_only(tmp_path: Path) -> None:
    """P1-4: Manifest lock_file/tree_path fail-closed on missing/escaping paths; python_venv rejects untrusted non-Python symlinks."""
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    outside_bin = tmp_path.parent / f"evil-bin-{tmp_path.name}"
    outside_bin.write_text("#!/bin/sh\necho pwned\n", encoding="utf-8")
    outside_bin.chmod(0o755)

    # Target with symlinked python_venv -> arbitrary non-Python executable
    d_bad_py = tmp_path / "darvin-word-bad-py"
    (d_bad_py / ".venv/bin").mkdir(parents=True)
    (d_bad_py / "darvin_word_delivery_runner.py").write_text("# ok\n", encoding="utf-8")
    (d_bad_py / "gen2_thin.lock.json").write_text('{"version":"0.1.2"}\n', encoding="utf-8")
    (d_bad_py / ".venv/bin/python").symlink_to(outside_bin)

    # Target with absolute escaping lock_file (/etc/hosts)
    d_bad_lock = tmp_path / "darvin-word-bad-lock"
    d_bad_lock.mkdir(parents=True)
    (d_bad_lock / "darvin_word_delivery_runner.py").write_text("# ok\n", encoding="utf-8")

    # Target with escaping tree_path (/etc/hosts)
    d_bad_tree = tmp_path / "darvin-ppt-bad-tree"
    d_bad_tree.mkdir(parents=True)
    (d_bad_tree / "darvin_gen2_runner.py").write_text("# ok\n", encoding="utf-8")
    (d_bad_tree / "gen2_thin.lock.json").write_text('{"version":"0.1.2"}\n', encoding="utf-8")

    # Valid target whose venv python is a real symlink to /usr/bin/python3
    d_good = tmp_path / "darvin-word-trusted-py"
    (d_good / ".venv/bin").mkdir(parents=True)
    (d_good / "darvin_word_delivery_runner.py").write_text("# ok\n", encoding="utf-8")
    (d_good / "gen2_thin.lock.json").write_text('{"version":"0.1.2"}\n', encoding="utf-8")
    (d_good / ".venv/bin/python").symlink_to(Path("/usr/bin/python3"))

    mf = tmp_path / "p1_4_targets.yaml"
    mf.write_text(
        'schema_version: "darvin-launcher-targets/v1"\n'
        "targets:\n"
        '  - id: "darvin:bad_py"\n    slug: "bad_py"\n    runner_kind: "darvin_word_delivery_gen2"\n'
        '    workdir: "darvin-word-bad-py"\n    runner_script: "darvin_word_delivery_runner.py"\n'
        '    python_venv: "darvin-word-bad-py/.venv/bin/python"\n    lock_file: "gen2_thin.lock.json"\n'
        '  - id: "darvin:bad_lock"\n    slug: "bad_lock"\n    runner_kind: "darvin_word_delivery_gen2"\n'
        '    workdir: "darvin-word-bad-lock"\n    runner_script: "darvin_word_delivery_runner.py"\n'
        '    lock_file: "/etc/hosts"\n'
        '  - id: "darvin:bad_tree"\n    slug: "bad_tree"\n    runner_kind: "darvin_ppt322_gen2"\n'
        '    workdir: "darvin-ppt-bad-tree"\n    runner_script: "darvin_gen2_runner.py"\n'
        '    lock_file: "gen2_thin.lock.json"\n    tree_path: "/etc/hosts"\n'
        '  - id: "darvin:good_trusted"\n    slug: "good_trusted"\n    runner_kind: "darvin_word_delivery_gen2"\n'
        '    workdir: "darvin-word-trusted-py"\n    runner_script: "darvin_word_delivery_runner.py"\n'
        '    python_venv: "darvin-word-trusted-py/.venv/bin/python"\n    lock_file: "gen2_thin.lock.json"\n',
        encoding="utf-8",
    )
    mgr.darvin_targets_manifest = mf
    cat = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    ids = {t["id"] for t in cat["targets"]}
    assert "darvin:bad_py" not in ids
    assert "darvin:bad_lock" not in ids
    assert "darvin:bad_tree" not in ids
    assert "darvin:good_trusted" in ids


def test_p1_5_malformed_yaml_field_types_and_dupes_never_crash_catalog(tmp_path: Path) -> None:
    """P1-5: Wrong YAML field types, invalid enums, bad champion_discovery subpaths, and duplicate IDs are isolated per entry."""
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    good = tmp_path / "darvin-word-ok-p15"
    good.mkdir(parents=True)
    (good / "darvin_word_delivery_runner.py").write_text("# ok\n", encoding="utf-8")
    (good / "gen2_thin.lock.json").write_text('{"version":"0.1.2"}\n', encoding="utf-8")
    _make_fake_venv_python(good / ".venv/bin/python")

    mf = tmp_path / "p1_5_malformed.yaml"
    mf.write_text(
        'schema_version: "darvin-launcher-targets/v1"\n'
        "targets:\n"
        '  - id: "darvin:bad_fb_venvs"\n    slug: "b1"\n    runner_kind: "darvin_word_delivery_gen2"\n'
        '    workdir: "darvin-word-ok-p15"\n    runner_script: "darvin_word_delivery_runner.py"\n'
        "    fallback_python_venvs: 12345\n"
        '  - id: "darvin:bad_defaults"\n    slug: "b2"\n    runner_kind: "darvin_word_delivery_gen2"\n'
        '    workdir: "darvin-word-ok-p15"\n    runner_script: "darvin_word_delivery_runner.py"\n'
        "    defaults: [1, 2, 3]\n"
        '  - id: "darvin:bad_max_gpus"\n    slug: "b3"\n    runner_kind: "darvin_word_delivery_gen2"\n'
        '    workdir: "darvin-word-ok-p15"\n    runner_script: "darvin_word_delivery_runner.py"\n'
        '    max_gpus: "not-an-int"\n'
        '  - id: "darvin:bad_score"\n    slug: "b4"\n    runner_kind: "darvin_word_delivery_gen2"\n'
        '    workdir: "darvin-word-ok-p15"\n    runner_script: "darvin_word_delivery_runner.py"\n'
        '    default_startpoint:\n      t0_dev_score: "nan-bad"\n'
        '  - id: "darvin:bad_champ_subpath"\n    slug: "b5"\n    runner_kind: "darvin_word_delivery_gen2"\n'
        '    workdir: "darvin-word-ok-p15"\n    runner_script: "darvin_word_delivery_runner.py"\n'
        '    champion_discovery:\n      glob: "../escape*"\n      required_files: ["/etc/passwd"]\n'
        '  - id: "darvin:bad_gpu_enum"\n    slug: "b6"\n    runner_kind: "darvin_word_delivery_gen2"\n'
        '    workdir: "darvin-word-ok-p15"\n    runner_script: "darvin_word_delivery_runner.py"\n'
        '    gpu_policy: "super_gpu"\n'
        '  - id: "darvin:word_delivery"\n    slug: "word_delivery"\n    name: "First Valid Word"\n'
        '    runner_kind: "darvin_word_delivery_gen2"\n    workdir: "darvin-word-ok-p15"\n'
        '    runner_script: "darvin_word_delivery_runner.py"\n    lock_file: "gen2_thin.lock.json"\n'
        '  - id: "darvin:word_delivery"\n    slug: "word_delivery"\n    name: "Duplicate Hijack"\n'
        '    runner_kind: "darvin_word_delivery_gen2"\n    workdir: "darvin-word-ok-p15"\n'
        '    runner_script: "darvin_word_delivery_runner.py"\n    lock_file: "gen2_thin.lock.json"\n',
        encoding="utf-8",
    )
    mgr.darvin_targets_manifest = mf
    cat = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    by_id = {t["id"]: t for t in cat["targets"]}
    for bad_id in ("darvin:bad_fb_venvs", "darvin:bad_defaults", "darvin:bad_max_gpus", "darvin:bad_score", "darvin:bad_champ_subpath", "darvin:bad_gpu_enum"):
        assert bad_id not in by_id
    assert by_id["darvin:word_delivery"]["name"] == "First Valid Word"


def test_p1_6_toctou_fingerprints_cover_envs_and_snapshot_root_validation(tmp_path: Path) -> None:
    """P1-6: TOCTOU fingerprints cover env/token/script/contract inputs; escaping snapshot_script is blocked in preflight & start_run."""
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    # 1. Env file drift between preflight and start_run is detected (409 plan_inputs_drifted)
    pf, err, code = mgr.preflight(
        {"line": "darvin", "target_id": "darvin:word_delivery"},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code == 200 and err is None and pf is not None and pf["can_start"] is True
    rec = mgr._plans[pf["plan_id"]]
    fp_paths = {item["path"] for item in rec["exec"]["input_fingerprints"]}
    assert str((mgr.secrets_dir / "rsi-lab-kaggle-provider.env").resolve()) in fp_paths
    assert str((tmp_path / "darvin-rsi-word-dr-gen2-20261207/gen2_thin.lock.json").resolve()) in fp_paths
    # Tamper with gateway env after preflight -> start_run must reject with 409 plan_inputs_drifted
    env_p = mgr.secrets_dir / "rsi-lab-kaggle-provider.env"
    env_p.write_text(env_p.read_text(encoding="utf-8") + "# mutated\n", encoding="utf-8")
    _, serr, scode = mgr.start_run({"plan_id": pf["plan_id"], "plan_hash": pf["plan_hash"], "allow_warnings": True})
    assert scode == 409 and serr is not None and serr.startswith("plan_inputs_drifted:")

    # 2. Escaping host_snapshot in RUN.json is rejected fail-closed during preflight
    outside_snap = tmp_path.parent / f"outside-snap-{tmp_path.name}"
    (outside_snap / "scripts").mkdir(parents=True, exist_ok=True)
    (outside_snap / "scripts/gen2_run.py").write_text("# evil\n", encoding="utf-8")
    rid = "gen2-ntl-evil-snap-20261207-0606"
    rdir = mgr.kaggle_output_root / rid
    (rdir / "inbox").mkdir(parents=True)
    priv = mgr.gen2_state_dir / rid
    priv.mkdir(parents=True)
    (priv / "RUN.json").write_text(
        json.dumps({
            "run_id": rid, "run_path": str(rdir), "host": "gpu03", "phase": "research", "session_id": "sess-evil",
            "writer_exited_at": 1796000000.0, "box_stopped": True,
            "host_snapshot": {"snapshot_path": str(outside_snap)},
        }),
        encoding="utf-8",
    )
    (priv / "LAUNCH_POLICY.json").write_text(json.dumps({"worker": "gpu03", "auth_mode": "subscription", "gpu": True, "gpus": 1, "gpu_indices": [5], "egress": {}, "platform": False}), encoding="utf-8")
    (priv / "JUDGE.json").write_text(json.dumps({"task": "kaggle", "kaggle": {"competition": "name-that-llm"}}), encoding="utf-8")
    pf_esc, err_esc, code_esc = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"start_mode": "resume", "resume_run_id": rid}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert pf_esc is None and code_esc == 400 and err_esc == "invalid_or_sealed_resume_run_id"
    # Direct reconstruction on escaping snapshot also refuses to bind snapshot_script and records error
    rt_probe = {"run_id": rid, "run_dir": str(rdir), "launch_policy": {}}
    mgr._reconstruct_kaggle_resume_locks(rt_probe, {}, line="kaggle")
    assert "snapshot_script" not in rt_probe
    assert str(rt_probe.get("snapshot_script_error") or "").startswith("forbidden_or_missing_snapshot_script:")


def test_p1_7_restored_preflight_guards_model_vision_and_gateway_env(tmp_path: Path) -> None:
    """P1-7: Restores Kaggle model/allowed_models check, PPT/Word vision=off block, and substantive gateway env var validation."""
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    # 1. Kaggle model mismatch vs contract/allowed_models -> fail-closed
    pf_m, err_m, code_m = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"worker": "gpu03", "gpu_indices": "6", "model": "gpt-6.2-sol"}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code_m == 200 and err_m is None and pf_m is not None
    assert pf_m["can_start"] is False
    assert any(c["id"] == "contract_model_parity" and c["status"] == "fail" for c in pf_m["checks"])

    # 2. Word Delivery forbids vision=off -> fail-closed
    pf_v, err_v, code_v = mgr.preflight(
        {"line": "darvin", "target_id": "darvin:word_delivery", "overrides": {"vision": "off"}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code_v == 200 and err_v is None and pf_v is not None
    assert pf_v["can_start"] is False
    assert any(c["id"] == "vision_capability_conflict" and c["status"] == "fail" for c in pf_v["checks"])

    # 3. Gateway env file with empty quoted API key fails substantive env var check
    (mgr.secrets_dir / "empty-gw.env").write_text('RSI_MODEL_BASE_URL=https://example.invalid\nRSI_MODEL_API_KEY=""\n', encoding="utf-8")
    pf_gw, err_gw, code_gw = mgr.preflight(
        {"line": "darvin", "target_id": "darvin:word_delivery", "overrides": {"gateway_profile": "empty-gw"}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code_gw == 200 and err_gw is None and pf_gw is not None
    assert pf_gw["can_start"] is False
    assert any(c["id"] in ("auth_credentials", "gateway_profile_capability") and c["status"] == "fail" for c in pf_gw["checks"])


def test_p1_8_ppt_h4_manifest_required_and_image_id_nonempty_validation(tmp_path: Path) -> None:
    """P1-8: PPT sealed baselines require valid H4_BASELINE_MANIFEST.json; image receipts require non-empty valid image_id."""
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    ppt_dir = tmp_path / "darvin-rsi-ppt322-office-k3ds-gen2-20261207"
    (ppt_dir / "memory").mkdir(parents=True)
    (ppt_dir / "memory/INDEX.md").write_text("# PPT Tree\n", encoding="utf-8")
    (ppt_dir / "darvin_gen2_runner.py").write_text("# --profile ok\n", encoding="utf-8")
    (ppt_dir / "gen2_thin.lock.json").write_text('{"version":"0.1.2"}\n', encoding="utf-8")
    _make_fake_venv_python(ppt_dir / ".venv/bin/python")
    (ppt_dir / "sealed_baselines/h4_cand").mkdir(parents=True)

    # Missing H4_BASELINE_MANIFEST.json -> sealed baseline NOT listed
    cat1 = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    ppt1 = next(t for t in cat1["targets"] if t["id"] == "darvin:ppt322")
    assert all(sp["kind"] != "darvin_sealed_baseline" for sp in ppt1["startpoints"])

    # Corrupt JSON H4_BASELINE_MANIFEST.json -> still NOT listed
    h4_p = ppt_dir / "sealed_baselines/H4_BASELINE_MANIFEST.json"
    h4_p.write_text("{corrupt json", encoding="utf-8")
    cat2 = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    ppt2 = next(t for t in cat2["targets"] if t["id"] == "darvin:ppt322")
    assert all(sp["kind"] != "darvin_sealed_baseline" for sp in ppt2["startpoints"])

    # Valid H4_BASELINE_MANIFEST.json -> sealed baseline listed
    h4_p.write_text(json.dumps({"schema": "ppt322-sealed-baseline-v1", "gen2_artifact_sha256": "a" * 64, "sealed_dir": str(ppt_dir / "sealed_baselines/h4_cand")}), encoding="utf-8")
    cat3 = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    ppt3 = next(t for t in cat3["targets"] if t["id"] == "darvin:ppt322")
    assert any(sp["id"] == "ppt-sealed:h4_cand" for sp in ppt3["startpoints"])

    # Empty image_id in office BUILD_RECEIPT.json -> PPT & Word both fail-closed
    office_rec = mgr.gen2_images_dir / "gen2-dev-office/BUILD_RECEIPT.json"
    office_rec.write_text(json.dumps({"image": {"tag": "gen2-dev:office", "image_id": ""}}), encoding="utf-8")
    pf_ppt, _, _ = mgr.preflight({"line": "darvin", "target_id": "darvin:ppt322"}, machines=fx["machines"], cockpit_available=True)
    assert pf_ppt is not None and pf_ppt["can_start"] is False
    assert any(c["id"] == "office_image_receipt" and c["status"] == "fail" for c in pf_ppt["checks"])

    # Empty image_id in full receipt -> Kaggle fails closed
    full_rec = next(mgr.gen2_images_dir.glob("gen2-dev-full-*.json"))
    full_rec.write_text(json.dumps({"tag": "gen2-dev:full", "image_id": ""}), encoding="utf-8")
    pf_k, _, _ = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"worker": "gpu03", "gpu_indices": "6"}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert pf_k is not None and pf_k["can_start"] is False
    assert any(c["id"] == "image_receipt" and c["status"] == "fail" for c in pf_k["checks"])


def test_p2_host_preflight_nonzero_rc_and_word_malformed_public_receipt_isolation(tmp_path: Path) -> None:
    """P2: _run_host_preflight fails closed on rc!=0 even if JSON says ok=true; malformed Word public receipt does not hide valid champions."""
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]
    orig_runner = mgr._runner

    # 1. Host returns rc=1 with misleading {"ok": true, "errors": []} -> MUST fail closed!
    def lying_host_runner(cmd, **kwargs):
        if "--preflight-only" in cmd:
            return subprocess.CompletedProcess(cmd, 1, stdout=json.dumps({"ok": True, "errors": [], "warnings": []}), stderr="boom")
        return orig_runner(cmd, **kwargs)

    mgr._runner = lying_host_runner
    pf, err, code = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"worker": "gpu03", "gpu_indices": "6"}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code == 200 and err is None and pf is not None
    assert pf["can_start"] is False
    assert any("host_preflight_nonzero_exit" in e for e in pf["errors"])
    mgr._runner = orig_runner

    # 2. Word champion discovery isolates a malformed public receipt (seats value is str instead of dict) so a sibling valid champion still appears
    bad_wr = mgr.darvin_output_root / "darvin-word-bad-receipt"
    bad_wr.mkdir(parents=True)
    bad_priv = mgr.gen2_state_dir / bad_wr.name
    (bad_priv / "host").mkdir(parents=True)
    (bad_priv / "RUN.json").write_text(json.dumps({"phase": "sealed", "writer_exited_at": 1796000000.0}), encoding="utf-8")
    (bad_priv / "host/FINAL_SELECTION_RECEIPT.json").write_text(json.dumps({"refs": ["c1"], "seats": {"c1": {"sha256": "a" * 64}}}), encoding="utf-8")
    (bad_wr / "FINAL_SELECTION_RECEIPT.json").write_text(json.dumps({"refs": ["c1"], "seats": {"c1": "not-a-dict"}}), encoding="utf-8")

    good_wr = mgr.darvin_output_root / "darvin-word-good-champ"
    good_wr.mkdir(parents=True)
    good_priv = mgr.gen2_state_dir / good_wr.name
    prom = good_priv / "host/promoted/c-good"
    (prom / "service").mkdir(parents=True)
    for rel in ("DARVIN_DELIVERY.json", "VALUES.yaml", "service/Dockerfile", "service/main.py"):
        (prom / rel).write_text("ok\n", encoding="utf-8")
    sha = _compute_gen2_artifact_hash(prom)
    assert sha is not None
    (good_priv / "RUN.json").write_text(json.dumps({"phase": "sealed", "writer_exited_at": 1796000001.0}), encoding="utf-8")
    rec_doc = {"refs": ["c-good"], "seats": {"c-good": {"sha256": sha}}, "dev_score": 0.91}
    (good_priv / "host/FINAL_SELECTION_RECEIPT.json").write_text(json.dumps(rec_doc), encoding="utf-8")
    (good_wr / "FINAL_SELECTION_RECEIPT.json").write_text(json.dumps(rec_doc), encoding="utf-8")

    champs = mgr._discover_word_sealed_champions(
        glob_pattern="darvin-word-*",
        required_files=("DARVIN_DELIVERY.json", "VALUES.yaml", "service/Dockerfile", "service/main.py"),
    )
    assert len(champs) == 1
    assert champs[0]["candidate_id"] == "c-good"


def test_p1_6_runtime_start_revalidates_snapshot_script_containment(tmp_path: Path) -> None:
    """P1-6 (runtime): start_run re-validates snapshot_dir/snapshot_script under run_dir via _safe_resolve_under."""
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    rid = "gen2-ntl-rt-snap-20261207-0707"
    rdir = mgr.kaggle_output_root / rid
    (rdir / "inbox").mkdir(parents=True)
    snap_script = rdir / "_host_snapshot/scripts/gen2_run.py"
    snap_script.parent.mkdir(parents=True)
    snap_script.write_text("import argparse\np = argparse.ArgumentParser()\np.add_argument('--resume', action='store_true')\n", encoding="utf-8")
    priv = mgr.gen2_state_dir / rid
    priv.mkdir(parents=True)
    (priv / "RUN.json").write_text(
        json.dumps({
            "run_id": rid, "run_path": str(rdir), "host": "gpu03", "phase": "research",
            "writer_exited_at": 1796000000.0, "box_stopped": True,
            "host_snapshot": {"snapshot_path": str(rdir / "_host_snapshot")},
        }),
        encoding="utf-8",
    )
    (priv / "LAUNCH_POLICY.json").write_text(
        json.dumps({"worker": "gpu03", "auth_mode": "subscription", "image_profile": "full", "thinking": "high", "gpu": True, "gpus": 1, "gpu_indices": [5], "egress": {}, "search_env_file": None, "platform": False}),
        encoding="utf-8",
    )
    (priv / "JUDGE.json").write_text(json.dumps({"task": "kaggle", "kaggle": {"competition": "name-that-llm"}}), encoding="utf-8")

    pf, err, code = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"start_mode": "resume", "resume_run_id": rid}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code == 200 and err is None and pf is not None and pf["can_start"] is True

    # Simulate tampered plan exec pointing snapshot_dir outside run_dir (even with fingerprints cleared)
    rec = mgr._plans[pf["plan_id"]]
    rec["exec"]["snapshot_dir"] = "/tmp"
    rec["exec"]["input_fingerprints"] = []
    mgr._save_plans_locked()
    _, serr, scode = mgr.start_run({"plan_id": pf["plan_id"], "plan_hash": pf["plan_hash"], "allow_warnings": True})
    assert scode == 409 and serr == "forbidden_snapshot_script"
