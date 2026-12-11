"""Regression tests for 24020 launcher free Phanthy 8789 claude-opus-5-5 alt-worker wiring."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict

from board.launcher import LauncherManager
from tests.test_launcher import _build_fixture_env


def _install_preflight_echo_runner(script_path: Path) -> None:
    """Replace stub runner with a lightweight script that mirrors gen2_run --preflight-only output."""
    script_path.write_text(
        """#!/usr/bin/env python3
import json, sys
from pathlib import Path

profile_path = None
for i, arg in enumerate(sys.argv[1:]):
    if arg == "--profile" and i + 2 <= len(sys.argv) - 1:
        profile_path = Path(sys.argv[i + 2])
doc = json.loads(profile_path.read_text(encoding="utf-8"))
mr = doc["model_routing"]
alt = doc.get("alt_worker") or {}
alt_on = bool(alt.get("enabled"))
allowed = [mr["model"]]
if mr.get("subagent_enabled") and mr.get("subagent_model"):
    allowed.append(mr["subagent_model"])
if alt_on:
    allowed.append(alt["model"])
isolated = ["alt_worker"] if alt_on else []
print(json.dumps({
    "ok": True,
    "errors": [],
    "warnings": [],
    "schema_version": doc["schema_version"],
    "line": doc["line"],
    "purity_tag": "warm",
    "resolved_policy": {
        "alt_worker": alt,
        "allowed_models": allowed,
        "non_terminal_4xx_isolated_routes": isolated,
        "retry_policy": {"non_terminal_4xx_isolated_routes": isolated},
        "adapters": {
            "alt_worker": "PhanthyOpus55" if (alt_on and alt.get("model") == "claude-opus-5-5") else ("PhanthyFable52" if alt_on else "Disabled"),
        },
    },
    "mounted_readonly_files": (
        [{"container_path": "/inputs/gen2/agents/alt-worker.md", "host_path": "<generated>", "kind": "agent_card"}]
        if alt_on else []
    ),
    "opening_md_preview": f'subagent_start(agent="alt-worker", model="{alt.get("model")}")' if alt_on else "",
}))
""",
        encoding="utf-8",
    )
    script_path.chmod(0o755)


import subprocess


def _wrap_mgr_preflight_echo(mgr: LauncherManager, script_path: Path) -> None:
    """Route --preflight-only calls to our real echo script while keeping systemd stubs intact."""
    _install_preflight_echo_runner(script_path)
    orig_runner = mgr._runner

    def _run(cmd, **kwargs):
        cmd_list = [str(x) for x in cmd]
        if "--preflight-only" in cmd_list and "--profile" in cmd_list:
            return subprocess.run(
                [sys.executable, str(script_path), *cmd_list[cmd_list.index("--profile"):]],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        return orig_runner(cmd, **kwargs)

    mgr._runner = _run


def test_launcher_defaults_and_preflight_opus55_with_isolated_routes_and_zero_agy(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]
    _wrap_mgr_preflight_echo(mgr, mgr.kaggle_repo_dir / "scripts" / "gen2_run.py")

    cat = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    param_map = {p["key"]: p for p in cat["param_schema"]}
    assert param_map["alt_worker_model"]["default"] == "claude-opus-5-5"
    assert param_map["alt_worker_model"]["options"][0]["value"] == "claude-opus-5-5"
    assert param_map["alt_worker_max_calls"]["default"] == 10

    target_map = {t["id"]: t for t in cat["targets"]}
    assert target_map["kaggle:name-that-llm"]["defaults"]["alt_worker_model"] == "claude-opus-5-5"
    assert target_map["kaggle:name-that-llm"]["defaults"]["alt_worker_max_calls"] == 10
    darvin_targets = [t for t in cat["targets"] if t["line"] == "darvin"]
    assert darvin_targets
    for dt in darvin_targets:
        assert dt["defaults"]["alt_worker_model"] == "claude-opus-5-5"

    # Preflight with alt_worker enabled on Kaggle target
    pf, err, code = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {
                "alt_worker_enabled": True,
                "alt_worker_model": "claude-opus-5-5",
                "alt_worker_max_calls": 3,
            },
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code == 200 and err is None and pf is not None
    assert pf["ok"] is True and pf["can_start"] is True

    lp: Dict[str, Any] = pf["launch_profile_preview"]
    assert lp["alt_worker"]["enabled"] is True
    assert lp["alt_worker"]["model"] == "claude-opus-5-5"
    assert lp["alt_worker"]["accepted_upstream_models"] == ["claude-opus-5-5"]
    assert lp["alt_worker"]["origin"] == "http://127.0.0.1:8789"
    assert lp["alt_worker"]["max_calls_per_run"] == 3
    assert lp["alt_worker"]["key_file"] == "~/.config/phanthy-local-api/api-key"

    rp: Dict[str, Any] = pf["resolved_policy"]
    assert "claude-opus-5-5" in rp["allowed_models"]
    assert all("agy" not in m.lower() for m in rp["allowed_models"])
    assert rp["non_terminal_4xx_isolated_routes"] == ["alt_worker"]
    assert rp["retry_policy"]["non_terminal_4xx_isolated_routes"] == ["alt_worker"]
    assert rp["adapters"]["alt_worker"] == "PhanthyOpus55"
    assert "--profile" in pf["command_preview"]["argv"]

    # Disabled cleanly clears isolated routes and omits alt_worker model from allowed_models
    pf_off, err_off, code_off = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"alt_worker_enabled": False},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code_off == 200 and err_off is None and pf_off is not None
    assert pf_off["launch_profile_preview"]["alt_worker"]["enabled"] is False
    assert pf_off["resolved_policy"]["non_terminal_4xx_isolated_routes"] == []
    assert "claude-opus-5-5" not in pf_off["resolved_policy"]["allowed_models"]


def test_launcher_rejects_rsi_research_and_agy_models(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    for research_line in ("research", "rsi-research"):
        pf, err, code = mgr.preflight(
            {
                "line": research_line,
                "target_id": "research:traffic",
                "overrides": {"alt_worker_enabled": True, "alt_worker_model": "claude-opus-5-5"},
            },
            machines=fx["machines"],
            cockpit_available=True,
        )
        assert pf is None and code == 400 and err == "research_line_not_enabled"

    for bad_model in ("agy-claude-opus-5-5", "agy-opus", "claude-opus-4-6"):
        pf_bad, err_bad, code_bad = mgr.preflight(
            {
                "line": "kaggle",
                "target_id": "kaggle:name-that-llm",
                "overrides": {"alt_worker_enabled": True, "alt_worker_model": bad_model},
            },
            machines=fx["machines"],
            cockpit_available=True,
        )
        assert pf_bad is None and code_bad == 400 and err_bad is not None


def test_launcher_ui_allows_instant_alt_worker_toggle() -> None:
    js_path = Path(__file__).resolve().parents[1] / "web" / "js" / "launcher.js"
    js_text = js_path.read_text(encoding="utf-8")
    direct_controls = js_text.partition("const directlyEditable = [")[2].partition("].includes(param.key)")[0]
    assert '"alt_worker_enabled"' in direct_controls


def test_launcher_rejects_subagent_alt_worker_model_conflict_and_uses_accurate_pro_label(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]
    cat = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    param_map = {p["key"]: p for p in cat["param_schema"]}
    opt0 = param_map["alt_worker_model"]["options"][0]
    assert opt0["value"] == "claude-opus-5-5"
    assert "Pro · 积分减半" in opt0["label"]
    assert "免费" not in opt0["label"]

    pf_clash, err_clash, code_clash = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {
                "subagent_enabled": True,
                "subagent_model": "claude-opus-5-5",
                "alt_worker_enabled": True,
                "alt_worker_model": "claude-opus-5-5",
            },
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code_clash == 400 and pf_clash is None and err_clash == "invalid_option:subagent_model"
