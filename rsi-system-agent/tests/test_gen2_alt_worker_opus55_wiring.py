"""Regression tests for Kaggle gen2_run free Phanthy 8789 claude-opus-5-5 alt-worker wiring."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from integrations.gen2_thin.executor import Pi
from integrations.gen2_thin.profile import (
    DEFAULT_ALT_WORKER_KEY_FILE,
    DEFAULT_ALT_WORKER_MAX_CALLS,
    DEFAULT_ALT_WORKER_ORIGIN,
    load_profile,
)
from scripts import gen2_run


def _write_key_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    key_dir = tmp_path / ".config" / "phanthy-local-api"
    key_dir.mkdir(parents=True, exist_ok=True)
    key_file = key_dir / "api-key"
    key_file.write_text("pk-test-opus55-key-0123456789\n", encoding="utf-8")
    key_file.chmod(0o600)
    monkeypatch.setenv("HOME", str(tmp_path))
    return key_file


def _base_profile_doc(tmp_path: Path, *, line: str = "kaggle-live", alt_enabled: bool = True, alt_model: str = "claude-opus-5-5") -> dict:
    return {
        "schema_version": "gen2-profile/v1",
        "line": line,
        "run_id": "test-alt-worker-run",
        "run_dir": str(tmp_path / "run"),
        "state_root": str(tmp_path / "state"),
        "target": {
            "competition_or_board": "enveda-CASMI26-molecule-id-mass-spectra",
            "mode": "replay" if line == "rsi-research" else "live",
        },
        "startpoint": {
            "mode": "warm",
            "startpoint_id": "sp-1",
            "startpoint_kind": "history_carryover",
            "tree_enabled": False,
        },
        "resources": {
            "worker": "gpu16",
            "gpu_enabled": False,
            "gpus": 1,
            "cpus": 4,
            "memory_gib": 16,
            "shm_gib": 4,
            "pids": 256,
        },
        "timing_budget": {
            "seconds": 3600,
            "seal_buffer": 300,
            "score_timeout": 120,
            "delivery_timeout": 120,
            "early_finish": "allow",
        },
        "model_routing": {
            "auth_mode": "subscription",
            "model": "gpt-6.2-astra",
            "pi_api": "openai-responses",
            "thinking": "high",
            "subagent_enabled": False,
        },
        "network_research": {
            "l1_search": {"enabled": False},
            "l2_egress": {"enabled": False},
            "l3_dr": {"enabled": False},
            "fetch": {"enabled": False},
            "paper": {"enabled": False},
        },
        "alt_worker": {
            "enabled": alt_enabled,
            "model": alt_model,
            "max_calls_per_run": 3,
            "key_file": DEFAULT_ALT_WORKER_KEY_FILE,
        },
        "submission": {"enabled": False, "accounts": []},
        "post_run": {"auto_u_local": False, "update_tree_if_uncontested": False, "notify_on_complete": False},
    }


def test_cli_flags_default_to_opus55_and_support_enable_and_disable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_key_file(tmp_path, monkeypatch)
    parser = gen2_run.build_parser()

    args_en = parser.parse_args(["--task", "kaggle", "--mode", "live", "--enable-alt-worker"])
    assert args_en.enable_alt_worker is True
    assert args_en.alt_worker_model == "claude-opus-5-5"
    assert args_en.alt_worker_max_calls == DEFAULT_ALT_WORKER_MAX_CALLS
    assert args_en.alt_worker_key_file == DEFAULT_ALT_WORKER_KEY_FILE

    ctrl_en = gen2_run.resolve_launch_controls(args_en)
    alt_en = ctrl_en["alt_worker"]
    assert alt_en["enabled"] is True
    assert alt_en["model"] == "claude-opus-5-5"
    assert alt_en["accepted_upstream_models"] == ["claude-opus-5-5"]
    assert alt_en["origin"] == DEFAULT_ALT_WORKER_ORIGIN
    assert alt_en["max_calls_per_run"] == 3
    assert alt_en["caller_scope"] == "director_only"

    args_off = parser.parse_args(["--task", "kaggle", "--mode", "live", "--no-alt-worker"])
    ctrl_off = gen2_run.resolve_launch_controls(args_off)
    assert ctrl_off["alt_worker"]["enabled"] is False

    args_conflict = parser.parse_args(["--task", "kaggle", "--mode", "live", "--enable-alt-worker", "--no-alt-worker"])
    with pytest.raises(ValueError, match="conflicting_alt_worker_flags"):
        gen2_run.resolve_launch_controls(args_conflict)


def test_rsi_research_strictly_forbids_alt_worker_profile_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_key_file(tmp_path, monkeypatch)
    prof_path = tmp_path / "research_profile.json"
    prof_path.write_text(
        json.dumps(_base_profile_doc(tmp_path, line="rsi-research", alt_enabled=True, alt_model="claude-opus-5-5")),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="rsi_research_forbids_alt_worker"):
        load_profile(prof_path)

    # CLI fail-closed if research task explicitly requests --enable-alt-worker
    parser = gen2_run.build_parser()
    args = parser.parse_args(["--task", "kaggle", "--mode", "live", "--enable-alt-worker"])
    args.task = "research"
    with pytest.raises(ValueError, match="rsi_research_forbids_alt_worker"):
        gen2_run.resolve_launch_controls(args)


def test_preflight_and_pi_agent_wiring_enabled_vs_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_key_file(tmp_path, monkeypatch)
    # Build minimal gateway env for subagent
    gw_env = tmp_path / "gw.env"
    gw_env.write_text("OPENAI_API_KEY=sk-test-subagent\nOPENAI_BASE_URL=http://127.0.0.1:4001/v1\n", encoding="utf-8")

    # Minimal synthetic model_budget
    budget_file = tmp_path / "model_budget.json"
    budget_file.write_text(
        json.dumps({
            "max_cost_usd": "10.00",
            "pricing": {
                "model": "gpt-6.2-astra",
                "context_window": 200000,
                "max_output_tokens": 8192,
                "input_per_million": "1.25",
                "output_per_million": "10.0",
            },
            "subagent_model": "phanrouter-PR-O-6.2-sol",
            "subagent_pricing": {
                "model": "phanrouter-PR-O-6.2-sol",
                "context_window": 200000,
                "max_output_tokens": 8192,
                "input_per_million": "0.5",
                "output_per_million": "2.0",
            },
        }),
        encoding="utf-8",
    )
    rules_file = tmp_path / "rules.md"
    rules_file.write_text("# Rules\nZero NIST.\n", encoding="utf-8")

    parser = gen2_run.build_parser()
    base_argv = [
        "--preflight-only",
        "--task", "traffic",
        "--mode", "live",
        "--dry-run",
        "--worker", "gpu16",
        "--auth-mode", "subscription",
        "--model-budget", str(budget_file),
        "--subagent-upstream", "gateway",
        "--subagent-gateway-env", str(gw_env),
        "--rules", str(rules_file),
        "--run-dir", str(tmp_path / "run-enabled"),
        "--state-root", str(tmp_path / "state"),
        "--no-default-skills",
    ]

    # Enabled with default claude-opus-5-5
    args_on = parser.parse_args([*base_argv, "--enable-alt-worker", "--alt-worker-max-calls", "3"])
    pf_on = gen2_run.preflight_only(args_on)
    assert pf_on["ok"] is True, pf_on["errors"]
    rp_on = pf_on["resolved_policy"]
    assert rp_on["alt_worker"]["enabled"] is True
    assert rp_on["alt_worker"]["model"] == "claude-opus-5-5"
    assert rp_on["alt_worker"]["max_calls_per_run"] == 3
    assert rp_on["adapters"]["alt_worker"] == "PhanthyOpus55"
    assert "claude-opus-5-5" in rp_on["allowed_models"]
    assert all("agy" not in m.lower() for m in rp_on["allowed_models"])
    assert rp_on["non_terminal_4xx_isolated_routes"] == ["alt_worker"]
    assert rp_on["retry_policy"]["non_terminal_4xx_isolated_routes"] == ["alt_worker"]
    assert any(
        m["container_path"] == "/inputs/gen2/agents/alt-worker.md" and m["kind"] == "agent_card"
        for m in pf_on["mounted_readonly_files"]
    )
    assert 'subagent_start(agent="alt-worker"' in pf_on["opening_md_preview"]
    assert "claude-opus-5-5" in pf_on["opening_md_preview"]

    # Verify Pi.configure auto-generates agents/alt-worker.md with claude-opus-5-5
    pub = tmp_path / "public-config"
    pub.mkdir()
    pi = Pi(
        "gpt-6.2-astra", "openai-responses", 200000, 8192, False,
        alt_worker_model="claude-opus-5-5",
        alt_worker_name="alt-worker",
        alt_worker_api="anthropic-messages",
        alt_worker_max_calls=3,
    )
    pi.configure(pub, pf_on["opening_md_preview"])
    alt_md = (pub / "agents" / "alt-worker.md").read_text(encoding="utf-8")
    assert "claude-opus-5-5" in alt_md
    assert "claude-opus-5-5" in pi.configured_models()
    assert all("agy" not in m.lower() for m in pi.configured_models())

    # Disabled via --no-alt-worker
    args_off = parser.parse_args([*base_argv, "--no-alt-worker"])
    pf_off = gen2_run.preflight_only(args_off)
    assert pf_off["ok"] is True, pf_off["errors"]
    rp_off = pf_off["resolved_policy"]
    assert rp_off["alt_worker"]["enabled"] is False
    assert rp_off["adapters"]["alt_worker"] == "Disabled"
    assert "claude-opus-5-5" not in rp_off["allowed_models"]
    assert rp_off["non_terminal_4xx_isolated_routes"] == []
    assert rp_off["retry_policy"]["non_terminal_4xx_isolated_routes"] == []
    assert not any(
        m["container_path"] == "/inputs/gen2/agents/alt-worker.md"
        for m in pf_off["mounted_readonly_files"]
    )


def test_real_enveda_mqc_10p_v3_preflight_with_opus55_alt_worker() -> None:
    task_dir = Path.home() / ".local/state/gen2-tasks/enveda-mqc-10p-v3"
    gw_env = Path.home() / ".config/rsi-secrets/rsi-lab-kaggle-provider.env"
    key_file = Path.home() / ".config/phanthy-local-api/api-key"
    if not (task_dir.is_dir() and (task_dir / "kaggle_contract.json").is_file() and gw_env.is_file() and key_file.is_file()):
        pytest.skip("GPU16 enveda-mqc-10p-v3 contract or credentials unavailable in this environment")

    repo_root = Path(__file__).resolve().parents[1]
    cmd = [
        sys.executable,
        "-B",
        str(repo_root / "scripts" / "gen2_run.py"),
        "--preflight-only",
        "--task", "kaggle",
        "--mode", "live",
        "--auth-mode", "subscription",
        "--subagent-upstream", "gateway",
        "--subagent-gateway-env", str(gw_env),
        "--kaggle-contract", str(task_dir / "kaggle_contract.json"),
        "--platform-config", str(task_dir / "platform_config.json"),
        "--rules", str(task_dir / "rules.md"),
        "--run-dir", "/mnt/zt/disk4/rsi-competition-20261126/preflight-pytest-enveda-opus55",
        "--worker", "auto",
        "--enable-alt-worker",
        "--alt-worker-max-calls", "3",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        env={**os.environ, "PYTHONPATH": str(repo_root)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    doc = json.loads(proc.stdout)
    assert doc["ok"] is True, doc["errors"]
    rp = doc["resolved_policy"]
    assert rp["alt_worker"]["enabled"] is True
    assert rp["alt_worker"]["model"] == "claude-opus-5-5"
    assert rp["alt_worker"]["max_calls_per_run"] == 3
    assert rp["adapters"]["alt_worker"] == "PhanthyOpus55"
    assert "claude-opus-5-5" in rp["allowed_models"]
    assert all("agy" not in m.lower() for m in rp["allowed_models"])
    assert rp["non_terminal_4xx_isolated_routes"] == ["alt_worker"]
    assert rp["retry_policy"]["non_terminal_4xx_isolated_routes"] == ["alt_worker"]
