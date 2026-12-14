"""Regression tests for Kaggle gen2_run free Phanthy 8789 claude-opus-5-5 alt-worker wiring."""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from test_gen2_thin_ops import fixture_task
from integrations.gen2_thin.executor import Pi
from integrations.gen2_thin.profile import (
    DEFAULT_ALT_WORKER_KEY_FILE,
    DEFAULT_ALT_WORKER_MAX_CALLS,
    DEFAULT_ALT_WORKER_MIN_CREDITS,
    DEFAULT_ALT_WORKER_MODEL,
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
    assert args_en.alt_worker_model is None
    assert args_en.alt_worker_max_calls == DEFAULT_ALT_WORKER_MAX_CALLS
    assert args_en.alt_worker_key_file == DEFAULT_ALT_WORKER_KEY_FILE

    ctrl_en = gen2_run.resolve_launch_controls(args_en)
    alt_en = ctrl_en["alt_worker"]
    assert alt_en["enabled"] is True
    assert alt_en["model"] == "claude-opus-5-5"
    assert alt_en["accepted_upstream_models"] == ["claude-opus-5-5"]
    assert alt_en["origin"] == DEFAULT_ALT_WORKER_ORIGIN
    assert alt_en["max_calls_per_run"] == 10
    assert alt_en["min_remaining_total_credits"] == DEFAULT_ALT_WORKER_MIN_CREDITS
    assert alt_en["caller_scope"] == "director_only"

    # Finding #6: disabled without explicit --alt-worker-model preserves 06bca2d legacy default model parity
    args_off = parser.parse_args(["--task", "kaggle", "--mode", "live", "--no-alt-worker"])
    ctrl_off = gen2_run.resolve_launch_controls(args_off)
    assert ctrl_off["alt_worker"]["enabled"] is False
    assert ctrl_off["alt_worker"]["model"] == DEFAULT_ALT_WORKER_MODEL
    assert ctrl_off["alt_worker"]["accepted_upstream_models"] == [DEFAULT_ALT_WORKER_MODEL]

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


def _write_kaggle_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    budget_doc: dict,
    rules_text: str = "# Rules\nZero NIST.\n",
) -> tuple[Path, Path]:
    monkeypatch.setattr("integrations.gen2_ops.control_plane.current_host", lambda: "gpu16")
    binding = fixture_task(tmp_path / "kaggle-task")
    binding.root.chmod(0o700)
    contract = {
        **asdict(binding.task),
        "online_tools": ["web_search"],
        "auth_mode": "subscription",
        "pi_api": "openai-responses",
        "env_root": str(gen2_run.LOCAL / "alt-worker-test-env"),
        "model_budget": budget_doc,
        "model": budget_doc["pricing"]["model"],
        "context_window": budget_doc["pricing"]["context_window"],
    }
    contract_path = tmp_path / "kaggle_contract.json"
    rules_file = tmp_path / "rules.md"
    contract_path.write_text(json.dumps(contract), encoding="utf-8")
    rules_file.write_text(rules_text, encoding="utf-8")
    contract_path.chmod(0o600)
    rules_file.chmod(0o600)
    return contract_path, rules_file


def test_preflight_and_pi_agent_wiring_enabled_vs_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_key_file(tmp_path, monkeypatch)
    # Build minimal gateway env for subagent
    gw_env = tmp_path / "gw.env"
    gw_env.write_text("OPENAI_API_KEY=sk-test-subagent\nOPENAI_BASE_URL=http://127.0.0.1:4001/v1\n", encoding="utf-8")
    gw_env.chmod(0o600)

    budget_doc = {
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
    }
    contract_path, rules_file = _write_kaggle_fixture(tmp_path, monkeypatch, budget_doc=budget_doc)

    parser = gen2_run.build_parser()
    base_argv = [
        "--preflight-only",
        "--task", "kaggle",
        "--mode", "live",
        "--worker", "gpu16",
        "--auth-mode", "subscription",
        "--disable-search",
        "--disable-egress",
        "--disable-dr",
        "--kaggle-contract", str(contract_path),
        "--subagent-model", "phanrouter-PR-O-6.2-sol",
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
        subagent_model="phanrouter-PR-O-6.2-sol",
        alt_worker_model="claude-opus-5-5",
        alt_worker_name="alt-worker",
        alt_worker_api="anthropic-messages",
        alt_worker_max_calls=3,
    )
    pi.configure(
        pub, pf_on["opening_md_preview"],
        rules_summary=rules_file.read_text(encoding="utf-8"),
    )
    alt_md = (pub / "agents" / "alt-worker.md").read_text(encoding="utf-8")
    assert "claude-opus-5-5" in alt_md
    assert pf_on["agent_cards_preview"] == {
        path.name: path.read_text(encoding="utf-8") for path in (pub / "agents").glob("*.md")
    }
    assert set(pf_on["agent_cards_preview"]) == {"sol-worker.md", "alt-worker.md"}
    assert "sk-test-subagent" not in json.dumps(pf_on)
    assert not Path(args_on.run_dir).exists() and not Path(args_on.state_root).exists()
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
    assert set(pf_off["agent_cards_preview"]) == {"sol-worker.md"}
    assert rp_off["non_terminal_4xx_isolated_routes"] == []
    assert rp_off["retry_policy"]["non_terminal_4xx_isolated_routes"] == []
    assert not any(
        m["container_path"] == "/inputs/gen2/agents/alt-worker.md"
        for m in pf_off["mounted_readonly_files"]
    )


def test_real_enveda_mqc_10p_v3_preflight_with_opus55_alt_worker(tmp_path: Path) -> None:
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
        "--disable-search", "--disable-egress",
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
    options = dict(cwd=str(repo_root), env={**os.environ, "PYTHONPATH": str(repo_root)},
                   capture_output=True, text=True, timeout=30, check=False)
    contract = json.loads((task_dir / "kaggle_contract.json").read_bytes())
    lock = json.loads((task_dir / "VALIDATION_LOCK.json").read_bytes())
    locked_score = lock["t0_baseline"]["dev_score"]
    if contract.get("t0_dev_score") != locked_score:
        stale = subprocess.run(cmd, **options)
        assert stale.returncode != 0
        assert any("differs from the validation lock T0" in error for error in json.loads(stale.stdout)["errors"])

    # Verify the same launcher with a local override and preserve the historical task package.
    aligned = tmp_path / "aligned_contract.json"
    aligned.write_text(json.dumps({**contract, "t0_dev_score": locked_score}), encoding="utf-8")
    aligned.chmod(0o600)
    cmd[cmd.index("--kaggle-contract") + 1] = str(aligned)
    proc = subprocess.run(cmd, **options)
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


def test_finding3_kaggle_profile_omitting_alt_worker_model_defaults_to_opus55(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_key_file(tmp_path, monkeypatch)
    contract = tmp_path / "kaggle_contract.json"
    rules = tmp_path / "rules.md"
    contract.write_text("{}", encoding="utf-8")
    rules.write_text("# Rules\n", encoding="utf-8")

    # 1. Profile with alt_worker.enabled=true and omitted model -> defaults to claude-opus-5-5
    doc_omit = _base_profile_doc(tmp_path, line="kaggle-live", alt_enabled=True)
    doc_omit["target"]["contract_path"] = str(contract)
    doc_omit["target"]["rules_path"] = str(rules)
    doc_omit["alt_worker"] = {"enabled": True, "max_calls_per_run": 3, "key_file": DEFAULT_ALT_WORKER_KEY_FILE}
    prof_omit = tmp_path / "profile_omit_model.json"
    prof_omit.write_text(json.dumps(doc_omit), encoding="utf-8")

    _, args_omit = gen2_run.parse_and_validate_args(["--profile", str(prof_omit), "--preflight-only"])
    assert getattr(args_omit, "_profile_load_error", None) is None
    assert args_omit.alt_worker_model == "claude-opus-5-5"
    ctrl_omit = gen2_run.resolve_launch_controls(args_omit)
    assert ctrl_omit["alt_worker"]["model"] == "claude-opus-5-5"
    assert ctrl_omit["alt_worker"]["accepted_upstream_models"] == ["claude-opus-5-5"]

    # 2. Explicit claude-fable-5-2 in Kaggle profile is preserved
    doc_fable = _base_profile_doc(tmp_path, line="kaggle-live", alt_enabled=True, alt_model="claude-fable-5-2")
    doc_fable["target"]["contract_path"] = str(contract)
    doc_fable["target"]["rules_path"] = str(rules)
    prof_fable = tmp_path / "profile_fable.json"
    prof_fable.write_text(json.dumps(doc_fable), encoding="utf-8")

    _, args_fable = gen2_run.parse_and_validate_args(["--profile", str(prof_fable), "--preflight-only"])
    assert args_fable.alt_worker_model == "claude-fable-5-2"
    ctrl_fable = gen2_run.resolve_launch_controls(args_fable)
    assert ctrl_fable["alt_worker"]["model"] == "claude-fable-5-2"


def test_finding4_subagent_and_primary_model_conflict_with_director_only_alt_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_key_file(tmp_path, monkeypatch)
    budget_doc = {
        "max_cost_usd": "10.00",
        "pricing": {
            "model": "gpt-6.2-astra",
            "context_window": 200000,
            "max_output_tokens": 8192,
            "input_per_million": "1.25",
            "output_per_million": "10.0",
        },
    }
    contract_path, rules_file = _write_kaggle_fixture(tmp_path, monkeypatch, budget_doc=budget_doc, rules_text="# Rules\n")

    # --subagent-model claude-opus-5-5 collides with director_only alt_worker (claude-opus-5-5) -> fail closed in preflight
    _, args_clash = gen2_run.parse_and_validate_args([
        "--preflight-only",
        "--task", "kaggle",
        "--mode", "live",
        "--worker", "gpu16",
        "--auth-mode", "subscription",
        "--disable-search",
        "--disable-egress",
        "--disable-dr",
        "--kaggle-contract", str(contract_path),
        "--subagent-model", "claude-opus-5-5",
        "--rules", str(rules_file),
        "--run-dir", str(tmp_path / "run-clash"),
        "--state-root", str(tmp_path / "state"),
        "--no-default-skills",
        "--enable-alt-worker",
    ])
    pf = gen2_run.preflight_only(args_clash)
    assert pf["ok"] is False
    assert any("alt_worker_subagent_model_conflict" in e for e in pf["errors"])

    # budget_route also rejects colliding subagent_route & alt_worker_route fail-closed
    with pytest.raises(ValueError, match="alt_worker_subagent_model_conflict"):
        gen2_run._validate_alt_worker_model_disjoint(
            {"model": "claude-opus-5-5"},
            primary_model="gpt-6.2-astra",
            subagent_model="claude-opus-5-5",
        )
    with pytest.raises(ValueError, match="alt_worker_primary_model_conflict"):
        gen2_run._validate_alt_worker_model_disjoint(
            {"model": "claude-opus-5-5"},
            primary_model="claude-opus-5-5",
            subagent_model="phanrouter-PR-O-6.2-sol",
        )

    # Disabling alt_worker resolves the conflict cleanly
    _, args_ok = gen2_run.parse_and_validate_args([
        "--preflight-only",
        "--task", "kaggle",
        "--mode", "live",
        "--worker", "gpu16",
        "--auth-mode", "subscription",
        "--disable-search",
        "--disable-egress",
        "--disable-dr",
        "--kaggle-contract", str(contract_path),
        "--subagent-model", "claude-opus-5-5",
        "--rules", str(rules_file),
        "--run-dir", str(tmp_path / "run-ok"),
        "--state-root", str(tmp_path / "state"),
        "--no-default-skills",
        "--no-alt-worker",
    ])
    pf_ok = gen2_run.preflight_only(args_ok)
    assert pf_ok["ok"] is True, pf_ok["errors"]


def test_finding5_alt_worker_max_calls_rejects_zero_negative_and_overflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_key_file(tmp_path, monkeypatch)
    for bad in (0, -1, 31):
        with pytest.raises(SystemExit):
            gen2_run.parse_and_validate_args(["--task", "kaggle", "--mode", "live", "--alt-worker-max-calls", str(bad)])

        _, args_pf = gen2_run.parse_and_validate_args([
            "--preflight-only", "--task", "kaggle", "--mode", "live", "--alt-worker-max-calls", str(bad),
        ])
        assert getattr(args_pf, "_profile_load_error", None) is not None
        assert "max_calls_per_run" in args_pf._profile_load_error

        # Direct resolve_alt_worker_route must NEVER silently mutate 0 -> 3!
        with pytest.raises(ValueError, match="max_calls_per_run"):
            gen2_run.resolve_alt_worker_route({
                "alt_worker": {
                    "enabled": True,
                    "model": "claude-opus-5-5",
                    "max_calls_per_run": bad,
                    "key_file": DEFAULT_ALT_WORKER_KEY_FILE,
                }
            })


def test_finding6_disabled_alt_worker_preserves_06bca2d_resume_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_key_file(tmp_path, monkeypatch)
    frozen_06bca2d = {
        "schema_version": "gen2-launch-policy/v1",
        "mode": "live",
        "alt_worker": {
            "enabled": False,
            "model": "claude-fable-5-2",
            "accepted_upstream_models": ["claude-fable-5-2"],
            "max_calls_per_run": 3,
            "max_turns_per_session": 20,
        },
    }
    # 1. Exact disabled candidate with opus-5-5 model label still passes disabled-to-disabled resume compare
    cand_disabled_opus = {
        **frozen_06bca2d,
        "alt_worker": {
            **frozen_06bca2d["alt_worker"],
            "model": "claude-opus-5-5",
            "accepted_upstream_models": ["claude-opus-5-5"],
        },
    }
    gen2_run._compare_resume_launch_policy(frozen_06bca2d, cand_disabled_opus)

    # 2. Flipping enabled False -> True MUST still fail closed as resume policy drift!
    cand_enabled = {
        **frozen_06bca2d,
        "alt_worker": {
            **frozen_06bca2d["alt_worker"],
            "enabled": True,
        },
    }
    with pytest.raises(ValueError, match="drifted field\\(s\\): alt_worker"):
        gen2_run._compare_resume_launch_policy(frozen_06bca2d, cand_enabled)


def test_finding7_frozen_snapshot_argv_translation_and_guard(tmp_path: Path) -> None:
    # 1. 06bca2d-era snapshot: has --alt-worker / --alt-worker-model, lacks --enable-alt-worker
    snap_06bca2d = tmp_path / "snap_06bca2d.py"
    snap_06bca2d.write_text(
        'parser.add_argument("--alt-worker")\nparser.add_argument("--alt-worker-model")\n'
        'parser.add_argument("--alt-worker-max-calls")\nparser.add_argument("--alt-worker-key-file")\n',
        encoding="utf-8",
    )
    translated = gen2_run._translate_argv_for_frozen_snapshot(
        ["--resume", "--run-dir", "/r", "--enable-alt-worker", "--alt-worker-model", "claude-opus-5-5"],
        snap_06bca2d,
    )
    assert translated == ["--resume", "--run-dir", "/r", "--alt-worker", "--alt-worker-model", "claude-opus-5-5"]

    # 2. Pre-v0.1.2 legacy snapshot: lacks all alt-worker flags
    snap_legacy = tmp_path / "snap_legacy.py"
    snap_legacy.write_text('parser.add_argument("--resume")\n', encoding="utf-8")
    # Disabled flags are dropped cleanly
    dropped = gen2_run._translate_argv_for_frozen_snapshot(
        ["--resume", "--no-alt-worker", "--alt-worker-max-calls", "3", "--alt-worker-model=claude-opus-5-5"],
        snap_legacy,
    )
    assert dropped == ["--resume"]
    # Enabling alt-worker against legacy snapshot fails closed cleanly
    with pytest.raises(ValueError, match="frozen_snapshot_unsupported_alt_worker"):
        gen2_run._translate_argv_for_frozen_snapshot(["--resume", "--enable-alt-worker"], snap_legacy)
    with pytest.raises(ValueError, match="frozen_snapshot_unsupported_alt_worker_flag"):
        gen2_run._translate_argv_for_frozen_snapshot(["--resume", "--alt-worker-max-calls", "3"], snap_legacy)

    # 3. Current snapshot: preserves --enable-alt-worker unchanged
    snap_current = tmp_path / "snap_current.py"
    snap_current.write_text('parser.add_argument("--enable-alt-worker")\nparser.add_argument("--alt-worker")\n', encoding="utf-8")
    kept = gen2_run._translate_argv_for_frozen_snapshot(["--resume", "--enable-alt-worker"], snap_current)
    assert kept == ["--resume", "--enable-alt-worker"]
