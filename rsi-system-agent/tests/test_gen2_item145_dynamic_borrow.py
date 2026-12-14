"""Regression tests for Item #145: pure-CPU main container + cross-host dynamic GPU borrow wiring."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_thin import cli
from integrations.gen2_thin._gpu import GpuContract, GpuLedger
from integrations.gen2_thin.executor import opening
from integrations.gen2_thin.gpu_runner import GpuJobRunner, GpuProcess, RawGpuCard
from integrations.gen2_thin.profile import parse_profile, validate_resume_policy
from integrations.gen2_thin.service import Host, HostSocket
from integrations.gen2_ops import run_preflight
from scripts import gen2_run
from tests.test_gen2_gpu_runner import _FakeDocker, _card


def _base_kaggle_profile(tmp_path: Path, **res_overrides) -> dict:
    contract_dir = tmp_path / "task"
    contract_dir.mkdir(parents=True, exist_ok=True)
    contract_p = contract_dir / "kaggle_contract.json"
    rules_p = contract_dir / "rules.md"
    rules_p.write_text("# Rules\nNo external leakage.\n", encoding="utf-8")
    gw_env = tmp_path / "gw.env"
    gw_env.write_text("RSI_MODEL_BASE_URL=http://127.0.0.1:4000\nKAGGLE_PHANROUTER_API_KEY=k\n", encoding="utf-8")
    gw_env.chmod(0o600)
    resources = {
        "worker": "gpu16",
        "cpus": 16,
        "memory_gib": 64,
        "shm_gib": 16,
        "pids": 1024,
        "image_profile": "full",
        **res_overrides,
    }
    return {
        "schema_version": "gen2-profile/v1",
        "line": "kaggle-live",
        "target": {
            "competition_or_board": "name-that-llm",
            "contract_path": str(contract_p),
            "rules_path": str(rules_p),
            "task": "kaggle",
            "mode": "live",
        },
        "startpoint": {
            "mode": "warm",
            "tree_enabled": False,
            "tree_writeback_enabled": False,
        },
        "resources": resources,
        "timing_budget": {
            "seconds": 3600,
            "seal_buffer": 300,
            "early_finish": "deny",
        },
        "model_routing": {
            "auth_mode": "gateway",
            "model": "gpt-6.2-astra",
            "gateway_env_file": str(gw_env),
        },
        "network_research": {
            "l1_search": {"enabled": False},
            "l2_egress": {"enabled": False},
            "l3_dr": {"enabled": False},
            "fetch": {"enabled": False},
            "paper": {"enabled": False},
        },
        "submission": {
            "enabled": False,
            "accounts": [],
            "allow_main_account_explicit_ack": False,
        },
        "post_run": {
            "auto_u_local": False,
            "update_tree_if_uncontested": False,
            "notify_on_complete": False,
        },
    }


def test_profile_parse_dynamic_borrow_normalization_and_conflicts(tmp_path: Path) -> None:
    # 1. Backward compatibility: omitted fields default to dedicated + False
    legacy = parse_profile(_base_kaggle_profile(tmp_path))
    assert legacy["resources"]["gpu_borrow_mode"] == "dedicated"
    assert legacy["resources"]["gpu_borrow_allow_idle_serving"] is False
    assert legacy["resources"]["gpu_enabled"] is True
    assert legacy["resources"]["gpus"] == 1

    # 2. cpu_dynamic_borrow normalizes main container to pure CPU (gpu_enabled=False, gpus=0, gpu_indices=None)
    dyn = parse_profile(
        _base_kaggle_profile(
            tmp_path,
            gpu_borrow_mode="cpu_dynamic_borrow",
            gpu_borrow_allow_idle_serving=True,
            gpu_enabled=False,
            gpus=0,
            gpu_indices=[],
        )
    )
    assert dyn["resources"]["gpu_borrow_mode"] == "cpu_dynamic_borrow"
    assert dyn["resources"]["gpu_borrow_allow_idle_serving"] is True
    assert dyn["resources"]["gpu_enabled"] is False
    assert dyn["resources"]["gpus"] == 0
    assert dyn["resources"]["gpu_indices"] is None

    # Also accepts omitted gpu_enabled / gpus / gpu_indices in cpu_dynamic_borrow mode
    dyn_omitted = parse_profile(
        _base_kaggle_profile(tmp_path, gpu_borrow_mode="cpu_dynamic_borrow")
    )
    assert dyn_omitted["resources"]["gpu_enabled"] is False
    assert dyn_omitted["resources"]["gpus"] == 0
    assert dyn_omitted["resources"]["gpu_indices"] is None

    # 3. Conflicts fail-closed
    with pytest.raises(ValueError, match="conflicts with resources.gpu_enabled=true"):
        parse_profile(_base_kaggle_profile(tmp_path, gpu_borrow_mode="cpu_dynamic_borrow", gpu_enabled=True))
    with pytest.raises(ValueError, match="conflicts with resources.gpus > 0"):
        parse_profile(_base_kaggle_profile(tmp_path, gpu_borrow_mode="cpu_dynamic_borrow", gpus=1))
    with pytest.raises(ValueError, match="conflicts with non-empty resources.gpu_indices"):
        parse_profile(_base_kaggle_profile(tmp_path, gpu_borrow_mode="cpu_dynamic_borrow", gpu_indices=[0]))
    with pytest.raises(ValueError, match="gpu_borrow_mode"):
        parse_profile(_base_kaggle_profile(tmp_path, gpu_borrow_mode="magic"))
    with pytest.raises(ValueError, match="gpu_borrow_allow_idle_serving"):
        parse_profile(_base_kaggle_profile(tmp_path, gpu_borrow_allow_idle_serving="yes"))

    # 4. Forbidden in rsi-research and replay modes (fail-closed)
    research_doc = _base_kaggle_profile(tmp_path, gpu_borrow_mode="cpu_dynamic_borrow")
    research_doc["line"] = "rsi-research"
    research_doc["target"]["mode"] = "replay"
    research_doc["target"]["task"] = "research"
    with pytest.raises(ValueError, match="dynamic_gpu_borrow_requires_live_mode"):
        parse_profile(research_doc)

    replay_idle_doc = _base_kaggle_profile(tmp_path, gpu_borrow_allow_idle_serving=True)
    replay_idle_doc["target"]["mode"] = "replay"
    with pytest.raises(ValueError, match="dynamic_gpu_borrow_requires_live_mode"):
        parse_profile(replay_idle_doc)


def test_cli_bidirectional_allow_idle_serving_override_and_mem_gib_alias(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    run_dir = tmp_path / "run"
    priv_dir = tmp_path / "priv"
    (run_dir / "work").mkdir(parents=True)
    priv_dir.mkdir(parents=True)

    h3 = GpuProcess(pid=77, process_name="sgl_diffusion::scheduler_TP0", used_mib=39512, container_name="h3-sglang-tp4")
    c_h3 = _card("gpu16", 3, "GPU-h3-only", used_mib=39525, free_mib=41628, util_pct=0, processes=(h3,))
    dummy_evals = SimpleNamespace(rows=lambda: [])
    dummy_submit = SimpleNamespace(bridge=None, status=lambda: {})
    dummy_assets = SimpleNamespace(mounts=lambda: {})

    # 1. Host configured with default_allow_idle_serving=True
    fake_allow = _FakeDocker("gpu16", [{"rc": 0, "log": "ran_on_h3\n"}])
    host_true = Host(
        run_dir, priv_dir, dummy_evals, dummy_submit, dummy_assets,
        time.time() + 600, 1, live=True, gpu_borrow_allow_idle_serving=True,
    )
    host_true.gpu_runner.configure_runtime(
        enabled=True,
        default_allow_idle_serving=True,
        ledger=GpuLedger(tmp_path / "sched1.json"),
    )
    host_true.gpu_runner._local_host = "gpu16"
    host_true.gpu_runner._probe_host_fn = lambda host, **kw: {"host": host, "ok": True, "error": None, "cards": [c_h3] if host == "gpu16" else []}
    host_true.gpu_runner._docker_factory = lambda host, _i, _p: fake_allow
    host_true.gpu_runner.sleep = lambda _: None

    sock1 = tmp_path / "host1.sock"
    srv1 = HostSocket(sock1, host_true)
    th1 = threading.Thread(target=srv1.serve_forever, daemon=True)
    th1.start()
    try:
        # Omitting flag inherits Host default_allow_idle_serving=True -> succeeds on H3! Also verifies --mem-gib alias.
        rc_inherit = cli.main(
            ["gpu", "run", "--mem-gib", "10", "--hosts", "gpu16", "--", "python3", "ok.py"],
            sock_path=str(sock1),
        )
        assert rc_inherit == 0
        out_inherit = capsys.readouterr().out
        assert "ran_on_h3" in out_inherit

        # Explicit --no-allow-idle-serving overrides Host True -> refuses H3!
        rc_off = cli.main(
            ["gpu", "run", "--mem-gib", "10", "--no-allow-idle-serving", "--hosts", "gpu16", "--", "python3", "ok.py"],
            sock_path=str(sock1),
        )
        assert rc_off == 1
        out_off = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert out_off["ok"] is False
        assert out_off["error_code"] == "no_eligible_gpu"
    finally:
        host_true.gpu_runner.close()
        srv1.shutdown()
        srv1.server_close()

    # 2. Host configured with safe default_allow_idle_serving=False
    fake_deny = _FakeDocker("gpu16", [{"rc": 0, "log": "optin_on_h3\n"}])
    host_false = Host(
        run_dir, priv_dir, dummy_evals, dummy_submit, dummy_assets,
        time.time() + 600, 1, live=True, gpu_borrow_allow_idle_serving=False,
    )
    host_false.gpu_runner.configure_runtime(
        enabled=True,
        default_allow_idle_serving=False,
        ledger=GpuLedger(tmp_path / "sched2.json"),
    )
    host_false.gpu_runner._local_host = "gpu16"
    host_false.gpu_runner._probe_host_fn = lambda host, **kw: {"host": host, "ok": True, "error": None, "cards": [c_h3] if host == "gpu16" else []}
    host_false.gpu_runner._docker_factory = lambda host, _i, _p: fake_deny
    host_false.gpu_runner.sleep = lambda _: None

    sock2 = tmp_path / "host2.sock"
    srv2 = HostSocket(sock2, host_false)
    th2 = threading.Thread(target=srv2.serve_forever, daemon=True)
    th2.start()
    try:
        # Omitting flag inherits False -> refuses H3
        rc_def_off = cli.main(
            ["gpu", "run", "--need-gb", "10", "--hosts", "gpu16", "--", "python3", "ok.py"],
            sock_path=str(sock2),
        )
        assert rc_def_off == 1
        out_def_off = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert out_def_off["error_code"] == "no_eligible_gpu"

        # Explicit --allow-idle-serving overrides False -> succeeds on H3!
        rc_optin = cli.main(
            ["gpu", "run", "--mem-gib", "10", "--allow-idle-serving", "--hosts", "gpu16", "--", "python3", "ok.py"],
            sock_path=str(sock2),
        )
        assert rc_optin == 0
        assert "optin_on_h3" in capsys.readouterr().out
    finally:
        host_false.gpu_runner.close()
        srv2.shutdown()
        srv2.server_close()


def test_opening_md_objective_gpu_borrow_docs_and_resume_policy_drift(tmp_path: Path) -> None:
    text_cpu_true = opening(
        rules="# Rules",
        deadline=1800000000.0,
        has_tree=False,
        has_platform=False,
        artifact="candidate",
        entry="run.py",
        has_gpu_borrow=True,
        gpu_borrow_mode="cpu_dynamic_borrow",
        gpu_borrow_allow_idle_serving=True,
    )
    assert "纯 CPU" in text_cpu_true
    assert "rsi gpu probe" in text_cpu_true
    assert "rsi gpu run --mem-gib <N>" in text_cpu_true
    assert "rsi gpu --switch" not in text_cpu_true
    assert "--switch <UUID|auto|cpu>" not in text_cpu_true
    assert "allow_idle_serving=true" in text_cpu_true

    text_ded_false = opening(
        rules="# Rules",
        deadline=1800000000.0,
        has_tree=False,
        has_platform=False,
        artifact="candidate",
        entry="run.py",
        has_gpu_borrow=True,
        gpu_borrow_mode="dedicated",
        gpu_borrow_allow_idle_serving=False,
    )
    assert "主容器纯 CPU" not in text_ded_false
    assert "--switch <UUID|auto|cpu>" in text_ded_false
    assert "allow_idle_serving=false" in text_ded_false

    text_replay = opening(
        rules="# Rules",
        deadline=1800000000.0,
        has_tree=False,
        has_platform=False,
        artifact="candidate",
        entry="run.py",
        has_gpu_borrow=False,
    )
    assert "rsi gpu probe" not in text_replay
    assert "rsi gpu run" not in text_replay

    # LAUNCH_POLICY.json drift checks catch gpu_borrow_mode & gpu_borrow_allow_idle_serving changes
    _, args_base = gen2_run.parse_and_validate_args([
        "--task", "kaggle", "--mode", "live",
        "--gpu-borrow-mode", "cpu_dynamic_borrow",
        "--gpu-borrow-allow-idle-serving",
    ])
    _, args_drift_mode = gen2_run.parse_and_validate_args([
        "--task", "kaggle", "--mode", "live",
        "--gpu-borrow-mode", "dedicated",
        "--gpu-borrow-allow-idle-serving",
    ])
    _, args_drift_idle = gen2_run.parse_and_validate_args([
        "--task", "kaggle", "--mode", "live",
        "--gpu-borrow-mode", "cpu_dynamic_borrow",
        "--no-gpu-borrow-allow-idle-serving",
    ])
    pol_base = gen2_run.build_launch_policy(args_base, resolved_vision=False)
    pol_mode = gen2_run.build_launch_policy(args_drift_mode, resolved_vision=False)
    pol_idle = gen2_run.build_launch_policy(args_drift_idle, resolved_vision=False)
    assert pol_base["gpu_borrow_mode"] == "cpu_dynamic_borrow"
    assert pol_base["gpu_borrow_allow_idle_serving"] is True
    assert pol_base["gpu"] is False
    assert pol_base["gpus"] == 0
    validate_resume_policy(pol_base, dict(pol_base))
    with pytest.raises(ValueError, match="gpu_borrow_mode"):
        validate_resume_policy(pol_base, pol_mode)
    with pytest.raises(ValueError, match="gpu_borrow_allow_idle_serving"):
        validate_resume_policy(pol_base, pol_idle)


def test_kaggle_preflight_only_cpu_dynamic_borrow_passes_without_whole_gpu_and_dedicated_still_enforces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build a minimal valid Kaggle contract requiring 60 GiB whole GPU (which gpu224 24G cannot satisfy in dedicated mode!)
    t0_dir = tmp_path / "t0"
    t0_dir.mkdir()
    (t0_dir / "main.py").write_text("print('ok')\n", encoding="utf-8")
    priv_root = tmp_path / "kaggle-task-priv"
    priv_root.mkdir(mode=0o700)
    (priv_root / "DEV_TRUTH.csv").write_text("id,target\n1,0\n", encoding="utf-8")
    (priv_root / "schema.json").write_text(json.dumps({"fold": "cv5", "seed": 42}), encoding="utf-8")

    task_dir = tmp_path / "task-dir"
    task_dir.mkdir()
    rules_p = task_dir / "rules.md"
    rules_p.write_text("# Competition Rules\nFollow all rules.\n", encoding="utf-8")
    gw_env = tmp_path / "gw.env"
    gw_env.write_text("RSI_MODEL_BASE_URL=http://127.0.0.1:4000\nKAGGLE_PHANROUTER_API_KEY=k\n", encoding="utf-8")
    gw_env.chmod(0o600)

    contract_p = task_dir / "kaggle_contract.json"
    contract_doc = {
        "competition": "name-that-llm",
        "type": "csv",
        "metric": "log_loss",
        "direction": "minimize",
        "validation_root": str(priv_root),
        "fixed_split": "cv5",
        "scorer_entrypoint": "score.py",
        "t0_mount": str(t0_dir),
        "t0_entry": "main.py",
        "env_root": str(tmp_path),
        "auth_mode": "gateway",
        "pi_api": "openai-responses",
        "model": "gpt-6.2-astra",
        "context_window": 128000,
        "research_deadline": "2030-01-01T00:00:00Z",
        "submission_deadline": "2030-01-02T00:00:00Z",
        "seal_buffer_sec": 300,
        "round_id": "ntl-r-test",
        "gpu": {"min_free_gib": 60, "gpu_count": 1},
        "readonly": {},
        "online_tools": [],
        "model_budget": {
            "max_requests": 100,
            "max_cost_usd": "10",
            "account": "test-acct",
            "account_max_cost_usd": "20",
            "pricing": {
                "model": "gpt-6.2-astra",
                "context_window": 128000,
                "max_output_tokens": 4096,
                "input_per_million": "1",
                "output_per_million": "2",
            },
        },
        "account_policy": {"selected_account": "maqiancheng93", "accounts": {"maqiancheng93": "test", "zhitaoz": "main"}},
    }
    contract_p.write_text(json.dumps(contract_doc), encoding="utf-8")
    contract_p.chmod(0o600)
    rules_p.chmod(0o600)

    # Mock KaggleTask.binding & check_deployment_parity so test runs offline without real disk4 contract paths
    fake_binding = SimpleNamespace(
        t0=t0_dir,
        root=priv_root,
        task=SimpleNamespace(vision_input=False),
        schema=SimpleNamespace(document={"fold": "cv5", "seed": 42}),
        lock=SimpleNamespace(direction=-1),
    )
    monkeypatch.setattr(run_preflight.KaggleTask, "binding", lambda self, validate_private=None: fake_binding)
    monkeypatch.setattr(run_preflight, "check_deployment_parity", lambda b: None)
    monkeypatch.setattr(run_preflight, "private_file", lambda p: Path(p))
    monkeypatch.setattr(run_preflight, "DISK4", tmp_path)

    # 1. cpu_dynamic_borrow on gpu224 (24G host, fails 60G dedicated contract) -> preflight ok=True!
    prof_cpu = _base_kaggle_profile(
        tmp_path,
        worker="gpu224",
        gpu_borrow_mode="cpu_dynamic_borrow",
        gpu_borrow_allow_idle_serving=True,
        gpu_enabled=False,
        gpus=0,
        gpu_indices=[],
    )
    prof_cpu["run_dir"] = str(tmp_path / "runs/cpu-borrow-r1")
    prof_cpu["target"]["contract_path"] = str(contract_p)
    prof_cpu["target"]["rules_path"] = str(rules_p)
    prof_cpu["model_routing"]["gateway_env_file"] = str(gw_env)
    prof_cpu_p = tmp_path / "prof_cpu.json"
    prof_cpu_p.write_text(json.dumps(prof_cpu), encoding="utf-8")

    _, args_cpu = gen2_run.parse_and_validate_args(["--profile", str(prof_cpu_p), "--preflight-only", "--no-default-skills"])
    fixed_now = 1796600000.0
    out_cpu = gen2_run.preflight_only(args_cpu, clock=lambda: fixed_now)
    assert out_cpu["ok"] is True, out_cpu["errors"]
    assert out_cpu["resolved_policy"]["gpu"] is False
    assert out_cpu["resolved_policy"]["gpus"] == 0
    assert out_cpu["resolved_policy"]["gpu_borrow_mode"] == "cpu_dynamic_borrow"
    assert out_cpu["resolved_policy"]["gpu_borrow_allow_idle_serving"] is True
    assert "主容器纯 CPU" in out_cpu["opening_md_preview"]
    assert "rsi gpu probe" in out_cpu["opening_md_preview"]
    assert "rsi gpu run --mem-gib <N>" in out_cpu["opening_md_preview"]
    assert "--switch <UUID|auto|cpu>" not in out_cpu["opening_md_preview"]
    assert "allow_idle_serving=true" in out_cpu["opening_md_preview"]

    # 2. Dedicated mode on gpu224 against 60G contract STILL fails (0 regression!)
    prof_ded = _base_kaggle_profile(
        tmp_path,
        worker="gpu224",
        gpu_borrow_mode="dedicated",
        gpu_borrow_allow_idle_serving=False,
        gpu_enabled=True,
        gpus=1,
    )
    prof_ded["run_dir"] = str(tmp_path / "runs/ded-r1")
    prof_ded["target"]["contract_path"] = str(contract_p)
    prof_ded["target"]["rules_path"] = str(rules_p)
    prof_ded["model_routing"]["gateway_env_file"] = str(gw_env)
    prof_ded_p = tmp_path / "prof_ded.json"
    prof_ded_p.write_text(json.dumps(prof_ded), encoding="utf-8")

    _, args_ded = gen2_run.parse_and_validate_args(["--profile", str(prof_ded_p), "--preflight-only", "--no-default-skills"])
    out_ded = gen2_run.preflight_only(args_ded, clock=lambda: fixed_now)
    assert out_ded["ok"] is False
    assert any("does not satisfy GPU contract" in e for e in out_ded["errors"])


def test_cli_flags_validation_for_dynamic_borrow() -> None:
    _, args_ok = gen2_run.parse_and_validate_args([
        "--task", "kaggle", "--mode", "live",
        "--gpu-borrow-mode", "cpu_dynamic_borrow",
        "--gpu-borrow-allow-idle-serving",
    ])
    assert args_ok.gpu_borrow_mode == "cpu_dynamic_borrow"
    assert args_ok.gpu_borrow_allow_idle_serving is True
    assert args_ok.gpu is False
    assert args_ok.gpus == 0

    with pytest.raises(SystemExit):
        gen2_run.parse_and_validate_args([
            "--task", "kaggle", "--mode", "replay",
            "--gpu-borrow-mode", "cpu_dynamic_borrow",
        ])
    with pytest.raises(SystemExit):
        gen2_run.parse_and_validate_args([
            "--task", "kaggle", "--mode", "live",
            "--gpu-borrow-mode", "cpu_dynamic_borrow",
            "--gpu",
        ])
    with pytest.raises(SystemExit):
        gen2_run.parse_and_validate_args([
            "--task", "kaggle", "--mode", "live",
            "--gpu-borrow-mode", "cpu_dynamic_borrow",
            "--gpus", "1",
        ])


def test_p1_1_cpu_dynamic_borrow_forbids_gpu_switch_in_host_and_runner(tmp_path: Path) -> None:
    from integrations.gen2_thin.runner import Runner

    run_dir = tmp_path / "run"
    priv_dir = tmp_path / "priv"
    (run_dir / "work").mkdir(parents=True)
    priv_dir.mkdir(parents=True)
    dummy_evals = SimpleNamespace(rows=lambda: [])
    dummy_submit = SimpleNamespace(bridge=None, status=lambda: {})
    dummy_assets = SimpleNamespace(mounts=lambda: {})

    host = Host(
        run_dir, priv_dir, dummy_evals, dummy_submit, dummy_assets,
        time.time() + 600, 1, live=True, gpu_borrow_mode="cpu_dynamic_borrow",
    )
    # Switching to whole GPU ("auto" or UUID) is rejected fail-closed; actions["gpu"] stays untouched.
    res_auto = host.dispatch("gpu", {"switch": "auto"})
    assert res_auto["ok"] is False
    assert res_auto["error_code"] == "gpu_switch_disabled_in_cpu_dynamic_borrow"
    assert res_auto["http_status"] == 403
    assert "rsi gpu probe" in res_auto["message"] and "rsi gpu run" in res_auto["message"]
    assert "gpu" not in host.actions

    res_uuid = host.dispatch("gpu", {"switch": "GPU-12345678"})
    assert res_uuid["ok"] is False
    assert res_uuid["error_code"] == "gpu_switch_disabled_in_cpu_dynamic_borrow"
    assert "gpu" not in host.actions

    # Switching to "cpu" remains allowed.
    res_cpu = host.dispatch("gpu", {"switch": "cpu"})
    assert res_cpu["requested"] == "cpu"

    # Runner defense-in-depth: start() forces CPU-only even if called with request="auto" or "GPU-...".
    (priv_dir / "RUN.json").write_text(json.dumps({
        "run_id": run_dir.name, "host": "gpu16", "session_id": "s1",
        "gpu_request": "auto", "box_stopped": True,
    }), encoding="utf-8")

    claim_calls = []
    create_leases = []

    class _TrapLedger:
        def claim(self, *a, **kw):
            claim_calls.append((a, kw))
            raise AssertionError("ledger.claim must never be called in cpu_dynamic_borrow mode")

    class _FakeBoxDocker:
        def create(self, name, command, **kw):
            create_leases.append(kw.get("lease"))
            return "a" * 64

        def attach(self, cid, log):
            return SimpleNamespace(poll=lambda: 0)

    class _FakePi:
        def argv(self, sid, **kw):
            return ["true"]

    args = SimpleNamespace(
        gpu=False, gpus=0, gpu_index=None, gpu_indices=None,
        gpu_borrow_mode="cpu_dynamic_borrow", owner_pid=1234,
        limits=SimpleNamespace(cpus=4, memory_gib=16, shm_gib=4, pids=256),
        crash_limit=0, final_slots=1,
    )
    runner = Runner(
        host, _FakeBoxDocker(), "kaggle", _FakePi(), tmp_path, lambda: True,
        args, {}, ledger=_TrapLedger(),
    )
    runner.scratch = tmp_path / "scratch"
    runner.scratch.mkdir()
    with (priv_dir / "pi.log").open("ab") as log_fh:
        runner.start("auto", False, log_fh)
        runner.start("GPU-12345678", False, log_fh)
    assert claim_calls == []
    assert create_leases == [None, None]
    assert runner.lease is None and host.lease is None


def test_p1_2_remote_non_frozen_short_run_stages_and_mounts_current_cli_py(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import integrations.gen2_thin.box as box_mod

    # Simulate non-frozen host code on disk1 (outside DISK4) + run workspace on shared DISK4
    fake_disk1 = tmp_path / "disk1"
    fake_disk4 = tmp_path / "disk4"
    host_box = fake_disk1 / "repo/integrations/gen2_thin/box.py"
    host_cli = fake_disk1 / "repo/integrations/gen2_thin/cli.py"
    host_ep = fake_disk1 / "repo/docker/gen2-dev/entrypoint"
    for p, content in (
        (host_box, "# box\n"),
        (host_cli, "#!/usr/bin/env python3\n# --no-allow-idle-serving marker\n"),
        (host_ep, "#!/bin/sh\nexec \"$@\"\n"),
    ):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        p.chmod(0o755)

    run_dir = fake_disk4 / "runs/short-remote-run"
    work_dir = run_dir / "work"
    pub_dir = run_dir / "public-config"
    scratch_dir = tmp_path / "scratch"
    work_dir.mkdir(parents=True)
    pub_dir.mkdir(parents=True)
    scratch_dir.mkdir(parents=True)

    monkeypatch.setattr(box_mod, "DISK4", fake_disk4)
    monkeypatch.setattr(box_mod, "__file__", str(host_box))

    seen = []

    class _FakeRemoteDocker(box_mod.Docker):
        def read(self, args, timeout=15):
            if args[:2] == ("sh", "-c"):
                return SimpleNamespace(returncode=0, stdout="1005:1005\n", stderr="")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        def call(self, *args, timeout=20):
            seen.append(args)
            return "b" * 64

    remote = _FakeRemoteDocker(
        "gen2-dev:full", ssh=("ssh", "zengzhitao@172.28.4.52"),
        python_env=tmp_path / "ml-py311-full",
    )
    remote.create(
        "box-short-remote", ["true"],
        work=work_dir, scratch=scratch_dir, sockets=tmp_path,
        public={"/inputs/gen2": pub_dir}, assets={},
        limits=box_mod.Limits(4, 16, 2), lease=None,
    )
    staged_cli = pub_dir / "_host_bins" / "rsi"
    staged_ep = pub_dir / "_host_bins" / "gen2-entrypoint"
    assert staged_cli.is_file()
    assert "--no-allow-idle-serving marker" in staged_cli.read_text(encoding="utf-8")
    args = seen[-1]
    assert any(f"source={staged_cli},target=/usr/local/bin/rsi,readonly" in a for a in args)
    assert any(f"source={staged_ep},target=/usr/local/bin/gen2-entrypoint,readonly" in a for a in args)


def test_p1_3_shared_disk_consistency_between_preflight_start_and_gpu_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import integrations.gen2_thin.gpu_runner as gr_mod

    fake_disk4 = tmp_path / "disk4"
    fake_disk4.mkdir()
    local_dir = tmp_path / "local-disk1" / "run-a"
    (local_dir / "work").mkdir(parents=True)

    monkeypatch.setattr(run_preflight, "DISK4", fake_disk4)
    monkeypatch.setattr(gr_mod, "DISK4", fake_disk4)

    # 1. Shared validator rejects non-disk4 gpu16 cpu_dynamic_borrow consistently
    with pytest.raises(ValueError, match="cross_host_gpu_borrow_requires_shared_disk4"):
        gen2_run._validate_workspace_shared_disk(local_dir, worker="gpu16", gpu_borrow_mode="cpu_dynamic_borrow")
    # Dedicated local gpu16 run is still allowed
    gen2_run._validate_workspace_shared_disk(local_dir, worker="gpu16", gpu_borrow_mode="dedicated")
    # Shared disk4 cpu_dynamic_borrow passes
    shared_run = fake_disk4 / "runs" / "ok-run"
    gen2_run._validate_workspace_shared_disk(shared_run, worker="gpu16", gpu_borrow_mode="cpu_dynamic_borrow")

    # 2. preflight_only rejects gpu16 cpu_dynamic_borrow when run_dir is outside DISK4
    prof = _base_kaggle_profile(
        tmp_path,
        worker="gpu16",
        gpu_borrow_mode="cpu_dynamic_borrow",
        gpu_enabled=False,
        gpus=0,
        gpu_indices=[],
    )
    prof["run_dir"] = str(local_dir)
    prof_p = tmp_path / "prof_local_bad.json"
    prof_p.write_text(json.dumps(prof), encoding="utf-8")
    _, args_bad = gen2_run.parse_and_validate_args(["--profile", str(prof_p), "--preflight-only", "--no-default-skills"])
    out_bad = gen2_run.preflight_only(args_bad, clock=lambda: 1796600000.0)
    assert out_bad["ok"] is False
    assert any("cross_host_gpu_borrow_requires_shared_disk4" in e for e in out_bad["errors"])

    # 3. GpuJobRunner.probe enforces shared disk identically to submit
    probed_hosts: list[str] = []
    runner = GpuJobRunner(
        local_dir, tmp_path / "priv", enabled=True,
        ledger=GpuLedger(tmp_path / "sched.json"),
        local_host="gpu16",
        probe_host_fn=lambda host, **kw: (probed_hosts.append(host) or {"host": host, "ok": True, "error": None, "cards": []}),
    )
    with pytest.raises(ValueError, match="not on shared disk4"):
        runner.probe(need_gb=5, hosts=["gpu52"])
    res_default = runner.probe(need_gb=5)
    assert res_default["ok"] is True
    assert probed_hosts == ["gpu16"]  # Remote hosts excluded because workspace is not on DISK4


def test_p1_4_legacy_dedicated_launch_policy_resumes_without_false_drift() -> None:
    _, args_ded = gen2_run.parse_and_validate_args([
        "--task", "kaggle", "--mode", "live", "--gpu",
    ])
    new_pol = gen2_run.build_launch_policy(args_ded, resolved_vision=False)
    # Simulate historical pre-Item-#145 LAUNCH_POLICY.json lacking new borrow keys
    legacy_pol = json.loads(json.dumps(new_pol))
    legacy_pol.pop("gpu_borrow_mode", None)
    legacy_pol.pop("gpu_borrow_allow_idle_serving", None)
    legacy_pol["adapters"].pop("gpu_borrow", None)

    # Resuming old dedicated policy with default dedicated new policy MUST succeed
    validate_resume_policy(legacy_pol, new_pol)

    # Attempting to drift old dedicated policy to cpu_dynamic_borrow or allow_idle_serving=True MUST fail closed
    _, args_cpu = gen2_run.parse_and_validate_args([
        "--task", "kaggle", "--mode", "live", "--gpu-borrow-mode", "cpu_dynamic_borrow",
    ])
    pol_cpu = gen2_run.build_launch_policy(args_cpu, resolved_vision=False)
    with pytest.raises(ValueError, match="gpu_borrow_mode"):
        validate_resume_policy(legacy_pol, pol_cpu)

    _, args_idle = gen2_run.parse_and_validate_args([
        "--task", "kaggle", "--mode", "live", "--gpu", "--gpu-borrow-allow-idle-serving",
    ])
    pol_idle = gen2_run.build_launch_policy(args_idle, resolved_vision=False)
    with pytest.raises(ValueError, match="gpu_borrow_allow_idle_serving"):
        validate_resume_policy(legacy_pol, pol_idle)


def test_p2_2_offline_gpu_probe_fail_closed_and_live_probe_default_alignment(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    priv_dir = tmp_path / "priv"
    (run_dir / "work").mkdir(parents=True)
    priv_dir.mkdir(parents=True)
    dummy_evals = SimpleNamespace(rows=lambda: [])
    dummy_submit = SimpleNamespace(bridge=None, status=lambda: {})
    dummy_assets = SimpleNamespace(mounts=lambda: {})

    # 1. Offline (live=False) Host MUST reject gpu.probe fail-closed without calling probe_host_fn
    probe_called = []
    host_offline = Host(
        run_dir, priv_dir, dummy_evals, dummy_submit, dummy_assets,
        time.time() + 600, 1, live=False,
    )
    host_offline.gpu_runner._probe_host_fn = lambda host, **kw: probe_called.append(host)
    res_off = host_offline.dispatch("gpu.probe", {"hosts": ["gpu16"]})
    assert res_off["ok"] is False
    assert res_off["error_code"] == "gpu_probe_disabled_offline"
    assert res_off["http_status"] == 403
    assert probe_called == []

    # 2. Live Host with default_allow_idle_serving=False: omitting allow_idle_serving aligns to False
    h3 = GpuProcess(pid=77, process_name="sgl_diffusion::scheduler_TP0", used_mib=39512, container_name="h3-sglang-tp4")
    c_h3 = _card("gpu16", 3, "GPU-h3-probe", used_mib=39525, free_mib=41628, util_pct=0, processes=(h3,))
    host_live_false = Host(
        run_dir, priv_dir, dummy_evals, dummy_submit, dummy_assets,
        time.time() + 600, 1, live=True, gpu_borrow_allow_idle_serving=False,
    )
    host_live_false.gpu_runner.configure_runtime(
        enabled=True, default_allow_idle_serving=False, ledger=GpuLedger(tmp_path / "s1.json"),
    )
    host_live_false.gpu_runner._local_host = "gpu16"
    host_live_false.gpu_runner._probe_host_fn = lambda host, **kw: {"host": host, "ok": True, "error": None, "cards": [c_h3]}
    p_def_false = host_live_false.dispatch("gpu.probe", {"need_gb": 10, "hosts": ["gpu16"]})
    assert p_def_false["ok"] is True
    assert p_def_false["allow_idle_serving"] is False
    assert p_def_false["eligible_count"] == 0

    p_optin = host_live_false.dispatch("gpu.probe", {"need_gb": 10, "hosts": ["gpu16"], "allow_idle_serving": True})
    assert p_optin["allow_idle_serving"] is True
    assert p_optin["eligible_count"] == 1

    # 3. Live Host with default_allow_idle_serving=True: omitting allow_idle_serving aligns to True
    host_live_true = Host(
        run_dir, priv_dir, dummy_evals, dummy_submit, dummy_assets,
        time.time() + 600, 1, live=True, gpu_borrow_allow_idle_serving=True,
    )
    host_live_true.gpu_runner.configure_runtime(
        enabled=True, default_allow_idle_serving=True, ledger=GpuLedger(tmp_path / "s2.json"),
    )
    host_live_true.gpu_runner._local_host = "gpu16"
    host_live_true.gpu_runner._probe_host_fn = lambda host, **kw: {"host": host, "ok": True, "error": None, "cards": [c_h3]}
    p_def_true = host_live_true.dispatch("gpu.probe", {"need_gb": 10, "hosts": ["gpu16"]})
    assert p_def_true["allow_idle_serving"] is True
    assert p_def_true["eligible_count"] == 1


def test_p2_3_type_c_cpu_dynamic_borrow_preflight_requires_platform_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t0_dir = tmp_path / "t0"
    t0_dir.mkdir()
    (t0_dir / "main.py").write_text("print('ok')\n", encoding="utf-8")
    priv_root = tmp_path / "priv"
    priv_root.mkdir(mode=0o700)
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    rules_p = task_dir / "rules.md"
    rules_p.write_text("# Rules\n", encoding="utf-8")
    gw_env = tmp_path / "gw.env"
    gw_env.write_text("RSI_MODEL_BASE_URL=http://127.0.0.1:4000\nKAGGLE_PHANROUTER_API_KEY=k\n", encoding="utf-8")
    gw_env.chmod(0o600)
    contract_p = task_dir / "kaggle_contract.json"
    contract_p.write_text(json.dumps({
        "competition": "enveda-casmi26",
        "type": "type_c",
        "type_c": {"smoke_entrypoint": "smoke.py", "smoke_sample": "sample.csv", "smoke_timeout_seconds": 60},
        "metric": "f1",
        "direction": "maximize",
        "validation_root": str(priv_root),
        "fixed_split": "cv5",
        "scorer_entrypoint": "score.py",
        "t0_mount": str(t0_dir),
        "t0_entry": "main.py",
        "env_root": str(tmp_path),
        "auth_mode": "gateway",
        "pi_api": "openai-responses",
        "model": "gpt-6.2-astra",
        "context_window": 128000,
        "research_deadline": "2030-01-01T00:00:00Z",
        "submission_deadline": "2030-01-02T00:00:00Z",
        "seal_buffer_sec": 300,
        "round_id": "enveda-r-test",
        "gpu": {"min_free_gib": 60, "gpu_count": 1},
        "readonly": {},
        "online_tools": [],
        "model_budget": {
            "max_requests": 100, "max_cost_usd": "10", "account": "test-acct", "account_max_cost_usd": "20",
            "pricing": {"model": "gpt-6.2-astra", "context_window": 128000, "max_output_tokens": 4096,
                        "input_per_million": "1", "output_per_million": "2"},
        },
        "account_policy": {"selected_account": "maqiancheng93", "accounts": {"maqiancheng93": "test", "zhitaoz": "main"}},
    }), encoding="utf-8")
    fake_binding = SimpleNamespace(
        t0=t0_dir, root=priv_root, task=SimpleNamespace(vision_input=False),
        schema=SimpleNamespace(document={"fold": "cv5", "seed": 42}),
        lock=SimpleNamespace(direction=1),
    )
    monkeypatch.setattr(run_preflight.KaggleTask, "binding", lambda self, validate_private=None: fake_binding)
    monkeypatch.setattr(run_preflight, "check_deployment_parity", lambda b: None)
    monkeypatch.setattr(run_preflight, "private_file", lambda p: Path(p))
    monkeypatch.setattr(run_preflight, "DISK4", tmp_path)

    prof = _base_kaggle_profile(
        tmp_path,
        worker="gpu16",
        gpu_borrow_mode="cpu_dynamic_borrow",
        gpu_enabled=False,
        gpus=0,
        gpu_indices=[],
    )
    prof["run_dir"] = str(tmp_path / "runs/type-c-no-plat")
    prof["target"]["contract_path"] = str(contract_p)
    prof["target"]["rules_path"] = str(rules_p)
    prof["model_routing"]["gateway_env_file"] = str(gw_env)
    prof_p = tmp_path / "prof_type_c.json"
    prof_p.write_text(json.dumps(prof), encoding="utf-8")

    _, args_tc = gen2_run.parse_and_validate_args(["--profile", str(prof_p), "--preflight-only", "--no-default-skills"])
    out_tc = gen2_run.preflight_only(args_tc, clock=lambda: 1796600000.0)
    assert out_tc["ok"] is False
    assert any("type_c_staged_smoke_requires_platform_config" in e for e in out_tc["errors"])
