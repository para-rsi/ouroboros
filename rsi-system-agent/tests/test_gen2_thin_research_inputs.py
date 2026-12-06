"""Unit tests for Gen 2 default skills, GM_MEMO/DEV_BRIEF, judge slice telemetry, --thinking, and Pi subagent multi-model relay."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace

import pytest

from integrations.gen2_thin.eval_queue import build_eval_telemetry, sanitize_error_slices
from integrations.gen2_thin.executor import GM_MEMO_TEXT, SUBAGENT_EXTENSION, Pi, opening
from integrations.gen2_thin.model_budget import Pricing, RelayError, RequestBudget
from integrations.gen2_thin.model_relay import ModelRelay, SocketTransport, UnixHTTPConnection, serve
from integrations.gen2_thin.progress import ProgressTracker
from integrations.gen2_thin.traffic import JUDGE_RUNTIME_FACTS, stage_dev_brief, task_briefing
from integrations.gen2_thin.trajectory import assemble_trajectory
from scripts.gen2_run import DEFAULT_CORE_SKILLS, resolve_skill_paths, resolve_subagent_config, stage_skills


def _load_worker_aggregate_fn(monkeypatch):
    """Import scripts/gen2_traffic_worker.py::_aggregate_error_slices with lightweight grader module stubs."""
    stub_names = ("replay_execute", "score_dev", "delivery_validate", "prepare_state", "replay_common", "seal_case")
    for name in stub_names:
        mod = ModuleType(name)
        for attr in ("receipts", "validate", "keys_from_mask", "FIXTURES", "GRADER", "HISTORY",
                     "PANELS", "PRIVATE", "QUEUE_KEYS", "STATE_KEYS", "STATIC", "prediction_keys", "verify"):
            setattr(mod, attr, None)
        monkeypatch.setitem(sys.modules, name, mod)
    worker_path = Path(__file__).resolve().parents[1] / "scripts/gen2_traffic_worker.py"
    spec = importlib.util.spec_from_file_location("_test_gen2_traffic_worker", worker_path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module._aggregate_error_slices


def _make_fake_skills_tree(root: Path) -> Path:
    for rel in DEFAULT_CORE_SKILLS:
        d = root / rel
        d.mkdir(parents=True, exist_ok=True)
        (d / "SKILL.md").write_text(f"# {d.name}\nMethodology skill.\n", encoding="utf-8")
    return root


def test_default_skills_gm_memo_dev_brief_and_runtime_facts(tmp_path):
    skills_root = _make_fake_skills_tree(tmp_path / "rsi-skills")
    extra_skill = tmp_path / "comp-timeseries-control"
    extra_skill.mkdir()
    (extra_skill / "SKILL.md").write_text("# Timeseries Control\n", encoding="utf-8")

    # Default skills auto-loaded + explicit skill appended & deduplicated
    dup_default = skills_root / DEFAULT_CORE_SKILLS[0]
    resolved = resolve_skill_paths([dup_default, extra_skill], default_skills_dir=skills_root, use_default_skills=True)
    assert len(resolved) == len(DEFAULT_CORE_SKILLS) + 1
    assert resolved[-1] == extra_skill.resolve()

    # --no-default-skills disables default set cleanly
    disabled = resolve_skill_paths([extra_skill], default_skills_dir=skills_root, use_default_skills=False)
    assert disabled == (extra_skill.resolve(),)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    staged_root, container_skills = stage_skills(resolved, run_dir)
    assert staged_root is not None
    assert len(container_skills) == len(DEFAULT_CORE_SKILLS) + 1
    assert all(p.startswith("/inputs/skills/") and p.endswith("/SKILL.md") for p in container_skills)
    for item in staged_root.rglob("SKILL.md"):
        assert (item.stat().st_mode & 0o222) == 0  # strictly read-only

    # Traffic case + DEV_BRIEF + factual Training-GPU vs Judge-CPU runtime boundary
    case = tmp_path / "traffic-case"
    case.mkdir()
    (case / "CANDIDATE_CONTRACT.md").write_text("# Contract\n`replay.py state`\n", encoding="utf-8")
    src_brief = tmp_path / "src_DEV_BRIEF.md"
    src_brief.write_text("# Public Dev Brief\nBaseline slices.\n", encoding="utf-8")

    public = run_dir / "public-config"
    public.mkdir()
    staged_brief = stage_dev_brief(case, public, source_brief=src_brief)
    assert staged_brief is not None and staged_brief.is_file()
    assert (staged_brief.stat().st_mode & 0o222) == 0

    rules = task_briefing(case)
    assert "Python 3.10.12" in rules
    assert "CPU-only" in rules
    assert "lightgbm==4.7.0" in rules
    assert "NOT installed in the isolated judge: torch, xgboost, catboost, onnxruntime" in rules
    assert JUDGE_RUNTIME_FACTS in rules

    pi = Pi(
        "gpt-6.2-astra",
        "openai-responses",
        272000,
        32768,
        False,
        skills=container_skills,
        thinking="high",
    )
    prompt = opening(
        rules=rules,
        deadline=time.time() + 3600,
        has_tree=False,
        has_platform=False,
        artifact="candidate",
        entry="replay.py",
        has_gm_memo=True,
        has_dev_brief=True,
        subagent_info=("sol-worker", "gpt-6.2-sol"),
    )
    pi.configure(public, prompt)
    assert (public / "GM_MEMO.md").is_file()
    assert (public / "GM_MEMO.md").read_text(encoding="utf-8") == GM_MEMO_TEXT
    assert ((public / "GM_MEMO.md").stat().st_mode & 0o222) == 0
    assert "/inputs/gen2/GM_MEMO.md" in prompt
    assert "/inputs/gen2/DEV_BRIEF.md" in prompt
    assert "sol-worker" in prompt and "gen2/gpt-6.2-sol" in prompt


def test_traffic_error_slices_non_leaky_telemetry_progress_and_trajectory(tmp_path, monkeypatch):
    _aggregate_error_slices = _load_worker_aggregate_fn(monkeypatch)
    panel_rows = [
        {"corridor": "D12_I5", "panel": "D12_I5_N", "regime": "R1", "S_state": 0.90, "S_speed": 0.92, "S_flow": 0.88,
         "rmse_speed_kmh": 4.0, "rmse_flow_vph_per_lane": 60.0, "n_target_cells": 1000},
        {"corridor": "D12_I5", "panel": "D12_I5_N", "regime": "R2", "S_state": 0.82, "S_speed": 0.85, "S_flow": 0.79,
         "rmse_speed_kmh": 7.5, "rmse_flow_vph_per_lane": 105.0, "n_target_cells": 2000},
        {"corridor": "D12_I5", "panel": "D12_I5_N", "regime": "R3", "S_state": 0.75, "S_speed": 0.78, "S_flow": 0.72,
         "rmse_speed_kmh": 11.0, "rmse_flow_vph_per_lane": 140.0, "n_target_cells": 3000},
        {"corridor": "D7_I10", "panel": "D7_I10_E", "regime": "R1", "S_state": 0.86, "S_speed": 0.88, "S_flow": 0.84,
         "rmse_speed_kmh": 6.0, "rmse_flow_vph_per_lane": 80.0, "n_target_cells": 1500},
        {"corridor": "D7_I10", "panel": "D7_I10_E", "regime": "R2", "S_state": 0.80, "S_speed": 0.82, "S_flow": 0.78,
         "rmse_speed_kmh": 9.0, "rmse_flow_vph_per_lane": 110.0, "n_target_cells": 2500},
        {"corridor": "D7_I10", "panel": "D7_I10_E", "regime": "R3", "S_state": 0.70, "S_speed": 0.72, "S_flow": 0.68,
         "rmse_speed_kmh": 14.0, "rmse_flow_vph_per_lane": 160.0, "n_target_cells": 3500},
    ]
    slices = _aggregate_error_slices(panel_rows)
    assert set(slices["by_regime"]) == {"R1", "R2", "R3"}
    assert set(slices["by_corridor"]) == {"D12_I5", "D7_I10"}
    assert slices["by_regime"]["R1"]["S_state"] == pytest.approx(0.88)
    assert slices["by_regime"]["R3"]["n"] == 6500
    assert slices["worst_slices"][0]["panel"] == "D7_I10_E"
    assert slices["worst_slices"][0]["regime"] == "R3"

    # Inject forbidden row-level secret keys into raw slices and confirm strict stripping
    poisoned = {
        "by_regime": {
            "R1": {**slices["by_regime"]["R1"], "y_true": [99.1, 88.2], "station_id": "secret_station"},
        },
        "by_corridor": slices["by_corridor"],
        "worst_slices": [{**slices["worst_slices"][0], "ground_truth": 42.0, "timestamp": "2030-11-20T00:00Z"}],
    }
    telem = build_eval_telemetry(
        {"dev_score": 0.805, "sample_count": 13500, "error_slices": poisoned},
        eval_wall_sec=12.4,
        telemetry_config={"expose_val_residuals": False},
    )
    clean_slices = telem["error_slices"]
    raw_dump = json.dumps(clean_slices)
    for forbidden in ("y_true", "ground_truth", "station_id", "timestamp", "secret_station", "worst_residuals"):
        assert forbidden not in raw_dump
    assert clean_slices["by_regime"]["R1"]["S_state"] == pytest.approx(0.88)

    # ProgressTracker & TRAJECTORY.md surface aggregate slices
    run_dir = tmp_path / "run_slice"
    private_dir = tmp_path / "priv_slice"
    (run_dir / "work").mkdir(parents=True)
    (private_dir / "host/eval").mkdir(parents=True)
    eval_row = {
        "id": "cand0123456789abcdef",
        "state": "scored",
        "dev_score": 0.805,
        "proxy_score": None,
        "delivery": {"probe_ok": True, "delivery_probe_ok": True, "queue_prefix_invariant": True},
        "telemetry": build_eval_telemetry(
            {"dev_score": 0.805, "sample_count": 13500, "error_slices": slices},
            eval_wall_sec=12.4,
        ),
        "queued_at": time.time() - 20,
        "finished_at": time.time(),
        "note": "slice test",
    }
    (private_dir / "host/eval" / f"{eval_row['id']}.json").write_text(json.dumps(eval_row), encoding="utf-8")
    (private_dir / "RUN.json").write_text(json.dumps({"run_id": "run_slice", "host": "gpu52", "direction": 1}), encoding="utf-8")

    tracker = ProgressTracker(run_dir, private_dir)
    lines = tracker.poll({"phase": "research", "remaining_sec": 3000}, eval_rows=[eval_row])
    assert any("slices(R1=0.8800,R2=0.8100,R3=0.7250; worst=D7_I10_E/R3:0.7000)" in ln for ln in lines)

    assemble_trajectory(run_dir, private_dir, research_stop="research_deadline", task="traffic")
    traj_md = (run_dir / "trajectory/TRAJECTORY.md").read_text(encoding="utf-8")
    assert "R1:0.8800 R2:0.8100 R3:0.7250" in traj_md
    ledger_line = (run_dir / "trajectory/eval-ledger.jsonl").read_text(encoding="utf-8").strip()
    assert json.loads(ledger_line)["telemetry"]["error_slices"]["by_regime"]["R3"]["n"] == 6500


def test_thinking_flag_and_pi_subagent_profile_provisioning(tmp_path):
    pi = Pi(
        "gpt-6.2-astra",
        "openai-responses",
        272000,
        32768,
        False,
        thinking="high",
        extra_models=("gpt-6.2-sol",),
        extensions=(SUBAGENT_EXTENSION,),
        subagent_model="gpt-6.2-sol",
        subagent_thinking="high",
        subagent_name="sol-worker",
    )
    argv = pi.argv("sess-astra")
    assert "--thinking" in argv
    assert argv[argv.index("--thinking") + 1] == "high"
    assert "--no-extensions" in argv
    assert "--extension" in argv and SUBAGENT_EXTENSION in argv
    tools_val = argv[argv.index("--tools") + 1]
    assert {"subagent_start", "subagent_status", "subagent_send", "subagent_stop"}.issubset(set(tools_val.split(",")))

    public = tmp_path / "public"
    public.mkdir()
    pi.configure(public, "# Opening\n")
    models_doc = json.loads((public / "models.json").read_text(encoding="utf-8"))
    model_ids = [m["id"] for m in models_doc["providers"]["gen2"]["models"]]
    assert model_ids == ["gpt-6.2-astra", "gpt-6.2-sol"]

    agent_md = public / "agents/sol-worker.md"
    assert agent_md.is_file()
    assert (agent_md.stat().st_mode & 0o222) == 0
    agent_text = agent_md.read_text(encoding="utf-8")
    assert "name: sol-worker" in agent_text
    assert "model: gen2/gpt-6.2-sol:high" in agent_text
    assert "tools: read, bash, edit, write, find, grep, ls" in agent_text

    # resolve_subagent_config picks up subagent_model from budget JSON and respects --no-subagent
    args_auto = SimpleNamespace(no_subagent=False, subagent_model=None, subagent_thinking=None, thinking="high", subagent_name="sol-worker")
    sub_m, sub_t, extra_m, exts = resolve_subagent_config(args_auto, {"subagent_model": "gpt-6.2-sol"})
    assert sub_m == "gpt-6.2-sol" and sub_t == "high" and extra_m == ("gpt-6.2-sol",)
    if Path(SUBAGENT_EXTENSION).is_file():
        assert exts == (SUBAGENT_EXTENSION,)

    args_off = SimpleNamespace(no_subagent=True, subagent_model="gpt-6.2-sol", subagent_thinking=None, thinking="high", subagent_name="sol-worker")
    assert resolve_subagent_config(args_off, {"subagent_model": "gpt-6.2-sol"}) == (None, None, (), ())


def test_model_relay_multi_model_allowlist_and_unknown_rejection(tmp_path):
    from scripts.gen2_native_precheck import fake_gateway

    budget_cfg = {
        "max_requests": 10,
        "max_cost_usd": "5",
        "account": "multi-model-test",
        "account_max_cost_usd": "10",
        "max_in_flight": 4,
        "account_max_in_flight": 4,
        "subagent_model": "gpt-6.2-sol",
        "pricing": {
            "model": "gpt-6.2-astra",
            "context_window": 272000,
            "max_output_tokens": 32768,
            "input_per_million": "0",
            "output_per_million": "0",
        },
    }
    budget = RequestBudget(tmp_path / "budget.sqlite", "run-multi", time.time() + 120, **budget_cfg)
    assert budget.pricing.allowed_request_models == frozenset({"gpt-6.2-astra", "gpt-6.2-sol"})

    # Prepare succeeds for both main and subagent models, and rejects unknown model
    for mid in ("gpt-6.2-astra", "gpt-6.2-sol"):
        raw = json.dumps({"model": mid, "stream": True, "input": "hi"}).encode("utf-8")
        prepared, _, _, _ = budget.pricing.prepare(raw, "/v1/responses", uncapped_provider=True)
        assert json.loads(prepared)["model"] == mid

    with pytest.raises(RelayError) as exc_info:
        budget.pricing.prepare(
            json.dumps({"model": "gpt-unauthorized", "stream": True, "input": "hi"}).encode("utf-8"),
            "/v1/responses",
            uncapped_provider=True,
        )
    assert exc_info.value.code == "route_mismatch"
    assert exc_info.value.status == 409

    # Live relay socket check: both main and subagent succeed and record per-model counts; unknown model is rejected
    import tempfile

    cost_summary_path = tmp_path / "COST_SUMMARY.json"
    audit_log = tmp_path / "model-relay.jsonl"

    with tempfile.TemporaryDirectory(prefix="g2m-", dir="/tmp") as sock_dir:
        upstream_sock = Path(sock_dir) / "up.sock"
        relay_sock = Path(sock_dir) / "m.sock"
        with fake_gateway(upstream_sock, steps=[], terminal_text="OK"):
            relay = ModelRelay(
                relay_sock,
                SocketTransport(upstream_sock),
                audit_log,
                budget=budget,
                endpoint="/v1/responses",
                cost_summary_path=cost_summary_path,
            )
            with serve(relay):
                for mid in ("gpt-6.2-astra", "gpt-6.2-sol"):
                    conn = UnixHTTPConnection(relay_sock, timeout=10)
                    payload = json.dumps({"model": mid, "stream": True, "input": "ping"}).encode("utf-8")
                    conn.request("POST", "/v1/responses", payload, {"Content-Type": "application/json"})
                    resp = conn.getresponse()
                    body = resp.read()
                    conn.close()
                    assert resp.status == 200, f"expected 200 for {mid}, got {resp.status}: {body}"

                # Unknown model rejected with 409 route_mismatch
                conn = UnixHTTPConnection(relay_sock, timeout=10)
                payload = json.dumps({"model": "gpt-unknown-999", "stream": True, "input": "ping"}).encode("utf-8")
                conn.request("POST", "/v1/responses", payload, {"Content-Type": "application/json"})
                resp = conn.getresponse()
                err_body = json.loads(resp.read().decode("utf-8"))
                conn.close()
                assert resp.status == 409
                assert err_body["error"]["code"] == "route_mismatch"

    summary = json.loads(cost_summary_path.read_text(encoding="utf-8"))
    assert summary["allowed_models"] == ["gpt-6.2-astra", "gpt-6.2-sol"]
    assert summary["by_model"]["gpt-6.2-astra"]["requests"] == 1
    assert summary["by_model"]["gpt-6.2-astra"]["errors"] == 0
    assert summary["by_model"]["gpt-6.2-sol"]["requests"] == 1
    assert summary["by_model"]["gpt-6.2-sol"]["errors"] == 0
    assert summary["by_model"]["gpt-unknown-999"]["errors"] == 1
