"""Unit tests for Gen 2 default skills, GM_MEMO/DEV_BRIEF, judge slice telemetry, --thinking, and Pi subagent multi-model relay."""

from __future__ import annotations

import json
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from integrations.gen2_thin.eval_queue import build_eval_telemetry, sanitize_error_slices
from integrations.gen2_thin.executor import SUBAGENT_EXTENSION, Pi, opening
from integrations.gen2_thin.model_budget import Pricing, RelayError, RequestBudget
from integrations.gen2_thin.model_relay import ModelRelay, SocketTransport, UnixHTTPConnection, serve
from integrations.gen2_thin.progress import ProgressTracker
from integrations.gen2_thin.trajectory import assemble_trajectory
from scripts.gen2_run import DEFAULT_CORE_SKILLS, resolve_skill_paths, resolve_subagent_config, stage_skills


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

    public = run_dir / "public-config"
    public.mkdir()
    rules = "# Task Contract\nEvaluate candidate submissions against the frozen public development split.\n"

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
        entry="predict.py",
        has_gm_memo=True,
        has_dev_brief=True,
        subagent_info=("sol-worker", "gpt-6.2-sol"),
    )
    pi.configure(public, prompt)
    assert not (public / "GM_MEMO.md").exists()
    assert "/inputs/gen2/GM_MEMO.md" not in prompt
    assert "/inputs/gen2/DEV_BRIEF.md" in prompt
    assert "sol-worker" in prompt and "gen2/gpt-6.2-sol" in prompt


def test_error_slices_non_leaky_telemetry_progress_and_trajectory(tmp_path):
    slices = {
        "by_group": {
            "G1": {"score": 0.88, "f1": 0.90, "mae": 0.12, "n": 2500},
            "G2": {"score": 0.81, "f1": 0.835, "mae": 0.19, "n": 4500},
            "G3": {"score": 0.725, "f1": 0.75, "mae": 0.28, "n": 6500},
        },
        "worst_slices": [
            {"slice": "hard_tail", "group": "G3", "score": 0.70, "f1": 0.72, "n": 3500},
        ],
    }

    # Legacy traffic buckets/metrics + forbidden row-level/OOF/log keys must all be stripped
    poisoned = {
        "by_regime": {"R1": {"S_state": 0.88, "speed_rmse_kmh": 5.0, "n": 2500}},
        "by_corridor": {"D12_I5": {"S_state": 0.8233, "n": 6000}},
        "by_group": {
            "G1": {
                **slices["by_group"]["G1"],
                "S_state": 0.99,
                "y_true": [99.1, 88.2],
                "oof": [0.1, 0.9],
                "labels": [1, 0],
                "judge_log": "secret stderr",
                "station_id": "secret_station",
                "arbitrary_blob": {"nested": 1},
            },
        },
        "worst_slices": [
            {
                **slices["worst_slices"][0],
                "panel": "D7_I10_E",
                "corridor": "D7_I10",
                "regime": "R3",
                "ground_truth": 42.0,
                "timestamp": "2030-11-20T00:00Z",
            }
        ],
    }
    telem = build_eval_telemetry(
        {
            "dev_score": 0.805,
            "sample_count": 13500,
            "error_slices": poisoned,
            "breakdown": {
                "f1": 0.82,
                "logloss": 0.41,
                "y_true": [1, 0],
                "oof": "id,pred\n1,0.5",
                "judge_log": "/private/truth.csv",
                "arbitrary_key": 123,
            },
        },
        eval_wall_sec=12.4,
        telemetry_config={"expose_val_residuals": False},
    )
    clean_slices = telem["error_slices"]
    raw_dump = json.dumps(telem)
    for forbidden in (
        "by_regime", "by_corridor", "S_state", "speed_rmse_kmh", "panel", "corridor", "regime",
        "y_true", "ground_truth", "station_id", "timestamp", "secret_station", "worst_residuals",
        "oof", "labels", "judge_log", "arbitrary_blob", "arbitrary_key",
    ):
        assert forbidden not in raw_dump
    assert clean_slices["by_group"]["G1"]["score"] == pytest.approx(0.88)
    assert clean_slices["by_group"]["G1"]["f1"] == pytest.approx(0.90)
    assert telem["breakdown"] == {"f1": pytest.approx(0.82), "logloss": pytest.approx(0.41)}

    # ProgressTracker & TRAJECTORY.md surface generic aggregate slices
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
    assert any("slices(G1=0.8800,G2=0.8100,G3=0.7250; worst=hard_tail/G3:0.7000)" in ln for ln in lines)

    assemble_trajectory(run_dir, private_dir, research_stop="research_deadline", task="kaggle")
    traj_md = (run_dir / "trajectory/TRAJECTORY.md").read_text(encoding="utf-8")
    assert "G1:0.8800 G2:0.8100 G3:0.7250" in traj_md
    ledger_line = (run_dir / "trajectory/eval-ledger.jsonl").read_text(encoding="utf-8").strip()
    assert json.loads(ledger_line)["telemetry"]["error_slices"]["by_group"]["G3"]["n"] == 6500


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
    assert "tools: read, bash, edit, write, grep, ls" in agent_text

    # resolve_subagent_config picks up subagent_model from budget JSON and respects --no-subagent
    args_auto = SimpleNamespace(no_subagent=False, subagent_model=None, subagent_thinking=None, thinking="high", subagent_name="sol-worker")
    sub_m, sub_t, extra_m, exts = resolve_subagent_config(args_auto, {"subagent_model": "gpt-6.2-sol"})
    assert sub_m == "gpt-6.2-sol" and sub_t == "high" and extra_m == ("gpt-6.2-sol",)
    if Path(SUBAGENT_EXTENSION).is_file():
        assert exts == (SUBAGENT_EXTENSION,)

    args_off = SimpleNamespace(no_subagent=True, subagent_model="gpt-6.2-sol", subagent_thinking=None, thinking="high", subagent_name="sol-worker")
    assert resolve_subagent_config(args_off, {"subagent_model": "gpt-6.2-sol"}) == (None, None, (), ())


def test_model_relay_multi_model_allowlist_and_unknown_rejection(tmp_path):
    from tests._gateway_fixture import fake_gateway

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


@pytest.mark.parametrize(
    "stdout_payload,returncode,expected_error",
    [
        ("not-json", 0, "score_schema_error"),
        ('["list_instead_of_dict"]', 0, "score_schema_error"),
        ('{"proxy_score": 0.5}', 0, "score_schema_error"),
        ('{"dev_score": true}', 0, "score_schema_error"),
        ('{"dev_score": "0.85"}', 0, "score_schema_error"),
        ('{"dev_score": NaN}', 0, "score_schema_error"),
        ('{"dev_score": 0.85, "proxy_score": "bad"}', 0, "score_schema_error"),
        ('{"dev_score": 0.85}', 1, "score_failed"),
    ],
)
def test_eval_queue_score_schema_error_vs_score_failed(tmp_path, stdout_payload, returncode, expected_error):
    import sys
    from integrations.gen2_thin.eval_queue import EvalQueue

    host = tmp_path / "host"
    work = tmp_path / "work"
    host.mkdir()
    work.mkdir()
    (work / "model.py").write_text("print('ok')\n", encoding="utf-8")

    scorer = tmp_path / "fake_scorer.py"
    scorer.write_text(
        "import sys\n"
        f"sys.stderr.write('PRIVATE_SECRET_TRUTH_LOG\\n')\n"
        f"sys.stdout.write({stdout_payload!r})\n"
        f"raise SystemExit({returncode})\n",
        encoding="utf-8",
    )
    queue = EvalQueue(
        host,
        work,
        ("f1", "fold0", 42),
        time.time() + 120,
        [("score", 15, lambda row, art: [sys.executable, str(scorer)])],
        concurrency=1,
    )
    try:
        sub = queue.submit({"artifact": "model.py", "entry": "model.py"})
        cid = sub["eval_id"]
        deadline = time.time() + 10
        row = queue.status(cid)
        while row["state"] in ("queued", "running") and time.time() < deadline:
            time.sleep(0.05)
            row = queue.status(cid)
        assert row["state"] == "error"
        assert row["error"] == expected_error
        assert row["dev_score"] is None
        assert row["proxy_score"] is None
        assert "PRIVATE_SECRET_TRUTH_LOG" not in json.dumps(row)
    finally:
        queue.close()


def test_direct_zip_breakdown_preserves_generic_metrics_and_rejects_leaks():
    from integrations.gen2_ops.kaggle_task import _sanitize_direct_zip_breakdown

    raw = {
        "dev_score": 0.84,
        "samples": [
            {
                "salt": "s1",
                "valid": True,
                "score": 0.84,
                "track_a": {
                    "status": "PASS",
                    "score": 0.84,
                    "f1": 0.82,
                    "pq": 0.79,
                    "n": 200,
                    "metrics": {"precision": 0.85, "recall": 0.80, "y_true": 1.0, "oof": "leak"},
                    "y_true": [1, 0, 1],
                    "labels": [1, 0],
                    "oof": "id,pred\n1,0.9",
                    "judge_log": "/private/truth.csv",
                    "unknown_extra": 999,
                },
            }
        ],
    }
    # Without contract-approved allowed_salts, samples are refused (fail-closed)
    assert _sanitize_direct_zip_breakdown(raw) is None

    clean = _sanitize_direct_zip_breakdown(raw, allowed_salts=("s1",))
    assert clean is not None
    track = clean["samples"][0]["tracks"]["track_a"]
    assert track["status"] == "PASS"
    assert track["f1"] == pytest.approx(0.82)
    assert track["pq"] == pytest.approx(0.79)
    assert track["n"] == 200
    assert track["metrics"] == {"precision": pytest.approx(0.85), "recall": pytest.approx(0.80)}
    dumped = json.dumps(clean)
    for leaked in ("y_true", "labels", "oof", "judge_log", "unknown_extra", "/private/truth.csv"):
        assert leaked not in dumped

    # Fallback breakdown never accepts nested samples or container salt values (even if allowed_salts is set)
    assert _sanitize_direct_zip_breakdown(
        {"breakdown": {"samples": [{"salt": {"y_true": "SENTINEL_TRUTH", "oof": 0.72}, "score": 0.72}]}},
        allowed_salts=("s1",),
    ) is None
    assert _sanitize_direct_zip_breakdown(
        {"samples": [{"salt": {"y_true": "SENTINEL_TRUTH"}, "score": 0.72}]},
        allowed_salts=("s1",),
    ) is None
    assert _sanitize_direct_zip_breakdown(
        {"samples": [{"salt": "s1", "score": 0.72}, {"salt": "s1", "score": 0.11}]},
        allowed_salts=("s1",),
    ) is None

    top_clean = _sanitize_direct_zip_breakdown(
        {
            "breakdown": {
                "f1": 0.81,
                "macro_f1": 0.78,
                "y_true": "1,0,1",
                "oof": "id,p\n1,0.5",
                "judge_log": "traceback",
                "arbitrary_key": 7,
            }
        }
    )
    assert top_clean == {"f1": pytest.approx(0.81), "macro_f1": pytest.approx(0.78)}

    # Adapter-authorized extra metric passes through build_eval_telemetry, but sensitive keys never do
    telem = build_eval_telemetry(
        {
            "dev_score": 0.84,
            "breakdown": {"f1": 0.82, "custom_agg": 12.5, "y_true": 1.0, "oof": 0.2},
        },
        eval_wall_sec=1.0,
        telemetry_config={"allowed_metrics": ("custom_agg", "y_true", "oof")},
    )
    assert telem["breakdown"] == {"f1": pytest.approx(0.82), "custom_agg": pytest.approx(12.5)}

    # Host._public_eval_row defense-in-depth strips tampered breakdown/private fields on projection
    from integrations.gen2_thin.service import Host

    tampered = {
        "id": "cand1",
        "state": "scored",
        "telemetry": {
            "eval_wall_sec": 1.0,
            "y_true": "SENTINEL_TRUTH",
            "worst_residuals": [{"id": "r1", "y_true": "SENTINEL_TRUTH", "error": 1.0}],
            "breakdown": {"samples": [{"salt": {"y_true": "SENTINEL_TRUTH"}, "score": 0.72}]},
        },
    }
    svc = SimpleNamespace(
        evals=SimpleNamespace(telemetry_config={"expose_val_residuals": False, "allowed_salts": ("s1",)}),
        public_scores=lambda: {},
        _top_worst_slices=Host._top_worst_slices,
    )
    pub = Host._public_eval_row(svc, tampered)
    assert "SENTINEL_TRUTH" not in json.dumps(pub)
    assert "breakdown" not in pub["telemetry"]
    assert "worst_residuals" not in pub["telemetry"]


def test_select_equivalence_and_retired_traffic_official_delivery(tmp_path):
    from integrations.gen2_thin.runner import select

    priv = tmp_path / "priv"
    (priv / "host").mkdir(parents=True)
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    def _mk_row(cid, dev, sha, delivery_ok=True):
        return {
            "id": cid,
            "state": "scored",
            "dev_score": dev,
            "proxy_score": dev - 0.01,
            "delivery": {"delivery_ready": delivery_ok},
            "identity": {"kind": "file", "entry": "sub.csv", "sha256": sha, "entry_sha256": sha},
        }

    t0 = {
        "id": "t0",
        "dev_score": 0.70,
        "verified_lb": 0.72,
        "identity": {"kind": "file", "entry": "sub.csv", "sha256": "sha_t0", "entry_sha256": "sha_t0"},
    }
    rows = [
        _mk_row("cand_vetoed", 0.90, "sha_veto"),
        _mk_row("cand_best", 0.85, "sha_best"),
        _mk_row("cand_dup", 0.84, "sha_best"),
        _mk_row("cand_second", 0.80, "sha_second"),
    ]
    pub = {
        "cand_vetoed": {"public_lb_verified": {"score": 0.65}},
        "cand_best": {"public_lb_verified": {"score": 0.78}},
    }

    class _FakeHost:
        direction = 1
        task_type = "csv"
        private = priv
        run = run_dir
        evals = SimpleNamespace(rows=lambda: list(rows))

        @staticmethod
        def public_scores():
            return pub

    receipt = select(_FakeHost(), t0, "kaggle", top_k=2)
    assert receipt["refs"] == ["cand_best", "cand_second"]
    assert receipt["reason"] == "best_delivery_checked_development"
    assert receipt["official_delivery"] == "pending"
    assert [d["candidate_id"] for d in receipt["deduplicated_candidates"]] == ["cand_dup"]
    assert receipt["deduplicated_candidates"][0]["duplicate_of"] == "cand_best"
    assert [v["candidate_id"] for v in receipt["vetoed_candidates"]] == ["cand_vetoed"]

    # T0 fallback never emits retired traffic-only "prior_t0_acceptance"
    class _EmptyHost(_FakeHost):
        evals = SimpleNamespace(rows=lambda: [])

    fb = select(_EmptyHost(), t0, "traffic", top_k=1)
    assert fb["is_t0_fallback"] is True
    assert fb["official_delivery"] == "pending"


def test_resume_model_consistency_decoupled_from_astra63(tmp_path, monkeypatch, capsys):
    from dataclasses import asdict
    import sys
    from threading import Event
    from integrations.gen2_ops.kaggle_task import task_allowed_telemetry_metrics
    from integrations.gen2_ops.run_policy import _validate_astra63, _validate_resume_model_consistency
    from scripts import gen2_run
    from test_gen2_thin_ops import fixture_task

    run_dir = tmp_path / "run-demo"
    run_dir.mkdir()
    state_root = tmp_path / "state"
    priv = state_root / "run-demo"
    priv.mkdir(parents=True)
    priv.chmod(0o700)
    (priv / "JUDGE.json").write_text(
        json.dumps({"task": "kaggle", "kaggle": {"model": "gpt-6.2-astra"}}),
        encoding="utf-8",
    )
    args = SimpleNamespace(
        resume=True,
        task="kaggle",
        run_dir=run_dir,
        state_root=state_root,
        model="gpt-6.2-sol",
        subagent_model=None,
        _profile={"startpoint": {"resume_run_dir": str(run_dir)}},
    )
    task_mismatch = SimpleNamespace(model="gpt-6.2-sol")

    # _validate_astra63 no longer owns generic resume checks
    _validate_astra63(args, task_mismatch)

    # Generic resume consistency check catches both contract-model and requested-model drift
    with pytest.raises(ValueError, match="resume_model_mismatch"):
        _validate_resume_model_consistency(args, task_mismatch)
    with pytest.raises(ValueError, match="resume_model_mismatch"):
        _validate_resume_model_consistency(args, SimpleNamespace(model="gpt-6.2-astra"))

    args_match = SimpleNamespace(**{**args.__dict__, "model": "gpt-6.2-astra"})
    _validate_resume_model_consistency(args_match, SimpleNamespace(model="gpt-6.2-astra"))

    # Mismatched resume_run_dir fails closed
    args_bad_dir = SimpleNamespace(**{**args_match.__dict__, "_profile": {"startpoint": {"resume_run_dir": str(tmp_path / "other")}}})
    with pytest.raises(ValueError, match="resume_run_dir_mismatch"):
        _validate_resume_model_consistency(args_bad_dir, SimpleNamespace(model="gpt-6.2-astra"))

    # Both real gen2_run entrypoints (_run_impl & main frozen-snapshot path) enforce resume model check before GPU/execve
    binding = fixture_task(tmp_path / "ktask")
    contract_doc = {**asdict(binding.task), "model": "gpt-6.2-sol"}
    contract_path = tmp_path / "kaggle_contract.json"
    contract_path.write_text(json.dumps(contract_doc), encoding="utf-8")
    contract_path.chmod(0o600)
    monkeypatch.setattr(gen2_run, "private_file", lambda p: Path(p))
    monkeypatch.setattr(gen2_run, "gpu16_only", lambda: None)
    _, run_args = gen2_run.parse_and_validate_args([
        "--task", "kaggle", "--mode", "live", "--resume",
        "--run-dir", str(run_dir), "--state-root", str(state_root),
        "--kaggle-contract", str(contract_path), "--seconds", "3600", "--seal-buffer", "300",
        "--disable-search", "--disable-egress",
    ])
    with pytest.raises(ValueError, match="resume_model_mismatch"):
        gen2_run._run_impl(run_args, stop_event=Event())
    monkeypatch.delenv("GEN2_FROZEN_SNAPSHOT_ACTIVE", raising=False)
    monkeypatch.setattr(gen2_run, "create_host_snapshot", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("snapshot must not run")))
    monkeypatch.setattr(sys, "argv", [
        "gen2_run.py", "--task", "kaggle", "--mode", "live", "--resume", "--frozen-snapshot",
        "--run-dir", str(run_dir), "--state-root", str(state_root),
        "--kaggle-contract", str(contract_path), "--seconds", "3600", "--seal-buffer", "300",
        "--disable-search", "--disable-egress",
    ])
    with pytest.raises(SystemExit) as exc:
        gen2_run.main()
    assert exc.value.code == 1
    assert "resume_model_mismatch" in capsys.readouterr().err

    # task_allowed_telemetry_metrics returns empty for csv/type_c and only safe aggregate keys for direct_zip
    assert task_allowed_telemetry_metrics(binding.task) == ()
    dz_task = SimpleNamespace(type="direct_zip", direct_zip={"allowed_breakdown_metrics": ["custom_agg", "y_true"]})
    dz_allowed = task_allowed_telemetry_metrics(dz_task)
    assert "phase_errors" in dz_allowed and "custom_agg" in dz_allowed
    telem = build_eval_telemetry(
        {"dev_score": 1.0, "breakdown": {"custom_agg": 2.5, "y_true": 9.0, "oof": "bad"}},
        eval_wall_sec=0.5,
        telemetry_config={"allowed_metrics": dz_allowed},
    )
    assert telem["breakdown"] == {"custom_agg": 2.5}


def test_preflight_only_ntl_contract_original_vs_migrated_parity(tmp_path, monkeypatch):
    from dataclasses import asdict
    from scripts import gen2_run
    from test_gen2_thin_ops import fixture_task

    monkeypatch.setattr("integrations.gen2_ops.control_plane.current_host", lambda: "gpu16")
    binding = fixture_task(tmp_path / "ntl-synth")
    binding.root.chmod(0o700)
    tok_file = tmp_path / "lilac.token"
    tok_file.write_text("dummy-offline-token\n", encoding="utf-8")
    tok_file.chmod(0o600)
    accts_file = tmp_path / "accounts.json"
    accts_file.write_text(
        json.dumps({"accounts": {"lilac1996": {"role": "test", "owner": "lilac1996", "token_file": str(tok_file)}}}),
        encoding="utf-8",
    )
    accts_file.chmod(0o600)
    plat_path = tmp_path / "platform_config.json"
    plat_path.write_text(json.dumps({
        "allowed_accounts": ["lilac1996"],
        "accounts_file": str(accts_file),
        "platform_python": "/usr/bin/python3",
    }), encoding="utf-8")
    plat_path.chmod(0o600)

    base_contract = {
        **asdict(binding.task),
        "competition": "name-that-llm",
        "round_id": "ntl-oot15-v2.1",
        "auth_mode": "subscription",
        "pi_api": "openai-responses",
        "env_root": str(gen2_run.LOCAL / "ntl-synth-env"),
        "account_policy": {"accounts": {"zhitaoz": "main", "lilac1996": "test"}, "selected_account": "lilac1996", "reserve_final": 1},
    }
    contract_path = tmp_path / "kaggle_contract.json"
    rules_path = tmp_path / "rules.md"

    def _run_pf(contract_doc, rules_text, *, enable_submit: bool, accounts=(), main_ack=False):
        contract_path.write_text(json.dumps(contract_doc), encoding="utf-8")
        contract_path.chmod(0o600)
        rules_path.write_text(rules_text, encoding="utf-8")
        rules_path.chmod(0o600)
        prof = {
            "schema_version": "gen2-profile/v1",
            "line": "kaggle-live",
            "run_dir": str(tmp_path / "run-out"),
            "state_root": str(tmp_path / "state-out"),
            "target": {
                "competition_or_board": "name-that-llm",
                "contract_path": str(contract_path),
                "platform_config_path": str(plat_path),
                "rules_path": str(rules_path),
                "mode": "live",
            },
            "startpoint": {"mode": "warm", "tree_enabled": False},
            "resources": {"worker": "gpu16", "gpu_enabled": False, "gpus": 1, "cpus": 4, "memory_gib": 16, "shm_gib": 4, "pids": 256},
            "timing_budget": {"seconds": 3600, "seal_buffer": 300, "score_timeout": 120, "delivery_timeout": 120, "early_finish": "allow"},
            "model_routing": {"auth_mode": "subscription", "model": base_contract["model"], "pi_api": "openai-responses", "thinking": "high"},
            "network_research": {"l1_search": {"enabled": False}, "l2_egress": {"enabled": False}, "l3_dr": {"enabled": False}, "fetch": {"enabled": False}, "paper": {"enabled": False}},
            "alt_worker": {"enabled": False},
            "submission": {"enabled": enable_submit, "accounts": list(accounts), "allow_main_account_explicit_ack": main_ack},
            "post_run": {"auto_u_local": False, "update_tree_if_uncontested": False, "notify_on_complete": False},
        }
        prof_path = tmp_path / "profile.json"
        prof_path.write_text(json.dumps(prof), encoding="utf-8")
        _, args = gen2_run.parse_and_validate_args(["--profile", str(prof_path), "--preflight-only", "--no-default-skills"])
        if getattr(args, "_profile_load_error", None):
            return {"ok": False, "errors": [args._profile_load_error]}
        return gen2_run.preflight_only(args)

    # 1. Original unmigrated NTL banned contract: submit rejected fail-closed; read-only local mode succeeds.
    orig_contract = {
        **base_contract,
        "platform_submissions_disabled": True,
        "online_submit_allowed": False,
        "enable_platform": False,
        "platform_submissions_disabled_reason": (
            "Default online_submit=false for ntl-oot15-v2; requires explicit owner approval before enabling lilac1996."
        ),
    }
    orig_rules = "# Rules\n- **Online Submission Default**: do not attempt platform writes until explicitly authorized by owner.\n"
    pf_orig_sub = _run_pf(orig_contract, orig_rules, enable_submit=True, accounts=["lilac1996"])
    assert pf_orig_sub["ok"] is False
    assert any("platform_submissions_disabled_by_contract" in e for e in pf_orig_sub["errors"])
    pf_orig_ro = _run_pf(orig_contract, orig_rules, enable_submit=False)
    assert pf_orig_ro["ok"] is True, pf_orig_ro["errors"]
    assert pf_orig_ro["resolved_policy"]["platform"] is False

    # 2. Migrated contract (ban explicitly removed + clean rules): authorized test account passes; main without ack fails.
    mig_contract = {**base_contract, "platform_submissions_disabled": False, "online_submit_allowed": True, "enable_platform": True}
    clean_rules = "# Rules\nPure single-doc evaluation.\n"
    pf_mig_ok = _run_pf(mig_contract, clean_rules, enable_submit=True, accounts=["lilac1996"])
    assert pf_mig_ok["ok"] is True, pf_mig_ok["errors"]
    assert pf_mig_ok["resolved_policy"]["platform"] is True
    assert pf_mig_ok["resolved_policy"]["submission"]["accounts"] == ["lilac1996"]
    pf_mig_main_no_ack = _run_pf(mig_contract, clean_rules, enable_submit=True, accounts=["zhitaoz"], main_ack=False)
    assert pf_mig_main_no_ack["ok"] is False
    assert any("main_account_requires_explicit_ack" in e for e in pf_mig_main_no_ack["errors"])
    # Unlisted pool account is NOT auto-admitted on type_c/csv contract
    pf_mig_unlisted = _run_pf(mig_contract, clean_rules, enable_submit=True, accounts=["aodiwang"])
    assert pf_mig_unlisted["ok"] is False
    assert any("kaggle_account_not_allowed" in e for e in pf_mig_unlisted["errors"])
