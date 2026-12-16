"""High-density unit & end-to-end tests for E Agent core CLI, contracts, guardrails, and alert consumer."""
from __future__ import annotations

import fcntl, json, math, os, shlex, stat, subprocess, sys, time
from pathlib import Path
from typing import Any
import pytest

from e_agent.cli import main as cli_main
from e_agent.contracts import (
    ContractError, RULER_ALERT_KEYS, RULER_ALERT_SCHEMA, build_sealed_prediction,
    evaluate_reveal, parse_reveals_payload, sha256_file, strict_load_json,
    validate_prediction, validate_ruler_alert,
)
from e_agent.guard import (
    AnchorLeakageError, IsolationViolationError, OverfitGuardError, ProtectedLockTamperError,
    Rule0ViolationError, assert_fresh_prediction_eval_ids, assert_isolated_out_dir,
    enforce_lane_policy, evaluate_overfit_guard, snapshot_protected_paths, verify_protected_paths,
)
from e_agent.runner import (
    AgentExecutionError, BudgetExceededError, COST_TRACKING_RECEIPT_USD,
    COST_TRACKING_SUBSCRIPTION_UNMETERED, ConcurrentConsumerError, DEFAULT_AGENT_CMD,
    consume_alerts, parse_env_file, resolve_agent_cmd, run_e_agent_session, validate_max_budget_usd,
)

GOOD_STUB = """#!/usr/bin/env python3
import json, os, sys, time
from pathlib import Path
from e_agent.contracts import build_sealed_prediction, atomic_write_json
out, cdir = Path(os.environ["E_AGENT_OUT_DIR"]), Path(os.environ["E_AGENT_OUT_DIR"]) / "candidate"
cdir.mkdir(parents=True, exist_ok=True)
(cdir / "ruler.py").write_text("SCORE = 1.0\\n", encoding="utf-8")
rep = out / "FALSIFICATION_REPORT.md"
rep.write_text("# Report\\nValidated.\\n", encoding="utf-8")
pred = build_sealed_prediction(
    prediction_id=f"pred-{os.environ['E_AGENT_TASK']}", task=os.environ["E_AGENT_TASK"], lane=os.environ["E_AGENT_LANE"],
    from_ruler_id=os.environ["E_AGENT_FROM_RULER_ID"], candidate_ruler_id="v2", external_anchor_count_n=1,
    candidate_rulers_tried_m=1, known_design_eval_ids=["anc_0"],
    predictions=[{"eval_id": "new_1", "ruler_score": 0.9, "predicted_rank": 1, "predicted_collapse_pass": True},
                 {"eval_id": "new_2", "ruler_score": 0.4, "predicted_rank": 2, "predicted_collapse_pass": False}],
)
pf = out / "PRE_REVEAL_PREDICTION.json"
atomic_write_json(pf, pred, exclusive=True)
if cost := os.environ.get("STUB_COST_USD"): atomic_write_json(out / "AGENT_COST_RECEIPT.json", {"total_cost_usd": float(cost)})
if lm := os.environ.get("E_AGENT_LAST_MESSAGE_PATH"): Path(lm).write_text("Done.\\n", encoding="utf-8")
if os.environ.get("STUB_TAMPER_LOCK"): Path(json.loads(os.environ["E_AGENT_PROTECT_LOCKS"])[0]).write_text("TAMPERED\\n", encoding="utf-8")
if sec := os.environ.get("STUB_LEAK_SECRET"):
    sys.stderr.write(f"\\x1b[31merr {sec} http://u:pw123@proxy:8080\\x1b[0m\\ntokens used\\n1,234\\n")
    sys.stdout.write(f"out {sec}\\n")
atomic_write_json(Path(os.environ["E_AGENT_PROPOSAL_PATH"]), {
    "schema_version": "e-vnext-proposal-v1", "e_run_id": os.environ.get("STUB_RUN_ID", os.environ["E_AGENT_RUN_ID"]),
    "candidate_dir": str(cdir), "prediction_file": str(pf), "prediction_sha256": pred["prediction_sha256"],
    "falsification_report_path": os.environ.get("STUB_REPORT_PATH", str(rep)),
    "requires_human_signoff": True, "auto_activate": os.environ.get("STUB_AUTO_ACTIVATE") == "1", "protected_locks_untouched": True,
})
if slp := os.environ.get("STUB_SLEEP_AFTER"): time.sleep(float(slp))
"""

def _stub(path: Path, body: str = GOOD_STUB) -> str:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(path))}"

def _alert(aid: str = "alert-1", *, lane: str = "kaggle", task: str = "demo", status: str = "open",
           ruler_sha: str | None = None, anchors: list[dict[str, Any]] | None = None,
           ev_paths: list[str] | None = None) -> dict[str, Any]:
    return {
        "schema_version": RULER_ALERT_SCHEMA, "alert_id": aid, "created_at": "2026-12-15T00:00:00Z",
        "lane": lane, "task": task, "run_id": "run-1", "ruler_id": "v1", "ruler_sha256": ruler_sha,
        "reason": "local_vs_lb_divergence", "status": status, "summary": "drift detected",
        "evidence": {
            "t0_promotion_path": None, "eval_receipts_paths": ev_paths or [],
            "external_lb_anchors": anchors if anchors is not None else [{"eval_id": "anc_0", "dev_score": 0.8, "external_score": 0.4}],
            "candidate_artifacts_root": None,
        },
    }


def test_cli_help_parity_and_backend_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    assert DEFAULT_AGENT_CMD[0] == "codex"
    for bad in ("agy exec", ["antigravity", "--help"], ""):
        with pytest.raises(ValueError, match="AGY/antigravity"):
            resolve_agent_cmd(bad)
    monkeypatch.setenv("E_AGENT_CMD", "/usr/local/bin/agy run")
    with pytest.raises(ValueError, match="AGY/antigravity"):
        resolve_agent_cmd(None)
    monkeypatch.delenv("E_AGENT_CMD", raising=False)
    assert resolve_agent_cmd(None) == DEFAULT_AGENT_CMD

    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    h1 = subprocess.run([sys.executable, "-m", "e_agent", "--help"], capture_output=True, text=True, env=env, check=True)
    h2 = subprocess.run([sys.executable, "-m", "e_agent.cli", "--help"], capture_output=True, text=True, env=env, check=True)
    assert h1.stdout == h2.stdout
    for cmd in ("init", "bootstrap", "seal-lock-draft", "consume-alerts", "seal-prediction", "verify-reveal"):
        assert cmd in h1.stdout


def test_init_pipeline_isolation_tamper_and_proposal_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    ro = tmp_path / "ro"
    ro.mkdir()
    (ro / "x.txt").write_text("ro\n", encoding="utf-8")
    lock = tmp_path / "VALIDATION_LOCK.json"
    lock.write_text('{"v": 1}\n', encoding="utf-8")
    sha_before = sha256_file(lock)
    cmd = _stub(tmp_path / "stub.py")

    out_ok = tmp_path / "ws" / "run1"
    assert cli_main(["init", "--lane", "kaggle", "--task", "demo", "--read-only-path", str(ro),
                     "--protect-lock", str(lock), "--out-dir", str(out_ok), "--workspace-root", str(tmp_path / "ws"),
                     "--timeout-sec", "20", "--agent-cmd", cmd]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["protected_locks_untouched"] is True and res["auto_activate"] is False and res["requires_human_signoff"] is True
    assert sha256_file(lock) == sha_before and (out_ok / "LOCK_SNAPSHOT_PRE.json").is_file()

    # Isolation violations: non-empty out_dir, overlap ro, escape workspace_root, symlink out_dir
    with pytest.raises(IsolationViolationError, match="empty or nonexistent"):
        assert_isolated_out_dir(out_ok, require_empty=True)
    with pytest.raises(IsolationViolationError, match="overlaps"):
        assert_isolated_out_dir(ro / "sub", read_only_paths=[ro])
    with pytest.raises(IsolationViolationError, match="strictly inside"):
        assert_isolated_out_dir(tmp_path / "outside", workspace_root=tmp_path / "ws")
    sym = tmp_path / "ws" / "sym_out"
    sym.symlink_to(tmp_path / "ws" / "real_target")
    with pytest.raises(IsolationViolationError, match="symlink"):
        assert_isolated_out_dir(sym, workspace_root=tmp_path / "ws")

    # Tamper detection on file & directory
    lock_dir = tmp_path / "lock_dir"
    lock_dir.mkdir()
    (lock_dir / "a.txt").write_text("ok\n", encoding="utf-8")
    snap = snapshot_protected_paths([lock_dir])
    (lock_dir / "a.txt").write_text("mut\n", encoding="utf-8")
    (lock_dir / "new.txt").write_text("add\n", encoding="utf-8")
    ver = verify_protected_paths(snap)
    assert not ver.untouched and ver.modified and ver.added

    monkeypatch.setenv("STUB_TAMPER_LOCK", "1")
    out_tamper = tmp_path / "ws" / "run_tamper"
    with pytest.raises(ProtectedLockTamperError):
        run_e_agent_session(mode="init", lane="kaggle", task="demo", out_dir=out_tamper, protect_locks=[lock], agent_cmd=cmd)
    assert (out_tamper / "TAMPER_VIOLATION.json").is_file() and (out_tamper / "VNEXT_PROPOSAL.INVALIDATED.json").is_file()
    lock.write_text('{"v": 1}\n', encoding="utf-8")
    monkeypatch.delenv("STUB_TAMPER_LOCK")

    # Unbound e_run_id, auto_activate=true, host-reserved report
    for env_k, env_v, match in (
        ("STUB_RUN_ID", "wrong-id", "e_run_id mismatch"),
        ("STUB_AUTO_ACTIVATE", "1", "auto_activate=false"),
        ("STUB_REPORT_PATH", "LOCK_SNAPSHOT_PRE.json", "Host-reserved"),
    ):
        monkeypatch.setenv(env_k, env_v)
        with pytest.raises(ContractError, match=match):
            run_e_agent_session(mode="init", lane="kaggle", task="demo", out_dir=tmp_path / "ws" / f"bad_{env_k}", agent_cmd=cmd)
        monkeypatch.delenv(env_k)


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf, 0.0, -5.0, True, "bad"])
def test_budget_validation_and_post_run_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_val: Any) -> None:
    with pytest.raises(ValueError, match="max_budget_usd"):
        validate_max_budget_usd(bad_val)

    if bad_val in (math.nan, math.inf, 0.0):
        with pytest.raises(SystemExit) as ex:
            cli_main(["init", "--lane", "kaggle", "--task", "t", "--out-dir", str(tmp_path / "o"), "--max-budget-usd", str(bad_val)])
        assert ex.value.code == 2

    if bad_val == 0.0:
        cmd = _stub(tmp_path / "stub_cost.py")
        monkeypatch.setenv("STUB_COST_USD", "12.5")
        out_over = tmp_path / "over_cap"
        with pytest.raises(BudgetExceededError, match="exceeded budget cap"):
            run_e_agent_session(mode="init", lane="kaggle", task="demo", out_dir=out_over, max_budget_usd=5.0, agent_cmd=cmd)
        assert (out_over / "VNEXT_PROPOSAL.INVALIDATED.json").is_file()
        assert strict_load_json(out_over / "E_RUN_RECEIPT.json")["status"] == "budget_exceeded"
        monkeypatch.setenv("STUB_COST_USD", "2.5")
        ok = run_e_agent_session(mode="init", lane="kaggle", task="demo", out_dir=tmp_path / "under_cap", max_budget_usd=5.0, agent_cmd=cmd)
        assert ok.observed_cost_usd == 2.5 and ok.cost_tracking_mode == COST_TRACKING_RECEIPT_USD


@pytest.mark.parametrize("lane", ["research", "research_dev", "unknown_lane"])
def test_rule0_lane_enforcement_and_live_path_markers(tmp_path: Path, lane: str) -> None:
    with pytest.raises(Rule0ViolationError):
        enforce_lane_policy(lane)
    if lane != "unknown_lane":
        assert enforce_lane_policy(lane, mounted_paths=[tmp_path / "iso"], allow_isolated_research_arm=True, research_arm_declaration="isolated-exp") == lane
        for live in ("/mnt/zt/disk4/trajectory-lake/x", "/mnt/disk1/zengzhitao/rsi-lab/y", "/home/u/.local/state/gen2-tasks/z"):
            with pytest.raises(Rule0ViolationError, match="live production path"):
                enforce_lane_policy(lane, mounted_paths=[live], allow_isolated_research_arm=True, research_arm_declaration="isolated-exp")


def test_seal_prediction_and_verify_reveal_contracts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    preds_f, anc_f, rev_f = tmp_path / "preds.json", tmp_path / "anc.json", tmp_path / "rev.json"
    preds_f.write_text(json.dumps([
        {"eval_id": "f1", "ruler_score": 0.9, "predicted_rank": 1, "predicted_collapse_pass": True},
        {"eval_id": "f2", "ruler_score": 0.7, "predicted_rank": 2, "predicted_collapse_pass": True},
        {"eval_id": "f3", "ruler_score": 0.2, "predicted_rank": 3, "predicted_collapse_pass": False},
    ]), encoding="utf-8")
    anc_f.write_text(json.dumps(["a1", "a2", "a1"]), encoding="utf-8")
    out_pred = tmp_path / "PRE_REVEAL_PREDICTION.json"

    # Anchor count mismatch
    assert cli_main(["seal-prediction", "--task", "demo", "--lane", "kaggle", "--from-ruler-id", "v1", "--candidate-ruler-id", "v2",
                     "--n-anchors", "5", "--m-tried", "2", "--predictions", str(preds_f), "--design-seen-eval-ids", str(anc_f), "--out", str(out_pred)]) == 1
    assert "does not match deduplicated design_seen_eval_ids" in capsys.readouterr().out

    # Overfit guard N=2 < 15, M=4 > 3 blocked without --acknowledge-overfit-risk
    assert evaluate_overfit_guard(2, 4).blocked is True
    assert cli_main(["seal-prediction", "--task", "demo", "--lane", "kaggle", "--from-ruler-id", "v1", "--candidate-ruler-id", "v2",
                     "--n-anchors", "2", "--m-tried", "4", "--predictions", str(preds_f), "--design-seen-eval-ids", str(anc_f), "--out", str(out_pred)]) == 1
    assert json.loads(capsys.readouterr().out)["overfit_risk_flag"] is True

    # Seal with --acknowledge-overfit-risk, then refuse write-once overwrite
    assert cli_main(["seal-prediction", "--task", "demo", "--lane", "kaggle", "--from-ruler-id", "v1", "--candidate-ruler-id", "v2",
                     "--n-anchors", "2", "--m-tried", "4", "--predictions", str(preds_f), "--design-seen-eval-ids", str(anc_f),
                     "--out", str(out_pred), "--acknowledge-overfit-risk"]) == 0
    sealed = json.loads(capsys.readouterr().out)
    assert cli_main(["seal-prediction", "--task", "demo", "--lane", "kaggle", "--from-ruler-id", "v1", "--candidate-ruler-id", "v2",
                     "--n-anchors", "2", "--m-tried", "4", "--predictions", str(preds_f), "--design-seen-eval-ids", str(anc_f),
                     "--out", str(out_pred), "--acknowledge-overfit-risk"]) == 1
    assert "FileExistsError" in capsys.readouterr().out

    # Verify reveal: blocked by overfit until --human-override-overfit; bad expected_sha256 rejected
    rev_f.write_text(json.dumps([
        {"eval_id": "f1", "external_score": 0.95, "collapse_passed": True},
        {"eval_id": "f2", "external_score": 0.75, "collapse_passed": True},
        {"eval_id": "f3", "external_score": 0.10, "collapse_passed": False},
    ]), encoding="utf-8")
    assert cli_main(["verify-reveal", "--prediction", str(out_pred), "--reveals", str(rev_f), "--expected-sha256", "0" * 64]) == 1
    assert "does not match --expected-sha256" in capsys.readouterr().out

    assert cli_main(["verify-reveal", "--prediction", str(out_pred), "--reveals", str(rev_f), "--expected-sha256", sealed["prediction_sha256"]]) == 0
    r_blk = json.loads(capsys.readouterr().out)
    assert r_blk["verdict"] == "blocked_overfit_risk_requires_human_override" and r_blk["ranking_signal"] == "predicted_rank"

    assert cli_main(["verify-reveal", "--prediction", str(out_pred), "--reveals", str(rev_f), "--human-override-overfit"]) == 0
    r_ok = json.loads(capsys.readouterr().out)
    assert r_ok["verdict"] == "pass_for_human_signoff" and r_ok["kendall_tau"] == 1.0

    # Anchor leakage, contradictory rank, forged overfit_risk_flag, minimize direction, collapse skipped -> inconclusive
    with pytest.raises(AnchorLeakageError):
        assert_fresh_prediction_eval_ids(["a1", "f1"], ["a1"])
    with pytest.raises(ContractError, match="contradicts"):
        build_sealed_prediction(prediction_id="p-bad", task="t", lane="kaggle", from_ruler_id="v1", candidate_ruler_id="v2",
                                external_anchor_count_n=0, candidate_rulers_tried_m=1,
                                predictions=[{"eval_id": "x1", "ruler_score": 0.1, "predicted_rank": 1, "predicted_collapse_pass": True},
                                             {"eval_id": "x2", "ruler_score": 0.9, "predicted_rank": 2, "predicted_collapse_pass": True}])
    forged = strict_load_json(out_pred)
    forged["overfit_risk_flag"] = False
    with pytest.raises(ContractError, match="contradicts deterministic rule"):
        validate_prediction(forged, verify_hash=False)

    min_doc = build_sealed_prediction(prediction_id="p-min", task="t", lane="kaggle", from_ruler_id="v1", candidate_ruler_id="v2",
                                      external_anchor_count_n=0, candidate_rulers_tried_m=1, direction="minimize",
                                      predictions=[{"eval_id": "m1", "ruler_score": 0.1, "predicted_rank": 1, "predicted_collapse_pass": True},
                                                   {"eval_id": "m2", "ruler_score": 0.5, "predicted_rank": 2, "predicted_collapse_pass": True}])
    rep_min = evaluate_reveal(min_doc, parse_reveals_payload([{"eval_id": "m1", "external_score": 0.2}, {"eval_id": "m2", "external_score": 0.8}], direction="minimize"))
    assert rep_min["kendall_tau"] == 1.0 and rep_min["collapse_check_skipped"] is True and rep_min["verdict"] == "inconclusive"


def test_consume_alerts_sidecar_retry_cooldown_lock_and_step1_interop(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    alerts_dir, ws = tmp_path / "alerts", tmp_path / "ws"
    alerts_dir.mkdir()
    a1, a2, a_r0 = _alert("ra-0000000000000001"), _alert("ra-0000000000000002"), _alert("ra-0000000000000003", lane="research")
    assert set(a1) == RULER_ALERT_KEYS and validate_ruler_alert(a1)["ruler_sha256"] is None
    for name, content in (("01.json", json.dumps(a1)), ("02.json", json.dumps(a2)), ("03.json", json.dumps(a_r0)), ("99_bad.json", "{bad json")):
        (alerts_dir / name).write_text(content, encoding="utf-8")

    # Concurrent consumer lock check
    with (alerts_dir / ".e_agent_consume.lock").open("a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ConcurrentConsumerError):
            consume_alerts(alerts_dir=alerts_dir, workspace_root=ws, agent_cmd=_stub(tmp_path / "st.py"))
        fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    # First run: alert-1/2 fail (retryable), alert-3-r0 fails (non-retryable Rule 0)
    bad_cmd = f"{shlex.quote(sys.executable)} -c 'import sys; sys.exit(1)'"
    s1 = consume_alerts(alerts_dir=alerts_dir, workspace_root=ws, cooldown_sec=0, max_runs=5, agent_cmd=bad_cmd, now_epoch=1000.0)
    assert s1["failed"] == 3 and len(s1["invalid_files"]) == 1
    assert strict_load_json(ws / "_consumer_state" / "ra-0000000000000003.json")["retryable"] is False
    assert strict_load_json(ws / "_consumer_state" / "ra-0000000000000001.json")["retryable"] is True

    # Retry with good stub + cooldown=600 -> alert-1 proposed, alert-2 skipped cooldown, alert-3-r0 skipped non-retryable
    rc = cli_main(["consume-alerts", "--alerts-dir", str(alerts_dir), "--workspace-root", str(ws),
                   "--cooldown-sec", "600", "--max-runs", "5", "--retry-failed", "--agent-cmd", _stub(tmp_path / "good.py")])
    s2 = json.loads(capsys.readouterr().out)
    assert rc == 0 and s2["proposed"] == 1 and len(s2["skipped_cooldown"]) == 1 and len(s2["skipped_failed"]) == 1
    assert strict_load_json(alerts_dir / "01.json")["status"] == "proposed"

    # Cross-Step-1 trajectory-ops closed-schema interop
    traj_root = Path(__file__).resolve().parents[2] / "trajectory-ops"
    if (traj_root / "trajectory_ops" / "schemas.py").is_file():
        sys.path.insert(0, str(traj_root))
        from trajectory_ops.schemas import validate_ruler_alert as step1_validate  # type: ignore
        assert step1_validate(strict_load_json(alerts_dir / "01.json")) == []


def test_timeout_recovery_pg_kill_codex_tokens_env_and_redaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cmd = _stub(tmp_path / "stub_rt.py")

    # Timeout recovery with valid deliverables
    monkeypatch.setenv("STUB_SLEEP_AFTER", "5")
    res_to = run_e_agent_session(mode="init", lane="kaggle", task="to_ok", out_dir=tmp_path / "to_ok", timeout_sec=1, agent_cmd=cmd)
    assert res_to.timed_out_after_deliverables is True
    assert strict_load_json(tmp_path / "to_ok" / "E_RUN_RECEIPT.json")["status"] == "proposed"
    monkeypatch.delenv("STUB_SLEEP_AFTER")

    # Timeout without deliverables -> fail-closed
    sleeper = _stub(tmp_path / "sleep.py", "#!/usr/bin/env python3\nimport time\ntime.sleep(5)\n")
    with pytest.raises(AgentExecutionError, match="timed out"):
        run_e_agent_session(mode="init", lane="kaggle", task="to_bad", out_dir=tmp_path / "to_bad", timeout_sec=1, agent_cmd=sleeper)
    assert strict_load_json(tmp_path / "to_bad" / "E_RUN_RECEIPT.json")["status"] == "timeout"

    # SIGTERM-ignoring grandchild killed before return
    pid_file = tmp_path / "grandchild.pid"
    gc_stub = _stub(tmp_path / "gc.py", f"""#!/usr/bin/env python3
import subprocess, sys
code = "import signal, time\\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\\ntime.sleep(30)"
p = subprocess.Popen([sys.executable, "-c", code])
open({str(pid_file)!r}, "w").write(str(p.pid))
""")
    with pytest.raises(AgentExecutionError):
        run_e_agent_session(mode="init", lane="kaggle", task="gc", out_dir=tmp_path / "gc", timeout_sec=2, agent_cmd=gc_stub)
    gc_pid = int(pid_file.read_text().strip())
    time.sleep(0.1)
    with pytest.raises(ProcessLookupError):
        os.kill(gc_pid, 0)

    # Env-file + secret redaction + codex fake binary token & subscription_unmetered tracking
    env_f = tmp_path / "sub.env"
    secret = "sk-topsecret-token-987654"
    env_f.write_text(f"export API_TOKEN='{secret}'\nHTTP_PROXY=http://u:pw123@127.0.0.1:17890\n", encoding="utf-8")
    assert parse_env_file(env_f)["API_TOKEN"] == secret
    with pytest.raises(FileNotFoundError):
        run_e_agent_session(mode="init", lane="kaggle", task="noenv", out_dir=tmp_path / "noenv", env_file=tmp_path / "missing.env", agent_cmd=cmd)

    codex_bin = tmp_path / "codex"
    codex_bin.write_text(GOOD_STUB, encoding="utf-8")
    codex_bin.chmod(0o755)
    monkeypatch.setenv("STUB_LEAK_SECRET", secret)
    res_cx = run_e_agent_session(mode="init", lane="kaggle", task="cx", out_dir=tmp_path / "cx", env_file=env_f, agent_cmd=[str(codex_bin)])
    assert res_cx.cost_tracking_mode == COST_TRACKING_SUBSCRIPTION_UNMETERED
    assert res_cx.observed_tokens and res_cx.observed_tokens["total_tokens"] == 1234
    assert res_cx.env_file_keys_count == 2 and "API_TOKEN" not in os.environ
    for fname in ("agent_stdout.log", "agent_stderr.log", "E_RUN_RECEIPT.json"):
        blob = (tmp_path / "cx" / fname).read_text(encoding="utf-8")
        assert secret not in blob and "pw123" not in blob and "[REDACTED]" in blob
