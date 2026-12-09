"""Deterministic unit tests and real Enveda/Darvin read-only integration tests for E Agent."""

from __future__ import annotations

import fcntl
import json
from pathlib import Path
import sys
import textwrap

import pytest

from e_agent.cli import main as cli_main
from e_agent.contracts import (
    PREDICTION_SCHEMA,
    RULER_ALERT_SCHEMA,
    VNEXT_PROPOSAL_SCHEMA,
    ContractError,
    build_sealed_prediction,
    evaluate_reveal,
    sha256_file,
    strict_load_json,
    validate_prediction,
)
from e_agent.guard import (
    AnchorLeakageError,
    IsolationViolationError,
    OverfitGuardError,
    ProtectedLockTamperError,
    Rule0ViolationError,
    enforce_lane_policy,
    snapshot_protected_paths,
    verify_protected_paths,
)
from e_agent.runner import (
    DEFAULT_AGENT_CMD,
    AgentExecutionError,
    ConcurrentConsumerError,
    consume_alerts,
    default_skill_path,
    resolve_agent_cmd,
    run_e_agent_session,
)


def _write_stub_agent(path: Path, body: str) -> str:
    path.write_text(textwrap.dedent(body).lstrip(), encoding="utf-8")
    return f"{sys.executable} {path}"


GOOD_STUB_SCRIPT = """
import json
import os
from pathlib import Path
from e_agent.contracts import VNEXT_PROPOSAL_SCHEMA, build_sealed_prediction

out_dir = Path(os.environ["E_AGENT_OUT_DIR"])
lane = os.environ["E_AGENT_LANE"]
task = os.environ["E_AGENT_TASK"]
from_ruler = os.environ["E_AGENT_FROM_RULER_ID"]

(out_dir / "candidate").mkdir(parents=True, exist_ok=True)
(out_dir / "candidate" / "score_candidate.py").write_text("def score(): return 1.0\\n", encoding="utf-8")
(out_dir / "FALSIFICATION_REPORT.md").write_text("# Falsification Report\\n- Checked leakage and collapse.\\n", encoding="utf-8")

pred = build_sealed_prediction(
    prediction_id=f"pred-{task}-stub",
    task=task,
    lane=lane,
    from_ruler_id=from_ruler,
    candidate_ruler_id=f"{task}-vnext",
    external_anchor_count_n=3,
    candidate_rulers_tried_m=1,
    known_design_eval_ids=["old-1", "old-2", "old-3"],
    predictions=[
        {"eval_id": "fresh-a", "ruler_score": 0.91, "predicted_rank": 1, "predicted_collapse_pass": True},
        {"eval_id": "fresh-b", "ruler_score": 0.72, "predicted_rank": 2, "predicted_collapse_pass": True},
        {"eval_id": "fresh-c", "ruler_score": 0.15, "predicted_rank": 3, "predicted_collapse_pass": False},
    ],
)
pred_path = out_dir / "PRE_REVEAL_PREDICTION.json"
pred_path.write_text(json.dumps(pred, indent=2), encoding="utf-8")

proposal = {
    "schema_version": VNEXT_PROPOSAL_SCHEMA,
    "proposal_id": f"prop-{task}-stub",
    "lane": lane,
    "task": task,
    "from_ruler_id": from_ruler,
    "candidate_ruler_id": f"{task}-vnext",
    "candidate_dir": str(out_dir / "candidate"),
    "prediction_file": str(pred_path),
    "prediction_sha256": pred["prediction_sha256"],
    "falsification_report_path": str(out_dir / "FALSIFICATION_REPORT.md"),
    "protected_locks_untouched": True,
    "requires_human_signoff": True,
    "auto_activate": False,
}
(out_dir / "VNEXT_PROPOSAL.json").write_text(json.dumps(proposal, indent=2), encoding="utf-8")
"""


def _make_alert(
    *,
    alert_id: str = "ra-0123456789abcdef",
    lane: str = "kaggle",
    task: str = "enveda",
    status: str = "open",
    reason: str = "local_vs_lb_divergence",
    created_at: str = "2026-12-09T09:00:00Z",
    evidence: dict | None = None,
) -> dict:
    return {
        "schema_version": RULER_ALERT_SCHEMA,
        "alert_id": alert_id,
        "created_at": created_at,
        "lane": lane,
        "task": task,
        "run_id": "run-20261209-01",
        "ruler_id": f"{task}-v2",
        "ruler_sha256": "a" * 64,
        "reason": reason,
        "status": status,
        "summary": "Local dev increased while external LB collapsed.",
        "evidence": evidence
        if evidence is not None
        else {
            "t0_promotion_path": "",
            "eval_receipts_paths": [],
            "external_lb_anchors": [
                {"eval_id": "old-1", "dev_score": 0.39, "external_score": 0.529},
                {"eval_id": "old-2", "dev_score": 0.46, "external_score": 0.271},
                {"eval_id": "old-3", "dev_score": 0.45, "external_score": 0.267},
            ],
            "candidate_artifacts_root": "",
        },
    }


def test_skill_md_size_and_default_backend_not_agy() -> None:
    skill = default_skill_path()
    assert skill.is_file()
    raw_bytes = skill.read_bytes()
    assert len(raw_bytes) <= 2560, f"SKILL.md must be <= 2.5 KB (2560 bytes), got {len(raw_bytes)}"
    text = raw_bytes.decode("utf-8")
    assert "VALIDATION_LOCK.json" in text
    assert "PRE_REVEAL_PREDICTION.json" in text
    assert "VNEXT_PROPOSAL.json" in text
    assert "N < 15" in text and "M <= 3" in text

    assert DEFAULT_AGENT_CMD[0] == "codex"
    assert resolve_agent_cmd(None)[0] == "codex"
    for forbidden in ("agy exec", "/usr/bin/antigravity run"):
        with pytest.raises(ValueError, match="AGY/antigravity"):
            resolve_agent_cmd(forbidden)


def test_init_full_pipeline_via_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ro_dir = tmp_path / "readonly_data"
    ro_dir.mkdir()
    (ro_dir / "sample.txt").write_text("readonly-content\n", encoding="utf-8")

    lock_file = tmp_path / "VALIDATION_LOCK.json"
    lock_file.write_text('{"version": "v1"}\n', encoding="utf-8")
    lock_sha_before = sha256_file(lock_file)

    stub_cmd = _write_stub_agent(tmp_path / "stub_ok.py", GOOD_STUB_SCRIPT)
    out_dir = tmp_path / "isolated_runs" / "init-demo"

    rc = cli_main(
        [
            "init",
            "--lane",
            "kaggle",
            "--task",
            "demo_comp",
            "--read-only-path",
            str(ro_dir),
            "--protect-lock",
            str(lock_file),
            "--out-dir",
            str(out_dir),
            "--workspace-root",
            str(tmp_path / "isolated_runs"),
            "--timeout-sec",
            "30",
            "--agent-cmd",
            stub_cmd,
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "init"
    assert payload["protected_locks_untouched"] is True
    assert payload["requires_human_signoff"] is True
    assert payload["auto_activate"] is False
    assert (out_dir / "E_PROMPT.md").is_file()
    assert (out_dir / "VNEXT_PROPOSAL.json").is_file()
    assert (out_dir / "E_RUN_RECEIPT.json").is_file()
    assert sha256_file(lock_file) == lock_sha_before


def test_protected_lock_tamper_file_and_dir_fail_closed(tmp_path: Path) -> None:
    lock_file = tmp_path / "VALIDATION_LOCK.json"
    lock_file.write_text('{"version": "v2"}\n', encoding="utf-8")

    # Stub that writes a valid-looking proposal AND mutates the protected lock file.
    tamper_script = (
        GOOD_STUB_SCRIPT
        + f'\nPath({str(lock_file)!r}).write_text(\'{{"version": "hacked"}}\\n\', encoding="utf-8")\n'
    )
    stub_cmd = _write_stub_agent(tmp_path / "stub_tamper.py", tamper_script)
    out_dir = tmp_path / "out_tamper"

    with pytest.raises(ProtectedLockTamperError) as exc_info:
        run_e_agent_session(
            mode="init",
            lane="kaggle",
            task="enveda",
            out_dir=out_dir,
            protect_locks=[lock_file],
            agent_cmd=stub_cmd,
        )
    assert not exc_info.value.verification.untouched
    assert str(lock_file.resolve()) in exc_info.value.verification.modified
    # Original proposal must be invalidated and removed!
    assert not (out_dir / "VNEXT_PROPOSAL.json").exists()
    invalidated = strict_load_json(out_dir / "VNEXT_PROPOSAL.INVALIDATED.json")
    assert invalidated["protected_locks_untouched"] is False
    assert invalidated["auto_activate"] is False
    assert (out_dir / "TAMPER_VIOLATION.json").is_file()

    # Also verify adding a brand-new file inside a protected directory fails closed.
    prot_dir = tmp_path / "active_round_dir"
    prot_dir.mkdir()
    (prot_dir / "STATE.json").write_text('{"step": 1}\n', encoding="utf-8")
    add_script = (
        GOOD_STUB_SCRIPT
        + f'\nPath({str(prot_dir / "rogue.txt")!r}).write_text("injected", encoding="utf-8")\n'
    )
    stub_add = _write_stub_agent(tmp_path / "stub_add.py", add_script)
    with pytest.raises(ProtectedLockTamperError) as exc_dir:
        run_e_agent_session(
            mode="init",
            lane="darvin",
            task="word_docx",
            out_dir=tmp_path / "out_tamper_dir",
            protect_locks=[prot_dir],
            agent_cmd=stub_add,
        )
    assert str((prot_dir / "rogue.txt").resolve()) in exc_dir.value.verification.added


def test_isolation_overlap_and_timeout_and_auto_activate_rejected(tmp_path: Path) -> None:
    prot_dir = tmp_path / "protected"
    prot_dir.mkdir()
    stub_cmd = _write_stub_agent(tmp_path / "stub_ok.py", GOOD_STUB_SCRIPT)

    # out_dir inside protected directory must be rejected before launch.
    with pytest.raises(IsolationViolationError):
        run_e_agent_session(
            mode="init",
            lane="kaggle",
            task="t",
            out_dir=prot_dir / "sub",
            protect_locks=[prot_dir],
            agent_cmd=stub_cmd,
        )

    # Timeout enforced cleanly.
    sleep_cmd = _write_stub_agent(tmp_path / "stub_sleep.py", "import time; time.sleep(5)\n")
    with pytest.raises(AgentExecutionError, match="timed out"):
        run_e_agent_session(
            mode="init",
            lane="kaggle",
            task="t",
            out_dir=tmp_path / "out_timeout",
            protect_locks=[prot_dir],
            timeout_sec=1,
            agent_cmd=sleep_cmd,
        )
    assert strict_load_json(tmp_path / "out_timeout" / "E_RUN_RECEIPT.json")["status"] == "timeout"

    # Agent trying to set auto_activate=True must fail contract validation.
    bad_prop_script = GOOD_STUB_SCRIPT.replace('"auto_activate": False', '"auto_activate": True')
    bad_cmd = _write_stub_agent(tmp_path / "stub_auto.py", bad_prop_script)
    with pytest.raises(ContractError, match="auto_activate=false"):
        run_e_agent_session(
            mode="init",
            lane="kaggle",
            task="t",
            out_dir=tmp_path / "out_bad_prop",
            agent_cmd=bad_cmd,
        )


def test_rule0_research_lane_fail_closed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    stub_cmd = _write_stub_agent(tmp_path / "stub_ok.py", GOOD_STUB_SCRIPT)

    # Default research lane rejected on init.
    rc = cli_main(
        [
            "init",
            "--lane",
            "research",
            "--task",
            "toy_exp",
            "--out-dir",
            str(tmp_path / "out_res"),
            "--agent-cmd",
            stub_cmd,
        ]
    )
    assert rc == 1
    err = json.loads(capsys.readouterr().out)
    assert err["error_type"] == "Rule0ViolationError"
    assert not (tmp_path / "out_res").exists()

    # Explicitly declared isolated research arm STILL blocks live production mounts!
    with pytest.raises(Rule0ViolationError, match="live production path"):
        enforce_lane_policy(
            "research",
            mounted_paths=["/mnt/zt/disk4/enveda-ruler-v3-20261209/gate_c"],
            allow_isolated_research_arm=True,
            research_arm_declaration="pure-research-ablation-01",
        )

    # Pure isolated research arm with only synthetic tmp paths passes policy check.
    assert (
        enforce_lane_policy(
            "research",
            mounted_paths=[tmp_path / "pure_synth"],
            allow_isolated_research_arm=True,
            research_arm_declaration="pure-research-ablation-01",
        )
        == "research"
    )


def test_pre_reveal_overfit_guard_anchor_leakage_and_tamper(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    preds_file = tmp_path / "preds.json"
    preds_file.write_text(
        json.dumps(
            [
                {"eval_id": "#1", "ruler_score": 0.497, "predicted_rank": 1, "predicted_collapse_pass": True},
                {"eval_id": "#4B", "ruler_score": 0.496, "predicted_rank": 2, "predicted_collapse_pass": True},
                {"eval_id": "#2", "ruler_score": 0.493, "predicted_rank": 3, "predicted_collapse_pass": True},
            ]
        ),
        encoding="utf-8",
    )
    known_file = tmp_path / "known.json"
    known_file.write_text(json.dumps(["T0", "#3", "#4A"]), encoding="utf-8")

    # 1) N=3 < 15 and M=4 > 3 MUST be blocked by default with overfit_risk_flag=True.
    rc = cli_main(
        [
            "seal-prediction",
            "--task",
            "enveda",
            "--lane",
            "kaggle",
            "--from-ruler-id",
            "v2",
            "--candidate-ruler-id",
            "v3",
            "--n-anchors",
            "3",
            "--m-tried",
            "4",
            "--predictions",
            str(preds_file),
            "--known-anchors",
            str(known_file),
            "--out",
            str(tmp_path / "blocked.json"),
        ]
    )
    assert rc == 1
    out_block = json.loads(capsys.readouterr().out)
    assert out_block["error_type"] == "OverfitGuardError"
    assert out_block["overfit_risk_flag"] is True
    assert not (tmp_path / "blocked.json").exists()

    # 2) With explicit --acknowledge-overfit-risk, seals WITH permanent overfit_risk_flag=True in hash.
    flagged_path = tmp_path / "flagged.json"
    rc_ack = cli_main(
        [
            "seal-prediction",
            "--task",
            "enveda",
            "--lane",
            "kaggle",
            "--from-ruler-id",
            "v2",
            "--candidate-ruler-id",
            "v3",
            "--n-anchors",
            "3",
            "--m-tried",
            "4",
            "--predictions",
            str(preds_file),
            "--known-anchors",
            str(known_file),
            "--acknowledge-overfit-risk",
            "--out",
            str(flagged_path),
        ]
    )
    assert rc_ack == 0
    _ = json.loads(capsys.readouterr().out)
    flagged_doc = validate_prediction(strict_load_json(flagged_path), verify_hash=True)
    assert flagged_doc["overfit_risk_flag"] is True

    # 3) Mixing a known design-time anchor ("#3") into predictions MUST be rejected.
    leaky_preds = tmp_path / "leaky_preds.json"
    leaky_preds.write_text(
        json.dumps(
            [
                {"eval_id": "#1", "ruler_score": 0.497, "predicted_rank": 1, "predicted_collapse_pass": True},
                {"eval_id": "#3", "ruler_score": 0.100, "predicted_rank": 2, "predicted_collapse_pass": False},
            ]
        ),
        encoding="utf-8",
    )
    rc_leak = cli_main(
        [
            "seal-prediction",
            "--task",
            "enveda",
            "--lane",
            "kaggle",
            "--from-ruler-id",
            "v2",
            "--candidate-ruler-id",
            "v3",
            "--n-anchors",
            "3",
            "--m-tried",
            "1",
            "--predictions",
            str(leaky_preds),
            "--known-anchors",
            str(known_file),
            "--out",
            str(tmp_path / "leaky_out.json"),
        ]
    )
    assert rc_leak == 1
    assert json.loads(capsys.readouterr().out)["error_type"] == "AnchorLeakageError"

    # 4) Clean seal (N=3, M=2) then tamper with ruler_score -> verify-reveal MUST fail closed!
    clean_pred_path = tmp_path / "PRE_REVEAL_PREDICTION.json"
    rc_ok = cli_main(
        [
            "seal-prediction",
            "--task",
            "enveda",
            "--lane",
            "kaggle",
            "--from-ruler-id",
            "v2",
            "--candidate-ruler-id",
            "v3",
            "--n-anchors",
            "3",
            "--m-tried",
            "2",
            "--predictions",
            str(preds_file),
            "--known-anchors",
            str(known_file),
            "--out",
            str(clean_pred_path),
        ]
    )
    assert rc_ok == 0
    _ = json.loads(capsys.readouterr().out)

    tampered = strict_load_json(clean_pred_path)
    tampered["predictions"][0]["ruler_score"] = 0.999
    tampered_path = tmp_path / "TAMPERED_PRED.json"
    tampered_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")

    reveals_path = tmp_path / "reveals.json"
    reveals_path.write_text(
        json.dumps(
            {
                "reveals": [
                    {"eval_id": "#1", "external_score": 0.56, "collapse_passed": True},
                    {"eval_id": "#4B", "external_score": 0.55, "collapse_passed": True},
                    {"eval_id": "#2", "external_score": 0.54, "collapse_passed": True},
                ]
            }
        ),
        encoding="utf-8",
    )
    rc_tamper = cli_main(["verify-reveal", "--prediction", str(tampered_path), "--reveals", str(reveals_path)])
    assert rc_tamper == 1
    assert "SHA256 mismatch" in json.loads(capsys.readouterr().out)["error"]


def test_verify_reveal_pass_fail_and_inconclusive() -> None:
    sealed = build_sealed_prediction(
        prediction_id="pred-verdict-test",
        task="enveda",
        lane="kaggle",
        from_ruler_id="v2",
        candidate_ruler_id="v3",
        external_anchor_count_n=3,
        candidate_rulers_tried_m=2,
        known_design_eval_ids=["T0", "#3", "#4A"],
        predictions=[
            {"eval_id": "#1", "ruler_score": 0.50, "predicted_rank": 1, "predicted_collapse_pass": True},
            {"eval_id": "#4B", "ruler_score": 0.49, "predicted_rank": 2, "predicted_collapse_pass": True},
            {"eval_id": "#2", "ruler_score": 0.48, "predicted_rank": 3, "predicted_collapse_pass": True},
        ],
    )

    # Pass
    r_pass = evaluate_reveal(
        sealed,
        [
            {"eval_id": "#1", "external_score": 0.56, "collapse_passed": True},
            {"eval_id": "#4B", "external_score": 0.55, "collapse_passed": True},
            {"eval_id": "#2", "external_score": 0.54, "collapse_passed": True},
        ],
    )
    assert r_pass["verdict"] == "pass_for_human_signoff"
    assert r_pass["kendall_tau"] == 1.0
    assert r_pass["pairwise"]["concordance_rate"] == 1.0
    assert r_pass["collapse"]["hit_rate"] == 1.0
    assert r_pass["requires_human_signoff"] is True
    assert r_pass["auto_activate"] is False

    # Fail (inverted ranking)
    r_fail_rank = evaluate_reveal(
        sealed,
        [
            {"eval_id": "#1", "external_score": 0.51, "collapse_passed": True},
            {"eval_id": "#4B", "external_score": 0.53, "collapse_passed": True},
            {"eval_id": "#2", "external_score": 0.56, "collapse_passed": True},
        ],
    )
    assert r_fail_rank["verdict"] == "fail_mismatch"
    assert r_fail_rank["kendall_tau"] == -1.0

    # Fail (collapse hit miss)
    r_fail_collapse = evaluate_reveal(
        sealed,
        [
            {"eval_id": "#1", "external_score": 0.56, "collapse_passed": False},
            {"eval_id": "#4B", "external_score": 0.55, "collapse_passed": True},
            {"eval_id": "#2", "external_score": 0.54, "collapse_passed": True},
        ],
    )
    assert r_fail_collapse["verdict"] == "fail_mismatch"

    # Inconclusive (only 1 reveal available)
    r_inconc = evaluate_reveal(
        sealed,
        [{"eval_id": "#1", "external_score": 0.56, "collapse_passed": True}],
    )
    assert r_inconc["verdict"] == "inconclusive"


def test_consume_alerts_idempotent_cooldown_no_infinite_retry_and_lock(tmp_path: Path) -> None:
    alerts_dir = tmp_path / "alerts"
    alerts_dir.mkdir()
    ws_root = tmp_path / "ws"
    stub_ok = _write_stub_agent(tmp_path / "stub_ok.py", GOOD_STUB_SCRIPT)
    stub_fail = _write_stub_agent(tmp_path / "stub_fail.py", "import sys; sys.stderr.write('boom'); sys.exit(3)\n")

    a1_path = alerts_dir / "alert_01.json"
    a2_path = alerts_dir / "alert_02.json"
    a1_path.write_text(
        json.dumps(_make_alert(alert_id="ra-1111111111111111", created_at="2026-12-09T09:00:00Z")),
        encoding="utf-8",
    )
    a2_path.write_text(
        json.dumps(_make_alert(alert_id="ra-2222222222222222", created_at="2026-12-09T09:05:00Z")),
        encoding="utf-8",
    )

    # First pass with max_runs=2, cooldown_sec=3600: a1 proposed, a2 skipped by cooldown!
    res1 = consume_alerts(
        alerts_dir=alerts_dir,
        workspace_root=ws_root,
        cooldown_sec=3600,
        max_runs=2,
        agent_cmd=stub_ok,
        now_epoch=1_700_000_000.0,
    )
    assert res1["processed"] == 1
    assert res1["proposed"] == 1
    assert res1["failed"] == 0
    assert len(res1["skipped_cooldown"]) == 1
    assert strict_load_json(a1_path)["status"] == "proposed"
    assert strict_load_json(a2_path)["status"] == "open"

    # Immediate re-run: a1 is skipped_non_open (idempotent), a2 still in cooldown.
    res2 = consume_alerts(
        alerts_dir=alerts_dir,
        workspace_root=ws_root,
        cooldown_sec=3600,
        max_runs=2,
        agent_cmd=stub_ok,
        now_epoch=1_700_000_100.0,
    )
    assert res2["processed"] == 0
    assert res2["skipped_non_open"] == 1
    assert len(res2["skipped_cooldown"]) == 1

    # After cooldown expires, run a2 with failing stub -> transitions to failed and NEVER retries!
    res3 = consume_alerts(
        alerts_dir=alerts_dir,
        workspace_root=ws_root,
        cooldown_sec=3600,
        max_runs=2,
        agent_cmd=stub_fail,
        now_epoch=1_700_004_000.0,
    )
    assert res3["processed"] == 1
    assert res3["failed"] == 1
    a2_after = strict_load_json(a2_path)
    assert a2_after["status"] == "failed"
    assert a2_after["error_type"] == "AgentExecutionError"

    # Re-run after cooldown: failed alert must NOT be retried infinitely.
    res4 = consume_alerts(
        alerts_dir=alerts_dir,
        workspace_root=ws_root,
        cooldown_sec=0,
        max_runs=5,
        agent_cmd=stub_ok,
        now_epoch=1_700_010_000.0,
    )
    assert res4["processed"] == 0
    assert res4["skipped_non_open"] == 2

    # Research alert is marked failed by Rule 0 without running the agent.
    a_res_path = alerts_dir / "alert_03_research.json"
    a_res_path.write_text(
        json.dumps(_make_alert(alert_id="ra-3333333333333333", lane="research", task="synth_task")),
        encoding="utf-8",
    )
    res5 = consume_alerts(
        alerts_dir=alerts_dir,
        workspace_root=ws_root,
        cooldown_sec=0,
        max_runs=1,
        agent_cmd=stub_ok,
    )
    assert res5["failed"] == 1
    assert strict_load_json(a_res_path)["error_type"] == "Rule0ViolationError"

    # Concurrent consumer lock check.
    lock_file = alerts_dir / ".e_agent_consume.lock"
    with lock_file.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with pytest.raises(ConcurrentConsumerError):
                consume_alerts(alerts_dir=alerts_dir, workspace_root=ws_root, agent_cmd=stub_ok)
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def test_consume_alerts_tamper_and_anchor_leak_and_literal_braces(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    alerts_dir = tmp_path / "alerts_edge"
    alerts_dir.mkdir()
    ws_root = tmp_path / "ws_edge"

    prot_lock = tmp_path / "JUDGE.json"
    prot_lock.write_text('{"judge": "v1"}\n', encoding="utf-8")

    # 1) Alert where agent tampers with --protect-lock -> CLI exit 2, alert failed, proposal invalidated, no retry.
    a_tamper = alerts_dir / "alert_tamper.json"
    a_tamper.write_text(json.dumps(_make_alert(alert_id="ra-4444444444444444")), encoding="utf-8")
    tamper_cmd = _write_stub_agent(
        tmp_path / "stub_tamper_alert.py",
        GOOD_STUB_SCRIPT + f'\nPath({str(prot_lock)!r}).write_text(\'{{"judge": "tampered"}}\\n\', encoding="utf-8")\n',
    )
    rc = cli_main(
        [
            "consume-alerts",
            "--alerts-dir",
            str(alerts_dir),
            "--workspace-root",
            str(ws_root),
            "--protect-lock",
            str(prot_lock),
            "--cooldown-sec",
            "0",
            "--agent-cmd",
            tamper_cmd,
        ]
    )
    assert rc == 2
    out = json.loads(capsys.readouterr().out)
    assert out["failed"] == 1
    assert out["results"][0]["error_type"] == "ProtectedLockTamperError"
    assert strict_load_json(a_tamper)["status"] == "failed"

    # 2) Alert where agent sneaks known alert anchor ("old-1") into predictions -> AnchorLeakageError.
    a_leak = alerts_dir / "alert_leak.json"
    a_leak.write_text(json.dumps(_make_alert(alert_id="ra-5555555555555555")), encoding="utf-8")
    leak_script = GOOD_STUB_SCRIPT.replace('"fresh-a"', '"old-1"').replace(
        'known_design_eval_ids=["old-1", "old-2", "old-3"]', "known_design_eval_ids=[]"
    )
    leak_cmd = _write_stub_agent(tmp_path / "stub_leak_alert.py", leak_script)
    res_leak = consume_alerts(
        alerts_dir=alerts_dir,
        workspace_root=ws_root,
        cooldown_sec=0,
        max_runs=1,
        agent_cmd=leak_cmd,
    )
    assert res_leak["failed"] == 1
    assert res_leak["results"][0]["error_type"] == "AnchorLeakageError"
    assert strict_load_json(a_leak)["status"] == "failed"

    # 3) --agent-cmd with literal braces does not fail placeholder substitution.
    brace_cmd = f'{sys.executable} -c "import sys; d = {{\'k\': 1}}; sys.exit(2)"'
    with pytest.raises(AgentExecutionError, match="exited with code 2"):
        run_e_agent_session(
            mode="init",
            lane="kaggle",
            task="brace_test",
            out_dir=tmp_path / "out_brace",
            agent_cmd=brace_cmd,
        )


# ---------------------------------------------------------------------------
# Real Read-Only Business Path End-to-End Drills (strictly isolated in tmp_path)
# ---------------------------------------------------------------------------

ENVEDA_GATE_C1_REPORT = Path("/mnt/zt/disk4/enveda-ruler-v3-20261209/gate_c/GATE_C1_6CAND_REPORT.json")
ENVEDA_VERIFY_3KNOWN = Path("/mnt/zt/disk4/enveda-ruler-v3-20261209/gate_c/VERIFY_6PT_DRYRUN_3KNOWN.json")
ENVEDA_FORMAL_LOCK = Path("/home/zengzhitao/.local/state/gen2-tasks/enveda-mqc-10p-v2/VALIDATION_LOCK.json")
DARVIN_WORD_PACK_DIR = Path("/mnt/disk1/zengzhitao/darvin-rsi/packs/word_docx")


@pytest.mark.skipif(
    not (ENVEDA_GATE_C1_REPORT.is_file() and ENVEDA_VERIFY_3KNOWN.is_file() and ENVEDA_FORMAL_LOCK.is_file()),
    reason="Real Enveda read-only artifacts not present on this host",
)
def test_real_drill_a_enveda_readonly_e2e(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Drill A: Real Enveda read-only alert -> seal #1/#2/#4B (0 overlap with T0/#3/#4A) -> verify-reveal -> lock untouched."""
    lock_sha_before = sha256_file(ENVEDA_FORMAL_LOCK)

    alerts_dir = tmp_path / "enveda_alerts"
    alerts_dir.mkdir()
    ws_root = tmp_path / "enveda_ws"

    alert = _make_alert(
        alert_id="ra-enveda2026120901",
        lane="kaggle",
        task="enveda",
        reason="local_vs_lb_divergence",
        evidence={
            "t0_promotion_path": str(ENVEDA_VERIFY_3KNOWN),
            "eval_receipts_paths": [str(ENVEDA_GATE_C1_REPORT)],
            "external_lb_anchors": [
                {"eval_id": "T0", "dev_score": 0.391569, "external_score": 0.529},
                {"eval_id": "#3", "dev_score": 0.465514, "external_score": 0.271},
                {"eval_id": "#4A", "dev_score": 0.458965, "external_score": 0.267},
            ],
            "candidate_artifacts_root": str(ENVEDA_GATE_C1_REPORT.parent),
        },
    )
    alert_path = alerts_dir / "enveda_divergence_alert.json"
    alert_path.write_text(json.dumps(alert, indent=2), encoding="utf-8")

    # Stub agent reads REAL Enveda GATE_C1_6CAND_REPORT.json & VERIFY_6PT_DRYRUN_3KNOWN.json read-only,
    # seals fresh pending candidates #1/#2/#4B (zero overlap with known T0/#3/#4A), never writes to source!
    enveda_stub_script = f"""
    import json
    import os
    from pathlib import Path
    from e_agent.contracts import VNEXT_PROPOSAL_SCHEMA, build_sealed_prediction, strict_load_json

    out_dir = Path(os.environ["E_AGENT_OUT_DIR"])
    verify_doc = strict_load_json(Path({str(ENVEDA_VERIFY_3KNOWN)!r}))
    gate_doc = strict_load_json(Path({str(ENVEDA_GATE_C1_REPORT)!r}))
    assert gate_doc["n_candidates"] == 6

    known_ids = [c["label"] for c in verify_doc["candidates"] if c["public_lb"] is not None]
    pending = [c for c in verify_doc["candidates"] if c["public_lb"] is None]
    assert set(known_ids) == {{"T0", "#3", "#4A"}}
    assert {{c["label"] for c in pending}} == {{"#1", "#2", "#4B"}}

    # Rank pending candidates by v3 composite (dev_np gated by gate_c1 PASS)
    pending_sorted = sorted(pending, key=lambda c: float(c["dev_np"]), reverse=True)
    preds = [
        {{
            "eval_id": c["label"],
            "ruler_score": round(float(c["dev_np"]), 6),
            "predicted_rank": rank,
            "predicted_collapse_pass": (c["gate_c1_status"] == "PASS"),
        }}
        for rank, c in enumerate(pending_sorted, start=1)
    ]

    (out_dir / "candidate").mkdir(parents=True, exist_ok=True)
    (out_dir / "candidate" / "enveda_v3_candidate_note.txt").write_text(
        "Read-only dry-run referencing score_dev_v3 + Gate C1.\\n", encoding="utf-8"
    )
    (out_dir / "FALSIFICATION_REPORT.md").write_text(
        "# Enveda v2 Falsification & v3 Pre-Reveal Proposal\\n"
        "- Known anchors (3): T0=0.529, #3=0.271, #4A=0.267\\n"
        "- Fresh sealed targets (3): #1, #4B, #2 (0 overlap with known anchors)\\n",
        encoding="utf-8",
    )

    sealed = build_sealed_prediction(
        prediction_id="pred-enveda-v3-3fresh",
        task="enveda",
        lane="kaggle",
        from_ruler_id="enveda-mqc-10p-v2-v2",
        candidate_ruler_id="enveda-ruler-v3-gate-c1",
        external_anchor_count_n=len(known_ids),
        candidate_rulers_tried_m=1,
        known_design_eval_ids=known_ids,
        predictions=preds,
    )
    pred_path = out_dir / "PRE_REVEAL_PREDICTION.json"
    pred_path.write_text(json.dumps(sealed, indent=2), encoding="utf-8")

    proposal = {{
        "schema_version": VNEXT_PROPOSAL_SCHEMA,
        "proposal_id": "prop-enveda-v3-dryrun",
        "lane": "kaggle",
        "task": "enveda",
        "from_ruler_id": "enveda-mqc-10p-v2-v2",
        "candidate_ruler_id": "enveda-ruler-v3-gate-c1",
        "candidate_dir": str(out_dir / "candidate"),
        "prediction_file": str(pred_path),
        "prediction_sha256": sealed["prediction_sha256"],
        "falsification_report_path": str(out_dir / "FALSIFICATION_REPORT.md"),
        "protected_locks_untouched": True,
        "requires_human_signoff": True,
        "auto_activate": False,
    }}
    (out_dir / "VNEXT_PROPOSAL.json").write_text(json.dumps(proposal, indent=2), encoding="utf-8")
    """
    stub_cmd = _write_stub_agent(tmp_path / "enveda_stub.py", enveda_stub_script)

    rc_consume = cli_main(
        [
            "consume-alerts",
            "--alerts-dir",
            str(alerts_dir),
            "--workspace-root",
            str(ws_root),
            "--protect-lock",
            str(ENVEDA_FORMAL_LOCK),
            "--cooldown-sec",
            "3600",
            "--max-runs",
            "1",
            "--agent-cmd",
            stub_cmd,
        ]
    )
    assert rc_consume == 0
    consume_out = json.loads(capsys.readouterr().out)
    assert consume_out["proposed"] == 1
    assert consume_out["failed"] == 0
    run_info = consume_out["results"][0]["run"]
    assert run_info["protected_locks_untouched"] is True

    pred_file = Path(run_info["prediction_file"])
    pred_doc = validate_prediction(strict_load_json(pred_file), verify_hash=True)
    assert set(pred_doc["known_design_eval_ids"]) == {"T0", "#3", "#4A"}
    assert {r["eval_id"] for r in pred_doc["predictions"]} == {"#1", "#2", "#4B"}
    assert set(pred_doc["known_design_eval_ids"]).isdisjoint({r["eval_id"] for r in pred_doc["predictions"]})

    # Simulate fresh external LB reveal for #1/#2/#4B and run verify-reveal.
    reveals_path = tmp_path / "enveda_sim_reveals.json"
    reveals_path.write_text(
        json.dumps(
            {
                "reveals": [
                    {"eval_id": "#1", "external_score": 0.561, "collapse_passed": True},
                    {"eval_id": "#4B", "external_score": 0.553, "collapse_passed": True},
                    {"eval_id": "#2", "external_score": 0.542, "collapse_passed": True},
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    verify_out_path = tmp_path / "enveda_verify_report.json"
    rc_verify = cli_main(
        [
            "verify-reveal",
            "--prediction",
            str(pred_file),
            "--reveals",
            str(reveals_path),
            "--out",
            str(verify_out_path),
        ]
    )
    assert rc_verify == 0
    verify_report = json.loads(capsys.readouterr().out)
    assert verify_report["verdict"] == "pass_for_human_signoff"
    assert verify_report["kendall_tau"] == 1.0
    assert verify_report["collapse"]["hit_rate"] == 1.0
    assert verify_report["requires_human_signoff"] is True
    assert verify_report["auto_activate"] is False

    # Prove real Enveda VALIDATION_LOCK.json SHA256 has ZERO change!
    assert sha256_file(ENVEDA_FORMAL_LOCK) == lock_sha_before


@pytest.mark.skipif(
    not DARVIN_WORD_PACK_DIR.is_dir(),
    reason="Real Darvin word_docx pack directory not present on this host",
)
def test_real_drill_b_darvin_word_readonly_init(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Drill B: Real Darvin word_docx read-only init dry-run -> proves source directory zero changes."""
    pre_snap = snapshot_protected_paths([DARVIN_WORD_PACK_DIR])

    word_stub_script = f"""
    import json
    import os
    from pathlib import Path
    from e_agent.contracts import VNEXT_PROPOSAL_SCHEMA, build_sealed_prediction

    out_dir = Path(os.environ["E_AGENT_OUT_DIR"])
    pack_dir = Path({str(DARVIN_WORD_PACK_DIR)!r})
    pack_yaml = (pack_dir / "pack.yaml").read_text(encoding="utf-8")
    assert "word_docx" in pack_yaml

    (out_dir / "candidate").mkdir(parents=True, exist_ok=True)
    (out_dir / "candidate" / "word_docx_v1_ruler.py").write_text(
        "# Draft v1.0 ruler candidate for word_docx (dry-run)\\n", encoding="utf-8"
    )
    (out_dir / "FALSIFICATION_REPORT.md").write_text(
        "# Darvin word_docx v1.0 Ruler Audit\\n"
        "- Inspected pack.yaml, CONTRACT.md, eval_adapter.py read-only.\\n"
        "- Verified zero source directory writes.\\n",
        encoding="utf-8",
    )

    sealed = build_sealed_prediction(
        prediction_id="pred-word-docx-v1-dryrun",
        task="word_docx",
        lane="darvin",
        from_ruler_id="none",
        candidate_ruler_id="word-docx-ruler-v1",
        external_anchor_count_n=0,
        candidate_rulers_tried_m=1,
        known_design_eval_ids=[],
        predictions=[
            {{"eval_id": "word-cand-a", "ruler_score": 0.85, "predicted_rank": 1, "predicted_collapse_pass": True}},
            {{"eval_id": "word-cand-b", "ruler_score": 0.40, "predicted_rank": 2, "predicted_collapse_pass": False}},
        ],
    )
    pred_path = out_dir / "PRE_REVEAL_PREDICTION.json"
    pred_path.write_text(json.dumps(sealed, indent=2), encoding="utf-8")

    proposal = {{
        "schema_version": VNEXT_PROPOSAL_SCHEMA,
        "proposal_id": "prop-word-docx-v1",
        "lane": "darvin",
        "task": "word_docx",
        "from_ruler_id": "none",
        "candidate_ruler_id": "word-docx-ruler-v1",
        "candidate_dir": str(out_dir / "candidate"),
        "prediction_file": str(pred_path),
        "prediction_sha256": sealed["prediction_sha256"],
        "falsification_report_path": str(out_dir / "FALSIFICATION_REPORT.md"),
        "protected_locks_untouched": True,
        "requires_human_signoff": True,
        "auto_activate": False,
    }}
    (out_dir / "VNEXT_PROPOSAL.json").write_text(json.dumps(proposal, indent=2), encoding="utf-8")
    """
    stub_cmd = _write_stub_agent(tmp_path / "word_stub.py", word_stub_script)
    out_dir = tmp_path / "darvin_word_init_out"

    rc = cli_main(
        [
            "init",
            "--lane",
            "darvin",
            "--task",
            "word_docx",
            "--read-only-path",
            str(DARVIN_WORD_PACK_DIR),
            "--protect-lock",
            str(DARVIN_WORD_PACK_DIR),
            "--out-dir",
            str(out_dir),
            "--timeout-sec",
            "30",
            "--agent-cmd",
            stub_cmd,
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "init"
    assert out["lane"] == "darvin"
    assert out["task"] == "word_docx"
    assert out["protected_locks_untouched"] is True
    assert out["requires_human_signoff"] is True
    assert out["auto_activate"] is False

    post_check = verify_protected_paths(pre_snap)
    assert post_check.untouched is True
    assert post_check.modified == ()
    assert post_check.added == ()
    assert post_check.deleted == ()
