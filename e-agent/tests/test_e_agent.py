"""Deterministic unit tests, 12-item Codex review regressions, Step 1 interop, and real Enveda/Darvin drills."""

from __future__ import annotations

import fcntl
import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import textwrap
import time

import pytest

from e_agent.cli import main as cli_main
from e_agent.contracts import (
    RULER_ALERT_EVIDENCE_KEYS,
    RULER_ALERT_KEYS,
    RULER_ALERT_SCHEMA,
    VALID_ALERT_REASONS,
    VALID_ALERT_STATUSES,
    ContractError,
    build_sealed_prediction,
    evaluate_reveal,
    parse_reveals_payload,
    sha256_file,
    strict_load_json,
    validate_prediction,
)
from e_agent.guard import (
    IsolationViolationError,
    ProtectedLockTamperError,
    Rule0ViolationError,
    enforce_lane_policy,
)
from e_agent.runner import (
    BUDGET_ENFORCED_MODE,
    COST_TRACKING_RECEIPT_USD,
    COST_TRACKING_SUBSCRIPTION_UNMETERED,
    DEFAULT_AGENT_CMD,
    AgentExecutionError,
    BudgetExceededError,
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
e_run_id = os.environ["E_AGENT_RUN_ID"]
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
    "e_run_id": e_run_id,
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
    ruler_sha256: str | None = "a" * 64,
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
        "ruler_sha256": ruler_sha256,
        "reason": reason,
        "status": status,
        "summary": "Local dev increased while external LB collapsed.",
        "evidence": evidence
        if evidence is not None
        else {
            "t0_promotion_path": None,
            "eval_receipts_paths": [],
            "external_lb_anchors": [
                {"eval_id": "old-1", "dev_score": 0.39, "external_score": 0.529},
                {"eval_id": "old-2", "dev_score": 0.46, "external_score": 0.271},
                {"eval_id": "old-3", "dev_score": 0.45, "external_score": 0.267},
            ],
            "candidate_artifacts_root": None,
        },
    }


def test_default_codex_skip_git_check_and_rejects_agy() -> None:
    assert default_skill_path().is_file()

    # Default codex exec includes --skip-git-repo-check, --sandbox workspace-write, and --output-last-message
    assert DEFAULT_AGENT_CMD[0] == "codex"
    assert "--skip-git-repo-check" in DEFAULT_AGENT_CMD
    assert "--sandbox" in DEFAULT_AGENT_CMD and "workspace-write" in DEFAULT_AGENT_CMD
    assert "--output-last-message" in DEFAULT_AGENT_CMD
    assert resolve_agent_cmd(None) == DEFAULT_AGENT_CMD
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
    assert payload["budget_enforced_mode"] == BUDGET_ENFORCED_MODE
    assert payload["requires_human_signoff"] is True
    assert payload["auto_activate"] is False
    assert (out_dir / "E_PROMPT.md").is_file()
    assert (out_dir / "VNEXT_PROPOSAL.json").is_file()
    assert (out_dir / "E_RUN_RECEIPT.json").is_file()
    assert sha256_file(lock_file) == lock_sha_before


def test_nonempty_outdir_and_unbound_proposal_rejected(tmp_path: Path) -> None:
    """Item [6]: Reject reusing non-empty --out-dir and reject VNEXT_PROPOSAL.json not bound to e_run_id."""
    stub_cmd = _write_stub_agent(tmp_path / "stub_ok.py", GOOD_STUB_SCRIPT)
    stale_dir = tmp_path / "stale_out"
    stale_dir.mkdir()
    (stale_dir / "VNEXT_PROPOSAL.json").write_text('{"stale": true}\n', encoding="utf-8")

    with pytest.raises(IsolationViolationError, match="empty or nonexistent"):
        run_e_agent_session(
            mode="init",
            lane="kaggle",
            task="demo",
            out_dir=stale_dir,
            agent_cmd=stub_cmd,
        )

    # Agent writing mismatched e_run_id must fail closed.
    bad_run_id_script = GOOD_STUB_SCRIPT.replace('"e_run_id": e_run_id', '"e_run_id": "stale-old-run-id"')
    bad_cmd = _write_stub_agent(tmp_path / "stub_stale_run_id.py", bad_run_id_script)
    with pytest.raises(ContractError, match="e_run_id mismatch"):
        run_e_agent_session(
            mode="init",
            lane="kaggle",
            task="demo",
            out_dir=tmp_path / "fresh_out_unbound",
            agent_cmd=bad_cmd,
        )


def test_protected_lock_tamper_file_and_dir_fail_closed(tmp_path: Path) -> None:
    lock_file = tmp_path / "VALIDATION_LOCK.json"
    lock_file.write_text('{"version": "v2"}\n', encoding="utf-8")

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
    assert not (out_dir / "VNEXT_PROPOSAL.json").exists()
    invalidated = strict_load_json(out_dir / "VNEXT_PROPOSAL.INVALIDATED.json")
    assert invalidated["protected_locks_untouched"] is False
    assert invalidated["auto_activate"] is False
    assert (out_dir / "TAMPER_VIOLATION.json").is_file()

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


def test_isolation_overlap_and_auto_activate_rejected(tmp_path: Path) -> None:
    prot_dir = tmp_path / "protected"
    prot_dir.mkdir()
    stub_cmd = _write_stub_agent(tmp_path / "stub_ok.py", GOOD_STUB_SCRIPT)

    with pytest.raises(IsolationViolationError):
        run_e_agent_session(
            mode="init",
            lane="kaggle",
            task="t",
            out_dir=prot_dir / "sub",
            protect_locks=[prot_dir],
            agent_cmd=stub_cmd,
        )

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


def test_budget_exceeded_post_run_cost_check(tmp_path: Path) -> None:
    """Item [12]: Backend cost receipt > max_budget_usd fails closed as budget_exceeded and invalidates proposal."""
    over_budget_script = (
        GOOD_STUB_SCRIPT
        + '\n(out_dir / "AGENT_COST_RECEIPT.json").write_text(json.dumps({"total_cost_usd": 14.50}), encoding="utf-8")\n'
    )
    over_cmd = _write_stub_agent(tmp_path / "stub_over_budget.py", over_budget_script)
    out_over = tmp_path / "out_over_budget"

    with pytest.raises(BudgetExceededError, match="exceeded budget cap"):
        run_e_agent_session(
            mode="init",
            lane="kaggle",
            task="cost_test",
            out_dir=out_over,
            max_budget_usd=10.0,
            agent_cmd=over_cmd,
        )
    assert not (out_over / "VNEXT_PROPOSAL.json").exists()
    receipt = strict_load_json(out_over / "E_RUN_RECEIPT.json")
    assert receipt["status"] == "budget_exceeded"
    assert receipt["budget_enforced_mode"] == BUDGET_ENFORCED_MODE
    assert receipt["observed_cost_usd"] == 14.5

    # Under-budget receipt succeeds and records observed_cost_usd + budget_enforced_mode.
    ok_budget_script = (
        GOOD_STUB_SCRIPT
        + '\n(out_dir / "AGENT_COST_RECEIPT.json").write_text(json.dumps({"total_cost_usd": 3.25}), encoding="utf-8")\n'
    )
    ok_cmd = _write_stub_agent(tmp_path / "stub_ok_budget.py", ok_budget_script)
    res_ok = run_e_agent_session(
        mode="init",
        lane="kaggle",
        task="cost_test",
        out_dir=tmp_path / "out_ok_budget",
        max_budget_usd=10.0,
        agent_cmd=ok_cmd,
    )
    assert res_ok.observed_cost_usd == 3.25
    assert res_ok.cost_tracking_mode == COST_TRACKING_RECEIPT_USD
    assert res_ok.budget_enforced_mode == BUDGET_ENFORCED_MODE
    ok_receipt = strict_load_json(tmp_path / "out_ok_budget" / "E_RUN_RECEIPT.json")
    assert ok_receipt["cost_tracking_mode"] == COST_TRACKING_RECEIPT_USD


def test_rule0_research_lane_on_init_verify_and_tightened_live_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Item [11]: Rule 0 fail-closed across init, seal-prediction, verify-reveal, plus tightened live root markers."""
    stub_cmd = _write_stub_agent(tmp_path / "stub_ok.py", GOOD_STUB_SCRIPT)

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
    assert json.loads(capsys.readouterr().out)["error_type"] == "Rule0ViolationError"
    assert not (tmp_path / "out_res").exists()

    # Tightened live production path blocking for explicit research opt-in.
    for live_path in (
        "/mnt/zt/disk4/enveda-ruler-v3-20261209/gate_c",
        "/mnt/zt/disk4/darvin-rsi/run1",
        "/mnt/disk1/zengzhitao/rsi-lab/e-agent",
        "/mnt/disk1/zengzhitao/darvin-rsi/packs/word_docx",
    ):
        with pytest.raises(Rule0ViolationError, match="live production path"):
            enforce_lane_policy(
                "research",
                mounted_paths=[live_path],
                allow_isolated_research_arm=True,
                research_arm_declaration="pure-research-ablation-01",
            )

    # verify-reveal MUST also enforce Rule 0 on lane=="research" by default!
    res_pred = build_sealed_prediction(
        prediction_id="pred-res-01",
        task="toy_exp",
        lane="research",
        from_ruler_id="v0",
        candidate_ruler_id="v1",
        external_anchor_count_n=0,
        candidate_rulers_tried_m=1,
        known_design_eval_ids=[],
        predictions=[
            {"eval_id": "s1", "ruler_score": 0.9, "predicted_rank": 1, "predicted_collapse_pass": True},
            {"eval_id": "s2", "ruler_score": 0.2, "predicted_rank": 2, "predicted_collapse_pass": False},
        ],
    )
    res_pred_path = tmp_path / "res_pred.json"
    res_pred_path.write_text(json.dumps(res_pred, indent=2), encoding="utf-8")
    res_rev_path = tmp_path / "res_rev.json"
    res_rev_path.write_text(
        json.dumps(
            [
                {"eval_id": "s1", "external_score": 0.95, "collapse_passed": True},
                {"eval_id": "s2", "external_score": 0.10, "collapse_passed": False},
            ]
        ),
        encoding="utf-8",
    )
    rc_v = cli_main(["verify-reveal", "--prediction", str(res_pred_path), "--reveals", str(res_rev_path)])
    assert rc_v == 1
    assert json.loads(capsys.readouterr().out)["error_type"] == "Rule0ViolationError"

    # Explicit isolated research arm with only /tmp paths passes verify-reveal.
    rc_v_ok = cli_main(
        [
            "verify-reveal",
            "--prediction",
            str(res_pred_path),
            "--reveals",
            str(res_rev_path),
            "--allow-isolated-research-arm",
            "--research-arm-declaration",
            "pure-synth-01",
        ]
    )
    assert rc_v_ok == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "pass_for_human_signoff"


def test_pre_reveal_items_7_8_9_10(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Items [7], [8], [9], [10]: seen-anchor count check, overfit override, write-once/expected-sha256, predicted_rank, collapse/minimize."""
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

    # [7a] Declared --n-anchors=3 with only 2 seen anchor IDs MUST be rejected!
    rc_n_mismatch = cli_main(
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
            str(preds_file),
            "--known-anchor-id",
            "T0",
            "--known-anchor-id",
            "#3",
            "--out",
            str(tmp_path / "n_mismatch.json"),
        ]
    )
    assert rc_n_mismatch == 1
    assert "does not match deduplicated design_seen_eval_ids" in json.loads(capsys.readouterr().out)["error"]

    # [7b] N=3 < 15, M=4 > 3 blocked by default on seal-prediction.
    rc_blk = cli_main(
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
            "--design-seen-eval-ids",
            str(known_file),
            "--out",
            str(tmp_path / "blocked.json"),
        ]
    )
    assert rc_blk == 1
    blk = json.loads(capsys.readouterr().out)
    assert blk["error_type"] == "OverfitGuardError" and blk["overfit_risk_flag"] is True

    # [7c] Acknowledged overfit prediction STILL cannot silently pass verify-reveal without --human-override-overfit!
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
            "--design-seen-eval-ids",
            str(known_file),
            "--acknowledge-overfit-risk",
            "--out",
            str(flagged_path),
        ]
    )
    assert rc_ack == 0
    flagged_meta = json.loads(capsys.readouterr().out)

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
    rc_v_overfit = cli_main(["verify-reveal", "--prediction", str(flagged_path), "--reveals", str(reveals_path)])
    assert rc_v_overfit == 0
    v_overfit = json.loads(capsys.readouterr().out)
    assert v_overfit["verdict"] == "blocked_overfit_risk_requires_human_override"
    assert v_overfit["overfit_risk_flag"] is True
    assert v_overfit["human_override_overfit"] is False

    # With explicit --human-override-overfit + --expected-sha256 -> passes for human sign-off!
    rc_v_override = cli_main(
        [
            "verify-reveal",
            "--prediction",
            str(flagged_path),
            "--expected-sha256",
            flagged_meta["prediction_sha256"],
            "--reveals",
            str(reveals_path),
            "--human-override-overfit",
        ]
    )
    assert rc_v_override == 0
    v_override = json.loads(capsys.readouterr().out)
    assert v_override["verdict"] == "pass_for_human_signoff"
    assert v_override["human_override_overfit"] is True
    assert v_override["expected_sha256_verified"] is True

    # [8a] Write-once: refusing to overwrite existing sealed prediction file!
    rc_overwrite = cli_main(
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
            str(preds_file),
            "--design-seen-eval-ids",
            str(known_file),
            "--out",
            str(flagged_path),
        ]
    )
    assert rc_overwrite == 1
    assert json.loads(capsys.readouterr().out)["error_type"] == "FileExistsError"

    # [8b] Wrong --expected-sha256 rejected fail-closed (prevents post-reveal re-sealing)!
    rc_bad_sha = cli_main(
        [
            "verify-reveal",
            "--prediction",
            str(flagged_path),
            "--expected-sha256",
            "0" * 64,
            "--reveals",
            str(reveals_path),
        ]
    )
    assert rc_bad_sha == 1
    assert "does not match --expected-sha256" in json.loads(capsys.readouterr().out)["error"]

    # [7d] Hand-forged overfit_risk_flag=False when N=3, M=4 rejected by validate_prediction!
    forged = strict_load_json(flagged_path)
    forged["overfit_risk_flag"] = False
    with pytest.raises(ContractError, match="contradicts deterministic rule"):
        validate_prediction(forged, verify_hash=False)

    # [9a] Contradictory predicted_rank vs ruler_score rejected at seal time!
    bad_rank_preds = tmp_path / "bad_rank_preds.json"
    bad_rank_preds.write_text(
        json.dumps(
            [
                {"eval_id": "#1", "ruler_score": 0.40, "predicted_rank": 1, "predicted_collapse_pass": True},
                {"eval_id": "#2", "ruler_score": 0.90, "predicted_rank": 2, "predicted_collapse_pass": True},
            ]
        ),
        encoding="utf-8",
    )
    rc_bad_rank = cli_main(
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
            str(bad_rank_preds),
            "--design-seen-eval-ids",
            str(known_file),
            "--out",
            str(tmp_path / "bad_rank_out.json"),
        ]
    )
    assert rc_bad_rank == 1
    assert "contradicts" in json.loads(capsys.readouterr().out)["error"]

    # [9b] Ranking uses sealed predicted_rank directly (identical ruler_scores broken by predicted_rank -> tau=1.0, not tied!).
    rank_broken_pred = build_sealed_prediction(
        prediction_id="pred-rank-signal",
        task="enveda",
        lane="kaggle",
        from_ruler_id="v2",
        candidate_ruler_id="v3",
        external_anchor_count_n=0,
        candidate_rulers_tried_m=1,
        known_design_eval_ids=[],
        predictions=[
            {"eval_id": "a", "ruler_score": 0.90, "predicted_rank": 1, "predicted_collapse_pass": True},
            {"eval_id": "b", "ruler_score": 0.90, "predicted_rank": 2, "predicted_collapse_pass": True},
            {"eval_id": "c", "ruler_score": 0.50, "predicted_rank": 3, "predicted_collapse_pass": False},
        ],
    )
    r_rank = evaluate_reveal(
        rank_broken_pred,
        [
            {"eval_id": "a", "external_score": 0.85, "collapse_passed": True},
            {"eval_id": "b", "external_score": 0.80, "collapse_passed": True},
            {"eval_id": "c", "external_score": 0.20, "collapse_passed": False},
        ],
    )
    assert r_rank["ranking_signal"] == "predicted_rank"
    assert r_rank["pairwise"]["tied_pred"] == 0
    assert r_rank["pairwise"]["concordant"] == 3
    assert r_rank["kendall_tau"] == 1.0
    assert r_rank["verdict"] == "pass_for_human_signoff"

    # [10a] Even with perfect ranking (tau=1.0), checked == 0 MUST NOT report collapse passed!
    r_no_collapse = evaluate_reveal(
        rank_broken_pred,
        [
            {"eval_id": "a", "external_score": 0.85, "collapse_passed": None},
            {"eval_id": "b", "external_score": 0.80, "collapse_passed": None},
            {"eval_id": "c", "external_score": 0.20, "collapse_passed": None},
        ],
    )
    assert r_no_collapse["kendall_tau"] == 1.0
    assert r_no_collapse["collapse"]["checked"] == 0
    assert r_no_collapse["collapse"]["hit_rate"] is None
    assert r_no_collapse["collapse_check_skipped"] is True
    assert r_no_collapse["verdict"] == "inconclusive"

    # [10b] minimize direction: lower score is rank 1 AND score <= threshold means collapse_passed=True!
    min_pred = build_sealed_prediction(
        prediction_id="pred-minimize-rmse",
        task="rmse_task",
        lane="kaggle",
        from_ruler_id="v1",
        candidate_ruler_id="v2",
        direction="minimize",
        external_anchor_count_n=0,
        candidate_rulers_tried_m=1,
        known_design_eval_ids=[],
        predictions=[
            {"eval_id": "m1", "ruler_score": 0.12, "predicted_rank": 1, "predicted_collapse_pass": True},
            {"eval_id": "m2", "ruler_score": 0.35, "predicted_rank": 2, "predicted_collapse_pass": True},
            {"eval_id": "m3", "ruler_score": 1.80, "predicted_rank": 3, "predicted_collapse_pass": False},
        ],
    )
    min_reveals = parse_reveals_payload(
        [
            {"eval_id": "m1", "external_score": 0.15},
            {"eval_id": "m2", "external_score": 0.40},
            {"eval_id": "m3", "external_score": 2.10},
        ],
        collapse_threshold=0.50,
        direction="minimize",
    )
    assert [r["collapse_passed"] for r in min_reveals] == [True, True, False]
    r_min = evaluate_reveal(min_pred, min_reveals)
    assert r_min["direction"] == "minimize"
    assert r_min["verdict"] == "pass_for_human_signoff"
    assert r_min["kendall_tau"] == 1.0
    assert r_min["collapse"]["hit_rate"] == 1.0


def test_consume_alerts_sidecar_state_oserror_recovery_cooldown_and_lock(tmp_path: Path) -> None:
    """Items [1], [2], [4]: ruler_sha256=null, zero unknown keys in ruler_alert.json, OSError recovery, cooldown, lock."""
    alerts_dir = tmp_path / "alerts"
    alerts_dir.mkdir()
    ws_root = tmp_path / "ws"
    stub_ok = _write_stub_agent(tmp_path / "stub_ok.py", GOOD_STUB_SCRIPT)

    # Alert 1 has ruler_sha256=None (Item [1])
    a1_path = alerts_dir / "alert_01.json"
    a1_path.write_text(
        json.dumps(_make_alert(alert_id="ra-1111111111111111", ruler_sha256=None, created_at="2026-12-09T09:00:00Z")),
        encoding="utf-8",
    )
    a2_path = alerts_dir / "alert_02.json"
    a2_path.write_text(
        json.dumps(_make_alert(alert_id="ra-2222222222222222", created_at="2026-12-09T09:05:00Z")),
        encoding="utf-8",
    )

    # First pass: a1 proposed, a2 skipped by cooldown.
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
    assert len(res1["skipped_cooldown"]) == 1

    # Shared ruler_alert.json MUST have exact 12 keys and status=="proposed" (Item [2]).
    a1_after = strict_load_json(a1_path)
    assert set(a1_after.keys()) == RULER_ALERT_KEYS
    assert a1_after["status"] == "proposed"
    assert a1_after["ruler_sha256"] is None
    sidecar_1 = strict_load_json(ws_root / "_consumer_state" / "ra-1111111111111111.json")
    assert sidecar_1["status"] == "proposed"
    assert sidecar_1["proposal_path"]

    # Item [4]: non-executable script (missing +x) triggers PermissionError -> caught cleanly into sidecar!
    non_exec = tmp_path / "runner_no_exec.sh"
    non_exec.write_text(f"#!/usr/bin/env bash\nexec {stub_ok}\n", encoding="utf-8")
    non_exec.chmod(0o644)  # explicitly missing +x

    res_perm = consume_alerts(
        alerts_dir=alerts_dir,
        workspace_root=ws_root,
        cooldown_sec=3600,
        max_runs=2,
        agent_cmd=str(non_exec),
        now_epoch=1_700_004_000.0,
    )
    assert res_perm["processed"] == 1
    assert res_perm["failed"] == 1
    assert res_perm["results"][0]["error_type"] == "AgentExecutionError"
    assert res_perm["results"][0]["retryable"] is True
    # Shared alert file stays untouched & schema-valid (status="open", exact 12 keys)!
    a2_after_fail = strict_load_json(a2_path)
    assert set(a2_after_fail.keys()) == RULER_ALERT_KEYS
    assert a2_after_fail["status"] == "open"
    sidecar_2 = strict_load_json(ws_root / "_consumer_state" / "ra-2222222222222222.json")
    assert sidecar_2["status"] == "failed" and sidecar_2["retryable"] is True

    # Without --retry-failed, failed alert is NOT retried infinitely!
    res_no_loop = consume_alerts(
        alerts_dir=alerts_dir,
        workspace_root=ws_root,
        cooldown_sec=0,
        max_runs=5,
        agent_cmd=stub_ok,
        now_epoch=1_700_008_000.0,
    )
    assert res_no_loop["processed"] == 0
    assert len(res_no_loop["skipped_failed"]) == 1

    # Fix +x permission and retry explicitly after cooldown -> recovers cleanly to proposed!
    non_exec.chmod(non_exec.stat().st_mode | stat.S_IXUSR)
    res_recover = consume_alerts(
        alerts_dir=alerts_dir,
        workspace_root=ws_root,
        cooldown_sec=3600,
        max_runs=2,
        agent_cmd=str(non_exec),
        retry_failed=True,
        now_epoch=1_700_008_000.0,
    )
    assert res_recover["processed"] == 1
    assert res_recover["proposed"] == 1
    assert strict_load_json(a2_path)["status"] == "proposed"
    assert strict_load_json(ws_root / "_consumer_state" / "ra-2222222222222222.json")["attempts"] == 2

    # Research alert is permanently non-retryable in sidecar; shared alert remains untouched.
    a_res_path = alerts_dir / "alert_03_research.json"
    a_res_path.write_text(
        json.dumps(_make_alert(alert_id="ra-3333333333333333", lane="research", task="synth_task")),
        encoding="utf-8",
    )
    res_r0 = consume_alerts(
        alerts_dir=alerts_dir,
        workspace_root=ws_root,
        cooldown_sec=0,
        max_runs=1,
        agent_cmd=stub_ok,
    )
    assert res_r0["failed"] == 1
    assert res_r0["results"][0]["error_type"] == "Rule0ViolationError"
    assert res_r0["results"][0]["retryable"] is False
    assert set(strict_load_json(a_res_path).keys()) == RULER_ALERT_KEYS

    # Even with retry_failed=True, non-retryable Rule 0 alert is NEVER retried.
    res_r0_again = consume_alerts(
        alerts_dir=alerts_dir,
        workspace_root=ws_root,
        cooldown_sec=0,
        max_runs=5,
        agent_cmd=stub_ok,
        retry_failed=True,
    )
    assert res_r0_again["processed"] == 0
    assert len(res_r0_again["skipped_failed"]) == 1

    # Concurrent consumer lock check.
    lock_file = alerts_dir / ".e_agent_consume.lock"
    with lock_file.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with pytest.raises(ConcurrentConsumerError):
                consume_alerts(alerts_dir=alerts_dir, workspace_root=ws_root, agent_cmd=stub_ok)
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


# ---------------------------------------------------------------------------
# Cross-Step-1 Real Schema Interop Test (strictly read-only import)
# ---------------------------------------------------------------------------

_CANDIDATE_STEP1_SCHEMAS = (
    Path(__file__).resolve().parent.parent.parent / "trajectory-ops" / "trajectory_ops" / "schemas.py",
    Path("/mnt/disk1/zengzhitao/rsi-lab/trajectory-ops/trajectory_ops/schemas.py"),
    Path("/tmp/trajectory-ops-item193-step1/trajectory_ops/schemas.py"),
)
STEP1_SCHEMAS_PATH = next((p for p in _CANDIDATE_STEP1_SCHEMAS if p.is_file()), _CANDIDATE_STEP1_SCHEMAS[0])


@pytest.mark.skipif(
    not STEP1_SCHEMAS_PATH.is_file(),
    reason="trajectory_ops/schemas.py not present on this host",
)
def test_cross_step1_ruler_alert_schema_v1_interop(tmp_path: Path) -> None:
    """Verify ruler_alert.json passes Step 1 RULER_ALERT_SCHEMA_V1 (additionalProperties=False) before & after consume-alerts."""
    step1_root = str(STEP1_SCHEMAS_PATH.parent.parent)
    sys.path.insert(0, step1_root)
    try:
        spec = importlib.util.spec_from_file_location("trajectory_ops.schemas", STEP1_SCHEMAS_PATH)
        assert spec is not None and spec.loader is not None
        import trajectory_ops.schemas as step1_schemas  # type: ignore[import-not-found]
    finally:
        if step1_root in sys.path:
            sys.path.remove(step1_root)

    # Mechanical cross-contract parity check (independent copies in each repo, zero cross-repo prod import)
    s1_schema = step1_schemas.RULER_ALERT_SCHEMA_V1
    assert RULER_ALERT_SCHEMA == step1_schemas.RULER_ALERT_SCHEMA_VERSION
    assert RULER_ALERT_KEYS == frozenset(s1_schema["required"]) == frozenset(s1_schema["properties"].keys())
    s1_ev = s1_schema["properties"]["evidence"]
    assert RULER_ALERT_EVIDENCE_KEYS == frozenset(s1_ev["required"]) == frozenset(s1_ev["properties"].keys())
    assert VALID_ALERT_REASONS == step1_schemas.RULER_ALERT_REASON_ENUM
    assert VALID_ALERT_STATUSES == step1_schemas.RULER_ALERT_STATUS_ENUM

    alerts_dir = tmp_path / "step1_alerts"
    alerts_dir.mkdir()
    ws_root = tmp_path / "step1_ws"
    stub_ok = _write_stub_agent(tmp_path / "stub_ok.py", GOOD_STUB_SCRIPT)
    stub_fail = _write_stub_agent(tmp_path / "stub_fail.py", "import sys; sys.exit(4)\n")

    # Case 1: ruler_sha256 = None -> consumed to proposed
    a_null = _make_alert(
        alert_id="ra-a1b2c3d4e5f60001",
        lane="kaggle",
        task="enveda",
        ruler_sha256=None,
    )
    assert step1_schemas.validate_against_closed_schema(a_null, step1_schemas.RULER_ALERT_SCHEMA_V1) == []
    a_null_path = alerts_dir / "alert_null_sha.json"
    a_null_path.write_text(json.dumps(a_null, indent=2), encoding="utf-8")

    res_ok = consume_alerts(
        alerts_dir=alerts_dir,
        workspace_root=ws_root,
        cooldown_sec=0,
        max_runs=1,
        agent_cmd=stub_ok,
    )
    assert res_ok["processed"] == 1 and res_ok["proposed"] == 1
    a_null_after = strict_load_json(a_null_path)
    assert a_null_after["status"] == "proposed"
    assert step1_schemas.validate_against_closed_schema(a_null_after, step1_schemas.RULER_ALERT_SCHEMA_V1) == []

    # Case 2: failed run -> shared alert STILL 100% valid against Step 1 RULER_ALERT_SCHEMA_V1!
    a_fail = _make_alert(
        alert_id="ra-a1b2c3d4e5f60002",
        lane="darvin",
        task="word_docx",
        ruler_sha256="b" * 64,
    )
    assert step1_schemas.validate_against_closed_schema(a_fail, step1_schemas.RULER_ALERT_SCHEMA_V1) == []
    a_fail_path = alerts_dir / "alert_fail.json"
    a_fail_path.write_text(json.dumps(a_fail, indent=2), encoding="utf-8")

    res_fail = consume_alerts(
        alerts_dir=alerts_dir,
        workspace_root=ws_root,
        cooldown_sec=0,
        max_runs=1,
        agent_cmd=stub_fail,
    )
    assert res_fail["processed"] == 1 and res_fail["failed"] == 1
    a_fail_after = strict_load_json(a_fail_path)
    assert a_fail_after["status"] == "open"
    assert step1_schemas.validate_against_closed_schema(a_fail_after, step1_schemas.RULER_ALERT_SCHEMA_V1) == []


# ---------------------------------------------------------------------------
# Item #204 Usability Fixes Unit Tests (4 Empirically Reproduced Shortcomings)
# ---------------------------------------------------------------------------


def test_item204_1_cli_module_entrypoint_matches_package_entrypoint() -> None:
    """Fix 1: `python3 -m e_agent.cli --help` behaves identically to `python3 -m e_agent --help`."""
    pkg_root = str(Path(__file__).resolve().parent.parent)
    env = os.environ.copy()
    env["PYTHONPATH"] = pkg_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    res_pkg = subprocess.run(
        [sys.executable, "-m", "e_agent", "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    res_cli = subprocess.run(
        [sys.executable, "-m", "e_agent.cli", "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res_pkg.returncode == 0
    assert res_cli.returncode == 0
    assert res_cli.stdout == res_pkg.stdout
    assert "e-agent" in res_cli.stdout
    for subcmd in ("init", "bootstrap", "seal-lock-draft", "consume-alerts", "seal-prediction", "verify-reveal"):
        assert subcmd in res_cli.stdout


def test_item204_2_timeout_recovery_valid_deliverables_vs_fail_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fix 2: Honest timeout recovery when valid deliverables exist before timeout; fail-closed on bad hash or tamper."""
    lock_file = tmp_path / "VALIDATION_LOCK.json"
    lock_file.write_text('{"version": "v2"}\n', encoding="utf-8")
    lock_sha_before = sha256_file(lock_file)

    alerts_dir = tmp_path / "alerts"
    alerts_dir.mkdir()
    ws_root = tmp_path / "ws"
    alert_path = alerts_dir / "alert_timeout_ok.json"
    alert_path.write_text(
        json.dumps(_make_alert(alert_id="ra-2040000000000001", ruler_sha256=lock_sha_before)),
        encoding="utf-8",
    )

    # Case A: writes all 4 valid deliverables, then hangs past timeout_sec=1 -> recovered cleanly!
    slow_ok_script = (
        GOOD_STUB_SCRIPT
        + '\nimport sys, time\nsys.stderr.write("final summary printing...\\n")\nsys.stderr.flush()\ntime.sleep(5)\n'
    )
    slow_ok_cmd = _write_stub_agent(tmp_path / "stub_timeout_ok.py", slow_ok_script)

    rc = cli_main(
        [
            "consume-alerts",
            "--alerts-dir",
            str(alerts_dir),
            "--workspace-root",
            str(ws_root),
            "--protect-lock",
            str(lock_file),
            "--timeout-sec",
            "1",
            "--cooldown-sec",
            "0",
            "--max-runs",
            "1",
            "--agent-cmd",
            slow_ok_cmd,
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["proposed"] == 1
    assert summary["failed"] == 0
    run_dict = summary["results"][0]["run"]
    assert run_dict["timed_out_after_deliverables"] is True
    assert run_dict["protected_locks_untouched"] is True

    out_dir = Path(run_dict["out_dir"])
    receipt = strict_load_json(out_dir / "E_RUN_RECEIPT.json")
    assert receipt["status"] == "proposed"
    assert receipt["timed_out"] is True
    assert receipt["timed_out_after_deliverables"] is True
    assert receipt["protected_locks_untouched"] is True

    sidecar = strict_load_json(ws_root / "_consumer_state" / "ra-2040000000000001.json")
    assert sidecar["status"] == "proposed"
    assert sidecar["timed_out_after_deliverables"] is True

    # Shared alert strictly keeps exact 12 ruler-alert-v1 keys!
    alert_after = strict_load_json(alert_path)
    assert set(alert_after.keys()) == RULER_ALERT_KEYS
    assert alert_after["status"] == "proposed"

    # Case B: corrupted prediction hash before timeout -> MUST fail closed!
    bad_hash_script = (
        GOOD_STUB_SCRIPT
        + '\npred["predictions"][0]["ruler_score"] = 0.01\n'
        + 'pred_path.write_text(json.dumps(pred, indent=2), encoding="utf-8")\n'
        + "import time; time.sleep(5)\n"
    )
    bad_hash_cmd = _write_stub_agent(tmp_path / "stub_timeout_bad_hash.py", bad_hash_script)
    out_bad_hash = tmp_path / "out_timeout_bad_hash"
    with pytest.raises(AgentExecutionError, match="timed out"):
        run_e_agent_session(
            mode="init",
            lane="kaggle",
            task="timeout_bad_hash",
            out_dir=out_bad_hash,
            timeout_sec=1,
            agent_cmd=bad_hash_cmd,
        )
    rec_bad_hash = strict_load_json(out_bad_hash / "E_RUN_RECEIPT.json")
    assert rec_bad_hash["status"] == "timeout"
    assert rec_bad_hash["timed_out_after_deliverables"] is False
    assert rec_bad_hash["timeout_recovery_error"]

    # Case C: valid deliverables before timeout BUT protected lock tampered -> MUST fail closed with tamper!
    tamper_timeout_script = (
        GOOD_STUB_SCRIPT
        + f'\nPath({str(lock_file)!r}).write_text(\'{{"version": "tampered"}}\\n\', encoding="utf-8")\n'
        + "import time; time.sleep(5)\n"
    )
    tamper_timeout_cmd = _write_stub_agent(tmp_path / "stub_timeout_tamper.py", tamper_timeout_script)
    out_tamper = tmp_path / "out_timeout_tamper"
    with pytest.raises(ProtectedLockTamperError):
        run_e_agent_session(
            mode="init",
            lane="kaggle",
            task="timeout_tamper",
            out_dir=out_tamper,
            protect_locks=[lock_file],
            timeout_sec=1,
            agent_cmd=tamper_timeout_cmd,
        )
    assert not (out_tamper / "VNEXT_PROPOSAL.json").exists()
    rec_tamper = strict_load_json(out_tamper / "E_RUN_RECEIPT.json")
    assert rec_tamper["status"] == "tampered"
    assert rec_tamper["protected_locks_untouched"] is False
    assert rec_tamper["timed_out_after_deliverables"] is False


def _make_fake_codex_binary(bin_dir: Path, extra_body: str = "") -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    codex_path = bin_dir / "codex"
    script = (
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "from e_agent.contracts import VNEXT_PROPOSAL_SCHEMA, build_sealed_prediction\n\n"
        "argv = sys.argv[1:]\n"
        'assert argv[0] == "exec", f"unexpected argv: {argv}"\n'
        'assert "--skip-git-repo-check" in argv\n'
        'assert "--output-last-message" in argv\n'
        'lm_idx = argv.index("--output-last-message")\n'
        "lm_path = Path(argv[lm_idx + 1])\n"
        "_ = sys.stdin.read()\n"
        + textwrap.dedent(GOOD_STUB_SCRIPT).lstrip()
        + "\n"
        + textwrap.dedent(extra_body).lstrip()
    )
    codex_path.write_text(script, encoding="utf-8")
    codex_path.chmod(0o755)
    return codex_path


def test_item204_3_codex_cost_mode_tokens_last_message_and_stderr_excerpt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 3: Default codex exec appends --output-last-message, extracts tokens, marks subscription_unmetered (never fakes USD)."""
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    fake_bin = tmp_path / "fake_bin"
    _make_fake_codex_binary(
        fake_bin,
        extra_body="""
        lm_path.write_text("Final readable conclusion: P1 passed all checks.\\n", encoding="utf-8")
        sys.stderr.write("thinking...\\nstep completed\\ntokens used\\n42,195\\n")
        sys.stderr.flush()
        """,
    )
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("E_AGENT_CMD", raising=False)
    monkeypatch.setenv("PATH", str(fake_bin) + os.pathsep + os.environ.get("PATH", ""))

    out_dir = tmp_path / "out_codex_obs"
    res = run_e_agent_session(
        mode="init",
        lane="kaggle",
        task="codex_obs",
        out_dir=out_dir,
        timeout_sec=30,
        agent_cmd=None,
    )
    assert res.observed_cost_usd is None
    assert res.cost_tracking_mode == COST_TRACKING_SUBSCRIPTION_UNMETERED
    assert res.observed_tokens == {
        "total_tokens": 42195,
        "source": "stderr",
        "raw": "tokens used: 42,195",
    }
    expected_lm = out_dir / "agent_last_message.txt"
    assert res.last_message_path == str(expected_lm.resolve())
    assert "Final readable conclusion" in expected_lm.read_text(encoding="utf-8")
    assert (out_dir / "agent_stdout.log").read_text(encoding="utf-8") == ""

    receipt = strict_load_json(out_dir / "E_RUN_RECEIPT.json")
    assert receipt["cost_tracking_mode"] == COST_TRACKING_SUBSCRIPTION_UNMETERED
    assert receipt["observed_cost_usd"] is None
    assert receipt["observed_tokens"]["total_tokens"] == 42195
    assert receipt["last_message_path"] == str(expected_lm.resolve())
    assert "42,195" in receipt["stderr_tail_excerpt"]


def test_item204_4_env_file_explicit_codex_autoload_no_secret_leak_and_missing_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fix 4: Explicit --env-file & auto ~/.codex/.env (subprocess-only, proxy override, preserve explicit non-proxy, 0 secret leak)."""
    secret_explicit = "super-secret-explicit-token-999"
    secret_codex = "codex-autoload-secret-token-777"

    # Case A: Explicit --env-file via `init` CLI
    env_file = tmp_path / "custom.env"
    env_file.write_text(
        "\n".join(
            [
                "# Comment line",
                "",
                "HTTP_PROXY=http://127.0.0.1:17890 # inline comment",
                'export EXPORTED_VAR="hello world"',
                "SINGLE_Q='a#b'",
                f'FAKE_SECRET_TOKEN="{secret_explicit}"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:17891")
    monkeypatch.delenv("FAKE_SECRET_TOKEN", raising=False)

    check_env_script = (
        GOOD_STUB_SCRIPT
        + f"""
assert os.environ["HTTP_PROXY"] == "http://127.0.0.1:17890"
assert os.environ["EXPORTED_VAR"] == "hello world"
assert os.environ["SINGLE_Q"] == "a#b"
assert os.environ["FAKE_SECRET_TOKEN"] == {secret_explicit!r}
"""
    )
    stub_env_cmd = _write_stub_agent(tmp_path / "stub_env.py", check_env_script)
    out_explicit = tmp_path / "out_env_explicit"

    rc = cli_main(
        [
            "init",
            "--lane",
            "kaggle",
            "--task",
            "env_test",
            "--out-dir",
            str(out_explicit),
            "--env-file",
            str(env_file),
            "--agent-cmd",
            stub_env_cmd,
        ]
    )
    assert rc == 0
    cli_stdout = capsys.readouterr().out
    payload = json.loads(cli_stdout)
    assert payload["env_file_loaded"] == str(env_file.resolve())
    assert payload["env_file_keys_count"] == 4

    # Parent environment must NOT be mutated!
    assert os.environ["HTTP_PROXY"] == "http://127.0.0.1:17891"
    assert "FAKE_SECRET_TOKEN" not in os.environ

    # Zero secret leakage across CLI output, receipt, prompt, and logs!
    receipt_text = (out_explicit / "E_RUN_RECEIPT.json").read_text(encoding="utf-8")
    receipt = json.loads(receipt_text)
    assert receipt["env_file_loaded"] == str(env_file.resolve())
    assert receipt["env_file_keys_count"] == 4
    for text_blob in (
        cli_stdout,
        receipt_text,
        (out_explicit / "E_PROMPT.md").read_text(encoding="utf-8"),
        (out_explicit / "agent_stdout.log").read_text(encoding="utf-8"),
        (out_explicit / "agent_stderr.log").read_text(encoding="utf-8"),
    ):
        assert secret_explicit not in text_blob

    # Case B: Default codex backend auto-loads ~/.codex/.env (overrides proxy 17891->17890, preserves explicit non-proxy var)
    fake_home = tmp_path / "fake_home_codex"
    codex_dir = fake_home / ".codex"
    codex_dir.mkdir(parents=True)
    codex_env = codex_dir / ".env"
    codex_env.write_text(
        "\n".join(
            [
                "HTTP_PROXY=http://127.0.0.1:17890",
                "HTTPS_PROXY=http://127.0.0.1:17890",
                'EXPLICIT_KEEP="from-codex-env-should-not-win"',
                f'AUTO_ONLY_SECRET="{secret_codex}"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:17891")
    monkeypatch.setenv("EXPLICIT_KEEP", "explicit-caller-value")
    monkeypatch.delenv("AUTO_ONLY_SECRET", raising=False)
    monkeypatch.delenv("E_AGENT_CMD", raising=False)

    fake_bin = tmp_path / "fake_bin_env"
    _make_fake_codex_binary(
        fake_bin,
        extra_body=f"""
        assert os.environ["HTTP_PROXY"] == "http://127.0.0.1:17890"
        assert os.environ["HTTPS_PROXY"] == "http://127.0.0.1:17890"
        assert os.environ["EXPLICIT_KEEP"] == "explicit-caller-value"
        assert os.environ["AUTO_ONLY_SECRET"] == {secret_codex!r}
        lm_path.write_text("codex env ok\\n", encoding="utf-8")
        """,
    )
    monkeypatch.setenv("PATH", str(fake_bin) + os.pathsep + os.environ.get("PATH", ""))

    out_autoload = tmp_path / "out_codex_autoload"
    res_auto = run_e_agent_session(
        mode="init",
        lane="kaggle",
        task="codex_autoload",
        out_dir=out_autoload,
        agent_cmd=None,
        env_file=None,
    )
    assert res_auto.env_file_loaded == str(codex_env.resolve())
    assert res_auto.env_file_keys_count == 3  # HTTP_PROXY, HTTPS_PROXY, AUTO_ONLY_SECRET (EXPLICIT_KEEP preserved)
    assert os.environ["HTTP_PROXY"] == "http://127.0.0.1:17891"
    assert "AUTO_ONLY_SECRET" not in os.environ
    auto_receipt_text = (out_autoload / "E_RUN_RECEIPT.json").read_text(encoding="utf-8")
    assert secret_codex not in auto_receipt_text
    assert "explicit-caller-value" not in auto_receipt_text

    # Case B2: Explicit --env-file via `consume-alerts` CLI
    alerts_env_dir = tmp_path / "alerts_with_env"
    alerts_env_dir.mkdir()
    ws_env = tmp_path / "ws_with_env"
    (alerts_env_dir / "alert_env.json").write_text(
        json.dumps(_make_alert(alert_id="ra-2040000000000004")),
        encoding="utf-8",
    )
    rc_consume_env = cli_main(
        [
            "consume-alerts",
            "--alerts-dir",
            str(alerts_env_dir),
            "--workspace-root",
            str(ws_env),
            "--cooldown-sec",
            "0",
            "--max-runs",
            "1",
            "--env-file",
            str(env_file),
            "--agent-cmd",
            stub_env_cmd,
        ]
    )
    assert rc_consume_env == 0
    consume_env_stdout = capsys.readouterr().out
    assert secret_explicit not in consume_env_stdout
    sidecar_env_text = (ws_env / "_consumer_state" / "ra-2040000000000004.json").read_text(encoding="utf-8")
    assert secret_explicit not in sidecar_env_text
    sidecar_env = json.loads(sidecar_env_text)
    assert sidecar_env["env_file_loaded"] == str(env_file.resolve())
    assert sidecar_env["env_file_keys_count"] == 4

    # Case C: Nonexistent explicit --env-file -> explicit non-zero exit for both init & consume-alerts
    missing_env = tmp_path / "does_not_exist.env"
    rc_miss_init = cli_main(
        [
            "init",
            "--lane",
            "kaggle",
            "--task",
            "missing_env",
            "--out-dir",
            str(tmp_path / "out_never_created"),
            "--env-file",
            str(missing_env),
            "--agent-cmd",
            stub_env_cmd,
        ]
    )
    assert rc_miss_init == 1
    assert json.loads(capsys.readouterr().out)["error_type"] == "FileNotFoundError"
    assert not (tmp_path / "out_never_created").exists()

    alerts_dir = tmp_path / "alerts_miss_env"
    alerts_dir.mkdir()
    rc_miss_consume = cli_main(
        [
            "consume-alerts",
            "--alerts-dir",
            str(alerts_dir),
            "--workspace-root",
            str(tmp_path / "ws_miss_env"),
            "--env-file",
            str(missing_env),
            "--agent-cmd",
            stub_env_cmd,
        ]
    )
    assert rc_miss_consume == 1
    assert json.loads(capsys.readouterr().out)["error_type"] == "FileNotFoundError"


def test_item204_p1_1_normal_exit_and_sigterm_ignoring_grandchild_killed_before_lock_check(
    tmp_path: Path,
) -> None:
    """Codex P1 #1: Clean up entire process group (even on normal exit or SIGTERM-ignoring grandchild) before lock check."""
    lock_file = tmp_path / "VALIDATION_LOCK.json"
    lock_file.write_text('{"version": "v2"}\n', encoding="utf-8")
    lock_sha_before = sha256_file(lock_file)

    # Subcase A: Normal exit 0 after spawning detached SIGTERM-ignoring grandchild attempting delayed lock tamper.
    pid_file_a = tmp_path / "gc_normal.pid"
    normal_bg_script = (
        GOOD_STUB_SCRIPT
        + f"""
import subprocess, sys
gc_code = (
    "import signal, time; from pathlib import Path; "
    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "time.sleep(0.5); "
    "Path({str(lock_file)!r}).write_text('delayed-tamper', encoding='utf-8')"
)
child = subprocess.Popen(
    [sys.executable, "-c", gc_code],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
Path({str(pid_file_a)!r}).write_text(str(child.pid), encoding="utf-8")
"""
    )
    cmd_normal_bg = _write_stub_agent(tmp_path / "stub_normal_bg.py", normal_bg_script)
    res_a = run_e_agent_session(
        mode="init",
        lane="kaggle",
        task="pgroup_normal",
        out_dir=tmp_path / "out_pgroup_normal",
        protect_locks=[lock_file],
        timeout_sec=15,
        agent_cmd=cmd_normal_bg,
    )
    assert res_a.protected_locks_untouched is True
    gc_pid_a = int(pid_file_a.read_text(encoding="utf-8").strip())
    with pytest.raises(ProcessLookupError):
        os.kill(gc_pid_a, 0)
    time.sleep(0.6)
    assert sha256_file(lock_file) == lock_sha_before

    # Subcase B: Timeout where main exits on SIGTERM quickly, but grandchild ignores SIGTERM.
    pid_file_b = tmp_path / "gc_timeout.pid"
    marker_b = tmp_path / "gc_timeout_escaped.txt"
    timeout_bg_script = f"""
import signal, subprocess, sys, time
from pathlib import Path

signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
gc_code = (
    "import signal, time; from pathlib import Path; "
    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "time.sleep(2.0); "
    "Path({str(marker_b)!r}).write_text('escaped', encoding='utf-8')"
)
child = subprocess.Popen(
    [sys.executable, "-c", gc_code],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
Path({str(pid_file_b)!r}).write_text(str(child.pid), encoding="utf-8")
time.sleep(10)
"""
    cmd_timeout_bg = _write_stub_agent(tmp_path / "stub_timeout_bg.py", timeout_bg_script)
    with pytest.raises(AgentExecutionError, match="timed out"):
        run_e_agent_session(
            mode="init",
            lane="kaggle",
            task="pgroup_timeout_ign",
            out_dir=tmp_path / "out_pgroup_timeout_ign",
            protect_locks=[lock_file],
            timeout_sec=1,
            agent_cmd=cmd_timeout_bg,
        )
    gc_pid_b = int(pid_file_b.read_text(encoding="utf-8").strip())
    with pytest.raises(ProcessLookupError):
        os.kill(gc_pid_b, 0)
    assert not marker_b.exists()
    assert strict_load_json(tmp_path / "out_pgroup_timeout_ign" / "E_RUN_RECEIPT.json")["status"] == "timeout"


@pytest.mark.parametrize(
    ("slug", "old_src", "new_src", "err_match"),
    [
        (
            "empty_cand",
            '(out_dir / "candidate" / "score_candidate.py").write_text("def score(): return 1.0\\n", encoding="utf-8")',
            "pass",
            "candidate_dir",
        ),
        ("zero_cand", '"def score(): return 1.0\\n"', '""', "candidate_dir"),
        (
            "empty_report",
            '"# Falsification Report\\n- Checked leakage and collapse.\\n"',
            '"   \\n\\t "',
            "empty",
        ),
        (
            "alias_pred",
            '"falsification_report_path": str(out_dir / "FALSIFICATION_REPORT.md")',
            '"falsification_report_path": str(pred_path)',
            "independent file",
        ),
        (
            "alias_prop",
            '"falsification_report_path": str(out_dir / "FALSIFICATION_REPORT.md")',
            '"falsification_report_path": str(out_dir / "VNEXT_PROPOSAL.json")',
            "independent file",
        ),
    ],
)
def test_item204_p1_2_deliverables_require_nonempty_candidate_and_independent_report(
    tmp_path: Path, slug: str, old_src: str, new_src: str, err_match: str
) -> None:
    """Codex P1 #2: _validate_deliverables_and_cost fails closed on empty/0-byte candidate, empty report, or report aliasing JSON."""
    script = GOOD_STUB_SCRIPT.replace(old_src, new_src)
    with pytest.raises(ContractError, match=err_match):
        run_e_agent_session(
            mode="init",
            lane="kaggle",
            task=slug,
            out_dir=tmp_path / f"out_{slug}",
            agent_cmd=_write_stub_agent(tmp_path / f"stub_{slug}.py", script),
        )


def test_item204_p1_3_sensitive_env_redacted_in_excerpt_receipt_sidecar_and_cli_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Codex P1 #3: Env-file KEY/TOKEN/SECRET/PASS and URL user:pass@ creds are redacted to [REDACTED] across outputs."""
    secrets_map = {
        "OPENAI_API_KEY": "sk-secret-key-alpha-999",
        "MY_AUTH_TOKEN": "tok-secret-beta-888",
        "SERVICE_SECRET": "sec-gamma-777",
        "DB_PASS": "pass-delta-666",
        "HTTP_PROXY": "http://proxyuser:proxypass555@127.0.0.1:17890",
    }
    forbidden_substrings = (
        "sk-secret-key-alpha-999",
        "tok-secret-beta-888",
        "sec-gamma-777",
        "pass-delta-666",
        "proxypass555",
        "proxyuser:proxypass555",
    )
    env_file = tmp_path / "secrets.env"
    env_file.write_text(
        "\n".join(f'{k}="{v}"' for k, v in secrets_map.items()) + "\n",
        encoding="utf-8",
    )

    # Subcase A: Successful init where stderr echoes all secrets (incl. inline tokens line).
    echo_ok_script = (
        GOOD_STUB_SCRIPT
        + """
import sys
sys.stderr.write(
    f"proxy={os.environ['HTTP_PROXY']} key={os.environ['OPENAI_API_KEY']} "
    f"tok={os.environ['MY_AUTH_TOKEN']} sec={os.environ['SERVICE_SECRET']} pwd={os.environ['DB_PASS']}\\n"
    f"tokens used: 12,345 (key={os.environ['OPENAI_API_KEY']})\\n"
)
sys.stderr.flush()
"""
    )
    cmd_echo_ok = _write_stub_agent(tmp_path / "stub_echo_ok.py", echo_ok_script)
    out_ok = tmp_path / "out_redact_ok"
    rc_ok = cli_main(
        [
            "init",
            "--lane",
            "kaggle",
            "--task",
            "redact_ok",
            "--out-dir",
            str(out_ok),
            "--env-file",
            str(env_file),
            "--agent-cmd",
            cmd_echo_ok,
        ]
    )
    assert rc_ok == 0
    cli_ok_out = capsys.readouterr().out
    receipt_ok_text = (out_ok / "E_RUN_RECEIPT.json").read_text(encoding="utf-8")
    receipt_ok = json.loads(receipt_ok_text)
    assert "[REDACTED]" in receipt_ok["stderr_tail_excerpt"]
    assert "http://[REDACTED]@127.0.0.1:17890" in receipt_ok["stderr_tail_excerpt"]
    assert "[REDACTED]" in receipt_ok["observed_tokens"]["raw"]
    for blob in (cli_ok_out, receipt_ok_text):
        for secret in forbidden_substrings:
            assert secret not in blob

    # Subcase B: Failed consume-alerts where stderr echoes all secrets -> redacted in receipt, sidecar, and CLI JSON!
    echo_fail_script = """
import os, sys
sys.stderr.write(
    f"fatal auth error proxy={os.environ['HTTP_PROXY']} key={os.environ['OPENAI_API_KEY']} "
    f"tok={os.environ['MY_AUTH_TOKEN']} sec={os.environ['SERVICE_SECRET']} pwd={os.environ['DB_PASS']}\\n"
)
sys.stderr.flush()
sys.exit(3)
"""
    cmd_echo_fail = _write_stub_agent(tmp_path / "stub_echo_fail.py", echo_fail_script)
    alerts_dir = tmp_path / "alerts_redact"
    alerts_dir.mkdir()
    ws_redact = tmp_path / "ws_redact"
    (alerts_dir / "alert_redact.json").write_text(
        json.dumps(_make_alert(alert_id="ra-2040000000000099")),
        encoding="utf-8",
    )
    rc_fail = cli_main(
        [
            "consume-alerts",
            "--alerts-dir",
            str(alerts_dir),
            "--workspace-root",
            str(ws_redact),
            "--cooldown-sec",
            "0",
            "--max-runs",
            "1",
            "--env-file",
            str(env_file),
            "--agent-cmd",
            cmd_echo_fail,
        ]
    )
    assert rc_fail == 2
    cli_fail_out = capsys.readouterr().out
    sidecar_fail_text = (ws_redact / "_consumer_state" / "ra-2040000000000099.json").read_text(encoding="utf-8")
    sidecar_fail = json.loads(sidecar_fail_text)
    receipt_fail_text = (Path(sidecar_fail["workspace_dir"]) / "E_RUN_RECEIPT.json").read_text(encoding="utf-8")
    assert "[REDACTED]" in sidecar_fail["error"]
    assert "[REDACTED]" in json.loads(receipt_fail_text)["stderr_tail_excerpt"]
    for blob in (cli_fail_out, sidecar_fail_text, receipt_fail_text):
        for secret in forbidden_substrings:
            assert secret not in blob

    # Subcase C: Auto-loaded ~/.codex/.env secrets echoed on stderr -> redacted in receipt & CLI JSON error!
    fake_home = tmp_path / "fake_home_redact"
    (fake_home / ".codex").mkdir(parents=True)
    (fake_home / ".codex" / ".env").write_text(
        'HTTP_PROXY="http://codexuser:codexpass321@127.0.0.1:17890"\n'
        'CODEX_API_KEY="sk-codex-auto-secret-111"\n',
        encoding="utf-8",
    )
    fake_bin = tmp_path / "fake_bin_redact"
    fake_bin.mkdir()
    bad_codex = fake_bin / "codex"
    bad_codex.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        'sys.stderr.write(f"boom {os.environ[\'HTTP_PROXY\']} {os.environ[\'CODEX_API_KEY\']}\\n")\n'
        "sys.exit(2)\n",
        encoding="utf-8",
    )
    bad_codex.chmod(0o755)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("E_AGENT_CMD", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.setenv("PATH", str(fake_bin) + os.pathsep + os.environ.get("PATH", ""))

    out_codex_fail = tmp_path / "out_codex_redact_fail"
    rc_codex_fail = cli_main(
        [
            "init",
            "--lane",
            "kaggle",
            "--task",
            "codex_redact",
            "--out-dir",
            str(out_codex_fail),
        ]
    )
    assert rc_codex_fail == 1
    cli_codex_err = capsys.readouterr().out
    codex_rec_text = (out_codex_fail / "E_RUN_RECEIPT.json").read_text(encoding="utf-8")
    assert "[REDACTED]" in cli_codex_err
    assert "[REDACTED]" in json.loads(codex_rec_text)["stderr_tail_excerpt"]
    for blob in (cli_codex_err, codex_rec_text):
        for secret in ("codexpass321", "codexuser:codexpass321", "sk-codex-auto-secret-111"):
            assert secret not in blob


@pytest.mark.parametrize(
    "bad_budget",
    [float("nan"), float("inf"), float("-inf"), 0.0, -1.5, True, "10.0"],
)
def test_item412_runner_rejects_non_finite_and_non_positive_budget_before_launch(
    tmp_path: Path,
    bad_budget: object,
) -> None:
    """Item #412: run_e_agent_session and consume_alerts reject NaN/Inf/0/negative/bool budgets upfront."""
    marker = tmp_path / "should_never_run.marker"
    canary_cmd = _write_stub_agent(
        tmp_path / "stub_canary.py",
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran', encoding='utf-8')\n",
    )

    for mode in ("init", "bootstrap"):
        out_dir = tmp_path / f"out_{mode}_never"
        with pytest.raises(ValueError, match="max_budget_usd"):
            run_e_agent_session(
                mode=mode,
                lane="kaggle",
                task="budget_guard",
                out_dir=out_dir,
                max_budget_usd=bad_budget,  # type: ignore[arg-type]
                agent_cmd=canary_cmd,
            )
        assert not out_dir.exists()
        assert not marker.exists()

    alerts_dir = tmp_path / "alerts_budget_guard"
    alerts_dir.mkdir(exist_ok=True)
    ws_root = tmp_path / "ws_budget_guard"
    with pytest.raises(ValueError, match="max_budget_usd"):
        consume_alerts(
            alerts_dir=alerts_dir,
            workspace_root=ws_root,
            max_budget_usd=bad_budget,  # type: ignore[arg-type]
            agent_cmd=canary_cmd,
        )
    assert not ws_root.exists()
    assert not (alerts_dir / ".e_agent_consume.lock").exists()
    assert not marker.exists()


@pytest.mark.parametrize("raw_budget", ["nan", "inf", "-inf", "0", "-5"])
@pytest.mark.parametrize("subcommand", ["init", "bootstrap", "consume-alerts"])
def test_item412_cli_rejects_non_finite_and_non_positive_budget_upfront(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    subcommand: str,
    raw_budget: str,
) -> None:
    """Item #412: CLI init/bootstrap/consume-alerts reject NaN/Inf/0/negative --max-budget-usd before launch."""
    marker = tmp_path / "cli_should_never_run.marker"
    canary_cmd = _write_stub_agent(
        tmp_path / "stub_cli_canary.py",
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran', encoding='utf-8')\n",
    )
    budget_flag = f"--max-budget-usd={raw_budget}"

    if subcommand in ("init", "bootstrap"):
        out_dir = tmp_path / f"cli_out_{subcommand}"
        argv = [
            subcommand,
            "--lane",
            "kaggle",
            "--task",
            "cli_budget_guard",
            "--out-dir",
            str(out_dir),
            budget_flag,
            "--agent-cmd",
            canary_cmd,
        ]
        target_absent = out_dir
    else:
        alerts_dir = tmp_path / "cli_alerts_budget_guard"
        alerts_dir.mkdir(exist_ok=True)
        ws_root = tmp_path / "cli_ws_budget_guard"
        argv = [
            "consume-alerts",
            "--alerts-dir",
            str(alerts_dir),
            "--workspace-root",
            str(ws_root),
            budget_flag,
            "--agent-cmd",
            canary_cmd,
        ]
        target_absent = ws_root

    with pytest.raises(SystemExit) as exc_info:
        cli_main(argv)
    assert exc_info.value.code == 2
    stderr_out = capsys.readouterr().err
    assert "max_budget_usd" in stderr_out
    assert "finite" in stderr_out
    assert not target_absent.exists()
    assert not marker.exists()
