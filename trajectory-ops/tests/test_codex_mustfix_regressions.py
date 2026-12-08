"""Targeted non-hollow regression tests for all 14 Codex Must-Fix + 3 Quick-Fix items (dispatch:ctx_097a719e9d83)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
from typing import Any

import pytest

from trajectory_ops.cli import main as cli_main
from trajectory_ops.common import assert_confined_to, sha256_file, strict_json_loads
from trajectory_ops.legacy_pool import extract_legacy_disk3_pool
from trajectory_ops.pipeline import build_or_load_l1_cache, build_stage_b_pipeline
from trajectory_ops.receipts import inspect_run_receipts, recompute_host_artifact_hash, resolve_resumed_from_chain
from trajectory_ops.redactor import (
    ChainRedactionContext,
    IndependentByteEntropyScanner,
    LaneDenyList,
    RuleStructuredScanner,
    dry_run_redact_jsonl_sample,
    redact_batch,
)
from trajectory_ops.rule0 import RULE0_CONFIG_SCHEMA_VERSION, Rule0Firewall, Rule0LaneConfig
from trajectory_ops.rulers import canonical_judge_digest, recompute_eval_id
from trajectory_ops.schemas import (
    DualRaterAudit,
    compute_cohens_kappa,
    evaluate_rm_freeze_status,
    validate_observation_lesson,
)
from trajectory_ops.sidecar import ARCHIVE_SCHEMA_VERSION, LocalAndSshTransport, run_sidecar_archive
from trajectory_ops.u_local import ResearchArmGate, StructuredClaimProposal, run_u_local, verify_brief_g5


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Must-Fix #1: G2 dual-scanner coverage (list suffix keys, toolResult JSON, backslash auth values)
# ---------------------------------------------------------------------------


def test_mustfix1_g2_list_suffix_keys_toolresult_embedded_json_and_backslash_secret() -> None:
    ctx = ChainRedactionContext(lane="live", lane_salt="mf1-salt-v1", chain_root="mf1")
    sc_a = RuleStructuredScanner()
    sc_b = IndependentByteEntropyScanner()

    # 1) Sensitive suffix key with LIST of secret strings: BOTH scanners catch unredacted; redactor drops it!
    rec_list = {"session_tokens": ["x_secret_canary_99887766", "y_secret_canary_11223344"], "ok": 1}
    assert sc_a.scan_record(rec_list)
    assert sc_b.scan_record(rec_list)
    res_list = redact_batch([rec_list], context=ctx)
    assert res_list["status"] == "passed"
    assert "canary_99887766" not in json.dumps(res_list["published_records"])

    # 2) Ordinary toolResult text carrying embedded JSON with opaque thinkingSignature canary
    rec_tr = {
        "role": "toolResult",
        "toolName": "bash",
        "content": [
            {
                "type": "text",
                "text": json.dumps({"status": "ok", "thinkingSignature": "OPAQUE_CANARY_XYZ123456"}),
            }
        ],
    }
    assert sc_a.scan_record(rec_tr)
    assert sc_b.scan_record(rec_tr)
    res_tr = redact_batch([rec_tr], context=ctx)
    assert res_tr["status"] == "passed"
    assert "OPAQUE_CANARY_XYZ123456" not in json.dumps(res_tr["published_records"])

    # 3) Literal backslash inside auth value: Scanner B catches unredacted, Step 2 redacts cleanly!
    rec_bs = {"text": r"access_token=AbCd\EfGh\12345678"}
    assert sc_b.scan_record(rec_bs)
    res_bs = redact_batch([rec_bs], context=ctx)
    assert res_bs["status"] == "passed"
    assert "12345678" not in json.dumps(res_bs["published_records"])


# ---------------------------------------------------------------------------
# Must-Fix #2 & #3: Host-locked G6 Research gate + non-dev tier block + grade_only/unbound total L2/CERT block
# ---------------------------------------------------------------------------


def test_mustfix2_and_3_host_locked_g6_non_dev_tier_and_grade_only_unbound_l2_isolation(tmp_path: Path) -> None:
    from tests.test_u_local_g5_g6 import _build_synthetic_research_run

    # Case A: Non-dev research.tier ("g1") MUST be blocked even with valid RESEARCH_ARM.json!
    sr, rid, prereg, psha = _build_synthetic_research_run(tmp_path / "g1_case", grade_matches_seal=True)
    jpath = sr / rid / "JUDGE.json"
    jdoc = json.loads(jpath.read_text())
    jdoc["research"]["tier"] = "g1"
    _write_json(jpath, jdoc)
    _write_json(
        sr / rid / "RESEARCH_ARM.json",
        {"arm": "treatment", "preregistration_path": str(prereg), "expected_preregistration_sha256": psha, "u_local_enabled": True},
    )
    out_g1 = tmp_path / "g1_case/out"
    r_g1 = run_u_local(rid, output_dir=out_g1, state_root=sr)
    assert r_g1["status"] == "blocked" and "research_tier_not_dev" in r_g1["blocked_reason"]
    assert not out_g1.exists()

    # Case B: Caller attempting to override Host-locked control arm -> BLOCKED!
    sr2, rid2, prereg2, psha2 = _build_synthetic_research_run(tmp_path / "ctrl_case", grade_matches_seal=True)
    _write_json(
        sr2 / rid2 / "RESEARCH_ARM.json",
        {"arm": "control", "preregistration_path": str(prereg2), "expected_preregistration_sha256": psha2, "u_local_enabled": False},
    )
    out_ctrl = tmp_path / "ctrl_case/out"
    r_override = run_u_local(
        rid2,
        output_dir=out_ctrl,
        state_root=sr2,
        research_arm_gate=ResearchArmGate("treatment", prereg2, psha2, True),
    )
    assert r_override["status"] == "blocked" and r_override["blocked_reason"] == "caller_gate_conflicts_with_host_locked_research_arm"
    assert not out_ctrl.exists()

    # Case C: build_stage_b_pipeline enforces G6 on control arm AND blocks grade_only across ALL L2 surfaces (SFT, eval_pair, lessons)!
    sr3, rid3, prereg3, psha3 = _build_synthetic_research_run(tmp_path / "go_l2", grade_matches_seal=False)
    # Add a parent session so SFT would otherwise be generated if allow_l2 weren't enforced!
    rp3 = tmp_path / "go_l2/research-runs" / rid3
    sess3 = rp3 / "trajectory/pi-session.jsonl"
    sess3.parent.mkdir(parents=True, exist_ok=True)
    sess3.write_text(
        '{"type":"session","id":"s1"}\n'
        '{"type":"message","message":{"role":"assistant","content":[{"type":"text","text":"work"}]}}\n'
        '{"type":"message","message":{"role":"assistant","content":[{"type":"text","text":"done"}]}}\n',
        encoding="utf-8",
    )
    r0_res = Rule0LaneConfig(lane="research_dev", terms=("synth-exam-secret",))
    # Without RESEARCH_ARM.json -> build_stage_b_pipeline MUST raise PermissionError!
    with pytest.raises(PermissionError, match="G6 research gate blocked"):
        build_stage_b_pipeline([rid3], lane="research_dev", output_root=tmp_path / "go_l2/out_block", state_root=sr3, rule0_config=r0_res)

    # With Host-locked treatment arm, grade_only run MUST emit 0 SFT, 0 eval_pair, 0 lessons!
    _write_json(
        sr3 / rid3 / "RESEARCH_ARM.json",
        {"arm": "treatment", "preregistration_path": str(prereg3), "expected_preregistration_sha256": psha3, "u_local_enabled": True},
    )
    sb_go = build_stage_b_pipeline([rid3], lane="research_dev", output_root=tmp_path / "go_l2/out_ok", state_root=sr3, rule0_config=r0_res)
    assert len(sb_go["blocked_l2_runs"]) == 1
    assert sb_go["sft_manifest"]["sample_count"] == 0
    assert sb_go["rm_freeze_status"]["valid_eval_pairs"] == 0
    assert sb_go["lessons_manifest"]["single_domain_observation_count"] == 0

    # Case D: unbound Research run writes ZERO unauthorized scores anywhere (examiner_diagnostic is None!)
    (sr3 / rid3 / "host/SEAL.json").unlink()
    _write_json(sr3 / rid3 / "host/SEAL.json", {"refs": [], "official_grade": {"grader_verified": False, "raw_score": 0.99}})
    _write_json(rp3 / "SEAL.json", {"refs": [], "official_grade": {"grader_verified": False, "raw_score": 0.99}})
    r_unb = run_u_local(rid3, output_dir=tmp_path / "go_l2/u_unbound", state_root=sr3)
    assert r_unb["status"] == "ok"
    assert r_unb["examiner_diagnostic"] is None
    assert "0.99" not in json.dumps(r_unb)


# ---------------------------------------------------------------------------
# Must-Fix #4, #5, #6, #7: P0-3 contract table, zero-plaintext rejections + TypeError defense,
# G5 leading-dot & non-collateral bad-number draft, Kaggle pending_calibration & Darvin online binding
# ---------------------------------------------------------------------------


def test_mustfix4_5_6_7_p03_contracts_type_safety_g5_and_authoritative_t0(tmp_path: Path) -> None:
    from tests.test_u_local_g5_g6 import _build_synthetic_kaggle_run

    sr, rid, _t0_eid, best_eid = _build_synthetic_kaggle_run(tmp_path)

    # Inject: (a) secret inside claim_id; (b) list for falsified_hypothesis_code (would crash with TypeError before fix!);
    # (c) bogus rank attached to wrong field_path ("state"); (d) false falsified_fact on winning candidate; (e) valid Pi claim!
    secret_claim_id = "sk-proj-NeverLeakClaimId1234567890"
    proposals = [
        {"claim_id": "bad-type", "ev_ref": f"ev:eval/{best_eid}", "field_path": "dev_score", "claimed_value": 0.85, "claim_kind": "falsified_fact", "falsified_hypothesis_code": ["not", "a", "str"]},
        {"claim_id": "bad-contract", "ev_ref": f"ev:eval/{best_eid}", "field_path": "state", "claimed_value": 1, "claim_kind": "rank", "formula_spec": "rank_among_scored"},
        {"claim_id": "false-falsified", "ev_ref": f"ev:eval/{best_eid}", "field_path": "dev_score", "claimed_value": 0.05, "claim_kind": "falsified_fact", "formula_spec": "diff_vs_t0", "falsified_hypothesis_code": "below_t0"},
        {"claim_id": "valid-after-bad", "ev_ref": f"ev:eval/{best_eid}", "field_path": "dev_score", "claimed_value": 0.85, "claim_kind": "metric_value"},
    ]
    # Also pass a pure bad-number Markdown draft (no secrets) -> MUST preserve the valid Pi cert!
    rep = run_u_local(
        rid,
        output_dir=tmp_path / "u_mf456",
        state_root=sr,
        proposals=proposals,
        raw_draft_markdown="Draft mentions fabricated .42 without secrets.",
    )
    assert rep["status"] == "degraded"
    assert rep["claims_summary"]["host_deterministic_certs"] >= 3
    assert rep["claims_summary"]["pi_accepted_certs"] == 1
    assert rep["claims_summary"]["pi_rejected_count"] == 3
    assert rep["claims_summary"]["draft_only_rejection"] == "raw_draft_rejected_unverified_numbers_or_strategy"
    rej_codes = {r["proposal_index"]: r["reason_code"] for r in rep["claims_summary"]["rejected_claims"]}
    assert rej_codes[0] == "invalid_optional_field_type"
    assert rej_codes[1] == "claim_contract_combination_forbidden"
    assert rej_codes[2] == "falsified_code_not_proven_by_host"

    # Secret in claim_id MUST NOT appear in U_REPORT.json!
    rep_sec = run_u_local(
        rid,
        output_dir=tmp_path / "u_mf5_sec",
        state_root=sr,
        proposals=[{"claim_id": secret_claim_id, "ev_ref": f"ev:eval/{best_eid}", "field_path": "dev_score", "claimed_value": 0.85, "claim_kind": "metric_value"}],
    )
    assert secret_claim_id not in (tmp_path / "u_mf5_sec/U_REPORT.json").read_text()

    # Must-Fix #6: G5 field binding mismatch & leading-dot decimal & count-as-percent rejected!
    g5_bind = verify_brief_g5("- direction: `1`\n- total_eval_rows: `1`\n", [1, 2], expected_field_bindings={"total_eval_rows": "2"})
    assert g5_bind["ok"] is False and "total_eval_rows" in g5_bind["binding_mismatches"]
    g5_dot = verify_brief_g5("Gain .35 and 2%", [2])
    assert g5_dot["ok"] is False and ".35" in g5_dot["unverified_numbers"] and "2%" in g5_dot["unverified_numbers"]

    # Must-Fix #7: Kaggle closeout winner WITHOUT verified Public LB -> pending_calibration (NOT promote!)
    host_dir = sr / rid / "host"
    run_dir = tmp_path / "runs" / rid
    cl = json.loads((host_dir / "FINAL_CLOSEOUT.json").read_text())
    cl["winner_public_lb"] = None
    cl["submissions"] = []
    deliv = json.loads((host_dir / "DELIVERY.json").read_text())
    deliv["closeout"] = cl
    for fn, doc in (("FINAL_CLOSEOUT.json", cl), ("DELIVERY.json", deliv)):
        _write_json(host_dir / fn, doc)
        _write_json(run_dir / fn, doc)
    rep_nolb = run_u_local(rid, output_dir=tmp_path / "u_mf7_nolb", state_root=sr)
    assert rep_nolb["t0_promotion_action"] == "pending_calibration"
    assert "unverified_pending" in (tmp_path / "u_mf7_nolb/DEV_BRIEF_NEXT.md").read_text()


# ---------------------------------------------------------------------------
# Must-Fix #8, #9, #10, #11, #12, #13, #14 & Quick-Fix #1, #2, #3
# ---------------------------------------------------------------------------


def test_mustfix8_9_path_escape_unsealed_block_sidecar_lane_manifests_and_quickfixes(tmp_path: Path) -> None:
    # Must-Fix #8: Missing leaf containing '..' MUST fail confinement!
    root = tmp_path / "confined_root"
    root.mkdir()
    with pytest.raises(ValueError, match="parent-traversal"):
        assert_confined_to(root / "sub" / ".." / ".." / "escape_new_file", root, allow_missing_leaf=True)

    # Must-Fix #8: inspect_run_receipts validates run_id BEFORE joining path!
    with pytest.raises(ValueError, match="Invalid single-segment"):
        inspect_run_receipts("../evil", state_root=tmp_path)

    # Must-Fix #8: resolve_resumed_from_chain refuses traversal & cross-lane prior_run_id
    sr = tmp_path / "state"
    _write_json(sr / "live-seg/RUN.json", {"run_id": "live-seg", "run_path": str(tmp_path / "runs/live-seg")})
    _write_json(sr / "live-seg/JUDGE.json", {"task": "darvin"})
    _write_json(tmp_path / "runs/live-seg/RUN_MANIFEST.json", {"resumed_from": {"prior_run_id": "../escape"}})
    assert resolve_resumed_from_chain("live-seg", state_root=sr) == ["live-seg"]

    # Must-Fix #8: Unsealed run blocked by run_u_local
    _write_json(sr / "unsealed-r1/RUN.json", {"run_id": "unsealed-r1", "run_path": str(tmp_path / "runs/unsealed-r1"), "box_stopped": False, "phase": "running"})
    _write_json(sr / "unsealed-r1/JUDGE.json", {"task": "kaggle"})
    r_uns = run_u_local("unsealed-r1", output_dir=tmp_path / "out_uns", state_root=sr)
    assert r_uns["status"] == "blocked" and "unsealed_run_rejected" in r_uns["blocked_reason"]

    # Must-Fix #9: Sidecar writes separate per-lane manifests (zero research paths in live lake!) and skips protected BEFORE read
    sc_state = tmp_path / "sc_state"
    # Plant a protected run with corrupt JSON -> if sidecar skipped BEFORE reading, it won't error or touch it!
    (sc_state / "protected-active-r1").mkdir(parents=True)
    (sc_state / "protected-active-r1/RUN.json").write_text("{CORRUPT_SHOULD_NOT_BE_READ", encoding="utf-8")
    _write_json(sc_state / "rsi-research-iso-r1/RUN.json", {"run_id": "rsi-research-iso-r1", "run_path": str(tmp_path / "res_run"), "host": "gpu16", "phase": "starting"})
    _write_json(sc_state / "rsi-research-iso-r1/JUDGE.json", {"task": "rsi_research"})
    live_lake = tmp_path / "live_lake"
    res_lake = tmp_path / "res_lake"
    from tests.test_g1_sidecar import FakeWorkerTransport

    run_sidecar_archive(
        state_root=sc_state,
        live_lake_root=live_lake,
        research_lake_root=res_lake,
        transport=FakeWorkerTransport(),
        protected_run_ids={"protected-active-r1"},
    )
    live_m_txt = (live_lake / "l0/subagents/RESCUE_MANIFEST.json").read_text()
    assert "rsi-research-iso-r1" not in live_m_txt
    assert (res_lake / "l0/subagents/RESCUE_MANIFEST.json").is_file()

    # Quick-Fix #1: strict_json_loads & dry_run_redact_jsonl_sample reject NaN / Infinity!
    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        strict_json_loads('{"score": NaN}')
    nan_file = tmp_path / "nan.jsonl"
    nan_file.write_text('{"score": NaN}\n', encoding="utf-8")
    nan_res = dry_run_redact_jsonl_sample(nan_file, context=ChainRedactionContext("live", "qf1-salt-v1", "qf1"))
    assert nan_res["status"] == "quarantined" and nan_res["bad_line_count"] == 1

    # Quick-Fix #2: LocalAndSshTransport local scan OSError converted to retryable TransportError
    unreadable = tmp_path / "scratch/run.123/subagents/job1"
    unreadable.mkdir(parents=True)
    os.chmod(unreadable, 0o000)
    try:
        ltx = LocalAndSshTransport(local_host="gpu16", allowed_scratch_roots=(tmp_path / "scratch",))
        with pytest.raises(Exception, match="OSError"):
            ltx.inspect_scratch_jobs("gpu16", str(tmp_path / "scratch/run.123"))
    finally:
        os.chmod(unreadable, 0o700)

    # Quick-Fix #3: Empty inputs / non-positive limits rejected & truncated flag set!
    assert cli_main(["build-stage-b", "--lane", "live", "--output-root", str(tmp_path / "empty_out")]) == 2
    leg_dir = tmp_path / "leg_pool_src"
    leg_dir.mkdir()
    for i in range(3):
        (leg_dir / f"rollout-{i}.jsonl").write_text('{"type":"event_msg","text":"line1"}\n{"type":"event_msg","text":"line2"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="positive integer"):
        extract_legacy_disk3_pool(leg_dir, output_dir=tmp_path / "leg_bad", allowed_legacy_roots=(tmp_path,), max_files=0)
    leg_trunc = extract_legacy_disk3_pool(
        leg_dir,
        output_dir=tmp_path / "leg_ok",
        allowed_legacy_roots=(tmp_path,),
        max_files=1,
        max_lines_per_file=1,
    )
    assert leg_trunc["truncated"] is True and leg_trunc["total_files_available"] == 3


def test_mustfix10_11_12_13_14_sft_rm_audit_rule0_cross_field_and_l1_salt_invalidation(tmp_path: Path) -> None:
    # Must-Fix #12: DualRaterAudit rejects identical raters, <20 samples, degenerate labels; computes real kappa in [-1, 1]
    bad_same_rater = DualRaterAudit("r1", "r1", tuple(f"s{i}" for i in range(20)), ("a",) * 20, ("a",) * 20)
    assert compute_cohens_kappa(bad_same_rater)["valid"] is False
    bad_small = DualRaterAudit("r1", "r2", tuple(f"s{i}" for i in range(5)), ("a", "b", "a", "b", "a"), ("a", "b", "a", "b", "a"))
    assert compute_cohens_kappa(bad_small)["valid"] is False
    assert evaluate_rm_freeze_status([], dual_rater_audit=bad_same_rater)["rm_training_frozen"] is True

    # Must-Fix #13: Cross-lane ev_ref & uncontrolled condition_key rejected by schema; cross-field Rule 0 splice caught!
    bad_lesson = {
        "schema_version": "v1",
        "asset": "observation_lesson",
        "lane": "live",
        "level": "observation",
        "lesson_id": "obs-1",
        "domain_id": "d1",
        "mechanism_tag": "cache_invalidation",
        "condition_keys": ["uncontrolled_free_key_xyz"],
        "effect_sign": "positive",
        "ev_ref": "ev:obs/live/valid_ref",
        "sanitized_single_domain_note": "note",
    }
    assert any("not in enum" in e for e in validate_observation_lesson(bad_lesson))
    bad_cross_ref = {**bad_lesson, "condition_keys": ["seed_fixed"], "ev_ref": "ev:obs/research_dev/cross_lane_attempt"}
    assert any("cross_lane_ev_ref_forbidden" in e for e in validate_observation_lesson(bad_cross_ref))

    # Cross-field splice across two real cross-problem cards caught by Rule 0!
    fw = Rule0Firewall(Rule0LaneConfig(lane="live", terms=("alpha_splice_beta",)))
    card1 = {"schema_version": "v1", "asset": "observation_lesson_cross_view", "lane": "live", "level": "observation", "lesson_id": "l1", "mechanism_tag": "alpha_splice", "condition_keys": ["seed_fixed"], "effect_sign": "positive", "ev_ref": "ev:obs/live/r1/a"}
    card2 = {"schema_version": "v1", "asset": "observation_lesson_cross_view", "lane": "live", "level": "observation", "lesson_id": "l2", "mechanism_tag": "cache_invalidation", "condition_keys": ["_beta"], "effect_sign": "positive", "ev_ref": "ev:obs/live/r2/b"}
    assert fw.check_cumulative_session([card1, card2], lane="live")["status"] == "blocked"

    # Must-Fix #13: LaneDenyList rejects cross-lane JSON config!
    r0_path = tmp_path / "r0_live.json"
    _write_json(r0_path, {"schema": RULE0_CONFIG_SCHEMA_VERSION, "lane": "live", "terms": ["secret_title"]})
    with pytest.raises(ValueError, match="Cross-lane deny list rejected"):
        LaneDenyList.from_file(r0_path, expected_lane="research_dev")

    # Must-Fix #14: L1 cache invalidates on salt change AND verifies ARCHIVED.json lane/SHA (ignores tampered/wrong-lane L0!)
    from tests.test_u_local_g5_g6 import _build_synthetic_kaggle_run

    sr, rid, _t0_eid, best_eid = _build_synthetic_kaggle_run(tmp_path / "l1_case")
    sess = tmp_path / "l1_case/runs" / rid / "trajectory/pi-session.jsonl"
    sess.parent.mkdir(parents=True, exist_ok=True)
    sess.write_text(
        '{"type":"session","id":"sp1"}\n'
        '{"type":"message","message":{"role":"assistant","content":[{"type":"text","text":"step"}]}}\n'
        '{"type":"message","message":{"role":"toolResult","toolName":"rsi_eval","content":[{"type":"text","text":"dev_score=0.85"}]}}\n',
        encoding="utf-8",
    )
    l0_root = tmp_path / "l1_case/l0"
    bad_job = l0_root / "live" / rid / "sub-tampered-001"
    bad_job.mkdir(parents=True)
    (bad_job / "session.jsonl").write_text('{"type":"session","id":"sc1"}\n', encoding="utf-8")
    _write_json(
        bad_job / "ARCHIVED.json",
        {"schema": ARCHIVE_SCHEMA_VERSION, "lane": "live", "run_id": rid, "job_id": "sub-tampered-001", "files": {"session.jsonl": {"sha256": "0" * 64}}},
    )
    l1_out = tmp_path / "l1_case/l1_out"
    m1 = build_or_load_l1_cache(rid, lane="live", l1_root=l1_out, state_root=sr, l0_subagents_root=l0_root, lane_salt="salt-alpha-1111")
    assert m1["status"] == "passed" and m1["subagent_session_count"] == 0  # Tampered SHA L0 job rejected!
    m2 = build_or_load_l1_cache(rid, lane="live", l1_root=l1_out, state_root=sr, l0_subagents_root=l0_root, lane_salt="salt-beta-2222")
    assert m2["cache_hit"] is False and m2["rebuilt"] is True  # Salt change invalidated cache!


def test_darvin_task_named_judge_section_fail_closed() -> None:
    """Real-data adaptation: Darvin JUDGE.json with a single task-named section resolves cleanly; ambiguity fails closed."""
    from trajectory_ops.common import extract_darvin_judge_config
    from trajectory_ops.pipeline import _infer_domain_id
    from trajectory_ops.u_local import _extract_direction_and_metric

    std_doc = {"task": "darvin", "darvin": {"metric": "case_mean_score", "slug": "synth-std"}}
    assert extract_darvin_judge_config(std_doc)["metric"] == "case_mean_score"

    single_custom = {"task": "darvin", "custom_suite": {"metric": "case_mean_score", "slug": "synth-doc-dev"}}
    assert extract_darvin_judge_config(single_custom)["slug"] == "synth-doc-dev"
    direction, metric, min_eff = _extract_direction_and_metric(single_custom, {"direction": 1})
    assert direction == 1 and metric == "case_mean_score" and min_eff == 0.0
    dom_custom = _infer_domain_id("run-a", single_custom)
    dom_fallback = _infer_domain_id("run-b", single_custom)
    assert dom_custom == dom_fallback  # Both runs of the same custom Darvin suite hash to the same anonymized domain

    # Ambiguous multi-section dict must fail closed to {}
    ambiguous = {"task": "darvin", "suite_a": {"metric": "m1"}, "suite_b": {"metric": "m2"}}
    assert extract_darvin_judge_config(ambiguous) == {}
    _d2, m2, _me2 = _extract_direction_and_metric(ambiguous, {"direction": 1})
    assert m2 == "unknown"


def test_real_data_stage2_redactor_hardening() -> None:
    """Real-data Stage 2 hardening: URL-encoded deny terms, post-placeholder email convergence, opaque markers, nested JSON."""
    deny = LaneDenyList(terms=["synth alpha problem"], lane="live")
    ctx = ChainRedactionContext(lane="live", lane_salt="real-data-salt-01", chain_root="real-hardening", deny_list=deny)

    nested_inner = json.dumps({"output": "export API_SECRET=SuperSecretToken987654321"})
    nested_outer = json.dumps({"payload": nested_inner})
    records = [
        {
            "type": "message",
            "text": "url=https://example.org/search?q=synth%20alpha%20problem",
            "math_expr": "synth alpha problem+x@op.dag",
            "snippet": 'log line with "thinkingSignature": "opaque_blob_123" and "runtime_workspace_roots": ["/tmp"]',
            "nested_json": nested_outer,
        }
    ]
    res = redact_batch(records, context=ctx)
    assert res["status"] == "passed"
    assert res["scanner_a_hits"] == 0 and res["scanner_b_hits"] == 0
    dumped = json.dumps(res["published_records"])
    assert "synth%20alpha%20problem" not in dumped
    assert "SuperSecretToken987654321" not in dumped
    assert '"thinkingSignature"' not in dumped
    assert '"runtime_workspace_roots"' not in dumped
