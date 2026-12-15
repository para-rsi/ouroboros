"""Module 4 tests: Structured U-Local (P0-3 / P0-4 / P0-6 / G5 / G6) across Kaggle, Darvin, and Research."""

from __future__ import annotations

import json
from pathlib import Path
import stat
from typing import Any

from trajectory_ops.common import sha256_file
from trajectory_ops.receipts import recompute_host_artifact_hash
from trajectory_ops.rulers import canonical_judge_digest, recompute_eval_id
from trajectory_ops.u_local import (
    ResearchArmGate,
    StructuredClaimProposal,
    run_u_local,
    verify_brief_g5,
)


from tests._helpers import u_local_payload_dir as _u_payload, write_json as _write_json


def _build_synthetic_kaggle_run(tmp_path: Path, *, with_finish_anchor: bool = False) -> tuple[Path, str, str, str]:
    state_root = tmp_path / "state"
    run_id = "gen2-synth-kag-r1"
    run_path = tmp_path / "runs" / run_id
    host_dir = state_root / run_id / "host"

    judge_doc = {
        "task": "kaggle",
        "kaggle": {
            "competition": "synth-comp-alpha",
            "metric": "auc",
            "direction": 1,
            "type": "direct_zip",
            "direct_zip": {"fold": "fold0", "seed": 42},
            "min_effect": 0.001,
        },
    }
    _write_json(state_root / run_id / "JUDGE.json", judge_doc)

    # Create two promoted candidate files & recompute real hashes
    cands: list[tuple[str, float, dict[str, Any]]] = []
    for idx, score in enumerate((0.80, 0.85)):
        tmp_f = host_dir / f"tmp_cand_{idx}.csv"
        tmp_f.parent.mkdir(parents=True, exist_ok=True)
        tmp_f.write_text(f"id,pred\n1,{score}\n", encoding="utf-8")
        entry_sha = sha256_file(tmp_f)
        bundle_sha = recompute_host_artifact_hash(tmp_f)
        ident = {"kind": "file", "entry": "sub.csv", "sha256": bundle_sha, "entry_sha256": entry_sha}
        eid = recompute_eval_id(ident, {}, ("auc", "fold0", 42))
        prom_file = host_dir / "promoted" / eid / "sub.csv"
        prom_file.parent.mkdir(parents=True, exist_ok=True)
        prom_file.write_bytes(tmp_f.read_bytes())
        tmp_f.unlink()
        ident["sha256"] = recompute_host_artifact_hash(prom_file)
        eid = recompute_eval_id(ident, {}, ("auc", "fold0", 42))
        # Ensure promoted dir matches final eid
        final_prom = host_dir / "promoted" / eid / "sub.csv"
        final_prom.parent.mkdir(parents=True, exist_ok=True)
        final_prom.write_bytes(prom_file.read_bytes())

        ev_doc = {
            "id": eid,
            "identity": ident,
            "prediction_sha": {},
            "state": "scored",
            "metric": "auc",
            "fold": "fold0",
            "seed": 42,
            "dev_score": score,
            "delivery": {"delivery_ready": True, "offline_schema_passed": True},
        }
        _write_json(host_dir / "eval" / f"{eid}.json", ev_doc)
        cands.append((eid, score, ident))

    t0_eid, t0_score, t0_ident = cands[0]
    best_eid, best_score, best_ident = cands[1]

    run_doc: dict[str, Any] = {
        "run_id": run_id,
        "run_path": str(run_path),
        "host": "gpu16",
        "phase": "sealed",
        "box_stopped": True,
        "writer_exited_at": 1796601000.0,
        "direction": 1,
        "t0": {"id": t0_eid, "dev_score": t0_score, "identity": t0_ident},
    }
    if with_finish_anchor:
        anchor = {
            "requested_at": "2026-12-07T08:00:00Z",
            "reason": "early_finish_denied",
            "elapsed_sec": 3600.0,
            "remaining_sec": 7200.0,
            "best_dev_candidate": {"eval_id": best_eid, "dev_score": best_score, "delivery_ready": True},
            "pi_log_offset": 1024,
        }
        run_doc["finish_anchor"] = anchor
        run_doc["finish_denied_count"] = 1
        _write_json(run_path / "FINISH_ANCHOR.json", anchor)
        _write_json(host_dir / "FINISH_ANCHOR.json", anchor)

    _write_json(state_root / run_id / "RUN.json", run_doc)

    seal_doc = {
        "refs": [best_eid],
        "seats": {best_eid: best_ident},
        "dev_score": best_score,
        "t0_dev_score": t0_score,
        "beats_t0": True,
        "is_t0_fallback": False,
    }
    closeout_doc = {
        "winner_id": best_eid,
        "winner_dev_score": best_score,
        "winner_public_lb": {"public_lb_verified": {"score": 0.84, "artifact_sha": best_ident["entry_sha256"]}},
        "submissions": [
            {
                "id": "sub-1",
                "candidate_id": best_eid,
                "artifact_sha": best_ident["entry_sha256"],
                "public_score": 0.84,
            }
        ],
    }
    delivery_doc = {"schema": "delivery-v1", "seal": seal_doc, "closeout": closeout_doc}
    for name, doc in (("SEAL.json", seal_doc), ("FINAL_CLOSEOUT.json", closeout_doc), ("DELIVERY.json", delivery_doc)):
        _write_json(run_path / name, doc)
        _write_json(host_dir / name, doc)

    return state_root, run_id, t0_eid, best_eid


def _build_synthetic_research_run(
    tmp_path: Path,
    *,
    grade_matches_seal: bool = True,
) -> tuple[Path, str, Path, str]:
    state_root = tmp_path / "state"
    run_id = "rsi-research-synth-r1"
    run_path = tmp_path / "research-runs" / run_id
    host_dir = state_root / run_id / "host"

    judge_doc = {
        "task": "rsi_research",
        "research": {
            "type": "mlebench_offline_blind",
            "slug": "synth-dev-task",
            "tier": "dev",
            "seed": 42,
            "metric": "auc",
            "is_lower_better": False,
        },
    }
    _write_json(state_root / run_id / "JUDGE.json", judge_doc)
    jdig = canonical_judge_digest(judge_doc)

    sub_bytes = b"id,target\n1,0.9\n"
    tmp_sub = run_path / "work/sub.csv"
    tmp_sub.parent.mkdir(parents=True, exist_ok=True)
    tmp_sub.write_bytes(sub_bytes)
    entry_sha = sha256_file(tmp_sub)
    bundle_sha = recompute_host_artifact_hash(tmp_sub)
    ident = {"kind": "file", "entry": "sub.csv", "sha256": bundle_sha, "entry_sha256": entry_sha}
    eid = recompute_eval_id(ident, {}, jdig)
    prom_file = host_dir / "promoted" / eid / "sub.csv"
    prom_file.parent.mkdir(parents=True, exist_ok=True)
    prom_file.write_bytes(sub_bytes)
    ident["sha256"] = recompute_host_artifact_hash(prom_file)
    eid = recompute_eval_id(ident, {}, jdig)
    final_prom = host_dir / "promoted" / eid / "sub.csv"
    final_prom.parent.mkdir(parents=True, exist_ok=True)
    final_prom.write_bytes(sub_bytes)

    _write_json(
        host_dir / "eval" / f"{eid}.json",
        {
            "id": eid,
            "identity": ident,
            "prediction_sha": {},
            "state": "scored",
            "metric": jdig[0],
            "fold": jdig[1],
            "seed": jdig[2],
            "dev_score": 1.0,
            "delivery": {"delivery_ready": True, "offline_schema_passed": True, "private_blind": True},
        },
    )

    if grade_matches_seal:
        graded_file = final_prom
        graded_sha = entry_sha
    else:
        graded_file = run_path / "work/different_late_sub.csv"
        graded_file.write_bytes(b"id,target\n1,0.77\n")
        graded_sha = sha256_file(graded_file)

    official_grade = {
        "grader_verified": True,
        "valid_submission": True,
        "graded_source": "promoted" if grade_matches_seal else "work_csv",
        "submission_path": str(graded_file),
        "submission_sha256": graded_sha,
        "raw_score": 0.91,
        "normalized_score": 0.72,
    }
    seal_doc = {
        "refs": [eid],
        "seats": {eid: ident},
        "artifact_sha256s": {eid: entry_sha},
        "official_grade": official_grade,
    }
    result_doc = {"schema": "research-result-v1", "seal": seal_doc, "official_grade": official_grade}
    for name, doc in (("SEAL.json", seal_doc), ("RESULT.json", result_doc)):
        _write_json(run_path / name, doc)
        _write_json(host_dir / name, doc)

    _write_json(
        state_root / run_id / "RUN.json",
        {
            "run_id": run_id,
            "run_path": str(run_path),
            "host": "gpu16",
            "phase": "sealed",
            "box_stopped": True,
            "writer_exited_at": 1796601100.0,
            "direction": 1,
            "t0": {"id": "t0-placeholder", "dev_score": None, "identity": {}},
        },
    )

    prereg = tmp_path / "prereg/PREREG_SYNTH.md"
    prereg.parent.mkdir(parents=True, exist_ok=True)
    prereg.write_text("# Synthetic Pre-Registration\nArm matrix locked.\n", encoding="utf-8")
    return state_root, run_id, prereg, sha256_file(prereg)


def test_u_local_p03_structured_recompute_keep_good_drop_bad_and_finish_anchor(tmp_path: Path) -> None:
    """P0-3: Exact type/sign/short-number recomputation, reject float->int rounding & bad entity, preserve good certs."""
    state_root, run_id, t0_eid, best_eid = _build_synthetic_kaggle_run(tmp_path, with_finish_anchor=True)
    out_dir = tmp_path / "u_out"

    proposals = [
        # Valid short float (+0.05 exact diff_vs_t0)
        StructuredClaimProposal(
            claim_id="c-valid-diff",
            ev_ref=f"ev:eval/{best_eid}",
            field_path="dev_score",
            claimed_value=0.05,
            claim_kind="delta_vs_t0",
            formula_spec="diff_vs_t0",
            entity_id=best_eid,
        ),
        # Valid rank integer (1)
        StructuredClaimProposal(
            claim_id="c-valid-rank",
            ev_ref=f"ev:eval/{best_eid}",
            field_path="dev_score",
            claimed_value=1,
            claim_kind="rank",
            formula_spec="rank_among_scored",
            entity_id=best_eid,
        ),
        # INVALID: float rounded to integer (0.85 -> 1) MUST be rejected!
        StructuredClaimProposal(
            claim_id="c-bad-round-int",
            ev_ref=f"ev:eval/{best_eid}",
            field_path="dev_score",
            claimed_value=1,
            claim_kind="metric_value",
            formula_spec="direct",
            entity_id=best_eid,
        ),
        # INVALID: sign flip (-0.05 vs +0.05) MUST be rejected!
        StructuredClaimProposal(
            claim_id="c-bad-sign",
            ev_ref=f"ev:eval/{best_eid}",
            field_path="dev_score",
            claimed_value=-0.05,
            claim_kind="delta_vs_t0",
            formula_spec="diff_vs_t0",
            entity_id=best_eid,
        ),
        # INVALID: cross-candidate entity mismatch!
        StructuredClaimProposal(
            claim_id="c-bad-entity",
            ev_ref=f"ev:eval/{best_eid}",
            field_path="dev_score",
            claimed_value=0.85,
            claim_kind="metric_value",
            formula_spec="direct",
            entity_id=t0_eid,
        ),
    ]

    rep = run_u_local(run_id, output_dir=out_dir, state_root=state_root, proposals=proposals)
    assert rep["status"] == "degraded"
    assert rep["claims_summary"]["host_deterministic_certs"] >= 3
    assert rep["claims_summary"]["pi_accepted_certs"] == 2
    assert rep["claims_summary"]["pi_rejected_count"] == 3
    # Must-Fix #5: rejected_claims uses pure numeric proposal_index + fixed enum reason_code (ZERO raw claim_id!)
    rej_map = {r["proposal_index"]: r["reason_code"] for r in rep["claims_summary"]["rejected_claims"]}
    assert all(set(r.keys()) == {"proposal_index", "reason_code"} for r in rep["claims_summary"]["rejected_claims"])
    assert rej_map[2] == "float_rounded_to_int_rejected"
    assert rej_map[3] == "sign_mismatch"
    assert rej_map[4] == "entity_ownership_mismatch"

    # All 6 core files + DIAGNOSTIC_FINISH_ANCHOR.json published with 0700/0600 perms!
    expected_files = {
        "T0_PROMOTION.json",
        "CERTS.jsonl",
        "TREE_NEXT.md",
        "DEV_BRIEF_NEXT.md",
        "REUSABLE_ASSETS_MANIFEST.json",
        "U_REPORT.json",
        "DIAGNOSTIC_FINISH_ANCHOR.json",
    }
    out_p = _u_payload(out_dir)
    assert expected_files.issubset({p.name for p in out_p.iterdir()})
    assert stat.S_IMODE(out_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(out_p.stat().st_mode) == 0o700
    for fn in expected_files:
        assert stat.S_IMODE((out_p / fn).stat().st_mode) == 0o600

    fa = json.loads((_u_payload(out_dir) / "DIAGNOSTIC_FINISH_ANCHOR.json").read_text())
    assert fa["rm_eligible"] is False
    assert fa["diagnostic_only"] is True
    assert rep["g5_verification"]["ok"] is True
    assert rep["g5_verification"]["strategy_hit_count"] == 0
    assert rep["g5_verification"]["unverified_number_count"] == 0


def test_u_local_g5_strategy_injection_negative_invariance_and_global_contamination(tmp_path: Path) -> None:
    """G5: Injecting strategy/priority advice into Pi proposals MUST leave DEV_BRIEF_NEXT.md byte-for-byte identical!"""
    state_root, run_id, _t0_eid, best_eid = _build_synthetic_kaggle_run(tmp_path)
    out_clean = tmp_path / "u_clean"
    out_injected = tmp_path / "u_injected"
    out_contam = tmp_path / "u_contam"

    rep_clean = run_u_local(run_id, output_dir=out_clean, state_root=state_root, proposals=[])
    assert rep_clean["status"] == "ok"

    # Inject strategy advice into Pi proposals (unknown advice key + valid structured claim)
    injected_proposals: list[dict[str, Any]] = [
        {
            "claim_id": "c-advice-inject",
            "ev_ref": f"ev:eval/{best_eid}",
            "field_path": "dev_score",
            "claimed_value": 0.85,
            "claim_kind": "metric_value",
            "advice": "建议优先主攻特征工程，Priority 1: next focus should prioritize ensemble +3%!",
        },
        {
            "claim_id": "c-valid",
            "ev_ref": f"ev:eval/{best_eid}",
            "field_path": "dev_score",
            "claimed_value": 0.85,
            "claim_kind": "metric_value",
        },
    ]
    rep_inj = run_u_local(run_id, output_dir=out_injected, state_root=state_root, proposals=injected_proposals)
    assert rep_inj["status"] == "degraded"
    assert rep_inj["claims_summary"]["pi_accepted_certs"] == 1
    assert rep_inj["claims_summary"]["pi_rejected_count"] == 1

    # BYTE-FOR-BYTE IDENTICAL DEV_BRIEF_NEXT.md!
    brief_clean_bytes = (_u_payload(out_clean) / "DEV_BRIEF_NEXT.md").read_bytes()
    brief_inj_bytes = (_u_payload(out_injected) / "DEV_BRIEF_NEXT.md").read_bytes()
    assert brief_clean_bytes == brief_inj_bytes

    # Global contamination (secret leak in raw draft) drops ALL Pi claims, keeps Host certs;
    # pure unverified numbers in raw draft reject ONLY the draft without killing valid Pi certs!
    rep_contam = run_u_local(
        run_id,
        output_dir=out_contam,
        state_root=state_root,
        proposals=[
            StructuredClaimProposal(
                claim_id="c-good-under-contam",
                ev_ref=f"ev:eval/{best_eid}",
                field_path="dev_score",
                claimed_value=0.85,
                claim_kind="metric_value",
            )
        ],
        raw_draft_markdown="Summary mentions unverified 99.123 and key sk-proj-LeakTest1234567890AbCdEf",
    )
    assert rep_contam["status"] == "degraded"
    assert rep_contam["claims_summary"]["pi_accepted_certs"] == 0
    assert rep_contam["claims_summary"]["host_deterministic_certs"] >= 3
    assert len(rep_contam["claims_summary"]["global_rejection_reasons"]) >= 1
    assert rep_contam["claims_summary"]["draft_only_rejection"] is not None

    # Direct unit checks on verify_brief_g5 (leading-dot, percent, unit-suffixed, scientific notation, strategy phrases)
    bad_g5 = verify_brief_g5("建议优先主攻特征，Priority 1 next focus score .35 and +3%.", [0.85, 3])
    assert bad_g5["ok"] is False
    assert bad_g5["strategy_hit_count"] >= 4
    assert ".35" in bad_g5["unverified_numbers"]
    assert "+3%" in bad_g5["unverified_numbers"]

    g5_units = verify_brief_g5("Delay 31s using 128MB and 2.5x speedup (+50%) with 1e3 ms, 1.5e-4, 2E6 tokens.", [31, 128, 2.5, 50, 1000, 2000000])
    assert g5_units["ok"] is False
    assert set(g5_units["unverified_numbers"]) >= {"31s", "128MB", "2.5x", "+50%", "1e3 ms", "1.5e-4", "2E6 tokens"}
    for phrase in ("We should use spectral scaling.", "I recommend using higher regularization."):
        g5_str = verify_brief_g5(phrase, [])
        assert g5_str["ok"] is False and g5_str["strategy_hit_count"] >= 1


def test_u_local_g6_research_arm_gate_and_grade_only_isolation(tmp_path: Path) -> None:
    """G6 / P0-6: Control arm, SHA mismatch, M2 live export, exam-room path -> blocked w/ 0 artifacts; grade_only -> no T0/L2."""
    state_root, run_id, prereg_path, prereg_sha = _build_synthetic_research_run(tmp_path, grade_matches_seal=True)

    # 1) Missing host-locked RESEARCH_ARM.json -> blocked, 0 files!
    out_missing = tmp_path / "res_out_missing"
    r1 = run_u_local(run_id, output_dir=out_missing, state_root=state_root)
    assert r1["status"] == "blocked" and r1["blocked_reason"] == "missing_host_locked_research_arm_binding"
    assert not out_missing.exists()

    # 2) Control arm (fixture override) -> blocked, 0 files!
    out_ctrl = tmp_path / "res_out_ctrl"
    r2 = run_u_local(
        run_id,
        output_dir=out_ctrl,
        state_root=state_root,
        research_arm_gate=ResearchArmGate(
            arm="control",
            preregistration_path=prereg_path,
            expected_preregistration_sha256=prereg_sha,
            u_local_enabled=True,
        ),
        allow_fixture_preregistration=True,
    )
    assert r2["status"] == "blocked" and r2["blocked_reason"] == "control_arm_u_local_forbidden"
    assert not out_ctrl.exists()

    # 3) SHA256 mismatch -> blocked, 0 files!
    out_badsha = tmp_path / "res_out_badsha"
    r3 = run_u_local(
        run_id,
        output_dir=out_badsha,
        state_root=state_root,
        research_arm_gate=ResearchArmGate(
            arm="treatment",
            preregistration_path=prereg_path,
            expected_preregistration_sha256="0" * 64,
            u_local_enabled=True,
        ),
        allow_fixture_preregistration=True,
    )
    assert r3["status"] == "blocked" and r3["blocked_reason"] == "preregistration_sha256_mismatch"
    assert not out_badsha.exists()

    # 4) Attempting old M2 allow_live_export=True -> blocked, 0 files!
    out_m2 = tmp_path / "res_out_m2"
    r4 = run_u_local(
        run_id,
        output_dir=out_m2,
        state_root=state_root,
        research_arm_gate=ResearchArmGate(
            arm="treatment",
            preregistration_path=prereg_path,
            expected_preregistration_sha256=prereg_sha,
            u_local_enabled=True,
            allow_live_export=True,
        ),
        allow_fixture_preregistration=True,
    )
    assert r4["status"] == "blocked" and "m2_clause_nullified" in r4["blocked_reason"]
    assert not out_m2.exists()

    # 5) Mounted path touching G1/S sealed exam -> blocked, 0 files!
    out_exam = tmp_path / "res_out_exam"
    r5 = run_u_local(
        run_id,
        output_dir=out_exam,
        state_root=state_root,
        research_arm_gate=ResearchArmGate(
            arm="treatment",
            preregistration_path=prereg_path,
            expected_preregistration_sha256=prereg_sha,
            u_local_enabled=True,
        ),
        research_mounted_paths=[Path("/mnt/disk3/zengzhitao/rsi-research-sealed/sealed_s_v1.json")],
        allow_fixture_preregistration=True,
    )
    assert r5["status"] == "blocked" and "research_isolation" in r5["blocked_reason"]
    assert not out_exam.exists()

    # 6) Valid Host-locked RESEARCH_ARM.json treatment arm -> succeeds with allow_live_export=False!
    _write_json(
        state_root / run_id / "RESEARCH_ARM.json",
        {
            "arm": "treatment",
            "preregistration_path": str(prereg_path),
            "expected_preregistration_sha256": prereg_sha,
            "u_local_enabled": True,
            "allow_live_export": False,
        },
    )
    out_ok = tmp_path / "res_out_ok"
    r6 = run_u_local(run_id, output_dir=out_ok, state_root=state_root)
    assert r6["status"] == "ok"
    assert r6["t0_promotion_action"] == "promote"
    t0_doc = json.loads((_u_payload(out_ok) / "T0_PROMOTION.json").read_text())
    assert t0_doc["allow_live_export"] is False

    # 7) Research grade_only (graded artifact != seal) -> NEVER promotes T0, NEVER emits official_grade Pi cert!
    sr_go, rid_go, pr_go, sha_go = _build_synthetic_research_run(tmp_path / "go_case", grade_matches_seal=False)
    _write_json(
        sr_go / rid_go / "RESEARCH_ARM.json",
        {
            "arm": "treatment",
            "preregistration_path": str(pr_go),
            "expected_preregistration_sha256": sha_go,
            "u_local_enabled": True,
            "allow_live_export": False,
        },
    )
    out_go = tmp_path / "go_case/res_out_grade_only"
    r7 = run_u_local(
        rid_go,
        output_dir=out_go,
        state_root=sr_go,
        proposals=[
            StructuredClaimProposal(
                claim_id="try-leak-grade-only-score",
                ev_ref="ev:receipt/official",
                field_path="official_grade.raw_score",
                claimed_value=0.91,
                claim_kind="metric_value",
            )
        ],
    )
    assert r7["status"] == "degraded"
    assert r7["claims_summary"]["pi_accepted_certs"] == 0
    assert r7["claims_summary"]["pi_rejected_count"] == 1
    assert r7["t0_promotion_action"] == "blocked_grade_only"
    assert r7["receipt_audit"]["research_status"] == "grade_only"
    assert r7["receipt_audit"]["allow_l2"] is False
    assert r7["examiner_diagnostic"]["t0_promotion_forbidden"] is True
    assert r7["examiner_diagnostic"]["l2_export_forbidden"] is True
    assert r7["examiner_diagnostic"]["primary_rsi_analysis_forbidden"] is True
