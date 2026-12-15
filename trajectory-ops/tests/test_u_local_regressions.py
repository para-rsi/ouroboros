"""Migrated active regressions for U-Local LB matching (MF-1) and atomic RENAME_EXCHANGE (MF-8).

Preserved verbatim from the retired `tests/test_u_global.py` when `u_global` and `legacy_pool` were retired.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import pytest

from trajectory_ops.common import publish_directory_generation
from trajectory_ops.receipts import recompute_host_artifact_hash
from trajectory_ops.u_local import run_u_local
from tests._helpers import u_local_payload_dir as _u_payload


def test_publish_directory_generation_atomic_exchange_and_marker_guard(tmp_path: Path) -> None:
    """MF-8: Verify single-syscall renameat2 RENAME_EXCHANGE atomic directory replacement + marker guard."""
    ex_root = tmp_path / "exchange_test"
    ex_root.mkdir()
    target = ex_root / "live"
    s1 = ex_root / ".stage1"
    s1.mkdir()
    (s1 / "U_REPORT.json").write_text('{"gen": 1}', encoding="utf-8")
    publish_directory_generation(s1, target, confined_root=ex_root, required_existing_marker="U_REPORT.json")
    assert json.loads((target / "U_REPORT.json").read_text()) == {"gen": 1}
    assert not s1.exists()

    s2 = ex_root / ".stage2"
    s2.mkdir()
    (s2 / "U_REPORT.json").write_text('{"gen": 2}', encoding="utf-8")
    publish_directory_generation(s2, target, confined_root=ex_root, required_existing_marker="U_REPORT.json")
    assert json.loads((target / "U_REPORT.json").read_text()) == {"gen": 2}
    assert not s2.exists()  # swapped-out gen 1 cleaned up cleanly

    # Marker guard rejects swapping into an unmarked directory
    unmarked = ex_root / "unmarked"
    unmarked.mkdir()
    (unmarked / "other.txt").write_text("x", encoding="utf-8")
    s3 = ex_root / ".stage3"
    s3.mkdir()
    (s3 / "U_REPORT.json").write_text('{"gen": 3}', encoding="utf-8")
    with pytest.raises(ValueError, match="without marker"):
        publish_directory_generation(s3, unmarked, confined_root=ex_root, required_existing_marker="U_REPORT.json")
    assert (unmarked / "other.txt").read_text() == "x"

    # Marker identity mismatch (different run_id/lane) rejected fail-closed
    mismatch_dir = ex_root / "existing_other"
    mismatch_dir.mkdir()
    (mismatch_dir / "U_REPORT.json").write_text(json.dumps({"run_id": "other-run", "lane": "live"}), encoding="utf-8")
    s4 = ex_root / ".stage4"
    s4.mkdir()
    (s4 / "U_REPORT.json").write_text(json.dumps({"run_id": "curr-run", "lane": "live"}), encoding="utf-8")
    with pytest.raises(ValueError, match="marker identity mismatch"):
        publish_directory_generation(
            s4,
            mismatch_dir,
            confined_root=ex_root,
            required_existing_marker="U_REPORT.json",
            expected_marker_identity={"run_id": "curr-run", "lane": "live"},
        )

    # output_dir overlapping prior_u_local_dir blocked fail-closed
    from tests.test_u_local_g5_g6 import _build_synthetic_kaggle_run

    sr, rid, _, _ = _build_synthetic_kaggle_run(tmp_path / "ov")
    prior_same = tmp_path / "u_shared"
    prior_same.mkdir()
    rep_ov = run_u_local(rid, output_dir=prior_same, state_root=sr, prior_u_local_dir=prior_same)
    assert rep_ov["status"] == "blocked" and rep_ov["blocked_reason"] == "output_dir_overlaps_prior_u_local_dir"


def test_u_local_mf1_strict_prior_t0_lb_matching_non_winner_type_c_and_minimize(tmp_path: Path) -> None:
    """MF-1: Non-winner same-comp scored match, Type C entry-SHA non-collision, first_verified_lb_anchor, minimize regression, bare float ignored."""
    from tests.test_u_local_g5_g6 import _build_synthetic_kaggle_run

    sr, r_curr, _t0_curr, _curr_winner = _build_synthetic_kaggle_run(tmp_path / "mf1_case")
    curr_rp = Path(json.loads((sr / r_curr / "RUN.json").read_text())["run_path"])
    # Mark current run's submission as phase="scored" (winner LB = 0.84)
    curr_fc = json.loads((sr / r_curr / "host/FINAL_CLOSEOUT.json").read_text())
    curr_fc["submissions"][0]["phase"] = "scored"
    for p in (sr / r_curr / "host/FINAL_CLOSEOUT.json", curr_rp / "FINAL_CLOSEOUT.json"):
        p.write_text(json.dumps(curr_fc), encoding="utf-8")
    for p in (sr / r_curr / "host/DELIVERY.json", curr_rp / "DELIVERY.json"):
        d = json.loads(p.read_text())
        d["closeout"] = curr_fc
        p.write_text(json.dumps(d), encoding="utf-8")

    # Test 1a: No prior T0 verified LB anywhere -> `first_verified_lb_anchor` (NOT non_regressing!)
    # Even if someone injects a bare float in RUN.json["t0"]["public_lb_score"] = 0.999, it MUST be ignored!
    rj_p = sr / r_curr / "RUN.json"
    rj = json.loads(rj_p.read_text())
    rj["t0"]["public_lb_score"] = 0.999  # Unverified bare float -> MUST BE IGNORED!
    rj_p.write_text(json.dumps(rj), encoding="utf-8")

    out_first = tmp_path / "out_first_anchor"
    rep_first = run_u_local(r_curr, output_dir=out_first, state_root=sr, expected_lane="live")
    assert rep_first["status"] == "ok"
    assert rep_first["t0_promotion_action"] == "promote"
    assert rep_first["public_lb_comparison_status"] == "first_verified_lb_anchor"
    assert rep_first["t0_promotion_reason"] == "kaggle_first_verified_public_lb_anchor_no_prior_t0_lb"
    assert rep_first["local_vs_lb_divergence"] is False

    # Test 1b (Direct-Zip non-winner match): Build sealed sibling run with TWO scored submissions:
    #   - non-winner `t0_prev_cand` (LB = 0.950, matching r_curr's T0 entry_sha256)
    #   - winner `sib_winner` (LB = 0.700, lower/different score)
    # Verify r_curr reads 0.950 from the matched NON-WINNER record (NEVER winner's 0.700!) -> regressed vs 0.84!
    sr_sib, r_sib, t0_sib, sib_winner = _build_synthetic_kaggle_run(tmp_path / "mf1_sib_src")
    sib_dest = sr / "gen2-synth-kag-r0"
    shutil.copytree(sr_sib / r_sib, sib_dest)
    sib_rp = Path(json.loads((sib_dest / "RUN.json").read_text())["run_path"])
    sib_fc = json.loads((sib_dest / "host/FINAL_CLOSEOUT.json").read_text())
    sib_fc["submissions"][0]["phase"] = "scored"
    sib_fc["submissions"][0]["public_score"] = 0.700  # Winner score is 0.700!
    # Add a second promoted artifact `cand-nonwin` with distinct ZIP entry SHA and LB = 0.950
    nw_dir = sib_dest / "host/promoted/cand-nonwin"
    nw_dir.mkdir(parents=True, exist_ok=True)
    nw_entry = nw_dir / "submission.zip"
    nw_entry.write_bytes(b"distinct-non-winner-zip-bytes-for-mf1")
    nw_entry_sha = hashlib.sha256(nw_entry.read_bytes()).hexdigest()
    nw_bundle_sha = recompute_host_artifact_hash(nw_dir)
    (sib_dest / "host/eval/cand-nonwin.json").write_text(
        json.dumps(
            {
                "candidate_id": "cand-nonwin",
                "identity": {
                    "kind": "directory",
                    "entry": "submission.zip",
                    "sha256": nw_bundle_sha,
                    "entry_sha256": nw_entry_sha,
                },
            }
        ),
        encoding="utf-8",
    )
    sib_fc["submissions"].append(
        {
            "id": "sub-nonwin-01",
            "candidate_id": "cand-nonwin",
            "action": "mid",
            "phase": "scored",
            "public_score": 0.950,
            "artifact_sha": nw_entry_sha,
        }
    )
    for p in (sib_dest / "host/FINAL_CLOSEOUT.json", sib_rp / "FINAL_CLOSEOUT.json"):
        p.write_text(json.dumps(sib_fc), encoding="utf-8")
    for p in (sib_dest / "host/DELIVERY.json", sib_rp / "DELIVERY.json"):
        d = json.loads(p.read_text())
        d["closeout"] = sib_fc
        p.write_text(json.dumps(d), encoding="utf-8")

    # Point r_curr's Direct-Zip T0 entry_sha256 to `nw_entry_sha`
    rj = json.loads(rj_p.read_text())
    rj["t0"]["identity"]["entry_sha256"] = nw_entry_sha
    rj_p.write_text(json.dumps(rj), encoding="utf-8")

    out_reg = tmp_path / "out_regressed_nonwin"
    rep_reg = run_u_local(r_curr, output_dir=out_reg, state_root=sr, expected_lane="live")
    assert rep_reg["t0_promotion_action"] == "pending_calibration"
    assert rep_reg["t0_promotion_reason"] == "kaggle_verified_public_lb_regressed_vs_prior_t0"
    assert rep_reg["public_lb_comparison_status"] == "regressed_vs_prior_t0"
    assert rep_reg["local_vs_lb_divergence"] is True
    t0_doc = json.loads((_u_payload(out_reg) / "T0_PROMOTION.json").read_text())
    assert t0_doc["prior_t0"]["public_lb_score"] == 0.950  # Read non-winner's 0.950, NOT winner's 0.700!
    assert t0_doc["prior_t0"]["public_lb_candidate_id"] == "cand-nonwin"
    assert t0_doc["prior_t0"]["public_lb_submission_id"] == "sub-nonwin-01"

    # Test 1c (Minimize direction): set non-winner prior LB = 0.800, direction="minimize"; new LB 0.84 > 0.80 -> REGRESSED!
    sib_fc["submissions"][1]["public_score"] = 0.800
    for p in (sib_dest / "host/FINAL_CLOSEOUT.json", sib_rp / "FINAL_CLOSEOUT.json"):
        p.write_text(json.dumps(sib_fc), encoding="utf-8")
    for p in (sib_dest / "host/DELIVERY.json", sib_rp / "DELIVERY.json"):
        d = json.loads(p.read_text())
        d["closeout"] = sib_fc
        p.write_text(json.dumps(d), encoding="utf-8")
    jj_p = sr / r_curr / "JUDGE.json"
    jj = json.loads(jj_p.read_text())
    jj["kaggle"]["direction"] = "minimize"
    jj_p.write_text(json.dumps(jj), encoding="utf-8")
    rj["direction"] = -1
    rj_p.write_text(json.dumps(rj), encoding="utf-8")
    out_min = tmp_path / "out_minimize_reg"
    rep_min = run_u_local(r_curr, output_dir=out_min, state_root=sr, expected_lane="live")
    assert rep_min["t0_promotion_action"] == "pending_calibration"
    assert rep_min["public_lb_comparison_status"] == "regressed_vs_prior_t0"
    assert rep_min["local_vs_lb_divergence"] is True

    # Test 1d (Type C entry-SHA collision guard): switch BOTH runs to Type C (`direct_zip: None`) with bundle SHA;
    # when ONLY entry_sha256 matches (different bundle sha256), MUST NOT match! When bundle sha256 matches, MUST match!
    jj["kaggle"]["direct_zip"] = None
    jj["kaggle"]["direction"] = 1
    jj_p.write_text(json.dumps(jj), encoding="utf-8")
    sib_jj_p = sib_dest / "JUDGE.json"
    sib_jj = json.loads(sib_jj_p.read_text())
    sib_jj["kaggle"]["direct_zip"] = None
    sib_jj_p.write_text(json.dumps(sib_jj), encoding="utf-8")
    sib_fc["submissions"][1]["artifact_sha"] = nw_bundle_sha
    sib_fc["submissions"][1]["public_score"] = 0.950
    for p in (sib_dest / "host/FINAL_CLOSEOUT.json", sib_rp / "FINAL_CLOSEOUT.json"):
        p.write_text(json.dumps(sib_fc), encoding="utf-8")
    for p in (sib_dest / "host/DELIVERY.json", sib_rp / "DELIVERY.json"):
        d = json.loads(p.read_text())
        d["closeout"] = sib_fc
        p.write_text(json.dumps(d), encoding="utf-8")

    # Entry SHA matches `nw_entry_sha` (or `nw_bundle_sha`), but bundle SHA is different -> NO MATCH!
    rj["direction"] = 1
    rj["t0"]["identity"]["sha256"] = "11112222" * 8
    rj["t0"]["identity"]["entry_sha256"] = nw_bundle_sha
    rj_p.write_text(json.dumps(rj), encoding="utf-8")
    out_tc_no = tmp_path / "out_tc_nomatch"
    rep_tc_no = run_u_local(r_curr, output_dir=out_tc_no, state_root=sr, expected_lane="live")
    assert rep_tc_no["public_lb_comparison_status"] == "first_verified_lb_anchor"

    # Full bundle SHA matches `nw_bundle_sha` -> MATCHES 0.950 -> regressed!
    rj["t0"]["identity"]["sha256"] = nw_bundle_sha
    rj_p.write_text(json.dumps(rj), encoding="utf-8")
    out_tc_yes = tmp_path / "out_tc_match"
    rep_tc_yes = run_u_local(r_curr, output_dir=out_tc_yes, state_root=sr, expected_lane="live")
    assert rep_tc_yes["t0_promotion_action"] == "pending_calibration"
    assert rep_tc_yes["public_lb_comparison_status"] == "regressed_vs_prior_t0"
    assert rep_tc_yes["local_vs_lb_divergence"] is True

    # Test 1e: Missing competition name -> fail closed (never matches sibling!)
    jj["kaggle"]["competition"] = ""
    jj_p.write_text(json.dumps(jj), encoding="utf-8")
    out_nocomp = tmp_path / "out_no_comp"
    rep_nc = run_u_local(r_curr, output_dir=out_nocomp, state_root=sr, expected_lane="live")
    assert rep_nc["public_lb_comparison_status"] == "first_verified_lb_anchor"
