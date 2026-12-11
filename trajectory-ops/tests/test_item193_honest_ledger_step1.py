"""Item #193 Step 1 regression & contract tests:
- Schemas: stable pair_id, eligibility_status / stale_ruler_invalidated, RM freeze active-only filter, ruler-alert-v1
- Pipeline: fail-closed L2 eval_pairs admission, 1e-6 pseudo-threshold rejection, idempotent quarantine-pairs CLI
- U-Local: honest rendering on local_vs_lb_divergence / pending_calibration / external_noise_band inconclusive (G5 green)
- Auto-Housekeeper: late-receipt idempotent re-projection (active-round snapshot safe) & Rule 0 safe ruler_alert.json
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import stat
from typing import Any

from trajectory_ops.auto_housekeeper import (
    compute_ruler_alert_id,
    emit_ruler_alert,
    run_housekeeper_tick,
)
from trajectory_ops.cli import main as cli_main
from trajectory_ops.common import sha256_file
from trajectory_ops.pipeline import build_stage_b_pipeline, quarantine_eval_pairs
from trajectory_ops.receipts import recompute_host_artifact_hash
from trajectory_ops.rule0 import RULE0_CONFIG_SCHEMA_VERSION
from trajectory_ops.schemas import (
    compute_max_disjoint_evidence_units,
    compute_stable_eval_pair_id,
    evaluate_rm_freeze_status,
    filter_active_eval_pairs,
    is_eval_pair_active,
    validate_eval_pair,
    validate_ruler_alert,
)
from trajectory_ops.u_local import run_u_local

from tests.test_g1_sidecar import FakeWorkerTransport
from tests.test_stage_b_schemas_rule0_pipeline import _make_valid_eval_pair
from tests.test_u_local_g5_g6 import _build_synthetic_kaggle_run


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_parent_session(run_path: Path, eval_ids: list[str]) -> None:
    sess = run_path / "trajectory/pi-session.jsonl"
    sess.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        {"type": "session", "id": "sess-item193-01"},
        {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "Run evaluation"}]}},
        {"type": "message", "message": {"role": "assistant", "content": [{"type": "text", "text": "Compare " + " ".join(eval_ids)}]}},
        {"type": "message", "message": {"role": "toolResult", "toolName": "rsi_eval", "content": [{"type": "text", "text": f"scored {eval_ids[-1]}"}]}},
    ]
    sess.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")


def test_schemas_stable_pair_id_quarantine_filtering_and_ruler_alert_contract() -> None:
    ruler_id = "ruler-v1-" + ("a" * 64)
    pid1 = compute_stable_eval_pair_id("run-1", ruler_id, "e-ch", "e-rj")
    pid2 = compute_stable_eval_pair_id("run-1", ruler_id, "e-ch", "e-rj")
    pid3 = compute_stable_eval_pair_id("run-1", ruler_id, "e-rj", "e-ch")
    assert pid1 == pid2 and pid1.startswith("pair-") and len(pid1) == len("pair-") + 16
    assert pid1 != pid3

    # Backwards compatible active pair (no eligibility_status key)
    p_legacy = _make_valid_eval_pair(0, "a" * 32, "b" * 32)
    assert validate_eval_pair(p_legacy) == []
    assert is_eval_pair_active(p_legacy) is True

    # Quarantined & stale_ruler_invalidated pairs remain schema-valid, yet skipped by RM/disjoint consumers!
    p_quar = {
        **_make_valid_eval_pair(1, "c" * 32, "d" * 32),
        "eligibility_status": "quarantined",
        "quarantine_reason": "local_vs_lb_divergence;pseudo_threshold_1e6_uncalibrated",
    }
    p_stale = {
        **_make_valid_eval_pair(2, "e" * 32, "f" * 32),
        "eligibility_status": "stale_ruler_invalidated",
        "quarantine_reason": "stale_ruler_invalidated",
        "ruler_status": "stale_ruler_invalidated",
        "stale_ruler_invalidated": True,
    }
    assert validate_eval_pair(p_quar) == []
    assert validate_eval_pair(p_stale) == []
    assert is_eval_pair_active(p_quar) is False
    assert is_eval_pair_active(p_stale) is False
    assert len(filter_active_eval_pairs([p_legacy, p_quar, p_stale])) == 1

    units = compute_max_disjoint_evidence_units([p_legacy, p_quar, p_stale])
    assert units["valid_pair_count"] == 1
    assert units["disjoint_evidence_units"] == 1

    rm = evaluate_rm_freeze_status([p_legacy, p_quar, p_stale])
    assert rm["total_input_pairs"] == 3
    assert rm["valid_eval_pairs"] == 1
    assert rm["quarantined_or_invalidated_pairs"] == 2
    assert rm["disjoint_evidence_units"] == 1

    # Invalid eligibility_status enum rejected
    assert validate_eval_pair({**p_legacy, "eligibility_status": "bogus_status"})

    # ruler-alert-v1 schema validation
    valid_alert = {
        "schema_version": "ruler-alert-v1",
        "alert_id": compute_ruler_alert_id("kaggle", "comp-x", "run-1", ruler_id, "local_vs_lb_divergence"),
        "created_at": "2026-12-09T09:00:00Z",
        "lane": "kaggle",
        "task": "comp-x",
        "run_id": "run-1",
        "ruler_id": ruler_id,
        "ruler_sha256": "b" * 64,
        "reason": "local_vs_lb_divergence",
        "status": "open",
        "summary": "Local dev improved while verified external LB regressed.",
        "evidence": {
            "t0_promotion_path": "/tmp/T0_PROMOTION.json",
            "eval_receipts_paths": ["/tmp/FINAL_CLOSEOUT.json"],
            "external_lb_anchors": [{"eval_id": "e-1", "dev_score": 0.85, "external_score": 0.80}],
            "candidate_artifacts_root": "/tmp/promoted",
        },
    }
    assert validate_ruler_alert(valid_alert) == []
    assert validate_ruler_alert({**valid_alert, "reason": "not_in_contract"})
    assert validate_ruler_alert({**valid_alert, "unexpected_key": 1})


def test_pipeline_l2_fail_closed_divergence_pending_and_1e6_noise_floor(tmp_path: Path) -> None:
    sr, rid, t0_eid, best_eid = _build_synthetic_kaggle_run(tmp_path / "base")
    run_path = Path(json.loads((sr / rid / "RUN.json").read_text())["run_path"])
    _write_parent_session(run_path, [t0_eid, best_eid])

    r0_cfg = tmp_path / "r0_live.json"
    _write_json(r0_cfg, {"schema": RULE0_CONFIG_SCHEMA_VERSION, "lane": "live", "terms": ["synthetic-deny-term"]})
    u_root = tmp_path / "u_local"

    # Case 1: Missing T0_PROMOTION.json -> fail-closed (0 pairs)
    sb_missing = build_stage_b_pipeline(
        [rid],
        lane="live",
        output_root=tmp_path / "out_missing",
        state_root=sr,
        u_local_root=u_root,
        rule0_config_path=r0_cfg,
        dry_run=True,
    )
    assert sb_missing["rm_freeze_status"]["valid_eval_pairs"] == 0
    assert sb_missing["eval_pair_audit"]["skipped_runs_by_reason"]["missing_t0_promotion"] == 1

    # Case 2: T0_PROMOTION pending_calibration + local_vs_lb_divergence -> fail-closed (0 pairs)
    _write_json(
        u_root / rid / "T0_PROMOTION.json",
        {
            "run_id": rid,
            "action": "pending_calibration",
            "local_vs_lb_divergence": True,
            "effective_threshold": 0.001,
            "min_effect": 0.001,
            "epsilon_dev": 0.001,
        },
    )
    sb_div = build_stage_b_pipeline(
        [rid],
        lane="live",
        output_root=tmp_path / "out_div",
        state_root=sr,
        u_local_root=u_root,
        rule0_config_path=r0_cfg,
        dry_run=True,
    )
    assert sb_div["rm_freeze_status"]["valid_eval_pairs"] == 0
    assert sb_div["eval_pair_audit"]["skipped_runs_by_reason"]["local_vs_lb_divergence"] == 1
    assert sb_div["eval_pair_audit"]["skipped_runs_by_reason"]["promotion_action_pending_calibration"] == 1

    # Case 3: Promoted T0_PROMOTION, yet 1e-6 pseudo-threshold (no exact_zero_noise_official) -> conservatively rejected!
    jj_p = sr / rid / "JUDGE.json"
    jj = json.loads(jj_p.read_text())
    jj["kaggle"]["min_effect"] = 1e-6
    _write_json(jj_p, jj)
    _write_json(
        u_root / rid / "T0_PROMOTION.json",
        {
            "run_id": rid,
            "action": "promote",
            "local_vs_lb_divergence": False,
            "effective_threshold": 1e-6,
            "min_effect": 1e-6,
            "epsilon_dev": 1e-6,
        },
    )
    sb_1e6 = build_stage_b_pipeline(
        [rid],
        lane="live",
        output_root=tmp_path / "out_1e6",
        state_root=sr,
        u_local_root=u_root,
        rule0_config_path=r0_cfg,
        dry_run=True,
    )
    assert sb_1e6["rm_freeze_status"]["valid_eval_pairs"] == 0
    assert sb_1e6["eval_pair_audit"]["skipped_runs_by_reason"]["pseudo_threshold_1e6_uncalibrated"] == 1

    # Case 4: Explicit exact_zero_noise_official=True allows 1e-6 promoted run
    _write_json(
        u_root / rid / "T0_PROMOTION.json",
        {
            "run_id": rid,
            "action": "promote",
            "local_vs_lb_divergence": False,
            "effective_threshold": 1e-6,
            "min_effect": 1e-6,
            "epsilon_dev": 1e-6,
            "exact_zero_noise_official": True,
        },
    )
    sb_exact = build_stage_b_pipeline(
        [rid],
        lane="live",
        output_root=tmp_path / "out_exact",
        state_root=sr,
        u_local_root=u_root,
        rule0_config_path=r0_cfg,
        dry_run=True,
    )
    assert sb_exact["rm_freeze_status"]["valid_eval_pairs"] == 1

    # Case 5: Valid empirical noise floor (0.005) + promoted T0_PROMOTION -> exports 1 active pair with stable pair_id
    jj["kaggle"]["min_effect"] = 0.005
    _write_json(jj_p, jj)
    _write_json(
        u_root / rid / "T0_PROMOTION.json",
        {
            "run_id": rid,
            "action": "promote",
            "local_vs_lb_divergence": False,
            "effective_threshold": 0.005,
            "min_effect": 0.005,
            "epsilon_dev": 0.005,
        },
    )
    out_ok = tmp_path / "out_ok"
    sb_ok = build_stage_b_pipeline(
        [rid],
        lane="live",
        output_root=out_ok,
        state_root=sr,
        u_local_root=u_root,
        rule0_config_path=r0_cfg,
    )
    assert sb_ok["rm_freeze_status"]["valid_eval_pairs"] == 1
    exported = [json.loads(ln) for ln in (out_ok / "l2/live/eval_pairs.jsonl").read_text().splitlines() if ln.strip()]
    assert len(exported) == 1
    assert exported[0]["eligibility_status"] == "active"
    assert exported[0]["pair_id"] == compute_stable_eval_pair_id(
        rid, exported[0]["ruler_id"], exported[0]["chosen"]["eval_id"], exported[0]["rejected"]["eval_id"]
    )


def test_quarantine_pairs_idempotent_non_destructive_and_r16b_three_rows(tmp_path: Path) -> None:
    u_root = tmp_path / "stage_b/u_local"
    r16b_id = "gen2-quantum-r16b-synth"
    good_id = "gen2-promoted-synth"
    r16b_ruler = "ruler-v1-" + ("b" * 64)
    good_ruler = "ruler-v1-" + ("c" * 64)

    _write_json(
        u_root / r16b_id / "T0_PROMOTION.json",
        {
            "run_id": r16b_id,
            "action": "pending_calibration",
            "local_vs_lb_divergence": True,
            "effective_threshold": 1e-6,
            "min_effect": 1e-6,
            "epsilon_dev": 1e-6,
        },
    )
    _write_json(
        u_root / good_id / "T0_PROMOTION.json",
        {
            "run_id": good_id,
            "action": "promote",
            "local_vs_lb_divergence": False,
            "effective_threshold": 0.005,
            "min_effect": 0.005,
            "epsilon_dev": 0.005,
        },
    )

    def _r16b_pair(idx: int, ch_id: str, ch_sha: str, ch_sc: float, rj_id: str, rj_sha: str, rj_sc: float) -> dict[str, Any]:
        p = _make_valid_eval_pair(idx, ch_sha, rj_sha, score_a=ch_sc, score_b=rj_sc)
        p["ruler_id"] = r16b_ruler
        p["threshold_used"] = 1e-6
        p["chosen"]["eval_id"] = ch_id
        p["chosen"]["run_id"] = r16b_id
        p["rejected"]["eval_id"] = rj_id
        p["rejected"]["run_id"] = r16b_id
        p["proof"] = [f"ev:eval/{ch_id}", f"ev:eval/{rj_id}"]
        return p

    # Three R16b pairs (T1>T0, T1>D1, D1>T0) + one valid promoted pair
    p_good = _make_valid_eval_pair(0, "1" * 32, "2" * 32, score_a=0.90, score_b=0.80)
    p_good["ruler_id"] = good_ruler
    p_good["threshold_used"] = 0.005
    p_good["chosen"]["run_id"] = good_id
    p_good["rejected"]["run_id"] = good_id

    r16b_pairs = [
        _r16b_pair(1, "e-t1", "a" * 32, 33.714928, "e-t0", "b" * 32, 33.695699),
        _r16b_pair(2, "e-t1", "a" * 32, 33.714928, "e-d1", "c" * 32, 33.713141),
        _r16b_pair(3, "e-d1", "c" * 32, 33.713141, "e-t0", "b" * 32, 33.695699),
    ]
    pairs_file = tmp_path / "stage_b/l2/live/eval_pairs.jsonl"
    pairs_file.parent.mkdir(parents=True, exist_ok=True)
    pairs_file.write_text("\n".join(json.dumps(p) for p in [p_good, *r16b_pairs]) + "\n", encoding="utf-8")

    # Run CLI quarantine-pairs first time
    rc1 = cli_main(["quarantine-pairs", "--eval-pairs", str(pairs_file), "--u-local-root", str(u_root)])
    assert rc1 == 0
    rows_after_1 = [json.loads(ln) for ln in pairs_file.read_text().splitlines() if ln.strip()]
    assert len(rows_after_1) == 4  # Non-destructive: 0 rows deleted!
    assert is_eval_pair_active(rows_after_1[0]) is True
    for r in rows_after_1[1:]:
        assert validate_eval_pair(r) == []
        assert r["eligibility_status"] == "quarantined"
        assert "local_vs_lb_divergence" in r["quarantine_reason"]
        assert "promotion_action_pending_calibration" in r["quarantine_reason"]
        assert "pseudo_threshold_1e6_uncalibrated" in r["quarantine_reason"]
        assert is_eval_pair_active(r) is False

    # Downstream RM gate skips all 3 quarantined R16b pairs, keeping only the 1 valid promoted pair
    rm = evaluate_rm_freeze_status(rows_after_1)
    assert rm["valid_eval_pairs"] == 1
    assert rm["quarantined_or_invalidated_pairs"] == 3

    # Second call is strictly idempotent (newly_quarantined == 0, byte-identical!)
    bytes_after_1 = pairs_file.read_bytes()
    rep2 = quarantine_eval_pairs(pairs_file, u_local_root=u_root)
    assert rep2["newly_quarantined"] == 0
    assert rep2["already_quarantined"] == 3
    assert rep2["active_pairs"] == 1
    assert pairs_file.read_bytes() == bytes_after_1

    # Explicit ruler invalidation marks good_ruler pair as stale_ruler_invalidated
    rep3 = quarantine_eval_pairs(pairs_file, u_local_root=u_root, invalidated_ruler_ids=[good_ruler])
    assert rep3["newly_quarantined"] == 1
    rows_after_3 = [json.loads(ln) for ln in pairs_file.read_text().splitlines() if ln.strip()]
    assert rows_after_3[0]["eligibility_status"] == "stale_ruler_invalidated"
    assert rows_after_3[0]["stale_ruler_invalidated"] is True
    assert evaluate_rm_freeze_status(rows_after_3)["valid_eval_pairs"] == 0


def _build_diverged_or_inconclusive_kaggle_pair(
    tmp_path: Path,
    *,
    prior_lb: float,
    curr_lb: float,
    external_noise_band: float | None = None,
) -> tuple[Path, str]:
    sr, r_curr, _t0_curr, _best_curr = _build_synthetic_kaggle_run(tmp_path / "curr")
    curr_rp = Path(json.loads((sr / r_curr / "RUN.json").read_text())["run_path"])
    if external_noise_band is not None:
        jj_p = sr / r_curr / "JUDGE.json"
        jj = json.loads(jj_p.read_text())
        jj["kaggle"]["external_noise_band"] = external_noise_band
        _write_json(jj_p, jj)

    curr_fc = json.loads((sr / r_curr / "host/FINAL_CLOSEOUT.json").read_text())
    curr_fc["submissions"][0]["phase"] = "scored"
    curr_fc["submissions"][0]["public_score"] = curr_lb
    curr_fc["winner_public_lb"]["public_lb_verified"]["score"] = curr_lb
    for p in (sr / r_curr / "host/FINAL_CLOSEOUT.json", curr_rp / "FINAL_CLOSEOUT.json"):
        _write_json(p, curr_fc)
    for p in (sr / r_curr / "host/DELIVERY.json", curr_rp / "DELIVERY.json"):
        d = json.loads(p.read_text())
        d["closeout"] = curr_fc
        _write_json(p, d)

    # Build sealed sibling run providing verified prior_t0 Public LB matching r_curr T0 entry_sha256
    sr_sib, r_sib, _t0_sib, _sib_best = _build_synthetic_kaggle_run(tmp_path / "sib")
    sib_dest = sr / "gen2-synth-kag-r0"
    shutil.copytree(sr_sib / r_sib, sib_dest)
    sib_rj_doc = json.loads((sib_dest / "RUN.json").read_text())
    sib_rj_doc["run_id"] = "gen2-synth-kag-r0"
    _write_json(sib_dest / "RUN.json", sib_rj_doc)
    sib_rp = Path(sib_rj_doc["run_path"])
    rj_curr = json.loads((sr / r_curr / "RUN.json").read_text())
    t0_entry_sha = rj_curr["t0"]["identity"]["entry_sha256"]

    # Match exact bytes of r_curr T0 promoted entry in sibling run
    t0_eid_curr = rj_curr["t0"]["id"]
    t0_bytes = (sr / r_curr / "host/promoted" / t0_eid_curr / "sub.csv").read_bytes()
    sib_cand_dir = sib_dest / "host/promoted/cand-t0-prev"
    sib_cand_dir.mkdir(parents=True, exist_ok=True)
    sib_entry = sib_cand_dir / "sub.csv"
    sib_entry.write_bytes(t0_bytes)
    assert sha256_file(sib_entry) == t0_entry_sha
    _write_json(
        sib_dest / "host/eval/cand-t0-prev.json",
        {
            "candidate_id": "cand-t0-prev",
            "identity": {
                "kind": "file",
                "entry": "sub.csv",
                "sha256": recompute_host_artifact_hash(sib_entry),
                "entry_sha256": t0_entry_sha,
            },
        },
    )
    sib_fc = json.loads((sib_dest / "host/FINAL_CLOSEOUT.json").read_text())
    sib_fc["submissions"][0]["phase"] = "scored"
    sib_fc["submissions"][0]["public_score"] = prior_lb + 0.01
    sib_fc["winner_public_lb"]["public_lb_verified"]["score"] = prior_lb + 0.01
    sib_fc["submissions"].append(
        {
            "id": "sub-prior-t0",
            "candidate_id": "cand-t0-prev",
            "action": "mid",
            "phase": "scored",
            "public_score": prior_lb,
            "artifact_sha": t0_entry_sha,
        }
    )
    for p in (sib_dest / "host/FINAL_CLOSEOUT.json", sib_rp / "FINAL_CLOSEOUT.json"):
        _write_json(p, sib_fc)
    for p in (sib_dest / "host/DELIVERY.json", sib_rp / "DELIVERY.json"):
        d = json.loads(p.read_text())
        d["closeout"] = sib_fc
        _write_json(p, d)

    return sr, r_curr


def test_ulocal_honest_brief_and_tree_on_divergence_and_inconclusive_noise_band(tmp_path: Path) -> None:
    # Case A: Local dev improved (0.80 -> 0.85), external LB regressed (0.90 -> 0.84) -> local_vs_lb_divergence!
    sr_div, rid_div = _build_diverged_or_inconclusive_kaggle_pair(tmp_path / "div", prior_lb=0.90, curr_lb=0.84)
    out_div = tmp_path / "out_div"
    rep_div = run_u_local(rid_div, output_dir=out_div, state_root=sr_div, expected_lane="live")
    assert rep_div["status"] == "ok"
    assert rep_div["local_vs_lb_divergence"] is True
    assert rep_div["t0_promotion_action"] == "pending_calibration"
    assert rep_div["g5_verification"]["ok"] is True
    assert rep_div["g5_verification"]["strategy_hit_count"] == 0
    assert rep_div["tree_g5_verification"]["ok"] is True
    assert rep_div["tree_g5_verification"]["strategy_hit_count"] == 0
    assert isinstance(rep_div.get("external_receipt_digest"), str) and len(rep_div["external_receipt_digest"]) == 64

    brief_div = (out_div / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8")
    tree_div = (out_div / "TREE_NEXT.md").read_text(encoding="utf-8")
    assert "Verified Evaluation Lineage" not in brief_div
    assert "## 已验证评测谱系" not in brief_div
    assert "## 未校准本地评测记录（存在内外榜分歧）" in brief_div
    assert "| eval_id | state | local_dev_score | seal_seat | external_receipt_score | delivery_ready | provenance_run_id |" in brief_div
    assert "delta_vs_t0" not in brief_div
    assert "winner_id:" not in brief_div
    assert "winner_public_lb_score:" not in brief_div
    assert "closeout_candidate_id:" in brief_div
    assert "closeout_external_lb_score: `0.840000`" in brief_div
    assert "prior_t0_external_lb_score: `0.900000`" in brief_div

    assert "## 已验证节点" not in tree_div
    assert "## 未校准候选记录（存在内外榜分歧，撤除本地名次）" in tree_div
    assert "rank=" not in tree_div
    assert "local_dev_score=" in tree_div and "seal_seat=" in tree_div and "external_receipt_score=" in tree_div

    # Case B: External LB diff (-0.002) within recorded external_noise_band (0.005) -> inconclusive!
    sr_inc, rid_inc = _build_diverged_or_inconclusive_kaggle_pair(
        tmp_path / "inc", prior_lb=0.842, curr_lb=0.840, external_noise_band=0.005
    )
    out_inc = tmp_path / "out_inc"
    rep_inc = run_u_local(rid_inc, output_dir=out_inc, state_root=sr_inc, expected_lane="live")
    assert rep_inc["status"] == "ok"
    assert rep_inc["local_vs_lb_divergence"] is False
    assert rep_inc["t0_promotion_action"] == "pending_calibration"
    assert rep_inc["public_lb_comparison_status"] == "inconclusive"
    assert rep_inc["g5_verification"]["ok"] is True
    assert rep_inc["tree_g5_verification"]["ok"] is True

    brief_inc = (out_inc / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8")
    tree_inc = (out_inc / "TREE_NEXT.md").read_text(encoding="utf-8")
    assert "inconclusive" in brief_inc
    assert "## 已验证评测谱系" not in brief_inc
    assert "winner_id:" not in brief_inc
    assert "inconclusive" in tree_inc
    assert "rank=" not in tree_inc


def test_housekeeper_late_receipt_reprojection_active_round_safety_and_ruler_alerts(tmp_path: Path) -> None:
    sr, r_curr = _build_diverged_or_inconclusive_kaggle_pair(tmp_path / "hk", prior_lb=0.90, curr_lb=0.84)
    curr_rp = Path(json.loads((sr / r_curr / "RUN.json").read_text())["run_path"])
    # Start WITHOUT verified public LB (simulate LB not arrived yet at closeout time)
    fc_init = json.loads((sr / r_curr / "host/FINAL_CLOSEOUT.json").read_text())
    fc_init["winner_public_lb"] = {}
    fc_init["submissions"][0]["public_score"] = None
    fc_init["submissions"][0]["phase"] = "pending"
    for p in (sr / r_curr / "host/FINAL_CLOSEOUT.json", curr_rp / "FINAL_CLOSEOUT.json"):
        _write_json(p, fc_init)
    for p in (sr / r_curr / "host/DELIVERY.json", curr_rp / "DELIVERY.json"):
        d = json.loads(p.read_text())
        d["closeout"] = fc_init
        _write_json(p, d)

    # Set scratch paths on both sealed runs so sidecar discover_runs marks them verified_exited
    scratch_root = tmp_path / "scratch"
    for rid_s in ("gen2-synth-kag-r0", r_curr):
        sdir = scratch_root / f"gen2-{rid_s}"
        sdir.mkdir(parents=True, exist_ok=True)
        rj_p = sr / rid_s / "RUN.json"
        rj_d = json.loads(rj_p.read_text())
        rj_d["scratch"] = str(sdir)
        _write_json(rj_p, rj_d)
        rp_s = Path(rj_d["run_path"])
        (rp_s / "trajectory").mkdir(parents=True, exist_ok=True)
        (rp_s / "trajectory/NOTES.md").write_text("# Notes\n\n## M1\n- Added clean baseline feature.\n", encoding="utf-8")

    lake = tmp_path / "lake"
    tx = FakeWorkerTransport(running_by_host={"gpu16": set()})

    # Tick 1: Initial U-Local completes (no LB yet -> pending_calibration, 0 alerts)
    st1 = run_housekeeper_tick(
        lane="live",
        state_root=sr,
        live_lake_root=lake,
        transport=tx,
        worker_hosts=("gpu16",),
        allowed_scratch_roots=(scratch_root,),
        process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
    )
    assert st1["status"] == "ok"
    assert st1["u_local_processed_count"] == 2  # r0 + r_curr
    assert st1["ruler_alerts_emitted_count"] == 0

    # Tick 2: Unchanged receipts -> strictly idempotent (0 U-Local runs)
    st2 = run_housekeeper_tick(
        lane="live",
        state_root=sr,
        live_lake_root=lake,
        transport=tx,
        worker_hosts=("gpu16",),
        allowed_scratch_roots=(scratch_root,),
        process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
    )
    assert st2["status"] == "ok"
    assert st2["u_local_processed_count"] == 0

    # Now a LATE public LB receipt arrives showing regression (0.84 vs prior T0 0.90)!
    u_dir_curr = lake / "stage_b/u_local" / r_curr
    orig_brief_bytes = (u_dir_curr / "DEV_BRIEF_NEXT.md").read_bytes()
    orig_t0p_bytes = (u_dir_curr / "T0_PROMOTION.json").read_bytes()

    fc_late = json.loads((sr / r_curr / "host/FINAL_CLOSEOUT.json").read_text())
    fc_late["submissions"][0]["phase"] = "scored"
    fc_late["submissions"][0]["public_score"] = 0.84
    fc_late["winner_public_lb"] = {
        "public_lb_verified": {"score": 0.84, "artifact_sha": fc_late["submissions"][0]["artifact_sha"]}
    }
    for p in (sr / r_curr / "host/FINAL_CLOSEOUT.json", curr_rp / "FINAL_CLOSEOUT.json"):
        _write_json(p, fc_late)
    for p in (sr / r_curr / "host/DELIVERY.json", curr_rp / "DELIVERY.json"):
        d = json.loads(p.read_text())
        d["closeout"] = fc_late
        _write_json(p, d)

    # Plant an ACTIVE running round that mounts `u_dir_curr` as its read-only input snapshot!
    active_rid = "gen2-active-next-round"
    _write_json(
        sr / active_rid / "RUN.json",
        {
            "run_id": active_rid,
            "run_path": str(tmp_path / "runs" / active_rid),
            "host": "gpu16",
            "phase": "running",
            "box_stopped": False,
            "writer_exited_at": None,
            "resumed_from": {"prior_run_id": r_curr},
        },
    )
    _write_json(
        sr / active_rid / "JUDGE.json",
        {"task": "kaggle", "kaggle": {"competition": "synth-comp-alpha", "readonly": {"prior_u": str(u_dir_curr)}}},
    )

    # Tick 3 (active round running): MUST NOT overwrite `u_dir_curr` in place; writes isolated re-projection + emits ruler_alert.json!
    st3 = run_housekeeper_tick(
        lane="live",
        state_root=sr,
        live_lake_root=lake,
        transport=tx,
        worker_hosts=("gpu16",),
        allowed_scratch_roots=(scratch_root,),
        process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
    )
    assert st3["status"] == "ok"
    assert st3["u_local_reprojected_count"] == 1
    assert st3["u_local_processed"][0]["isolated_reprojection"] is True
    assert (u_dir_curr / "DEV_BRIEF_NEXT.md").read_bytes() == orig_brief_bytes  # Active round snapshot untouched!
    assert (u_dir_curr / "T0_PROMOTION.json").read_bytes() == orig_t0p_bytes

    reproj_rev = st3["u_local_processed"][0]["reprojection_rev"]
    iso_dir = lake / "stage_b/u_local/_reprojections" / r_curr / reproj_rev
    assert (iso_dir / "T0_PROMOTION.json").is_file()
    iso_t0p = json.loads((iso_dir / "T0_PROMOTION.json").read_text())
    assert iso_t0p["local_vs_lb_divergence"] is True

    # Verify ruler_alert.json contract, permissions (0700 / 0600), and evidence anchors
    assert st3["ruler_alerts_emitted_count"] == 1
    alerts_dir = lake / "alerts"
    assert stat.S_IMODE(alerts_dir.stat().st_mode) == 0o700
    alert_files = list(alerts_dir.glob("ra-*.json"))
    assert len(alert_files) == 1
    assert stat.S_IMODE(alert_files[0].stat().st_mode) == 0o600
    alert_doc = json.loads(alert_files[0].read_text(encoding="utf-8"))
    assert validate_ruler_alert(alert_doc) == []
    assert alert_doc["schema_version"] == "ruler-alert-v1"
    assert alert_doc["lane"] == "kaggle"
    assert alert_doc["task"] == "synth-comp-alpha"
    assert alert_doc["run_id"] == r_curr
    assert alert_doc["reason"] == "local_vs_lb_divergence"
    assert alert_doc["status"] == "open"
    assert len(alert_doc["evidence"]["external_lb_anchors"]) == 2
    assert alert_doc["evidence"]["t0_promotion_path"] is not None

    # Tick 4 (still active): idempotent — 0 re-projections, 0 duplicate alert rewrites!
    orig_alert_bytes = alert_files[0].read_bytes()
    st4 = run_housekeeper_tick(
        lane="live",
        state_root=sr,
        live_lake_root=lake,
        transport=tx,
        worker_hosts=("gpu16",),
        allowed_scratch_roots=(scratch_root,),
        process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
    )
    assert st4["u_local_processed_count"] == 0
    assert st4["ruler_alerts_emitted_count"] == 0
    assert st4["ruler_alerts_skipped_existing_count"] == 1
    assert alert_files[0].read_bytes() == orig_alert_bytes

    # Mark alert as `proposed` (simulating Step 2 E-Agent pickup) -> MUST NOT overwrite back to `open`!
    alert_doc["status"] = "proposed"
    _write_json(alert_files[0], alert_doc)
    # Remove active round so live in-place atomic re-projection now runs on `u_dir_curr`
    shutil.rmtree(sr / active_rid)

    st5 = run_housekeeper_tick(
        lane="live",
        state_root=sr,
        live_lake_root=lake,
        transport=tx,
        worker_hosts=("gpu16",),
        allowed_scratch_roots=(scratch_root,),
        process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
    )
    assert st5["status"] == "ok"
    assert st5["u_local_reprojected_count"] == 1
    assert st5["u_local_processed"][0]["isolated_reprojection"] is False
    updated_t0p = json.loads((u_dir_curr / "T0_PROMOTION.json").read_text())
    assert updated_t0p["local_vs_lb_divergence"] is True
    assert "## 未校准本地评测记录（存在内外榜分歧）" in (u_dir_curr / "DEV_BRIEF_NEXT.md").read_text()
    # Alert status stayed "proposed" (never reset to "open"!)
    assert json.loads(alert_files[0].read_text())["status"] == "proposed"
    assert st5["ruler_alerts_emitted_count"] == 0
    assert st5["ruler_alerts_skipped_existing_count"] == 1

    # Rule 0 protection: research lane MUST NEVER write to live alerts directory!
    res_alerts_dir = tmp_path / "rule0_live_alerts"
    res_emit = emit_ruler_alert(
        alerts_dir=res_alerts_dir,
        lane="research",
        task="rsi-dev-task",
        run_id="rsi-research-r1",
        ruler_id="ruler-v1-" + ("d" * 64),
        ruler_sha256="d" * 64,
        reason="local_vs_lb_divergence",
        summary="Research test alert must never cross Rule 0 into live alerts.",
        evidence={
            "t0_promotion_path": None,
            "eval_receipts_paths": [],
            "external_lb_anchors": [],
            "candidate_artifacts_root": None,
        },
    )
    assert res_emit["written"] is False
    assert res_emit["action"] == "suppressed_rule0_research_lane"
    assert not res_alerts_dir.exists()


def test_p1_1_stage_b_rebuild_preserves_quarantined_rows_and_never_resurrects(tmp_path: Path) -> None:
    sr, rid, t0_eid, best_eid = _build_synthetic_kaggle_run(tmp_path / "p1_1")
    run_path = Path(json.loads((sr / rid / "RUN.json").read_text())["run_path"])
    _write_parent_session(run_path, [t0_eid, best_eid])
    r0_cfg = tmp_path / "r0_live.json"
    _write_json(r0_cfg, {"schema": RULE0_CONFIG_SCHEMA_VERSION, "lane": "live", "terms": ["synth-deny"]})

    out_root = tmp_path / "stage_b"
    u_root = out_root / "u_local"
    u_rep = run_u_local(rid, output_dir=u_root / rid, state_root=sr, expected_lane="live")
    assert u_rep["status"] == "ok" and u_rep["t0_promotion_action"] == "promote"

    # Initial Stage B build exports 1 active pair for rid
    sb1 = build_stage_b_pipeline([rid], lane="live", output_root=out_root, state_root=sr, u_local_root=u_root, rule0_config_path=r0_cfg)
    assert sb1["rm_freeze_status"]["valid_eval_pairs"] == 1
    pairs_file = out_root / "l2/live/eval_pairs.jsonl"
    orig_active = json.loads(pairs_file.read_text().splitlines()[0])

    # Plant 3 quarantined R16b-structured rows + mark orig_active's exact canonical pair as quarantined!
    r16b_ruler = "ruler-v1-" + ("b" * 64)
    quar_r16b_rows = []
    for idx, (ca, cb, sa, sb_v) in enumerate(
        (("e-t1", "e-t0", 33.714928, 33.695699), ("e-t1", "e-d1", 33.714928, 33.713141), ("e-d1", "e-t0", 33.713141, 33.695699)),
        start=1,
    ):
        p = _make_valid_eval_pair(idx, f"{idx:032x}", f"{idx + 10:032x}", score_a=sa, score_b=sb_v)
        p["ruler_id"] = r16b_ruler
        p["threshold_used"] = 1e-6
        p["chosen"]["eval_id"] = ca
        p["chosen"]["run_id"] = "gen2-quantum-r16b-synth"
        p["rejected"]["eval_id"] = cb
        p["rejected"]["run_id"] = "gen2-quantum-r16b-synth"
        p["eligibility_status"] = "quarantined"
        p["quarantine_reason"] = "local_vs_lb_divergence;promotion_action_pending_calibration;pseudo_threshold_1e6_uncalibrated"
        quar_r16b_rows.append(p)

    quar_orig = {**orig_active, "eligibility_status": "quarantined", "quarantine_reason": "manual_audit_quarantine"}
    pairs_file.write_text("\n".join(json.dumps(x) for x in [*quar_r16b_rows, quar_orig]) + "\n", encoding="utf-8")

    # Rebuild Stage B: MUST preserve all 3 R16b quarantined rows AND MUST NOT resurrect quar_orig as active!
    sb2 = build_stage_b_pipeline([rid], lane="live", output_root=out_root, state_root=sr, u_local_root=u_root, rule0_config_path=r0_cfg)
    assert sb2["eval_pair_audit"]["preserved_quarantined_pairs"] == 4
    assert sb2["eval_pair_audit"]["resurrected_quarantined_blocked"] == 1
    assert sb2["rm_freeze_status"]["valid_eval_pairs"] == 0
    assert sb2["rm_freeze_status"]["quarantined_or_invalidated_pairs"] == 4

    rebuilt_rows = [json.loads(ln) for ln in pairs_file.read_text().splitlines() if ln.strip()]
    assert len(rebuilt_rows) == 4
    assert all(not is_eval_pair_active(r) for r in rebuilt_rows)
    assert sum(1 for r in rebuilt_rows if r["chosen"]["run_id"] == "gen2-quantum-r16b-synth") == 3

    # Also test: an active row whose run is later revoked to pending_calibration transitions to quarantined on rebuild (never deleted!)
    pairs_file.write_text("\n".join(json.dumps(x) for x in [*quar_r16b_rows, orig_active]) + "\n", encoding="utf-8")
    t0p_p = u_root / rid / "T0_PROMOTION.json"
    t0p = json.loads(t0p_p.read_text())
    t0p["action"] = "pending_calibration"
    t0p["local_vs_lb_divergence"] = True
    _write_json(t0p_p, t0p)

    sb3 = build_stage_b_pipeline([rid], lane="live", output_root=out_root, state_root=sr, u_local_root=u_root, rule0_config_path=r0_cfg)
    assert sb3["rm_freeze_status"]["valid_eval_pairs"] == 0
    assert sb3["rm_freeze_status"]["quarantined_or_invalidated_pairs"] == 4
    rows3 = [json.loads(ln) for ln in pairs_file.read_text().splitlines() if ln.strip()]
    assert len(rows3) == 4
    revoked_row = [r for r in rows3 if r["chosen"]["run_id"] == rid][0]
    assert revoked_row["eligibility_status"] == "quarantined"
    assert "local_vs_lb_divergence" in revoked_row["quarantine_reason"]


def test_p1_2_isolated_reprojection_revocation_blocks_l2_export(tmp_path: Path) -> None:
    sr, r_curr = _build_diverged_or_inconclusive_kaggle_pair(tmp_path / "p1_2", prior_lb=0.90, curr_lb=0.84)
    rj_curr = json.loads((sr / r_curr / "RUN.json").read_text())
    curr_rp = Path(rj_curr["run_path"])
    t0_eid = rj_curr["t0"]["id"]
    best_eid = json.loads((sr / r_curr / "host/FINAL_CLOSEOUT.json").read_text())["winner_id"]
    _write_parent_session(curr_rp, [t0_eid, best_eid])

    # Initially remove sibling's scored prior LB so r_curr gets promoted on Tick 1!
    sib_fc_p = sr / "gen2-synth-kag-r0/host/FINAL_CLOSEOUT.json"
    sib_rp = Path(json.loads((sr / "gen2-synth-kag-r0/RUN.json").read_text())["run_path"])
    orig_sib_fc = json.loads(sib_fc_p.read_text())
    no_prior_fc = {**orig_sib_fc, "submissions": [orig_sib_fc["submissions"][0]]}
    for p in (sib_fc_p, sib_rp / "FINAL_CLOSEOUT.json"):
        _write_json(p, no_prior_fc)
    for p in (sr / "gen2-synth-kag-r0/host/DELIVERY.json", sib_rp / "DELIVERY.json"):
        d = json.loads(p.read_text())
        d["closeout"] = no_prior_fc
        _write_json(p, d)

    scratch_root = tmp_path / "scratch"
    for rid_s in ("gen2-synth-kag-r0", r_curr):
        sdir = scratch_root / f"gen2-{rid_s}"
        sdir.mkdir(parents=True, exist_ok=True)
        rj_p = sr / rid_s / "RUN.json"
        rjd = json.loads(rj_p.read_text())
        rjd["scratch"] = str(sdir)
        _write_json(rj_p, rjd)
        rps = Path(rjd["run_path"])
        (rps / "trajectory").mkdir(parents=True, exist_ok=True)
        (rps / "trajectory/NOTES.md").write_text("# Notes\n\n## M1\n- Baseline note.\n", encoding="utf-8")

    r0_cfg = tmp_path / "r0_live.json"
    _write_json(r0_cfg, {"schema": RULE0_CONFIG_SCHEMA_VERSION, "lane": "live", "terms": ["synth-deny"]})
    lake = tmp_path / "lake"
    tx = FakeWorkerTransport(running_by_host={"gpu16": set()})

    # Tick 1: r_curr promoted -> Stage B exports 1 active pair for r_curr
    st1 = run_housekeeper_tick(
        lane="live",
        state_root=sr,
        live_lake_root=lake,
        transport=tx,
        worker_hosts=("gpu16",),
        allowed_scratch_roots=(scratch_root,),
        trigger_stage_b=True,
        rule0_config_path=r0_cfg,
        process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
    )
    assert st1["status"] == "ok"
    assert st1["stage_b_triggered"] is True
    assert st1["stage_b_summary"]["eval_pairs"] == 1
    assert json.loads((lake / "stage_b/u_local" / r_curr / "T0_PROMOTION.json").read_text())["action"] == "promote"

    # Now mount r_curr's u_local dir in an active round AND deliver late prior-T0 LB receipt (0.90 > 0.84 -> divergence!)
    u_dir_curr = lake / "stage_b/u_local" / r_curr
    active_rid = "gen2-active-holder"
    _write_json(
        sr / active_rid / "RUN.json",
        {"run_id": active_rid, "run_path": str(tmp_path / "runs" / active_rid), "host": "gpu16", "phase": "running", "box_stopped": False, "writer_exited_at": None},
    )
    _write_json(
        sr / active_rid / "JUDGE.json",
        {"task": "kaggle", "kaggle": {"competition": "synth-comp-alpha", "readonly": {"u": str(u_dir_curr)}}},
    )
    for p in (sib_fc_p, sib_rp / "FINAL_CLOSEOUT.json"):
        _write_json(p, orig_sib_fc)
    for p in (sr / "gen2-synth-kag-r0/host/DELIVERY.json", sib_rp / "DELIVERY.json"):
        d = json.loads(p.read_text())
        d["closeout"] = orig_sib_fc
        _write_json(p, d)

    # Tick 2 (P1 #2 + P1 #3 together!):
    # 1) Sibling r0 late prior-T0 LB triggers r_curr isolated re-projection (leaving mounted u_dir_curr untouched!)
    # 2) Stage B reads LATEST isolated re-projection (revoked/diverged) -> 0 active pairs, old pair quarantined!
    st2 = run_housekeeper_tick(
        lane="live",
        state_root=sr,
        live_lake_root=lake,
        transport=tx,
        worker_hosts=("gpu16",),
        allowed_scratch_roots=(scratch_root,),
        trigger_stage_b=True,
        rule0_config_path=r0_cfg,
        process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
    )
    assert st2["status"] == "ok"
    assert st2["u_local_reprojected_count"] >= 1
    assert any(p["run_id"] == r_curr and p["isolated_reprojection"] is True for p in st2["u_local_processed"])
    # Mounted snapshot still untouched as promote
    assert json.loads((u_dir_curr / "T0_PROMOTION.json").read_text())["action"] == "promote"
    # LATEST.json points to revoked isolated re-projection
    latest_ptr = lake / "stage_b/u_local/_reprojections" / r_curr / "LATEST.json"
    assert latest_ptr.is_file()
    assert json.loads(latest_ptr.read_text())["t0_promotion_action"] == "pending_calibration"
    # Stage B L2 export read the isolated re-projection and revoked the pair (0 valid active pairs!)
    assert st2["stage_b_triggered"] is True
    assert st2["stage_b_summary"]["eval_pairs"] == 0
    l2_rows = [json.loads(ln) for ln in (lake / "stage_b/l2/live/eval_pairs.jsonl").read_text().splitlines() if ln.strip()]
    assert len(l2_rows) == 1
    assert l2_rows[0]["eligibility_status"] == "quarantined"
    assert "local_vs_lb_divergence" in l2_rows[0]["quarantine_reason"]

    # Tick 3: Strictly idempotent (0 re-runs even while active round holds mount!)
    st3 = run_housekeeper_tick(
        lane="live",
        state_root=sr,
        live_lake_root=lake,
        transport=tx,
        worker_hosts=("gpu16",),
        allowed_scratch_roots=(scratch_root,),
        trigger_stage_b=True,
        rule0_config_path=r0_cfg,
        process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
    )
    assert st3["u_local_processed_count"] == 0


def test_p1_4_active_mount_protects_host_only_output_and_no_per_tick_loop(tmp_path: Path) -> None:
    sr, rid, _t0_eid, _best_eid = _build_synthetic_kaggle_run(tmp_path / "p1_4")
    scratch_root = tmp_path / "scratch"
    sdir = scratch_root / f"gen2-{rid}"
    sdir.mkdir(parents=True, exist_ok=True)
    rj_p = sr / rid / "RUN.json"
    rjd = json.loads(rj_p.read_text())
    rjd["scratch"] = str(sdir)
    _write_json(rj_p, rjd)
    rp = Path(rjd["run_path"])
    (rp / "trajectory").mkdir(parents=True, exist_ok=True)
    (rp / "trajectory/NOTES.md").write_text("# Notes\n\n## M1\n- Added clean transform.\n", encoding="utf-8")

    lake = tmp_path / "lake"
    tx = FakeWorkerTransport(running_by_host={"gpu16": set()})

    # Tick 1 with tech_memory_mode="off" -> writes Host-only output (no TECH_MEMORY.json!)
    st1 = run_housekeeper_tick(
        lane="live",
        state_root=sr,
        live_lake_root=lake,
        transport=tx,
        worker_hosts=("gpu16",),
        allowed_scratch_roots=(scratch_root,),
        tech_memory_mode="off",
        process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
    )
    u_dir = lake / "stage_b/u_local" / rid
    assert st1["u_local_processed_count"] == 1
    assert (u_dir / "U_REPORT.json").is_file()
    assert not (u_dir / "TECH_MEMORY.json").exists()

    # Tick 2 with tech_memory_mode="off" -> MUST NOT infinite-loop re-running Host-only!
    st2 = run_housekeeper_tick(
        lane="live",
        state_root=sr,
        live_lake_root=lake,
        transport=tx,
        worker_hosts=("gpu16",),
        allowed_scratch_roots=(scratch_root,),
        tech_memory_mode="off",
        process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
    )
    assert st2["u_local_processed_count"] == 0

    # Now mount Host-only `u_dir` inside an active running round and switch housekeeper to `tech_memory_mode="deterministic"`
    orig_urep_bytes = (u_dir / "U_REPORT.json").read_bytes()
    active_rid = "gen2-active-hostonly-mount"
    _write_json(
        sr / active_rid / "RUN.json",
        {"run_id": active_rid, "run_path": str(tmp_path / "runs" / active_rid), "host": "gpu16", "phase": "running", "box_stopped": False, "writer_exited_at": None},
    )
    _write_json(
        sr / active_rid / "JUDGE.json",
        {"task": "kaggle", "kaggle": {"competition": "synth-comp-alpha", "readonly": {"u_snap": str(u_dir)}}},
    )

    # Tick 3: MUST NOT overwrite Host-only `u_dir` in place; writes isolated upgrade once!
    st3 = run_housekeeper_tick(
        lane="live",
        state_root=sr,
        live_lake_root=lake,
        transport=tx,
        worker_hosts=("gpu16",),
        allowed_scratch_roots=(scratch_root,),
        tech_memory_mode="deterministic",
        process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
    )
    assert st3["u_local_processed_count"] == 1
    assert st3["u_local_processed"][0]["isolated_reprojection"] is True
    assert (u_dir / "U_REPORT.json").read_bytes() == orig_urep_bytes
    assert not (u_dir / "TECH_MEMORY.json").exists()

    # Tick 4: Active round still mounted -> MUST NOT re-run in a per-tick loop!
    st4 = run_housekeeper_tick(
        lane="live",
        state_root=sr,
        live_lake_root=lake,
        transport=tx,
        worker_hosts=("gpu16",),
        allowed_scratch_roots=(scratch_root,),
        tech_memory_mode="deterministic",
        process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
    )
    assert st4["u_local_processed_count"] == 0


def test_p1_5_darvin_late_online_receipt_reprojects_and_verifies(tmp_path: Path) -> None:
    from trajectory_ops.rulers import canonical_judge_digest, recompute_eval_id

    sr = tmp_path / "state"
    rid = "darvin-late-receipt-r1"
    run_dir = tmp_path / "runs" / rid
    work_dir = run_dir / "work"
    work_dir.mkdir(parents=True)
    host_dir = sr / rid / "host"
    host_dir.mkdir(parents=True)
    scratch_root = tmp_path / "scratch"
    sdir = scratch_root / f"gen2-{rid}"
    sdir.mkdir(parents=True)

    judge_doc = {
        "task": "darvin",
        "darvin": {
            "slug": "synth-darvin-suite",
            "subnet_id": "sn-42",
            "competition": "darvin-comp-42",
            "metric": "score",
            "direction": "maximize",
            "min_effect": 0.005,
        },
    }
    _write_json(sr / rid / "JUDGE.json", judge_doc)
    jdig = canonical_judge_digest(judge_doc)

    def _emit_cand(name: str, body: bytes, score: float, *, is_t0: bool = False) -> tuple[str, dict[str, Any]]:
        f = work_dir / name
        f.write_bytes(body)
        ident = {"kind": "file", "entry": name, "sha256": recompute_host_artifact_hash(f), "entry_sha256": sha256_file(f)}
        eid = recompute_eval_id(ident, {}, jdig)
        prom = host_dir / "promoted" / eid / name
        prom.parent.mkdir(parents=True, exist_ok=True)
        prom.write_bytes(body)
        ev = {
            "id": eid,
            "identity": ident,
            "prediction_sha": {},
            "state": "scored",
            "dev_score": score,
            "metric": "score",
            "delivery": {"delivery_ready": True},
        }
        if is_t0:
            ev["is_t0"] = True
        _write_json(host_dir / "eval" / f"{eid}.json", ev)
        return eid, ident

    t0_eid, t0_ident = _emit_cand("t0.py", b"x = 1\n", 0.60, is_t0=True)
    best_eid, best_ident = _emit_cand("best.py", b"x = 2\n", 0.78)
    seal_doc = {"sealed_at": 1796800000.0, "refs": [best_eid], "t0_eval_id": t0_eid, "best_eval_id": best_eid}
    res_doc = {"schema": "darvin-result-v1", "seal": seal_doc, "best_eval_id": best_eid}
    for fname, doc in (("SEAL.json", seal_doc), ("RESULT.json", res_doc)):
        _write_json(host_dir / fname, doc)
        _write_json(run_dir / fname, doc)
    _write_json(
        sr / rid / "RUN.json",
        {
            "run_id": rid,
            "run_path": str(run_dir),
            "host": "gpu16",
            "scratch": str(sdir),
            "phase": "sealed",
            "writer_exited_at": 1796800000.0,
            "box_stopped": True,
            "direction": 1,
            "t0": {"id": t0_eid, "dev_score": 0.60, "identity": t0_ident},
        },
    )
    (run_dir / "trajectory").mkdir(parents=True, exist_ok=True)
    (run_dir / "trajectory/NOTES.md").write_text("# Notes\n\n## M1\n- Added Darvin solver update.\n", encoding="utf-8")

    lake = tmp_path / "lake"
    tx = FakeWorkerTransport(running_by_host={"gpu16": set()})

    # Tick 1 (no online receipt yet): pending_calibration & online_score_verified=False
    st1 = run_housekeeper_tick(
        lane="live",
        state_root=sr,
        live_lake_root=lake,
        transport=tx,
        worker_hosts=("gpu16",),
        allowed_scratch_roots=(scratch_root,),
        process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
    )
    assert st1["u_local_processed_count"] == 1
    assert st1["u_local_processed"][0]["t0_promotion_action"] == "pending_calibration"

    # Late protected online receipt arrives under host/online_receipt.json!
    _write_json(
        host_dir / "online_receipt.json",
        {
            "candidate_id": best_eid,
            "artifact_sha256": best_ident["entry_sha256"],
            "subnet_id": "sn-42",
            "competition": "darvin-comp-42",
            "online_score": 0.88,
        },
    )

    # Tick 2: Housekeeper detects late Darvin receipt, passes it into validator -> verified & promoted!
    st2 = run_housekeeper_tick(
        lane="live",
        state_root=sr,
        live_lake_root=lake,
        transport=tx,
        worker_hosts=("gpu16",),
        allowed_scratch_roots=(scratch_root,),
        process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
    )
    assert st2["u_local_reprojected_count"] == 1
    assert st2["u_local_processed"][0]["t0_promotion_action"] == "promote"
    t0p = json.loads((lake / "stage_b/u_local" / rid / "T0_PROMOTION.json").read_text())
    assert t0p["promoted_candidate"]["online_score_verified"] is True
    assert t0p["promoted_candidate"]["online_score"] == 0.88

    # Tick 3: Strictly idempotent
    st3 = run_housekeeper_tick(
        lane="live",
        state_root=sr,
        live_lake_root=lake,
        transport=tx,
        worker_hosts=("gpu16",),
        allowed_scratch_roots=(scratch_root,),
        process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
    )
    assert st3["u_local_processed_count"] == 0


def test_p1_6_unauthoritative_mirror_lb_blocked_from_g5_and_brief(tmp_path: Path) -> None:
    sr, rid, _t0_eid, _best_eid = _build_synthetic_kaggle_run(tmp_path / "p1_6")
    run_path = Path(json.loads((sr / rid / "RUN.json").read_text())["run_path"])
    fake_lb = 0.987654
    # Plant a distinct LB score in host FINAL_CLOSEOUT, and tamper run_path/FINAL_CLOSEOUT so authoritative_ok=False!
    host_fc = json.loads((sr / rid / "host/FINAL_CLOSEOUT.json").read_text())
    host_fc["submissions"][0]["phase"] = "scored"
    host_fc["submissions"][0]["public_score"] = fake_lb
    host_fc["winner_public_lb"]["public_lb_verified"]["score"] = fake_lb
    _write_json(sr / rid / "host/FINAL_CLOSEOUT.json", host_fc)
    _write_json(run_path / "FINAL_CLOSEOUT.json", {**host_fc, "tampered": True})

    out_dir = tmp_path / "out_unauth"
    rep = run_u_local(
        rid,
        output_dir=out_dir,
        state_root=sr,
        expected_lane="live",
        raw_draft_markdown=f"Unverified draft cites LB {fake_lb:.6f}",
    )
    assert rep["receipt_audit"]["authoritative_ok"] is False
    assert rep["t0_promotion_action"] == "blocked_unverified"
    assert rep["g5_verification"]["ok"] is True
    assert rep["tree_g5_verification"]["ok"] is True
    # G5 MUST reject raw draft citing the unauthoritative LB score!
    assert rep["claims_summary"]["draft_only_rejection"] == "raw_draft_rejected_unverified_numbers_or_strategy"

    brief_txt = (out_dir / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8")
    tree_txt = (out_dir / "TREE_NEXT.md").read_text(encoding="utf-8")
    assert f"{fake_lb:.6f}" not in brief_txt
    assert f"{fake_lb:.6f}" not in tree_txt
    assert "closeout_external_lb_score: `unverified_pending`" in brief_txt


def test_p1_7_scheme_a_rank_claim_never_rendered_as_dev_score_1_on_divergence(tmp_path: Path) -> None:
    from trajectory_ops.note_synthesizer import (
        SynthesizerBackend,
        SynthesizerRawResult,
        render_tech_memory_markdown_sections,
    )

    sr, rid = _build_diverged_or_inconclusive_kaggle_pair(tmp_path / "p1_7", prior_lb=0.90, curr_lb=0.84)
    rj = json.loads((sr / rid / "RUN.json").read_text())
    run_path = Path(rj["run_path"])
    best_eid = json.loads((sr / rid / "host/FINAL_CLOSEOUT.json").read_text())["winner_id"]
    (run_path / "trajectory").mkdir(parents=True, exist_ok=True)
    (run_path / "trajectory/NOTES.md").write_text("# Notes\n\n## M1\n- Candidate update.\n", encoding="utf-8")

    class _RankProposingBackend(SynthesizerBackend):
        mode_name = "llm"

        def synthesize(self, inputs: Any) -> SynthesizerRawResult:
            return SynthesizerRawResult(
                mechanism_changes=[
                    {
                        "entry_id": "mc-test00000001",
                        "candidate_ref": best_eid,
                        "summary_objective": "Adjusted feature scaling layer.",
                        "touched_modules": [],
                        "reproduction_hint": "Inspect readonly_notes_bundle/NOTES_REDACTED.md#L1.",
                        "note_anchor": "NOTES_REDACTED.md#L1",
                        "provenance_run_id": rid,
                        "metric_claims": [
                            {
                                "claim_id": "tm-rank-1",
                                "ev_ref": f"ev:eval/{best_eid}",
                                "field_path": "dev_score",
                                "claimed_value": 1,
                                "claim_kind": "rank",
                                "formula_spec": "rank_among_scored",
                                "entity_id": best_eid,
                            },
                            {
                                "claim_id": "tm-dev",
                                "ev_ref": f"ev:eval/{best_eid}",
                                "field_path": "dev_score",
                                "claimed_value": 0.85,
                                "claim_kind": "metric_value",
                                "formula_spec": "direct",
                                "entity_id": best_eid,
                            },
                            {
                                "claim_id": "tm-delta",
                                "ev_ref": f"ev:eval/{best_eid}",
                                "field_path": "dev_score",
                                "claimed_value": 0.05,
                                "claim_kind": "delta_vs_t0",
                                "formula_spec": "diff_vs_t0",
                                "entity_id": best_eid,
                            },
                        ],
                    }
                ],
                falsified_dead_ends=[],
                unverified_hypotheses=[],
                backend_mode="llm",
            )

    out_dir = tmp_path / "out_p1_7"
    rep = run_u_local(
        rid,
        output_dir=out_dir,
        state_root=sr,
        expected_lane="live",
        tech_memory_mode="llm",
        synthesizer_backend=_RankProposingBackend(),
    )
    assert rep["status"] in ("ok", "degraded")
    assert rep["local_vs_lb_divergence"] is True
    assert rep["g5_verification"]["ok"] is True
    assert rep["tree_g5_verification"]["ok"] is True

    tree_txt = (out_dir / "TREE_NEXT.md").read_text(encoding="utf-8")
    assert "dev_score=`1`" not in tree_txt
    assert "rank=`1`" not in tree_txt
    assert "verified_metrics:" not in tree_txt
    assert "uncalibrated_local_metrics: local_dev_score=`0.850000`" in tree_txt
    assert "delta_vs_t0=" not in tree_txt

    # Even on promoted runs (uncalibrated_or_diverged=False), rank claims MUST render as `rank=`1`` (NEVER `dev_score=`1``!)
    tm_doc = json.loads((out_dir / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    promoted_md = "\n".join(render_tech_memory_markdown_sections(tm_doc, uncalibrated_or_diverged=False))
    assert "dev_score=`1`" not in promoted_md
    assert "rank=`1`" in promoted_md

