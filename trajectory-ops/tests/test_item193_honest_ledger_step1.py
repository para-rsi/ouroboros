"""Item #193 Step 1 regression & contract tests:
- Schemas: closed-set ruler-alert-v1 & unverified_hypothesis contracts
- U-Local: honest rendering on local_vs_lb_divergence / pending_calibration / external_noise_band inconclusive (G5 green)
- Auto-Housekeeper: late-receipt idempotent re-projection (active-round snapshot safe) & Rule 0 safe ruler_alert.json
"""

from __future__ import annotations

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
from trajectory_ops.common import sha256_file
from trajectory_ops.receipts import recompute_host_artifact_hash
from trajectory_ops.schemas import (
    validate_ruler_alert,
    validate_unverified_hypothesis,
)
from trajectory_ops.u_local import run_u_local

from tests.test_g1_sidecar import FakeWorkerTransport
from tests.test_u_local_g5_g6 import _build_synthetic_kaggle_run


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_schemas_ruler_alert_v1_and_unverified_hypothesis_contracts() -> None:
    ruler_id = "ruler-v1-" + ("a" * 64)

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

    # unverified_hypothesis closed-set schema validation
    valid_uh = {
        "hypothesis_id": "uh-0123456789ab",
        "hypothesis": "Rank blending might reduce variance on holdout.",
        "status": "pending_test",
        "applicable_conditions": "Tabular multi-model ensemble.",
        "unverified_reason": "Not yet evaluated on full CV.",
        "evidence_ref": "ev:notes/run-1/line_10",
        "provenance_run_id": "run-1",
        "carried_forward": False,
    }
    assert validate_unverified_hypothesis(valid_uh) == []
    assert validate_unverified_hypothesis({**valid_uh, "status": "validated"})
    assert validate_unverified_hypothesis({**valid_uh, "extra_key": True})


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


def test_p1_2_isolated_reprojection_updates_latest_pointer_safely(tmp_path: Path) -> None:
    sr, r_curr = _build_diverged_or_inconclusive_kaggle_pair(tmp_path / "p1_2", prior_lb=0.90, curr_lb=0.84)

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

    lake = tmp_path / "lake"
    tx = FakeWorkerTransport(running_by_host={"gpu16": set()})

    # Tick 1: r_curr promoted on live `stage_b/u_local` path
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

    # Tick 2: Sibling r0 late prior-T0 LB triggers r_curr isolated re-projection (leaving mounted u_dir_curr untouched!)
    # and updates `_reprojections/<r_curr>/LATEST.json` with revoked `pending_calibration` status.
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
    assert st2["u_local_reprojected_count"] >= 1
    assert any(p["run_id"] == r_curr and p["isolated_reprojection"] is True for p in st2["u_local_processed"])
    # Mounted snapshot still untouched as promote
    assert json.loads((u_dir_curr / "T0_PROMOTION.json").read_text())["action"] == "promote"
    # LATEST.json points to revoked isolated re-projection
    latest_ptr = lake / "stage_b/u_local/_reprojections" / r_curr / "LATEST.json"
    assert latest_ptr.is_file()
    assert json.loads(latest_ptr.read_text())["t0_promotion_action"] == "pending_calibration"

    # Tick 3: Strictly idempotent (0 re-runs even while active round holds mount!)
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

