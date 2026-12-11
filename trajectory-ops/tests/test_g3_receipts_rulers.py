"""G3 tests: 3-repo authoritative receipt adapters & dual-key fail-closed semantic ruler backtracker
(including Codex Must-Fix #8, #9, #10 regressions + real GPU16 read-only historical regression).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from trajectory_ops import rulers
from trajectory_ops.common import DEFAULT_STATE_ROOT, sha256_bytes, sha256_file
from trajectory_ops.receipts import (
    inspect_darvin_receipts,
    inspect_kaggle_receipts,
    inspect_research_receipts,
    recompute_host_artifact_hash,
)
from trajectory_ops.rulers import (
    PINNED_AUDITED_DARVIN_SCRIPTS_V1,
    RULER_SCHEMA_VERSION,
    audit_judge_script_excludes_field,
    backtrack_run_eval_rulers,
    build_same_ruler_pairs,
    canonical_judge_digest,
    compute_semantic_ruler,
    recompute_eval_id,
)

SEALED_KAGGLE_RUNS = (
    "gen2-ntl-r6b-20261207-1218",
    "gen2-quantum-r12-20261206-1841",
    "gen2-quantum-r12b-20261206-1951",
    "gen2-quantum-r13-20261207-0048",
    "gen2-quantum-r14-20261207-0331",
    "gen2-quantum-r15b-20261207-1218",
)
PPT_PRIOR_SEGMENTS = (
    "darvin-ppt322-gen2-v011-20261207-r1",
    "darvin-ppt322-gen2-v011-20261207-r1-resume1",
    "darvin-ppt322-gen2-v011-20261207-r1-resume2",
)
DARVIN_OBSTACLE_RUN = "darvin-obstacle270-gen2-smoke-20261207-r1"
RESEARCH_INSULTS_R2 = "rsi-research-insults-gen2-smoke-20261207-r2"
AUDITED_DARVIN_SNAPSHOT = Path(
    "/mnt/zt/disk4/archives/darvin-rsi-20261207-snapshots/darvin-rsi-ppt322-gen2-20261207"
)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Offline Unit Tests (Must-Fix #8, #9, #10)
# ---------------------------------------------------------------------------


def test_g3_mustfix8_kaggle_recomputes_disk_bytes_and_rejects_bad_sub_or_winner(tmp_path: Path) -> None:
    """Must-Fix #8: Kaggle recomputes real disk bundle hash; malformed submission or bad winner SHA forces authoritative_ok=False."""
    state_root = tmp_path / "state"
    run_id = "gen2-kag-demo"
    run_dir = tmp_path / "runs" / run_id
    state_dir = state_root / run_id
    host_dir = state_dir / "host"

    cid = "e-" + "1" * 64
    pdir = host_dir / "promoted" / cid
    pdir.mkdir(parents=True, exist_ok=True)
    entry_file = pdir / "submission.zip"
    entry_file.write_bytes(b"real-zip-bytes")
    entry_sha = sha256_file(entry_file)
    bundle_sha = recompute_host_artifact_hash(pdir)
    identity = {"kind": "directory", "sha256": bundle_sha, "entry": "submission.zip", "entry_sha256": entry_sha}

    _write_json(state_dir / "RUN.json", {"run_id": run_id, "run_path": str(run_dir)})
    _write_json(state_dir / "JUDGE.json", {"task": "kaggle", "kaggle": {"metric": "acc", "fold": "5f", "seed": 1}})
    _write_json(host_dir / "eval" / f"{cid}.json", {"id": cid, "identity": identity, "state": "scored", "dev_score": 0.9})

    seal = {"refs": [cid], "seats": {cid: identity}, "artifact_sha256s": {cid: entry_sha}, "is_t0_fallback": False}
    closeout = {
        "winner_id": cid,
        "winner_dev_score": 0.9,
        "winner_public_lb": {"public_lb_verified": {"artifact_sha": entry_sha, "score": 0.91}},
        "submissions": [{"id": "s1", "candidate_id": cid, "artifact_sha": entry_sha, "action": "mid", "phase": "scored"}],
    }
    delivery = {"schema": "gen2-delivery-v1", "seal": seal, "closeout": closeout}
    for name, doc in (("SEAL.json", seal), ("FINAL_CLOSEOUT.json", closeout), ("DELIVERY.json", delivery)):
        _write_json(run_dir / name, doc)
        _write_json(host_dir / name, doc)

    # Baseline valid
    assert inspect_kaggle_receipts(run_id, state_root=state_root)["authoritative_ok"] is True

    # Case 1: Bad winner_public_lb SHA -> MUST force authoritative_ok=False!
    bad_closeout = {**closeout, "winner_public_lb": {"public_lb_verified": {"artifact_sha": "0" * 64, "score": 0.91}}}
    bad_delivery = {**delivery, "closeout": bad_closeout}
    for name, doc in (("FINAL_CLOSEOUT.json", bad_closeout), ("DELIVERY.json", bad_delivery)):
        _write_json(run_dir / name, doc)
        _write_json(host_dir / name, doc)
    res_bad_w = inspect_kaggle_receipts(run_id, state_root=state_root)
    assert res_bad_w["winner_sha_verified"] is False
    assert res_bad_w["authoritative_ok"] is False

    # Case 2: Malformed submission missing artifact_sha -> MUST NOT skip, forces authoritative_ok=False!
    bad_sub_closeout = {**closeout, "submissions": [{"id": "s1", "candidate_id": cid}]}
    bad_sub_del = {**delivery, "closeout": bad_sub_closeout}
    for name, doc in (("FINAL_CLOSEOUT.json", bad_sub_closeout), ("DELIVERY.json", bad_sub_del)):
        _write_json(run_dir / name, doc)
        _write_json(host_dir / name, doc)
    res_bad_s = inspect_kaggle_receipts(run_id, state_root=state_root)
    assert res_bad_s["submissions_verified_count"] == 0
    assert res_bad_s["authoritative_ok"] is False

    # Case 3: Restore valid closeout, tamper promoted bytes on disk -> recomputed bundle hash catches it!
    for name, doc in (("FINAL_CLOSEOUT.json", closeout), ("DELIVERY.json", delivery)):
        _write_json(run_dir / name, doc)
        _write_json(host_dir / name, doc)
    entry_file.write_bytes(b"TAMPERED-ZIP-BYTES")
    res_tamper = inspect_kaggle_receipts(run_id, state_root=state_root)
    assert res_tamper["seats_verified_count"] == 0
    assert res_tamper["authoritative_ok"] is False


def test_g3_mustfix8_darvin_online_receipt_requires_protected_file_and_subnet_match(tmp_path: Path) -> None:
    """Must-Fix #8: Darvin online_score_verified requires real receipt file matching disk bytes + subnet/competition."""
    state_root = tmp_path / "state"
    run_id = "darvin-demo-r1"
    run_dir = tmp_path / "runs" / run_id
    state_dir = state_root / run_id
    host_dir = state_dir / "host"

    cid = "e-" + "2" * 64
    pfile = host_dir / "promoted" / cid / "pred.json"
    pfile.parent.mkdir(parents=True, exist_ok=True)
    pfile.write_bytes(b'{"cases":[1]}')
    psha = sha256_file(pfile)

    _write_json(state_dir / "RUN.json", {"run_id": run_id, "run_path": str(run_dir), "box_stopped": True, "writer_exited_at": 100.0})
    _write_json(state_dir / "JUDGE.json", {"task": "darvin", "darvin": {"subnet_id": 270, "competition": "darvin-obstacle270"}})
    _write_json(host_dir / "eval" / f"{cid}.json", {"id": cid, "identity": {"kind": "file", "entry": "pred.json", "sha256": psha, "entry_sha256": psha}})
    res_doc = {"online_submitted": False, "seal": {"refs": [cid], "dev_score": 0.8}}
    _write_json(run_dir / "RESULT.json", res_doc)
    _write_json(host_dir / "RESULT.json", res_doc)

    # Receipt outside protected state_dir -> rejected fail-closed!
    outside_rec = tmp_path / "online_outside.json"
    _write_json(outside_rec, {"candidate_id": cid, "artifact_sha256": psha, "online_score": 0.85, "subnet_id": 270, "competition": "darvin-obstacle270"})
    res_out = inspect_darvin_receipts(run_id, state_root=state_root, online_receipt_path=outside_rec)
    assert res_out["online_score_verified"] is False
    assert res_out["online_check"]["error"] == "online_receipt_outside_protected_state_dir"

    # Wrong subnet_id in protected receipt file -> rejected
    bad_rec = host_dir / "online_receipts/online_bad.json"
    _write_json(bad_rec, {"candidate_id": cid, "artifact_sha256": psha, "online_score": 0.85, "subnet_id": 999, "competition": "darvin-obstacle270"})
    assert inspect_darvin_receipts(run_id, state_root=state_root, online_receipt_path=bad_rec)["online_score_verified"] is False

    # Valid protected receipt file matching disk SHA + subnet + competition -> verified
    good_rec = host_dir / "online_receipts/online_good.json"
    _write_json(good_rec, {"candidate_id": cid, "artifact_sha256": psha, "online_score": 0.85, "subnet_id": 270, "competition": "darvin-obstacle270"})
    res_good = inspect_darvin_receipts(run_id, state_root=state_root, online_receipt_path=good_rec)
    assert res_good["online_score_verified"] is True
    assert res_good["online_verified_candidate_id"] == cid


def test_g3_mustfix9_research_invalid_submission_root_only_and_pair_gate(tmp_path: Path) -> None:
    """Must-Fix #9: valid_submission=False and root-only receipts MUST deny allow_*, and pair builder MUST block them."""
    state_root = tmp_path / "state"
    run_id = "rsi-research-demo-r1"
    run_dir = tmp_path / "runs" / run_id
    state_dir = state_root / run_id
    host_dir = state_dir / "host"

    jdoc = {"task": "rsi_research", "research": {"slug": "demo", "metric": "auc", "seed": 42}}
    jdig = canonical_judge_digest(jdoc)
    _write_json(state_dir / "RUN.json", {"run_id": run_id, "run_path": str(run_dir)})
    _write_json(state_dir / "JUDGE.json", jdoc)

    # Two distinct scored candidates on disk
    cids = []
    for idx, content in enumerate((b"id,y\n1,0.1\n", b"id,y\n1,0.9\n")):
        ident = {"kind": "file", "entry": "submission.csv", "sha256": sha256_bytes(content), "entry_sha256": sha256_bytes(content)}
        cid = recompute_eval_id(ident, {}, jdig)
        cids.append((cid, ident, content))
        fp = host_dir / "promoted" / cid / "submission.csv"
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(content)
        _write_json(
            host_dir / "eval" / f"{cid}.json",
            {
                "id": cid,
                "identity": ident,
                "prediction_sha": {},
                "metric": jdig[0],
                "fold": jdig[1],
                "seed": jdig[2],
                "state": "scored",
                "dev_score": 1.0,
                "delivery": {"delivery_ready": True},
            },
        )

    cid0, ident0, _ = cids[0]
    sub0 = host_dir / "promoted" / cid0 / "submission.csv"
    sub0_sha = sha256_file(sub0)

    # Case 1: valid_submission=False even though grader_verified=True & SHA matches SEAL!
    seal_invalid = {
        "refs": [cid0],
        "artifact_sha256s": {cid0: sub0_sha},
        "official_grade": {
            "grader_verified": True,
            "valid_submission": False,
            "graded_source": f"eval:{cid0}",
            "submission_path": str(sub0),
            "submission_sha256": sub0_sha,
            "raw_score": None,
            "normalized_score": 0.0,
        },
    }
    for name, doc in (("SEAL.json", seal_invalid), ("RESULT.json", {"official_grade": seal_invalid["official_grade"]})):
        _write_json(run_dir / name, doc)
        _write_json(host_dir / name, doc)

    r_inv = inspect_research_receipts(run_id, state_root=state_root)
    assert r_inv["status"] == "invalid_submission_rejected"
    assert r_inv["allow_l2"] is False
    assert r_inv["allow_seat_pair"] is False
    assert r_inv["allow_primary_rsi_analysis"] is False

    # Pair builder MUST consume allow_seat_pair and produce 0 pairs!
    bt = backtrack_run_eval_rulers(run_id, state_root=state_root)
    jp = build_same_ruler_pairs(bt["rows"])
    assert jp["pair_count"] == 0
    assert jp["rejected_reasons"].get("blocked_by_allow_seat_pair_policy", 0) >= 1

    # Case 2: valid_submission=True but ONLY root SEAL exists (host/SEAL.json missing) -> unbound!
    seal_valid = {**seal_invalid, "official_grade": {**seal_invalid["official_grade"], "valid_submission": True, "raw_score": 0.9}}
    _write_json(run_dir / "SEAL.json", seal_valid)
    (host_dir / "SEAL.json").unlink()
    r_root_only = inspect_research_receipts(run_id, state_root=state_root)
    assert r_root_only["status"] == "unbound"
    assert r_root_only["allow_l2"] is False and r_root_only["allow_seat_pair"] is False

    # Case 3: Restore host/SEAL.json & host/RESULT.json matching root -> verified_matched, pair allowed!
    _write_json(host_dir / "SEAL.json", seal_valid)
    _write_json(run_dir / "RESULT.json", {"official_grade": seal_valid["official_grade"]})
    _write_json(host_dir / "RESULT.json", {"official_grade": seal_valid["official_grade"]})
    r_ok = inspect_research_receipts(run_id, state_root=state_root)
    assert r_ok["status"] == "verified_matched"
    assert r_ok["allow_l2"] is True and r_ok["allow_seat_pair"] is True and r_ok["allow_primary_rsi_analysis"] is True
    bt_ok = backtrack_run_eval_rulers(run_id, state_root=state_root)
    assert build_same_ruler_pairs(bt_ok["rows"])["pair_count"] == 1


def test_g3_mustfix10_fail_closed_pinned_audit_kaggle_tuple_and_clean_pairs(tmp_path: Path) -> None:
    """Must-Fix #10: unpinned/disabled AST fails closed; Kaggle wrong tuple rejected; queued/running/self-pairs=0."""
    clean_script = tmp_path / "clean_judge.py"
    clean_script.write_text("def score(truth, pred):\n    return 0.5\n", encoding="utf-8")
    clean_sha = sha256_file(clean_script)

    eval_script = tmp_path / "eval_judge.py"
    eval_script.write_text("def score(expr):\n    return eval(expr)\n", encoding="utf-8")
    eval_sha = sha256_file(eval_script)

    j_a = {"task": "darvin", "darvin": {"slug": "x", "judge_script": str(clean_script), "public_receipts_dir": "/r1"}}
    j_b = {"task": "darvin", "darvin": {"slug": "x", "judge_script": str(clean_script), "public_receipts_dir": "/r2"}}

    # 1) Unpinned script SHA fails CLOSED (keeps public_receipts_dir -> different ruler_id)
    assert compute_semantic_ruler(j_a)["ruler_id"] != compute_semantic_ruler(j_b)["ruler_id"]

    # 2) Disabling verify_judge_script_ast NEVER allows exclusion (fails CLOSED!)
    assert (
        compute_semantic_ruler(j_a, verify_judge_script_ast=False, extra_audited_script_shas=frozenset({clean_sha}))["ruler_id"]
        != compute_semantic_ruler(j_b, verify_judge_script_ast=False, extra_audited_script_shas=frozenset({clean_sha}))["ruler_id"]
    )

    # 3) Script with pinned SHA + clean AST -> excludes public_receipts_dir cleanly!
    ra = compute_semantic_ruler(j_a, extra_audited_script_shas=frozenset({clean_sha}))
    rb = compute_semantic_ruler(j_b, extra_audited_script_shas=frozenset({clean_sha}))
    assert ra["ruler_id"] == rb["ruler_id"]

    # 4) Script using eval() -> fails CLOSED even if pinned!
    j_eval = {"task": "darvin", "darvin": {"slug": "x", "judge_script": str(eval_script), "public_receipts_dir": "/r1"}}
    assert len(compute_semantic_ruler(j_eval, extra_audited_script_shas=frozenset({eval_sha}))["rejected_exclusions"]) == 1

    # 5) Kaggle wrong (metric, fold, seed) tuple rejected even if eval_id matches row's self-reported tuple!
    state_root = tmp_path / "state"
    rid = "gen2-kag-wrong-ruler"
    _write_json(state_root / rid / "RUN.json", {"run_id": rid, "run_path": str(tmp_path / "runs" / rid)})
    _write_json(
        state_root / rid / "JUDGE.json",
        {"task": "kaggle", "kaggle": {"type": "direct_zip", "metric": "real_metric", "direct_zip": {"fold": "3salts", "seed": 2}}},
    )
    ident = {"kind": "file", "entry": "sub.csv", "sha256": "a" * 64, "entry_sha256": "a" * 64}
    wrong_tuple = ("fake_metric", "99folds", 999)
    wrong_eid = recompute_eval_id(ident, {}, wrong_tuple)
    _write_json(
        state_root / rid / "host/eval" / f"{wrong_eid}.json",
        {"id": wrong_eid, "identity": ident, "prediction_sha": {}, "metric": wrong_tuple[0], "fold": wrong_tuple[1], "seed": wrong_tuple[2], "state": "scored", "dev_score": 0.9, "delivery": {"delivery_ready": True}},
    )
    bt_k = backtrack_run_eval_rulers(rid, state_root=state_root)
    assert bt_k["summary"]["wrong_ruler_count"] == 1
    assert bt_k["rows"][0]["classification"] == "wrong_ruler_rejected"
    assert bt_k["rows"][0]["join_allowed"] is False


# ---------------------------------------------------------------------------
# Real GPU16 Historical Read-Only Regression Tests (0 touches on active runs)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (DEFAULT_STATE_ROOT / DARVIN_OBSTACLE_RUN).is_dir(), reason="GPU16 historical state absent")
def test_g3_real_judge_scripts_pinned_sha_and_static_ast_audit() -> None:
    ppt_judge = AUDITED_DARVIN_SNAPSHOT / "ppt322_host_eval.py"
    obs_judge = AUDITED_DARVIN_SNAPSHOT / "obstacle270.py"
    res_ppt = audit_judge_script_excludes_field(ppt_judge, "public_receipts_dir", pinned_sha256s=PINNED_AUDITED_DARVIN_SCRIPTS_V1)
    res_obs = audit_judge_script_excludes_field(obs_judge, "public_receipts_dir", pinned_sha256s=PINNED_AUDITED_DARVIN_SCRIPTS_V1)
    assert res_ppt["verified_unread"] is True and res_ppt["sha_pinned_ok"] is True and res_ppt["hits"] == []
    assert res_obs["verified_unread"] is True and res_obs["sha_pinned_ok"] is True and res_obs["hits"] == []


@pytest.mark.skipif(not (DEFAULT_STATE_ROOT / DARVIN_OBSTACLE_RUN).is_dir(), reason="GPU16 historical state absent")
def test_g3_real_ppt_obstacle_research_and_kaggle_clean_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real read-only regression: 52/52 eval_id verified, 0 unscored in pairs, 0 self-pairs, 0 bug joins."""
    legacy_ppt_judge = Path("/mnt/disk1/zengzhitao/darvin-rsi-ppt322-gen2-20261207/ppt322_host_eval.py")

    def audit_with_archived_ppt_judge(
        judge_script_path: Path, field_name: str, *, pinned_sha256s: frozenset[str] | None = None
    ) -> dict[str, Any]:
        # Keep the original JUDGE.json path in the receipt digest and relocate only the audited bytes.
        audit_path = judge_script_path
        if audit_path == legacy_ppt_judge:
            audit_path = AUDITED_DARVIN_SNAPSHOT / "ppt322_host_eval.py"
        return audit_judge_script_excludes_field(audit_path, field_name, pinned_sha256s=pinned_sha256s)

    resolve_kaggle_tuple = rulers.resolve_kaggle_authoritative_ruler_tuple
    legacy_ntl_root = DEFAULT_STATE_ROOT.parent / "gen2-tasks/ntl-r6b"
    archived_ntl_root = legacy_ntl_root.parent / "_archived" / legacy_ntl_root.name

    def resolve_with_archived_ntl_split(judge_doc: dict[str, Any]) -> tuple[Any, Any, Any] | None:
        kaggle = judge_doc.get("kaggle")
        if (
            isinstance(kaggle, dict)
            and kaggle.get("validation_root") == str(legacy_ntl_root)
            and kaggle.get("fixed_split") == "fixed_split.json"
        ):
            return resolve_kaggle_tuple(
                {**judge_doc, "kaggle": {**kaggle, "validation_root": str(archived_ntl_root)}}
            )
        return resolve_kaggle_tuple(judge_doc)

    monkeypatch.setattr(rulers, "audit_judge_script_excludes_field", audit_with_archived_ppt_judge)
    monkeypatch.setattr(rulers, "resolve_kaggle_authoritative_ruler_tuple", resolve_with_archived_ntl_split)
    ppt_r1 = backtrack_run_eval_rulers(PPT_PRIOR_SEGMENTS[0])
    ppt_res1 = backtrack_run_eval_rulers(PPT_PRIOR_SEGMENTS[1])
    ppt_res2 = backtrack_run_eval_rulers(PPT_PRIOR_SEGMENTS[2])
    obs = backtrack_run_eval_rulers(DARVIN_OBSTACLE_RUN)
    res_r2 = backtrack_run_eval_rulers(RESEARCH_INSULTS_R2)
    kag_bts = [backtrack_run_eval_rulers(rid) for rid in SEALED_KAGGLE_RUNS]

    # PPT 3 segs: 13 rows total (3 scored same e-e12def39 + 7 queued + 3 running), 8 inherited backtracked to r1, identical ruler_id
    assert sum(b["summary"]["total_eval_rows"] for b in (ppt_r1, ppt_res1, ppt_res2)) == 13
    assert sum(b["summary"]["verified_count"] for b in (ppt_r1, ppt_res1, ppt_res2)) == 13
    assert sum(b["summary"]["unscored_filtered_count"] for b in (ppt_r1, ppt_res1, ppt_res2)) == 10
    assert ppt_res1["summary"]["inherited_from_prior_count"] == 4
    assert ppt_res2["summary"]["inherited_from_prior_count"] == 4
    assert ppt_r1["current_ruler_id"] == ppt_res1["current_ruler_id"] == ppt_res2["current_ruler_id"]

    # Combined pair builder across all 11 historical runs (52 rows)
    all_bts = [ppt_r1, ppt_res1, ppt_res2, obs, res_r2, *kag_bts]
    all_rows = [r for b in all_bts for r in b["rows"]]
    assert len(all_rows) == 52
    assert sum(b["summary"]["verified_count"] for b in all_bts) == 52

    jp = build_same_ruler_pairs(all_rows)
    assert jp["bug_field_join_count"] == 0
    # Zero self-pairs and zero unscored rows!
    for p in jp["pairs"]:
        assert p["eval_id_a"] != p["eval_id_b"]
        assert p["used_legacy_eval_fields"] is False
    # Specifically verify PPT's 3 duplicate scored e-e12def39 rows produced 0 self-pairs!
    assert jp["self_pair_rejected_count"] == 3
    assert not any(p["run_id_a"].startswith("darvin-ppt322") for p in jp["pairs"])

    # Real disk bundle verification on all 6 sealed Kaggle runs
    for rid in SEALED_KAGGLE_RUNS:
        rec = inspect_kaggle_receipts(rid)
        assert rec["authoritative_ok"] is True, f"{rid} failed authoritative_ok"
        assert rec["seats_verified_count"] == rec["seats_total_count"] and rec["seats_total_count"] >= 1
        assert rec["submissions_verified_count"] == rec["submissions_total_count"]
        if rid == "gen2-quantum-r14-20261207-0331":
            div_fields = {d["field"] for d in rec["trajectory_receipt"]["divergences"]}
            assert {"refs", "seats", "dev_score"}.issubset(div_fields)

    # Darvin Obstacle & Research insults-r2 authoritative checks
    obs_rec = inspect_darvin_receipts(DARVIN_OBSTACLE_RUN)
    assert obs_rec["local_authority_ok"] is True and obs_rec["online_score_verified"] is False
    res_rec = inspect_research_receipts(RESEARCH_INSULTS_R2)
    assert res_rec["status"] == "verified_matched" and res_rec["allow_l2"] is True and res_rec["allow_seat_pair"] is True
