"""G3 tests: 3-repo authoritative receipt adapters & dual-key fail-closed semantic ruler backtracker."""

from __future__ import annotations

from pathlib import Path

from trajectory_ops.common import sha256_bytes, sha256_file
from trajectory_ops.receipts import (
    _extract_session_event_refs,
    inspect_darvin_receipts,
    inspect_kaggle_receipts,
    inspect_research_receipts,
    recompute_host_artifact_hash,
)
from trajectory_ops.rulers import (
    RULER_SCHEMA_VERSION,
    backtrack_run_eval_rulers,
    build_same_ruler_pairs,
    canonical_judge_digest,
    compute_semantic_ruler,
    recompute_eval_id,
)

from tests._helpers import write_json as _write_json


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

    # 6) Pair builder rejects self-pairs (duplicate eval_id across runs) and unscored rows (0 bug joins)!
    ruler_id = ra["ruler_id"]
    base_row = {
        "ruler_id": ruler_id,
        "ruler_schema_version": RULER_SCHEMA_VERSION,
        "ruler_key_source": "semantic_ruler_id",
        "source_judge_digest": "jdig-1",
        "lane": "live",
        "delivery_passed": True,
        "allow_seat_pair": True,
        "eval_id_verified": True,
    }
    pair_rows = [
        {**base_row, "run_id": "r1", "eval_id": "e-same", "artifact_sha": "1" * 64, "join_allowed": True, "state": "scored", "dev_score": 0.7},
        {**base_row, "run_id": "r2", "eval_id": "e-same", "artifact_sha": "1" * 64, "join_allowed": True, "state": "scored", "dev_score": 0.7},
        {**base_row, "run_id": "r1", "eval_id": "e-queued", "artifact_sha": "2" * 64, "join_allowed": False, "state": "queued", "dev_score": None},
        {**base_row, "run_id": "r2", "eval_id": "e-other", "artifact_sha": "3" * 64, "join_allowed": True, "state": "scored", "dev_score": 0.9},
    ]
    jp = build_same_ruler_pairs(pair_rows)
    assert jp["bug_field_join_count"] == 0
    assert jp["self_pair_rejected_count"] == 1
    assert jp["unscored_rejected_count"] >= 1
    assert jp["pair_count"] == 2
    assert all(p["eval_id_a"] != p["eval_id_b"] and p["used_legacy_eval_fields"] is False for p in jp["pairs"])


def test_g3_darvin_multi_session_composite_event_key(tmp_path: Path) -> None:
    """_extract_session_event_refs indexes by (session_id, event_id), preventing multi-session collisions."""
    state_root = tmp_path / "state"
    r1_dir = tmp_path / "runs/darvin-multi-r1"
    r2_dir = tmp_path / "runs/darvin-multi-r2"

    for rdir in (r1_dir, r2_dir):
        sdir = rdir / "work/.pi/sessions"
        sdir.mkdir(parents=True)
        (sdir / "01_a.jsonl").write_text(
            '{"type":"session","id":"sess-A"}\n{"type":"message","id":"ev-1","body":"from-session-A"}\n',
            encoding="utf-8",
        )
        (sdir / "02_b.jsonl").write_text(
            '{"type":"session","id":"sess-B"}\n{"type":"message","id":"ev-1","body":"from-session-B"}\n',
            encoding="utf-8",
        )

    _, digests, refs = _extract_session_event_refs("darvin-multi-r1", r1_dir)
    assert ("sess-A", "ev-1") in digests and ("sess-B", "ev-1") in digests
    assert digests[("sess-A", "ev-1")] != digests[("sess-B", "ev-1")]
    assert len(refs) == 2

    result_doc = {"schema": "darvin-result-v1", "seal": {"refs": [], "dev_score": 0.5}}
    _write_json(r1_dir / "RUN_MANIFEST.json", {"run_id": "darvin-multi-r1"})
    _write_json(r2_dir / "RUN_MANIFEST.json", {"run_id": "darvin-multi-r2", "resumed_from": {"prior_run_id": "darvin-multi-r1"}})
    _write_json(state_root / "darvin-multi-r1/RUN.json", {"run_id": "darvin-multi-r1", "run_path": str(r1_dir)})
    _write_json(
        state_root / "darvin-multi-r2/RUN.json",
        {"run_id": "darvin-multi-r2", "run_path": str(r2_dir), "box_stopped": True, "writer_exited_at": 1796600900.0},
    )
    _write_json(state_root / "darvin-multi-r2/JUDGE.json", {"task": "darvin", "darvin": {"subnet_id": 1, "competition": "demo"}})
    _write_json(r2_dir / "RESULT.json", result_doc)
    _write_json(state_root / "darvin-multi-r2/host/RESULT.json", result_doc)

    rep = inspect_darvin_receipts("darvin-multi-r2", state_root=state_root)
    assert rep["local_authority_ok"] is True
    assert rep["session_chain_summary"]["content_conflict_count"] == 0
    assert rep["session_chain_summary"]["side_branch_count"] == 0


def test_g3_kaggle_ruler_id_normalizes_enable_platform_none_to_missing() -> None:
    base_judge = {
        "task": "kaggle",
        "kaggle": {
            "competition": "quantum-demo",
            "type": "direct_zip",
            "metric": "cost",
            "direct_zip": {"fold": "all", "seed": 42},
        },
    }
    r_base = compute_semantic_ruler(base_judge)
    r_none = compute_semantic_ruler({"task": "kaggle", "kaggle": {**base_judge["kaggle"], "enable_platform": None}})
    r_false = compute_semantic_ruler({"task": "kaggle", "kaggle": {**base_judge["kaggle"], "enable_platform": False}})
    r_true = compute_semantic_ruler({"task": "kaggle", "kaggle": {**base_judge["kaggle"], "enable_platform": True}})
    assert r_base["ruler_id"] == r_none["ruler_id"]
    assert r_false["ruler_id"] != r_base["ruler_id"]
    assert r_true["ruler_id"] != r_false["ruler_id"]
