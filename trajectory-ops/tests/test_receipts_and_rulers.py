"""G3 honest-ledger receipts (Kaggle/Darvin/Research) and dual-key semantic rulers."""
from __future__ import annotations
import json
from pathlib import Path
from conftest import make_darvin_run, make_kaggle_run, make_promoted_file, wjson, wtext
from trajectory_ops.common import sha256_file
from trajectory_ops.receipts import (
    inspect_darvin_receipts, inspect_kaggle_receipts, inspect_research_receipts,
    inspect_run_receipts,
)
from trajectory_ops.rulers import (
    audit_judge_script_excludes_field, backtrack_run_eval_rulers, build_same_ruler_pairs,
    compute_semantic_ruler, recompute_eval_id,
)


def test_kaggle_receipt_recomputes_disk_sha_and_detects_tamper(tmp_path: Path) -> None:
    fx = make_kaggle_run(tmp_path, "gen2-kag-rec")
    rep = inspect_kaggle_receipts(fx["run_id"], state_root=fx["state_root"])
    assert rep["authoritative_ok"] is True and rep["winner_sha_verified"] is True
    assert inspect_run_receipts(fx["run_id"], state_root=fx["state_root"])["repo_kind"] == "kaggle"

    # Trajectory receipt divergence recorded as diagnostic only
    wjson(fx["run_dir"] / "trajectory/FINAL_SELECTION_RECEIPT.json", {"refs": ["wrong"], "dev_score": 0.1})
    rep2 = inspect_kaggle_receipts(fx["run_id"], state_root=fx["state_root"])
    assert rep2["authoritative_ok"] is True and len(rep2["trajectory_receipt"]["divergences"]) >= 1

    # Tampering promoted artifact on disk invalidates authoritative_ok
    (fx["host_dir"] / "promoted" / fx["eid_win"] / "sub.csv").write_bytes(b"tampered")
    rep3 = inspect_kaggle_receipts(fx["run_id"], state_root=fx["state_root"])
    assert rep3["authoritative_ok"] is False


def test_darvin_receipt_chain_online_confinement_and_custom_judge_section(tmp_path: Path) -> None:
    fx1 = make_darvin_run(tmp_path, "gen2-drv-seg1", online_score=None)
    fx2 = make_darvin_run(tmp_path, "gen2-drv-seg2", section_name="my_task", prior_run_id=fx1["run_id"])
    rep = inspect_darvin_receipts(fx2["run_id"], state_root=fx2["state_root"], online_receipt_path=fx2["online_receipt"])
    assert rep["local_authority_ok"] is True and rep["online_score_verified"] is True
    assert rep["chain_segments"] == [fx1["run_id"], fx2["run_id"]]

    # Online receipt outside protected state_dir must be rejected
    outside = wjson(tmp_path / "external_online.json", json.loads(fx2["online_receipt"].read_text()))
    rep_out = inspect_darvin_receipts(fx2["run_id"], state_root=fx2["state_root"], online_receipt_path=outside)
    assert rep_out["online_score_verified"] is False
    assert rep_out["online_check"]["error"] == "online_receipt_outside_protected_state_dir"


def test_research_receipt_isolation_and_same_ruler_pair_gate(tmp_path: Path) -> None:
    sroot = tmp_path / "state"
    rid = "rsi-research-g3"
    sdir, rdir = sroot / rid, tmp_path / "runs" / rid
    hdir = sdir / "host"
    (rdir / "work").mkdir(parents=True)
    judge = {"task": "rsi_research", "research": {"slug": "bench", "tier": "dev", "metric": "acc"}}
    wjson(sdir / "JUDGE.json", judge)
    wjson(sdir / "RUN.json", {"run_id": rid, "run_path": str(rdir), "phase": "sealed", "box_stopped": True, "writer_exited_at": 1797000000.0})

    sub_f = wtext(rdir / "work/sub.csv", "pred\n1\n")
    sub_sha = sha256_file(sub_f)
    ident = make_promoted_file(hdir, "tmp1", "sub.csv", sub_f.read_bytes())
    from trajectory_ops.rulers import canonical_judge_digest
    jdig = canonical_judge_digest(judge)
    eid = recompute_eval_id(ident, None, jdig)
    ident = make_promoted_file(hdir, eid, "sub.csv", sub_f.read_bytes())
    wjson(hdir / "eval" / f"{eid}.json", {"id": eid, "state": "scored", "dev_score": 0.77, "delivery": {"delivery_ready": True}, "identity": ident})

    def _write_sr(grade_sha: str, seal_sha: str, valid_sub: bool = True) -> None:
        seal = {"refs": [eid], "artifact_sha256s": {eid: seal_sha}, "official_grade": {
            "grader_verified": True, "valid_submission": valid_sub,
            "submission_path": str(sub_f), "submission_sha256": grade_sha, "raw_score": 0.77,
        }}
        for fn in ("SEAL.json", "RESULT.json"):
            wjson(hdir / fn, seal)
            wjson(rdir / fn, seal)

    # 1. verified_matched -> allow_l2 & allow_seat_pair
    _write_sr(sub_sha, ident["entry_sha256"])
    assert inspect_research_receipts(rid, state_root=sroot)["status"] == "verified_matched"

    # 2. grade_only (mismatched seal SHA) -> blocked from L2 & seat pairs
    _write_sr(sub_sha, "0" * 64)
    gonly = inspect_research_receipts(rid, state_root=sroot)
    assert gonly["status"] == "grade_only" and gonly["allow_l2"] is False and gonly["allow_seat_pair"] is False
    bt = backtrack_run_eval_rulers(rid, state_root=sroot)
    assert bt["rows"][0]["join_allowed"] is False

    # 3. invalid_submission_rejected
    _write_sr(sub_sha, ident["entry_sha256"], valid_sub=False)
    assert inspect_research_receipts(rid, state_root=sroot)["status"] == "invalid_submission_rejected"


def test_semantic_ruler_ast_audit_and_pair_gate(tmp_path: Path) -> None:
    clean_js = wtext(tmp_path / "clean_judge.py", "def grade(cfg):\n    return cfg['metric']\n")
    dirty_js = wtext(tmp_path / "dirty_judge.py", "def grade(cfg):\n    return cfg['public_receipts_dir']\n")
    sha_c = sha256_file(clean_js)
    assert audit_judge_script_excludes_field(clean_js, "public_receipts_dir", pinned_sha256s=frozenset({sha_c}))["verified_unread"] is True
    assert audit_judge_script_excludes_field(dirty_js, "public_receipts_dir")["verified_unread"] is False

    j1 = {"task": "darvin", "darvin": {"slug": "sn1", "judge_script": str(clean_js), "public_receipts_dir": "/a"}}
    j2 = {"task": "darvin", "darvin": {"slug": "sn1", "judge_script": str(clean_js), "public_receipts_dir": "/b"}}
    r1 = compute_semantic_ruler(j1, extra_audited_script_shas=frozenset({sha_c}))
    r2 = compute_semantic_ruler(j2, extra_audited_script_shas=frozenset({sha_c}))
    assert r1["ruler_id"] == r2["ruler_id"]
    # Fail-closed when AST audit disabled
    r1_nc = compute_semantic_ruler(j1, verify_judge_script_ast=False)
    r2_nc = compute_semantic_ruler(j2, verify_judge_script_ast=False)
    assert r1_nc["ruler_id"] != r2_nc["ruler_id"]

    fx = make_kaggle_run(tmp_path, "gen2-kag-pairs")
    rows = backtrack_run_eval_rulers(fx["run_id"], state_root=fx["state_root"])["rows"]
    pairs = build_same_ruler_pairs(rows)
    assert pairs["pair_count"] == 3 and pairs["bug_field_join_count"] == 0
