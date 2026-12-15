"""Comprehensive tests for Skills 2.0 & gen2_thin v0.1.2 compatibility (Item #114).

Covers:
- Task 1: FALSIFIED.md ingestion priority (trajectory/FALSIFIED.md -> work/FALSIFIED.md),
  ancestor/leaf symlink rejection, run_dir confinement, pre-G2 redaction, G5 sanitization,
  and FALSIFIED_REDACTED.md staging + SHA256 manifest recording (and clean omission when absent).
- Task 2: Skills 2.0 3-section DEV_BRIEF_NEXT.md & TECH_MEMORY.json `unverified_hypotheses`,
  Host execution-failure separation (pending_test vs falsified), FALSIFIED.md/NOTES.md pending routing,
  G5 rejection of priority/ranking/directive/local-tweak text & opaque hash ID sorting,
  and multi-round carry-over with verification/falsification resolution & deterministic dedup.
- Task 3: Explicit v0.1.2 alt-worker token & state file redaction (GEN2_ALT_WORKER_TOKEN,
  X-RSI-Alt-Token, alt_worker_token, alt-worker-state.json across env/diff, HTTP headers,
  hyphen/underscore JSON keys, padded & unpadded Base64) + Scanner A & Scanner B dual detection,
  and sidecar.py whitelist strictly ignoring 0600 models.json inside /scratch/subagents/<job_id>/.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import stat
from typing import Any

import pytest

from trajectory_ops.common import sha256_file
from trajectory_ops.note_synthesizer import SynthesizerRawResult
from trajectory_ops.redactor import (
    ChainRedactionContext,
    IndependentByteEntropyScanner,
    RuleStructuredScanner,
    redact_batch,
)
from trajectory_ops.rulers import recompute_eval_id
from trajectory_ops.schemas import validate_unverified_hypothesis
from trajectory_ops.sidecar import (
    LocalAndSshTransport,
    TransportVerificationError,
    run_sidecar_archive,
)
from trajectory_ops.u_local import run_u_local

from tests._helpers import StubSynthesizerBackend as _StubBackend, u_local_payload_dir as _u_payload
from tests.test_g1_sidecar import FakeWorkerTransport, _make_job, _make_parent_session, _write_json
from tests.test_u_local_g5_g6 import _build_synthetic_kaggle_run


def _make_kaggle_run(base_dir: Path, run_id: str) -> tuple[Path, str, str, str]:
    sr, orig_rid, t0_eid, best_eid = _build_synthetic_kaggle_run(base_dir)
    if run_id != orig_rid:
        (sr / orig_rid).rename(sr / run_id)
        old_rp = base_dir / "runs" / orig_rid
        new_rp = base_dir / "runs" / run_id
        if old_rp.exists():
            old_rp.rename(new_rp)
        rj_p = sr / run_id / "RUN.json"
        rj = json.loads(rj_p.read_text(encoding="utf-8"))
        rj["run_id"] = run_id
        rj["run_path"] = str(new_rp)
        rj_p.write_text(json.dumps(rj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return sr, run_id, t0_eid, best_eid


def _add_eval_row(
    state_root: Path,
    run_id: str,
    *,
    sha_hex: str,
    entry: str = "sub.csv",
    state: str = "scored",
    dev_score: float | None = None,
    error: str | None = None,
    stage: str | None = None,
    metric: str = "auc",
    fold: str = "fold0",
    seed: int = 42,
    delivery_ready: bool = True,
) -> str:
    ident = {"kind": "file", "sha256": sha_hex, "entry": entry}
    eid = recompute_eval_id(ident, {}, (metric, fold, seed))
    doc: dict[str, Any] = {
        "id": eid,
        "state": state,
        "dev_score": dev_score,
        "metric": metric,
        "fold": fold,
        "seed": seed,
        "identity": ident,
        "prediction_sha": {},
        "delivery": {"delivery_ready": delivery_ready},
    }
    if error is not None:
        doc["error"] = error
    if stage is not None:
        doc["stage"] = stage
    eval_path = state_root / run_id / "host/eval" / f"{eid}.json"
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return eid


# ---------------------------------------------------------------------------
# Task 1: FALSIFIED.md Priority, Fallback, Symlinks, Redaction & Bundle
# ---------------------------------------------------------------------------


def test_task1_falsified_md_work_fallback_trajectory_priority_and_pre_v012_omission(tmp_path: Path) -> None:
    """Task 1: work/FALSIFIED.md fallback, trajectory/FALSIFIED.md priority, pre-G2/G5, SHA256 in bundle, clean omission."""
    # Case A: Pre-v0.1.2 run without FALSIFIED.md -> cleanly omitted with zero regression
    sr_pre, rid_pre, _t0_pre, _best_pre = _make_kaggle_run(tmp_path / "pre", "gen2-pre-v012-r1")
    out_pre = tmp_path / "out_pre"
    rep_pre = run_u_local(rid_pre, output_dir=out_pre, state_root=sr_pre, tech_memory_mode="deterministic")
    assert rep_pre["status"] == "ok"
    out_pre_p = _u_payload(out_pre)
    assert not (out_pre_p / "readonly_notes_bundle/FALSIFIED_REDACTED.md").exists()
    man_pre = json.loads((out_pre_p / "readonly_notes_bundle/BUNDLE_MANIFEST.json").read_text(encoding="utf-8"))
    assert man_pre["falsified_present"] is False
    assert man_pre["falsified_staged"] is False
    assert man_pre["falsified_redacted_sha256"] is None
    assert "FALSIFIED_REDACTED.md" not in man_pre["files"]

    # Case B: Only work/FALSIFIED.md exists (gen2_thin v0.1.2 does not copy it into trajectory/ yet)
    sr_w, rid_w, _t0_w, _best_w = _make_kaggle_run(tmp_path / "work_fb", "gen2-v012-work-r1")
    # Add a real Host-falsified (below_t0) candidate and bind F1 to it (NEVER to the Host winner!)
    falsified_w = _add_eval_row(sr_w, rid_w, sha_hex="9" * 64, state="scored", dev_score=0.52, delivery_ready=True)
    rp_w = tmp_path / "work_fb/runs" / rid_w
    work_dir = rp_w / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "FALSIFIED.md").write_text(
        "# FALSIFIED\n\n"
        "## F1: Target tail clipping\n"
        "- Status: falsified\n"
        "- Hypothesis: Hard clipping target tails stabilizes tree leaf variance.\n"
        "- Applicable conditions: Standard grouped fold split without outlier noise.\n"
        f"- Counterexample / Evidence: Candidate {falsified_w} branch regressed under host ruler; "
        "debug leaked /home/alice/secret.env and GEN2_ALT_WORKER_TOKEN=alt_tok_canary_work_987654.\n"
        "- Reopen condition: Only if raw label distribution exhibits sensor saturation.\n"
        "- Suggested starting point: Priority 1 next focus should be stacking.\n\n"
        "## F2: Spectral graph pooling block\n"
        "- Status: execution_failed / 待测\n"
        "- Hypothesis: Multi-hop spectral pooling captures cross-feature topology.\n"
        "- Applicable conditions: Full batch training on single device.\n"
        "- Counterexample / Evidence: CUDA OOM runtime error during training before scoring.\n",
        encoding="utf-8",
    )
    out_w = tmp_path / "out_work"
    rep_w = run_u_local(rid_w, output_dir=out_w, state_root=sr_w, tech_memory_mode="deterministic")
    assert rep_w["status"] == "ok"
    assert rep_w["g5_verification"]["ok"] is True
    assert rep_w["g5_verification"]["strategy_hit_count"] == 0
    assert rep_w["g5_verification"]["unverified_number_count"] == 0
    assert rep_w["g2_dual_scan_verification"]["ok"] is True
    assert rep_w["g2_dual_scan_verification"]["scanner_a_hits"] == 0
    assert rep_w["g2_dual_scan_verification"]["scanner_b_hits"] == 0

    tm_w = json.loads((_u_payload(out_w) / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert tm_w["falsified_md_present"] is True
    assert tm_w["falsified_md_source"] == "work/FALSIFIED.md"
    # Host-proven falsified_cert for falsified_w is prioritized before note dedup!
    assert any(d["evidence_ref"] == f"ev:eval/{falsified_w}" for d in tm_w["falsified_dead_ends"])
    assert not any("Spectral graph pooling" in d["hypothesis_tried"] for d in tm_w["falsified_dead_ends"])
    assert any(
        "Spectral graph pooling" in u["hypothesis"] and u["status"] == "pending_test"
        for u in tm_w["unverified_hypotheses"]
    )

    bundle_w = _u_payload(out_w) / "readonly_notes_bundle"
    f_red_path = bundle_w / "FALSIFIED_REDACTED.md"
    assert f_red_path.is_file()
    assert stat.S_IMODE(f_red_path.stat().st_mode) == 0o600
    f_red_txt = f_red_path.read_text(encoding="utf-8")
    assert "alt_tok_canary_work_987654" not in f_red_txt
    assert "/home/alice/secret.env" not in f_red_txt
    assert "Suggested starting point" not in f_red_txt
    assert "[REDACTED_STRATEGY_DIRECTIVE]" in f_red_txt

    man_w = json.loads((bundle_w / "BUNDLE_MANIFEST.json").read_text(encoding="utf-8"))
    assert man_w["falsified_present"] is True
    assert man_w["falsified_source"] == "work/FALSIFIED.md"
    assert man_w["falsified_staged"] is True
    assert man_w["files"]["FALSIFIED_REDACTED.md"]["sha256"] == sha256_file(f_red_path)
    assert man_w["falsified_redacted_sha256"] == sha256_file(f_red_path)
    assert rep_w["readonly_notes_bundle_summary"]["falsified_redacted_sha256"] == sha256_file(f_red_path)

    # Zero raw host paths anywhere in outputs or diagnostics
    for fp in out_w.rglob("*"):
        if fp.is_file():
            txt = fp.read_text(encoding="utf-8")
            assert str(tmp_path) not in txt
            assert "alt_tok_canary_work_987654" not in txt

    # Case C: Both trajectory/FALSIFIED.md AND work/FALSIFIED.md exist -> trajectory/FALSIFIED.md wins!
    traj_dir = rp_w / "trajectory"
    traj_dir.mkdir(parents=True, exist_ok=True)
    (traj_dir / "FALSIFIED.md").write_text(
        "# FALSIFIED\n\n"
        "## F9: Trajectory priority marker hypothesis\n"
        "- Status: falsified\n"
        "- Hypothesis: Polynomial degree interaction features from trajectory ledger.\n"
        "- Applicable conditions: Baseline tabular feature pipeline.\n"
        "- Counterexample / Evidence: Validation consistency degraded across folds.\n",
        encoding="utf-8",
    )
    out_prio = tmp_path / "out_prio"
    rep_prio = run_u_local(rid_w, output_dir=out_prio, state_root=sr_w, tech_memory_mode="deterministic")
    assert rep_prio["status"] == "ok"
    tm_prio = json.loads((_u_payload(out_prio) / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert tm_prio["falsified_md_source"] == "trajectory/FALSIFIED.md"
    assert any("Trajectory priority marker" in d["hypothesis_tried"] for d in tm_prio["falsified_dead_ends"])
    assert not any("Target tail clipping" in d["hypothesis_tried"] for d in tm_prio["falsified_dead_ends"])
    f_prio_txt = (_u_payload(out_prio) / "readonly_notes_bundle/FALSIFIED_REDACTED.md").read_text(encoding="utf-8")
    assert "Trajectory priority marker" in f_prio_txt
    assert "Target tail clipping" not in f_prio_txt


def test_task1_falsified_md_symlink_and_ancestor_symlink_rejected_fail_closed(tmp_path: Path) -> None:
    """Task 1: Reject leaf symlink (work/FALSIFIED.md, trajectory/FALSIFIED.md) AND ancestor symlink (work -> outside)."""
    outside = tmp_path / "outside_secret"
    outside.mkdir(parents=True)
    secret_doc = outside / "FALSIFIED.md"
    secret_doc.write_text("## SecretLeak: External file outside run_dir\n- Status: falsified\n", encoding="utf-8")

    # Subcase 1: Direct leaf symlink at work/FALSIFIED.md
    sr1, rid1, _t0_1, _best_1 = _make_kaggle_run(tmp_path / "s1", "gen2-sym-leaf-r1")
    work1 = tmp_path / "s1/runs" / rid1 / "work"
    work1.mkdir(parents=True, exist_ok=True)
    os.symlink(str(secret_doc), str(work1 / "FALSIFIED.md"))
    out1 = tmp_path / "out_sym1"
    rep1 = run_u_local(rid1, output_dir=out1, state_root=sr1, tech_memory_mode="deterministic")
    assert rep1["status"] == "ok"
    out1_p = _u_payload(out1)
    tm1 = json.loads((out1_p / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert "falsified_md_symlink_rejected" in tm1["diagnostics"]
    assert tm1["falsified_md_present"] is False
    assert not (out1_p / "readonly_notes_bundle/FALSIFIED_REDACTED.md").exists()
    assert "SecretLeak" not in (out1_p / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8")

    # Subcase 2: Ancestor symlink at work/ pointing outside run_dir
    sr2, rid2, _t0_2, _best_2 = _make_kaggle_run(tmp_path / "s2", "gen2-sym-anc-r1")
    os.symlink(str(outside), str(tmp_path / "s2/runs" / rid2 / "work"))
    out2 = tmp_path / "out_sym2"
    rep2 = run_u_local(rid2, output_dir=out2, state_root=sr2, tech_memory_mode="deterministic")
    assert rep2["status"] == "ok"
    out2_p = _u_payload(out2)
    tm2 = json.loads((out2_p / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert "falsified_md_symlink_rejected" in tm2["diagnostics"]
    assert tm2["falsified_md_present"] is False
    assert not (out2_p / "readonly_notes_bundle/FALSIFIED_REDACTED.md").exists()
    assert "SecretLeak" not in (out2_p / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8")

    # Subcase 3: trajectory/FALSIFIED.md is a symlink while work/FALSIFIED.md is regular -> fail-closed (no silent bypass)
    sr3, rid3, _t0_3, _best_3 = _make_kaggle_run(tmp_path / "s3", "gen2-sym-traj-r1")
    rp3 = tmp_path / "s3/runs" / rid3
    (rp3 / "trajectory").mkdir(parents=True, exist_ok=True)
    (rp3 / "work").mkdir(parents=True, exist_ok=True)
    os.symlink(str(secret_doc), str(rp3 / "trajectory/FALSIFIED.md"))
    (rp3 / "work/FALSIFIED.md").write_text("## FallbackEntry: Regular work file\n- Status: falsified\n", encoding="utf-8")
    out3 = tmp_path / "out_sym3"
    rep3 = run_u_local(rid3, output_dir=out3, state_root=sr3, tech_memory_mode="deterministic")
    assert rep3["status"] == "ok"
    out3_p = _u_payload(out3)
    tm3 = json.loads((out3_p / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert "falsified_md_symlink_rejected" in tm3["diagnostics"]
    assert tm3["falsified_md_present"] is False
    assert not (out3_p / "readonly_notes_bundle/FALSIFIED_REDACTED.md").exists()


# ---------------------------------------------------------------------------
# Task 2: Host Execution Failure Separation, G5 Anti-Ranking, Multi-Round Carry-Over
# ---------------------------------------------------------------------------


def test_task2_host_execution_failures_pending_test_not_falsified_and_mode_off(tmp_path: Path) -> None:
    """Task 2: Host timeout/OOM/error/cancelled -> pending_test; below_t0 & wrong_ruler_rejected stay falsified."""
    sr, rid, _t0_eid, _best_eid = _make_kaggle_run(tmp_path, "gen2-pending-sep-r1")

    # Add Host-observed execution failures (MUST land in unverified_hypotheses as pending_test, NOT falsified!)
    eid_oom = _add_eval_row(sr, rid, sha_hex="1" * 64, state="error", error="CUDA out of memory", stage="train")
    eid_timeout = _add_eval_row(sr, rid, sha_hex="2" * 64, state="timeout", error="timed out during eval", stage="score")
    eid_cancel = _add_eval_row(sr, rid, sha_hex="3" * 64, state="cancelled", error="infra_aborted", stage="score")
    eid_running = _add_eval_row(sr, rid, sha_hex="4" * 64, state="running", stage="score")

    # Add true Host-proven falsifications (MUST remain in CERTS falsified_fact & falsified_dead_ends!)
    eid_below = _add_eval_row(sr, rid, sha_hex="5" * 64, state="scored", dev_score=0.50, delivery_ready=True)
    eid_wrong_ruler = _add_eval_row(
        sr, rid, sha_hex="6" * 64, state="scored", dev_score=0.90, metric="rmse", fold="3fold", seed=99
    )

    out_det = tmp_path / "out_det"
    rep = run_u_local(rid, output_dir=out_det, state_root=sr, tech_memory_mode="deterministic")
    assert rep["status"] == "ok"
    assert rep["g5_verification"]["ok"] is True
    assert rep["g2_dual_scan_verification"]["ok"] is True

    certs = [json.loads(ln) for ln in (_u_payload(out_det) / "CERTS.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    falsified_entities = {c["entity_id"] for c in certs if c["claim_kind"] == "falsified_fact"}
    assert eid_below in falsified_entities
    assert eid_wrong_ruler in falsified_entities
    for exec_eid in (eid_oom, eid_timeout, eid_cancel, eid_running):
        assert exec_eid not in falsified_entities

    tm = json.loads((_u_payload(out_det) / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    de_evs = {d["evidence_ref"] for d in tm["falsified_dead_ends"]}
    uh_evs = {u["evidence_ref"] for u in tm["unverified_hypotheses"]}
    assert f"ev:eval/{eid_below}" in de_evs
    assert f"ev:eval/{eid_wrong_ruler}" in de_evs
    for exec_eid in (eid_oom, eid_timeout, eid_cancel, eid_running):
        assert f"ev:eval/{exec_eid}" in uh_evs
        assert f"ev:eval/{exec_eid}" not in de_evs

    # Verify closed-set schema & strict opaque ID ordering
    uh_ids = [u["hypothesis_id"] for u in tm["unverified_hypotheses"]]
    assert uh_ids == sorted(uh_ids)
    for u in tm["unverified_hypotheses"]:
        assert validate_unverified_hypothesis(u) == []
        assert u["status"] == "pending_test"

    tree_txt = (_u_payload(out_det) / "TREE_NEXT.md").read_text(encoding="utf-8")
    assert "## 待测 / 未验证假设（无序客观清单）" in tree_txt
    assert "unordered_factual_list_sorted_by_opaque_id_no_ranking_no_directive" in tree_txt
    # Rendered order in TREE_NEXT.md matches opaque hash ID sort order
    positions = [tree_txt.index(hid) for hid in uh_ids]
    assert positions == sorted(positions)
    brief_txt = (_u_payload(out_det) / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8")
    assert "## 待测 / 未验证假设（无序客观清单）" not in brief_txt

    # Also verify tech_memory_mode="off" still emits Host-observed unverified section cleanly in TREE_NEXT.md!
    out_off = tmp_path / "out_off"
    rep_off = run_u_local(rid, output_dir=out_off, state_root=sr, tech_memory_mode="off")
    assert rep_off["status"] == "ok"
    assert rep_off["unverified_hypothesis_count"] == 4
    tree_off = (_u_payload(out_off) / "TREE_NEXT.md").read_text(encoding="utf-8")
    assert "## 待测 / 未验证假设（无序客观清单）" in tree_off
    for exec_eid in (eid_oom, eid_timeout, eid_cancel, eid_running):
        assert exec_eid in tree_off


def test_task2_g5_rejects_priority_ranking_directives_and_enforces_opaque_id_sort(tmp_path: Path) -> None:
    """Task 2: Reject priority/ranking/directive/tweak text & crafted ordered IDs in unverified_hypotheses."""
    sr, rid, _t0, best_eid = _make_kaggle_run(tmp_path, "gen2-uh-g5-r1")

    backend = _StubBackend(
        SynthesizerRawResult(
            backend_mode="llm",
            mechanism_changes=[],
            falsified_dead_ends=[],
            unverified_hypotheses=[
                {
                    "hypothesis_id": "uh-0001-bad-rank",
                    "hypothesis": "Top-ranked spectral encoder hypothesis",
                    "status": "pending_test",
                    "applicable_conditions": "Grouped fold setup",
                    "unverified_reason": "CUDA OOM before scoring.",
                    "evidence_ref": "ev:falsified/l10",
                    "provenance_run_id": rid,
                    "carried_forward": False,
                },
                {
                    "hypothesis_id": "uh-0002-bad-zh-rank",
                    "hypothesis": "排序第一的特征交互模块",
                    "status": "pending_test",
                    "applicable_conditions": "基线特征集",
                    "unverified_reason": "运行超时未测。",
                    "evidence_ref": "ev:falsified/l11",
                    "provenance_run_id": rid,
                    "carried_forward": False,
                },
                {
                    "hypothesis_id": "uh-0003-bad-directive",
                    "hypothesis": "Residual attention branch",
                    "status": "pending_test",
                    "applicable_conditions": "Full batch setup",
                    "unverified_reason": "Runtime error occurred; test this first in next round.",
                    "evidence_ref": "ev:falsified/l12",
                    "provenance_run_id": rid,
                    "carried_forward": False,
                },
                {
                    "hypothesis_id": "uh-0004-bad-tweak",
                    "hypothesis": "Adaptive margin loss",
                    "status": "pending_test",
                    "applicable_conditions": "Standard training setup",
                    "unverified_reason": "Aborted early; try tweaking weight decay.",
                    "evidence_ref": "ev:falsified/l13",
                    "provenance_run_id": rid,
                    "carried_forward": False,
                },
                {
                    "hypothesis_id": "uh-0005-bad-num",
                    "hypothesis": "Graph pooling block",
                    "status": "pending_test",
                    "applicable_conditions": "Single GPU setup",
                    "unverified_reason": "Timed out after 31s with 128MB spike.",
                    "evidence_ref": "ev:falsified/l14",
                    "provenance_run_id": rid,
                    "carried_forward": False,
                },
                {
                    "hypothesis_id": "uh-0006-bad-marker",
                    "hypothesis": "[CHAMP-LB] spoofed header",
                    "status": "pending_test",
                    "applicable_conditions": "Any",
                    "unverified_reason": "OOM crash.",
                    "evidence_ref": "ev:falsified/l15",
                    "provenance_run_id": rid,
                    "carried_forward": False,
                },
                # Two clean factual entries with deliberately crafted non-opaque IDs to prove IDs are recomputed!
                {
                    "hypothesis_id": "uh-zzzz-second",
                    "hypothesis": "Wavelet transform feature block on raw signal",
                    "status": "pending_test",
                    "applicable_conditions": "Clean fold split without leakage",
                    "unverified_reason": "Runtime timeout before scoring completed.",
                    "evidence_ref": "ev:falsified/l20",
                    "provenance_run_id": rid,
                    "carried_forward": False,
                },
                {
                    "hypothesis_id": "uh-0000-first",
                    "hypothesis": "Contrastive pretraining encoder on unlabeled train inputs",
                    "status": "pending_test",
                    "applicable_conditions": "Clean fold split without leakage",
                    "unverified_reason": "CUDA out-of-memory execution failure before scoring.",
                    "evidence_ref": "ev:falsified/l21",
                    "provenance_run_id": rid,
                    "carried_forward": False,
                },
            ],
        )
    )

    out_dir = tmp_path / "out_g5"
    rep = run_u_local(
        rid,
        output_dir=out_dir,
        state_root=sr,
        tech_memory_mode="llm",
        synthesizer_backend=backend,
    )
    assert rep["status"] == "ok"
    assert rep["g5_verification"]["ok"] is True
    assert rep["g5_verification"]["strategy_hit_count"] == 0
    assert rep["g5_verification"]["unverified_number_count"] == 0
    assert rep["g2_dual_scan_verification"]["ok"] is True

    tm = json.loads((_u_payload(out_dir) / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert len(tm["unverified_hypotheses"]) == 2
    ids = [u["hypothesis_id"] for u in tm["unverified_hypotheses"]]
    assert ids == sorted(ids)
    # Crafted IDs were NOT trusted; opaque SHA256 hash IDs were enforced!
    assert "uh-0000-first" not in ids and "uh-zzzz-second" not in ids
    for u in tm["unverified_hypotheses"]:
        assert validate_unverified_hypothesis(u) == []

    rej_codes = [r["reason_code"] for r in tm["rejected_diagnostics"]]
    assert rej_codes.count("g5_strategy_word_rejected") == 4
    assert "ungrounded_numeric_rejected" in rej_codes
    assert "marker_injection_rejected" in rej_codes


def test_task2_multi_round_unverified_carryover_resolution_and_dedup(tmp_path: Path) -> None:
    """Task 2: Carry forward unresolved pending_test across rounds; drop once falsified/verified; deterministic dedup."""
    u_root = tmp_path / "u_local_chain"
    u_root.mkdir(parents=True)

    # Round 1: Hyp A (pending OOM), Hyp B (pending timeout), Host eval C (execution timeout)
    sr1, rid1, _t0_1, _best1 = _make_kaggle_run(tmp_path / "r1", "gen2-uh-chain-r1")
    eid_c = _add_eval_row(sr1, rid1, sha_hex="c" * 64, state="timeout", error="timed out")
    w1 = tmp_path / "r1/runs" / rid1 / "work"
    w1.mkdir(parents=True, exist_ok=True)
    (w1 / "FALSIFIED.md").write_text(
        "# FALSIFIED\n\n"
        "## H1: Spectral wavelet pooling\n"
        "- Status: pending_test (OOM)\n"
        "- Hypothesis: Spectral wavelet pooling over sequence channels.\n"
        "- Applicable conditions: Grouped fold setup.\n"
        "- Evidence: CUDA OOM execution failure before scoring.\n\n"
        "## H2: Sparse attention residual gate\n"
        "- Status: 待测 (timeout)\n"
        "- Hypothesis: Sparse attention residual gate on encoder blocks.\n"
        "- Applicable conditions: Grouped fold setup.\n"
        "- Evidence: Execution timeout during training.\n",
        encoding="utf-8",
    )
    out_r1 = u_root / rid1
    rep1 = run_u_local(rid1, output_dir=out_r1, state_root=sr1, tech_memory_mode="deterministic")
    assert rep1["status"] == "ok"
    tm1 = json.loads((_u_payload(out_r1) / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert tm1["unverified_hypothesis_count"] == 3
    uh_a = next(u for u in tm1["unverified_hypotheses"] if "Spectral wavelet pooling" in u["hypothesis"])
    uh_b = next(u for u in tm1["unverified_hypotheses"] if "Sparse attention residual gate" in u["hypothesis"])
    assert any(u["evidence_ref"] == f"ev:eval/{eid_c}" for u in tm1["unverified_hypotheses"])

    # Round 2: H1 still untouched (carried forward!), H2 now FALSIFIED in FALSIFIED.md (resolved!), H3 new pending_test
    sr2, rid2, _t0_2, _best2 = _make_kaggle_run(tmp_path / "r2", "gen2-uh-chain-r2")
    w2 = tmp_path / "r2/runs" / rid2 / "work"
    w2.mkdir(parents=True, exist_ok=True)
    (w2 / "FALSIFIED.md").write_text(
        "# FALSIFIED\n\n"
        "## H2: Sparse attention residual gate\n"
        "- Status: falsified\n"
        "- Hypothesis: Sparse attention residual gate on encoder blocks.\n"
        "- Applicable conditions: Grouped fold setup.\n"
        "- Evidence: Completed clean evaluation and degraded validation consistency.\n\n"
        "## H3: Cosine temperature annealing head\n"
        "- Status: unverified\n"
        "- Hypothesis: Cosine temperature annealing head for calibration.\n"
        "- Applicable conditions: Grouped fold setup.\n"
        "- Evidence: Worker crashed with runtime error before scoring.\n",
        encoding="utf-8",
    )
    out_r2 = u_root / rid2
    rep2 = run_u_local(
        rid2,
        output_dir=out_r2,
        state_root=sr2,
        tech_memory_mode="deterministic",
        prior_u_local_dir=out_r1,
        allowed_prior_roots=(u_root,),
    )
    assert rep2["status"] == "ok"
    tm2 = json.loads((_u_payload(out_r2) / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    uh2_hyps = [u["hypothesis"] for u in tm2["unverified_hypotheses"]]
    # H1 carried forward with same opaque ID; H2 resolved (dropped from unverified, present in falsified_dead_ends); H3 added!
    assert any("Spectral wavelet pooling" in h for h in uh2_hyps)
    carried_h1 = next(u for u in tm2["unverified_hypotheses"] if "Spectral wavelet pooling" in u["hypothesis"])
    assert carried_h1["carried_forward"] is True
    assert carried_h1["hypothesis_id"] == uh_a["hypothesis_id"]
    assert carried_h1["provenance_run_id"] == rid1
    assert not any("Sparse attention residual gate" in h for h in uh2_hyps)
    assert any("Sparse attention residual gate" in d["hypothesis_tried"] for d in tm2["falsified_dead_ends"])
    assert any("Cosine temperature annealing head" in h for h in uh2_hyps)
    assert any(u["evidence_ref"] == f"ev:eval/{eid_c}" and u["carried_forward"] is True for u in tm2["unverified_hypotheses"])

    # Round 3: H1 repeated as pending (MUST dedup to 1!), H3 now VERIFIED via scored eval in NOTES.md (resolved!)
    sr3, rid3, _t0_3, best3 = _make_kaggle_run(tmp_path / "r3", "gen2-uh-chain-r3")
    rp3 = tmp_path / "r3/runs" / rid3
    (rp3 / "trajectory").mkdir(parents=True, exist_ok=True)
    (rp3 / "work").mkdir(parents=True, exist_ok=True)
    (rp3 / "trajectory/NOTES.md").write_text(
        "# Round 3 Ledger\n\n"
        f"## Cosine temperature annealing head ({best3})\n"
        "- Implemented cosine temperature annealing head for calibration and verified clean fold scoring.\n",
        encoding="utf-8",
    )
    (rp3 / "work/FALSIFIED.md").write_text(
        "# FALSIFIED\n\n"
        "## H1: Spectral wavelet pooling\n"
        "- Status: pending_test\n"
        "- Hypothesis: Spectral wavelet pooling over sequence channels.\n"
        "- Applicable conditions: Grouped fold setup.\n"
        "- Evidence: Still awaiting memory-safe batch evaluation.\n",
        encoding="utf-8",
    )
    out_r3 = u_root / rid3
    rep3 = run_u_local(
        rid3,
        output_dir=out_r3,
        state_root=sr3,
        tech_memory_mode="deterministic",
        prior_u_local_dir=out_r2,
        allowed_prior_roots=(u_root,),
    )
    assert rep3["status"] == "ok"
    tm3 = json.loads((_u_payload(out_r3) / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    h1_matches = [u for u in tm3["unverified_hypotheses"] if "Spectral wavelet pooling" in u["hypothesis"]]
    assert len(h1_matches) == 1
    assert not any("Cosine temperature annealing head" in u["hypothesis"] for u in tm3["unverified_hypotheses"])


# ---------------------------------------------------------------------------
# Task 3: v0.1.2 Alt-Worker Token Redaction (Scanner A+B) & Sidecar models.json Whitelist
# ---------------------------------------------------------------------------


def test_task3_v012_alt_worker_token_redaction_and_dual_scanners() -> None:
    """Task 3: GEN2_ALT_WORKER_TOKEN, X-RSI-Alt-Token, alt_worker_token, alt-worker-state.json (incl. Base64)."""
    ctx = ChainRedactionContext(
        lane="live",
        lane_salt="test-v012-alt-worker-salt",
        chain_root="v012-alt-chain",
    )
    sc_a = RuleStructuredScanner(deny_list=ctx.resolve_deny_list())
    sc_b = IndependentByteEntropyScanner(deny_list=ctx.resolve_deny_list())

    b64_env = base64.b64encode(b"GEN2_ALT_WORKER_TOKEN=b64_env_tok_987654").decode("ascii")
    b64_hdr_unpadded = base64.b64encode(b"X-RSI-Alt-Token: b64_hdr_tok_54321").decode("ascii").rstrip("=")
    b64_json = base64.b64encode(b'{"X-RSI-Alt-Token": "b64_json_tok_112233"}').decode("ascii")
    b64_alt_state = base64.b64encode(b"/scratch/alt-worker-state.json").decode("ascii").rstrip("=")

    canary_records: list[tuple[str, dict[str, Any], str]] = [
        ("env_assign", {"text": "+export GEN2_ALT_WORKER_TOKEN=env_tok_canary_1111"}, "env_tok_canary_1111"),
        ("inline_env", {"text": "docker run -e GEN2_ALT_WORKER_TOKEN=inline_tok_2222 worker"}, "inline_tok_2222"),
        ("low_ent_alt", {"text": "alt_worker_token=aaaaaaaa"}, "aaaaaaaa"),
        ("http_header", {"text": "curl -H 'X-RSI-Alt-Token: hdr_tok_canary_3333' http://localhost:8080"}, "hdr_tok_canary_3333"),
        ("short_header", {"text": "X-RSI-Alt-Token: tok99"}, "tok99"),
        ("dict_hyphen", {"headers": {"X-RSI-Alt-Token": "dict_hdr_4444"}}, "dict_hdr_4444"),
        ("dict_underscore", {"config": {"alt_worker_token": "dict_under_5555"}}, "dict_under_5555"),
        ("dict_gen2", {"env_map": {"GEN2_ALT_WORKER_TOKEN": "dict_gen2_6666"}}, "dict_gen2_6666"),
        ("dict_alt_hyphen", {"config": {"alt-worker-token": "dict_hyph_7777"}}, "dict_hyph_7777"),
        ("embedded_json_tool", {"role": "toolResult", "content": '{"X-RSI-Alt-Token": "emb_tok_8888"}'}, "emb_tok_8888"),
        ("state_file_path", {"text": "Loaded state from /scratch/alt-worker-state.json cleanly."}, "alt-worker-state.json"),
        ("state_file_bare", {"text": "Inspect alt-worker-state.json for state."}, "alt-worker-state.json"),
        ("b64_env", {"text": f"encoded={b64_env}"}, b64_env),
        ("b64_hdr_unpadded", {"text": f"hdr={b64_hdr_unpadded}"}, b64_hdr_unpadded),
        ("b64_json", {"text": f"cfg={b64_json}"}, b64_json),
        ("b64_state", {"text": f"st={b64_alt_state}"}, b64_alt_state),
    ]

    for label, rec, canary in canary_records:
        # BOTH Scanner A and Scanner B MUST detect the unredacted form independently!
        a_before = sc_a.scan_record(rec, root_location=f"raw_{label}[0]")
        b_before = sc_b.scan_record(rec, root_location=f"raw_{label}[0]")
        assert len(a_before) >= 1, f"Scanner A missed {label}: {rec}"
        assert len(b_before) >= 1, f"Scanner B missed {label}: {rec}"

        # Redactor MUST scrub it cleanly and pass BOTH scanners with 0/0 hits!
        res = redact_batch([rec], context=ctx)
        assert res["status"] == "passed", f"redact_batch failed for {label}: {res['quarantine_events']}"
        assert res["scanner_a_hits"] == 0
        assert res["scanner_b_hits"] == 0
        pub_str = json.dumps(res["published_records"], ensure_ascii=False)
        assert canary not in pub_str, f"Canary {canary!r} survived redaction in {label}: {pub_str}"


def test_task3_sidecar_whitelist_strictly_ignores_child_models_json(tmp_path: Path) -> None:
    """Task 3: sidecar.py strictly ignores 0600 models.json (containing X-RSI-Alt-Token) inside /scratch/subagents/<job_id>/."""
    state_root = tmp_path / "state"
    run_dir = tmp_path / "runs/gen2-v012-models-r1"
    scratch_root = tmp_path / "scratch"
    scratch = scratch_root / "gen2-v012-models-r1.abcd"
    live_lake = tmp_path / "lake-live"
    res_lake = tmp_path / "lake-research"

    jdir = _make_job(scratch, "sub-alt-001", include_summary=True, include_steering=False)
    models_path = jdir / "models.json"
    models_canary = "alt_worker_secret_canary_99998888"
    models_path.write_text(
        json.dumps(
            {
                "providers": {
                    "alt-fable": {
                        "baseUrl": "http://127.0.0.1:18080/v1",
                        "headers": {"X-RSI-Alt-Token": models_canary},
                    }
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    os.chmod(models_path, 0o600)
    (jdir / "alt-worker-state.json").write_text('{"GEN2_ALT_WORKER_TOKEN": "state_secret_7777"}\n', encoding="utf-8")
    os.chmod(jdir / "alt-worker-state.json", 0o600)

    _make_parent_session(run_dir, starts=[("tc-alt-1", "sub-alt-001")], dones=["sub-alt-001"])
    _write_json(run_dir / "SEAL.json", {"refs": ["e-1"]})
    _write_json(
        state_root / "gen2-v012-models-r1/RUN.json",
        {
            "run_id": "gen2-v012-models-r1",
            "run_path": str(run_dir),
            "host": "gpu16",
            "phase": "sealed",
            "box_stopped": True,
            "writer_exited_at": 1796600500.0,
            "scratch": str(scratch),
            "container_name": None,
            "container_id": None,
        },
    )

    # 1. LocalAndSshTransport.inspect_scratch_jobs ignores models.json & alt-worker-state.json completely
    local_tx = LocalAndSshTransport(local_host="gpu16", allowed_scratch_roots=(scratch_root,))
    scan = local_tx.inspect_scratch_jobs("gpu16", str(scratch))
    assert scan.error is None
    assert "sub-alt-001" in scan.jobs
    assert "models.json" not in scan.jobs["sub-alt-001"].files
    assert "alt-worker-state.json" not in scan.jobs["sub-alt-001"].files
    assert "sub-alt-001" not in scan.non_regular_job_entries

    # 2. Direct pull_job_to_staging refuses models.json fail-closed
    with pytest.raises(TransportVerificationError, match="non-whitelisted or secret"):
        local_tx.pull_job_to_staging("gpu16", str(scratch), "sub-alt-001", tmp_path / "bad_stage", ["models.json"])

    # 3. Even if a custom/mock transport reports models.json in scan.jobs, archive_single_job ignores it!
    fake_tx = FakeWorkerTransport(running_by_host={"gpu16": set()})
    manifest = run_sidecar_archive(
        state_root=state_root,
        live_lake_root=live_lake,
        research_lake_root=res_lake,
        transport=fake_tx,
    )
    assert manifest["totals"]["archived_ok"] == 1
    assert manifest["totals"]["tier_A"] == 1
    assert manifest["errors"] == []

    pub_job_dir = live_lake / "l0/subagents/live/gen2-v012-models-r1/sub-alt-001"
    assert not (pub_job_dir / "models.json").exists()
    assert not (pub_job_dir / "alt-worker-state.json").exists()
    rec = json.loads((pub_job_dir / "ARCHIVED.json").read_text(encoding="utf-8"))
    assert "models.json" not in rec["files"]
    assert "alt-worker-state.json" not in rec["files"]

    # Zero token canary anywhere in the published lake!
    for fp in live_lake.rglob("*"):
        if fp.is_file():
            txt = fp.read_text(encoding="utf-8", errors="replace")
            assert models_canary not in txt
            assert "state_secret_7777" not in txt


def test_task1_task2_flat_bullet_table_cn_429_pending_and_brief_routing(tmp_path: Path) -> None:
    """Task 1 & 2: Flat bullets, ASCII & fullwidth pipe tables, CN 429/infra/mixed headings, champion protection, Kaggle vs Darvin brief routing."""
    sr, rid, _t0, best_eid = _make_kaggle_run(tmp_path / "kag", "gen2-flat-tbl-cn-r1")
    falsified_eid = _add_eval_row(sr, rid, sha_hex="7" * 64, state="scored", dev_score=0.48, delivery_ready=True)
    falsified_eid2 = _add_eval_row(sr, rid, sha_hex="6" * 64, state="scored", dev_score=0.45, delivery_ready=True)
    rp = tmp_path / "kag/runs" / rid
    (rp / "work").mkdir(parents=True, exist_ok=True)
    (rp / "trajectory").mkdir(parents=True, exist_ok=True)

    (rp / "work/FALSIFIED.md").write_text(
        "# Falsified Hypotheses\n\n"
        "- [FALSIFIED] Linear spline smoothing | conditions: grouped split | evidence: degraded validation fold stability\n"
        "- [待测] Multi-scale wavelet convolution | conditions: full batch GPU | evidence: CUDA OOM execution failure\n\n"
        "## 实验台账\n"
        "| Hypothesis | Status | Conditions | Evidence |\n"
        "| --- | --- | --- | --- |\n"
        "| Pairwise rank loss | falsified | standard split | regressed fold consistency |\n"
        "| Deep GNN message passing | pending | grouped split | awaiting eval slot |\n"
        "| Multi-head bilinear fusion | pending_test | grouped split | queued on worker |\n"
        "| Cross-domain adapter | unverified | full feature set | not scored |\n"
        "| Fourier basis features | 未验证 | raw inputs | skipped due to time cap |\n"
        "| Giant MoE router | oom | single GPU | CUDA out of memory |\n"
        "| Large graph transformer | timeout | full graph input | timed out before scoring |\n"
        "| Custom Triton kernel | error | fp16 mode | Traceback in kernel launcher |\n"
        "| 跨层注意力剪枝 | 中断 | 单卡训练 | 触发429 budget_in_flight后退出 |\n"
        f"| 谱归一化正则 | 已证伪 | 全量五折 | 候选{falsified_eid}复测仍回退，此前基础设施故障已修复 |\n"
        "| 缺失字段核查 | 已证伪 | 数据清洗 | The input field Second choice is missing. |\n"
        "| 日志空值核查 | 已证伪 | 导入阶段 | 原始日志字段‘首选：’在导入时为空 |\n"
        "| 非法连字符策略 | 已证伪 | 调度 | Second-choice: train another model. |\n\n"
        "## 已证伪与待测账本\n"
        "｜ 假设 ｜ 状态 ｜ 适用条件 ｜ 证据 ｜\n"
        "｜ --- ｜ --- ｜ --- ｜ --- ｜\n"
        "｜ 图注意力残差块 ｜ 等待复测 ｜ 单卡训练 ｜ 子代理触发 429 budget_in_flight 零工具早退 ｜\n"
        "｜ 多分辨率卷积头 ｜ 基础设施故障 ｜ 跨机借卡 ｜ 节点网络抖动导致中断未出分 ｜\n"
        f"｜ 残差缩放系数 ｜ 已证伪 ｜ 标准五折 ｜ 候选{falsified_eid2}复测仍回退 ｜\n",
        encoding="utf-8",
    )
    (rp / "trajectory/NOTES.md").write_text(
        "# 实验记录\n\n"
        f"## 冠军\n- 当前最佳候选{best_eid}已通过宿主评测；先前子方案曾退化但不影响当前冠军。\n\n"
        "## H7: Stochastic weight averaging\n"
        "- Worker crashed with runtime error (unverified, 待测) before eval finished.\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_flat"
    rep = run_u_local(rid, output_dir=out_dir, state_root=sr, tech_memory_mode="deterministic")
    assert rep["status"] == "ok" and rep["g5_verification"]["ok"] is True
    assert rep["tree_g5_verification"]["ok"] is True and rep["g2_dual_scan_verification"]["ok"] is True

    tm = json.loads((_u_payload(out_dir) / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    de_hyps = [d["hypothesis_tried"] for d in tm["falsified_dead_ends"]]
    uh_hyps = [u["hypothesis"] for u in tm["unverified_hypotheses"]]
    de_evs = {d["evidence_ref"] for d in tm["falsified_dead_ends"]}
    uh_evs = {u["evidence_ref"] for u in tm["unverified_hypotheses"]}

    for must_de in ("Linear spline smoothing", "Pairwise rank loss", "缺失字段核查", "日志空值核查"):
        assert any(must_de in h for h in de_hyps)
    assert f"ev:eval/{falsified_eid}" in de_evs and f"ev:eval/{falsified_eid}" not in uh_evs
    assert f"ev:eval/{falsified_eid2}" in de_evs and f"ev:eval/{falsified_eid2}" not in uh_evs
    assert f"ev:eval/{best_eid}" not in de_evs
    assert not any("非法连字符策略" in h for h in de_hyps + uh_hyps)

    for must_uh in (
        "wavelet convolution", "Deep GNN message passing", "Multi-head bilinear fusion",
        "Cross-domain adapter", "Fourier basis features", "Giant MoE router",
        "graph transformer", "Custom Triton kernel", "跨层注意力剪枝",
        "图注意力残差块", "多分辨率卷积头", "Stochastic weight averaging",
    ):
        assert any(must_uh.lower() in h.lower() for h in uh_hyps), f"Missing pending: {must_uh}"
        assert not any(must_uh.lower() in h.lower() for h in de_hyps), f"Leaked to falsified: {must_uh}"

    # Kaggle DEV_BRIEF_NEXT references container mount /inputs/gen2/TREE.md and does NOT duplicate tech memory sections
    brief_txt = (_u_payload(out_dir) / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8")
    tree_txt = (_u_payload(out_dir) / "TREE_NEXT.md").read_text(encoding="utf-8")
    assert "Second-choice" not in tree_txt
    assert "/inputs/gen2/TREE.md" in brief_txt and "`TREE_NEXT.md`" not in brief_txt
    assert "## 累计已证伪死路" not in brief_txt and "## 待测 / 未验证假设（无序客观清单）" not in brief_txt

    # Darvin DEV_BRIEF_NEXT retains tech memory sections (no separate /inputs/gen2/TREE.md mount)
    from trajectory_ops.receipts import recompute_host_artifact_hash
    from trajectory_ops.rulers import canonical_judge_digest

    dsr = tmp_path / "darvin_state"
    drid = "darvin-g4-brief-r1"
    drun = tmp_path / "darvin_runs" / drid
    dwork = drun / "work"
    dwork.mkdir(parents=True)
    dhost = dsr / drid / "host"
    dhost.mkdir(parents=True)
    dj = {"task": "darvin", "darvin": {"slug": "obstacle270", "metric": "score", "direction": "maximize", "is_lower_better": False}}
    _write_json(dsr / drid / "JUDGE.json", dj)
    jdig = canonical_judge_digest(dj)

    def _demit(name: str, body: bytes, score: float, *, is_t0: bool = False) -> str:
        f = dwork / name
        f.write_bytes(body)
        ident = {"kind": "file", "entry": name, "sha256": recompute_host_artifact_hash(f), "entry_sha256": sha256_file(f)}
        eid = recompute_eval_id(ident, {}, jdig)
        prom = dhost / "promoted" / eid / name
        prom.parent.mkdir(parents=True, exist_ok=True)
        prom.write_bytes(body)
        ev = {"id": eid, "identity": ident, "prediction_sha": {}, "state": "scored", "dev_score": score, "metric": "score", "delivery": {"delivery_ready": True}}
        if is_t0:
            ev["is_t0"] = True
        _write_json(dhost / "eval" / f"{eid}.json", ev)
        return eid

    dt0 = _demit("t0.py", b"x = 1\n", 0.60, is_t0=True)
    dbest = _demit("best.py", b"x = 2\n", 0.72)
    dbad = _demit("bad.py", b"x = 0\n", 0.52)
    dseal = {"sealed_at": 1796800000.0, "refs": [dbest], "t0_eval_id": dt0, "best_eval_id": dbest}
    dres = {"schema": "darvin-result-v1", "seal": dseal, "best_eval_id": dbest}
    for fn, doc in (("SEAL.json", dseal), ("RESULT.json", dres)):
        _write_json(dhost / fn, doc)
        _write_json(drun / fn, doc)
    _write_json(dsr / drid / "RUN.json", {"run_id": drid, "run_path": str(drun), "phase": "sealed", "writer_exited_at": 1796800000.0, "box_stopped": True, "direction": 1, "t0": {"id": dt0, "dev_score": 0.60, "identity": {}}})
    (dwork / "FALSIFIED.md").write_text(f"# 已证伪\n\n| 假设 | 状态 | 适用条件 | 证据 |\n| --- | --- | --- | --- |\n| 固定阈值滤波 | 已证伪 | 离线评测 | 候选{dbad}分数下降 |\n", encoding="utf-8")
    dout = tmp_path / "out_darvin"
    drep = run_u_local(drid, output_dir=dout, state_root=dsr, tech_memory_mode="deterministic")
    assert drep["status"] in ("ok", "degraded")
    dbrief = (_u_payload(dout) / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8")
    assert "## 累计已证伪死路" in dbrief and "固定阈值滤波" in dbrief


# ---------------------------------------------------------------------------
# Codex Cross-Review Must-Fix #1, #2, #3 & Quick-Fix #1, #2 Regressions
# ---------------------------------------------------------------------------


def test_codex_mf1_host_truth_arbitration_rejects_winner_and_prioritizes_host_certs(tmp_path: Path) -> None:
    """MF #1: FALSIFIED.md accusing Host winner is REJECTED; unscored eval routes to pending_test; Host certs win dedup."""
    sr, rid, _t0_eid, best_eid = _make_kaggle_run(tmp_path, "gen2-mf1-truth-r1")
    falsified_eid = _add_eval_row(sr, rid, sha_hex="7" * 64, state="scored", dev_score=0.55, delivery_ready=True)
    unscored_eid = _add_eval_row(sr, rid, sha_hex="8" * 64, state="timeout", error="timed out")

    rp = tmp_path / "runs" / rid
    work_dir = rp / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "FALSIFIED.md").write_text(
        "# FALSIFIED\n\n"
        "## BadWinnerClaim: Falsely blames Host winner\n"
        "- Status: falsified\n"
        "- Hypothesis: Winner pipeline regressed on local check.\n"
        "- Applicable conditions: Standard grouped fold split.\n"
        f"- Counterexample / Evidence: Candidate {best_eid} regressed vs baseline.\n\n"
        "## UnscoredClaim: Blames unscored timeout candidate as falsified\n"
        "- Status: falsified\n"
        "- Hypothesis: Heavy graph model failed.\n"
        "- Applicable conditions: Full batch split.\n"
        f"- Counterexample / Evidence: Candidate {unscored_eid} did not beat baseline.\n\n"
        "## RealFalsifiedClaim: Matches real Host below_t0 candidate\n"
        "- Status: falsified\n"
        "- Hypothesis: Custom note prose trying to shadow Host below_t0.\n"
        "- Applicable conditions: Grouped fold split.\n"
        f"- Counterexample / Evidence: Candidate {falsified_eid} scored below baseline.\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_mf1"
    rep = run_u_local(rid, output_dir=out_dir, state_root=sr, tech_memory_mode="deterministic")
    assert rep["status"] == "ok"
    assert rep["g5_verification"]["ok"] is True
    assert rep["g2_dual_scan_verification"]["ok"] is True

    tm = json.loads((_u_payload(out_dir) / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    de_evs = [d["evidence_ref"] for d in tm["falsified_dead_ends"]]
    uh_evs = [u["evidence_ref"] for u in tm["unverified_hypotheses"]]

    # 1. Host WINNER MUST NEVER appear in falsified_dead_ends or DEV_BRIEF_NEXT dead ends!
    assert f"ev:eval/{best_eid}" not in de_evs
    assert not any(best_eid in d["hypothesis_tried"] or best_eid in d["objective_failure_reason"] for d in tm["falsified_dead_ends"])
    rej_codes = [r["reason_code"] for r in tm["rejected_diagnostics"]]
    assert "dead_end_contradicts_host_eval_truth" in rej_codes

    # 2. Unscored execution-failed eval MUST be routed to unverified_hypotheses (pending_test), NOT falsified_dead_ends!
    assert f"ev:eval/{unscored_eid}" not in de_evs
    assert f"ev:eval/{unscored_eid}" in uh_evs

    # 3. Host-proven falsified_cert (`below_t0`) wins dedup over note prose for the same eval_id!
    falsified_matches = [d for d in tm["falsified_dead_ends"] if d["evidence_ref"] == f"ev:eval/{falsified_eid}"]
    assert len(falsified_matches) == 1
    assert "below_t0" in falsified_matches[0]["hypothesis_tried"]
    assert "worse than T0 baseline" in falsified_matches[0]["objective_failure_reason"]

    tree_txt = (_u_payload(out_dir) / "TREE_NEXT.md").read_text(encoding="utf-8")
    dead_end_section = tree_txt.split("## 累计已证伪死路", 1)[1].split("## 待测 / 未验证假设", 1)[0]
    assert best_eid not in dead_end_section
    assert unscored_eid not in dead_end_section
    assert falsified_eid in dead_end_section


def test_codex_mf2_agent_dir_ignored_and_cleanup_passes_while_symlink_and_work_still_block(tmp_path: Path) -> None:
    """MF #2: Real agent-dir/ (with 0600 models.json + settings.json) ignored & cleanup-eligible; symlink agent-dir & work/ block."""
    from trajectory_ops.auto_housekeeper import evaluate_and_run_7day_cleanup
    from trajectory_ops.sidecar import discover_runs

    state_root = tmp_path / "state"
    scratch_root = tmp_path / "scratch"
    live_lake = tmp_path / "lake-live"
    res_lake = tmp_path / "lake-research"
    now_ts = 1797600000.0
    old_exit_ts = now_ts - 10 * 86400.0

    def _seed_v012_run(run_id: str, job_id: str) -> tuple[Path, Path]:
        run_dir = tmp_path / "runs" / run_id
        scratch = scratch_root / f"gen2-{run_id}.abcd"
        jdir = _make_job(scratch, job_id, include_summary=True)
        _make_parent_session(run_dir, starts=[("tc-1", job_id)], dones=[job_id])
        _write_json(run_dir / "SEAL.json", {"refs": ["e-1"]})
        _write_json(
            state_root / run_id / "RUN.json",
            {
                "run_id": run_id,
                "run_path": str(run_dir),
                "host": "gpu16",
                "phase": "sealed",
                "box_stopped": True,
                "writer_exited_at": old_exit_ts,
                "scratch": str(scratch),
                "container_name": f"ctr-{run_id}",
                "container_id": None,
            },
        )
        return scratch, jdir

    # Case A: Real agent-dir/ with 0600 models.json (containing X-RSI-Alt-Token) + settings.json -> archives & passes 7d cleanup!
    s_ok, j_ok = _seed_v012_run("v012-agentdir-ok", "sub-ag-001")
    agent_dir = j_ok / "agent-dir"
    agent_dir.mkdir(mode=0o700)
    canary_tok = "agent_dir_alt_tok_canary_556677"
    (agent_dir / "models.json").write_text(
        json.dumps({"headers": {"X-RSI-Alt-Token": canary_tok}}) + "\n", encoding="utf-8"
    )
    os.chmod(agent_dir / "models.json", 0o600)
    (agent_dir / "settings.json").write_text('{"theme": "dark"}\n', encoding="utf-8")

    # Case B: Symlink named agent-dir -> MUST STILL BLOCK!
    s_sym, j_sym = _seed_v012_run("v012-agentdir-sym", "sub-ag-002")
    outside_dir = tmp_path / "outside_target"
    outside_dir.mkdir()
    os.symlink(str(outside_dir), str(j_sym / "agent-dir"))

    # Case C: Real unarchived work/ subdir -> MUST STILL BLOCK 7d cleanup!
    s_work, j_work = _seed_v012_run("v012-work-subdir", "sub-ag-003")
    (j_work / "work").mkdir()
    (j_work / "work/precious.bin").write_bytes(b"do-not-delete")

    class _LocalNoDockerTransport(LocalAndSshTransport):
        def list_running_containers(self, host: str) -> set[str] | None:
            return set()

        def container_is_running(self, host: str, container_ref: str) -> bool | None:
            return False

        def list_container_mount_sources(self, host: str) -> dict[str, set[str]] | None:
            return {}

    tx = _LocalNoDockerTransport(local_host="gpu16", allowed_scratch_roots=(scratch_root,))

    # Inspect scans first
    scan_ok = tx.inspect_scratch_jobs("gpu16", str(s_ok))
    assert scan_ok.error is None
    assert scan_ok.non_regular_job_entries == {}
    assert "agent-dir" not in scan_ok.jobs["sub-ag-001"].files

    scan_sym = tx.inspect_scratch_jobs("gpu16", str(s_sym))
    assert "sub-ag-002" in scan_sym.non_regular_job_entries
    assert "agent-dir" in scan_sym.non_regular_job_entries["sub-ag-002"]

    scan_work = tx.inspect_scratch_jobs("gpu16", str(s_work))
    assert "sub-ag-003" in scan_work.non_regular_job_entries
    assert "work" in scan_work.non_regular_job_entries["sub-ag-003"]

    # Archive all 3 via sidecar
    manifest = run_sidecar_archive(
        state_root=state_root,
        live_lake_root=live_lake,
        research_lake_root=res_lake,
        transport=tx,
        lane_filter="live",
    )
    assert manifest["totals"]["archived_ok"] == 3
    assert manifest["errors"] == []

    # Verify agent-dir was NEVER copied & canary token NEVER leaked into lake!
    pub_ok = live_lake / "l0/subagents/live/v012-agentdir-ok/sub-ag-001"
    assert not (pub_ok / "agent-dir").exists()
    for fp in live_lake.rglob("*"):
        if fp.is_file():
            assert canary_tok not in fp.read_text(encoding="utf-8", errors="replace")

    # Backdate archived_at_utc by 10 days on all 3 receipts and run 7-day cleanup evaluation (dry-run)
    old_arch_iso = "2026-11-28T00:00:00Z"
    for rid_c, jid_c in (
        ("v012-agentdir-ok", "sub-ag-001"),
        ("v012-agentdir-sym", "sub-ag-002"),
        ("v012-work-subdir", "sub-ag-003"),
    ):
        rp_j = live_lake / "l0/subagents/live" / rid_c / jid_c / "ARCHIVED.json"
        doc = json.loads(rp_j.read_text(encoding="utf-8"))
        doc["archived_at_utc"] = old_arch_iso
        rp_j.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    discovered = discover_runs(state_root, transport=tx)
    cleanup_res = evaluate_and_run_7day_cleanup(
        discovered_runs=discovered,
        lane="live",
        lake_root=live_lake,
        transport=tx,
        protected_run_ids=set(),
        allowed_scratch_roots=(scratch_root,),
        min_age_days=7.0,
        execute_cleanup=False,
        dry_run=True,
        now_epoch=now_ts,
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
    )
    by_rid = {c["run_id"]: c for c in cleanup_res["candidates"]}
    assert by_rid["v012-agentdir-ok"]["eligible_for_cleanup"] is True
    assert by_rid["v012-agentdir-ok"]["blocking_reasons"] == []
    assert by_rid["v012-agentdir-sym"]["eligible_for_cleanup"] is False
    assert any("non_regular_job_entries" in r for r in by_rid["v012-agentdir-sym"]["blocking_reasons"])
    assert by_rid["v012-work-subdir"]["eligible_for_cleanup"] is False
    assert any("non_regular_job_entries" in r for r in by_rid["v012-work-subdir"]["blocking_reasons"])


def test_codex_mf3_imperative_next_round_g5_and_entity_bound_numeric_whitelist(tmp_path: Path) -> None:
    """MF #3: 'Increase dropout next round' rejected by G5; Candidate A score inside Candidate B or unbound note rejected."""
    from trajectory_ops.u_local import verify_brief_g5

    # Part A: Imperative / next-round directives caught by G5 (EN + CN), while factual past-tense passes!
    for bad_directive in (
        "Increase dropout next round",
        "In the next round, switch to focal loss.",
        "Reduce learning rate next iteration for stability.",
        "下一轮提高正则化系数并尝试余弦退火。",
    ):
        g5 = verify_brief_g5(bad_directive, [])
        assert g5["ok"] is False and g5["strategy_hit_count"] >= 1, f"G5 missed directive: {bad_directive!r}"

    good_factual = verify_brief_g5("Increased dropout on encoder block and observed stable fold variance.", [])
    assert good_factual["ok"] is True and good_factual["strategy_hit_count"] == 0

    # Part B: Entity-bound numeric whitelist!
    sr, rid, _t0_eid, cand_a = _make_kaggle_run(tmp_path, "gen2-mf3-entity-num-r1")
    # Candidate A (`cand_a`) has dev_score=0.850000; Candidate B (`cand_b`) has dev_score=0.550000 (below_t0)
    cand_b = _add_eval_row(sr, rid, sha_hex="b" * 64, state="scored", dev_score=0.55, delivery_ready=True)

    backend = _StubBackend(
        SynthesizerRawResult(
            backend_mode="llm",
            mechanism_changes=[
                # Cross-entity score smuggling: Candidate A's 0.850000 inside Candidate B's entry -> MUST REJECT!
                {
                    "entry_id": "mc-cross-entity-smuggle",
                    "candidate_ref": cand_b,
                    "summary_objective": "Candidate B achieved 0.850000 on fold validation.",
                    "touched_modules": ["features/scaler.py"],
                    "reproduction_hint": "Inspect diff.",
                    "note_anchor": "NOTES_REDACTED.md#L1",
                    "provenance_run_id": rid,
                    "metric_claims": [],
                },
                # Unbound note entry carrying Candidate A's 0.850000 -> MUST REJECT!
                {
                    "entry_id": "mc-unbound-score",
                    "candidate_ref": "notes_only",
                    "summary_objective": "Observed 0.850000 score in unbound ledger note.",
                    "touched_modules": ["features/scaler.py"],
                    "reproduction_hint": "Inspect notes.",
                    "note_anchor": "NOTES_REDACTED.md#L2",
                    "provenance_run_id": rid,
                    "metric_claims": [],
                },
                # Imperative next-round directive -> MUST REJECT!
                {
                    "entry_id": "mc-bad-imperative",
                    "candidate_ref": cand_a,
                    "summary_objective": "Increase dropout next round to prevent overfit.",
                    "touched_modules": ["features/scaler.py"],
                    "reproduction_hint": "Inspect diff.",
                    "note_anchor": "NOTES_REDACTED.md#L3",
                    "provenance_run_id": rid,
                    "metric_claims": [],
                },
                # Legitimate entity-bound score: Candidate A's own 0.850000 inside Candidate A's entry -> ACCEPTED!
                {
                    "entry_id": "mc-good-entity-bound",
                    "candidate_ref": cand_a,
                    "summary_objective": "Candidate A reached verified 0.850000 under grouped fold evaluation.",
                    "touched_modules": ["features/scaler.py"],
                    "reproduction_hint": "Inspect diff.",
                    "note_anchor": "NOTES_REDACTED.md#L4",
                    "provenance_run_id": rid,
                    "metric_claims": [],
                },
            ],
            falsified_dead_ends=[
                # Unbound note dead end trying to smuggle Candidate A's score 0.850000 -> MUST REJECT!
                {
                    "dead_end_id": "de-unbound-num",
                    "hypothesis_tried": "Unbound note dead end",
                    "objective_failure_reason": "Score dropped from 0.850000 under clipping.",
                    "reopen_condition": "Reopen only if labels change.",
                    "evidence_ref": "ev:notes/l12",
                    "provenance_run_id": rid,
                    "carried_forward": False,
                },
            ],
            unverified_hypotheses=[
                # Imperative directive inside unverified_hypotheses -> MUST REJECT!
                {
                    "hypothesis_id": "uh-bad-imp",
                    "hypothesis": "Dropout regularization study",
                    "status": "pending_test",
                    "applicable_conditions": "Grouped split",
                    "unverified_reason": "Timed out; Increase dropout next round.",
                    "evidence_ref": "ev:falsified/l11",
                    "provenance_run_id": rid,
                    "carried_forward": False,
                },
            ],
        )
    )

    out_dir = tmp_path / "out_mf3"
    rep = run_u_local(rid, output_dir=out_dir, state_root=sr, tech_memory_mode="llm", synthesizer_backend=backend)
    assert rep["status"] == "ok"
    assert rep["g5_verification"]["ok"] is True
    assert rep["g2_dual_scan_verification"]["ok"] is True

    tm = json.loads((_u_payload(out_dir) / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert [m["entry_id"] for m in tm["mechanism_changes"]] == ["mc-good-entity-bound"]
    assert not any(d["dead_end_id"] == "de-unbound-num" for d in tm["falsified_dead_ends"])
    assert tm["unverified_hypotheses"] == []

    rej_codes = [r["reason_code"] for r in tm["rejected_diagnostics"]]
    assert rej_codes.count("ungrounded_numeric_rejected") == 3
    assert rej_codes.count("g5_strategy_word_rejected") == 2


def test_codex_qf2_fifo_nonblocking_rejection_notes_falsified_diffs_and_sidecar(tmp_path: Path) -> None:
    """QF #2: os.mkfifo named pipes at NOTES.md, FALSIFIED.md, candidate_diffs/*.diff, and subagent job file reject without hanging."""
    sr, rid, _t0, _best = _make_kaggle_run(tmp_path, "gen2-qf2-fifo-r1")
    rp = tmp_path / "runs" / rid
    traj = rp / "trajectory"
    diffs = traj / "candidate_diffs"
    work = rp / "work"
    diffs.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    # Plant real FIFOs (opening without lstat check would block forever waiting for a writer!)
    os.mkfifo(traj / "NOTES.md")
    os.mkfifo(work / "FALSIFIED.md")
    os.mkfifo(diffs / "sneaky_fifo.diff")

    out_dir = tmp_path / "out_qf2"
    rep = run_u_local(rid, output_dir=out_dir, state_root=sr, tech_memory_mode="deterministic")
    assert rep["status"] == "ok"
    tm = json.loads((_u_payload(out_dir) / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert "notes_md_non_regular_rejected" in tm["diagnostics"]
    assert "falsified_md_non_regular_rejected" in tm["diagnostics"]
    assert "diff_file_non_regular_rejected" in tm["diagnostics"]
    assert not (_u_payload(out_dir) / "readonly_notes_bundle/FALSIFIED_REDACTED.md").exists()

    # Also test sidecar local pull_job_to_staging & inspect_scratch_jobs with a FIFO inside <jobDir>!
    scratch_root = tmp_path / "scratch"
    scratch = scratch_root / "gen2-fifo-job.abcd"
    jdir = _make_job(scratch, "sub-fifo-001", include_summary=True)
    (jdir / "stderr.log").unlink()
    os.mkfifo(jdir / "stderr.log")

    ltx = LocalAndSshTransport(local_host="gpu16", allowed_scratch_roots=(scratch_root,))
    scan = ltx.inspect_scratch_jobs("gpu16", str(scratch))
    assert "stderr.log" not in scan.jobs["sub-fifo-001"].files
    assert "stderr.log" in scan.non_regular_job_entries["sub-fifo-001"]

    with pytest.raises(TransportVerificationError, match="Non-regular or symlink"):
        ltx.pull_job_to_staging("gpu16", str(scratch), "sub-fifo-001", tmp_path / "fifo_stage", ["stderr.log"])
