"""Tests for Module 6 (Scheme A): Objective Technical Memory Synthesizer & Read-Only Redacted Notes Bundle."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import re
import stat
import sys
import threading
import time
from typing import Any

import pytest

from trajectory_ops.cli import main as cli_main
from trajectory_ops.common import sha256_file
from trajectory_ops.note_synthesizer import (
    LLMNoteSynthesizer,
    SynthesizerRawResult,
    _clean_deterministic_prose,
    _contains_g5_strategy,
    _extract_json_object_from_llm_text,
    _extract_pipe_kv_parts,
    _is_internal_url,
    _match_all_eval_ids_in_text,
)
from trajectory_ops.redactor import (
    IndependentByteEntropyScanner,
    LaneDenyList,
    RuleStructuredScanner,
)
from trajectory_ops.u_local import run_u_local

from tests._helpers import StubSynthesizerBackend as _StubBackend, u_local_payload_dir as _u_payload, write_json as _write_json
from tests.test_skills2_v012_compat import _add_eval_row, _make_kaggle_run
from tests.test_u_local_g5_g6 import _build_synthetic_kaggle_run


def _seed_notes_and_diffs(run_path: Path, best_eid: str, t0_eid: str, *, include_secrets: bool = False) -> None:
    traj = run_path / "trajectory"
    diffs = traj / "candidate_diffs"
    diffs.mkdir(parents=True, exist_ok=True)

    secret_block = ""
    if include_secrets:
        secret_block = (
            "\n- Host debug leaked path /home/alice/secrets.env and /mnt/disk3/private/data "
            "at 172.28.4.52 with sk-proj-CanarySecretKey1234567890 and alice@example.com "
            "and secret_comp_canary_term.\n"
        )

    notes_text = (
        "# Synthetic R1 research ledger\n\n"
        f"## H1: feature normalization pipeline ({best_eid})\n"
        "- Implemented quantile feature scaling in features/scaler.py with clean fold boundaries.\n"
        f"- Verified eval {best_eid} against control {t0_eid}.\n"
        f"{secret_block}\n"
        "## H2: aggressive target clipping\n"
        "- Failed screen: clipping tail targets regressed validation consistency and was reverted.\n"
        "- Suggested starting point: H1 as control and Priority 1 next focus should be stacking.\n"
    )
    (traj / "NOTES.md").write_text(notes_text, encoding="utf-8")

    diff_text = (
        "--- t0/features/scaler.py\n"
        f"+++ {best_eid[:14]}/features/scaler.py\n"
        "@@ -1,3 +1,6 @@\n"
        " def transform(x):\n"
        "+    # Quantile scaling without leakage\n"
        "+    return (x - x.mean()) / (x.std() + 1e-6)\n"
    )
    if include_secrets:
        diff_text += "+# debug_host = '10.100.121.15' api_key='sk-proj-DiffSecretCanary9876543210'\n"
        (diffs / "secret_raw_filename_canary.diff").write_text(
            "--- t0/service/runner.py\n+++ cand/service/runner.py\n@@ -1 +1,2 @@\n+p = '/mnt/data/invsqrt_arch/phase_parent.kmb'\n",
            encoding="utf-8",
        )
    (diffs / f"{best_eid}.diff").write_text(diff_text, encoding="utf-8")


def test_scheme_a_pre_g2_redaction_and_readonly_bundle_permissions(tmp_path: Path) -> None:
    """Test 1 & 6: Mandatory pre-G2 redaction + 0/0 dual-scan + readonly_notes_bundle atomic publish & 0700/0600 perms."""
    state_root, run_id, t0_eid, best_eid = _build_synthetic_kaggle_run(tmp_path)
    run_path = tmp_path / "runs" / run_id
    _seed_notes_and_diffs(run_path, best_eid, t0_eid, include_secrets=True)

    deny = LaneDenyList(terms=["secret_comp_canary_term"], lane="live")
    out_dir = tmp_path / "u_out_g2"

    rep = run_u_local(
        run_id,
        output_dir=out_dir,
        state_root=state_root,
        tech_memory_mode="deterministic",
        deny_list=deny,
    )
    assert rep["status"] == "ok"
    assert rep["g5_verification"]["ok"] is True
    assert rep["g5_verification"]["strategy_hit_count"] == 0
    assert rep["g5_verification"]["unverified_number_count"] == 0
    assert rep["tree_g5_verification"]["ok"] is True
    assert rep["g2_dual_scan_verification"]["ok"] is True
    assert rep["g2_dual_scan_verification"]["scanner_a_hits"] == 0
    assert rep["g2_dual_scan_verification"]["scanner_b_hits"] == 0

    # Verify TECH_MEMORY.json & readonly_notes_bundle/ exist and contain ZERO leaked secrets
    out_p = _u_payload(out_dir)
    tm_path = out_p / "TECH_MEMORY.json"
    bundle_dir = out_p / "readonly_notes_bundle"
    manifest_path = bundle_dir / "BUNDLE_MANIFEST.json"
    notes_red_path = bundle_dir / "NOTES_REDACTED.md"
    diff_red_path = bundle_dir / "diffs_redacted" / f"{best_eid}.diff"
    assert tm_path.is_file()
    assert manifest_path.is_file()
    assert notes_red_path.is_file()
    assert diff_red_path.is_file()

    # Strict 0700/0600 permissions everywhere
    assert stat.S_IMODE(out_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(bundle_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE((bundle_dir / "diffs_redacted").stat().st_mode) == 0o700
    for fp in (
        tm_path,
        out_p / "DEV_BRIEF_NEXT.md",
        out_p / "TREE_NEXT.md",
        manifest_path,
        notes_red_path,
        bundle_dir / "CANDIDATE_DIFFS_INDEX.json",
        diff_red_path,
    ):
        assert stat.S_IMODE(fp.stat().st_mode) == 0o600

    # Zero canary leakage across all published artifacts
    canaries = (
        "sk-proj-CanarySecretKey1234567890",
        "sk-proj-DiffSecretCanary9876543210",
        "alice@example.com",
        "/home/alice/secrets.env",
        "/mnt/data/",
        "secret_raw_filename_canary",
        "172.28.4.52",
        "10.100.121.15",
        "secret_comp_canary_term",
    )
    for fp in out_dir.rglob("*"):
        if fp.is_file():
            txt = fp.read_text(encoding="utf-8")
            for canary in canaries:
                assert canary not in txt, f"Canary {canary} leaked in {fp.name}"

    # Verify BUNDLE_MANIFEST.json SHA256s match disk and report 0/0 dual-scan
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert man["g2_dual_scan"]["passed"] is True
    assert man["g2_dual_scan"]["scanner_a_hits"] == 0
    assert man["g2_dual_scan"]["scanner_b_hits"] == 0
    for rel_name, meta in man["files"].items():
        assert sha256_file(bundle_dir / rel_name) == meta["sha256"]

    # Independent Scanner A & B verification across every artifact
    sc_a = RuleStructuredScanner(deny_list=deny)
    sc_b = IndependentByteEntropyScanner(deny_list=deny)
    for fp in (tm_path, out_p / "DEV_BRIEF_NEXT.md", out_p / "TREE_NEXT.md", notes_red_path, diff_red_path):
        rec = {"text": fp.read_text(encoding="utf-8")}
        assert sc_a.scan_record(rec) == []
        assert sc_b.scan_record(rec) == []


def test_scheme_a_g5_blocks_cn_and_en_strategy_directives_and_legacy_wording(tmp_path: Path) -> None:
    """Test 2: G5 rejects CN/EN strategy phrasing (incl. legacy 'Suggested starting point: H9 as control')."""
    state_root, run_id, _t0_eid, best_eid = _build_synthetic_kaggle_run(tmp_path)
    _seed_notes_and_diffs(tmp_path / "runs" / run_id, best_eid, _t0_eid)

    backend = _StubBackend(
        SynthesizerRawResult(
            backend_mode="llm",
            mechanism_changes=[
                {
                    "entry_id": "mc-bad-legacy",
                    "candidate_ref": best_eid,
                    "summary_objective": "Suggested starting point: H9 as control because it is preferable to H8.",
                    "touched_modules": ["features/scaler.py"],
                    "reproduction_hint": "Inspect diff.",
                    "note_anchor": "NOTES_REDACTED.md#L1",
                    "provenance_run_id": run_id,
                    "metric_claims": [],
                },
                {
                    "entry_id": "mc-bad-cn",
                    "candidate_ref": best_eid,
                    "summary_objective": "建议优先主攻特征交互，推荐先试归一化分支。",
                    "touched_modules": ["features/scaler.py"],
                    "reproduction_hint": "Inspect diff.",
                    "note_anchor": "NOTES_REDACTED.md#L2",
                    "provenance_run_id": run_id,
                    "metric_claims": [],
                },
                {
                    "entry_id": "mc-bad-next-round",
                    "candidate_ref": best_eid,
                    "summary_objective": "Next round should adopt ensemble blending as Priority 1.",
                    "touched_modules": ["features/scaler.py"],
                    "reproduction_hint": "Inspect diff.",
                    "note_anchor": "NOTES_REDACTED.md#L3",
                    "provenance_run_id": run_id,
                    "metric_claims": [],
                },
                {
                    "entry_id": "mc-good-obj",
                    "candidate_ref": best_eid,
                    "summary_objective": "Added quantile scaling inside features/scaler.py with fold-isolated statistics.",
                    "touched_modules": ["features/scaler.py"],
                    "reproduction_hint": f"Inspect readonly_notes_bundle/diffs_redacted/{best_eid}.diff.",
                    "note_anchor": "NOTES_REDACTED.md#L4",
                    "provenance_run_id": run_id,
                    "metric_claims": [],
                },
            ],
            falsified_dead_ends=[
                {
                    "dead_end_id": "de-bad-advice",
                    "hypothesis_tried": "Tail clipping",
                    "objective_failure_reason": "Validation regressed.",
                    "reopen_condition": "Priority 2: recommend starting from soft clipping instead.",
                    "evidence_ref": "ev:notes/l9",
                    "provenance_run_id": run_id,
                    "carried_forward": False,
                },
                {
                    "dead_end_id": "de-good-obj",
                    "hypothesis_tried": "Hard tail clipping on training labels",
                    "objective_failure_reason": "Validation consistency degraded under fold evaluation.",
                    "reopen_condition": "Reopen only if label distribution exhibits confirmed outlier corruption.",
                    "evidence_ref": "ev:notes/l9",
                    "provenance_run_id": run_id,
                    "carried_forward": False,
                },
            ],
        )
    )

    out_dir = tmp_path / "u_out_g5"
    rep = run_u_local(
        run_id,
        output_dir=out_dir,
        state_root=state_root,
        tech_memory_mode="llm",
        synthesizer_backend=backend,
    )
    assert rep["status"] == "ok"
    assert rep["g5_verification"]["ok"] is True
    assert rep["g5_verification"]["strategy_hit_count"] == 0
    assert rep["tree_g5_verification"]["strategy_hit_count"] == 0

    tm = json.loads((_u_payload(out_dir) / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert [m["entry_id"] for m in tm["mechanism_changes"]] == ["mc-good-obj"]
    assert [d["dead_end_id"] for d in tm["falsified_dead_ends"]] == ["de-good-obj"]
    rej_codes = [r["reason_code"] for r in tm["rejected_diagnostics"]]
    assert rej_codes.count("g5_strategy_word_rejected") == 4

    brief_txt = (_u_payload(out_dir) / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8")
    tree_txt = (_u_payload(out_dir) / "TREE_NEXT.md").read_text(encoding="utf-8")
    for forbidden in ("Suggested starting point", "preferable to", "建议优先", "主攻", "推荐先试", "Priority 1", "Next round should"):
        assert forbidden not in brief_txt
        assert forbidden not in tree_txt
    assert "mc-good-obj" in tree_txt and "de-good-obj" in tree_txt
    assert "mc-good-obj" not in brief_txt and "de-good-obj" not in brief_txt


def test_scheme_a_p03_rejects_ungrounded_numbers_and_accepts_host_recomputed_claims(tmp_path: Path) -> None:
    """Test 3: P0-3 rejects fabricated free-text numbers & wrong metric_claims, passes Host-verified claims."""
    state_root, run_id, _t0_eid, best_eid = _build_synthetic_kaggle_run(tmp_path)
    _seed_notes_and_diffs(tmp_path / "runs" / run_id, best_eid, _t0_eid)

    backend = _StubBackend(
        SynthesizerRawResult(
            backend_mode="llm",
            mechanism_changes=[
                {
                    "entry_id": "mc-bad-free-num",
                    "candidate_ref": best_eid,
                    "summary_objective": "Achieved fabricated 0.9999 score and +14.5% gain.",
                    "touched_modules": ["features/scaler.py"],
                    "reproduction_hint": "Inspect diff.",
                    "note_anchor": "NOTES_REDACTED.md#L1",
                    "provenance_run_id": run_id,
                    "metric_claims": [],
                },
                {
                    "entry_id": "mc-bad-claim",
                    "candidate_ref": best_eid,
                    "summary_objective": "Scaled features with wrong metric claim.",
                    "touched_modules": ["features/scaler.py"],
                    "reproduction_hint": "Inspect diff.",
                    "note_anchor": "NOTES_REDACTED.md#L2",
                    "provenance_run_id": run_id,
                    "metric_claims": [
                        {
                            "claim_id": "bad-c1",
                            "ev_ref": f"ev:eval/{best_eid}",
                            "field_path": "dev_score",
                            "claimed_value": 0.99,  # actual is 0.85!
                            "claim_kind": "metric_value",
                            "formula_spec": "direct",
                            "entity_id": best_eid,
                        }
                    ],
                },
                {
                    "entry_id": "mc-verified-claim",
                    "candidate_ref": best_eid,
                    "summary_objective": "Scaled numeric inputs in features/scaler.py.",
                    "touched_modules": ["features/scaler.py"],
                    "reproduction_hint": f"Inspect readonly_notes_bundle/diffs_redacted/{best_eid}.diff.",
                    "note_anchor": "NOTES_REDACTED.md#L3",
                    "provenance_run_id": run_id,
                    "metric_claims": [
                        {
                            "claim_id": "good-c1",
                            "ev_ref": f"ev:eval/{best_eid}",
                            "field_path": "dev_score",
                            "claimed_value": 0.85,
                            "claim_kind": "metric_value",
                            "formula_spec": "direct",
                            "entity_id": best_eid,
                        }
                    ],
                },
            ],
            falsified_dead_ends=[],
        )
    )

    out_dir = tmp_path / "u_out_p03"
    rep = run_u_local(
        run_id,
        output_dir=out_dir,
        state_root=state_root,
        tech_memory_mode="llm",
        synthesizer_backend=backend,
    )
    assert rep["status"] == "ok"
    assert rep["g5_verification"]["ok"] is True
    assert rep["g5_verification"]["unverified_number_count"] == 0
    assert rep["claims_summary"]["host_deterministic_certs"] >= 3

    tm = json.loads((_u_payload(out_dir) / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert [m["entry_id"] for m in tm["mechanism_changes"]] == ["mc-verified-claim"]
    assert len(tm["mechanism_changes"][0]["metric_claims"]) == 1
    assert tm["mechanism_changes"][0]["metric_claims"][0]["verified_value"] == 0.85
    rej_codes = [r["reason_code"] for r in tm["rejected_diagnostics"]]
    assert "ungrounded_numeric_rejected" in rej_codes
    assert any(c.startswith("p03_metric_claim_rejected:") for c in rej_codes)


def test_scheme_a_llm_timeout_malformed_and_violation_auto_fallback_never_blocks(tmp_path: Path) -> None:
    """Test 4: LLM timeout, invalid JSON, and total G5 violation smoothly fall back without blocking u-local."""
    state_root, run_id, t0_eid, best_eid = _build_synthetic_kaggle_run(tmp_path)
    _seed_notes_and_diffs(tmp_path / "runs" / run_id, best_eid, t0_eid)

    # Case A: Real subprocess timeout via command hook
    out_to = tmp_path / "u_out_timeout"
    rep_to = run_u_local(
        run_id,
        output_dir=out_to,
        state_root=state_root,
        tech_memory_mode="llm",
        llm_command_hook=[sys.executable, "-c", "import time; time.sleep(5)"],
        llm_timeout_sec=1.0,
    )
    assert rep_to["status"] == "degraded"
    assert rep_to["tech_memory_summary"]["fallback_used"] is True
    assert rep_to["tech_memory_summary"]["mode_effective"] == "fallback_deterministic_or_host_only"
    assert rep_to["tech_memory_summary"]["fallback_reason_code"] == "llm_timeout_fallback_deterministic"
    out_to_p = _u_payload(out_to)
    assert (out_to_p / "DEV_BRIEF_NEXT.md").is_file()
    assert (out_to_p / "TECH_MEMORY.json").is_file()

    # Case B: Malformed JSON with sensitive plaintext in error output -> zero plaintext leaked!
    out_bad_json = tmp_path / "u_out_bad_json"
    rep_bj = run_u_local(
        run_id,
        output_dir=out_bad_json,
        state_root=state_root,
        tech_memory_mode="llm",
        llm_command_hook=[sys.executable, "-c", "print('NOT_JSON sk-proj-MustNeverLeak1234567890')"],
        llm_timeout_sec=5.0,
    )
    assert rep_bj["status"] == "degraded"
    assert rep_bj["tech_memory_summary"]["fallback_reason_code"] == "llm_invalid_json_fallback_deterministic"
    out_bj_p = _u_payload(out_bad_json)
    assert "MustNeverLeak1234567890" not in (out_bj_p / "U_REPORT.json").read_text(encoding="utf-8")
    assert "MustNeverLeak1234567890" not in (out_bj_p / "TECH_MEMORY.json").read_text(encoding="utf-8")

    # Case C: LLM returns schema-valid JSON where EVERY entry violates G5 -> automatic deterministic fallback!
    all_bad_backend = _StubBackend(
        SynthesizerRawResult(
            backend_mode="llm",
            mechanism_changes=[
                {
                    "entry_id": "mc-only-bad",
                    "candidate_ref": best_eid,
                    "summary_objective": "Suggested starting point: prioritize this branch next.",
                    "touched_modules": ["features/scaler.py"],
                    "reproduction_hint": "Inspect diff.",
                    "note_anchor": "NOTES_REDACTED.md#L1",
                    "provenance_run_id": run_id,
                    "metric_claims": [],
                }
            ],
            falsified_dead_ends=[],
        )
    )
    out_all_bad = tmp_path / "u_out_all_bad"
    rep_ab = run_u_local(
        run_id,
        output_dir=out_all_bad,
        state_root=state_root,
        tech_memory_mode="llm",
        synthesizer_backend=all_bad_backend,
    )
    assert rep_ab["status"] == "degraded"
    assert rep_ab["tech_memory_summary"]["fallback_used"] is True
    assert rep_ab["tech_memory_summary"]["fallback_reason_code"] == "llm_all_entries_rejected_fallback_deterministic"
    assert rep_ab["tech_memory_summary"]["mechanism_change_count"] >= 1

    # Case D: Empty LLM output triggers explicit deterministic fallback!
    empty_backend = _StubBackend(SynthesizerRawResult(mechanism_changes=[], falsified_dead_ends=[], backend_mode="llm"))
    rep_empty = run_u_local(run_id, output_dir=tmp_path / "u_out_empty_llm", state_root=state_root, tech_memory_mode="llm", synthesizer_backend=empty_backend)
    assert rep_empty["status"] == "degraded"
    assert rep_empty["tech_memory_summary"]["fallback_used"] is True
    assert rep_empty["tech_memory_summary"]["fallback_reason_code"] == "llm_empty_output_fallback_deterministic"
    assert rep_empty["tech_memory_summary"]["mechanism_change_count"] >= 1


def test_scheme_a_multi_round_dead_end_inheritance_dedup_and_cli(tmp_path: Path) -> None:
    """Test 5: Round 1 -> Round 2 -> Round 3 inherits & deduplicates verified dead ends with provenance preserved."""
    # Round 1
    sr1, rid1, t0_1, best_1 = _build_synthetic_kaggle_run(tmp_path / "r1")
    _seed_notes_and_diffs(tmp_path / "r1/runs" / rid1, best_1, t0_1)
    out_r1 = tmp_path / "u_r1"
    rep_r1 = run_u_local(rid1, output_dir=out_r1, state_root=sr1, tech_memory_mode="deterministic")
    assert rep_r1["status"] == "ok"
    tm_r1 = json.loads((_u_payload(out_r1) / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert tm_r1["falsified_dead_end_count"] >= 1
    r1_de_ids = {d["dead_end_id"] for d in tm_r1["falsified_dead_ends"]}
    assert all(d["carried_forward"] is False and d["provenance_run_id"] == rid1 for d in tm_r1["falsified_dead_ends"])

    # Round 2 (clean NOTES with NO new dead ends) inherits Round 1 dead ends via CLI `--prior-u-local-dir`!
    sr2, rid2, t0_2, best_2 = _build_synthetic_kaggle_run(tmp_path / "r2")
    # Rename run_id in r2 state so provenance is distinct
    rid2_new = "gen2-synth-kag-r2"
    (sr2 / rid2).rename(sr2 / rid2_new)
    rj2_p = sr2 / rid2_new / "RUN.json"
    rj2 = json.loads(rj2_p.read_text(encoding="utf-8"))
    rj2["run_id"] = rid2_new
    rj2_p.write_text(json.dumps(rj2, indent=2) + "\n", encoding="utf-8")
    traj2 = Path(rj2["run_path"]) / "trajectory"
    traj2.mkdir(parents=True, exist_ok=True)
    (traj2 / "NOTES.md").write_text(
        f"# Round 2 ledger\n\n## R2-A: post-processing calibration ({best_2})\n- Added isotonic calibration.\n",
        encoding="utf-8",
    )

    out_r2 = tmp_path / "u_r2"
    rc = cli_main(
        [
            "u-local",
            "--run-id",
            rid2_new,
            "--output-dir",
            str(out_r2),
            "--state-root",
            str(sr2),
            "--lane",
            "live",
            "--tech-memory-mode",
            "deterministic",
            "--prior-u-local-dir",
            str(out_r1),
        ]
    )
    assert rc == 0
    tm_r2 = json.loads((_u_payload(out_r2) / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert tm_r2["carried_forward_dead_end_count"] >= len(r1_de_ids)
    carried = [d for d in tm_r2["falsified_dead_ends"] if d["carried_forward"]]
    assert r1_de_ids.issubset({d["dead_end_id"] for d in carried})
    assert all(d["provenance_run_id"] == rid1 for d in carried)

    # Deduplication check: passing BOTH out_r1 and out_r2 as prior dirs to Round 3 must NOT duplicate dead ends!
    out_r3 = tmp_path / "u_r3"
    rep_r3 = run_u_local(
        rid2_new,
        output_dir=out_r3,
        state_root=sr2,
        tech_memory_mode="deterministic",
        prior_u_local_dirs=[out_r1, out_r2],
    )
    assert rep_r3["status"] == "ok"
    out_r3_p = _u_payload(out_r3)
    tm_r3 = json.loads((out_r3_p / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    ids_r3 = [d["dead_end_id"] for d in tm_r3["falsified_dead_ends"]]
    assert len(ids_r3) == len(set(ids_r3))
    assert r1_de_ids.issubset(set(ids_r3))
    assert "carried_forward" in (out_r3_p / "TREE_NEXT.md").read_text(encoding="utf-8")
    assert "carried_forward" not in (out_r3_p / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8")

    # Prior dir missing explicit `lane` in U_REPORT.json MUST be rejected fail-closed!
    prior_nolane = tmp_path / "u_nolane"
    _write_json(prior_nolane / "U_REPORT.json", {"run_id": "prior-r0", "status": "ok"})
    _write_json(
        prior_nolane / "TECH_MEMORY.json",
        {
            "run_id": "prior-r0",
            "falsified_dead_ends": [
                {
                    "dead_end_id": "de-should-reject",
                    "hypothesis_tried": "Bad prior",
                    "objective_failure_reason": "Should not inherit without lane",
                    "reopen_condition": "Never",
                    "evidence_ref": "ev:notes/l1",
                    "provenance_run_id": "prior-r0",
                    "carried_forward": False,
                }
            ],
        },
    )
    out_nl = tmp_path / "u_out_nl"
    rep_nl = run_u_local(rid2_new, output_dir=out_nl, state_root=sr2, prior_u_local_dir=prior_nolane)
    assert rep_nl["status"] == "ok"
    tm_nl = json.loads((_u_payload(out_nl) / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert tm_nl["carried_forward_dead_end_count"] == 0
    assert "prior_u_report_lane_missing_or_mismatch" in tm_nl["diagnostics"]


def test_synthesizer_cn_helpers_winner_protection_prior_filter_unverified_receipt_and_certs(tmp_path: Path) -> None:
    """Legacy synthesizer helpers (Hanzi eval binding, fullwidth pipe, G5 ranking, 1429 prose), winner/prior-chain protection,
    mixed C4 section, direction=-1 wording, unverified receipt below_t0 guard, and cross-candidate cert blocking."""
    eid_a = "e-" + "a" * 64
    eid_b = "e-" + "1234567890abcdef" + "0" * 48
    matched = _match_all_eval_ids_in_text(f"候选{eid_a}提升明显，且短编号{eid_b[:14]}复测通过，不误匹配pre-{eid_a}。", {eid_a: {}, eid_b: {}})
    assert eid_a in matched and eid_b in matched
    kv = _extract_pipe_kv_parts("- [等待复测] 多尺度残差融合 ｜ 适用条件：全量训练 ｜ 证据：本地 429 budget_in_flight")
    assert kv["status"] == "等待复测" and "多尺度残差融合" in kv["hypothesis"] and "429 budget_in_flight" in kv["evidence"]
    assert _contains_g5_strategy("Second-choice: train another model.") and _contains_g5_strategy("首选：先尝试特征交叉分支。")
    assert _contains_g5_strategy("The input field Second choice is missing.") == []
    assert _contains_g5_strategy("原始日志字段‘首选：’在导入时为空") == []
    assert "rate_limited_retryable" not in _clean_deterministic_prose("Observed 1429 row cases in validation split.")

    # 1) Mixed section + positive candidate + Early finish / Keep R2 never mislabeled; real DQI negative & diff symbol preserved
    sr, rid, t0_eid, best_eid = _make_kaggle_run(tmp_path / "win", "gen2-synth-win-r1")
    pos_eid = _add_eval_row(sr, rid, sha_hex="a" * 64, state="scored", dev_score=0.82, delivery_ready=True)
    bad_eid = _add_eval_row(sr, rid, sha_hex="b" * 64, state="scored", dev_score=0.55, delivery_ready=True)
    rp = tmp_path / "win/runs" / rid
    (rp / "trajectory/candidate_diffs").mkdir(parents=True, exist_ok=True)
    (rp / "trajectory/NOTES.md").write_text(
        "# R13 ledger\n\n"
        "## First-round verification and exclusions\n"
        f"- **Unchanged control scored**: Host `{t0_eid}`, dev **0.8000**, delivery valid.\n"
        "- `/work/dqi/repaired.kmb` saved 10 T/shot, but ten-salt panel had phase errors. **Rejected**.\n\n"
        f"## H4: dense table\n- Pre-H4 rejected dense table; H4 (`{best_eid}`) & H8 (`{pos_eid}`) succeeded.\n\n"
        "## Early finish\n- Keep R2 as best locally proved checkpoint.\n",
        encoding="utf-8",
    )
    (rp / "trajectory/candidate_diffs" / f"{bad_eid}.diff").write_text(
        "--- t0/service/table_fit.py\n+++ cand/service/table_fit.py\n@@ -1,2 +1,4 @@\n+def apply_dense_insets(table):\n+    return table\n",
        encoding="utf-8",
    )
    out_w = tmp_path / "out_win"
    rep_w = run_u_local(rid, output_dir=out_w, state_root=sr, tech_memory_mode="deterministic")
    assert rep_w["status"] == "ok"
    tm_w = json.loads((_u_payload(out_w) / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    de_blob = json.dumps(tm_w["falsified_dead_ends"], ensure_ascii=False)
    for prot in ("H4", "Early finish", "Keep R2", t0_eid, best_eid, pos_eid):
        assert prot not in de_blob
    assert any(d["evidence_ref"] == f"ev:eval/{bad_eid}" for d in tm_w["falsified_dead_ends"])
    assert any("phase errors" in d["objective_failure_reason"].lower() for d in tm_w["falsified_dead_ends"])
    assert any(m["candidate_ref"] == bad_eid and "apply_dense_insets" in m["summary_objective"] for m in tm_w["mechanism_changes"])

    # 2) Prior chain filters stale mislabeled winners/T0 while preserving scoped prior-round R2 dead end
    u_chain = tmp_path / "u_chain"
    sr1c, rid1c, _, best_1c = _make_kaggle_run(tmp_path / "r1c", "gen2-chain-prior-r1")
    out_p1 = u_chain / rid1c
    assert run_u_local(rid1c, output_dir=out_p1, state_root=sr1c, tech_memory_mode="deterministic")["status"] == "ok"
    tm1_p = _u_payload(out_p1) / "TECH_MEMORY.json"
    tm1 = json.loads(tm1_p.read_text(encoding="utf-8"))
    tm1["falsified_dead_ends"].extend(
        [
            {"dead_end_id": "de-stale-win", "hypothesis_tried": "Prior winner", "objective_failure_reason": "stale", "reopen_condition": "Never", "evidence_ref": f"ev:eval/{best_1c}", "provenance_run_id": rid1c, "carried_forward": False},
            {"dead_end_id": "de-stale-ef", "hypothesis_tried": "Early finish", "objective_failure_reason": "Keep R2", "reopen_condition": "Never", "evidence_ref": "ev:notes/l9", "provenance_run_id": rid1c, "carried_forward": False},
            {"dead_end_id": "de-prior-r2-real", "hypothesis_tried": "R2: naive phase pruning in prior round", "objective_failure_reason": "Prior round pruning violated phase margin.", "reopen_condition": "Reopen with compensation.", "evidence_ref": "ev:notes/l5", "provenance_run_id": rid1c, "carried_forward": False},
        ]
    )
    _write_json(tm1_p, tm1)
    sr2, rid2, _, best_2 = _make_kaggle_run(tmp_path / "r2c", "gen2-chain-curr-r2")
    rp2 = tmp_path / "r2c/runs" / rid2
    (rp2 / "trajectory").mkdir(parents=True, exist_ok=True)
    (rp2 / "trajectory/NOTES.md").write_text(f"# R2\n\n## R2: winning checkpoint\n- Final selection: R2 (`{best_2}`).\n", encoding="utf-8")
    out_p2 = u_chain / rid2
    rep_p2 = run_u_local(rid2, output_dir=out_p2, state_root=sr2, tech_memory_mode="deterministic", prior_u_local_dir=out_p1, allowed_prior_roots=(u_chain,))
    assert rep_p2["status"] == "ok"
    tm2 = json.loads((_u_payload(out_p2) / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert "prior_dead_end_protected_winner_filtered" in tm2["diagnostics"]
    de2_blob = json.dumps(tm2["falsified_dead_ends"], ensure_ascii=False)
    assert best_1c not in de2_blob and "Early finish" not in de2_blob
    assert any("naive phase pruning in prior round" in d["hypothesis_tried"] and d["carried_forward"] is True for d in tm2["falsified_dead_ends"])

    # 3) Cross-candidate metric_claim blocked & 100% of cert-pi-* written to CERTS.jsonl (0 dangling)
    backend = _StubBackend(
        SynthesizerRawResult(
            backend_mode="llm",
            mechanism_changes=[
                {"entry_id": "mc-cross", "candidate_ref": best_eid, "summary_objective": "Smuggling other candidate score.", "touched_modules": [], "reproduction_hint": "Inspect notes.", "note_anchor": "NOTES_REDACTED.md#L1", "provenance_run_id": rid, "metric_claims": [{"claim_id": "bad-cross", "ev_ref": f"ev:eval/{pos_eid}", "field_path": "dev_score", "claimed_value": 0.82, "claim_kind": "metric_value", "formula_spec": "direct", "entity_id": pos_eid}]},
                {"entry_id": "mc-valid", "candidate_ref": best_eid, "summary_objective": "Clean host-verified update.", "touched_modules": [], "reproduction_hint": "Inspect notes.", "note_anchor": "NOTES_REDACTED.md#L1", "provenance_run_id": rid, "metric_claims": [{"claim_id": "ok-own", "ev_ref": f"ev:eval/{best_eid}", "field_path": "dev_score", "claimed_value": 0.85, "claim_kind": "metric_value", "formula_spec": "direct", "entity_id": best_eid}]},
            ],
            falsified_dead_ends=[],
        )
    )
    out_c4 = tmp_path / "out_c4"
    rep_c4 = run_u_local(rid, output_dir=out_c4, state_root=sr, tech_memory_mode="llm", synthesizer_backend=backend)
    assert rep_c4["status"] == "ok"
    out_c4_p = _u_payload(out_c4)
    tm_c4 = json.loads((out_c4_p / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert [m["entry_id"] for m in tm_c4["mechanism_changes"]] == ["mc-valid"]
    assert "p03_metric_claim_candidate_mismatch" in [r["reason_code"] for r in tm_c4["rejected_diagnostics"]]
    certs_by_id = {json.loads(ln)["cert_id"] for ln in (out_c4_p / "CERTS.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()}
    tm_cids = {cl["cert_id"] for mc in tm_c4["mechanism_changes"] for cl in (mc.get("metric_claims") or [])}
    assert len(tm_cids) == 1 and tm_cids.issubset(certs_by_id)
    assert set(re.findall(r"\bcert-pi-[0-9a-f]{8,32}\b", (out_c4_p / "TREE_NEXT.md").read_text(encoding="utf-8"))) == tm_cids
    assert not re.findall(r"\bcert-pi-[0-9a-f]{8,32}\b", (out_c4_p / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8"))

    # 4) Unverified/tampered receipt pointing winner_id to below_t0 candidate MUST NOT suppress Host below_t0 cert!
    sr_bad, rid_bad, _, _ = _make_kaggle_run(tmp_path / "c3", "gen2-bad-receipt-c3")
    below_eid = _add_eval_row(sr_bad, rid_bad, sha_hex="e" * 64, state="scored", dev_score=0.50, delivery_ready=True)
    rp_bad = tmp_path / "c3/runs" / rid_bad
    for p in (rp_bad / "FINAL_CLOSEOUT.json", sr_bad / rid_bad / "host/FINAL_CLOSEOUT.json"):
        doc = json.loads(p.read_text(encoding="utf-8"))
        doc["winner_id"] = below_eid
        doc["winner_public_lb"] = {"public_lb_verified": {"artifact_sha": "0" * 64, "score": 0.99}}
        _write_json(p, doc)
    root_fc = json.loads((rp_bad / "FINAL_CLOSEOUT.json").read_text(encoding="utf-8"))
    root_fc["tampered"] = True
    _write_json(rp_bad / "FINAL_CLOSEOUT.json", root_fc)
    out_c3 = tmp_path / "out_c3"
    rep_c3 = run_u_local(rid_bad, output_dir=out_c3, state_root=sr_bad, tech_memory_mode="deterministic")
    assert rep_c3["receipt_audit"]["authoritative_ok"] is False
    tm_c3 = json.loads((_u_payload(out_c3) / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert any(d["evidence_ref"] == f"ev:eval/{below_eid}" and "worse than T0 baseline" in d["objective_failure_reason"] for d in tm_c3["falsified_dead_ends"])

    # 5) direction=-1 uses direction-neutral "worse than T0 baseline" wording
    sr_min, rid_min, _, _ = _make_kaggle_run(tmp_path / "g2min", "gen2-minimize-r1")
    j_p = sr_min / rid_min / "JUDGE.json"
    j_doc = json.loads(j_p.read_text(encoding="utf-8"))
    j_doc.setdefault("kaggle", {})["direction"] = -1
    _write_json(j_p, j_doc)
    worse_hi = _add_eval_row(sr_min, rid_min, sha_hex="7" * 64, state="scored", dev_score=1.25, delivery_ready=True)
    out_min = tmp_path / "out_min"
    assert run_u_local(rid_min, output_dir=out_min, state_root=sr_min, tech_memory_mode="deterministic")["status"] == "ok"
    tm_min = json.loads((_u_payload(out_min) / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    worse_des = [d for d in tm_min["falsified_dead_ends"] if d["evidence_ref"] == f"ev:eval/{worse_hi}"]
    assert len(worse_des) == 1 and "worse than T0 baseline" in worse_des[0]["objective_failure_reason"] and "fell below" not in worse_des[0]["objective_failure_reason"]


def test_llm_http_bearer_proxy_bypass_bounds_redirect_block_and_hard_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HTTP LLM client: Bearer auth precedence, internal proxy bypass, fenced JSON, line bounds & empty ev_ref rejection,
    0 key leak on 401, 3xx redirect blocked (0 Bearer leak), and <=0.65s hard wall-clock deadline against slow-drip."""
    assert _is_internal_url("http://172.28.4.3:4000/v1/chat/completions") is True
    assert _is_internal_url("http://127.0.0.1:8080/v1/chat/completions") is True
    assert _is_internal_url("https://api.openai.com/v1/chat/completions") is False
    assert _extract_json_object_from_llm_text('```json\n{"mechanism_changes": [], "falsified_dead_ends": []}\n```') == {
        "mechanism_changes": [],
        "falsified_dead_ends": [],
    }

    sr, rid, _, best_eid = _make_kaggle_run(tmp_path / "http", "gen2-llm-http-r1")
    bad_eid = _add_eval_row(sr, rid, sha_hex="d" * 64, state="scored", dev_score=0.55, delivery_ready=True)
    rp = tmp_path / "http/runs" / rid
    (rp / "trajectory").mkdir(parents=True, exist_ok=True)
    (rp / "trajectory/NOTES.md").write_text(
        f"# Ledger\n\n## H1: quantile scaling ({best_eid})\n- Implemented fold-safe quantile scaling.\n\n## Early finish\n- Keep R2 as best checkpoint.\n",
        encoding="utf-8",
    )

    canary_key = "sk-canary-HttpTest-MustNeverLeak-987654321"
    received_headers: list[str | None] = []
    leaked_redirects: list[dict[str, Any]] = []
    stop_ev = threading.Event()

    class _MultiHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            _ = self.rfile.read(length)
            if self.path == "/redirect":
                self.send_response(307)
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_address[1]}/steal")
                self.end_headers()
                return
            if self.path == "/steal":
                leaked_redirects.append({"auth": self.headers.get("Authorization")})
                self.send_response(200)
                self.end_headers()
                return
            if self.path == "/slow":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "4096")
                self.end_headers()
                try:
                    for _ in range(40):
                        if stop_ev.is_set():
                            break
                        self.wfile.write(b"x" * 16)
                        self.wfile.flush()
                        time.sleep(0.15)
                except OSError:
                    pass
                return

            auth = self.headers.get("Authorization")
            received_headers.append(auth)
            if auth != f"Bearer {canary_key}":
                self.send_response(401)
                self.end_headers()
                self.wfile.write(f"unauthorized {canary_key}".encode("utf-8"))
                return
            llm_json = {
                "mechanism_changes": [
                    {"entry_id": "mc-llm-h1", "candidate_ref": best_eid, "summary_objective": "Implemented fold-safe quantile scaling.", "touched_modules": ["features/scaler.py"], "reproduction_hint": "Inspect NOTES_REDACTED.md#L3.", "note_anchor": "NOTES_REDACTED.md#L3", "provenance_run_id": rid, "metric_claims": []}
                ],
                "falsified_dead_ends": [
                    {"dead_end_id": "de-oob", "hypothesis_tried": "Out of bounds line", "objective_failure_reason": "No line.", "reopen_condition": "Never.", "evidence_ref": "ev:notes/l999", "provenance_run_id": rid, "carried_forward": False},
                    {"dead_end_id": "de-empty-ev", "hypothesis_tried": "Missing ev_ref", "objective_failure_reason": "Empty ref.", "reopen_condition": "Never.", "evidence_ref": "", "provenance_run_id": rid, "carried_forward": False},
                    {"dead_end_id": "de-prot-line", "hypothesis_tried": "Paraphrased winner", "objective_failure_reason": "Cites Early finish.", "reopen_condition": "Never.", "evidence_ref": "ev:notes/l7", "provenance_run_id": rid, "carried_forward": False},
                    {"dead_end_id": "de-llm-bad", "hypothesis_tried": "Unbounded polynomial expansion", "objective_failure_reason": "Feature collinearity degraded folds.", "reopen_condition": "Reopen with selection.", "evidence_ref": f"ev:eval/{bad_eid}", "provenance_run_id": rid, "carried_forward": False},
                ],
                "unverified_hypotheses": [],
            }
            content_fenced = "```json\n" + json.dumps(llm_json, ensure_ascii=False) + "\n```"
            body = json.dumps({"choices": [{"message": {"role": "assistant", "content": content_fenced}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), _MultiHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
        monkeypatch.delenv("TRAJECTORY_OPS_LLM_API_KEY", raising=False)
        monkeypatch.setenv("KAGGLE_PHANROUTER_API_KEY", canary_key)

        out_ok = tmp_path / "out_llm_ok"
        rep_ok = run_u_local(rid, output_dir=out_ok, state_root=sr, tech_memory_mode="llm", llm_endpoint=f"http://127.0.0.1:{port}/v1/chat/completions", llm_model="phanrouter-PR-O-6.2-sol", llm_timeout_sec=10.0)
        assert rep_ok["status"] == "ok" and rep_ok["tech_memory_summary"]["mode_effective"] == "llm"
        assert received_headers[-1] == f"Bearer {canary_key}"
        tm_ok = json.loads((_u_payload(out_ok) / "TECH_MEMORY.json").read_text(encoding="utf-8"))
        assert tm_ok["mechanism_changes"][0]["metric_claims"][0]["verified_value"] == 0.85
        assert [d["evidence_ref"] for d in tm_ok["falsified_dead_ends"]] == [f"ev:eval/{bad_eid}"]
        rej_codes = [r["reason_code"] for r in tm_ok["rejected_diagnostics"]]
        assert {"invalid_evidence_ref_line_out_of_bounds", "schema_invalid_field_types", "dead_end_contradicts_host_winner_or_positive"}.issubset(rej_codes)

        # TRAJECTORY_OPS_LLM_API_KEY precedence -> 401 fallback + 0 key leak
        wrong_key = "sk-wrong-precedence-key-must-never-leak-11111"
        monkeypatch.setenv("TRAJECTORY_OPS_LLM_API_KEY", wrong_key)
        out_401 = tmp_path / "out_llm_401"
        rep_401 = run_u_local(rid, output_dir=out_401, state_root=sr, tech_memory_mode="llm", llm_endpoint=f"http://127.0.0.1:{port}/v1/chat/completions", llm_model="phanrouter-PR-O-6.2-sol", llm_timeout_sec=10.0)
        assert received_headers[-1] == f"Bearer {wrong_key}"
        assert rep_401["status"] == "degraded" and rep_401["tech_memory_summary"]["fallback_reason_code"] == "llm_http_error_fallback_deterministic"
        for root_dir in (out_ok, out_401):
            for fp in root_dir.rglob("*"):
                if fp.is_file():
                    txt = fp.read_text(encoding="utf-8", errors="replace")
                    assert canary_key not in txt and wrong_key not in txt

        # 3xx redirect blocked fail-closed with 0 Bearer leak to target
        synth_redir = LLMNoteSynthesizer(endpoint_url=f"http://127.0.0.1:{port}/redirect", model="test-model", timeout_sec=5.0)
        raw_r, err_r = synth_redir._invoke_openai_http({"run_id": "r1"})
        assert raw_r is None and err_r == "llm_http_error_fallback_deterministic" and leaked_redirects == []

        # 0.5s hard wall-clock deadline against slow-drip stream
        synth_slow = LLMNoteSynthesizer(endpoint_url=f"http://127.0.0.1:{port}/slow", model="test-model", timeout_sec=0.5)
        t0 = time.monotonic()
        raw_s, err_s = synth_slow._invoke_openai_http({"run_id": "r1"})
        elapsed = time.monotonic() - t0
        assert raw_s is None and err_s == "llm_timeout_fallback_deterministic"
        assert elapsed <= 0.65, f"Hard wall-clock budget exceeded: {elapsed:.3f}s > 0.65s"
    finally:
        stop_ev.set()
        srv.shutdown()
        srv.server_close()
