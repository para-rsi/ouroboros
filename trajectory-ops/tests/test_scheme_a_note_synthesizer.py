"""Tests for Module 6 (Scheme A): Objective Technical Memory Synthesizer & Read-Only Redacted Notes Bundle."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
from typing import Any

from trajectory_ops.cli import main as cli_main
from trajectory_ops.common import sha256_file
from trajectory_ops.note_synthesizer import (
    SynthesizerBackend,
    SynthesizerRawResult,
)
from trajectory_ops.redactor import (
    ChainRedactionContext,
    IndependentByteEntropyScanner,
    LaneDenyList,
    RuleStructuredScanner,
)
from trajectory_ops.u_local import run_u_local, verify_brief_g5

from tests.test_u_local_g5_g6 import _build_synthetic_kaggle_run


class _StubBackend(SynthesizerBackend):
    mode_name = "llm"

    def __init__(self, result: SynthesizerRawResult) -> None:
        self._result = result

    def synthesize(self, inputs: Any) -> SynthesizerRawResult:
        return self._result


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
    tm_path = out_dir / "TECH_MEMORY.json"
    bundle_dir = out_dir / "readonly_notes_bundle"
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
        out_dir / "DEV_BRIEF_NEXT.md",
        out_dir / "TREE_NEXT.md",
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
        "172.28.4.52",
        "10.100.121.15",
        "secret_comp_canary_term",
    )
    for fp in (tm_path, out_dir / "DEV_BRIEF_NEXT.md", out_dir / "TREE_NEXT.md", notes_red_path, diff_red_path):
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
    for fp in (tm_path, out_dir / "DEV_BRIEF_NEXT.md", out_dir / "TREE_NEXT.md", notes_red_path, diff_red_path):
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

    tm = json.loads((out_dir / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert [m["entry_id"] for m in tm["mechanism_changes"]] == ["mc-good-obj"]
    assert [d["dead_end_id"] for d in tm["falsified_dead_ends"]] == ["de-good-obj"]
    rej_codes = [r["reason_code"] for r in tm["rejected_diagnostics"]]
    assert rej_codes.count("g5_strategy_word_rejected") == 4

    brief_txt = (out_dir / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8")
    tree_txt = (out_dir / "TREE_NEXT.md").read_text(encoding="utf-8")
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

    tm = json.loads((out_dir / "TECH_MEMORY.json").read_text(encoding="utf-8"))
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
    assert (out_to / "DEV_BRIEF_NEXT.md").is_file()
    assert (out_to / "TECH_MEMORY.json").is_file()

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
    assert "MustNeverLeak1234567890" not in (out_bad_json / "U_REPORT.json").read_text(encoding="utf-8")
    assert "MustNeverLeak1234567890" not in (out_bad_json / "TECH_MEMORY.json").read_text(encoding="utf-8")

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


def test_scheme_a_multi_round_dead_end_inheritance_dedup_and_cli(tmp_path: Path) -> None:
    """Test 5: Round 1 -> Round 2 -> Round 3 inherits & deduplicates verified dead ends with provenance preserved."""
    # Round 1
    sr1, rid1, t0_1, best_1 = _build_synthetic_kaggle_run(tmp_path / "r1")
    _seed_notes_and_diffs(tmp_path / "r1/runs" / rid1, best_1, t0_1)
    out_r1 = tmp_path / "u_r1"
    rep_r1 = run_u_local(rid1, output_dir=out_r1, state_root=sr1, tech_memory_mode="deterministic")
    assert rep_r1["status"] == "ok"
    tm_r1 = json.loads((out_r1 / "TECH_MEMORY.json").read_text(encoding="utf-8"))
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
    tm_r2 = json.loads((out_r2 / "TECH_MEMORY.json").read_text(encoding="utf-8"))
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
    tm_r3 = json.loads((out_r3 / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    ids_r3 = [d["dead_end_id"] for d in tm_r3["falsified_dead_ends"]]
    assert len(ids_r3) == len(set(ids_r3))
    assert r1_de_ids.issubset(set(ids_r3))
    assert "carried_forward" in (out_r3 / "TREE_NEXT.md").read_text(encoding="utf-8")
    assert "carried_forward" not in (out_r3 / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8")
