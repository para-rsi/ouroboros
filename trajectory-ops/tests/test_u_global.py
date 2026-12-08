"""Comprehensive tests for Cross-Problem U-Global engine, U-Local LB regression gate, and atomic RENAME_EXCHANGE."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import stat
import pytest

from trajectory_ops.cli import main as cli_main
from trajectory_ops.common import publish_directory_generation
from trajectory_ops.redactor import IndependentByteEntropyScanner, RuleStructuredScanner
from trajectory_ops.rule0 import RULE0_CONFIG_SCHEMA_VERSION, load_rule0_config
from trajectory_ops.u_global import (
    CompactViewBudgetError,
    CrossLaneIsolationError,
    _check_backlog_host_boundary,
    run_u_global,
    validate_failure_taxonomy_v1,
    validate_global_pattern_v1,
)
from trajectory_ops.u_local import run_u_local


def _write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")


def _build_synthetic_stage_b_fixture(base: Path) -> tuple[Path, Path, Path]:
    """Build a realistic sealed 3-run (3 domains, 2 independent lineages) + legacy Stage B fixture."""
    state_root = base / "state"
    stage_b = base / "stage_b"
    cfg_path = base / "config/rule0_live.json"

    _write_json(
        cfg_path,
        {
            "schema": RULE0_CONFIG_SCHEMA_VERSION,
            "lane": "live",
            "terms": ["synth-alpha-comp", "synth-doc-suite-a", "synth-doc-suite-b"],
            "aliases": ["alpha comp alias"],
            "dataset_fingerprints": ["synth-ds-fp-01"],
            "regexes": [r"\bsynth-(?:alpha|doc)-[a-z0-9]+\b"],
            "combo_rules": [
                {"rule_id": "synth_combo", "required_tokens": ["synth", "alpha", "comp"], "min_match": 3}
            ],
        },
    )

    runs_spec = [
        # Kaggle run with verified LB regression (has verified LB, regressed -> NOT missing_verified_online_receipt!)
        # Also has 2 distinct failed submissions in PUBLIC_LB.json to test per-submission_id counting!
        (
            "live-k-r1",
            "kaggle",
            {"task": "kaggle", "kaggle": {"competition": "synth-alpha-comp", "direct_zip": {"fold": "3salts"}}},
            "pending_calibration",
            "kaggle_verified_public_lb_regressed_vs_prior_t0",
            True,   # has_verified_public_lb
            True,   # local_vs_lb_divergence
            1e-6,
            "subscription_pause",
            None,
            4,      # subagent_session_count > 0
            3,      # total_eval_rows
            2,      # scored_eligible_count
        ),
        # Darvin doc suite A (no verified online LB -> missing_verified_online_receipt, 0 subagents!)
        (
            "live-d-a1",
            "darvin",
            {"task": "darvin", "darvin": {"slug": "synth-doc-suite-a", "judge_model": "shared-llm-judge-v1", "metric": "m"}},
            "pending_calibration",
            "darvin_local_seal_beats_t0_online_receipt_unverified",
            False,
            False,
            0.0,
            "route_mismatch",
            "route_mismatch",
            0,      # 0 subagents -> must NOT be cited by gp_obs_006!
            5,
            4,
        ),
        # Darvin doc suite B (shares LLM judge with A, has subagents=2, keep_t0)
        (
            "live-d-b1",
            "darvin",
            {"task": "darvin", "custom_suite": {"slug": "synth-doc-suite-b", "judge_model": "shared-llm-judge-v1", "metric": "m"}},
            "keep_t0",
            "no_eligible_candidate_above_threshold",
            False,
            False,
            0.0,
            "budget_exhausted",
            "budget_exhausted",
            2,      # subagent_session_count > 0
            1,
            0,
        ),
    ]

    for rid, task, judge_doc, act, reason, has_lb, div, me, lerr, bterm, sub_cnt, tot_ev, elig_ev in runs_spec:
        rp = base / "runs" / rid
        rp.mkdir(parents=True, exist_ok=True)
        sd = state_root / rid
        _write_json(
            sd / "RUN.json",
            {"run_id": rid, "run_path": str(rp), "phase": "sealed", "box_stopped": True, "writer_exited_at": 1796600000.0},
        )
        _write_json(sd / "JUDGE.json", judge_doc)
        if task == "kaggle":
            # Full sealed 3-piece receipts required by verify_run_sealed_exit
            for fn in ("SEAL.json", "FINAL_CLOSEOUT.json", "DELIVERY.json"):
                _write_json(rp / fn, {"run_id": rid})
                _write_json(sd / "host" / fn, {"run_id": rid})
            _write_json(rp / "LIVE_STATUS.json", {"last_error": lerr})
            _write_json(
                sd / "host/PUBLIC_LB.json",
                {
                    "submissions": [
                        {"id": "sub_fail_01", "phase": "failed"},
                        {"id": "sub_fail_02", "phase": "stalled_timeout"},
                    ]
                },
            )
        else:
            res_doc = {"status": {"last_error": lerr, "budget": {"terminal": bterm}}}
            _write_json(rp / "RESULT.json", res_doc)
            _write_json(sd / "host/RESULT.json", res_doc)

        _write_json(
            stage_b / "l1/live" / rid / "L1_MANIFEST.json",
            {"status": "passed", "subagent_session_count": sub_cnt},
        )
        _write_json(
            stage_b / "u_local" / rid / "U_REPORT.json",
            {
                "schema": "stage-b-u-local-report-v1",
                "status": "ok",
                "run_id": rid,
                "lane": "live",
                "task": task,
                "local_vs_lb_divergence": div,
                "ruler_audit_summary": {
                    "total_eval_rows": tot_ev,
                    "verified_count": tot_ev,
                    "scored_eligible_count": elig_ev,
                    "invalid_legacy_fields_count": 2 if task == "darvin" else 0,
                },
            },
        )
        _write_json(
            stage_b / "u_local" / rid / "T0_PROMOTION.json",
            {
                "schema": "stage-b-t0-promotion-v1",
                "run_id": rid,
                "lane": "live",
                "task": task,
                "action": act,
                "reason": reason,
                "min_effect": me,
                "effective_threshold": me,
                "local_vs_lb_divergence": div,
                "promoted_candidate": (
                    {"candidate_id": "e-cand", "public_lb_verified": has_lb, "public_lb_score": 0.88 if has_lb else None}
                    if act != "keep_t0"
                    else None
                ),
            },
        )

    _write_json(
        stage_b / "l2/live/STAGE_B_SUMMARY.json",
        {
            "schema": "stage-b-l2-summary-v2",
            "lane": "live",
            "run_ids": [x[0] for x in runs_spec],
            "l1_summary": {"runs_passed": 3, "runs_quarantined": 0, "total_scanner_a_hits": 0, "total_scanner_b_hits": 0},
            "sft_manifest": {"sample_count": 3, "closed_verified_tree_links": 6, "total_starts_in_prefix": 8, "unclosed_or_uncached_tree_links": 2},
            "eval_pair_audit": {"process_rm_eval_pairs": 4, "zero_threshold_diagnostic_runs": ["live-d-a1", "live-d-b1"]},
            "rm_freeze_status": {"valid_eval_pairs": 4, "unique_artifact_endpoints": 3, "disjoint_evidence_units": 2, "rm_training_frozen": True},
        },
    )
    _write_json(
        stage_b / "legacy_pool/LEGACY_POOL_SUMMARY.json",
        {
            "schema": "stage-b-legacy-pool-summary-v1",
            "lane": "live",
            "eval_pairs_generated": 0,
            "mixed_with_gen2": False,
            "files_passed_redaction": 15,
            "files_quarantined": 0,
            "taxonomy_entry_count": 5,
            "failure_category_counts": {"timeout_or_deadline": 12, "validation_or_metric_error": 20},
        },
    )
    # Write LEGACY_FAILURE_TAXONOMY.jsonl with exact unique anon_rollout_id counts: timeout=3, validation=2 (NOT 15!)
    leg_tax_lines = [
        {"anon_rollout_id": "run_leg_01", "failure_category": "timeout_or_deadline", "occurrence_count": 4},
        {"anon_rollout_id": "run_leg_02", "failure_category": "timeout_or_deadline", "occurrence_count": 5},
        {"anon_rollout_id": "run_leg_03", "failure_category": "timeout_or_deadline", "occurrence_count": 3},
        {"anon_rollout_id": "run_leg_01", "failure_category": "validation_or_metric_error", "occurrence_count": 10},
        {"anon_rollout_id": "run_leg_04", "failure_category": "validation_or_metric_error", "occurrence_count": 10},
    ]
    (stage_b / "legacy_pool/LEGACY_FAILURE_TAXONOMY.jsonl").write_text(
        "\n".join(json.dumps(x) for x in leg_tax_lines) + "\n", encoding="utf-8"
    )
    return state_root, stage_b, cfg_path


def test_u_global_end_to_end_all_mustfix_invariants(tmp_path: Path) -> None:
    """Covers MF-4 (0/0 scanners on ALL 4 files incl. GLOBAL_REPORT.json), MF-5 (preconditions + split tags + unique legacy rollouts), MF-6 (submission_id count), MF-7 (Host P0-3 fidelity), QF-9 (dynamic counts)."""
    state_root, stage_b, cfg_path = _build_synthetic_stage_b_fixture(tmp_path)
    out_dir = stage_b / "u_global/live"

    rep = run_u_global(
        lane="live",
        stage_b_root=stage_b,
        output_dir=out_dir,
        rule0_config_path=cfg_path,
        state_root=state_root,
        lane_salt="test-uglobal-salt-01",
    )

    # Dual deduplication: 3 problem domains, 2 independent lineages (shared LLM judge)
    dedup = rep["deduplication_accounting"]
    assert dedup["raw_run_count"] == 3
    assert dedup["deduplicated_domain_count"] == 3
    assert dedup["independent_lineage_count"] == 2

    # MF-4: GLOBAL_REPORT.json contains ZERO host paths / usernames / competition names, & ALL 4 files pass Scanner A/B 0/0!
    assert rep["dual_scanner_audit"]["artifacts_scanned"] == [
        "GLOBAL_PATTERNS.jsonl",
        "FAILURE_TAXONOMY.jsonl",
        "PLATFORM_ACTION_BACKLOG.md",
        "GLOBAL_REPORT.json",
    ]
    assert rep["dual_scanner_audit"] == {
        "artifacts_scanned": [
            "GLOBAL_PATTERNS.jsonl",
            "FAILURE_TAXONOMY.jsonl",
            "PLATFORM_ACTION_BACKLOG.md",
            "GLOBAL_REPORT.json",
        ],
        "scanner_a_hits": 0,
        "scanner_b_hits": 0,
        "passed": True,
    }
    for k in rep["input_sha256s"]:
        assert k.startswith("ev:input/live/"), f"Non-opaque input key leaked: {k}"
        assert "/" not in k.split("ev:input/live/")[1].split("/")[0]
    r0_cfg = load_rule0_config(cfg_path, expected_lane="live")
    sa = RuleStructuredScanner(deny_list=r0_cfg.to_lane_deny_list())
    sb = IndependentByteEntropyScanner(deny_list=r0_cfg.to_lane_deny_list())
    rep_disk = json.loads((out_dir / "GLOBAL_REPORT.json").read_text())
    assert sa.scan_record(rep_disk, root_location="report") == []
    assert sb.scan_record(rep_disk, root_location="report") == []

    # MF-5: Pattern precondition filtering (gp_obs_006 cites ONLY the 2 runs with subagent_session_count > 0, NOT live-d-a1!)
    pat_rows = [json.loads(ln) for ln in (out_dir / "GLOBAL_PATTERNS.jsonl").read_text().splitlines() if ln.strip()]
    pat_by_id = {p["pattern_id"]: p for p in pat_rows}
    assert len(pat_by_id["gp_obs_006_subagent_tree_closure"]["evidence_refs"]) == 2
    assert "gp_obs_001_verified_lb_promotion" not in pat_by_id  # no promoted verified LB run in this fixture!
    for row in pat_rows:
        assert validate_global_pattern_v1(row, expected_lane="live") == []

    # MF-5 & MF-6: Taxonomy splits verified_lb_regression vs missing_verified_online_receipt, counts 2 submissions on 1 run,
    # and aggregates Legacy unique anon_rollout_id (3 & 2, NOT 15!)
    tax_rows = [json.loads(ln) for ln in (out_dir / "FAILURE_TAXONOMY.jsonl").read_text().splitlines() if ln.strip()]
    tax_by_cat = {t["failure_category"]: t for t in tax_rows}
    assert tax_by_cat["verified_lb_regression"]["affected_run_count"] == 1
    assert tax_by_cat["missing_verified_online_receipt"]["affected_run_count"] == 1  # live-d-a1 only; live-k-r1 excluded!
    assert tax_by_cat["kaggle_submission_failed_or_stalled"]["affected_run_count"] == 1
    assert tax_by_cat["kaggle_submission_failed_or_stalled"]["occurrence_count"] == 2  # 2 distinct submission IDs!
    assert tax_by_cat["timeout_or_deadline"]["affected_run_count"] == 3
    assert tax_by_cat["validation_or_metric_error"]["affected_run_count"] == 2
    for row in tax_rows:
        assert validate_failure_taxonomy_v1(row, expected_lane="live") == []

    # MF-7 & QF-9: Backlog P0-3 respects 12-06 Host Boundary (unset/null fidelity) and uses dynamic 0 counts (no hardcoded `1`)!
    bkl = (out_dir / "PLATFORM_ACTION_BACKLOG.md").read_text()
    assert "unset/null" in bkl
    assert "`auth_hard_error` hit `0` run(s)" in bkl
    assert "in Gen 2, `0` run(s) hit `native_crashed`" in bkl
    assert "1` runs accumulated `2` non-scored Kaggle submissions" in bkl

    # Perms 0700/0600
    assert stat.S_IMODE(out_dir.stat().st_mode) == 0o700
    for fn in ("GLOBAL_PATTERNS.jsonl", "FAILURE_TAXONOMY.jsonl", "PLATFORM_ACTION_BACKLOG.md", "GLOBAL_REPORT.json"):
        assert stat.S_IMODE((out_dir / fn).stat().st_mode) == 0o600

    # CLI smoke + second run atomic RENAME_EXCHANGE over existing marked dir!
    rc = cli_main(
        [
            "u-global",
            "--lane",
            "live",
            "--stage-b-root",
            str(stage_b),
            "--output-dir",
            str(out_dir),
            "--rule0-config",
            str(cfg_path),
            "--state-root",
            str(state_root),
            "--lane-salt",
            "test-uglobal-salt-02",
        ]
    )
    assert rc == 0 and (out_dir / "GLOBAL_REPORT.json").is_file()


def test_u_global_mf2_mf3_mf8_boundaries_budgets_and_atomic_exchange(tmp_path: Path) -> None:
    """MF-2 (sealed-exit/lane/unrelated-dir), MF-3 (pre-read stat budget + immutable caps + JSON-only), MF-8 (RENAME_EXCHANGE)."""
    state_root, stage_b, cfg_path = _build_synthetic_stage_b_fixture(tmp_path)
    out_dir = stage_b / "u_global/live_case"

    # MF-3: Caller CANNOT loosen hard normative caps!
    with pytest.raises(CompactViewBudgetError, match="total_limit out of bounds"):
        run_u_global(lane="live", stage_b_root=stage_b, output_dir=out_dir, rule0_config_path=cfg_path, state_root=state_root, total_limit=50000)
    with pytest.raises(CompactViewBudgetError, match="per_run_limit out of bounds"):
        run_u_global(lane="live", stage_b_root=stage_b, output_dir=out_dir, rule0_config_path=cfg_path, state_root=state_root, per_run_limit=2048)

    # MF-3: Rejects non-JSON extra evidence (.md / .txt) AND oversized .json via os.lstat BEFORE reading!
    raw_tree = tmp_path / "TREE.md"
    raw_tree.write_text("# full tree\n", encoding="utf-8")
    with pytest.raises(ValueError, match="raw_unbounded_artifact_forbidden_in_u_global"):
        run_u_global(lane="live", stage_b_root=stage_b, output_dir=out_dir, rule0_config_path=cfg_path, state_root=state_root, extra_evidence_paths=[raw_tree])

    txt_ev = tmp_path / "notes.txt"
    txt_ev.write_text("plain text", encoding="utf-8")
    with pytest.raises(ValueError, match="extra_evidence_must_be_structured_json_or_jsonl"):
        run_u_global(lane="live", stage_b_root=stage_b, output_dir=out_dir, rule0_config_path=cfg_path, state_root=state_root, extra_evidence_paths=[txt_ev])

    oversized = tmp_path / "huge.json"
    oversized.write_text(json.dumps({"blob": "x" * 9000}), encoding="utf-8")
    with pytest.raises(CompactViewBudgetError, match="extra_evidence_file_exceeds_on_demand_budget"):
        run_u_global(lane="live", stage_b_root=stage_b, output_dir=out_dir, rule0_config_path=cfg_path, state_root=state_root, extra_evidence_paths=[oversized])

    # MF-2: Refuse overwriting existing unrelated directory lacking GLOBAL_REPORT.json!
    unrelated = stage_b / "u_global/unrelated_existing"
    unrelated.mkdir(parents=True)
    (unrelated / "important.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing to overwrite existing non-U-Global directory"):
        run_u_global(lane="live", stage_b_root=stage_b, output_dir=unrelated, rule0_config_path=cfg_path, state_root=state_root)
    assert (unrelated / "important.txt").read_text() == "keep me"

    # MF-2: Refuse output_dir outside stage_b/u_global
    with pytest.raises(ValueError):
        run_u_global(lane="live", stage_b_root=stage_b, output_dir=tmp_path / "outside_dir", rule0_config_path=cfg_path, state_root=state_root)

    # MF-2: Unsealed run rejected BEFORE touching RUN.run_path!
    rj_p = state_root / "live-k-r1/RUN.json"
    rj = json.loads(rj_p.read_text())
    rj["box_stopped"] = False
    rj_p.write_text(json.dumps(rj), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsealed run rejected"):
        run_u_global(lane="live", stage_b_root=stage_b, output_dir=out_dir, rule0_config_path=cfg_path, state_root=state_root)
    # Restore box_stopped=True, then test cross-lane research_dev run_path blocked!
    rj["box_stopped"] = True
    rj["run_path"] = str(tmp_path / "rsi-research/bad-run")
    rj_p.write_text(json.dumps(rj), encoding="utf-8")
    with pytest.raises(CrossLaneIsolationError):
        run_u_global(lane="live", stage_b_root=stage_b, output_dir=out_dir, rule0_config_path=cfg_path, state_root=state_root)

    # MF-8: Verify single-syscall renameat2 RENAME_EXCHANGE atomic directory replacement + marker guard!
    ex_root = tmp_path / "exchange_test"
    ex_root.mkdir()
    target = ex_root / "live"
    s1 = ex_root / ".stage1"
    s1.mkdir(); (s1 / "GLOBAL_REPORT.json").write_text('{"gen": 1}', encoding="utf-8")
    publish_directory_generation(s1, target, confined_root=ex_root, required_existing_marker="GLOBAL_REPORT.json")
    assert json.loads((target / "GLOBAL_REPORT.json").read_text()) == {"gen": 1}
    assert not s1.exists()

    s2 = ex_root / ".stage2"
    s2.mkdir(); (s2 / "GLOBAL_REPORT.json").write_text('{"gen": 2}', encoding="utf-8")
    publish_directory_generation(s2, target, confined_root=ex_root, required_existing_marker="GLOBAL_REPORT.json")
    assert json.loads((target / "GLOBAL_REPORT.json").read_text()) == {"gen": 2}
    assert not s2.exists()  # swapped-out gen 1 cleaned up cleanly

    # Marker guard rejects swapping into an unmarked directory
    unmarked = ex_root / "unmarked"
    unmarked.mkdir(); (unmarked / "other.txt").write_text("x", encoding="utf-8")
    s3 = ex_root / ".stage3"
    s3.mkdir(); (s3 / "GLOBAL_REPORT.json").write_text('{"gen": 3}', encoding="utf-8")
    with pytest.raises(ValueError, match="without marker"):
        publish_directory_generation(s3, unmarked, confined_root=ex_root, required_existing_marker="GLOBAL_REPORT.json")
    assert (unmarked / "other.txt").read_text() == "x"


def test_u_local_mf1_strict_prior_t0_lb_matching_non_winner_type_c_and_minimize(tmp_path: Path) -> None:
    """MF-1: Non-winner same-comp scored match, Type C entry-SHA non-collision, first_verified_lb_anchor, minimize regression, bare float ignored."""
    import shutil
    from tests.test_u_local_g5_g6 import _build_synthetic_kaggle_run
    from trajectory_ops.receipts import recompute_host_artifact_hash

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
    t0_doc = json.loads((out_reg / "T0_PROMOTION.json").read_text())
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
