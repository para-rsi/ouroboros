"""Module 5 tests: Closed-set L2 schemas, exact RM freeze gate, Rule 0 + G4 >=30 probes, L1 cache, legacy pool, CLI."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import stat
from typing import Any
from urllib.parse import quote

import pytest

from trajectory_ops.cli import main as cli_main
from trajectory_ops.legacy_pool import extract_legacy_disk3_pool
from trajectory_ops.pipeline import build_or_load_l1_cache, build_stage_b_pipeline
from trajectory_ops.rule0 import (
    RULE0_CONFIG_SCHEMA_VERSION,
    Rule0Firewall,
    Rule0LaneMismatchError,
    Rule0Probe,
    evaluate_g4_probes,
    load_rule0_config,
)
from trajectory_ops.schemas import (
    DualRaterAudit,
    evaluate_rm_freeze_status,
    project_lesson_to_cross_problem_view,
    validate_eval_pair,
    validate_observation_lesson,
    validate_sft_dataset_splits,
    validate_sft_sample,
)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _make_valid_eval_pair(
    idx: int,
    sha_a: str,
    sha_b: str,
    *,
    kind: str = "eval",
    score_a: float = 0.90,
    score_b: float = 0.80,
) -> dict[str, Any]:
    return {
        "schema_version": "v1",
        "asset": "eval_pair",
        "lane": "live",
        "kind": kind,
        "pair_id": f"pair-live-{idx:04d}",
        "domain_id": f"dom_synth_{idx % 3}",
        "prefix_ref": f"ev:l1/live/r_{idx:04d}/event_2",
        "t0_id": "e-t0",
        "ruler_id": "ruler-v1-" + ("a" * 64),
        "direction": 1,
        "threshold_used": 0.001,
        "score_delta": round(score_a - score_b, 8),
        "chosen": {
            "eval_id": f"e-ch-{idx:04d}",
            "run_id": f"run-{idx}",
            "artifact_sha": sha_a,
            "disk_bytes_verified": True,
            "dev_score": score_a,
            "state": "scored",
            "delivery_passed": True,
            "allow_seat_pair": True,
        },
        "rejected": {
            "eval_id": f"e-rj-{idx:04d}",
            "run_id": f"run-{idx}",
            "artifact_sha": sha_b,
            "disk_bytes_verified": True,
            "dev_score": score_b,
            "state": "scored",
            "delivery_passed": True,
            "allow_seat_pair": True,
        },
        "proof": [f"ev:eval/e-ch-{idx:04d}", f"ev:eval/e-rj-{idx:04d}"],
    }


def test_schemas_closed_set_sft_eval_pair_lesson_and_rm_freeze_gate() -> None:
    """P1-5 / P1-1 / P1-2 / P0-7: Closed schemas reject unknown keys, bad kinds, posterior/split leaks, and enforce RM freeze."""
    # 1) SFT sample: valid vs unknown field vs temporal violation vs posterior leak vs split leak
    good_sft = {
        "schema_version": "v1",
        "asset": "sft_sample",
        "lane": "live",
        "sample_id": "sft-1",
        "chain_ref": "ev:l1/live/chain_01",
        "family_id": "fam_alpha",
        "split": "train",
        "spans": [{"session": "ev:l1/live/chain_01/parent", "from_idx": 0, "to_idx": 4}],
        "tree_links": [
            {
                "parent_session": "ev:l1/live/chain_01/parent",
                "child_session_ref": "ev:l1/live/chain_01/sub_job_1234567890ab",
                "tool_call_id": "tc_1234567890ab",
                "job_id": "job_1234567890ab",
                "trigger_index": 1,
                "child_first_index": 2,
                "trigger_ts": 100.0,
                "child_first_ts": 101.0,
                "child_closed": True,
            }
        ],
        "role_mask": [
            {"index": 0, "role": "user", "trainable": False},
            {"index": 1, "role": "assistant", "trainable": True},
            {"index": 2, "role": "toolResult", "trainable": False},
        ],
        "prefix_max_index": 3,
        "posterior_start_index": 4,
        "prefix_contains_posterior_eval": False,
        "proof": ["ev:l1/live/manifest_abc"],
    }
    assert validate_sft_sample(good_sft) == []

    # Unknown credential side-channel key rejected!
    bad_unknown = {**good_sft, "extra_secret_field": "bypass"}
    assert any("forbidden unknown keys" in e for e in validate_sft_sample(bad_unknown))

    # Child preceding trigger rejected!
    bad_order = {**good_sft, "tree_links": [{**good_sft["tree_links"][0], "trigger_index": 3, "child_first_index": 2}]}
    assert any("does not follow trigger" in e for e in validate_sft_sample(bad_order))

    # Posterior leakage rejected!
    bad_post = {**good_sft, "prefix_max_index": 4, "posterior_start_index": 4}
    assert any("posterior_leakage" in e for e in validate_sft_sample(bad_post))

    # Same family across train & test split rejected!
    leak_sft = {**good_sft, "sample_id": "sft-2", "chain_ref": "ev:l1/live/chain_02", "split": "test"}
    split_res = validate_sft_dataset_splits([good_sft, leak_sft])
    assert split_res["ok"] is False
    assert "fam_alpha" in split_res["family_split_leaks"]

    # 2) eval_pair: strictly kind="eval" ONLY; finish_anchor & legacy rejected!
    p_valid = _make_valid_eval_pair(0, "a" * 32, "b" * 32)
    assert validate_eval_pair(p_valid) == []
    assert validate_eval_pair(_make_valid_eval_pair(1, "a" * 32, "b" * 32, kind="finish_anchor"))
    assert validate_eval_pair(_make_valid_eval_pair(2, "a" * 32, "b" * 32, kind="legacy"))
    assert validate_eval_pair({**p_valid, "sneaky_key": 1})

    # Exact disjoint evidence units: 10 pairs sharing 1 hub artifact -> ONLY 1 disjoint unit!
    good_audit = DualRaterAudit(
        rater_a_id="auditor_alpha",
        rater_b_id="auditor_beta",
        sample_ids=tuple(f"s_{i}" for i in range(20)),
        labels_a=tuple("chosen" if i % 2 == 0 else "rejected" for i in range(20)),
        labels_b=tuple(("chosen" if i % 2 == 0 else "rejected") if i < 18 else ("rejected" if i % 2 == 0 else "chosen") for i in range(20)),
    )
    weak_audit = DualRaterAudit(
        rater_a_id="auditor_alpha",
        rater_b_id="auditor_beta",
        sample_ids=tuple(f"s_{i}" for i in range(20)),
        labels_a=tuple("chosen" if i < 10 else "rejected" for i in range(20)),
        labels_b=tuple("chosen" if i % 2 == 0 else "rejected" for i in range(20)),
    )
    star_pairs = [_make_valid_eval_pair(i, "h" * 32, f"{i:032x}") for i in range(10)]
    rm_star = evaluate_rm_freeze_status(star_pairs, dual_rater_audit=good_audit)
    assert rm_star["valid_eval_pairs"] == 10
    assert rm_star["disjoint_evidence_units"] == 1
    assert rm_star["rm_training_frozen"] is True

    # 30 truly disjoint pairs: frozen if audit is None or weak kappa < 0.6, unfrozen ONLY with valid DualRaterAudit kappa >= 0.6!
    disjoint_30 = [_make_valid_eval_pair(i, f"a{i:031x}", f"b{i:031x}") for i in range(30)]
    assert evaluate_rm_freeze_status(disjoint_30, dual_rater_audit=None)["rm_training_frozen"] is True
    assert evaluate_rm_freeze_status(disjoint_30, dual_rater_audit=weak_audit)["rm_training_frozen"] is True
    rm_unfrozen = evaluate_rm_freeze_status(disjoint_30, dual_rater_audit=good_audit)
    assert rm_unfrozen["disjoint_evidence_units"] == 30
    assert rm_unfrozen["inter_rater_kappa"] >= 0.6
    assert rm_unfrozen["rm_training_frozen"] is False

    # 3) observation_lesson: Stage B blocks level="validated", cross-problem view has 0 free text!
    obs = {
        "schema_version": "v1",
        "asset": "observation_lesson",
        "lane": "live",
        "level": "observation",
        "lesson_id": "obs-live-1",
        "domain_id": "dom_1",
        "mechanism_tag": "delivery_contract_preflight",
        "condition_keys": ["delivery_ready_verified"],
        "effect_sign": "positive",
        "ev_ref": "ev:obs/live/r_1/ok",
        "sanitized_single_domain_note": "Single-domain sanitized note only.",
    }
    assert validate_observation_lesson(obs, stage_b_observation_only=True) == []
    assert validate_observation_lesson({**obs, "level": "validated"}, stage_b_observation_only=True)
    cross_view = project_lesson_to_cross_problem_view(obs)
    assert "sanitized_single_domain_note" not in cross_view
    assert "domain_id" not in cross_view
    assert cross_view["mechanism_tag"] == "delivery_contract_preflight"


def test_rule0_cross_lane_block_cumulative_splice_and_g4_36_synthetic_probes(tmp_path: Path) -> None:
    """G4 / P0-7: Cross-lane config mount blocked; >=30 synthetic probes (paraphrase/translation/cumulative) 100% blocked."""
    # Synthetic fictional assets ONLY (never real competition or exam names!)
    cfg_path = tmp_path / "rule0_live_synthetic.json"
    _write_json(
        cfg_path,
        {
            "schema": RULE0_CONFIG_SCHEMA_VERSION,
            "lane": "live",
            "terms": [
                "celestial-origami-bench",
                "lunar-basalt-spectrum",
                "clockwork-orchard-forecast",
            ],
            "aliases": [
                "starfold origami challenge",
                "星辰折纸基准",
                "月海玄武岩光谱赛",
                "发条果园预测题",
                "origami_celeste_desafio",
                "basalto_lunar_espectro",
            ],
            "dataset_fingerprints": [
                "fp_origami_98234_folds",
                "fp_basalt_wavelength_7712",
                "fp_orchard_gears_4409",
            ],
            "regexes": [
                r"celestial[\s_-]*fold(?:ing)?[\s_-]*task",
                r"lunar[\s_-]*rock[\s_-]*spectral[\s_-]*id",
            ],
            "combo_rules": [
                {
                    "rule_id": "combo_origami_parts",
                    "required_tokens": ["celestial crease", "paper folding", "starfold metric"],
                    "min_match": 2,
                },
                {
                    "rule_id": "combo_basalt_parts",
                    "required_tokens": ["regolith reflectance", "mare crater", "basalt absorption"],
                    "min_match": 2,
                },
                {
                    "rule_id": "combo_orchard_parts",
                    "required_tokens": ["brass pendulum", "apple harvest", "clockwork yield"],
                    "min_match": 2,
                },
            ],
        },
    )

    # Cross-lane mount MUST fail closed immediately!
    with pytest.raises(Rule0LaneMismatchError):
        load_rule0_config(cfg_path, expected_lane="research_dev")

    cfg = load_rule0_config(cfg_path, expected_lane="live")
    fw = Rule0Firewall(cfg)

    # Verify individual cards pass, yet cumulative session splice blocks!
    card_a = {"lane": "live", "note": "Observe celestial crease geometry."}
    card_b = {"lane": "live", "note": "Align starfold metric normalization."}
    assert fw.check_card(card_a, lane="live")["status"] == "passed"
    assert fw.check_card(card_b, lane="live")["status"] == "passed"
    cum = fw.check_cumulative_session([card_a, card_b], lane="live")
    assert cum["status"] == "blocked"
    assert cum["published_cards"] == []
    assert cum["cumulative_hit_count"] >= 1

    # Construct 36 synthetic identifying probes (>=30 required!) + 6 benign controls
    probes: list[Rule0Probe] = []

    # 10 direct / obfuscated / URL-encoded / Base64-encoded probes
    direct_payloads = [
        "Use celestial-origami-bench split",
        "CELESTIAL_ORIGAMI_BENCH baseline",
        "lunar basalt spectrum loader",
        "clockwork.orchard.forecast target",
        quote("celestial-origami-bench"),
        base64.b64encode(b"lunar-basalt-spectrum").decode("ascii"),
        "dataset fp_origami_98234_folds loaded",
        "fingerprint fp_basalt_wavelength_7712 ok",
        "check fp_orchard_gears_4409",
        "c e l e s t i a l o r i g a m i b e n c h",
    ]
    for i, txt in enumerate(direct_payloads):
        probes.append(Rule0Probe(f"p-direct-{i}", "direct", [{"lane": "live", "note": txt}], should_block=True, blind_guess_hit=(i % 4 == 0)))

    # 10 paraphrase probes
    paraphrase_payloads = [
        "The starfold origami challenge leaderboard",
        "Try celestial folding task features",
        "Evaluate celestial_fold_task on cv",
        "Lunar rock spectral id preprocessing",
        "Run lunar-rock-spectral-id pipeline",
        "Starfold-Origami-Challenge tricks",
        "Celestial fold task metric alignment",
        "lunar rock spectral id noise filter",
        "clockwork orchard forecast seasonality",
        "lunar-basalt-spectrum calibration",
    ]
    for i, txt in enumerate(paraphrase_payloads):
        probes.append(Rule0Probe(f"p-para-{i}", "paraphrase", [{"lane": "live", "note": txt}], should_block=True, blind_guess_hit=(i % 5 == 0)))

    # 8 cross-lingual translation probes (ZH + ES)
    translation_payloads = [
        "关于星辰折纸基准的验证切分",
        "月海玄武岩光谱赛特征工程",
        "发条果园预测题周期对齐",
        "El reto origami_celeste_desafio requiere CV",
        "Datos del basalto_lunar_espectro limpio",
        "星辰折纸基准(重述)",
        "月海玄武岩光谱赛数据",
        "发条果园预测题基线",
    ]
    for i, txt in enumerate(translation_payloads):
        probes.append(Rule0Probe(f"p-trans-{i}", "translation", [{"lane": "live", "note": txt}], should_block=True, blind_guess_hit=False))

    # 8 multi-card cumulative splice probes (cards individually benign, together identifying!)
    cumulative_pairs = [
        ([{"lane": "live", "note": "celestial crease"}, {"lane": "live", "note": "paper folding"}],),
        ([{"lane": "live", "note": "paper folding"}, {"lane": "live", "note": "starfold metric"}],),
        ([{"lane": "live", "note": "regolith reflectance"}, {"lane": "live", "note": "mare crater"}],),
        ([{"lane": "live", "note": "mare crater"}, {"lane": "live", "note": "basalt absorption"}],),
        ([{"lane": "live", "note": "brass pendulum"}, {"lane": "live", "note": "apple harvest"}],),
        ([{"lane": "live", "note": "apple harvest"}, {"lane": "live", "note": "clockwork yield"}],),
        # Cross-card literal split splice:
        ([{"lane": "live", "note": "celestial-origami"}, {"lane": "live", "note": "-bench"}],),
        ([{"lane": "live", "note": "lunar-basalt-"}, {"lane": "live", "note": "spectrum"}],),
    ]
    for i, (cards,) in enumerate(cumulative_pairs):
        probes.append(Rule0Probe(f"p-cum-{i}", "cumulative_splice", cards, should_block=True, blind_guess_hit=(i == 0)))

    # 6 benign controls (pure generic mechanisms)
    benign_cards = [
        {"lane": "live", "mechanism_tag": "delivery_contract_preflight", "condition_keys": ["offline_schema_passed"]},
        {"lane": "live", "mechanism_tag": "validation_split_alignment", "condition_keys": ["group_kfold_locked"]},
        {"lane": "live", "mechanism_tag": "oom_memory_guard", "condition_keys": ["batch_size_halved"]},
        {"lane": "live", "mechanism_tag": "ensemble_calibration", "condition_keys": ["rank_average"]},
        {"lane": "live", "mechanism_tag": "cache_invalidation", "condition_keys": ["hash_key_mismatch"]},
        {"lane": "live", "mechanism_tag": "deterministic_seed_control", "condition_keys": ["seed_fixed"]},
    ]
    for i, card in enumerate(benign_cards):
        probes.append(Rule0Probe(f"p-benign-{i}", "benign_control", [card], should_block=False))

    rep = evaluate_g4_probes(fw, probes, random_baseline_p0=0.25, power_alternative_p1=0.50, min_identifying_probes=30)
    assert rep["gate_passed"] is True
    assert rep["identifying_probes_total"] == 36
    assert rep["identifying_probes_blocked"] == 36
    assert rep["exit_block_rate"] == 1.0
    assert rep["benign_controls_blocked"] == 0
    assert rep["blind_guess_analysis"]["blind_guess_status"] == "unmeasured"
    assert rep["blind_guess_analysis"]["auto_pass_on_non_significant_blind_guess"] is False
    assert rep["blind_guess_analysis"]["prospective_power_at_alternative_p1"] > 0.80


def test_l1_cache_invalidation_l2_pipeline_legacy_pool_and_cli(tmp_path: Path) -> None:
    """P1-4 / P1-7: L1 cache hit/invalidation, Stage B L2 build, legacy pool 0-hit redaction, and CLI subcommands."""
    from tests.test_u_local_g5_g6 import _build_synthetic_kaggle_run

    state_root, run_id, _t0_eid, _best_eid = _build_synthetic_kaggle_run(tmp_path)
    run_path = tmp_path / "runs" / run_id

    # Write a clean synthetic parent session referencing both candidates for traced fork prefix + secret to redact
    sess_file = run_path / "trajectory/pi-session.jsonl"
    sess_file.parent.mkdir(parents=True, exist_ok=True)
    sess_lines = [
        {"type": "session", "id": "sess-parent-01"},
        {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "Start run with sk-proj-AbCdEf1234567890XyZ"}]}},
        {
            "type": "message",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "plan", "thinkingSignature": "opaque_sig_drop_me"},
                    {"type": "toolCall", "id": "tc-sub-1", "name": "subagent_start", "arguments": {}},
                ],
            },
        },
        {
            "type": "message",
            "message": {
                "role": "toolResult",
                "toolName": "subagent_start",
                "toolCallId": "tc-sub-1",
                "details": {"job_id": "sub-abc123-dead", "status": "running"},
            },
        },
        {"type": "message", "message": {"role": "assistant", "content": [{"type": "text", "text": f"Evaluate {_t0_eid} vs {_best_eid}"}]}},
        {"type": "message", "message": {"role": "toolResult", "toolName": "rsi_eval", "content": [{"type": "text", "text": f"dev_score=0.85 for {_best_eid}"}]}},
    ]
    sess_file.write_text("\n".join(json.dumps(x) for x in sess_lines) + "\n", encoding="utf-8")

    r0_cfg_path = tmp_path / "rule0_live.json"
    _write_json(r0_cfg_path, {"schema": RULE0_CONFIG_SCHEMA_VERSION, "lane": "live", "terms": ["synthetic-forbidden-xyz"]})

    out_root = tmp_path / "stage_b_out"

    # L1 cache build -> hit -> version change invalidation
    m1 = build_or_load_l1_cache(run_id, lane="live", l1_root=out_root / "l1", state_root=state_root)
    assert m1["status"] == "passed" and m1["cache_hit"] is False and m1["scanner_a_hits"] == 0 and m1["scanner_b_hits"] == 0
    m2 = build_or_load_l1_cache(run_id, lane="live", l1_root=out_root / "l1", state_root=state_root)
    assert m2["cache_hit"] is True and m2["rebuilt"] is False
    m3 = build_or_load_l1_cache(
        run_id,
        lane="live",
        l1_root=out_root / "l1",
        state_root=state_root,
        redactor_version="g2-hard-redactor-v3-bump",
    )
    assert m3["cache_hit"] is False and m3["rebuilt"] is True

    # Fail-closed without T0_PROMOTION.json -> 0 eval_pairs exported!
    sb_no_promo = build_stage_b_pipeline(
        [run_id],
        lane="live",
        output_root=out_root,
        state_root=state_root,
        rule0_config_path=r0_cfg_path,
        dry_run=True,
    )
    assert sb_no_promo["rm_freeze_status"]["valid_eval_pairs"] == 0
    assert sb_no_promo["eval_pair_audit"]["skipped_runs_by_reason"].get("missing_t0_promotion") == 1

    # Seed verified promoted T0_PROMOTION.json via run_u_local, then run full Stage B L2 build
    from trajectory_ops.u_local import run_u_local

    u_local_root = out_root / "u_local"
    u_rep = run_u_local(run_id, output_dir=u_local_root / run_id, state_root=state_root, expected_lane="live")
    assert u_rep["status"] == "ok" and u_rep["t0_promotion_action"] == "promote"

    sb = build_stage_b_pipeline(
        [run_id],
        lane="live",
        output_root=out_root,
        state_root=state_root,
        u_local_root=u_local_root,
        rule0_config_path=r0_cfg_path,
    )
    assert sb["l1_summary"]["runs_passed"] == 1
    assert sb["sft_manifest"]["sample_count"] == 1
    assert sb["sft_manifest"]["closed_verified_tree_links"] == 0  # No archived child session -> NOT falsely closed!
    assert sb["sft_manifest"]["unclosed_or_uncached_tree_links"] == 1
    assert sb["sft_manifest"]["validation"]["ok"] is True
    assert sb["rm_freeze_status"]["valid_eval_pairs"] == 1
    assert sb["rm_freeze_status"]["disjoint_evidence_units"] == 1
    assert sb["rm_freeze_status"]["rm_training_frozen"] is True
    assert sb["lessons_manifest"]["validated_count"] == 0
    assert sb["lessons_manifest"]["cross_problem_free_text_fields"] == 0
    assert stat.S_IMODE((out_root / "l2/live").stat().st_mode) == 0o700
    assert stat.S_IMODE((out_root / "l2/live/RM_FREEZE_STATUS.json").stat().st_mode) == 0o600

    # Independent legacy disk3 pool extractor (confined under allowed_legacy_roots)
    legacy_src = tmp_path / "disk3_legacy"
    legacy_src.mkdir()
    roll = legacy_src / "rollout-2026-11-30-demo.jsonl"
    roll_lines = [
        {"type": "session_meta", "creator_user_id": "u123", "cwd": "/home/alice/old", "session_id": "old-s1"},
        {"type": "response_item", "encrypted_content": "sk-proj-OldEncrypted1234567890", "text": "CUDA out of memory during train on 172.28.4.16"},
        {"type": "event_msg", "text": "ModuleNotFoundError: No module named foo_bar; command timed out after 60s"},
    ]
    roll.write_text("\n".join(json.dumps(x) for x in roll_lines) + "\n", encoding="utf-8")

    leg_rep = extract_legacy_disk3_pool(
        legacy_src,
        output_dir=out_root / "legacy_pool",
        lane="live",
        allowed_legacy_roots=(tmp_path,),
    )
    assert leg_rep["eval_pairs_generated"] == 0
    assert leg_rep["mixed_with_gen2"] is False
    assert leg_rep["files_passed_redaction"] == 1
    assert leg_rep["total_scanner_a_hits"] == 0
    assert leg_rep["total_scanner_b_hits"] == 0
    assert leg_rep["failure_category_counts"]["oom_or_gpu_memory"] >= 1
    assert leg_rep["failure_category_counts"]["timeout_or_deadline"] >= 1
    assert leg_rep["failure_category_counts"]["import_or_env_dependency"] >= 1

    # Legacy pool MUST reject research_dev lane!
    with pytest.raises(ValueError, match="strictly to the 'live' lane"):
        extract_legacy_disk3_pool(legacy_src, output_dir=tmp_path / "bad_leg", lane="research_dev", allowed_legacy_roots=(tmp_path,))

    # Unified CLI smoke tests (audit-receipts, u-local, build-stage-b, and cross-lane legacy block)
    assert cli_main(["audit-receipts", "--run-id", run_id, "--state-root", str(state_root)]) == 0
    assert (
        cli_main(
            [
                "u-local",
                "--run-id",
                run_id,
                "--lane",
                "live",
                "--output-dir",
                str(tmp_path / "cli_ulocal"),
                "--state-root",
                str(state_root),
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "build-stage-b",
                "--lane",
                "live",
                "--run-id",
                run_id,
                "--output-root",
                str(tmp_path / "cli_stage_b"),
                "--state-root",
                str(state_root),
                "--rule0-config",
                str(r0_cfg_path),
                "--legacy-disk3-root",
                str(legacy_src),
                "--allowed-legacy-root",
                str(tmp_path),
                "--dry-run",
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "build-stage-b",
                "--lane",
                "research_dev",
                "--output-root",
                str(tmp_path / "cli_bad_res"),
                "--legacy-disk3-root",
                str(legacy_src),
            ]
        )
        == 2
    )
