"""Comprehensive v2 real-path contract and parity tests for Item #426 (G2: rsi-system-agent).

Covers v2 Section 3 items ①②③④⑥⑨, ops-layer versioned contract export/check,
runtime --preflight-only capability receipt, and pure gen2_thin wheel Rule 0 verification.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations"), str(REPO / "integrations/kaggle_delivery")]

from integrations.gen2_ops.board_contract import (
    CAPABILITIES,
    CONTRACT_SCHEMA,
    CONTRACT_VERSION,
    DEFAULT_CONTRACT_PATH,
    TASK_TIMEOUT_COMPAT_TABLE,
    build_board_contract,
    check_board_contract,
    resolve_ops_task_timeouts,
)
from integrations.gen2_thin import __version__ as GEN2_THIN_VERSION
from integrations.gen2_thin.board import publish_board
from integrations.gen2_thin.board_adapter import (
    ACTIVE_PHASES,
    _effective_status,
    classify_lifecycle,
    evaluate_final_selection_status,
    parse_gen2_run,
)
from integrations.gen2_thin.profile import (
    SCHEMA_VERSION,
    TASK_TIMEOUT_TABLE,
    compute_purity_tag,
    parse_profile,
    resolve_task_timeouts,
)
from integrations.gen2_thin.progress import ProgressTracker
from integrations.gen2_thin.quota_routing import (
    PhanthyQuotaCache,
    _parse_phanthy_quota_payload,
    allowed_route_modes,
    canonical_model_id,
    default_reserve_for_window,
    reject_agy_identifier,
    resolve_route_legs,
)
from integrations.gen2_thin.service import Host
from scripts import gen2_run, gen2_watch_alert


def _write_json(path: Path, doc: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _make_profile(comp: str = "rogii-2-wellbore-curve-tracing", line: str = "kaggle-live", **overrides) -> dict:
    doc = {
        "schema_version": SCHEMA_VERSION,
        "line": line,
        "target": {
            "competition_or_board": comp,
            "contract_path": "/tmp/fake/kaggle_contract.json" if line == "kaggle-live" else None,
            "platform_config_path": "/tmp/fake/platform_config.json" if line == "kaggle-live" else None,
            "rules_path": "/tmp/fake/rules.md" if line == "kaggle-live" else None,
        },
        "startpoint": {
            "mode": "greenfield",
            "startpoint_id": "clean-seed",
            "startpoint_path": None,
            "startpoint_kind": "clean_skeleton",
            "resume_run_dir": None,
            "tree_enabled": False,
            "tree_path": None,
            "tree_writeback_enabled": False,
            "dev_brief_next_path": None,
            "isolate_cache": True,
        },
        "resources": {
            "worker": "gpu16",
            "gpu_enabled": line == "kaggle-live",
            "gpus": 1,
            "gpu_indices": None,
            "min_free_gib": 16.0,
            "cpus": 8,
            "memory_gib": 32,
            "shm_gib": 8,
            "pids": 512,
            "image_profile": "full",
            "frozen_snapshot": False,
        },
        "timing_budget": {
            "seconds": 3600,
            "seal_buffer": 600,
            "early_finish": "allow",
        },
        "model_routing": {
            "auth_mode": "subscription",
            "model": "gpt-6.2-astra",
            "thinking": "high",
            "subagent_enabled": False,
        },
        "network_research": {
            "l1_search": {"enabled": False},
            "l2_egress": {"enabled": False, "allowed_domains": [], "blocked_domains": []},
            "l3_dr": {"enabled": False},
        },
        "submission": {
            "enabled": False,
            "accounts": [],
            "allow_main_account_explicit_ack": False,
        },
        "post_run": {
            "auto_u_local": True,
            "update_tree_if_uncontested": False,
            "notify_on_complete": False,
        },
    }
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(doc.get(k), dict):
            doc[k] = {**doc[k], **v}
        else:
            doc[k] = v
    return doc


# ==============================================================================
# Item ①: Lifecycle, phase, GPU lease, heartbeat staleness & unsealed exit
# ==============================================================================

def test_item1_lifecycle_all_phases_host_progress_and_adapter(tmp_path):
    now = 1_800_000_000.0
    expected_map = {
        "init": ("running", "active"),
        "starting": ("running", "active"),
        "research": ("running", "active"),
        "waiting_for_help": ("running", "active"),
        "waiting_for_quota": ("running", "active"),
        "waiting_for_platform": ("running", "active"),
        "platform_followup": ("running", "active"),
        "sealed": ("completed", "sealed"),
        "fault": ("crashed", "fault"),
    }
    for phase, (exp_eff, exp_lc) in expected_map.items():
        assert _effective_status(phase, None) == exp_eff
        lc = classify_lifecycle(phase)
        assert lc["effective_status"] == exp_eff
        assert lc["lifecycle_state"] == exp_lc

    assert _effective_status("sealed", "some_err") == "completed_with_error"
    assert set(ACTIVE_PHASES) == {
        "init", "starting", "research",
        "waiting_for_help", "waiting_for_quota", "waiting_for_platform",
        "platform_followup",
    }

    # Real Host -> BOARD_SUMMARY.json & ProgressTracker -> LIVE_STATUS.json -> parse_gen2_run
    run_dir = tmp_path / "run-lc"
    priv_dir = tmp_path / "priv-lc"
    run_dir.mkdir()
    priv_dir.mkdir()
    evals = SimpleNamespace(rows=lambda: [], stats=lambda: {})
    submit = SimpleNamespace(
        status=lambda: {"jobs": [], "circuit_breaker": {"open": False}},
        public_results=lambda: {},
        bridge=None,
    )
    host = Host(
        run_dir, priv_dir, evals, submit, None,
        deadline=now + 1800, direction=1, live=False, clock=lambda: now, started_at=now - 60,
    )
    tracker = ProgressTracker(run_dir, priv_dir, started_at=now - 60, direction=1)

    # Active platform_followup with stopped box: active, NOT holding GPU lease
    host.phase = "platform_followup"
    host.box_stopped = True
    host.lease = None
    st_followup = host.status()
    assert st_followup["lifecycle_state"] == "active"
    assert st_followup["effective_status"] == "running"
    assert st_followup["box_stopped"] is True
    assert st_followup["holds_gpu_lease"] is False
    publish_board(run_dir / "BOARD_SUMMARY.json", st_followup)
    tracker.poll(st_followup, eval_rows=[], now=now)
    parsed_followup = parse_gen2_run(run_dir, private_dir=priv_dir, now=now + 10)
    assert parsed_followup["effective_status"] == "running"
    assert parsed_followup["lifecycle_state"] == "active"
    assert parsed_followup["box_stopped"] is True
    assert parsed_followup["holds_gpu_lease"] is False

    # 400s stale heartbeat while in research -> warning only, still running
    host.phase = "research"
    host.box_stopped = False
    host.lease = {"host": "gpu16", "gpu_index": 0, "container_name": "box-1"}
    st_research = host.status()
    publish_board(run_dir / "BOARD_SUMMARY.json", st_research)
    tracker.poll(st_research, eval_rows=[], now=now)
    parsed_stale = parse_gen2_run(run_dir, private_dir=priv_dir, now=now + 400.0)
    assert parsed_stale["effective_status"] == "running"
    assert parsed_stale["lifecycle_state"] == "active"
    assert parsed_stale["heartbeat_stale"] is True
    assert parsed_stale["telemetry_freshness"] == "stale"
    assert parsed_stale["holds_gpu_lease"] is True

    # waiting_for_platform + writer_exited_at (unsealed exit) + unverified container removal (box_stopped=False)
    # -> crashed, yet GPU lease MUST NOT be erased!
    run_crash = tmp_path / "run-crash"
    priv_crash = tmp_path / "priv-crash"
    run_crash.mkdir()
    priv_crash.mkdir()
    lease_doc = {"host": "gpu16", "gpu_index": 2, "container_name": "box-stuck"}
    _write_json(priv_crash / "RUN.json", {
        "run_id": "run-crash",
        "phase": "waiting_for_platform",
        "box_stopped": False,
        "lease": lease_doc,
        "writer_exited_at": now - 5.0,
    })
    _write_json(run_crash / "LIVE_STATUS.json", {
        "run_id": "run-crash",
        "phase": "waiting_for_platform",
        "updated_at": now - 10.0,
    })
    parsed_crash = parse_gen2_run(run_crash, private_dir=priv_crash, now=now)
    assert parsed_crash["phase"] == "exited"
    assert parsed_crash["effective_status"] == "crashed"
    assert parsed_crash["lifecycle_state"] == "crashed"
    assert parsed_crash["last_error"] == "writer exited without sealing"
    assert parsed_crash["box_stopped"] is False
    assert parsed_crash["holds_gpu_lease"] is True
    assert parsed_crash["gpu_lease"] == lease_doc

    # Stale LIVE=research + sealed BOARD/RUN with writer_exited_at -> sealed/completed (NOT crashed)
    r_seal = tmp_path / "run-sealed-stale-live"
    p_seal = tmp_path / "priv-sealed-stale-live"
    r_seal.mkdir()
    p_seal.mkdir()
    _write_json(r_seal / "LIVE_STATUS.json", {"run_id": "run-sealed-stale-live", "phase": "research", "updated_at": now - 600})
    _write_json(r_seal / "BOARD_SUMMARY.json", {"run_id": "run-sealed-stale-live", "phase": "sealed", "heartbeat": now})
    _write_json(p_seal / "RUN.json", {"run_id": "run-sealed-stale-live", "phase": "sealed", "box_stopped": True, "writer_exited_at": now + 5})
    parsed_s = parse_gen2_run(r_seal, private_dir=p_seal, now=now + 10)
    assert (parsed_s["phase"], parsed_s["effective_status"], parsed_s["lifecycle_state"], parsed_s["holds_gpu_lease"]) == (
        "sealed", "completed", "sealed", False
    )
    (r_seal / "BOARD_SUMMARY.json").unlink()
    parsed_s2 = parse_gen2_run(r_seal, private_dir=p_seal, now=now + 10)
    assert (parsed_s2["phase"], parsed_s2["effective_status"]) == ("sealed", "completed")

    # Fault with unverified container removal (box_stopped=False) keeps gpu_lease & holds_gpu_lease=True
    r_flt = tmp_path / "run-fault-lease"
    p_flt = tmp_path / "priv-fault-lease"
    r_flt.mkdir()
    p_flt.mkdir()
    flt_lease = {"host": "gpu16", "gpu_index": 3, "container_name": "box-unverified"}
    _write_json(r_flt / "BOARD_SUMMARY.json", {
        "run_id": "run-fault-lease", "phase": "fault", "heartbeat": now, "box_stopped": False, "last_error": "docker_remove_unverified",
    })
    _write_json(p_flt / "RUN.json", {
        "run_id": "run-fault-lease", "phase": "fault", "box_stopped": False, "lease": flt_lease, "writer_exited_at": now + 1,
    })
    parsed_f = parse_gen2_run(r_flt, private_dir=p_flt, now=now + 10)
    assert (parsed_f["effective_status"], parsed_f["box_stopped"], parsed_f["holds_gpu_lease"], parsed_f["gpu_lease"]) == (
        "crashed", False, True, flt_lease
    )


# ==============================================================================
# Item ②: Quota parsing, empty buckets, 0, extra bucket, window conflict, aliases, custom & AGY
# ==============================================================================

def test_item2_quota_parsing_conflicts_and_auth_fail_closed():
    now = 1_800_000_000.0

    # 1. Empty payload {} -> available=None (unknown), auth rejects
    snap_empty = _parse_phanthy_quota_payload({}, fetched_at=now)
    assert snap_empty["available"] is None
    assert snap_empty["quota_state"] == "unknown"
    assert snap_empty["total_remaining_credits"] is None
    qc_empty = PhanthyQuotaCache(probe_fn=lambda: {}, clock=lambda: now)
    ok, reason, _ = qc_empty.should_use_personal(reserve_credits=None, reserve_explicit=False)
    assert ok is False and "personal_quota_unavailable" in (reason or "")

    # 2. Empty 3rd bucket only -> available=None (never misreported as valid 0!)
    snap_empty_bucket = _parse_phanthy_quota_payload({"environment_quotas": {"api_extra": {}}}, fetched_at=now)
    assert snap_empty_bucket["available"] is None
    assert snap_empty_bucket["quota_state"] == "unknown"
    assert snap_empty_bucket["total_remaining_credits"] is None
    qc_empty_b = PhanthyQuotaCache(probe_fn=lambda: {"environment_quotas": {"api_extra": {}}}, clock=lambda: now)
    ok_b, _, _ = qc_empty_b.should_use_personal(reserve_credits=None, reserve_explicit=False)
    assert ok_b is False

    # 3. Valid zero -> available=True, rem=0
    snap_zero = _parse_phanthy_quota_payload({"remaining_credits": 0, "total_credits": 1000}, fetched_at=now)
    assert snap_zero["available"] is True
    assert snap_zero["quota_state"] == "ok"
    assert snap_zero["total_remaining_credits"] == 0
    assert snap_zero["utilization_pct"] == 100.0
    qc_zero = PhanthyQuotaCache(probe_fn=lambda: {"remaining_credits": 0, "total_credits": 1000}, clock=lambda: now)
    ok_z, reason_z, _ = qc_zero.should_use_personal(reserve_credits=None, reserve_explicit=False)
    assert ok_z is False and reason_z == "quota_below_reserve"

    # 4. Top-level remaining_credits=7 -> 7
    snap_top7 = _parse_phanthy_quota_payload({"remaining_credits": 7}, fetched_at=now)
    assert snap_top7["available"] is True and snap_top7["total_remaining_credits"] == 7

    # 5. Extra 3rd bucket -> sum all valid buckets, never double-count top-level
    snap_3rd = _parse_phanthy_quota_payload({
        "environment_quotas": {
            "cloud_desktop": {"remaining_credits": 10000, "total_credits": 20000},
            "api_extra": {"remaining_credits": 30000, "total_credits": 50000},
        },
        "remaining_credits": 99999,
        "total_remaining_credits": 88888,
    }, fetched_at=now)
    assert snap_3rd["available"] is True
    assert snap_3rd["total_remaining_credits"] == 40000
    assert snap_3rd["pools"] == {"cloud_desktop": 10000, "api_extra": 30000}

    # 6. Window conflict (top daily vs bucket monthly) -> monthly wins, default reserve 150000
    conflict_payload = {
        "window_kind": "daily",
        "environment_quotas": {
            "cloud_desktop": {"window_kind": "monthly", "remaining_credits": 50000, "total_credits": 1050000}
        },
    }
    snap_conf = _parse_phanthy_quota_payload(conflict_payload, fetched_at=now)
    assert snap_conf["available"] is True
    assert snap_conf["window_kind"] == "monthly"
    assert snap_conf["total_remaining_credits"] == 50000
    assert default_reserve_for_window(snap_conf["window_kind"]) == 150_000
    assert default_reserve_for_window("daily") == 8_000
    assert default_reserve_for_window(None) == 8_000

    # Unspecified reserve uses monthly 150000 (blocks 50000); explicit legal reserve 20000 is preserved (allows 50000)!
    qc_conf = PhanthyQuotaCache(probe_fn=lambda: conflict_payload, clock=lambda: now)
    ok_def, reason_def, _ = qc_conf.should_use_personal(reserve_credits=None, reserve_explicit=False, route_key="r_def")
    assert ok_def is False and reason_def == "quota_below_reserve"
    ok_exp, reason_exp, _ = qc_conf.should_use_personal(reserve_credits=20000, reserve_explicit=True, route_key="r_exp")
    assert ok_exp is True and reason_exp is None

    # Top daily + valid remaining_credits 100000 + empty bucket declaring monthly -> monthly wins, empty bucket adds 0
    empty_monthly = {
        "window_kind": "daily",
        "remaining_credits": 100000,
        "environment_quotas": {"x": {"window_kind": "monthly"}},
    }
    snap_em = _parse_phanthy_quota_payload(empty_monthly, fetched_at=now)
    assert (snap_em["available"], snap_em["quota_state"], snap_em["window_kind"], snap_em["total_remaining_credits"], snap_em["pools"]) == (
        True, "ok", "monthly", 100000, {}
    )
    qc_em = PhanthyQuotaCache(probe_fn=lambda: empty_monthly, clock=lambda: now)
    assert qc_em.should_use_personal(reserve_credits=None, reserve_explicit=False, route_key="em_def")[:2] == (False, "quota_below_reserve")
    assert qc_em.should_use_personal(reserve_credits=50000, reserve_explicit=True, route_key="em_exp")[:2] == (True, None)
    # Empty monthly bucket without any top-level balance -> still unknown (never 0)
    snap_em_unk = _parse_phanthy_quota_payload({"window_kind": "daily", "environment_quotas": {"x": {"window_kind": "monthly"}}}, fetched_at=now)
    assert (snap_em_unk["available"], snap_em_unk["quota_state"], snap_em_unk["total_remaining_credits"], snap_em_unk["window_kind"]) == (
        None, "unknown", None, "monthly"
    )

    # 7. Probe failure -> available=False (error)
    def _boom():
        raise OSError("network down")

    qc_err = PhanthyQuotaCache(probe_fn=_boom, clock=lambda: now)
    snap_err = qc_err.get_quota()
    assert snap_err["available"] is False
    assert snap_err["quota_state"] == "error"

    # 8. Aliases, custom models, and AGY rejection
    assert canonical_model_id("pr-o-6.2-sol") == "gpt-6.2-sol"
    assert len(allowed_route_modes("director", "pr-o-6.2-sol")) == 5
    assert allowed_route_modes("director", "custom-local-model") == ("rsi_only", "personal_only")
    assert allowed_route_modes("subagent", "custom-local-model") == ("rsi_only", "personal_only")
    assert allowed_route_modes("visual_judge", "custom-local-model") == ("rsi_only", "personal_only")
    assert allowed_route_modes("alt_worker", "custom-local-model") == ()
    assert allowed_route_modes("subagent", "gpt-6.3-astra") == ()
    assert allowed_route_modes("director", "claude-opus-5-5") == ()
    for bad_agy in ("myagy-test", "agy-pro", "foo_agy", "agy/bar", "antigravity-v1"):
        with pytest.raises(ValueError, match="agy_forbidden_in_gen2"):
            reject_agy_identifier(bad_agy)
        with pytest.raises(ValueError, match="agy_forbidden_in_gen2"):
            resolve_route_legs("director", bad_agy, "personal_only")


# ==============================================================================
# Item ③: Full profile normalization purity_tag (greenfield, empty memory, warm, resume)
# ==============================================================================

def test_item3_purity_tag_after_memory_normalization():
    # Greenfield + clean_skeleton + isolate_cache=True + memory.sources=[materials] -> custom_hybrid + warning
    p_gf_mem = parse_profile(_make_profile(
        memory={"sources": [{"source_id": "run:r1", "parts": ["materials"]}]},
        memory_bindings=[{"source_id": "run:r1", "run_dir": "/tmp/r1"}],
    ))
    assert p_gf_mem["purity_tag"] == "custom_hybrid"
    assert p_gf_mem["startpoint"]["purity_tag"] == "custom_hybrid"
    assert any("memory_sources_attached" in w for w in p_gf_mem["warnings"])

    # Greenfield + empty memory sources -> greenfield_pure
    p_gf_empty = parse_profile(_make_profile(
        memory={"sources": []},
        memory_bindings=[],
    ))
    assert p_gf_empty["purity_tag"] == "greenfield_pure"
    assert p_gf_empty["startpoint"]["purity_tag"] == "greenfield_pure"
    assert not any("custom_hybrid" in w for w in p_gf_empty["warnings"])

    # Warm + clean_skeleton + tree_enabled=False + isolate_cache=True + memory.sources=[materials] -> warm_carryover (NOT stripped!)
    p_warm_mem = parse_profile(_make_profile(
        startpoint={
            "mode": "warm",
            "startpoint_id": "clean-seed",
            "startpoint_path": None,
            "startpoint_kind": "clean_skeleton",
            "tree_enabled": False,
            "tree_path": None,
            "dev_brief_next_path": None,
            "isolate_cache": True,
        },
        memory={"sources": [{"source_id": "run:r1", "parts": ["materials"]}]},
        memory_bindings=[{"source_id": "run:r1", "run_dir": "/tmp/r1"}],
    ))
    assert p_warm_mem["purity_tag"] == "warm_carryover"
    assert not any("warm_stripped_clean" in w for w in p_warm_mem["warnings"])

    # Warm + no sources + clean_skeleton + isolate_cache=True -> warm_stripped_clean
    p_warm_clean = parse_profile(_make_profile(
        startpoint={
            "mode": "warm",
            "startpoint_id": "clean-seed",
            "startpoint_path": None,
            "startpoint_kind": "clean_skeleton",
            "tree_enabled": False,
            "tree_path": None,
            "dev_brief_next_path": None,
            "isolate_cache": True,
        },
        memory={"sources": []},
        memory_bindings=[],
    ))
    assert p_warm_clean["purity_tag"] == "warm_stripped_clean"

    # Resume -> resume regardless of memory sources
    p_res = parse_profile(_make_profile(
        startpoint={"mode": "resume", "resume_run_dir": "/tmp/run-prev"},
        memory={"sources": [{"source_id": "run:r1", "parts": ["materials"]}]},
        memory_bindings=[{"source_id": "run:r1", "run_dir": "/tmp/r1"}],
    ))
    assert p_res["purity_tag"] == "resume"

    # Direct compute_purity_tag honors memory arg too
    tag, warns = compute_purity_tag(
        p_gf_mem["startpoint"],
        memory={"sources": [{"source_id": "run:r1", "parts": ["materials"]}]},
    )
    assert tag == "custom_hybrid" and warns


# ==============================================================================
# Item ④: Line & 9-task compat timeouts, per-field override, resume frozen & pure wheel Rule 0
# ==============================================================================

def test_item4_timeouts_all_nine_tasks_precedence_and_validation(tmp_path):
    cases = [
        ("rogii-2-wellbore-curve-tracing", "kaggle-live", 300, 120),
        ("rogii2", "kaggle-live", 300, 120),
        ("google-verifiable-quantum-circuit-compilation", "kaggle-live", 1200, 120),
        ("quantum", "kaggle-live", 1200, 120),
        ("enveda-casmi26-molecule-id-mass-spectra", "kaggle-live", 900, 300),
        ("enveda", "kaggle-live", 900, 300),
        ("name-that-llm", "kaggle-live", 900, 300),
        ("ntl", "kaggle-live", 900, 300),
        ("obstacle270", "darvin", 60, 30),
        ("action314", "darvin", 120, 60),
        ("vop294", "darvin", 120, 60),
        ("face255", "darvin", 120, 60),
        ("asr277", "darvin", 120, 60),
        ("unknown-kaggle-comp", "kaggle-live", 600, 240),
        ("unknown-darvin-board", "darvin", 60, 30),
    ]
    for slug, line, exp_score, exp_deliv in cases:
        res = resolve_ops_task_timeouts(slug, line)
        assert res == {"score_timeout": exp_score, "delivery_timeout": exp_deliv}, slug
        parsed = parse_profile(_make_profile(comp=slug, line=line), task_timeout_overrides=TASK_TIMEOUT_COMPAT_TABLE)
        assert parsed["timing_budget"]["score_timeout"] == exp_score
        assert parsed["timing_budget"]["delivery_timeout"] == exp_deliv

    # Per-field explicit override via real gen2_run.parse_and_validate_args
    prof_partial = _make_profile(
        comp="rogii2",
        timing_budget={"seconds": 3600, "seal_buffer": 600, "early_finish": "allow", "score_timeout": 450},
    )
    prof_path = _write_json(tmp_path / "p_partial.json", prof_partial)
    _, args_partial = gen2_run.parse_and_validate_args(["--profile", str(prof_path)])
    assert args_partial.score_timeout == 450
    assert args_partial.delivery_timeout == 120

    # Contract eval_timeouts overrides compat table per field, explicit still overrides contract
    contract_path = _write_json(tmp_path / "contract.json", {"eval_timeouts": {"score_timeout": 1500}})
    prof_contract = _make_profile(
        comp="rogii2",
        target={"contract_path": str(contract_path)},
    )
    prof_c_path = _write_json(tmp_path / "p_contract.json", prof_contract)
    _, args_c = gen2_run.parse_and_validate_args(["--profile", str(prof_c_path)])
    assert args_c.score_timeout == 1500
    assert args_c.delivery_timeout == 120

    # Pure gen2_thin layer has no built-in competition table (line defaults only unless task_overrides/ops registration supplied)
    assert TASK_TIMEOUT_TABLE == {}
    assert resolve_task_timeouts("rogii2", "kaggle-live", task_overrides={}) == {"score_timeout": 600, "delivery_timeout": 240}
    assert resolve_task_timeouts("action314", "darvin", task_overrides={}) == {"score_timeout": 60, "delivery_timeout": 30}
    assert resolve_task_timeouts(
        "rogii2", "kaggle-live", task_overrides={"rogii2": {"score_timeout": 300, "delivery_timeout": 120}}
    ) == {"score_timeout": 300, "delivery_timeout": 120}

    # Resume frozen priority: omitted fields inherit frozen LAUNCH_POLICY.json (top-level and nested timing_budget)
    state_root = tmp_path / "state"
    run_prev = tmp_path / "run-frozen-to"
    run_prev.mkdir()
    _write_json(state_root / "run-frozen-to" / "LAUNCH_POLICY.json", {
        "score_timeout": 777,
        "delivery_timeout": 222,
    })
    prof_res = _make_profile(
        comp="rogii2",
        state_root=str(state_root),
        startpoint={"mode": "resume", "resume_run_dir": str(run_prev)},
    )
    prof_res_path = _write_json(tmp_path / "p_res.json", prof_res)
    _, args_res = gen2_run.parse_and_validate_args(["--profile", str(prof_res_path)])
    assert args_res.score_timeout == 777
    assert args_res.delivery_timeout == 222

    run_prev_nested = tmp_path / "run-res-nested"
    run_prev_nested.mkdir()
    _write_json(state_root / "run-res-nested" / "LAUNCH_POLICY.json", {
        "timing_budget": {"score_timeout": 777, "delivery_timeout": 222},
    })
    prof_res_nested = _write_json(tmp_path / "prof_res_nested.json", _make_profile(
        comp="rogii2",
        state_root=str(state_root),
        startpoint={"mode": "resume", "resume_run_dir": str(run_prev_nested)},
    ))
    _, args_res_nested = gen2_run.parse_and_validate_args(["--profile", str(prof_res_nested)])
    assert args_res_nested.score_timeout == 777 and args_res_nested.delivery_timeout == 222

    # Strict validation: bool, float, str, 0, negative, out-of-range all rejected (never swallowed by `or`)
    for field, bad_vals in (
        ("score_timeout", [True, False, 0, -5, 1.5, "300", 14401]),
        ("delivery_timeout", [True, False, 0, -1, 2.5, "120", 3601]),
    ):
        for bad in bad_vals:
            with pytest.raises(ValueError):
                parse_profile(_make_profile(timing_budget={
                    "seconds": 3600, "seal_buffer": 600, "early_finish": "allow", field: bad,
                }))


# ==============================================================================
# Item ⑥: LIVE key-presence clearing vs post-seal reconciled BOARD receipt
# ==============================================================================

def test_item6_live_clearing_and_post_seal_board_receipt_precedence(tmp_path):
    now = 1_800_000_000.0

    # 1. LIVE explicitly clears dev_champion=None, eval_queue={}, tool_errors={}, budget=None;
    #    COST_SUMMARY.json truth is preserved; public_lb_pending & subscription_quota read from BOARD.
    run1 = tmp_path / "run-live-clear"
    run1.mkdir()
    _write_json(run1 / "BOARD_SUMMARY.json", {
        "schema": "gen2-thin-board-v1",
        "run_id": "run-live-clear",
        "phase": "research",
        "heartbeat": now - 10,
        "dev_champion": {"id": "stale_c1", "dev_score": 0.99},
        "public_lb_verified": {"candidate_id": "stale_c1", "score": 0.88, "ref": "old"},
        "public_lb_pending": {"c2": [{"ref": "p1"}]},
        "subscription_quota": {"remaining_pct": 85},
        "eval_queue": {"scored": 5, "running": 1},
        "tool_errors": {"search_timeout": 3},
        "budget": {"spent": 9.99},
    })
    _write_json(run1 / "LIVE_STATUS.json", {
        "schema": "gen2-live-status-v1",
        "run_id": "run-live-clear",
        "phase": "research",
        "updated_at": now,
        "dev_champion": None,
        "public_lb_verified": None,
        "eval_queue": {},
        "tool_errors": {},
        "budget": None,
    })
    _write_json(run1 / "COST_SUMMARY.json", {"usd_spent": 1.25, "upstream_mode": "gateway"})
    p1 = parse_gen2_run(run1, now=now)
    assert p1["best_local_score"] is None
    assert p1["dev_champion"] is None
    assert p1["best_public_score"] is None
    assert p1["public_lb_verified"] is None
    assert p1["eval_queue"] == {}
    assert p1["tool_errors"] == {}
    assert p1["budget"] is None
    assert p1["spent_usd"] == pytest.approx(1.25)
    assert p1["public_lb_pending"] == {"c2": [{"ref": "p1"}]}
    assert p1["subscription_quota"] == {"remaining_pct": 85}

    # 2. LIVE omits keys -> falls back to BOARD
    run2 = tmp_path / "run-live-missing"
    run2.mkdir()
    _write_json(run2 / "BOARD_SUMMARY.json", {
        "run_id": "run-live-missing",
        "phase": "research",
        "heartbeat": now - 5,
        "dev_champion": {"id": "c_ok", "dev_score": 0.81},
        "eval_queue": {"scored": 2},
        "tool_errors": {"e1": 1},
    })
    _write_json(run2 / "LIVE_STATUS.json", {
        "run_id": "run-live-missing",
        "phase": "research",
        "updated_at": now,
    })
    p2 = parse_gen2_run(run2, now=now)
    assert p2["best_local_score"] == pytest.approx(0.81)
    assert p2["eval_queue"] == {"scored": 2}
    assert p2["tool_errors"] == {"e1": 1}

    # 3. Post-seal late reconcile updates BOARD with verified public LB score -> visible over stale LIVE!
    run3 = tmp_path / "run-late-lb"
    run3.mkdir()
    _write_json(run3 / "LIVE_STATUS.json", {
        "run_id": "run-late-lb",
        "phase": "research",
        "updated_at": now - 600,
        "public_lb_verified": None,
    })
    _write_json(run3 / "BOARD_SUMMARY.json", {
        "run_id": "run-late-lb",
        "phase": "sealed",
        "heartbeat": now,
        "reconciled_at": now,
        "public_lb_verified": {"candidate_id": "c_late", "score": 0.935, "ref": "998877"},
    })
    p3 = parse_gen2_run(run3, now=now)
    assert p3["phase"] == "sealed"
    assert p3["effective_status"] == "completed"
    assert p3["best_public_score"] == pytest.approx(0.935)
    assert p3["public_lb_verified"]["ref"] == "998877"


# ==============================================================================
# Item ⑨: Final selection confirmation sources, conflict, legacy hint & missing deadline
# ==============================================================================

def test_item9_final_selection_sources_conflict_and_missing_deadline(tmp_path):
    now = 1_800_000_000.0
    iso = lambda dh: datetime.fromtimestamp(now + dh * 3600, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _setup_run(name: str, ph_doc: dict | None, rr_doc: dict | None, *, deadline: str | None = None):
        rdir = tmp_path / f"run-{name}"
        sroot = tmp_path / f"state-{name}"
        pdir = sroot / f"run-{name}"
        rdir.mkdir(parents=True)
        (pdir / "host").mkdir(parents=True)
        manifest = {"run_id": f"run-{name}", "line": "kaggle-live", "task": "kaggle", "competition": "rogii2"}
        if deadline is not None:
            manifest["competition_deadline_utc"] = deadline
        _write_json(rdir / "RUN_MANIFEST.json", manifest)
        _write_json(rdir / "LIVE_STATUS.json", {"run_id": f"run-{name}", "phase": "sealed", "updated_at": now})
        _write_json(pdir / "RUN.json", {"run_id": f"run-{name}", "run_path": str(rdir), "phase": "sealed"})
        if ph_doc is not None:
            _write_json(pdir / "host" / "PLATFORM_FINAL_CONFIRMATION.json", ph_doc)
        if rr_doc is not None:
            _write_json(rdir / "PLATFORM_FINAL_CONFIRMATION.json", rr_doc)
        return rdir, pdir, sroot

    # 1. Conflict: private/host unconfirmed overrides run_root confirmed=True; watch alert stays critical_6h (exit 20)
    r_conf, p_conf, sr_conf = _setup_run(
        "conflict",
        {"competition": "rogii2", "accounts": [{"account": "acct1", "confirmed_refs": [], "unconfirmed_seats": ["c1"], "status": "unconfirmed"}]},
        {"confirmed": True, "confirmed_submission_ids": ["sub-1"], "operator": "op"},
        deadline=iso(4),
    )
    fs_conf = evaluate_final_selection_status(r_conf, private_dir=p_conf, now=now)
    assert (fs_conf["confirmed"], fs_conf["confirmation_conflict"], fs_conf["status"]) == (False, True, "critical_6h")
    assert any("confirmation_conflict" in w for w in fs_conf["warnings"])
    alerts, code = gen2_watch_alert.evaluate_alerts(state_root=sr_conf, now=now)
    assert code == gen2_watch_alert.EXIT_ALERT
    assert any(a["code"] == "NEEDS_MANUAL_FINAL_SELECTION" and a["final_selection_status"] == "critical_6h" for a in alerts)

    # 2. Both confirmed conflicts (refs mismatch, swapped account, legacy ref mismatch) vs matching legacy confirmation
    for name, ph_doc, rr_doc, warn_sub in (
        (
            "diff-refs",
            {"accounts": [{"account": "a", "confirmed_refs": ["A"], "unconfirmed_seats": []}]},
            {"accounts": [{"account": "a", "confirmed_refs": ["B"], "unconfirmed_seats": []}]},
            "refs_mismatch",
        ),
        (
            "swap-acct",
            {"accounts": [{"account": "acct_a", "confirmed_refs": ["A"], "unconfirmed_seats": []}]},
            {"accounts": [{"account": "acct_b", "confirmed_refs": ["A"], "unconfirmed_seats": []}]},
            "accounts_mismatch",
        ),
        (
            "mismatch-legacy",
            {"accounts": [{"account": "acct_a", "confirmed_refs": ["A"], "unconfirmed_seats": []}]},
            {"confirmed": True, "confirmed_submission_ids": ["B"], "operator": "op"},
            "confirmation_conflict",
        ),
    ):
        rc, pc, src = _setup_run(name, ph_doc, rr_doc, deadline=iso(5))
        fsc = evaluate_final_selection_status(rc, private_dir=pc, now=now)
        assert (fsc["confirmed"], fsc["confirmation_conflict"], fsc["status"]) == (False, True, "critical_6h"), name
        assert any(warn_sub in w for w in fsc["warnings"]), name
        ac, cc = gen2_watch_alert.evaluate_alerts(state_root=src, now=now)
        assert cc == gen2_watch_alert.EXIT_ALERT and any(a["code"] == "NEEDS_MANUAL_FINAL_SELECTION" for a in ac), name

    r_match, p_match, sr_match = _setup_run(
        "match-legacy",
        {"accounts": [{"account": "acct_a", "confirmed_refs": ["A"], "unconfirmed_seats": []}]},
        {"confirmed": True, "confirmed_submission_ids": ["A"], "operator": "op"},
        deadline=iso(5),
    )
    fs_m = evaluate_final_selection_status(r_match, private_dir=p_match, now=now)
    assert (fs_m["confirmed"], fs_m["confirmation_conflict"], fs_m["status"], fs_m["confirmation_source"]) == (
        True, False, "confirmed", "private_host"
    )
    am, _ = gen2_watch_alert.evaluate_alerts(state_root=sr_match, now=now)
    assert not any(a["code"] == "NEEDS_MANUAL_FINAL_SELECTION" for a in am)
    # Missing expected account rejected when expected_accounts is specified
    fs_exp = evaluate_final_selection_status(r_match, private_dir=p_match, now=now, expected_accounts=("acct_a", "acct_b"))
    assert fs_exp["confirmed"] is False and fs_exp["status"] == "critical_6h"

    # 3. Incomplete/missing legacy run_root docs never confirm
    for bad_name, bad_doc in (
        ("no-refs", {"confirmed": True}),
        ("legacy-unconf", {"confirmed": True, "confirmed_submission_ids": ["A"], "unconfirmed_seats": ["c2"]}),
        ("acct-missing", {"accounts": [{"account": "a", "confirmed_refs": ["A"], "unconfirmed_seats": [], "missing": True}]}),
    ):
        rb, pb, _ = _setup_run(bad_name, None, bad_doc, deadline=iso(5))
        fsb = evaluate_final_selection_status(rb, private_dir=pb, now=now)
        assert fsb["confirmed"] is False and fsb["status"] == "critical_6h", bad_name

    # 4. Private root confirmation is hint-only; complete private/host accounts confirm cleanly
    r_leg = tmp_path / "run-legacy-root"
    p_leg = tmp_path / "priv-legacy-root"
    r_leg.mkdir()
    p_leg.mkdir()
    _write_json(p_leg / "PLATFORM_FINAL_CONFIRMATION.json", {"confirmed": True, "confirmed_submission_ids": ["sub-9"]})
    fs_leg = evaluate_final_selection_status(r_leg, deadline_utc=iso(12), private_dir=p_leg, now=now)
    assert (fs_leg["confirmed"], fs_leg["legacy_private_root_hint"], fs_leg["status"]) == (False, True, "urgent_24h")
    assert "legacy_private_root_confirmation_unverified" in fs_leg["warnings"]

    (p_leg / "host").mkdir()
    _write_json(p_leg / "host" / "PLATFORM_FINAL_CONFIRMATION.json", {
        "competition": "rogii2",
        "accounts": [{"account": "acct1", "confirmed_refs": ["ref-1", "ref-2"], "unconfirmed_seats": [], "status": "confirmed"}],
    })
    fs_ok = evaluate_final_selection_status(r_leg, deadline_utc=iso(12), private_dir=p_leg, now=now)
    assert (fs_ok["confirmed"], fs_ok["status"], fs_ok["confirmation_source"], fs_ok["confirmed_submission_ids"]) == (
        True, "confirmed", "private_host", ["ref-1", "ref-2"]
    )

    # 5. Missing deadline: Kaggle -> unknown; LIVE=not_applicable + BOARD=critical_6h preserves critical_6h & watch alerts; Darvin -> not_applicable
    r_kag, p_kag, sr_kag = _setup_run("nodl-crit", None, None, deadline=None)
    fs_unk = evaluate_final_selection_status(r_kag, deadline_utc=None, now=now)
    assert fs_unk["status"] == "unknown" and fs_unk["deadline_missing"] is True

    _write_json(r_kag / "LIVE_STATUS.json", {"run_id": "run-nodl-crit", "phase": "research", "final_selection_status": "not_applicable"})
    _write_json(r_kag / "BOARD_SUMMARY.json", {"run_id": "run-nodl-crit", "phase": "research", "final_selection_status": "critical_6h"})
    parsed_kag = parse_gen2_run(r_kag, private_dir=p_kag, now=now)
    assert parsed_kag["final_selection_status"] == "critical_6h"
    assert parsed_kag["final_selection"]["deadline_missing"] is True
    alerts_k, code_k = gen2_watch_alert.evaluate_alerts(state_root=sr_kag, now=now)
    assert code_k == gen2_watch_alert.EXIT_ALERT
    assert any(a["code"] == "NEEDS_MANUAL_FINAL_SELECTION" and a["final_selection_status"] == "critical_6h" for a in alerts_k)

    r_darv = tmp_path / "run-darvin"
    r_darv.mkdir()
    _write_json(r_darv / "RUN_MANIFEST.json", {"run_id": "run-darvin", "line": "darvin", "task": "darvin"})
    fs_darv = evaluate_final_selection_status(r_darv, deadline_utc=None, existing_status="urgent_24h", now=now)
    assert fs_darv["status"] == "not_applicable"


# ==============================================================================
# Static Contract Export Parity & Isolated CLI --preflight-only Capability Receipt
# ==============================================================================

def test_static_contract_export_and_cli_preflight_receipt(tmp_path):
    # 1. Tracked packaging/board_contract.v1.json matches live source field-by-field
    ok, diffs = check_board_contract(DEFAULT_CONTRACT_PATH)
    assert ok is True and diffs == []

    # 2. Regenerate via CLI into temp dir -> byte-identical & passes --check
    tmp_contract = tmp_path / "board_contract.v1.json"
    env = {
        **os.environ,
        "HOME": str(tmp_path / "home"),
        "PYTHONPATH": f"{REPO}:{REPO / 'integrations'}:{REPO / 'integrations/kaggle_delivery'}",
    }
    (tmp_path / "home").mkdir()
    p_out = subprocess.run(
        [sys.executable, "-m", "integrations.gen2_ops.board_contract", "--output", str(tmp_contract)],
        cwd=str(REPO), env=env, capture_output=True, text=True, timeout=30,
    )
    assert p_out.returncode == 0, p_out.stderr
    assert p_out.stderr == ""
    assert tmp_contract.read_text(encoding="utf-8") == DEFAULT_CONTRACT_PATH.read_text(encoding="utf-8")

    p_chk = subprocess.run(
        [sys.executable, "-m", "integrations.gen2_ops.board_contract", "--check", str(tmp_contract)],
        cwd=str(REPO), env=env, capture_output=True, text=True, timeout=30,
    )
    assert p_chk.returncode == 0, p_chk.stderr
    assert json.loads(p_chk.stdout)["ok"] is True

    doc = build_board_contract()
    assert doc["schema"] == CONTRACT_SCHEMA
    assert doc["contract_version"] == CONTRACT_VERSION
    assert doc["producer_version"] == GEN2_THIN_VERSION
    assert doc["capabilities"] == CAPABILITIES

    # 3. Isolated CLI --preflight-only returns version/capabilities & effective timeouts even on offline synthetic profile
    prof_path = _write_json(tmp_path / "pf_profile.json", _make_profile(comp="rogii2"))
    p_pf = subprocess.run(
        [sys.executable, str(REPO / "scripts/gen2_run.py"), "--profile", str(prof_path), "--preflight-only"],
        cwd=str(REPO), env=env, capture_output=True, text=True, timeout=30,
    )
    receipt = json.loads(p_pf.stdout)
    assert receipt["contract_schema"] == CONTRACT_SCHEMA
    assert receipt["contract_version"] == CONTRACT_VERSION
    assert receipt["producer_version"] == GEN2_THIN_VERSION
    assert receipt["capabilities"] == CAPABILITIES
    assert receipt["effective_timeouts"] == {"score_timeout": 300, "delivery_timeout": 120}
    assert receipt["purity_tag"] == "greenfield_pure"

    # 4. Early profile error --preflight-only also emits contract metadata and rejects bad timeout
    bad_prof_path = _write_json(tmp_path / "bad_pf.json", _make_profile(
        comp="rogii2",
        timing_budget={"seconds": 3600, "seal_buffer": 600, "early_finish": "allow", "score_timeout": 0},
    ))
    p_bad = subprocess.run(
        [sys.executable, str(REPO / "scripts/gen2_run.py"), "--profile", str(bad_prof_path), "--preflight-only"],
        cwd=str(REPO), env=env, capture_output=True, text=True, timeout=30,
    )
    assert p_bad.returncode == 1
    bad_receipt = json.loads(p_bad.stdout)
    assert bad_receipt["ok"] is False
    assert bad_receipt["contract_schema"] == CONTRACT_SCHEMA
    assert bad_receipt["capabilities"] == CAPABILITIES


# ==============================================================================
# Real-schema Kaggle contract eval_timeouts preflight & string-int rejection
# ==============================================================================

def test_preflight_real_schema_contract_eval_timeouts(tmp_path):
    # Real-schema Kaggle contract containing BOTH eval_timeouts and KaggleBridge stage timeouts
    contract_doc = {
        "competition": "rogii-2-wellbore-curve-tracing",
        "type": "csv",
        "metric": "mae",
        "direction": "minimize",
        "validation_root": str(tmp_path / "val"),
        "fixed_split": "split.json",
        "scorer_entrypoint": "score.py",
        "t0_mount": "t0",
        "t0_entry": "t0.py",
        "env_root": "/mnt/zt/local/env",
        "auth_mode": "subscription",
        "pi_api": "openai-responses",
        "research_deadline": "2026-12-30T00:00:00+00:00",
        "submission_deadline": "2026-12-31T00:00:00+00:00",
        "seal_buffer_sec": 600,
        "account_policy": {"accounts": {"zhitaoz": "main", "acct1": "test"}, "selected_account": "acct1"},
        "gpu": {"min_free_gib": 16},
        "model": "gpt-6.2-astra",
        "model_budget": {"pricing": {"model": "gpt-6.2-astra"}},
        "round_id": "r1",
        "timeouts": {"score_wait": 120},
        "eval_timeouts": {"score_timeout": 1500},
    }
    contract_path = _write_json(tmp_path / "kaggle_contract.json", contract_doc)
    contract_path.chmod(0o600)
    rules_path = tmp_path / "rules.md"
    rules_path.write_text("# Rules\n", encoding="utf-8")
    rules_path.chmod(0o600)

    prof_path = _write_json(tmp_path / "prof_eval_to.json", _make_profile(
        comp="rogii-2-wellbore-curve-tracing",
        target={
            "contract_path": str(contract_path),
            "platform_config_path": None,
            "rules_path": str(rules_path),
        },
    ))
    env = {
        **os.environ,
        "HOME": str(tmp_path / "home"),
        "PYTHONPATH": f"{REPO}:{REPO / 'integrations'}:{REPO / 'integrations/kaggle_delivery'}",
    }
    (tmp_path / "home").mkdir()
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts/gen2_run.py"), "--profile", str(prof_path), "--preflight-only"],
        cwd=str(REPO), env=env, capture_output=True, text=True, timeout=30,
    )
    receipt = json.loads(proc.stdout)
    # KaggleTask accepted eval_timeouts (no TypeError) and effective_timeouts got 1500/120 (ignoring stage timeouts!)
    assert not any("kaggle_contract invalid" in e for e in receipt.get("errors") or ())
    assert receipt["effective_timeouts"] == {"score_timeout": 1500, "delivery_timeout": 120}
    assert receipt["contract_version"] == CONTRACT_VERSION

    # String-int timeout ("1500") rejected in contract eval_timeouts (BASE-P2-1 parity)
    bad_contract = _write_json(tmp_path / "bad_contract.json", {**contract_doc, "eval_timeouts": {"score_timeout": "1500"}})
    bad_c_prof = _write_json(tmp_path / "prof_bad_c.json", _make_profile(
        comp="rogii2",
        target={"contract_path": str(bad_contract), "platform_config_path": None, "rules_path": str(rules_path)},
    ))
    proc_bad_c = subprocess.run(
        [sys.executable, str(REPO / "scripts/gen2_run.py"), "--profile", str(bad_c_prof), "--preflight-only"],
        cwd=str(REPO), env=env, capture_output=True, text=True, timeout=30,
    )
    assert proc_bad_c.returncode == 1
    assert json.loads(proc_bad_c.stdout)["ok"] is False

