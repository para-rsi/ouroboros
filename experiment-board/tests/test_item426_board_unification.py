"""Item #426 v2 comprehensive layered tests for experiment-board (G3).

Covers:
- ① Lifecycle phases, waiting_for_platform, 400s stale heartbeat, platform_followup+box_stopped,
     crashed unconfirmed-container GPU lease preservation, unified Gen 2 discovery
- ② Quota 3-state (ok/unknown/error), multi-bucket sum, top-level fallback, monthly conflict,
     pr-o-6.2-sol alias, custom single-pool models (excluding alt_worker), myagy-test rejection
- ③ Purity single post-memory calculation & legacy Host greenfield_pure downgrade warning
- ④ 9-task timeouts (long & short aliases), per-field precedence, strict invalid rejection
- ⑤ Unified Kaggle competition activity aggregation (Gen1+Gen2 dedup, crashed != running,
     curated_groups, cache entrypoints, Darvin/research exclusion, aliases)
- ⑥ LIVE vs BOARD field semantics (null/empty clears, post-seal newer BOARD public_lb_verified)
- ⑧ Trusted selection direction (Kaggle contract x VALIDATION_LOCK, Darvin trusted sources,
     pinball/Santa -1, fail-closed best_selected -> manual in profile & summary)
- ⑨ Run-level final selection (private/host priority, conflict never cancels alert, legacy
     private root hint-only, missing deadline unknown + preserve urgent, non-applicable)
- Synonymous duplication cleanup (line-aware skills dir, Harvest is_active, Gen1 status naming)
- Static contract copy parity with G2 & Host preflight contract version checking
- U-Local v2 hooks, launch_cfg_digest parity with G1, 0600 gen lock, exit fact, old CLI compat,
  no-clear-on-failure preservation, consumer revocation verification
- Isolated HTTP API smoke test on ephemeral localhost port (zero production touches)
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Any, Dict

import pytest

from board.benchmarks import (
    BenchmarkStore,
    aggregate_kaggle_competition_activity,
    canonical_comp_slug,
    competition_alias_tokens,
    short_comp_slug,
)
from board.bench_ledger import LIVE_RUNNING_STATUSES
from board.cache import (
    BoardStateStore,
    GEN1_ACTIVE_OR_CRASHED_STATUSES,
    GEN1_LIVE_RUNNING_STATUSES,
)
from board.config import BoardConfig, resolve_default_skills_dir
from board.contract import (
    CONTRACT_FILE_PATH,
    check_host_preflight_contract,
    load_board_contract,
    verify_contract_parity,
)
from board.experiments import ExperimentIndex, _phase as exp_phase
from board.gen2 import (
    GEN2_ACTIVE_PHASES,
    _effective_status,
    classify_gen2_line,
    evaluate_gen2_final_selection,
    parse_gen2_run,
)
from board.grouping import ACTIVE_OR_CRASHED_STATUSES as GROUPING_ACTIVE_OR_CRASHED
from board.harvest import HarvestSubmitManager
from board.launcher.memory import normalize_trusted_direction, resolve_memory_plan
from board.launcher.schema import (
    _ACTIVE_PHASES as LAUNCHER_ACTIVE_PHASES,
    _CARRYOVER_MOUNT_TOKENS,
    _compute_purity_tag,
    _resolve_task_timeouts,
    _validate_timeout_value,
)
from board.lines import load_authoritative_gpu_leases
from board.mlebench import ACTIVE_OR_CRASHED_STATUSES as MLE_ACTIVE_OR_CRASHED
from board.quota import (
    PhanthyQuotaService,
    allowed_route_modes,
    canonical_model_id,
    default_reserve_for_window,
    export_pool_routing_catalog,
    reject_agy_identifier,
    resolve_route_legs,
)
from board.server import ExperimentBoardHTTPServer
from board.tree_handoff import (
    build_u_local_launch_context,
    compute_launch_cfg_digest,
    ensure_gen_lock_file,
    update_u_local_launch_status,
    verify_published_tree_next_candidate,
)
from tests.helpers import running_board_server, write_json as _wjson
from tests.test_launcher import _build_fixture_env


# ── ① Lifecycle & unified discovery ──────────────────────────────────────────


def test_item426_01_lifecycle_all_phases_heartbeat_followup_and_crash_lease(tmp_path: Path) -> None:
    # Active phase parity across gen2.py, launcher/schema.py, experiments.py
    expected_active = {
        "init", "starting", "research", "submission",
        "waiting_for_platform", "waiting_for_help", "waiting_for_quota", "platform_followup",
    }
    assert expected_active.issubset(GEN2_ACTIVE_PHASES)
    assert LAUNCHER_ACTIVE_PHASES == set(GEN2_ACTIVE_PHASES)

    t_now = 1800000000.0
    for phase in (
        "init", "starting", "research", "waiting_for_platform",
        "waiting_for_help", "waiting_for_quota", "platform_followup",
    ):
        assert _effective_status(phase, None) == "running"
        assert exp_phase({"phase": phase, "heartbeat": t_now - 400.0}, {}) == "running"

    assert _effective_status("sealed", None) == "completed"
    assert _effective_status("sealed", "err") == "completed_with_error"
    assert _effective_status("fault", None) == "crashed"
    assert exp_phase({"phase": "sealed"}, {"phase": "sealed"}) == "completed"
    assert exp_phase({"phase": "fault"}, {"phase": "fault"}) == "failed"

    # waiting_for_platform active + 400s stale heartbeat -> still running + heartbeat_stale=True
    r_wait = tmp_path / "run-wait"
    p_wait = tmp_path / "state" / "run-wait"
    _wjson(r_wait / "LIVE_STATUS.json", {
        "schema": "gen2-thin-live-v1", "run_id": "run-wait", "phase": "waiting_for_platform",
        "updated_at": t_now - 400.0,
    })
    _wjson(p_wait / "RUN.json", {
        "run_id": "run-wait", "run_path": str(r_wait), "phase": "starting",
        "box_stopped": False, "writer_exited_at": None,
        "lease": {"host": "gpu52", "gpu_index": 2, "lease_until": t_now + 3600.0, "active": True},
    })
    parsed_wait = parse_gen2_run(r_wait, private_dir=p_wait, now=t_now)
    assert parsed_wait["effective_status"] == "running"
    assert parsed_wait["lifecycle_state"] == "active"
    assert parsed_wait["heartbeat_stale"] is True
    assert parsed_wait["holds_gpu_lease"] is True
    assert parsed_wait["gpu_lease"]["gpu_index"] == 2

    # waiting_for_platform + writer_exited_at + unconfirmed container removal -> crashed BUT gpu_lease preserved!
    _wjson(p_wait / "RUN.json", {
        "run_id": "run-wait", "run_path": str(r_wait), "phase": "starting",
        "box_stopped": False, "writer_exited_at": t_now - 5.0,
        "container_id": "cid-orphan",
        "lease": {"host": "gpu52", "gpu_index": 2, "lease_until": t_now + 3600.0, "active": True},
    })
    parsed_crash = parse_gen2_run(r_wait, private_dir=p_wait, now=t_now)
    assert parsed_crash["effective_status"] == "crashed"
    assert parsed_crash["phase"] == "exited"
    assert parsed_crash["gpu_lease"] is not None
    assert parsed_crash["container_id"] == "cid-orphan"
    assert parsed_crash["holds_gpu_lease"] is True

    # Confirmed box_stopped=True on crash -> clears gpu_lease & holds_gpu_lease=False
    _wjson(p_wait / "RUN.json", {
        "run_id": "run-wait", "run_path": str(r_wait), "phase": "starting",
        "box_stopped": True, "writer_exited_at": t_now - 5.0,
        "container_id": "cid-cleaned",
        "lease": {"host": "gpu52", "gpu_index": 2, "lease_until": t_now + 3600.0, "active": True},
    })
    parsed_clean = parse_gen2_run(r_wait, private_dir=p_wait, now=t_now)
    assert parsed_clean["effective_status"] == "crashed"
    assert parsed_clean["gpu_lease"] is None
    assert parsed_clean["container_id"] is None
    assert parsed_clean["holds_gpu_lease"] is False

    # platform_followup + box_stopped=True -> active (running), does NOT hold GPU lease!
    r_fu = tmp_path / "run-followup"
    p_fu = tmp_path / "state" / "run-followup"
    _wjson(r_fu / "BOARD_SUMMARY.json", {
        "schema": "gen2-thin-board-v1", "run_id": "run-followup", "phase": "platform_followup",
        "heartbeat": t_now - 20.0,
        "gpu_lease": {"host": "gpu52", "gpu_index": 3, "lease_until": t_now + 3600.0, "active": True},
    })
    _wjson(p_fu / "RUN.json", {
        "run_id": "run-followup", "run_path": str(r_fu), "phase": "platform_followup", "box_stopped": True,
    })
    parsed_fu = parse_gen2_run(r_fu, private_dir=p_fu, now=t_now)
    assert parsed_fu["effective_status"] == "running"
    assert parsed_fu["lifecycle_state"] == "active"
    assert parsed_fu["holds_gpu_lease"] is False
    assert exp_phase({"phase": "platform_followup"}, {"phase": "platform_followup", "box_stopped": True}) == "running"
    leases = load_authoritative_gpu_leases(None, gen2_runs=[parsed_fu], now=t_now)
    assert leases["active_count"] == 0

    # Unified discovery in board/experiments.py finds non-"gen2-" nested Gen 2 runs
    exp_root = tmp_path / "exp-root"
    nested_run = exp_root / "custom-group" / "ntl-custom-run-01"
    _wjson(nested_run / "RUN_MANIFEST.json", {
        "schema": "gen2-manifest-v1", "run_id": "ntl-custom-run-01",
        "competition": "name-that-llm", "task": "kaggle", "created_at": t_now - 100.0,
    })
    _wjson(nested_run / "LIVE_STATUS.json", {
        "schema": "gen2-thin-live-v1", "run_id": "ntl-custom-run-01",
        "phase": "waiting_for_platform", "updated_at": t_now - 10.0,
    })
    cfg = BoardConfig(
        roots=[str(exp_root)], gen2_roots=[str(exp_root)], gen2_state_dir=tmp_path / "state-empty",
        darvin_runs_dirs=[], launcher_jobs_path=None, bench_ledger_path=None,
        egguo_registry_path=None, gen1_archive_path=None,
    )
    idx = ExperimentIndex()
    code, body = idx.query(cfg, False, {"line": ["kaggle"]})
    assert code == 200
    found = [it for it in body["items"] if it["run_id"] == "ntl-custom-run-01"]
    assert len(found) == 1 and found[0]["status"] == "running"


# ── ② Quota & Routing ────────────────────────────────────────────────────────


def test_item426_02_quota_three_states_buckets_conflict_and_routing() -> None:
    def _snap(payload: Dict[str, Any]) -> Dict[str, Any]:
        return PhanthyQuotaService(probe_fn=lambda: payload, clock=lambda: 1800000000.0).get_snapshot()

    # Empty dict & empty third bucket -> unknown (available=None, NOT available=True/0)
    s_empty = _snap({})
    assert s_empty["available"] is None
    assert s_empty["quota_state"] == "unknown"
    assert s_empty["total_remaining_credits"] is None

    s_empty_bucket = _snap({"environment_quotas": {"api_extra": {}}})
    assert s_empty_bucket["available"] is None
    assert s_empty_bucket["quota_state"] == "unknown"

    # Valid zero -> available=True, remaining=0
    s_zero = _snap({"remaining_credits": 0, "total_credits": 1000})
    assert s_zero["available"] is True
    assert s_zero["quota_state"] == "ok"
    assert s_zero["total_remaining_credits"] == 0

    # Top-level remaining_credits=7
    s_top = _snap({"remaining_credits": 7})
    assert s_top["available"] is True
    assert s_top["total_remaining_credits"] == 7

    # Third bucket summed without double counting
    s_multi = _snap({
        "environment_quotas": {
            "cloud_desktop": {"remaining_credits": 10000, "total_credits": 20000},
            "api_extra": {"remaining_credits": 30000, "total_credits": 50000},
        }
    })
    assert s_multi["available"] is True
    assert s_multi["total_remaining_credits"] == 40000
    assert s_multi["total_credits"] == 70000

    # Conflict window_kind (top=daily vs bucket=monthly) -> monthly + 150000 default reserve
    s_conflict = _snap({
        "window_kind": "daily",
        "environment_quotas": {
            "cloud_desktop": {"window_kind": "monthly", "remaining_credits": 5, "total_credits": 10}
        },
    })
    assert s_conflict["available"] is True
    assert s_conflict["window_kind"] == "monthly"
    assert s_conflict["total_remaining_credits"] == 5
    assert s_conflict["default_reserve_credits"] == 150000
    assert default_reserve_for_window("daily") == 8000
    assert default_reserve_for_window(None) == 8000

    # Probe exception -> available=False, quota_state="error"
    s_err = PhanthyQuotaService(
        probe_fn=lambda: (_ for _ in ()).throw(OSError("down")),
        clock=lambda: 1800000000.0,
    ).get_snapshot()
    assert s_err["available"] is False
    assert s_err["quota_state"] == "error"

    # Aliases, custom single-pool models, and AGY guard
    assert canonical_model_id("pr-o-6.2-sol") == "gpt-6.2-sol"
    assert len(allowed_route_modes("director", "pr-o-6.2-sol")) == 5
    assert allowed_route_modes("director", "custom-local-model") == ("rsi_only", "personal_only")
    assert allowed_route_modes("subagent", "custom-local-model") == ("rsi_only", "personal_only")
    assert allowed_route_modes("visual_judge", "custom-local-model") == ("rsi_only", "personal_only")
    assert allowed_route_modes("alt_worker", "custom-local-model") == ()
    assert resolve_route_legs("director", "custom-local-model", "rsi_only") == [
        {"pool": "rsi_api", "upstream_model": "custom-local-model"}
    ]
    with pytest.raises(ValueError, match="agy_forbidden_in_gen2"):
        reject_agy_identifier("myagy-test", "test")
    with pytest.raises(ValueError, match="agy_forbidden_in_gen2"):
        allowed_route_modes("director", "myagy-test")
    cat = export_pool_routing_catalog(window_kind="monthly")
    assert cat["custom_single_pool_modes"]["alt_worker"] == []


# ── ③ Purity & ④ Timeouts ────────────────────────────────────────────────────


def test_item426_03_purity_and_legacy_host_downgrade_warning(tmp_path: Path) -> None:
    # Single purity calculation cases
    tag_gf_mem, w_gf = _compute_purity_tag(
        mode="greenfield", tree_enabled=False, tree_path=None, dev_brief_next_path=None,
        startpoint_id="clean:x", startpoint_kind="clean_skeleton", isolate_cache=True, has_memory_sources=True,
    )
    assert tag_gf_mem == "custom_hybrid" and w_gf

    tag_gf_pure, _ = _compute_purity_tag(
        mode="greenfield", tree_enabled=False, tree_path=None, dev_brief_next_path=None,
        startpoint_id="clean:x", startpoint_kind="clean_skeleton", isolate_cache=True, has_memory_sources=False,
    )
    assert tag_gf_pure == "greenfield_pure"

    tag_warm_mem, _ = _compute_purity_tag(
        mode="warm", tree_enabled=False, tree_path=None, dev_brief_next_path=None,
        startpoint_id="clean:x", startpoint_kind="clean_skeleton", isolate_cache=True, has_memory_sources=True,
    )
    assert tag_warm_mem == "warm_carryover"

    tag_res, _ = _compute_purity_tag(
        mode="resume", tree_enabled=True, tree_path="/tmp/x", dev_brief_next_path=None,
        startpoint_id="task:x", startpoint_kind="history_carryover", isolate_cache=False, has_memory_sources=True,
    )
    assert tag_res == "resume"

    # Preflight with old Host returning greenfield_pure despite memory.sources -> preserves host_purity_tag + downgrade warning
    fx = _build_fixture_env(tmp_path)
    mgr = fx["mgr"]
    # Enable v2 memory support on fake runner
    (mgr.kaggle_repo_dir / "scripts" / "gen2_run.py").write_text("# SUPPORTS_MEMORY_V2 --profile\n", encoding="utf-8")
    # Create a published run with materials
    r1 = mgr.kaggle_output_root / "gen2-ntl-mat-01"
    (r1 / "u-local" / "readonly_notes_bundle").mkdir(parents=True)
    (r1 / "u-local" / "readonly_notes_bundle" / "note.md").write_text("# note\n", encoding="utf-8")
    (r1 / "u-local" / "DEV_BRIEF_NEXT.md").write_text("# brief\n", encoding="utf-8")
    (r1 / "u-local" / "PUBLISH_META.json").write_text(
        json.dumps({"run_id": "gen2-ntl-mat-01", "competition": "name-that-llm", "line": "kaggle"}), encoding="utf-8"
    )
    pf_orig = mgr._run_host_preflight
    def _legacy_host_pf(**kwargs):
        res = pf_orig(**kwargs)
        res["purity_tag"] = "greenfield_pure"
        return res
    mgr._run_host_preflight = _legacy_host_pf  # type: ignore[method-assign]
    pf, err, code = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {
                "start_mode": "greenfield",
                "isolate_cache": True,
                "memory_sources": [{"source_id": "run:gen2-ntl-mat-01", "parts": ["materials"]}],
            },
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code == 200 and err is None and pf is not None
    assert pf["host_purity_tag"] == "greenfield_pure"
    assert pf["purity_tag"] == "greenfield_pure"
    assert pf["effective_purity_tag"] == "custom_hybrid"
    assert pf["purity_downgrade_warning"]
    assert any(c["id"] == "legacy_host_purity_downgrade" and c["status"] == "warn" for c in pf["checks"])


def test_item426_04_nine_task_timeouts_precedence_and_validation() -> None:
    expected = {
        ("rogii2", "kaggle"): (300, 120),
        ("rogii-2-wellbore-curve-tracing", "kaggle"): (300, 120),
        ("quantum", "kaggle"): (1200, 120),
        ("google-verifiable-quantum-circuit-compilation", "kaggle"): (1200, 120),
        ("enveda", "kaggle"): (900, 300),
        ("enveda-CASMI26-molecule-id-mass-spectra", "kaggle"): (900, 300),
        ("ntl", "kaggle"): (900, 300),
        ("name-that-llm", "kaggle"): (900, 300),
        ("obstacle270", "darvin"): (60, 30),
        ("action314", "darvin"): (120, 60),
        ("vop294", "darvin"): (120, 60),
        ("face255", "darvin"): (120, 60),
        ("asr277", "darvin"): (120, 60),
        ("unknown-kaggle-comp", "kaggle"): (600, 240),
        ("unknown-darvin-task", "darvin"): (60, 30),
    }
    for (slug, line), (st, dt) in expected.items():
        got = _resolve_task_timeouts(slug, line)
        assert (got["score_timeout"], got["delivery_timeout"]) == (st, dt), (slug, line, got)

    # Per-field precedence: frozen > explicit > task_defaults > compat > line
    got_pf = _resolve_task_timeouts(
        "rogii2", "kaggle",
        task_defaults={"score_timeout": 500},
        explicit_overrides={"delivery_timeout": 99},
    )
    assert got_pf == {"score_timeout": 500, "delivery_timeout": 99}

    got_frozen = _resolve_task_timeouts(
        "rogii2", "kaggle",
        frozen_timeouts={"score_timeout": 777},
        explicit_overrides={"score_timeout": 888, "delivery_timeout": 111},
    )
    assert got_frozen == {"score_timeout": 777, "delivery_timeout": 111}

    # Strict validation: reject bool, float, str, 0, negative, out-of-range (never swallowed by `or`)
    for bad in (True, False, 0, -5, 1.5, "100", None, 999999):
        with pytest.raises(ValueError):
            _validate_timeout_value("score_timeout", bad)
    with pytest.raises(ValueError):
        _resolve_task_timeouts("rogii2", "kaggle", explicit_overrides={"score_timeout": 0})
    with pytest.raises(ValueError):
        _resolve_task_timeouts("rogii2", "kaggle", explicit_overrides={"delivery_timeout": True})


# ── ⑤ Activity aggregation & Aliases ─────────────────────────────────────────


def test_item426_05_unified_kaggle_activity_dedup_crashed_and_curated(tmp_path: Path) -> None:
    t_now = 1800000000.0
    # Empty Gen 1 + 1 active Gen 2 + 1 Darvin Gen 2 (must be excluded) + 1 crashed-only comp
    gen2_runs = [
        {
            "run_id": "gen2-ntl-live-01", "line": "kaggle", "competition": "ntl",
            "effective_status": "running", "updated_at": t_now - 30.0,
        },
        {
            "run_id": "darvin-ppt322-01", "line": "darvin", "competition": "ppt322",
            "effective_status": "running", "updated_at": t_now - 10.0,
        },
        {
            "run_id": "gen2-enveda-crashed-01", "line": "kaggle", "competition": "enveda",
            "effective_status": "crashed", "updated_at": t_now - 20.0,
        },
    ]
    act = aggregate_kaggle_competition_activity([], gen2_runs)
    assert act["name-that-llm"]["total_runs"] == 1
    assert act["name-that-llm"]["running_count"] == 1
    assert act["name-that-llm"]["active_count"] == 1
    assert act["name-that-llm"]["crashed_count"] == 0
    assert act["name-that-llm"]["latest_activity_epoch"] == t_now - 30.0
    assert "ppt322" not in act

    env_slug = canonical_comp_slug("enveda")
    assert act[env_slug]["total_runs"] == 1
    assert act[env_slug]["running_count"] == 0
    assert act[env_slug]["active_count"] == 0
    assert act[env_slug]["crashed_count"] == 1

    # Cross-gen duplicate (same canonical slug + run_id): counted ONCE, fresher authoritative state wins!
    gen1_runs = [
        {
            "run_id": "gen2-ntl-live-01", "competition": "name-that-llm",
            "effective_status": "crashed", "last_activity_epoch": t_now - 500.0,
        }
    ]
    act_dup = aggregate_kaggle_competition_activity(gen1_runs, gen2_runs)
    assert act_dup["name-that-llm"]["total_runs"] == 1
    assert act_dup["name-that-llm"]["running_count"] == 1
    assert act_dup["name-that-llm"]["crashed_count"] == 0

    # BenchmarkStore does NOT fake my_public from Gen 2 activity, and passes activity to curated_groups
    store = BenchmarkStore(
        portfolio_dir=tmp_path / "pf", cache_path=tmp_path / "bm.json",
        history_path=None, enable_live_kaggle=False, clock=lambda: t_now,
    )
    bms, standings, _ = store.build_benchmarks([], {"running", "closeout", "crashed"}, gen2_runs=gen2_runs)
    ntl_bm = bms["name-that-llm"]
    assert ntl_bm["total_runs"] == 1
    assert ntl_bm["running_count"] == 1
    assert ntl_bm["active_count"] == 1
    assert ntl_bm["crashed_count"] == 0
    assert ntl_bm["my_public"] is None  # activity NEVER fakes public LB!

    # Curated groups receive Gen 2 activity for curated_only items too
    rogii_gen2 = [{
        "run_id": "gen2-rogii2-01", "line": "kaggle", "competition": "rogii2",
        "effective_status": "running", "updated_at": t_now - 15.0,
    }]
    bms2, _, _ = store.build_benchmarks([], {"running", "closeout", "crashed"}, gen2_runs=rogii_gen2)
    groups = store.build_curated_groups(bms2, [], now=t_now, gen2_runs=rogii_gen2)
    rogii_item = next(
        (it for g in groups for it in g["items"] if it["competition"] == "rogii-2-wellbore-curve-tracing"),
        None,
    )
    if rogii_item is not None:
        assert rogii_item["total_runs"] == 1
        assert rogii_item["running_count"] == 1
        assert rogii_item["active_count"] == 1

    assert canonical_comp_slug("ntl") == "name-that-llm"
    assert short_comp_slug("name-that-llm") == "ntl"
    assert "rogii2" in competition_alias_tokens("rogii-2-wellbore-curve-tracing")


# ── ⑥ LIVE vs BOARD & ⑨ Final Selection ─────────────────────────────────────


def test_item426_06_live_board_precedence_and_09_final_selection(tmp_path: Path) -> None:
    t_now = 1800000000.0
    rdir = tmp_path / "gen2-ntl-live06"
    pdir = tmp_path / "state" / "gen2-ntl-live06"
    _wjson(rdir / "RUN_MANIFEST.json", {"run_id": "gen2-ntl-live06", "competition": "name-that-llm", "task": "kaggle"})
    _wjson(rdir / "BOARD_SUMMARY.json", {
        "schema": "gen2-thin-board-v1", "run_id": "gen2-ntl-live06", "phase": "research",
        "heartbeat": t_now - 100.0,
        "dev_champion": {"id": "stale_c1", "dev_score": 0.99},
        "eval_queue": {"scored": 5, "running": 2},
        "tool_errors": {"bash": 3},
        "public_lb_pending": {"c1": ["sub1"]},
        "subscription_quota": {"policy": "pause", "used_percent": 42, "low": False},
        "public_lb_verified": {"score": 0.88, "ref": "12345678", "account": "lilac1996"},
    })
    _wjson(rdir / "LIVE_STATUS.json", {
        "schema": "gen2-thin-live-v1", "run_id": "gen2-ntl-live06", "phase": "research",
        "updated_at": t_now - 10.0,
        "dev_champion": None,
        "eval_queue": {},
        "tool_errors": {},
        "public_lb_verified": None,
    })
    parsed = parse_gen2_run(rdir, private_dir=pdir, now=t_now)
    assert parsed["dev_champion"]["id"] is None
    assert parsed["dev_champion"]["dev_score"] is None
    assert parsed["eval_queue"] == {}
    assert parsed["tool_errors"] == {}
    assert parsed["public_lb_verified"] is None
    # BOARD primary for fields LIVE doesn't produce
    assert parsed["public_lb_pending"] == {"c1": ["sub1"]}
    assert parsed["subscription_quota"]["used_percent"] == 42

    # Post-seal newer BOARD reconciled_at overrides older LIVE public_lb_verified=None!
    _wjson(rdir / "BOARD_SUMMARY.json", {
        "schema": "gen2-thin-board-v1", "run_id": "gen2-ntl-live06", "phase": "sealed",
        "heartbeat": t_now, "reconciled_at": t_now,
        "public_lb_verified": {"score": 0.951, "ref": "87654321", "account": "zhitaoz"},
    })
    parsed_post = parse_gen2_run(rdir, private_dir=pdir, now=t_now)
    assert parsed_post["public_lb_verified"]["score"] == pytest.approx(0.951)

    # ⑨ Final selection: legacy private root is hint-only, NEVER confirms!
    fs_dir = tmp_path / "fs-run"
    fs_priv = tmp_path / "fs-priv"
    fs_dir.mkdir()
    _wjson(fs_priv / "PLATFORM_FINAL_CONFIRMATION.json", {"confirmed": True, "confirmed_submission_ids": ["111"]})
    dl_2h = "2027-01-14T23:59:00Z"
    from datetime import datetime, timezone
    dl_epoch = datetime(2027, 1, 14, 23, 59, 0, tzinfo=timezone.utc).timestamp()
    res_legacy = evaluate_gen2_final_selection(
        fs_dir, deadline_utc=dl_2h, private_dir=fs_priv, now=dl_epoch - 3 * 3600, line="kaggle",
    )
    assert res_legacy["confirmed"] is False
    assert res_legacy["status"] == "critical_6h"
    assert res_legacy["legacy_private_root_hint"] is True
    assert res_legacy["warnings"]

    # Conflict: private/host says unconfirmed while run_dir says confirmed -> conflict NEVER cancels alert!
    _wjson(fs_priv / "host" / "PLATFORM_FINAL_CONFIRMATION.json", {"confirmed": False})
    _wjson(fs_dir / "PLATFORM_FINAL_CONFIRMATION.json", {"confirmed": True, "confirmed_submission_ids": ["111"]})
    res_conf = evaluate_gen2_final_selection(
        fs_dir, deadline_utc=dl_2h, private_dir=fs_priv, now=dl_epoch - 10 * 3600, line="kaggle",
    )
    assert res_conf["confirmed"] is False
    assert res_conf["confirmation_conflict"] is True
    assert res_conf["status"] == "urgent_24h"

    # Authoritative private/host full accounts confirmation -> confirmed
    (fs_dir / "PLATFORM_FINAL_CONFIRMATION.json").unlink()
    _wjson(fs_priv / "host" / "PLATFORM_FINAL_CONFIRMATION.json", {
        "accounts": [{"account": "zhitaoz", "confirmed_refs": ["999001"], "unconfirmed_seats": []}]
    })
    res_ok = evaluate_gen2_final_selection(
        fs_dir, deadline_utc=dl_2h, private_dir=fs_priv, now=dl_epoch - 3 * 3600, line="kaggle",
    )
    assert res_ok["confirmed"] is True
    assert res_ok["status"] == "confirmed"
    assert res_ok["confirmation_source"] == "private_host"

    # Missing deadline on Kaggle: unknown (or preserve urgent_24h/critical_6h + deadline_missing=True)
    fs_miss = tmp_path / "fs-miss"
    fs_miss.mkdir()
    res_unk = evaluate_gen2_final_selection(fs_miss, deadline_utc=None, private_dir=None, now=t_now, line="kaggle")
    assert res_unk["status"] == "unknown" and res_unk["deadline_missing"] is True
    res_pres = evaluate_gen2_final_selection(
        fs_miss, deadline_utc=None, private_dir=None, now=t_now, existing_status="urgent_24h", line="kaggle",
    )
    assert res_pres["status"] == "urgent_24h" and res_pres["deadline_missing"] is True

    # Non-applicable line (darvin) -> not_applicable
    res_dar = evaluate_gen2_final_selection(fs_miss, deadline_utc=None, private_dir=None, now=t_now, line="darvin")
    assert res_dar["status"] == "not_applicable"


# ── ⑧ Trusted Selection Direction ────────────────────────────────────────────


def test_item426_08_trusted_direction_minimize_and_fail_closed_manual() -> None:
    assert normalize_trusted_direction("maximize") == 1
    assert normalize_trusted_direction("minimize") == -1
    assert normalize_trusted_direction(-1) == -1
    assert normalize_trusted_direction(True) is None
    assert normalize_trusted_direction("pinball") is None

    def _mk_target(metric: str, direction: Any, direction_source: str = "contract") -> Dict[str, Any]:
        return {
            "id": "kaggle:demo", "line": "kaggle", "slug": "demo", "metric": metric,
            "direction": direction, "direction_source": direction_source,
            "memory_sources_internal": [
                {
                    "source_id": "run:r-a", "kind": "u_local_run", "run_id": "r-a", "label": "r-a",
                    "available_parts": ["delivery"],
                    "compatible_by_startpoint": {"task:demo": {"compatible": True, "tree_compatible": False}},
                    "part_details": {
                        "delivery": {
                            "available": True, "verified": True, "candidate_id": "c-a",
                            "dev_score": 0.40, "metric": metric, "direction": direction,
                            "ruler_id": "r1", "artifact_sha": "a" * 64, "entry_sha256": "b" * 64,
                        }
                    },
                    "handoff_by_startpoint": {},
                },
                {
                    "source_id": "run:r-b", "kind": "u_local_run", "run_id": "r-b", "label": "r-b",
                    "available_parts": ["delivery"],
                    "compatible_by_startpoint": {"task:demo": {"compatible": True, "tree_compatible": False}},
                    "part_details": {
                        "delivery": {
                            "available": True, "verified": True, "candidate_id": "c-b",
                            "dev_score": 0.25, "metric": metric, "direction": direction,
                            "ruler_id": "r1", "artifact_sha": "c" * 64, "entry_sha256": "d" * 64,
                        }
                    },
                    "handoff_by_startpoint": {},
                },
            ],
        }

    # Santa 2026 Metric / pinball with trusted direction=-1 -> smaller score (0.25) wins!
    for metric in ("pinball", "Santa 2026 Metric"):
        tgt = _mk_target(metric, -1)
        sp = {"id": "task:demo", "metric": metric, "direction": -1, "direction_source": "validation_lock", "t0_dev_score": 0.35}
        plan, err = resolve_memory_plan(
            target=tgt, startpoint=sp, start_mode="warm",
            memory_sources_req=[{"source_id": "run:r-a", "parts": ["delivery"]}, {"source_id": "run:r-b", "parts": ["delivery"]}],
            memory_delivery_mode="best_selected", isolate_cache=True,
        )
        assert err is None and plan is not None
        assert plan["memory"]["delivery_mode"] == "best_selected"
        assert plan["memory_summary"]["direction"] == -1
        assert plan["memory_summary"]["delivery"]["source_id"] == "run:r-b"
        assert plan["memory_summary"]["delivery"]["dev_score"] == pytest.approx(0.25)

    # Unknown direction -> fail-closed switches delivery_mode to manual in BOTH memory & summary!
    tgt_unk = _mk_target("Santa 2026 Metric", None, direction_source="unknown")
    sp_unk = {"id": "task:demo", "metric": "Santa 2026 Metric", "direction": None, "direction_source": "unknown", "t0_dev_score": 0.35}
    plan_unk, err_unk = resolve_memory_plan(
        target=tgt_unk, startpoint=sp_unk, start_mode="warm",
        memory_sources_req=[{"source_id": "run:r-b", "parts": ["delivery"]}],
        memory_delivery_mode="best_selected", isolate_cache=True,
    )
    assert err_unk is None and plan_unk is not None
    assert plan_unk["memory"]["delivery_mode"] == "manual"
    assert plan_unk["memory_summary"]["delivery_mode"] == "manual"
    assert plan_unk["memory_summary"]["direction"] is None
    assert plan_unk["memory_summary"]["direction_status"] == "unknown"
    assert plan_unk["memory_summary"]["delivery_mode_auto_downgraded"] is True
    assert plan_unk["memory_summary"]["delivery"]["fallback_to_startpoint"] is True

    # Conflict between startpoint and target direction -> fail-closed manual!
    tgt_conf = _mk_target("pinball", 1, direction_source="contract")
    sp_conf = {"id": "task:demo", "metric": "pinball", "direction": -1, "direction_source": "validation_lock", "t0_dev_score": 0.35}
    plan_conf, err_conf = resolve_memory_plan(
        target=tgt_conf, startpoint=sp_conf, start_mode="warm",
        memory_sources_req=[{"source_id": "run:r-b", "parts": ["delivery"]}],
        memory_delivery_mode="best_selected", isolate_cache=True,
    )
    assert err_conf is None and plan_conf is not None
    assert plan_conf["memory"]["delivery_mode"] == "manual"
    assert plan_conf["memory_summary"]["direction_status"] == "conflict"


# ── Synonymous Cleanup & Contract Parity ─────────────────────────────────────


def test_item426_synonymous_skills_harvest_gen1_status_and_contract_parity(tmp_path: Path) -> None:
    # Skills dir by line
    assert str(resolve_default_skills_dir("kaggle")).endswith("rsi-skills-2.0.2/skills")
    assert str(resolve_default_skills_dir("darvin")).endswith("rsi-skills-2.0.1/skills")
    assert resolve_default_skills_dir("kaggle", override=tmp_path / "ov") == tmp_path / "ov"
    assert resolve_default_skills_dir("kaggle", override=tmp_path / "ov", frozen_dir=tmp_path / "frz") == tmp_path / "frz"

    # Harvest is_active
    v_act = HarvestSubmitManager._public_job_view({"job_id": "j1", "phase": "score_wait"})
    v_done = HarvestSubmitManager._public_job_view({"job_id": "j2", "phase": "scored"})
    assert v_act["is_active"] is True
    assert v_done["is_active"] is False

    # Gen1 ACTIVE_OR_CRASHED vs LIVE_RUNNING distinct naming
    assert "crashed" in GEN1_ACTIVE_OR_CRASHED_STATUSES
    assert "crashed" not in GEN1_LIVE_RUNNING_STATUSES
    assert GROUPING_ACTIVE_OR_CRASHED == GEN1_ACTIVE_OR_CRASHED_STATUSES
    assert MLE_ACTIVE_OR_CRASHED == GEN1_ACTIVE_OR_CRASHED_STATUSES
    assert LIVE_RUNNING_STATUSES == GEN1_LIVE_RUNNING_STATUSES

    # Static contract copy loaded & matches carryover tokens
    contract = load_board_contract()
    assert contract["schema"] == "rsi-board-contract/v1"
    assert list(_CARRYOVER_MOUNT_TOKENS) == contract["purity"]["carryover_mount_tokens"]

    # Check exact parity with sibling rsi-system-agent export in dev worktree (if present)
    g2_export = Path(__file__).resolve().parents[2] / "rsi-system-agent" / "packaging" / "board_contract.v1.json"
    if g2_export.is_file():
        ok_p, diffs = verify_contract_parity(g2_export, local_path=CONTRACT_FILE_PATH)
        assert ok_p is True and diffs == []

    # Host contract version check: legacy passes, minor warns, major fails closed
    leg = check_host_preflight_contract({"ok": True})
    assert leg["mode"] == "legacy_compat" and leg["errors"] == []
    minor = check_host_preflight_contract({"contract_schema": "rsi-board-contract/v1", "contract_version": "1.2.0"})
    assert minor["errors"] == [] and minor["warnings"]
    major = check_host_preflight_contract({"contract_schema": "rsi-board-contract/v1", "contract_version": "2.0.0"})
    assert major["errors"]


# ── U-Local v2 Hooks, Launch Context Digest, Gen Lock, Revocation & Old CLI ──


def test_item426_ulocal_v2_hook_digest_parity_revocation_and_preserve_old_tree(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr = fx["mgr"]
    comp = "name-that-llm"
    run_id = "gen2-ntl-v2hook-01"
    run_dir = mgr.kaggle_output_root / run_id
    run_dir.mkdir(parents=True)
    meta_root = mgr.kaggle_output_root / f"{run_id}.meta"
    meta_dir = meta_root / "att-v2-01"
    meta_dir.mkdir(parents=True)
    priv = mgr.gen2_state_dir / run_id
    priv.mkdir(parents=True)
    _wjson(priv / "RUN.json", {"run_id": run_id, "phase": "sealed", "box_stopped": True, "writer_exited_at": 1800000000.0})
    _wjson(priv / "JUDGE.json", {"task": "kaggle", "kaggle": {"competition": comp, "metric": "acc", "type": "type_c"}})

    # Prior dirs in explicit non-alphabetical order (must NEVER be sorted!)
    p_z = mgr.kaggle_output_root / "gen2-ntl-z-prior" / "u-local"
    p_a = mgr.kaggle_output_root / "gen2-ntl-a-prior" / "u-local"
    p_z.mkdir(parents=True)
    p_a.mkdir(parents=True)

    # Pre-create gen lock (0600) without modifying run_dir permissions
    run_dir_mode_before = stat.S_IMODE(run_dir.stat().st_mode)
    glock = ensure_gen_lock_file(meta_root)
    assert stat.S_IMODE(glock.stat().st_mode) == 0o600
    assert stat.S_IMODE(run_dir.stat().st_mode) == run_dir_mode_before

    cfg = mgr._build_post_run_cfg(
        run_id=run_id, run_dir=run_dir, meta_dir=meta_dir, attempt_id="att-v2-01",
        unit_name="rsi-launch-v2hook.service", line="kaggle", target_id=f"kaggle:{comp}",
        target_name="NTL", post_run={"auto_u_local": True, "save_assets": False, "update_tree_if_uncontested": True, "notify_on_complete": True},
        tree_path=None, tree_writeback_reserved=True, python_path=sys.executable, target_slug=comp,
        prior_u_local_dirs=[str(p_z), str(p_a)],
        prior_sources=[
            {"source_id": "run:gen2-ntl-z-prior", "parts": ["tree"], "u_local_dir": str(p_z)},
            {"source_id": "run:gen2-ntl-a-prior", "parts": ["brief"], "u_local_dir": str(p_a)},
        ],
        explicit_memory_mode=True,
    )
    lctx = build_u_local_launch_context(cfg, launch_status="pending_start")
    lctx_path = meta_dir / "u_local_launch.json"
    _wjson(lctx_path, lctx)
    os.chmod(lctx_path, 0o600)
    assert update_u_local_launch_status(lctx_path, "launched") is True
    lctx_reloaded = json.loads(lctx_path.read_text(encoding="utf-8"))
    assert lctx_reloaded["launch_status"] == "launched"
    assert lctx_reloaded["launch_cfg_digest"] == lctx["launch_cfg_digest"]
    assert lctx_reloaded["prior_u_local_dirs"] == [str(p_z.resolve()), str(p_a.resolve())]

    # Verify exact launch_cfg_digest parity with G1 trajectory-ops CLI (if dev repo present)
    g1_repo = Path(__file__).resolve().parents[2] / "trajectory-ops"
    if (g1_repo / "trajectory_ops" / "cli.py").is_file():
        proc_dig = subprocess.run(
            [sys.executable, "-B", "-m", "trajectory_ops.cli", "u-local-digest", "--launch-context", str(lctx_path)],
            cwd=str(g1_repo),
            env={**os.environ, "PYTHONPATH": str(g1_repo)},
            capture_output=True, text=True, timeout=10, check=False,
        )
        assert proc_dig.returncode == 0, proc_dig.stderr
        g1_dig_doc = json.loads(proc_dig.stdout)
        assert g1_dig_doc["ok"] is True
        assert g1_dig_doc["launch_cfg_digest"] == lctx["launch_cfg_digest"]

    # Stub v2 trajectory_ops CLI verifying all v2 flags, ordered priors, exit fact, and candidate dir
    fake_v2 = tmp_path / "fake-tops-v2"
    (fake_v2 / "trajectory_ops").mkdir(parents=True)
    (fake_v2 / "trajectory_ops" / "__init__.py").write_text("", encoding="utf-8")
    captured_argv_file = tmp_path / "captured_v2_argv.json"
    (fake_v2 / "trajectory_ops" / "cli.py").write_text(
        f"""
import json, sys
from pathlib import Path

if len(sys.argv) >= 2 and sys.argv[1] == "capabilities":
    print(json.dumps({{
        "schema": "trajectory-ops-capabilities-v1",
        "cli_version": "0.2.0",
        "u_local_contract_version": "v2",
        "capabilities": ["u_local_shared_candidate_v2"],
    }}))
    raise SystemExit(0)

Path({str(captured_argv_file)!r}).write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
args = sys.argv[2:]
def arg(name):
    return args[args.index(name) + 1]
cand = Path(arg("--output-dir"))
cand.mkdir(parents=True, exist_ok=True)
(cand / "U_REPORT.json").write_text(json.dumps({{"status": "ok"}}), encoding="utf-8")
print(json.dumps({{
    "schema": "stage-b-u-local-v1",
    "u_local_contract_version": "v2",
    "status": "ok",
    "reused_candidate": True,
    "generation_id": "att-v2-01:deadbeef",
    "publish_result": {{
        "ok": True,
        "status": "published",
        "publish_pending": False,
        "u_local_dir": str(Path(arg("--publish-run-dir")) / "u-local"),
        "dev_brief_next_path": str(Path(arg("--publish-run-dir")) / "u-local" / "DEV_BRIEF_NEXT.md"),
        "published_brief_path": str(Path(arg("--publish-run-dir")) / "DEV_BRIEF_NEXT.md"),
        "tree_next_path": str(Path(arg("--publish-run-dir")) / "u-local" / "TREE_NEXT.md"),
        "publish_authorized": True,
        "tree_apply_status": "tree_next_staged_readonly",
        "save_assets": False,
        "assets_status": "disabled_by_policy",
        "preserved_existing_generation": False,
        "revoked": False,
    }},
}}))
""",
        encoding="utf-8",
    )
    mgr.trajectory_ops_dir = fake_v2
    hook_src = mgr._build_post_run_hook_script(
        run_id=run_id, run_dir=run_dir, meta_dir=meta_dir, attempt_id="att-v2-01",
        unit_name="rsi-launch-v2hook.service", line="kaggle", target_id=f"kaggle:{comp}",
        target_name="NTL", post_run={"auto_u_local": True, "save_assets": False, "update_tree_if_uncontested": True, "notify_on_complete": True},
        tree_path=None, tree_writeback_reserved=True, python_path=sys.executable, target_slug=comp,
        prior_u_local_dirs=[str(p_z), str(p_a)],
        prior_sources=[
            {"source_id": "run:gen2-ntl-z-prior", "parts": ["tree"], "u_local_dir": str(p_z)},
            {"source_id": "run:gen2-ntl-a-prior", "parts": ["brief"], "u_local_dir": str(p_a)},
        ],
        explicit_memory_mode=True,
        launch_cfg_digest=lctx["launch_cfg_digest"],
    )
    hook_py = meta_dir / "post_run_hook.py"
    hook_py.write_text(hook_src, encoding="utf-8")
    res = subprocess.run(
        [sys.executable, "-B", str(hook_py)],
        env={**os.environ, "SERVICE_RESULT": "success", "EXIT_CODE": "exited", "EXIT_STATUS": "0"},
        capture_output=True, text=True, timeout=15, check=False,
    )
    assert res.returncode == 0, res.stderr
    # Exit fact written 0600 before generation
    ef_path = meta_dir / "u_local_exit.json"
    assert ef_path.is_file() and stat.S_IMODE(ef_path.stat().st_mode) == 0o600
    ef_doc = json.loads(ef_path.read_text(encoding="utf-8"))
    assert ef_doc["schema"] == "u-local-exit-fact-v1"
    assert ef_doc["status"] == "completed" and ef_doc["exit_ok"] is True
    assert ef_doc["launch_cfg_digest"] == lctx["launch_cfg_digest"]
    # Candidate dir preserved (not deleted!)
    assert (meta_dir / "u-local-candidate" / "U_REPORT.json").is_file()
    # Exact ordered priors & v2 flags passed
    argv_got = json.loads(captured_argv_file.read_text(encoding="utf-8"))
    assert "--launch-context" in argv_got and "--exit-fact" in argv_got and "--gen-lock" in argv_got
    assert "--publish-run-dir" in argv_got and "--publish-handoff-dir" in argv_got and "--no-save-assets" in argv_got
    prior_idxs = [argv_got[i + 1] for i, a in enumerate(argv_got) if a == "--prior-u-local-dir"]
    assert prior_idxs == [str(p_z.resolve()), str(p_a.resolve())]
    receipt = json.loads((meta_dir / "post_run_receipt.json").read_text(encoding="utf-8"))
    assert receipt["u_local_contract_version"] == "v2"
    assert receipt["reused_candidate"] is True
    assert receipt["generation_id"] == "att-v2-01:deadbeef"

    # Consumer revocation check inside verify_published_tree_next_candidate
    ul_dir = run_dir / "u-local"
    ul_dir.mkdir(parents=True, exist_ok=True)
    tree_f = ul_dir / "TREE_NEXT.md"
    tree_bytes = b"# Verified tree\n"
    tree_f.write_bytes(tree_bytes)
    _wjson(ul_dir / "U_REPORT.json", {"run_id": run_id, "lane": "live", "task": "kaggle", "status": "ok"})
    _wjson(ul_dir / "PUBLISH_META.json", {"run_id": run_id, "line": "kaggle", "competition": comp, "publish_authorized": True})
    expected_ruler = {"metric": "acc", "competition_type": "type_c", "fixed_split": ""}
    assert verify_published_tree_next_candidate(
        fp=tree_f, competition=comp, output_root=mgr.kaggle_output_root,
        gen2_state_dir=mgr.gen2_state_dir, line="kaggle", expected_ruler=expected_ruler,
    ) is not None
    # tree_revoked=True -> MUST reject immediately!
    _wjson(ul_dir / "PUBLISH_STATE.json", {"schema": "post-run-publish-state-v1", "tree_revoked": True, "revoked": False})
    assert verify_published_tree_next_candidate(
        fp=tree_f, competition=comp, output_root=mgr.kaggle_output_root,
        gen2_state_dir=mgr.gen2_state_dir, line="kaggle", expected_ruler=expected_ruler,
    ) is None
    # Corrupt PUBLISH_STATE.json -> fail-closed reject!
    (ul_dir / "PUBLISH_STATE.json").write_text("{corrupt", encoding="utf-8")
    assert verify_published_tree_next_candidate(
        fp=tree_f, competition=comp, output_root=mgr.kaggle_output_root,
        gen2_state_dir=mgr.gen2_state_dir, line="kaggle", expected_ruler=expected_ruler,
    ) is None
    # Symlink PUBLISH_STATE.json -> fail-closed reject!
    (ul_dir / "PUBLISH_STATE.json").unlink()
    sym_target = tmp_path / "outside_ps.json"
    _wjson(sym_target, {"schema": "post-run-publish-state-v1", "revoked": False, "tree_revoked": False})
    (ul_dir / "PUBLISH_STATE.json").symlink_to(sym_target)
    assert verify_published_tree_next_candidate(
        fp=tree_f, competition=comp, output_root=mgr.kaggle_output_root,
        gen2_state_dir=mgr.gen2_state_dir, line="kaggle", expected_ruler=expected_ruler,
    ) is None

    # Legacy CLI fallback: zero v2 flags sent and existing tree preserved on failure
    fake_old = tmp_path / "fake-tops-old"
    (fake_old / "trajectory_ops").mkdir(parents=True)
    (fake_old / "trajectory_ops" / "__init__.py").write_text("", encoding="utf-8")
    old_argv_file = tmp_path / "captured_old_argv.json"
    (fake_old / "trajectory_ops" / "cli.py").write_text(
        f"""
import json, sys
from pathlib import Path
if len(sys.argv) >= 2 and sys.argv[1] == "capabilities":
    raise SystemExit(2)
Path({str(old_argv_file)!r}).write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
raise SystemExit(1)
""",
        encoding="utf-8",
    )
    (ul_dir / "PUBLISH_STATE.json").unlink()
    old_brief = run_dir / "DEV_BRIEF_NEXT.md"
    old_brief.write_text("# Old Verified Brief\n", encoding="utf-8")
    mgr.trajectory_ops_dir = fake_old
    meta_old = run_dir.parent / f"{run_dir.name}.meta" / "att-legacy-01"
    meta_old.mkdir(parents=True, exist_ok=True)
    hook_old_src = mgr._build_post_run_hook_script(
        run_id=run_id, run_dir=run_dir, meta_dir=meta_old, attempt_id="att-legacy-01",
        unit_name="rsi-launch-old.service", line="kaggle", target_id=f"kaggle:{comp}",
        target_name="NTL", post_run={"auto_u_local": True, "save_assets": True, "update_tree_if_uncontested": True, "notify_on_complete": True},
        tree_path=None, tree_writeback_reserved=True, python_path=sys.executable, target_slug=comp,
        prior_u_local_dirs=[str(p_z)], explicit_memory_mode=True,
    )
    hook_old_py = meta_old / "post_run_hook.py"
    hook_old_py.write_text(hook_old_src, encoding="utf-8")
    res_old = subprocess.run(
        [sys.executable, "-B", str(hook_old_py)],
        env={**os.environ, "SERVICE_RESULT": "success", "EXIT_CODE": "exited", "EXIT_STATUS": "0"},
        capture_output=True, text=True, timeout=15, check=False,
    )
    assert res_old.returncode == 0, res_old.stderr
    assert not old_argv_file.exists()  # Retired legacy hook publisher is never invoked (Item #431 v2 §5 / P0-1)
    # Existing tree & brief MUST be preserved!
    assert tree_f.read_bytes() == tree_bytes
    assert old_brief.read_text(encoding="utf-8") == "# Old Verified Brief\n"
    rcpt_old = json.loads((meta_old / "post_run_receipt.json").read_text(encoding="utf-8"))
    assert rcpt_old["u_local_contract_version"] == "legacy"
    assert rcpt_old["summary"]["status"] == "blocked:legacy_hook_publisher_retired"
    assert rcpt_old["preserved_existing_generation"] is True


def _synth_host_file_bundle_hash(path: Path) -> str:
    """Pure stdlib replica of single-file bundle hash for synthetic sealed run fixture."""
    st_mode = path.stat().st_mode & 0o777
    file_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    inventory = [[".", "file", st_mode, file_sha]]
    return hashlib.sha256(
        b"file\0" + json.dumps(inventory, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _build_synthetic_sealed_kaggle_run_for_g1(
    *,
    output_root: Path,
    state_root: Path,
    run_id: str,
    competition: str = "synth-comp-alpha",
) -> Path:
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    host_dir = state_root / run_id / "host"
    host_dir.mkdir(parents=True, exist_ok=True)

    _wjson(state_root / run_id / "JUDGE.json", {
        "task": "kaggle",
        "kaggle": {
            "competition": competition,
            "metric": "auc",
            "direction": 1,
            "type": "direct_zip",
            "direct_zip": {"fold": "fold0", "seed": 42},
            "min_effect": 0.001,
        },
    })

    cands = []
    for score in (0.80, 0.85):
        tmp_f = host_dir / f"tmp_cand_{score}.csv"
        tmp_f.write_text(f"id,pred\n1,{score}\n", encoding="utf-8")
        entry_sha = hashlib.sha256(tmp_f.read_bytes()).hexdigest()
        bundle_sha = _synth_host_file_bundle_hash(tmp_f)
        ident = {"kind": "file", "entry": "sub.csv", "sha256": bundle_sha, "entry_sha256": entry_sha}
        key = [ident["sha256"], ident["entry"], None, None, "auc", "fold0", 42]
        eid = "e-" + hashlib.sha256(json.dumps(key, separators=(",", ":")).encode("utf-8")).hexdigest()
        prom_f = host_dir / "promoted" / eid / "sub.csv"
        prom_f.parent.mkdir(parents=True, exist_ok=True)
        prom_f.write_bytes(tmp_f.read_bytes())
        tmp_f.unlink()
        ident["sha256"] = _synth_host_file_bundle_hash(prom_f)
        key = [ident["sha256"], ident["entry"], None, None, "auc", "fold0", 42]
        eid = "e-" + hashlib.sha256(json.dumps(key, separators=(",", ":")).encode("utf-8")).hexdigest()
        final_f = host_dir / "promoted" / eid / "sub.csv"
        final_f.parent.mkdir(parents=True, exist_ok=True)
        final_f.write_bytes(prom_f.read_bytes())
        _wjson(host_dir / "eval" / f"{eid}.json", {
            "id": eid,
            "identity": ident,
            "prediction_sha": {},
            "state": "scored",
            "metric": "auc",
            "fold": "fold0",
            "seed": 42,
            "dev_score": score,
            "delivery": {"delivery_ready": True, "offline_schema_passed": True},
        })
        cands.append((eid, score, ident))

    t0_eid, t0_score, t0_ident = cands[0]
    best_eid, best_score, best_ident = cands[1]
    _wjson(state_root / run_id / "RUN.json", {
        "run_id": run_id,
        "run_path": str(run_dir),
        "host": "gpu16",
        "phase": "sealed",
        "box_stopped": True,
        "writer_exited_at": 1796601000.0,
        "direction": 1,
        "t0": {"id": t0_eid, "dev_score": t0_score, "identity": t0_ident},
    })
    seal_doc = {
        "refs": [best_eid],
        "seats": {best_eid: best_ident},
        "dev_score": best_score,
        "t0_dev_score": t0_score,
        "beats_t0": True,
        "is_t0_fallback": False,
    }
    closeout_doc = {
        "winner_id": best_eid,
        "winner_dev_score": best_score,
        "winner_public_lb": {"public_lb_verified": {"score": 0.84, "artifact_sha": best_ident["entry_sha256"]}},
        "submissions": [
            {"id": "sub-1", "candidate_id": best_eid, "artifact_sha": best_ident["entry_sha256"], "public_score": 0.84}
        ],
    }
    delivery_doc = {"schema": "delivery-v1", "seal": seal_doc, "closeout": closeout_doc}
    for name, doc in (("SEAL.json", seal_doc), ("FINAL_CLOSEOUT.json", closeout_doc), ("DELIVERY.json", delivery_doc)):
        _wjson(run_dir / name, doc)
        _wjson(host_dir / name, doc)
    (run_dir / "NOTES.md").write_text("# Notes\n- Local experiment improved AUC cleanly.\n", encoding="utf-8")
    return run_dir


def test_item426_real_rendered_hook_with_real_g1_cli_e2e(tmp_path: Path) -> None:
    """Real rendered post_run_hook.py -> real dev-tree trajectory-ops CLI (offline fake model, zero network/secrets)."""
    import shlex

    g1_repo = Path(__file__).resolve().parents[2] / "trajectory-ops"
    assert (g1_repo / "trajectory_ops" / "cli.py").is_file(), f"Missing dev-tree trajectory-ops at {g1_repo}"

    fx = _build_fixture_env(tmp_path)
    mgr = fx["mgr"]
    mgr.trajectory_ops_dir = g1_repo
    comp = "synth-comp-alpha"
    run_id = "gen2-synth-real-g1-01"
    run_dir = _build_synthetic_sealed_kaggle_run_for_g1(
        output_root=mgr.kaggle_output_root,
        state_root=mgr.gen2_state_dir,
        run_id=run_id,
        competition=comp,
    )
    os.chmod(run_dir, 0o755)
    orig_run_dir_mode = stat.S_IMODE(run_dir.stat().st_mode)

    # Create offline counting fake-model stub (no network, no API keys)
    counter_path = tmp_path / "agent_call_count.txt"
    stub_ok = tmp_path / "fake_model_ok.py"
    stub_ok.write_text(
        f"""from __future__ import annotations
import sys
from pathlib import Path
cp = Path({str(counter_path)!r})
n = int(cp.read_text(encoding="utf-8").strip()) if cp.exists() else 0
cp.write_text(str(n + 1), encoding="utf-8")
_ = sys.stdin.read()
Path(sys.argv[1]).write_text(
    "# 本轮技术经验树\\n\\n- 离线假模型验证：基线到最优候选稳定收敛，待下轮验证特征交互（NOTES_REDACTED.md#L1）。\\n",
    encoding="utf-8",
)
""",
        encoding="utf-8",
    )
    fake_agent_cmd_ok = f"{shlex.quote(sys.executable)} -B {shlex.quote(str(stub_ok))} {{last_message_path}}"

    def _write_g1_hook(*, rid: str, rdir: Path, att: str, unit: str, post_run: Dict[str, Any], tree_wb: bool = True, pending_then_launch: bool = False):
        mdir = rdir.parent / f"{rdir.name}.meta" / att
        mdir.mkdir(parents=True, exist_ok=True)
        cfg = mgr._build_post_run_cfg(
            run_id=rid, run_dir=rdir, meta_dir=mdir, attempt_id=att, unit_name=unit,
            line="kaggle", target_id=f"kaggle:{comp}", target_name="Synth Alpha",
            post_run=post_run, tree_path=None, tree_writeback_reserved=tree_wb,
            python_path=sys.executable, target_slug=comp,
            prior_u_local_dirs=[], prior_sources=[], explicit_memory_mode=True,
        )
        lctx = build_u_local_launch_context(cfg, launch_status="pending_start" if pending_then_launch else "launched")
        lctx_path = mdir / "u_local_launch.json"
        _wjson(lctx_path, lctx)
        os.chmod(lctx_path, 0o600)
        if pending_then_launch:
            update_u_local_launch_status(lctx_path, "launched")
        hook_py = mdir / "post_run_hook.py"
        hook_py.write_text(
            mgr._build_post_run_hook_script(
                run_id=rid, run_dir=rdir, meta_dir=mdir, attempt_id=att, unit_name=unit,
                line="kaggle", target_id=f"kaggle:{comp}", target_name="Synth Alpha",
                post_run=post_run, tree_path=None, tree_writeback_reserved=tree_wb,
                python_path=sys.executable, target_slug=comp,
                prior_u_local_dirs=[], prior_sources=[], explicit_memory_mode=True,
                launch_cfg_digest=lctx["launch_cfg_digest"],
            ),
            encoding="utf-8",
        )
        return mdir, lctx, hook_py

    # 1. Happy path: real rendered hook -> real G1 CLI -> candidate + both-ends publish + consumer verification
    att1 = "att-20261215-035500-e2e1"
    post_run_on = {"auto_u_local": True, "save_assets": True, "update_tree_if_uncontested": True, "notify_on_complete": True}
    meta1, lctx1, hook1_py = _write_g1_hook(rid=run_id, rdir=run_dir, att=att1, unit="rsi-launch-e2e1.service", post_run=post_run_on, pending_then_launch=True)
    gen_lock = ensure_gen_lock_file(run_dir.parent / f"{run_dir.name}.meta")
    assert gen_lock == run_dir.parent / f"{run_dir.name}.meta" / ".u-local.gen.lock"
    assert stat.S_IMODE(gen_lock.stat().st_mode) == 0o600
    assert stat.S_IMODE(run_dir.stat().st_mode) == orig_run_dir_mode

    env_e2e = {
        **os.environ,
        "SERVICE_RESULT": "success",
        "EXIT_CODE": "exited",
        "EXIT_STATUS": "0",
        "TRAJECTORY_OPS_AGENT_CMD": fake_agent_cmd_ok,
    }
    p1 = subprocess.run([sys.executable, "-B", str(hook1_py)], env=env_e2e, capture_output=True, text=True, timeout=60, check=False)
    assert p1.returncode == 0, f"hook1 failed: stdout={p1.stdout} stderr={p1.stderr}"
    assert int(counter_path.read_text(encoding="utf-8").strip()) == 1

    # Verify ephemeral pre-publish staging cleaned up + single immutable generation published via CURRENT.json (no root brief double-write!)
    assert not (meta1 / "u-local-candidate").exists()
    cur1 = json.loads((run_dir / "u-local" / "CURRENT.json").read_text(encoding="utf-8"))
    assert cur1["schema"] == "u-local-current-v1"
    gen1_dir = run_dir / "u-local" / cur1["generation_rel"]
    pub_tree = gen1_dir / "TREE_NEXT.md"
    pub_brief = gen1_dir / "DEV_BRIEF_NEXT.md"
    handoff_json = meta1 / "tree_next_handoff.json"
    assert pub_tree.is_file() and pub_brief.is_file() and handoff_json.is_file()
    assert not (run_dir / "DEV_BRIEF_NEXT.md").exists()
    assert stat.S_IMODE(run_dir.stat().st_mode) == orig_run_dir_mode
    tree_v1_bytes = pub_tree.read_bytes()
    brief_v1_bytes = pub_brief.read_bytes()
    assert "## 本轮宿主机结算" in tree_v1_bytes.decode("utf-8")

    rcpt1 = json.loads((meta1 / "post_run_receipt.json").read_text(encoding="utf-8"))
    assert rcpt1["u_local_contract_version"] == "v2"
    assert rcpt1["summary"]["status"] == "ok"
    assert rcpt1["reused_candidate"] is False
    assert rcpt1["publish_pending"] is False
    assert rcpt1["generation_id"] == cur1["generation_id"]
    pmeta1 = json.loads((gen1_dir / "PUBLISH_META.json").read_text(encoding="utf-8"))
    assert pmeta1["publish_authorized"] is True
    assert pmeta1["save_assets"] is True
    assert pmeta1["launch_cfg_digest"] == lctx1["launch_cfg_digest"]

    # G3 consumer verify_published_tree_next_candidate MUST accept the real G1 published tree!
    expected_ruler = {"metric": "auc", "competition_type": "direct_zip", "fixed_split": ""}
    verified_cand = verify_published_tree_next_candidate(
        fp=pub_tree, competition=comp, output_root=mgr.kaggle_output_root,
        gen2_state_dir=mgr.gen2_state_dir, line="kaggle", expected_ruler=expected_ruler,
    )
    assert verified_cand is not None

    # Re-running the same rendered hook MUST reuse certified candidate with 0 extra model calls!
    p1_again = subprocess.run([sys.executable, "-B", str(hook1_py)], env=env_e2e, capture_output=True, text=True, timeout=60, check=False)
    assert p1_again.returncode == 0, p1_again.stderr
    assert int(counter_path.read_text(encoding="utf-8").strip()) == 1
    rcpt1_again = json.loads((meta1 / "post_run_receipt.json").read_text(encoding="utf-8"))
    assert rcpt1_again["reused_candidate"] is True

    # 2. Failure on new attempt with failing fake model -> MUST preserve existing valid generation in run_dir/u-local!
    stub_fail = tmp_path / "fake_model_fail.py"
    stub_fail.write_text("import sys; sys.exit(1)\n", encoding="utf-8")
    fake_agent_cmd_fail = f"{shlex.quote(sys.executable)} -B {shlex.quote(str(stub_fail))} {{last_message_path}}"
    _, _, hook2_py = _write_g1_hook(rid=run_id, rdir=run_dir, att="att-20261215-035600-e2e2", unit="rsi-launch-e2e2.service", post_run=post_run_on)
    env_fail = {**env_e2e, "TRAJECTORY_OPS_AGENT_CMD": fake_agent_cmd_fail}
    p2 = subprocess.run([sys.executable, "-B", str(hook2_py)], env=env_fail, capture_output=True, text=True, timeout=60, check=False)
    assert p2.returncode == 0, p2.stderr
    assert pub_tree.read_bytes() == tree_v1_bytes
    assert pub_brief.read_bytes() == brief_v1_bytes

    # 3. save_assets=False -> real G1 CLI publishes with save_assets=False & assets_status=disabled_by_policy
    run_id_noa = "gen2-synth-real-g1-noassets"
    run_dir_noa = _build_synthetic_sealed_kaggle_run_for_g1(
        output_root=mgr.kaggle_output_root, state_root=mgr.gen2_state_dir, run_id=run_id_noa, competition=comp,
    )
    post_run_noa = {"auto_u_local": True, "save_assets": False, "update_tree_if_uncontested": True, "notify_on_complete": True}
    meta_noa, _, hook_noa = _write_g1_hook(rid=run_id_noa, rdir=run_dir_noa, att="att-20261215-035700-noa1", unit="rsi-launch-noa.service", post_run=post_run_noa)
    ensure_gen_lock_file(run_dir_noa.parent / f"{run_dir_noa.name}.meta")
    p_noa = subprocess.run([sys.executable, "-B", str(hook_noa)], env=env_e2e, capture_output=True, text=True, timeout=60, check=False)
    assert p_noa.returncode == 0, p_noa.stderr
    cur_noa = json.loads((run_dir_noa / "u-local" / "CURRENT.json").read_text(encoding="utf-8"))
    gen_noa_dir = run_dir_noa / "u-local" / cur_noa["generation_rel"]
    pmeta_noa = json.loads((gen_noa_dir / "PUBLISH_META.json").read_text(encoding="utf-8"))
    assert pmeta_noa["save_assets"] is False
    rcpt_noa = json.loads((meta_noa / "post_run_receipt.json").read_text(encoding="utf-8"))
    assert rcpt_noa["save_assets"]["enabled"] is False
    assert rcpt_noa["save_assets"]["status"] == "disabled_by_policy"

    # 4. Revocation: mark PUBLISH_STATE.json tree_revoked=True -> real G1 CLI refuses tree resurrection & G3 consumer rejects!
    _wjson(run_dir_noa / "u-local" / "PUBLISH_STATE.json", {
        "schema": "post-run-publish-state-v1",
        "revoked": False,
        "tree_revoked": True,
        "assets_revoked": False,
        "pending_cancelled": False,
        "revocation_count": 1,
        "last_revocation": {"scope": "tree"},
    })
    assert verify_published_tree_next_candidate(
        fp=gen_noa_dir / "TREE_NEXT.md", competition=comp, output_root=mgr.kaggle_output_root,
        gen2_state_dir=mgr.gen2_state_dir, line="kaggle", expected_ruler=expected_ruler,
    ) is None
    p_rev = subprocess.run([sys.executable, "-B", str(hook_noa)], env=env_e2e, capture_output=True, text=True, timeout=60, check=False)
    assert p_rev.returncode == 0, p_rev.stderr
    ps_after = json.loads((run_dir_noa / "u-local" / "PUBLISH_STATE.json").read_text(encoding="utf-8"))
    assert ps_after["tree_revoked"] is True
    assert verify_published_tree_next_candidate(
        fp=gen_noa_dir / "TREE_NEXT.md", competition=comp, output_root=mgr.kaggle_output_root,
        gen2_state_dir=mgr.gen2_state_dir, line="kaggle", expected_ruler=expected_ruler,
    ) is None

    # 5. Explicit auto_u_local=False -> 0 model calls, no u-local-candidate, no run_dir/u-local
    calls_before_off = int(counter_path.read_text(encoding="utf-8").strip())
    run_id_off = "gen2-synth-real-g1-disabled"
    run_dir_off = _build_synthetic_sealed_kaggle_run_for_g1(
        output_root=mgr.kaggle_output_root, state_root=mgr.gen2_state_dir, run_id=run_id_off, competition=comp,
    )
    post_run_off = {"auto_u_local": False, "save_assets": True, "update_tree_if_uncontested": True, "notify_on_complete": True}
    meta_off, lctx_off, hook_off = _write_g1_hook(rid=run_id_off, rdir=run_dir_off, att="att-20261215-035800-off1", unit="rsi-launch-off.service", post_run=post_run_off, tree_wb=False)
    assert lctx_off["auto_u_local"] is False and lctx_off["save_assets"] is False
    p_off = subprocess.run([sys.executable, "-B", str(hook_off)], env=env_e2e, capture_output=True, text=True, timeout=30, check=False)
    assert p_off.returncode == 0, p_off.stderr
    assert int(counter_path.read_text(encoding="utf-8").strip()) == calls_before_off
    assert not (meta_off / "u-local-candidate").exists()
    assert not (run_dir_off / "u-local").exists()
    assert (meta_off / "u_local_exit.json").is_file()
    rcpt_off = json.loads((meta_off / "post_run_receipt.json").read_text(encoding="utf-8"))
    assert rcpt_off["summary"]["enabled"] is False and rcpt_off["summary"]["status"] == "skipped"


# ── Isolated HTTP Server API Smoke Check ─────────────────────────────────────


def test_item426_isolated_server_api_smoke(tmp_path: Path) -> None:
    t_now = 1800000000.0
    g2_root = tmp_path / "g2"
    rdir = g2_root / "gen2-ntl-api-smoke"
    _wjson(rdir / "RUN_MANIFEST.json", {"schema": "gen2-manifest-v1", "run_id": "gen2-ntl-api-smoke", "competition": "name-that-llm", "task": "kaggle"})
    _wjson(rdir / "LIVE_STATUS.json", {
        "schema": "gen2-thin-live-v1", "run_id": "gen2-ntl-api-smoke",
        "phase": "waiting_for_platform", "updated_at": t_now - 15.0,
        "dev_champion": None, "eval_queue": {}, "tool_errors": {},
    })
    _wjson(rdir / "BOARD_SUMMARY.json", {
        "schema": "gen2-thin-board-v1", "run_id": "gen2-ntl-api-smoke",
        "phase": "waiting_for_platform", "heartbeat": t_now - 60.0,
        "dev_champion": {"id": "stale", "dev_score": 0.99},
    })

    cfg = BoardConfig(
        host="127.0.0.1", port=0, roots=[str(tmp_path / "gen1")], gen2_roots=[str(g2_root)],
        gen2_state_dir=tmp_path / "state", darvin_runs_dirs=[],
        enable_live_kaggle=False, harvest_jobs_path=tmp_path / "harvest.json",
        benchmark_cache_path=tmp_path / "bm.json",
        shared_gpu_sched_path=tmp_path / "gpu-sched.json",
        competition_memory_dir=tmp_path / "comp-mem",
        egguo_registry_path=None, gen1_archive_path=None, bench_ledger_path=None,
    )
    store = BoardStateStore(
        cfg,
        systemd_discoverer=lambda: [],
        disk_discoverer=lambda _roots: [],
        cockpit_fetcher=lambda _url, _to: None,
        clock=lambda: t_now,
    )
    quota_svc = PhanthyQuotaService(probe_fn=lambda: {}, clock=lambda: t_now)
    with running_board_server(
        store,
        cfg.web_dir,
        setup_fn=lambda s: setattr(s, "phanthy_quota", quota_svc),
    ) as (_srv, base, opener):
        with opener.open(f"{base}/api/overview", timeout=5) as resp:
            snap = json.loads(resp.read().decode("utf-8"))
        assert snap["summary"]["gen2_active_count"] == 1
        assert snap["summary"]["total_running_count"] == 1
        ntl = snap["benchmarks"]["name-that-llm"]
        assert ntl["total_runs"] == 1 and ntl["running_count"] == 1 and ntl["active_count"] == 1 and ntl["crashed_count"] == 0
        g2 = snap["gen2_runs"][0]
        assert g2["effective_status"] == "running" and g2["lifecycle_state"] == "active"
        assert g2["dev_champion"]["dev_score"] is None
        assert g2["final_selection_status"] == "unknown"

        with opener.open(f"{base}/api/lines", timeout=5) as resp:
            lines_doc = json.loads(resp.read().decode("utf-8"))
        assert isinstance(lines_doc.get("gen2_runs"), list) and len(lines_doc["gen2_runs"]) == 1
        assert lines_doc["gen2_runs"][0]["effective_status"] == "running"
        assert lines_doc["gen2_runs"][0]["lifecycle_state"] == "active"

        with opener.open(f"{base}/api/compare", timeout=5) as resp:
            cmp_doc = json.loads(resp.read().decode("utf-8"))
        ntl_items = [it for it in cmp_doc["standings"] if it.get("competition") == "name-that-llm"]
        assert ntl_items and ntl_items[0]["running_count"] == 1 and ntl_items[0]["active_count"] == 1

        with opener.open(f"{base}/api/quota/phanthy", timeout=5) as resp:
            qdoc = json.loads(resp.read().decode("utf-8"))
        assert qdoc["available"] is None and qdoc["quota_state"] == "unknown"


def test_item426_start_run_writes_gen_lock_and_launch_context_lifecycle(tmp_path: Path) -> None:
    """Verify LauncherManager.start_run creates 0600 .u-local.gen.lock and transitions u_local_launch.json."""
    fx = _build_fixture_env(tmp_path)
    mgr = fx["mgr"]
    pf, err, code = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {
                "start_mode": "greenfield",
                "post_run_auto_u_local": True,
                "post_run_save_assets": True,
                "tree_writeback_enabled": True,
            },
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code == 200 and err is None and pf is not None and pf["can_start"] is True

    # 1. Successful start -> u_local_launch.json transitions pending_start -> launched
    class _FakeProc:
        def __init__(self, rc: int = 0, stdout: str = "", stderr: str = ""):
            self.returncode = rc
            self.stdout = stdout
            self.stderr = stderr

    def _fake_systemd_ok(argv, **kwargs):
        if argv and argv[0] == "systemd-run":
            return _FakeProc(0, "", "")
        if argv and argv[0] == "systemctl":
            return _FakeProc(0, "Id=x\nActiveState=active\nSubState=running\nResult=success\nExecMainStatus=0\n", "")
        return _FakeProc(0, "", "")

    mgr._runner = _fake_systemd_ok  # type: ignore[method-assign]
    started, s_err, s_code = mgr.start_run(
        {"plan_id": pf["plan_id"], "plan_hash": pf["plan_hash"], "allow_warnings": True},
    )
    assert s_code == 200 and s_err is None and started is not None
    meta_dir = Path(started["meta_dir"])
    run_dir = Path(started["run_dir"])
    gen_lock = run_dir.parent / f"{run_dir.name}.meta" / ".u-local.gen.lock"
    lctx_path = meta_dir / "u_local_launch.json"
    hook_path = meta_dir / "post_run_hook.py"
    assert gen_lock.is_file() and stat.S_IMODE(gen_lock.stat().st_mode) == 0o600
    assert lctx_path.is_file() and stat.S_IMODE(lctx_path.stat().st_mode) == 0o600
    assert hook_path.is_file()
    lctx_doc = json.loads(lctx_path.read_text(encoding="utf-8"))
    assert lctx_doc["schema"] == "u-local-launch-context-v1"
    assert lctx_doc["launch_status"] == "launched"
    assert lctx_doc["launch_cfg_digest"] in hook_path.read_text(encoding="utf-8")

    # 2. Failed systemd-run -> u_local_launch.json transitions to failed (never authorizes U-Local)
    fx2 = _build_fixture_env(tmp_path / "case_fail")
    mgr2 = fx2["mgr"]
    pf2, err2, code2 = mgr2.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {
                "start_mode": "greenfield",
                "post_run_auto_u_local": True,
                "post_run_save_assets": True,
            },
        },
        machines=fx2["machines"],
        cockpit_available=True,
    )
    assert code2 == 200 and err2 is None and pf2 is not None and pf2["can_start"] is True

    def _fake_systemd_fail(argv, **kwargs):
        return _FakeProc(1, "", "systemd-run boom")

    mgr2._runner = _fake_systemd_fail  # type: ignore[method-assign]
    started2, s_err2, s_code2 = mgr2.start_run(
        {"plan_id": pf2["plan_id"], "plan_hash": pf2["plan_hash"], "allow_warnings": True},
    )
    assert s_code2 == 500 and started2 is not None
    lctx_fail = json.loads((Path(started2["meta_dir"]) / "u_local_launch.json").read_text(encoding="utf-8"))
    assert lctx_fail["launch_status"] == "failed"

    # 3. Uncertain systemd-run (TimeoutExpired/OSError) -> launch_status == "start_unknown" (never authorizes U-Local)
    fx3 = _build_fixture_env(tmp_path / "case_unk")
    mgr3 = fx3["mgr"]
    pf3, err3, code3 = mgr3.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {
                "start_mode": "greenfield",
                "post_run_auto_u_local": True,
            },
        },
        machines=fx3["machines"],
        cockpit_available=True,
    )
    assert code3 == 200 and err3 is None and pf3 is not None and pf3["can_start"] is True

    def _fake_systemd_timeout(argv, **kwargs):
        if argv and argv[0] == "systemd-run":
            raise OSError("dbus unavailable")
        return _FakeProc(1, "", "")

    mgr3._runner = _fake_systemd_timeout  # type: ignore[method-assign]
    started3, s_err3, s_code3 = mgr3.start_run(
        {"plan_id": pf3["plan_id"], "plan_hash": pf3["plan_hash"], "allow_warnings": True},
    )
    assert s_code3 == 500 and started3 is not None
    lctx_unk = json.loads((Path(started3["meta_dir"]) / "u_local_launch.json").read_text(encoding="utf-8"))
    assert lctx_unk["launch_status"] == "start_unknown"


# ── Code Review Remediation Regression Tests (Item #426 Review Pass) ─────────


def test_item426_review_base_p1_1_4_5_and_new_p1_7_and_p2_2(tmp_path: Path) -> None:
    """Verify BASE-P1-1, BASE-P1-4, BASE-P1-5, NEW-P1-7, NEW-P2-2 on real paths."""
    from datetime import datetime, timezone
    from board.lines import enrich_gpu_machines_with_leases, load_authoritative_gpu_leases

    t_now = 1800000000.0
    dead_pid = 999999

    # BASE-P1-1: crashed run with unverified container removal (holds_gpu_lease=True, box_stopped=False)
    # MUST flow into real load_authoritative_gpu_leases + enrich_gpu_machines_with_leases!
    r_crash = tmp_path / "g2" / "gen2-crash-lease"
    p_crash = tmp_path / "state" / "gen2-crash-lease"
    _wjson(r_crash / "RUN_MANIFEST.json", {"schema": "gen2-manifest-v1", "run_id": "gen2-crash-lease", "competition": "name-that-llm", "task": "kaggle", "worker": "gpu03"})
    _wjson(r_crash / "LIVE_STATUS.json", {
        "schema": "gen2-thin-live-v1", "run_id": "gen2-crash-lease", "phase": "research", "updated_at": t_now - 30,
        "box_stopped": False, "container_id": "cid-still-there",
        "gpu_lease": {"active": True, "host": "gpu03", "gpu_index": 5, "controller_pid": dead_pid, "lease_until": t_now + 3600},
    })
    _wjson(p_crash / "RUN.json", {"run_id": "gen2-crash-lease", "phase": "research", "box_stopped": False, "writer_exited_at": t_now - 20})
    parsed_c = parse_gen2_run(r_crash, private_dir=p_crash, now=t_now)
    assert parsed_c["effective_status"] == "crashed"
    assert parsed_c["holds_gpu_lease"] is True
    assert parsed_c["box_stopped"] is False
    leases_doc = load_authoritative_gpu_leases(tmp_path / "missing-sched.json", gen2_runs=[parsed_c], now=t_now)
    assert leases_doc["active_count"] == 1
    assert leases_doc["leases"][0]["run_id"] == "gen2-crash-lease"
    assert leases_doc["leases"][0]["status"] == "crashed_lease_held"
    assert leases_doc["leases"][0]["gpu_index"] == 5
    enriched = enrich_gpu_machines_with_leases(
        [{"machine_id": "gpu03", "gpu_total": 8, "gpus": [{"index": 5}]}],
        leases_doc,
        [parsed_c],
    )
    assert enriched[0]["lease_count"] == 1
    assert enriched[0]["gpus"][0]["lease"]["run_id"] == "gen2-crash-lease"

    # BASE-P1-4: Stale LIVE_STATUS (phase=research) MUST NOT override authoritative newer BOARD + RUN sealed!
    r_seal = tmp_path / "g2" / "gen2-stale-live-sealed"
    p_seal = tmp_path / "state" / "gen2-stale-live-sealed"
    _wjson(r_seal / "RUN_MANIFEST.json", {"schema": "gen2-manifest-v1", "run_id": "gen2-stale-live-sealed", "competition": "name-that-llm", "task": "kaggle"})
    _wjson(r_seal / "LIVE_STATUS.json", {"schema": "gen2-thin-live-v1", "run_id": "gen2-stale-live-sealed", "phase": "research", "updated_at": t_now - 600, "box_stopped": False})
    _wjson(r_seal / "BOARD_SUMMARY.json", {"schema": "gen2-thin-board-v1", "run_id": "gen2-stale-live-sealed", "phase": "sealed", "heartbeat": t_now - 10, "box_stopped": True})
    _wjson(p_seal / "RUN.json", {"run_id": "gen2-stale-live-sealed", "phase": "sealed", "box_stopped": True, "writer_exited_at": t_now - 10})
    parsed_s = parse_gen2_run(r_seal, private_dir=p_seal, now=t_now)
    assert parsed_s["phase"] == "sealed"
    assert parsed_s["effective_status"] == "completed"
    assert parsed_s["lifecycle_state"] == "sealed"

    # BASE-P1-5 (Trigger 1): Legacy {"confirmed": true} WITHOUT non-empty refs -> REJECTED!
    dl_utc = "2027-01-14T23:59:00Z"
    dl_epoch = datetime(2027, 1, 14, 23, 59, 0, tzinfo=timezone.utc).timestamp()
    r_norefs = tmp_path / "fs-norefs"
    r_norefs.mkdir()
    _wjson(r_norefs / "PLATFORM_FINAL_CONFIRMATION.json", {"confirmed": True})
    res_nr = evaluate_gen2_final_selection(r_norefs, deadline_utc=dl_utc, private_dir=None, now=dl_epoch - 5 * 3600, line="kaggle")
    assert res_nr["confirmed"] is False and res_nr["status"] == "critical_6h"

    # BASE-P1-5 (Trigger 2): Missing deadline + LIVE not_applicable + BOARD critical_6h -> preserves critical_6h!
    r_dlm = tmp_path / "g2" / "gen2-dl-missing"
    _wjson(r_dlm / "RUN_MANIFEST.json", {"schema": "gen2-manifest-v1", "run_id": "gen2-dl-missing", "competition": "name-that-llm", "task": "kaggle"})
    _wjson(r_dlm / "LIVE_STATUS.json", {"schema": "gen2-thin-live-v1", "run_id": "gen2-dl-missing", "phase": "sealed", "updated_at": t_now - 5, "final_selection_status": "not_applicable"})
    _wjson(r_dlm / "BOARD_SUMMARY.json", {"schema": "gen2-thin-board-v1", "run_id": "gen2-dl-missing", "phase": "sealed", "heartbeat": t_now - 20, "final_selection_status": "critical_6h"})
    parsed_dlm = parse_gen2_run(r_dlm, private_dir=None, now=t_now)
    assert parsed_dlm["final_selection_status"] == "critical_6h"
    assert parsed_dlm["final_selection"]["deadline_missing"] is True

    # NEW-P1-7: Both confirmed with mismatched refs OR swapped account -> conflict, keeps critical_6h alert!
    r_c7 = tmp_path / "fs-c7"
    p_c7 = tmp_path / "fs-c7-priv"
    r_c7.mkdir()
    _wjson(p_c7 / "host" / "PLATFORM_FINAL_CONFIRMATION.json", {"accounts": [{"account": "a", "confirmed_refs": ["A"], "unconfirmed_seats": []}]})
    _wjson(r_c7 / "PLATFORM_FINAL_CONFIRMATION.json", {"accounts": [{"account": "a", "confirmed_refs": ["B"], "unconfirmed_seats": []}]})
    res_c7 = evaluate_gen2_final_selection(r_c7, deadline_utc=dl_utc, private_dir=p_c7, now=dl_epoch - 5 * 3600, line="kaggle")
    assert res_c7["confirmed"] is False and res_c7["confirmation_conflict"] is True and res_c7["status"] == "critical_6h"
    # Swapped account with same ref "A" -> ALSO conflict!
    _wjson(r_c7 / "PLATFORM_FINAL_CONFIRMATION.json", {"accounts": [{"account": "b", "confirmed_refs": ["A"], "unconfirmed_seats": []}]})
    res_c7_acct = evaluate_gen2_final_selection(r_c7, deadline_utc=dl_utc, private_dir=p_c7, now=dl_epoch - 5 * 3600, line="kaggle")
    assert res_c7_acct["confirmed"] is False and res_c7_acct["confirmation_conflict"] is True and res_c7_acct["status"] == "critical_6h"

    # NEW-P2-2: Empty bucket window_kind="monthly" vs top-level "daily" -> monthly wins (150000 reserve), empty bucket contributes 0 credits
    q_svc = PhanthyQuotaService(
        probe_fn=lambda: {"window_kind": "daily", "remaining_credits": 100000, "environment_quotas": {"x": {"window_kind": "monthly"}}},
        clock=lambda: t_now,
    )
    snap_q = q_svc.get_snapshot()
    assert snap_q["available"] is True and snap_q["quota_state"] == "ok"
    assert snap_q["window_kind"] == "monthly"
    assert snap_q["total_remaining_credits"] == 100000
    assert snap_q["default_reserve_credits"] == 150000
    assert snap_q["below_default_reserve"] is True
    # Without remaining_credits -> available=None, quota_state="unknown", window_kind="monthly"
    q_unk = PhanthyQuotaService(
        probe_fn=lambda: {"window_kind": "daily", "environment_quotas": {"x": {"window_kind": "monthly"}}},
        clock=lambda: t_now,
    ).get_snapshot()
    assert q_unk["available"] is None and q_unk["quota_state"] == "unknown" and q_unk["window_kind"] == "monthly"


def test_item426_review_new_p1_8_p2_3_base_p2_1_p1_9_p1_10(tmp_path: Path) -> None:
    """Verify NEW-P1-8, NEW-P2-3, BASE-P2-1, NEW-P1-9, NEW-P1-10 on real LauncherManager & BoardStateStore paths."""
    fx = _build_fixture_env(tmp_path)
    mgr = fx["mgr"]

    # BASE-P2-1: Preflight rejects string integer timeouts BEFORE generic int coercion!
    _, err_str_s, code_str_s = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"score_timeout": "300"}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code_str_s == 400 and err_str_s is not None
    _, err_str_d, code_str_d = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"delivery_timeout": "120"}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code_str_d == 400 and err_str_d is not None
    _, err_bool_s, code_bool_s = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"score_timeout": True}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code_bool_s == 400 and err_bool_s is not None

    # NEW-P1-8: Contract `eval_timeouts: {"score_timeout": 1500}` (ignoring KaggleBridge stage `timeouts: {"score_timeout": 77}`)
    kc_path = fx["task_dir"] / "kaggle_contract.json"
    kc_doc = json.loads(kc_path.read_text(encoding="utf-8"))
    kc_doc["eval_timeouts"] = {"score_timeout": 1500}
    kc_doc["timeouts"] = {"score_timeout": 77, "delivery_timeout": 11}
    kc_path.write_text(json.dumps(kc_doc), encoding="utf-8")
    pf_tmo, err_tmo, code_tmo = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"start_mode": "greenfield"}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code_tmo == 200 and err_tmo is None and pf_tmo is not None
    assert pf_tmo["launch_profile_preview"]["timing_budget"]["score_timeout"] == 1500
    assert pf_tmo["launch_profile_preview"]["timing_budget"]["delivery_timeout"] == 300
    assert pf_tmo["effective_timeouts"]["score_timeout"] == 1500
    assert pf_tmo["effective_timeouts"]["delivery_timeout"] == 300

    # NEW-P2-3: Catalog attaches actual frozen score_timeout / delivery_timeout from LAUNCH_POLICY.json on resumable_runs
    cat0 = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    ntl_t0 = next(t for t in cat0["targets"] if t["id"] == "kaggle:name-that-llm")
    assert ntl_t0["resumable_runs"], "expected at least one resumable run in fixture"
    res_rid = ntl_t0["resumable_runs"][0]["run_id"]
    res_priv = mgr.gen2_state_dir / res_rid
    lp_p = res_priv / "LAUNCH_POLICY.json"
    lp_doc = json.loads(lp_p.read_text(encoding="utf-8")) if lp_p.is_file() else {}
    lp_doc["timing_budget"] = {"score_timeout": 777, "delivery_timeout": 222}
    _wjson(lp_p, lp_doc)
    cat = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    ntl_t = next(t for t in cat["targets"] if t["id"] == "kaggle:name-that-llm")
    res_item = next((r for r in ntl_t["resumable_runs"] if r["run_id"] == res_rid), None)
    assert res_item is not None
    assert res_item["score_timeout"] == 777 and res_item["delivery_timeout"] == 222

    # NEW-P1-9: Overview summary.total_running_count uses SAME cross-gen dedup as benchmarks + independent non-Kaggle lines!
    t_now = 1800000000.0
    g2_root = tmp_path / "ov-g2"
    r_kag = g2_root / "shared-run-R1"
    _wjson(r_kag / "RUN_MANIFEST.json", {"schema": "gen2-manifest-v1", "run_id": "shared-run-R1", "competition": "name-that-llm", "task": "kaggle"})
    _wjson(r_kag / "LIVE_STATUS.json", {"schema": "gen2-thin-live-v1", "run_id": "shared-run-R1", "phase": "research", "updated_at": t_now - 10})
    r_dar = g2_root / "darvin-ppt-live-1"
    _wjson(r_dar / "RUN_MANIFEST.json", {"schema": "gen2-manifest-v1", "run_id": "darvin-ppt-live-1", "competition": "ppt322", "task": "darvin", "line": "darvin"})
    _wjson(r_dar / "LIVE_STATUS.json", {"schema": "gen2-thin-live-v1", "run_id": "darvin-ppt-live-1", "phase": "research", "updated_at": t_now - 10})
    from board.benchmarks import compute_unified_running_summary
    gen1_same = [{"run_id": "shared-run-R1", "competition": "ntl", "effective_status": "running", "last_activity_epoch": t_now - 100}]
    g2_list = [parse_gen2_run(r_kag, now=t_now), parse_gen2_run(r_dar, now=t_now)]
    # Alias dedup: ntl/shared-run-R1 + name-that-llm/shared-run-R1 = 1 Kaggle + 1 Darvin = 2 (NOT 3!)
    uni = compute_unified_running_summary(gen1_same, g2_list)
    assert uni["kaggle_running_count"] == 1
    assert uni["non_kaggle_running_count"] == 1
    assert uni["total_running_count"] == 2
    # Newer Gen 2 crashed overrides stale Gen 1 running -> 0 Kaggle + 1 Darvin = 1!
    g2_crashed = [{**g2_list[0], "effective_status": "crashed", "updated_at": t_now - 5}, g2_list[1]]
    uni2 = compute_unified_running_summary(gen1_same, g2_crashed)
    assert uni2["kaggle_running_count"] == 0
    assert uni2["non_kaggle_running_count"] == 1
    assert uni2["total_running_count"] == 1

    # NEW-P1-10: Darvin task direction=maximize vs sealed champion receipt direction=minimize -> preserves conflict & forces manual!
    from board.launcher.memory import build_target_memory_sources, resolve_memory_plan
    dar_target = {
        "id": "darvin:word_delivery",
        "slug": "word_delivery",
        "line": "darvin",
        "metric": "case_mean_score",
        "direction": 1,
        "direction_source": "contract",
        "startpoints": [
            {
                "id": "word-default",
                "kind": "darvin_default",
                "metric": "case_mean_score",
                "direction": 1,
                "t0_dev_score": 0.42,
            },
            {
                "id": "word-champ:darvin-word-r1:cand1",
                "kind": "darvin_sealed_champion",
                "round_id": "darvin-word-r1",
                "candidate_id": "cand1",
                "metric": "case_mean_score",
                "t0_dev_score": 0.88,
                "raw_direction": -1,
                "direction": None,
                "direction_source": "conflict",
                "direction_conflict": True,
                "expected_sha256": "a" * 64,
                "startpoint_path": str(tmp_path),
                "receipt_path": str(tmp_path / "rec.json"),
            },
        ],
        "trees": {},
        "briefs": [],
    }
    srcs = build_target_memory_sources(
        dar_target,
        gen2_runs=[],
        gen2_state_dir=mgr.gen2_state_dir,
        output_root=mgr.darvin_output_root,
    )
    champ_src = next(s for s in srcs if s["source_id"] == "run:darvin-word-r1")
    assert champ_src["part_details"]["delivery"]["direction"] == -1
    assert champ_src["part_details"]["delivery"]["direction_conflict"] is True
    assert champ_src["part_details"]["delivery"]["direction_status"] == "conflict"
    dar_target["memory_sources_internal"] = srcs
    mplan, merr = resolve_memory_plan(
        target=dar_target,
        startpoint=dar_target["startpoints"][0],
        start_mode="warm",
        memory_sources_req=[{"source_id": "run:darvin-word-r1", "parts": ["delivery"]}],
        memory_delivery_mode="best_selected",
    )
    assert merr is None and mplan is not None
    assert mplan["memory"]["delivery_mode"] == "manual"
    assert mplan["memory_summary"]["direction_status"] == "conflict"
    assert mplan["memory_summary"]["delivery_mode_auto_downgraded"] is True


def test_item426_review_new_p0_2_p0_4_p1_1_p1_4_and_base_p1_3_hooks(tmp_path: Path) -> None:
    """Verify NEW-P0-2, NEW-P0-4, NEW-P1-1, NEW-P1-4, BASE-P1-3 on real start_run & rendered hooks."""
    from board.tree_handoff import build_u_local_publish_recovery_cmd, render_post_run_hook_script

    fx = _build_fixture_env(tmp_path)
    mgr = fx["mgr"]
    (mgr.kaggle_repo_dir / "scripts" / "gen2_run.py").write_text("# SUPPORTS_MEMORY_V2 --profile\n", encoding="utf-8")

    # NEW-P0-2: Real start_run with explicit empty memory_sources=[] MUST write explicit_prior_mode=True to u_local_launch.json & hook CFG!
    pf, err, code = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"start_mode": "greenfield", "memory_sources": [], "post_run_auto_u_local": True},
        },
        machines=fx["machines"], cockpit_available=True,
    )
    assert code == 200 and err is None and pf is not None and pf["can_start"] is True

    class _FakeProc:
        def __init__(self, rc: int = 0, stdout: str = "", stderr: str = ""):
            self.returncode, self.stdout, self.stderr = rc, stdout, stderr

    mgr._runner = lambda argv, **kw: _FakeProc(0, "Id=x\nActiveState=active\nResult=success\nExecMainStatus=0\n", "")  # type: ignore[method-assign]
    started, s_err, s_code = mgr.start_run({"plan_id": pf["plan_id"], "plan_hash": pf["plan_hash"], "allow_warnings": True})
    assert s_code == 200 and s_err is None and started is not None
    lctx = json.loads((Path(started["meta_dir"]) / "u_local_launch.json").read_text(encoding="utf-8"))
    assert lctx["explicit_prior_mode"] is True
    hook_txt = (Path(started["meta_dir"]) / "post_run_hook.py").read_text(encoding="utf-8")
    assert '"explicit_prior_mode": true' in hook_txt

    # Legacy CFG with explicit_memory_mode=True converts faithfully to explicit_prior_mode=True
    legacy_lctx = build_u_local_launch_context({
        "run_id": "r-leg", "attempt_id": "att-1", "run_dir": str(tmp_path / "r-leg"),
        "meta_dir": str(tmp_path / "r-leg.meta/att-1"), "explicit_memory_mode": True,
    })
    assert legacy_lctx["explicit_prior_mode"] is True

    # NEW-P0-4: Recovery CLI builder passes allowed-prior-root & expected-generation-id
    rcmd = build_u_local_publish_recovery_cmd(
        python_bin=sys.executable,
        candidate_dir=tmp_path / "cand",
        launch_context_path=tmp_path / "lc.json",
        exit_fact_path=tmp_path / "ef.json",
        state_root=tmp_path / "state",
        run_dir=tmp_path / "run",
        handoff_dir=tmp_path / "meta",
        allowed_prior_root=tmp_path / "out",
        expected_generation_id="att-1:deadbeef",
    )
    assert "--allowed-prior-root" in rcmd and "--expected-generation-id" in rcmd
    assert rcmd[rcmd.index("--expected-generation-id") + 1] == "att-1:deadbeef"

    # Helper to set up a sealed run for rendered hook protocol tests
    def _prep_run(name: str, fake_tops: Path, *, explicit_prior: bool = True):
        rd = mgr.kaggle_output_root / name
        rd.mkdir(parents=True, exist_ok=True)
        md = rd.parent / f"{rd.name}.meta" / "att-p"
        md.mkdir(parents=True, exist_ok=True)
        _wjson(mgr.gen2_state_dir / name / "RUN.json", {"run_id": name, "phase": "sealed", "box_stopped": True, "writer_exited_at": 1796601000.0})
        _wjson(mgr.gen2_state_dir / name / "JUDGE.json", {"task": "kaggle", "kaggle": {"competition": "name-that-llm", "metric": "acc", "type": "type_c"}})
        mgr.trajectory_ops_dir = fake_tops
        cfg = mgr._build_post_run_cfg(
            run_id=name, run_dir=rd, meta_dir=md, attempt_id="att-p",
            unit_name=f"rsi-{name}.service", line="kaggle", target_id="kaggle:name-that-llm",
            target_name="NTL", post_run={"auto_u_local": True, "save_assets": True, "update_tree_if_uncontested": True, "notify_on_complete": True},
            tree_path=None, tree_writeback_reserved=True, python_path=sys.executable, target_slug="name-that-llm",
            prior_u_local_dirs=[], prior_sources=[], explicit_prior_mode=explicit_prior,
        )
        lc = build_u_local_launch_context(cfg, launch_status="launched")
        _wjson(md / "u_local_launch.json", lc)
        os.chmod(md / "u_local_launch.json", 0o600)
        cfg["launch_cfg_digest"] = lc["launch_cfg_digest"]
        hp = md / "post_run_hook.py"
        hp.write_text(render_post_run_hook_script(cfg), encoding="utf-8")
        return rd, md, hp

    # NEW-P1-1: Hook passes --gen-lock-timeout-sec > 60s (rem_budget - 10) AND records publish_pending=True on busy timeout!
    tops_busy = tmp_path / "tops-busy"
    (tops_busy / "trajectory_ops").mkdir(parents=True)
    (tops_busy / "trajectory_ops/__init__.py").write_text("", encoding="utf-8")
    busy_argv_out = tmp_path / "busy_argv.json"
    (tops_busy / "trajectory_ops/cli.py").write_text(
        f"""
import json, sys
from pathlib import Path
if sys.argv[1] == "capabilities":
    print(json.dumps({{
        "schema": "trajectory-ops-capabilities-v1", "cli_version": "0.2.0",
        "u_local_contract_version": "v2", "capabilities": ["u_local_shared_candidate_v2"],
        "u_local_flags": ["--no-explicit-prior-mode"],
    }}))
    raise SystemExit(0)
Path({str(busy_argv_out)!r}).write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
print(json.dumps({{
    "schema": "stage-b-u-local-v1", "u_local_contract_version": "v2",
    "status": "skipped_in_progress", "blocked_reason": "gen_lock_busy", "lock_busy": True,
    "publish_result": {{"ok": False, "status": "busy_timeout", "publish_pending": True, "error_code": "gen_lock_busy_timeout", "publish_authorized": False}},
}}))
raise SystemExit(2)
""",
        encoding="utf-8",
    )
    rd_b, md_b, hp_b = _prep_run("gen2-ntl-busy-test", tops_busy, explicit_prior=False)
    p_b = subprocess.run([sys.executable, "-B", str(hp_b)], env={**os.environ, "SERVICE_RESULT": "success", "EXIT_CODE": "exited", "EXIT_STATUS": "0"}, capture_output=True, text=True, timeout=15)
    assert p_b.returncode == 0, p_b.stderr
    b_argv = json.loads(busy_argv_out.read_text(encoding="utf-8"))
    assert "--gen-lock-timeout-sec" in b_argv
    assert float(b_argv[b_argv.index("--gen-lock-timeout-sec") + 1]) > 150.0
    assert "--no-explicit-prior-mode" in b_argv
    ef_b = json.loads((md_b / "u_local_exit.json").read_text(encoding="utf-8"))
    assert ef_b["generation_protocol"] == "shared_v2"
    rcpt_b = json.loads((md_b / "post_run_receipt.json").read_text(encoding="utf-8"))
    assert rcpt_b["publish_pending"] is True
    assert rcpt_b["summary"]["status"] == "blocked:gen_lock_busy_timeout"

    # NEW-P1-4: Capability probe crash/error (rc=1, NOT rc=2!) -> generation_protocol="unknown", MUST NOT run legacy u-local!
    tops_err = tmp_path / "tops-probe-err"
    (tops_err / "trajectory_ops").mkdir(parents=True)
    (tops_err / "trajectory_ops/__init__.py").write_text("", encoding="utf-8")
    err_called_marker = tmp_path / "err_ulocal_called.txt"
    (tops_err / "trajectory_ops/cli.py").write_text(
        f"""
import sys
from pathlib import Path
if sys.argv[1] == "capabilities":
    raise SystemExit(1)
Path({str(err_called_marker)!r}).write_text("SHOULD_NOT_RUN", encoding="utf-8")
raise SystemExit(0)
""",
        encoding="utf-8",
    )
    rd_e, md_e, hp_e = _prep_run("gen2-ntl-probe-err", tops_err)
    (rd_e / "u-local").mkdir(parents=True, exist_ok=True)
    (rd_e / "u-local/TREE_NEXT.md").write_text("# Old Intact Tree\n", encoding="utf-8")
    p_e = subprocess.run([sys.executable, "-B", str(hp_e)], env={**os.environ, "SERVICE_RESULT": "success", "EXIT_CODE": "exited", "EXIT_STATUS": "0"}, capture_output=True, text=True, timeout=15)
    assert p_e.returncode == 0, p_e.stderr
    assert not err_called_marker.exists()
    ef_e = json.loads((md_e / "u_local_exit.json").read_text(encoding="utf-8"))
    assert ef_e["generation_protocol"] == "unknown"
    rcpt_e = json.loads((md_e / "post_run_receipt.json").read_text(encoding="utf-8"))
    assert rcpt_e["summary"]["status"] == "blocked:capabilities_probe_unknown"
    assert (rd_e / "u-local/TREE_NEXT.md").read_text(encoding="utf-8") == "# Old Intact Tree\n"

    # BASE-P1-3: Legacy CLI (rc=2 on capabilities) returning degraded rc=0 MUST preserve entire intact old valid generation + revocation ledger!
    tops_deg = tmp_path / "tops-legacy-deg"
    (tops_deg / "trajectory_ops").mkdir(parents=True)
    (tops_deg / "trajectory_ops/__init__.py").write_text("", encoding="utf-8")
    (tops_deg / "trajectory_ops/cli.py").write_text(
        """
import json, sys
from pathlib import Path
if sys.argv[1] == "capabilities":
    raise SystemExit(2)
out = Path(sys.argv[sys.argv.index("--output-dir") + 1])
out.mkdir(parents=True, exist_ok=True)
rid = sys.argv[sys.argv.index("--run-id") + 1]
(out / "U_REPORT.json").write_text(json.dumps({"run_id": rid, "lane": "live", "status": "degraded"}), encoding="utf-8")
(out / "DEV_BRIEF_NEXT.md").write_text("# Degraded Fallback Brief\\n", encoding="utf-8")
raise SystemExit(0)
""",
        encoding="utf-8",
    )
    # Case A: Intact valid existing generation -> preserved 100% intact (including REVOCATION_LEDGER.jsonl)!
    rd_d1, md_d1, hp_d1 = _prep_run("gen2-ntl-deg-preserve", tops_deg)
    ul1 = rd_d1 / "u-local"
    ul1.mkdir(parents=True, exist_ok=True)
    _wjson(ul1 / "U_REPORT.json", {"run_id": "gen2-ntl-deg-preserve", "lane": "live", "status": "ok"})
    _wjson(ul1 / "PUBLISH_META.json", {"run_id": "gen2-ntl-deg-preserve", "publish_authorized": True})
    (ul1 / "TREE_NEXT.md").write_text("# Verified Old Generation Tree\n", encoding="utf-8")
    (ul1 / "DEV_BRIEF_NEXT.md").write_text("# Verified Old Generation Brief\n", encoding="utf-8")
    (ul1 / "REVOCATION_LEDGER.jsonl").write_text('{"seq":1}\n', encoding="utf-8")
    (rd_d1 / "DEV_BRIEF_NEXT.md").write_text("# Verified Old Top Brief\n", encoding="utf-8")
    p_d1 = subprocess.run([sys.executable, "-B", str(hp_d1)], env={**os.environ, "SERVICE_RESULT": "success", "EXIT_CODE": "exited", "EXIT_STATUS": "0"}, capture_output=True, text=True, timeout=15)
    assert p_d1.returncode == 0, p_d1.stderr
    ef_d1 = json.loads((md_d1 / "u_local_exit.json").read_text(encoding="utf-8"))
    assert ef_d1["generation_protocol"] == "legacy"
    assert (ul1 / "TREE_NEXT.md").read_text(encoding="utf-8") == "# Verified Old Generation Tree\n"
    assert (ul1 / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8") == "# Verified Old Generation Brief\n"
    assert (rd_d1 / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8") == "# Verified Old Top Brief\n"
    assert (ul1 / "REVOCATION_LEDGER.jsonl").read_text(encoding="utf-8") == '{"seq":1}\n'
    rcpt_d1 = json.loads((md_d1 / "post_run_receipt.json").read_text(encoding="utf-8"))
    assert rcpt_d1["preserved_existing_generation"] is True
    assert rcpt_d1["summary"]["status"] == "blocked:legacy_hook_publisher_retired"

    # Case B: No existing valid generation -> retired legacy hook fails closed without writing flat files!
    rd_d2, md_d2, hp_d2 = _prep_run("gen2-ntl-deg-empty", tops_deg)
    p_d2 = subprocess.run([sys.executable, "-B", str(hp_d2)], env={**os.environ, "SERVICE_RESULT": "success", "EXIT_CODE": "exited", "EXIT_STATUS": "0"}, capture_output=True, text=True, timeout=15)
    assert p_d2.returncode == 0, p_d2.stderr
    rcpt_d2 = json.loads((md_d2 / "post_run_receipt.json").read_text(encoding="utf-8"))
    assert rcpt_d2["summary"]["status"] == "blocked:legacy_hook_publisher_retired"
    assert not (rd_d2 / "DEV_BRIEF_NEXT.md").exists()
    assert not (md_d2 / "tree_next_handoff.json").exists()
