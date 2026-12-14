"""Item #385 tests for 24020 Board quota service, pool routing catalog parity, preflight validation, and run card stats."""

from __future__ import annotations

import importlib.util
import json
import threading
import urllib.request
from pathlib import Path

import pytest

from board.cache import BoardStateStore
from board.config import BoardConfig
from board.gen2 import parse_gen2_run
from board.launcher.preflight import _resolve_pool_routing_plan
from board.quota import (
    DEFAULT_PERSONAL_RESERVE_CREDITS,
    POOL_MODEL_MAP,
    ROLE_COMPAT_MATRIX,
    PhanthyQuotaService,
    export_pool_routing_catalog,
    reject_agy_identifier,
    resolve_route_legs,
)
from board.server import ExperimentBoardHTTPServer


def test_phanthy_quota_service_singleflight_cache_and_offline_degradation(tmp_path):
    now = [1000.0]
    probe_calls = [0]
    barrier = threading.Barrier(6)

    def probe():
        probe_calls[0] += 1
        return {
            "cloud_desktop": {"remaining": 22000, "limit": 30000},
            "non_cloud": {"remaining": 5000, "limit": 5000},
            "resets_at": "2026-12-14T16:00:00Z",
        }

    svc = PhanthyQuotaService(
        ttl_sec=60.0,
        probe_fn=probe,
        clock=lambda: now[0],
        api_key_file=tmp_path / "missing-key",
    )

    results = []
    errors = []

    def worker():
        try:
            barrier.wait(timeout=3.0)
            results.append(svc.get_snapshot())
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert not errors
    assert len(results) == 6
    assert probe_calls[0] == 1  # singleflight: 6 concurrent requests -> 1 probe!
    assert all(r["available"] is True for r in results)
    assert all(r["total_remaining_credits"] == 27000 for r in results)
    assert all(r["total_limit_credits"] == 35000 for r in results)
    assert all(r["cloud_desktop"]["remaining"] == 22000 for r in results)
    assert all(r["non_cloud"]["remaining"] == 5000 for r in results)
    assert all(r["below_default_reserve"] is False for r in results)

    # Within 60s TTL -> cache hit, still 1 probe
    now[0] += 30.0
    snap2 = svc.get_snapshot()
    assert snap2["cached"] is True
    assert probe_calls[0] == 1

    # Offline degradation -> available=False, zero crash, zero secret leak
    def failing_probe():
        raise ConnectionRefusedError("8789 down")

    off_svc = PhanthyQuotaService(ttl_sec=60.0, probe_fn=failing_probe, clock=lambda: now[0])
    off = off_svc.get_snapshot()
    assert off["available"] is False
    assert off["total_remaining_credits"] is None
    assert "unreachable" in (off["error"] or "")


def test_board_quota_matrix_matches_gen2_thin_single_source_of_truth():
    """Verify 100% matrix parity between experiment-board/board/quota.py and gen2_thin/quota_routing.py."""
    qr_path = Path("/tmp/item385-wt/rsi-system-agent/integrations/gen2_thin/quota_routing.py")
    if not qr_path.is_file():
        pytest.skip("isolated rsi-system-agent worktree not present")
    import sys as _sys
    spec = importlib.util.spec_from_file_location("gen2_thin_qr_check", qr_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    _sys.modules["gen2_thin_qr_check"] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        _sys.modules.pop("gen2_thin_qr_check", None)

    assert DEFAULT_PERSONAL_RESERVE_CREDITS == mod.DEFAULT_PERSONAL_RESERVE_CREDITS
    assert POOL_MODEL_MAP == mod.POOL_MODEL_MAP
    assert ROLE_COMPAT_MATRIX == mod.ROLE_COMPAT_MATRIX


def test_pool_routing_plan_validation_subagent_subscription_and_agy_block():
    # Legal Kaggle config with subagent on personal_then_subscription
    doc, rows, errs = _resolve_pool_routing_plan(
        line="kaggle",
        resolved={
            "auth_mode": "subscription",
            "model": "gpt-6.3-astra",
            "subagent_enabled": True,
            "subagent_model": "gpt-6.2-sol",
            "subagent_route_mode": "personal_then_subscription",
            "personal_reserve_credits": 8000,
            "alt_worker_enabled": True,
            "alt_worker_model": "claude-opus-5-5",
        },
        explicit_keys=("subagent_route_mode", "personal_reserve_credits"),
    )
    assert errs == []
    assert doc["personal_reserve_credits"] == 8000
    assert doc["roles"]["subagent"]["route_mode"] == "personal_then_subscription"
    sub_row = next(r for r in rows if r["role"] == "subagent")
    assert [l["pool"] for l in sub_row["legs"]] == ["personal", "subscription"]

    # Illegal combo: deepseek subagent + subscription_only MUST fail closed
    _, _, bad_errs = _resolve_pool_routing_plan(
        line="kaggle",
        resolved={
            "auth_mode": "subscription",
            "model": "gpt-6.3-astra",
            "subagent_enabled": True,
            "subagent_model": "phanrouter-deepseek-v4.1-flash-1017",
            "subagent_route_mode": "subscription_only",
            "personal_reserve_credits": 8000,
        },
        explicit_keys=("subagent_route_mode",),
    )
    assert any("unsupported_role_model_route" in e for e in bad_errs)

    # AGY identifier MUST fail closed
    _, _, agy_errs = _resolve_pool_routing_plan(
        line="darvin",
        resolved={
            "auth_mode": "gateway",
            "model": "gpt-6.2-sol",
            "subagent_enabled": True,
            "subagent_model": "agy-pro",
            "subagent_route_mode": "personal_only",
            "judge_preset": "phanthy_gpt62_sol",
            "judge_route_mode": "personal_then_rsi",
            "personal_reserve_credits": 8000,
        },
        explicit_keys=("subagent_model",),
    )
    assert any("agy_forbidden_in_gen2" in e for e in agy_errs)
    with pytest.raises(ValueError, match="agy_forbidden_in_gen2"):
        reject_agy_identifier("antigravity-pool", "test")

    # Legacy Darvin preset phanthy_sonnet55 auto-selects personal_only when judge_route_mode not explicitly set
    doc_s, rows_s, errs_s = _resolve_pool_routing_plan(
        line="darvin",
        resolved={
            "auth_mode": "gateway",
            "model": "gpt-6.2-sol",
            "judge_preset": "phanthy_sonnet55",
            "judge_route_mode": "personal_then_rsi",
            "personal_reserve_credits": 8000,
        },
        explicit_keys=("judge_preset",),
    )
    assert errs_s == []
    assert doc_s["roles"]["visual_judge"]["route_mode"] == "personal_only"


def test_parse_gen2_run_extracts_pool_routing_and_stats(tmp_path):
    run_dir = tmp_path / "gen2-enveda-pool-01"
    run_dir.mkdir()
    (run_dir / "RUN_MANIFEST.json").write_text(
        json.dumps({
            "run_id": "gen2-enveda-pool-01",
            "competition": "enveda",
            "mode": "live",
            "pool_routing": {
                "personal_reserve_credits": 8000,
                "quota_cache_ttl_sec": 60,
                "roles": {
                    "subagent": {"model": "gpt-6.2-sol", "route_mode": "personal_then_subscription"},
                },
            },
        }),
        encoding="utf-8",
    )
    (run_dir / "COST_SUMMARY.json").write_text(
        json.dumps({
            "upstream_mode": "subscription",
            "model": "gpt-6.3-astra",
            "requests": 14,
            "usd_spent": 0.42,
            "pool_routing_stats": {
                "calls_by_pool": {"personal": 9, "subscription": 5},
                "fallbacks": 2,
                "last_fallback_reason": "quota_below_reserve",
            },
        }),
        encoding="utf-8",
    )
    (run_dir / "LIVE_STATUS.json").write_text(
        json.dumps({"run_id": "gen2-enveda-pool-01", "phase": "research"}),
        encoding="utf-8",
    )
    parsed = parse_gen2_run(run_dir)
    assert parsed["pool_routing"]["personal_reserve_credits"] == 8000
    assert parsed["pool_routing"]["roles"]["subagent"]["route_mode"] == "personal_then_subscription"
    assert parsed["pool_routing_stats"]["calls_by_pool"] == {"personal": 9, "subscription": 5}
    assert parsed["pool_routing_stats"]["fallbacks"] == 2
    assert parsed["pool_routing_stats"]["last_fallback_reason"] == "quota_below_reserve"


def test_http_api_quota_phanthy_endpoint_no_secrets(tmp_path):
    cfg = BoardConfig(
        port=0,
        gen2_roots=(str(tmp_path),),
        gen2_state_dir=str(tmp_path / "state"),
    )
    store = BoardStateStore(cfg)
    srv = ExperimentBoardHTTPServer(("127.0.0.1", 0), store, Path(__file__).resolve().parents[1] / "web")
    srv.phanthy_quota = PhanthyQuotaService(
        ttl_sec=60.0,
        probe_fn=lambda: {
            "cloud_desktop": {"remaining": 24000, "limit": 30000},
            "non_cloud": {"remaining": 5000, "limit": 5000},
            "resets_at": "2026-12-14T16:00:00Z",
        },
    )
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        port = srv.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/quota/phanthy", timeout=5.0) as resp:
            assert resp.status == 200
            assert "no-store" in (resp.headers.get("Cache-Control") or "")
            raw = resp.read().decode("utf-8")
            doc = json.loads(raw)
        assert doc["available"] is True
        assert doc["total_remaining_credits"] == 29000
        assert doc["total_limit_credits"] == 35000
        assert doc["cloud_desktop"]["remaining"] == 24000
        assert doc["non_cloud"]["remaining"] == 5000
        assert "Bearer" not in raw and "sk-" not in raw
    finally:
        srv.shutdown()
        srv.server_close()


def test_p1_8_subscription_director_fallback_gateway_not_masked():
    doc, rows, errs = _resolve_pool_routing_plan(
        line="kaggle",
        resolved={
            "auth_mode": "subscription",
            "model": "gpt-6.2-astra",
            "quota_policy": "fallback_gateway",
            "gateway_profile": "rsi-lab-kaggle-provider",
            "subagent_enabled": True,
            "subagent_model": "gpt-6.2-sol",
            "subagent_route_mode": "personal_then_rsi",
            "personal_reserve_credits": 8000,
        },
        explicit_keys=("quota_policy", "gateway_profile"),
    )
    assert errs == []
    # Director MUST NOT be forced to subscription_only when fallback_gateway is configured
    assert "director" not in doc["roles"]
    dir_row = next(r for r in rows if r["role"] == "director")
    assert dir_row["route_mode"] == "subscription_fallback_gateway"
    assert [leg["pool"] for leg in dir_row["legs"]] == ["subscription", "rsi_api"]


def test_p2_1_parse_gen2_run_real_model_relay_by_pool_by_role_schema(tmp_path):
    """Real ModelRelay writes by_pool.<pool>.requests & by_role.<role>.fallbacks (no top-level calls_by_pool)."""
    run_dir = tmp_path / "gen2-real-relay-schema"
    run_dir.mkdir()
    (run_dir / "RUN_MANIFEST.json").write_text(
        json.dumps({
            "run_id": "gen2-real-relay-schema",
            "competition": "word_docx",
            "mode": "live",
            "pool_routing": {
                "personal_reserve_credits": 8000,
                "quota_cache_ttl_sec": 60,
                "roles": {
                    "subagent": {"model": "gpt-6.2-sol", "route_mode": "personal_then_rsi"},
                },
            },
        }),
        encoding="utf-8",
    )
    (run_dir / "COST_SUMMARY.json").write_text(
        json.dumps({
            "upstream_mode": "gateway",
            "model": "deepseek-v4.1-flash-1017",
            "requests": 14,
            "usd_spent": 0.12,
            "pool_routing_stats": {
                "reserve_credits": 8000,
                "by_pool": {
                    "personal": {"requests": 8, "errors": 0, "input_tokens": 1000, "output_tokens": 200, "usd_spent": 0.0},
                    "rsi_api": {"requests": 4, "errors": 0, "input_tokens": 800, "output_tokens": 150, "usd_spent": 0.12},
                    "subscription": {"requests": 2, "errors": 0, "input_tokens": 400, "output_tokens": 80, "usd_spent": 0.0},
                },
                "by_role": {
                    "director": {
                        "route_mode": "subscription_only",
                        "active_pool": "subscription",
                        "calls_by_pool": {"subscription": 2},
                        "fallbacks": 0,
                        "last_fallback_reason": None,
                        "local_rejected": 0,
                    },
                    "subagent": {
                        "route_mode": "personal_then_rsi",
                        "active_pool": "rsi_api",
                        "calls_by_pool": {"personal": 8, "rsi_api": 4},
                        "fallbacks": 3,
                        "last_fallback_reason": "personal_http_402",
                        "local_rejected": 1,
                    },
                },
            },
        }),
        encoding="utf-8",
    )
    (run_dir / "LIVE_STATUS.json").write_text(
        json.dumps({"run_id": "gen2-real-relay-schema", "phase": "research"}),
        encoding="utf-8",
    )
    parsed = parse_gen2_run(run_dir)
    prs = parsed["pool_routing_stats"]
    assert prs["calls_by_pool"] == {"personal": 8, "rsi_api": 4, "subscription": 2}
    assert prs["fallbacks"] == 3
    assert prs["total_fallbacks"] == 3
    assert prs["last_fallback_reason"] == "personal_http_402"
    # Original real ModelRelay nested fields preserved intact
    assert prs["by_pool"]["personal"]["requests"] == 8
    assert prs["by_role"]["subagent"]["local_rejected"] == 1


def test_p2_2_legacy_judge_presets_preview_profile_cli_consistent(tmp_path):
    """gpu03_ds1017 -> rsi_only and phanthy_sonnet55 -> personal_only stay consistent across preview, profile, and CLI."""
    from board.launcher.host import LauncherHostMixin

    class _DummyHost(LauncherHostMixin):
        def __init__(self, secrets_dir):
            self.secrets_dir = secrets_dir
            self.phanthy_api_key_file = secrets_dir / "phanthy-api-key"

    sec_dir = tmp_path / "secrets"
    sec_dir.mkdir()
    (sec_dir / "phanthy-api-key").write_text("k\n", encoding="utf-8")
    (sec_dir / "rsi-research-provider.env").write_text("RSI_MODEL_BASE_URL=http://172.28.4.3:4000\n", encoding="utf-8")
    fake_runner = tmp_path / "darvin_service_runner.py"
    fake_runner.write_text("# supports --judge-route-mode and pool_routing\n", encoding="utf-8")
    host = _DummyHost(sec_dir)

    for preset, expected_mode in (("gpu03_ds1017", "rsi_only"), ("phanthy_sonnet55", "personal_only")):
        resolved = {
            "auth_mode": "subscription",
            "model": "gpt-6.3-astra",
            "judge_preset": preset,
            "judge_route_mode": "personal_then_rsi",  # default before resolution
            "personal_reserve_credits": 8000,
        }
        pr_doc, pr_rows, pr_errs = _resolve_pool_routing_plan(
            line="darvin",
            resolved=resolved,
            explicit_keys=("judge_preset",),
        )
        assert pr_errs == []
        assert pr_doc["roles"]["visual_judge"]["route_mode"] == expected_mode
        # Sync back as preflight() does
        resolved["judge_route_mode"] = pr_doc["roles"]["visual_judge"]["route_mode"]
        # Re-evaluating without explicit_keys (like legacy callers) also stays identical!
        pr_doc2, _, pr_errs2 = _resolve_pool_routing_plan(line="darvin", resolved=resolved)
        assert pr_errs2 == []
        assert pr_doc2["roles"]["visual_judge"]["route_mode"] == expected_mode
        # CLI extra argv emits the exact same --judge-route-mode
        extra = host._build_runner_extra_argv(
            target={"line": "darvin", "runner_kind": "darvin_word_delivery_gen2", "script_path": str(fake_runner)},
            startpoint={},
            resume_target=None,
            resolved=resolved,
        )
        idx = extra.index("--judge-route-mode")
        assert extra[idx + 1] == expected_mode


def test_monthly_pool_1050k_window_kind_150k_default_and_daily_pacing(tmp_path):
    from datetime import datetime, timedelta, timezone
    from board.quota import MAX_PERSONAL_RESERVE_CREDITS, default_reserve_for_window

    assert MAX_PERSONAL_RESERVE_CREDITS == 1_050_000
    assert default_reserve_for_window("monthly") == 150_000
    assert default_reserve_for_window("daily") == 8_000
    assert default_reserve_for_window(None) == 8_000

    cst = timezone(timedelta(hours=8))
    now = [datetime(2026, 12, 14, 18, 25, 0, tzinfo=cst).timestamp()]
    cd_rem = [661_079]
    svc = PhanthyQuotaService(
        ttl_sec=60.0,
        clock=lambda: now[0],
        pacing_state_path=tmp_path / "board-pacing.json",
        probe_fn=lambda: {
            "environment_quotas": {
                "cloud_desktop": {
                    "window_kind": "monthly",
                    "used_credits": 900_000 - cd_rem[0],
                    "remaining_credits": cd_rem[0],
                    "total_credits": 900_000,
                    "resets_at": "2026-12-31T16:00:00.000Z",
                },
                "non_cloud": {
                    "window_kind": "monthly",
                    "used_credits": 7_424,
                    "remaining_credits": 142_576,
                    "total_credits": 150_000,
                    "resets_at": "2026-12-31T16:00:00.000Z",
                },
            }
        },
    )
    snap = svc.get_snapshot()
    assert snap["available"] is True
    assert snap["window_kind"] == "monthly"
    assert snap["total_credits"] == 1_050_000
    assert snap["total_limit_credits"] == 1_050_000
    assert snap["total_remaining_credits"] == 803_655
    assert snap["default_reserve_credits"] == 150_000
    assert snap["below_default_reserve"] is False
    assert snap["cloud_desktop"]["window_kind"] == "monthly"
    assert snap["non_cloud"]["window_kind"] == "monthly"
    assert snap["resets_at"] == "2026-12-31T16:00:00.000Z"
    assert snap["daily_pacing"]["enabled"] is True
    assert snap["daily_pacing"]["in_sprint"] is False
    assert snap["daily_pacing"]["days_left"] == 18
    assert snap["daily_pacing"]["daily_soft_cap"] == int((803_655 / 18) * 1.5)
    assert snap["daily_pacing"]["today_spent"] == 0

    # Preflight accepts 150,000 and 1,050,000, rejects 1,050,001
    doc_150k, _, errs_150k = _resolve_pool_routing_plan(
        line="darvin",
        resolved={
            "auth_mode": "subscription",
            "model": "gpt-6.3-astra",
            "judge_preset": "phanthy_gpt62_sol",
            "judge_route_mode": "personal_then_rsi",
            "personal_reserve_credits": 150_000,
        },
        explicit_keys=("personal_reserve_credits",),
    )
    assert errs_150k == []
    assert doc_150k["personal_reserve_credits"] == 150_000
    assert doc_150k["monthly_daily_pacing_enabled"] is True
    assert doc_150k["monthly_daily_pacing_multiplier"] == pytest.approx(1.5)
    assert doc_150k["monthly_sprint_days"] == 5

    _, _, errs_over = _resolve_pool_routing_plan(
        line="kaggle",
        resolved={"auth_mode": "subscription", "model": "gpt-6.2-astra", "personal_reserve_credits": 1_050_001},
        explicit_keys=("personal_reserve_credits",),
    )
    assert any("personal_reserve_credits_out_of_range" in e for e in errs_over)

    # Exported catalog dynamically uses 150,000 for monthly and 8,000 for daily
    cat_m = export_pool_routing_catalog(window_kind="monthly")
    cat_d = export_pool_routing_catalog(window_kind="daily")
    assert cat_m["default_reserve_credits"] == 150_000
    assert cat_m["max_reserve_credits"] == 1_050_000
    assert cat_d["default_reserve_credits"] == 8_000

    # Offline snapshot does NOT fabricate 35,000
    off_svc = PhanthyQuotaService(ttl_sec=60.0, probe_fn=lambda: (_ for _ in ()).throw(OSError("down")))
    off_snap = off_svc.get_snapshot()
    assert off_snap["available"] is False
    assert off_snap["total_credits"] is None
    assert off_snap["total_limit_credits"] is None
    assert off_snap["window_kind"] is None
    assert off_snap["daily_pacing"] is None


