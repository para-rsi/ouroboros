"""Item #467 tests: 24020 Pi Google AI Ultra status service, HTTP endpoint, and launcher catalog."""

from __future__ import annotations

import contextlib
import json
import stat
import threading
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple

from board.cache import BoardStateStore
from board.config import BoardConfig
from board.pi_ultra import PiUltraStatusService
from board.server import create_server

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def _write_auth(path: Path, *, x: str, y: str, d: str = "SECRET_DPOP_D", access: str = "SECRET_ACCESS", refresh: str = "SECRET_REFRESH") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "google-ai-ultra": {
                    "type": "oauth",
                    "access": access,
                    "refresh": refresh,
                    "expires": 9999999999,
                    "dpopKey": {"kty": "EC", "crv": "P-256", "x": x, "y": y, "d": d},
                }
            }
        ),
        encoding="utf-8",
    )


def _make_config(tmp_path: Path) -> BoardConfig:
    cache = tmp_path / "cache"
    return BoardConfig(
        host="127.0.0.1",
        port=0,
        roots=[str(tmp_path / "gen1")],
        gen2_roots=[str(tmp_path / "gen2")],
        gen2_state_dir=tmp_path / "gen2_state",
        darvin_repo_dir=tmp_path / "darvin_repo",
        darvin_runs_dirs=[str(tmp_path / "darvin_runs")],
        rsi_research_dir=tmp_path / "rsi_research",
        portfolio_dir=tmp_path / "portfolio",
        competition_memory_dir=tmp_path / "memory",
        egguo_registry_path=tmp_path / "egguo_missing.json",
        benchmark_cache_path=cache / "kaggle_live.json",
        standings_history_path=cache / "history.jsonl",
        summary_cache_path=cache / "comp_summaries.json",
        run_summary_cache_path=cache / "run_summaries.json",
        harvest_jobs_path=cache / "harvest_jobs.json",
        harvest_staging_dir=cache / "harvest-staging",
        launcher_jobs_path=cache / "launcher_jobs.json",
        launcher_plans_path=cache / "launcher_plans.json",
        launcher_views_path=cache / "launcher_views.json",
        launcher_templates_path=cache / "launcher_templates.json",
        launcher_alerts_path=cache / "launcher_alerts.jsonl",
        mlebench_source_dir=tmp_path / "mle_missing",
        mlebench_data_dir=tmp_path / "mle_data_missing",
        bench_ledger_path=tmp_path / "BENCH_LEDGER.jsonl",
        kaggle_pool_path=tmp_path / "pool.json",
        shared_gpu_sched_path=tmp_path / "gpu_sched.json",
        enable_live_kaggle=False,
        enable_auto_summary=False,
        web_dir=WEB_DIR,
    )


@contextlib.contextmanager
def _running_server(cfg: BoardConfig, store: BoardStateStore) -> Iterator[Tuple[Any, str]]:
    srv = create_server(cfg, store=store)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    try:
        yield srv, f"http://127.0.0.1:{port}"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def _get_json(url: str) -> Tuple[int, Dict[str, Any], Dict[str, str]]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(urllib.request.Request(url, method="GET"), timeout=10.0) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        return resp.status, body, hdrs


def test_pi_ultra_service_ttl_mtime_invalidation_and_secret_redaction(tmp_path: Path) -> None:
    auth_path = tmp_path / "pi" / "auth.json"
    state_path = tmp_path / "state" / "rsi-pi-ultra-auth-state.json"
    now = [1_797_200_000.0]
    calls = [0]
    probe_state = [(0, {"status": "ready", "provider": "google-ai-ultra"})]

    def probe() -> Tuple[int, Dict[str, Any]]:
        calls[0] += 1
        return probe_state[0]

    _write_auth(auth_path, x="COORD_X_A", y="COORD_Y_A", d="PRIV_D_SECRET", access="ACCESS_SECRET", refresh="REFRESH_SECRET")
    svc = PiUltraStatusService(auth_path=auth_path, state_path=state_path, pi_bin=tmp_path / "bin/pi", ttl_sec=60.0, probe_fn=probe, clock=lambda: now[0])

    s1 = svc.get_snapshot()
    assert s1["ok"] is True and s1["state"] == "ok" and s1["ready"] is True
    assert s1["remaining_days"] == 7.0 and s1["cached"] is False
    assert calls[0] == 1
    assert stat.S_IMODE(state_path.stat().st_mode) == 0o600
    dumped = json.dumps(s1) + state_path.read_text(encoding="utf-8")
    for secret in ("PRIV_D_SECRET", "ACCESS_SECRET", "REFRESH_SECRET", "COORD_X_A", "COORD_Y_A"):
        assert secret not in dumped

    # Within 60s TTL -> cached
    now[0] += 20.0
    s2 = svc.get_snapshot()
    assert s2["cached"] is True and calls[0] == 1

    # Day 6.2 with hourly token refresh (same x, y) -> invalidates cache via mtime, preserves first_seen_at -> expiring_soon!
    now[0] += 6.2 * 86400.0
    _write_auth(auth_path, x="COORD_X_A", y="COORD_Y_A", access="ACCESS_REFRESHED")
    s3 = svc.get_snapshot()
    assert s3["cached"] is False and calls[0] == 2
    assert s3["state"] == "expiring_soon" and s3["elapsed_days"] >= 6.0 and s3["remaining_days"] <= 1.0

    # External fallback alert written to state file -> immediately invalidates cache!
    doc = json.loads(state_path.read_text(encoding="utf-8"))
    doc["active_fallback_alert"] = {"reason": "pi_ultra_quota_exhausted", "run_id": "run-xyz", "ts_iso": "2026-12-16T00:00:00Z"}
    state_path.write_text(json.dumps(doc), encoding="utf-8")
    now[0] += 5.0
    s4 = svc.get_snapshot()
    assert s4["cached"] is False and s4["fallback_active"] is True
    assert s4["active_fallback_alert"]["run_id"] == "run-xyz"

    # Re-login with new (x, y) -> resets 7-day window & clears alert
    now[0] += 5.0
    _write_auth(auth_path, x="COORD_X_B", y="COORD_Y_B")
    s5 = svc.get_snapshot()
    assert s5["cached"] is False and s5["state"] == "ok" and s5["remaining_days"] == 7.0
    assert s5["fallback_active"] is False and s5["active_fallback_alert"] is None


def test_http_api_status_pi_ultra_and_launcher_catalog(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    store = BoardStateStore(cfg)
    auth_path = tmp_path / "pi" / "auth.json"
    state_path = tmp_path / "state" / "pi-ultra.json"
    probe_state = [(1, {"status": "not_ready", "provider": "google-ai-ultra", "reason": "credentials_not_configured"})]

    with _running_server(cfg, store) as (srv, base):
        srv.pi_ultra_status = PiUltraStatusService(
            auth_path=auth_path,
            state_path=state_path,
            pi_bin=tmp_path / "bin/pi",
            probe_fn=lambda: probe_state[0],
        )
        # 1. Unlinked state
        code, body, hdrs = _get_json(f"{base}/api/status/pi-ultra")
        assert code == 200
        assert "no-store" in hdrs.get("cache-control", "")
        assert body["ok"] is True and body["state"] == "expired_or_unlinked" and body["ready"] is False
        assert "auth login google-ai-ultra --no-browser" in body["relogin_command"]

        # 2. Catalog exposes services.pi_ultra
        code_cat, cat, _ = _get_json(f"{base}/api/launcher/catalog")
        assert code_cat == 200
        assert cat["services"]["pi_ultra"]["state"] == "expired_or_unlinked"

        # 3. Simulate login (auth.json appears) -> immediate auto-refresh without restarting HTTP server!
        _write_auth(auth_path, x="HTTP_X", y="HTTP_Y")
        probe_state[0] = (0, {"status": "ready", "provider": "google-ai-ultra"})
        code2, body2, _ = _get_json(f"{base}/api/status/pi-ultra")
        assert code2 == 200 and body2["state"] == "ok" and body2["ready"] is True and body2["remaining_days"] > 6.9


def test_pi_ultra_board_unified_15s_hard_expiry_inference_alert_and_probe_timeout(tmp_path: Path) -> None:
    from integrations.ouroboros_core.advisor import PiUltraAuthTracker

    assert issubclass(PiUltraStatusService, PiUltraAuthTracker)

    auth_path = tmp_path / "pi" / "auth.json"
    state_path = tmp_path / "state" / "pi-ultra.json"
    now = [1_797_500_000.0]
    probe_state = [(0, {"status": "ready", "provider": "google-ai-ultra"})]
    _write_auth(auth_path, x="BRD_X1", y="BRD_Y1")

    svc = PiUltraStatusService(
        auth_path=auth_path,
        state_path=state_path,
        pi_bin=tmp_path / "bin/pi",
        probe_fn=lambda: probe_state[0],
        clock=lambda: now[0],
    )
    assert svc.timeout_sec == 15.0

    s0 = svc.get_snapshot()
    assert s0["state"] == "ok" and s0["ready"] is True

    # Transient probe timeout preserves confirmed valid state (never overwrites to expired_or_unlinked)
    probe_state[0] = (124, {"status": "probe_timeout", "provider": "google-ai-ultra", "reason": "probe_timeout_15s", "probe_transient": True})
    s_to = svc.get_snapshot(force_refresh=True)
    assert s_to["state"] == "ok" and s_to["ready"] is True and s_to["probe_stale"] is True

    # Inference-confirmed pi_ultra_auth_expired alert is NOT cleared by passive board probe for same dpopKey
    probe_state[0] = (0, {"status": "ready", "provider": "google-ai-ultra"})
    svc.record_fallback_alert(reason="pi_ultra_auth_expired", run_id="run-board-1")
    s_alert = svc.get_snapshot(force_refresh=True)
    assert s_alert["fallback_active"] is True and s_alert["active_fallback_alert"]["reason"] == "pi_ultra_auth_expired"

    # Unrounded 7.0d hard expiry forces state=expired & ready=False even when probe returns ready
    now[0] = s0["first_seen_at"] + 7.0 * 86400.0
    s_exp = svc.get_snapshot(force_refresh=True)
    assert s_exp["state"] == "expired" and s_exp["ready"] is False and s_exp["remaining_days"] == 0.0

    # New dpopKey resets 7-day window and clears alert
    _write_auth(auth_path, x="BRD_X2", y="BRD_Y2")
    s_new = svc.get_snapshot()
    assert s_new["state"] == "ok" and s_new["ready"] is True and s_new["remaining_days"] == 7.0
    assert s_new["fallback_active"] is False and s_new["active_fallback_alert"] is None
