"""Item #467 tests: host-side read-only heterogeneous advisor, Pi Ultra 7-day tracker, and Solver/U-RSI wiring."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from integrations.ouroboros_core import advisor as adv_mod, cli as cli_mod, model_relay as mr_mod, service as sv_mod
from integrations.ouroboros_core.advisor import (
    ALLOWED_FRONTIER_MODELS,
    AdvisorError,
    MODEL_CLAUDE_FABLE_5_2,
    MODEL_CLAUDE_OPUS_5_5,
    MODEL_GEMINI_4_NEON,
    MODEL_KIMI_K3_1_PRO,
    PiUltraAuthTracker,
    ReadOnlyAdvisor,
    extract_dpop_public_fingerprint,
    resolve_advisor_proxy_url,
    validate_advisor_model,
)


def _write_auth(path: Path, *, x: str, y: str, d: str = "SECRET_PRIVATE_D_VALUE", access: str = "SECRET_ACCESS_TOK", refresh: str = "SECRET_REFRESH_TOK", expires: int = 9999999999) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "google-ai-ultra": {
            "type": "oauth",
            "access": access,
            "refresh": refresh,
            "expires": expires,
            "dpopKey": {"kty": "EC", "crv": "P-256", "x": x, "y": y, "d": d},
        }
    }
    path.write_text(json.dumps(doc), encoding="utf-8")


def _pi_json_reply(text: str, *, inp: int = 120, out: int = 45, cache_read: int = 10) -> str:
    ev = {
        "type": "message_end",
        "message": {
            "role": "assistant",
            "content": [{"type": "text", "text": text}],
            "usage": {"input": inp, "output": out, "cacheRead": cache_read, "cacheWrite": 0, "totalTokens": inp + out + cache_read},
            "stopReason": "stop",
        },
    }
    return json.dumps(ev) + "\n"


def test_frontier_chain_and_forbidden_downgrades() -> None:
    assert set(ALLOWED_FRONTIER_MODELS) == {MODEL_GEMINI_4_NEON, MODEL_CLAUDE_OPUS_5_5, MODEL_CLAUDE_FABLE_5_2, MODEL_KIMI_K3_1_PRO}
    assert validate_advisor_model("gemini") == MODEL_GEMINI_4_NEON
    assert validate_advisor_model("gemini-4-neon") == MODEL_GEMINI_4_NEON
    assert validate_advisor_model("claude") == MODEL_CLAUDE_OPUS_5_5
    assert validate_advisor_model("claude-fable-5-2") == MODEL_CLAUDE_FABLE_5_2
    assert validate_advisor_model("kimi-k3.1-pro") == MODEL_KIMI_K3_1_PRO

    for bad in ("claude-sonnet-5-5", "sonnet-5.5", "deepseek-v4.1-flash-1017", "deepseek-v4.1-flash-1214", "gemini-4-flash", "gpt-6-mini"):
        with pytest.raises(AdvisorError) as exc:
            validate_advisor_model(bad)
        assert exc.value.error_code == "advisor_downgrade_forbidden"

    for agy_id in ("agy", "antigravity", "agy-gemini-4-neon"):
        with pytest.raises(AdvisorError) as exc:
            validate_advisor_model(agy_id)
        assert exc.value.error_code == "advisor_agy_primary_forbidden"

    assert resolve_advisor_proxy_url("http://127.0.0.1:17891") == "http://127.0.0.1:17891"
    for bad_port in ("http://127.0.0.1:17890", "http://127.0.0.1:17910"):
        with pytest.raises(AdvisorError) as exc:
            resolve_advisor_proxy_url(bad_port)
        assert exc.value.error_code == "forbidden_advisor_proxy_port"


def test_dpop_public_fingerprint_7day_tracking_day6_warning_and_relogin_reset(tmp_path: Path) -> None:
    auth_path = tmp_path / "pi-agent" / "auth.json"
    state_path = tmp_path / "state" / "rsi-pi-ultra-auth-state.json"
    now = [1_797_000_000.0]
    probe_calls = [0]
    probe_resp = [(0, {"status": "ready", "provider": "google-ai-ultra"})]

    def probe() -> tuple[int, dict]:
        probe_calls[0] += 1
        return probe_resp[0]

    _write_auth(auth_path, x="PUB_X_1", y="PUB_Y_1", d="SUPER_SECRET_D_1", access="ACCESS_1", refresh="REFRESH_1")
    tracker = PiUltraAuthTracker(auth_path=auth_path, state_path=state_path, pi_bin=tmp_path / "bin/pi", probe_fn=probe, clock=lambda: now[0])

    s1 = tracker.check()
    assert s1["state"] == "ok" and s1["ready"] is True
    assert s1["elapsed_days"] == 0.0 and s1["remaining_days"] == 7.0
    assert probe_calls[0] == 1
    assert stat.S_IMODE(state_path.stat().st_mode) == 0o600

    # Ensure zero secrets written to state file
    raw_state = state_path.read_text(encoding="utf-8")
    for secret in ("SUPER_SECRET_D_1", "ACCESS_1", "REFRESH_1", "PUB_X_1", "PUB_Y_1"):
        assert secret not in raw_state

    # Cached within 60s when auth.json unchanged
    now[0] += 30.0
    s_cached = tracker.check()
    assert s_cached["cached"] is True and probe_calls[0] == 1

    # Hourly access-token refresh modifies auth.json mtime & access token, SAME (x, y) -> preserves first_seen_at!
    now[0] += 5.5 * 86400.0
    _write_auth(auth_path, x="PUB_X_1", y="PUB_Y_1", d="SUPER_SECRET_D_1", access="ACCESS_REFRESHED_2", refresh="REFRESH_1", expires=9999999999 + 3600)
    s_day5 = tracker.check()
    assert s_day5["cached"] is False
    assert s_day5["state"] == "ok"
    assert 5.49 <= s_day5["elapsed_days"] <= 5.52
    assert s_day5["first_seen_at"] == s1["first_seen_at"]

    # Day 6.1 -> expiring_soon warning
    now[0] += 0.6 * 86400.0
    s_day6 = tracker.check()
    assert s_day6["state"] == "expiring_soon" and s_day6["ready"] is True
    assert s_day6["elapsed_days"] >= 6.0 and s_day6["remaining_days"] <= 1.0

    # Day 7.2 -> hard expired (elapsed_days >= 7.0) + fallback alert recorded
    now[0] += 1.1 * 86400.0
    probe_resp[0] = (1, {"status": "invalid", "provider": "google-ai-ultra", "reason": "invalid_grant"})
    s_exp = tracker.check()
    assert s_exp["state"] == "expired" and s_exp["ready"] is False
    tracker.record_fallback_alert(reason="invalid_grant", run_id="run-123", caller="solver")

    # Boss re-logs in -> NEW dpopKey (x, y) -> auth.json change immediately invalidates cache, resets 7-day countdown, clears fallback alert!
    now[0] += 10.0  # within 60s TTL!
    _write_auth(auth_path, x="PUB_X_NEW_2", y="PUB_Y_NEW_2", d="SUPER_SECRET_D_2", access="ACCESS_NEW", refresh="REFRESH_NEW")
    probe_resp[0] = (0, {"status": "ready", "provider": "google-ai-ultra"})
    s_new = tracker.check()
    assert s_new["cached"] is False
    assert s_new["state"] == "ok" and s_new["ready"] is True
    assert s_new["elapsed_days"] == 0.0 and s_new["remaining_days"] == 7.0
    assert s_new["dpop_pub_fingerprint"] != s1["dpop_pub_fingerprint"]
    assert s_new["fallback_active"] is False and s_new["active_fallback_alert"] is None


def test_gemini_pi_ultra_primary_fallback_to_agy_and_zero_restart_recovery(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (work / "notes.txt").write_text("hello world\n", encoding="utf-8")
    auth_path = tmp_path / "pi-agent" / "auth.json"
    state_path = tmp_path / "state" / "pi-ultra.json"
    audit_log = tmp_path / "private" / "advisor-audit.jsonl"

    now = [1_797_100_000.0]
    probe_resp = [(1, {"status": "not_ready", "provider": "google-ai-ultra", "reason": "credentials_not_configured"})]
    cmds: list[tuple[list[str], dict[str, str]]] = []
    events: list[tuple[str, str]] = []
    pi_should_exhaust = [False]

    def fake_exec(cmd: list[str], cwd: Path, env: dict[str, str], timeout_sec: float) -> tuple[int, str, str]:
        cmds.append((list(cmd), dict(env)))
        if str(cmd[0]).endswith("/pi"):
            if pi_should_exhaust[0]:
                return 1, "", "HTTP 429 RESOURCE_EXHAUSTED monthly quota exceeded"
            return 0, _pi_json_reply("PI_ULTRA_REVIEW_OK", inp=200, out=60, cache_read=20), ""
        return 0, json.dumps({"result": "AGY_FALLBACK_REVIEW_OK", "usage": {"input_tokens": 150, "output_tokens": 50}}), ""

    tracker = PiUltraAuthTracker(auth_path=auth_path, state_path=state_path, pi_bin=tmp_path / "bin/pi", probe_fn=lambda: probe_resp[0], clock=lambda: now[0])
    adv = ReadOnlyAdvisor(
        workspace_root=work,
        run_id="run-467",
        max_calls_per_run=5,
        pi_bin=tmp_path / "bin/pi",
        agy_bin=tmp_path / "bin/agy",
        auth_tracker=tracker,
        audit_log=audit_log,
        on_event=lambda t, m: events.append((t, m)),
        exec_fn=fake_exec,
        clock=lambda: now[0],
    )

    # 1. Not logged in -> immediate AGY fallback via 17891, NO --effort flag, explicit alert written!
    r1 = adv.consult("Inspect notes.txt", model="gemini-4-neon", caller="solver")
    assert r1["ok"] is True
    assert r1["channel"] == "agy_fallback"
    assert r1["actual_model"] == "gemini-4-neon-high"
    assert r1["degraded"] is True
    assert r1["fallback_reason"] == "credentials_not_configured"
    assert "auth login google-ai-ultra --no-browser" in (r1["relogin_command"] or "")
    assert r1["text"] == "AGY_FALLBACK_REVIEW_OK"
    agy_cmd, agy_env = cmds[-1]
    assert "--effort" not in agy_cmd
    assert "--mode" in agy_cmd and "plan" in agy_cmd and "--sandbox" in agy_cmd
    assert "--model" in agy_cmd and "gemini-4-neon-high" in agy_cmd
    assert agy_env["http_proxy"] == "http://127.0.0.1:17891" and agy_env["https_proxy"] == "http://127.0.0.1:17891"
    assert any(t == "ADVISOR_FALLBACK" for t, _ in events)
    assert tracker.check()["fallback_active"] is True

    # 2. Boss logs in (auth.json changes) -> zero-restart automatic switch back to Pi Ultra!
    now[0] += 5.0
    _write_auth(auth_path, x="X_LIVE", y="Y_LIVE")
    probe_resp[0] = (0, {"status": "ready", "provider": "google-ai-ultra"})
    r2 = adv.consult("Inspect notes.txt again", model="gemini-4-neon", caller="u-rsi")
    assert r2["ok"] is True
    assert r2["channel"] == "pi_google_ai_ultra"
    assert r2["actual_model"] == "gemini-4-neon"
    assert r2["degraded"] is False
    assert r2["text"] == "PI_ULTRA_REVIEW_OK"
    pi_cmd, pi_env = cmds[-1]
    assert "--tools" in pi_cmd and "read,grep,find,ls" in pi_cmd
    assert "--provider" in pi_cmd and "google-ai-ultra" in pi_cmd
    assert "--thinking" in pi_cmd and "high" in pi_cmd
    assert pi_env["http_proxy"] == "http://127.0.0.1:17891"
    assert tracker.check()["fallback_active"] is False

    # 3. Monthly quota exhausted mid-call on Pi Ultra -> automatic fallback to AGY + alert!
    pi_should_exhaust[0] = True
    r3 = adv.consult("Third review", model="gemini-4-neon", caller="solver")
    assert r3["ok"] is True and r3["channel"] == "agy_fallback" and r3["degraded"] is True
    assert r3["fallback_reason"] == "pi_ultra_quota_exhausted"
    assert tracker.check()["fallback_active"] is True


def test_claude_phanthy_primary_then_agy_fallback_and_kimi_fail_closed(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    key_file = tmp_path / "phanthy-key"
    key_file.write_text("phanthy-secret-key-line\n", encoding="utf-8")
    phanthy_fail = [False]
    cmds: list[list[str]] = []

    def fake_exec(cmd: list[str], cwd: Path, env: dict[str, str], timeout_sec: float) -> tuple[int, str, str]:
        cmds.append(list(cmd))
        if str(cmd[0]).endswith("/pi"):
            if phanthy_fail[0]:
                return 1, "", "HTTP 402 insufficient credits"
            # Verify ephemeral agent dir has 0600 models.json while running
            adir = Path(cmd[cmd.index("--agent-dir") + 1])
            assert stat.S_IMODE((adir / "models.json").stat().st_mode) == 0o600
            return 0, _pi_json_reply("CLAUDE_PHANTHY_OK"), ""
        return 0, json.dumps({"result": "CLAUDE_AGY_FALLBACK_OK", "usage": {"input_tokens": 10, "output_tokens": 5}}), ""

    adv = ReadOnlyAdvisor(
        workspace_root=work,
        max_calls_per_run=2,
        pi_bin=tmp_path / "bin/pi",
        agy_bin=tmp_path / "bin/agy",
        phanthy_key_file=key_file,
        auth_tracker=PiUltraAuthTracker(auth_path=tmp_path / "auth.json", state_path=tmp_path / "st.json", probe_fn=lambda: (1, {"status": "not_ready"})),
        exec_fn=fake_exec,
    )

    r1 = adv.consult("Critique design", model="claude-fable-5-2")
    assert r1["ok"] is True and r1["channel"] == "phanthy_local_api" and r1["degraded"] is False and r1["actual_model"] == "claude-fable-5-2"
    # Ephemeral dir cleaned up immediately
    adir_used = Path(cmds[-1][cmds[-1].index("--agent-dir") + 1])
    assert not adir_used.exists()

    # Phanthy fails -> falls back to agy claude-opus-5-5-high (never sonnet!)
    phanthy_fail[0] = True
    r2 = adv.consult("Critique again", model="claude-opus-5-5")
    assert r2["ok"] is True and r2["channel"] == "agy_fallback" and r2["degraded"] is True and r2["actual_model"] == "claude-opus-5-5-high"
    assert "--effort" not in cmds[-1]

    # Call cap enforced (2/2 used)
    with pytest.raises(AdvisorError) as cap_exc:
        adv.consult("Over cap", model="claude-opus-5-5")
    assert cap_exc.value.error_code == "advisor_call_limit_exceeded"

    # Kimi unconfigured -> fails closed, never downgrades
    adv_kimi = ReadOnlyAdvisor(
        workspace_root=work,
        kimi_origin="",
        kimi_key_file="",
        auth_tracker=PiUltraAuthTracker(auth_path=tmp_path / "auth.json", state_path=tmp_path / "st2.json", probe_fn=lambda: (1, {"status": "not_ready"})),
        exec_fn=fake_exec,
    )
    with pytest.raises(AdvisorError) as kimi_exc:
        adv_kimi.consult("Review with Kimi", model="kimi-k3.1-pro")
    assert kimi_exc.value.error_code == "kimi_channel_not_configured"


def test_host_socket_solver_cli_and_workspace_isolation(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir = tmp_path / "run1"
    work = run_dir / "work"
    priv = tmp_path / "priv"
    work.mkdir(parents=True)
    priv.mkdir(parents=True)
    (work / "sub").mkdir()
    (tmp_path / "outside").mkdir()

    class _DummyEvals:
        intake_margin = 0.0
        rows = staticmethod(lambda: [])

    class _DummyAssets:
        enabled = False

    tracker = PiUltraAuthTracker(auth_path=tmp_path / "auth.json", state_path=tmp_path / "state.json", probe_fn=lambda: (0, {"status": "ready"}))
    adv = ReadOnlyAdvisor(
        workspace_root=work,
        run_id="run1",
        auth_tracker=tracker,
        pi_bin=tmp_path / "bin/pi",
        exec_fn=lambda cmd, cwd, env, t: (0, _pi_json_reply(f"READ_ONLY_AT:{cwd.name}"), ""),
    )

    # Research-offline line disables advisor (fail-closed 403)
    host_res = sv_mod.Host(run_dir, priv, _DummyEvals(), None, _DummyAssets(), 9999999999.0, 1, live=True, is_research_line=True, advisor=adv)
    assert host_res.advisor is None
    st_code, payload = host_res.http_dispatch("POST", "/v1/advisor/consult", {"prompt": "hi"})
    assert st_code == 403 and payload["error_code"] == "advisor_disabled"

    # Live Host exposes Unix socket (rsi advisor) & HTTP endpoints
    host = sv_mod.Host(run_dir, priv, _DummyEvals(), None, _DummyAssets(), 9999999999.0, 1, live=True, advisor=adv)
    sock_path = tmp_path / "host.sock"
    with mr_mod.serve(sv_mod.HostSocket(sock_path, host)):
        monkeypatch.setenv("RSI_HOST_SOCKET", str(sock_path))
        rc_st = cli_mod.main(["advisor", "status"])
        assert rc_st == 0
        st_out = json.loads(capsys.readouterr().out)
        assert st_out["ok"] is True and st_out["pi_ultra"]["ready"] is True

        rc_ok = cli_mod.main(["advisor", "consult", "Check sub", "--model", "gemini-4-neon", "--workdir", "/work/sub"])
        assert rc_ok == 0
        co_out = json.loads(capsys.readouterr().out)
        assert co_out["ok"] is True and co_out["text"] == "READ_ONLY_AT:sub" and co_out["channel"] == "pi_google_ai_ultra"

        # Escape attempt blocked
        rc_esc = cli_mod.main(["advisor", "consult", "Escape", "--workdir", "../outside"])
        assert rc_esc == 1
        esc_out = json.loads(capsys.readouterr().out)
        assert esc_out["ok"] is False and esc_out["error_code"] == "advisor_workdir_forbidden"

    # Host.status() includes lightweight non-blocking advisor snapshot
    hst = host.status()
    assert hst["advisor"]["calls_used"] == 1 and hst["advisor"]["max_calls_per_run"] == 10


def test_shared_alt_worker_budget_concurrency_and_personal_quota_protection(tmp_path: Path) -> None:
    import http.client
    import threading
    from integrations.ouroboros_core.model_budget import Pricing, RequestBudget, SharedCallBudget
    from integrations.ouroboros_core.quota_routing import POOL_PERSONAL, PhanthyQuotaCache

    work = tmp_path / "work"
    work.mkdir()
    key_file = tmp_path / "phanthy-key"
    key_file.write_text("phanthy-secret-line\n", encoding="utf-8")
    state_path = tmp_path / "alt-worker-state.json"
    adv_audit = tmp_path / "advisor-audit.jsonl"
    relay_audit = tmp_path / "model-relay.jsonl"

    credits = [5000]
    qcache = PhanthyQuotaCache(
        probe_fn=lambda: {"total_remaining_credits": credits[0], "total_credits": 10000, "window_kind": "daily"},
        ttl_sec=1.0,
    )
    shared = SharedCallBudget(
        max_calls_per_run=3,
        max_concurrent_calls=1,
        state_path=state_path,
        audit_logs=(adv_audit, relay_audit),
        route_keys=("claude-opus-5-5",),
        quota_cache=qcache,
        personal_reserve_credits=1000,
        personal_hysteresis_credits=500,
        personal_route_key="claude-opus-5-5",
    )

    entered = threading.Event()
    release_tx = threading.Event()

    class _FakeResp:
        status = 200
        def getheaders(self):
            return [("Content-Type", "application/json")]
        def getheader(self, k, d=""):
            return "application/json" if k.lower() == "content-type" else d
        def read(self):
            return json.dumps({"id": "m1", "content": [{"type": "text", "text": "ok"}], "usage": {"input_tokens": 10, "output_tokens": 5}}).encode()

    class _FakeConn:
        def close(self):
            pass

    class _BlockingTransport:
        def __init__(self, should_block: list[bool]):
            self.should_block = should_block
        def request(self, ep, body, session, timeout):
            if self.should_block[0]:
                entered.set()
                release_tx.wait(timeout=5.0)
            return _FakeConn(), _FakeResp()

    should_block = [True]
    aw_pricing = Pricing(model="claude-opus-5-5", context_window=200000, max_output_tokens=4096, input_per_million="0", output_per_million="0")
    aw_tx = _BlockingTransport(should_block)
    aw_leg = mr_mod.PoolLeg(pool=POOL_PERSONAL, transport=aw_tx, upstream_model="claude-opus-5-5", pricing=aw_pricing, account="aw", endpoint="/v1/messages")
    aw_route = mr_mod.ModelGatewayRoute(
        transport=aw_tx,
        pricing=aw_pricing,
        account="aw",
        endpoint="/v1/messages",
        role="alt_worker",
        pool_legs=(aw_leg,),
        personal_reserve_credits=1000,
        personal_hysteresis_credits=500,
        quota_cache=qcache,
        shared_budget=shared,
        caller_scope="director_only",
        director_token="tok-secret-123",
        max_calls_per_run=3,
        max_concurrent_calls=1,
    )
    bud = RequestBudget(
        tmp_path / "bud.sqlite",
        "run-shared",
        9999999999.0,
        max_requests=50,
        max_cost_usd="10",
        account="main",
        account_max_cost_usd="10",
        account_max_in_flight=4,
        max_in_flight=4,
        pricing=aw_pricing,
        alt_worker_account="aw",
        alt_worker_account_max_cost_usd="0",
    )
    relay = mr_mod.ModelRelay(tmp_path / "model.sock", aw_tx, relay_audit, budget=bud, model_gateways={"claude-opus-5-5": aw_route}, quota_cache=qcache)

    adv_exec_calls: list[list[str]] = []
    adv = ReadOnlyAdvisor(
        workspace_root=work,
        run_id="run-shared",
        shared_budget=shared,
        pi_bin=tmp_path / "bin/pi",
        agy_bin=tmp_path / "bin/agy",
        phanthy_key_file=key_file,
        audit_log=adv_audit,
        auth_tracker=PiUltraAuthTracker(auth_path=tmp_path / "auth.json", state_path=tmp_path / "pi.json", probe_fn=lambda: (0, {"status": "ready"})),
        exec_fn=lambda cmd, cwd, env, t: (adv_exec_calls.append(list(cmd)) or 0, _pi_json_reply("ADV_OK"), ""),
    )

    def _call_relay() -> int:
        conn = mr_mod.UnixHTTPConnection(tmp_path / "model.sock", timeout=5)
        try:
            conn.request(
                "POST",
                "/v1/messages",
                body=json.dumps({"model": "claude-opus-5-5", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                headers={"Content-Type": "application/json", "X-Gen2-Director-Token": "tok-secret-123"},
            )
            resp = conn.getresponse()
            resp.read()
            return resp.status
        finally:
            conn.close()

    def _wait_idle() -> None:
        import time as _t
        dl = _t.monotonic() + 2.0
        while shared.in_flight > 0 and _t.monotonic() < dl:
            _t.sleep(0.01)

    with mr_mod.serve(relay):
        # 1. Shared concurrency: while ModelRelay holds the single slot, ReadOnlyAdvisor gets 429 concurrency limit!
        relay_status = [0]
        th = threading.Thread(target=lambda: relay_status.__setitem__(0, _call_relay()))
        th.start()
        assert entered.wait(timeout=3.0)
        with pytest.raises(AdvisorError) as conc_exc:
            adv.consult("Concurrent check", model="gemini-4-neon")
        assert conc_exc.value.error_code == "advisor_concurrency_limit"
        release_tx.set()
        th.join(timeout=3.0)
        _wait_idle()
        assert relay_status[0] == 200
        assert shared.calls_used == 1
        assert adv.status()["calls_used"] == 1
        assert relay.route_call_counts()["claude-opus-5-5"] == 1

        # 2. Personal credit floor protection shared between ModelRelay and ReadOnlyAdvisor!
        credits[0] = 500  # below 1000 reserve
        qcache._cached = None  # force refresh
        with pytest.raises(AdvisorError) as q_exc:
            adv.consult("Claude when below reserve", model="claude-opus-5-5")
        assert q_exc.value.error_code == "advisor_personal_quota_paused"
        assert q_exc.value.http_status == 503
        assert len(adv_exec_calls) == 0  # Neither Phanthy nor AGY called!
        assert shared.calls_used == 1  # Local admission rejection does NOT burn call budget!

        # 3. Restore credits -> 1 advisor call + 1 relay call reaches shared cap 3/3 -> 4th call blocked on BOTH!
        credits[0] = 5000
        qcache._cached = None
        should_block[0] = False
        r_adv = adv.consult("Advisor call #2", model="claude-opus-5-5")
        assert r_adv["ok"] is True and r_adv["calls_used"] == 2
        assert _call_relay() == 200
        _wait_idle()
        assert shared.calls_used == 3

        # 4th call rejected on BOTH ModelRelay and ReadOnlyAdvisor!
        assert _call_relay() == 429
        with pytest.raises(AdvisorError) as cap_exc:
            adv.consult("Advisor call #4", model="gemini-4-neon")
        assert cap_exc.value.error_code == "advisor_call_limit_exceeded"

    # 4. --resume recovery: new SharedCallBudget restores calls_used=3 from persisted state/logs (never resets to 0!)
    resumed = SharedCallBudget(
        max_calls_per_run=3,
        max_concurrent_calls=1,
        state_path=state_path,
        audit_logs=(adv_audit, relay_audit),
        route_keys=("claude-opus-5-5",),
    )
    assert resumed.calls_used == 3


def test_resume_persistence_and_local_rejection_vs_upstream_failure_counting(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    audit_log = tmp_path / "priv" / "advisor-audit.jsonl"
    tracker = PiUltraAuthTracker(auth_path=tmp_path / "auth.json", state_path=tmp_path / "st.json", probe_fn=lambda: (0, {"status": "ready"}))

    adv = ReadOnlyAdvisor(
        workspace_root=work,
        max_calls_per_run=2,
        pi_bin=tmp_path / "bin/pi",
        audit_log=audit_log,
        auth_tracker=tracker,
        exec_fn=lambda cmd, cwd, env, t: (124, "", "timeout_after_30s"),
    )

    # Local parameter / permission / config rejections MUST NOT consume call cap
    with pytest.raises(AdvisorError):
        adv.consult("   ", model="gemini-4-neon")
    with pytest.raises(AdvisorError):
        adv.consult("Bad model", model="claude-sonnet-5-5")
    with pytest.raises(AdvisorError):
        adv.consult("Escape", model="gemini-4-neon", workdir="../outside")
    with pytest.raises(AdvisorError):
        adv.consult("Kimi unconfigured", model="kimi-k3.1-pro")
    assert adv.status()["calls_used"] == 0

    # Upstream timeout (rc=124) DOES count against hard per-run cap and does NOT fall back to AGY
    with pytest.raises(AdvisorError) as t_exc:
        adv.consult("First timeout", model="gemini-4-neon")
    assert t_exc.value.error_code == "pi_ultra_timeout"
    assert t_exc.value.retryable is True
    assert adv.status()["calls_used"] == 1

    # Simulate --resume with a brand-new ReadOnlyAdvisor sharing only audit_log -> recovers calls_used=1!
    adv_resumed = ReadOnlyAdvisor(
        workspace_root=work,
        max_calls_per_run=2,
        pi_bin=tmp_path / "bin/pi",
        audit_log=audit_log,
        auth_tracker=tracker,
        exec_fn=lambda cmd, cwd, env, t: (0, _pi_json_reply("RESUMED_OK"), ""),
    )
    assert adv_resumed.status()["calls_used"] == 1
    r2 = adv_resumed.consult("Second call after resume", model="gemini-4-neon")
    assert r2["ok"] is True and r2["calls_used"] == 2
    with pytest.raises(AdvisorError) as cap_exc:
        adv_resumed.consult("Third call exceeds cap", model="gemini-4-neon")
    assert cap_exc.value.error_code == "advisor_call_limit_exceeded"


def test_gemini_strict_agy_fallback_gating_forbids_transient_errors(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    tracker = PiUltraAuthTracker(auth_path=tmp_path / "auth.json", state_path=tmp_path / "st.json", probe_fn=lambda: (0, {"status": "ready"}))
    scenarios = [
        ((124, "", "timeout_after_60s"), "pi_ultra_timeout"),
        ((1, "", "ECONNRESET network socket hang up"), "pi_ultra_runtime_error"),
        ((1, "", "HTTP 429 Too Many Requests: per-minute rate limit, retry after 10s"), "pi_ultra_rate_limited"),
        ((1, "", "HTTP 503 Service Unavailable"), "pi_ultra_runtime_error"),
    ]
    for fake_ret, expected_code in scenarios:
        cmds: list[list[str]] = []
        adv = ReadOnlyAdvisor(
            workspace_root=work,
            max_calls_per_run=5,
            pi_bin=tmp_path / "bin/pi",
            agy_bin=tmp_path / "bin/agy",
            auth_tracker=tracker,
            exec_fn=lambda cmd, cwd, env, t, _r=fake_ret, _c=cmds: (_c.append(list(cmd)), _r)[1],
        )
        with pytest.raises(AdvisorError) as exc:
            adv.consult("Transient test", model="gemini-4-neon")
        assert exc.value.error_code == expected_code
        assert exc.value.retryable is True
        # AGY MUST NEVER have been invoked!
        assert len(cmds) == 1 and str(cmds[0][0]).endswith("/pi")
        assert tracker.check()["fallback_active"] is False


def test_7day_unrounded_hard_expiry_inference_alert_preservation_and_probe_timeout(tmp_path: Path) -> None:
    auth_path = tmp_path / "pi" / "auth.json"
    state_path = tmp_path / "state" / "pi-ultra.json"
    now = [1_797_300_000.0]
    probe_resp = [(0, {"status": "ready", "provider": "google-ai-ultra"})]
    _write_auth(auth_path, x="HARD_X1", y="HARD_Y1")

    tracker = PiUltraAuthTracker(auth_path=auth_path, state_path=state_path, pi_bin=tmp_path / "bin/pi", probe_fn=lambda: probe_resp[0], clock=lambda: now[0])
    s0 = tracker.check()
    assert s0["state"] == "ok" and s0["ready"] is True

    # 1. Transient probe timeout preserves confirmed valid state (NEVER overwrites to expired_or_unlinked!)
    probe_resp[0] = (124, {"status": "probe_timeout", "provider": "google-ai-ultra", "reason": "probe_timeout_15s", "probe_transient": True})
    s_to = tracker.check(force_refresh=True)
    assert s_to["state"] == "ok" and s_to["ready"] is True and s_to["probe_stale"] is True
    assert json.loads(state_path.read_text(encoding="utf-8"))["state"] == "ok"

    # 2. Inference-confirmed pi_ultra_auth_expired alert is NOT cleared by passive probe returning ready for SAME dpopKey!
    probe_resp[0] = (0, {"status": "ready", "provider": "google-ai-ultra"})
    tracker.record_fallback_alert(reason="pi_ultra_auth_expired", detail="HTTP 401 unauthorized", run_id="run-auth")
    s_still_alert = tracker.check(force_refresh=True)
    assert s_still_alert["fallback_active"] is True
    assert s_still_alert["active_fallback_alert"]["reason"] == "pi_ultra_auth_expired"

    # Real Pi Ultra inference success clears the alert!
    tracker.record_pi_ultra_success()
    s_rec = tracker.check(force_refresh=True)
    assert s_rec["fallback_active"] is False and s_rec["active_fallback_alert"] is None

    # 3. Unrounded threshold check: 5.9999d -> ok, 6.9999d -> expiring_soon, 7.0d -> FORCED expired even if probe returns ready!
    now[0] = s0["first_seen_at"] + 5.9999 * 86400.0
    s_59999 = tracker.check(force_refresh=True)
    assert s_59999["state"] == "ok" and s_59999["ready"] is True

    now[0] = s0["first_seen_at"] + 6.9999 * 86400.0
    s_69999 = tracker.check(force_refresh=True)
    assert s_69999["state"] == "expiring_soon" and s_69999["ready"] is True

    now[0] = s0["first_seen_at"] + 7.0 * 86400.0
    s_70 = tracker.check(force_refresh=True)
    assert s_70["state"] == "expired" and s_70["ready"] is False and s_70["remaining_days"] == 0.0

    # Same key at 7.1d stays expired -> Gemini advisor falls back to AGY and returns fresh pi_ultra_auth in same response!
    now[0] = s0["first_seen_at"] + 7.1 * 86400.0
    work = tmp_path / "work"
    work.mkdir()
    adv = ReadOnlyAdvisor(
        workspace_root=work,
        pi_bin=tmp_path / "bin/pi",
        agy_bin=tmp_path / "bin/agy",
        auth_tracker=tracker,
        clock=lambda: now[0],
        exec_fn=lambda cmd, cwd, env, t: (0, json.dumps({"result": "HARD_EXP_AGY_OK"}), ""),
    )
    res = adv.consult("Day 7 expired review", model="gemini-4-neon")
    assert res["ok"] is True and res["channel"] == "agy_fallback" and res["degraded"] is True
    assert res["pi_ultra_auth"]["state"] == "expired"
    assert res["pi_ultra_auth"]["fallback_active"] is True
    assert res["pi_ultra_auth"]["active_fallback_alert"] is not None

    # Only a NEW dpopKey (x, y) resets the 7-day window and clears the alert!
    _write_auth(auth_path, x="HARD_X2_NEW", y="HARD_Y2_NEW")
    s_reset = tracker.check()
    assert s_reset["state"] == "ok" and s_reset["ready"] is True and s_reset["remaining_days"] == 7.0
    assert s_reset["fallback_active"] is False and s_reset["active_fallback_alert"] is None


def test_shared_deadline_cli_socket_timeout_same_call_auth_refresh_and_relative_cli_workdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    work = tmp_path / "work"
    sub = work / "rel_sub"
    sub.mkdir(parents=True)
    auth_path = tmp_path / "pi" / "auth.json"
    state_path = tmp_path / "state" / "pi-ultra.json"
    _write_auth(auth_path, x="DL_X", y="DL_Y")

    # 1. Shared deadline: primary takes 20s out of 30s -> AGY gets <= 10s (NOT 30s+15s!)
    now = [1_797_400_000.0]
    probe_count = [0]
    def probe():
        probe_count[0] += 1
        return (0, {"status": "ready", "provider": "google-ai-ultra"})

    tracker = PiUltraAuthTracker(auth_path=auth_path, state_path=state_path, pi_bin=tmp_path / "bin/pi", probe_fn=probe, clock=lambda: now[0])
    timeouts_seen: list[tuple[str, float]] = []

    def fake_exec(cmd: list[str], cwd: Path, env: dict[str, str], timeout_sec: float) -> tuple[int, str, str]:
        timeouts_seen.append((Path(cmd[0]).name, timeout_sec))
        if Path(cmd[0]).name == "pi":
            now[0] += 20.0
            return 1, "", "HTTP 401 invalid_grant token expired"
        now[0] += 5.0
        return 0, json.dumps({"result": "AGY_WITHIN_DEADLINE"}), ""

    adv = ReadOnlyAdvisor(
        workspace_root=work,
        pi_bin=tmp_path / "bin/pi",
        agy_bin=tmp_path / "bin/agy",
        auth_tracker=tracker,
        exec_fn=fake_exec,
        clock=lambda: now[0],
    )
    res = adv.consult("Deadline test", model="gemini-4-neon", timeout_sec=30)
    assert res["ok"] is True and res["channel"] == "agy_fallback"
    assert timeouts_seen[0] == ("pi", 30.0)
    assert timeouts_seen[1][0] == "agy" and timeouts_seen[1][1] <= 10.0
    # Same-call pi_ultra_auth reflects new fallback alert with ZERO extra probes!
    assert res["pi_ultra_auth"]["fallback_active"] is True
    assert res["pi_ultra_auth"]["active_fallback_alert"]["reason"] == "pi_ultra_auth_expired"
    assert probe_count[0] == 1

    # Next call recovers via Pi Ultra -> same-call pi_ultra_auth immediately shows fallback_active=False with ZERO extra probes!
    adv2 = ReadOnlyAdvisor(
        workspace_root=work,
        pi_bin=tmp_path / "bin/pi",
        auth_tracker=tracker,
        exec_fn=lambda cmd, cwd, env, t: (0, _pi_json_reply("PI_RECOVERED"), ""),
        clock=lambda: now[0],
    )
    r_rec = adv2.consult("Recover test", model="gemini-4-neon", timeout_sec=30)
    assert r_rec["ok"] is True and r_rec["channel"] == "pi_google_ai_ultra"
    assert r_rec["pi_ultra_auth"]["fallback_active"] is False
    assert r_rec["pi_ultra_auth"]["last_pi_ultra_success_at"] is not None

    # 2. Primary consumes 27s of 30s -> remaining 3s < 5s -> deadline exceeded without launching AGY
    now2 = [1_797_400_500.0]
    agy_launched = [False]
    def slow_primary(cmd: list[str], cwd: Path, env: dict[str, str], timeout_sec: float):
        if Path(cmd[0]).name == "pi":
            now2[0] += 27.0
            return 1, "", "HTTP 402 quota exhausted"
        agy_launched[0] = True
        return 0, json.dumps({"result": "SHOULD_NOT_RUN"}), ""

    adv_dl = ReadOnlyAdvisor(
        workspace_root=work,
        pi_bin=tmp_path / "bin/pi",
        agy_bin=tmp_path / "bin/agy",
        auth_tracker=PiUltraAuthTracker(auth_path=auth_path, state_path=tmp_path / "st_dl.json", probe_fn=lambda: (0, {"status": "ready"}), clock=lambda: now2[0]),
        exec_fn=slow_primary,
        clock=lambda: now2[0],
    )
    with pytest.raises(AdvisorError) as dl_exc:
        adv_dl.consult("Tight deadline", model="gemini-4-neon", timeout_sec=30)
    assert dl_exc.value.error_code == "advisor_deadline_exceeded"
    assert agy_launched[0] is False
    assert adv_dl.status()["calls_used"] == 1

    # 3. CLI socket timeout strictly exceeds Host socket timeout for large --timeout (e.g., 600s)
    seen_cli_timeout: list[float] = []
    def fake_call(op: str, data: dict, *, socket_path=None, timeout: float = 60.0):
        seen_cli_timeout.append(timeout)
        return {"ok": True}
    monkeypatch.setattr(cli_mod, "call", fake_call)
    assert cli_mod.main(["advisor", "consult", "Long review", "--timeout", "600"]) == 0
    capsys.readouterr()
    assert seen_cli_timeout[-1] > adv_mod.advisor_socket_timeout_sec(600) > 600.0

    # 4. U-RSI host CLI (advisor.py main) handles relative --workdir without double-joining!
    monkeypatch.chdir(work)
    orig_init = ReadOnlyAdvisor.__init__
    def patched_init(self, *args, **kwargs):
        kwargs.setdefault("exec_fn", lambda cmd, cwd, env, t: (0, _pi_json_reply(f"REL_OK:{cwd.name}"), ""))
        kwargs["auth_tracker"] = PiUltraAuthTracker(auth_path=auth_path, state_path=tmp_path / "st_rel.json", probe_fn=lambda: (0, {"status": "ready"}))
        orig_init(self, *args, **kwargs)
    monkeypatch.setattr(ReadOnlyAdvisor, "__init__", patched_init)
    rc = adv_mod.main(["consult", "--workdir", "rel_sub", "--prompt", "Check relative path"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["text"] == "REL_OK:rel_sub"
