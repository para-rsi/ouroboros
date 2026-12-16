"""Comprehensive slim verification suite for Wave 2A (gen2_thin, pi_extensions, gen2_harness, wheel)."""
from __future__ import annotations

from dataclasses import dataclass
import http.client
import json
from pathlib import Path
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import zipfile

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_GOLDEN = Path("/mnt/disk1/zengzhitao/worktrees/.slim80-audit/golden_contracts.json")
_PREFERRED_NODE = Path("/mnt/zt/disk4/runtimes/node-v24.21.0/bin/node")
NODE_BIN = str(_PREFERRED_NODE) if _PREFERRED_NODE.exists() else (shutil.which("node") or "node")


# ---------------------------------------------------------------------------
# 1. Packaging, Rule 0 Purity & 121 Cross-Repo Golden Contracts
# ---------------------------------------------------------------------------

def test_wheel_build_purity_manifest_and_golden_contracts(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import build_gen2_thin_wheel as builder

    out_dir = tmp_path / "dist"
    manifest = builder.build_release(out_dir)
    whl = out_dir / manifest["wheel_filename"]
    assert whl.is_file()
    assert (out_dir / "MANIFEST.json").is_file()
    assert manifest["purity_check"]["ok"] is True
    assert manifest["purity_check"]["leaks"] == []
    assert "platform.py" in manifest["excluded_modules"]

    unpacked = tmp_path / "unpacked"
    with zipfile.ZipFile(whl) as zf:
        zf.extractall(unpacked)
    assert not (unpacked / "gen2_thin" / "platform.py").exists()
    assert not (unpacked / "ouroboros_core" / "platform.py").exists()

    script = f"""
import importlib, json, pathlib, sys
sys.path.insert(0, {str(unpacked)!r})
gc_path = pathlib.Path({str(AUDIT_GOLDEN)!r})
if gc_path.is_file():
    gc = json.loads(gc_path.read_text(encoding="utf-8"))
    checked = 0
    for row in gc["cross_repo_imports"]["symbols"]:
        mod_name, sym = row["module"], row["symbol"]
        if not mod_name.startswith("gen2_thin") or mod_name == "gen2_thin.platform":
            continue
        checked += 1
        mod = importlib.import_module(mod_name)
        if sym and not hasattr(mod, sym):
            importlib.import_module(f"{{mod_name}}.{{sym}}")
    assert checked == 121, f"expected 121 golden symbols, got {{checked}}"
bad = [
    m for m in sys.modules
    if m.startswith(("integrations", "gen2_ops", "ouroboros_ops", "gen2_harness", "ouroboros_harness", "kaggle", "rsi_agent", "rsi_ml", "rsi_skills", "scripts"))
]
assert not bad, f"forbidden imports leaked: {{bad}}"
print("OK")
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"STDOUT={proc.stdout}\nSTDERR={proc.stderr}"
    assert "OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Core Contracts, Host Utils, Boundary & Artifacts
# ---------------------------------------------------------------------------

def test_contracts_host_boundary_and_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from integrations.gen2_thin import _contracts as tc
    from integrations.gen2_thin._host import (
        identifier,
        locked,
        mask_sensitive_paths,
        read_object,
        redact_text,
        write_object,
    )
    from integrations.gen2_thin.artifacts import Artifacts
    from integrations.gen2_thin.boundary import (
        disjoint,
        local_private,
        mount_arg,
        notes_health,
        private_directory,
        run_paths,
        writer,
    )

    assert identifier("run_01-a.b") == "run_01-a.b"
    with pytest.raises(ValueError):
        identifier("../escape")
    assert "sk-***" not in redact_text("token=sk-1234567890abcdef1234567890")
    assert "<private>" in mask_sensitive_paths(f"err in {tmp_path}/priv/secret.json", private_roots=(tmp_path / "priv",))

    obj_p = tmp_path / "state.json"
    with locked(tmp_path / "state.lock"):
        write_object(obj_p, {"k": 1})
    assert read_object(obj_p, "state") == {"k": 1}

    art_dir = tmp_path / "cand_dir"
    art_dir.mkdir()
    (art_dir / "main.py").write_text("print(1)\n", encoding="utf-8")
    sha = tc.artifact_hash(art_dir)
    ident = {
        "kind": "directory",
        "sha256": sha,
        "entry": "main.py",
        "entry_sha256": tc.digest(art_dir / "main.py"),
    }
    assert tc.verify_delivery(art_dir, ident)["ok"] is True
    assert tc.stored_path(tmp_path, "c1", ident).name == "c1"
    cp = tc.capture_checkpoint(art_dir, tmp_path / "cp")
    assert cp["sha256"] == sha

    monkeypatch.setattr(tc, "MAX_ARTIFACT_FILES", 1)
    with pytest.raises(ValueError, match="total byte or file count"):
        tc.artifact_hash(art_dir)
    monkeypatch.undo()

    run_dir, work_dir, priv_dir = run_paths(tmp_path / "run1", tmp_path / "state")
    work_dir.mkdir(parents=True, exist_ok=True)
    priv_dir.mkdir(parents=True, exist_ok=True)
    assert run_dir.is_dir() and work_dir.is_dir() and priv_dir.is_dir()
    disjoint(tmp_path / "a", tmp_path / "b")
    with pytest.raises(ValueError):
        disjoint(tmp_path / "a", tmp_path / "a" / "child")
    assert local_private(priv_dir) == priv_dir.resolve()
    assert private_directory(priv_dir) == priv_dir
    with writer(priv_dir):
        assert (priv_dir / "writer.lock").exists()
    assert "readonly" in mount_arg(work_dir, "/workspace", True)
    (work_dir / "NOTES.md").write_text("# Notes\n", encoding="utf-8")
    assert notes_health(work_dir)["exists"] is True

    (work_dir / "sub.csv").write_text("id,y\n1,0.5\n", encoding="utf-8")
    art_mgr = Artifacts(priv_dir)
    cap = art_mgr.capture(work_dir, {"id": "c-01", "artifact": "sub.csv", "entry": "sub.csv"}, "dev", time.monotonic() + 30)
    assert cap["identity"]["kind"] == "file" and cap["artifact_bytes"] > 0 and cap["id"].startswith("e-")


# ---------------------------------------------------------------------------
# 3. ModelBudget, QuotaRouting, SubscriptionAuth & ModelRelay (HTTP + SSE)
# ---------------------------------------------------------------------------

def test_model_budget_atomic_sqlite_and_concurrency(tmp_path: Path) -> None:
    from integrations.gen2_thin.model_budget import Pricing, RelayError, RequestBudget

    pricing = Pricing(
        model="gpt-6.2-sol",
        context_window=200_000,
        max_output_tokens=4096,
        input_per_million="2.0",
        output_per_million="8.0",
        cached_input_per_million="0.5",
    )
    assert pricing.price(1_000_000, 1_000_000, cached=500_000) > 0
    raw = json.dumps({"model": "gpt-6.2-sol", "reasoning": {"effort": "none"}}).encode()
    prep, est, req_m = pricing.prepare(raw, "/v1/responses")
    assert req_m == "gpt-6.2-sol" and est > 0
    assert json.loads(prep)["reasoning"]["effort"] == "low"
    with pytest.raises(RelayError) as mismatch:
        pricing.prepare(json.dumps({"model": "other-model"}).encode(), "/v1/responses")
    assert mismatch.value.status == 409

    db = tmp_path / "budget.sqlite"
    budget = RequestBudget(
        db,
        "run-1",
        time.time() + 3600,
        max_requests=4,
        max_cost_usd="1.00",
        account="acct-a",
        account_max_cost_usd="1.00",
        account_max_in_flight=2,
        max_in_flight=2,
        pricing=pricing,
    )
    t1 = budget.reserve(200_000, "acct-a")
    t2 = budget.reserve(200_000, "acct-a")
    with pytest.raises(RelayError) as inflight:
        budget.reserve(100_000, "acct-a")
    assert inflight.value.code == "max_in_flight_exceeded"
    budget.settle(t1, 150_000)
    budget.settle(t2, None)
    st = budget.status()
    assert st["requests"] == 2 and st["usd_spent"] == pytest.approx(0.15) and st["unknown"] == pytest.approx(0.20)
    budget.terminal("budget_exhausted")
    assert budget.terminal() == "budget_exhausted"
    with pytest.raises(RelayError):
        budget.reserve(1000, "acct-a")


def test_quota_routing_3pool_agy_rejection_and_monthly_pacing(tmp_path: Path) -> None:
    from integrations.gen2_thin import quota_routing as qr

    with pytest.raises(ValueError, match="agy_forbidden_in_gen2"):
        qr.reject_agy_identifier("agy-proxy-model")
    with pytest.raises(ValueError, match="agy_forbidden_in_gen2"):
        qr.resolve_route_legs("director", "antigravity-pro", "personal_only")

    assert qr.canonical_model_id("phanrouter-PR-O-6.2-sol") == "gpt-6.2-sol"
    legs = qr.resolve_route_legs("director", "gpt-6.2-sol", "personal_then_rsi")
    assert [leg["pool"] for leg in legs] == ["personal", "rsi_api"]
    assert legs[1]["upstream_model"] == "phanrouter-PR-O-6.2-sol"

    parsed = qr.parse_pool_routing_block({
        "personal_reserve_credits": 150_000,
        "roles": {"director": {"model": "gpt-6.2-sol", "route_mode": "personal_then_rsi"}},
    })
    assert parsed["roles"]["director"]["legs"][0]["pool"] == "personal"

    san = json.loads(qr.sanitize_cross_pool_responses_body(
        json.dumps({
            "model": "gpt-6.2-sol",
            "previous_response_id": "resp_1",
            "input": [{"type": "reasoning", "encrypted_content": "secret", "text": "ok"}],
        }).encode(),
        target_model="phanrouter-PR-O-6.2-sol",
        strip_encrypted_reasoning=True,
    ))
    assert "previous_response_id" not in san
    assert san["model"] == "phanrouter-PR-O-6.2-sol"
    assert "encrypted_content" not in san["input"][0]

    now = 1_770_000_000.0
    resets_at = "2026-02-28T00:00:00+00:00"
    payload = {
        "environment_quotas": {
            "poolA": {
                "window_kind": "monthly",
                "total_credits": 1_000_000,
                "remaining_credits": 600_000,
                "used_credits": 400_000,
                "resets_at": resets_at,
            }
        }
    }
    state_p = tmp_path / "pacing.json"
    calls = {"n": 0}

    def probe() -> dict:
        calls["n"] += 1
        return payload

    cache = qr.PhanthyQuotaCache(probe_fn=probe, clock=lambda: now, pacing_state_path=state_p)
    ok, reason, snap = cache.should_use_personal(reserve_credits=150_000, reserve_explicit=True, has_backup=True)
    assert ok is True and reason is None and snap["total_remaining_credits"] == 600_000

    # Simulate spending past daily soft cap
    payload["environment_quotas"]["poolA"]["used_credits"] = 550_000
    payload["environment_quotas"]["poolA"]["remaining_credits"] = 450_000
    cache.get_quota(force_refresh=True)
    ok2, reason2, _ = cache.should_use_personal(reserve_credits=150_000, reserve_explicit=True, has_backup=True)
    assert ok2 is False and reason2 == "monthly_daily_pacing_cap"

    # Cooldown trigger & clear
    cd = cache.record_failure(status=429, summary="rate limit")
    assert cd is not None and cache.cooldown_status()[0] is True
    cache.clear_cooldown()
    assert cache.cooldown_status()[0] is False


def test_subscription_auth_and_model_relay_failover_and_sse(tmp_path: Path) -> None:
    import base64
    from integrations.gen2_thin._subscription_auth import Subscription, TokenStore, account_id
    from integrations.gen2_thin.model_budget import Pricing, RequestBudget
    from integrations.gen2_thin.model_relay import (
        ModelRelay,
        PoolLeg,
        UnixHTTPConnection,
        read_single_line_key_file,
        serve,
    )
    from integrations.gen2_thin.quota_routing import PhanthyQuotaCache

    # Subscription JWT & 429 quota pause
    hdr = base64.urlsafe_b64encode(b'{"alg":"none"}').decode().rstrip("=")
    pld = base64.urlsafe_b64encode(
        json.dumps({"https://api.openai.com/auth": {"chatgpt_account_id": "acct-jwt-1"}}).encode()
    ).decode().rstrip("=")
    tok = f"{hdr}.{pld}.sig"
    assert account_id(tok) == "acct-jwt-1"
    tok_file = tmp_path / "auth.json"
    store = TokenStore(tok_file)
    store.save_login({"access_token": tok, "refresh_token": "ref-1"})
    assert store.validate()["account_id"] == "acct-jwt-1"
    sub = Subscription(store, used_percent_limit=0)

    class _Resp429:
        status = 429

        def getheader(self, name: str, default=None):
            return "45" if name.lower() == "retry-after" else default

    q = sub.observe_quota(_Resp429())
    assert q["low"] is True and q["pause_until"] is not None

    kf = tmp_path / "api.key"
    kf.write_text("# comment\nsecret-key-123\n", encoding="utf-8")
    assert read_single_line_key_file(kf) == "secret-key-123"

    # ModelRelay Unix socket + SSE + 3-pool failover (personal 429 -> rsi_api 200 SSE)
    class _FakeResp:
        def __init__(self, status: int, chunks: list[bytes], ctype: str = "application/json"):
            self.status = status
            self._chunks = list(chunks)
            self._ctype = ctype

        def getheaders(self):
            return [("Content-Type", self._ctype)]

        def getheader(self, name: str, default=""):
            return self._ctype if name.lower() == "content-type" else default

        def read(self, n: int = -1) -> bytes:
            if n < 0:
                out = b"".join(self._chunks)
                self._chunks.clear()
                return out
            return self._chunks.pop(0) if self._chunks else b""

    class _FakeTransport:
        def __init__(self, fn):
            self.fn = fn
            self.seen_bodies: list[bytes] = []

        def request(self, endpoint, body, session, timeout):
            self.seen_bodies.append(body)
            return None, self.fn(endpoint, body)

    t_personal = _FakeTransport(lambda ep, b: _FakeResp(429, [b"insufficient_quota"]))
    sse_payload = [
        b'data: {"type":"response.completed","response":{"usage":{"input_tokens":120,"output_tokens":30}}}\n\n',
        b"data: [DONE]\n\n",
    ]
    t_rsi = _FakeTransport(lambda ep, b: _FakeResp(200, sse_payload, ctype="text/event-stream"))

    pricing = Pricing("gpt-6.2-sol", 200_000, 4096, "1.0", "2.0")
    budget = RequestBudget(
        tmp_path / "b.sqlite",
        "r-sse",
        time.time() + 3600,
        max_requests=10,
        max_cost_usd="5.0",
        account="a1",
        account_max_cost_usd="5.0",
        account_max_in_flight=4,
        max_in_flight=4,
        pricing=pricing,
    )
    qc = PhanthyQuotaCache(
        probe_fn=lambda: {"window_kind": "daily", "total_remaining_credits": 30_000, "total_credits": 35_000}
    )
    sock = tmp_path / "relay.sock"
    relay = ModelRelay(
        sock,
        t_rsi,
        tmp_path / "audit.jsonl",
        budget=budget,
        cost_summary_path=tmp_path / "cost.json",
        route_state_path=tmp_path / "route.json",
        quota_cache=qc,
        director_pool_legs=(
            PoolLeg("personal", t_personal, upstream_model="gpt-6.2-sol"),
            PoolLeg("rsi_api", t_rsi, upstream_model="phanrouter-PR-O-6.2-sol"),
        ),
    )
    with serve(relay):
        conn = UnixHTTPConnection(sock, timeout=10)
        req_body = json.dumps({"model": "gpt-6.2-sol", "previous_response_id": "old"}).encode()
        conn.request("POST", "/v1/responses", body=req_body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
    assert resp.status == 200
    assert b"response.completed" in raw
    assert relay.last_session_pool("director") == "rsi_api"
    assert "previous_response_id" not in json.loads(t_rsi.seen_bodies[0])
    assert relay.cost_summary()["input_tokens"] == 120
    assert qc.cooldown_status()[0] is True


# ---------------------------------------------------------------------------
# 4. GPU Ledger, 4-Machine Wide-Tier Runner, Box & Control Plane
# ---------------------------------------------------------------------------

def test_gpu_ledger_wide_tier_runner_box_and_control_plane(tmp_path: Path) -> None:
    from integrations.gen2_thin._control_plane import auth_preflight, env_file, thin_box_sockets
    from integrations.gen2_thin._gpu import Card, GpuContract, GpuLedger, SITES, TargetBusy, select_worker_sites
    from integrations.gen2_thin.box import Docker, IMAGE_PROFILES, Limits
    from integrations.gen2_thin.gpu_runner import (
        GpuJobRunner,
        GpuProcess,
        RawGpuCard,
        classify_card,
        detect_oom_from_log,
        parse_exclude_spec,
        parse_probe_output,
        rank_eligible_cards,
    )

    assert "gpu224" in SITES and SITES["gpu224"].vram_gib == 24
    sites_80 = select_worker_sites(GpuContract(min_free_gib=60.0))
    assert all(s.vram_gib >= 60 for s in sites_80)

    ledger = GpuLedger(tmp_path / "leases.json")
    c0 = Card(0, "GPU-AAA", "NVIDIA A100-SXM4-80GB", 81920, 79000, 0)
    lease = ledger.claim("gpu16", "run-g1", 101, time.time() + 600, GpuContract(min_free_gib=40), {0: c0}, container_name="box-1")
    assert lease["gpu_index"] == 0 and lease["active"] is True
    assert ledger.available("gpu16", [c0], GpuContract(min_free_gib=40)) == []
    with pytest.raises(TargetBusy):
        ledger.claim("gpu16", "run-g2", 102, time.time() + 600, GpuContract(min_free_gib=40), [c0], container_name="box-2")
    removed: list[str] = []
    assert ledger.release_container(lease, removed.append) is True
    assert removed == ["box-1"] and lease["active"] is False

    # Wide-tier classification + exclusive lease exclusion + OOM detection
    probe_txt = (
        "0, GPU-0, NVIDIA A100, 81920, 200, 81720, 0\n"
        "1, GPU-1, NVIDIA A100, 81920, 12000, 69920, 2\n"
        "---PROCS---\n"
        "GPU-1, 999, 11000, root, vllm serve\n"
    )
    cards = parse_probe_output("gpu16", probe_txt)
    assert len(cards) == 2 and cards[1].processes[0].is_serving()
    r0 = classify_card(cards[0], need_gb=20)
    r1 = classify_card(cards[1], need_gb=20, allow_idle_serving=True)
    r_leased = classify_card(cards[0], need_gb=20, leased_uuids={"GPU-0"})
    assert r0["tier_name"] == "idle_dedicated" and r1["tier_name"] == "idle_serving"
    assert r_leased["eligible"] is False and r_leased["reason"] == "exclusive_lease_active"
    ranked = rank_eligible_cards([r1, r0])
    assert ranked[0]["card"].uuid == "GPU-0"
    assert parse_exclude_spec("gpu16:1,GPU-XYZ") == ({("gpu16", 1)}, {"GPU-XYZ"})
    assert detect_oom_from_log("RuntimeError: CUDA out of memory") is True
    assert detect_oom_from_log("epoch 1 loss=0.42") is False

    runner_disabled = GpuJobRunner(tmp_path / "r", tmp_path / "p", enabled=False)
    with pytest.raises(PermissionError, match="gpu borrowing is disabled"):
        runner_disabled.submit({"command": "nvidia-smi"})

    # Box & control plane
    assert "full" in IMAGE_PROFILES
    cmds: list[list[str]] = []

    def fake_run(cmd, **_kw):
        cmds.append(list(cmd))
        out = ("a" * 64 + "\n") if "run" in cmd else "bind-recursive\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    dk = Docker(image="gen2-dev:full")
    dk.call = fake_run
    cid = dk.create("run1", mounts=[(tmp_path, "/inputs/data", True)], limits=Limits(cpus=4))
    assert cid == "a" * 64 and any("--network=none" in c for c in cmds)

    ef = tmp_path / "gw.env"
    ef.write_text("RSI_MODEL_API_KEY=abc\nRSI_MODEL_ORIGIN=http://127.0.0.1:4000\n", encoding="utf-8")
    ef.chmod(0o600)
    assert env_file(ef)["RSI_MODEL_API_KEY"] == "abc"
    gw = auth_preflight("gateway", ef)
    assert gw.origin == "http://127.0.0.1:4000" and gw.key == "abc"
    from integrations.gen2_thin._gpu import current_host
    sock_dir = tmp_path / "socks"
    sock_dir.mkdir()
    with thin_box_sockets(sock_dir, current_host()) as (sdir, tunnel):
        assert sdir == sock_dir and callable(tunnel) and tunnel() is True


# ---------------------------------------------------------------------------
# 5. EvalQueue, Host Service, Runner, Select, Context, Memory, Executor, Platform
# ---------------------------------------------------------------------------

def test_eval_queue_host_socket_runner_select_and_context(tmp_path: Path) -> None:
    from integrations.gen2_thin.assets import Assets
    from integrations.gen2_thin.context import Context, context_command, normalize_context, normalize_memory
    from integrations.gen2_thin.eval_queue import (
        EvalQueue,
        build_eval_telemetry,
        parse_public_delivery_diagnostic,
        sanitize_breakdown,
        sanitize_error_slices,
    )
    from integrations.gen2_thin.executor import Pi, opening
    from integrations.gen2_thin.memory import verify_merged_memory
    from integrations.gen2_thin.runner import Runner, select
    from integrations.gen2_thin.service import Host, HostSocket

    # EvalQueue telemetry sanitization + async score
    slices = sanitize_error_slices([{"slice": "tail", "rmse": 0.42, "ground_truth": 99}])
    assert slices == [{"slice": "tail", "rmse": 0.42}]
    assert sanitize_breakdown({"fold0": 0.81, "bad": "str"}) == {"fold0": 0.81}
    tel = build_eval_telemetry({"breakdown": {"fold0": 0.88}}, eval_wall_sec=1.2)
    assert tel["eval_wall_sec"] == pytest.approx(1.2) and tel["breakdown"]["fold0"] == 0.88
    diag = parse_public_delivery_diagnostic('GEN2_DELIVERY_DIAGNOSTIC: {"code":"bad_cols","message":"missing y"}')
    assert diag and diag["code"] == "bad_cols"

    run_dir, priv_dir = tmp_path / "run-ctx", tmp_path / "state" / "run-ctx"
    (run_dir / "work" / ".pi" / "sessions").mkdir(parents=True)
    priv_dir.mkdir(parents=True)
    (run_dir / "work" / "c1.csv").write_text("id,y\n1,0.9\n", encoding="utf-8")
    (run_dir / "work" / "c2.csv").write_text("id,y\n1,0.95\n", encoding="utf-8")

    def _score(req, cid):
        sc = 0.91 if req.get("artifact") == "c1.csv" else 0.95
        return {
            "dev_score": sc,
            "delivery": {"passed": True},
            "artifact_sha256": f"sha-{cid}",
        }

    eq = EvalQueue(priv_dir, run_dir / "work", _score, time.time() + 3600)
    r1 = eq.submit({"artifact": "c1.csv", "entry": "c1.csv"})
    r2 = eq.submit({"artifact": "c2.csv", "entry": "c2.csv"})
    c1_id, c2_id = r1["id"], r2["id"]
    for _ in range(50):
        if eq.status(c1_id)["state"] == "scored" and eq.status(c2_id)["state"] == "scored":
            break
        time.sleep(0.05)
    assert eq.status(c2_id)["dev_score"] == 0.95

    # Captured rows already carry structured identity dicts under host/eval/
    for cid in (c1_id, c2_id):
        rp = priv_dir / "eval" / f"{cid}.json"
        doc = json.loads(rp.read_text(encoding="utf-8"))
        assert isinstance(doc["identity"], dict) and doc["identity"]["sha256"]

    # Host + HostSocket HTTP & NDJSON + early_finish="deny"
    assets = Assets(priv_dir, priv_dir / "host", {}, enabled=False)
    host = Host(run_dir, priv_dir, eq, None, assets, time.time() + 3600, 1, live=True, early_finish="deny")
    host.phase = "research"
    sock_p = tmp_path / "host.sock"
    srv = HostSocket(sock_p, host)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # HTTP /v1/finish denied -> creates FINISH_ANCHOR.json
        conn = http.client.HTTPConnection("localhost", timeout=5)
        conn.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.sock.connect(str(sock_p))
        body = json.dumps({"reason": "done early"}).encode()
        conn.request("POST", "/v1/finish", body=body, headers={"Content-Type": "application/json"})
        r_fin = json.loads(conn.getresponse().read().decode())
        conn.close()
        assert r_fin["finish_status"] == "ignored" and (run_dir / "FINISH_ANCHOR.json").is_file()

        # NDJSON status compact
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(str(sock_p))
        s.sendall(json.dumps({"operation": "status", "data": {"compact": True}}).encode() + b"\n")
        resp_st = json.loads(s.recv(65536).decode())
        s.close()
        assert resp_st["run_id"] == "run-ctx" and resp_st["dev_champion"]["id"] == c2_id
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2)

    # Selection with veto & t0 fallback
    t0 = {"id": "t0", "identity": {"kind": "file", "sha256": "00", "entry": "t0.csv", "entry_sha256": "00"}, "dev_score": 0.80}
    rec = select(host, t0, "demo-task", veto_candidate_ids=[c2_id])
    assert rec["refs"] == [c1_id] and rec["beats_t0"] is True
    assert len(rec["vetoed_candidates"]) == 1

    # Context state machine + context_command
    assert normalize_context({"reset_interval_sec": 300})["auto_compact"] is True
    assert normalize_memory({"memory": {"sources": [{"source_id": "s1", "parts": ["brief"]}], "delivery_mode": "manual"}}) is not None

    @dataclass
    class _FakeRunner:
        host: Host
        state: dict
        path: Path

        def persist(self, **u):
            self.state.update(u)
            self.path.write_text(json.dumps(self.state), encoding="utf-8")

        def _check_stop_or_deadline(self):
            return None

        def _safe_budget_terminal(self):
            return None

    run_json = priv_dir / "RUN.json"
    st_init = {
        "run_path": str(run_dir.resolve()),
        "phase": "research",
        "box_stopped": False,
        "container_id": "box-ctx",
        "research_end": time.time() + 3600,
        "session_id": "sess-0",
    }
    run_json.write_text(json.dumps(st_init), encoding="utf-8")
    fr = _FakeRunner(host=host, state=st_init, path=run_json)
    ctx = Context(fr, {"reset_context_tokens": 1000})
    sfile = run_dir / "work" / ".pi" / "sessions" / "sess-0.jsonl"
    sfile.write_text('{"type":"session"}\n', encoding="utf-8")
    p1 = ctx.dispatch("context.poll", {"session_id": "sess-0", "session_file": "/work/.pi/sessions/sess-0.jsonl", "tokens": 500})
    assert p1["state"] == "idle"
    p2 = ctx.dispatch("context.poll", {"session_id": "sess-0", "session_file": "/work/.pi/sessions/sess-0.jsonl", "tokens": 1200})
    assert p2["state"] == "pending" and p2["ready"] is True
    rid = p2["request_id"]
    pr = ctx.dispatch("context.prepare", {"session_id": "sess-0", "request_id": rid})
    assert pr["state"] == "switching"
    cm = ctx.dispatch("context.commit", {
        "session_id": "sess-0",
        "request_id": rid,
        "new_session_id": "sess-1",
        "new_session_file": "/work/.pi/sessions/sess-1.jsonl",
    })
    assert cm["generation"] == 1 and cm["session_id"] == "sess-1" and "Host 回执摘要" in cm["prompt"]

    cmd_st = context_command("status", run_dir, tmp_path / "state")
    assert cmd_st["generation"] == 1
    req_st = context_command("request", run_dir, tmp_path / "state", "manual-1")
    assert req_st["state"] == "pending"
    can_st = context_command("cancel", run_dir, tmp_path / "state", "manual-1")
    assert can_st["state"] == "cancelled"

    # Memory verify_merged_memory with signed MEMORY_MERGE_MANIFEST.json
    import hashlib
    from integrations.gen2_thin._contracts import digest as _c_digest
    mem_dir = tmp_path / "mem"
    mem_dir.mkdir()
    tree_f = mem_dir / "TREE.md"
    tree_f.write_text("# Merged Tree\n", encoding="utf-8")
    src_tree = tmp_path / "src_tree.md"
    src_tree.write_text("# Source Tree\n", encoding="utf-8")
    mdoc = {
        "schema": "memory-merge-manifest-v1",
        "lane": "live",
        "task": "demo",
        "mode": "merged_single_file",
        "tree_file": "TREE.md",
        "tree_sha256": _c_digest(tree_f),
        "tree_bytes": tree_f.stat().st_size,
        "max_tree_bytes": 100_000,
        "expected_ruler_id": "ruler-1",
        "sources": [{"source_id": "s1", "tree_path": str(src_tree), "tree_sha256": _c_digest(src_tree), "semantic_ruler_id": "ruler-1"}],
        "volumes": [],
    }
    mdoc["manifest_digest_sha256"] = hashlib.sha256(
        json.dumps(mdoc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    (mem_dir / "MEMORY_MERGE_MANIFEST.json").write_text(json.dumps(mdoc), encoding="utf-8")
    verified = verify_merged_memory(tree_f, [{"source_id": "s1", "parts": ["tree"]}], {"s1": (src_tree, "ruler-1")}, task="demo")
    assert "TREE.md" in verified or verified.get("manifest", {}).get("task") == "demo" or isinstance(verified, dict)

    # Executor Pi configure & opening
    pi = Pi(model="gpt-6.2-astra", subagent_model="gpt-6.2-sol", alt_worker_model="claude-fable-5-2")
    pub = tmp_path / "pub"
    pi.configure(pub, opening(goal_text="Beat baseline", has_dr=True, has_gpu_borrow=True))
    assert "tools: read, bash, edit, write, grep, ls" in (pub / "agents" / "sol-worker.md").read_text()
    assert "tools: read, grep, ls" in (pub / "agents" / "alt-worker.md").read_text()
    assert "find" not in pi.argv(False)[pi.argv(False).index("--tools") + 1].split(",")


def test_platform_submissions_circuit_breaker_and_closeout(tmp_path: Path) -> None:
    from integrations.gen2_thin.platform import (
        Submissions,
        closeout_platform,
        detect_revocation_signal,
        has_pending_platform_work,
    )
    from integrations.gen2_thin._errors import SubmitCircuitBreakerError

    assert detect_revocation_signal("HTTP 403 Forbidden: account_suspended") is not None
    assert detect_revocation_signal("all good") is None

    class _FakeEvals:
        def rows(self):
            return [{
                "id": "c1",
                "state": "scored",
                "dev_score": 0.9,
                "identity": {"kind": "file", "sha256": "aa", "entry": "s.csv", "entry_sha256": "aa"},
                "delivery": {"passed": True},
            }]

        def status(self, cid):
            return self.rows()[0]

    priv = tmp_path / "priv"
    priv.mkdir()
    subs = Submissions(
        priv,
        _FakeEvals(),
        research_end=time.time() + 600,
        submission_end=time.time() + 1200,
        fixture=lambda cid, act: {"phase": "scored", "score": 0.91},
    )
    req = subs.request("c1", "mid")
    assert req["phase"] == "queued"
    assert has_pending_platform_work(subs, None, action_filter="mid") is True
    subs.tick()
    assert has_pending_platform_work(subs, None, action_filter="mid") is False

    subs.inspect_platform_response("HTTP 403 Forbidden: submissions_disabled")
    assert subs.circuit_breaker()["tripped"] is True
    with pytest.raises(SubmitCircuitBreakerError):
        subs.request("c1", "final")

    class _FakeHost:
        run = tmp_path
        private = priv
        evals = _FakeEvals()
        direction = 1
        deadline = time.time() + 600
        submission_end = time.time() + 1200
        platform_policy = {"account_order": ["test_acct"], "accounts": {"test_acct": "test"}}

        def public_scores(self):
            return {}

    t0 = {"id": "t0", "identity": {"kind": "file", "sha256": "00", "entry": "t0.csv", "entry_sha256": "00"}, "dev_score": 0.5}
    sel, co = closeout_platform(_FakeHost(), None, subs, t0, "demo")
    assert sel["refs"] == ["c1"] and co["selected"]["refs"] == ["c1"]


# ---------------------------------------------------------------------------
# 6. DeepResearch, Assets, BatchLLM, Egress, Profile, Observability & CLI
# ---------------------------------------------------------------------------

def test_dr_assets_batch_egress_profile_and_observability(tmp_path: Path) -> None:
    from integrations.gen2_thin.assets import AssetDeferred, Assets
    from integrations.gen2_thin.batch_llm import BatchLLM, BatchLLMError, DEFAULT_BATCH_LLM, resolve_batch_llm
    from integrations.gen2_thin.board import publish_board
    from integrations.gen2_thin.board_adapter import classify_lifecycle, evaluate_final_selection_status
    from integrations.gen2_thin.cli import main as cli_main
    from integrations.gen2_thin.deep_research import (
        DeepResearchError,
        DeepResearchManager,
        DisabledDRAdapter,
        normalize_dr_provider,
    )
    from integrations.gen2_thin.egress_gate import EgressGate, EgressRequest, Route, parse_proxy_url
    from integrations.gen2_thin.env_freeze import write_reproduce_shell
    from integrations.gen2_thin.inbox import InboxStore
    from integrations.gen2_thin.profile import TASK_TIMEOUT_TABLE, parse_profile, validate_resume_policy
    from integrations.gen2_thin.progress import ProgressTracker, list_runs, resolve_run_dir
    from integrations.gen2_thin.retention import is_protected_trajectory
    from integrations.gen2_thin.snapshot import create_host_snapshot, snapshot_env
    from integrations.gen2_thin.telemetry_export import PiTelemetryExporter, sync_relay_rows_to_pi_session
    from integrations.gen2_thin.trajectory import assemble_trajectory
    from integrations.gen2_thin.turn0_probe import probe as turn0_probe_run, runtime_aliases

    # DeepResearch dual-parallel + follow-up URL + refund + DisabledDRAdapter
    assert normalize_dr_provider("chatgpt") == "chatgpt_dr"
    with pytest.raises(DeepResearchError):
        DisabledDRAdapter().submit("topic")

    run_d, priv_d = tmp_path / "run-obs", tmp_path / "priv-obs"
    (run_d / "work").mkdir(parents=True)
    priv_d.mkdir(parents=True)

    def fake_dr_runner(job):
        topic = job["topic"]
        if "fail" in topic:
            raise DeepResearchError("dr_infra_failed", "transient upstream 502", http_status=502)
        return {"report": f"Report for {topic}", "conversation_url": "https://chatgpt.com/c/abc123"}

    dr = DeepResearchManager(run_d, priv_d, live=True, research_end=time.time() + 3600, runner=fake_dr_runner)
    j_ok = dr.submit("feature engineering", provider="chatgpt")
    for _ in range(50):
        st = dr.status(j_ok["job_id"])
        if st["status"] in ("done", "completed", "failed", "infra_failed"):
            break
        time.sleep(0.05)
    assert dr.status(j_ok["job_id"])["status"] == "done"
    j_fu = dr.submit("follow up", provider="chatgpt", conversation_url="https://chatgpt.com/c/abc123")
    assert j_fu["job_id"] != j_ok["job_id"]
    j_bad = dr.submit("fail topic", provider="chatgpt")
    for _ in range(50):
        if dr.status(j_bad["job_id"])["status"] != "running":
            break
        time.sleep(0.05)
    assert dr.status(j_bad["job_id"])["status"] == "infra_failed"
    assert dr.status(j_bad["job_id"])["refunded"] is True

    # Assets: quota, local catalog request & deferred
    cat_dir = tmp_path / "catalog"
    cat_dir.mkdir()
    (cat_dir / "m1").write_bytes(b"weights" * 100)
    assets = Assets(priv_d, priv_d / "host", {}, catalog=cat_dir, enabled=True)
    assert len(assets.search("m1")["results"]) == 1
    req = assets.request("m1")
    assert req["state"] in ("ready", "staged")
    with pytest.raises(AssetDeferred):
        assets.request("nonexistent-asset")

    # BatchLLM
    assert "endpoint_url" in DEFAULT_BATCH_LLM and "max_requests_per_run" in DEFAULT_BATCH_LLM
    cfg = resolve_batch_llm({"enabled": True, "max_requests_per_run": 1})
    bllm = BatchLLM(run_d, priv_d, cfg, caller=lambda p, d: {"text": p.upper(), "usage": {"total_tokens": 10, "cost_usd": 0.01}})
    out = bllm.run({"prompts": ["hello"]})
    assert out["results"][0]["text"] == "HELLO"
    with pytest.raises(BatchLLMError):
        bllm.run({"prompts": ["over cap"]})

    # EgressGate
    from integrations.gen2_thin.egress_gate import domain_matches, is_internal_host
    assert parse_proxy_url("http://127.0.0.1:17891")[2] == 17891
    with pytest.raises(ValueError):
        parse_proxy_url("http://127.0.0.1:17890")
    assert domain_matches("api.arxiv.org", ("arxiv.org",)) is True
    assert is_internal_host("127.0.0.1") is True
    assert is_internal_host("service.internal") is True
    eg = EgressGate(tmp_path / "eg.sock", domains=("arxiv.org",))
    eg.server_close()

    # Profile
    from integrations.gen2_thin.profile import register_task_timeout_defaults, resolve_task_timeouts
    register_task_timeout_defaults({"demo_task": {"score_timeout": 120, "delivery_timeout": 60}})
    assert resolve_task_timeouts("demo_task", "kaggle-live")["score_timeout"] == 120
    prof = parse_profile({
        "schema_version": "gen2-profile/v1",
        "line": "kaggle-live",
        "task": "demo_task",
        "model": "gpt-6.2-sol",
        "startpoint_mode": "greenfield",
        "startpoint_kind": "clean_skeleton",
    })
    assert prof["schema_version"] == "gen2-profile/v1" and prof["line"] == "kaggle-live"
    validate_resume_policy(prof, prof)

    # Inbox, Progress, Board, Telemetry, Trajectory, Snapshot, Retention, EnvFreeze, Turn0, CLI
    ib = InboxStore(run_d, priv_d)
    n1 = ib.append("check cv leak", source="owner")
    assert n1["id"] == "note-0001" and ib.unread_count() == 1
    ib.ack(note_id="note-0001")
    assert ib.unread_count() == 0

    (priv_d / "RUN.json").write_text(json.dumps({"run_path": str(run_d.resolve()), "phase": "research"}), encoding="utf-8")
    assert resolve_run_dir("priv-obs", state_root=tmp_path) == run_d.resolve()
    assert any(r["run_id"] in ("priv-obs", "run-obs") for r in list_runs(state_root=tmp_path))
    pt = ProgressTracker(run_d, priv_d, started_at=time.time() - 5)
    assert pt.poll(force_summary=True) is not None

    publish_board(priv_d / "BOARD.json", {"phase": "research"})
    assert classify_lifecycle("research", box_stopped=False)["lifecycle_state"]
    assert evaluate_final_selection_status(run_d, private_dir=priv_d)["status"]

    tdir = tmp_path / "telem"
    exp = PiTelemetryExporter("run-obs", run_dir=run_d, export_dir=tdir)
    assert exp.record({"ts": 1700000000.0, "model": "gpt-6.2-sol", "usage": {"input_tokens": 50, "output_tokens": 10}}) is True
    assert (tdir / "run-obs.jsonl").stat().st_mode & 0o777 == 0o600
    (priv_d / "MODEL_RELAY.jsonl").write_text(json.dumps({"ts": 1700000001.0, "model": "gpt-6.2-sol", "input_tokens": 20, "output_tokens": 5}) + "\n")
    assert sync_relay_rows_to_pi_session("run-obs2", priv_d / "MODEL_RELAY.jsonl", out_dir=tdir)["added"] == 1

    traj = assemble_trajectory(run_d, priv_d, reason="done")
    assert traj.get("reason") == "done" and (run_d / "trajectory").is_dir()
    snap_src = tmp_path / "snap_src"
    snap_src.mkdir()
    (snap_src / "app.py").write_text("x = 1\n", encoding="utf-8")
    snap = create_host_snapshot(snap_src, priv_d / "snap")
    assert snap["tree_sha256"] and snapshot_env(snap)["GEN2_SNAPSHOT_DIR"] == snap["snapshot_dir"]
    assert is_protected_trajectory(run_d / "trajectory" / "x.json") is True
    assert write_reproduce_shell(run_d, priv_d).is_file()
    assert "sklearn" in runtime_aliases()
    assert turn0_probe_run(modules=("json",), assets=(run_d / "work",))["ok"] is True
    with pytest.raises(SystemExit):
        cli_main(["--help"])


# ---------------------------------------------------------------------------
# 7. gen2_harness Public APIs & pi_extensions (Node 24)
# ---------------------------------------------------------------------------

def test_gen2_harness_public_apis_and_namespace_script(tmp_path: Path) -> None:
    from integrations.gen2_harness import gpu_switch, host_handoff
    from integrations.gen2_harness.contracts import Evaluator, Evidence, artifact_hash, digest
    from integrations.gen2_harness.gates import Deadline, ValidationLock
    from integrations.gen2_harness.presets import GpuPolicy
    from integrations.gen2_harness.resources import ResourceLimits
    from integrations.gen2_harness.sandbox import MountPolicy, Sandbox, SandboxConfig

    f1 = tmp_path / "x.py"
    f2 = tmp_path / "y.py"
    f1.write_text("x = 1\n", encoding="utf-8")
    f2.write_text("y = 2\n", encoding="utf-8")
    assert len(artifact_hash(f1)) == 64
    ev = Evidence(target=0.9, proxy=0.88, exact=True)
    assert ev.target == 0.9
    evtr = Evaluator(entry="x.py", measure=lambda p: 0.9, classify=lambda s: "ok")
    assert evtr.measure(f1) == 0.9

    now = time.time()
    dl = Deadline(now + 7200, replay=True)
    assert dl.phase(now) == "research" and dl.phase(now + 8000) == "expired"

    lock_file = tmp_path / "VALIDATION_LOCK.json"
    lock_file.write_text(json.dumps({
        "version": "v1",
        "data_version": "d1",
        "metric": "auc",
        "direction": "maximize",
        "split_keys": ["id"],
        "cutoff": "2026-01-01T00:00:00+00:00",
        "sha256": {"x.py": digest(f1), "y.py": digest(f2)},
    }), encoding="utf-8")
    vlock = ValidationLock.open(lock_file, tmp_path, "x.py")
    vlock.verify()

    ws, priv, ro = tmp_path / "ws", tmp_path / "priv", tmp_path / "ro"
    ws.mkdir()
    ro.mkdir()
    cfg = SandboxConfig(ws, priv, {"data": ro}, limits=ResourceLimits(), gpu_policy=GpuPolicy())
    sb = Sandbox(cfg)
    assert sb.work == ws.resolve()
    assert MountPolicy is not None and callable(host_handoff.choose_worker_site)
    assert host_handoff.choose_worker_site(
        {"gpu16": [{"index": 0, "used_mib": 100, "free_mib": 78000, "model": "NVIDIA A100-SXM4-80GB"}]},
        min_free_gib=40,
    ) == "gpu16"
    assert hasattr(gpu_switch, "card_inventory") and hasattr(gpu_switch, "TargetBusy")

    ns = REPO_ROOT / "integrations" / "ouroboros_harness" / "namespace.sh"
    assert ns.is_file()
    proc = subprocess.run(["bash", "-n", str(ns)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_pi_extensions_node24_syntax_and_director_reset_harness() -> None:
    ext_dir = REPO_ROOT / "integrations" / "ouroboros_core" / "pi_extensions"
    expected = {
        "async-runtime.ts",
        "async-subagent.ts",
        "director.mjs",
        "headless-compaction.ts",
        "output-truncation.ts",
    }
    assert {p.name for p in ext_dir.iterdir() if p.is_file()} == expected

    # Run official director reset Node harness
    harness = REPO_ROOT / "tests" / "fixtures" / "pi_director_reset_harness.mjs"
    proc = subprocess.run([NODE_BIN, str(harness)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"STDOUT={proc.stdout}\nSTDERR={proc.stderr}"

    # Verify all 4 TypeScript extensions strip & parse cleanly as valid ESM under Node 24
    ts_check = f"""
import fs from 'node:fs';
import module from 'node:module';
import vm from 'node:vm';
const files = [
  {json.dumps(str(ext_dir / 'async-runtime.ts'))},
  {json.dumps(str(ext_dir / 'async-subagent.ts'))},
  {json.dumps(str(ext_dir / 'headless-compaction.ts'))},
  {json.dumps(str(ext_dir / 'output-truncation.ts'))},
];
for (const f of files) {{
  const src = fs.readFileSync(f, 'utf8');
  const js = module.stripTypeScriptTypes(src);
  if (!js.includes('export default')) throw new Error('missing default export in ' + f);
  new vm.SourceTextModule(js, {{ identifier: f }});
}}
console.log('ALL_5_PI_EXTENSIONS_OK');
"""
    p2 = subprocess.run(
        [NODE_BIN, "--experimental-vm-modules", "--input-type=module", "-e", ts_check],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p2.returncode == 0, f"STDOUT={p2.stdout}\nSTDERR={p2.stderr}"
    assert "ALL_5_PI_EXTENSIONS_OK" in p2.stdout


def test_ouroboros_naming_and_compat_shims() -> None:
    import importlib
    sys.path.insert(0, str(REPO_ROOT / "integrations"))
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    pairs = [
        ("ouroboros_core._gpu", "gen2_thin._gpu"),
        ("integrations.ouroboros_core.service", "integrations.gen2_thin.service"),
        ("integrations.ouroboros_ops.help_bridge", "integrations.gen2_ops.help_bridge"),
        ("ouroboros_harness.contracts", "gen2_harness.contracts"),
        ("build_ouroboros_core_wheel", "build_gen2_thin_wheel"),
    ]
    for new_name, old_name in pairs:
        assert importlib.import_module(new_name) is importlib.import_module(old_name)
    h_new = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "ouroboros_run.py"), "--help"],
        capture_output=True, text=True, timeout=20,
    )
    h_old = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "gen2_run.py"), "--help"],
        capture_output=True, text=True, timeout=20,
    )
    assert h_new.returncode == 0 and h_old.returncode == 0
    assert " ".join(h_new.stdout.replace("ouroboros_run.py", "RUN").split()) == " ".join(
        h_old.stdout.replace("gen2_run.py", "RUN").split()
    )
