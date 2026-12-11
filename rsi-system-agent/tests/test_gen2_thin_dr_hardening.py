"""Tests for Gen 2 w34 Deep Research hardening (health check, provider routing, retries, timeouts, refunds) and ModelRelay backoff."""

from __future__ import annotations

from contextlib import closing, contextmanager
from http import client as http_client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace

import pytest

from integrations.gen2_ops._host import read_object, write_object
from integrations.gen2_thin.deep_research import (
    DEFAULT_JOB_TIMEOUT_SEC,
    DEFAULT_MAX_DR_PER_DAY,
    DEFAULT_MAX_DR_PER_RUN,
    DEFAULT_MIN_REMAINING_SEC,
    DEFAULT_TRANSIENT_BACKOFF_SEC,
    DR_PROVIDERS,
    DeepResearchManager,
)
from integrations.gen2_thin.cli import main as rsi_main
from integrations.gen2_thin.inbox import ensure_inbox_dir
from integrations.gen2_thin.model_budget import RequestBudget
from integrations.gen2_thin.model_relay import (
    DEFAULT_RETRY_BACKOFFS,
    ModelRelay,
    UnixHTTPConnection,
    serve,
)
from integrations.gen2_thin.platform import Submissions
from integrations.gen2_thin.service import Host, HostSocket
from scripts.gen2_run import fixture_budget


@contextmanager
def _mock_health_server(state: dict):
    """Run an ephemeral localhost HTTP server serving GET /health from mutable `state`."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            state["hits"] = state.get("hits", 0) + 1
            delay = float(state.get("delay", 0.0))
            if delay > 0:
                time.sleep(delay)
            status = int(state.get("status", 200))
            body = state.get("body", {"ok": True})
            raw = body.encode("utf-8") if isinstance(body, str) else json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{port}/health", state
    finally:
        srv.shutdown()
        t.join(timeout=3)
        srv.server_close()


def _make_host(tmp_path: Path, *, live: bool = True, deadline: float | None = None):
    run = tmp_path / "run"
    private = tmp_path / "private"
    (run / "work").mkdir(parents=True)
    (private / "host").mkdir(parents=True)
    ensure_inbox_dir(run)
    end = time.time() + 3600.0 if deadline is None else deadline
    evals = SimpleNamespace(rows=lambda: [], status=lambda cid: {"id": cid, "state": "scored", "delivery": {"ok": True}})
    submit = Submissions(private, evals, end, end + 300, fixture=True)
    assets = SimpleNamespace(search=lambda q: {"matches": 0, "results": []}, mounts=lambda: {})
    host = Host(run, private, evals, submit, assets, end, 1, live=live)
    return host, run, private


def _unix_http(sock_path: Path, method: str, target: str, body: dict | None = None) -> tuple[int, dict]:
    conn = UnixHTTPConnection(sock_path, timeout=10)
    try:
        headers = {}
        raw = b""
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(raw))
        conn.request(method, target, body=raw if body is not None else None, headers=headers)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read().decode("utf-8"))
    finally:
        conn.close()


def _write_scripted_web_research(path: Path, behavior_file: Path) -> Path:
    """Create a mock web-research CLI driven by a JSON behavior file (per-provider sequence of outcomes)."""
    script = f"""#!/usr/bin/env python3
import argparse, json, os, pathlib, subprocess, sys, time

BEHAVIOR = pathlib.Path({str(behavior_file)!r})
COUNTER_DIR = BEHAVIOR.parent / (BEHAVIOR.stem + "_counters")
COUNTER_DIR.mkdir(parents=True, exist_ok=True)

ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
pr = sub.add_parser("run")
pr.add_argument("--provider", required=True)
pr.add_argument("--prompt", required=True)
pr.add_argument("--slug", default="topic")
pr.add_argument("--remote-dir", required=True)
pr.add_argument("--max-minutes", type=int, default=30)
pr.add_argument("--model")
pr.add_argument("--thinking")
pr.add_argument("--cleanup")
pr.add_argument("--wait", action="store_true")
pr.add_argument("--json", action="store_true")
pr.add_argument("--request-id", required=True)
pr.add_argument("--keep-open", action="store_true")
pr.add_argument("--conversation-url")
finish = sub.add_parser("finish")
finish.add_argument("--provider", required=True)
finish.add_argument("--conversation-url", required=True)
finish.add_argument("--request-id", required=True)
finish.add_argument("--wait", action="store_true")
finish.add_argument("--json", action="store_true")
args = ap.parse_args()
with (BEHAVIOR.parent / "gateway-calls.jsonl").open("a") as audit:
    audit.write(json.dumps(vars(args)) + "\\n")
if args.cmd == "finish":
    print(json.dumps({{"job_id": "mac-finish", "status": "done", "conversation_url": args.conversation_url}}))
    sys.exit(0)
if args.provider in ("gemini_dr", "gemini_chat"):
    assert (args.model, args.thinking, args.cleanup) == ("4 Neon", "high", "auto")
    assert "--fallback-model" not in sys.argv and "delete" not in sys.argv

cfg = json.loads(BEHAVIOR.read_text(encoding="utf-8"))
cfile = COUNTER_DIR / (args.provider + ".count")
idx = int(cfile.read_text().strip()) if cfile.exists() else 0
cfile.write_text(str(idx + 1))

seq = cfg.get(args.provider) or cfg.get("default") or [{{"mode": "ok"}}]
step = seq[min(idx, len(seq) - 1)]

if step.get("sleep"):
    time.sleep(float(step["sleep"]))

if step.get("spawn_sleep_pid_file"):
    child = subprocess.Popen(["sleep", "30"])
    pathlib.Path(step["spawn_sleep_pid_file"]).write_text(f"{{os.getpid()}},{{child.pid}}", encoding="utf-8")
    child.wait()
    sys.exit(0)

out_dir = pathlib.Path(args.remote_dir)
out_dir.mkdir(parents=True, exist_ok=True)
mode = step.get("mode", "ok")

if mode == "ok":
    report = out_dir / (args.slug + ".md")
    report.write_text(f"# Report ({{args.provider}})\\nTopic: {{args.prompt}}\\n", encoding="utf-8")
    print(json.dumps({{
        "job_id": f"mac-{{args.provider}}-{{idx+1}}",
        "status": "done",
        "provider": args.provider,
        "gpu16_path": str(report),
        "conversation_url": args.conversation_url or "https://chatgpt.com/c/run-session" if args.keep_open else None,
    }}))
    sys.exit(0)

if mode == "needs_login":
    print(json.dumps({{
        "job_id": f"mac-{{args.provider}}-{{idx+1}}",
        "status": "needs_login",
        "provider": args.provider,
        "error": "needs_login: browser session expired",
    }}))
    sys.exit(2)

if mode == "exit":
    if step.get("stdout"):
        print(step["stdout"])
    if step.get("stderr"):
        sys.stderr.write(step["stderr"] + "\\n")
    sys.exit(int(step.get("code", 1)))

sys.exit(1)
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)
    return path


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


# ==============================================================================
# 1. Configured channels, quote handling, and conversation ownership
# ==============================================================================
def test_dr_uses_default_and_never_switches_on_failure_or_gateway_quota(tmp_path):
    behavior = tmp_path / "behavior.json"
    behavior.write_text(json.dumps({"gemini_dr": [{"mode": "exit", "code": 2}]}))
    mock_cli = _write_scripted_web_research(tmp_path / "mock-web-research", behavior)
    state = {"body": {"ok": True, "daily_usage": {"gemini": {"remaining": 0}, "chatgpt": {"remaining": 3}}}}
    host, run, private = _make_host(tmp_path / "host")
    with _mock_health_server(state) as (health, _):
        dr = DeepResearchManager(run, private, live=True, web_research_bin=mock_cli, gateway_health_url=health,
                                 default_provider="gemini", allowed_providers=["gemini_dr", "chatgpt_dr"])
        host.dr = dr
        code, reply = host.http_dispatch("POST", "/v1/dr/submit", {"topic": "blocked by quota"})
        assert code == 429 and reply["error_code"] == "dr_gateway_daily_quota_exhausted"
        assert dr.list_jobs()["quota"]["run_used"] == 0
        assert not (tmp_path / "gateway-calls.jsonl").exists()
        state["body"]["daily_usage"]["gemini"]["remaining"] = 1
        code, reply = host.http_dispatch("POST", "/v1/dr/submit", {"topic": "empty provider", "provider": ""})
        assert code == 200 and reply["provider"] == "gemini_dr"
        dr.wait_all()
        status = dr.status(reply["job_id"])
        assert status["status"] == "failed"
        assert [attempt["provider"] for attempt in status["attempts"]] == ["gemini_dr"]
        code, rejected = host.http_dispatch("POST", "/v1/dr/submit", {"topic": "cropped", "provider": "gemini_chat"})
        assert code == 403 and rejected["error_code"] == "dr_provider_not_allowed"
        assert state["hits"] == 2
        dr.close()


def test_dr_follow_up_and_finish_via_host_socket(tmp_path, capsys):
    behavior = tmp_path / "behavior.json"
    behavior.write_text("{}")
    host, run, private = _make_host(tmp_path / "host")
    dr = DeepResearchManager(run, private, live=True, web_research_bin=_write_scripted_web_research(tmp_path / "wr", behavior),
                             max_per_run=2, max_per_day=2, gateway_health_url=None)
    host.dr = dr
    fake_url = "https://chatgpt.com/c/not-this-round"
    with TemporaryDirectory(prefix="g2-follow-", dir="/tmp") as sock_dir:
        socket_path = Path(sock_dir) / "host.sock"
        with serve(HostSocket(socket_path, host)):
            def invoke(*args, expected=0):
                assert rsi_main(["dr", *args], sock_path=socket_path) == expected
                return json.loads(capsys.readouterr().out)

            assert invoke("submit", "injected URL", "--conversation-url", fake_url, expected=1)["error_code"] == "dr_conversation_not_owned"
            assert invoke("submit", "forbidden", "--model", "instant", expected=1)["error_code"] == "dr_provider_instant_forbidden"
            first = invoke("submit", "opening", "--keep-open")
            dr.wait_all()
            first_status = invoke("status", first["job_id"])
            url = first_status["conversation_url"]
            assert url == "https://chatgpt.com/c/run-session"
            wrong = invoke("submit", "wrong provider", "--conversation-url", url, "--provider", "chatgpt_pro", expected=1)
            assert wrong["http_status"] == 403
            follow = invoke("submit", "follow up", "--conversation-url", url, "--provider", "chatgpt")
            dr.wait_all()
            assert invoke("status", follow["job_id"])["conversation_url"] == url
            assert follow["request_id"] != first["request_id"]
            finish = invoke("finish", first["job_id"])
            dr.wait_all()
            assert invoke("status", finish["job_id"])["status"] == "done"
            assert invoke("finish", url, expected=1)["error_code"] == "dr_conversation_not_owned"
            quota = invoke("list")["quota"]
            assert quota["run_used"] == quota["day_used"] == 2
    calls = [json.loads(line) for line in (tmp_path / "gateway-calls.jsonl").read_text().splitlines()]
    assert [row["cmd"] for row in calls] == ["run", "run", "finish"]
    assert [row["request_id"] for row in calls] == [first["request_id"], follow["request_id"], finish["request_id"]]
    assert calls[0]["keep_open"] is True and calls[1]["keep_open"] is True
    assert calls[1]["conversation_url"] == calls[2]["conversation_url"] == url
    dr.allow_follow_up = False
    for path, payload in (("submit", {"topic": "one", "keep_open": True}),
                          ("submit", {"topic": "two", "conversation_url": url}),
                          ("finish", {"job_id_or_url": url})):
        code, result = host.http_dispatch("POST", f"/v1/dr/{path}", payload)
        assert code == 403 and result["error_code"] == "dr_follow_up_disabled"
    dr.close()


# ==============================================================================
# 3. Pre-Submit /health Unavailable (503, Proxy Bypass, 0 Quota Burned)
# ==============================================================================

def test_dr_health_down_503_zero_quota_and_proxy_bypass(tmp_path, monkeypatch):
    # Find a guaranteed-closed localhost port
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    closed_port = s.getsockname()[1]
    s.close()

    behavior = tmp_path / "behavior.json"
    behavior.write_text(json.dumps({"default": [{"mode": "ok"}]}), encoding="utf-8")
    mock_bin = _write_scripted_web_research(tmp_path / "mock-wr", behavior)
    ledger = tmp_path / "ledger.json"

    host, run, private = _make_host(tmp_path / "h3", live=True)
    dr = DeepResearchManager(
        run, private, live=True, web_research_bin=mock_bin,
        max_per_run=2, max_per_day=4,
        daily_ledger_path=ledger,
        gateway_health_url=f"http://127.0.0.1:{closed_port}/health",
        health_timeout_sec=1.0,
        on_error=host.record_tool_error,
    )
    host.dr = dr

    with TemporaryDirectory(prefix="g2drh-", dir="/tmp") as sdir:
        sock = Path(sdir) / "host.sock"
        with serve(HostSocket(sock, host)):
            code, res = _unix_http(sock, "POST", "/v1/dr/submit", {"topic": "down gateway", "provider": "auto"})
            assert code == 503
            assert res["ok"] is False and res["error_code"] == "dr_gateway_unavailable"
            assert host.tool_errors["dr"] == 1  # recorded once (no double-count)
            assert "[TOOL_ERROR]" in (run / "LIVE_PROGRESS.log").read_text(encoding="utf-8")
            _, listed = _unix_http(sock, "GET", "/v1/dr/list")
            assert listed["quota"]["run_used"] == 0 and listed["quota"]["day_used"] == 0

    # Also verify ok!=true returns 503 and proxy env vars are completely bypassed!
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    health_state = {"status": 200, "body": {"ok": False}}
    with _mock_health_server(health_state) as (health_url, _):
        dr.gateway_health_url = health_url
        res_unhealthy = host.dispatch("dr.submit", {"topic": "unhealthy flag", "provider": "chatgpt"})
        assert res_unhealthy["ok"] is False and res_unhealthy["error_code"] == "dr_gateway_unavailable" and res_unhealthy["http_status"] == 503
        assert host.dispatch("dr.list", {})["quota"]["run_used"] == 0

        health_state["body"] = {"ok": True, "daily_usage": {"chatgpt": {"used": 0, "limit": 10}}}
        res_ok = host.dispatch("dr.submit", {"topic": "proxy bypassed ok", "provider": "chatgpt"})
        assert res_ok["ok"] is True
        dr.wait_all(timeout=5.0)
        assert host.dispatch("dr.status", {"job_id": res_ok["job_id"]})["status"] == "done"


# ==============================================================================
# 4. needs_login + Tunnel Drop Quota Refund & 2x Short-Backoff Transient Retries
# ==============================================================================

def test_dr_needs_login_zero_retries_and_full_quota_refund(tmp_path):
    behavior = tmp_path / "behavior.json"
    behavior.write_text(json.dumps({
        "chatgpt_dr": [{"mode": "needs_login"}, {"mode": "ok"}],
    }), encoding="utf-8")
    mock_bin = _write_scripted_web_research(tmp_path / "mock-wr", behavior)
    sleeps = []

    host, run, private = _make_host(tmp_path / "h4", live=True)
    dr = DeepResearchManager(
        run, private, live=True, web_research_bin=mock_bin,
        max_per_run=1, max_per_day=1, max_concurrent=1,
        daily_ledger_path=tmp_path / "ledger.json",
        gateway_health_url=None,
        transient_retry_backoffs=(5.0, 15.0),
        sleep=sleeps.append,
        on_error=host.record_tool_error,
        on_log=host._append_live_log,
    )
    host.dr = dr

    r1 = host.dispatch("dr.submit", {"topic": "needs login test", "provider": "chatgpt"})
    assert r1["ok"] is True
    dr.wait_all(timeout=5.0)

    st1 = host.dispatch("dr.status", {"job_id": r1["job_id"]})
    assert st1["ok"] is False
    assert st1["status"] == "infra_failed"
    assert st1["error_code"] == "dr_needs_login"
    assert st1["needs_login"] is True
    assert st1["quota_refunded"] is True
    assert len(st1["attempts"]) == 1  # strictly 0 retries on needs_login!
    assert sleeps == []
    assert "[TOOL_ERROR]" in (run / "LIVE_PROGRESS.log").read_text(encoding="utf-8")

    # Both per-run AND daily quota are refunded (0 used!) -> next job succeeds even with max_per_run=1, max_per_day=1
    listed = host.dispatch("dr.list", {})
    assert listed["quota"]["run_used"] == 0 and listed["quota"]["day_used"] == 0

    r2 = host.dispatch("dr.submit", {"topic": "after re-auth", "provider": "chatgpt"})
    assert r2["ok"] is True
    dr.wait_all(timeout=5.0)
    assert host.dispatch("dr.status", {"job_id": r2["job_id"]})["status"] == "done"
    listed2 = host.dispatch("dr.list", {})
    assert listed2["quota"]["run_used"] == 1 and listed2["quota"]["day_used"] == 1


def test_dr_transient_5xx_and_tunnel_backoff_retries_and_refund_when_exhausted(tmp_path):
    # Case 1: 2 transient 503s followed by success -> heals seamlessly with backoffs [5.0, 15.0]
    behavior = tmp_path / "behavior.json"
    behavior.write_text(json.dumps({
        "chatgpt_dr": [
            {"mode": "exit", "code": 1, "stderr": "ERROR: HTTP 503 Service Unavailable"},
            {"mode": "exit", "code": 1, "stderr": "ERROR: Cannot reach Mac Web-Research Gateway (Connection refused)"},
            {"mode": "ok"},
        ],
    }), encoding="utf-8")
    mock_bin = _write_scripted_web_research(tmp_path / "mock-wr", behavior)
    sleeps = []

    host, run, private = _make_host(tmp_path / "h5", live=True)
    dr = DeepResearchManager(
        run, private, live=True, web_research_bin=mock_bin,
        max_per_run=2, max_per_day=2,
        daily_ledger_path=tmp_path / "ledger.json",
        gateway_health_url=None,
        transient_retry_backoffs=(5.0, 15.0),
        sleep=sleeps.append,
        on_error=host.record_tool_error,
        on_log=host._append_live_log,
    )
    host.dr = dr

    r1 = host.dispatch("dr.submit", {"topic": "transient heals", "provider": "chatgpt"})
    dr.wait_all(timeout=5.0)
    st1 = host.dispatch("dr.status", {"job_id": r1["job_id"]})
    assert st1["ok"] is True and st1["status"] == "done"
    assert len(st1["attempts"]) == 3
    assert sleeps == [5.0, 15.0]
    assert "[DR_RETRY]" in (run / "LIVE_PROGRESS.log").read_text(encoding="utf-8")

    # Case 2: Persistent tunnel drop across all 3 attempts -> infra_failed + quota refunded
    behavior2 = tmp_path / "behavior2.json"
    behavior2.write_text(json.dumps({
        "gemini_dr": [{"mode": "exit", "code": 1, "stderr": "ERROR: Cannot reach Mac Web-Research Gateway (Connection refused)"}],
    }), encoding="utf-8")
    mock_bin2 = _write_scripted_web_research(tmp_path / "mock-wr2", behavior2)
    sleeps2 = []
    dr.web_research_bin = mock_bin2
    dr.sleep = sleeps2.append

    r2 = host.dispatch("dr.submit", {"topic": "persistent tunnel drop", "provider": "gemini"})
    dr.wait_all(timeout=5.0)
    st2 = host.dispatch("dr.status", {"job_id": r2["job_id"]})
    assert st2["ok"] is False and st2["status"] == "infra_failed" and st2["quota_refunded"] is True
    assert len(st2["attempts"]) == 3 and sleeps2 == [5.0, 15.0]
    # Still only 1 run slot and 1 daily slot used (from r1)
    listed = host.dispatch("dr.list", {})
    assert listed["quota"]["run_used"] == 1 and listed["quota"]["day_used"] == 1


# ==============================================================================
# 5. Hard Subprocess Timeout, Process-Group Cleanup, close(), Near-Deadline, Replay
# ==============================================================================

def test_dr_hard_timeout_kills_process_group_frees_slot_and_zero_retries(tmp_path):
    pid_file = tmp_path / "pids.txt"
    behavior = tmp_path / "behavior.json"
    behavior.write_text(json.dumps({
        "chatgpt_dr": [{"spawn_sleep_pid_file": str(pid_file)}],
        "gemini_dr": [{"mode": "ok"}],
    }), encoding="utf-8")
    mock_bin = _write_scripted_web_research(tmp_path / "mock-wr", behavior)
    sleeps = []

    host, run, private = _make_host(tmp_path / "h6", live=True)
    dr = DeepResearchManager(
        run, private, live=True, web_research_bin=mock_bin,
        max_per_run=2, max_per_day=4, max_concurrent=1,
        daily_ledger_path=tmp_path / "ledger.json",
        gateway_health_url=None,
        job_timeout_sec=0.5,
        kill_grace_sec=0.2,
        transient_retry_backoffs=(5.0, 15.0),
        sleep=sleeps.append,
        on_error=host.record_tool_error,
    )
    host.dr = dr

    r1 = host.dispatch("dr.submit", {"topic": "hangs forever", "provider": "chatgpt"})
    assert r1["ok"] is True
    dr.wait_all(timeout=5.0)

    st1 = host.dispatch("dr.status", {"job_id": r1["job_id"]})
    assert st1["ok"] is False
    assert st1["status"] == "failed"
    assert st1["error"] == "dr_timeout"
    assert st1["error_code"] == "dr_timeout"
    assert st1["http_status"] == 504
    assert len(st1["attempts"]) == 1  # strictly 0 retries on timeout!
    assert sleeps == []
    assert "[TOOL_ERROR]" in (run / "LIVE_PROGRESS.log").read_text(encoding="utf-8")

    # Both parent script AND spawned child `sleep 30` were killed via process group!
    assert pid_file.is_file()
    parent_pid, child_pid = (int(x) for x in pid_file.read_text().strip().split(","))
    time.sleep(0.1)
    assert not _pid_alive(parent_pid)
    assert not _pid_alive(child_pid)

    # Concurrency slot immediately freed -> next job runs cleanly!
    assert host.dispatch("dr.list", {})["quota"]["active"] == 0
    r2 = host.dispatch("dr.submit", {"topic": "after timeout", "provider": "gemini"})
    assert r2["ok"] is True
    dr.wait_all(timeout=5.0)
    assert host.dispatch("dr.status", {"job_id": r2["job_id"]})["status"] == "done"


def test_dr_close_terminates_active_subprocesses(tmp_path):
    pid_file = tmp_path / "close_pids.txt"
    behavior = tmp_path / "behavior.json"
    behavior.write_text(json.dumps({
        "chatgpt_dr": [{"spawn_sleep_pid_file": str(pid_file)}],
    }), encoding="utf-8")
    mock_bin = _write_scripted_web_research(tmp_path / "mock-wr", behavior)

    host, run, private = _make_host(tmp_path / "h7", live=True)
    dr = DeepResearchManager(
        run, private, live=True, web_research_bin=mock_bin,
        daily_ledger_path=tmp_path / "ledger.json",
        gateway_health_url=None,
        job_timeout_sec=60.0,
        kill_grace_sec=0.2,
    )
    dr.submit("long running close test", provider="chatgpt")
    deadline = time.time() + 3.0
    while not pid_file.is_file() and time.time() < deadline:
        time.sleep(0.03)
    assert pid_file.is_file()
    parent_pid, child_pid = (int(x) for x in pid_file.read_text().strip().split(","))
    assert _pid_alive(child_pid)

    dr.close(timeout=5.0)
    time.sleep(0.1)
    assert not _pid_alive(parent_pid)
    assert not _pid_alive(child_pid)


def test_dr_near_deadline_guard_and_replay_403(tmp_path):
    now = 1_800_000_000.0
    health_state = {"status": 200, "body": {"ok": True}}
    with _mock_health_server(health_state) as (health_url, state):
        # Near deadline: 599s left < 600s -> 400 dr_insufficient_time_remaining, 0 quota, 0 /health hits
        host, run, private = _make_host(tmp_path / "h8", live=True, deadline=now + 599.0)
        dr = DeepResearchManager(
            run, private, live=True,
            daily_ledger_path=tmp_path / "ledger.json",
            gateway_health_url=health_url,
            research_end=now + 599.0,
            min_remaining_sec=600.0,
            clock=lambda: now,
            on_error=host.record_tool_error,
        )
        host.dr = dr
        res = host.dispatch("dr.submit", {"topic": "too late", "provider": "auto"})
        assert res["ok"] is False
        assert res["error_code"] == "dr_insufficient_time_remaining"
        assert res["http_status"] == 400
        assert state.get("hits", 0) == 0
        listed = host.dispatch("dr.list", {})
        assert listed["quota"]["run_used"] == 0 and listed["quota"]["day_used"] == 0

        # Replay mode unconditionally 403 even near deadline
        replay_host, r_run, r_priv = _make_host(tmp_path / "h9", live=False, deadline=now + 10.0)
        r_res = replay_host.dispatch("dr.submit", {"topic": "replay check", "provider": "both"})
        assert r_res["ok"] is False and r_res["error_code"] == "dr_disabled_in_replay" and r_res["http_status"] == 403


def test_kaggle_host_accepts_chatgpt_online_and_explicit_blind_modes(tmp_path):
    behavior = tmp_path / "behavior.json"
    behavior.write_text("{}", encoding="utf-8")
    web_research = _write_scripted_web_research(tmp_path / "mock-wr", behavior)
    host, run, private = _make_host(tmp_path / "host")
    with _mock_health_server({}) as (health_url, health):
        dr = DeepResearchManager(
            run, private, live=True, web_research_bin=web_research,
            max_per_run=8, gateway_health_url=health_url,
        )
        host.dr = dr
        try:
            topic = "仅按题面独立推导"
            forbidden = ("instant", "chatgpt_instant", "chatgpt_chat")
            for provider in ("both", "unknown", *forbidden):
                code, res = host.http_dispatch("POST", "/v1/dr/submit", {"topic": topic, "provider": provider})
                assert code == 403
                assert res["error_code"] == ("dr_provider_instant_forbidden" if provider in forbidden else "dr_provider_not_allowed")
            assert health.get("hits", 0) == 0
            assert dr.list_jobs()["quota"]["run_used"] == 0

            for provider in (*DR_PROVIDERS, "auto", "", "gemini"):
                expected = provider if provider in DR_PROVIDERS else ("gemini_dr" if provider == "gemini" else "chatgpt_dr")
                code, res = host.http_dispatch("POST", "/v1/dr/submit", {"topic": topic, "provider": provider})
                assert code == 200 and res["providers"] == [expected]
                dr.wait_all(timeout=5)
                status = dr.status(res["job_id"])
                assert status["status"] == "done"
                report = run / Path(status["report_path"]).relative_to("/inputs/gen2")
                assert report.read_text(encoding="utf-8") == f"# Report ({expected})\nTopic: {topic}\n"

            behavior.write_text(json.dumps({"gemini_chat": [{"mode": "fail"}]}), encoding="utf-8")
            code, response = host.http_dispatch("POST", "/v1/dr/submit", {"topic": topic, "provider": "gemini_chat"})
            assert code == 200
            dr.wait_all(timeout=5)
            failed = dr.status(response["job_id"])
            assert failed["status"] == "failed" and failed["provider"] == "gemini_chat"
            assert (tmp_path / "behavior_counters/gemini_dr.count").read_text() == "2"
        finally:
            dr.close()


def test_cli_dr_lists_four_channels_and_gen2_run_dr_defaults(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    cli_path = repo / "integrations/gen2_thin/cli.py"
    proc = subprocess.run(
        [sys.executable, str(cli_path), "dr", "submit", "--help"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0
    assert "both" not in proc.stdout and "instant" not in proc.stdout
    assert "chatgpt_pro" in proc.stdout
    assert "gemini_chat" in proc.stdout

    # Verify default DR manager limits (10/run, 50/day, 2400s timeout, 600s min remaining)
    now = 1_800_000_000.0
    dr_defaults = DeepResearchManager(tmp_path / "rdef", tmp_path / "pdef", live=False, clock=lambda: now)
    assert dr_defaults.max_per_run == 10
    assert dr_defaults.max_per_day == 50
    assert dr_defaults.job_timeout_sec == 2400.0
    assert dr_defaults.min_remaining_sec == 600.0
    # research_end bounds effective timeout when remaining < job_timeout_sec
    dr_bounded = DeepResearchManager(
        tmp_path / "rbnd", tmp_path / "pbnd", live=False,
        research_end=now + 900.0, clock=lambda: now,
    )
    assert dr_bounded._effective_timeout() == pytest.approx(900.0)
    dr_wide = DeepResearchManager(
        tmp_path / "rwide", tmp_path / "pwide", live=False,
        research_end=now + 5000.0, clock=lambda: now,
    )
    assert dr_wide._effective_timeout() == pytest.approx(2400.0)

    # Verify gen2_run CLI exposes --dr-max-per-run, --dr-max-per-day, --dr-timeout, --dr-min-remaining
    run_proc = subprocess.run(
        [sys.executable, str(repo / "scripts/gen2_run.py"), "--help"],
        capture_output=True, text=True, check=False,
    )
    assert run_proc.returncode == 0
    for flag in ("--dr-max-per-run", "--dr-max-per-day", "--dr-timeout", "--dr-min-remaining"):
        assert flag in run_proc.stdout


# ==============================================================================
# 6. ModelRelay Pre-Stream Transient Retry Backoff (2s, 6s, 15s) & 0-Retry Hard Errors
# ==============================================================================

def _ok_sse_reply():
    class FakeSSE:
        status = 200

        def __init__(self):
            self._chunks = [
                (
                    b'data: {"type":"response.created","response":{"id":"resp_ok","model":"gen2-fixture"}}\n\n'
                    b'data: {"type":"response.completed","response":{"id":"resp_ok","model":"gen2-fixture",'
                    b'"usage":{"input_tokens":10,"output_tokens":5}}}\n\n'
                ),
            ]

        def getheader(self, name, default=None):
            return "text/event-stream" if name.lower() == "content-type" else default

        def isclosed(self):
            return not self._chunks

        def read1(self, n):
            return self._chunks.pop(0) if self._chunks else b""

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self._chunks.clear()

    return SimpleNamespace(close=lambda: None), FakeSSE()


def _status_reply(code: int, content_type: str = "application/json"):
    class FakeErr:
        status = code

        def getheader(self, name, default=None):
            return content_type if name.lower() == "content-type" else default

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    return SimpleNamespace(close=lambda: None), FakeErr()


def test_model_relay_widened_transient_502_and_connection_error_backoff_heals(tmp_path):
    assert DEFAULT_RETRY_BACKOFFS == (2.0, 6.0, 15.0)
    calls = []
    sleeps = []

    class Flaky502Transport:
        key = None

        def request(self, endpoint, body, session, timeout):
            calls.append(len(calls) + 1)
            if len(calls) <= 3:
                return _status_reply(502)
            return _ok_sse_reply()

    budget = RequestBudget(tmp_path / "b1.db", "run-502", time.time() + 120, **fixture_budget())
    with TemporaryDirectory(prefix="g2mr1-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock, Flaky502Transport(), tmp_path / "relay1.jsonl",
            budget=budget, endpoint="/v1/responses", sleep=sleeps.append,
        )
        assert relay.retries == 3
        assert relay.retry_backoffs == (2.0, 6.0, 15.0)
        with serve(relay):
            with closing(UnixHTTPConnection(sock, timeout=10)) as conn:
                payload = json.dumps({"stream": True, "model": "gen2-fixture", "input": "hi"}).encode()
                conn.request("POST", "/v1/responses", payload, {"Content-Type": "application/json", "Content-Length": str(len(payload))})
                resp = conn.getresponse()
                body = resp.read()
                assert resp.status == 200
                assert b"response.completed" in body

    assert len(calls) == 4
    assert sleeps == [2.0, 6.0, 15.0]

    # Pre-stream connection error / RemoteDisconnected heals on attempt 3 with [2.0, 6.0]
    conn_calls = []
    conn_sleeps = []

    class FlakyDisconnectSub:
        key = None
        policy = "pause"

        def quota(self):
            return {"policy": "pause", "used_percent": 5.0, "pause_until": None, "low": False}

        def request(self, endpoint, body, session, timeout):
            conn_calls.append(len(conn_calls) + 1)
            if len(conn_calls) == 1:
                raise ConnectionResetError("proxy node failover")
            if len(conn_calls) == 2:
                raise http_client.RemoteDisconnected("remote closed")
            return _ok_sse_reply()

    budget2 = RequestBudget(tmp_path / "b2.db", "run-conn", time.time() + 120, **fixture_budget())
    with TemporaryDirectory(prefix="g2mr2-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay2 = ModelRelay(
            sock, None, tmp_path / "relay2.jsonl",
            budget=budget2, subscription=FlakyDisconnectSub(), endpoint="/v1/responses",
            sleep=conn_sleeps.append,
        )
        with serve(relay2):
            with closing(UnixHTTPConnection(sock, timeout=10)) as conn:
                payload = json.dumps({"stream": True, "model": "gen2-fixture", "input": "hi"}).encode()
                conn.request("POST", "/v1/responses", payload, {"Content-Type": "application/json", "Content-Length": str(len(payload))})
                resp = conn.getresponse()
                body = resp.read()
                assert resp.status == 200
                assert b"response.completed" in body

    assert len(conn_calls) == 3
    assert conn_sleeps == [2.0, 6.0]


@pytest.mark.parametrize("hard_status", (400, 401, 402, 403, 404, 409))
def test_model_relay_strictly_zero_retries_on_4xx_hard_errors(tmp_path, hard_status):
    calls = []
    sleeps = []

    class HardErrTransport:
        key = None

        def request(self, endpoint, body, session, timeout):
            calls.append(hard_status)
            return _status_reply(hard_status)

    budget = RequestBudget(tmp_path / f"b-{hard_status}.db", f"run-{hard_status}", time.time() + 120, **fixture_budget())
    with TemporaryDirectory(prefix="g2mr4xx-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock, HardErrTransport(), tmp_path / f"relay-{hard_status}.jsonl",
            budget=budget, endpoint="/v1/responses", sleep=sleeps.append,
        )
        with serve(relay):
            with closing(UnixHTTPConnection(sock, timeout=10)) as conn:
                payload = json.dumps({"stream": True, "model": "gen2-fixture", "input": "hi"}).encode()
                conn.request("POST", "/v1/responses", payload, {"Content-Type": "application/json", "Content-Length": str(len(payload))})
                resp = conn.getresponse()
                _ = resp.read()
                assert resp.status != 200

    assert len(calls) == 1
    assert sleeps == []


def test_model_relay_mid_stream_disconnect_never_retries(tmp_path):
    calls = []
    sleeps = []

    class MidStreamDropSSE:
        status = 200

        def __init__(self):
            self._step = 0

        def getheader(self, name, default=None):
            return "text/event-stream" if name.lower() == "content-type" else default

        def isclosed(self):
            return False

        def read1(self, n):
            self._step += 1
            if self._step == 1:
                return b'data: {"type":"response.created","response":{"id":"resp_drop","model":"gen2-fixture"}}\n\n'
            raise ConnectionResetError("mid-stream drop")

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    class MidStreamDropTransport:
        key = None

        def request(self, endpoint, body, session, timeout):
            calls.append(1)
            return SimpleNamespace(close=lambda: None), MidStreamDropSSE()

    budget = RequestBudget(tmp_path / "b-mid.db", "run-mid", time.time() + 120, **fixture_budget())
    with TemporaryDirectory(prefix="g2mrmid-", dir="/tmp") as sdir:
        sock = Path(sdir) / "model.sock"
        relay = ModelRelay(
            sock, MidStreamDropTransport(), tmp_path / "relay-mid.jsonl",
            budget=budget, endpoint="/v1/responses", sleep=sleeps.append,
        )
        with serve(relay):
            with closing(UnixHTTPConnection(sock, timeout=10)) as conn:
                payload = json.dumps({"stream": True, "model": "gen2-fixture", "input": "hi"}).encode()
                conn.request("POST", "/v1/responses", payload, {"Content-Type": "application/json", "Content-Length": str(len(payload))})
                resp = conn.getresponse()
                assert resp.status == 200
                _ = resp.read()

    assert len(calls) == 1


def test_dr_forwards_max_minutes_matching_effective_timeout_and_clamps(tmp_path):
    """DeepResearchManager forwards --max-minutes clamped to [5, 60] matching effective_timeout."""
    seen_args = tmp_path / "seen_max_minutes.json"
    cli = tmp_path / "mock-web-research"
    cli.write_text(
        f"""#!/usr/bin/env python3
import argparse, json, pathlib, sys
ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
pr = sub.add_parser("run")
pr.add_argument("--provider", required=True)
pr.add_argument("--prompt", required=True)
pr.add_argument("--slug", default="topic")
pr.add_argument("--remote-dir", required=True)
pr.add_argument("--max-minutes", type=int, required=True)
pr.add_argument("--model")
pr.add_argument("--thinking")
pr.add_argument("--cleanup")
pr.add_argument("--wait", action="store_true")
pr.add_argument("--json", action="store_true")
pr.add_argument("--request-id", required=True)
args = ap.parse_args()
out_dir = pathlib.Path(args.remote_dir)
out_dir.mkdir(parents=True, exist_ok=True)
report = out_dir / (args.slug + ".md")
report.write_text("# Report\\nmax_minutes=" + str(args.max_minutes) + "\\n", encoding="utf-8")
rec_path = pathlib.Path({str(seen_args)!r})
prev = json.loads(rec_path.read_text()) if rec_path.exists() else []
prev.append({{"provider": args.provider, "max_minutes": args.max_minutes}})
rec_path.write_text(json.dumps(prev))
print(json.dumps({{"job_id": "mm-1", "status": "done", "provider": args.provider, "gpu16_path": str(report)}}))
""",
        encoding="utf-8",
    )
    cli.chmod(0o755)

    with _mock_health_server({"status": 200, "body": {"ok": True}}) as (health_url, _state):
        # 1. Default 2400s -> 40 minutes
        run1, priv1 = tmp_path / "r1", tmp_path / "p1"
        run1.mkdir()
        priv1.mkdir()
        mgr1 = DeepResearchManager(
            run1, priv1, live=True, web_research_bin=cli,
            gateway_health_url=health_url, job_timeout_sec=2400.0,
            daily_ledger_path=tmp_path / "ledger1.json",
        )
        j1 = mgr1.submit("quantum dqi bounds", provider="chatgpt")
        for _ in range(50):
            if mgr1.status(j1["job_id"])["status"] != "running":
                break
            time.sleep(0.05)
        mgr1.close()

        # 2. Clamped to 60 when job_timeout_sec > 3600
        run2, priv2 = tmp_path / "r2", tmp_path / "p2"
        run2.mkdir()
        priv2.mkdir()
        mgr2 = DeepResearchManager(
            run2, priv2, live=True, web_research_bin=cli,
            gateway_health_url=health_url, job_timeout_sec=5400.0,
            daily_ledger_path=tmp_path / "ledger2.json",
        )
        j2 = mgr2.submit("quantum invsqrt bounds", provider="gemini")
        for _ in range(50):
            if mgr2.status(j2["job_id"])["status"] != "running":
                break
            time.sleep(0.05)
        mgr2.close()

        # 3. Bounded by research_end and floored at 5
        now = time.time()
        run3, priv3 = tmp_path / "r3", tmp_path / "p3"
        run3.mkdir()
        priv3.mkdir()
        mgr3 = DeepResearchManager(
            run3, priv3, live=True, web_research_bin=cli,
            gateway_health_url=health_url, job_timeout_sec=2400.0,
            research_end=now + 120.0, min_remaining_sec=10.0,
            daily_ledger_path=tmp_path / "ledger3.json",
        )
        j3 = mgr3.submit("quantum dfthcsos bounds", provider="chatgpt")
        for _ in range(50):
            if mgr3.status(j3["job_id"])["status"] != "running":
                break
            time.sleep(0.05)
        mgr3.close()

    recorded = json.loads(seen_args.read_text(encoding="utf-8"))
    assert [row["max_minutes"] for row in recorded] == [40, 60, 5]
