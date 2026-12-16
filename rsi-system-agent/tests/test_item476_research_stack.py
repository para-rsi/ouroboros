"""Focused unit tests for Item #476 three-tier research stack (incl. S1-S6, M2-M4, M6)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
import time
from types import SimpleNamespace

import pytest

from integrations.ouroboros_core.deep_research import (
    DEFAULT_GATEWAY_HEALTH_URL,
    DR_PROVIDERS,
    DeepResearchError,
    DeepResearchManager,
    DisabledDRAdapter,
    normalize_dr_provider,
    verify_report_urls,
)
from integrations.ouroboros_core.profile import parse_profile
from integrations.ouroboros_core.quota_routing import PhanthyQuotaCache
from integrations.ouroboros_ops import control_plane, proxy_guard, research_tools, run_policy, run_routing


def _chmod600(path: Path) -> Path:
    path.touch()
    path.chmod(0o600)
    return path


def _wait_job(dr: DeepResearchManager, job_id: str, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = dr.status(job_id)
        if st["status"] != "running":
            return st
        time.sleep(0.02)
    return dr.status(job_id)


def _write_exec(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_l1_web_search_tavily_serper_failover_and_audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_p = _chmod600(tmp_path / "search.env")
    env_p.write_text("TAVILY_API_KEY=tv_secret_123456\nSERPER_API_KEY=sp_secret_654321\n", encoding="utf-8")
    audit_p = tmp_path / "research-audit.jsonl"
    monkeypatch.setattr(control_plane, "local_private", lambda p: p)
    monkeypatch.setattr(control_plane, "gpu16_only", lambda: None)
    monkeypatch.setattr(research_tools, "gpu16_only", lambda: None)

    class _FailTavilyTx:
        def post_json(self, url, data, headers):
            if "tavily" in url:
                raise proxy_guard.SearchTransportError("search_provider_http_429", "HTTP 429 tv_secret_123456", http_status=429)
            return {"organic": [{"title": "Serper Hit sp_secret_654321", "snippet": "Good result", "link": "https://example.org/doc?a=1"}]}

    ws = research_tools.WebSearch(env_p, fetch=_FailTavilyTx(), audit_log=audit_p)
    res = ws.search("tavily", "ooxml docx redline", limit=3)

    assert res["ok"] is True
    assert res["requested_provider"] == "tavily"
    assert res["actual_provider"] == "serper"
    assert res["provider"] == "serper"
    assert res["fallback_reason"] == "search_provider_http_429"
    assert len(res["results"]) == 1
    assert "sp_secret_654321" not in res["results"][0]["title"]
    assert "tv_secret_123456" not in audit_p.read_text(encoding="utf-8")
    audit_row = json.loads(audit_p.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert audit_row["requested_provider"] == "tavily"
    assert audit_row["actual_provider"] == "serper"
    assert audit_row["fallback_reason"] == "search_provider_http_429"

    # Reverse direction: Serper timeout -> Tavily
    class _FailSerperTx:
        def post_json(self, url, data, headers):
            if "serper" in url:
                raise proxy_guard.SearchTransportError("search_timeout", "timed out", http_status=504)
            return {"results": [{"title": "Tavily Backup", "content": "Backup snippet", "url": "https://example.com/ok"}]}

    ws2 = research_tools.WebSearch(env_p, fetch=_FailSerperTx(), audit_log=audit_p)
    res2 = ws2.search("serper", "ooxml", limit=2)
    assert res2["ok"] is True
    assert res2["requested_provider"] == "serper"
    assert res2["actual_provider"] == "tavily"
    assert res2["fallback_reason"] == "search_timeout"


def test_l1_github_repo_search_zero_credit_no_leak_and_401_retry_failure_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit_p = tmp_path / "gh-audit.jsonl"
    monkeypatch.setattr(research_tools, "gpu16_only", lambda: None)

    class _FakeGhTx:
        def __init__(self):
            self.seen_headers = []

        def get_json(self, url, headers=None):
            self.seen_headers.append(dict(headers or {}))
            if "Authorization" in (headers or {}) and len(self.seen_headers) == 1:
                raise proxy_guard.SearchTransportError("search_provider_http_401", "HTTP 401 gho_topsecret_token", http_status=401)
            return {
                "items": [
                    {
                        "full_name": "genspark-ai/genoffice",
                        "stargazers_count": 420,
                        "license": {"spdx_id": "Apache-2.0", "name": "Apache License 2.0"},
                        "pushed_at": "2026-12-10T00:00:00Z",
                        "archived": False,
                        "description": "OOXML engine gho_topsecret_token",
                        "html_url": "https://github.com/genspark-ai/genoffice",
                    }
                ]
            }

    tx = _FakeGhTx()
    bws = run_routing.BoundedWebSearch(tmp_path / "unused.env", max_calls_per_run=1, fetch=tx, audit_log=audit_p)
    bws._inner._gh_token_loader = lambda: "gho_topsecret_token"

    res = bws.search("github", "ooxml docx", limit=3)
    assert res["ok"] is True and res["search_credits_used"] == 0
    assert bws.calls == 0 and bws.github_calls == 1
    assert len(tx.seen_headers) == 2 and "Authorization" not in tx.seen_headers[1]
    item = res["results"][0]
    assert set(item.keys()) == {"full_name", "stars", "license", "pushed_at", "archived", "description", "html_url"}
    assert "gho_topsecret_token" not in item["description"]
    assert "gho_topsecret_token" not in audit_p.read_text(encoding="utf-8")

    # M6: 401 -> anonymous retry also fails (429) -> must still emit one error audit record
    audit_fail = tmp_path / "gh-audit-fail.jsonl"

    class _FailRetryGhTx:
        def get_json(self, url, headers=None):
            if "Authorization" in (headers or {}):
                raise proxy_guard.SearchTransportError("search_provider_http_401", "HTTP 401 gho_topsecret_token", http_status=401)
            raise proxy_guard.SearchTransportError("search_provider_http_429", "HTTP 429 rate limited", http_status=429)

    ws_fail = research_tools.WebSearch(tmp_path / "unused.env", fetch=_FailRetryGhTx(), audit_log=audit_fail, gh_token_loader=lambda: "gho_topsecret_token")
    with pytest.raises(proxy_guard.SearchTransportError) as exc:
        ws_fail.search("github", "ooxml", limit=2)
    assert exc.value.http_status == 429
    rows = [json.loads(ln) for ln in audit_fail.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 1
    assert rows[0]["status"] == "error" and rows[0]["http_status"] == 429
    assert "gho_topsecret_token" not in audit_fail.read_text(encoding="utf-8")


def test_l2_url_liveness_buckets_and_dead_404_note() -> None:
    md = (
        "# Report\n"
        "- Live: https://github.com/genspark-ai/genoffice\n"
        "- Bot: https://pubs.acs.org/doi/10.1021/test\n"
        "- Dead: https://github.com/fake-org/missing-repo\n"
        "- Err: https://slow.example.org/timeout\n"
    )
    table = {
        "https://github.com/genspark-ai/genoffice": {"url": "https://github.com/genspark-ai/genoffice", "status": 200, "bucket": "live"},
        "https://pubs.acs.org/doi/10.1021/test": {"url": "https://pubs.acs.org/doi/10.1021/test", "status": 403, "bucket": "anti_bot"},
        "https://github.com/fake-org/missing-repo": {"url": "https://github.com/fake-org/missing-repo", "status": 404, "bucket": "dead_404"},
        "https://slow.example.org/timeout": {"url": "https://slow.example.org/timeout", "status": 0, "bucket": "error"},
    }
    res = verify_report_urls(md, probe_fn=lambda u: table[u])
    assert res["checked"] == 4 and res["live"] == 1 and res["anti_bot"] == 1 and res["dead_404"] == 1 and res["error"] == 1
    assert res["dead_404_urls"] == ["https://github.com/fake-org/missing-repo"]


def test_l2_gptr_explicit_and_auto_fallback_paths_and_s4_m2_m3(tmp_path: Path) -> None:
    assert "gpt_researcher" in DR_PROVIDERS
    assert normalize_dr_provider("gptr") == "gpt_researcher"
    assert DEFAULT_GATEWAY_HEALTH_URL == "http://127.0.0.1:18795/health"

    def fake_gptr(job):
        return {
            "report": f"# Fast DR\nSee https://github.com/org/live and https://github.com/org/dead for {job['topic']}",
            "search_provider": "tavily->serper",
            "search_fallback_reason": "tavily_http_429",
            "search_calls": 5,
        }

    def fake_verifier(md: str):
        return {"checked": 2, "live": 1, "anti_bot": 0, "dead_404": 1, "error": 0, "dead_404_urls": ["https://github.com/org/dead"], "elapsed_s": 0.12}

    now = 1_700_000_000.0
    # S4: default DR_PROVIDERS containing "auto" must resolve to concrete web provider (never literal "auto")
    seen_web_provs: list[str] = []
    dr_auto = DeepResearchManager(
        tmp_path / "r_s4",
        tmp_path / "p_s4",
        live=True,
        allowed_providers=DR_PROVIDERS,
        default_provider="auto",
        research_end=now + 3600.0,
        clock=lambda: now,
        health_checker=lambda: (True, "ok"),
        runner=lambda j: (seen_web_provs.append(j["actual_provider"]), {"report": "web ok"})[1],
    )
    s4_sub = dr_auto.submit("concrete provider check", provider="auto")
    assert s4_sub["actual_provider"] == "chatgpt_dr"
    st_s4 = _wait_job(dr_auto, s4_sub["job_id"])
    assert st_s4["status"] == "done" and seen_web_provs == ["chatgpt_dr"]

    # Explicit gpt_researcher only requires >=240s and ignores 18795 health failure
    dr_exp = DeepResearchManager(
        tmp_path / "r1",
        tmp_path / "p1",
        live=True,
        allowed_providers=("gemini_dr", "gpt_researcher"),
        research_end=now + 300.0,
        clock=lambda: now,
        health_checker=lambda: (False, "connection_refused"),
        gptr_runner=fake_gptr,
        url_verifier=fake_verifier,
    )
    sub = dr_exp.submit("explicit fast dr", provider="gpt_researcher")
    assert sub["actual_provider"] == "gpt_researcher" and sub["fallback_reason"] is None
    st = _wait_job(dr_exp, sub["job_id"])
    assert st["status"] == "done" and st["search_provider"] == "tavily->serper" and st["search_calls"] == 5
    md_text = (tmp_path / "r1" / "dr" / sub["job_id"] / f"{sub['job_id']}.md").read_text(encoding="utf-8")
    assert "[Host URL 校验注记]" in md_text and "https://github.com/org/dead" in md_text

    # Reject explicit gpt_researcher when remaining time < 240s
    dr_short = DeepResearchManager(
        tmp_path / "r_short",
        tmp_path / "p_short",
        live=True,
        allowed_providers=("gpt_researcher",),
        research_end=now + 120.0,
        clock=lambda: now,
        gptr_runner=fake_gptr,
        url_verifier=fake_verifier,
    )
    with pytest.raises(DeepResearchError) as exc_short:
        dr_short.submit("too little time", provider="gpt_researcher")
    assert exc_short.value.error_code == "dr_insufficient_time"

    # M2: dr_min_remaining=3600 must NOT be bypassed by auto web route when rem=2000s
    dr_m2 = DeepResearchManager(
        tmp_path / "r_m2",
        tmp_path / "p_m2",
        live=True,
        allowed_providers=("gemini_dr", "gpt_researcher"),
        min_remaining_sec=3600.0,
        research_end=now + 2000.0,
        clock=lambda: now,
        health_checker=lambda: (True, "ok"),
        gptr_runner=fake_gptr,
        url_verifier=fake_verifier,
    )
    sub_m2 = dr_m2.submit("respect min_remaining_sec", provider="auto")
    assert sub_m2["actual_provider"] == "gpt_researcher"
    assert sub_m2["fallback_reason"] == "remaining_time_below_3600s"
    assert _wait_job(dr_m2, sub_m2["job_id"])["status"] == "done"

    # M3: runtime fallback (unaccepted web DR -> GPTR) where GPTR also fails must preserve actual_provider & fallback_reason
    def fail_web_unaccepted(job):
        raise DeepResearchError("dr_submit_rejected", "502 rejected", http_status=502, accepted=False)

    def fail_gptr(job):
        raise DeepResearchError("dr_infra_failed", "gptr boom", http_status=502, accepted=False)

    dr_m3 = DeepResearchManager(
        tmp_path / "r_m3",
        tmp_path / "p_m3",
        live=True,
        allowed_providers=("gemini_dr", "gpt_researcher"),
        research_end=now + 3600.0,
        clock=lambda: now,
        health_checker=lambda: (True, "ok"),
        runner=fail_web_unaccepted,
        gptr_runner=fail_gptr,
    )
    sub_m3 = dr_m3.submit("fallback then fail", provider="auto")
    st_m3 = _wait_job(dr_m3, sub_m3["job_id"])
    assert st_m3["status"] == "infra_failed"
    assert st_m3["requested_provider"] == "auto"
    assert st_m3["actual_provider"] == "gpt_researcher"
    assert st_m3["provider"] == "gpt_researcher"
    assert st_m3["fallback_reason"] == "web_dr_submit_failed:dr_submit_rejected"
    assert st_m3["refunded"] is True


def test_s1_s2_subprocess_sigterm_sigkill_reap_close_and_shared_deadline(tmp_path: Path) -> None:
    # S1 & S2: fake CLI that ignores SIGTERM and records PID so we verify SIGKILL + reaping + short <60s timeout respected
    pid_file = tmp_path / "child.pid"
    stub_py = _write_exec(
        tmp_path / "stub_gptr_py.sh",
        f"""#!/usr/bin/env python3
import os, signal, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
open({str(pid_file)!r}, "w").write(str(os.getpid()))
time.sleep(60)
""",
    )
    key_file = _chmod600(tmp_path / "api-key")
    key_file.write_text("dummy_personal_key_123456\n", encoding="utf-8")
    env_file = _chmod600(tmp_path / "search.env")
    env_file.write_text("TAVILY_API_KEY=tv_dummy_123456\n", encoding="utf-8")

    # Test short timeout (<60s is NOT inflated!) + SIGTERM->SIGKILL reaping
    t0 = time.monotonic()
    dr = DeepResearchManager(
        tmp_path / "r_s1",
        tmp_path / "p_s1",
        live=True,
        allowed_providers=("gpt_researcher",),
        job_timeout_sec=0.8,
        kill_grace_sec=0.2,
        gptr_python=stub_py,
        gptr_api_key_file=key_file,
        search_env_file=env_file,
        gptr_min_remaining_total_credits=None,
    )
    sub = dr.submit("hang test", provider="gpt_researcher")
    st = _wait_job(dr, sub["job_id"], timeout=5.0)
    elapsed = time.monotonic() - t0
    assert st["status"] == "infra_failed" and "timed out" in (st["error"] or "")
    assert elapsed < 4.0  # proves 0.8s timeout was NOT inflated to 60s
    assert pid_file.is_file()
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)

    # Test close() terminates and reaps active in-flight subprocess
    pid_file2 = tmp_path / "child2.pid"
    stub_py2 = _write_exec(
        tmp_path / "stub_gptr_py2.sh",
        f"""#!/usr/bin/env python3
import os, signal, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
open({str(pid_file2)!r}, "w").write(str(os.getpid()))
time.sleep(60)
""",
    )
    dr2 = DeepResearchManager(
        tmp_path / "r_close",
        tmp_path / "p_close",
        live=True,
        allowed_providers=("gpt_researcher",),
        job_timeout_sec=30.0,
        kill_grace_sec=0.2,
        gptr_python=stub_py2,
        gptr_api_key_file=key_file,
        search_env_file=env_file,
        gptr_min_remaining_total_credits=None,
    )
    dr2.submit("close test", provider="gpt_researcher")
    for _ in range(100):
        if pid_file2.is_file():
            break
        time.sleep(0.02)
    assert pid_file2.is_file()
    child_pid2 = int(pid_file2.read_text(encoding="utf-8").strip())
    dr2.close()
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid2, 0)


def test_s3_gptr_personal_quota_reserve_blocks_and_refunds(tmp_path: Path) -> None:
    called = []
    qc = PhanthyQuotaCache(probe_fn=lambda: {"total_remaining_credits": 1200, "total_credits": 35000, "window_kind": "daily"})
    ledger = tmp_path / "daily.json"
    dr = DeepResearchManager(
        tmp_path / "r_s3",
        tmp_path / "p_s3",
        live=True,
        allowed_providers=("gpt_researcher",),
        daily_ledger_path=ledger,
        quota_cache=qc,
        gptr_min_remaining_total_credits=3000,
        gptr_runner=lambda j: (called.append(j), {"report": "should not run"})[1],
    )
    sub = dr.submit("quota low check", provider="gpt_researcher")
    st = _wait_job(dr, sub["job_id"])
    assert not called
    assert st["status"] == "infra_failed"
    assert "quota" in (st["error"] or "").lower()
    assert st["refunded"] is True
    assert dr.list_jobs()["remaining"] == dr.max_per_run


def test_s5_accepted_web_dr_wait_failure_no_fallback_no_wipe_no_refund(tmp_path: Path) -> None:
    # Fake web-research CLI: `run` accepts & returns job_id + writes partial report; `get --wait` fails
    fake_cli = _write_exec(
        tmp_path / "fake-web-research",
        """#!/usr/bin/env python3
import json, pathlib, sys
cmd = sys.argv[1]
if cmd == "run":
    rdir = pathlib.Path(sys.argv[sys.argv.index("--remote-dir") + 1])
    (rdir / "partial-web.md").write_text("# Partial Web Report\\n", encoding="utf-8")
    print(json.dumps({"job_id": "web-job-999", "status": "queued"}))
    sys.exit(0)
if cmd == "get":
    sys.stderr.write("poll HTTP 502 gateway blip\\n")
    sys.exit(1)
sys.exit(2)
""",
    )
    gptr_called = []
    now = 1_700_000_000.0
    dr = DeepResearchManager(
        tmp_path / "r_s5",
        tmp_path / "p_s5",
        live=True,
        web_research_bin=fake_cli,
        allowed_providers=("chatgpt_dr", "gpt_researcher"),
        default_provider="auto",
        research_end=now + 3600.0,
        clock=lambda: now,
        health_checker=lambda: (True, "ok"),
        gptr_runner=lambda j: (gptr_called.append(j), {"report": "must not double-run"})[1],
    )
    sub = dr.submit("accepted then wait fail", provider="auto")
    st = _wait_job(dr, sub["job_id"])
    assert not gptr_called  # NO double-run GPTR!
    assert st["status"] == "infra_failed"
    assert st["web_accepted"] is True
    assert st["remote_job_id"] == "web-job-999"
    assert st["refunded"] is False  # NO false refund!
    assert (tmp_path / "r_s5" / "dr" / sub["job_id"] / "partial-web.md").is_file()  # Existing report NOT wiped!


def test_s6_m4_gptr_worker_rejects_all_failed_retrieval_and_records_meta(tmp_path: Path) -> None:
    # Build a fake gpt_researcher package in tmp_path where Tavily & Serper both fail and writer returns "No sources were retrieved"
    pkg = tmp_path / "fake_pkgs" / "gpt_researcher"
    (pkg / "retrievers" / "tavily").mkdir(parents=True)
    (pkg / "retrievers" / "serper").mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        """
class GPTResearcher:
    def __init__(self, query, report_type="research_report", verbose=False):
        self.query = query
        self.visited_urls = []
        self.sub_queries = [query]
        self.context = []
    async def conduct_research(self):
        from gpt_researcher.retrievers.tavily.tavily_search import TavilySearch
        TavilySearch(self.query).search(max_results=5)
        return []
    async def write_report(self):
        return "No sources were retrieved for this query."
""",
        encoding="utf-8",
    )
    (pkg / "retrievers" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "retrievers" / "tavily" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "retrievers" / "tavily" / "tavily_search.py").write_text(
        """
class TavilySearch:
    def __init__(self, query, headers=None, topic="general", query_domains=None):
        self.query, self.topic, self.query_domains = query, topic, query_domains
    def _search(self, *a, **kw):
        raise RuntimeError("tavily down 429")
    def search(self, max_results=10):
        return []
""",
        encoding="utf-8",
    )
    (pkg / "retrievers" / "serper" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "retrievers" / "serper" / "serper.py").write_text(
        """
class SerperSearch:
    def __init__(self, query, query_domains=None):
        self.query, self.query_domains = query, query_domains
    def search(self, max_results=7):
        raise RuntimeError("serper down 429")
""",
        encoding="utf-8",
    )
    wrapper_py = _write_exec(
        tmp_path / "fake_gptr_python.sh",
        f"""#!/usr/bin/env python3
import sys
sys.path.insert(0, {str(tmp_path / 'fake_pkgs')!r})
args = [a for a in sys.argv[1:] if a not in ("-I", "-B")]
script = args[0]
sys.argv = args
import runpy
runpy.run_path(script, run_name="__main__")
""",
    )
    key_file = _chmod600(tmp_path / "api-key")
    key_file.write_text("dummy_key_123456\n", encoding="utf-8")
    env_file = _chmod600(tmp_path / "search.env")
    env_file.write_text("TAVILY_API_KEY=tv_dummy_123456\nSERPER_API_KEY=sp_dummy_123456\n", encoding="utf-8")

    dr = DeepResearchManager(
        tmp_path / "r_s6",
        tmp_path / "p_s6",
        live=True,
        allowed_providers=("gpt_researcher",),
        gptr_python=wrapper_py,
        gptr_api_key_file=key_file,
        search_env_file=env_file,
        gptr_min_remaining_total_credits=None,
    )
    sub = dr.submit("all search down", provider="gpt_researcher")
    st = _wait_job(dr, sub["job_id"], timeout=10.0)
    # S6: must NOT be marked done when all searches failed / context empty
    assert st["status"] == "infra_failed"
    assert st["refunded"] is True
    # M4: failed GPTR run still exposes actual search_calls & search_provider from meta.json
    assert st["search_calls"] == 2
    assert st["search_provider"] == "tavily->serper"


def test_disabled_dr_adapter_and_research_offline_isolation() -> None:
    with pytest.raises(DeepResearchError) as exc:
        DisabledDRAdapter().submit("topic", provider="gpt_researcher")
    assert exc.value.error_code == "dr_disabled" and exc.value.http_status == 403

    prof = parse_profile(
        {
            "schema_version": "gen2-profile/v1",
            "line": "rsi-research",
            "target": {"competition_or_board": "offline-demo", "mode": "replay"},
            "startpoint": {"mode": "greenfield", "startpoint_kind": "clean_skeleton"},
            "network_research": {
                "l3_dr": {
                    "enabled": True,
                    "default_provider": "gpt_researcher",
                    "allowed_providers": ["gpt_researcher"],
                }
            },
        }
    )
    assert prof["network_research"]["l3_dr"]["effective_enabled"] is False
    assert prof["network_research"]["l3_dr"]["adapter"] == "DisabledDRAdapter"

    args = SimpleNamespace(mode="live", task="research", _profile=prof, resume=False, no_tree_writeback=False, asset_policy=None)
    ctrls = run_policy.resolve_launch_controls(args)
    assert ctrls["network_research"]["l3_dr"]["effective_enabled"] is False
    assert ctrls["network_research"]["l3_dr"]["adapter"] == "DisabledDRAdapter"
