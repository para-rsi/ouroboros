"""Comprehensive v0.1.2 tests & 4-case historical decision-point short replay benchmark:
1. rsi-skills-2.0.0 takeover, 1.0.0 rollback compatibility, offline/research auto-hiding of rsi-public-research & prior-art
2. Dynamic OPENING.md (GOAL.md verbatim top injection, GM_MEMO suppression for v2, mounted-only tool quick reference)
3. Subagent <=400-char self-contained short card in sol-worker.md & Director-only alt-worker.md
4. U-Local pure-fact 3-column Pi review template (no ranking, no next-step micro-tuning prescriptions)
5. Host-mediated rsi fetch & rsi paper (17891 proxy, per-hop private/loopback/host IP fail-closed, HTML/PDF parsing, audit log, offline disabled)
6. Director-only strictly rate-limited alt-worker (claude-fable-5-2): dual-layer director_only, max_calls=3, quota floor, 402 non-terminal degradation, /v1/messages/count_tokens block, unified telemetry dual-write
7. Headless compaction FALSIFIED.md (<=4096 B) + NOTES.md tail (6144 B), neutral continuation prompt, worst_slices promotion in status & eval.status
8. Live defaults (L2 allow_public with private/telemetry wall, L3 single-lane chatgpt max=2, alt-worker=True) & rsi-research locked OFF
"""

from __future__ import annotations

import ipaddress
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import socket
import sys
import threading
import time
import types
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_ops.proxy_guard import (
    DOWNLOAD_PROXY,
    ProxyFetchTransport,
    SearchTransportError,
    validate_public_fetch_url,
)
from integrations.gen2_ops.research_tools import PaperSearch, WebFetch
from integrations.gen2_thin import __version__ as GEN2_THIN_VERSION
from integrations.gen2_thin.deep_research import DeepResearchManager
from integrations.gen2_thin.egress_gate import EgressGate, resolve_route
from integrations.gen2_thin.executor import (
    DEFAULT_GOAL_TEXT,
    Pi,
    build_subagent_short_card,
    opening,
)
from integrations.gen2_thin.model_budget import Pricing, RequestBudget
from integrations.gen2_thin.model_relay import (
    GatewayTransport,
    ModelGatewayRoute,
    ModelRelay,
    UnixHTTPConnection,
    probe_phanthy_quota,
    read_single_line_key_file,
    serve,
)
from integrations.gen2_thin import cli
from integrations.gen2_thin.profile import SCHEMA_VERSION, parse_profile, validate_resume_policy
from integrations.gen2_thin.service import Host, HostSocket
from scripts import gen2_run


def _minimal_live_profile(**overrides) -> dict:
    doc = {
        "schema_version": SCHEMA_VERSION,
        "line": "kaggle-live",
        "target": {
            "competition_or_board": "enveda-casmi26-molecule-id-mass-spectra",
            "contract_path": "/tmp/fake/contract.json",
            "platform_config_path": "/tmp/fake/platform.json",
            "rules_path": "/tmp/fake/rules.md",
        },
        "startpoint": {"mode": "warm"},
        "resources": {"worker": "gpu16", "gpu_enabled": True, "gpus": 1},
        "timing_budget": {"seconds": 7200, "seal_buffer": 600, "early_finish": "deny"},
        "model_routing": {
            "auth_mode": "subscription",
            "model": "gpt-6.2-astra",
            "thinking": "high",
            "subagent_enabled": False,
        },
        "network_research": {},
        "submission": {"enabled": False, "accounts": [], "allow_main_account_explicit_ack": False},
        "post_run": {"auto_u_local": True, "update_tree_if_uncontested": True, "notify_on_complete": True},
    }
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(doc.get(k), dict):
            doc[k] = {**doc[k], **v}
        else:
            doc[k] = v
    return doc


# ==============================================================================
# 1. Version, Live Defaults & rsi-research Offline Lockout
# ==============================================================================

def test_v012_version_and_live_defaults_all_on_vs_rsi_research_locked_off():
    assert GEN2_THIN_VERSION == "0.1.7"

    # Live kaggle-live with empty network_research gets boss-approved live-all-on defaults
    live = parse_profile(_minimal_live_profile())
    nr = live["network_research"]
    assert nr["l1_search"]["enabled"] is True
    assert nr["l2_egress"]["enabled"] is True
    assert nr["l2_egress"]["allow_public"] is True
    assert nr["l2_egress"]["proxy_url"] == "http://127.0.0.1:17891"
    assert "mobile.events.data.microsoft.com" in nr["l2_egress"]["effective_blocked_domains"]
    assert nr["l3_dr"]["enabled"] is True
    assert nr["l3_dr"]["effective_enabled"] is True
    assert nr["l3_dr"]["default_provider"] == "chatgpt_dr"
    assert nr["l3_dr"]["max_per_run"] == 10
    assert nr["fetch"]["enabled"] is True
    assert nr["paper"]["enabled"] is True
    alt = live["alt_worker"]
    assert alt["enabled"] is True
    assert alt["model"] == "claude-fable-5-2"
    assert alt["caller_scope"] == "director_only"
    assert alt["max_calls_per_run"] == 10
    assert alt["max_concurrent_calls"] == 1
    assert alt["min_remaining_total_credits"] == 3000
    assert "/v1/messages/count_tokens" in alt["forbidden_endpoints"]

    # rsi-research offline exam room: everything defaults OFF and refuses any attempt to turn ON
    research_base = _minimal_live_profile(
        line="rsi-research",
        target={"competition_or_board": "offline-bench", "mode": "replay"},
        submission={"enabled": False, "accounts": [], "allow_main_account_explicit_ack": False},
    )
    res_prof = parse_profile(research_base)
    assert res_prof["network_research"]["l1_search"]["enabled"] is False
    assert res_prof["network_research"]["l2_egress"]["enabled"] is False
    assert res_prof["network_research"]["l2_egress"]["allow_public"] is False
    assert res_prof["network_research"]["l3_dr"]["enabled"] is False
    assert res_prof["network_research"]["fetch"]["enabled"] is False
    assert res_prof["network_research"]["paper"]["enabled"] is False
    assert res_prof["alt_worker"]["enabled"] is False

    for bad_patch in (
        {"network_research": {"l1_search": {"enabled": True}}},
        {"network_research": {"l2_egress": {"enabled": True, "allow_public": True}}},
        {"network_research": {"l3_dr": {"enabled": True}}},
        {"network_research": {"fetch": {"enabled": True}}},
        {"network_research": {"paper": {"enabled": True}}},
        {"alt_worker": {"enabled": True}},
        {"target": {"competition_or_board": "offline-bench", "mode": "live"}},
    ):
        with pytest.raises(ValueError, match="rsi_research_forbids"):
            parse_profile({**research_base, **bad_patch})

    # subagent_api_style allows 'anthropic'
    anth = parse_profile(_minimal_live_profile(model_routing={
        "auth_mode": "subscription",
        "model": "gpt-6.2-astra",
        "subagent_enabled": True,
        "subagent_model": "claude-fable-5-2",
        "subagent_upstream": "gateway",
        "subagent_gateway_env": "/tmp/fake/gw.env",
        "subagent_api_style": "anthropic",
    }))
    assert anth["model_routing"]["subagent_api_style"] == "anthropic"


# ==============================================================================
# 2. Skills 2.0.0 Takeover, 1.0.0 Rollback, Offline Hiding, Short Card & U-Local 3-Col
# ==============================================================================

def test_skills_v2_takeover_v1_rollback_and_offline_hiding():
    if not gen2_run.DEFAULT_SKILLS_2_0_DIR.is_dir():
        pytest.skip("rsi-skills-2.0.0 not present on host")
    # Live: all 3 v2 skills loaded
    v2_live = gen2_run.resolve_skill_paths([], include_public_research=True)
    v2_names = [p.name for p in v2_live]
    assert v2_names == ["rsi-breakthrough", "rsi-public-research", "rsi-verify-deliver"]
    assert gen2_run.is_using_skills_v2(v2_live) is True

    # Offline / research: rsi-public-research automatically hidden
    v2_offline = gen2_run.resolve_skill_paths([], include_public_research=False)
    assert [p.name for p in v2_offline] == ["rsi-breakthrough", "rsi-verify-deliver"]
    assert "rsi-public-research" not in [p.name for p in v2_offline]

    # Rollback to 1.0.0 works seamlessly
    if gen2_run.DEFAULT_SKILLS_1_0_DIR.is_dir():
        v1 = gen2_run.resolve_skill_paths([], default_skills_dir=gen2_run.DEFAULT_SKILLS_1_0_DIR)
        assert len(v1) == 7
        assert gen2_run.is_using_skills_v2(v1) is False
        assert gen2_run.load_goal_text(False) is None
    goal = gen2_run.load_goal_text(True)
    assert goal is not None and "争取最大的真实评分提升" in goal


def test_sol_worker_short_card_and_alt_worker_profile(tmp_path):
    card = build_subagent_short_card(
        goal_text=DEFAULT_GOAL_TEXT,
        rules_summary="# Enveda CASMI26 Rules\n- Zero NIST external spectra allowed.\n- Offline Kaggle notebook only.",
    )
    assert len(card) <= 400
    assert "争取最大的真实评分提升" in card
    assert "Zero NIST" in card
    assert "alt-worker" in card

    pi = Pi(
        model="gpt-6.2-astra",
        api="openai-responses",
        context_window=272000,
        max_output_tokens=16384,
        subagent_model="phanrouter-PR-O-6.2-sol",
        subagent_name="sol-worker",
        alt_worker_model="claude-fable-5-2",
        alt_worker_name="alt-worker",
        alt_worker_api="anthropic-messages",
        alt_worker_context_window=1000000,
        alt_worker_max_output_tokens=16384,
        alt_worker_thinking="high",
        alt_worker_max_calls=3,
    )
    pub = tmp_path / "public"
    pub.mkdir()
    pi.configure(pub, "# Opening", write_gm_memo=False, goal_text=DEFAULT_GOAL_TEXT, rules_summary="Zero NIST.")
    assert not (pub / "GM_MEMO.md").exists()

    sol_md = (pub / "agents/sol-worker.md").read_text(encoding="utf-8")
    body = sol_md.split("---", 2)[2].strip()
    # Short card section itself is strictly <= 400 chars
    card_body = body.split("\n\n工作区：")[0].strip()
    assert len(card_body) <= 400
    assert "Zero NIST" in card_body

    alt_md = (pub / "agents/alt-worker.md").read_text(encoding="utf-8")
    assert "caller_scope: director_only" in alt_md
    assert "选方向、破局构想或关键挑刺" in alt_md
    assert "严禁用于高频写代码" in alt_md

    models_doc = json.loads((pub / "models.json").read_text(encoding="utf-8"))
    by_id = {m["id"]: m for m in models_doc["providers"]["gen2"]["models"]}
    assert by_id["claude-fable-5-2"]["api"] == "anthropic-messages"
    assert by_id["claude-fable-5-2"]["baseUrl"] == "http://127.0.0.1:17889"
    assert by_id["claude-fable-5-2"]["compat"]["forceAdaptiveThinking"] is True


# ==============================================================================
# 3. Primary-Source Host Tools: rsi fetch & rsi paper
# ==============================================================================

def test_fetch_private_ip_redirect_and_html_pdf_audit(tmp_path):
    # Private/loopback/internal/blocked hosts refused fail-closed
    for bad_url in (
        "http://127.0.0.1:8789/health",
        "http://127.0.0.1/secret",
        "http://10.0.0.1/internal",
        "https://192.168.1.5/admin",
        "http://localhost/foo",
        "https://oneapi.4pd.io/v1",
        "https://mobile.events.data.microsoft.com/collect",
        "file:///etc/passwd",
        "https://user:pass@example.com/",
    ):
        with pytest.raises(PermissionError):
            validate_public_fetch_url(bad_url, denied=frozenset())

    # DNS resolving to private IP refused fail-closed
    def private_dns(host, port, type=0):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.100.121.15", port))]

    with pytest.raises(PermissionError, match="private"):
        validate_public_fetch_url("https://evil-rebind.example.com/", resolve=private_dns, denied=frozenset())

    # Redirect hop to loopback refused fail-closed
    class _FakeResp:
        def __init__(self, status, headers, body):
            self.status = status
            self._headers = headers
            self._body = body
        def getheader(self, name, default=None):
            return self._headers.get(name, default)
        def read(self, n=-1):
            return self._body[:n] if n >= 0 else self._body
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    class _RedirectConn:
        def __init__(self, host, port, timeout=10):
            self.host, self.port = host, port
        def set_tunnel(self, h, p):
            pass
        def request(self, m, p, headers=None):
            pass
        def getresponse(self):
            return _FakeResp(302, {"Location": "http://127.0.0.1:8789/v1/quota"}, b"")
        def close(self):
            pass

    def public_dns(host, port, type=0):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    tr_redir = ProxyFetchTransport(
        proxy=DOWNLOAD_PROXY,
        https_connection=_RedirectConn,
        resolve=public_dns,
        denied=frozenset(),
    )
    with pytest.raises(PermissionError):
        tr_redir.get("https://example.com/start")

    # HTML cleaning + PDF extraction + structured audit log
    class _StubTransport:
        def __init__(self, resp):
            self._resp = resp
        def get(self, url, **kwargs):
            return self._resp

    audit = tmp_path / "research-audit.jsonl"
    html_body = b"<html><head><script>secret()</script><style>body{}</style></head><body><h1>Paper Title</h1><p>Hello &amp; world</p></body></html>"
    wf = WebFetch(
        transport=_StubTransport({
            "url": "https://example.com/p", "final_url": "https://example.com/p",
            "status": 200, "content_type": "text/html; charset=utf-8",
            "body": html_body, "bytes": len(html_body), "truncated": False, "redirects": 0,
        }),
        audit_log=audit,
    )
    out = wf.fetch("https://example.com/p", max_chars=500)
    assert out["ok"] is True
    assert out["extracted_kind"] == "html"
    assert "Paper Title" in out["text"] and "Hello & world" in out["text"]
    assert "secret()" not in out["text"]
    rows = [json.loads(ln) for ln in audit.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1 and rows[0]["op"] == "fetch" and rows[0]["status"] == 200

    # PDF extraction via PyMuPDF (fitz)
    import fitz
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "ArXiv Test Paper: Molecular Mass Spectra")
    pdf_bytes = doc.tobytes()
    doc.close()
    wf_pdf = WebFetch(
        transport=_StubTransport({
            "url": "https://arxiv.org/pdf/2501.00001", "final_url": "https://arxiv.org/pdf/2501.00001",
            "status": 200, "content_type": "application/pdf",
            "body": pdf_bytes, "bytes": len(pdf_bytes), "truncated": False, "redirects": 0,
        }),
        audit_log=audit,
    )
    out_pdf = wf_pdf.fetch("https://arxiv.org/pdf/2501.00001", max_chars=500)
    assert out_pdf["ok"] is True and out_pdf["extracted_kind"] == "pdf"
    assert "Molecular Mass Spectra" in out_pdf["text"]


@pytest.fixture
def paper_transport():
    arxiv_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2501.12345v1</id>
        <title>Mass Spectra Contrastive Learning</title>
        <summary>Contrastive pretraining for tandem mass spectra.</summary>
        <published>2025-01-15T00:00:00Z</published>
        <author><name>Alice Smith</name></author>
      </entry>
    </feed>"""
    oa_json = json.dumps({
        "results": [{
            "id": "https://openalex.org/W123456",
            "title": "Mass Spectra Contrastive Learning",
            "publication_year": 2025,
            "publication_date": "2025-01-15",
            "cited_by_count": 42,
            "doi": "https://doi.org/10.48550/arxiv.2501.12345",
            "primary_location": {"landing_page_url": "https://arxiv.org/abs/2501.12345"},
            "authorships": [{"author": {"display_name": "Alice Smith"}}],
            "abstract_inverted_index": {"Mass": [0], "spectra": [1]},
        }]
    }).encode("utf-8")

    class _PaperStub:
        def get(self, url, **kwargs):
            body = arxiv_xml if "arxiv.org" in url else oa_json
            return {"url": url, "final_url": url, "status": 200, "content_type": "application/xml", "body": body, "bytes": len(body), "truncated": False, "redirects": 0}

    return _PaperStub()


def test_paper_search_mock_and_host_offline_disable(tmp_path, paper_transport):
    audit = tmp_path / "paper-audit.jsonl"
    ps = PaperSearch(transport=paper_transport, audit_log=audit)
    res = ps.search(query="mass spectra contrastive", limit=5)
    assert res["ok"] is True and res["count"] == 1
    assert res["papers"][0]["cited_by_count"] == 42
    assert res["papers"][0]["bare_arxiv_id"] == "2501.12345"

    # Host offline (live=False) cleanly blocks both fetch & paper
    run = tmp_path / "run"
    priv = tmp_path / "priv"
    run.mkdir()
    priv.mkdir(mode=0o700)
    fake_evals = SimpleNamespace(rows=lambda: [], intake_status=lambda now: {"eval_intake_open": True, "eval_intake_closes_at": now + 60, "eval_intake_closes_in_sec": 60})
    fake_submit = SimpleNamespace(bridge=None, status=lambda: {})
    host_off = Host(run, priv, fake_evals, fake_submit, None, time.time() + 3600, 1, live=False, fetch=lambda *a, **k: {"ok": True}, paper=lambda *a, **k: {"ok": True})
    r_f = host_off.dispatch("fetch", {"url": "https://arxiv.org/abs/2501.12345"})
    r_p = host_off.dispatch("paper", {"query": "mass spectra"})
    assert r_f["ok"] is False and r_f["error_code"] == "fetch_unavailable"
    assert r_p["ok"] is False and r_p["error_code"] == "paper_unavailable"


# ==============================================================================
# 4. Director-Only Strictly Rate-Limited alt-worker (claude-fable-5-2)
# ==============================================================================

def test_alt_worker_triple_guardrails_and_telemetry_dual_write(tmp_path):
    # Start a local mock Phanthy /v1/messages + /v1/quota server
    upstream_mode = {"status": 200}

    class _MockPhanthy(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            assert self.headers.get("x-api-key") == "test-phanthy-local-key-123456"
            assert self.headers.get("Anthropic-Version") == "2023-06-01"
            if upstream_mode["status"] == 402:
                body = b'{"error":{"code":"insufficient_credits","message":"empty"}}'
                self.send_response(402)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            sse = (
                'event: message_start\n'
                'data: {"type":"message_start","message":{"id":"msg_fable_1","model":"claude-fable-5-2","usage":{"input_tokens":120,"cache_read_input_tokens":30,"cache_creation_input_tokens":0,"output_tokens":1}}}\n\n'
                'event: message_delta\n'
                'data: {"type":"message_delta","usage":{"output_tokens":45}}\n\n'
                'event: message_stop\n'
                'data: {"type":"message_stop"}\n\n'
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)

    srv = HTTPServer(("127.0.0.1", 0), _MockPhanthy)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        key_file = tmp_path / "api-key"
        key_file.write_text("test-phanthy-local-key-123456\n", encoding="utf-8")
        assert read_single_line_key_file(key_file) == "test-phanthy-local-key-123456"

        quota_box = {"credits": 15000}
        telem_dir = tmp_path / "pi-sessions"
        budget = RequestBudget(
            tmp_path / "budget.sqlite",
            "alt-worker-test-run",
            time.time() + 3600,
            max_requests=20,
            max_cost_usd="5.00",
            account="primary",
            account_max_cost_usd="5.00",
            account_max_in_flight=4,
            max_in_flight=4,
            alt_worker_account="alt-worker-gw:test",
            alt_worker_account_max_cost_usd="0",
            alt_worker_model="claude-fable-5-2",
            pricing={
                "model": "gpt-6.2-astra",
                "context_window": 272000,
                "max_output_tokens": 16384,
                "input_per_million": "1",
                "output_per_million": "2",
            },
        )
        alt_pricing = Pricing(
            model="claude-fable-5-2",
            context_window=1000000,
            max_output_tokens=16384,
            input_per_million="0",
            output_per_million="0",
            accepted_models=("claude-fable-5-2",),
        )
        alt_route = ModelGatewayRoute(
            transport=GatewayTransport(f"http://127.0.0.1:{port}", read_single_line_key_file(key_file), auth_header="x-api-key"),
            pricing=alt_pricing,
            account="alt-worker-gw:test",
            endpoint="/v1/messages",
            caller_scope="director_only",
            max_calls_per_run=3,
            max_concurrent_calls=1,
            min_remaining_total_credits=3000,
            quota_probe_fn=lambda: {"total_remaining_credits": quota_box["credits"]},
            forbidden_endpoints=("/v1/messages/count_tokens",),
            non_terminal_on_failure=True,
            is_alt_worker=True,
        )
        sock_path = tmp_path / "model.sock"
        relay = ModelRelay(
            sock_path,
            GatewayTransport(f"http://127.0.0.1:{port}", "primary-key-unused"),
            tmp_path / "relay.jsonl",
            budget=budget,
            endpoint="/v1/responses",
            model_gateways={"claude-fable-5-2": alt_route},
            telemetry_export_dir=telem_dir,
            run_id="alt-worker-test-run",
            run_dir=tmp_path / "run",
        )
        req_body = json.dumps({
            "model": "claude-fable-5-2",
            "stream": True,
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "critique this idea"}],
        }).encode("utf-8")

        def _post(path, body, extra_headers=None):
            conn = UnixHTTPConnection(sock_path, timeout=10)
            hdrs = {"Content-Type": "application/json", **(extra_headers or {})}
            conn.request("POST", path, body, hdrs)
            resp = conn.getresponse()
            raw = resp.read()
            conn.close()
            return resp.status, raw

        with serve(relay):
            # 1. /v1/messages/count_tokens blocked non-terminally
            st_ct, body_ct = _post("/v1/messages/count_tokens", req_body)
            assert st_ct == 403 and b"alt_worker_endpoint_forbidden" in body_ct
            assert budget.status()["terminal"] is None

            # 2. Subagent caller rejected non-terminally (Layer 2 director_only)
            st_sub, body_sub = _post("/v1/messages", req_body, {"X-RSI-Caller-Role": "subagent"})
            assert st_sub == 403 and b"alt_worker_director_only" in body_sub
            st_sub2, body_sub2 = _post("/v1/messages", req_body, {"X-RSI-Subagent-Job-Id": "sub-123"})
            assert st_sub2 == 403 and b"alt_worker_director_only" in body_sub2
            assert relay.route_call_counts().get("claude-fable-5-2", 0) == 0

            # 3. Quota floor (< 3000 credits) blocks non-terminally
            quota_box["credits"] = 2500
            st_ql, body_ql = _post("/v1/messages", req_body, {"X-RSI-Caller-Role": "director"})
            assert st_ql == 402 and b"alt_worker_quota_low" in body_ql
            assert budget.status()["terminal"] is None

            # 4. Calls 1, 2 succeed; call 3 tests upstream 402 non-terminal degradation; call 4 hits max_calls=3 cap
            quota_box["credits"] = 15000
            st1, b1 = _post("/v1/messages", req_body, {"X-RSI-Caller-Role": "director"})
            assert st1 == 200 and b"message_stop" in b1
            st2, b2 = _post("/v1/messages", req_body, {"X-RSI-Caller-Role": "director"})
            assert st2 == 200 and b"message_stop" in b2

            upstream_mode["status"] = 402
            st3, b3 = _post("/v1/messages", req_body, {"X-RSI-Caller-Role": "director"})
            assert st3 == 402 and b"alt_worker_insufficient_credits" in b3
            assert budget.status()["terminal"] is None  # main run NOT aborted!

            upstream_mode["status"] = 200
            st4, b4 = _post("/v1/messages", req_body, {"X-RSI-Caller-Role": "director"})
            assert st4 == 429 and b"alt_worker_call_cap_reached" in b4
            assert budget.status()["terminal"] is None

        # 5. Telemetry dual-written with Anthropic usage (no key leaked)
        tfile = telem_dir / "alt-worker-test-run.jsonl"
        assert tfile.is_file()
        ttext = tfile.read_text(encoding="utf-8")
        assert "test-phanthy-local-key" not in ttext
        trows = [json.loads(ln) for ln in ttext.splitlines() if ln.strip()]
        msg_rows = [r for r in trows if r.get("type") == "message"]
        assert len(msg_rows) == 2
        assert msg_rows[0]["message"]["model"] == "claude-fable-5-2"
        assert msg_rows[0]["message"]["usage"]["input"] == 120
        assert msg_rows[0]["message"]["usage"]["cacheRead"] == 30
        assert msg_rows[0]["message"]["usage"]["output"] == 45
    finally:
        srv.shutdown()


# ==============================================================================
# 5. Hard Slices Front-and-Center, L2 allow_public, L3 Single-Lane ChatGPT
# ==============================================================================

def test_worst_slices_promoted_in_status_and_eval_status(tmp_path):
    run = tmp_path / "run"
    priv = tmp_path / "priv"
    run.mkdir()
    priv.mkdir(mode=0o700)
    slices = [
        {"slice": "corridor_A", "score": 0.41, "count": 50},
        {"slice": "corridor_B", "score": 0.52, "count": 40},
        {"slice": "corridor_C", "score": 0.58, "count": 30},
        {"slice": "corridor_D", "score": 0.89, "count": 100},
    ]
    eval_row = {
        "id": "cand-01",
        "state": "scored",
        "stage": "done",
        "dev_score": 0.785,
        "proxy_score": 0.772,
        "delivery": {"delivery_ready": True},
        "telemetry": {"error_slices": {"worst_slices": slices}},
    }
    fake_evals = SimpleNamespace(
        rows=lambda: [eval_row],
        status=lambda cid: eval_row,
        intake_status=lambda now: {"eval_intake_open": True, "eval_intake_closes_at": now + 60, "eval_intake_closes_in_sec": 60},
    )
    fake_submit = SimpleNamespace(bridge=None, status=lambda: {})
    host = Host(run, priv, fake_evals, fake_submit, None, time.time() + 3600, 1, live=False)

    st = host.status()
    assert st["dev_champion"]["dev_score"] == 0.785
    assert st["dev_champion"]["proxy_score"] == 0.772
    assert len(st["dev_champion"]["worst_slices"]) == 3
    assert [s["slice"] for s in st["dev_champion"]["worst_slices"]] == ["corridor_A", "corridor_B", "corridor_C"]

    ev_st = host.dispatch("eval.status", {"id": "cand-01"})
    assert ev_st["proxy_score"] == 0.772
    assert len(ev_st["worst_slices"]) == 3


def test_egress_allow_public_keeps_private_and_telemetry_wall():
    def pub_dns(host, port, type=0):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    def priv_dns(host, port, type=0):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("172.28.4.16", port))]

    # Public host passes when allow_public=True without allowlist
    r = resolve_route("arxiv.org", 443, allow_public=True, resolve=pub_dns, denied=frozenset())
    assert r.mode == "proxy_17891"
    # Direct CN mirror still routes direct
    r_cn = resolve_route("pypi.tuna.tsinghua.edu.cn", 443, allow_public=True, resolve=pub_dns, denied=frozenset())
    assert r_cn.mode == "direct"
    # Telemetry blocklist STILL blocked!
    with pytest.raises(PermissionError, match="blocked"):
        resolve_route("mobile.events.data.microsoft.com", 443, allow_public=True, resolve=pub_dns, denied=frozenset())
    # Private IP & internal suffix STILL fail-closed!
    with pytest.raises(PermissionError):
        resolve_route("127.0.0.1", 443, allow_public=True, denied=frozenset())
    with pytest.raises(PermissionError):
        resolve_route("internal.4pd.io", 443, allow_public=True, resolve=pub_dns, denied=frozenset())
    with pytest.raises(PermissionError):
        resolve_route("spoof.example.com", 443, allow_public=True, resolve=priv_dns, denied=frozenset())


def test_dr_default_provider_chatgpt_single_lane(tmp_path):
    dr = DeepResearchManager(
        tmp_path / "run",
        tmp_path / "priv",
        live=True,
        max_per_run=2,
        default_provider="chatgpt",
        research_end=time.time() + 3600,
    )
    assert dr._resolve_provider("auto") == dr._resolve_provider("chatgpt") == "chatgpt_dr"


# ==============================================================================
# 6. Four-Case Historical Decision-Point Short Replay Benchmark
# ==============================================================================

def test_four_case_historical_decision_point_short_replay_benchmark(tmp_path):
    """Verify all 4 replay cases:
    Case 1: rsi-skills-2.0.0 vs 1.0.0 input rendering diff (GOAL.md + GM_MEMO off + mounted-only tools)
    Case 2: Offline/research line hides rsi-public-research & tools/prior-art and locks external tools OFF
    Case 3: Subagent <=400-char short card actually injected into sol-worker.md
    Case 4: FALSIFIED.md (<=4096 B) + NOTES.md (6144 B) compaction retention & U-Local 3-column pure-fact output
    """
    # Case 1: 2.0.0 vs 1.0.0 rendering diff
    opening_v2 = gen2_run.render_run_opening(
        rules="# Enveda Rules\nZero NIST.",
        deadline=time.time() + 7200,
        has_tree=True,
        has_platform=True,
        artifact="candidate",
        entry="run.py",
        has_gm_memo=False,
        has_search=True,
        has_fetch=True,
        has_paper=True,
        has_assets=True,
        has_prior_art=True,
        has_dr=True,
        has_egress=True,
        egress_allow_public=True,
        goal_text=DEFAULT_GOAL_TEXT,
        alt_worker_info=("alt-worker", "claude-fable-5-2", 3),
    )
    opening_v1 = gen2_run.render_run_opening(
        rules="# Enveda Rules\nZero NIST.",
        deadline=time.time() + 7200,
        has_tree=True,
        has_platform=True,
        artifact="candidate",
        entry="run.py",
        has_gm_memo=True,
        has_search=True,
    )
    assert opening_v2.startswith("# 目标")
    assert "/inputs/gen2/GM_MEMO.md" not in opening_v2
    assert "/inputs/gen2/GM_MEMO.md" not in opening_v1
    assert not opening_v1.startswith("# 目标")
    for tool_marker in ("rsi search", "rsi fetch", "rsi paper", "rsi asset search", "prior_art_search.py", "rsi dr submit", "alt-worker"):
        assert tool_marker in opening_v2

    # Case 2: Offline/research hides rsi-public-research & prior-art & never lists unmounted tools
    opening_offline = gen2_run.render_run_opening(
        rules="# Offline Benchmark",
        deadline=time.time() + 3600,
        has_tree=False,
        has_platform=False,
        artifact="candidate",
        entry="solve.py",
        has_gm_memo=False,
        has_search=False,
        has_fetch=False,
        has_paper=False,
        has_assets=False,
        has_prior_art=False,
        has_dr=False,
        has_egress=False,
        goal_text=DEFAULT_GOAL_TEXT,
        alt_worker_info=None,
    )
    for forbidden_marker in ("rsi search", "rsi fetch", "rsi paper", "rsi asset", "prior_art_search.py", "rsi dr", "alt-worker"):
        assert forbidden_marker not in opening_offline

    # Case 3: Subagent <=400-char short card injection
    pub = tmp_path / "case3"
    pub.mkdir()
    pi = Pi("gpt-6.2-astra", "openai-responses", 272000, 16384, subagent_model="gpt-6.2-sol")
    pi.configure(pub, opening_v2, write_gm_memo=False, goal_text=DEFAULT_GOAL_TEXT, rules_summary="Zero NIST; offline inference only.")
    sol_text = (pub / "agents/sol-worker.md").read_text(encoding="utf-8")
    short_card = sol_text.split("---", 2)[2].strip().split("\n\n工作区：")[0].strip()
    assert 80 <= len(short_card) <= 400
    assert "Zero NIST" in short_card

    # Case 4: Compaction FALSIFIED.md + NOTES.md compact snapshot (<=2000 chars, <=1200B excerpts) + async-subagent director_only
    compaction_ts = (REPO / "integrations/gen2_thin/pi_extensions/headless-compaction.ts").read_text(encoding="utf-8")
    assert "MAX_SNAPSHOT_CHARS = 2000" in compaction_ts
    assert "MAX_COMBINED_SUMMARY_CHARS = 8000" in compaction_ts
    assert "MAX_EXCERPT_BYTES = 1200" in compaction_ts
    assert "/work/FALSIFIED.md" in compaction_ts
    assert "### /work/FALSIFIED.md (Preserved Falsified Ledger)" in compaction_ts

    subagent_ts = (REPO / "integrations/gen2_thin/pi_extensions/async-subagent.ts").read_text(encoding="utf-8")
    assert "alt_worker_director_only" in subagent_ts
    assert "GEN2_IS_SUBAGENT" in subagent_ts
    assert "X-RSI-Caller-Role" in subagent_ts


# =============================================================================
# 10. Codex Cross-Review Closure Regression Tests (Items 1-7, 9, 11-14)
# =============================================================================

def _anthropic_sse_bytes(model_id: str, *, include_delta_cache: bool = True) -> bytes:
    start_usage = {
        "input_tokens": 40,
        "output_tokens": 1,
        "cache_read_input_tokens": 100,
        "cache_creation_input_tokens": 20,
    }
    delta_usage = {"input_tokens": 40, "output_tokens": 50}
    if include_delta_cache:
        delta_usage["cache_read_input_tokens"] = 100
        delta_usage["cache_creation_input_tokens"] = 20
    return (
        f'event: message_start\ndata: {json.dumps({"type": "message_start", "message": {"id": "msg_r", "model": model_id, "usage": start_usage}})}\n\n'
        f'event: message_delta\ndata: {json.dumps({"type": "message_delta", "usage": delta_usage})}\n\n'
        'event: message_stop\ndata: {"type":"message_stop"}\n\n'
    ).encode("utf-8")


def test_review_item1_beta_query_string_routing(tmp_path):
    """Item 1: /v1/messages?beta=true routes cleanly; /v1/messages/count_tokens?beta=true returns non-terminal 403."""
    alt_sse = _anthropic_sse_bytes("claude-fable-5-2")

    class _FakeResp:
        def __init__(self, status, payload):
            self.status = status
            self._buf = payload
            self._pos = 0
            self._closed = False

        def getheader(self, name, default=None):
            return "text/event-stream" if name.lower() == "content-type" else default

        def read1(self, n=-1):
            if self._pos >= len(self._buf):
                return b""
            chunk = self._buf[self._pos : self._pos + (n if n > 0 else len(self._buf))]
            self._pos += len(chunk)
            return chunk

        def read(self, n=-1):
            return self.read1(n)

        def isclosed(self):
            return self._closed or self._pos >= len(self._buf)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self._closed = True

    class _FakeConn:
        def close(self):
            pass

    class _AltTransport:
        key = "sk-test-beta-only"
        seen_endpoints = []

        def request(self, endpoint, body, session, timeout):
            self.seen_endpoints.append(endpoint)
            return _FakeConn(), _FakeResp(200, alt_sse)

    primary_pricing_doc = {
        "model": "gpt-6.2-astra",
        "context_window": 272000,
        "max_output_tokens": 16384,
        "input_per_million": "0",
        "output_per_million": "0",
    }
    alt_pricing = Pricing(
        model="claude-fable-5-2",
        context_window=1000000,
        max_output_tokens=16384,
        input_per_million="0",
        output_per_million="0",
        accepted_models=("claude-fable-5-2",),
    )
    budget = RequestBudget(
        tmp_path / "b.sqlite",
        "beta-q-run",
        time.time() + 600,
        account="main",
        max_cost_usd="0",
        account_max_cost_usd="0",
        max_requests=20,
        max_in_flight=4,
        account_max_in_flight=4,
        pricing=primary_pricing_doc,
        alt_worker_account="alt-gw",
        alt_worker_account_max_cost_usd="0",
        alt_worker_model="claude-fable-5-2",
    )
    transport = _AltTransport()
    sock_path = tmp_path / "model.sock"
    relay = ModelRelay(
        sock_path,
        _AltTransport(),
        tmp_path / "relay.jsonl",
        budget=budget,
        endpoint="/v1/responses",
        retries=0,
        model_gateways={
            "claude-fable-5-2": ModelGatewayRoute(
                transport=transport,
                pricing=alt_pricing,
                account="alt-gw",
                endpoint="/v1/messages",
                caller_scope="director_only",
                max_calls_per_run=3,
                max_concurrent_calls=1,
                forbidden_endpoints=("/v1/messages/count_tokens",),
                non_terminal_on_failure=True,
                is_alt_worker=True,
                director_token="tok-beta-secret-1234567890abcdef",
            )
        },
    )

    def _post(path, payload, extra_headers=None):
        conn = UnixHTTPConnection(sock_path, timeout=5)
        try:
            hdrs = {"Content-Type": "application/json", **(extra_headers or {})}
            conn.request("POST", path, json.dumps(payload).encode("utf-8"), hdrs)
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    req = {"model": "claude-fable-5-2", "max_tokens": 128, "stream": True, "messages": [{"role": "user", "content": "hi"}]}
    with serve(relay):
        st_ct, body_ct = _post("/v1/messages/count_tokens?beta=true", req)
        assert st_ct == 403 and b"alt_worker_endpoint_forbidden" in body_ct
        assert budget.status()["terminal"] is None

        st_ok, body_ok = _post(
            "/v1/messages?beta=true",
            req,
            {"X-RSI-Caller-Role": "director", "X-RSI-Alt-Token": "tok-beta-secret-1234567890abcdef"},
        )
        assert st_ok == 200 and b"message_stop" in body_ok
        assert transport.seen_endpoints == ["/v1/messages"]
        assert budget.status()["terminal"] is None


def test_review_item2_director_token_and_custom_alt_worker_name(tmp_path):
    """Item 2: Forged X-RSI-Caller-Role: director without unforgeable token is rejected; custom alt-worker name supported."""
    alt_sse = _anthropic_sse_bytes("claude-fable-5-2")

    class _Resp:
        status = 200
        def __init__(self):
            self._sent = False
        def getheader(self, name, default=None):
            return "text/event-stream" if name.lower() == "content-type" else default
        def read1(self, n=-1):
            if self._sent:
                return b""
            self._sent = True
            return alt_sse
        def read(self, n=-1):
            return self.read1(n)
        def isclosed(self):
            return self._sent
        def __enter__(self):
            return self
        def __exit__(self, *a):
            pass

    class _Conn:
        def close(self):
            pass

    class _Tx:
        key = "sk-test-item2"
        def request(self, endpoint, body, session, timeout):
            return _Conn(), _Resp()

    secret_tok = "unforgeable-director-token-9876543210abcdef"
    primary_pricing_doc = {"model": "gpt-6.2-astra", "context_window": 272000, "max_output_tokens": 16384, "input_per_million": "0", "output_per_million": "0"}
    alt_pricing = Pricing(model="claude-fable-5-2", context_window=1000000, max_output_tokens=16384, input_per_million="0", output_per_million="0", accepted_models=("claude-fable-5-2",))
    budget = RequestBudget(
        tmp_path / "b2.sqlite", "item2-run", time.time() + 600,
        account="main", max_cost_usd="0", account_max_cost_usd="0",
        max_requests=20, max_in_flight=4, account_max_in_flight=4,
        pricing=primary_pricing_doc,
        alt_worker_account="alt-gw", alt_worker_account_max_cost_usd="0", alt_worker_model="claude-fable-5-2",
    )
    sock_path = tmp_path / "m2.sock"
    relay = ModelRelay(
        sock_path, _Tx(), tmp_path / "r2.jsonl", budget=budget, endpoint="/v1/responses", retries=0,
        model_gateways={
            "claude-fable-5-2": ModelGatewayRoute(
                transport=_Tx(), pricing=alt_pricing, account="alt-gw", endpoint="/v1/messages",
                caller_scope="director_only", max_calls_per_run=3, max_concurrent_calls=1,
                non_terminal_on_failure=True, is_alt_worker=True, director_token=secret_tok,
            )
        },
    )
    assert secret_tok in relay._secret_keys()

    def _post(headers):
        conn = UnixHTTPConnection(sock_path, timeout=5)
        try:
            req = {"model": "claude-fable-5-2", "max_tokens": 128, "stream": True, "messages": [{"role": "user", "content": "hi"}]}
            conn.request("POST", "/v1/messages", json.dumps(req).encode("utf-8"), {"Content-Type": "application/json", **headers})
            r = conn.getresponse()
            return r.status, r.read()
        finally:
            conn.close()

    with serve(relay):
        # Forged director header with NO token -> 403
        st_forged, b_forged = _post({"X-RSI-Caller-Role": "director"})
        assert st_forged == 403 and b"alt_worker_director_only" in b_forged
        # Wrong token -> 403
        st_wrong, b_wrong = _post({"X-RSI-Caller-Role": "director", "X-RSI-Alt-Token": "wrong-token"})
        assert st_wrong == 403 and b"alt_worker_director_only" in b_wrong
        # Valid token + subagent job id -> still 403
        st_sub, b_sub = _post({"X-RSI-Caller-Role": "director", "X-RSI-Alt-Token": secret_tok, "X-RSI-Subagent-Job-Id": "sub-1"})
        assert st_sub == 403 and b"alt_worker_director_only" in b_sub
        # Valid director token -> 200
        st_ok, _ = _post({"X-RSI-Caller-Role": "director", "X-RSI-Alt-Token": secret_tok})
        assert st_ok == 200
        assert budget.status()["terminal"] is None

    # Extension contract: custom alt_worker.name uses job.isDirectorOnly, strips token from child env & filters models
    sub_ts = (REPO / "integrations/gen2_thin/pi_extensions/async-subagent.ts").read_text(encoding="utf-8")
    assert "isDirectorOnly: boolean" in sub_ts
    assert "delete env.GEN2_ALT_WORKER_TOKEN" in sub_ts
    assert "collectDirectorOnlyModelIds" in sub_ts
    assert 'prevHeaders["X-RSI-Alt-Token"] = altToken' in sub_ts
    assert "mode: 0o600" in sub_ts


def test_review_item3_per_attempt_quota_and_durable_call_cap(tmp_path):
    """Item 3: Every retry attempt re-probes /v1/quota & counts toward cap; call count persists across Host restarts."""
    alt_sse = _anthropic_sse_bytes("claude-fable-5-2")
    upstream_attempts = [0]
    probe_calls = [0]
    status_seq = [503, 200]

    class _Resp:
        def __init__(self, status):
            self.status = status
            self._buf = alt_sse if status == 200 else b"upstream unavailable"
            self._sent = False
        def getheader(self, name, default=None):
            return "text/event-stream" if (self.status == 200 and name.lower() == "content-type") else default
        def read1(self, n=-1):
            if self._sent:
                return b""
            self._sent = True
            return self._buf
        def read(self, n=-1):
            return self.read1(n)
        def isclosed(self):
            return self._sent
        def __enter__(self):
            return self
        def __exit__(self, *a):
            pass

    class _Conn:
        def close(self):
            pass

    class _FlakyTx:
        key = "sk-test-item3"
        def request(self, endpoint, body, session, timeout):
            idx = min(upstream_attempts[0], len(status_seq) - 1)
            upstream_attempts[0] += 1
            return _Conn(), _Resp(status_seq[idx])

    def _probe():
        probe_calls[0] += 1
        return {"total_remaining_credits": 12000}

    primary_pricing_doc = {"model": "gpt-6.2-astra", "context_window": 272000, "max_output_tokens": 16384, "input_per_million": "0", "output_per_million": "0"}
    alt_pricing = Pricing(model="claude-fable-5-2", context_window=1000000, max_output_tokens=16384, input_per_million="0", output_per_million="0", accepted_models=("claude-fable-5-2",))
    state_path = tmp_path / "alt-worker-state.json"

    def _make_relay(sock_name: str, max_calls: int):
        b = RequestBudget(
            tmp_path / f"{sock_name}.sqlite", "item3-run", time.time() + 600,
            account="main", max_cost_usd="0", account_max_cost_usd="0",
            max_requests=20, max_in_flight=4, account_max_in_flight=4,
            pricing=primary_pricing_doc,
            alt_worker_account="alt-gw", alt_worker_account_max_cost_usd="0", alt_worker_model="claude-fable-5-2",
        )
        return ModelRelay(
            tmp_path / f"{sock_name}.sock", _FlakyTx(), tmp_path / f"{sock_name}.jsonl",
            budget=b, endpoint="/v1/responses", retries=2, retry_backoffs=(0.0, 0.0),
            sleep=lambda _s: None,
            route_state_path=state_path,
            model_gateways={
                "claude-fable-5-2": ModelGatewayRoute(
                    transport=_FlakyTx(), pricing=alt_pricing, account="alt-gw", endpoint="/v1/messages",
                    caller_scope="director_only", max_calls_per_run=max_calls, max_concurrent_calls=1,
                    min_remaining_total_credits=3000, quota_probe_fn=_probe,
                    non_terminal_on_failure=True, is_alt_worker=True, max_transient_refunds=0,
                )
            },
        )

    def _post(sock_path):
        conn = UnixHTTPConnection(sock_path, timeout=5)
        try:
            req = {"model": "claude-fable-5-2", "max_tokens": 128, "stream": True, "messages": [{"role": "user", "content": "hi"}]}
            conn.request("POST", "/v1/messages", json.dumps(req).encode("utf-8"), {"Content-Type": "application/json", "X-RSI-Caller-Role": "director"})
            r = conn.getresponse()
            return r.status, r.read()
        finally:
            conn.close()

    # 1st relay: attempt 1 gets 503, attempt 2 gets 200 -> 2 quota probes & 2 durable calls charged
    r1 = _make_relay("r1", max_calls=2)
    with serve(r1):
        st, _ = _post(tmp_path / "r1.sock")
        assert st == 200
        assert upstream_attempts[0] == 2
        assert probe_calls[0] == 2
        assert r1.route_call_counts()["claude-fable-5-2"] == 2

    # 2nd relay (simulated Host restart/resume reading the same alt-worker-state.json): cap already reached!
    r2 = _make_relay("r2", max_calls=2)
    assert r2.route_call_counts()["claude-fable-5-2"] == 2
    with serve(r2):
        st2, b2 = _post(tmp_path / "r2.sock")
        assert st2 == 429 and b"alt_worker_call_cap_reached" in b2
        assert upstream_attempts[0] == 2


def test_review_item4_missing_or_malformed_alt_worker_key_graceful_degrade(tmp_path):
    """Item 4: Missing, empty, or malformed alt-worker key_file disables alt-worker gracefully without crashing."""
    missing = tmp_path / "does-not-exist"
    empty = tmp_path / "empty-key"
    empty.write_text("\n  \n", encoding="utf-8")
    multiline = tmp_path / "multi-key"
    multiline.write_text("line1\nline2\n", encoding="utf-8")

    for bad_path in (missing, empty, multiline):
        warns: list[str] = []
        route = gen2_run.resolve_alt_worker_route(
            {"alt_worker": {"enabled": True, "key_file": str(bad_path)}},
            run_id="graceful-test",
            warnings=warns,
        )
        assert route is None
        assert len(warns) == 1 and "alt_worker disabled" in warns[0]

    # Also verify budget_route degrades cleanly if key_file disappears after resolve_alt_worker_route
    valid_key = tmp_path / "vanishing-key"
    valid_key.write_text("sk-valid-key-123\n", encoding="utf-8")
    route_ok = gen2_run.resolve_alt_worker_route(
        {"alt_worker": {"enabled": True, "key_file": str(valid_key)}},
        run_id="graceful-budget",
    )
    assert route_ok is not None
    valid_key.unlink()
    args = types.SimpleNamespace(state_root=tmp_path / "state", auth_mode="gateway", gateway_env_file=None, auth_header="bearer")
    budget_cfg = {
        "account": "main",
        "max_cost_usd": "10",
        "account_max_cost_usd": "10",
        "max_requests": 20,
        "max_in_flight": 4,
        "account_max_in_flight": 4,
        "pricing": {
            "model": "gpt-6.2-astra",
            "context_window": 272000,
            "max_output_tokens": 16384,
            "input_per_million": "1",
            "output_per_million": "1",
        },
        "alt_worker_account": route_ok["account"],
        "alt_worker_account_max_cost_usd": "0",
        "alt_worker_model": route_ok["model"],
    }
    b_warns: list[str] = []
    _b, _tx, _sub, _fb, gws = gen2_run.budget_route(
        args, "graceful-budget", time.time() + 600, budget_cfg,
        fixture=object(), alt_worker_route=route_ok, warnings=b_warns,
    )
    assert gws is None
    assert len(b_warns) == 1 and "alt_worker disabled" in b_warns[0]


def test_review_item5_host_address_enum_fail_closed(monkeypatch):
    """Item 5: _host_addresses() fails closed (PermissionError) when interface enumeration fails or returns empty."""
    from integrations.gen2_ops import proxy_guard

    monkeypatch.setattr(proxy_guard.subprocess, "check_output", lambda *a, **kw: (_ for _ in ()).throw(OSError("ip unavailable")))
    with pytest.raises(PermissionError, match="fail-closed"):
        proxy_guard._host_addresses()
    with pytest.raises(PermissionError, match="fail-closed"):
        proxy_guard.validate_public_fetch_url(
            "https://arxiv.org/abs/1706.03762",
            resolve=lambda h, p, type=None: [(None, None, None, None, ("93.184.216.34", 443))],
        )

    monkeypatch.setattr(proxy_guard.subprocess, "check_output", lambda *a, **kw: b"[]")
    with pytest.raises(PermissionError, match="empty"):
        proxy_guard._host_addresses()


@pytest.mark.parametrize("tool,old_default", [("fetch", 60), ("paper", 40)])
@pytest.mark.parametrize("cap", [None, 0, 1, "old_default"])
def test_fetch_paper_profiles_ignore_only_retired_caps(tool, old_default, cap):
    legacy = {} if cap is None else {"max_calls_per_run": old_default if cap == "old_default" else cap}
    raw = _minimal_live_profile(network_research={tool: legacy})
    raw["network"] = {tool: {}}
    cfg = parse_profile(raw)["network_research"][tool]
    raw["network"][tool]["enabled"] = False
    with pytest.raises(ValueError, match="conflicting policies"):
        parse_profile(raw)
    expected = {"enabled": True, "timeout_sec": 25.0}
    changes = [{"enabled": False}, {"timeout_sec": 10}]
    if tool == "fetch":
        expected["max_bytes"] = 2 * 1024 * 1024
        changes.append({"max_bytes": 4096})
    assert cfg == expected
    frozen = {"network_research": {tool: {**cfg, **legacy}}}
    validate_resume_policy(frozen, {"network_research": {tool: cfg}})
    for change in changes:
        with pytest.raises(ValueError, match="resume policy differs"):
            validate_resume_policy(frozen, {"network_research": {tool: {**cfg, **change}}})


def test_fetch_cli_past_sixty(tmp_path, capsys):
    class _StubFetchTx:
        def get(self, url, **kw):
            return {
                "url": url, "final_url": url, "status": 200,
                "content_type": "text/plain", "body": b"ok", "bytes": 2,
                "truncated": False, "redirects": 0,
            }

    audit_path = tmp_path / "research-audit.jsonl"
    wf = WebFetch(transport=_StubFetchTx(), audit_log=audit_path)
    host = Host(tmp_path, tmp_path, None, None, None, time.time() + 3600, 1, live=True, fetch=wf.fetch)
    sock = str(tmp_path / "host.sock")
    with serve(HostSocket(sock, host)):
        for i in range(65):
            args = ["fetch", f"https://example.com/{i}"]
            if i >= 63:
                args += ["--max-chars", "100" if i == 63 else "50000"]
            assert cli.main(args, sock_path=sock) == 0
            assert json.loads(capsys.readouterr().out)["text"] == "ok"
        for invalid in ("99", "50001"):
            assert cli.main(["fetch", "https://example.com/", "--max-chars", invalid], sock_path=sock) == 1
            assert json.loads(capsys.readouterr().out)["error_code"] == "fetch_invalid_request"
        assert cli.main(["fetch", "https://www.kaggle.com/api/v1/kernels/pull/a/b"], sock_path=sock) == 1
        assert json.loads(capsys.readouterr().out)["error_code"] == "fetch_forbidden"
    rows = [json.loads(line) for line in audit_path.read_text().splitlines()]
    assert [r["status"] for r in rows] == [200] * 65 + [403]


def test_paper_cli_past_forty(tmp_path, capsys, paper_transport):
    audit_path = tmp_path / "research-audit.jsonl"
    ps = PaperSearch(transport=paper_transport, audit_log=audit_path)
    host = Host(tmp_path, tmp_path, None, None, None, time.time() + 3600, 1, live=True, paper=ps.search)
    sock = str(tmp_path / "host.sock")
    with serve(HostSocket(sock, host)):
        for i in range(45):
            args = ["paper", "--query", f"mass spectra {i}"]
            if i >= 43:
                args += ["--limit", "1" if i == 43 else "20"]
            assert cli.main(args, sock_path=sock) == 0
            result = json.loads(capsys.readouterr().out)
            assert result["count"] == 1 and result["papers"][0]["cited_by_count"] == 42
        for invalid in ("0", "21"):
            assert cli.main(["paper", "--query", "spectra", "--limit", invalid], sock_path=sock) == 1
            assert json.loads(capsys.readouterr().out)["error_code"] == "paper_invalid_request"
    rows = [json.loads(line) for line in audit_path.read_text().splitlines()]
    assert [r["status"] for r in rows] == [200] * 45


def test_review_item7_pdf_subprocess_isolation_pages_timeout_corrupt():
    """Item 7: PDF extraction runs in a page/time/memory-bounded subprocess and rejects corrupt/timed-out PDFs safely."""
    import fitz
    from integrations.gen2_ops.research_tools import _extract_pdf_text

    doc = fitz.open()
    for i in range(1, 16):
        page = doc.new_page()
        page.insert_text((72, 72), f"Synthetic Marker Page {i}")
    raw_pdf = doc.tobytes()
    doc.close()

    extracted = _extract_pdf_text(raw_pdf, max_chars=20000, max_pages=12, timeout=10.0)
    assert "Synthetic Marker Page 1" in extracted
    assert "Synthetic Marker Page 12" in extracted
    assert "Synthetic Marker Page 13" not in extracted

    with pytest.raises(ValueError, match="PDF extraction failed"):
        _extract_pdf_text(b"%PDF-1.4\ncorrupt-not-a-valid-pdf-stream", max_chars=2000, timeout=5.0)

    with pytest.raises(ValueError, match="timed out"):
        _extract_pdf_text(raw_pdf, max_chars=2000, timeout=0.001)


def test_review_item9_short_card_preserves_zero_nist_from_real_enveda_rules():
    """Item 9: Real enveda-r1/rules.md heading must not truncate away 'Zero NIST' inside the <=400-char subagent card."""
    real_rules_path = Path("/home/zengzhitao/.local/state/gen2-tasks/enveda-r1/rules.md")
    if real_rules_path.is_file():
        rules_text = real_rules_path.read_text(encoding="utf-8")
    else:
        rules_text = (
            "# Competition Rules — Enveda CASMI 2026 (enveda-CASMI26-molecule-id-mass-spectra)\n\n"
            "## 1. Hard Compliance Rules (Violation = Disqualification)\n"
            "- **Zero NIST Data**: NIST mass-spectral libraries are STRICTLY FORBIDDEN.\n"
        )
    card = build_subagent_short_card(goal_text=DEFAULT_GOAL_TEXT, rules_summary=rules_text)
    assert len(card) <= 400
    assert "Zero NIST" in card
    assert "Competition Rules — Enveda" not in card


def test_review_item11_dr_single_lane_chatgpt_no_gemini_fallback(tmp_path):
    """Item 11: default_provider='chatgpt' must NOT fall back to gemini_dr when chatgpt_dr fails."""
    called_providers: list[str] = []
    fake_cli = tmp_path / "fake-web-research"
    fake_cli.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        "log = pathlib.Path(sys.argv[0]).with_suffix('.log')\n"
        "prov = sys.argv[sys.argv.index('--provider') + 1] if '--provider' in sys.argv else 'unknown'\n"
        "with log.open('a') as f: f.write(prov + '\\n')\n"
        "if prov == 'chatgpt_dr':\n"
        "    sys.stderr.write('transient renderer error\\n')\n"
        "    sys.exit(1)\n"
        "print(json.dumps({'ok': True}))\n",
        encoding="utf-8",
    )
    fake_cli.chmod(0o755)

    run_dir = tmp_path / "run"
    priv_dir = tmp_path / "priv"
    run_dir.mkdir()
    priv_dir.mkdir()
    mgr = DeepResearchManager(
        run_dir,
        priv_dir,
        live=True,
        web_research_bin=fake_cli,
        max_per_run=2,
        max_per_day=10,
        default_provider="chatgpt",
        daily_ledger_path=tmp_path / "ledger.json",
        research_end=time.time() + 3600,
    )
    try:
        res = mgr.submit("test single-lane chatgpt topic", provider="auto")
        assert res["ok"] is True
        job_id = res["job_id"]
        deadline = time.time() + 10.0
        st = {}
        while time.time() < deadline:
            st = mgr.status(job_id)
            if st.get("status") not in ("queued", "running"):
                break
            time.sleep(0.05)
        log_file = fake_cli.with_suffix(".log")
        if log_file.is_file():
            called_providers = [ln.strip() for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert "chatgpt_dr" in called_providers
        assert "gemini_dr" not in called_providers
        assert st.get("fallback_used") is False
    finally:
        mgr.close()


def test_review_item12_anthropic_message_delta_without_cache_fields():
    """Item 12: message_delta omitting cache_* must preserve total input_tokens >= cache_read + cache_write."""
    from integrations.gen2_thin._relay_support import StreamUsage
    from integrations.gen2_thin.telemetry_export import extract_pi_usage

    stream = StreamUsage("/v1/messages")
    stream.feed(_anthropic_sse_bytes("claude-fable-5-2", include_delta_cache=False))
    receipt = stream.receipt(False)
    assert receipt["stream_complete"] is True
    usage = receipt["usage"]
    assert usage["input_tokens"] == 160
    assert usage["cached_input_tokens"] == 100
    assert usage["cache_write_input_tokens"] == 20
    assert usage["output_tokens"] == 50
    assert usage["cached_input_tokens"] + usage["cache_write_input_tokens"] <= usage["input_tokens"]

    pi_usage = extract_pi_usage(usage)
    assert pi_usage is not None
    assert pi_usage["input"] == 40
    assert pi_usage["cacheRead"] == 100
    assert pi_usage["cacheWrite"] == 20
    assert pi_usage["output"] == 50
    assert pi_usage["totalTokens"] == 210


def test_review_item13_rejected_url_credentials_redacted_in_audit(tmp_path):
    """Item 13: Rejected URL with user:pass@ must NEVER leak plaintext credentials into research-audit.jsonl."""
    audit_path = tmp_path / "research-audit.jsonl"
    wf = WebFetch(audit_log=audit_path)
    with pytest.raises(PermissionError):
        wf.fetch("https://alice:TopSecretPass99@example.com/private?api_key=leak123")
    raw_audit = audit_path.read_text(encoding="utf-8")
    assert "TopSecretPass99" not in raw_audit
    assert "alice" not in raw_audit
    assert "leak123" not in raw_audit
    assert "[REDACTED]@" in raw_audit


def test_review_item14_alt_worker_text_only_and_never_enables_vision(tmp_path):
    """Item 14: alt-worker models.json entry is always ['text'] even when primary has vision_input=True."""
    pub = tmp_path / "pub-vision"
    pub.mkdir()
    pi = Pi(
        "gpt-6.2-astra",
        "openai-responses",
        272000,
        16384,
        vision_input=True,
        alt_worker_model="claude-fable-5-2",
        alt_worker_api="anthropic-messages",
        alt_worker_context_window=1000000,
        alt_worker_max_output_tokens=16384,
    )
    pi.configure(pub, "# opening\n", write_gm_memo=False)
    models = json.loads((pub / "models.json").read_text(encoding="utf-8"))["providers"]["gen2"]["models"]
    by_id = {m["id"]: m for m in models}
    assert by_id["gpt-6.2-astra"]["input"] == ["text", "image"]
    assert by_id["claude-fable-5-2"]["input"] == ["text"]

    args = types.SimpleNamespace(vision=None)
    assert gen2_run.resolve_vision(args, {"model": "text-only-llm", "image_tokens_upper": 0}, None) is False



def test_route_b_launch_profile_schema_resolves_controls_and_bounds():
    raw = _minimal_live_profile(alt_worker={"max_calls_per_run": 30})
    raw.pop("network_research")
    raw["network"] = {
        "l1_search": {"enabled": True, "max_calls_per_run": 1000},
        "l3_dr": {"default_provider": "gemini", "allowed_providers": ["gemini_dr"], "max_per_run": 50,
                  "allow_follow_up": False},
    }
    raw["asset_controls"] = {"automatic_enabled": False, "allow_remote_fetch": None,
                              "remote_cache_dir": "/mnt/zt/disk4/public-asset-cache"}
    raw["batch_llm"] = {"enabled": True, "max_requests_per_run": 20}
    config = parse_profile(raw)
    assert config["network_research"]["l1_search"]["max_calls_per_run"] == 1000
    assert config["alt_worker"]["max_calls_per_run"] == 30
    dr = config["network_research"]["l3_dr"]
    assert (dr["default_provider"], dr["allowed_providers"], dr["max_per_run"], dr["allow_follow_up"]) == (
        "gemini_dr", ["gemini_dr"], 50, False,
    )
    assert config["asset_controls"] == raw["asset_controls"]
    assert config["batch_llm"]["enabled"] and config["batch_llm"]["max_requests_per_run"] == 20
    assert config["batch_llm"]["max_concurrency"] == 4

    for invalid in ({"allowed_providers": []}, {"allowed_providers": ["gemini_chat"]},
                    {"allowed_providers": ["gemini_dr", "both"]}, {"default_provider": "auto"},
                    {"max_per_run": 51}):
        bad = {**raw, "network": {"l3_dr": {**raw["network"]["l3_dr"], **invalid}}}
        with pytest.raises(ValueError):
            parse_profile(bad)
