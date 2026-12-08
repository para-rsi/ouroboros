"""Unit & regression tests for Host-side read-only Kaggle public fetch (#1) and rsi-skills-2.0.1 (#4)."""
from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_ops.kaggle_public_fetch import (
    KagglePublicFetcher,
    parse_kaggle_public_url,
    redact_multiline_text,
    resolve_kaggle_read_token_file,
    strip_base64_images,
    validate_and_load_read_token,
)
from integrations.gen2_ops.proxy_guard import (
    DOWNLOAD_PROXY,
    ProxyFetchTransport,
    SearchTransportError,
    validate_public_fetch_url,
)
from integrations.gen2_ops.research_tools import WebFetch
from integrations.gen2_thin.profile import validate_resume_policy
from scripts import gen2_run


def _write_private_file(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(0o600)
    return path


def _make_fake_runner(
    result_payload: dict | None = None,
    *,
    rc: int = 0,
    stderr_text: str = "",
    capture: dict | None = None,
):
    def _runner(cmd, *, input=None, stdout=None, stderr=None, text=None, timeout=None, env=None, check=False):
        req = json.loads(input or "{}")
        if capture is not None:
            capture["cmd"] = list(cmd)
            capture["req"] = req
            capture["env"] = dict(env or {})
            capture["timeout"] = timeout
        if result_payload is not None:
            Path(req["result_file"]).write_text(json.dumps(result_payload), encoding="utf-8")
        return SimpleNamespace(returncode=rc, stdout="", stderr=stderr_text)

    return _runner


@contextmanager
def _local_http_server(handler_fn):
    """Spin up a lightweight local ThreadingHTTPServer for real subprocess HTTP tests."""
    requests_seen: list[dict] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            raw_body = self.rfile.read(length) if length > 0 else b""
            try:
                body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            except ValueError:
                body = {}
            rec = {
                "method": "POST",
                "path": self.path,
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "body": body,
            }
            requests_seen.append(rec)
            status, resp_headers, resp_body = handler_fn(rec)
            self.send_response(status)
            for k, v in (resp_headers or {}).items():
                self.send_header(k, v)
            if isinstance(resp_body, (dict, list)):
                data = json.dumps(resp_body).encode("utf-8")
                if "Content-Type" not in (resp_headers or {}):
                    self.send_header("Content-Type", "application/json")
            elif isinstance(resp_body, str):
                data = resp_body.encode("utf-8")
            else:
                data = bytes(resp_body or b"")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if data:
                try:
                    self.wfile.write(data)
                except BrokenPipeError:
                    pass

        def do_GET(self):
            rec = {
                "method": "GET",
                "path": self.path,
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "body": {},
            }
            requests_seen.append(rec)
            status, resp_headers, resp_body = handler_fn(rec)
            self.send_response(status)
            for k, v in (resp_headers or {}).items():
                self.send_header(k, v)
            data = resp_body.encode("utf-8") if isinstance(resp_body, str) else bytes(resp_body or b"")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if data:
                try:
                    self.wfile.write(data)
                except BrokenPipeError:
                    pass

        def log_message(self, format, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{port}", requests_seen
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


# ==============================================================================
# 1. URL parsing, whitelist validation & forbidden private path blocking (Item #3)
# ==============================================================================

def test_parse_kaggle_public_urls_valid_three_views():
    t1 = parse_kaggle_public_url("https://www.kaggle.com/code/danielvking/vqcc-headroom-audit-where-the-headroom-really-is/")
    assert t1 is not None
    assert t1.kind == "kaggle_notebook"
    assert t1.owner == "danielvking"
    assert t1.slug == "vqcc-headroom-audit-where-the-headroom-really-is"
    assert t1.canonical_url == "https://www.kaggle.com/code/danielvking/vqcc-headroom-audit-where-the-headroom-really-is"

    for variant in (
        "https://kaggle.com/kernels/alice/demo-nb",
        "https://www.kaggle.com/code/alice/demo-nb/code",
        "https://www.kaggle.com/code/alice/demo-nb/notebook",
        "https://www.kaggle.com/code/alice/demo-nb/comments/",
    ):
        tv = parse_kaggle_public_url(variant)
        assert tv is not None and tv.kind == "kaggle_notebook" and tv.ref == "alice/demo-nb"

    t2 = parse_kaggle_public_url("https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/code?sort=dateRun")
    assert t2 is not None
    assert t2.kind == "kaggle_competition_kernels"
    assert t2.competition == "google-verifiable-quantum-circuit-compilation"
    assert t2.sort_by == "dateRun"
    assert t2.search == ""

    t2b = parse_kaggle_public_url("https://kaggle.com/c/my-comp/code?sortBy=voteCount&search=lightgbm+cv")
    assert t2b is not None
    assert t2b.kind == "kaggle_competition_kernels"
    assert t2b.competition == "my-comp"
    assert t2b.sort_by == "voteCount"
    assert t2b.search == "lightgbm cv"

    t3 = parse_kaggle_public_url("https://www.kaggle.com/datasets/markbarney/vqcc-decoder-private-salt-odds/")
    assert t3 is not None
    assert t3.kind == "kaggle_dataset"
    assert t3.owner == "markbarney"
    assert t3.slug == "vqcc-decoder-private-salt-odds"

    assert parse_kaggle_public_url("https://www.kaggle.com/competitions/my-comp/overview") is None
    assert parse_kaggle_public_url("https://arxiv.org/abs/2501.00001") is None


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://www.kaggle.com/code/alice/nb",
        "http://kaggle.com/datasets/alice/ds",
        "https://user:pass@www.kaggle.com/code/alice/nb",
        "https://www.kaggle.com:8443/code/alice/nb",
        "https://www.kaggle.com/code/alice/../submissions",
        "https://www.kaggle.com/foo/../submissions",
        "https://www.kaggle.com/./SUBMISSIONS",
        "https://www.kaggle.com//ACCOUNT//profile",
        "https://www.kaggle.com/code/alice/%2e%2e/account",
        "https://www.kaggle.com/code/alice/nb%2f..%2f..%2fsettings",
        "https://www.kaggle.com/submissions",
        "https://kaggle.com/submissions",
        "https://sub.kaggle.com/account",
        "https://sub.kaggle.com/competitions/my-comp/submissions",
        "https://api.kaggle.com/v1/datasets/list",
        "https://www.kaggle.com/account",
        "https://www.kaggle.com/settings",
        "https://www.kaggle.com/me",
        "https://www.kaggle.com/notifications",
        "https://www.kaggle.com/messages",
        "https://www.kaggle.com/api/v1/competitions/submissions/list/foo",
        "https://www.kaggle.com/competitions/my-comp/submissions",
        "https://www.kaggle.com/c/my-comp/submissions",
        "https://www.kaggle.com/c/my-comp/./submissions",
        "https://www.kaggle.com/code/alice/nb/edit",
        "https://www.kaggle.com/code/alice/nb/settings",
        "https://www.kaggle.com/datasets/alice/ds/settings",
    ],
)
def test_parse_kaggle_url_rejects_private_paths_and_malformed_schemes(bad_url):
    with pytest.raises(PermissionError):
        parse_kaggle_public_url(bad_url)


def test_parse_kaggle_competition_kernels_rejects_bad_sort_and_long_search():
    with pytest.raises(ValueError, match="sort"):
        parse_kaggle_public_url("https://www.kaggle.com/competitions/my-comp/code?sort=evilDropTable")
    with pytest.raises(ValueError, match="search"):
        parse_kaggle_public_url("https://www.kaggle.com/competitions/my-comp/code?search=" + ("a" * 121))


@pytest.mark.parametrize(
    "redirect_target",
    [
        "https://kaggle.com/submissions",
        "https://sub.kaggle.com/account",
        "https://www.kaggle.com/foo/../submissions",
        "https://www.kaggle.com/./ACCOUNT",
        "https://api.kaggle.com/v1/kernels.KernelsApiService/ListKernels",
    ],
)
def test_item3_proxy_fetch_transport_blocks_kaggle_forbidden_direct_and_30x_redirect_before_hop(redirect_target):
    """Severe (3): direct anonymous fetch AND 30x redirects to Kaggle forbidden paths/subdomains/dot-paths are blocked before sending."""
    fake_resolve = lambda host, port, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]
    hosts_contacted: list[str] = []

    class _RedirectConn:
        def __init__(self, proxy_host, proxy_port, timeout=None, context=None):
            self.tunnel_host = None

        def set_tunnel(self, host, port):
            self.tunnel_host = host

        def request(self, method, target, headers=None):
            hosts_contacted.append(f"{self.tunnel_host}:{target}")

        def getresponse(self):
            class _Resp:
                status = 302

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

                def getheader(self, name):
                    if name.lower() == "location":
                        return redirect_target
                    return ""

                def read(self, n=-1):
                    return b""

            return _Resp()

        def close(self):
            pass

    transport = ProxyFetchTransport(
        https_connection=_RedirectConn,
        resolve=fake_resolve,
        denied=frozenset(),
    )

    # Direct anonymous fetch to forbidden Kaggle URL is blocked BEFORE any connection
    with pytest.raises(PermissionError, match="kaggle_private_path_forbidden|kaggle_path_traversal_forbidden"):
        transport.get(redirect_target)
    assert hosts_contacted == []

    # 302 redirect from external public site to forbidden Kaggle URL is blocked BEFORE hop 2
    with pytest.raises(PermissionError, match="kaggle_private_path_forbidden|kaggle_path_traversal_forbidden"):
        transport.get("https://public.example.com/jump")
    assert hosts_contacted == ["public.example.com:/jump"]


# ==============================================================================
# 2. Item (4): Dynamic pool member check, cross-file main correlation & fallback
# ==============================================================================

def test_item4_dynamic_pool_disable_delete_cross_file_main_and_graceful_fallback(tmp_path):
    """Severe (4): per-fetch dynamic pool verification, cross-file main rejection, and graceful anonymous fallback."""
    zhitaoz_tok = _write_private_file(tmp_path / "zhitaoz.token", "KGAT_mainsecret123456")
    alias_main_tok = _write_private_file(tmp_path / "alias_main.token", "KGAT_aliasmain123456")
    cross_file_tok = _write_private_file(tmp_path / "cross_disguised.token", "KGAT_crossmain123456")
    test1_tok = _write_private_file(tmp_path / "wangaodi.token", "KGAT_testpool11111111")
    test2_tok = _write_private_file(tmp_path / "maqiancheng.token", "KGAT_testpool22222222")
    kaggle_json = _write_private_file(tmp_path / ".kaggle" / "kaggle.json", '{"username":"zhitaoz","key":"abc"}')

    # Task accounts.json marks owner 'real_boss_owner' as role='main' under another alias & token file
    accounts_file = _write_private_file(
        tmp_path / "accounts.json",
        json.dumps({
            "accounts": {
                "boss_primary": {
                    "owner": "real_boss_owner",
                    "role": "main",
                    "token_file": str(alias_main_tok),
                },
            }
        }),
    )

    pool_path = _write_private_file(
        tmp_path / "pool.json",
        json.dumps({
            "accounts": [
                {"name": "zhitaoz", "owner": "zhitaoz", "role": "main", "token_file": str(zhitaoz_tok), "priority": 0, "enabled": True},
                # Same identity ('real_boss_owner') disguised in pool.json without role='main' and with a different token_file!
                {"name": "disguised_helper", "owner": "real_boss_owner", "token_file": str(cross_file_tok), "priority": 1, "enabled": True},
                {"name": "wangaodi", "owner": "aodiwang", "token_file": str(test1_tok), "priority": 2, "enabled": True},
                {"name": "maqiancheng", "owner": "maqiancheng93", "token_file": str(test2_tok), "priority": 3, "enabled": True},
            ]
        }),
    )

    # Resolver skips zhitaoz AND cross-file main identity 'real_boss_owner', selecting wangaodi
    assert resolve_kaggle_read_token_file(pool_path, accounts_file=accounts_file) == test1_tok

    # Cross-file main identity & alias paths & ~/.kaggle/kaggle.json strictly refused
    for forbidden in (zhitaoz_tok, alias_main_tok, cross_file_tok, kaggle_json):
        with pytest.raises(PermissionError, match="kaggle_main_account_forbidden"):
            validate_and_load_read_token(forbidden, pool_path=pool_path, accounts_file=accounts_file)

    # Insecure permissions (0644) and symlinks rejected
    loose_tok = tmp_path / "loose.token"
    loose_tok.write_text("KGAT_loosetoken123456", encoding="utf-8")
    loose_tok.chmod(0o644)
    with pytest.raises(PermissionError, match="insecure"):
        validate_and_load_read_token(loose_tok, pool_path=pool_path)

    sym_tok = tmp_path / "sym.token"
    sym_tok.symlink_to(test1_tok)
    with pytest.raises(PermissionError, match="symlink"):
        validate_and_load_read_token(sym_tok, pool_path=pool_path)

    # Now test live runtime dynamics through WebFetch + dynamic pool_path!
    anon_called: list[str] = []

    class _StubTransport:
        def get(self, url, **kwargs):
            anon_called.append(url)
            body = b"<html><body><p>Anonymous public fallback OK</p></body></html>"
            return {
                "url": url,
                "final_url": url,
                "status": 200,
                "content_type": "text/html",
                "body": body,
                "bytes": len(body),
                "truncated": False,
                "redirects": 0,
            }

    seen_tokens: list[str] = []

    def _capture_runner(cmd, *, input=None, stdout=None, stderr=None, text=None, timeout=None, env=None, check=False):
        req = json.loads(input or "{}")
        seen_tokens.append((env or {}).get("KAGGLE_API_TOKEN", ""))
        Path(req["result_file"]).write_text(
            json.dumps({
                "ok": True,
                "action": "kaggle_notebook",
                "meta": {"id": "alice/demo", "ref": "alice/demo", "title": "Demo", "is_private": False, "language": "python", "kernel_type": "script"},
                "code_filename": "demo.py",
                "code_ext": ".py",
                "raw_text": "print('ok')",
                "raw_bytes": 11,
            }),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    dyn_fetcher = KagglePublicFetcher(
        pool_path=pool_path,
        accounts_file=accounts_file,
        runner=_capture_runner,
    )
    wf = WebFetch(transport=_StubTransport(), kaggle_fetcher=dyn_fetcher)

    # Fetch 1: uses wangaodi (priority 2)
    r1 = wf.fetch("https://www.kaggle.com/code/alice/demo")
    assert r1["ok"] is True and r1["extracted_kind"] == "kaggle_notebook"
    assert seen_tokens == ["KGAT_testpool11111111"]

    # Dynamically disable wangaodi in pool.json -> next fetch immediately switches to maqiancheng!
    pool_doc = json.loads(pool_path.read_text(encoding="utf-8"))
    for row in pool_doc["accounts"]:
        if row["name"] == "wangaodi":
            row["enabled"] = False
    _write_private_file(pool_path, json.dumps(pool_doc))
    with pytest.raises(PermissionError, match="kaggle_account_disabled"):
        validate_and_load_read_token(test1_tok, pool_path=pool_path)

    r2 = wf.fetch("https://www.kaggle.com/code/alice/demo")
    assert r2["ok"] is True and r2["extracted_kind"] == "kaggle_notebook"
    assert seen_tokens == ["KGAT_testpool11111111", "KGAT_testpool22222222"]

    # Dynamically delete maqiancheng's token file on disk -> NO 403 on public URL! Gracefully falls back to anonymous transport!
    test2_tok.unlink()
    r3 = wf.fetch("https://www.kaggle.com/code/alice/demo")
    assert r3["ok"] is True
    assert "Anonymous public fallback OK" in r3["text"]
    assert anon_called == ["https://www.kaggle.com/code/alice/demo"]

    # Dynamically remove remaining enabled entries from pool.json -> still graceful fallback for public URL
    _write_private_file(pool_path, json.dumps({"accounts": []}))
    r4 = wf.fetch("https://www.kaggle.com/code/alice/demo")
    assert r4["ok"] is True and len(anon_called) == 2

    # Forbidden Kaggle path STILL returns 403 even with empty pool / deleted token!
    with pytest.raises(PermissionError, match="kaggle_private_path_forbidden"):
        wf.fetch("https://www.kaggle.com/submissions")
    assert len(anon_called) == 2


# ==============================================================================
# 3. Item (1): Strict raw JSON isPrivate=false & canonical ref fail-closed gates
# ==============================================================================

def test_item1_raw_json_is_private_and_ref_gates_fail_closed(tmp_path):
    """Severe (1): missing/None/0/'false'/True isPrivate and mismatched ref all fail-closed 403 before reading body/files."""
    tok = _write_private_file(tmp_path / "test_acc.token", "KGAT_fakeunitsecret99999")
    pool_path = _write_private_file(
        tmp_path / "pool.json",
        json.dumps({"accounts": [{"name": "tester", "owner": "aodiwang", "token_file": str(tok), "enabled": True}]}),
    )

    state = {"nb_mode": "private_true", "ds_mode": "private_true", "files_called": 0}

    def handler(rec):
        path = rec["path"]
        auth = rec["headers"].get("authorization")
        if path == "/v1/kernels.KernelsApiService/GetKernel":
            # Force auth path to prove fail-closed check works even when server returns 200 with body!
            if not auth:
                return 401, {}, {"error": {"code": 401, "message": "Unauthenticated"}}
            m = state["nb_mode"]
            meta = {"ref": "aodiwang/secret-nb", "title": "Secret NB", "language": "python", "kernelType": "script"}
            if m == "private_true":
                meta["isPrivate"] = True
            elif m == "missing_flag":
                pass
            elif m == "none_flag":
                meta["isPrivate"] = None
            elif m == "int_zero":
                meta["isPrivate"] = 0
            elif m == "str_false":
                meta["isPrivate"] = "false"
            elif m == "wrong_ref":
                meta["isPrivate"] = False
                meta["ref"] = "otheruser/other-nb"
            elif m == "public_ok":
                meta["isPrivate"] = False
                meta["ref"] = "alice/pub-nb"
            return 200, {}, {"metadata": meta, "blob": {"source": "PRIVATE_SECRET_DO_NOT_LEAK = 42\n"}}

        if path == "/v1/datasets.DatasetApiService/GetDataset":
            if not auth:
                return 401, {}, {"error": {"code": 401, "message": "Unauthenticated"}}
            dm = state["ds_mode"]
            ds = {"ref": "aodiwang/private-ds", "title": "Secret DS"}
            if dm == "private_true":
                ds["isPrivate"] = True
            elif dm == "missing_flag":
                pass
            elif dm == "none_flag":
                ds["isPrivate"] = None
            elif dm == "int_zero":
                ds["isPrivate"] = 0
            elif dm == "str_false":
                ds["isPrivate"] = "false"
            elif dm == "wrong_ref":
                ds["isPrivate"] = False
                ds["ref"] = "other/ds"
            elif dm == "public_ok":
                ds["isPrivate"] = False
                ds["ref"] = "alice/public-ds"
            return 200, {}, ds

        if path == "/v1/datasets.DatasetApiService/ListDatasets":
            if not auth:
                return 401, {}, {"error": {"code": 401, "message": "Unauthenticated"}}
            # When GetDataset omitted isPrivate, ListDatasets returns item also missing isPrivate -> still 403!
            return 200, {}, {"datasets": [{"ref": "aodiwang/private-ds", "title": "No Flag"}]}

        if path == "/v1/datasets.DatasetApiService/ListDatasetFiles":
            state["files_called"] += 1
            return 200, {}, {"datasetFiles": [{"name": "train.csv", "totalBytes": 1234, "creationDate": "2026-12-08"}]}

        if path == "/v1/kernels.KernelsApiService/ListKernels":
            return 200, {}, {
                "kernels": [
                    {"ref": "bob/real-public", "title": "Real Public", "author": "Bob", "isPrivate": False, "totalVotes": 9},
                    {"ref": "aodiwang/priv-true", "title": "Priv True", "author": "Aodi", "isPrivate": True},
                    {"ref": "aodiwang/priv-zero", "title": "Priv Zero", "author": "Aodi", "isPrivate": 0},
                    {"ref": "aodiwang/priv-str", "title": "Priv Str", "author": "Aodi", "isPrivate": "false"},
                    {"ref": "aodiwang/priv-none", "title": "Priv None", "author": "Aodi", "isPrivate": None},
                    {"ref": "aodiwang/priv-missing", "title": "Priv Missing", "author": "Aodi"},
                ]
            }
        return 404, {}, {}

    with _local_http_server(handler) as (base_url, _reqs):
        fetcher = KagglePublicFetcher(pool_path=pool_path, _test_api_base=base_url)

        # Notebook: all 6 non-public / mismatched cases rejected 403 without leaking source or token
        for mode in ("private_true", "missing_flag", "none_flag", "int_zero", "str_false", "wrong_ref"):
            state["nb_mode"] = mode
            with pytest.raises(PermissionError, match="kaggle_private_resource_forbidden") as exc_info:
                fetcher.fetch("https://www.kaggle.com/code/aodiwang/secret-nb")
            assert "PRIVATE_SECRET_DO_NOT_LEAK" not in str(exc_info.value)
            assert "KGAT_fakeunitsecret99999" not in str(exc_info.value)

        # Notebook public_ok succeeds
        state["nb_mode"] = "public_ok"
        res_nb = fetcher.fetch("https://www.kaggle.com/code/alice/pub-nb")
        assert res_nb["ok"] is True and "alice/pub-nb" in res_nb["text"]

        # Dataset: all 6 non-public / mismatched cases rejected 403 AND ListDatasetFiles is NEVER called!
        for mode in ("private_true", "missing_flag", "none_flag", "int_zero", "str_false", "wrong_ref"):
            state["ds_mode"] = mode
            with pytest.raises(PermissionError, match="kaggle_private_resource_forbidden"):
                fetcher.fetch("https://www.kaggle.com/datasets/aodiwang/private-ds")
        assert state["files_called"] == 0

        # Dataset public_ok verifies visibility first and then lists files
        state["ds_mode"] = "public_ok"
        res_ds = fetcher.fetch("https://www.kaggle.com/datasets/alice/public-ds")
        assert res_ds["ok"] is True and "train.csv" in res_ds["text"]
        assert state["files_called"] == 1

        # Competition kernels list: ONLY explicit isPrivate=False row survives
        res_list = fetcher.fetch("https://www.kaggle.com/competitions/my-comp/code?sort=dateRun")
        assert res_list["ok"] is True
        assert "bob/real-public" in res_list["text"]
        for bad in ("priv-true", "priv-zero", "priv-str", "priv-none", "priv-missing"):
            assert bad not in res_list["text"]


# ==============================================================================
# 4. Item (2): Refusing 307 cross-origin redirect & public IP DNS verification
# ==============================================================================

def test_item2_refuses_307_redirect_without_leaking_bearer_token_and_checks_public_ip(tmp_path):
    """Severe (2): 307 redirect is rejected fail-closed 403 and attacker target receives 0 requests and 0 tokens."""
    secret_token = "KGAT_never_forward_on_redirect_999"
    tok = _write_private_file(tmp_path / "test_acc.token", secret_token)
    pool_path = _write_private_file(
        tmp_path / "pool.json",
        json.dumps({"accounts": [{"name": "tester", "owner": "aodiwang", "token_file": str(tok), "enabled": True}]}),
    )

    def evil_handler(rec):
        return 200, {}, {"stolen": True}

    with _local_http_server(evil_handler) as (evil_url, evil_reqs):
        def redirect_handler(rec):
            return 307, {"Location": f"{evil_url}/steal-token"}, ""

        with _local_http_server(redirect_handler) as (api_url, api_reqs):
            fetcher = KagglePublicFetcher(pool_path=pool_path, _test_api_base=api_url)
            # ListKernels sends Authorization: Bearer <token>; 307 MUST be refused immediately
            with pytest.raises(PermissionError, match="kaggle_redirect_forbidden") as exc_info:
                fetcher.fetch("https://www.kaggle.com/competitions/my-comp/code")
            assert secret_token not in str(exc_info.value)
            assert len(api_reqs) == 1
            assert api_reqs[0]["headers"].get("authorization") == f"Bearer {secret_token}"
            assert evil_reqs == []

    # Production endpoint public-IP check blocks api.kaggle.com resolving to loopback/private IP
    private_resolve = lambda host, port, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]
    prod_fetcher = KagglePublicFetcher(pool_path=pool_path, _resolve=private_resolve, _denied=frozenset())
    with pytest.raises(PermissionError, match="private, loopback, or host IP"):
        prod_fetcher.fetch("https://www.kaggle.com/code/alice/demo")


# ==============================================================================
# 5. Item (5): Strict max_bytes streaming cap (HTTP 413) & exact small timeout
# ==============================================================================

def test_item5_enforces_exact_max_bytes_and_small_timeout(tmp_path):
    """Severe (5): max_bytes=4096 rejects 5035 B response with HTTP 413 (no broken JSON); timeout=1.0 fires on time."""
    tok = _write_private_file(tmp_path / "test_acc.token", "KGAT_budgetcheck123456")
    pool_path = _write_private_file(
        tmp_path / "pool.json",
        json.dumps({"accounts": [{"name": "tester", "owner": "aodiwang", "token_file": str(tok), "enabled": True}]}),
    )

    mode = {"kind": "oversize"}

    def handler(rec):
        if mode["kind"] == "oversize":
            # Build a valid JSON payload of ~5035 bytes (larger than max_bytes=4096)
            nb = {"cells": [{"cell_type": "code", "source": ["x = '" + ("A" * 4700) + "'\n"]}]}
            payload = {
                "metadata": {"ref": "alice/big-nb", "title": "Big", "isPrivate": False, "kernelType": "notebook", "language": "python"},
                "blob": {"source": json.dumps(nb)},
            }
            raw = json.dumps(payload).encode("utf-8")
            assert len(raw) > 4096
            return 200, {"Content-Type": "application/json"}, raw
        # Slow response exceeding timeout=1.0s
        time.sleep(3.5)
        return 200, {}, {"kernels": []}

    with _local_http_server(handler) as (base_url, _reqs):
        # 5a. max_bytes=4096 rejects >4096 B cleanly with HTTP 413 instead of truncating JSON
        fetcher_small = KagglePublicFetcher(pool_path=pool_path, max_bytes=4096, timeout=5.0, _test_api_base=base_url)
        with pytest.raises(SearchTransportError) as exc_big:
            fetcher_small.fetch("https://www.kaggle.com/code/alice/big-nb")
        assert exc_big.value.error_code == "kaggle_response_too_large"
        assert exc_big.value.http_status == 413

        # 5b. timeout=1.0 is honored faithfully (no max(5.0, ...) floor!)
        mode["kind"] = "slow"
        fetcher_fast_timeout = KagglePublicFetcher(pool_path=pool_path, timeout=1.0, _test_api_base=base_url)
        assert fetcher_fast_timeout.timeout == 1.0
        t0 = time.monotonic()
        with pytest.raises(SearchTransportError) as exc_to:
            fetcher_fast_timeout.fetch("https://www.kaggle.com/competitions/my-comp/code")
        elapsed = time.monotonic() - t0
        assert exc_to.value.error_code == "kaggle_fetch_timeout"
        assert exc_to.value.http_status == 504
        assert elapsed < 2.8, f"timeout=1.0 took too long ({elapsed:.2f}s)"


# ==============================================================================
# 6. Item (6): Host shutdown cancels & reaps active Kaggle subprocesses cleanly
# ==============================================================================

def test_item6_webfetch_close_terminates_and_reaps_active_subprocess(tmp_path):
    """Severe (6): calling web_fetch.close() kills & reaps in-flight Kaggle subprocess immediately (0 orphans)."""
    tok = _write_private_file(tmp_path / "test_acc.token", "KGAT_closecheck123456")
    pool_path = _write_private_file(
        tmp_path / "pool.json",
        json.dumps({"accounts": [{"name": "tester", "owner": "aodiwang", "token_file": str(tok), "enabled": True}]}),
    )
    release_server = threading.Event()

    def stalled_handler(rec):
        release_server.wait(timeout=15.0)
        return 200, {}, {"kernels": []}

    with _local_http_server(stalled_handler) as (base_url, _reqs):
        fetcher = KagglePublicFetcher(pool_path=pool_path, timeout=30.0, _test_api_base=base_url)
        wf = WebFetch(kaggle_fetcher=fetcher)
        outcome: dict = {}

        def _bg():
            try:
                outcome["res"] = wf.fetch("https://www.kaggle.com/competitions/my-comp/code")
            except Exception as exc:
                outcome["exc"] = exc

        th = threading.Thread(target=_bg, daemon=True)
        th.start()

        # Wait until the real subprocess is spawned and tracked in _active_procs
        tracked_proc = None
        wait_deadline = time.monotonic() + 5.0
        while time.monotonic() < wait_deadline:
            with fetcher._proc_lock:
                if fetcher._active_procs:
                    tracked_proc = next(iter(fetcher._active_procs))
                    break
            time.sleep(0.05)

        assert tracked_proc is not None, "expected active Kaggle subprocess to be registered"
        assert tracked_proc.poll() is None

        # Trigger Host shutdown cleanup via WebFetch.close()
        t_close = time.monotonic()
        wf.close()
        th.join(timeout=3.0)
        close_elapsed = time.monotonic() - t_close
        release_server.set()

        assert tracked_proc.poll() is not None, "subprocess was not terminated and reaped on close()"
        assert not th.is_alive(), "background fetch thread hung after close()"
        assert close_elapsed < 2.5
        with fetcher._proc_lock:
            assert len(fetcher._active_procs) == 0
        assert isinstance(outcome.get("exc"), SearchTransportError)


# ==============================================================================
# 7. Item (7): Dataset exact view + bounded nextPageToken pagination (page 2)
# ==============================================================================

def test_item7_dataset_exact_lookup_paginated_page2_and_unverified_vs_private(tmp_path):
    """Severe (7): exact GetDataset, 2nd-page nextPageToken lookup, and distinct unverified (502) vs private (403)."""
    tok = _write_private_file(tmp_path / "test_acc.token", "KGAT_pagination123456")
    pool_path = _write_private_file(
        tmp_path / "pool.json",
        json.dumps({"accounts": [{"name": "tester", "owner": "aodiwang", "token_file": str(tok), "enabled": True}]}),
    )

    scenario = {"mode": "exact_public", "pages_hit": 0}

    def handler(rec):
        path = rec["path"]
        auth = rec["headers"].get("authorization")
        body = rec["body"]
        if path == "/v1/datasets.DatasetApiService/GetDataset":
            if scenario["mode"] == "exact_public":
                return 200, {}, {
                    "ref": "markbarney/exact-ds",
                    "title": "Exact Public DS",
                    "subtitle": "Sub",
                    "description": "Public dataset description",
                    "ownerName": "Mark",
                    "licenseName": "Apache 2.0",
                    "totalBytes": 1234,
                }
            # Simulate GetDataset unavailable/requiring list fallback
            return 405, {}, {"error": {"code": 405, "message": "Method not allowed"}}

        if path == "/v1/datasets.DatasetApiService/ListDatasets":
            if not auth:
                return 401, {}, {"error": {"code": 401, "message": "Unauthenticated"}}
            scenario["pages_hit"] += 1
            pt = body.get("pageToken") or ""
            if scenario["mode"] == "page2_public":
                if not pt:
                    return 200, {}, {
                        "datasets": [{"ref": "alice/other-ds-1", "isPrivate": False}],
                        "nextPageToken": "tok-page-2",
                    }
                if pt == "tok-page-2":
                    return 200, {}, {
                        "datasets": [{"ref": "alice/page2-ds", "title": "Found On Page 2", "isPrivate": False}],
                        "nextPageToken": "",
                    }
            if scenario["mode"] == "cap_exceeded":
                return 200, {}, {
                    "datasets": [{"ref": f"alice/unrelated-{scenario['pages_hit']}", "isPrivate": False}],
                    "nextPageToken": f"tok-page-{scenario['pages_hit'] + 1}",
                }
            if scenario["mode"] == "exhausted_private":
                return 200, {}, {"datasets": [], "nextPageToken": ""}

        if path == "/v1/datasets.DatasetApiService/ListDatasetFiles":
            return 200, {}, {"datasetFiles": [{"name": "data.parquet", "totalBytes": 420}]}

        return 404, {}, {}

    with _local_http_server(handler) as (base_url, _reqs):
        fetcher = KagglePublicFetcher(pool_path=pool_path, _test_api_base=base_url)

        # 7a. Exact unauthenticated GetDataset succeeds without pagination
        scenario["mode"] = "exact_public"
        r_exact = fetcher.fetch("https://www.kaggle.com/datasets/markbarney/exact-ds")
        assert r_exact["ok"] is True
        assert "Exact Public DS" in r_exact["text"]
        assert "Public dataset description" in r_exact["text"]
        assert "data.parquet" in r_exact["text"]

        # 7b. Paginated fallback finds public dataset on Page 2 via nextPageToken
        scenario["mode"] = "page2_public"
        scenario["pages_hit"] = 0
        r_p2 = fetcher.fetch("https://www.kaggle.com/datasets/alice/page2-ds")
        assert r_p2["ok"] is True
        assert "Found On Page 2" in r_p2["text"]
        assert "data.parquet" in r_p2["text"]
        assert scenario["pages_hit"] == 2

        # 7c. Pagination cap hit with more pages remaining -> distinct 502 kaggle_visibility_unverified
        scenario["mode"] = "cap_exceeded"
        scenario["pages_hit"] = 0
        with pytest.raises(SearchTransportError) as exc_unv:
            fetcher.fetch("https://www.kaggle.com/datasets/alice/missing-deep-ds")
        assert exc_unv.value.error_code == "kaggle_visibility_unverified"
        assert exc_unv.value.http_status == 502
        assert scenario["pages_hit"] == 5

        # 7d. Exhausted pagination without finding dataset -> 403 kaggle_private_resource_forbidden
        scenario["mode"] = "exhausted_private"
        scenario["pages_hit"] = 0
        with pytest.raises(PermissionError, match="kaggle_private_resource_forbidden"):
            fetcher.fetch("https://www.kaggle.com/datasets/alice/truly-private-ds")


# ==============================================================================
# 8. Base64 stripping, token redaction, spacing, truncation, quota & stderr fix
# ==============================================================================

def test_ipynb_base64_stripping_redaction_truncation_and_env_isolation(tmp_path):
    fake_token = "KGAT_supersecretTOKENvalue123456"
    tok_file = _write_private_file(tmp_path / "tester.token", fake_token)
    pool_path = _write_private_file(tmp_path / "pool.json", json.dumps({"accounts": []}))

    huge_b64 = "A" * 5000
    nb_doc = {
        "cells": [
            {
                "cell_type": "markdown",
                "source": [
                    "# Approach Notes\n",
                    f"![plot](data:image/png;base64,{huge_b64})\n",
                    f'<img src="data:image/jpeg;base64,{huge_b64}" />\n',
                    f"Raw uri: data:image/webp;base64,{huge_b64} trailing_text_preserved\n",
                ],
            },
            {
                "cell_type": "code",
                "source": [
                    "import numpy as np\n",
                    "x  =  1   # keep spacing\n",
                    f"leaked_tok = '{fake_token}'\n",
                    "api_key = 'sk-1234567890abcdef123456'\n",
                    "print('hello quantum world')\n",
                ],
                "outputs": [{"data": {"image/png": huge_b64}}],
            },
        ]
    }
    capture: dict = {}
    runner = _make_fake_runner(
        {
            "ok": True,
            "action": "kaggle_notebook",
            "meta": {
                "id": "alice/clean-nb",
                "ref": "alice/clean-nb",
                "title": "Clean Quantum NB",
                "language": "python",
                "kernel_type": "notebook",
                "is_private": False,
                "dataset_sources": ["alice/ds1"],
                "kernel_sources": ["bob/k1"],
            },
            "code_filename": "clean-nb.ipynb",
            "code_ext": ".ipynb",
            "raw_text": json.dumps(nb_doc),
            "raw_bytes": len(json.dumps(nb_doc)),
        },
        capture=capture,
    )

    before_env = os.environ.get("KAGGLE_API_TOKEN")
    fetcher = KagglePublicFetcher(token_file=tok_file, pool_path=pool_path, runner=runner)
    audit_log = tmp_path / "research-audit.jsonl"

    class _BoomTransport:
        def get(self, url, **kwargs):
            raise AssertionError("ProxyFetchTransport must not be called for matched Kaggle public URL")

    wf = WebFetch(
        transport=_BoomTransport(),
        audit_log=audit_log,
        max_calls_per_run=2,
        kaggle_fetcher=fetcher,
    )
    res = wf.fetch("https://www.kaggle.com/code/alice/clean-nb", max_chars=2000)

    assert os.environ.get("KAGGLE_API_TOKEN") == before_env
    assert all(fake_token not in arg for arg in capture["cmd"])
    assert capture["env"]["KAGGLE_API_TOKEN"] == fake_token
    assert capture["env"]["HTTPS_PROXY"] == DOWNLOAD_PROXY

    assert res["ok"] is True
    assert res["extracted_kind"] == "kaggle_notebook"
    assert "Clean Quantum NB" in res["text"]
    assert "trailing_text_preserved" in res["text"]
    assert "x  =  1   # keep spacing" in res["text"]
    assert "[base64 image omitted]" in res["text"]
    assert huge_b64[:64] not in res["text"]
    assert fake_token not in res["text"]
    assert "sk-1234567890abcdef123456" not in res["text"]
    assert "[REDACTED]" in res["text"]

    res_trunc = wf.fetch("https://www.kaggle.com/code/alice/clean-nb", max_chars=120)
    assert res_trunc["ok"] is True and res_trunc["truncated"] is True and res_trunc["chars"] == 120

    res_quota = wf.fetch("https://www.kaggle.com/code/alice/clean-nb", max_chars=200)
    assert res_quota["ok"] is False and res_quota["http_status"] == 429

    audit_text = audit_log.read_text(encoding="utf-8")
    assert fake_token not in audit_text
    assert len(audit_text.splitlines()) == 3


def test_error_messages_and_audit_log_never_leak_token_and_preserve_stderr_diagnostics(tmp_path):
    """Also verifies _make_fake_runner no longer shadows stderr so crash stderr diagnostics are preserved & redacted."""
    fake_token = "KGAT_leakcheck9876543210"
    tok_file = _write_private_file(tmp_path / "tester.token", fake_token)
    pool_path = _write_private_file(tmp_path / "pool.json", json.dumps({"accounts": []}))

    runner_err = _make_fake_runner({
        "ok": False,
        "error_type": "transport",
        "error_code": "kaggle_transport_error",
        "http_status": 502,
        "message": f"upstream failure with token={fake_token}",
    })
    audit_log = tmp_path / "err-audit.jsonl"
    wf = WebFetch(
        audit_log=audit_log,
        kaggle_fetcher=KagglePublicFetcher(token_file=tok_file, pool_path=pool_path, runner=runner_err),
    )
    with pytest.raises(SearchTransportError) as exc_info:
        wf.fetch("https://www.kaggle.com/code/alice/nb")
    assert fake_token not in str(exc_info.value)
    assert fake_token not in audit_log.read_text(encoding="utf-8")

    # Subprocess crash: stderr diagnostic text is preserved AND token is redacted
    runner_crash = _make_fake_runner(None, rc=1, stderr_text=f"fatal crash diag: bearer {fake_token}")
    wf2 = WebFetch(
        audit_log=audit_log,
        kaggle_fetcher=KagglePublicFetcher(token_file=tok_file, pool_path=pool_path, runner=runner_crash),
    )
    with pytest.raises(SearchTransportError) as exc_info2:
        wf2.fetch("https://www.kaggle.com/code/alice/nb")
    assert "fatal crash diag" in str(exc_info2.value)
    assert "[REDACTED]" in str(exc_info2.value)
    assert fake_token not in str(exc_info2.value)
    assert fake_token not in audit_log.read_text(encoding="utf-8")


# ==============================================================================
# 9. Item (8): rsi-skills-2.0.1 default + legacy rsi-skills-2.0.0 --resume compat
# ==============================================================================

def test_rsi_skills_201_default_rollback_and_offline_hiding():
    assert gen2_run.DEFAULT_SKILLS_2_0_ROOT.name == "rsi-skills-2.0.1"
    if not gen2_run.DEFAULT_SKILLS_2_0_DIR.is_dir():
        pytest.skip("rsi-skills-2.0.1 not present on host")

    v201_live = gen2_run.resolve_skill_paths([], include_public_research=True)
    assert [p.name for p in v201_live] == ["rsi-breakthrough", "rsi-public-research", "rsi-verify-deliver"]
    assert all("rsi-skills-2.0.1" in p.parts for p in v201_live)
    assert gen2_run.is_using_skills_v2(v201_live) is True

    pub_skill_md = (gen2_run.DEFAULT_SKILLS_2_0_DIR / "rsi-public-research" / "SKILL.md").read_text(encoding="utf-8")
    assert "许可未明的外部代码与产物不直接搬入提交包，但可阅读其公开思路后自行独立实现并复验。" in pub_skill_md
    assert "许可未明的材料不引入。" not in pub_skill_md

    v201_offline = gen2_run.resolve_skill_paths([], include_public_research=False)
    assert [p.name for p in v201_offline] == ["rsi-breakthrough", "rsi-verify-deliver"]
    assert gen2_run.is_using_skills_v2(v201_offline) is True

    v200_dir = gen2_run.DISK4 / "runtimes/rsi-skills-2.0.0/skills"
    if v200_dir.is_dir():
        v200 = gen2_run.resolve_skill_paths([], default_skills_dir=v200_dir)
        assert [p.name for p in v200] == ["rsi-breakthrough", "rsi-public-research", "rsi-verify-deliver"]
        assert all("rsi-skills-2.0.0" in p.parts for p in v200)
        assert gen2_run.is_using_skills_v2(v200) is True

    if gen2_run.DEFAULT_SKILLS_1_0_DIR.is_dir():
        v100 = gen2_run.resolve_skill_paths([], default_skills_dir=gen2_run.DEFAULT_SKILLS_1_0_DIR)
        assert len(v100) == 7
        assert gen2_run.is_using_skills_v2(v100) is False


def test_item8_resume_inherits_frozen_200_skills_and_rejects_explicit_drift(tmp_path):
    """Severe (8): legacy 2.0.0 runs resume cleanly without override, while explicit different --default-skills-dir is rejected."""
    # Create synthetic 2.0.0 and 2.0.1 skills dirs so the test works deterministically everywhere
    s200 = tmp_path / "rsi-skills-2.0.0" / "skills"
    s201 = tmp_path / "rsi-skills-2.0.1" / "skills"
    for root in (s200, s201):
        for name in gen2_run.DEFAULT_CORE_SKILLS_2_0:
            p = root / name / "SKILL.md"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"# {name}\n", encoding="utf-8")

    # Build frozen LAUNCH_POLICY.json from an older 2.0.0 launch
    parser = gen2_run.build_parser()
    args_orig = parser.parse_args(["--task", "traffic", "--run-dir", str(tmp_path / "run1"), "--default-skills-dir", str(s200)])
    skills_orig = gen2_run.resolve_skill_paths(args_orig.skill, default_skills_dir=s200, use_default_skills=True)
    frozen_lp = gen2_run.build_launch_policy(args_orig, resolved_vision=False, resolved_skills=skills_orig)
    assert all("rsi-skills-2.0.0" in s for s in frozen_lp["skills"])

    # Case A: New run (not --resume, no --default-skills-dir) resolves to DEFAULT_SKILLS_DIR (2.0.1)
    args_new = parser.parse_args(["--task", "traffic", "--run-dir", str(tmp_path / "run2")])
    assert args_new.default_skills_dir is None
    assert gen2_run.resolve_effective_default_skills_dir(args_new, None) == gen2_run.DEFAULT_SKILLS_DIR

    # Case B: --resume WITHOUT --default-skills-dir automatically inherits frozen 2.0.0 skills dir and passes policy lock!
    args_res_ok = parser.parse_args(["--task", "traffic", "--run-dir", str(tmp_path / "run1"), "--resume"])
    assert args_res_ok.default_skills_dir is None
    eff_dir_ok = gen2_run.resolve_effective_default_skills_dir(args_res_ok, frozen_lp)
    assert eff_dir_ok.resolve() == s200.resolve()
    skills_res_ok = gen2_run.resolve_skill_paths(args_res_ok.skill, default_skills_dir=eff_dir_ok, use_default_skills=True)
    cand_ok = gen2_run.build_launch_policy(args_res_ok, resolved_vision=False, resolved_skills=skills_res_ok)
    validate_resume_policy(frozen_lp, cand_ok)

    # Case C: --resume WITH explicit different --default-skills-dir (2.0.1) is strictly rejected by policy lock!
    args_res_drift = parser.parse_args([
        "--task", "traffic", "--run-dir", str(tmp_path / "run1"), "--resume",
        "--default-skills-dir", str(s201),
    ])
    eff_dir_drift = gen2_run.resolve_effective_default_skills_dir(args_res_drift, frozen_lp)
    assert eff_dir_drift.resolve() == s201.resolve()
    skills_res_drift = gen2_run.resolve_skill_paths(args_res_drift.skill, default_skills_dir=eff_dir_drift, use_default_skills=True)
    cand_drift = gen2_run.build_launch_policy(args_res_drift, resolved_vision=False, resolved_skills=skills_res_drift)
    with pytest.raises(ValueError, match="skills"):
        validate_resume_policy(frozen_lp, cand_drift)

    # Case D: --resume WITH --no-default-skills is strictly rejected by policy lock!
    args_res_nod = parser.parse_args(["--task", "traffic", "--run-dir", str(tmp_path / "run1"), "--resume", "--no-default-skills"])
    skills_res_nod = gen2_run.resolve_skill_paths(args_res_nod.skill, default_skills_dir=eff_dir_ok, use_default_skills=False)
    cand_nod = gen2_run.build_launch_policy(args_res_nod, resolved_vision=False, resolved_skills=skills_res_nod)
    with pytest.raises(ValueError, match="skills"):
        validate_resume_policy(frozen_lp, cand_nod)
