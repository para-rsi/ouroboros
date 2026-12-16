"""Offline unit tests for Item #479: rsi asset search/request HF shorthand, live delivery, and fail-closed gates."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import socket
import threading
import time
from types import SimpleNamespace

import pytest

from integrations.ouroboros_core import assets as assets_mod, cli as cli_mod, executor as exec_mod, service as svc_mod
from integrations.ouroboros_ops import proxy_guard, public_asset


def _make_policy(cache_dir: Path, *, allow_remote_fetch: bool = True, denied_licenses=()):
    pol = {
        "denied": [],
        "denied_licenses": list(denied_licenses),
        "approved": {},
        "automatic": {
            "enabled": True,
            "allow_remote_fetch": allow_remote_fetch,
            "remote_cache_dir": str(cache_dir),
            "classes": {"model": {}, "dataset": {}},
        },
    }
    return pol, public_asset.automatic_rules(pol)


def _git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()


class _FakeTransport:
    def __init__(self, get_handler=None, download_handler=None):
        self.get_calls: list[dict] = []
        self.download_calls: list[dict] = []
        self._get_handler = get_handler
        self._download_handler = download_handler

    def get(self, url, *, headers=None, timeout=None, max_bytes=None):
        self.get_calls.append({"url": url, "headers": headers, "timeout": timeout, "max_bytes": max_bytes})
        if self._get_handler is None:
            raise AssertionError(f"unexpected network get: {url}")
        return self._get_handler(url, headers=headers, timeout=timeout, max_bytes=max_bytes)

    def download(self, url, consume, *, timeout=None):
        self.download_calls.append({"url": url, "timeout": timeout})
        if self._download_handler is None:
            raise AssertionError(f"unexpected network download: {url}")
        return self._download_handler(url, consume, timeout=timeout)


def test_public_roots_and_default_cache_dir():
    assert assets_mod.DEFAULT_REMOTE_CACHE_DIR == Path("/mnt/zt/disk4/public-asset-cache")
    assert assets_mod.DEFAULT_REMOTE_CACHE_DIR in assets_mod.PUBLIC_ROOTS
    assert Path("/mnt/data") in assets_mod.PUBLIC_ROOTS
    assert "xethub.hf.co" in proxy_guard.HF_ALLOWED_DOMAINS
    assert "hf.co" in proxy_guard.HF_ALLOWED_DOMAINS
    assert "huggingface.co" in proxy_guard.HF_ALLOWED_DOMAINS


def test_local_asset_catalog_json_search_and_zero_network(tmp_path: Path):
    cat = tmp_path / "ASSET_CATALOG.json"
    cat.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": "model:juicefs:timm/convnext_small",
                        "name": "convnext_small",
                        "kind": "model",
                        "repo": "timm/convnext_small.fb_in22k_ft_in1k",
                        "format": ["fp32", "safetensors"],
                        "size_bytes": 200_000_000,
                        "complete": True,
                        "asset_path": "/mnt/data/timm/convnext_small",
                    },
                    {
                        "id": "model:juicefs:qwen/qwen2.5-7b",
                        "name": "Qwen2.5-7B",
                        "kind": "model",
                        "format": ["bf16"],
                        "size_bytes": 14_000_000_000,
                        "complete": True,
                    },
                ],
                "datasets": [
                    {
                        "id": "dataset:juicefs:wellbore_extra",
                        "name": "wellbore_extra",
                        "kind": "dataset",
                        "format": "parquet",
                        "size_bytes": 5_000_000,
                        "complete": True,
                        "topics": ["geology", "wellbore"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    tx = _FakeTransport()  # fails if any network call occurs
    pol, rules = _make_policy(tmp_path / "cache", allow_remote_fetch=True)
    delivery = assets_mod.AssetDelivery(tmp_path / "run", tmp_path / "priv", rules, time.time() + 600)
    verifier = public_asset.PublicAssetVerifier(pol, rules, fetch=tx)
    assets = assets_mod.Assets(tmp_path / "priv", "gpu16", pol, catalog=cat, enabled=True, delivery=delivery, verifier=verifier)

    r_model = assets.search("convnext")
    assert r_model["ok"] is True and r_model["source"] == "local" and r_model["matches"] == 1
    assert r_model["results"][0]["id"] == "model:juicefs:timm/convnext_small"
    assert r_model["results"][0]["repo"] == "timm/convnext_small.fb_in22k_ft_in1k"
    assert "asset_path" not in r_model["results"][0]

    r_repo = assets.search("fb_in22k_ft_in1k", kind="model")
    assert r_repo["matches"] == 1

    r_ds = assets.search("wellbore", kind="dataset")
    assert r_ds["matches"] == 1 and r_ds["results"][0]["kind"] == "dataset"

    r_miss = assets.search("nonexistent_backbone")
    assert r_miss["matches"] == 0 and r_miss.get("remote_search_available") is True
    assert tx.get_calls == [] and tx.download_calls == []


def test_remote_hf_search_models_datasets_and_license_precheck(tmp_path: Path):
    sha_ok = "1" * 40
    sha_nc = "2" * 40
    sha_ds = "3" * 40

    def _get(url, **kw):
        assert kw["timeout"] <= 12.0
        if "/api/models?" in url:
            assert "expand[]=safetensors" in url
            items = [
                {
                    "id": "timm/convnext_small.fb_in22k_ft_in1k",
                    "sha": sha_ok,
                    "private": False,
                    "gated": False,
                    "downloads": 75529,
                    "likes": 12,
                    "lastModified": "2025-01-21T21:14:44.000Z",
                    "cardData": {"license": "apache-2.0"},
                    "tags": ["license:apache-2.0"],
                    "safetensors": {"parameters": {"F32": 50_000_000}},
                },
                {
                    "id": "org/nc_model",
                    "sha": sha_nc,
                    "private": False,
                    "gated": False,
                    "downloads": 1000,
                    "likes": 2,
                    "lastModified": "2025-01-01T00:00:00.000Z",
                    "cardData": {"license": "cc-by-nc-4.0"},
                    "tags": ["license:cc-by-nc-4.0"],
                },
                {
                    "id": "org/gated_model",
                    "sha": sha_nc,
                    "private": False,
                    "gated": True,
                    "downloads": 500,
                    "likes": 1,
                    "cardData": {"license": "mit"},
                },
            ]
        elif "/api/datasets?" in url:
            assert "expand[]=safetensors" not in url
            items = [
                {
                    "id": "rajpurkar/squad",
                    "sha": sha_ds,
                    "private": False,
                    "gated": False,
                    "downloads": 174139,
                    "likes": 99,
                    "lastModified": "2024-03-04T13:54:37.000Z",
                    "cardData": {"license": "cc-by-4.0"},
                    "tags": ["license:cc-by-4.0"],
                }
            ]
        else:
            raise AssertionError(f"unexpected url: {url}")
        return {"url": url, "final_url": url, "status": 200, "body": json.dumps(items).encode("utf-8"), "truncated": False}

    tx = _FakeTransport(get_handler=_get)
    pol, rules = _make_policy(tmp_path / "cache", allow_remote_fetch=True)
    delivery = assets_mod.AssetDelivery(tmp_path / "run", tmp_path / "priv", rules, time.time() + 600)
    verifier = public_asset.PublicAssetVerifier(pol, rules, fetch=tx)
    assets = assets_mod.Assets(tmp_path / "priv", "gpu16", pol, catalog=tmp_path / "missing.json", enabled=True, delivery=delivery, verifier=verifier)

    rm = assets.search("convnext", remote="hf", kind="model", limit=50)
    assert rm["ok"] is True and rm["source"] == "hf" and rm["matches"] == 3
    assert "limit=10" in tx.get_calls[0]["url"]  # clamped to <= 10
    first, second, third = rm["results"]
    assert first["repo_id"] == "timm/convnext_small.fb_in22k_ft_in1k"
    assert first["source"] == "hf:timm/convnext_small.fb_in22k_ft_in1k"
    assert first["license"] == "apache-2.0" and first["license_allowed"] is True and first["blocked_reason"] is None
    assert first["downloads"] == 75529 and first["likes"] == 12 and first["last_modified"] == "2025-01-21T21:14:44.000Z"
    assert first["est_size_bytes"] == 200_000_000
    assert second["license_allowed"] is False and second["blocked_reason"] == "asset_license_denied"
    assert third["license_allowed"] is False and third["blocked_reason"] == "asset_private"

    rd = assets.search("squad", remote="hf", kind="dataset", limit=5)
    assert rd["ok"] is True and rd["kind"] == "dataset" and rd["matches"] == 1
    assert rd["results"][0]["source"] == "hf:datasets/rajpurkar/squad"
    assert rd["results"][0]["license_allowed"] is True


def test_offline_and_research_line_fail_closed_zero_network(tmp_path: Path):
    tx = _FakeTransport()  # raises AssertionError on any call
    pol_no_rem, rules_no_rem = _make_policy(tmp_path / "cache", allow_remote_fetch=False)
    deliv_no_rem = assets_mod.AssetDelivery(tmp_path / "run1", tmp_path / "priv1", rules_no_rem, time.time() + 600)
    ver_no_rem = public_asset.PublicAssetVerifier(pol_no_rem, rules_no_rem, fetch=tx)
    assets_no_rem = assets_mod.Assets(tmp_path / "priv1", "gpu16", pol_no_rem, catalog=tmp_path / "c.json", enabled=True, delivery=deliv_no_rem, verifier=ver_no_rem)

    with pytest.raises(PermissionError, match="remote_asset_search_disabled"):
        assets_no_rem.search("convnext", remote="hf")
    with pytest.raises(assets_mod.AssetDeferred, match="asset_not_local"):
        assets_no_rem.request("m1", source="hf:timm/foo")

    # Even with allow_remote_fetch=True, Host with live=False or is_research_line=True blocks with 0 network
    pol_ok, rules_ok = _make_policy(tmp_path / "cache2", allow_remote_fetch=True)
    deliv_ok = assets_mod.AssetDelivery(tmp_path / "run2", tmp_path / "priv2", rules_ok, time.time() + 600)
    ver_ok = public_asset.PublicAssetVerifier(pol_ok, rules_ok, fetch=tx)
    assets_ok = assets_mod.Assets(tmp_path / "priv2", "gpu16", pol_ok, catalog=tmp_path / "c.json", enabled=True, delivery=deliv_ok, verifier=ver_ok)
    dummy_evals = SimpleNamespace(rows=lambda: [], intake_margin=0.0)

    for live, is_res in ((False, False), (True, True)):
        hpriv = tmp_path / f"hpriv_{live}_{is_res}"
        hpriv.mkdir(parents=True, exist_ok=True)
        host = svc_mod.Host(tmp_path / "run2", hpriv, dummy_evals, None, assets_ok, time.time() + 600, 1, live=live, is_research_line=is_res)
        with pytest.raises(PermissionError, match="assets disabled"):
            host.dispatch("asset.search", {"query": "convnext", "remote": "hf"})
        with pytest.raises(PermissionError, match="assets disabled"):
            host.dispatch("asset.request", {"asset_id": "m1", "source": "hf:timm/foo"})

    assert tx.get_calls == [] and tx.download_calls == []


def test_hf_shorthand_repo_url_and_legacy_commit_pinning_plus_idempotent_replay(tmp_path: Path):
    sha = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
    w_bytes = b"safetensors-mock-payload"
    c_bytes = b'{"arch": "resnet10t"}'
    meta = {
        "id": "timm/resnet10t.c3_in1k",
        "sha": sha,
        "private": False,
        "gated": False,
        "cardData": {"license": "apache-2.0"},
        "tags": ["license:apache-2.0"],
        "lastModified": "2025-02-01T00:00:00Z",
        "siblings": [
            {"rfilename": ".gitattributes", "size": 10, "blobId": "0" * 40},
            {"rfilename": "config.json", "size": len(c_bytes), "blobId": _git_blob_sha1(c_bytes)},
            {"rfilename": "model.safetensors", "size": len(w_bytes), "lfs": {"size": len(w_bytes), "sha256": hashlib.sha256(w_bytes).hexdigest()}},
        ],
    }

    def _get(url, **kw):
        assert "?blobs=true" in url
        assert kw["timeout"] <= 12.0
        return {"url": url, "final_url": url, "status": 200, "body": json.dumps(meta).encode("utf-8"), "truncated": False}

    def _dl(url, consume, **kw):
        assert f"/resolve/{sha}/" in url
        data = w_bytes if url.endswith("model.safetensors") else c_bytes
        return consume(io.BytesIO(data))

    tx = _FakeTransport(get_handler=_get, download_handler=_dl)
    pol, rules = _make_policy(tmp_path / "cache", allow_remote_fetch=True)
    run_dir, priv_dir = tmp_path / "run", tmp_path / "priv"
    run_dir.mkdir()
    priv_dir.mkdir()
    delivery = assets_mod.AssetDelivery(run_dir, priv_dir, rules, time.time() + 600)
    verifier = public_asset.PublicAssetVerifier(pol, rules, fetch=tx)
    assets = assets_mod.Assets(priv_dir, "gpu16", pol, catalog=tmp_path / "missing.json", enabled=True, delivery=delivery, verifier=verifier)

    # 1. Shorthand hf:<org>/<repo> -> single ?blobs=true GET, pins 40-char sha, atomic live publish to /assets/<slot>
    res = assets.request("r10t", source="hf:timm/resnet10t.c3_in1k")
    assert res["ok"] is True and res["state"] == "ready"
    assert res["path"] == "/assets/r10t"
    assert res["version"] == sha
    assert res["source"] == f"https://huggingface.co/timm/resnet10t.c3_in1k/commit/{sha}"
    assert res["requested_source"] == "hf:timm/resnet10t.c3_in1k"
    assert len(tx.get_calls) == 1 and tx.get_calls[0]["url"] == "https://huggingface.co/api/models/timm/resnet10t.c3_in1k?blobs=true"
    assert len(tx.download_calls) == 2
    assert (delivery.visible / "r10t" / "model.safetensors").read_bytes() == w_bytes
    assert assets.mounts() == [(str(delivery.visible), "/assets")]
    assert delivery.for_staging()["verified_originals"]["r10t"] == str(delivery.visible / "r10t")

    # 2. Idempotent replay with shorthand AND with canonical commit URL -> 0 extra network calls
    r_again1 = assets.request("r10t", source="hf:timm/resnet10t.c3_in1k")
    r_again2 = assets.request("r10t", source=f"https://huggingface.co/timm/resnet10t.c3_in1k/commit/{sha}")
    assert r_again1["state"] == "ready" and r_again2["state"] == "ready"
    assert len(tx.get_calls) == 1 and len(tx.download_calls) == 2

    # 3. Conflicting source on same asset_id rejected
    with pytest.raises(PermissionError, match="asset_version_mismatch"):
        assets.request("r10t", source="hf:timm/other_model")

    # 4. Repo URL (no commit) reuses cache on disk4 -> 1 metadata GET, 0 re-downloads!
    res_repo = assets.request("r10t_repo", source="https://huggingface.co/timm/resnet10t.c3_in1k")
    assert res_repo["state"] == "ready" and res_repo["version"] == sha and res_repo["path"] == "/assets/r10t_repo"
    assert len(tx.get_calls) == 2 and len(tx.download_calls) == 2

    # 5. Legacy 40-char /tree/<sha> URL hits /revision/<sha>?blobs=true directly
    res_leg = assets.request("r10t_leg", source=f"https://huggingface.co/timm/resnet10t.c3_in1k/tree/{sha}")
    assert res_leg["state"] == "ready" and res_leg["version"] == sha
    assert tx.get_calls[2]["url"] == f"https://huggingface.co/api/models/timm/resnet10t.c3_in1k/revision/{sha}?blobs=true"


@pytest.mark.parametrize(
    "license_val,tags,expected_exc",
    [
        ("cc-by-nc-4.0", ["license:cc-by-nc-4.0"], PermissionError),
        ("cc-by-nd", ["license:cc-by-nd"], PermissionError),
        ("unknown", ["license:unknown"], assets_mod.AssetDeferred),
        (None, [], assets_mod.AssetDeferred),
        ("apache-2.0", ["license:apache-2.0", "license:cc-by-nc-4.0"], PermissionError),
    ],
)
def test_license_blocking_vs_allow(tmp_path: Path, license_val, tags, expected_exc):
    sha = "b" * 40
    meta = {
        "id": "org/test_mod",
        "sha": sha,
        "private": False,
        "gated": False,
        "cardData": {"license": license_val} if license_val is not None else {},
        "tags": tags,
        "siblings": [{"rfilename": "w.bin", "size": 3, "lfs": {"size": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}}],
    }
    tx = _FakeTransport(get_handler=lambda u, **kw: {"url": u, "final_url": u, "status": 200, "body": json.dumps(meta).encode(), "truncated": False})
    pol, rules = _make_policy(tmp_path / "cache", allow_remote_fetch=True)
    verifier = public_asset.PublicAssetVerifier(pol, rules, fetch=tx)
    with pytest.raises(expected_exc):
        verifier.plan_remote("m_bad", "model", source="hf:org/test_mod", kaggle_ref=None, deadline=time.time() + 60)

    # Permissive MIT & Apache-2.0 pass
    for ok_lic in ("apache-2.0", "mit"):
        meta_ok = {**meta, "cardData": {"license": ok_lic}, "tags": [f"license:{ok_lic}"]}
        tx_ok = _FakeTransport(get_handler=lambda u, m=meta_ok, **kw: {"url": u, "final_url": u, "status": 200, "body": json.dumps(m).encode(), "truncated": False})
        v_ok = public_asset.PublicAssetVerifier(pol, rules, fetch=tx_ok)
        plan = v_ok.plan_remote("m_ok", "model", source="hf:org/test_mod", kaggle_ref=None, deadline=time.time() + 60)
        assert plan["license"] == ok_lic and plan["version"] == sha


def test_proxy_guard_xethub_redirect_anonymous_and_private_ip_block(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret_token")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_super_secret_token_2")
    monkeypatch.setattr(proxy_guard, "gpu16_only", lambda: None)

    sent_requests: list[tuple[str, str, dict]] = []

    class _FakeResp:
        def __init__(self, status, body=b"", headers=None):
            self.status = status
            self._buf = io.BytesIO(body)
            self._headers = {k.lower(): v for k, v in (headers or {}).items()}

        def getheader(self, k, default=None):
            return self._headers.get(k.lower(), default)

        def read(self, n=-1):
            return self._buf.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def _make_conn_cls(hop_map):
        class _FakeConn:
            def __init__(self, host, port, timeout=None):
                self.tunnel_host = None

            def set_tunnel(self, host, port):
                self.tunnel_host = host

            def request(self, method, path, headers=None):
                sent_requests.append((self.tunnel_host, path, dict(headers or {})))
                self._resp = hop_map[self.tunnel_host]

            def getresponse(self):
                return self._resp

            def close(self):
                pass

        return _FakeConn

    pub_resolve = lambda host, port, type=None: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]
    hops = {
        "huggingface.co": _FakeResp(302, headers={"Location": "https://cas-bridge.xethub.hf.co/xet-bridge-us/blob123?sig=ok"}),
        "cas-bridge.xethub.hf.co": _FakeResp(200, body=b"model-weights"),
    }
    tx = proxy_guard.ProxyFetchTransport(
        allowed_domains=proxy_guard.HF_ALLOWED_DOMAINS,
        anonymous=True,
        https_connection=_make_conn_cls(hops),
        resolve=pub_resolve,
        denied=set(),
    )
    got = tx.download("https://huggingface.co/timm/foo/resolve/" + "c" * 40 + "/model.safetensors", lambda r: r.read())
    assert got == b"model-weights"
    assert [h for h, _, _ in sent_requests] == ["huggingface.co", "cas-bridge.xethub.hf.co"]
    for _, _, hdrs in sent_requests:
        lower = {k.lower(): v for k, v in hdrs.items()}
        assert "authorization" not in lower and "cookie" not in lower and "proxy-authorization" not in lower
        assert "hf_super_secret" not in json.dumps(hdrs)

    # Explicit auth header rejected in anonymous mode
    with pytest.raises(PermissionError, match="anonymous_fetch_forbids_auth_headers"):
        tx.get("https://huggingface.co/api/models/timm/foo", headers={"Authorization": "Bearer secret"})

    # Per-hop private/loopback IP on redirect target blocked!
    def _mixed_resolve(host, port, type=None):
        ip = "127.0.0.1" if "xethub" in host else "93.184.216.34"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]

    tx_priv = proxy_guard.ProxyFetchTransport(
        allowed_domains=proxy_guard.HF_ALLOWED_DOMAINS,
        anonymous=True,
        https_connection=_make_conn_cls(hops),
        resolve=_mixed_resolve,
        denied=set(),
    )
    with pytest.raises(PermissionError, match="disallowed IP"):
        tx_priv.download("https://huggingface.co/timm/foo/resolve/" + "c" * 40 + "/model.safetensors", lambda r: r.read())

    # Redirect to non-HF domain blocked!
    hops_evil = {"huggingface.co": _FakeResp(302, headers={"Location": "https://evil.example.com/weights.bin"})}
    tx_evil = proxy_guard.ProxyFetchTransport(
        allowed_domains=proxy_guard.HF_ALLOWED_DOMAINS,
        anonymous=True,
        https_connection=_make_conn_cls(hops_evil),
        resolve=pub_resolve,
        denied=set(),
    )
    with pytest.raises(PermissionError):
        tx_evil.download("https://huggingface.co/timm/foo/resolve/" + "c" * 40 + "/model.safetensors", lambda r: r.read())

    # Transient EAI_AGAIN retries once and succeeds; persistent EAI_AGAIN still fails closed
    calls = {"n": 0}
    def _flaky_resolve(host, port, type=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("54.254.163.78", port))]

    p_ok, _ = proxy_guard.validate_public_fetch_url(
        "https://us.aws.cdn.hf.co/blob", allowed_domains=proxy_guard.HF_ALLOWED_DOMAINS, resolve=_flaky_resolve, denied=set()
    )
    assert p_ok.hostname == "us.aws.cdn.hf.co" and calls["n"] == 2

    def _dead_resolve(host, port, type=None):
        raise socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")

    with pytest.raises(PermissionError, match="DNS verification failed"):
        proxy_guard.validate_public_fetch_url(
            "https://us.aws.cdn.hf.co/blob", allowed_domains=proxy_guard.HF_ALLOWED_DOMAINS, resolve=_dead_resolve, denied=set()
        )


def test_cli_to_host_socket_service_end_to_end(tmp_path: Path, monkeypatch, capsys):
    sha = "d" * 40
    payload = b"tiny-weights"
    meta = {
        "id": "timm/tiny",
        "sha": sha,
        "private": False,
        "gated": False,
        "cardData": {"license": "mit"},
        "tags": ["license:mit"],
        "siblings": [{"rfilename": "model.safetensors", "size": len(payload), "lfs": {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}}],
    }

    def _get(url, **kw):
        if "/api/models?" in url:
            body = json.dumps([{**meta, "downloads": 42, "likes": 3, "lastModified": "2025-03-01T00:00:00Z"}]).encode()
        else:
            body = json.dumps(meta).encode()
        return {"url": url, "final_url": url, "status": 200, "body": body, "truncated": False}

    tx = _FakeTransport(get_handler=_get, download_handler=lambda u, consume, **kw: consume(io.BytesIO(payload)))
    pol, rules = _make_policy(tmp_path / "cache", allow_remote_fetch=True)
    run_dir, priv_dir = tmp_path / "run", tmp_path / "priv"
    run_dir.mkdir()
    priv_dir.mkdir()
    delivery = assets_mod.AssetDelivery(run_dir, priv_dir, rules, time.time() + 600)
    verifier = public_asset.PublicAssetVerifier(pol, rules, fetch=tx)
    assets = assets_mod.Assets(priv_dir, "gpu16", pol, catalog=tmp_path / "none.json", enabled=True, delivery=delivery, verifier=verifier)
    host = svc_mod.Host(run_dir, priv_dir, SimpleNamespace(rows=lambda: [], intake_margin=0.0), None, assets, time.time() + 600, 1, live=True)

    sock_p = tmp_path / "host.sock"
    srv = svc_mod.HostSocket(sock_p, host)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    monkeypatch.setenv("RSI_HOST_SOCKET", str(sock_p))
    try:
        rc1 = cli_mod.main(["asset", "search", "tiny", "--remote", "hf", "--kind", "model", "--limit", "5"])
        assert rc1 == 0
        out1 = json.loads(capsys.readouterr().out)
        assert out1["ok"] is True and out1["source"] == "hf" and out1["results"][0]["source"] == "hf:timm/tiny"

        rc2 = cli_mod.main(["asset", "request", "tiny_m", "--source", "hf:timm/tiny", "--kind", "model"])
        assert rc2 == 0
        out2 = json.loads(capsys.readouterr().out)
        assert out2["ok"] is True and out2["state"] == "ready" and out2["path"] == "/assets/tiny_m"
        assert out2["version"] == sha
        assert host.action() == {}  # no container restart triggered!
        assert (delivery.visible / "tiny_m" / "model.safetensors").read_bytes() == payload
    finally:
        srv.shutdown()
        srv.server_close()

    # Prompt hint sync check
    prompt_remote = exec_mod.opening(has_assets=True, remote_assets=True)
    assert "--remote hf" in prompt_remote and "--source hf:<org>/<repo>" in prompt_remote
    prompt_local = exec_mod.opening(has_assets=True, remote_assets=False)
    assert "--remote hf" not in prompt_local and "rsi asset search" in prompt_local


# ---------------------------------------------------------------------------
# Item #479 Phase 1B Astra review regressions (P0-01, P1-01..06, P2-01..02)
# ---------------------------------------------------------------------------


def test_p0_01_build_launch_policy_preserves_assets_and_host_assembly(tmp_path: Path):
    from integrations.ouroboros_ops import run_policy
    from scripts import ouroboros_run

    ap_file = tmp_path / "asset_policy.json"
    ap_doc = {
        "denied": ["bad_mod"],
        "denied_licenses": ["gpl-3.0"],
        "approved": {},
        "automatic": {
            "enabled": True,
            "allow_remote_fetch": True,
            "remote_cache_dir": str(tmp_path / "cache"),
            "classes": {"model": {}, "dataset": {}},
        },
    }
    ap_file.write_text(json.dumps(ap_doc), encoding="utf-8")
    ap_file.chmod(0o600)

    _, args = ouroboros_run.parse_and_validate_args(
        ["--task", "kaggle", "--mode", "live", "--asset-policy", str(ap_file), "--no-default-skills", "--disable-search", "--disable-egress", "--disable-dr"]
    )
    ctrls = run_policy.resolve_launch_controls(args)
    assert ctrls["automatic_asset_rules"] is not None
    assert ctrls["assets"]["denied"] == ["bad_mod"]

    priv = tmp_path / "priv"
    priv.mkdir(mode=0o700)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    pol = run_policy.frozen_policy(args, priv, resume=False, resolved_vision=False, controls=ctrls)
    assert "assets" in pol and pol["assets"]["denied"] == ["bad_mod"]
    assert pol["asset_policy"]["automatic"] is True

    # Real assembly path matching ouroboros_run.py:153,173 and kaggle_runtime.py:135
    arules = public_asset.automatic_rules(pol["assets"])
    assert arules is not None and arules["allow_remote_fetch"] is True
    adel = assets_mod.AssetDelivery(run_dir, priv, arules, time.time() + 600)
    av = public_asset.PublicAssetVerifier(pol["assets"], arules)
    assets = assets_mod.Assets(priv, "gpu16", pol["assets"], enabled=True, delivery=adel, verifier=av)
    assert assets.policy["denied"] == ["bad_mod"]

    # Backwards-compatible resume against legacy LAUNCH_POLICY.json lacking "assets"
    legacy_lp = {k: v for k, v in pol.items() if k != "assets"}
    run_policy._compare_resume_launch_policy(legacy_lp, pol)


def test_p1_01_gpu_runner_run_mounts_assets_local_and_ssh(tmp_path: Path, monkeypatch):
    from integrations.ouroboros_core import gpu_runner as gr

    pol, rules = _make_policy(tmp_path / "cache", allow_remote_fetch=True)
    run_dir, priv_dir = tmp_path / "run", tmp_path / "priv"
    (run_dir / "work").mkdir(parents=True)
    priv_dir.mkdir(mode=0o700)
    delivery = assets_mod.AssetDelivery(run_dir, priv_dir, rules, time.time() + 600)
    assets = assets_mod.Assets(priv_dir, "gpu16", pol, catalog=tmp_path / "none.json", enabled=True, delivery=delivery, verifier=public_asset.PublicAssetVerifier(pol, rules, fetch=_FakeTransport()))

    captured: list[list[str]] = []

    class _FakeProc:
        def __init__(self, cmd, **kw):
            captured.append(list(cmd))

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr(gr.subprocess, "Popen", _FakeProc)
    monkeypatch.setattr(gr, "remove_container_fail_closed", lambda docker, cname: (True, None))

    for host_name in ("gpu16", "gpu52"):
        captured.clear()
        card = gr.RawGpuCard(host_name, 0, "GPU-1111", "A100", 81920, 0, 81920, 0, ())
        runner = gr.GpuJobRunner(
            run_dir,
            priv_dir,
            enabled=True,
            assets=assets,
            local_host="gpu16",
            probe_host_fn=lambda h, c=card: [c] if h == host_name else [],
        )
        sub = runner.submit({"command": "ls /assets", "hosts": [host_name], "timeout_sec": 30})
        assert sub["ok"] is True
        for _ in range(100):
            if runner.status(sub["job_id"])["state"] in ("completed", "failed"):
                break
            time.sleep(0.02)
        assert captured, f"Popen not called for {host_name}"
        joined = " ".join(captured[0])
        assert f"source={delivery.visible},target=/assets,readonly" in joined
        if host_name == "gpu52":
            assert captured[0][0] == "ssh"
        else:
            assert captured[0][0] == "docker"


def test_p1_02_local_catalog_hit_zero_network_when_remote_fetch_disabled(tmp_path: Path):
    pub_root = tmp_path / "public-root"
    mod_dir = pub_root / "qwen3-4b-base"
    mod_dir.mkdir(parents=True)
    (mod_dir / "config.json").write_text("{}", encoding="utf-8")

    cat = tmp_path / "ASSET_CATALOG.json"
    cat.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": "disk4-approved:model:qwen3-4b-base",
                        "name": "Qwen3-4B-Base",
                        "kind": "model",
                        "complete": True,
                        "asset_path": str(mod_dir),
                        "host": "gpu16",
                        "provenance": "https://huggingface.co/Qwen/Qwen3-4B-Base",
                    }
                ],
                "datasets": [],
            }
        ),
        encoding="utf-8",
    )
    tx = _FakeTransport()  # raises AssertionError on ANY network call
    pol, rules = _make_policy(tmp_path / "cache", allow_remote_fetch=False)
    run_dir, priv_dir = tmp_path / "run", tmp_path / "priv"
    run_dir.mkdir()
    priv_dir.mkdir(mode=0o700)
    delivery = assets_mod.AssetDelivery(run_dir, priv_dir, rules, time.time() + 600)
    verifier = public_asset.PublicAssetVerifier(pol, rules, roots=(pub_root,), fetch=tx)
    assets = assets_mod.Assets(priv_dir, "gpu16", pol, catalog=cat, enabled=True, delivery=delivery, verifier=verifier)

    with pytest.raises(assets_mod.AssetDeferred, match="asset_remote_verification_disabled"):
        assets.request("disk4-approved:model:qwen3-4b-base")
    assert tx.get_calls == [] and tx.download_calls == []


def test_p1_03_slot_collision_rejected_without_overwriting_existing_asset(tmp_path: Path):
    sha1_v, sha2_v = "1" * 40, "2" * 40
    b1, b2 = b"first-model-bytes", b"second-model-bytes"

    def _get(url, **kw):
        is_first = "timm/foo" in url
        data, sha, repo = (b1, sha1_v, "timm/foo") if is_first else (b2, sha2_v, "org/other")
        meta = {
            "id": repo,
            "sha": sha,
            "private": False,
            "gated": False,
            "cardData": {"license": "mit"},
            "tags": ["license:mit"],
            "siblings": [{"rfilename": "w.bin", "size": len(data), "lfs": {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}}],
        }
        return {"url": url, "final_url": url, "status": 200, "body": json.dumps(meta).encode(), "truncated": False}

    def _dl(url, consume, **kw):
        return consume(io.BytesIO(b1 if sha1_v in url else b2))

    tx = _FakeTransport(get_handler=_get, download_handler=_dl)
    pol, rules = _make_policy(tmp_path / "cache", allow_remote_fetch=True)
    run_dir, priv_dir = tmp_path / "run", tmp_path / "priv"
    run_dir.mkdir()
    priv_dir.mkdir(mode=0o700)
    delivery = assets_mod.AssetDelivery(run_dir, priv_dir, rules, time.time() + 600)
    verifier = public_asset.PublicAssetVerifier(pol, rules, fetch=tx)
    assets = assets_mod.Assets(priv_dir, "gpu16", pol, catalog=tmp_path / "none.json", enabled=True, delivery=delivery, verifier=verifier)

    r1 = assets.request("timm/foo", source="hf:timm/foo")
    assert r1["state"] == "ready" and r1["path"] == "/assets/timm_foo"

    # Different asset_id mapping to same slot 'timm_foo' must fail closed without touching /assets/timm_foo
    with pytest.raises(PermissionError, match="asset_slot_collision"):
        assets.request("timm_foo", source="hf:org/other")

    assert (delivery.visible / "timm_foo" / "w.bin").read_bytes() == b1
    r1_rep = assets.request("timm/foo", source="hf:timm/foo")
    assert r1_rep["state"] == "ready" and r1_rep["version"] == sha1_v


def test_p1_04_and_p1_05_for_staging_filters_local_only_and_uses_safe_slot_in_mid_delivery(tmp_path: Path):
    import sys

    kdel_root = str(Path(__file__).resolve().parents[1] / "integrations" / "kaggle_delivery")
    if kdel_root not in sys.path:
        sys.path.insert(0, kdel_root)
    from rsi_ml import mid_delivery

    pol, rules = _make_policy(tmp_path / "cache", allow_remote_fetch=True)
    run_dir, priv_dir = tmp_path / "run", tmp_path / "priv"
    run_dir.mkdir()
    priv_dir.mkdir(mode=0o700)
    delivery = assets_mod.AssetDelivery(run_dir, priv_dir, rules, time.time() + 600)

    comp_dir = delivery.visible / "timm_tiny"
    local_dir = delivery.visible / "big_local"
    native_dir = delivery.visible / "nat_mod"
    for d, payload in ((comp_dir, b"ok"), (local_dir, b"huge"), (native_dir, b"nat")):
        d.mkdir(parents=True)
        (d / "w.bin").write_bytes(payload)

    delivery.publish("timm/tiny", {"slot": "timm_tiny", "path": "/assets/timm_tiny"}, comp_dir, source="hf:timm/tiny", extra={"kaggle_route": "companion"})
    delivery.publish("big/local", {"slot": "big_local", "path": "/assets/big_local"}, local_dir, source="hf:big/local", extra={"kaggle_route": "local_only"})
    delivery.publish("nat/mod", {"slot": "nat_mod", "path": "/assets/nat_mod"}, native_dir, source="hf:nat/mod", extra={"kaggle_route": "round_native"})

    vo = delivery.for_staging()["verified_originals"]
    assert vo == {"timm_tiny": str(comp_dir)}
    assert "big/local" not in vo and "big_local" not in vo
    assert "nat/mod" not in vo and "nat_mod" not in vo

    # End-to-end compatibility with mid_delivery._stage_dataset_and_kernel
    bdir = tmp_path / "bundle"
    bdir.mkdir()
    (bdir / "main.py").write_text("print('hi')\n", encoding="utf-8")
    (bdir / "kernel-metadata.json").write_text(
        json.dumps({"id": "t/k", "title": "k", "code_file": "main.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_internet": False, "competition_sources": ["demo"]}),
        encoding="utf-8",
    )
    up, _, _, _ = mid_delivery._stage_dataset_and_kernel(
        {"key": "c1", "bundle_dir": str(bdir)},
        {"competition": "demo", "verified_originals": vo},
        tmp_path / "stage_out",
        "tester1",
    )
    assert up is not None and (up / "timm_tiny" / "w.bin").read_bytes() == b"ok"
    assert not (up / "big_local").exists()


def test_p1_06_visibility_callback_wiring_enables_native_route_and_falls_back_when_platform_off(tmp_path: Path):
    from scripts import ouroboros_run

    bind = SimpleNamespace(
        task=SimpleNamespace(
            competition="demo-comp",
            type="type_c",
            accounts=SimpleNamespace(selected_account="tester1", accounts={"tester1": "test"}),
        )
    )
    seen_calls: list[tuple] = []

    class _FakePlat:
        def call(self, op, row, *, timeout=120.0):
            seen_calls.append((op, row))
            return {"status": "ready", "visible": True}

    vis = ouroboros_run._build_asset_visibility(bind, {"platform": {}}, tmp_path, _FakePlat(), "zhitaoz")
    assert callable(vis)
    # Platform disabled and no platform config -> graceful None fallback
    assert ouroboros_run._build_asset_visibility(bind, {"platform": {}}, tmp_path, None, "zhitaoz") is None

    sha = "e" * 40
    payload = b"native-model"
    kref = "tester1/demo-mod/pyTorch/v1/1"
    pol, rules = _make_policy(tmp_path / "cache", allow_remote_fetch=True)
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "w.bin").write_bytes(payload)

    class _FakeKaggle:
        def asset_version(self, ref, *, timeout=30.0):
            return {"ref": ref, "license": "apache-2.0", "files": [{"name": "w.bin", "size": len(payload)}]}

    verifier = public_asset.PublicAssetVerifier(pol, rules, competition="demo-comp", account="tester1", visibility=vis, kaggle=_FakeKaggle(), fetch=_FakeTransport())
    plan = {"kind": "model", "version": sha, "license": "apache-2.0", "source": f"https://huggingface.co/org/m/commit/{sha}", "files": {"w.bin": {"size": len(payload), "digest": hashlib.sha256(payload).hexdigest()}}, "kaggle_ref": kref}
    route = verifier.check(staged, plan, deadline=time.time() + 60)
    assert route["kaggle_route"] == "round_native" and route["kaggle_ref"] == kref
    assert seen_calls and seen_calls[0][0] == "visibility" and seen_calls[0][1]["ref"] == kref


def test_p2_01_and_p2_02_catalog_provenance_and_host_403_non_retryable(tmp_path: Path):
    pub_root = tmp_path / "approved-root"
    mod_dir = pub_root / "qwen3-4b-base"
    mod_dir.mkdir(parents=True)
    cfg_bytes = b'{"model_type":"qwen3"}'
    (mod_dir / "config.json").write_bytes(cfg_bytes)

    cat = tmp_path / "ASSET_CATALOG.json"
    cat.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": "disk4-approved:model:qwen3-4b-base",
                        "name": "Qwen3-4B-Base",
                        "kind": "model",
                        "complete": True,
                        "asset_path": str(mod_dir),
                        "host": "gpu16",
                        "provenance": "https://huggingface.co/Qwen/Qwen3-4B-Base",
                    }
                ],
                "datasets": [],
            }
        ),
        encoding="utf-8",
    )

    sha = "f" * 40
    meta = {
        "id": "Qwen/Qwen3-4B-Base",
        "sha": sha,
        "private": False,
        "gated": False,
        "cardData": {"license": "apache-2.0"},
        "tags": ["license:apache-2.0"],
        "siblings": [{"rfilename": "config.json", "size": len(cfg_bytes), "blobId": _git_blob_sha1(cfg_bytes)}],
    }
    tx = _FakeTransport(get_handler=lambda u, **kw: {"url": u, "final_url": u, "status": 200, "body": json.dumps(meta).encode(), "truncated": False})
    pol, rules = _make_policy(tmp_path / "cache", allow_remote_fetch=True)
    run_dir, priv_dir = tmp_path / "run_p2", tmp_path / "priv_p2"
    run_dir.mkdir()
    priv_dir.mkdir(mode=0o700)
    delivery = assets_mod.AssetDelivery(run_dir, priv_dir, rules, time.time() + 600)
    verifier = public_asset.PublicAssetVerifier(pol, rules, roots=(pub_root,), fetch=tx)
    assets = assets_mod.Assets(priv_dir, "gpu16", pol, catalog=cat, enabled=True, delivery=delivery, verifier=verifier)

    # P2-01: search returns provenance and request uses catalog provenance without asset_source_missing
    sr = assets.search("Qwen3-4B-Base")
    assert sr["matches"] == 1 and sr["results"][0]["provenance"] == "https://huggingface.co/Qwen/Qwen3-4B-Base"
    req = assets.request("disk4-approved:model:qwen3-4b-base")
    assert req["ok"] is True and req["state"] == "ready" and req["version"] == sha

    # P2-02: Host._op_asset returns HTTP 403 retryable=False (NOT 502 retryable=True) when remote search is forbidden
    pol_off, rules_off = _make_policy(tmp_path / "cache_off", allow_remote_fetch=False)
    priv_off = tmp_path / "priv_off"
    priv_off.mkdir(mode=0o700)
    deliv_off = assets_mod.AssetDelivery(tmp_path / "run_off", priv_off, rules_off, time.time() + 600)
    assets_off = assets_mod.Assets(priv_off, "gpu16", pol_off, catalog=cat, enabled=True, delivery=deliv_off, verifier=public_asset.PublicAssetVerifier(pol_off, rules_off, fetch=_FakeTransport()))
    host = svc_mod.Host(tmp_path / "run_off", priv_off, SimpleNamespace(rows=lambda: [], intake_margin=0.0), None, assets_off, time.time() + 600, 1, live=True)

    res = host.dispatch("asset.search", {"query": "convnext", "remote": "hf"})
    assert res["ok"] is False and res["http_status"] == 403 and res["retryable"] is False
    assert res["error_code"] == "remote_asset_search_disabled"
    code, http_res = host.http_dispatch("POST", "/v1/asset/search", {"query": "convnext", "remote": "hf"})
    assert code == 403 and http_res["retryable"] is False

