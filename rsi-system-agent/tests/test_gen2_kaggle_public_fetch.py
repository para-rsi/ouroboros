"""Unit tests for Host-side read-only Kaggle public fetch (#1) and rsi-skills-2.0.1 (#4)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_ops.kaggle_public_fetch import (
    KagglePublicFetcher,
    extract_notebook_text,
    extract_script_text,
    format_competition_kernels_text,
    format_dataset_card_text,
    parse_kaggle_public_url,
    resolve_kaggle_read_token_file,
    strip_base64_images,
    validate_and_load_read_token,
)
from integrations.gen2_ops.proxy_guard import DOWNLOAD_PROXY, SearchTransportError
from integrations.gen2_ops.research_tools import WebFetch
from scripts import gen2_run


def _write_private_file(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(0o600)
    return path


def _make_fake_runner(result_payload: dict | None = None, *, rc: int = 0, stderr: str = "", capture: dict | None = None):
    def _runner(cmd, *, input=None, stdout=None, stderr=None, text=None, timeout=None, env=None, check=False):
        req = json.loads(input or "{}")
        if capture is not None:
            capture["cmd"] = list(cmd)
            capture["req"] = req
            capture["env"] = dict(env or {})
            capture["timeout"] = timeout
        if result_payload is not None:
            Path(req["result_file"]).write_text(json.dumps(result_payload), encoding="utf-8")
        return SimpleNamespace(returncode=rc, stdout="", stderr=stderr)

    return _runner


# ==============================================================================
# 1. URL parsing, whitelist validation & forbidden private path blocking
# ==============================================================================

def test_parse_kaggle_public_urls_valid_three_views():
    # View 1: public notebook (/code and /kernels, trailing slash, allowed sub-tabs)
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

    # View 2: competition public notebooks (/competitions/<c>/code and /c/<c>/code)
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

    # View 3: public dataset card
    t3 = parse_kaggle_public_url("https://www.kaggle.com/datasets/markbarney/vqcc-decoder-private-salt-odds/")
    assert t3 is not None
    assert t3.kind == "kaggle_dataset"
    assert t3.owner == "markbarney"
    assert t3.slug == "vqcc-decoder-private-salt-odds"

    # Unmatched public Kaggle page & non-Kaggle URL return None (handled by unauthenticated transport)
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
        "https://www.kaggle.com/code/alice/%2e%2e/account",
        "https://www.kaggle.com/code/alice/nb%2f..%2f..%2fsettings",
        "https://www.kaggle.com/submissions",
        "https://www.kaggle.com/account",
        "https://www.kaggle.com/settings",
        "https://www.kaggle.com/me",
        "https://www.kaggle.com/notifications",
        "https://www.kaggle.com/messages",
        "https://www.kaggle.com/api/v1/competitions/submissions/list/foo",
        "https://www.kaggle.com/competitions/my-comp/submissions",
        "https://www.kaggle.com/c/my-comp/submissions",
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


# ==============================================================================
# 2. Main account zhitaoz isolation & pool resolution
# ==============================================================================

def test_main_account_zhitaoz_is_strictly_rejected(tmp_path):
    zhitaoz_tok = _write_private_file(tmp_path / "zhitaoz.token", "KGAT_mainsecret123456")
    alias_main_tok = _write_private_file(tmp_path / "alias_main.token", "KGAT_aliasmain123456")
    test_tok = _write_private_file(tmp_path / "wangaodi.token", "KGAT_testpool99999999")
    kaggle_json = _write_private_file(tmp_path / ".kaggle" / "kaggle.json", '{"username":"zhitaoz","key":"abc"}')

    pool_path = _write_private_file(
        tmp_path / "pool.json",
        json.dumps({
            "accounts": [
                {"name": "zhitaoz", "owner": "zhitaoz", "role": "main", "token_file": str(zhitaoz_tok), "priority": 0, "enabled": True},
                {"name": "boss_alias", "owner": "boss", "role": "main", "token_file": str(alias_main_tok), "priority": 1, "enabled": True},
                {"name": "wangaodi", "owner": "aodiwang", "token_file": str(test_tok), "priority": 2, "enabled": True},
            ]
        }),
    )

    # Resolver skips zhitaoz and role=='main' and picks non-main enabled account
    resolved = resolve_kaggle_read_token_file(pool_path)
    assert resolved == test_tok

    # Explicit main account paths & aliases are refused fail-closed
    with pytest.raises(PermissionError, match="kaggle_main_account_forbidden"):
        validate_and_load_read_token(zhitaoz_tok, pool_path=pool_path)
    with pytest.raises(PermissionError, match="kaggle_main_account_forbidden"):
        validate_and_load_read_token(alias_main_tok, pool_path=pool_path)
    with pytest.raises(PermissionError, match="kaggle_main_account_forbidden"):
        validate_and_load_read_token(kaggle_json, pool_path=pool_path)

    # Non-main token succeeds
    assert validate_and_load_read_token(test_tok, pool_path=pool_path) == "KGAT_testpool99999999"

    # Insecure permissions (0644) and symlinks rejected
    loose_tok = tmp_path / "loose.token"
    loose_tok.write_text("KGAT_loosetoken123456", encoding="utf-8")
    loose_tok.chmod(0o644)
    with pytest.raises(PermissionError, match="insecure"):
        validate_and_load_read_token(loose_tok, pool_path=pool_path)

    sym_tok = tmp_path / "sym.token"
    sym_tok.symlink_to(test_tok)
    with pytest.raises(PermissionError, match="symlink"):
        validate_and_load_read_token(sym_tok, pool_path=pool_path)


# ==============================================================================
# 3. Fail-closed privacy gates (Notebook is_private & Dataset public check)
# ==============================================================================

def test_notebook_private_or_missing_is_private_fail_closed_in_real_worker(tmp_path):
    """Run the actual _KAGGLE_WORKER_SCRIPT with a stubbed `kaggle` module to prove fail-closed gates."""
    stub_pkg = tmp_path / "stub_site" / "kaggle"
    stub_pkg.mkdir(parents=True)
    (stub_pkg / "__init__.py").write_text(
        """
import json, os
from pathlib import Path

class _StubApi:
    CONFIG_NAME_USER = 'username'
    def authenticate(self): pass
    def get_config_value(self, key):
        return os.environ.get('STUB_USER', 'aodiwang')
    def kernels_pull(self, ref, path, metadata=False, quiet=True):
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        mode = os.environ.get('STUB_MODE', 'private_true')
        # Write a secret code file that MUST NEVER be returned when private
        (p / 'secret.py').write_text('PRIVATE_SECRET_DO_NOT_LEAK = 42\\n', encoding='utf-8')
        if mode == 'private_true':
            meta = {'id': ref, 'title': 'Secret NB', 'code_file': 'secret.py', 'is_private': True}
        elif mode == 'missing_flag':
            meta = {'id': ref, 'title': 'Missing Flag NB', 'code_file': 'secret.py'}
        elif mode == 'non_bool_false':
            meta = {'id': ref, 'title': 'String False NB', 'code_file': 'secret.py', 'is_private': 'false'}
        elif mode == 'public_ok':
            meta = {'id': ref, 'title': 'Public NB', 'code_file': 'secret.py', 'is_private': False, 'language': 'python'}
        else:
            return
        (p / 'kernel-metadata.json').write_text(json.dumps(meta), encoding='utf-8')

    def dataset_list_with_response(self, user=None, search=None, mine=False, page_size=50):
        mode = os.environ.get('STUB_DS_MODE', 'empty')
        class _DS:
            def __init__(self, ref, is_private):
                self.ref = ref
                self.is_private = is_private
                self.title = 'DS Title'
                self.subtitle = 'Sub'
                self.owner_name = user
                self.license_name = 'MIT'
                self.total_bytes = 100
                self.last_updated = '2026-12-08'
                self.current_version_number = 1
                self.download_count = 1
                self.vote_count = 0
                self.usability_rating = 1.0
        class _Resp:
            def __init__(self, datasets):
                self.datasets = datasets
        if mode == 'private_listed':
            return _Resp([_DS(f'{user}/{search}', True)])
        if mode == 'missing_flag':
            return _Resp([_DS(f'{user}/{search}', None)])
        if mode == 'wrong_ref':
            return _Resp([_DS(f'{user}/other-dataset', False)])
        if mode == 'public_ok':
            return _Resp([_DS(f'{user}/{search}', False)])
        return _Resp([])

    def dataset_list_files(self, ref, page_size=50):
        class _F:
            def __init__(self, name, total_bytes):
                self.name = name
                self.total_bytes = total_bytes
                self.creation_date = '2026-12-08'
        class _R:
            dataset_files = [_F('train.csv', 1234), _F('meta.json', 56)]
        return _R()

api = _StubApi()
""",
        encoding="utf-8",
    )

    tok = _write_private_file(tmp_path / "test_acc.token", "KGAT_fakeunitsecret99999")
    pool_path = _write_private_file(tmp_path / "pool.json", json.dumps({"accounts": []}))

    def _run_with_stub(stub_env_extra: dict):
        def _runner(cmd, *, input=None, stdout=None, stderr=None, text=None, timeout=None, env=None, check=False):
            merged = dict(env or {})
            merged["PYTHONPATH"] = str(tmp_path / "stub_site")
            merged.update(stub_env_extra)
            return subprocess.run(cmd, input=input, stdout=stdout, stderr=stderr, text=text, timeout=timeout, env=merged, check=check)
        return KagglePublicFetcher(
            token_file=tok,
            pool_path=pool_path,
            python_exe=sys.executable,
            runner=_runner,
        )

    # Notebook fail-closed cases: is_private=True, missing is_private, non-bool 'false', missing metadata
    for mode in ("private_true", "missing_flag", "non_bool_false", "missing_meta"):
        with pytest.raises(PermissionError, match="kaggle_private_resource_forbidden") as exc_info:
            _run_with_stub({"STUB_MODE": mode}).fetch("https://www.kaggle.com/code/aodiwang/secret-nb")
        assert "PRIVATE_SECRET_DO_NOT_LEAK" not in str(exc_info.value)
        assert "KGAT_fakeunitsecret99999" not in str(exc_info.value)

    # Subprocess main-account identity defense-in-depth (disguised filename, authenticated user == zhitaoz)
    with pytest.raises(PermissionError, match="kaggle_main_account_forbidden"):
        _run_with_stub({"STUB_MODE": "public_ok", "STUB_USER": "zhitaoz"}).fetch("https://www.kaggle.com/code/alice/pub-nb")

    # Notebook public_ok succeeds
    res_nb = _run_with_stub({"STUB_MODE": "public_ok"}).fetch("https://www.kaggle.com/code/alice/pub-nb")
    assert res_nb["ok"] is True
    assert res_nb["extracted_kind"] == "kaggle_notebook"
    assert "Public NB" in res_nb["text"]

    # Dataset fail-closed cases: empty list, private listed, missing flag, wrong ref
    for ds_mode in ("empty", "private_listed", "missing_flag", "wrong_ref"):
        with pytest.raises(PermissionError, match="kaggle_private_resource_forbidden"):
            _run_with_stub({"STUB_DS_MODE": ds_mode}).fetch("https://www.kaggle.com/datasets/aodiwang/private-ds")

    # Dataset public_ok returns metadata + file list
    res_ds = _run_with_stub({"STUB_DS_MODE": "public_ok"}).fetch("https://www.kaggle.com/datasets/alice/public-ds")
    assert res_ds["ok"] is True
    assert res_ds["extracted_kind"] == "kaggle_dataset"
    assert "train.csv" in res_ds["text"] and "1234 bytes" in res_ds["text"]


# ==============================================================================
# 4. Base64 stripping, token redaction, truncation, quota & audit log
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
                    f"Raw uri: data:image/webp;base64,{huge_b64}\n",
                ],
            },
            {
                "cell_type": "code",
                "source": [
                    "import numpy as np\n",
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

    # Host process os.environ untouched; token only passed via subprocess env, never in argv
    assert os.environ.get("KAGGLE_API_TOKEN") == before_env
    assert all(fake_token not in arg for arg in capture["cmd"])
    assert capture["env"]["KAGGLE_API_TOKEN"] == fake_token
    assert capture["env"]["HTTPS_PROXY"] == DOWNLOAD_PROXY

    assert res["ok"] is True
    assert res["extracted_kind"] == "kaggle_notebook"
    assert "Clean Quantum NB" in res["text"]
    assert "alice/ds1" in res["text"]
    assert "bob/k1" in res["text"]
    assert "[markdown]" in res["text"] and "[code]" in res["text"]
    assert "[base64 image omitted]" in res["text"]
    assert huge_b64[:64] not in res["text"]
    assert fake_token not in res["text"]
    assert "sk-1234567890abcdef123456" not in res["text"]
    assert "[REDACTED]" in res["text"]

    # Truncation check
    res_trunc = wf.fetch("https://www.kaggle.com/code/alice/clean-nb", max_chars=120)
    assert res_trunc["ok"] is True
    assert res_trunc["truncated"] is True
    assert res_trunc["chars"] == 120

    # Quota exhaustion on 3rd call
    res_quota = wf.fetch("https://www.kaggle.com/code/alice/clean-nb", max_chars=200)
    assert res_quota["ok"] is False and res_quota["http_status"] == 429

    # Audit log has 3 entries and zero token leakage
    audit_text = audit_log.read_text(encoding="utf-8")
    assert fake_token not in audit_text
    rows = [json.loads(ln) for ln in audit_text.splitlines()]
    assert len(rows) == 3
    assert rows[0]["extracted_kind"] == "kaggle_notebook" and rows[0]["status"] == 200
    assert rows[2]["status"] == 429


def test_error_messages_and_audit_log_never_leak_token(tmp_path):
    fake_token = "KGAT_leakcheck9876543210"
    tok_file = _write_private_file(tmp_path / "tester.token", fake_token)
    pool_path = _write_private_file(tmp_path / "pool.json", json.dumps({"accounts": []}))

    # Case A: subprocess returns structured error containing token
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

    # Case B: subprocess crashes without writing result_file, leaking token in stderr
    runner_crash = _make_fake_runner(None, rc=1, stderr=f"fatal error: bearer {fake_token}")
    wf2 = WebFetch(
        audit_log=audit_log,
        kaggle_fetcher=KagglePublicFetcher(token_file=tok_file, pool_path=pool_path, runner=runner_crash),
    )
    with pytest.raises(SearchTransportError) as exc_info2:
        wf2.fetch("https://www.kaggle.com/code/alice/nb")
    assert fake_token not in str(exc_info2.value)
    assert fake_token not in audit_log.read_text(encoding="utf-8")


def test_webfetch_without_kaggle_token_falls_back_cleanly_for_public_and_still_blocks_private(tmp_path):
    called = []

    class _StubTransport:
        def get(self, url, **kwargs):
            called.append(url)
            body = b"<html><body><p>Public fallback page</p></body></html>"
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

    audit_log = tmp_path / "fallback-audit.jsonl"
    wf = WebFetch(transport=_StubTransport(), audit_log=audit_log)

    # Without token configured, public notebook URL falls back to ProxyFetchTransport without crashing
    res = wf.fetch("https://www.kaggle.com/code/alice/demo")
    assert res["ok"] is True and "Public fallback page" in res["text"]
    assert called == ["https://www.kaggle.com/code/alice/demo"]

    # Forbidden private Kaggle paths are STILL blocked with 403 even without token
    with pytest.raises(PermissionError, match="kaggle_private_path_forbidden"):
        wf.fetch("https://www.kaggle.com/submissions")
    assert len(called) == 1


# ==============================================================================
# 5. rsi-skills-2.0.1 default resolution, 2.0.0/1.0.0 rollback & offline hiding
# ==============================================================================

def test_rsi_skills_201_default_rollback_and_offline_hiding():
    assert gen2_run.DEFAULT_SKILLS_2_0_ROOT.name == "rsi-skills-2.0.1"
    if not gen2_run.DEFAULT_SKILLS_2_0_DIR.is_dir():
        pytest.skip("rsi-skills-2.0.1 not present on host")

    # Default resolves to rsi-skills-2.0.1 and includes updated sentence in rsi-public-research
    v201_live = gen2_run.resolve_skill_paths([], include_public_research=True)
    assert [p.name for p in v201_live] == ["rsi-breakthrough", "rsi-public-research", "rsi-verify-deliver"]
    assert all("rsi-skills-2.0.1" in p.parts for p in v201_live)
    assert gen2_run.is_using_skills_v2(v201_live) is True

    pub_skill_md = (gen2_run.DEFAULT_SKILLS_2_0_DIR / "rsi-public-research" / "SKILL.md").read_text(encoding="utf-8")
    assert "许可未明的外部代码与产物不直接搬入提交包，但可阅读其公开思路后自行独立实现并复验。" in pub_skill_md
    assert "许可未明的材料不引入。" not in pub_skill_md

    # Offline / rsi-research automatically hides rsi-public-research
    v201_offline = gen2_run.resolve_skill_paths([], include_public_research=False)
    assert [p.name for p in v201_offline] == ["rsi-breakthrough", "rsi-verify-deliver"]
    assert gen2_run.is_using_skills_v2(v201_offline) is True

    # Rollback to rsi-skills-2.0.0 still recognized as v2
    v200_dir = gen2_run.DISK4 / "runtimes/rsi-skills-2.0.0/skills"
    if v200_dir.is_dir():
        v200 = gen2_run.resolve_skill_paths([], default_skills_dir=v200_dir)
        assert [p.name for p in v200] == ["rsi-breakthrough", "rsi-public-research", "rsi-verify-deliver"]
        assert all("rsi-skills-2.0.0" in p.parts for p in v200)
        assert gen2_run.is_using_skills_v2(v200) is True

    # Rollback to rsi-skills-1.0.0 still works
    if gen2_run.DEFAULT_SKILLS_1_0_DIR.is_dir():
        v100 = gen2_run.resolve_skill_paths([], default_skills_dir=gen2_run.DEFAULT_SKILLS_1_0_DIR)
        assert len(v100) == 7
        assert gen2_run.is_using_skills_v2(v100) is False
