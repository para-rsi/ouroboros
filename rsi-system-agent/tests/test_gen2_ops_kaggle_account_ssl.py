"""Unit tests for Kaggle SDK transient SSL identity misclassification & read-only retries."""

from __future__ import annotations

import json
from pathlib import Path
import ssl
import subprocess
import sys
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
RESEARCH_HOST = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host")
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_ops import kaggle_account
from integrations.gen2_ops.kaggle_account import KaggleProcess, _sdk
from integrations.gen2_ops.kaggle_bridge import PlatformRejected, PlatformUnavailable


def _install_fake_kaggle(monkeypatch, fake_api):
    if RESEARCH_HOST.is_dir():
        monkeypatch.syspath_prepend(str(RESEARCH_HOST / "src"))
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=fake_api))


def _make_kaggle_process(tmp_path, monkeypatch, reply_obj, *, returncode=0):
    token_file = tmp_path / "aodiwang.token"
    token_file.write_text("KGAT_dummy_test_token_12345\n", encoding="utf-8")
    token_file.chmod(0o600)
    accounts_file = tmp_path / "accounts.json"
    accounts_file.write_text(
        json.dumps({"accounts": {"aodiwang": {"token_file": str(token_file)}}}),
        encoding="utf-8",
    )
    accounts_file.chmod(0o600)

    def fake_runner(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd,
            returncode=returncode,
            stdout=json.dumps(reply_obj),
            stderr="",
        )

    monkeypatch.setattr(kaggle_account, "gpu16_only", lambda: None)
    return KaggleProcess(
        python=Path(sys.executable),
        research_host=RESEARCH_HOST,
        accounts_file=accounts_file,
        outbox=tmp_path / "outbox",
        runner=fake_runner,
    )


def test_sdk_empty_user_retries_authenticate_then_returns_unavailable_not_rejected(tmp_path, monkeypatch):
    sleeps = []
    auth_calls = 0
    monkeypatch.setattr(kaggle_account.time, "sleep", lambda s: sleeps.append(s))

    def fake_auth():
        nonlocal auth_calls
        auth_calls += 1
        if auth_calls == 1:
            raise ssl.SSLEOFError("EOF occurred in violation of protocol")
        # Attempt 2 simulates kaggle==2.2.4 swallowing SSL error leaving username empty

    fake_api = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: None,
        authenticate=fake_auth,
    )
    _install_fake_kaggle(monkeypatch, fake_api)

    res = _sdk("score", {"account": "aodiwang", "competition": "comp", "ref": "59438315"})
    assert res == {"unavailable": "kaggle_identity_probe_unavailable"}
    assert "rejection" not in res
    assert auth_calls == 2
    assert sleeps == [1.0, 3.0]

    # KaggleProcess._invoke maps {'unavailable': ...} to retryable PlatformUnavailable (NOT PlatformRejected)
    proc = _make_kaggle_process(tmp_path, monkeypatch, res, returncode=0)
    with pytest.raises(PlatformUnavailable, match="kaggle_identity_probe_unavailable"):
        proc.call("score", {"account": "aodiwang", "competition": "comp", "ref": "59438315"})


def test_sdk_empty_user_recovers_after_authenticate_retry(monkeypatch):
    sleeps = []
    state = {"user": "", "auth_calls": 0}
    monkeypatch.setattr(kaggle_account.time, "sleep", lambda s: sleeps.append(s))

    def fake_auth():
        state["auth_calls"] += 1
        if state["auth_calls"] == 1:
            raise ssl.SSLEOFError("transient handshake EOF")
        state["user"] = "aodiwang"

    sub = SimpleNamespace(
        ref=59438315,
        description="gen2-x",
        status="SubmissionStatus.COMPLETE",
        public_score="33.615",
    )
    fake_api = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: state["user"],
        authenticate=fake_auth,
        competition_submissions=lambda comp, page_token=None, page_size=50: [sub],
    )
    _install_fake_kaggle(monkeypatch, fake_api)

    res = _sdk("score", {"account": "aodiwang", "competition": "comp", "ref": "59438315"})
    assert res == {"ref": "59438315", "status": "scored", "public_score": 33.615}
    assert state["auth_calls"] == 2
    assert sleeps == [1.0, 3.0]


def test_sdk_real_wrong_username_still_raises_platform_rejected(tmp_path, monkeypatch):
    fake_api = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: "otheruser",
        authenticate=lambda: (_ for _ in ()).throw(AssertionError("should not retry when non-empty user returned")),
    )
    _install_fake_kaggle(monkeypatch, fake_api)

    res = _sdk("score", {"account": "aodiwang", "competition": "comp", "ref": "59438315"})
    assert res == {"rejection": "kaggle_account_identity_mismatch"}

    proc = _make_kaggle_process(tmp_path, monkeypatch, res, returncode=0)
    with pytest.raises(PlatformRejected, match="kaggle_account_identity_mismatch"):
        proc.call("score", {"account": "aodiwang", "competition": "comp", "ref": "59438315"})


def test_sdk_transient_ssl_retry_on_readonly_score_and_quota_and_no_retry_on_submit(monkeypatch):
    sleeps = []
    monkeypatch.setattr(kaggle_account.time, "sleep", lambda s: sleeps.append(s))

    # 1) score retries twice on SSLEOFError / ConnectionResetError and succeeds on attempt 3
    score_attempts = {"n": 0}
    sub = SimpleNamespace(
        ref=59438315,
        description="gen2-abc",
        status="SubmissionStatus.COMPLETE",
        public_score="33.777",
        is_selected_for_final_scoring=False,
    )

    def flaky_submissions(comp, page_token=None, page_size=50):
        score_attempts["n"] += 1
        if score_attempts["n"] == 1:
            raise ssl.SSLEOFError("EOF in SSL")
        if score_attempts["n"] == 2:
            raise ConnectionResetError("connection reset by peer")
        return [sub]

    fake_api = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: "aodiwang",
        competition_submissions=flaky_submissions,
    )
    _install_fake_kaggle(monkeypatch, fake_api)

    score_res = _sdk("score", {"account": "aodiwang", "competition": "comp", "ref": "59438315"})
    assert score_res == {"ref": "59438315", "status": "scored", "public_score": 33.777}
    assert score_attempts["n"] == 3
    assert sleeps == [1.0, 3.0]

    # 2) quota retries on TimeoutError and succeeds on attempt 2
    sleeps.clear()
    quota_attempts = {"n": 0}
    import rsi_ml.mid_quota as mid_quota_mod

    def flaky_quota(competition, *, api, settings):
        quota_attempts["n"] += 1
        if quota_attempts["n"] == 1:
            raise TimeoutError("proxy timed out")
        return {
            "competition": competition,
            "source": "live_kaggle_api",
            "status": "ready",
            "remaining_today": 4,
            "used_today": 1,
            "daily_limit": 5,
            "max_mid": 1,
            "is_kernels_only": False,
            "submissions_disabled": False,
        }

    monkeypatch.setattr(mid_quota_mod, "resolve_mid_quota", flaky_quota)
    quota_res = _sdk(
        "quota",
        {"account": "aodiwang", "competition": "comp", "reserve_final": 1, "type": "direct_zip"},
    )
    assert quota_res["status"] == "ready"
    assert quota_res["remaining_today"] == 4
    assert quota_attempts["n"] == 2
    assert sleeps == [1.0]

    # 3) Exhausted transient SSL errors on score return unavailable dict (retryable, not rejection)
    sleeps.clear()
    always_ssl_api = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: "aodiwang",
        competition_submissions=lambda *a, **kw: (_ for _ in ()).throw(ssl.SSLEOFError("persistent SSL EOF")),
    )
    _install_fake_kaggle(monkeypatch, always_ssl_api)
    exhausted = _sdk("score", {"account": "aodiwang", "competition": "comp", "ref": "59438315"})
    assert exhausted == {"unavailable": "kaggle_transport_unavailable:SSLEOFError"}
    assert sleeps == [1.0, 3.0]

    # 4) submit is NEVER auto-retried on transient SSL error
    sleeps.clear()
    submit_calls = {"n": 0}

    def fail_submit(**_kw):
        submit_calls["n"] += 1
        raise ssl.SSLEOFError("submit socket closed")

    submit_api = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: "aodiwang",
        competition_submit=fail_submit,
    )
    _install_fake_kaggle(monkeypatch, submit_api)
    with pytest.raises(ssl.SSLEOFError):
        _sdk(
            "submit",
            {
                "account": "aodiwang",
                "competition": "comp",
                "type": "direct_zip",
                "artifact_path": "/tmp/fake.zip",
                "message": "gen2-no-retry",
            },
        )
    assert submit_calls["n"] == 1
    assert sleeps == []
