"""Offline tests for idempotent push_kernel / create_dataset retry & shell-vs-transient probing."""

from __future__ import annotations

import json
from pathlib import Path
import ssl
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
RESEARCH_HOST = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host")
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_ops import kaggle_account
from integrations.gen2_ops._host import read_object, write_object
from integrations.gen2_ops.kaggle_account import KaggleProcess, _sdk
from integrations.gen2_ops.kaggle_bridge import (
    CREATE_DATASET_RETRY_BASE_SEC,
    KaggleBridge,
    MAX_CREATE_DATASET_ATTEMPTS,
    MAX_PUSH_KERNEL_ATTEMPTS,
    PUSH_KERNEL_RETRY_BASE_SEC,
    PlatformUnavailable,
)
from integrations.gen2_thin.platform import detect_revocation_signal
from test_gen2_thin_ops import FIXTURE_HOST, MockKaggle, fixture_task, setup_delivery


class _FakeHTTPError(Exception):
    def __init__(self, status_code: int, message: str = "http error"):
        super().__init__(f"{status_code} {message}")
        self.response = SimpleNamespace(status_code=status_code)


def _setup_type_c_bridge(tmp_path, monkeypatch, platform, *, now=None):
    monkeypatch.setattr("integrations.gen2_ops.control_plane.current_host", lambda: "gpu16")
    binding = fixture_task(tmp_path, kind="type_c")
    run, identity = setup_delivery(tmp_path, binding)
    real_stage = KaggleProcess(
        FIXTURE_HOST / ".venv/bin/python",
        FIXTURE_HOST,
        tmp_path / "unused",
        outbox=run / "kaggle-outbox",
    )
    platform.real_stage = real_stage
    clock = [time.time() if now is None else float(now)]
    bridge = KaggleBridge(run, binding, platform, clock=lambda: clock[0])
    queued = bridge.enqueue("candidate", "mid", identity)
    return bridge, run, queued, clock


def test_push_kernel_timeout_empty_shell_retries_with_backoff_then_succeeds(tmp_path, monkeypatch):
    class ShellThenSuccessPlatform(MockKaggle):
        def __init__(self):
            super().__init__()
            self.push_calls = 0
            self.remote_version = 0
            self.remote_ready = False

        def call(self, operation, row):
            self.calls.append((operation, row.get("id")))
            if operation == "push_kernel":
                self.push_calls += 1
                if self.push_calls == 1:
                    raise PlatformUnavailable("kaggle_subprocess_timeout:push_kernel")
                self.remote_version = 1
                return {"version": 1}
            if operation == "kernel_status":
                if self.remote_version == 0:
                    return {
                        "status": "unversioned",
                        "version": 0,
                        "exists": True,
                        "reason": "kernel_draft_no_version",
                    }
                return {
                    "version": self.remote_version,
                    "status": "ready" if self.remote_ready else "pending",
                    "filename": "submission.csv",
                }
            if operation == "submit":
                assert (row["kernel_version"], row["filename"]) == (1, "submission.csv")
                self.sent[row["message"]] = "ref-v1-ok"
                return {"ref": "ref-v1-ok"}
            if operation == "score":
                return {"ref": "ref-v1-ok", "status": "scored", "public_score": 0.42}
            return super().call(operation, row)

    platform = ShellThenSuccessPlatform()
    bridge, _run, _queued, clock = _setup_type_c_bridge(tmp_path, monkeypatch, platform)

    bridge.tick()  # queued -> dataset_wait
    bridge.tick()  # dataset_wait -> kernel_wait
    assert bridge.submission_status()["items"][0]["phase"] == "kernel_wait"

    # Tick 3: initial push_kernel times out -> attempts=1, backoff set
    t_fail = clock[0]
    bridge.tick()
    item = bridge.submission_status()["items"][0]
    assert item["phase"] == "kernel_wait"
    assert item["push_kernel_attempts"] == 1
    assert "kaggle_subprocess_timeout:push_kernel" in item["last_push_error"]
    assert item["push_kernel_next_retry_at"] == pytest.approx(t_fail + PUSH_KERNEL_RETRY_BASE_SEC)
    assert "kernel_version" not in item
    assert platform.push_calls == 1

    # Tick 4 (before backoff elapses): probes kernel_status (unversioned), does NOT re-push yet
    clock[0] += PUSH_KERNEL_RETRY_BASE_SEC - 1.0
    bridge.tick()
    assert platform.push_calls == 1
    item = bridge.submission_status()["items"][0]
    assert item["phase"] == "kernel_wait"
    assert item["push_kernel_attempts"] == 1
    assert "last_poll_error" not in item  # probe itself succeeded

    # Tick 5 (backoff elapsed): probes kernel_status -> still unversioned -> retries push_kernel -> v1!
    clock[0] += 2.0
    bridge.tick()
    assert platform.push_calls == 2
    item = bridge.submission_status()["items"][0]
    assert item["phase"] == "kernel_wait"
    assert item["kernel_version"] == 1
    assert item["push_kernel_attempts"] == 2
    assert "last_push_error" not in item
    assert "push_kernel_next_retry_at" not in item

    # Normal kernel_wait -> submit -> score_wait -> scored flow
    platform.remote_ready = True
    bridge.tick()
    assert bridge.submission_status()["items"][0]["phase"] == "submit"
    bridge.tick()
    assert bridge.submission_status()["items"][0]["phase"] == "score_wait"
    bridge.tick()
    final_item = bridge.submission_status()["items"][0]
    assert final_item["phase"] == "scored"
    assert final_item["kernel_version"] == 1
    assert final_item["ref"] == "ref-v1-ok"
    assert platform.push_calls == 2


def test_push_kernel_timeout_but_remote_already_has_v1_adopts_without_double_push(tmp_path, monkeypatch):
    class RemoteAlreadyHasV1Platform(MockKaggle):
        def __init__(self):
            super().__init__()
            self.push_calls = 0

        def call(self, operation, row):
            self.calls.append((operation, row.get("id")))
            if operation == "push_kernel":
                self.push_calls += 1
                # Client timed out, but Kaggle actually created version 1!
                raise PlatformUnavailable("kaggle_subprocess_timeout:push_kernel")
            if operation == "kernel_status":
                return {"version": 1, "status": "pending", "filename": "submission.csv"}
            return super().call(operation, row)

    platform = RemoteAlreadyHasV1Platform()
    bridge, _run, _queued, clock = _setup_type_c_bridge(tmp_path, monkeypatch, platform)

    bridge.tick()  # queued -> dataset_wait
    bridge.tick()  # dataset_wait -> kernel_wait
    bridge.tick()  # push_kernel #1 times out
    assert platform.push_calls == 1
    assert "kernel_version" not in bridge.submission_status()["items"][0]

    # Even if backoff already elapsed, kernel_status MUST be probed first and bind v1 with ZERO duplicate push!
    clock[0] += PUSH_KERNEL_RETRY_BASE_SEC + 100.0
    bridge.tick()
    item = bridge.submission_status()["items"][0]
    assert item["phase"] == "kernel_wait"
    assert item["kernel_version"] == 1
    assert item["push_kernel_attempts"] == 1
    assert "last_push_error" not in item
    assert "push_kernel_next_retry_at" not in item
    assert "last_poll_error" not in item
    assert platform.push_calls == 1  # Strictly NO second push!


def test_push_kernel_final_attempt_timeout_still_adopts_remote_v1_instead_of_failing(tmp_path, monkeypatch):
    class ThirdAttemptSecretlySucceeded(MockKaggle):
        def __init__(self):
            super().__init__()
            self.push_calls = 0

        def call(self, operation, row):
            self.calls.append((operation, row.get("id")))
            if operation == "push_kernel":
                self.push_calls += 1
                raise PlatformUnavailable(f"kaggle_subprocess_timeout:attempt_{self.push_calls}")
            if operation == "kernel_status":
                if self.push_calls < MAX_PUSH_KERNEL_ATTEMPTS:
                    return {"status": "unversioned", "version": 0, "exists": True, "reason": "kernel_draft_no_version"}
                return {"version": 1, "status": "pending", "filename": "submission.csv"}
            return super().call(operation, row)

    platform = ThirdAttemptSecretlySucceeded()
    bridge, _run, _queued, clock = _setup_type_c_bridge(tmp_path, monkeypatch, platform)
    bridge.tick()  # queued -> dataset_wait
    bridge.tick()  # dataset_wait -> kernel_wait
    bridge.tick()  # attempt 1 timeout
    clock[0] += PUSH_KERNEL_RETRY_BASE_SEC
    bridge.tick()  # attempt 2 timeout
    clock[0] += PUSH_KERNEL_RETRY_BASE_SEC * 2
    bridge.tick()  # attempt 3 timeout (remote secretly created v1!)
    assert platform.push_calls == MAX_PUSH_KERNEL_ATTEMPTS
    clock[0] += 15.0
    bridge.tick()  # confirmation probe discovers v1 -> binds & stays kernel_wait (NOT failed!)
    item = bridge.submission_status()["items"][0]
    assert item["phase"] == "kernel_wait"
    assert item["kernel_version"] == 1
    assert item["push_kernel_attempts"] == MAX_PUSH_KERNEL_ATTEMPTS
    assert "failure" not in item
    assert platform.push_calls == MAX_PUSH_KERNEL_ATTEMPTS


def test_push_kernel_exhausted_after_max_attempts_transitions_to_clear_failed_terminal(tmp_path, monkeypatch):
    class AlwaysEmptyShellPlatform(MockKaggle):
        def __init__(self):
            super().__init__()
            self.push_calls = 0

        def call(self, operation, row):
            self.calls.append((operation, row.get("id")))
            if operation == "push_kernel":
                self.push_calls += 1
                if self.push_calls == 2:
                    # Also cover push_kernel returning version=0 without raising
                    return {"version": 0}
                raise PlatformUnavailable(f"kaggle_push_kernel_error:backend_err_{self.push_calls}")
            if operation == "kernel_status":
                return {
                    "status": "unversioned",
                    "version": 0,
                    "exists": True,
                    "reason": "kernel_draft_no_version",
                }
            return super().call(operation, row)

    platform = AlwaysEmptyShellPlatform()
    bridge, _run, _queued, clock = _setup_type_c_bridge(tmp_path, monkeypatch, platform)

    bridge.tick()  # queued -> dataset_wait
    bridge.tick()  # dataset_wait -> kernel_wait

    # Attempt 1 fails -> backoff = 30s
    t1 = clock[0]
    bridge.tick()
    item = bridge.submission_status()["items"][0]
    assert item["phase"] == "kernel_wait"
    assert item["push_kernel_attempts"] == 1
    assert item["push_kernel_next_retry_at"] == pytest.approx(t1 + PUSH_KERNEL_RETRY_BASE_SEC)

    # Attempt 2 returns version=0 -> backoff = 60s
    clock[0] += PUSH_KERNEL_RETRY_BASE_SEC
    t2 = clock[0]
    bridge.tick()
    item = bridge.submission_status()["items"][0]
    assert item["phase"] == "kernel_wait"
    assert item["push_kernel_attempts"] == 2
    assert item["last_push_error"] == "push_kernel_returned_no_version"
    assert item["push_kernel_next_retry_at"] == pytest.approx(t2 + PUSH_KERNEL_RETRY_BASE_SEC * 2)

    # Halfway through 60s backoff -> must NOT push attempt 3 yet
    clock[0] += PUSH_KERNEL_RETRY_BASE_SEC
    bridge.tick()
    assert platform.push_calls == 2

    # Attempt 3 fails -> attempts == 3, confirmation grace set
    clock[0] += PUSH_KERNEL_RETRY_BASE_SEC
    bridge.tick()
    assert platform.push_calls == MAX_PUSH_KERNEL_ATTEMPTS
    item = bridge.submission_status()["items"][0]
    assert item["phase"] == "kernel_wait"
    assert item["push_kernel_attempts"] == MAX_PUSH_KERNEL_ATTEMPTS
    assert item["push_kernel_next_retry_at"] == pytest.approx(clock[0] + PUSH_KERNEL_RETRY_BASE_SEC)

    # Final confirmation probe sees confirmed unversioned shell -> transitions cleanly to terminal failed!
    clock[0] += 15.0
    bridge.tick()
    item = bridge.submission_status()["items"][0]
    assert item["phase"] == "failed"
    assert item["failure"] == "kernel_push_exhausted_no_version"
    assert "attempts=3" in item["failure_detail"]
    assert "kernel_draft_no_version" in item["failure_detail"]
    assert "backend_err_3" in item["failure_detail"]
    assert detect_revocation_signal(item["failure"]) is None
    assert platform.push_calls == MAX_PUSH_KERNEL_ATTEMPTS  # Never exceeds cap

    # Subsequent ticks are no-ops on terminal failed item
    bridge.tick()
    assert platform.push_calls == MAX_PUSH_KERNEL_ATTEMPTS


def test_transient_poll_error_never_triggers_blind_push_retry(tmp_path, monkeypatch):
    class TransientProbePlatform(MockKaggle):
        def __init__(self):
            super().__init__()
            self.push_calls = 0
            self.probe_mode = "transient"

        def call(self, operation, row):
            self.calls.append((operation, row.get("id")))
            if operation == "push_kernel":
                self.push_calls += 1
                if self.push_calls == 1:
                    raise PlatformUnavailable("kaggle_subprocess_timeout:push_kernel")
                return {"version": 1}
            if operation == "kernel_status":
                if self.probe_mode == "transient":
                    raise PlatformUnavailable("kaggle_transport_unavailable:SSLEOFError")
                if self.probe_mode == "absent":
                    return {"status": "absent", "version": 0, "exists": False, "reason": "kernel_not_found"}
                return {"version": 1, "status": "pending", "filename": "submission.csv"}
            return super().call(operation, row)

    platform = TransientProbePlatform()
    bridge, _run, _queued, clock = _setup_type_c_bridge(tmp_path, monkeypatch, platform)

    bridge.tick()  # queued -> dataset_wait
    bridge.tick()  # dataset_wait -> kernel_wait
    bridge.tick()  # push_kernel #1 times out
    assert platform.push_calls == 1

    # Even well past backoff, transient proxy/network errors during kernel_status MUST NOT trigger a re-push!
    for _ in range(3):
        clock[0] += 120.0
        bridge.tick()
        item = bridge.submission_status()["items"][0]
        assert item["phase"] == "kernel_wait"
        assert item["last_poll_error"] == "platform_or_storage_unavailable"
        assert "SSLEOFError" in item["last_poll_error_detail"]
        assert platform.push_calls == 1

    # Once proxy recovers and kernel_status definitively confirms absent, retry #2 succeeds!
    platform.probe_mode = "absent"
    bridge.tick()
    item = bridge.submission_status()["items"][0]
    assert platform.push_calls == 2
    assert item["kernel_version"] == 1
    assert item["push_kernel_attempts"] == 2
    assert "last_poll_error" not in item


def test_legacy_outbox_json_without_retry_fields_rescues_stuck_shell(tmp_path, monkeypatch):
    class RescueLegacyPlatform(MockKaggle):
        def __init__(self):
            super().__init__()
            self.push_calls = 0

        def call(self, operation, row):
            self.calls.append((operation, row.get("id")))
            if operation == "kernel_status":
                if self.push_calls == 0:
                    return {
                        "status": "unversioned",
                        "version": 0,
                        "exists": True,
                        "reason": "kernel_draft_no_version",
                    }
                return {"version": 1, "status": "pending", "filename": "submission.csv"}
            if operation == "push_kernel":
                self.push_calls += 1
                return {"version": 1}
            return super().call(operation, row)

    platform = RescueLegacyPlatform()
    bridge, run, queued, clock = _setup_type_c_bridge(tmp_path, monkeypatch, platform)

    bridge.tick()  # queued -> dataset_wait
    bridge.tick()  # dataset_wait -> kernel_wait

    # Overwrite persisted outbox row to mimic pre-fix incident receipt (e.g. 8eb228e68a9175cffdbe21b28e932e45.json):
    # push_kernel_attempted is set, but kernel_version / push_kernel_attempts / next_retry_at are all absent.
    item_path = run / "kaggle-outbox/items" / f"{queued['id']}.json"
    legacy_row = read_object(item_path, "legacy item")
    legacy_row["phase"] = "kernel_wait"
    legacy_row["push_kernel_attempted"] = clock[0] - 600.0
    legacy_row["last_poll_error"] = "platform_or_storage_unavailable"
    legacy_row["last_poll_error_detail"] = "PlatformUnavailable: kaggle_subprocess_unavailable"
    for key in ("kernel_version", "push_kernel_attempts", "last_push_error", "push_kernel_next_retry_at"):
        legacy_row.pop(key, None)
    write_object(item_path, legacy_row)

    # Reload bridge and tick -> probes unversioned shell, sees legacy attempts=1, retries as attempt 2 and binds v1!
    reloaded = KaggleBridge(run, bridge.binding, platform, clock=lambda: clock[0])
    reloaded.tick()
    item = reloaded.submission_status()["items"][0]
    assert platform.push_calls == 1
    assert item["phase"] == "kernel_wait"
    assert item["kernel_version"] == 1
    assert item["push_kernel_attempts"] == 2
    assert "last_poll_error" not in item


def test_sdk_kernel_status_distinguishes_404_403_draft_shell_absent_v1_and_transient(monkeypatch):
    if RESEARCH_HOST.is_dir():
        monkeypatch.syspath_prepend(str(RESEARCH_HOST / "src"))
    sleeps = []
    monkeypatch.setattr(kaggle_account.time, "sleep", sleeps.append)

    import rsi_ml.mid_publisher as mid_pub

    base_row = {
        "account": "lilac1996",
        "competition": "name-that-llm",
        "kernel_ref": "lilac1996/gen2-8eb228e68a917-8092b908-mid-infer",
        "filename": "submission.parquet",
    }

    # 1) GetKernel returns 404/403 + ListKernels confirms ver=0 draft shell -> status='unversioned'
    for code in (404, 403):
        monkeypatch.setattr(
            mid_pub,
            "_fetch_owner_kernel_metadata",
            lambda api, ref, c=code: (_ for _ in ()).throw(_FakeHTTPError(c, "not found or draft")),
        )
        fake_api = SimpleNamespace(
            CONFIG_NAME_USER="username",
            get_config_value=lambda _k: "lilac1996",
            kernels_list=lambda **kw: [
                SimpleNamespace(ref="lilac1996/gen2-8eb228e68a917-8092b908-mid-infer", currentVersionNumber=None)
            ],
        )
        monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=fake_api))
        res = _sdk("kernel_status", base_row)
        assert res == {
            "status": "unversioned",
            "version": 0,
            "exists": True,
            "reason": "kernel_draft_no_version",
        }

    # 2) GetKernel returns 404 + ListKernels returns [] -> status='absent'
    monkeypatch.setattr(
        mid_pub,
        "_fetch_owner_kernel_metadata",
        lambda api, ref: (_ for _ in ()).throw(_FakeHTTPError(404, "not found")),
    )
    fake_api_absent = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: "lilac1996",
        kernels_list=lambda **kw: [],
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=fake_api_absent))
    assert _sdk("kernel_status", base_row) == {
        "status": "absent",
        "version": 0,
        "exists": False,
        "reason": "kernel_not_found",
    }

    # 3) GetKernel returns 404/403 transiently, BUT ListKernels shows currentVersionNumber=1 -> adopts v1!
    fake_api_v1 = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: "lilac1996",
        kernels_list=lambda **kw: [
            SimpleNamespace(ref="lilac1996/gen2-8eb228e68a917-8092b908-mid-infer", current_version_number=1)
        ],
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=fake_api_v1))
    assert _sdk("kernel_status", base_row) == {"status": "pending", "version": 1}

    # 4) Transient proxy SSLEOFError / HTTP 503 on GetKernel -> returns unavailable (NOT absent/unversioned!)
    for exc in (ssl.SSLEOFError("proxy EOF"), _FakeHTTPError(503, "service unavailable")):
        sleeps.clear()
        monkeypatch.setattr(
            mid_pub,
            "_fetch_owner_kernel_metadata",
            lambda api, ref, e=exc: (_ for _ in ()).throw(e),
        )
        fake_api_net = SimpleNamespace(
            CONFIG_NAME_USER="username",
            get_config_value=lambda _k: "lilac1996",
            kernels_list=lambda **kw: (_ for _ in ()).throw(AssertionError("should not probe list on transport error")),
        )
        monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=fake_api_net))
        res = _sdk("kernel_status", base_row)
        assert "unavailable" in res
        assert "status" not in res
        assert sleeps == [1.0, 3.0]

    # 5) GetKernel returns 403 AND ListKernels also fails with 403 -> unavailable (never falsely claims absent!)
    sleeps.clear()
    monkeypatch.setattr(
        mid_pub,
        "_fetch_owner_kernel_metadata",
        lambda api, ref: (_ for _ in ()).throw(_FakeHTTPError(403, "forbidden")),
    )
    fake_api_403 = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: "lilac1996",
        kernels_list=lambda **kw: (_ for _ in ()).throw(_FakeHTTPError(403, "forbidden")),
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=fake_api_403))
    res_403 = _sdk("kernel_status", base_row)
    assert res_403 == {"unavailable": "kaggle_kernel_list_http_error:status_403"}

    # 6) GetKernel returns metadata with currentVersionNumber=0 directly -> status='unversioned'
    monkeypatch.setattr(
        mid_pub,
        "_fetch_owner_kernel_metadata",
        lambda api, ref: SimpleNamespace(ref=ref, currentVersionNumber=0),
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=fake_api_403))
    assert _sdk("kernel_status", base_row) == {
        "status": "unversioned",
        "version": 0,
        "exists": True,
        "reason": "kernel_draft_no_version",
    }

    # 7) GetKernel confirms v1 + verify_private passes, but kernels_status briefly throws ValueError:
    #    - unbound row -> locks v1 via pending + probe_warning
    #    - already-bound row (e.g. during submit) -> returns retryable unavailable (NOT pending!)
    monkeypatch.setattr(
        mid_pub,
        "_fetch_owner_kernel_metadata",
        lambda api, ref: SimpleNamespace(ref=ref, currentVersionNumber=1, isPrivate=True),
    )
    monkeypatch.setattr(mid_pub, "_verify_owner_kernel_private", lambda api, ref, ver: None)
    fake_api_v1_delay = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: "lilac1996",
        kernels_status=lambda _ref: (_ for _ in ()).throw(ValueError("Cannot access kernel yet")),
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=fake_api_v1_delay))
    assert _sdk("kernel_status", base_row) == {
        "status": "pending",
        "version": 1,
        "probe_warning": "kaggle_kernel_session_status_unavailable",
    }
    assert _sdk("kernel_status", {**base_row, "kernel_version": 1}) == {
        "unavailable": "kaggle_kernel_session_status_unavailable",
    }


def test_sdk_push_kernel_error_and_null_version_and_subprocess_timeout(tmp_path, monkeypatch):
    if RESEARCH_HOST.is_dir():
        monkeypatch.syspath_prepend(str(RESEARCH_HOST / "src"))

    # 1) Explicit Kaggle push error surfaces structured unavailable message instead of opaque crash
    fake_api_err = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: "lilac1996",
        kernels_push=lambda folder, timeout="120": SimpleNamespace(error="Quota or source error", version_number=None),
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=fake_api_err))
    res_err = _sdk("push_kernel", {"account": "lilac1996", "competition": "c", "kernel_dir": "/tmp/k"})
    assert res_err == {"unavailable": "kaggle_push_kernel_error:Quota or source error"}

    # 2) Null version_number safely returns {'version': 0} instead of TypeError
    fake_api_null = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: "lilac1996",
        kernels_push=lambda folder, timeout="120": SimpleNamespace(error="", version_number=None),
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=fake_api_null))
    assert _sdk("push_kernel", {"account": "lilac1996", "competition": "c", "kernel_dir": "/tmp/k"}) == {"version": 0}

    # 3) KaggleProcess._invoke turns subprocess.TimeoutExpired into operation-tagged PlatformUnavailable
    token_file = tmp_path / "lilac1996.token"
    token_file.write_text("KGAT_dummy_token_12345\n", encoding="utf-8")
    token_file.chmod(0o600)
    accounts_file = tmp_path / "accounts.json"
    accounts_file.write_text(
        json.dumps({"accounts": {"lilac1996": {"token_file": str(token_file)}}}),
        encoding="utf-8",
    )
    accounts_file.chmod(0o600)

    def timeout_runner(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 180.0))

    monkeypatch.setattr(kaggle_account, "gpu16_only", lambda: None)
    proc = KaggleProcess(
        python=Path(sys.executable),
        research_host=RESEARCH_HOST,
        accounts_file=accounts_file,
        outbox=tmp_path / "outbox",
        runner=timeout_runner,
    )
    with pytest.raises(PlatformUnavailable, match="kaggle_subprocess_timeout:push_kernel"):
        proc.call("push_kernel", {"account": "lilac1996", "competition": "c", "kernel_dir": "/tmp/k"})


def test_create_dataset_retry_adopt_and_exhaustion_and_sdk_dataset_status(tmp_path, monkeypatch):
    # A) create_dataset fails -> remote confirms absent -> backoff -> retry succeeds -> advances to kernel_wait
    class FlakyDatasetPlatform(MockKaggle):
        def __init__(self):
            super().__init__()
            self.create_calls = 0
            self.created = False

        def call(self, operation, row):
            self.calls.append((operation, row.get("id")))
            if operation == "create_dataset":
                self.create_calls += 1
                if self.create_calls == 1:
                    raise PlatformUnavailable("kaggle_create_dataset_transport_unavailable:SSLEOFError")
                self.created = True
                return {}
            if operation == "dataset_status":
                if not self.created:
                    return {"status": "absent", "exists": False, "reason": "dataset_not_found"}
                return {"status": "ready"}
            return super().call(operation, row)

    plat_ok = FlakyDatasetPlatform()
    bridge_ok, _run_ok, _q_ok, clock_ok = _setup_type_c_bridge(tmp_path / "ds_ok", monkeypatch, plat_ok)
    bridge_ok.tick()  # queued -> dataset_wait
    bridge_ok.tick()  # create_dataset #1 fails
    item = bridge_ok.submission_status()["items"][0]
    assert item["phase"] == "dataset_wait"
    assert item["create_dataset_attempts"] == 1
    assert "SSLEOFError" in item["last_create_dataset_error"]
    assert plat_ok.create_calls == 1

    # Before backoff -> does not re-create
    clock_ok[0] += CREATE_DATASET_RETRY_BASE_SEC - 1.0
    bridge_ok.tick()
    assert plat_ok.create_calls == 1

    # After backoff -> probes absent -> retries create_dataset #2
    clock_ok[0] += 2.0
    bridge_ok.tick()
    assert plat_ok.create_calls == 2
    assert bridge_ok.submission_status()["items"][0]["create_dataset_attempts"] == 2

    # Next tick -> dataset_status ready -> kernel_wait
    bridge_ok.tick()
    assert bridge_ok.submission_status()["items"][0]["phase"] == "kernel_wait"

    # B) create_dataset times out, BUT remote actually created it -> adopts pending/ready with ZERO re-create!
    class AlreadyCreatedDatasetPlatform(MockKaggle):
        def __init__(self):
            super().__init__()
            self.create_calls = 0

        def call(self, operation, row):
            self.calls.append((operation, row.get("id")))
            if operation == "create_dataset":
                self.create_calls += 1
                raise PlatformUnavailable("kaggle_subprocess_timeout:create_dataset")
            if operation == "dataset_status":
                return {"status": "ready"}
            return super().call(operation, row)

    plat_adopt = AlreadyCreatedDatasetPlatform()
    bridge_adopt, _run_a, _q_a, clock_a = _setup_type_c_bridge(tmp_path / "ds_adopt", monkeypatch, plat_adopt)
    bridge_adopt.tick()  # queued -> dataset_wait
    bridge_adopt.tick()  # create_dataset #1 times out
    assert plat_adopt.create_calls == 1
    clock_a[0] += CREATE_DATASET_RETRY_BASE_SEC + 100.0
    bridge_adopt.tick()  # dataset_status returns ready -> advances to kernel_wait, NO second create_dataset!
    assert plat_adopt.create_calls == 1
    assert bridge_adopt.submission_status()["items"][0]["phase"] == "kernel_wait"

    # C) create_dataset exhausted after 3 attempts -> terminal failed with dataset_create_exhausted
    class AlwaysFailDatasetPlatform(MockKaggle):
        def __init__(self):
            super().__init__()
            self.create_calls = 0

        def call(self, operation, row):
            self.calls.append((operation, row.get("id")))
            if operation == "create_dataset":
                self.create_calls += 1
                raise PlatformUnavailable(f"kaggle_create_dataset_error:boom_{self.create_calls}")
            if operation == "dataset_status":
                return {"status": "absent", "exists": False, "reason": "dataset_not_found"}
            return super().call(operation, row)

    plat_fail = AlwaysFailDatasetPlatform()
    bridge_fail, _run_f, _q_f, clock_f = _setup_type_c_bridge(tmp_path / "ds_fail", monkeypatch, plat_fail)
    bridge_fail.tick()  # queued -> dataset_wait
    bridge_fail.tick()  # attempt 1 fails
    clock_f[0] += CREATE_DATASET_RETRY_BASE_SEC
    bridge_fail.tick()  # attempt 2 fails
    clock_f[0] += CREATE_DATASET_RETRY_BASE_SEC * 2
    bridge_fail.tick()  # attempt 3 fails
    assert plat_fail.create_calls == MAX_CREATE_DATASET_ATTEMPTS
    # Within post-timeout confirmation grace -> still waits before failing on absent
    clock_f[0] += 15.0
    bridge_fail.tick()
    assert bridge_fail.submission_status()["items"][0]["phase"] == "dataset_wait"
    # After confirmation grace elapses -> confirms absent -> transitions cleanly to failed
    clock_f[0] += CREATE_DATASET_RETRY_BASE_SEC
    bridge_fail.tick()
    failed_item = bridge_fail.submission_status()["items"][0]
    assert failed_item["phase"] == "failed"
    assert failed_item["failure"] == "dataset_create_exhausted"
    assert "attempts=3" in failed_item["failure_detail"]
    assert "boom_3" in failed_item["failure_detail"]
    assert detect_revocation_signal(failed_item["failure"]) is None
    assert plat_fail.create_calls == MAX_CREATE_DATASET_ATTEMPTS

    # D) _sdk('dataset_status', ...) distinguishes 404/403 absent vs present-in-list vs transient SSL
    if RESEARCH_HOST.is_dir():
        monkeypatch.syspath_prepend(str(RESEARCH_HOST / "src"))
    sleeps = []
    monkeypatch.setattr(kaggle_account.time, "sleep", sleeps.append)
    ds_row = {"account": "lilac1996", "competition": "name-that-llm", "dataset_ref": "lilac1996/gen2-ds-assets"}

    api_absent = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: "lilac1996",
        dataset_status=lambda _ref: (_ for _ in ()).throw(_FakeHTTPError(404, "not found")),
        dataset_list=lambda **kw: [],
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=api_absent))
    assert _sdk("dataset_status", ds_row) == {"status": "absent", "exists": False, "reason": "dataset_not_found"}

    api_in_list = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: "lilac1996",
        dataset_status=lambda _ref: (_ for _ in ()).throw(_FakeHTTPError(403, "pending")),
        dataset_list=lambda **kw: [SimpleNamespace(ref="lilac1996/gen2-ds-assets")],
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=api_in_list))
    assert _sdk("dataset_status", ds_row) == {"status": "pending"}

    api_ssl = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: "lilac1996",
        dataset_status=lambda _ref: (_ for _ in ()).throw(ssl.SSLEOFError("proxy reset")),
        dataset_list=lambda **kw: (_ for _ in ()).throw(AssertionError("should not list on SSL error")),
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=api_ssl))
    res_ssl = _sdk("dataset_status", ds_row)
    assert res_ssl == {"unavailable": "kaggle_transport_unavailable:SSLEOFError"}
    assert sleeps == [1.0, 3.0]


def test_codex_review_c1_pagination_anonymous_draft_and_403_ambiguity(monkeypatch):
    if RESEARCH_HOST.is_dir():
        monkeypatch.syspath_prepend(str(RESEARCH_HOST / "src"))
    monkeypatch.setattr(kaggle_account.time, "sleep", lambda _s: None)
    import rsi_ml.mid_publisher as mid_pub

    base_row = {
        "account": "lilac1996",
        "competition": "name-that-llm",
        "kernel_ref": "lilac1996/gen2-target-infer",
        "filename": "submission.parquet",
    }

    # 1) Real SDK-style paginated kernels_list_with_response: target lives on page 2 -> found (adopts v1), NOT absent!
    pages_seen = []

    def kernels_list_with_response(**kw):
        tok = kw.get("page_token")
        pages_seen.append(tok)
        if tok is None:
            return SimpleNamespace(
                kernels=[SimpleNamespace(ref="lilac1996/other-kernel", slug="", current_version_number=2)],
                next_page_token="tok-page-2",
            )
        return SimpleNamespace(
            kernels=[SimpleNamespace(ref="", slug="lilac1996/gen2-target-infer", current_version_number=1, id=98765)],
            next_page_token="",
        )

    monkeypatch.setattr(
        mid_pub,
        "_fetch_owner_kernel_metadata",
        lambda api, ref: (_ for _ in ()).throw(_FakeHTTPError(404, "not found")),
    )
    api_page2 = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: "lilac1996",
        kernels_list_with_response=kernels_list_with_response,
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=api_page2))
    res = _sdk("kernel_status", base_row)
    assert res == {"status": "pending", "version": 1, "kernel_id": 98765}
    assert pages_seen == [None, "tok-page-2"]

    # 2) Incident SUBMIT_REPORT.md:58 case: 403 + anonymous private draft (ref="" / "[Private Notebook]") -> ambiguous, NOT absent!
    monkeypatch.setattr(
        mid_pub,
        "_fetch_owner_kernel_metadata",
        lambda api, ref: (_ for _ in ()).throw(_FakeHTTPError(403, "forbidden")),
    )
    api_anon = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: "lilac1996",
        kernels_list_with_response=lambda **kw: SimpleNamespace(
            kernels=[SimpleNamespace(ref="", slug="", title="[Private Notebook]", current_version_number=None)],
            next_page_token="",
        ),
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=api_anon))
    assert _sdk("kernel_status", base_row) == {"unavailable": "kaggle_kernel_probe_ambiguous"}

    # 3) 403 on GetKernel + empty list -> permission ambiguity (unavailable), NOT absent!
    api_403_empty = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: "lilac1996",
        kernels_list_with_response=lambda **kw: SimpleNamespace(kernels=[], next_page_token=""),
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=api_403_empty))
    assert _sdk("kernel_status", base_row) == {"unavailable": "kaggle_kernel_probe_ambiguous:status_403"}

    # 4) Paginated dataset_list_with_response: hit on page 2 -> pending (never absent)
    ds_pages = []

    def dataset_list_with_response(**kw):
        tok = kw.get("page_token")
        ds_pages.append(tok)
        if tok is None:
            return SimpleNamespace(datasets=[SimpleNamespace(ref="lilac1996/other-ds")], next_page_token="ds-p2")
        return SimpleNamespace(datasets=[SimpleNamespace(ref="", slug="lilac1996/gen2-ds-assets", id=555)], next_page_token="")

    api_ds_p2 = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: "lilac1996",
        dataset_status=lambda _ref: (_ for _ in ()).throw(_FakeHTTPError(404, "not found")),
        dataset_list_with_response=dataset_list_with_response,
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=api_ds_p2))
    assert _sdk("dataset_status", {"account": "lilac1996", "competition": "c", "dataset_ref": "lilac1996/gen2-ds-assets"}) == {
        "status": "pending",
        "dataset_id": 555,
    }
    assert ds_pages == [None, "ds-p2"]


def test_codex_review_c2_create_dataset_single_rpc_no_hidden_sdk_retry_and_strict_precheck(monkeypatch):
    if RESEARCH_HOST.is_dir():
        monkeypatch.syspath_prepend(str(RESEARCH_HOST / "src"))

    # 1) CreateDataset RPC called via api.with_retry MUST execute only ONCE even when it raises ConnectionResetError,
    #    while upload_blob helper via api.with_retry keeps normal retries!
    counts = {"upload_blob": 0, "create_dataset": 0}

    class FakeKaggleApi:
        CONFIG_NAME_USER = "username"

        def get_config_value(self, _k):
            return "lilac1996"

        def with_retry(self, func, max_retries=10):
            def wrapped(*args, **kwargs):
                for attempt in range(max_retries):
                    try:
                        return func(*args, **kwargs)
                    except ConnectionResetError:
                        if attempt + 1 >= max_retries:
                            raise
            return wrapped

        def dataset_status(self, _ref):
            raise _FakeHTTPError(404, "not found")

        def dataset_create_new(self, folder, **_kw):
            try:
                self.dataset_status("lilac1996/ds")
            except _FakeHTTPError:
                pass

            def upload_blob():
                counts["upload_blob"] += 1
                if counts["upload_blob"] == 1:
                    raise ConnectionResetError("chunk retry ok")
                return "blob-ok"

            def create_dataset():
                counts["create_dataset"] += 1
                raise ConnectionResetError("dropped after server accepted POST")

            self.with_retry(upload_blob)()
            return self.with_retry(create_dataset)()

    api = FakeKaggleApi()
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=api))
    res = _sdk("create_dataset", {"account": "lilac1996", "competition": "c", "dataset_dir": "/tmp/ds"})
    assert res == {"unavailable": "kaggle_create_dataset_transport_unavailable:ConnectionResetError"}
    assert counts["upload_blob"] == 2  # resumable upload retry preserved
    assert counts["create_dataset"] == 1  # CreateDataset POST sent strictly ONCE!

    # 2) Pre-check HTTP 503 is NOT swallowed into "not found"
    counts["create_dataset"] = 0

    class Precheck503Api(FakeKaggleApi):
        def dataset_status(self, _ref):
            raise _FakeHTTPError(503, "service unavailable")

    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=Precheck503Api()))
    res503 = _sdk("create_dataset", {"account": "lilac1996", "competition": "c", "dataset_dir": "/tmp/ds"})
    assert res503 == {"unavailable": "kaggle_create_dataset_precheck_unavailable:status_503", "precheck_only": True}
    assert counts["create_dataset"] == 0


def test_codex_review_c3_restart_preserves_backoff_and_positive_evidence_never_overwritten(tmp_path, monkeypatch):
    # A) Crash mid-push_kernel -> backoff floor ALREADY persisted on disk before network call -> restart 1s later obeys backoff!
    class CrashMidPushPlatform(MockKaggle):
        def __init__(self):
            super().__init__()
            self.push_calls = 0

        def call(self, operation, row):
            self.calls.append((operation, row.get("id")))
            if operation == "push_kernel":
                self.push_calls += 1
                if self.push_calls == 1:
                    raise BaseException("simulated_sigkill_mid_push")
                return {"version": 1}
            if operation == "kernel_status":
                return {"status": "unversioned", "version": 0, "exists": True, "reason": "kernel_draft_no_version"}
            return super().call(operation, row)

    plat_crash = CrashMidPushPlatform()
    bridge, run, queued, clock = _setup_type_c_bridge(tmp_path / "crash", monkeypatch, plat_crash)
    bridge.tick()  # queued -> dataset_wait
    bridge.tick()  # dataset_wait -> kernel_wait
    t_crash = clock[0]
    with pytest.raises(BaseException, match="simulated_sigkill_mid_push"):
        bridge.tick()
    assert plat_crash.push_calls == 1
    persisted = read_object(run / "kaggle-outbox/items" / f"{queued['id']}.json", "item")
    assert persisted["push_kernel_attempts"] == 1
    assert persisted["push_kernel_next_retry_at"] == pytest.approx(t_crash + PUSH_KERNEL_RETRY_BASE_SEC)

    # Restart process 1 second later -> MUST NOT immediately re-push!
    clock[0] = t_crash + 1.0
    restarted = KaggleBridge(run, bridge.binding, plat_crash, clock=lambda: clock[0])
    restarted.tick()
    assert plat_crash.push_calls == 1

    # B) Positive dataset confirmation (create succeeded or status=pending) is NEVER overwritten by later absent probe!
    class FluctuatingDatasetPlatform(MockKaggle):
        def __init__(self):
            super().__init__()
            self.create_calls = 0
            self.ds_status = "pending"

        def call(self, operation, row):
            self.calls.append((operation, row.get("id")))
            if operation == "create_dataset":
                self.create_calls += 1
                return {"created": True, "dataset_id": 777}
            if operation == "dataset_status":
                if self.ds_status == "absent":
                    return {"status": "absent", "exists": False, "reason": "dataset_not_found"}
                return {"status": self.ds_status}
            return super().call(operation, row)

    plat_ds = FluctuatingDatasetPlatform()
    bridge_ds, _run_ds, _q_ds, clock_ds = _setup_type_c_bridge(tmp_path / "ds_pos", monkeypatch, plat_ds)
    bridge_ds.tick()  # queued -> dataset_wait
    bridge_ds.tick()  # create_dataset succeeds -> dataset_confirmed persisted!
    assert plat_ds.create_calls == 1
    assert bridge_ds.submission_status()["items"][0]["dataset_confirmed"] is not None
    # Later negative probe returns absent -> MUST NOT recreate or fail!
    plat_ds.ds_status = "absent"
    clock_ds[0] += 300.0
    bridge_ds.tick()
    assert plat_ds.create_calls == 1
    assert bridge_ds.submission_status()["items"][0]["phase"] == "dataset_wait"
    plat_ds.ds_status = "ready"
    bridge_ds.tick()
    assert bridge_ds.submission_status()["items"][0]["phase"] == "kernel_wait"

    # C) Kernel v1 found by GetKernel -> subsequent verify_private SSL error still preserves v1 lock!
    if RESEARCH_HOST.is_dir():
        monkeypatch.syspath_prepend(str(RESEARCH_HOST / "src"))
    monkeypatch.setattr(kaggle_account.time, "sleep", lambda _s: None)
    import rsi_ml.mid_publisher as mid_pub

    monkeypatch.setattr(
        mid_pub,
        "_fetch_owner_kernel_metadata",
        lambda api, ref: SimpleNamespace(ref=ref, currentVersionNumber=1, id=4242, isPrivate=True),
    )
    monkeypatch.setattr(
        mid_pub,
        "_verify_owner_kernel_private",
        lambda api, ref, ver: (_ for _ in ()).throw(ssl.SSLEOFError("transient privacy SSL")),
    )
    monkeypatch.setitem(
        sys.modules,
        "kaggle",
        SimpleNamespace(api=SimpleNamespace(CONFIG_NAME_USER="username", get_config_value=lambda _k: "lilac1996")),
    )
    res_v1 = _sdk(
        "kernel_status",
        {"account": "lilac1996", "competition": "c", "kernel_ref": "lilac1996/k", "filename": "sub.csv"},
    )
    assert res_v1["status"] == "pending"
    assert res_v1["version"] == 1
    assert res_v1["kernel_id"] == 4242
    assert "SSLEOFError" in res_v1["probe_warning"]


def test_codex_review_c4_permission_error_not_swallowed_and_breaker_blocks_retries_and_auto_final(tmp_path, monkeypatch):
    from integrations.gen2_thin.platform import Submissions, closeout_platform

    class DisabledThenRecoveredPlatform(MockKaggle):
        def __init__(self):
            super().__init__()
            self.push_calls = 0
            self.score_calls = 0

        def call(self, operation, row):
            self.calls.append((operation, row.get("id")))
            if operation == "push_kernel":
                self.push_calls += 1
                raise PlatformUnavailable("kaggle_subprocess_timeout:push_kernel")
            if operation == "kernel_status":
                return {"status": "unversioned", "version": 0, "exists": True, "reason": "kernel_draft_no_version"}
            if operation == "score":
                self.score_calls += 1
                return {"ref": row["ref"], "status": "scored", "public_score": 0.91}
            return super().call(operation, row)

    platform = DisabledThenRecoveredPlatform()
    bridge, run, queued, clock = _setup_type_c_bridge(tmp_path / "perm", monkeypatch, platform)
    evals = SimpleNamespace(
        status=lambda cid: {"id": cid, "state": "scored", "delivery": True, "identity": {}, "test_pred": None},
        rows=lambda: [],
    )
    subs = Submissions(run, evals, clock[0] + 5000, clock[0] + 10000, bridge=bridge, clock=lambda: clock[0])

    # Advance to kernel_wait with disabled=False -> attempt 1 fails with timeout
    subs.tick()  # queued -> dataset_wait
    subs.tick()  # dataset_wait -> kernel_wait
    subs.tick()  # push_kernel #1 times out
    assert platform.push_calls == 1
    assert subs.circuit_breaker()["open"] is False

    # Now Kaggle disables submissions -> on retry tick, PermissionError('submissions_disabled') MUST NOT be swallowed by OSError!
    platform.disabled = True
    clock[0] += PUSH_KERNEL_RETRY_BASE_SEC + 5.0
    subs.tick()
    item = bridge.submission_status()["items"][0]
    assert item["blocked_reason"] == "submissions_disabled"
    assert item["push_kernel_attempts"] == 1  # Not incremented!
    assert platform.push_calls == 1
    assert subs.circuit_breaker()["open"] is True
    assert "submissions_disabled" in subs.circuit_breaker()["reason"]

    # Even if platform.disabled flips back to False, open circuit breaker MUST block already-forwarded retry writes,
    # while still allowing read-only score_wait reconciliation!
    platform.disabled = False
    score_item_id = "11112222333344445555666677778888"
    write_object(
        run / "kaggle-outbox/items" / f"{score_item_id}.json",
        {
            "id": score_item_id,
            "candidate_id": "cand_scored",
            "account": "approved-test",
            "competition": "contest",
            "round_id": "fixture-1",
            "action": "mid",
            "type": "type_c",
            "artifact_sha": "a" * 64,
            "artifact_path": str(run / "host/promoted/candidate"),
            "filename": "submission.csv",
            "message": "gen2-scored",
            "created_at": clock[0],
            "phase": "score_wait",
            "phase_started_at": clock[0],
            "submit_attempted": clock[0] - 10.0,
            "ref": "ref-readonly-1",
        },
    )
    clock[0] += 60.0
    subs.tick()
    assert platform.push_calls == 1  # Blocked by open circuit breaker!
    items_by_id = {r["id"]: r for r in bridge.submission_status()["items"]}
    assert items_by_id[score_item_id]["phase"] == "scored"  # Read-only score_wait still completed!
    assert platform.score_calls == 1

    # Auto-FINAL in closeout_platform MUST also be blocked by open circuit breaker!
    fake_host = SimpleNamespace(
        private=run,
        run=run,
        direction=-1,
        task_type="type_c",
        phase="research",
        evals=SimpleNamespace(rows=lambda: [{"id": "candidate", "state": "scored", "dev_score": 0.1, "identity": {}, "delivery": {"delivery_ready": True}}]),
        public_scores=lambda: {},
        heartbeat=lambda: None,
    )
    bridge.allow_test_account_final = True
    monkeypatch.setattr(
        "integrations.gen2_thin.runner.select",
        lambda host, t0, task, **_options: {"refs": ["candidate"], "is_t0_fallback": False, "beats_t0": True, "dev_score": 0.1, "t0_dev_score": 0.5},
    )
    _seal, closeout = closeout_platform(
        fake_host,
        bridge,
        subs,
        {"id": "t0", "dev_score": 0.5},
        "kaggle",
        final_slots=1,
        submission_end=clock[0] + 10.0,
        allow_test_account_final=True,
        mid_readback_budget_sec=0.0,
        poll_interval=1.0,
        clock=lambda: clock[0],
        sleep=lambda dt: clock.__setitem__(0, clock[0] + dt),
    )
    assert closeout["final_action"] == "skipped_circuit_breaker_open"
    assert closeout["final_submit_enqueued"] is False


def test_codex_review_c5_submit_transient_kernel_status_stays_retryable_not_permanent_fail(tmp_path, monkeypatch):
    class FlakySubmitCheckPlatform(MockKaggle):
        def __init__(self):
            super().__init__()
            self.submit_check_calls = 0
            self.in_submit = False

        def call(self, operation, row):
            self.calls.append((operation, row.get("id")))
            if operation == "push_kernel":
                return {"version": 7}
            if operation == "kernel_status":
                if not self.in_submit:
                    return {"version": 7, "status": "ready", "filename": "submission.csv"}
                self.submit_check_calls += 1
                if self.submit_check_calls == 1:
                    raise PlatformUnavailable("kaggle_kernel_session_status_unavailable")
                if self.submit_check_calls == 2:
                    return {"version": 7, "status": "pending"}
                return {"version": 7, "status": "ready", "filename": "submission.csv"}
            return super().call(operation, row)

    platform = FlakySubmitCheckPlatform()
    bridge, _run, _q, _clock = _setup_type_c_bridge(tmp_path, monkeypatch, platform)
    bridge.tick()  # queued -> dataset_wait
    bridge.tick()  # dataset_wait -> kernel_wait
    bridge.tick()  # push_kernel v7 + kernel_status ready -> submit
    assert bridge.submission_status()["items"][0]["phase"] == "submit"

    platform.in_submit = True
    # Tick 1 in submit: PlatformUnavailable (401/403/404 session status) -> stays in submit, NOT failed!
    bridge.tick()
    item = bridge.submission_status()["items"][0]
    assert item["phase"] == "submit"
    assert "failure" not in item

    # Tick 2 in submit: kernel_status returns pending -> stays in submit, NOT failed!
    bridge.tick()
    item = bridge.submission_status()["items"][0]
    assert item["phase"] == "submit"
    assert "failure" not in item

    # Tick 3 in submit: kernel_status returns ready + filename -> submits and enters score_wait!
    bridge.tick()
    item = bridge.submission_status()["items"][0]
    assert item["phase"] == "score_wait"
    assert item["ref"] == "ref-120"


def test_codex_review_c6_stage_deadline_crossing_and_stalled_settlement_and_dedup(tmp_path, monkeypatch):
    from dataclasses import replace
    from integrations.gen2_thin.platform import has_pending_platform_work

    # A) Slow quota check crosses kernel_wait timeout -> _mutate aborts & transitions to stalled_timeout WITHOUT pushing!
    class SlowQuotaPlatform(MockKaggle):
        def __init__(self, clock_ref):
            super().__init__()
            self.clock_ref = clock_ref
            self.push_calls = 0
            self.advance_on_quota = False

        def call(self, operation, row):
            self.calls.append((operation, row.get("id")))
            if operation == "quota" and self.advance_on_quota:
                self.clock_ref[0] += 50.0  # Crosses 10s kernel_wait timeout during quota call!
            if operation == "push_kernel":
                self.push_calls += 1
                return {"version": 1}
            return super().call(operation, row)

    monkeypatch.setattr("integrations.gen2_ops.control_plane.current_host", lambda: "gpu16")
    binding = fixture_task(tmp_path / "cross", kind="type_c")
    binding = replace(binding, task=replace(binding.task, timeouts={"kernel_wait": 10}))
    run, identity = setup_delivery(tmp_path / "cross", binding)
    clock = [time.time()]
    plat = SlowQuotaPlatform(clock)
    plat.real_stage = KaggleProcess(FIXTURE_HOST / ".venv/bin/python", FIXTURE_HOST, tmp_path / "u", outbox=run / "kaggle-outbox")
    bridge = KaggleBridge(run, binding, plat, clock=lambda: clock[0])
    bridge.enqueue("candidate", "mid", identity)
    bridge.tick()  # queued -> dataset_wait
    bridge.tick()  # dataset_wait -> kernel_wait
    plat.advance_on_quota = True
    bridge.tick()  # quota advances clock past kernel_wait timeout -> stalled_timeout, ZERO push_kernel!
    assert plat.push_calls == 0
    item = bridge.submission_status()["items"][0]
    assert item["phase"] == "stalled_timeout"
    assert item["reconcile_phase"] == "kernel_wait"

    # Pre-submit stalled_timeout item MUST NOT look pending AND MUST NOT block same-content FINAL dedup!
    assert has_pending_platform_work(None, bridge) is False
    assert bridge.find_same_account_attempt("approved-test", item["artifact_sha"]) is None

    # Next tick on stalled kernel_wait (attempts=0) settles cleanly to failed!
    bridge.tick()
    settled = bridge.submission_status()["items"][0]
    assert settled["phase"] == "failed"
    assert settled["failure"] == "kernel_wait_stalled_before_push"

    # B) Stalled kernel_wait with attempts=1 + unversioned shell settles to failed; ready after stall NEVER transitions to submit!
    for remote_res, expected_failure in (
        ({"status": "unversioned", "version": 0, "exists": True, "reason": "kernel_draft_no_version"}, "kernel_wait_stalled_no_version"),
        ({"status": "ready", "version": 1, "filename": "submission.csv"}, "kernel_wait_stalled_before_submit"),
    ):
        sub_dir = tmp_path / f"stalled_{expected_failure}"

        class StalledCheckPlat(MockKaggle):
            def __init__(self, reply):
                super().__init__()
                self.reply = reply
                self.submit_calls = 0

            def call(self, operation, row):
                if operation == "kernel_status":
                    return self.reply
                if operation == "submit":
                    self.submit_calls += 1
                return super().call(operation, row)

        st_plat = StalledCheckPlat(remote_res)
        st_bridge, st_run, st_q, st_clock = _setup_type_c_bridge(sub_dir, monkeypatch, st_plat)
        st_bridge.tick()  # queued -> dataset_wait
        st_bridge.tick()  # dataset_wait -> kernel_wait
        st_path = st_run / "kaggle-outbox/items" / f"{st_q['id']}.json"
        st_row = read_object(st_path, "item")
        st_row.update(phase="stalled_timeout", reconcile_phase="kernel_wait", push_kernel_attempted=st_clock[0] - 100.0, push_kernel_attempts=1)
        if remote_res.get("version"):
            st_row["kernel_version"] = remote_res["version"]
        write_object(st_path, st_row)
        st_bridge.tick()
        st_item = st_bridge.submission_status()["items"][0]
        assert st_item["phase"] == "failed"
        assert st_item["failure"] == expected_failure
        assert st_plat.submit_calls == 0


def test_codex_review_c7_c8_and_general_items(tmp_path, monkeypatch):
    import importlib.util

    # C8) kernels_push does NOT pass local timeout='120' to remote session_timeout_seconds
    if RESEARCH_HOST.is_dir():
        monkeypatch.syspath_prepend(str(RESEARCH_HOST / "src"))
    push_kwargs_seen = []

    def fake_kernels_push(folder, **kwargs):
        push_kwargs_seen.append(kwargs)
        return SimpleNamespace(error="", version_number=1, kernel_id=321)

    monkeypatch.setitem(
        sys.modules,
        "kaggle",
        SimpleNamespace(api=SimpleNamespace(CONFIG_NAME_USER="username", get_config_value=lambda _k: "lilac1996", kernels_push=fake_kernels_push)),
    )
    res_push = _sdk("push_kernel", {"account": "lilac1996", "competition": "c", "kernel_dir": "/tmp/k"})
    assert res_push == {"version": 1, "kernel_id": 321}
    assert push_kwargs_seen == [{}]  # No timeout='120'!
    _sdk("push_kernel", {"account": "lilac1996", "competition": "c", "kernel_dir": "/tmp/k", "session_timeout_seconds": 3600})
    assert push_kwargs_seen[-1] == {"timeout": "3600"}

    # C7) KaggleProcess._timeout_for caps Type C ops by _write_timeout_sec & gen2_run.platform_consumer_join_timeout covers Type C
    proc = KaggleProcess(Path(sys.executable), RESEARCH_HOST, tmp_path / "acct.json", outbox=tmp_path / "outbox")
    assert proc._timeout_for("create_dataset", {}) == 900.0
    assert proc._timeout_for("create_dataset", {"_write_timeout_sec": 42.0}) == 42.0
    assert proc._timeout_for("push_kernel", {"_write_timeout_sec": 25.0}) == 25.0
    assert proc._timeout_for("stage", {"_write_timeout_sec": 30.0}) == 30.0
    assert proc._timeout_for("visibility", {"_write_timeout_sec": 20.0}) == 20.0

    spec = importlib.util.spec_from_file_location("gen2_run_mod", REPO / "scripts/gen2_run.py")
    gen2_run_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen2_run_mod)
    now = 1_800_000_000.0
    fake_type_c_bridge = SimpleNamespace(
        task=SimpleNamespace(type="type_c"),
        platform=proc,
        active_op_deadline=None,
        submission_end=now + 2000.0,
    )
    assert gen2_run_mod.platform_consumer_join_timeout(fake_type_c_bridge, now=now) == pytest.approx(930.0)
    fake_type_c_bridge.active_op_deadline = now + 210.0
    assert gen2_run_mod.platform_consumer_join_timeout(fake_type_c_bridge, now=now) == pytest.approx(240.0)
    fake_type_c_bridge.active_op_deadline = None
    fake_type_c_bridge.submission_end = now + 40.0
    assert gen2_run_mod.platform_consumer_join_timeout(fake_type_c_bridge, now=now) == pytest.approx(100.0)

    # General #2a) _state maps SDK DELETED enum to failed (NOT pending)
    fake_enum = SimpleNamespace(name="DELETED")
    assert kaggle_account._state(fake_enum) == "failed"
    assert kaggle_account._state("DatabundleVersionStatus.DELETED") == "failed"

    # General #2b) HTTP 200 + JSON {"code": 503, "message": "..."} extracts real code 503 & diagnostic
    http_200_json_err = Exception("wrapped")
    http_200_json_err.response = SimpleNamespace(
        status_code=200,
        json=lambda: {"code": 503, "message": "Backend overloaded"},
        text='{"code": 503, "message": "Backend overloaded"}',
    )
    assert kaggle_account._exc_http_status(http_200_json_err) == 503
    assert kaggle_account._is_transient_platform_error(http_200_json_err) is True
    assert kaggle_account._unavailable_detail("kaggle_transport_unavailable", http_200_json_err) == (
        "kaggle_transport_unavailable:status_503:Backend overloaded"
    )

    # General #1) Submissions.status forwards failure/retry fields & closeout_platform does not misreport failed FINAL as enqueued_final
    from integrations.gen2_thin.platform import Submissions, closeout_platform

    plat = MockKaggle()
    bridge, run, _q, clock = _setup_type_c_bridge(tmp_path / "gen1", monkeypatch, plat)
    item = bridge.submission_status()["items"][0]
    # Mark existing FINAL item on disk as failed, then run closeout_platform
    binding = bridge.binding
    cand_dir = run / "host/promoted/candidate"
    from gen2_harness.contracts import artifact_hash, digest
    ident = dict(kind="directory", entry="kernel.py", sha256=artifact_hash(cand_dir), entry_sha256=digest(cand_dir / "kernel.py"))
    write_object(run / "host/FINAL_SELECTION_RECEIPT.json", {"refs": ["candidate"], "seats": {"candidate": ident}})
    # Remove the MID item so FINAL enqueue hits a pre-existing failed FINAL delivery_id file
    (run / "kaggle-outbox/items" / f"{item['id']}.json").unlink()
    bridge.allow_test_account_final = True
    first_fin = bridge.enqueue("candidate", "final", ident)
    fin_path = run / "kaggle-outbox/items" / f"{first_fin['id']}.json"
    fin_row = read_object(fin_path, "final item")
    fin_row.update(
        phase="failed",
        failure="kernel_push_exhausted_no_version",
        failure_detail="attempts=3; remote=kernel_draft_no_version",
        push_kernel_attempts=3,
        last_push_error="timeout",
    )
    write_object(fin_path, fin_row)

    evals = SimpleNamespace(rows=lambda: [{"id": "candidate", "state": "scored", "dev_score": 0.1, "identity": ident, "delivery": {"delivery_ready": True}}])
    subs = Submissions(run, evals, clock[0] + 5000, clock[0] + 10000, bridge=bridge, clock=lambda: clock[0])
    write_object(subs.intents / "intent1.json", {"id": "intent1", "candidate_id": "candidate", "action": "final", "phase": "forwarded", "platform_job_id": first_fin["id"]})
    st_job = subs.status()["jobs"][0]
    assert st_job["failure"] == "kernel_push_exhausted_no_version"
    assert st_job["push_kernel_attempts"] == 3
    assert st_job["last_push_error"] == "timeout"

    fake_host = SimpleNamespace(
        private=run,
        run=run,
        direction=-1,
        task_type="type_c",
        phase="research",
        evals=evals,
        public_scores=lambda: {},
        heartbeat=lambda: None,
    )
    monkeypatch.setattr(
        "integrations.gen2_thin.runner.select",
        lambda host, t0, task, **_options: {"refs": ["candidate"], "is_t0_fallback": False, "beats_t0": True, "dev_score": 0.1, "t0_dev_score": 0.5},
    )
    _seal, closeout = closeout_platform(
        fake_host,
        bridge,
        subs,
        {"id": "t0", "dev_score": 0.5},
        "kaggle",
        final_slots=1,
        submission_end=clock[0] + 5.0,
        allow_test_account_final=True,
        mid_readback_budget_sec=0.0,
        poll_interval=1.0,
        clock=lambda: clock[0],
        sleep=lambda dt: clock.__setitem__(0, clock[0] + dt),
    )
    assert closeout["final_action"] == "existing_final_failed"
    assert closeout["final_submit_enqueued"] is False
    assert closeout["final_error"] == "kernel_push_exhausted_no_version"


def test_create_dataset_403_precheck_distinguishes_absent_list_error_and_existing(monkeypatch):
    from requests.exceptions import HTTPError, ReadTimeout

    if RESEARCH_HOST.is_dir():
        monkeypatch.syspath_prepend(str(RESEARCH_HOST / "src"))
    monkeypatch.setattr(kaggle_account.time, "sleep", lambda _s: None)

    def _make_403():
        err = HTTPError("403 Client Error: Forbidden")
        err.response = SimpleNamespace(
            status_code=403,
            text='{"error":{"code":403,"message":"Permission \'datasets.get\' was denied","status":"PERMISSION_DENIED"}}',
        )
        return err

    class _Base403CreateApi:
        CONFIG_NAME_USER = "username"

        def __init__(self, ref="lilac1996/gen2-new-private-assets", list_fn=None):
            self.ref = ref
            self.list_fn = list_fn
            self.create_calls = 0

        def get_config_value(self, _k):
            return "lilac1996"

        def dataset_status(self, _ref):
            raise _make_403()

        def dataset_list_with_response(self, **kw):
            return self.list_fn(**kw)

        def dataset_create_new(self, folder, **_kw):
            found = True
            try:
                self.dataset_status(self.ref)
            except HTTPError:
                found = False
            if found:
                return SimpleNamespace(error="already exists")
            self.create_calls += 1
            # Real kagglesdk 0.1.38 ApiCreateDatasetResponse has ref/url/status/error/invalid_tags (no id/dataset_id).
            return SimpleNamespace(ref=self.ref, url="", status="ok", error=None, invalid_tags=[])

    row = {"account": "lilac1996", "competition": "name-that-llm", "dataset_dir": "/tmp/ds"}

    # 1) New private dataset: dataset_status 403 + owner list returns empty (absent) -> proceeds to create!
    api_ok = _Base403CreateApi(
        list_fn=lambda **kw: SimpleNamespace(datasets=[], next_page_token=""),
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=api_ok))
    assert _sdk("create_dataset", row) == {"created": True}
    assert api_ok.create_calls == 1

    # A missing owner-list response is different from a complete empty owner list.
    for invalid_response in (None, {}, SimpleNamespace(datasets=None)):
        api_no_proof = _Base403CreateApi(list_fn=lambda **kw: invalid_response)
        monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=api_no_proof))
        assert _sdk("create_dataset", row) == {
            "unavailable": "kaggle_create_dataset_precheck_unavailable:status_403",
            "precheck_only": True,
        }
        assert api_no_proof.create_calls == 0

    # 2) dataset_status 403 + owner list directly raises 401/403/500/TimeoutError/ReadTimeout ->
    #    fail-closed with precheck_only=True, preserving the list error (NEVER swallowed into outer status_403)!
    def _raise_http(code, msg):
        def _fn(**kw):
            raise _FakeHTTPError(code, msg)
        return _fn

    def _raise_timeout(**kw):
        raise TimeoutError("list timed out")

    def _raise_read_timeout(**kw):
        raise ReadTimeout("read timed out")

    for list_fn, expected_suffix in (
        (_raise_http(401, "unauthorized"), "status_401"),
        (_raise_http(403, "forbidden"), "status_403"),
        (_raise_http(500, "server error"), "status_500"),
        (_raise_timeout, "TimeoutError"),
        (_raise_read_timeout, "ReadTimeout"),
    ):
        api_err = _Base403CreateApi(list_fn=list_fn)
        monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=api_err))
        res = _sdk("create_dataset", row)
        assert res == {
            "unavailable": f"kaggle_create_dataset_precheck_unavailable:{expected_suffix}",
            "precheck_only": True,
        }
        assert api_err.create_calls == 0

    # 3) dataset_status 403 + owner list confirms slug already exists -> returns positive confirmation + dataset_id, ZERO overwrite!
    api_exists = _Base403CreateApi(
        list_fn=lambda **kw: SimpleNamespace(
            datasets=[SimpleNamespace(ref="lilac1996/gen2-new-private-assets", id=888)],
            next_page_token="",
        ),
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=api_exists))
    assert _sdk("create_dataset", row) == {
        "created": False,
        "exists": True,
        "dataset_confirmed": True,
        "dataset_id": 888,
    }
    assert api_exists.create_calls == 0

    # 4) dataset_status 403 + anonymous private entry / foreign owner / prior unknown write -> fail-closed, ZERO create!
    api_anon = _Base403CreateApi(
        list_fn=lambda **kw: SimpleNamespace(
            datasets=[SimpleNamespace(ref="", slug="", title="[Private Dataset]")],
            next_page_token="",
        ),
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=api_anon))
    assert _sdk("create_dataset", row) == {
        "unavailable": "kaggle_create_dataset_precheck_unavailable:status_403",
        "precheck_only": True,
    }
    assert api_anon.create_calls == 0

    api_foreign = _Base403CreateApi(
        ref="otheruser/gen2-new-private-assets",
        list_fn=lambda **kw: (_ for _ in ()).throw(AssertionError("should not probe mine=True for foreign owner")),
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=api_foreign))
    assert _sdk("create_dataset", row) == {
        "unavailable": "kaggle_create_dataset_precheck_unavailable:status_403",
        "precheck_only": True,
    }
    assert api_foreign.create_calls == 0

    api_prior_write = _Base403CreateApi(
        list_fn=lambda **kw: SimpleNamespace(datasets=[], next_page_token=""),
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=api_prior_write))
    assert _sdk("create_dataset", {**row, "create_dataset_write_unknown": True}) == {
        "unavailable": "kaggle_create_dataset_precheck_unavailable:status_403",
        "precheck_only": True,
    }
    assert api_prior_write.create_calls == 0
    assert _sdk("create_dataset", {**row, "allow_precheck_403_absent": False}) == {
        "unavailable": "kaggle_create_dataset_precheck_unavailable:status_403",
        "precheck_only": True,
    }
    assert api_prior_write.create_calls == 0


def test_dataset_wait_recovers_from_precheck_403_and_guards_post_create_403(tmp_path, monkeypatch):
    if RESEARCH_HOST.is_dir():
        monkeypatch.syspath_prepend(str(RESEARCH_HOST / "src"))
    monkeypatch.setattr(kaggle_account.time, "sleep", lambda _s: None)

    class _RealSdkStatusDatasetPlatform(MockKaggle):
        def __init__(self):
            super().__init__()
            self.create_calls = 0
            self.remote_state = "absent_403"  # absent_403 -> indexing_403 -> ready

        def _sdk_dataset_status(self, row):
            state = self.remote_state
            if state == "ready":
                fake_api = SimpleNamespace(
                    CONFIG_NAME_USER="username",
                    get_config_value=lambda _k: row["account"],
                    dataset_status=lambda _ref: "ready",
                )
            else:
                fake_api = SimpleNamespace(
                    CONFIG_NAME_USER="username",
                    get_config_value=lambda _k: row["account"],
                    dataset_status=lambda _ref: (_ for _ in ()).throw(_FakeHTTPError(403, "forbidden")),
                    dataset_list_with_response=lambda **kw: SimpleNamespace(datasets=[], next_page_token=""),
                )
            monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=fake_api))
            res = _sdk("dataset_status", {**row, "expected_owner": row["account"]})
            if res.get("unavailable"):
                raise PlatformUnavailable(res["unavailable"])
            return res

        def call(self, operation, row):
            self.calls.append((operation, row.get("id")))
            if operation == "create_dataset":
                self.create_calls += 1
                if self.create_calls == 1:
                    raise PlatformUnavailable(
                        "kaggle_create_dataset_precheck_unavailable:status_403",
                        precheck_only=True,
                    )
                self.remote_state = "indexing_403"
                return {"created": True}
            if operation == "dataset_status":
                return self._sdk_dataset_status(row)
            return super().call(operation, row)

    plat = _RealSdkStatusDatasetPlatform()
    bridge, run, queued, clock = _setup_type_c_bridge(tmp_path / "ds_403_recover", monkeypatch, plat)
    bridge.tick()  # queued -> dataset_wait
    bridge.tick()  # attempt 1 fails in precheck (precheck_only=True -> create_dataset_write_unknown=False)
    item = bridge.submission_status()["items"][0]
    assert item["phase"] == "dataset_wait"
    assert item["create_dataset_attempts"] == 1
    assert item["create_dataset_write_unknown"] is False
    assert "kaggle_create_dataset_precheck_unavailable:status_403" in item["last_create_dataset_error"]
    assert "dataset_confirmed" not in item

    # Before backoff elapses: dataset_status gets 403 + list empty -> returns absent (NOT ambiguous deadlock!), waits for backoff
    clock[0] += CREATE_DATASET_RETRY_BASE_SEC - 1.0
    bridge.tick()
    item = bridge.submission_status()["items"][0]
    assert plat.create_calls == 1
    assert "last_poll_error" not in item

    # After backoff elapses: dataset_status returns absent -> retries create_dataset (attempt 2) -> succeeds & sets dataset_confirmed!
    clock[0] += 2.0
    bridge.tick()
    item = bridge.submission_status()["items"][0]
    assert plat.create_calls == 2
    assert item["create_dataset_attempts"] == 2
    assert item["dataset_confirmed"] is not None
    assert "last_create_dataset_error" not in item

    # Post-create brief 403 indexing lag: dataset_status MUST treat 403+empty as ambiguous & NEVER duplicate-create!
    clock[0] += 300.0
    bridge.tick()
    item = bridge.submission_status()["items"][0]
    assert plat.create_calls == 2
    assert item["phase"] == "dataset_wait"
    assert "kaggle_dataset_probe_ambiguous:status_403" in item["last_poll_error_detail"]

    # Once remote indexing finishes and returns ready -> advances cleanly to kernel_wait!
    plat.remote_state = "ready"
    bridge.tick()
    item = bridge.submission_status()["items"][0]
    assert plat.create_calls == 2
    assert item["phase"] == "kernel_wait"

    # Also verify SIGKILL / timeout mid-upload after a prior precheck failure persists write_unknown=True and stays fail-closed!
    class _CrashOnSecondCreatePlatform(_RealSdkStatusDatasetPlatform):
        def call(self, operation, row):
            if operation == "create_dataset":
                self.create_calls += 1
                if self.create_calls == 1:
                    raise PlatformUnavailable(
                        "kaggle_create_dataset_precheck_unavailable:status_403",
                        precheck_only=True,
                    )
                raise BaseException("simulated_sigkill_mid_upload")
            return super().call(operation, row)

    plat_crash = _CrashOnSecondCreatePlatform()
    bridge_c, run_c, queued_c, clock_c = _setup_type_c_bridge(tmp_path / "ds_403_crash", monkeypatch, plat_crash)
    bridge_c.tick()  # queued -> dataset_wait
    bridge_c.tick()  # attempt 1 fails in precheck
    clock_c[0] += CREATE_DATASET_RETRY_BASE_SEC + 1.0
    with pytest.raises(BaseException, match="simulated_sigkill_mid_upload"):
        bridge_c.tick()  # attempt 2 sets create_dataset_write_unknown=True on disk before crashing mid-upload
    persisted = read_object(run_c / "kaggle-outbox/items" / f"{queued_c['id']}.json", "item")
    assert persisted["create_dataset_attempts"] == 2
    assert persisted["create_dataset_write_unknown"] is True
    assert "last_create_dataset_error" not in persisted

    # Restart after mid-upload crash: 403 + empty list MUST fail-closed as ambiguous (NO 3rd blind create!)
    clock_c[0] += 600.0
    restarted = KaggleBridge(run_c, bridge_c.binding, plat_crash, clock=lambda: clock_c[0])
    restarted.tick()
    assert plat_crash.create_calls == 2
    crashed_item = restarted.submission_status()["items"][0]
    assert crashed_item["phase"] == "dataset_wait"
    assert "kaggle_dataset_probe_ambiguous:status_403" in crashed_item["last_poll_error_detail"]


def test_codex_review_item144_cross_attempt_unknown_write_and_precheck_exists_persistence(tmp_path, monkeypatch):
    from requests.exceptions import HTTPError

    if RESEARCH_HOST.is_dir():
        monkeypatch.syspath_prepend(str(RESEARCH_HOST / "src"))
    monkeypatch.setattr(kaggle_account.time, "sleep", lambda _s: None)

    def _http_err(code):
        err = HTTPError(f"{code} Client Error")
        err.response = SimpleNamespace(status_code=code, text="")
        return err

    class _ReplayPlatform(MockKaggle):
        def __init__(self, *, create_modes, status_modes):
            super().__init__()
            self.create_modes = list(create_modes)
            self.status_modes = list(status_modes)
            self.post_count = 0

        def _make_api(self, row, mode):
            ref = row["dataset_ref"]
            account = row["account"]
            parent = self

            class _Api:
                CONFIG_NAME_USER = "username"

                def get_config_value(self, _k):
                    return account

                def dataset_status(self, _ref):
                    if mode == "ready":
                        return "ready"
                    if mode.startswith("404"):
                        raise _http_err(404)
                    raise _http_err(403)

                def dataset_list_with_response(self, **kw):
                    if mode.endswith("list_500"):
                        raise _http_err(500)
                    if mode.endswith("found_888"):
                        return SimpleNamespace(datasets=[SimpleNamespace(ref=ref, id=888)], next_page_token="")
                    return SimpleNamespace(datasets=[], next_page_token="")

                def dataset_create_new(self, folder, **_kw):
                    found = True
                    try:
                        self.dataset_status(ref)
                    except HTTPError:
                        found = False
                    if found:
                        return SimpleNamespace(error="already exists")
                    parent.post_count += 1
                    if mode.endswith("post_timeout"):
                        raise TimeoutError("CreateDataset POST timed out")
                    return SimpleNamespace(ref=ref, url="", status="ok", error=None, invalid_tags=[])

            return _Api()

        def call(self, operation, row):
            self.calls.append((operation, row.get("id")))
            if operation == "create_dataset":
                mode = self.create_modes.pop(0) if len(self.create_modes) > 1 else self.create_modes[0]
                monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=self._make_api(row, mode)))
                res = _sdk("create_dataset", {**row, "expected_owner": row["account"]})
                if res.get("unavailable"):
                    raise PlatformUnavailable(res["unavailable"], precheck_only=bool(res.get("precheck_only")))
                return res
            if operation == "dataset_status":
                mode = self.status_modes.pop(0) if len(self.status_modes) > 1 else self.status_modes[0]
                monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=self._make_api(row, mode)))
                res = _sdk("dataset_status", {**row, "expected_owner": row["account"]})
                if res.get("unavailable"):
                    raise PlatformUnavailable(res["unavailable"])
                return res
            return super().call(operation, row)

    # Critical #1 Path A: Attempt 1 POST times out -> poll 404 empty -> Attempt 2 precheck 403 empty => MUST NOT send 2nd POST!
    plat_a = _ReplayPlatform(
        create_modes=["403_empty_post_timeout", "403_empty"],
        status_modes=["404_empty"],
    )
    bridge_a, _run_a, _q_a, clock_a = _setup_type_c_bridge(tmp_path / "crit1_a", monkeypatch, plat_a)
    bridge_a.tick()  # queued -> dataset_wait
    bridge_a.tick()  # attempt 1: 403+empty passes precheck -> POST #1 times out -> write_unknown=True
    assert plat_a.post_count == 1
    item_a = bridge_a.submission_status()["items"][0]
    assert item_a["create_dataset_write_unknown"] is True

    clock_a[0] += CREATE_DATASET_RETRY_BASE_SEC + 1.0
    bridge_a.tick()  # poll 404+empty -> triggers attempt 2 -> allow_precheck_403_absent=False -> 403+empty BLOCKED!
    assert plat_a.post_count == 1  # Strictly NO 2nd CreateDataset POST!
    item_a = bridge_a.submission_status()["items"][0]
    assert item_a["create_dataset_attempts"] == 2
    assert item_a["create_dataset_write_unknown"] is True
    assert "kaggle_create_dataset_precheck_unavailable:status_403" in item_a["last_create_dataset_error"]

    # Critical #1 Path B: Attempt 1 POST times out -> poll 404 empty -> Attempt 2 precheck list 500 ->
    #                     Attempt 3 poll 403 empty => MUST STAY blocked (create_dataset_write_unknown remains True)!
    plat_b = _ReplayPlatform(
        create_modes=["403_empty_post_timeout", "403_list_500", "403_empty"],
        status_modes=["404_empty", "403_empty"],
    )
    bridge_b, _run_b, _q_b, clock_b = _setup_type_c_bridge(tmp_path / "crit1_b", monkeypatch, plat_b)
    bridge_b.tick()  # queued -> dataset_wait
    bridge_b.tick()  # attempt 1: POST #1 times out
    assert plat_b.post_count == 1

    clock_b[0] += CREATE_DATASET_RETRY_BASE_SEC + 1.0
    bridge_b.tick()  # poll 404+empty -> attempt 2 fails in precheck with list 500 (overwrites last_create_dataset_error!)
    assert plat_b.post_count == 1
    item_b = bridge_b.submission_status()["items"][0]
    assert item_b["create_dataset_attempts"] == 2
    assert item_b["create_dataset_write_unknown"] is True
    assert "kaggle_create_dataset_precheck_unavailable:status_500" in item_b["last_create_dataset_error"]

    clock_b[0] += CREATE_DATASET_RETRY_BASE_SEC * 2 + 1.0
    bridge_b.tick()  # poll 403+empty -> MUST stay ambiguous, NEVER issue attempt 3 / 2nd POST!
    assert plat_b.post_count == 1
    item_b = bridge_b.submission_status()["items"][0]
    assert item_b["create_dataset_attempts"] == 2
    assert "kaggle_dataset_probe_ambiguous:status_403" in item_b["last_poll_error_detail"]

    # Critical #2: Attempt 1 precheck 403 + owner list found (id=888) -> persists dataset_confirmed & dataset_id ->
    #              subsequent 404 + empty list NEVER issues CreateDataset, then ready advances to kernel_wait!
    plat_c = _ReplayPlatform(
        create_modes=["403_found_888"],
        status_modes=["404_empty", "404_empty", "ready"],
    )
    bridge_c, run_c, q_c, clock_c = _setup_type_c_bridge(tmp_path / "crit2_exists", monkeypatch, plat_c)
    bridge_c.tick()  # queued -> dataset_wait
    bridge_c.tick()  # attempt 1 precheck finds ref + id=888 -> persists dataset_confirmed & dataset_id, 0 POST!
    assert plat_c.post_count == 0
    item_c = bridge_c.submission_status()["items"][0]
    assert item_c["phase"] == "dataset_wait"
    assert item_c["dataset_confirmed"] is not None
    assert item_c["dataset_id"] == 888

    # Subsequent 404 + empty list well past backoff MUST NOT trigger CreateDataset!
    clock_c[0] += 300.0
    bridge_c.tick()
    assert plat_c.post_count == 0
    assert bridge_c.submission_status()["items"][0]["phase"] == "dataset_wait"

    # Once status turns ready -> advances cleanly to kernel_wait with ZERO CreateDataset POSTs!
    bridge_c.tick()
    assert plat_c.post_count == 0
    assert bridge_c.submission_status()["items"][0]["phase"] == "kernel_wait"


def test_real_kaggle_sdk_subprocess_json_replay_403_precheck(tmp_path, monkeypatch):
    """Offline replay through real KaggleProcess._invoke JSON pipe and real KaggleApi.dataset_create_new."""
    venv_py = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/.venv/bin/python")
    sdk_python = venv_py if venv_py.is_file() else Path(sys.executable)
    probe = subprocess.run(
        [str(sdk_python), "-c", "import kaggle, kagglesdk"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if probe.returncode != 0:
        pytest.skip("kaggle/kagglesdk not installed in available Python")

    # Prepare valid minimal dataset folder for real KaggleApi.dataset_create_new
    ds_dir = tmp_path / "dataset"
    ds_dir.mkdir()
    (ds_dir / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "id": "lilac1996/gen2-real-sdk-replay-assets",
                "title": "gen2-real-sdk-replay-assets",
                "licenses": [{"name": "CC0-1.0"}],
            }
        ),
        encoding="utf-8",
    )
    (ds_dir / "weights.bin").write_bytes(b"ok")

    # Build a fake account file + token under tmp_path (bypassing private_file root check for TMPDIR portability)
    token_file = tmp_path / "lilac1996.token"
    token_file.write_text("KGAT_offline_replay_dummy\n", encoding="utf-8")
    token_file.chmod(0o600)
    accounts_file = tmp_path / "accounts.json"
    accounts_file.write_text(
        json.dumps({"accounts": {"lilac1996": {"owner": "lilac1996", "token_file": str(token_file)}}}),
        encoding="utf-8",
    )
    accounts_file.chmod(0o600)

    monkeypatch.setattr(kaggle_account, "gpu16_only", lambda: None)
    monkeypatch.setattr(kaggle_account, "private_file", lambda p: Path(p))

    # Offline harness wrapper that executes the exact KaggleProcess._invoke command inside sdk_python,
    # patching only network calls on real KaggleApi (ZERO real HTTP / Session.send!).
    counter_file = tmp_path / "rpc_count.txt"
    scenario_file = tmp_path / "scenario.txt"
    harness_snippet = f"""
import contextlib, json, sys, time
from pathlib import Path
from types import SimpleNamespace
import requests
from requests.exceptions import HTTPError, ReadTimeout

# Hard block any real network traffic BEFORE importing kaggle (which auto-calls authenticate())
def _forbid_network(*a, **kw):
    raise AssertionError("real network call forbidden in offline replay")
requests.Session.send = _forbid_network
time.sleep = lambda _s: None

with contextlib.redirect_stdout(sys.stderr):
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.datasets.types.dataset_api_service import (
        ApiCreateDatasetResponse,
        ApiDataset,
        ApiListDatasetsResponse,
    )
    import kaggle

scenario = Path({str(scenario_file)!r}).read_text().strip()
counter = Path({str(counter_file)!r})

class _OfflineClient:
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False
    @property
    def datasets(self):
        return self
    @property
    def dataset_api_client(self):
        return self
    def get_dataset_status(self, req):
        err = HTTPError("403 Client Error: Forbidden")
        err.response = SimpleNamespace(
            status_code=403,
            text='{{"error":{{"code":403,"message":"Permission denied","status":"PERMISSION_DENIED"}}}}',
        )
        raise err
    def list_datasets(self, req):
        if scenario == "list_timeout":
            raise ReadTimeout("simulated list timeout")
        resp = ApiListDatasetsResponse()
        if scenario == "list_found":
            ds = ApiDataset()
            ds.ref = "lilac1996/gen2-real-sdk-replay-assets"
            ds.id = 888
            resp.datasets = [ds]
        else:
            resp.datasets = []
        resp.next_page_token = ""
        return resp
    def create_dataset(self, req):
        n = int(counter.read_text()) if counter.exists() else 0
        counter.write_text(str(n + 1))
        resp = ApiCreateDatasetResponse()
        resp.ref = "lilac1996/gen2-real-sdk-replay-assets"
        resp.status = "ok"
        resp.error = ""
        return resp

api_obj = KaggleApi()
api_obj.config_values[api_obj.CONFIG_NAME_USER] = "lilac1996"
api_obj.build_kaggle_client = lambda: _OfflineClient()
api_obj.upload_files = lambda *a, **kw: None
kaggle.api = api_obj
"""

    def offline_runner(cmd, **kwargs):
        # Inject offline KaggleApi stub right before runpy.run_module in the exact _invoke bootstrap
        patched = list(cmd)
        assert patched[3] == "-c"
        bootstrap = patched[4]
        inject_at = '; runpy.run_module("integrations.gen2_ops.kaggle_account", run_name="__main__")'
        assert inject_at in bootstrap
        patched[4] = bootstrap.replace(
            inject_at,
            "\n" + harness_snippet + '\nrunpy.run_module("integrations.gen2_ops.kaggle_account", run_name="__main__")',
        )
        return subprocess.run(patched, **kwargs)

    proc = KaggleProcess(
        python=sdk_python,
        research_host=RESEARCH_HOST,
        accounts_file=accounts_file,
        outbox=tmp_path / "outbox",
        runner=offline_runner,
    )
    base_row = {
        "account": "lilac1996",
        "competition": "name-that-llm",
        "dataset_dir": str(ds_dir),
        "dataset_ref": "lilac1996/gen2-real-sdk-replay-assets",
    }

    # 1) 403 + empty owner list (first attempt) -> real KaggleApi.dataset_create_new creates once -> {"created": True}
    counter_file.write_text("0")
    scenario_file.write_text("list_empty")
    res_ok = proc.call("create_dataset", {**base_row, "allow_precheck_403_absent": True})
    assert res_ok == {"created": True}
    assert int(counter_file.read_text()) == 1

    # 2) 403 + real list ReadTimeout -> preserves ReadTimeout (NOT status_403!), precheck_only=True, 0 RPC
    counter_file.write_text("0")
    scenario_file.write_text("list_timeout")
    with pytest.raises(PlatformUnavailable) as exc_info:
        proc.call("create_dataset", {**base_row, "allow_precheck_403_absent": True})
    assert str(exc_info.value) == "kaggle_create_dataset_precheck_unavailable:ReadTimeout"
    assert exc_info.value.precheck_only is True
    assert int(counter_file.read_text()) == 0

    # 3) 403 + owner list found (id=888) -> returns positive confirmation + dataset_id=888, 0 RPC
    counter_file.write_text("0")
    scenario_file.write_text("list_found")
    res_found = proc.call("create_dataset", {**base_row, "allow_precheck_403_absent": True})
    assert res_found == {"created": False, "exists": True, "dataset_confirmed": True, "dataset_id": 888}
    assert int(counter_file.read_text()) == 0

    # 4) 403 + empty owner list when allow_precheck_403_absent=False -> fail-closed, precheck_only=True, 0 RPC
    counter_file.write_text("0")
    scenario_file.write_text("list_empty")
    with pytest.raises(PlatformUnavailable) as exc_blocked:
        proc.call("create_dataset", {**base_row, "allow_precheck_403_absent": False})
    assert str(exc_blocked.value) == "kaggle_create_dataset_precheck_unavailable:status_403"
    assert exc_blocked.value.precheck_only is True
    assert int(counter_file.read_text()) == 0
