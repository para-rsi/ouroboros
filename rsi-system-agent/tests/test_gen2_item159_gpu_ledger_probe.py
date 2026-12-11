"""Regression tests for Item #159: gen2_run GpuLedger wiring + gpu.probe socket handling."""

from __future__ import annotations

import json
from pathlib import Path
import socket
import tempfile
import threading
import time
from types import SimpleNamespace

import pytest

from integrations.gen2_ops.gpu_ledger import GpuLedger as LegacyOpsGpuLedger
from integrations.gen2_thin import cli
from integrations.gen2_thin._gpu import GpuContract as ThinGpuContract
from integrations.gen2_thin._gpu import GpuLedger as ThinGpuLedger
from integrations.gen2_thin.gpu_runner import GpuJobRunner
from integrations.gen2_thin.service import Host, HostSocket
from scripts import gen2_run
from tests.test_gen2_gpu_runner import _FakeDocker, _card


def test_gen2_run_uses_canonical_thin_gpu_ledger_and_rejects_legacy_ledger(tmp_path: Path) -> None:
    """gen2_run must bind gen2_thin._gpu.GpuLedger (not gen2_ops.gpu_ledger.GpuLedger)."""
    assert gen2_run.GpuLedger is ThinGpuLedger
    assert gen2_run.GpuContract is ThinGpuContract

    # Real instance constructed via gen2_run.GpuLedger has full borrow-slot + reservation API.
    sched = tmp_path / "sched.json"
    ledger = gen2_run.GpuLedger(sched)
    active_res, borrow_slots = ledger.snapshot()
    assert active_res == [] and borrow_slots == []
    assert ledger.reap_stale_borrow_slots(lambda _h, _c: True, budget_sec=1.0) == 0

    # Passing the legacy gen2_ops.gpu_ledger.GpuLedger into GpuJobRunner must fail fast on probe/submit.
    legacy = LegacyOpsGpuLedger(tmp_path / "legacy.json")
    run_dir = tmp_path / "run"
    priv_dir = tmp_path / "priv"
    (run_dir / "work").mkdir(parents=True)
    priv_dir.mkdir(parents=True)

    runner = GpuJobRunner(run_dir, priv_dir, enabled=True, ledger=legacy, local_host="gpu16")
    with pytest.raises(TypeError, match="snapshot"):
        runner.probe(hosts=["gpu16"], enforce_shared=False)
    with pytest.raises(TypeError, match="reap_stale_borrow_slots"):
        runner.submit({"need_gb": 8.0, "hosts": ["gpu16"], "cmd": ["true"]})


def test_gpu_probe_and_gpu_run_e2e_over_host_socket_with_real_gen2_run_ledger(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """Real gen2_run.GpuLedger + HostSocket E2E: gpu probe --table and gpu run succeed with 0 residual slots."""
    run_dir = tmp_path / "run"
    priv_dir = tmp_path / "priv"
    (run_dir / "work").mkdir(parents=True)
    priv_dir.mkdir(parents=True)
    sched_path = tmp_path / "sched.json"

    ledger = gen2_run.GpuLedger(sched_path)
    c_idle = _card("gpu16", 0, "GPU-idle-159", used_mib=10, free_mib=81900, util_pct=0, processes=())
    fake_docker = _FakeDocker("gpu16", [{"rc": 0, "log": "cuda_ok=True\n"}])

    dummy_evals = SimpleNamespace(rows=lambda: [])
    dummy_submit = SimpleNamespace(bridge=None, status=lambda: {})
    dummy_assets = SimpleNamespace(mounts=lambda: {})

    host = Host(
        run_dir,
        priv_dir,
        dummy_evals,
        dummy_submit,
        dummy_assets,
        time.time() + 600,
        1,
        live=True,
        gpu_borrow_mode="cpu_dynamic_borrow",
        gpu_borrow_allow_idle_serving=True,
    )
    host.gpu_runner.configure_runtime(
        enabled=True,
        default_allow_idle_serving=True,
        ledger=ledger,
    )
    host.gpu_runner._local_host = "gpu16"
    host.gpu_runner._probe_host_fn = lambda h, **kw: {
        "host": h,
        "ok": True,
        "error": None,
        "cards": [c_idle] if h == "gpu16" else [],
    }
    host.gpu_runner._docker_factory = lambda h, _i, _p: fake_docker
    host.gpu_runner.sleep = lambda _: None

    sock_path = tmp_path / "host.sock"
    srv = HostSocket(sock_path, host)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # 1. `rsi gpu probe --mem-gib 12 --table` returns valid table (no JSONDecodeError).
        rc_table = cli.main(
            ["gpu", "probe", "--mem-gib", "12", "--hosts", "gpu16", "--table"],
            sock_path=str(sock_path),
        )
        assert rc_table == 0
        table_out = capsys.readouterr().out
        assert "gpu16" in table_out
        assert "GPU-idle-159" in table_out or "empty" in table_out

        # 2. JSON probe over socket returns ok=True and recommended card.
        probe_res = cli.call("gpu.probe", {"need_gb": 12.0, "hosts": ["gpu16"]}, path=str(sock_path))
        assert probe_res["ok"] is True
        assert probe_res["recommended"]["gpu_uuid"] == "GPU-idle-159"

        # 3. `rsi gpu run` executes reap_stale_borrow_slots + reserve + run + release cleanly.
        rc_run = cli.main(
            ["gpu", "run", "--mem-gib", "12", "--hosts", "gpu16", "--", "python3", "-c", "print('cuda_ok=True')"],
            sock_path=str(sock_path),
        )
        assert rc_run == 0
        run_out = capsys.readouterr().out
        assert "cuda_ok=True" in run_out

        # 4. Real GpuLedger file has 0 residual borrow slots and 0 active reservations.
        active_res, borrow_slots = ledger.snapshot()
        assert active_res == []
        assert borrow_slots == []
    finally:
        host.gpu_runner.close()
        srv.shutdown()
        srv.server_close()


def test_host_socket_unexpected_exception_returns_structured_500_and_cli_handles_eof(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """Unexpected handler exceptions (e.g. AttributeError) must return 500 JSON, never empty EOF."""
    run_dir = tmp_path / "run"
    priv_dir = tmp_path / "priv"
    (run_dir / "work").mkdir(parents=True)
    priv_dir.mkdir(parents=True)

    dummy_evals = SimpleNamespace(rows=lambda: [])
    dummy_submit = SimpleNamespace(bridge=None, status=lambda: {})
    dummy_assets = SimpleNamespace(mounts=lambda: {})
    host = Host(run_dir, priv_dir, dummy_evals, dummy_submit, dummy_assets, time.time() + 600, 1, live=True)
    host.gpu_runner.configure_runtime(enabled=True, ledger=gen2_run.GpuLedger(tmp_path / "sched.json"))

    def _boom(*_args, **_kwargs):
        raise AttributeError("simulated missing ledger method")

    host.gpu_runner.probe = _boom

    sock_path = tmp_path / "host.sock"
    srv = HostSocket(sock_path, host)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # JSON-line socket call returns structured 500 error (no JSONDecodeError).
        res = cli.call("gpu.probe", {}, path=str(sock_path), raise_on_error=False)
        assert res["ok"] is False
        assert res["error_code"] == "internal_error"
        assert res["http_status"] == 500
        assert res["message"] == "AttributeError"
        assert host.errors["gpu.probe:AttributeError"] == 1

        # HTTP-over-socket GET /v1/gpu/probe also returns 500 JSON cleanly.
        with socket.socket(socket.AF_UNIX) as s:
            s.settimeout(5)
            s.connect(str(sock_path))
            s.sendall(b"GET /v1/gpu/probe HTTP/1.1\r\nHost: localhost\r\n\r\n")
            raw = b""
            while True:
                chunk = s.recv(4096)
                if not chunk:
                    break
                raw += chunk
        header, _, body = raw.partition(b"\r\n\r\n")
        assert b"500 Internal Server Error" in header
        body_doc = json.loads(body.decode("utf-8"))
        assert body_doc["ok"] is False
        assert body_doc["error_code"] == "internal_error"
        assert body_doc["http_status"] == 500
    finally:
        host.gpu_runner.close()
        srv.shutdown()
        srv.server_close()

    # If a peer socket closes immediately with 0 bytes, cli.main reports structured host_socket_error.
    eof_sock = tmp_path / "eof.sock"
    srv_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv_sock.bind(str(eof_sock))
    srv_sock.listen(1)

    def _accept_and_close():
        conn, _ = srv_sock.accept()
        with conn:
            conn.recv(4096)

    eof_th = threading.Thread(target=_accept_and_close, daemon=True)
    eof_th.start()
    try:
        rc = cli.main(["gpu", "probe", "--table"], sock_path=str(eof_sock))
        assert rc == 1
        err_doc = json.loads(capsys.readouterr().out.strip())
        assert err_doc["ok"] is False
        assert err_doc["error_code"] == "host_socket_error"
        assert "empty response" in err_doc["message"]
    finally:
        eof_th.join(timeout=2)
        srv_sock.close()


def test_p1_1_cross_process_borrow_slot_honored_and_preserved_by_legacy_ops_box_probe_and_gpu_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Active borrow_slots block double-allocation across gen2_box_probe, gen2_ops.gpu_ledger, and GpuSwitch."""
    from gen2_harness import gpu_switch as gpu_switch_mod
    from gen2_harness.gpu_switch import Card as SwitchCard
    from gen2_harness.gpu_switch import GpuSwitch, TargetBusy as SwitchTargetBusy
    from integrations.gen2_ops.gpu_ledger import GpuContract as LegacyOpsGpuContract
    from scripts import gen2_box_probe

    # 1. gen2_box_probe must use canonical gen2_thin._gpu.GpuLedger & GpuContract directly.
    assert gen2_box_probe.GpuLedger is ThinGpuLedger
    assert gen2_box_probe.GpuContract is ThinGpuContract

    sched = tmp_path / "sched.json"
    thin = ThinGpuLedger(sched)
    ops = LegacyOpsGpuLedger(sched)

    # 2. Reserve a borrow_slot on gpu16:0 via canonical gen2_thin ledger.
    slot_id, admitted, _ = thin.reserve_borrow_slot(
        host="gpu16",
        gpu_index=0,
        gpu_uuid="GPU-card0",
        job_id="gjob-p1",
        run_id="run-ntl",
        container_name="gen2-borrow-0",
        fresh_usable_mib=40000,
        requested_budget_mib=16000,
        need_mib=12000,
        expires_at=time.time() + 600,
    )
    assert slot_id and admitted == 16000

    card0 = SwitchCard(0, "GPU-card0", "NVIDIA A100-SXM4-80GB", 81920, 81000, 0)
    card1 = SwitchCard(1, "GPU-card1", "NVIDIA A100-SXM4-80GB", 81920, 81000, 0)
    inv = {0: card0, 1: card1}

    # 3. Legacy gen2_ops.gpu_ledger must see card 0 as taken, reject index=0 with SwitchTargetBusy,
    #    allow claiming card 1, and preserve borrow_slots on both claim and release!
    avail = ops.available("gpu16", [card0, card1], LegacyOpsGpuContract(16))
    assert [c.index for c in avail] == [1]

    with pytest.raises(SwitchTargetBusy):
        ops.claim(
            "gpu16", "run-legacy", 1111, time.time() + 600, LegacyOpsGpuContract(16), lambda: inv,
            container_name="legacy-box-0", index=0,
        )

    lease1 = ops.claim(
        "gpu16", "run-legacy", 1111, time.time() + 600, LegacyOpsGpuContract(16), lambda: inv,
        container_name="legacy-box-1",
    )
    assert lease1["gpu_index"] == 1
    _, slots_after_claim = thin.snapshot()
    assert [s["slot_id"] for s in slots_after_claim] == [slot_id]

    ops.bind_container(lease1, "a" * 64)
    assert ops.release_container(lease1, lambda _c: "removed") is True
    _, slots_after_release = thin.snapshot()
    assert [s["slot_id"] for s in slots_after_release] == [slot_id]

    # 4. GpuSwitch (Traffic path) treats borrow_slots as occupied on _reservations, claim_idle, and check_reservations.
    monkeypatch.setattr(gpu_switch_mod, "card_inventory", lambda _root_pid=None: inv)
    leases_dir = tmp_path / "leases"
    with pytest.raises(SwitchTargetBusy):
        with GpuSwitch(0, "gpu16", leases=leases_dir, scheduler=sched, claim_idle=True):
            pass
    with pytest.raises(SwitchTargetBusy):
        with GpuSwitch(0, "gpu16", leases=leases_dir, scheduler=sched, check_reservations=True):
            pass
    # Card 1 is still free and usable by Traffic GpuSwitch; status() must not offer card 0 as available.
    with GpuSwitch(1, "gpu16", leases=leases_dir, scheduler=sched, check_reservations=True) as sw:
        st = sw.status()
        assert 0 not in st["available_free_gpus"]
        assert sw.request("test")["status"] == "no_free_gpu"


def test_p2_3_dedicated_auto_resolve_worker_avoids_host_with_active_borrow_slot(tmp_path: Path) -> None:
    """dedicated auto worker selection must count active borrow_slots so it skips hosts whose only free GPU is borrowed."""
    sched = tmp_path / "sched.json"
    ledger = ThinGpuLedger(sched)
    ledger.reserve_borrow_slot(
        host="gpu52",
        gpu_index=0,
        gpu_uuid="GPU-h100-0",
        job_id="gjob-p23",
        run_id="run-ntl",
        container_name="gen2-borrow-h100",
        fresh_usable_mib=70000,
        requested_budget_mib=20000,
        need_mib=16000,
        expires_at=time.time() + 600,
    )

    inventory = {
        "gpu52": [dict(index=0, model="NVIDIA H100", used_mib=10, free_mib=80000, reserved=False)],
        "gpu81": [dict(index=0, model="NVIDIA A100-SXM4-80GB", used_mib=10, free_mib=80000, reserved=False)],
    }
    chosen = gen2_run.resolve_worker(
        "auto", contract=ThinGpuContract(16), gpu=True, ledger=ledger, probe=lambda: inventory
    )
    assert chosen == "gpu81"

    # If only gpu52 is in inventory, auto-selection must fail cleanly instead of picking gpu52.
    with pytest.raises(ValueError, match="no eligible worker available"):
        gen2_run.resolve_worker(
            "auto", contract=ThinGpuContract(16), gpu=True, ledger=ledger, probe=lambda: {"gpu52": inventory["gpu52"]}
        )


def test_p2_1_cli_call_rejects_invalid_utf8_malformed_json_and_non_dict() -> None:
    """cli.call() must raise OSError on invalid UTF-8, malformed JSON, and non-object JSON payloads."""
    with tempfile.TemporaryDirectory(prefix="g2p21-", dir="/tmp") as sdir:
        sock_root = Path(sdir)
        counter = [0]

        def _serve_once(payload: bytes) -> Path:
            counter[0] += 1
            sp = sock_root / f"s{counter[0]}.sock"
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(sp))
            srv.listen(1)

            def _worker():
                try:
                    conn, _ = srv.accept()
                    with conn:
                        conn.recv(4096)
                        conn.sendall(payload)
                finally:
                    srv.close()

            threading.Thread(target=_worker, daemon=True).start()
            return sp

        # Invalid UTF-8 bytes
        with pytest.raises(OSError, match="invalid JSON"):
            cli.call("status", {}, path=str(_serve_once(b"\xff\xfe\xfd\n")), raise_on_error=False)

        # Malformed JSON
        with pytest.raises(OSError, match="invalid JSON"):
            cli.call("status", {}, path=str(_serve_once(b"{not-json\n")), raise_on_error=False)

        # Valid JSON but not a JSON object (list / int / null / str)
        for bad in (b"[1, 2, 3]\n", b"42\n", b"null\n", b'"hello"\n'):
            with pytest.raises(OSError, match="expected JSON object"):
                cli.call("status", {}, path=str(_serve_once(bad)), raise_on_error=False)


def test_p2_2_cli_cancel_checks_ok_newline_before_error_and_drain_oserror_nonzero(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """P2-2: cancel checks resp.get('ok'), error JSON starts on new line, and drain OSError returns rc!=0."""
    # 1. _send_cancel_with_retry treats structured 500 (ok=False) as failure and retries.
    cancel_resps = iter([
        {"ok": False, "error_code": "internal_error", "http_status": 500},
        {"ok": False, "error_code": "internal_error", "http_status": 500},
        {"ok": False, "error_code": "internal_error", "http_status": 500},
    ])
    monkeypatch.setattr(cli, "call", lambda *_a, **_kw: next(cancel_resps))
    assert cli._send_cancel_with_retry("gjob-500", "/tmp/fake.sock", attempts=3, backoff=0.0) is False

    cancel_resps2 = iter([
        {"ok": False, "error_code": "internal_error", "http_status": 500},
        {"ok": True, "job_id": "gjob-500"},
    ])
    monkeypatch.setattr(cli, "call", lambda *_a, **_kw: next(cancel_resps2))
    assert cli._send_cancel_with_retry("gjob-500", "/tmp/fake.sock", attempts=3, backoff=0.0) is True

    # 2. Poll OSError after non-newline log chunk prints error JSON on its own line.
    seq1 = iter([
        {"ok": True, "job_id": "gjob-nl", "state": "queued"},
        {"ok": True, "job_id": "gjob-nl", "state": "running", "log_chunk": "partial-line", "next_log_offset": 12, "log_eof": False},
    ])

    def _call_poll_err(op, data, path=None, raise_on_error=True):
        try:
            return next(seq1)
        except StopIteration:
            raise OSError("socket reset")

    monkeypatch.setattr(cli, "call", _call_poll_err)
    rc1 = cli._run_and_wait_gpu_job({"need_gb": 5, "cmd": ["true"]}, "/tmp/fake.sock", poll_interval=0.0)
    assert rc1 == 1
    out1 = capsys.readouterr().out
    lines1 = out1.splitlines()
    assert lines1[0] == "partial-line"
    err1 = json.loads(lines1[1])
    assert err1["ok"] is False and err1["error_code"] == "host_socket_error"

    # 3. Drain loop when state=='succeeded' and log_eof=False hits OSError -> must NOT return 0.
    seq2 = iter([
        {"ok": True, "job_id": "gjob-drain", "state": "queued"},
        {"ok": True, "job_id": "gjob-drain", "state": "succeeded", "exit_code": 0, "log_chunk": "head-no-nl", "next_log_offset": 10, "log_eof": False},
    ])

    def _call_drain_err(op, data, path=None, raise_on_error=True):
        try:
            return next(seq2)
        except StopIteration:
            raise OSError("truncated stream")

    monkeypatch.setattr(cli, "call", _call_drain_err)
    rc2 = cli._run_and_wait_gpu_job({"need_gb": 5, "cmd": ["true"]}, "/tmp/fake.sock", poll_interval=0.0)
    assert rc2 == 1
    out2 = capsys.readouterr().out
    lines2 = out2.splitlines()
    assert lines2[0] == "head-no-nl"
    err2 = json.loads(lines2[1])
    assert err2["ok"] is False and err2["error_code"] == "host_socket_error"
    assert "truncated stream" in err2["message"]


def test_p2_4_service_masks_sensitive_paths_on_known_exceptions_preserving_status_codes(tmp_path: Path) -> None:
    """Known exceptions (ValueError/PermissionError) must mask private paths while keeping HTTP 400/403."""
    run_dir = tmp_path / "run"
    priv_dir = tmp_path / "secret-private-dir"
    (run_dir / "work").mkdir(parents=True)
    priv_dir.mkdir(parents=True)

    dummy_evals = SimpleNamespace(rows=lambda: [])
    dummy_submit = SimpleNamespace(bridge=None, status=lambda: {})
    dummy_assets = SimpleNamespace(mounts=lambda: {})
    host = Host(run_dir, priv_dir, dummy_evals, dummy_submit, dummy_assets, time.time() + 600, 1, live=True)

    secret_file = str(priv_dir / "token.json")

    def _dispatch_stub(op, data):
        if op in ("status", "gpu.probe"):
            raise PermissionError(f"cannot read {secret_file}")
        if op in ("inbox.list", "eval.list"):
            raise ValueError(f"bad state under {secret_file}")
        raise AssertionError(op)

    host.dispatch = _dispatch_stub

    with tempfile.TemporaryDirectory(prefix="g2p24-", dir="/tmp") as sdir:
        sock_path = Path(sdir) / "host.sock"
        srv = HostSocket(sock_path, host)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            # 1. JSON-line PermissionError -> 403 + masked path
            res_perm = cli.call("status", {}, path=str(sock_path), raise_on_error=False)
            assert res_perm["ok"] is False
            assert res_perm["http_status"] == 403
            assert str(priv_dir) not in res_perm["message"]
            assert "[host-private]" in res_perm["message"]

            # 2. JSON-line ValueError -> 400 + masked path
            res_val = cli.call("inbox.list", {}, path=str(sock_path), raise_on_error=False)
            assert res_val["ok"] is False
            assert res_val["http_status"] == 400
            assert str(priv_dir) not in res_val["message"]
            assert "[host-private]" in res_val["message"]

            # 3. HTTP-over-socket GET /v1/gpu/probe -> 403 Forbidden + masked path
            with socket.socket(socket.AF_UNIX) as s:
                s.settimeout(5)
                s.connect(str(sock_path))
                s.sendall(b"GET /v1/gpu/probe HTTP/1.1\r\nHost: localhost\r\n\r\n")
                raw = b""
                while chunk := s.recv(4096):
                    raw += chunk
            hdr, _, body = raw.partition(b"\r\n\r\n")
            assert b"403 Forbidden" in hdr
            doc_http = json.loads(body.decode("utf-8"))
            assert doc_http["http_status"] == 403
            assert str(priv_dir) not in doc_http["message"]
            assert "[host-private]" in doc_http["message"]

            # 3b. HTTP-over-socket GET /v1/eval/list -> 400 Bad Request + masked path
            with socket.socket(socket.AF_UNIX) as s:
                s.settimeout(5)
                s.connect(str(sock_path))
                s.sendall(b"GET /v1/eval/list HTTP/1.1\r\nHost: localhost\r\n\r\n")
                raw_val = b""
                while chunk := s.recv(4096):
                    raw_val += chunk
            hdr_val, _, body_val = raw_val.partition(b"\r\n\r\n")
            assert b"400 Bad Request" in hdr_val
            doc_http_val = json.loads(body_val.decode("utf-8"))
            assert doc_http_val["http_status"] == 400
            assert str(priv_dir) not in doc_http_val["message"]
            assert "[host-private]" in doc_http_val["message"]

            # 4. HTTP-over-socket invalid_http_request (400) masks private path too
            def _bad_http_dispatch(_m, _t, _b):
                raise OSError(f"boom in {secret_file}")

            host.http_dispatch = _bad_http_dispatch
            with socket.socket(socket.AF_UNIX) as s:
                s.settimeout(5)
                s.connect(str(sock_path))
                s.sendall(b"GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n")
                raw2 = b""
                while chunk := s.recv(4096):
                    raw2 += chunk
            hdr2, _, body2 = raw2.partition(b"\r\n\r\n")
            assert b"400 Bad Request" in hdr2
            doc_http2 = json.loads(body2.decode("utf-8"))
            assert doc_http2["http_status"] == 400
            assert str(priv_dir) not in doc_http2["message"]
            assert "[host-private]" in doc_http2["message"]
        finally:
            host.gpu_runner.close()
            srv.shutdown()
            srv.server_close()
