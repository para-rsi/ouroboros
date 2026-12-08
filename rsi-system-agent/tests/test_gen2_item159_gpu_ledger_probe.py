"""Regression tests for Item #159: gen2_run GpuLedger wiring + gpu.probe socket handling."""

from __future__ import annotations

import json
from pathlib import Path
import socket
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
