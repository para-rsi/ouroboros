"""Concurrency, WAL, account-limit compatibility, and Type C sandbox tests."""

from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from gen2_harness.sandbox import Sandbox, SandboxConfig
from integrations.gen2_ops.kaggle_account import KaggleProcess
from integrations.gen2_ops.kaggle_bridge import PlatformRejected
from integrations.gen2_thin.model_budget import RelayError, RequestBudget
from integrations.gen2_thin.runner import Runner


def _base_budget_spec(*, account="pi-chatgpt-subscription", max_in_flight=8, account_max_in_flight=16):
    return {
        "max_requests": 50000,
        "max_cost_usd": "1000",
        "account": account,
        "account_max_cost_usd": "0",
        "max_in_flight": max_in_flight,
        "account_max_in_flight": account_max_in_flight,
        "pricing": {
            "model": "gpt-6.2-astra",
            "context_window": 272000,
            "max_output_tokens": 32768,
            "input_per_million": "0",
            "output_per_million": "0",
        },
    }


def _stress_worker_process(db_path_str: str, run_id: str, threads: int, iters_per_thread: int, result_queue):
    """Spawned child process: runs N threads hammering reserve/settle/status on shared budget.sqlite."""
    db_path = Path(db_path_str)
    spec = _base_budget_spec(account="shared-sub", max_in_flight=16, account_max_in_flight=32)
    budget = RequestBudget(db_path, run_id, time.time() + 300, **spec)
    errors = []
    completed = 0

    def _thread_job(tid: int) -> int:
        done = 0
        for i in range(iters_per_thread):
            try:
                ticket = budget.reserve(0, "shared-sub")
                if i % 2 == 0:
                    st = budget.status()
                    assert st["terminal"] is None
                budget.settle(ticket, 0)
                done += 1
            except RelayError as exc:
                # Only budget_in_flight could transiently happen if slots fill; never sqlite OperationalError
                if exc.code != "budget_in_flight":
                    errors.append(f"t{tid}:RelayError:{exc.code}")
            except Exception as exc:
                errors.append(f"t{tid}:{type(exc).__name__}:{exc}")
        return done

    with ThreadPoolExecutor(max_workers=threads) as pool:
        futs = [pool.submit(_thread_job, tid) for tid in range(threads)]
        for f in futs:
            completed += f.result()

    final_status = budget.status()
    result_queue.put({
        "run_id": run_id,
        "completed": completed,
        "status_requests": final_status["requests"],
        "errors": errors,
    })


def test_wal_mode_enabled_and_status_does_not_take_write_lock(tmp_path):
    db = tmp_path / "budget.sqlite"
    budget = RequestBudget(db, "run-wal-1", time.time() + 120, **_base_budget_spec())

    conn = sqlite3.connect(db, timeout=5.0, isolation_level=None)
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"

        # Hold an active write lock on the DB from a separate connection.
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("UPDATE run_budget SET terminal=NULL WHERE run=?", ("run-wal-1",))

        # status() uses read_connection() under WAL and MUST NOT block or fail on the active write lock.
        t0 = time.monotonic()
        st = budget.status()
        elapsed = time.monotonic() - t0
        assert st["requests"] == 0
        assert st["terminal"] is None
        assert elapsed < 2.0

        conn.execute("ROLLBACK")
    finally:
        conn.close()


def test_account_budget_in_flight_upgrade_and_cost_protection(tmp_path):
    db = tmp_path / "budget.sqlite"
    # Run 1 persists max_cost=0, max_in_flight=8
    RequestBudget(db, "run-1", time.time() + 120, **_base_budget_spec(account_max_in_flight=8))
    # Run 2 raises account_max_in_flight from 8 -> 16 on same max_cost=0: must succeed & upgrade DB
    RequestBudget(db, "run-2", time.time() + 120, **_base_budget_spec(account_max_in_flight=16))
    conn = sqlite3.connect(db)
    try:
        row = conn.execute(
            "SELECT max_cost, max_in_flight FROM account_budget WHERE name=?",
            ("pi-chatgpt-subscription",),
        ).fetchone()
        assert row == (0, 16)
    finally:
        conn.close()
    # Run 3 with lower account_max_in_flight=8 on same max_cost=0: must also succeed
    RequestBudget(db, "run-3", time.time() + 120, **_base_budget_spec(account_max_in_flight=8))
    # Run 4 changing persisted max_cost: MUST still be rejected
    bad = _base_budget_spec(account_max_in_flight=16)
    bad["account_max_cost_usd"] = "5"
    with pytest.raises(ValueError, match="account budget differs from the persisted account limit"):
        RequestBudget(db, "run-4", time.time() + 120, **bad)


def test_multiprocess_multithread_budget_concurrency_stress(tmp_path):
    db = tmp_path / "budget.sqlite"
    # Pre-initialize DB in WAL mode
    RequestBudget(db, "seed-run", time.time() + 300, **_base_budget_spec(account="shared-sub", max_in_flight=16, account_max_in_flight=32))

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_stress_worker_process, args=(str(db), f"stress-run-{i}", 8, 25, q))
        for i in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0, f"worker process exited with {p.exitcode}"

    results = [q.get(timeout=5) for _ in procs]
    assert len(results) == 2
    for res in results:
        assert res["errors"] == [], f"concurrency errors in {res['run_id']}: {res['errors']}"
        assert res["completed"] == 8 * 25
        assert res["status_requests"] == 8 * 25


def test_runner_watch_tolerates_transient_sqlite_operational_error(tmp_path):
    logs = []
    calls = {"status": 0, "heartbeat": 0}

    class FlakyBudget:
        def status(self):
            calls["status"] += 1
            if calls["status"] == 1:
                raise sqlite3.OperationalError("database is locked")
            return {"terminal": None}

    class FakeProc:
        def __init__(self):
            self.n = 0

        def poll(self):
            self.n += 1
            return 0 if self.n >= 2 else None

    class FakeHost:
        def __init__(self):
            self.deadline = time.time() + 10
            self.budget = FlakyBudget()
            self.subscription = None
            self.activity = "cpu"
            self.private = tmp_path
            self.run = tmp_path

        def action(self):
            return {}

        def heartbeat(self):
            calls["heartbeat"] += 1
            raise sqlite3.OperationalError("database is locked")

        def _append_live_log(self, tag, msg):
            logs.append((tag, msg))

    runner = object.__new__(Runner)
    runner.host = FakeHost()
    runner.tunnel_up = lambda: True
    runner.proc = FakeProc()
    runner.lease = None
    runner.docker = None
    runner.idle = None
    runner.last_gpu_stats = None
    runner._check_extra_restore_receipt = lambda: None
    runner._poll_progress = lambda: None
    runner.native_finished = lambda rc: True

    reason, actions = runner.watch()
    assert reason == "native_finished"
    assert actions == {}
    assert calls["status"] >= 2
    assert calls["heartbeat"] >= 1
    assert any(tag == "WARN" and "budget status" in msg for tag, msg in logs)
    assert any(tag == "WARN" and "heartbeat" in msg for tag, msg in logs)


def test_type_c_stage_allows_home_outbox_in_sandbox(monkeypatch, tmp_path):
    """Verify Sandbox in KaggleProcess.stage() allows staged kernel/assets under $HOME."""
    home_stage = Path.home() / ".local/state/gen2-host"
    home_stage.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pytest-typec-home-", dir=str(home_stage)) as home_tmp:
        root = Path(home_tmp)
        kernel = root / "kernel"
        assets = root / "upload"
        kernel.mkdir()
        assets.mkdir()
        (kernel / "kernel-metadata.json").write_text("{}", encoding="utf-8")
        (assets / "weights.bin").write_bytes(b"ok")
        header = json.dumps({"w": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}).encode()
        weights = assets / "tensor.safetensors"
        weights.write_bytes(len(header).to_bytes(8, "little") + header + b"\x01")
        (root / "mount_assets.py").write_text(
            "import os\nfrom pathlib import Path\n"
            "for asset in Path(os.environ['RSI_MID_ASSET_ROOT']).iterdir():\n"
            "    Path(asset.name).symlink_to(asset)\n",
            encoding="utf-8",
        )

        smoke = tmp_path / "smoke.py"
        smoke.write_text(
            "import argparse, os, pathlib\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument('--bundle'); ap.add_argument('--sample')\n"
            "ap.add_argument('--output'); ap.add_argument('--assets')\n"
            "a = ap.parse_args()\n"
            "assert (pathlib.Path(a.bundle) / 'kernel-metadata.json').is_file()\n"
            "assert (pathlib.Path(a.assets) / 'weights.bin').is_file()\n"
            "assert os.environ['RSI_MID_ASSET_ROOT'] == a.assets\n"
            "assert pathlib.Path('weights.bin').read_bytes() == b'ok'\n"
            "pathlib.Path(a.output).write_text('id,model\\n1,m\\n', encoding='utf-8')\n",
            encoding="utf-8",
        )
        sample = tmp_path / "sample.csv"
        sample.write_text("id\n1\n", encoding="utf-8")

        kp = object.__new__(KaggleProcess)
        kp.outbox = root
        kp._invoke = lambda op, payload, authenticated=False: {
            "kernel_dir": str(kernel),
            "dataset_dir": str(assets),
            "kernel_ref": "test/k",
            "dataset_ref": "test/d",
            "sources": {},
        }

        checked = {}

        class FakeSchema:
            def check(self, output, **kwargs):
                checked["text"] = Path(output).read_text(encoding="utf-8")

        binding = SimpleNamespace(
            root=tmp_path,
            t0=tmp_path,
            task=SimpleNamespace(type_c={"smoke_entrypoint": "smoke.py", "smoke_sample": "sample.csv", "smoke_timeout_seconds": 30}),
            lock=SimpleNamespace(files=[("smoke.py", "x"), ("sample.csv", "y")], verify=lambda: None),
            schema=FakeSchema(),
        )

        prepared = kp.stage({"id": "c1", "filename": "submission.parquet"}, binding)
        assert prepared["kernel_dir"] == str(kernel)
        assert prepared["smoke_checks"] == {
            "static_check": "passed", "candidate_replay": "not_run", "platform_verified": False,
            "companion_assets": {"readable_files": 2, "mapped_safetensors": 1},
        }
        assert checked["text"] == "id,model\n1,m\n"
        weights.write_bytes(b"invalid")
        with pytest.raises(PlatformRejected, match="type_c_staged_smoke_failed"):
            kp.stage({"id": "c1", "filename": "submission.parquet"}, binding)
