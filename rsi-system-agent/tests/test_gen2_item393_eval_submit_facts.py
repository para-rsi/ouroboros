"""Unit tests for Item #393: objective queue facts in EvalQueue.submit() receipts."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "integrations"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from integrations.gen2_thin._host import write_object
from integrations.gen2_thin.assets import Assets
from integrations.gen2_thin.cli import main as cli_main
from integrations.gen2_thin.eval_queue import EvalQueue
from integrations.gen2_thin.platform import Submissions
from integrations.gen2_thin.model_relay import serve
from integrations.gen2_thin.service import Host, HostSocket


def _wait_for(predicate, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("condition timed out")


def test_eval_submit_first_empty_queue_returns_objective_facts(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "cand.py").write_text("v = 1\n", encoding="utf-8")

    release = tmp_path / "release"
    gate = (
        f"import pathlib, time\n"
        f"while not pathlib.Path({str(release)!r}).exists(): time.sleep(0.02)\n"
        f"print('{{\"dev_score\": 0.5}}')\n"
    )
    queue = EvalQueue(
        tmp_path / "host",
        work,
        ("score", 5, 42),
        time.time() + 60,
        [("score", 15, lambda *_: [sys.executable, "-c", gate])],
        concurrency=1,
    )
    try:
        receipt = queue.submit({"artifact": "cand.py", "entry": "cand.py", "note": "first"})
        assert receipt["state"] == "queued"
        assert receipt["deduplicated"] is False
        assert receipt["queued_count"] == 1
        assert receipt["running_count"] == 0
        assert receipt["max_concurrent"] == 1
        assert receipt["last_completed_eval_seconds"] is None
        release.touch()
        _wait_for(lambda: queue.status(receipt["eval_id"])["state"] == "scored")
    finally:
        release.touch()
        queue.close()


def test_eval_submit_counts_running_and_queued_including_deduplicated(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "cand.py").write_text("v = 1\n", encoding="utf-8")

    release = tmp_path / "release"
    gate = (
        f"import pathlib, time\n"
        f"while not pathlib.Path({str(release)!r}).exists(): time.sleep(0.02)\n"
        f"print('{{\"dev_score\": 0.6}}')\n"
    )
    queue = EvalQueue(
        tmp_path / "host",
        work,
        ("score", 5, 42),
        time.time() + 60,
        [("score", 15, lambda *_: [sys.executable, "-c", gate])],
        concurrency=1,
    )
    try:
        r1 = queue.submit({"artifact": "cand.py", "entry": "cand.py", "note": "c1"})
        _wait_for(lambda: queue.status(r1["eval_id"])["state"] == "running")

        (work / "cand.py").write_text("v = 2\n", encoding="utf-8")
        r2 = queue.submit({"artifact": "cand.py", "entry": "cand.py", "note": "c2"})
        assert r2["deduplicated"] is False
        assert r2["running_count"] == 1
        assert r2["queued_count"] == 1
        assert r2["max_concurrent"] == 1
        assert r2["last_completed_eval_seconds"] is None

        (work / "cand.py").write_text("v = 3\n", encoding="utf-8")
        r3 = queue.submit({"artifact": "cand.py", "entry": "cand.py", "note": "c3"})
        assert r3["deduplicated"] is False
        assert r3["running_count"] == 1
        assert r3["queued_count"] == 2
        assert r3["max_concurrent"] == 1
        assert r3["last_completed_eval_seconds"] is None

        # Deduplicated submit reports live queue counts without double-counting.
        r3_dup = queue.submit({"artifact": "cand.py", "entry": "cand.py", "note": "c3-dup"})
        assert r3_dup["deduplicated"] is True
        assert r3_dup["eval_id"] == r3["eval_id"]
        assert r3_dup["state"] == "queued"
        assert r3_dup["running_count"] == 1
        assert r3_dup["queued_count"] == 2
        assert r3_dup["max_concurrent"] == 1
        assert r3_dup["last_completed_eval_seconds"] is None

        release.touch()
        _wait_for(lambda: queue.status(r3["eval_id"])["state"] == "scored")
    finally:
        release.touch()
        queue.close()


def test_eval_submit_last_completed_duration_ignores_failed_cancelled_timeout_and_tracks_latest_scored(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    host = tmp_path / "host"
    eval_dir = host / "eval"
    eval_dir.mkdir(parents=True)

    # Seed historical receipts with mixed terminal states before queue startup.
    write_object(
        eval_dir / "e-scored-older.json",
        {
            "id": "e-scored-older",
            "state": "scored",
            "started_at": 1000.0,
            "finished_at": 1120.5,
            "dev_score": 0.50,
        },
    )
    write_object(
        eval_dir / "e-scored-latest.json",
        {
            "id": "e-scored-latest",
            "state": "scored",
            "started_at": 2000.0,
            "finished_at": 2345.25,
            "dev_score": 0.72,
        },
    )
    # Later failed / cancelled / timeout / incomplete-scored rows must NOT override latest valid scored duration.
    write_object(
        eval_dir / "e-error-newer.json",
        {
            "id": "e-error-newer",
            "state": "error",
            "error": "delivery_failed",
            "started_at": 3000.0,
            "finished_at": 3008.0,
        },
    )
    write_object(
        eval_dir / "e-cancelled-newer.json",
        {
            "id": "e-cancelled-newer",
            "state": "cancelled",
            "error": "cancelled",
            "started_at": 4000.0,
            "finished_at": 4002.0,
        },
    )
    write_object(
        eval_dir / "e-timeout-newer.json",
        {
            "id": "e-timeout-newer",
            "state": "timeout",
            "error": "stage_timeout",
            "started_at": 5000.0,
            "finished_at": 5600.0,
        },
    )
    write_object(
        eval_dir / "e-scored-malformed.json",
        {
            "id": "e-scored-malformed",
            "state": "scored",
            "started_at": 6000.0,
            "finished_at": 5990.0,
        },
    )

    score_cmd = lambda *_: [sys.executable, "-c", "import time; time.sleep(0.15); print('{\"dev_score\": 0.81}')"]
    delivery_cmd = lambda *_: [sys.executable, "-c", "import time; time.sleep(0.05); print('{\"delivery_ready\": true}')"]
    fail_cmd = lambda *_: [sys.executable, "-c", "import sys; sys.exit(1)"]
    mode = {"fail": False}

    def dynamic_score(*args):
        return fail_cmd() if mode["fail"] else score_cmd(*args)

    queue = EvalQueue(
        host,
        work,
        ("score", 5, 42),
        time.time() + 60,
        [("score", 15, dynamic_score), ("delivery", 15, delivery_cmd)],
        concurrency=2,
    )
    try:
        # 1. Submit sees seeded latest valid scored duration (345.25s), ignoring newer error/cancelled/timeout/malformed.
        (work / "cand.py").write_text("v = 10\n", encoding="utf-8")
        r1 = queue.submit({"artifact": "cand.py", "entry": "cand.py", "note": "new-scored"})
        assert r1["max_concurrent"] == 2
        assert r1["queued_count"] == 1
        assert r1["running_count"] == 0
        assert r1["last_completed_eval_seconds"] == 345.25

        _wait_for(lambda: queue.status(r1["eval_id"])["state"] == "scored")
        r1_row = queue.status(r1["eval_id"])
        expected_r1_dur = round(float(r1_row["finished_at"]) - float(r1_row["started_at"]), 3)
        assert expected_r1_dur >= 0.15

        # 2. Submit a failing candidate; its receipt reflects r1's newly measured complete duration.
        mode["fail"] = True
        (work / "cand.py").write_text("v = 11\n", encoding="utf-8")
        r2 = queue.submit({"artifact": "cand.py", "entry": "cand.py", "note": "will-fail"})
        assert r2["last_completed_eval_seconds"] == expected_r1_dur

        _wait_for(lambda: queue.status(r2["eval_id"])["state"] == "error")

        # 3. After r2 fails, next submit MUST still report r1's duration, not r2's failure duration.
        mode["fail"] = False
        (work / "cand.py").write_text("v = 12\n", encoding="utf-8")
        r3 = queue.submit({"artifact": "cand.py", "entry": "cand.py", "note": "after-fail"})
        assert r3["last_completed_eval_seconds"] == expected_r1_dur

        _wait_for(lambda: queue.status(r3["eval_id"])["state"] == "scored")
    finally:
        queue.close()


def test_cli_eval_submit_passes_through_all_queue_fact_fields(tmp_path, capsys):
    run = tmp_path / "run"
    work = run / "work"
    private = tmp_path / "private"
    work.mkdir(parents=True)
    private.mkdir()
    (work / "model.py").write_text("x = 1\n", encoding="utf-8")

    end = time.time() + 60
    score_cmd = lambda *_: [sys.executable, "-c", "import time; time.sleep(0.1); print('{\"dev_score\": 0.91}')"]
    queue = EvalQueue(private / "host", work, ("score", 5, 1), end, [("score", 15, score_cmd)], concurrency=1)
    catalog = tmp_path / "catalog.json"
    write_object(catalog, {"models": [], "datasets": []})
    subs = Submissions(private, queue, end, end, fixture=True)
    host = Host(run, private, queue, subs, Assets(private, "gpu16", {}, catalog), end, 1)

    try:
        with tempfile.TemporaryDirectory(prefix="g2cli-", dir="/tmp") as sdir:
            sock = Path(sdir) / "host.sock"
            with serve(HostSocket(sock, host)):
                rc1 = cli_main(
                    ["eval", "submit", "--artifact", "model.py", "--entry", "model.py", "--note", "cli-1"],
                    sock_path=str(sock),
                )
                assert rc1 == 0
                out1 = json.loads(capsys.readouterr().out)
                assert out1["state"] == "queued"
                assert out1["deduplicated"] is False
                assert out1["queued_count"] == 1
                assert out1["running_count"] == 0
                assert out1["max_concurrent"] == 1
                assert out1["last_completed_eval_seconds"] is None

                _wait_for(lambda: queue.status(out1["eval_id"])["state"] == "scored")

                (work / "model.py").write_text("x = 2\n", encoding="utf-8")
                rc2 = cli_main(
                    ["eval", "submit", "--artifact", "model.py", "--entry", "model.py", "--note", "cli-2"],
                    sock_path=str(sock),
                )
                assert rc2 == 0
                out2 = json.loads(capsys.readouterr().out)
                assert out2["state"] == "queued"
                assert out2["deduplicated"] is False
                assert out2["queued_count"] == 1
                assert out2["running_count"] == 0
                assert out2["max_concurrent"] == 1
                assert isinstance(out2["last_completed_eval_seconds"], float)
                assert out2["last_completed_eval_seconds"] >= 0.05

                _wait_for(lambda: queue.status(out2["eval_id"])["state"] == "scored")
    finally:
        queue.close()
