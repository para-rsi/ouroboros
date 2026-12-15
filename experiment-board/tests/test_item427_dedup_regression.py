"""Item #427 deduplication regression tests (isolated temp dirs & synthetic data only).

Covers:
1. Dual HTTP API routes equivalence and parameter/error handling in board/server.py
   (/api/run/logs vs /api/runs/<id>/logs, /api/run vs /api/runs/<id>,
   /api/launcher/bundle & /api/launcher/bundle/file).
2. Explicit semantic boundaries of file I/O, path containment, secure atomic write,
   and regular-file SHA-256 across board/io_utils.py, launcher/store.py, and parser.py.
3. Finite float parsing parity across bench_ledger/mlebench/parser/benchmarks/lines
   vs strict non-string boundary preserved in gen1_archive._finite_float.
4. Multi-source Darvin line entry unification (boards/*.yaml + competitions/*/MANIFEST.yaml
   + read-only SQLite ledger.sqlite3) and multi-source BenchmarkStore loading.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any, Dict

import pytest

from board import bench_ledger, benchmarks, gen1_archive, lines, mlebench, parser
from board.benchmarks import BenchmarkStore
from board.cache import BoardStateStore
from board.io_utils import (
    atomic_write_json_secure,
    finite_float,
    is_within_root,
    read_json_dict_tolerant,
    read_regular_json_dict,
    sha256_regular_file,
)
from board.launcher import store as launcher_store
from tests.helpers import (
    create_darvin_sqlite_ledger,
    http_json,
    make_isolated_board_config,
    running_board_server,
    write_json,
)

# Explicit independent schema expectation for Darvin board entries (not derived from code under test)
_EXPECTED_DARVIN_BOARD_KEYS = frozenset(
    {
        "slug",
        "subnet_id",
        "title",
        "protocol",
        "direction",
        "online_best",
        "round2_submission",
        "dev_metric",
        "best_score",
        "latest_score",
        "best_candidate_id",
        "candidate_count",
        "binding_count",
        "job_count",
        "succeeded_jobs",
        "active_jobs",
        "failed_jobs",
        "latest_job_status",
        "latest_updated_at",
        "local_results_count",
        "ledger_runs",
    }
)


def _seed_minimal_run(root: Path, run_name: str = "demo_r1_u001") -> Path:
    exp_dir = root / "rsi-sprint" / run_name
    run_dir = exp_dir / "run"
    write_json(
        run_dir / "CONFIG.json",
        {
            "condition": "D",
            "u_enabled": False,
            "started_epoch": 1000.0,
            "inputs": {"p_version": "p5", "m_version": "m3"},
            "selection": {"metric": "heldout_score", "mode": "max"},
            "budget": {"deadline_epoch": 5000.0, "gpu_seconds": 3600},
            "mid_submissions": {"enabled": False, "competition": "demo-comp"},
        },
    )
    write_json(
        run_dir / "STATE.json",
        {
            "iteration": 2,
            "started_epoch": 1000.0,
            "deadline_epoch": 5000.0,
            "best": {"candidate_id": "c_002", "metric": 0.8125},
        },
    )
    events = [
        {"event": "run_start", "ts": 1000.0},
        {"event": "iter_end", "iter": 1, "ts": 1100.0},
        {"event": "iter_end", "iter": 2, "ts": 1200.0},
    ]
    (run_dir / "events.jsonl").write_text(
        "\n".join(json.dumps(ev) for ev in events) + "\n",
        encoding="utf-8",
    )
    (exp_dir / "service.log").write_text("line1\nline2\nline3\n", encoding="utf-8")
    return exp_dir


def test_dual_run_and_logs_api_equivalence_and_errors(tmp_path: Path) -> None:
    _seed_minimal_run(tmp_path, "demo_r1_u001")
    cfg = make_isolated_board_config(tmp_path)
    store = BoardStateStore(
        cfg,
        systemd_discoverer=lambda: [],
        cockpit_fetcher=lambda _u, _t: None,
        clock=lambda: 1500.0,
    )
    run_id = "rsi-sprint--demo_r1_u001"
    with running_board_server(store, cfg.web_dir) as (_srv, base_url, _opener):

        def assert_dual_eq(query_path: str, rest_path: str, expected_status: int) -> Dict[str, Any]:
            st_q, body_q, _ = http_json(base_url, query_path)
            st_p, body_p, _ = http_json(base_url, rest_path)
            assert st_q == expected_status and st_p == expected_status
            assert body_q == body_p
            return body_q

        # 1. Dual logs routes: identical response for source=events&tail=2
        body = assert_dual_eq(
            f"/api/run/logs?id={run_id}&source=events&tail=2",
            f"/api/runs/{run_id}/logs?source=events&tail=2",
            200,
        )
        assert body["run_id"] == run_id and body["source"] == "events" and len(body["lines"]) == 2

        # 2. Invalid tail falls back cleanly to 120 on both routes
        body_fallback = assert_dual_eq(
            f"/api/run/logs?id={run_id}&source=events&tail=abc",
            f"/api/runs/{run_id}/logs?source=events&tail=abc",
            200,
        )
        assert len(body_fallback["lines"]) == 3

        # 3. Invalid log source -> 400 invalid_log_source on both routes
        assert (
            assert_dual_eq(
                f"/api/run/logs?id={run_id}&source=not_a_source",
                f"/api/runs/{run_id}/logs?source=not_a_source",
                400,
            )
            == {"error": "invalid_log_source"}
        )

        # 4. Non-existent run -> 404 run_not_found on both routes
        assert (
            assert_dual_eq(
                "/api/run/logs?id=does-not-exist&source=events",
                "/api/runs/does-not-exist/logs?source=events",
                404,
            )
            == {"error": "run_not_found"}
        )

        # 5. Dual run detail routes: /api/run?id=... vs /api/runs/<id>
        detail = assert_dual_eq(f"/api/run?id={run_id}", f"/api/runs/{run_id}", 200)
        assert detail["run"]["run_id"] == run_id

        # 6. Single-route missing-id & invalid-target negative cases
        for path, expected_status, expected_err in [
            ("/api/run/logs?source=events", 404, "run_not_found"),
            ("/api/run", 404, "run_not_found"),
            ("/api/runs/missing-run-id", 404, "run_not_found"),
            ("/api/launcher/bundle", 400, "invalid_target_id"),
            ("/api/launcher/bundle/file?path=README.md", 400, "invalid_target_id"),
        ]:
            st, err_doc, _ = http_json(base_url, path)
            assert st == expected_status and err_doc == {"error": expected_err}, path


def test_io_utils_and_preserved_reader_semantic_boundaries(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()

    valid_json = root / "valid.json"
    valid_json.write_text('{"k": 1, "name": "ok"}', encoding="utf-8")
    link_json = root / "link.json"
    link_json.symlink_to(valid_json)
    bad_utf8_json = root / "bad_utf8.json"
    bad_utf8_json.write_bytes(b'{"msg": "hi \xff there"}')
    list_json = root / "list.json"
    list_json.write_text("[1, 2, 3]", encoding="utf-8")
    corrupt_json = root / "corrupt.json"
    corrupt_json.write_text("{broken", encoding="utf-8")
    missing_json = root / "missing.json"

    # Tolerant reader: follows symlink, replaces invalid UTF-8, rejects non-dict/corrupt/missing/dir
    assert read_json_dict_tolerant(valid_json) == {"k": 1, "name": "ok"}
    assert read_json_dict_tolerant(link_json) == {"k": 1, "name": "ok"}
    tol_bad = read_json_dict_tolerant(bad_utf8_json)
    assert isinstance(tol_bad, dict) and "\ufffd" in tol_bad["msg"]
    for bad_path in (list_json, corrupt_json, missing_json, root):
        assert read_json_dict_tolerant(bad_path) is None

    # Strict regular reader: rejects symlink AND strictly rejects invalid UTF-8
    assert read_regular_json_dict(valid_json) == {"k": 1, "name": "ok"}
    for bad_path in (link_json, bad_utf8_json, list_json, corrupt_json, missing_json):
        assert read_regular_json_dict(bad_path) is None

    # Preserved boundary: launcher/store._read_json_safe rejects symlink BUT replaces invalid UTF-8
    assert launcher_store._read_json_safe(valid_json) == {"k": 1, "name": "ok"}
    assert launcher_store._read_json_safe(link_json) is None
    store_bad = launcher_store._read_json_safe(bad_utf8_json)
    assert isinstance(store_bad, dict) and "\ufffd" in store_bad["msg"]

    # Preserved boundary: parser.read_json_safe returns (data, err) tuple and accepts list JSON
    data_list, err_list = parser.read_json_safe(str(list_json))
    assert data_list == [1, 2, 3] and err_list is None
    data_bad, err_bad = parser.read_json_safe(str(corrupt_json))
    assert data_bad is None and isinstance(err_bad, str) and err_bad

    # Root containment rejects traversal and escaping symlinks
    escape_link = root / "escape"
    escape_link.symlink_to(outside)
    assert is_within_root(valid_json, root) is True
    assert is_within_root(root, root) is True
    assert is_within_root(root / ".." / "outside" / "x.json", root) is False
    assert is_within_root(escape_link / "secret.json", root) is False

    # Secure atomic write creates 0600 file, replaces atomically, leaves zero temp files
    out_file = root / "nested" / "state.json"
    for payload in ({"v": 1}, {"v": 2, "note": "中文"}):
        atomic_write_json_secure(out_file, payload)
        assert stat.S_IMODE(os.stat(out_file).st_mode) == 0o600
        assert json.loads(out_file.read_text(encoding="utf-8")) == payload
    assert [p.name for p in out_file.parent.iterdir() if p.name != "state.json"] == []

    # Regular-file SHA-256 rejects symlinks and matches hashlib on regular files
    expected_sha = hashlib.sha256(valid_json.read_bytes()).hexdigest()
    assert sha256_regular_file(valid_json) == expected_sha
    for bad_path in (link_json, missing_json, root):
        assert sha256_regular_file(bad_path) is None


def test_finite_float_parity_and_gen1_archive_strict_boundary() -> None:
    parsers = (
        finite_float,
        bench_ledger._finite_float,
        mlebench._finite_float,
        parser._finite_float,
        benchmarks._parse_float,
        lines._finite_float,
    )
    cases = (
        (0, 0.0),
        (-1.5, -1.5),
        (" 0.75 ", 0.75),
        ("-1e-3", -0.001),
        (True, None),
        (False, None),
        (None, None),
        ("", None),
        ("nan", None),
        ("inf", None),
        ("-inf", None),
        (float("nan"), None),
        (float("inf"), None),
        ("none", None),
        ([], None),
        ({}, None),
    )
    for raw, expected in cases:
        for fn in parsers:
            got = fn(raw)
            if expected is None:
                assert got is None, f"{fn.__module__}.{fn.__name__}({raw!r}) -> {got!r}"
            else:
                assert got == pytest.approx(expected), f"{fn.__module__}.{fn.__name__}({raw!r}) -> {got!r}"

    # Preserved boundary: gen1_archive._finite_float strictly rejects string inputs
    assert gen1_archive._finite_float(0.75) == pytest.approx(0.75)
    assert gen1_archive._finite_float("0.75") is None
    assert gen1_archive._finite_float(True) is None


def test_darvin_multi_source_entry_init_and_benchmark_store_sources(tmp_path: Path) -> None:
    # 1. Multi-source Darvin line: boards/*.yaml + competitions/*/MANIFEST.yaml + SQLite ledger
    darvin_repo = tmp_path / "darvin_repo"
    (darvin_repo / "boards").mkdir(parents=True)
    (darvin_repo / "boards" / "ppt322.yaml").write_text(
        "slug: ppt322\nsubnet_id: 322\ntitle: PPT Slide Judge\nprotocol: v2\nscoring:\n  direction: max\n",
        encoding="utf-8",
    )
    (darvin_repo / "competitions" / "action314").mkdir(parents=True)
    (darvin_repo / "competitions" / "action314" / "MANIFEST.yaml").write_text(
        "slug: action314\nsubnet_id: 314\ntitle: Action Recognition\nprotocol: v1\nonline_best:\n  score: 0.88\n  submission_id: sub-314\n  commit: abcdef123456\n",
        encoding="utf-8",
    )
    darvin_runs = tmp_path / "darvin_runs"
    create_darvin_sqlite_ledger(
        darvin_runs / "ppt322_exp1" / "ledger.sqlite3",
        {"slug": "ppt322", "ui_subnet_id": 322, "title": "PPT Slide Judge", "direction": "max"},
        jobs=[
            {"job_id": "j1", "candidate_id": "cand-1", "status": "SUCCEEDED", "final_score": 0.9123, "updated_at": 1700000100.0},
            {"job_id": "j2", "candidate_id": "cand-1", "status": "FAILED", "final_score": 0.4, "updated_at": 1700000050.0},
        ],
    )
    # Third source only present in SQLite (no YAML or MANIFEST)
    create_darvin_sqlite_ledger(
        darvin_runs / "asr277_exp1" / "ledger.sqlite3",
        {"slug": "asr277", "ui_subnet_id": 277, "title": "ASR WER", "direction": "min"},
        jobs=[
            {"job_id": "j3", "candidate_id": "cand-1", "status": "SUCCEEDED", "final_score": 0.125, "updated_at": 1700000200.0},
            {"job_id": "j4", "candidate_id": "cand-1", "status": "SUCCEEDED", "final_score": 0.190, "updated_at": 1700000150.0},
        ],
    )

    out = lines.load_darvin_line(repo_dir=darvin_repo, run_dirs=[str(darvin_runs)])
    by_slug = {b["slug"]: b for b in out["boards"]}
    assert set(by_slug.keys()) == {"ppt322", "action314", "asr277"}

    for slug, entry in by_slug.items():
        assert set(entry.keys()) == _EXPECTED_DARVIN_BOARD_KEYS, slug

    assert by_slug["ppt322"]["best_score"] == pytest.approx(0.9123)
    assert by_slug["ppt322"]["succeeded_jobs"] == 1 and by_slug["ppt322"]["failed_jobs"] == 1
    assert by_slug["action314"]["online_best"]["score"] == pytest.approx(0.88)
    assert by_slug["asr277"]["direction"] == "min"
    assert by_slug["asr277"]["best_score"] == pytest.approx(0.125)

