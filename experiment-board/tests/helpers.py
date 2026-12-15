"""Shared isolated test helpers for experiment-board pytest and unittest suites."""

from __future__ import annotations

import json
import sqlite3
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

from board.config import BoardConfig
from board.server import ExperimentBoardHTTPServer


def write_json(path: Union[str, Path], data: Any, *, indent: Optional[int] = None) -> None:
    """Write UTF-8 JSON to *path*, creating parent directories as needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(data, ensure_ascii=False, indent=indent),
        encoding="utf-8",
    )


def make_isolated_board_config(tmp_root: Union[str, Path], **overrides: Any) -> BoardConfig:
    """Return a BoardConfig fully isolated from host directories, caches, and live network."""
    root = Path(tmp_root)
    params: Dict[str, Any] = {
        "host": "127.0.0.1",
        "port": 0,
        "roots": [str(root)],
        "portfolio_dir": None,
        "egguo_registry_path": None,
        "benchmark_cache_path": None,
        "standings_history_path": None,
        "summary_cache_path": None,
        "harvest_jobs_path": None,
        "harvest_staging_dir": root / "harvest-staging",
        "mlebench_source_dir": None,
        "mlebench_data_dir": None,
        "shared_gpu_sched_path": None,
        "gen2_roots": [],
        "gen2_state_dir": root / "gen2-state",
        "darvin_repo_dir": root / "missing-darvin",
        "darvin_runs_dirs": [],
        "enable_live_kaggle": False,
        "enable_auto_summary": False,
    }
    params.update(overrides)
    return BoardConfig(**params)


def create_darvin_sqlite_ledger(
    db_path: Union[str, Path],
    study: Dict[str, Any],
    *,
    jobs: List[Dict[str, Any]],
    candidates: Optional[List[Dict[str, Any]]] = None,
    bindings: Optional[List[Tuple[str, int, int]]] = None,
    local_results: Optional[List[Tuple[str, str, str]]] = None,
) -> Path:
    """Create a synthetic Darvin ledger.sqlite3 matching the real 5-table schema."""
    p = Path(db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cand_rows = candidates if candidates is not None else [{"id": "cand-1", "role": "candidate"}]
    bind_rows = bindings if bindings is not None else [(cand_rows[0]["id"], 16092, 212)]
    local_rows = local_results if local_results is not None else [(cand_rows[0]["id"], "lr1", "{}")]

    conn = sqlite3.connect(str(p))
    try:
        conn.executescript(
            """
            CREATE TABLE study (id INTEGER PRIMARY KEY, body TEXT NOT NULL);
            CREATE TABLE candidate (id TEXT PRIMARY KEY, body TEXT NOT NULL);
            CREATE TABLE binding (candidate_id TEXT PRIMARY KEY, model_app_id INTEGER, submission_id INTEGER);
            CREATE TABLE job (job_id TEXT PRIMARY KEY, candidate_id TEXT, task_id TEXT, status TEXT, final_score REAL, updated_at REAL);
            CREATE TABLE local_result (candidate_id TEXT, id TEXT, body TEXT);
            """
        )
        conn.execute("INSERT INTO study VALUES (1, ?)", (json.dumps(study),))
        for cand in cand_rows:
            conn.execute("INSERT INTO candidate VALUES (?, ?)", (cand["id"], json.dumps(cand)))
        for b_row in bind_rows:
            conn.execute("INSERT INTO binding VALUES (?, ?, ?)", b_row)
        for j in jobs:
            conn.execute(
                "INSERT INTO job VALUES (?, ?, ?, ?, ?, ?)",
                (
                    j["job_id"],
                    j["candidate_id"],
                    j.get("task_id", "t1"),
                    j["status"],
                    j["final_score"],
                    j["updated_at"],
                ),
            )
        for lr_row in local_rows:
            conn.execute("INSERT INTO local_result VALUES (?, ?, ?)", lr_row)
        conn.commit()
    finally:
        conn.close()
    return p


@contextmanager
def running_board_server(
    store: Any,
    web_dir: Optional[Union[str, Path]] = None,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    poll_interval: float = 0.05,
    setup_fn: Optional[Callable[[ExperimentBoardHTTPServer], None]] = None,
) -> Iterator[Tuple[ExperimentBoardHTTPServer, str, urllib.request.OpenerDirector]]:
    """Run an isolated ExperimentBoardHTTPServer on an ephemeral port and always clean up."""
    srv = ExperimentBoardHTTPServer((host, port), store, web_dir)
    if setup_fn is not None:
        setup_fn(srv)
    th = threading.Thread(
        target=srv.serve_forever,
        kwargs={"poll_interval": poll_interval},
        daemon=True,
    )
    th.start()
    connect_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    base_url = f"http://{connect_host}:{srv.server_address[1]}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        yield srv, base_url, opener
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2)


def http_json(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    body: Optional[Dict[str, Any]] = None,
    raw_body: Optional[bytes] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 10.0,
) -> Tuple[int, Dict[str, Any], Dict[str, str]]:
    """Send a direct (no-proxy) HTTP request and return (status, json_or_raw_dict, lower_headers)."""
    hdrs: Dict[str, str] = dict(headers or {})
    if raw_body is not None:
        data: Optional[bytes] = raw_body
    elif body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    else:
        data = None
    hdrs.setdefault("Accept", "application/json")
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=hdrs, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            resp_hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, json.loads(resp.read().decode("utf-8")), resp_hdrs
    except urllib.error.HTTPError as exc:
        resp_hdrs = {k.lower(): v for k, v in exc.headers.items()}
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw)
        except ValueError:
            payload = {"raw": raw}
        return exc.code, payload, resp_hdrs
