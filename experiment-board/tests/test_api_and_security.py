"""End-to-end HTTP API, security guards, Gen 1/Gen 2 parsing, archive, and ledger tests."""

from __future__ import annotations

import contextlib
import gzip
import json
import os
import stat
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import pytest

from board.cache import BoardStateStore
from board.config import BoardConfig, is_loopback_host, load_operator_token
from board.gen1 import (
    DETAIL_SCHEMA_VERSION,
    SCHEMA_VERSION,
    DiscoveredRun,
    build_evolution_report,
    detect_deadline_selection_anomalies,
    discover_disk_runs,
    discover_runs,
    group_runs_by_competition,
    open_gen1_archive,
    parse_run_detail,
    parse_run_summary,
    read_log_tail,
    read_research_report,
)
from board.ouroboros import (
    build_unified_delivery_guard,
    classify_gen2_line,
    inspect_gen2_run_bundle,
    load_authoritative_gpu_leases,
    load_gen2_runs,
    parse_gen2_run,
    read_gen2_notes,
    read_gen2_run_bundle_file,
    resolve_gen2_lifecycle,
)
from board.ledger import (
    BenchLedgerStore,
    ExperimentIndex,
    MleBenchCatalog,
    build_bench_ledger_report,
    build_mlebench_report,
)
from board.quota import PhanthyQuotaService
from board.server import create_server
from board.summaries import RunSummaryStore, SummaryStore

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def _write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _make_config(tmp_path: Path, **overrides: Any) -> BoardConfig:
    cache = tmp_path / "cache"
    base = dict(
        host="127.0.0.1",
        port=0,
        roots=[str(tmp_path / "gen1")],
        gen2_roots=[str(tmp_path / "gen2")],
        gen2_state_dir=tmp_path / "gen2_state",
        darvin_repo_dir=tmp_path / "darvin_repo",
        darvin_runs_dirs=[str(tmp_path / "darvin_runs")],
        rsi_research_dir=tmp_path / "rsi_research",
        portfolio_dir=tmp_path / "portfolio",
        competition_memory_dir=tmp_path / "memory",
        egguo_registry_path=tmp_path / "egguo_missing.json",
        benchmark_cache_path=cache / "kaggle_live.json",
        standings_history_path=cache / "history.jsonl",
        summary_cache_path=cache / "comp_summaries.json",
        run_summary_cache_path=cache / "run_summaries.json",
        harvest_jobs_path=cache / "harvest_jobs.json",
        harvest_staging_dir=cache / "harvest-staging",
        launcher_jobs_path=cache / "launcher_jobs.json",
        launcher_plans_path=cache / "launcher_plans.json",
        launcher_views_path=cache / "launcher_views.json",
        launcher_templates_path=cache / "launcher_templates.json",
        launcher_alerts_path=cache / "launcher_alerts.jsonl",
        mlebench_source_dir=tmp_path / "mle_missing",
        mlebench_data_dir=tmp_path / "mle_data_missing",
        bench_ledger_path=tmp_path / "BENCH_LEDGER.jsonl",
        kaggle_pool_path=tmp_path / "pool.json",
        shared_gpu_sched_path=tmp_path / "gpu_sched.json",
        enable_live_kaggle=False,
        enable_auto_summary=False,
        web_dir=WEB_DIR,
    )
    base.update(overrides)
    return BoardConfig(**base)


@contextlib.contextmanager
def _running_server(cfg: BoardConfig, store: BoardStateStore) -> Iterator[Tuple[Any, str]]:
    srv = create_server(cfg, store=store)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield srv, f"http://127.0.0.1:{port}"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)


def _http(
    url: str,
    *,
    method: str = "GET",
    body: Optional[bytes] = None,
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, Dict[str, str], Any]:
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=5.0) as resp:
            raw = resp.read()
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            if hdrs.get("content-encoding") == "gzip":
                raw = gzip.decompress(raw)
            txt = raw.decode("utf-8", errors="replace")
            if "application/json" in hdrs.get("content-type", "") and txt:
                return resp.status, hdrs, json.loads(txt)
            return resp.status, hdrs, txt
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        hdrs = {k.lower(): v for k, v in exc.headers.items()}
        txt = raw.decode("utf-8", errors="replace")
        try:
            return exc.code, hdrs, json.loads(txt)
        except ValueError:
            return exc.code, hdrs, txt


def _seed_gen1_and_gen2(tmp_path: Path) -> Tuple[str, str]:
    run_dir = tmp_path / "gen1" / "rsi-sprint" / "climx_r3_u007" / "run"
    _write_json(
        run_dir / "CONFIG.json",
        {
            "condition": "D",
            "u_enabled": False,
            "started_epoch": 1000.0,
            "inputs": {"p_version": "p5", "m_version": "m3"},
            "selection": {"metric": "heldout_rnnse", "mode": "max"},
            "budget": {"deadline_epoch": 5000.0, "gpu_seconds": 7200},
            "mid_submissions": {"enabled": False, "competition": "climx-main-track"},
        },
    )
    _write_json(
        run_dir / "STATE.json",
        {
            "status": "running",
            "phase": "research",
            "revision": 2,
            "tasks": {"t1": {"status": "running", "family": "neural"}},
            "candidates": [
                {
                    "id": "baseline-0",
                    "return": {
                        "saved_epoch": 1010.0,
                        "evaluation": {"results": {"valid": True, "heldout_rnnse": 0.10}},
                    },
                },
                {
                    "id": "t1:1",
                    "return": {
                        "saved_epoch": 1100.0,
                        "evaluation": {"results": {"valid": True, "heldout_rnnse": 0.12}},
                    },
                },
            ],
            "decisions": {"director-0": {"action": "dispatch", "reason": "start neural"}},
        },
    )
    (run_dir / "events.jsonl").write_text(
        '{"epoch": 1010, "type": "start"}\n{"epoch": 1100, "type": "return"}\n',
        encoding="utf-8",
    )
    res_dir = run_dir / "live" / "research"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "dr-20261129-demo.md").write_text(
        "# Demo Deep Research\n\nFourier neural operators.\n", encoding="utf-8"
    )

    g2_id = "gen2-climx-live-01"
    g2_dir = tmp_path / "gen2" / g2_id
    _write_json(
        g2_dir / "RUN_MANIFEST.json",
        {
            "run_id": g2_id,
            "competition": "climx-main-track",
            "mode": "live",
            "worker": "gpu16",
            "gpus": 1,
            "gpu_indices": [0],
            "pool_routing": {"personal_reserve_credits": 8000, "roles": {}},
        },
    )
    _write_json(
        g2_dir / "LIVE_STATUS.json",
        {"run_id": g2_id, "phase": "research", "updated_at": 1495.0, "elapsed_sec": 320.0},
    )
    _write_json(
        g2_dir / "COST_SUMMARY.json",
        {
            "upstream_mode": "gateway",
            "model": "gpt-6.3-astra",
            "requests": 14,
            "usd_spent": 0.42,
            "pool_routing_stats": {
                "by_pool": {"personal": {"requests": 8}, "rsi_api": {"requests": 4}},
                "by_role": {
                    "subagent": {
                        "fallbacks": 2,
                        "last_fallback_reason": "personal_http_402",
                    }
                },
            },
        },
    )
    (g2_dir / "work").mkdir(parents=True, exist_ok=True)
    (g2_dir / "work" / "NOTES.md").write_text("# Run Notes\n\n## Iter 1\nCV improved.\n", encoding="utf-8")
    (g2_dir / "work" / "secret.env").write_text("API_KEY=should-hide\n", encoding="utf-8")
    return "rsi-sprint--climx_r3_u007", g2_id


def test_http_api_routes_compression_and_errors(tmp_path: Path) -> None:
    run_id, g2_id = _seed_gen1_and_gen2(tmp_path)
    (tmp_path / "BENCH_LEDGER.jsonl").write_text(
        json.dumps(
            {
                "record_id": "rec-1",
                "campaign_id": "camp-a",
                "date": "2026-12-10",
                "benchmark": "MLE-bench",
                "task": "aerial-cactus-identification",
                "arm": "skill_m",
                "causal_purity": "PURE_CAUSAL",
                "medal": "gold",
                "tokens": {"input": 1000, "output": 250},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cfg = _make_config(tmp_path, operator_token="tok-loopback")
    store = BoardStateStore(
        cfg,
        systemd_discoverer=lambda: [],
        cockpit_fetcher=lambda _u, _t: None,
        summary_store=SummaryStore(enable_auto=False, primary_fn=lambda _: None, clock=lambda: 1500.0),
        run_summary_store=RunSummaryStore(
            cache_path=cfg.run_summary_cache_path,
            primary_env_path=tmp_path / "no.env",
            phanthy_api_key_path=tmp_path / "no.key",
            clock=lambda: 1500.0,
        ),
        clock=lambda: 1500.0,
    )
    with _running_server(cfg, store) as (srv, base):
        srv.phanthy_quota = PhanthyQuotaService(
            ttl_sec=60.0,
            probe_fn=lambda: {
                "cloud_desktop": {"remaining": 24000, "limit": 30000},
                "non_cloud": {"remaining": 5000, "limit": 5000},
                "resets_at": "2026-12-14T16:00:00Z",
            },
        )
        for p in ("/health", "/api/health"):
            st, _, doc = _http(f"{base}{p}")
            assert st == 200 and doc["ok"] is True and doc["run_count"] == 1
        st, _, _ = _http(f"{base}/api/health", method="HEAD")
        assert st == 200

        st, hdrs, ov = _http(f"{base}/api/overview?window=7d", headers={"Accept-Encoding": "gzip"})
        assert st == 200 and len(ov["runs"]) == 1 and "harvest_queue" in ov
        assert hdrs.get("x-content-type-options") == "nosniff"
        medal_grp = next(g for g in ov["curated_groups"] if g["id"] == "dec2026_medal_pool")
        assert medal_grp["counts"]["total"] == 6 and medal_grp["counts"]["medal_total"] == 5

        st, _, det = _http(f"{base}/api/runs/{run_id}")
        assert st == 200 and det["run"]["best_local_score"] == 0.12
        assert len(det["score_series"]) == 2 and len(det["decisions"]) == 1
        st, _, det_q = _http(f"{base}/api/run?id={run_id}")
        assert st == 200 and det_q["run"]["run_id"] == run_id

        st, _, logs = _http(f"{base}/api/runs/{run_id}/logs?source=events&tail=10")
        assert st == 200 and len(logs["lines"]) == 2
        st, _, logs_q = _http(f"{base}/api/run/logs?id={run_id}&source=events&tail=10")
        assert st == 200 and len(logs_q["lines"]) == 2

        st, _, rep = _http(f"{base}/api/run/research?id={run_id}&file=dr-20261129-demo.md")
        assert st == 200 and "Fourier neural operators" in rep["content"]
        st, _, bad_rep = _http(f"{base}/api/run/research?id={run_id}&file=../../etc/passwd")
        assert st == 400 and bad_rep["error"] == "invalid_research_filename"

        st, _, cmp_doc = _http(f"{base}/api/compare")
        assert st == 200 and cmp_doc["competitions"][0]["competition"] == "climx-main-track"
        st, _, evo = _http(f"{base}/api/evolution?window=all")
        assert st == 200 and evo["totals"]["research_reports"] == 1 and len(evo["p_generations"]) == 1
        st, _, lines = _http(f"{base}/api/lines")
        assert st == 200 and "gen2_runs" in lines and "darvin" in lines
        st, _, exps = _http(f"{base}/api/experiments")
        assert st == 200 and "items" in exps
        st, _, mle = _http(f"{base}/api/mlebench")
        assert st == 200 and mle["totals"]["lite_total"] == 22
        st, _, bl = _http(f"{base}/api/bench-ledger?purity=PURE_CAUSAL&q=cactus")
        assert st == 200 and len(bl["records"]) == 1 and bl["records"][0]["total_tokens"] == 1250

        st, _, notes = _http(f"{base}/api/gen2/notes?run_id={g2_id}")
        assert st == 200 and "CV improved" in notes["content"]
        st, _, bundle = _http(f"{base}/api/gen2/bundle?run_id={g2_id}")
        assert st == 200 and bundle["run_id"] == g2_id
        st, _, bf_err = _http(f"{base}/api/gen2/bundle/file?run_id={g2_id}&section=work&path=../secret.env")
        assert st in (400, 403, 404)
        st, _, ai_s = _http(f"{base}/api/runs/{g2_id}/ai-summary")
        assert st == 200 and ai_s["run_id"] == g2_id and ai_s["cached"] is False

        st, _, sum_ok = _http(f"{base}/api/summary?competition=generalist-gaming-agent")
        assert st == 200 and sum_ok["competition"] == "generalist-gaming-agent"
        st, _, sum_400 = _http(f"{base}/api/summary")
        assert st == 400 and sum_400["error"] == "missing_competition"
        st, _, sum_404 = _http(f"{base}/api/summary?competition=nonexistent-slug")
        assert st == 404 and sum_404["error"] == "competition_not_found"

        st, qhdrs, qdoc = _http(f"{base}/api/quota/phanthy")
        assert st == 200 and qdoc["total_remaining_credits"] == 29000
        assert "no-store" in qhdrs.get("cache-control", "")

        st, _, hjobs = _http(f"{base}/api/harvest/jobs")
        assert st == 200 and hjobs["submit_enabled"] is True
        st, _, auth = _http(f"{base}/api/launcher/auth")
        assert st == 200 and auth["loopback_only"] is True and auth["unlocked"] is True

        st, _, html = _http(f"{base}/")
        assert st == 200 and "<title>Ouroboros</title>" in html
        st, _, trav = _http(f"{base}/web/../../board/config.py")
        assert st == 403 and trav["error"] == "forbidden"

        for bad_m in ("PUT", "DELETE", "PATCH"):
            st, _, _ = _http(f"{base}/api/health", method=bad_m)
            assert st == 405
        st, _, _ = _http(f"{base}/api/overview", method="POST", body=b"{}")
        assert st == 405
        st, _, _ = _http(
            f"{base}/api/launcher/auth/verify",
            method="POST",
            body=b"{}",
            headers={"Content-Type": "text/plain"},
        )
        assert st == 415
        st, _, _ = _http(
            f"{base}/api/launcher/auth/verify",
            method="POST",
            body=b"{}",
            headers={"Content-Type": "application/json", "Origin": "http://evil.invalid:9999"},
        )
        assert st == 403
        st, _, _ = _http(
            f"{base}/api/launcher/auth/verify",
            method="POST",
            body=b"{}",
            headers={"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"},
        )
        assert st == 403


def test_operator_token_security_and_non_loopback_auth(tmp_path: Path) -> None:
    assert is_loopback_host("127.0.0.1") and is_loopback_host("::1") and not is_loopback_host("0.0.0.0")
    tok_file = tmp_path / "token"
    tok_file.write_text("export RSI_BOARD_OPERATOR_TOKEN=secret-abc-123\n", encoding="utf-8")
    os.chmod(tok_file, 0o644)
    assert load_operator_token(None, tok_file) is None  # rejects group/world readable
    os.chmod(tok_file, 0o600)
    assert load_operator_token(None, tok_file) == "secret-abc-123"
    link = tmp_path / "token_link"
    link.symlink_to(tok_file)
    assert load_operator_token(None, link) is None  # rejects symlink

    cfg = _make_config(tmp_path, host="0.0.0.0", operator_token="tok-pub-999")
    store = BoardStateStore(cfg, systemd_discoverer=lambda: [], cockpit_fetcher=lambda _u, _t: None)
    with _running_server(cfg, store) as (_srv, base):
        st, _, auth = _http(f"{base}/api/launcher/auth")
        assert st == 200 and auth == {
            "auth_required": True,
            "loopback_only": False,
            "configured": True,
            "unlocked": False,
        }
        st, _, err = _http(
            f"{base}/api/harvest/submit",
            method="POST",
            body=json.dumps({"competition": "climx", "run_id": "missing"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert st == 401 and err["error"] == "operator_auth_required"
        st, _, ok_ver = _http(
            f"{base}/api/launcher/auth/verify",
            method="POST",
            body=b"{}",
            headers={"Content-Type": "application/json", "X-RSI-Operator-Token": "tok-pub-999"},
        )
        assert st == 200 and ok_ver["ok"] is True and ok_ver["unlocked"] is True


def test_gen1_archive_reader_states_and_traversal_guards(tmp_path: Path) -> None:
    assert open_gen1_archive(None).status == "unconfigured"
    assert open_gen1_archive(tmp_path / "missing.json").status == "missing"

    bad = tmp_path / "corrupt.json"
    bad.write_text("{not-json", encoding="utf-8")
    assert open_gen1_archive(bad).status == "corrupt"

    arch_dir = tmp_path / "arch"
    ddir = arch_dir / "details"
    _write_json(
        ddir / "r1.json",
        {
            "schema": DETAIL_SCHEMA_VERSION,
            "run_id": "b1--r1",
            "detail": {"tasks": [{"id": "t1"}], "score_series": [{"score": 0.9}]},
            "logs": {"events": {"path_label": "run/events.jsonl", "total_bytes": 10, "lines": ["a", "b"]}},
            "research_reports_complete": True,
            "research_reports_content": {"dr-1.md": {"filename": "dr-1.md", "content": "# OK"}},
        },
    )
    snap = _write_json(
        arch_dir / "snapshot.json",
        {
            "schema": SCHEMA_VERSION,
            "runs": [{"run_id": "b1--r1", "competition": "c1", "effective_status": "completed"}],
            "discovered": [{"run_id": "b1--r1", "run_dir": "/tmp/r1", "batch": "b1", "name": "r1"}],
            "details_dir": "details",
            "detail_index": {"b1--r1": {"file": "r1.json"}},
        },
    )
    rd = open_gen1_archive(snap)
    assert rd.status == "complete" and rd.frozen is True
    det, err = rd.get_run_detail("b1--r1", rd.runs[0])
    assert err is None and det and len(det["tasks"]) == 1
    logs, err = rd.get_run_logs("b1--r1", "events", tail=1)
    assert err is None and logs and logs["lines"] == ["b"]
    rep, err = rd.get_run_research_report("b1--r1", "dr-1.md")
    assert err is None and rep and rep["content"] == "# OK"
    assert rd.get_run_research_report("b1--r1", "../evil.md")[1] == "invalid_research_filename"

    # Path traversal in detail_index rejected
    rd.detail_index["b1--r1"] = {"file": "../../etc/passwd"}
    assert rd.load_run_bundle("b1--r1")[1] == "detail_corrupt"

    # Summary-only when details_dir absent
    snap2 = _write_json(
        tmp_path / "summary_only.json",
        {"schema": SCHEMA_VERSION, "runs": [{"run_id": "b1--r1", "competition": "c1"}]},
    )
    rd2 = open_gen1_archive(snap2)
    assert rd2.status == "summary_only" and rd2.load_run_bundle("b1--r1")[1] == "summary_only"


def test_gen2_lifecycle_pool_routing_stats_and_bundle_security(tmp_path: Path) -> None:
    assert classify_gen2_line("darvin-ppt322-gen2-01", competition="ppt322") == "darvin"
    assert classify_gen2_line("gen2-enveda-01", competition="enveda") == "kaggle"

    lc_run = resolve_gen2_lifecycle(
        summary={}, live={"phase": "research", "updated_at": 1000.0}, state={}, now=1020.0
    )
    assert lc_run["effective_status"] == "running" and lc_run["heartbeat_stale"] is False

    lc_wait = resolve_gen2_lifecycle(
        summary={},
        live={"phase": "waiting_eval", "box_stopped": True, "updated_at": 1000.0},
        state={},
        now=1020.0,
    )
    assert lc_wait["box_stopped"] is True and lc_wait["holds_gpu_lease"] is False

    lc_sealed = resolve_gen2_lifecycle(
        summary={"phase": "sealed", "heartbeat": 1030.0},
        live={"phase": "research", "updated_at": 1000.0},
        state={"phase": "sealed"},
        now=1020.0,
    )
    assert lc_sealed["phase"] == "sealed" and lc_sealed["effective_status"] == "completed"

    # pool_routing_stats normalization from COST_SUMMARY.json (real ModelRelay schema)
    _, g2_id = _seed_gen1_and_gen2(tmp_path)
    runs = load_gen2_runs([str(tmp_path / "gen2")], now=1500.0)
    assert len(runs) == 1
    prs = runs[0]["pool_routing_stats"]
    assert prs["calls_by_pool"] == {"personal": 8, "rsi_api": 4}
    assert prs["fallbacks"] == 2 and prs["total_fallbacks"] == 2
    assert prs["last_fallback_reason"] == "personal_http_402"
    assert prs["by_pool"]["personal"]["requests"] == 8

    # Notes & bundle inspector + secret filtering
    note_doc, nerr = read_gen2_notes(g2_id, [str(tmp_path / "gen2")])
    assert nerr is None and note_doc and note_doc["latest_heading"] == "Iter 1"
    bdoc, berr = inspect_gen2_run_bundle(g2_id, [str(tmp_path / "gen2")])
    assert berr is None and bdoc and bdoc["run_id"] == g2_id
    fdoc, ferr = read_gen2_run_bundle_file(g2_id, "work", "secret.env", [str(tmp_path / "gen2")])
    assert fdoc is None and ferr in ("forbidden_path", "file_not_found")

    leases = load_authoritative_gpu_leases(
        None,
        gen2_runs=[{**runs[0], "holds_gpu_lease": True, "gpu_indices": [0]}],
    )
    assert leases["active_count"] == 1 and leases["leases"][0]["gpu_indices"] == [0]
    guard = build_unified_delivery_guard(benchmarks={}, gen2_runs=runs)
    assert "by_gen2_run" in guard and "summary" in guard and len(guard["items"]) == 1


def test_ledger_mlebench_experiments_and_gen1_helpers(tmp_path: Path) -> None:
    lp = tmp_path / "ledger.jsonl"
    lp.write_text(
        json.dumps({"campaign_id": "c1", "task": "t1", "arm": "bare", "causal_purity": "PURE_CAUSAL", "medal": "silver"})
        + "\n{broken-json\n",
        encoding="utf-8",
    )
    recs, meta = BenchLedgerStore(lp).load()
    assert len(recs) == 1 and meta["parse_errors"] == 1
    rep = build_bench_ledger_report(ledger_records=recs, ledger_meta=meta, all_runs=[], known_mle_slugs=set())
    assert rep["totals"]["total_records"] == 1 and rep["totals"]["by_purity"]["PURE_CAUSAL"] == 1

    cat = MleBenchCatalog(source_dir=tmp_path / "no_src", data_dir=tmp_path / "no_data")
    mrep = build_mlebench_report(all_runs=[], catalog=cat, roots=[])
    assert mrep["totals"]["lite_total"] == 22

    # Darvin board + ExperimentIndex unified listing
    darvin_dir = tmp_path / "darvin_repo" / "boards" / "ppt322"
    _write_json(darvin_dir / "board.json", {"pack": "ppt322", "title": "PPT #322", "runs": []})
    cfg = _make_config(tmp_path)
    store = BoardStateStore(cfg, systemd_discoverer=lambda: [], cockpit_fetcher=lambda _u, _t: None)
    idx = ExperimentIndex(store=store)
    st, doc = idx.query(cfg, is_detail=False, query={})
    assert st == 200 and isinstance(doc["items"], list)

    # Gen1 discovery, grouping, evolution, deadline anomaly
    _seed_gen1_and_gen2(tmp_path)
    dirs = discover_disk_runs([str(tmp_path / "gen1")])
    disc = discover_runs([str(tmp_path / "gen1")], disk_run_dirs=dirs)
    assert len(disc) == 1
    summ = parse_run_summary(disc[0], now=1500.0)
    det = parse_run_detail(disc[0], summ)
    assert summ["best_local_score"] == 0.12 and len(det["score_series"]) == 2
    assert len(group_runs_by_competition([summ])) == 1
    evo = build_evolution_report([summ], {})
    assert evo["totals"]["runs"] == 1 and evo["totals"]["research_reports"] == 1
    assert read_log_tail(disc[0], "invalid")[1] == "invalid_log_source"
    assert read_research_report(disc[0], "bad/name.md")[1] == "invalid_research_filename"
    alerts = detect_deadline_selection_anomalies(
        {
            "c1": {
                "competition": "c1",
                "title": "Comp 1",
                "final_selection": {
                    "needs_confirmation": True,
                    "seconds_to_deadline": 14400,
                    "unconfirmed_accounts": ["zhitaoz"],
                },
            }
        },
        now=1500.0,
    )
    assert len(alerts) == 1 and alerts[0]["code"] == "FINAL_SELECTION_UNCONFIRMED"
