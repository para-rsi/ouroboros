"""Tests for Item #242: On-demand lightweight-LLM AI Progress & Trajectory Summary."""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import pytest

from board.cache import BoardStateStore
from board.run_summaries import (
    MAX_EVIDENCE_CHARS,
    MAX_FALSIFIED_CHARS,
    MAX_NOTES_CHARS,
    MAX_WORK_LOG_CHARS,
    RunSummaryStore,
    _collect_active_work_logs,
    _query_container_active_processes,
    build_run_evidence_digest,
    compute_run_evidence_signature,
    default_chat_transport,
    filter_active_open_helps,
    filter_progress_log_lines,
    parse_llm_json_object,
    strip_thinking_and_fences,
    validate_overview_digest_payload,
    validate_run_summary_payload,
)
from tests.helpers import (
    http_json,
    make_isolated_board_config,
    running_board_server,
    write_json as _write_json,
)


def _make_sample_gen2_run(
    root: Path,
    run_id: str,
    *,
    competition: str = "name-that-llm",
    phase: str = "research",
    dev_score: float = 0.610667,
    darvin: bool = False,
) -> Path:
    rdir = root / run_id
    rdir.mkdir(parents=True, exist_ok=True)
    now = time.time()
    _write_json(
        rdir / "BOARD_SUMMARY.json",
        {
            "schema": "gen2-thin-board-v1",
            "run_id": run_id,
            "phase": phase,
            "summary": f"{phase} | 2 scored",
            "heartbeat": now,
            "direction": 1,
            "remaining_sec": 12400,
            "budget": {"spent": 12.5, "remaining": 87.5, "requests": 120, "max_requests": 5000},
            "cost_summary": {
                "upstream_mode": "hybrid",
                "model": "gpt-6.2-astra",
                "requests": 120,
                "errors": 0,
                "usd_spent": 12.5,
                "usd_budget": 100.0,
                "by_model": {
                    "gpt-6.2-astra": {"upstream_mode": "subscription", "requests": 110, "errors": 0, "usd_spent": 0.0},
                    "claude-opus-5-5": {"upstream_mode": "gateway", "requests": 10, "errors": 0, "usd_spent": 12.5},
                },
            },
            "eval_queue": {"scored": 2, "running": 1, "failed": 0},
            "dev_champion": {
                "id": "e-champ-001",
                "dev_score": dev_score,
                "proxy_score": 0.4655,
                "state": "scored",
                "delivery": {"delivery_ready": True},
            },
            "help": [],
            "last_error": None,
            "diagnostics": ["repeated_tool_error:gpu.run:ValueError"],
        },
    )
    _write_json(
        rdir / "LIVE_STATUS.json",
        {
            "schema": "gen2-thin-board-v1",
            "run_id": run_id,
            "phase": phase,
            "elapsed_sec": 3600,
            "remaining_sec": 12400,
            "updated_at": now,
            "dev_champion": {"id": "e-champ-001", "dev_score": dev_score, "state": "scored"},
            "eval_queue": {"scored": 2, "running": 1},
        },
    )
    _write_json(
        rdir / "RUN_MANIFEST.json",
        {
            "schema": "gen2-thin-manifest-v1",
            "run_id": run_id,
            "competition": competition,
            "task": competition,
            "mode": "replay",
            "worker": "gpu16",
            "gpus": 1,
            "secret_env_should_never_leak": "TOP_SECRET_MANIFEST_VALUE",
        },
    )
    # Create eval_receipts
    rec_dir = rdir / "eval_receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        rec_dir / "e-001.json",
        {
            "id": "e-001",
            "case_mean_score": dev_score,
            "cases_hard_passed": 18,
            "cases_total": 18,
            "delivery_ready": True,
            "dimension_means": {"structure": 0.82, "visual": 0.74},
            "wins": 10,
            "ties": 5,
            "losses": 3,
        },
    )
    (rdir / "work").mkdir(parents=True, exist_ok=True)
    (rdir / "work" / "NOTES.md").write_text("# Research Notes\nTrying hybrid calibration.\n", encoding="utf-8")
    (rdir / "work" / "FALSIFIED.md").write_text("- Simple linear head regressed by -0.02\n", encoding="utf-8")
    (rdir / "LIVE_PROGRESS.log").write_text(
        "[2026-12-10 09:50:00 UTC] [SUMMARY] phase=research evals=2ok/1run\n",
        encoding="utf-8",
    )
    qdir = rdir / "work" / "queue"
    qdir.mkdir(parents=True, exist_ok=True)
    (qdir / "cand_v2.json").write_text("{}", encoding="utf-8")
    if darvin:
        (rdir / "dev_bridge_audit.jsonl").write_text('{"a":1}\n{"a":2}\n{"a":3}\n', encoding="utf-8")

    # Sensitive/forbidden files that MUST NEVER be read into evidence
    (rdir / "_host_snapshot").mkdir(parents=True, exist_ok=True)
    (rdir / "_host_snapshot" / "truth.csv").write_text("FORBIDDEN_HOST_TRUTH_TOKEN_XYZ\n", encoding="utf-8")
    (rdir / "lockbox").mkdir(parents=True, exist_ok=True)
    (rdir / "lockbox" / "answers.json").write_text('{"secret": "FORBIDDEN_LOCKBOX_TOKEN_ABC"}', encoding="utf-8")
    (rdir / ".env").write_text("API_SECRET=FORBIDDEN_DOTENV_SECRET_123\n", encoding="utf-8")
    return rdir


def _sample_valid_summary_json(health: str = "healthy", label: str = "正常推进") -> str:
    return json.dumps(
        {
            "health": health,
            "health_label": label,
            "headline": "实验处于研究阶段，当前 DEV 最优 0.6107，整体推进正常。",
            "current_work": "正在运行混合校准候选评测队列。",
            "progress_and_findings": [
                "已有 2 个候选完成评分，当前最优 DEV 为 0.6107 且满足可交付要求。",
                "简单线性头路线已证伪（下降 0.02），已转向混合校准。",
                "已调用 Opus 5.5 共 10 次，当前预算消耗 $12.50/$100。",
            ],
            "risks_and_blockers": ["日志存在重复 gpu.run ValueError 诊断，需留意工具稳定性。"],
            "watch_next": "观察当前运行中的第 3 个候选能否刷新 0.6107。",
        },
        ensure_ascii=False,
    )


def _http_req(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    body: Optional[Dict[str, Any]] = None,
) -> Tuple[int, Dict[str, Any]]:
    hdrs = {"Content-Type": "application/json"} if method == "POST" else None
    status, payload, _ = http_json(base_url, path, method=method, body=body, headers=hdrs, timeout=10)
    return status, payload


def test_evidence_builder_readonly_bounded_and_blocks_secrets(tmp_path: Path) -> None:
    rdir = _make_sample_gen2_run(tmp_path, "darvin-word329-test-run", competition="word329", darvin=True)

    # Bloated files to test bounding
    (rdir / "work" / "NOTES.md").write_text("# Head Plan\n" + ("A" * 12000) + "\n# Latest Tail\n", encoding="utf-8")
    (rdir / "work" / "FALSIFIED.md").write_text("F" * 10000, encoding="utf-8")
    (rdir / "LIVE_PROGRESS.log").write_text("\n".join(f"line-{i} " + ("X" * 120) for i in range(200)), encoding="utf-8")
    for idx in range(15):
        _write_json(rdir / "eval_receipts" / f"e-{idx:03d}.json", {"id": f"e-{idx:03d}", "score": 0.5 + idx * 0.01})

    # Symlink escaping run_dir MUST be ignored
    outside_secret = tmp_path / "outside_secret.md"
    outside_secret.write_text("OUTSIDE_SYMLINK_SECRET_999", encoding="utf-8")
    (rdir / "work" / "FALSIFIED.md").unlink()
    (rdir / "work" / "FALSIFIED.md").symlink_to(outside_secret)

    before_entries = sorted(str(p.relative_to(rdir)) for p in rdir.rglob("*"))
    before_mtimes = {str(p.relative_to(rdir)): p.lstat().st_mtime_ns for p in rdir.rglob("*")}

    digest = build_run_evidence_digest(rdir, run_id="darvin-word329-test-run")
    serialized = json.dumps(digest, ensure_ascii=False, separators=(",", ":"))

    after_entries = sorted(str(p.relative_to(rdir)) for p in rdir.rglob("*"))
    after_mtimes = {str(p.relative_to(rdir)): p.lstat().st_mtime_ns for p in rdir.rglob("*")}

    # Strictly read-only
    assert before_entries == after_entries
    assert before_mtimes == after_mtimes

    # Strictly bounded <= 8,000 chars
    assert len(serialized) <= MAX_EVIDENCE_CHARS
    assert "eval_receipts" in digest and len(digest["eval_receipts"]) <= 10
    assert digest.get("dev_bridge_audit_lines") == 3
    assert digest.get("work_queue_files") == ["cand_v2.json"]
    assert "claude-opus-5-5" in digest["cost"]["by_model"]

    # Zero leakage of host truth, lockbox, dotenv, manifest secrets, or symlink-escaped files
    for forbidden in (
        "FORBIDDEN_HOST_TRUTH_TOKEN_XYZ",
        "FORBIDDEN_LOCKBOX_TOKEN_ABC",
        "FORBIDDEN_DOTENV_SECRET_123",
        "TOP_SECRET_MANIFEST_VALUE",
        "OUTSIDE_SYMLINK_SECRET_999",
    ):
        assert forbidden not in serialized


def test_strip_thinking_and_fenced_json_parsing() -> None:
    raw = (
        "<think>\nLet me analyze the score 0.6107 and errors...\n"
        "maybe output {not_valid}\n</think>\n"
        "```json\n"
        + _sample_valid_summary_json()
        + "\n```\n"
    )
    cleaned = strip_thinking_and_fences(raw)
    assert "<think>" not in cleaned
    parsed = parse_llm_json_object(raw)
    validated = validate_run_summary_payload(parsed)
    assert validated is not None
    assert validated["health"] == "healthy"
    assert validated["health_label"] == "正常推进"
    assert len(validated["progress_and_findings"]) == 3

    # Unclosed <think> followed by valid JSON
    unclosed = "<think>reasoning..." + _sample_valid_summary_json(health="stalled", label="疑似空转")
    parsed2 = parse_llm_json_object(unclosed)
    validated2 = validate_run_summary_payload(parsed2)
    assert validated2 is not None
    assert validated2["health"] == "stalled"

    # Invalid health value must fail validation
    bad_obj = json.loads(_sample_valid_summary_json())
    bad_obj["health"] = "super_awesome"
    assert validate_run_summary_payload(bad_obj) is None


def test_primary_and_automatic_fallback_routing_and_secret_safety(tmp_path: Path) -> None:
    rdir = _make_sample_gen2_run(tmp_path, "gen2-ntl-test-1")
    env_file = tmp_path / "kaggle-provider.env"
    primary_secret = "PRIMARY_CANARY_KEY_DO_NOT_LEAK_777"
    fallback_secret = "FALLBACK_CANARY_KEY_DO_NOT_LEAK_888"
    env_file.write_text(f"KAGGLE_PHANROUTER_API_KEY={primary_secret}\n", encoding="utf-8")
    phanthy_key = tmp_path / "phanthy-key"
    phanthy_key.write_text(fallback_secret + "\n", encoding="utf-8")
    cache_file = tmp_path / ".cache" / "run_summaries.json"

    # Case 1: Primary succeeds
    calls: List[Tuple[str, str, str]] = []

    def transport_primary_ok(endpoint: str, api_key: str, model: str, sys_p: str, usr_p: str, timeout: float):
        calls.append((endpoint, model, api_key))
        return "<think>ok</think>\n```json\n" + _sample_valid_summary_json() + "\n```", None

    store1 = RunSummaryStore(
        cache_path=cache_file,
        primary_url="http://172.28.4.3:4000/v1/chat/completions",
        primary_model="qwen4-35b-a3b",
        primary_env_path=env_file,
        phanthy_api_url="http://127.0.0.1:8789/v1/chat/completions",
        phanthy_api_key_path=phanthy_key,
        transport=transport_primary_ok,
    )
    res, err, status = store1.generate_run_summary("gen2-ntl-test-1", rdir)
    assert status == 200 and err is None and res is not None
    assert res["model_used"] == "qwen4-35b-a3b"
    assert res["engine"] == "gpu03"
    assert calls == [("http://172.28.4.3:4000/v1/chat/completions", "qwen4-35b-a3b", primary_secret)]
    # Cache file must never contain credentials
    cache_text = cache_file.read_text(encoding="utf-8")
    assert primary_secret not in cache_text
    assert fallback_secret not in cache_text

    # Case 2: Primary errors -> falls back automatically to 127.0.0.1:8789 phanthy.com/deepseek-v4
    fb_calls: List[Tuple[str, str]] = []

    def transport_fallback_ok(endpoint: str, api_key: str, model: str, sys_p: str, usr_p: str, timeout: float):
        fb_calls.append((endpoint, model))
        if model == "qwen4-35b-a3b":
            return None, "http_error"
        return _sample_valid_summary_json(health="needs_attention", label="需关注介入"), None

    store2 = RunSummaryStore(
        cache_path=tmp_path / ".cache" / "run_summaries_fb.json",
        primary_url="http://172.28.4.3:4000/v1/chat/completions",
        primary_model="qwen4-35b-a3b",
        primary_env_path=env_file,
        phanthy_api_url="http://127.0.0.1:8789/v1/chat/completions",
        phanthy_api_key_path=phanthy_key,
        transport=transport_fallback_ok,
    )
    res2, err2, status2 = store2.generate_run_summary("gen2-ntl-test-1", rdir)
    assert status2 == 200 and err2 is None and res2 is not None
    assert res2["model_used"] == "phanthy.com/deepseek-v4"
    assert res2["engine"] == "phanthy"
    assert fb_calls == [
        ("http://172.28.4.3:4000/v1/chat/completions", "qwen4-35b-a3b"),
        ("http://127.0.0.1:8789/v1/chat/completions", "phanthy.com/deepseek-v4"),
    ]

    # Case 3: All upstreams timeout -> clean 504 error, zero secret leakage
    def transport_all_timeout(endpoint: str, api_key: str, model: str, sys_p: str, usr_p: str, timeout: float):
        return None, "timeout"

    store3 = RunSummaryStore(
        cache_path=tmp_path / ".cache" / "run_summaries_err.json",
        primary_url="http://172.28.4.3:4000/v1/chat/completions",
        primary_model="qwen4-35b-a3b",
        primary_env_path=env_file,
        phanthy_api_url="http://127.0.0.1:8789/v1/chat/completions",
        phanthy_api_key_path=phanthy_key,
        transport=transport_all_timeout,
    )
    res3, err3, status3 = store3.generate_run_summary("gen2-ntl-test-1", rdir)
    assert status3 == 504 and res3 is None
    assert err3 == "ai_summary_timeout"
    assert primary_secret not in str(err3)
    assert fallback_secret not in str(err3)


def test_http_endpoints_cache_stale_traversal_and_overview(tmp_path: Path) -> None:
    gen2_root = tmp_path / "disk4"
    kaggle_dir = gen2_root / "rsi-competition-20261126"
    darvin_dir = gen2_root / "darvin-rsi"
    r1 = _make_sample_gen2_run(kaggle_dir, "gen2-ntl-auto-test", competition="name-that-llm")
    _make_sample_gen2_run(darvin_dir, "darvin-word329-test", competition="word329", darvin=True)
    # Aborted run should be excluded from active overview digest
    _make_sample_gen2_run(gen2_root / "rsi-research", "_aborted-old-run", competition="denoising")

    env_file = tmp_path / "kaggle-provider.env"
    secret = "HTTP_CANARY_KEY_55555"
    env_file.write_text(f"KAGGLE_PHANROUTER_API_KEY={secret}\n", encoding="utf-8")
    cache_file = tmp_path / ".cache" / "run_summaries.json"

    call_log: List[str] = []

    def fake_transport(endpoint: str, api_key: str, model: str, sys_p: str, usr_p: str, timeout: float):
        call_log.append(model)
        if "运行中的 Gen 2 实验" in usr_p:
            return (
                json.dumps(
                    {
                        "digest": "当前共有 2 路实验运行中，NTL 与 Word329 均正常推进。",
                        "runs": [
                            {
                                "run_id": "gen2-ntl-auto-test",
                                "health": "healthy",
                                "health_label": "正常推进",
                                "headline": "NTL DEV 最优 0.6107，正跑第 3 个候选。",
                                "watch_next": "看能否刷新 0.6107。",
                            },
                            {
                                "run_id": "darvin-word329-test",
                                "health": "healthy",
                                "health_label": "正常推进",
                                "headline": "Word329 DEV 0.6107，18/18 硬门禁通过。",
                                "watch_next": "关注下一批评测收据。",
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
                None,
            )
        return _sample_valid_summary_json(), None

    run_sum_store = RunSummaryStore(
        cache_path=cache_file,
        primary_url="http://172.28.4.3:4000/v1/chat/completions",
        primary_model="qwen4-35b-a3b",
        primary_env_path=env_file,
        transport=fake_transport,
    )
    cfg = make_isolated_board_config(
        tmp_path,
        roots=[str(tmp_path / "empty_gen1")],
        gen2_roots=[str(gen2_root)],
        darvin_runs_dirs=[str(darvin_dir)],
        gen2_state_dir=tmp_path / "empty_state",
        run_summary_cache_path=cache_file,
        launcher_jobs_path=None,
        gen1_archive_path=None,
    )
    store = BoardStateStore(
        cfg,
        systemd_discoverer=lambda: [],
        disk_discoverer=lambda roots: [],
        cockpit_fetcher=lambda url, timeout: None,
        run_summary_store=run_sum_store,
    )
    with running_board_server(store, cfg.web_dir) as (_srv, base_url, _opener):
        # 1. Traversal & unknown run_id checks
        st, body = _http_req(base_url, "/api/runs/..%2F..%2Fetc%2Fpasswd/ai-summary")
        assert st == 400 and body.get("error") == "invalid_run_id"

        st, body = _http_req(base_url, "/api/runs/..%2Fetc/ai-summary", method="POST", body={})
        assert st == 400 and body.get("error") == "invalid_run_id"

        st, body = _http_req(base_url, "/api/runs/nonexistent-run-xyz/ai-summary")
        assert st == 404 and body.get("error") == "run_not_found"

        st, body = _http_req(base_url, "/api/runs/nonexistent-run-xyz/ai-summary", method="POST", body={})
        assert st == 404 and body.get("error") == "run_not_found"

        # 2. Cold GET NEVER calls LLM
        st, body = _http_req(base_url, "/api/runs/gen2-ntl-auto-test/ai-summary")
        assert st == 200
        assert body["cached"] is False
        assert body["stale"] is False
        assert body["summary"] is None
        assert len(call_log) == 0

        # 3. First POST generates and caches
        st, body = _http_req(base_url, "/api/runs/gen2-ntl-auto-test/ai-summary", method="POST", body={"refresh": False})
        assert st == 200 and body["ok"] is True
        assert body["cached"] is False
        assert body["stale"] is False
        assert body["model_used"] == "qwen4-35b-a3b"
        assert body["summary"]["health"] == "healthy"
        assert len(call_log) == 1
        assert secret not in json.dumps(body)

        # 4. Second POST without change returns instant cache hit (no new LLM call)
        st, body = _http_req(base_url, "/api/runs/gen2-ntl-auto-test/ai-summary", method="POST", body={"refresh": False})
        assert st == 200 and body["cached"] is True and body["stale"] is False
        assert len(call_log) == 1

        # 5. Mutating LIVE_STATUS.json causes GET to report stale=true without calling LLM
        old_sig = compute_run_evidence_signature(r1)
        time.sleep(0.02)
        _write_json(
            r1 / "LIVE_STATUS.json",
            {
                "schema": "gen2-thin-board-v1",
                "run_id": "gen2-ntl-auto-test",
                "phase": "research",
                "elapsed_sec": 4200,
                "remaining_sec": 11800,
                "updated_at": time.time(),
                "dev_champion": {"id": "e-champ-002", "dev_score": 0.635, "state": "scored"},
                "eval_queue": {"scored": 3, "running": 0},
            },
        )
        assert compute_run_evidence_signature(r1) != old_sig

        st, body = _http_req(base_url, "/api/runs/gen2-ntl-auto-test/ai-summary")
        assert st == 200 and body["cached"] is True and body["stale"] is True
        assert len(call_log) == 1  # Still zero LLM calls on GET!

        # 6. POST refreshes cleanly
        st, body = _http_req(base_url, "/api/runs/gen2-ntl-auto-test/ai-summary", method="POST", body={"refresh": True})
        assert st == 200 and body["cached"] is False and body["stale"] is False
        assert len(call_log) == 2

        # 7. Darvin run also works seamlessly
        st, body = _http_req(base_url, "/api/runs/darvin-word329-test/ai-summary", method="POST", body={})
        assert st == 200 and body["ok"] is True and body["model_used"] == "qwen4-35b-a3b"
        assert len(call_log) == 3

        # 8. Overview running-ai-summary endpoint covers active Kaggle + Darvin runs (skips _aborted)
        st, ov_body = _http_req(base_url, "/api/overview/running-ai-summary", method="POST", body={})
        assert st == 200 and ov_body["ok"] is True
        assert ov_body["active_count"] == 2
        assert ov_body["cached"] is False
        assert ov_body["model_used"] == "qwen4-35b-a3b"
        assert "NTL" in ov_body["digest"]
        returned_ids = {r["run_id"] for r in ov_body["runs"]}
        assert returned_ids == {"gen2-ntl-auto-test", "darvin-word329-test"}
        assert len(call_log) == 4

        # 9. Repeated overview POST hits cache without calling LLM; refresh=true regenerates
        st, ov_body2 = _http_req(base_url, "/api/overview/running-ai-summary", method="POST", body={"refresh": False})
        assert st == 200 and ov_body2["cached"] is True
        assert len(call_log) == 4

        st, ov_body3 = _http_req(base_url, "/api/overview/running-ai-summary", method="POST", body={"refresh": True})
        assert st == 200 and ov_body3["cached"] is False
        assert len(call_log) == 5


def test_secondary_fallback_and_overview_bounds(tmp_path: Path) -> None:
    rdir = _make_sample_gen2_run(tmp_path, "gen2-fb-test")
    env_file = tmp_path / "kaggle-provider.env"
    env_file.write_text("KAGGLE_PHANROUTER_API_KEY=CANARY_P1\n", encoding="utf-8")
    phanthy_key = tmp_path / "phanthy-key"
    phanthy_key.write_text("CANARY_FB1\n", encoding="utf-8")

    models_tried: List[str] = []

    def transport_third_ok(endpoint: str, api_key: str, model: str, sys_p: str, usr_p: str, timeout: float):
        models_tried.append(model)
        if model in {"qwen4-35b-a3b", "phanthy.com/deepseek-v4"}:
            return None, "http_error"
        return _sample_valid_summary_json(), None

    store = RunSummaryStore(
        cache_path=tmp_path / ".cache" / "run_summaries.json",
        primary_env_path=env_file,
        phanthy_api_key_path=phanthy_key,
        transport=transport_third_ok,
    )
    res, err, status = store.generate_run_summary("gen2-fb-test", rdir)
    assert status == 200 and err is None and res is not None
    assert res["model_used"] == "deepseek-v4.1-flash-1017"
    assert models_tried == ["qwen4-35b-a3b", "phanthy.com/deepseek-v4", "deepseek-v4.1-flash-1017"]

    # Zero active runs returns immediately without calling LLM
    zero_calls: List[str] = []
    store_zero = RunSummaryStore(
        cache_path=tmp_path / ".cache" / "run_summaries_z.json",
        primary_env_path=env_file,
        phanthy_api_key_path=phanthy_key,
        transport=lambda *a: (zero_calls.append("called") or "", None),
    )
    zres, zerr, zst = store_zero.generate_overview_running_summary([])
    assert zst == 200 and zerr is None and zres is not None
    assert zres["active_count"] == 0 and zres["runs"] == [] and zres["model_used"] is None
    assert zero_calls == []

    # >8 active runs bounded strictly to 8
    many_pairs: List[Tuple[Dict[str, Any], Path]] = []
    for i in range(11):
        rid = f"gen2-many-{i:02d}"
        d = _make_sample_gen2_run(tmp_path / "many", rid)
        many_pairs.append(({"run_id": rid, "competition": "c", "line": "kaggle", "phase": "research"}, d))

    seen_prompts: List[str] = []

    def transport_many(endpoint: str, api_key: str, model: str, sys_p: str, usr_p: str, timeout: float):
        seen_prompts.append(usr_p)
        return (
            json.dumps(
                {
                    "digest": "8路实验并行推进。",
                    "runs": [
                        {
                            "run_id": f"gen2-many-{i:02d}",
                            "health": "healthy",
                            "health_label": "正常推进",
                            "headline": "正常推进",
                            "watch_next": "观察下次评分",
                        }
                        for i in range(8)
                    ],
                },
                ensure_ascii=False,
            ),
            None,
        )

    store_many = RunSummaryStore(
        cache_path=tmp_path / ".cache" / "run_summaries_m.json",
        primary_env_path=env_file,
        phanthy_api_key_path=phanthy_key,
        transport=transport_many,
    )
    mres, merr, mst = store_many.generate_overview_running_summary(many_pairs)
    assert mst == 200 and merr is None and mres is not None
    assert mres["active_count"] == 8 and len(mres["runs"]) == 8
    assert "gen2-many-08" not in seen_prompts[0]


def test_p1_1_forbidden_truth_lockbox_symlink_rejection(tmp_path: Path) -> None:
    """P1 #1: Reject symlinks pointing into lockbox/host_truth/sealed/gen2-tasks even inside run_dir."""
    rdir = _make_sample_gen2_run(tmp_path, "gen2-p1-symlink-test")
    for sub, token in (
        ("host_truth", "FORBIDDEN_HOST_TRUTH_INSIDE"),
        ("lockbox", "FORBIDDEN_LOCKBOX_INSIDE"),
        ("sealed", "FORBIDDEN_SEALED_INSIDE"),
        ("gen2-tasks", "FORBIDDEN_GEN2_TASKS_INSIDE"),
    ):
        d = rdir / sub
        d.mkdir(parents=True, exist_ok=True)
        secret_file = d / "secret.md"
        secret_file.write_text(token, encoding="utf-8")
        notes = rdir / "work" / "NOTES.md"
        if notes.exists() or notes.is_symlink():
            notes.unlink()
        notes.symlink_to(secret_file)
        ev = build_run_evidence_digest(rdir, run_id="gen2-p1-symlink-test")
        assert "notes_excerpt" not in ev
        assert token not in json.dumps(ev, ensure_ascii=False)


def test_p1_2_incomplete_read_triggers_fallback(tmp_path: Path) -> None:
    """P1 #2: IncompleteRead / HTTPException on primary GPU03 cleanly falls back to 127.0.0.1:8789."""
    class _BrokenResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, *_args):
            raise http.client.IncompleteRead(b'{"choices":')

    class _FakeOpener:
        def open(self, req, timeout=25.0):
            return _BrokenResp()

    with patch("board.run_summaries.build_opener", return_value=_FakeOpener()):
        content, err = default_chat_transport(
            "http://172.28.4.3:4000/v1/chat/completions",
            "SECRET_KEY_123",
            "qwen4-35b-a3b",
            "sys",
            "usr",
            5.0,
        )
    assert content is None
    assert err == "network_error"

    # Also verify _invoke_with_fallback catches HTTPException raised directly by a transport
    rdir = _make_sample_gen2_run(tmp_path, "gen2-p1-2-run")
    env_file = tmp_path / "kaggle-provider.env"
    env_file.write_text("KAGGLE_PHANROUTER_API_KEY=K1\n", encoding="utf-8")
    phanthy_key = tmp_path / "phanthy-key"
    phanthy_key.write_text("K2\n", encoding="utf-8")
    tried: List[str] = []

    def flaky_transport(endpoint: str, api_key: str, model: str, sys_p: str, usr_p: str, timeout: float):
        tried.append(model)
        if model == "qwen4-35b-a3b":
            raise http.client.IncompleteRead(b"partial")
        return _sample_valid_summary_json(), None

    store = RunSummaryStore(
        cache_path=tmp_path / ".cache" / "run_summaries.json",
        primary_env_path=env_file,
        phanthy_api_key_path=phanthy_key,
        transport=flaky_transport,
    )
    res, err2, st = store.generate_run_summary("gen2-p1-2-run", rdir)
    assert st == 200 and err2 is None and res is not None
    assert res["model_used"] == "phanthy.com/deepseek-v4"
    assert tried == ["qwen4-35b-a3b", "phanthy.com/deepseek-v4"]


def test_p1_4_signature_tracks_progress_log_and_cost_summary(tmp_path: Path) -> None:
    """P1 #4: Appending LIVE_PROGRESS.log or updating COST_SUMMARY.json flips stale=true."""
    rdir = _make_sample_gen2_run(tmp_path, "gen2-p1-4-sig")
    _write_json(rdir / "COST_SUMMARY.json", {"usd_spent": 1.0, "requests": 10})

    env_file = tmp_path / "kaggle-provider.env"
    env_file.write_text("KAGGLE_PHANROUTER_API_KEY=K1\n", encoding="utf-8")
    calls: List[int] = []

    def ok_transport(*_a):
        calls.append(1)
        return _sample_valid_summary_json(), None

    store = RunSummaryStore(
        cache_path=tmp_path / ".cache" / "run_summaries.json",
        primary_env_path=env_file,
        transport=ok_transport,
    )
    res, err, st = store.generate_run_summary("gen2-p1-4-sig", rdir)
    assert st == 200 and len(calls) == 1
    assert store.get_cached_run_summary("gen2-p1-4-sig", rdir)["stale"] is False

    # Append to LIVE_PROGRESS.log -> stale=true and POST refreshes
    time.sleep(0.02)
    with (rdir / "LIVE_PROGRESS.log").open("a", encoding="utf-8") as fh:
        fh.write("[2026-12-10 10:15:00 UTC] [EVAL] candidate e-009 scored 0.65\n")
    assert store.get_cached_run_summary("gen2-p1-4-sig", rdir)["stale"] is True
    res2, _, st2 = store.generate_run_summary("gen2-p1-4-sig", rdir, refresh=False)
    assert st2 == 200 and res2 is not None and res2["cached"] is False and len(calls) == 2

    # Update COST_SUMMARY.json -> stale=true and POST refreshes
    time.sleep(0.02)
    _write_json(rdir / "COST_SUMMARY.json", {"usd_spent": 2.5, "requests": 25})
    assert store.get_cached_run_summary("gen2-p1-4-sig", rdir)["stale"] is True
    res3, _, st3 = store.generate_run_summary("gen2-p1-4-sig", rdir, refresh=False)
    assert st3 == 200 and res3 is not None and res3["cached"] is False and len(calls) == 3


def test_p1_5_concurrent_older_refresh_cannot_overwrite_newer_cache(tmp_path: Path) -> None:
    """P1 #5: Older slow refresh finishing late must not overwrite newer summary in cache."""
    rdir = _make_sample_gen2_run(tmp_path, "gen2-p1-5-race")
    env_file = tmp_path / "kaggle-provider.env"
    env_file.write_text("KAGGLE_PHANROUTER_API_KEY=K1\n", encoding="utf-8")
    cache_file = tmp_path / ".cache" / "run_summaries.json"

    slow_entered = threading.Event()
    release_slow = threading.Event()
    call_idx = {"n": 0}
    idx_lock = threading.Lock()

    def race_transport(endpoint: str, api_key: str, model: str, sys_p: str, usr_p: str, timeout: float):
        with idx_lock:
            call_idx["n"] += 1
            mine = call_idx["n"]
        if mine == 1:
            slow_entered.set()
            release_slow.wait(timeout=5.0)
            payload = json.loads(_sample_valid_summary_json())
            payload["headline"] = "OLDER_STALE_SUMMARY"
            return json.dumps(payload, ensure_ascii=False), None
        payload = json.loads(_sample_valid_summary_json())
        payload["headline"] = "NEWER_FRESH_SUMMARY"
        return json.dumps(payload, ensure_ascii=False), None

    store = RunSummaryStore(
        cache_path=cache_file,
        primary_env_path=env_file,
        transport=race_transport,
    )
    out_slow: Dict[str, Any] = {}

    def run_slow():
        res, err, st = store.generate_run_summary("gen2-p1-5-race", rdir, refresh=True)
        out_slow["res"] = res
        out_slow["st"] = st

    t1 = threading.Thread(target=run_slow)
    t1.start()
    assert slow_entered.wait(timeout=3.0)
    time.sleep(0.02)

    # Faster newer refresh starts after slow and finishes first
    res_fast, err_fast, st_fast = store.generate_run_summary("gen2-p1-5-race", rdir, refresh=True)
    assert st_fast == 200 and err_fast is None and res_fast is not None
    assert res_fast["summary"]["headline"] == "NEWER_FRESH_SUMMARY"

    # Now let the older slow request finish
    release_slow.set()
    t1.join(timeout=5.0)
    assert out_slow["st"] == 200

    # Cache (in-memory and on-disk) MUST still hold NEWER_FRESH_SUMMARY
    cached_now = store.get_cached_run_summary("gen2-p1-5-race", rdir)
    assert cached_now["summary"]["headline"] == "NEWER_FRESH_SUMMARY"
    disk_doc = json.loads(cache_file.read_text(encoding="utf-8"))
    assert disk_doc["runs"]["gen2-p1-5-race"]["summary"]["headline"] == "NEWER_FRESH_SUMMARY"


def test_p1_7_overview_strict_exact_run_id_matching() -> None:
    """P1 #7: Do not loosely substring-match darvin-word329 onto darvin-word329-r2."""
    metas = [
        {"run_id": "darvin-word329", "competition": "word329", "line": "darvin", "phase": "research", "summary_text": "orig"},
        {"run_id": "darvin-word329-r2", "competition": "word329", "line": "darvin", "phase": "research", "summary_text": "r2-fallback"},
    ]
    llm_obj = {
        "digest": "两路实验状态汇总。",
        "runs": [
            {
                "run_id": "darvin-word329",
                "health": "healthy",
                "health_label": "正常推进",
                "headline": "R1 专属进展",
                "watch_next": "看 R1",
            }
        ],
    }
    validated = validate_overview_digest_payload(llm_obj, metas)
    assert validated is not None
    by_id = {r["run_id"]: r for r in validated["runs"]}
    assert by_id["darvin-word329"]["headline"] == "R1 专属进展"
    assert by_id["darvin-word329-r2"]["headline"] != "R1 专属进展"
    assert by_id["darvin-word329-r2"]["headline"] == "r2-fallback"


def test_p1_9_overview_includes_darvin_runs_outside_gen2_roots(tmp_path: Path) -> None:
    """P1 #9: Overview active summary discovers active runs under darvin_runs_dirs outside gen2_roots."""
    gen2_root = tmp_path / "disk4"
    external_darvin_root = tmp_path / "disk3" / "darvin-rsi"
    _make_sample_gen2_run(gen2_root / "rsi-competition", "gen2-kaggle-live", competition="ntl")
    _make_sample_gen2_run(external_darvin_root, "darvin-disk3-live", competition="word329", darvin=True)

    env_file = tmp_path / "kaggle-provider.env"
    env_file.write_text("KAGGLE_PHANROUTER_API_KEY=K1\n", encoding="utf-8")

    def fake_transport(endpoint: str, api_key: str, model: str, sys_p: str, usr_p: str, timeout: float):
        return (
            json.dumps(
                {
                    "digest": "两路实验都在运行。",
                    "runs": [
                        {
                            "run_id": "gen2-kaggle-live",
                            "health": "healthy",
                            "health_label": "正常推进",
                            "headline": "Kaggle 正常",
                            "watch_next": "看分数",
                        },
                        {
                            "run_id": "darvin-disk3-live",
                            "health": "healthy",
                            "health_label": "正常推进",
                            "headline": "Darvin disk3 正常",
                            "watch_next": "看收据",
                        },
                    ],
                },
                ensure_ascii=False,
            ),
            None,
        )

    run_sum_store = RunSummaryStore(
        cache_path=tmp_path / ".cache" / "run_summaries.json",
        primary_env_path=env_file,
        transport=fake_transport,
    )
    cfg = make_isolated_board_config(
        tmp_path,
        roots=[str(tmp_path / "empty_gen1")],
        gen2_roots=[str(gen2_root)],
        darvin_runs_dirs=[str(external_darvin_root)],
        gen2_state_dir=tmp_path / "empty_state",
        run_summary_cache_path=tmp_path / ".cache" / "run_summaries.json",
        launcher_jobs_path=None,
        gen1_archive_path=None,
    )
    store = BoardStateStore(
        cfg,
        systemd_discoverer=lambda: [],
        disk_discoverer=lambda roots: [],
        cockpit_fetcher=lambda url, timeout: None,
        run_summary_store=run_sum_store,
    )
    res, err, st = store.generate_overview_running_ai_summary(refresh=True)
    assert st == 200 and err is None and res is not None
    assert res["active_count"] == 2
    ids = {r["run_id"] for r in res["runs"]}
    assert ids == {"gen2-kaggle-live", "darvin-disk3-live"}


def test_ux_filter_expired_helps_excluded_from_open_help(tmp_path: Path) -> None:
    """UX fix: Expired or non-open help entries must NOT be passed as active open_help blockers."""
    now = 1_800_000_000.0
    raw = [
        {"id": "h-expired-phase", "phase": "expired", "blocking": True, "expires": now - 500},
        {"id": "h-open-but-expired-ts", "phase": "open", "blocking": True, "expires": now - 10},
        {"id": "h-answered", "phase": "answered", "blocking": False},
        {"id": "h-open-valid", "phase": "open", "blocking": True, "expires": now + 3600, "question": "need review"},
        {"id": "h-open-no-exp", "phase": "open", "blocking": False, "topic": "quota"},
    ]
    active = filter_active_open_helps(raw, now=now)
    assert [h["id"] for h in active] == ["h-open-valid", "h-open-no-exp"]

    # Run with ONLY expired help must have neither `help` nor `open_help` in evidence
    rdir = _make_sample_gen2_run(tmp_path, "darvin-expired-help-only", darvin=True)
    board = json.loads((rdir / "BOARD_SUMMARY.json").read_text(encoding="utf-8"))
    board["help"] = [{"id": "help-old", "phase": "expired", "blocking": True, "expires": now - 100}]
    _write_json(rdir / "BOARD_SUMMARY.json", board)
    ev = build_run_evidence_digest(rdir, run_id="darvin-expired-help-only", now=now)
    assert "help" not in ev
    assert "open_help" not in ev

    # Run with valid unexpired open help exposes `open_help`
    board["help"].append({"id": "help-live", "phase": "open", "blocking": True, "expires": now + 600})
    _write_json(rdir / "BOARD_SUMMARY.json", board)
    ev2 = build_run_evidence_digest(rdir, run_id="darvin-expired-help-only", now=now)
    assert "help" not in ev2
    assert len(ev2.get("open_help") or []) == 1
    assert ev2["open_help"][0]["id"] == "help-live"


def test_progress_log_noise_filtering_and_expanded_limits(tmp_path: Path) -> None:
    rdir = _make_sample_gen2_run(tmp_path, "gen2-enveda-expanded", competition="enveda")
    bs = json.loads((rdir / "BOARD_SUMMARY.json").read_text(encoding="utf-8"))
    bs["subscription_quota"] = {"policy": "pause", "used_percent": 100.0, "quota_limit": 0, "pause_until": None, "low": False}
    _write_json(rdir / "BOARD_SUMMARY.json", bs)

    long_notes = "# Enveda Plan\n" + ("NOTE_BODY_" * 1400) + "\n# Final Milestone"
    long_falsified = "# Falsified\n" + ("DEAD_END_" * 550) + "\n# Last Entry"
    assert 12000 < len(long_notes) < MAX_NOTES_CHARS
    assert 4500 < len(long_falsified) < MAX_FALSIFIED_CHARS
    (rdir / "work" / "NOTES.md").write_text(long_notes, encoding="utf-8")
    (rdir / "work" / "FALSIFIED.md").write_text(long_falsified, encoding="utf-8")

    prog_lines = []
    for i in range(80):
        prog_lines.append(f"[2026-12-14 06:{i % 60:02d}:00 UTC] [SUMMARY] elapsed={i}m rem=5h phase=research gpu1 0/81920MiB 0%")
        prog_lines.append(f"[2026-12-14 06:{i % 60:02d}:01 UTC] [TELEMETRY] cpu=800% mem=12G")
        prog_lines.append(f"[2026-12-14 06:{i % 60:02d}:02 UTC] [HEARTBEAT] tick={i}")
        prog_lines.append(f"[2026-12-14 06:{i % 60:02d}:03 UTC] [EGRESS] silent_block telemetry endpoint")
        if i % 10 == 0:
            prog_lines.append(f"[2026-12-14 06:{i % 60:02d}:05 UTC] [EVAL] candidate e-{i:03d} dev_score=0.{750 + i}")
    (rdir / "LIVE_PROGRESS.log").write_text("\n".join(prog_lines) + "\n", encoding="utf-8")

    with patch("board.run_summaries._query_container_active_processes", return_value=[]):
        digest = build_run_evidence_digest(rdir, run_id="gen2-enveda-expanded")

    assert "# Final Milestone" in digest["notes_excerpt"] and len(digest["notes_excerpt"]) == len(long_notes)
    assert "# Last Entry" in digest["falsified_tail"] and len(digest["falsified_tail"]) == len(long_falsified)
    lp = digest["live_progress_tail"]
    for noise in ("[SUMMARY]", "[TELEMETRY]", "[HEARTBEAT]", "silent_block telemetry"):
        assert noise not in lp
    assert "[EVAL] candidate e-070" in lp and "[EVAL] candidate e-000" in lp
    sq = digest["subscription_quota"]
    assert sq["quota_limit"] == 0 and sq["policy"] == "pause" and sq["low"] is False and sq["used_percent"] == 100.0
    assert len(json.dumps(digest, ensure_ascii=False, separators=(",", ":"))) <= MAX_EVIDENCE_CHARS

    only_summary = filter_progress_log_lines([f"[2026-12-14 06:0{i}:00 UTC] [SUMMARY] tick={i}" for i in range(6)])
    assert len(only_summary) == 3 and "tick=5" in only_summary[-1]


def test_container_active_processes_redaction_and_silent_degradation(tmp_path: Path) -> None:
    fake_top = (
        "PID   %CPU ELAPSED STAT COMMAND\n"
        "101   0.0  01:12:00 Ss  /bin/bash /entrypoint.sh\n"
        "2353 640.5 00:18:44 Rl  python3 search_arc.py --workers 8 --api-key=SUPER_SECRET_123\n"
        "2401  12.3 00:04:10 S   python3 rerank_cpu.py\n"
    )
    ok_res = subprocess.CompletedProcess(args=["docker"], returncode=0, stdout=fake_top, stderr="")
    with patch("board.run_summaries.subprocess.run", return_value=ok_res):
        procs = _query_container_active_processes("gen2-enveda-box-01")
    assert len(procs) == 2 and procs[0]["pid"] == "2353" and procs[0]["cpu_pct"] == 640.5
    assert "SUPER_SECRET_123" not in procs[0]["cmd"] and "<redacted>" in procs[0]["cmd"]
    assert procs[1]["pid"] == "2401"

    with patch("board.run_summaries.subprocess.run", side_effect=FileNotFoundError("no docker")):
        assert _query_container_active_processes("gen2-enveda-box-01") == []
    with patch("board.run_summaries.subprocess.run", side_effect=subprocess.TimeoutExpired("docker", 2.0)):
        assert _query_container_active_processes("gen2-enveda-box-01") == []
    fail_res = subprocess.CompletedProcess(args=["docker"], returncode=1, stdout="", stderr="No such container")
    with patch("board.run_summaries.subprocess.run", return_value=fail_res):
        assert _query_container_active_processes("gen2-enveda-box-01") == []
    assert _query_container_active_processes("../bad;ref") == []

    for phase, expect_called in (("research", True), ("sealed", False)):
        rdir = _make_sample_gen2_run(tmp_path, f"gen2-{phase}-cpu", phase=phase)
        ls = json.loads((rdir / "LIVE_STATUS.json").read_text(encoding="utf-8"))
        ls["container_id"] = "gen2-enveda-box-01"
        _write_json(rdir / "LIVE_STATUS.json", ls)
        with patch("board.run_summaries.subprocess.run", return_value=ok_res) as m_run:
            ev = build_run_evidence_digest(rdir, run_id=f"gen2-{phase}-cpu")
            assert m_run.called is expect_called
            assert (len(ev.get("container_active_processes") or []) == 2) if expect_called else ("container_active_processes" not in ev)


def test_active_work_logs_window_budget_and_lockbox_isolation(tmp_path: Path) -> None:
    now = 1_800_000_000.0
    rdir = _make_sample_gen2_run(tmp_path, "gen2-work-logs-test", phase="research")

    arc_log = rdir / "work" / "arc.log"
    arc_log.write_text("CELL arc iter=100 score=0.7998\n" * 200, encoding="utf-8")
    os.utime(arc_log, (now - 15, now - 15))

    nested = rdir / "work" / "mini" / "qf_out.log"
    nested.parent.mkdir(parents=True, exist_ok=True)
    nested.write_text("QF_PROGRESS step=42 cpu_active=true\n", encoding="utf-8")
    os.utime(nested, (now - 60, now - 60))

    stale = rdir / "work" / "old.log"
    stale.write_text("OLD_STALE_LOG_SHOULD_NOT_APPEAR\n", encoding="utf-8")
    os.utime(stale, (now - 600, now - 600))

    for forbidden_dir, token in (
        ("lockbox", "FORBIDDEN_LOCKBOX_LOG_TOKEN"),
        ("truth", "FORBIDDEN_TRUTH_LOG_TOKEN"),
        ("host_truth", "FORBIDDEN_HOST_TRUTH_LOG_TOKEN"),
        ("sealed", "FORBIDDEN_SEALED_LOG_TOKEN"),
    ):
        fdir = rdir / "work" / forbidden_dir
        fdir.mkdir(parents=True, exist_ok=True)
        fp = fdir / "leak.log"
        fp.write_text(token + "\n", encoding="utf-8")
        os.utime(fp, (now - 5, now - 5))

    outside = tmp_path / "outside_truth.log"
    outside.write_text("OUTSIDE_SYMLINK_LOG_TOKEN\n", encoding="utf-8")
    os.utime(outside, (now - 5, now - 5))
    (rdir / "work" / "escape.log").symlink_to(outside)

    logs = _collect_active_work_logs(rdir, now=now)
    assert [item["path"] for item in logs] == ["work/arc.log", "work/mini/qf_out.log"]
    assert sum(len(item["tail"]) for item in logs) <= MAX_WORK_LOG_CHARS

    with patch("board.run_summaries._query_container_active_processes", return_value=[]):
        ev = build_run_evidence_digest(rdir, run_id="gen2-work-logs-test", now=now)
    serialized = json.dumps(ev, ensure_ascii=False)
    assert "work/arc.log" in serialized and "work/mini/qf_out.log" in serialized
    for forbidden in (
        "OLD_STALE_LOG_SHOULD_NOT_APPEAR",
        "FORBIDDEN_LOCKBOX_LOG_TOKEN",
        "FORBIDDEN_TRUTH_LOG_TOKEN",
        "FORBIDDEN_HOST_TRUTH_LOG_TOKEN",
        "FORBIDDEN_SEALED_LOG_TOKEN",
        "OUTSIDE_SYMLINK_LOG_TOKEN",
    ):
        assert forbidden not in serialized
