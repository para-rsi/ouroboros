"""Tests for strictly read-only Gen 2 run bundle & Launcher resource pack inspector."""

from __future__ import annotations

import gzip
import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pytest

import board.bundle_inspector as bundle_inspector_mod
import board.gen2 as gen2_mod
import board.summaries as summaries_mod
from board.bundle_inspector import (
    MAX_BUNDLE_FILE_BYTES,
    inspect_gen2_run_bundle,
    inspect_launcher_bundle,
    read_gen2_run_bundle_file,
    read_launcher_bundle_file,
)
from board.cache import BoardStateStore
from board.config import BoardConfig
from board.gen2 import read_gen2_notes
from board.launcher import LauncherManager
from board.server import create_server
from tests.test_launcher import _build_fixture_env
from tests.test_v3_tree_next_and_json_writeban import _seed_published_tree_run


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_gen2_run_bundle_inspector_skills_research_and_security(tmp_path: Path) -> None:
    disk4 = tmp_path / "disk4"
    state_dir = tmp_path / "gen2-host"
    run_id = "gen2-ntl-demo-20261208-01"
    run_dir = disk4 / "rsi-competition-20261126" / run_id
    priv_dir = state_dir / run_id

    _write_json(run_dir / "BOARD_SUMMARY.json", {"schema": "gen2-thin-board-v1", "run_id": run_id, "phase": "research"})
    _write_text(run_dir / "LAUNCH_RECEIPT.md", "# Launch Receipt\nOK\n")
    _write_text(run_dir / "work" / "NOTES.md", "# Notes\nIter 1\n")
    _write_text(run_dir / "work" / "secret_draft.md", "SHOULD NOT BE LISTED OR READ\n")

    # public-skills with YAML frontmatter skill names
    _write_text(
        run_dir / "public-skills" / "00-rsi-breakthrough" / "SKILL.md",
        "---\nname: rsi-breakthrough\ndescription: break\n---\n# Breakthrough\n",
    )
    _write_text(
        run_dir / "public-skills" / "01-rsi-public-research" / "SKILL.md",
        "---\nname: rsi-public-research\n---\n# Research\n",
    )

    # dr, public-facts, public-config (including sensitive models.json that MUST be hidden/blocked), public-extensions
    _write_text(run_dir / "dr" / "dr-123" / "report.md", "# Deep Research Report\nFindings here.\n")
    _write_text(run_dir / "public-facts" / "V2A_FEEDBACK.md", "# Feedback\nFix overlap.\n")
    _write_text(run_dir / "public-config" / "OPENING.md", "# Opening\nDo work.\n")
    _write_json(run_dir / "public-config" / "models.json", {"providers": {"gen2": {"apiKey": "SECRET_KEY_123"}}})
    _write_text(run_dir / "public-extensions" / "async-runtime.ts", "export const ok = true;\n")

    # Binary zip + oversized markdown + symlink escape + private secret
    (run_dir / "dr" / "archive.zip").write_bytes(b"PK\x03\x04binarydata")
    _write_text(run_dir / "dr" / "huge.md", "A" * (MAX_BUNDLE_FILE_BYTES + 4096))
    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("TOP_SECRET", encoding="utf-8")
    (run_dir / "public-config" / "escape.md").symlink_to(outside_secret)
    _write_json(priv_dir / "RUN.json", {"run_id": run_id, "run_path": str(run_dir)})
    _write_json(priv_dir / "SECRET_PRIV.json", {"token": "PRIV"})

    bundle, err = inspect_gen2_run_bundle(run_id, [str(disk4)], state_dir=state_dir)
    assert err is None and bundle is not None
    assert bundle["mode"] == "run"
    assert bundle["skills_detected"] == ["rsi-breakthrough", "rsi-public-research"]
    assert bundle["research_count"] == 3  # report.md, huge.md, V2A_FEEDBACK.md

    secs = {s["id"]: s for s in bundle["sections"]}
    cfg_paths = {it["rel_path"] for it in secs["config"]["items"]}
    assert "OPENING.md" in cfg_paths
    assert "models.json" not in cfg_paths
    assert "escape.md" not in cfg_paths

    dr_items = {it["rel_path"]: it for it in secs["research"]["items"]}
    assert dr_items["archive.zip"]["readable"] is False
    assert dr_items["dr-123/report.md"]["title"] == "Deep Research Report"

    doc_paths = {it["rel_path"] for it in secs["run_docs"]["items"]}
    assert "LAUNCH_RECEIPT.md" in doc_paths
    assert "work/NOTES.md" in doc_paths
    assert "work/secret_draft.md" not in doc_paths

    # Valid reads + truncation
    f_sk, e_sk = read_gen2_run_bundle_file(run_id, "skills", "00-rsi-breakthrough/SKILL.md", [str(disk4)], state_dir=state_dir)
    assert e_sk is None and f_sk is not None and "rsi-breakthrough" in f_sk["content"]

    f_big, e_big = read_gen2_run_bundle_file(run_id, "research", "huge.md", [str(disk4)], state_dir=state_dir)
    assert e_big is None and f_big is not None
    assert f_big["truncated"] is True
    assert len(f_big["content"]) == MAX_BUNDLE_FILE_BYTES

    # Security rejections
    assert read_gen2_run_bundle_file(run_id, "config", "models.json", [str(disk4)], state_dir=state_dir)[1] == "forbidden_path"
    assert read_gen2_run_bundle_file(run_id, "config", "escape.md", [str(disk4)], state_dir=state_dir)[1] == "forbidden_path"
    assert read_gen2_run_bundle_file(run_id, "config", "../work/secret_draft.md", [str(disk4)], state_dir=state_dir)[1] == "invalid_path"
    assert read_gen2_run_bundle_file(run_id, "run_docs", "work/secret_draft.md", [str(disk4)], state_dir=state_dir)[1] == "forbidden_path"
    assert read_gen2_run_bundle_file(run_id, "research", "archive.zip", [str(disk4)], state_dir=state_dir)[1] == "binary_file_not_readable"


def test_launcher_bundle_inspector_and_http_endpoints(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr = fx["mgr"]

    # Populate default_skills_dir
    skills_root = tmp_path / "rsi-skills-2.0.0"
    _write_text(skills_root / "GOAL.md", "# GOAL\nBeat SOTA\n")
    _write_text(skills_root / "skills" / "rsi-breakthrough" / "SKILL.md", "---\nname: rsi-breakthrough\n---\n")
    _write_text(skills_root / "skills" / "rsi-verify-deliver" / "SKILL.md", "---\nname: rsi-verify-deliver\n---\n")

    # Populate Kaggle task dir (t0, truth file that MUST be hidden, readonly mount with past-research + kaggle-models)
    tdir: Path = fx["task_dir"]
    _write_text(tdir / "t0" / "clean-pair.ipynb", '{"cells": []}\n')
    _write_text(tdir / "train_truth.csv", "id,target\n1,0\n")
    _write_json(tdir / "accounts.json", {"zhitaoz": {"key": "SECRET"}})

    ro_dir = tmp_path / "disk4" / "ntl-public-gen2"
    _write_text(ro_dir / "past-research" / "dr-ntl.md", "# Past NTL Research\nInsights.\n")
    _write_text(ro_dir / "kaggle-models" / "qwen3-8b" / "weights.bin", "binary")
    _write_text(ro_dir / "kaggle-models" / "llama-3-8b" / "weights.bin", "binary")

    # Patch kaggle_contract.json to mount readonly
    cpath = tdir / "kaggle_contract.json"
    cdoc = json.loads(cpath.read_text(encoding="utf-8"))
    cdoc["readonly"] = {"ntl-public": str(ro_dir)}
    cpath.write_text(json.dumps(cdoc), encoding="utf-8")
    _seed_published_tree_run(
        mgr,
        "gen2-ntl-inspector-tree",
        metric=cdoc["metric"],
        competition_type=cdoc["type"],
        fixed_split=str(cdoc.get("fixed_split") or ""),
    )

    # 1) Warm startpoint with default_skills=True, tree_enabled=True
    b_warm, err_w = inspect_launcher_bundle(
        mgr,
        gen2_runs=fx["gen2_runs"],
        default_skills_dir=skills_root,
        target_id="kaggle:name-that-llm", tree_enabled=True, tree_source_id="gen2-ntl-inspector-tree",
    )
    assert err_w is None and b_warm is not None
    assert b_warm["skills_detected"] == ["rsi-breakthrough", "rsi-verify-deliver"]
    secs = {s["id"]: s for s in b_warm["sections"]}
    assert secs["skills"]["enabled"] is True
    assert secs["tree"]["enabled"] is True
    assert "TREE_NEXT.md" in {it["rel_path"] for it in secs["tree"]["items"]}
    tc_rels = {it["rel_path"] for it in secs["task_contract"]["items"]}
    assert "rules.md" in tc_rels
    assert "train_truth.csv" not in tc_rels
    assert "accounts.json" not in tc_rels
    assert "platform_config.json" not in tc_rels

    ro_items = {it["rel_path"]: it for it in secs["ro:ntl-public"]["items"]}
    assert ro_items["past-research/dr-ntl.md"]["readable"] is True
    assert ro_items["kaggle-models"]["kind"] == "dir_summary"
    assert set(ro_items["kaggle-models"]["dir_children"]) == {"llama-3-8b", "qwen3-8b"}

    # Reading readonly doc succeeds; reading truth/accounts fails
    f_dr, e_dr = read_launcher_bundle_file(
        mgr,
        gen2_runs=fx["gen2_runs"],
        default_skills_dir=skills_root,
        target_id="kaggle:name-that-llm",
        section_id="ro:ntl-public",
        rel_path="past-research/dr-ntl.md",
    )
    assert e_dr is None and f_dr is not None and "Insights." in f_dr["content"]
    assert read_launcher_bundle_file(
        mgr,
        gen2_runs=fx["gen2_runs"],
        default_skills_dir=skills_root,
        target_id="kaggle:name-that-llm",
        section_id="task_contract",
        rel_path="train_truth.csv",
    )[1] == "forbidden_path"

    # 2) Toggle default_skills=False & tree_enabled=False + clean startpoint
    b_off, err_off = inspect_launcher_bundle(
        mgr,
        gen2_runs=fx["gen2_runs"],
        default_skills_dir=skills_root,
        target_id="kaggle:name-that-llm",
        startpoint_id="clean:ntl-r6e",
        default_skills=False,
        tree_enabled=False,
    )
    assert err_off is None and b_off is not None
    assert b_off["skills_detected"] == []
    secs_off = {s["id"]: s for s in b_off["sections"]}
    assert secs_off["skills"]["enabled"] is False
    assert secs_off["tree"]["enabled"] is False

    # 3) Live HTTP endpoints via create_server
    # Add a minimal Gen 2 run under tmp_path/disk4 so /api/gen2/bundle works over HTTP too
    live_run_dir = tmp_path / "disk4" / "gen2-runs" / "http-bundle-r1"
    _write_json(live_run_dir / "BOARD_SUMMARY.json", {"schema": "gen2-thin-board-v1", "run_id": "http-bundle-r1", "phase": "sealed"})
    _write_text(live_run_dir / "public-skills" / "00-rsi-breakthrough" / "SKILL.md", "---\nname: rsi-breakthrough\n---\nHello\n")

    cfg = BoardConfig(
        host="127.0.0.1",
        port=0,
        roots=[str(tmp_path)],
        gen2_roots=[str(tmp_path / "disk4")],
        gen2_state_dir=tmp_path / "gen2-host",
        enable_live_kaggle=False,
        harvest_jobs_path=None,
        launcher_jobs_path=fx["jobs_path"],
        launcher_plans_path=fx["plans_path"],
        launcher_views_path=fx["views_path"],
        launcher_templates_path=fx["templates_path"],
        launcher_alerts_path=fx["alerts_path"],
        default_skills_dir=skills_root,
        operator_token=None,
        operator_token_file=None,
    )
    store = BoardStateStore(
        cfg,
        systemd_discoverer=lambda: [],
        disk_discoverer=lambda _roots: [],
        cockpit_fetcher=lambda _url, _to: None,
        launcher_manager=mgr,
    )
    srv = create_server(cfg, store)
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    th.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def get_json(path: str) -> Tuple[int, Dict[str, Any]]:
        try:
            with opener.open(f"{base}{path}", timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    try:
        st, rb = get_json("/api/gen2/bundle?run_id=http-bundle-r1")
        assert st == 200 and rb["skills_detected"] == ["rsi-breakthrough"]

        st, rf = get_json("/api/gen2/bundle/file?run_id=http-bundle-r1&section=skills&path=00-rsi-breakthrough/SKILL.md")
        assert st == 200 and "Hello" in rf["content"]

        st, rbad = get_json("/api/gen2/bundle/file?run_id=http-bundle-r1&section=skills&path=../secret")
        assert st == 400 and rbad["error"] == "invalid_path"

        st, rmiss = get_json("/api/gen2/bundle?run_id=nonexistent-run")
        assert st == 404 and rmiss["error"] == "run_not_found"

        st, lb = get_json("/api/launcher/bundle?target_id=kaggle:name-that-llm")
        assert st == 200 and lb["skills_detected"] == ["rsi-breakthrough", "rsi-verify-deliver"]

        st, lf = get_json(
            "/api/launcher/bundle/file?target_id=kaggle:name-that-llm&section="
            + urllib.parse.quote("ro:ntl-public")
            + "&path="
            + urllib.parse.quote("past-research/dr-ntl.md")
        )
        assert st == 200 and "Insights." in lf["content"]

        st, lforb = get_json("/api/launcher/bundle/file?target_id=kaggle:name-that-llm&section=task_contract&path=accounts.json")
        assert st == 403 and lforb["error"] == "forbidden_path"
    finally:
        srv.shutdown()
        srv.server_close()


def test_http_gzip_compression_and_fast_run_dir_lookup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fx = _build_fixture_env(tmp_path)
    disk4 = tmp_path / "disk4"
    state_dir = tmp_path / "gen2-host"
    run_id = "fast-gzip-run-r1"
    run_dir = disk4 / "gen2-runs" / run_id
    big_skill = "---\nname: rsi-demo\n---\n" + ("# Skill line for gzip payload threshold\n" * 60)
    big_notes = "# Experiment Notes\n\n" + ("Iteration verified local CV gain cleanly.\n" * 60)

    _write_json(run_dir / "BOARD_SUMMARY.json", {"schema": "gen2-thin-board-v1", "run_id": run_id, "phase": "sealed"})
    _write_text(run_dir / "public-skills" / "00-rsi-demo" / "SKILL.md", big_skill)
    _write_text(run_dir / "work" / "NOTES.md", big_notes)
    _write_json(state_dir / run_id / "RUN.json", {"run_id": run_id, "run_path": str(run_dir)})

    def _forbid_full_scan(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("discover_gen2_run_dirs should not run when fast-path resolves run_dir")

    monkeypatch.setattr(gen2_mod, "discover_gen2_run_dirs", _forbid_full_scan)
    monkeypatch.setattr(bundle_inspector_mod, "discover_gen2_run_dirs", _forbid_full_scan)

    # Direct fast-path via state_dir/<run_id>/RUN.json
    bundle, err = inspect_gen2_run_bundle(run_id, [str(disk4)], state_dir=state_dir)
    assert err is None and bundle is not None and bundle["skills_detected"] == ["rsi-demo"]
    file_doc, f_err = read_gen2_run_bundle_file(run_id, "skills", "00-rsi-demo/SKILL.md", [str(disk4)], state_dir=state_dir)
    assert f_err is None and file_doc is not None and "Skill line" in file_doc["content"]
    notes_doc, n_err = read_gen2_notes(run_id, [str(disk4)], state_dir=state_dir)
    assert n_err is None and notes_doc is not None and "Iteration verified" in notes_doc["content"]

    # Direct fast-path via known_run_dir even without RUN.json
    bundle2, err2 = inspect_gen2_run_bundle(
        run_id,
        [str(disk4)],
        state_dir=tmp_path / "empty-state",
        known_run_dir=run_dir,
    )
    assert err2 is None and bundle2 is not None and bundle2["skills_detected"] == ["rsi-demo"]

    cfg = BoardConfig(
        host="127.0.0.1",
        port=0,
        roots=[str(tmp_path)],
        gen2_roots=[str(disk4)],
        gen2_state_dir=state_dir,
        enable_live_kaggle=False,
        harvest_jobs_path=None,
        launcher_jobs_path=fx["jobs_path"],
        launcher_plans_path=fx["plans_path"],
        launcher_views_path=fx["views_path"],
        launcher_templates_path=fx["templates_path"],
        launcher_alerts_path=fx["alerts_path"],
        operator_token=None,
        operator_token_file=None,
    )
    store = BoardStateStore(
        cfg,
        systemd_discoverer=lambda: [],
        disk_discoverer=lambda _roots: [],
        cockpit_fetcher=lambda _url, _to: None,
        launcher_manager=fx["mgr"],
    )
    srv = create_server(cfg, store)
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    th.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def _fetch(path: str, accept_encoding: Optional[str]) -> Tuple[int, Dict[str, str], bytes]:
        headers = {}
        if accept_encoding is not None:
            headers["Accept-Encoding"] = accept_encoding
        req = urllib.request.Request(f"{base}{path}", headers=headers)
        with opener.open(req, timeout=5) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, hdrs, resp.read()

    try:
        st, hdrs, raw = _fetch(f"/api/gen2/notes?run_id={run_id}", "gzip, deflate")
        assert st == 200
        assert hdrs.get("content-encoding") == "gzip"
        assert hdrs.get("vary") == "Accept-Encoding"
        notes_payload = json.loads(gzip.decompress(raw).decode("utf-8"))
        assert "Iteration verified" in notes_payload["content"]

        st_b, hdrs_b, raw_b = _fetch(f"/api/gen2/bundle?run_id={run_id}", "gzip")
        assert st_b == 200
        assert hdrs_b.get("content-encoding") == "gzip"
        bundle_payload = json.loads(gzip.decompress(raw_b).decode("utf-8"))
        assert bundle_payload["skills_detected"] == ["rsi-demo"]

        # Accept-Encoding: gzip;q=0 and omitted must return plain uncompressed JSON
        st_q0, hdrs_q0, raw_q0 = _fetch(f"/api/gen2/bundle?run_id={run_id}", "gzip;q=0")
        assert st_q0 == 200 and "content-encoding" not in hdrs_q0
        assert json.loads(raw_q0.decode("utf-8"))["run_id"] == run_id

        st_id, hdrs_id, raw_id = _fetch(f"/api/gen2/bundle?run_id={run_id}", None)
        assert st_id == 200 and "content-encoding" not in hdrs_id
        assert json.loads(raw_id.decode("utf-8"))["run_id"] == run_id

        # BoardStateStore._gen2_runs cache fast-path also works without RUN.json
        (state_dir / run_id / "RUN.json").unlink()
        with store._lock:
            store._gen2_runs = [{"run_id": run_id, "name": run_id, "run_dir": str(run_dir)}]
        st_cached, _hdrs_cached, raw_cached = _fetch(f"/api/gen2/bundle?run_id={run_id}", "gzip")
        assert st_cached == 200
        assert json.loads(gzip.decompress(raw_cached).decode("utf-8"))["run_id"] == run_id
    finally:
        srv.shutdown()
        srv.server_close()


def test_summary_store_disabled_skips_evidence_io_and_launcher_prunes_expired_plans(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_path = tmp_path / "summary_cache.json"
    _write_json(
        cache_path,
        {
            "prompt_version": summaries_mod.PROMPT_VERSION,
            "saved_at": 1000.0,
            "summaries": {
                "obscura": {
                    "competition": "obscura",
                    "status_tag": "已封存",
                    "strategy": "固定摘要策略。",
                    "blocker": "无。",
                    "next_step": "无需重复扫描。",
                    "evidence_sig": "sig-1",
                    "prompt_version": summaries_mod.PROMPT_VERSION,
                    "updated_at": 1000.0,
                    "engine": "gateway",
                    "model": "phanrouter/deepseek-v4.1-flash-1017",
                    "model_label": "DS Flash",
                }
            },
        },
    )

    def _forbid_evidence(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("build_competition_evidence must not run when enable_auto=False")

    monkeypatch.setattr(summaries_mod, "build_competition_evidence", _forbid_evidence)

    sstore = summaries_mod.SummaryStore(
        portfolio_dir=None,
        memory_dir=tmp_path / "nonexistent-mem",
        cache_path=cache_path,
        enable_auto=False,
        clock=lambda: 2000.0,
    )
    standings = [{"competition": "obscura", "group": "board", "active_count": 0}]
    all_runs = [{"competition": "obscura", "run_id": "obscura-r1"}]
    sums, st = sstore.get_snapshot(standings, all_runs, {"obscura-r1": str(tmp_path / "missing-run")})
    assert st["enabled"] is False
    assert st["ready_count"] == 1
    assert sums["obscura"]["ready"] is True
    assert sums["obscura"]["status_tag"] == "已封存"

    # Expired launcher plans >300s past expires_at must be pruned on load and compacted on disk
    now = 5000.0
    plans_path = tmp_path / "cache" / "launcher_plans.json"
    _write_json(
        plans_path,
        {
            "schema": "rsi-launcher-plans-v1",
            "updated_at": 4000.0,
            "plans": {
                "active-plan": {"plan_id": "active-plan", "expires_at": now + 300.0, "created_at": now - 10.0},
                "grace-expired": {"plan_id": "grace-expired", "expires_at": now - 100.0, "created_at": now - 700.0},
                "stale-1": {"plan_id": "stale-1", "expires_at": now - 500.0, "created_at": now - 1400.0},
                "stale-2": {"plan_id": "stale-2", "expires_at": now - 5000.0, "created_at": now - 6000.0},
            },
        },
    )
    mgr = LauncherManager(jobs_path=None, plans_path=plans_path, clock=lambda: now)
    assert set(mgr._plans.keys()) == {"active-plan", "grace-expired"}
    persisted = json.loads(plans_path.read_text(encoding="utf-8"))
    assert set(persisted["plans"].keys()) == {"active-plan", "grace-expired"}
