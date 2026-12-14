"""Item #357 Board full-stack unit + real T + real K+P isolated integration tests."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict

import pytest

from board.bundle_inspector import inspect_launcher_bundle, read_launcher_bundle_file
from board.cache import BoardStateStore
from board.config import BoardConfig
from board.launcher import LauncherManager, _redact_secrets
from board.launcher.memory import (
    materialize_merged_bundle_via_t,
    probe_runner_memory_context_support,
    resolve_memory_plan,
)
from board.launcher.schema import _PARAM_BY_KEY, _strip_private_profile_keys
from board.server import ExperimentBoardHTTPServer
from tests.test_launcher import _build_fixture_env

REAL_T_REPO = Path("/mnt/zt/disk4/board-memory-357-20261214/T/candidate-repo")
REAL_K_REPO = Path("/tmp/k357")
REAL_K_PYTHON = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/.venv/bin/python")


def _write_published_ulocal_run(
    output_root: Path,
    state_root: Path,
    run_id: str,
    *,
    competition: str = "name-that-llm",
    kaggle_contract: Dict[str, Any] | None = None,
    tree_text: str | None = None,
    brief_text: str | None = None,
    action: str = "promote",
    dev_score: float | None = 0.88,
    public_lb: float | None = 0.87,
    ruler_id: str = "ruler-v1-demo-fixed",
    candidate_id: str = "cand-demo-001",
    create_promoted_dir: bool = True,
    revoked_tree: bool = False,
    materials_file: str | None = None,
) -> Path:
    rdir = output_root / run_id
    ulocal = rdir / "u-local"
    ulocal.mkdir(parents=True, exist_ok=True)
    priv = state_root / run_id
    priv.mkdir(parents=True, exist_ok=True)

    (priv / "RUN.json").write_text(
        json.dumps({"run_id": run_id, "phase": "sealed", "writer_exited_at": 1797100000.0}),
        encoding="utf-8",
    )
    kc = dict(kaggle_contract) if isinstance(kaggle_contract, dict) else {"competition": competition, "metric": "logloss", "type": "csv"}
    kc.setdefault("competition", competition)
    eff_metric = str(kc.get("metric") or "logloss")
    eff_type = str(kc.get("type") or "csv")
    (priv / "JUDGE.json").write_text(
        json.dumps({"task": "kaggle", "kaggle": kc}),
        encoding="utf-8",
    )
    if brief_text is not None:
        (ulocal / "DEV_BRIEF_NEXT.md").write_text(brief_text, encoding="utf-8")
    tree_path = None
    tree_size = 0
    tree_sha = ""
    if tree_text is not None:
        tp = ulocal / "TREE_NEXT.md"
        tp.write_text(tree_text, encoding="utf-8")
        tree_path = tp
        tree_bytes = tp.read_bytes()
        tree_size = len(tree_bytes)
        tree_sha = hashlib.sha256(tree_bytes).hexdigest()
        (ulocal / "PUBLISH_META.json").write_text(
            json.dumps({
                "run_id": run_id,
                "competition": competition,
                "line": "kaggle",
                "sealed": True,
                "publish_authorized": True,
                "metric": eff_metric,
                "competition_type": eff_type,
            }),
            encoding="utf-8",
        )
        meta_dir = output_root / f"{run_id}.meta" / "att-001"
        meta_dir.mkdir(parents=True, exist_ok=True)
        (meta_dir / "tree_next_handoff.json").write_text(
            json.dumps({
                "schema": "scheme-a-tree-next-handoff-v1",
                "run_id": run_id,
                "line": "kaggle",
                "target_slug": competition,
                "sealed": True,
                "metric": eff_metric,
                "competition_type": eff_type,
                "tree_next_path": str(tp.resolve()),
                "tree_next_sha256": tree_sha,
            }),
            encoding="utf-8",
        )
    if materials_file:
        mb = ulocal / "readonly_notes_bundle"
        mb.mkdir(parents=True, exist_ok=True)
        (mb / materials_file).write_text("# historical notes\n", encoding="utf-8")

    use_agent = bool(tree_text is not None and tree_size <= 12000)
    u_report: Dict[str, Any] = {
        "status": "ok",
        "lane": "live",
        "task": "kaggle",
        "competition": competition,
        "run_id": run_id,
        "semantic_ruler_id": ruler_id,
    }
    if use_agent:
        u_report["tech_memory_summary"] = {"mode_requested": "agent", "mode_effective": "agent", "fallback_used": False}
        u_report["agent_tree_verification"] = {
            "ok": True,
            "size_bytes": tree_size,
            "tree_sha256": tree_sha,
            "g2": {"ok": True},
            "g5": {"ok": True},
            "authority": {"ok": True},
        }
    (ulocal / "U_REPORT.json").write_text(json.dumps(u_report), encoding="utf-8")
    (ulocal / "PUBLISH_META.json").write_text(
        json.dumps({
            "schema": "u-local-publish-meta-v1",
            "run_id": run_id,
            "line": "kaggle",
            "target_slug": competition,
            "competition": competition,
            "sealed": True,
            "phase": "sealed",
            "writer_exited_at": 1797100000.0,
            "publish_authorized": bool(tree_text is not None),
            "metric": eff_metric,
            "competition_type": eff_type,
            "tree_next_present": bool(tree_text is not None),
        }),
        encoding="utf-8",
    )
    if revoked_tree:
        (ulocal / "PUBLISH_STATE.json").write_text(
            json.dumps({"tree_revoked": True, "reason": "manual_revoke"}),
            encoding="utf-8",
        )
    promo_doc: Dict[str, Any] = {
        "schema": "t0-promotion-v1",
        "run_id": run_id,
        "lane": "live",
        "action": action,
        "metric": eff_metric,
        "direction": 1,
        "semantic_ruler_id": ruler_id,
        "promoted_candidate": {
            "candidate_id": candidate_id,
            "dev_score": dev_score,
            "ruler_id": ruler_id,
            "artifact_sha": "a" * 64,
            "entry_sha256": "b" * 64,
        },
    }
    if public_lb is not None:
        promo_doc["public_lb_score"] = public_lb
    (ulocal / "T0_PROMOTION.json").write_text(json.dumps(promo_doc), encoding="utf-8")
    if create_promoted_dir and action == "promote":
        pdir = priv / "host" / "promoted" / candidate_id
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "candidate.py").write_text("print('promoted')\n", encoding="utf-8")
    return rdir


def _enable_v2_on_fixture_runner(fx: Dict[str, Any]) -> None:
    """Mark fixture stub kaggle script as supporting #357 memory/context and --context-reset."""
    mgr: LauncherManager = fx["mgr"]
    sc = mgr.kaggle_repo_dir / "scripts" / "gen2_run.py"
    sc.write_text("# SUPPORTS_MEMORY_V2 --context-reset --profile --preflight-only\n", encoding="utf-8")
    prof_py = mgr.kaggle_repo_dir / "integrations" / "gen2_thin" / "profile.py"
    prof_py.parent.mkdir(parents=True, exist_ok=True)
    prof_py.write_text('ALLOWED = {"context", "memory", "memory_bindings", "save_assets"}\n', encoding="utf-8")


# ── 1. Unit tests: redaction, private key stripping, interlocks, legacy compat ──


def test_redact_preserves_numeric_tokens_and_redacts_secrets() -> None:
    sample = {
        "context": {"auto_compact": True, "reset_interval_sec": 1800, "reset_context_tokens": 120000},
        "tokens": 45678,
        "api_token": "sk-secret-value",
        "reset_context_tokens_str": "not-a-number",
        "memory_bindings": [{"source_id": "run:a", "brief_path": "/secret/path"}],
        "memory_tree_path": "/tmp/merged/TREE.md",
    }
    red = _redact_secrets(sample)
    assert red["context"]["reset_context_tokens"] == 120000
    assert red["tokens"] == 45678
    assert red["api_token"] == "[REDACTED]"
    assert red["reset_context_tokens_str"] == "[REDACTED]"

    pub = _strip_private_profile_keys(sample)
    assert "memory_bindings" not in pub
    assert "memory_tree_path" not in pub
    assert pub["context"]["reset_context_tokens"] == 120000


def test_preflight_rejects_client_private_keys_and_interlocks_save_assets(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    _enable_v2_on_fixture_runner(fx)
    mgr: LauncherManager = fx["mgr"]

    plan, err, code = mgr.preflight({
        "line": "kaggle",
        "target_id": "kaggle:name-that-llm",
        "mode": "default",
        "overrides": {"memory_bindings": [{"source_id": "run:x"}]},
    })
    assert plan is None and code == 400 and "forbidden_private_key" in str(err)

    plan2, err2, code2 = mgr.preflight({
        "line": "kaggle",
        "target_id": "kaggle:name-that-llm",
        "mode": "default",
        "overrides": {"post_run_auto_u_local": False, "post_run_save_assets": True},
    })
    assert plan2 is None and code2 == 400 and "save_assets_requires_auto_u_local" in str(err2)


def test_explicit_empty_memory_roundtrip_template_and_hook(tmp_path: Path) -> None:
    """Select multi-source -> clear to [] -> save template -> reload -> preflight -> explicit memory.sources=[]."""
    fx = _build_fixture_env(tmp_path)
    _enable_v2_on_fixture_runner(fx)
    mgr: LauncherManager = fx["mgr"]

    # Create a real u-local run so target has available memory_sources
    _write_published_ulocal_run(
        mgr.kaggle_output_root, mgr.gen2_state_dir, "gen2-ntl-20261213-010000-aaaa",
        competition="name-that-llm",
        tree_text="# Tree A\n- `EXP-1` alpha\n", brief_text="# Brief A\n",
    )
    cat = mgr.get_catalog()
    t = next(x for x in cat["targets"] if x["id"] == "kaggle:name-that-llm")
    assert any(s["source_id"] == "run:gen2-ntl-20261213-010000-aaaa" for s in t["memory_sources"])

    # Save template with explicitly cleared memory_sources=[]
    saved, serr, scode = mgr.save_template({
        "name": "explicit-empty-tpl",
        "line": "kaggle",
        "target_id": "kaggle:name-that-llm",
        "mode": "default",
        "values": {},
        "overrides": {"memory_sources": [], "memory_delivery_mode": "manual", "isolate_cache": True},
    })
    assert serr is None and scode == 200
    tpls = mgr.get_templates()["templates"]
    reloaded = next(x for x in tpls if x["name"] == "explicit-empty-tpl")
    assert reloaded["overrides"]["memory_sources"] == []

    # Preflight using reloaded template overrides
    captured_profiles = []
    orig_runner = mgr._runner

    def _spy_runner(cmd, **kwargs):
        if "--preflight-only" in cmd:
            pidx = cmd.index("--profile") + 1
            captured_profiles.append(json.loads(Path(cmd[pidx]).read_text(encoding="utf-8")))
            return subprocess.CompletedProcess(
                cmd, 0,
                stdout=json.dumps({
                    "ok": True,
                    "purity_tag": "warm_stripped_clean",
                    "can_context_reset": True,
                    "context": {"auto_compact": True, "reset_interval_sec": 0, "reset_context_tokens": 0},
                    "memory_summary": {"sources": [], "delivery": {"source_id": None, "reason": "explicit_empty"}},
                    "mounted_readonly_files": [],
                    "opening_md_preview": "# OPENING",
                    "resolved_policy": {"model": "gpt-6.2-astra"},
                }),
                stderr="",
            )
        return orig_runner(cmd, **kwargs)

    mgr._runner = _spy_runner
    plan, err, code = mgr.preflight({
        "line": "kaggle",
        "target_id": "kaggle:name-that-llm",
        "mode": "default",
        "overrides": reloaded["overrides"],
    })
    assert err is None and code == 200 and plan is not None
    assert len(captured_profiles) == 1
    prof = captured_profiles[0]
    assert prof["memory"] == {"sources": [], "delivery_mode": "manual"}
    assert prof["memory_bindings"] == []
    assert prof["context"] == {"auto_compact": True, "reset_interval_sec": 0, "reset_context_tokens": 0}
    assert prof["post_run"]["save_assets"] is True
    # Public preview must strip private keys!
    assert "memory_bindings" not in plan["launch_profile_preview"]
    assert "memory_tree_path" not in plan["launch_profile_preview"]
    assert plan["can_context_reset"] is True
    assert plan["post_run_executor"] == "board_exec_stop_post_hook"

    # Hook must carry --explicit-prior-mode and --save-assets/--no-save-assets + --attempt-id
    hook_src = mgr._build_post_run_hook_script(
        run_id="run-empty-1",
        run_dir=mgr.kaggle_output_root / "run-empty-1",
        meta_dir=mgr.kaggle_output_root / "run-empty-1.meta" / "att-1",
        attempt_id="att-1",
        unit_name="unit-1.service",
        line="kaggle",
        target_id="kaggle:name-that-llm",
        target_name="name-that-llm",
        post_run={"auto_u_local": True, "update_tree_if_uncontested": False, "save_assets": False, "notify_on_complete": True},
        tree_path=None,
        tree_writeback_reserved=False,
        python_path=sys.executable,
        target_slug="name-that-llm",
        prior_u_local_dirs=[],
        explicit_memory_mode=True,
    )
    assert '"explicit_memory_mode": true' in hook_src
    assert '"save_assets": false' in hook_src
    assert "--explicit-prior-mode" in hook_src
    assert "--no-save-assets" in hook_src
    assert "--attempt-id" in hook_src


def test_legacy_runner_blocks_non_default_v2_and_allows_default_compat(tmp_path: Path) -> None:
    """Old runner without #357 support keeps defaults working (no new keys injected), rejects non-default #357."""
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    # Non-default context reset interval on legacy runner -> fail-closed 400
    plan, err, code = mgr.preflight({
        "line": "kaggle",
        "target_id": "kaggle:name-that-llm",
        "mode": "default",
        "overrides": {"context_reset_interval_min": 30},
    })
    assert plan is None and code == 400 and "runner_unsupported_memory_context" in str(err)

    # All defaults on legacy runner -> succeeds without injecting context/memory/save_assets!
    seen_profiles = []
    orig_runner = mgr._runner

    def _spy(cmd, **kwargs):
        if "--preflight-only" in cmd:
            pidx = cmd.index("--profile") + 1
            seen_profiles.append(json.loads(Path(cmd[pidx]).read_text(encoding="utf-8")))
        return orig_runner(cmd, **kwargs)

    mgr._runner = _spy
    plan2, err2, code2 = mgr.preflight({
        "line": "kaggle",
        "target_id": "kaggle:name-that-llm",
        "mode": "default",
        "overrides": {},
    })
    assert err2 is None and code2 == 200 and plan2 is not None
    assert "context" not in seen_profiles[-1]
    assert "memory" not in seen_profiles[-1]
    assert "save_assets" not in seen_profiles[-1]["post_run"]


def test_manual_context_reset_http_api_and_old_run_rejection(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    _enable_v2_on_fixture_runner(fx)
    mgr: LauncherManager = fx["mgr"]

    # 1. Old run (no can_context_reset in RUN_MANIFEST.json)
    old_rid = "gen2-ntl-old-1111"
    old_rdir = mgr.kaggle_output_root / old_rid
    old_rdir.mkdir(parents=True, exist_ok=True)
    (old_rdir / "RUN_MANIFEST.json").write_text(json.dumps({"run_id": old_rid}), encoding="utf-8")
    old_priv = mgr.gen2_state_dir / old_rid
    old_priv.mkdir(parents=True, exist_ok=True)
    (old_priv / "RUN.json").write_text(json.dumps({"run_id": old_rid, "phase": "research"}), encoding="utf-8")

    # 2. New v2 managed running run (can_context_reset=True)
    new_rid = "gen2-ntl-v2-2222"
    new_rdir = mgr.kaggle_output_root / new_rid
    new_rdir.mkdir(parents=True, exist_ok=True)
    (new_rdir / "RUN_MANIFEST.json").write_text(json.dumps({"run_id": new_rid, "can_context_reset": True}), encoding="utf-8")
    new_priv = mgr.gen2_state_dir / new_rid
    new_priv.mkdir(parents=True, exist_ok=True)
    (new_priv / "RUN.json").write_text(json.dumps({"run_id": new_rid, "phase": "research"}), encoding="utf-8")
    (new_priv / "CONTEXT.json").write_text(
        json.dumps({"generation": 1, "state": "idle", "can_context_reset": True, "tokens": 64000, "session_id": "s-gen1"}),
        encoding="utf-8",
    )

    # Register both as board-managed active units
    mgr._jobs = [
        {"job_id": "j-new", "action": "start", "status": "launched", "run_id": new_rid, "run_dir": str(new_rdir), "unit_name": "u-new.service", "line": "kaggle", "target_name": "demo-comp"},
        {"job_id": "j-old", "action": "start", "status": "launched", "run_id": old_rid, "run_dir": str(old_rdir), "unit_name": "u-old.service", "line": "kaggle", "target_name": "demo-comp"},
    ]
    mgr._save_jobs_locked()
    mgr._query_systemd_units_batch = lambda names: {
        n: {"active_state": "active", "sub_state": "running"} for n in names
    }

    cli_calls = []

    def _ctx_runner(cmd, **kwargs):
        if "--context-reset" in cmd:
            cli_calls.append(cmd)
            act = cmd[cmd.index("--context-reset") + 1]
            req_id = cmd[cmd.index("--request-id") + 1] if "--request-id" in cmd else "ctxreq-001"
            if act == "request":
                return subprocess.CompletedProcess(
                    cmd, 0,
                    stdout=json.dumps({
                        "ok": True, "generation": 1, "state": "pending", "request_id": req_id,
                        "ready": False, "stop": False, "blocked_reason": "in_flight_bg_job",
                        "can_context_reset": True, "session_id": "s-gen1", "reasons": ["manual_owner"],
                        "tokens": 64000, "requested_at": 1797100100.0,
                    }),
                    stderr="",
                )
            if act == "cancel":
                return subprocess.CompletedProcess(
                    cmd, 0,
                    stdout=json.dumps({
                        "ok": True, "generation": 1, "state": "cancelled", "request_id": req_id,
                        "ready": False, "stop": False, "blocked_reason": None,
                        "can_context_reset": True, "session_id": "s-gen1", "reasons": [],
                        "tokens": 64000, "requested_at": None,
                    }),
                    stderr="",
                )
            return subprocess.CompletedProcess(
                cmd, 0,
                stdout=json.dumps({
                    "ok": True, "generation": 1, "state": "idle", "request_id": None,
                    "ready": False, "stop": False, "blocked_reason": None,
                    "can_context_reset": True, "session_id": "s-gen1", "reasons": [],
                    "tokens": 64000, "requested_at": None,
                }),
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="{}", stderr="")

    mgr._runner = _ctx_runner

    cfg = BoardConfig(
        host="127.0.0.1", port=0, roots=[str(tmp_path)], gen2_roots=[str(mgr.kaggle_output_root)],
        gen2_state_dir=mgr.gen2_state_dir, enable_live_kaggle=False,
        launcher_jobs_path=fx["jobs_path"], launcher_plans_path=fx["plans_path"],
        launcher_views_path=fx["views_path"], launcher_templates_path=fx["templates_path"],
        launcher_alerts_path=fx["alerts_path"],
    )
    store = BoardStateStore(
        cfg, systemd_discoverer=lambda: [], disk_discoverer=lambda _r: [],
        cockpit_fetcher=lambda _u, _t: None, launcher_manager=mgr,
    )
    srv = ExperimentBoardHTTPServer(("127.0.0.1", 0), store, cfg.web_dir)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        # Old run: GET status shows can_context_reset=False; POST request rejected 409!
        with opener.open(f"{base}/api/launcher/context-reset?run_id={old_rid}", timeout=5) as r:
            old_st = json.loads(r.read().decode("utf-8"))
        assert old_st["can_context_reset"] is False

        req_old = urllib.request.Request(
            f"{base}/api/launcher/context-reset",
            data=json.dumps({"run_id": old_rid, "action": "request"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            opener.open(req_old, timeout=5)
        assert exc_info.value.code == 409

        # New run: POST request -> pending with blocked_reason & tokens preserved -> POST cancel -> cancelled
        req_new = urllib.request.Request(
            f"{base}/api/launcher/context-reset",
            data=json.dumps({"run_id": new_rid, "action": "request"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req_new, timeout=5) as r:
            res_req = json.loads(r.read().decode("utf-8"))
        assert res_req["ok"] is True and res_req["state"] == "pending"
        assert res_req["blocked_reason"] == "in_flight_bg_job"
        assert res_req["tokens"] == 64000
        req_id = res_req["request_id"]
        assert req_id

        req_cancel = urllib.request.Request(
            f"{base}/api/launcher/context-reset",
            data=json.dumps({"run_id": new_rid, "action": "cancel", "request_id": req_id}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req_cancel, timeout=5) as r:
            res_can = json.loads(r.read().decode("utf-8"))
        assert res_can["ok"] is True and res_can["state"] == "cancelled"
        assert len(cli_calls) == 2
        assert "--context-reset" in cli_calls[0]
    finally:
        srv.shutdown()
        srv.server_close()


# ── 2. REAL T Integration: mixed sources (2 trees + 1 non-tree), conflict, volumes ──


@pytest.mark.skipif(not (REAL_T_REPO / "trajectory_ops" / "memory_merge.py").is_file(), reason="T candidate not present")
def test_real_t_mixed_sources_merge_conflict_volumes_and_bundle_preview(tmp_path: Path) -> None:
    """REAL T integration (zero mocks on T): 2 tree sources + 1 non-tree source, same-ID conflict, chunked volumes."""
    fx = _build_fixture_env(tmp_path)
    _enable_v2_on_fixture_runner(fx)
    mgr: LauncherManager = fx["mgr"]
    mgr.trajectory_ops_dir = REAL_T_REPO

    kc_doc = json.loads((fx["task_dir"] / "kaggle_contract.json").read_text(encoding="utf-8"))
    big_filler = "\n".join(f"- filler detail line {i}: " + ("x" * 180) for i in range(180))
    _write_published_ulocal_run(
        mgr.kaggle_output_root, mgr.gen2_state_dir, "gen2-ntl-20261212-100000-r111",
        competition="name-that-llm", kaggle_contract=kc_doc,
        tree_text=f"# Tree 1\n- `EXP-01` alpha method score=0.94\n{big_filler}\n",
        brief_text="# Brief 1\nAlpha summary\n",
        action="promote", dev_score=0.94, public_lb=0.935, candidate_id="cand-111",
        materials_file="notes_r1.md",
    )
    _write_published_ulocal_run(
        mgr.kaggle_output_root, mgr.gen2_state_dir, "gen2-ntl-20261212-120000-r222",
        competition="name-that-llm", kaggle_contract=kc_doc,
        tree_text=None,  # Non-tree source (brief + materials only!)
        brief_text="# Brief 2\nNo tree written\n",
        action="pending_calibration", dev_score=0.91, candidate_id="cand-222",
        create_promoted_dir=False, materials_file="notes_r2.md",
    )
    _write_published_ulocal_run(
        mgr.kaggle_output_root, mgr.gen2_state_dir, "gen2-ntl-20261212-140000-r333",
        competition="name-that-llm", kaggle_contract=kc_doc,
        tree_text="# Tree 3\n- `EXP-01` beta conflicting text score=0.86\n- `EXP-02` gamma method\n",
        brief_text="# Brief 3\nGamma summary\n",
        action="keep_t0", dev_score=0.86, candidate_id="cand-333",
        create_promoted_dir=False,
    )

    mem_spec = {
        "sources": [
            {"source_id": "run:gen2-ntl-20261212-100000-r111", "parts": ["delivery", "brief", "tree", "materials"]},
            {"source_id": "run:gen2-ntl-20261212-120000-r222", "parts": ["brief", "materials"]},
            {"source_id": "run:gen2-ntl-20261212-140000-r333", "parts": ["brief", "tree"]},
        ],
        "delivery_mode": "best_selected",
    }

    # 1. Bundle preview with REAL T merge (zero disk writes!)
    bundle, berr = inspect_launcher_bundle(
        mgr, gen2_runs=[], default_skills_dir=tmp_path / "no-skills",
        target_id="kaggle:name-that-llm", startpoint_id="task:ntl-r6e", memory_spec=mem_spec,
    )
    assert berr is None and bundle is not None
    tree_sec = next(s for s in bundle["sections"] if s["id"] == "tree")
    assert tree_sec["enabled"] is True
    rel_paths = [it["rel_path"] for it in tree_sec["items"]]
    assert "TREE.md" in rel_paths
    assert "MEMORY_MERGE_MANIFEST.json" in rel_paths
    vol_paths = [p for p in rel_paths if p.startswith("volumes/vol_")]
    assert len(vol_paths) >= 1

    # Read TREE.md, volume, and MEMORY_MERGE_MANIFEST.json via read_launcher_bundle_file!
    f_man, err_m = read_launcher_bundle_file(
        mgr, gen2_runs=[], default_skills_dir=tmp_path / "no-skills",
        target_id="kaggle:name-that-llm", section_id="tree", rel_path="MEMORY_MERGE_MANIFEST.json",
        startpoint_id="task:ntl-r6e", memory_spec=mem_spec,
    )
    assert err_m is None and f_man is not None
    manifest_doc = json.loads(f_man["content"])
    assert manifest_doc["schema"] == "memory-merge-manifest-v1"
    # All 3 sources preserved in exact order (including non-tree middle source!)
    assert [s["source_id"] for s in manifest_doc["sources"]] == [
        "run:gen2-ntl-20261212-100000-r111",
        "run:gen2-ntl-20261212-120000-r222",
        "run:gen2-ntl-20261212-140000-r333",
    ]
    assert manifest_doc["mode"] == "merged_chunked"
    assert any(c.get("entry_id") == "EXP-01" for c in manifest_doc.get("conflicts", []))

    f_vol, err_v = read_launcher_bundle_file(
        mgr, gen2_runs=[], default_skills_dir=tmp_path / "no-skills",
        target_id="kaggle:name-that-llm", section_id="tree", rel_path=vol_paths[0],
        startpoint_id="task:ntl-r6e", memory_spec=mem_spec,
    )
    assert err_v is None and f_vol is not None and "EXP-01" in f_vol["content"]

    # 2. Materialize & verify with T's own verify_merged_memory_bundle!
    reg = mgr._build_internal_registry()
    target = reg["targets"]["kaggle:name-that-llm"]
    sp = target["startpoints"][0]
    mplan, merr = resolve_memory_plan(
        target=target, startpoint=sp, start_mode="warm",
        memory_sources_req=mem_spec["sources"], memory_delivery_mode="best_selected",
        isolate_cache=True, trajectory_ops_dir=REAL_T_REPO,
    )
    assert merr is None and mplan is not None
    assert mplan["memory_summary"]["delivery"]["source_id"] == "run:gen2-ntl-20261212-100000-r111"
    assert mplan["memory_summary"]["delivery"]["dev_score"] == pytest.approx(0.94)
    assert mplan["memory_summary"]["delivery"]["public_lb_score"] == pytest.approx(0.935)

    out_dir = tmp_path / "mat-merged"
    mat, mat_err = materialize_merged_bundle_via_t(mplan["merged_bundle"], out_dir, trajectory_ops_dir=REAL_T_REPO)
    assert mat_err is None and mat is not None
    assert (out_dir / "TREE.md").is_file()
    assert (out_dir / "MEMORY_MERGE_MANIFEST.json").is_file()
    assert len(mat["volume_paths"]) >= 1

    sys.path.insert(0, str(REAL_T_REPO))
    from trajectory_ops.memory_merge import verify_merged_memory_bundle

    ver = verify_merged_memory_bundle(
        Path(mat["tree_path"]),
        expected_lane="live",
        expected_task="kaggle",
        expected_ruler_id="ruler-v1-demo-fixed",
        expected_sources=mem_spec["sources"],
        allowed_roots=[mgr.kaggle_output_root, out_dir],
    )
    assert ver["ok"] is True, ver


# ── 3. REAL K+P (/tmp/k357) Integration: live --context-reset CLI & --preflight-only ──


@pytest.mark.skipif(
    not (REAL_K_REPO / "scripts" / "gen2_run.py").is_file() or not REAL_K_PYTHON.is_file(),
    reason="Real K+P /tmp/k357 candidate not available",
)
def test_real_k357_probe_and_context_reset_cli_roundtrip(tmp_path: Path) -> None:
    """REAL K+P integration against /tmp/k357/scripts/gen2_run.py (zero network, isolated temp state_root)."""
    caps = probe_runner_memory_context_support(
        REAL_K_REPO / "scripts" / "gen2_run.py",
        workdir=REAL_K_REPO,
        line="kaggle",
    )
    assert caps["supports_memory_v2"] is True
    assert caps["supports_context_reset"] is True

    # Build isolated temp run_dir + state_root for real --context-reset CLI test
    disk4 = tmp_path / "disk4"
    state_root = tmp_path / "state"
    run_id = "gen2-k357-isolated-reset-001"
    run_dir = disk4 / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    priv_dir = state_root / run_id
    priv_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "RUN_MANIFEST.json").write_text(
        json.dumps({"run_id": run_id, "can_context_reset": True}),
        encoding="utf-8",
    )
    now_ts = time.time()
    (priv_dir / "RUN.json").write_text(
        json.dumps({
            "run_id": run_id,
            "phase": "research",
            "run_path": str(run_dir.resolve()),
            "container_id": "fake-container-k357-stage2",
            "box_stopped": False,
            "research_end": now_ts + 3600.0,
            "session_id": "sess-0",
        }),
        encoding="utf-8",
    )
    (priv_dir / "CONTEXT.json").write_text(
        json.dumps({
            "run_id": run_id,
            "generation": 0,
            "session_id": "sess-0",
            "state": "idle",
            "generations": [{"generation": 0, "session_id": "sess-0", "started_at": now_ts, "session_file": None, "flushed": False}],
            "timer_start": now_ts,
            "tokens": 12345,
            "reasons": [],
            "events": [],
            "request_id": None,
            "manual_ids": [],
        }),
        encoding="utf-8",
    )

    mgr = LauncherManager(
        kaggle_repo_dir=REAL_K_REPO,
        kaggle_tasks_dir=tmp_path / "tasks",
        kaggle_output_root=disk4,
        darvin_workspace_root=tmp_path / "darvin",
        darvin_output_root=tmp_path / "darvin-out",
        gen2_state_dir=state_root,
        secrets_dir=tmp_path / "secrets",
        jobs_path=tmp_path / "jobs.json",
        plans_path=tmp_path / "plans.json",
        views_path=tmp_path / "views.json",
        templates_path=tmp_path / "templates.json",
        alerts_path=tmp_path / "alerts.json",
        trajectory_ops_dir=REAL_T_REPO,
    )
    # Point python resolver at real K venv without mutating /tmp/k357!
    mgr._resolve_line_runner_for_run = lambda _a: (REAL_K_PYTHON, REAL_K_REPO / "scripts" / "gen2_run.py", REAL_K_REPO)
    mgr._jobs = [{
        "job_id": "j-k357", "action": "start", "status": "launched", "run_id": run_id,
        "run_dir": str(run_dir), "unit_name": "u-k357.service", "line": "kaggle", "target_name": "demo",
    }]
    mgr._save_jobs_locked()
    mgr._query_systemd_units_batch = lambda names: {n: {"active_state": "active", "sub_state": "running"} for n in names}

    # 1. Real status
    st0, err0, code0 = mgr.context_reset(run_id=run_id, action="status")
    assert err0 is None and code0 == 200 and st0 is not None
    assert st0["can_context_reset"] is True and st0["state"] == "idle" and st0["generation"] == 0

    # 2. Real request
    st1, err1, code1 = mgr.context_reset(run_id=run_id, action="request", request_id="ctxreq-real-01")
    assert err1 is None and code1 == 200 and st1 is not None
    assert st1["state"] == "pending" and st1["request_id"] == "ctxreq-real-01"

    # 3. Real status confirms pending persisted in CONTEXT.json
    st2, err2, code2 = mgr.context_reset(run_id=run_id, action="status")
    assert err2 is None and code2 == 200 and st2 is not None
    assert st2["state"] == "pending" and st2["request_id"] == "ctxreq-real-01"

    # 4. Real cancel
    st3, err3, code3 = mgr.context_reset(run_id=run_id, action="cancel", request_id="ctxreq-real-01")
    assert err3 is None and code3 == 200 and st3 is not None
    assert st3["state"] == "cancelled"
    assert isinstance(st3.get("history"), list) and len(st3["history"]) >= 2


def test_resume_new_v2_backfill_vs_legacy_no_injection(tmp_path: Path) -> None:
    """New-version resume backfills frozen memory/context/save_assets; legacy resume injects ZERO new keys."""
    from board.launcher.memory import extract_frozen_memory_context_locks, attach_memory_context_to_profile

    # 1. Legacy run (no context/memory/save_assets in LAUNCH_POLICY or original profile)
    legacy_rt: Dict[str, Any] = {"run_id": "gen2-old-1"}
    legacy_locks = extract_frozen_memory_context_locks(
        {"post_run": {"auto_u_local": True, "notify_on_complete": True}},
        {"post_run": {"auto_u_local": True, "notify_on_complete": True}},
        legacy_rt,
    )
    assert legacy_rt["has_frozen_memory_context_v2"] is False
    assert legacy_locks == {}

    # 2. New v2 run (frozen context, memory, memory_bindings, memory_tree_path, post_run.save_assets)
    v2_rt: Dict[str, Any] = {"run_id": "gen2-v2-1"}
    v2_lp = {
        "context": {"auto_compact": False, "reset_interval_sec": 1800, "reset_context_tokens": 120000},
        "memory": {"sources": [{"source_id": "run:r1", "parts": ["brief", "tree"]}], "delivery_mode": "best_selected"},
        "post_run": {"auto_u_local": True, "save_assets": False},
    }
    v2_orig = {
        **v2_lp,
        "memory_bindings": [{"source_id": "run:r1", "run_id": "r1", "brief_path": "/tmp/b", "tree_path": "/tmp/t"}],
        "memory_tree_path": "/tmp/merged/TREE.md",
    }
    v2_locks = extract_frozen_memory_context_locks(v2_lp, v2_orig, v2_rt)
    assert v2_rt["has_frozen_memory_context_v2"] is True
    assert v2_locks["context_auto_compact"] is False
    assert v2_locks["context_reset_interval_min"] == 30
    assert v2_locks["context_reset_context_tokens"] == 120000
    assert v2_locks["memory_delivery_mode"] == "best_selected"
    assert v2_locks["post_run_save_assets"] is False

    prof = {"post_run": {"auto_u_local": True}}
    attach_memory_context_to_profile(
        prof, start_mode="resume", resume_target=v2_rt,
        resolved={"post_run_save_assets": False}, memory_plan=None, meta_dir=None,
    )
    assert prof["context"] == v2_lp["context"]
    assert prof["memory"] == v2_lp["memory"]
    assert prof["memory_bindings"] == v2_orig["memory_bindings"]
    assert prof["memory_tree_path"] == v2_orig["memory_tree_path"]
    assert prof["post_run"]["save_assets"] is False


@pytest.mark.skipif(
    not (REAL_K_REPO / "scripts" / "gen2_run.py").is_file()
    or not REAL_K_PYTHON.is_file()
    or not (REAL_T_REPO / "trajectory_ops" / "memory_merge.py").is_file(),
    reason="Real K+P stage-2 /tmp/k357 or T candidate not available",
)
def test_real_k357_stage2_preflight_mixed_merge_and_explicit_empty(tmp_path: Path) -> None:
    """REAL B -> REAL T -> REAL K+P stage-2 --preflight-only subprocess verification (zero mocks on T or K)."""
    # Build an isolated synthetic Kaggle task + two tree sources + one non-tree source using K's own task fixture
    helper_py = """
import dataclasses, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, "/tmp/k357")
sys.path.insert(0, "/tmp/k357/integrations")
sys.path.insert(0, "/tmp/k357/tests")
from test_gen2_thin_ops import fixture_task
from scripts import gen2_run as run
from integrations.gen2_thin._host import write_object, read_object

root = Path(sys.argv[1])
binding = fixture_task(root, kind="type_c")
binding.root.chmod(0o700)
runtime = {"python": "3.11", "accelerator": "T4", "accelerator_count": 1,
           "submission_filename": "submission.csv", "memory_gib": 16, "disk_gib": 40, "wall_seconds": 3600}
parity = binding.root / "parity.json"
rules_tc = {**binding.task.type_c, "deployment_parity_receipt": parity.name, "runtime": runtime}
write_object(parity, {
    **runtime, "competition": "contest", "internet": False, "verified": True,
    "kernel_ref": "fixture/parity", "kernel_version": 3, "first_batch_ok": True,
    "offline_wheels_verified": True, "sources": rules_tc["approved_sources"],
    "peak_rss_gib": 5, "peak_disk_gib": 8, "estimated_full_seconds": 125,
    "working_output": "/kaggle/working/submission.csv",
})
lock = read_object(binding.lock.path, "lock")
lock["sha256"][parity.name] = hashlib.sha256(parity.read_bytes()).hexdigest()
write_object(binding.lock.path, lock)
task = dataclasses.replace(
    binding.task, type_c=rules_tc, env_root="/mnt/zt/local/runtimes/ml-py311-full",
    auth_mode="subscription", pi_api="openai-responses", model_budget=run.fixture_budget(),
    model="gen2-fixture", context_window=32000, readonly={"history": "/absent/history"},
)
tdir = root / "tasks" / "contest-r1"
tdir.mkdir(parents=True, exist_ok=True)
write_object(tdir / "kaggle_contract.json", dataclasses.asdict(task))
rules_md = tdir / "rules.md"
rules_md.write_text("# Synthetic Rules\\n", encoding="utf-8")
rules_md.chmod(0o600)
print(json.dumps({"task_dir": str(tdir), "task": dataclasses.asdict(task)}))
"""
    env_k = dict(os.environ)
    env_k["PYTHONPATH"] = f"{REAL_K_REPO}:{REAL_K_REPO / 'integrations'}"
    prep = subprocess.run([sys.executable, "-c", helper_py, str(tmp_path)], env=env_k, capture_output=True, text=True, check=True)
    meta = json.loads(prep.stdout.strip().splitlines()[-1])
    task_doc = meta["task"]
    disk4 = tmp_path / "disk4"
    state_root = tmp_path / "state"
    disk4.mkdir(parents=True, exist_ok=True)
    state_root.mkdir(parents=True, exist_ok=True)

    # Create 3 sealed live sources (2 tree + 1 non-tree middle) with big filler to trigger chunked volumes + conflict
    big_filler = "\n".join(f"- detail line {i}: " + ("k" * 180) for i in range(180))
    for rid, ttxt, btxt, mfile in (
        ("gen2-contest-20261213-010000-k111", f"# Tree 1\n- `EXP-01` alpha\n{big_filler}\n", "# Brief 1\n", "m1.md"),
        ("gen2-contest-20261213-020000-k222", None, "# Brief 2\n", "m2.md"),
        ("gen2-contest-20261213-030000-k333", "# Tree 3\n- `EXP-01` beta conflict\n- `EXP-02` gamma\n", "# Brief 3\n", None),
    ):
        rdir = _write_published_ulocal_run(
            disk4, state_root, rid,
            competition="contest", kaggle_contract=task_doc,
            tree_text=ttxt, brief_text=btxt, action="keep_t0",
            dev_score=0.5, create_promoted_dir=False, materials_file=mfile,
        )
        # Ensure RUN.json has exact run_path required by real K launch_memory._source()
        priv_run = state_root / rid / "RUN.json"
        rj = json.loads(priv_run.read_text(encoding="utf-8"))
        rj["run_path"] = str(rdir.resolve())
        priv_run.write_text(json.dumps(rj), encoding="utf-8")

    # Build LauncherManager pointing at REAL K repo & REAL T repo (never mutating either!)
    mgr = LauncherManager(
        kaggle_repo_dir=REAL_K_REPO,
        kaggle_tasks_dir=tmp_path / "tasks",
        kaggle_output_root=disk4,
        darvin_workspace_root=tmp_path / "darvin",
        darvin_output_root=tmp_path / "darvin-out",
        gen2_state_dir=state_root,
        secrets_dir=tmp_path / "secrets",
        jobs_path=tmp_path / "jobs.json",
        plans_path=tmp_path / "plans.json",
        views_path=tmp_path / "views.json",
        templates_path=tmp_path / "templates.json",
        alerts_path=tmp_path / "alerts.json",
        trajectory_ops_dir=REAL_T_REPO,
    )
    # Build profile via B's own resolve_memory_plan + _run_host_preflight calling REAL /tmp/k357/scripts/gen2_run.py!
    reg = mgr._build_internal_registry()
    target = reg["targets"]["kaggle:contest"]
    target["python_path"] = str(REAL_K_PYTHON)
    sp = target["startpoints"][0]
    assert target["capabilities"]["supports_memory_v2"] is True
    assert target["capabilities"]["supports_context_reset"] is True

    # Case A: Mixed 3-source (2 tree + 1 non-tree) -> REAL T merge -> REAL K+P stage-2 --preflight-only!
    mem_sources = [
        {"source_id": "run:gen2-contest-20261213-010000-k111", "parts": ["brief", "tree"]},
        {"source_id": "run:gen2-contest-20261213-020000-k222", "parts": ["brief"]},
        {"source_id": "run:gen2-contest-20261213-030000-k333", "parts": ["brief", "tree"]},
    ]
    mplan, merr = resolve_memory_plan(
        target=target, startpoint=sp, start_mode="warm",
        memory_sources_req=mem_sources, memory_delivery_mode="manual",
        isolate_cache=True, trajectory_ops_dir=REAL_T_REPO,
    )
    assert merr is None and mplan is not None and mplan["merged_bundle"] is not None

    base_profile = {
        "schema_version": "gen2-profile/v1",
        "line": "kaggle-live",
        "profile_id": "test-b-k-t-mixed",
        "run_id": "gen2-contest-preflight-mixed",
        "run_dir": str((disk4 / "gen2-contest-preflight-mixed").resolve()),
        "state_root": str(state_root.resolve()),
        "target": {
            "competition_or_board": "contest",
            "contract_path": sp["contract_path"],
            "platform_config_path": None,
            "rules_path": sp["rules_path"],
            "task": "kaggle",
            "mode": "live",
            "final_slots": 2,
        },
        "startpoint": {
            "mode": "warm",
            "startpoint_id": sp["id"],
            "startpoint_path": None,
            "startpoint_kind": "history_carryover",
            "resume_run_dir": None,
            "tree_enabled": True,
            "tree_path": None,
            "tree_writeback_enabled": False,
            "dev_brief_next_path": mplan["effective_brief_path"],
            "isolate_cache": True,
        },
        "resources": {
            "worker": "gpu16", "image": "gen2-dev:full", "image_profile": "full",
            "gpus": 1, "gpu_enabled": False, "gpu_borrow_mode": "dedicated",
            "cpus": 2, "memory_gib": 8, "shm_gib": 2, "pids": 512,
        },
        "timing_budget": {"seconds": 1800, "seal_buffer": 300, "score_timeout": 300, "delivery_timeout": 300, "eval_concurrency": 1, "crash_limit": 2},
        "model_routing": {"auth_mode": "subscription", "model": "gen2-fixture", "pi_api": "openai-responses", "thinking": "low", "subagent_enabled": False},
        "network_research": {"l1_search": {"enabled": False}, "l2_egress": {"enabled": False}, "l3_dr": {"enabled": False}, "fetch": {"enabled": False}, "paper": {"enabled": False}},
        "submission": {"enabled": False, "accounts": []},
        "alt_worker": {"enabled": False},
        "post_run": {"auto_u_local": True, "update_tree_if_uncontested": False, "save_assets": True, "notify_on_complete": False},
        "context": {"auto_compact": False, "reset_interval_sec": 1800, "reset_context_tokens": 12000},
        "memory": mplan["memory"],
        "memory_bindings": mplan["memory_bindings"],
    }
    pf_mixed = mgr._run_host_preflight(
        target=target,
        script_path=REAL_K_REPO / "scripts" / "gen2_run.py",
        launch_profile=base_profile,
        merged_bundle=mplan["merged_bundle"],
    )
    assert pf_mixed["ok"] is True, pf_mixed
    assert pf_mixed["can_context_reset"] is True
    assert pf_mixed["context"] == {"auto_compact": False, "reset_interval_sec": 1800, "reset_context_tokens": 12000}
    assert pf_mixed["memory_summary"]["merged_tree"]["conflict_count"] >= 1
    cpaths = [m["container_path"] for m in pf_mixed["mounted_readonly_files"]]
    assert any(p == "/inputs/gen2/TREE.md" or p.endswith("/TREE.md") for p in cpaths)
    assert any("volumes/vol_001.md" in p for p in cpaths), cpaths
    assert any("history/gen2-contest-20261213-020000-k222/DEV_BRIEF_NEXT.md" in p for p in cpaths), cpaths
    assert "memory_bindings" not in (pf_mixed.get("resolved_policy") or {})

    # Case B: Explicit empty memory.sources=[] -> ZERO implicit history mounted!
    empty_profile = {
        **base_profile,
        "profile_id": "test-b-k-t-empty",
        "startpoint": {**base_profile["startpoint"], "tree_enabled": False, "tree_path": None, "dev_brief_next_path": None},
        "memory": {"sources": [], "delivery_mode": "manual"},
        "memory_bindings": [],
    }
    pf_empty = mgr._run_host_preflight(
        target=target,
        script_path=REAL_K_REPO / "scripts" / "gen2_run.py",
        launch_profile=empty_profile,
        merged_bundle=None,
    )
    assert pf_empty["ok"] is True, pf_empty
    assert pf_empty["can_context_reset"] is True
    assert pf_empty["memory_summary"]["sources"] == []
    assert not any(m.get("kind") in ("memory", "prior_notes") for m in pf_empty["mounted_readonly_files"])


REAL_D_REPO = Path("/tmp/memory357-D-repo")
REAL_D_PYTHON = Path("/tmp/memory357-D-venv-015/bin/python")
REAL_D_LOCK = Path("/tmp/memory357-D-stage2-015.lock.json")


@pytest.mark.skipif(
    not (REAL_D_REPO / "darvin_service_runner.py").is_file()
    or not REAL_D_PYTHON.is_file()
    or not REAL_D_LOCK.is_file(),
    reason="Real D stage-2 isolated candidate not available",
)
def test_real_d_stage2_preflight_and_context_reset_all_three_packs(tmp_path: Path) -> None:
    """REAL B -> REAL D stage-2 (--pack ppt322, word_docx, word_329) preflight + --context-reset verification."""
    caps = probe_runner_memory_context_support(
        REAL_D_REPO / "darvin_service_runner.py",
        workdir=REAL_D_REPO,
        line="darvin",
        lock_file=REAL_D_LOCK,
    )
    assert caps["supports_memory_v2"] is True
    assert caps["supports_context_reset"] is True

    gw = tmp_path / "gw.env"
    gw.write_text("RSI_MODEL_BASE_URL=http://127.0.0.1:1\nRSI_MODEL_API_KEY=sk-test-secret\n", encoding="utf-8")
    gw.chmod(0o600)
    state_root = tmp_path / "d-state"
    state_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Initialize isolated Darvin budget sqlite inside tmp state_root using D's own helper
    init_budget = """
import sys, time
from pathlib import Path
sys.path.insert(0, "/tmp/memory357-D-repo")
from gen2_thin.model_budget import RequestBudget
import darvin_service_runner as svc
sr = Path(sys.argv[1])
bdir = sr / "_darvin-model-accounts"
bdir.mkdir(mode=0o700, parents=True, exist_ok=True)
RequestBudget(
    bdir / "budget.sqlite", "init", time.time() + 3600,
    max_requests=20, max_cost_usd="65", account="primary",
    account_max_cost_usd="66.5", account_max_in_flight=4, max_in_flight=4,
    pricing=svc._primary_pricing(svc.build_parser().parse_args([])),
)
"""
    env_d = dict(os.environ)
    env_d["PYTHONPATH"] = str(REAL_D_REPO)
    subprocess.run([str(REAL_D_PYTHON), "-c", init_budget, str(state_root)], env=env_d, check=True)

    mgr = LauncherManager(
        kaggle_repo_dir=tmp_path / "no-k",
        kaggle_tasks_dir=tmp_path / "no-tasks",
        kaggle_output_root=tmp_path / "no-kout",
        darvin_workspace_root=REAL_D_REPO.parent,
        darvin_output_root=tmp_path / "d-runs",
        gen2_state_dir=state_root,
        secrets_dir=tmp_path / "secrets",
        jobs_path=tmp_path / "jobs.json",
        plans_path=tmp_path / "plans.json",
        views_path=tmp_path / "views.json",
        templates_path=tmp_path / "templates.json",
        alerts_path=tmp_path / "alerts.json",
        trajectory_ops_dir=REAL_T_REPO,
    )

    # Verify explicit-empty preflight across ALL 3 Darvin packs (ppt322, word_docx, word_329): ZERO discover_latest!
    for pack in ("ppt322", "word_docx", "word_329"):
        prof = {
            "schema_version": "gen2-profile/v1",
            "line": "darvin",
            "run_id": f"darvin-{pack}-b-pf-empty",
            "run_dir": str((tmp_path / "d-runs" / f"darvin-{pack}-b-pf-empty").resolve()),
            "state_root": str(state_root.resolve()),
            "target": {"competition_or_board": pack, "lock_file": str(REAL_D_LOCK)},
            "startpoint": {"mode": "warm", "tree_enabled": False, "tree_writeback_enabled": False, "isolate_cache": True},
            "model_routing": {"auth_mode": "gateway", "model": "phanrouter-PR-O-6.2-sol", "thinking": "low", "gateway_env_file": str(gw), "subagent_enabled": False},
            "timing_budget": {"seconds": 600, "seal_buffer": 60, "max_cost_usd": "10.0", "dev_bridge_max_calls": 0},
            "submission": {"enabled": False, "accounts": []},
            "post_run": {"auto_u_local": False, "update_tree_if_uncontested": False, "save_assets": False, "notify_on_complete": False},
            "context": {"auto_compact": True, "reset_interval_sec": 1200, "reset_context_tokens": 90000},
            "memory": {"sources": [], "delivery_mode": "manual"},
            "memory_bindings": [],
        }
        pf = mgr._run_host_preflight(
            target={"line": "darvin", "python_path": str(REAL_D_PYTHON), "workdir": str(REAL_D_REPO), "pack": pack},
            script_path=REAL_D_REPO / "darvin_service_runner.py",
            launch_profile=prof,
            extra_argv=["--pack", pack, "--lock-file", str(REAL_D_LOCK)],
        )
        assert pf["ok"] is True, (pack, pf)
        assert pf["can_context_reset"] is True, (pack, pf)
        assert pf["context"] == {"auto_compact": True, "reset_interval_sec": 1200, "reset_context_tokens": 90000}
        assert pf["memory_summary"]["sources"] == []
        assert not any(m.get("container_path") == "/inputs/gen2/TREE.md" for m in pf.get("mounted_readonly_files") or ())

    # Verify REAL B -> REAL T -> REAL D stage-2 word_329 best_selected score inheritance + multi-source chunked tree merge!
    prep_d_code = """
import json, sys
from pathlib import Path
sys.path.insert(0, "/tmp/memory357-D-repo")
from gen2_thin._contracts import artifact_hash, digest
root = Path(sys.argv[1])
def mk(name, marker):
    d = root / name
    (d / "service").mkdir(parents=True, exist_ok=True)
    (d / "DARVIN_DELIVERY.json").write_text(json.dumps({"marker": marker}) + "\\n")
    (d / "VALUES.yaml").write_text(f"marker: {marker}\\n")
    (d / "service" / "Dockerfile").write_text("FROM scratch\\n")
    (d / "service" / "main.py").write_text(f"# {marker}\\n")
    return str(d), artifact_hash(d), digest(d / "DARVIN_DELIVERY.json")
out = {}
for k, cid, sc in (("low", "e-low", 0.524306), ("hi", "e-hi", 0.586806), ("null", "e-null", None)):
    p, sha, esha = mk("cand_" + k, k)
    rd = root / ("run_" + k)
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "RESULT.json").write_text(json.dumps({"pack_id": "word_329"}))
    rp = rd / "FINAL_SELECTION_RECEIPT.json"
    rp.write_text(json.dumps({
        "task": "darvin", "ruler_id": "ruler-w329-v2", "refs": [cid], "dev_score": sc,
        "delivery": {"delivery_ready": True}, "artifact_sha256s": {cid: sha},
        "seats": {cid: {"kind": "directory", "sha256": sha, "entry": "DARVIN_DELIVERY.json", "entry_sha256": esha}},
    }))
    out[k] = {"path": p, "sha": sha, "esha": esha, "receipt": str(rp), "cid": cid, "score": sc}
print(json.dumps(out))
"""
    d_prep = subprocess.run([str(REAL_D_PYTHON), "-c", prep_d_code, str(tmp_path / "d-cands")], env=env_d, capture_output=True, text=True, check=True)
    dc = json.loads(d_prep.stdout.strip().splitlines()[-1])

    # Build 2 real Darvin trees + 1 non-tree brief/materials source and merge via REAL T!
    d_runs_root = tmp_path / "d-src-runs"
    big_d_filler = "\n".join(f"- darvin note {i}: " + ("d" * 180) for i in range(180))
    dt1 = d_runs_root / "darvin-w329-r1" / "u-local" / "TREE_NEXT.md"
    dt1.parent.mkdir(parents=True, exist_ok=True)
    dt1.write_text(f"# Darvin Tree 1\n- `EXP-D1` alpha\n{big_d_filler}\n", encoding="utf-8")
    db2 = d_runs_root / "darvin-w329-r2" / "u-local" / "DEV_BRIEF_NEXT.md"
    db2.parent.mkdir(parents=True, exist_ok=True)
    db2.write_text("# Darvin Brief 2\n", encoding="utf-8")
    dt3 = d_runs_root / "darvin-w329-r3" / "u-local" / "TREE_NEXT.md"
    dt3.parent.mkdir(parents=True, exist_ok=True)
    dt3.write_text("# Darvin Tree 3\n- `EXP-D1` beta conflict\n- `EXP-D2` gamma\n", encoding="utf-8")
    for udir, rid, tfile in ((dt1.parent, "darvin-w329-r1", dt1), (db2.parent, "darvin-w329-r2", None), (dt3.parent, "darvin-w329-r3", dt3)):
        (udir / "U_REPORT.json").write_text(json.dumps({"status": "ok", "lane": "live", "task": "darvin", "run_id": rid, "semantic_ruler_id": "ruler-w329-v2"}), encoding="utf-8")
        if tfile is not None:
            tsha = hashlib.sha256(tfile.read_bytes()).hexdigest()
            mdir = d_runs_root / f"{rid}.meta" / "att-001"
            mdir.mkdir(parents=True, exist_ok=True)
            (mdir / "tree_next_handoff.json").write_text(json.dumps({
                "schema": "scheme-a-tree-next-handoff-v1", "run_id": rid, "line": "darvin",
                "target_slug": "word_329", "sealed": True, "metric": "case_mean_score",
                "tree_next_path": str(tfile.resolve()), "tree_next_sha256": tsha,
            }), encoding="utf-8")

    from board.launcher.memory import merge_trees_via_t
    d_merge, d_merr = merge_trees_via_t(
        [
            {"source_id": "sp:t0-bridge", "parts": ["delivery", "tree"], "run_id": "darvin-w329-r1", "tree_path": str(dt1.resolve()), "u_local_dir": str(dt1.parent.resolve()), "ruler_id": "ruler-w329-v2"},
            {"source_id": "sp:25f6", "parts": ["delivery", "brief"], "run_id": "darvin-w329-r2", "brief_path": str(db2.resolve()), "ruler_id": "ruler-w329-v2"},
            {"source_id": "sp:cleanroom", "parts": ["delivery", "tree"], "run_id": "darvin-w329-r3", "tree_path": str(dt3.resolve()), "u_local_dir": str(dt3.parent.resolve()), "ruler_id": "ruler-w329-v2"},
        ],
        expected_lane="live", expected_task="darvin", expected_ruler_id="ruler-w329-v2",
        allowed_source_roots=[d_runs_root], trajectory_ops_dir=REAL_T_REPO,
    )
    assert d_merr is None and d_merge is not None and d_merge["mode"] == "merged_chunked"

    prof_best_multi = {
        "schema_version": "gen2-profile/v1",
        "line": "darvin",
        "run_id": "darvin-word_329-b-pf-best-multi",
        "run_dir": str((tmp_path / "d-runs" / "darvin-word_329-b-pf-best-multi").resolve()),
        "state_root": str(state_root.resolve()),
        "target": {"competition_or_board": "word_329", "lock_file": str(REAL_D_LOCK), "expected_ruler_id": "ruler-w329-v2"},
        "startpoint": {"mode": "warm", "tree_enabled": True, "tree_writeback_enabled": False, "dev_brief_next_path": str(db2.resolve()), "isolate_cache": True},
        "model_routing": {"auth_mode": "gateway", "model": "phanrouter-PR-O-6.2-sol", "thinking": "low", "gateway_env_file": str(gw), "subagent_enabled": False},
        "timing_budget": {"seconds": 600, "seal_buffer": 60, "max_cost_usd": "10.0", "dev_bridge_max_calls": 0},
        "submission": {"enabled": False, "accounts": []},
        "post_run": {"auto_u_local": True, "update_tree_if_uncontested": False, "save_assets": True, "notify_on_complete": False},
        "context": {"auto_compact": False, "reset_interval_sec": 1800, "reset_context_tokens": 110000},
        "memory": {
            "delivery_mode": "best_selected",
            "sources": [
                {"source_id": "sp:t0-bridge", "parts": ["delivery", "tree"]},
                {"source_id": "sp:25f6", "parts": ["delivery", "brief"]},
                {"source_id": "sp:cleanroom", "parts": ["delivery", "tree"]},
            ],
        },
        "memory_bindings": [
            {
                "source_id": "sp:t0-bridge", "tree_path": str(dt1.resolve()),
                "delivery": {"candidate_id": dc["low"]["cid"], "artifact_sha": dc["low"]["sha"], "entry_sha256": dc["low"]["esha"], "dev_score": 0.524306, "metric": "case_mean_score", "direction": 1, "ruler_id": "ruler-w329-v2", "startpoint_path": dc["low"]["path"], "receipt_path": dc["low"]["receipt"]},
            },
            {
                "source_id": "sp:25f6", "brief_path": str(db2.resolve()),
                "delivery": {"candidate_id": dc["hi"]["cid"], "artifact_sha": dc["hi"]["sha"], "entry_sha256": dc["hi"]["esha"], "dev_score": 0.586806, "metric": "case_mean_score", "direction": 1, "ruler_id": "ruler-w329-v2", "startpoint_path": dc["hi"]["path"], "receipt_path": dc["hi"]["receipt"]},
            },
            {
                "source_id": "sp:cleanroom", "tree_path": str(dt3.resolve()),
                "delivery": {"candidate_id": dc["null"]["cid"], "artifact_sha": dc["null"]["sha"], "entry_sha256": dc["null"]["esha"], "dev_score": None, "metric": "case_mean_score", "direction": 1, "ruler_id": "ruler-w329-v2", "startpoint_path": dc["null"]["path"], "receipt_path": dc["null"]["receipt"]},
            },
        ],
    }
    pf_w329 = mgr._run_host_preflight(
        target={"line": "darvin", "python_path": str(REAL_D_PYTHON), "workdir": str(REAL_D_REPO), "pack": "word_329"},
        script_path=REAL_D_REPO / "darvin_service_runner.py",
        launch_profile=prof_best_multi,
        extra_argv=["--pack", "word_329", "--lock-file", str(REAL_D_LOCK)],
        merged_bundle=d_merge,
    )
    assert pf_w329["ok"] is True, pf_w329
    assert pf_w329["can_context_reset"] is True
    assert pf_w329["resolved_policy"]["working_startpoint"]["startpoint_id"] == "e-hi"
    assert pf_w329["resolved_policy"]["working_startpoint"]["known_dev_score"] == pytest.approx(0.586806)
    assert pf_w329["memory_summary"]["delivery"]["source_id"] == "sp:25f6"
    assert pf_w329["memory_summary"]["delivery"]["fallback_to_startpoint"] is False
    d_cpaths = [m["container_path"] for m in pf_w329["mounted_readonly_files"]]
    assert any(p.endswith("/TREE.md") for p in d_cpaths)
    assert any("volumes/vol_001.md" in p for p in d_cpaths), d_cpaths
    assert "memory_bindings" not in json.dumps(pf_w329)

    # Verify real D --context-reset status -> request -> cancel roundtrip via B's mgr.context_reset
    d_rid = "darvin-word329-ctx-001"
    d_rdir = tmp_path / "d-runs" / d_rid
    d_rdir.mkdir(parents=True, exist_ok=True)
    d_priv = state_root / d_rid
    d_priv.mkdir(parents=True, exist_ok=True)
    now_ts = time.time()
    (d_rdir / "RUN_MANIFEST.json").write_text(json.dumps({"run_id": d_rid, "can_context_reset": True}), encoding="utf-8")
    (d_priv / "RUN.json").write_text(json.dumps({
        "run_id": d_rid, "phase": "research", "run_path": str(d_rdir.resolve()),
        "container_id": "fake-darvin-box", "box_stopped": False, "research_end": now_ts + 3600.0, "session_id": "ds0",
    }), encoding="utf-8")
    (d_priv / "CONTEXT.json").write_text(json.dumps({
        "run_id": d_rid, "generation": 0, "session_id": "ds0", "state": "idle",
        "generations": [{"generation": 0, "session_id": "ds0", "started_at": now_ts, "session_file": None, "flushed": False}],
        "timer_start": now_ts, "tokens": 54321, "reasons": [], "events": [], "request_id": None, "manual_ids": [],
    }), encoding="utf-8")
    mgr._resolve_line_runner_for_run = lambda _a: (REAL_D_PYTHON, REAL_D_REPO / "darvin_service_runner.py", REAL_D_REPO)
    mgr._jobs = [{
        "job_id": "j-d357", "action": "start", "status": "launched", "run_id": d_rid,
        "run_dir": str(d_rdir), "unit_name": "u-d357.service", "line": "darvin", "target_name": "word_329",
    }]
    mgr._save_jobs_locked()
    mgr._query_systemd_units_batch = lambda names: {n: {"active_state": "active", "sub_state": "running"} for n in names}

    # Patch lock-file flag only inside this isolated test since real D's production repo lock is still 0.1.4
    orig_runner = mgr._runner
    def _add_d_lock(cmd, **kw):
        if "--context-reset" in cmd and "--lock-file" not in cmd:
            cmd = [*cmd, "--lock-file", str(REAL_D_LOCK)]
        return orig_runner(cmd, **kw)
    mgr._runner = _add_d_lock

    ds0, derr0, dcode0 = mgr.context_reset(run_id=d_rid, action="status")
    assert derr0 is None and dcode0 == 200 and ds0["state"] == "idle" and ds0["tokens"] == 54321
    ds1, derr1, dcode1 = mgr.context_reset(run_id=d_rid, action="request", request_id="dreq-01")
    assert derr1 is None and dcode1 == 200 and ds1["state"] == "pending" and ds1["request_id"] == "dreq-01"
    ds2, derr2, dcode2 = mgr.context_reset(run_id=d_rid, action="cancel", request_id="dreq-01")
    assert derr2 is None and dcode2 == 200 and ds2["state"] == "cancelled"
