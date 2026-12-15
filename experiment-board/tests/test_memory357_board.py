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
from tests.helpers import running_board_server
from tests.test_launcher import _build_fixture_env

REAL_T_REPO = Path(__file__).resolve().parents[2] / "trajectory-ops"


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
    with running_board_server(store, cfg.web_dir) as (_srv, base, opener):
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


# ── 2. REAL T Integration: mixed sources (2 trees + 1 non-tree), conflict, volumes ──


@pytest.mark.skipif(not (REAL_T_REPO / "trajectory_ops" / "memory_merge.py").is_file(), reason="T candidate not present")
def test_real_t_mixed_sources_merge_conflict_volumes_and_bundle_preview(tmp_path: Path) -> None:
    """REAL T integration (zero mocks on T): 2 tree sources + 1 non-tree source, same-ID conflict, chunked volumes."""
    fx = _build_fixture_env(tmp_path)
    _enable_v2_on_fixture_runner(fx)
    mgr: LauncherManager = fx["mgr"]
    mgr.trajectory_ops_dir = REAL_T_REPO

    kc_path = fx["task_dir"] / "kaggle_contract.json"
    kc_doc = json.loads(kc_path.read_text(encoding="utf-8"))
    kc_doc.setdefault("direction", "maximize")
    kc_path.write_text(json.dumps(kc_doc), encoding="utf-8")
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


def test_item431_board_generations_current_pointer_and_uniform_p0_3_revocation(tmp_path: Path) -> None:
    """Verify Board readers (registry, tree_handoff, memory, bundle_inspector) obey CURRENT.json fail-closed & P0-3 uniform revocation."""
    from board.bundle_inspector import inspect_gen2_run_bundle
    from board.tree_handoff import resolve_u_local_dir_state

    fx = _build_fixture_env(tmp_path)
    mgr = fx["mgr"]
    comp = "name-that-llm"
    rid = "gen2-ntl-20261215-item431-gen"
    rdir = mgr.kaggle_output_root / rid
    u_dir = rdir / "u-local"
    gen1 = u_dir / "generations" / "att1-aaaaaaaaaaaaaaaa"
    (gen1 / "readonly_notes_bundle").mkdir(parents=True)
    (gen1 / "DEV_BRIEF_NEXT.md").write_text("# Gen1 Brief\n", encoding="utf-8")
    (gen1 / "TREE_NEXT.md").write_text("# Gen1 Tree\n", encoding="utf-8")
    (gen1 / "readonly_notes_bundle" / "NOTES_REDACTED.md").write_text("# Gen1 Notes\n", encoding="utf-8")
    (gen1 / "U_REPORT.json").write_text(json.dumps({"run_id": rid, "lane": "live", "task": "kaggle", "status": "ok", "semantic_ruler_id": "r1"}), encoding="utf-8")
    (gen1 / "PUBLISH_META.json").write_text(json.dumps({"run_id": rid, "line": "kaggle", "competition": comp, "publish_authorized": True, "sealed": True}), encoding="utf-8")
    (gen1 / "T0_PROMOTION.json").write_text(json.dumps({
        "run_id": rid, "action": "promote", "metric": "accuracy", "direction": 1, "semantic_ruler_id": "r1",
        "promoted_candidate": {"candidate_id": "cand-1", "dev_score": 0.91, "artifact_sha": "a" * 64, "entry_sha256": "b" * 64, "ruler_id": "r1"},
    }), encoding="utf-8")
    # Seed stale legacy flat files at u-local root to prove corrupt CURRENT.json NEVER falls back to flat!
    (u_dir / "DEV_BRIEF_NEXT.md").write_text("# Stale Flat Brief\n", encoding="utf-8")
    (u_dir / "TREE_NEXT.md").write_text("# Stale Flat Tree\n", encoding="utf-8")
    (u_dir / "U_REPORT.json").write_text(json.dumps({"run_id": rid, "lane": "live", "task": "kaggle", "status": "ok"}), encoding="utf-8")
    (u_dir / "PUBLISH_META.json").write_text(json.dumps({"run_id": rid, "line": "kaggle", "competition": comp, "publish_authorized": True}), encoding="utf-8")
    (u_dir / "CURRENT.json").write_text(json.dumps({
        "schema": "u-local-current-v1", "generation_id": "att1-aaaaaaaaaaaaaaaa", "generation_rel": "generations/att1-aaaaaaaaaaaaaaaa",
    }), encoding="utf-8")
    priv = mgr.gen2_state_dir / rid
    (priv / "host" / "promoted" / "cand-1").mkdir(parents=True)
    (priv / "RUN.json").write_text(json.dumps({"run_id": rid, "run_path": str(rdir), "phase": "sealed", "writer_exited_at": 1797200000.0}), encoding="utf-8")
    t0_reg = mgr._build_internal_registry()["targets"][f"kaggle:{comp}"]
    contract_doc = json.loads(Path(t0_reg["startpoints"][0]["contract_path"]).read_text(encoding="utf-8"))
    (priv / "JUDGE.json").write_text(json.dumps({"task": "kaggle", "kaggle": contract_doc}), encoding="utf-8")

    def _get_src():
        reg = mgr._build_internal_registry(gen2_runs=[{"run_id": rid, "line": "kaggle", "competition": comp, "run_dir": str(rdir)}])
        t = reg["targets"][f"kaggle:{comp}"]
        return next(s for s in t["memory_sources_internal"] if s["source_id"] == f"run:{rid}")

    # 1. Valid CURRENT.json resolves gen1 across brief, tree, materials, delivery, and bundle_inspector
    s_ok = _get_src()
    assert set(s_ok["available_parts"]) >= {"brief", "tree", "materials", "delivery"}
    assert s_ok["part_details"]["brief"]["path"] == str((gen1 / "DEV_BRIEF_NEXT.md").resolve())
    assert s_ok["part_details"]["tree"]["path"] == str((gen1 / "TREE_NEXT.md").resolve())
    assert s_ok["part_details"]["materials"]["base_materials"][0]["path"] == str((gen1 / "readonly_notes_bundle").resolve())
    bundle, berr = inspect_gen2_run_bundle(rid, [str(mgr.kaggle_output_root)], state_dir=mgr.gen2_state_dir, known_run_dir=rdir)
    assert berr is None and bundle is not None
    doc_rels = {it["rel_path"] for sec in bundle["sections"] if sec["id"] == "run_docs" for it in sec["items"]}
    assert "u-local/generations/att1-aaaaaaaaaaaaaaaa/DEV_BRIEF_NEXT.md" in doc_rels
    assert "u-local/generations/att1-aaaaaaaaaaaaaaaa/TREE_NEXT.md" in doc_rels

    # 2. P0-3: tree_revoked blocks tree ONLY; brief, materials, delivery remain available
    (u_dir / "PUBLISH_STATE.json").write_text(json.dumps({
        "schema": "post-run-publish-state-v1", "revoked": False, "tree_revoked": True, "assets_revoked": False, "pending_cancelled": False,
    }), encoding="utf-8")
    s_tr = _get_src()
    assert "tree" not in s_tr["available_parts"]
    assert {"brief", "materials", "delivery"}.issubset(set(s_tr["available_parts"]))

    # 3. P0-3: assets_revoked blocks delivery ONLY; brief, tree, materials remain available
    (u_dir / "PUBLISH_STATE.json").write_text(json.dumps({
        "schema": "post-run-publish-state-v1", "revoked": False, "tree_revoked": False, "assets_revoked": True, "pending_cancelled": False,
    }), encoding="utf-8")
    s_ar = _get_src()
    assert "delivery" not in s_ar["available_parts"]
    assert {"brief", "tree", "materials"}.issubset(set(s_ar["available_parts"]))

    # 4. P0-3: global revoked=True blocks ALL parts (brief, tree, materials, delivery) uniformly with Runner!
    (u_dir / "PUBLISH_STATE.json").write_text(json.dumps({
        "schema": "post-run-publish-state-v1", "revoked": True, "tree_revoked": True, "assets_revoked": True, "pending_cancelled": True,
    }), encoding="utf-8")
    s_all = _get_src()
    assert s_all["available_parts"] == []
    assert mgr._discover_readonly_briefs(comp, line="kaggle") == []

    # 5. P0-3: corrupt PUBLISH_STATE.json fails closed across ALL parts
    (u_dir / "PUBLISH_STATE.json").write_text("{corrupt", encoding="utf-8")
    assert _get_src()["available_parts"] == []
    (u_dir / "PUBLISH_STATE.json").unlink()

    # 6. P1-1: corrupt CURRENT.json fails closed across ALL readers and NEVER falls back to stale flat files!
    (u_dir / "CURRENT.json").write_text("{corrupt-current", encoding="utf-8")
    assert resolve_u_local_dir_state(u_dir)["ok"] is False
    assert _get_src()["available_parts"] == []
    assert mgr._discover_readonly_briefs(comp, line="kaggle") == []

    # 7. P1-1: legacy flat read-only compatibility works ONLY when CURRENT.json is absent
    (u_dir / "CURRENT.json").unlink()
    s_leg = _get_src()
    assert {"brief", "tree"}.issubset(set(s_leg["available_parts"]))
    assert s_leg["part_details"]["brief"]["path"] == str((u_dir / "DEV_BRIEF_NEXT.md").resolve())


def test_f3_f8_start_run_materials_delivery_revocation_and_hook_lock_busy_stdout(tmp_path: Path) -> None:
    """F3+F8 regression: start_run enforces revocation for materials-only and delivery-only plans without false-blocking independent inputs, and post_run_hook forwards lock_busy stdout."""
    import fcntl
    import shutil
    from board.contract import CONTRACT_FILE_PATH
    from board.tree_handoff import build_u_local_launch_context, render_post_run_hook_script

    fx = _build_fixture_env(tmp_path)
    mgr = fx["mgr"]
    pkg = mgr.kaggle_repo_dir / "packaging"
    pkg.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CONTRACT_FILE_PATH, pkg / "board_contract.v1.json")

    comp = "name-that-llm"
    rid = "gen2-ntl-20261215-f3f8"
    rdir = mgr.kaggle_output_root / rid
    u_dir = rdir / "u-local"
    gen1 = u_dir / "generations" / "att1-bbbbbbbbbbbbbbbb"
    (gen1 / "readonly_notes_bundle").mkdir(parents=True)
    (gen1 / "DEV_BRIEF_NEXT.md").write_text("# Gen1 Brief\n", encoding="utf-8")
    (gen1 / "TREE_NEXT.md").write_text("# Gen1 Tree\n", encoding="utf-8")
    (gen1 / "readonly_notes_bundle" / "NOTES_REDACTED.md").write_text("# Gen1 Notes\n", encoding="utf-8")
    (gen1 / "U_REPORT.json").write_text(json.dumps({"run_id": rid, "lane": "live", "task": "kaggle", "status": "ok", "semantic_ruler_id": "r1"}), encoding="utf-8")
    (gen1 / "PUBLISH_META.json").write_text(json.dumps({"run_id": rid, "line": "kaggle", "competition": comp, "publish_authorized": True, "sealed": True}), encoding="utf-8")
    (gen1 / "T0_PROMOTION.json").write_text(json.dumps({
        "run_id": rid, "action": "promote", "metric": "accuracy", "direction": 1, "semantic_ruler_id": "r1",
        "promoted_candidate": {"candidate_id": "cand-1", "dev_score": 0.91, "artifact_sha": "a" * 64, "entry_sha256": "b" * 64, "ruler_id": "r1"},
    }), encoding="utf-8")
    (u_dir / "CURRENT.json").write_text(json.dumps({
        "schema": "u-local-current-v1", "generation_id": "att1-bbbbbbbbbbbbbbbb", "generation_rel": "generations/att1-bbbbbbbbbbbbbbbb",
    }), encoding="utf-8")
    priv = mgr.gen2_state_dir / rid
    (priv / "host" / "promoted" / "cand-1").mkdir(parents=True)
    (priv / "RUN.json").write_text(json.dumps({"run_id": rid, "run_path": str(rdir), "phase": "sealed", "writer_exited_at": 1797200000.0}), encoding="utf-8")
    t0_reg = mgr._build_internal_registry()["targets"][f"kaggle:{comp}"]
    contract_doc = json.loads(Path(t0_reg["startpoints"][0]["contract_path"]).read_text(encoding="utf-8"))
    (priv / "JUDGE.json").write_text(json.dumps({"task": "kaggle", "kaggle": contract_doc}), encoding="utf-8")

    # 1) materials-only preflight -> assets-only revoke still starts (200), global revoke blocks start_run (409).
    pf_mat_ok, err_m1, st_m1 = mgr.preflight(
        {"line": "kaggle", "target_id": f"kaggle:{comp}", "overrides": {
            "memory_sources": [{"source_id": f"run:{rid}", "parts": ["materials"]}],
        }},
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert st_m1 == 200 and err_m1 is None and pf_mat_ok is not None
    pf_mat_glob, err_m2, st_m2 = mgr.preflight(
        {"line": "kaggle", "target_id": f"kaggle:{comp}", "overrides": {
            "memory_sources": [{"source_id": f"run:{rid}", "parts": ["materials"]}],
        }},
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert st_m2 == 200 and err_m2 is None and pf_mat_glob is not None
    pf_del, err_d, st_d = mgr.preflight(
        {"line": "kaggle", "target_id": f"kaggle:{comp}", "overrides": {
            "memory_sources": [{"source_id": f"run:{rid}", "parts": ["delivery"]}],
        }},
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert st_d == 200 and err_d is None and pf_del is not None

    # Assets-only revoke between preflight and start_run: delivery-only rejected 409, materials-only still 200!
    (u_dir / "PUBLISH_STATE.json").write_text(json.dumps({
        "schema": "post-run-publish-state-v1", "revoked": False, "tree_revoked": False, "assets_revoked": True, "pending_cancelled": False,
    }), encoding="utf-8")
    _, res_del, st_del = mgr.start_run(
        {"plan_id": pf_del["plan_id"], "plan_hash": pf_del["plan_hash"], "allow_warnings": True},
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert st_del == 409 and res_del == "memory_source_no_longer_eligible"
    res_mat_ok, err_mat_ok, st_mat_ok = mgr.start_run(
        {"plan_id": pf_mat_ok["plan_id"], "plan_hash": pf_mat_ok["plan_hash"], "allow_warnings": True},
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert st_mat_ok == 200 and err_mat_ok is None and res_mat_ok is not None

    # Global revoke between preflight and start_run: materials-only rejected 409!
    (u_dir / "PUBLISH_STATE.json").write_text(json.dumps({
        "schema": "post-run-publish-state-v1", "revoked": True, "tree_revoked": True, "assets_revoked": True, "pending_cancelled": True,
    }), encoding="utf-8")
    _, res_mat_glob, st_mat_glob = mgr.start_run(
        {"plan_id": pf_mat_glob["plan_id"], "plan_hash": pf_mat_glob["plan_hash"], "allow_warnings": True},
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert st_mat_glob == 409 and res_mat_glob == "memory_source_no_longer_eligible"

    # 2) F8: Real rendered post_run_hook.py forwards structured lock_busy stdout when reuse_exit_fact + non_blocking hits held lock.
    meta_root = mgr.kaggle_output_root / f"{rid}.meta"
    meta_dir = meta_root / "att-001"
    meta_dir.mkdir(parents=True, exist_ok=True)
    mgr_hook = LauncherManager(
        kaggle_output_root=mgr.kaggle_output_root,
        gen2_state_dir=mgr.gen2_state_dir,
        trajectory_ops_dir=REAL_T_REPO,
        alerts_path=tmp_path / "alerts.jsonl",
        jobs_path=tmp_path / "jobs_hook.json",
    )
    cfg = mgr_hook._build_post_run_cfg(
        run_id=rid, run_dir=rdir, meta_dir=meta_dir, attempt_id="att-001",
        unit_name=f"rsi-{rid}.service", line="kaggle", target_id=f"kaggle:{comp}",
        target_name="NTL",
        post_run={"auto_u_local": True, "save_assets": False, "update_tree_if_uncontested": True, "notify_on_complete": False},
        tree_path=None, tree_writeback_reserved=True, python_path=sys.executable, target_slug=comp,
        prior_u_local_dirs=[], prior_sources=[], explicit_prior_mode=True,
    )
    lc = build_u_local_launch_context(cfg, launch_status="launched")
    (meta_dir / "u_local_launch.json").write_text(json.dumps(lc), encoding="utf-8")
    os.chmod(meta_dir / "u_local_launch.json", 0o600)
    (meta_dir / "u_local_exit.json").write_text(json.dumps({
        "schema": "u-local-exit-fact-v1", "run_id": rid, "attempt_id": "att-001",
        "unit_name": f"rsi-{rid}.service", "run_dir": str(rdir), "state_root": str(mgr.gen2_state_dir),
        "service_result": "success", "exit_code": "exited", "exit_status": "0",
        "phase": "sealed", "box_stopped": True, "writer_exited_at": 1797200000.0,
        "exit_ok": True, "verified_sealed": True, "status": "completed",
        "launch_cfg_digest": lc["launch_cfg_digest"], "generation_protocol": "shared_v2",
    }), encoding="utf-8")
    cfg["launch_cfg_digest"] = lc["launch_cfg_digest"]
    hook_path = meta_dir / "post_run_hook.py"
    hook_path.write_text(render_post_run_hook_script(cfg), encoding="utf-8")
    os.chmod(hook_path, 0o700)
    (u_dir / "PUBLISH_STATE.json").unlink()
    lock_p = meta_root / ".u-local.gen.lock"
    with lock_p.open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            env = dict(os.environ)
            env["RSI_POST_RUN_HOOK_REUSE_EXIT_FACT"] = "1"
            env["RSI_POST_RUN_HOOK_NON_BLOCKING"] = "1"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            proc = subprocess.run([sys.executable, str(hook_path)], capture_output=True, text=True, env=env, timeout=30)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    assert proc.returncode == 0
    payload = json.loads((proc.stdout or "").strip().splitlines()[-1])
    assert payload.get("status") == "skipped_in_progress" and payload.get("lock_busy") is True


