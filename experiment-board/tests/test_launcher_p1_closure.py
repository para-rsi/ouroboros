"""Comprehensive regression tests closing all Codex P1 & P2 findings on experiment-board."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pytest

from board.cache import BoardStateStore
from board.config import BoardConfig
from board.server import ExperimentBoardHTTPServer
from tests.test_launcher import _build_fixture_env


def _http_call(
    base: str,
    method: str,
    path: str,
    *,
    body: Optional[bytes] = None,
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, Dict[str, Any], Dict[str, str]]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(f"{base}{path}", data=body, headers=headers or {}, method=method)
    try:
        with opener.open(req, timeout=5) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, json.loads(resp.read().decode("utf-8")), hdrs
    except urllib.error.HTTPError as exc:
        hdrs = {k.lower(): v for k, v in exc.headers.items()}
        return exc.code, json.loads(exc.read().decode("utf-8")), hdrs


def test_p1_2_p2_2_loopback_host_whitelist_security_headers_malformed_origin_and_nonloopback_503(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    cfg_lb = BoardConfig(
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
    )
    store_lb = BoardStateStore(
        cfg_lb,
        systemd_discoverer=lambda: [],
        disk_discoverer=lambda _r: [],
        cockpit_fetcher=lambda _u, _t: None,
        launcher_manager=fx["mgr"],
    )
    srv = ExperimentBoardHTTPServer(("127.0.0.1", 0), store_lb, cfg_lb.web_dir)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # Valid Host -> 200 + clickjacking defense headers
        st, doc, hdrs = _http_call(base, "GET", "/api/launcher/auth")
        assert st == 200 and doc["loopback_only"] is True
        assert hdrs.get("x-frame-options") == "DENY"
        assert "frame-ancestors 'none'" in (hdrs.get("content-security-policy") or "")

        # DNS rebinding Host header on GET and POST -> 403 invalid_host_header
        st_bad_get, d_bad_get, _ = _http_call(base, "GET", "/api/health", headers={"Host": f"evil.com:{port}"})
        assert st_bad_get == 403 and d_bad_get["error"] == "invalid_host_header"

        st_bad_post, d_bad_post, _ = _http_call(
            base,
            "POST",
            "/api/launcher/views",
            body=b"{}",
            headers={"Host": "evil.com", "Content-Type": "application/json"},
        )
        assert st_bad_post == 403 and d_bad_post["error"] == "invalid_host_header"

        # Malformed Origin port (P2-2) -> 403 origin_invalid (not 500 ValueError)
        st_orig, d_orig, _ = _http_call(
            base,
            "POST",
            "/api/launcher/views",
            body=b'{"line":"kaggle","name":"v","keys":[]}',
            headers={"Content-Type": "application/json", "Origin": "http://127.0.0.1:notaport"},
        )
        assert st_orig == 403 and d_orig["error"] == "origin_invalid"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=3)

    # Non-loopback without token configured -> 503 on GET /api/launcher/catalog & jobs
    cfg_pub = BoardConfig(
        host="0.0.0.0",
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
        operator_token=None,
        operator_token_file=None,
    )
    store_pub = BoardStateStore(
        cfg_pub,
        systemd_discoverer=lambda: [],
        disk_discoverer=lambda _r: [],
        cockpit_fetcher=lambda _u, _t: None,
        launcher_manager=fx["mgr"],
    )
    srv_p = ExperimentBoardHTTPServer(("0.0.0.0", 0), store_pub, cfg_pub.web_dir)
    tp = threading.Thread(target=srv_p.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    tp.start()
    try:
        base_p = f"http://127.0.0.1:{srv_p.server_address[1]}"
        st_c, d_c, _ = _http_call(base_p, "GET", "/api/launcher/catalog")
        assert st_c == 503 and d_c["error"] == "operator_auth_not_configured"
        st_a, d_a, _ = _http_call(base_p, "GET", "/api/launcher/auth")
        assert st_a == 200 and d_a["auth_required"] is True
    finally:
        srv_p.shutdown()
        srv_p.server_close()
        tp.join(timeout=3)

    # IPv6 address_family selection (P2-2)
    try:
        srv6 = ExperimentBoardHTTPServer(("::1", 0), store_lb, cfg_lb.web_dir)
        assert srv6.address_family == socket.AF_INET6
        assert srv6.loopback_only is True
        srv6.server_close()
    except OSError:
        pytest.skip("IPv6 loopback unavailable on host")


def test_p1_3_main_account_confirm_text_mandatory_on_start(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr = fx["mgr"]
    pf, err, code = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "mode": "default",
            "overrides": {
                "worker": "gpu03",
                "gpu_indices": "6",
                "enable_platform": True,
                "submission_accounts": ["zhitaoz"],
                "allow_main_account_explicit_ack": True,
            },
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code == 200 and err is None and pf is not None and pf["can_start"] is True

    # Omitting main_account_confirm_text MUST fail 400!
    _, err_omit, code_omit = mgr.start_run(
        {
            "plan_id": pf["plan_id"],
            "plan_hash": pf["plan_hash"],
            "allow_warnings": True,
            "allow_main_account_explicit_ack": True,
        }
    )
    assert code_omit == 400 and err_omit == "main_account_confirm_text_required"

    # Wrong confirm text MUST fail 400!
    _, err_wrong, code_wrong = mgr.start_run(
        {
            "plan_id": pf["plan_id"],
            "plan_hash": pf["plan_hash"],
            "allow_warnings": True,
            "allow_main_account_explicit_ack": True,
            "main_account_confirm_text": "aodiwang",
        }
    )
    assert code_wrong == 400 and err_wrong == "main_account_confirm_text_mismatch"

    # Exact case-insensitive trimmed "  ZhiTaoZ " succeeds!
    res_ok, err_ok, code_ok = mgr.start_run(
        {
            "plan_id": pf["plan_id"],
            "plan_hash": pf["plan_hash"],
            "allow_warnings": True,
            "allow_main_account_explicit_ack": True,
            "main_account_confirm_text": "  ZhiTaoZ ",
        }
    )
    assert code_ok == 200 and err_ok is None and res_ok is not None


def test_p1_5_p1_9_p1_10_p1_11_p2_3_clean_seed_darvin_honest_wrapper_and_on_demand_dr_health(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr = fx["mgr"]
    dr_calls = {"n": 0}

    def _spy_dr(url: str, timeout: float) -> Dict[str, Any]:
        dr_calls["n"] += 1
        return {"ok": True, "url": url}

    mgr._dr_health_fetcher = _spy_dr

    # P2-3: default get_catalog MUST NOT probe 18795/health
    cat = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    assert dr_calls["n"] == 0
    assert cat["services"]["deep_research"]["probed"] is False

    # Explicit probe_dr=True probes on demand
    cat_ref = mgr.get_catalog(machines=fx["machines"], cockpit_available=True, probe_dr=True)
    assert dr_calls["n"] == 1
    assert cat_ref["services"]["deep_research"]["ok"] is True

    # P1-5: Kaggle greenfield binds a REAL isolated clean skeleton dir (not None / not hot contract T0)
    # and populates structured public_data_allowlist excluding carryover mounts
    for c_path in mgr.kaggle_tasks_dir.glob("*/kaggle_contract.json"):
        cdoc = json.loads(c_path.read_text(encoding="utf-8"))
        cdoc["readonly"] = {"ntl-public": "/mnt/zt/disk4/ntl-public", "ntl-r6-carryover": "/mnt/zt/disk4/ntl-r6-carryover"}
        c_path.write_text(json.dumps(cdoc), encoding="utf-8")
    pf_gf, err, code = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "mode": "default",
            "overrides": {"start_mode": "greenfield", "worker": "gpu03", "gpu_indices": "5"},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code == 200 and err is None and pf_gf is not None
    sp_path = pf_gf["launch_profile_preview"]["startpoint"]["startpoint_path"]
    assert sp_path is not None and Path(sp_path).is_dir()
    assert "clean-seeds" in sp_path
    assert pf_gf["launch_profile_preview"]["startpoint"].get("public_data_allowlist") == ["ntl-public"]

    # P1-10 & Wave 2: Darvin v0.1.2 exposes full toolbox (L1/L2/L3/fetch/paper/alt_worker/default_skills/auto_u_local) & early_finish allow/deny
    d_obs = next(t for t in cat["targets"] if t["id"] == "darvin:obstacle270")
    for expected_v012 in (
        "l1_search_enabled",
        "l2_egress_enabled",
        "enable_dr",
        "fetch_enabled",
        "paper_enabled",
        "alt_worker_enabled",
        "default_skills",
        "post_run_auto_u_local",
    ):
        assert expected_v012 in d_obs["supported_params"]
    pf_ef, err_ef, code_ef = mgr.preflight(
        {
            "line": "darvin",
            "target_id": "darvin:obstacle270",
            "overrides": {"early_finish": "deny"},
        }
    )
    assert code_ef == 200 and err_ef is None and pf_ef is not None
    assert pf_ef["launch_profile_preview"]["timing_budget"]["early_finish"] == "deny"
    assert pf_ef["stop_mode"] == "graceful_seal" and pf_ef["stop_signal"] == "SIGTERM"

    # P1-11: Word/PPT wrapper targets reject greenfield mode (never fake greenfield_pure) & derive preview from argv
    _, err_w_gf, code_w_gf = mgr.preflight(
        {
            "line": "darvin",
            "target_id": "darvin:word_delivery",
            "overrides": {"start_mode": "greenfield"},
        }
    )
    assert code_w_gf == 400 and err_w_gf == "greenfield_not_supported_for_wrapper_target"

    pf_word, err_w, code_w = mgr.preflight(
        {
            "line": "darvin",
            "target_id": "darvin:word_delivery",
            "overrides": {"enable_dr": False},
        }
    )
    assert code_w == 200 and err_w is None and pf_word is not None
    assert pf_word["purity_tag"] != "greenfield_pure"
    mounted_w = {m["container_path"] for m in pf_word["mounted_readonly_files"]}
    assert "/inputs/dev" in mounted_w and "/inputs/gen2/DEV_BRIEF.md" in mounted_w
    assert "/inputs/gen2/dr" not in mounted_w


def test_p1_12_atomic_tree_writeback_contested_409_in_start_lock(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr = fx["mgr"]

    # Both plans preflighted while no run is active -> both initially get tree_writeback_enabled=True
    req = {
        "line": "kaggle",
        "target_id": "kaggle:name-that-llm",
        "mode": "default",
        "overrides": {"worker": "gpu03", "gpu_indices": "6", "tree_enabled": True, "tree_writeback_enabled": True},
    }
    pf1, e1, c1 = mgr.preflight(req, machines=fx["machines"], cockpit_available=True)
    pf2, e2, c2 = mgr.preflight(req, machines=fx["machines"], cockpit_available=True)
    assert c1 == 200 and c2 == 200 and pf1 is not None and pf2 is not None
    assert pf1["tree_writeback_auto_downgraded"] is False
    assert pf2["tree_writeback_auto_downgraded"] is False

    # First start succeeds and holds TREE.md writeback reservation
    s1, se1, sc1 = mgr.start_run({"plan_id": pf1["plan_id"], "plan_hash": pf1["plan_hash"], "allow_warnings": True})
    assert sc1 == 200 and se1 is None and s1 is not None

    # Second start racing with first MUST fail 409 tree_writeback_contested under atomic lock!
    s2, se2, sc2 = mgr.start_run({"plan_id": pf2["plan_id"], "plan_hash": pf2["plan_hash"], "allow_warnings": True})
    assert sc2 == 409 and se2 == "tree_writeback_contested"
    assert s2 is not None and pf1["run_id_preview"] in (s2.get("conflicting_run_ids") or [])


def test_p1_13_p2_4_p2_5_post_run_hook_strict_classification_templates_and_alerts(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr = fx["mgr"]

    # P1-13: Post-run hook MUST NOT report completed on non-zero exit status even if RUN.json says sealed!
    run_id = "gen2-ntl-test-hook"
    run_dir = tmp_path / "disk4" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = run_dir.parent / f"{run_dir.name}.meta" / "att-1"
    meta_dir.mkdir(parents=True, exist_ok=True)
    priv_dir = tmp_path / "gen2-host" / run_id
    priv_dir.mkdir(parents=True, exist_ok=True)
    (priv_dir / "RUN.json").write_text(json.dumps({"phase": "sealed", "writer_exited_at": 12345.0}), encoding="utf-8")

    hook_src = mgr._build_post_run_hook_script(
        run_id=run_id,
        run_dir=run_dir,
        meta_dir=meta_dir,
        attempt_id="att-1",
        unit_name="rsi-launch-test.service",
        line="kaggle",
        target_id="kaggle:name-that-llm",
        target_name="NTL",
        post_run={"auto_u_local": False, "update_tree_if_uncontested": False, "notify_on_complete": True},
        tree_path=None,
        tree_writeback_reserved=False,
        python_path=sys.executable,
    )
    hook_file = meta_dir / "post_run_hook.py"
    hook_file.write_text(hook_src, encoding="utf-8")
    hook_file.chmod(0o700)

    env_fail = {**os.environ, "SERVICE_RESULT": "exit-code", "EXIT_CODE": "exited", "EXIT_STATUS": "1"}
    p_fail = subprocess.run([sys.executable, "-B", str(hook_file)], env=env_fail, capture_output=True, text=True, check=False)
    assert p_fail.returncode == 0
    ev_fail = json.loads((meta_dir / "completion_event.json").read_text(encoding="utf-8"))
    assert ev_fail["status"] == "failed"

    env_ok = {**os.environ, "SERVICE_RESULT": "success", "EXIT_CODE": "exited", "EXIT_STATUS": "0"}
    p_ok = subprocess.run([sys.executable, "-B", str(hook_file)], env=env_ok, capture_output=True, text=True, check=False)
    assert p_ok.returncode == 0
    ev_ok = json.loads((meta_dir / "completion_event.json").read_text(encoding="utf-8"))
    assert ev_ok["status"] == "completed"

    # P2-4: Strict view/template validation & rendering Darvin/Word template without Kaggle-only ack field
    _, e_vn, c_vn = mgr.save_view({"line": "kaggle", "name": 123, "keys": []})
    assert c_vn == 400 and e_vn == "invalid_view_name"
    _, e_tn, c_tn = mgr.save_template({"line": "darvin", "target_id": "darvin:nonexistent", "name": "bad", "values": {}})
    assert c_tn == 400 and e_tn == "unknown_target_id"

    tpl_w, e_tw, c_tw = mgr.save_template(
        {
            "line": "darvin",
            "target_id": "darvin:word_delivery",
            "name": "word-fast",
            "mode": "default",
            "overrides": {"enable_dr": False},
        }
    )
    assert c_tw == 200 and e_tw is None and tpl_w is not None
    rendered_w, err_rw = mgr.render_template_profile("word-fast")
    assert err_rw is None and rendered_w is not None
    assert rendered_w["preflight_mode"] == "host_profile"
    assert rendered_w["profile"]["schema_version"] == "gen2-profile/v1"
    assert rendered_w["profile"]["submission"]["enabled"] is False
    assert rendered_w["profile"]["submission"]["accounts"] == []

    # P2-5: Monotonic alert read retention preserves visible alerts even with >500 historical read IDs
    rpath = mgr._alerts_read_state_path()
    assert rpath is not None
    rpath.write_text(
        json.dumps({"read_ids": [f"evt-zzzz-{i:04d}" for i in range(600)]}),
        encoding="utf-8",
    )
    # Mark visible alert read (lexicographically smaller ID "evt-0000-vis" would have been dropped by sorted()[-500:]!)
    vis_ev = {"event_id": "evt-0000-vis", "run_id": run_id, "created_at": 9999999999.0, "read": False}
    fx["alerts_path"].write_text(json.dumps(vis_ev) + "\n", encoding="utf-8")
    res_rd, err_rd, code_rd = mgr.mark_alerts_read({"event_ids": ["evt-0000-vis"]})
    assert code_rd == 200 and err_rd is None and res_rd is not None
    assert res_rd["unread_count"] == 0
    reloaded = mgr.get_alerts()
    assert reloaded["unread_count"] == 0
