"""Item #128 Wave 2 & Item #130 tests: Darvin v0.1.2 toolbox, Word champion/gateway, Scheme A u-local hook, cache headers."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Any, Dict

from board.cache import BoardStateStore
from board.config import BoardConfig
from board.launcher import LauncherManager
from board.server import ExperimentBoardHTTPServer
from tests.test_launcher import _build_fixture_env


def test_wave2_darvin_v012_toolbox_capabilities_and_cli_render(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    cat = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    darvin_targets = {t["id"]: t for t in cat["targets"] if t["line"] == "darvin"}
    assert "darvin:ppt322" in darvin_targets
    assert "darvin:word_delivery" in darvin_targets

    for tid, t in darvin_targets.items():
        assert t["capabilities"]["supports_host_profile"] is True, tid
        assert t["capabilities"]["preflight_mode"] == "host_profile", tid
        assert "supports_greenfield" in t["capabilities"], tid
        assert "supports_resume" in t["capabilities"], tid
        for key in (
            "l1_search_enabled",
            "l2_egress_enabled",
            "l2_allow_public",
            "l2_proxy_url",
            "enable_dr",
            "fetch_enabled",
            "paper_enabled",
            "alt_worker_enabled",
            "default_skills",
            "early_finish",
            "post_run_auto_u_local",
        ):
            assert key in t["supported_params"], f"{tid} missing {key}"

    # L2 allow_public=True succeeds even with empty domain allowlist; explicit fetch_enabled=True works independently
    pf_pub, err_pub, code_pub = mgr.preflight(
        {
            "line": "darvin",
            "target_id": "darvin:ppt322",
            "overrides": {
                "early_finish": "allow",
                "default_skills": False,
                "l1_search_enabled": False,
                "l2_egress_enabled": True,
                "l2_allow_public": True,
                "l2_allowed_domains": "",
                "enable_dr": False,
                "fetch_enabled": True,
                "paper_enabled": False,
                "alt_worker_enabled": True,
                "alt_worker_max_calls": 4,
            },
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code_pub == 200 and err_pub is None and pf_pub is not None
    assert pf_pub["can_start"] is True
    lp = pf_pub["launch_profile_preview"]
    assert lp["resources"]["default_skills"] is False
    assert lp["timing_budget"]["early_finish"] == "allow"
    assert lp["network_research"]["l2_egress"]["enabled"] is True
    assert lp["network_research"]["l2_egress"]["allow_public"] is True
    assert lp["network_research"]["fetch"]["enabled"] is True
    assert lp["network_research"]["paper"]["enabled"] is False
    assert lp["alt_worker"]["enabled"] is True and lp["alt_worker"]["max_calls_per_run"] == 4

    # Kaggle default_skills=False uses CLI flag --no-default-skills and does NOT emit unknown resources.default_skills
    pf_kg, err_kg, code_kg = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"worker": "gpu03", "gpu_indices": "6", "default_skills": False},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code_kg == 200 and err_kg is None and pf_kg is not None
    assert "default_skills" not in pf_kg["launch_profile_preview"]["resources"]
    assert "--no-default-skills" in pf_kg["command_preview"]["argv"]

    # Render Darvin template via scripts/launcher_template_cli.py
    tpl, err_t, code_t = mgr.save_template(
        {
            "line": "darvin",
            "target_id": "darvin:ppt322",
            "name": "obs-v012-cli",
            "mode": "default",
            "overrides": {"early_finish": "deny", "l2_egress_enabled": False},
        }
    )
    assert code_t == 200 and err_t is None and tpl is not None
    cli_script = Path(__file__).resolve().parent.parent / "scripts" / "launcher_template_cli.py"
    env_cli = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parent.parent),
        "RSI_BOARD_LAUNCHER_TEMPLATES": str(fx["templates_path"]),
        "RSI_BOARD_LAUNCHER_JOBS": str(fx["jobs_path"]),
        "RSI_BOARD_LAUNCHER_PLANS": str(fx["plans_path"]),
        "RSI_BOARD_LAUNCHER_VIEWS": str(fx["views_path"]),
        "RSI_BOARD_LAUNCHER_ALERTS": str(fx["alerts_path"]),
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(cli_script),
            "--templates-path",
            str(fx["templates_path"]),
            "--render-profile",
            "obs-v012-cli",
        ],
        env=env_cli,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    rendered = json.loads(proc.stdout)
    assert rendered["schema_version"] == "gen2-profile/v1"
    assert rendered["line"] == "darvin"
    assert rendered["submission"]["enabled"] is False
    assert rendered["submission"]["accounts"] == []


def test_item130_gateway_vs_search_separation_and_word_champion_discovery(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]
    secrets_dir = tmp_path / "rsi-secrets"

    # Replace rsi-lab-provider.env with a REAL search-only profile (NO RSI_MODEL_BASE_URL!)
    # and add rsi-research-provider.env as a valid model gateway profile
    (secrets_dir / "rsi-lab-provider.env").write_text(
        "TAVILY_API_KEY=TVLY_SECRET_NEVER_ECHO\nSERPER_API_KEY=SERP_SECRET_NEVER_ECHO\n",
        encoding="utf-8",
    )
    (secrets_dir / "rsi-research-provider.env").write_text(
        "RSI_MODEL_BASE_URL=http://172.28.4.3:4000\nKAGGLE_PHANROUTER_API_KEY=SK_RESEARCH_NEVER_ECHO\n",
        encoding="utf-8",
    )

    # Create a sealed R3 Word champion in gen2_state_dir + darvin_output_root (sealed RUN.json + Host receipt + SHA match!)
    from board.launcher import _compute_gen2_artifact_hash

    r3_run_id = "darvin-word-delivery-gen2-v011-20261207-r3"
    cid = "e-ee75480c9c03a1783fd41d9315c1d24689d2c0938fa1f66a3ad70c52240f9ae6"
    champ_dir = tmp_path / "gen2-host" / r3_run_id / "host" / "promoted" / cid
    (champ_dir / "service").mkdir(parents=True)
    (champ_dir / "DARVIN_DELIVERY.json").write_text(json.dumps({"id": cid}), encoding="utf-8")
    (champ_dir / "VALUES.yaml").write_text("version: 1\n", encoding="utf-8")
    (champ_dir / "service" / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
    (champ_dir / "service" / "main.py").write_text("print('ok')\n", encoding="utf-8")
    champ_sha = _compute_gen2_artifact_hash(champ_dir)
    assert champ_sha is not None
    r3_state_dir = tmp_path / "gen2-host" / r3_run_id
    (r3_state_dir / "RUN.json").write_text(
        json.dumps({"run_id": r3_run_id, "phase": "sealed", "writer_exited_at": 1796652210.0}),
        encoding="utf-8",
    )
    receipt_payload = {
        "refs": [cid],
        "seats": {cid: {"sha256": champ_sha}},
        "artifact_sha256s": {cid: champ_sha},
        "dev_score": 0.776786,
        "delivery": {"cases_hard_passed": 5, "cases_total": 7},
    }
    host_receipt_path = r3_state_dir / "host" / "FINAL_SELECTION_RECEIPT.json"
    host_receipt_path.write_text(json.dumps(receipt_payload), encoding="utf-8")
    r3_run_dir = tmp_path / "disk4" / "darvin-rsi" / r3_run_id
    r3_run_dir.mkdir(parents=True)
    receipt_path = r3_run_dir / "FINAL_SELECTION_RECEIPT.json"
    receipt_path.write_text(json.dumps(receipt_payload), encoding="utf-8")

    cat = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    word_t = next(t for t in cat["targets"] if t["id"] == "darvin:word_delivery")
    gw_ids = {p["id"] for p in word_t["profiles"]["gateway_profiles"]}
    search_ids = {p["id"] for p in word_t["profiles"]["search_profiles"]}
    assert "rsi-research-provider" in gw_ids
    assert "rsi-lab-provider" not in gw_ids
    assert "rsi-lab-provider" in search_ids

    assert word_t["defaults"]["gateway_profile"] == "rsi-research-provider"
    assert word_t["defaults"]["startpoint_id"] == f"word-champ:{r3_run_id}:{cid[:14]}"
    sp0 = word_t["startpoints"][0]
    assert sp0["candidate_id"] == cid
    assert sp0["expected_sha256"] == champ_sha

    # Preflight with valid gateway + champion propagates startpoint_path, --expected-candidate-sha256, --startpoint-receipt-path
    pf_ok, err_ok, code_ok = mgr.preflight(
        {"line": "darvin", "target_id": "darvin:word_delivery"},
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code_ok == 200 and err_ok is None and pf_ok is not None
    assert pf_ok["can_start"] is True
    assert pf_ok["launch_profile_preview"]["startpoint"]["startpoint_path"] == str(champ_dir.resolve())
    argv_ok = pf_ok["command_preview"]["argv"]
    assert "--expected-candidate-sha256" in argv_ok and champ_sha in argv_ok
    assert "--startpoint-receipt-path" in argv_ok and str(host_receipt_path.resolve()) in argv_ok
    serialized_ok = json.dumps(pf_ok)
    assert "TVLY_SECRET_NEVER_ECHO" not in serialized_ok
    assert "SK_RESEARCH_NEVER_ECHO" not in serialized_ok

    # Misusing search-only rsi-lab-provider as model gateway MUST fail closed with gateway_profile_capability
    pf_bad, err_bad, code_bad = mgr.preflight(
        {
            "line": "darvin",
            "target_id": "darvin:word_delivery",
            "overrides": {"gateway_profile": "rsi-lab-provider"},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code_bad == 200 and err_bad is None and pf_bad is not None
    assert pf_bad["can_start"] is False
    assert any(c["id"] == "gateway_profile_capability" and c["status"] == "fail" for c in pf_bad["checks"])
    assert "TVLY_SECRET_NEVER_ECHO" not in json.dumps(pf_bad)


def test_wave2_scheme_a_trajectory_ops_u_local_hook_and_brief_discovery(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    # Create a fake trajectory_ops.cli module that verifies non-overlapping --output-dir & --prior-u-local-dir
    fake_tops = tmp_path / "fake-trajectory-ops"
    (fake_tops / "trajectory_ops").mkdir(parents=True)
    (fake_tops / "trajectory_ops" / "__init__.py").write_text("", encoding="utf-8")
    (fake_tops / "trajectory_ops" / "cli.py").write_text(
        """import argparse, json, os, sys
from pathlib import Path

p = argparse.ArgumentParser()
sub = p.add_subparsers(dest="cmd")
u = sub.add_parser("u-local")
u.add_argument("--run-id", required=True)
u.add_argument("--output-dir", required=True)
u.add_argument("--state-root", required=True)
u.add_argument("--lane", default="live")
u.add_argument("--tech-memory-mode", default="deterministic")
u.add_argument("--prior-u-local-dir")
u.add_argument("--allowed-prior-root")
args, _ = p.parse_known_args()

out_dir = Path(args.output_dir).resolve()
if not any(part.endswith(".meta") for part in out_dir.parts):
    print("output_dir_overlaps_source_run_path", file=sys.stderr)
    sys.exit(2)

if os.environ.get("MOCK_ULOCAL_FAIL") == "1":
    print("simulated_u_local_error", file=sys.stderr)
    sys.exit(3)

out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "DEV_BRIEF_NEXT.md").write_text(f"# Scheme A Brief for {args.run_id}\\nprior={args.prior_u_local_dir}\\n", encoding="utf-8")
(out_dir / "TREE_NEXT.md").write_text("# Scheme A Tree Next\\n", encoding="utf-8")
(out_dir / "U_REPORT.json").write_text(
    json.dumps({
        "run_id": args.run_id,
        "lane": args.lane,
        "status": "ok",
        "prior_u_local_dir": args.prior_u_local_dir,
        "allowed_prior_root": args.allowed_prior_root,
    }),
    encoding="utf-8",
)
print(json.dumps({"ok": True, "output_dir": str(out_dir)}))
""",
        encoding="utf-8",
    )

    # Seed a prior same-competition Darvin u-local dir (with live U_REPORT.json) for lineage discovery
    darvin_out = tmp_path / "disk4" / "darvin-rsi"
    prior_run = darvin_out / "darvin-ppt322-gen2-20261207-0100"
    (prior_run / "u-local").mkdir(parents=True)
    (prior_run / "u-local" / "DEV_BRIEF_NEXT.md").write_text("# Prior PPT Brief\n", encoding="utf-8")
    (prior_run / "u-local" / "U_REPORT.json").write_text(
        json.dumps({"run_id": prior_run.name, "task": "ppt322", "lane": "live", "status": "ok"}),
        encoding="utf-8",
    )
    priv_prior = tmp_path / "gen2-host" / prior_run.name
    priv_prior.mkdir(parents=True)
    (priv_prior / "RUN.json").write_text(json.dumps({"phase": "sealed", "writer_exited_at": 1796600000.0}), encoding="utf-8")
    (priv_prior / "JUDGE.json").write_text(json.dumps({"task": "darvin", "darvin": {"slug": "ppt322"}}), encoding="utf-8")

    # Also seed a contract DEV_BRIEF.md inside prior_run that MUST NEVER be discovered
    (prior_run / "DEV_BRIEF.md").write_text("# Contract Brief MUST BE IGNORED\n", encoding="utf-8")

    # Verify _discover_readonly_briefs discovers <run_dir>/u-local/DEV_BRIEF_NEXT.md for Darvin and ignores DEV_BRIEF.md
    darvin_briefs = mgr._discover_readonly_briefs("ppt322", line="darvin")
    assert len(darvin_briefs) == 1
    assert str(darvin_briefs[0]["path"]) == str((prior_run / "u-local" / "DEV_BRIEF_NEXT.md").resolve())
    assert Path(darvin_briefs[0]["path"]).name == "DEV_BRIEF_NEXT.md"

    # Build & run Scheme A hook for a newly sealed Darvin run with update_tree_if_uncontested=True
    run_id = "darvin-ppt322-gen2-20261208-0500"
    run_dir = darvin_out / run_id
    run_dir.mkdir(parents=True)
    meta_dir = run_dir.parent / f"{run_dir.name}.meta" / "att-w2"
    meta_dir.mkdir(parents=True)
    priv_dir = tmp_path / "gen2-host" / run_id
    priv_dir.mkdir(parents=True)
    (priv_dir / "RUN.json").write_text(json.dumps({"phase": "sealed", "writer_exited_at": 1796670000.0}), encoding="utf-8")
    tree_file = tmp_path / "darvin-rsi" / "memory" / "competitions" / "ppt322" / "TREE.md"
    orig_tree = tree_file.read_text(encoding="utf-8")

    hook_src = mgr._build_post_run_hook_script(
        run_id=run_id,
        run_dir=run_dir,
        meta_dir=meta_dir,
        attempt_id="att-w2",
        unit_name="rsi-launch-obs-w2.service",
        line="darvin",
        target_id="darvin:ppt322",
        target_name="Darvin PPT #322",
        post_run={"auto_u_local": True, "update_tree_if_uncontested": True, "notify_on_complete": True},
        tree_path=str(tree_file),
        tree_writeback_reserved=True,
        python_path=sys.executable,
    )
    # Point the generated hook script to our fake trajectory_ops dir for isolated unit testing
    hook_src = hook_src.replace(
        "/mnt/disk1/zengzhitao/rsi-lab/trajectory-ops",
        str(fake_tops),
    )
    hook_file = meta_dir / "post_run_hook.py"
    hook_file.write_text(hook_src, encoding="utf-8")
    hook_file.chmod(0o700)

    env_ok = {**os.environ, "SERVICE_RESULT": "success", "EXIT_CODE": "exited", "EXIT_STATUS": "0"}
    res_ok = subprocess.run([sys.executable, "-B", str(hook_file)], env=env_ok, capture_output=True, text=True, check=False)
    assert res_ok.returncode == 0, res_ok.stderr

    ev = json.loads((meta_dir / "completion_event.json").read_text(encoding="utf-8"))
    assert ev["status"] == "completed"
    assert ev["u_local"]["status"] == "ok"
    assert ev["u_local"]["engine"] == "trajectory_ops_scheme_a"
    assert ev["u_local"]["prior_u_local_dir"] is None

    pub_brief = run_dir / "u-local" / "DEV_BRIEF_NEXT.md"
    assert pub_brief.is_file()
    assert "prior=None" in pub_brief.read_text(encoding="utf-8")
    assert (run_dir / "DEV_BRIEF_NEXT.md").is_file()
    # Legacy TREE.md must NOT be double-written; handoff metadata recorded instead
    assert tree_file.read_text(encoding="utf-8") == orig_tree
    receipt = json.loads((meta_dir / "tree_next_handoff.json").read_text())
    assert receipt["tree_next_sha256"] == hashlib.sha256((run_dir / "u-local/TREE_NEXT.md").read_bytes()).hexdigest()

    selected = prior_run / "u-local/TREE_NEXT.md"
    selected.write_text("# Prior")
    hook_file.write_text(hook_src.replace(str(tree_file), str(selected)))
    subprocess.run([sys.executable, "-B", str(hook_file)], env=env_ok, check=True)
    assert f"prior={selected.parent.resolve()}" in pub_brief.read_text()
    assert selected.read_text() == "# Prior"

    # On failure, MUST NOT publish or reuse a stale DEV_BRIEF_NEXT.md
    (run_dir / "DEV_BRIEF_NEXT.md").write_text("# STALE SHOULD BE REMOVED\n", encoding="utf-8")
    env_fail_u = {**env_ok, "MOCK_ULOCAL_FAIL": "1"}
    res_fu = subprocess.run([sys.executable, "-B", str(hook_file)], env=env_fail_u, capture_output=True, text=True, check=False)
    assert res_fu.returncode == 0
    ev_fu = json.loads((meta_dir / "completion_event.json").read_text(encoding="utf-8"))
    assert ev_fu["u_local"]["status"].startswith("rc=")
    assert not (run_dir / "DEV_BRIEF_NEXT.md").exists()


def test_wave2_no_store_cache_headers_and_single_instance_module_graph(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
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
    )
    store = BoardStateStore(
        cfg,
        systemd_discoverer=lambda: [],
        disk_discoverer=lambda _roots: [],
        cockpit_fetcher=lambda _url, _to: None,
        launcher_manager=fx["mgr"],
    )
    srv = ExperimentBoardHTTPServer(("127.0.0.1", 0), store, cfg.web_dir)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    t.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        for path in ("/web/index.html", "/web/js/launcher.js?v=20261208f", "/web/styles.css?v=20261208f", "/web/basement.css?v=20261208f"):
            req = urllib.request.Request(f"{base}{path}", method="HEAD")
            with opener.open(req, timeout=5) as resp:
                assert resp.status == 200
                assert resp.headers.get("Cache-Control") == "no-store, max-age=0", path
                assert resp.headers.get("Pragma") == "no-cache", path
    finally:
        srv.shutdown()
        srv.server_close()

    # Static single-instance ES module graph audit: every relative JS import and index.html asset uses ?v=20261208f
    web_dir = Path(__file__).resolve().parent.parent / "web"
    idx_text = (web_dir / "index.html").read_text(encoding="utf-8")
    assert 'href="/web/styles.css?v=20261208f"' in idx_text
    assert 'href="/web/basement.css?v=20261208f"' in idx_text
    assert 'src="/web/js/main.js?v=20261208f"' in idx_text

    import_re = re.compile(r'from\s+["\'](\./[^"\']+)["\']')
    js_files = sorted((web_dir / "js").glob("*.js"))
    assert js_files
    for jf in js_files:
        text = jf.read_text(encoding="utf-8")
        for m in import_re.finditer(text):
            spec = m.group(1)
            assert spec.endswith("?v=20261208f"), f"Unversioned or mismatched import in {jf.name}: {spec}"

    # Verify UX fixes in main.js + launcher.js (smooth scroll to preflight, stale formSeq warn, disabled greenfield/resume)
    main_js = (web_dir / "js" / "main.js").read_text(encoding="utf-8")
    launcher_js = (web_dir / "js" / "launcher.js").read_text(encoding="utf-8")
    assert "scrollIntoView" in main_js
    assert "ln-preflight-section" in launcher_js and "ln-preflight-section" in main_js
    assert "体检期间参数已变更" in main_js
    assert "supports_greenfield" in launcher_js
    assert "supports_resume" in launcher_js
