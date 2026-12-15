"""Darvin v0.1.2 toolbox, Word champion/gateway/search roles, Scheme A u-local hook, write-ban, and cache/ESM guard tests."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

from board.cache import BoardStateStore
from board.launcher import LauncherManager, _compute_gen2_artifact_hash
from tests.helpers import make_isolated_board_config, running_board_server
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
    cli_darvin_repo = tmp_path / "cli-darvin-repo"
    cli_ppt = cli_darvin_repo / "ppt322"
    (cli_ppt / "memory").mkdir(parents=True)
    (cli_ppt / "memory" / "INDEX.md").write_text("# PPT Tree\n", encoding="utf-8")
    (cli_ppt / "gen2_thin.lock.json").write_text(json.dumps({"version": "0.1.7"}), encoding="utf-8")
    (cli_ppt / "darvin_service_runner.py").write_text(
        'import json, sys\n'
        'if "--preflight-only" in sys.argv:\n'
        '    print(json.dumps({"ok": True, "schema_version": "gen2-profile/v1", "line": "darvin", '
        '"purity_tag": "warm_carryover", "mounted_readonly_files": []}))\n',
        encoding="utf-8",
    )
    cli_py = cli_ppt / ".venv" / "bin" / "python"
    cli_py.parent.mkdir(parents=True)
    cli_py.write_text(f"#!/bin/sh\nexec {sys.executable} \"$@\"\n", encoding="utf-8")
    cli_py.chmod(0o755)
    (cli_darvin_repo / "boards").mkdir(parents=True)
    import yaml
    cli_manifest = yaml.safe_load((tmp_path / "darvin-rsi" / "boards" / "launcher_targets.yaml").read_text(encoding="utf-8"))
    ppt_entry = dict(next(t for t in cli_manifest["targets"] if t["id"] == "darvin:ppt322"))
    ppt_entry["workdir"] = str(cli_ppt)
    ppt_entry["python_venv"] = str(cli_py)
    (cli_darvin_repo / "boards" / "launcher_targets.yaml").write_text(
        yaml.safe_dump({"schema_version": "darvin-launcher-targets/v1", "targets": [ppt_entry]}, sort_keys=False),
        encoding="utf-8",
    )
    env_cli = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parent.parent),
        "RSI_BOARD_DARVIN_REPO": str(cli_darvin_repo),
        "RSI_BOARD_GEN2_STATE_DIR": str(tmp_path / "gen2-host"),
        "RSI_BOARD_KAGGLE_POOL_PATH": str(fx["pool_path"]),
        "RSI_BOARD_PHANTHY_API_KEY_PATH": str(fx["phanthy_api_key_file"]),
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
        """import argparse, hashlib, json, os, sys
from pathlib import Path

if sys.argv[1:] == ["capabilities"]:
    print(json.dumps({"schema": "trajectory-ops-capabilities-v1", "cli_version": "0.3.0",
                      "u_local_contract_version": "v2", "capabilities": ["u_local_shared_candidate_v2"], "u_local_flags": []}))
    raise SystemExit(0)

p = argparse.ArgumentParser()
sub = p.add_subparsers(dest="cmd")
u = sub.add_parser("u-local")
u.add_argument("--run-id", required=True)
u.add_argument("--output-dir", required=True)
u.add_argument("--state-root", required=True)
u.add_argument("--lane", default="live")
u.add_argument("--tech-memory-mode", default="deterministic")
u.add_argument("--publish-run-dir", required=True)
u.add_argument("--publish-handoff-dir", required=True)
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

pub = Path(args.publish_run_dir) / "u-local"
gen_id = "att-w2-" + hashlib.sha256(str(args.prior_u_local_dir).encode()).hexdigest()[:16]
gen_dir = pub / "generations" / gen_id
gen_dir.mkdir(parents=True, exist_ok=True)
(gen_dir / "DEV_BRIEF_NEXT.md").write_text(f"# Scheme A Brief for {args.run_id}\\nprior={args.prior_u_local_dir}\\n", encoding="utf-8")
tree_b = b"# Scheme A Tree Next\\n"
(gen_dir / "TREE_NEXT.md").write_bytes(tree_b)
(gen_dir / "U_REPORT.json").write_text(
    json.dumps({
        "run_id": args.run_id,
        "lane": args.lane,
        "status": "ok",
        "prior_u_local_dir": args.prior_u_local_dir,
        "allowed_prior_root": args.allowed_prior_root,
    }),
    encoding="utf-8",
)
(gen_dir / "PUBLISH_META.json").write_text(json.dumps({"run_id": args.run_id, "line": "darvin", "publish_authorized": True}), encoding="utf-8")
(pub / "CURRENT.json").write_text(json.dumps({"schema": "u-local-current-v1", "generation_id": gen_id, "generation_rel": f"generations/{gen_id}"}), encoding="utf-8")
(Path(args.publish_handoff_dir) / "tree_next_handoff.json").write_text(
    json.dumps({"run_id": args.run_id, "tree_next_path": str(gen_dir / "TREE_NEXT.md"), "tree_next_sha256": hashlib.sha256(tree_b).hexdigest()}),
    encoding="utf-8",
)
print(json.dumps({"status": "ok", "generation_id": gen_id,
                  "publish_result": {"ok": True, "status": "ok", "u_local_dir": str(pub),
                                     "dev_brief_next_path": str(gen_dir / "DEV_BRIEF_NEXT.md"),
                                     "tree_next_path": str(gen_dir / "TREE_NEXT.md")}}))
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

    mgr.trajectory_ops_dir = fake_tops
    from board.tree_handoff import build_u_local_launch_context
    cfg_w2 = mgr._build_post_run_cfg(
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
    lc_w2 = build_u_local_launch_context(cfg_w2, launch_status="launched")
    (meta_dir / "u_local_launch.json").write_text(json.dumps(lc_w2), encoding="utf-8")
    hook_src = mgr._build_post_run_hook_script(
        launch_cfg_digest=lc_w2["launch_cfg_digest"],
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

    def _cur_gen():
        c = json.loads((run_dir / "u-local" / "CURRENT.json").read_text(encoding="utf-8"))
        return run_dir / "u-local" / c["generation_rel"]

    pub_brief = _cur_gen() / "DEV_BRIEF_NEXT.md"
    assert pub_brief.is_file()
    assert "prior=None" in pub_brief.read_text(encoding="utf-8")
    assert not (run_dir / "DEV_BRIEF_NEXT.md").exists()  # Zero root brief double-write!
    # Legacy TREE.md must NOT be double-written; handoff metadata recorded instead
    assert tree_file.read_text(encoding="utf-8") == orig_tree
    receipt = json.loads((meta_dir / "tree_next_handoff.json").read_text())
    assert receipt["tree_next_sha256"] == hashlib.sha256((_cur_gen() / "TREE_NEXT.md").read_bytes()).hexdigest()

    selected = prior_run / "u-local/TREE_NEXT.md"
    selected.write_text("# Prior")
    hook_file.write_text(hook_src.replace(str(tree_file), str(selected)))
    subprocess.run([sys.executable, "-B", str(hook_file)], env=env_ok, check=True)
    pub_brief2 = _cur_gen() / "DEV_BRIEF_NEXT.md"
    assert f"prior={selected.parent.resolve()}" in pub_brief2.read_text()
    assert selected.read_text() == "# Prior"

    # Item #426/431: On failure, MUST preserve existing verified generation intact!
    before_cur = (run_dir / "u-local" / "CURRENT.json").read_text(encoding="utf-8")
    env_fail_u = {**env_ok, "MOCK_ULOCAL_FAIL": "1"}
    res_fu = subprocess.run([sys.executable, "-B", str(hook_file)], env=env_fail_u, capture_output=True, text=True, check=False)
    assert res_fu.returncode == 0
    ev_fu = json.loads((meta_dir / "completion_event.json").read_text(encoding="utf-8"))
    assert ev_fu["u_local"]["status"].startswith("rc=")
    assert (run_dir / "u-local" / "CURRENT.json").read_text(encoding="utf-8") == before_cur


def test_wave2_no_store_cache_headers(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    web_dir = Path(__file__).resolve().parent.parent / "web"
    idx_text = (web_dir / "index.html").read_text(encoding="utf-8")
    main_m = re.search(r'src="/web/js/main\.js\?v=([^"]+)"', idx_text)
    assert main_m is not None and main_m.group(1), "index.html must load main.js with non-empty ?v= token"
    ver = main_m.group(1)
    assert f'href="/web/styles.css?v={ver}"' in idx_text
    assert f'href="/web/basement.css?v={ver}"' in idx_text

    cfg = make_isolated_board_config(
        tmp_path,
        roots=[str(tmp_path)],
        gen2_roots=[str(tmp_path / "disk4")],
        gen2_state_dir=tmp_path / "gen2-host",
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
    with running_board_server(store, cfg.web_dir) as (_srv, base, opener):
        for path in ("/web/index.html", f"/web/js/launcher.js?v={ver}", f"/web/styles.css?v={ver}", f"/web/basement.css?v={ver}"):
            req = urllib.request.Request(f"{base}{path}", method="HEAD")
            with opener.open(req, timeout=5) as resp:
                assert resp.status == 200
                assert resp.headers.get("Cache-Control") == "no-store, max-age=0", path
                assert resp.headers.get("Pragma") == "no-cache", path


def test_wave2_single_instance_esm_module_graph() -> None:
    """Every relative JS import must carry a non-empty ?v= token with a single consistent URL per target module."""
    web_dir = Path(__file__).resolve().parent.parent / "web"
    import_re = re.compile(r'from\s+["\'](\./[^"\']+)["\']')
    js_files = sorted((web_dir / "js").glob("*.js"))
    assert js_files
    specs_by_module: dict[str, set[str]] = {}
    for jf in js_files:
        text = jf.read_text(encoding="utf-8")
        for m in import_re.finditer(text):
            spec = m.group(1)
            mod_path, sep, query = spec.partition("?v=")
            assert sep == "?v=" and query, f"Unversioned relative ESM import in {jf.name}: {spec}"
            specs_by_module.setdefault(mod_path, set()).add(spec)
    dupes = {mod: sorted(specs) for mod, specs in specs_by_module.items() if len(specs) > 1}
    assert not dupes, f"Dual-instance ESM imports with conflicting ?v= tokens: {dupes}"


def test_enveda_write_ban_greenfield_no_hot_fallback_and_empty_online_tools(tmp_path: Path, monkeypatch) -> None:
    fx = _build_fixture_env(tmp_path, online_tools=("web_search",))
    mgr: LauncherManager = fx["mgr"]

    # 1. Contract write-ban fail-closed: enable_platform=True -> 400
    env_dir = tmp_path / "gen2-tasks" / "enveda-r2"
    env_dir.mkdir(parents=True)
    (env_dir / "kaggle_contract.json").write_text(
        json.dumps({
            "competition": "enveda-CASMI26-molecule-id-mass-spectra", "type": "type_c", "metric": "mrr25",
            "model": "gpt-6.2-astra", "auth_mode": "subscription", "pi_api": "openai-responses",
            "online_tools": ["web_search"], "seal_buffer_sec": 1800, "submission_deadline": "2027-01-14T23:59:00Z",
            "t0_dev_score": 0.588267, "platform_submissions_disabled": True, "online_submit_allowed": False,
            "platform_submissions_disabled_reason": "enveda-r2 offline only",
            "account_policy": {"accounts": {"lilac1996": "test"}, "selected_account": "lilac1996"},
            "gpu": {"min_free_gib": 60, "gpu_count": 1},
            "model_budget": {"subagent_model": "phanrouter-PR-O-6.2-sol", "subagent_max_cost_usd": "500"},
        }),
        encoding="utf-8",
    )
    (env_dir / "platform_config.json").write_text(json.dumps({"allowed_accounts": ["lilac1996"]}), encoding="utf-8")
    (env_dir / "rules.md").write_text("# Enveda\nPlatform Submission Disabled\n", encoding="utf-8")

    cat = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    env_t = next(t for t in cat["targets"] if t["id"] == "kaggle:enveda-CASMI26-molecule-id-mass-spectra")
    assert env_t["defaults"]["enable_platform"] is False and env_t["capabilities"]["platform_submissions_disabled"] is True
    pf_ok, err_ok, code_ok = mgr.preflight({"line": "kaggle", "target_id": env_t["id"]}, machines=fx["machines"], cockpit_available=True)
    assert code_ok == 200 and err_ok is None and pf_ok is not None and pf_ok["launch_profile_preview"]["submission"]["enabled"] is False
    pf_bad, err_bad, code_bad = mgr.preflight({"line": "kaggle", "target_id": env_t["id"], "overrides": {"enable_platform": True}}, machines=fx["machines"], cockpit_available=True)
    assert pf_bad is None and code_bad == 400 and "platform_submissions_disabled_by_contract" in str(err_bad)

    # 2. Unknown retired Darvin targets rejected with 400
    for slug in ("obstacle270", "action314", "vop294", "face255", "asr277"):
        res, err, code = mgr.preflight({"line": "darvin", "target_id": f"darvin:{slug}"})
        assert res is None and code == 400 and err == "unknown_target_id"

    # 3. Missing clean greenfield seed fails closed (never falls back to hot T0)
    monkeypatch.setattr(mgr, "_ensure_kaggle_clean_seed", lambda *_a, **_k: None)
    pf_gf, _, code_gf = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"start_mode": "greenfield"}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code_gf == 200 and pf_gf is not None and pf_gf["can_start"] is False
    assert any(c["id"] == "missing_clean_greenfield_seed" and c["status"] == "fail" for c in pf_gf["checks"])

    # 4. Empty online_tools defaults l1_search_enabled=False
    fx_empty = _build_fixture_env(tmp_path / "empty_tools", online_tools=())
    pf_e, err_e, code_e = fx_empty["mgr"].preflight({"line": "kaggle", "target_id": "kaggle:name-that-llm"}, machines=fx_empty["machines"], cockpit_available=True)
    assert code_e == 200 and err_e is None and pf_e is not None
    assert pf_e["launch_profile_preview"]["network_research"]["l1_search"]["enabled"] is False


def test_ppt_subagent_gateway_roles_dr_lock_and_word_champion_sealed_requirements(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path, online_tools=("web_search",))
    mgr: LauncherManager = fx["mgr"]
    secrets_dir = tmp_path / "rsi-secrets"
    (secrets_dir / "gw-only.env").write_text("RSI_MODEL_BASE_URL=http://127.0.0.1:4000\nRSI_MODEL_API_KEY=SK_GW_ONLY\n", encoding="utf-8")
    (secrets_dir / "search-only.env").write_text("TAVILY_API_KEY=TVLY_SEARCH_ONLY\n", encoding="utf-8")

    # 1. Independent subagent_gateway_profile & role mismatch fail-closed
    pf_ppt, err_ppt, code_ppt = mgr.preflight(
        {"line": "darvin", "target_id": "darvin:ppt322", "overrides": {"gateway_profile": "gw-only", "subagent_gateway_profile": "rsi-lab-kaggle-provider", "search_profile": "search-only"}},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code_ppt == 200 and err_ppt is None and pf_ppt is not None
    assert pf_ppt["launch_profile_preview"]["model_routing"]["subagent_gateway_env"] == str((secrets_dir / "rsi-lab-kaggle-provider.env").resolve())
    assert pf_ppt["launch_profile_preview"]["target"]["expected_image_id"] == "sha256:office0002"

    pf_bad_s, _, _ = mgr.preflight({"line": "darvin", "target_id": "darvin:ppt322", "overrides": {"gateway_profile": "gw-only", "search_profile": "gw-only"}}, machines=fx["machines"], cockpit_available=True)
    assert pf_bad_s is not None and pf_bad_s["can_start"] is False and any(c["id"] == "search_profile_capability" and c["status"] == "fail" for c in pf_bad_s["checks"])

    pf_bad_sub, _, _ = mgr.preflight({"line": "darvin", "target_id": "darvin:ppt322", "overrides": {"gateway_profile": "gw-only", "subagent_gateway_profile": "search-only"}}, machines=fx["machines"], cockpit_available=True)
    assert pf_bad_sub is not None and pf_bad_sub["can_start"] is False and any(c["id"] == "subagent_gateway_profile_capability" and c["status"] == "fail" for c in pf_bad_sub["checks"])

    # 2. Unsupported DR provider rejected; alt_worker_enabled=False hides alt_worker sub-params
    for bad_prov in ("both", "instant"):
        pf_dr, err_dr, code_dr = mgr.preflight({"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"dr_default_provider": bad_prov}}, machines=fx["machines"], cockpit_available=True)
        assert pf_dr is None and code_dr == 400 and err_dr is not None

    pf_off, err_off, code_off = mgr.preflight({"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"alt_worker_enabled": False}}, machines=fx["machines"], cockpit_available=True)
    assert code_off == 200 and err_off is None and pf_off is not None
    resolved_off = {p["key"] for p in pf_off["resolved_params"]}
    assert "alt_worker_model" not in resolved_off and "alt_worker_max_calls" not in resolved_off

    # 3. Word champion requires BOTH sealed RUN.json AND Host receipt (public-only or unsealed ignored)
    r3_run_id = "darvin-word-delivery-gen2-v011-20261207-r3"
    cid = "e-11112222333344445555666677778888"
    champ_dir = tmp_path / "gen2-host" / r3_run_id / "host" / "promoted" / cid
    (champ_dir / "service").mkdir(parents=True)
    for rel, txt in (("DARVIN_DELIVERY.json", json.dumps({"id": cid})), ("VALUES.yaml", "v: 1\n"), ("service/Dockerfile", "FROM scratch\n"), ("service/main.py", "pass\n")):
        (champ_dir / rel).write_text(txt, encoding="utf-8")
    real_sha = _compute_gen2_artifact_hash(champ_dir)
    assert real_sha
    rec = {"refs": [cid], "seats": {cid: {"sha256": real_sha}}, "artifact_sha256s": {cid: real_sha}, "dev_score": 0.776786}
    pub_dir = tmp_path / "disk4" / "darvin-rsi" / r3_run_id
    pub_dir.mkdir(parents=True)
    (pub_dir / "FINAL_SELECTION_RECEIPT.json").write_text(json.dumps(rec), encoding="utf-8")
    assert next(t for t in mgr.get_catalog()["targets"] if t["id"] == "darvin:word_delivery")["defaults"]["startpoint_id"] == "word-default"

    state_dir = tmp_path / "gen2-host" / r3_run_id
    (state_dir / "RUN.json").write_text(json.dumps({"run_id": r3_run_id, "phase": "research", "writer_exited_at": None}), encoding="utf-8")
    (state_dir / "host" / "FINAL_SELECTION_RECEIPT.json").write_text(json.dumps(rec), encoding="utf-8")
    assert next(t for t in mgr.get_catalog()["targets"] if t["id"] == "darvin:word_delivery")["defaults"]["startpoint_id"] == "word-default"

    (state_dir / "RUN.json").write_text(json.dumps({"run_id": r3_run_id, "phase": "sealed", "writer_exited_at": 1796652210.0}), encoding="utf-8")
    assert next(t for t in mgr.get_catalog()["targets"] if t["id"] == "darvin:word_delivery")["defaults"]["startpoint_id"] == f"word-champ:{r3_run_id}:{cid[:14]}"


def test_brief_whitelist_rejects_work_drafts_cross_comp_and_missing_run_json_hook_fails(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path, online_tools=("web_search",))
    mgr: LauncherManager = fx["mgr"]
    k_out = tmp_path / "disk4" / "rsi-competition-20261126"

    (k_out / "gen2-ntl-draft-20261208" / "work").mkdir(parents=True)
    (k_out / "gen2-ntl-draft-20261208" / "work" / "DEV_BRIEF_NEXT.md").write_text("# Draft\n", encoding="utf-8")
    q_dir = k_out / "gen2-quantum-r16b-20261208" / "u-local"
    q_dir.mkdir(parents=True)
    (q_dir / "DEV_BRIEF_NEXT.md").write_text("# Quantum brief mentioning name-that-llm\n", encoding="utf-8")
    (q_dir / "PUBLISH_META.json").write_text(json.dumps({"run_id": "gen2-quantum-r16b-20261208", "competition": "google-verifiable-quantum-circuit-compilation"}), encoding="utf-8")
    ok_dir = k_out / "gen2-ntl-r7-20261208" / "u-local"
    ok_dir.mkdir(parents=True)
    (ok_dir / "DEV_BRIEF_NEXT.md").write_text("# Valid NTL brief\n", encoding="utf-8")
    (ok_dir / "PUBLISH_META.json").write_text(json.dumps({"run_id": "gen2-ntl-r7-20261208", "competition": "name-that-llm"}), encoding="utf-8")

    labels = [b["source_label"] for b in mgr._discover_readonly_briefs("name-that-llm", line="kaggle")]
    assert "gen2-ntl-r7-20261208/u-local/DEV_BRIEF_NEXT.md" in labels
    assert not any("work/" in lb or "quantum" in lb for lb in labels)

    # Post-run hook with missing RUN.json must classify as failed (attempted=False)
    run_dir = k_out / "gen2-ntl-hooktest-missing"
    meta_dir = k_out / "gen2-ntl-hooktest-missing.meta" / "att-1"
    run_dir.mkdir(parents=True)
    meta_dir.mkdir(parents=True)
    hook_py = meta_dir / "post_run_hook.py"
    hook_py.write_text(
        mgr._build_post_run_hook_script(
            run_id="gen2-ntl-hooktest-missing", run_dir=run_dir, meta_dir=meta_dir, attempt_id="att-1",
            unit_name="rsi-launch-test.service", line="kaggle", target_id="kaggle:name-that-llm",
            target_slug="name-that-llm", target_name="name-that-llm", python_path=sys.executable,
            tree_path=None, tree_writeback_reserved=False,
            post_run={"auto_u_local": True, "update_tree_if_uncontested": False, "notify_on_complete": True},
        ),
        encoding="utf-8",
    )
    res = subprocess.run([sys.executable, str(hook_py)], env={**os.environ, "SERVICE_RESULT": "success", "EXIT_CODE": "exited", "EXIT_STATUS": "0"}, capture_output=True, text=True, check=False)
    assert res.returncode == 0
    rec = json.loads((meta_dir / "completion_event.json").read_text(encoding="utf-8"))
    assert rec["status"] == "failed" and rec["u_local"]["attempted"] is False
