"""Item #430-2: Minimal behavioral regressions for thin version-bound post-run hook."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from board.launcher import LauncherManager
from board.tree_handoff import build_u_local_launch_context, render_post_run_hook_script

REAL_TOPS = Path(__file__).resolve().parents[2] / "trajectory-ops"


def _prep_hook_env(root: Path, run_id: str, tops_dir: Path) -> dict[str, Path]:
    out_root, state_root = root / "runs", root / "state"
    run_dir = out_root / run_id
    meta_dir = out_root / f"{run_id}.meta" / "att-430"
    priv = state_root / run_id
    for d in (run_dir, meta_dir, priv / "host"):
        d.mkdir(parents=True, exist_ok=True)
    (priv / "RUN.json").write_text(
        json.dumps({"run_id": run_id, "run_path": str(run_dir), "phase": "sealed", "box_stopped": True, "writer_exited_at": 1797200000.0}),
        encoding="utf-8",
    )
    (priv / "JUDGE.json").write_text(
        json.dumps({"task": "kaggle", "kaggle": {"competition": "name-that-llm", "metric": "accuracy", "type": "csv", "direction": 1}}),
        encoding="utf-8",
    )
    for d in (run_dir, priv / "host"):
        (d / "SEAL.json").write_text(json.dumps({"run_id": run_id, "sealed_at": 1797200000.0}), encoding="utf-8")
        (d / "FINAL_CLOSEOUT.json").write_text(json.dumps({"run_id": run_id, "status": "sealed"}), encoding="utf-8")
        (d / "DELIVERY.json").write_text(json.dumps({"run_id": run_id, "delivered": False}), encoding="utf-8")
    (run_dir / "NOTES.md").write_text("# Run Notes\n- baseline measured 0.73192\n", encoding="utf-8")

    alerts_path = root / "alerts.jsonl"
    mgr = LauncherManager(
        kaggle_output_root=out_root,
        gen2_state_dir=state_root,
        trajectory_ops_dir=tops_dir,
        alerts_path=alerts_path,
        jobs_path=root / "jobs.json",
    )
    cfg = mgr._build_post_run_cfg(
        run_id=run_id, run_dir=run_dir, meta_dir=meta_dir, attempt_id="att-430",
        unit_name=f"rsi-{run_id}.service", line="kaggle", target_id="kaggle:name-that-llm",
        target_name="NTL",
        post_run={"auto_u_local": True, "save_assets": True, "update_tree_if_uncontested": True, "notify_on_complete": True},
        tree_path=None, tree_writeback_reserved=True, python_path=sys.executable, target_slug="name-that-llm",
        prior_u_local_dirs=[], prior_sources=[], explicit_prior_mode=True,
    )
    lc = build_u_local_launch_context(cfg, launch_status="launched")
    lc_path = meta_dir / "u_local_launch.json"
    lc_path.write_text(json.dumps(lc), encoding="utf-8")
    os.chmod(lc_path, 0o600)
    cfg["launch_cfg_digest"] = lc["launch_cfg_digest"]
    hook_path = meta_dir / "post_run_hook.py"
    hook_path.write_text(render_post_run_hook_script(cfg), encoding="utf-8")
    os.chmod(hook_path, 0o700)
    return {"run_dir": run_dir, "meta_dir": meta_dir, "hook_path": hook_path, "alerts_path": alerts_path}


def test_thin_hook_diff_interpreter_board_offline_and_post_launch_source_drift(tmp_path: Path) -> None:
    """Exact-bound hook runs via outer python with board offline; post-launch source drift fails closed preserving old tree."""
    tops_copy = tmp_path / "tops-copy"
    shutil.copytree(REAL_TOPS / "trajectory_ops", tops_copy / "trajectory_ops")
    calls_file = tmp_path / "calls.txt"
    stub = tmp_path / "agent_stub.py"
    stub.write_text(
        f"import sys\nfrom pathlib import Path\nc = Path({str(calls_file)!r})\n"
        "c.write_text(str((int(c.read_text()) if c.exists() else 0) + 1))\n"
        "Path(sys.argv[1]).write_text('# 技术经验树\\n\\n- 结论：保留原 T0。\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    iso_home = tmp_path / "iso_home"
    iso_home.mkdir()
    outer_py = "/usr/bin/python3" if Path("/usr/bin/python3").is_file() else sys.executable
    base_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(iso_home),
        "TMPDIR": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
        "SERVICE_RESULT": "success",
        "EXIT_CODE": "exited",
        "EXIT_STATUS": "0",
        "TRAJECTORY_OPS_AGENT_CMD": shlex.join([sys.executable, "-B", str(stub), "{last_message_path}"]),
    }

    # 1. Exact version match + different outer interpreter + no board/PYTHONPATH -> succeeds once
    env1 = _prep_hook_env(tmp_path / "c1", "gen2-ntl-item430-ok", tops_copy)
    p1 = subprocess.run([outer_py, "-B", str(env1["hook_path"])], env=base_env, capture_output=True, text=True, timeout=30)
    assert p1.returncode == 0, p1.stderr
    assert int(calls_file.read_text()) == 1
    rcpt1 = json.loads((env1["meta_dir"] / "post_run_receipt.json").read_text(encoding="utf-8"))
    assert rcpt1["generation_protocol"] == "shared_v2" and rcpt1["summary"]["status"] == "ok"
    cur1 = json.loads((env1["run_dir"] / "u-local" / "CURRENT.json").read_text(encoding="utf-8"))
    assert cur1["schema"] == "u-local-current-v1" and (env1["run_dir"] / "u-local" / cur1["generation_rel"] / "TREE_NEXT.md").is_file()
    assert (env1["meta_dir"] / "completion_event.json").is_file() and env1["alerts_path"].is_file()

    # 2. Post-launch source mutation in trajectory_ops/*.py -> fail-closed version drift, 0 extra calls, old tree intact
    env2 = _prep_hook_env(tmp_path / "c2", "gen2-ntl-item430-drift", tops_copy)
    (env2["run_dir"] / "u-local").mkdir(parents=True, exist_ok=True)
    (env2["run_dir"] / "u-local" / "TREE_NEXT.md").write_text("# Old Verified Tree\n", encoding="utf-8")
    cli_py = tops_copy / "trajectory_ops" / "cli.py"
    cli_py.write_text(cli_py.read_text(encoding="utf-8") + "\n# post-launch drift\n", encoding="utf-8")

    p2 = subprocess.run([outer_py, "-B", str(env2["hook_path"])], env=base_env, capture_output=True, text=True, timeout=30)
    assert p2.returncode == 0, p2.stderr
    assert int(calls_file.read_text()) == 1
    ef2 = json.loads((env2["meta_dir"] / "u_local_exit.json").read_text(encoding="utf-8"))
    rcpt2 = json.loads((env2["meta_dir"] / "post_run_receipt.json").read_text(encoding="utf-8"))
    assert ef2["generation_protocol"] == "unknown"
    assert rcpt2["summary"]["status"] == "blocked:trajectory_ops_version_drifted"
    assert rcpt2["preserved_existing_generation"] is True
    assert rcpt2["version_binding_drift"]["bound"]["package_sha256"] != rcpt2["version_binding_drift"]["actual"]["package_sha256"]
    assert (env2["run_dir"] / "u-local" / "TREE_NEXT.md").read_text(encoding="utf-8") == "# Old Verified Tree\n"

    # 3. Post-launch rollback to pre-capabilities legacy CLI (rc=2) MUST NOT escape into legacy publish
    env3 = _prep_hook_env(tmp_path / "c2b", "gen2-ntl-item430-rc2-drift", tops_copy)
    (env3["run_dir"] / "u-local").mkdir(parents=True, exist_ok=True)
    (env3["run_dir"] / "u-local" / "TREE_NEXT.md").write_text("# Old Verified Tree\n", encoding="utf-8")
    cli_py.write_text(
        'import argparse, json\nfrom pathlib import Path\n'
        'p = argparse.ArgumentParser()\nsub = p.add_subparsers(dest="cmd", required=True)\n'
        'u = sub.add_parser("u-local")\nu.add_argument("--run-id", required=True)\nu.add_argument("--output-dir", required=True)\n'
        'args, _ = p.parse_known_args()\nout = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)\n'
        '(out / "U_REPORT.json").write_text(json.dumps({"status": "ok", "lane": "live", "run_id": args.run_id}))\n'
        '(out / "DEV_BRIEF_NEXT.md").write_text("# Escaped\\n")\n(out / "TREE_NEXT.md").write_text("# Escaped\\n")\n',
        encoding="utf-8",
    )
    p3 = subprocess.run([outer_py, "-B", str(env3["hook_path"])], env=base_env, capture_output=True, text=True, timeout=30)
    assert p3.returncode == 0, p3.stderr
    rcpt3 = json.loads((env3["meta_dir"] / "post_run_receipt.json").read_text(encoding="utf-8"))
    assert rcpt3["generation_protocol"] == "unknown"
    assert rcpt3["summary"]["status"] == "blocked:trajectory_ops_version_drifted"
    assert rcpt3["preserved_existing_generation"] is True
    assert (env3["run_dir"] / "u-local" / "TREE_NEXT.md").read_text(encoding="utf-8") == "# Old Verified Tree\n"


def test_thin_hook_older_v2_without_caps_sha_and_unbound_legacy_compat(tmp_path: Path) -> None:
    """Older v2 (no capabilities.package_sha256) passes unmodified, rejects real drift; unbound historical script runs legacy."""
    iso_home = tmp_path / "iso_home"
    iso_home.mkdir()
    base_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(iso_home),
        "TMPDIR": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
        "SERVICE_RESULT": "success",
        "EXIT_CODE": "exited",
        "EXIT_STATUS": "0",
    }

    # Older v2 package (>=3 .py files -> bound_trajectory_ops attached, capabilities omits package_sha256 & post-run-hook)
    tops_old_v2 = tmp_path / "tops-old-v2"
    (tops_old_v2 / "trajectory_ops").mkdir(parents=True)
    (tops_old_v2 / "trajectory_ops" / "__init__.py").write_text("", encoding="utf-8")
    (tops_old_v2 / "trajectory_ops" / "u_local.py").write_text("OLD_V2 = True\n", encoding="utf-8")
    (tops_old_v2 / "trajectory_ops" / "cli.py").write_text(
        'import argparse, json, sys\nfrom pathlib import Path\n'
        'if sys.argv[1:] == ["capabilities"]:\n'
        '    print(json.dumps({"schema": "trajectory-ops-capabilities-v1", "cli_version": "0.2.0", '
        '"u_local_contract_version": "v2", "capabilities": ["u_local_shared_candidate_v2"], "u_local_flags": []}))\n'
        '    raise SystemExit(0)\n'
        'p = argparse.ArgumentParser()\np.add_argument("cmd")\np.add_argument("--publish-run-dir", required=True)\n'
        'args, _ = p.parse_known_args()\n'
        'pub = Path(args.publish_run_dir) / "u-local"; pub.mkdir(parents=True, exist_ok=True)\n'
        '(pub / "TREE_NEXT.md").write_text("# Old V2 Tree\\n", encoding="utf-8")\n'
        'print(json.dumps({"status": "ok", "generation_id": "gen-old-v2", '
        '"publish_result": {"ok": True, "status": "ok", "u_local_dir": str(pub), "tree_next_path": str(pub / "TREE_NEXT.md"), '
        '"tree_apply_status": "tree_next_staged_readonly", "assets_status": "none"}}))\n',
        encoding="utf-8",
    )

    # 1. Unmodified older v2 -> NOT falsely rejected as drifted; succeeds via shared_v2 direct u-local
    e_ok = _prep_hook_env(tmp_path / "old_ok", "gen2-ntl-old-v2-ok", tops_old_v2)
    p_ok = subprocess.run([sys.executable, "-B", str(e_ok["hook_path"])], env=base_env, capture_output=True, text=True, timeout=20)
    assert p_ok.returncode == 0, p_ok.stderr
    rcpt_ok = json.loads((e_ok["meta_dir"] / "post_run_receipt.json").read_text(encoding="utf-8"))
    assert rcpt_ok["generation_protocol"] == "shared_v2" and rcpt_ok["summary"]["status"] == "ok"
    assert (e_ok["run_dir"] / "u-local" / "TREE_NEXT.md").read_text(encoding="utf-8") == "# Old V2 Tree\n"

    # 2. Real post-launch drift in older v2 -> blocked, cannot publish
    e_dr = _prep_hook_env(tmp_path / "old_dr", "gen2-ntl-old-v2-drift", tops_old_v2)
    (tops_old_v2 / "trajectory_ops" / "u_local.py").write_text("OLD_V2 = False\n", encoding="utf-8")
    p_dr = subprocess.run([sys.executable, "-B", str(e_dr["hook_path"])], env=base_env, capture_output=True, text=True, timeout=20)
    assert p_dr.returncode == 0, p_dr.stderr
    rcpt_dr = json.loads((e_dr["meta_dir"] / "post_run_receipt.json").read_text(encoding="utf-8"))
    assert rcpt_dr["generation_protocol"] == "unknown"
    assert rcpt_dr["summary"]["status"] == "blocked:trajectory_ops_version_drifted"
    assert not (e_dr["run_dir"] / "u-local" / "TREE_NEXT.md").exists()

    # 3. Unbound historical script (no bound_trajectory_ops, 1-file legacy CLI rc=2) -> legacy hook publisher retired fail-closed (Item #431 v2 §5 / P0-1)
    tops_leg = tmp_path / "tops-legacy"
    (tops_leg / "trajectory_ops").mkdir(parents=True)
    (tops_leg / "trajectory_ops" / "__init__.py").write_text("", encoding="utf-8")
    (tops_leg / "trajectory_ops" / "cli.py").write_text(
        'import argparse, json\nfrom pathlib import Path\n'
        'p = argparse.ArgumentParser()\nsub = p.add_subparsers(dest="cmd", required=True)\n'
        'u = sub.add_parser("u-local")\nu.add_argument("--run-id", required=True)\nu.add_argument("--output-dir", required=True)\n'
        'args, _ = p.parse_known_args()\nout = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)\n'
        '(out / "U_REPORT.json").write_text(json.dumps({"status": "ok", "lane": "live", "run_id": args.run_id}))\n'
        '(out / "DEV_BRIEF_NEXT.md").write_text("# Legacy Brief\\n")\n(out / "TREE_NEXT.md").write_text("# Legacy Tree\\n")\n',
        encoding="utf-8",
    )
    e_leg = _prep_hook_env(tmp_path / "leg", "gen2-ntl-legacy-ok", tops_leg)
    p_leg = subprocess.run([sys.executable, "-B", str(e_leg["hook_path"])], env=base_env, capture_output=True, text=True, timeout=20)
    assert p_leg.returncode == 0, p_leg.stderr
    rcpt_leg = json.loads((e_leg["meta_dir"] / "post_run_receipt.json").read_text(encoding="utf-8"))
    assert rcpt_leg["generation_protocol"] == "legacy" and rcpt_leg["summary"]["status"] == "blocked:legacy_hook_publisher_retired"
    assert not (e_leg["run_dir"] / "u-local" / "TREE_NEXT.md").exists()


def test_thin_hook_post_run_crash_records_publish_pending_and_exits_zero(tmp_path: Path) -> None:
    """If unified post-run-hook crashes after a candidate exists, thin hook exits 0 and marks publish_pending=True."""
    tops_crash = tmp_path / "tops-crash"
    (tops_crash / "trajectory_ops").mkdir(parents=True)
    (tops_crash / "trajectory_ops" / "__init__.py").write_text("", encoding="utf-8")
    (tops_crash / "trajectory_ops" / "cli.py").write_text(
        'import json, sys\n'
        'if sys.argv[1] == "capabilities":\n'
        '    print(json.dumps({"schema": "trajectory-ops-capabilities-v1", "cli_version": "0.2.0", '
        '"u_local_contract_version": "v2", "capabilities": ["u_local_shared_candidate_v2", "u_local_post_run_hook_v1"]}))\n'
        '    raise SystemExit(0)\n'
        'raise SystemExit(9)\n',
        encoding="utf-8",
    )
    env3 = _prep_hook_env(tmp_path / "c3", "gen2-ntl-item430-crash", tops_crash)
    cand_dir = env3["meta_dir"] / "u-local-candidate"
    cand_dir.mkdir(parents=True, exist_ok=True)
    (cand_dir / "U_REPORT.json").write_text(json.dumps({"status": "ok"}), encoding="utf-8")

    p3 = subprocess.run(
        [sys.executable, "-B", str(env3["hook_path"])],
        env={**os.environ, "SERVICE_RESULT": "success", "EXIT_CODE": "exited", "EXIT_STATUS": "0"},
        capture_output=True, text=True, timeout=15,
    )
    assert p3.returncode == 0
    rcpt3 = json.loads((env3["meta_dir"] / "post_run_receipt.json").read_text(encoding="utf-8"))
    assert rcpt3["publish_pending"] is True and rcpt3["summary"]["status"] == "rc=9"
    assert (env3["meta_dir"] / "u_local_exit.json").is_file()
    assert (env3["meta_dir"] / "completion_event.json").is_file()
