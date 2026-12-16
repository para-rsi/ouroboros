"""End-to-end tests for all 10 CLI subcommands and systemd/install_housekeeper_timer.sh."""
from __future__ import annotations
import fcntl
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from conftest import make_fake_agent_script, make_kaggle_run, make_v2_launch_and_exit, wjson, wtext
from trajectory_ops.cli import main as cli_main


def _run_cli(argv: list[str], capsys) -> tuple[int, Any]:
    rc = cli_main(argv)
    out = capsys.readouterr().out.strip()
    return rc, (json.loads(out.splitlines()[-1]) if out else None)


def test_cli_capabilities_digest_and_zero_synthesizer_import(tmp_path: Path, capsys) -> None:
    rc, cap = _run_cli(["capabilities"], capsys)
    assert rc == 0 and cap["schema"] == "trajectory-ops-capabilities-v1"
    assert cap["u_local_contract_version"] == "v2"
    assert "u_local_shared_candidate_v2" in cap["capabilities"]
    assert len(cap["package_sha256"]) == 64

    # Fresh subprocess verifying importing cli + capabilities does NOT import note_synthesizer
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-B", "-c", "import sys, trajectory_ops.cli as c; c.main(['capabilities']); assert 'trajectory_ops.note_synthesizer' not in sys.modules"],
        cwd=str(repo_root), capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr

    fx = make_kaggle_run(tmp_path, "gen2-cli-dig")
    v2 = make_v2_launch_and_exit(fx)
    rc_d, dig = _run_cli(["u-local-digest", "--launch-context", str(v2["launch_path"])], capsys)
    assert rc_d == 0 and dig["ok"] is True and dig["launch_cfg_digest"] == v2["launch_context"]["launch_cfg_digest"]


def test_cli_all_remaining_subcommands_end_to_end(tmp_path: Path, monkeypatch, capsys) -> None:
    fx = make_kaggle_run(tmp_path, "gen2-cli-e2e")
    v2 = make_v2_launch_and_exit(fx)
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", make_fake_agent_script(tmp_path, "# 经验树\n\n- 端到端测试通过。\n"))

    # 1. audit-receipts
    rc_a, aud = _run_cli(["audit-receipts", "--run-id", fx["run_id"], "--state-root", str(fx["state_root"])], capsys)
    assert rc_a == 0 and aud[0]["receipts"]["authoritative_ok"] is True

    # 2. rescue (dry-run)
    rc_r, resc = _run_cli([
        "rescue", "--state-root", str(fx["state_root"]),
        "--live-lake-root", str(tmp_path / "lake"), "--research-lake-root", str(tmp_path / "rlake"),
        "--lane", "live", "--dry-run",
    ], capsys)
    assert rc_r == 0 and resc["dry_run"] is True

    # 3. u-local (v2 launch-context mode) + 4. u-local-publish
    rc_u, ures = _run_cli([
        "u-local", "--run-id", fx["run_id"], "--output-dir", str(v2["candidate_dir"]),
        "--state-root", str(fx["state_root"]), "--launch-context", str(v2["launch_path"]),
        "--exit-fact", str(v2["exit_path"]), "--gen-lock", str(v2["gen_lock"]),
        "--gen-lock-timeout-sec", "5", "--total-budget-sec", "60",
    ], capsys)
    assert rc_u == 0 and ures["status"] == "ok"

    rc_p, pres = _run_cli([
        "u-local-publish", "--candidate-dir", str(v2["candidate_dir"]),
        "--launch-context", str(v2["launch_path"]), "--exit-fact", str(v2["exit_path"]),
        "--state-root", str(fx["state_root"]), "--run-dir", str(fx["run_dir"]),
        "--handoff-dir", str(v2["meta_dir"]), "--expected-generation-id", ures["generation_id"],
    ], capsys)
    assert rc_p == 0 and pres["ok"] is True

    # 5. merge-memory (merge + --verify-tree)
    srcs_p = wjson(tmp_path / "srcs.json", [{"source_id": fx["run_id"], "u_local_dir": str(fx["run_dir"] / "u-local")}])
    mout = tmp_path / "merged"
    rc_m, mres = _run_cli([
        "merge-memory", "--sources-json", str(srcs_p), "--output-dir", str(mout),
        "--no-single-source-reuse", "--allowed-source-root", str(tmp_path),
    ], capsys)
    assert rc_m == 0 and mres["status"] == "ok"
    rc_v, vres = _run_cli(["merge-memory", "--verify-tree", str(mout / "TREE.md"), "--allowed-source-root", str(tmp_path)], capsys)
    assert rc_v == 0 and vres["ok"] is True

    # 6. housekeep (dry-run)
    rc_h, hk = _run_cli([
        "housekeep", "--lane", "live", "--state-root", str(fx["state_root"]),
        "--live-lake-root", str(tmp_path / "lake"), "--research-lake-root", str(tmp_path / "rlake"),
        "--dry-run", "--status-path", str(tmp_path / "hk_status.json"),
    ], capsys)
    assert rc_h == 0 and hk["status"] == "ok"

    # 7. post-run-hook (stdin config + lock_busy env handling)
    alerts_p = tmp_path / "alerts.jsonl"
    cfg = {
        "run_id": fx["run_id"], "attempt_id": "att-001", "unit_name": "rsi-test.service",
        "run_dir": str(fx["run_dir"]), "meta_dir": str(v2["meta_dir"]), "state_root": str(fx["state_root"]),
        "line": "kaggle", "task": "kaggle", "target_id": "kaggle:titanic", "target_name": "Titanic",
        "auto_u_local": True, "save_assets": True, "update_tree_if_uncontested": True,
        "notify_on_complete": True, "alerts_path": str(alerts_p),
        "launch_context_path": str(v2["launch_path"]), "exit_fact_path": str(v2["exit_path"]),
        "gen_lock_path": str(v2["gen_lock"]), "candidate_dir": str(v2["candidate_dir"]),
    }
    monkeypatch.setenv("SERVICE_RESULT", "success")
    monkeypatch.setenv("EXIT_CODE", "exited")
    monkeypatch.setenv("EXIT_STATUS", "0")
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(cfg)))
    rc_ph, ph = _run_cli(["post-run-hook", "--config", "-", "--gen-lock-timeout-sec", "5", "--total-budget-sec", "60"], capsys)
    assert rc_ph == 0 and ph["status"] == "completed" and alerts_p.is_file()

    # lock_busy under reuse + non-blocking env
    with v2["gen_lock"].open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            monkeypatch.setenv("RSI_POST_RUN_HOOK_REUSE_EXIT_FACT", "1")
            monkeypatch.setenv("RSI_POST_RUN_HOOK_NON_BLOCKING", "1")
            monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(cfg)))
            rc_b, pb = _run_cli(["post-run-hook", "--config", "-"], capsys)
            assert rc_b == 0 and pb["status"] == "skipped_in_progress" and pb["lock_busy"] is True
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    # 8. post-run-revoke
    rc_rev, rev = _run_cli([
        "post-run-revoke", "--u-local-dir", str(fx["run_dir"] / "u-local"),
        "--target", "all", "--reason", "operator_rollback",
    ], capsys)
    assert rc_rev == 0 and rev["ok"] is True and rev["publish_state"]["revoked"] is True


def test_systemd_install_housekeeper_timer_script(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "systemd/install_housekeeper_timer.sh"
    bad = subprocess.run(["bash", str(script), "--verify-only", "--tech-memory-mode", "llm", "--llm-model", "bad;rm"], capture_output=True, text=True)
    assert bad.returncode == 2
    dry = subprocess.run(["bash", str(script), "--dry-run", "--lane", "live", "--tech-memory-mode", "agent"], capture_output=True, text=True)
    assert dry.returncode == 0 and "OnUnitActiveSec" in dry.stdout
    udir = tmp_path / "systemd_units"
    inst = subprocess.run(["bash", str(script), "--unit-dir", str(udir), "--no-enable", "--lane", "live", "--tech-memory-mode", "agent"], capture_output=True, text=True)
    assert inst.returncode == 0 and (udir / "trajectory-housekeeper.service").is_file() and (udir / "trajectory-housekeeper.timer").is_file()
    uninst = subprocess.run(["bash", str(script), "--uninstall", "--unit-dir", str(udir), "--no-enable"], capture_output=True, text=True)
    assert uninst.returncode == 0 and not (udir / "trajectory-housekeeper.service").exists()
