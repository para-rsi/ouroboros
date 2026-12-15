"""Item #430-2: Minimal behavioral regressions for unified `trajectory_ops.cli post-run-hook`."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

import pytest

from tests._helpers import u_local_payload_dir, write_json, write_private_json
from trajectory_ops.cli import main as cli_main
from trajectory_ops.common import compute_launch_cfg_digest


def _setup_run(tmp_path: Path, *, auto_u_local: bool = True, revoked: bool = False) -> tuple[dict, Path]:
    run_id = "gen2-ntl-cli-hook-001"
    out_root, state_root = tmp_path / "runs", tmp_path / "state"
    run_dir, meta_dir, priv = out_root / run_id, out_root / f"{run_id}.meta" / "att-001", state_root / run_id
    for d in (run_dir, meta_dir, priv / "host"):
        d.mkdir(parents=True, exist_ok=True)
    write_json(priv / "RUN.json", {"run_id": run_id, "run_path": str(run_dir), "phase": "sealed", "box_stopped": True, "writer_exited_at": 1797200000.0})
    write_json(priv / "JUDGE.json", {"task": "kaggle", "kaggle": {"competition": "name-that-llm", "metric": "accuracy", "type": "csv", "direction": 1}})
    for d in (run_dir, priv / "host"):
        write_json(d / "SEAL.json", {"run_id": run_id, "sealed_at": 1797200000.0})
        write_json(d / "FINAL_CLOSEOUT.json", {"run_id": run_id, "status": "sealed"})
        write_json(d / "DELIVERY.json", {"run_id": run_id, "delivered": False})
    (run_dir / "NOTES.md").write_text("# Run Notes\n- baseline measured 0.73192\n", encoding="utf-8")
    if revoked:
        write_json(
            run_dir / "u-local" / "PUBLISH_STATE.json",
            {
                "schema": "post-run-publish-state-v1",
                "revoked": True,
                "tree_revoked": True,
                "assets_revoked": True,
                "pending_cancelled": False,
                "reason": "test_revoke",
            },
        )
        # Seed pre-existing candidate U_REPORT.json to guard against BASE-1 (revoked must NEVER report publish_pending=True!)
        write_json(meta_dir / "u-local-candidate" / "U_REPORT.json", {"schema": "u-local-v1", "status": "ok"})

    lc = {
        "schema": "u-local-launch-context-v1", "run_id": run_id, "attempt_id": "att-001", "lane": "live",
        "line": "kaggle", "task": "kaggle", "target_id": "kaggle:name-that-llm", "target_slug": "name-that-llm",
        "run_dir": str(run_dir.resolve()), "meta_dir": str(meta_dir.resolve()),
        "gen_lock_path": str((out_root / f"{run_id}.meta" / ".u-local.gen.lock").resolve()),
        "candidate_dir": str((meta_dir / "u-local-candidate").resolve()),
        "tech_memory_mode": "agent", "explicit_prior_mode": True, "prior_u_local_dirs": [], "prior_sources": [],
        "frozen_tree_path": None, "frozen_tree_sha256": None,
        "frozen_memory_manifest_path": None, "frozen_memory_manifest_sha256": None,
        "auto_u_local": auto_u_local, "save_assets": auto_u_local,
        "update_tree_if_uncontested": auto_u_local, "tree_writeback_reserved": auto_u_local,
        "launch_status": "launched",
    }
    lc["launch_cfg_digest"] = compute_launch_cfg_digest(lc)
    lc_path = meta_dir / "u_local_launch.json"
    write_private_json(lc_path, lc)
    cfg = {
        "run_id": run_id, "run_dir": str(run_dir), "meta_dir": str(meta_dir), "attempt_id": "att-001",
        "unit_name": f"rsi-{run_id}.service", "line": "kaggle", "target_id": "kaggle:name-that-llm",
        "target_slug": "name-that-llm", "target_name": "NTL", "output_root": str(out_root),
        "state_root": str(state_root), "alerts_path": str(tmp_path / "alerts.jsonl"),
        "auto_u_local": auto_u_local, "save_assets": auto_u_local,
        "update_tree_if_uncontested": auto_u_local, "tree_writeback_reserved": auto_u_local,
        "notify_on_complete": True, "launch_cfg_digest": lc["launch_cfg_digest"],
        "launch_context_path": str(lc_path), "exit_fact_path": str(meta_dir / "u_local_exit.json"),
        "gen_lock_path": lc["gen_lock_path"], "candidate_dir": lc["candidate_dir"],
    }
    return cfg, meta_dir


def test_capabilities_exposes_post_run_hook_and_package_sha256(capsys) -> None:
    assert cli_main(["capabilities"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert "u_local_post_run_hook_v1" in doc["capabilities"]
    assert isinstance(doc.get("package_sha256"), str) and len(doc["package_sha256"]) == 64


@pytest.mark.parametrize(
    "case,svc_res,ex_code,ex_stat,auto_u,revoked,exp_status,exp_summary,exp_calls",
    [
        ("completed_ok", "success", "exited", "0", True, False, "completed", "ok", 1),
        ("failed_exit", "exit-code", "exited", "1", True, False, "failed", "skipped", 0),
        ("stopped_sigterm", "signal", "killed", "15", True, False, "stopped", "skipped", 0),
        ("disabled", "success", "exited", "0", False, False, "completed", "skipped", 0),
        ("revoked", "success", "exited", "0", True, True, "completed", "blocked:publication_revoked", 0),
    ],
)
def test_post_run_hook_cli_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    svc_res: str,
    ex_code: str,
    ex_stat: str,
    auto_u: bool,
    revoked: bool,
    exp_status: str,
    exp_summary: str,
    exp_calls: int,
) -> None:
    cfg, meta_dir = _setup_run(tmp_path, auto_u_local=auto_u, revoked=revoked)
    cfg_path = tmp_path / "hook_cfg.json"
    write_private_json(cfg_path, cfg)
    cnt, stub = tmp_path / "calls.txt", tmp_path / "stub.py"
    stub.write_text(
        f"import sys\nfrom pathlib import Path\nc = Path({str(cnt)!r})\n"
        "c.write_text(str((int(c.read_text()) if c.exists() else 0) + 1))\n"
        "Path(sys.argv[1]).write_text('# 技术经验树\\n\\n- 结论：保留原 T0。\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SERVICE_RESULT", svc_res)
    monkeypatch.setenv("EXIT_CODE", ex_code)
    monkeypatch.setenv("EXIT_STATUS", ex_stat)
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, "-B", str(stub), "{last_message_path}"]))

    rc = cli_main(["post-run-hook", "--config", str(cfg_path), "--total-budget-sec", "60", "--gen-lock-timeout-sec", "50"])
    assert rc == 0
    assert (int(cnt.read_text()) if cnt.exists() else 0) == exp_calls
    rcpt = json.loads((meta_dir / "post_run_receipt.json").read_text(encoding="utf-8"))
    assert rcpt["status"] == exp_status and rcpt["summary"]["status"] == exp_summary
    if case == "revoked":
        assert rcpt["publish_pending"] is False
    assert (meta_dir / "u_local_exit.json").is_file()
    assert (meta_dir / "completion_event.json").is_file() and Path(cfg["alerts_path"]).is_file()
    if case == "completed_ok":
        pub_root = Path(cfg["run_dir"]) / "u-local"
        assert (pub_root / "CURRENT.json").is_file()
        pdir = u_local_payload_dir(pub_root)
        assert (pdir / "TREE_NEXT.md").is_file()
        assert (pdir / "DEV_BRIEF_NEXT.md").is_file()
        assert not (Path(cfg["run_dir"]) / "DEV_BRIEF_NEXT.md").exists()
