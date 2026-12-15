"""Comprehensive Item #426 v2 U-Local test suite (Sections 2 & 4).

Covers:
1. CLI capabilities, u-local-digest, old CLI non-v2 boundary, zero note_synthesizer import in v2/agent.
2. Process-level concurrency (3 orderings: hook-first, housekeeper-first, simultaneous race) + single model call
   guarantee + either-side interruption recovery via u-local-publish / next tick.
3. Launch authorization (pending_start/start_unknown/failed/ambiguous/exit-fact/non-writable), legacy hook
   quiescence (post_run_receipt, 360s window, active cmdline, stale staging preserved without permanent block),
   explicit empty prior history (no auto-backfill), and already_complete historical skip.
4. Three-group certification: same-path replacement, ordered source reordering, timestamp invariance,
   per-byte artifact/bundle tamper rejection, legitimate empty CERTS.jsonl, and cross-lane isolation.
5. Revocations (all/tree/assets/pending, before/after adoption, LATEST.json sync without copying raw reason,
   corrupt PUBLISH_STATE, destination ledger preservation, run_dir mode preservation, save_assets None/False).
6. Late external receipt: normal score backfill (0-model settlement resplice + body timestamp note),
   conclusion flip (0-model host settlement only, historical pre-flip tree archived, stale_needs_refinement,
   Step 3b ruler_alert preserved), and active mount protection on BOTH lake AND run_dir sides.
7. Host settlement splicing (title+body only), tampered settlement rejection, single sanitized repair with
   zero raw leak, non-retryable G2/timeout/empty/unavailable, shared monotonic deadline & lock wait budget,
   and preserving ENTIRE existing valid generation on failure.
"""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys
import time
from typing import Any

import pytest

from trajectory_ops.agent_tree import assemble_agent_tree, verify_agent_tree
from trajectory_ops.auto_housekeeper import discover_authorized_v2_launch_attempt, run_housekeeper_tick
from trajectory_ops.cli import main as cli_main
from trajectory_ops.common import (
    U_LOCAL_EXIT_SCHEMA,
    U_LOCAL_LAUNCH_SCHEMA,
    compute_launch_cfg_digest,
    sha256_file,
)
from trajectory_ops.post_run_ledger import (
    inspect_u_local_publication,
    list_selectable_reusable_assets,
    read_publish_state,
    resolve_u_local_generation,
    revoke_post_run_publication,
)
from trajectory_ops.u_local import (
    ensure_shared_u_local_candidate,
    publish_candidate_to_run_dir,
    run_u_local,
    verify_u_local_candidate_certification,
)

from tests._helpers import u_local_payload_dir as _u_payload, write_private_json as _write_json
from tests.test_g1_sidecar import FakeWorkerTransport
from tests.test_u_local_g5_g6 import _build_synthetic_kaggle_run


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_counting_agent_stub(
    tmp_path: Path,
    *,
    counter_path: Path,
    body_script: str | None = None,
    sleep_sec: float = 0.0,
    prompt_dump_dir: Path | None = None,
) -> Path:
    """Create an offline fake agent stub that atomically increments a cross-process call counter."""
    stub = tmp_path / f"agent_stub_{counter_path.stem}.py"
    dump_expr = repr(str(prompt_dump_dir)) if prompt_dump_dir is not None else "None"
    default_body = (
        'out_text = "# 本轮技术经验树\\n\\n- 局部测量 0.73192，误差下降 2.5%（NOTES_REDACTED.md#L1）。\\n"'
    )
    logic = body_script if body_script is not None else default_body
    stub.write_text(
        f"""from __future__ import annotations
import fcntl, os, sys, time
from pathlib import Path

counter_p = Path({str(counter_path)!r})
counter_p.parent.mkdir(parents=True, exist_ok=True)
lock_p = counter_p.with_suffix(".lock")
with open(lock_p, "a+") as lf:
    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
    cur = int(counter_p.read_text(encoding="utf-8").strip()) if counter_p.exists() else 0
    call_num = cur + 1
    counter_p.write_text(str(call_num), encoding="utf-8")
    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

prompt = sys.stdin.read()
dump_dir = {dump_expr}
if dump_dir:
    dp = Path(dump_dir)
    dp.mkdir(parents=True, exist_ok=True)
    (dp / f"prompt_{{call_num}}.txt").write_text(prompt, encoding="utf-8")

sleep_s = float({sleep_sec!r})
if sleep_s > 0:
    time.sleep(sleep_s)

out_path = Path(sys.argv[1])
{logic}
if out_text is not None:
    out_path.write_text(out_text, encoding="utf-8")
""",
        encoding="utf-8",
    )
    return stub


def _read_count(counter_path: Path) -> int:
    return int(counter_path.read_text(encoding="utf-8").strip()) if counter_path.exists() else 0


def _build_v2_run_fixture(
    tmp_path: Path,
    *,
    attempt_id: str = "att-20261215-030000-a1b2",
    launch_status: str = "launched",
    auto_u_local: bool = True,
    save_assets: bool = True,
    update_tree_if_uncontested: bool = True,
    tree_writeback_reserved: bool = True,
    explicit_prior_mode: bool = True,
    prior_u_local_dirs: list[Path] | None = None,
    prior_sources: list[dict[str, Any]] | None = None,
    frozen_tree_path: Path | None = None,
    frozen_memory_manifest_path: Path | None = None,
    write_exit_fact: bool = True,
    exit_status: str = "0",
    exit_fact_status: str = "completed",
    generation_protocol: str | None = "shared_v2",
) -> dict[str, Any]:
    state_root, run_id, t0_eid, best_eid = _build_synthetic_kaggle_run(tmp_path)
    run_path = tmp_path / "runs" / run_id
    scratch_root = tmp_path / "local_scratch"
    scratch_dir = scratch_root / f"gen2-{run_id}"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    # Update RUN.json with scratch so housekeeper treats it cleanly
    rj_p = state_root / run_id / "RUN.json"
    rdoc = json.loads(rj_p.read_text(encoding="utf-8"))
    rdoc["scratch"] = str(scratch_dir)
    _write_json(rj_p, rdoc)
    jdoc = json.loads((state_root / run_id / "JUDGE.json").read_text(encoding="utf-8"))
    comp_slug = str((jdoc.get("kaggle") or {}).get("competition") or "synthetic-kaggle-comp")

    # Add clean trajectory notes & diffs
    traj = run_path / "trajectory"
    (traj / "candidate_diffs").mkdir(parents=True, exist_ok=True)
    (traj / "NOTES.md").write_text("- 局部测量 0.73192，误差下降 2.5%。\n", encoding="utf-8")
    (traj / "FALSIFIED.md").write_text("- 假说 H1 未通过本地验证。\n", encoding="utf-8")
    (traj / "candidate_diffs/c1.diff").write_text("--- a/m.py\n+++ b/m.py\n+x = 1\n", encoding="utf-8")

    meta_root = run_path.parent / f"{run_path.name}.meta"
    meta_dir = meta_root / attempt_id
    meta_dir.mkdir(parents=True, exist_ok=True)
    gen_lock = meta_root / ".u-local.gen.lock"
    gen_lock.touch(mode=0o600, exist_ok=True)
    os.chmod(gen_lock, 0o600)
    cand_dir = meta_dir / "u-local-candidate"

    pdirs_str = [os.path.normpath(os.path.abspath(str(p))) for p in (prior_u_local_dirs or [])]
    ft_str = os.path.normpath(os.path.abspath(str(frozen_tree_path))) if frozen_tree_path else None
    ft_sha = sha256_file(frozen_tree_path) if (frozen_tree_path and frozen_tree_path.is_file()) else None
    fm_str = os.path.normpath(os.path.abspath(str(frozen_memory_manifest_path))) if frozen_memory_manifest_path else None
    fm_sha = (
        sha256_file(frozen_memory_manifest_path)
        if (frozen_memory_manifest_path and frozen_memory_manifest_path.is_file())
        else None
    )

    launch_ctx: dict[str, Any] = {
        "schema": U_LOCAL_LAUNCH_SCHEMA,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "lane": "live",
        "line": "kaggle",
        "task": "kaggle",
        "target_id": f"kaggle:{comp_slug}",
        "target_slug": comp_slug,
        "run_dir": os.path.normpath(os.path.abspath(str(run_path))),
        "meta_dir": os.path.normpath(os.path.abspath(str(meta_dir))),
        "gen_lock_path": os.path.normpath(os.path.abspath(str(gen_lock))),
        "candidate_dir": os.path.normpath(os.path.abspath(str(cand_dir))),
        "tech_memory_mode": "agent",
        "explicit_prior_mode": explicit_prior_mode,
        "prior_u_local_dirs": pdirs_str,
        "prior_sources": prior_sources,
        "frozen_tree_path": ft_str,
        "frozen_tree_sha256": ft_sha,
        "frozen_memory_manifest_path": fm_str,
        "frozen_memory_manifest_sha256": fm_sha,
        "auto_u_local": auto_u_local,
        "save_assets": save_assets,
        "update_tree_if_uncontested": update_tree_if_uncontested,
        "tree_writeback_reserved": tree_writeback_reserved,
        "launch_status": launch_status,
    }
    launch_ctx["launch_cfg_digest"] = compute_launch_cfg_digest(launch_ctx)
    launch_ctx_path = meta_dir / "u_local_launch.json"
    _write_json(launch_ctx_path, launch_ctx)

    exit_fact_path = meta_dir / "u_local_exit.json"
    exit_fact: dict[str, Any] = {
        "schema": U_LOCAL_EXIT_SCHEMA,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "unit_name": f"rsi-launch-{run_id}-a1b2.service",
        "run_dir": os.path.normpath(os.path.abspath(str(run_path))),
        "state_root": os.path.normpath(os.path.abspath(str(state_root))),
        "service_result": "success" if exit_status == "0" else "exit-code",
        "exit_code": "exited" if exit_status == "0" else "killed",
        "exit_status": exit_status,
        "phase": "sealed",
        "box_stopped": True,
        "writer_exited_at": rdoc["writer_exited_at"],
        "exit_ok": exit_status == "0",
        "verified_sealed": True,
        "status": exit_fact_status,
        "launch_cfg_digest": launch_ctx["launch_cfg_digest"],
        "recorded_at": round(time.time(), 3),
    }
    if generation_protocol is not None:
        exit_fact["generation_protocol"] = generation_protocol
    if write_exit_fact:
        _write_json(exit_fact_path, exit_fact)

    lake_root = tmp_path / "lake"
    return {
        "state_root": state_root,
        "run_id": run_id,
        "t0_eid": t0_eid,
        "best_eid": best_eid,
        "run_path": run_path,
        "scratch_root": scratch_root,
        "meta_root": meta_root,
        "meta_dir": meta_dir,
        "attempt_id": attempt_id,
        "gen_lock": gen_lock,
        "candidate_dir": cand_dir,
        "launch_ctx": launch_ctx,
        "launch_ctx_path": launch_ctx_path,
        "exit_fact": exit_fact,
        "exit_fact_path": exit_fact_path,
        "lake_root": lake_root,
    }


def _subprocess_env(tmp_home: Path, agent_cmd: str) -> dict[str, str]:
    env = dict(os.environ)
    env["HOME"] = str(tmp_home)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["TRAJECTORY_OPS_AGENT_CMD"] = agent_cmd
    env["TRAJECTORY_OPS_TECH_MEMORY_MODE"] = "agent"
    return env


def _run_hook_cli_cmd(fix: dict[str, Any], *, total_budget_sec: float | None = 240.0, gen_lock_timeout_sec: float | None = 60.0) -> list[str]:
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "trajectory_ops.cli",
        "u-local",
        "--run-id",
        fix["run_id"],
        "--output-dir",
        str(fix["candidate_dir"]),
        "--state-root",
        str(fix["state_root"]),
        "--lane",
        "live",
        "--tech-memory-mode",
        "agent",
        "--launch-context",
        str(fix["launch_ctx_path"]),
        "--exit-fact",
        str(fix["exit_fact_path"]),
        "--gen-lock",
        str(fix["gen_lock"]),
        "--publish-run-dir",
        str(fix["run_path"]),
        "--publish-handoff-dir",
        str(fix["meta_dir"]),
        "--attempt-id",
        fix["attempt_id"],
    ]
    if gen_lock_timeout_sec is not None:
        cmd.extend(["--gen-lock-timeout-sec", str(gen_lock_timeout_sec)])
    if total_budget_sec is not None:
        cmd.extend(["--total-budget-sec", str(total_budget_sec)])
    return cmd


def _run_v2_tick(fix: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    """Run an isolated live-lane housekeeper tick against a v2 fixture with optional overrides."""
    kwargs: dict[str, Any] = {
        "lane": "live",
        "state_root": fix["state_root"],
        "live_lake_root": fix["lake_root"],
        "transport": FakeWorkerTransport(running_by_host={"gpu16": set()}),
        "worker_hosts": ("gpu16",),
        "allowed_scratch_roots": (fix["scratch_root"],),
        "process_inspector": lambda: [],
        "host_scratch_in_use_checker": lambda _h, _s, _r: False,
    }
    kwargs.update(overrides)
    return run_housekeeper_tick(**kwargs)


def _ensure_v2_cand(fix: dict[str, Any], *, publish: bool = False, **overrides: Any) -> dict[str, Any]:
    """Invoke ensure_shared_u_local_candidate against a v2 fixture with optional publish/overrides."""
    kwargs: dict[str, Any] = {
        "run_id": fix["run_id"],
        "candidate_dir": fix["candidate_dir"],
        "gen_lock_path": fix["gen_lock"],
        "state_root": fix["state_root"],
        "launch_context": fix["launch_ctx"],
        "exit_fact": fix["exit_fact"],
        "blocking_timeout_sec": 5.0,
    }
    if publish:
        kwargs["publish_run_dir"] = fix["run_path"]
        kwargs["publish_handoff_dir"] = fix["meta_dir"]
    kwargs.update(overrides)
    return ensure_shared_u_local_candidate(**kwargs)


# ---------------------------------------------------------------------------
# 1. CLI Capabilities, Digest Invariance, & Zero Legacy Synthesizer Import
# ---------------------------------------------------------------------------


def test_cli_capabilities_digest_and_zero_synthesizer_import(tmp_path: Path, capsys) -> None:
    assert cli_main(["capabilities"]) == 0
    caps = json.loads(capsys.readouterr().out)
    assert caps["schema"] == "trajectory-ops-capabilities-v1"
    assert caps["u_local_contract_version"] == "v2"
    assert "u_local_shared_candidate_v2" in caps["capabilities"]
    assert "--launch-context" in caps["u_local_flags"]
    assert "--publish-run-dir" in caps["u_local_flags"]

    fix = _build_v2_run_fixture(tmp_path)
    assert cli_main(["u-local-digest", "--launch-context", str(fix["launch_ctx_path"])]) == 0
    d1 = json.loads(capsys.readouterr().out)
    assert d1["ok"] is True
    assert d1["launch_cfg_digest"] == fix["launch_ctx"]["launch_cfg_digest"]

    # Adding irrelevant fields (timestamps, python_path, launch_status) MUST NOT change digest!
    lc_copy = dict(fix["launch_ctx"])
    lc_copy["created_at"] = 9999999999.0
    lc_copy["python_path"] = "/opt/other/python3"
    lc_copy["launch_status"] = "exited"
    assert compute_launch_cfg_digest(lc_copy) == fix["launch_ctx"]["launch_cfg_digest"]

    # Missing required field MUST fail (missing != empty/false!)
    lc_missing = dict(fix["launch_ctx"])
    del lc_missing["save_assets"]
    with pytest.raises(ValueError, match="missing_required_launch_key:save_assets"):
        compute_launch_cfg_digest(lc_missing)

    # Swapping prior_u_local_dirs order MUST change digest!
    lc_a = dict(fix["launch_ctx"], prior_u_local_dirs=["/tmp/p1/u-local", "/tmp/p2/u-local"])
    lc_b = dict(fix["launch_ctx"], prior_u_local_dirs=["/tmp/p2/u-local", "/tmp/p1/u-local"])
    assert compute_launch_cfg_digest(lc_a) != compute_launch_cfg_digest(lc_b)

    # Fresh Python subprocess importing cli + auto_housekeeper + u_local + agent_tree + note_bundle must NOT load note_synthesizer
    code = (
        "import sys\n"
        "import trajectory_ops.cli\n"
        "import trajectory_ops.auto_housekeeper\n"
        "import trajectory_ops.note_bundle\n"
        "import trajectory_ops.u_local\n"
        "import trajectory_ops.agent_tree\n"
        "assert 'trajectory_ops.note_synthesizer' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 2. Process-Level Concurrency (3 Orderings) & Either-Side Interruption
# ---------------------------------------------------------------------------


def test_concurrency_order_a_hook_first_then_housekeeper_then_second_tick(tmp_path: Path, monkeypatch) -> None:
    fix = _build_v2_run_fixture(tmp_path)
    counter = tmp_path / "calls.cnt"
    stub = _make_counting_agent_stub(tmp_path, counter_path=counter)
    agent_cmd = shlex.join([sys.executable, str(stub), "{last_message_path}"])
    iso_home = tmp_path / "home"
    iso_home.mkdir()

    # 1) Hook arrives first (real subprocess): publishes immutable generation + CURRENT.json, zero double-write!
    proc = subprocess.run(
        _run_hook_cli_cmd(fix),
        env=_subprocess_env(iso_home, agent_cmd),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    hook_out = json.loads(proc.stdout)
    assert hook_out["status"] == "ok"
    assert hook_out["reused_candidate"] is False
    assert hook_out["publish_result"]["ok"] is True
    assert hook_out["publish_result"]["publish_authorized"] is True
    assert (fix["meta_dir"] / "tree_next_handoff.json").is_file()
    run_u = fix["run_path"] / "u-local"
    assert (run_u / "CURRENT.json").is_file()
    run_gen_dir = _u_payload(run_u)
    assert (run_gen_dir / "TREE_NEXT.md").is_file() and (run_gen_dir / "DEV_BRIEF_NEXT.md").is_file()
    assert not (fix["run_path"] / "DEV_BRIEF_NEXT.md").exists()  # Zero root brief double-write!
    assert not fix["candidate_dir"].exists()  # Ephemeral pre-publish staging cleaned up!
    assert _read_count(counter) == 1

    # 2) Housekeeper ticks inspect run_dir/u-local read-only: ZERO model calls, ZERO lake mirror written!
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", agent_cmd)
    hk1 = _run_v2_tick(fix)
    assert hk1["status"] == "ok"
    assert hk1["u_local_processed_count"] == 0
    assert not (fix["lake_root"] / "stage_b/u_local" / fix["run_id"]).exists()
    assert _read_count(counter) == 1

    # 3) Second Housekeeper tick: idempotent, ZERO calls!
    hk2 = _run_v2_tick(fix)
    assert hk2["status"] == "ok"
    assert hk2["u_local_processed_count"] == 0
    assert _read_count(counter) == 1


def test_concurrency_order_b_housekeeper_first_no_run_writeback_then_hook_zero_calls(tmp_path: Path, monkeypatch) -> None:
    # Item #431 v2 §5:
    # 1) When run_dir is read-only (0o555), Housekeeper NEVER chmods or expands permissions (0 calls, blocked:run_dir_not_writable).
    # 2) When run_dir is writable and authorized launch/exit facts exist (interrupted hook), Housekeeper automatically
    #    recovers via the single authorized publisher into immutable generations + CURRENT.json (1 model call, 0 lake mirror),
    #    and subsequent hook invocation reuses the published generation with 0 extra model calls!
    fix = _build_v2_run_fixture(tmp_path, write_exit_fact=True, generation_protocol="shared_v2")
    counter = tmp_path / "calls.cnt"
    stub = _make_counting_agent_stub(tmp_path, counter_path=counter)
    agent_cmd = shlex.join([sys.executable, str(stub), "{last_message_path}"])
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", agent_cmd)

    # 1) Non-writable run_dir (0o555): Housekeeper MUST NOT chmod or expand permissions (0 calls, 0 writes)!
    orig_mode = stat.S_IMODE(fix["run_path"].stat().st_mode)
    fix["run_path"].chmod(0o555)
    try:
        hk_ro = _run_v2_tick(fix)
        assert hk_ro["status"] == "ok"
        assert hk_ro["u_local_processed"][0]["status"] == "blocked:run_dir_not_writable"
        assert stat.S_IMODE(fix["run_path"].stat().st_mode) == 0o555
        assert _read_count(counter) == 0
        assert not (fix["lake_root"] / "stage_b/u_local" / fix["run_id"]).exists()
        assert not (fix["run_path"] / "u-local").exists()
    finally:
        fix["run_path"].chmod(orig_mode)

    # 2) Authorized sealed run with interrupted hook (writable run_dir): Housekeeper tick automatically recovers!
    hk1 = _run_v2_tick(fix)
    assert hk1["status"] == "ok"
    assert hk1["u_local_processed"][0]["status"] == "ok"
    assert _read_count(counter) == 1
    assert not (fix["lake_root"] / "stage_b/u_local" / fix["run_id"]).exists()
    assert not (fix["run_path"] / "DEV_BRIEF_NEXT.md").exists()
    assert (fix["run_path"] / "u-local" / "CURRENT.json").is_file()
    assert (_u_payload(fix["run_path"] / "u-local") / "TREE_NEXT.md").is_file()
    assert (fix["meta_dir"] / "tree_next_handoff.json").is_file()

    # 3) Subsequent hook invocation sees already_published -> 0 extra model calls (total STILL 1)!
    iso_home = tmp_path / "home"
    iso_home.mkdir()
    proc2 = subprocess.run(
        _run_hook_cli_cmd(fix),
        env=_subprocess_env(iso_home, agent_cmd),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr + proc2.stdout
    hook_out2 = json.loads(proc2.stdout)
    assert hook_out2["reused_candidate"] is True
    assert hook_out2["publish_result"]["status"] == "already_published"
    assert _read_count(counter) == 1  # STILL 1!


def test_concurrency_order_c_simultaneous_process_race_both_directions(tmp_path: Path) -> None:
    """Real multi-process race on shared .u-local.gen.lock: two concurrent authorized hooks + concurrent housekeeper = 1 model call."""
    fix = _build_v2_run_fixture(tmp_path / "race")
    counter = tmp_path / "calls.cnt"
    stub = _make_counting_agent_stub(tmp_path, counter_path=counter, sleep_sec=0.45)
    agent_cmd = shlex.join([sys.executable, str(stub), "{last_message_path}"])
    iso_home = tmp_path / "home"
    iso_home.mkdir()
    env = _subprocess_env(iso_home, agent_cmd)

    hk_driver = tmp_path / "run_hk.py"
    hk_driver.write_text(
        f"""import json
from pathlib import Path
from trajectory_ops.auto_housekeeper import run_housekeeper_tick
from tests.test_g1_sidecar import FakeWorkerTransport

res = run_housekeeper_tick(
    lane="live",
    state_root=Path({str(fix['state_root'])!r}),
    live_lake_root=Path({str(fix['lake_root'])!r}),
    transport=FakeWorkerTransport(running_by_host={{"gpu16": set()}}),
    worker_hosts=("gpu16",),
    allowed_scratch_roots=(Path({str(fix['scratch_root'])!r}),),
    process_inspector=lambda: [],
    host_scratch_in_use_checker=lambda _h, _s, _r: False,
)
print(json.dumps(res))
""",
        encoding="utf-8",
    )
    hk_cmd = [sys.executable, "-B", str(hk_driver)]
    hook_cmd = _run_hook_cli_cmd(fix, total_budget_sec=60.0, gen_lock_timeout_sec=30.0)

    p_hook1 = subprocess.Popen(hook_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(0.10)
    p_hook2 = subprocess.Popen(hook_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    p_hk = subprocess.Popen(hk_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    h1_out, h1_err = p_hook1.communicate(timeout=30)
    h2_out, h2_err = p_hook2.communicate(timeout=30)
    hk_out, hk_err = p_hk.communicate(timeout=30)
    assert p_hook1.returncode == 0, h1_err + h1_out
    assert p_hook2.returncode == 0, h2_err + h2_out
    assert p_hk.returncode == 0, hk_err + hk_out

    r1, r2 = json.loads(h1_out), json.loads(h2_out)
    assert r1["publish_result"]["ok"] is True and r2["publish_result"]["ok"] is True
    assert r1["reused_candidate"] != r2["reused_candidate"]  # Exactly one generated, the other reused!
    assert _read_count(counter) == 1
    assert (_u_payload(fix["run_path"] / "u-local") / "TREE_NEXT.md").is_file()
    assert not (fix["lake_root"] / "stage_b/u_local" / fix["run_id"]).exists()


def test_either_side_interruption_recovery_zero_model_calls(tmp_path: Path, monkeypatch, capsys) -> None:
    """If standalone staging succeeds and publish is interrupted, `u-local-publish` recovers with 0 model calls."""
    fix = _build_v2_run_fixture(tmp_path)
    counter = tmp_path / "calls.cnt"
    stub = _make_counting_agent_stub(tmp_path, counter_path=counter)
    agent_cmd = shlex.join([sys.executable, str(stub), "{last_message_path}"])
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", agent_cmd)

    # Step 1: Standalone staging succeeds, hook publish interrupted (not run yet)
    cand = _ensure_v2_cand(fix, publish_run_dir=None)
    assert cand["status"] == "ok"
    assert _read_count(counter) == 1
    assert not (fix["run_path"] / "u-local").exists()

    # Step 2: Recover publish idempotently via `u-local-publish` -> 0 model calls!
    rc = cli_main(
        [
            "u-local-publish",
            "--candidate-dir",
            str(fix["candidate_dir"]),
            "--launch-context",
            str(fix["launch_ctx_path"]),
            "--exit-fact",
            str(fix["exit_fact_path"]),
            "--state-root",
            str(fix["state_root"]),
            "--run-dir",
            str(fix["run_path"]),
            "--handoff-dir",
            str(fix["meta_dir"]),
        ]
    )
    assert rc == 0
    pub_out = json.loads(capsys.readouterr().out)
    assert pub_out["ok"] is True
    assert pub_out["publish_authorized"] is True
    assert (fix["run_path"] / "u-local/CURRENT.json").is_file()
    assert _read_count(counter) == 1

    # Step 3: Housekeeper tick sees certified published generation cleanly -> 0 model calls, 0 lake mirror!
    hk = _run_v2_tick(fix)
    assert hk["status"] == "ok"
    assert hk["u_local_processed_count"] == 0
    assert not (fix["lake_root"] / "stage_b/u_local" / fix["run_id"]).exists()
    assert _read_count(counter) == 1


# ---------------------------------------------------------------------------
# 3. Launch Statuses, Ambiguity, Non-Writable Candidate, Legacy Quiescence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_status", ["pending_start", "start_unknown", "failed"])
def test_unauthorized_launch_statuses_never_generate(tmp_path: Path, monkeypatch, bad_status: str) -> None:
    fix = _build_v2_run_fixture(tmp_path, launch_status=bad_status)
    counter = tmp_path / "calls.cnt"
    stub = _make_counting_agent_stub(tmp_path, counter_path=counter)
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(stub), "{last_message_path}"]))

    hk = _run_v2_tick(fix)
    assert hk["status"] == "ok"
    assert hk["u_local_processed_count"] == 0
    assert _read_count(counter) == 0
    assert not fix["candidate_dir"].exists()


def test_ambiguous_attempts_and_non_completed_exit_and_non_writable_candidate_rejected(tmp_path: Path, monkeypatch) -> None:
    # 1) Ambiguous two launched attempts BOTH with valid exit_fact and no RUN.json attempt_id -> v2_ambiguous!
    fix = _build_v2_run_fixture(tmp_path / "ambig", attempt_id="att-one", write_exit_fact=True)
    att2_dir = fix["meta_root"] / "att-two"
    att2_dir.mkdir(parents=True)
    lc2 = dict(fix["launch_ctx"])
    lc2["attempt_id"] = "att-two"
    lc2["meta_dir"] = os.path.normpath(os.path.abspath(str(att2_dir)))
    lc2["candidate_dir"] = os.path.normpath(os.path.abspath(str(att2_dir / "u-local-candidate")))
    lc2["launch_cfg_digest"] = compute_launch_cfg_digest(lc2)
    _write_json(att2_dir / "u_local_launch.json", lc2)
    ef2 = dict(fix["exit_fact"])
    ef2["attempt_id"] = "att-two"
    ef2["launch_cfg_digest"] = lc2["launch_cfg_digest"]
    _write_json(att2_dir / "u_local_exit.json", ef2)

    rdoc = json.loads((fix["state_root"] / fix["run_id"] / "RUN.json").read_text())
    jdoc = json.loads((fix["state_root"] / fix["run_id"] / "JUDGE.json").read_text())
    disc = discover_authorized_v2_launch_attempt(
        run_id=fix["run_id"],
        run_path=fix["run_path"],
        state_dir=fix["state_root"] / fix["run_id"],
        run_doc=rdoc,
        judge_doc=jdoc,
        lane="live",
    )
    assert disc["kind"] == "v2_ambiguous"

    # 2) Non-completed exit fact (stopped/SIGTERM) -> rejected!
    fix_stop = _build_v2_run_fixture(tmp_path / "stop", exit_status="15", exit_fact_status="stopped")
    rdoc_s = json.loads((fix_stop["state_root"] / fix_stop["run_id"] / "RUN.json").read_text())
    jdoc_s = json.loads((fix_stop["state_root"] / fix_stop["run_id"] / "JUDGE.json").read_text())
    disc_s = discover_authorized_v2_launch_attempt(
        run_id=fix_stop["run_id"],
        run_path=fix_stop["run_path"],
        state_dir=fix_stop["state_root"] / fix_stop["run_id"],
        run_doc=rdoc_s,
        judge_doc=jdoc_s,
        lane="live",
    )
    assert disc_s["kind"] == "v2_unauthorized"

    # 3) Explicit auto_u_local=False -> 0 calls!
    fix_off = _build_v2_run_fixture(tmp_path / "off", auto_u_local=False)
    counter = tmp_path / "calls_off.cnt"
    stub = _make_counting_agent_stub(tmp_path, counter_path=counter)
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(stub), "{last_message_path}"]))
    hk_off = _run_v2_tick(fix_off)
    assert hk_off["u_local_processed_count"] == 0
    assert _read_count(counter) == 0

    # 4) Non-writable candidate dir -> housekeeper does not preemptively generate!
    fix_ro = _build_v2_run_fixture(tmp_path / "ro")
    os.chmod(fix_ro["meta_dir"], 0o500)
    try:
        rdoc_r = json.loads((fix_ro["state_root"] / fix_ro["run_id"] / "RUN.json").read_text())
        jdoc_r = json.loads((fix_ro["state_root"] / fix_ro["run_id"] / "JUDGE.json").read_text())
        disc_r = discover_authorized_v2_launch_attempt(
            run_id=fix_ro["run_id"],
            run_path=fix_ro["run_path"],
            state_dir=fix_ro["state_root"] / fix_ro["run_id"],
            run_doc=rdoc_r,
            judge_doc=jdoc_r,
            lane="live",
        )
        assert disc_r["kind"] == "v2_candidate_not_writable"
    finally:
        os.chmod(fix_ro["meta_dir"], 0o700)


def test_legacy_hook_quiescence_360s_window_and_stale_staging_preserved(tmp_path: Path) -> None:
    """Legacy run without u_local_launch.json respects 360s window & active hook; stale staging is preserved & unblocked."""
    state_root, run_id, _, _ = _build_synthetic_kaggle_run(tmp_path)
    run_path = tmp_path / "runs" / run_id
    scratch_root = tmp_path / "local_scratch"
    rj_p = state_root / run_id / "RUN.json"
    rdoc = json.loads(rj_p.read_text(encoding="utf-8"))
    rdoc["scratch"] = str(scratch_root / f"gen2-{run_id}")
    _write_json(rj_p, rdoc)

    meta_att = run_path.parent / f"{run_path.name}.meta" / "att-legacy-1"
    meta_att.mkdir(parents=True)
    (meta_att / "post_run_hook.py").write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    stale_stage = meta_att / "u-local-stage-9999-abcd"
    stale_stage.mkdir()
    stale_evidence = stale_stage / "old_evidence.txt"
    stale_evidence.write_text("keep-me\n", encoding="utf-8")
    old_ts = float(rdoc["writer_exited_at"]) + 10.0
    os.utime(stale_evidence, (old_ts, old_ts))
    os.utime(stale_stage, (old_ts, old_ts))

    lake = tmp_path / "lake"
    # 1) Within 360s window and no post_run_receipt.json -> skipped!
    hk_early = run_housekeeper_tick(
        lane="live",
        state_root=state_root,
        live_lake_root=lake,
        transport=FakeWorkerTransport(running_by_host={"gpu16": set()}),
        worker_hosts=("gpu16",),
        allowed_scratch_roots=(scratch_root,),
        process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
        now_epoch=float(rdoc["writer_exited_at"]) + 120.0,
    )
    assert hk_early["u_local_processed"][0]["status"] == "skipped_legacy_hook_active"
    assert hk_early["u_local_processed"][0]["reason"] == "legacy_hook_within_360s_window"

    # 2) Past 360s window, hook process exited, staging quiet -> unblocks cleanly AND preserves stale staging evidence!
    hk_past = run_housekeeper_tick(
        lane="live",
        state_root=state_root,
        live_lake_root=lake,
        transport=FakeWorkerTransport(running_by_host={"gpu16": set()}),
        worker_hosts=("gpu16",),
        allowed_scratch_roots=(scratch_root,),
        process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
        now_epoch=float(rdoc["writer_exited_at"]) + 420.0,
    )
    assert hk_past["status"] == "ok"
    assert hk_past["u_local_processed"][0]["status"] == "ok"
    assert stale_evidence.is_file() and stale_evidence.read_text(encoding="utf-8") == "keep-me\n"


# ---------------------------------------------------------------------------
# 4. Three-Group Certification: Reorder, Same-Path Swap, Tamper, Empty CERTS, Old CLI
# ---------------------------------------------------------------------------


def test_three_group_certification_tamper_reorder_same_path_and_old_cli(tmp_path: Path, monkeypatch) -> None:
    # Seed two prior u-local dirs
    p1 = tmp_path / "priors" / "r1" / "u-local"
    p2 = tmp_path / "priors" / "r2" / "u-local"
    for p, label in ((p1, "A"), (p2, "B")):
        p.mkdir(parents=True)
        _write_json(p / "U_REPORT.json", {"schema": "stage-b-u-local-v1", "status": "ok", "run_id": f"r-{label}", "lane": "live", "task": "kaggle"})
        (p / "TREE_NEXT.md").write_text(f"# Prior {label}\n- fact {label}\n", encoding="utf-8")

    frozen_tree = tmp_path / "frozen_TREE.md"
    frozen_tree.write_text("# Frozen Prior Tree\n- boundary 1\n", encoding="utf-8")

    fix = _build_v2_run_fixture(
        tmp_path,
        prior_u_local_dirs=[p1, p2],
        prior_sources=[
            {"source_id": "r-A", "parts": ["tree"], "u_local_dir": str(p1)},
            {"source_id": "r-B", "parts": ["tree", "brief"], "u_local_dir": str(p2)},
        ],
        frozen_tree_path=frozen_tree,
    )
    counter = tmp_path / "calls.cnt"
    stub = _make_counting_agent_stub(tmp_path, counter_path=counter)
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(stub), "{last_message_path}"]))

    cand = _ensure_v2_cand(fix, allowed_prior_roots=[tmp_path / "priors"])
    assert cand["status"] == "ok"
    assert _read_count(counter) == 1

    # Baseline certification passes!
    cert_ok = verify_u_local_candidate_certification(
        fix["candidate_dir"],
        run_id=fix["run_id"],
        state_root=fix["state_root"],
        expected_lane="live",
        expected_task="kaggle",
        launch_context=fix["launch_ctx"],
        exit_fact=fix["exit_fact"],
        expected_prior_sources_digest=cand["prior_sources_digest"],
        expected_external_receipt_digest=cand["external_receipt_digest"],
    )
    assert cert_ok["ok"] is True, cert_ok["reasons"]

    # 1) Same-path replacement of prior tree content changes prior_sources_digest -> rejected!
    (p1 / "TREE_NEXT.md").write_text("# Prior A REPLACED\n- mutated\n", encoding="utf-8")
    from trajectory_ops.u_local import compute_prior_sources_binding

    _, new_prior_dig = compute_prior_sources_binding(
        run_path=fix["run_path"],
        explicit_prior_mode=True,
        prior_u_local_dirs=[p1, p2],
        prior_sources=fix["launch_ctx"]["prior_sources"],
        frozen_tree_path=frozen_tree,
        selected_prior_tree_mode="frozen_tree_path",
        selected_prior_tree_text=frozen_tree.read_text(encoding="utf-8"),
    )
    assert new_prior_dig != cand["prior_sources_digest"]
    cert_drift = verify_u_local_candidate_certification(
        fix["candidate_dir"],
        run_id=fix["run_id"],
        state_root=fix["state_root"],
        expected_lane="live",
        launch_context=fix["launch_ctx"],
        expected_prior_sources_digest=new_prior_dig,
    )
    assert cert_drift["ok"] is False and "prior_sources_digest_mismatch" in cert_drift["reasons"]

    # 2) Tampering DEV_BRIEF_NEXT.md (projected artifact other than TREE) -> rejected!
    cand_p = _u_payload(fix["candidate_dir"])
    orig_brief = (cand_p / "DEV_BRIEF_NEXT.md").read_bytes()
    (cand_p / "DEV_BRIEF_NEXT.md").write_text("# TAMPERED\n", encoding="utf-8")
    cert_tamper = verify_u_local_candidate_certification(
        fix["candidate_dir"],
        run_id=fix["run_id"],
        state_root=fix["state_root"],
        expected_lane="live",
        launch_context=fix["launch_ctx"],
    )
    assert cert_tamper["ok"] is False
    assert any("certified_artifact_bytes_mismatch:DEV_BRIEF_NEXT.md" in r for r in cert_tamper["reasons"])
    (cand_p / "DEV_BRIEF_NEXT.md").write_bytes(orig_brief)

    # 3) Tampering readonly_notes_bundle member -> rejected!
    notes_p = cand_p / "readonly_notes_bundle/NOTES_REDACTED.md"
    orig_notes = notes_p.read_bytes()
    notes_p.write_text("# tampered bundle member\n", encoding="utf-8")
    cert_bundle = verify_u_local_candidate_certification(
        fix["candidate_dir"],
        run_id=fix["run_id"],
        state_root=fix["state_root"],
        expected_lane="live",
        launch_context=fix["launch_ctx"],
    )
    assert cert_bundle["ok"] is False
    assert any("bundle_member_bytes_mismatch:NOTES_REDACTED.md" in r for r in cert_bundle["reasons"])
    notes_p.write_bytes(orig_notes)

    # 4) Old CLI output without u_local_contract_version == "v2" -> NOT certified!
    urep_p = cand_p / "U_REPORT.json"
    orig_urep = urep_p.read_bytes()
    old_doc = json.loads(orig_urep.decode("utf-8"))
    del old_doc["u_local_contract_version"]
    _write_json(urep_p, old_doc)
    cert_old = verify_u_local_candidate_certification(
        fix["candidate_dir"],
        run_id=fix["run_id"],
        state_root=fix["state_root"],
        expected_lane="live",
        launch_context=fix["launch_ctx"],
    )
    assert cert_old["ok"] is False and "not_v2_contract" in cert_old["reasons"]
    urep_p.write_bytes(orig_urep)

    # 5) Cross-lane check (research_dev vs live) -> rejected!
    cert_lane = verify_u_local_candidate_certification(
        fix["candidate_dir"],
        run_id=fix["run_id"],
        state_root=fix["state_root"],
        expected_lane="research_dev",
    )
    assert cert_lane["ok"] is False and "lane_mismatch" in cert_lane["reasons"]


# ---------------------------------------------------------------------------
# 5. Revocations, Asset Permissions (None/False), Destination Ledger, Run-Dir Mode
# ---------------------------------------------------------------------------


def test_revocations_assets_permissions_and_destination_ledger_preserved(tmp_path: Path, monkeypatch) -> None:
    # 1) save_assets=None in run_u_local MUST NOT enable selectable assets (v2 §2.6)!
    sr_none, rid_none, _, _ = _build_synthetic_kaggle_run(tmp_path / "none_assets")
    out_none = tmp_path / "none_assets" / "u_out"
    rep_none = run_u_local(rid_none, output_dir=out_none, state_root=sr_none, expected_lane="live", save_assets=None)
    assert rep_none["save_assets_enabled"] is False
    assert rep_none["selectable_for_next_run"] is False
    sel_none = list_selectable_reusable_assets(out_none)
    assert sel_none["selectable"] is False
    assert sel_none["assets"] == []

    # 2) Full v2 flow + preserve run_dir permissions + single revocation authority + P0-3 part consistency + BASE-1!
    fix = _build_v2_run_fixture(tmp_path / "rev_flow", save_assets=True)
    os.chmod(fix["run_path"], 0o755)  # Distinct non-0700 mode to prove locks NEVER chmod run_dir!
    counter = tmp_path / "calls_rev.cnt"
    stub = _make_counting_agent_stub(tmp_path, counter_path=counter)
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(stub), "{last_message_path}"]))

    cand = _ensure_v2_cand(fix, publish=True)
    assert cand["status"] == "ok" and cand["publish_result"]["ok"] is True
    assert stat.S_IMODE(fix["run_path"].stat().st_mode) == 0o755  # run_dir NOT chmod'd!
    run_u = fix["run_path"] / "u-local"
    assert list_selectable_reusable_assets(run_u)["selectable"] is True
    assert not (fix["lake_root"] / "stage_b/u_local" / fix["run_id"]).exists()
    gen1_dir = _u_payload(run_u)
    # Writable revocation state MUST NEVER live inside immutable generations/<gen_id>/!
    assert not (gen1_dir / "PUBLISH_STATE.json").exists()
    assert not (gen1_dir / "REVOCATION_LEDGER.jsonl").exists()

    # Revoke tree on single authority run_dir/u-local -> blocks tree & republish (publish_pending=False), brief/materials stay readable!
    secret_reason = "private-operator-reason-XYZ-9876"
    revoke_post_run_publication(run_u, target="tree", reason=secret_reason)
    insp_tree_rev = inspect_u_local_publication(run_u, check_tree_auth=True)
    assert insp_tree_rev["parts"]["tree"]["available"] is False and insp_tree_rev["parts"]["tree"]["reason"] == "tree_revoked"
    assert insp_tree_rev["parts"]["brief"]["available"] is True
    assert insp_tree_rev["parts"]["materials"]["available"] is True

    re_attempt = _ensure_v2_cand(fix, publish=True)
    assert re_attempt["status"] == "blocked" and re_attempt["blocked_reason"] == "publication_revoked"
    assert re_attempt["publish_pending"] is False and re_attempt["publish_result"]["publish_pending"] is False
    hk2 = _run_v2_tick(fix)
    assert hk2["status"] == "ok" and hk2["u_local_processed_count"] == 0

    # Global revoke (`all`) blocks brief, tree, materials, AND assets uniformly (P0-3)!
    revoke_post_run_publication(run_u, target="all", reason="global-revoke")
    insp_all_rev = inspect_u_local_publication(run_u, check_tree_auth=True)
    assert all(insp_all_rev["parts"][k]["available"] is False for k in ("brief", "tree", "materials", "assets"))
    assert list_selectable_reusable_assets(run_u)["selectable"] is False

    # 3) pending_cancelled blocks pending publication with publish_pending=False (BASE-1)!
    fix_p = _build_v2_run_fixture(tmp_path / "pend")
    cand_p = _ensure_v2_cand(fix_p, publish_run_dir=None)
    assert cand_p["status"] == "ok"
    revoke_post_run_publication(fix_p["candidate_dir"], target="pending", reason="cancel_before_publish")
    pub_res = publish_candidate_to_run_dir(
        fix_p["candidate_dir"],
        run_dir=fix_p["run_path"],
        handoff_dir=fix_p["meta_dir"],
        state_root=fix_p["state_root"],
        launch_context=fix_p["launch_ctx"],
        exit_fact=fix_p["exit_fact"],
    )
    assert pub_res["ok"] is False and pub_res["error_code"] == "publish_pending_cancelled" and pub_res["publish_pending"] is False
    assert not (fix_p["run_path"] / "u-local").exists()

    # 4) Corrupt PUBLISH_STATE.json fail-closed!
    (fix_p["candidate_dir"] / "PUBLISH_STATE.json").write_text("{CORRUPT_JSON", encoding="utf-8")
    assert read_publish_state(fix_p["candidate_dir"])["invalid_state_file"] is True
    pub_bad = publish_candidate_to_run_dir(
        fix_p["candidate_dir"],
        run_dir=fix_p["run_path"],
        handoff_dir=fix_p["meta_dir"],
        state_root=fix_p["state_root"],
        launch_context=fix_p["launch_ctx"],
        exit_fact=fix_p["exit_fact"],
    )
    assert pub_bad["ok"] is False and pub_bad["error_code"] == "invalid_publish_state_file" and pub_bad["publish_pending"] is False


# ---------------------------------------------------------------------------
# 6. Late External Receipt: Normal Backfill (0 Model), Conclusion Flip, Mounted Isolation
# ---------------------------------------------------------------------------


def _update_kaggle_public_lb(
    state_root: Path,
    run_path: Path,
    run_id: str,
    new_lb_score: float,
    *,
    t0_lb_score: float | None = None,
) -> None:
    rdoc = json.loads((state_root / run_id / "RUN.json").read_text(encoding="utf-8"))
    t0_info = rdoc.get("t0") or {}
    t0_id = t0_info.get("id")
    t0_ident = t0_info.get("identity") or {}
    for owner in (run_path, state_root / run_id / "host"):
        co_p = owner / "FINAL_CLOSEOUT.json"
        co = json.loads(co_p.read_text(encoding="utf-8"))
        wlb = co.get("winner_public_lb")
        if isinstance(wlb, dict):
            if isinstance(wlb.get("public_lb_verified"), dict):
                wlb["public_lb_verified"]["score"] = new_lb_score
            wlb["public_score"] = new_lb_score
            wlb["score"] = new_lb_score
        winner_id = co.get("winner_id")
        subs = list(co.get("submissions") or [])
        for sub in subs:
            if isinstance(sub, dict) and sub.get("candidate_id") == winner_id:
                sub["public_score"] = new_lb_score
                sub["score"] = new_lb_score
        if t0_lb_score is not None and t0_id:
            subs = [s for s in subs if not (isinstance(s, dict) and s.get("candidate_id") == t0_id)]
            subs.append(
                {
                    "id": "sub-t0",
                    "candidate_id": t0_id,
                    "action": "mid",
                    "phase": "scored",
                    "artifact_sha": t0_ident.get("entry_sha256") or t0_ident.get("sha256"),
                    "public_score": t0_lb_score,
                }
            )
        co["submissions"] = subs
        _write_json(co_p, co)
        dl_p = owner / "DELIVERY.json"
        dl = json.loads(dl_p.read_text(encoding="utf-8"))
        dl["closeout"] = co
        _write_json(dl_p, dl)


def test_late_receipt_normal_backfill_zero_model_and_mounted_both_sides(tmp_path: Path, monkeypatch) -> None:
    fix = _build_v2_run_fixture(tmp_path)
    counter = tmp_path / "calls_late.cnt"
    stub = _make_counting_agent_stub(tmp_path, counter_path=counter)
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(stub), "{last_message_path}"]))

    # Initial authorized generation + publish into immutable gen1 (1 model call)
    cand = _ensure_v2_cand(fix, publish=True)
    assert cand["status"] == "ok" and cand["publish_result"]["ok"] is True and _read_count(counter) == 1
    run_u = fix["run_path"] / "u-local"
    gen1_dir = _u_payload(run_u)
    orig_gen1_tree_bytes = (gen1_dir / "TREE_NEXT.md").read_bytes()
    orig_body_digest = json.loads((gen1_dir / "U_REPORT.json").read_text())["body_receipt_digest"]

    # Late score arrives (0.84 -> 0.845, still promotes same candidate, no divergence flip!)
    _update_kaggle_public_lb(fix["state_root"], fix["run_path"], fix["run_id"], 0.845)

    # Dry-run tick plans late-receipt republish with ZERO writes and 0 extra calls!
    hk_dry = _run_v2_tick(fix, dry_run=True)
    assert hk_dry["status"] == "ok"
    assert hk_dry["u_local_planned"][0]["action"] == "would_republish_late_receipt"
    assert _u_payload(run_u) == gen1_dir and _read_count(counter) == 1

    # Real Housekeeper tick automatically consumes late receipt via authorized publisher (0-model resplice -> immutable gen2)!
    hk_repub = _run_v2_tick(fix)
    assert hk_repub["status"] == "ok"
    assert hk_repub["u_local_reprojected_count"] == 1
    assert hk_repub["u_local_processed"][0]["status"] == "ok"
    assert hk_repub["u_local_processed"][0]["reprojected"] is True
    assert not (fix["lake_root"] / "stage_b/u_local" / fix["run_id"]).exists()
    assert _read_count(counter) == 1  # ZERO model calls on normal backfill!

    # Old gen1 stays 100% immutable byte-for-byte for any active round holding it!
    assert (gen1_dir / "TREE_NEXT.md").read_bytes() == orig_gen1_tree_bytes
    gen2_dir = _u_payload(run_u)
    assert gen2_dir != gen1_dir
    gen2_tree = (gen2_dir / "TREE_NEXT.md").read_text(encoding="utf-8")
    gen2_rep = json.loads((gen2_dir / "U_REPORT.json").read_text(encoding="utf-8"))
    assert "0.845" in gen2_tree
    assert "局部测量 0.73192" in gen2_tree
    assert "以下正文提炼于" in gen2_tree
    assert gen2_rep["body_receipt_digest"] == orig_body_digest
    assert gen2_rep["settlement_receipt_digest"] != orig_body_digest
    assert gen2_rep["settlement_reprojected"] is True
    assert not (fix["lake_root"] / "stage_b/u_local/_reprojections").exists()

    # Repeat authorized call & Housekeeper tick are 100% idempotent (0 model calls)!
    repub2 = _ensure_v2_cand(fix, publish=True)
    assert repub2["publish_result"]["status"] == "already_published"
    hk_clean = _run_v2_tick(fix)
    assert hk_clean["u_local_processed_count"] == 0
    assert _read_count(counter) == 1


# ---------------------------------------------------------------------------
# 7. Host Splicing, Single Sanitized Repair, Non-Retryable, Budget, Preserve Old Gen
# ---------------------------------------------------------------------------


def test_host_splice_single_sanitized_repair_and_non_retryable_gates(tmp_path: Path, monkeypatch) -> None:
    # 1) Retryable violation (authority on attempt 1 -> clean body on attempt 2): max 2 calls, zero raw text in repair prompt!
    fix = _build_v2_run_fixture(tmp_path / "repair_ok")
    counter = tmp_path / "calls_rep.cnt"
    prompts_dir = tmp_path / "prompts"
    secret_marker = "UNIQUE_RAW_DRAFT_PHRASE_NEVER_ECHO"
    stub = _make_counting_agent_stub(
        tmp_path,
        counter_path=counter,
        prompt_dump_dir=prompts_dir,
        body_script=(
            f"if call_num == 1:\n"
            f"    out_text = '# 树\\n\\n- {secret_marker} 本轮公开榜为 0.99。\\n'\n"
            f"else:\n"
            f"    out_text = '# 树\\n\\n- 局部测量 0.73192（NOTES_REDACTED.md#L1）。\\n'\n"
        ),
    )
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(stub), "{last_message_path}"]))

    out_dir = tmp_path / "repair_ok" / "u_out"
    rep = run_u_local(
        fix["run_id"],
        output_dir=out_dir,
        state_root=fix["state_root"],
        expected_lane="live",
        tech_memory_mode="agent",
        agent_timeout_sec=180.0,
    )
    assert rep["status"] == "ok"
    assert _read_count(counter) == 2
    assert rep["agent_attempts_summary"]["attempt_count"] == 2
    assert rep["agent_attempts_summary"]["first_pass_ok"] is False
    assert rep["agent_attempts_summary"]["repaired_ok"] is True
    # Zero unredacted raw draft text in repair prompt OR U_REPORT.json!
    prompt_2 = (prompts_dir / "prompt_2.txt").read_text(encoding="utf-8")
    assert "agent_authority_rejected" in prompt_2
    assert secret_marker not in prompt_2
    assert secret_marker not in json.dumps(rep, ensure_ascii=False)
    tree_text = (_u_payload(out_dir) / "TREE_NEXT.md").read_text(encoding="utf-8")
    assert tree_text.count("## 本轮宿主机结算") == 1
    assert "局部测量 0.73192" in tree_text

    # 2) Retryable G5 & oversize both repair cleanly on attempt 2 (2 calls total)
    for tag, bad_line in (
        ("g5", "'- 建议下一轮先试特征 A。Priority 1'"),
        ("big", "'- ' + ('超长' * 7000)"),
    ):
        c_rep = tmp_path / f"c_{tag}.cnt"
        s_rep = _make_counting_agent_stub(
            tmp_path,
            counter_path=c_rep,
            body_script=(
                f"if call_num == 1:\n"
                f"    out_text = '# 树\\n\\n' + {bad_line} + '\\n'\n"
                f"else:\n"
                f"    out_text = '# 树\\n\\n- 局部测量 0.73192（NOTES_REDACTED.md#L1）。\\n'\n"
            ),
        )
        monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(s_rep), "{last_message_path}"]))
        r_rep = run_u_local(fix["run_id"], output_dir=tmp_path / f"repair_ok/u_{tag}", state_root=fix["state_root"], expected_lane="live", tech_memory_mode="agent")
        assert r_rep["status"] == "ok" and _read_count(c_rep) == 2 and r_rep["agent_attempts_summary"]["repaired_ok"] is True

    # 3) Non-retryable gates (G2 leak, empty output, unavailable binary, and low budget < 60s) -> 1 attempt only!
    for tag, script_body, expected_code, timeout_s in (
        ("g2", 'out_text = "# 树\\n\\n- 泄露主账号 zhitaoz 与 /home/zengzhitao/secret\\n"', "agent_g2_rejected", 180.0),
        ("emp", 'out_text = ""', "agent_empty_output", 180.0),
        ("low", 'out_text = "# 树\\n\\n- 本轮公开榜为 0.99。\\n"', "agent_authority_rejected", 40.0),
    ):
        c_nr = tmp_path / f"c_{tag}.cnt"
        s_nr = _make_counting_agent_stub(tmp_path, counter_path=c_nr, body_script=script_body)
        monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(s_nr), "{last_message_path}"]))
        r_nr = run_u_local(
            fix["run_id"],
            output_dir=tmp_path / f"repair_ok/u_{tag}",
            state_root=fix["state_root"],
            expected_lane="live",
            tech_memory_mode="agent",
            agent_timeout_sec=timeout_s,
        )
        assert r_nr["status"] == "degraded" and r_nr["tech_memory_summary"]["fallback_reason_code"] == expected_code
        assert _read_count(c_nr) == 1

    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", "/nonexistent_binary_426_test {last_message_path}")
    r_unavail = run_u_local(fix["run_id"], output_dir=tmp_path / "repair_ok/u_unavail", state_root=fix["state_root"], expected_lane="live", tech_memory_mode="agent")
    assert r_unavail["status"] == "degraded" and r_unavail["tech_memory_summary"]["fallback_reason_code"] == "agent_unavailable"
    assert r_unavail["agent_attempts_summary"]["attempt_count"] == 1

    # 4) Tampered settlement section output by model MUST be rejected (duplicate settlement header / authority)!
    settlement = "## 本轮宿主机结算\n- 轮次 `r1`，标尺 `auc`。"
    tampered = "# 树\n\n## 本轮宿主机结算\n- 轮次 `r1`，伪造分数 0.999。\n\n- 正常正文。\n"
    assembled, err = assemble_agent_tree(tampered, settlement=settlement)
    assert err is None and assembled is not None
    from trajectory_ops.redactor import ChainRedactionContext

    v_err, v_rep = verify_agent_tree(
        assembled,
        settlement=settlement,
        context=ChainRedactionContext(lane="live", lane_salt="test-salt-1234", chain_root="chain-test"),
    )
    assert v_err == "agent_authority_rejected"
    assert v_rep["authority"]["duplicate_settlement_header"] is True


def test_preserve_entire_old_valid_generation_and_lock_wait_budget(tmp_path: Path, monkeypatch) -> None:
    fix = _build_v2_run_fixture(tmp_path)
    counter = tmp_path / "calls_pres.cnt"
    good_stub = _make_counting_agent_stub(tmp_path, counter_path=counter)
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(good_stub), "{last_message_path}"]))

    # First produce a valid generation in run_dir/u-local
    res1 = _ensure_v2_cand(fix, publish=True)
    assert res1["status"] == "ok" and res1["publish_result"]["ok"] is True
    run_u = fix["run_path"] / "u-local"
    gen1_dir = _u_payload(run_u)
    orig_report_bytes = (gen1_dir / "U_REPORT.json").read_bytes()
    orig_tree_bytes = (gen1_dir / "TREE_NEXT.md").read_bytes()

    # Now re-run direct agent failure onto run_u -> MUST preserve ENTIRE old valid generation (U_REPORT + TREE untouched!)
    bad_stub = _make_counting_agent_stub(
        tmp_path,
        counter_path=tmp_path / "calls_fail.cnt",
        body_script='out_text = ""',
    )
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(bad_stub), "{last_message_path}"]))
    fail_rep = run_u_local(
        fix["run_id"],
        output_dir=tmp_path / "cand_degraded",
        state_root=fix["state_root"],
        expected_lane="live",
        tech_memory_mode="agent",
        attempt_id=fix["attempt_id"],
        launch_cfg_digest=fix["launch_ctx"]["launch_cfg_digest"],
    )
    assert fail_rep["status"] == "degraded"
    # Publishing degraded candidate over existing valid run_dir/u-local MUST preserve entire old valid generation!
    pub_pres = publish_candidate_to_run_dir(
        tmp_path / "cand_degraded",
        run_dir=fix["run_path"],
        handoff_dir=fix["meta_dir"],
        state_root=fix["state_root"],
        launch_context=fix["launch_ctx"],
        exit_fact=fix["exit_fact"],
    )
    assert pub_pres["ok"] is True
    assert pub_pres["preserved_existing_generation"] is True
    assert _u_payload(run_u) == gen1_dir
    assert (gen1_dir / "U_REPORT.json").read_bytes() == orig_report_bytes
    assert (gen1_dir / "TREE_NEXT.md").read_bytes() == orig_tree_bytes

    # Lock wait counts toward outer total_budget_sec: hold gen_lock longer than total_budget_sec -> bounded exit!
    fix_b = _build_v2_run_fixture(tmp_path / "budget")
    fd = os.open(fix_b["gen_lock"], os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        t0 = time.monotonic()
        res_busy = _ensure_v2_cand(fix_b, blocking_timeout_sec=10.0, total_budget_sec=0.3)
        elapsed = time.monotonic() - t0
        assert elapsed < 2.0
        assert res_busy["lock_busy"] is True
        assert res_busy["status"] == "skipped_in_progress"
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def test_explicit_empty_v2_no_backfill_manifest_tamper_and_empty_certs_boundary(tmp_path: Path, monkeypatch) -> None:
    """Explicit empty v2 prior history never backfills older sibling; manifest tamper fails closed; empty CERTS.jsonl allowed only when total_certs==0."""
    frozen_man = tmp_path / "MEMORY_MERGE_MANIFEST.json"
    _write_json(frozen_man, {"schema": "memory-merge-manifest-v1", "sources": []})
    fix = _build_v2_run_fixture(
        tmp_path,
        explicit_prior_mode=True,
        prior_u_local_dirs=[],
        prior_sources=[],
        frozen_memory_manifest_path=frozen_man,
    )
    # Seed older sibling in lake for same competition
    older_id = "gen2-older-sib-000"
    _write_json(fix["state_root"] / older_id / "JUDGE.json", json.loads((fix["state_root"] / fix["run_id"] / "JUDGE.json").read_text()))
    _write_json(
        fix["state_root"] / older_id / "RUN.json",
        {
            "run_id": older_id,
            "run_path": str(tmp_path / "runs" / older_id),
            "phase": "sealed",
            "box_stopped": True,
            "writer_exited_at": 1796500000.0,
        },
    )
    old_u = fix["lake_root"] / "stage_b/u_local" / older_id
    old_u.mkdir(parents=True)
    _write_json(old_u / "U_REPORT.json", {"schema": "stage-b-u-local-v1", "status": "ok", "run_id": older_id, "lane": "live", "task": "kaggle"})
    (old_u / "TREE_NEXT.md").write_text("# Old Sibling Must Not Backfill\n", encoding="utf-8")

    counter = tmp_path / "calls_empty.cnt"
    prompts_dir = tmp_path / "prompts_empty"
    stub = _make_counting_agent_stub(tmp_path, counter_path=counter, prompt_dump_dir=prompts_dir)
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(stub), "{last_message_path}"]))

    cand_e = _ensure_v2_cand(fix, publish_run_dir=None)
    assert cand_e["status"] == "ok" and _read_count(counter) == 1
    assert "Old Sibling Must Not Backfill" not in (prompts_dir / "prompt_1.txt").read_text(encoding="utf-8")

    # Tampering frozen_memory_manifest_path MUST fail launch context validation!
    _write_json(frozen_man, {"schema": "memory-merge-manifest-v1", "sources": [{"source_id": "tampered"}]})
    cert_man_tamper = verify_u_local_candidate_certification(
        fix["candidate_dir"],
        run_id=fix["run_id"],
        state_root=fix["state_root"],
        expected_lane="live",
        launch_context=fix["launch_ctx"],
    )
    assert cert_man_tamper["ok"] is False
    assert any("frozen_memory_manifest_sha256_mismatch" in r for r in cert_man_tamper["reasons"])

    # Restore manifest, then verify legitimate 0-byte empty CERTS.jsonl (when total_certs==0) vs unexpected empty!
    _write_json(frozen_man, {"schema": "memory-merge-manifest-v1", "sources": []})
    cand_ep = _u_payload(fix["candidate_dir"])
    urep_p = cand_ep / "U_REPORT.json"
    certs_p = cand_ep / "CERTS.jsonl"
    orig_urep = json.loads(urep_p.read_text(encoding="utf-8"))
    # Empty CERTS.jsonl when total_certs > 0 -> rejected!
    certs_p.write_text("", encoding="utf-8")
    mod_rep = dict(orig_urep)
    mod_rep["certified_artifacts"] = dict(orig_urep["certified_artifacts"])
    mod_rep["certified_artifacts"]["CERTS.jsonl"] = {"sha256": sha256_file(certs_p), "bytes": 0}
    from trajectory_ops.common import canonical_json_bytes, sha256_bytes

    mod_rep["artifact_manifest_digest"] = sha256_bytes(canonical_json_bytes(mod_rep["certified_artifacts"]))
    _write_json(urep_p, mod_rep)
    cert_bad_empty = verify_u_local_candidate_certification(
        fix["candidate_dir"],
        run_id=fix["run_id"],
        state_root=fix["state_root"],
        expected_lane="live",
        launch_context=fix["launch_ctx"],
    )
    assert cert_bad_empty["ok"] is False and "unexpected_empty_certs_jsonl" in cert_bad_empty["reasons"]

    # When claims_summary.total_certs == 0, legitimate 0-byte CERTS.jsonl passes!
    mod_rep["claims_summary"] = dict(mod_rep["claims_summary"], total_certs=0)
    _write_json(urep_p, mod_rep)
    cert_ok_empty = verify_u_local_candidate_certification(
        fix["candidate_dir"],
        run_id=fix["run_id"],
        state_root=fix["state_root"],
        expected_lane="live",
        launch_context=fix["launch_ctx"],
    )
    assert cert_ok_empty["ok"] is True, cert_ok_empty["reasons"]


# ---------------------------------------------------------------------------
# 8. Code-Review Remediation Regression Tests (NEW-P0-1..4, NEW-P1-1..6, NEW-P2-4, BASE-P1-2)
# ---------------------------------------------------------------------------


def test_new_p0_1_missing_or_failed_exit_fact_blocks_without_legacy_fallback(tmp_path: Path, monkeypatch, capsys) -> None:
    """NEW-P0-1: Missing or failed same-attempt u_local_exit.json must never generate, project, or fall back to legacy."""
    fix = _build_v2_run_fixture(tmp_path / "missing_ef", write_exit_fact=False)
    counter = tmp_path / "calls_p01.cnt"
    stub = _make_counting_agent_stub(tmp_path, counter_path=counter)
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(stub), "{last_message_path}"]))

    # 0) Discovery classifies missing exit_fact as fail-closed v2_unauthorized!
    disc_n = discover_authorized_v2_launch_attempt(
        run_id=fix["run_id"],
        run_path=fix["run_path"],
        state_dir=fix["state_root"] / fix["run_id"],
        run_doc=json.loads((fix["state_root"] / fix["run_id"] / "RUN.json").read_text()),
        judge_doc=json.loads((fix["state_root"] / fix["run_id"] / "JUDGE.json").read_text()),
        lane="live",
    )
    assert disc_n["kind"] == "v2_unauthorized" and "missing_exit_fact" in disc_n["reasons"]

    # 1) Housekeeper with missing u_local_exit.json: 0 calls, no candidate, no lake, NO legacy fallback!
    hk = _run_v2_tick(fix)
    assert hk["status"] == "ok"
    assert hk["u_local_processed_count"] == 0
    assert _read_count(counter) == 0
    assert not fix["candidate_dir"].exists()
    assert not (fix["lake_root"] / "stage_b/u_local" / fix["run_id"]).exists()

    # 2) Direct coordinator with exit_fact=None -> blocked!
    res_none = _ensure_v2_cand(fix, exit_fact=None)
    assert res_none["status"] == "blocked"
    assert res_none["blocked_reason"] == "missing_exit_fact"
    assert _read_count(counter) == 0

    # 3) CLI u-local with --launch-context but missing --exit-fact -> rc=2!
    rc = cli_main(
        [
            "u-local",
            "--run-id",
            fix["run_id"],
            "--output-dir",
            str(fix["candidate_dir"]),
            "--state-root",
            str(fix["state_root"]),
            "--lane",
            "live",
            "--tech-memory-mode",
            "agent",
            "--launch-context",
            str(fix["launch_ctx_path"]),
            "--gen-lock",
            str(fix["gen_lock"]),
        ]
    )
    assert rc == 2
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "blocked"
    assert out["blocked_reason"] == "missing_exit_fact"
    assert _read_count(counter) == 0

    # 4) Failed exit_fact -> also blocked without legacy fallback!
    fix_fail = _build_v2_run_fixture(tmp_path / "failed_ef", exit_status="1", exit_fact_status="failed")
    hk_fail = _run_v2_tick(fix_fail)
    assert hk_fail["u_local_processed_count"] == 0
    assert _read_count(counter) == 0


def test_new_p0_2_explicit_prior_mode_never_falls_back_to_public_tree_and_cli_crosscheck(tmp_path: Path, capsys) -> None:
    """NEW-P0-2: explicit_prior_mode=True + brief-only prior + no frozen_tree never loads public-config/TREE.md; CLI rejects mismatch."""
    from trajectory_ops.agent_tree import load_prior_tree
    from trajectory_ops.redactor import ChainRedactionContext

    fix = _build_v2_run_fixture(tmp_path, explicit_prior_mode=True)
    pub_cfg = fix["run_path"] / "public-config"
    pub_cfg.mkdir(parents=True, exist_ok=True)
    (pub_cfg / "TREE.md").write_text("# Old Public Tree Must Never Load\n", encoding="utf-8")

    ruler = "ruler-v1-" + ("e" * 64)
    p_brief = tmp_path / "priors" / "brief_only" / "u-local"
    p_brief.mkdir(parents=True)
    _write_json(p_brief / "U_REPORT.json", {"run_id": "brief_only", "lane": "live", "task": "kaggle", "status": "ok", "semantic_ruler_id": ruler})
    (p_brief / "DEV_BRIEF_NEXT.md").write_text("# Brief Only\n", encoding="utf-8")
    (p_brief / "TREE_NEXT.md").write_text("# Unselected Same-Ruler Tree\n", encoding="utf-8")

    ctx = ChainRedactionContext(lane="live", lane_salt="salt-p02-test", chain_root="p02")
    tree, src = load_prior_tree(
        run_path=fix["run_path"],
        task="kaggle",
        state_root=fix["state_root"],
        prior_dirs=[p_brief],
        allowed_prior_roots=(tmp_path / "priors",),
        context=ctx,
        explicit_prior_mode=True,
        frozen_tree_path=None,
        expected_ruler_id=ruler,
    )
    assert tree is None and src is None

    # Explicit frozen_tree_path still loads cleanly!
    frozen_merged = tmp_path / "merged_memory" / "TREE.md"
    frozen_merged.parent.mkdir(parents=True, exist_ok=True)
    frozen_merged.write_text("# Frozen Merged Tree\n- `EXP-01` explicitly selected\n", encoding="utf-8")
    tree_ok, src_ok = load_prior_tree(
        run_path=fix["run_path"],
        task="kaggle",
        state_root=fix["state_root"],
        prior_dirs=[p_brief],
        allowed_prior_roots=(tmp_path / "priors",),
        context=ctx,
        explicit_prior_mode=True,
        frozen_tree_path=frozen_merged,
        expected_ruler_id=ruler,
    )
    assert src_ok == "frozen_tree_path" and tree_ok is not None and "EXP-01" in tree_ok

    # CLI flag conflict with launch_context["explicit_prior_mode"] == True -> rc=2 fail-closed!
    rc = cli_main(
        [
            "u-local",
            "--run-id",
            fix["run_id"],
            "--output-dir",
            str(fix["candidate_dir"]),
            "--state-root",
            str(fix["state_root"]),
            "--lane",
            "live",
            "--tech-memory-mode",
            "agent",
            "--launch-context",
            str(fix["launch_ctx_path"]),
            "--exit-fact",
            str(fix["exit_fact_path"]),
            "--gen-lock",
            str(fix["gen_lock"]),
            "--no-explicit-prior-mode",
        ]
    )
    assert rc == 2
    err_out = json.loads(capsys.readouterr().out)
    assert err_out["status"] == "blocked"
    assert "explicit_prior_mode" in str(err_out["blocked_reason"])

    # CLI flag conflict on --prior-u-local-dir -> rc=2 fail-closed!
    rc2 = cli_main(
        [
            "u-local",
            "--run-id",
            fix["run_id"],
            "--output-dir",
            str(fix["candidate_dir"]),
            "--state-root",
            str(fix["state_root"]),
            "--lane",
            "live",
            "--tech-memory-mode",
            "agent",
            "--launch-context",
            str(fix["launch_ctx_path"]),
            "--exit-fact",
            str(fix["exit_fact_path"]),
            "--gen-lock",
            str(fix["gen_lock"]),
            "--prior-u-local-dir",
            str(p_brief),
        ]
    )
    assert rc2 == 2
    err_out2 = json.loads(capsys.readouterr().out)
    assert err_out2["blocked_reason"] == "cli_launch_context_prior_dirs_mismatch"


def test_new_p0_3_late_reprojection_aborts_on_mid_commit_revocation_and_pending_cancelled(tmp_path: Path, monkeypatch) -> None:
    """NEW-P0-3: Late-receipt republish & CURRENT.json switch re-check single revocation authority & pending_cancelled inside publish lock."""
    import trajectory_ops.u_local as ul_mod

    # Case 1: Concurrent revocation happens AFTER resplice staging but BEFORE publish_candidate_to_run_dir commits CURRENT.json!
    fix = _build_v2_run_fixture(tmp_path / "rev_mid")
    counter = tmp_path / "calls_p03_a.cnt"
    stub = _make_counting_agent_stub(tmp_path, counter_path=counter)
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(stub), "{last_message_path}"]))

    cand = _ensure_v2_cand(fix, publish=True)
    assert cand["status"] == "ok" and cand["publish_result"]["ok"] is True
    run_u = fix["run_path"] / "u-local"
    gen1_dir = _u_payload(run_u)
    orig_current = (run_u / "CURRENT.json").read_bytes()

    _update_kaggle_public_lb(fix["state_root"], fix["run_path"], fix["run_id"], 0.845)
    orig_run_u_local = ul_mod.run_u_local

    def _revoke_right_after_staging(*args, **kwargs):
        res = orig_run_u_local(*args, **kwargs)
        revoke_post_run_publication(run_u, target="tree", reason="mid-reproj-revoke-secret")
        return res

    monkeypatch.setattr(ul_mod, "run_u_local", _revoke_right_after_staging)
    repub = _ensure_v2_cand(fix, publish=True)
    monkeypatch.setattr(ul_mod, "run_u_local", orig_run_u_local)
    assert repub["publish_result"]["ok"] is False
    assert repub["publish_result"]["revoked"] is True
    assert repub["publish_result"]["publish_pending"] is False
    assert (run_u / "CURRENT.json").read_bytes() == orig_current
    assert _u_payload(run_u) == gen1_dir
    assert read_publish_state(run_u)["tree_revoked"] is True

    # Case 2: pending_cancelled on run_dir/u-local blocks late-receipt republish cleanly (publish_pending=False)!
    fix2 = _build_v2_run_fixture(tmp_path / "pend_mid")
    counter2 = tmp_path / "calls_p03_b.cnt"
    stub2 = _make_counting_agent_stub(tmp_path, counter_path=counter2)
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(stub2), "{last_message_path}"]))
    res2 = _ensure_v2_cand(fix2, publish=True)
    assert res2["status"] == "ok" and res2["publish_result"]["ok"] is True
    run_u2 = fix2["run_path"] / "u-local"
    orig_cur2 = (run_u2 / "CURRENT.json").read_bytes()
    revoke_post_run_publication(run_u2, target="pending", reason="cancel-reproj-target")
    _update_kaggle_public_lb(fix2["state_root"], fix2["run_path"], fix2["run_id"], 0.848)
    repub2 = _ensure_v2_cand(fix2, publish=True)
    assert repub2["status"] == "blocked" and repub2["blocked_reason"] == "publish_pending_cancelled"
    assert repub2["publish_pending"] is False and repub2["publish_result"]["publish_pending"] is False
    assert (run_u2 / "CURRENT.json").read_bytes() == orig_cur2


def test_new_p0_4_u_local_publish_recomputes_prior_digest_checks_revocation_and_generation_id(tmp_path: Path, monkeypatch, capsys) -> None:
    """NEW-P0-4: Standalone u-local-publish rejects same-path prior mutation, prior revocation, & wrong generation_id."""
    p1 = tmp_path / "priors" / "r1" / "u-local"
    p1.mkdir(parents=True)
    _write_json(p1 / "U_REPORT.json", {"schema": "stage-b-u-local-v1", "status": "ok", "run_id": "r1", "lane": "live", "task": "kaggle"})
    orig_prior_tree = "# Prior R1 Original\n- fact A\n"
    (p1 / "TREE_NEXT.md").write_text(orig_prior_tree, encoding="utf-8")

    fix = _build_v2_run_fixture(
        tmp_path,
        prior_u_local_dirs=[p1],
        prior_sources=[{"source_id": "r1", "parts": ["tree"], "u_local_dir": str(p1)}],
    )
    counter = tmp_path / "calls_p04.cnt"
    stub = _make_counting_agent_stub(tmp_path, counter_path=counter)
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(stub), "{last_message_path}"]))

    cand = _ensure_v2_cand(fix, allowed_prior_roots=[tmp_path / "priors"], publish_run_dir=None)
    assert cand["status"] == "ok" and _read_count(counter) == 1
    gen_id = cand["generation_id"]

    def _pub_argv(*extra: str) -> list[str]:
        return [
            "u-local-publish",
            "--candidate-dir", str(fix["candidate_dir"]),
            "--launch-context", str(fix["launch_ctx_path"]),
            "--exit-fact", str(fix["exit_fact_path"]),
            "--state-root", str(fix["state_root"]),
            "--run-dir", str(fix["run_path"]),
            "--handoff-dir", str(fix["meta_dir"]),
            "--allowed-prior-root", str(tmp_path / "priors"),
            *extra,
        ]

    # 1) Same-path replacement of prior TREE_NEXT.md -> CLI u-local-publish MUST return needs_regeneration!
    (p1 / "TREE_NEXT.md").write_text("# Prior R1 REPLACED IN PLACE\n- mutated\n", encoding="utf-8")
    assert cli_main(_pub_argv("--expected-generation-id", gen_id)) == 2
    out_drift = json.loads(capsys.readouterr().out)
    assert out_drift["ok"] is False and out_drift["needs_regeneration"] is True and out_drift["status"] == "needs_regeneration"
    assert not (fix["run_path"] / "u-local").exists()
    assert not (fix["meta_dir"] / "tree_next_handoff.json").exists()

    # 2) Restore prior content, then revoke prior source -> also needs_regeneration!
    (p1 / "TREE_NEXT.md").write_text(orig_prior_tree, encoding="utf-8")
    revoke_post_run_publication(p1, target="tree", reason="prior-revoked")
    assert cli_main(_pub_argv()) == 2
    assert json.loads(capsys.readouterr().out)["needs_regeneration"] is True

    # 3) Remove revocation, pass mismatched --expected-generation-id -> rejected!
    (p1 / "PUBLISH_STATE.json").unlink()
    (p1 / "REVOCATION_LEDGER.jsonl").unlink()
    assert cli_main(_pub_argv("--expected-generation-id", "att-wrong:0000000000000000")) == 2
    out_gid = json.loads(capsys.readouterr().out)
    assert out_gid["error_code"] == "generation_id_mismatch" and out_gid["needs_regeneration"] is True

    # 4) Valid standalone recovery with matching --expected-generation-id -> succeeds with 0 additional model calls!
    assert cli_main(_pub_argv("--expected-generation-id", gen_id)) == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["ok"] is True and out_ok["publish_authorized"] is True and out_ok["generation_id"] == gen_id
    assert _read_count(counter) == 1


def test_new_p1_1_shared_budget_lock_wait_and_busy_timeout_publish_pending(tmp_path: Path) -> None:
    """NEW-P1-1: CLI --gen-lock-timeout-sec defaults to None (shares total_budget - reserve); timeout yields publish_pending=True."""
    from trajectory_ops.cli import build_parser

    parsed = build_parser().parse_args(["u-local", "--run-id", "r1", "--output-dir", "/tmp/o"])
    assert parsed.gen_lock_timeout_sec is None

    fix = _build_v2_run_fixture(tmp_path)
    counter = tmp_path / "calls_p11.cnt"
    stub = _make_counting_agent_stub(tmp_path, counter_path=counter)
    agent_cmd = shlex.join([sys.executable, str(stub), "{last_message_path}"])
    iso_home = tmp_path / "home"
    iso_home.mkdir()
    env = _subprocess_env(iso_home, agent_cmd)

    base_cmd = _run_hook_cli_cmd(fix, total_budget_sec=None, gen_lock_timeout_sec=None)

    # 1) Busy timeout: hold gen_lock longer than total_budget - 10s reserve -> explicit busy_timeout + publish_pending=True!
    fd = os.open(fix["gen_lock"], os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        t0 = time.monotonic()
        proc_busy = subprocess.run(
            [*base_cmd, "--total-budget-sec", "10.4"],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        elapsed = time.monotonic() - t0
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    assert elapsed < 4.0
    assert proc_busy.returncode == 2
    busy_doc = json.loads(proc_busy.stdout)
    assert busy_doc["lock_busy"] is True
    assert busy_doc["status"] == "skipped_in_progress"
    assert busy_doc["publish_result"]["status"] == "busy_timeout"
    assert busy_doc["publish_result"]["publish_pending"] is True
    assert busy_doc["publish_result"]["error_code"] == "gen_lock_busy_timeout"

    # 2) Real lock held briefly (0.6s) while total_budget_sec=14.0 (4s lock wait available) -> waits & succeeds!
    holder_script = tmp_path / "hold_lock.py"
    holder_script.write_text(
        f"import fcntl, os, time\n"
        f"fd = os.open({str(fix['gen_lock'])!r}, os.O_CREAT | os.O_RDWR, 0o600)\n"
        f"fcntl.flock(fd, fcntl.LOCK_EX)\n"
        f"print('LOCKED', flush=True)\n"
        f"time.sleep(0.6)\n"
        f"fcntl.flock(fd, fcntl.LOCK_UN)\n"
        f"os.close(fd)\n",
        encoding="utf-8",
    )
    p_hold = subprocess.Popen([sys.executable, "-B", str(holder_script)], stdout=subprocess.PIPE, text=True)
    assert p_hold.stdout is not None and p_hold.stdout.readline().strip() == "LOCKED"
    proc_ok = subprocess.run(
        [*base_cmd, "--total-budget-sec", "14.0"],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    p_hold.wait(timeout=5)
    assert proc_ok.returncode == 0, proc_ok.stderr + proc_ok.stdout
    ok_doc = json.loads(proc_ok.stdout)
    assert ok_doc["status"] == "ok" and ok_doc["publish_result"]["ok"] is True


def test_new_p1_2_v2_never_bypasses_certification_via_already_complete(tmp_path: Path, monkeypatch) -> None:
    """NEW-P1-2: Tampering DEV_BRIEF_NEXT.md, bundle member, or attempt_id in run_dir/u-local is always caught by certification."""
    fix = _build_v2_run_fixture(tmp_path)
    counter = tmp_path / "calls_p12.cnt"
    stub = _make_counting_agent_stub(tmp_path, counter_path=counter)
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(stub), "{last_message_path}"]))

    res = _ensure_v2_cand(fix, publish=True)
    assert res["status"] == "ok" and res["publish_result"]["ok"] is True and _read_count(counter) == 1
    run_u = fix["run_path"] / "u-local"
    gen_p = _u_payload(run_u)
    orig_brief = (gen_p / "DEV_BRIEF_NEXT.md").read_bytes()
    orig_notes = (gen_p / "readonly_notes_bundle/NOTES_REDACTED.md").read_bytes()
    orig_urep = (gen_p / "U_REPORT.json").read_bytes()

    # 1) Tamper DEV_BRIEF_NEXT.md -> certification fails AND Housekeeper does NOT treat as already_complete!
    (gen_p / "DEV_BRIEF_NEXT.md").write_text("# TAMPERED BRIEF\n", encoding="utf-8")
    hk2 = _run_v2_tick(fix, dry_run=True)
    assert hk2["u_local_planned"][0]["action"] == "would_recover_v2_publish"
    (gen_p / "DEV_BRIEF_NEXT.md").write_bytes(orig_brief)

    # 2) Tamper readonly_notes_bundle member -> caught!
    (gen_p / "readonly_notes_bundle/NOTES_REDACTED.md").write_text("# TAMPERED BUNDLE\n", encoding="utf-8")
    hk3 = _run_v2_tick(fix, dry_run=True)
    assert hk3["u_local_planned"][0]["action"] == "would_recover_v2_publish"
    (gen_p / "readonly_notes_bundle/NOTES_REDACTED.md").write_bytes(orig_notes)

    # 3) Mismatched attempt_id in U_REPORT.json -> caught!
    rep_doc = json.loads(orig_urep.decode("utf-8"))
    rep_doc["attempt_id"] = "att-stale-wrong"
    _write_json(gen_p / "U_REPORT.json", rep_doc)
    hk4 = _run_v2_tick(fix, dry_run=True)
    assert hk4["u_local_planned"][0]["action"] == "would_recover_v2_publish"
    (gen_p / "U_REPORT.json").write_bytes(orig_urep)
    assert _run_v2_tick(fix)["u_local_processed_count"] == 0
    assert _read_count(counter) == 1


def test_new_p1_3_dry_run_never_mutates_lake_revocation_state_or_latest(tmp_path: Path, monkeypatch) -> None:
    """NEW-P1-3: dry_run=True writes ZERO files (no lake u-local, no PUBLISH_STATE, no LATEST, no CURRENT mutation)."""
    fix = _build_v2_run_fixture(tmp_path)
    counter = tmp_path / "calls_p13.cnt"
    stub = _make_counting_agent_stub(tmp_path, counter_path=counter)
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(stub), "{last_message_path}"]))

    _ensure_v2_cand(fix, publish=True)
    run_u = fix["run_path"] / "u-local"
    orig_cur = (run_u / "CURRENT.json").read_bytes()
    revoke_post_run_publication(run_u, target="tree", reason="dry-run-must-not-sync")
    orig_ps = (run_u / "PUBLISH_STATE.json").read_bytes()

    dry_res = _run_v2_tick(fix, dry_run=True)
    assert dry_res["status"] == "ok"
    assert not (fix["lake_root"] / "stage_b/u_local").exists()
    assert not (fix["lake_root"] / "HOUSEKEEPER_STATUS.json").exists()
    assert (run_u / "CURRENT.json").read_bytes() == orig_cur
    assert (run_u / "PUBLISH_STATE.json").read_bytes() == orig_ps


def test_new_p1_4_generation_protocol_unknown_blocks_and_legacy_routes_to_quiescence(tmp_path: Path, monkeypatch) -> None:
    """NEW-P1-4: unknown/missing generation_protocol fails closed; legacy routes to legacy quiescence with zero parallel v2 gen."""
    # 1) unknown and missing generation_protocol -> fail closed, 0 model calls, NO legacy fallback!
    for proto_val in ("unknown", None):
        sub = tmp_path / f"proto_{proto_val or 'missing'}"
        fix = _build_v2_run_fixture(sub, generation_protocol=proto_val)
        counter = sub / "calls.cnt"
        stub = _make_counting_agent_stub(sub, counter_path=counter)
        monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(stub), "{last_message_path}"]))

        hk = _run_v2_tick(fix)
        assert hk["u_local_processed_count"] == 0
        assert _read_count(counter) == 0
        assert not fix["candidate_dir"].exists()
        assert not (fix["lake_root"] / "stage_b/u_local" / fix["run_id"]).exists()

    # 2) generation_protocol="legacy" -> v2_legacy_cli -> legacy quiescence (360s window), NEVER generates v2 candidate!
    sub_leg = tmp_path / "proto_legacy"
    fix_leg = _build_v2_run_fixture(sub_leg, generation_protocol="legacy")
    (fix_leg["meta_dir"] / "post_run_hook.py").write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    rdoc_l = json.loads((fix_leg["state_root"] / fix_leg["run_id"] / "RUN.json").read_text())
    jdoc_l = json.loads((fix_leg["state_root"] / fix_leg["run_id"] / "JUDGE.json").read_text())
    disc_l = discover_authorized_v2_launch_attempt(
        run_id=fix_leg["run_id"],
        run_path=fix_leg["run_path"],
        state_dir=fix_leg["state_root"] / fix_leg["run_id"],
        run_doc=rdoc_l,
        judge_doc=jdoc_l,
        lane="live",
    )
    assert disc_l["kind"] == "v2_legacy_cli"

    hk_early = _run_v2_tick(fix_leg, now_epoch=float(rdoc_l["writer_exited_at"]) + 60.0)
    assert hk_early["u_local_processed"][0]["status"] == "skipped_legacy_hook_active"
    assert not fix_leg["candidate_dir"].exists()


def test_new_p1_5_assets_revoked_projection_recomputes_certification_and_preserves_lineage(tmp_path: Path, monkeypatch) -> None:
    """NEW-P1-5: Assets-disabled projection recomputes certified_artifacts/generation_id, keeps writable state out of generations/."""
    fix = _build_v2_run_fixture(tmp_path, save_assets=True)
    counter = tmp_path / "calls_p15.cnt"
    stub = _make_counting_agent_stub(tmp_path, counter_path=counter)
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(stub), "{last_message_path}"]))

    cand = _ensure_v2_cand(fix)
    assert cand["status"] == "ok" and _read_count(counter) == 1
    secret_asset_reason = "do-not-copy-asset-revoke-reason-p15"
    revoke_post_run_publication(fix["candidate_dir"], target="assets", reason=secret_asset_reason)

    pub = publish_candidate_to_run_dir(
        fix["candidate_dir"],
        run_dir=fix["run_path"],
        handoff_dir=fix["meta_dir"],
        state_root=fix["state_root"],
        launch_context=fix["launch_ctx"],
        exit_fact=fix["exit_fact"],
    )
    assert pub["ok"] is True and pub["publish_authorized"] is True and pub["save_assets"] is False
    assert pub["assets_status"] == "revoked"
    run_u = fix["run_path"] / "u-local"
    assert list_selectable_reusable_assets(run_u)["selectable"] is False
    assert not (run_u / "PUBLISH_STATE.json").exists()  # Never copies raw source reason across dirs!
    run_gen_p = _u_payload(run_u)
    assert not (run_gen_p / "PUBLISH_STATE.json").exists()
    run_rep = json.loads((run_gen_p / "U_REPORT.json").read_text(encoding="utf-8"))
    assert run_rep["assets_projected_disabled"] is True
    assert run_rep["source_generation_id"] == cand["generation_id"]
    assert run_rep["source_artifact_manifest_digest"] == cand["artifact_manifest_digest"]
    assert run_rep["generation_id"] != cand["generation_id"]

    # Projected run_dir/u-local MUST pass full 3-group certification with expected_save_assets=False!
    cert_run = verify_u_local_candidate_certification(
        run_u,
        run_id=fix["run_id"],
        state_root=fix["state_root"],
        expected_lane="live",
        expected_task="kaggle",
        launch_context=fix["launch_ctx"],
        exit_fact=fix["exit_fact"],
        expected_prior_sources_digest=cand["prior_sources_digest"],
        expected_external_receipt_digest=cand["external_receipt_digest"],
        expected_save_assets=False,
        require_v2=True,
        require_exit_fact=True,
    )
    assert cert_run["ok"] is True, cert_run["reasons"]
    assert not (fix["lake_root"] / "stage_b/u_local" / fix["run_id"]).exists()
    assert _read_count(counter) == 1


def test_new_p1_6_late_receipt_before_first_lake_adoption_resplices_zero_model(tmp_path: Path, monkeypatch) -> None:
    """NEW-P1-6: Hook publishes gen1 at R1 -> late score R2 arrives -> authorized republish resplices 0-model into gen2 while gen1 stays immutable."""
    fix = _build_v2_run_fixture(tmp_path)
    counter = tmp_path / "calls_p16.cnt"
    stub = _make_counting_agent_stub(tmp_path, counter_path=counter)
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(stub), "{last_message_path}"]))

    # 1) Hook generates & publishes gen1 at R1 (1 model call)
    cand = _ensure_v2_cand(fix, publish=True)
    assert cand["status"] == "ok" and _read_count(counter) == 1
    run_u = fix["run_path"] / "u-local"
    gen1_dir = _u_payload(run_u)
    gen1_tree_orig = (gen1_dir / "TREE_NEXT.md").read_bytes()

    # 2) Late score R2 arrives -> re-invoking authorized entrypoint resplices 0-model into immutable gen2!
    _update_kaggle_public_lb(fix["state_root"], fix["run_path"], fix["run_id"], 0.846)
    repub = _ensure_v2_cand(fix, publish=True)
    assert repub["status"] == "ok" and repub["publish_result"]["ok"] is True
    assert _read_count(counter) == 1  # ZERO additional model calls!
    gen2_dir = _u_payload(run_u)
    assert gen2_dir != gen1_dir
    assert (gen1_dir / "TREE_NEXT.md").read_bytes() == gen1_tree_orig
    gen2_tree = (gen2_dir / "TREE_NEXT.md").read_text(encoding="utf-8")
    gen2_rep = json.loads((gen2_dir / "U_REPORT.json").read_text(encoding="utf-8"))
    assert "0.846" in gen2_tree
    assert "局部测量 0.73192" in gen2_tree
    assert gen2_rep["settlement_reprojected"] is True
    assert gen2_rep["reprojection_kind"] == "host_settlement_resplice_zero_model"


def test_new_p2_4_second_late_receipt_after_flip_preserves_stale_and_historical_tree(tmp_path: Path, monkeypatch) -> None:
    """NEW-P2-4: Second late receipt after a conclusion flip keeps stale_needs_refinement, original body_sig, & HISTORICAL_PRE_FLIP_TREE.md."""
    fix = _build_v2_run_fixture(tmp_path)
    counter = tmp_path / "calls_p24.cnt"
    stub = _make_counting_agent_stub(
        tmp_path,
        counter_path=counter,
        body_script='out_text = "# 经验树\\n\\n- 原始提炼正文：特征组合 X 在本地提升显著（NOTES_REDACTED.md#L1）。\\n"',
    )
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(stub), "{last_message_path}"]))

    # Initial publish: promote (0.84 > 0.81)
    _update_kaggle_public_lb(fix["state_root"], fix["run_path"], fix["run_id"], 0.84, t0_lb_score=0.81)
    res1 = _ensure_v2_cand(fix, publish=True)
    assert res1["status"] == "ok" and res1["publish_result"]["ok"] is True and _read_count(counter) == 1
    run_u = fix["run_path"] / "u-local"
    orig_body_sig = json.loads((_u_payload(run_u) / "U_REPORT.json").read_text(encoding="utf-8"))["body_promotion_signature"]
    assert orig_body_sig["action"] == "promote"

    # 1st late receipt: flips promote -> pending_calibration (0.70 < 0.81), strips conflicting body & Housekeeper emits Step 3b alert!
    _update_kaggle_public_lb(fix["state_root"], fix["run_path"], fix["run_id"], 0.70, t0_lb_score=0.81)
    res2 = _ensure_v2_cand(fix, publish=True)
    assert res2["status"] == "ok" and res2["publish_result"]["ok"] is True and _read_count(counter) == 1
    hk2 = _run_v2_tick(fix)
    assert hk2["ruler_alerts_emitted_count"] >= 1
    assert any(a["reason"] == "local_vs_lb_divergence" for a in hk2["ruler_alerts"])
    gen2_dir = _u_payload(run_u)
    tree2 = (gen2_dir / "TREE_NEXT.md").read_text(encoding="utf-8")
    assert "保留原 T0" in tree2 and "0.7" in tree2 and "原始提炼正文" not in tree2
    hist_bytes_after_flip1 = (gen2_dir / "HISTORICAL_PRE_FLIP_TREE.md").read_bytes()
    assert "原始提炼正文" in hist_bytes_after_flip1.decode("utf-8")

    # 2nd late receipt: score updates 0.70 -> 0.71 (still pending_calibration, still awaiting fresh refinement!)
    _update_kaggle_public_lb(fix["state_root"], fix["run_path"], fix["run_id"], 0.71, t0_lb_score=0.81)
    res3 = _ensure_v2_cand(fix, publish=True)
    assert res3["status"] == "ok" and res3["publish_result"]["ok"] is True
    assert _read_count(counter) == 1  # Still 0 extra model calls!
    gen3_dir = _u_payload(run_u)
    assert gen3_dir != gen2_dir
    rep3 = json.loads((gen3_dir / "U_REPORT.json").read_text(encoding="utf-8"))
    tree3 = (gen3_dir / "TREE_NEXT.md").read_text(encoding="utf-8")
    assert rep3["body_status"] == "stale_needs_refinement"
    assert rep3["needs_body_refinement"] is True
    assert rep3["reprojection_kind"] == "conclusion_flip_host_settlement_only"
    assert rep3["body_promotion_signature"] == orig_body_sig
    assert rep3["settlement_promotion_signature"]["action"] == "pending_calibration"
    assert rep3["historical_pre_flip_tree_preserved"] is True
    assert (gen3_dir / "HISTORICAL_PRE_FLIP_TREE.md").read_bytes() == hist_bytes_after_flip1
    assert "0.71" in tree3
    assert "原始提炼正文" not in tree3


def test_base_p1_2_real_docker_mount_map_distinguishes_successor_handoff_vs_active_body(tmp_path: Path, monkeypatch) -> None:
    """BASE-P1-2: Successor container mounting <old_run>/u-local/generations/<gen1>/... does not protect old_run; mounting <old_run>/work still protects it; late republish leaves gen1 immutable."""
    from trajectory_ops.auto_housekeeper import discover_active_protected_run_ids

    fix = _build_v2_run_fixture(tmp_path)
    counter = tmp_path / "calls_bp12.cnt"
    stub = _make_counting_agent_stub(tmp_path, counter_path=counter)
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(stub), "{last_message_path}"]))

    _update_kaggle_public_lb(fix["state_root"], fix["run_path"], fix["run_id"], 0.84, t0_lb_score=0.81)
    _ensure_v2_cand(fix, publish=True)
    assert _read_count(counter) == 1
    run_u = fix["run_path"] / "u-local"
    gen1_dir = _u_payload(run_u)
    orig_gen1_tree = (gen1_dir / "TREE_NEXT.md").read_bytes()

    # 1) Active body mount (<run_path>/work) MUST still protect old_run!
    prot_body = discover_active_protected_run_ids(
        state_root=fix["state_root"],
        transport=FakeWorkerTransport(
            running_by_host={"gpu16": {"gen2-other-worker"}},
            mounts_by_host={"gpu16": {"gen2-other-worker": {str(fix["run_path"] / "work")}}},
        ),
        worker_hosts=("gpu16",),
        lane_filter="live",
        process_inspector=lambda: [],
    )
    assert fix["run_id"] in prot_body["protected_run_ids"]
    assert "active_worker_container_mount" in prot_body["protection_reasons"][fix["run_id"]]

    # 2) Successor container mounting ONLY <old_run>/u-local/... MUST NOT protect old_run!
    successor_tx = FakeWorkerTransport(
        running_by_host={"gpu16": {"gen2-successor-box"}},
        mounts_by_host={
            "gpu16": {
                "gen2-successor-box": {
                    str(gen1_dir / "TREE_NEXT.md"),
                    str(gen1_dir / "DEV_BRIEF_NEXT.md"),
                }
            }
        },
    )
    prot_handoff = discover_active_protected_run_ids(
        state_root=fix["state_root"],
        transport=successor_tx,
        worker_hosts=("gpu16",),
        lane_filter="live",
        process_inspector=lambda: [],
    )
    assert fix["run_id"] not in prot_handoff["protected_run_ids"]

    # 3) Late score causes divergence (0.84 -> 0.70): authorized republish creates immutable gen2 without mutating gen1!
    _update_kaggle_public_lb(fix["state_root"], fix["run_path"], fix["run_id"], 0.70, t0_lb_score=0.81)
    repub = _ensure_v2_cand(fix, publish=True)
    assert repub["status"] == "ok" and repub["publish_result"]["ok"] is True
    assert _read_count(counter) == 1
    assert (gen1_dir / "TREE_NEXT.md").read_bytes() == orig_gen1_tree
    gen2_dir = _u_payload(run_u)
    assert gen2_dir != gen1_dir and "0.7" in (gen2_dir / "TREE_NEXT.md").read_text(encoding="utf-8")

    # Housekeeper emits Step 3b divergence alert cleanly reading gen2 via CURRENT.json!
    hk2 = _run_v2_tick(fix, transport=successor_tx)
    assert hk2["status"] == "ok" and hk2["ruler_alerts_emitted_count"] >= 1
    assert any(a["reason"] == "local_vs_lb_divergence" for a in hk2["ruler_alerts"])
    assert _run_v2_tick(fix, transport=successor_tx)["u_local_processed_count"] == 0


def test_item431_current_pointer_fail_closed_and_legacy_readonly_compat(tmp_path: Path) -> None:
    """Item #431 v2 §5 / P1-1: Legacy flat u-local without CURRENT.json stays readable; corrupt CURRENT.json NEVER falls back to flat files."""
    from trajectory_ops.agent_tree import load_prior_tree
    from trajectory_ops.memory_merge import merge_memory_from_paths
    from trajectory_ops.redactor import ChainRedactionContext

    ruler = "ruler-v1-" + ("c" * 64)
    legacy_u = tmp_path / "runs" / "legacy-run" / "u-local"
    legacy_u.mkdir(parents=True)
    _write_json(legacy_u / "U_REPORT.json", {"run_id": "legacy-run", "lane": "live", "task": "kaggle", "status": "ok", "semantic_ruler_id": ruler})
    _write_json(legacy_u / "PUBLISH_META.json", {"run_id": "legacy-run", "publish_authorized": True})
    (legacy_u / "TREE_NEXT.md").write_text("# Legacy Flat Tree\n- old fact\n", encoding="utf-8")
    (legacy_u / "DEV_BRIEF_NEXT.md").write_text("# Legacy Brief\n", encoding="utf-8")

    # 1) Without CURRENT.json: legacy flat layout is readable read-only!
    res_leg = resolve_u_local_generation(legacy_u)
    assert res_leg["ok"] is True and res_leg["layout"] == "legacy_flat" and Path(res_leg["payload_dir"]) == legacy_u
    insp_leg = inspect_u_local_publication(legacy_u, check_tree_auth=True)
    assert insp_leg["parts"]["tree"]["available"] is True and insp_leg["parts"]["brief"]["available"] is True

    # 2) Corrupt CURRENT.json alongside those exact flat files: MUST fail closed across ALL readers (ZERO fallback to flat tree/brief!)
    (legacy_u / "CURRENT.json").write_text("{CORRUPT_POINTER", encoding="utf-8")
    res_bad = resolve_u_local_generation(legacy_u)
    assert res_bad["ok"] is False and res_bad["error_code"] == "invalid_current_pointer"
    insp_bad = inspect_u_local_publication(legacy_u, check_tree_auth=True)
    assert insp_bad["ok"] is False and insp_bad["parts"]["tree"]["available"] is False and insp_bad["parts"]["brief"]["available"] is False
    assert list_selectable_reusable_assets(legacy_u)["selectable"] is False

    ctx = ChainRedactionContext(lane="live", lane_salt="salt-431-ptr", chain_root="431")
    prior_t, prior_src = load_prior_tree(
        run_path=tmp_path / "runs" / "next-run",
        task="kaggle",
        state_root=tmp_path / "state",
        prior_dirs=[legacy_u],
        allowed_prior_roots=(tmp_path / "runs",),
        context=ctx,
        explicit_prior_mode=False,
        expected_ruler_id=ruler,
    )
    assert prior_t is None and prior_src is None

    merge_bad = merge_memory_from_paths(
        [{"source_id": "run:legacy-run", "run_id": "legacy-run", "u_local_dir": str(legacy_u), "parts": ["tree", "brief"]}],
        expected_lane="live",
        expected_task="kaggle",
        expected_ruler_id=ruler,
        allowed_source_roots=(tmp_path / "runs",),
    )
    assert merge_bad["status"] == "blocked" and "source_current_pointer_invalid" in str(merge_bad["blocked_reason"])


def test_f4_f8_assets_revoke_repeated_late_receipts_zero_model_and_hook_lock_busy(tmp_path: Path, monkeypatch) -> None:
    """F4+F8 regression: assets-only revoke must not loop-delegate or burn LLM on repeated late receipts, and hook lock_busy must report skipped_in_progress."""
    import stat

    fix = _build_v2_run_fixture(tmp_path / "f4f8", save_assets=True)
    run_u = fix["run_path"] / "u-local"
    counter = tmp_path / "calls.txt"
    stub = _make_counting_agent_stub(tmp_path, counter_path=counter)
    agent_cmd = shlex.join([sys.executable, "-B", str(stub), "{last_message_path}"])
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", agent_cmd)
    monkeypatch.setenv("TRAJECTORY_OPS_TECH_MEMORY_MODE", "agent")
    meta_dir = fix["meta_dir"]

    def _write_hook(script_text: str) -> Path:
        hp = meta_dir / "post_run_hook.py"
        hp.write_text(script_text, encoding="utf-8")
        hp.chmod(hp.stat().st_mode | stat.S_IXUSR)
        return hp

    # Initial authorized publish (1 model call, save_assets=True)
    p1 = _ensure_v2_cand(fix, publish=True)
    assert p1["status"] == "ok" and p1["publish_result"]["ok"] is True
    assert _read_count(counter) == 1
    assert list_selectable_reusable_assets(run_u)["selectable"] is True
    gen1_id = resolve_u_local_generation(run_u)["generation_id"]

    # Wire an authorized hook that runs the real CLI u-local --publish-run-dir (mirroring Board's hook).
    cli_cmd = _run_hook_cli_cmd(fix, gen_lock_timeout_sec=0.0)
    real_hook = (
        f"#!{sys.executable}\n"
        "import os, subprocess, sys\n"
        f"env = dict(os.environ); env['PYTHONPATH'] = {str(REPO_ROOT)!r}; env['TRAJECTORY_OPS_AGENT_CMD'] = {agent_cmd!r}\n"
        f"p = subprocess.run({cli_cmd!r}, env=env, capture_output=True, text=True)\n"
        "if p.stdout.strip(): print(p.stdout.strip())\n"
        "sys.exit(p.returncode)\n"
    )
    _write_hook(real_hook)

    # F4-a: Revoke assets ONLY -> without any new receipt, Housekeeper MUST NOT delegate or re-run!
    rev = revoke_post_run_publication(run_u, target="assets", reason="f4_assets_only")
    assert rev["ok"] is True and list_selectable_reusable_assets(run_u)["selectable"] is False
    hk_idle = _run_v2_tick(fix)
    assert hk_idle["u_local_processed_count"] == 0 and hk_idle["u_local_reprojected_count"] == 0
    assert _read_count(counter) == 1

    # F8: Under a new receipt, if the hook returns rc=0 with lock_busy (no refresh), Housekeeper MUST report skipped_in_progress, NOT ok!
    _update_kaggle_public_lb(fix["state_root"], fix["run_path"], fix["run_id"], 0.845, t0_lb_score=0.81)
    _write_hook(
        f"#!{sys.executable}\n"
        "import json; print(json.dumps({'status': 'skipped_in_progress', 'lock_busy': True}))\n"
    )
    hk_busy = _run_v2_tick(fix)
    assert hk_busy["u_local_reprojected_count"] == 0
    assert any(p.get("status") == "skipped_in_progress" and not p.get("reprojected") for p in hk_busy["u_local_processed"])
    assert resolve_u_local_generation(run_u)["generation_id"] == gen1_id

    # F4-b + F8 recovery: Restore real hook -> late receipt #1 republishes gen2 with 0 model calls and strips assets (no resurrection).
    _write_hook(real_hook)
    hk_late1 = _run_v2_tick(fix)
    assert hk_late1["u_local_reprojected_count"] == 1
    assert any(p.get("status") == "ok" and p.get("reprojected") is True for p in hk_late1["u_local_processed"])
    gen2_id = resolve_u_local_generation(run_u)["generation_id"]
    assert gen2_id != gen1_id
    assert _read_count(counter) == 1
    assert json.loads((_u_payload(run_u) / "U_REPORT.json").read_text(encoding="utf-8"))["save_assets_enabled"] is False
    assert list_selectable_reusable_assets(run_u)["selectable"] is False
    assert _run_v2_tick(fix)["u_local_processed_count"] == 0

    # F4-c: Second late receipt (0.845 -> 0.848) MUST ALSO succeed with 0 extra model calls and still keep assets revoked!
    _update_kaggle_public_lb(fix["state_root"], fix["run_path"], fix["run_id"], 0.848, t0_lb_score=0.81)
    hk_late2 = _run_v2_tick(fix)
    assert hk_late2["u_local_reprojected_count"] == 1
    assert any(p.get("status") == "ok" and p.get("reprojected") is True for p in hk_late2["u_local_processed"])
    gen3_id = resolve_u_local_generation(run_u)["generation_id"]
    assert gen3_id != gen2_id
    assert _read_count(counter) == 1
    assert json.loads((_u_payload(run_u) / "U_REPORT.json").read_text(encoding="utf-8"))["save_assets_enabled"] is False
    assert list_selectable_reusable_assets(run_u)["selectable"] is False
    assert _run_v2_tick(fix)["u_local_processed_count"] == 0



