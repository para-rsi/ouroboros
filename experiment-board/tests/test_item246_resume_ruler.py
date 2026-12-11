import json
import subprocess

import pytest

from tests.test_launcher import _build_fixture_env


@pytest.fixture
def resume_target(tmp_path):
    fixture = _build_fixture_env(tmp_path)
    board = fixture["mgr"]
    run_id = "gen2-ntl-review-180e"
    run_dir = board.kaggle_output_root / run_id
    snapshot = run_dir / "_host_snapshot/scripts/gen2_run.py"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text("import argparse\np = argparse.ArgumentParser()\np.add_argument('--resume', action='store_true')\n")
    private = board.gen2_state_dir / run_id
    private.mkdir()
    (private / "RUN.json").write_text(json.dumps({
        "run_id": run_id, "run_path": str(run_dir), "host": "gpu03", "phase": "research",
        "writer_exited_at": 1796000000.0, "box_stopped": True, "session_id": "resume-1",
        "host_snapshot": {"snapshot_path": str(snapshot.parent.parent)},
    }))
    (private / "JUDGE.json").write_text(json.dumps({"task": "kaggle", "kaggle": {"competition": "name-that-llm"}}))
    (private / "LAUNCH_POLICY.json").write_text(json.dumps({
        "worker": "gpu03", "auth_mode": "subscription", "image_profile": "full", "thinking": "high",
        "gpu": True, "gpus": 1, "gpu_indices": [5], "egress": {}, "search_env_file": None, "platform": False,
    }))
    payload = {"line": "kaggle", "target_id": "kaggle:name-that-llm",
               "overrides": {"start_mode": "resume", "resume_run_id": run_id}}
    return board, snapshot, payload, fixture["machines"]


def test_board_requires_current_ruler_before_dispatch_and_rechecks_at_start(resume_target, monkeypatch):
    board, snapshot, payload, machines = resume_target
    original_runner = board._runner
    output = {'ok': False, 'error': 'resume_t0_ruler_mismatch: seed T0 0.478878 differs from expected 0.691732'}
    commands = []

    def runner(cmd, **kwargs):
        commands.append(cmd)
        if "--check-resume-ruler" in cmd:
            assert cmd[2] == str(board.kaggle_repo_dir / "scripts/gen2_run.py")
            assert cmd[4] == str(snapshot.parents[2])
            return subprocess.CompletedProcess(cmd, 0 if output["ok"] else 1, json.dumps(output), "")
        return original_runner(cmd, **kwargs)

    monkeypatch.setattr(board, "_runner", runner)
    result, error, status = board.preflight(payload, machines=machines, cockpit_available=True)
    assert result is None and status == 409 and error.startswith("resume_ruler_check_failed:resume_t0_ruler_mismatch")
    assert all(str(snapshot) not in cmd for cmd in commands)

    output.update(ok=True, use_frozen_snapshot=True)
    result, error, status = board.preflight(payload, machines=machines, cockpit_available=True)
    assert status == 200 and error is None and result["can_start"] is True
    assert str(snapshot) in result["command_preview"]["argv"]
    output["ok"] = False
    _, error, status = board.start_run({"plan_id": result["plan_id"], "plan_hash": result["plan_hash"], "allow_warnings": True})
    assert status == 409 and error.startswith("resume_ruler_check_failed:resume_t0_ruler_mismatch")
    assert not any(cmd[0] == "systemd-run" for cmd in commands)


def test_board_routes_scored_anchor_greenfield_to_current_host(resume_target, monkeypatch):
    board, snapshot, payload, machines = resume_target
    monkeypatch.setattr(board, "_check_kaggle_resume_ruler", lambda *_args: (False, None))
    result, error, status = board.preflight(payload, machines=machines, cockpit_available=True)
    assert status == 200 and error is None and result["can_start"] is True
    argv = result["command_preview"]["argv"]
    assert str(board.kaggle_repo_dir / "scripts/gen2_run.py") in argv
    assert str(snapshot) not in argv
