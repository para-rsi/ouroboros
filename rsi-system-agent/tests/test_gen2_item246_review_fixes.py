"""Regressions for the Item 246 post-release cross-review."""

from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from test_gen2_thin_ops import fixture_task
from integrations.gen2_ops._host import write_object
from integrations.gen2_ops.companion_smoke import read_safetensors
from integrations.gen2_ops.kaggle_account import _create_dataset_once
from integrations.gen2_thin import cli
from integrations.gen2_thin.board import publish_board
from integrations.gen2_thin.runner import select
from integrations.gen2_thin.service import Host
from integrations.gen2_ops import kaggle_runtime, run_preflight
from scripts import gen2_run


def _resume_fixture(tmp_path, score, saved_score, *, greenfield=False):
    binding = fixture_task(tmp_path, kind="type_c", direction="maximize")
    lock = json.loads(binding.lock.path.read_text())
    if score is not None:
        lock["t0_baseline"] = {"dev_score": score}
    write_object(binding.lock.path, lock)
    run = tmp_path / "gen2-resume"
    snapshot = run / "_host_snapshot/scripts/gen2_run.py"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text("raise AssertionError('old snapshot executed')\n")
    state_root = tmp_path / "state"
    private = state_root / run.name
    private.mkdir(mode=0o700, parents=True)
    anchor = {"t0_dev_score": saved_score, "work_startpoint_isolated": greenfield}
    seed = {"id": "seed", "identity": {"sha256": "seed"}, "dev_score": None if greenfield else saved_score}
    state = {"run_path": str(run), "t0": seed, "evaluation_anchor": anchor,
             "baseline_source": str(tmp_path / "original-skeleton")}
    write_object(private / "RUN.json", state)
    write_object(private / "JUDGE.json", {"task": "kaggle", "kaggle": asdict(binding.task)})
    binding.root.chmod(0o700)
    return run, state_root, state


def _main_args(monkeypatch, run, state_root):
    monkeypatch.delenv("GEN2_FROZEN_SNAPSHOT_ACTIVE", raising=False)
    monkeypatch.setattr(sys, "argv", ["gen2_run.py", "--task", "kaggle", "--mode", "live",
                                    "--run-dir", str(run), "--state-root", str(state_root),
                                    "--frozen-snapshot", "--resume"])


def test_resume_rejects_frozen_stale_ruler_before_exec(tmp_path, monkeypatch, capsys):
    run, state_root, state = _resume_fixture(tmp_path, 0.6917317562067563, 0.47887816617245205)
    _main_args(monkeypatch, run, state_root)
    monkeypatch.setattr(gen2_run.os, "execve", lambda *_: pytest.fail("stale snapshot was dispatched"))
    with pytest.raises(SystemExit) as raised:
        gen2_run.main()
    assert raised.value.code == 1
    assert "resume_t0_ruler_mismatch" in capsys.readouterr().err

    # An inconsistent anchor also blocks a run whose ordinary seed score is correct.
    state["t0"]["dev_score"] = 0.6917317562067563
    write_object(state_root / run.name / "RUN.json", state)
    with pytest.raises(ValueError, match="evaluation anchor"):
        gen2_run.check_resume_ruler(run, state_root)
    state["evaluation_anchor"]["t0_dev_score"] = state["t0"]["dev_score"]
    write_object(state_root / run.name / "RUN.json", state)
    assert gen2_run.check_resume_ruler(run, state_root) is True


def test_greenfield_resume_restores_frozen_seed_and_judges_against_anchor(tmp_path, monkeypatch):
    run, state_root, state = _resume_fixture(tmp_path, 0.610667, 0.610667, greenfield=True)
    _main_args(monkeypatch, run, state_root)
    monkeypatch.setattr(gen2_run.os, "execve", lambda *_: pytest.fail("old runner would promote against the seed"))
    resumed = []
    monkeypatch.setattr(gen2_run, "run", lambda args: resumed.append(args.resume))
    gen2_run.main()
    assert resumed == [True]

    seed_path, isolated = gen2_run._enforce_kaggle_greenfield_seed({"mode": "resume"}, None, existing=state)
    assert isolated is True
    assert seed_path == Path(state["baseline_source"])
    t0 = {**state["t0"], "evaluation_anchor": state["evaluation_anchor"]}
    assert t0["dev_score"] is None
    private = state_root / run.name
    (private / "host").mkdir()
    candidate = {"id": "v1", "state": "scored", "identity": {"sha256": "candidate"},
                 "dev_score": 0.601333, "delivery": {"delivery_ready": True}}
    host = SimpleNamespace(evals=SimpleNamespace(rows=lambda: [candidate]), public_scores=lambda: {},
                           direction=1, private=private, run=run)
    seal = select(host, t0, "kaggle", top_k=2)
    assert seal["t0_dev_score"] == 0.610667 and seal["beats_t0"] is False
    assert seal["refs"] == ["seed"]
    candidate["dev_score"] = 0.620
    seal = select(host, t0, "kaggle", top_k=2)
    assert seal["beats_t0"] is True and seal["refs"] == ["v1"]


def test_resume_with_unscored_anchor_keeps_candidate_without_claiming_a_win(tmp_path):
    run, state_root, state = _resume_fixture(tmp_path, None, None, greenfield=True)
    assert gen2_run.check_resume_ruler(run, state_root) is False
    private = state_root / run.name
    (private / "host").mkdir()
    candidate = {"id": "v1", "state": "scored", "dev_score": 0.601333, "delivery": {"delivery_ready": True},
                 "identity": {"sha256": "candidate"}}
    host = SimpleNamespace(evals=SimpleNamespace(rows=lambda: [candidate]), public_scores=lambda: {},
                           direction=1, private=private, run=run)
    seal = select(host, {**state["t0"], "evaluation_anchor": state["evaluation_anchor"]}, "kaggle")
    assert seal["refs"] == ["v1"] and seal["t0_dev_score"] is None and seal["beats_t0"] is False


def test_historical_reconcile_reads_existing_submission_with_legacy_lock(tmp_path, monkeypatch):
    local = tmp_path / "nvme"
    original = fixture_task(tmp_path, kind="type_c", direction="maximize").task
    task = replace(original, t0_dev_score=0.702021)
    with pytest.raises(ValueError, match="t0_baseline.dev_score"):
        task.binding(validate_private=lambda p: p, local=local)
    # Keep the real frozen contract validation and change only the test machine's NVMe root.
    binding = type(task).binding
    monkeypatch.setattr(type(task), "binding", lambda self, **kwargs: binding(self, local=local, **kwargs))
    monkeypatch.setattr(kaggle_runtime, "gpu16_only", lambda: None)
    run = tmp_path / "run"
    run.mkdir()
    state_root = tmp_path / "state"
    private = state_root / "historic-00a8"
    items = private / "kaggle-outbox/items"
    items.mkdir(parents=True)
    private.chmod(0o700)
    task_root = Path(task.validation_root)
    task_root.chmod(0o700)
    write_object(private / "JUDGE.json", {"task": "kaggle", "kaggle": asdict(task), "platform": {}})
    write_object(private / "LAUNCH_POLICY.json", {"platform": True})
    write_object(private / "RUN.json", {"phase": "sealed", "writer_exited_at": 1, "box_stopped": True,
                                         "research_end": 2, "submission_end": 3, "direction": 1, "run_path": str(run)})
    publish_board(private / "BOARD_SUMMARY.json", {"phase": "sealed", "eval_queue": {}})
    write_object(items / "mid.json", {"id": "mid", "candidate_id": "v1", "account": "approved-test",
                                      "artifact_sha": "artifact", "phase": "score_wait", "action": "mid",
                                      "submit_attempted": True, "ref": "already-submitted"})
    calls = []

    def call(operation, row):
        calls.append((operation, row["ref"]))
        return {"status": "scored", "ref": row["ref"], "public_score": 0.740}

    monkeypatch.setattr(kaggle_runtime, "kaggle_platform", lambda *_a, **_kw: SimpleNamespace(
        resolved_owner=lambda _account: "approved-test", call=call))
    receipt = gen2_run.reconcile_platform(private.name, SimpleNamespace(state_root=state_root, tree_writeback=None))
    assert calls == [("score", "already-submitted")]
    assert receipt["public_lb_verified"]["score"] == 0.740


@pytest.mark.parametrize(("dtype", "shape", "size", "expected_error"), [
    ("F32", [2], 4, "data size does not match"),
    ("F32", [2], 8, None),
    ("F32", [], 4, None),
    ("F4", [2], 1, None),
    ("F4", [1], 1, "data size does not match"),
    ("UNKNOWN", [1], 4, "invalid safetensors dtype or shape"),
    ("F32", [True], 4, "invalid safetensors dtype or shape"),
])
def test_companion_smoke_checks_tensor_size(tmp_path, dtype, shape, size, expected_error):
    weights = tmp_path / "model.safetensors"
    header = json.dumps({"vector": {"dtype": dtype, "shape": shape, "data_offsets": [0, size]}}).encode()
    weights.write_bytes(len(header).to_bytes(8, "little") + header + bytes(size))
    if expected_error:
        with pytest.raises(ValueError, match=expected_error):
            read_safetensors(weights)
    else:
        read_safetensors(weights)


@pytest.mark.parametrize("path", [".cache", "models/.cache", "models/.huggingface", "models/subdir/.git"])
def test_dataset_create_rejects_assets_ignored_by_sdk(tmp_path, path):
    asset = tmp_path / path / "weights.bin"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"model")
    api = SimpleNamespace(dataset_create_new=lambda *_a, **_kw: pytest.fail("upload was attempted"))
    assert _create_dataset_once(api, {"dataset_dir": str(tmp_path)}, None) == {
        "rejection": "type_c_bundle_rejected", "public_detail": "type_c_hidden_companion_asset",
    }


def test_platform_verified_is_identical_for_eval_status_both_status_views_and_seal(tmp_path, monkeypatch, capsys):
    run, private = tmp_path / "run", tmp_path / "private"
    run.mkdir()
    (private / "host").mkdir(parents=True)
    row = {"id": "v1", "state": "scored", "dev_score": 0.731, "proxy_score": None,
           "delivery": {"static_check": "passed", "platform_verified": False}, "identity": {"sha256": "v1"}}
    platform = {"public_lb_pending": [], "public_lb_verified": {"ref": "verified-1", "score": 0.740}}
    evals = SimpleNamespace(status=lambda _cid: row, rows=lambda: [row])
    submit = SimpleNamespace(bridge=SimpleNamespace(public_results=lambda: {"v1": platform}), status=lambda: {"jobs": []})
    host = Host(run, private, evals, submit, SimpleNamespace(mounts=lambda: {}), 150, 1, submission_end=160, clock=lambda: 100)
    monkeypatch.setattr(cli, "call", lambda op, data, **_kwargs: host.dispatch(op, data))
    for score in (platform["public_lb_verified"], None):
        platform["public_lb_verified"] = score
        expected = score is not None
        response = host.dispatch("eval.status", {"id": "v1"})
        assert response["delivery"]["platform_verified"] is expected
        for argv in (["status"], ["status", "--full"]):
            assert cli.main(argv) == 0
            status = json.loads(capsys.readouterr().out)
            assert status["dev_champion"]["delivery"]["platform_verified"] is expected
        seal = select(host, {"id": "t0", "identity": {"sha256": "t0"}, "dev_score": 0.700}, "kaggle")
        assert seal["delivery"]["platform_verified"] is expected
        assert json.loads((run / "FINAL_SELECTION_RECEIPT.json").read_text())["delivery"] == seal["delivery"]
        if expected:
            assert seal["public_lb"]["public_lb_verified"]["score"] == 0.740
    assert row["delivery"]["platform_verified"] is False


@pytest.mark.parametrize("failure_role", ["primary", "borrow"])
@pytest.mark.parametrize("failure_phase", ["create", "start"])
def test_turn0_timeouts_remove_preallocated_name(tmp_path, monkeypatch, failure_role, failure_phase):
    current = {}
    removed = []

    class Docker:
        ssh = ()

        def __init__(self, role):
            self.role = role

        def create(self, name, *_args, **_kwargs):
            assert name.startswith(f"rsi-turn0-{self.role}-")
            self.name = name
            current[name] = "created"
            if (self.role, "create") == (failure_role, failure_phase):
                raise subprocess.TimeoutExpired("docker create", 60)
            return "docker-id"

        def read(self, command, **_kwargs):
            assert command == ("docker", "start", "-a", "docker-id")
            current[self.name] = "running"
            if (self.role, "start") == (failure_role, failure_phase):
                raise subprocess.TimeoutExpired("docker start", 95)
            return subprocess.CompletedProcess(command, 0, '{"ok":true}\n', "")

        def stop(self, name):
            assert name == self.name
            return "not_running"

        def remove(self, name):
            current.pop(name)
            removed.append(self.role)
            return True

    primary, borrow = Docker("primary"), Docker("borrow")
    monkeypatch.setattr(run_preflight, "LOCAL", tmp_path)
    monkeypatch.setattr(run_preflight, "Docker", lambda *_a, **_kw: primary)
    monkeypatch.setattr(run_preflight, "verify_worker_image", lambda *_a, **_kw: "sha:test")
    monkeypatch.setattr(run_preflight, "GpuJobRunner", lambda *_a, **_kw: SimpleNamespace(
        _make_docker=lambda _worker: borrow,
        _create_ephemeral_container=lambda docker, *, container_name, **kwargs: docker.create(container_name)))
    args = SimpleNamespace(worker="gpu16", image="test", image_profile="full", python_env=None, image_manifest=None,
                           _turn0_plan={"python": "3.11"}, _turn0_mounts={})
    with pytest.raises(subprocess.TimeoutExpired):
        gen2_run.run_turn0_smoke(args)
    assert current == {}
    assert removed == (["primary", "borrow"] if failure_role == "borrow" else ["primary"])
    assert not list(tmp_path.glob("gen2-turn0-*"))
