"""Unit tests for Gen 2 async Pi 1.8.0 extensions, vision defaults, and EvalQueue cutoff fix."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_ops._host import write_object
from integrations.gen2_thin.assets import Assets
from integrations.gen2_thin.cli import call
from integrations.gen2_thin.eval_queue import EvalQueue
from integrations.gen2_thin.executor import (
    ASYNC_RUNTIME_EXTENSION,
    ASYNC_SUBAGENT_EXTENSION,
    DEFAULT_RUNTIME_EXTENSIONS,
    HEADLESS_COMPACTION_EXTENSION,
    LEGACY_SUBAGENT_EXTENSION,
    OUTPUT_TRUNCATION_EXTENSION,
    Pi,
    is_vision_capable_model,
    opening,
)
from integrations.gen2_thin.model_relay import serve
from integrations.gen2_thin.platform import Submissions
from integrations.gen2_thin.progress import ProgressTracker
from integrations.gen2_thin.runner import Runner
from integrations.gen2_thin.service import Host, HostSocket
from scripts.gen2_run import (
    resolve_runtime_extensions,
    resolve_subagent_config,
    resolve_vision,
    stage_extensions,
)


def _wait_for(pred, timeout=8.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError("condition timed out")


def test_eval_queue_latest_start_allows_late_research_submit_and_exposes_intake_status(tmp_path):
    run = tmp_path / "run"
    work = run / "work"
    private = tmp_path / "private"
    work.mkdir(parents=True)
    private.mkdir()
    (work / "model.py").write_text("x = 1\n", encoding="utf-8")

    now = time.time()
    # 400s before research_end with 600s seal_buffer (and 840s total stage timeout):
    # old buggy formula (research_end - 840) rejected this; fixed formula (research_end - 30) admits it!
    research_end = now + 400.0
    submission_end = research_end + 600.0
    score_cmd = lambda *_: [sys.executable, "-c", 'print(\'{"dev_score": 0.875}\')']
    delivery_cmd = lambda *_: [sys.executable, "-c", 'print(\'{"delivery_ready": true}\')']

    queue = EvalQueue(
        private / "host",
        work,
        ("S_state", 5, 42),
        research_end,
        [("score", 600, score_cmd), ("delivery", 240, delivery_cmd)],
        concurrency=2,
        submission_end=submission_end,
        eval_intake_margin=30.0,
    )
    try:
        assert queue.latest_start == pytest.approx(research_end - 30.0, abs=0.01)
        assert queue.drain_deadline == pytest.approx(submission_end - 30.0, abs=0.01)

        intake_now = queue.intake_status(now)
        assert intake_now["eval_intake_open"] is True
        assert intake_now["eval_intake_closes_at"] == pytest.approx(research_end - 30.0, abs=0.01)
        assert 365 <= intake_now["eval_intake_closes_in_sec"] <= 375

        # Submission at research_end - 400s succeeds
        res = queue.submit({"artifact": "model.py", "entry": "model.py", "note": "late-submit"})
        assert res["state"] == "queued"
        _wait_for(lambda: queue.status(res["eval_id"])["state"] == "scored")
        assert queue.status(res["eval_id"])["dev_score"] == 0.875

        # Host status, BOARD_SUMMARY.json, LIVE_STATUS.json, and eval.list expose intake & sanitized evals
        catalog = tmp_path / "catalog.json"
        write_object(catalog, {"models": [], "datasets": []})
        subs = Submissions(private, queue, research_end, submission_end, fixture=True)
        host = Host(
            run, private, queue, subs, Assets(private, "gpu16", {}, catalog),
            research_end, 1, submission_end=submission_end,
        )
        host.heartbeat()
        board_doc = json.loads((run / "BOARD_SUMMARY.json").read_text(encoding="utf-8"))
        assert board_doc["eval_intake_open"] is True
        assert board_doc["eval_intake_closes_at"] == pytest.approx(research_end - 30.0, abs=0.01)
        assert isinstance(board_doc["eval_intake_closes_in_sec"], int) and board_doc["eval_intake_closes_in_sec"] > 300

        tracker = ProgressTracker(run, private)
        tracker.poll(host.status(), eval_rows=queue.rows())
        live_doc = json.loads((run / "LIVE_STATUS.json").read_text(encoding="utf-8"))
        assert live_doc["eval_intake_open"] is True
        assert live_doc["eval_intake_closes_at"] == pytest.approx(research_end - 30.0, abs=0.01)
        assert live_doc["eval_intake_closes_in_sec"] > 300

        with tempfile.TemporaryDirectory(prefix="g2q-", dir="/tmp") as sdir:
            sock = Path(sdir) / "host.sock"
            with serve(HostSocket(sock, host)):
                rpc_status = call("status", {}, sock)
                assert rpc_status["eval_intake_open"] is True
                assert rpc_status["eval_intake_closes_in_sec"] > 300

                listed = call("eval.list", {}, sock)
                assert listed["ok"] is True and len(listed["evals"]) == 1
                assert listed["evals"][0]["id"] == res["eval_id"]
                assert listed["evals"][0]["dev_score"] == 0.875
                assert "identity" not in listed["evals"][0]
    finally:
        queue.close()


def test_eval_queue_rejects_after_intake_margin_and_respects_tight_submission_end(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "model.py").write_text("x = 2\n", encoding="utf-8")

    now = time.time()
    # 10s before research_end with 30s intake margin -> intake already closed!
    q_closed = EvalQueue(
        tmp_path / "h1",
        work,
        ("S_state", 5, 42),
        now + 10.0,
        [("score", 600, lambda *_: ["true"])],
        submission_end=now + 610.0,
        eval_intake_margin=30.0,
    )
    try:
        assert q_closed.intake_status(now)["eval_intake_open"] is False
        assert q_closed.intake_status(now)["eval_intake_closes_in_sec"] == 0
        with pytest.raises(ValueError, match="latest eval start has passed"):
            q_closed.submit({"artifact": "model.py", "entry": "model.py"})
    finally:
        q_closed.close()

    # Tight seal_buffer (40s): submission_end - 90.0 caps latest_start earlier than research_end - 30.0
    q_tight = EvalQueue(
        tmp_path / "h2",
        work,
        ("S_state", 5, 42),
        now + 200.0,
        [("score", 600, lambda *_: ["true"])],
        submission_end=now + 240.0,
        eval_intake_margin=30.0,
    )
    try:
        assert q_tight.latest_start == pytest.approx((now + 240.0) - 90.0, abs=0.01)
    finally:
        q_tight.close()


def test_runner_seal_drains_inflight_final_eval_inside_seal_buffer(tmp_path):
    run = tmp_path / "run-drain"
    work = run / "work"
    private = tmp_path / "private-drain"
    (work / ".pi/sessions").mkdir(parents=True)
    (private / "host").mkdir(parents=True)
    (work / "model.py").write_text("v = 2\n", encoding="utf-8")

    now = time.time()
    # research_end is 1.2s away, submission_end is 120s away (seal_buffer ~119s)
    research_end = now + 1.2
    submission_end = now + 120.0

    # Scorer takes 1.8s -> finishes AFTER research_end, well inside seal_buffer (submission_end - 30s)!
    score_cmd = lambda *_: [sys.executable, "-c", "import time; time.sleep(1.8); print('{\"dev_score\": 0.941}')"]
    delivery_cmd = lambda *_: [sys.executable, "-c", 'print(\'{"delivery_ready": true}\')']

    queue = EvalQueue(
        private / "host",
        work,
        ("S_state", 5, 42),
        research_end,
        [("score", 30, score_cmd), ("delivery", 10, delivery_cmd)],
        concurrency=1,
        submission_end=submission_end,
        eval_intake_margin=0.0,
    )
    t0 = queue.artifacts.capture(work, {"artifact": "model.py", "entry": "model.py"}, ("S_state", 5, 42), float("inf"))
    t0.update(dev_score=None, delivery={"baseline": "frozen_t0"})

    # Submit candidate while intake is open (before research_end)
    (work / "model.py").write_text("v = 3\n", encoding="utf-8")
    submitted = queue.submit({"artifact": "model.py", "entry": "model.py", "note": "final-sprint"})
    assert submitted["state"] == "queued"

    write_object(private / "RUN.json", {
        "run_id": "run-drain",
        "run_path": str(run),
        "host": "gpu16",
        "image_id": "sha256:test",
        "session_id": "sess-drain",
        "research_end": research_end,
        "submission_end": submission_end,
        "direction": 1,
        "box_stopped": True,
        "phase": "starting",
        "t0": t0,
    })

    catalog = tmp_path / "catalog.json"
    write_object(catalog, {"models": [], "datasets": []})
    subs = Submissions(private, queue, research_end, submission_end, fixture=True)
    host = Host(
        run, private, queue, subs, Assets(private, "gpu16", {}, catalog),
        research_end, 1, submission_end=submission_end,
    )

    class FakeProc:
        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            pass

    class FakeDocker:
        image = "gen2-dev:full"
        image_profile = "full"
        cuda_source = None

        def worker_user(self):
            return (1000, 1000)

        def resolve_python_env(self):
            return Path("/python-env")

        def stage_scratch(self, _run_id):
            s = tmp_path / "scratch"
            s.mkdir(exist_ok=True)
            return s

        def create(self, *_a, **_kw):
            return "a" * 64

        def attach(self, _c, _log):
            return FakeProc()

        def stop(self, _c):
            return "not_running"

        def remove(self, _c):
            pass

        def active_jobs(self, _c):
            return []

    args = SimpleNamespace(gpu=False, gpus=1, gpu_index=None, gpu_indices=None, owner_pid=1,
                           crash_limit=1, limits=None, final_slots=1)
    pi = Pi("gpt-6.2-astra", "openai-responses", 272000, 16384, True)
    runner = Runner(host, FakeDocker(), "traffic", pi, tmp_path / "socks", lambda: True, args, {})

    receipt = runner.run(t0)
    assert receipt["reason"] == "best_delivery_checked_development"
    assert receipt["refs"] == [submitted["eval_id"]]
    assert receipt["dev_score"] == pytest.approx(0.941)
    assert queue.status(submitted["eval_id"])["state"] == "scored"


@pytest.mark.parametrize("model_id", [
    "gpt-6.2-astra",
    "gpt-6.2-sol",
    "gpt-6-luna",
    "gpt-5.4",
    "gpt-4o",
    "claude-sonnet-4-5",
    "gemini-2.5-pro",
    "openai/gpt-6.2-astra",
])
def test_vision_input_default_for_vision_capable_models_in_both_modes(model_id, tmp_path):
    assert is_vision_capable_model(model_id) is True

    for mode in ("live", "replay"):
        args_default = SimpleNamespace(mode=mode, vision=None)
        assert resolve_vision(args_default, {"model": model_id, "image_tokens_upper": 0}, None) is True

        # --no-vision explicitly disables vision input
        args_disabled = SimpleNamespace(mode=mode, vision=False)
        assert resolve_vision(args_disabled, {"model": model_id, "image_tokens_upper": 2048}, None) is False

    # Main + subagent both get ["text", "image"] in models.json when enabled, ["text"] when disabled
    pub_on = tmp_path / f"pub-on-{model_id.replace('/', '_')}"
    pub_on.mkdir()
    pi_on = Pi(model_id, "openai-responses", 200000, 16384, True, extra_models=("gpt-6.2-sol",), subagent_model="gpt-6.2-sol")
    pi_on.configure(pub_on, "# Opening\n")
    doc_on = json.loads((pub_on / "models.json").read_text(encoding="utf-8"))
    for entry in doc_on["providers"]["gen2"]["models"]:
        assert entry["input"] == ["text", "image"]

    pub_off = tmp_path / f"pub-off-{model_id.replace('/', '_')}"
    pub_off.mkdir()
    pi_off = Pi(model_id, "openai-responses", 200000, 16384, False, extra_models=("gpt-6.2-sol",), subagent_model="gpt-6.2-sol")
    pi_off.configure(pub_off, "# Opening\n")
    doc_off = json.loads((pub_off / "models.json").read_text(encoding="utf-8"))
    for entry in doc_off["providers"]["gen2"]["models"]:
        assert entry["input"] == ["text"]


def test_non_vision_model_defaults_false_unless_subagent_or_flag_enables():
    args_replay = SimpleNamespace(mode="replay", vision=None)
    assert is_vision_capable_model("gen2-fixture") is False
    assert is_vision_capable_model("deepseek-r1") is False
    assert resolve_vision(args_replay, {"model": "gen2-fixture", "image_tokens_upper": 0}, None) is False
    assert resolve_vision(args_replay, {"model": "gen2-fixture", "image_tokens_upper": 0}, None, subagent_model="gpt-6.2-sol") is True
    assert resolve_vision(SimpleNamespace(mode="replay", vision=True), {"model": "gen2-fixture", "image_tokens_upper": 0}, None) is True


def test_extensions_staged_readonly_and_wired_in_pi_argv_and_opening(tmp_path):
    rt_exts = resolve_runtime_extensions()
    assert rt_exts == DEFAULT_RUNTIME_EXTENSIONS
    for p in (*rt_exts, ASYNC_SUBAGENT_EXTENSION):
        assert Path(p).is_file(), f"missing extension file: {p}"

    args_sub = SimpleNamespace(no_subagent=False, subagent_model="gpt-6.2-sol", subagent_thinking="high",
                               thinking="high", subagent_name="sol-worker")
    sub_m, sub_t, extra_m, sub_exts = resolve_subagent_config(args_sub, {})
    assert sub_m == "gpt-6.2-sol" and sub_t == "high" and extra_m == ("gpt-6.2-sol",)
    assert sub_exts == (ASYNC_SUBAGENT_EXTENSION,)

    run_dir = tmp_path / "run-ext"
    run_dir.mkdir()
    ext_dir, container_exts = stage_extensions((*rt_exts, *sub_exts), run_dir)
    assert ext_dir is not None and ext_dir.is_dir()
    assert (ext_dir.stat().st_mode & 0o222) == 0
    assert container_exts == (
        "/inputs/pi-extensions/async-runtime.ts",
        "/inputs/pi-extensions/output-truncation.ts",
        "/inputs/pi-extensions/headless-compaction.ts",
        "/inputs/pi-extensions/async-subagent.ts",
    )
    for fname in ("async-runtime.ts", "output-truncation.ts", "headless-compaction.ts", "async-subagent.ts"):
        staged = ext_dir / fname
        assert staged.is_file()
        assert (staged.stat().st_mode & 0o222) == 0

    # Resume staging is idempotent even when public-extensions is read-only
    ext_dir2, container_exts2 = stage_extensions((*rt_exts, *sub_exts), run_dir)
    assert ext_dir2 == ext_dir and container_exts2 == container_exts

    pi = Pi(
        "gpt-6.2-astra",
        "openai-responses",
        272000,
        32768,
        True,
        thinking="high",
        extra_models=("gpt-6.2-sol",),
        extensions=container_exts,
        subagent_model="gpt-6.2-sol",
        subagent_thinking="high",
        subagent_name="sol-worker",
    )
    argv = pi.argv("sess-async")
    assert "--no-extensions" in argv
    for ext in container_exts:
        assert ext in argv
    tools = set(argv[argv.index("--tools") + 1].split(","))
    assert {
        "read", "bash", "edit", "write", "find", "grep", "ls",
        "subagent_start", "subagent_status", "subagent_send", "subagent_stop",
        "bg_start", "bg_status", "bg_stop",
    }.issubset(tools)
    assert "subagent" not in tools

    # Legacy curated subagent still maps cleanly if explicitly configured
    pi_legacy = Pi("gpt-6.2-astra", "openai-responses", 272000, 32768, True, extensions=(LEGACY_SUBAGENT_EXTENSION,))
    legacy_tools = set(pi_legacy.argv("sess-leg")[pi_legacy.argv("sess-leg").index("--tools") + 1].split(","))
    assert "subagent" in legacy_tools

    prompt = opening(
        rules="# Rules",
        deadline=time.time() + 3600,
        has_tree=False,
        has_platform=False,
        artifact="candidate",
        entry="replay.py",
        subagent_info=("sol-worker", "gpt-6.2-sol"),
        has_async_runtime=True,
    )
    assert "subagent_start" in prompt and "subagent_send" in prompt and "isolate_workdir" in prompt
    assert "bg_start" in prompt and "pushed automatically" in prompt
