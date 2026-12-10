"""Tests for multi-host multi-GPU dynamic borrow concurrency (gpu_borrow_max_concurrent_jobs)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_thin._gpu import GpuLedger
from integrations.gen2_thin.executor import opening
from integrations.gen2_thin.gpu_runner import GpuJobRunner, RawGpuCard
from integrations.gen2_thin.profile import parse_profile, validate_resume_policy
import scripts.gen2_run as gen2_run


def _empty_card(host: str, index: int, uuid: str, *, total_mib: int = 81920) -> RawGpuCard:
    return RawGpuCard(
        host=host,
        index=index,
        uuid=uuid,
        model="NVIDIA A100-SXM4-80GB",
        total_mib=total_mib,
        used_mib=0,
        free_mib=total_mib,
        util_pct=0,
        processes=(),
        apps_known=True,
    )


class _BarrierFakeDocker:
    """Fake Docker holding containers open until release_ev is set to verify true parallel execution."""

    def __init__(self, host: str, started_ev_list: list[threading.Event], release_ev: threading.Event, lock: threading.Lock, active_log: list[tuple[str, str]]):
        self.host = host
        self.image = "gen2-dev:full"
        self.image_profile = "full"
        self.ssh = ()
        self._started_list = started_ev_list
        self._release_ev = release_ev
        self._lock = lock
        self._active_log = active_log

    def ensure_scratch_tmp(self, scratch):
        p = Path(scratch)
        (p / "tmp").mkdir(parents=True, exist_ok=True)
        (p / "var-tmp").mkdir(parents=True, exist_ok=True)
        return p / "tmp", p / "var-tmp"

    def resolve_python_env(self):
        return Path("/mnt/zt/local/runtimes/ml-py311-full")

    def resolve_cuda_source(self):
        return Path("/usr/local/cuda-12.9")

    def worker_user(self):
        return (1001, 1001)

    def supports_bind_recursive(self):
        return True

    def stage_scratch(self, run_id):
        p = Path("/tmp") / f"fake-conc-scratch-{run_id}"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def remove_scratch(self, path):
        pass

    def read(self, args, timeout=15):
        if args[:2] == ("test", "-x"):
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        if args[:2] == ("realpath", "-e"):
            return subprocess.CompletedProcess(args, 0, stdout=args[2] + "\n", stderr="")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    def call(self, *args, timeout=20):
        gpu_arg = args[args.index("--gpus") + 1]
        with self._lock:
            self._active_log.append((self.host, gpu_arg))
        return "b" * 64

    def attach(self, container, log_fh):
        ev = threading.Event()
        with self._lock:
            self._started_list.append(ev)
        ev.set()
        release_ev = self._release_ev

        class _Proc:
            def __init__(self):
                self.returncode = None

            def poll(self):
                if self.returncode is not None:
                    return self.returncode
                if release_ev.is_set():
                    log_fh.write(f"ok:{container}\n".encode("utf-8"))
                    log_fh.flush()
                    self.returncode = 0
                    return 0
                return None

            def wait(self, timeout=None):
                release_ev.wait(timeout=timeout or 10.0)
                return self.poll()

            def terminate(self):
                self.returncode = -15

            def kill(self):
                self.returncode = -9

        return _Proc()

    def stop(self, container):
        return "not_running"

    def remove(self, container):
        return True

    def inspect(self, container):
        return "removed"


def _wait_job(runner: GpuJobRunner, job_id: str, timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st = runner.status(job_id)
        if st["state"] not in ("queued", "running"):
            return st
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish within {timeout}s")


def test_gpu_runner_concurrent_3_parallel_submits_select_3_distinct_multi_host_gpus_and_4th_raises(tmp_path: Path, monkeypatch) -> None:
    """3 parallel submits with max_concurrent_jobs=3 (even with max_gb=20 on 80GB cards) pick 3 distinct GPUs across hosts with 0 collision, and 4th raises ValueError."""
    shared_root = tmp_path / "disk4"
    run_dir = shared_root / "runs" / "gen2-conc-test"
    (run_dir / "work").mkdir(parents=True)
    priv_dir = tmp_path / "priv"
    priv_dir.mkdir(parents=True)
    ledger = GpuLedger(tmp_path / "sched.json")

    monkeypatch.setattr("integrations.gen2_thin.gpu_runner.DISK4", shared_root)

    cards_by_host = {
        "gpu52": [_empty_card("gpu52", 0, "GPU-52-0")],
        "gpu81": [_empty_card("gpu81", 0, "GPU-81-0")],
        "gpu16": [_empty_card("gpu16", 0, "GPU-16-0")],
        "gpu03": [_empty_card("gpu03", 0, "GPU-03-0")],
    }

    def fake_probe(host: str, *, local_host=None, timeout=10):
        # Small delay makes unsynchronized probe races deterministic if locking were missing
        time.sleep(0.02)
        return {"host": host, "ok": True, "error": None, "cards": list(cards_by_host.get(host, ()))}

    started_events: list[threading.Event] = []
    release_ev = threading.Event()
    lock = threading.Lock()
    active_log: list[tuple[str, str]] = []

    def docker_factory(host: str, image: str, image_profile: str):
        return _BarrierFakeDocker(host, started_events, release_ev, lock, active_log)

    runner = GpuJobRunner(
        run_dir,
        priv_dir,
        enabled=True,
        max_concurrent_jobs=3,
        ledger=ledger,
        probe_host_fn=fake_probe,
        docker_factory=docker_factory,
        local_host="gpu16",
    )

    try:
        # Submit 3 jobs concurrently with max_gb=20 on 80GB cards (specifically tests against same-card sub-VRAM packing!)
        job_ids: list[str] = []
        submit_errors: list[Exception] = []
        start_barrier = threading.Barrier(3)

        def _submit_one(idx: int):
            try:
                start_barrier.wait(timeout=5.0)
                res = runner.submit({
                    "need_gb": 16,
                    "max_gb": 20,
                    "cmd": ["python3", "-c", f"print({idx})"],
                    "timeout_sec": 120,
                })
                with lock:
                    job_ids.append(res["job_id"])
            except Exception as exc:
                with lock:
                    submit_errors.append(exc)

        threads = [threading.Thread(target=_submit_one, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        assert not submit_errors, f"unexpected submit errors: {submit_errors}"
        assert len(job_ids) == 3

        # 4th concurrent submit must fail immediately with ValueError
        with pytest.raises(ValueError, match=r"max concurrent gpu jobs \(3\) reached"):
            runner.submit({"need_gb": 16, "cmd": ["echo", "fourth"]})

        # Wait until all 3 containers are simultaneously attached/running
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            with lock:
                if len(started_events) == 3:
                    break
            time.sleep(0.02)
        assert len(started_events) == 3, f"expected 3 concurrent running containers, got {len(started_events)}"

        # All 3 active containers must be on 3 DISTINCT GPUs across 3 DISTINCT hosts
        with lock:
            hosts_used = [h for h, _ in active_log]
            gpus_used = [g for _, g in active_log]
        assert len(set(hosts_used)) == 3, f"expected 3 distinct hosts, got {hosts_used}"
        assert set(hosts_used) == {"gpu52", "gpu81", "gpu16"}
        assert len(set(gpus_used)) == 3, f"same-card collision detected: {gpus_used}"

        # Release all 3 containers and wait for clean completion
        release_ev.set()
        receipts = [_wait_job(runner, jid) for jid in job_ids]
        for rec in receipts:
            assert rec["state"] == "succeeded"
            assert rec["cleanup_verified"] is True
            assert len(rec["attempts"]) == 1, f"expected 0 prestart retries, got {rec['attempts']}"
            assert rec["attempts"][0]["prestart_rejected"] is False

        chosen_pairs = {(r["attempts"][0]["host"], r["attempts"][0]["gpu_uuid"]) for r in receipts}
        assert chosen_pairs == {
            ("gpu52", "GPU-52-0"),
            ("gpu81", "GPU-81-0"),
            ("gpu16", "GPU-16-0"),
        }
        _, remaining_slots = ledger.snapshot()
        assert remaining_slots == []
        assert runner._claimed_gpus == {}
    finally:
        release_ev.set()
        runner.close(join_timeout=5.0)


def _base_kaggle_profile(tmp_path: Path, **res_overrides) -> dict:
    contract = tmp_path / "kaggle_contract.json"
    contract.write_text("{}", encoding="utf-8")
    plat = tmp_path / "platform_config.json"
    plat.write_text("{}", encoding="utf-8")
    rules = tmp_path / "rules.md"
    rules.write_text("# rules\n", encoding="utf-8")
    sp_dir = tmp_path / "startpoint"
    sp_dir.mkdir(exist_ok=True)
    res = {
        "worker": "gpu16",
        "gpu_enabled": False,
        "gpus": 0,
        "gpu_indices": None,
        "min_free_gib": 12.0,
        "gpu_borrow_mode": "cpu_dynamic_borrow",
        "gpu_borrow_allow_idle_serving": False,
    }
    res.update(res_overrides)
    return {
        "schema_version": "gen2-profile/v1",
        "line": "kaggle-live",
        "target": {
            "task": "kaggle",
            "competition_or_board": "name-that-llm",
            "mode": "live",
            "contract_path": str(contract),
            "platform_config_path": str(plat),
            "rules_path": str(rules),
        },
        "startpoint": {
            "mode": "warm",
            "startpoint_id": "t0",
            "startpoint_path": str(sp_dir),
            "startpoint_kind": "history_carryover",
            "tree_enabled": False,
            "tree_writeback_enabled": False,
            "isolate_cache": False,
        },
        "resources": res,
        "timing_budget": {"seconds": 3600, "seal_buffer": 300, "early_finish": "deny"},
        "model_routing": {"auth_mode": "subscription", "model": "gpt-6.2-astra", "thinking": "high"},
        "network_research": {
            "l1_search": {"enabled": False},
            "l2_egress": {"enabled": False},
            "l3_dr": {"enabled": False},
        },
        "submission": {"enabled": False, "accounts": []},
        "post_run": {"auto_u_local": False, "notify_on_complete": False},
    }


def test_profile_and_cli_parsing_and_bounds(tmp_path: Path) -> None:
    # Profile omitted defaults to 1
    p_def = parse_profile(_base_kaggle_profile(tmp_path))
    assert p_def["resources"]["gpu_borrow_max_concurrent_jobs"] == 1

    # Valid values 1..8 in cpu_dynamic_borrow mode
    for n in (1, 2, 4, 8):
        p = parse_profile(_base_kaggle_profile(tmp_path, gpu_borrow_max_concurrent_jobs=n))
        assert p["resources"]["gpu_borrow_max_concurrent_jobs"] == n

    # Invalid bounds fail closed
    for bad in (0, 9, -1, True, "3", 2.5):
        with pytest.raises(ValueError, match="gpu_borrow_max_concurrent_jobs"):
            parse_profile(_base_kaggle_profile(tmp_path, gpu_borrow_max_concurrent_jobs=bad))

    # Dedicated mode rejects > 1, allows 1 / omitted
    p_ded_ok = parse_profile(
        _base_kaggle_profile(
            tmp_path,
            gpu_borrow_mode="dedicated",
            gpu_enabled=True,
            gpus=1,
            gpu_borrow_max_concurrent_jobs=1,
        )
    )
    assert p_ded_ok["resources"]["gpu_borrow_max_concurrent_jobs"] == 1

    with pytest.raises(ValueError, match="cpu_dynamic_borrow"):
        parse_profile(
            _base_kaggle_profile(
                tmp_path,
                gpu_borrow_mode="dedicated",
                gpu_enabled=True,
                gpus=1,
                gpu_borrow_max_concurrent_jobs=2,
            )
        )

    # CLI parser + validation
    _, args_ok = gen2_run.parse_and_validate_args([
        "--task", "kaggle",
        "--mode", "live",
        "--run-dir", str(tmp_path / "r1"),
        "--gpu-borrow-mode", "cpu_dynamic_borrow",
        "--gpu-borrow-max-concurrent-jobs", "4",
        "--preflight-only",
    ])
    assert args_ok.gpu_borrow_max_concurrent_jobs == 4
    assert getattr(args_ok, "_profile_load_error", None) is None

    for bad_cli in ("0", "9"):
        _, args_bad = gen2_run.parse_and_validate_args([
            "--task", "kaggle",
            "--mode", "live",
            "--run-dir", str(tmp_path / "r2"),
            "--gpu-borrow-mode", "cpu_dynamic_borrow",
            "--gpu-borrow-max-concurrent-jobs", bad_cli,
            "--preflight-only",
        ])
        assert "gpu_borrow_max_concurrent_jobs" in str(getattr(args_bad, "_profile_load_error", ""))

    _, args_ded_bad = gen2_run.parse_and_validate_args([
        "--task", "kaggle",
        "--mode", "live",
        "--run-dir", str(tmp_path / "r3"),
        "--gpu-borrow-mode", "dedicated",
        "--gpu-borrow-max-concurrent-jobs", "2",
        "--preflight-only",
    ])
    assert "cpu_dynamic_borrow" in str(getattr(args_ded_bad, "_profile_load_error", ""))


def test_frozen_snapshot_argv_translation_for_gpu_borrow_concurrency(tmp_path: Path) -> None:
    new_snap = tmp_path / "new_gen2_run.py"
    new_snap.write_text('parser.add_argument("--gpu-borrow-max-concurrent-jobs", type=int, default=1)\n', encoding="utf-8")

    old_snap = tmp_path / "old_gen2_run.py"
    old_snap.write_text('parser.add_argument("--gpu-borrow-mode")\n', encoding="utf-8")

    argv_split = ["--mode", "live", "--gpu-borrow-max-concurrent-jobs", "3"]
    assert gen2_run._translate_argv_for_frozen_snapshot(argv_split, new_snap) == argv_split

    argv_eq = ["--mode", "live", "--gpu-borrow-max-concurrent-jobs=4"]
    assert gen2_run._translate_argv_for_frozen_snapshot(argv_eq, new_snap) == argv_eq

    # Legacy snapshot drops explicit default 1 cleanly
    assert gen2_run._translate_argv_for_frozen_snapshot(
        ["--mode", "live", "--gpu-borrow-max-concurrent-jobs", "1"], old_snap
    ) == ["--mode", "live"]
    assert gen2_run._translate_argv_for_frozen_snapshot(
        ["--mode", "live", "--gpu-borrow-max-concurrent-jobs=1"], old_snap
    ) == ["--mode", "live"]

    # Legacy snapshot fails closed on > 1
    with pytest.raises(ValueError, match="frozen_snapshot_unsupported_gpu_borrow_max_concurrent_jobs"):
        gen2_run._translate_argv_for_frozen_snapshot(argv_split, old_snap)
    with pytest.raises(ValueError, match="frozen_snapshot_unsupported_gpu_borrow_max_concurrent_jobs"):
        gen2_run._translate_argv_for_frozen_snapshot(argv_eq, old_snap)


def test_opening_prompt_and_resume_policy_compatibility() -> None:
    txt_3 = gen2_run.render_run_opening(
        rules="# Rules",
        deadline=time.time() + 3600,
        has_tree=False,
        has_platform=False,
        artifact="solution",
        entry="run",
        has_gpu_borrow=True,
        gpu_borrow_mode="cpu_dynamic_borrow",
        gpu_borrow_allow_idle_serving=False,
        gpu_borrow_max_concurrent_jobs=3,
    )
    assert "最多同时并发 3 个跨机借卡任务" in txt_3
    assert "rsi gpu run --mem-gib <N> -- <cmd>" in txt_3

    txt_1 = opening(
        rules="# Rules",
        deadline=time.time() + 3600,
        has_tree=False,
        has_platform=False,
        artifact="solution",
        entry="run",
        has_gpu_borrow=True,
        gpu_borrow_mode="cpu_dynamic_borrow",
        gpu_borrow_allow_idle_serving=True,
        gpu_borrow_max_concurrent_jobs=1,
    )
    assert "最多同时并发 1 个跨机借卡任务" in txt_1

    # Legacy LAUNCH_POLICY.json lacking gpu_borrow_max_concurrent_jobs normalizes to 1
    legacy_pol = {"mode": "live", "dry_run": False, "worker": "gpu16", "gpu_borrow_mode": "cpu_dynamic_borrow"}
    validate_resume_policy(legacy_pol, {**legacy_pol, "gpu_borrow_max_concurrent_jobs": 1})
    with pytest.raises(ValueError, match="gpu_borrow_max_concurrent_jobs"):
        validate_resume_policy(legacy_pol, {**legacy_pol, "gpu_borrow_max_concurrent_jobs": 3})


def test_p1_1_unverified_cleanup_blocks_same_run_gpu_reuse_until_reaped(tmp_path: Path, monkeypatch) -> None:
    """P1 #1: Unverified container cleanup keeps the GPU UUID blocked for sibling jobs until cleanup is verified."""
    shared_root = tmp_path / "disk4"
    run_dir = shared_root / "runs" / "gen2-p1-1"
    (run_dir / "work").mkdir(parents=True)
    priv_dir = tmp_path / "priv"
    priv_dir.mkdir(parents=True)
    ledger = GpuLedger(tmp_path / "sched.json")
    monkeypatch.setattr("integrations.gen2_thin.gpu_runner.DISK4", shared_root)

    cards_by_host = {
        "gpu52": [_empty_card("gpu52", 0, "GPU-52-0")],
        "gpu81": [_empty_card("gpu81", 0, "GPU-81-0")],
    }

    def fake_probe(host: str, *, local_host=None, timeout=10):
        return {"host": host, "ok": True, "error": None, "cards": list(cards_by_host.get(host, ()))}

    remove_state = {"gpu52_ok": False}
    started: list[threading.Event] = []
    release_ev = threading.Event()
    release_ev.set()
    lock = threading.Lock()
    active_log: list[tuple[str, str]] = []

    class _FlakyCleanupDocker(_BarrierFakeDocker):
        def remove(self, container):
            if self.host == "gpu52":
                return remove_state["gpu52_ok"]
            return True

        def inspect(self, container):
            if self.host == "gpu52" and not remove_state["gpu52_ok"]:
                return "unknown"
            return "removed"

    runner = GpuJobRunner(
        run_dir,
        priv_dir,
        enabled=True,
        max_concurrent_jobs=2,
        ledger=ledger,
        probe_host_fn=fake_probe,
        docker_factory=lambda h, img, prof: _FlakyCleanupDocker(h, started, release_ev, lock, active_log),
        local_host="gpu16",
    )
    try:
        # Job 1 lands on gpu52:0 with max_gb=20 on 80GB card and suffers unverified cleanup
        r1 = runner.submit({"need_gb": 16, "max_gb": 20, "hosts": ["gpu52", "gpu81"], "cmd": ["echo", "j1"]})
        rec1 = _wait_job(runner, r1["job_id"])
        assert rec1["state"] == "failed" and rec1["error_code"] == "cleanup_unverified"
        assert "GPU-52-0" in runner._unverified_gpus
        c1_name = rec1["attempts"][0]["container_name"]

        # Job 2 (with max_gb=20, where GPU-52-0 still has ~58 GiB remaining free VRAM) MUST NOT reuse GPU-52-0!
        r2 = runner.submit({"need_gb": 16, "max_gb": 20, "hosts": ["gpu52", "gpu81"], "cmd": ["echo", "j2"]})
        rec2 = _wait_job(runner, r2["job_id"])
        assert rec2["state"] == "succeeded"
        assert rec2["attempts"][0]["host"] == "gpu81"
        assert rec2["attempts"][0]["gpu_uuid"] == "GPU-81-0"

        # Once the reaper verifies container removal on gpu52, GPU-52-0 is unblocked
        remove_state["gpu52_ok"] = True
        assert runner._reap_container("gpu52", c1_name) is True
        assert "GPU-52-0" not in runner._unverified_gpus
    finally:
        runner.close(join_timeout=5.0)


def test_p1_2_io_error_after_reservation_releases_slot_and_claim(tmp_path: Path, monkeypatch) -> None:
    """P1 #2: OSError/EIO on output.log stat after GPU reservation must release both ledger slot and _claimed_gpus."""
    shared_root = tmp_path / "disk4"
    run_dir = shared_root / "runs" / "gen2-p1-2"
    (run_dir / "work").mkdir(parents=True)
    priv_dir = tmp_path / "priv"
    priv_dir.mkdir(parents=True)
    ledger = GpuLedger(tmp_path / "sched.json")
    monkeypatch.setattr("integrations.gen2_thin.gpu_runner.DISK4", shared_root)

    def fake_probe(host: str, *, local_host=None, timeout=10):
        return {"host": host, "ok": True, "error": None, "cards": [_empty_card("gpu52", 0, "GPU-52-0")] if host == "gpu52" else []}

    started: list[threading.Event] = []
    release_ev = threading.Event()
    release_ev.set()
    lock = threading.Lock()
    active_log: list[tuple[str, str]] = []

    runner = GpuJobRunner(
        run_dir,
        priv_dir,
        enabled=True,
        max_concurrent_jobs=2,
        ledger=ledger,
        probe_host_fn=fake_probe,
        docker_factory=lambda h, img, prof: _BarrierFakeDocker(h, started, release_ev, lock, active_log),
        local_host="gpu16",
    )

    orig_stat = Path.stat
    fail_once = {"armed": True}

    def flaky_stat(self: Path, *args, **kwargs):
        if fail_once["armed"] and self.name == "output.log":
            fail_once["armed"] = False
            raise OSError(5, "Input/output error")
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", flaky_stat)
    try:
        r1 = runner.submit({"need_gb": 16, "max_gb": 20, "hosts": ["gpu52"], "cmd": ["echo", "j1"]})
        rec1 = _wait_job(runner, r1["job_id"])
        assert rec1["state"] == "failed"
        assert rec1["cleanup_verified"] is True
        # Zero leaked borrow slots, zero leaked active jobs or GPU claims!
        _, slots = ledger.snapshot()
        assert slots == []
        assert runner._active_jobs == set()
        assert runner._claimed_gpus == {}
        assert runner._unverified_gpus == {}

        # Next job can immediately reserve and succeed on GPU-52-0
        r2 = runner.submit({"need_gb": 16, "max_gb": 20, "hosts": ["gpu52"], "cmd": ["echo", "j2"]})
        rec2 = _wait_job(runner, r2["job_id"])
        assert rec2["state"] == "succeeded"
        assert rec2["attempts"][0]["gpu_uuid"] == "GPU-52-0"
    finally:
        runner.close(join_timeout=5.0)


def test_p1_3_frozen_snapshot_profile_translation_strips_default_and_rejects_gt1(tmp_path: Path) -> None:
    """P1 #3: Delegating --profile into a pre-fe50917 frozen snapshot strips default concurrency=1 and rejects >1."""
    import json

    old_root = tmp_path / "old_snap"
    (old_root / "scripts").mkdir(parents=True)
    (old_root / "integrations" / "gen2_thin").mkdir(parents=True)
    old_script = old_root / "scripts" / "gen2_run.py"
    old_script.write_text('parser.add_argument("--profile")\nparser.add_argument("--gpu-borrow-mode")\n', encoding="utf-8")
    (old_root / "integrations" / "gen2_thin" / "profile.py").write_text(
        '_RESOURCES_KEYS = frozenset({"gpu_borrow_mode", "gpu_borrow_allow_idle_serving"})\n', encoding="utf-8"
    )

    new_root = tmp_path / "new_snap"
    (new_root / "scripts").mkdir(parents=True)
    (new_root / "integrations" / "gen2_thin").mkdir(parents=True)
    new_script = new_root / "scripts" / "gen2_run.py"
    new_script.write_text('parser.add_argument("--profile")\nparser.add_argument("--gpu-borrow-max-concurrent-jobs")\n', encoding="utf-8")
    (new_root / "integrations" / "gen2_thin" / "profile.py").write_text(
        '_RESOURCES_KEYS = frozenset({"gpu_borrow_mode", "gpu_borrow_allow_idle_serving", "gpu_borrow_max_concurrent_jobs"})\n', encoding="utf-8"
    )

    p1 = tmp_path / "profile_default1.json"
    p1_doc = _base_kaggle_profile(tmp_path, gpu_borrow_max_concurrent_jobs=1)
    p1.write_text(json.dumps(p1_doc), encoding="utf-8")

    p3 = tmp_path / "profile_conc3.json"
    p3_doc = _base_kaggle_profile(tmp_path, gpu_borrow_max_concurrent_jobs=3)
    p3.write_text(json.dumps(p3_doc), encoding="utf-8")

    # Old snapshot + default 1 -> strips field into compat copy without mutating original
    fwd_old_1 = gen2_run._translate_argv_for_frozen_snapshot(["--profile", str(p1)], old_script)
    assert fwd_old_1[0] == "--profile" and fwd_old_1[1] != str(p1)
    compat_doc = json.loads(Path(fwd_old_1[1]).read_text(encoding="utf-8"))
    assert "gpu_borrow_max_concurrent_jobs" not in compat_doc["resources"]
    assert json.loads(p1.read_text(encoding="utf-8"))["resources"]["gpu_borrow_max_concurrent_jobs"] == 1

    # Old snapshot + concurrency > 1 -> fails closed
    with pytest.raises(ValueError, match="frozen_snapshot_unsupported_gpu_borrow_max_concurrent_jobs"):
        gen2_run._translate_argv_for_frozen_snapshot(["--profile", str(p3)], old_script)
    with pytest.raises(ValueError, match="frozen_snapshot_unsupported_gpu_borrow_max_concurrent_jobs"):
        gen2_run._translate_argv_for_frozen_snapshot([f"--profile={p3}"], old_script)

    # New snapshot + concurrency 3 -> passes original profile untouched
    assert gen2_run._translate_argv_for_frozen_snapshot(["--profile", str(p3)], new_script) == ["--profile", str(p3)]
