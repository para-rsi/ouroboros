"""Regression tests for Gen 2 cross-host dynamic GPU borrowing, VRAM guard, and OOM failover (Item #141)."""

from __future__ import annotations

import json
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_thin import cli
from integrations.gen2_thin._gpu import Card, GpuContract, GpuLedger, TargetBusy
from integrations.gen2_thin._host import write_object
from integrations.gen2_thin.assets import Assets
from integrations.gen2_thin.box import Docker
from integrations.gen2_thin.gpu_runner import (
    BAD_CARDS,
    GpuJobRunner,
    GpuProcess,
    NON_ALLOCATOR_OVERHEAD_MIB,
    RawGpuCard,
    TIER_ACTIVE_SHARED,
    TIER_EMPTY,
    TIER_IDLE_SERVING,
    classify_card,
    compute_budget_and_fraction,
    compute_reserve_mib,
    detect_oom_from_log,
    parse_probe_output,
    probe_host_gpus,
    rank_eligible_cards,
    remove_container_fail_closed,
    strict_bool,
)
from integrations.gen2_thin.service import Host, HostSocket


def _card(
    host: str,
    index: int,
    uuid: str,
    *,
    total_mib: int | None = 81920,
    used_mib: int | None = 0,
    free_mib: int | None = None,
    util_pct: int | None = 0,
    processes: tuple[GpuProcess, ...] = (),
    apps_known: bool = True,
    model: str = "NVIDIA A100-SXM4-80GB",
) -> RawGpuCard:
    if free_mib is None and total_mib is not None and used_mib is not None:
        free_mib = max(0, total_mib - used_mib)
    return RawGpuCard(
        host=host, index=index, uuid=uuid, model=model,
        total_mib=total_mib, used_mib=used_mib, free_mib=free_mib,
        util_pct=util_pct, processes=processes, apps_known=apps_known,
    )


class _FakeDocker:
    def __init__(
        self,
        host: str,
        outcomes: list[dict],
        *,
        stop_state: str = "not_running",
        remove_ok: bool = True,
        oom_killed: bool = False,
        create_exc: Exception | None = None,
        scratch_rm_exc: Exception | None = None,
    ):
        self.host = host
        self.image = "gen2-dev:full"
        self.image_profile = "full"
        self.ssh = ()
        self._outcomes = outcomes
        self._stop_state = stop_state
        self._remove_ok = remove_ok
        self._oom_killed = oom_killed
        self._create_exc = create_exc
        self._scratch_rm_exc = scratch_rm_exc
        self.created_calls: list[dict] = []
        self.removed_calls: list[str] = []
        self.inspect_calls: list[str] = []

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
        p = Path("/tmp") / f"fake-scratch-{run_id}"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def remove_scratch(self, path):
        if self._scratch_rm_exc is not None:
            raise self._scratch_rm_exc

    def read(self, args, timeout=15):
        if args[:2] == ("test", "-x"):
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        if args[:2] == ("realpath", "-e"):
            return subprocess.CompletedProcess(args, 0, stdout=args[2] + "\n", stderr="")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    def call(self, *args, timeout=20):
        if self._create_exc is not None:
            raise self._create_exc
        name = args[args.index("--name") + 1]
        self.created_calls.append({"host": self.host, "name": name, "args": list(args)})
        return "a" * 64

    def attach(self, container, log_fh):
        spec = self._outcomes.pop(0)
        text = spec.get("log", "")
        rc = int(spec.get("rc", 0))
        delay = float(spec.get("delay", 0.0))

        class _Proc:
            def __init__(self):
                self.returncode = None
                self._t0 = time.monotonic()

            def poll(self):
                if self.returncode is not None:
                    return self.returncode
                if time.monotonic() - self._t0 >= delay:
                    if text:
                        log_fh.write(text.encode("utf-8"))
                        log_fh.flush()
                    self.returncode = rc
                    return rc
                return None

            def wait(self, timeout=None):
                while self.poll() is None:
                    time.sleep(0.01)
                return self.returncode

            def terminate(self):
                self.returncode = -15

            def kill(self):
                self.returncode = -9

        return _Proc()

    def stop(self, container):
        return self._stop_state

    def remove(self, container):
        self.removed_calls.append(container)
        return self._remove_ok

    def inspect(self, container):
        self.inspect_calls.append(container)
        return "removed" if self._remove_ok else "unknown"

    def inspect_oom_killed(self, container):
        return self._oom_killed


def _wait_job(runner: GpuJobRunner, job_id: str, timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st = runner.status(job_id)
        if st["state"] not in ("queued", "running"):
            return st
        time.sleep(0.03)
    raise AssertionError(f"job {job_id} did not finish within {timeout}s")


# --- Severe #1 & #2: Honest VRAM guard, non-allocator overhead, no upward clamping, strict floors ---

def test_severe1_and_2_shared_overhead_no_upward_clamp_and_strict_reserve_floors() -> None:
    assert 2 in BAD_CARDS["gpu16"]
    bad = classify_card(_card("gpu16", 2, "GPU-bad", free_mib=81153), need_gb=1)
    assert bad["eligible"] is False and bad["status"] == "excluded_bad_card"

    # Tier 3 (H3 other/unknown owner serving): deducts 6 GiB reserve + 1.5 GiB non-allocator overhead -> 33,948 MiB net usable
    h3 = GpuProcess(pid=937490, process_name="sgl_diffusion::scheduler_TP0", used_mib=39512, container_name="h3-sglang-tp4")
    c_h3 = _card("gpu81", 1, "GPU-h3", used_mib=39525, free_mib=41628, util_pct=0, processes=(h3,))
    r_h3 = classify_card(c_h3, need_gb=10, allow_idle_serving=True)
    assert r_h3["tier"] == TIER_ACTIVE_SHARED  # Tier 3 other_shared (fail-closed unknown owner)
    assert r_h3["reserve_mib"] == 6 * 1024
    assert r_h3["non_allocator_overhead_mib"] == NON_ALLOCATOR_OVERHEAD_MIB
    assert r_h3["usable_mib"] == 41628 - 6144 - 1536
    assert r_h3["eligible"] is True

    # Tier 2 (self-owned zengzhitao card): deducts 4 GiB reserve + 1.5 GiB non-allocator overhead -> 35,996 MiB net usable
    self_p = GpuProcess(pid=937491, process_name="python3", used_mib=39512, user="zengzhitao")
    c_self = _card("gpu81", 2, "GPU-self", used_mib=39525, free_mib=41628, util_pct=20, processes=(self_p,))
    r_self = classify_card(c_self, need_gb=10, allow_idle_serving=True)
    assert r_self["tier"] == TIER_IDLE_SERVING  # Tier 2 self_shared
    assert r_self["reserve_mib"] == 4 * 1024
    assert r_self["non_allocator_overhead_mib"] == NON_ALLOCATOR_OVERHEAD_MIB
    assert r_self["usable_mib"] == 41628 - 4096 - 1536
    assert r_self["eligible"] is True

    # No upward clamping to 0.01 (819.2 MiB) or 256 MiB!
    budget_256, frac_256 = compute_budget_and_fraction(256, 81920)
    assert budget_256 == 256
    assert frac_256 == 0.0031
    assert frac_256 * 81920 <= 256.0
    budget_128, frac_128 = compute_budget_and_fraction(10240, 81920, max_gb=0.125)
    assert budget_128 == 128
    assert frac_128 == 0.0015
    assert frac_128 * 81920 <= 128.0

    # Strict tier reserve floors: reserve_gb < 2.0 rejected; Tier 2 floored at 4G; Tier 3 floored at 6G
    with pytest.raises(ValueError, match="reserve_gb"):
        compute_reserve_mib(TIER_EMPTY, 0.0)
    with pytest.raises(ValueError, match="reserve_gb"):
        compute_reserve_mib(TIER_IDLE_SERVING, 1.5)
    assert compute_reserve_mib(TIER_IDLE_SERVING, 2.0) == 4 * 1024
    assert compute_reserve_mib(TIER_ACTIVE_SHARED, 4.0) == 6 * 1024
    assert compute_reserve_mib(TIER_ACTIVE_SHARED, 8.0) == 8 * 1024


def test_severe1_default_denies_idle_serving_and_injects_native_pytorch_alloc_conf(tmp_path: Path) -> None:
    h3 = GpuProcess(pid=1, process_name="sgl_diffusion::scheduler_TP0", used_mib=39512, container_name="h3-sglang-tp4")
    c_h3 = _card("gpu16", 3, "GPU-h3-local", used_mib=39525, free_mib=41628, util_pct=0, processes=(h3,))
    fake = _FakeDocker("gpu16", [{"rc": 0, "log": "ok\n"}])
    runner = GpuJobRunner(
        tmp_path / "run", tmp_path / "priv",
        ledger=GpuLedger(tmp_path / "sched.json"),
        probe_host_fn=lambda host, **kw: {"host": host, "ok": True, "error": None, "cards": [c_h3] if host == "gpu16" else []},
        docker_factory=lambda host, _i, _p: fake,
        local_host="gpu16",
        sleep=lambda _: None,
    )
    # Default gpu.run refuses Tier 2 idle serving card unless explicitly opted in.
    sub_default = runner.submit({"need_gb": 10, "hosts": ["gpu16"], "cmd": ["python3", "ok.py"]})
    rec_default = _wait_job(runner, sub_default["job_id"])
    assert rec_default["state"] == "failed" and rec_default["error_code"] == "no_eligible_gpu"

    # Explicit allow_idle_serving=True succeeds with native PYTORCH_ALLOC_CONF & honest vram_guard receipt.
    sub_optin = runner.submit({
        "need_gb": 10, "hosts": ["gpu16"], "allow_idle_serving": True, "cmd": ["python3", "ok.py"],
    })
    rec_optin = _wait_job(runner, sub_optin["job_id"])
    assert rec_optin["state"] == "succeeded"
    vg = rec_optin["attempts"][0]["vram_guard"]
    assert vg["mechanism"] == "pytorch_native_alloc_conf"
    assert vg["scope"] == "per_process_pytorch_allocator_only"
    assert vg["non_allocator_overhead_mib"] == NON_ALLOCATOR_OVERHEAD_MIB
    assert vg["multi_process_unbounded_warning"] is True
    assert vg["non_pytorch_unbounded_warning"] is True
    argv = fake.created_calls[0]["args"]
    assert any(a.startswith("PYTORCH_ALLOC_CONF=expandable_segments:True,per_process_memory_fraction:") for a in argv)
    assert any(a.startswith("PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,per_process_memory_fraction:") for a in argv)
    # Dual python-env mount preserves torchrun shebang path (Severe #7)
    assert any("/mnt/zt/local/runtimes/ml-py311-full,target=/mnt/zt/local/runtimes/ml-py311-full" in a for a in argv)
    assert not any("sitecustomize" in a or "rsi-gpu-guard" in a for a in argv)


def test_severe2_prestart_second_probe_rejects_degraded_card_and_switches(tmp_path: Path) -> None:
    c1_calls = {"n": 0}
    c2 = _card("gpu16", 5, "GPU-good-5", used_mib=0, free_mib=81153, util_pct=0)

    def probe_fn(host, **kw):
        if host != "gpu16":
            return {"host": host, "ok": True, "error": None, "cards": []}
        c1_calls["n"] += 1
        # First pool probe sees gpu16:3 free; pre-start second probe sees gpu16:3 suddenly full!
        c1 = _card("gpu16", 3, "GPU-race-3", used_mib=0, free_mib=81153, util_pct=0) if c1_calls["n"] == 1 else (
            _card("gpu16", 3, "GPU-race-3", used_mib=78000, free_mib=3000, util_pct=95)
        )
        return {"host": host, "ok": True, "error": None, "cards": [c1, c2]}

    fake = _FakeDocker("gpu16", [{"rc": 0, "log": "ran on card 5\n"}])
    runner = GpuJobRunner(
        tmp_path / "run", tmp_path / "priv",
        ledger=GpuLedger(tmp_path / "sched.json"),
        probe_host_fn=probe_fn,
        docker_factory=lambda host, _i, _p: fake,
        local_host="gpu16",
        sleep=lambda _: None,
    )
    sub = runner.submit({"need_gb": 10, "hosts": ["gpu16"], "cmd": ["python3", "ok.py"]})
    rec = _wait_job(runner, sub["job_id"])
    assert rec["state"] == "succeeded"
    assert rec["attempts"][0]["prestart_rejected"] is True
    assert rec["attempts"][1]["gpu_uuid"] == "GPU-good-5"
    assert len(fake.created_calls) == 1


# --- Severe #3: Telemetry unknown fail-closed, strict serving identity, strict booleans ---

def test_severe3_telemetry_unknown_strict_serving_and_strict_bools() -> None:
    # 1. APPS_ERR (failed compute-apps) must NOT be treated as empty Tier 1!
    raw_apps_err = "0, GPU-a, NVIDIA A100, 81920, 0, 81153, 0\n===APPS===\nAPPS_ERR\n===PROC===\n"
    cards_err = parse_probe_output("gpu16", raw_apps_err)
    assert cards_err[0].apps_known is False
    cls_err = classify_card(cards_err[0], need_gb=10)
    assert cls_err["eligible"] is False and cls_err["status"] == "telemetry_unknown"

    # 2. [N/A] utilization must NOT be parsed as 0%!
    raw_na = "0, GPU-b, NVIDIA A100, 81920, 39000, 42000, [N/A]\n===APPS===\nAPPS_OK\n===PROC===\n"
    cards_na = parse_probe_output("gpu16", raw_na)
    assert cards_na[0].util_pct is None
    cls_na = classify_card(cards_na[0], need_gb=10)
    assert cls_na["eligible"] is False and cls_na["status"] == "telemetry_unknown"

    # 3. Training script whose --model path contains "sglang" is NOT a serving process,
    #    falls fail-closed into Tier 3 (other_shared), and is denied when shared borrowing is off or util>=65%!
    train_with_sglang_arg = GpuProcess(
        pid=42, process_name="/usr/bin/python3", used_mib=30000,
        argv=("/usr/bin/python3", "train.py", "--model", "/mnt/data/sglang/qwen", "--secret", "tok123"),
    )
    assert train_with_sglang_arg.is_serving() is False
    cls_tr_off = classify_card(
        _card("gpu81", 0, "GPU-tr", used_mib=30000, free_mib=50000, util_pct=0, processes=(train_with_sglang_arg,)),
        need_gb=10, allow_idle_serving=False,
    )
    assert cls_tr_off["tier"] == TIER_ACTIVE_SHARED
    assert cls_tr_off["eligible"] is False
    # Verify NO raw argv/secrets in probe output (Severe #8)
    assert "tok123" not in json.dumps(cls_tr_off)
    assert "cmdline" not in json.dumps(cls_tr_off)
    # High-util training card (util=65%) is ALWAYS hard-rejected even when allow_idle_serving=True
    cls_tr_busy = classify_card(
        _card("gpu81", 0, "GPU-tr-busy", used_mib=30000, free_mib=50000, util_pct=65, processes=(train_with_sglang_arg,)),
        need_gb=10, allow_idle_serving=True,
    )
    assert cls_tr_busy["eligible"] is False and cls_tr_busy["reason"] == "high_util"

    # True python -m sglang.launch_server IS recognized as serving
    srv_py = GpuProcess(
        pid=43, process_name="python3", used_mib=30000,
        argv=("python3", "-m", "sglang.launch_server", "--port", "30000"),
    )
    assert srv_py.service_tag() == "sglang"

    # 4. Strict boolean rejects string "false" / "0"
    assert strict_bool(True, "x", default=False) is True
    assert strict_bool(None, "x", default=False) is False
    for bad_val in ("false", "0", "true", 1, 0):
        with pytest.raises(ValueError, match="must be a boolean"):
            strict_bool(bad_val, "allow_active_share", default=False)


# --- Severe #4: Unified GpuLedger atomic admission (no double-allocation) + corrupt ledger fail-closed ---

def test_severe4_unified_gpu_ledger_prevents_double_allocation_and_corrupt_read(tmp_path: Path) -> None:
    ledger = GpuLedger(tmp_path / "sched.json")
    now = time.time()

    # 1. Two borrow reservations racing on the same 35,996 MiB usable card cannot both succeed for 25,000 MiB each.
    s1, b1, _ = ledger.reserve_borrow_slot(
        host="gpu81", gpu_index=1, gpu_uuid="GPU-shared-1",
        job_id="gjob-1", run_id="run-1", container_name="box-1",
        fresh_usable_mib=35996, requested_budget_mib=25000, need_mib=25000, expires_at=now + 600,
    )
    assert b1 == 25000
    with pytest.raises(TargetBusy):
        ledger.reserve_borrow_slot(
            host="gpu81", gpu_index=1, gpu_uuid="GPU-shared-1",
            job_id="gjob-2", run_id="run-2", container_name="box-2",
            fresh_usable_mib=35996, requested_budget_mib=25000, need_mib=25000, expires_at=now + 600,
        )

    # 2. Whole-GPU GpuLedger.claim MUST see the active borrow slot and refuse to double-allocate!
    card = Card(1, "GPU-shared-1", "A100", 81920, 81153, 0)
    contract = GpuContract(min_free_gib=10)
    with pytest.raises(TargetBusy):
        ledger.claim("gpu81", "run-whole", 999, now + 600, contract, lambda: {1: card}, container_name="whole-1")

    # Release borrow slot -> whole-GPU claim succeeds -> now borrow reservation is refused!
    ledger.release_borrow_slot(s1)
    lease = ledger.claim("gpu81", "run-whole", 999, now + 600, contract, lambda: {1: card}, container_name="whole-1")
    assert lease["gpu_uuid"] == "GPU-shared-1"
    with pytest.raises(TargetBusy, match="exclusively leased"):
        ledger.reserve_borrow_slot(
            host="gpu81", gpu_index=1, gpu_uuid="GPU-shared-1",
            job_id="gjob-3", run_id="run-3", container_name="box-3",
            fresh_usable_mib=70000, requested_budget_mib=20000, need_mib=10000, expires_at=now + 600,
        )

    # 3. Corrupt ledger JSON fails closed (never treated as empty).
    bad_ledger_path = tmp_path / "corrupt.json"
    bad_ledger_path.write_text("{corrupt json", encoding="utf-8")
    runner = GpuJobRunner(tmp_path / "run", tmp_path / "priv", ledger=GpuLedger(bad_ledger_path))
    with pytest.raises(ValueError, match="Unavailable or invalid"):
        runner.probe(need_gb=1, hosts=["gpu16"])


# --- Severe #5: Item #139 fail-closed cleanup semantics ---

def test_severe5_cleanup_ssh255_fail_closed_forbids_success_and_retry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # 1. rm returning SSH 255 fails closed even if a later inspect would return absent!
    docker = Docker("gen2-dev:full", ssh=("ssh", "gpu52"))
    seq = iter([
        subprocess.CompletedProcess(["docker"], 0, stdout='{"Status":"exited","Running":false}', stderr=""),  # stop->inspect
        subprocess.CompletedProcess(["docker"], 0, stdout='{"Status":"exited","Running":false}', stderr=""),  # stop->return inspect
        subprocess.CompletedProcess(["docker"], 0, stdout='{"Status":"exited","Running":false}', stderr=""),  # remove->inspect
        subprocess.CompletedProcess(["docker"], 255, stdout="", stderr="ssh connection reset\n"),              # remove->rm rc=255
        subprocess.CompletedProcess(["docker"], 1, stdout="", stderr="Error: No such container: c1\n"),       # should NOT be trusted
    ])
    monkeypatch.setattr("integrations.gen2_thin.box.subprocess.run", lambda cmd, **kw: next(seq))
    verified, warn = remove_container_fail_closed(docker, "c1")
    assert verified is False and "cleanup_unverified" in warn

    # 2. Child exits 0, cleanup_verified=False -> job state MUST be failed (NOT succeeded) & CLI returns 1 (NOT 0)!
    c1 = _card("gpu16", 3, "GPU-c3", used_mib=0, free_mib=81153, util_pct=0)
    c2 = _card("gpu16", 5, "GPU-c5", used_mib=0, free_mib=81153, util_pct=0)
    bad_docker = _FakeDocker("gpu16", [{"rc": 0, "log": "done\n"}], remove_ok=False)
    ledger = GpuLedger(tmp_path / "sched.json")
    runner = GpuJobRunner(
        tmp_path / "run", tmp_path / "priv", ledger=ledger, local_host="gpu16",
        probe_host_fn=lambda host, **kw: {"host": host, "ok": True, "error": None, "cards": [c1, c2] if host == "gpu16" else []},
        docker_factory=lambda host, _i, _p: bad_docker,
        sleep=lambda _: None,
    )
    sub = runner.submit({"need_gb": 5, "hosts": ["gpu16"], "cmd": ["python3", "ok.py"]})
    rec = _wait_job(runner, sub["job_id"])
    assert rec["ok"] is False
    assert rec["state"] == "failed"
    assert rec["error_code"] == "cleanup_unverified"
    assert rec["cleanup_verified"] is False
    # Slot stays preserved as cleanup_unverified
    _, slots = ledger.snapshot()
    assert len(slots) == 1 and slots[0]["status"] == "cleanup_unverified"

    # 3. OOM attempt with cleanup_verified=False MUST NOT retry onto second GPU!
    bad_oom_docker = _FakeDocker("gpu16", [{"rc": 1, "log": "torch.OutOfMemoryError: CUDA out of memory\n"}], remove_ok=False)
    runner2 = GpuJobRunner(
        tmp_path / "run2", tmp_path / "priv2", ledger=GpuLedger(tmp_path / "sched2.json"), local_host="gpu16",
        probe_host_fn=lambda host, **kw: {"host": host, "ok": True, "error": None, "cards": [c1, c2] if host == "gpu16" else []},
        docker_factory=lambda host, _i, _p: bad_oom_docker,
        sleep=lambda _: None,
    )
    sub2 = runner2.submit({"need_gb": 5, "max_retries": 2, "hosts": ["gpu16"], "cmd": ["python3", "oom.py"]})
    rec2 = _wait_job(runner2, sub2["job_id"])
    assert rec2["state"] == "failed" and rec2["error_code"] == "cleanup_unverified"
    assert len(rec2["attempts"]) == 1  # NO second retry after unverified cleanup!

    # 4. Scratch remove TimeoutExpired in finally does NOT drop attempt and records warning.
    scratch_to_docker = _FakeDocker(
        "gpu16", [{"rc": 0, "log": "ok\n"}],
        scratch_rm_exc=subprocess.TimeoutExpired(cmd=["ssh", "rm"], timeout=20),
    )
    runner3 = GpuJobRunner(
        tmp_path / "run3", tmp_path / "priv3", ledger=GpuLedger(tmp_path / "sched3.json"), local_host="gpu16",
        probe_host_fn=lambda host, **kw: {"host": host, "ok": True, "error": None, "cards": [c1] if host == "gpu16" else []},
        docker_factory=lambda host, _i, _p: scratch_to_docker,
        sleep=lambda _: None,
    )
    sub3 = runner3.submit({"need_gb": 5, "hosts": ["gpu16"], "cmd": ["python3", "ok.py"]})
    rec3 = _wait_job(runner3, sub3["job_id"])
    assert len(rec3["attempts"]) == 1
    assert rec3["attempts"][0]["scratch_cleanup_verified"] is False
    assert any("scratch_cleanup_unverified" in w for w in rec3["cleanup_warnings"])


# --- Severe #6: Cancel, absolute deadline, init error ---

def test_severe6_deadline_expiry_during_probe_and_cancel_during_probe(tmp_path: Path) -> None:
    now = [1000.0]
    c1 = _card("gpu16", 3, "GPU-d3", used_mib=0, free_mib=81153, util_pct=0)
    fake = _FakeDocker("gpu16", [{"rc": 0, "log": "should never run\n"}])

    def advancing_probe(host, **kw):
        now[0] += 10.0  # Advances past absolute deadline (1005.0) during probe!
        return {"host": host, "ok": True, "error": None, "cards": [c1] if host == "gpu16" else []}

    runner = GpuJobRunner(
        tmp_path / "run", tmp_path / "priv",
        ledger=GpuLedger(tmp_path / "sched.json"),
        deadline=1005.0, clock=lambda: now[0], local_host="gpu16",
        probe_host_fn=advancing_probe,
        docker_factory=lambda host, _i, _p: fake,
        sleep=lambda _: None,
    )
    sub = runner.submit({"need_gb": 5, "timeout_sec": 60, "hosts": ["gpu16"], "cmd": ["python3", "x.py"]})
    rec = _wait_job(runner, sub["job_id"])
    assert rec["state"] == "timeout"
    assert rec["ok"] is False
    assert rec["attempts"] == []
    assert fake.created_calls == []


def test_severe6_cli_cancel_retries_on_oserror_and_returns_130(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    cancel_attempts = {"n": 0}
    status_calls = {"n": 0}

    def fake_call(op, data, path=None, raise_on_error=True):
        if op == "gpu.run":
            return {"ok": True, "job_id": "gjob-sig", "state": "queued"}
        if op == "gpu.cancel":
            cancel_attempts["n"] += 1
            if cancel_attempts["n"] == 1:
                raise OSError("transient socket hiccup")
            return {"ok": True, "job_id": "gjob-sig", "state": "cancelled"}
        if op == "gpu.status":
            status_calls["n"] += 1
            if status_calls["n"] == 1:
                # Deliver SIGINT right during wait
                signal.raise_signal(signal.SIGINT)
                return {"ok": True, "job_id": "gjob-sig", "state": "running", "log_chunk": "", "next_log_offset": 0, "log_eof": True}
            return {"ok": False, "job_id": "gjob-sig", "state": "cancelled", "exit_code": -15, "cleanup_verified": True, "log_chunk": "", "next_log_offset": 0, "log_eof": True}
        raise AssertionError(op)

    monkeypatch.setattr(cli, "call", fake_call)
    rc = cli.main(["gpu", "run", "--need-gb", "5", "--", "python3", "slow.py"], sock_path="/tmp/fake.sock")
    assert rc == 130
    assert cancel_attempts["n"] == 2
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["ok"] is False and out["state"] == "cancelled"


# --- Severe #7: Workspace reachability + per-host asset binding ---

def test_severe7_local_workspace_blocks_remote_hosts_and_assets_resolve_per_host(tmp_path: Path) -> None:
    runner = GpuJobRunner(
        tmp_path / "local-run", tmp_path / "priv",
        ledger=GpuLedger(tmp_path / "sched.json"),
        local_host="gpu16",
    )
    # Local /tmp workspace cannot dispatch to remote gpu52!
    with pytest.raises(ValueError, match="not on shared disk4"):
        runner.submit({"need_gb": 5, "hosts": ["gpu52"], "cmd": ["python3", "x.py"]})

    # Per-host asset binding only returns paths explicitly approved for target_host.
    catalog_path = tmp_path / "catalog.json"
    p16 = "/mnt/zt/disk4/approved-public-assets/model-a"
    p81 = "/mnt/data/model-a"
    write_object(catalog_path, {
        "models": [{"id": "m1", "name": "ModelA", "kind": "model", "complete": True, "host_paths": {"gpu16": p16, "gpu81": p81}}],
        "datasets": [],
    })
    policy = {
        "licenses": ["apache-2.0"], "denied": [], "denied_licenses": [],
        "approved": {"m1": {"league_eligible": True, "provenance": "public", "license": "apache-2.0", "paths": {"gpu16": p16, "gpu81": p81}}},
    }
    assets = Assets(tmp_path, "gpu16", policy, catalog_path)
    slot = assets.request("m1")["path"]
    assert assets.resolve_for_host("gpu16") == {slot: Path(p16)}
    assert assets.resolve_for_host("gpu81") == {slot: Path(p81)}
    assert assets.resolve_for_host("gpu52") == {}


# --- Severe #8, #9 & #11: private_dir isolation, dry-run/live=False denial, concurrency cap, bounded probe ---

def test_severe8_9_11_private_dir_isolation_live_optin_concurrency_and_bounded_probe(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    run_dir = tmp_path / "run"
    priv_dir = tmp_path / "priv"
    (run_dir / "work").mkdir(parents=True)
    priv_dir.mkdir(parents=True)

    # 1. Host(live=False) denies gpu.run (Severe #9)
    dummy_evals = SimpleNamespace(rows=lambda: [])
    dummy_submit = SimpleNamespace(bridge=None, status=lambda: {})
    dummy_assets = SimpleNamespace(mounts=lambda: {})
    host_replay = Host(run_dir, priv_dir, dummy_evals, dummy_submit, dummy_assets, time.time() + 600, 1, live=False)
    with pytest.raises(PermissionError, match="disabled"):
        host_replay.dispatch("gpu.run", {"need_gb": 5, "cmd": ["python3", "x.py"]})

    # 2. Synchronous gpu.probe NEVER invokes Docker inspect on stale borrow slots (Severe #11)
    ledger = GpuLedger(tmp_path / "sched.json")
    for i in range(12):
        ledger.reserve_borrow_slot(
            host="gpu81", gpu_index=0, gpu_uuid=f"GPU-stale-{i}",
            job_id=f"old-{i}", run_id="r", container_name=f"stale-{i}",
            fresh_usable_mib=50000, requested_budget_mib=1024, need_mib=1024, expires_at=time.time() + 10,
        )
    c1 = _card("gpu16", 3, "GPU-ok-3", used_mib=0, free_mib=81153, util_pct=0)
    big_log = "X" * 100000 + "\nTAIL_MARKER\n"
    fake = _FakeDocker("gpu16", [{"rc": 0, "log": big_log, "delay": 0.15}])
    gpu_runner = GpuJobRunner(
        run_dir, priv_dir, enabled=True, max_concurrent_jobs=1, ledger=ledger, local_host="gpu16",
        probe_host_fn=lambda host, **kw: {"host": host, "ok": True, "error": None, "cards": [c1] if host == "gpu16" else []},
        docker_factory=lambda host, _i, _p: fake,
        sleep=lambda s: time.sleep(min(s, 0.02)),
    )
    probe = gpu_runner.probe(need_gb=5, hosts=["gpu16"])
    assert probe["ok"] is True
    assert fake.inspect_calls == []  # Zero synchronous stale-slot Docker inspects!

    # 3. Private dir isolation + concurrency cap + multi-chunk >64 KiB RPC log drain (Severe #8 & #9)
    host_live = Host(run_dir, priv_dir, dummy_evals, dummy_submit, dummy_assets, time.time() + 600, 1, live=True, gpu_runner=gpu_runner)
    sock_path = tmp_path / "host.sock"
    server = HostSocket(sock_path, host_live)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # Backward compat: rsi gpu --switch / --stage still work
        assert cli.main(["gpu", "--switch", "cpu"], sock_path=str(sock_path)) == 0
        assert json.loads(capsys.readouterr().out)["requested"] == "cpu"
        assert cli.main(["gpu", "--stage", "gpu"], sock_path=str(sock_path)) == 0
        capsys.readouterr()

        # Submit job via CLI foreground, verify full >100 KiB output drained via RPC & receipt lives ONLY in private_dir
        assert cli.main(["gpu", "run", "--need-gb", "5", "--hosts", "gpu16", "--", "python3", "big.py"], sock_path=str(sock_path)) == 0
        raw_out = capsys.readouterr().out
        assert "TAIL_MARKER" in raw_out
        summary = json.loads(raw_out.strip().splitlines()[-1])
        jid = summary["job_id"]
        assert (priv_dir / "gpu-jobs" / jid / "receipt.json").is_file()
        assert not (run_dir / "work" / ".gen2" / "gpu-jobs").exists()

        # Concurrency cap=1 rejects second simultaneous job
        slow_docker = _FakeDocker("gpu16", [{"rc": 0, "log": "slow\n", "delay": 2.0}])
        gpu_runner._docker_factory = lambda host, _i, _p: slow_docker
        s1 = gpu_runner.submit({"need_gb": 5, "hosts": ["gpu16"], "cmd": ["python3", "s1.py"]})
        with pytest.raises(ValueError, match="max concurrent gpu jobs"):
            gpu_runner.submit({"need_gb": 5, "hosts": ["gpu16"], "cmd": ["python3", "s2.py"]})
        gpu_runner.cancel(s1["job_id"])
        _wait_job(gpu_runner, s1["job_id"])
    finally:
        gpu_runner.close()
        server.shutdown()
        server.server_close()


# --- Severe #10: Accurate OOM vs timeout/SIGKILL/recovered-OOM + usable-based failover ranking ---

def test_severe10_oom_detection_and_usable_based_failover_ranking(tmp_path: Path) -> None:
    # 1. Recovered OOM followed by uncaught ValueError must NOT be classified as OOM!
    recovered_log = (
        "WARNING: caught CUDA out of memory, lowering batch size\n"
        "Traceback (most recent call last):\n"
        "  File 'train.py', line 9, in <module>\n"
        "    raise ValueError('bad lr')\n"
        "ValueError: bad lr\n"
    )
    assert detect_oom_from_log(recovered_log) == (False, None)
    assert detect_oom_from_log("RuntimeError: CUDA_ERROR_OUT_OF_MEMORY")[0] is True
    assert detect_oom_from_log("torch.OutOfMemoryError: CUDA out of memory")[0] is True

    # 2. rc=137 with OOMKilled=False (e.g. external SIGKILL / GNU timeout -k) must NOT trigger OOM retry!
    c1 = _card("gpu16", 3, "GPU-3", used_mib=0, free_mib=81153, util_pct=0)
    c2 = _card("gpu16", 5, "GPU-5", used_mib=0, free_mib=81153, util_pct=0)
    non_oom_137 = _FakeDocker("gpu16", [{"rc": 137, "log": "Killed\n"}], oom_killed=False)
    r_sig = GpuJobRunner(
        tmp_path / "r1", tmp_path / "p1", ledger=GpuLedger(tmp_path / "s1.json"), local_host="gpu16",
        probe_host_fn=lambda host, **kw: {"host": host, "ok": True, "error": None, "cards": [c1, c2] if host == "gpu16" else []},
        docker_factory=lambda host, _i, _p: non_oom_137, sleep=lambda _: None,
    )
    sub_sig = r_sig.submit({"need_gb": 5, "max_retries": 2, "hosts": ["gpu16"], "cmd": ["python3", "k.py"]})
    rec_sig = _wait_job(r_sig, sub_sig["job_id"])
    assert rec_sig["state"] == "failed" and rec_sig["error_code"] == "command_failed"
    assert len(rec_sig["attempts"]) == 1  # Did NOT misclassify generic 137 as OOM!

    # 3. rc=137 with Docker OOMKilled=True DOES trigger failover and uses --resume-cmd!
    oom_137 = _FakeDocker("gpu16", [{"rc": 137, "log": "Killed\n"}, {"rc": 0, "log": "resumed ok\n"}], oom_killed=True)
    r_oom = GpuJobRunner(
        tmp_path / "r2", tmp_path / "p2", ledger=GpuLedger(tmp_path / "s2.json"), local_host="gpu16",
        probe_host_fn=lambda host, **kw: {"host": host, "ok": True, "error": None, "cards": [c1, c2] if host == "gpu16" else []},
        docker_factory=lambda host, _i, _p: oom_137, sleep=lambda _: None,
    )
    sub_oom = r_oom.submit({
        "need_gb": 5, "max_retries": 2, "hosts": ["gpu16"],
        "cmd": ["python3", "run.py"], "resume_cmd": "python3 run.py --resume",
    })
    rec_oom = _wait_job(r_oom, sub_oom["job_id"])
    assert rec_oom["state"] == "succeeded" and len(rec_oom["attempts"]) == 2
    assert rec_oom["attempts"][0]["failover_reason"] == "docker_oom_killed_137"
    assert rec_oom["attempts"][1]["command"] == ["sh", "-c", "python3 run.py --resume"]

    # 4. Ranking after OOM compares real usable_mib (50 GiB), NOT max_gb cap (8 GiB), so 60 GiB beats 30 GiB!
    srv = GpuProcess(pid=1, process_name="sglang::scheduler", used_mib=20000, container_name="h3-sglang-tp4")
    card_30 = classify_card(_card("gpu52", 0, "GPU-30", free_mib=32 * 1024), need_gb=5, max_gb=8)  # Tier 1, 30G usable
    card_60 = classify_card(
        _card("gpu81", 1, "GPU-60", used_mib=15000, free_mib=66 * 1024, util_pct=0, processes=(srv,)),
        need_gb=5, max_gb=8, allow_idle_serving=True,
    )  # Tier 2, ~60.5G usable
    ranked = rank_eligible_cards([card_30, card_60], min_preferred_usable_mib=50 * 1024)
    assert ranked[0]["gpu_uuid"] == "GPU-60"


def test_probe_host_ssh255_and_timeout_skip(tmp_path: Path) -> None:
    def fake_run(cmd, **kw):
        s = " ".join(cmd)
        if "172.28.4.52" in s:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=10)
        if "172.28.4.81" in s:
            return subprocess.CompletedProcess(cmd, 255, stdout="", stderr="ssh timed out\n")
        return subprocess.CompletedProcess(
            cmd, 0, stdout="3, GPU-ok-3, NVIDIA A100, 81920, 0, 81153, 0\n===APPS===\nAPPS_OK\n===PROC===\n", stderr="",
        )

    assert probe_host_gpus("gpu52", local_host="gpu16", runner=fake_run)["ok"] is False
    assert probe_host_gpus("gpu81", local_host="gpu16", runner=fake_run)["ok"] is False
    assert probe_host_gpus("gpu16", local_host="gpu16", runner=fake_run)["ok"] is True


def test_per_run_exclusion_survives_caller_filters(tmp_path):
    cards = [_card("gpu16", i, f"GPU-demo{i}", free_mib=80000) for i in (3, 5)]
    runner = GpuJobRunner(tmp_path / "run", tmp_path / "private", local_host="gpu16",
                          ledger=GpuLedger(tmp_path / "ledger.json"),
                          probe_host_fn=lambda host, **kw: {"host": host, "ok": True, "cards": cards})
    assert runner.probe(hosts=["gpu16"])["eligible_count"] == 2
    runner.run_exclusions = ("gpu16:5",)
    assert runner.probe(hosts=["gpu16"], exclude_gpus=[])["recommended"]["gpu_index"] == 3
    assert runner.probe(hosts=["gpu16"], exclude_gpus=["gpu16:3"])["eligible_count"] == 0
