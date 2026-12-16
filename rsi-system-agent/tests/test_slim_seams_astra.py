"""Phase 8 Astra Red-Team zero-boundary-mock seam regression tests ([S1]-[S16], [M1]-[M4])."""
from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "integrations") not in sys.path:
    sys.path.insert(0, str(REPO / "integrations"))


# [S1] Host snapshot must stay inside run_dir/_host_snapshot, preserve run_dir files, and honor snapshot_env(dir, meta)
def test_s1_snapshot_preserves_run_dir_and_env_contract(tmp_path: Path) -> None:
    from integrations.ouroboros_core.snapshot import create_host_snapshot, snapshot_env

    src = tmp_path / "repo"
    (src / "scripts").mkdir(parents=True)
    (src / "scripts/ouroboros_run.py").write_text("print('ok')\n", encoding="utf-8")
    run_dir = tmp_path / "run-s1"
    run_dir.mkdir()
    marker = run_dir / "KEEP_ME.txt"
    marker.write_text("precious-results\n", encoding="utf-8")

    meta = create_host_snapshot(src, run_dir)
    assert marker.read_text(encoding="utf-8") == "precious-results\n"
    snap_dir = Path(meta["snapshot_path"])
    assert snap_dir == (run_dir / "_host_snapshot").resolve()
    assert (snap_dir / "scripts/ouroboros_run.py").is_file()
    assert meta["snapshot_dir"] == meta["snapshot_path"]

    env2 = snapshot_env(snap_dir, meta, base_env={"PATH": "/usr/bin"})
    assert env2["GEN2_FROZEN_SNAPSHOT_ACTIVE"] == "1"
    assert env2["GEN2_FROZEN_SNAPSHOT_PATH"] == str(snap_dir)
    assert str(snap_dir) in env2["PYTHONPATH"]
    assert json.loads(env2["GEN2_FROZEN_SNAPSHOT_META"])["snapshot_path"] == str(snap_dir)

    env1 = snapshot_env(meta, base_env={"PATH": "/usr/bin"})
    assert env1["GEN2_SNAPSHOT_DIR"] == str(snap_dir)


# [S2] Docker.read returns CompletedProcess; Runner + Docker bind (host_path, container_path, ro) + /workspace
def test_s2_docker_read_contract_and_explicit_runner_mounts(tmp_path: Path) -> None:
    from integrations.ouroboros_core.box import Docker, Limits
    from integrations.ouroboros_core.runner import Runner
    from integrations.ouroboros_ops.kaggle_runtime import public_mounts

    dk = Docker(image="gen2-dev:full")
    res = dk.read(["/bin/true"])
    assert isinstance(res, subprocess.CompletedProcess) and res.returncode == 0

    # public_mounts calls box.read(("test", "-e", ...)).returncode directly
    fake_disk4 = tmp_path / "disk4"
    data_dir = fake_disk4 / "comp" / "data"
    data_dir.mkdir(parents=True)
    import integrations.ouroboros_ops.kaggle_runtime as kr

    orig_disk4 = kr.DISK4
    kr.DISK4 = fake_disk4
    try:
        pm = public_mounts({"data": data_dir}, tmp_path / "run", tmp_path / "priv", dk)
        assert pm == {"/inputs/data": data_dir.resolve()}
    finally:
        kr.DISK4 = orig_disk4

    captured: list[list[str]] = []

    def fake_read(cmd, timeout=15.0):
        argv = list(cmd)
        captured.append(argv)
        if "run" in argv or "create" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout="b" * 64 + "\n", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    dk.read = fake_read  # type: ignore[method-assign]
    run_dir, priv_dir = tmp_path / "run-s2", tmp_path / "priv-s2"
    (run_dir / "public-config").mkdir(parents=True)
    priv_dir.mkdir()
    (priv_dir / "RUN.json").write_text(json.dumps({"host": "gpu16", "session_id": "s2", "box_stopped": True}), encoding="utf-8")

    class _MinHost:
        run = run_dir
        private = priv_dir
        deadline = time.time() + 300
        direction = 1
        external_tools_allowed = False
        box_stopped = True
        container = None
        lease = None
        mounted_assets: set[str] = set()
        gpu_borrow_mode = "dedicated"
        assets = SimpleNamespace(mounts=lambda: [])

    from integrations.ouroboros_core.executor import Pi
    pi = Pi("director", extensions=())

    dk.attach = lambda cid, log: SimpleNamespace(poll=lambda: 0, terminate=lambda: None, wait=lambda **k: 0)  # type: ignore[method-assign]
    runner = Runner(_MinHost(), dk, "kaggle", pi, tmp_path / "socks", lambda: True, SimpleNamespace(limits=Limits(cpus=2), gpu=False, worker="gpu16"), {"/inputs/gen2": run_dir / "public-config"})
    with (priv_dir / "pi.log").open("wb") as log:
        runner.start("cpu", False, log)

    run_cmd = next(c for c in captured if "create" in c)
    assert run_cmd[run_cmd.index("--entrypoint") + 1] == "/usr/local/bin/gen2-entrypoint"
    start = run_cmd.index("/usr/bin/timeout")
    assert run_cmd[start + 1] == "--kill-after=5s" and run_cmd[start + 2].endswith("s")
    assert run_cmd[start + 3:] == pi.argv("s2")
    assert any("target=/run/rsi," in item for item in run_cmd)
    assert not any("exec" in cmd or "sleep" in cmd for cmd in captured)
    mounts_args = [run_cmd[i + 1] for i, tok in enumerate(run_cmd) if tok == "--mount"]
    assert any("target=/inputs/gen2," in m and str(run_dir / "public-config") in m for m in mounts_args)
    assert any("target=/work" in m and str(run_dir / "work") in m for m in mounts_args)
    assert not any("target=i," in m for m in mounts_args)


# [S3] Dedicated GPU claim uses real inventory, worker=auto succeeds without AttributeError, multi-GPU UUIDs pass to Docker
def test_s3_gpu_ledger_probe_auto_worker_and_multi_gpu_uuid(tmp_path: Path) -> None:
    from integrations.ouroboros_core._gpu import Card, GpuContract, GpuLedger
    from integrations.ouroboros_core.box import Docker
    from integrations.ouroboros_ops.run_preflight import resolve_worker

    cards = {
        0: Card(0, "GPU-1111", "NVIDIA A100-SXM4-80GB", 81920, 80000, 0),
        1: Card(1, "GPU-2222", "NVIDIA A100-SXM4-80GB", 81920, 80000, 0),
    }
    ledger = GpuLedger(tmp_path / "gpu_sched.json", run_id="run-s3", host="gpu16", probe_fn=lambda _h=None: cards)
    lease = ledger.acquire("initial", contract=GpuContract(min_free_gib=40.0, gpu_count=2), count=2, indices=(0, 1))
    assert lease["gpu_uuids"] == ["GPU-1111", "GPU-2222"]
    assert lease["gpu_indices"] == [0, 1]
    assert Docker.gpu_device_arg(lease) == '"device=GPU-1111,GPU-2222"'

    # worker=auto reads ledger.snapshot() without AttributeError
    inv = {"gpu81": [{"index": 0, "uuid": "GPU-8888", "name": "NVIDIA A100-SXM4-80GB", "total_mib": 81920, "free_mib": 80000, "used_mib": 0}]}
    chosen = resolve_worker("auto", contract=GpuContract(min_free_gib=40.0, gpu_count=1), gpu=True, ledger=ledger, probe=lambda: inv)
    assert chosen == "gpu81"


# [S4] Docker remove failure (SSH 255) must keep lease active and box_stopped=False; unified state fields
def test_s4_unverified_docker_remove_retains_gpu_lease_and_blocks_seal(tmp_path: Path) -> None:
    from integrations.ouroboros_core._gpu import Card, GpuContract, GpuLedger
    from integrations.ouroboros_core.runner import Runner

    run_dir, priv_dir = tmp_path / "run-s4", tmp_path / "priv-s4"
    (run_dir / "work").mkdir(parents=True)
    priv_dir.mkdir()
    (priv_dir / "RUN.json").write_text(json.dumps({"host": "gpu16", "session_id": "s4", "box_stopped": True}), encoding="utf-8")

    ledger = GpuLedger(tmp_path / "gpu_s4.json", run_id="run-s4", host="gpu16")
    c0 = Card(0, "GPU-S4", "NVIDIA A100-SXM4-80GB", 81920, 80000, 0)
    lease = ledger.claim("gpu16", "run-s4", 10, time.time() + 600, GpuContract(40.0), {0: c0}, container_name="box-s4")

    class _FailingDocker:
        image = "gen2-dev:full"
        image_profile = "full"
        def stop(self, cid): return "unknown"
        def remove(self, cid): raise RuntimeError("ssh exit 255")
        def inspect(self, cid): return "unknown"
        def active_jobs(self, cid): return []

    host = SimpleNamespace(run=run_dir, private=priv_dir, deadline=time.time() + 600, direction=1, external_tools_allowed=False, box_stopped=False, container="c" * 64, lease=lease, last_error=None, gpu_borrow_mode="dedicated", assets=SimpleNamespace(mounts=lambda: []))
    pi = SimpleNamespace(extensions=(), context=None)
    runner = Runner(host, _FailingDocker(), "kaggle", pi, tmp_path / "socks", lambda: True, SimpleNamespace(), {}, ledger=ledger)
    runner.name, runner.container_name, runner.lease = "c" * 64, "box-s4", lease

    assert runner.stop("research_deadline") is False
    assert len(ledger.active_leases(host="gpu16")) == 1
    saved = json.loads((priv_dir / "RUN.json").read_text(encoding="utf-8"))
    assert saved["box_stopped"] is False
    assert saved["container_id"] == "c" * 64 and saved["container"] == "c" * 64
    assert saved["lease"] is not None and saved["gpu_lease"] is not None
    # release_container accepts reason= keyword and refuses when inspect returns unknown
    assert ledger.release_container(lease, lambda _c: "unknown", reason="outer_cleanup") is False
    assert len(ledger.active_leases(host="gpu16")) == 1


# [S5] Dynamic GPU borrow atomic cross-process reservation, multi-GPU busy set, and unverified cleanup retention
def test_s5_dynamic_borrow_atomic_slot_and_multi_gpu_exclusion(tmp_path: Path) -> None:
    from integrations.ouroboros_core._gpu import Card, GpuContract, GpuLedger
    from integrations.ouroboros_core.gpu_runner import GpuJobRunner, RawGpuCard

    ledger = GpuLedger(tmp_path / "sched_s5.json")
    # Exclusive 2-GPU lease must block BOTH GPU-0 and GPU-1 (not just first UUID!)
    inv = {
        0: Card(0, "GPU-A0", "NVIDIA A100-SXM4-80GB", 81920, 80000, 0),
        1: Card(1, "GPU-A1", "NVIDIA A100-SXM4-80GB", 81920, 80000, 0),
    }
    ledger.claim_group("gpu16", "excl-run", 1, time.time() + 600, GpuContract(40.0, gpu_count=2), inv, container_name="excl-box", count=2)

    raw_cards = [
        RawGpuCard("gpu16", 0, "GPU-A0", "A100", 81920, 0, 81920, 0),
        RawGpuCard("gpu16", 1, "GPU-A1", "A100", 81920, 0, 81920, 0),
        RawGpuCard("gpu16", 2, "GPU-A2", "A100", 81920, 0, 81920, 0),
    ]
    probe_fn = lambda h: raw_cards if h == "gpu16" else []

    class _StubDocker:
        def __init__(self, rm_ok: bool = True): self.rm_ok = rm_ok
        def stop(self, c): return "not_running" if self.rm_ok else "unknown"
        def remove(self, c): return self.rm_ok
        def inspect(self, c): return "removed" if self.rm_ok else "unknown"

    r1 = GpuJobRunner(tmp_path / "r1", tmp_path / "p1", enabled=True, ledger=ledger, probe_host_fn=probe_fn, docker_factory=lambda *a: _StubDocker(False), local_host="gpu16")
    r2 = GpuJobRunner(tmp_path / "r2", tmp_path / "p2", enabled=True, ledger=ledger, probe_host_fn=probe_fn, docker_factory=lambda *a: _StubDocker(True), local_host="gpu16")

    # Probe excludes BOTH GPU-A0 and GPU-A1, leaving only GPU-A2
    p = r1.probe(hosts=("gpu16",), need_gb=50.0)
    assert [c["uuid"] for c in p["candidates"]] == ["GPU-A2"]

    # Reserve borrow slot on GPU-A2 via r1; r2 cannot reserve GPU-A2 simultaneously!
    slot_id, _, _ = ledger.reserve_borrow_slot(host="gpu16", gpu_index=2, gpu_uuid="GPU-A2", job_id="j1", run_id="r1", container_name="gen2-gpu-j1", fresh_usable_mib=70000, requested_budget_mib=70000, need_mib=50000, expires_at=time.time() + 600)
    assert r2.probe(hosts=("gpu16",), need_gb=50.0)["candidates"] == []

    # Unverified remote cleanup retains slot (marked cleanup_unverified), verified cleanup releases it
    ok, _ = r1._release_slot_after_cleanup("gpu16", "gen2-gpu-j1", slot_id)
    assert ok is False and ledger.snapshot()[1][0]["status"] == "cleanup_unverified"
    ok2, _ = r2._release_slot_after_cleanup("gpu16", "gen2-gpu-j1", slot_id)
    assert ok2 is True and ledger.snapshot()[1] == []


# [S6] EvalQueue executes real two-stage (score + delivery) subprocess judge commands and writes host/eval/
def test_s6_eval_queue_two_stage_ruler_and_unified_dir(tmp_path: Path) -> None:
    from integrations.ouroboros_core.eval_queue import EvalQueue

    host_dir, work_dir = tmp_path / "priv" / "host", tmp_path / "work"
    host_dir.mkdir(parents=True)
    work_dir.mkdir()
    (work_dir / "cand.py").write_text("x = 1\n", encoding="utf-8")

    score_cmd = lambda row, art: [sys.executable, "-c", "import json; print(json.dumps({'dev_score': 0.876, 'proxy_score': 0.85}))"]
    deliv_cmd = lambda row, art: [sys.executable, "-c", "import json; print(json.dumps({'delivery_ready': True, 'passed': True}))"]
    eq = EvalQueue(host_dir, work_dir, ("auc", "cv5", 42), time.time() + 600, stages=[("score", 30, score_cmd), ("delivery", 30, deliv_cmd)])
    try:
        sub = eq.submit({"artifact": "cand.py", "entry": "cand.py", "label": "v1"})
        cid = sub["id"]
        for _ in range(80):
            st = eq.status(cid)
            if st["state"] not in ("queued", "running"):
                break
            time.sleep(0.05)
        st = eq.status(cid)
        assert st["state"] == "scored" and st["dev_score"] == pytest.approx(0.876)
        assert st["delivery"]["delivery_ready"] is True
        assert isinstance(st["identity"], dict) and st["identity"]["entry"] == "cand.py"
        assert (host_dir / "eval" / f"{cid}.json").is_file()
    finally:
        eq.close()


# [S7] Type-C Turn-0 runtime_aliases(spec, public), probe_plan, GpuJobRunner._make_docker/_create_ephemeral_container, remove_container_fail_closed
def test_s7_turn0_probe_aliases_plan_and_fail_closed_cleanup(tmp_path: Path) -> None:
    from integrations.ouroboros_core import turn0_probe
    from integrations.ouroboros_core.gpu_runner import GpuJobRunner, remove_container_fail_closed

    data_root = tmp_path / "data"
    data_root.mkdir()
    f = data_root / "train.csv"
    f.write_text("a,b\n1,2\n", encoding="utf-8")
    pub = {"/inputs/data": data_root}
    tc = {"runtime": {"python": f"{sys.version_info.major}.{sys.version_info.minor}"}, "turn0": {"kaggle_inputs": {"comp/train.csv": "data/train.csv"}, "imports": ["json"], "files": ["/kaggle/input/comp/train.csv"]}}

    aliases = turn0_probe.runtime_aliases(tc["turn0"], pub)
    assert aliases == {"/kaggle/input/comp/train.csv": f.resolve()}
    plan = turn0_probe.probe_plan(tc, {**pub, **aliases})
    assert plan["imports"] == ["json"] and plan["files"] == ["/kaggle/input/comp/train.csv"]

    brw = GpuJobRunner(tmp_path / "run", tmp_path / "priv", enabled=False, public_mounts={**pub, **aliases}, local_host="gpu16")
    dk = brw._make_docker("gpu16")
    seen_cmds: list[list[str]] = []
    dk.read = lambda cmd, timeout=15.0: (seen_cmds.append(list(cmd)), subprocess.CompletedProcess(cmd, 0, stdout=("d" * 64 + "\n") if "create" in cmd else "", stderr=""))[1]  # type: ignore[method-assign]
    cid = brw._create_ephemeral_container(dk, host="gpu16", container_name="turn0-test", command=["python", "-c", "print(1)"], scratch=tmp_path / "scr", card=None, timeout_sec=30)
    assert cid == "d" * 64 and any("create" in c for c in seen_cmds)

    dk.stop = lambda c: "removed"  # type: ignore[method-assign]
    rm_ok, det = remove_container_fail_closed(dk, "turn0-test")
    assert rm_ok is True and det is None


# [S8] Main account zhitaoz strictly rejects string "false" / "true" / int 1 for allow_main_account_explicit_ack
def test_s8_zhitaoz_strict_bool_rejects_string_false() -> None:
    from integrations.ouroboros_core.profile import parse_profile

    for bad_ack in ("false", "true", 1, 0):
        raw = {"schema_version": "gen2-profile/v1", "line": "kaggle-live", "target": {"competition_or_board": "demo", "mode": "live"}, "submission": {"enabled": True, "accounts": ["zhitaoz"], "allow_main_account_explicit_ack": bad_ack}}
        with pytest.raises(ValueError, match="boolean"):
            parse_profile(raw)
    ok_raw = {"schema_version": "gen2-profile/v1", "line": "kaggle-live", "target": {"competition_or_board": "demo", "mode": "live"}, "submission": {"enabled": True, "accounts": ["zhitaoz"], "allow_main_account_explicit_ack": True}}
    parsed = parse_profile(ok_raw)
    assert parsed["submission"]["allow_main_account_explicit_ack"] is True


# [S9] Resume policy catches drift on flat fields (submission, quota_limit, auth_mode) & RequestBudget rejects binding conflict
def test_s9_resume_policy_full_compare_and_budget_binding_check(tmp_path: Path) -> None:
    from integrations.ouroboros_core.model_budget import Pricing, RequestBudget
    from integrations.ouroboros_core.profile import validate_resume_policy

    base = {"line": "kaggle-live", "auth_mode": "subscription", "model": "gpt-6.2-sol", "quota_limit": 50.0, "submission": {"enabled": False, "accounts": []}, "startpoint": {"mode": "warm", "purity_tag": "warm_carryover", "tree_enabled": True}}
    same_on_resume = {**base, "startpoint": {"mode": "resume", "purity_tag": "resume", "resume_run_dir": "/tmp/x", "tree_enabled": True}}
    validate_resume_policy(base, same_on_resume)  # allowed resume changes only

    with pytest.raises(ValueError, match="submission"):
        validate_resume_policy(base, {**same_on_resume, "submission": {"enabled": True, "accounts": ["acct1"]}})
    with pytest.raises(ValueError, match="quota_limit"):
        validate_resume_policy(base, {**same_on_resume, "quota_limit": 99.0})

    pr = Pricing("m1", 32000, 1024, "1", "2")
    db = tmp_path / "budget.sqlite"
    RequestBudget(db, "run-b1", time.time() + 300, max_requests=10, max_cost_usd="5", account="a1", account_max_cost_usd="20", account_max_in_flight=2, max_in_flight=2, pricing=pr)
    with pytest.raises(ValueError, match="binding"):
        RequestBudget(db, "run-b1", time.time() + 300, max_requests=99, max_cost_usd="5", account="a1", account_max_cost_usd="20", account_max_in_flight=2, max_in_flight=2, pricing=pr)


# [S10] Submissions handles fixture=False with real KaggleBridge enqueue/tick, start()->Thread, stopped Event, and 2-tuple closeout_platform
def test_s10_submissions_live_bridge_lifecycle_and_closeout(tmp_path: Path) -> None:
    from integrations.ouroboros_core.platform import Submissions, closeout_platform

    calls: list[tuple] = []

    class _FakeBridge:
        host = tmp_path
        def enqueue(self, cid, kind, identity, pred=None, *, account=None):
            calls.append(("enqueue", cid, kind, account))
            return {"phase": "submitted", "ref": f"ref-{cid}"}
        def tick(self):
            calls.append(("tick",))
        def submission_status(self):
            return {"items": []}

    row = {"id": "c1", "state": "scored", "dev_score": 0.9, "identity": {"kind": "file", "sha256": "aa", "entry": "s.csv", "entry_sha256": "aa"}, "test_pred": "evidence/c1/test_pred.csv", "delivery": {"passed": True}}
    evals = SimpleNamespace(rows=lambda: [row], status=lambda cid: row)
    (tmp_path / "priv").mkdir(parents=True, exist_ok=True)
    subs = Submissions(tmp_path / "priv", evals, time.time() + 300, time.time() + 600, bridge=_FakeBridge(), fixture=False, account_order=["test1"])
    assert subs.fixture is None
    subs.request("c1", "mid")
    subs.tick()
    assert ("enqueue", "c1", "mid", "test1") in calls and ("tick",) in calls

    t = subs.start()
    assert isinstance(t, threading.Thread) and hasattr(subs, "stopped")
    subs.stopped.set()
    t.join(timeout=3.0)

    host = SimpleNamespace(run=tmp_path, private=tmp_path / "priv", evals=evals, direction=1, deadline=time.time() + 300, submission_end=time.time() + 600, platform_policy={"account_order": ["test1"], "accounts": {"test1": "test"}}, public_scores=lambda: {})
    t0 = {"id": "t0", "identity": {"kind": "file", "sha256": "00", "entry": "t0.csv", "entry_sha256": "00"}, "dev_score": 0.5}
    sel, co = closeout_platform(host, _FakeBridge(), subs, t0, "kaggle", allow_test_account_final=True)
    assert sel["refs"] == ["c1"] and isinstance(co, dict) and co["selected"]["refs"] == ["c1"]


# [S11] Normal runner completion writes phase="sealed"; write_late_scores supports both 2-arg and 4-arg signatures
def test_s11_runner_seals_phase_and_write_late_scores_compat(tmp_path: Path) -> None:
    from integrations.ouroboros_core.board import write_late_scores
    from integrations.ouroboros_core.runner import Runner

    run_dir, priv_dir = tmp_path / "run-s11", tmp_path / "priv-s11"
    (run_dir / "work").mkdir(parents=True)
    priv_dir.mkdir()
    (priv_dir / "RUN.json").write_text(json.dumps({"host": "gpu16", "session_id": "s11", "box_stopped": True}), encoding="utf-8")

    class _OkDocker:
        image = "gen2-dev:full"
        image_profile = "full"
        def stage_scratch(self, rid): return tmp_path / "scr"
        def create(self, *a, **kw): return "e" * 64
        def attach(self, *a, **kw): return SimpleNamespace(poll=lambda: 0, terminate=lambda: None, wait=lambda **k: 0)
        def stop(self, c): return "removed"
        def remove(self, c): return True
        def inspect(self, c): return "removed"
        def active_jobs(self, c): return []

    t0 = {"id": "t0", "identity": {"kind": "file", "sha256": "00", "entry": "t0.py", "entry_sha256": "00"}, "dev_score": 0.5}
    host = SimpleNamespace(run=run_dir, private=priv_dir, evals=SimpleNamespace(rows=lambda: []), deadline=time.time() + 300, direction=1, external_tools_allowed=False, box_stopped=True, container=None, lease=None, finish_requested=True, phase="starting", last_error=None, gpu_borrow_mode="dedicated", assets=SimpleNamespace(mounts=lambda: []), public_scores=lambda: {}, action=lambda: {}, heartbeat=lambda: None)
    pi = SimpleNamespace(extensions=(), context=None, argv=lambda *a, **kw: ["true"])
    runner = Runner(host, _OkDocker(), "kaggle", pi, tmp_path / "socks", lambda: True, SimpleNamespace(gpu=False, poll_interval=0.01, final_slots=1), {})
    runner.run(t0)
    st = json.loads((priv_dir / "RUN.json").read_text(encoding="utf-8"))
    assert st["phase"] == "sealed" and host.phase == "sealed"

    tree = tmp_path / "TREE.md"
    n = write_late_scores(tree, "run-s11", {"c1": {"public_lb_verified": {"ref": "ref1", "score": 0.912}}}, "auc")
    assert n == 1 and "0.912" in tree.read_text(encoding="utf-8")
    assert write_late_scores(tree, "run-s11", {"c1": {"public_lb_verified": {"ref": "ref1", "score": 0.912}}}, "auc") == 0
    sjson = tmp_path / "late.json"
    write_late_scores(sjson, {"c1": 0.9})
    assert json.loads(sjson.read_text(encoding="utf-8")) == {"c1": 0.9}


# [S12] KaggleProcess.stage binds frozen binding.task.type_c approved_sources/forbid_patterns/baseline & require_baseline_sources
def test_s12_type_c_stage_enforces_frozen_approved_sources_and_baseline(tmp_path: Path) -> None:
    from integrations.ouroboros_ops.kaggle_account import KaggleProcess
    from integrations.ouroboros_ops.kaggle_bridge import PlatformRejected

    t0 = tmp_path / "t0"
    t0.mkdir()
    (t0 / "kernel-metadata.json").write_text(json.dumps({"id": "u/base", "title": "base", "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": False, "dataset_sources": ["org/base-ds"], "kernel_sources": [], "model_sources": []}), encoding="utf-8")
    (t0 / "run.py").write_text("print('base')\n", encoding="utf-8")

    cand = tmp_path / "cand"
    cand.mkdir()
    (cand / "kernel-metadata.json").write_text(json.dumps({"id": "u/cand", "title": "cand", "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": False, "dataset_sources": ["evil/unapproved-ds"], "kernel_sources": [], "model_sources": []}), encoding="utf-8")
    (cand / "run.py").write_text("print('cand')\n", encoding="utf-8")

    binding = SimpleNamespace(t0=t0, root=tmp_path, task=SimpleNamespace(type_c={"approved_sources": {"dataset_sources": ["org/base-ds"], "kernel_sources": [], "model_sources": []}, "forbid_patterns": ["SECRET_LEAK"], "require_gpu": True}))
    kp = KaggleProcess(sys.executable, None, outbox=tmp_path / "outbox", api_factory=lambda acct: object())
    with pytest.raises(PlatformRejected) as exc:
        kp.stage({"id": "c1", "artifact_path": str(cand), "account": "u", "competition": "demo", "require_baseline_sources": True}, binding)
    assert exc.value.public_detail and ("missing_baseline_sources" in exc.value.public_detail or "unapproved_source" in exc.value.public_detail)


# [S13] Assets rejects path escape (../) and MUST invoke injected verifier before staging
def test_s13_assets_path_escape_blocked_and_verifier_invoked(tmp_path: Path) -> None:
    from integrations.ouroboros_core.assets import Assets

    cat = tmp_path / "catalog"
    cat.mkdir()
    (tmp_path / "secret.txt").write_text("TOP_SECRET", encoding="utf-8")
    (cat / "good_model").write_text("weights", encoding="utf-8")

    seen: list[str] = []

    class _StrictVerifier:
        def plan(self, aid, row, path, *, source, kaggle_ref, deadline):
            seen.append(f"plan:{aid}")
            raise PermissionError("asset_license_denied")

    assets = Assets(tmp_path / "priv", "gpu16", {}, catalog=cat, enabled=True, verifier=_StrictVerifier())
    with pytest.raises(PermissionError, match="path escape"):
        assets.request("../secret.txt")
    with pytest.raises(PermissionError, match="asset_license_denied"):
        assets.request("good_model")
    assert seen == ["plan:good_model"]
    assert not (tmp_path / "priv/staged-assets").exists() or list((tmp_path / "priv/staged-assets").iterdir()) == []


# [S14] Pricing.prepare clamps max_output_tokens in upstream JSON & relay settles cache_creation_input_tokens
def test_s14_relay_clamps_max_output_tokens_and_settles_cache_write(tmp_path: Path) -> None:
    from integrations.ouroboros_core._relay_support import _counts
    from integrations.ouroboros_core.model_budget import Pricing

    pr = Pricing("m1", 32000, 32, "1", "10", cached_input_per_million="0.1", cache_write_per_million="5")
    body_over = json.dumps({"model": "m1", "max_output_tokens": 10000, "input": "hi"}).encode("utf-8")
    out_bytes, _, _ = pr.prepare(body_over, "/v1/responses")
    assert json.loads(out_bytes)["max_output_tokens"] == 32

    body_missing = json.dumps({"model": "m1", "input": "hi"}).encode("utf-8")
    out_bytes2, _, _ = pr.prepare(body_missing, "/v1/responses")
    assert json.loads(out_bytes2)["max_output_tokens"] == 32

    inp, out, cached, cwrite = _counts({"input_tokens": 1000, "output_tokens": 100, "cache_read_input_tokens": 200, "cache_creation_input_tokens": 400})
    assert (inp, out, cached, cwrite) == (1000, 100, 200, 400)
    assert pr.price(inp, out, cached, cwrite) > pr.price(inp, out, cached, 0)


# [S15] Relay HTTP enforces director_token, forbidden_endpoints, max_calls_per_run, 429 retry, exception refund, expired reservation pruning
def test_s15_relay_http_auth_429_retry_exception_refund_and_expiry(tmp_path: Path) -> None:
    from integrations.ouroboros_core.model_budget import Pricing, RequestBudget
    from integrations.ouroboros_core.model_relay import ModelGatewayRoute, ModelRelay, PoolLeg, UnixHTTPConnection, serve

    pr = Pricing("alt-m", 32000, 128, "1", "2")
    bud = RequestBudget(tmp_path / "b.sqlite", "run-s15", time.time() + 300, max_requests=10, max_cost_usd="5", account="a1", account_max_cost_usd="10", account_max_in_flight=1, max_in_flight=1, pricing=pr)
    # Expired reservation must NOT block new reserve()
    t_exp = bud.reserve(100, ttl_sec=1.0)
    with bud.transaction() as c:
        c.execute("UPDATE reservation SET expires=? WHERE id=?", (time.time() - 5.0, t_exp))
    t_live = bud.reserve(100)
    bud.settle(t_live, None)

    attempts = {"n": 0}

    class _FlakyResp:
        def __init__(self, status: int, body: bytes):
            self.status, self._b = status, body
        def getheaders(self): return [("Content-Type", "application/json")]
        def getheader(self, k, d=""): return "application/json" if k.lower() == "content-type" else d
        def read(self, n=-1): return self._b

    class _FlakyTransport:
        def request(self, ep, body, sess, timeout):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise ConnectionResetError("upstream reset")
            if attempts["n"] == 2:
                return None, _FlakyResp(429, b"rate limited")
            return None, _FlakyResp(200, json.dumps({"usage": {"input_tokens": 10, "output_tokens": 5, "cache_creation_input_tokens": 4}}).encode())

    route = ModelGatewayRoute(transport=_FlakyTransport(), pricing=pr, account="a1", endpoint="/v1/messages", caller_scope="director_only", director_token="secret-tok", max_calls_per_run=1, max_concurrent_calls=1, forbidden_endpoints=("/v1/messages/count_tokens",), pool_legs=(PoolLeg("personal", _FlakyTransport(), "alt-m", pr, "a1", "/v1/messages"),))
    sock = tmp_path / "relay.sock"
    srv = ModelRelay(sock, None, tmp_path / "audit.jsonl", budget=bud, model_gateways={"alt-m": route}, retries=2, retry_backoffs=(0.0,), sleep=lambda _: None)

    def _post(path: str, headers: dict[str, str]):
        conn = UnixHTTPConnection(sock, timeout=5)
        conn.request("POST", path, body=json.dumps({"model": "alt-m"}).encode(), headers={"Content-Type": "application/json", **headers})
        r = conn.getresponse()
        data = r.read()
        conn.close()
        return r.status, json.loads(data)

    with serve(srv):
        assert _post("/v1/messages/count_tokens", {"X-Gen2-Director-Token": "secret-tok"})[0] == 403
        assert _post("/v1/messages", {})[0] == 403
        # Attempt 1 raises ConnectionResetError -> reservation refunded (in_flight == 0)
        assert _post("/v1/messages", {"X-Gen2-Director-Token": "secret-tok"})[0] == 502
        assert bud.status()["in_flight"] == 0
        # Attempt 2 returns 429 -> retries to attempt 3 -> 200 OK
        assert _post("/v1/messages", {"X-Gen2-Director-Token": "secret-tok"})[0] == 200
        # Now max_calls_per_run=1 reached -> 429
        assert _post("/v1/messages", {"X-Gen2-Director-Token": "secret-tok"})[0] == 429


# [S16] Engine memory v2 contract: parse_profile preserves memory + memory_bindings, runner declares capability
def test_s16_engine_memory_v2_profile_preservation_and_capability() -> None:
    from integrations.ouroboros_core.context import MEMORY_CONTRACT_VERSION
    from integrations.ouroboros_core.profile import parse_profile
    from integrations.ouroboros_ops import launch_memory
    import scripts.ouroboros_run as run_mod

    assert MEMORY_CONTRACT_VERSION == "memory-v2" and launch_memory.MEMORY_CONTRACT_VERSION == "memory-v2"
    assert run_mod.RUNNER_CAPABILITIES["memory_v2"] is True
    assert "memory_context" in Path(run_mod.__file__).read_text(encoding="utf-8")

    raw = {
        "schema_version": "gen2-profile/v1",
        "line": "kaggle-live",
        "target": {"competition_or_board": "demo", "mode": "live"},
        "memory": {"sources": [{"source_id": "run:r1", "parts": ["tree"]}], "delivery_mode": "manual"},
        "memory_bindings": [{"run_id": "r1", "tree_path": "/tmp/TREE_NEXT.md"}],
    }
    parsed = parse_profile(raw)
    assert parsed["memory"]["sources"][0]["source_id"] == "run:r1"
    assert parsed["memory_bindings"] == [{"run_id": "r1", "tree_path": "/tmp/TREE_NEXT.md"}]


# [M1] DeepResearch provider order, shared daily quota across runs, and URL finish not consuming submit quota
def test_m1_dr_provider_order_daily_quota_and_independent_finish(tmp_path: Path) -> None:
    from integrations.ouroboros_core.deep_research import DeepResearchError, DeepResearchManager, resolve_dr_providers

    provs, default = resolve_dr_providers("chatgpt_dr", ["chatgpt_dr", "gemini_dr"])
    assert default == "chatgpt_dr" and provs == ("chatgpt_dr", "gemini_dr")

    ledger = tmp_path / "daily.json"
    calls: list[dict] = []
    dr1 = DeepResearchManager(tmp_path / "r1", tmp_path / "p1", live=True, max_per_run=5, max_per_day=1, daily_ledger_path=ledger, runner=lambda j: (calls.append(j), {"report": "ok"})[1])
    dr2 = DeepResearchManager(tmp_path / "r2", tmp_path / "p2", live=True, max_per_run=5, max_per_day=1, daily_ledger_path=ledger, runner=lambda j: (calls.append(j), {"report": "ok"})[1])

    dr1.submit("topic-1", provider="chatgpt_dr")
    dr1.wait_all(timeout=5.0)
    with pytest.raises(DeepResearchError) as exc:
        dr2.submit("topic-2", provider="chatgpt_dr")
    assert exc.value.error_code == "dr_daily_quota_exhausted"

    # URL finish does NOT consume submit quota and invokes operation="finish"
    fin = dr2.finish("https://chatgpt.com/c/existing-conv", provider="chatgpt_dr")
    dr2.wait_all(timeout=5.0)
    assert fin["operation"] == "finish" and fin["consumes_quota"] is False
    assert dr2.list_jobs()["used"] == 0


# [M2] BatchLLM accepts deadline=, enforces atomic concurrent budget reservation, and supports JSONL workspace I/O
def test_m2_batch_llm_deadline_atomic_reservation_and_jsonl(tmp_path: Path) -> None:
    from integrations.ouroboros_core.batch_llm import BatchLLM, BatchLLMError

    run_dir, priv_dir = tmp_path / "run-m2", tmp_path / "priv-m2"
    (run_dir / "work").mkdir(parents=True)
    priv_dir.mkdir()
    (run_dir / "work/in.jsonl").write_text('{"prompt":"p1"}\n{"prompt":"p2"}\n', encoding="utf-8")

    started, release = threading.Event(), threading.Event()

    def slow_caller(p, d):
        started.set()
        release.wait(timeout=3.0)
        return {"text": f"ans:{p}", "usage": {"total_tokens": 10, "cost_usd": 0.01}}

    b = BatchLLM(run_dir, priv_dir, {"enabled": True, "max_requests_per_run": 2, "max_tokens_per_run": 50000, "max_cost_usd": 1.0}, deadline=time.time() + 300, caller=slow_caller)
    res_box: dict = {}
    t = threading.Thread(target=lambda: res_box.update(b.run({"input_jsonl": "in.jsonl", "output_jsonl": "out.jsonl"})))
    t.start()
    assert started.wait(timeout=2.0)
    # While first 2-prompt batch is in-flight, concurrent request must fail atomically!
    with pytest.raises(BatchLLMError, match="budget"):
        b.run({"prompts": ["p3"]})
    release.set()
    t.join(timeout=3.0)
    assert res_box["ok"] is True and (run_dir / "work/out.jsonl").is_file()
    assert len((run_dir / "work/out.jsonl").read_text(encoding="utf-8").splitlines()) == 2


# [M3] Container CLI `rsi eval submit` accepts --entry, --oof/--oof-predictions, --test/--test-predictions
def test_m3_cli_eval_submit_passes_entry_oof_test_pred(monkeypatch: pytest.MonkeyPatch) -> None:
    from integrations.ouroboros_core import cli

    sent: list[tuple[str, dict]] = []
    monkeypatch.setattr(cli, "call", lambda op, d: (sent.append((op, d)), {"ok": True, "id": "e-1"})[1])
    rc = cli.main(["eval", "submit", "cand_dir", "--entry", "run.py", "--oof-predictions", "oof.csv", "--test-predictions", "test.csv", "--label", "exp1"])
    assert rc == 0 and sent == [("eval.submit", {"artifact": "cand_dir", "entry": "run.py", "oof": "oof.csv", "test_pred": "test.csv", "label": "exp1"})]


# [M4] Sibling readonly_notes_bundle/ resolved identically by preflight and runtime -> /inputs/gen2/prior-notes & has_prior_notes=True
def test_m4_prior_notes_bundle_mounted_and_reflected_in_opening(tmp_path: Path) -> None:
    from integrations.ouroboros_core.executor import opening
    from integrations.ouroboros_ops.run_routing import resolve_prior_notes_mount

    tree = tmp_path / "TREE.md"
    tree.write_text("# Tree\n", encoding="utf-8")
    bundle = tmp_path / "readonly_notes_bundle"
    bundle.mkdir()
    (bundle / "note.md").write_text("prior findings\n", encoding="utf-8")

    mounts, has_pn = resolve_prior_notes_mount(tree)
    assert has_pn is True and mounts == {"/inputs/gen2/prior-notes": bundle.resolve()}
    txt = opening(has_prior_notes=has_pn)
    assert "/inputs/gen2/prior-notes" in txt

def test_pi_entrypoint_contract(tmp_path):
    from dataclasses import replace
    from integrations.ouroboros_core.executor import Pi
    extensions = ("/inputs/pi-extensions/async-runtime.ts", "/inputs/pi-extensions/async-subagent.ts")
    pi = Pi("director", extensions=extensions, skills=("/inputs/skills",), subagent_model="worker", subagent_context_window=32000)
    pi.configure(tmp_path, "task")
    provider = json.loads((tmp_path / "models.json").read_text())["providers"]["gen2"]
    assert provider["baseUrl"] == "http://127.0.0.1:17889/v1"
    assert provider["models"][1]["contextWindow"] == 32000
    assert (tmp_path / "OPENING.md").read_text() == "task"
    assert json.loads((tmp_path / "settings.json").read_text())["defaultProvider"] == "gen2"
    assert "model: gen2/worker" in (tmp_path / "agents/sol-worker.md").read_text()
    assert pi.argv("abc") == [
        "pi", "--offline", "--no-mcp", "--no-extensions", "--extension", extensions[0], "--extension", extensions[1],
        "--skill", "/inputs/skills", "--no-context-files", "--no-prompt-templates", "--no-themes", "--no-approve",
        "--mode", "json", "--thinking", "high", "--agent-dir", "/scratch/pi", "--session-dir", "/work/.pi/sessions",
        "--session-id", "abc", "--provider", "gen2", "--model", "director", "--tools",
        "read,bash,edit,write,grep,ls,bg_start,bg_status,bg_stop,subagent_start,subagent_status,subagent_send,subagent_stop",
        "@/inputs/gen2/OPENING.md"]
    resumed = replace(pi, context={}, skills=()).argv("abc", resume=True, session_file="/work/file", prompt="continue")
    assert resumed[1] == "/inputs/pi-extensions/director.mjs" and "--no-skills" in resumed
    assert resumed[resumed.index("--session")+1] == "/work/file" and resumed[-1] == "continue"


def test_explicit_main_ack_and_final_account_order(tmp_path):
    from integrations.ouroboros_core.platform import Submissions, _eligible_finals, _sel_conf

    calls = []
    bridge = SimpleNamespace(
        host=tmp_path, allow_main_account_explicit_ack=True, allow_test_account_final=False,
        policy=SimpleNamespace(accounts={"test1": "test", "main1": "main"}, selected_account="test1"),
        submission_status=lambda: {"items": []}, enqueue=lambda *args, **kw: calls.append(kw),
    )
    evals = SimpleNamespace(status=lambda _: {"state": "scored"})
    subs = Submissions(tmp_path, evals, time.time() + 60, time.time() + 90, bridge=bridge, account_order=["main1"])
    subs.request("c1", "mid")
    subs.tick()
    assert not calls and not subs.status()["final_allowed"]
    assert subs.status()["jobs"][0]["error"] == "main_account_requires_explicit_ack"
    subs.account_order = ["test1", "main1"]
    subs.allow_main_account_explicit_ack = True
    assert _eligible_finals(subs, bridge, False) == ["main1"]
    assert subs.status()["final_allowed"]
    receipt = {"accounts": [{"account": "main1", "status": "confirmed", "confirmed_refs": ["r"]}]}
    (tmp_path / "PLATFORM_FINAL_CONFIRMATION.json").write_text(json.dumps(receipt))
    assert _sel_conf(bridge, "main1")["confirmed"]


def test_pi_runtime_default_and_rollback_override(monkeypatch, tmp_path):
    from integrations.ouroboros_core import boundary, box

    monkeypatch.delenv(boundary.PI_RUNTIME_ENV, raising=False)
    assert boundary.DEFAULT_PI == boundary.DISK4 / "runtimes/pi-1.10.0"
    assert boundary.resolve_pi_runtime() == boundary.DISK4 / "runtimes/pi-1.10.0"

    fake_180 = tmp_path / "pi-1.8.0"
    (fake_180 / "bin").mkdir(parents=True)
    monkeypatch.setenv(boundary.PI_RUNTIME_ENV, str(fake_180))
    assert boundary.resolve_pi_runtime() == fake_180

    seen = []
    dk = box.Docker("gen2-dev:full")
    monkeypatch.setattr(dk, "call", lambda cmd, **kw: (seen.append(list(cmd)), SimpleNamespace(stdout="a" * 64))[1])
    dk.create("smoke-rollback", ["pi", "--version"], work=tmp_path / "w", scratch=tmp_path / "s", model_only=True)
    cmd = seen[-1]
    assert any(f"source={fake_180},target={fake_180}," in arg for arg in cmd)
    assert f"RSI_PI_RUNTIME_DIR={fake_180}" in cmd
    assert f"GEN2_PI_CLI_BIN={fake_180 / 'bin/pi'}" in cmd
    assert f"GEN2_PI_DIST_DIR={fake_180 / 'node_modules/@earendil-works/pi-coding-agent/dist'}" in cmd

    ep = Path(__file__).resolve().parents[1] / "docker" / "gen2-dev" / "entrypoint"
    proc = subprocess.run(["sh", "-n", str(ep)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_telemetry_export_default_dir_and_pi_schema(monkeypatch, tmp_path):
    from integrations.ouroboros_core import telemetry_export as te

    monkeypatch.delenv("GEN2_TELEMETRY_PI_SESSIONS_DIR", raising=False)
    monkeypatch.delenv("GEN2_TELEMETRY_DIR", raising=False)
    assert te.default_telemetry_dir() == Path("/mnt/zt/disk4/.telemetry/pi-sessions")
    monkeypatch.setenv("GEN2_TELEMETRY_PI_SESSIONS_DIR", "  ")
    assert te.default_telemetry_dir() == Path("/mnt/zt/disk4/.telemetry/pi-sessions")
    assert te.sync_relay_rows_to_pi_session("smoke-empty-env", [], dry_run=True)["ok"] is True

    exp = te.PiTelemetryExporter("smoke-schema-test", out_dir=tmp_path)
    assert exp.append_row({"ts": 1797352800.0, "pool": "subscription", "model": "gpt-6.3-astra", "usage": {"input_tokens": 120, "cached_input_tokens": 20, "output_tokens": 15}, "cost_usd": 0.0})
    lines = [json.loads(ln) for ln in exp.session_path.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["type"] == "session" and lines[0]["version"] == 3
    msg = lines[1]["message"]
    assert msg["provider"] == "openai-codex" and msg["model"] == "gpt-6.3-astra" and msg["content"] == []
    assert msg["usage"]["input"] == 100 and msg["usage"]["cacheRead"] == 20 and msg["usage"]["output"] == 15 and msg["usage"]["totalTokens"] == 135 and msg["usage"]["reasoning"] == 0
