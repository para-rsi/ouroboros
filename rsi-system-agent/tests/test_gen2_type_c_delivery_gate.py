"""Regression tests for Type C delivery gate relaxation and 3-layer error propagation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "integrations") not in sys.path:
    sys.path.insert(0, str(REPO / "integrations"))

from integrations.gen2_ops.kaggle_account import KaggleProcess, _sanitize_rejection_detail, _stage
from integrations.gen2_ops.kaggle_bridge import PlatformRejected
from integrations.gen2_thin.eval_queue import EvalQueue, _read_sanitized_delivery_error
from integrations.gen2_thin.service import Host

FIXTURE_HOST = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host")


def _write_bundle(
    root: Path,
    *,
    code_name: str = "infer.py",
    code_body: str = "from pathlib import Path\nPath('/kaggle/working/submission.csv').write_text('id,y\\n1,0\\n')\n",
    dataset_sources: list[str] | None = None,
    kernel_sources: list[str] | None = None,
    model_sources: list[str] | None = None,
    is_private: bool = True,
    enable_gpu: bool = True,
    enable_internet: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / code_name).write_text(code_body, encoding="utf-8")
    meta = {
        "id": "approved-test/demo-kernel",
        "title": "Demo Kernel",
        "code_file": code_name,
        "language": "python",
        "kernel_type": "script",
        "is_private": is_private,
        "enable_gpu": enable_gpu,
        "enable_tpu": False,
        "enable_internet": enable_internet,
        "dataset_sources": list(dataset_sources or []),
        "kernel_sources": list(kernel_sources or []),
        "model_sources": list(model_sources or []),
        "competition_sources": ["demo-comp"],
    }
    (root / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return root


def _base_payload(tmp_path: Path, source: Path, baseline: Path, settings: dict) -> dict:
    return {
        "id": "e-test-cand-01",
        "artifact_path": str(source),
        "artifact_sha": "a" * 64,
        "account": "approved-test",
        "competition": "demo-comp",
        "outbox": str(tmp_path / "outbox"),
        "baseline": str(baseline),
        "settings": settings,
    }


def test_stage_allows_dropping_baseline_sources_by_default(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(FIXTURE_HOST / "src"))
    baseline = _write_bundle(
        tmp_path / "baseline",
        dataset_sources=["pub/old-ds", "pub/keep-ds"],
        kernel_sources=["popwenman/old-sota-kernel"],
    )
    candidate = _write_bundle(
        tmp_path / "candidate",
        dataset_sources=["pub/keep-ds", "pub/new-whitelisted-ds"],
        kernel_sources=[],
    )
    settings = {
        "require_gpu": True,
        "max_kernel_source_bytes": 950_000,
        "forbid_patterns": [r"NIST23"],
        "approved_sources": {
            "dataset_sources": ["pub/old-ds", "pub/keep-ds", "pub/new-whitelisted-ds"],
            "kernel_sources": ["popwenman/old-sota-kernel"],
            "model_sources": [],
        },
    }

    res = _stage(_base_payload(tmp_path, candidate, baseline, settings))
    assert "rejection" not in res
    assert res["sources"]["dataset_sources"] == ["pub/keep-ds", "pub/new-whitelisted-ds"]
    assert res["sources"]["kernel_sources"] == []

    # Opt-in legacy strict inheritance still enforces baseline sources when explicitly requested.
    strict_res = _stage(
        _base_payload(tmp_path / "strict", candidate, baseline, {**settings, "require_baseline_sources": True})
    )
    assert strict_res["rejection"] == "type_c_bundle_rejected"
    assert "popwenman/old-sota-kernel" in strict_res["detail"]


def test_stage_rejects_and_explains_unapproved_forbid_private_and_size(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(FIXTURE_HOST / "src"))
    baseline = _write_bundle(tmp_path / "baseline", dataset_sources=["pub/ok"])
    settings = {
        "require_gpu": True,
        "max_kernel_source_bytes": 500,
        "forbid_patterns": [r"NIST23", r"/home/secret/truth"],
        "approved_sources": {"dataset_sources": ["pub/ok"], "kernel_sources": [], "model_sources": []},
    }

    # 1. Unapproved dataset source
    cand_unapproved = _write_bundle(tmp_path / "c_unapproved", dataset_sources=["pub/ok", "evil/private-leak"])
    res_unapproved = _stage(_base_payload(tmp_path / "u", cand_unapproved, baseline, settings))
    assert res_unapproved["rejection"] == "type_c_bundle_rejected"
    assert "unapproved_sources" in res_unapproved["detail"]
    assert "evil/private-leak" in res_unapproved["detail"]

    # 2. Forbidden pattern match
    cand_forbid = _write_bundle(
        tmp_path / "c_forbid",
        dataset_sources=["pub/ok"],
        code_body="# uses NIST23 library\nprint('ok')\n",
    )
    res_forbid = _stage(_base_payload(tmp_path / "f", cand_forbid, baseline, settings))
    assert res_forbid["rejection"] == "type_c_bundle_rejected"
    assert "Forbidden pattern" in res_forbid["detail"]
    assert "NIST23" in res_forbid["detail"]

    # 3. Non-private kernel metadata
    cand_public = _write_bundle(tmp_path / "c_public", dataset_sources=["pub/ok"], is_private=False)
    res_public = _stage(_base_payload(tmp_path / "p", cand_public, baseline, settings))
    assert res_public["rejection"] == "type_c_bundle_rejected"
    assert "is_private=true" in res_public["detail"]

    # 4. Kernel source exceeds max_kernel_source_bytes
    cand_big = _write_bundle(tmp_path / "c_big", dataset_sources=["pub/ok"], code_body="x = '" + ("a" * 800) + "'\n")
    res_big = _stage(_base_payload(tmp_path / "b", cand_big, baseline, settings))
    assert res_big["rejection"] == "type_c_bundle_rejected"
    assert "500 bytes" in res_big["detail"]


def test_invoke_and_stage_smoke_preserve_sanitized_rejection_detail(tmp_path, monkeypatch):
    monkeypatch.setattr("integrations.gen2_ops.control_plane.current_host", lambda: "gpu16")
    # 1. _invoke propagates rejection + sanitized detail into PlatformRejected
    fake_runner = lambda *a, **kw: subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout=json.dumps({
            "rejection": "type_c_bundle_rejected",
            "detail": "unapproved_sources: dataset_sources=['bad/ds'] from /home/zengzhitao/.local/state/secret KGAT_1234567890",
        }),
    )
    kp = KaggleProcess(sys.executable, FIXTURE_HOST, tmp_path / "accounts.json", outbox=tmp_path / "outbox", runner=fake_runner)
    with pytest.raises(PlatformRejected) as exc_info:
        kp._invoke("stage", {"id": "e-1"}, authenticated=False)
    msg = str(exc_info.value)
    assert msg.startswith("type_c_bundle_rejected: ")
    assert "bad/ds" in msg
    assert "/home/zengzhitao" not in msg
    assert "KGAT_1234567890" not in msg

    # 2. stage() surfaces smoke stderr last line without leaking host scratch paths
    root = tmp_path / "task"
    root.mkdir()
    (root / "smoke.py").write_text("import sys; sys.stderr.write('ValueError: missing smiles column\\n'); sys.exit(1)\n")
    (root / "sample.csv").write_text("id,y\n1,0\n")
    staged_kernel = tmp_path / "staged_k"
    staged_kernel.mkdir()
    lock = SimpleNamespace(files=[("smoke.py", "h1"), ("sample.csv", "h2")], verify=lambda: None)
    task = SimpleNamespace(type_c={"smoke_entrypoint": "smoke.py", "smoke_sample": "sample.csv", "smoke_timeout_seconds": 15})
    binding = SimpleNamespace(task=task, lock=lock, root=root, t0=root / "t0", schema=SimpleNamespace(check=lambda *a, **kw: None))

    kp2 = KaggleProcess(sys.executable, FIXTURE_HOST, tmp_path / "accounts.json", outbox=tmp_path / "outbox")
    monkeypatch.setattr(kp2, "_invoke", lambda *a, **kw: {"kernel_dir": str(staged_kernel), "dataset_dir": None})

    class FakeSandbox:
        def __init__(self, _cfg):
            pass

        def run(self, _argv, *, timeout):
            return subprocess.CompletedProcess(
                args=[],
                returncode=1,
                stdout=b"",
                stderr=b"Traceback (most recent call last):\n  File '/smoke', line 1\nValueError: missing smiles column\n",
            )

    monkeypatch.setattr("integrations.gen2_ops.kaggle_account.Sandbox", FakeSandbox)
    with pytest.raises(PlatformRejected) as smoke_exc:
        kp2.stage({"id": "e-2", "filename": "submission.csv"}, binding)
    assert str(smoke_exc.value) == "type_c_staged_smoke_failed: rc=1: ValueError: missing smiles column"


def test_gen2_run_cli_surfaces_platform_rejected_message(tmp_path):
    """Layer 2: scripts/gen2_run.py --judge-job must not swallow PlatformRejected into bare class name."""
    probe = (
        "import sys; sys.path[:0] = [sys.argv[1], sys.argv[1] + '/integrations']; "
        "import scripts.gen2_run as gr; "
        "from integrations.gen2_ops.kaggle_bridge import PlatformRejected; "
        "gr.judge_job = lambda *_a: (_ for _ in ()).throw(PlatformRejected('type_c_bundle_rejected: unapproved_sources: dataset_sources=[bad/ds] token=KGAT_secret123456')); "
        "sys.argv = ['gen2_run.py', '--judge-job', sys.argv[2], 'e-cand-1', 'delivery']; "
        "gr.main()"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe, str(REPO), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 1
    assert "Gen2 failed: type_c_bundle_rejected: unapproved_sources: dataset_sources=[bad/ds]" in res.stderr
    assert "KGAT_secret123456" not in res.stderr


def test_eval_queue_and_service_expose_sanitized_delivery_error_only(tmp_path):
    """Layer 3: EvalQueue + HostService expose sanitized delivery_error, never score.log or host paths."""
    host = tmp_path / "host"
    host.mkdir(mode=0o700)
    work = tmp_path / "work"
    work.mkdir()
    (work / "cand.py").write_text("print('ok')\n", encoding="utf-8")

    score_ok = [sys.executable, "-c", 'import json; print(json.dumps({"dev_score": 0.52, "proxy_score": 0.50}))']
    delivery_fail = [
        sys.executable,
        "-c",
        (
            "import sys; "
            f"sys.stderr.write('Gen2 failed: type_c_bundle_rejected: unapproved_sources: dataset_sources=[evil/ds] "
            f"path={host}/secret token=KGAT_abcdef123456\\n'); "
            "sys.exit(1)"
        ),
    ]
    queue = EvalQueue(
        host,
        work,
        ("mrr25", "fixed", 0),
        time.time() + 120,
        [("score", 30, lambda _r, _a: score_ok), ("delivery", 30, lambda _r, _a: delivery_fail)],
        concurrency=1,
    )
    try:
        sub = queue.submit({"artifact": "cand.py", "entry": "cand.py", "note": "test delivery error"})
        eid = sub["eval_id"]
        deadline = time.time() + 15
        while time.time() < deadline:
            row = queue.status(eid)
            if row["state"] not in ("queued", "running"):
                break
            time.sleep(0.05)
    finally:
        queue.close()

    assert row["state"] == "error"
    assert row["dev_score"] == 0.52
    assert "delivery_error" in row
    assert "unapproved_sources" in row["delivery_error"]
    assert "evil/ds" in row["delivery_error"]
    assert str(host) not in row["delivery_error"]
    assert "KGAT_abcdef123456" not in row["delivery_error"]
    assert row["error"] == f"delivery_failed: {row['delivery_error']}"

    # Verify Host._public_eval_row forwards delivery_error cleanly
    svc = SimpleNamespace(
        _top_worst_slices=Host._top_worst_slices,
        public_scores=lambda: {},
    )
    public = Host._public_eval_row(svc, row)
    assert public["delivery_error"] == row["delivery_error"]
    assert public["error"] == row["error"]

    # Score stage failure must NEVER leak scorer stderr or populate delivery_error
    host2 = tmp_path / "host2"
    host2.mkdir(mode=0o700)
    score_fail = [
        sys.executable,
        "-c",
        "import sys; sys.stderr.write('SECRET_GROUND_TRUTH_LABEL=42\\n'); sys.exit(1)",
    ]
    queue2 = EvalQueue(
        host2,
        work,
        ("mrr25", "fixed", 0),
        time.time() + 120,
        [("score", 30, lambda _r, _a: score_fail)],
        concurrency=1,
    )
    try:
        sub2 = queue2.submit({"artifact": "cand.py", "entry": "cand.py", "note": "test score fail"})
        eid2 = sub2["eval_id"]
        deadline = time.time() + 15
        while time.time() < deadline:
            row2 = queue2.status(eid2)
            if row2["state"] not in ("queued", "running"):
                break
            time.sleep(0.05)
    finally:
        queue2.close()

    assert row2["state"] == "error"
    assert row2["error"] == "score_failed"
    assert "delivery_error" not in row2
    assert "SECRET_GROUND_TRUTH_LABEL" not in json.dumps(row2)
