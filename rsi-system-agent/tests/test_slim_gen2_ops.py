"""High-density slim test suite for gen2_ops, kaggle_delivery/rsi_ml, and scripts."""
from __future__ import annotations

import contextlib
import hashlib
import http.server
import io
import json
import os
import stat
import struct
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO), str(REPO / "integrations"), str(REPO / "integrations" / "kaggle_delivery")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from integrations.gen2_ops import (
    academic,
    asset_leakage,
    board_contract,
    companion_smoke,
    control_plane,
    help_bridge,
    help_protocol,
    kaggle_account,
    kaggle_bridge,
    kaggle_public_fetch,
    kaggle_runtime,
    kaggle_task,
    launch_memory,
    proxy_guard,
    public_asset,
    python_runtime,
    research_tools,
    run_policy,
    run_preflight,
    run_routing,
    workspace_restore,
)
from integrations.gen2_thin import boundary as _bd
from integrations.gen2_thin import profile as _pf
from rsi_ml import (
    baseline_sources,
    io as rsi_io,
    kaggle_pool,
    mid_delivery,
    mid_publisher,
    mid_quota,
    type_c_validator,
)
from scripts import (
    adversarial_split_check,
    check_help_requests,
    gen2_box_probe,
    gen2_run,
    gen2_telemetry_sync,
    gen2_watch_alert,
    pre_deadline_selection_audit,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _chmod600(path: Path) -> Path:
    path.touch(exist_ok=True)
    path.chmod(0o600)
    return path


@contextlib.contextmanager
def _local_http_server(handler_fn):
    class _H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return None

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            code, hdrs, payload = handler_fn("POST", self.path, dict(self.headers), body)
            self.send_response(code)
            for k, v in (hdrs or {}).items():
                self.send_header(k, v)
            raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        yield f"http://127.0.0.1:{srv.server_port}"
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2)


def _make_csv_binding(tmp_path: Path, *, kind: str = "csv", account: str = "tester1"):
    val_root = tmp_path / "val"
    val_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    dev_keys = val_root / "dev_keys.csv"
    test_keys = val_root / "test_keys.csv"
    dev_keys.write_text("id,fold,y\n1,0,0.5\n2,0,0.8\n", encoding="utf-8")
    test_keys.write_text("id,y\n10,0.1\n11,0.2\n", encoding="utf-8")
    scorer = val_root / "scorer.py"
    scorer.write_text('import json\nprint(json.dumps({"dev_score": 0.9, "proxy_score": 0.85}))\n', encoding="utf-8")
    t0_oof = val_root / "t0_oof.csv"
    t0_test = val_root / "t0_test.csv"
    t0_oof.write_text("id,fold,y\n1,0,0.5\n2,0,0.8\n", encoding="utf-8")
    t0_test.write_text("id,y\n10,0.1\n11,0.2\n", encoding="utf-8")
    t0_dir = val_root / "t0"
    t0_dir.mkdir(exist_ok=True)
    if kind == "type_c":
        (t0_dir / "train.py").write_text("print('ok')\n", encoding="utf-8")
        (t0_dir / "kernel-metadata.json").write_text(
            json.dumps(
                {
                    "id": f"{account}/demo-t0",
                    "title": "demo-t0",
                    "code_file": "train.py",
                    "language": "python",
                    "kernel_type": "script",
                    "is_private": True,
                    "enable_gpu": False,
                    "enable_internet": False,
                    "competition_sources": ["demo-comp"],
                }
            ),
            encoding="utf-8",
        )
        t0_entry = "train.py"
    elif kind == "direct_zip":
        zpath = t0_dir / "submission.zip"
        with zipfile.ZipFile(zpath, "w") as zf:
            zf.writestr("ans.txt", "42\n")
        t0_entry = "submission.zip"
    else:
        (t0_dir / "submission.csv").write_text("id,y\n10,0.1\n11,0.2\n", encoding="utf-8")
        t0_entry = "submission.csv"

    from gen2_harness.contracts import artifact_hash

    t0_sha = artifact_hash(t0_dir)
    split_doc = {
        "fold": 0,
        "seed": 42,
        "key_columns": ["id"],
        "fold_column": "fold",
        "prediction_columns": ["y"],
        "development_keys": "dev_keys.csv",
        "test_keys": "test_keys.csv",
        "t0_oof": "t0_oof.csv",
        "t0_test_pred": "t0_test.csv",
        "t0_sha256": t0_sha,
    }
    split_path = val_root / "split.json"
    split_path.write_text(json.dumps(split_doc), encoding="utf-8")

    delivery_script = val_root / "delivery.py"
    delivery_script.write_text(
        'import json, sys\n'
        'out = sys.argv[sys.argv.index("--output") + 1]\n'
        'open(out, "w").write(json.dumps({"valid": True, "solution_kind": "zip"}))\n',
        encoding="utf-8",
    )
    lock_files = {
        "scorer.py": _sha256(scorer),
        "split.json": _sha256(split_path),
        "dev_keys.csv": _sha256(dev_keys),
        "test_keys.csv": _sha256(test_keys),
        "t0_oof.csv": _sha256(t0_oof),
        "t0_test.csv": _sha256(t0_test),
        "delivery.py": _sha256(delivery_script),
    }
    lock_doc = {
        "version": "1",
        "data_version": "v1",
        "split_keys": ["id"],
        "cutoff": "2026-01-01T00:00:00+00:00",
        "metric": "auc",
        "direction": "maximize",
        "sha256": lock_files,
        "t0_baseline": {"dev_score": 0.75} if kind == "type_c" else None,
    }
    if lock_doc["t0_baseline"] is None:
        lock_doc.pop("t0_baseline")
    (val_root / "VALIDATION_LOCK.json").write_text(json.dumps(lock_doc), encoding="utf-8")

    local_root = tmp_path / "local"
    env_root = local_root / "env"
    env_root.mkdir(parents=True, exist_ok=True)
    contract = {
        "competition": "demo-comp",
        "type": kind,
        "metric": "auc",
        "direction": "maximize",
        "validation_root": str(val_root),
        "fixed_split": "split.json",
        "scorer_entrypoint": "scorer.py",
        "t0_mount": "t0",
        "t0_entry": t0_entry,
        "env_root": str(env_root),
        "auth_mode": "gateway",
        "research_deadline": "2030-01-01T00:00:00Z",
        "submission_deadline": "2030-01-02T00:00:00Z",
        "seal_buffer_sec": 600,
        "account_policy": {"accounts": {"zhitaoz": "main", account: "test"}, "selected_account": account, "reserve_final": 1},
        "gpu": {"min_free_gib": 1.0, "gpu_count": 1},
        "model": "gpt-test",
        "model_budget": {
            "max_requests": 10,
            "max_cost_usd": "5",
            "account": "acct",
            "account_max_cost_usd": "10",
            "pricing": {
                "model": "gpt-test",
                "context_window": 32000,
                "max_output_tokens": 2048,
                "input_per_million": "1",
                "output_per_million": "2",
            },
        },
        "round_id": "round-1",
        "submission_filename": "submission.zip" if kind == "direct_zip" else "submission.csv",
    }
    if kind == "type_c":
        contract["type_c"] = {"require_baseline_sources": False, "max_kernel_source_bytes": 500000}
        contract["t0_dev_score"] = 0.75
    elif kind == "direct_zip":
        contract["direct_zip"] = {
            "delivery_entrypoint": "delivery.py",
            "scorer_python": sys.executable,
            "delivery_python": sys.executable,
            "t0_sha256": t0_sha,
            "t0_dev_score": 0.7,
            "salts": ["s1", "s2"],
        }
    task = kaggle_task.KaggleTask(**contract)
    binding = task.binding(validate_private=lambda p: p, local=local_root)
    return task, binding, val_root, local_root


class _FakeBridgePlatform:
    def __init__(self, *, remaining=5, is_kernels_only=False, owner_map=None, clock=None):
        self.remaining = remaining
        self.is_kernels_only = is_kernels_only
        self.owner_map = owner_map or {}
        self.clock = clock
        self.calls = []
        self.submit_res = {"ref": "sub-100"}
        self.score_res = {"ref": "sub-100", "status": "scored", "public_score": 0.91}
        self.reconcile_res = {"status": "absent", "quota_consumed": False, "proof_source": "sdk_list"}
        self.selection_res = {"confirmed_refs": ["sub-100"], "confirmed_at": "2030-01-01T12:00:00Z", "evidence": "ok"}
        self.kernel_ready = True
        self.on_quota = None

    def resolved_owner(self, account):
        return self.owner_map.get(account, account)

    def stage(self, payload, binding):
        kdir = Path(payload["artifact_path"])
        return {"kernel_dir": str(kdir), "kernel_ref": f"{payload['account']}/k1", "dataset_dir": None, "dataset_ref": None}

    def call(self, op, row):
        self.calls.append((op, dict(row)))
        if op == "quota":
            if self.on_quota:
                self.on_quota(row)
            return {
                "competition": row["competition"],
                "source": "live_kaggle_api",
                "account_name": row["account"],
                "status": "ready",
                "remaining_today": self.remaining,
                "daily_limit": 5,
                "used_today": max(0, 5 - self.remaining),
                "is_kernels_only": self.is_kernels_only,
                "counted_messages": [],
                "claim_days": {},
            }
        if op == "visibility":
            return {"status": "ready"}
        if op == "create_dataset":
            return {"dataset_id": 11, "created": True}
        if op == "dataset_status":
            return {"status": "ready"}
        if op == "push_kernel":
            return {"version": 1, "kernel_id": 77}
        if op == "kernel_status":
            return {"status": "ready" if self.kernel_ready else "pending", "version": 1, "filename": row["filename"]}
        if op == "submit":
            return dict(self.submit_res)
        if op == "reconcile":
            return dict(self.reconcile_res)
        if op == "score":
            return dict(self.score_res)
        if op == "selection":
            return dict(self.selection_res)
        raise AssertionError(f"unexpected op {op}")


# ---------------------------------------------------------------------------
# 1. KaggleBridge: enqueue, dedup, UTC cross-day, Type-C promotion, main lock
# ---------------------------------------------------------------------------


def _stage_candidate_for_bridge(run_dir: Path, cand_id: str, binding, *, kind: str = "csv", body: str = "id,y\n10,0.2\n11,0.3\n"):
    from gen2_harness.contracts import artifact_hash, digest

    host = run_dir / "host"
    cdir = host / "promoted" / cand_id
    cdir.mkdir(parents=True, exist_ok=True)
    if kind == "type_c":
        (cdir / "train.py").write_text(f"print({body!r})\n", encoding="utf-8")
        (cdir / "kernel-metadata.json").write_text(
            json.dumps({"id": "t/k", "title": "k", "code_file": "train.py", "language": "python", "kernel_type": "script", "is_private": True}),
            encoding="utf-8",
        )
        ident = {"kind": "directory", "entry": "train.py", "sha256": artifact_hash(cdir), "entry_sha256": digest(cdir / "train.py")}
    else:
        sub = cdir / "submission.csv"
        sub.write_text(body, encoding="utf-8")
        ident = {"kind": "directory", "entry": "submission.csv", "sha256": artifact_hash(cdir), "entry_sha256": digest(sub)}
    return ident


def test_kaggle_bridge_full_lifecycle_dedup_and_confirm_final(tmp_path):
    _, binding, _, _ = _make_csv_binding(tmp_path, kind="csv")
    run_dir = tmp_path / "run1"
    run_dir.mkdir(mode=0o700)
    t_now = [1_800_000_000.0]
    plat = _FakeBridgePlatform(remaining=5, is_kernels_only=False)
    bridge = kaggle_bridge.KaggleBridge(
        run_dir,
        binding,
        plat,
        account_state=tmp_path / "acct_state",
        clock=lambda: t_now[0],
        allow_test_account_final=True,
    )
    ident = _stage_candidate_for_bridge(run_dir, "c1", binding)
    r1 = bridge.enqueue("c1", "mid", ident)
    assert r1["status"] == "queued"
    r_dup = bridge.enqueue("c1", "mid", ident)
    assert r_dup["status"] == "already_queued" and r_dup["id"] == r1["id"]

    # Tick queued -> submit -> score_wait -> scored
    bridge.tick()
    bridge.tick()
    bridge.tick()
    st = bridge.submission_status("c1")["items"][0]
    assert st["phase"] == "scored" and st["public_score"] == 0.91 and st["ref"] == "sub-100"

    # Seal & confirm_final writes PLATFORM_FINAL_CONFIRMATION.json
    (run_dir / "host" / "FINAL_SELECTION_RECEIPT.json").write_text(
        json.dumps({"refs": ["c1"], "seats": {"c1": ident}}), encoding="utf-8"
    )
    bridge.confirm_final()
    conf = json.loads((run_dir / "host" / "PLATFORM_FINAL_CONFIRMATION.json").read_text("utf-8"))
    assert conf["accounts"][0]["status"] == "confirmed" and conf["accounts"][0]["confirmed_refs"] == ["sub-100"]

    # Enqueue final with same artifact reuses existing scored mid
    r_fin = bridge.enqueue("c1", "final", ident)
    assert r_fin["status"] == "reused_existing" and r_fin["reused_existing"] is True


def test_kaggle_bridge_utc_cross_day_and_release_pending_upload(tmp_path):
    _, binding, _, _ = _make_csv_binding(tmp_path, kind="csv")
    run_dir = tmp_path / "run_utc"
    run_dir.mkdir(mode=0o700)
    # 2027-01-01T23:59:59Z -> crosses to 2027-01-02T00:00:05Z during first quota check
    t_now = [1_798_847_999.0]
    crossed = {"done": False}
    plat = _FakeBridgePlatform(remaining=1, is_kernels_only=False)

    def _on_quota(_row):
        if not crossed["done"]:
            crossed["done"] = True
            t_now[0] += 10.0  # cross UTC midnight!
            plat.remaining = 5

    plat.on_quota = _on_quota
    plat.submit_res = {}  # simulate lost submit response -> reconcile_pending
    bridge = kaggle_bridge.KaggleBridge(run_dir, binding, plat, account_state=tmp_path / "acct_utc", clock=lambda: t_now[0])
    ident = _stage_candidate_for_bridge(run_dir, "c_utc", binding)
    enq = bridge.enqueue("c_utc", "mid", ident)
    bridge.tick()  # queued -> submit
    bridge.tick()  # submit crosses UTC midnight, retries under new day, records reconcile_pending
    st = bridge.submission_status("c_utc")["items"][0]
    assert crossed["done"] and st["submit_attempted"] >= 1_798_848_000.0 and st["reconcile_pending"] is True

    # Release requires authoritative absent + quota_consumed=False + proof_source
    plat.reconcile_res = {"status": "absent", "quota_consumed": True, "proof_source": "sdk"}
    with pytest.raises(ValueError, match="platform_must_confirm_quota_unconsumed_before_release"):
        bridge.release_pending_upload(enq["id"])
    plat.reconcile_res = {"status": "absent", "quota_consumed": False, "proof_source": "sdk_list"}
    rel = bridge.release_pending_upload(enq["id"])
    assert rel["status"] == "released" and bridge.submission_status("c_utc")["items"][0]["upload_binding_released"] is True


def test_kaggle_bridge_type_c_inplace_promotion_and_main_account_lock(tmp_path):
    _, binding, _, _ = _make_csv_binding(tmp_path, kind="type_c", account="tester1")
    run_dir = tmp_path / "run_tc"
    run_dir.mkdir(mode=0o700)
    t_now = [1_800_000_000.0]
    plat = _FakeBridgePlatform(remaining=5, is_kernels_only=True)
    approvals = tmp_path / "approvals.json"
    bridge = kaggle_bridge.KaggleBridge(
        run_dir,
        binding,
        plat,
        approvals=approvals,
        account_state=tmp_path / "acct_tc",
        clock=lambda: t_now[0],
        allow_test_account_final=True,
        allow_main_account_explicit_ack=False,
    )
    ident = _stage_candidate_for_bridge(run_dir, "c_tc", binding, kind="type_c")
    mid = bridge.enqueue("c_tc", "mid", ident)
    assert kaggle_bridge.is_unattempted_mid({"action": "mid", "phase": "queued"}) is True
    assert bridge.retire_unattempted_mid(mid["id"]) is False  # Type-C unattempted mid is not retired

    # Final enqueue promotes unattempted Type-C mid in-place!
    (run_dir / "host" / "FINAL_SELECTION_RECEIPT.json").write_text(
        json.dumps({"refs": ["c_tc"], "seats": {"c_tc": ident}}), encoding="utf-8"
    )
    fin = bridge.enqueue("c_tc", "final", ident)
    assert fin["status"] == "queued" and fin["id"] == mid["id"]
    assert bridge.submission_status("c_tc")["items"][0]["action"] == "final"

    # Main account zhitaoz is locked without explicit ack or approval
    m_enq = bridge.enqueue("c_tc", "mid", ident, account="zhitaoz")
    bridge.tick(item_id=m_enq["id"])
    m_item = next(it for it in bridge.submission_status("c_tc")["items"] if it["id"] == m_enq["id"])
    assert m_item["blocked_reason"] == "round_approval_required"

    # With explicit ack enabled, zhitaoz passes approval
    bridge_ack = kaggle_bridge.KaggleBridge(
        run_dir,
        binding,
        plat,
        account_state=tmp_path / "acct_tc",
        clock=lambda: t_now[0],
        allow_main_account_explicit_ack=True,
    )
    bridge_ack.tick(item_id=m_enq["id"])
    m_item_ack = next(it for it in bridge_ack.submission_status("c_tc")["items"] if it["id"] == m_enq["id"])
    assert m_item_ack["phase"] == "kernel_wait"

    # Circuit breaker blocks enqueue and forces readonly tick
    cb_bridge = kaggle_bridge.KaggleBridge(run_dir, binding, plat, write_blocked=lambda: True, clock=lambda: t_now[0])
    with pytest.raises(PermissionError, match="submit_circuit_breaker_open"):
        cb_bridge.enqueue("c_tc", "mid", ident)

    # for_manual + enqueue_manual + normalize_quota + dataset_upload_not_started
    mb = kaggle_bridge.KaggleBridge.for_manual(tmp_path / "manual_box", plat, competition="demo-comp", account="tester1")
    f_csv = tmp_path / "manual.csv"
    f_csv.write_text("id,y\n1,0.5\n", encoding="utf-8")
    mr = mb.enqueue_manual(item_id="m1", candidate_id="mc1", account="tester1", artifact_path=f_csv, message="hv-m1")
    assert mr["status"] == "queued"
    assert kaggle_bridge.dataset_upload_not_started({"create_dataset_attempts": 0}) is True
    assert kaggle_bridge.dataset_upload_not_started({"dataset_confirmed": 1.0}) is False
    nq = kaggle_bridge.normalize_quota(
        {"competition": "demo-comp", "source": "live_kaggle_api", "status": "ready", "remaining_today": 3},
        "demo-comp",
        "tester1",
        1,
    )
    assert nq["status"] == "ready" and nq["remaining_today"] == 3


# ---------------------------------------------------------------------------
# 2. kaggle_account, kaggle_task, kaggle_runtime
# ---------------------------------------------------------------------------


def test_kaggle_account_sdk_stage_and_process(tmp_path):
    class _FakeApi:
        CONFIG_NAME_USER = "username"

        def __init__(self, user="tester1"):
            self._u = user
            self.pushed = []

        def get_config_value(self, key):
            return self._u if key == "username" else None

        def competition_submissions(self, comp, page_size=50):
            return [
                {"ref": "s-1", "description": "gen2-m1", "status": "complete", "public_score": 0.88, "owner": self._u, "competition": comp},
                {"ref": "s-2", "description": "gen2-m2", "status": "error", "owner": self._u, "competition": comp},
            ]

        def competition_submit(self, path, msg, comp, quiet=True):
            return {"ref": "s-99"}

        def kernels_push(self, kdir):
            self.pushed.append(kdir)
            return {"versionNumber": 2, "id": 555}

        def dataset_status(self, ref):
            return "ready"

    api = _FakeApi()
    rec = kaggle_account.reconcile_submission_detail(api, "demo-comp", "gen2-m1", expected_owner="tester1")
    assert rec["found"] is True and rec["ref"] == "s-1" and rec["public_score"] == 0.88
    assert kaggle_account.poll_submission_score(api, "demo-comp", "s-1", expected_owner="tester1")["status"] == "scored"
    assert kaggle_account.poll_submission_score(api, "demo-comp", "s-2", expected_owner="tester1")["status"] == "failed"
    assert kaggle_account.submit_submission_once(api, competition="demo-comp", message="m", is_type_c=False, artifact_path="a.csv", expected_owner="tester1") == {"ref": "s-99"}

    # _sdk push_kernel includes kernel_id and enforces main lock + identity check
    pushed = kaggle_account._sdk("push_kernel", {"account": "tester1", "competition": "demo-comp", "kernel_dir": str(tmp_path)}, api=api)
    assert pushed == {"version": 2, "kernel_id": 555}
    main_api = _FakeApi("zhitaoz")
    assert kaggle_account._sdk("score", {"account": "zhitaoz", "competition": "demo-comp", "ref": "s-1"}, api=main_api) == {"rejection": "main_account_requires_explicit_ack"}
    assert kaggle_account._sdk("score", {"account": "other", "competition": "demo-comp", "ref": "s-1"}, api=api) == {"rejection": "kaggle_account_identity_mismatch"}

    # _stage rejects local /assets/ path and unapproved sources
    bdir = tmp_path / "bundle"
    bdir.mkdir()
    (bdir / "main.py").write_text("p = '/assets/secret.bin'\n", encoding="utf-8")
    (bdir / "kernel-metadata.json").write_text(
        json.dumps({"id": "tester1/b", "title": "b", "code_file": "main.py", "language": "python", "kernel_type": "script", "is_private": True}),
        encoding="utf-8",
    )
    bad = kaggle_account._stage({"id": "st1", "artifact_path": str(bdir), "account": "tester1", "competition": "demo-comp"})
    assert bad["rejection"] == "type_c_bundle_rejected" and bad["public_detail"] == "type_c_local_asset_path"

    # Valid _stage produces kernel_dir
    (bdir / "main.py").write_text("print('clean')\n", encoding="utf-8")
    ok = kaggle_account._stage({"id": "st2", "artifact_path": str(bdir), "account": "tester1", "competition": "demo-comp"}, outbox=tmp_path / "stage_out")
    assert Path(ok["kernel_dir"]).is_dir() and ok["smoke_checks"]["static_validator"] is True

    # KaggleProcess allowed_accounts + api_factory call
    proc = kaggle_account.KaggleProcess(sys.executable, kaggle_account.BUILTIN_KAGGLE_DELIVERY_SRC, allowed_accounts=["tester1"], api_factory=lambda _a: api)
    assert proc.call("dataset_status", {"account": "tester1", "competition": "demo-comp", "dataset_ref": "tester1/ds"}) == {"status": "ready"}
    with pytest.raises(kaggle_bridge.PlatformRejected, match="kaggle_account_not_allowed"):
        proc.call("dataset_status", {"account": "unlisted", "competition": "demo-comp", "dataset_ref": "u/ds"})


def test_kaggle_task_and_runtime_helpers(tmp_path):
    task, binding, _, _ = _make_csv_binding(tmp_path, kind="direct_zip")
    assert binding.t0_dev_score == 0.7
    assert kaggle_task.task_allowed_telemetry_salts(binding) == ("s1", "s2")
    assert "num_qubits" in kaggle_task.task_allowed_telemetry_metrics(task)
    assert kaggle_task.extract_contract_eval_timeouts({"eval_timeouts": {"score_timeout": 120}}) == {"score_timeout": 120}

    sent = tmp_path / "ready.json"
    sent.write_text(json.dumps({"status": "ready"}), encoding="utf-8")
    assert kaggle_task.check_data_ready_sentinel(str(sent)) == (True, None)
    assert kaggle_task.check_data_ready_sentinel(str(tmp_path / "missing.json"))[0] is False

    # direct_zip delivery validation & scoring
    z = binding.resolve_zip(binding.t0, "submission.zip")
    assert z.name == "submission.zip"
    assert binding.validate_direct_zip_delivery(binding.t0, "submission.zip")["delivery_ready"] is True

    # kaggle_runtime helpers
    assert kaggle_runtime._contract_forbids_platform_submission(SimpleNamespace(workspace_snapshot="/x")) is not None
    assert kaggle_runtime._contract_forbids_platform_submission(None, rules_text="禁止平台提交") is not None
    assert kaggle_runtime._resolve_type_c_require_baseline_sources({}, frozen_policy={"type_c_require_baseline_sources": False}) is False
    assert kaggle_runtime._resolve_type_c_require_baseline_sources({"require_baseline_sources": True}) is True
    with pytest.raises(ValueError, match="main_account_requires_explicit_ack"):
        kaggle_runtime._apply_account_order_to_task_dict({"account_policy": {"accounts": {"zhitaoz": "main"}}}, ["zhitaoz"], allow_main_account_explicit_ack=False)
    updated = kaggle_runtime._apply_account_order_to_task_dict(
        {"account_policy": {"accounts": {"zhitaoz": "main"}}},
        ["zhitaoz"],
        allow_main_account_explicit_ack=True,
    )
    assert updated["account_policy"]["selected_account"] == "zhitaoz"
    assert kaggle_runtime.platform_consumer_join_timeout(None) == 30.0
    src_f = tmp_path / "seed_src.py"
    src_f.write_text("x = 1\n", encoding="utf-8")
    wdir = tmp_path / "work"
    wdir.mkdir()
    assert kaggle_runtime.seed_work(src_f, wdir) == "seed_src.py"


# ---------------------------------------------------------------------------
# 3. kaggle_public_fetch, proxy_guard, research_tools, academic, control_plane
# ---------------------------------------------------------------------------


def test_kaggle_public_fetch_urls_credentials_and_http_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(kaggle_public_fetch, "gpu16_only", lambda: None)

    nb = kaggle_public_fetch.parse_kaggle_public_url("https://www.kaggle.com/code/alice/best-baseline/notebook")
    assert nb is not None and nb.kind == "kaggle_notebook" and nb.ref == "alice/best-baseline"
    ck = kaggle_public_fetch.parse_kaggle_public_url("https://www.kaggle.com/competitions/demo/code?sortBy=voteCount&search=lgb")
    assert ck is not None and ck.kind == "kaggle_competition_kernels" and ck.sort_by == "voteCount" and ck.search == "lgb"
    ds = kaggle_public_fetch.parse_kaggle_public_url("https://www.kaggle.com/datasets/bob/clean-data")
    assert ds is not None and ds.kind == "kaggle_dataset"
    with pytest.raises(PermissionError):
        kaggle_public_fetch.parse_kaggle_public_url("https://www.kaggle.com/competitions/demo/submissions")
    with pytest.raises(PermissionError):
        kaggle_public_fetch.parse_kaggle_public_url("https://api.kaggle.com/v1/kernels.KernelsApiService/ListKernels")

    # Cross-file main account token isolation
    main_tok = _chmod600(tmp_path / "disguised.token")
    main_tok.write_text("KGAT_mainsecret123456\n", encoding="utf-8")
    test_tok = _chmod600(tmp_path / "test1.token")
    test_tok.write_text("KGAT_testsecret999999\n", encoding="utf-8")
    accts_f = _chmod600(tmp_path / "accounts.json")
    accts_f.write_text(json.dumps({"accounts": {"zhitaoz": {"role": "main", "token_file": str(main_tok)}}}), encoding="utf-8")
    pool_f = _chmod600(tmp_path / "pool.json")
    pool_f.write_text(
        json.dumps(
            {
                "accounts": [
                    {"name": "alias-main", "priority": 1, "enabled": True, "token_file": str(main_tok)},
                    {"name": "tester1", "priority": 2, "enabled": True, "token_file": str(test_tok)},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert kaggle_public_fetch.resolve_kaggle_read_token_file(pool_f, accounts_file=accts_f) == test_tok
    with pytest.raises(PermissionError, match="kaggle_main_account_forbidden"):
        kaggle_public_fetch.validate_and_load_read_token(main_tok, pool_path=pool_f, accounts_file=accts_f)

    # HTTP fail-closed checks: notebook, dataset (missing isPrivate blocked), kernels list, 307 redirect, timeout
    state = {"ds_priv": None, "files_called": 0, "slow": False, "redir": False}

    def _handler(_method, path, _headers, _body):
        if state["slow"]:
            time.sleep(0.3)
        if state["redir"]:
            return 307, {"Location": "https://evil.example/steal"}, {}
        if path.endswith("/GetKernel"):
            return 200, {}, {
                "metadata": {"ref": "alice/nb1", "title": "NB1", "isPrivate": False, "kernelType": "notebook", "language": "python"},
                "blob": {"source": json.dumps({"cells": [{"cell_type": "code", "source": ["print('hi')"]}]})},
            }
        if path.endswith("/GetDataset"):
            doc = {"ref": "bob/ds1", "title": "DS1"}
            if state["ds_priv"] is not None:
                doc["isPrivate"] = state["ds_priv"]
            return 200, {}, doc
        if path.endswith("/ListDatasetFiles"):
            state["files_called"] += 1
            return 200, {}, {"datasetFiles": [{"name": "train.csv", "totalBytes": 100}]}
        if path.endswith("/ListKernels"):
            return 200, {}, {
                "kernels": [
                    {"ref": "alice/pub", "title": "Pub", "isPrivate": False},
                    {"ref": "bob/missing-flag", "title": "Missing"},
                    {"ref": "tester1/local-owner", "title": "Local", "isPrivate": False},
                ]
            }
        return 404, {}, {}

    with _local_http_server(_handler) as base_url:
        fetcher = kaggle_public_fetch.KagglePublicFetcher(pool_path=pool_f, accounts_file=accts_f, _test_api_base=base_url)
        res_nb = fetcher.fetch("https://www.kaggle.com/code/alice/nb1")
        assert res_nb["ok"] is True and "print('hi')" in res_nb["text"]

        # Dataset with missing isPrivate fails closed and never calls ListDatasetFiles
        with pytest.raises(PermissionError, match="kaggle_private_resource_forbidden"):
            fetcher.fetch("https://www.kaggle.com/datasets/bob/ds1")
        assert state["files_called"] == 0
        state["ds_priv"] = False
        res_ds = fetcher.fetch("https://www.kaggle.com/datasets/bob/ds1")
        assert res_ds["ok"] is True and "train.csv" in res_ds["text"] and state["files_called"] == 1

        # Competition kernels list keeps only explicit isPrivate=False and non-local owner
        res_ck = fetcher.fetch("https://www.kaggle.com/competitions/demo/code")
        assert "alice/pub" in res_ck["text"] and "missing-flag" not in res_ck["text"] and "local-owner" not in res_ck["text"]

        # 307 redirect forbidden
        state["redir"] = True
        with pytest.raises(PermissionError, match="kaggle_redirect_forbidden"):
            fetcher.fetch("https://www.kaggle.com/code/alice/nb1")
        state["redir"] = False

        # Timeout maps to kaggle_fetch_timeout
        state["slow"] = True
        with pytest.raises(proxy_guard.SearchTransportError) as exc_info:
            fetcher.fetch("https://www.kaggle.com/code/alice/nb1", timeout=0.05)
        assert exc_info.value.error_code == "kaggle_fetch_timeout"


def test_proxy_guard_research_tools_academic_and_control_plane(tmp_path, monkeypatch):
    monkeypatch.setattr(control_plane, "current_host", lambda: "gpu16")
    monkeypatch.setattr(proxy_guard, "gpu16_only", lambda: None)
    monkeypatch.setattr(research_tools, "gpu16_only", lambda: None)

    assert proxy_guard.enforce_proxy(proxy_guard.DOWNLOAD_PROXY) == proxy_guard.DOWNLOAD_PROXY
    with pytest.raises(PermissionError):
        proxy_guard.enforce_proxy("http://127.0.0.1:17890")
    env = proxy_guard.download_environment(inherited={"PATH": "/usr/bin"})
    assert env["HTTPS_PROXY"] == proxy_guard.DOWNLOAD_PROXY and env["PIP_NO_INPUT"] == "1"

    pub_resolve = lambda h, p, type=None: [(2, 1, 6, "", ("93.184.216.34", p))]
    priv_resolve = lambda h, p, type=None: [(2, 1, 6, "", ("127.0.0.1", p))]
    assert proxy_guard.validate_public_fetch_url("https://example.com/a", resolve=pub_resolve)[1] == 443
    with pytest.raises(PermissionError):
        proxy_guard.validate_public_fetch_url("https://example.com/a", resolve=priv_resolve)
    with pytest.raises(PermissionError):
        proxy_guard.validate_public_fetch_url("http://127.0.0.1:17891/x", resolve=pub_resolve)

    # Academic parsing & dedup
    assert academic.extract_arxiv_ids("See https://arxiv.org/abs/2401.12345v2 and arXiv:2401.12345") == ["2401.12345"]
    assert "AND" in academic._build_arxiv_query("transformer quantization pruning")
    xml = (
        '<feed xmlns="http://www.w3.org/2005/Atom">'
        "<entry><id>http://arxiv.org/abs/2401.12345v1</id><title>Test Paper</title>"
        "<published>2024-01-15T00:00:00Z</published><author><name>Ada</name></author>"
        "<summary>Abstract body</summary></entry></feed>"
    )
    p1 = academic._parse_arxiv_xml(xml)
    p2 = [academic._parse_openalex_work({"id": "https://openalex.org/W1", "title": "Test Paper", "primary_location": {"landing_page_url": "https://arxiv.org/abs/2401.12345"}, "cited_by_count": 12, "publication_year": 2024})]
    deduped = academic.dedupe_papers(p1 + p2)
    assert len(deduped) == 1 and deduped[0]["cited_by_count"] == 12
    assert "Test Paper" in academic.format_papers_markdown(deduped)

    # WebSearch + WebFetch + PaperSearch with fake transports
    env_p = _chmod600(tmp_path / "search.env")
    env_p.write_text("TAVILY_API_KEY=tv_secret_999\n", encoding="utf-8")
    monkeypatch.setattr(control_plane, "local_private", lambda p: p)
    assert control_plane.env_file(env_p, {"TAVILY_API_KEY"})["TAVILY_API_KEY"] == "tv_secret_999"

    class _FakeSearchTx:
        def post_json(self, url, data, headers):
            return {"results": [{"title": "Hit tv_secret_999", "content": "Snippet", "url": "https://example.com/p?x=1"}]}

    ws = research_tools.WebSearch(env_p, fetch=_FakeSearchTx())
    sres = ws.search("tavily", "kaggle tabular", limit=3)
    assert sres["ok"] is True and "tv_secret_999" not in sres["results"][0]["title"]

    class _FakeFetchTx:
        def get(self, url, **kw):
            if "arxiv.org" in url:
                return {"body": xml.encode("utf-8")}
            if "openalex.org" in url:
                return {"body": json.dumps({"results": []}).encode("utf-8")}
            return {"url": url, "final_url": url, "status": 200, "content_type": "text/html", "body": b"<html><body><p>Hello world</p></body></html>", "bytes": 44, "truncated": False, "redirects": 0}

    wf = research_tools.WebFetch(transport=_FakeFetchTx(), audit_log=tmp_path / "audit.jsonl")
    fres = wf.fetch("https://example.com/doc")
    assert fres["ok"] is True and "Hello world" in fres["text"] and (tmp_path / "audit.jsonl").is_file()
    ps = research_tools.PaperSearch(transport=_FakeFetchTx())
    pres = ps.search("test paper", limit=2)
    assert pres["ok"] is True and len(pres["papers"]) == 1

    # PythonRuntime smoke
    pr = python_runtime.PythonRuntime(Path(sys.executable), Path(sys.prefix), "cpython", "3.13", "x86_64")
    assert pr.site_packages(tmp_path).name == "site-packages"


# ---------------------------------------------------------------------------
# 4. public_asset, asset_leakage, companion_smoke
# ---------------------------------------------------------------------------


def test_public_asset_leakage_and_companion_smoke(tmp_path):
    pol = {
        "automatic": {
            "enabled": True,
            "allow_remote_fetch": True,
            "remote_cache_dir": str(tmp_path / "cache"),
            "classes": {"model": {"published_before": "2027-01-01T00:00:00Z"}},
        }
    }
    rules = public_asset.automatic_rules(pol)
    assert rules is not None and "model" in rules["classes"]

    rev = "a" * 40
    hf_meta = {
        "private": False,
        "gated": False,
        "tags": ["license:apache-2.0"],
        "lastModified": "2026-06-01T00:00:00Z",
        "siblings": [{"rfilename": "weights.bin", "size": 5, "lfs": {"sha256": hashlib.sha256(b"hello").hexdigest(), "size": 5}}],
    }

    class _FakeHfTx:
        def get(self, url, **kw):
            return {"body": json.dumps(hf_meta).encode("utf-8")}

        def download(self, url, consume, **kw):
            return consume(io.BytesIO(b"hello"))

    verifier = public_asset.PublicAssetVerifier(pol, rules, fetch=_FakeHfTx())
    plan = verifier.plan_remote("m1", "model", source=f"https://huggingface.co/org/mod/commit/{rev}", kaggle_ref=None, deadline=time.time() + 60)
    cached = verifier.materialize(plan, "slot1", deadline=time.time() + 60, checkpoint=lambda: None)
    assert (cached / "weights.bin").read_bytes() == b"hello"
    route = verifier.check(cached, plan, deadline=time.time() + 60)
    assert route["kaggle_route"] == "companion"

    # asset_leakage: clean=0, overlap=3
    blind = tmp_path / "blind.csv"
    blind.write_text("id,text\nb1,secret blind prompt\n", encoding="utf-8")
    clean_f = tmp_path / "clean.jsonl"
    clean_f.write_text(json.dumps({"id": "x1", "text": "unrelated"}) + "\n", encoding="utf-8")
    leak_f = tmp_path / "leak.jsonl"
    leak_f.write_text(json.dumps({"id": "x2", "text": "secret blind prompt"}) + "\n", encoding="utf-8")
    assert asset_leakage.scan({"blind": str(blind), "text": "text", "id": "id", "files": [str(clean_f)]}) == 0
    assert asset_leakage.scan({"blind": str(blind), "text": "text", "id": "id", "files": [str(leak_f)]}) == 3

    # companion_smoke.read_safetensors
    st_file = tmp_path / "ok.safetensors"
    hdr = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode("utf-8")
    st_file.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 8)
    companion_smoke.read_safetensors(st_file)
    bad_st = tmp_path / "bad.safetensors"
    bad_st.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 4)
    with pytest.raises(ValueError, match="safetensors"):
        companion_smoke.read_safetensors(bad_st)


# ---------------------------------------------------------------------------
# 5. help_protocol, help_bridge, launch_memory, workspace_restore
# ---------------------------------------------------------------------------


def test_help_protocol_and_help_bridge(tmp_path):
    assert "[REDACTED]" in help_protocol.redact_credentials("Authorization: Bearer sk-1234567890abcdef")
    assert help_protocol.classify_blocker("HTTP 403 proxy blocked")["requires_boss_approval"] is True
    assert help_protocol.classify_blocker("missing dataset mount")["action_owner"] == help_protocol.OWNER_HOST_DATA_OR_ENV

    run_root = tmp_path / "run_help"
    run_root.mkdir()
    hb = help_bridge.HelpBridge(run_root)
    r1 = hb.request_help(task_id="t1", invocation=1, reason="HTTP 403 proxy whitelist needed", unblock_steps="approve")
    assert r1["created"] is True and r1["requires_boss_approval"] is True
    r1_dup = hb.request_help(task_id="t1", invocation=1, reason="HTTP 403 proxy whitelist needed", unblock_steps="approve")
    assert r1_dup["created"] is False and r1_dup["request_id"] == r1["request_id"]

    # Resolution without boss_approved fails closed
    with pytest.raises(PermissionError):
        help_protocol.resolve_help_request(run_root, r1["request_id"], resolution="ok", boss_approved=False)
    help_protocol.resolve_help_request(run_root, r1["request_id"], resolution="approved", resume_hint="retry", boss_approved=True)
    ub = hb.check_unblock(r1["request_id"])
    assert ub["can_resume"] is True and ub["resume_hint"] == "retry"
    hb.mark_resumed(r1["request_id"])
    assert hb.current_unblock(task_id="t1") is None


def test_launch_memory_and_workspace_restore(tmp_path, monkeypatch):
    # u-local generation resolution & revocation
    u_root = tmp_path / "prev" / "u-local"
    gdir = u_root / "generations" / "gen-001"
    notes = gdir / "readonly_notes_bundle"
    notes.mkdir(parents=True)
    (notes / "NOTES_REDACTED.md").write_text("# Notes\n", encoding="utf-8")
    (gdir / "TREE_NEXT.md").write_text("# Tree\n", encoding="utf-8")
    (u_root / "CURRENT.json").write_text(
        json.dumps({"schema": launch_memory.U_LOCAL_CURRENT_SCHEMA, "generation_id": "gen-001", "generation_rel": "generations/gen-001"}),
        encoding="utf-8",
    )
    assert launch_memory.u_local_root_for_path(gdir / "TREE_NEXT.md") == u_root
    payload, gid = launch_memory.resolve_u_local_generation(u_root)
    assert payload == gdir and gid == "gen-001"
    launch_memory.validate_u_local_artifact_path(gdir / "TREE_NEXT.md", part="tree")

    (u_root / "PUBLISH_STATE.json").write_text(json.dumps({"schema": launch_memory.PUBLISH_STATE_SCHEMA, "tree_revoked": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="withdrawn"):
        launch_memory.validate_u_local_publish_state(u_root, ("tree",))

    # Memory.stage & Memory.frozen_mounts
    run_dir = tmp_path / "new_run"
    pub = run_dir / "public-config"
    pub.mkdir(parents=True)
    extra_f = tmp_path / "vol1.md"
    extra_f.write_text("volume 1", encoding="utf-8")
    mem = launch_memory.Memory(
        summary={"mode": "explicit", "files": ["volumes/vol1.md"]},
        files={"volumes/vol1.md": extra_f},
        mounts={"/inputs/prior-notes": notes},
    )
    mem.stage(pub)
    assert (pub / "volumes" / "vol1.md").read_text("utf-8") == "volume 1"
    fm = mem.frozen_mounts(run_dir, resume=False)
    assert fm["/inputs/prior-notes"] == run_dir / "memory-materials" / "prior-notes"
    assert (fm["/inputs/prior-notes"] / "NOTES_REDACTED.md").is_file()
    assert "Explicit Memory Context" in mem.opening()

    # workspace_restore: sealed snapshot resolve + restore
    disk4 = tmp_path / "disk4"
    snap = disk4 / "snap1"
    (snap / "work" / "candidate").mkdir(parents=True)
    (snap / "scratch").mkdir(parents=True)
    (snap / "work" / "candidate" / "train.py").write_text("print(1)\n", encoding="utf-8")
    (snap / "history.json").write_text(
        json.dumps({"schema": "workspace-snapshot/v1", "competition": "demo-comp", "metric": "auc", "entry": "train.py", "image_id": "sha256:abc"}),
        encoding="utf-8",
    )
    for p in sorted(snap.rglob("*"), reverse=True):
        p.chmod(0o555 if p.is_dir() else 0o444)
    snap.chmod(0o555)
    monkeypatch.setattr(workspace_restore, "DISK4", disk4)
    ws_task = SimpleNamespace(workspace_snapshot=str(snap), competition="demo-comp", metric="auc", t0_entry="train.py", validation_root=tmp_path / "val")
    ws_args = SimpleNamespace(profile=tmp_path / "p.json", resume=False, kaggle_contract=tmp_path / "demo" / "task.json", run_dir=tmp_path / "r2", tree=None, dev_brief=None, enable_platform=False)
    ws_ctrl = {"startpoint": {"mode": "warm", "startpoint_id": "task:demo"}, "submission": {"effective_enabled": False}}
    assert workspace_restore.resolve(ws_args, ws_task, ws_ctrl) == snap
    for p in (snap, *snap.rglob("*")):
        p.chmod(0o755 if p.is_dir() else 0o644)


# ---------------------------------------------------------------------------
# 6. run_policy, run_routing, run_preflight, board_contract
# ---------------------------------------------------------------------------


def test_run_policy_routing_preflight_and_board_contract(tmp_path):
    # board_contract
    meta = board_contract.preflight_contract_metadata()
    assert meta["contract_schema"] == board_contract.CONTRACT_SCHEMA
    doc = board_contract.build_board_contract()
    out_p = tmp_path / "board_contract.json"
    board_contract.export_board_contract(out_p)
    ok, diffs = board_contract.check_board_contract(out_p)
    assert ok is True and diffs == []
    assert board_contract.diff_board_contract({"a": 1}, {"a": 2}) == ["a"]
    assert board_contract.main(["--check", str(out_p)]) == 0

    # run_routing
    assert run_routing.load_goal_text(False) is None
    gfile = tmp_path / "GOAL.md"
    gfile.write_text("Win gold.\n", encoding="utf-8")
    assert run_routing.load_goal_text(True, goal_path=gfile) == "Win gold."
    assert run_routing.load_goal_text(True, goal_path=tmp_path / "missing.md")

    sk_dir = tmp_path / "skills"
    (sk_dir / "rsi-breakthrough").mkdir(parents=True)
    (sk_dir / "rsi-breakthrough" / "SKILL.md").write_text("# B\n", encoding="utf-8")
    (sk_dir / "rsi-public-research").mkdir(parents=True)
    (sk_dir / "rsi-public-research" / "SKILL.md").write_text("# R\n", encoding="utf-8")
    rsk_no_pub = run_routing.resolve_skill_paths([], default_skills_dir=sk_dir, use_default_skills=True, include_public_research=False)
    assert len(rsk_no_pub) == 1 and rsk_no_pub[0].name == "rsi-breakthrough"
    sdir, cskills = run_routing.stage_skills(rsk_no_pub, tmp_path / "staged_run")
    assert sdir is not None and cskills == ("/inputs/skills/00-rsi-breakthrough/SKILL.md",)

    with pytest.raises(ValueError, match="alt_worker_model_conflict"):
        run_routing._validate_alt_worker_model_disjoint({"model": "m1"}, primary_model="m1")
    with pytest.raises(ValueError, match="1..30"):
        run_routing._validate_alt_worker_max_calls(0)

    # BoundedWebSearch cap
    bws = run_routing.BoundedWebSearch(tmp_path / "unused.env", max_calls_per_run=1, fetch=None)
    bws._inner = SimpleNamespace(search=lambda p, q, limit=5: {"ok": True, "results": []})
    assert bws.search("tavily", "q1")["ok"] is True
    assert bws.search("tavily", "q2")["error_code"] == "search_quota_exhausted"

    # run_policy build_launch_policy serializes skills as str
    _, args = gen2_run.parse_and_validate_args(["--task", "kaggle", "--mode", "replay", "--no-default-skills"])
    pol = run_policy.build_launch_policy(args, resolved_vision=False, resolved_skills=rsk_no_pub)
    assert all(isinstance(s, str) for s in pol["skills"])
    assert json.dumps(pol)  # JSON serializable

    # run_preflight helpers + preflight_only
    with pytest.raises(ValueError, match="shared disk4"):
        run_preflight._validate_workspace_shared_disk(tmp_path / "local_run", worker="gpu52", gpu_borrow_mode="dedicated")
    pf = run_preflight.preflight_only(args)
    assert pf["contract_schema"] == board_contract.CONTRACT_SCHEMA and isinstance(pf["resolved_policy"], dict)


# ---------------------------------------------------------------------------
# 7. kaggle_delivery/rsi_ml/*
# ---------------------------------------------------------------------------


def test_rsi_ml_delivery_pool_quota_publisher_validator_and_sources(tmp_path):
    # io
    p = tmp_path / "data.json"
    rsi_io.save(p, {"path": tmp_path, "n": 1})
    assert rsi_io.load(p)["n"] == 1
    assert rsi_io._is_transient_net_error(TimeoutError("t")) is True
    assert rsi_io._norm_state("SubmissionStatus.COMPLETE") == "complete"
    assert rsi_io._pos_int({"versionNumber": 3}, "versionNumber") == 3

    # kaggle_pool
    tok_f = _chmod600(tmp_path / "p1.tok")
    tok_f.write_text("KGAT_pool1\n", encoding="utf-8")
    pool_f = tmp_path / "pool.json"
    pool_f.write_text(json.dumps({"accounts": [{"name": "a1", "owner": "a1", "role": "test", "token_file": str(tok_f)}]}), encoding="utf-8")
    pool = kaggle_pool.KaggleAccountPool(pool_f, state_path=tmp_path / "state.json")
    assert pool.get_account("a1")["owner"] == "a1" and pool.is_available("a1", "demo") is True
    pool.mark_exhausted("a1", "demo")
    assert pool.is_available("a1", "demo") is False
    assert kaggle_pool.is_quota_error(RuntimeError("429 Too Many Requests")) is True
    assert kaggle_pool.is_eligibility_error(RuntimeError("Must accept competition rules")) is True

    # mid_quota
    bud = mid_quota.compute_mid_budget(daily_limit=5, used_today=2, reserve_final=1)
    assert bud["remaining_today"] == 3 and bud["available_for_mid"] == 2
    assert mid_quota.count_utc_today_submissions([{"date": "2026-12-15T01:00:00Z"}], today_utc="2026-12-15") == 1
    fq = mid_quota.resolve_mid_quota("demo", settings={"mode": "fixed", "daily_limit": 5, "used_today": 1, "reserve_final": 1})
    assert fq["status"] == "ready" and fq["max_mid"] == 3

    # type_c_validator + mid_delivery
    bdir = tmp_path / "tc_bundle"
    bdir.mkdir()
    (bdir / "train.py").write_text("from __future__ import annotations\nprint('ok')\n", encoding="utf-8")
    (bdir / "weights.bin").write_bytes(b"12345")
    (bdir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": "a1/k",
                "title": "k",
                "code_file": "train.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_internet": False,
                "competition_sources": ["demo"],
            }
        ),
        encoding="utf-8",
    )
    vres = type_c_validator.validate_type_c_bundle(bdir, required_sources=["demo"])
    assert vres["ok"] is True
    up, kdir, dref, kref = mid_delivery._stage_dataset_and_kernel(
        {"key": "cand1", "bundle_dir": str(bdir)},
        {"competition": "demo", "companion_staged_smoke": True},
        tmp_path / "stage_run",
        "a1",
    )
    assert up is not None and dref is not None and kref.startswith("a1/")
    assert (kdir / "train.py").read_text("utf-8").splitlines()[0] == "from __future__ import annotations"
    assert mid_delivery._check_kernel_source_size(kdir, {"max_kernel_source_bytes": 100000}) > 0

    # mid_publisher._advance_item end-to-end
    class _PubApi:
        def get_config_value(self, k):
            return "a1"

        def kernels_push(self, kd):
            return {"versionNumber": 1}

        def kernels_status(self, kr):
            return {"status": "complete"}

        def kernels_list(self, **kw):
            return [{"ref": f"a1/{kw['search']}", "currentVersionNumber": 1, "isPrivate": True}]

        def competition_submit_code(self, fn, msg, comp, kr, ver):
            return {"ref": "ref-7"}

        def competition_submissions(self, comp):
            return [{"ref": "ref-7", "status": "complete", "publicScore": 0.92, "description": "m"}]

    item = {"key": "cand1", "bundle_dir": str(bdir), "is_kernels_only": True, "phase": "queued"}
    for _ in range(5):
        mid_publisher._advance_item(item, {"competition": "demo"}, tmp_path / "pub_run", {"competition": "demo"}, _PubApi())
    assert item["phase"] == "scored" and item["public_score"] == 0.92

    # baseline_sources
    pages = [{"kernels": [{"scriptUrl": "/code/u1/nb1", "bestPublicScore": 0.85, "totalVotes": 5}, {"scriptUrl": "/code/u2/nb2", "bestPublicScore": 0.91, "totalVotes": 2}, {"scriptUrl": "/code/u3/unscored", "totalVotes": 9}]}]
    ranked = baseline_sources.ranked_candidates(pages, direction="higher")
    assert ranked[0]["ref"] == "u2/nb2"
    assert baseline_sources.unscored_vote_candidates(pages, direction="higher")[0]["ref"] == "u3/unscored"


# ---------------------------------------------------------------------------
# 8. scripts/* CLI --help and core flows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "script_name",
    [
        "gen2_run.py",
        "pre_deadline_selection_audit.py",
        "gen2_box_probe.py",
        "adversarial_split_check.py",
        "check_help_requests.py",
        "gen2_build_image.py",
        "gen2_watch_alert.py",
        "gen2_telemetry_sync.py",
        "gen2_subscription_login.py",
    ],
)
def test_all_scripts_cli_help_exit_zero(script_name):
    cp = subprocess.run([sys.executable, str(REPO / "scripts" / script_name), "--help"], capture_output=True, text=True, cwd=str(REPO))
    assert cp.returncode == 0 and "usage:" in (cp.stdout + cp.stderr).lower()


def test_scripts_core_flows(tmp_path):
    # pre_deadline_selection_audit offline flow + receipt confirmation
    subs = [
        {"ref": "101", "status": "complete", "public_score": 0.81, "date": "2026-12-10T00:00:00Z", "description": "m1"},
        {"ref": "102", "status": "complete", "public_score": 0.90, "date": "2026-12-11T00:00:00Z", "description": "m2"},
    ]
    rcpt = tmp_path / "FINAL_SELECTION_RECEIPT.json"
    rep = pre_deadline_selection_audit.audit_competition(
        "demo-comp",
        direction="max",
        deadline="2026-12-16T00:00:00Z",
        max_selections=2,
        now=1_797_300_000.0,
        receipt_path=rcpt,
        confirm_account="zhitaoz",
        confirm_refs=["102", "101"],
        account_specs=[{"name": "zhitaoz", "owner": "zhitaoz", "is_primary": True}],
        submissions_fetcher=lambda _c, _s: subs,
    )
    assert rep["confirm_saved"] is True and rep["status"] == "ok" and rep["exit_code"] == 0
    assert "demo-comp" in pre_deadline_selection_audit.format_audit_report(rep)

    # adversarial_split_check: clean split ok vs shifted split blocked & acknowledged
    tr = tmp_path / "train.csv"
    te = tmp_path / "test.csv"
    tr.write_text("x,y\n" + "\n".join(f"{i % 5},0" for i in range(60)) + "\n", encoding="utf-8")
    te.write_text("x,y\n" + "\n".join(f"{i % 5},1" for i in range(60)) + "\n", encoding="utf-8")
    res_ok = adversarial_split_check.run_adversarial_split_check(tr, te, target_cols=["y"])
    assert res_ok["status"] == "ok" and res_ok["auc"] is not None
    te_shift = tmp_path / "test_shift.csv"
    te_shift.write_text("x,y\n" + "\n".join(f"{100 + i},1" for i in range(60)) + "\n", encoding="utf-8")
    res_blk = adversarial_split_check.run_adversarial_split_check(tr, te_shift, target_cols=["y"])
    assert res_blk["status"] == "blocked"
    res_ack = adversarial_split_check.run_adversarial_split_check(tr, te_shift, target_cols=["y"], ack_reason="temporal split expected")
    assert res_ack["status"] == "acknowledged"

    # check_help_requests CLI discover + check + resolve
    hrun = tmp_path / "help_cli_run"
    hrun.mkdir()
    hb = help_bridge.HelpBridge(hrun)
    hreq = hb.request_help(task_id="t9", invocation=1, reason="missing dataset mount", unblock_steps="mount it")
    assert len(check_help_requests.discover_help_files([str(hrun)])) == 1
    assert check_help_requests.main([str(hrun), "--json"]) == 0
    assert check_help_requests.main(["--resolve", str(hrun), "--id", hreq["request_id"], "--resolution", "mounted"]) == 0
    assert check_help_requests.main([str(hrun)]) == 1  # no open requests left

    # gen2_telemetry_sync discovery + dry-run sync
    d4 = tmp_path / "d4"
    traj = d4 / "demo_run" / "trajectory"
    traj.mkdir(parents=True)
    (traj / "model-relay-summary.jsonl").write_text("", encoding="utf-8")
    disc = gen2_telemetry_sync.discover_gen2_relay_sources(disk4_roots=[d4], state_root=None)
    assert "demo_run" in disc
    sync_out = gen2_telemetry_sync.sync_all_gen2_telemetry(export_dir=tmp_path / "exp", disk4_roots=[d4], state_root=None, dry_run=True)
    assert sync_out["totals"]["runs_discovered"] == 1

    # gen2_watch_alert empty runs -> EXIT_OK
    alerts, code = gen2_watch_alert.evaluate_alerts(run_dirs=(), runs_roots=(), state_root=tmp_path / "no_state", state_file=tmp_path / "watch_state.json")
    assert alerts == [] and code == gen2_watch_alert.EXIT_OK

    # gen2_box_probe.responses_events
    evs = gen2_box_probe.responses_events("m", 1, text="hello")
    assert len(evs) == 4 and evs[-1]["type"] == "response.completed"


def test_final_dedup_retires_unsent_mid_but_preserves_failed_ref(tmp_path):
    _, binding, _, _ = _make_csv_binding(tmp_path)
    run = tmp_path / "final"
    bridge = kaggle_bridge.KaggleBridge(
        run, binding, _FakeBridgePlatform(remaining=5, is_kernels_only=False),
        clock=lambda: 1_800_000_000.0, allow_test_account_final=True,
    )
    ident = _stage_candidate_for_bridge(run, "c1", binding)
    mid = bridge.enqueue("c1", "mid", ident)
    account = binding.task.accounts.selected_account
    assert bridge.resolve_final_account("c1", ident, None, [account]) == account
    path = bridge.jobs / (mid["id"] + ".json")
    row = json.loads(path.read_text())
    assert row["phase"] == "failed" and row["failure"] == "superseded_by_final"
    path.write_text(json.dumps({**row, "ref": "existing"}))
    with pytest.raises(PermissionError, match="skipped_existing_failed_submission"):
        bridge.resolve_final_account("c1", ident, None, [account])
