"""Tests for Gen 2 direct_zip Kaggle contracts, bridge, judge dispatch, and kaggle==2.2.4 pagination."""

from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from gen2_harness.contracts import artifact_hash, digest
from integrations.gen2_ops._host import read_object, write_object
from integrations.gen2_ops.kaggle_account import KaggleProcess, _sdk, _submissions
from integrations.gen2_ops.kaggle_bridge import KaggleBridge, PlatformUnavailable
from integrations.gen2_ops.kaggle_task import (
    DirectZipSchema,
    KaggleTask,
    task_allowed_telemetry_metrics,
    task_allowed_telemetry_salts,
)
from integrations.gen2_thin.eval_queue import EvalQueue, build_eval_telemetry
from integrations.gen2_thin.service import Host
from integrations.gen2_thin.platform import (
    Submissions,
    check_deployment_parity,
    closeout_platform,
    has_pending_platform_work,
)
from integrations.gen2_thin.runner import select
from integrations.gen2_ops import kaggle_runtime, run_preflight
from scripts import gen2_run


def stamp(offset):
    return (datetime.now(timezone.utc) + timedelta(seconds=offset)).isoformat()


def make_zip(path: Path, members: dict[str, bytes]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


def fixture_direct_zip_binding(tmp: Path, *, account: str = "aodiwang"):
    root = tmp / "private"
    root.mkdir(parents=True, exist_ok=True)
    t0 = root / "t0"
    t0.mkdir()
    make_zip(t0 / "submission.zip", {"invsqrt.kmb": b"abc", "dqi.kmb": b"def"})
    (t0 / "build.py").write_text("print('t0')\n", encoding="utf-8")

    scorer = root / "score_dev.py"
    scorer.write_text(
        """import argparse, json, zipfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--candidate", type=Path, required=True)
ap.add_argument("--output", type=Path, required=True)
args = ap.parse_args()
with zipfile.ZipFile(args.candidate) as zf:
    size = sum(i.file_size for i in zf.infolist())
    bad = "bad.flag" in zf.namelist()
out = {
    "valid": not bad,
    "dev_score": None if bad else round(33.5 + size / 1000.0, 6),
    "samples": [
        {
            "salt": "2",
            "valid": not bad,
            "score": 33.6,
            "invsqrt": {"status": "PASS", "score": 60109.76, "num_qubits": 36, "toffoli_count": 300},
            "dqi": {"status": "PASS", "score": 305e9, "num_qubits": 900, "phase_errors": 0, "value_errors": 8},
        }
    ],
}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(out), encoding="utf-8")
raise SystemExit(1 if bad else 0)
""",
        encoding="utf-8",
    )

    validator = root / "validate_quantum_zip.py"
    validator.write_text(
        """import argparse, json, zipfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--candidate", type=Path, required=True)
ap.add_argument("--output", type=Path, required=True)
args = ap.parse_args()
with zipfile.ZipFile(args.candidate) as zf:
    names = set(zf.namelist())
ok = {"invsqrt.kmb", "dqi.kmb"} <= names
out = {
    "valid": ok,
    "delivery_valid": 1 if ok else 0,
    "members": len(names),
    "compressed_bytes": args.candidate.stat().st_size,
    "solution_kind": "compiled_quantum_circuits_direct_zip",
}
if not ok:
    out["error"] = "missing required members"
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(out), encoding="utf-8")
raise SystemExit(0 if ok else 1)
""",
        encoding="utf-8",
    )

    t0_sha = artifact_hash(t0)
    write_object(
        root / "VALIDATION_LOCK.json",
        {
            "version": "test-direct-zip",
            "data_version": "quantum-fixture",
            "split_keys": ["salt"],
            "cutoff": stamp(-10000),
            "primary": {"metric": "quantum_metric", "direction": "maximize"},
            "sha256": {
                "score_dev.py": digest(scorer),
                "validate_quantum_zip.py": digest(validator),
            },
        },
    )
    task = KaggleTask(
        competition="google-verifiable-quantum-circuit-compilation",
        type="direct_zip",
        metric="quantum_metric",
        direction="maximize",
        validation_root=str(root),
        fixed_split=None,
        scorer_entrypoint="score_dev.py",
        t0_mount="t0",
        t0_entry="submission.zip",
        submission_filename="submission.zip",
        env_root="/mnt/zt/local/runtimes/ml-py311-full",
        auth_mode="subscription",
        pi_api="openai-responses",
        research_deadline=stamp(14400),
        submission_deadline=stamp(20000),
        seal_buffer_sec=1500,
        round_id="quantum-r12-test",
        account_policy={
            "accounts": {"zhitaoz": "main", "aodiwang": "test"},
            "selected_account": account,
            "reserve_final": 1,
        },
        gpu={"min_free_gib": 1},
        model="gpt-6.2-astra",
        context_window=272000,
        model_budget={
            "max_requests": 100,
            "max_cost_usd": "0",
            "account": "pi-chatgpt-subscription",
            "account_max_cost_usd": "0",
            "max_in_flight": 4,
            "account_max_in_flight": 4,
            "subagent_model": "gpt-6.2-sol",
            "pricing": {
                "model": "gpt-6.2-astra",
                "context_window": 272000,
                "max_output_tokens": 32768,
                "input_per_million": "0",
                "output_per_million": "0",
            },
        },
        direct_zip={
            "scorer_python": sys.executable,
            "delivery_entrypoint": "validate_quantum_zip.py",
            "delivery_python": sys.executable,
            "t0_sha256": t0_sha,
            "fold": "3salts",
            "seed": 2,
            "salts": ["2", "777", "cc-c03-replay"],
        },
    )
    return task.binding(validate_private=lambda path: path.relative_to(tmp))


class MockDirectZipPlatform:
    def __init__(self, *, quota=5, disconnect=False):
        self.quota = quota
        self.disconnect = disconnect
        self.sent = {}
        self.calls = []
        self.submitted_paths = []

    def call(self, operation, row):
        self.calls.append((operation, row.get("id")))
        if operation == "quota":
            return {
                "source": "live_kaggle_api",
                "status": "ready",
                "competition": row["competition"],
                "remaining_today": self.quota,
                "submissions_disabled": False,
                "is_kernels_only": False,
            }
        if operation == "reconcile":
            return {"ref": self.sent.get(row["message"])}
        if operation == "submit":
            assert row["type"] == "direct_zip"
            assert Path(row["artifact_path"]).is_file()
            assert zipfile.is_zipfile(row["artifact_path"])
            self.submitted_paths.append(row["artifact_path"])
            self.sent[row["message"]] = "ref-q-901"
            if self.disconnect:
                self.disconnect = False
                raise PlatformUnavailable("synthetic_disconnect")
            return {"ref": "ref-q-901"}
        if operation == "score":
            return {"ref": "ref-q-901", "status": "scored", "public_score": 33.777}
        if operation == "selection":
            return {"confirmed_refs": [], "confirmed_at": 0.0, "evidence": "none"}
        raise AssertionError(operation)


def test_direct_zip_contract_score_delivery_and_judge_job(tmp_path, monkeypatch, capsys):
    binding = fixture_direct_zip_binding(tmp_path)
    assert isinstance(binding.schema, DirectZipSchema)
    check_deployment_parity(binding)
    assert binding.check_split()["status"] == "direct_zip"

    # Reject missing direct_zip section or bad zip
    bad_zip = tmp_path / "not_a_zip.zip"
    bad_zip.write_text("not a zip", encoding="utf-8")
    with pytest.raises(ValueError, match="valid zip"):
        binding.score_direct_zip(bad_zip)

    # Judge job dispatch for score & delivery
    private = tmp_path / "run_priv"
    cid = "cand1"
    promoted = private / "host" / "promoted" / cid
    promoted.mkdir(parents=True)
    (private / "host" / "eval").mkdir(parents=True, exist_ok=True)
    zip_file = make_zip(promoted / "submission.zip", {"invsqrt.kmb": b"1234", "dqi.kmb": b"5678"})
    identity = {
        "kind": "directory",
        "entry": "submission.zip",
        "sha256": artifact_hash(promoted),
        "entry_sha256": digest(zip_file),
    }
    write_object(private / "host" / "eval" / f"{cid}.json", {"id": cid, "identity": identity, "oof": None, "test_pred": None})
    write_object(private / "JUDGE.json", {"task": "kaggle", "kaggle": asdict(binding.task), "platform": {}})

    monkeypatch.setattr(kaggle_runtime, "gpu16_only", lambda: None)
    monkeypatch.setattr(kaggle_runtime, "private_directory", lambda p: Path(p))
    monkeypatch.setattr("integrations.gen2_ops.kaggle_task.LOCAL", tmp_path / "nvme")

    gen2_run.judge_job(private, cid, "score")
    scored = json.loads(capsys.readouterr().out)
    assert scored["dev_score"] == pytest.approx(33.508)
    assert scored["sample_count"] == 1
    assert scored["breakdown"]["samples"][0]["tracks"]["dqi"]["phase_errors"] == 0
    # Without explicit allowed_salts authorization, build_eval_telemetry refuses sample breakdown (fail-closed)
    assert "breakdown" not in build_eval_telemetry(scored, eval_wall_sec=1.2)
    telemetry = build_eval_telemetry(
        scored,
        eval_wall_sec=1.2,
        telemetry_config={
            "allowed_metrics": task_allowed_telemetry_metrics(binding.task),
            "allowed_salts": task_allowed_telemetry_salts(binding),
        },
    )
    assert telemetry["breakdown"]["samples"][0]["salt"] == "2"
    assert telemetry["breakdown"]["samples"][0]["tracks"]["dqi"]["phase_errors"] == 0

    gen2_run.judge_job(private, cid, "delivery")
    delivery = json.loads(capsys.readouterr().out)
    assert delivery["delivery_ready"] is True
    assert delivery["delivery_valid"] is True
    assert delivery["members"] == 2

    # Failing delivery validator must raise
    bad_cid = "cand_bad"
    bad_dir = private / "host" / "promoted" / bad_cid
    bad_dir.mkdir(parents=True)
    bad_file = make_zip(bad_dir / "submission.zip", {"only_one.kmb": b"x"})
    bad_ident = {
        "kind": "directory",
        "entry": "submission.zip",
        "sha256": artifact_hash(bad_dir),
        "entry_sha256": digest(bad_file),
    }
    write_object(private / "host" / "eval" / f"{bad_cid}.json", {"id": bad_cid, "identity": bad_ident, "oof": None, "test_pred": None})
    # Failing delivery validator must raise fixed short code without leaking raw private validator text
    with pytest.raises(ValueError, match="direct_zip_delivery_rejected") as exc_info:
        gen2_run.judge_job(private, bad_cid, "delivery")
    assert "missing required members" not in str(exc_info.value)


def test_direct_zip_bridge_submit_dedup_and_reserve_final(tmp_path):
    binding = fixture_direct_zip_binding(tmp_path)
    run = tmp_path / "run"
    promote = run / "host" / "promoted" / "cand1"
    promote.mkdir(parents=True)
    zip_path = make_zip(promote / "submission.zip", {"invsqrt.kmb": b"abc", "dqi.kmb": b"def"})
    identity = {
        "kind": "directory",
        "entry": "submission.zip",
        "sha256": artifact_hash(promote),
        "entry_sha256": digest(zip_path),
    }

    platform = MockDirectZipPlatform(quota=1, disconnect=True)
    bridge = KaggleBridge(run, binding, platform)
    q1 = bridge.enqueue("cand1", "mid", identity)
    assert q1["status"] == "queued"
    assert q1["artifact_sha"] == digest(zip_path)
    # Content-hash dedup returns already_queued even for a different candidate id with identical zip bytes
    promote2 = run / "host" / "promoted" / "cand2"
    promote2.mkdir(parents=True)
    zip_path2 = make_zip(promote2 / "submission.zip", {"invsqrt.kmb": b"abc", "dqi.kmb": b"def"})
    identity2 = {
        "kind": "directory",
        "entry": "submission.zip",
        "sha256": artifact_hash(promote2),
        "entry_sha256": digest(zip_path2),
    }
    q2 = bridge.enqueue("cand2", "mid", identity2)
    assert q2["status"] == "already_queued"
    assert q2["id"] == q1["id"]

    # Enforced reserve_final=1 blocks when quota==1
    bridge.tick()  # queued -> submit
    bridge.tick()  # submit blocked by reserve_final
    assert bridge.submission_status()["items"][0]["blocked_reason"] == "submission_quota_or_final_reserve"
    assert not platform.sent

    # Quota=2 allows mid submit, survives disconnect via reconcile, and reaches scored
    platform.quota = 2
    bridge.tick()
    assert len(platform.sent) == 1
    bridge.tick()  # reconcile -> score_wait
    assert bridge.submission_status()["items"][0]["phase"] == "score_wait"
    bridge.tick()  # score_wait -> scored
    item = bridge.submission_status()["items"][0]
    assert item["phase"] == "scored"
    assert item["public_score"] == pytest.approx(33.777)
    assert len([op for op, _ in platform.calls if op == "submit"]) == 1


def test_submissions_handles_kaggle_2_2_4_list_and_object_responses(monkeypatch):
    # Case 1: kaggle==2.2.4 returns list[ApiSubmission | None] with < page_size items
    calls = []

    class ListApi:
        def competition_submissions(self, competition, page_token=None, page_number=-1, page_size=50):
            calls.append((competition, page_token, page_number, page_size))
            return [SimpleNamespace(ref=101, description="gen2-a"), None, SimpleNamespace(ref=102, description="gen2-b")]

    items = list(_submissions(ListApi(), "comp"))
    assert [x.ref for x in items] == [101, 102]
    assert len(calls) == 1

    # Case 2: kaggle==2.2.4 returns None
    class NoneApi:
        def competition_submissions(self, competition, page_token=None, page_size=50):
            return None

    assert list(_submissions(NoneApi(), "comp")) == []

    # Case 3: kaggle==2.2.4 multi-page list with page_number pagination + loop guard on repeated refs
    page_calls = []

    class MultiPageListApi:
        def competition_submissions(self, competition, page_token=None, page_number=1, page_size=50):
            page_calls.append(page_number)
            if page_number == 1:
                return [SimpleNamespace(ref=i) for i in range(1, 51)]
            if page_number == 2:
                return [SimpleNamespace(ref=i) for i in range(51, 55)]
            raise AssertionError("should stop after short page")

    multi = list(_submissions(MultiPageListApi(), "comp"))
    assert len(multi) == 54
    assert page_calls == [1, 2]

    # Case 4: server ignores page_number and repeats page 1 -> stops cleanly without infinite loop
    repeat_calls = []

    class RepeatingListApi:
        def competition_submissions(self, competition, page_token=None, page_number=1, page_size=50):
            repeat_calls.append(page_number)
            return [SimpleNamespace(ref=i) for i in range(1, 51)]

    repeated = list(_submissions(RepeatingListApi(), "comp"))
    assert len(repeated) == 50
    assert repeat_calls == [1, 2]

    # Case 5: paginated response object (.submissions + .next_page_token)
    tokens = []

    class ObjApi:
        def competition_submissions(self, competition, page_token=None, page_size=50):
            tokens.append(page_token)
            if page_token is None:
                return SimpleNamespace(submissions=[SimpleNamespace(ref=1)], next_page_token="tok2")
            return SimpleNamespace(submissions=[SimpleNamespace(ref=2)], next_page_token=None)

    obj_items = list(_submissions(ObjApi(), "comp"))
    assert [x.ref for x in obj_items] == [1, 2]
    assert tokens == [None, "tok2"]

    # Case 6: end-to-end _sdk('reconcile' / 'score' / 'selection') with list-returning API
    fixture_host = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host")
    monkeypatch.syspath_prepend(str(fixture_host / "src"))
    sub = SimpleNamespace(
        ref=59277173,
        description="gen2-abc",
        status="SubmissionStatus.COMPLETE",
        public_score="33.62555",
        is_selected_for_final_scoring=True,
    )
    fake_api = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda _k: "aodiwang",
        competition_submissions=lambda comp, page_token=None, page_size=50: [sub],
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=fake_api))
    assert _sdk("reconcile", {"account": "aodiwang", "competition": "comp", "message": "gen2-abc"}) == {"ref": 59277173}
    assert _sdk("score", {"account": "aodiwang", "competition": "comp", "ref": "59277173"}) == {
        "ref": "59277173",
        "status": "scored",
        "public_score": 33.62555,
    }
    sel = _sdk("selection", {"account": "aodiwang", "competition": "comp"})
    assert sel["scored_refs"] == ["59277173"]
    assert sel["confirmed_refs"] == ["59277173"]


def test_gen2_run_setup_direct_zip_live_caps_round_window(tmp_path, monkeypatch):
    binding = fixture_direct_zip_binding(tmp_path)
    contract_path = tmp_path / "kaggle_contract.json"
    write_object(contract_path, asdict(binding.task))
    rules_path = tmp_path / "rules.md"
    rules_path.write_text("# Rules\n", encoding="utf-8")
    platform_cfg = tmp_path / "platform_config.json"
    write_object(
        platform_cfg,
        {
            "platform_python": sys.executable,
            "research_host": "/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host",
            "accounts_file": str(tmp_path / "accounts.json"),
        },
    )
    write_object(tmp_path / "accounts.json", {"accounts": {"aodiwang": {"token_file": str(tmp_path / "tok")}}})

    monkeypatch.setattr(run_preflight, "private_file", lambda p: Path(p))
    monkeypatch.setattr(run_preflight, "private_directory", lambda p: Path(p))
    monkeypatch.setattr(run_preflight, "local_private", lambda p: Path(p))
    monkeypatch.setattr("integrations.gen2_ops.kaggle_task.LOCAL", tmp_path / "nvme")

    args = SimpleNamespace(
        task="kaggle",
        mode="live",
        dry_run=False,
        kaggle_contract=contract_path,
        platform_config=platform_cfg,
        rules=rules_path,
        pi_api="openai-responses",
        auth_mode="subscription",
        seconds=14400,
        seal_buffer=1500,
    )
    run_dir = tmp_path / "run_out"
    priv_dir = tmp_path / "priv_out"
    run_dir.mkdir()
    priv_dir.mkdir()
    config, mounts, t0, entry, direction, ruler, research_end, submission_end, rules, budget, out_binding = gen2_run.setup(
        args, run_dir, priv_dir, SimpleNamespace()
    )
    assert config["task"] == "kaggle"
    assert config["kaggle"]["type"] == "direct_zip"
    assert entry == "submission.zip"
    assert direction == 1
    assert ruler == ("quantum_metric", "3salts", 2)
    assert 12800 <= (research_end - datetime.now(timezone.utc).timestamp()) <= 12950
    assert 14300 <= (submission_end - datetime.now(timezone.utc).timestamp()) <= 14450
    assert out_binding.task.model == "gpt-6.2-astra"
    assert budget["subagent_model"] == "gpt-6.2-sol"


def _make_promoted_zip(private: Path, cid: str, members: dict[str, bytes], *, extra_files: dict[str, str] | None = None):
    promote = private / "host" / "promoted" / cid
    promote.mkdir(parents=True, exist_ok=True)
    zip_path = make_zip(promote / "submission.zip", members)
    for rel, content in (extra_files or {}).items():
        (promote / rel).write_text(content, encoding="utf-8")
    identity = {
        "kind": "directory",
        "entry": "submission.zip",
        "sha256": artifact_hash(promote),
        "entry_sha256": digest(zip_path),
    }
    return promote, zip_path, identity


def test_fix1_authorized_test_account_final_closeout_and_main_guard(tmp_path):
    now = datetime.now(timezone.utc).timestamp()

    # Case A: Test account with allow_test_account_final=True and winner beating T0 -> auto FINAL submit + honest manual warning
    binding = fixture_direct_zip_binding(tmp_path / "case_a", account="aodiwang")
    priv = tmp_path / "case_a" / "priv"
    run_dir = tmp_path / "case_a" / "run"
    (priv / "host").mkdir(parents=True)
    run_dir.mkdir(parents=True)
    _, _, ident_win = _make_promoted_zip(priv, "cand_win", {"invsqrt.kmb": b"better", "dqi.kmb": b"better"})
    _, _, ident_t0 = _make_promoted_zip(priv, "t0", {"invsqrt.kmb": b"abc", "dqi.kmb": b"def"})
    t0 = {"id": "t0", "identity": ident_t0, "dev_score": 33.60937542722001, "delivery": {"baseline": "frozen_t0"}}
    rows = [{"id": "cand_win", "state": "scored", "dev_score": 33.75, "identity": ident_win, "test_pred": None,
             "delivery": {"delivery_ready": True, "delivery_valid": True}}]

    platform = MockDirectZipPlatform(quota=1, disconnect=False)
    bridge = KaggleBridge(
        priv, binding, platform,
        allow_test_account_final=True,
        research_end=now + 60,
        submission_end=now + 600,
    )
    evals = SimpleNamespace(rows=lambda: rows, status=lambda cid: next(r for r in rows if r["id"] == cid))
    submissions = Submissions(priv, evals, now + 60, now + 600, bridge=bridge)
    host = SimpleNamespace(
        run=run_dir, private=priv, direction=1, task_type="direct_zip", phase="sealed",
        evals=evals, public_scores=bridge.public_results, heartbeat=lambda: None,
    )
    seal, closeout = closeout_platform(
        host, bridge, submissions, t0, "kaggle",
        final_slots=2, submission_end=now + 600,
        allow_test_account_final=True,
        mid_readback_budget_sec=0.0, poll_interval=0.0,
        on_poll=submissions.tick,
        sleep=lambda _s: None,
    )
    assert seal["refs"][0] == "cand_win"
    assert seal["beats_t0"] is True
    assert closeout["final_action"] == "enqueued_final"
    assert closeout["final_submit_enqueued"] is True
    assert closeout["manual_selection_required"] is True
    assert "manual_selection_required" in closeout["selection_warning"]
    assert len([op for op, _ in platform.calls if op == "submit"]) == 1
    assert seal["public_lb"]["public_lb_verified"]["score"] == pytest.approx(33.777)
    assert (run_dir / "SEAL.json").is_file()
    assert (run_dir / "FINAL_CLOSEOUT.json").is_file()
    assert (run_dir / "DELIVERY.json").is_file()

    # Case B: Test account with allow_test_account_final=True but NO candidate beats T0 -> 0 submits, honest fallback
    binding_b = fixture_direct_zip_binding(tmp_path / "case_b", account="aodiwang")
    priv_b = tmp_path / "case_b" / "priv"
    run_b = tmp_path / "case_b" / "run"
    (priv_b / "host").mkdir(parents=True)
    run_b.mkdir(parents=True)
    _, _, ident_worse = _make_promoted_zip(priv_b, "cand_worse", {"invsqrt.kmb": b"worse", "dqi.kmb": b"worse"})
    _, _, ident_t0_b = _make_promoted_zip(priv_b, "t0", {"invsqrt.kmb": b"abc", "dqi.kmb": b"def"})
    t0_b = {"id": "t0", "identity": ident_t0_b, "dev_score": 33.60937542722001, "delivery": {"baseline": "frozen_t0"}}
    rows_b = [{"id": "cand_worse", "state": "scored", "dev_score": 33.50, "identity": ident_worse, "test_pred": None,
               "delivery": {"delivery_ready": True, "delivery_valid": True}}]
    platform_b = MockDirectZipPlatform(quota=5, disconnect=False)
    bridge_b = KaggleBridge(priv_b, binding_b, platform_b, allow_test_account_final=True,
                            research_end=now + 60, submission_end=now + 600)
    evals_b = SimpleNamespace(rows=lambda: rows_b, status=lambda cid: next(r for r in rows_b if r["id"] == cid))
    subs_b = Submissions(priv_b, evals_b, now + 60, now + 600, bridge=bridge_b)
    host_b = SimpleNamespace(
        run=run_b, private=priv_b, direction=1, task_type="direct_zip", phase="sealed",
        evals=evals_b, public_scores=bridge_b.public_results, heartbeat=lambda: None,
    )
    seal_b, closeout_b = closeout_platform(
        host_b, bridge_b, subs_b, t0_b, "kaggle",
        final_slots=2, submission_end=now + 600,
        allow_test_account_final=True,
        mid_readback_budget_sec=0.0, poll_interval=0.0,
        on_poll=subs_b.tick,
        sleep=lambda _s: None,
    )
    assert seal_b["refs"] == ["t0"]
    assert seal_b["is_t0_fallback"] is True
    assert seal_b["reason"] == "t0_fallback_no_candidate_beat_t0"
    assert closeout_b["final_action"] == "skipped_t0_fallback"
    assert closeout_b["t0_fallback_skipped_submit"] is True
    assert len([op for op, _ in platform_b.calls if op == "submit"]) == 0

    # Case C: Main account (zhitaoz) NEVER auto-submits FINAL even if allow_test_account_final=True
    binding_c = fixture_direct_zip_binding(tmp_path / "case_c", account="zhitaoz")
    priv_c = tmp_path / "case_c" / "priv"
    run_c = tmp_path / "case_c" / "run"
    (priv_c / "host").mkdir(parents=True)
    run_c.mkdir(parents=True)
    _, _, ident_main = _make_promoted_zip(priv_c, "cand_main", {"invsqrt.kmb": b"main", "dqi.kmb": b"main"})
    _, _, ident_t0_c = _make_promoted_zip(priv_c, "t0", {"invsqrt.kmb": b"abc", "dqi.kmb": b"def"})
    t0_c = {"id": "t0", "identity": ident_t0_c, "dev_score": 33.60937542722001, "delivery": {"baseline": "frozen_t0"}}
    rows_c = [{"id": "cand_main", "state": "scored", "dev_score": 34.0, "identity": ident_main, "test_pred": None,
               "delivery": {"delivery_ready": True, "delivery_valid": True}}]
    platform_c = MockDirectZipPlatform(quota=5, disconnect=False)
    bridge_c = KaggleBridge(priv_c, binding_c, platform_c, allow_test_account_final=True,
                            research_end=now + 60, submission_end=now + 600)
    evals_c = SimpleNamespace(rows=lambda: rows_c, status=lambda cid: next(r for r in rows_c if r["id"] == cid))
    subs_c = Submissions(priv_c, evals_c, now + 60, now + 600, bridge=bridge_c)
    host_c = SimpleNamespace(
        run=run_c, private=priv_c, direction=1, task_type="direct_zip", phase="sealed",
        evals=evals_c, public_scores=bridge_c.public_results, heartbeat=lambda: None,
    )
    seal_c, closeout_c = closeout_platform(
        host_c, bridge_c, subs_c, t0_c, "kaggle",
        final_slots=2, submission_end=now + 600,
        allow_test_account_final=True,
        mid_readback_budget_sec=0.0, poll_interval=0.0,
        on_poll=subs_c.tick,
        sleep=lambda _s: None,
    )
    assert closeout_c["final_action"] == "skipped_approval_required"
    assert len([op for op, _ in platform_c.calls if op == "submit"]) == 0
    # Even direct manual enqueue on zhitaoz still blocks on round_approval_required
    bridge_c.enqueue("cand_main", "final", ident_main)
    bridge_c.tick()
    bridge_c.tick()
    assert bridge_c.submission_status()["items"][0]["blocked_reason"] == "round_approval_required"
    assert len([op for op, _ in platform_c.calls if op == "submit"]) == 0


def test_fix2_t0_dev_score_regression_guard_and_bounded_mid_readback(tmp_path):
    # Maximize: regression (33.50) and exact tie (33.60937542722001) cannot displace T0
    priv = tmp_path / "reg_max" / "priv"
    run_dir = tmp_path / "reg_max" / "run"
    (priv / "host").mkdir(parents=True)
    run_dir.mkdir(parents=True)
    t0 = {"id": "t0", "dev_score": 33.60937542722001, "identity": {"entry": "submission.zip", "sha256": "t0d", "entry_sha256": "t0z"}}
    rows = [
        {"id": "cand_reg", "state": "scored", "dev_score": 33.50, "identity": {"entry": "submission.zip", "sha256": "r1", "entry_sha256": "z1"},
         "delivery": {"delivery_ready": True}},
        {"id": "cand_tie", "state": "scored", "dev_score": 33.60937542722001, "identity": {"entry": "submission.zip", "sha256": "r2", "entry_sha256": "z2"},
         "delivery": {"delivery_ready": True}},
    ]
    host_max = SimpleNamespace(run=run_dir, private=priv, direction=1, task_type="direct_zip",
                               evals=SimpleNamespace(rows=lambda: rows),
                               public_scores=lambda: {"cand_reg": {"public_lb_verified": {"score": 33.50}, "public_lb_pending": []}})
    seal_max = select(host_max, t0, "kaggle", top_k=2)
    assert seal_max["refs"] == ["t0"]
    assert seal_max["reason"] == "t0_fallback_no_candidate_beat_t0"
    assert seal_max["beats_t0"] is False

    # Minimize: higher score (0.80) cannot displace lower T0 (0.50), lower score (0.40) wins
    t0_min = {"id": "t0", "dev_score": 0.50, "identity": {"sha256": "t0m"}}
    rows_min = [{"id": "worse_min", "state": "scored", "dev_score": 0.80, "identity": {"sha256": "wm"}, "delivery": {"delivery_ready": True}}]
    host_min = SimpleNamespace(run=run_dir, private=priv, direction=-1, evals=SimpleNamespace(rows=lambda: rows_min), public_scores=lambda: {})
    assert select(host_min, t0_min, "kaggle")["refs"] == ["t0"]
    rows_min.append({"id": "better_min", "state": "scored", "dev_score": 0.40, "identity": {"sha256": "bm"}, "delivery": {"delivery_ready": True}})
    assert select(host_min, t0_min, "kaggle")["refs"][0] == "better_min"

    # Bounded MID readback settles an in-flight MID before freezing FINAL and reuses it when top-dev matches (0 duplicate uploads)
    now = datetime.now(timezone.utc).timestamp()
    binding = fixture_direct_zip_binding(tmp_path / "mid_rb", account="aodiwang")
    priv_rb = tmp_path / "mid_rb" / "priv"
    run_rb = tmp_path / "mid_rb" / "run"
    (priv_rb / "host").mkdir(parents=True)
    run_rb.mkdir(parents=True)
    _, _, ident_a = _make_promoted_zip(priv_rb, "cand_a", {"invsqrt.kmb": b"aaa", "dqi.kmb": b"aaa"})
    _, _, ident_b = _make_promoted_zip(priv_rb, "cand_b", {"invsqrt.kmb": b"bbb", "dqi.kmb": b"bbb"})
    _, _, ident_t0 = _make_promoted_zip(priv_rb, "t0", {"invsqrt.kmb": b"abc", "dqi.kmb": b"def"})
    t0_rb = {"id": "t0", "identity": ident_t0, "dev_score": 33.60937542722001, "delivery": {"baseline": "frozen_t0"}}
    rows_rb = [
        {"id": "cand_a", "state": "scored", "dev_score": 33.70, "identity": ident_a, "test_pred": None, "delivery": {"delivery_ready": True}},
        {"id": "cand_b", "state": "scored", "dev_score": 33.75, "identity": ident_b, "test_pred": None, "delivery": {"delivery_ready": True}},
    ]

    class PendingMidPlatform(MockDirectZipPlatform):
        def __init__(self):
            super().__init__(quota=3, disconnect=False)
            self.score_polls = 0

        def call(self, operation, row):
            if operation == "score":
                self.calls.append((operation, row.get("id")))
                self.score_polls += 1
                if self.score_polls < 2:
                    return {"ref": row["ref"], "status": "pending", "public_score": None}
                return {"ref": row["ref"], "status": "scored", "public_score": 33.888}
            return super().call(operation, row)

    plat_rb = PendingMidPlatform()
    bridge_rb = KaggleBridge(priv_rb, binding, plat_rb, allow_test_account_final=True,
                             research_end=now + 60, submission_end=now + 1200)
    # cand_b has an in-flight MID in score_wait before closeout starts
    bridge_rb.enqueue("cand_b", "mid", ident_b)
    bridge_rb.tick()  # queued -> submit
    bridge_rb.tick()  # submit -> score_wait
    assert bridge_rb.submission_status()["items"][0]["phase"] == "score_wait"

    evals_rb = SimpleNamespace(rows=lambda: rows_rb, status=lambda cid: next(r for r in rows_rb if r["id"] == cid))
    subs_rb = Submissions(priv_rb, evals_rb, now + 60, now + 1200, bridge=bridge_rb)
    host_rb = SimpleNamespace(
        run=run_rb, private=priv_rb, direction=1, task_type="direct_zip", phase="sealed",
        evals=evals_rb, public_scores=bridge_rb.public_results, heartbeat=lambda: None,
    )
    seal_rb, closeout_rb = closeout_platform(
        host_rb, bridge_rb, subs_rb, t0_rb, "kaggle",
        final_slots=2, submission_end=now + 1200,
        allow_test_account_final=True,
        mid_readback_budget_sec=180.0, poll_interval=0.0,
        on_poll=subs_rb.tick,
        sleep=lambda _s: None,
    )
    # Bounded MID readback let cand_b's Public LB (33.888) land BEFORE freezing FINAL -> top-dev cand_b reused without duplicate upload!
    assert seal_rb["refs"] == ["cand_b", "cand_a"]
    assert seal_rb["reason"] == "best_delivery_checked_development"
    assert seal_rb["public_lb"]["public_lb_verified"]["score"] == pytest.approx(33.888)
    assert closeout_rb["final_action"] == "reused_existing_submission"
    assert len([op for op, _ in plat_rb.calls if op == "submit"]) == 1


def test_fix3_direct_zip_entry_sha256_seat_dedup_and_cross_kind_dedup(tmp_path):
    # 1. Direct-ZIP seat dedup keys by identity.entry_sha256 (companion README edit cannot take both seats)
    priv = tmp_path / "dedup_seats" / "priv"
    run_dir = tmp_path / "dedup_seats" / "run"
    (priv / "host").mkdir(parents=True)
    run_dir.mkdir(parents=True)
    _, _, ident1 = _make_promoted_zip(priv, "c1", {"invsqrt.kmb": b"same", "dqi.kmb": b"same"}, extra_files={"README.md": "v1"})
    _, _, ident2 = _make_promoted_zip(priv, "c2", {"invsqrt.kmb": b"same", "dqi.kmb": b"same"}, extra_files={"README.md": "v2"})
    _, _, ident3 = _make_promoted_zip(priv, "c3", {"invsqrt.kmb": b"diff", "dqi.kmb": b"diff"}, extra_files={"README.md": "v3"})
    assert ident1["sha256"] != ident2["sha256"]
    assert ident1["entry_sha256"] == ident2["entry_sha256"]
    rows = [
        {"id": "c1", "state": "scored", "dev_score": 33.9, "identity": ident1, "delivery": {"delivery_ready": True}},
        {"id": "c2", "state": "scored", "dev_score": 33.8, "identity": ident2, "delivery": {"delivery_ready": True}},
        {"id": "c3", "state": "scored", "dev_score": 33.7, "identity": ident3, "delivery": {"delivery_ready": True}},
    ]
    host = SimpleNamespace(run=run_dir, private=priv, direction=1, task_type="direct_zip",
                           evals=SimpleNamespace(rows=lambda: rows), public_scores=lambda: {})
    seal = select(host, {"id": "t0", "dev_score": 33.6, "identity": {"entry": "submission.zip", "sha256": "t0", "entry_sha256": "t0z"}}, "kaggle", top_k=2)
    assert seal["refs"] == ["c1", "c3"]
    assert len(seal["deduplicated_candidates"]) == 1
    assert seal["deduplicated_candidates"][0]["candidate_id"] == "c2"
    assert seal["deduplicated_candidates"][0]["artifact_sha256"] == ident1["entry_sha256"]

    # 2. Cross-kind dedup: MID in score_wait -> FINAL enqueue reuses existing ref/attempt with 0 duplicate uploads
    binding = fixture_direct_zip_binding(tmp_path / "cross_kind", account="aodiwang")
    run_ck = tmp_path / "cross_kind" / "run"
    _, _, ident_ck = _make_promoted_zip(run_ck, "cand1", {"invsqrt.kmb": b"samezip", "dqi.kmb": b"samezip"})
    platform = MockDirectZipPlatform(quota=5, disconnect=False)
    bridge = KaggleBridge(run_ck, binding, platform, allow_test_account_final=True)
    mid_q = bridge.enqueue("cand1", "mid", ident_ck)
    bridge.tick()  # queued -> submit
    bridge.tick()  # submit -> score_wait
    assert bridge.submission_status()["items"][0]["phase"] == "score_wait"

    write_object(run_ck / "host" / "FINAL_SELECTION_RECEIPT.json", {"refs": ["cand1"], "seats": {"cand1": ident_ck}})
    fin_q = bridge.enqueue("cand1", "final", ident_ck)
    assert fin_q["status"] == "reused_existing"
    assert fin_q["reused_existing"] is True
    assert fin_q["id"] == mid_q["id"]
    assert fin_q["ref"] == "ref-q-901"
    assert len(bridge.submission_status()["items"]) == 1
    assert len([op for op, _ in platform.calls if op == "submit"]) == 1

    # 3. Defense-in-depth in _submit(): even if a second final outbox file exists on disk while MID is score_wait, never double-upload
    dup_final_row = dict(read_object(bridge.jobs / f"{mid_q['id']}.json", "mid item"))
    dup_final_row.update(id="manualfinal1234567890abcdef1234", action="final", phase="submit", message="gen2-manualfinal")
    dup_final_row.pop("submit_attempted", None)
    dup_final_row.pop("ref", None)
    write_object(bridge.jobs / f"{dup_final_row['id']}.json", dup_final_row)
    bridge.tick()
    items_by_id = {item["id"]: item for item in bridge.submission_status()["items"]}
    assert items_by_id[dup_final_row["id"]]["reused_ref"] is True
    assert items_by_id[dup_final_row["id"]]["ref"] == "ref-q-901"
    assert len([op for op, _ in platform.calls if op == "submit"]) == 1


def test_fix4_followup_intent_before_outbox_ordering_and_round_cutoffs(tmp_path):
    # 1. Intent-before-outbox ordering catches an intent transitioning queued -> forwarded between reads
    calls = []

    class RacingSubmissions:
        def __init__(self):
            self.n = 0

        def status(self):
            self.n += 1
            calls.append(("intents", self.n))
            if self.n == 1:
                return {"jobs": [{"id": "j1", "action": "mid", "phase": "queued"}]}
            return {"jobs": [{"id": "j1", "action": "mid", "phase": "forwarded"}]}

    class RacingBridge:
        def submission_status(self):
            calls.append(("outbox", 1))
            return {"items": []}

    assert has_pending_platform_work(RacingSubmissions(), RacingBridge()) is True
    assert calls[0][0] == "intents"

    # Also test transition between first read (already empty) -> second read (new forwarded item appears in outbox)
    state = {"step": 0}

    class TransitionSubmissions:
        def status(self):
            state["step"] += 1
            if state["step"] == 1:
                return {"jobs": [{"id": "j2", "action": "final", "phase": "preparing"}]}
            return {"jobs": [{"id": "j2", "action": "final", "phase": "forwarded"}]}

    class TransitionBridge:
        def __init__(self):
            self.reads = 0

        def submission_status(self):
            self.reads += 1
            if self.reads == 1:
                return {"items": []}
            return {"items": [{"id": "d2", "action": "final", "phase": "queued"}]}

    assert has_pending_platform_work(TransitionSubmissions(), TransitionBridge()) is True

    # 2. Effective round cutoffs override distant contract deadline (2027-01-20)
    binding = fixture_direct_zip_binding(tmp_path / "cutoffs", account="aodiwang")
    run_cut = tmp_path / "cutoffs" / "run"
    _, _, ident = _make_promoted_zip(run_cut, "cand1", {"invsqrt.kmb": b"cut", "dqi.kmb": b"cut"})
    base_now = datetime.now(timezone.utc).timestamp()
    now = [base_now]
    platform = MockDirectZipPlatform(quota=5, disconnect=False)
    bridge = KaggleBridge(
        run_cut, binding, platform,
        clock=lambda: now[0],
        allow_test_account_final=True,
        research_end=base_now + 100.0,
        submission_end=base_now + 200.0,
    )
    # Past research_end -> mid rejected even though contract research_deadline is hours/months away
    now[0] = base_now + 120.0
    with pytest.raises(PermissionError, match="submission window closed"):
        bridge.enqueue("cand1", "mid", ident)
    # Still before submission_end -> final allowed to enqueue
    write_object(run_cut / "host" / "FINAL_SELECTION_RECEIPT.json", {"refs": ["cand1"], "seats": {"cand1": ident}})
    q = bridge.enqueue("cand1", "final", ident)
    bridge.tick()  # queued -> submit
    # Past effective submission_end -> _submit blocked with submission_deadline_elapsed
    now[0] = base_now + 250.0
    bridge.tick()
    item = bridge.submission_status()["items"][0]
    assert item["id"] == q["id"]
    assert item["blocked_reason"] == "submission_deadline_elapsed"
    assert len([op for op, _ in platform.calls if op == "submit"]) == 0


def test_fix5_realistic_zip_upload_timeout_and_pre_create_claim_release(tmp_path, monkeypatch):
    # 1. Timeout table on KaggleProcess
    proc = KaggleProcess(Path(sys.executable), tmp_path, tmp_path / "acct.json", outbox=tmp_path / "outbox")
    assert proc._timeout_for("submit", {"type": "direct_zip"}) == 300.0
    assert proc._timeout_for("submit", {"type": "direct_zip", "_submit_timeout_sec": 95.0}) == 95.0
    assert proc._timeout_for("submit", {"type": "csv"}) == 120.0
    assert proc._timeout_for("quota", {"type": "direct_zip"}) == 45.0
    assert proc._timeout_for("reconcile", {"type": "direct_zip"}) == 45.0
    assert proc._timeout_for("create_dataset", {}) == 900.0

    # 2. _sdk('submit', ...) detects definite SDK pre-create upload rejection
    fixture_host = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host")
    monkeypatch.syspath_prepend(str(fixture_host / "src"))
    fake_api = SimpleNamespace(
        CONFIG_NAME_USER="username",
        COMPETITION_SUBMIT_UPLOAD_FAILED_MESSAGE="Could not submit to competition",
        get_config_value=lambda _k: "aodiwang",
        competition_submit=lambda **_kw: SimpleNamespace(ref=None, message="Could not submit to competition"),
        competition_submissions=lambda *_a, **_kw: [],
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=fake_api))
    sdk_res = _sdk("submit", {
        "account": "aodiwang", "competition": "comp", "type": "direct_zip",
        "artifact_path": "/tmp/fake.zip", "message": "gen2-x",
    })
    assert sdk_res["status"] == "failed_pre_create"
    assert sdk_res["pre_create_failed"] is True

    # 3. KaggleBridge releases daily quota claim on failed_pre_create, but holds claim on ambiguous disconnect
    binding = fixture_direct_zip_binding(tmp_path / "precreate", account="aodiwang")
    run_pc = tmp_path / "precreate" / "run"
    _, _, ident1 = _make_promoted_zip(run_pc, "cand1", {"invsqrt.kmb": b"fail1", "dqi.kmb": b"fail1"})
    _, _, ident2 = _make_promoted_zip(run_pc, "cand2", {"invsqrt.kmb": b"ok2", "dqi.kmb": b"ok2"})

    class PreCreateThenOkPlatform(MockDirectZipPlatform):
        def __init__(self):
            super().__init__(quota=2, disconnect=False)
            self.fail_first_pre_create = True
            self.seen_timeouts = []

        def call(self, operation, row):
            if operation == "submit":
                self.calls.append((operation, row.get("id")))
                self.seen_timeouts.append(row.get("_submit_timeout_sec"))
                if self.fail_first_pre_create:
                    self.fail_first_pre_create = False
                    return {
                        "status": "failed_pre_create",
                        "pre_create_failed": True,
                        "reason": "kaggle_upload_failed_before_create",
                    }
                self.sent[row["message"]] = "ref-ok-2"
                return {"ref": "ref-ok-2"}
            return super().call(operation, row)

    plat_pc = PreCreateThenOkPlatform()
    bridge_pc = KaggleBridge(run_pc, binding, plat_pc)
    q1 = bridge_pc.enqueue("cand1", "mid", ident1)
    bridge_pc.tick()  # queued -> submit
    bridge_pc.tick()  # submit -> failed_pre_create (releases claim!)
    item1 = bridge_pc.submission_status("cand1")["items"][0]
    assert item1["phase"] == "failed"
    assert item1["failed_pre_create"] is True
    assert plat_pc.seen_timeouts[0] is not None and plat_pc.seen_timeouts[0] > 0

    # Daily claims file MUST be empty (claim cleanly released), allowing cand2 with quota=2 & reserve_final=1 to submit!
    day = datetime.now(timezone.utc).date().isoformat()
    claims_file = bridge_pc.account_state / binding.task.competition / "aodiwang" / f"{day}.json"
    assert read_object(claims_file, "claims") == {}

    bridge_pc.enqueue("cand2", "mid", ident2)
    bridge_pc.tick()  # queued -> submit
    bridge_pc.tick()  # submit -> score_wait (would have been blocked if q1 stranded its claim!)
    item2 = bridge_pc.submission_status("cand2")["items"][0]
    assert item2["phase"] == "score_wait"
    assert item2["ref"] == "ref-ok-2"

    # Ambiguous disconnect keeps claim held and reconciles cleanly without double upload
    binding_amb = fixture_direct_zip_binding(tmp_path / "ambig", account="aodiwang")
    run_amb = tmp_path / "ambig" / "run"
    _, _, ident_amb = _make_promoted_zip(run_amb, "cand_amb", {"invsqrt.kmb": b"amb", "dqi.kmb": b"amb"})
    plat_amb = MockDirectZipPlatform(quota=2, disconnect=True)
    bridge_amb = KaggleBridge(run_amb, binding_amb, plat_amb)
    q_amb = bridge_amb.enqueue("cand_amb", "mid", ident_amb)
    bridge_amb.tick()
    bridge_amb.tick()  # raises PlatformUnavailable after writing claim & submit_attempted
    claims_amb = bridge_amb.account_state / binding_amb.task.competition / "aodiwang" / f"{day}.json"
    assert q_amb["id"] in read_object(claims_amb, "claims")
    bridge_amb.tick()  # reconciles safely without double submit
    assert bridge_amb.submission_status("cand_amb")["items"][0]["phase"] == "score_wait"
    assert len([op for op, _ in plat_amb.calls if op == "submit"]) == 1


@pytest.mark.parametrize(
    "scorer_payload,scorer_rc,expected_state,expected_error,expect_salt",
    [
        # F1: breakdown.samples with dict salt & unapproved container/duplicate salts must never leak
        (
            {"valid": True, "dev_score": 0.8, "breakdown": {"samples": [{"salt": {"y_true": "SENTINEL_TRUTH", "oof": 0.72}, "score": 0.72}]}},
            0, "scored", None, None,
        ),
        (
            {"valid": True, "dev_score": 0.8, "samples": [{"salt": ["SENTINEL_TRUTH"], "valid": True, "score": 0.72}, {"salt": "row_SENTINEL_ROW", "valid": True, "score": 0.5}]},
            0, "scored", None, None,
        ),
        (
            {"valid": True, "dev_score": 0.8, "samples": [{"salt": "2", "valid": True, "score": 0.91}, {"salt": "2", "valid": True, "score": 0.12}]},
            0, "scored", None, None,
        ),
        # Valid authorized salt preserves aggregate breakdown while stripping sensitive track keys
        (
            {"valid": True, "dev_score": 33.6, "samples": [{"salt": "2", "valid": True, "score": 33.6, "invsqrt": {"status": "PASS", "score": 10.0, "y_true": "SENTINEL_TRUTH"}}]},
            0, "scored", None, "2",
        ),
        # F9: invalid dev_score / proxy_score / non-JSON from real --judge-job score subprocess -> score_schema_error
        ({"valid": True, "dev_score": "SENTINEL_SECRET"}, 0, "error", "score_schema_error", None),
        ({"valid": True, "dev_score": 0.8, "proxy_score": "SENTINEL_SECRET"}, 0, "error", "score_schema_error", None),
        ("not-json SENTINEL_SECRET", 0, "error", "score_schema_error", None),
        # Runtime candidate rejection & non-zero scorer exit (including rc=65) stay score_failed
        ({"valid": False, "dev_score": None, "reason": "SENTINEL_PRIVATE"}, 0, "error", "score_failed", None),
        ({"valid": False, "reason": "SENTINEL_PRIVATE"}, 65, "error", "score_failed", None),
    ],
)
def test_direct_zip_real_judge_subprocess_f1_isolation_and_f9_schema_classification(
    tmp_path, scorer_payload, scorer_rc, expected_state, expected_error, expect_salt
):
    import os
    import time

    binding = fixture_direct_zip_binding(tmp_path)
    scorer_path = binding.root / binding.task.scorer_entrypoint
    scorer_path.write_text(
        "import argparse, json, sys\n"
        "from pathlib import Path\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--candidate', type=Path, required=True)\n"
        "ap.add_argument('--output', type=Path, required=True)\n"
        "args = ap.parse_args()\n"
        "sys.stderr.write('SENTINEL_LOG /private/truth.csv\\n')\n"
        f"raw = {scorer_payload!r}\n"
        "args.output.write_text(raw if isinstance(raw, str) else json.dumps(raw), encoding='utf-8')\n"
        f"raise SystemExit({scorer_rc})\n",
        encoding="utf-8",
    )
    lock_path = binding.root / "VALIDATION_LOCK.json"
    lock_doc = read_object(lock_path, "lock")
    lock_doc["sha256"][binding.task.scorer_entrypoint] = digest(scorer_path)
    write_object(lock_path, lock_doc)
    os.chmod(binding.root, 0o700)

    run_dir = tmp_path / "run"
    work_dir = run_dir / "work"
    priv_dir = tmp_path / "run_priv"
    work_dir.mkdir(parents=True)
    priv_dir.mkdir(parents=True)
    os.chmod(priv_dir, 0o700)
    (priv_dir / "host").mkdir(mode=0o700)
    make_zip(work_dir / "cand.zip", {"invsqrt.kmb": b"1234", "dqi.kmb": b"5678"})
    write_object(priv_dir / "JUDGE.json", {"task": "kaggle", "kaggle": asdict(binding.task), "platform": {}})

    gen2_run_py = REPO / "scripts" / "gen2_run.py"
    stages = [
        (
            "score",
            20,
            lambda row, _: [sys.executable, "-B", str(gen2_run_py), "--judge-job", str(priv_dir), row["id"], "score"],
        )
    ]
    queue = EvalQueue(
        priv_dir / "host",
        work_dir,
        ("quantum_metric", "3salts", 2),
        time.time() + 120,
        stages,
        concurrency=1,
        telemetry_config={
            "expose_val_residuals": False,
            "allowed_metrics": task_allowed_telemetry_metrics(binding.task),
            "allowed_salts": task_allowed_telemetry_salts(binding),
        },
    )
    try:
        cid = queue.submit({"artifact": "cand.zip", "entry": "cand.zip"})["eval_id"]
        deadline = time.time() + 20
        row = queue.status(cid)
        while row["state"] in ("queued", "running") and time.time() < deadline:
            time.sleep(0.05)
            row = queue.status(cid)
        submit_stub = Submissions(priv_dir, queue, time.time() + 60, time.time() + 120, fixture=True)
        host = Host(run_dir, priv_dir, queue, submit_stub, None, time.time() + 120, 1, live=False)
        public = host.dispatch("eval.status", {"id": cid})
        assert public["state"] == expected_state
        assert public.get("error") == expected_error
        if expected_state == "error":
            assert public.get("dev_score") is None
            assert public.get("proxy_score") is None
        dumped = json.dumps(public)
        for sentinel in ("SENTINEL_TRUTH", "SENTINEL_ROW", "SENTINEL_SECRET", "SENTINEL_PRIVATE", "SENTINEL_LOG", "/private/truth.csv"):
            assert sentinel not in dumped
        breakdown = (public.get("telemetry") or {}).get("breakdown")
        if expect_salt is None:
            assert breakdown is None
        else:
            assert breakdown["samples"][0]["salt"] == expect_salt
            assert breakdown["samples"][0]["tracks"]["invsqrt"]["score"] == pytest.approx(10.0)
    finally:
        queue.close()



