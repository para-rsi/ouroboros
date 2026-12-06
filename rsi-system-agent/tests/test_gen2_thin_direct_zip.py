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
from integrations.gen2_ops._host import write_object
from integrations.gen2_ops.kaggle_account import _sdk, _submissions
from integrations.gen2_ops.kaggle_bridge import KaggleBridge, PlatformUnavailable
from integrations.gen2_ops.kaggle_task import DirectZipSchema, KaggleTask
from integrations.gen2_thin.eval_queue import build_eval_telemetry
from integrations.gen2_thin.platform import check_deployment_parity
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

    monkeypatch.setattr(gen2_run, "gpu16_only", lambda: None)
    monkeypatch.setattr(gen2_run, "private_directory", lambda p: Path(p))
    monkeypatch.setattr("integrations.gen2_ops.kaggle_task.LOCAL", tmp_path / "nvme")

    gen2_run.judge_job(private, cid, "score")
    scored = json.loads(capsys.readouterr().out)
    assert scored["dev_score"] == pytest.approx(33.508)
    assert scored["sample_count"] == 1
    assert scored["breakdown"]["samples"][0]["tracks"]["dqi"]["phase_errors"] == 0
    telemetry = build_eval_telemetry(scored, eval_wall_sec=1.2)
    assert telemetry["breakdown"]["samples"][0]["salt"] == "2"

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
    with pytest.raises(ValueError, match="missing required members"):
        gen2_run.judge_job(private, bad_cid, "delivery")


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

    monkeypatch.setattr(gen2_run, "private_file", lambda p: Path(p))
    monkeypatch.setattr(gen2_run, "private_directory", lambda p: Path(p))
    monkeypatch.setattr(gen2_run, "local_private", lambda p: Path(p))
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

