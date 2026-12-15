"""Regression tests for live public asset admission, delivery and Type C routing."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from integrations.gen2_ops.asset_leakage import scan
from integrations.gen2_ops.kaggle_account import KaggleProcess, _stage, _stage_asset_settings
from integrations.gen2_ops.kaggle_bridge import PlatformRejected
from integrations.gen2_ops.public_asset import PublicAssetVerifier, automatic_rules
from integrations.gen2_thin import assets as assets_module
from integrations.gen2_thin._host import write_object
from integrations.gen2_thin.assets import AssetDeferred, AssetDelivery, Assets, GIB
from integrations.gen2_thin.cli import call
from integrations.gen2_thin.gpu_runner import GpuJobRunner
from integrations.gen2_thin.model_relay import serve
from integrations.gen2_thin.service import Host, HostSocket


VERSION = "a" * 40
MODEL = f"https://huggingface.co/publisher/release/tree/{VERSION}"
DATASET = f"https://huggingface.co/datasets/publisher/release/tree/{VERSION}"


class Round:
    def __init__(self, root, *, policy=None, **verifier_options):
        self.root = root
        self.public = root / "public-storage"
        self.public.mkdir()
        self.public.chmod(0o755)
        self.run = root / "run"
        self.run.mkdir()
        self.authority = root / "authority"
        self.authority.mkdir()
        self.catalog = root / "catalog.json"
        self.metadata, self.models, self.datasets = {}, [], []
        self.policy = policy or {"automatic": {"enabled": True, "classes": {"model": {}, "dataset": {}}}}
        self.deadline = time.time() + 60
        self.rules = automatic_rules(self.policy)
        self.kaggle = Mock()
        self.fetch = Mock()
        self.fetch.get.side_effect = lambda _url, **_opts: {"body": json.dumps(self.metadata), "truncated": False}
        self.verifier = PublicAssetVerifier(
            self.policy, self.rules, competition="demo", mounts={}, roots=(self.public,),
            kaggle=self.kaggle, fetch=self.fetch, **verifier_options,
        )
        self.delivery = AssetDelivery(self.run, self.authority, self.rules, self.deadline)
        self.assets = Assets(self.authority, "gpu52", self.policy, self.catalog, delivery=self.delivery,
                             verifier=self.verifier)

    def add(self, asset_id="model", *, kind="model", files=None, license_name="Apache-2.0"):
        source = self.public / asset_id
        source.mkdir()
        source.chmod(0o755)
        files = files or {"weights.bin": b"test-weights", "NOTICE.txt": b"test attribution"}
        siblings = []
        for name, body in files.items():
            path = source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            for directory in path.parents:
                if directory == source:
                    break
                directory.chmod(0o755)
            path.write_bytes(body)
            siblings.append(dict(rfilename=name, size=len(body), lfs={"sha256": sha256(body).hexdigest()}))
        (self.models if kind == "model" else self.datasets).append(
            dict(id=asset_id, name=asset_id, kind=kind, complete=True, host_paths={"gpu16": str(source)})
        )
        write_object(self.catalog, dict(models=self.models, datasets=self.datasets))
        self.metadata.update(id="publisher/release", sha=VERSION, private=False, gated=False,
                             cardData={"license": license_name}, siblings=siblings,
                             lastModified="2026-07-20T16:42:08Z")
        return source

    def request(self, asset_id="model", *, source=MODEL, **kwargs):
        return self.assets.request(asset_id, source=source, **kwargs)


@pytest.mark.parametrize(("license_id", "route"), [
    ("Apache-2.0", "companion"), ("MIT", "companion"), ("llama3.2", "local_only"),
])
def test_blacklist_admits_identified_public_releases(tmp_path, license_id, route):
    round_ = Round(tmp_path)
    round_.add(license_name=license_id)
    reply = round_.request()
    assert reply["state"] == "ready"
    assert reply["license"] == license_id and reply["version"] == VERSION and reply["kaggle_route"] == route
    assert (round_.delivery.visible / Path(reply["path"]).name / "NOTICE.txt").read_bytes() == b"test attribution"
    assert round_.assets.mounts() == {}


@pytest.mark.parametrize(("license_id", "denied"), [
    ("CC-BY-NC-4.0", []), ("CC BY-ND 4.0", []), ("non-commercial", []),
    ("no-derivatives", []), ("Apache 2.0", ["apache-2.0"]),
    ("Apache-2.0", ["Apache License, Version 2.0"]),
    ("Apache-2.0", ["Apache License 2.0"]),
    ("MIT", ["MIT License"]),
    ("BSD-2-Clause", ["BSD 2-Clause License"]),
    ("BSD-3-Clause", ["BSD 3-Clause License"]),
    ("ISC", ["ISC License"]),
])
def test_policy_denies_restricted_license(tmp_path, license_id, denied):
    round_ = Round(tmp_path, policy={"denied_licenses": denied,
                                   "automatic": {"enabled": True, "classes": {"model": {}}}})
    round_.add(license_name=license_id)
    with pytest.raises(PermissionError, match="asset_license_denied"):
        round_.request()
    assert not list(round_.delivery.visible.iterdir())


@pytest.mark.parametrize(("updates", "error", "message"), [
    ({"private": True}, PermissionError, "asset_private"),
    ({"gated": True}, PermissionError, "asset_private"),
    ({"gated": "manual"}, AssetDeferred, "asset_custom_gate"),
    ({"cardData": {}}, AssetDeferred, "asset_license_missing"),
    ({"tags": ["license:mit"]}, AssetDeferred, "asset_license_conflict"),
    ({"sha": "b" * 40}, PermissionError, "asset_version_mismatch"),
])
def test_reject_or_defer_upstream_evidence(tmp_path, updates, error, message):
    round_ = Round(tmp_path)
    round_.add()
    round_.metadata.update(updates)
    with pytest.raises(error, match=message):
        round_.request()
    assert not round_.delivery.ready_assets()


def test_explicit_denial_and_nonpublic_paths_precede_network(tmp_path):
    round_ = Round(tmp_path, policy={"denied": ["denied"], "automatic": {"enabled": True, "classes": {"model": {}}}})
    round_.add("denied")
    hole = round_.add("restricted")
    hole.chmod(0o700)
    with pytest.raises(PermissionError, match="explicitly denied"):
        round_.request("denied")
    with pytest.raises(PermissionError, match="private directory"):
        round_.request("restricted")
    round_.fetch.get.assert_not_called()


def test_license_terms_and_redirect_refusal_do_not_publish(tmp_path):
    round_ = Round(tmp_path)
    round_.add(files={"weights.bin": b"public upstream bytes", "LICENSE": b"Commercial use is prohibited."})
    with pytest.raises(PermissionError, match="release terms"):
        round_.request()
    round_.fetch.get.side_effect = PermissionError("redirect resolved to a private IP")
    with pytest.raises(PermissionError, match="private IP"):
        round_.request()
    assert not round_.delivery.ready_assets()


def test_nominal_defaults_and_round_disk_and_single_caps(tmp_path, monkeypatch):
    round_ = Round(tmp_path)
    assert round_.rules["classes"]["model"]["max_asset_bytes"] == 64 * GIB
    assert round_.rules["max_round_bytes"] == 192 * GIB
    assert round_.rules["max_companion_bytes"] == GIB
    round_.add("first", files={"weights.bin": b"x" * 20})
    round_.add("second", files={"weights.bin": b"x" * 20})
    plan = round_.verifier.plan
    for sizes, reason in [(65 * GIB, "single asset"), (20, "shared disk")]:
        def oversized(*args, **kwargs):
            verified = plan(*args, **kwargs)
            verified["files"]["weights.bin"]["size"] = sizes
            return verified

        monkeypatch.setattr(round_.verifier, "plan", oversized)
        with monkeypatch.context() as context:
            context.setattr(assets_module.shutil, "disk_usage", lambda _: SimpleNamespace(free=19))
            with pytest.raises(PermissionError, match=reason):
                round_.request("first")
    monkeypatch.setattr(round_.verifier, "plan", plan)
    round_.rules["max_round_bytes"] = 39
    round_.rules["max_companion_bytes"] = 19
    assert round_.request("first")["kaggle_route"] == "local_only"
    with pytest.raises(PermissionError, match="round total"):
        round_.request("second")
    assert [row["asset_id"] for row in round_.delivery.ready_assets()] == ["first"]


def test_parallel_reservation_atomic_visibility_and_retry(tmp_path, monkeypatch):
    round_ = Round(tmp_path, policy={"automatic": {"enabled": True, "max_round_bytes": 22,
                                                  "classes": {"model": {}}}})
    for aid in ("first", "second"):
        round_.add(aid, files={"weights.bin": b"expected-test-bytes"})
    before_publish, resume = Event(), Event()
    original = round_.verifier.check

    def wait_inside_staging(*args, **kwargs):
        before_publish.set()
        assert resume.wait(timeout=10)
        return original(*args, **kwargs)

    monkeypatch.setattr(round_.verifier, "check", wait_inside_staging)
    with ThreadPoolExecutor(1) as pool:
        result = pool.submit(round_.request, "first")
        try:
            assert before_publish.wait(timeout=10)
            assert not list(round_.delivery.visible.iterdir())
            with pytest.raises(AssetDeferred, match="pending"):
                round_.request("first")
            with pytest.raises(PermissionError, match="round total"):
                round_.request("second")
        finally:
            resume.set()
        ready = result.result(timeout=10)
    round_.catalog.unlink()
    assert round_.request("first") == ready
    assert list(round_.delivery.root.iterdir()) == [round_.delivery.visible]


def test_failed_digest_or_missing_shard_can_be_retried_without_partial_delivery(tmp_path):
    round_ = Round(tmp_path)
    path = round_.add(files={"weights.bin": b"same-size", "NOTICE": b"keep me"})
    weights = path / "weights.bin"
    weights.write_bytes(b"BAD!-size")
    with pytest.raises(PermissionError, match="content differs"):
        round_.request()
    assert list(round_.delivery.root.iterdir()) == [round_.delivery.visible]
    assert list(round_.delivery.receipts.iterdir()) == []
    weights.unlink()
    with pytest.raises(PermissionError, match="shard is missing"):
        round_.request()
    weights.write_bytes(b"same-size")
    assert round_.request()["state"] == "ready"


def test_index_and_numbered_shards_are_complete(tmp_path):
    round_ = Round(tmp_path)
    round_.add("numbered", files={"model-00001-of-00002.safetensors": b"part one"})
    with pytest.raises(PermissionError, match="numbered weight shards"):
        round_.request("numbered")
    round_.add("indexed", files={"pytorch_model.bin.index.json": b'{"weight_map":{"w":"missing.bin"}}'})
    with pytest.raises(PermissionError, match="index references missing shards"):
        round_.request("indexed")


@pytest.mark.parametrize("body", [b"id,text\nother,hidden text\n", b"id,text\nblind-id,other\n"])
def test_blind_exact_overlap_blocks_text_and_id(tmp_path, body):
    round_ = Round(tmp_path)
    blind = round_.public / "blind"
    blind.mkdir()
    blind.chmod(0o755)
    (blind / "inputs.csv").write_text("id,text\nblind-id,hidden text\n")
    round_.verifier.mounts["/inputs/only-blind"] = blind
    round_.rules["classes"]["dataset"]["blind"] = dict(
        mount="only-blind", file="inputs.csv", id_column="id", text_column="text"
    )
    round_.add("dataset", kind="dataset", files={"examples.csv": body})
    with pytest.raises(PermissionError, match="asset_target_leakage"):
        round_.request("dataset", source=DATASET)
    path = round_.add("disjoint", kind="dataset", files={"examples.csv": b"id,text\nother,hidden text extension\n"})
    assert round_.request("disjoint", source=DATASET)["state"] == "ready"
    assert path.is_dir()


def test_blind_text_as_json_key_is_detected(tmp_path):
    blind = tmp_path / "blind.csv"
    blind.write_text("id,text\nblind-id,hidden text\n")
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps({"hidden text": "label"}))
    task = dict(blind=str(blind), text="text", id="id", files=[str(dataset)])
    assert scan(task) == 3


def test_blind_check_fails_closed_for_unsupported_or_private_inputs(tmp_path):
    round_ = Round(tmp_path)
    blind = round_.public / "blind"
    blind.mkdir()
    blind.chmod(0o755)
    sealed = blind / "sealed"
    sealed.mkdir(mode=0o700)
    protected = sealed / "target.csv"
    protected.write_text("id,text\nsealed-id,value\n")
    (blind / "same-name.csv").symlink_to(protected)
    round_.verifier.mounts["/inputs/only-blind"] = blind
    rule = dict(mount="only-blind", file="same-name.csv", id_column="id", text_column="text")
    round_.rules["classes"]["dataset"]["blind"] = rule
    round_.add("ds", kind="dataset", files={"archive.zip": b"fixture"})
    with pytest.raises(PermissionError, match="forbidden"):
        round_.request("ds", source=DATASET)
    (blind / "inputs.csv").write_text("id,text\nblind-id,hidden text\n")
    rule["file"] = "inputs.csv"
    with pytest.raises(AssetDeferred, match="format or blind input"):
        round_.request("ds", source=DATASET)
    assert not round_.delivery.ready_assets()


def test_parquet_blind_multiline_text_is_compared_exactly(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    round_ = Round(tmp_path)
    blind = round_.public / "blind"
    blind.mkdir()
    blind.chmod(0o755)
    pq.write_table(pa.table({"id": ["blind-id"], "text": ["first line\nsecond line"]}), blind / "input.parquet")
    round_.verifier.mounts["/inputs/only-blind"] = blind
    round_.rules["classes"]["dataset"]["blind"] = dict(
        mount="only-blind", file="input.parquet", id_column="id", text_column="text"
    )
    round_.add("dataset", kind="dataset", files={"examples.csv": b'id,text\nother,"first line\nsecond line"\n'})
    with pytest.raises(PermissionError, match="asset_target_leakage"):
        round_.request("dataset", source=DATASET)


def test_trusted_intake_binds_public_file_manifest(tmp_path, monkeypatch):
    intake = tmp_path / "reviewed-intake.json"
    round_ = Round(tmp_path, policy={"automatic": {"enabled": True, "intake_manifest": str(intake),
                                                  "classes": {"model": {}}}})
    src = round_.add(files={"weights.bin": b"trusted"})
    monkeypatch.setattr("integrations.gen2_ops.public_asset.private_file", Path)
    write_object(intake, {"assets": {"model": {"path": str(src), "version": "1", "public": True,
        "source": "https://www.kaggle.com/models/publisher/release/Transformers/fp16/1", "license": "MIT",
        "files": {"weights.bin": {"size": 7, "digest": sha256(b"trusted").hexdigest()}}}}})
    assert round_.request(source=None)["state"] == "ready"
    round_.fetch.get.assert_not_called()


@pytest.mark.parametrize(("live", "enabled"), [(False, True), (True, False)])
def test_asset_rpc_rule0_no_lookup_or_network(tmp_path, live, enabled):
    work = tmp_path / "run"
    private = tmp_path / "authority"
    work.mkdir()
    private.mkdir()
    assets = Assets(private, "gpu16", {}, tmp_path / "does-not-exist.json", enabled=enabled)
    host = Host(work, private, None, None, assets, time.time() + 30, 1, live=live)
    socket = tmp_path / "host.sock"
    with serve(HostSocket(socket, host)):
        for operation in ("asset.search", "asset.request"):
            reply = call(operation, {"asset_id": "model", "source": MODEL}, socket, raise_on_error=False)
            assert reply["http_status"] == 403
    assert assets.visible is None and not (work / "_asset_delivery").exists()


def test_gpu_runner_mounts_one_readonly_shared_root_and_requires_worker_access(tmp_path):
    round_ = Round(tmp_path)
    round_.add()
    runner = GpuJobRunner(round_.run, round_.authority, enabled=False, assets=round_.assets)
    docker = Mock(image_profile="vllm", ssh=("ssh", "gpu52"), image="probe")
    docker.read.return_value = subprocess.CompletedProcess([], 0, stdout="")
    docker.ensure_scratch_tmp.return_value = (tmp_path / "scratch-tmp", tmp_path / "var-tmp")
    docker.worker_user.return_value = (1001, 1001)
    docker.supports_bind_recursive.return_value = True
    scratch = tmp_path / "scratch"
    runner._create_ephemeral_container(docker, host="gpu52", container_name="fixture",
                                       command=["true"], scratch=scratch, card=None, timeout_sec=10)
    flags = docker.call.call_args.args
    asset_mount = next(flag for flag in flags if "target=/assets," in flag)
    assert str(round_.delivery.visible) in asset_mount
    assert "readonly,bind-propagation=rprivate" in asset_mount and "--user=1001:1001" in flags
    docker.read.return_value = subprocess.CompletedProcess([], 1)
    with pytest.raises(ValueError, match="slot is unreadable"):
        runner._resolve_target_assets(docker, "gpu52")


@pytest.mark.parametrize(("first_ref", "expected_route"), [
    ("publisher/release/Transformers/variant/2", "round_native"),
    ("publisher/release/Transformers/variant/1", "round_native"),
    (None, "frozen_native"),
])
def test_native_retry_upgrades_ready_local_asset_without_copy(tmp_path, monkeypatch, first_ref, expected_route):
    ref = "publisher/release/Transformers/variant/2"
    visibility = Mock(return_value=True)
    frozen = {"model_sources": [ref]} if expected_route == "frozen_native" else {}
    round_ = Round(tmp_path, visibility=visibility, account="test-acct", approved_sources=frozen)
    weights = b"verified local bytes"
    round_.add(files={"weights.bin": weights})
    round_.rules["max_companion_bytes"] = 1
    round_.kaggle.asset_version.side_effect = OSError("transient metadata outage")
    first = round_.request(kaggle_ref=first_ref)
    assert first["state"] == "ready" and first["kaggle_route"] == "local_only"
    slot = round_.delivery.visible / Path(first["path"]).name
    inode = (slot / "weights.bin").stat().st_ino
    round_.catalog.unlink()
    copy = Mock(side_effect=AssertionError("the published asset must not be recopied"))
    monkeypatch.setattr(assets_module, "_copy_verified", copy)

    with pytest.raises(PermissionError, match="asset_version_mismatch"):
        round_.request(source=MODEL.replace(VERSION, "b" * 40), kaggle_ref=ref)
    assert round_.request(kaggle_ref=ref) == first
    assert round_.kaggle.asset_version.call_args.args == (ref,)

    round_.kaggle.asset_version.side_effect = None
    round_.kaggle.asset_version.return_value = dict(
        ref=ref, license="Apache 2.0", license_version=2,
        files=[dict(name="weights.bin", size=len(weights), sha256=sha256(weights).hexdigest())],
    )
    upgraded = round_.request(kaggle_ref=ref)
    assert upgraded["kaggle_route"] == expected_route and upgraded["kaggle_ref"] == ref
    assert "kaggle_reason" not in upgraded
    assert round_.request() == upgraded
    assert round_.delivery.ready("model")["requested_kaggle_ref"] == ref
    assert (slot / "weights.bin").stat().st_ino == inode
    round_.fetch.get.assert_called_once()
    visibility.assert_called_once()
    copy.assert_not_called()


def test_type_c_native_companion_and_local_only_round_routes(tmp_path, monkeypatch):
    host_src = Path(__file__).resolve().parents[2] / "rsi-research-host" / "src"
    if host_src.is_dir():
        monkeypatch.syspath_prepend(str(host_src))
    pytest.importorskip("rsi_ml.mid_delivery")
    native = "publisher/release/Transformers/variant/2"
    frozen = "publisher/baseline/Transformers/variant/1"
    visible = Mock(return_value=True)
    round_ = Round(tmp_path, visibility=visible, account="test-acct")
    round_.add("native", files={"weights.bin": b"native"})
    round_.kaggle.asset_version.return_value = {
        "ref": native, "license": "Apache 2.0", "license_version": 2,
        "files": [{"name": "weights.bin", "size": 6, "sha256": sha256(b"native").hexdigest()}],
    }
    assert round_.request("native", kaggle_ref=native)["kaggle_route"] == "round_native"
    visible.assert_called_once()
    round_.verifier.approved_sources["model_sources"] = [native]
    round_.add("also-frozen", files={"weights.bin": b"native"})
    assert round_.request("also-frozen", kaggle_ref=native)["kaggle_route"] == "frozen_native"
    round_.add("companion", files={"weights.bin": b"small", "NOTICE.txt": b"Credit publisher"})
    small = round_.request("companion")
    round_.add("local", files={"raw.bin": b"do not upload"}, license_name="llama3.2")
    assert round_.request("local")["kaggle_route"] == "local_only"

    root = tmp_path / "frozen-validation"
    root.mkdir()
    (root / "smoke.py").write_text("pass\n")
    (root / "sample.csv").write_text("id,label\n0,1\n")
    original_approvals = {"model_sources": [frozen]}
    task = SimpleNamespace(type_c=dict(smoke_entrypoint="smoke.py", smoke_sample="sample.csv",
                                       approved_sources=original_approvals))
    lock = SimpleNamespace(files=[("smoke.py", "hash"), ("sample.csv", "hash")], verify=Mock())
    binding = SimpleNamespace(task=task, root=root, t0=root / "t0", lock=lock, schema=SimpleNamespace(check=Mock()))
    process = KaggleProcess(sys.executable, tmp_path, tmp_path / "accounts.json", outbox=tmp_path / "outbox",
                            asset_delivery=round_.delivery)

    def stage_locally(operation, payload, authenticated):
        assert operation == "stage" and authenticated is False
        result = _stage(json.loads(json.dumps(payload)))
        if result.get("rejection"):
            raise PlatformRejected(result["rejection"], public_detail=result["public_detail"])
        return result

    monkeypatch.setattr(process, "_invoke", stage_locally)
    def smoke(config):
        (config.workspace / "submission.csv").write_text("id,label\n0,1\n")
        return SimpleNamespace(run=lambda *_args, **_kw: subprocess.CompletedProcess(
            [], 0, stdout=b'RSI_COMPANION_SMOKE {"readable_files": 2}\n'
        ))

    monkeypatch.setattr("integrations.gen2_ops.kaggle_account.Sandbox", smoke)
    source = tmp_path / "candidate"
    source.mkdir()
    code = source / "infer.py"
    code.write_text("print('inference')\n")
    meta = dict(id="test-acct/kernel", is_private=True, enable_gpu=False, enable_internet=False,
                code_file="infer.py", language="python", kernel_type="script",
                rsi_asset_ids=["native", "companion"], model_sources=[frozen, native])
    row = dict(id="e-1", artifact_path=str(source), artifact_sha="a" * 64, account="test-acct",
               filename="submission.csv", competition="demo")
    (source / "kernel-metadata.json").write_text(json.dumps(meta))
    result = process.stage(row, binding)
    assert result["sources"]["model_sources"] == [frozen, native]
    assert original_approvals == {"model_sources": [frozen]}
    assert (Path(result["dataset_dir"]) / Path(small["path"]).name / "NOTICE.txt").read_text() == "Credit publisher"
    lock.verify.assert_called_once()

    def rejects(expected, **updates):
        (source / "kernel-metadata.json").write_text(json.dumps({**meta, **updates}))
        with pytest.raises(PlatformRejected) as reject:
            process.stage(row, binding)
        assert reject.value.public_detail.startswith(expected)

    rejects("type_c_unapproved_source", rsi_asset_ids=[], model_sources=[native])
    rejects("type_c_asset_not_ready", rsi_asset_ids=["never-requested"])
    rejects("type_c_asset_original_forbidden", rsi_asset_ids=["local"])
    rejects("type_c_asset_route_mismatch", model_sources=[frozen])
    (source / "renamed.bin").write_bytes(b"do not upload")
    rejects("type_c_asset_original_forbidden", rsi_asset_ids=[], model_sources=[frozen])
    (source / "renamed.bin").unlink()
    round_.delivery.rules["max_companion_bytes"] = 20
    rejects("type_c_companion_quota_exceeded")
    assert not (process.outbox / row["id"]).exists()
    code.write_text("print('/assets/slot/weights.bin')\n")
    rejects("type_c_local_asset_path")


def test_versioned_dataset_native_route_is_bound_to_selected_test_account(tmp_path):
    visibility = Mock(return_value=True)
    round_ = Round(tmp_path, visibility=visibility, account="test-acct")
    blind = round_.public / "blind"
    blind.mkdir()
    blind.chmod(0o755)
    (blind / "input.csv").write_text("id,text\nblind-id,blind text\n")
    round_.verifier.mounts["/inputs/only-blind"] = blind
    round_.rules["classes"]["dataset"]["blind"] = dict(
        mount="only-blind", file="input.csv", id_column="id", text_column="text"
    )
    data = b"id,text\npublic-id,research data\n"
    round_.add("dataset", kind="dataset", files={"data.csv": data}, license_name="CC0-1.0")
    ref = "publisher/dataset/2"
    round_.kaggle.asset_version.return_value = {
        "ref": ref, "license": "CC0: Public Domain", "license_version": 2,
        "files": [{"name": "data.csv", "totalBytes": len(data), "sha256": sha256(data).hexdigest()}],
    }
    round_.rules["max_companion_bytes"] = 1
    assert round_.request("dataset", source=DATASET, kaggle_ref=ref)["kaggle_route"] == "round_native"
    assert visibility.call_args.args[:3] == ("test-acct", "dataset_sources", ref)
    source = tmp_path / "candidate"
    source.mkdir()
    write_object(source / "kernel-metadata.json", dict(rsi_asset_ids=["dataset"], dataset_sources=[ref]))
    stage = _stage_asset_settings(source, "test-acct", {}, round_.delivery)
    assert stage["round_asset_sources"] == {"dataset_sources": [ref]} and not stage["verified_originals"]
    with pytest.raises(PlatformRejected) as denied:
        _stage_asset_settings(source, "another-account", {}, round_.delivery)
    assert denied.value.public_detail == "type_c_asset_route_mismatch"


def _remote_round(root, *, kind="model", files=None, automatic=None, license_name="Apache-2.0"):
    from io import BytesIO
    from urllib.parse import unquote

    files = files or {"weights.bin": b"test-weights", "NOTICE.txt": b"test attribution"}
    classes = {kind: {"published_before": "2026-10-14T13:15:00Z"}}
    policy = {"automatic": {"enabled": True, "classes": classes, "remote_cache_dir": str(root / "cache"),
                            **(automatic or {})}}
    round_ = Round(root, policy=policy)
    if kind == "dataset":
        (round_.public / "blind.csv").write_text("id,text\nblind-id,hidden text\n")
        round_.verifier.mounts = {"/inputs/blind": round_.public}
        round_.rules["classes"][kind]["blind"] = {
            "mount": "blind", "file": "blind.csv", "text_column": "text", "id_column": "id",
        }
    round_.add("elsewhere", kind=kind, files=files, license_name=license_name)
    (round_.models or round_.datasets)[0]["host_paths"] = {"gpu52": "/elsewhere"}
    write_object(round_.catalog, dict(models=round_.models, datasets=round_.datasets))

    def download(url, consume, **_):
        prefix = "/datasets" if kind == "dataset" else ""
        base = f"https://huggingface.co{prefix}/publisher/release/resolve/{VERSION}/"
        assert url.startswith(base)
        return consume(BytesIO(files[unquote(url.removeprefix(base))]))

    round_.fetch.download.side_effect = download
    return round_


@pytest.fixture
def host_umask():
    previous = os.umask(0o077)
    try:
        yield
    finally:
        os.umask(previous)


def test_remote_uncached_hf_asset_publishes_readonly_and_reuses_validated_cache(tmp_path, host_umask):
    from hashlib import sha1

    body = b"public weights"
    round_ = _remote_round(tmp_path, files={"sub/weights.bin": body, "NOTICE.txt": b"MIT"})
    # Small non-LFS files carry Git's blob ID. Their SHA-256 is recorded after verification.
    item = round_.metadata["siblings"][1]
    item.pop("lfs")
    item["blobId"] = sha1(b"blob 3\0MIT", usedforsecurity=False).hexdigest()
    result = round_.request("custom")
    assert result["state"] == "ready" and result["path"].startswith("/assets/")
    slot = round_.delivery.visible / Path(result["path"]).name
    cache = tmp_path / "cache/model" / f"publisher+release@{VERSION[:12]}"
    verified = json.loads((cache / ".verified_manifest.json").read_text())
    assert verified["sha256"] == {"sub/weights.bin": sha256(body).hexdigest(),
                                  "NOTICE.txt": sha256(b"MIT").hexdigest()}
    assert (slot / "sub/weights.bin").read_bytes() == body
    assert (slot / "sub/weights.bin").stat().st_mode & 0o777 == 0o444
    assert (slot / "sub").stat().st_mode & 0o777 == 0o555
    assert slot.stat().st_mode & 0o777 == 0o555
    assert round_.fetch.download.call_count == 2
    assert round_.request("elsewhere")["state"] == "ready"
    assert round_.fetch.download.call_count == 2

    # A damaged cached file is never delivered and the next request fetches a verified replacement.
    target = cache / "sub/weights.bin"
    target.chmod(0o644)
    target.write_bytes(b"x" * len(body))
    assert round_.request("third-id")["state"] == "ready"
    assert round_.fetch.download.call_count == 4
    assert target.read_bytes() == body


@pytest.mark.parametrize("mode", ["single_limit", "round_limit", "nc", "late", "private", "gated", "disabled", "unfixed"])
def test_remote_metadata_preflight_denials_download_zero_bytes(tmp_path, mode):
    auto = ({"max_asset_bytes": 1} if mode == "single_limit" else
            {"max_round_bytes": 1} if mode == "round_limit" else
            {"allow_remote_fetch": False} if mode == "disabled" else {})
    round_ = _remote_round(tmp_path, automatic=auto, license_name="cc-by-nc-4.0" if mode == "nc" else "MIT")
    if mode == "private":
        round_.metadata["private"] = True
    if mode == "gated":
        round_.metadata["gated"] = True
    if mode == "late":
        round_.metadata["lastModified"] = "2026-10-15T00:00:00Z"
    code = {"single_limit": "asset_quota_exceeded", "round_limit": "asset_quota_exceeded",
            "nc": "asset_license_denied", "late": "asset_release_too_late", "private": "asset_private",
            "gated": "asset_private", "disabled": "asset_not_local", "unfixed": "asset_not_local"}[mode]
    with pytest.raises((AssetDeferred, PermissionError), match=code):
        round_.request("custom", source="https://huggingface.co/publisher/release/tree/main" if mode == "unfixed" else MODEL)
    round_.fetch.download.assert_not_called()
    assert round_.delivery.pending == {}
    assert not list(round_.delivery.visible.iterdir())
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize("mode", ["bad_hash", "interrupted", "incomplete_http"])
def test_remote_failed_stream_releases_reservation_and_removes_temporary_files(tmp_path, mode):
    from http.client import IncompleteRead
    from io import BytesIO

    round_ = _remote_round(tmp_path, files={"weights.bin": b"valid"})
    first = round_.fetch.download.side_effect

    class Interrupted(BytesIO):
        def read1(self, size):
            if mode == "incomplete_http":
                raise IncompleteRead(b"v", expected=4)
            raise OSError("connection reset")

    def broken(url, consume, **_):
        raw = BytesIO(b"wrong") if mode == "bad_hash" else Interrupted(b"v")
        return consume(raw)

    round_.fetch.download.side_effect = broken
    with pytest.raises((AssetDeferred, PermissionError),
                       match="asset_version_mismatch" if mode == "bad_hash" else "asset_download_unavailable"):
        round_.request("custom")
    assert not list((tmp_path / "cache").rglob(".tmp-*"))
    assert not list(round_.delivery.visible.iterdir())
    assert round_.delivery.pending == {}
    round_.fetch.download.side_effect = first
    assert round_.request("custom")["state"] == "ready"


@pytest.mark.parametrize("body", [b"id,text\nother,hidden text\n", b"id,text\nblind-id,other\n",
                                  b"id,text\nindependent,public document\n"])
def test_remote_dataset_uses_same_blind_leakage_gate(tmp_path, body):
    round_ = _remote_round(tmp_path, kind="dataset", files={"samples.csv": body})
    if b"independent" in body:
        result = round_.request("new-dataset", source=DATASET)
        assert result["state"] == "ready" and result["kaggle_route"] == "companion"
    else:
        with pytest.raises(PermissionError, match="asset_target_leakage"):
            round_.request("new-dataset", source=DATASET)
        assert not list(round_.delivery.visible.iterdir())
    assert round_.fetch.download.call_count == 1


def test_remote_assets_reserve_round_space_before_downloading(tmp_path):
    round_ = _remote_round(tmp_path, files={"weights.bin": b"valid"}, automatic={"max_round_bytes": 7})
    downloader = round_.fetch.download.side_effect
    started = Event()
    proceed = Event()

    def slow(url, consume, **opts):
        started.set()
        assert proceed.wait(5)
        return downloader(url, consume, **opts)

    round_.fetch.download.side_effect = slow
    with ThreadPoolExecutor(max_workers=2) as pool:
        request = pool.submit(round_.request, "first")
        try:
            assert started.wait(5)
            with pytest.raises(PermissionError, match="asset_quota_exceeded: round total"):
                round_.request("second")
            assert round_.fetch.download.call_count == 1
        finally:
            proceed.set()
        assert request.result()["state"] == "ready"


def test_proxy_download_streams_hf_redirects_through_17891(monkeypatch):
    from io import BytesIO
    from socket import AF_INET, SOCK_STREAM
    from integrations.gen2_ops import proxy_guard

    monkeypatch.setattr(proxy_guard, "gpu16_only", lambda: None)
    seen = []

    class Response(BytesIO):
        def __init__(self, status, location=None, body=b""):
            super().__init__(body)
            self.status, self.location = status, location

        def getheader(self, name):
            return self.location if name == "Location" else None

    class Connection:
        def __init__(self, proxy, port, *, timeout):
            assert (proxy, port) == ("127.0.0.1", 17891)

        def set_tunnel(self, host, port):
            assert port == 443
            self.host = host

        def request(self, method, target, headers):
            assert method == "GET" and "Authorization" not in headers
            seen.append((self.host, target))

        def getresponse(self):
            if self.host == "huggingface.co":
                return Response(302, "https://cdn-lfs.hf.co/fixed-content")
            return Response(200, body=b"verified-weight-file")

        def close(self):
            pass

    transport = proxy_guard.ProxyFetchTransport(
        allowed_domains=("huggingface.co", "hf.co"), https_connection=Connection,
        resolve=lambda *args, **kwargs: [(AF_INET, SOCK_STREAM, 0, "", ("93.184.216.34", 443))],
        denied=frozenset(),
    )
    assert transport.download(MODEL, lambda response: response.read(8)) == b"verified"
    assert seen[-1] == ("cdn-lfs.hf.co", "/fixed-content")


def test_automatic_asset_profile_overrides_preserve_whitelist(tmp_path, monkeypatch):
    from integrations.gen2_ops import run_policy
    from scripts import gen2_run

    round_ = _remote_round(tmp_path)
    source = round_.public / "elsewhere"
    approved = {"elsewhere": {"league_eligible": True, "license": "MIT", "provenance": MODEL,
                              "paths": {"gpu16": str(source)}}}
    policy = {**round_.policy, "approved": approved, "licenses": ["MIT"]}
    path = tmp_path / "asset_policy.json"
    write_object(path, policy)
    monkeypatch.setattr(run_policy, "private_file", lambda value: value)
    parser = gen2_run.build_parser()
    common = ["--asset-policy", str(path), "--task", "kaggle", "--mode", "live"]
    inherited = gen2_run.resolve_launch_controls(parser.parse_args(common))
    assert inherited["automatic_asset_rules"]["allow_remote_fetch"] is True
    closed = gen2_run.resolve_launch_controls(parser.parse_args([*common, "--no-asset-auto-enabled"]))
    assert closed["automatic_asset_rules"] is None and closed["asset_enabled"] is True
    assert closed["assets"]["approved"] == approved
    args = parser.parse_args([*common, "--no-asset-allow-remote-fetch", "--asset-remote-cache-dir", str(tmp_path)])
    local_only = gen2_run.resolve_launch_controls(args)
    assert local_only["automatic_asset_rules"]["allow_remote_fetch"] is False
    assert local_only["automatic_asset_rules"]["remote_cache_dir"] == str(tmp_path)


def test_declarative_require_published_before_and_ntl_cutoff_protection(tmp_path):
    # 1. Generic competition can declaratively require published_before without competition hardcoding
    pol_req_missing = {"automatic": {"enabled": True, "require_published_before": True, "classes": {"model": {}}}}
    d_missing = tmp_path / "req_missing"
    d_missing.mkdir()
    r_missing = Round(d_missing, policy=pol_req_missing)
    r_missing.add()
    with pytest.raises(AssetDeferred, match="asset_cutoff_missing"):
        r_missing.request()

    # 2. When published_before is provided alongside require_published_before, earlier passes and later fails closed
    pol_req_ok = {
        "automatic": {
            "enabled": True,
            "require_published_before": True,
            "classes": {"model": {"published_before": "2026-10-14T13:15:00Z"}},
        }
    }
    d_ok = tmp_path / "req_ok"
    d_ok.mkdir()
    r_ok = Round(d_ok, policy=pol_req_ok)
    r_ok.add()
    assert r_ok.request()["state"] == "ready"
    d_late = tmp_path / "req_late"
    d_late.mkdir()
    r_late = Round(d_late, policy=pol_req_ok)
    r_late.add()
    r_late.metadata["lastModified"] = "2026-11-01T00:00:00Z"
    with pytest.raises(PermissionError, match="asset_release_too_late"):
        r_late.request()

    # 3. Legacy name-that-llm protection remains fail-closed until external task packs declare require_published_before
    d_ntl = tmp_path / "ntl_legacy"
    d_ntl.mkdir()
    r_ntl = Round(d_ntl)
    r_ntl.verifier.competition = "name-that-llm"
    r_ntl.add()
    with pytest.raises(AssetDeferred, match="asset_cutoff_missing"):
        r_ntl.request()
