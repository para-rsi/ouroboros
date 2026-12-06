"""Small offline checks for the Docker-specific host boundaries."""

from contextlib import closing
from tempfile import TemporaryDirectory
import ipaddress
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from gen2_harness.contracts import stored_path, verify_delivery
from gen2_harness.gpu_switch import Card, TargetBusy
from integrations.gen2_ops._host import read_object, write_object
from integrations.gen2_ops.gpu_ledger import GpuContract, GpuLedger
from integrations.gen2_thin.artifacts import Artifacts
from integrations.gen2_thin.assets import Assets
from integrations.gen2_thin.board import write_late_scores
from integrations.gen2_thin.boundary import local_private
from integrations.gen2_thin.cli import call
from integrations.gen2_thin.egress_gate import approved_address
from integrations.gen2_thin.eval_queue import EvalQueue
from integrations.gen2_thin.executor import Pi
from integrations.gen2_thin.model_relay import ModelRelay, RequestBudget, UnixHTTPConnection, serve
from integrations.gen2_thin.model_budget import RelayError
from integrations.gen2_thin.platform import Submissions
from integrations.gen2_thin.retention import clean
from integrations.gen2_thin.runner import Runner, select
from integrations.gen2_thin.service import Host, HostSocket
from scripts.gen2_box_probe import subscription_probe
from scripts.gen2_run import fixture_budget, seed_work


@pytest.mark.parametrize("address", ["127.0.1.7", "::1", "172.28.4.3", "10.1.2.3", "192.168.1.4", "169.254.2.3",
                                    "fe80::1", "224.0.0.1", "::ffff:1.1.1.1", "93.184.216.34"])
def test_egress_denies_private_mixed_and_host_addresses(address):
    def resolve(*args, **kwargs):
        return [(None, None, None, None, (ip, 0)) for ip in ("1.1.1.1", address)]

    with pytest.raises(PermissionError):
        approved_address("pypi.org", 443, ["pypi.org"], {443}, {ipaddress.ip_address("93.184.216.34")}, resolve)
    with pytest.raises(PermissionError):
        approved_address("pypi.org.evil.test", 443, ["pypi.org"], {443}, set(), resolve)


def test_egress_pins_public_address_and_rejects_alternate_proxies():
    resolve = lambda *args, **kw: [(None, None, None, None, ("1.1.1.1", 0))]
    assert str(approved_address("files.pythonhosted.org", 443, ["*.pythonhosted.org"], {443}, set(), resolve)) == "1.1.1.1"
    for port in (17890, 17891, 7890):
        with pytest.raises(PermissionError):
            approved_address("pypi.org", port, ["pypi.org"], {port}, set(), resolve)


def test_private_boundary_rejects_export_and_bind_alias():
    for root in ("/mnt/disk4/zengzhitao/_private", "/mnt/zt/disk4/_private",
                 "/mnt/disk2/zengzhitao/data/agent-benchmarks/_private", "/mnt/data/_private"):
        with pytest.raises(ValueError):
            local_private(root)


def test_frozen_hardlinks_cannot_be_changed_from_work_and_ruler_dedup(tmp_path):
    work, root = tmp_path / "work", tmp_path / "host"
    work.mkdir()
    candidate = work / "model"
    candidate.mkdir()
    path = candidate / "run.py"
    path.write_text("print(1)")
    pred = work / "p.csv"
    pred.write_text("1,2")
    store = Artifacts(root)
    request = {"artifact": "model", "entry": "run.py", "oof": "p.csv"}
    deadline = time.monotonic() + 15
    one = store.capture(work, request, ("rmse", 1, 42), deadline)
    duplicate = store.capture(work, request, ("rmse", 1, 42), deadline)
    other = store.capture(work, request, ("rmse", 2, 42), deadline)
    assert one == duplicate and other["id"] != one["id"]
    artifact = stored_path(root, one["id"], one["identity"])
    second = stored_path(root, other["id"], other["identity"])
    assert (artifact / "run.py").samefile(second / "run.py")
    assert not (artifact / "run.py").samefile(path)
    path.write_text("print(9)")
    pred.write_text("99")
    verify_delivery(artifact, one["identity"])
    assert (artifact / "run.py").read_text() == "print(1)"
    assert (root / one["oof"]).read_text() == "1,2"
    t0 = tmp_path / "baseline.py"
    t0.write_text("print(0)")
    filename = seed_work(t0, work)
    baseline = store.capture(work, {"artifact": filename, "entry": t0.name}, ("rmse", 1, 42), deadline)
    assert filename == "baseline.py" and baseline["identity"]["kind"] == "file"
    (work / "link").symlink_to(root)
    with pytest.raises(OSError):
        store.capture(work, {"artifact": "link", "entry": "run.py"}, ("x", 0, 0), deadline)


def wait_for(check, *, wall=5):
    end = time.monotonic() + wall
    while not check():
        if time.monotonic() >= end:
            pytest.fail("asynchronous operation did not finish")
        time.sleep(.02)


def test_queue_awards_receipt_and_status_during_eval(tmp_path):
    run, private = tmp_path / "run", tmp_path / "authority"
    work = run / "work"
    work.mkdir(parents=True)
    private.mkdir()
    (work / "model.py").write_text("not executed by the scorer\n")
    (work / "NOTES.md").write_text("fixture notes")
    end = time.time() + 15
    release = tmp_path / "release"
    gate = """import pathlib,time
while not pathlib.Path(%r).exists(): time.sleep(.02)
print('{"dev_score":0.5,"proxy_score":0.4}')""" % str(release)
    score = lambda *_: [sys.executable, "-c", gate]
    delivery = lambda *_: [sys.executable, "-c", 'print(\'{"delivery_ready":true}\')']
    queue = EvalQueue(private / "host", work, ("rmse", 5, 9), end,
                      [("score", 4, score), ("delivery", 1, delivery)], concurrency=1)
    catalog = tmp_path / "catalog.json"
    write_object(catalog, {"models": [{"id": "model:x", "name": "model"}], "datasets": []})
    submissions = Submissions(private, queue, end, end, fixture=True)
    host = Host(run, private, queue, submissions, Assets(private, "gpu16", {}, catalog), end, -1)
    path = tmp_path / "host.sock"
    try:
        with serve(HostSocket(path, host)):
            request = {"artifact": "model.py", "entry": "model.py"}
            start = call("eval.submit", request, path)
            assert call("eval.submit", request, path)["deduplicated"]
            assert call("status", {}, path)["notes"]["size_bytes"] == 13
            assert call("help", {"reason": "fixture", "timeout_sec": 10}, path)["state"] == "open"
            assert call("asset.search", {"query": "model"}, path)["matches"] == 1
            with pytest.raises(ValueError):
                call("search", {"query": "x"}, path)
            release.touch()
            wait_for(lambda: queue.status(start["eval_id"])["state"] == "scored")
            assert call("eval.status", {"id": start["eval_id"]}, path)["dev_score"] == .5
            job = call("submit", {"candidate": start["eval_id"], "kind": "mid"}, path)["job_id"]
            assert submissions.status()["jobs"][0]["id"] == job
            submissions.tick()
            assert submissions.status()["jobs"][0]["phase"] == "accepted"
    finally:
        queue.close()


@pytest.mark.parametrize("cancel", (False, True))
def test_eval_timeout_and_cancel(tmp_path, cancel):
    work = tmp_path / "work"
    work.mkdir()
    (work / "model.py").touch()
    queue = EvalQueue(tmp_path / "host", work, ("score", 1, 1), time.time() + 10,
                      [("score", .4, lambda *_: [sys.executable, "-c", "import time; time.sleep(30)"])])
    try:
        out = queue.submit({"artifact": "model.py", "entry": "model.py"})
        cid = out["eval_id"]
        if cancel:
            wait_for(lambda: queue.status(cid)["state"] == "running")
            assert queue.cancel(cid)["cancel_requested"]
        wait_for(lambda: queue.status(cid)["state"] == ("cancelled" if cancel else "timeout"))
    finally:
        queue.close()


def test_gpu_docker_lease_never_reaped_on_owner_exit_or_unknown(tmp_path):
    card = Card(0, "GPU-0", "A100", 100 * 1024, 100 * 1024, 0)
    now = [0]
    ledger = GpuLedger(tmp_path / "gpu.json", clock=lambda: now[0])
    probe = lambda: {0: card}
    contract = GpuContract(16)
    lease = ledger.claim("gpu16", "test", 111111, 1, contract, probe, container_name="box-test")
    ledger.bind_container(lease, "a" * 64)
    now[0] = 2
    with pytest.raises(TargetBusy):
        ledger.claim("gpu16", "other", 111111, 10, contract, probe, container_name="box-other")
    assert not ledger.release_container(lease, lambda _: "unknown")
    assert not ledger.release_container(lease, lambda _: "running")
    assert ledger.for_container("gpu16", "test", "box-test")["container_id"] == "a" * 64
    assert ledger.release_container(lease, lambda cid: "not_running" if cid == "a" * 64 else "unknown")
    assert ledger.available("gpu16", probe().values(), contract) == [card]


def test_account_limits_and_unknown_preserve_reservation(tmp_path):
    spec = fixture_budget()
    spec.update(account_max_in_flight=1, account_max_cost_usd=".05")
    db = tmp_path / "budgets.sqlite"
    a = RequestBudget(db, "a", time.time() + 60, **spec)
    b = RequestBudget(db, "b", time.time() + 60, **spec)
    ticket = a.reserve(40_000, a.account)
    with pytest.raises(RelayError, match="budget_in_flight"):
        b.reserve(5_000, b.account)
    a.settle(ticket)
    assert a.status()["unknown"] == .04 and a.status()["reserved"] == 0
    with pytest.raises(RelayError, match="budget_exhausted"):
        b.reserve(15_000, b.account)
    good = b.reserve(10_000, b.account)
    b.settle(good, 5)
    assert b.status()["spent"] == .000005


def test_model_budget_uses_body_bytes_and_vision_before_forwarding(tmp_path):
    spec = fixture_budget()
    spec["pricing"].update(image_tokens_upper=1200)
    pricing = RequestBudget(tmp_path / "budgets.sqlite", "a", time.time() + 60, **spec).pricing
    def prepare(content):
        return pricing.prepare(json.dumps({"model": pricing.model, "stream": True, "input": content}).encode(),
                               "/v1/responses")
    short, long = prepare("x"), prepare("x" * 10000)
    assert long[1] > short[1] and long[2] > short[2]
    image = prepare([{"type": "input_image", "image_url": "data:image/png;base64,AAAA"}])
    assert image[2] - short[2] >= 1200
    with pytest.raises(RelayError, match="invalid_budget_request"):
        prepare([{"type": "input_image", "image_url": "https://example.org/image.png"}])


@pytest.mark.parametrize("terminal", ("auth_hard_error", "route_mismatch", "budget_exhausted"))
def test_relay_terminal_states_are_distinct(tmp_path, terminal):
    class Transport:
        key = None

        def request(self, *args):
            if terminal != "auth_hard_error":
                pytest.fail("rejected input reached the upstream")
            return SimpleNamespace(close=lambda: None), AuthReply()

    class AuthReply:
        status = 401

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    spec = fixture_budget()
    if terminal == "budget_exhausted":
        spec["max_cost_usd"] = ".000001"
    budget = RequestBudget(tmp_path / "budget.db", "run", time.time() + 20, **spec)
    model = "unexpected" if terminal == "route_mismatch" else "gen2-fixture"
    address = tmp_path / "model.sock"
    with serve(ModelRelay(address, Transport(), tmp_path / "relay", budget=budget)):
        with closing(UnixHTTPConnection(address)) as conn:
            conn.request("POST", "/v1/responses", json.dumps({"stream": True, "model": model, "input": "x"}))
            with conn.getresponse() as response:
                assert json.load(response)["error"]["code"] == terminal
    assert budget.status()["terminal"] == terminal


def test_mock_subscription_refresh_and_low_quota():
    with TemporaryDirectory(prefix="g2oauth-", dir="/tmp") as folder:
        assert subscription_probe(Path(folder))[0]["ok"]


def test_asset_approval_and_per_run_bind_id(tmp_path):
    authority = tmp_path / "host"
    authority.mkdir()
    catalog = tmp_path / "catalog.json"
    asset = "dataset:test"
    source = "/mnt/data/public/asset"
    write_object(catalog, {"models": [], "datasets": [{"id": asset, "name": "test", "complete": True,
                                                       "host_paths": {"gpu16": source}}]})
    policy = {"licenses": ["MIT"], "approved": {asset: {"license": "MIT", "league_eligible": True,
              "provenance": "released public asset", "paths": {"gpu16": source}}}}
    assets = Assets(authority, "gpu16", policy, catalog)
    assert assets.request(asset)["state"] == "reattach_pending"
    assert assets.request(asset)["state"] == "approved"
    with pytest.raises(PermissionError):
        Assets(authority, "gpu16", {**policy, "denied": [asset]}, catalog).request(asset)


def test_pi_context_vision_and_stable_session(tmp_path):
    pi = Pi("model", "openai-responses", 200000, 12000, True)
    pi.configure(tmp_path, "opening prompt")
    doc = read_object(tmp_path / "models.json", "Pi models")["providers"]["gen2"]["models"][0]
    assert (doc["contextWindow"], doc["maxTokens"], doc["input"]) == (200000, 12000, ["text", "image"])
    assert "same-id" in pi.argv("same-id") and "same-id" in pi.argv("same-id", resume=True)
    assert "@/inputs/gen2/OPENING.md" not in pi.argv("same-id", resume=True)


def test_seal_uses_direction_and_verified_public_scores_and_late_tree_is_idempotent(tmp_path):
    one = {"id": "a", "state": "scored", "dev_score": 9, "identity": {}, "delivery": {"probe_ok": True}}
    two = {**one, "id": "b", "dev_score": 1}
    platform = {"a": {"public_lb_verified": {"score": .4, "ref": "123"}, "public_lb_pending": []}}
    (tmp_path / "host").mkdir()
    view = SimpleNamespace(private=tmp_path, direction=-1, evals=SimpleNamespace(rows=lambda: [one, two]),
                           public_scores=lambda: {})
    assert select(view, {}, "traffic")["refs"] == ["b"]
    view.public_scores = lambda: platform
    assert select(view, {}, "kaggle")["refs"] == ["a"]
    tree = tmp_path / "TREE.md"
    assert write_late_scores(tree, "run", platform, "RMSE") == 1
    assert write_late_scores(tree, "run", platform, "RMSE") == 0
    assert tree.read_text().count("verified RMSE") == 1


def test_retention_protects_seals_pending_top_and_baseline_references(tmp_path):
    private = tmp_path / "run"
    host = private / "host"
    for path in (host / "promoted", host / "eval", host / "blobs", private / "submit-intents"):
        path.mkdir(parents=True, mode=0o700)
    private.chmod(0o700)
    write_object(private / "RUN.json", {"run_id": "run", "phase": "sealed", "writer_exited_at": 1,
                                         "box_stopped": False, "direction": 1, "t0": {"id": "t0"}})
    with pytest.raises(ValueError):
        clean("run", tmp_path)
    run = read_object(private / "RUN.json", "state")
    write_object(private / "RUN.json", {**run, "box_stopped": True})
    write_object(host / "FINAL_SELECTION_RECEIPT.json", {"refs": ["seal"]})
    write_object(private / "submit-intents/pending.json", {"candidate_id": "pending", "phase": "queued"})
    write_object(private / "BASELINE_REFERENCES.json", {"candidate_ids": ["baseline"]})
    for score, cid in enumerate(["remove", "baseline", "pending", "seal", "top"], 1):
        write_object(host / "eval" / f"{cid}.json", {"id": cid, "state": "scored", "dev_score": score})
        (host / "promoted" / cid).mkdir()
    report = clean("run", tmp_path, top_k=1)
    assert report["removed"] == ["remove"]
    assert set(report["preserved"]) == {"t0", "seal", "pending", "baseline", "top"}

def test_pi_json_zero_exit_with_assistant_error_is_retryable(tmp_path):
    log = tmp_path / "pi.log"
    runner = object.__new__(Runner)
    runner.host = SimpleNamespace(private=tmp_path)
    runner.log_offset = 0
    event = {"type": "message_end", "message": {"role": "assistant", "stopReason": "error"}}
    log.write_text(json.dumps(event) + "\n")
    assert not runner.native_finished(0)
    log.write_text(json.dumps({**event, "message": {**event["message"], "stopReason": "stop"}}) + "\n")
    assert runner.native_finished(0)
    assert not runner.native_finished(1)


def test_docker_worker_user_uses_remote_uid_gid_and_rejects_root(tmp_path):
    from integrations.gen2_thin.box import Docker, Limits

    seen = []

    class FakeDocker(Docker):
        def __init__(self, id_out):
            super().__init__("gen2-dev:batch2-jammy", ssh=("ssh", "zengzhitao@172.28.4.52"))
            self._id_out = id_out

        def read(self, args, timeout=15):
            if args[:2] == ("sh", "-c"):
                return SimpleNamespace(returncode=0, stdout=self._id_out, stderr="")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        def call(self, *args, timeout=20):
            seen.append(args)
            return "a" * 64

    remote = FakeDocker("1005:1005\n")
    assert remote.worker_user() == (1005, 1005)
    remote.create("box", ["true"], work=tmp_path, scratch=tmp_path, sockets=tmp_path,
                  public={}, assets={}, limits=Limits(2, 4, 1))
    assert "--user=1005:1005" in seen[0] and "--user=1001:1001" not in seen[0]
    assert "USER=agent" in seen[0] and "LOGNAME=agent" in seen[0]
    with pytest.raises(RuntimeError, match="non-root"):
        FakeDocker("0:0\n").worker_user()
    with pytest.raises(RuntimeError, match="unavailable"):
        FakeDocker("bad\n").worker_user()
    with pytest.raises(ValueError, match="invalid worker scratch path"):
        remote.remove_scratch(Path("/tmp/not-scratch"))
