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
from integrations.gen2_thin._gpu import GpuContract, GpuLedger
from integrations.gen2_thin.artifacts import Artifacts
from integrations.gen2_thin.assets import Assets
from integrations.gen2_thin.board import write_late_scores
from integrations.gen2_thin.boundary import local_private
from integrations.gen2_thin.cli import call
from integrations.gen2_thin.egress_gate import resolve_route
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
        resolve_route(
            "pypi.org",
            443,
            allowed_domains=["pypi.org"],
            ports={443},
            denied={ipaddress.ip_address("93.184.216.34")},
            resolve=resolve,
        )
    with pytest.raises(PermissionError):
        resolve_route("pypi.org.evil.test", 443, allowed_domains=["pypi.org"], ports={443}, denied=set(), resolve=resolve)


def test_egress_pins_public_address_and_rejects_alternate_proxies():
    resolve = lambda *args, **kw: [(None, None, None, None, ("1.1.1.1", 0))]
    route = resolve_route(
        "files.pythonhosted.org",
        443,
        allowed_domains=["*.pythonhosted.org"],
        ports={443},
        denied=set(),
        resolve=resolve,
    )
    assert str(route.ip) == "1.1.1.1"
    for port in (17890, 17891, 7890):
        with pytest.raises(PermissionError):
            resolve_route("pypi.org", port, allowed_domains=["pypi.org"], ports={port}, denied=set(), resolve=resolve)


def test_private_boundary_rejects_export_and_bind_alias():
    for root in ("/mnt/disk4/zengzhitao/_private", "/mnt/zt/disk4/_private",
                 "/mnt/disk2/zengzhitao/data/agent-benchmarks/_private", "/mnt/data/_private"):
        with pytest.raises(ValueError):
            local_private(root)


def test_capture_uses_the_streamed_digest_and_checks_a_reused_blob(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    (work / "entry.py").write_bytes(b"print(1)\n")
    store = Artifacts(tmp_path / "host")
    request = {"artifact": "entry.py", "entry": "entry.py"}
    ruler = ("score", 1, 42)
    deadline = time.monotonic() + 30
    with monkeypatch.context() as patch:
        def unexpected_digest(*args, **kwargs):
            pytest.fail("a new file should not be read again after the capture")

        patch.setattr("integrations.gen2_thin.artifacts.digest", unexpected_digest)
        patch.setattr("integrations.gen2_thin._contracts.digest", unexpected_digest)
        capture = store.capture(work, request, ruler, deadline)
    assert capture["artifact_bytes"] == (work / "entry.py").stat().st_size
    verify_delivery(stored_path(store.host, capture["id"], capture["identity"]), capture["identity"])
    blob = next(store.blobs.iterdir())
    blob.chmod(0o600)
    blob.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="blob differs"):
        store.capture(work, request, ruler, deadline)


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
            assert call("asset.search", {"query": "model"}, path, raise_on_error=False)["http_status"] == 403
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
    # A0-2: having a verified Public LB alone never promotes a worse-dev candidate over an unverified better-dev candidate
    assert select(view, {}, "kaggle")["refs"] == ["b"]
    assert select(view, {}, "kaggle", veto_candidate_ids={"b"})["refs"] == ["a"]
    tree = tmp_path / "TREE.md"
    assert write_late_scores(tree, "run", platform, "RMSE") == 1
    assert write_late_scores(tree, "run", platform, "RMSE") == 0
    assert tree.read_text().count("verified RMSE") == 1


def test_retention_protects_seals_pending_top_and_baseline_references(tmp_path, monkeypatch):
    monkeypatch.setattr("integrations.gen2_thin.retention.gpu16_only", lambda: None)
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


def test_egress_smart_split_routing_and_security_wall(tmp_path):
    from integrations.gen2_thin.egress_gate import DEFAULT_DIRECT_DOMAINS, EgressGate, resolve_route

    denied = {ipaddress.ip_address("172.28.4.16"), ipaddress.ip_address("93.184.216.34")}
    global_resolve = lambda host, port, **kw: [(None, None, None, None, ("101.6.15.130", 0))]
    poisoned_resolve = lambda host, port, **kw: [(None, None, None, None, ("2a03:2880:f126:83:face:b00c:0:25de", 0))]
    failing_resolve = lambda host, port, **kw: (_ for _ in ()).throw(OSError("dns timeout"))
    rebinding_resolve = lambda host, port, **kw: [(None, None, None, None, ("172.28.4.52", 0))]

    allow_all_tested = (
        "pypi.tuna.tsinghua.edu.cn",
        "*.cn",
        "huggingface.co",
        "github.com",
        "pypi.org",
        "cas-bridge.xethub.hf.co",
        "evil-rebind.example.com",
        "nist.gov",
        "*.nist.gov",
    )

    # Empty/omitted allowed_domains MUST fail closed
    with pytest.raises(PermissionError):
        resolve_route("pypi.org", 443, denied=denied, resolve=global_resolve)
    with pytest.raises(PermissionError):
        resolve_route("pypi.org", 443, allowed_domains=(), denied=denied, resolve=global_resolve)

    # Domestic direct domains connect direct via verified global IP
    r_tuna = resolve_route("pypi.tuna.tsinghua.edu.cn", 443, allowed_domains=allow_all_tested, denied=denied, resolve=global_resolve)
    assert r_tuna.mode == "direct" and str(r_tuna.ip) == "101.6.15.130"
    r_cn = resolve_route("mirror.example.cn", 443, allowed_domains=allow_all_tested, denied=denied, resolve=global_resolve)
    assert r_cn.mode == "direct"
    # DNS resolution OSError MUST fail closed (never skip private-IP verification)
    with pytest.raises(PermissionError):
        resolve_route("mirrors.tuna.tsinghua.edu.cn", 443, allowed_domains=allow_all_tested, denied=denied, resolve=failing_resolve)

    # Overseas allowlisted domains pin the validated global IP for upstream proxy CONNECT (anti-DNS-rebinding)
    for host in ("huggingface.co", "github.com", "pypi.org", "cas-bridge.xethub.hf.co"):
        r_overseas = resolve_route(host, 443, allowed_domains=allow_all_tested, denied=denied, resolve=poisoned_resolve)
        assert (
            r_overseas.mode == "proxy_17891"
            and r_overseas.host == host
            and str(r_overseas.ip) == "2a03:2880:f126:83:face:b00c:0:25de"
        )
        with pytest.raises(PermissionError):
            resolve_route(host, 443, allowed_domains=allow_all_tested, denied=denied, resolve=failing_resolve)

    # Security wall: internal suffixes, bare hostnames, private/host IPs, blocked domains, forbidden ports, DNS rebinding
    for bad_host in ("localhost", "api.4pd.io", "harbor-contest.4pd.io", "box.local", "svc.internal",
                     "printer.lan", "router.home.arpa", "gpu52", "127.0.0.1", "::1", "172.28.4.52",
                     "169.254.169.254", "172.28.4.16", "93.184.216.34", "::ffff:1.1.1.1"):
        with pytest.raises(PermissionError):
            resolve_route(bad_host, 443, allowed_domains=(bad_host,), denied=denied, resolve=global_resolve)

    with pytest.raises(PermissionError):
        resolve_route("evil-rebind.example.com", 443, allowed_domains=allow_all_tested, denied=denied, resolve=rebinding_resolve)
    with pytest.raises(PermissionError):
        resolve_route("nist.gov", 443, allowed_domains=allow_all_tested, blocked_domains=("nist.gov", "*.nist.gov"), denied=denied, resolve=global_resolve)
    with pytest.raises(PermissionError):
        resolve_route("webbook.nist.gov", 443, allowed_domains=allow_all_tested, blocked_domains=("*.nist.gov",), denied=denied, resolve=global_resolve)
    with pytest.raises(PermissionError):
        resolve_route("example.com", 443, allowed_domains=("pypi.org",), denied=denied, resolve=global_resolve)
    for bad_port in (17890, 17891, 7890):
        with pytest.raises(PermissionError):
            resolve_route("pypi.org", bad_port, allowed_domains=allow_all_tested, ports=(80, 443, bad_port), denied=denied, resolve=global_resolve)
    with pytest.raises(PermissionError):
        resolve_route("pypi.org", 22, allowed_domains=allow_all_tested, ports=(80, 443), denied=denied, resolve=global_resolve)

    # Audit log records denied attempts cleanly on EgressGate
    import socket as sock_mod
    audit_path = tmp_path / "egress-audit.jsonl"
    with TemporaryDirectory(prefix="g2e-", dir="/tmp") as sock_dir:
        sock_path = Path(sock_dir) / "e.sock"
        with serve(EgressGate(sock_path, blocked_domains=("blocked.test",), direct_domains=DEFAULT_DIRECT_DOMAINS,
                              denied=denied, resolve=global_resolve, audit_log=audit_path)):
            with sock_mod.socket(sock_mod.AF_UNIX) as client_sock:
                client_sock.connect(str(sock_path))
                client_sock.sendall(b"CONNECT blocked.test:443 HTTP/1.1\r\nHost: blocked.test:443\r\n\r\n")
                assert client_sock.recv(256).startswith(b"HTTP/1.1 403")
    rows = [json.loads(line) for line in audit_path.read_text().splitlines() if line.strip()]
    assert rows and rows[0]["host"] == "blocked.test" and rows[0]["route"] == "denied" and rows[0]["status"] == 403


def test_egress_default_telemetry_blocklist_skips_on_error_while_real_errors_report(tmp_path):
    import socket as sock_mod
    from integrations.gen2_thin.egress_gate import DEFAULT_DIRECT_DOMAINS, EgressGate

    def send_raw(sock_path: Path, payload: bytes) -> str:
        with sock_mod.socket(sock_mod.AF_UNIX) as client_sock:
            client_sock.connect(str(sock_path))
            client_sock.sendall(payload)
            return client_sock.recv(4096).decode("utf-8")

    def fake_resolve(host, port, **kw):
        if host == "dns-fail.example.com":
            raise OSError("dns timeout")
        return [(None, None, None, None, ("101.6.15.130", 0))]

    # Grab an unused loopback port to deterministically trigger upstream proxy 502
    with sock_mod.socket(sock_mod.AF_INET, sock_mod.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        closed_proxy_port = probe.getsockname()[1]

    errors = []

    def on_error(tool, code, msg, http_status=None):
        errors.append((tool, code, msg, http_status))

    audit_path = tmp_path / "egress-audit.jsonl"
    with TemporaryDirectory(prefix="g2e391-", dir="/tmp") as sock_dir:
        sock_path = Path(sock_dir) / "e.sock"
        gate = EgressGate(
            sock_path,
            domains=("pypi.org", "dns-fail.example.com"),
            allow_public=False,
            blocked_domains=("forbidden-nist.example.com",),
            direct_domains=DEFAULT_DIRECT_DOMAINS,
            denied=frozenset(),
            resolve=fake_resolve,
            upstream=("127.0.0.1", closed_proxy_port),
            audit_log=audit_path,
            on_error=on_error,
        )
        with serve(gate):
            # (a) Default silent telemetry blocklist: returns 403 + writes audit log, but NEVER triggers on_error
            for req in (
                b"CONNECT mobile.events.data.microsoft.com:443 HTTP/1.1\r\nHost: mobile.events.data.microsoft.com:443\r\n\r\n",
                b"CONNECT MOBILE.EVENTS.DATA.MICROSOFT.COM.:443 HTTP/1.1\r\nHost: MOBILE.EVENTS.DATA.MICROSOFT.COM.:443\r\n\r\n",
                b"GET http://mobile.events.data.microsoft.com/OneCollector/1.0/ HTTP/1.1\r\nHost: mobile.events.data.microsoft.com\r\n\r\n",
                b"HEAD http://mobile.events.data.microsoft.com/ HTTP/1.1\r\nHost: mobile.events.data.microsoft.com\r\n\r\n",
            ):
                resp = send_raw(sock_path, req)
                assert resp.startswith("HTTP/1.1 403")
                body = json.loads(resp.split("\r\n\r\n", 1)[1])
                assert body["http_status"] == 403 and body["error_code"] == "egress_policy_denied"
            assert errors == []

            # (b) Custom competition blocked_domains MUST still return 403 and trigger on_error
            resp = send_raw(
                sock_path,
                b"CONNECT forbidden-nist.example.com:443 HTTP/1.1\r\nHost: forbidden-nist.example.com:443\r\n\r\n",
            )
            assert resp.startswith("HTTP/1.1 403")
            assert len(errors) == 1
            assert errors[-1][0] == "egress" and errors[-1][1] == "egress_policy_denied" and errors[-1][3] == 403
            assert "forbidden-nist.example.com:443" in errors[-1][2]

            # (c) Other real denials / failures MUST still trigger on_error
            # Non-allowlisted domain
            resp = send_raw(
                sock_path,
                b"CONNECT unlisted.example.org:443 HTTP/1.1\r\nHost: unlisted.example.org:443\r\n\r\n",
            )
            assert resp.startswith("HTTP/1.1 403")
            assert len(errors) == 2 and errors[-1][3] == 403

            # Internal / loopback host
            resp = send_raw(
                sock_path,
                b"CONNECT localhost:443 HTTP/1.1\r\nHost: localhost:443\r\n\r\n",
            )
            assert resp.startswith("HTTP/1.1 403")
            assert len(errors) == 3 and errors[-1][3] == 403

            # Refused port even when host is in DEFAULT_BLOCKED_DOMAINS
            resp = send_raw(
                sock_path,
                b"CONNECT mobile.events.data.microsoft.com:22 HTTP/1.1\r\nHost: mobile.events.data.microsoft.com:22\r\n\r\n",
            )
            assert resp.startswith("HTTP/1.1 403")
            assert len(errors) == 4 and "destination port refused" in errors[-1][2]

            # DNS failure (fail-closed 403)
            resp = send_raw(
                sock_path,
                b"CONNECT dns-fail.example.com:443 HTTP/1.1\r\nHost: dns-fail.example.com:443\r\n\r\n",
            )
            assert resp.startswith("HTTP/1.1 403")
            assert len(errors) == 5 and "DNS" in errors[-1][2]

            # Upstream proxy unreachable (502)
            resp = send_raw(
                sock_path,
                b"CONNECT pypi.org:443 HTTP/1.1\r\nHost: pypi.org:443\r\n\r\n",
            )
            assert resp.startswith("HTTP/1.1 502")
            assert len(errors) == 6 and errors[-1][3] == 502

    # Also verify allow_public=True mode keeps default telemetry silent while custom blocked triggers on_error
    public_errors = []
    with TemporaryDirectory(prefix="g2e391p-", dir="/tmp") as sock_dir:
        sock_path = Path(sock_dir) / "ep.sock"
        gate_pub = EgressGate(
            sock_path,
            allow_public=True,
            blocked_domains=("forbidden-nist.example.com",),
            denied=frozenset(),
            resolve=fake_resolve,
            audit_log=audit_path,
            on_error=lambda tool, code, msg, http_status=None: public_errors.append((tool, code, msg, http_status)),
        )
        with serve(gate_pub):
            assert send_raw(
                sock_path,
                b"CONNECT mobile.events.data.microsoft.com:443 HTTP/1.1\r\nHost: mobile.events.data.microsoft.com:443\r\n\r\n",
            ).startswith("HTTP/1.1 403")
            assert public_errors == []
            assert send_raw(
                sock_path,
                b"CONNECT forbidden-nist.example.com:443 HTTP/1.1\r\nHost: forbidden-nist.example.com:443\r\n\r\n",
            ).startswith("HTTP/1.1 403")
            assert len(public_errors) == 1 and public_errors[0][3] == 403

    # Audit log retained 100% of telemetry-blocked and real-error requests
    rows = [json.loads(line) for line in audit_path.read_text().splitlines() if line.strip()]
    telemetry_rows = [
        r for r in rows
        if r["host"].rstrip(".") == "mobile.events.data.microsoft.com" and r["port"] in (80, 443)
    ]
    assert len(telemetry_rows) == 5
    assert all(r["route"] == "denied" and r["status"] == 403 and r["error"] == "destination host blocked" for r in telemetry_rows)
    assert any(r["host"] == "forbidden-nist.example.com" and r["status"] == 403 for r in rows)


def test_docker_tmp_mounts_multicore_blas_and_vllm_profile(tmp_path):
    from integrations.gen2_thin.box import Docker, Limits

    seen = []

    class FakeDocker(Docker):
        def read(self, args, timeout=15):
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        def call(self, *args, timeout=20):
            seen.append(args)
            return "b" * 64

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    full_box = FakeDocker("gen2-dev:full", python_env=tmp_path / "ml-py311-full", image_profile="full")
    full_box.create("box-full", ["true"], work=tmp_path, scratch=scratch, sockets=tmp_path,
                    public={}, assets={}, limits=Limits(16, 32, 4))
    assert (scratch / "tmp").is_dir() and (scratch / "var-tmp").is_dir()
    args_full = seen[-1]
    assert "OPENBLAS_NUM_THREADS=8" in args_full and "MKL_NUM_THREADS=8" in args_full
    assert any("target=/tmp" in a and "readonly" not in a for a in args_full)
    assert any("target=/var/tmp" in a and "readonly" not in a for a in args_full)
    assert any("target=/python-env" in a for a in args_full)
    assert "GEN2_IMAGE_PROFILE=full" in args_full

    vllm_box = FakeDocker("gen2-dev:vllm", image_profile="vllm")
    vllm_box.create("box-vllm", ["true"], work=tmp_path, scratch=scratch, sockets=tmp_path,
                    public={}, assets={}, limits=Limits(4, 16, 2), lease={"gpu_uuid": "GPU-0"})
    args_vllm = seen[-1]
    assert "OPENBLAS_NUM_THREADS=4" in args_vllm and "MKL_NUM_THREADS=4" in args_vllm
    assert "GEN2_IMAGE_PROFILE=vllm" in args_vllm
    assert not any("target=/python-env" in a for a in args_vllm)
    assert not any("target=/usr/local/cuda-12.9" in a for a in args_vllm)
    assert "--runtime=nvidia" in args_vllm


def test_asset_request_non_disruptive_default_and_active_job_guard(tmp_path):
    run, private = tmp_path / "run", tmp_path / "private"
    (run / "work").mkdir(parents=True)
    private.mkdir()
    catalog = tmp_path / "catalog.json"
    asset = "dataset:demo"
    source = "/mnt/data/public/demo"
    write_object(catalog, {"models": [], "datasets": [{"id": asset, "name": "demo", "complete": True,
                                                       "host_paths": {"gpu16": source}}]})
    policy = {"licenses": ["MIT"], "approved": {asset: {"license": "MIT", "league_eligible": True,
              "provenance": "public", "paths": {"gpu16": source}}}}
    evals = SimpleNamespace(rows=lambda: [])
    sub = SimpleNamespace(bridge=None, status=lambda: {"jobs": []})
    host = Host(run, private, evals, sub, Assets(private, "gpu16", policy, catalog), time.time() + 60, 1, live=True)

    # Default apply='next' queues mount without interrupting running container
    r1 = host.dispatch("asset.request", {"asset_id": asset})
    assert r1["state"] == "queued_for_next_start" and not host.action()

    # apply='now' with active tmux job refuses silent restart unless --reattach is passed
    host.active_workload_check = lambda: ["tmux:train"]
    r2 = host.dispatch("asset.request", {"asset_id": asset, "apply": "now"})
    assert r2["state"] == "deferred_active_jobs" and "tmux:train" in r2["active_jobs"] and not host.action()

    # Explicit --reattach proceeds
    r3 = host.dispatch("asset.request", {"asset_id": asset, "apply": "now", "reattach": True})
    assert r3["state"] == "reattach_pending" and host.action().get("asset") is True


def test_pi_skills_and_vision_defaults(tmp_path):
    from scripts.gen2_run import resolve_vision, stage_skills

    skill_dir = tmp_path / "my-skill"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text("# Demo Skill\n")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    staged_root, container_paths = stage_skills([skill_dir / "SKILL.md"], run_dir)
    assert staged_root is not None and len(container_paths) == 1 and container_paths[0].startswith("/inputs/skills/")

    pi_with = Pi("model", "openai-responses", 200000, 12000, True, skills=container_paths)
    argv_with = pi_with.argv("sess-1")
    assert "--no-skills" not in argv_with and "--skill" in argv_with and container_paths[0] in argv_with

    pi_without = Pi("model", "openai-responses", 200000, 12000, False)
    assert "--no-skills" in pi_without.argv("sess-1")

    live_args = SimpleNamespace(mode="live", vision=None)
    replay_args = SimpleNamespace(mode="replay", vision=None)
    assert resolve_vision(live_args, {"image_tokens_upper": 1200}, None) is True
    assert resolve_vision(replay_args, {"image_tokens_upper": 1200}, None) is True
    assert resolve_vision(replay_args, {"model": "gen2-fixture", "image_tokens_upper": 0}, None) is False
    assert resolve_vision(SimpleNamespace(mode="live", vision=False), {"image_tokens_upper": 1200}, None) is False
    assert resolve_vision(SimpleNamespace(mode="replay", vision=False), {"model": "gpt-6.2-astra", "image_tokens_upper": 1200}, None) is False


def test_progress_tracker_watch_and_trajectory_archive_protected_by_retention(tmp_path, monkeypatch):
    import io
    from integrations.gen2_thin.progress import ProgressTracker, list_runs, watch_run
    from integrations.gen2_thin.retention import assert_not_trajectory, clean
    from integrations.gen2_thin.trajectory import assemble_trajectory

    monkeypatch.setattr("integrations.gen2_thin.retention.gpu16_only", lambda: None)

    run_dir = tmp_path / "run-demo"
    work = run_dir / "work"
    (work / ".pi/sessions").mkdir(parents=True)
    private = tmp_path / "state" / "run-demo"
    host_dir = private / "host"
    for sub in ("promoted/t0", "promoted/cand1", "evidence", "eval", "blobs"):
        (host_dir / sub).mkdir(parents=True, mode=0o700)
    (private / "submit-intents").mkdir(mode=0o700)
    private.chmod(0o700)

    (host_dir / "promoted/t0/replay.py").write_text("print('t0')\n")
    (host_dir / "promoted/cand1/replay.py").write_text("print('cand1 improved')\n")
    (work / "NOTES.md").write_text("# Research Log\n## Exp 1\nImproved score.\n")
    (work / ".pi/sessions/sess.jsonl").write_text('{"role":"assistant","text":"using sk-supersecret1234567890"}\n')
    write_object(private / "RUN.json", {
        "run_id": "run-demo", "run_path": str(run_dir), "host": "gpu16", "image_id": "sha256:abc",
        "session_id": "s1", "phase": "sealed", "writer_exited_at": time.time(), "box_stopped": True,
        "direction": 1, "t0": {"id": "t0"}, "research_end": time.time() + 300,
    })
    write_object(host_dir / "eval/cand1.json", {
        "id": "cand1", "state": "scored", "dev_score": 0.9123, "proxy_score": 0.88,
        "delivery": {"delivery_ready": True}, "queued_at": time.time() - 5, "finished_at": time.time(),
        "note": "improved baseline",
    })
    write_object(host_dir / "FINAL_SELECTION_RECEIPT.json", {
        "refs": ["cand1"], "reason": "best_delivery_checked_development", "dev_score": 0.9123,
        "official_delivery": "pending", "sealed_at": time.time(), "task": "traffic",
    })
    (private / "model-relay.jsonl").write_text(json.dumps({
        "timestamp": time.time(), "method": "POST", "path": "/v1/responses", "status": 200,
        "elapsed_ms": 250, "usage": {"input_tokens": 100, "output_tokens": 50, "cached_input_tokens": 20},
        "authorization": "Bearer sk-should-not-appear-ever",
    }) + "\n")
    (private / "pi.log").write_text("\n".join([
        json.dumps({"type": "tool_execution_start", "toolName": "bash", "args": {"command": "python train.py --key sk-supersecret1234567890"}}),
        json.dumps({"type": "tool_execution_end", "toolName": "bash", "isError": False, "result": {"details": {"exitCode": 0}, "content": [{"type": "text", "text": "done 0.9123"}]}}),
        json.dumps({"type": "message_end", "message": {"role": "assistant", "stopReason": "stop", "content": [{"type": "text", "text": "Finished experiment 1."}]}}),
    ]) + "\n")

    tracker = ProgressTracker(run_dir, private, direction=1, summary_interval_sec=0.0)
    status = {
        "run_id": "run-demo", "phase": "research", "remaining_sec": 290,
        "eval_queue": {"scored": 1}, "budget": {"spent": 0.0123, "reserved": 0.0},
        "dev_champion": {"id": "cand1", "dev_score": 0.9123},
    }
    eval_rows = [read_object(host_dir / "eval/cand1.json", "eval")]
    lines = tracker.poll(status, eval_rows=eval_rows, gpu_stats={"gpu_index": 0, "used_mib": 1200, "total_mib": 81920, "util_pct": 42})
    assert any("[PHASE]" in ln for ln in lines)
    assert any("[TOOL]" in ln and "bash:" in ln for ln in lines)
    assert any("[EVAL]" in ln and "cand1" in ln and "PASS" in ln for ln in lines)
    assert any("[SUMMARY]" in ln and "gpu0 1200/81920MiB 42%" in ln for ln in lines)
    live_text = (run_dir / "LIVE_PROGRESS.log").read_text()
    assert "sk-supersecret1234567890" not in live_text and "[REDACTED]" in live_text
    assert (run_dir / "LIVE_STATUS.json").is_file()

    # Watch & list_runs
    buf = io.StringIO()
    watch_run("run-demo", state_root=tmp_path / "state", follow=False, stream=buf)
    assert "Gen2 Watch: run-demo" in buf.getvalue()
    runs = list_runs(state_root=tmp_path / "state")
    assert runs and runs[0]["run_id"] == "run-demo"

    # Durable trajectory assembly
    res = assemble_trajectory(run_dir, private, research_stop="native_finished", task="traffic", started_at=time.time() - 10)
    traj = Path(res["trajectory_dir"])
    for expected in ("TRAJECTORY.md", "manifest.json", "pi-session.jsonl", "pi-events.jsonl",
                     "LIVE_PROGRESS.log", "eval-ledger.jsonl", "model-relay-summary.jsonl",
                     "NOTES.md", "FINAL_SELECTION_RECEIPT.json", "candidate_diffs/cand1.diff"):
        assert (traj / expected).is_file(), expected
    assert "sk-supersecret1234567890" not in (traj / "pi-events.jsonl").read_text()
    assert "sk-supersecret1234567890" not in (traj / "pi-session.jsonl").read_text()
    assert "sk-should-not-appear-ever" not in (traj / "model-relay-summary.jsonl").read_text()
    assert "+print('cand1 improved')" in (traj / "candidate_diffs/cand1.diff").read_text()
    manifest = read_object(traj / "manifest.json", "manifest")
    assert manifest["file_count"] >= 9

    # Retention hard-protects trajectory/
    with pytest.raises(ValueError, match="protected trajectory"):
        assert_not_trajectory(traj, run_path=run_dir)
    with pytest.raises(ValueError, match="protected trajectory"):
        assert_not_trajectory(traj / "TRAJECTORY.md", run_path=run_dir)
    report = clean("run-demo", tmp_path / "state", top_k=1)
    assert report["trajectory_preserved"] == str(traj)
    assert (traj / "TRAJECTORY.md").is_file() and (traj / "manifest.json").is_file()
