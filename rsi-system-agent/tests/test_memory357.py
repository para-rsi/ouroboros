"""Offline live-profile, Host socket, generation and attested delivery contracts."""
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import socket
import time
from types import SimpleNamespace

import pytest
from test_gen2_profile_and_egress import _base_kaggle_profile
from test_gen2_thin_direct_zip import fixture_direct_zip_binding
from test_gen2_thin_ops import fixture_task
from scripts import gen2_run as run
from integrations.gen2_ops import launch_memory as memory
from integrations.gen2_thin._host import write_object, read_object
from integrations.gen2_thin.artifacts import Artifacts
from integrations.gen2_thin.context import Context, context_command, normalize_context
from integrations.gen2_thin.executor import Pi
from integrations.gen2_thin.memory import verify_merged_memory
from integrations.gen2_thin.model_budget import RequestBudget
from integrations.gen2_thin.model_relay import ModelRelay, SocketTransport, serve
from integrations.gen2_thin.profile import parse_profile, redact_policy_for_output, validate_resume_policy
from integrations.gen2_thin.service import Host, HostSocket
from integrations.gen2_thin.trajectory import _collect_pi_sessions


def test_profile():
    old = parse_profile(_base_kaggle_profile())
    assert "memory" not in old and "context" not in old and "save_assets" not in old["post_run"]
    context = dict(auto_compact=False, reset_interval_sec=90, reset_context_tokens=19000)
    current = parse_profile(_base_kaggle_profile(context=context, post_run=dict(save_assets=True)))
    assert redact_policy_for_output(current)["context"] == context
    with pytest.raises(ValueError, match="context"):
        validate_resume_policy(current, old)
    for bad in [dict(auto_compact=1), dict(reset_interval_sec=-1), dict(reset_context_tokens=True), dict(bad=1)]:
        with pytest.raises(ValueError):
            normalize_context(bad)
    with pytest.raises(ValueError):
        parse_profile(_base_kaggle_profile(context={}, target={"task": "traffic"}))
    with pytest.raises(ValueError):
        parse_profile(_base_kaggle_profile(memory={"sources": [{"source_id": "x", "parts": ["tree"]}]}))
    pi = Pi("test", "openai-responses", 32000, 512, context=context)
    assert pi.compaction_settings()["enabled"] is False
    assert pi.argv("gen0")[:2] == ["/mnt/zt/disk4/runtimes/node-v24.21.0/bin/node",
                                   "/inputs/pi-extensions/director.mjs"]
    assert replace(pi, context=None).argv("gen0")[0] == "pi"


def test_context_socket_resume_ledger_and_archive(tmp_path):
    root = tmp_path / "state"
    run_dir = tmp_path / "run"
    private = root / run_dir.name
    private.mkdir(parents=True)
    sessions = run_dir / "work/.pi/sessions"
    sessions.mkdir(parents=True)
    now = [time.time()]
    deadline = now[0] + 1000
    state = dict(run_path=str(run_dir), run_id="run", session_id="s0", container_id="unchanged",
                 box_stopped=False, research_end=deadline, submission_end=deadline + 360)
    def persist(**kw):
        state.update(kw)
        write_object(private / "RUN.json", state)
    persist()
    budget = RequestBudget(private / "budget.db", "run", deadline, **run.fixture_budget())
    budget.settle(budget.reserve(2000, "local-probe"), 1700)
    budget.reserve(3000, "local-probe")
    before = budget.status()
    host = SimpleNamespace(clock=lambda: now[0], private=private, run=run_dir, actions={}, phase="research",
                           errors=Counter(), evals=SimpleNamespace(rows=lambda: [dict(id="e-inflight", state="running"),
                                                                                dict(id="e-failed", state="failed")]),
                           finish_requested=False, status=lambda: dict(budget=budget.status(), research_end=deadline,
                                                                       dev_champion={"id": "e-champ", "dev_score": 2}))
    host.dispatch = lambda op, data: Host.dispatch(host, op, data)
    runner = SimpleNamespace(host=host, state=state, persist=persist, _check_stop_or_deadline=lambda: False,
                             _safe_budget_terminal=lambda: budget.status()["terminal"])
    settings = dict(reset_context_tokens=100, reset_interval_sec=20)
    ctx = host.context = Context(runner, settings)
    def command(op, rid=None):
        return context_command(op, run_dir, root, rid)
    def call(op, **data):
        with socket.socket(socket.AF_UNIX) as client:
            client.connect(str(tmp_path / "host.sock"))
            client.sendall(json.dumps(dict(operation="context." + op, data=data)).encode() + b"\n")
            return json.loads(client.makefile().readline())
    def poll(sid, name, tokens, reason=None):
        return call("poll", session_id=sid, session_file="/work/.pi/sessions/" + name,
                    tokens=tokens, blocked_reason=reason)
    (sessions / "z_s0.jsonl").write_text('{"old":"sentinel"}\n' * 5001)
    (sessions / "z_foreign.jsonl").write_text("foreign")
    with serve(HostSocket(tmp_path / "host.sock", host)):
        assert poll("s0", "z_s0.jsonl", 50)["state"] == "idle"
        assert command("request", "r0")["ready"]
        command("cancel", "r0")
        assert command("request", "r0")["state"] == "cancelled"
        assert call("prepare", request_id="r0", session_id="s0")["state"] == "cancelled"
        now[0] += 21
        pending = poll("s0", "z_s0.jsonl", 105, "in_flight_bg_job")
        rid = pending["request_id"]
        assert not pending["ready"] and set(pending["reasons"]) == {"tokens", "interval"}
        assert command("request", "manual")["request_id"] == rid
        assert poll("s0", "z_s0.jsonl", None)["ready"]
        assert call("prepare", request_id=rid, session_id="s0")["state"] == "switching"
        with pytest.raises(ValueError):
            command("cancel", rid)
        data = dict(request_id=rid, session_id="s0", new_session_id="s1", new_session_file="/work/.pi/sessions/b_s1.jsonl")
        result = call("commit", **data)
        assert all(v in result["prompt"] for v in ("e-champ", "e-inflight", "e-failed"))
        assert "sentinel" not in result["prompt"]
        assert call("commit", **data)["generation"] == 1
        assert state["session_id"] == "s1"
        ctx = host.context = Context(runner, settings)
        assert ctx.current_file() is None
        (sessions / "a_s1.jsonl").write_text('{"new":1}\n')
        assert ctx.current_file().endswith("a_s1.jsonl")
        poll("s1", "a_s1.jsonl", 22)
        assert not poll("s0", "z_s0.jsonl", 101).get("ready")
        command("request", "r2")
        host.finish_requested = True
        assert call("prepare", session_id="s1", request_id="r2")["stop"]
    assert budget.status() == before and state["research_end"] == deadline and state["container_id"] == "unchanged"
    archive = tmp_path / "pi-session.jsonl"
    assert _collect_pi_sessions(run_dir / "work", archive, ctx.read()) == 5002
    rows = read_object(tmp_path / "session-index.json", "index")["generations"]
    assert [r["start_line"] for r in rows] == [1, 5002]
    assert archive.read_text().endswith('{"new":1}\n')
    (sessions / "a_s1.jsonl").unlink()
    with pytest.raises(ValueError, match="missing"):
        ctx.current_file()
    _collect_pi_sessions(run_dir / "work", archive, ctx.read())
    assert read_object(tmp_path / "session-index.json", "index")["generations"][1]["missing"]


def source_fixture(tmp_path, binding, rid="previous"):
    u = tmp_path / rid / "u-local"
    private = tmp_path / "state" / rid
    u.mkdir(parents=True)
    (private / "host").mkdir(parents=True)
    write_object(private / "RUN.json", dict(run_id=rid, run_path=str(u.parent), phase="sealed", writer_exited_at=1))
    write_object(private / "JUDGE.json", dict(task="kaggle", kaggle=asdict(binding.task)))
    write_object(u / "U_REPORT.json", dict(run_id=rid, lane="live", task="kaggle", semantic_ruler_id="r", status="ok"))
    src = dict(source_id="run:" + rid, parts=["delivery"])
    b = dict(source_id=src["source_id"], run_id=rid)
    profile = dict(target=dict(competition_or_board=binding.task.competition),
                   memory=dict(sources=[src], delivery_mode="best_selected"), memory_bindings=[b])
    args = SimpleNamespace(_profile=profile, state_root=private.parent, _startpoint_mode="warm",
                           _startpoint_path=None, dev_brief=None, tree=None)
    return args, private, u, b


@pytest.mark.parametrize("kind", ["direct_zip", "type_c"])
def test_attested_delivery_capture_and_drift(tmp_path, kind):
    if kind == "direct_zip":
        binding = fixture_direct_zip_binding(tmp_path)
        binding = replace(binding, task=replace(binding.task, t0_dev_score=1.0))
    else:
        binding = replace(fixture_task(tmp_path, kind=kind), locked_t0_dev_score=3.0)
    args, private, u, b = source_fixture(tmp_path, binding)
    work = tmp_path / "work"
    work.mkdir()
    seed = run.seed_work(binding.t0, work)
    (work / seed / "build.txt").write_text("new verified bytes")
    ruler = (binding.task.metric, binding.schema.document["fold"], binding.schema.document["seed"])
    cap = Artifacts(private / "host").capture(work, dict(artifact=seed, entry=binding.task.t0_entry), ruler, float("inf"))
    cid, ident = cap["id"], cap["identity"]
    (private / "host/eval").mkdir()
    write_object(private / "host/eval" / (cid + ".json"), dict(**cap, metric=ruler[0], fold=ruler[1], seed=ruler[2],
                 dev_score=2.0, delivery=dict(delivery_ready=True), state="scored"))
    b["delivery"] = dict(candidate_id=cid, dev_score=2.0, artifact_sha=ident["sha256"], entry_sha256=ident["entry_sha256"],
                         metric=binding.task.metric, direction=binding.lock.direction, ruler_id="r")
    promotion = dict(task="kaggle", lane="live", run_id="previous", allow_live_export=True, action="promote",
                     direction=binding.lock.direction, metric=binding.task.metric, semantic_ruler_id="r",
                     promoted_candidate=dict(**b["delivery"], public_lb_verified=True, public_lb_score=2.1))
    write_object(u / "T0_PROMOTION.json", promotion)
    write_object(u / "SEAL_RECEIPT.json", dict(verified=True, winner_id=cid, public_lb_score=2.1))
    write_object(private / "host/FINAL_SELECTION_RECEIPT.json", dict(refs=[cid], seats={cid: ident}))
    plan = memory.resolve(args, binding, None)
    assert plan.champion and plan.summary["delivery"]["source_id"] == "run:previous"
    new = tmp_path / "new"
    new.mkdir()
    seed = run.seed_work(plan.champion, new)
    t0 = Artifacts(tmp_path / "new-host").capture(new, dict(artifact=seed, entry=binding.task.t0_entry), ruler, float("inf"))
    memory.bind_champion(t0, plan.summary["delivery"])
    assert t0["dev_score"] == 2 and t0["verified_lb"] == 2.1
    if kind == "type_c":
        run._validate_resume_type_c_ruler(dict(t0=t0, evaluation_anchor={"t0_dev_score": 3}), 3)
    b["delivery"]["dev_score"] = 99
    assert not memory.resolve(args, binding, None).champion
    b["delivery"]["dev_score"] = 2
    (plan.champion / "build.txt").unlink()
    assert not memory.resolve(args, binding, None).champion
    write_object(private / "JUDGE.json", dict(task="kaggle", kaggle={**asdict(binding.task), "metric": "other"}))
    with pytest.raises(ValueError, match="metric"):
        memory.resolve(args, binding, None)


def test_explicit_clear_survives_profile_preflight_and_frozen_policy(tmp_path, monkeypatch):
    monkeypatch.setattr("integrations.gen2_ops.control_plane.current_host", lambda: "gpu16")
    binding = fixture_task(tmp_path, kind="type_c")
    binding.root.chmod(0o700)
    runtime = {"python": "3.11", "accelerator": "T4", "accelerator_count": 1,
               "submission_filename": "submission.csv", "memory_gib": 16, "disk_gib": 40, "wall_seconds": 3600}
    path = binding.root / "parity.json"
    rules = {**binding.task.type_c, "deployment_parity_receipt": path.name, "runtime": runtime}
    content = {**runtime, "competition": "contest", "internet": False, "verified": True,
               "kernel_ref": "fixture/parity", "kernel_version": 3, "first_batch_ok": True,
               "offline_wheels_verified": True, "sources": rules["approved_sources"],
               "peak_rss_gib": 5, "peak_disk_gib": 8, "estimated_full_seconds": 125,
               "working_output": "/kaggle/working/submission.csv"}
    write_object(path, content)
    lock = read_object(binding.lock.path, "fixture lock")
    lock["sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_object(binding.lock.path, lock)
    task = replace(binding.task, type_c=rules, env_root="/mnt/zt/local/runtimes/ml-py311-full",
                   auth_mode="subscription", pi_api="openai-responses", model_budget=run.fixture_budget(),
                   model="gen2-fixture", context_window=32000, readonly={"history": "/absent/history"})
    contract = tmp_path / "contract.json"
    write_object(contract, asdict(task))
    rules = tmp_path / "rules.md"
    rules.write_text("test rules")
    rules.chmod(0o600)
    cfg = _base_kaggle_profile(
        context=dict(auto_compact=False, reset_context_tokens=12000),
        target=dict(competition_or_board=task.competition, contract_path=str(contract),
                    platform_config_path=None, rules_path=str(rules)),
        startpoint=dict(mode="warm", startpoint_id="task:sample", isolate_cache=False),
        model_routing=dict(model=task.model),
        network_research={"l1_search": {"enabled": False}, "l2_egress": {"enabled": False}},
        submission=dict(enabled=False, accounts=[]), alt_worker=dict(enabled=False),
        post_run=dict(auto_u_local=False, update_tree_if_uncontested=False, save_assets=False),
        memory=dict(sources=[dict(source_id="run:a", parts=["tree"]), dict(source_id="run:b", parts=["tree"])]),
        memory_bindings=[dict(source_id="run:a"), dict(source_id="run:b")])
    cfg["memory"]["sources"].clear()
    cfg["memory_bindings"].clear()
    write_object(tmp_path / "profile.json", cfg)
    argv = ["--profile", str(tmp_path / "profile.json"), "--preflight-only",
            "--run-dir", str(tmp_path / "new"), "--state-root", str(tmp_path / "state")]
    _, args = run.parse_and_validate_args(argv)
    assert not getattr(args, "_profile_load_error", None), args._profile_load_error
    pf = run.preflight_only(args)
    assert pf["ok"], pf["errors"]
    assert pf["can_context_reset"] and pf["context"]["reset_context_tokens"] == 12000
    assert pf["resolved_policy"]["memory"]["sources"] == []
    assert pf["resolved_policy"]["readonly_mounts"] == {}
    assert "memory_bindings" not in pf["resolved_policy"]
    assert not any(m["kind"] in ("memory", "prior_notes") for m in pf["mounted_readonly_files"])
    plan = run._resolve_memory(args, binding)
    assert not plan.mounts and not plan.files and not plan.skills
    assert not (tmp_path / "new").exists()
    assert not (tmp_path / "state").exists()


def test_merge_validation_stage_and_drift(tmp_path):
    srcs, trees, refs = [], {}, []
    for rid in ("a", "b", "c"):
        srcs.append(dict(source_id=rid, parts=["tree" if rid != "b" else "brief"]))
        ref = dict(source_id=rid, tree_path=None)
        if rid != "b":
            src = tmp_path / rid / "TREE_NEXT.md"
            src.parent.mkdir()
            src.write_text("different text " + rid)
            trees[rid] = (src, "r")
            ref.update(tree_path=str(src), tree_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                       semantic_ruler_id="r")
        refs.append(ref)
    tree = tmp_path / "TREE.md"
    tree.write_text("[read](volumes/vol_001.md)")
    vol = tmp_path / "volumes/vol_001.md"
    vol.parent.mkdir()
    vol.write_text("different text a\ndifferent text c")
    manifest = dict(schema="memory-merge-manifest-v1", lane="live", task="kaggle", expected_ruler_id="r",
                    mode="merged_chunked", sources=refs, tree_file=tree.name, max_tree_bytes=1024,
                    tree_bytes=tree.stat().st_size, tree_sha256=hashlib.sha256(tree.read_bytes()).hexdigest(),
                    conflicts=[dict(entry_id="test")], volumes=[dict(path="volumes/vol_001.md",
                    bytes=vol.stat().st_size, sha256=hashlib.sha256(vol.read_bytes()).hexdigest())])
    manifest["manifest_digest_sha256"] = hashlib.sha256(json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    write_object(tmp_path / "MEMORY_MERGE_MANIFEST.json", manifest)
    result = verify_merged_memory(tree, srcs, trees, task="kaggle")
    assert result["conflict_count"] == 1
    memory.Memory(files=result["volumes"]).stage(tmp_path / "public")
    assert (tmp_path / "public/volumes/vol_001.md").read_bytes() == vol.read_bytes()
    with pytest.raises(ValueError):
        verify_merged_memory(tree, list(reversed(srcs)), trees, task="kaggle")
    vol.write_text("tampered")
    with pytest.raises(ValueError):
        verify_merged_memory(tree, srcs, trees, task="kaggle")


def test_inherited_t0_remains_floor_at_seal(tmp_path):
    from integrations.gen2_thin.runner import select
    from test_gen2_early_finish_v011 import _make_runner_env
    _, host, _, _, _, _, t0 = _make_runner_env(tmp_path, [])
    t0.update(dev_score=0.97, inherited_delivery={"dev_score": 0.97}, evaluation_anchor={"t0_dev_score": 0.7})
    assert select(host, t0, "kaggle")["refs"] == ["t0"]  # fixture candidate scores 0.9412


def test_live_director_in_one_offline_cpu_box(tmp_path):
    import os
    import subprocess
    from tests._gateway_fixture import fake_gateway
    from integrations.gen2_thin.runner import Runner
    from integrations.gen2_thin.platform import Submissions
    if os.getenv("RUN_357_CPU_BOX") != "1":
        pytest.skip("requires local gen2-dev:full, Pi 1.8.0 and Docker")
    work, private, sockets, scratch, public = [tmp_path / k for k in ("work", "state/" + tmp_path.name,
                                                                      "sockets", "scratch", "public-config")]
    for d in (work / ".pi/sessions", private / "host", sockets, scratch, public):
        d.mkdir(parents=True)
    deadline = time.time() + 80
    sid = "12345678-1234-4444-8555-111111111111"
    write_object(private / "RUN.json", dict(run_id=tmp_path.name, run_path=str(tmp_path), session_id=sid,
                 box_stopped=True, host="gpu16", phase="starting", research_end=deadline, submission_end=deadline + 60))
    prices = run.fixture_budget()
    # The telemetry exporter deliberately ignores the reserved gen2-fixture model.
    prices["pricing"]["model"] = "offline-context-probe"
    budget = RequestBudget(private / "budget.db", tmp_path.name, deadline, **prices)
    evals = SimpleNamespace(rows=lambda: [dict(id="e-test-queued", state="queued")])
    host = Host(tmp_path, private, evals, Submissions(private, evals, deadline, deadline + 60, fixture=True),
                SimpleNamespace(mounts=lambda: {}), deadline, 1, live=True, budget=budget,
                submission_end=deadline + 60, dr=SimpleNamespace(list_jobs=lambda: {"jobs": []}),
                gpu_runner=SimpleNamespace(list_jobs=lambda: {"jobs": []}))
    host.phase = "research"
    host.status()
    docker = run.Docker("gen2-dev:full")
    exts, paths = run.stage_extensions((*run.resolve_runtime_extensions(), run.PI_EXTENSIONS_DIR / "director.mjs"), tmp_path)
    pi = Pi(prices["pricing"]["model"], "openai-responses", 32000, 2048, thinking="off",
            extensions=paths[:-1], context=normalize_context({}))
    pi.configure(public, "GEN_ZERO_SENTINEL", write_gm_memo=False)
    args = SimpleNamespace(limits=run.Limits(cpus=2, memory_gib=4, shm_gib=1, pids=256))
    runner = Runner(host, docker, "kaggle", pi, sockets, lambda: True, args,
                    {"/inputs/gen2": public, "/inputs/pi-extensions": exts})
    runner.scratch = scratch
    relay = ModelRelay(sockets / "model.sock", SocketTransport(sockets / "upstream.sock"),
                       private / "model-relay.jsonl", budget=budget, session=sid, endpoint="/v1/responses",
                       cost_summary_path=tmp_path / "COST_SUMMARY.json", run_id=tmp_path.name, run_dir=tmp_path,
                       telemetry_export_dir=tmp_path / "telemetry")
    host.cost_relay = relay
    seen = []

    def requested():
        seen.append(host.container)
        if len(seen) <= 2:
            out = subprocess.check_output([run.sys.executable, "scripts/gen2_run.py", "--context-reset",
                "request", "--request-id", "req" + str(len(seen)), "--run-dir", str(tmp_path),
                "--state-root", str(private.parent)], text=True)
            assert json.loads(out)["state"] == "pending"
    steps = [("bash", {"command": "echo gen" + str(i) + " >> /work/once.txt"}) for i in range(2)]
    log_path = tmp_path / "fixture.log"
    try:
        with (serve(HostSocket(sockets / "host.sock", host)),
              serve(relay), fake_gateway(sockets / "upstream.sock", steps=steps, on_request=requested) as requests,
              log_path.open("wb") as log):
            runner.start("cpu", False, log)
            assert runner.proc.wait(timeout=70) == 0
            assert len(seen) == 3 and len(set(seen)) == 1
            assert "GEN_ZERO_SENTINEL" in json.dumps(requests[0])
            assert "GEN_ZERO_SENTINEL" not in json.dumps(requests[1:])
            assert "e-test-queued" in json.dumps(requests[1])
            assert "echo gen0" not in json.dumps(requests[1:])
            assert "echo gen1" not in json.dumps(requests[2])
            assert (work / "once.txt").read_text() == "gen0\ngen1\n"
            assert host.context.read()["generation"] == 2
            assert len(list((work / ".pi/sessions").rglob("*.jsonl"))) == 3
            assert host.deadline == deadline and budget.status()["requests"] == 3
            assert budget.status()["spent"] > 0 and budget.status()["reserved"] == 0
            summary = relay.cost_summary()
            assert (summary["input_tokens"], summary["output_tokens"], summary["cached_tokens"]) == (9, 6, 0)
            audit = [json.loads(row)["usage"] for row in (private / "model-relay.jsonl").read_text().splitlines()]
            assert [(r["input_tokens"], r["output_tokens"]) for r in audit] == [(3, 2)] * 3
            exported = tmp_path / "telemetry" / (tmp_path.name + ".jsonl")
            messages = [json.loads(line) for line in exported.read_text().splitlines()]
            usage = [m["message"]["usage"] for m in messages if m["type"] == "message"]
            assert [(x["input"], x["output"], x["cacheRead"], x["cacheWrite"]) for x in usage] == [(3, 2, 0, 0)] * 3
            committed = runner._find_session_file()
            assert committed.endswith(runner.state["session_id"] + ".jsonl")
            assert relay.session == runner.state["session_id"]
            # Simulate a restarted Host reading the same ledger and exact session.
            replacement = Runner(host, docker, "kaggle", pi, sockets, lambda: True, args, runner.mounts)
            assert replacement._find_session_file() == committed and replacement.state["research_end"] == deadline
    finally:
        if host.container:
            docker.stop(host.container)
            docker.remove(host.container)


def test_frozen_notes_and_resume_no_prior_reimport(tmp_path):
    binding = fixture_direct_zip_binding(tmp_path)
    args, private, u, b = source_fixture(tmp_path, binding)
    args._profile["memory"]["sources"][0]["parts"] = ["materials"]
    notes = u / "readonly_notes_bundle"
    notes.mkdir()
    (notes / "NOTES_REDACTED.md").write_text("v1")
    b["materials"] = [dict(mount="source-A", path=str(notes))]
    plan = memory.resolve(args, binding, None)
    args.run_dir = tmp_path / "new"
    target = plan.frozen_mounts(args.run_dir, resume=False)["/inputs/source-A"]
    assert target != notes and not (target.stat().st_mode & 0o222)
    (notes / "NOTES_REDACTED.md").write_text("v2")
    frozen = json.loads(json.dumps({**args._profile, "memory_summary": plan.summary}))
    restored = memory.restore(args, frozen)
    assert (restored.frozen_mounts(args.run_dir, resume=True)["/inputs/source-A"] / "NOTES_REDACTED.md").read_text() == "v1"
    b["materials"][0]["path"] = str(private)
    with pytest.raises(ValueError, match="resume selection drift"):
        memory.restore(args, frozen)
    with pytest.raises(ValueError, match="unregistered"):
        memory.resolve(args, binding, None)


def test_recover_uncommitted_switch_and_budget_stop(tmp_path):
    run_dir = tmp_path / "root"
    sessions = run_dir / "work/.pi/sessions"
    sessions.mkdir(parents=True)
    (sessions / "a_s0.jsonl").write_text("{}\n")
    private = tmp_path / "private"
    private.mkdir()
    host = SimpleNamespace(clock=time.time, private=private, run=run_dir, finish_requested=False,
                           phase="research", actions={})
    state = {"session_id": "s0"}
    runner = SimpleNamespace(host=host, state=state, persist=lambda **kw: state.update(kw),
                             _check_stop_or_deadline=lambda: None, _safe_budget_terminal=lambda: None)
    ctx = Context(runner, dict(reset_context_tokens=80))
    poll = dict(session_file="/work/.pi/sessions/a_s0.jsonl", session_id="s0", tokens=20)
    ctx.dispatch("context.poll", poll)
    request = ctx.dispatch("context.poll", dict(poll, tokens=100))
    ctx.dispatch("context.prepare", dict(session_id="s0", request_id=request["request_id"]))
    ctx.recover()
    assert ctx.status()["state"] == "failed" and ctx.current_file().endswith("a_s0.jsonl")
    runner._safe_budget_terminal = lambda: "budget_exhausted"
    assert ctx.dispatch("context.poll", poll)["stop"]


def test_merged_tree_stays_read_only_on_resume(tmp_path):
    merged = tmp_path / "TREE.md"
    cfg = _base_kaggle_profile(startpoint=dict(mode="resume", resume_run_dir=str(tmp_path / "run"),
        tree_enabled=True, tree_writeback_enabled=True, tree_path=str(merged)),
        memory=dict(sources=[dict(source_id="run:"+rid, parts=["tree"]) for rid in ("a", "b")]),
        memory_bindings=[dict(source_id="run:"+rid) for rid in ("a", "b")], memory_tree_path=str(merged),
        network_research={"l1_search": {"enabled": False}, "l2_egress": {"enabled": False}},
        submission=dict(enabled=False, accounts=[]), alt_worker=dict(enabled=False))
    write_object(tmp_path / "launch.json", cfg)
    _, args = run.parse_and_validate_args(["--profile", str(tmp_path / "launch.json")])
    assert args.tree == merged and args.tree_writeback is None
    assert run.resolve_launch_controls(args)["effective_tree_writeback"] is None


def test_item431_generations_current_pointer_freeze_lock_and_uniform_revocation(tmp_path):
    binding = fixture_task(tmp_path, kind="type_c")
    rid = "prev-gen-run"
    u = tmp_path / rid / "u-local"
    gen1 = u / "generations" / "att1-aaaaaaaaaaaaaaaa"
    gen2 = u / "generations" / "att1-bbbbbbbbbbbbbbbb"
    private = tmp_path / "state" / rid
    for g, ver in ((gen1, "v1"), (gen2, "v2")):
        (g / "readonly_notes_bundle").mkdir(parents=True)
        (g / "TREE_NEXT.md").write_text(f"# tree {ver}\n", encoding="utf-8")
        (g / "DEV_BRIEF_NEXT.md").write_text(f"# brief {ver}\n", encoding="utf-8")
        (g / "readonly_notes_bundle/NOTES_REDACTED.md").write_text(f"notes {ver}\n", encoding="utf-8")
        write_object(g / "U_REPORT.json", dict(run_id=rid, lane="live", task="kaggle", semantic_ruler_id="r1", status="ok"))
        write_object(g / "PUBLISH_META.json", dict(run_id=rid, competition=binding.task.competition, line="kaggle", sealed=True, publish_authorized=True))
    # Also place stale legacy flat files at root to prove corrupt CURRENT.json NEVER falls back to flat!
    (u / "TREE_NEXT.md").write_text("# stale legacy flat\n", encoding="utf-8")
    (u / "DEV_BRIEF_NEXT.md").write_text("# stale legacy brief\n", encoding="utf-8")
    write_object(u / "U_REPORT.json", dict(run_id=rid, lane="live", task="kaggle", semantic_ruler_id="r1", status="ok"))
    write_object(u / "PUBLISH_META.json", dict(run_id=rid, competition=binding.task.competition, line="kaggle", sealed=True, publish_authorized=True))
    write_object(u / "CURRENT.json", dict(schema="u-local-current-v1", generation_id="att1-aaaaaaaaaaaaaaaa", generation_rel="generations/att1-aaaaaaaaaaaaaaaa"))
    (private / "host").mkdir(parents=True)
    write_object(private / "RUN.json", dict(run_id=rid, run_path=str(u.parent), phase="sealed", writer_exited_at=1))
    write_object(private / "JUDGE.json", dict(task="kaggle", kaggle=asdict(binding.task)))

    def _make_args(parts, *, payload=gen1):
        b = dict(source_id="run:" + rid, run_id=rid)
        if "tree" in parts:
            b["tree_path"] = str(payload / "TREE_NEXT.md")
        if "brief" in parts:
            b["brief_path"] = str(payload / "DEV_BRIEF_NEXT.md")
        if "materials" in parts:
            b["materials"] = [dict(mount="source-A", path=str(payload / "readonly_notes_bundle"))]
        profile = dict(
            target=dict(competition_or_board=binding.task.competition),
            memory=dict(sources=[dict(source_id="run:" + rid, parts=list(parts))], delivery_mode="manual"),
            memory_bindings=[b],
        )
        return SimpleNamespace(
            _profile=profile, state_root=private.parent, _startpoint_mode="warm", _startpoint_path=None,
            dev_brief=(payload / "DEV_BRIEF_NEXT.md") if "brief" in parts else None,
            tree=(payload / "TREE_NEXT.md") if "tree" in parts else None,
            run_dir=tmp_path / "new-run",
        )

    # 1) Active generation resolves cleanly & freeze_lock succeeds when unchanged
    args = _make_args(["tree", "brief", "materials"])
    plan = memory.resolve(args, binding, None)
    assert len(plan.pinned_u_local_sources) == 1 and plan.pinned_u_local_sources[0]["generation_id"] == "att1-aaaaaaaaaaaaaaaa"
    with plan.freeze_lock():
        frozen_mounts = plan.frozen_mounts(args.run_dir, resume=False)
        assert (frozen_mounts["/inputs/source-A"] / "NOTES_REDACTED.md").read_text() == "notes v1\n"

    # 2) P0-2: generation switch between resolve() and freeze_lock() is rejected fail-closed!
    write_object(u / "CURRENT.json", dict(schema="u-local-current-v1", generation_id="att1-bbbbbbbbbbbbbbbb", generation_rel="generations/att1-bbbbbbbbbbbbbbbb"))
    with pytest.raises(ValueError, match="generation changed"):
        with plan.freeze_lock():
            pass
    # Frozen gen1 run continues unaffected while new resolve() sees gen2
    assert (args.run_dir / "memory-materials/source-A/NOTES_REDACTED.md").read_text() == "notes v1\n"
    plan2 = memory.resolve(_make_args(["tree", "brief", "materials"], payload=gen2), binding, None)

    # 3) P0-2: revocation arriving between resolve() and freeze_lock() is rejected fail-closed!
    write_object(u / "PUBLISH_STATE.json", dict(schema="post-run-publish-state-v1", revoked=True, tree_revoked=True, assets_revoked=True, pending_cancelled=True))
    with pytest.raises(ValueError, match="withdrawn source"):
        with plan2.freeze_lock():
            pass

    # 4) P0-3: uniform revocation semantics across brief/tree/materials/assets
    for part in ("brief", "tree", "materials"):
        with pytest.raises(ValueError, match="withdrawn source"):
            memory.resolve(_make_args([part], payload=gen2), binding, None)
    # tree_revoked only blocks tree; brief & materials stay allowed
    write_object(u / "PUBLISH_STATE.json", dict(schema="post-run-publish-state-v1", revoked=False, tree_revoked=True, assets_revoked=False, pending_cancelled=False))
    with pytest.raises(ValueError, match="withdrawn source"):
        memory.resolve(_make_args(["tree"], payload=gen2), binding, None)
    assert memory.resolve(_make_args(["brief", "materials"], payload=gen2), binding, None).summary["mode"] == "explicit"
    # assets_revoked only blocks delivery/assets; brief, tree, materials stay allowed
    write_object(u / "PUBLISH_STATE.json", dict(schema="post-run-publish-state-v1", revoked=False, tree_revoked=False, assets_revoked=True, pending_cancelled=False))
    assert memory.resolve(_make_args(["tree", "brief", "materials"], payload=gen2), binding, None).summary["mode"] == "explicit"
    with pytest.raises(ValueError, match="withdrawn source"):
        memory.resolve(_make_args(["delivery"], payload=gen2), binding, None)
    (u / "PUBLISH_STATE.json").unlink()

    # 5) P1-1: corrupt CURRENT.json fails closed and NEVER falls back to legacy flat files!
    (u / "CURRENT.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError):
        memory.resolve(_make_args(["brief"], payload=u), binding, None)
    # Only when CURRENT.json is genuinely absent is legacy flat read-only allowed
    (u / "CURRENT.json").unlink()
    assert memory.resolve(_make_args(["tree", "brief"], payload=u), binding, None).summary["mode"] == "explicit"

    # 6) Legacy --tree prior_notes is frozen locally (no live mount) & honors generations
    write_object(u / "CURRENT.json", dict(schema="u-local-current-v1", generation_id="att1-bbbbbbbbbbbbbbbb", generation_rel="generations/att1-bbbbbbbbbbbbbbbb"))
    frozen_pn = memory.freeze_legacy_prior_notes(gen2 / "TREE_NEXT.md", tmp_path / "legacy-run", resume=False)
    assert frozen_pn == tmp_path / "legacy-run/memory-materials/prior-notes"
    assert (frozen_pn / "NOTES_REDACTED.md").read_text() == "notes v2\n"
