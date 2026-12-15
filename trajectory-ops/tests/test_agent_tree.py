from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import stat
import sys
import time

import pytest

from trajectory_ops.agent_tree import agent_redaction_context, assemble_agent_tree, load_prior_tree, verify_agent_tree
from trajectory_ops.cli import main as cli_main
from trajectory_ops.redactor import ChainRedactionContext
from trajectory_ops.u_local import run_u_local

from tests._helpers import u_local_payload_dir as _u_payload
from tests.test_u_local_g5_g6 import _build_synthetic_kaggle_run


@pytest.fixture
def agent_run(tmp_path: Path, monkeypatch):
    state, run_id, _, _ = _build_synthetic_kaggle_run(tmp_path)
    run_path = tmp_path / "runs" / run_id
    trajectory = run_path / "trajectory"
    (trajectory / "candidate_diffs").mkdir(parents=True)
    (trajectory / "NOTES.md").write_text("- 局部测量 0.73192，误差下降 2.5%。\n", encoding="utf-8")
    (trajectory / "FALSIFIED.md").write_text("- 新模型未准入，HTTP 403。\n", encoding="utf-8")
    (trajectory / "candidate_diffs/candidate.diff").write_text(
        "--- a/solver.py\n+++ b/solver.py\n+build_features()\n", encoding="utf-8",
    )
    (run_path / "public-config").mkdir()
    frozen = run_path / "public-config/TREE.md"
    frozen.write_text("# 上轮留下的可重复边界\n", encoding="utf-8")
    frozen.chmod(stat.S_IRUSR)
    agent = tmp_path / "fake_agent.py"
    agent.write_text(
        """
import os, stat, sys
from pathlib import Path

root = Path.cwd()
required = [
    "TREE.md", "T0_PROMOTION.json", "CERTS.jsonl", "SEAL_RECEIPT.json",
    "readonly_notes_bundle/NOTES_REDACTED.md", "readonly_notes_bundle/FALSIFIED_REDACTED.md",
    "readonly_notes_bundle/diffs_redacted",
]
assert root.name == "inputs" and not root.stat().st_mode & stat.S_IWUSR
for name in required:
    p = root / name
    assert p.exists() and not p.stat().st_mode & stat.S_IWUSR
prompt = sys.stdin.read()
assert "局部测量 0.73192" in prompt and "上轮留下的可重复边界" in prompt
settlement = prompt.split("## 本轮宿主机结算\\n", 1)[1].split("\\n\\n", 1)[0]
body = os.environ.get("FIXTURE_AGENT_BODY", "- 局部测量 0.73192，误差下降 2.5%（NOTES_REDACTED.md#L1）。")
Path(sys.argv[1]).write_text("# 技术经验树\\n\\n## 本轮宿主机结算\\n" + settlement + "\\n\\n" + body + "\\n", encoding="utf-8")
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(agent), "{last_message_path}"]))
    return state, run_id, frozen


def test_u_local_agent_uses_env_and_keeps_local_numbers(tmp_path, monkeypatch, capsys, agent_run):
    state, run_id, frozen = agent_run
    out = tmp_path / "u-local"
    for owner in (frozen.parents[1], state / run_id / "host"):
        closeout = owner / "FINAL_CLOSEOUT.json"
        doc = json.loads(closeout.read_text())
        doc["winner_dev_score"] = 0.91
        closeout.write_text(json.dumps(doc))
        delivery = owner / "DELIVERY.json"
        doc_delivery = json.loads(delivery.read_text())
        doc_delivery["closeout"] = doc
        delivery.write_text(json.dumps(doc_delivery))
    monkeypatch.setenv("TRAJECTORY_OPS_TECH_MEMORY_MODE", "agent")
    args = ["u-local", "--run-id", run_id, "--lane", "live", "--state-root", str(state), "--output-dir", str(out)]
    assert cli_main(args) == 0
    report = json.loads(capsys.readouterr().out)
    tree = (_u_payload(out) / "TREE_NEXT.md").read_text(encoding="utf-8")
    verification = report["agent_tree_verification"]
    assert report["status"] == "ok"
    assert report["tech_memory_summary"]["mode_effective"] == "agent"
    assert report["tech_memory_summary"]["prior_tree_source"] == "public-config/TREE.md"
    assert verification["ok"] and all(verification[gate]["ok"] for gate in ("g2", "g5", "authority"))
    assert hashlib.sha256(tree.encode()).hexdigest() == verification["tree_sha256"]
    assert "局部测量 0.73192，误差下降 2.5%（NOTES_REDACTED.md#L1）" in tree
    assert "晋升宿主机核验候选" in tree
    assert "锁箱主分 0.85" in tree and "0.91" not in tree
    assert "本轮封箱候选已核验公榜分 0.84" in tree
    assert frozen.read_text(encoding="utf-8") == "# 上轮留下的可重复边界\n"
    assert not frozen.stat().st_mode & stat.S_IWUSR

    assert cli_main([*args, "--tech-memory-mode", "off"]) == 0
    assert json.loads(capsys.readouterr().out)["tech_memory_summary"]["mode_effective"] == "off"


@pytest.mark.parametrize(
    ("body", "reason", "gate"),
    [
        ("/home/zengzhitao/.local/state/cache", "agent_g2_rejected", "g2"),
        ("下一轮应该先测。建议**先试**。Priority 1", "agent_g5_rejected", "g5"),
        ("本轮公开榜为 **.93**。", "agent_authority_rejected", "authority"),
        ("过长" * 7000, "agent_tree_too_large", None),
    ],
)
def test_u_local_agent_rejects_bad_tree_and_publishes_host_facts(tmp_path, monkeypatch, agent_run, body, reason, gate):
    state, run_id, _ = agent_run
    monkeypatch.setenv("FIXTURE_AGENT_BODY", body)
    out = tmp_path / "u-local"
    report = run_u_local(run_id, output_dir=out, state_root=state, expected_lane="live", tech_memory_mode="agent")
    assert report["status"] == "degraded"
    assert report["tech_memory_summary"]["fallback_reason_code"] == reason
    assert report["g2_dual_scan_verification"]["ok"]
    out_p = _u_payload(out)
    assert "宿主机摘要" in (out_p / "TREE_NEXT.md").read_text(encoding="utf-8")
    assert body not in (out_p / "TREE_NEXT.md").read_text(encoding="utf-8")
    assert "上轮宿主机权威结算单" in (out_p / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8")
    assert json.loads((out_p / "T0_PROMOTION.json").read_text())["action"] == "promote"
    if gate is not None:
        assert not report["agent_tree_verification"][gate]["ok"]
    else:
        assert report["agent_tree_verification"]["size_bytes"] > 12_288


@pytest.mark.parametrize(
    ("body", "expected_err", "gate"),
    [
        ("/mnt/zt/disk4/judge-cache", "agent_g2_rejected", "g2"),
        ("主账号zhitaoz", "agent_g2_rejected", "g2"),
        ("锁箱真值：[0,1,0]", "agent_g2_rejected", "g2"),
        ("token: sk-test_only4242fakeapikey", "agent_g2_rejected", "g2"),
        ("Public LB was 0.93.", "agent_authority_rejected", "authority"),
        ("原 T0 的 dev_score = 0.85", "agent_authority_rejected", "authority"),
        ("候选锁箱主分 0.80", "agent_authority_rejected", "authority"),
    ],
)
def test_verify_agent_tree_vectors_in_process(body: str, expected_err: str, gate: str) -> None:
    settlement = "## 本轮宿主机结算\n- 轮次 `r1`，标尺 `auc`。"
    assembled, err = assemble_agent_tree(f"# 树\n\n- {body}\n", settlement=settlement)
    assert err is None and assembled is not None
    v_err, v_rep = verify_agent_tree(
        assembled,
        settlement=settlement,
        context=agent_redaction_context(ChainRedactionContext(lane="live", lane_salt="vec-salt-1234", chain_root="vec-test")),
    )
    assert v_err == expected_err and not v_rep[gate]["ok"]


def test_u_local_agent_timeout_kills_descendant_and_preserves_host_output(tmp_path, monkeypatch, agent_run):
    state, run_id, _ = agent_run
    child_pid = tmp_path / "child.pid"
    script = tmp_path / "timeout_agent.py"
    script.write_text(
        "import subprocess, sys, time\nfrom pathlib import Path\n"
        "sys.stdin.read()\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(90)'])\n"
        "Path(sys.argv[1]).write_text(str(child.pid))\n"
        "time.sleep(90)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(script), str(child_pid)]))
    out = tmp_path / "u-local"
    started = time.monotonic()
    report = run_u_local(run_id, output_dir=out, state_root=state, tech_memory_mode="agent", agent_timeout_sec=0.5)
    assert time.monotonic() - started < 5
    assert report["status"] == "degraded"
    assert report["tech_memory_summary"]["fallback_reason_code"] == "agent_timeout"
    assert (_u_payload(out) / "DEV_BRIEF_NEXT.md").is_file()
    stat_file = Path("/proc") / child_pid.read_text() / "stat"
    # An orphan may wait for PID 1 to reap its zombie, but must cease running.
    for _ in range(40):
        try:
            if stat_file.read_text().split(") ", 1)[1].startswith("Z"):
                break
        except FileNotFoundError:
            break
        time.sleep(0.025)
    else:
        pytest.fail("Agent descendant survived the hard timeout")


def test_research_agent_excludes_unbound_tree_and_live_precedent(tmp_path):
    source = tmp_path / "research-source"
    (source / "public-config").mkdir(parents=True)
    (source / "public-config/TREE.md").write_text("# Unbound launch history\n")
    prior = tmp_path / "prior"
    prior.mkdir()
    (prior / "U_REPORT.json").write_text(json.dumps({"lane": "live", "task": "kaggle", "status": "ok"}))
    (prior / "TREE_NEXT.md").write_text("# Live precedent\n")
    context = ChainRedactionContext(lane="research_dev", lane_salt="test-research", chain_root="fixture")
    assert load_prior_tree(
        run_path=source, task="rsi_research", state_root=tmp_path / "state", prior_dirs=[prior],
        allowed_prior_roots=(tmp_path,), context=context,
    ) == (None, None)
    assert not (tmp_path / ".prior.publish.lock").exists()


def test_agent_mode_runs_without_note_synthesizer_and_skips_prior_handoff_loader(tmp_path, monkeypatch, agent_run):
    """Plan 4B (PR 4B-1/4B-2): agent mode depends only on note_bundle and never imports note_synthesizer."""
    import trajectory_ops.note_synthesizer as ns_mod

    state, run_id, _ = agent_run
    prior = tmp_path / "prior_u_local"
    prior.mkdir()
    (prior / "U_REPORT.json").write_text(
        json.dumps({"lane": "live", "task": "kaggle", "status": "ok", "run_id": "prior-run"}),
        encoding="utf-8",
    )
    (prior / "TREE_NEXT.md").write_text("# Prior Verified Tree\n", encoding="utf-8")

    # 1. Poison _load_prior_handoff_items AND block note_synthesizer module lookup in sys.modules
    def _must_not_call(*args, **kwargs):
        raise AssertionError("_load_prior_handoff_items must never be called in agent mode")

    monkeypatch.setattr(ns_mod, "_load_prior_handoff_items", _must_not_call)
    monkeypatch.setitem(sys.modules, "trajectory_ops.note_synthesizer", None)

    out = tmp_path / "u-local-isolated"
    report = run_u_local(
        run_id,
        output_dir=out,
        state_root=state,
        expected_lane="live",
        tech_memory_mode="agent",
        prior_u_local_dirs=[prior],
        allowed_prior_roots=[tmp_path],
    )
    assert report["status"] == "ok"
    assert report["tech_memory_summary"]["mode_effective"] == "agent"
    assert report["agent_tree_verification"]["ok"] is True


def test_prepare_redacted_note_inputs_load_prior_tech_memory_false_skips_loader(tmp_path):
    """prepare_redacted_note_inputs(..., load_prior_tech_memory=False) must skip legacy prior handoff loading."""
    from trajectory_ops.note_bundle import prepare_redacted_note_inputs

    run_root = tmp_path / "run_x"
    (run_root / "trajectory").mkdir(parents=True)
    (run_root / "trajectory/NOTES.md").write_text("# Notes\n- clean fact\n", encoding="utf-8")
    prior = tmp_path / "prior_u_local"
    prior.mkdir()
    called = False

    def _boom(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("prior_handoff_loader should not be invoked when load_prior_tech_memory=False")

    ctx = ChainRedactionContext(lane="live", lane_salt="test-note-bundle", chain_root="run-x")
    res = prepare_redacted_note_inputs(
        run_id="run-x",
        lane="live",
        task="kaggle",
        run_path=run_root,
        current_ruler_id="ruler-v1-test",
        eval_rows_by_id={},
        falsified_certs=[],
        context=ctx,
        prior_u_local_dirs=[prior],
        allowed_prior_roots=(tmp_path,),
        load_prior_tech_memory=False,
        prior_handoff_loader=_boom,
    )
    assert called is False
    assert res.notes_present is True
    assert res.prior_dead_ends == []
    assert res.prior_unverified_hypotheses == []
    assert res.prior_sources_loaded == []


def test_agent_redaction_context_exception_triggers_host_only_fallback_with_g2_scan(tmp_path, monkeypatch, agent_run):
    """If resolve_deny_list() raises inside agent_redaction_context, fall back cleanly while preserving mandatory G2 scans."""
    state, run_id, _ = agent_run
    orig_resolve = ChainRedactionContext.resolve_deny_list
    notes_calls = 0

    def _flaky_resolve(self):
        nonlocal notes_calls
        if self.chain_root == f"notes-{run_id}":
            notes_calls += 1
            if notes_calls == 1:
                raise OSError("transient deny list failure")
        return orig_resolve(self)

    monkeypatch.setattr(ChainRedactionContext, "resolve_deny_list", _flaky_resolve)
    out = tmp_path / "u-local-deny-fallback"
    report = run_u_local(
        run_id,
        output_dir=out,
        state_root=state,
        expected_lane="live",
        tech_memory_mode="agent",
    )
    assert notes_calls >= 2  # First notes-* call raised in agent_redaction_context; subsequent mandatory G2 scans ran
    assert report["status"] == "degraded"
    assert "tech_memory_pipeline_exception_fallback_host_only" in str(report["degraded_reason"])
    assert report["tech_memory_summary"]["mode_effective"] == "fallback_host_only"
    assert report["tech_memory_summary"]["fallback_used"] is True
    assert report["g2_dual_scan_verification"]["ok"] is True
    out_p = _u_payload(out)
    assert (out_p / "DEV_BRIEF_NEXT.md").is_file()
    assert (out_p / "T0_PROMOTION.json").is_file()
    assert "宿主机摘要" in (out_p / "TREE_NEXT.md").read_text(encoding="utf-8")
