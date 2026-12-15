"""Item #189 tests: A0-1 authorization & status, A0-2 select() fix, Pillar 3 terminal inbox push, Pillar 4 platform_wait."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import pytest

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "integrations")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from integrations.gen2_thin import cli as gen2_cli
from integrations.gen2_thin._host import read_object, write_object
from integrations.gen2_thin.board_adapter import _effective_status, parse_gen2_run
from integrations.gen2_thin.executor import Pi, opening
from integrations.gen2_thin.inbox import InboxStore, append_note, ensure_inbox_dir
from integrations.gen2_thin.platform import Submissions, closeout_platform
from integrations.gen2_thin.profile import parse_profile
from integrations.gen2_thin.runner import Runner, select
from integrations.gen2_thin.service import Host, is_platform_job_active, is_platform_job_terminal
import scripts.gen2_run as gen2_run


def _make_stub_evals(rows=None):
    data = list(rows or [])
    closed = {"flag": False}

    class _StubEvals:
        events = []

        def rows(self):
            return list(data)

        def status(self, cid):
            for r in data:
                if r.get("id") == cid:
                    return r
            raise ValueError(f"unknown candidate {cid}")

        def stop_intake(self):
            pass

        def close(self):
            closed["flag"] = True

    ev = _StubEvals()
    ev.data = data
    ev.closed_ref = closed
    return ev


def _make_stub_gpu_runner(jobs=None):
    job_list = list(jobs or [])
    closed = {"flag": False}

    class _StubGpuRunner:
        enabled = True

        def list_jobs(self):
            return {"ok": True, "jobs": list(job_list)}

        def close(self):
            closed["flag"] = True

    gr = _StubGpuRunner()
    gr.job_list = job_list
    gr.closed_ref = closed
    return gr


def _make_stub_submit(jobs=None, *, mid_allowed=True, final_allowed=False, account_order=("maqiancheng93",),
                      reserve_final=1, type_c_preview_submits=True, public_results_map=None):
    state = {"jobs": list(jobs or []), "public": dict(public_results_map or {})}

    class _StubBridge:
        def public_results(self):
            return dict(state["public"])

    class _StubSubmit:
        bridge = _StubBridge() if mid_allowed else None
        fixture = False

        def status(self):
            return {
                "jobs": list(state["jobs"]),
                "mid_allowed": mid_allowed,
                "final_allowed": final_allowed,
                "account_order": list(account_order),
                "reserve_final": reserve_final,
                "type_c_preview_submits": type_c_preview_submits,
                "final_confirmation": [],
                "consumer_error": None,
                "circuit_breaker": {"open": False, "reason": None, "ts_utc": None, "submission_id": None},
            }

        def circuit_breaker(self):
            return {"open": False, "reason": None, "ts_utc": None, "submission_id": None}

    sub = _StubSubmit()
    sub.state = state
    return sub


# ---------------------------------------------------------------------------
# 1. A0-1: OPENING.md rendering & Host.status() structured platform fields
# ---------------------------------------------------------------------------


def test_a0_1_opening_and_host_status_frozen_platform_policy(tmp_path):
    run_dir = tmp_path / "run_a0_1"
    priv_dir = tmp_path / "priv_a0_1"
    (run_dir / "work").mkdir(parents=True)
    priv_dir.mkdir(parents=True)
    ensure_inbox_dir(run_dir)
    now = 1_800_000_000.0
    research_end = now + 28800.0
    submission_end = now + 32400.0

    # Shared frozen policy for Type C with MID enabled, FINAL requiring approval
    task_stub = SimpleNamespace(
        type="type_c",
        accounts=SimpleNamespace(selected_account="maqiancheng93", reserve_final=1),
    )
    pol_enabled = gen2_run._build_platform_policy(
        has_platform=True,
        task=task_stub,
        account_order=["maqiancheng93"],
        allow_test_account_final=False,
        research_end=research_end,
        submission_end=submission_end,
    )
    assert pol_enabled == {
        "mid_allowed": True,
        "final_allowed": False,
        "account_order": ["maqiancheng93"],
        "reserve_final": 1,
        "research_end": research_end,
        "submission_end": submission_end,
        "type_c_preview_submits": True,
    }

    # OPENING.md enabled (Type C)
    open_on = gen2_run.render_run_opening(
        rules="# Competition Rules\n- Zero NIST.",
        deadline=research_end,
        has_tree=False,
        has_platform=True,
        artifact="candidate",
        entry="run.ipynb",
        early_finish="deny",
        platform_policy=pol_enabled,
    )
    assert "MID 已授权" in open_on
    assert "maqiancheng93" in open_on
    assert "reserve_final=1" in open_on
    assert "FINAL 需另批" in open_on
    assert "Type C" in open_on and "preview-only" in open_on
    assert "过本地交付门禁即可发 1 笔" in open_on
    assert "拿到云端回执后方可宣称全链交付" in open_on
    assert "rsi submit --candidate <eval_id> --kind mid" in open_on
    assert "rsi wait-platform" in open_on
    assert "early_finish=deny" in open_on
    assert "rsi finish" not in open_on

    # OPENING.md disabled
    pol_disabled = gen2_run._build_platform_policy(
        has_platform=False,
        task=task_stub,
        account_order=[],
        allow_test_account_final=False,
        research_end=research_end,
        submission_end=submission_end,
    )
    assert pol_disabled["mid_allowed"] is False
    assert pol_disabled["final_allowed"] is False
    assert pol_disabled["account_order"] == []
    assert pol_disabled["reserve_final"] == 0
    open_off = gen2_run.render_run_opening(
        rules="# Competition Rules\nUse `rsi submit --candidate x --kind mid`.",
        deadline=research_end,
        has_tree=False,
        has_platform=False,
        artifact="candidate",
        entry="run.ipynb",
        early_finish="deny",
        platform_policy=pol_disabled,
    )
    assert "本场禁止线上平台提交" in open_off
    assert "MID 已授权" not in open_off
    assert "rsi submit" not in open_off
    assert "rsi wait-platform" not in open_off

    # Host.status() exposes exact frozen fields
    evals = _make_stub_evals()
    submit = _make_stub_submit(mid_allowed=True)
    host = Host(
        run_dir,
        priv_dir,
        evals,
        submit,
        SimpleNamespace(mounts=lambda: {}),
        research_end,
        1,
        submission_end=submission_end,
        clock=lambda: now,
        early_finish="deny",
        platform_policy=pol_enabled,
        gpu_runner=_make_stub_gpu_runner(),
    )
    st = host.status()
    assert st["early_finish"] == "deny"
    subs = st["submissions"]
    assert subs["mid_allowed"] is True
    assert subs["final_allowed"] is False
    assert subs["account_order"] == ["maqiancheng93"]
    assert subs["reserve_final"] == 1
    assert subs["research_end"] == research_end
    assert subs["submission_end"] == submission_end
    assert subs["type_c_preview_submits"] is True
    assert st["platform_wait"]["max_waits"] == 1
    assert st["platform_wait"]["remaining_waits"] == 1

    # Disabled Host.status()
    host_off = Host(
        run_dir,
        priv_dir,
        evals,
        _make_stub_submit(mid_allowed=False, account_order=(), reserve_final=0, type_c_preview_submits=False),
        SimpleNamespace(mounts=lambda: {}),
        research_end,
        1,
        submission_end=submission_end,
        clock=lambda: now,
        early_finish="deny",
        platform_policy=pol_disabled,
        gpu_runner=_make_stub_gpu_runner(),
    )
    subs_off = host_off.status()["submissions"]
    assert subs_off["mid_allowed"] is False
    assert subs_off["final_allowed"] is False
    assert subs_off["account_order"] == []
    assert subs_off["reserve_final"] == 0


# ---------------------------------------------------------------------------
# 2. A0-2: select() fixes 969e bug (#3 verified 0.271 must never beat #1 PENDING)
# ---------------------------------------------------------------------------


def test_a0_2_select_reproduces_969e_and_t0_verified_lb_veto(tmp_path):
    priv = tmp_path / "priv"
    run_dir = tmp_path / "run"
    (priv / "host").mkdir(parents=True)
    run_dir.mkdir(parents=True)

    t0 = {
        "id": "t0-10p-gold-v1",
        "dev_score": 0.391568705,
        "identity": {"sha256": "sha-t0"},
        "delivery": {"baseline": "frozen_t0"},
    }
    cand_1 = {
        "id": "cand-1",
        "state": "scored",
        "dev_score": 0.497387583,
        "identity": {"sha256": "sha-1"},
        "delivery": {"delivery_ready": True},
    }
    cand_3 = {
        "id": "cand-3",
        "state": "scored",
        "dev_score": 0.465514268,
        "identity": {"sha256": "sha-3"},
        "delivery": {"delivery_ready": True},
    }
    cand_4a = {
        "id": "cand-4a",
        "state": "scored",
        "dev_score": 0.458964639,
        "identity": {"sha256": "sha-4a"},
        "delivery": {"delivery_ready": True},
    }
    public_969e = {
        "cand-3": {"public_lb_verified": {"score": 0.271, "ref": "59582141"}, "public_lb_pending": []},
        "cand-4a": {"public_lb_verified": {"score": 0.267, "ref": "59582654"}, "public_lb_pending": []},
        "cand-1": {"public_lb_verified": None, "public_lb_pending": [{"id": "j1", "ref": "59582676", "phase": "score_wait"}]},
    }
    host = SimpleNamespace(
        run=run_dir,
        private=priv,
        direction=1,
        evals=SimpleNamespace(rows=lambda: [cand_3, cand_4a, cand_1]),
        public_scores=lambda: public_969e,
    )

    # Case 1: 969e exact scenario without t0_verified_lb -> #1 (PENDING, dev=0.4974) MUST take Seat 1, never #3 (LB=0.271)!
    seal = select(host, t0, "kaggle", top_k=2)
    assert seal["refs"] == ["cand-1", "cand-3"]
    assert seal["reason"] == "best_delivery_checked_development"
    assert seal["beats_t0"] is True
    assert seal["vetoed_candidates"] == []

    # Case 2: With t0_verified_lb=0.529, #3 (LB=0.271) and #4A (LB=0.267) are vetoed/demoted behind #1 and T0!
    seal_veto = select(host, t0, "kaggle", top_k=2, t0_verified_lb=0.529)
    assert seal_veto["refs"] == ["cand-1", "t0-10p-gold-v1"]
    veto_ids = {v["candidate_id"] for v in seal_veto["vetoed_candidates"]}
    assert veto_ids == {"cand-3", "cand-4a"}
    assert all(v["reason"] == "below_t0_verified_lb" for v in seal_veto["vetoed_candidates"])

    # Case 3: Even if #3 had HIGHER dev than #1, t0_verified_lb=0.529 still demotes #3 and gives Seat 1 to #1!
    cand_3_inflated = {**cand_3, "dev_score": 0.550}
    host_inflated = SimpleNamespace(
        run=run_dir,
        private=priv,
        direction=1,
        evals=SimpleNamespace(rows=lambda: [cand_3_inflated, cand_1]),
        public_scores=lambda: public_969e,
    )
    seal_inf = select(host_inflated, t0, "kaggle", top_k=2, t0_verified_lb=0.529)
    assert seal_inf["refs"][0] == "cand-1"
    assert seal_inf["refs"][1] == "t0-10p-gold-v1"
    assert seal_inf["vetoed_candidates"][0]["candidate_id"] == "cand-3"

    # Case 4: Only vetoed candidates exist -> falls back to T0 (never lets vetoed candidate take Seat 1)
    host_only_bad = SimpleNamespace(
        run=run_dir,
        private=priv,
        direction=1,
        evals=SimpleNamespace(rows=lambda: [cand_3, cand_4a]),
        public_scores=lambda: public_969e,
    )
    seal_fb = select(host_only_bad, t0, "kaggle", top_k=2, t0_verified_lb=0.529)
    assert seal_fb["refs"] == ["t0-10p-gold-v1"]
    assert seal_fb["is_t0_fallback"] is True
    assert seal_fb["beats_t0"] is False
    assert seal_fb["reason"] == "t0_fallback_candidates_vetoed"
    assert {v["candidate_id"] for v in seal_fb["vetoed_candidates"]} == {"cand-3", "cand-4a"}


def test_a0_2_select_dedup_across_non_vetoed_t0_and_degraded_vetoed_slots(tmp_path):
    priv = tmp_path / "priv-dedup"
    (priv / "host").mkdir(parents=True)
    rows = [
        {"id": "c1", "state": "scored", "dev_score": 0.90, "delivery": {"passed": True}, "identity": {"sha256": "sha_top"}},
        {"id": "c1_dup", "state": "scored", "dev_score": 0.89, "delivery": {"passed": True}, "identity": {"sha256": "sha_top"}},
        {"id": "v1_dup", "state": "scored", "dev_score": 0.88, "delivery": {"passed": True}, "identity": {"sha256": "sha_t0"}},
        {"id": "v2_keep", "state": "scored", "dev_score": 0.87, "delivery": {"passed": True}, "identity": {"sha256": "sha_veto"}},
    ]
    host = SimpleNamespace(
        private=priv,
        run=tmp_path / "run-dedup",
        direction=1,
        task_type="csv",
        evals=SimpleNamespace(rows=lambda: rows),
        public_scores=lambda: {
            "v1_dup": {"public_lb_verified": {"score": 0.70}},
            "v2_keep": {"public_lb_verified": {"score": 0.71}},
        },
    )
    t0 = {"id": "t0", "dev_score": 0.80, "verified_lb": 0.80, "identity": {"sha256": "sha_t0"}}
    receipt = select(host, t0, "kaggle", top_k=3)
    assert receipt["refs"] == ["c1", "t0", "v2_keep"]
    assert receipt["artifact_sha256s"] == {"c1": "sha_top", "t0": "sha_t0", "v2_keep": "sha_veto"}
    dup_pairs = [(d["candidate_id"], d["duplicate_of"]) for d in receipt["deduplicated_candidates"]]
    assert dup_pairs == [("c1_dup", "c1"), ("v1_dup", "t0")]
    assert [v["candidate_id"] for v in receipt["vetoed_candidates"]] == ["v1_dup", "v2_keep"]


# ---------------------------------------------------------------------------
# 3. Pillar 3: Platform terminal score/failure/timeout idempotently pushed to inbox
# ---------------------------------------------------------------------------


def test_pillar3_terminal_platform_result_pushed_to_inbox_idempotently(tmp_path):
    run_dir = tmp_path / "run_p3"
    priv_dir = tmp_path / "priv_p3"
    (run_dir / "work").mkdir(parents=True)
    priv_dir.mkdir(parents=True)
    ensure_inbox_dir(run_dir)
    now = [1_800_000_000.0]

    outbox_items = [
        {"id": "job-1", "candidate_id": "cand-1", "account": "maqiancheng93", "action": "mid", "phase": "queued"},
        {"id": "job-2", "candidate_id": "cand-2", "account": "maqiancheng93", "action": "mid", "phase": "kernel_wait"},
        {"id": "job-3", "candidate_id": "cand-3", "account": "maqiancheng93", "action": "mid", "phase": "score_wait", "ref": "59582676"},
    ]

    class _FakeBridge:
        def __init__(self):
            self.host = priv_dir / "host"
            self.host.mkdir(parents=True, exist_ok=True)
            self.policy = SimpleNamespace(selected_account="maqiancheng93", reserve_final=1, accounts={"maqiancheng93": "test"})
            self.task = SimpleNamespace(type="type_c", metric="mrr")
            self.write_blocked = None

        def tick(self, *, readonly=False):
            pass

        def submission_status(self):
            return {"items": [dict(x) for x in outbox_items]}

        def public_results(self):
            return {}

    bridge = _FakeBridge()
    evals = _make_stub_evals()
    subs = Submissions(
        priv_dir,
        evals,
        now[0] + 3600,
        now[0] + 7200,
        bridge=bridge,
        run_dir=run_dir,
        clock=lambda: now[0],
    )
    host = Host(
        run_dir,
        priv_dir,
        evals,
        subs,
        SimpleNamespace(mounts=lambda: {}),
        now[0] + 3600,
        1,
        submission_end=now[0] + 7200,
        clock=lambda: now[0],
        gpu_runner=_make_stub_gpu_runner(),
    )
    subs.on_terminal_result = host.notify_platform_terminal

    # Non-terminal phases (queued/kernel_wait/score_wait) MUST NOT write any inbox notes
    subs.tick()
    assert host.inbox.unread_count() == 0
    assert not (run_dir / "inbox/notes.jsonl").is_file()

    # Transition job-3 to scored -> writes exactly 1 objective note
    outbox_items[2] = {
        "id": "job-3",
        "candidate_id": "cand-3",
        "account": "maqiancheng93",
        "action": "mid",
        "phase": "scored",
        "ref": "59582676",
        "public_score": 0.531,
    }
    now[0] += 15.0
    subs.tick()
    listed = host.inbox.list_notes(include_all=True)
    assert listed["total_count"] == 1
    n1 = listed["notes"][0]
    assert n1["sender"] == "platform"
    assert n1["kind"] == "platform_result"
    assert "phase=scored" in n1["text"]
    assert "candidate_id=cand-3" in n1["text"]
    assert "ref=59582676" in n1["text"]
    assert "account=maqiancheng93" in n1["text"]
    assert "action=mid" in n1["text"]
    assert "public_score=0.531" in n1["text"]

    # Repeated ticks AND fresh Submissions instance (simulating restart) MUST NOT duplicate!
    subs.tick()
    subs.tick()
    subs_restarted = Submissions(
        priv_dir,
        evals,
        now[0] + 3600,
        now[0] + 7200,
        bridge=bridge,
        run_dir=run_dir,
        on_terminal_result=host.notify_platform_terminal,
        clock=lambda: now[0],
    )
    subs_restarted.tick()
    assert host.inbox.list_notes(include_all=True)["total_count"] == 1

    # Transition job-2 to failed and job-1 to stalled_timeout -> 2 more unique notes
    outbox_items[1] = {
        "id": "job-2",
        "candidate_id": "cand-2",
        "account": "maqiancheng93",
        "action": "mid",
        "phase": "failed",
        "failure": "kernel_failed",
    }
    outbox_items[0] = {
        "id": "job-1",
        "candidate_id": "cand-1",
        "account": "maqiancheng93",
        "action": "mid",
        "phase": "stalled_timeout",
        "ref": "59582999",
        "reconcile_phase": "score_wait",
    }
    now[0] += 15.0
    subs_restarted.tick()
    all_notes = host.inbox.list_notes(include_all=True)["notes"]
    assert len(all_notes) == 3
    assert any("phase=failed" in n["text"] and "error=kernel_failed" in n["text"] for n in all_notes)
    assert any("phase=stalled_timeout" in n["text"] and "ref=59582999" in n["text"] for n in all_notes)

    # If stalled_timeout later scores on the same ref, scored is notified once without duplicating timeout
    outbox_items[0] = {
        "id": "job-1",
        "candidate_id": "cand-1",
        "account": "maqiancheng93",
        "action": "mid",
        "phase": "scored",
        "ref": "59582999",
        "public_score": 0.542,
    }
    now[0] += 15.0
    subs_restarted.tick()
    subs_restarted.tick()
    assert host.inbox.list_notes(include_all=True)["total_count"] == 4

    # Inbox ack works cleanly on platform notices
    ack_res = host.inbox.ack(ack_all=True)
    assert ack_res["unread_count"] == 0


# ---------------------------------------------------------------------------
# 4. Pillar 4: platform_wait CLI, HTTP/RPC guardrails, and Runner pause/resume
# ---------------------------------------------------------------------------


def test_pillar4_cli_and_guardrails(tmp_path, monkeypatch, capsys):
    # CLI parsing & dispatch
    captured = {}

    def _fake_call(op, data, path="/run/rsi/host.sock", *, raise_on_error=True):
        captured["op"] = op
        captured["data"] = data
        return {"ok": True, "state": "platform_wait_pending", "wait_id": "pwait-1"}

    monkeypatch.setattr(gen2_cli, "call", _fake_call)
    rc = gen2_cli.main(["wait-platform", "--ref", "59582676,59582677", "--mode", "all", "--timeout-sec", "1800"])
    assert rc == 0
    assert captured["op"] == "platform.wait"
    assert captured["data"] == {"refs": ["59582676", "59582677"], "job_ids": None, "mode": "all", "timeout_seconds": 1800}
    assert "platform_wait_pending" in capsys.readouterr().out

    # Profile parsing for platform_wait timing_budget keys
    parsed = parse_profile({
        "schema_version": "gen2-profile/v1",
        "line": "kaggle-live",
        "target": {
            "competition_or_board": "demo",
            "task": "kaggle",
            "mode": "live",
            "contract_path": "/tmp/demo-contract.json",
            "rules_path": "/tmp/demo-rules.md",
        },
        "startpoint": {"mode": "greenfield"},
        "resources": {"worker": "gpu16", "gpu_enabled": False},
        "timing_budget": {
            "seconds": 7200,
            "seal_buffer": 600,
            "early_finish": "deny",
            "max_platform_waits": 2,
            "platform_wait_min_remaining_sec": 900,
            "platform_wait_max_timeout_sec": 3600,
        },
        "model_routing": {"auth_mode": "subscription", "model": "gpt-6.2-astra"},
        "network_research": {},
        "submission": {"enabled": False, "accounts": []},
        "post_run": {},
    })
    assert parsed["timing_budget"]["max_platform_waits"] == 2
    assert parsed["timing_budget"]["platform_wait_min_remaining_sec"] == 900.0
    assert parsed["timing_budget"]["platform_wait_max_timeout_sec"] == 3600.0

    # Host admission guardrails
    run_dir = tmp_path / "run_g"
    priv_dir = tmp_path / "priv_g"
    (run_dir / "work").mkdir(parents=True)
    priv_dir.mkdir(parents=True)
    ensure_inbox_dir(run_dir)
    write_object(priv_dir / "RUN.json", {"run_id": "run_g", "session_id": "sess-g"})
    now = [1_800_000_000.0]
    deadline = now[0] + 3600.0

    evals = _make_stub_evals()
    gpu_runner = _make_stub_gpu_runner()
    submit = _make_stub_submit(jobs=[])
    host = Host(
        run_dir,
        priv_dir,
        evals,
        submit,
        SimpleNamespace(mounts=lambda: {}),
        deadline,
        1,
        submission_end=deadline + 600,
        clock=lambda: now[0],
        gpu_runner=gpu_runner,
        max_platform_waits=1,
        platform_wait_min_remaining_sec=600.0,
    )

    # Guardrail A: 0 active submissions -> no_active_platform_submission
    r_none = host.dispatch("platform.wait", {})
    assert r_none["ok"] is False and r_none["error_code"] == "no_active_platform_submission"

    # Only terminal submission -> still no_active_platform_submission
    submit.state["jobs"] = [{"id": "j-done", "candidate_id": "c1", "action": "mid", "phase": "scored", "stage": "scored", "ref": "111", "public_score": 0.5}]
    r_term = host.dispatch("platform.wait", {})
    assert r_term["ok"] is False and r_term["error_code"] == "no_active_platform_submission"

    # Real active submission in score_wait (note phase="accepted" + stage="score_wait"!)
    submit.state["jobs"] = [
        {"id": "j-live", "platform_job_id": "p-live", "candidate_id": "c2", "action": "mid", "phase": "accepted", "stage": "score_wait", "ref": "59582676"},
    ]
    assert is_platform_job_active(submit.state["jobs"][0]) is True
    assert is_platform_job_terminal(submit.state["jobs"][0]) is False

    # Bogus ref requested -> no_active_platform_submission
    r_badref = host.dispatch("platform.wait", {"refs": ["999999"]})
    assert r_badref["ok"] is False and r_badref["error_code"] == "no_active_platform_submission"

    # Guardrail B: active eval_queue job -> active_local_jobs_running (never calls close()!)
    evals.data.append({"id": "ev-running", "state": "running"})
    r_ev = host.dispatch("platform.wait", {})
    assert r_ev["ok"] is False and r_ev["error_code"] == "active_local_jobs_running"
    assert evals.closed_ref["flag"] is False
    evals.data.clear()

    # Guardrail B2: active gpu_runner job -> active_local_jobs_running (never calls close()!)
    gpu_runner.job_list.append({"job_id": "gpu-1", "state": "running"})
    r_gpu = host.dispatch("platform.wait", {})
    assert r_gpu["ok"] is False and r_gpu["error_code"] == "active_local_jobs_running"
    assert gpu_runner.closed_ref["flag"] is False
    gpu_runner.job_list.clear()

    # Guardrail C: insufficient remaining window (<= 600s) -> insufficient_remaining_window
    now[0] = deadline - 500.0
    r_win = host.dispatch("platform.wait", {})
    assert r_win["ok"] is False and r_win["error_code"] == "insufficient_remaining_window"

    # Success via HTTP POST /v1/platform/wait
    now[0] = deadline - 3000.0
    code, res = host.http_dispatch("POST", "/v1/platform/wait", {"mode": "any", "timeout_seconds": 99999})
    assert code == 200
    assert res["ok"] is True
    assert res["state"] == "platform_wait_pending"
    assert res["refs"] == ["59582676"]
    # Timeout capped at remaining - min_remaining_sec (3000 - 600 = 2400)
    assert res["timeout_seconds"] == pytest.approx(2400.0)
    assert res["waits_used"] == 1
    assert host.status()["platform_wait"]["remaining_waits"] == 0

    # Guardrail D: limit reached (1/1) -> platform_wait_limit_reached (and survives Host reload)
    code2, res2 = host.http_dispatch("POST", "/v1/platform/wait", {})
    assert code2 == 400 and res2["error_code"] == "platform_wait_limit_reached"
    host_reloaded = Host(
        run_dir, priv_dir, evals, submit, SimpleNamespace(mounts=lambda: {}),
        deadline, 1, clock=lambda: now[0], gpu_runner=gpu_runner, max_platform_waits=1,
    )
    assert host_reloaded.dispatch("platform.wait", {})["error_code"] == "platform_wait_limit_reached"


class _FakeDocker:
    def __init__(self, work_dir: Path, *, ssh=None):
        self.work_dir = work_dir
        self.ssh = ssh
        self.image = "gen2:test"
        self.image_profile = "full"
        self.cuda_source = None
        self.created = []
        self.stopped = []
        self.removed = []
        self.running_containers = set()

    def worker_user(self):
        return (1000, 1000)

    def resolve_python_env(self):
        return "/opt/python"

    def resolve_cuda_source(self):
        return None

    def stage_scratch(self, run_name):
        p = self.work_dir.parent / "scratch"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def active_jobs(self, _cid):
        return []

    def gpu_inventory(self):
        return [{"gpu_uuid": "GPU-0001", "index": 0, "free_gib": 80.0}]

    def read(self, _cmd, timeout=None):
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def create(self, name, command, **kwargs):
        self.created.append({"name": name, "command": list(command), "lease": kwargs.get("lease")})
        cid = f"cid-{len(self.created)}"
        self.running_containers.add(cid)
        return cid

    def attach(self, cid, _log):
        class _FakeProc:
            def __init__(self):
                self._rc = None

            def poll(self):
                return self._rc

            def wait(self, timeout=None):
                self._rc = 0
                return 0

            def terminate(self):
                self._rc = -15

        return _FakeProc()

    def stop(self, cid):
        self.stopped.append(cid)
        self.running_containers.discard(cid)
        return "not_running"

    def remove(self, cid):
        self.removed.append(cid)
        return True

    def inspect(self, cid):
        return "running" if cid in self.running_containers else "removed"


class _FakeLedger:
    def __init__(self):
        self.claimed = []
        self.released = []

    def claim(self, host, run_name, owner_pid, deadline, contract, inv, **kwargs):
        lease = {"host": host, "gpu_uuid": "GPU-0001", "gpu_index": 0, "container_name": kwargs.get("container_name")}
        self.claimed.append(lease)
        return lease

    def bind_container(self, lease, cid):
        lease["container_id"] = cid

    def release_container(self, lease, inspect_fn, reason=""):
        state = inspect_fn(lease.get("container_id"))
        if state not in ("not_running", "removed"):
            return False
        self.released.append((lease.get("container_id"), reason))
        return True


def _build_runner_harness(tmp_path, *, jobs, deadline_offset=3600.0, stop_event=None,
                          tunnel_up=None, rebuild_sockets=None, ssh=None):
    run_dir = tmp_path / "run"
    priv_dir = tmp_path / "priv"
    (run_dir / "work/.pi/sessions").mkdir(parents=True)
    (priv_dir / "host").mkdir(parents=True)
    ensure_inbox_dir(run_dir)

    # Write original session file (explicitly locked before stop)
    orig_session = run_dir / "work/.pi/sessions/2026-12-09_sess-orig.jsonl"
    orig_session.write_text('{"type":"session","id":"sess-orig"}\n', encoding="utf-8")

    now = time.time()
    deadline = now + deadline_offset
    t0 = {"id": "t0", "dev_score": 0.40, "identity": {"sha256": "t0"}, "delivery": {"baseline": "frozen_t0"}}
    write_object(priv_dir / "RUN.json", {
        "run_id": run_dir.name,
        "run_path": str(run_dir),
        "host": "gpu16",
        "session_id": "sess-orig",
        "research_end": deadline,
        "submission_end": deadline + 600,
        "direction": 1,
        "box_stopped": True,
        "phase": "starting",
        "t0": t0,
    })

    evals = _make_stub_evals([
        {
            "id": "cand-1",
            "state": "scored",
            "dev_score": 0.50,
            "proxy_score": None,
            "identity": {"sha256": "c1"},
            "delivery": {"delivery_ready": True},
        },
    ])
    submit = _make_stub_submit(jobs=jobs)
    host = Host(
        run_dir,
        priv_dir,
        evals,
        submit,
        SimpleNamespace(mounts=lambda: {}),
        deadline,
        1,
        submission_end=deadline + 600,
        early_finish="allow",
        gpu_runner=_make_stub_gpu_runner(),
        max_platform_waits=2,
        platform_wait_min_remaining_sec=60.0,
    )
    docker = _FakeDocker(run_dir / "work", ssh=ssh)
    ledger = _FakeLedger()
    pi = Pi("gpt-6.2-astra", "openai-responses", 200000, 16384)
    args = SimpleNamespace(gpu=True, gpus=1, gpu_index=0, gpu_indices=None, owner_pid=1234,
                           limits=None, crash_limit=1, final_slots=1, gpu_borrow_mode="dedicated")
    runner = Runner(
        host,
        docker,
        "kaggle",
        pi,
        tmp_path / "sockets",
        tunnel_up or (lambda: True),
        args,
        {},
        ledger=ledger,
        stop_event=stop_event,
        rebuild_sockets=rebuild_sockets,
    )
    runner._platform_wait_stop_grace_sec = 0.0
    runner._platform_wait_poll_interval = 0.02
    return runner, host, docker, ledger, submit, t0, run_dir, priv_dir


def test_pillar4_runner_platform_wait_settle_exact_session_lock_and_no_double_inject(tmp_path):
    jobs = [
        {"id": "j-1", "platform_job_id": "p-1", "candidate_id": "cand-1", "action": "mid", "phase": "accepted", "stage": "score_wait", "ref": "59582676"},
    ]
    runner, host, docker, ledger, submit, t0, run_dir, priv_dir = _build_runner_harness(tmp_path, jobs=jobs)

    observed_during_wait = {}
    watch_calls = {"n": 0}

    def _fake_watch():
        watch_calls["n"] += 1
        if watch_calls["n"] == 1:
            res = host.dispatch("platform.wait", {"mode": "any", "timeout_seconds": 300})
            assert res["ok"] is True
            return "reattach", host.action()
        # Second start: after platform_wait woke up -> finish cleanly
        host.request_finish("done_after_platform_wait")
        return "native_finished", {}

    orig_wait = runner._wait_platform_pause

    def _spy_wait(wait_spec):
        # Distractor newer session JSONL appears while paused — locked session_file MUST still win!
        distractor = run_dir / "work/.pi/sessions/2026-12-09_distractor-newer.jsonl"
        distractor.write_text('{"type":"session","id":"distractor"}\n', encoding="utf-8")
        # Verify container stopped and GPU lease released before entering wait!
        observed_during_wait["container_stopped"] = len(docker.stopped) == 1 and len(docker.removed) == 1
        observed_during_wait["lease_released"] = host.lease is None and len(ledger.released) == 1
        observed_during_wait["locked_session_file"] = wait_spec.get("session_file")

        def _settle_soon():
            time.sleep(0.05)
            observed_during_wait["phase_while_waiting"] = host.phase
            live = read_object(run_dir / "LIVE_STATUS.json", "live status")
            observed_during_wait["live_phase"] = live.get("phase")
            observed_during_wait["board_effective"] = _effective_status(live.get("phase"), None)
            # Pillar 3 writes objective receipt to inbox
            host.notify_platform_terminal({
                "submission_id": "p-1",
                "candidate_id": "cand-1",
                "ref": "59582676",
                "account": "maqiancheng93",
                "action": "mid",
                "phase": "scored",
                "public_score": 0.538,
            })
            submit.state["jobs"][0]["phase"] = "scored"
            submit.state["jobs"][0]["stage"] = "scored"
            submit.state["jobs"][0]["public_score"] = 0.538

        th = threading.Thread(target=_settle_soon, daemon=True)
        th.start()
        out = orig_wait(wait_spec)
        th.join(timeout=2)
        return out

    runner.watch = _fake_watch
    runner._wait_platform_pause = _spy_wait
    seal = runner.run(t0)

    assert seal["refs"] == ["cand-1"]
    assert observed_during_wait["container_stopped"] is True
    assert observed_during_wait["lease_released"] is True
    assert observed_during_wait["locked_session_file"] == "/work/.pi/sessions/2026-12-09_sess-orig.jsonl"
    assert observed_during_wait["phase_while_waiting"] == "waiting_for_platform"
    assert observed_during_wait["live_phase"] == "waiting_for_platform"
    assert observed_during_wait["board_effective"] == "running"

    # Verify board_adapter parses waiting_for_platform as running
    assert _effective_status("waiting_for_platform", None) == "running"

    # Second docker create MUST resume the explicitly locked original session file (NOT distractor!)
    assert len(docker.created) == 2
    second_cmd = docker.created[1]["command"]
    assert "--session" in second_cmd
    sess_arg = second_cmd[second_cmd.index("--session") + 1]
    assert sess_arg == "/work/.pi/sessions/2026-12-09_sess-orig.jsonl"
    # F2: delivered-notes.json pre-marked BEFORE restart so async-runtime.ts session_start will not collide with positional prompt
    delivered_file = runner.scratch / "pi" / "delivered-notes.json"
    assert delivered_file.is_file()
    delivered_doc = json.loads(delivered_file.read_text(encoding="utf-8"))
    assert "note-0001" in delivered_doc["delivered_ids"]
    # Single positional wakeup prompt delivers the objective receipt ONCE (zero session_start collision)
    wakeup_prompt = second_cmd[-1]
    assert "平台等待结束" in wakeup_prompt and "rsi inbox" in wakeup_prompt
    assert "note-0001" in wakeup_prompt and "public_score=0.538" in wakeup_prompt
    # Inbox retains the unread original note for `rsi inbox` auditability
    notes = host.inbox.list_notes(include_all=False)["notes"]
    assert len(notes) == 1 and "public_score=0.538" in notes[0]["text"]
    # Persisted platform_wait cleared after wakeup
    saved = read_object(priv_dir / "RUN.json", "run state")
    assert saved.get("platform_wait") is None


def test_pillar4_runner_platform_wait_timeout_owner_stop_and_ssh_recovery(tmp_path):
    # 1. Timeout wakeup (before research_end)
    jobs_t = [{"id": "j-t", "candidate_id": "cand-1", "action": "mid", "phase": "accepted", "stage": "score_wait", "ref": "777"}]
    runner_t, host_t, docker_t, _, _, t0_t, _, _ = _build_runner_harness(tmp_path / "timeout", jobs=jobs_t)
    calls_t = {"n": 0}

    def _watch_t():
        calls_t["n"] += 1
        if calls_t["n"] == 1:
            res = host_t.dispatch("platform.wait", {"mode": "any", "timeout_seconds": 0.05})
            assert res["ok"] is True
            return "reattach", host_t.action()
        host_t.request_finish("done_after_timeout")
        return "native_finished", {}

    runner_t.watch = _watch_t
    runner_t.run(t0_t)
    assert len(docker_t.created) == 2
    assert "等待超时" in docker_t.created[1]["command"][-1]

    # 2. owner_stop_requested during wait -> exits cleanly without restarting container
    stop_ev = threading.Event()
    jobs_s = [{"id": "j-s", "candidate_id": "cand-1", "action": "mid", "phase": "accepted", "stage": "score_wait", "ref": "888"}]
    runner_s, host_s, docker_s, _, _, t0_s, _, priv_s = _build_runner_harness(tmp_path / "stop", jobs=jobs_s, stop_event=stop_ev)

    def _watch_s():
        res = host_s.dispatch("platform.wait", {"mode": "any", "timeout_seconds": 300})
        assert res["ok"] is True
        threading.Timer(0.05, stop_ev.set).start()
        return "reattach", host_s.action()

    runner_s.watch = _watch_s
    runner_s.run(t0_s)
    assert len(docker_s.created) == 1
    assert read_object(priv_s / "RUN.json", "run state")["research_stop"] == "owner_stop_requested"

    # 3. Fake SSH tunnel drop during wait -> bounded rebuild -> resumes wait & settles -> wakes on locked session!
    tunnel_state = {"up": True, "rebuilds": 0}
    jobs_ssh = [{"id": "j-ssh", "candidate_id": "cand-1", "action": "mid", "phase": "accepted", "stage": "score_wait", "ref": "999"}]

    def _rebuild(timeout=None):
        tunnel_state["rebuilds"] += 1
        tunnel_state["up"] = True
        rebuilt_dir = tmp_path / "ssh" / f"sockets-{tunnel_state['rebuilds']}"
        rebuilt_dir.mkdir(parents=True, exist_ok=True)
        return rebuilt_dir

    runner_r, host_r, docker_r, _, submit_r, t0_r, _, _ = _build_runner_harness(
        tmp_path / "ssh",
        jobs=jobs_ssh,
        tunnel_up=lambda: tunnel_state["up"],
        rebuild_sockets=_rebuild,
        ssh="fake-ssh",
    )
    runner_r._tunnel_rebuild_retry_delays = (0.0,)
    calls_r = {"n": 0}
    wait_entries = {"n": 0}
    orig_wait_r = runner_r._wait_platform_pause

    def _watch_r():
        calls_r["n"] += 1
        if calls_r["n"] == 1:
            res = host_r.dispatch("platform.wait", {"mode": "any", "timeout_seconds": 300})
            assert res["ok"] is True
            return "reattach", host_r.action()
        host_r.request_finish("done_after_ssh_recovery")
        return "native_finished", {}

    def _spy_wait_r(spec):
        wait_entries["n"] += 1
        if wait_entries["n"] == 1:
            # First wait entry: drop SSH tunnel!
            tunnel_state["up"] = False
            return orig_wait_r(spec)
        # Second wait entry (after tunnel rebuild): settle the submission!
        submit_r.state["jobs"][0]["phase"] = "scored"
        submit_r.state["jobs"][0]["stage"] = "scored"
        submit_r.state["jobs"][0]["public_score"] = 0.555
        return orig_wait_r(spec)

    runner_r.watch = _watch_r
    runner_r._wait_platform_pause = _spy_wait_r
    runner_r.run(t0_r)

    assert tunnel_state["rebuilds"] == 1
    assert wait_entries["n"] == 2
    assert len(docker_r.created) == 2
    assert "--session" in docker_r.created[1]["command"]
    assert "/work/.pi/sessions/2026-12-09_sess-orig.jsonl" in docker_r.created[1]["command"]

    # 4. Unrecoverable SSH tunnel drop during wait (rebuild unavailable) -> exits cleanly with control_tunnel_lost
    tun_u = {"up": True}
    jobs_u = [{"id": "j-u", "candidate_id": "cand-1", "action": "mid", "phase": "accepted", "stage": "score_wait", "ref": "1000"}]
    runner_u, host_u, docker_u, _, _, t0_u, _, priv_u = _build_runner_harness(
        tmp_path / "ssh_unrec",
        jobs=jobs_u,
        tunnel_up=lambda: tun_u["up"],
        rebuild_sockets=None,
        ssh="fake-ssh",
    )
    orig_wait_u = runner_u._wait_platform_pause

    def _watch_u():
        res = host_u.dispatch("platform.wait", {"mode": "any", "timeout_seconds": 300})
        assert res["ok"] is True
        return "reattach", host_u.action()

    def _spy_wait_u(spec):
        tun_u["up"] = False
        return orig_wait_u(spec)

    runner_u.watch = _watch_u
    runner_u._wait_platform_pause = _spy_wait_u
    runner_u.run(t0_u)
    assert len(docker_u.created) == 1
    assert read_object(priv_u / "RUN.json", "run state")["research_stop"] == "control_tunnel_lost"


# ---------------------------------------------------------------------------
# 5. F1–F4 P1 regression tests (Codex review triage fixes)
# ---------------------------------------------------------------------------


def test_f1_verified_t0_lb_wired_through_gen2_run_runner_and_closeout(tmp_path):
    # _resolve_verified_t0_lb reads structured verified_t0_lb and respects isolated_clean_seed
    binding_with_lb = SimpleNamespace(task=SimpleNamespace(verified_t0_lb=0.529), schema=SimpleNamespace(document={}))
    assert gen2_run._resolve_verified_t0_lb(binding_with_lb, isolated_clean_seed=False) == pytest.approx(0.529)
    assert gen2_run._resolve_verified_t0_lb(binding_with_lb, isolated_clean_seed=True) is None
    binding_no_lb = SimpleNamespace(task=SimpleNamespace(verified_t0_lb=None), schema=SimpleNamespace(document={}))
    assert gen2_run._resolve_verified_t0_lb(binding_no_lb, isolated_clean_seed=False) is None

    # End-to-end: t0 carrying verified_lb=0.529 auto-vetoes #3 (LB=0.271) in BOTH Runner.run() AND closeout_platform()
    priv = tmp_path / "f1_priv"
    run_dir = tmp_path / "f1_run"
    (priv / "host").mkdir(parents=True)
    (run_dir / "work/.pi/sessions").mkdir(parents=True)
    ensure_inbox_dir(run_dir)
    now = time.time()
    t0 = {
        "id": "t0-10p-gold-v1",
        "dev_score": 0.391568705,
        "verified_lb": 0.529,
        "identity": {"sha256": "sha-t0"},
        "delivery": {"baseline": "frozen_t0"},
    }
    rows = [
        {"id": "cand-1", "state": "scored", "dev_score": 0.497387583, "proxy_score": None,
         "identity": {"sha256": "sha-1"}, "delivery": {"delivery_ready": True}},
        {"id": "cand-3", "state": "scored", "dev_score": 0.465514268, "proxy_score": None,
         "identity": {"sha256": "sha-3"}, "delivery": {"delivery_ready": True}},
    ]
    pub = {
        "cand-3": {"public_lb_verified": {"score": 0.271, "ref": "59582141"}, "public_lb_pending": []},
        "cand-1": {"public_lb_verified": None, "public_lb_pending": [{"id": "j1", "ref": "59582676", "phase": "score_wait"}]},
    }
    write_object(priv / "RUN.json", {
        "run_id": run_dir.name, "run_path": str(run_dir), "host": "gpu16", "session_id": "s-f1",
        "research_end": now + 3600, "submission_end": now + 4200, "direction": 1,
        "box_stopped": True, "phase": "starting", "t0": t0,
    })
    evals = _make_stub_evals(rows)
    submit = _make_stub_submit(jobs=[], public_results_map=pub)
    host = Host(run_dir, priv, evals, submit, SimpleNamespace(mounts=lambda: {}),
                now + 3600, 1, submission_end=now + 4200, early_finish="allow",
                gpu_runner=_make_stub_gpu_runner())
    docker = _FakeDocker(run_dir / "work")
    pi = Pi("gpt-6.2-astra", "openai-responses", 200000, 16384)
    args = SimpleNamespace(gpu=False, gpus=0, gpu_index=None, gpu_indices=None, owner_pid=1234,
                           limits=None, crash_limit=1, final_slots=2, gpu_borrow_mode="dedicated")
    runner = Runner(host, docker, "kaggle", pi, tmp_path / "socks", lambda: True, args, {})

    def _watch_finish():
        host.request_finish("done")
        return "native_finished", {}

    runner.watch = _watch_finish
    seal_runner = runner.run(t0)
    # Runner seal MUST NOT place #3 (LB 0.271 < T0 0.529) into Seat 2!
    assert seal_runner["refs"] == ["cand-1", "t0-10p-gold-v1"]
    assert seal_runner["t0_verified_lb"] == pytest.approx(0.529)
    assert [v["candidate_id"] for v in seal_runner["vetoed_candidates"]] == ["cand-3"]

    # closeout_platform() also respects t0["verified_lb"] automatically even without explicit kwarg
    class _StubCloseoutBridge:
        def __init__(self):
            self.host = priv / "host"
            self.policy = SimpleNamespace(selected_account="maqiancheng93", accounts={"maqiancheng93": "test"})
            self.task = SimpleNamespace(competition="demo-comp")

        def submission_status(self):
            return {"items": []}

        def public_results(self):
            return pub

        def confirm_final(self):
            pass

    seal_closeout, _ = closeout_platform(
        host,
        _StubCloseoutBridge(),
        submit,
        t0,
        "kaggle",
        final_slots=2,
        submission_end=now + 4200,
        allow_test_account_final=False,
        mid_readback_budget_sec=0.0,
        poll_interval=0.0,
        sleep=lambda _s: None,
    )
    assert seal_closeout["refs"] == ["cand-1", "t0-10p-gold-v1"]
    assert [v["candidate_id"] for v in seal_closeout["vetoed_candidates"]] == ["cand-3"]


def test_f2_cold_resume_delivered_notes_sync_idempotent_and_remote_ssh(tmp_path):
    jobs = [{"id": "j-f2", "candidate_id": "cand-1", "action": "mid", "phase": "accepted", "stage": "score_wait", "ref": "555"}]
    runner, host, _, _, _, _, run_dir, _ = _build_runner_harness(tmp_path / "local_f2", jobs=jobs)
    runner.scratch = tmp_path / "local_f2" / "scratch"
    runner.scratch.mkdir(parents=True, exist_ok=True)

    # First terminal note -> pre-marked in delivered-notes.json and embedded ONCE in prompt
    host.notify_platform_terminal({
        "submission_id": "p-f2",
        "candidate_id": "cand-1",
        "ref": "555",
        "account": "maqiancheng93",
        "action": "mid",
        "phase": "scored",
        "public_score": 0.612,
    })
    prompt1 = runner._build_platform_wait_wakeup_prompt("platform_settled")
    assert "note-0001" in prompt1 and "public_score=0.612" in prompt1
    delivered = json.loads((runner.scratch / "pi" / "delivered-notes.json").read_text(encoding="utf-8"))
    assert delivered["delivered_ids"] == ["note-0001"]

    # Second call with no new notes -> does NOT re-embed note-0001
    prompt2 = runner._build_platform_wait_wakeup_prompt("platform_settled")
    assert "note-0001" not in prompt2
    assert "public_score=0.612" not in prompt2

    # Remote SSH read/write round-trip via docker.read()
    remote_root = tmp_path / "remote_f2" / "scratch"
    runner_ssh, host_ssh, docker_ssh, _, _, _, _, _ = _build_runner_harness(tmp_path / "remote_f2", jobs=jobs, ssh="fake-ssh")
    runner_ssh.scratch = remote_root

    import subprocess as _sp
    docker_ssh.read = lambda cmd, timeout=None: _sp.run(cmd, capture_output=True, text=True, check=False)
    host_ssh.notify_platform_terminal({
        "submission_id": "p-ssh",
        "candidate_id": "cand-1",
        "ref": "556",
        "account": "maqiancheng93",
        "action": "mid",
        "phase": "scored",
        "public_score": 0.625,
    })
    prompt_ssh = runner_ssh._build_platform_wait_wakeup_prompt("platform_settled")
    assert "note-0001" in prompt_ssh and "public_score=0.625" in prompt_ssh
    assert json.loads((remote_root / "pi" / "delivered-notes.json").read_text(encoding="utf-8"))["delivered_ids"] == ["note-0001"]


def test_f3_unforwarded_final_intent_rejected_by_platform_wait(tmp_path):
    run_dir = tmp_path / "run_f3"
    priv_dir = tmp_path / "priv_f3"
    (run_dir / "work").mkdir(parents=True)
    priv_dir.mkdir(parents=True)
    ensure_inbox_dir(run_dir)
    now = 1_800_000_000.0

    # Pre-seal unforwarded final intent (queued, no platform_job_id, no ref) MUST NOT be treated as active
    unforwarded_final = {"id": "intent-final-1", "candidate_id": "cand-1", "action": "final", "phase": "queued"}
    forwarded_final = {"id": "intent-final-2", "platform_job_id": "p-final-2", "candidate_id": "cand-1", "action": "final", "phase": "forwarded"}
    queued_mid = {"id": "intent-mid-1", "candidate_id": "cand-1", "action": "mid", "phase": "queued"}
    assert is_platform_job_active(unforwarded_final) is False
    assert is_platform_job_active(forwarded_final) is True
    assert is_platform_job_active(queued_mid) is True

    submit = _make_stub_submit(jobs=[unforwarded_final])
    host = Host(
        run_dir, priv_dir, _make_stub_evals(), submit, SimpleNamespace(mounts=lambda: {}),
        now + 3600.0, 1, submission_end=now + 4200.0, clock=lambda: now,
        gpu_runner=_make_stub_gpu_runner(),
    )
    res = host.dispatch("platform.wait", {})
    assert res["ok"] is False
    assert res["error_code"] == "no_active_platform_submission"

    # Once a real mid intent exists alongside unforwarded final, platform.wait binds ONLY the real mid job
    submit.state["jobs"] = [unforwarded_final, queued_mid]
    res2 = host.dispatch("platform.wait", {})
    assert res2["ok"] is True
    assert res2["job_ids"] == ["intent-mid-1"]


def test_f4_reattach_platform_wait_stop_ssh_255_recovers_and_resumes_wait(tmp_path):
    tunnel_state = {"up": True, "rebuilds": 0, "stop_calls": 0}
    jobs = [{"id": "j-f4", "platform_job_id": "p-f4", "candidate_id": "cand-1", "action": "mid", "phase": "accepted", "stage": "score_wait", "ref": "9994"}]

    def _rebuild(timeout=None):
        tunnel_state["rebuilds"] += 1
        tunnel_state["up"] = True
        rebuilt_dir = tmp_path / "f4" / f"sockets-{tunnel_state['rebuilds']}"
        rebuilt_dir.mkdir(parents=True, exist_ok=True)
        return rebuilt_dir

    runner, host, docker, ledger, submit, t0, run_dir, priv_dir = _build_runner_harness(
        tmp_path / "f4",
        jobs=jobs,
        tunnel_up=lambda: tunnel_state["up"],
        rebuild_sockets=_rebuild,
        ssh="fake-ssh",
    )
    runner._tunnel_rebuild_retry_delays = (0.0,)

    orig_stop = docker.stop

    def _flaky_stop(cid):
        tunnel_state["stop_calls"] += 1
        if tunnel_state["stop_calls"] == 1:
            # Simulate remote SSH 255 failure right when stopping container for reattach/platform_wait!
            tunnel_state["up"] = False
            return "unknown"
        return orig_stop(cid)

    docker.stop = _flaky_stop
    watch_calls = {"n": 0}
    wait_calls = {"n": 0}
    orig_wait = runner._wait_platform_pause

    def _watch():
        watch_calls["n"] += 1
        if watch_calls["n"] == 1:
            res = host.dispatch("platform.wait", {"mode": "any", "timeout_seconds": 300})
            assert res["ok"] is True
            return "reattach", host.action()
        host.request_finish("done_after_f4_recovery")
        return "native_finished", {}

    def _spy_wait(spec):
        wait_calls["n"] += 1
        # Confirm old container was cleanly stopped & lease released BEFORE wait started
        assert host.container is None and host.lease is None
        assert len(ledger.released) == 1
        host.notify_platform_terminal({
            "submission_id": "p-f4",
            "candidate_id": "cand-1",
            "ref": "9994",
            "account": "maqiancheng93",
            "action": "mid",
            "phase": "scored",
            "public_score": 0.577,
        })
        submit.state["jobs"][0]["phase"] = "scored"
        submit.state["jobs"][0]["stage"] = "scored"
        submit.state["jobs"][0]["public_score"] = 0.577
        return orig_wait(spec)

    runner.watch = _watch
    runner._wait_platform_pause = _spy_wait
    seal = runner.run(t0)

    assert seal["refs"] == ["cand-1"]
    assert tunnel_state["stop_calls"] == 3  # 1st failed (SSH 255), 2nd succeeded after rebuild, 3rd final teardown
    assert tunnel_state["rebuilds"] == 1
    assert wait_calls["n"] == 1
    assert len(docker.created) == 2
    assert "/work/.pi/sessions/2026-12-09_sess-orig.jsonl" in docker.created[1]["command"]
    assert "public_score=0.577" in docker.created[1]["command"][-1]
    saved = read_object(priv_dir / "RUN.json", "run state")
    assert saved["phase"] == "sealed"
    assert saved["research_stop"] == "agent_finished"
    assert saved.get("platform_wait") is None

