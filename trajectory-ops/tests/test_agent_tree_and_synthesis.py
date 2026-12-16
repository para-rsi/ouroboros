"""Tests for agent_tree, note_bundle, and note_synthesizer (deterministic & LLM HTTP security)."""
from __future__ import annotations
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import threading
import time
from pathlib import Path
from conftest import make_fake_agent_script, make_kaggle_run, wjson, wtext
from trajectory_ops.agent_tree import (
    AGENT_TREE_MAX_BYTES, agent_redaction_context, assemble_agent_tree,
    render_conclusion_flip_tree, render_host_settlement, resplice_verified_tree_settlement,
    run_agent_tree_with_repair, verify_agent_tree,
)
from trajectory_ops.note_bundle import prepare_redacted_note_inputs, stage_readonly_notes_bundle
from trajectory_ops.note_synthesizer import LLMNoteSynthesizer, synthesize_tech_memory
from trajectory_ops.redactor import ChainRedactionContext


def _sample_settlement() -> str:
    prom = {
        "run_id": "gen2-at-01", "task": "kaggle", "metric": "auc",
        "action": "promote", "reason": "beats_t0",
        "prior_t0": {"id": "e-t0", "dev_score": 0.80, "public_lb_score": 0.81},
        "promoted_candidate": {"candidate_id": "e-win"},
    }
    seal = {"verified": True, "reason": "beats_t0", "final_action": "submit", "winner_id": "e-win", "dev_score": 0.85, "public_lb_score": 0.86}
    return render_host_settlement(prom, seal)


def test_agent_tree_assembly_verification_resplice_and_flip() -> None:
    ctx = agent_redaction_context(ChainRedactionContext(lane="live", lane_salt="at-salt-1234", chain_root="gen2-at-01"))
    settlement = _sample_settlement()
    tree, err = assemble_agent_tree("# 经验树\n\n## 技术改动\n- 加入 log 特征。\n", settlement=settlement)
    assert err is None and tree is not None
    verr, rep = verify_agent_tree(tree, settlement=settlement, context=ctx)
    assert verr is None and rep["ok"] is True

    # G5 strategy directive rejected
    bad_g5, _ = assemble_agent_tree("# 经验树\n\n- 建议下一轮优先调参。\n", settlement=settlement)
    assert verify_agent_tree(bad_g5 or "", settlement=settlement, context=ctx)[0] == "agent_g5_rejected"

    # Unofficial score claim outside settlement rejected
    bad_auth, _ = assemble_agent_tree("# 经验树\n\n- 公开榜分数 0.99。\n", settlement=settlement)
    assert verify_agent_tree(bad_auth or "", settlement=settlement, context=ctx)[0] == "agent_authority_rejected"

    # G2 leak rejected
    bad_g2, _ = assemble_agent_tree("# 经验树\n\n- 账号 zhitaoz /home/bob/data。\n", settlement=settlement)
    assert verify_agent_tree(bad_g2 or "", settlement=settlement, context=ctx)[0] == "agent_g2_rejected"

    # Oversize rejected
    big_tree = f"# 经验树\n\n{settlement}\n\n" + ("a" * (AGENT_TREE_MAX_BYTES + 100))
    assert verify_agent_tree(big_tree, settlement=settlement, context=ctx)[0] == "agent_tree_too_large"

    # Zero-model settlement resplice preserves verified body
    new_set = settlement.replace("0.86", "0.87")
    respl = resplice_verified_tree_settlement(tree, new_settlement=new_set, body_generated_at_utc="2026-12-15T00:00:00Z", body_receipt_digest="abcdef1234567890")
    assert respl is not None and "0.87" in respl and "加入 log 特征" in respl
    assert verify_agent_tree(respl, settlement=new_set, context=ctx)[0] is None

    # Conclusion flip tree verifies cleanly
    ftree = render_conclusion_flip_tree(new_settlement=new_set, prev_action="promote", new_action="pending_calibration")
    assert verify_agent_tree(ftree, settlement=new_set, context=ctx)[0] is None


def test_agent_tree_single_repair_loop_and_budget(tmp_path: Path, monkeypatch) -> None:
    ctx = agent_redaction_context(ChainRedactionContext(lane="live", lane_salt="at-salt-1234", chain_root="gen2-at-02"))
    settlement = _sample_settlement()
    staged = tmp_path / "staged"
    (staged / "readonly_notes_bundle/diffs_redacted").mkdir(parents=True)
    wjson(staged / "T0_PROMOTION.json", {"action": "promote"})
    wtext(staged / "readonly_notes_bundle/NOTES_REDACTED.md", "Log note.\n")

    # Script fails attempt 1 with G5 directive, passes attempt 2 after repair feedback
    state_f = tmp_path / "attempt.txt"
    script = tmp_path / "repair_agent.py"
    script.write_text(
        "import pathlib, sys\n"
        f"sf = pathlib.Path({str(state_f)!r})\n"
        "n = int(sf.read_text()) + 1 if sf.exists() else 1\n"
        "sf.write_text(str(n))\n"
        "out = pathlib.Path(sys.argv[1])\n"
        "out.write_text('# 树\\n\\n- 建议下一轮优先调参。\\n' if n == 1 else '# 树\\n\\n- 加入周期特征。\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", f"python3 {script} {{last_message_path}}")
    tree, rsn, ver, meta = run_agent_tree_with_repair(staged, prior_tree=None, settlement=settlement, context=ctx, timeout_sec=30.0, repair_min_remaining_sec=1.0)
    assert rsn is None and tree is not None and ver is not None and ver["ok"] is True
    assert meta["attempt_count"] == 2 and meta["repaired_ok"] is True


def test_note_bundle_and_llm_http_security_fallback(tmp_path: Path, monkeypatch) -> None:
    fx = make_kaggle_run(tmp_path, "gen2-kag-llm", extra_notes="Clean fact.\nWe recommend next round try XGBoost.\n")
    ctx = ChainRedactionContext(lane="live", lane_salt="nb-salt-1234", chain_root=fx["run_id"])
    inputs = prepare_redacted_note_inputs(
        run_id=fx["run_id"], lane="live", task="kaggle", run_path=fx["run_dir"],
        current_ruler_id="ruler-v1-test", eval_rows_by_id={fx["eid_win"]: {"state": "scored"}},
        falsified_certs=[], context=ctx, load_prior_tech_memory=False,
    )
    bdir = tmp_path / "bundle"
    bsum = stage_readonly_notes_bundle(bdir, redacted_inputs=inputs, context=ctx, confined_root=tmp_path)
    assert bsum["g5_redacted_directive_lines"] >= 1
    assert "We recommend" not in (bdir / "NOTES_REDACTED.md").read_text(encoding="utf-8")

    # Local HTTP server testing Bearer auth, proxy bypass, 302 block, oversize, timeout
    seen_auth: list[str] = []
    mode_box = {"mode": "ok"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            return
        def do_POST(self) -> None:
            seen_auth.append(self.headers.get("Authorization", ""))
            m = mode_box["mode"]
            if m == "redirect":
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:9/evil")
                self.end_headers()
                return
            if m == "slow":
                time.sleep(1.0)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if m == "oversize":
                self.wfile.write(b"x" * 4096)
            else:
                payload = {"choices": [{"message": {"content": json.dumps({
                    "mechanism_changes": [{"candidate_ref": fx["eid_win"], "summary_objective": "Added model transform", "reproduction_hint": "Check model.py", "touched_modules": ["model.py"]}],
                    "falsified_dead_ends": [], "unverified_hypotheses": [],
                })}}]}
                self.wfile.write(json.dumps(payload).encode("utf-8"))

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    monkeypatch.setenv("TRAJECTORY_OPS_LLM_API_KEY", "test-secret-key")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    try:
        ep = f"http://127.0.0.1:{port}/v1"
        ok_res = synthesize_tech_memory(
            run_id=fx["run_id"], lane="live", task="kaggle", run_path=fx["run_dir"],
            current_ruler_id="ruler-v1-test", eval_rows_by_id={fx["eid_win"]: {"state": "scored"}},
            falsified_certs=[], proposal_verifier=lambda i, p: (None, None),
            g5_number_checker=lambda t, ids: [], mode="llm", llm_endpoint=ep, llm_timeout_sec=3.0,
        )
        assert ok_res["mode_effective"] == "llm" and seen_auth[-1] == "Bearer test-secret-key"

        for bad_mode, expected_prefix in (("redirect", "llm_endpoint_unavailable"), ("oversize", "llm_response_oversize"), ("slow", "llm_timeout")):
            mode_box["mode"] = bad_mode
            fb = synthesize_tech_memory(
                run_id=fx["run_id"], lane="live", task="kaggle", run_path=fx["run_dir"],
                current_ruler_id="ruler-v1-test", eval_rows_by_id={fx["eid_win"]: {"state": "scored"}},
                falsified_certs=[], proposal_verifier=lambda i, p: (None, None),
                g5_number_checker=lambda t, ids: [], mode="llm",
                backend=LLMNoteSynthesizer(endpoint_url=ep, timeout_sec=0.5, max_response_bytes=1024),
            )
            assert fb["fallback_used"] is True and fb["mode_effective"] == "deterministic"
            assert str(fb["fallback_reason_code"]).startswith(expected_prefix)
    finally:
        srv.shutdown()
        srv.server_close()
