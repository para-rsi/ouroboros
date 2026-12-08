"""Regression tests for Item #153: U-Local winner dead-end anti-mislabeling & read-only LLM mode."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import threading
from typing import Any

import pytest

from trajectory_ops.auto_housekeeper import run_housekeeper_tick
from trajectory_ops.cli import build_parser, main as cli_main
from trajectory_ops.note_synthesizer import (
    LLMNoteSynthesizer,
    SynthesizerBackend,
    SynthesizerRawResult,
    _extract_json_object_from_llm_text,
    _is_internal_url,
)
from trajectory_ops.u_local import run_u_local

from tests.test_g1_sidecar import FakeWorkerTransport
from tests.test_skills2_v012_compat import _add_eval_row, _make_kaggle_run
from tests.test_u_local_g5_g6 import _build_synthetic_kaggle_run


class _StubBackend(SynthesizerBackend):
    mode_name = "llm"

    def __init__(self, result: SynthesizerRawResult) -> None:
        self._result = result

    def synthesize(self, inputs: Any) -> SynthesizerRawResult:
        return self._result


def test_item153_ppt_h4_and_quantum_r2_winners_never_mislabeled_as_dead_ends(tmp_path: Path) -> None:
    """Winner H4, positive H8, R2 Host result, and Early finish / Keep R2 MUST NEVER enter falsified_dead_ends."""
    sr, rid, _t0_eid, best_eid = _make_kaggle_run(tmp_path, "gen2-item153-winner-r1")
    # best_eid has score 0.85 > t0 (0.80) and is the closeout winner!
    pos_h8 = _add_eval_row(sr, rid, sha_hex="a" * 64, state="scored", dev_score=0.82, delivery_ready=True)
    bad_h1 = _add_eval_row(sr, rid, sha_hex="b" * 64, state="scored", dev_score=0.60, delivery_ready=True)

    rp = tmp_path / "runs" / rid
    traj = rp / "trajectory"
    diffs = traj / "candidate_diffs"
    diffs.mkdir(parents=True, exist_ok=True)
    (traj / "NOTES.md").write_text(
        "# Offline research ledger\n\n"
        "## H4: dense native table optimization\n"
        "- Falsifiable capacity test: `stress_composer.py` exercises 4 palettes × 20 pages. "
        "Pre-H4 all 4 decks rejected a deliberately dense table. H4 adapts insets cleanly.\n"
        f"- `/work/checkpoints/H4-native-tables`, eval `{best_eid}`. Host scored **0.850000**.\n\n"
        "## H8: bounded legacy-first generation\n"
        "- Uses the existing legacy agent first for new decks, validates checksum/path/reopen, "
        "then falls back to native if legacy failed.\n"
        f"- Frozen `/work/checkpoints/H8-bounded`, eval `{pos_h8}`.\n\n"
        "## R2 Host result and MID\n"
        "- Final selection: R2 verified Public score.\n"
        "- Additional screens: `/work/carryprobe/repay.py` failed to sustain an all-input candidate.\n\n"
        "## Early finish\n"
        "- Keep R2, the best locally proved, Host-delivery-valid and Public-verified checkpoint. "
        "After R2, optimized 32-rotation rounding still failed 106 legal inputs.\n\n"
        "## H2: aggressive target clipping\n"
        "- Failed screen: clipping tail targets regressed validation consistency and was reverted.\n",
        encoding="utf-8",
    )
    (diffs / f"{bad_h1}.diff").write_text(
        "--- t0/service/table_fit.py\n"
        f"+++ {bad_h1[:12]}/service/table_fit.py\n"
        "@@ -1,2 +1,5 @@ def compute_table_layout(rows):\n"
        "+def apply_dense_insets(table):\n"
        "+    return table\n",
        encoding="utf-8",
    )

    out_det = tmp_path / "out_det"
    rep = run_u_local(rid, output_dir=out_det, state_root=sr, tech_memory_mode="deterministic")
    assert rep["status"] == "ok"
    assert rep["g5_verification"]["ok"] is True
    assert rep["g2_dual_scan_verification"]["ok"] is True

    tm = json.loads((out_det / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    des = tm["falsified_dead_ends"]
    de_blob = json.dumps(des, ensure_ascii=False)
    for forbidden in ("H4", "H8", "R2 Host result", "Early finish", "Keep R2", "Pre-H4", best_eid, pos_h8):
        assert forbidden not in de_blob, f"Protected winner/positive leaked to dead ends: {forbidden!r}"

    # Real Host below_t0 (bad_h1) and genuine failed screen (H2) MUST remain!
    assert any(d["evidence_ref"] == f"ev:eval/{bad_h1}" for d in des)
    assert any("aggressive target clipping" in d["hypothesis_tried"] for d in des)

    # Deterministic diff-only entry MUST surface changed function symbols cleanly (MF #8/#9 safe)
    diff_mcs = [m for m in tm["mechanism_changes"] if m["candidate_ref"] == bad_h1]
    assert len(diff_mcs) == 1
    assert "apply_dense_insets" in diff_mcs[0]["summary_objective"]

    # Even if an LLM backend mistakenly emits H4 or Early finish as a dead end, Host cross-filter MUST reject them!
    bad_llm = _StubBackend(
        SynthesizerRawResult(
            backend_mode="llm",
            mechanism_changes=[
                {
                    "entry_id": "mc-h4-clean",
                    "candidate_ref": best_eid,
                    "summary_objective": "Adapted dense native table column widths and cell insets cleanly.",
                    "touched_modules": [],
                    "reproduction_hint": "Inspect readonly_notes_bundle/NOTES_REDACTED.md#L3.",
                    "note_anchor": "NOTES_REDACTED.md#L3",
                    "provenance_run_id": rid,
                    "metric_claims": [],
                }
            ],
            falsified_dead_ends=[
                {
                    "dead_end_id": "de-bad-h4-label",
                    "hypothesis_tried": "H4: dense native table optimization",
                    "objective_failure_reason": "Pre-H4 decks rejected dense tables.",
                    "reopen_condition": "Reopen if tables change.",
                    "evidence_ref": "ev:notes/l4",
                    "provenance_run_id": rid,
                    "carried_forward": False,
                },
                {
                    "dead_end_id": "de-bad-early-finish",
                    "hypothesis_tried": "Early finish",
                    "objective_failure_reason": "Keep R2 as best locally proved checkpoint.",
                    "reopen_condition": "Reopen if rounding changes.",
                    "evidence_ref": "ev:notes/l16",
                    "provenance_run_id": rid,
                    "carried_forward": False,
                },
                {
                    "dead_end_id": "de-bad-h1-real",
                    "hypothesis_tried": "Aggressive target clipping in table layout",
                    "objective_failure_reason": "Validation consistency degraded across folds.",
                    "reopen_condition": "Reopen only if outlier corruption is confirmed.",
                    "evidence_ref": f"ev:eval/{bad_h1}",
                    "provenance_run_id": rid,
                    "carried_forward": False,
                },
            ],
        )
    )
    out_llm = tmp_path / "out_llm_guard"
    rep_llm = run_u_local(rid, output_dir=out_llm, state_root=sr, tech_memory_mode="llm", synthesizer_backend=bad_llm)
    assert rep_llm["status"] == "ok"
    tm_llm = json.loads((out_llm / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    llm_de_blob = json.dumps(tm_llm["falsified_dead_ends"], ensure_ascii=False)
    assert "H4" not in llm_de_blob and "Early finish" not in llm_de_blob and "Keep R2" not in llm_de_blob
    # Host below_t0 entry was enriched with the LLM mechanism detail while preserving Host verdict!
    h1_des = [d for d in tm_llm["falsified_dead_ends"] if d["evidence_ref"] == f"ev:eval/{bad_h1}"]
    assert len(h1_des) == 1
    assert "fell below T0 baseline" in h1_des[0]["objective_failure_reason"]
    assert "Validation consistency degraded" in h1_des[0]["objective_failure_reason"]
    rej_codes = [r["reason_code"] for r in tm_llm["rejected_diagnostics"]]
    assert rej_codes.count("dead_end_contradicts_host_winner_or_positive") == 2


def test_item153_prior_chain_filters_stale_mislabeled_winners(tmp_path: Path) -> None:
    """Carrying forward from a prior round with stale mislabeled winners/T0 MUST strip them and keep real dead ends."""
    u_root = tmp_path / "u_chain"
    u_root.mkdir(parents=True)

    # Round 1: build clean artifacts, then inject legacy buggy dead ends into prior TECH_MEMORY.json
    sr1, rid1, t0_1, best_1 = _make_kaggle_run(tmp_path / "r1", "gen2-chain-prior-r1")
    bad_1 = _add_eval_row(sr1, rid1, sha_hex="c" * 64, state="scored", dev_score=0.51, delivery_ready=True)
    out_r1 = u_root / rid1
    rep1 = run_u_local(rid1, output_dir=out_r1, state_root=sr1, tech_memory_mode="deterministic")
    assert rep1["status"] == "ok"

    tm1_p = out_r1 / "TECH_MEMORY.json"
    tm1 = json.loads(tm1_p.read_text(encoding="utf-8"))
    tm1["falsified_dead_ends"].extend(
        [
            {
                "dead_end_id": "de-stale-winner",
                "hypothesis_tried": "Prior winner falsely marked",
                "objective_failure_reason": "Stale bug marked winner.",
                "reopen_condition": "Never.",
                "evidence_ref": f"ev:eval/{best_1}",
                "provenance_run_id": rid1,
                "carried_forward": False,
            },
            {
                "dead_end_id": "de-stale-t0",
                "hypothesis_tried": "First-round verification",
                "objective_failure_reason": "Stale bug attached T0 eval.",
                "reopen_condition": "Never.",
                "evidence_ref": f"ev:eval/{t0_1}",
                "provenance_run_id": rid1,
                "carried_forward": False,
            },
            {
                "dead_end_id": "de-stale-early-finish",
                "hypothesis_tried": "Early finish",
                "objective_failure_reason": "Keep R2, the best locally proved checkpoint.",
                "reopen_condition": "Never.",
                "evidence_ref": "ev:notes/l39",
                "provenance_run_id": rid1,
                "carried_forward": False,
            },
            {
                "dead_end_id": "de-stale-pre-h4",
                "hypothesis_tried": "H4: dense native table optimization",
                "objective_failure_reason": "Pre-H4 all decks rejected dense table.",
                "reopen_condition": "Never.",
                "evidence_ref": "ev:notes/l30",
                "provenance_run_id": rid1,
                "carried_forward": False,
            },
        ]
    )
    tm1_p.write_text(json.dumps(tm1, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Round 2 inherits from buggy Round 1 -> MUST filter out all 4 stale mislabeled entries & keep bad_1!
    sr2, rid2, _t0_2, _best_2 = _make_kaggle_run(tmp_path / "r2", "gen2-chain-next-r2")
    out_r2 = u_root / rid2
    rep2 = run_u_local(
        rid2,
        output_dir=out_r2,
        state_root=sr2,
        tech_memory_mode="deterministic",
        prior_u_local_dir=out_r1,
        allowed_prior_roots=(u_root,),
    )
    assert rep2["status"] == "ok"
    tm2 = json.loads((out_r2 / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert "prior_dead_end_protected_winner_filtered" in tm2["diagnostics"]
    de2_blob = json.dumps(tm2["falsified_dead_ends"], ensure_ascii=False)
    for leaked in (best_1, t0_1, "Early finish", "Keep R2", "Pre-H4"):
        assert leaked not in de2_blob
    assert any(d["evidence_ref"] == f"ev:eval/{bad_1}" and d["carried_forward"] is True for d in tm2["falsified_dead_ends"])


def test_item153_llm_bearer_auth_proxy_bypass_json_fence_and_zero_key_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HTTP LLM client supports env Bearer Auth fallback, bypasses proxy for internal IPs, parses code-fenced JSON, leaks 0 keys."""
    assert _is_internal_url("http://172.28.4.3:4000/v1/chat/completions") is True
    assert _is_internal_url("http://127.0.0.1:8080/v1/chat/completions") is True
    assert _is_internal_url("https://api.openai.com/v1/chat/completions") is False
    assert _extract_json_object_from_llm_text("```json\n{\"mechanism_changes\": [], \"falsified_dead_ends\": []}\n```") == {
        "mechanism_changes": [],
        "falsified_dead_ends": [],
    }

    sr, rid, _t0_eid, best_eid = _make_kaggle_run(tmp_path, "gen2-item153-llm-http-r1")
    bad_eid = _add_eval_row(sr, rid, sha_hex="d" * 64, state="scored", dev_score=0.55, delivery_ready=True)
    rp = tmp_path / "runs" / rid
    (rp / "trajectory").mkdir(parents=True, exist_ok=True)
    (rp / "trajectory/NOTES.md").write_text(
        f"# Ledger\n\n## H1: quantile scaling ({best_eid})\n- Implemented fold-safe quantile scaling.\n",
        encoding="utf-8",
    )

    canary_key = "sk-canary-Item153-SecretKey-MustNeverLeak-987654321"
    received_headers: list[str | None] = []
    received_models: list[str | None] = []

    class _AuthFenceHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            auth = self.headers.get("Authorization")
            received_headers.append(auth)
            length = int(self.headers.get("Content-Length") or 0)
            req_doc = json.loads(self.rfile.read(length).decode("utf-8"))
            received_models.append(req_doc.get("model"))
            if auth != f"Bearer {canary_key}":
                self.send_response(401)
                self.end_headers()
                self.wfile.write(f"unauthorized {canary_key}".encode("utf-8"))
                return
            llm_json = {
                "mechanism_changes": [
                    {
                        "entry_id": "mc-llm-h1",
                        "candidate_ref": best_eid,
                        "summary_objective": "Implemented fold-safe quantile feature scaling in preprocessing.",
                        "touched_modules": ["features/scaler.py"],
                        "reproduction_hint": "Inspect readonly_notes_bundle/NOTES_REDACTED.md#L3.",
                        "note_anchor": "NOTES_REDACTED.md#L3",
                        "provenance_run_id": rid,
                        "metric_claims": [],
                    }
                ],
                "falsified_dead_ends": [
                    {
                        "dead_end_id": "de-llm-bad",
                        "hypothesis_tried": "Unbounded polynomial interaction expansion",
                        "objective_failure_reason": "Validation consistency degraded due to feature collinearity.",
                        "reopen_condition": "Reopen only with regularized feature selection.",
                        "evidence_ref": f"ev:eval/{bad_eid}",
                        "provenance_run_id": rid,
                        "carried_forward": False,
                    }
                ],
                "unverified_hypotheses": [],
            }
            content_fenced = "```json\n" + json.dumps(llm_json, ensure_ascii=False) + "\n```"
            resp_bytes = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": content_fenced}}]}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), _AuthFenceHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # Plant a broken HTTP_PROXY to prove internal URL bypasses proxy cleanly!
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
        monkeypatch.delenv("TRAJECTORY_OPS_LLM_API_KEY", raising=False)
        monkeypatch.setenv("KAGGLE_PHANROUTER_API_KEY", canary_key)

        out_ok = tmp_path / "out_llm_ok"
        rep_ok = run_u_local(
            rid,
            output_dir=out_ok,
            state_root=sr,
            tech_memory_mode="llm",
            llm_endpoint=f"http://127.0.0.1:{port}/v1/chat/completions",
            llm_model="phanrouter-PR-O-6.2-sol",
            llm_timeout_sec=10.0,
        )
        assert rep_ok["status"] == "ok"
        assert rep_ok["tech_memory_summary"]["mode_effective"] == "llm"
        assert rep_ok["tech_memory_summary"]["fallback_used"] is False
        assert rep_ok["g5_verification"]["ok"] is True
        assert rep_ok["g2_dual_scan_verification"]["ok"] is True
        assert received_headers[-1] == f"Bearer {canary_key}"
        assert received_models[-1] == "phanrouter-PR-O-6.2-sol"

        tm_ok = json.loads((out_ok / "TECH_MEMORY.json").read_text(encoding="utf-8"))
        assert tm_ok["mechanism_change_count"] == 1
        # Host verified metric claim was auto-attached and recomputed by Host P0-3!
        assert tm_ok["mechanism_changes"][0]["metric_claims"][0]["verified_value"] == 0.85
        # Host below_t0 dead end was enriched with LLM detail!
        de_bad = [d for d in tm_ok["falsified_dead_ends"] if d["evidence_ref"] == f"ev:eval/{bad_eid}"]
        assert len(de_bad) == 1
        assert "feature collinearity" in de_bad[0]["objective_failure_reason"]
        assert "fell below T0 baseline" in de_bad[0]["objective_failure_reason"]

        # Verify TRAJECTORY_OPS_LLM_API_KEY takes precedence over KAGGLE_PHANROUTER_API_KEY (triggers 401 -> fallback, 0 leak!)
        wrong_key = "sk-wrong-precedence-key-must-never-leak-11111"
        monkeypatch.setenv("TRAJECTORY_OPS_LLM_API_KEY", wrong_key)
        out_401 = tmp_path / "out_llm_401"
        rep_401 = run_u_local(
            rid,
            output_dir=out_401,
            state_root=sr,
            tech_memory_mode="llm",
            llm_endpoint=f"http://127.0.0.1:{port}/v1/chat/completions",
            llm_model="phanrouter-PR-O-6.2-sol",
            llm_timeout_sec=10.0,
        )
        assert received_headers[-1] == f"Bearer {wrong_key}"
        assert rep_401["status"] == "degraded"
        assert rep_401["tech_memory_summary"]["fallback_used"] is True
        assert rep_401["tech_memory_summary"]["fallback_reason_code"] == "llm_http_error_fallback_deterministic"
        assert (out_401 / "DEV_BRIEF_NEXT.md").is_file()

        # Verify ZERO key leakage anywhere in either output directory!
        for root_dir in (out_ok, out_401):
            for fp in root_dir.rglob("*"):
                if fp.is_file():
                    txt = fp.read_text(encoding="utf-8", errors="replace")
                    assert canary_key not in txt
                    assert wrong_key not in txt
    finally:
        srv.shutdown()
        srv.server_close()


def test_item153_housekeeper_and_cli_llm_options_fallback_cleanly(tmp_path: Path) -> None:
    """CLI `housekeep` & `run_housekeeper_tick` wire `--tech-memory-mode llm --llm-endpoint --llm-model` with clean fallback."""
    sr, rid, _t0_eid, best_eid = _build_synthetic_kaggle_run(tmp_path)
    scratch_root = tmp_path / "local_scratch"
    scratch_dir = scratch_root / f"gen2-{rid}"
    (scratch_dir / "subagents").mkdir(parents=True, exist_ok=True)
    rj_p = sr / rid / "RUN.json"
    rj = json.loads(rj_p.read_text(encoding="utf-8"))
    rj.update(
        {
            "host": "gpu16",
            "scratch": str(scratch_dir),
            "phase": "sealed",
            "box_stopped": True,
            "writer_exited_at": 1796600500.0,
            "container_name": f"ctr-{rid}",
            "container_id": None,
        }
    )
    rj_p.write_text(json.dumps(rj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    rp = Path(rj["run_path"])
    (rp / "trajectory").mkdir(parents=True, exist_ok=True)
    (rp / "trajectory/NOTES.md").write_text(
        f"# Ledger\n\n## H1: clean baseline ({best_eid})\n- Added normalized features.\n",
        encoding="utf-8",
    )
    lake = tmp_path / "lake-live"
    u_root = lake / "stage_b/u_local"

    status = run_housekeeper_tick(
        lane="live",
        state_root=sr,
        live_lake_root=lake,
        research_lake_root=tmp_path / "lake-res",
        transport=FakeWorkerTransport(running_by_host={"gpu16": set()}),
        worker_hosts=("gpu16",),
        tech_memory_mode="llm",
        llm_endpoint="http://127.0.0.1:1/v1/chat/completions",
        llm_model="phanrouter-PR-O-6.2-sol",
        llm_timeout_sec=1.5,
        allowed_scratch_roots=(scratch_root,),
        cleanup_lock_root=tmp_path / "cleanup_locks",
        u_local_root=u_root,
        process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
    )
    assert status["status"] == "ok"
    assert len(status["u_local_processed"]) == 1
    assert status["u_local_processed"][0]["run_id"] == rid
    tm = json.loads((u_root / rid / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert tm["mode_requested"] == "llm"
    assert tm["fallback_used"] is True
    assert tm["fallback_reason_code"] == "llm_endpoint_unavailable_fallback_deterministic"
    assert (u_root / rid / "DEV_BRIEF_NEXT.md").is_file()

    # Verify CLI parser accepts new housekeep LLM flags cleanly (zero SSH/host side effects)
    parsed = build_parser().parse_args(
        [
            "housekeep",
            "--lane",
            "live",
            "--tech-memory-mode",
            "llm",
            "--llm-endpoint",
            "http://172.28.4.3:4000/v1/chat/completions",
            "--llm-model",
            "phanrouter-PR-O-6.2-sol",
            "--llm-timeout-sec",
            "180",
            "--dry-run",
        ]
    )
    assert parsed.tech_memory_mode == "llm"
    assert parsed.llm_endpoint == "http://172.28.4.3:4000/v1/chat/completions"
    assert parsed.llm_model == "phanrouter-PR-O-6.2-sol"
    assert parsed.llm_timeout_sec == 180.0

    # Verify CLI `u-local --tech-memory-mode llm` runs end-to-end with clean bad-port fallback
    out_cli = tmp_path / "u_cli_fb"
    rc = cli_main(
        [
            "u-local",
            "--run-id",
            rid,
            "--output-dir",
            str(out_cli),
            "--state-root",
            str(sr),
            "--lane",
            "live",
            "--tech-memory-mode",
            "llm",
            "--llm-endpoint",
            "http://127.0.0.1:1/v1/chat/completions",
            "--llm-model",
            "phanrouter-PR-O-6.2-sol",
            "--llm-timeout-sec",
            "1.5",
        ]
    )
    assert rc == 0
    assert (out_cli / "DEV_BRIEF_NEXT.md").is_file()
    tm_cli = json.loads((out_cli / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert tm_cli["fallback_used"] is True
    assert tm_cli["fallback_reason_code"] == "llm_endpoint_unavailable_fallback_deterministic"
