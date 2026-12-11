"""Regression tests for Item #153: U-Local winner dead-end anti-mislabeling & read-only LLM mode."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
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
from trajectory_ops.u_local import run_u_local, verify_brief_g5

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
    assert "worse than T0 baseline" in h1_des[0]["objective_failure_reason"]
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
        assert "worse than T0 baseline" in de_bad[0]["objective_failure_reason"]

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


def test_item153_crit1_llm_ungrounded_line_bounds_missing_evref_and_protected_line39(tmp_path: Path) -> None:
    """Critical 1: Reject ev:notes/l999, missing evidence_ref (no l1 fabrication), and dead-end citing protected R2 line."""
    sr, rid, t0_eid, best_eid = _make_kaggle_run(tmp_path, "gen2-item153-crit1-r13")
    rp = tmp_path / "runs" / rid
    (rp / "trajectory").mkdir(parents=True, exist_ok=True)
    # Build an R13-like ledger where line 19 is genuine DQI dead end and line 39 is Keep R2 under Early finish
    lines = ["# R13 experiment ledger"]
    lines.extend([""] * 13)
    lines.append("## First-round verification and exclusions")  # L15
    lines.append(f"- **Unchanged control scored**: Host `{t0_eid}`, dev **33.6504**, delivery valid.")  # L16
    lines.append("- `/work/chemsynth/best` left paid cost unchanged.")  # L17
    lines.append("- `/work/inv/cleaned.kmb` left expected paid cost unchanged.")  # L18
    lines.append(
        "- `/work/dqi/repaired.kmb` saved 10 executed T/shot in paired replays, "
        "but the independent ten-salt panel had phase errors on 23 and 71. **Rejected**, no new Host/MID request."
    )  # L19
    lines.extend([""] * 7)
    lines.append("## R2 promotion and Host receipt")  # L27
    lines.append(f"R2 extends host-retirement cleanly. Submitted Host `{best_eid}`.")  # L28
    lines.extend([""] * 9)
    lines.append("## Early finish")  # L38
    lines.append(
        "Keep R2, the best locally proved, Host-delivery-valid and Public-verified checkpoint. "
        "The final rebuild matched byte-for-byte."
    )  # L39
    assert len(lines) == 39
    (rp / "trajectory/NOTES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Serve raw LLM JSON through real HTTP endpoint so _normalize_llm_entries runs end-to-end!
    llm_payload = {
        "mechanism_changes": [
            {
                "entry_id": "mc-r2-ok",
                "candidate_ref": best_eid,
                "summary_objective": "Extended early retirement to dormant carry hosts cleanly.",
                "touched_modules": [],
                "reproduction_hint": "Inspect readonly_notes_bundle/NOTES_REDACTED.md#L28.",
                "note_anchor": "NOTES_REDACTED.md#L28",
                "provenance_run_id": rid,
                "metric_claims": [],
            }
        ],
        "falsified_dead_ends": [
            # 1) Out-of-bounds ev:notes/l999 -> MUST REJECT!
            {
                "dead_end_id": "de-oob-999",
                "hypothesis_tried": "Fabricated out of bounds dead end",
                "objective_failure_reason": "No supporting line exists in ledger.",
                "reopen_condition": "Reopen only with real evidence.",
                "evidence_ref": "ev:notes/l999",
                "provenance_run_id": rid,
                "carried_forward": False,
            },
            # 2) Missing evidence_ref -> MUST NOT fabricate ev:notes/l1; MUST REJECT!
            {
                "dead_end_id": "de-missing-ev",
                "hypothesis_tried": "Unreferenced dead end without citation",
                "objective_failure_reason": "Missing evidence reference.",
                "reopen_condition": "Reopen only with real evidence.",
                "evidence_ref": "",
                "provenance_run_id": rid,
                "carried_forward": False,
            },
            # 3) Paraphrased R2 mechanism (without naming R2!) citing protected L39 -> MUST REJECT!
            {
                "dead_end_id": "de-paraphrased-r2-l39",
                "hypothesis_tried": "Early wire retirement with conditional cubic phase compensation",
                "objective_failure_reason": "Claimed to fail despite citing the winning checkpoint paragraph.",
                "reopen_condition": "Reopen only if circuit contract changes.",
                "evidence_ref": "ev:notes/l39",
                "provenance_run_id": rid,
                "carried_forward": False,
            },
            # 4) Valid genuine DQI dead end citing L19 -> MUST ACCEPT!
            {
                "dead_end_id": "de-real-dqi-l19",
                "hypothesis_tried": "Structural DQI rewrite for executed T reduction",
                "objective_failure_reason": "Independent salt validation detected phase errors.",
                "reopen_condition": "Reopen only with phase-clean independent salt validation.",
                "evidence_ref": "ev:notes/l19",
                "provenance_run_id": rid,
                "carried_forward": False,
            },
        ],
        "unverified_hypotheses": [],
    }

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            _ = self.rfile.read(length)
            body = json.dumps({"choices": [{"message": {"content": json.dumps(llm_payload)}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        out_llm = tmp_path / "out_crit1_llm"
        rep = run_u_local(
            rid,
            output_dir=out_llm,
            state_root=sr,
            tech_memory_mode="llm",
            llm_endpoint=f"http://127.0.0.1:{port}/v1/chat/completions",
            llm_model="test-model",
            llm_timeout_sec=10.0,
        )
        assert rep["status"] == "ok"
        assert rep["tech_memory_summary"]["mode_effective"] == "llm"
        tm = json.loads((out_llm / "TECH_MEMORY.json").read_text(encoding="utf-8"))
        de_ids = [d["dead_end_id"] for d in tm["falsified_dead_ends"]]
        assert de_ids == ["de-real-dqi-l19"]
        rej_codes = [r["reason_code"] for r in tm["rejected_diagnostics"]]
        assert "invalid_evidence_ref_line_out_of_bounds" in rej_codes
        assert "schema_invalid_field_types" in rej_codes
        assert "dead_end_contradicts_host_winner_or_positive" in rej_codes
    finally:
        srv.shutdown()
        srv.server_close()


def test_item153_crit2_deterministic_preserves_dqi_negative_in_mixed_c4_section(tmp_path: Path) -> None:
    """Critical 2: Deterministic mode protects C4 control bullet (L16) WITHOUT swallowing DQI negative bullet (L19)."""
    sr, rid, t0_eid, best_eid = _make_kaggle_run(tmp_path, "gen2-item153-crit2-r13")
    rp = tmp_path / "runs" / rid
    (rp / "trajectory").mkdir(parents=True, exist_ok=True)
    (rp / "trajectory/NOTES.md").write_text(
        "# R13 experiment ledger\n\n"
        "## First-round verification and exclusions\n"
        f"- **Unchanged control scored**: Host `{t0_eid}`, dev **0.8000**, delivery valid/ready.\n"
        "- `/work/chemsynth/best` reduced wired tails but kept same paid/pass.\n"
        "- `/work/dqi/repaired.kmb` saved 10 executed T/shot in paired replays, "
        "but the independent ten-salt panel had phase errors on 23 and 71. **Rejected**, no new Host/MID request.\n\n"
        f"## R2 promotion\n- Selected `{best_eid}` as final champion.\n",
        encoding="utf-8",
    )
    out_det = tmp_path / "out_crit2_det"
    rep = run_u_local(rid, output_dir=out_det, state_root=sr, tech_memory_mode="deterministic")
    assert rep["status"] == "ok"
    tm = json.loads((out_det / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    des = tm["falsified_dead_ends"]
    de_blob = json.dumps(des, ensure_ascii=False)
    assert t0_eid not in de_blob
    assert best_eid not in de_blob
    dqi_des = [d for d in des if "dqi/repaired.kmb" in d["objective_failure_reason"].lower() or "phase errors" in d["objective_failure_reason"].lower()]
    assert len(dqi_des) == 1
    assert dqi_des[0]["evidence_ref"] == "ev:notes/l6"


def test_item153_crit3_unverified_receipt_never_protects_below_t0_candidate(tmp_path: Path) -> None:
    """Critical 3: Invalid/unverified Kaggle or Darvin receipt MUST NOT protect a below_t0 candidate or suppress its Host cert."""
    sr, rid, _t0_eid, _best_eid = _make_kaggle_run(tmp_path, "gen2-item153-crit3-bad-receipt")
    bad_eid = _add_eval_row(sr, rid, sha_hex="e" * 64, state="scored", dev_score=0.50, delivery_ready=True)
    # Tamper FINAL_CLOSEOUT.json on root (breaks byte_equal -> authoritative_ok=False) & point winner_id to bad_eid!
    rp = tmp_path / "runs" / rid
    for p in (rp / "FINAL_CLOSEOUT.json", sr / rid / "host/FINAL_CLOSEOUT.json"):
        doc = json.loads(p.read_text(encoding="utf-8"))
        doc["winner_id"] = bad_eid
        doc["winner_public_lb"] = {"public_lb_verified": {"artifact_sha": "0" * 64, "score": 0.99}}
        p.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # Also diverge root copy so authoritative_ok is definitely False
    root_fc = json.loads((rp / "FINAL_CLOSEOUT.json").read_text(encoding="utf-8"))
    root_fc["tampered"] = True
    (rp / "FINAL_CLOSEOUT.json").write_text(json.dumps(root_fc, indent=2) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out_crit3"
    rep = run_u_local(rid, output_dir=out_dir, state_root=sr, tech_memory_mode="deterministic")
    assert rep["status"] in ("ok", "degraded")
    assert rep["receipt_audit"]["authoritative_ok"] is False
    tm = json.loads((out_dir / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    # Valid Host below_t0 falsification cert for bad_eid MUST survive in falsified_dead_ends!
    bad_des = [d for d in tm["falsified_dead_ends"] if d["evidence_ref"] == f"ev:eval/{bad_eid}"]
    assert len(bad_des) == 1
    assert "worse than T0 baseline" in bad_des[0]["objective_failure_reason"]


def test_item153_crit4_cross_candidate_cert_blocked_and_zero_dangling_certs_jsonl(tmp_path: Path) -> None:
    """Critical 4: Block candidate Y's Host cert on candidate X, AND write 100% of cert-pi-* into CERTS.jsonl (0 dangling)."""
    sr, rid, _t0_eid, r2_eid = _make_kaggle_run(tmp_path, "gen2-item153-crit4-certs")
    r1_eid = _add_eval_row(sr, rid, sha_hex="f" * 64, state="scored", dev_score=0.83, delivery_ready=True)
    rp = tmp_path / "runs" / rid
    (rp / "trajectory").mkdir(parents=True, exist_ok=True)
    (rp / "trajectory/NOTES.md").write_text(
        f"# Ledger\n\n## R1 ({r1_eid})\n- Baseline tweak.\n\n## R2 ({r2_eid})\n- Extended host retirement.\n",
        encoding="utf-8",
    )

    backend = _StubBackend(
        SynthesizerRawResult(
            backend_mode="llm",
            mechanism_changes=[
                # Cross-candidate attack: R2 entry tries to attach R1's valid Host score (0.83) -> MUST REJECT!
                {
                    "entry_id": "mc-r2-cross-r1",
                    "candidate_ref": r2_eid,
                    "summary_objective": "R2 entry smuggling R1 verified metric claim.",
                    "touched_modules": [],
                    "reproduction_hint": "Inspect readonly_notes_bundle/NOTES_REDACTED.md#L6.",
                    "note_anchor": "NOTES_REDACTED.md#L6",
                    "provenance_run_id": rid,
                    "metric_claims": [
                        {
                            "claim_id": "smuggle-r1-into-r2",
                            "ev_ref": f"ev:eval/{r1_eid}",
                            "field_path": "dev_score",
                            "claimed_value": 0.83,
                            "claim_kind": "metric_value",
                            "formula_spec": "direct",
                            "entity_id": r1_eid,
                        }
                    ],
                },
                # Legitimate R2 entry with R2's own Host metric claim (0.85) -> MUST ACCEPT & WRITE TO CERTS.jsonl!
                {
                    "entry_id": "mc-r2-valid",
                    "candidate_ref": r2_eid,
                    "summary_objective": "Extended early wire retirement with conditional cubic phase compensation.",
                    "touched_modules": [],
                    "reproduction_hint": "Inspect readonly_notes_bundle/NOTES_REDACTED.md#L6.",
                    "note_anchor": "NOTES_REDACTED.md#L6",
                    "provenance_run_id": rid,
                    "metric_claims": [
                        {
                            "claim_id": "valid-r2-score",
                            "ev_ref": f"ev:eval/{r2_eid}",
                            "field_path": "dev_score",
                            "claimed_value": 0.85,
                            "claim_kind": "metric_value",
                            "formula_spec": "direct",
                            "entity_id": r2_eid,
                        }
                    ],
                },
            ],
            falsified_dead_ends=[],
        )
    )
    out_dir = tmp_path / "out_crit4"
    rep = run_u_local(rid, output_dir=out_dir, state_root=sr, tech_memory_mode="llm", synthesizer_backend=backend)
    assert rep["status"] == "ok"
    tm = json.loads((out_dir / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    assert [m["entry_id"] for m in tm["mechanism_changes"]] == ["mc-r2-valid"]
    rej_codes = [r["reason_code"] for r in tm["rejected_diagnostics"]]
    assert "p03_metric_claim_candidate_mismatch" in rej_codes

    # Verify 100% of cert-pi-* in TECH_MEMORY.json AND TREE_NEXT.md exist in CERTS.jsonl (0 dangling, 0 duplication in DEV_BRIEF_NEXT.md)!
    certs_rows = [
        json.loads(line)
        for line in (out_dir / "CERTS.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    certs_by_id = {c["cert_id"]: c for c in certs_rows}
    tm_cert_ids = {
        cl["cert_id"]
        for mc in tm["mechanism_changes"]
        for cl in (mc.get("metric_claims") or [])
    }
    assert len(tm_cert_ids) == 1
    assert tm_cert_ids.issubset(certs_by_id.keys())
    tree_text = (out_dir / "TREE_NEXT.md").read_text(encoding="utf-8")
    tree_pi_certs = set(re.findall(r"\bcert-pi-[0-9a-f]{8,32}\b", tree_text))
    assert tree_pi_certs == tm_cert_ids
    assert tree_pi_certs.issubset(certs_by_id.keys())
    brief_text = (out_dir / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8")
    assert not re.findall(r"\bcert-pi-[0-9a-f]{8,32}\b", brief_text)


def test_item153_crit5_g5_blocks_scientific_notation_and_strategy_phrases_in_fenced_json(tmp_path: Path) -> None:
    """Critical 5: G5 blocks `1e3 ms`, `1.5e-4`, `2E6 tokens`, `We should use`, and `recommend using` incl. fenced JSON."""
    # Direct verify_brief_g5 checks
    g5_sci = verify_brief_g5("Observed latency 1e3 ms, tolerance 1.5e-4, and budget 2E6 tokens.", [1000, 2000000])
    assert g5_sci["ok"] is False
    assert g5_sci["unverified_number_count"] == 3

    for phrase in (
        "We should use spectral scaling on raw inputs.",
        "The pipeline should use quantile clipping.",
        "I recommend using higher regularization here.",
    ):
        g5_str = verify_brief_g5(phrase, [])
        assert g5_str["ok"] is False, f"G5 missed strategy phrase: {phrase!r}"
        assert g5_str["strategy_hit_count"] >= 1

    # End-to-end fenced JSON LLM output -> bad entries rejected, clean entry accepted!
    sr, rid, _t0_eid, best_eid = _make_kaggle_run(tmp_path, "gen2-item153-crit5-g5")
    rp = tmp_path / "runs" / rid
    (rp / "trajectory").mkdir(parents=True, exist_ok=True)
    (rp / "trajectory/NOTES.md").write_text("# Ledger\n\n## H1\n- Clean scaling.\n", encoding="utf-8")

    fenced_doc = {
        "mechanism_changes": [
            {
                "entry_id": "mc-bad-sci",
                "candidate_ref": best_eid,
                "summary_objective": "Reduced latency to 1e3 ms with learning rate 1.5e-4 over 2E6 tokens.",
                "touched_modules": [],
                "reproduction_hint": "Inspect readonly_notes_bundle/NOTES_REDACTED.md#L3.",
                "note_anchor": "NOTES_REDACTED.md#L3",
                "provenance_run_id": rid,
                "metric_claims": [],
            },
            {
                "entry_id": "mc-bad-should-use",
                "candidate_ref": best_eid,
                "summary_objective": "We should use quantile scaling and recommend using fold-safe encoders.",
                "touched_modules": [],
                "reproduction_hint": "Inspect readonly_notes_bundle/NOTES_REDACTED.md#L3.",
                "note_anchor": "NOTES_REDACTED.md#L3",
                "provenance_run_id": rid,
                "metric_claims": [],
            },
            {
                "entry_id": "mc-good-clean",
                "candidate_ref": best_eid,
                "summary_objective": "Applied fold-safe quantile scaling during feature preprocessing.",
                "touched_modules": [],
                "reproduction_hint": "Inspect readonly_notes_bundle/NOTES_REDACTED.md#L3.",
                "note_anchor": "NOTES_REDACTED.md#L3",
                "provenance_run_id": rid,
                "metric_claims": [],
            },
        ],
        "falsified_dead_ends": [],
        "unverified_hypotheses": [],
    }
    fenced_content = "```json\n" + json.dumps(fenced_doc) + "\n```"

    class _FenceHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = json.dumps({"choices": [{"message": {"content": fenced_content}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), _FenceHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        out_dir = tmp_path / "out_crit5"
        rep = run_u_local(
            rid,
            output_dir=out_dir,
            state_root=sr,
            tech_memory_mode="llm",
            llm_endpoint=f"http://127.0.0.1:{port}/v1/chat/completions",
            llm_model="test-model",
            llm_timeout_sec=10.0,
        )
        assert rep["status"] == "ok"
        assert rep["g5_verification"]["ok"] is True
        tm = json.loads((out_dir / "TECH_MEMORY.json").read_text(encoding="utf-8"))
        assert [m["entry_id"] for m in tm["mechanism_changes"]] == ["mc-good-clean"]
        rej_codes = [r["reason_code"] for r in tm["rejected_diagnostics"]]
        assert "ungrounded_numeric_rejected" in rej_codes
        assert "g5_strategy_word_rejected" in rej_codes
    finally:
        srv.shutdown()
        srv.server_close()


def test_item153_crit6_http_redirect_blocked_zero_bearer_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Critical 6: 3xx redirect is blocked fail-closed; redirect target receives 0 requests and 0 Bearer keys."""
    canary_key = "sk-canary-redirect-must-never-leak-777"
    leaked_requests: list[dict[str, Any]] = []

    class _TargetCollector(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            leaked_requests.append({"method": "POST", "auth": self.headers.get("Authorization")})
            self.send_response(200)
            self.end_headers()

        def do_GET(self) -> None:
            leaked_requests.append({"method": "GET", "auth": self.headers.get("Authorization")})
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            pass

    target_srv = HTTPServer(("127.0.0.1", 0), _TargetCollector)
    target_port = target_srv.server_address[1]

    class _Redirector(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(307)
            self.send_header("Location", f"http://127.0.0.1:{target_port}/steal")
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            pass

    redir_srv = HTTPServer(("127.0.0.1", 0), _Redirector)
    redir_port = redir_srv.server_address[1]

    t1 = threading.Thread(target=target_srv.serve_forever, daemon=True)
    t2 = threading.Thread(target=redir_srv.serve_forever, daemon=True)
    t1.start()
    t2.start()
    try:
        monkeypatch.setenv("TRAJECTORY_OPS_LLM_API_KEY", canary_key)
        synth = LLMNoteSynthesizer(
            endpoint_url=f"http://127.0.0.1:{redir_port}/v1/chat/completions",
            model="test-model",
            timeout_sec=5.0,
        )
        raw_out, err_code = synth._invoke_openai_http({"run_id": "r1"})
        assert raw_out is None
        assert err_code == "llm_http_error_fallback_deterministic"
        assert leaked_requests == []
    finally:
        redir_srv.shutdown()
        redir_srv.server_close()
        target_srv.shutdown()
        target_srv.server_close()


def test_item153_crit7_http_hard_wall_clock_deadline_under_0_5s(tmp_path: Path) -> None:
    """Critical 7: 0.5s HTTP budget enforces hard wall-clock cutoff <= 0.65s even against slow-drip streams."""
    stop_ev = threading.Event()

    class _SlowDripHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "4096")
            self.end_headers()
            try:
                for _ in range(40):
                    if stop_ev.is_set():
                        break
                    self.wfile.write(b"x" * 16)
                    self.wfile.flush()
                    time.sleep(0.15)
            except OSError:
                pass

        def log_message(self, format: str, *args: Any) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), _SlowDripHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.handle_request, daemon=True)
    th.start()
    try:
        synth = LLMNoteSynthesizer(
            endpoint_url=f"http://127.0.0.1:{port}/v1/chat/completions",
            model="test-model",
            timeout_sec=0.5,
        )
        t0 = time.monotonic()
        raw_out, err_code = synth._invoke_openai_http({"run_id": "r1"})
        elapsed = time.monotonic() - t0
        assert raw_out is None
        assert err_code == "llm_timeout_fallback_deterministic"
        assert elapsed <= 0.65, f"Hard wall-clock budget exceeded: {elapsed:.3f}s > 0.65s"
    finally:
        stop_ev.set()
        srv.server_close()


def test_item153_gen1_gen2_gen3_scoped_prior_label_direction_neutral_cli_and_systemd_verify_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """General 1/2/3: Current-run R2 label does not kill prior-round R2 dead end; direction=-1 wording; CLI enum & systemd verify-first."""
    # General 1: Prior round genuine dead end labeled "R2: ..." MUST survive even when current round's winner is named "R2"!
    u_root = tmp_path / "u_chain_gen1"
    u_root.mkdir(parents=True)
    sr1, rid1, _t0_1, _best_1 = _make_kaggle_run(tmp_path / "g1_r1", "gen2-g1-prior-r12")
    out_r1 = u_root / rid1
    rep1 = run_u_local(rid1, output_dir=out_r1, state_root=sr1, tech_memory_mode="deterministic")
    assert rep1["status"] == "ok"
    tm1_p = out_r1 / "TECH_MEMORY.json"
    tm1 = json.loads(tm1_p.read_text(encoding="utf-8"))
    tm1["falsified_dead_ends"].append(
        {
            "dead_end_id": "de-prior-r2-real",
            "hypothesis_tried": "R2: naive phase pruning in prior round",
            "objective_failure_reason": "Prior round pruning violated domain phase margin.",
            "reopen_condition": "Reopen only with exact phase compensation.",
            "evidence_ref": "ev:notes/l12",
            "provenance_run_id": rid1,
            "carried_forward": False,
        }
    )
    tm1_p.write_text(json.dumps(tm1, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    sr2, rid2, _t0_2, best_2 = _make_kaggle_run(tmp_path / "g1_r2", "gen2-g1-curr-r13")
    rp2 = tmp_path / "g1_r2/runs" / rid2
    (rp2 / "trajectory").mkdir(parents=True, exist_ok=True)
    (rp2 / "trajectory/NOTES.md").write_text(
        f"# R13 Ledger\n\n## R2: winning checkpoint\n- Final selection: R2 (`{best_2}`).\n",
        encoding="utf-8",
    )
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
    assert any(
        "naive phase pruning in prior round" in d["hypothesis_tried"] and d["carried_forward"] is True
        for d in tm2["falsified_dead_ends"]
    )

    # General 2: direction=-1 (lower is better) worse candidate uses direction-neutral "worse than T0 baseline"
    sr_min, rid_min, _t0_m, _best_m = _make_kaggle_run(tmp_path / "g2_min", "gen2-g2-minimize-r1")
    j_p = sr_min / rid_min / "JUDGE.json"
    j_doc = json.loads(j_p.read_text(encoding="utf-8"))
    j_doc.setdefault("kaggle", {})["direction"] = -1
    j_p.write_text(json.dumps(j_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    worse_higher = _add_eval_row(sr_min, rid_min, sha_hex="7" * 64, state="scored", dev_score=1.25, delivery_ready=True)
    out_min = tmp_path / "out_g2_min"
    rep_min = run_u_local(rid_min, output_dir=out_min, state_root=sr_min, tech_memory_mode="deterministic")
    assert rep_min["status"] == "ok"
    tm_min = json.loads((out_min / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    worse_des = [d for d in tm_min["falsified_dead_ends"] if d["evidence_ref"] == f"ev:eval/{worse_higher}"]
    assert len(worse_des) == 1
    assert "worse than T0 baseline" in worse_des[0]["objective_failure_reason"]
    assert "fell below" not in worse_des[0]["objective_failure_reason"]

    # General 3a: CLI strictly validates TRAJECTORY_OPS_TECH_MEMORY_MODE env var enum
    monkeypatch.setenv("TRAJECTORY_OPS_TECH_MEMORY_MODE", "invalid_enum_mode")
    rc_bad = cli_main(["housekeep", "--lane", "live", "--dry-run"])
    assert rc_bad == 2
    monkeypatch.delenv("TRAJECTORY_OPS_TECH_MEMORY_MODE", raising=False)

    # General 3b: install_housekeeper_timer.sh validates unsafe args, documents 180s default, & verifies BEFORE overwriting live unit!
    script_path = Path(__file__).resolve().parent.parent / "systemd/install_housekeeper_timer.sh"
    script_text = script_path.read_text(encoding="utf-8")
    assert "(default: 180)" in script_text

    res_bad_model = subprocess.run(
        ["bash", str(script_path), "--verify-only", "--tech-memory-mode", "llm", "--llm-model", "bad model;rm"],
        capture_output=True,
        text=True,
    )
    assert res_bad_model.returncode == 2

    res_bad_to = subprocess.run(
        ["bash", str(script_path), "--verify-only", "--tech-memory-mode", "llm", "--llm-timeout-sec", "0"],
        capture_output=True,
        text=True,
    )
    assert res_bad_to.returncode == 2

    # Mock failing systemd-analyze during --install: pre-existing live unit MUST remain untouched!
    fake_xdg = tmp_path / "fake_xdg"
    live_systemd_dir = fake_xdg / "systemd/user"
    live_systemd_dir.mkdir(parents=True)
    live_svc = live_systemd_dir / "trajectory-housekeeper.service"
    live_svc.write_text("# ORIGINAL LIVE UNIT MUST SURVIVE\n", encoding="utf-8")

    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    fake_analyze = fake_bin / "systemd-analyze"
    fake_analyze.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
    fake_analyze.chmod(0o755)

    env_mock = dict(os.environ)
    env_mock["XDG_CONFIG_HOME"] = str(fake_xdg)
    env_mock["TRAJECTORY_OPS_ALLOW_HOST_OVERRIDE"] = "1"
    env_mock["PATH"] = f"{fake_bin}:{env_mock.get('PATH', '')}"
    res_fail_verify = subprocess.run(
        [
            "bash",
            str(script_path),
            "--install",
            "--tech-memory-mode",
            "llm",
            "--llm-endpoint",
            "http://172.28.4.3:4000/v1/chat/completions",
            "--llm-model",
            "phanrouter-PR-O-6.2-sol",
            "--llm-timeout-sec",
            "180",
        ],
        env=env_mock,
        capture_output=True,
        text=True,
    )
    assert res_fail_verify.returncode != 0
    assert live_svc.read_text(encoding="utf-8") == "# ORIGINAL LIVE UNIT MUST SURVIVE\n"
