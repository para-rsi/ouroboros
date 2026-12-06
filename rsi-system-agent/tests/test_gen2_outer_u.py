"""Comprehensive unit and adversarial tests for Gen 2 Outer-U (local mode, Plan v2)."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "integrations") not in sys.path:
    sys.path.insert(0, str(REPO / "integrations"))

from gen2_harness.contracts import artifact_hash, digest
from integrations.gen2_ops._host import write_object
from integrations.gen2_thin.board import write_late_scores
from integrations.gen2_thin.box import Docker, Limits
from integrations.gen2_thin.outer_u import (
    CANDIDATE_TELEMETRY_CAP_BYTES,
    EVIDENCE_TOTAL_BUDGET_BYTES,
    _compact_telemetry,
    apply_outer_u,
    check_numeric_grounding,
    run_outer_u,
)
from scripts import gen2_outer_u as cli_mod


def _make_artifact_dir(parent: Path, cid: str, entry: str, payload: bytes) -> dict:
    folder = parent / cid
    folder.mkdir(parents=True, exist_ok=True)
    ep = folder / entry
    ep.write_bytes(payload)
    return {
        "kind": "directory",
        "entry": entry,
        "sha256": artifact_hash(folder),
        "entry_sha256": digest(ep),
    }


def _build_synthetic_run(
    tmp_path: Path,
    *,
    run_id: str = "gen2-r12b-fixture",
    producer_kind: str = "direct_zip",
    task: str = "kaggle",
    competition: str = "google-verifiable-quantum-circuit-compilation",
    metric: str = "google_quantum_ai_metric",
    direction: int = 1,
    min_effect: float = 1e-6,
    t0_dev: float = 33.60937542722001,
    candidates: list[dict] | None = None,
    seal_refs: list[str] | None = None,
    outbox_items: list[dict] | None = None,
    public_lb: dict | None = None,
    adopted_lb: dict | None = None,
    work_entry_payload: bytes | None = None,
    manual_selection_required: bool = True,
    trajectory_seal_override: dict | None = None,
    corrupt_root_closeout: bool = False,
) -> tuple[Path, Path, dict[str, dict]]:
    state_root = tmp_path / "state"
    state_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    private = state_root / run_id
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    host = private / "host"
    (host / "eval").mkdir(mode=0o700, parents=True, exist_ok=True)
    (host / "promoted").mkdir(mode=0o700, parents=True, exist_ok=True)
    (host / "evidence").mkdir(mode=0o700, parents=True, exist_ok=True)
    (private / "kaggle-outbox/items").mkdir(mode=0o700, parents=True, exist_ok=True)

    run_dir = tmp_path / "runs" / run_id
    (run_dir / "work/candidate").mkdir(parents=True, exist_ok=True)
    (run_dir / "trajectory").mkdir(parents=True, exist_ok=True)
    (run_dir / "public-config").mkdir(parents=True, exist_ok=True)

    entry = "submission.zip" if producer_kind == "direct_zip" else ("train.py" if producer_kind == "csv" else "notebook.ipynb")
    t0_dir = tmp_path / "t0_src"
    t0_ident = _make_artifact_dir(t0_dir, "t0", entry, b"t0-baseline-bytes")

    if candidates is None:
        candidates = [
            {
                "id": "e-c300000000000001",
                "dev_score": 33.64952906978874,
                "salt2_score": 33.666631451379814,
                "payload": b"c3-zip-payload-v1",
                "note": "C3 structural PR639 heads",
            },
            {
                "id": "e-c400000000000002",
                "dev_score": 33.65040585813676,
                "salt2_score": 33.667510635771514,
                "payload": b"c4-zip-payload-v2",
                "note": "C4 bank-0 reschedule",
            },
            {
                "id": "e-c800000000000003",
                "dev_score": 33.25744601448522,
                "salt2_score": 33.274348357008265,
                "payload": b"c8-strict-xor-regressed",
                "note": "C8 strict XOR workspace regression",
            },
        ]

    cand_meta: dict[str, dict] = {}
    for idx, c in enumerate(candidates):
        cid = c["id"]
        ident = _make_artifact_dir(host / "promoted", cid, entry, c["payload"])
        test_pred_rel = None
        pred_sha = {}
        canonical_sha = ident["entry_sha256"] if producer_kind == "direct_zip" else ident["sha256"]
        if producer_kind == "csv":
            csv_dir = host / "evidence" / cid
            csv_dir.mkdir(parents=True, exist_ok=True)
            csv_file = csv_dir / "test_pred.csv"
            csv_bytes = c.get("csv_payload", b"id,pred\n1,0.5\n")
            csv_file.write_bytes(csv_bytes)
            test_pred_rel = f"evidence/{cid}/test_pred.csv"
            csv_sha = digest(csv_file)
            pred_sha = {"test_pred": csv_sha}
            canonical_sha = csv_sha
            delivery = c.get("delivery", {"delivery_ready": True, "csv_schema_passed": True})
        elif producer_kind == "type_c":
            delivery = c.get("delivery", {"delivery_ready": True, "type_c_static_and_staged_smoke": True})
        else:
            delivery = c.get("delivery", {"delivery_valid": True, "delivery_ready": True, "valid": True})

        telemetry = c.get("telemetry")
        if telemetry is None and "salt2_score" in c:
            telemetry = {
                "eval_wall_sec": 120.5,
                "sample_count": 3,
                "breakdown": {
                    "samples": [
                        {
                            "salt": "2",
                            "score": c["salt2_score"],
                            "valid": True,
                            "tracks": {
                                "dfthcsos": {"num_qubits": 405, "toffoli_count": 12824.995680373257, "status": "PASS"},
                                "dqi": {"num_qubits": 900, "toffoli_count": 316120.47, "value_errors": 0, "phase_errors": 0, "status": "PASS"},
                            },
                        }
                    ]
                },
            }
        row = {
            "id": cid,
            "state": c.get("state", "scored"),
            "dev_score": c["dev_score"],
            "proxy_score": None,
            "identity": ident,
            "delivery": delivery,
            "note": c.get("note", ""),
            "oof": None,
            "test_pred": test_pred_rel,
            "prediction_sha": pred_sha,
            "queued_at": 1796560000.0 + idx * 100.0,
            "telemetry": telemetry,
        }
        write_object(host / "eval" / f"{cid}.json", row)
        cand_meta[cid] = {"identity": ident, "canonical_sha": canonical_sha, "row": row}

    if seal_refs is None:
        seal_refs = [candidates[0]["id"], candidates[1]["id"]] if len(candidates) >= 2 else [candidates[0]["id"]]
    seats = {cid: cand_meta[cid]["identity"] for cid in seal_refs}
    art_shas = {cid: cand_meta[cid]["canonical_sha"] for cid in seal_refs}

    if outbox_items is None and producer_kind == "direct_zip" and "e-c300000000000001" in cand_meta:
        outbox_items = [
            {
                "id": "item-c3-mid",
                "account": "aodiwang",
                "action": "mid",
                "competition": competition,
                "candidate_id": "e-c300000000000001",
                "artifact_sha": cand_meta["e-c300000000000001"]["canonical_sha"],
                "ref": "59443621",
                "phase": "scored",
                "public_score": 33.66662,
                "scored_at": 1796566056.48,
                "submit_attempted": 1796564216.77,
            }
        ]
    for item in outbox_items or ():
        write_object(private / "kaggle-outbox/items" / f"{item['id']}.json", item)

    if public_lb is not None:
        write_object(host / "PUBLIC_LB.json", public_lb)
    if adopted_lb is not None:
        write_object(host / "ADOPTED_LB.json", adopted_lb)

    first_cid = seal_refs[0]
    seal = {
        "refs": seal_refs,
        "seats": seats,
        "artifact_sha256s": art_shas,
        "deduplicated_candidates": [],
        "reason": "highest_verified_public_lb",
        "dev_score": cand_meta[first_cid]["row"]["dev_score"],
        "t0_dev_score": t0_dev,
        "beats_t0": True,
        "is_t0_fallback": False,
        "delivery": cand_meta[first_cid]["row"]["delivery"],
        "sealed_at": 1796570942.166799,
        "task": task,
    }
    closeout = {
        "schema": "gen2-final-closeout-v1",
        "competition": competition,
        "account": "aodiwang",
        "winner_id": first_cid,
        "beats_t0": True,
        "is_t0_fallback": False,
        "t0_dev_score": t0_dev,
        "winner_dev_score": cand_meta[first_cid]["row"]["dev_score"],
        "seal_reason": seal["reason"],
        "manual_selection_required": manual_selection_required,
        "selection_confirmation": {
            "account": "aodiwang",
            "confirmed": not manual_selection_required,
            "confirmed_refs": [],
            "manual_selection_required": manual_selection_required,
            "status": "unconfirmed" if manual_selection_required else "confirmed",
            "unconfirmed_seats": seal_refs if manual_selection_required else [],
            "warning": "manual_selection_required: confirm before deadline" if manual_selection_required else None,
        },
        "submissions": outbox_items or [],
        "closed_at": 1796570951.428,
    }
    delivery_doc = {"schema": "gen2-delivery-v1", "seal": seal, "closeout": closeout}
    for d in (host, run_dir):
        write_object(d / "SEAL.json", seal)
        write_object(d / "FINAL_CLOSEOUT.json", closeout)
        write_object(d / "DELIVERY.json", delivery_doc)
    if corrupt_root_closeout:
        (run_dir / "SEAL.json").write_text(json.dumps({**seal, "reason": "tampered"}), encoding="utf-8")

    traj_seal = trajectory_seal_override if trajectory_seal_override is not None else {**seal, "sealed_at": 1796570935.785}
    write_object(run_dir / "trajectory/FINAL_SELECTION_RECEIPT.json", traj_seal)
    (run_dir / "trajectory/NOTES.md").write_text("# Notes\nC3 improved chemistry; C8 regressed on strict XOR.\n", encoding="utf-8")

    if work_entry_payload is not None:
        (run_dir / "work/candidate" / entry).write_bytes(work_entry_payload)

    write_object(private / "RUN.json", {
        "run_id": run_id,
        "run_path": str(run_dir),
        "phase": "sealed",
        "box_stopped": True,
        "writer_exited_at": 1796570956.604,
        "direction": direction,
        "competition_deadline_utc": "2027-01-20T23:59:00Z",
        "research_stop": "research_deadline",
        "baseline_source": str(t0_dir / "t0"),
        "t0": {
            "id": "e-t000000000000000",
            "dev_score": t0_dev,
            "identity": t0_ident,
        },
    })
    write_object(private / "JUDGE.json", {
        "task": task,
        "kaggle": {
            "competition": competition,
            "type": producer_kind,
            "metric": metric,
            "min_effect": min_effect,
            "model": "gpt-6.2-astra",
        },
    })
    return state_root, run_dir, cand_meta


class _FakeProc:
    def __init__(self, rc: int = 0, timeout: bool = False):
        self._rc = rc
        self._timeout = timeout

    def wait(self, timeout=None):
        if self._timeout:
            self._timeout = False
            raise subprocess.TimeoutExpired(cmd="docker", timeout=timeout or 1)
        return self._rc


def _make_fake_docker_factory(on_create, *, rc: int = 0, timeout: bool = False):
    events = {"created": [], "stopped": [], "removed": []}

    class FakeDocker:
        def __init__(self, image, **_kwargs):
            self.image = image

        def create(self, name, command, *, work, scratch, sockets, public, assets, limits, lease=None, model_only=False):
            assert lease is None, "Outer-U MUST pass lease=None"
            assert model_only is True, "Outer-U MUST pass model_only=True"
            events["created"].append({"name": name, "work": Path(work), "scratch": Path(scratch), "public": public, "command": command})
            on_create(Path(work), public)
            return "a" * 64

        def attach(self, container, log):
            return _FakeProc(rc=rc, timeout=timeout)

        def stop(self, container):
            events["stopped"].append(container)
            return "not_running"

        def remove(self, container):
            events["removed"].append(container)

    return FakeDocker, events


def test_r12b_real_schema_replay_promotes_c3_and_catches_c8_regression(tmp_path):
    state_root, run_dir, cand_meta = _build_synthetic_run(
        tmp_path,
        work_entry_payload=b"c8-strict-xor-regressed",
        trajectory_seal_override={"refs": ["e-c400000000000002"], "reason": "best_delivery_checked_development", "seats": {}, "dev_score": 33.65040585813676, "sealed_at": 1796570935.0},
    )
    out_dir = tmp_path / "out"
    report = run_outer_u(
        mode="local",
        run_id="gen2-r12b-fixture",
        run_dir=run_dir,
        state_root=state_root,
        out_dir=out_dir,
        epsilon_dev="0.0001",
        lb_subscore_salt="2",
        lb_subscore_tol="0.0001",
        no_pi=True,
    )
    assert report["status"] == "degraded"  # no_pi mechanical mode
    assert report["promotion"]["action"] == "promote"
    assert report["promotion"]["selected_candidate_id"] == "e-c300000000000001"
    assert report["promotion"]["public_lb"]["score"] == "33.66662"
    assert report["promotion"]["ruler_correlation"] == "correlated"
    assert report["workspace_selection_regressed"]["detected"] is True
    assert report["workspace_selection_regressed"]["candidate_id"] == "e-c800000000000003"
    assert report["workspace_selection_regressed"]["dev_delta_vs_best_sealed_rounded"] == -0.39296
    assert report["divergence"]["detected"] is True
    assert any(pa["action"] == "manual_selection_required" for pa in report["pending_actions"])
    assert report["evidence_view_bytes"] <= EVIDENCE_TOTAL_BUDGET_BYTES


def test_counterfactual_admitted_host_c4_receipt_promotes_c4(tmp_path):
    state_root, run_dir, cand_meta = _build_synthetic_run(tmp_path)
    # Write trusted Host-adopted receipt inside protected 0700 private/host/ADOPTED_LB.json
    # using integer ref and 33.6675 JSON number (P0-4 int/str ref & Decimal normalization).
    write_object(state_root / "gen2-r12b-fixture/host/ADOPTED_LB.json", {
        "receipts": [
            {
                "trusted_upload_binding": True,
                "competition": "google-verifiable-quantum-circuit-compilation",
                "account": "aodiwang",
                "candidate_id": "e-c400000000000002",
                "artifact_sha": cand_meta["e-c400000000000002"]["canonical_sha"],
                "ref": 59448561,
                "status": "COMPLETE",
                "public_score": 33.6675,
                "observed_at": 1796573883.0,
            }
        ]
    })
    out_dir = tmp_path / "out"
    report = run_outer_u(
        mode="local",
        run_id="gen2-r12b-fixture",
        run_dir=run_dir,
        state_root=state_root,
        out_dir=out_dir,
        epsilon_dev="0.0001",
        lb_subscore_salt="2",
        lb_subscore_tol="0.0001",
        no_pi=True,
    )
    assert report["promotion"]["action"] == "promote"
    assert report["promotion"]["selected_candidate_id"] == "e-c400000000000002"
    assert report["promotion"]["public_lb"]["ref"] == "59448561"
    assert report["promotion"]["public_lb"]["score"] == "33.6675"


def test_unverified_operator_file_never_promotes_c4(tmp_path):
    state_root, run_dir, cand_meta = _build_synthetic_run(tmp_path)
    advisory = tmp_path / "main_submit_receipt.json"
    advisory.write_text(json.dumps({
        "schema": "gen2-main-submit-receipt-v1",
        "competition": "google-verifiable-quantum-circuit-compilation",
        "selected_for_main": "C4",
        "aodiwang_c4": {
            "account": "aodiwang",
            "ref": 59448561,
            "sha256": cand_meta["e-c400000000000002"]["canonical_sha"],
            "status": "COMPLETE",
            "public_score": 33.6675,
        },
        "zhitaoz_main": {
            "account": "zhitaoz",
            "ref": 59449585,
            "status": "PENDING",
            "public_score": None,
        },
    }), encoding="utf-8")
    out_dir = tmp_path / "out"
    report = run_outer_u(
        mode="local",
        run_id="gen2-r12b-fixture",
        run_dir=run_dir,
        state_root=state_root,
        out_dir=out_dir,
        advisory_notes=[advisory],
        epsilon_dev="0.0001",
        no_pi=True,
    )
    assert report["promotion"]["selected_candidate_id"] == "e-c300000000000001"
    assert len(report["unresolved_claims"]) == 1
    assert report["unresolved_claims"][0]["status"] == "late_claim_unverified"
    assert report["unresolved_claims"][0]["promotion_authority"] is False


def test_forged_c4_lb_rejected_by_lb_dev_subscore_consistency(tmp_path):
    state_root, run_dir, cand_meta = _build_synthetic_run(tmp_path)
    write_object(state_root / "gen2-r12b-fixture/host/ADOPTED_LB.json", {
        "receipts": [
            {
                "trusted_upload_binding": True,
                "competition": "google-verifiable-quantum-circuit-compilation",
                "account": "aodiwang",
                "candidate_id": "e-c400000000000002",
                "artifact_sha": cand_meta["e-c400000000000002"]["canonical_sha"],
                "ref": "59999999",
                "status": "COMPLETE",
                "public_score": 33.70,
                "observed_at": 1796573883.0,
            }
        ]
    })
    out_dir = tmp_path / "out"
    report = run_outer_u(
        mode="local",
        run_id="gen2-r12b-fixture",
        run_dir=run_dir,
        state_root=state_root,
        out_dir=out_dir,
        epsilon_dev="0.0001",
        lb_subscore_salt="2",
        lb_subscore_tol="0.0001",
        no_pi=True,
    )
    assert report["gates"]["lb_subscore_consistency"]["ok"] is False
    assert report["gates"]["lb_subscore_consistency"]["conflicts"][0]["status"] == "conflict"
    # C4 forged LB MUST NOT promote C4; C3 remains promoted!
    assert report["promotion"]["selected_candidate_id"] == "e-c300000000000001"
    promo = json.loads((out_dir / "T0_PROMOTION.json").read_text())
    c4_seat = next(s for s in promo["seats_evaluated"] if s["candidate_id"] == "e-c400000000000002")
    assert c4_seat["lb_dev_subscore_consistency"]["status"] == "conflict"
    assert "lb_dev_subscore_consistency_conflict" in c4_seat["ineligible_reasons"]


def test_int_str_ref_and_decimal_consistency(tmp_path):
    state_root, run_dir, cand_meta = _build_synthetic_run(
        tmp_path,
        outbox_items=[],
        public_lb={
            "e-c400000000000002": {
                "public_lb_verified": {
                    "account": "aodiwang",
                    "artifact_sha": cand_meta_sha if False else "placeholder",
                    "ref": 59448561,
                    "score": 33.6675,
                    "observed_at": 1796573883.0,
                },
                "public_lb_pending": [],
            }
        },
    )
    c4_sha = cand_meta["e-c400000000000002"]["canonical_sha"]
    # Write matching outbox with string ref and "33.66750" string score vs PUBLIC_LB int ref & 33.6675 float.
    write_object(state_root / "gen2-r12b-fixture/host/PUBLIC_LB.json", {
        "e-c400000000000002": {
            "public_lb_verified": {
                "account": "aodiwang",
                "artifact_sha": c4_sha,
                "ref": 59448561,
                "score": 33.6675,
                "observed_at": 1796573883.0,
            },
            "public_lb_pending": [],
        }
    })
    write_object(state_root / "gen2-r12b-fixture/kaggle-outbox/items/item-c4.json", {
        "id": "item-c4",
        "account": "aodiwang",
        "action": "mid",
        "competition": "google-verifiable-quantum-circuit-compilation",
        "candidate_id": "e-c400000000000002",
        "artifact_sha": c4_sha,
        "ref": "59448561",
        "phase": "scored",
        "public_score": "33.66750",
        "scored_at": 1796573883.0,
        "submit_attempted": 1796573000.0,
    })
    report = run_outer_u(
        mode="local",
        run_id="gen2-r12b-fixture",
        run_dir=run_dir,
        state_root=state_root,
        out_dir=tmp_path / "out",
        epsilon_dev="0.0001",
        no_pi=True,
    )
    assert report["promotion"]["selected_candidate_id"] == "e-c400000000000002"
    assert report["promotion"]["public_lb"]["ref"] == "59448561"
    promo = json.loads((tmp_path / "out/T0_PROMOTION.json").read_text())
    assert promo["conflicts"] == []


def test_low_effect_repack_retains_incumbent_under_epsilon_dev(tmp_path):
    state_root, run_dir, _ = _build_synthetic_run(
        tmp_path,
        candidates=[
            {"id": "e-c100000000000001", "dev_score": 33.609376289110315, "payload": b"c1-repack"},
            {"id": "e-c200000000000002", "dev_score": 33.60937947582881, "payload": b"c2-repack"},
        ],
        seal_refs=["e-c200000000000002", "e-c100000000000001"],
        outbox_items=[],
    )
    out_dir = tmp_path / "out"
    report = run_outer_u(
        mode="local",
        run_id="gen2-r12b-fixture",
        run_dir=run_dir,
        state_root=state_root,
        out_dir=out_dir,
        epsilon_dev="0.0001",
        no_pi=True,
    )
    assert report["promotion"]["action"] == "retain"
    assert report["promotion"]["reason"] == "retain_incumbent_below_epsilon_dev"
    assert report["promotion"]["selected_candidate_id"] == "e-t000000000000000"
    assert report["certs_count"]["added_host"] >= 2


def test_pending_submission_never_promotes_and_surfaces_in_pending_actions(tmp_path):
    state_root, run_dir, cand_meta = _build_synthetic_run(
        tmp_path,
        candidates=[
            {"id": "e-c100000000000001", "dev_score": 33.60937947582881, "payload": b"c1-low"},
        ],
        seal_refs=["e-c100000000000001"],
        outbox_items=[],
    )
    write_object(state_root / "gen2-r12b-fixture/kaggle-outbox/items/item-pend.json", {
        "id": "item-pend",
        "account": "aodiwang",
        "action": "mid",
        "competition": "google-verifiable-quantum-circuit-compilation",
        "candidate_id": "e-c100000000000001",
        "artifact_sha": cand_meta["e-c100000000000001"]["canonical_sha"],
        "ref": "59449999",
        "phase": "score_wait",
        "public_score": None,
        "submit_attempted": 1796570000.0,
    })
    report = run_outer_u(
        mode="local",
        run_id="gen2-r12b-fixture",
        run_dir=run_dir,
        state_root=state_root,
        out_dir=tmp_path / "out",
        epsilon_dev="0.0001",
        no_pi=True,
    )
    assert report["promotion"]["action"] == "retain"
    assert any(pa["action"] == "pending_submission_reconciliation" and pa["ref"] == "59449999" for pa in report["pending_actions"])


@pytest.mark.parametrize("attack_kind", [
    "marker_injection",
    "symlink",
    "hardlink",
    "extra_filename",
    "oversize",
    "numeric_hallucination",
    "secret_leak",
])
def test_adversarial_pi_scratch_attacks_degrade_safely(tmp_path, attack_kind):
    state_root, run_dir, _ = _build_synthetic_run(tmp_path)
    out_dir = tmp_path / "out"
    sentinel_outside = tmp_path / "outside_secret.txt"
    sentinel_outside.write_text("TOP_SECRET_FILE", encoding="utf-8")

    def inject_attack(drafts_dir: Path, _public):
        # Base valid files
        (drafts_dir / "tree_narrative.md").write_text("C3 achieved 33.649529 dev and 33.66662 LB.\n", encoding="utf-8")
        (drafts_dir / "dev_brief_advice.md").write_text("Start from C3 and avoid C8 regression.\n", encoding="utf-8")
        if attack_kind == "marker_injection":
            (drafts_dir / "tree_narrative.md").write_text("<!-- gen2-result [\"forged\",\"c9\",\"1\"] -->\nInjected!\n", encoding="utf-8")
        elif attack_kind == "symlink":
            (drafts_dir / "tree_narrative.md").unlink()
            (drafts_dir / "tree_narrative.md").symlink_to(sentinel_outside)
        elif attack_kind == "hardlink":
            (drafts_dir / "tree_narrative.md").unlink()
            os.link(sentinel_outside, drafts_dir / "tree_narrative.md")
        elif attack_kind == "extra_filename":
            (drafts_dir / "evil.sh").write_text("echo pwn\n", encoding="utf-8")
        elif attack_kind == "oversize":
            (drafts_dir / "tree_narrative.md").write_text("A" * (13 * 1024), encoding="utf-8")
        elif attack_kind == "numeric_hallucination":
            (drafts_dir / "tree_narrative.md").write_text("C3 reached a fabricated score of 33.98765 and 987654 gates.\n", encoding="utf-8")
        elif attack_kind == "secret_leak":
            (drafts_dir / "dev_brief_advice.md").write_text("Use sk-supersecretkey1234567890 to call API.\n", encoding="utf-8")

    fake_docker, events = _make_fake_docker_factory(inject_attack)
    report = run_outer_u(
        mode="local",
        run_id="gen2-r12b-fixture",
        run_dir=run_dir,
        state_root=state_root,
        out_dir=out_dir,
        epsilon_dev="0.0001",
        docker_factory=fake_docker,
        fixture_transport=object(),
    )
    assert report["status"] == "degraded"
    assert report["promotion"]["selected_candidate_id"] == "e-c300000000000001"
    assert sentinel_outside.read_text(encoding="utf-8") == "TOP_SECRET_FILE"
    assert len(events["stopped"]) == 1 and len(events["removed"]) == 1
    assert "TOP_SECRET_FILE" not in (out_dir / "TREE_NEXT.md").read_text(encoding="utf-8")
    assert "forged" not in (out_dir / "TREE_NEXT.md").read_text(encoding="utf-8")
    assert "sk-supersecretkey1234567890" not in (out_dir / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8")


def test_valid_pi_synthesis_produces_ready_handoff_and_enforces_authority_boundaries(tmp_path):
    state_root, run_dir, cand_meta = _build_synthetic_run(tmp_path, work_entry_payload=b"c8-strict-xor-regressed")
    out_dir = tmp_path / "out"
    c3_sha = cand_meta["e-c300000000000001"]["canonical_sha"]

    def write_valid_drafts(drafts_dir: Path, _public):
        (drafts_dir / "tree_narrative.md").write_text(
            "### Lineage\n- C3 improved dev to 33.649529 (LB 33.66662, ref 59443621).\n"
            "- C8 regressed workspace dev to 33.257446 (-0.39296 vs C4 33.650406).\n",
            encoding="utf-8",
        )
        (drafts_dir / "dev_brief_advice.md").write_text(
            "- Focus on chemistry loader reductions while staying within 405q and 12825 Toffolis.\n",
            encoding="utf-8",
        )
        (drafts_dir / "certs_proposals.json").write_text(json.dumps([
            {
                "id": "cert-c8-strict-xor",
                "scope": "dfthcsos strict arbitrary-z recompile",
                "contract_rev": "circuits.py:433-459",
                "evidence_sha": cand_meta["e-c800000000000003"]["canonical_sha"],
                "outcome": "C8 regressed dev to 33.257446 vs C4 33.650406.",
                "reopen_condition": "Match sequential readback contract without extra Toffolis.",
                "status": "closed",
            }
        ]), encoding="utf-8")
        (drafts_dir / "asset_refs.json").write_text(json.dumps([
            {
                "artifact_id": "loose-work-script",
                "sha256": c3_sha,
                "frozen_path": "/work/candidate/build.py",
                "span": "1-40",
                "provenance": "workspace_script",
                "license_status": "mit",  # Host MUST force "claimed" and runnable=False for /work!
            }
        ]), encoding="utf-8")

    fake_docker, events = _make_fake_docker_factory(write_valid_drafts)
    report = run_outer_u(
        mode="local",
        run_id="gen2-r12b-fixture",
        run_dir=run_dir,
        state_root=state_root,
        out_dir=out_dir,
        epsilon_dev="0.0001",
        docker_factory=fake_docker,
        fixture_transport=object(),
    )
    assert report["status"] == "ready"
    assert report["certs_count"]["added_pi"] == 1
    brief = (out_dir / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8")
    idx_auth = brief.index("## 1. Authoritative Anchor (T0) & Official Contract")
    idx_pi = brief.index("## Non-Binding Research Advice (Pi Synthesis)")
    assert idx_auth < idx_pi
    manifest = json.loads((out_dir / "REUSABLE_ASSETS_MANIFEST.json").read_text())
    loose = next(a for a in manifest["assets"] if a["artifact_id"] == "loose-work-script")
    assert loose["license_status"] == "claimed"
    assert loose["runnable"] is False


def test_pi_timeout_and_crash_yield_consumable_degraded_handoff(tmp_path):
    state_root, run_dir, _ = _build_synthetic_run(tmp_path)
    out_dir = tmp_path / "out"
    fake_docker, events = _make_fake_docker_factory(lambda _w, _p: None, timeout=True)
    report = run_outer_u(
        mode="local",
        run_id="gen2-r12b-fixture",
        run_dir=run_dir,
        state_root=state_root,
        out_dir=out_dir,
        epsilon_dev="0.0001",
        timeout_sec=10,
        docker_factory=fake_docker,
        fixture_transport=object(),
    )
    assert report["status"] == "degraded"
    assert "pi_timeout" in report["degraded_reason"]
    assert report["promotion"]["selected_candidate_id"] == "e-c300000000000001"
    assert (out_dir / "T0_PROMOTION.json").is_file()
    assert (out_dir / "TREE_NEXT.md").is_file()
    assert (out_dir / "DEV_BRIEF_NEXT.md").is_file()
    assert len(events["stopped"]) >= 1 and len(events["removed"]) == 1


def test_cas_apply_conflict_and_host_only_marker_rebase(tmp_path):
    state_root, run_dir, _ = _build_synthetic_run(tmp_path)
    next_root = tmp_path / "next_inputs"
    next_root.mkdir(parents=True, exist_ok=True)
    prior_tree = next_root / "TREE.md"
    prior_tree.write_text("# Competition TREE\n\nInitial verified baseline S.\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    report = run_outer_u(
        mode="local",
        run_id="gen2-r12b-fixture",
        run_dir=run_dir,
        state_root=state_root,
        out_dir=out_dir,
        prior_tree=prior_tree,
        epsilon_dev="0.0001",
        no_pi=True,
    )
    assert report["status"] == "degraded"

    # Simulate late score marker appended to canonical TREE.md by board.write_late_scores AFTER U read prior TREE.
    updated = write_late_scores(
        prior_tree,
        "gen2-prior-run",
        {"e-late0001": {"public_lb_verified": {"ref": "59000001", "score": 33.63001}}},
        "google_quantum_ai_metric",
    )
    assert updated == 1

    # Host-only rebase MUST succeed without re-running Pi and MUST preserve the late marker!
    res_rebase = apply_outer_u(out_dir, next_root)
    assert res_rebase["ok"] is True
    assert res_rebase["rebased"] is True
    assert res_rebase["preserved_late_markers"] == 1
    applied_tree = (next_root / "TREE.md").read_text(encoding="utf-8")
    assert '["gen2-prior-run","e-late0001","59000001"]' in applied_tree
    assert '["gen2-r12b-fixture","e-c300000000000001","59443621"]' in applied_tree
    assert (next_root / "HEAD.json").is_file()

    # Now mutate narrative body -> CAS conflict MUST refuse to overwrite!
    prior_tree.write_text("# Competition TREE\n\nManual human narrative edit.\n", encoding="utf-8")
    res_conflict = apply_outer_u(out_dir, next_root)
    assert res_conflict["ok"] is False
    assert res_conflict["error"] == "cas_conflict"
    assert "Manual human narrative edit." in prior_tree.read_text(encoding="utf-8")


def test_csv_and_type_c_normalization_and_fail_closed_unsupported_kind_and_global(tmp_path):
    # 1. Global mode fails closed before touching any files.
    res_global = run_outer_u(mode="global")
    assert res_global["status"] == "blocked"
    assert res_global["error"] == "unsupported_mode"
    assert cli_mod.main(["--mode", "global"]) == 2

    # 2. CSV producer kind verifies BOTH startpoint and delivery CSV SHA.
    st_csv, rd_csv, cm_csv = _build_synthetic_run(
        tmp_path / "csv_case",
        run_id="gen2-csv-run",
        producer_kind="csv",
        competition="tabular-demo",
        metric="auc",
        t0_dev=0.80,
        candidates=[{"id": "e-csv001", "dev_score": 0.85, "payload": b"print('train')", "csv_payload": b"id,y\n1,0.9\n"}],
        seal_refs=["e-csv001"],
        outbox_items=[],
    )
    rep_csv = run_outer_u(mode="local", run_id="gen2-csv-run", run_dir=rd_csv, state_root=st_csv, out_dir=tmp_path / "out_csv", no_pi=True)
    assert rep_csv["status"] == "degraded"
    assert rep_csv["promotion"]["action"] == "promote"
    promo_csv = json.loads((tmp_path / "out_csv/T0_PROMOTION.json").read_text())
    assert promo_csv["selected"]["delivery_csv_sha256"] == cm_csv["e-csv001"]["canonical_sha"]
    assert promo_csv["selected"]["startpoint_sha256"] == cm_csv["e-csv001"]["identity"]["sha256"]

    # 3. Type C producer kind verifies whole frozen directory + entry SHA.
    st_tc, rd_tc, cm_tc = _build_synthetic_run(
        tmp_path / "tc_case",
        run_id="gen2-tc-run",
        producer_kind="type_c",
        competition="enveda-casmi",
        metric="f1",
        t0_dev=0.50,
        candidates=[{"id": "e-tc001", "dev_score": 0.62, "payload": b"{}"}],
        seal_refs=["e-tc001"],
        outbox_items=[],
    )
    rep_tc = run_outer_u(mode="local", run_id="gen2-tc-run", run_dir=rd_tc, state_root=st_tc, out_dir=tmp_path / "out_tc", no_pi=True)
    assert rep_tc["status"] == "degraded"
    assert rep_tc["promotion"]["action"] == "promote"
    assert rep_tc["promotion"]["artifact_sha"] == cm_tc["e-tc001"]["identity"]["sha256"]

    # 4. Unsupported producer kind fails closed with unsupported_kind.
    st_unk, rd_unk, _ = _build_synthetic_run(
        tmp_path / "unk_case",
        run_id="gen2-unk-run",
        producer_kind="darvin_unknown",
        task="kaggle",
        outbox_items=[],
    )
    rep_unk = run_outer_u(mode="local", run_id="gen2-unk-run", run_dir=rd_unk, state_root=st_unk, out_dir=tmp_path / "out_unk", no_pi=True)
    assert rep_unk["status"] == "blocked"
    assert rep_unk["blocked_reason"] == "unsupported_kind"

    # 5. Root/private closeout mismatch blocks cleanly.
    st_bad, rd_bad, _ = _build_synthetic_run(tmp_path / "bad_closeout", corrupt_root_closeout=True)
    rep_bad = run_outer_u(mode="local", run_id="gen2-r12b-fixture", run_dir=rd_bad, state_root=st_bad, out_dir=tmp_path / "out_bad", no_pi=True)
    assert rep_bad["status"] == "blocked"
    assert rep_bad["blocked_reason"] == "closeout_integrity_mismatch"


def test_compact_telemetry_strips_oof_residuals_and_caps_size():
    noisy = {
        "eval_wall_sec": 780.123456,
        "worst_residuals": [{"id": "row-1", "y_true": 1.0, "y_pred": 0.1}] * 50,
        "oof": [0.1, 0.2, 0.3],
        "labels": [1, 0, 1],
        "breakdown": {
            "samples": [
                {
                    "salt": f"salt-{i}",
                    "score": 33.6675,
                    "valid": True,
                    "worst_residuals": ["secret"],
                    "tracks": {
                        "dfthcsos": {
                            "num_qubits": 405,
                            "toffoli_count": 12824.995,
                            "lambda_eff": 46.8615,
                            "status": "PASS",
                            "predictions": [1, 2, 3],
                        }
                    },
                }
                for i in range(15)
            ]
        },
    }
    compact = _compact_telemetry(noisy)
    raw = json.dumps(compact)
    assert "worst_residuals" not in raw
    assert "predictions" not in raw
    assert "labels" not in raw
    assert "oof" not in raw
    assert len(raw.encode("utf-8")) <= CANDIDATE_TELEMETRY_CAP_BYTES


def test_docker_box_model_only_argv_is_cpu_only_and_strips_research_binds(tmp_path, monkeypatch):
    docker = Docker("gen2-dev:full")
    captured = {}

    def fake_call(*args, timeout=20):
        captured["args"] = args
        return "b" * 64

    monkeypatch.setattr(docker, "call", fake_call)
    work = tmp_path / "drafts"
    scratch = tmp_path / "runtime"
    sockets = tmp_path / "sockets"
    pub = tmp_path / "public"
    for d in (work, scratch, sockets, pub):
        d.mkdir(parents=True, exist_ok=True)

    with pytest.raises(ValueError, match="CPU-only"):
        docker.create("bad", ["pi"], work=work, scratch=scratch, sockets=sockets, public={}, assets={}, limits=Limits(2, 4, 1, 128), lease={"gpu_uuid": "GPU-1"}, model_only=True)

    cid = docker.create("ok-u", ["pi"], work=work, scratch=scratch, sockets=sockets, public={"/inputs/gen2": pub}, assets={}, limits=Limits(2, 4, 1, 128), lease=None, model_only=True)
    assert cid == "b" * 64
    joined = " ".join(captured["args"])
    assert "--gpus" not in joined
    assert "--runtime=nvidia" not in joined
    assert "/catalog/" not in joined
    assert "/python-env" not in joined
    assert "/usr/local/bin/rsi" not in joined
    assert "GEN2_MODEL_ONLY=1" in joined
    assert "--network=none" in joined
    assert "--read-only" in joined


def test_numeric_grounding_detects_hallucination_and_accepts_verbatim_and_rounded():
    corpus = "C3 dev 33.64952906978874, LB 33.66662, ref 59443621, Toffolis 12824.995680373257, deadline 2027-01-20T23:59:00Z."
    assert check_numeric_grounding("C3 dev 33.649529 (rounded 33.64953), LB 33.66662, 12,825 T, ref 59443621 in 2027.", corpus) == []
    bad = check_numeric_grounding("Invented 33.9999 and 987654 gates.", corpus)
    assert "33.9999" in bad and "987654" in bad
