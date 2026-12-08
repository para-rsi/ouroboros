"""Gen 2 Outer-U (local mode): Host-authoritative promotion, CPU-only Pi synthesis, and CAS handoff."""

from __future__ import annotations

from contextlib import ExitStack, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import time
from typing import Any
from uuid import uuid4

from ._contracts import digest, stored_path, verify_delivery
from ._control_plane import auth_preflight
from ._host import identifier, locked, read_object, write_object
from ._subscription_auth import Subscription, TOKEN_STORE, TokenStore

from .boundary import STATE, local_private, private_directory, writer
from .box import DEFAULT_IMAGE, Docker, Limits
from .executor import ENDPOINT, Pi
from .model_budget import Pricing, RequestBudget, default_accepted_upstream_models
from .model_relay import GatewayTransport, ModelRelay, SocketTransport, serve
from .telemetry_export import default_telemetry_dir
from .progress import SECRET_RE, sanitize_line

SUPPORTED_PRODUCER_KINDS = frozenset({"direct_zip", "csv", "type_c"})
SUPPORTED_GENERIC_TASKS = frozenset({"local", "darvin", "research"})
ALLOWED_SCRATCH_FILES = frozenset({
    "tree_narrative.md",
    "dev_brief_advice.md",
    "certs_proposals.json",
    "asset_refs.json",
})
SCRATCH_SIZE_CAPS = {
    "tree_narrative.md": 12 * 1024,
    "dev_brief_advice.md": 12 * 1024,
    "certs_proposals.json": 32 * 1024,
    "asset_refs.json": 16 * 1024,
}
EVIDENCE_TOTAL_BUDGET_BYTES = 192 * 1024
CANDIDATE_TELEMETRY_CAP_BYTES = 1024
EVENT_INDEX_CAP_BYTES = 32 * 1024
DEFAULT_TIMEOUT_SEC = 600
DEFAULT_MAX_REQUESTS = 12
HOST_SECTION_END_MARKER = "<!-- gen2-host-section-end -->"
GEN2_RESULT_MARKER_RE = re.compile(r"^<!-- gen2-result (.+?) -->$")
NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_])")
HEX_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:e-[0-9a-f]{6,64}|(?=[0-9]*[a-f])[0-9a-f]{7,64})(?![A-Za-z0-9_])"
)
ISO_DATE_TIME_RE = re.compile(r"\b(\d{4})-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?Z?)?\b")
LINE_RANGE_RE = re.compile(r"(?i)\b(?:L|lines?\s*)\d+(?:\s*[-–—]\s*L?\d+)?\b")

ALLOWED_TRACK_FIELDS = frozenset({
    "status",
    "score",
    "num_qubits",
    "toffoli_count",
    "lambda_eff",
    "rotation_count",
    "worst_error_over_tolerance",
    "value_errors",
    "phase_errors",
    "repetition_factor",
})
ALLOWED_METRIC_FIELDS = frozenset({"error_1", "error_2", "gap_in_domain", "E_gap", "Lambda", "lambda_eff"})
ALLOWED_RESOURCE_FIELDS = frozenset({
    "qubits",
    "toffoli",
    "angles_qubits",
    "angles_toffoli",
    "angles_toffoli_per_pass",
    "angles_within_cap",
})
FORBIDDEN_TELEMETRY_KEYS = frozenset({
    "worst_residuals",
    "residuals",
    "oof",
    "oof_rows",
    "predictions",
    "prediction_rows",
    "labels",
    "targets",
    "sample_ids",
    "row_ids",
    "rows",
})


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def _parse_decimal(value: Any, *, field: str = "score") -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"non-finite numeric value for {field}")
        dec = Decimal(str(value))
    elif isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return None
        try:
            dec = Decimal(cleaned)
        except InvalidOperation:
            raise ValueError(f"invalid decimal value for {field}") from None
    else:
        raise ValueError(f"unsupported numeric type for {field}")
    if not dec.is_finite():
        raise ValueError(f"non-finite decimal for {field}")
    return dec


def _normalize_ref(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text or None


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False,
    )
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _atomic_write_json(path: Path, doc: Any) -> None:
    text = json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    _atomic_write_text(path, text)


def _read_regular_bytes(path: Path, *, max_bytes: int | None = None) -> bytes:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"not a regular file: {path.name}")
        if max_bytes is not None and st.st_size > max_bytes:
            raise ValueError(f"file exceeds size cap ({st.st_size} > {max_bytes}): {path.name}")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            data = stream.read(max_bytes + 1 if max_bytes is not None else -1)
        if max_bytes is not None and len(data) > max_bytes:
            raise ValueError(f"file exceeds size cap: {path.name}")
        return data
    finally:
        if fd >= 0:
            os.close(fd)


def _truncate_utf8(text: str, max_bytes: int, suffix: str = "\n... [truncated]\n") -> str:
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    suffix_bytes = suffix.encode("utf-8")
    keep = max(0, max_bytes - len(suffix_bytes))
    trimmed = raw[:keep].decode("utf-8", errors="ignore")
    return trimmed + suffix


def _sanitize_text(text: str) -> str:
    return SECRET_RE.sub("[REDACTED]", text)


def _check_affirmative_delivery(producer_kind: str, delivery: Any) -> tuple[bool, str]:
    if not isinstance(delivery, dict) or not delivery:
        return False, "missing_delivery_receipt"
    if delivery.get("failure_reason"):
        return False, f"delivery_failure:{delivery['failure_reason']}"
    if delivery.get("delivery_ready") is False or delivery.get("delivery_valid") is False or delivery.get("valid") is False:
        return False, "delivery_marked_invalid"
    if producer_kind == "direct_zip":
        if delivery.get("delivery_valid") is True:
            return True, "ok"
        return False, "direct_zip_delivery_valid_not_true"
    if producer_kind == "csv":
        if delivery.get("delivery_ready") is True and delivery.get("csv_schema_passed") is True:
            return True, "ok"
        return False, "csv_delivery_proof_missing"
    if producer_kind == "type_c":
        if delivery.get("delivery_ready") is True and delivery.get("type_c_static_and_staged_smoke") is True:
            return True, "ok"
        return False, "type_c_delivery_proof_missing"
    return False, "unsupported_kind"


def _verify_candidate_artifact(
    private_host: Path,
    cid: str,
    producer_kind: str,
    eval_row: dict,
    seal: dict,
) -> tuple[bool, dict[str, Any], str]:
    """Verify exact kind-aware SHA consistency across seal, eval ledger, and retained bytes."""
    ident = eval_row.get("identity")
    seat_ident = (seal.get("seats") or {}).get(cid)
    if not isinstance(ident, dict) or not isinstance(seat_ident, dict):
        return False, {}, "missing_identity"
    for key in ("kind", "entry", "sha256", "entry_sha256"):
        if ident.get(key) != seat_ident.get(key) or not ident.get(key):
            return False, {}, f"seal_ledger_identity_mismatch:{key}"

    artifact_path = stored_path(private_host, cid, ident)
    if not artifact_path.exists():
        return False, {}, "retained_artifact_missing"
    try:
        verify_delivery(artifact_path, ident)
    except (OSError, ValueError) as exc:
        return False, {}, f"retained_artifact_sha_mismatch:{exc}"

    seal_shas = seal.get("artifact_sha256s") or {}
    expected_seal_sha = seal_shas.get(cid)
    result_info: dict[str, Any] = {
        "retained_path": str(artifact_path),
        "startpoint_sha256": str(ident["sha256"]),
        "entry_sha256": str(ident["entry_sha256"]),
        "delivery_csv_sha256": None,
        "canonical_artifact_sha": None,
    }

    if producer_kind == "direct_zip":
        canonical = str(ident["entry_sha256"])
        if expected_seal_sha and str(expected_seal_sha) != canonical:
            return False, result_info, "direct_zip_seal_sha_mismatch"
        result_info["canonical_artifact_sha"] = canonical
        return True, result_info, "ok"

    if producer_kind == "type_c":
        canonical = str(ident["sha256"])
        if expected_seal_sha and str(expected_seal_sha) != canonical:
            return False, result_info, "type_c_seal_sha_mismatch"
        result_info["canonical_artifact_sha"] = canonical
        return True, result_info, "ok"

    if producer_kind == "csv":
        test_pred_rel = eval_row.get("test_pred")
        if not test_pred_rel or not isinstance(test_pred_rel, str):
            return False, result_info, "csv_test_pred_missing"
        csv_path = (private_host / test_pred_rel).resolve()
        if not csv_path.is_relative_to(private_host.resolve()) or not csv_path.is_file() or csv_path.is_symlink():
            return False, result_info, "csv_test_pred_invalid_path"
        csv_sha = digest(csv_path)
        pred_sha = eval_row.get("prediction_sha")
        if isinstance(pred_sha, dict) and pred_sha.get("test_pred"):
            if str(pred_sha["test_pred"]) != csv_sha:
                return False, result_info, "csv_prediction_sha_mismatch"
        if expected_seal_sha and str(expected_seal_sha) != csv_sha:
            return False, result_info, "csv_seal_sha_mismatch"
        result_info["delivery_csv_sha256"] = csv_sha
        result_info["delivery_csv_path"] = str(csv_path)
        result_info["canonical_artifact_sha"] = csv_sha
        return True, result_info, "ok"

    return False, result_info, "unsupported_kind"


@dataclass(frozen=True)
class VerifiedLBRecord:
    account: str
    competition: str
    candidate_id: str
    artifact_sha: str
    ref: str
    score: Decimal
    observed_at: float | None
    source: str

    @property
    def join_key(self) -> tuple[str, str, str, str, str]:
        return (self.account, self.competition, self.candidate_id, self.artifact_sha, self.ref)

    def to_dict(self) -> dict[str, Any]:
        return {
            "account": self.account,
            "competition": self.competition,
            "candidate_id": self.candidate_id,
            "artifact_sha": self.artifact_sha,
            "ref": self.ref,
            "score": str(self.score),
            "observed_at": self.observed_at,
            "source": self.source,
        }


def _collect_authoritative_lb(
    private: Path,
    competition: str,
    seat_shas: dict[str, str],
    *,
    scan_outbox: bool = True,
) -> tuple[dict[str, list[VerifiedLBRecord]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Read verified and pending Public LB strictly from Host protected private state."""
    verified_by_cid: dict[str, list[VerifiedLBRecord]] = {}
    pending_items: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    by_acct_ref: dict[tuple[str, str], VerifiedLBRecord] = {}

    def _admit(rec: VerifiedLBRecord) -> None:
        expected_sha = seat_shas.get(rec.candidate_id)
        if not expected_sha or rec.artifact_sha != expected_sha:
            conflicts.append({
                "kind": "lb_artifact_sha_mismatch",
                "candidate_id": rec.candidate_id,
                "ref": rec.ref,
                "account": rec.account,
                "lb_artifact_sha": rec.artifact_sha,
                "expected_artifact_sha": expected_sha,
                "source": rec.source,
            })
            return
        key = (rec.account, rec.ref)
        existing = by_acct_ref.get(key)
        if existing is not None:
            if existing.join_key != rec.join_key or existing.score != rec.score:
                conflicts.append({
                    "kind": "lb_cross_source_conflict",
                    "account": rec.account,
                    "ref": rec.ref,
                    "existing": existing.to_dict(),
                    "conflicting": rec.to_dict(),
                })
            return
        by_acct_ref[key] = rec
        verified_by_cid.setdefault(rec.candidate_id, []).append(rec)

    # 1. Host kaggle-outbox items (upload-time ref-to-bytes binding, Kaggle runs only).
    outbox_dir = private / "kaggle-outbox/items"
    if scan_outbox and outbox_dir.is_dir():
        for path in sorted(outbox_dir.glob("*.json")):
            if path.is_symlink():
                continue
            item = read_object(path, "kaggle outbox item")
            item_comp = str(item.get("competition") or "")
            if item_comp and item_comp != competition:
                continue
            cid = str(item.get("candidate_id") or "")
            acct = str(item.get("account") or "")
            art_sha = str(item.get("artifact_sha") or "")
            ref = _normalize_ref(item.get("ref"))
            phase = str(item.get("phase") or "")
            if phase == "scored" and item.get("submit_attempted"):
                score = _parse_decimal(item.get("public_score"), field=f"outbox:{path.name}:public_score")
                if cid and acct and art_sha and ref and score is not None:
                    _admit(VerifiedLBRecord(
                        account=acct,
                        competition=competition,
                        candidate_id=cid,
                        artifact_sha=art_sha,
                        ref=ref,
                        score=score,
                        observed_at=item.get("scored_at") or item.get("phase_started_at"),
                        source=f"private/kaggle-outbox/items/{path.name}",
                    ))
            elif phase not in ("failed", "rejected", "error", "cancelled", ""):
                pending_items.append({
                    "action": "pending_submission_reconciliation",
                    "scope": "host_reconcile",
                    "account": acct or None,
                    "competition": competition,
                    "candidate_id": cid or None,
                    "artifact_sha": art_sha or None,
                    "ref": ref,
                    "phase": phase,
                    "observed_at": item.get("phase_started_at") or item.get("created_at"),
                    "source": f"private/kaggle-outbox/items/{path.name}",
                })

    # 2. Host private PUBLIC_LB.json (cross-checked against outbox).
    pub_lb_path = private / "host/PUBLIC_LB.json"
    if pub_lb_path.is_file() and not pub_lb_path.is_symlink():
        pub_doc = read_object(pub_lb_path, "private PUBLIC_LB.json")
        for cid, entry in sorted(pub_doc.items()):
            if not isinstance(entry, dict):
                continue
            ver = entry.get("public_lb_verified")
            if isinstance(ver, dict):
                acct = str(ver.get("account") or "")
                art_sha = str(ver.get("artifact_sha") or "")
                ref = _normalize_ref(ver.get("ref"))
                score = _parse_decimal(ver.get("score"), field=f"PUBLIC_LB:{cid}:score")
                if acct and art_sha and ref and score is not None:
                    _admit(VerifiedLBRecord(
                        account=acct,
                        competition=competition,
                        candidate_id=cid,
                        artifact_sha=art_sha,
                        ref=ref,
                        score=score,
                        observed_at=ver.get("observed_at"),
                        source=f"private/host/PUBLIC_LB.json#{cid}",
                    ))
            for pend in entry.get("public_lb_pending") or ():
                if isinstance(pend, dict):
                    p_ref = _normalize_ref(pend.get("ref"))
                    if not any(p.get("ref") == p_ref and p.get("candidate_id") == cid for p in pending_items):
                        pending_items.append({
                            "action": "pending_submission_reconciliation",
                            "scope": "host_reconcile",
                            "account": pend.get("account"),
                            "competition": competition,
                            "candidate_id": cid,
                            "artifact_sha": pend.get("artifact_sha"),
                            "ref": p_ref,
                            "phase": pend.get("phase") or "pending",
                            "observed_at": pend.get("observed_at"),
                            "source": f"private/host/PUBLIC_LB.json#{cid}",
                        })

    # 3. Optional Host-adopted receipts in private/host/ADOPTED_LB.json (protected 0700 state only).
    adopted_path = private / "host/ADOPTED_LB.json"
    if adopted_path.is_file() and not adopted_path.is_symlink():
        adopted_doc = read_object(adopted_path, "private ADOPTED_LB.json")
        rows = adopted_doc.get("receipts") if isinstance(adopted_doc.get("receipts"), list) else []
        for idx, item in enumerate(rows):
            if not isinstance(item, dict):
                continue
            if item.get("trusted_upload_binding") is not True:
                continue
            if str(item.get("competition") or "") != competition:
                continue
            if str(item.get("status") or "").upper() not in ("COMPLETE", "SCORED"):
                continue
            cid = str(item.get("candidate_id") or "")
            acct = str(item.get("account") or "")
            art_sha = str(item.get("artifact_sha") or "")
            ref = _normalize_ref(item.get("ref"))
            score = _parse_decimal(item.get("score") if "score" in item else item.get("public_score"),
                                   field=f"ADOPTED_LB[{idx}]")
            if cid and acct and art_sha and ref and score is not None:
                _admit(VerifiedLBRecord(
                    account=acct,
                    competition=competition,
                    candidate_id=cid,
                    artifact_sha=art_sha,
                    ref=ref,
                    score=score,
                    observed_at=item.get("observed_at"),
                    source=f"private/host/ADOPTED_LB.json#{idx}",
                ))

    return verified_by_cid, pending_items, conflicts


def _extract_salt_score(eval_row: dict, salt: str) -> Decimal | None:
    telemetry = eval_row.get("telemetry")
    if not isinstance(telemetry, dict):
        return None
    breakdown = telemetry.get("breakdown")
    if not isinstance(breakdown, dict):
        return None
    samples = breakdown.get("samples")
    if not isinstance(samples, list):
        return None
    for sample in samples:
        if isinstance(sample, dict) and str(sample.get("salt")) == str(salt):
            return _parse_decimal(sample.get("score"), field=f"salt:{salt}")
    return None


def _check_lb_subscore_consistency(
    eval_row: dict,
    lb_record: VerifiedLBRecord,
    salt: str | None,
    tol: Decimal | None,
) -> dict[str, Any] | None:
    if salt is None or tol is None:
        return None
    salt_dec = _extract_salt_score(eval_row, salt)
    if salt_dec is None:
        return {
            "salt": str(salt),
            "salt_score": None,
            "public_lb": str(lb_record.score),
            "abs_diff": None,
            "tolerance": str(tol),
            "status": "missing_salt",
        }
    diff = abs(lb_record.score - salt_dec)
    ok = diff <= tol
    return {
        "salt": str(salt),
        "salt_score": str(salt_dec),
        "public_lb": str(lb_record.score),
        "abs_diff": str(diff),
        "tolerance": str(tol),
        "status": "ok" if ok else "conflict",
    }


def _detect_workspace_regression(
    run_dir: Path,
    run_state: dict,
    eval_rows: dict[str, dict],
    seal_seats_dev: dict[str, tuple[Decimal, str]],
    direction: int,
    promoted_id: str | None,
    promoted_dev: Decimal | None,
) -> dict[str, Any]:
    """Detect if work/candidate/<entry> regressed relative to the best sealed seat."""
    t0_ident = (run_state.get("t0") or {}).get("identity") or {}
    entry = t0_ident.get("entry")
    if not entry:
        return {"detected": False, "reason": "no_t0_entry"}
    work_dir = run_dir / "work"
    cand_path = work_dir / "candidate" / entry if (work_dir / "candidate").is_dir() else work_dir / entry
    if not cand_path.exists() or cand_path.is_symlink() or not cand_path.is_file():
        return {"detected": False, "reason": "workspace_entry_absent"}
    cand_sha = digest(cand_path)
    if not seal_seats_dev:
        return {"detected": False, "reason": "no_sealed_seats", "candidate_sha": cand_sha}

    best_sealed_id, (best_sealed_dev, best_sealed_sha) = max(
        seal_seats_dev.items(),
        key=lambda kv: direction * kv[1][0],
    )
    matched_cid = None
    matched_dev: Decimal | None = None
    for cid, row in sorted(eval_rows.items()):
        ident = row.get("identity") or {}
        if ident.get("entry_sha256") == cand_sha or ident.get("sha256") == cand_sha:
            matched_cid = cid
            matched_dev = _parse_decimal(row.get("dev_score"), field=f"eval:{cid}:dev_score")
            break

    if cand_sha == best_sealed_sha:
        return {
            "detected": False,
            "reason": "matches_best_sealed",
            "candidate_id": matched_cid,
            "candidate_sha": cand_sha,
            "best_sealed_id": best_sealed_id,
        }

    if matched_dev is not None and direction * (matched_dev - best_sealed_dev) < 0:
        delta_best = matched_dev - best_sealed_dev
        delta_prom = (matched_dev - promoted_dev) if promoted_dev is not None else None
        return {
            "detected": True,
            "work_entry_path": str(cand_path),
            "candidate_id": matched_cid,
            "candidate_sha": cand_sha,
            "candidate_dev": str(matched_dev),
            "best_sealed_id": best_sealed_id,
            "best_sealed_sha": best_sealed_sha,
            "best_sealed_dev": str(best_sealed_dev),
            "dev_delta_vs_best_sealed": str(delta_best),
            "dev_delta_vs_best_sealed_rounded": float(delta_best.quantize(Decimal("0.00001"), rounding=ROUND_HALF_UP)),
            "promoted_id": promoted_id,
            "dev_delta_vs_promoted": str(delta_prom) if delta_prom is not None else None,
        }

    return {
        "detected": False,
        "reason": "workspace_not_regressed" if matched_dev is not None else "workspace_unscored_drift",
        "work_entry_path": str(cand_path),
        "candidate_id": matched_cid,
        "candidate_sha": cand_sha,
        "candidate_dev": str(matched_dev) if matched_dev is not None else None,
        "best_sealed_id": best_sealed_id,
        "best_sealed_sha": best_sealed_sha,
        "best_sealed_dev": str(best_sealed_dev),
    }


def _check_trajectory_divergence(run_dir: Path, auth_seal: dict) -> dict[str, Any]:
    traj_path = run_dir / "trajectory/FINAL_SELECTION_RECEIPT.json"
    if not traj_path.is_file() or traj_path.is_symlink():
        return {"detected": False, "trajectory_present": False, "diffs": []}
    traj = read_object(traj_path, "trajectory FINAL_SELECTION_RECEIPT.json")
    diffs: list[dict[str, Any]] = []
    for field in ("refs", "reason", "seats", "dev_score", "is_t0_fallback", "beats_t0"):
        if traj.get(field) != auth_seal.get(field):
            diffs.append({
                "field": field,
                "authoritative": auth_seal.get(field),
                "trajectory": traj.get(field),
            })
    t_auth = auth_seal.get("sealed_at")
    t_traj = traj.get("sealed_at")
    ts_diff = round(float(t_auth) - float(t_traj), 6) if isinstance(t_auth, (int, float)) and isinstance(t_traj, (int, float)) else None
    return {
        "detected": bool(diffs),
        "trajectory_present": True,
        "diffs": diffs,
        "authoritative_sealed_at": t_auth,
        "trajectory_sealed_at": t_traj,
        "sealed_at_diff_sec": ts_diff,
    }


def _parse_advisory_notes(advisory_paths: list[Path]) -> list[dict[str, Any]]:
    claims: list[dict[str, Any]] = []
    for path in advisory_paths:
        p = Path(path).resolve()
        if not p.is_file() or p.is_symlink():
            claims.append({
                "status": "late_claim_unverified",
                "promotion_authority": False,
                "source_path": str(path),
                "error": "advisory_file_unavailable",
            })
            continue
        raw = _read_regular_bytes(p, max_bytes=64 * 1024).decode("utf-8", errors="replace")
        sanitized = _sanitize_text(raw)
        summary: Any
        try:
            doc = json.loads(sanitized)
            if isinstance(doc, dict):
                summary = {
                    "schema": doc.get("schema"),
                    "competition": doc.get("competition"),
                    "selected_for_main": doc.get("selected_for_main"),
                    "recorded_at_utc": doc.get("recorded_at_utc"),
                    "keys": sorted(doc.keys()),
                }
                for key, val in doc.items():
                    if isinstance(val, dict) and ("ref" in val or "public_score" in val):
                        summary[key] = {
                            "account": val.get("account"),
                            "ref": _normalize_ref(val.get("ref")),
                            "status": val.get("status"),
                            "public_score": str(_parse_decimal(val.get("public_score"), field=f"advisory:{key}"))
                            if val.get("public_score") is not None else None,
                            "sha256": val.get("sha256"),
                        }
            else:
                summary = sanitize_line(sanitized, max_len=400)
        except (ValueError, TypeError):
            summary = sanitize_line(sanitized, max_len=400)
        claims.append({
            "status": "late_claim_unverified",
            "promotion_authority": False,
            "source_path": str(p),
            "sha256": _sha256_bytes(raw.encode("utf-8")),
            "summary": summary,
        })
    return claims


def _compact_telemetry(telemetry: Any) -> dict[str, Any]:
    """Extract allowlisted aggregate salt/track telemetry <= 1 KiB per candidate (P1-6)."""
    if not isinstance(telemetry, dict):
        return {}
    out: dict[str, Any] = {}
    for k in ("eval_wall_sec", "probe_wall_sec", "sample_count"):
        v = telemetry.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            out[k] = round(v, 4) if isinstance(v, float) else v
    breakdown = telemetry.get("breakdown")
    if isinstance(breakdown, dict) and isinstance(breakdown.get("samples"), list):
        compact_samples = []
        for sample in breakdown["samples"]:
            if not isinstance(sample, dict):
                continue
            s_out: dict[str, Any] = {"salt": str(sample.get("salt", ""))}
            if isinstance(sample.get("score"), (int, float)) and not isinstance(sample.get("score"), bool) and math.isfinite(sample["score"]):
                s_out["score"] = sample["score"]
            if isinstance(sample.get("valid"), bool):
                s_out["valid"] = sample["valid"]
            tracks = sample.get("tracks")
            if isinstance(tracks, dict):
                t_out: dict[str, Any] = {}
                for tname, tval in sorted(tracks.items()):
                    if not isinstance(tval, dict):
                        continue
                    td: dict[str, Any] = {}
                    for tk in sorted(ALLOWED_TRACK_FIELDS):
                        if tk in tval and tk not in FORBIDDEN_TELEMETRY_KEYS:
                            v = tval[tk]
                            if isinstance(v, (int, float)) and not isinstance(v, bool):
                                if math.isfinite(v):
                                    td[tk] = v
                            elif isinstance(v, (str, bool)):
                                td[tk] = v
                    metrics = tval.get("metrics")
                    if isinstance(metrics, dict):
                        md = {
                            mk: metrics[mk]
                            for mk in sorted(ALLOWED_METRIC_FIELDS)
                            if mk in metrics and (
                                isinstance(metrics[mk], bool)
                                or (isinstance(metrics[mk], (int, float)) and math.isfinite(metrics[mk]))
                            )
                        }
                        if md:
                            td["metrics"] = md
                    resources = tval.get("resources")
                    if isinstance(resources, dict):
                        rd = {
                            rk: resources[rk]
                            for rk in sorted(ALLOWED_RESOURCE_FIELDS)
                            if rk in resources and (
                                isinstance(resources[rk], bool)
                                or (isinstance(resources[rk], (int, float)) and math.isfinite(resources[rk]))
                            )
                        }
                        if rd:
                            td["resources"] = rd
                    if td:
                        t_out[tname] = td
                if t_out:
                    s_out["tracks"] = t_out
            compact_samples.append(s_out)
        if compact_samples:
            out["samples"] = compact_samples

    # Enforce <= 1 KiB cap per candidate, keeping essential salt scores & track counts if trimming needed.
    encoded = json.dumps(out, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) <= CANDIDATE_TELEMETRY_CAP_BYTES:
        return out
    # First trim nested metrics/resources in non-first samples, then across all samples.
    if "samples" in out:
        for idx, s in enumerate(out["samples"]):
            for td in (s.get("tracks") or {}).values():
                if idx > 0:
                    td.pop("metrics", None)
                    td.pop("resources", None)
        encoded = json.dumps(out, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(encoded) <= CANDIDATE_TELEMETRY_CAP_BYTES:
            out["truncated"] = True
            return out
        for s in out["samples"]:
            for td in (s.get("tracks") or {}).values():
                td.pop("metrics", None)
                td.pop("resources", None)
                td.pop("score", None)
        encoded = json.dumps(out, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(encoded) <= CANDIDATE_TELEMETRY_CAP_BYTES:
            out["truncated"] = True
            return out
        # Minimal fallback: salt scores + valid + first-sample track qubits/toffoli/errors
        minimal_samples = []
        for idx, s in enumerate(out["samples"]):
            ms: dict[str, Any] = {"salt": s.get("salt"), "score": s.get("score"), "valid": s.get("valid")}
            if idx == 0 and isinstance(s.get("tracks"), dict):
                ms["tracks"] = {
                    tn: {k: tv[k] for k in ("num_qubits", "toffoli_count", "value_errors", "phase_errors") if k in tv}
                    for tn, tv in s["tracks"].items()
                }
            minimal_samples.append(ms)
        out = {"eval_wall_sec": out.get("eval_wall_sec"), "samples": minimal_samples, "truncated": True}
    return out


def _extract_event_index(pi_events_path: Path, *, max_bytes: int = EVENT_INDEX_CAP_BYTES) -> str:
    """Stream pi-events.jsonl and extract a compact <=32 KiB index of writes & evals."""
    if not pi_events_path.is_file() or pi_events_path.is_symlink():
        return ""
    lines_out: list[str] = []
    used = 0
    seq = 0
    with pi_events_path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            if not raw.startswith("{"):
                continue
            try:
                ev = json.loads(raw)
            except ValueError:
                continue
            if ev.get("type") != "tool_execution_start":
                continue
            seq += 1
            tool = str(ev.get("toolName") or "")
            args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
            path = None
            keep = False
            size_hint = len(raw)
            if tool in ("write", "edit"):
                path = sanitize_line(str(args.get("path") or args.get("file_path") or ""), max_len=120)
                content = args.get("content") or args.get("newText") or ""
                size_hint = len(str(content).encode("utf-8"))
                keep = True
            elif tool == "bash":
                cmd = str(args.get("command") or "")
                if any(tok in cmd for tok in ("rsi eval", "rsi submit", "rsi finish", "build", "replay", "verify", "audit")):
                    path = sanitize_line(cmd, max_len=120)
                    keep = True
            elif tool in ("subagent_start", "bg_start"):
                path = sanitize_line(str(args.get("task") or args.get("command") or ""), max_len=120)
                keep = True
            if not keep:
                continue
            row = json.dumps(
                {"seq": seq, "ts": ev.get("timestamp"), "tool": tool, "path": path, "bytes": size_hint},
                separators=(",", ":"),
                ensure_ascii=False,
            ) + "\n"
            row_bytes = len(row.encode("utf-8"))
            if used + row_bytes > max_bytes:
                break
            lines_out.append(row)
            used += row_bytes
    return "".join(lines_out)


def _stage_evidence_view(
    evidence_dir: Path,
    *,
    authoritative_facts: dict[str, Any],
    compact_ledger: list[dict[str, Any]],
    retained_assets: list[dict[str, Any]],
    prior_tree_text: str,
    prior_certs_text: str,
    run_dir: Path,
) -> tuple[dict[str, int], str]:
    """Build curated read-only /inputs/outer-u/ within <= 192 KiB and return corpus text for grounding."""
    if evidence_dir.exists():
        for root_p, dirs, fnames in os.walk(evidence_dir, topdown=False):
            for fn in fnames:
                with suppress(OSError):
                    os.chmod(Path(root_p) / fn, 0o644)
            with suppress(OSError):
                os.chmod(root_p, 0o755)
        shutil.rmtree(evidence_dir)
    evidence_dir.mkdir(mode=0o755, parents=True, exist_ok=True)

    # Required core files (never dropped).
    files: dict[str, str] = {
        "AUTHORITATIVE_FACTS.json": json.dumps(authoritative_facts, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        "EVAL_LEDGER_COMPACT.json": json.dumps(compact_ledger, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        "RETAINED_ASSETS_INDEX.json": json.dumps(retained_assets, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    }

    # Optional context files with priority order (higher priority kept first when trimming to 192 KiB).
    optional_ordered: list[tuple[str, str, int]] = []
    if prior_tree_text:
        optional_ordered.append(("PRIOR_TREE.md", _sanitize_text(prior_tree_text), 28 * 1024))
    if prior_certs_text:
        optional_ordered.append(("PRIOR_CERTS_EXCERPT.jsonl", _sanitize_text(prior_certs_text), 16 * 1024))

    prior_brief = run_dir / "public-config/DEV_BRIEF.md"
    if prior_brief.is_file() and not prior_brief.is_symlink():
        optional_ordered.append((
            "PRIOR_DEV_BRIEF.md",
            _sanitize_text(prior_brief.read_text(encoding="utf-8", errors="replace")),
            12 * 1024,
        ))

    notes_path = run_dir / "trajectory/NOTES.md"
    if not notes_path.is_file():
        notes_path = run_dir / "work/NOTES.md"
    falsified_path = run_dir / "trajectory/FALSIFIED.md"
    if not falsified_path.is_file():
        falsified_path = run_dir / "work/FALSIFIED.md"
    notes_chunks: list[str] = []
    if falsified_path.is_file() and not falsified_path.is_symlink():
        f_txt = _sanitize_text(falsified_path.read_text(encoding="utf-8", errors="replace")).strip()
        if f_txt:
            notes_chunks.append("## FALSIFIED.md\n\n" + f_txt)
    if notes_path.is_file() and not notes_path.is_symlink():
        n_txt = _sanitize_text(notes_path.read_text(encoding="utf-8", errors="replace")).strip()
        if n_txt:
            notes_chunks.append(n_txt)
    if notes_chunks:
        optional_ordered.append((
            "NOTES_EXCERPT.md",
            "\n\n---\n\n".join(notes_chunks) + "\n",
            24 * 1024,
        ))

    traj_path = run_dir / "trajectory/TRAJECTORY.md"
    if traj_path.is_file() and not traj_path.is_symlink():
        traj_raw = traj_path.read_text(encoding="utf-8", errors="replace")
        # Omit embedded duplicate Agent Notes section if present.
        split_idx = traj_raw.find("## Agent Notes")
        if split_idx > 0:
            traj_raw = traj_raw[:split_idx].rstrip() + "\n"
        optional_ordered.append(("TRAJECTORY_EXCERPT.md", _sanitize_text(traj_raw), 16 * 1024))

    diffs_dir = run_dir / "trajectory/candidate_diffs"
    if diffs_dir.is_dir():
        diff_parts: list[str] = []
        for dp in sorted(diffs_dir.glob("*.diff")):
            if dp.is_symlink():
                continue
            head = dp.read_text(encoding="utf-8", errors="replace")[:2400]
            diff_parts.append(f"### {dp.name}\n```diff\n{_sanitize_text(head)}\n```\n")
        if diff_parts:
            optional_ordered.append(("CANDIDATE_DIFFS_EXCERPT.md", "\n".join(diff_parts), 20 * 1024))

    dr_dir = run_dir / "trajectory/dr"
    if dr_dir.is_dir():
        dr_parts: list[str] = []
        for p in sorted(dr_dir.rglob("*.md")):
            if p.is_symlink():
                continue
            dr_parts.append(f"### {p.relative_to(dr_dir)}\n{_sanitize_text(p.read_text(encoding='utf-8', errors='replace')[:3000])}\n")
        if dr_parts:
            optional_ordered.append(("DR_EXCERPTS.md", "\n".join(dr_parts), 12 * 1024))

    event_index = _extract_event_index(run_dir / "trajectory/pi-events.jsonl", max_bytes=EVENT_INDEX_CAP_BYTES)
    if event_index:
        optional_ordered.append(("EVENT_INDEX.jsonl", event_index, EVENT_INDEX_CAP_BYTES))

    used_bytes = sum(len(v.encode("utf-8")) for v in files.values())
    for name, content, per_cap in optional_ordered:
        remaining = EVIDENCE_TOTAL_BUDGET_BYTES - used_bytes
        if remaining <= 256:
            break
        capped = _truncate_utf8(content, min(per_cap, remaining))
        files[name] = capped
        used_bytes += len(capped.encode("utf-8"))

    sizes: dict[str, int] = {}
    corpus_parts: list[str] = []
    for name, text in sorted(files.items()):
        dest = evidence_dir / name
        dest.write_text(text, encoding="utf-8")
        dest.chmod(0o644)
        sizes[name] = len(text.encode("utf-8"))
        corpus_parts.append(text)
    return sizes, "\n".join(corpus_parts)


def _sig_digits(num_token: str) -> int:
    cleaned = num_token.lstrip("+-").replace(",", "")
    if "." in cleaned:
        digits = cleaned.replace(".", "").lstrip("0")
    else:
        digits = cleaned.lstrip("0")
    return len(digits)


def _extract_numeric_tokens(text: str) -> list[str]:
    stripped = ISO_DATE_TIME_RE.sub(" ", text)
    stripped = HEX_PREFIX_RE.sub(" ", stripped)
    stripped = LINE_RANGE_RE.sub(" ", stripped)
    return NUM_TOKEN_RE.findall(stripped)


def _build_sourced_number_index(corpus: str) -> tuple[set[str], list[tuple[str, Decimal]]]:
    exact_norms: set[str] = set()
    decimals: list[tuple[str, Decimal]] = []
    seen_dec_str: set[str] = set()
    for year in ISO_DATE_TIME_RE.findall(corpus):
        if year:
            exact_norms.add(year)
    for tok in _extract_numeric_tokens(corpus):
        norm = tok.lstrip("+-").replace(",", "")
        if not norm:
            continue
        exact_norms.add(norm)
        if norm not in seen_dec_str:
            seen_dec_str.add(norm)
            try:
                dec = Decimal(norm)
                if dec.is_finite():
                    decimals.append((norm, dec))
            except InvalidOperation:
                pass
    return exact_norms, decimals


def check_numeric_grounding(draft_text: str, corpus: str, *, min_sig_digits: int = 4) -> list[str]:
    """Return any >=4 significant-digit numbers in draft_text not grounded in corpus."""
    exact_norms, corpus_decimals = _build_sourced_number_index(corpus)
    unsourced: list[str] = []
    seen_bad: set[str] = set()
    for tok in _extract_numeric_tokens(draft_text):
        if _sig_digits(tok) < min_sig_digits:
            continue
        norm = tok.lstrip("+-").replace(",", "")
        if norm in exact_norms:
            continue
        # Allow verbatim prefix of a longer source decimal (e.g. 33.649529 from 33.64952906978874)
        # or standard rounding of a source decimal to the exact decimal places displayed.
        grounded = False
        if "." in norm:
            if any(src_str.startswith(norm) for src_str in exact_norms):
                grounded = True
            else:
                dp = len(norm.split(".", 1)[1])
                quant = Decimal(10) ** (-dp)
                try:
                    target = Decimal(norm)
                except InvalidOperation:
                    target = None
                if target is not None:
                    for _, cdec in corpus_decimals:
                        with suppress(InvalidOperation):
                            if cdec.quantize(quant, rounding=ROUND_HALF_UP) == target:
                                grounded = True
                                break
        else:
            # Integer with >=4 sig digits: must match exact integer or integer-rounded corpus decimal.
            try:
                target = Decimal(norm)
            except InvalidOperation:
                target = None
            if target is not None:
                for _, cdec in corpus_decimals:
                    with suppress(InvalidOperation):
                        if cdec.quantize(Decimal("1"), rounding=ROUND_HALF_UP) == target:
                            grounded = True
                            break
        if not grounded and tok not in seen_bad:
            seen_bad.add(tok)
            unsourced.append(tok)
    return unsourced


def _ingest_pi_scratch(
    drafts_dir: Path,
    *,
    corpus_text: str,
    known_shas: set[str],
) -> tuple[bool, dict[str, Any], list[dict[str, Any]]]:
    """Strictly ingest whitelisted flat draft files from OUT/.pi-scratch/drafts using O_NOFOLLOW|O_NONBLOCK."""
    issues: list[dict[str, Any]] = []
    ingested: dict[str, Any] = {}
    if not drafts_dir.is_dir() or drafts_dir.is_symlink():
        return False, {}, [{"gate": "scratch_security", "reason": "drafts_dir_missing_or_symlink"}]

    entries = list(os.scandir(drafts_dir))
    unexpected = sorted(e.name for e in entries if e.name not in ALLOWED_SCRATCH_FILES)
    if unexpected:
        return False, {}, [{"gate": "scratch_security", "reason": "unexpected_scratch_entry", "entries": unexpected}]

    dir_fd = os.open(drafts_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        present_names = {e.name for e in entries}
        for required in ("tree_narrative.md", "dev_brief_advice.md"):
            if required not in present_names:
                issues.append({"gate": "scratch_security", "reason": f"missing_required_draft:{required}"})
        if issues:
            return False, {}, issues

        for name in sorted(present_names):
            cap = SCRATCH_SIZE_CAPS[name]
            fd = -1
            try:
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    issues.append({"gate": "scratch_security", "reason": f"non_regular_file:{name}"})
                    continue
                if st.st_nlink != 1:
                    issues.append({"gate": "scratch_security", "reason": f"hardlink_rejected:{name}", "nlink": st.st_nlink})
                    continue
                if st.st_size > cap:
                    issues.append({"gate": "output_budgets", "reason": f"oversize_draft:{name}", "bytes": st.st_size, "cap": cap})
                    continue
                with os.fdopen(fd, "rb") as stream:
                    fd = -1
                    raw = stream.read(cap + 1)
                if len(raw) > cap:
                    issues.append({"gate": "output_budgets", "reason": f"oversize_draft:{name}", "bytes": len(raw), "cap": cap})
                    continue
                text = raw.decode("utf-8")
            except OSError as exc:
                issues.append({"gate": "scratch_security", "reason": f"open_failed:{name}:{exc.errno}"})
                continue
            except UnicodeDecodeError:
                issues.append({"gate": "scratch_security", "reason": f"invalid_utf8:{name}"})
                continue
            finally:
                if fd >= 0:
                    os.close(fd)

            if "gen2-result" in text or "gen2-host-section-end" in text:
                issues.append({"gate": "marker_injection", "reason": f"forbidden_marker_in_draft:{name}"})
                continue
            if SECRET_RE.search(text):
                issues.append({"gate": "secret_scan", "reason": f"secret_pattern_in_draft:{name}"})
                continue

            if name.endswith(".md"):
                unsourced = check_numeric_grounding(text, corpus_text)
                if unsourced:
                    issues.append({
                        "gate": "numeric_grounding",
                        "reason": f"numeric_unsourced:{name}",
                        "unsourced_numbers": unsourced[:20],
                    })
                    continue
                ingested[name] = text.strip()
            else:
                try:
                    parsed = json.loads(text)
                except ValueError:
                    issues.append({"gate": "scratch_security", "reason": f"invalid_json:{name}"})
                    continue
                if not isinstance(parsed, list):
                    issues.append({"gate": "scratch_security", "reason": f"expected_json_array:{name}"})
                    continue
                # Also check text fields of JSON proposals for numeric hallucinations / markers.
                if name == "certs_proposals.json":
                    validated_certs = []
                    for idx, item in enumerate(parsed):
                        if not isinstance(item, dict):
                            issues.append({"gate": "scratch_security", "reason": f"invalid_cert_row:{idx}"})
                            continue
                        ev_sha = str(item.get("evidence_sha") or "").strip()
                        outcome = str(item.get("outcome") or "").strip()
                        scope = str(item.get("scope") or "").strip()
                        if not (ev_sha and outcome and scope):
                            continue
                        uns = check_numeric_grounding(f"{scope} {outcome} {item.get('reopen_condition', '')}", corpus_text)
                        if uns:
                            issues.append({
                                "gate": "numeric_grounding",
                                "reason": f"numeric_unsourced:certs_proposals[{idx}]",
                                "unsourced_numbers": uns[:10],
                            })
                            continue
                        validated_certs.append({
                            "id": str(item.get("id") or f"pi-cert-{idx+1}")[:96],
                            "scope": scope[:240],
                            "contract_rev": str(item.get("contract_rev") or "unknown")[:120],
                            "evidence_sha": ev_sha[:128],
                            "evidence_sha_grounded": (ev_sha in known_shas) or any(s.startswith(ev_sha) for s in known_shas if len(ev_sha) >= 8),
                            "outcome": outcome[:500],
                            "reopen_condition": str(item.get("reopen_condition") or "unspecified")[:300],
                            "status": str(item.get("status") or "diagnostic")[:40],
                        })
                    ingested[name] = validated_certs
                elif name == "asset_refs.json":
                    validated_assets = []
                    for idx, item in enumerate(parsed):
                        if not isinstance(item, dict):
                            issues.append({"gate": "scratch_security", "reason": f"invalid_asset_row:{idx}"})
                            continue
                        sha = str(item.get("sha256") or "").strip()
                        frozen_path = str(item.get("frozen_path") or "").strip()
                        if not (sha and frozen_path):
                            continue
                        validated_assets.append({
                            "artifact_id": str(item.get("artifact_id") or f"asset-{idx+1}")[:128],
                            "sha256": sha[:128],
                            "frozen_path": frozen_path[:400],
                            "span": str(item.get("span") or "full")[:120],
                            "provenance": str(item.get("provenance") or "pi_proposal")[:240],
                            "license_status": "claimed",
                        })
                    ingested[name] = validated_assets
    finally:
        os.close(dir_fd)

    if issues:
        return False, {}, issues
    return True, ingested, []


def _extract_gen2_result_markers(tree_text: str) -> tuple[list[tuple[str, str]], str]:
    """Split a TREE markdown document into (list of (marker_line, bullet_line), body_without_markers)."""
    lines = tree_text.splitlines()
    markers: list[tuple[str, str]] = []
    body_lines: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if GEN2_RESULT_MARKER_RE.match(line.strip()):
            bullet = lines[i + 1] if i + 1 < len(lines) and lines[i + 1].lstrip().startswith("- Gen 2 run ") else ""
            markers.append((line.strip(), bullet))
            i += 2 if bullet else 1
            continue
        body_lines.append(line)
        i += 1
    return markers, "\n".join(body_lines).strip()


def _format_gen2_result_marker(run_id: str, cid: str, ref: str, metric: str, score: Decimal) -> tuple[str, str]:
    key = json.dumps([identifier(run_id), identifier(cid), str(ref)], ensure_ascii=True, separators=(",", ":"))
    marker = "<!-- gen2-result " + key.replace("<", "\\u003c").replace(">", "\\u003e") + " -->"
    bullet = f"- Gen 2 run `{run_id}`, candidate `{cid}`: verified {metric} {float(score):.10g}."
    return marker, bullet


def _build_host_tree_section(
    *,
    run_id: str,
    competition: str,
    status: str,
    u_revision: str,
    parent_tree_sha: str | None,
    promotion: dict[str, Any],
    certs: list[dict[str, Any]],
    markers: list[tuple[str, str]],
    workspace_regression: dict[str, Any],
    degraded_reason: str | None = None,
) -> str:
    sel = promotion["selected"]
    prior = promotion["prior_t0"]
    lb = sel.get("public_lb")
    lb_str = f"{lb['score']} (ref `{lb['ref']}`, acct `{lb['account']}`)" if isinstance(lb, dict) else "none"
    lines = [
        f"# {competition} · Gen 2 Outer-U Handoff (`{run_id}`)",
        "",
        f"- **U Revision**: `{u_revision}` | **Status**: `{status}`"
        + (f" (`{degraded_reason}`)" if degraded_reason else "")
        + f" | **Parent TREE SHA**: `{parent_tree_sha or 'none'}`",
        "",
        "## Verified Standings & T0 Promotion (Host Authoritative)",
        "",
        f"- **Decision**: `{promotion['action']}` (`{promotion['reason']}`, provisional=`{promotion['provisional']}`, ruler_correlation=`{promotion['ruler_correlation']}`)",
        f"- **Prior T0**: `{prior['id']}` | dev=`{prior['dev_score']}`",
        f"- **Selected T0**: `{sel['candidate_id']}` | dev=`{sel['dev_score']}` (Δ=`{sel['dev_delta_vs_prior']}`) | Verified Public LB: {lb_str}",
        f"- **Artifact SHA**: `{sel['artifact_sha']}` | `epsilon_dev`: `{promotion['epsilon_dev']}` (floor `min_effect`: `{promotion['min_effect']}`)",
    ]
    if workspace_regression.get("detected"):
        lines.append(
            f"- **Workspace Regression Detected**: `/work/candidate` held `{workspace_regression.get('candidate_id')}` "
            f"(dev `{workspace_regression.get('candidate_dev')}`, Δ=`{workspace_regression.get('dev_delta_vs_best_sealed_rounded')}` "
            f"vs best sealed `{workspace_regression.get('best_sealed_id')}` `{workspace_regression.get('best_sealed_dev')}`)."
        )
    lines.extend([
        "",
        "| Sealed Seat | Dev Score | Δ vs Prior | Verified LB | Eligible | Subscore Consistency |",
        "| --- | ---: | ---: | --- | --- | --- |",
    ])
    for seat in promotion.get("seats_evaluated") or ():
        slb = seat.get("verified_public_lb")
        slb_s = f"{slb['score']} (`{slb['ref']}`)" if isinstance(slb, dict) else "-"
        cons = seat.get("lb_dev_subscore_consistency")
        cons_s = cons.get("status") if isinstance(cons, dict) else "-"
        lines.append(
            f"| `{seat['candidate_id'][:14]}` | `{seat['dev_score']}` | `{seat['dev_delta_vs_prior']}` "
            f"| {slb_s} | `{seat['eligible']}` | `{cons_s}` |"
        )

    lines.extend(["", "## Certificates Index (`CERTS.jsonl`)", ""])
    if certs:
        lines.append(f"Total durable scoped certificates: `{len(certs)}` (full ledger in `CERTS.jsonl`).")
        for row in certs[-8:]:
            lines.append(
                f"- `{row['id']}` [`{row['status']}` | `{row['authority']}`]: {row['scope']} — "
                f"{row['outcome']} (evidence `{str(row['evidence_sha'])[:16]}`; reopen: {row['reopen_condition']})"
            )
    else:
        lines.append("- None recorded yet.")

    if markers:
        lines.extend(["", "## Verified Score Markers (Host Owned)"])
        for m_line, b_line in markers:
            lines.append("")
            lines.append(m_line)
            if b_line:
                lines.append(b_line)

    lines.extend(["", HOST_SECTION_END_MARKER, ""])
    return "\n".join(lines)


def _render_dev_brief_next(
    *,
    run_id: str,
    competition: str,
    producer_kind: str,
    metric: str,
    direction: int,
    promotion: dict[str, Any],
    pending_actions: list[dict[str, Any]],
    workspace_regression: dict[str, Any],
    unresolved_claims: list[dict[str, Any]],
    eval_ledger_compact: list[dict[str, Any]],
    retained_assets: list[dict[str, Any]],
    pi_advice: str | None,
    status: str,
    degraded_reason: str | None,
    t0_changed: bool,
) -> str:
    sel = promotion["selected"]
    prior = promotion["prior_t0"]
    lb = sel.get("public_lb")
    lines = [
        f"# Development Briefing — Next Round (`{competition}` / Host Authoritative)",
        "",
        "## 1. Authoritative Anchor (T0) & Official Contract",
        "",
        f"- **Source Run**: `{run_id}` | **Producer Kind**: `{producer_kind}` | **Metric**: `{metric}` (direction=`{direction:+d}`)",
        f"- **Promotion Decision**: `{promotion['action']}` (`{promotion['reason']}`, provisional=`{promotion['provisional']}`)",
        f"- **Next Anchor (`T0`)**: `{sel['candidate_id']}`",
        f"  - Verified Dev Score: `{sel['dev_score']}` (Δ vs prior `{prior['id']}` `{prior['dev_score']}`: `{sel['dev_delta_vs_prior']}`)",
        f"  - Verified Public LB: `{lb['score']}` (ref `{lb['ref']}`, account `{lb['account']}`)" if isinstance(lb, dict) else "  - Verified Public LB: none",
        f"  - Canonical Artifact SHA-256: `{sel['artifact_sha']}`",
        f"  - Retained Frozen Path: `{sel['retained_path']}`",
        f"- **Frozen Gain Policy**: `epsilon_dev={promotion['epsilon_dev']}` (task `min_effect={promotion['min_effect']}`), `ruler_correlation={promotion['ruler_correlation']}`",
        "",
        "## 2. Official Rules, Pending Operator Actions & Mechanical Warnings",
        "",
        "- Host mounts, evaluator, and platform permissions enforce execution limits; Markdown prose in this file is NEVER consumed as launch configuration.",
    ]
    if workspace_regression.get("detected"):
        lines.append(
            f"- **CRITICAL MECHANISM WARNING (`workspace_selection_regressed`)**: End-of-round `/work/candidate` held "
            f"`{workspace_regression.get('candidate_id')}` (`{workspace_regression.get('candidate_dev')}`, "
            f"Δ=`{workspace_regression.get('dev_delta_vs_best_sealed_rounded')}` vs best sealed `{workspace_regression.get('best_sealed_id')}`). "
            "Do NOT treat final workspace state as the promoted anchor."
        )
    if pending_actions:
        for pa in pending_actions:
            lines.append(
                f"- **Pending Action (`{pa['action']}`)**: scope=`{pa.get('scope')}`, account=`{pa.get('account')}`, "
                f"deadline=`{pa.get('competition_deadline_utc')}` — {pa.get('warning') or pa.get('phase') or 'operator action required'}"
            )
    else:
        lines.append("- No pending operator actions reported by closeout.")

    if unresolved_claims:
        lines.append("")
        lines.append("### Unresolved Operator Claims (`late_claim_unverified` — ZERO Promotion Authority)")
        for claim in unresolved_claims:
            lines.append(f"- Source `{claim.get('source_path')}` (`status={claim['status']}`): {json.dumps(claim.get('summary'), ensure_ascii=False)}")

    lines.extend([
        "",
        "## 3. Verified Candidate Ledger (Host Authoritative)",
        "",
        "| Candidate | State | Dev Score | Delivery | Artifact SHA (12) |",
        "| --- | --- | ---: | --- | --- |",
    ])
    for row in eval_ledger_compact:
        lines.append(
            f"| `{row['id'][:14]}` | `{row['state']}` | `{row['dev_score']}` | `{row['delivery_valid']}` | `{str(row.get('artifact_sha') or '')[:12]}` |"
        )

    lines.extend([
        "",
        "## Non-Binding Research Advice (Pi Synthesis)",
        "",
    ])
    if status == "ready" and pi_advice:
        lines.append(pi_advice)
    else:
        lines.append(
            f"_Pi synthesis unavailable or rejected (`status={status}`, `reason={degraded_reason or 'none'}`). "
            "Host authoritative sections above and `CERTS.jsonl` remain valid and consumable._"
        )
        if t0_changed:
            lines.append("")
            lines.append("_Prior anchor-specific research recommendations were withheld because T0 advanced._")
    lines.append("")
    return "\n".join(lines)


def _pi_opening_prompt(
    *,
    run_id: str,
    competition: str,
    verifier_container_path: str | None,
) -> str:
    verifier_line = (
        f"- Read the mounted official verifier source at `{verifier_container_path}` to ground exact contract citations (file path + line numbers).\n"
        if verifier_container_path
        else ""
    )
    return (
        f"# Gen 2 Outer-U Synthesis Task (`{competition}` / `{run_id}`)\n\n"
        "You are running in a CPU-only, network-none sandbox to synthesize durable research knowledge from a completed Gen 2 run.\n"
        "The Host has ALREADY computed and frozen `T0_PROMOTION.json`. You CANNOT modify, override, or veto T0 promotion.\n\n"
        "## Inputs (Read-Only)\n"
        "- `/inputs/outer-u/AUTHORITATIVE_FACTS.json` (Host-verified T0 promotion, closeout, workspace regression, divergence, pending actions)\n"
        "- `/inputs/outer-u/EVAL_LEDGER_COMPACT.json` (Host-verified eval rows & compact aggregate telemetry)\n"
        "- `/inputs/outer-u/RETAINED_ASSETS_INDEX.json` (immutable retained candidate artifacts & SHA-256s)\n"
        "- `/inputs/outer-u/PRIOR_TREE.md`, `PRIOR_DEV_BRIEF.md`, `NOTES_EXCERPT.md`, `TRAJECTORY_EXCERPT.md`, `CANDIDATE_DIFFS_EXCERPT.md`, `EVENT_INDEX.jsonl`, `PRIOR_CERTS_EXCERPT.jsonl` (when present)\n"
        f"{verifier_line}\n"
        "## Required Outputs (Write ONLY these 4 flat files directly into `/work/`)\n"
        "Use a **pure-fact 3-column structure** for both Markdown files — strictly **NO hypothesis ranking and NO next-step hyperparameter/micro-tuning recommendations** (不排序、不写下一步微调建议):\n"
        "  - `### 1. 已验证最佳成绩、口径与产物位置` (Verified best score, exact evaluation metric/protocol, and retained artifact/SHA location)\n"
        "  - `### 2. 已证伪假设、适用条件与证据` (Falsified hypotheses, applicability scope/boundary, and exact counterexample/evidence references including workspace regression & verifier contract citations if applicable)\n"
        "  - `### 3. 未验证假设` (Unverified / untested hypotheses recorded neutrally without ranking or tuning prescriptions)\n"
        "1. `/work/tree_narrative.md` (<= 11 KiB): pure-fact 3-column run synthesis following the exact 3 sections above.\n"
        "2. `/work/dev_brief_advice.md` (<= 10 KiB): concise pure-fact 3-column handoff brief following the exact 3 sections above, grounded strictly in measured deltas, verifier contracts, and retained artifacts (no ranking, no micro-tuning prescriptions).\n"
        "3. `/work/certs_proposals.json` (<= 28 KiB JSON array): scoped facts & negative certificates, each object containing:\n"
        "   `{\"id\": \"...\", \"scope\": \"...\", \"contract_rev\": \"...\", \"evidence_sha\": \"<exact sha from evidence>\", \"outcome\": \"...\", \"reopen_condition\": \"...\", \"status\": \"closed|refuted|verified|diagnostic\"}`\n"
        "4. `/work/asset_refs.json` (<= 14 KiB JSON array): reusable asset references from `RETAINED_ASSETS_INDEX.json` (or read-only inputs), each object containing:\n"
        "   `{\"artifact_id\": \"...\", \"sha256\": \"<exact sha>\", \"frozen_path\": \"...\", \"span\": \"...\", \"provenance\": \"...\", \"license_status\": \"claimed\"}`\n\n"
        "## Hard Constraints (Violations Fail Your Draft to Degraded)\n"
        "- Write ONLY the 4 flat filenames above into `/work/`. Do NOT create subdirectories, extra files, temp files, or symlinks.\n"
        "- NEVER include the literal string `gen2-result` or `gen2-host-section-end` anywhere.\n"
        "- NEVER invent or approximate numbers: EVERY number with >= 4 significant digits MUST appear verbatim in `/inputs/outer-u/` or `/inputs/verifier/` (or be an exact rounding of one).\n"
        "- Do NOT emit secrets or credentials.\n"
        "- Be concise, read the key files first, write all 4 files cleanly, then finish immediately.\n"
    )


def _run_pi_synthesis(
    *,
    out_dir: Path,
    run_id: str,
    competition: str,
    evidence_dir: Path,
    verifier_path: Path | None,
    model: str,
    pi_api: str,
    thinking: str,
    auth_mode: str,
    auth_header: str,
    gateway_env_file: Path | None,
    fallback_gateway_env: Path | None,
    quota_policy: str,
    quota_limit: float | None,
    timeout_sec: int,
    max_requests: int,
    max_cost_usd: str,
    image: str,
    limits: Limits,
    docker_factory=Docker,
    fixture_transport=None,
) -> dict[str, Any]:
    """Execute CPU-only Docker Box(lease=None, model_only=True) with Pi 1.8.0 and ModelRelay."""
    scratch_root = out_dir / ".pi-scratch"
    if scratch_root.exists():
        shutil.rmtree(scratch_root)
    drafts_dir = scratch_root / "drafts"
    runtime_dir = scratch_root / "runtime"
    drafts_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
    runtime_dir.mkdir(mode=0o755, parents=True, exist_ok=True)

    host_staging = out_dir / ".host-staging"
    public_cfg = host_staging / "public-config"
    if public_cfg.exists():
        shutil.rmtree(public_cfg)
    public_cfg.mkdir(mode=0o755, parents=True, exist_ok=True)

    verifier_container_path: str | None = None
    public_mounts: dict[str, Path] = {
        "/inputs/gen2": public_cfg,
        "/inputs/outer-u": evidence_dir,
    }
    if verifier_path is not None:
        vp = Path(verifier_path).resolve(strict=True)
        if vp.is_file():
            verifier_container_path = f"/inputs/verifier/{vp.name}"
            public_mounts[verifier_container_path] = vp
        elif vp.is_dir():
            verifier_container_path = "/inputs/verifier"
            public_mounts["/inputs/verifier"] = vp

    prompt = _pi_opening_prompt(
        run_id=run_id,
        competition=competition,
        verifier_container_path=verifier_container_path,
    )
    pi = Pi(
        model=model,
        api=pi_api,
        context_window=272000,
        max_output_tokens=16384,
        vision_input=False,
        thinking=thinking,
        extensions=(),
    )
    pi.configure(public_cfg, prompt, write_gm_memo=False)

    now = time.time()
    deadline = now + max(10, int(timeout_sec))
    is_sub = auth_mode == "subscription" and fixture_transport is None
    rate_in = "0" if is_sub else "2.50"
    rate_out = "0" if is_sub else "15.00"
    pricing_doc = {
        "model": model,
        "context_window": 272000,
        "max_output_tokens": 16384,
        "input_per_million": rate_in,
        "output_per_million": rate_out,
        "cached_input_per_million": "0" if is_sub else "0.25",
        "cache_write_per_million": rate_in,
        "accepted_models": default_accepted_upstream_models(model),
    }
    budget_db = host_staging / f"outer-u-budget-{uuid4().hex[:8]}.sqlite"
    budget_run_id = f"outer-u-{identifier(run_id)[:40]}-{uuid4().hex[:8]}"
    effective_max_cost = "0" if is_sub else str(max_cost_usd)
    budget = RequestBudget(
        budget_db,
        budget_run_id,
        deadline,
        max_requests=max(1, int(max_requests)),
        max_cost_usd=effective_max_cost,
        account="outer-u-subscription" if is_sub else "outer-u-gateway",
        account_max_cost_usd=effective_max_cost,
        account_max_in_flight=4,
        max_in_flight=2,
        pricing=pricing_doc,
    )

    transport = fixture_transport
    subscription = None
    fallback = None
    if fixture_transport is None:
        if auth_mode == "subscription":
            if pi_api != "openai-responses":
                raise ValueError("subscription auth requires openai-responses pi_api")
            local_private(TOKEN_STORE)
            store = TokenStore()
            store.validate()
            subscription = Subscription(store, policy=quota_policy, used_percent_limit=quota_limit)
            if quota_policy == "fallback_gateway" and fallback_gateway_env:
                fb_route = auth_preflight("gateway", fallback_gateway_env, header=auth_header)
                fallback = GatewayTransport(fb_route.origin, fb_route.key, fb_route.header)
        else:
            if not gateway_env_file:
                raise ValueError("gateway auth_mode requires --gateway-env-file")
            gw_route = auth_preflight("gateway", gateway_env_file, header=auth_header)
            transport = GatewayTransport(gw_route.origin, gw_route.key, gw_route.header)

    session_id = str(uuid4())
    relay_log = host_staging / "outer-u-relay.jsonl"
    cost_summary_path = host_staging / "COST_SUMMARY.json"
    pi_log_path = host_staging / "pi-outer-u.log"
    docker = docker_factory(image)
    container_name = f"gen2-outer-u-{identifier(run_id)[:32]}-{uuid4().hex[:8]}"
    container_id: str | None = None
    exit_code: int | None = None
    timed_out = False
    error_detail: str | None = None

    with ExitStack() as stack:
        sockets = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="gen2-outer-u-", dir="/tmp")))
        relay = ModelRelay(
            sockets / "model.sock",
            transport,
            relay_log,
            budget=budget,
            subscription=subscription,
            fallback=fallback,
            endpoint=ENDPOINT[pi_api],
            session=session_id,
            cost_summary_path=cost_summary_path,
            telemetry_export_dir=None if fixture_transport is not None else default_telemetry_dir(),
            run_id=out_dir.name,
            run_dir=out_dir,
        )
        stack.enter_context(serve(relay))
        cmd = pi.argv(
            session_id,
            session_dir="/scratch/pi-sessions",
            tools=("read", "write", "edit", "find", "grep", "ls"),
        )
        try:
            container_id = docker.create(
                container_name,
                cmd,
                work=drafts_dir,
                scratch=runtime_dir,
                sockets=sockets,
                public=public_mounts,
                assets={},
                limits=limits,
                lease=None,
                model_only=True,
            )
            with pi_log_path.open("wb") as log_stream:
                proc = docker.attach(container_id, log_stream)
                try:
                    exit_code = proc.wait(timeout=max(5, int(timeout_sec)))
                except subprocess.TimeoutExpired:
                    timed_out = True
                    error_detail = f"pi_timeout_after_{timeout_sec}s"
                    docker.stop(container_id)
                    with suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=10)
        except Exception as exc:
            error_detail = f"{type(exc).__name__}: {exc}"
        finally:
            if container_id:
                with suppress(Exception):
                    docker.stop(container_id)
                with suppress(Exception):
                    docker.remove(container_id)

        cost_summary = {}
        if cost_summary_path.is_file():
            with suppress(OSError, ValueError):
                cost_summary = read_object(cost_summary_path, "outer-u cost summary")

    return {
        "ok": (not timed_out) and error_detail is None and exit_code == 0,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "error": error_detail,
        "drafts_dir": drafts_dir,
        "pi_log_path": str(pi_log_path),
        "cost_summary": cost_summary,
        "budget_status": budget.status(),
    }


def _publish_blocked(out_dir: Path, *, run_id: str, mode: str, reason: str, gates: dict[str, Any], started_at: float) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "gen2-outer-u-report-v1",
        "mode": mode,
        "status": "blocked",
        "blocked_reason": reason,
        "degraded_reason": None,
        "run_id": run_id,
        "gates": gates,
        "elapsed_sec": round(time.time() - started_at, 3),
        "recorded_at_utc": _utc_now(),
    }
    _atomic_write_json(out_dir / "U_REPORT.json", report)
    return report


def run_outer_u(
    *,
    mode: str = "local",
    run_id: str | None = None,
    run_dir: Path | None = None,
    state_root: Path = STATE,
    out_dir: Path | None = None,
    prior_tree: Path | None = None,
    prior_certs: Path | None = None,
    prior_promotion: Path | None = None,
    verifier_dir: Path | None = None,
    advisory_notes: list[Path] | None = None,
    epsilon_dev: str | Decimal | None = None,
    lb_subscore_salt: str | None = None,
    lb_subscore_tol: str | Decimal | None = None,
    no_pi: bool = False,
    model: str | None = None,
    pi_api: str = "openai-responses",
    thinking: str = "high",
    auth_mode: str = "subscription",
    auth_header: str = "bearer",
    gateway_env_file: Path | None = None,
    fallback_gateway_env: Path | None = None,
    quota_policy: str = "pause",
    quota_limit: float | None = 95.0,
    timeout_sec: int = DEFAULT_TIMEOUT_SEC,
    max_requests: int = DEFAULT_MAX_REQUESTS,
    max_cost_usd: str = "0",
    image: str = DEFAULT_IMAGE,
    limits: Limits | None = None,
    docker_factory=Docker,
    fixture_transport=None,
) -> dict[str, Any]:
    """Run Gen 2 Outer-U. Fails closed immediately for unsupported modes before touching inputs."""
    started_at = time.time()

    # P1-7: Global stub fails closed immediately before opening inputs or model routes.
    if mode != "local":
        return {
            "schema": "gen2-outer-u-report-v1",
            "mode": mode,
            "status": "blocked",
            "error": "unsupported_mode",
            "blocked_reason": "unsupported_mode",
        }

    if out_dir is None:
        raise ValueError("--out-dir is required")
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    host_staging = out_dir / ".host-staging"
    host_staging.mkdir(parents=True, exist_ok=True)

    resolved_run_id = identifier(run_id or (Path(run_dir).resolve().name if run_dir else ""))
    gates: dict[str, Any] = {}

    # 1. Verify private Host state and acquire exited-run writer lock (P0-1, P0-9).
    try:
        private = private_directory(Path(state_root) / resolved_run_id)
    except ValueError as exc:
        gates["private_state"] = {"ok": False, "detail": str(exc)}
        return _publish_blocked(out_dir, run_id=resolved_run_id, mode=mode, reason="invalid_private_state", gates=gates, started_at=started_at)

    with writer(private):
        try:
            run_state = read_object(private / "RUN.json", "RUN.json")
            judge_cfg = read_object(private / "JUDGE.json", "JUDGE.json")
        except ValueError as exc:
            gates["run_exited_sealed"] = {"ok": False, "detail": str(exc)}
            return _publish_blocked(out_dir, run_id=resolved_run_id, mode=mode, reason="missing_private_authority", gates=gates, started_at=started_at)

        if (
            run_state.get("run_id") != resolved_run_id
            or run_state.get("phase") != "sealed"
            or run_state.get("box_stopped") is not True
            or not isinstance(run_state.get("writer_exited_at"), (int, float))
            or not math.isfinite(float(run_state["writer_exited_at"]))
        ):
            gates["run_exited_sealed"] = {"ok": False, "detail": "run must be sealed with box_stopped=true and exited writer"}
            return _publish_blocked(out_dir, run_id=resolved_run_id, mode=mode, reason="run_not_sealed_or_active", gates=gates, started_at=started_at)
        gates["run_exited_sealed"] = {"ok": True, "phase": "sealed", "writer_exited_at": run_state["writer_exited_at"]}

        resolved_run_dir = Path(run_dir).resolve() if run_dir else Path(run_state["run_path"]).resolve()
        if run_state.get("run_path") and Path(run_state["run_path"]).resolve() != resolved_run_dir:
            gates["run_path_binding"] = {"ok": False, "detail": "run_dir does not match RUN.json run_path"}
            return _publish_blocked(out_dir, run_id=resolved_run_id, mode=mode, reason="run_path_mismatch", gates=gates, started_at=started_at)

        # P1-3: Producer kind contract check (fail-closed unsupported_kind).
        task_kind = str(judge_cfg.get("task") or "")
        if task_kind == "kaggle":
            task_cfg = judge_cfg.get("kaggle") or {}
            producer_kind = str(task_cfg.get("type") or "")
            if producer_kind not in SUPPORTED_PRODUCER_KINDS:
                gates["producer_kind"] = {"ok": False, "detail": f"unsupported_kind:{producer_kind}"}
                return _publish_blocked(out_dir, run_id=resolved_run_id, mode=mode, reason="unsupported_kind", gates=gates, started_at=started_at)
        elif task_kind in SUPPORTED_GENERIC_TASKS:
            task_cfg = judge_cfg.get(task_kind) or judge_cfg.get("local") or {}
            producer_kind = str(task_cfg.get("type") or task_kind)
        else:
            gates["producer_kind"] = {"ok": False, "detail": f"unsupported_kind:{judge_cfg.get('task')}"}
            return _publish_blocked(out_dir, run_id=resolved_run_id, mode=mode, reason="unsupported_kind", gates=gates, started_at=started_at)
        gates["producer_kind"] = {"ok": True, "kind": producer_kind}

        # P0-9: Byte-identical verification of private vs root SEAL, FINAL_CLOSEOUT, DELIVERY.
        private_host = private / "host"
        closeout_files: dict[str, dict[str, Any]] = {}
        for fname in ("SEAL.json", "FINAL_CLOSEOUT.json", "DELIVERY.json"):
            p_path = private_host / fname
            r_path = resolved_run_dir / fname
            if not (p_path.is_file() and r_path.is_file()) or p_path.is_symlink() or r_path.is_symlink():
                gates["closeout_integrity"] = {"ok": False, "detail": f"missing_or_symlink:{fname}"}
                return _publish_blocked(out_dir, run_id=resolved_run_id, mode=mode, reason="closeout_missing", gates=gates, started_at=started_at)
            p_bytes = _read_regular_bytes(p_path)
            r_bytes = _read_regular_bytes(r_path)
            if p_bytes != r_bytes:
                gates["closeout_integrity"] = {"ok": False, "detail": f"byte_mismatch:{fname}"}
                return _publish_blocked(out_dir, run_id=resolved_run_id, mode=mode, reason="closeout_integrity_mismatch", gates=gates, started_at=started_at)
            closeout_files[fname] = json.loads(p_bytes.decode("utf-8"))

        seal = closeout_files["SEAL.json"]
        closeout = closeout_files["FINAL_CLOSEOUT.json"]
        delivery_doc = closeout_files["DELIVERY.json"]
        if delivery_doc.get("seal") != seal or delivery_doc.get("closeout") != closeout:
            gates["closeout_integrity"] = {"ok": False, "detail": "delivery_json_binding_mismatch"}
            return _publish_blocked(out_dir, run_id=resolved_run_id, mode=mode, reason="closeout_integrity_mismatch", gates=gates, started_at=started_at)
        gates["closeout_integrity"] = {"ok": True, "verified_files": ["SEAL.json", "FINAL_CLOSEOUT.json", "DELIVERY.json"]}

        competition = str(task_cfg.get("competition") or task_cfg.get("task_id") or closeout.get("competition") or "unknown")
        metric = str(task_cfg.get("metric") or "score")
        direction = int(run_state.get("direction", 1))
        if direction not in (1, -1):
            gates["direction"] = {"ok": False, "detail": f"invalid_direction:{direction}"}
            return _publish_blocked(out_dir, run_id=resolved_run_id, mode=mode, reason="invalid_direction", gates=gates, started_at=started_at)

        # Load all Host private eval rows.
        eval_rows: dict[str, dict[str, Any]] = {}
        eval_dir = private_host / "eval"
        if eval_dir.is_dir():
            for ep in sorted(eval_dir.glob("*.json")):
                if ep.is_symlink():
                    continue
                row = read_object(ep, f"eval:{ep.name}")
                if row.get("id"):
                    eval_rows[str(row["id"])] = row

        # Verify sealed seats & collect canonical artifact SHAs.
        seat_ids = list(seal.get("refs") or (seal.get("seats") or {}).keys())
        seat_verified_info: dict[str, dict[str, Any]] = {}
        seat_canonical_shas: dict[str, str] = {}
        seat_dev_map: dict[str, tuple[Decimal, str]] = {}
        artifact_gate_ok = True
        artifact_gate_errors: list[str] = []

        for cid in seat_ids:
            if cid == (run_state.get("t0") or {}).get("id") and cid not in eval_rows:
                # T0 fallback seat
                t0_obj = run_state["t0"]
                t0_dev = _parse_decimal(t0_obj.get("dev_score"), field="t0:dev_score")
                t0_ident = t0_obj.get("identity") or {}
                t0_sha = str(t0_ident.get("entry_sha256") or t0_ident.get("sha256") or "")
                seat_verified_info[cid] = {
                    "is_t0": True,
                    "artifact_ok": True,
                    "artifact_detail": "frozen_t0",
                    "delivery_ok": False,
                    "delivery_detail": "t0_fallback",
                    "canonical_artifact_sha": t0_sha,
                    "startpoint_sha256": t0_ident.get("sha256"),
                    "entry_sha256": t0_ident.get("entry_sha256"),
                    "delivery_csv_sha256": None,
                    "retained_path": str(run_state.get("baseline_source") or ""),
                }
                if t0_sha:
                    seat_canonical_shas[cid] = t0_sha
                if t0_dev is not None and t0_sha:
                    seat_dev_map[cid] = (t0_dev, t0_sha)
                continue

            row = eval_rows.get(cid)
            if not row or row.get("state") != "scored":
                artifact_gate_ok = False
                artifact_gate_errors.append(f"{cid}:missing_or_unscored_eval")
                seat_verified_info[cid] = {"artifact_ok": False, "artifact_detail": "missing_or_unscored_eval", "delivery_ok": False, "delivery_detail": "not_scored"}
                continue
            deliv_ok, deliv_detail = _check_affirmative_delivery(producer_kind, row.get("delivery"))
            art_ok, art_info, art_detail = _verify_candidate_artifact(private_host, cid, producer_kind, row, seal)
            if not art_ok:
                artifact_gate_ok = False
                artifact_gate_errors.append(f"{cid}:{art_detail}")
            seat_verified_info[cid] = {
                "is_t0": False,
                "artifact_ok": art_ok,
                "artifact_detail": art_detail,
                "delivery_ok": deliv_ok,
                "delivery_detail": deliv_detail,
                **art_info,
            }
            dev_dec = _parse_decimal(row.get("dev_score"), field=f"eval:{cid}:dev_score")
            c_sha = art_info.get("canonical_artifact_sha")
            if c_sha:
                seat_canonical_shas[cid] = c_sha
            if dev_dec is not None and c_sha:
                seat_dev_map[cid] = (dev_dec, c_sha)

        gates["artifact_shas"] = {"ok": artifact_gate_ok, "errors": artifact_gate_errors}
        if not artifact_gate_ok:
            return _publish_blocked(out_dir, run_id=resolved_run_id, mode=mode, reason="artifact_integrity_failure", gates=gates, started_at=started_at)

        # Collect authoritative Public LB records (strictly private Host state).
        lb_by_cid, pending_lb_actions, lb_conflicts = _collect_authoritative_lb(
            private, competition, seat_canonical_shas, scan_outbox=(task_kind == "kaggle"),
        )

        # Resolve epsilon_dev (floor = task min_effect > 0) and optional lb_subscore_consistency.
        min_effect_dec = _parse_decimal(task_cfg.get("min_effect", "1e-6"), field="min_effect")
        if min_effect_dec is None or min_effect_dec <= 0:
            min_effect_dec = Decimal("1e-6")
        if epsilon_dev is not None:
            eps_dec = _parse_decimal(epsilon_dev, field="epsilon_dev")
            if eps_dec is None or eps_dec <= 0 or eps_dec < min_effect_dec:
                gates["epsilon_dev"] = {"ok": False, "detail": f"epsilon_dev ({eps_dec}) must be >= min_effect ({min_effect_dec}) > 0"}
                return _publish_blocked(out_dir, run_id=resolved_run_id, mode=mode, reason="invalid_epsilon_dev", gates=gates, started_at=started_at)
        else:
            eps_dec = min_effect_dec

        tol_dec: Decimal | None = None
        if lb_subscore_salt is not None:
            tol_dec = _parse_decimal(lb_subscore_tol if lb_subscore_tol is not None else "0.0001", field="lb_subscore_tol")
            if tol_dec is None or tol_dec < 0:
                gates["lb_subscore_consistency"] = {"ok": False, "detail": "invalid_lb_subscore_tol"}
                return _publish_blocked(out_dir, run_id=resolved_run_id, mode=mode, reason="invalid_lb_subscore_tol", gates=gates, started_at=started_at)
        ruler_correlation = "correlated" if lb_subscore_salt is not None else "independent"

        # Prior T0 authoritative values (dev from frozen RUN.json, optional verified LB from prior promotion / RUN.json).
        prior_t0 = run_state.get("t0") or {}
        prior_t0_id = str(prior_t0.get("id") or "t0")
        prior_dev = _parse_decimal(prior_t0.get("dev_score"), field="t0:dev_score")
        prior_verified_lb: Decimal | None = None
        prior_verified_lb_meta: dict[str, Any] | None = None
        if isinstance(prior_t0.get("public_lb_verified"), dict):
            prior_verified_lb = _parse_decimal(prior_t0["public_lb_verified"].get("score"), field="t0:public_lb_verified")
            prior_verified_lb_meta = {
                "score": str(prior_verified_lb),
                "ref": _normalize_ref(prior_t0["public_lb_verified"].get("ref")),
                "account": prior_t0["public_lb_verified"].get("account"),
                "source": "private/RUN.json#t0.public_lb_verified",
            }
        elif prior_promotion is not None and Path(prior_promotion).is_file():
            pp_doc = read_object(Path(prior_promotion), "prior T0_PROMOTION.json")
            pp_lb = (pp_doc.get("selected") or {}).get("public_lb")
            if isinstance(pp_lb, dict) and pp_lb.get("score") is not None:
                prior_verified_lb = _parse_decimal(pp_lb["score"], field="prior_promotion:public_lb")
                prior_verified_lb_meta = {
                    "score": str(prior_verified_lb),
                    "ref": _normalize_ref(pp_lb.get("ref")),
                    "account": pp_lb.get("account"),
                    "source": str(Path(prior_promotion).resolve()),
                }

        # 2. Pure Host T0_PROMOTION computation BEFORE Pi (P0-2, P0-3, P0-6).
        seats_evaluated: list[dict[str, Any]] = []
        eligible_candidates: list[dict[str, Any]] = []
        consistency_conflicts: list[dict[str, Any]] = list(lb_conflicts)

        for cid in seat_ids:
            info = seat_verified_info[cid]
            if info.get("is_t0"):
                continue
            row = eval_rows[cid]
            dev_dec = _parse_decimal(row.get("dev_score"), field=f"eval:{cid}:dev_score")
            dev_delta = (dev_dec - prior_dev) if (dev_dec is not None and prior_dev is not None) else None
            ineligible_reasons: list[str] = []
            if not info.get("delivery_ok"):
                ineligible_reasons.append(str(info.get("delivery_detail")))
            if not info.get("artifact_ok"):
                ineligible_reasons.append(str(info.get("artifact_detail")))
            if dev_dec is None:
                ineligible_reasons.append("missing_dev_score")
            elif prior_dev is not None and direction * (dev_dec - prior_dev) < eps_dec:
                ineligible_reasons.append(f"below_epsilon_dev:{dev_delta}<{eps_dec}")

            # Select best verified LB for this seat (if any) & check optional lb_dev_subscore_consistency.
            cand_lbs = lb_by_cid.get(cid, [])
            best_lb: VerifiedLBRecord | None = None
            best_cons: dict[str, Any] | None = None
            has_lb_conflict = False
            if cand_lbs:
                ordered_lbs = sorted(cand_lbs, key=lambda r: direction * r.score, reverse=True)
                for lb_rec in ordered_lbs:
                    cons = _check_lb_subscore_consistency(row, lb_rec, lb_subscore_salt, tol_dec)
                    if cons is not None and cons["status"] == "conflict":
                        has_lb_conflict = True
                        best_cons = cons
                        consistency_conflicts.append({
                            "kind": "lb_dev_subscore_consistency_conflict",
                            "candidate_id": cid,
                            "ref": lb_rec.ref,
                            "account": lb_rec.account,
                            **cons,
                        })
                        continue
                    best_lb = lb_rec
                    best_cons = cons
                    break

            if has_lb_conflict and best_lb is None:
                ineligible_reasons.append("lb_dev_subscore_consistency_conflict")
            if prior_verified_lb is not None:
                if best_lb is None:
                    ineligible_reasons.append("no_verified_lb_against_incumbent_lb_floor")
                elif direction * (best_lb.score - prior_verified_lb) < 0:
                    ineligible_reasons.append(f"regressed_below_incumbent_verified_lb:{best_lb.score}<{prior_verified_lb}")

            eligible = len(ineligible_reasons) == 0
            seat_rec = {
                "candidate_id": cid,
                "dev_score": str(dev_dec) if dev_dec is not None else None,
                "dev_delta_vs_prior": str(dev_delta) if dev_delta is not None else None,
                "dev_source": f"private/host/eval/{cid}.json#dev_score",
                "eligible": eligible,
                "ineligible_reasons": ineligible_reasons,
                "artifact_verified": bool(info.get("artifact_ok")),
                "delivery_verified": bool(info.get("delivery_ok")),
                "artifact_sha": info.get("canonical_artifact_sha"),
                "startpoint_sha256": info.get("startpoint_sha256"),
                "entry_sha256": info.get("entry_sha256"),
                "delivery_csv_sha256": info.get("delivery_csv_sha256"),
                "retained_path": info.get("retained_path"),
                "identity": row.get("identity"),
                "verified_public_lb": best_lb.to_dict() if best_lb is not None else None,
                "lb_dev_subscore_consistency": best_cons,
                "_rank_key": (
                    best_lb is not None,
                    direction * best_lb.score if best_lb is not None else Decimal(0),
                    direction * dev_dec if dev_dec is not None else Decimal("-Infinity"),
                ),
            }
            seats_evaluated.append(seat_rec)
            if eligible:
                eligible_candidates.append(seat_rec)

        gates["lb_subscore_consistency"] = {
            "ok": not any(c["kind"] == "lb_dev_subscore_consistency_conflict" for c in consistency_conflicts),
            "configured_salt": lb_subscore_salt,
            "tolerance": str(tol_dec) if tol_dec is not None else None,
            "conflicts": [c for c in consistency_conflicts if c["kind"] == "lb_dev_subscore_consistency_conflict"],
        }

        # Rank eligible seats identically to runner.select: (has_verified_lb, directional_lb, directional_dev).
        if eligible_candidates:
            winner = max(eligible_candidates, key=lambda r: r["_rank_key"])
            has_lb = winner["verified_public_lb"] is not None
            action = "promote"
            reason = "highest_verified_public_lb" if has_lb else "best_delivery_checked_development"
            provisional = (not has_lb) and (prior_verified_lb is None)
            selected_block = {
                "candidate_id": winner["candidate_id"],
                "dev_score": winner["dev_score"],
                "dev_delta_vs_prior": winner["dev_delta_vs_prior"],
                "dev_source": winner["dev_source"],
                "public_lb": winner["verified_public_lb"],
                "artifact_sha": winner["artifact_sha"],
                "startpoint_sha256": winner["startpoint_sha256"],
                "entry_sha256": winner["entry_sha256"],
                "delivery_csv_sha256": winner["delivery_csv_sha256"],
                "retained_path": winner["retained_path"],
                "identity": winner["identity"],
            }
            promoted_id = winner["candidate_id"]
            promoted_dev = Decimal(winner["dev_score"])
            t0_changed = promoted_id != prior_t0_id
        else:
            action = "retain"
            if any(any(r.startswith("below_epsilon_dev:") for r in s["ineligible_reasons"]) for s in seats_evaluated):
                reason = "retain_incumbent_below_epsilon_dev"
            elif any("lb_dev_subscore_consistency_conflict" in s["ineligible_reasons"] for s in seats_evaluated):
                reason = "retain_incumbent_lb_consistency_conflict"
            else:
                reason = "retain_incumbent_no_eligible_seat"
            provisional = False
            t0_ident = prior_t0.get("identity") or {}
            selected_block = {
                "candidate_id": prior_t0_id,
                "dev_score": str(prior_dev) if prior_dev is not None else None,
                "dev_delta_vs_prior": "0",
                "dev_source": "private/RUN.json#t0.dev_score",
                "public_lb": prior_verified_lb_meta,
                "artifact_sha": str(t0_ident.get("entry_sha256") or t0_ident.get("sha256") or ""),
                "startpoint_sha256": t0_ident.get("sha256"),
                "entry_sha256": t0_ident.get("entry_sha256"),
                "delivery_csv_sha256": None,
                "retained_path": str(run_state.get("baseline_source") or ""),
                "identity": t0_ident,
            }
            promoted_id = prior_t0_id
            promoted_dev = prior_dev
            t0_changed = False

        # Strip internal sort key before serializing.
        public_seats = [{k: v for k, v in s.items() if not k.startswith("_")} for s in seats_evaluated]
        t0_promotion = {
            "schema": "gen2-outer-u-t0-promotion-v1",
            "run_id": resolved_run_id,
            "competition": competition,
            "producer_kind": producer_kind,
            "metric": metric,
            "direction": direction,
            "action": action,
            "provisional": provisional,
            "reason": reason,
            "ruler_correlation": ruler_correlation,
            "epsilon_dev": str(eps_dec),
            "min_effect": str(min_effect_dec),
            "prior_t0": {
                "id": prior_t0_id,
                "dev_score": str(prior_dev) if prior_dev is not None else None,
                "dev_source": "private/RUN.json#t0.dev_score",
                "verified_public_lb": prior_verified_lb_meta,
                "identity": prior_t0.get("identity"),
            },
            "selected": selected_block,
            "seats_evaluated": public_seats,
            "conflicts": consistency_conflicts,
            "computed_at_utc": _utc_now(),
        }

        # 3. Mechanical detectors: workspace regression, trajectory divergence, pending actions, unresolved claims.
        workspace_regression = _detect_workspace_regression(
            resolved_run_dir, run_state, eval_rows, seat_dev_map, direction, promoted_id, promoted_dev,
        )
        divergence = _check_trajectory_divergence(resolved_run_dir, seal)
        unresolved_claims = _parse_advisory_notes(list(advisory_notes or ()))

        pending_actions: list[dict[str, Any]] = []
        if closeout.get("manual_selection_required") is True:
            sel_conf = closeout.get("selection_confirmation") or {}
            pending_actions.append({
                "action": "manual_selection_required",
                "scope": "operator_kaggle_ui",
                "account": closeout.get("account") or sel_conf.get("account"),
                "competition": competition,
                "unconfirmed_seats": sel_conf.get("unconfirmed_seats") or list(seal.get("refs") or ()),
                "confirmed_refs": sel_conf.get("confirmed_refs") or [],
                "competition_deadline_utc": run_state.get("competition_deadline_utc"),
                "observed_at": closeout.get("closed_at"),
                "warning": closeout.get("selection_warning") or sel_conf.get("warning"),
            })
        for pa in pending_lb_actions:
            pa["competition_deadline_utc"] = run_state.get("competition_deadline_utc")
            pending_actions.append(pa)

        # Build compact eval ledger (<= 1 KiB telemetry/candidate) & retained assets index.
        compact_ledger: list[dict[str, Any]] = []
        retained_assets: list[dict[str, Any]] = []
        known_shas: set[str] = set()
        if selected_block.get("artifact_sha"):
            known_shas.add(str(selected_block["artifact_sha"]))
        for cid, row in sorted(eval_rows.items(), key=lambda kv: float(kv[1].get("queued_at") or 0.0)):
            ident = row.get("identity") or {}
            deliv_ok, _ = _check_affirmative_delivery(producer_kind, row.get("delivery"))
            art_sha = (
                (row.get("prediction_sha") or {}).get("test_pred")
                if producer_kind == "csv"
                else (ident.get("entry_sha256") if producer_kind == "direct_zip" else ident.get("sha256"))
            )
            for s in (art_sha, ident.get("sha256"), ident.get("entry_sha256")):
                if s:
                    known_shas.add(str(s))
            dev_d = _parse_decimal(row.get("dev_score"), field=f"eval:{cid}:dev_score")
            compact_ledger.append({
                "id": cid,
                "state": row.get("state"),
                "dev_score": str(dev_d) if dev_d is not None else None,
                "proxy_score": row.get("proxy_score"),
                "delivery_valid": deliv_ok,
                "artifact_sha": art_sha,
                "note": sanitize_line(str(row.get("note") or ""), max_len=280),
                "telemetry_compact": _compact_telemetry(row.get("telemetry")),
            })
            if ident.get("sha256") and ident.get("entry"):
                sp = stored_path(private_host, cid, ident)
                if sp.exists():
                    retained_assets.append({
                        "artifact_id": cid,
                        "sha256": str(art_sha or ident["sha256"]),
                        "frozen_path": str(sp),
                        "span": str(ident.get("entry") or "full"),
                        "provenance": f"host_retained:{resolved_run_id}:{cid}",
                        "license_status": "claimed",
                        "runnable": cid in seat_ids and deliv_ok,
                    })

        # Snapshot prior TREE & prior CERTS (if provided or inside run public-config).
        prior_tree_path = Path(prior_tree).resolve() if prior_tree else (
            (resolved_run_dir / "public-config/TREE.md")
            if (resolved_run_dir / "public-config/TREE.md").is_file()
            else None
        )
        prior_tree_text = ""
        parent_tree_sha: str | None = None
        if prior_tree_path and prior_tree_path.is_file() and not prior_tree_path.is_symlink():
            pt_bytes = _read_regular_bytes(prior_tree_path)
            parent_tree_sha = _sha256_bytes(pt_bytes)
            prior_tree_text = pt_bytes.decode("utf-8", errors="replace")
            _atomic_write_text(host_staging / "parent_tree.md", prior_tree_text)

        prior_certs_list: list[dict[str, Any]] = []
        prior_certs_text = ""
        parent_certs_sha: str | None = None
        if prior_certs and Path(prior_certs).is_file() and not Path(prior_certs).is_symlink():
            pc_bytes = _read_regular_bytes(Path(prior_certs))
            parent_certs_sha = _sha256_bytes(pc_bytes)
            prior_certs_text = pc_bytes.decode("utf-8", errors="replace")
            for line in prior_certs_text.splitlines():
                line = line.strip()
                if line:
                    with suppress(ValueError):
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            prior_certs_list.append(obj)

        # Stage curated <=192 KiB read-only evidence view BEFORE releasing lock (snapshot is now complete).
        authoritative_facts = {
            "schema": "gen2-outer-u-facts-v1",
            "run_id": resolved_run_id,
            "competition": competition,
            "producer_kind": producer_kind,
            "metric": metric,
            "direction": direction,
            "competition_deadline_utc": run_state.get("competition_deadline_utc"),
            "research_stop": run_state.get("research_stop"),
            "sealed_at": seal.get("sealed_at"),
            "closed_at": closeout.get("closed_at"),
            "t0_promotion": t0_promotion,
            "workspace_selection_regressed": workspace_regression,
            "divergence": divergence,
            "pending_actions": pending_actions,
            "unresolved_claims": unresolved_claims,
        }
        evidence_dir = host_staging / "evidence"
        evidence_sizes, corpus_text = _stage_evidence_view(
            evidence_dir,
            authoritative_facts=authoritative_facts,
            compact_ledger=compact_ledger,
            retained_assets=retained_assets,
            prior_tree_text=prior_tree_text,
            prior_certs_text=prior_certs_text,
            run_dir=resolved_run_dir,
        )

        # Also include optional read-only verifier text & SHA in grounding corpus.
        if verifier_dir is not None:
            vp = Path(verifier_dir).resolve()
            if vp.is_file() and not vp.is_symlink():
                v_bytes = _read_regular_bytes(vp, max_bytes=512 * 1024)
                known_shas.add(_sha256_bytes(v_bytes))
                corpus_text += "\n" + v_bytes.decode("utf-8", errors="replace")
            elif vp.is_dir() and not vp.is_symlink():
                for child in sorted(vp.rglob("*.py"))[:16]:
                    if child.is_file() and not child.is_symlink():
                        with suppress(ValueError, OSError):
                            cb = _read_regular_bytes(child, max_bytes=128 * 1024)
                            known_shas.add(_sha256_bytes(cb))
                            corpus_text += "\n" + cb.decode("utf-8", errors="replace")

        resolved_model = model or str(task_cfg.get("model") or ("gpt-6.2-astra" if task_kind == "kaggle" else ""))
        if not no_pi and not resolved_model:
            raise ValueError("explicit model is required for Outer-U Pi synthesis")

    # 4. Run CPU-only Pi synthesis (outside run writer lock — run snapshot is frozen in .host-staging).
    pi_meta: dict[str, Any] = {
        "enabled": not no_pi,
        "auth_mode": auth_mode,
        "model": resolved_model,
        "pi_api": pi_api,
        "thinking": thinking,
        "exit_code": None,
        "timed_out": False,
    }
    budget_report: dict[str, Any] = {
        "timeout_sec": int(timeout_sec),
        "max_requests": int(max_requests),
        "requests_used": 0,
        "tokens": {"input": 0, "cached": 0, "output": 0},
        "spent_usd": 0.0,
    }
    status = "degraded"
    degraded_reason: str | None = None
    ingested_drafts: dict[str, Any] = {}

    if no_pi:
        degraded_reason = "pi_disabled"
        gates["pi_execution"] = {"ok": False, "detail": "skipped_no_pi"}
        gates["scratch_security"] = {"ok": True, "detail": "skipped_no_pi"}
        gates["marker_injection"] = {"ok": True, "detail": "skipped_no_pi"}
        gates["secret_scan"] = {"ok": True, "detail": "skipped_no_pi"}
        gates["numeric_grounding"] = {"ok": True, "detail": "skipped_no_pi"}
    else:
        pi_res = _run_pi_synthesis(
            out_dir=out_dir,
            run_id=resolved_run_id,
            competition=competition,
            evidence_dir=evidence_dir,
            verifier_path=verifier_dir,
            model=resolved_model,
            pi_api=pi_api,
            thinking=thinking,
            auth_mode=auth_mode,
            auth_header=auth_header,
            gateway_env_file=gateway_env_file,
            fallback_gateway_env=fallback_gateway_env,
            quota_policy=quota_policy,
            quota_limit=quota_limit,
            timeout_sec=timeout_sec,
            max_requests=max_requests,
            max_cost_usd=max_cost_usd,
            image=image,
            limits=limits or Limits(cpus=4, memory_gib=8, shm_gib=2, pids=256),
            docker_factory=docker_factory,
            fixture_transport=fixture_transport,
        )
        pi_meta["exit_code"] = pi_res["exit_code"]
        pi_meta["timed_out"] = pi_res["timed_out"]
        cs = pi_res.get("cost_summary") or {}
        if cs:
            budget_report["requests_used"] = int(cs.get("requests", 0))
            budget_report["tokens"] = {
                "input": int(cs.get("input_tokens", 0)),
                "cached": int(cs.get("cached_input_tokens", 0)),
                "output": int(cs.get("output_tokens", 0)),
            }
            budget_report["spent_usd"] = float(cs.get("spent_usd", 0.0))

        if not pi_res["ok"]:
            degraded_reason = pi_res["error"] or f"pi_exit_{pi_res['exit_code']}"
            gates["pi_execution"] = {"ok": False, "detail": degraded_reason}
        else:
            gates["pi_execution"] = {"ok": True, "exit_code": 0}
            ok_draft, ingested_drafts, draft_issues = _ingest_pi_scratch(
                pi_res["drafts_dir"],
                corpus_text=corpus_text,
                known_shas=known_shas,
            )
            by_gate: dict[str, list[dict[str, Any]]] = {}
            for iss in draft_issues:
                by_gate.setdefault(iss["gate"], []).append(iss)
            for gname in ("scratch_security", "marker_injection", "secret_scan", "numeric_grounding", "output_budgets"):
                gates[gname] = {"ok": gname not in by_gate, "issues": by_gate.get(gname, [])}
            if ok_draft:
                status = "ready"
                degraded_reason = None
            else:
                status = "degraded"
                degraded_reason = draft_issues[0]["reason"] if draft_issues else "invalid_pi_draft"

    # 5. Host-render all 6 authoritative artifacts atomically into OUT/ (P0-5, P0-6, P0-8, P1-2, P1-4, P1-8).
    u_revision = f"{resolved_run_id}-{_utc_now().replace(':', '').replace('-', '')}"

    # 5a. CERTS.jsonl (append-only: prior + Host mechanical certs + grounded Pi proposals if ready).
    certs_rows: list[dict[str, Any]] = list(prior_certs_list)
    existing_cert_keys = {(str(r.get("id")), str(r.get("evidence_sha"))) for r in certs_rows}
    added_host_certs = 0
    added_pi_certs = 0

    host_mech_certs: list[dict[str, Any]] = []
    if workspace_regression.get("detected"):
        host_mech_certs.append({
            "id": f"host-workspace-regression-{resolved_run_id}",
            "scope": f"{competition} workspace selection vs sealed seats",
            "contract_rev": f"run:{resolved_run_id}",
            "evidence_sha": str(workspace_regression.get("candidate_sha") or ""),
            "outcome": (
                f"Workspace held regressed {workspace_regression.get('candidate_id')} "
                f"(dev={workspace_regression.get('candidate_dev')}, delta={workspace_regression.get('dev_delta_vs_best_sealed_rounded')} "
                f"vs best sealed {workspace_regression.get('best_sealed_id')})."
            ),
            "reopen_condition": "Never use unsealed workspace artifact as anchor; promote only verified sealed seats.",
            "status": "verified",
            "authority": "host_verified",
            "run_id": resolved_run_id,
            "recorded_at_utc": _utc_now(),
        })
    for seat in public_seats:
        if any(r.startswith("below_epsilon_dev:") for r in seat["ineligible_reasons"]):
            host_mech_certs.append({
                "id": f"host-low-effect-{seat['candidate_id'][:14]}",
                "scope": f"{competition} epsilon_dev={t0_promotion['epsilon_dev']}",
                "contract_rev": f"run:{resolved_run_id}",
                "evidence_sha": str(seat.get("artifact_sha") or ""),
                "outcome": f"Seat {seat['candidate_id']} dev delta {seat['dev_delta_vs_prior']} below epsilon_dev {t0_promotion['epsilon_dev']}; not promoted.",
                "reopen_condition": f"Achieve directional dev gain >= {t0_promotion['epsilon_dev']}.",
                "status": "closed",
                "authority": "host_verified",
                "run_id": resolved_run_id,
                "recorded_at_utc": _utc_now(),
            })

    for hc in host_mech_certs:
        k = (hc["id"], hc["evidence_sha"])
        if k not in existing_cert_keys:
            certs_rows.append(hc)
            existing_cert_keys.add(k)
            added_host_certs += 1

    if status == "ready":
        for pc in ingested_drafts.get("certs_proposals.json") or ():
            row = {
                "id": pc["id"],
                "scope": pc["scope"],
                "contract_rev": pc["contract_rev"],
                "evidence_sha": pc["evidence_sha"],
                "outcome": pc["outcome"],
                "reopen_condition": pc["reopen_condition"],
                "status": pc["status"],
                "authority": "pi_synthesized_grounded" if pc.get("evidence_sha_grounded") else "pi_synthesized",
                "run_id": resolved_run_id,
                "recorded_at_utc": _utc_now(),
            }
            k = (row["id"], row["evidence_sha"])
            if k not in existing_cert_keys:
                certs_rows.append(row)
                existing_cert_keys.add(k)
                added_pi_certs += 1

    certs_jsonl = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in certs_rows)

    # 5b. TREE_NEXT.md (Host-rendered verified standings + markers + CERTS index + bounded Pi narrative).
    prior_markers, prior_body = _extract_gen2_result_markers(prior_tree_text)
    merged_markers: list[tuple[str, str]] = list(prior_markers)
    seen_marker_lines = {m for m, _ in merged_markers}
    for cid, lbs in sorted(lb_by_cid.items()):
        for rec in lbs:
            # Skip conflicted LBs when publishing verified markers!
            if any(c.get("candidate_id") == cid and c.get("ref") == rec.ref for c in consistency_conflicts):
                continue
            m_line, b_line = _format_gen2_result_marker(resolved_run_id, cid, rec.ref, metric, rec.score)
            if m_line not in seen_marker_lines:
                merged_markers.append((m_line, b_line))
                seen_marker_lines.add(m_line)

    host_tree_section = _build_host_tree_section(
        run_id=resolved_run_id,
        competition=competition,
        status=status,
        u_revision=u_revision,
        parent_tree_sha=parent_tree_sha,
        promotion=t0_promotion,
        certs=certs_rows,
        markers=merged_markers,
        workspace_regression=workspace_regression,
        degraded_reason=degraded_reason,
    )
    if status == "ready" and ingested_drafts.get("tree_narrative.md"):
        narrative_section = "## Research Synthesis (Pi Narrative)\n\n" + ingested_drafts["tree_narrative.md"] + "\n"
    else:
        # Degraded fallback (P0-6): preserve prior scoped research; suppress old anchor-specific recs if T0 changed.
        if t0_changed:
            narrative_section = (
                "## Research Synthesis (Degraded Host Fallback)\n\n"
                f"_Pi synthesis unavailable (`{degraded_reason}`). T0 advanced to `{selected_block['candidate_id']}`; "
                "prior anchor-specific recommendations are withheld pending fresh synthesis. "
                "Verified standings, markers, and `CERTS.jsonl` above are Host-authoritative._\n"
            )
        else:
            preserved = _truncate_utf8(prior_body, 10 * 1024) if prior_body else "_No prior TREE narrative available._"
            narrative_section = (
                "## Research Synthesis (Degraded Host Fallback — Prior Narrative Preserved)\n\n"
                f"_Pi synthesis unavailable (`{degraded_reason}`). T0 retained (`{selected_block['candidate_id']}`)._\n\n"
                + preserved + "\n"
            )
    tree_next_text = host_tree_section + narrative_section

    # 5c. DEV_BRIEF_NEXT.md (Host authoritative section FIRST + Pi non-binding section).
    dev_brief_next_text = _render_dev_brief_next(
        run_id=resolved_run_id,
        competition=competition,
        producer_kind=producer_kind,
        metric=metric,
        direction=direction,
        promotion=t0_promotion,
        pending_actions=pending_actions,
        workspace_regression=workspace_regression,
        unresolved_claims=unresolved_claims,
        eval_ledger_compact=compact_ledger,
        retained_assets=retained_assets,
        pi_advice=ingested_drafts.get("dev_brief_advice.md") if status == "ready" else None,
        status=status,
        degraded_reason=degraded_reason,
        t0_changed=t0_changed,
    )

    # 5d. REUSABLE_ASSETS_MANIFEST.json (references only, license_status="claimed", loose work/ non-runnable).
    manifest_assets: list[dict[str, Any]] = list(retained_assets)
    seen_asset_keys = {(a["artifact_id"], a["sha256"]) for a in manifest_assets}
    if status == "ready":
        for ref_item in ingested_drafts.get("asset_refs.json") or ():
            fp = ref_item["frozen_path"]
            is_mutable_work = fp.startswith("/work") or "/work/" in fp
            sha_grounded = ref_item["sha256"] in known_shas
            key = (ref_item["artifact_id"], ref_item["sha256"])
            if key not in seen_asset_keys:
                manifest_assets.append({
                    "artifact_id": ref_item["artifact_id"],
                    "sha256": ref_item["sha256"],
                    "frozen_path": fp,
                    "span": ref_item["span"],
                    "provenance": ref_item["provenance"],
                    "license_status": "claimed",
                    "runnable": (not is_mutable_work) and sha_grounded,
                })
                seen_asset_keys.add(key)

    assets_manifest = {
        "schema": "gen2-reusable-assets-manifest-v1",
        "run_id": resolved_run_id,
        "competition": competition,
        "assets": manifest_assets,
    }

    # Atomically write published files into OUT/.
    outputs_to_write: dict[str, bytes] = {
        "T0_PROMOTION.json": (json.dumps(t0_promotion, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8"),
        "CERTS.jsonl": certs_jsonl.encode("utf-8"),
        "TREE_NEXT.md": tree_next_text.encode("utf-8"),
        "DEV_BRIEF_NEXT.md": dev_brief_next_text.encode("utf-8"),
        "REUSABLE_ASSETS_MANIFEST.json": (json.dumps(assets_manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8"),
    }
    outputs_meta: dict[str, dict[str, Any]] = {}
    for fname, raw_bytes in outputs_to_write.items():
        _atomic_write_text(out_dir / fname, raw_bytes.decode("utf-8"))
        outputs_meta[fname] = {"bytes": len(raw_bytes), "sha256": _sha256_bytes(raw_bytes)}

    # Also persist Host-only metadata needed for CAS rebase without re-running Pi.
    _atomic_write_json(host_staging / "REBASE_META.json", {
        "run_id": resolved_run_id,
        "competition": competition,
        "parent_tree_sha256": parent_tree_sha,
        "u_revision": u_revision,
        "host_tree_section": host_tree_section,
        "narrative_section": narrative_section,
        "merged_markers": merged_markers,
    })

    u_report = {
        "schema": "gen2-outer-u-report-v1",
        "mode": "local",
        "status": status,
        "degraded_reason": degraded_reason,
        "blocked_reason": None,
        "run_id": resolved_run_id,
        "competition": competition,
        "producer_kind": producer_kind,
        "u_revision": u_revision,
        "parent_tree_sha256": parent_tree_sha,
        "parent_certs_sha256": parent_certs_sha,
        "evidence_view_bytes": sum(evidence_sizes.values()),
        "evidence_view_files": evidence_sizes,
        "gates": gates,
        "promotion": {
            "action": t0_promotion["action"],
            "reason": t0_promotion["reason"],
            "provisional": t0_promotion["provisional"],
            "selected_candidate_id": selected_block["candidate_id"],
            "dev_score": selected_block["dev_score"],
            "dev_delta_vs_prior": selected_block["dev_delta_vs_prior"],
            "public_lb": selected_block["public_lb"],
            "artifact_sha": selected_block["artifact_sha"],
            "ruler_correlation": ruler_correlation,
        },
        "pending_actions": pending_actions,
        "divergence": divergence,
        "workspace_selection_regressed": workspace_regression,
        "unresolved_claims": unresolved_claims,
        "certs_count": {
            "prior": len(prior_certs_list),
            "added_host": added_host_certs,
            "added_pi": added_pi_certs,
            "total": len(certs_rows),
        },
        "outputs": outputs_meta,
        "model": pi_meta,
        "budget": budget_report,
        "elapsed_sec": round(time.time() - started_at, 3),
        "recorded_at_utc": _utc_now(),
    }
    _atomic_write_json(out_dir / "U_REPORT.json", u_report)
    return u_report


def apply_outer_u(out_dir: Path, next_inputs_root: Path) -> dict[str, Any]:
    """CAS-apply prepared Outer-U handoff into NEXT_INPUTS_ROOT under per-competition lock (P0-5, P1-5)."""
    out_dir = Path(out_dir).resolve()
    next_root = Path(next_inputs_root).resolve()
    report = read_object(out_dir / "U_REPORT.json", "U_REPORT.json")
    if report.get("status") not in ("ready", "degraded"):
        return {
            "ok": False,
            "error": "cannot_apply_blocked_handoff",
            "status": report.get("status"),
        }
    promotion = read_object(out_dir / "T0_PROMOTION.json", "T0_PROMOTION.json")
    tree_next_text = (out_dir / "TREE_NEXT.md").read_text(encoding="utf-8")
    certs_text = (out_dir / "CERTS.jsonl").read_text(encoding="utf-8")
    brief_text = (out_dir / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8")
    assets_text = (out_dir / "REUSABLE_ASSETS_MANIFEST.json").read_text(encoding="utf-8")
    promo_text = (out_dir / "T0_PROMOTION.json").read_text(encoding="utf-8")
    report_text = (out_dir / "U_REPORT.json").read_text(encoding="utf-8")

    next_root.mkdir(parents=True, exist_ok=True)
    lock_path = next_root / "TREE.md.gen2.lock"

    with locked(lock_path):
        head_tree_path = next_root / "TREE.md"
        head_json_path = next_root / "HEAD.json"
        expected_parent_sha = report.get("parent_tree_sha256")
        rebased = False
        preserved_late_markers = 0
        final_tree_text = tree_next_text

        # Check HEAD.json for newer-round T0 advancement (P0-5).
        t0_superseded = False
        if head_json_path.is_file():
            head_doc = read_object(head_json_path, "HEAD.json")
            if (
                head_doc.get("run_id")
                and head_doc.get("run_id") != report.get("run_id")
                and head_doc.get("t0_dev_score") is not None
                and promotion["selected"].get("dev_score") is not None
            ):
                direction = int(promotion.get("direction", 1))
                head_dev = _parse_decimal(head_doc["t0_dev_score"], field="HEAD:t0_dev_score")
                cand_dev = _parse_decimal(promotion["selected"]["dev_score"], field="promo:dev_score")
                if head_dev is not None and cand_dev is not None and direction * head_dev > direction * cand_dev:
                    t0_superseded = True

        if t0_superseded:
            return {
                "ok": False,
                "error": "head_t0_already_advanced",
                "run_id": report.get("run_id"),
            }

        if head_tree_path.is_file():
            current_bytes = _read_regular_bytes(head_tree_path)
            current_sha = _sha256_bytes(current_bytes)
            if expected_parent_sha is not None and current_sha != expected_parent_sha:
                current_text = current_bytes.decode("utf-8", errors="replace")
                parent_snapshot_path = out_dir / ".host-staging/parent_tree.md"
                if not parent_snapshot_path.is_file():
                    return {
                        "ok": False,
                        "error": "cas_conflict",
                        "expected_parent_sha": expected_parent_sha,
                        "actual_head_sha": current_sha,
                    }
                parent_text = parent_snapshot_path.read_text(encoding="utf-8", errors="replace")
                cur_markers, cur_body = _extract_gen2_result_markers(current_text)
                par_markers, par_body = _extract_gen2_result_markers(parent_text)
                if cur_body != par_body:
                    return {
                        "ok": False,
                        "error": "cas_conflict",
                        "detail": "intervening_narrative_or_rule_edit",
                        "expected_parent_sha": expected_parent_sha,
                        "actual_head_sha": current_sha,
                    }
                # Only verified gen2-result markers changed -> Host-only rebase without re-running Pi!
                par_marker_set = {m for m, _ in par_markers}
                new_markers = [(m, b) for m, b in cur_markers if m not in par_marker_set]
                next_markers, _ = _extract_gen2_result_markers(tree_next_text)
                next_marker_set = {m for m, _ in next_markers}
                to_inject = [(m, b) for m, b in new_markers if m not in next_marker_set]
                if to_inject:
                    inject_block = "\n".join(
                        f"\n{m}\n{b}" if b else f"\n{m}" for m, b in to_inject
                    ) + "\n\n"
                    if HOST_SECTION_END_MARKER in tree_next_text:
                        final_tree_text = tree_next_text.replace(
                            HOST_SECTION_END_MARKER,
                            inject_block + HOST_SECTION_END_MARKER,
                            1,
                        )
                    else:
                        final_tree_text = tree_next_text.rstrip() + "\n" + inject_block
                    preserved_late_markers = len(to_inject)
                rebased = True

        # Atomically publish into NEXT_INPUTS_ROOT.
        _atomic_write_text(head_tree_path, final_tree_text)
        _atomic_write_text(next_root / "CERTS.jsonl", certs_text)
        _atomic_write_text(next_root / "DEV_BRIEF.md", brief_text)
        _atomic_write_text(next_root / "T0_PROMOTION.json", promo_text)
        _atomic_write_text(next_root / "REUSABLE_ASSETS_MANIFEST.json", assets_text)
        _atomic_write_text(next_root / "U_REPORT.json", report_text)

        final_tree_sha = _sha256_bytes(final_tree_text.encode("utf-8"))
        head_doc_out = {
            "schema": "gen2-outer-u-head-v1",
            "competition": report.get("competition"),
            "run_id": report.get("run_id"),
            "u_revision": report.get("u_revision"),
            "status": report.get("status"),
            "tree_sha256": final_tree_sha,
            "certs_sha256": _sha256_bytes(certs_text.encode("utf-8")),
            "t0_candidate_id": promotion["selected"]["candidate_id"],
            "t0_dev_score": promotion["selected"]["dev_score"],
            "t0_artifact_sha": promotion["selected"]["artifact_sha"],
            "rebased": rebased,
            "preserved_late_markers": preserved_late_markers,
            "applied_at_utc": _utc_now(),
        }
        _atomic_write_json(head_json_path, head_doc_out)
        return {
            "ok": True,
            "action": "rebased_and_applied" if rebased else "applied",
            "rebased": rebased,
            "preserved_late_markers": preserved_late_markers,
            "tree_sha256": final_tree_sha,
            "next_inputs_root": str(next_root),
            "u_revision": report.get("u_revision"),
        }
