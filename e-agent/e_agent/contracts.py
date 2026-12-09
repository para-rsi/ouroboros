"""Strict JSON contracts for E Agent: alerts, sealed predictions, vNext/bootstrap proposals, smoke, lock drafts, and reveal verification."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterable

RULER_ALERT_SCHEMA = "ruler-alert-v1"
PREDICTION_SCHEMA = "e-prediction-v1"
VNEXT_PROPOSAL_SCHEMA = "e-vnext-proposal-v1"
REVEAL_VERIFICATION_SCHEMA = "e-reveal-verification-v1"
BOOTSTRAP_PROPOSAL_SCHEMA = "e-bootstrap-proposal-v1"
SMOKE_VERIFICATION_SCHEMA = "e-smoke-verification-v1"
VALIDATION_LOCK_DRAFT_SCHEMA = "e-validation-lock-draft-v1"
VALIDATION_LOCK_DRAFT_STATUS = "draft_pending_human_signoff"

HOST_RESERVED_FILENAMES: frozenset[str] = frozenset(
    {
        "E_RUN_RECEIPT.json",
        "LOCK_SNAPSHOT_PRE.json",
        "LOCK_SNAPSHOT_POST.json",
        "E_PROMPT.md",
        "agent_stdout.log",
        "agent_stderr.log",
        "agent_last_message.txt",
        "BOOTSTRAP_PROPOSAL.json",
        "VNEXT_PROPOSAL.json",
    }
)

RULER_ALERT_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "alert_id",
        "created_at",
        "lane",
        "task",
        "run_id",
        "ruler_id",
        "ruler_sha256",
        "reason",
        "status",
        "summary",
        "evidence",
    }
)
RULER_ALERT_EVIDENCE_KEYS: frozenset[str] = frozenset(
    {
        "t0_promotion_path",
        "eval_receipts_paths",
        "external_lb_anchors",
        "candidate_artifacts_root",
    }
)

VALID_ALERT_REASONS: frozenset[str] = frozenset(
    {
        "local_vs_lb_divergence",
        "trajectory_receipt_divergence",
        "zero_score_anomaly",
        "distribution_collapse",
    }
)
VALID_ALERT_STATUSES: frozenset[str] = frozenset({"open", "proposed", "resolved", "dismissed"})
VALID_DIRECTIONS: frozenset[str] = frozenset({"maximize", "minimize"})
VALID_VERDICTS: frozenset[str] = frozenset(
    {
        "pass_for_human_signoff",
        "blocked_overfit_risk_requires_human_override",
        "fail_mismatch",
        "inconclusive",
    }
)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ContractError(ValueError):
    """Raised when an E Agent input or output artifact violates its JSON contract."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _reject_json_constant(token: str) -> Any:
    raise ContractError(f"Non-standard JSON constant rejected: {token!r}")


def strict_load_json(path: Path) -> Any:
    try:
        raw = Path(path).read_text(encoding="utf-8")
        return json.loads(raw, parse_constant=_reject_json_constant)
    except ContractError:
        raise
    except Exception as exc:
        raise ContractError(f"Failed to read valid JSON from {path}: {exc}") from exc


def atomic_write_json(path: Path, data: Any, *, exclusive: bool = False) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if exclusive and (target.exists() or target.is_symlink()):
        raise FileExistsError(f"Refusing to overwrite existing write-once artifact: {target}")
    rendered = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(rendered)
            fh.flush()
            os.fsync(fh.fileno())
        if exclusive:
            os.link(tmp_name, target)
            os.unlink(tmp_name)
        else:
            os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _require_str(doc: dict[str, Any], key: str, *, allow_empty: bool = False) -> str:
    val = doc.get(key)
    if not isinstance(val, str):
        raise ContractError(f"Field {key!r} must be a string")
    if not allow_empty and not val.strip():
        raise ContractError(f"Field {key!r} must be a non-empty string")
    return val


def _require_bool(doc: dict[str, Any], key: str) -> bool:
    val = doc.get(key)
    if not isinstance(val, bool):
        raise ContractError(f"Field {key!r} must be a boolean")
    return val


def _require_int(doc: dict[str, Any], key: str, *, min_value: int | None = None) -> int:
    val = doc.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        raise ContractError(f"Field {key!r} must be an integer")
    if min_value is not None and val < min_value:
        raise ContractError(f"Field {key!r} must be >= {min_value}, got {val}")
    return val


def _require_finite_number(doc: dict[str, Any], key: str) -> float:
    val = doc.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ContractError(f"Field {key!r} must be a finite number")
    fval = float(val)
    if not math.isfinite(fval):
        raise ContractError(f"Field {key!r} must be finite, got {val!r}")
    return fval


def validate_iso8601(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"Field {field_name!r} must be an ISO-8601 timestamp string")
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ContractError(f"Field {field_name!r} is not valid ISO-8601: {value!r}") from exc
    return value


def validate_safe_id(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or ".." in value or not _SAFE_ID_RE.fullmatch(value):
        raise ContractError(f"Field {field_name!r} must be a safe identifier: {value!r}")
    return value


def validate_sha256_hex(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ContractError(f"Field {field_name!r} must be a 64-char lowercase hex SHA256: {value!r}")
    return value


def validate_ruler_alert(doc: Any) -> dict[str, Any]:
    """Validate a closed-set `ruler-alert-v1` JSON document matching trajectory-ops RULER_ALERT_SCHEMA_V1."""
    if not isinstance(doc, dict):
        raise ContractError("Alert must be a JSON object")
    unknown_keys = sorted(set(doc.keys()) - RULER_ALERT_KEYS)
    if unknown_keys:
        raise ContractError(f"Alert contains forbidden unknown keys: {unknown_keys}")
    missing_keys = sorted(RULER_ALERT_KEYS - set(doc.keys()))
    if missing_keys:
        raise ContractError(f"Alert missing required keys: {missing_keys}")

    if doc.get("schema_version") != RULER_ALERT_SCHEMA:
        raise ContractError(f"Unsupported alert schema_version: {doc.get('schema_version')!r}")
    validate_safe_id(doc.get("alert_id"), "alert_id")
    validate_iso8601(doc.get("created_at"), "created_at")
    _require_str(doc, "lane")
    validate_safe_id(doc.get("task"), "task")
    _require_str(doc, "run_id")
    _require_str(doc, "ruler_id")

    ruler_sha = doc.get("ruler_sha256")
    if ruler_sha is not None:
        validate_sha256_hex(ruler_sha, "ruler_sha256")

    reason = _require_str(doc, "reason")
    if reason not in VALID_ALERT_REASONS:
        raise ContractError(f"Unsupported alert reason: {reason!r}")
    status = _require_str(doc, "status")
    if status not in VALID_ALERT_STATUSES:
        raise ContractError(f"Unsupported alert status: {status!r}")
    _require_str(doc, "summary")

    evidence = doc.get("evidence")
    if not isinstance(evidence, dict):
        raise ContractError("Field 'evidence' must be a JSON object")
    unknown_ev = sorted(set(evidence.keys()) - RULER_ALERT_EVIDENCE_KEYS)
    if unknown_ev:
        raise ContractError(f"Alert evidence contains forbidden unknown keys: {unknown_ev}")
    missing_ev = sorted(RULER_ALERT_EVIDENCE_KEYS - set(evidence.keys()))
    if missing_ev:
        raise ContractError(f"Alert evidence missing required keys: {missing_ev}")

    for nullable_path_key in ("t0_promotion_path", "candidate_artifacts_root"):
        val = evidence.get(nullable_path_key)
        if val is not None and (not isinstance(val, str) or not val.strip()):
            raise ContractError(f"evidence.{nullable_path_key} must be null or a non-empty string")

    receipts = evidence.get("eval_receipts_paths")
    if not isinstance(receipts, list) or not all(isinstance(p, str) and p.strip() for p in receipts):
        raise ContractError("evidence.eval_receipts_paths must be a list of non-empty strings")

    anchors = evidence.get("external_lb_anchors")
    if not isinstance(anchors, list):
        raise ContractError("evidence.external_lb_anchors must be a list of objects")
    for idx, anchor in enumerate(anchors):
        if not isinstance(anchor, dict):
            raise ContractError(f"evidence.external_lb_anchors[{idx}] must be an object")
        _require_str(anchor, "eval_id")
        _require_finite_number(anchor, "dev_score")
        _require_finite_number(anchor, "external_score")
    return doc


def _validate_predicted_ranks(preds: list[dict[str, Any]], *, direction: str) -> None:
    if direction not in VALID_DIRECTIONS:
        raise ContractError(f"Unsupported direction: {direction!r}")
    ranks = [row["predicted_rank"] for row in preds]
    unique_ranks = sorted(set(ranks))
    expected_contiguous = list(range(1, len(unique_ranks) + 1))
    if unique_ranks != expected_contiguous:
        raise ContractError(
            f"predicted_rank values must form contiguous positive ranks starting at 1 "
            f"(expected unique set {expected_contiguous}, got {unique_ranks})"
        )

    sign_mult = 1.0 if direction == "maximize" else -1.0
    eps = 1e-12
    for i in range(len(preds)):
        for j in range(i + 1, len(preds)):
            ri = preds[i]["predicted_rank"]
            rj = preds[j]["predicted_rank"]
            si = float(preds[i]["ruler_score"]) * sign_mult
            sj = float(preds[j]["ruler_score"]) * sign_mult
            if ri < rj and si < sj - eps:
                raise ContractError(
                    f"predicted_rank contradicts ruler_score under direction={direction!r}: "
                    f"{preds[i]['eval_id']}(rank={ri}, score={preds[i]['ruler_score']}) vs "
                    f"{preds[j]['eval_id']}(rank={rj}, score={preds[j]['ruler_score']})"
                )
            if rj < ri and sj < si - eps:
                raise ContractError(
                    f"predicted_rank contradicts ruler_score under direction={direction!r}: "
                    f"{preds[j]['eval_id']}(rank={rj}, score={preds[j]['ruler_score']}) vs "
                    f"{preds[i]['eval_id']}(rank={ri}, score={preds[i]['ruler_score']})"
                )
            if si > sj + eps and ri > rj:
                raise ContractError(
                    f"ruler_score contradicts predicted_rank under direction={direction!r}: "
                    f"{preds[i]['eval_id']} vs {preds[j]['eval_id']}"
                )
            if sj > si + eps and rj > ri:
                raise ContractError(
                    f"ruler_score contradicts predicted_rank under direction={direction!r}: "
                    f"{preds[j]['eval_id']} vs {preds[i]['eval_id']}"
                )


def compute_prediction_sha256(doc: dict[str, Any]) -> str:
    """Compute canonical SHA256 over all fields of `PRE_REVEAL_PREDICTION.json` except `prediction_sha256`."""
    payload = {k: v for k, v in doc.items() if k != "prediction_sha256"}
    return sha256_bytes(canonical_json_bytes(payload))


def build_sealed_prediction(
    *,
    prediction_id: str,
    task: str,
    lane: str,
    from_ruler_id: str,
    candidate_ruler_id: str,
    external_anchor_count_n: int,
    candidate_rulers_tried_m: int,
    predictions: list[dict[str, Any]],
    known_design_eval_ids: Iterable[str] = (),
    direction: str = "maximize",
    overfit_risk_reason: str | None = None,
    sealed_at: str | None = None,
) -> dict[str, Any]:
    if direction not in VALID_DIRECTIONS:
        raise ContractError(f"Unsupported direction: {direction!r}")
    dedup_seen = sorted({str(x).strip() for x in known_design_eval_ids if str(x).strip()})
    if len(dedup_seen) != external_anchor_count_n:
        raise ContractError(
            f"external_anchor_count_n ({external_anchor_count_n}) MUST equal deduplicated "
            f"known_design_eval_ids count ({len(dedup_seen)})."
        )

    # Mechanically computed; never trusts caller-supplied boolean.
    computed_overfit = external_anchor_count_n < 15 and candidate_rulers_tried_m > 3
    computed_reason = (
        overfit_risk_reason
        or (
            f"Second-order overfit risk: external_anchor_count_n={external_anchor_count_n} < 15 "
            f"with candidate_rulers_tried_m={candidate_rulers_tried_m} > 3."
            if computed_overfit
            else None
        )
    )

    doc: dict[str, Any] = {
        "schema_version": PREDICTION_SCHEMA,
        "prediction_id": prediction_id,
        "task": task,
        "lane": lane,
        "from_ruler_id": from_ruler_id,
        "candidate_ruler_id": candidate_ruler_id,
        "direction": direction,
        "external_anchor_count_n": external_anchor_count_n,
        "candidate_rulers_tried_m": candidate_rulers_tried_m,
        "known_design_eval_ids": dedup_seen,
        "overfit_risk_flag": computed_overfit,
        "predictions": predictions,
        "sealed_at": sealed_at or utc_now_iso(),
    }
    if computed_reason:
        doc["overfit_risk_reason"] = computed_reason
    doc["prediction_sha256"] = compute_prediction_sha256(doc)
    return validate_prediction(doc, verify_hash=True)


def validate_prediction(doc: Any, *, verify_hash: bool = True) -> dict[str, Any]:
    """Validate an `e-prediction-v1` document, rank consistency, anchor count, overfit flag, and SHA256."""
    if not isinstance(doc, dict):
        raise ContractError("Prediction must be a JSON object")
    if doc.get("schema_version") != PREDICTION_SCHEMA:
        raise ContractError(f"Unsupported prediction schema_version: {doc.get('schema_version')!r}")
    validate_safe_id(doc.get("prediction_id"), "prediction_id")
    validate_safe_id(doc.get("task"), "task")
    _require_str(doc, "lane")
    _require_str(doc, "from_ruler_id")
    _require_str(doc, "candidate_ruler_id")
    n_anchors = _require_int(doc, "external_anchor_count_n", min_value=0)
    m_tried = _require_int(doc, "candidate_rulers_tried_m", min_value=1)
    validate_iso8601(doc.get("sealed_at"), "sealed_at")
    expected_hash = validate_sha256_hex(doc.get("prediction_sha256"), "prediction_sha256")

    direction = doc.get("direction", "maximize")
    if direction not in VALID_DIRECTIONS:
        raise ContractError(f"Unsupported prediction direction: {direction!r}")

    known_ids_raw = doc.get("known_design_eval_ids")
    if not isinstance(known_ids_raw, list) or not all(isinstance(x, str) and x.strip() for x in known_ids_raw):
        raise ContractError("Field 'known_design_eval_ids' must be a list of non-empty strings")
    dedup_known = {x.strip() for x in known_ids_raw}
    if len(dedup_known) != len(known_ids_raw):
        raise ContractError("Field 'known_design_eval_ids' must not contain duplicates")
    if len(dedup_known) != n_anchors:
        raise ContractError(
            f"external_anchor_count_n ({n_anchors}) does not match known_design_eval_ids count ({len(dedup_known)})"
        )

    expected_overfit = n_anchors < 15 and m_tried > 3
    if "overfit_risk_flag" not in doc:
        raise ContractError("Field 'overfit_risk_flag' is required")
    declared_overfit = _require_bool(doc, "overfit_risk_flag")
    if declared_overfit != expected_overfit:
        raise ContractError(
            f"overfit_risk_flag={declared_overfit} contradicts deterministic rule "
            f"(N={n_anchors}, M={m_tried} -> expected {expected_overfit})"
        )

    preds = doc.get("predictions")
    if not isinstance(preds, list) or not preds:
        raise ContractError("Field 'predictions' must be a non-empty list")

    seen_eval_ids: set[str] = set()
    for idx, row in enumerate(preds):
        if not isinstance(row, dict):
            raise ContractError(f"predictions[{idx}] must be an object")
        eid = _require_str(row, "eval_id")
        if eid in seen_eval_ids:
            raise ContractError(f"Duplicate eval_id in predictions: {eid!r}")
        seen_eval_ids.add(eid)
        _require_finite_number(row, "ruler_score")
        _require_int(row, "predicted_rank", min_value=1)
        _require_bool(row, "predicted_collapse_pass")

    _validate_predicted_ranks(preds, direction=direction)

    overlap = seen_eval_ids.intersection(dedup_known)
    if overlap:
        raise ContractError(
            f"Prediction eval_ids overlap known_design_eval_ids (anchor leakage): {sorted(overlap)}"
        )

    if verify_hash:
        actual_hash = compute_prediction_sha256(doc)
        if not hmac.compare_digest(actual_hash, expected_hash):
            raise ContractError(
                f"PRE_REVEAL_PREDICTION.json SHA256 mismatch (possible tampering): "
                f"expected={expected_hash}, computed={actual_hash}"
            )
    return doc


def validate_vnext_proposal(
    doc: Any,
    *,
    base_dir: Path | None = None,
    verify_files: bool = True,
    confine_to_base_dir: bool = False,
    expected_run_id: str | None = None,
) -> dict[str, Any]:
    """Validate `VNEXT_PROPOSAL.json` (`e-vnext-proposal-v1`) and enforce human-signoff / non-auto-activation."""
    if not isinstance(doc, dict):
        raise ContractError("Proposal must be a JSON object")
    if doc.get("schema_version") != VNEXT_PROPOSAL_SCHEMA:
        raise ContractError(f"Unsupported proposal schema_version: {doc.get('schema_version')!r}")
    _require_str(doc, "candidate_dir")
    _require_str(doc, "prediction_file")
    prop_pred_hash = validate_sha256_hex(doc.get("prediction_sha256"), "prediction_sha256")
    _require_str(doc, "falsification_report_path")

    if expected_run_id is not None:
        bound_run_id = doc.get("e_run_id")
        if bound_run_id != expected_run_id:
            raise ContractError(
                f"VNEXT_PROPOSAL.json e_run_id mismatch (stale or unbound proposal): "
                f"expected={expected_run_id!r}, got={bound_run_id!r}"
            )

    if doc.get("requires_human_signoff") is not True:
        raise ContractError("VNEXT_PROPOSAL.json MUST set requires_human_signoff=true")
    if doc.get("auto_activate") is not False:
        raise ContractError("VNEXT_PROPOSAL.json MUST set auto_activate=false")
    if doc.get("protected_locks_untouched") is not True:
        raise ContractError("VNEXT_PROPOSAL.json MUST set protected_locks_untouched=true")

    if verify_files:
        base_resolved = base_dir.resolve() if base_dir is not None else None

        def _resolve(raw_path: str, label: str) -> Path:
            p = Path(raw_path)
            resolved = (base_resolved / p).resolve() if (not p.is_absolute() and base_resolved is not None) else p.resolve()
            if confine_to_base_dir and base_resolved is not None and not resolved.is_relative_to(base_resolved):
                raise ContractError(
                    f"Proposal {label} escapes isolated output directory: {resolved} not inside {base_resolved}"
                )
            return resolved

        cand_dir = _resolve(doc["candidate_dir"], "candidate_dir")
        if not cand_dir.is_dir():
            raise ContractError(f"Proposal candidate_dir does not exist or is not a directory: {cand_dir}")

        report_path = _resolve(doc["falsification_report_path"], "falsification_report_path")
        if not report_path.is_file():
            raise ContractError(f"Proposal falsification_report_path does not exist: {report_path}")

        pred_path = _resolve(doc["prediction_file"], "prediction_file")
        if not pred_path.is_file():
            raise ContractError(f"Proposal prediction_file does not exist: {pred_path}")
        pred_doc = validate_prediction(strict_load_json(pred_path), verify_hash=True)
        if not hmac.compare_digest(pred_doc["prediction_sha256"], prop_pred_hash):
            raise ContractError(
                f"Proposal prediction_sha256 does not match prediction_file: "
                f"proposal={prop_pred_hash}, file={pred_doc['prediction_sha256']}"
            )
    return doc


def parse_predictions_input(raw: Any) -> list[dict[str, Any]]:
    rows = raw["predictions"] if isinstance(raw, dict) and "predictions" in raw else raw
    if not isinstance(rows, list) or not rows:
        raise ContractError("Predictions input must be a non-empty list or {'predictions': [...]}")
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ContractError(f"predictions[{idx}] must be an object")
        out.append(
            {
                "eval_id": _require_str(row, "eval_id"),
                "ruler_score": _require_finite_number(row, "ruler_score"),
                "predicted_rank": _require_int(row, "predicted_rank", min_value=1),
                "predicted_collapse_pass": _require_bool(row, "predicted_collapse_pass"),
            }
        )
    return out


def parse_known_anchors_input(raw: Any) -> list[str]:
    if isinstance(raw, dict):
        for key in ("design_seen_eval_ids", "known_design_eval_ids", "eval_ids", "external_lb_anchors", "anchors"):
            if key in raw:
                raw = raw[key]
                break
    if not isinstance(raw, list):
        raise ContractError("Known anchors input must be a list of eval_ids or objects with eval_id/label")
    out: list[str] = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
        elif isinstance(item, dict):
            val = item.get("eval_id") or item.get("label")
            if isinstance(val, str) and val.strip():
                out.append(val.strip())
            else:
                raise ContractError(f"Anchor object missing eval_id/label: {item!r}")
        else:
            raise ContractError(f"Invalid anchor entry: {item!r}")
    return out


def parse_reveals_payload(
    raw: Any,
    *,
    collapse_threshold: float | None = None,
    direction: str = "maximize",
) -> list[dict[str, Any]]:
    if direction not in VALID_DIRECTIONS:
        raise ContractError(f"Invalid direction: {direction!r}")
    rows = raw["reveals"] if isinstance(raw, dict) and "reveals" in raw else raw
    if not isinstance(rows, list):
        raise ContractError("Reveals input must be a list or {'reveals': [...]}")
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ContractError(f"reveals[{idx}] must be an object")
        eid = _require_str(row, "eval_id")
        if eid in seen:
            raise ContractError(f"Duplicate eval_id in reveals: {eid!r}")
        seen.add(eid)
        score = _require_finite_number(row, "external_score")
        collapse_passed: bool | None
        if "collapse_passed" in row and row["collapse_passed"] is not None:
            collapse_passed = _require_bool(row, "collapse_passed")
        elif collapse_threshold is not None:
            collapse_passed = (score >= collapse_threshold) if direction == "maximize" else (score <= collapse_threshold)
        else:
            collapse_passed = None
        out.append({"eval_id": eid, "external_score": score, "collapse_passed": collapse_passed})
    return out


def _sign(val: float, eps: float = 1e-12) -> int:
    if val > eps:
        return 1
    if val < -eps:
        return -1
    return 0


def _dense_ranks(values: list[float], *, reverse: bool) -> list[int]:
    ordered = sorted(set(values), reverse=reverse)
    rank_map = {v: i + 1 for i, v in enumerate(ordered)}
    return [rank_map[v] for v in values]


def evaluate_reveal(
    prediction_doc: dict[str, Any],
    reveals: list[dict[str, Any]],
    *,
    extra_known_design_eval_ids: Iterable[str] = (),
    direction: str | None = None,
    expected_sha256: str | None = None,
    human_override_overfit: bool = False,
    min_kendall: float = 0.6,
    min_concordance: float = 0.75,
    min_collapse_hit_rate: float = 0.8,
) -> dict[str, Any]:
    """Verify sealed pre-reveal predictions (using sealed `predicted_rank`) against fresh external scores."""
    pred = validate_prediction(prediction_doc, verify_hash=True)
    effective_direction = direction if direction is not None else pred.get("direction", "maximize")
    if effective_direction not in VALID_DIRECTIONS:
        raise ContractError(f"Invalid direction: {effective_direction!r}")

    expected_sha_verified = False
    if expected_sha256 is not None:
        clean_expected = validate_sha256_hex(expected_sha256, "expected_sha256")
        if not hmac.compare_digest(pred["prediction_sha256"], clean_expected):
            raise ContractError(
                f"Sealed prediction SHA256 does not match --expected-sha256 "
                f"(possible post-reveal re-sealing): expected={clean_expected}, actual={pred['prediction_sha256']}"
            )
        expected_sha_verified = True

    known_set = set(pred.get("known_design_eval_ids") or [])
    known_set.update(str(x).strip() for x in extra_known_design_eval_ids if str(x).strip())

    pred_by_id = {row["eval_id"]: row for row in pred["predictions"]}
    reveal_by_id = {row["eval_id"]: row for row in reveals}

    pred_overlap = known_set.intersection(pred_by_id.keys())
    if pred_overlap:
        raise ContractError(f"Predicted eval_ids overlap known design anchors: {sorted(pred_overlap)}")
    reveal_overlap = known_set.intersection(reveal_by_id.keys())
    if reveal_overlap:
        raise ContractError(f"Reveal eval_ids overlap known design anchors: {sorted(reveal_overlap)}")

    matched_ids = [row["eval_id"] for row in pred["predictions"] if row["eval_id"] in reveal_by_id]
    missing_ids = [row["eval_id"] for row in pred["predictions"] if row["eval_id"] not in reveal_by_id]
    extra_ids = [row["eval_id"] for row in reveals if row["eval_id"] not in pred_by_id]

    # Rank correlation directly compares sealed `predicted_rank` (lower rank = better -> negate)
    # against revealed `external_score` oriented by `direction`.
    sign_mult = 1.0 if effective_direction == "maximize" else -1.0
    xs = [-float(pred_by_id[eid]["predicted_rank"]) for eid in matched_ids]
    ys = [float(reveal_by_id[eid]["external_score"]) * sign_mult for eid in matched_ids]

    n = len(matched_ids)
    concordant = 0
    discordant = 0
    tied_pred = 0
    tied_actual = 0
    tied_both = 0
    total_pairs = n * (n - 1) // 2

    for i in range(n):
        for j in range(i + 1, n):
            dx = _sign(xs[i] - xs[j])
            dy = _sign(ys[i] - ys[j])
            if dx != 0 and dy != 0:
                if dx == dy:
                    concordant += 1
                else:
                    discordant += 1
            elif dx == 0 and dy != 0:
                tied_pred += 1
            elif dx != 0 and dy == 0:
                tied_actual += 1
            else:
                tied_both += 1

    kendall_tau: float | None = None
    concordance_rate: float | None = None
    if total_pairs > 0:
        concordance_rate = round(concordant / total_pairs, 6)
        n1 = tied_pred + tied_both
        n2 = tied_actual + tied_both
        denom = math.sqrt((total_pairs - n1) * (total_pairs - n2))
        if denom > 0.0:
            kendall_tau = round((concordant - discordant) / denom, 6)

    actual_scores = [float(reveal_by_id[eid]["external_score"]) for eid in matched_ids]
    actual_ranks = _dense_ranks(actual_scores, reverse=(effective_direction == "maximize")) if matched_ids else []

    collapse_checked = 0
    collapse_hits = 0
    per_eval: list[dict[str, Any]] = []
    for idx, eid in enumerate(matched_ids):
        p_row = pred_by_id[eid]
        r_row = reveal_by_id[eid]
        actual_cp = r_row["collapse_passed"]
        cp_hit: bool | None = None
        if actual_cp is not None:
            collapse_checked += 1
            cp_hit = bool(p_row["predicted_collapse_pass"]) == bool(actual_cp)
            if cp_hit:
                collapse_hits += 1
        per_eval.append(
            {
                "eval_id": eid,
                "ruler_score": p_row["ruler_score"],
                "predicted_rank": p_row["predicted_rank"],
                "predicted_collapse_pass": p_row["predicted_collapse_pass"],
                "actual_external_score": r_row["external_score"],
                "actual_rank": actual_ranks[idx],
                "actual_collapse_passed": actual_cp,
                "collapse_hit": cp_hit,
            }
        )

    collapse_check_skipped = collapse_checked == 0
    collapse_hit_rate: float | None = (
        round(collapse_hits / collapse_checked, 6) if collapse_checked > 0 else None
    )

    # Always compute overfit_risk_flag deterministically from N and M.
    overfit_flag = pred["external_anchor_count_n"] < 15 and pred["candidate_rulers_tried_m"] > 3

    reasons: list[str] = []
    if overfit_flag:
        reasons.append(
            f"Second-order overfit risk flagged (N={pred['external_anchor_count_n']}, "
            f"M={pred['candidate_rulers_tried_m']})."
        )

    if n == 0:
        verdict = "inconclusive"
        reasons.append("No sealed eval_ids matched the supplied reveals.")
    elif collapse_hit_rate is not None and collapse_hit_rate < min_collapse_hit_rate:
        verdict = "fail_mismatch"
        reasons.append(
            f"Collapse prediction hit rate {collapse_hit_rate:.3f} < threshold {min_collapse_hit_rate:.3f}."
        )
    elif n < 2 or kendall_tau is None or concordance_rate is None:
        verdict = "inconclusive"
        reasons.append("Insufficient non-tied matched reveals (<2 or undefined Kendall tau) to verify ranking.")
    elif kendall_tau < min_kendall or concordance_rate < min_concordance:
        verdict = "fail_mismatch"
        reasons.append(
            f"Ranking alignment below threshold: kendall_tau={kendall_tau:.3f} (min {min_kendall:.3f}), "
            f"concordance_rate={concordance_rate:.3f} (min {min_concordance:.3f})."
        )
    elif missing_ids:
        verdict = "inconclusive"
        reasons.append(f"Partial reveal only ({n}/{len(pred_by_id)}); awaiting {missing_ids}.")
    elif collapse_check_skipped:
        verdict = "inconclusive"
        reasons.append(
            "Collapse check skipped (checked=0; no collapse_passed labels or --collapse-threshold supplied); "
            "refusing to report collapse verification as passed."
        )
    elif overfit_flag and not human_override_overfit:
        verdict = "blocked_overfit_risk_requires_human_override"
        reasons.append(
            "Metrics passed but overfit_risk_flag=true (N<15, M>3); pass --human-override-overfit only after "
            "explicit human review."
        )
    else:
        verdict = "pass_for_human_signoff"
        if overfit_flag and human_override_overfit:
            reasons.append("Explicit --human-override-overfit applied by reviewer.")
        reasons.append(
            f"All {n} fresh reveals verified on sealed predicted_rank: kendall_tau={kendall_tau:.3f}, "
            f"concordance_rate={concordance_rate:.3f}, collapse_hit_rate={collapse_hit_rate:.3f}."
        )

    return {
        "schema_version": REVEAL_VERIFICATION_SCHEMA,
        "verified_at": utc_now_iso(),
        "prediction_id": pred["prediction_id"],
        "prediction_sha256": pred["prediction_sha256"],
        "expected_sha256_verified": expected_sha_verified,
        "task": pred["task"],
        "lane": pred["lane"],
        "from_ruler_id": pred["from_ruler_id"],
        "candidate_ruler_id": pred["candidate_ruler_id"],
        "direction": effective_direction,
        "ranking_signal": "predicted_rank",
        "external_anchor_count_n": pred["external_anchor_count_n"],
        "candidate_rulers_tried_m": pred["candidate_rulers_tried_m"],
        "overfit_risk_flag": overfit_flag,
        "human_override_overfit": bool(human_override_overfit),
        "predicted_count": len(pred_by_id),
        "matched_count": n,
        "missing_eval_ids": missing_ids,
        "extra_reveal_eval_ids": extra_ids,
        "pairwise": {
            "total_pairs": total_pairs,
            "concordant": concordant,
            "discordant": discordant,
            "tied_pred": tied_pred,
            "tied_actual": tied_actual,
            "tied_both": tied_both,
            "concordance_rate": concordance_rate,
        },
        "kendall_tau": kendall_tau,
        "collapse": {
            "checked": collapse_checked,
            "hits": collapse_hits,
            "hit_rate": collapse_hit_rate,
            "skipped": collapse_check_skipped,
        },
        "collapse_check_skipped": collapse_check_skipped,
        "thresholds": {
            "min_kendall": min_kendall,
            "min_concordance": min_concordance,
            "min_collapse_hit_rate": min_collapse_hit_rate,
        },
        "per_eval_comparison": per_eval,
        "verdict": verdict,
        "reasons": reasons,
        "requires_human_signoff": True,
        "auto_activate": False,
    }


def scan_candidate_files(candidate_dir: Path | str) -> list[dict[str, Any]]:
    """Scan a candidate ruler directory for real files (excluding __pycache__ and .pyc); fail closed on symlinks or errors."""
    raw_dir = Path(candidate_dir).expanduser()
    if raw_dir.is_symlink():
        raise ContractError(f"Candidate directory must not be a symlink: {raw_dir}")
    cand_resolved = raw_dir.resolve()
    if not cand_resolved.is_dir():
        raise ContractError(f"Candidate directory does not exist or is not a directory: {cand_resolved}")

    def _raise_walk_error(exc: OSError) -> None:
        raise ContractError(f"Failed to traverse candidate_dir: {exc}") from exc

    def _assert_pycache_has_no_symlinks(pycache_dir: Path) -> None:
        for p_dirpath, p_dirnames, p_filenames in os.walk(
            pycache_dir, topdown=True, followlinks=False, onerror=_raise_walk_error
        ):
            p_cur = Path(p_dirpath)
            for p_dname in sorted(p_dirnames):
                p_dpath = p_cur / p_dname
                if p_dpath.is_symlink():
                    raise ContractError(f"Symlink directory is forbidden inside __pycache__: {p_dpath}")
            for p_fname in sorted(p_filenames):
                p_fpath = p_cur / p_fname
                if p_fpath.is_symlink():
                    raise ContractError(f"Symlink file is forbidden inside __pycache__: {p_fpath}")

    entries: list[dict[str, Any]] = []
    for dirpath, dirnames, filenames in os.walk(
        cand_resolved, topdown=True, followlinks=False, onerror=_raise_walk_error
    ):
        cur = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            dpath = cur / dname
            if dpath.is_symlink():
                raise ContractError(f"Symlink directory is forbidden inside candidate_dir: {dpath}")
            if dname == "__pycache__":
                _assert_pycache_has_no_symlinks(dpath)
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            fpath = cur / fname
            if fpath.is_symlink():
                raise ContractError(f"Symlink file is forbidden inside candidate_dir: {fpath}")
            if fname.endswith(".pyc"):
                continue
            if not fpath.is_file():
                raise ContractError(f"Non-regular file is forbidden inside candidate_dir: {fpath}")
            resolved_f = fpath.resolve()
            if not resolved_f.is_relative_to(cand_resolved):
                raise ContractError(f"Candidate file escapes candidate_dir: {resolved_f} not inside {cand_resolved}")
            rel_posix = fpath.relative_to(cand_resolved).as_posix()
            entries.append(
                {
                    "path": rel_posix,
                    "sha256": sha256_file(fpath),
                    "size_bytes": fpath.stat().st_size,
                }
            )

    entries.sort(key=lambda row: row["path"])
    if not entries or not any(row["size_bytes"] > 0 for row in entries):
        raise ContractError(f"Candidate directory contains no non-empty deliverable file: {cand_resolved}")
    return entries


def _validate_candidate_rel_path(raw_path: Any, label: str) -> str:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ContractError(f"{label} must be a non-empty relative path string")
    if raw_path != raw_path.strip():
        raise ContractError(f"{label} must not have leading/trailing whitespace: {raw_path!r}")
    if raw_path.startswith("/") or "\\" in raw_path:
        raise ContractError(f"{label} must be a relative POSIX path: {raw_path!r}")
    parts = raw_path.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ContractError(f"{label} contains forbidden path segment: {raw_path!r}")
    if "__pycache__" in parts or raw_path.endswith(".pyc"):
        raise ContractError(f"{label} must not include __pycache__ or .pyc artifacts: {raw_path!r}")
    return raw_path


def _normalize_lock_draft_files(raw_files: Any) -> dict[str, str]:
    """Normalize VALIDATION_LOCK_DRAFT `files` (list of {path, sha256} or dict) into {rel_path: sha256}."""
    out: dict[str, str] = {}
    if isinstance(raw_files, list):
        if not raw_files:
            raise ContractError("VALIDATION_LOCK_DRAFT.json 'files' list must not be empty")
        for idx, item in enumerate(raw_files):
            if not isinstance(item, dict):
                raise ContractError(f"VALIDATION_LOCK_DRAFT.json files[{idx}] must be an object")
            rel_path = _validate_candidate_rel_path(item.get("path"), f"files[{idx}].path")
            if rel_path in out:
                raise ContractError(f"Duplicate file path in VALIDATION_LOCK_DRAFT.json: {rel_path!r}")
            digest = validate_sha256_hex(item.get("sha256"), f"files[{idx}].sha256")
            out[rel_path] = digest
        return out

    if isinstance(raw_files, dict):
        if not raw_files:
            raise ContractError("VALIDATION_LOCK_DRAFT.json 'files' mapping must not be empty")
        for raw_key, raw_val in raw_files.items():
            rel_path = _validate_candidate_rel_path(raw_key, "files key")
            if isinstance(raw_val, str):
                digest = validate_sha256_hex(raw_val, f"files[{rel_path!r}]")
            elif isinstance(raw_val, dict):
                digest = validate_sha256_hex(raw_val.get("sha256"), f"files[{rel_path!r}].sha256")
            else:
                raise ContractError(f"files[{rel_path!r}] must be a SHA256 hex string or object with 'sha256'")
            out[rel_path] = digest
        return out

    raise ContractError("VALIDATION_LOCK_DRAFT.json 'files' must be a non-empty list or object")


def validate_smoke_verification(
    doc: Any,
    *,
    expected_run_id: str | None = None,
    expected_ruler_id: str | None = None,
) -> dict[str, Any]:
    """Validate `SMOKE_VERIFICATION.json` (`e-smoke-verification-v1`) with strict positive/negative control checks."""
    if not isinstance(doc, dict):
        raise ContractError("SMOKE_VERIFICATION.json must be a JSON object")
    if doc.get("schema_version") != SMOKE_VERIFICATION_SCHEMA:
        raise ContractError(f"Unsupported smoke verification schema_version: {doc.get('schema_version')!r}")

    run_id = _require_str(doc, "e_run_id")
    if expected_run_id is not None and run_id != expected_run_id:
        raise ContractError(
            f"SMOKE_VERIFICATION.json e_run_id mismatch: expected={expected_run_id!r}, got={run_id!r}"
        )

    ruler_id = _require_str(doc, "ruler_id")
    if expected_ruler_id is not None and ruler_id != expected_ruler_id:
        raise ContractError(
            f"SMOKE_VERIFICATION.json ruler_id mismatch: expected={expected_ruler_id!r}, got={ruler_id!r}"
        )

    if doc.get("passed") is not True:
        raise ContractError("SMOKE_VERIFICATION.json MUST set passed=true")

    cmd = doc.get("command")
    if isinstance(cmd, str):
        if not cmd.strip():
            raise ContractError("SMOKE_VERIFICATION.json 'command' must be a non-empty string or list of strings")
    elif isinstance(cmd, list):
        if not cmd or not all(isinstance(tok, str) and tok.strip() for tok in cmd):
            raise ContractError("SMOKE_VERIFICATION.json 'command' list must contain non-empty strings")
    else:
        raise ContractError("SMOKE_VERIFICATION.json 'command' must be a non-empty string or list of strings")

    exit_code = _require_int(doc, "exit_code")
    if exit_code != 0:
        raise ContractError(f"SMOKE_VERIFICATION.json exit_code MUST be 0, got {exit_code}")

    pos = doc.get("positive_control")
    if not isinstance(pos, dict):
        raise ContractError("SMOKE_VERIFICATION.json 'positive_control' must be a JSON object")
    if pos.get("passed") is not True:
        raise ContractError("SMOKE_VERIFICATION.json positive_control.passed MUST be true")
    if "score" not in pos:
        raise ContractError("SMOKE_VERIFICATION.json positive_control must include 'score' (finite number or null)")
    if pos["score"] is not None:
        _require_finite_number(pos, "score")

    neg = doc.get("negative_control")
    if not isinstance(neg, dict):
        raise ContractError("SMOKE_VERIFICATION.json 'negative_control' must be a JSON object")
    if neg.get("fail_closed_or_lower") is not True:
        raise ContractError("SMOKE_VERIFICATION.json negative_control.fail_closed_or_lower MUST be true")
    if "score" in neg and neg["score"] is not None:
        _require_finite_number(neg, "score")

    _require_bool(doc, "determinism_checked")
    _require_str(doc, "evidence_summary")
    return doc


def build_validation_lock_draft(
    *,
    e_run_id: str,
    lane: str,
    task: str,
    ruler_id: str,
    candidate_dir: Path | str,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Mechanically compute SHA256 manifest for all real files in `candidate_dir` and build a valid lock draft."""
    cand_path = Path(candidate_dir).expanduser()
    files = scan_candidate_files(cand_path)
    doc: dict[str, Any] = {
        "schema_version": VALIDATION_LOCK_DRAFT_SCHEMA,
        "e_run_id": e_run_id,
        "lane": lane,
        "task": task,
        "ruler_id": ruler_id,
        "status": VALIDATION_LOCK_DRAFT_STATUS,
        "requires_human_signoff": True,
        "auto_activate": False,
        "created_at": created_at or utc_now_iso(),
        "files": files,
    }
    return validate_validation_lock_draft(
        doc,
        candidate_dir=cand_path,
        expected_run_id=e_run_id,
        expected_lane=lane,
        expected_task=task,
        expected_ruler_id=ruler_id,
    )


def validate_validation_lock_draft(
    doc: Any,
    *,
    candidate_dir: Path | str | None = None,
    expected_run_id: str | None = None,
    expected_lane: str | None = None,
    expected_task: str | None = None,
    expected_ruler_id: str | None = None,
) -> dict[str, Any]:
    """Validate `VALIDATION_LOCK_DRAFT.json` (`e-validation-lock-draft-v1`) and verify exact on-disk SHA256 hashes."""
    if not isinstance(doc, dict):
        raise ContractError("VALIDATION_LOCK_DRAFT.json must be a JSON object")
    if doc.get("schema_version") != VALIDATION_LOCK_DRAFT_SCHEMA:
        raise ContractError(f"Unsupported validation lock draft schema_version: {doc.get('schema_version')!r}")

    run_id = _require_str(doc, "e_run_id")
    if expected_run_id is not None and run_id != expected_run_id:
        raise ContractError(
            f"VALIDATION_LOCK_DRAFT.json e_run_id mismatch: expected={expected_run_id!r}, got={run_id!r}"
        )

    lane = _require_str(doc, "lane")
    if expected_lane is not None and lane != expected_lane:
        raise ContractError(f"VALIDATION_LOCK_DRAFT.json lane mismatch: expected={expected_lane!r}, got={lane!r}")

    task = validate_safe_id(doc.get("task"), "task")
    if expected_task is not None and task != expected_task:
        raise ContractError(f"VALIDATION_LOCK_DRAFT.json task mismatch: expected={expected_task!r}, got={task!r}")

    ruler_id = _require_str(doc, "ruler_id")
    if expected_ruler_id is not None and ruler_id != expected_ruler_id:
        raise ContractError(
            f"VALIDATION_LOCK_DRAFT.json ruler_id mismatch: expected={expected_ruler_id!r}, got={ruler_id!r}"
        )

    if doc.get("status") != VALIDATION_LOCK_DRAFT_STATUS:
        raise ContractError(
            f"VALIDATION_LOCK_DRAFT.json status MUST be {VALIDATION_LOCK_DRAFT_STATUS!r}, got {doc.get('status')!r}"
        )
    if doc.get("requires_human_signoff") is not True:
        raise ContractError("VALIDATION_LOCK_DRAFT.json MUST set requires_human_signoff=true")
    if doc.get("auto_activate") is not False:
        raise ContractError("VALIDATION_LOCK_DRAFT.json MUST set auto_activate=false")

    declared_map = _normalize_lock_draft_files(doc.get("files"))

    if candidate_dir is not None:
        actual_entries = scan_candidate_files(candidate_dir)
        actual_map = {row["path"]: row["sha256"] for row in actual_entries}

        missing_in_draft = sorted(set(actual_map.keys()) - set(declared_map.keys()))
        extra_in_draft = sorted(set(declared_map.keys()) - set(actual_map.keys()))
        mismatched = [
            rel_path
            for rel_path in sorted(actual_map.keys() & declared_map.keys())
            if not hmac.compare_digest(actual_map[rel_path], declared_map[rel_path])
        ]
        if missing_in_draft or extra_in_draft or mismatched:
            parts: list[str] = []
            if missing_in_draft:
                parts.append(f"missing_in_draft={missing_in_draft}")
            if extra_in_draft:
                parts.append(f"extra_in_draft={extra_in_draft}")
            if mismatched:
                parts.append(f"sha256_mismatch={mismatched}")
            raise ContractError(
                "VALIDATION_LOCK_DRAFT.json files do not match candidate_dir on disk (" + "; ".join(parts) + ")"
            )
    return doc


def validate_bootstrap_proposal(
    doc: Any,
    *,
    base_dir: Path | None = None,
    verify_files: bool = True,
    confine_to_base_dir: bool = True,
    expected_run_id: str | None = None,
    expected_lane: str | None = None,
    expected_task: str | None = None,
    expected_ruler_id: str | None = None,
    proposal_file_path: Path | None = None,
) -> dict[str, Any]:
    """Validate `BOOTSTRAP_PROPOSAL.json` (`e-bootstrap-proposal-v1`) and all referenced cold-start deliverables."""
    if not isinstance(doc, dict):
        raise ContractError("BOOTSTRAP_PROPOSAL.json must be a JSON object")
    if doc.get("schema_version") != BOOTSTRAP_PROPOSAL_SCHEMA:
        raise ContractError(f"Unsupported bootstrap proposal schema_version: {doc.get('schema_version')!r}")

    run_id = _require_str(doc, "e_run_id")
    if expected_run_id is not None and run_id != expected_run_id:
        raise ContractError(
            f"BOOTSTRAP_PROPOSAL.json e_run_id mismatch (stale or unbound proposal): "
            f"expected={expected_run_id!r}, got={run_id!r}"
        )

    lane = _require_str(doc, "lane")
    if expected_lane is not None and lane != expected_lane:
        raise ContractError(f"BOOTSTRAP_PROPOSAL.json lane mismatch: expected={expected_lane!r}, got={lane!r}")

    task = validate_safe_id(doc.get("task"), "task")
    if expected_task is not None and task != expected_task:
        raise ContractError(f"BOOTSTRAP_PROPOSAL.json task mismatch: expected={expected_task!r}, got={task!r}")

    ruler_id = _require_str(doc, "ruler_id")
    if expected_ruler_id is not None and ruler_id != expected_ruler_id:
        raise ContractError(
            f"BOOTSTRAP_PROPOSAL.json ruler_id mismatch: expected={expected_ruler_id!r}, got={ruler_id!r}"
        )

    _require_str(doc, "candidate_dir")
    _require_str(doc, "report_path")
    _require_str(doc, "smoke_verification_path")
    _require_str(doc, "validation_lock_draft_path")

    if doc.get("requires_human_signoff") is not True:
        raise ContractError("BOOTSTRAP_PROPOSAL.json MUST set requires_human_signoff=true")
    if doc.get("auto_activate") is not False:
        raise ContractError("BOOTSTRAP_PROPOSAL.json MUST set auto_activate=false")
    if doc.get("protected_locks_untouched") is not True:
        raise ContractError("BOOTSTRAP_PROPOSAL.json MUST set protected_locks_untouched=true")

    if doc.get("summary") is not None:
        _require_str(doc, "summary")
    if doc.get("direction") is not None and doc.get("direction") not in VALID_DIRECTIONS:
        raise ContractError(f"Unsupported bootstrap proposal direction: {doc.get('direction')!r}")
    if doc.get("metric_name") is not None:
        _require_str(doc, "metric_name")
    if doc.get("external_anchor_count_n") is not None:
        _require_int(doc, "external_anchor_count_n", min_value=0)

    if verify_files:
        base_resolved = base_dir.resolve() if base_dir is not None else None

        def _resolve_confined(raw_path: str, label: str) -> tuple[Path, Path]:
            p = Path(raw_path).expanduser()
            raw_target = (base_resolved / p) if (not p.is_absolute() and base_resolved is not None) else p
            if raw_target.is_symlink():
                raise ContractError(f"Bootstrap proposal {label} must not be a symlink: {raw_target}")
            resolved = raw_target.resolve()
            if confine_to_base_dir and base_resolved is not None and not resolved.is_relative_to(base_resolved):
                raise ContractError(
                    f"Bootstrap proposal {label} escapes isolated output directory: "
                    f"{resolved} not inside {base_resolved}"
                )
            return raw_target, resolved

        raw_cand, cand_dir = _resolve_confined(doc["candidate_dir"], "candidate_dir")
        if not cand_dir.is_dir():
            raise ContractError(f"Bootstrap proposal candidate_dir does not exist or is not a directory: {cand_dir}")

        _, smoke_path = _resolve_confined(doc["smoke_verification_path"], "smoke_verification_path")
        if not smoke_path.is_file():
            raise ContractError(f"Bootstrap proposal smoke_verification_path does not exist: {smoke_path}")

        _, lock_draft_path = _resolve_confined(doc["validation_lock_draft_path"], "validation_lock_draft_path")
        if not lock_draft_path.is_file():
            raise ContractError(f"Bootstrap proposal validation_lock_draft_path does not exist: {lock_draft_path}")

        _, report_path = _resolve_confined(doc["report_path"], "report_path")
        if not report_path.is_file():
            raise ContractError(f"Bootstrap proposal report_path does not exist: {report_path}")

        host_reserved_paths: set[Path] = set()
        if proposal_file_path is not None:
            host_reserved_paths.add(Path(proposal_file_path).resolve())
        if base_resolved is not None:
            for reserved_name in HOST_RESERVED_FILENAMES:
                host_reserved_paths.add((base_resolved / reserved_name).resolve())

        for label, target_path in (
            ("smoke_verification_path", smoke_path),
            ("validation_lock_draft_path", lock_draft_path),
            ("report_path", report_path),
        ):
            if target_path in host_reserved_paths:
                raise ContractError(
                    f"Bootstrap proposal {label} must not target Host-reserved path: {target_path}"
                )

        forbidden_report_targets = {smoke_path, lock_draft_path, *host_reserved_paths}
        if base_resolved is not None:
            for json_name in (
                "SMOKE_VERIFICATION.json",
                "VALIDATION_LOCK_DRAFT.json",
                "AGENT_COST_RECEIPT.json",
            ):
                forbidden_report_targets.add((base_resolved / json_name).resolve())

        if report_path in forbidden_report_targets:
            raise ContractError(
                f"Bootstrap proposal report_path must be an independent file distinct from JSON receipts: {report_path}"
            )
        report_text = report_path.read_text(encoding="utf-8").strip()
        if not report_text:
            raise ContractError(f"Bootstrap proposal report_path is empty: {report_path}")
        try:
            parsed_report = json.loads(report_text)
        except Exception:
            parsed_report = None
        if isinstance(parsed_report, (dict, list)):
            raise ContractError(
                f"Bootstrap proposal report_path must be a human-readable report, not raw JSON: {report_path}"
            )

        if smoke_path == lock_draft_path:
            raise ContractError("smoke_verification_path and validation_lock_draft_path must be distinct files")

        validate_smoke_verification(
            strict_load_json(smoke_path),
            expected_run_id=run_id,
            expected_ruler_id=ruler_id,
        )
        validate_validation_lock_draft(
            strict_load_json(lock_draft_path),
            candidate_dir=raw_cand,
            expected_run_id=run_id,
            expected_lane=lane,
            expected_task=task,
            expected_ruler_id=ruler_id,
        )
    return doc
