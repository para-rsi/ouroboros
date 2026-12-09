"""Strict JSON contracts for E Agent: alerts, sealed predictions, vNext proposals, and reveal verification."""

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

VALID_ALERT_REASONS: frozenset[str] = frozenset(
    {
        "local_vs_lb_divergence",
        "trajectory_receipt_divergence",
        "zero_score_anomaly",
        "distribution_collapse",
    }
)
VALID_ALERT_STATUSES: frozenset[str] = frozenset({"open", "in_progress", "proposed", "failed"})
VALID_VERDICTS: frozenset[str] = frozenset({"pass_for_human_signoff", "fail_mismatch", "inconclusive"})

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


def atomic_write_json(path: Path, data: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(rendered)
            fh.flush()
            os.fsync(fh.fileno())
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
    """Validate a `ruler-alert-v1` JSON document produced by trajectory-ops."""
    if not isinstance(doc, dict):
        raise ContractError("Alert must be a JSON object")
    if doc.get("schema_version") != RULER_ALERT_SCHEMA:
        raise ContractError(f"Unsupported alert schema_version: {doc.get('schema_version')!r}")
    validate_safe_id(doc.get("alert_id"), "alert_id")
    validate_iso8601(doc.get("created_at"), "created_at")
    _require_str(doc, "lane")
    validate_safe_id(doc.get("task"), "task")
    _require_str(doc, "run_id")
    _require_str(doc, "ruler_id")
    _require_str(doc, "ruler_sha256")
    reason = _require_str(doc, "reason")
    if reason not in VALID_ALERT_REASONS:
        raise ContractError(f"Unsupported alert reason: {reason!r}")
    status = _require_str(doc, "status")
    if status not in VALID_ALERT_STATUSES:
        raise ContractError(f"Unsupported alert status: {status!r}")
    _require_str(doc, "summary", allow_empty=True)
    evidence = doc.get("evidence")
    if not isinstance(evidence, dict):
        raise ContractError("Field 'evidence' must be a JSON object")
    if "eval_receipts_paths" in evidence and evidence["eval_receipts_paths"] is not None:
        if not isinstance(evidence["eval_receipts_paths"], list) or not all(
            isinstance(p, str) for p in evidence["eval_receipts_paths"]
        ):
            raise ContractError("evidence.eval_receipts_paths must be a list of strings")
    if "external_lb_anchors" in evidence and evidence["external_lb_anchors"] is not None:
        if not isinstance(evidence["external_lb_anchors"], list) or not all(
            isinstance(a, dict) for a in evidence["external_lb_anchors"]
        ):
            raise ContractError("evidence.external_lb_anchors must be a list of objects")
    return doc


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
    overfit_risk_flag: bool = False,
    overfit_risk_reason: str | None = None,
    sealed_at: str | None = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema_version": PREDICTION_SCHEMA,
        "prediction_id": prediction_id,
        "task": task,
        "lane": lane,
        "from_ruler_id": from_ruler_id,
        "candidate_ruler_id": candidate_ruler_id,
        "external_anchor_count_n": external_anchor_count_n,
        "candidate_rulers_tried_m": candidate_rulers_tried_m,
        "known_design_eval_ids": sorted({str(x).strip() for x in known_design_eval_ids if str(x).strip()}),
        "overfit_risk_flag": bool(overfit_risk_flag),
        "predictions": predictions,
        "sealed_at": sealed_at or utc_now_iso(),
    }
    if overfit_risk_reason:
        doc["overfit_risk_reason"] = overfit_risk_reason
    doc["prediction_sha256"] = compute_prediction_sha256(doc)
    return validate_prediction(doc, verify_hash=True)


def validate_prediction(doc: Any, *, verify_hash: bool = True) -> dict[str, Any]:
    """Validate an `e-prediction-v1` document and optionally verify its canonical SHA256."""
    if not isinstance(doc, dict):
        raise ContractError("Prediction must be a JSON object")
    if doc.get("schema_version") != PREDICTION_SCHEMA:
        raise ContractError(f"Unsupported prediction schema_version: {doc.get('schema_version')!r}")
    validate_safe_id(doc.get("prediction_id"), "prediction_id")
    validate_safe_id(doc.get("task"), "task")
    _require_str(doc, "lane")
    _require_str(doc, "from_ruler_id")
    _require_str(doc, "candidate_ruler_id")
    _require_int(doc, "external_anchor_count_n", min_value=0)
    _require_int(doc, "candidate_rulers_tried_m", min_value=1)
    validate_iso8601(doc.get("sealed_at"), "sealed_at")
    expected_hash = validate_sha256_hex(doc.get("prediction_sha256"), "prediction_sha256")

    if "overfit_risk_flag" in doc:
        _require_bool(doc, "overfit_risk_flag")

    known_ids_raw = doc.get("known_design_eval_ids", [])
    if not isinstance(known_ids_raw, list) or not all(isinstance(x, str) for x in known_ids_raw):
        raise ContractError("Field 'known_design_eval_ids' must be a list of strings")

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

    overlap = seen_eval_ids.intersection(known_ids_raw)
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
        for key in ("known_design_eval_ids", "eval_ids", "external_lb_anchors", "anchors"):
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


def parse_reveals_payload(raw: Any, *, collapse_threshold: float | None = None) -> list[dict[str, Any]]:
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
            collapse_passed = score >= collapse_threshold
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
    direction: str = "maximize",
    min_kendall: float = 0.6,
    min_concordance: float = 0.75,
    min_collapse_hit_rate: float = 0.8,
) -> dict[str, Any]:
    """Verify sealed pre-reveal predictions against fresh revealed external scores."""
    if direction not in ("maximize", "minimize"):
        raise ContractError(f"Invalid direction: {direction!r}")
    pred = validate_prediction(prediction_doc, verify_hash=True)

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

    sign_mult = 1.0 if direction == "maximize" else -1.0
    xs = [float(pred_by_id[eid]["ruler_score"]) * sign_mult for eid in matched_ids]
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
    actual_ranks = _dense_ranks(actual_scores, reverse=(direction == "maximize")) if matched_ids else []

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

    collapse_hit_rate: float | None = (
        round(collapse_hits / collapse_checked, 6) if collapse_checked > 0 else None
    )

    reasons: list[str] = []
    overfit_flag = bool(pred.get("overfit_risk_flag", False)) or (
        pred["external_anchor_count_n"] < 15 and pred["candidate_rulers_tried_m"] > 3
    )
    if overfit_flag:
        reasons.append(
            f"Overfit risk flagged at seal time (N={pred['external_anchor_count_n']}, "
            f"M={pred['candidate_rulers_tried_m']}); requires heightened human review."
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
    else:
        verdict = "pass_for_human_signoff"
        reasons.append(
            f"All {n} fresh reveals verified: kendall_tau={kendall_tau:.3f}, "
            f"concordance_rate={concordance_rate:.3f}"
            + (f", collapse_hit_rate={collapse_hit_rate:.3f}." if collapse_hit_rate is not None else ".")
        )

    return {
        "schema_version": REVEAL_VERIFICATION_SCHEMA,
        "verified_at": utc_now_iso(),
        "prediction_id": pred["prediction_id"],
        "prediction_sha256": pred["prediction_sha256"],
        "task": pred["task"],
        "lane": pred["lane"],
        "from_ruler_id": pred["from_ruler_id"],
        "candidate_ruler_id": pred["candidate_ruler_id"],
        "direction": direction,
        "external_anchor_count_n": pred["external_anchor_count_n"],
        "candidate_rulers_tried_m": pred["candidate_rulers_tried_m"],
        "overfit_risk_flag": overfit_flag,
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
        },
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
