"""Closed-set versioned schemas & independent Python validators."""
from __future__ import annotations
import math, re
from typing import Any

RULER_ALERT_SCHEMA_VERSION = "ruler-alert-v1"
RULER_ALERT_REASON_ENUM = frozenset({"local_vs_lb_divergence", "trajectory_receipt_divergence", "zero_score_anomaly", "distribution_collapse", "unverified_receipt_blocked"})
RULER_ALERT_STATUS_ENUM = frozenset({"open", "proposed", "resolved", "dismissed"})
UNVERIFIED_HYPOTHESIS_STATUS_ENUM = frozenset({"pending_test"})
_S = lambda lo=1, hi=240, pat=None, null=False: {"type": "string", **({"pattern": pat} if pat else {"minLength": lo, "maxLength": hi}), **({"nullable": True} if null else {})}
_O = lambda props: {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}

UNVERIFIED_HYPOTHESIS_SCHEMA_V1 = _O({
    "hypothesis_id": _S(pat=r"^uh-[0-9a-f]{12}$"), "hypothesis": _S(1, 300),
    "status": {"enum": sorted(UNVERIFIED_HYPOTHESIS_STATUS_ENUM)}, "applicable_conditions": _S(1, 240),
    "unverified_reason": _S(1, 240), "evidence_ref": _S(pat=r"^ev:[a-z0-9][a-z0-9/_.-]{1,160}$"),
    "provenance_run_id": _S(1, 128), "carried_forward": {"type": "boolean"},
})
RULER_ALERT_SCHEMA_V1 = _O({
    "schema_version": {"const": RULER_ALERT_SCHEMA_VERSION}, "alert_id": _S(pat=r"^ra-[0-9a-f]{16}$"),
    "created_at": _S(10, 64), "lane": _S(1, 64), "task": _S(1, 160), "run_id": _S(1, 160),
    "ruler_id": _S(1, 160), "ruler_sha256": _S(pat=r"^[0-9a-f]{64}$", null=True),
    "reason": {"enum": sorted(RULER_ALERT_REASON_ENUM)}, "status": {"enum": sorted(RULER_ALERT_STATUS_ENUM)},
    "summary": _S(1, 400),
    "evidence": _O({
        "t0_promotion_path": _S(1, 1024, null=True), "eval_receipts_paths": {"type": "array", "items": _S(1, 1024)},
        "external_lb_anchors": {"type": "array", "items": _O({"eval_id": _S(1, 128), "dev_score": {"type": "number"}, "external_score": {"type": "number"}})},
        "candidate_artifacts_root": _S(1, 1024, null=True),
    }),
})

def validate_against_closed_schema(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    if value is None and schema.get("nullable") is True:
        return []
    if "const" in schema and (type(value) is not type(schema["const"]) or value != schema["const"]):
        return [f"{path}: const mismatch"]
    if "enum" in schema and not any(type(value) is type(o) and value == o for o in schema["enum"]):
        return [f"{path}: enum mismatch"]
    et, errs = schema.get("type"), []
    if et == "object":
        if not isinstance(value, dict):
            return [f"{path}: expected object"]
        props = schema.get("properties") or {}
        errs += [f"{path}: missing {k!r}" for k in (schema.get("required") or ()) if k not in value]
        if schema.get("additionalProperties") is False and (unk := sorted(set(value) - set(props))):
            errs.append(f"{path}: unknown {unk}")
        for k, v in value.items():
            if k in props:
                errs.extend(validate_against_closed_schema(v, props[k], f"{path}.{k}"))
    elif et == "array":
        if not isinstance(value, list):
            return [f"{path}: expected array"]
        if isinstance(it := schema.get("items"), dict):
            for i, el in enumerate(value):
                errs.extend(validate_against_closed_schema(el, it, f"{path}[{i}]"))
    elif et == "string":
        if not isinstance(value, str):
            return [f"{path}: expected string"]
        if ("minLength" in schema and len(value) < schema["minLength"]) or ("maxLength" in schema and len(value) > schema["maxLength"]) or ("pattern" in schema and not re.fullmatch(schema["pattern"], value)):
            errs.append(f"{path}: invalid string")
    elif et in ("integer", "number") and (isinstance(value, bool) or not (isinstance(value, int) if et == "integer" else (isinstance(value, (int, float)) and math.isfinite(value)))):
        return [f"{path}: expected {et}"]
    elif et == "boolean" and not isinstance(value, bool):
        return [f"{path}: expected boolean"]
    return errs

def validate_unverified_hypothesis(entry: dict[str, Any]) -> list[str]:
    return validate_against_closed_schema(entry, UNVERIFIED_HYPOTHESIS_SCHEMA_V1)
def validate_ruler_alert(alert: dict[str, Any]) -> list[str]:
    return validate_against_closed_schema(alert, RULER_ALERT_SCHEMA_V1)
