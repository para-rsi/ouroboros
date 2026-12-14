"""Closed-set versioned schemas & independent Python validators for active U-Local and ruler-alert contracts."""

from __future__ import annotations

import math
import re
from typing import Any

RULER_ALERT_SCHEMA_VERSION = "ruler-alert-v1"

_EV_REF_RE = re.compile(r"^ev:[a-z0-9][a-z0-9/_.-]{1,160}$")
_ALERT_ID_RE = re.compile(r"^ra-[0-9a-f]{16}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_UNVERIFIED_HYPOTHESIS_ID_RE = re.compile(r"^uh-[0-9a-f]{12}$")

RULER_ALERT_REASON_ENUM: frozenset[str] = frozenset(
    {
        "local_vs_lb_divergence",
        "trajectory_receipt_divergence",
        "zero_score_anomaly",
        "distribution_collapse",
    }
)
RULER_ALERT_STATUS_ENUM: frozenset[str] = frozenset({"open", "proposed", "resolved", "dismissed"})
UNVERIFIED_HYPOTHESIS_STATUS_ENUM: frozenset[str] = frozenset({"pending_test"})


# ---------------------------------------------------------------------------
# Closed-Set JSON Schema Definitions (additionalProperties=False)
# ---------------------------------------------------------------------------

UNVERIFIED_HYPOTHESIS_SCHEMA_V1: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "unverified_hypothesis",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "hypothesis_id",
        "hypothesis",
        "status",
        "applicable_conditions",
        "unverified_reason",
        "evidence_ref",
        "provenance_run_id",
        "carried_forward",
    ],
    "properties": {
        "hypothesis_id": {"type": "string", "pattern": _UNVERIFIED_HYPOTHESIS_ID_RE.pattern},
        "hypothesis": {"type": "string", "minLength": 1, "maxLength": 300},
        "status": {"enum": sorted(UNVERIFIED_HYPOTHESIS_STATUS_ENUM)},
        "applicable_conditions": {"type": "string", "minLength": 1, "maxLength": 240},
        "unverified_reason": {"type": "string", "minLength": 1, "maxLength": 240},
        "evidence_ref": {"type": "string", "pattern": _EV_REF_RE.pattern},
        "provenance_run_id": {"type": "string", "minLength": 1, "maxLength": 128},
        "carried_forward": {"type": "boolean"},
    },
}

RULER_ALERT_SCHEMA_V1: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "ruler_alert",
    "type": "object",
    "additionalProperties": False,
    "required": [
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
    ],
    "properties": {
        "schema_version": {"const": RULER_ALERT_SCHEMA_VERSION},
        "alert_id": {"type": "string", "pattern": _ALERT_ID_RE.pattern},
        "created_at": {"type": "string", "minLength": 10, "maxLength": 64},
        "lane": {"type": "string", "minLength": 1, "maxLength": 64},
        "task": {"type": "string", "minLength": 1, "maxLength": 160},
        "run_id": {"type": "string", "minLength": 1, "maxLength": 160},
        "ruler_id": {"type": "string", "minLength": 1, "maxLength": 160},
        "ruler_sha256": {"type": "string", "pattern": _SHA256_HEX_RE.pattern, "nullable": True},
        "reason": {"enum": sorted(RULER_ALERT_REASON_ENUM)},
        "status": {"enum": sorted(RULER_ALERT_STATUS_ENUM)},
        "summary": {"type": "string", "minLength": 1, "maxLength": 400},
        "evidence": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "t0_promotion_path",
                "eval_receipts_paths",
                "external_lb_anchors",
                "candidate_artifacts_root",
            ],
            "properties": {
                "t0_promotion_path": {"type": "string", "minLength": 1, "maxLength": 1024, "nullable": True},
                "eval_receipts_paths": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1, "maxLength": 1024},
                },
                "external_lb_anchors": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["eval_id", "dev_score", "external_score"],
                        "properties": {
                            "eval_id": {"type": "string", "minLength": 1, "maxLength": 128},
                            "dev_score": {"type": "number"},
                            "external_score": {"type": "number"},
                        },
                    },
                },
                "candidate_artifacts_root": {"type": "string", "minLength": 1, "maxLength": 1024, "nullable": True},
            },
        },
    },
}


# ---------------------------------------------------------------------------
# Pure-Python Closed-Set JSON Schema Validator (zero third-party dependency)
# ---------------------------------------------------------------------------


def validate_against_closed_schema(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Validate `value` strictly against a closed-set JSON schema (`additionalProperties=False`)."""
    errors: list[str] = []

    if value is None and schema.get("nullable") is True:
        return errors

    if "const" in schema:
        expected = schema["const"]
        if type(value) is not type(expected) or value != expected:
            errors.append(f"{path}: expected const {expected!r}, got {value!r}")
            return errors

    if "enum" in schema:
        if not any(type(value) is type(opt) and value == opt for opt in schema["enum"]):
            errors.append(f"{path}: value {value!r} not in enum")
            return errors

    expected_type = schema.get("type")
    if expected_type == "object":
        if not isinstance(value, dict):
            errors.append(f"{path}: expected object, got {type(value).__name__}")
            return errors
        props = schema.get("properties") or {}
        req = schema.get("required") or []
        for rk in req:
            if rk not in value:
                errors.append(f"{path}: missing required key {rk!r}")
        if schema.get("additionalProperties") is False:
            unknown = sorted(set(value.keys()) - set(props.keys()))
            if unknown:
                errors.append(f"{path}: forbidden unknown keys {unknown}")
        for k, v in value.items():
            if k in props:
                errors.extend(validate_against_closed_schema(v, props[k], f"{path}.{k}"))
    elif expected_type == "array":
        if not isinstance(value, list):
            errors.append(f"{path}: expected array, got {type(value).__name__}")
            return errors
        min_items = schema.get("minItems")
        if min_items is not None and len(value) < min_items:
            errors.append(f"{path}: array length {len(value)} < minItems {min_items}")
        if schema.get("uniqueItems"):
            seen: list[Any] = []
            for elem in value:
                if elem in seen:
                    errors.append(f"{path}: duplicate item in uniqueItems array")
                    break
                seen.append(elem)
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, elem in enumerate(value):
                errors.extend(validate_against_closed_schema(elem, item_schema, f"{path}[{idx}]"))
    elif expected_type == "string":
        if not isinstance(value, str):
            errors.append(f"{path}: expected string, got {type(value).__name__}")
            return errors
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: string length {len(value)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: string length {len(value)} > maxLength {schema['maxLength']}")
        if "pattern" in schema and not re.fullmatch(schema["pattern"], value):
            errors.append(f"{path}: string does not match pattern {schema['pattern']}")
    elif expected_type == "integer":
        if not isinstance(value, int) or isinstance(value, bool):
            errors.append(f"{path}: expected integer, got {type(value).__name__}")
            return errors
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: integer {value} < minimum {schema['minimum']}")
    elif expected_type == "number":
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            errors.append(f"{path}: expected finite number, got {value!r}")
            return errors
        if "minimum" in schema and float(value) < float(schema["minimum"]):
            errors.append(f"{path}: number {value} < minimum {schema['minimum']}")
    elif expected_type == "boolean":
        if not isinstance(value, bool):
            errors.append(f"{path}: expected boolean, got {type(value).__name__}")
            return errors

    return errors


def validate_unverified_hypothesis(entry: dict[str, Any]) -> list[str]:
    """Validate closed-set Skills 2.0 `unverified_hypothesis` handoff record (strictly `status == 'pending_test'`)."""
    return validate_against_closed_schema(entry, UNVERIFIED_HYPOTHESIS_SCHEMA_V1)


def validate_ruler_alert(alert: dict[str, Any]) -> list[str]:
    """Validate closed-set `ruler-alert-v1` contract for Step 2 E-Agent consumption."""
    return validate_against_closed_schema(alert, RULER_ALERT_SCHEMA_V1)
