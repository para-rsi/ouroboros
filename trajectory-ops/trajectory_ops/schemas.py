"""Module 5a: Closed-set versioned L2 schemas (`v1`) & independent Python semantic validators (post-Codex hardened).

Hardening implemented (Must-Fix #10, #11, #12, #13):
- Must-Fix #10: `sft_sample` requires verified `child_session_ref` (same-lane L1) for closed tree links,
  temporal ordering (`trigger_ts <= child_first_ts` when present), and `prefix_contains_posterior_eval: False`.
- Must-Fix #11: `eval_pair` enforces strictly positive frozen threshold (`threshold_used > 0.0`) and real
  same-lane forked session event `prefix_ref` (`ev:l1/<lane>/.../event_<N>`).
- Must-Fix #12: Abolishes bare-float `inter_rater_kappa` unfreeze bypass; requires structured `DualRaterAudit`
  with two distinct raters, minimum sample count, and real recomputed Cohen's kappa strictly in `[-1.0, 1.0]`.
- Must-Fix #13: `condition_keys` restricted to closed-set `CONDITION_KEY_ENUM` vocabulary; `ev_ref` enforces
  strict same-lane opaque prefix (`ev:obs/<lane>/...`), blocking any cross-lane reference.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import math
import re
from typing import Any, Iterable

from .common import VALID_LANES

L2_SCHEMA_VERSION = "v1"
RULER_ALERT_SCHEMA_VERSION = "ruler-alert-v1"

MIN_DISJOINT_EVIDENCE_UNITS_FOR_RM = 30
MIN_INTER_RATER_KAPPA_FOR_RM = 0.6
MIN_DUAL_RATER_SAMPLES = 20

_EV_REF_RE = re.compile(r"^ev:[a-z0-9][a-z0-9/_.-]{1,160}$")
_L1_LANE_REF_RE = re.compile(r"^ev:l1/(live|research_dev)/[a-z0-9][a-z0-9/_.-]{1,140}$")
_FORK_PREFIX_REF_RE = re.compile(r"^ev:l1/(live|research_dev)/[a-z0-9][a-z0-9/_.-]{1,120}/event_[0-9]+$")
_OBS_LANE_REF_RE = re.compile(r"^ev:obs/(live|research_dev)/[a-z0-9][a-z0-9/_.-]{1,140}$")
_RULER_ID_RE = re.compile(r"^ruler-v\d+-[0-9a-f]{64}$")
_ALERT_ID_RE = re.compile(r"^ra-[0-9a-f]{16}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

VALID_SPLITS: frozenset[str] = frozenset({"train", "valid", "test"})
VALID_ROLES: frozenset[str] = frozenset({"system", "user", "assistant", "toolResult", "custom_message"})
EVAL_PAIR_ELIGIBILITY_STATUS_ENUM: frozenset[str] = frozenset(
    {"active", "quarantined", "stale_ruler_invalidated"}
)
RULER_STATUS_ENUM: frozenset[str] = frozenset({"active", "stale_ruler_invalidated"})
RULER_ALERT_REASON_ENUM: frozenset[str] = frozenset(
    {
        "local_vs_lb_divergence",
        "trajectory_receipt_divergence",
        "zero_score_anomaly",
        "distribution_collapse",
    }
)
RULER_ALERT_STATUS_ENUM: frozenset[str] = frozenset({"open", "proposed", "resolved", "dismissed"})

MECHANISM_TAG_ENUM: frozenset[str] = frozenset(
    {
        "validation_split_alignment",
        "delivery_contract_preflight",
        "artifact_hash_binding",
        "subagent_timeout_recovery",
        "oom_memory_guard",
        "feature_leakage_prevention",
        "ensemble_calibration",
        "metric_direction_alignment",
        "cache_invalidation",
        "eval_queue_dedup",
        "early_finish_budget_guard",
        "format_schema_validation",
        "numerical_stability_guard",
        "deterministic_seed_control",
        "execution_error_triage",
    }
)

# Must-Fix #13: Closed-set controlled vocabulary for `condition_keys` (zero arbitrary free-text keys!)
CONDITION_KEY_ENUM: frozenset[str] = frozenset(
    {
        "task_kaggle",
        "task_darvin",
        "task_rsi_research",
        "delivery_ready_verified",
        "delivery_contract_failed",
        "semantic_ruler_bound",
        "legacy_hex_field_pollution_detected",
        "trajectory_receipt_diverged_from_seal",
        "official_grade_matched_seal",
        "offline_schema_passed",
        "group_kfold_locked",
        "batch_size_halved",
        "rank_average",
        "hash_key_mismatch",
        "seed_fixed",
        "subagent_child_archived",
        "early_finish_denied",
        "public_lb_pending_calibration",
        "execution_failure_pending_test",
    }
)

EFFECT_SIGN_ENUM: frozenset[str] = frozenset({"positive", "negative", "mixed", "null"})
UNVERIFIED_HYPOTHESIS_STATUS_ENUM: frozenset[str] = frozenset({"pending_test"})


# ---------------------------------------------------------------------------
# Must-Fix #12: Structured Dual-Rater Audit & Exact Cohen's Kappa
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DualRaterAudit:
    """Auditable dual-rater reliability record replacing unverified bare float kappa."""

    rater_a_id: str
    rater_b_id: str
    sample_ids: tuple[str, ...]
    labels_a: tuple[str, ...]
    labels_b: tuple[str, ...]
    min_samples: int = MIN_DUAL_RATER_SAMPLES


def compute_cohens_kappa(audit: DualRaterAudit) -> dict[str, Any]:
    """Compute real Cohen's kappa strictly from raw dual-rater labels (bounded in [-1.0, 1.0])."""
    if not isinstance(audit, DualRaterAudit):
        return {"valid": False, "error": "audit_must_be_DualRaterAudit", "kappa": None}
    if not isinstance(audit.rater_a_id, str) or not audit.rater_a_id.strip():
        return {"valid": False, "error": "missing_rater_a_id", "kappa": None}
    if not isinstance(audit.rater_b_id, str) or not audit.rater_b_id.strip():
        return {"valid": False, "error": "missing_rater_b_id", "kappa": None}
    if audit.rater_a_id.strip() == audit.rater_b_id.strip():
        return {"valid": False, "error": "raters_must_be_distinct", "kappa": None}

    n = len(audit.sample_ids)
    if n != len(audit.labels_a) or n != len(audit.labels_b):
        return {"valid": False, "error": "mismatched_sample_and_label_lengths", "kappa": None}
    req_min = max(MIN_DUAL_RATER_SAMPLES, int(audit.min_samples))
    if n < req_min:
        return {"valid": False, "error": f"insufficient_dual_rater_samples:{n}<{req_min}", "kappa": None}
    if len(set(audit.sample_ids)) != n:
        return {"valid": False, "error": "duplicate_sample_ids_in_audit", "kappa": None}
    if any(not isinstance(x, str) or not x.strip() for x in (*audit.labels_a, *audit.labels_b)):
        return {"valid": False, "error": "empty_or_non_string_label", "kappa": None}

    agree = sum(1 for a, b in zip(audit.labels_a, audit.labels_b) if a == b)
    po = agree / n
    categories = sorted(set(audit.labels_a) | set(audit.labels_b))
    count_a = {c: sum(1 for x in audit.labels_a if x == c) for c in categories}
    count_b = {c: sum(1 for x in audit.labels_b if x == c) for c in categories}
    pe = sum((count_a[c] / n) * (count_b[c] / n) for c in categories)

    if abs(1.0 - pe) < 1e-12:
        # Degenerate zero-variance ratings cannot prove inter-rater discrimination
        return {
            "valid": False,
            "error": "degenerate_zero_variance_ratings",
            "sample_count": n,
            "agreement_rate": po,
            "disagreement_count": n - agree,
            "kappa": None,
        }

    kappa = (po - pe) / (1.0 - pe)
    kappa = max(-1.0, min(1.0, float(kappa)))
    return {
        "valid": True,
        "error": None,
        "rater_a_id": audit.rater_a_id.strip(),
        "rater_b_id": audit.rater_b_id.strip(),
        "sample_count": n,
        "agreement_rate": po,
        "expected_chance_agreement": pe,
        "disagreement_count": n - agree,
        "kappa": kappa,
    }


# ---------------------------------------------------------------------------
# Closed-Set JSON Schema Definitions (`schema_version = "v1"`, additionalProperties=False)
# ---------------------------------------------------------------------------

SFT_SAMPLE_SCHEMA_V1: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "sft_sample",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema_version",
        "asset",
        "lane",
        "sample_id",
        "chain_ref",
        "family_id",
        "split",
        "spans",
        "tree_links",
        "role_mask",
        "prefix_max_index",
        "posterior_start_index",
        "prefix_contains_posterior_eval",
        "proof",
    ],
    "properties": {
        "schema_version": {"const": L2_SCHEMA_VERSION},
        "asset": {"const": "sft_sample"},
        "lane": {"enum": sorted(VALID_LANES)},
        "sample_id": {"type": "string", "minLength": 1, "maxLength": 160},
        "chain_ref": {"type": "string", "pattern": _L1_LANE_REF_RE.pattern},
        "family_id": {"type": "string", "minLength": 1, "maxLength": 128},
        "split": {"enum": sorted(VALID_SPLITS)},
        "spans": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["session", "from_idx", "to_idx"],
                "properties": {
                    "session": {"type": "string", "pattern": _L1_LANE_REF_RE.pattern},
                    "from_idx": {"type": "integer", "minimum": 0},
                    "to_idx": {"type": "integer", "minimum": 1},
                },
            },
        },
        "tree_links": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "parent_session",
                    "child_session_ref",
                    "tool_call_id",
                    "job_id",
                    "trigger_index",
                    "child_first_index",
                    "child_closed",
                ],
                "properties": {
                    "parent_session": {"type": "string", "pattern": _L1_LANE_REF_RE.pattern},
                    "child_session_ref": {"type": "string", "pattern": _L1_LANE_REF_RE.pattern},
                    "tool_call_id": {"type": "string", "minLength": 1, "maxLength": 128},
                    "job_id": {"type": "string", "minLength": 1, "maxLength": 128},
                    "trigger_index": {"type": "integer", "minimum": 0},
                    "child_first_index": {"type": "integer", "minimum": 1},
                    "trigger_ts": {"type": "number"},
                    "child_first_ts": {"type": "number"},
                    "child_closed": {"type": "boolean"},
                },
            },
        },
        "role_mask": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["index", "role", "trainable"],
                "properties": {
                    "index": {"type": "integer", "minimum": 0},
                    "role": {"enum": sorted(VALID_ROLES)},
                    "trainable": {"type": "boolean"},
                },
            },
        },
        "prefix_max_index": {"type": "integer", "minimum": 0},
        "posterior_start_index": {"type": "integer", "minimum": 1},
        "prefix_contains_posterior_eval": {"const": False},
        "proof": {
            "type": "array",
            "minItems": 1,
            "uniqueItems": True,
            "items": {"type": "string", "pattern": _EV_REF_RE.pattern},
        },
        "ruler_status": {"enum": sorted(RULER_STATUS_ENUM)},
        "stale_ruler_invalidated": {"type": "boolean"},
    },
}

_EVAL_SIDE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "eval_id",
        "run_id",
        "artifact_sha",
        "disk_bytes_verified",
        "dev_score",
        "state",
        "delivery_passed",
        "allow_seat_pair",
    ],
    "properties": {
        "eval_id": {"type": "string", "minLength": 1, "maxLength": 128},
        "run_id": {"type": "string", "minLength": 1, "maxLength": 160},
        "artifact_sha": {"type": "string", "minLength": 16, "maxLength": 128},
        "disk_bytes_verified": {"const": True},
        "dev_score": {"type": "number"},
        "state": {"const": "scored"},
        "delivery_passed": {"const": True},
        "allow_seat_pair": {"const": True},
    },
}

EVAL_PAIR_SCHEMA_V1: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "eval_pair",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema_version",
        "asset",
        "lane",
        "kind",
        "pair_id",
        "domain_id",
        "prefix_ref",
        "t0_id",
        "ruler_id",
        "direction",
        "threshold_used",
        "score_delta",
        "chosen",
        "rejected",
        "proof",
    ],
    "properties": {
        "schema_version": {"const": L2_SCHEMA_VERSION},
        "asset": {"const": "eval_pair"},
        "lane": {"enum": sorted(VALID_LANES)},
        "kind": {"const": "eval"},
        "pair_id": {"type": "string", "minLength": 1, "maxLength": 160},
        "domain_id": {"type": "string", "minLength": 1, "maxLength": 128},
        "prefix_ref": {"type": "string", "pattern": _FORK_PREFIX_REF_RE.pattern},
        "t0_id": {"type": "string", "minLength": 1, "maxLength": 128},
        "ruler_id": {"type": "string", "pattern": _RULER_ID_RE.pattern},
        "direction": {"enum": [-1, 1]},
        "threshold_used": {"type": "number", "minimum": 0.0},
        "score_delta": {"type": "number"},
        "chosen": _EVAL_SIDE_SCHEMA,
        "rejected": _EVAL_SIDE_SCHEMA,
        "proof": {
            "type": "array",
            "minItems": 1,
            "uniqueItems": True,
            "items": {"type": "string", "pattern": _EV_REF_RE.pattern},
        },
        "eligibility_status": {"enum": sorted(EVAL_PAIR_ELIGIBILITY_STATUS_ENUM)},
        "quarantine_reason": {"type": "string", "minLength": 1, "maxLength": 240, "nullable": True},
        "ruler_status": {"enum": sorted(RULER_STATUS_ENUM)},
        "stale_ruler_invalidated": {"type": "boolean"},
    },
}

OBSERVATION_LESSON_SINGLE_SCHEMA_V1: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "observation_lesson",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema_version",
        "asset",
        "lane",
        "level",
        "lesson_id",
        "domain_id",
        "mechanism_tag",
        "condition_keys",
        "effect_sign",
        "ev_ref",
        "sanitized_single_domain_note",
    ],
    "properties": {
        "schema_version": {"const": L2_SCHEMA_VERSION},
        "asset": {"const": "observation_lesson"},
        "lane": {"enum": sorted(VALID_LANES)},
        "level": {"enum": ["observation", "validated"]},
        "lesson_id": {"type": "string", "minLength": 1, "maxLength": 128},
        "domain_id": {"type": "string", "minLength": 1, "maxLength": 128},
        "mechanism_tag": {"enum": sorted(MECHANISM_TAG_ENUM)},
        "condition_keys": {
            "type": "array",
            "minItems": 1,
            "uniqueItems": True,
            "items": {"enum": sorted(CONDITION_KEY_ENUM)},
        },
        "effect_sign": {"enum": sorted(EFFECT_SIGN_ENUM)},
        "ev_ref": {"type": "string", "pattern": _OBS_LANE_REF_RE.pattern},
        "sanitized_single_domain_note": {"type": "string", "maxLength": 300},
        "ruler_status": {"enum": sorted(RULER_STATUS_ENUM)},
        "stale_ruler_invalidated": {"type": "boolean"},
    },
}

OBSERVATION_LESSON_CROSS_VIEW_SCHEMA_V1: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "observation_lesson_cross_view",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema_version",
        "asset",
        "lane",
        "level",
        "lesson_id",
        "mechanism_tag",
        "condition_keys",
        "effect_sign",
        "ev_ref",
    ],
    "properties": {
        "schema_version": {"const": L2_SCHEMA_VERSION},
        "asset": {"const": "observation_lesson_cross_view"},
        "lane": {"enum": sorted(VALID_LANES)},
        "level": {"const": "observation"},
        "lesson_id": {"type": "string", "minLength": 1, "maxLength": 128},
        "mechanism_tag": {"enum": sorted(MECHANISM_TAG_ENUM)},
        "condition_keys": {
            "type": "array",
            "minItems": 1,
            "uniqueItems": True,
            "items": {"enum": sorted(CONDITION_KEY_ENUM)},
        },
        "effect_sign": {"enum": sorted(EFFECT_SIGN_ENUM)},
        "ev_ref": {"type": "string", "pattern": _OBS_LANE_REF_RE.pattern},
    },
}

_UNVERIFIED_HYPOTHESIS_ID_RE = re.compile(r"^uh-[0-9a-f]{12}$")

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


# ---------------------------------------------------------------------------
# Independent Python Semantic Validators
# ---------------------------------------------------------------------------


def _ref_lane(ref: str, prefix: str) -> str | None:
    if not ref.startswith(prefix):
        return None
    rest = ref[len(prefix) :]
    parts = rest.split("/", 1)
    return parts[0] if parts else None


def validate_sft_sample(sample: dict[str, Any]) -> list[str]:
    """Validate structural schema + parent-child order/timestamps, child archive closure, role mask, zero posterior leak."""
    errors = validate_against_closed_schema(sample, SFT_SAMPLE_SCHEMA_V1)
    if errors:
        return errors

    lane = sample["lane"]
    if _ref_lane(sample["chain_ref"], "ev:l1/") != lane:
        errors.append(f"cross_lane_chain_ref: {sample['chain_ref']} != lane {lane}")

    prefix_max = sample["prefix_max_index"]
    posterior_start = sample["posterior_start_index"]
    if prefix_max >= posterior_start:
        errors.append(f"posterior_leakage: prefix_max_index ({prefix_max}) >= posterior_start_index ({posterior_start})")

    for i, sp in enumerate(sample["spans"]):
        if _ref_lane(sp["session"], "ev:l1/") != lane:
            errors.append(f"spans[{i}]: cross-lane session ref")
        if sp["from_idx"] >= sp["to_idx"]:
            errors.append(f"spans[{i}]: invalid half-open interval [{sp['from_idx']}, {sp['to_idx']})")
        if sp["to_idx"] > posterior_start:
            errors.append(f"spans[{i}]: posterior leakage to_idx ({sp['to_idx']}) > posterior_start ({posterior_start})")

    for i, link in enumerate(sample["tree_links"]):
        if _ref_lane(link["parent_session"], "ev:l1/") != lane or _ref_lane(link["child_session_ref"], "ev:l1/") != lane:
            errors.append(f"tree_links[{i}]: cross-lane parent/child session ref")
        if link["trigger_index"] >= link["child_first_index"]:
            errors.append(
                f"tree_links[{i}]: child action ({link['child_first_index']}) does not follow trigger ({link['trigger_index']})"
            )
        if "trigger_ts" in link and "child_first_ts" in link:
            if float(link["trigger_ts"]) > float(link["child_first_ts"]):
                errors.append(
                    f"tree_links[{i}]: child_first_ts ({link['child_first_ts']}) precedes trigger_ts ({link['trigger_ts']})"
                )
        if not link["child_closed"]:
            errors.append(f"tree_links[{i}]: unclosed subagent toolCall/toolResult or missing archived child session")

    seen_indices: set[int] = set()
    trainable_count = 0
    for i, rm in enumerate(sample["role_mask"]):
        idx = rm["index"]
        if idx in seen_indices:
            errors.append(f"role_mask[{i}]: duplicate event index {idx}")
        seen_indices.add(idx)
        if rm["trainable"]:
            trainable_count += 1
            if rm["role"] != "assistant":
                errors.append(f"role_mask[{i}]: non-assistant role {rm['role']!r} marked trainable")
        if idx >= posterior_start:
            errors.append(f"role_mask[{i}]: posterior event index {idx} >= posterior_start {posterior_start}")
    if trainable_count == 0:
        errors.append("role_mask: zero trainable assistant turns")

    return errors


def validate_sft_dataset_splits(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify every SFT sample semantically AND enforce zero chain/family leakage across train/valid/test."""
    per_sample_errors: dict[str, list[str]] = {}
    chain_splits: dict[str, set[str]] = {}
    family_splits: dict[str, set[str]] = {}

    for idx, s in enumerate(samples):
        sid = str(s.get("sample_id") or f"sample_{idx}")
        errs = validate_sft_sample(s)
        if errs:
            per_sample_errors[sid] = errs
            continue
        chain_splits.setdefault(s["chain_ref"], set()).add(s["split"])
        family_splits.setdefault(s["family_id"], set()).add(s["split"])

    chain_leaks = {k: sorted(v) for k, v in chain_splits.items() if len(v) > 1}
    family_leaks = {k: sorted(v) for k, v in family_splits.items() if len(v) > 1}

    return {
        "ok": not per_sample_errors and not chain_leaks and not family_leaks,
        "total_samples": len(samples),
        "valid_samples": len(samples) - len(per_sample_errors),
        "per_sample_errors": per_sample_errors,
        "chain_split_leaks": chain_leaks,
        "family_split_leaks": family_leaks,
    }


def compute_stable_eval_pair_id(
    run_id: str,
    ruler_id: str,
    chosen_eval_id: str,
    rejected_eval_id: str,
) -> str:
    """Deterministic short hash pair_id based on (run_id, ruler_id, chosen_eval_id, rejected_eval_id)."""
    payload = f"{run_id}:{ruler_id}:{chosen_eval_id}:{rejected_eval_id}".encode("utf-8")
    return "pair-" + hashlib.sha256(payload).hexdigest()[:16]


def is_eval_pair_active(pair: dict[str, Any]) -> bool:
    """Return True iff pair is eligible for downstream L2/RM consumption (not quarantined or stale-invalidated)."""
    if not isinstance(pair, dict):
        return False
    if pair.get("stale_ruler_invalidated") is True or pair.get("ruler_status") == "stale_ruler_invalidated":
        return False
    status = pair.get("eligibility_status", "active")
    return status == "active"


def filter_active_eval_pairs(pairs: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter eval_pairs down to schema-valid AND active pairs (skipping quarantined / stale_ruler_invalidated)."""
    return [p for p in pairs if is_eval_pair_active(p) and not validate_eval_pair(p)]


def validate_eval_pair(pair: dict[str, Any]) -> list[str]:
    """Validate closed-set eval_pair schema + strict positive threshold, disk verification, & same-lane fork prefix."""
    errors = validate_against_closed_schema(pair, EVAL_PAIR_SCHEMA_V1)
    if errors:
        return errors

    if _ref_lane(pair["prefix_ref"], "ev:l1/") != pair["lane"]:
        errors.append("cross_lane_prefix_ref_forbidden")

    ch = pair["chosen"]
    rj = pair["rejected"]
    if ch["eval_id"] == rj["eval_id"]:
        errors.append("self_pair_forbidden: chosen.eval_id == rejected.eval_id")
    if ch["artifact_sha"] == rj["artifact_sha"]:
        errors.append("identical_artifact_forbidden: chosen.artifact_sha == rejected.artifact_sha")

    threshold = float(pair["threshold_used"])
    if threshold <= 0.0:
        errors.append(f"non_positive_frozen_threshold_rejected: threshold_used={threshold}")

    direction = int(pair["direction"])
    gain = (float(ch["dev_score"]) - float(rj["dev_score"])) * direction
    if gain + 1e-12 < threshold:
        errors.append(f"below_frozen_threshold: gain={gain:.8f} < threshold={threshold:.8f}")
    if abs(float(pair["score_delta"]) - gain) > 1e-6:
        errors.append(f"score_delta_mismatch: recorded={pair['score_delta']} != recomputed={gain}")

    return errors


def _edmonds_blossom_max_matching(num_vertices: int, edges: list[tuple[int, int]]) -> int:
    """Exact maximum cardinality matching on a general undirected graph (Edmonds Blossom algorithm)."""
    if num_vertices <= 1 or not edges:
        return 0
    adj: list[list[int]] = [[] for _ in range(num_vertices)]
    for u, v in edges:
        if u != v:
            adj[u].append(v)
            adj[v].append(u)

    match = [-1] * num_vertices
    p = [-1] * num_vertices
    base = list(range(num_vertices))
    used = [False] * num_vertices
    blossom = [False] * num_vertices

    def lca(a: int, b: int) -> int:
        seen = [False] * num_vertices
        while True:
            a = base[a]
            seen[a] = True
            if match[a] == -1:
                break
            a = p[match[a]]
        while True:
            b = base[b]
            if seen[b]:
                return b
            b = p[match[b]]

    def mark_path(v: int, b: int, children: int) -> None:
        while base[v] != b:
            blossom[base[v]] = blossom[base[match[v]]] = True
            p[v] = children
            children = match[v]
            v = p[match[v]]

    def find_path(root: int) -> int:
        for i in range(num_vertices):
            used[i] = False
            p[i] = -1
            base[i] = i
        used[root] = True
        q: deque[int] = deque([root])
        while q:
            v = q.popleft()
            for to in adj[v]:
                if base[v] == base[to] or match[v] == to:
                    continue
                if to == root or (match[to] != -1 and p[match[to]] != -1):
                    curbase = lca(v, to)
                    for i in range(num_vertices):
                        blossom[i] = False
                    mark_path(v, curbase, to)
                    mark_path(to, curbase, v)
                    for i in range(num_vertices):
                        if blossom[base[i]]:
                            base[i] = curbase
                            if not used[i]:
                                used[i] = True
                                q.append(i)
                elif p[to] == -1:
                    p[to] = v
                    if match[to] == -1:
                        return to
                    nxt = match[to]
                    used[nxt] = True
                    q.append(nxt)
        return -1

    for i in range(num_vertices):
        if match[i] == -1:
            v = find_path(i)
            while v != -1:
                pv = p[v]
                ppv = match[pv] if pv != -1 else -1
                match[v] = pv
                match[pv] = v
                v = ppv

    return sum(1 for m in match if m != -1) // 2


def compute_max_disjoint_evidence_units(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact maximum disjoint evidence units (no shared artifact endpoints across active valid pairs)."""
    node_to_idx: dict[str, int] = {}
    unique_edges: set[tuple[int, int]] = set()
    domains: set[str] = set()

    for pair in pairs:
        if not is_eval_pair_active(pair) or validate_eval_pair(pair):
            continue
        sha_a = str(pair["chosen"]["artifact_sha"])
        sha_b = str(pair["rejected"]["artifact_sha"])
        if sha_a not in node_to_idx:
            node_to_idx[sha_a] = len(node_to_idx)
        if sha_b not in node_to_idx:
            node_to_idx[sha_b] = len(node_to_idx)
        u, v = node_to_idx[sha_a], node_to_idx[sha_b]
        if u > v:
            u, v = v, u
        unique_edges.add((u, v))
        domains.add(str(pair["domain_id"]))

    max_units = _edmonds_blossom_max_matching(len(node_to_idx), sorted(unique_edges))
    return {
        "valid_pair_count": len(unique_edges),
        "unique_artifact_endpoints": len(node_to_idx),
        "disjoint_evidence_units": max_units,
        "domains_represented": sorted(domains),
        "domain_count": len(domains),
    }


def evaluate_rm_freeze_status(
    pairs: list[dict[str, Any]],
    *,
    dual_rater_audit: DualRaterAudit | None = None,
) -> dict[str, Any]:
    """Hardcoded RM stop-loss gate (Must-Fix #12): requires >=30 disjoint units AND verified DualRaterAudit kappa>=0.6."""
    quarantined_pairs = [p for p in pairs if isinstance(p, dict) and not is_eval_pair_active(p)]
    active_pairs = [p for p in pairs if is_eval_pair_active(p)]
    valid_pairs = [p for p in active_pairs if not validate_eval_pair(p)]
    invalid_pair_count = len(active_pairs) - len(valid_pairs)
    unit_stats = compute_max_disjoint_evidence_units(valid_pairs)
    disjoint_units = int(unit_stats["disjoint_evidence_units"])

    audit_result: dict[str, Any] | None = None
    computed_kappa: float | None = None
    kappa_ok = False
    if dual_rater_audit is not None:
        audit_result = compute_cohens_kappa(dual_rater_audit)
        if audit_result.get("valid") and isinstance(audit_result.get("kappa"), float):
            computed_kappa = float(audit_result["kappa"])
            kappa_ok = -1.0 <= computed_kappa <= 1.0 and computed_kappa >= MIN_INTER_RATER_KAPPA_FOR_RM

    rm_training_frozen = (disjoint_units < MIN_DISJOINT_EVIDENCE_UNITS_FOR_RM) or (not kappa_ok)

    freeze_reasons: list[str] = []
    if disjoint_units < MIN_DISJOINT_EVIDENCE_UNITS_FOR_RM:
        freeze_reasons.append(
            f"disjoint_evidence_units_below_threshold:{disjoint_units}<{MIN_DISJOINT_EVIDENCE_UNITS_FOR_RM}"
        )
    if dual_rater_audit is None:
        freeze_reasons.append("dual_rater_audit_missing")
    elif audit_result is not None and not audit_result.get("valid"):
        freeze_reasons.append(f"dual_rater_audit_invalid:{audit_result.get('error')}")
    elif not kappa_ok:
        freeze_reasons.append(
            f"inter_rater_kappa_below_threshold:{computed_kappa}<{MIN_INTER_RATER_KAPPA_FOR_RM}"
        )

    return {
        "schema": "stage-b-rm-freeze-status-v1",
        "total_input_pairs": len(pairs),
        "valid_eval_pairs": len(valid_pairs),
        "quarantined_or_invalidated_pairs": len(quarantined_pairs),
        "invalid_pairs_rejected": invalid_pair_count,
        "unique_artifact_endpoints": unit_stats["unique_artifact_endpoints"],
        "disjoint_evidence_units": disjoint_units,
        "min_required_disjoint_units": MIN_DISJOINT_EVIDENCE_UNITS_FOR_RM,
        "inter_rater_kappa": computed_kappa,
        "dual_rater_audit": audit_result,
        "min_required_kappa": MIN_INTER_RATER_KAPPA_FOR_RM,
        "domains_represented": unit_stats["domains_represented"],
        "domain_count": unit_stats["domain_count"],
        "rm_training_frozen": rm_training_frozen,
        "freeze_reasons": freeze_reasons,
    }


def validate_observation_lesson(
    lesson: dict[str, Any],
    *,
    stage_b_observation_only: bool = True,
) -> list[str]:
    """Validate single-domain observation_lesson schema, closed-set condition_keys, and same-lane ev_ref."""
    errors = validate_against_closed_schema(lesson, OBSERVATION_LESSON_SINGLE_SCHEMA_V1)
    if errors:
        return errors
    if _ref_lane(lesson["ev_ref"], "ev:obs/") != lesson["lane"]:
        errors.append(f"cross_lane_ev_ref_forbidden: {lesson['ev_ref']} != {lesson['lane']}")
    if stage_b_observation_only and lesson.get("level") != "observation":
        errors.append("stage_b_requires_observation_level_only: validated must remain empty in Stage B")
    return errors


def project_lesson_to_cross_problem_view(lesson: dict[str, Any]) -> dict[str, Any]:
    """Strip ALL free text & domain identifiers for cross-problem recall (P0-7)."""
    errs = validate_observation_lesson(lesson, stage_b_observation_only=True)
    if errs:
        raise ValueError(f"Invalid observation_lesson cannot be projected: {errs}")
    view = {
        "schema_version": L2_SCHEMA_VERSION,
        "asset": "observation_lesson_cross_view",
        "lane": lesson["lane"],
        "level": "observation",
        "lesson_id": lesson["lesson_id"],
        "mechanism_tag": lesson["mechanism_tag"],
        "condition_keys": list(lesson["condition_keys"]),
        "effect_sign": lesson["effect_sign"],
        "ev_ref": lesson["ev_ref"],
    }
    verrs = validate_against_closed_schema(view, OBSERVATION_LESSON_CROSS_VIEW_SCHEMA_V1)
    if verrs:
        raise ValueError(f"Projected cross-problem view failed schema check: {verrs}")
    return view


def validate_unverified_hypothesis(entry: dict[str, Any]) -> list[str]:
    """Validate closed-set Skills 2.0 `unverified_hypothesis` handoff record (strictly `status == 'pending_test'`)."""
    return validate_against_closed_schema(entry, UNVERIFIED_HYPOTHESIS_SCHEMA_V1)


def validate_ruler_alert(alert: dict[str, Any]) -> list[str]:
    """Validate closed-set `ruler-alert-v1` contract for Step 2 E-Agent consumption."""
    return validate_against_closed_schema(alert, RULER_ALERT_SCHEMA_V1)
