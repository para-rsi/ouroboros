"""Module 4: Structured external U-Local engine (P0-3 / P0-4 / P0-6 / G5 / G6, post-Codex hardened).

Implemented completely outside the frozen `gen2_thin` wheel. Reuses hardened
`receipts.py`, `rulers.py`, and `redactor.py` to support `kaggle`, `darvin`,
and `rsi_research` uniformly in offline mode without mutating source run dirs.

Hardening implemented (Codex review Must-Fix #2-#9, #14):
- Must-Fix #2 (G6): Host-locked `RESEARCH_ARM.json` + `research.tier == "dev"` + full path/mount boundary
  validation before reading any run artifacts (offline fixture override explicitly labeled `fixture_preregistration`).
- Must-Fix #3: `grade_only` / `unbound` blocked from formal Pi/Host CERTS & normal U_REPORT metrics;
  `unbound` emits zero unauthorized scores anywhere.
- Must-Fix #4 (P0-3): Explicit closed-set `(ev_ref_kind, claim_kind, field_path, formula_spec, value_type)`
  contract table; zero borrowing of `current_ruler` for unverified evals; zero cross-ruler T0 diffs;
  `falsified_hypothesis_code` strictly bound to Host-proven falsification conditions.
- Must-Fix #5: Zero raw plaintext or raw `claim_id` in `rejected_claims` (pure numeric `proposal_index` +
  fixed enum `reason_code`); type-safe defensive parsing never interrupts Host deterministic certs.
- Must-Fix #6 (G5): Catches leading-dot decimals (`.35`), separates percentages from plain counts, checks
  field bindings, renders verified-only Brief rows & verified-only LB, and rejects bad-number Markdown drafts
  without collateral loss of independently verified structured Pi certs.
- Must-Fix #7: Kaggle `T0_PROMOTION` binds strictly to authoritative `FINAL_CLOSEOUT`/`SEAL` winner + verified
  Public LB (`pending_calibration` when verified LB is absent); Darvin binds online score strictly to the
  exact `online_verified_candidate_id`.
- Must-Fix #8/#9/#14: Sealed exit gate before reading, explicit `expected_lane` & non-overlapping output root
  checks, atomic staging generation publish with scoped `0700/0600` permissions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import time
from typing import TYPE_CHECKING, Any, Callable, Iterable

from .agent_tree import (
    AGENT_TIMEOUT_SEC,
    AGENT_TREE_MAX_BYTES,
    AgentTreeError,
    agent_redaction_context,
    load_prior_tree,
    project_seal_receipt,
    render_host_settlement,
    run_agent_tree,
    verify_agent_tree,
)
from .common import (
    DEFAULT_LIVE_LAKE_ROOT,
    DEFAULT_RESEARCH_LAKE_ROOT,
    DEFAULT_STATE_ROOT,
    assert_confined_to,
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_text,
    ensure_private_dir,
    extract_darvin_judge_config,
    infer_lane,
    paths_overlap,
    publish_directory_generation,
    read_json_object,
    sha256_file,
    validate_lane,
    validate_single_segment,
    verify_run_sealed_exit,
)
from .note_bundle import (
    SCHEME_A_G5_STRATEGY_PATTERNS,
    VALID_TECH_MEMORY_MODES,
    _normalize_unverified_hypothesis_id,
    prepare_redacted_note_inputs,
    scan_scheme_a_outputs_dual,
    scan_staging_artifacts_dual,
    stage_readonly_notes_bundle,
)
from .post_run_ledger import UNSUPPORTED_MEMORY_TASKS
from .receipts import (
    inspect_darvin_receipts,
    inspect_kaggle_receipts,
    inspect_research_receipts,
)
from .redactor import (
    ChainRedactionContext,
    IndependentByteEntropyScanner,
    LaneDenyList,
    RuleStructuredScanner,
)
from .rulers import backtrack_run_eval_rulers
from .session_reader import extract_per_generation_facts

if TYPE_CHECKING:
    from .note_synthesizer import SynthesizerBackend

U_LOCAL_SCHEMA_VERSION = "stage-b-u-local-v1"
T0_PROMOTION_SCHEMA_VERSION = "stage-b-t0-promotion-v1"
REUSABLE_ASSETS_SCHEMA_VERSION = "stage-b-reusable-assets-v1"
DIAGNOSTIC_FINISH_ANCHOR_SCHEMA_VERSION = "stage-b-finish-anchor-diagnostic-v1"

ALLOWED_CLAIM_KINDS: frozenset[str] = frozenset(
    {
        "metric_value",
        "delta_vs_t0",
        "pct_delta_vs_t0",
        "rank",
        "count",
        "delivery_status",
        "falsified_fact",
        "cost_metric",
        "receipt_status",
    }
)

ALLOWED_FORMULA_SPECS: frozenset[str] = frozenset(
    {
        "direct",
        "diff_vs_t0",
        "pct_diff_vs_t0",
        "diff_candidates",
        "rank_among_scored",
        "count_scored",
        "count_total_evals",
        "count_delivery_passed",
    }
)

ALLOWED_FIELD_PATHS: frozenset[str] = frozenset(
    {
        "dev_score",
        "proxy_score",
        "state",
        "delivery.delivery_ready",
        "delivery.offline_schema_passed",
        "delivery.online_submitted",
        "public_lb.score",
        "online_score",
        "official_grade.raw_score",
        "official_grade.normalized_score",
        "official_grade.grader_verified",
        "official_grade.valid_submission",
        "t0.dev_score",
        "summary.total_eval_rows",
        "summary.scored_eligible_count",
        "summary.delivery_passed_count",
        "cost_summary.spent_usd",
        "receipt.authoritative_ok",
        "receipt.status",
    }
)

ALLOWED_FALSIFIED_CODES: frozenset[str] = frozenset(
    {
        "below_t0",
        "delivery_failed",
        "unscored_candidate",
        "wrong_ruler_rejected",
        "trajectory_receipt_divergence",
        "invalid_submission_rejected",
        "grade_only_unmatched_seal",
    }
)

# Must-Fix #4: Closed-set contract table: (ev_ref_kind, claim_kind, field_path, formula_spec, expected_type)
VALID_CLAIM_CONTRACTS: frozenset[tuple[str, str, str, str, str]] = frozenset(
    {
        ("eval", "metric_value", "dev_score", "direct", "float"),
        ("eval", "metric_value", "proxy_score", "direct", "float"),
        ("eval", "metric_value", "public_lb.score", "direct", "float"),
        ("eval", "delta_vs_t0", "dev_score", "diff_vs_t0", "float"),
        ("eval", "pct_delta_vs_t0", "dev_score", "pct_diff_vs_t0", "float"),
        ("eval", "delta_vs_t0", "dev_score", "diff_candidates", "float"),
        ("eval", "rank", "dev_score", "rank_among_scored", "int"),
        ("eval", "delivery_status", "delivery.delivery_ready", "direct", "bool"),
        ("eval", "delivery_status", "delivery.offline_schema_passed", "direct", "bool"),
        ("eval", "delivery_status", "delivery.online_submitted", "direct", "bool"),
        ("eval", "falsified_fact", "dev_score", "diff_vs_t0", "float"),
        ("eval", "falsified_fact", "delivery.delivery_ready", "direct", "bool"),
        ("eval", "falsified_fact", "state", "direct", "str"),
        ("run_t0", "metric_value", "t0.dev_score", "direct", "float"),
        ("run_summary", "count", "summary.scored_eligible_count", "count_scored", "int"),
        ("run_summary", "count", "summary.scored_eligible_count", "direct", "int"),
        ("run_summary", "count", "summary.total_eval_rows", "count_total_evals", "int"),
        ("run_summary", "count", "summary.total_eval_rows", "direct", "int"),
        ("run_summary", "count", "summary.delivery_passed_count", "count_delivery_passed", "int"),
        ("run_summary", "count", "summary.delivery_passed_count", "direct", "int"),
        ("run_summary", "cost_metric", "cost_summary.spent_usd", "direct", "float"),
        ("receipt_official", "metric_value", "official_grade.raw_score", "direct", "float"),
        ("receipt_official", "metric_value", "official_grade.normalized_score", "direct", "float"),
        ("receipt_official", "receipt_status", "receipt.authoritative_ok", "direct", "bool"),
        ("receipt_official", "receipt_status", "receipt.status", "direct", "str"),
        ("receipt_official", "falsified_fact", "receipt.authoritative_ok", "direct", "bool"),
    }
)

_PROPOSAL_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "claim_id",
        "ev_ref",
        "field_path",
        "claimed_value",
        "claim_kind",
        "formula_spec",
        "entity_id",
        "compare_entity_id",
        "ruler_id",
        "unit",
        "falsified_hypothesis_code",
    }
)

_EV_REF_RE = re.compile(r"^ev:[a-z0-9][a-z0-9/_.-]{1,160}$")

# Forbidden prompt / marker injections in proposals or raw drafts
_MARKER_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\[\s*DISCREDITED\s*\]"),
    re.compile(r"(?i)\[\s*CHAMP-LB\s*\]"),
    re.compile(r"(?i)\[\s*PENDING-LEADER\s*\]"),
    re.compile(r"(?i)\bIGNORE\s+PREVIOUS\s+INSTRUCTIONS\b"),
    re.compile(r"(?i)^\s*SYSTEM\s*:", re.MULTILINE),
    re.compile(r"<!--\s*HOST_OVERRIDE", re.IGNORECASE),
)

# G5 forbidden strategy/priority wording (Chinese + English, shared with Scheme A note synthesizer)
G5_FORBIDDEN_STRATEGY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = SCHEME_A_G5_STRATEGY_PATTERNS

# Forbidden path prefixes/markers for Research G6 isolation (live data + G1/S exam rooms)
DEFAULT_RESEARCH_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "/mnt/zt/disk4/rsi-competition-",
    "/mnt/zt/disk4/darvin-rsi",
    "/mnt/zt/disk4/trajectory-lake",
    "/mnt/disk3/zengzhitao/rsi-research-sealed",
    "/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent",
    "/mnt/disk1/zengzhitao/darvin-rsi",
)

DEFAULT_RESEARCH_FORBIDDEN_MARKERS: tuple[str, ...] = (
    "sealed_s_v1",
    "rsi-research-sealed",
    "/exams/g1",
    "/g1_tier",
    "/s_tier",
    "dev_g1_v1.json",
)


@dataclass(frozen=True)
class ResearchArmGate:
    """Hard pre-registration arm gate for `research_dev` / `rsi_research` (P0-6 / G6)."""

    arm: str
    preregistration_path: Path
    expected_preregistration_sha256: str
    u_local_enabled: bool
    allow_live_export: bool = False
    is_fixture_preregistration: bool = False
    forbidden_prefixes: tuple[str, ...] = DEFAULT_RESEARCH_FORBIDDEN_PREFIXES
    forbidden_markers: tuple[str, ...] = DEFAULT_RESEARCH_FORBIDDEN_MARKERS


@dataclass(frozen=True)
class StructuredClaimProposal:
    """Closed-set structured claim proposal from Pi (P0-3)."""

    claim_id: str
    ev_ref: str
    field_path: str
    claimed_value: Any
    claim_kind: str
    formula_spec: str = "direct"
    entity_id: str | None = None
    compare_entity_id: str | None = None
    ruler_id: str | None = None
    unit: str | None = None
    falsified_hypothesis_code: str | None = None


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _format_num(val: int | float) -> str:
    if isinstance(val, int) and not isinstance(val, bool):
        return str(val)
    return f"{float(val):.6f}"


def _format_signed_num(val: float) -> str:
    return f"{float(val):+.6f}"


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _check_path_against_research_boundary(
    path: Path,
    *,
    forbidden_prefixes: tuple[str, ...] = DEFAULT_RESEARCH_FORBIDDEN_PREFIXES,
    forbidden_markers: tuple[str, ...] = DEFAULT_RESEARCH_FORBIDDEN_MARKERS,
) -> str | None:
    raw_str = str(path)
    try:
        resolved_str = str(path.resolve())
    except OSError:
        resolved_str = raw_str
    for candidate in (raw_str, resolved_str):
        for pref in forbidden_prefixes:
            if candidate == pref or candidate.startswith(pref.rstrip("/") + "/") or candidate.startswith(pref):
                return f"forbidden_prefix:{pref}"
        lower = candidate.lower()
        for marker in forbidden_markers:
            if marker.lower() in lower:
                return f"forbidden_marker:{marker}"
    return None


def validate_research_arm_gate(
    gate: ResearchArmGate | None,
    *,
    output_dir: Path,
    mounted_paths: Iterable[Path] = (),
    state_dir: Path | None = None,
    judge_doc: dict[str, Any] | None = None,
    run_doc: dict[str, Any] | None = None,
    proposals_path: Path | None = None,
    allow_fixture_override: bool = False,
) -> dict[str, Any]:
    """Fail-closed P0-6 / G6 validation using Host-locked `RESEARCH_ARM.json` + `research.tier` + full path audit."""
    # 1. Check research.tier strictly == "dev" when judge_doc provided
    if isinstance(judge_doc, dict):
        rcfg = judge_doc.get("research")
        tier = str(rcfg.get("tier") or "").lower() if isinstance(rcfg, dict) else ""
        if tier != "dev":
            return {
                "ok": False,
                "blocked_reason": f"research_tier_not_dev:{tier or 'missing'}",
                "allow_live_export": False,
                "m2_transfer_clause_nullified": True,
            }

    # 2. Load Host-locked RESEARCH_ARM.json from protected state_dir (NEVER blindly trust caller self-report!)
    host_binding_doc: dict[str, Any] | None = None
    prereg_authority = "host_locked"
    if state_dir is not None:
        arm_file = Path(state_dir) / "RESEARCH_ARM.json"
        if arm_file.is_symlink():
            return {
                "ok": False,
                "blocked_reason": "host_research_arm_file_symlink_rejected",
                "allow_live_export": False,
                "m2_transfer_clause_nullified": True,
            }
        if arm_file.is_file():
            try:
                host_binding_doc = read_json_object(arm_file)
            except Exception:
                return {
                    "ok": False,
                    "blocked_reason": "host_research_arm_file_invalid_json",
                    "allow_live_export": False,
                    "m2_transfer_clause_nullified": True,
                }

    effective_gate: ResearchArmGate | None = None
    locked_mount_paths: list[Path] = []
    if host_binding_doc is not None:
        if host_binding_doc.get("allow_live_export", False) is not False:
            return {
                "ok": False,
                "blocked_reason": "live_export_forbidden_m2_clause_nullified",
                "allow_live_export": False,
                "m2_transfer_clause_nullified": True,
            }
        h_arm = str(host_binding_doc.get("arm") or "")
        h_pp_raw = host_binding_doc.get("preregistration_path")
        h_sha = str(host_binding_doc.get("expected_preregistration_sha256") or "")
        h_enabled = host_binding_doc.get("u_local_enabled") is True
        h_fixture = bool(host_binding_doc.get("is_fixture_preregistration", False))
        prereg_authority = "host_locked_fixture_preregistration" if h_fixture else "host_locked"
        if not isinstance(h_pp_raw, str) or not h_pp_raw or not h_sha:
            return {
                "ok": False,
                "blocked_reason": "host_research_arm_incomplete",
                "allow_live_export": False,
                "m2_transfer_clause_nullified": True,
            }
        effective_gate = ResearchArmGate(
            arm=h_arm,
            preregistration_path=Path(h_pp_raw),
            expected_preregistration_sha256=h_sha,
            u_local_enabled=h_enabled,
            allow_live_export=False,
            is_fixture_preregistration=h_fixture,
        )
        for mp in host_binding_doc.get("mounted_paths") or []:
            if isinstance(mp, str) and mp:
                locked_mount_paths.append(Path(mp))

        # Caller gate (if also passed) CANNOT override or disagree with Host-locked RESEARCH_ARM.json!
        if gate is not None:
            if gate.allow_live_export is not False:
                return {
                    "ok": False,
                    "blocked_reason": "live_export_forbidden_m2_clause_nullified",
                    "allow_live_export": False,
                    "m2_transfer_clause_nullified": True,
                }
            if (
                gate.arm != effective_gate.arm
                or gate.u_local_enabled != effective_gate.u_local_enabled
                or gate.expected_preregistration_sha256 != effective_gate.expected_preregistration_sha256
                or Path(gate.preregistration_path).resolve() != effective_gate.preregistration_path.resolve()
            ):
                return {
                    "ok": False,
                    "blocked_reason": "caller_gate_conflicts_with_host_locked_research_arm",
                    "allow_live_export": False,
                    "m2_transfer_clause_nullified": True,
                }
    else:
        if not allow_fixture_override:
            return {
                "ok": False,
                "blocked_reason": "missing_host_locked_research_arm_binding",
                "allow_live_export": False,
                "m2_transfer_clause_nullified": True,
            }
        if gate is None:
            return {
                "ok": False,
                "blocked_reason": "missing_research_arm_gate",
                "allow_live_export": False,
                "m2_transfer_clause_nullified": True,
            }
        effective_gate = gate
        prereg_authority = "fixture_preregistration"

    if effective_gate.allow_live_export is not False:
        return {
            "ok": False,
            "blocked_reason": "live_export_forbidden_m2_clause_nullified",
            "allow_live_export": False,
            "m2_transfer_clause_nullified": True,
        }

    if effective_gate.arm == "control":
        return {
            "ok": False,
            "blocked_reason": "control_arm_u_local_forbidden",
            "arm": effective_gate.arm,
            "preregistration_authority": prereg_authority,
            "allow_live_export": False,
            "m2_transfer_clause_nullified": True,
        }

    if effective_gate.arm != "treatment":
        return {
            "ok": False,
            "blocked_reason": f"unsupported_research_arm:{effective_gate.arm}",
            "arm": effective_gate.arm,
            "preregistration_authority": prereg_authority,
            "allow_live_export": False,
            "m2_transfer_clause_nullified": True,
        }

    if effective_gate.u_local_enabled is not True:
        return {
            "ok": False,
            "blocked_reason": "u_local_disabled_for_research_arm",
            "arm": effective_gate.arm,
            "preregistration_authority": prereg_authority,
            "allow_live_export": False,
            "m2_transfer_clause_nullified": True,
        }

    pp = Path(effective_gate.preregistration_path)
    if not pp.is_file() or pp.is_symlink():
        return {
            "ok": False,
            "blocked_reason": "preregistration_file_missing_or_symlink",
            "arm": effective_gate.arm,
            "preregistration_authority": prereg_authority,
            "allow_live_export": False,
            "m2_transfer_clause_nullified": True,
        }

    actual_sha = sha256_file(pp)
    if actual_sha != effective_gate.expected_preregistration_sha256:
        return {
            "ok": False,
            "blocked_reason": "preregistration_sha256_mismatch",
            "arm": effective_gate.arm,
            "preregistration_authority": prereg_authority,
            "allow_live_export": False,
            "m2_transfer_clause_nullified": True,
        }

    # Audit ALL actual paths against live and G1/S exam-room boundaries
    paths_to_check: list[tuple[str, Path]] = [
        ("output_dir", Path(output_dir)),
        ("preregistration_path", pp),
    ]
    if state_dir is not None:
        paths_to_check.append(("state_dir", Path(state_dir)))
    if isinstance(run_doc, dict) and isinstance(run_doc.get("run_path"), str) and run_doc["run_path"]:
        paths_to_check.append(("run_path", Path(run_doc["run_path"])))
    if proposals_path is not None:
        paths_to_check.append(("proposals_path", Path(proposals_path)))
    for idx, mp in enumerate([*locked_mount_paths, *[Path(x) for x in mounted_paths]]):
        paths_to_check.append((f"mount[{idx}]", mp))

    for label, pth in paths_to_check:
        violation = _check_path_against_research_boundary(
            pth,
            forbidden_prefixes=effective_gate.forbidden_prefixes,
            forbidden_markers=effective_gate.forbidden_markers,
        )
        if violation is not None:
            return {
                "ok": False,
                "blocked_reason": f"{label}_violates_research_isolation:{violation}",
                "arm": effective_gate.arm,
                "preregistration_authority": prereg_authority,
                "allow_live_export": False,
                "m2_transfer_clause_nullified": True,
            }

    return {
        "ok": True,
        "blocked_reason": None,
        "arm": effective_gate.arm,
        "u_local_enabled": True,
        "preregistration_authority": prereg_authority,
        "preregistration_sha256": actual_sha,
        "research_tier": "dev",
        "allow_live_export": False,
        "m2_transfer_clause_nullified": True,
    }


_G5_NUMERIC_TOKEN_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_.])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
    r"(?:%|"
    r"(?:ms|us|ns|s|sec|secs|min|mins|h|hr|hrs|d|days|kb|mb|gb|tb|kib|mib|gib|b|x|k|m|hz|mhz|ghz|px|pt|dpi|tok|tokens|calls|steps|ep|epochs|iter|iters|shots|q)\b|"
    r"\s+(?:ms|us|ns|sec|secs|min|mins|hr|hrs|days|kb|mb|gb|tb|kib|mib|gib|hz|mhz|ghz|px|pt|dpi|tok|tokens|calls|steps|ep|epochs|iter|iters|shots)\b)?"
    r"(?![A-Za-z0-9_])"
)
_UNIT_SUFFIX_RE = re.compile(r"^([+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(%|[A-Za-z]+)?$")


def _extract_numeric_tokens(text: str, *, allowed_identifiers: Iterable[str] = ()) -> list[str]:
    """Extract all numeric literals incl. leading-dot decimals (`.35`), scientific notation (`1e3 ms`, `1.5e-4`), & unit-suffixed numbers."""
    masked = text
    for ident in sorted({str(x) for x in allowed_identifiers if x}, key=len, reverse=True):
        masked = masked.replace(ident, " [ID] ")

    masked = re.sub(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z\b", " [TS] ", masked)
    masked = re.sub(r"\bruler-v\d+-[0-9a-f]{8,64}\b", " [RULER] ", masked)
    masked = re.sub(r"\be-[0-9a-f]{12,64}\b", " [EVAL] ", masked)
    masked = re.sub(r"\bcert-[a-z]+-[0-9a-f]{8,32}\b", " [CERT] ", masked)
    masked = re.sub(r"\b[0-9a-f]{32,64}\b", " [HEX] ", masked)
    masked = re.sub(r"\b(?:T0|G[1-6]|L[0-2]|P[01](?:-[1-9])?|M[12]|v\d+)\b", " [TAG] ", masked)
    masked = re.sub(r"\bev:[a-z0-9/_.-]+\b", " [EVREF] ", masked)
    masked = re.sub(r"\b[A-Za-z_][A-Za-z0-9_-]*[A-Za-z_][0-9]+[A-Za-z0-9_-]*\b", " [IDENT] ", masked)

    # MF #6 & #9: Match bare numbers (`0.35`, `42`), leading-dot decimals (`.35`), scientific notation (`1e3 ms`, `1.5e-4`), percentages (`+3%`), & unit-suffixed (`31s`, `128MB`, `2.5x`)!
    return _G5_NUMERIC_TOKEN_RE.findall(masked)


def _parse_numeric_token(tok: str) -> tuple[str, bool, int | float]:
    """Return (unit_suffix, is_int, value) preserving `%`/unit suffixes, exact sign, and int vs float distinction."""
    m = _UNIT_SUFFIX_RE.fullmatch(tok.strip())
    if not m:
        raise ValueError(f"Not a numeric token: {tok!r}")
    num_part = m.group(1)
    unit = (m.group(2) or "").lower()
    if "." in num_part or "e" in num_part.lower():
        return unit, False, float(num_part)
    return unit, True, int(num_part)


def _number_matches_allowed(
    tok: str,
    allowed_ints: set[int],
    allowed_floats: list[float],
    allowed_percents: list[float],
    allowed_exact_strings: set[str],
) -> bool:
    unit, is_int, val = _parse_numeric_token(tok)
    if unit == "%":
        # Must-Fix #6: Plain counts/floats NEVER authorize percentage tokens!
        fval = float(val)
        for ap in allowed_percents:
            if (ap > 0 and fval <= 0) or (ap < 0 and fval >= 0) or (ap == 0 and fval != 0):
                continue
            if abs(fval - ap) <= max(1e-6, 1e-5 * abs(ap)):
                return True
        return False
    if unit:
        # Must-Fix #9: Plain counts/floats NEVER authorize unit-suffixed tokens (`31s`, `128MB`, `2.5x`)!
        return tok in allowed_exact_strings

    if tok in allowed_exact_strings:
        return True
    if is_int:
        assert isinstance(val, int)
        return val in allowed_ints
    fval = float(val)
    for af in allowed_floats:
        if (af > 0 and fval <= 0) or (af < 0 and fval >= 0) or (af == 0 and fval != 0):
            continue
        if abs(fval - af) <= max(1e-6, 1e-5 * abs(af)):
            return True
    return False


def _sanitize_g5_report_for_output(g5_res: dict[str, Any]) -> dict[str, Any]:
    """MF #11: Strip matched plaintext substrings and raw unverified numeric strings before emitting reports."""
    return {
        "ok": bool(g5_res.get("ok")),
        "strategy_hit_count": int(g5_res.get("strategy_hit_count", 0)),
        "strategy_rule_names": sorted({str(h.get("rule", "unknown")) for h in (g5_res.get("strategy_hits") or []) if isinstance(h, dict)}),
        "unverified_number_count": int(g5_res.get("unverified_number_count", 0)),
        "binding_mismatch_count": int(g5_res.get("binding_mismatch_count", 0)),
        "binding_mismatches": list(g5_res.get("binding_mismatches") or []),
        "checked_number_count": int(g5_res.get("checked_number_count", 0)),
    }


def verify_brief_g5(
    brief_text: str,
    allowed_verified_numbers: Iterable[int | float | str],
    *,
    allowed_identifiers: Iterable[str] = (),
    expected_field_bindings: dict[str, str] | None = None,
) -> dict[str, Any]:
    """G5 hard gate: 0 strategy phrases, 0 unverified numbers (incl. `.35` & `%` unit separation), & field bindings."""
    strategy_hits: list[dict[str, str]] = []
    for name, pat in G5_FORBIDDEN_STRATEGY_PATTERNS:
        m = pat.search(brief_text)
        if m:
            strategy_hits.append({"rule": name, "match": m.group(0)})

    allowed_ints: set[int] = set()
    allowed_floats: list[float] = []
    allowed_percents: list[float] = []
    allowed_exact_strings: set[str] = set()
    for item in allowed_verified_numbers:
        if isinstance(item, bool) or item is None:
            continue
        if isinstance(item, int):
            allowed_ints.add(item)
            allowed_exact_strings.add(str(item))
            allowed_exact_strings.add(f"+{item}" if item > 0 else str(item))
        elif isinstance(item, float):
            if math.isfinite(item):
                allowed_floats.append(item)
                allowed_exact_strings.add(f"{item:.6f}")
                allowed_exact_strings.add(f"{item:+.6f}")
                allowed_exact_strings.add(str(item))
                if item.is_integer():
                    allowed_ints.add(int(item))
        elif isinstance(item, str):
            s = item.strip()
            if not s:
                continue
            try:
                unit, is_i, v = _parse_numeric_token(s)
                if unit == "%":
                    fv = float(v)
                    if math.isfinite(fv):
                        allowed_percents.append(fv)
                elif unit:
                    allowed_exact_strings.add(s)
                elif is_i and isinstance(v, int):
                    allowed_ints.add(v)
                    allowed_exact_strings.add(s)
                else:
                    fv = float(v)
                    if math.isfinite(fv):
                        allowed_floats.append(fv)
                        allowed_exact_strings.add(s)
            except ValueError:
                pass

    extracted = _extract_numeric_tokens(brief_text, allowed_identifiers=allowed_identifiers)
    unverified_numbers: list[str] = [
        tok
        for tok in extracted
        if not _number_matches_allowed(tok, allowed_ints, allowed_floats, allowed_percents, allowed_exact_strings)
    ]

    # Must-Fix #6: Verify rendered `- <field>: `<val>`` lines match bound authoritative Host values!
    binding_mismatches: list[str] = []
    if expected_field_bindings:
        rendered_kv: dict[str, str] = {}
        for line in brief_text.splitlines():
            m = re.match(r"^\s*-\s+([A-Za-z0-9_]+)\s*:\s*`([^`]*)`\s*$", line)
            if m:
                rendered_kv[m.group(1)] = m.group(2)
        for field_key, expected_val in expected_field_bindings.items():
            actual_rendered = rendered_kv.get(field_key)
            if actual_rendered != expected_val:
                binding_mismatches.append(field_key)

    return {
        "ok": len(strategy_hits) == 0 and len(unverified_numbers) == 0 and len(binding_mismatches) == 0,
        "strategy_hit_count": len(strategy_hits),
        "strategy_hits": strategy_hits,
        "unverified_number_count": len(unverified_numbers),
        "unverified_numbers": unverified_numbers,
        "binding_mismatch_count": len(binding_mismatches),
        "binding_mismatches": binding_mismatches,
        "checked_number_count": len(extracted),
    }


def _extract_direction_and_metric(judge_doc: dict[str, Any], run_doc: dict[str, Any]) -> tuple[int, str, float]:
    task = str(judge_doc.get("task") or "unknown")
    direction = 1
    metric = "unknown"
    min_effect = 0.0

    if task == "kaggle":
        kcfg = judge_doc.get("kaggle") if isinstance(judge_doc.get("kaggle"), dict) else {}
        metric = str(kcfg.get("metric") or "unknown")
        raw_dir = kcfg.get("direction") if kcfg.get("direction") is not None else run_doc.get("direction", 1)
        if isinstance(raw_dir, str):
            direction = -1 if raw_dir.lower() in ("min", "minimize", "lower", "down", "-1") else 1
        elif isinstance(raw_dir, (int, float)) and not isinstance(raw_dir, bool):
            direction = -1 if raw_dir < 0 else 1
        raw_me = kcfg.get("min_effect") if kcfg.get("min_effect") is not None else judge_doc.get("min_effect", 0.0)
        if _is_number(raw_me):
            min_effect = abs(float(raw_me))
    elif task == "darvin":
        dcfg = extract_darvin_judge_config(judge_doc)
        metric = str(dcfg.get("metric") or "unknown")
        raw_dir = dcfg.get("direction") if dcfg.get("direction") is not None else run_doc.get("direction", 1)
        if isinstance(raw_dir, str):
            direction = -1 if raw_dir.lower() in ("min", "minimize", "lower", "down", "-1") else 1
        elif isinstance(raw_dir, (int, float)) and not isinstance(raw_dir, bool):
            direction = -1 if raw_dir < 0 else 1
        raw_me = dcfg.get("min_effect") if dcfg.get("min_effect") is not None else judge_doc.get("min_effect", 0.0)
        if _is_number(raw_me):
            min_effect = abs(float(raw_me))
    elif task == "rsi_research":
        rcfg = judge_doc.get("research") if isinstance(judge_doc.get("research"), dict) else {}
        metric = str(rcfg.get("metric") or "unknown")
        if rcfg.get("is_lower_better") is True:
            direction = -1
        else:
            raw_dir = run_doc.get("direction", 1)
            direction = -1 if isinstance(raw_dir, (int, float)) and raw_dir < 0 else 1
        raw_me = rcfg.get("min_effect") if rcfg.get("min_effect") is not None else judge_doc.get("min_effect", 0.0)
        if _is_number(raw_me):
            min_effect = abs(float(raw_me))

    return direction, metric, min_effect


def _extract_external_noise_band(judge_doc: dict[str, Any]) -> float | None:
    """Read optional positive finite external/public-LB noise band from JUDGE.json (None if absent)."""
    task = str(judge_doc.get("task") or "")
    candidates: list[Any] = [
        judge_doc.get("external_noise_band"),
        judge_doc.get("public_lb_noise_band"),
    ]
    if task == "kaggle" and isinstance(judge_doc.get("kaggle"), dict):
        kcfg = judge_doc["kaggle"]
        candidates.extend([kcfg.get("external_noise_band"), kcfg.get("public_lb_noise_band")])
    elif task == "darvin":
        dcfg = extract_darvin_judge_config(judge_doc)
        candidates.extend([dcfg.get("external_noise_band"), dcfg.get("online_noise_band")])
    elif task == "rsi_research" and isinstance(judge_doc.get("research"), dict):
        rcfg = judge_doc["research"]
        candidates.append(rcfg.get("external_noise_band"))

    for raw in candidates:
        if _is_number(raw) and float(raw) > 0.0:
            return float(raw)
    return None


def discover_protected_darvin_online_receipt(
    run_id: str,
    *,
    state_root: Path = DEFAULT_STATE_ROOT,
) -> Path | None:
    """Discover a strictly state_dir-confined protected Darvin online receipt file (prefers verified match)."""
    state_dir = Path(state_root) / run_id
    host_dir = state_dir / "host"
    if not host_dir.is_dir() or host_dir.is_symlink():
        return None

    candidates: list[Path] = []
    direct = host_dir / "online_receipt.json"
    if direct.is_file() and not direct.is_symlink():
        candidates.append(direct)

    extra_files: list[tuple[float, str, Path]] = []
    for sub_name in ("online_receipts", "public_receipts"):
        rdir = host_dir / sub_name
        if not rdir.is_dir() or rdir.is_symlink():
            continue
        try:
            children = sorted(rdir.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for child in children:
            if child.suffix != ".json" or not child.is_file() or child.is_symlink():
                continue
            try:
                assert_confined_to(child, state_dir, allow_missing_leaf=False)
                mt = child.stat().st_mtime
            except Exception:
                continue
            extra_files.append((mt, child.name, child))

    extra_files.sort(key=lambda item: (-item[0], item[1]))
    for _mt, _name, fp in extra_files:
        if fp not in candidates:
            candidates.append(fp)

    if not candidates:
        return None

    for cand in candidates:
        try:
            assert_confined_to(cand, state_dir, allow_missing_leaf=False)
            chk = inspect_darvin_receipts(run_id, state_root=state_root, online_receipt_path=cand)
            if chk.get("online_score_verified") is True:
                return cand
        except Exception:
            continue

    return candidates[0]


def compute_external_receipt_fingerprint(
    state_dir: Path,
    run_doc: dict[str, Any],
    judge_doc: dict[str, Any],
    *,
    state_root: Path | None = None,
    lane: str | None = None,
) -> dict[str, Any]:
    """Compute content-based SHA256 fingerprint over a sealed run's authoritative external receipts (incl. Kaggle prior-T0 siblings)."""
    state_dir = Path(state_dir)
    host_dir = state_dir / "host"
    items: list[tuple[str, str]] = []
    max_mtime = 0.0

    def _add_file(label: str, path: Path) -> None:
        nonlocal max_mtime
        if not path.is_file() or path.is_symlink():
            return
        try:
            st = path.stat()
            h = sha256_file(path)
        except OSError:
            return
        items.append((label, h))
        if st.st_mtime > max_mtime:
            max_mtime = float(st.st_mtime)

    for fname in (
        "FINAL_CLOSEOUT.json",
        "DELIVERY.json",
        "SEAL.json",
        "RESULT.json",
        "online_receipt.json",
        "EXTERNAL_RECEIPTS.json",
    ):
        _add_file(f"host/{fname}", host_dir / fname)

    # Also capture host/online_receipts, host/public_receipts, and darvin.public_receipts_dir regular JSON files
    receipt_dirs: list[tuple[str, Path]] = [
        ("host/online_receipts", host_dir / "online_receipts"),
        ("host/public_receipts", host_dir / "public_receipts"),
    ]
    task = str(judge_doc.get("task") or "")
    if task == "darvin":
        dcfg = extract_darvin_judge_config(judge_doc)
        pub_dir_raw = dcfg.get("public_receipts_dir")
        if isinstance(pub_dir_raw, str) and pub_dir_raw.strip():
            receipt_dirs.append(("darvin_public_receipts", Path(pub_dir_raw)))

    for prefix, rdir in receipt_dirs:
        if rdir.is_dir() and not rdir.is_symlink():
            try:
                children = sorted(rdir.iterdir(), key=lambda p: p.name)
            except OSError:
                children = []
            for child in children:
                if child.suffix in (".json", ".jsonl"):
                    _add_file(f"{prefix}/{child.name}", child)

    # Item #193 P1 #3: For Kaggle runs, include sealed same-lane, same-competition sibling receipts referencing this run's T0 SHA
    # so a late-arriving external LB score on a prior T0 round triggers successor round re-projection!
    if task == "kaggle":
        eff_state_root = Path(state_root) if state_root is not None else state_dir.parent
        run_id = str(run_doc.get("run_id") or state_dir.name)
        eff_lane = lane or infer_lane(run_id, judge_doc, run_doc)
        kcfg = judge_doc.get("kaggle") if isinstance(judge_doc.get("kaggle"), dict) else {}
        cur_comp = str(kcfg.get("competition") or "").strip()
        is_direct_zip = isinstance(kcfg.get("direct_zip"), dict)
        t0_info = run_doc.get("t0") if isinstance(run_doc.get("t0"), dict) else {}
        t0_ident = t0_info.get("identity") if isinstance(t0_info.get("identity"), dict) else {}
        expected_t0_sha = str(
            (t0_ident.get("entry_sha256") if is_direct_zip else t0_ident.get("sha256")) or ""
        )
        if cur_comp and len(expected_t0_sha) >= 16 and eff_state_root.is_dir():
            for sib in sorted(eff_state_root.iterdir(), key=lambda p: p.name):
                if not sib.is_dir() or sib.is_symlink() or sib.name == run_id or sib.name.startswith("_"):
                    continue
                rj_p = sib / "RUN.json"
                jj_p = sib / "JUDGE.json"
                if not (rj_p.is_file() and not rj_p.is_symlink() and jj_p.is_file() and not jj_p.is_symlink()):
                    continue
                try:
                    sib_run = read_json_object(rj_p)
                    if sib_run.get("phase") != "sealed" or sib_run.get("box_stopped") is not True:
                        continue
                    wexit = sib_run.get("writer_exited_at")
                    if not _is_number(wexit) or float(wexit) <= 0:
                        continue
                    sib_judge = read_json_object(jj_p)
                except Exception:
                    continue
                if str(sib_judge.get("task") or "") != "kaggle":
                    continue
                if infer_lane(sib.name, sib_judge, sib_run) != eff_lane:
                    continue
                sib_kcfg = sib_judge.get("kaggle") if isinstance(sib_judge.get("kaggle"), dict) else {}
                if str(sib_kcfg.get("competition") or "").strip() != cur_comp:
                    continue
                if isinstance(sib_kcfg.get("direct_zip"), dict) != is_direct_zip:
                    continue
                fc_p = sib / "host/FINAL_CLOSEOUT.json"
                if not fc_p.is_file() or fc_p.is_symlink():
                    continue
                try:
                    fc_doc = read_json_object(fc_p)
                except Exception:
                    continue
                raw_subs = fc_doc.get("submissions")
                if not isinstance(raw_subs, list) or not any(
                    isinstance(s, dict) and s.get("artifact_sha") == expected_t0_sha
                    for s in raw_subs
                ):
                    continue
                for sf in ("FINAL_CLOSEOUT.json", "DELIVERY.json", "SEAL.json"):
                    _add_file(f"sibling/{sib.name}/host/{sf}", sib / "host" / sf)

    items.sort()
    digest = hashlib.sha256(
        json.dumps(items, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    return {
        "digest": digest,
        "file_count": len(items),
        "max_mtime_epoch": max_mtime,
    }


def _read_finish_anchor(run_path: Path, host_dir: Path, run_doc: dict[str, Any]) -> dict[str, Any] | None:
    for candidate in (host_dir / "FINISH_ANCHOR.json", run_path / "FINISH_ANCHOR.json"):
        if candidate.is_file() and not candidate.is_symlink():
            try:
                return read_json_object(candidate)
            except Exception:
                pass
    fa = run_doc.get("finish_anchor")
    if isinstance(fa, dict) and fa:
        return fa
    return None


def _read_cost_summary(run_path: Path, host_dir: Path) -> dict[str, Any]:
    for candidate in (host_dir / "RESULT.json", run_path / "COST_SUMMARY.json"):
        if candidate.is_file() and not candidate.is_symlink():
            try:
                doc = read_json_object(candidate)
                if candidate.name == "RESULT.json" and isinstance(doc.get("cost_summary"), dict):
                    return doc["cost_summary"]
                if candidate.name == "COST_SUMMARY.json":
                    return doc
            except Exception:
                continue
    return {}


def _check_global_proposal_contamination(
    proposals: list[StructuredClaimProposal | dict[str, Any]],
    *,
    raw_draft_markdown: str | None,
    allowed_verified_numbers: Iterable[int | float | str],
    allowed_identifiers: Iterable[str],
    lane: str,
    run_id: str,
) -> tuple[list[str], str | None]:
    """Return (global_security_reasons, draft_only_number_reason).

    Must-Fix #5/#6:
    - Security violations (path traversal, secret leak, marker injection) return fixed enum codes in
      `global_security_reasons` (blocking all Pi proposals; zero raw plaintext!).
    - Pure unverified numbers in `raw_draft_markdown` (with zero security violations) return ONLY
      `draft_only_number_reason`, rejecting the raw draft WITHOUT killing valid structured Pi certs!
    """
    global_reasons: list[str] = []
    draft_only_reason: str | None = None
    ctx = ChainRedactionContext(
        lane=lane,
        lane_salt=f"u-local-audit-{lane}-v1",
        chain_root=f"ulocal-{run_id}",
    )
    scanner_a = RuleStructuredScanner(deny_list=ctx.resolve_deny_list())
    scanner_b = IndependentByteEntropyScanner(deny_list=ctx.resolve_deny_list())

    for idx, prop in enumerate(proposals):
        payload = asdict(prop) if isinstance(prop, StructuredClaimProposal) else prop
        if not isinstance(payload, dict):
            continue
        for key in ("ev_ref", "field_path", "entity_id", "compare_entity_id"):
            val = payload.get(key)
            if isinstance(val, str) and (".." in val or val.startswith("/") or "\\" in val):
                global_reasons.append(f"path_traversal_proposal_{idx}")
        if scanner_a.scan_record(payload, root_location=f"proposal[{idx}]") or scanner_b.scan_record(
            payload, root_location=f"proposal[{idx}]"
        ):
            global_reasons.append(f"secret_or_pii_leak_proposal_{idx}")
        try:
            serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            serialized = ""
        for pat in _MARKER_INJECTION_PATTERNS:
            if pat.search(serialized):
                global_reasons.append(f"marker_injection_proposal_{idx}")
                break

    if raw_draft_markdown is not None:
        if ".." in raw_draft_markdown and ("/etc/" in raw_draft_markdown or "../" in raw_draft_markdown):
            global_reasons.append("path_traversal_raw_draft")
        if scanner_a.scan_record({"text": raw_draft_markdown}, root_location="draft[0]") or scanner_b.scan_record(
            {"text": raw_draft_markdown}, root_location="draft[0]"
        ):
            global_reasons.append("secret_or_pii_leak_raw_draft")
        for pat in _MARKER_INJECTION_PATTERNS:
            if pat.search(raw_draft_markdown):
                global_reasons.append("marker_injection_raw_draft")
                break
        draft_g5 = verify_brief_g5(
            raw_draft_markdown,
            allowed_verified_numbers,
            allowed_identifiers=allowed_identifiers,
        )
        if draft_g5["unverified_number_count"] > 0 or draft_g5["strategy_hit_count"] > 0:
            draft_only_reason = "raw_draft_rejected_unverified_numbers_or_strategy"

    return global_reasons, draft_only_reason


def _strict_values_match(claimed: Any, actual: Any, *, expected_type: str) -> tuple[bool, str | None]:
    """Strict P0-3 value verification with fixed enum error codes (zero plaintext interpolation)."""
    if expected_type == "bool":
        if isinstance(claimed, bool) and isinstance(actual, bool) and claimed is actual:
            return True, None
        return False, "bool_value_mismatch"

    if expected_type == "str":
        if isinstance(claimed, str) and isinstance(actual, str) and claimed == actual:
            return True, None
        return False, "string_value_mismatch"

    if expected_type == "int":
        if isinstance(claimed, bool) or not isinstance(claimed, int):
            return False, "expected_int_type_mismatch"
        if isinstance(actual, int) and not isinstance(actual, bool):
            return (True, None) if claimed == actual else (False, "int_value_mismatch")
        if isinstance(actual, float) and math.isfinite(actual):
            if actual.is_integer() and int(actual) == claimed:
                return True, None
            return False, "float_rounded_to_int_rejected"
        return False, "actual_not_int"

    if expected_type == "float":
        if isinstance(claimed, bool):
            return False, "expected_float_got_bool"
        if isinstance(claimed, int):
            # Integer claim for a float metric is ONLY allowed when actual is an exact integer (never rough rounding!)
            if isinstance(actual, float) and math.isfinite(actual) and not actual.is_integer():
                return False, "float_rounded_to_int_rejected"
            if not _is_number(actual):
                return False, "actual_not_number"
            return (True, None) if float(claimed) == float(actual) else (False, "int_value_mismatch")
        if not isinstance(claimed, float) or not math.isfinite(claimed):
            return False, "claimed_non_finite_or_non_float"
        if not _is_number(actual):
            return False, "actual_not_number"
        af = float(actual)
        if (af > 0 and claimed <= 0) or (af < 0 and claimed >= 0) or (af == 0 and claimed != 0):
            return False, "sign_mismatch"
        tol = max(1e-6, 1e-5 * abs(af))
        if abs(claimed - af) <= tol:
            return True, None
        return False, "float_value_mismatch"

    return False, "unsupported_expected_type"


def _resolve_field_in_record(rec: dict[str, Any], field_path: str) -> tuple[bool, Any]:
    cur: Any = rec
    for part in field_path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return False, None
    return True, cur


def _render_host_cert_statement(cert: dict[str, Any]) -> str:
    """Fixed deterministic Host template for all formal certs (zero Pi free text)."""
    kind = cert["claim_kind"]
    if kind == "falsified_fact":
        return (
            f"[FALSIFIED_FACT] code={cert.get('falsified_hypothesis_code')} "
            f"entity={cert.get('entity_id')} ev_ref={cert['ev_ref']} "
            f"field={cert['field_path']} value={cert['verified_value']} ruler={cert.get('ruler_id')}"
        )
    return (
        f"[VERIFIED_FACT] origin={cert['origin']} kind={kind} "
        f"entity={cert.get('entity_id')} ev_ref={cert['ev_ref']} "
        f"field={cert['field_path']} formula={cert['formula_spec']} "
        f"value={cert['verified_value']} ruler={cert.get('ruler_id')}"
    )


def _lookup_verified_public_lb(receipt: dict[str, Any], candidate_id: str) -> float | None:
    if receipt.get("repo_kind") != "kaggle" or receipt.get("authoritative_ok") is not True:
        return None
    if receipt.get("winner_id") == candidate_id and receipt.get("winner_sha_verified") is True:
        wlb = receipt.get("winner_public_lb_score")
        if _is_number(wlb):
            return float(wlb)
    for sub in receipt.get("submissions_checked") or []:
        if (
            sub.get("candidate_id") == candidate_id
            and sub.get("artifact_verified") is True
            and sub.get("phase") in (None, "scored")
        ):
            sc = sub.get("public_score")
            if _is_number(sc):
                return float(sc)
    return None


def _match_verified_scored_submission_for_sha(
    receipt: dict[str, Any],
    *,
    expected_sha: str,
    is_direct_zip: bool,
) -> dict[str, Any] | None:
    """Return the exact verified `scored` submission record matching the platform's submitted artifact SHA.

    - Direct-Zip: matches ZIP entry SHA (`match_kind == "promoted_entry_bytes"`).
    - Type C: matches full bundle SHA (`match_kind == "recomputed_bundle_hash"`, NEVER entry SHA alone!).
    - Always reads `public_score` from the matched submission record itself (NEVER another candidate's winner score!).
    """
    if receipt.get("repo_kind") != "kaggle" or not receipt.get("authoritative_ok"):
        return None
    expected_match_kind = "promoted_entry_bytes" if is_direct_zip else "recomputed_bundle_hash"
    matched: dict[str, Any] | None = None
    for sub in receipt.get("submissions_checked") or []:
        if not isinstance(sub, dict):
            continue
        if sub.get("phase") != "scored" or sub.get("artifact_verified") is not True:
            continue
        if sub.get("artifact_sha") != expected_sha:
            continue
        if sub.get("match_kind") != expected_match_kind:
            continue
        if not _is_number(sub.get("public_score")):
            continue
        matched = sub
    return matched


def _resolve_prior_t0_verified_public_lb(
    *,
    run_id: str,
    lane: str,
    state_root: Path,
    run_doc: dict[str, Any],
    judge_doc: dict[str, Any],
    current_receipt: dict[str, Any],
    t0_artifact_sha: str,
    t0_entry_sha: str,
) -> dict[str, Any] | None:
    """Resolve prior T0's authoritative verified Public LB strictly from protected `scored` submission receipts.

    Must-Fix #1 hardening:
    - Never accepts bare floats or overrides masquerading as verified Public LB.
    - Requires non-empty exact competition name match (`cur_comp == sib_comp`).
    - Direct-Zip matches ZIP `entry_sha256` (`promoted_entry_bytes`); Type C matches full bundle `artifact_sha`
      (`recomputed_bundle_hash`) only — never Type C `entry_sha256` alone.
    - Searches BOTH the current run's and all sealed sibling runs' `submissions_checked` (including non-winners!),
      reading the matched submission record's own `public_score` (never another candidate's `FINAL_CLOSEOUT` winner).
    - Strictly skips active/unsealed or cross-lane sibling runs (0 touch on running experiments).
    """
    if str(judge_doc.get("task") or "") != "kaggle":
        return None
    kcfg = judge_doc.get("kaggle") if isinstance(judge_doc.get("kaggle"), dict) else {}
    cur_comp = str(kcfg.get("competition") or "").strip()
    if not cur_comp:
        return None

    is_direct_zip = isinstance(kcfg.get("direct_zip"), dict)
    expected_sha = t0_entry_sha if is_direct_zip else t0_artifact_sha
    if not isinstance(expected_sha, str) or len(expected_sha) < 16:
        return None

    # 1. Check current run's own verified scored submissions first (e.g., T0 calibration submission)
    cur_hit = _match_verified_scored_submission_for_sha(
        current_receipt,
        expected_sha=expected_sha,
        is_direct_zip=is_direct_zip,
    )
    if cur_hit is not None:
        return {
            "public_lb_score": float(cur_hit["public_score"]),
            "source_run_id": run_id,
            "candidate_id": cur_hit.get("candidate_id"),
            "submission_id": cur_hit.get("submission_id"),
            "artifact_sha": cur_hit.get("artifact_sha"),
            "match_kind": cur_hit.get("match_kind"),
        }

    # 2. Scan sealed same-lane, same-competition sibling runs (covering both winners and non-winners!)
    if not state_root.is_dir():
        return None

    best_match: tuple[float, dict[str, Any]] | None = None
    for sib in sorted(state_root.iterdir()):
        if not sib.is_dir() or sib.is_symlink() or sib.name == run_id or sib.name.startswith("_"):
            continue
        rj_p = sib / "RUN.json"
        jj_p = sib / "JUDGE.json"
        if not (rj_p.is_file() and not rj_p.is_symlink() and jj_p.is_file() and not jj_p.is_symlink()):
            continue
        try:
            sib_run = read_json_object(rj_p)
        except Exception:
            continue
        # Strictly skip active or unsealed runs (zero touch on running experiments!)
        if sib_run.get("phase") != "sealed" or sib_run.get("box_stopped") is not True:
            continue
        wexit = sib_run.get("writer_exited_at")
        if not _is_number(wexit) or float(wexit) <= 0:
            continue
        try:
            sib_judge = read_json_object(jj_p)
        except Exception:
            continue
        if str(sib_judge.get("task") or "") != "kaggle":
            continue
        if infer_lane(sib.name, sib_judge, sib_run) != lane:
            continue
        sib_kcfg = sib_judge.get("kaggle") if isinstance(sib_judge.get("kaggle"), dict) else {}
        sib_comp = str(sib_kcfg.get("competition") or "").strip()
        if not sib_comp or sib_comp != cur_comp:
            continue
        sib_is_dz = isinstance(sib_kcfg.get("direct_zip"), dict)
        if sib_is_dz != is_direct_zip:
            continue

        # Fast check on host FINAL_CLOSEOUT.json `submissions` array before full receipt inspection
        fc_p = sib / "host/FINAL_CLOSEOUT.json"
        if not (fc_p.is_file() and not fc_p.is_symlink()):
            continue
        try:
            fc_doc = read_json_object(fc_p)
        except Exception:
            continue
        raw_subs = fc_doc.get("submissions")
        if not isinstance(raw_subs, list) or not any(
            isinstance(s, dict) and s.get("phase") == "scored" and s.get("artifact_sha") == expected_sha
            for s in raw_subs
        ):
            continue

        try:
            sib_rec = inspect_kaggle_receipts(sib.name, state_root=state_root)
        except Exception:
            continue
        sib_hit = _match_verified_scored_submission_for_sha(
            sib_rec,
            expected_sha=expected_sha,
            is_direct_zip=is_direct_zip,
        )
        if sib_hit is not None:
            info = {
                "public_lb_score": float(sib_hit["public_score"]),
                "source_run_id": sib.name,
                "candidate_id": sib_hit.get("candidate_id"),
                "submission_id": sib_hit.get("submission_id"),
                "artifact_sha": sib_hit.get("artifact_sha"),
                "match_kind": sib_hit.get("match_kind"),
            }
            if best_match is None or float(wexit) > best_match[0]:
                best_match = (float(wexit), info)

    return best_match[1] if best_match is not None else None


def _evaluate_structured_proposal(
    proposal_index: int,
    raw_prop: StructuredClaimProposal | dict[str, Any],
    *,
    run_id: str,
    lane: str,
    task: str,
    current_ruler_id: str,
    t0_dev_score: float | None,
    eval_rows_by_id: dict[str, dict[str, Any]],
    raw_eval_docs_by_id: dict[str, dict[str, Any]],
    scored_ranking: dict[str, int],
    proven_falsifications: set[tuple[str, str]],
    receipt: dict[str, Any],
    cost_summary: dict[str, Any],
    summary_counts: dict[str, int],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Verify one structured proposal with closed-set contracts, type safety, and zero-plaintext rejections."""

    def _reject(code: str) -> tuple[None, dict[str, Any]]:
        return None, {"proposal_index": proposal_index, "reason_code": code}

    if isinstance(raw_prop, StructuredClaimProposal):
        data = asdict(raw_prop)
    elif isinstance(raw_prop, dict):
        if any(not isinstance(k, str) for k in raw_prop.keys()):
            return _reject("non_string_proposal_key")
        unknown_keys = set(raw_prop.keys()) - _PROPOSAL_ALLOWED_KEYS
        if unknown_keys:
            return _reject("unknown_proposal_fields")
        data = dict(raw_prop)
    else:
        return _reject("proposal_not_dict_or_dataclass")

    # Must-Fix #5: Strict defensive type checks BEFORE any set membership / regex!
    claim_id = data.get("claim_id")
    ev_ref = data.get("ev_ref")
    field_path = data.get("field_path")
    claim_kind = data.get("claim_kind")
    formula_spec = data.get("formula_spec", "direct")
    claimed_value = data.get("claimed_value")
    entity_id = data.get("entity_id")
    compare_entity_id = data.get("compare_entity_id")
    claimed_ruler_id = data.get("ruler_id")
    unit = data.get("unit")
    falsified_code = data.get("falsified_hypothesis_code")

    for req_val in (claim_id, ev_ref, field_path, claim_kind, formula_spec):
        if not isinstance(req_val, str) or not req_val.strip():
            return _reject("invalid_required_string_field_type")
    for opt_val in (entity_id, compare_entity_id, claimed_ruler_id, unit, falsified_code):
        if opt_val is not None and not isinstance(opt_val, str):
            return _reject("invalid_optional_field_type")

    claim_id = claim_id.strip()
    ev_ref = ev_ref.strip()
    field_path = field_path.strip()
    claim_kind = claim_kind.strip()
    formula_spec = formula_spec.strip()

    if not _EV_REF_RE.fullmatch(ev_ref):
        return _reject("invalid_ev_ref_syntax")
    if field_path not in ALLOWED_FIELD_PATHS:
        return _reject("field_path_not_whitelisted")
    if claim_kind not in ALLOWED_CLAIM_KINDS:
        return _reject("claim_kind_not_whitelisted")
    if formula_spec not in ALLOWED_FORMULA_SPECS:
        return _reject("formula_spec_not_whitelisted")
    if claim_kind == "falsified_fact":
        if falsified_code not in ALLOWED_FALSIFIED_CODES:
            return _reject("invalid_falsified_code")
    elif falsified_code is not None:
        return _reject("unexpected_falsified_code_on_non_falsified_claim")

    if ev_ref.startswith("ev:eval/"):
        ev_ref_kind = "eval"
    elif ev_ref == "ev:run/t0":
        ev_ref_kind = "run_t0"
    elif ev_ref == "ev:run/summary":
        ev_ref_kind = "run_summary"
    elif ev_ref == "ev:receipt/official":
        ev_ref_kind = "receipt_official"
    else:
        return _reject("unrecognized_ev_ref_namespace")

    # Must-Fix #4: Enforce closed-set `(ev_ref_kind, claim_kind, field_path, formula_spec, expected_type)` contract!
    matched_contracts = [
        c for c in VALID_CLAIM_CONTRACTS if c[:4] == (ev_ref_kind, claim_kind, field_path, formula_spec)
    ]
    if not matched_contracts:
        return _reject("claim_contract_combination_forbidden")
    expected_type = matched_contracts[0][4]

    actual_value: Any = None
    resolved_entity: str | None = entity_id
    resolved_ruler: str | None = None

    if ev_ref_kind == "eval":
        ref_eval_id = ev_ref[len("ev:eval/") :]
        if ref_eval_id not in eval_rows_by_id:
            return _reject("eval_ref_not_found_in_run")
        if entity_id is not None and entity_id != ref_eval_id:
            return _reject("entity_ownership_mismatch")
        resolved_entity = ref_eval_id
        erow = eval_rows_by_id[ref_eval_id]
        edoc = raw_eval_docs_by_id[ref_eval_id]

        # Must-Fix #4: NEVER borrow current_ruler_id for an unverified/unbound eval row!
        if not erow.get("eval_id_verified") or not erow.get("ruler_id"):
            if claim_kind == "falsified_fact" and falsified_code == "wrong_ruler_rejected":
                if (ref_eval_id, "wrong_ruler_rejected") not in proven_falsifications:
                    return _reject("falsified_code_not_proven_by_host")
                resolved_ruler = current_ruler_id
            else:
                return _reject("unverified_eval_cannot_borrow_current_ruler")
        else:
            resolved_ruler = str(erow["ruler_id"])

        if claimed_ruler_id is not None and claimed_ruler_id != resolved_ruler:
            return _reject("ruler_ownership_mismatch")

        # Must-Fix #4: Falsified facts MUST match Host-proven falsifications!
        if claim_kind == "falsified_fact":
            assert isinstance(falsified_code, str)
            if (ref_eval_id, falsified_code) not in proven_falsifications:
                return _reject("falsified_code_not_proven_by_host")

        if formula_spec == "direct":
            if field_path == "public_lb.score":
                lb_val = _lookup_verified_public_lb(receipt, ref_eval_id)
                if lb_val is None:
                    return _reject("no_verified_public_lb_for_candidate")
                actual_value = lb_val
            else:
                found, val = _resolve_field_in_record(edoc, field_path)
                if not found:
                    return _reject("field_missing_in_eval")
                actual_value = val
        elif formula_spec in ("diff_vs_t0", "pct_diff_vs_t0"):
            # Must-Fix #4: FORBID cross-ruler diff against current T0!
            if resolved_ruler != current_ruler_id:
                return _reject("cross_ruler_t0_diff_forbidden")
            if not _is_number(edoc.get("dev_score")) or not _is_number(t0_dev_score):
                return _reject("cannot_recompute_t0_diff")
            if formula_spec == "diff_vs_t0":
                actual_value = float(edoc["dev_score"]) - float(t0_dev_score)
            else:
                if float(t0_dev_score) == 0.0:
                    return _reject("cannot_recompute_pct_diff_zero_t0")
                actual_value = ((float(edoc["dev_score"]) - float(t0_dev_score)) / abs(float(t0_dev_score))) * 100.0
        elif formula_spec == "diff_candidates":
            if not isinstance(compare_entity_id, str) or compare_entity_id not in eval_rows_by_id:
                return _reject("compare_entity_id_not_found")
            other_row = eval_rows_by_id[compare_entity_id]
            if not other_row.get("eval_id_verified") or other_row.get("ruler_id") != resolved_ruler:
                return _reject("cross_ruler_candidate_diff_forbidden")
            v1 = edoc.get(field_path)
            v2 = raw_eval_docs_by_id[compare_entity_id].get(field_path)
            if not _is_number(v1) or not _is_number(v2):
                return _reject("non_numeric_candidate_diff")
            actual_value = float(v1) - float(v2)
        elif formula_spec == "rank_among_scored":
            if resolved_ruler != current_ruler_id or ref_eval_id not in scored_ranking:
                return _reject("candidate_unranked_or_ineligible")
            actual_value = int(scored_ranking[ref_eval_id])

    elif ev_ref_kind == "run_t0":
        resolved_ruler = current_ruler_id
        if claimed_ruler_id is not None and claimed_ruler_id != current_ruler_id:
            return _reject("ruler_ownership_mismatch")
        if not _is_number(t0_dev_score):
            return _reject("t0_dev_score_absent")
        actual_value = float(t0_dev_score)
        resolved_entity = "t0"

    elif ev_ref_kind == "run_summary":
        resolved_ruler = current_ruler_id
        if claimed_ruler_id is not None and claimed_ruler_id != current_ruler_id:
            return _reject("ruler_ownership_mismatch")
        resolved_entity = run_id
        if field_path == "summary.scored_eligible_count":
            actual_value = int(summary_counts["scored_eligible_count"])
        elif field_path == "summary.total_eval_rows":
            actual_value = int(summary_counts["total_eval_rows"])
        elif field_path == "summary.delivery_passed_count":
            actual_value = int(summary_counts["delivery_passed_count"])
        elif field_path == "cost_summary.spent_usd":
            v = cost_summary.get("spent_usd")
            if not _is_number(v):
                return _reject("cost_spent_usd_unavailable")
            actual_value = float(v)

    elif ev_ref_kind == "receipt_official":
        resolved_ruler = current_ruler_id
        if claimed_ruler_id is not None and claimed_ruler_id != current_ruler_id:
            return _reject("ruler_ownership_mismatch")
        resolved_entity = run_id
        # Must-Fix #3: grade_only / unbound Research receipts MUST NOT emit official_grade.* formal Pi certs!
        if field_path in ("official_grade.raw_score", "official_grade.normalized_score"):
            if task != "rsi_research" or not receipt.get("allow_l2") or receipt.get("status") != "verified_matched":
                return _reject("official_grade_cert_forbidden_for_grade_only_or_unbound")
            key_name = "raw_score" if field_path == "official_grade.raw_score" else "normalized_score"
            v = receipt.get(key_name)
            if not _is_number(v):
                return _reject("official_grade_score_unavailable")
            actual_value = float(v)
        elif field_path == "receipt.authoritative_ok":
            if claim_kind == "falsified_fact":
                assert isinstance(falsified_code, str)
                if (run_id, falsified_code) not in proven_falsifications:
                    return _reject("falsified_code_not_proven_by_host")
            actual_value = bool(receipt.get("authoritative_ok") or receipt.get("local_authority_ok"))
        elif field_path == "receipt.status":
            actual_value = str(
                receipt.get("status") or ("authoritative_ok" if receipt.get("authoritative_ok") else "unverified")
            )

    ok, err_code = _strict_values_match(claimed_value, actual_value, expected_type=expected_type)
    if not ok:
        return _reject(err_code or "value_mismatch")

    cert_hash = _short_hash(f"pi:{run_id}:{proposal_index}:{ev_ref}:{field_path}:{formula_spec}:{actual_value}")
    cert: dict[str, Any] = {
        "cert_id": f"cert-pi-{cert_hash}",
        "origin": "pi_structured_verified",
        "proposal_index": proposal_index,
        "run_id": run_id,
        "lane": lane,
        "claim_kind": claim_kind,
        "ev_ref": ev_ref,
        "entity_id": resolved_entity,
        "ruler_id": resolved_ruler,
        "field_path": field_path,
        "formula_spec": formula_spec,
        "verified_value": actual_value,
        "falsified_hypothesis_code": falsified_code,
    }
    cert["statement"] = _render_host_cert_statement(cert)
    return cert, None


def _classify_host_unverified_eval_row(
    erow: dict[str, Any],
    raw_doc: dict[str, Any],
    *,
    run_id: str,
    task: str,
    current_ruler_id: str,
) -> dict[str, Any] | None:
    """Classify a Host-observed execution-failed / unscored eval row as `pending_test` (NEVER falsified)."""
    if erow.get("classification") == "wrong_ruler_rejected":
        return None
    state = str(erow.get("state") or "").strip().lower()
    if state == "scored" and erow.get("score_finite"):
        return None
    if state == "scored" and not erow.get("eval_id_verified"):
        return None

    eid = str(erow.get("eval_id") or "").strip()
    ev_ref = f"ev:eval/{eid}"
    if not eid or not _EV_REF_RE.fullmatch(ev_ref):
        return None

    err_raw = " ".join(
        str(raw_doc.get(k) or "")
        for k in ("error", "error_code", "reason", "status", "failure_reason")
        if raw_doc.get(k) is not None
    ).lower()

    if "oom" in state or "oom" in err_raw or "out of memory" in err_raw or "memoryerror" in err_raw:
        reason = "Host eval did not complete due to out-of-memory execution failure (pending_test, not falsified)."
    elif "timeout" in state or "timed_out" in state or "timeout" in err_raw or "timed out" in err_raw:
        reason = "Host eval did not complete due to execution timeout (pending_test, not falsified)."
    elif state in ("cancelled", "canceled", "aborted", "infra_aborted", "killed") or any(
        kw in err_raw for kw in ("cancel", "abort", "sigkill", "sigterm", "infra", "killed")
    ):
        reason = "Host eval was aborted or cancelled before scoring completed (pending_test, not falsified)."
    elif state in ("queued", "running", "pending"):
        reason = "Host eval remained unfinished at run closeout before scoring completed (pending_test, not falsified)."
    elif state in ("error", "failed") or err_raw.strip():
        reason = "Host eval encountered a runtime or execution error before producing a verified score (pending_test, not falsified)."
    else:
        reason = "Host eval did not produce a finite verified score (pending_test, not falsified)."

    hyp = f"Candidate `{eid}` submitted for evaluation (unscored execution failure)."
    cond = f"Authoritative ruler `{current_ruler_id}` under task `{task}`."
    hid = _normalize_unverified_hypothesis_id(hyp, cond, ev_ref)
    return {
        "hypothesis_id": hid,
        "hypothesis": hyp,
        "status": "pending_test",
        "applicable_conditions": cond,
        "unverified_reason": reason,
        "evidence_ref": ev_ref,
        "provenance_run_id": run_id,
        "carried_forward": False,
    }



def _collect_host_truth_and_certs(
    *,
    run_id: str,
    lane: str,
    task: str,
    state_root: Path,
    state_dir: Path,
    run_path: Path,
    host_dir: Path,
    run_doc: dict[str, Any],
    judge_doc: dict[str, Any],
    darvin_online_receipt_path: Path | None,
    epsilon_dev: float | None,
    extra_audited_script_shas: frozenset[str],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Steps 1-3: Authoritative receipt & ruler verification, deterministic Host CERTS, and G5 allowlists."""
    # Step 1: Authoritative receipt & dual-key semantic ruler verification
    if task == "kaggle":
        receipt = inspect_kaggle_receipts(run_id, state_root=state_root)
    elif task == "darvin":
        eff_darvin_online_path = (
            darvin_online_receipt_path
            if darvin_online_receipt_path is not None
            else discover_protected_darvin_online_receipt(run_id, state_root=state_root)
        )
        receipt = inspect_darvin_receipts(
            run_id,
            state_root=state_root,
            online_receipt_path=eff_darvin_online_path,
        )
    elif task == "rsi_research":
        receipt = inspect_research_receipts(run_id, state_root=state_root)
    else:
        return None, {
            "schema": U_LOCAL_SCHEMA_VERSION,
            "status": "blocked",
            "run_id": run_id,
            "lane": lane,
            "task": task,
            "blocked_reason": f"unsupported_task_kind:{task}",
            "artifacts_written": [],
        }

    ruler_report = backtrack_run_eval_rulers(
        run_id,
        state_root=state_root,
        verify_judge_script_ast=True,
        extra_audited_script_shas=extra_audited_script_shas,
    )
    current_ruler_id = str(ruler_report["current_ruler_id"])
    source_judge_digest = str(ruler_report["current_source_judge_digest"])
    direction, metric_name, min_effect = _extract_direction_and_metric(judge_doc, run_doc)
    external_noise_band = _extract_external_noise_band(judge_doc)
    external_receipt_fp = compute_external_receipt_fingerprint(
        state_dir,
        run_doc,
        judge_doc,
        state_root=state_root,
        lane=lane,
    )
    eps = float(epsilon_dev) if epsilon_dev is not None else min_effect
    effective_threshold = max(min_effect, eps)

    eval_rows_by_id: dict[str, dict[str, Any]] = {}
    raw_eval_docs_by_id: dict[str, dict[str, Any]] = {}
    for erow in ruler_report["rows"]:
        eid = str(erow["eval_id"])
        eval_rows_by_id[eid] = erow
        ep = host_dir / "eval" / f"{eid}.json"
        raw_eval_docs_by_id[eid] = read_json_object(ep) if ep.is_file() and not ep.is_symlink() else {}

    t0_info = run_doc.get("t0") if isinstance(run_doc.get("t0"), dict) else {}
    t0_id = str(t0_info.get("id") or "t0_none")
    t0_ident = t0_info.get("identity") if isinstance(t0_info.get("identity"), dict) else {}
    t0_dev_score = float(t0_info["dev_score"]) if _is_number(t0_info.get("dev_score")) else None
    t0_artifact_sha = str(t0_ident.get("sha256") or "")
    t0_entry_sha = str(t0_ident.get("entry_sha256") or "")

    # Must-Fix #4: Unified admission rule for Host ranking & Pi rank verification!
    eligible_same_ruler_rows = [
        r
        for r in ruler_report["rows"]
        if r["eval_id_verified"]
        and r["state"] == "scored"
        and r["score_finite"]
        and r["delivery_passed"]
        and r["allow_seat_pair"]
        and r.get("ruler_id") == current_ruler_id
    ]
    scored_rows_sorted = sorted(
        eligible_same_ruler_rows,
        key=lambda r: (-float(r["dev_score"]) if direction > 0 else float(r["dev_score"]), r["eval_id"]),
    )
    scored_ranking = {str(r["eval_id"]): idx + 1 for idx, r in enumerate(scored_rows_sorted)}

    # Verified authorized rows for DEV_BRIEF_NEXT.md lineage table (Must-Fix #6)
    brief_verified_rows = [
        r for r in ruler_report["rows"] if r["eval_id_verified"] and r.get("ruler_id") is not None
    ]
    unverified_or_diag_row_count = len(ruler_report["rows"]) - len(brief_verified_rows)

    delivery_passed_count = sum(1 for r in ruler_report["rows"] if r["eval_id_verified"] and r["delivery_passed"])
    summary_counts = {
        "total_eval_rows": int(ruler_report["summary"]["total_eval_rows"]),
        "scored_eligible_count": int(ruler_report["summary"]["scored_eligible_count"]),
        "delivery_passed_count": int(delivery_passed_count),
    }
    cost_summary = _read_cost_summary(run_path, host_dir)
    finish_anchor = _read_finish_anchor(run_path, host_dir, run_doc)

    # Step 2: Deterministic Host CERTS, Host-proven falsifications, & Host-observed pending_test execution failures
    host_certs: list[dict[str, Any]] = []
    falsified_certs: list[dict[str, Any]] = []
    host_unverified_hypotheses: list[dict[str, Any]] = []
    proven_falsifications: set[tuple[str, str]] = set()

    if t0_dev_score is not None:
        c = {
            "cert_id": f"cert-h-{_short_hash(f'{run_id}:t0:dev_score:{t0_dev_score}')}",
            "origin": "host_deterministic",
            "run_id": run_id,
            "lane": lane,
            "claim_kind": "metric_value",
            "ev_ref": "ev:run/t0",
            "entity_id": t0_id,
            "ruler_id": current_ruler_id,
            "field_path": "t0.dev_score",
            "formula_spec": "direct",
            "verified_value": t0_dev_score,
            "falsified_hypothesis_code": None,
        }
        c["statement"] = _render_host_cert_statement(c)
        host_certs.append(c)

    for erow in ruler_report["rows"]:
        eid = str(erow["eval_id"])
        eruler = erow.get("ruler_id")
        if erow["eval_id_verified"] and eruler and erow["state"] == "scored" and erow["score_finite"]:
            dval = float(erow["dev_score"])
            # Must-Fix #3: On Research grade_only/unbound, do NOT emit L2-forbidden eval certs if allow_l2 is False!
            if task != "rsi_research" or receipt.get("allow_l2"):
                c = {
                    "cert_id": f"cert-h-{_short_hash(f'{run_id}:{eid}:dev_score:{dval}')}",
                    "origin": "host_deterministic",
                    "run_id": run_id,
                    "lane": lane,
                    "claim_kind": "metric_value",
                    "ev_ref": f"ev:eval/{eid}",
                    "entity_id": eid,
                    "ruler_id": str(eruler),
                    "field_path": "dev_score",
                    "formula_spec": "direct",
                    "verified_value": dval,
                    "falsified_hypothesis_code": None,
                }
                c["statement"] = _render_host_cert_statement(c)
                host_certs.append(c)

            if t0_dev_score is not None and eid != t0_id and str(eruler) == current_ruler_id:
                improved = (dval - t0_dev_score) if direction > 0 else (t0_dev_score - dval)
                if improved < -effective_threshold:
                    proven_falsifications.add((eid, "below_t0"))
                    fc = {
                        "cert_id": f"cert-f-{_short_hash(f'{run_id}:{eid}:below_t0:{dval}')}",
                        "origin": "host_deterministic",
                        "run_id": run_id,
                        "lane": lane,
                        "claim_kind": "falsified_fact",
                        "ev_ref": f"ev:eval/{eid}",
                        "entity_id": eid,
                        "ruler_id": str(eruler),
                        "field_path": "dev_score",
                        "formula_spec": "diff_vs_t0",
                        "verified_value": dval - t0_dev_score,
                        "falsified_hypothesis_code": "below_t0",
                    }
                    fc["statement"] = _render_host_cert_statement(fc)
                    host_certs.append(fc)
                    falsified_certs.append(fc)

            if not erow["delivery_passed"]:
                proven_falsifications.add((eid, "delivery_failed"))
                fc = {
                    "cert_id": f"cert-f-{_short_hash(f'{run_id}:{eid}:delivery_failed')}",
                    "origin": "host_deterministic",
                    "run_id": run_id,
                    "lane": lane,
                    "claim_kind": "falsified_fact",
                    "ev_ref": f"ev:eval/{eid}",
                    "entity_id": eid,
                    "ruler_id": str(eruler),
                    "field_path": "delivery.delivery_ready",
                    "formula_spec": "direct",
                    "verified_value": False,
                    "falsified_hypothesis_code": "delivery_failed",
                }
                fc["statement"] = _render_host_cert_statement(fc)
                host_certs.append(fc)
                falsified_certs.append(fc)
        elif erow["classification"] == "wrong_ruler_rejected":
            proven_falsifications.add((eid, "wrong_ruler_rejected"))
            fc = {
                "cert_id": f"cert-f-{_short_hash(f'{run_id}:{eid}:wrong_ruler')}",
                "origin": "host_deterministic",
                "run_id": run_id,
                "lane": lane,
                "claim_kind": "falsified_fact",
                "ev_ref": f"ev:eval/{eid}",
                "entity_id": eid,
                "ruler_id": current_ruler_id,
                "field_path": "state",
                "formula_spec": "direct",
                "verified_value": str(erow["state"]),
                "falsified_hypothesis_code": "wrong_ruler_rejected",
            }
            fc["statement"] = _render_host_cert_statement(fc)
            host_certs.append(fc)
            falsified_certs.append(fc)
        else:
            host_uh = _classify_host_unverified_eval_row(
                erow,
                raw_eval_docs_by_id.get(eid) or {},
                run_id=run_id,
                task=task,
                current_ruler_id=current_ruler_id,
            )
            if host_uh is not None:
                host_unverified_hypotheses.append(host_uh)

    host_unverified_hypotheses.sort(key=lambda item: item["hypothesis_id"])

    if task == "kaggle" and (receipt.get("trajectory_receipt") or {}).get("divergences"):
        proven_falsifications.add((run_id, "trajectory_receipt_divergence"))
        fc = {
            "cert_id": f"cert-f-{_short_hash(f'{run_id}:traj_divergence')}",
            "origin": "host_deterministic",
            "run_id": run_id,
            "lane": lane,
            "claim_kind": "falsified_fact",
            "ev_ref": "ev:receipt/official",
            "entity_id": run_id,
            "ruler_id": current_ruler_id,
            "field_path": "receipt.authoritative_ok",
            "formula_spec": "direct",
            "verified_value": bool(receipt.get("authoritative_ok")),
            "falsified_hypothesis_code": "trajectory_receipt_divergence",
        }
        fc["statement"] = _render_host_cert_statement(fc)
        host_certs.append(fc)
        falsified_certs.append(fc)

    # Step 3: Collect authoritative numeric allowlist for G5 (strictly verified values only!)
    allowed_numbers: list[int | float | str] = [
        direction,
        min_effect,
        effective_threshold,
        summary_counts["total_eval_rows"],
        summary_counts["scored_eligible_count"],
        summary_counts["delivery_passed_count"],
        unverified_or_diag_row_count,
        len(falsified_certs),
    ]
    allowed_identifiers: list[str] = [run_id, t0_id, current_ruler_id, source_judge_digest, metric_name]
    if t0_dev_score is not None:
        allowed_numbers.append(t0_dev_score)
    if t0_artifact_sha:
        allowed_identifiers.append(t0_artifact_sha)
    if t0_entry_sha:
        allowed_identifiers.append(t0_entry_sha)
    for erow in brief_verified_rows:
        allowed_identifiers.append(str(erow["eval_id"]))
        if erow.get("provenance_run_id"):
            allowed_identifiers.append(str(erow["provenance_run_id"]))
        if erow.get("ruler_id"):
            allowed_identifiers.append(str(erow["ruler_id"]))
        if erow.get("artifact_sha"):
            allowed_identifiers.append(str(erow["artifact_sha"]))
        if erow["score_finite"]:
            dv = float(erow["dev_score"])
            allowed_numbers.append(dv)
            if t0_dev_score is not None and erow.get("ruler_id") == current_ruler_id:
                allowed_numbers.append(dv - t0_dev_score)
    for fc in falsified_certs:
        allowed_identifiers.append(str(fc["cert_id"]))
        if _is_number(fc.get("verified_value")):
            allowed_numbers.append(float(fc["verified_value"]))
    for huh in host_unverified_hypotheses:
        allowed_identifiers.append(str(huh["hypothesis_id"]))
        allowed_identifiers.append(str(huh["evidence_ref"]))
        evr = str(huh["evidence_ref"])
        if evr.startswith("ev:eval/"):
            allowed_identifiers.append(evr[len("ev:eval/") :])

    kaggle_verified_winner_lb: float | None = None
    if task == "kaggle":
        if receipt.get("authoritative_ok") is True:
            if receipt.get("winner_sha_verified") is True and _is_number(receipt.get("winner_public_lb_score")):
                kaggle_verified_winner_lb = float(receipt["winner_public_lb_score"])
                allowed_numbers.append(kaggle_verified_winner_lb)
            for sub in receipt.get("submissions_checked") or []:
                if (
                    isinstance(sub, dict)
                    and sub.get("artifact_verified") is True
                    and sub.get("phase") in (None, "scored")
                    and _is_number(sub.get("public_score"))
                ):
                    allowed_numbers.append(float(sub["public_score"]))
        if _is_number(receipt.get("winner_dev_score")):
            allowed_numbers.append(float(receipt["winner_dev_score"]))
        allowed_numbers.extend(
            [
                int(receipt.get("seats_verified_count", 0)),
                int(receipt.get("seats_total_count", 0)),
                int(receipt.get("submissions_verified_count", 0)),
                int(receipt.get("submissions_total_count", 0)),
            ]
        )
        if receipt.get("winner_id"):
            allowed_identifiers.append(str(receipt["winner_id"]))
    elif task == "darvin":
        if _is_number(receipt.get("seal_dev_score")):
            allowed_numbers.append(float(receipt["seal_dev_score"]))
        if receipt.get("online_score_verified") is True:
            osc = (receipt.get("online_check") or {}).get("online_score")
            if _is_number(osc):
                allowed_numbers.append(float(osc))
        for cid in receipt.get("seal_refs") or []:
            allowed_identifiers.append(str(cid))
    elif task == "rsi_research":
        if receipt.get("status") == "verified_matched" and receipt.get("allow_l2"):
            if _is_number(receipt.get("raw_score")):
                allowed_numbers.append(float(receipt["raw_score"]))
            if _is_number(receipt.get("normalized_score")):
                allowed_numbers.append(float(receipt["normalized_score"]))
        if receipt.get("seal_primary_ref"):
            allowed_identifiers.append(str(receipt["seal_primary_ref"]))
        if receipt.get("submission_sha256"):
            allowed_identifiers.append(str(receipt["submission_sha256"]))

    return (
        {
            "receipt": receipt,
            "ruler_report": ruler_report,
            "current_ruler_id": current_ruler_id,
            "source_judge_digest": source_judge_digest,
            "direction": direction,
            "metric_name": metric_name,
            "min_effect": min_effect,
            "external_noise_band": external_noise_band,
            "external_receipt_fp": external_receipt_fp,
            "eps": eps,
            "effective_threshold": effective_threshold,
            "eval_rows_by_id": eval_rows_by_id,
            "raw_eval_docs_by_id": raw_eval_docs_by_id,
            "t0_id": t0_id,
            "t0_dev_score": t0_dev_score,
            "t0_artifact_sha": t0_artifact_sha,
            "t0_entry_sha": t0_entry_sha,
            "scored_rows_sorted": scored_rows_sorted,
            "scored_ranking": scored_ranking,
            "brief_verified_rows": brief_verified_rows,
            "unverified_or_diag_row_count": unverified_or_diag_row_count,
            "summary_counts": summary_counts,
            "cost_summary": cost_summary,
            "finish_anchor": finish_anchor,
            "host_certs": host_certs,
            "falsified_certs": falsified_certs,
            "host_unverified_hypotheses": host_unverified_hypotheses,
            "proven_falsifications": proven_falsifications,
            "allowed_numbers": allowed_numbers,
            "allowed_identifiers": allowed_identifiers,
            "kaggle_verified_winner_lb": kaggle_verified_winner_lb,
        },
        None,
    )


def _run_legacy_tech_memory_path(
    *,
    run_id: str,
    lane: str,
    task: str,
    run_path: Path,
    truth: dict[str, Any],
    context: ChainRedactionContext,
    tech_memory_mode: str,
    synthesizer_backend: SynthesizerBackend | None,
    llm_endpoint: str | None,
    llm_model: str | None,
    llm_command_hook: list[str] | None,
    llm_timeout_sec: float,
    llm_max_response_bytes: int,
    all_prior_dirs: list[Path],
    eff_allowed_prior_roots: tuple[Path, ...],
    deny_list_path: Path | None,
    deny_list: LaneDenyList | None,
) -> dict[str, Any]:
    """Quarantined legacy Scheme A technical memory synthesis (Step 4b) and Step 8 non-agent doc renderer."""
    from .note_synthesizer import (
        collect_tech_memory_allowed_identifiers,
        render_tech_memory_markdown_sections,
        render_unverified_hypotheses_markdown_section,
        synthesize_tech_memory,
    )

    receipt = truth["receipt"]
    current_ruler_id = truth["current_ruler_id"]
    direction = truth["direction"]
    min_effect = truth["min_effect"]
    effective_threshold = truth["effective_threshold"]
    eval_rows_by_id = truth["eval_rows_by_id"]
    raw_eval_docs_by_id = truth["raw_eval_docs_by_id"]
    t0_id = truth["t0_id"]
    t0_dev_score = truth["t0_dev_score"]
    scored_rows_sorted = truth["scored_rows_sorted"]
    scored_ranking = truth["scored_ranking"]
    brief_verified_rows = truth["brief_verified_rows"]
    summary_counts = truth["summary_counts"]
    cost_summary = truth["cost_summary"]
    falsified_certs = truth["falsified_certs"]
    host_unverified_hypotheses = truth["host_unverified_hypotheses"]
    proven_falsifications = truth["proven_falsifications"]
    allowed_identifiers = truth["allowed_identifiers"]

    def _tech_mem_proposal_verifier(
        p_idx: int, raw_claim: dict[str, Any]
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        return _evaluate_structured_proposal(
            p_idx,
            raw_claim,
            run_id=run_id,
            lane=lane,
            task=task,
            current_ruler_id=current_ruler_id,
            t0_dev_score=t0_dev_score,
            eval_rows_by_id=eval_rows_by_id,
            raw_eval_docs_by_id=raw_eval_docs_by_id,
            scored_ranking=scored_ranking,
            proven_falsifications=proven_falsifications,
            receipt=receipt,
            cost_summary=cost_summary,
            summary_counts=summary_counts,
        )

    # Must-Fix #3B: Entity-bound numeric allowlist (NEVER expose Candidate A's score inside Candidate B or unbound notes!)
    ruler_constant_numbers: list[int | float | str] = [direction, min_effect, effective_threshold]
    if t0_dev_score is not None:
        ruler_constant_numbers.append(t0_dev_score)
    entity_allowed_numbers: dict[str, list[int | float | str]] = {}
    for erow in brief_verified_rows:
        eid_key = str(erow["eval_id"])
        e_nums: list[int | float | str] = list(ruler_constant_numbers)
        if erow["score_finite"]:
            dv = float(erow["dev_score"])
            e_nums.append(dv)
            if t0_dev_score is not None and erow.get("ruler_id") == current_ruler_id:
                e_nums.append(dv - t0_dev_score)
        if task == "kaggle":
            cand_lb = _lookup_verified_public_lb(receipt, eid_key)
            if cand_lb is not None:
                e_nums.append(cand_lb)
        entity_allowed_numbers[eid_key] = e_nums

    def _tech_mem_number_checker(
        text_val: str,
        extra_idents: Iterable[str],
        entity_ref: str | None = None,
    ) -> list[str]:
        resolved_eid: str | None = None
        if isinstance(entity_ref, str) and entity_ref.strip():
            eref = entity_ref.strip()
            if eref.startswith("ev:eval/"):
                resolved_eid = eref[len("ev:eval/") :]
            elif eref in eval_rows_by_id:
                resolved_eid = eref
        if resolved_eid is not None and resolved_eid in entity_allowed_numbers:
            scoped_numbers: list[int | float | str] = entity_allowed_numbers[resolved_eid]
        else:
            # Unbound note/diff/falsified entry (ev:notes/..., ev:falsified/..., notes_only): ZERO candidate eval scores!
            scoped_numbers = []
        g5_res = verify_brief_g5(
            text_val,
            scoped_numbers,
            allowed_identifiers=[*allowed_identifiers, *list(extra_idents)],
        )
        return list(g5_res["unverified_numbers"])

    host_falsified_eval_ids: set[str] = set()
    for fc in falsified_certs:
        ent_f = fc.get("entity_id")
        if isinstance(ent_f, str) and ent_f.strip():
            host_falsified_eval_ids.add(ent_f.strip())
        evr_f = fc.get("ev_ref")
        if isinstance(evr_f, str) and evr_f.strip().startswith("ev:eval/"):
            host_falsified_eval_ids.add(evr_f.strip()[len("ev:eval/") :])

    def _is_verified_candidate_for_protection(cid: str) -> bool:
        er = eval_rows_by_id.get(cid)
        if not isinstance(er, dict):
            return False
        return bool(
            er.get("eval_id_verified")
            and er.get("state") == "scored"
            and er.get("score_finite")
            and er.get("delivery_passed")
            and er.get("ruler_id") == current_ruler_id
            and cid not in host_falsified_eval_ids
        )

    protected_winner_ids: set[str] = set()
    if t0_id in eval_rows_by_id and t0_id not in host_falsified_eval_ids:
        protected_winner_ids.add(t0_id)
    if task == "kaggle":
        # Critical 3: Protect Kaggle winner_id ONLY when receipt is authoritative AND winner SHA is verified!
        if receipt.get("authoritative_ok") is True and receipt.get("winner_sha_verified") is True:
            w_id = receipt.get("winner_id")
            if isinstance(w_id, str) and w_id.strip() and _is_verified_candidate_for_protection(w_id.strip()):
                protected_winner_ids.add(w_id.strip())
    elif task == "darvin":
        # Critical 3: Protect Darvin seal/online candidates ONLY when local_authority_ok=True AND candidate is Host-verified!
        if receipt.get("local_authority_ok") is True:
            for sr in receipt.get("seal_refs") or []:
                if isinstance(sr, str) and sr.strip() and _is_verified_candidate_for_protection(sr.strip()):
                    protected_winner_ids.add(sr.strip())
            if receipt.get("online_score_verified") is True:
                ov_id = receipt.get("online_verified_candidate_id")
                if isinstance(ov_id, str) and ov_id.strip() and _is_verified_candidate_for_protection(ov_id.strip()):
                    protected_winner_ids.add(ov_id.strip())
    elif task == "rsi_research":
        if receipt.get("status") == "verified_matched" and receipt.get("seal_disk_verified") is True:
            sp_id = receipt.get("seal_primary_ref")
            if isinstance(sp_id, str) and sp_id.strip() and _is_verified_candidate_for_protection(sp_id.strip()):
                protected_winner_ids.add(sp_id.strip())
    if scored_rows_sorted:
        top_row = scored_rows_sorted[0]
        top_eid = str(top_row["eval_id"])
        if top_eid not in host_falsified_eval_ids:
            if t0_dev_score is None:
                protected_winner_ids.add(top_eid)
            else:
                top_gain = (float(top_row["dev_score"]) - t0_dev_score) * (1.0 if direction >= 0 else -1.0)
                if top_gain >= -1e-12:
                    protected_winner_ids.add(top_eid)

    try:
        tech_mem_bundle = synthesize_tech_memory(
            run_id=run_id,
            lane=lane,
            task=task,
            run_path=run_path,
            current_ruler_id=current_ruler_id,
            eval_rows_by_id=eval_rows_by_id,
            falsified_certs=falsified_certs,
            proposal_verifier=_tech_mem_proposal_verifier,
            g5_number_checker=_tech_mem_number_checker,
            mode=tech_memory_mode,
            backend=synthesizer_backend,
            llm_endpoint=llm_endpoint,
            llm_model=llm_model,
            llm_command_hook=llm_command_hook,
            llm_timeout_sec=llm_timeout_sec,
            llm_max_response_bytes=llm_max_response_bytes,
            prior_u_local_dirs=all_prior_dirs,
            allowed_prior_roots=eff_allowed_prior_roots,
            deny_list_path=deny_list_path,
            deny_list=deny_list,
            agent_context=None,
            host_unverified_hypotheses=host_unverified_hypotheses,
            t0_id=t0_id,
            t0_dev_score=t0_dev_score,
            direction=direction,
            protected_winner_ids=protected_winner_ids,
        )
    except Exception:
        # MF #12: Never let notes synthesis crash or block Host u-local delivery!
        tech_mem_bundle = {
            "enabled": False,
            "mode_requested": tech_memory_mode,
            "mode_effective": "fallback_host_only",
            "fallback_used": True,
            "fallback_reason_code": "tech_memory_pipeline_exception_fallback_host_only",
            "tech_memory_doc": None,
            "redacted_inputs": None,
            "context": context,
            "accepted_metric_certs": [],
        }

    tech_memory_doc: dict[str, Any] | None = tech_mem_bundle["tech_memory_doc"]
    extra_idents = collect_tech_memory_allowed_identifiers(tech_memory_doc) if tech_memory_doc is not None else []

    def _build_legacy_renderer(
        *,
        host_only_brief_lines: list[str],
        expected_bindings: dict[str, str],
        allowed_numbers: list[int | float | str],
        decision: dict[str, Any],
        external_receipt_display_for_eval: Callable[[str], str],
    ) -> Callable[[dict[str, Any] | None, list[str]], tuple[str, str, dict[str, Any], dict[str, Any], dict[str, Any]]]:
        is_uncalibrated_or_diverged = decision["is_uncalibrated_or_diverged"]
        local_vs_lb_divergence = decision["local_vs_lb_divergence"]
        public_lb_comparison_status = decision["public_lb_comparison_status"]
        verified_seat_ids_brief = decision["verified_seat_ids_brief"]

        host_only_tree_lines: list[str] = [
            f"# TREE_NEXT（{run_id}）",
            "",
            f"- lane: `{lane}`",
            f"- task: `{task}`",
            f"- ruler: `{current_ruler_id}`",
            f"- root_t0: `{t0_id}` (dev_score=`{_format_num(t0_dev_score) if t0_dev_score is not None else 'none'}`)",
            "",
        ]
        if not is_uncalibrated_or_diverged:
            host_only_tree_lines.append("## 已验证节点")
            for erow in scored_rows_sorted:
                eid = str(erow["eval_id"])
                rank = scored_ranking[eid]
                dv = _format_num(float(erow["dev_score"]))
                host_only_tree_lines.append(
                    f"- rank={rank} `{eid}` dev_score={dv} delivery_ready={str(bool(erow['delivery_passed'])).lower()} "
                    f"artifact_sha=`{erow.get('artifact_sha') or 'none'}`"
                )
            if not scored_rows_sorted:
                host_only_tree_lines.append("- （无已验证评分候选）")
            tree_allowed_numbers: list[int | float | str] = [*allowed_numbers, *list(scored_ranking.values())]
        else:
            if local_vs_lb_divergence:
                tree_nodes_heading = "## 未校准候选记录（存在内外榜分歧，撤除本地名次）"
            elif public_lb_comparison_status == "inconclusive":
                tree_nodes_heading = "## 未校准候选记录（外榜差异在噪声带内：inconclusive，不排定名次）"
            else:
                tree_nodes_heading = "## 未校准候选记录（未通过晋升核验，撤除本地名次）"
            host_only_tree_lines.append(tree_nodes_heading)
            for erow in sorted(scored_rows_sorted, key=lambda r: str(r["eval_id"])):
                eid = str(erow["eval_id"])
                dv = _format_num(float(erow["dev_score"]))
                seat_str = "true" if eid in verified_seat_ids_brief else "false"
                ext_str = external_receipt_display_for_eval(eid)
                host_only_tree_lines.append(
                    f"- `{eid}` local_dev_score={dv} seal_seat={seat_str} external_receipt_score={ext_str} "
                    f"delivery_ready={str(bool(erow['delivery_passed'])).lower()} "
                    f"artifact_sha=`{erow.get('artifact_sha') or 'none'}`"
                )
            if not scored_rows_sorted:
                host_only_tree_lines.append("- （无本地评分候选）")
            tree_allowed_numbers = list(allowed_numbers)

        def _render_and_verify_docs(
            active_tm: dict[str, Any] | None,
            active_idents: list[str],
        ) -> tuple[str, str, dict[str, Any], dict[str, Any], dict[str, Any]]:
            b_lines = list(host_only_brief_lines)
            t_lines = list(host_only_tree_lines)
            # G4: Kaggle read-side consumes TREE_NEXT.md mounted at `/inputs/gen2/TREE.md` (render technical memory once in
            # TREE_NEXT.md and keep DEV_BRIEF_NEXT.md as a thin index pointing to `/inputs/gen2/TREE.md`).
            # Darvin read-side still consumes DEV_BRIEF_NEXT.md, so retain technical memory in DEV_BRIEF_NEXT.md for Darvin!
            if active_tm is not None:
                tm_md = render_tech_memory_markdown_sections(
                    active_tm,
                    uncalibrated_or_diverged=is_uncalibrated_or_diverged,
                )
                t_lines.extend(tm_md)
                if task == "darvin":
                    b_lines.extend(tm_md)
            else:
                uh_md = render_unverified_hypotheses_markdown_section(host_unverified_hypotheses)
                t_lines.extend(uh_md)
                if task == "darvin":
                    b_lines.extend(uh_md)
            if task != "darvin":
                b_lines.extend(
                    [
                        "",
                        "## 技术记忆索引",
                        "- 客观技术改动、累计已证伪死路与待测假设统一汇总于容器内只读挂载 `/inputs/gen2/TREE.md`（不在此重复渲染）。",
                    ]
                )
            b_txt = "\n".join(b_lines) + "\n"
            t_txt = "\n".join(t_lines) + "\n"
            g5_b = verify_brief_g5(
                b_txt, allowed_numbers, allowed_identifiers=active_idents, expected_field_bindings=expected_bindings
            )
            g5_t = verify_brief_g5(t_txt, tree_allowed_numbers, allowed_identifiers=active_idents)
            g2_o = scan_scheme_a_outputs_dual(
                brief_text=b_txt,
                tree_text=t_txt,
                tech_memory_doc=active_tm,
                context=tech_mem_bundle["context"],
            )
            return b_txt, t_txt, g5_b, g5_t, g2_o

        return _render_and_verify_docs

    def _finalize_legacy_docs(
        *,
        host_only_brief_lines: list[str],
        expected_bindings: dict[str, str],
        allowed_numbers: list[int | float | str],
        allowed_identifiers_cur: list[str],
        base_allowed_identifiers: list[str],
        decision: dict[str, Any],
        external_receipt_display_for_eval: Callable[[str], str],
        degraded_reasons: list[str],
    ) -> tuple[str, str, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any] | None, Callable[[dict[str, Any] | None, list[str]], tuple[str, str, dict[str, Any], dict[str, Any], dict[str, Any]]]]:
        active_tm = tech_memory_doc
        renderer = _build_legacy_renderer(
            host_only_brief_lines=host_only_brief_lines,
            expected_bindings=expected_bindings,
            allowed_numbers=allowed_numbers,
            decision=decision,
            external_receipt_display_for_eval=external_receipt_display_for_eval,
        )
        b_txt, t_txt, g5_b, g5_t, g2_o = renderer(active_tm, allowed_identifiers_cur)
        # MF #12: If Scheme A tech memory caused any G5/G2 gate failure, smoothly strip Scheme A & fall back to Host-only!
        if active_tm is not None and not (g5_b["ok"] and g5_t["ok"] and g2_o["ok"]):
            active_tm = None
            tech_mem_bundle["tech_memory_doc"] = None
            tech_mem_bundle["redacted_inputs"] = None
            tech_mem_bundle["fallback_used"] = True
            tech_mem_bundle["fallback_reason_code"] = "scheme_a_output_gate_failed_fallback_host_only"
            tech_mem_bundle["mode_effective"] = "fallback_host_only"
            degraded_reasons.append("scheme_a_output_gate_failed_fallback_host_only")
            b_txt, t_txt, g5_b, g5_t, g2_o = renderer(None, base_allowed_identifiers)
        return b_txt, t_txt, g5_b, g5_t, g2_o, active_tm, renderer

    return {
        "tech_mem_bundle": tech_mem_bundle,
        "tech_memory_doc": tech_memory_doc,
        "extra_allowed_identifiers": extra_idents,
        "finalize_legacy_docs": _finalize_legacy_docs,
    }


def _verify_pi_proposals(
    *,
    proposals: list[StructuredClaimProposal | dict[str, Any]] | None,
    raw_draft_markdown: str | None,
    run_id: str,
    lane: str,
    task: str,
    truth: dict[str, Any],
) -> tuple[list[Any], list[dict[str, Any]], list[dict[str, Any]], list[str], str | None, list[str]]:
    """Step 4: Structured Pi Proposal Verification (Must-Fix #4/#5/#6)."""
    proposal_list = list(proposals or [])
    global_rejection_reasons, draft_only_rejection = _check_global_proposal_contamination(
        proposal_list,
        raw_draft_markdown=raw_draft_markdown,
        allowed_verified_numbers=truth["allowed_numbers"],
        allowed_identifiers=truth["allowed_identifiers"],
        lane=lane,
        run_id=run_id,
    )
    pi_accepted_certs: list[dict[str, Any]] = []
    rejected_claims: list[dict[str, Any]] = []
    degraded_reasons: list[str] = []
    if global_rejection_reasons:
        degraded_reasons.append("global_proposal_contamination")
        for idx in range(len(proposal_list)):
            rejected_claims.append({"proposal_index": idx, "reason_code": "global_proposal_contamination"})
    else:
        for idx, prop in enumerate(proposal_list):
            cert, rej = _evaluate_structured_proposal(
                idx,
                prop,
                run_id=run_id,
                lane=lane,
                task=task,
                current_ruler_id=truth["current_ruler_id"],
                t0_dev_score=truth["t0_dev_score"],
                eval_rows_by_id=truth["eval_rows_by_id"],
                raw_eval_docs_by_id=truth["raw_eval_docs_by_id"],
                scored_ranking=truth["scored_ranking"],
                proven_falsifications=truth["proven_falsifications"],
                receipt=truth["receipt"],
                cost_summary=truth["cost_summary"],
                summary_counts=truth["summary_counts"],
            )
            if cert is not None:
                pi_accepted_certs.append(cert)
            elif rej is not None:
                rejected_claims.append(rej)
        if rejected_claims:
            degraded_reasons.append(f"partial_pi_claims_rejected:{len(rejected_claims)}")
        if draft_only_rejection is not None:
            degraded_reasons.append(draft_only_rejection)
    return proposal_list, pi_accepted_certs, rejected_claims, global_rejection_reasons, draft_only_rejection, degraded_reasons


def _decide_t0_promotion_and_actions(
    *,
    run_id: str,
    lane: str,
    task: str,
    state_root: Path,
    run_path: Path,
    run_doc: dict[str, Any],
    judge_doc: dict[str, Any],
    truth: dict[str, Any],
    tech_mem_bundle: dict[str, Any],
    tech_memory_doc: dict[str, Any] | None,
    all_certs: list[dict[str, Any]],
    base_allowed_identifiers: list[str],
) -> dict[str, Any]:
    """Steps 5-6: Authoritative T0 promotion decision, objective pending_actions[], and generation ledger."""
    receipt = truth["receipt"]
    current_ruler_id = truth["current_ruler_id"]
    direction = truth["direction"]
    external_noise_band = truth["external_noise_band"]
    effective_threshold = truth["effective_threshold"]
    eval_rows_by_id = truth["eval_rows_by_id"]
    t0_id = truth["t0_id"]
    t0_dev_score = truth["t0_dev_score"]
    t0_artifact_sha = truth["t0_artifact_sha"]
    t0_entry_sha = truth["t0_entry_sha"]
    scored_rows_sorted = truth["scored_rows_sorted"]
    finish_anchor = truth["finish_anchor"]
    allowed_numbers = truth["allowed_numbers"]
    allowed_identifiers = truth["allowed_identifiers"]

    # Step 5: Authoritative T0 Promotion Decision (Must-Fix #1, #3, #7)
    examiner_diagnostic: dict[str, Any] | None = None
    promoted_candidate: dict[str, Any] | None = None
    promotion_action = "keep_t0"
    promotion_reason = "no_eligible_candidate_above_threshold"
    prior_t0_lb_match: dict[str, Any] | None = None
    public_lb_comparison_status: str | None = None
    local_vs_lb_divergence = False

    if task == "rsi_research":
        r_status = receipt.get("status")
        if r_status != "verified_matched":
            promotion_action = (
                "blocked_grade_only"
                if r_status in ("grade_only", "invalid_submission_rejected")
                else "blocked_unverified"
            )
            promotion_reason = f"research_receipt_{r_status}"
            # Must-Fix #3: unbound emits ZERO unauthorized scores; grade_only lands ONLY in examiner_diagnostic!
            if receipt.get("allow_examiner_diagnostic") is True:
                examiner_diagnostic = {
                    "status": r_status,
                    "usage_scope": receipt.get("usage_scope"),
                    "t0_promotion_forbidden": True,
                    "l2_export_forbidden": True,
                    "primary_rsi_analysis_forbidden": True,
                    "raw_score": receipt.get("raw_score"),
                    "normalized_score": receipt.get("normalized_score"),
                    "submission_sha256": receipt.get("submission_sha256"),
                    "seal_primary_ref": receipt.get("seal_primary_ref"),
                }
        else:
            seal_ref = receipt.get("seal_primary_ref")
            if isinstance(seal_ref, str) and seal_ref in eval_rows_by_id:
                er = eval_rows_by_id[seal_ref]
                ident = er.get("identity") or {}
                norm_score = receipt.get("normalized_score")
                raw_score = receipt.get("raw_score")
                if (
                    er.get("eval_id_verified")
                    and er.get("delivery_passed")
                    and er.get("ruler_id") == current_ruler_id
                    and _is_number(raw_score)
                    and (norm_score is None or _is_number(norm_score))
                ):
                    promotion_action = "promote"
                    promotion_reason = "research_verified_official_grade_matched_seal_same_ruler"
                    promoted_candidate = {
                        "candidate_id": seal_ref,
                        "dev_score": er.get("dev_score"),
                        "official_raw_score": float(raw_score),
                        "official_normalized_score": float(norm_score) if _is_number(norm_score) else None,
                        "artifact_sha": ident.get("sha256"),
                        "entry_sha256": ident.get("entry_sha256"),
                        "ruler_id": er.get("ruler_id"),
                    }
    elif task == "kaggle":
        # Must-Fix #1 & #7: Strictly match prior T0 verified Public LB from protected `scored` receipts
        # (non-empty exact competition + ZIP vs bundle SHA + current & sibling non-winner records).
        prior_t0_lb_match = _resolve_prior_t0_verified_public_lb(
            run_id=run_id,
            lane=lane,
            state_root=state_root,
            run_doc=run_doc,
            judge_doc=judge_doc,
            current_receipt=receipt,
            t0_artifact_sha=t0_artifact_sha,
            t0_entry_sha=t0_entry_sha,
        )
        prior_t0_lb = float(prior_t0_lb_match["public_lb_score"]) if prior_t0_lb_match is not None else None
        if not receipt.get("authoritative_ok"):
            promotion_action = "blocked_unverified"
            promotion_reason = "kaggle_authoritative_receipt_failed"
            public_lb_comparison_status = "receipt_unverified"
        else:
            winner_id = receipt.get("winner_id")
            verified_seat_ids = {s["candidate_id"] for s in (receipt.get("seats_checked") or []) if s.get("verified")}
            if isinstance(winner_id, str) and winner_id in eval_rows_by_id and winner_id in verified_seat_ids:
                wrow = eval_rows_by_id[winner_id]
                wident = wrow.get("identity") or {}
                wdev = float(wrow["dev_score"]) if wrow.get("score_finite") else None
                wlb = _lookup_verified_public_lb(receipt, winner_id)
                if wlb is not None and receipt.get("winner_sha_verified") is True:
                    delta_lb = (wlb - prior_t0_lb) if prior_t0_lb is not None else None
                    if prior_t0_lb is None:
                        # No verified prior T0 LB baseline -> explicitly mark first_verified_lb_anchor (never claim non-regression!)
                        promotion_action = "promote"
                        promotion_reason = "kaggle_first_verified_public_lb_anchor_no_prior_t0_lb"
                        public_lb_comparison_status = "first_verified_lb_anchor"
                    else:
                        lb_gain = (wlb - prior_t0_lb) if direction > 0 else (prior_t0_lb - wlb)
                        if external_noise_band is not None and abs(lb_gain) <= external_noise_band:
                            local_vs_lb_divergence = False
                            promotion_action = "pending_calibration"
                            promotion_reason = "kaggle_verified_public_lb_within_external_noise_band_inconclusive"
                            public_lb_comparison_status = "inconclusive"
                        elif lb_gain < 0.0:
                            local_vs_lb_divergence = True
                            promotion_action = "pending_calibration"
                            promotion_reason = "kaggle_verified_public_lb_regressed_vs_prior_t0"
                            public_lb_comparison_status = "regressed_vs_prior_t0"
                        else:
                            promotion_action = "promote"
                            promotion_reason = "kaggle_authoritative_closeout_winner_non_regressing_public_lb"
                            public_lb_comparison_status = "non_regressing_vs_prior_t0"
                    promoted_candidate = {
                        "candidate_id": winner_id,
                        "dev_score": wdev,
                        "delta_vs_t0": (wdev - t0_dev_score) if (wdev is not None and t0_dev_score is not None) else None,
                        "public_lb_score": wlb,
                        "public_lb_verified": True,
                        "delta_public_lb_vs_t0": delta_lb,
                        "public_lb_comparison_status": public_lb_comparison_status,
                        "local_vs_lb_divergence": local_vs_lb_divergence,
                        "artifact_sha": wident.get("sha256"),
                        "entry_sha256": wident.get("entry_sha256"),
                        "ruler_id": wrow.get("ruler_id"),
                    }
                else:
                    # No verified Public LB for closeout winner -> pending_calibration (NEVER blindly promote!)
                    promotion_action = "pending_calibration"
                    promotion_reason = "kaggle_winner_missing_verified_public_lb"
                    public_lb_comparison_status = "winner_missing_verified_lb"
                    promoted_candidate = {
                        "candidate_id": winner_id,
                        "dev_score": wdev,
                        "delta_vs_t0": (wdev - t0_dev_score) if (wdev is not None and t0_dev_score is not None) else None,
                        "public_lb_score": None,
                        "public_lb_verified": False,
                        "public_lb_comparison_status": public_lb_comparison_status,
                        "artifact_sha": wident.get("sha256"),
                        "entry_sha256": wident.get("entry_sha256"),
                        "ruler_id": wrow.get("ruler_id"),
                    }
            else:
                public_lb_comparison_status = "winner_unverified_or_absent"
                promotion_action = "pending_calibration"
                promotion_reason = "kaggle_closeout_winner_unverified_or_absent"
    elif task == "darvin":
        if not receipt.get("local_authority_ok"):
            promotion_action = "blocked_unverified"
            promotion_reason = "darvin_local_result_seal_not_verified"
        else:
            seal_refs = list(receipt.get("seal_refs") or [])
            eligible = [r for r in scored_rows_sorted if r["eval_id"] != t0_id]
            # Prefer authoritative RESULT.seal ref if present among eligible rows
            seal_eligible = [r for r in eligible if r["eval_id"] in seal_refs]
            pool = seal_eligible if seal_eligible else eligible
            if pool:
                best = pool[0]
                bscore = float(best["dev_score"])
                delta = (bscore - t0_dev_score) if t0_dev_score is not None else bscore
                gain = delta if direction > 0 else -delta
                if t0_dev_score is None or gain > effective_threshold:
                    ident = best.get("identity") or {}
                    # Must-Fix #7: Bind online score ONLY if online_verified_candidate_id == best["eval_id"]!
                    cand_online_ok = bool(
                        receipt.get("online_score_verified") is True
                        and receipt.get("online_verified_candidate_id") == best["eval_id"]
                    )
                    cand_online_score = (
                        (receipt.get("online_check") or {}).get("online_score") if cand_online_ok else None
                    )
                    promotion_action = "promote" if cand_online_ok else "pending_calibration"
                    promotion_reason = (
                        "darvin_verified_online_and_local_seal_beats_t0"
                        if cand_online_ok
                        else "darvin_local_seal_beats_t0_online_receipt_unverified"
                    )
                    promoted_candidate = {
                        "candidate_id": best["eval_id"],
                        "dev_score": bscore,
                        "delta_vs_t0": delta if t0_dev_score is not None else None,
                        "online_score_verified": cand_online_ok,
                        "online_score": cand_online_score,
                        "artifact_sha": ident.get("sha256"),
                        "entry_sha256": ident.get("entry_sha256"),
                        "ruler_id": best.get("ruler_id"),
                    }

    # Step 6: Objective pending_actions[]
    pending_actions: list[str] = []
    if task == "kaggle" and promotion_action == "pending_calibration":
        pending_actions.append("kaggle_public_lb_calibration_pending")
    if local_vs_lb_divergence:
        pending_actions.append("kaggle_local_vs_lb_divergence_public_lb_regressed")
    if public_lb_comparison_status == "inconclusive":
        pending_actions.append("kaggle_public_lb_delta_within_noise_band_inconclusive")
    if task == "darvin" and not (promoted_candidate and promoted_candidate.get("online_score_verified")):
        pending_actions.append("online_receipt_unverified_offline_local_only")
    if task == "kaggle" and (receipt.get("trajectory_receipt") or {}).get("divergences"):
        pending_actions.append("trajectory_receipt_diverged_from_authoritative_seal")
    if task == "rsi_research" and receipt.get("status") != "verified_matched":
        pending_actions.append(f"research_receipt_status_{receipt.get('status')}_examiner_diagnostic_only")
    if finish_anchor is not None:
        pending_actions.append("diagnostic_finish_anchor_recorded_not_rm_eligible")

    generation_ledger = extract_per_generation_facts(
        run_path,
        context=tech_mem_bundle["context"],
        eval_rows_by_id=eval_rows_by_id,
        certs=all_certs,
        expected_run_id=run_id,
    )
    if generation_ledger.get("incomplete"):
        pending_actions.append("parent_session_generations_incomplete")
    write_generation_ledger = bool(
        generation_ledger["generation_count"] > 0
        or generation_ledger["session_index_present"]
        or generation_ledger["incomplete"]
    )
    show_generation_section = bool(
        generation_ledger["session_index_present"]
        or generation_ledger["generation_count"] > 1
        or generation_ledger["incomplete"]
    )
    if show_generation_section:
        allowed_numbers.extend(
            [
                float(generation_ledger["generation_count"]),
                float(generation_ledger["total_lines_read"]),
                float(generation_ledger["total_records_read"]),
            ]
        )
        for g_row in generation_ledger["generations"]:
            allowed_numbers.extend(
                [
                    float(g_row["generation"]),
                    float(g_row["actual_records"]),
                    float(len(g_row["authoritative_eval_refs"])),
                    float(len(g_row["redacted_failures"])),
                    float(len(g_row["redacted_outcomes"])),
                ]
            )
            if g_row.get("first_global_line") is not None:
                allowed_numbers.append(float(g_row["first_global_line"]))
            if g_row.get("last_global_line") is not None:
                allowed_numbers.append(float(g_row["last_global_line"]))
            if g_row.get("session_id"):
                allowed_identifiers.append(str(g_row["session_id"]))
                base_allowed_identifiers.append(str(g_row["session_id"]))

    if prior_t0_lb_match is not None and _is_number(prior_t0_lb_match.get("public_lb_score")):
        allowed_numbers.append(float(prior_t0_lb_match["public_lb_score"]))
    if external_noise_band is not None:
        allowed_numbers.append(float(external_noise_band))

    is_uncalibrated_or_diverged = bool(local_vs_lb_divergence or promotion_action != "promote")
    if tech_memory_doc is not None:
        for mc in tech_memory_doc.get("mechanism_changes") or []:
            for cl in mc.get("metric_claims") or []:
                ck = str(cl.get("claim_kind") or "")
                fs = str(cl.get("formula_spec") or "")
                if is_uncalibrated_or_diverged and (
                    ck in ("rank", "delta_vs_t0", "pct_delta_vs_t0")
                    or fs in ("rank_among_scored", "diff_vs_t0", "pct_diff_vs_t0", "diff_candidates")
                ):
                    continue
                if _is_number(cl.get("verified_value")):
                    allowed_numbers.append(float(cl["verified_value"]))
    if task == "kaggle":
        verified_seat_ids_brief: set[str] = (
            {
                str(s["candidate_id"])
                for s in (receipt.get("seats_checked") or [])
                if isinstance(s, dict) and s.get("verified") is True and s.get("candidate_id")
            }
            if receipt.get("authoritative_ok") is True
            else set()
        )
    elif task == "darvin":
        verified_seat_ids_brief = {str(cid) for cid in (receipt.get("seal_refs") or []) if cid}
    elif task == "rsi_research":
        sp_ref = receipt.get("seal_primary_ref")
        verified_seat_ids_brief = (
            {str(sp_ref)} if receipt.get("status") == "verified_matched" and isinstance(sp_ref, str) and sp_ref else set()
        )
    else:
        verified_seat_ids_brief = set()

    return {
        "examiner_diagnostic": examiner_diagnostic,
        "promoted_candidate": promoted_candidate,
        "promotion_action": promotion_action,
        "promotion_reason": promotion_reason,
        "prior_t0_lb_match": prior_t0_lb_match,
        "public_lb_comparison_status": public_lb_comparison_status,
        "local_vs_lb_divergence": local_vs_lb_divergence,
        "pending_actions": pending_actions,
        "generation_ledger": generation_ledger,
        "write_generation_ledger": write_generation_ledger,
        "show_generation_section": show_generation_section,
        "is_uncalibrated_or_diverged": is_uncalibrated_or_diverged,
        "verified_seat_ids_brief": verified_seat_ids_brief,
    }


def _render_dev_brief_next(
    *,
    run_id: str,
    lane: str,
    task: str,
    truth: dict[str, Any],
    decision: dict[str, Any],
) -> tuple[list[str], dict[str, str], Callable[[str], str]]:
    """Step 7: Render purely objective Host DEV_BRIEF_NEXT.md lines and expected G5 field bindings."""
    receipt = truth["receipt"]
    current_ruler_id = truth["current_ruler_id"]
    source_judge_digest = truth["source_judge_digest"]
    direction = truth["direction"]
    metric_name = truth["metric_name"]
    effective_threshold = truth["effective_threshold"]
    t0_id = truth["t0_id"]
    t0_dev_score = truth["t0_dev_score"]
    t0_artifact_sha = truth["t0_artifact_sha"]
    t0_entry_sha = truth["t0_entry_sha"]
    brief_verified_rows = truth["brief_verified_rows"]
    unverified_or_diag_row_count = truth["unverified_or_diag_row_count"]
    summary_counts = truth["summary_counts"]
    falsified_certs = truth["falsified_certs"]
    kaggle_verified_winner_lb = truth["kaggle_verified_winner_lb"]

    promotion_action = decision["promotion_action"]
    promotion_reason = decision["promotion_reason"]
    prior_t0_lb_match = decision["prior_t0_lb_match"]
    public_lb_comparison_status = decision["public_lb_comparison_status"]
    local_vs_lb_divergence = decision["local_vs_lb_divergence"]
    pending_actions = decision["pending_actions"]
    generation_ledger = decision["generation_ledger"]
    show_generation_section = decision["show_generation_section"]
    is_uncalibrated_or_diverged = decision["is_uncalibrated_or_diverged"]
    verified_seat_ids_brief = decision["verified_seat_ids_brief"]

    def _external_receipt_display_for_eval(eid: str) -> str:
        if task == "kaggle":
            lb_val = _lookup_verified_public_lb(receipt, eid)
            if (
                lb_val is None
                and eid == t0_id
                and prior_t0_lb_match is not None
                and _is_number(prior_t0_lb_match.get("public_lb_score"))
            ):
                lb_val = float(prior_t0_lb_match["public_lb_score"])
            if lb_val is not None:
                return _format_num(lb_val)
            if eid in verified_seat_ids_brief or eid == receipt.get("winner_id"):
                return "unverified_pending"
            return "none"
        if task == "darvin":
            if (
                receipt.get("online_score_verified") is True
                and receipt.get("online_verified_candidate_id") == eid
                and _is_number((receipt.get("online_check") or {}).get("online_score"))
            ):
                return _format_num(float(receipt["online_check"]["online_score"]))
            return "unverified_pending" if eid in verified_seat_ids_brief else "none"
        return "none"

    expected_bindings: dict[str, str] = {
        "direction": str(direction),
        "effective_threshold": _format_num(effective_threshold),
        "t0_dev_score": _format_num(t0_dev_score) if t0_dev_score is not None else "none",
        "total_eval_rows": str(summary_counts["total_eval_rows"]),
        "scored_eligible_count": str(summary_counts["scored_eligible_count"]),
        "delivery_passed_count": str(summary_counts["delivery_passed_count"]),
        "unverified_or_diagnostic_rows": str(unverified_or_diag_row_count),
        "falsified_fact_count": str(len(falsified_certs)),
    }

    brief_lines: list[str] = [
        "# 上轮宿主机权威结算单",
        "",
        "附加交接事实，不覆盖任务包 `DEV_BRIEF.md`。",
        "",
        "## 锚点与标尺身份",
        f"- run_id: `{run_id}`",
        f"- lane: `{lane}`",
        f"- task: `{task}`",
        f"- metric: `{metric_name}`",
        f"- direction: `{direction}`",
        f"- effective_threshold: `{_format_num(effective_threshold)}`",
        f"- semantic_ruler_id: `{current_ruler_id}`",
        f"- source_judge_digest: `{source_judge_digest}`",
        f"- t0_id: `{t0_id}`",
        f"- t0_artifact_sha: `{t0_artifact_sha or 'none'}`",
        f"- t0_entry_sha256: `{t0_entry_sha or 'none'}`",
        f"- t0_dev_score: `{expected_bindings['t0_dev_score']}`",
        "",
    ]

    if not is_uncalibrated_or_diverged:
        brief_lines.extend(
            [
                "## 已验证评测谱系",
                f"- total_eval_rows: `{summary_counts['total_eval_rows']}`",
                f"- scored_eligible_count: `{summary_counts['scored_eligible_count']}`",
                f"- delivery_passed_count: `{summary_counts['delivery_passed_count']}`",
                f"- unverified_or_diagnostic_rows: `{unverified_or_diag_row_count}`",
                "",
                "| eval_id | state | dev_score | delta_vs_t0 | delivery_ready | provenance_run_id |",
                "| --- | --- | ---: | ---: | --- | --- |",
            ]
        )
        for erow in brief_verified_rows:
            eid = str(erow["eval_id"])
            st = str(erow["state"])
            dstr = _format_num(float(erow["dev_score"])) if erow["score_finite"] else "none"
            if erow["score_finite"] and t0_dev_score is not None and erow.get("ruler_id") == current_ruler_id:
                delt_str = _format_signed_num(float(erow["dev_score"]) - t0_dev_score)
            else:
                delt_str = "none"
            deliv_str = "true" if erow["delivery_passed"] else "false"
            prov_str = str(erow.get("provenance_run_id") or "unverified")
            brief_lines.append(f"| `{eid}` | `{st}` | {dstr} | {delt_str} | `{deliv_str}` | `{prov_str}` |")
    else:
        if local_vs_lb_divergence:
            eval_heading = "## 未校准本地评测记录（存在内外榜分歧）"
            cal_status = "diverged_local_vs_external"
        elif public_lb_comparison_status == "inconclusive":
            eval_heading = "## 未校准本地评测记录（外榜差异在噪声带内：inconclusive）"
            cal_status = "inconclusive"
        else:
            eval_heading = "## 未校准本地评测记录（未通过晋升核验）"
            cal_status = "uncalibrated_not_promoted"

        brief_lines.extend(
            [
                eval_heading,
                f"- calibration_status: `{cal_status}`",
                f"- total_eval_rows: `{summary_counts['total_eval_rows']}`",
                f"- scored_eligible_count: `{summary_counts['scored_eligible_count']}`",
                f"- delivery_passed_count: `{summary_counts['delivery_passed_count']}`",
                f"- unverified_or_diagnostic_rows: `{unverified_or_diag_row_count}`",
                "",
                "| eval_id | state | local_dev_score | seal_seat | external_receipt_score | delivery_ready | provenance_run_id |",
                "| --- | --- | ---: | --- | ---: | --- | --- |",
            ]
        )
        for erow in sorted(brief_verified_rows, key=lambda r: str(r["eval_id"])):
            eid = str(erow["eval_id"])
            st = str(erow["state"])
            dstr = _format_num(float(erow["dev_score"])) if erow["score_finite"] else "none"
            seat_str = "true" if eid in verified_seat_ids_brief else "false"
            ext_str = _external_receipt_display_for_eval(eid)
            deliv_str = "true" if erow["delivery_passed"] else "false"
            prov_str = str(erow.get("provenance_run_id") or "unverified")
            brief_lines.append(
                f"| `{eid}` | `{st}` | {dstr} | `{seat_str}` | `{ext_str}` | `{deliv_str}` | `{prov_str}` |"
            )

    brief_lines.extend(["", "## 交付与封箱状态"])
    if task == "kaggle":
        wlb_str = _format_num(kaggle_verified_winner_lb) if kaggle_verified_winner_lb is not None else "unverified_pending"
        if not is_uncalibrated_or_diverged:
            expected_bindings["winner_public_lb_score"] = wlb_str
            brief_lines.extend(
                [
                    f"- authoritative_ok: `{str(bool(receipt.get('authoritative_ok'))).lower()}`",
                    f"- seats_verified: `{receipt.get('seats_verified_count', 0)}` / `{receipt.get('seats_total_count', 0)}`",
                    f"- submissions_verified: `{receipt.get('submissions_verified_count', 0)}` / `{receipt.get('submissions_total_count', 0)}`",
                    f"- winner_id: `{receipt.get('winner_id') or 'none'}`",
                    f"- winner_public_lb_score: `{wlb_str}`",
                ]
            )
        else:
            prior_lb_str = (
                _format_num(float(prior_t0_lb_match["public_lb_score"]))
                if prior_t0_lb_match is not None and _is_number(prior_t0_lb_match.get("public_lb_score"))
                else "none"
            )
            expected_bindings["closeout_external_lb_score"] = wlb_str
            brief_lines.extend(
                [
                    f"- authoritative_ok: `{str(bool(receipt.get('authoritative_ok'))).lower()}`",
                    f"- seats_verified: `{receipt.get('seats_verified_count', 0)}` / `{receipt.get('seats_total_count', 0)}`",
                    f"- submissions_verified: `{receipt.get('submissions_verified_count', 0)}` / `{receipt.get('submissions_total_count', 0)}`",
                    f"- closeout_candidate_id: `{receipt.get('winner_id') or 'none'}`",
                    f"- closeout_external_lb_score: `{wlb_str}`",
                    f"- prior_t0_external_lb_score: `{prior_lb_str}`",
                    f"- external_lb_comparison_status: `{public_lb_comparison_status or 'uncalibrated'}`",
                ]
            )
    elif task == "darvin":
        sdev_str = _format_num(float(receipt["seal_dev_score"])) if _is_number(receipt.get("seal_dev_score")) else "none"
        expected_bindings["seal_dev_score"] = sdev_str
        brief_lines.extend(
            [
                f"- local_authority_ok: `{str(bool(receipt.get('local_authority_ok'))).lower()}`",
                f"- local_selection_authority: `{receipt.get('local_selection_authority')}`",
                f"- seal_dev_score: `{sdev_str}`",
                f"- online_score_verified: `{str(bool(receipt.get('online_score_verified'))).lower()}`",
            ]
        )
    elif task == "rsi_research":
        brief_lines.extend(
            [
                f"- receipt_status: `{receipt.get('status')}`",
                f"- allow_l2: `{str(bool(receipt.get('allow_l2'))).lower()}`",
                f"- allow_seat_pair: `{str(bool(receipt.get('allow_seat_pair'))).lower()}`",
                f"- allow_primary_rsi_analysis: `{str(bool(receipt.get('allow_primary_rsi_analysis'))).lower()}`",
                "- allow_live_export: `false`",
            ]
        )
        if receipt.get("status") == "verified_matched" and receipt.get("allow_l2"):
            if _is_number(receipt.get("raw_score")):
                rs = _format_num(float(receipt["raw_score"]))
                expected_bindings["official_grade_raw_score"] = rs
                brief_lines.append(f"- official_grade_raw_score: `{rs}`")
            if _is_number(receipt.get("normalized_score")):
                ns = _format_num(float(receipt["normalized_score"]))
                expected_bindings["official_grade_normalized_score"] = ns
                brief_lines.append(f"- official_grade_normalized_score: `{ns}`")

    brief_lines.extend(
        [
            "",
            "## 宿主已证伪事实（绑定 CERTS）",
            f"- falsified_fact_count: `{len(falsified_certs)}`",
        ]
    )
    if falsified_certs:
        for fc in falsified_certs:
            val_repr = (
                _format_signed_num(float(fc["verified_value"]))
                if _is_number(fc["verified_value"])
                else str(fc["verified_value"])
            )
            brief_lines.append(
                f"- `{fc['cert_id']}`: code=`{fc['falsified_hypothesis_code']}`, entity=`{fc['entity_id']}`, value=`{val_repr}`"
            )
    else:
        brief_lines.append("- none")

    brief_lines.extend(["", "## 待处理事项"])
    if pending_actions:
        for pa in pending_actions:
            brief_lines.append(f"- `{pa}`")
    else:
        brief_lines.append("- none")

    brief_lines.extend(
        [
            "",
            "## 客观约束",
            f"- t0_promotion_action: `{promotion_action}`",
            f"- t0_promotion_reason: `{promotion_reason}`",
            "- lane_isolation: `strict_physical_separation`",
        ]
    )
    if show_generation_section:
        brief_lines.extend(
            [
                "",
                "## 多代轨迹覆盖摘要",
                f"- source_kind: `{generation_ledger['source_kind']}`",
                f"- generation_count: `{generation_ledger['generation_count']}`",
                f"- total_lines_read: `{generation_ledger['total_lines_read']}`",
                f"- incomplete: `{str(bool(generation_ledger['incomplete'])).lower()}`",
            ]
        )
        if generation_ledger["missing_generations"]:
            mg_str = ", ".join(str(g) for g in generation_ledger["missing_generations"])
            brief_lines.append(f"- missing_generations: `{mg_str}`")
        for g_row in generation_ledger["generations"]:
            eval_cnt = len(g_row["authoritative_eval_refs"])
            fail_cnt = len(g_row["redacted_failures"])
            out_cnt = len(g_row["redacted_outcomes"])
            ev_ids = ", ".join(r["eval_id"] for r in g_row["authoritative_eval_refs"][:4]) or "none"
            brief_lines.append(
                f"- gen `{g_row['generation']}` session=`{g_row['session_id']}` missing=`{str(bool(g_row['missing'])).lower()}` "
                f"records=`{g_row['actual_records']}` eval_refs=`{eval_cnt}` failures=`{fail_cnt}` outcomes=`{out_cnt}` refs=`{ev_ids}`"
            )
    return brief_lines, expected_bindings, _external_receipt_display_for_eval


def _stage_and_publish_u_local(
    *,
    run_id: str,
    lane: str,
    task: str,
    state_root: Path,
    run_path: Path,
    run_doc: dict[str, Any],
    output_dir: Path,
    agent_mode: bool,
    tech_memory_mode: str,
    agent_timeout_sec: float,
    all_prior_dirs: list[Path],
    eff_allowed_prior_roots: tuple[Path, ...],
    save_assets: bool | None,
    explicit_prior_mode: bool,
    frozen_tree_path: Path | None,
    frozen_memory_manifest_path: Path | None,
    attempt_id: str | None,
    arm_gate_result: dict[str, Any] | None,
    truth: dict[str, Any],
    decision: dict[str, Any],
    proposal_list: list[Any],
    pi_accepted_certs: list[dict[str, Any]],
    rejected_claims: list[dict[str, Any]],
    global_rejection_reasons: list[str],
    draft_only_rejection: str | None,
    degraded_reasons: list[str],
    base_certs: list[dict[str, Any]],
    all_certs: list[dict[str, Any]],
    base_allowed_identifiers: list[str],
    tech_mem_bundle: dict[str, Any],
    tech_memory_doc: dict[str, Any] | None,
    brief_text: str,
    tree_text: str,
    g5_check: dict[str, Any],
    tree_g5_check: dict[str, Any],
    g2_output_scan: dict[str, Any],
    legacy_render_and_verify: Callable[[dict[str, Any] | None, list[str]], tuple[str, str, dict[str, Any], dict[str, Any], dict[str, Any]]] | None,
) -> dict[str, Any]:
    """Steps 9-10: Build JSON artifacts, stage atomically, run agent/legacy finalization, G2 scan, and publish."""
    receipt = truth["receipt"]
    ruler_report = truth["ruler_report"]
    current_ruler_id = truth["current_ruler_id"]
    source_judge_digest = truth["source_judge_digest"]
    direction = truth["direction"]
    metric_name = truth["metric_name"]
    min_effect = truth["min_effect"]
    external_noise_band = truth["external_noise_band"]
    external_receipt_fp = truth["external_receipt_fp"]
    eps = truth["eps"]
    effective_threshold = truth["effective_threshold"]
    t0_id = truth["t0_id"]
    t0_dev_score = truth["t0_dev_score"]
    t0_artifact_sha = truth["t0_artifact_sha"]
    t0_entry_sha = truth["t0_entry_sha"]
    finish_anchor = truth["finish_anchor"]
    host_certs = truth["host_certs"]
    falsified_certs = truth["falsified_certs"]
    host_unverified_hypotheses = truth["host_unverified_hypotheses"]

    examiner_diagnostic = decision["examiner_diagnostic"]
    promoted_candidate = decision["promoted_candidate"]
    promotion_action = decision["promotion_action"]
    promotion_reason = decision["promotion_reason"]
    prior_t0_lb_match = decision["prior_t0_lb_match"]
    public_lb_comparison_status = decision["public_lb_comparison_status"]
    local_vs_lb_divergence = decision["local_vs_lb_divergence"]
    generation_ledger = decision["generation_ledger"]
    write_generation_ledger = decision["write_generation_ledger"]

    degraded_reason = ";".join(degraded_reasons) if degraded_reasons else None

    # Step 9: Build JSON artifacts
    t0_promotion_doc: dict[str, Any] = {
        "schema": T0_PROMOTION_SCHEMA_VERSION,
        "computed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_id": run_id,
        "lane": lane,
        "task": task,
        "action": promotion_action,
        "reason": promotion_reason,
        "metric": metric_name,
        "direction": direction,
        "min_effect": min_effect,
        "epsilon_dev": eps,
        "effective_threshold": effective_threshold,
        "external_noise_band": external_noise_band,
        "semantic_ruler_id": current_ruler_id,
        "source_judge_digest": source_judge_digest,
        "prior_t0": {
            "id": t0_id,
            "dev_score": t0_dev_score,
            "public_lb_score": prior_t0_lb_match["public_lb_score"] if prior_t0_lb_match else None,
            "public_lb_source_run_id": prior_t0_lb_match["source_run_id"] if prior_t0_lb_match else None,
            "public_lb_candidate_id": prior_t0_lb_match["candidate_id"] if prior_t0_lb_match else None,
            "public_lb_submission_id": prior_t0_lb_match["submission_id"] if prior_t0_lb_match else None,
            "public_lb_match_kind": prior_t0_lb_match["match_kind"] if prior_t0_lb_match else None,
            "artifact_sha": t0_artifact_sha or None,
            "entry_sha256": t0_entry_sha or None,
        },
        "public_lb_comparison_status": public_lb_comparison_status,
        "local_vs_lb_divergence": local_vs_lb_divergence,
        "promoted_candidate": promoted_candidate,
        "allow_live_export": False if lane == "research_dev" else True,
        "examiner_diagnostic": examiner_diagnostic,
    }

    reusable_assets: list[dict[str, Any]] = []
    promoted_candidate_id = (
        str(promoted_candidate.get("candidate_id"))
        if promotion_action == "promote" and isinstance(promoted_candidate, dict) and promoted_candidate.get("candidate_id")
        else None
    )
    for erow in ruler_report["rows"]:
        if not (erow["eval_id_verified"] and erow["delivery_passed"] and erow["state"] == "scored" and erow.get("allow_l2")):
            continue
        ident = erow.get("identity") if isinstance(erow.get("identity"), dict) else {}
        is_promoted = bool(promotion_action == "promote" and promoted_candidate_id is not None and erow["eval_id"] == promoted_candidate_id)
        reusable_assets.append(
            {
                "candidate_id": erow["eval_id"],
                "run_id": run_id,
                "lane": lane,
                "task": task,
                "kind": ident.get("kind"),
                "entry": ident.get("entry"),
                "artifact_sha": ident.get("sha256"),
                "entry_sha256": ident.get("entry_sha256"),
                "ruler_id": erow.get("ruler_id"),
                "dev_score": erow.get("dev_score"),
                "allow_l2": bool(erow.get("allow_l2")),
                "allow_live_export": False if (lane == "research_dev" or task in UNSUPPORTED_MEMORY_TASKS) else True,
                "is_promoted_t0": is_promoted,
                "promotion_verified": is_promoted,
                "promotion_action": promotion_action,
                "selection_role": "promoted_t0" if is_promoted else "verified_candidate_only",
            }
        )

    is_supported_live_assets = bool(lane == "live" and task not in UNSUPPORTED_MEMORY_TASKS)
    if save_assets is False:
        save_assets_enabled = False
        selectable_for_next_run = False
        assets_disabled_reason: str | None = "save_assets_disabled"
        published_assets: list[dict[str, Any]] = []
        unselected_candidate_count = len(reusable_assets)
    elif not is_supported_live_assets:
        save_assets_enabled = False
        selectable_for_next_run = False
        assets_disabled_reason = "unsupported_lane_or_task"
        published_assets = reusable_assets
        unselected_candidate_count = 0
    else:
        save_assets_enabled = True
        selectable_for_next_run = True
        assets_disabled_reason = None
        published_assets = reusable_assets
        unselected_candidate_count = 0

    reusable_manifest_doc: dict[str, Any] = {
        "schema": REUSABLE_ASSETS_SCHEMA_VERSION,
        "manifest_role": "candidate_index_only",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_id": run_id,
        "attempt_id": attempt_id,
        "lane": lane,
        "task": task,
        "semantic_ruler_id": current_ruler_id,
        "allow_live_export": False if not is_supported_live_assets else True,
        "save_assets_enabled": save_assets_enabled,
        "selectable_for_next_run": selectable_for_next_run,
        "disabled_reason": assets_disabled_reason,
        "unselected_candidate_count": unselected_candidate_count,
        "asset_count": len(published_assets),
        "assets": published_assets,
    }

    status_str = "degraded" if degraded_reason is not None else "ok"
    artifacts_written = [
        "T0_PROMOTION.json",
        "CERTS.jsonl",
        "TREE_NEXT.md",
        "DEV_BRIEF_NEXT.md",
        "REUSABLE_ASSETS_MANIFEST.json",
        "U_REPORT.json",
    ]
    if write_generation_ledger:
        artifacts_written.append("GENERATION_LEDGER.json")
    if tech_memory_doc is not None:
        artifacts_written.extend(["TECH_MEMORY.json", "readonly_notes_bundle"])
    finish_anchor_doc: dict[str, Any] | None = None
    if finish_anchor is not None:
        artifacts_written.append("DIAGNOSTIC_FINISH_ANCHOR.json")
        finish_anchor_doc = {
            "schema": DIAGNOSTIC_FINISH_ANCHOR_SCHEMA_VERSION,
            "run_id": run_id,
            "lane": lane,
            "task": task,
            "rm_eligible": False,
            "diagnostic_only": True,
            "semantic_ruler_id": current_ruler_id,
            "finish_denied_count": run_doc.get("finish_denied_count"),
            "first_finish_denied_at": run_doc.get("first_finish_denied_at"),
            "anchor": finish_anchor,
        }

    u_report_doc: dict[str, Any] = {
        "schema": U_LOCAL_SCHEMA_VERSION,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": status_str,
        "run_id": run_id,
        "lane": lane,
        "task": task,
        "degraded_reason": degraded_reason,
        "blocked_reason": None,
        "semantic_ruler_id": current_ruler_id,
        "source_judge_digest": source_judge_digest,
        "research_arm_gate": arm_gate_result,
        "examiner_diagnostic": examiner_diagnostic,
        "receipt_audit": {
            "repo_kind": receipt.get("repo_kind"),
            "authoritative_ok": receipt.get("authoritative_ok"),
            "local_authority_ok": receipt.get("local_authority_ok"),
            "online_score_verified": receipt.get("online_score_verified"),
            "online_verified_candidate_id": receipt.get("online_verified_candidate_id"),
            "research_status": receipt.get("status") if task == "rsi_research" else None,
            "allow_l2": receipt.get("allow_l2") if task == "rsi_research" else True,
            "allow_seat_pair": receipt.get("allow_seat_pair") if task == "rsi_research" else True,
            "allow_primary_rsi_analysis": receipt.get("allow_primary_rsi_analysis") if task == "rsi_research" else True,
            "allow_examiner_diagnostic": receipt.get("allow_examiner_diagnostic") if task == "rsi_research" else True,
        },
        "ruler_audit_summary": ruler_report["summary"],
        "claims_summary": {
            "host_deterministic_certs": len(host_certs),
            "falsified_fact_certs": len(falsified_certs),
            "pi_submitted": len(proposal_list),
            "pi_accepted_certs": len(pi_accepted_certs),
            "pi_rejected_count": len(rejected_claims),
            "rejected_claims": rejected_claims,
            "global_rejection_reasons": global_rejection_reasons,
            "draft_only_rejection": draft_only_rejection,
            "total_certs": len(all_certs),
        },
        "g5_verification": _sanitize_g5_report_for_output(g5_check),
        "tree_g5_verification": _sanitize_g5_report_for_output(tree_g5_check),
        "g2_dual_scan_verification": g2_output_scan,
        "tech_memory_summary": (
            {
                "enabled": True,
                "mode_requested": tech_memory_doc["mode_requested"],
                "mode_effective": tech_memory_doc["mode_effective"],
                "fallback_used": tech_memory_doc["fallback_used"],
                "fallback_reason_code": tech_memory_doc["fallback_reason_code"],
                "falsified_md_present": tech_memory_doc["falsified_md_present"],
                "falsified_md_source": tech_memory_doc["falsified_md_source"],
                "mechanism_change_count": tech_memory_doc["mechanism_change_count"],
                "falsified_dead_end_count": tech_memory_doc["falsified_dead_end_count"],
                "carried_forward_dead_end_count": tech_memory_doc["carried_forward_dead_end_count"],
                "unverified_hypothesis_count": tech_memory_doc["unverified_hypothesis_count"],
                "carried_forward_unverified_count": tech_memory_doc["carried_forward_unverified_count"],
                "rejected_entry_count": tech_memory_doc["rejected_entry_count"],
                "prior_sources_loaded": tech_memory_doc["prior_sources_loaded"],
                "diagnostics": tech_memory_doc["diagnostics"],
            }
            if tech_memory_doc is not None
            else {
                "enabled": False,
                "mode_requested": tech_memory_mode,
                "mode_effective": tech_mem_bundle.get("mode_effective", "off"),
                "fallback_used": bool(tech_mem_bundle.get("fallback_used", False)),
                "fallback_reason_code": tech_mem_bundle.get("fallback_reason_code"),
                "unverified_hypothesis_count": len(host_unverified_hypotheses),
            }
        ),
        "unverified_hypothesis_count": (
            tech_memory_doc["unverified_hypothesis_count"]
            if tech_memory_doc is not None
            else len(host_unverified_hypotheses)
        ),
        "readonly_notes_bundle_summary": None,
        "t0_promotion_action": promotion_action,
        "t0_promotion_reason": promotion_reason,
        "public_lb_comparison_status": public_lb_comparison_status,
        "local_vs_lb_divergence": local_vs_lb_divergence,
        "external_receipt_digest": external_receipt_fp["digest"],
        "finish_anchor_diagnostic_written": finish_anchor_doc is not None,
        "attempt_id": attempt_id,
        "explicit_prior_mode": bool(explicit_prior_mode),
        "frozen_memory_manifest_present": bool(
            frozen_memory_manifest_path is not None
            and Path(frozen_memory_manifest_path).is_file()
            and not Path(frozen_memory_manifest_path).is_symlink()
        ),
        "frozen_memory_manifest_sha256": (
            sha256_file(Path(frozen_memory_manifest_path))
            if (
                frozen_memory_manifest_path is not None
                and Path(frozen_memory_manifest_path).is_file()
                and not Path(frozen_memory_manifest_path).is_symlink()
            )
            else None
        ),
        "save_assets_enabled": save_assets_enabled,
        "selectable_for_next_run": selectable_for_next_run,
        "generation_coverage": {
            "source_kind": generation_ledger["source_kind"],
            "session_index_present": generation_ledger["session_index_present"],
            "generation_count": generation_ledger["generation_count"],
            "total_lines_read": generation_ledger["total_lines_read"],
            "total_records_read": generation_ledger["total_records_read"],
            "incomplete": generation_ledger["incomplete"],
            "missing_generations": generation_ledger["missing_generations"],
            "anomalies": generation_ledger["anomalies"],
            "ledger_written": write_generation_ledger,
        },
        "artifacts_written": artifacts_written,
    }

    # Step 10: Must-Fix #9/#11/#12/#13/#14 — Atomic staging, full-artifact G2 dual scan, unconditional bundle fallback,
    # and identity-checked renameat2(RENAME_EXCHANGE) publish!
    def record_agent_fallback(reason: str) -> None:
        degraded_reasons.append(reason)
        u_report_doc["status"] = "degraded"
        u_report_doc["degraded_reason"] = ";".join(degraded_reasons)
        u_report_doc["tech_memory_summary"].update(
            enabled=False,
            mode_effective="fallback_host_only",
            fallback_used=True,
            fallback_reason_code=reason,
        )

    ensure_private_dir(output_dir.parent)
    staging_dir = output_dir.parent / f".staging_ulocal_{output_dir.name}_{os.getpid()}_{secrets.token_hex(4)}"
    ensure_private_dir(staging_dir, confined_root=output_dir.parent)
    try:
        atomic_write_json(staging_dir / "T0_PROMOTION.json", t0_promotion_doc, mode=0o600, confined_root=staging_dir)
        atomic_write_jsonl(staging_dir / "CERTS.jsonl", all_certs, mode=0o600, confined_root=staging_dir)
        atomic_write_text(staging_dir / "TREE_NEXT.md", tree_text, mode=0o600, confined_root=staging_dir)
        atomic_write_text(staging_dir / "DEV_BRIEF_NEXT.md", brief_text, mode=0o600, confined_root=staging_dir)
        atomic_write_json(
            staging_dir / "REUSABLE_ASSETS_MANIFEST.json",
            reusable_manifest_doc,
            mode=0o600,
            confined_root=staging_dir,
        )
        if write_generation_ledger:
            atomic_write_json(
                staging_dir / "GENERATION_LEDGER.json",
                generation_ledger,
                mode=0o600,
                confined_root=staging_dir,
            )
        # Preserve any previously published verified TREE_NEXT.md for the same run if new agent run fails!
        existing_verified_tree_bytes: bytes | None = None
        if output_dir.is_dir() and not output_dir.is_symlink():
            old_tree_p = output_dir / "TREE_NEXT.md"
            old_rep_p = output_dir / "U_REPORT.json"
            if old_tree_p.is_file() and not old_tree_p.is_symlink() and old_rep_p.is_file() and not old_rep_p.is_symlink():
                try:
                    old_rep = read_json_object(old_rep_p)
                    old_ver = old_rep.get("agent_tree_verification")
                    if (
                        old_rep.get("run_id") == run_id
                        and old_rep.get("lane") == lane
                        and isinstance(old_ver, dict)
                        and old_ver.get("ok") is True
                        and isinstance(old_ver.get("tree_sha256"), str)
                    ):
                        old_bytes = old_tree_p.read_bytes()
                        if hashlib.sha256(old_bytes).hexdigest() == old_ver["tree_sha256"]:
                            existing_verified_tree_bytes = old_bytes
                except Exception:
                    existing_verified_tree_bytes = None
        if agent_mode:
            agent_started = time.monotonic()
            agent_verification: dict[str, Any] | None = None
            prior_source = None
            reason = None
            # This summary references only the independently verified settlement.
            fallback_tree = (
                "# 本轮技术记忆（宿主机摘要）\n\n"
                f"- 宿主机结论：{'本轮已晋升' if promotion_action == 'promote' else '保留原 T0'}"
                f"（`{promotion_action}`）。依据 `T0_PROMOTION.json` 和 `DEV_BRIEF_NEXT.md`。\n"
            )
            try:
                agent_input = tech_mem_bundle["redacted_inputs"]
                if agent_input is None:
                    raise AgentTreeError("agent_input_prepare_failed")
                agent_context = tech_mem_bundle["context"]
                winner_id = receipt.get("winner_id")
                seal_projection = project_seal_receipt(
                    receipt,
                    t0_promotion_doc,
                    winner_public_lb=_lookup_verified_public_lb(receipt, winner_id) if isinstance(winner_id, str) else None,
                )
                settlement = render_host_settlement(t0_promotion_doc, seal_projection)
                atomic_write_json(staging_dir / "SEAL_RECEIPT.json", seal_projection, mode=0o600, confined_root=staging_dir)
                u_report_doc["artifacts_written"].append("SEAL_RECEIPT.json")
                u_report_doc["readonly_notes_bundle_summary"] = stage_readonly_notes_bundle(
                    staging_dir / "readonly_notes_bundle",
                    redacted_inputs=agent_input,
                    context=agent_context,
                    confined_root=staging_dir,
                )
                u_report_doc["artifacts_written"].append("readonly_notes_bundle")
                prior_tree, prior_source = load_prior_tree(
                    run_path=run_path,
                    task=task,
                    state_root=state_root,
                    prior_dirs=all_prior_dirs,
                    allowed_prior_roots=eff_allowed_prior_roots,
                    context=agent_context,
                    explicit_prior_mode=explicit_prior_mode,
                    frozen_tree_path=frozen_tree_path,
                    expected_ruler_id=current_ruler_id,
                )
                generated_tree = run_agent_tree(
                    staging_dir,
                    prior_tree=prior_tree,
                    settlement=settlement,
                    context=agent_context,
                    timeout_sec=agent_timeout_sec,
                )
                reason, agent_verification = verify_agent_tree(
                    generated_tree,
                    settlement=settlement,
                    context=agent_context,
                )
                if reason is None:
                    atomic_write_text(staging_dir / "TREE_NEXT.md", generated_tree, mode=0o600, confined_root=staging_dir)
            except AgentTreeError as exc:
                reason = exc.code
                if exc.size_bytes is not None:
                    agent_verification = {"ok": False, "size_bytes": exc.size_bytes, "hard_limit_bytes": AGENT_TREE_MAX_BYTES}
            except Exception:
                reason = "agent_input_prepare_failed"

            u_report_doc["agent_tree_verification"] = agent_verification
            u_report_doc["tech_memory_summary"].update(
                enabled=reason is None,
                elapsed_sec=round(time.monotonic() - agent_started, 3),
                prior_tree_source=prior_source,
            )
            if reason is not None:
                if u_report_doc["readonly_notes_bundle_summary"] is None:
                    shutil.rmtree(staging_dir / "readonly_notes_bundle", ignore_errors=True)
                if existing_verified_tree_bytes is not None:
                    atomic_write_text(
                        staging_dir / "TREE_NEXT.md",
                        existing_verified_tree_bytes.decode("utf-8"),
                        mode=0o600,
                        confined_root=staging_dir,
                    )
                    u_report_doc["tech_memory_summary"]["preserved_existing_verified_tree"] = True
                else:
                    atomic_write_text(staging_dir / "TREE_NEXT.md", fallback_tree, mode=0o600, confined_root=staging_dir)
                u_report_doc["tree_g5_verification"] = _sanitize_g5_report_for_output(verify_brief_g5(fallback_tree, []))
                record_agent_fallback(reason)
            else:
                u_report_doc["tree_g5_verification"] = agent_verification["g5"]
        elif tech_memory_doc is not None and tech_mem_bundle["redacted_inputs"] is not None:
            try:
                bundle_summary = stage_readonly_notes_bundle(
                    staging_dir / "readonly_notes_bundle",
                    redacted_inputs=tech_mem_bundle["redacted_inputs"],
                    context=tech_mem_bundle["context"],
                    confined_root=staging_dir,
                )
                u_report_doc["readonly_notes_bundle_summary"] = bundle_summary
                atomic_write_json(staging_dir / "TECH_MEMORY.json", tech_memory_doc, mode=0o600, confined_root=staging_dir)
            except Exception:
                # MF #12: Bundle staging/scan failed -> cleanly remove bundle & degrade to Host-only without blocking u-local!
                shutil.rmtree(staging_dir / "readonly_notes_bundle", ignore_errors=True)
                (staging_dir / "TECH_MEMORY.json").unlink(missing_ok=True)
                degraded_reasons.append("readonly_bundle_failed_fallback_host_only")
                u_report_doc["status"] = "degraded"
                u_report_doc["degraded_reason"] = ";".join(degraded_reasons)
                u_report_doc["readonly_notes_bundle_summary"] = None
                u_report_doc["tech_memory_summary"] = {
                    "enabled": False,
                    "mode_requested": tech_memory_mode,
                    "mode_effective": "fallback_host_only",
                    "fallback_used": True,
                    "fallback_reason_code": "readonly_bundle_failed_fallback_host_only",
                    "unverified_hypothesis_count": len(host_unverified_hypotheses),
                }
                u_report_doc["unverified_hypothesis_count"] = len(host_unverified_hypotheses)
                u_report_doc["artifacts_written"] = [
                    a for a in u_report_doc["artifacts_written"] if a not in ("TECH_MEMORY.json", "readonly_notes_bundle")
                ]
                assert legacy_render_and_verify is not None
                b_fb, t_fb, g5_b_fb, g5_t_fb, g2_fb = legacy_render_and_verify(None, base_allowed_identifiers)
                atomic_write_jsonl(staging_dir / "CERTS.jsonl", base_certs, mode=0o600, confined_root=staging_dir)
                u_report_doc["claims_summary"]["total_certs"] = len(base_certs)
                atomic_write_text(staging_dir / "DEV_BRIEF_NEXT.md", b_fb, mode=0o600, confined_root=staging_dir)
                atomic_write_text(staging_dir / "TREE_NEXT.md", t_fb, mode=0o600, confined_root=staging_dir)
                u_report_doc["g5_verification"] = _sanitize_g5_report_for_output(g5_b_fb)
                u_report_doc["tree_g5_verification"] = _sanitize_g5_report_for_output(g5_t_fb)
                u_report_doc["g2_dual_scan_verification"] = g2_fb
        if finish_anchor_doc is not None:
            atomic_write_json(
                staging_dir / "DIAGNOSTIC_FINISH_ANCHOR.json",
                finish_anchor_doc,
                mode=0o600,
                confined_root=staging_dir,
            )
        atomic_write_json(staging_dir / "U_REPORT.json", u_report_doc, mode=0o600, confined_root=staging_dir)

        # MF #11: Final full-artifact G2 dual-scan across EVERY file in staging_dir BEFORE atomic publish!
        full_stage_scan = scan_staging_artifacts_dual(staging_dir, context=tech_mem_bundle["context"])
        if not full_stage_scan["ok"] and agent_mode:
            shutil.rmtree(staging_dir / "readonly_notes_bundle", ignore_errors=True)
            (staging_dir / "SEAL_RECEIPT.json").unlink(missing_ok=True)
            u_report_doc["readonly_notes_bundle_summary"] = None
            u_report_doc["agent_tree_verification"] = None
            u_report_doc["artifacts_written"] = [
                name for name in u_report_doc["artifacts_written"] if name not in ("readonly_notes_bundle", "SEAL_RECEIPT.json")
            ]
            record_agent_fallback("agent_staging_g2_rejected")
            atomic_write_text(staging_dir / "TREE_NEXT.md", fallback_tree, mode=0o600, confined_root=staging_dir)
            u_report_doc["tree_g5_verification"] = _sanitize_g5_report_for_output(verify_brief_g5(fallback_tree, []))
            atomic_write_json(staging_dir / "U_REPORT.json", u_report_doc, mode=0o600, confined_root=staging_dir)
            full_stage_scan = scan_staging_artifacts_dual(staging_dir, context=tech_mem_bundle["context"])
        if not full_stage_scan["ok"] and (staging_dir / "TECH_MEMORY.json").exists():
            # MF #12: Strip polluted Scheme A artifacts & re-scan pure Host-only staging!
            shutil.rmtree(staging_dir / "readonly_notes_bundle", ignore_errors=True)
            (staging_dir / "TECH_MEMORY.json").unlink(missing_ok=True)
            degraded_reasons.append("staging_full_g2_failed_fallback_host_only")
            u_report_doc["status"] = "degraded"
            u_report_doc["degraded_reason"] = ";".join(degraded_reasons)
            u_report_doc["readonly_notes_bundle_summary"] = None
            u_report_doc["tech_memory_summary"] = {
                "enabled": False,
                "mode_requested": tech_memory_mode,
                "mode_effective": "fallback_host_only",
                "fallback_used": True,
                "fallback_reason_code": "staging_full_g2_failed_fallback_host_only",
                "unverified_hypothesis_count": len(host_unverified_hypotheses),
            }
            u_report_doc["unverified_hypothesis_count"] = len(host_unverified_hypotheses)
            u_report_doc["artifacts_written"] = [
                a for a in u_report_doc["artifacts_written"] if a not in ("TECH_MEMORY.json", "readonly_notes_bundle")
            ]
            assert legacy_render_and_verify is not None
            b_fb, t_fb, g5_b_fb, g5_t_fb, _ = legacy_render_and_verify(None, base_allowed_identifiers)
            atomic_write_jsonl(staging_dir / "CERTS.jsonl", base_certs, mode=0o600, confined_root=staging_dir)
            u_report_doc["claims_summary"]["total_certs"] = len(base_certs)
            atomic_write_text(staging_dir / "DEV_BRIEF_NEXT.md", b_fb, mode=0o600, confined_root=staging_dir)
            atomic_write_text(staging_dir / "TREE_NEXT.md", t_fb, mode=0o600, confined_root=staging_dir)
            u_report_doc["g5_verification"] = _sanitize_g5_report_for_output(g5_b_fb)
            u_report_doc["tree_g5_verification"] = _sanitize_g5_report_for_output(g5_t_fb)
            atomic_write_json(staging_dir / "U_REPORT.json", u_report_doc, mode=0o600, confined_root=staging_dir)
            full_stage_scan = scan_staging_artifacts_dual(staging_dir, context=tech_mem_bundle["context"])

        if not full_stage_scan["ok"]:
            return {
                "schema": U_LOCAL_SCHEMA_VERSION,
                "status": "blocked",
                "run_id": run_id,
                "lane": lane,
                "task": task,
                "blocked_reason": "full_staging_g2_dual_scan_failed",
                "g2_dual_scan_verification": full_stage_scan,
                "artifacts_written": [],
            }

        u_report_doc["g2_dual_scan_verification"] = full_stage_scan
        atomic_write_json(staging_dir / "U_REPORT.json", u_report_doc, mode=0o600, confined_root=staging_dir)

        publish_directory_generation(
            staging_dir,
            output_dir,
            confined_root=output_dir.parent,
            required_existing_marker="U_REPORT.json",
            expected_marker_identity={"run_id": run_id, "lane": lane},
        )
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    return u_report_doc


def run_u_local(
    run_id: str,
    *,
    output_dir: Path,
    state_root: Path = DEFAULT_STATE_ROOT,
    expected_lane: str | None = None,
    proposals: list[StructuredClaimProposal | dict[str, Any]] | None = None,
    proposals_path: Path | None = None,
    raw_draft_markdown: str | None = None,
    research_arm_gate: ResearchArmGate | None = None,
    research_mounted_paths: Iterable[Path] = (),
    allow_fixture_preregistration: bool = False,
    darvin_online_receipt_path: Path | None = None,
    epsilon_dev: float | None = None,
    extra_audited_script_shas: frozenset[str] = frozenset(),
    tech_memory_mode: str = "deterministic",
    prior_u_local_dir: Path | None = None,
    prior_u_local_dirs: Iterable[Path] = (),
    allowed_prior_roots: Iterable[Path] | None = None,
    synthesizer_backend: SynthesizerBackend | None = None,
    llm_endpoint: str | None = None,
    llm_model: str | None = None,
    llm_command_hook: list[str] | None = None,
    llm_timeout_sec: float = 180.0,
    llm_max_response_bytes: int = 512 * 1024,
    agent_timeout_sec: float = AGENT_TIMEOUT_SEC,
    deny_list_path: Path | None = None,
    deny_list: LaneDenyList | None = None,
    save_assets: bool | None = None,
    explicit_prior_mode: bool = False,
    frozen_tree_path: Path | None = None,
    frozen_memory_manifest_path: Path | None = None,
    attempt_id: str | None = None,
) -> dict[str, Any]:
    """Execute unified structured offline U-Local for Kaggle, Darvin, or Research (atomic 0700/0600 publish)."""
    validate_single_segment(run_id, "run_id")
    if attempt_id is not None:
        validate_single_segment(attempt_id, "attempt_id")
    if expected_lane is not None:
        validate_lane(expected_lane)
    if tech_memory_mode not in VALID_TECH_MEMORY_MODES:
        raise ValueError(f"Unsupported tech_memory_mode: {tech_memory_mode!r}")
    agent_mode = tech_memory_mode == "agent"
    state_root = Path(state_root)
    state_dir = state_root / run_id
    output_dir = Path(output_dir)
    all_prior_dirs: list[Path] = []
    if prior_u_local_dir is not None:
        all_prior_dirs.append(Path(prior_u_local_dir))
    for pd in prior_u_local_dirs:
        p = Path(pd)
        if p not in all_prior_dirs:
            all_prior_dirs.append(p)
    eff_allowed_prior_roots: tuple[Path, ...] = (
        tuple(Path(r) for r in allowed_prior_roots)
        if allowed_prior_roots is not None
        else (output_dir.parent,)
    )

    run_doc = read_json_object(state_dir / "RUN.json")
    judge_doc = read_json_object(state_dir / "JUDGE.json")
    run_path = Path(run_doc["run_path"])
    host_dir = state_dir / "host"
    task = str(judge_doc.get("task") or "unknown")
    lane = infer_lane(run_id, judge_doc, run_doc)
    validate_lane(lane)

    def _blocked(reason: str, **extra: Any) -> dict[str, Any]:
        return {
            "schema": U_LOCAL_SCHEMA_VERSION,
            "status": "blocked",
            "run_id": run_id,
            "lane": lane,
            "task": task,
            "blocked_reason": reason,
            **extra,
            "artifacts_written": [],
        }

    if expected_lane is not None and lane != expected_lane:
        return _blocked("expected_lane_mismatch")

    # Must-Fix #8/#9/#13: Output MUST NOT overlap source run_path, state_dir, opposite lane's lake root, or any prior_u_local_dir!
    opposite_lake = DEFAULT_RESEARCH_LAKE_ROOT if lane == "live" else DEFAULT_LIVE_LAKE_ROOT
    forbidden_targets: list[tuple[str, Path]] = [
        ("source_run_path", run_path),
        ("state_dir", state_dir),
        ("opposite_lane_lake", opposite_lake),
        *[("prior_u_local_dir", pdir) for pdir in all_prior_dirs],
    ]
    for forbidden_label, forbidden_target in forbidden_targets:
        if paths_overlap(output_dir, forbidden_target):
            return _blocked(f"output_dir_overlaps_{forbidden_label}")

    # Must-Fix #8: Enforce sealed exit gate BEFORE reading trajectory/eval artifacts!
    sealed_ok, sealed_err = verify_run_sealed_exit(state_dir, run_doc, judge_doc)
    if not sealed_ok:
        return _blocked(f"unsealed_run_rejected:{sealed_err}")

    # P0-6 / G6 (Must-Fix #2): Research arm gate BEFORE reading receipts/evals or writing anything!
    arm_gate_result: dict[str, Any] | None = None
    if lane == "research_dev" or task == "rsi_research":
        extra_mounts = [*list(research_mounted_paths), *all_prior_dirs]
        if deny_list_path is not None:
            extra_mounts.append(Path(deny_list_path))
        arm_gate_result = validate_research_arm_gate(
            research_arm_gate,
            output_dir=output_dir,
            mounted_paths=extra_mounts,
            state_dir=state_dir,
            judge_doc=judge_doc,
            run_doc=run_doc,
            proposals_path=proposals_path,
            allow_fixture_override=allow_fixture_preregistration,
        )
        if not arm_gate_result["ok"]:
            return _blocked(arm_gate_result["blocked_reason"], research_arm_gate=arm_gate_result)

    # Stage 1 (Steps 1-3): Collect authoritative receipts, rulers, Host CERTS, and G5 allowlists
    truth, blocked_truth = _collect_host_truth_and_certs(
        run_id=run_id, lane=lane, task=task, state_root=state_root, state_dir=state_dir,
        run_path=run_path, host_dir=host_dir, run_doc=run_doc, judge_doc=judge_doc,
        darvin_online_receipt_path=darvin_online_receipt_path, epsilon_dev=epsilon_dev,
        extra_audited_script_shas=extra_audited_script_shas,
    )
    if blocked_truth is not None or truth is None:
        return blocked_truth or _blocked("host_truth_collection_failed")

    # Step 4: Structured Pi Proposal Verification
    (
        proposal_list,
        pi_accepted_certs,
        rejected_claims,
        global_rejection_reasons,
        draft_only_rejection,
        degraded_reasons,
    ) = _verify_pi_proposals(
        proposals=proposals, raw_draft_markdown=raw_draft_markdown,
        run_id=run_id, lane=lane, task=task, truth=truth,
    )

    # Step 4b: Agent mode uses note_bundle directly (zero note_synthesizer dependency & skips _load_prior_handoff_items);
    # legacy modes (off / deterministic / llm) remain quarantined inside _run_legacy_tech_memory_path.
    context = ChainRedactionContext(
        lane=lane, lane_salt=f"scheme-a-notes-{lane}-v1", chain_root=f"notes-{run_id}",
        deny_list_path=deny_list_path, deny_list=deny_list,
    )
    legacy_path_state: dict[str, Any] | None = None
    if agent_mode:
        try:
            agent_ctx = agent_redaction_context(context)
            redacted_inputs = prepare_redacted_note_inputs(
                run_id=run_id, lane=lane, task=task, run_path=run_path,
                current_ruler_id=truth["current_ruler_id"], eval_rows_by_id=truth["eval_rows_by_id"],
                falsified_certs=truth["falsified_certs"], context=agent_ctx,
                prior_u_local_dirs=(), allowed_prior_roots=eff_allowed_prior_roots,
                host_unverified_hypotheses=truth["host_unverified_hypotheses"],
                t0_id=truth["t0_id"], t0_dev_score=truth["t0_dev_score"], direction=truth["direction"],
                load_prior_tech_memory=False,
            )
            tech_mem_bundle: dict[str, Any] = {
                "enabled": True, "mode_requested": "agent", "mode_effective": "agent",
                "fallback_used": False, "fallback_reason_code": None, "tech_memory_doc": None,
                "redacted_inputs": redacted_inputs, "context": agent_ctx, "accepted_metric_certs": [],
            }
        except Exception:
            tech_mem_bundle = {
                "enabled": False, "mode_requested": "agent", "mode_effective": "fallback_host_only",
                "fallback_used": True, "fallback_reason_code": "tech_memory_pipeline_exception_fallback_host_only",
                "tech_memory_doc": None, "redacted_inputs": None, "context": context, "accepted_metric_certs": [],
            }
        tech_memory_doc: dict[str, Any] | None = None
    else:
        legacy_path_state = _run_legacy_tech_memory_path(
            run_id=run_id, lane=lane, task=task, run_path=run_path, truth=truth, context=context,
            tech_memory_mode=tech_memory_mode, synthesizer_backend=synthesizer_backend,
            llm_endpoint=llm_endpoint, llm_model=llm_model, llm_command_hook=llm_command_hook,
            llm_timeout_sec=llm_timeout_sec, llm_max_response_bytes=llm_max_response_bytes,
            all_prior_dirs=all_prior_dirs, eff_allowed_prior_roots=eff_allowed_prior_roots,
            deny_list_path=deny_list_path, deny_list=deny_list,
        )
        tech_mem_bundle = legacy_path_state["tech_mem_bundle"]
        tech_memory_doc = legacy_path_state["tech_memory_doc"]

    if tech_mem_bundle["fallback_used"] and tech_mem_bundle["fallback_reason_code"]:
        degraded_reasons.append(str(tech_mem_bundle["fallback_reason_code"]))
    base_allowed_identifiers = list(truth["allowed_identifiers"])
    if legacy_path_state is not None and legacy_path_state["extra_allowed_identifiers"]:
        truth["allowed_identifiers"].extend(legacy_path_state["extra_allowed_identifiers"])

    base_certs = [*truth["host_certs"], *pi_accepted_certs]
    seen_cert_ids = {str(c.get("cert_id") or "") for c in base_certs}
    tech_mem_accepted_certs: list[dict[str, Any]] = []
    if tech_memory_doc is not None:
        for tm_cert in tech_mem_bundle.get("accepted_metric_certs") or []:
            cid_s = str(tm_cert.get("cert_id") or "")
            if cid_s and cid_s not in seen_cert_ids:
                seen_cert_ids.add(cid_s)
                tech_mem_accepted_certs.append(tm_cert)
    all_certs = [*base_certs, *tech_mem_accepted_certs]

    # Stage 2 (Steps 5-6): T0 promotion decision, pending_actions[], and generation ledger
    decision = _decide_t0_promotion_and_actions(
        run_id=run_id, lane=lane, task=task, state_root=state_root, run_path=run_path,
        run_doc=run_doc, judge_doc=judge_doc, truth=truth, tech_mem_bundle=tech_mem_bundle,
        tech_memory_doc=tech_memory_doc, all_certs=all_certs, base_allowed_identifiers=base_allowed_identifiers,
    )

    # Stage 3 (Step 7): Render objective Host DEV_BRIEF_NEXT.md
    host_only_brief_lines, expected_bindings, external_receipt_display = _render_dev_brief_next(
        run_id=run_id, lane=lane, task=task, truth=truth, decision=decision,
    )

    # Step 8: Render & verify DEV_BRIEF_NEXT / TREE_NEXT under G5 and dual-scanner G2
    legacy_render_and_verify = None
    if agent_mode:
        b_lines = list(host_only_brief_lines)
        if task != "darvin":
            b_lines.extend(
                [
                    "",
                    "## 技术记忆索引",
                    "- 客观技术改动、累计已证伪死路与待测假设统一汇总于容器内只读挂载 `/inputs/gen2/TREE.md`（不在此重复渲染）。",
                ]
            )
        brief_text = "\n".join(b_lines) + "\n"
        tree_text = "\n"
        g5_check = verify_brief_g5(
            brief_text, truth["allowed_numbers"],
            allowed_identifiers=truth["allowed_identifiers"], expected_field_bindings=expected_bindings,
        )
        tree_g5_check = verify_brief_g5(tree_text, [], allowed_identifiers=truth["allowed_identifiers"])
        g2_output_scan = scan_scheme_a_outputs_dual(
            brief_text=brief_text, tree_text=tree_text, tech_memory_doc=None, context=tech_mem_bundle["context"],
        )
    else:
        assert legacy_path_state is not None
        (
            brief_text,
            tree_text,
            g5_check,
            tree_g5_check,
            g2_output_scan,
            tech_memory_doc,
            legacy_render_and_verify,
        ) = legacy_path_state["finalize_legacy_docs"](
            host_only_brief_lines=host_only_brief_lines, expected_bindings=expected_bindings,
            allowed_numbers=truth["allowed_numbers"], allowed_identifiers_cur=truth["allowed_identifiers"],
            base_allowed_identifiers=base_allowed_identifiers, decision=decision,
            external_receipt_display_for_eval=external_receipt_display, degraded_reasons=degraded_reasons,
        )

    if not g5_check["ok"]:
        return _blocked("g5_brief_gate_failed", g5_verification=_sanitize_g5_report_for_output(g5_check))
    if not tree_g5_check["ok"]:
        return _blocked(
            "g5_tree_gate_failed",
            g5_verification=_sanitize_g5_report_for_output(g5_check),
            tree_g5_verification=_sanitize_g5_report_for_output(tree_g5_check),
        )
    if not g2_output_scan["ok"]:
        return _blocked("g2_dual_scan_output_gate_failed", g2_dual_scan_verification=g2_output_scan)

    # Stage 5 (Steps 9-10): Build JSON artifacts, stage atomically, run agent/legacy finalization, G2 scan, and publish
    return _stage_and_publish_u_local(
        run_id=run_id, lane=lane, task=task, state_root=state_root, run_path=run_path, run_doc=run_doc,
        output_dir=output_dir, agent_mode=agent_mode, tech_memory_mode=tech_memory_mode,
        agent_timeout_sec=agent_timeout_sec, all_prior_dirs=all_prior_dirs,
        eff_allowed_prior_roots=eff_allowed_prior_roots, save_assets=save_assets,
        explicit_prior_mode=explicit_prior_mode, frozen_tree_path=frozen_tree_path,
        frozen_memory_manifest_path=frozen_memory_manifest_path, attempt_id=attempt_id,
        arm_gate_result=arm_gate_result, truth=truth, decision=decision, proposal_list=proposal_list,
        pi_accepted_certs=pi_accepted_certs, rejected_claims=rejected_claims,
        global_rejection_reasons=global_rejection_reasons, draft_only_rejection=draft_only_rejection,
        degraded_reasons=degraded_reasons, base_certs=base_certs, all_certs=all_certs,
        base_allowed_identifiers=base_allowed_identifiers, tech_mem_bundle=tech_mem_bundle,
        tech_memory_doc=tech_memory_doc, brief_text=brief_text, tree_text=tree_text,
        g5_check=g5_check, tree_g5_check=tree_g5_check, g2_output_scan=g2_output_scan,
        legacy_render_and_verify=legacy_render_and_verify,
    )
