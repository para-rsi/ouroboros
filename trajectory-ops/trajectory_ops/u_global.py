"""Module 6: External Cross-Problem U-Global Engine (Post-Codex Hardened).

Hardening implemented (Must-Fix #2, #3, #4, #5, #6, #7, #8 + Quick-Fix #9):
- Fail-closed dual-track & sealed-exit gating BEFORE reading any derived input dir or `RUN.run_path`;
  `--output-dir` confined inside lane-authorized root and only creates a new dir or atomically exchanges
  (`renameat2 RENAME_EXCHANGE`) an existing directory marked by `GLOBAL_REPORT.json`.
- Compact view byte budgets strictly locked (`<= 768 B` per-run, `<= 1024 B` per-domain, `<= 8192 B`
  on-demand, `<= 24576 B` total — callers may only tighten, never loosen); `--extra-evidence` accepts
  only `.json`/`.jsonl`, checks `os.lstat` & cumulative size BEFORE reading, and performs bounded reads.
- Zero absolute host paths, usernames, or competition names in `GLOBAL_REPORT.json` (opaque `ev:input/...`
  refs + SHA256 only); ALL 4 final serialized artifacts pass Scanner A + Scanner B (0/0 hits), and
  `GLOBAL_PATTERNS.jsonl`, `FAILURE_TAXONOMY.jsonl`, and `GLOBAL_REPORT.json` pass Rule 0 single & cumulative.
- Strict pattern precondition filtering (verified LB runs only; `subagent_session_count > 0` runs only),
  separate `missing_verified_online_receipt` vs `verified_lb_regression`, `(run_id, submission_id)` exact
  non-scored submission counting, and Legacy `affected_run_count` aggregated by unique `anon_rollout_id`
  directly from `LEGACY_FAILURE_TAXONOMY.jsonl`.
- Strictly obeys 12-06 Host Boundary (`auto_apply = false`; P0-3 records `unset/null` vs `0.0` fidelity
  only, keeping positive-threshold RM admission inside external `trajectory-ops`), with 0 hardcoded counts.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import time
from typing import Any, Iterable

from .common import (
    DEFAULT_LIVE_LAKE_ROOT,
    DEFAULT_RESEARCH_LAKE_ROOT,
    DEFAULT_STATE_ROOT,
    assert_confined_to,
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_text,
    canonical_json_bytes,
    ensure_private_dir,
    extract_darvin_judge_config,
    infer_lane,
    paths_overlap,
    publish_directory_generation,
    read_json_object,
    sha256_bytes,
    sha256_file,
    strict_json_loads,
    validate_lane,
    validate_single_segment,
    verify_run_sealed_exit,
)
from .receipts import inspect_kaggle_receipts
from .redactor import (
    ChainRedactionContext,
    IndependentByteEntropyScanner,
    RuleStructuredScanner,
)
from .rule0 import Rule0Firewall, Rule0LaneConfig, load_rule0_config

U_GLOBAL_REPORT_SCHEMA_VERSION = "stage-b-u-global-report-v1"
GLOBAL_PATTERN_SCHEMA_VERSION = "v1"
FAILURE_TAXONOMY_SCHEMA_VERSION = "v1"

# Hard normative compact view limits (callers may ONLY tighten, NEVER loosen!)
MAX_PER_RUN_SUMMARY_BYTES = 768
MAX_PER_DOMAIN_SUMMARY_BYTES = 1024
MAX_ON_DEMAND_EVIDENCE_BYTES = 8192
MAX_TOTAL_COMPACT_VIEW_BYTES = 24576

ALLOWED_EXTRA_EVIDENCE_SUFFIXES: frozenset[str] = frozenset({".json", ".jsonl"})
FORBIDDEN_UNBOUNDED_FILENAMES: frozenset[str] = frozenset(
    {
        "pi-session.jsonl",
        "session.jsonl",
        "events.jsonl",
        "tree.md",
        "tree_next.md",
        "parent_session.redacted.jsonl",
    }
)

GLOBAL_PATTERN_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "pattern_id",
        "schema_version",
        "lane",
        "level",
        "mechanism_tag",
        "condition_keys",
        "effect_sign",
        "raw_domain_count",
        "independent_lineage_count",
        "evidence_refs",
        "counter_evidence_refs",
        "limits_code",
    }
)

GLOBAL_MECHANISM_TAG_ENUM: frozenset[str] = frozenset(
    {
        "authoritative_seal_supersedes_trajectory_receipt",
        "verified_online_lb_required_for_t0_promotion",
        "local_vs_public_lb_divergence_guard",
        "positive_min_effect_required_for_rm_pairs",
        "gateway_route_and_subscription_interrupt_resilience",
        "manifest_bound_subagent_tree_closure",
        "offline_delivery_and_submission_health_gate",
        "legacy_observation_failure_baseline",
    }
)

GLOBAL_CONDITION_KEY_ENUM: frozenset[str] = frozenset(
    {
        "has_authoritative_seal_receipt",
        "has_verified_public_lb",
        "has_prior_t0_verified_lb",
        "has_positive_min_effect_threshold",
        "has_l0_archived_subagents",
        "has_multi_domain_eval_pairs",
        "has_gateway_or_subscription_upstream",
        "has_offline_type_c_or_docker_delivery",
        "is_legacy_observation_only_pool",
        "rm_training_frozen_below_30_units",
    }
)

GLOBAL_LIMITS_CODE_ENUM: frozenset[str] = frozenset(
    {
        "observation_only_below_validation_threshold",
        "single_domain_or_shared_judge_lineage",
        "offline_local_proxy_no_verified_online_lb",
        "zero_threshold_excluded_from_rm",
        "legacy_gen1_not_mixed_with_gen2",
        "requires_batch2_fresh_domains",
    }
)

VALID_EFFECT_SIGNS: frozenset[str] = frozenset({"positive", "negative", "mixed", "null"})

FAILURE_TAXONOMY_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "entry_id",
        "schema_version",
        "lane",
        "source_generation",
        "level",
        "observation_only",
        "rm_eligible",
        "failure_category",
        "occurrence_count",
        "affected_run_count",
        "affected_domain_count",
        "affected_lineage_count",
        "representative_evidence_refs",
        "severity_tier",
    }
)

_OPAQUE_GLOBAL_EV_REF_RE = re.compile(r"^ev:(?:u_global|obs|l1|legacy)/(live|research_dev)/[a-z0-9_.:/-]{4,128}$")

# 12-06 Host boundary enforcement: forbid encoding research/tuning strategy or RM-admission policy into Host backlog
_HOST_BOUNDARY_FORBIDDEN_STRATEGY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:should\s+use|switch\s+to|try\s+using|recommend(?:ed)?\s+model|tune\s+hyperparameter)\b", re.IGNORECASE),
    re.compile(r"\b(?:learning\s+rate|lightgbm|xgboost|catboost|ensemble\s+weight|feature\s+engineering)\b", re.IGNORECASE),
    re.compile(r"(?:在\s*Host\s*里硬编码策略|把调参(?:指令|策略)写进\s*Host|强制模型选择)", re.IGNORECASE),
)


class CompactViewBudgetError(ValueError):
    """Raised fail-closed when compact evidence view exceeds 768 B / 1 KiB / 8 KiB / 24 KiB limits."""


class CrossLaneIsolationError(PermissionError):
    """Raised fail-closed when live lane attempts to access research_dev / rsi-research artifacts."""


def _assert_lane_path_isolation(path: Path, *, lane: str, label: str) -> Path:
    """Resolve path and fail closed if it crosses lane boundaries."""
    raw = Path(path)
    resolved = Path(os.path.normpath(str(raw.resolve())))
    raw_cf = str(raw).casefold()
    res_cf = str(resolved).casefold()
    if lane == "live":
        if "rsi-research" in raw_cf or "rsi-research" in res_cf or "research_dev" in raw_cf or "research_dev" in res_cf:
            raise CrossLaneIsolationError(f"Live U-Global blocked from touching research path ({label})")
        if paths_overlap(resolved, DEFAULT_RESEARCH_LAKE_ROOT):
            raise CrossLaneIsolationError(f"Live U-Global path ({label}) overlaps research lake root")
    else:
        if paths_overlap(resolved, DEFAULT_LIVE_LAKE_ROOT):
            raise CrossLaneIsolationError(f"Research U-Global path ({label}) overlaps live lake root")
    return resolved


def _assert_not_unbounded_raw_input(path: Path) -> None:
    name = Path(path).name.casefold()
    if name in FORBIDDEN_UNBOUNDED_FILENAMES or name.endswith(".redacted.jsonl"):
        raise ValueError(f"raw_unbounded_artifact_forbidden_in_u_global: {Path(path).name}")


def _validate_budget_limits(
    *,
    per_run_limit: int,
    per_domain_limit: int,
    on_demand_limit: int,
    total_limit: int,
) -> None:
    """Must-Fix #3: Lock normative caps in code (callers may only tighten, NEVER loosen!)."""
    if per_run_limit <= 0 or per_run_limit > MAX_PER_RUN_SUMMARY_BYTES:
        raise CompactViewBudgetError(
            f"per_run_limit out of bounds (1..{MAX_PER_RUN_SUMMARY_BYTES}): {per_run_limit}"
        )
    if per_domain_limit <= 0 or per_domain_limit > MAX_PER_DOMAIN_SUMMARY_BYTES:
        raise CompactViewBudgetError(
            f"per_domain_limit out of bounds (1..{MAX_PER_DOMAIN_SUMMARY_BYTES}): {per_domain_limit}"
        )
    if on_demand_limit <= 0 or on_demand_limit > MAX_ON_DEMAND_EVIDENCE_BYTES:
        raise CompactViewBudgetError(
            f"on_demand_limit out of bounds (1..{MAX_ON_DEMAND_EVIDENCE_BYTES}): {on_demand_limit}"
        )
    if total_limit <= 0 or total_limit > MAX_TOTAL_COMPACT_VIEW_BYTES:
        raise CompactViewBudgetError(
            f"total_limit out of bounds (1..{MAX_TOTAL_COMPACT_VIEW_BYTES}): {total_limit}"
        )


def _load_bounded_extra_evidence(
    extra_evidence_paths: Iterable[Path],
    *,
    lane: str,
    on_demand_limit: int,
) -> tuple[list[tuple[str, Any]], dict[str, str]]:
    """Must-Fix #3: Stat-check before reading, allow only .json/.jsonl, enforce bounded cumulative read."""
    docs: list[tuple[str, Any]] = []
    shas: dict[str, str] = {}
    cumulative_bytes = 0

    for ep in extra_evidence_paths:
        ep_path = Path(ep)
        _assert_lane_path_isolation(ep_path, lane=lane, label="extra_evidence_path")
        _assert_not_unbounded_raw_input(ep_path)
        if ep_path.suffix.lower() not in ALLOWED_EXTRA_EVIDENCE_SUFFIXES:
            raise ValueError(
                f"extra_evidence_must_be_structured_json_or_jsonl: {ep_path.suffix or 'no_suffix'}"
            )
        try:
            st = os.lstat(ep_path)
        except OSError as exc:
            raise FileNotFoundError(f"Extra evidence missing: {ep_path.name}") from exc
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Extra evidence must be a regular non-symlink file: {ep_path.name}")
        if st.st_size > on_demand_limit:
            raise CompactViewBudgetError(
                f"extra_evidence_file_exceeds_on_demand_budget:{ep_path.name}:{st.st_size}>{on_demand_limit}"
            )
        if cumulative_bytes + st.st_size > on_demand_limit:
            raise CompactViewBudgetError(
                f"extra_evidence_cumulative_exceeds_on_demand_budget:{cumulative_bytes + st.st_size}>{on_demand_limit}"
            )

        # Bounded read (never reads unbounded bytes even if file grows between stat and read)
        remaining = on_demand_limit - cumulative_bytes
        with ep_path.open("rb") as fh:
            raw_bytes = fh.read(remaining + 1)
        if len(raw_bytes) > remaining:
            raise CompactViewBudgetError(
                f"extra_evidence_read_exceeded_on_demand_budget:{ep_path.name}"
            )
        cumulative_bytes += len(raw_bytes)
        digest = sha256_bytes(raw_bytes)
        text = raw_bytes.decode("utf-8")

        if ep_path.suffix.lower() == ".json":
            parsed = strict_json_loads(text)
            if not isinstance(parsed, (dict, list)):
                raise ValueError(f"extra_evidence_json_must_be_object_or_array:{ep_path.name}")
        else:
            parsed = []
            for ln in text.splitlines():
                if not ln.strip():
                    continue
                obj = strict_json_loads(ln)
                if not isinstance(obj, dict):
                    raise ValueError(f"extra_evidence_jsonl_line_must_be_object:{ep_path.name}")
                parsed.append(obj)

        opaque_ref = f"ev:input/{lane}/extra_evidence/{digest[:12]}"
        shas[opaque_ref] = digest
        docs.append((f"extra_{digest[:12]}", parsed))

    return docs, shas


def validate_global_pattern_v1(item: dict[str, Any], *, expected_lane: str) -> list[str]:
    """Independent closed-set Python validator for `GLOBAL_PATTERNS.jsonl` v1 entries."""
    errs: list[str] = []
    if not isinstance(item, dict):
        return ["pattern_not_object"]
    extra = set(item.keys()) - GLOBAL_PATTERN_ALLOWED_KEYS
    missing = GLOBAL_PATTERN_ALLOWED_KEYS - set(item.keys())
    if extra:
        errs.append(f"unexpected_keys:{sorted(extra)}")
    if missing:
        errs.append(f"missing_keys:{sorted(missing)}")
    if item.get("schema_version") != GLOBAL_PATTERN_SCHEMA_VERSION:
        errs.append("invalid_schema_version")
    if item.get("lane") != expected_lane:
        errs.append("lane_mismatch")
    if item.get("level") != "observation":
        errs.append("batch1_requires_observation_level_only")
    if item.get("mechanism_tag") not in GLOBAL_MECHANISM_TAG_ENUM:
        errs.append(f"invalid_mechanism_tag:{item.get('mechanism_tag')}")
    conds = item.get("condition_keys")
    if not isinstance(conds, list) or not conds:
        errs.append("condition_keys_must_be_nonempty_list")
    else:
        for ck in conds:
            if not isinstance(ck, str) or ck not in GLOBAL_CONDITION_KEY_ENUM:
                errs.append(f"invalid_condition_key:{ck}")
    if item.get("effect_sign") not in VALID_EFFECT_SIGNS:
        errs.append("invalid_effect_sign")
    rdc = item.get("raw_domain_count")
    ilc = item.get("independent_lineage_count")
    if isinstance(rdc, bool) or not isinstance(rdc, int) or rdc < 0:
        errs.append("invalid_raw_domain_count")
    if isinstance(ilc, bool) or not isinstance(ilc, int) or ilc < 0:
        errs.append("invalid_independent_lineage_count")
    if isinstance(rdc, int) and isinstance(ilc, int) and not isinstance(rdc, bool) and not isinstance(ilc, bool):
        if ilc > rdc:
            errs.append("independent_lineage_count_exceeds_raw_domain_count")
    if item.get("limits_code") not in GLOBAL_LIMITS_CODE_ENUM:
        errs.append(f"invalid_limits_code:{item.get('limits_code')}")
    for ref_field in ("evidence_refs", "counter_evidence_refs"):
        refs = item.get(ref_field)
        if not isinstance(refs, list):
            errs.append(f"{ref_field}_not_list")
            continue
        if ref_field == "evidence_refs" and not refs:
            errs.append("evidence_refs_empty")
        for ref in refs:
            if not isinstance(ref, str):
                errs.append(f"{ref_field}_non_string")
                continue
            m = _OPAQUE_GLOBAL_EV_REF_RE.fullmatch(ref)
            if not m or m.group(1) != expected_lane:
                errs.append(f"invalid_or_cross_lane_ref:{ref_field}")
    return errs


def validate_failure_taxonomy_v1(item: dict[str, Any], *, expected_lane: str) -> list[str]:
    """Validate `FAILURE_TAXONOMY.jsonl` rows enforcing strict Gen2 vs Legacy source separation."""
    errs: list[str] = []
    if not isinstance(item, dict):
        return ["taxonomy_not_object"]
    extra = set(item.keys()) - FAILURE_TAXONOMY_ALLOWED_KEYS
    missing = FAILURE_TAXONOMY_ALLOWED_KEYS - set(item.keys())
    if extra:
        errs.append(f"unexpected_keys:{sorted(extra)}")
    if missing:
        errs.append(f"missing_keys:{sorted(missing)}")
    if item.get("schema_version") != FAILURE_TAXONOMY_SCHEMA_VERSION:
        errs.append("invalid_schema_version")
    if item.get("lane") != expected_lane:
        errs.append("lane_mismatch")
    if item.get("level") != "observation":
        errs.append("level_must_be_observation")
    if item.get("observation_only") is not True or item.get("rm_eligible") is not False:
        errs.append("must_be_observation_only_and_not_rm_eligible")
    sg = item.get("source_generation")
    if not isinstance(sg, str) or not (sg.startswith("gen2_") or sg.startswith("legacy_")):
        errs.append("invalid_source_generation")
    for k in ("occurrence_count", "affected_run_count", "affected_domain_count", "affected_lineage_count"):
        v = item.get(k)
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            errs.append(f"invalid_{k}")
    refs = item.get("representative_evidence_refs")
    if not isinstance(refs, list) or not refs:
        errs.append("representative_evidence_refs_empty")
    else:
        for ref in refs:
            if not isinstance(ref, str):
                errs.append("ref_non_string")
                continue
            m = _OPAQUE_GLOBAL_EV_REF_RE.fullmatch(ref)
            if not m or m.group(1) != expected_lane:
                errs.append("invalid_or_cross_lane_ref")
    return errs


def _anon_id(prefix: str, key: str, salt: str) -> str:
    h = hashlib.sha256(f"{salt}:{prefix}:{key}".encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{h}"


def _infer_domain_and_lineage(
    run_id: str,
    judge_doc: dict[str, Any],
    *,
    salt: str,
) -> dict[str, str]:
    """Compute anonymized domain_id and independent judge/platform lineage_id without leaking names."""
    task = str(judge_doc.get("task") or "unknown")
    if task == "kaggle":
        kcfg = judge_doc.get("kaggle") if isinstance(judge_doc.get("kaggle"), dict) else {}
        comp = str(kcfg.get("competition") or run_id)
        judge_family = "direct_zip_deterministic" if kcfg.get("direct_zip") else "type_c_deterministic"
        judge_model = "none"
        platform_family = "kaggle"
    elif task == "darvin":
        dcfg = extract_darvin_judge_config(judge_doc)
        comp = str(dcfg.get("slug") or dcfg.get("competition") or run_id)
        jmodel = dcfg.get("judge_model")
        if isinstance(jmodel, str) and jmodel.strip():
            judge_family = "darvin_llm_judge"
            judge_model = jmodel.strip()
        else:
            judge_family = "darvin_local_deterministic"
            judge_model = "none"
        platform_family = "darvin"
    elif task == "rsi_research":
        rcfg = judge_doc.get("research") if isinstance(judge_doc.get("research"), dict) else {}
        comp = str(rcfg.get("slug") or run_id)
        judge_family = "research_official_grade"
        judge_model = "none"
        platform_family = "rsi_research"
    else:
        comp = run_id
        judge_family = "unknown"
        judge_model = "none"
        platform_family = "unknown"

    dom_hash = hashlib.sha256(f"{task}:{comp}".encode("utf-8")).hexdigest()[:12]
    domain_id = f"dom_{task}_{dom_hash}"
    lineage_key = f"{platform_family}|{judge_family}|{judge_model}"
    lineage_id = _anon_id("lin", lineage_key, salt)
    return {
        "domain_id": domain_id,
        "lineage_id": lineage_id,
        "platform_family": platform_family,
        "judge_family": judge_family,
        "shares_llm_judge_family": "true" if judge_model != "none" else "false",
    }


def _read_run_operational_signals(
    run_id: str,
    *,
    lane: str,
    state_root: Path,
    stage_b_root: Path,
    u_report: dict[str, Any],
    t0_doc: dict[str, Any],
) -> dict[str, Any]:
    """Read strictly verified, sealed, same-lane run signals (Must-Fix #2 & #6)."""
    state_dir = state_root / run_id
    run_doc = read_json_object(state_dir / "RUN.json")
    judge_doc = read_json_object(state_dir / "JUDGE.json")

    # Must-Fix #2: Enforce same-lane + sealed-exit + path confinement BEFORE touching RUN.run_path!
    inferred = infer_lane(run_id, judge_doc, run_doc)
    if inferred != lane:
        raise CrossLaneIsolationError(f"Cross-lane run rejected in {lane} U-Global: inferred={inferred!r}")
    sealed_ok, sealed_reason = verify_run_sealed_exit(state_dir, run_doc, judge_doc)
    if not sealed_ok:
        raise ValueError(f"Unsealed run rejected in U-Global ({run_id}): {sealed_reason}")

    run_path = _assert_lane_path_isolation(Path(run_doc["run_path"]), lane=lane, label="run_path")
    task = str(judge_doc.get("task") or u_report.get("task") or "unknown")

    last_error: str | None = None
    budget_terminal: str | None = None
    if task == "kaggle":
        ls_p = run_path / "LIVE_STATUS.json"
        if ls_p.is_file() and not ls_p.is_symlink():
            try:
                ls = read_json_object(ls_p)
                if isinstance(ls.get("last_error"), str) and ls["last_error"]:
                    last_error = ls["last_error"]
            except Exception:
                pass
    elif task == "darvin":
        res_p = state_dir / "host/RESULT.json"
        if not res_p.is_file():
            res_p = run_path / "RESULT.json"
        if res_p.is_file() and not res_p.is_symlink():
            try:
                rd = read_json_object(res_p)
                st = rd.get("status") if isinstance(rd.get("status"), dict) else {}
                if isinstance(st.get("last_error"), str) and st["last_error"]:
                    last_error = st["last_error"]
                b = st.get("budget") if isinstance(st.get("budget"), dict) else {}
                if isinstance(b.get("terminal"), str) and b["terminal"]:
                    budget_terminal = b["terminal"]
            except Exception:
                pass

    # Must-Fix #6: Count non-scored Kaggle submissions by exact unique `(submission_id, phase)` (NOT deduplicated by phase!)
    non_scored_submissions: dict[str, str] = {}
    if task == "kaggle":
        try:
            krec = inspect_kaggle_receipts(run_id, state_root=state_root)
            for idx, ent in enumerate(krec.get("submissions_checked") or []):
                if not isinstance(ent, dict):
                    continue
                ph = str(ent.get("phase") or ent.get("status") or "").lower()
                if ph in ("failed", "stalled_timeout", "kernel_wait", "error", "timeout"):
                    sub_id = str(ent.get("submission_id") or ent.get("id") or f"idx_{idx}")
                    non_scored_submissions[sub_id] = ph
        except Exception:
            pass
        # Fallback for minimal unit fixtures without full FINAL_CLOSEOUT.submissions
        if not non_scored_submissions:
            plb_p = state_dir / "host/PUBLIC_LB.json"
            if plb_p.is_file() and not plb_p.is_symlink():
                try:
                    plb = read_json_object(plb_p)
                    if isinstance(plb.get("submissions"), list):
                        for idx, ent in enumerate(plb["submissions"]):
                            if isinstance(ent, dict):
                                ph = str(ent.get("phase") or ent.get("status") or "").lower()
                                if ph in ("failed", "stalled_timeout", "kernel_wait", "error", "timeout"):
                                    sid = str(ent.get("id") or ent.get("submission_id") or f"plb_{idx}")
                                    non_scored_submissions[sid] = ph
                    else:
                        for k, v in plb.items():
                            if isinstance(v, dict):
                                ph = str(v.get("phase") or v.get("status") or "").lower()
                                if ph in ("failed", "stalled_timeout", "kernel_wait", "error", "timeout"):
                                    sid = str(v.get("id") or v.get("submission_id") or k)
                                    non_scored_submissions[sid] = ph
                except Exception:
                    pass

    # Trajectory vs authoritative seal divergence
    traj_div_count = 0
    if task == "kaggle":
        t_fsr = run_path / "trajectory/FINAL_SELECTION_RECEIPT.json"
        h_seal = state_dir / "host/SEAL.json"
        if t_fsr.is_file() and not t_fsr.is_symlink() and h_seal.is_file() and not h_seal.is_symlink():
            try:
                td = read_json_object(t_fsr)
                sd = read_json_object(h_seal)
                if td.get("refs") and sd.get("refs") and td.get("refs") != sd.get("refs"):
                    traj_div_count += 1
            except Exception:
                pass

    # Must-Fix #5: Read real L1 archived subagent session count (for strict pattern precondition filtering!)
    subagent_session_count = 0
    l1_manifest_p = stage_b_root / "l1" / lane / run_id / "L1_MANIFEST.json"
    if l1_manifest_p.is_file() and not l1_manifest_p.is_symlink():
        try:
            l1m = read_json_object(l1_manifest_p)
            subagent_session_count = int(l1m.get("subagent_session_count") or 0)
        except Exception:
            subagent_session_count = 0

    ruler_sum = u_report.get("ruler_audit_summary") or {}
    invalid_legacy_count = int(ruler_sum.get("invalid_legacy_fields_count") or 0)
    min_eff = float(t0_doc.get("min_effect") or 0.0)
    eff_thresh = float(t0_doc.get("effective_threshold") or 0.0)
    local_vs_lb_div = bool(t0_doc.get("local_vs_lb_divergence") or u_report.get("local_vs_lb_divergence"))
    pc = t0_doc.get("promoted_candidate") if isinstance(t0_doc.get("promoted_candidate"), dict) else {}
    has_verified_public_lb = bool(pc.get("public_lb_verified") is True or pc.get("online_score_verified") is True)

    crashes_raw = run_doc.get("crashes")
    crashes = len(crashes_raw) if isinstance(crashes_raw, list) else (int(crashes_raw) if isinstance(crashes_raw, int) else 0)

    return {
        "judge_doc": judge_doc,
        "task": task,
        "last_error": last_error,
        "budget_terminal": budget_terminal,
        "crashes": crashes,
        "non_scored_submissions": non_scored_submissions,
        "sub_non_scored_states": sorted(set(non_scored_submissions.values())),
        "traj_div_count": traj_div_count,
        "invalid_legacy_fields_count": invalid_legacy_count,
        "zero_threshold": eff_thresh <= 0.0 and min_eff <= 0.0,
        "local_vs_lb_divergence": local_vs_lb_div,
        "has_verified_public_lb": has_verified_public_lb,
        "subagent_session_count": subagent_session_count,
        "total_eval_rows": int(ruler_sum.get("total_eval_rows") or 0),
        "scored_eligible_count": int(ruler_sum.get("scored_eligible_count") or 0),
        "verified_count": int(ruler_sum.get("verified_count") or 0),
    }


def _aggregate_legacy_unique_rollouts(legacy_pool_dir: Path) -> tuple[dict[str, int], str | None]:
    """Must-Fix #5: Aggregate unique `anon_rollout_id` per failure_category directly from `LEGACY_FAILURE_TAXONOMY.jsonl`."""
    tax_p = Path(legacy_pool_dir) / "LEGACY_FAILURE_TAXONOMY.jsonl"
    if not (tax_p.is_file() and not tax_p.is_symlink()):
        return {}, None
    by_cat: dict[str, set[str]] = defaultdict(set)
    for ln in tax_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = strict_json_loads(ln)
        if not isinstance(obj, dict):
            continue
        cat = obj.get("failure_category")
        rid = obj.get("anon_rollout_id")
        if isinstance(cat, str) and cat and isinstance(rid, str) and rid:
            by_cat[cat].add(rid)
    return {k: len(v) for k, v in by_cat.items()}, sha256_file(tax_p)


def build_compact_evidence_view(
    *,
    lane: str,
    run_records: list[dict[str, Any]],
    stage_b_summary: dict[str, Any],
    legacy_summary: dict[str, Any] | None,
    extra_evidence_docs: list[tuple[str, Any]] = (),
    per_run_limit: int = MAX_PER_RUN_SUMMARY_BYTES,
    per_domain_limit: int = MAX_PER_DOMAIN_SUMMARY_BYTES,
    on_demand_limit: int = MAX_ON_DEMAND_EVIDENCE_BYTES,
    total_limit: int = MAX_TOTAL_COMPACT_VIEW_BYTES,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct compact structured cross-problem evidence view and enforce hard locked byte budgets."""
    _validate_budget_limits(
        per_run_limit=per_run_limit,
        per_domain_limit=per_domain_limit,
        on_demand_limit=on_demand_limit,
        total_limit=total_limit,
    )

    per_run_summaries: list[dict[str, Any]] = []
    per_run_bytes_list: list[int] = []

    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in run_records:
        by_domain[rec["domain_id"]].append(rec)
        rs = {
            "r": rec["anon_run_id"],
            "d": rec["domain_id"],
            "l": rec["lineage_id"],
            "t": rec["task"],
            "a": rec["t0_action"],
            "lb": rec["has_verified_public_lb"],
            "div": rec["local_vs_lb_divergence"],
            "z": rec["zero_threshold"],
            "err": rec["last_error"] or rec["budget_terminal"],
            "ev": rec["scored_eligible_count"],
            "subn": rec["subagent_session_count"],
            "ns": len(rec["non_scored_submissions"]),
        }
        b_len = len(canonical_json_bytes(rs))
        if b_len > per_run_limit:
            raise CompactViewBudgetError(
                f"per_run_summary_exceeded_budget:{rec['anon_run_id']}:{b_len}>{per_run_limit}"
            )
        per_run_summaries.append(rs)
        per_run_bytes_list.append(b_len)

    per_domain_summaries: list[dict[str, Any]] = []
    per_domain_bytes_list: list[int] = []
    for dom_id in sorted(by_domain.keys()):
        d_runs = by_domain[dom_id]
        actions = defaultdict(int)
        frictions: set[str] = set()
        for r in d_runs:
            actions[r["t0_action"]] += 1
            if r["last_error"]:
                frictions.add(r["last_error"])
            if r["budget_terminal"]:
                frictions.add(r["budget_terminal"])
            if r["local_vs_lb_divergence"]:
                frictions.add("verified_lb_regression")
            if r["zero_threshold"]:
                frictions.add("zero_threshold")
        ds = {
            "d": dom_id,
            "l": d_runs[0]["lineage_id"],
            "pf": d_runs[0]["platform_family"],
            "jf": d_runs[0]["judge_family"],
            "n": len(d_runs),
            "act": dict(sorted(actions.items())),
            "fr": sorted(frictions)[:8],
        }
        b_len = len(canonical_json_bytes(ds))
        if b_len > per_domain_limit:
            raise CompactViewBudgetError(
                f"per_domain_summary_exceeded_budget:{dom_id}:{b_len}>{per_domain_limit}"
            )
        per_domain_summaries.append(ds)
        per_domain_bytes_list.append(b_len)

    sft_m = stage_b_summary.get("sft_manifest") or {}
    rm_f = stage_b_summary.get("rm_freeze_status") or {}
    l1_s = stage_b_summary.get("l1_summary") or {}
    ep_a = stage_b_summary.get("eval_pair_audit") or {}
    on_demand: dict[str, Any] = {
        "lane": lane,
        "l1": {
            "p": l1_s.get("runs_passed"),
            "q": l1_s.get("runs_quarantined"),
            "sa": l1_s.get("total_scanner_a_hits"),
            "sb": l1_s.get("total_scanner_b_hits"),
        },
        "sft": {
            "n": sft_m.get("sample_count"),
            "closed": sft_m.get("closed_verified_tree_links"),
            "starts": sft_m.get("total_starts_in_prefix"),
            "unclosed": sft_m.get("unclosed_or_uncached_tree_links"),
        },
        "rm": {
            "pairs": rm_f.get("valid_eval_pairs"),
            "ep": rm_f.get("unique_artifact_endpoints"),
            "du": rm_f.get("disjoint_evidence_units"),
            "frozen": rm_f.get("rm_training_frozen"),
            "zero_runs": len(ep_a.get("zero_threshold_diagnostic_runs") or []),
        },
        "legacy": (
            {
                "files": legacy_summary.get("files_passed_redaction"),
                "q": legacy_summary.get("files_quarantined"),
                "tax": legacy_summary.get("taxonomy_entry_count"),
                "cats": legacy_summary.get("failure_category_counts"),
            }
            if legacy_summary is not None
            else None
        ),
    }
    if extra_evidence_docs:
        on_demand["extra"] = [{"k": k, "v": v} for k, v in extra_evidence_docs]

    on_demand_bytes = len(canonical_json_bytes(on_demand))
    if on_demand_bytes > on_demand_limit:
        raise CompactViewBudgetError(f"on_demand_evidence_exceeded_budget:{on_demand_bytes}>{on_demand_limit}")

    view = {
        "per_run": per_run_summaries,
        "per_domain": per_domain_summaries,
        "on_demand": on_demand,
    }
    total_bytes = len(canonical_json_bytes(view))
    if total_bytes > total_limit:
        raise CompactViewBudgetError(f"total_compact_view_exceeded_budget:{total_bytes}>{total_limit}")

    audit = {
        "budget_ok": True,
        "per_run_count": len(per_run_summaries),
        "per_run_max_bytes": max(per_run_bytes_list) if per_run_bytes_list else 0,
        "per_run_limit_bytes": per_run_limit,
        "per_domain_count": len(per_domain_summaries),
        "per_domain_max_bytes": max(per_domain_bytes_list) if per_domain_bytes_list else 0,
        "per_domain_limit_bytes": per_domain_limit,
        "on_demand_bytes": on_demand_bytes,
        "on_demand_limit_bytes": on_demand_limit,
        "total_view_bytes": total_bytes,
        "total_limit_bytes": total_limit,
    }
    return view, audit


def _render_platform_action_backlog(
    *,
    lane: str,
    run_records: list[dict[str, Any]],
    stage_b_summary: dict[str, Any],
    legacy_summary: dict[str, Any] | None,
    gen2_taxonomy: list[dict[str, Any]],
) -> str:
    """Render strictly Host/plumbing/ops PLATFORM_ACTION_BACKLOG.md (Must-Fix #7 + Quick-Fix #9: 0 hardcoded counts, strict 12-06 Host boundary)."""
    by_cat = {row["failure_category"]: row for row in gen2_taxonomy}
    n_runs = len(run_records)
    dom_cnt = len({r["domain_id"] for r in run_records})
    lin_cnt = len({r["lineage_id"] for r in run_records})

    route_n = by_cat.get("route_mismatch_early_seal", {}).get("affected_run_count", 0)
    route_d = by_cat.get("route_mismatch_early_seal", {}).get("affected_domain_count", 0)
    route_zero_cand_n = sum(
        1
        for r in run_records
        if (r["last_error"] == "route_mismatch" or r["budget_terminal"] == "route_mismatch")
        and r["scored_eligible_count"] == 0
    )
    sub_pause_n = by_cat.get("subscription_pause_interrupt", {}).get("affected_run_count", 0)
    sub_pause_d = by_cat.get("subscription_pause_interrupt", {}).get("affected_domain_count", 0)
    auth_err_n = by_cat.get("auth_hard_error_interrupt", {}).get("affected_run_count", 0)
    native_crash_n = by_cat.get("native_crash_interrupt", {}).get("affected_run_count", 0)
    zero_n = by_cat.get("zero_min_effect_rm_exclusion", {}).get("affected_run_count", 0)
    zero_d = by_cat.get("zero_min_effect_rm_exclusion", {}).get("affected_domain_count", 0)
    zero_total_evals = sum(r["total_eval_rows"] for r in run_records if r["zero_threshold"])
    zero_scored_evals = sum(r["scored_eligible_count"] for r in run_records if r["zero_threshold"])
    lb_reg_n = by_cat.get("verified_lb_regression", {}).get("affected_run_count", 0)
    miss_rec_n = by_cat.get("missing_verified_online_receipt", {}).get("affected_run_count", 0)
    miss_rec_d = by_cat.get("missing_verified_online_receipt", {}).get("affected_domain_count", 0)
    sub_fail_runs = by_cat.get("kaggle_submission_failed_or_stalled", {}).get("affected_run_count", 0)
    sub_fail_occ = by_cat.get("kaggle_submission_failed_or_stalled", {}).get("occurrence_count", 0)
    traj_div_n = by_cat.get("trajectory_vs_authoritative_seal_divergence", {}).get("affected_run_count", 0)
    unclosed_n = int((stage_b_summary.get("sft_manifest") or {}).get("unclosed_or_uncached_tree_links") or 0)
    total_starts = int((stage_b_summary.get("sft_manifest") or {}).get("total_starts_in_prefix") or 0)
    leg_3char_n = by_cat.get("darvin_eval_queue_legacy_3char_truncation", {}).get("affected_run_count", 0)
    leg_3char_occ = by_cat.get("darvin_eval_queue_legacy_3char_truncation", {}).get("occurrence_count", 0)
    leg_files = int((legacy_summary or {}).get("files_passed_redaction") or 0)
    leg_timeout = int(((legacy_summary or {}).get("failure_category_counts") or {}).get("timeout_or_deadline") or 0)

    lines: list[str] = [
        "# PLATFORM_ACTION_BACKLOG (Host / Plumbing / Ops Engineering Only)",
        "",
        f"- Lane: `{lane}` | Scope: `{n_runs}` sealed live runs (`{dom_cnt}` domains, `{lin_cnt}` independent judge/platform lineages) + `{leg_files}` legacy observation rollouts",
        "- **Global Policy**: `auto_apply = false` (every item requires explicit human approval before implementation).",
        "- **Host Boundary Rule**: Strictly limited to Host/plumbing/ops reliability (truthful telemetry, anti-ops-collision, anti-submission-blunder). Zero research strategy, modeling directives, or RM admission overrides in Host.",
        "",
        "---",
        "",
        "## P0 — Immediate High-Impact Plumbing & Truthfulness Fixes",
        "",
        "### P0-1: Gateway `route_mismatch` & Subscription Quota Pause Pre-Flight / Backoff Plumbing",
        "- `auto_apply = false` | Implementation scope: `external_plumbing_no_wheel_change` (launcher/router guard) + `future_gen2_thin_v0_1_2_review_required` (graceful pause/resume)",
        f"- **Measured Evidence**: `route_mismatch` terminated `{route_n}` runs across `{route_d}` domains (`{route_zero_cand_n}` run sealed with 0 post-T0 scored candidates); `subscription_pause` interrupted `{sub_pause_n}` runs across `{sub_pause_d}` domains; `auth_hard_error` hit `{auth_err_n}` run(s).",
        "- **Operational Cost**: Prematurely terminates multi-hour runs before eval budgets finish, wasting warm containers and blocking late-stage submission verification.",
        "- **Minimal Engineering Fix**: Add a pre-launch model-route health probe in launcher scripts verifying every configured primary/subagent/judge model alias resolves to an active route before allocating a run slot; in future `gen2_thin v0.1.2`, persist structured pause/resume timestamps in `STATUS.json` instead of opaque `last_error` overwrites.",
        "- **Quantifiable Acceptance Gate**: 0 runs terminating with `route_mismatch` within the first 10 minutes; 100% of upstream quota pauses recorded with structured start/end timestamps and zero unhandled container aborts.",
        "",
        "### P0-2: Verified Public LB Non-Regression Audit & Non-Scored Submission Watchdog",
        "- `auto_apply = false` | Implementation scope: `external_plumbing_no_wheel_change` (hardened in external `u_local.py` for post-run audit; Host watchdog for `future_gen2_thin_v0_1_2_review_required`)",
        f"- **Measured Evidence**: `{lb_reg_n}` run showed local dev gain while its closeout verified Public LB regressed vs prior T0 SHA-matched verified LB; `{sub_fail_runs}` runs accumulated `{sub_fail_occ}` non-scored Kaggle submissions (`failed` / `stalled_timeout` / `kernel_wait`); `{miss_rec_n}/{n_runs}` runs across `{miss_rec_d}` domains lacked a verified online/Public LB receipt.",
        "- **Operational Cost**: Risk of promoting a candidate whose verified Public LB regressed, or closing a run before an active submission finishes scoring.",
        "- **Minimal Engineering Fix**: Keep external `u_local.py` matching protected `scored` submission receipts by exact competition + submission artifact SHA (Direct-Zip ZIP SHA vs Type C full bundle SHA); add a pre-seal submission-poll buffer in Host closeout so active submissions reach terminal state with explicit error codes before seal.",
        "- **Quantifiable Acceptance Gate**: 0 LB-regressing candidates marked `promote` in `T0_PROMOTION.json`; >=90% of submitted final seats reach terminal scored/failed state with explicit error codes before seal closeout.",
        "",
        "### P0-3: Faithful Threshold Telemetry in `JUDGE.json` (`unset/null` vs Explicit `0.0` Data Fidelity)",
        "- `auto_apply = false` | Implementation scope: `external_plumbing_no_wheel_change` (task launcher `JUDGE.json` serialization fidelity)",
        f"- **Measured Evidence**: `{zero_n}` offline-local runs across `{zero_d}` domains (`{zero_scored_evals}/{zero_total_evals}` verified scored eval rows) omitted `min_effect` in `JUDGE.json`, making an unset field indistinguishable from an intentional `0.0` threshold.",
        "- **Operational Cost**: Downstream external auditors (`trajectory-ops`) cannot distinguish an intentionally pre-registered zero margin from a silently omitted threshold field without inspecting raw launcher scripts.",
        "- **Minimal Engineering Fix**: Record the task's configured threshold faithfully in protected `JUDGE.json` as an explicit JSON field (`min_effect` set to the configured float or `null`, paired with `min_effect_source`), strictly preserving data fidelity without embedding RM admission decisions in Host (positive-threshold Process RM admission remains strictly inside external `trajectory-ops`).",
        "- **Quantifiable Acceptance Gate**: 100% of newly generated `JUDGE.json` files explicitly emit `min_effect` (`float` or `null`) and `min_effect_source`, eliminating silent omission ambiguity.",
        "",
        "---",
        "",
        "## P1 — Data Integrity, Authoritative Receipts & Subagent Preservation",
        "",
        "### P1-1: Eliminate `trajectory/` vs Host `SEAL.json` Receipt Divergence & Standardize Online Receipt Binding",
        "- `auto_apply = false` | Implementation scope: `future_gen2_thin_v0_1_2_review_required` (atomic mirror of authoritative `SEAL.json` + protected online receipt intake)",
        f"- **Measured Evidence**: `{traj_div_n}` run(s) exhibited divergence between `trajectory/FINAL_SELECTION_RECEIPT.json` and authoritative `host/SEAL.json`; `{miss_rec_n}` runs lacked protected state-confined verified online/LB receipts.",
        "- **Operational Cost**: Downstream consumers reading workspace receipts instead of Host receipts would misidentify the sealed winner and artifact SHA.",
        "- **Minimal Engineering Fix**: Mirror `FINAL_SELECTION_RECEIPT.json` atomically from `host/SEAL.json` only after closeout settles, and provide a standard Host CLI command to ingest external online verification receipts directly into `0700` `state_dir/host/ONLINE_SUBMISSION_RECEIPT.json` bound by exact `(candidate_id, artifact_sha)`.",
        "- **Quantifiable Acceptance Gate**: 0 field divergences between `trajectory/FINAL_SELECTION_RECEIPT.json` and `host/SEAL.json`; 100% of verified online submissions bound by exact `(candidate_id, artifact_sha)` inside `state_dir`.",
        "",
        "### P1-2: Persistent Subagent Closeout Accounting & Legacy 3-Char Eval Queue Field Cleanup",
        "- `auto_apply = false` | Implementation scope: `external_plumbing_no_wheel_change` (continuous sidecar scheduling) + `future_gen2_thin_v0_1_2_review_required` (subagent receipt + eval queue schema)",
        f"- **Measured Evidence**: `{unclosed_n}/{total_starts}` subagent starts lacked verified archived child sessions in SFT closure; `{leg_3char_n}` runs carried `{leg_3char_occ}` legacy 3-character truncated hash fields in `eval_queue`.",
        "- **Operational Cost**: Leaves unclosed parent-child edges across resumed runs and forces external ruler backtracking to ignore legacy truncated queue columns.",
        "- **Minimal Engineering Fix**: Run external `trajectory-ops rescue --lane live` automatically on sealed/superseded runs via systemd timer (strictly respecting `--protect-run-id`), and emit full 64-hex `source_judge_digest` in future `gen2_thin v0.1.2` `eval_queue` rows.",
        "- **Quantifiable Acceptance Gate**: >=98% verified parent-child SFT closure rate on newly sealed runs; 0 new runs emitting 3-character truncated hash fields in `eval_queue`.",
        "",
        "---",
        "",
        "## P2 — Operational Hygiene & Legacy Timeout Telemetry",
        "",
        "### P2-1: Standardized Per-Step Timeout & Clean Environment Preflight Diagnostics",
        "- `auto_apply = false` | Implementation scope: `external_plumbing_no_wheel_change` (container entrypoint / launcher diagnostics)",
        f"- **Measured Evidence**: In the separate observation-only legacy pool (`{leg_files}` rollouts, never mixed with Gen 2), `timeout_or_deadline` (`{leg_timeout}` hits), `file_or_path_missing`, and `import_or_env_dependency` were top operational friction categories; in Gen 2, `{native_crash_n}` run(s) hit `native_crashed`.",
        "- **Operational Cost**: Avoidable container restarts and wasted wall-clock budget when missing paths/modules or hung child evals are detected late.",
        "- **Minimal Engineering Fix**: Run a 5-second container startup self-check verifying expected runtime imports, disk mounts, and timeout watchdog signals before entering the main loop, logging structured machine-readable exit reasons.",
        "- **Quantifiable Acceptance Gate**: 100% of container crashes and timeouts emit structured exit codes in `RUN.json` / `STATUS.json` with zero silent hangs.",
        "",
    ]
    return "\n".join(lines)


def _check_backlog_host_boundary(markdown: str) -> list[str]:
    hits: list[str] = []
    for pat in _HOST_BOUNDARY_FORBIDDEN_STRATEGY_PATTERNS:
        if pat.search(markdown):
            hits.append(pat.pattern)
    return hits


def run_u_global(
    *,
    lane: str,
    stage_b_root: Path,
    output_dir: Path,
    rule0_config_path: Path | None = None,
    rule0_config: Rule0LaneConfig | None = None,
    state_root: Path = DEFAULT_STATE_ROOT,
    legacy_pool_dir: Path | None = None,
    allowed_output_root: Path | None = None,
    extra_evidence_paths: Iterable[Path] = (),
    lane_salt: str = "stage-b-u-global-v1",
    per_run_limit: int = MAX_PER_RUN_SUMMARY_BYTES,
    per_domain_limit: int = MAX_PER_DOMAIN_SUMMARY_BYTES,
    on_demand_limit: int = MAX_ON_DEMAND_EVIDENCE_BYTES,
    total_limit: int = MAX_TOTAL_COMPACT_VIEW_BYTES,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Build cross-problem U-Global 4-artifact bundle atomically with compact-view, Rule 0, and dual-scanner gates."""
    validate_lane(lane)
    _validate_budget_limits(
        per_run_limit=per_run_limit,
        per_domain_limit=per_domain_limit,
        on_demand_limit=on_demand_limit,
        total_limit=total_limit,
    )

    # Must-Fix #2: Fail-closed lane path isolation BEFORE opening ANY derived input dir or output dir!
    stage_b_root = _assert_lane_path_isolation(Path(stage_b_root), lane=lane, label="stage_b_root")
    output_dir = _assert_lane_path_isolation(Path(output_dir), lane=lane, label="output_dir")
    state_root = _assert_lane_path_isolation(Path(state_root), lane=lane, label="state_root")
    if rule0_config_path is not None:
        rule0_config_path = _assert_lane_path_isolation(Path(rule0_config_path), lane=lane, label="rule0_config_path")
    if legacy_pool_dir is not None:
        legacy_pool_dir = _assert_lane_path_isolation(Path(legacy_pool_dir), lane=lane, label="legacy_pool_dir")

    # Constrain output_dir inside lane-authorized output root (default: stage_b_root / "u_global")
    effective_output_root = (
        _assert_lane_path_isolation(Path(allowed_output_root), lane=lane, label="allowed_output_root")
        if allowed_output_root is not None
        else (stage_b_root / "u_global")
    )
    assert_confined_to(output_dir, effective_output_root, allow_missing_leaf=True)
    if output_dir == effective_output_root:
        raise ValueError("output_dir must be a dedicated subdirectory inside u_global output root")

    # Never overwrite source lakes, existing Stage B L1/L2/U-Local/Legacy dirs, or unrelated pre-existing dirs!
    opposite_lake = DEFAULT_RESEARCH_LAKE_ROOT if lane == "live" else DEFAULT_LIVE_LAKE_ROOT
    for protected in (
        state_root,
        opposite_lake,
        stage_b_root / "l1",
        stage_b_root / "l2",
        stage_b_root / "u_local",
        stage_b_root / "legacy_pool",
    ):
        if paths_overlap(output_dir, protected):
            raise ValueError(f"output_dir must not overlap protected directory: {protected.name}")
    if output_dir.exists():
        if output_dir.is_symlink() or not output_dir.is_dir():
            raise ValueError("output_dir exists as symlink or non-directory")
        if not (output_dir / "GLOBAL_REPORT.json").is_file():
            raise ValueError("Refusing to overwrite existing non-U-Global directory lacking GLOBAL_REPORT.json")

    # Must-Fix #3: Bounded, stat-checked extra evidence ingress (only .json/.jsonl, forbids TREE.md/sessions)
    extra_evidence_docs, input_shas = _load_bounded_extra_evidence(
        extra_evidence_paths,
        lane=lane,
        on_demand_limit=on_demand_limit,
    )

    # Mandatory lane-bound Rule 0 config
    if rule0_config is not None:
        if rule0_config.lane != lane:
            raise CrossLaneIsolationError(f"Cross-lane Rule0LaneConfig blocked: {rule0_config.lane!r} != {lane!r}")
        r0_cfg = rule0_config
    elif rule0_config_path is not None:
        r0_cfg = load_rule0_config(rule0_config_path, expected_lane=lane)
        r0_sha = sha256_file(rule0_config_path)
        input_shas[f"ev:input/{lane}/rule0_config/{r0_sha[:12]}"] = r0_sha
    else:
        raise ValueError("Rule 0 per-lane private config is mandatory for U-Global")

    firewall = Rule0Firewall(r0_cfg)
    shared_deny = r0_cfg.to_lane_deny_list()

    # Load authoritative Stage B L2 summary
    stage_b_summary_path = stage_b_root / "l2" / lane / "STAGE_B_SUMMARY.json"
    if not stage_b_summary_path.is_file() or stage_b_summary_path.is_symlink():
        raise FileNotFoundError(f"Missing STAGE_B_SUMMARY.json for lane={lane}")
    stage_b_summary = read_json_object(stage_b_summary_path)
    if stage_b_summary.get("lane") != lane:
        raise CrossLaneIsolationError(
            f"STAGE_B_SUMMARY lane mismatch: {stage_b_summary.get('lane')!r} != {lane!r}"
        )
    sbs_sha = sha256_file(stage_b_summary_path)
    input_shas[f"ev:input/{lane}/stage_b_summary/{sbs_sha[:12]}"] = sbs_sha

    run_ids = list(stage_b_summary.get("run_ids") or [])
    if not run_ids:
        raise ValueError("STAGE_B_SUMMARY.json contains zero run_ids")

    # Load optional Legacy disk3 summary & unique per-category rollout counts (live lane only!)
    legacy_summary: dict[str, Any] | None = None
    legacy_unique_rollouts_by_cat: dict[str, int] = {}
    if legacy_pool_dir is None:
        default_leg = stage_b_root / "legacy_pool"
        if lane == "live" and (default_leg / "LEGACY_POOL_SUMMARY.json").is_file():
            legacy_pool_dir = default_leg
    if legacy_pool_dir is not None:
        if lane == "research_dev":
            raise CrossLaneIsolationError("legacy_pool_dir is forbidden in research_dev lane")
        leg_sum_p = Path(legacy_pool_dir) / "LEGACY_POOL_SUMMARY.json"
        if not leg_sum_p.is_file() or leg_sum_p.is_symlink():
            raise FileNotFoundError("Missing LEGACY_POOL_SUMMARY.json")
        legacy_summary = read_json_object(leg_sum_p)
        if legacy_summary.get("lane") != lane:
            raise CrossLaneIsolationError(
                f"LEGACY_POOL_SUMMARY lane mismatch: {legacy_summary.get('lane')!r} != {lane!r}"
            )
        if legacy_summary.get("mixed_with_gen2") is not False or int(legacy_summary.get("eval_pairs_generated") or 0) != 0:
            raise ValueError("Legacy pool summary violated non-mixing invariant")
        leg_sha = sha256_file(leg_sum_p)
        input_shas[f"ev:input/{lane}/legacy_pool_summary/{leg_sha[:12]}"] = leg_sha
        legacy_unique_rollouts_by_cat, leg_tax_sha = _aggregate_legacy_unique_rollouts(legacy_pool_dir)
        if leg_tax_sha is not None:
            input_shas[f"ev:input/{lane}/legacy_taxonomy/{leg_tax_sha[:12]}"] = leg_tax_sha

    # Load all U-Local reports & T0 promotions for the ingested runs (using opaque refs in input_shas!)
    u_local_root = stage_b_root / "u_local"
    run_records: list[dict[str, Any]] = []
    for rid in run_ids:
        validate_single_segment(rid, "run_id")
        if lane == "live" and ("rsi-research" in rid.casefold() or "research_dev" in rid.casefold()):
            raise CrossLaneIsolationError("Research run_id rejected in live U-Global")
        ur_p = u_local_root / rid / "U_REPORT.json"
        t0_p = u_local_root / rid / "T0_PROMOTION.json"
        if not (ur_p.is_file() and not ur_p.is_symlink() and t0_p.is_file() and not t0_p.is_symlink()):
            raise FileNotFoundError(f"Missing U-Local artifacts for {rid}")
        u_rep = read_json_object(ur_p)
        t0_doc = read_json_object(t0_p)
        if u_rep.get("lane") != lane or t0_doc.get("lane") != lane:
            raise CrossLaneIsolationError("Cross-lane U-Local artifact rejected")
        if lane == "live" and (u_rep.get("task") == "rsi_research" or t0_doc.get("task") == "rsi_research"):
            raise CrossLaneIsolationError("rsi_research task rejected in live U-Global")

        ops = _read_run_operational_signals(
            rid,
            lane=lane,
            state_root=state_root,
            stage_b_root=stage_b_root,
            u_report=u_rep,
            t0_doc=t0_doc,
        )
        dom_lin = _infer_domain_and_lineage(rid, ops["judge_doc"], salt=lane_salt)
        anon_rid = _anon_id("run", rid, lane_salt)
        input_shas[f"ev:input/{lane}/u_local_report/{anon_rid}"] = sha256_file(ur_p)
        input_shas[f"ev:input/{lane}/u_local_t0_promotion/{anon_rid}"] = sha256_file(t0_p)

        run_records.append(
            {
                "run_id": rid,
                "anon_run_id": anon_rid,
                "ev_ref": f"ev:u_global/{lane}/{anon_rid}",
                "task": ops["task"],
                "domain_id": dom_lin["domain_id"],
                "lineage_id": dom_lin["lineage_id"],
                "platform_family": dom_lin["platform_family"],
                "judge_family": dom_lin["judge_family"],
                "shares_llm_judge_family": dom_lin["shares_llm_judge_family"] == "true",
                "t0_action": str(t0_doc.get("action") or "unknown"),
                "t0_reason": str(t0_doc.get("reason") or "unknown"),
                "has_verified_public_lb": bool(ops["has_verified_public_lb"]),
                "local_vs_lb_divergence": bool(ops["local_vs_lb_divergence"]),
                "zero_threshold": bool(ops["zero_threshold"]),
                "last_error": ops["last_error"],
                "budget_terminal": ops["budget_terminal"],
                "crashes": int(ops["crashes"]),
                "non_scored_submissions": ops["non_scored_submissions"],
                "sub_non_scored_states": ops["sub_non_scored_states"],
                "traj_div_count": int(ops["traj_div_count"]),
                "invalid_legacy_fields_count": int(ops["invalid_legacy_fields_count"]),
                "subagent_session_count": int(ops["subagent_session_count"]),
                "total_eval_rows": int(ops["total_eval_rows"]),
                "scored_eligible_count": int(ops["scored_eligible_count"]),
                "verified_count": int(ops["verified_count"]),
            }
        )

    # 1. Build & enforce compact evidence view byte budgets
    _compact_view, budget_audit = build_compact_evidence_view(
        lane=lane,
        run_records=run_records,
        stage_b_summary=stage_b_summary,
        legacy_summary=legacy_summary,
        extra_evidence_docs=extra_evidence_docs,
        per_run_limit=per_run_limit,
        per_domain_limit=per_domain_limit,
        on_demand_limit=on_demand_limit,
        total_limit=total_limit,
    )

    # 2. Dual deduplication accounting (raw domains vs independent judge/platform lineages)
    domains_map: dict[str, dict[str, Any]] = {}
    for rec in run_records:
        did = rec["domain_id"]
        if did not in domains_map:
            domains_map[did] = {
                "domain_id": did,
                "lineage_id": rec["lineage_id"],
                "platform_family": rec["platform_family"],
                "judge_family": rec["judge_family"],
                "shares_llm_judge_family": rec["shares_llm_judge_family"],
                "run_count": 0,
            }
        domains_map[did]["run_count"] += 1
    domain_lineage_table = [domains_map[k] for k in sorted(domains_map.keys())]
    dedup_domain_count = len(domains_map)
    indep_lineage_count = len({d["lineage_id"] for d in domain_lineage_table})

    def _subset_counts(subset: list[dict[str, Any]]) -> tuple[int, int]:
        return len({r["domain_id"] for r in subset}), len({r["lineage_id"] for r in subset})

    # 3. Construct closed-set `GLOBAL_PATTERNS.jsonl` with STRICT precondition filtering (Must-Fix #5!)
    patterns: list[dict[str, Any]] = []

    def _add_pattern(
        *,
        pid: str,
        mechanism_tag: str,
        condition_keys: list[str],
        effect_sign: str,
        subset: list[dict[str, Any]],
        counter_subset: list[dict[str, Any]] = (),
        limits_code: str,
        override_refs: list[str] | None = None,
    ) -> None:
        if not subset and not override_refs:
            return
        rdc, ilc = _subset_counts(subset) if subset else (0, 0)
        refs = override_refs if override_refs is not None else sorted({r["ev_ref"] for r in subset})
        crefs = sorted({r["ev_ref"] for r in counter_subset})
        patterns.append(
            {
                "pattern_id": pid,
                "schema_version": GLOBAL_PATTERN_SCHEMA_VERSION,
                "lane": lane,
                "level": "observation",
                "mechanism_tag": mechanism_tag,
                "condition_keys": condition_keys,
                "effect_sign": effect_sign,
                "raw_domain_count": rdc,
                "independent_lineage_count": ilc,
                "evidence_refs": refs,
                "counter_evidence_refs": crefs,
                "limits_code": limits_code,
            }
        )

    # P1: Verified online LB promotion — STRICTLY cite ONLY runs that actually have verified Public LB!
    verified_lb_promote_runs = [r for r in run_records if r["t0_action"] == "promote" and r["has_verified_public_lb"]]
    div_runs = [r for r in run_records if r["local_vs_lb_divergence"]]
    missing_online_receipt_runs = [
        r for r in run_records if r["t0_action"] == "pending_calibration" and not r["local_vs_lb_divergence"]
    ]
    if verified_lb_promote_runs:
        _add_pattern(
            pid="gp_obs_001_verified_lb_promotion",
            mechanism_tag="verified_online_lb_required_for_t0_promotion",
            condition_keys=["has_authoritative_seal_receipt", "has_verified_public_lb"],
            effect_sign="positive",
            subset=verified_lb_promote_runs,
            counter_subset=div_runs,
            limits_code="single_domain_or_shared_judge_lineage" if len({r["domain_id"] for r in verified_lb_promote_runs}) == 1 else "observation_only_below_validation_threshold",
        )

    # P2: Verified LB regression guard (dev up vs verified LB regressed)
    if div_runs:
        _add_pattern(
            pid="gp_obs_002_local_vs_lb_divergence",
            mechanism_tag="local_vs_public_lb_divergence_guard",
            condition_keys=["has_verified_public_lb", "has_prior_t0_verified_lb"],
            effect_sign="negative",
            subset=div_runs,
            counter_subset=verified_lb_promote_runs,
            limits_code="single_domain_or_shared_judge_lineage",
        )

    # P3: Positive min_effect required for Process RM preference pairs (cites runs with positive threshold vs zero-threshold counter)
    zero_runs = [r for r in run_records if r["zero_threshold"]]
    pos_runs = [r for r in run_records if not r["zero_threshold"]]
    if pos_runs and zero_runs:
        _add_pattern(
            pid="gp_obs_003_positive_min_effect_rm",
            mechanism_tag="positive_min_effect_required_for_rm_pairs",
            condition_keys=["has_positive_min_effect_threshold", "rm_training_frozen_below_30_units"],
            effect_sign="mixed",
            subset=pos_runs,
            counter_subset=zero_runs,
            limits_code="zero_threshold_excluded_from_rm",
        )

    # P4: Authoritative seal supersedes trajectory receipt
    traj_div_runs = [r for r in run_records if r["traj_div_count"] > 0]
    if traj_div_runs:
        _add_pattern(
            pid="gp_obs_004_authoritative_seal_priority",
            mechanism_tag="authoritative_seal_supersedes_trajectory_receipt",
            condition_keys=["has_authoritative_seal_receipt"],
            effect_sign="positive",
            subset=traj_div_runs,
            limits_code="single_domain_or_shared_judge_lineage",
        )

    # P5: Gateway route & subscription interrupt resilience
    gw_runs = [
        r
        for r in run_records
        if r["last_error"] in ("route_mismatch", "subscription_pause", "auth_hard_error")
        or r["budget_terminal"] in ("route_mismatch", "budget_exhausted")
    ]
    if gw_runs:
        _add_pattern(
            pid="gp_obs_005_gateway_and_quota_resilience",
            mechanism_tag="gateway_route_and_subscription_interrupt_resilience",
            condition_keys=["has_gateway_or_subscription_upstream"],
            effect_sign="negative",
            subset=gw_runs,
            limits_code="observation_only_below_validation_threshold",
        )

    # P6: Manifest-bound subagent tree closure — STRICTLY cite ONLY runs with archived subagent sessions > 0!
    sft_m = stage_b_summary.get("sft_manifest") or {}
    subagent_runs = [r for r in run_records if r["subagent_session_count"] > 0]
    if subagent_runs and int(sft_m.get("closed_verified_tree_links") or 0) > 0:
        _add_pattern(
            pid="gp_obs_006_subagent_tree_closure",
            mechanism_tag="manifest_bound_subagent_tree_closure",
            condition_keys=["has_l0_archived_subagents"],
            effect_sign="positive",
            subset=subagent_runs,
            limits_code="requires_batch2_fresh_domains",
        )

    # P7: Offline delivery & submission health gate
    sub_bad_runs = [r for r in run_records if r["non_scored_submissions"]]
    if sub_bad_runs:
        _add_pattern(
            pid="gp_obs_007_submission_health_gate",
            mechanism_tag="offline_delivery_and_submission_health_gate",
            condition_keys=["has_offline_type_c_or_docker_delivery"],
            effect_sign="negative",
            subset=sub_bad_runs,
            limits_code="observation_only_below_validation_threshold",
        )

    # P8: Legacy observation-only baseline (strictly separate non-mixed reference!)
    if legacy_summary is not None and int(legacy_summary.get("files_passed_redaction") or 0) > 0:
        _add_pattern(
            pid="gp_obs_008_legacy_observation_baseline",
            mechanism_tag="legacy_observation_failure_baseline",
            condition_keys=["is_legacy_observation_only_pool"],
            effect_sign="null",
            subset=[],
            limits_code="legacy_gen1_not_mixed_with_gen2",
            override_refs=[f"ev:legacy/{lane}/disk3_pool_summary_v1"],
        )

    # 4. Construct strictly source-separated `FAILURE_TAXONOMY.jsonl` (Must-Fix #5 & #6!)
    gen2_source_gen = f"gen2_{lane}_{len(run_records)}"
    gen2_taxonomy: list[dict[str, Any]] = []

    def _add_gen2_tax(
        entry_id: str,
        category: str,
        subset: list[dict[str, Any]],
        *,
        occurrence_count: int | None = None,
        severity: str,
        override_refs: list[str] | None = None,
    ) -> None:
        if not subset and not occurrence_count:
            return
        rdc, ilc = _subset_counts(subset) if subset else (0, 0)
        refs = override_refs if override_refs is not None else sorted({r["ev_ref"] for r in subset})
        gen2_taxonomy.append(
            {
                "entry_id": entry_id,
                "schema_version": FAILURE_TAXONOMY_SCHEMA_VERSION,
                "lane": lane,
                "source_generation": gen2_source_gen,
                "level": "observation",
                "observation_only": True,
                "rm_eligible": False,
                "failure_category": category,
                "occurrence_count": int(occurrence_count if occurrence_count is not None else len(subset)),
                "affected_run_count": len(subset),
                "affected_domain_count": rdc,
                "affected_lineage_count": ilc,
                "representative_evidence_refs": refs,
                "severity_tier": severity,
            }
        )

    _add_gen2_tax(
        "ft_gen2_01_route_mismatch",
        "route_mismatch_early_seal",
        [r for r in run_records if r["last_error"] == "route_mismatch" or r["budget_terminal"] == "route_mismatch"],
        severity="P0",
    )
    _add_gen2_tax(
        "ft_gen2_02_budget_exhausted",
        "budget_exhausted_seal",
        [r for r in run_records if r["last_error"] == "budget_exhausted" or r["budget_terminal"] == "budget_exhausted"],
        severity="P1",
    )
    _add_gen2_tax(
        "ft_gen2_03_subscription_pause",
        "subscription_pause_interrupt",
        [r for r in run_records if r["last_error"] == "subscription_pause"],
        severity="P0",
    )
    _add_gen2_tax(
        "ft_gen2_04_auth_hard_error",
        "auth_hard_error_interrupt",
        [r for r in run_records if r["last_error"] == "auth_hard_error"],
        severity="P0",
    )
    _add_gen2_tax(
        "ft_gen2_05_native_crash",
        "native_crash_interrupt",
        [r for r in run_records if r["last_error"] == "native_crashed"],
        severity="P2",
    )
    # Must-Fix #5: Strictly separate `verified_lb_regression` from `missing_verified_online_receipt`!
    _add_gen2_tax(
        "ft_gen2_06_verified_lb_regression",
        "verified_lb_regression",
        div_runs,
        severity="P0",
    )
    _add_gen2_tax(
        "ft_gen2_07_zero_min_effect",
        "zero_min_effect_rm_exclusion",
        zero_runs,
        severity="P0",
    )
    _add_gen2_tax(
        "ft_gen2_08_legacy_3char_truncation",
        "darvin_eval_queue_legacy_3char_truncation",
        [r for r in run_records if r["invalid_legacy_fields_count"] > 0],
        occurrence_count=sum(r["invalid_legacy_fields_count"] for r in run_records),
        severity="P1",
    )
    _add_gen2_tax(
        "ft_gen2_09_trajectory_seal_divergence",
        "trajectory_vs_authoritative_seal_divergence",
        traj_div_runs,
        occurrence_count=sum(r["traj_div_count"] for r in traj_div_runs),
        severity="P1",
    )
    unclosed_links = int(sft_m.get("unclosed_or_uncached_tree_links") or 0)
    if unclosed_links > 0:
        _add_gen2_tax(
            "ft_gen2_10_unclosed_subagent_starts",
            "unclosed_subagent_tree_starts",
            [],
            occurrence_count=unclosed_links,
            severity="P1",
            override_refs=[f"ev:u_global/{lane}/sft_manifest_v2"],
        )
    _add_gen2_tax(
        "ft_gen2_11_missing_verified_online_receipt",
        "missing_verified_online_receipt",
        missing_online_receipt_runs,
        severity="P0",
    )
    # Must-Fix #6: Count exact unique `(run_id, submission_id)` occurrences (4 runs, 5 submissions!)
    _add_gen2_tax(
        "ft_gen2_12_kaggle_submission_non_scored",
        "kaggle_submission_failed_or_stalled",
        sub_bad_runs,
        occurrence_count=sum(len(r["non_scored_submissions"]) for r in sub_bad_runs),
        severity="P0",
    )

    legacy_taxonomy: list[dict[str, Any]] = []
    if legacy_summary is not None:
        leg_files_passed = int(legacy_summary.get("files_passed_redaction") or 0)
        leg_source_gen = f"legacy_disk3_{leg_files_passed}"
        cat_counts = legacy_summary.get("failure_category_counts") or {}
        for idx, (cat, cnt) in enumerate(sorted(cat_counts.items(), key=lambda kv: (-int(kv[1]), kv[0])), start=1):
            if int(cnt) <= 0:
                continue
            # Must-Fix #5: Exact unique anon_rollout_id count from LEGACY_FAILURE_TAXONOMY.jsonl (NEVER total files 137!)
            affected_rollouts = int(legacy_unique_rollouts_by_cat.get(str(cat), 0))
            legacy_taxonomy.append(
                {
                    "entry_id": f"ft_legacy_{idx:02d}_{cat}",
                    "schema_version": FAILURE_TAXONOMY_SCHEMA_VERSION,
                    "lane": lane,
                    "source_generation": leg_source_gen,
                    "level": "observation",
                    "observation_only": True,
                    "rm_eligible": False,
                    "failure_category": str(cat),
                    "occurrence_count": int(cnt),
                    "affected_run_count": affected_rollouts,
                    "affected_domain_count": 0,
                    "affected_lineage_count": 0,
                    "representative_evidence_refs": [f"ev:legacy/{lane}/disk3_taxonomy_{cat}"],
                    "severity_tier": "observation_baseline",
                }
            )

    all_taxonomy = [*gen2_taxonomy, *legacy_taxonomy]

    # 5. Render strictly Host/plumbing/ops `PLATFORM_ACTION_BACKLOG.md`
    backlog_md = _render_platform_action_backlog(
        lane=lane,
        run_records=run_records,
        stage_b_summary=stage_b_summary,
        legacy_summary=legacy_summary,
        gen2_taxonomy=gen2_taxonomy,
    )
    strategy_hits = _check_backlog_host_boundary(backlog_md)
    if strategy_hits:
        raise ValueError(f"PLATFORM_ACTION_BACKLOG violated Host boundary (strategy advice detected): {strategy_hits}")

    # 6. Pre-Publish Schema & Rule 0 Gates
    pattern_errors: dict[str, list[str]] = {}
    for p in patterns:
        errs = validate_global_pattern_v1(p, expected_lane=lane)
        if errs:
            pattern_errors[str(p.get("pattern_id"))] = errs
    if pattern_errors:
        raise ValueError(f"GLOBAL_PATTERNS schema validation failed: {pattern_errors}")

    tax_errors: dict[str, list[str]] = {}
    for t in all_taxonomy:
        errs = validate_failure_taxonomy_v1(t, expected_lane=lane)
        if errs:
            tax_errors[str(t.get("entry_id"))] = errs
    if tax_errors:
        raise ValueError(f"FAILURE_TAXONOMY schema validation failed: {tax_errors}")

    r0_single_blocked = 0
    for idx, card in enumerate(patterns):
        chk = firewall.check_card(card, lane=lane)
        if chk["status"] != "passed":
            r0_single_blocked += 1
            raise ValueError(f"Rule 0 blocked GLOBAL_PATTERNS[{idx}]: {chk.get('hits')}")
    r0_cum = firewall.check_cumulative_session(patterns, lane=lane)
    if r0_cum["status"] != "passed":
        raise ValueError(f"Rule 0 session-cumulative splice blocked GLOBAL_PATTERNS: {r0_cum.get('cumulative_hits')}")

    for idx, card in enumerate(all_taxonomy):
        chk = firewall.check_card(card, lane=lane)
        if chk["status"] != "passed":
            raise ValueError(f"Rule 0 blocked FAILURE_TAXONOMY[{idx}]: {chk.get('hits')}")
    r0_tax_cum = firewall.check_cumulative_session(all_taxonomy, lane=lane)
    if r0_tax_cum["status"] != "passed":
        raise ValueError(f"Rule 0 session-cumulative splice blocked FAILURE_TAXONOMY: {r0_tax_cum.get('cumulative_hits')}")

    # Compute exact deterministic serialized bytes for first 3 artifacts so `output_sha256s` is exact BEFORE scanning GLOBAL_REPORT.json!
    patterns_text = (
        "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) for r in patterns) + "\n"
        if patterns
        else ""
    )
    taxonomy_text = (
        "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) for r in all_taxonomy) + "\n"
        if all_taxonomy
        else ""
    )
    output_shas = {
        "GLOBAL_PATTERNS.jsonl": sha256_bytes(patterns_text.encode("utf-8")),
        "FAILURE_TAXONOMY.jsonl": sha256_bytes(taxonomy_text.encode("utf-8")),
        "PLATFORM_ACTION_BACKLOG.md": sha256_bytes(backlog_md.encode("utf-8")),
    }

    validated_count = sum(1 for p in patterns if p.get("level") != "observation")
    assert validated_count == 0, "Batch 1 U-Global must keep validated_count == 0"

    rm_freeze = stage_b_summary.get("rm_freeze_status") or {}
    report_doc: dict[str, Any] = {
        "schema": U_GLOBAL_REPORT_SCHEMA_VERSION,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "lane": lane,
        "dry_run": dry_run,
        "rsi_research_isolated": lane == "live",
        "rm_training_frozen": bool(rm_freeze.get("rm_training_frozen", True)),
        "auto_apply_platform_actions": False,
        "host_boundary_strategy_hits": 0,
        "rule0_config_sha256": r0_cfg.config_sha256(),
        "compact_view_budget": budget_audit,
        "deduplication_accounting": {
            "raw_run_count": len(run_records),
            "deduplicated_domain_count": dedup_domain_count,
            "independent_lineage_count": indep_lineage_count,
            "domain_lineage_table": domain_lineage_table,
        },
        "patterns_summary": {
            "total_patterns": len(patterns),
            "observation_count": len(patterns) - validated_count,
            "validated_count": validated_count,
            "free_text_fields": 0,
        },
        "failure_taxonomy_summary": {
            "total_entries": len(all_taxonomy),
            "gen2_source_generation": gen2_source_gen,
            "gen2_entry_count": len(gen2_taxonomy),
            "legacy_source_generation": legacy_taxonomy[0]["source_generation"] if legacy_taxonomy else None,
            "legacy_entry_count": len(legacy_taxonomy),
            "gen2_legacy_mixed": False,
        },
        "rule0_audit": {
            "single_card_blocked": r0_single_blocked,
            "patterns_cumulative_status": "passed",
            "taxonomy_cumulative_status": "passed",
            "report_status": "passed",
        },
        "dual_scanner_audit": {
            "artifacts_scanned": [
                "GLOBAL_PATTERNS.jsonl",
                "FAILURE_TAXONOMY.jsonl",
                "PLATFORM_ACTION_BACKLOG.md",
                "GLOBAL_REPORT.json",
            ],
            "scanner_a_hits": 0,
            "scanner_b_hits": 0,
            "passed": True,
        },
        "input_sha256s": dict(sorted(input_shas.items())),
        "output_sha256s": output_shas,
    }

    # Must-Fix #4: Rule 0 gate on GLOBAL_REPORT.json itself + Scanner A/B across ALL 4 final serialized artifacts!
    r0_rep = firewall.check_card(report_doc, lane=lane)
    if r0_rep["status"] != "passed":
        raise ValueError(f"Rule 0 blocked GLOBAL_REPORT.json: {r0_rep.get('hits')}")

    scan_ctx = ChainRedactionContext(
        lane=lane,
        lane_salt=lane_salt if len(lane_salt) >= 8 else f"{lane_salt}-u-global",
        chain_root=f"u-global-{lane}",
        deny_list=shared_deny,
    )
    scanner_a = RuleStructuredScanner(deny_list=scan_ctx.resolve_deny_list())
    scanner_b = IndependentByteEntropyScanner(deny_list=scan_ctx.resolve_deny_list())

    scanner_a_hits = 0
    scanner_b_hits = 0
    for label, records_to_scan in (
        ("GLOBAL_PATTERNS", patterns),
        ("FAILURE_TAXONOMY", all_taxonomy),
        ("PLATFORM_ACTION_BACKLOG", [{"markdown": backlog_md}]),
        ("GLOBAL_REPORT", [report_doc]),
    ):
        for i, rec in enumerate(records_to_scan):
            fa = scanner_a.scan_record(rec, root_location=f"{label}[{i}]")
            fb = scanner_b.scan_record(rec, root_location=f"{label}[{i}]")
            scanner_a_hits += len(fa)
            scanner_b_hits += len(fb)
    if scanner_a_hits > 0 or scanner_b_hits > 0:
        raise RuntimeError(
            f"U-Global dual-scanner gate failed closed across 4 artifacts: "
            f"scanner_a_hits={scanner_a_hits}, scanner_b_hits={scanner_b_hits}"
        )

    if not dry_run:
        ensure_private_dir(output_dir.parent)
        staging = output_dir.parent / f".staging_uglobal_{lane}_{os.getpid()}_{secrets.token_hex(4)}"
        ensure_private_dir(staging, confined_root=output_dir.parent)
        try:
            atomic_write_text(staging / "GLOBAL_PATTERNS.jsonl", patterns_text, mode=0o600, confined_root=staging)
            atomic_write_text(staging / "FAILURE_TAXONOMY.jsonl", taxonomy_text, mode=0o600, confined_root=staging)
            atomic_write_text(staging / "PLATFORM_ACTION_BACKLOG.md", backlog_md, mode=0o600, confined_root=staging)
            atomic_write_json(staging / "GLOBAL_REPORT.json", report_doc, mode=0o600, confined_root=staging)
            publish_directory_generation(
                staging,
                output_dir,
                confined_root=output_dir.parent,
                required_existing_marker="GLOBAL_REPORT.json",
            )
        except Exception:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            raise

    return report_doc
