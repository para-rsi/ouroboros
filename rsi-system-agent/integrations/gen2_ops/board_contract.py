"""Ops-layer authoritative board contract, 9-task timeout compat table, and read-only JSON exporter."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import os
from pathlib import Path
import sys
from typing import Any

from integrations.gen2_ops._host import identifier, read_object, write_object
from integrations.gen2_ops._task_timeouts import TASK_TIMEOUT_COMPAT_TABLE
from integrations.gen2_ops.kaggle_task import (
    CONTRACT_EVAL_TIMEOUT_FIELDS,
    extract_contract_eval_timeouts,
    load_contract,
)
from integrations.gen2_ops.run_routing import DEFAULT_SKILLS_2_0_DIR
from integrations.gen2_thin import __version__ as GEN2_THIN_VERSION
from integrations.gen2_thin.board_adapter import (
    ACTIVE_PHASES,
    FINAL_SELECTION_CRITICAL_HOURS,
    FINAL_SELECTION_STATUSES,
    FINAL_SELECTION_URGENT_HOURS,
    HEARTBEAT_STALE_WARN_SEC,
    TERMINAL_PHASES,
    URGENT_FINAL_SELECTION_STATUSES,
    WAITING_PHASES,
    classify_lifecycle,
)
from integrations.gen2_thin.boundary import DISK4, STATE
from integrations.gen2_thin.profile import (
    CARRYOVER_MOUNT_TOKENS,
    DEFAULT_LINE_TIMEOUTS,
    PURITY_TAGS,
    TIMEOUT_BOUNDS,
    resolve_task_timeouts,
)
from integrations.gen2_thin.quota_routing import (
    AGY_FORBIDDEN_PATTERN,
    CUSTOM_MODEL_ALLOWED_ROUTE_MODES,
    DEFAULT_PERSONAL_HYSTERESIS_CREDITS,
    DEFAULT_PERSONAL_MONTHLY_RESERVE_CREDITS,
    DEFAULT_PERSONAL_RESERVE_CREDITS,
    MAX_PERSONAL_RESERVE_CREDITS,
    POOL_MODEL_MAP,
    ROLE_COMPAT_MATRIX,
    ROUTE_MODES,
    VALID_POOLS,
    VALID_ROLES,
    _MODEL_ALIASES,
    route_mode_pools,
)

CONTRACT_SCHEMA = "rsi-board-contract/v1"
CONTRACT_VERSION = "1.1.0"
PRODUCER_NAME = "rsi-system-agent"
DEFAULT_CONTRACT_PATH = Path(__file__).resolve().parents[2] / "packaging" / "board_contract.v1.json"

CAPABILITIES: dict[str, int] = {
    "lifecycle_v2": 1,
    "quota_routing_v2": 1,
    "purity_memory_v2": 1,
    "timeouts_v2": 1,
    "live_board_precedence_v2": 1,
    "final_selection_v2": 1,
}

DEFAULT_SKILLS_DIR_BY_LINE: dict[str, str] = {
    "kaggle-live": str(DEFAULT_SKILLS_2_0_DIR),
    "darvin": str(DISK4 / "runtimes/rsi-skills-2.0.1/skills"),
    "rsi-research": str(DEFAULT_SKILLS_2_0_DIR),
}


def preflight_contract_metadata() -> dict[str, Any]:
    """Version & capability metadata included in runtime --preflight-only receipts."""
    return {
        "contract_schema": CONTRACT_SCHEMA,
        "contract_version": CONTRACT_VERSION,
        "producer_version": GEN2_THIN_VERSION,
        "capabilities": dict(CAPABILITIES),
    }


def extract_profile_timeout_context(
    raw_profile_doc: Any,
    *,
    default_state_root: Path = STATE,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Read optional task contract eval defaults and resume frozen LAUNCH_POLICY timeouts before profile defaults run."""
    if not isinstance(raw_profile_doc, Mapping):
        return None, None

    task_defaults: dict[str, Any] | None = None
    raw_target = raw_profile_doc.get("target")
    if isinstance(raw_target, Mapping):
        contract_path_raw = raw_target.get("contract_path")
        if isinstance(contract_path_raw, str) and contract_path_raw.strip():
            cp = Path(contract_path_raw.strip())
            if cp.is_file():
                try:
                    contract_doc = load_contract(cp)
                except (OSError, ValueError):
                    contract_doc = None
                if isinstance(contract_doc, Mapping):
                    task_defaults = extract_contract_eval_timeouts(contract_doc) or None

    frozen_timeouts: dict[str, Any] | None = None
    raw_sp = raw_profile_doc.get("startpoint")
    if isinstance(raw_sp, Mapping) and str(raw_sp.get("mode") or "").strip() == "resume":
        resume_dir_raw = raw_sp.get("resume_run_dir") or raw_profile_doc.get("run_dir")
        state_root_raw = raw_profile_doc.get("state_root")
        state_root = Path(str(state_root_raw)) if isinstance(state_root_raw, str) and state_root_raw.strip() else Path(default_state_root)
        if isinstance(resume_dir_raw, str) and resume_dir_raw.strip():
            try:
                run_name = identifier(Path(resume_dir_raw.strip()).name)
                lp_path = state_root / run_name / "LAUNCH_POLICY.json"
                if lp_path.is_file():
                    frozen_doc = read_object(lp_path, "frozen launch policy")
                    frozen_tb = frozen_doc.get("timing_budget") if isinstance(frozen_doc.get("timing_budget"), Mapping) else {}
                    ft: dict[str, Any] = {}
                    for k in CONTRACT_EVAL_TIMEOUT_FIELDS:
                        val = frozen_doc[k] if (k in frozen_doc and frozen_doc[k] is not None) else frozen_tb.get(k)
                        if val is not None:
                            ft[k] = val
                    if ft:
                        frozen_timeouts = ft
            except (OSError, ValueError):
                frozen_timeouts = None

    return task_defaults, frozen_timeouts


def resolve_ops_task_timeouts(
    competition_or_board: str,
    line: str = "kaggle-live",
    *,
    task_defaults: Mapping[str, Any] | None = None,
    explicit: Mapping[str, Any] | None = None,
    frozen: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    """Authoritative ops-layer timeout resolver using the 9-task compat table + pure gen2_thin validation."""
    return resolve_task_timeouts(
        competition_or_board,
        line,
        task_overrides=TASK_TIMEOUT_COMPAT_TABLE,
        task_defaults=task_defaults,
        explicit=explicit,
        frozen=frozen,
    )


def build_board_contract() -> dict[str, Any]:
    """Deterministically build the versioned read-only contract JSON for experiment-board sync and offline parity."""
    contract_phases = (*ACTIVE_PHASES, "sealed", "fault", "exited")
    phase_to_effective_status = {
        **{p: classify_lifecycle(p)["effective_status"] for p in contract_phases},
        "sealed_with_error": classify_lifecycle("sealed", last_error="error")["effective_status"],
    }
    phase_to_lifecycle_state = {p: classify_lifecycle(p)["lifecycle_state"] for p in contract_phases}
    return {
        "schema": CONTRACT_SCHEMA,
        "contract_version": CONTRACT_VERSION,
        "producer": PRODUCER_NAME,
        "producer_version": GEN2_THIN_VERSION,
        "capabilities": dict(CAPABILITIES),
        "lifecycle": {
            "active_phases": list(ACTIVE_PHASES),
            "waiting_phases": list(WAITING_PHASES),
            "terminal_phases": list(TERMINAL_PHASES),
            "heartbeat_stale_warn_sec": int(HEARTBEAT_STALE_WARN_SEC),
            "phase_to_effective_status": phase_to_effective_status,
            "phase_to_lifecycle_state": phase_to_lifecycle_state,
            "followup_stopped_box_active_no_gpu": True,
            "unverified_container_removal_keeps_gpu_lease": True,
            "crashed_with_unverified_box_keeps_gpu_lease": True,
            "authoritative_terminal_overrides_stale_live": True,
        },
        "quota_routing": {
            "valid_pools": list(VALID_POOLS),
            "valid_roles": list(VALID_ROLES),
            "route_modes": list(ROUTE_MODES),
            "route_mode_pools": {mode: list(route_mode_pools(mode)) for mode in ROUTE_MODES},
            "pool_model_map": {model: dict(pools) for model, pools in POOL_MODEL_MAP.items()},
            "model_aliases": dict(sorted(_MODEL_ALIASES.items())),
            "role_compat_matrix": {
                role: {model: list(modes) for model, modes in models.items()}
                for role, models in ROLE_COMPAT_MATRIX.items()
            },
            "custom_model_allowed_route_modes": {
                role: list(modes) for role, modes in CUSTOM_MODEL_ALLOWED_ROUTE_MODES.items()
            },
            "agy_forbidden_regex": AGY_FORBIDDEN_PATTERN,
            "reserves": {
                "default_daily_or_unknown": int(DEFAULT_PERSONAL_RESERVE_CREDITS),
                "default_monthly": int(DEFAULT_PERSONAL_MONTHLY_RESERVE_CREDITS),
                "hysteresis_credits": int(DEFAULT_PERSONAL_HYSTERESIS_CREDITS),
                "max_reserve_credits": int(MAX_PERSONAL_RESERVE_CREDITS),
            },
            "window_conflict_policy": "monthly_wins",
            "collect_empty_bucket_window_kind": True,
            "payload_precedence": [
                "environment_quotas_valid_buckets",
                "total_remaining_credits",
                "remaining_credits",
            ],
            "missing_credits_available_value": None,
            "probe_error_available_value": False,
            "valid_zero_available_value": True,
        },
        "timeouts": {
            "bounds": {
                field: {"min": int(lo), "max": int(hi)}
                for field, (lo, hi) in TIMEOUT_BOUNDS.items()
            },
            "strict_int_no_bool_no_str": True,
            "contract_eval_timeout_keys": ["eval_timeouts", *CONTRACT_EVAL_TIMEOUT_FIELDS],
            "excluded_contract_stage_timeout_key": "timeouts",
            "precedence": [
                "resume_frozen_if_omitted",
                "explicit_per_field",
                "task_defaults",
                "task_compat_overrides",
                "line_defaults",
            ],
            "line_defaults": {line: dict(vals) for line, vals in DEFAULT_LINE_TIMEOUTS.items()},
            "task_overrides": {slug: dict(vals) for slug, vals in TASK_TIMEOUT_COMPAT_TABLE.items()},
        },
        "purity": {
            "carryover_mount_tokens": list(CARRYOVER_MOUNT_TOKENS),
            "tags": list(PURITY_TAGS),
            "memory_sources_count_as_carryover": True,
        },
        "live_board_fields": {
            "dev_champion": {"type": "object_or_null", "source_rule": "live_key_presence_wins"},
            "public_lb_verified": {
                "type": "object_or_null",
                "source_rule": "newer_verified_board_receipt_else_live_key_presence",
            },
            "public_lb_pending": {"type": "mapping_candidate_to_list", "source_rule": "board_primary"},
            "subscription_quota": {"type": "object_or_null", "source_rule": "board_primary"},
            "eval_queue": {"type": "count_dict", "source_rule": "live_key_presence_empty_clears"},
            "tool_errors": {"type": "count_dict", "source_rule": "live_key_presence_empty_clears"},
            "budget": {
                "type": "object_or_null",
                "source_rule": "live_key_presence_never_overrides_cost_summary",
            },
            "final_selection_status": {
                "type": "derived_string",
                "source_rule": "recompute_final_selection",
            },
        },
        "final_selection": {
            "critical_hours": float(FINAL_SELECTION_CRITICAL_HOURS),
            "urgent_hours": float(FINAL_SELECTION_URGENT_HOURS),
            "authoritative_relpath": "host/PLATFORM_FINAL_CONFIRMATION.json",
            "compat_run_root_relpath": "PLATFORM_FINAL_CONFIRMATION.json",
            "legacy_private_root_hint_only_relpath": "PLATFORM_FINAL_CONFIRMATION.json",
            "statuses": list(FINAL_SELECTION_STATUSES),
            "missing_deadline_kaggle_status": "unknown",
            "preserve_existing_urgent_on_missing_deadline": list(URGENT_FINAL_SELECTION_STATUSES),
            "conflict_never_cancels_alert": True,
            "require_non_empty_refs": True,
            "compare_account_and_refs_on_dual_confirmed": True,
        },
        "skills": {
            "default_skills_dir_by_line": dict(DEFAULT_SKILLS_DIR_BY_LINE),
        },
    }


def render_board_contract_json(contract: Mapping[str, Any] | None = None) -> str:
    doc = build_board_contract() if contract is None else dict(contract)
    return json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def export_board_contract(output_path: Path = DEFAULT_CONTRACT_PATH) -> dict[str, Any]:
    """Atomically write the deterministic versioned contract JSON."""
    doc = build_board_contract()
    target = Path(output_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    write_object(target, doc)
    os.chmod(target, 0o644)
    return doc


def diff_board_contract(actual: Any, expected: Any, *, prefix: str = "") -> list[str]:
    """Return sorted dotted field paths where two contract documents differ."""
    if type(actual) is not type(expected):
        return [prefix or "<root>"]
    if isinstance(expected, dict):
        diffs: list[str] = []
        for key in sorted(set(actual.keys()) | set(expected.keys())):
            child = f"{prefix}.{key}" if prefix else str(key)
            if key not in actual or key not in expected:
                diffs.append(child)
            else:
                diffs.extend(diff_board_contract(actual[key], expected[key], prefix=child))
        return diffs
    if actual != expected:
        return [prefix or "<root>"]
    return []


def check_board_contract(path: Path = DEFAULT_CONTRACT_PATH) -> tuple[bool, list[str]]:
    """Verify an exported contract JSON matches freshly built contract field-by-field."""
    target = Path(path)
    if not target.is_file():
        return False, [f"missing_contract_file:{target}"]
    try:
        actual = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, [f"invalid_contract_json:{exc}"]
    expected = build_board_contract()
    diffs = diff_board_contract(actual, expected)
    return len(diffs) == 0, diffs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path, help="Write deterministic contract JSON to path")
    group.add_argument("--check", type=Path, help="Verify contract JSON at path matches live source")
    group.add_argument("--print", action="store_true", dest="print_json", help="Print contract JSON to stdout")
    args = parser.parse_args(argv)

    if args.output is not None:
        doc = export_board_contract(args.output)
        print(json.dumps({
            "ok": True,
            "path": str(args.output.resolve()),
            "schema": doc["schema"],
            "contract_version": doc["contract_version"],
            "producer_version": doc["producer_version"],
        }, indent=2))
        return 0
    if args.check is not None:
        ok, diffs = check_board_contract(args.check)
        print(json.dumps({"ok": ok, "path": str(args.check), "diffs": diffs}, indent=2))
        return 0 if ok else 1
    sys.stdout.write(render_board_contract_json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
