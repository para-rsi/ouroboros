"""Versioned declarative launch profile (gen2-profile/v1) parser, validator, and policy helpers."""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
from pathlib import Path
from typing import Any

from ._host import identifier
from .context import normalize_context, normalize_memory
from .box import IMAGE_PROFILES
from .batch_llm import resolve_batch_llm
from .deep_research import (
    DEFAULT_GATEWAY_HEALTH_URL,
    DEFAULT_JOB_TIMEOUT_SEC,
    DEFAULT_MAX_DR_PER_DAY,
    DEFAULT_MAX_DR_PER_RUN,
    DEFAULT_MIN_REMAINING_SEC,
    LIVE_DEFAULT_DR_PROVIDER,
    DR_PROVIDERS,
    resolve_dr_providers,
)
from .egress_gate import (
    DEFAULT_BLOCKED_DOMAINS,
    DEFAULT_DIRECT_DOMAINS,
    DEFAULT_PROXY_URL,
    FORBIDDEN_PORTS,
    _validate_domain_list,
    format_proxy_url,
    parse_proxy_url,
)
from .executor import ENDPOINT, THINKING_LEVELS
from .quota_routing import (
    DEFAULT_PERSONAL_HYSTERESIS_CREDITS,
    DEFAULT_PERSONAL_RESERVE_CREDITS,
    DEFAULT_QUOTA_CACHE_TTL_SEC,
    parse_pool_routing_block,
    reject_agy_identifier,
)
from .service import EARLY_FINISH_MODES

SCHEMA_VERSION = "gen2-profile/v1"
VALID_LINES = ("kaggle-live", "darvin", "rsi-research")
STARTPOINT_MODES = ("warm", "greenfield", "resume")
STARTPOINT_KINDS = ("clean_skeleton", "history_carryover")
PURITY_TAGS: tuple[str, ...] = (
    "greenfield_pure",
    "custom_hybrid",
    "warm_carryover",
    "warm_stripped_clean",
    "resume",
)
GPU_BORROW_MODES = ("dedicated", "cpu_dynamic_borrow")
MAIN_ACCOUNT_NAME = "zhitaoz"
DEFAULT_ALT_WORKER_ORIGIN = "http://127.0.0.1:8789"
DEFAULT_ALT_WORKER_KEY_FILE = "~/.config/phanthy-local-api/api-key"
DEFAULT_ALT_WORKER_MODEL = "claude-fable-5-2"
KAGGLE_DEFAULT_ALT_WORKER_MODEL = "claude-opus-5-5"
ALLOWED_ALT_WORKER_MODELS = (DEFAULT_ALT_WORKER_MODEL, KAGGLE_DEFAULT_ALT_WORKER_MODEL)
DEFAULT_ALT_WORKER_QUOTA_URL = "http://127.0.0.1:8789/v1/quota"
DEFAULT_ALT_WORKER_MAX_CALLS = 10
DEFAULT_L1_MAX_CALLS = 200
DEFAULT_ALT_WORKER_MAX_CONCURRENT = 1
DEFAULT_ALT_WORKER_MIN_CREDITS = 3000
DEFAULT_MAX_CONCURRENT_SUBAGENTS = 6
ALLOWED_ALT_WORKER_KEY_DIRS = (
    "~/.config/phanthy-local-api",
    "~/.config/rsi-secrets",
)


def validate_alt_worker_key_file_path(raw_key_file: str) -> str:
    """Ensure alt_worker.key_file stays strictly inside host-controlled alt-worker role credential dirs."""
    p = Path(str(raw_key_file)).expanduser()
    if p.is_symlink():
        raise ValueError(f"alt_worker.key_file must not be a symlink: {raw_key_file}")
    resolved_parent = p.parent.resolve(strict=False)
    allowed_roots = [Path(d).expanduser().resolve(strict=False) for d in ALLOWED_ALT_WORKER_KEY_DIRS]
    if not any(resolved_parent == root or resolved_parent.is_relative_to(root) for root in allowed_roots):
        raise ValueError(
            f"alt_worker.key_file must stay inside controlled host role credential dirs "
            f"({', '.join(ALLOWED_ALT_WORKER_KEY_DIRS)}), got {raw_key_file!r}"
        )
    if len(allowed_roots) > 1 and resolved_parent == allowed_roots[1] and "alt-worker" not in p.name.lower() and "phanthy" not in p.name.lower():
        raise ValueError(
            f"alt_worker.key_file under rsi-secrets must be a dedicated alt-worker role file, got {p.name!r}"
        )
    return str(raw_key_file)

CARRYOVER_MOUNT_TOKENS = (
    "carryover",
    "pre-pause",
    "prior",
    "history",
    "prev-round",
    "archive",
    "checkpoint",
    "warm",
    "resume",
    "solution",
    "baseline",
)

# Pure-plumbing generic line defaults and bounds (Rule 0: zero competition-specific names in gen2_thin).
TASK_TIMEOUT_TABLE: dict[str, dict[str, int]] = {}
_REGISTERED_TASK_TIMEOUT_DEFAULTS: dict[str, dict[str, int]] = {}

DEFAULT_LINE_TIMEOUTS: dict[str, dict[str, int]] = {
    "kaggle-live": {"score_timeout": 600, "delivery_timeout": 240},
    "darvin": {"score_timeout": 60, "delivery_timeout": 30},
    "rsi-research": {"score_timeout": 600, "delivery_timeout": 240},
}

TIMEOUT_BOUNDS: dict[str, tuple[int, int]] = {
    "score_timeout": (1, 14400),
    "delivery_timeout": (1, 3600),
}


def register_task_timeout_defaults(table: Mapping[str, Mapping[str, int]]) -> None:
    """Register ops-layer compatibility task timeouts into generic lookup (one-way ops -> thin)."""
    validated: dict[str, dict[str, int]] = {}
    for raw_key, vals in table.items():
        key = str(raw_key or "").strip().casefold()
        if not key or not isinstance(vals, Mapping):
            continue
        validated[key] = {
            "score_timeout": validate_timeout_seconds(vals.get("score_timeout"), f"task_overrides.{key}.score_timeout"),
            "delivery_timeout": validate_timeout_seconds(vals.get("delivery_timeout"), f"task_overrides.{key}.delivery_timeout"),
        }
    _REGISTERED_TASK_TIMEOUT_DEFAULTS.clear()
    _REGISTERED_TASK_TIMEOUT_DEFAULTS.update(validated)


def validate_timeout_seconds(value: Any, field: str, *, allow_none: bool = False) -> int | None:
    """Strictly validate a timeout integer in bounds (rejects bool, float, str, <=0, out-of-range)."""
    key = "delivery_timeout" if field.endswith("delivery_timeout") else "score_timeout"
    min_val, max_val = TIMEOUT_BOUNDS[key]
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{field} must be an integer in [{min_val}, {max_val}]")
    if type(value) is not int:
        raise ValueError(f"{field} must be an integer")
    if value < min_val or value > max_val:
        raise ValueError(f"{field} must be in [{min_val}, {max_val}], got {value}")
    return value

_REQUIRED_TOP_KEYS = frozenset({
    "schema_version",
    "line",
    "target",
    "startpoint",
    "resources",
    "timing_budget",
    "model_routing",
    "network_research",
    "submission",
    "post_run",
})
_OPTIONAL_TOP_KEYS = frozenset({
    "context", "memory", "memory_bindings", "memory_tree_path",
    "profile_id",
    "run_id",
    "run_dir",
    "state_root",
    "notes",
    "alt_worker",
    "pool_routing",
    "asset_policy",
    "asset_controls",
    "batch_llm",
    "network",
})
_ALLOWED_TOP_KEYS = _REQUIRED_TOP_KEYS | _OPTIONAL_TOP_KEYS

_TARGET_KEYS = frozenset({
    "competition_or_board",
    "contract_path",
    "platform_config_path",
    "rules_path",
    "task",
    "mode",
    "dev_dir",
    "truth_path",
    "telemetry_dir",
    "lock_file",
    "competition_deadline_utc",
    "final_slots",
})
_STARTPOINT_KEYS = frozenset({
    "mode",
    "startpoint_id",
    "startpoint_path",
    "startpoint_kind",
    "resume_run_dir",
    "tree_enabled",
    "tree_path",
    "tree_writeback_enabled",
    "dev_brief_next_path",
    "isolate_cache",
    "public_data_allowlist",
})
_RESOURCES_KEYS = frozenset({
    "worker",
    "gpu_enabled",
    "gpus",
    "gpu_indices",
    "min_free_gib",
    "gpu_borrow_mode",
    "gpu_borrow_allow_idle_serving",
    "gpu_borrow_max_concurrent_jobs",
    "cpus",
    "memory_gib",
    "shm_gib",
    "pids",
    "image_profile",
    "image",
    "image_manifest",
    "python_env",
    "frozen_snapshot",
})
_TIMING_BUDGET_KEYS = frozenset({
    "seconds",
    "seal_buffer",
    "early_finish",
    "score_timeout",
    "delivery_timeout",
    "eval_concurrency",
    "eval_intake_margin",
    "crash_limit",
    "max_cost_usd",
    "account_max_cost_usd",
    "subagent_max_cost_usd",
    "max_requests",
    "max_platform_waits",
    "platform_wait_min_remaining_sec",
    "platform_wait_max_timeout_sec",
})
_MODEL_ROUTING_KEYS = frozenset({
    "auth_mode",
    "model",
    "pi_api",
    "thinking",
    "gateway_env_file",
    "gateway_origin_var",
    "gateway_key_var",
    "auth_header",
    "fallback_gateway_env",
    "subagent_enabled",
    "subagent_model",
    "subagent_upstream",
    "subagent_gateway_env",
    "subagent_auth_header",
    "subagent_api_style",
    "subagent_thinking",
    "subagent_name",
    "max_concurrent_subagents",
    "quota_policy",
    "quota_limit",
    "vision",
    "context_window",
    "max_output_tokens",
    "input_per_million",
    "output_per_million",
    "alt_worker",
})
_ALT_WORKER_KEYS = frozenset({
    "enabled",
    "name",
    "caller_scope",
    "upstream",
    "origin",
    "endpoint",
    "pi_api",
    "auth_header",
    "anthropic_version",
    "key_file",
    "model",
    "accepted_upstream_models",
    "context_window",
    "max_output_tokens",
    "effort",
    "max_calls_per_run",
    "max_concurrent_calls",
    "min_remaining_total_credits",
    "quota_probe_url",
    "rate_limits",
    "billing_unit",
    "credit_rates",
    "forbidden_endpoints",
})
_ALT_WORKER_RATE_LIMIT_KEYS = frozenset({
    "max_calls_per_run",
    "max_concurrent_calls",
    "min_remaining_total_credits",
    "quota_probe_url",
})
_NETWORK_KEYS = frozenset({"l1_search", "l2_egress", "l3_dr", "fetch", "paper"})
_L1_SEARCH_KEYS = frozenset({"enabled", "max_calls_per_run", "search_env_file"})
_L2_EGRESS_KEYS = frozenset({
    "enabled",
    "allow_public",
    "proxy_url",
    "allowed_domains",
    "blocked_domains",
    "direct_domains",
    "ports",
})
_L3_DR_KEYS = frozenset({
    "enabled",
    "default_provider",
    "allowed_providers",
    "allow_follow_up",
    "max_per_run",
    "max_per_day",
    "timeout_sec",
    "min_remaining_sec",
    "health_url",
    "web_research_bin",
})
_FETCH_KEYS = frozenset({"enabled", "max_bytes", "timeout_sec"})
_PAPER_KEYS = frozenset({"enabled", "timeout_sec"})
_SUBMISSION_KEYS = frozenset({
    "enabled",
    "accounts",
    "allow_main_account_explicit_ack",
    "allow_test_account_final",
    "platform_submissions_disabled",
    "platform_submissions_disabled_reason",
    "enable_platform",
})
_POST_RUN_KEYS = frozenset({
    "save_assets",
    "auto_u_local",
    "update_tree_if_uncontested",
    "notify_on_complete",
})

_SECRET_FIELD_SUBSTRINGS = (
    "api_key",
    "secret",
    "token",
    "password",
    "authorization",
    "credential",
)


def _normalize_timeout_line(line: str | None) -> str:
    low = str(line or "kaggle-live").strip().lower()
    if low == "kaggle":
        return "kaggle-live"
    if low in DEFAULT_LINE_TIMEOUTS:
        return low
    return "kaggle-live"


def _lookup_timeout_table(
    competition_or_board: str,
    table: Mapping[str, Mapping[str, int]] | None,
) -> dict[str, Any] | None:
    if not table:
        return None
    key = str(competition_or_board or "").strip().casefold()
    if not key:
        return None
    norm_map = {str(k).strip().casefold(): v for k, v in table.items() if str(k).strip() and isinstance(v, Mapping)}
    if key in norm_map:
        return dict(norm_map[key])
    for known in sorted(norm_map.keys(), key=len, reverse=True):
        if known in key:
            return dict(norm_map[known])
    return None


def resolve_task_timeouts(
    competition_or_board: str,
    line: str = "kaggle-live",
    *,
    task_overrides: Mapping[str, Mapping[str, int]] | None = None,
    task_defaults: Mapping[str, Any] | None = None,
    explicit: Mapping[str, Any] | None = None,
    frozen: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    """Resolve per-field score_timeout/delivery_timeout with strict fail-closed validation.

    Per-field precedence (only None/missing falls through; invalid non-None raises ValueError):
      explicit > frozen (resume fallback for omitted fields) > task_defaults > task_overrides > line defaults
    """
    eff_line = _normalize_timeout_line(line)
    line_defaults = DEFAULT_LINE_TIMEOUTS[eff_line]
    table = task_overrides if task_overrides is not None else (
        _REGISTERED_TASK_TIMEOUT_DEFAULTS if _REGISTERED_TASK_TIMEOUT_DEFAULTS else TASK_TIMEOUT_TABLE
    )
    compat_row = _lookup_timeout_table(competition_or_board, table)

    resolved: dict[str, int] = {}
    for field in ("score_timeout", "delivery_timeout"):
        chosen: int | None = None
        for layer_name, mapping in (
            ("timing_budget", explicit),
            ("frozen_policy", frozen),
            ("task_defaults", task_defaults),
            ("task_overrides", compat_row),
        ):
            if isinstance(mapping, Mapping) and field in mapping and mapping[field] is not None:
                chosen = validate_timeout_seconds(mapping[field], f"{layer_name}.{field}")
                break
        if chosen is None:
            chosen = int(line_defaults[field])
        resolved[field] = chosen
    return resolved


def is_carryover_mount(mount_key: str, source_path: str | Path) -> bool:
    """Detect whether a readonly mount entry carries prior-round state/code rather than clean public data."""
    haystack = f"{mount_key} {Path(source_path).name}".casefold()
    return any(token in haystack for token in CARRYOVER_MOUNT_TOKENS)


def filter_greenfield_readonly(
    readonly: dict[str, str] | None,
    *,
    public_data_allowlist: list[str] | tuple[str, ...] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Keep only clean public data mounts in greenfield mode; return (kept, excluded_keys)."""
    if not isinstance(readonly, dict):
        return {}, []
    allowset = (
        {str(k).strip() for k in public_data_allowlist if str(k).strip()}
        if public_data_allowlist is not None
        else None
    )
    kept: dict[str, str] = {}
    excluded: list[str] = []
    for k, v in readonly.items():
        ks = str(k)
        if is_carryover_mount(ks, str(v)):
            excluded.append(ks)
        elif allowset is not None and ks not in allowset:
            excluded.append(ks)
        else:
            kept[ks] = str(v)
    return kept, excluded


def _require_dict(obj: Any, ctx: str) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError(f"{ctx} must be a JSON object")
    return obj


def _reject_unknown_keys(mapping: dict[str, Any], allowed: frozenset[str], ctx: str) -> None:
    unknown = sorted(set(mapping.keys()) - allowed)
    if unknown:
        raise ValueError(f"{ctx} contains unknown field(s): {', '.join(unknown)}")


def _require_str(val: Any, ctx: str, *, allow_empty: bool = False) -> str:
    if not isinstance(val, str):
        raise ValueError(f"{ctx} must be a string")
    stripped = val.strip()
    if not allow_empty and not stripped:
        raise ValueError(f"{ctx} must be a non-empty string")
    return stripped


def _opt_str(val: Any, ctx: str) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValueError(f"{ctx} must be a string or null")
    stripped = val.strip()
    return stripped or None


def _require_bool(val: Any, ctx: str) -> bool:
    if type(val) is not bool:
        raise ValueError(f"{ctx} must be a boolean")
    return val


def _opt_bool(val: Any, ctx: str) -> bool | None:
    if val is None:
        return None
    return _require_bool(val, ctx)


def _require_int(val: Any, ctx: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if type(val) is not int:
        raise ValueError(f"{ctx} must be an integer")
    if min_val is not None and val < min_val:
        raise ValueError(f"{ctx} must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{ctx} must be <= {max_val}")
    return val


def _opt_int(val: Any, ctx: str, *, min_val: int | None = None, max_val: int | None = None) -> int | None:
    if val is None:
        return None
    return _require_int(val, ctx, min_val=min_val, max_val=max_val)


def _require_float(val: Any, ctx: str, *, min_val: float | None = None, max_val: float | None = None) -> float:
    if type(val) not in (int, float) or not math.isfinite(val):
        raise ValueError(f"{ctx} must be a finite number")
    out = float(val)
    if min_val is not None and out < min_val:
        raise ValueError(f"{ctx} must be >= {min_val}")
    if max_val is not None and out > max_val:
        raise ValueError(f"{ctx} must be <= {max_val}")
    return out


def _opt_float(val: Any, ctx: str, *, min_val: float | None = None, max_val: float | None = None) -> float | None:
    if val is None:
        return None
    return _require_float(val, ctx, min_val=min_val, max_val=max_val)


def _require_str_list(val: Any, ctx: str) -> list[str]:
    if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val):
        raise ValueError(f"{ctx} must be a list of non-empty strings")
    return [x.strip() for x in val]


def validate_dev_brief_next_path(raw_path: str | Path | None) -> str | None:
    """Enforce hard redline: reject contract DEV_BRIEF.md in ALL modes; allow only None or DEV_BRIEF_NEXT.md."""
    if raw_path is None:
        return None
    text = str(raw_path).strip()
    if not text:
        return None
    name = Path(text).name
    if name.lower() == "dev_brief.md":
        raise ValueError(
            "contract_dev_brief_forbidden: contract DEV_BRIEF.md is rejected in all modes; "
            "use null or a historical U-Local DEV_BRIEF_NEXT.md"
        )
    if name != "DEV_BRIEF_NEXT.md":
        raise ValueError(
            f"invalid dev_brief_next_path basename {name!r}: only null or U-Local 'DEV_BRIEF_NEXT.md' is allowed"
        )
    return text


def validate_submission_accounts(
    accounts: list[str] | tuple[str, ...] | None,
    *,
    enabled: bool,
    allow_main_account_explicit_ack: bool = False,
    line: str = "kaggle-live",
) -> dict[str, Any]:
    """Validate ordered Kaggle submission accounts and enforce main-account `zhitaoz` explicit ack gate."""
    if type(enabled) is not bool:
        raise ValueError("submission.enabled must be a boolean")
    if type(allow_main_account_explicit_ack) is not bool:
        raise ValueError("submission.allow_main_account_explicit_ack must be a boolean")
    if accounts is None:
        raw_list: list[str] = []
    elif isinstance(accounts, (list, tuple)):
        raw_list = []
        for item in accounts:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("submission.accounts must contain non-empty account name strings")
            raw_list.append(item.strip())
    else:
        raise ValueError("submission.accounts must be a list of account names")

    normalized: list[str] = []
    seen: set[str] = set()
    for acct in raw_list:
        clean = identifier(acct.lower())
        if clean not in seen:
            seen.add(clean)
            normalized.append(clean)

    if line in ("darvin", "rsi-research") and (enabled or normalized):
        raise ValueError(
            "online_darvin_submission_disabled: Darvin/rsi-research line forbids online submissions (submission.enabled must be false and accounts empty)"
        )

    includes_main = MAIN_ACCOUNT_NAME in normalized
    if includes_main and not allow_main_account_explicit_ack:
        raise ValueError(
            "main_account_requires_explicit_ack: main account 'zhitaoz' is in submission.accounts "
            "without allow_main_account_explicit_ack=true"
        )

    effective_enabled = bool(enabled and normalized)
    return {
        "enabled": bool(enabled),
        "effective_enabled": effective_enabled,
        "accounts": normalized,
        "includes_main_account": includes_main,
        "allow_main_account_explicit_ack": bool(allow_main_account_explicit_ack),
    }


def compute_purity_tag(
    startpoint: dict[str, Any],
    *,
    memory: dict[str, Any] | None = None,
    has_memory_sources: bool | None = None,
) -> tuple[str, list[str]]:
    """Compute authoritative purity_tag and any hybrid/downgrade warnings after full memory normalization."""
    mode = startpoint["mode"]
    warnings: list[str] = []
    if mode == "resume":
        return "resume", warnings

    has_tree = bool(startpoint["tree_enabled"] or startpoint["tree_path"])
    has_brief_next = bool(startpoint["dev_brief_next_path"])
    has_hist_startpoint = bool(
        (startpoint["startpoint_path"] or startpoint["startpoint_id"])
        and startpoint.get("startpoint_kind") != "clean_skeleton"
    )
    has_mem = (
        bool(has_memory_sources)
        if has_memory_sources is not None
        else bool(isinstance(memory, dict) and memory.get("sources"))
    )
    isolated = bool(startpoint["isolate_cache"])

    if mode == "greenfield":
        tainted: list[str] = []
        if has_tree:
            tainted.append("tree_attached")
        if has_brief_next:
            tainted.append("dev_brief_next_attached")
        if has_hist_startpoint:
            tainted.append("historical_startpoint_attached")
        if has_mem:
            tainted.append("memory_sources_attached")
        if not isolated:
            tainted.append("isolate_cache=false")
        if not tainted:
            return "greenfield_pure", warnings
        warnings.append(
            "greenfield mode downgraded to purity_tag='custom_hybrid' due to historical carryover item(s): "
            + ", ".join(tainted)
        )
        return "custom_hybrid", warnings

    # mode == "warm"
    if not has_tree and not has_brief_next and not has_hist_startpoint and not has_mem and isolated:
        warnings.append(
            "warm mode has all historical carryover items detached and isolate_cache=true; tagged 'warm_stripped_clean'"
        )
        return "warm_stripped_clean", warnings
    return "warm_carryover", warnings


def resolve_asset_controls(raw):
    keys = ("automatic_enabled", "allow_remote_fetch", "remote_cache_dir")
    raw = _require_dict(raw, "asset_controls")
    _reject_unknown_keys(raw, set(keys), "asset_controls")
    result = {key: raw.get(key) for key in keys}
    for key in keys[:2]:
        if result[key] is not None:
            _require_bool(result[key], "asset_controls." + key)
    path = result["remote_cache_dir"]
    if path is not None and (not isinstance(path, str) or not Path(path).is_absolute() or ".." in Path(path).parts):
        raise ValueError("asset_controls.remote_cache_dir must be an absolute path")
    return result


def _without_retired_tool_caps(network):
    """Drop retired per-run caps before comparing aliases or frozen policies."""
    if not isinstance(network, dict):
        return network
    network = dict(network)
    for tool in ("fetch", "paper"):
        cfg = network.get(tool)
        if isinstance(cfg, dict) and "max_calls_per_run" in cfg:
            network[tool] = {k: v for k, v in cfg.items() if k != "max_calls_per_run"}
    return network


def _without_retired_alt_worker_caps(alt):
    """Drop retired per-session turn cap before validating or comparing frozen policies."""
    if not isinstance(alt, dict):
        return alt
    cleaned = {k: v for k, v in alt.items() if k != "max_turns_per_session"}
    rl = cleaned.get("rate_limits")
    if isinstance(rl, dict) and "max_turns_per_session" in rl:
        cleaned["rate_limits"] = {k: v for k, v in rl.items() if k != "max_turns_per_session"}
    return cleaned


def parse_profile(
    raw: dict[str, Any],
    *,
    task_timeout_overrides: Mapping[str, Mapping[str, int]] | None = None,
    task_defaults: Mapping[str, Any] | None = None,
    frozen_timeouts: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Strictly parse, validate, and normalize a gen2-profile/v1 document (fail-closed)."""
    doc = dict(_require_dict(raw, "profile"))
    for key in ("network", "network_research"):
        if key in doc:
            doc[key] = _without_retired_tool_caps(doc[key])
    _reject_unknown_keys(doc, _ALLOWED_TOP_KEYS, "profile")
    keys = set(doc)
    if "network" in doc:
        if "network_research" in doc and doc["network"] != doc["network_research"]:
            raise ValueError("network and network_research specify conflicting policies")
        keys.add("network_research")
    missing = sorted(_REQUIRED_TOP_KEYS - keys)
    if missing:
        raise ValueError(f"profile missing required field(s): {', '.join(missing)}")

    schema_version = _require_str(doc["schema_version"], "schema_version")
    if schema_version != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version {schema_version!r}; expected {SCHEMA_VERSION!r}")

    line = _require_str(doc["line"], "line")
    if line not in VALID_LINES:
        raise ValueError(f"line must be one of {VALID_LINES}, got {line!r}")

    profile_warnings: list[str] = []

    # 1. target
    raw_target = _require_dict(doc["target"], "target")
    _reject_unknown_keys(raw_target, _TARGET_KEYS, "target")
    comp = _require_str(raw_target.get("competition_or_board"), "target.competition_or_board")
    target_task = _opt_str(raw_target.get("task"), "target.task") or (
        "kaggle" if line == "kaggle-live" else ("research" if line == "rsi-research" else "darvin")
    )
    target_mode = _opt_str(raw_target.get("mode"), "target.mode") or (
        "replay" if line == "rsi-research" else ("live" if line == "kaggle-live" else "replay")
    )
    if line == "rsi-research" and target_mode != "replay":
        raise ValueError("rsi_research_forbids_live_mode: target.mode must be 'replay' for line='rsi-research'")
    if line == "kaggle-live" and target_task != "kaggle":
        raise ValueError(f"target.task for kaggle-live must be 'kaggle', got {target_task!r}")
    if target_mode not in ("live", "replay"):
        raise ValueError(f"target.mode must be 'live' or 'replay', got {target_mode!r}")
    contract_path = _opt_str(raw_target.get("contract_path"), "target.contract_path")
    platform_config_path = _opt_str(raw_target.get("platform_config_path"), "target.platform_config_path")
    rules_path = _opt_str(raw_target.get("rules_path"), "target.rules_path")
    if line == "kaggle-live" and target_task == "kaggle":
        if not contract_path:
            raise ValueError("target.contract_path is required for kaggle-live")
        if not rules_path:
            raise ValueError("target.rules_path is required for kaggle-live")
    target = {
        "competition_or_board": comp,
        "contract_path": contract_path,
        "platform_config_path": platform_config_path,
        "rules_path": rules_path,
        "task": target_task,
        "mode": target_mode,
        "dev_dir": _opt_str(raw_target.get("dev_dir"), "target.dev_dir"),
        "truth_path": _opt_str(raw_target.get("truth_path"), "target.truth_path"),
        "telemetry_dir": _opt_str(raw_target.get("telemetry_dir"), "target.telemetry_dir"),
        "lock_file": _opt_str(raw_target.get("lock_file"), "target.lock_file"),
        "competition_deadline_utc": _opt_str(raw_target.get("competition_deadline_utc"), "target.competition_deadline_utc"),
        "final_slots": _opt_int(raw_target.get("final_slots"), "target.final_slots", min_val=1, max_val=10),
    }

    # 2. startpoint
    raw_sp = _require_dict(doc["startpoint"], "startpoint")
    _reject_unknown_keys(raw_sp, _STARTPOINT_KEYS, "startpoint")
    sp_mode = _require_str(raw_sp.get("mode"), "startpoint.mode")
    if sp_mode not in STARTPOINT_MODES:
        raise ValueError(f"startpoint.mode must be one of {STARTPOINT_MODES}, got {sp_mode!r}")
    sp_kind = _opt_str(raw_sp.get("startpoint_kind"), "startpoint.startpoint_kind")
    if sp_kind is not None and sp_kind not in STARTPOINT_KINDS:
        raise ValueError(f"startpoint.startpoint_kind must be one of {STARTPOINT_KINDS}, got {sp_kind!r}")
    resume_run_dir = _opt_str(raw_sp.get("resume_run_dir"), "startpoint.resume_run_dir")
    if sp_mode == "resume" and not resume_run_dir:
        raise ValueError("startpoint.resume_run_dir is required when startpoint.mode='resume'")
    default_tree_enabled = sp_mode == "warm"
    tree_enabled = (
        _require_bool(raw_sp["tree_enabled"], "startpoint.tree_enabled")
        if "tree_enabled" in raw_sp
        else default_tree_enabled
    )
    tree_path = _opt_str(raw_sp.get("tree_path"), "startpoint.tree_path")
    tree_writeback_enabled = (
        _require_bool(raw_sp["tree_writeback_enabled"], "startpoint.tree_writeback_enabled")
        if "tree_writeback_enabled" in raw_sp
        else (sp_mode != "greenfield")
    )
    dev_brief_next_path = validate_dev_brief_next_path(
        _opt_str(raw_sp.get("dev_brief_next_path"), "startpoint.dev_brief_next_path")
    )
    isolate_cache = (
        _require_bool(raw_sp["isolate_cache"], "startpoint.isolate_cache")
        if "isolate_cache" in raw_sp
        else (sp_mode == "greenfield")
    )
    raw_allowlist = raw_sp.get("public_data_allowlist")
    public_data_allowlist: list[str] | None = None
    if raw_allowlist is not None:
        public_data_allowlist = _require_str_list(raw_allowlist, "startpoint.public_data_allowlist")
    startpoint = {
        "mode": sp_mode,
        "startpoint_id": _opt_str(raw_sp.get("startpoint_id"), "startpoint.startpoint_id"),
        "startpoint_path": _opt_str(raw_sp.get("startpoint_path"), "startpoint.startpoint_path"),
        "startpoint_kind": sp_kind,
        "resume_run_dir": resume_run_dir,
        "tree_enabled": tree_enabled,
        "tree_path": tree_path,
        "tree_writeback_enabled": tree_writeback_enabled,
        "dev_brief_next_path": dev_brief_next_path,
        "isolate_cache": isolate_cache,
        "public_data_allowlist": public_data_allowlist,
    }

    # 3. resources
    raw_res = _require_dict(doc["resources"], "resources")
    _reject_unknown_keys(raw_res, _RESOURCES_KEYS, "resources")
    is_research_offline = (line == "rsi-research")
    is_live_mode = (not is_research_offline) and (target_mode == "live")
    gpu_borrow_mode = _opt_str(raw_res.get("gpu_borrow_mode"), "resources.gpu_borrow_mode") or "dedicated"
    if gpu_borrow_mode not in GPU_BORROW_MODES:
        raise ValueError(f"resources.gpu_borrow_mode must be one of {GPU_BORROW_MODES}, got {gpu_borrow_mode!r}")
    gpu_borrow_allow_idle_serving = (
        _require_bool(raw_res["gpu_borrow_allow_idle_serving"], "resources.gpu_borrow_allow_idle_serving")
        if "gpu_borrow_allow_idle_serving" in raw_res
        else False
    )
    gpu_borrow_max_concurrent_jobs = (
        _require_int(
            raw_res["gpu_borrow_max_concurrent_jobs"],
            "resources.gpu_borrow_max_concurrent_jobs",
            min_val=1,
            max_val=8,
        )
        if ("gpu_borrow_max_concurrent_jobs" in raw_res and raw_res["gpu_borrow_max_concurrent_jobs"] is not None)
        else 1
    )
    if gpu_borrow_mode == "cpu_dynamic_borrow" and not is_live_mode:
        raise ValueError(
            "dynamic_gpu_borrow_requires_live_mode: resources.gpu_borrow_mode='cpu_dynamic_borrow' "
            "requires live mode and is forbidden in rsi-research/replay"
        )
    if gpu_borrow_allow_idle_serving and not is_live_mode:
        raise ValueError(
            "dynamic_gpu_borrow_requires_live_mode: resources.gpu_borrow_allow_idle_serving=true "
            "requires live mode and is forbidden in rsi-research/replay"
        )
    if gpu_borrow_max_concurrent_jobs > 1 and gpu_borrow_mode != "cpu_dynamic_borrow":
        raise ValueError(
            "resources.gpu_borrow_max_concurrent_jobs > 1 requires resources.gpu_borrow_mode='cpu_dynamic_borrow'"
        )
    if gpu_borrow_max_concurrent_jobs > 1 and not is_live_mode:
        raise ValueError(
            "dynamic_gpu_borrow_requires_live_mode: resources.gpu_borrow_max_concurrent_jobs > 1 "
            "requires live mode and is forbidden in rsi-research/replay"
        )

    worker = _opt_str(raw_res.get("worker"), "resources.worker") or ("auto" if line == "darvin" else "gpu16")
    if gpu_borrow_mode == "cpu_dynamic_borrow":
        if "gpu_enabled" in raw_res and _require_bool(raw_res["gpu_enabled"], "resources.gpu_enabled"):
            raise ValueError(
                "gpu_borrow_mode='cpu_dynamic_borrow' conflicts with resources.gpu_enabled=true "
                "(main container must be CPU-only)"
            )
        gpu_enabled = False
        if "gpus" in raw_res and raw_res["gpus"] is not None:
            gpus_val = _require_int(raw_res["gpus"], "resources.gpus", min_val=0, max_val=8)
            if gpus_val > 0:
                raise ValueError(
                    "gpu_borrow_mode='cpu_dynamic_borrow' conflicts with resources.gpus > 0 "
                    "(main container must not request whole GPUs)"
                )
        gpus = 0
        raw_gpu_indices = raw_res.get("gpu_indices")
        if raw_gpu_indices is not None:
            if not isinstance(raw_gpu_indices, list):
                raise ValueError("resources.gpu_indices must be an empty list or null in cpu_dynamic_borrow mode")
            if raw_gpu_indices:
                raise ValueError(
                    "gpu_borrow_mode='cpu_dynamic_borrow' conflicts with non-empty resources.gpu_indices"
                )
        gpu_indices = None
    else:
        gpu_enabled = (
            _require_bool(raw_res["gpu_enabled"], "resources.gpu_enabled")
            if "gpu_enabled" in raw_res
            else (line == "kaggle-live")
        )
        gpus = _require_int(raw_res.get("gpus", 1), "resources.gpus", min_val=1, max_val=8)
        raw_gpu_indices = raw_res.get("gpu_indices")
        gpu_indices = None
        if raw_gpu_indices is not None:
            if not isinstance(raw_gpu_indices, list) or not raw_gpu_indices or not all(
                type(i) is int and i >= 0 for i in raw_gpu_indices
            ):
                raise ValueError("resources.gpu_indices must be a non-empty list of nonnegative integers or null")
            gpu_indices = list(raw_gpu_indices)
            if len(gpu_indices) != gpus:
                if "gpus" not in raw_res:
                    gpus = len(gpu_indices)
                else:
                    raise ValueError("resources.gpu_indices length must match resources.gpus")
    default_min_free_gib = 12.0 if gpu_borrow_mode == "cpu_dynamic_borrow" else 16.0
    min_free_floor = 8.0 if gpu_borrow_mode == "cpu_dynamic_borrow" else 0.0
    min_free_gib = _require_float(raw_res.get("min_free_gib", default_min_free_gib), "resources.min_free_gib", min_val=min_free_floor)
    cpus = _require_int(raw_res.get("cpus", 16 if line == "kaggle-live" else 4), "resources.cpus", min_val=1)
    memory_gib = _require_int(raw_res.get("memory_gib", 64 if line == "kaggle-live" else 16), "resources.memory_gib", min_val=1)
    shm_gib = _require_int(raw_res.get("shm_gib", 16 if line == "kaggle-live" else 4), "resources.shm_gib", min_val=1)
    if shm_gib > memory_gib:
        raise ValueError("resources.shm_gib must be <= resources.memory_gib")
    pids = _require_int(raw_res.get("pids", 1024 if line == "kaggle-live" else 512), "resources.pids", min_val=32)
    image_profile = _opt_str(raw_res.get("image_profile"), "resources.image_profile") or "full"
    if image_profile not in IMAGE_PROFILES:
        raise ValueError(f"resources.image_profile must be one of {tuple(IMAGE_PROFILES)}, got {image_profile!r}")
    resources = {
        "worker": worker,
        "gpu_enabled": gpu_enabled,
        "gpus": gpus,
        "gpu_indices": gpu_indices,
        "min_free_gib": min_free_gib,
        "gpu_borrow_mode": gpu_borrow_mode,
        "gpu_borrow_allow_idle_serving": gpu_borrow_allow_idle_serving,
        "gpu_borrow_max_concurrent_jobs": gpu_borrow_max_concurrent_jobs,
        "cpus": cpus,
        "memory_gib": memory_gib,
        "shm_gib": shm_gib,
        "pids": pids,
        "image_profile": image_profile,
        "image": _opt_str(raw_res.get("image"), "resources.image"),
        "image_manifest": _opt_str(raw_res.get("image_manifest"), "resources.image_manifest"),
        "python_env": _opt_str(raw_res.get("python_env"), "resources.python_env"),
        "frozen_snapshot": _opt_bool(raw_res.get("frozen_snapshot"), "resources.frozen_snapshot"),
    }

    # 4. timing_budget
    raw_tb = _require_dict(doc["timing_budget"], "timing_budget")
    _reject_unknown_keys(raw_tb, _TIMING_BUDGET_KEYS, "timing_budget")
    seconds = _require_int(raw_tb.get("seconds"), "timing_budget.seconds", min_val=1)
    seal_buffer = _require_int(raw_tb.get("seal_buffer"), "timing_budget.seal_buffer", min_val=1)
    if seal_buffer >= seconds:
        raise ValueError("timing_budget.seal_buffer must be strictly less than timing_budget.seconds")
    early_finish = _opt_str(raw_tb.get("early_finish"), "timing_budget.early_finish") or "allow"
    if early_finish not in EARLY_FINISH_MODES:
        raise ValueError(f"timing_budget.early_finish must be one of {EARLY_FINISH_MODES}, got {early_finish!r}")
    resolved_timeouts = resolve_task_timeouts(
        comp,
        line,
        task_overrides=task_timeout_overrides,
        task_defaults=task_defaults,
        explicit={
            k: raw_tb[k]
            for k in ("score_timeout", "delivery_timeout")
            if k in raw_tb
        },
        frozen=frozen_timeouts,
    )
    score_timeout = resolved_timeouts["score_timeout"]
    delivery_timeout = resolved_timeouts["delivery_timeout"]
    eval_concurrency = _require_int(
        raw_tb.get("eval_concurrency", 2 if line == "kaggle-live" else 1),
        "timing_budget.eval_concurrency",
        min_val=1,
    )
    eval_intake_margin = _require_float(raw_tb.get("eval_intake_margin", 30.0), "timing_budget.eval_intake_margin", min_val=0.0)
    crash_limit = _require_int(
        raw_tb.get("crash_limit", 2 if line == "kaggle-live" else 1),
        "timing_budget.crash_limit",
        min_val=0,
    )
    raw_max_cost = raw_tb.get("max_cost_usd")
    max_cost_usd: str | None = None
    if raw_max_cost is not None:
        if type(raw_max_cost) in (int, float) and math.isfinite(raw_max_cost) and raw_max_cost >= 0:
            max_cost_usd = str(raw_max_cost)
        elif isinstance(raw_max_cost, str) and raw_max_cost.strip():
            _require_float(float(raw_max_cost), "timing_budget.max_cost_usd", min_val=0.0)
            max_cost_usd = raw_max_cost.strip()
        else:
            raise ValueError("timing_budget.max_cost_usd must be a nonnegative number, numeric string, or null")
    raw_acct_cost = raw_tb.get("account_max_cost_usd")
    account_max_cost_usd: str | None = None
    if raw_acct_cost is not None:
        if type(raw_acct_cost) in (int, float) and math.isfinite(raw_acct_cost) and raw_acct_cost >= 0:
            account_max_cost_usd = str(raw_acct_cost)
        elif isinstance(raw_acct_cost, str) and raw_acct_cost.strip():
            _require_float(float(raw_acct_cost), "timing_budget.account_max_cost_usd", min_val=0.0)
            account_max_cost_usd = raw_acct_cost.strip()
        else:
            raise ValueError("timing_budget.account_max_cost_usd must be a nonnegative number, numeric string, or null")
    subagent_max_cost_usd = _opt_float(raw_tb.get("subagent_max_cost_usd"), "timing_budget.subagent_max_cost_usd")
    if subagent_max_cost_usd is not None and subagent_max_cost_usd <= 0:
        raise ValueError("timing_budget.subagent_max_cost_usd must be positive")
    max_requests = _opt_int(raw_tb.get("max_requests"), "timing_budget.max_requests", min_val=1)
    max_platform_waits = _require_int(
        raw_tb.get("max_platform_waits", 1),
        "timing_budget.max_platform_waits",
        min_val=0,
    )
    platform_wait_min_remaining_sec = _require_float(
        raw_tb.get("platform_wait_min_remaining_sec", 600.0),
        "timing_budget.platform_wait_min_remaining_sec",
        min_val=60.0,
    )
    platform_wait_max_timeout_sec = _opt_float(
        raw_tb.get("platform_wait_max_timeout_sec"),
        "timing_budget.platform_wait_max_timeout_sec",
    )
    if platform_wait_max_timeout_sec is not None and platform_wait_max_timeout_sec < 60.0:
        raise ValueError("timing_budget.platform_wait_max_timeout_sec must be at least 60.0")
    timing_budget = {
        "seconds": seconds,
        "seal_buffer": seal_buffer,
        "early_finish": early_finish,
        "score_timeout": score_timeout,
        "delivery_timeout": delivery_timeout,
        "eval_concurrency": eval_concurrency,
        "eval_intake_margin": eval_intake_margin,
        "crash_limit": crash_limit,
        "max_cost_usd": max_cost_usd,
        "account_max_cost_usd": account_max_cost_usd,
        "subagent_max_cost_usd": subagent_max_cost_usd,
        "max_requests": max_requests,
        "max_platform_waits": max_platform_waits,
        "platform_wait_min_remaining_sec": platform_wait_min_remaining_sec,
        "platform_wait_max_timeout_sec": platform_wait_max_timeout_sec,
    }

    # 5. model_routing
    raw_mr = _require_dict(doc["model_routing"], "model_routing")
    _reject_unknown_keys(raw_mr, _MODEL_ROUTING_KEYS, "model_routing")
    auth_mode = _require_str(raw_mr.get("auth_mode"), "model_routing.auth_mode")
    if auth_mode not in ("gateway", "subscription"):
        raise ValueError(f"model_routing.auth_mode must be 'gateway' or 'subscription', got {auth_mode!r}")
    model_name = _require_str(raw_mr.get("model"), "model_routing.model")
    pi_api = _opt_str(raw_mr.get("pi_api"), "model_routing.pi_api")
    if pi_api is not None and pi_api not in ENDPOINT:
        raise ValueError(f"model_routing.pi_api must be one of {tuple(ENDPOINT)}, got {pi_api!r}")
    if auth_mode == "subscription":
        if pi_api is None:
            pi_api = "openai-responses"
        elif pi_api != "openai-responses":
            raise ValueError("model_routing.auth_mode='subscription' requires pi_api='openai-responses'")
    thinking = _opt_str(raw_mr.get("thinking"), "model_routing.thinking") or ("high" if line == "kaggle-live" else "low")
    if thinking not in THINKING_LEVELS:
        raise ValueError(f"model_routing.thinking must be one of {THINKING_LEVELS}, got {thinking!r}")
    gateway_env_file = _opt_str(raw_mr.get("gateway_env_file"), "model_routing.gateway_env_file")
    if auth_mode == "gateway" and not gateway_env_file:
        raise ValueError("model_routing.gateway_env_file is required when auth_mode='gateway'")
    auth_header = _opt_str(raw_mr.get("auth_header"), "model_routing.auth_header") or "bearer"
    if auth_header not in ("bearer", "x-api-key"):
        raise ValueError(f"model_routing.auth_header must be 'bearer' or 'x-api-key', got {auth_header!r}")
    fallback_gateway_env = _opt_str(raw_mr.get("fallback_gateway_env"), "model_routing.fallback_gateway_env")
    subagent_enabled = _require_bool(raw_mr.get("subagent_enabled", False), "model_routing.subagent_enabled")
    subagent_model = _opt_str(raw_mr.get("subagent_model"), "model_routing.subagent_model")
    subagent_upstream = _opt_str(raw_mr.get("subagent_upstream"), "model_routing.subagent_upstream") or "inherit"
    if subagent_upstream not in ("inherit", "gateway", "subscription", "pool_routing"):
        raise ValueError(
            f"model_routing.subagent_upstream must be 'inherit', 'gateway', 'subscription', or 'pool_routing', got {subagent_upstream!r}"
        )
    subagent_gateway_env = _opt_str(raw_mr.get("subagent_gateway_env"), "model_routing.subagent_gateway_env")
    subagent_auth_header = _opt_str(raw_mr.get("subagent_auth_header"), "model_routing.subagent_auth_header") or "bearer"
    if subagent_auth_header not in ("bearer", "x-api-key"):
        raise ValueError(f"model_routing.subagent_auth_header must be 'bearer' or 'x-api-key', got {subagent_auth_header!r}")
    subagent_api_style = _opt_str(raw_mr.get("subagent_api_style"), "model_routing.subagent_api_style") or "auto"
    if subagent_api_style not in ("auto", "responses", "completions", "anthropic"):
        raise ValueError("model_routing.subagent_api_style must be 'auto', 'responses', 'completions', or 'anthropic'")
    subagent_thinking = _opt_str(raw_mr.get("subagent_thinking"), "model_routing.subagent_thinking")
    if subagent_thinking is not None and subagent_thinking not in THINKING_LEVELS:
        raise ValueError(f"model_routing.subagent_thinking must be one of {THINKING_LEVELS}, got {subagent_thinking!r}")
    subagent_name = _opt_str(raw_mr.get("subagent_name"), "model_routing.subagent_name") or "sol-worker"
    max_concurrent_subagents = _require_int(
        raw_mr.get("max_concurrent_subagents", DEFAULT_MAX_CONCURRENT_SUBAGENTS),
        "model_routing.max_concurrent_subagents",
        min_val=1,
        max_val=64,
    )
    if subagent_enabled and not subagent_model:
        raise ValueError("model_routing.subagent_model is required when subagent_enabled=true")
    reject_agy_identifier(model_name, "model_routing.model")
    if subagent_model:
        reject_agy_identifier(subagent_model, "model_routing.subagent_model")
    if subagent_upstream == "gateway":
        if not subagent_enabled:
            raise ValueError("model_routing.subagent_upstream='gateway' requires subagent_enabled=true")
        if not subagent_gateway_env:
            raise ValueError("model_routing.subagent_gateway_env is required when subagent_upstream='gateway'")
        if subagent_model == model_name:
            raise ValueError("model_routing.subagent_model must differ from primary model when subagent_upstream='gateway'")
    elif subagent_upstream in ("subscription", "pool_routing"):
        if not subagent_enabled:
            raise ValueError(f"model_routing.subagent_upstream={subagent_upstream!r} requires subagent_enabled=true")
    elif subagent_gateway_env is not None:
        raise ValueError("model_routing.subagent_gateway_env requires subagent_upstream='gateway'")
    quota_policy = _opt_str(raw_mr.get("quota_policy"), "model_routing.quota_policy") or "pause"
    if quota_policy not in ("pause", "fallback_gateway"):
        raise ValueError(f"model_routing.quota_policy must be 'pause' or 'fallback_gateway', got {quota_policy!r}")
    if quota_policy == "fallback_gateway" and not fallback_gateway_env:
        raise ValueError("model_routing.fallback_gateway_env is required when quota_policy='fallback_gateway'")
    # Default quota_limit=0 (429-only subscription quota handling, no preemptive % brake).
    quota_limit = _require_float(raw_mr.get("quota_limit", 0), "model_routing.quota_limit", min_val=0.0, max_val=100.0)
    vision = _opt_bool(raw_mr.get("vision"), "model_routing.vision")
    model_routing = {
        "auth_mode": auth_mode,
        "model": model_name,
        "pi_api": pi_api,
        "thinking": thinking,
        "gateway_env_file": gateway_env_file,
        "gateway_origin_var": _opt_str(raw_mr.get("gateway_origin_var"), "model_routing.gateway_origin_var") or "RSI_MODEL_BASE_URL",
        "gateway_key_var": _opt_str(raw_mr.get("gateway_key_var"), "model_routing.gateway_key_var"),
        "auth_header": auth_header,
        "fallback_gateway_env": fallback_gateway_env,
        "subagent_enabled": subagent_enabled,
        "subagent_model": subagent_model if subagent_enabled else None,
        "subagent_upstream": subagent_upstream if subagent_enabled else "inherit",
        "subagent_gateway_env": subagent_gateway_env if subagent_enabled else None,
        "subagent_auth_header": subagent_auth_header,
        "subagent_api_style": subagent_api_style,
        "subagent_thinking": subagent_thinking if subagent_enabled else None,
        "subagent_name": subagent_name,
        "max_concurrent_subagents": max_concurrent_subagents,
        "quota_policy": quota_policy,
        "quota_limit": quota_limit,
        "vision": vision,
        "context_window": _opt_int(raw_mr.get("context_window"), "model_routing.context_window", min_val=1024),
        "max_output_tokens": _opt_int(raw_mr.get("max_output_tokens"), "model_routing.max_output_tokens", min_val=128),
        "input_per_million": _opt_str(str(raw_mr["input_per_million"]), "model_routing.input_per_million") if raw_mr.get("input_per_million") is not None else None,
        "output_per_million": _opt_str(str(raw_mr["output_per_million"]), "model_routing.output_per_million") if raw_mr.get("output_per_million") is not None else None,
    }

    # 5b. alt_worker (Director-only strictly rate-limited heterogeneous advisor)
    raw_alt = doc.get("alt_worker") if "alt_worker" in doc else raw_mr.get("alt_worker")
    if raw_alt is None:
        raw_alt = {}
    raw_alt = _without_retired_alt_worker_caps(_require_dict(raw_alt, "alt_worker"))
    _reject_unknown_keys(raw_alt, _ALT_WORKER_KEYS, "alt_worker")
    alt_enabled = (
        _require_bool(raw_alt["enabled"], "alt_worker.enabled")
        if "enabled" in raw_alt
        else is_live_mode
    )
    if is_research_offline and alt_enabled:
        raise ValueError("rsi_research_forbids_alt_worker: alt_worker must be disabled in rsi-research")
    alt_name = _opt_str(raw_alt.get("name"), "alt_worker.name") or "alt-worker"
    identifier(alt_name)
    alt_caller_scope = _opt_str(raw_alt.get("caller_scope"), "alt_worker.caller_scope") or "director_only"
    if alt_caller_scope != "director_only":
        raise ValueError("alt_worker.caller_scope must be 'director_only'")
    alt_origin = _opt_str(raw_alt.get("origin"), "alt_worker.origin") or DEFAULT_ALT_WORKER_ORIGIN
    if alt_origin.rstrip("/") != DEFAULT_ALT_WORKER_ORIGIN.rstrip("/"):
        raise ValueError(
            f"alt_worker.origin is locked to controlled Phanthy 8789 gateway {DEFAULT_ALT_WORKER_ORIGIN!r}, got {alt_origin!r}"
        )
    alt_origin = DEFAULT_ALT_WORKER_ORIGIN
    alt_upstream = _opt_str(raw_alt.get("upstream"), "alt_worker.upstream") or "gateway"
    if alt_upstream != "gateway":
        raise ValueError("alt_worker.upstream must be 'gateway'")
    alt_endpoint = _opt_str(raw_alt.get("endpoint"), "alt_worker.endpoint") or "/v1/messages"
    if alt_endpoint != "/v1/messages":
        raise ValueError("alt_worker.endpoint must be '/v1/messages'")
    alt_pi_api = _opt_str(raw_alt.get("pi_api"), "alt_worker.pi_api") or "anthropic-messages"
    if alt_pi_api != "anthropic-messages":
        raise ValueError("alt_worker.pi_api must be 'anthropic-messages'")
    alt_auth_header = _opt_str(raw_alt.get("auth_header"), "alt_worker.auth_header") or "x-api-key"
    if alt_auth_header not in ("x-api-key", "bearer"):
        raise ValueError("alt_worker.auth_header must be 'x-api-key' or 'bearer'")
    default_alt_model = (
        KAGGLE_DEFAULT_ALT_WORKER_MODEL
        if (line == "kaggle-live" and alt_enabled and is_live_mode and not raw_alt.get("accepted_upstream_models"))
        else DEFAULT_ALT_WORKER_MODEL
    )
    alt_model = _opt_str(raw_alt.get("model"), "alt_worker.model") or default_alt_model
    if alt_model not in ALLOWED_ALT_WORKER_MODELS:
        raise ValueError(
            f"alt_worker.model is locked to controlled Phanthy models {ALLOWED_ALT_WORKER_MODELS!r} (never AGY/custom), got {alt_model!r}"
        )
    alt_key_file = validate_alt_worker_key_file_path(
        _opt_str(raw_alt.get("key_file"), "alt_worker.key_file") or DEFAULT_ALT_WORKER_KEY_FILE
    )
    alt_effort = _opt_str(raw_alt.get("effort"), "alt_worker.effort") or "high"
    if alt_effort not in THINKING_LEVELS:
        raise ValueError(f"alt_worker.effort must be one of {THINKING_LEVELS}")
    raw_rl = _require_dict(raw_alt.get("rate_limits", {}), "alt_worker.rate_limits")
    _reject_unknown_keys(raw_rl, _ALT_WORKER_RATE_LIMIT_KEYS, "alt_worker.rate_limits")
    alt_max_calls = _require_int(
        raw_alt.get("max_calls_per_run", raw_rl.get("max_calls_per_run", DEFAULT_ALT_WORKER_MAX_CALLS)),
        "alt_worker.max_calls_per_run",
        min_val=1,
        max_val=30,
    )
    alt_max_concurrent = _require_int(
        raw_alt.get("max_concurrent_calls", raw_rl.get("max_concurrent_calls", DEFAULT_ALT_WORKER_MAX_CONCURRENT)),
        "alt_worker.max_concurrent_calls",
        min_val=1,
        max_val=4,
    )
    alt_min_credits = _require_int(
        raw_alt.get("min_remaining_total_credits", raw_rl.get("min_remaining_total_credits", DEFAULT_ALT_WORKER_MIN_CREDITS)),
        "alt_worker.min_remaining_total_credits",
        min_val=0,
    )
    alt_quota_url = (
        _opt_str(raw_alt.get("quota_probe_url", raw_rl.get("quota_probe_url")), "alt_worker.quota_probe_url")
        or DEFAULT_ALT_WORKER_QUOTA_URL
    )
    if alt_quota_url.rstrip("/") != DEFAULT_ALT_WORKER_QUOTA_URL.rstrip("/"):
        raise ValueError(
            f"alt_worker.quota_probe_url is locked to {DEFAULT_ALT_WORKER_QUOTA_URL!r}, got {alt_quota_url!r}"
        )
    alt_quota_url = DEFAULT_ALT_WORKER_QUOTA_URL
    alt_accepted = _require_str_list(
        raw_alt.get("accepted_upstream_models", [alt_model]),
        "alt_worker.accepted_upstream_models",
    )
    if not alt_accepted or any(m != alt_model for m in alt_accepted):
        raise ValueError(
            f"alt_worker.accepted_upstream_models is locked to [{alt_model!r}], got {alt_accepted!r}"
        )
    alt_forbidden_eps = _require_str_list(
        raw_alt.get("forbidden_endpoints", ["/v1/messages/count_tokens"]),
        "alt_worker.forbidden_endpoints",
    )
    if "/v1/messages/count_tokens" not in alt_forbidden_eps:
        alt_forbidden_eps.append("/v1/messages/count_tokens")
    alt_worker = {
        "enabled": bool(alt_enabled and is_live_mode),
        "name": alt_name,
        "caller_scope": alt_caller_scope,
        "upstream": alt_upstream,
        "origin": alt_origin,
        "endpoint": alt_endpoint,
        "pi_api": alt_pi_api,
        "auth_header": alt_auth_header,
        "anthropic_version": _opt_str(raw_alt.get("anthropic_version"), "alt_worker.anthropic_version") or "2023-06-01",
        "key_file": alt_key_file,
        "model": alt_model,
        "accepted_upstream_models": [alt_model],
        "context_window": _require_int(raw_alt.get("context_window", 1000000), "alt_worker.context_window", min_val=4096),
        "max_output_tokens": _require_int(raw_alt.get("max_output_tokens", 16384), "alt_worker.max_output_tokens", min_val=256),
        "effort": alt_effort,
        "max_calls_per_run": alt_max_calls,
        "max_concurrent_calls": alt_max_concurrent,
        "min_remaining_total_credits": alt_min_credits,
        "quota_probe_url": alt_quota_url,
        "forbidden_endpoints": alt_forbidden_eps,
    }

    # 6. network_research
    raw_nr = _require_dict(doc.get("network_research", doc.get("network")), "network_research")
    _reject_unknown_keys(raw_nr, _NETWORK_KEYS, "network_research")

    # L1 Search
    raw_l1 = _require_dict(raw_nr.get("l1_search", {}), "network_research.l1_search")
    _reject_unknown_keys(raw_l1, _L1_SEARCH_KEYS, "network_research.l1_search")
    l1_enabled = (
        _require_bool(raw_l1["enabled"], "network_research.l1_search.enabled")
        if "enabled" in raw_l1
        else is_live_mode
    )
    if is_research_offline and l1_enabled:
        raise ValueError("rsi_research_forbids_external_network: network_research.l1_search.enabled must be false")
    l1_max_calls = _require_int(
        raw_l1.get("max_calls_per_run", DEFAULT_L1_MAX_CALLS),
        "network_research.l1_search.max_calls_per_run",
        min_val=0, max_val=1000,
    )
    l1_env_file = _opt_str(raw_l1.get("search_env_file"), "network_research.l1_search.search_env_file")
    l1_search = {
        "enabled": l1_enabled,
        "max_calls_per_run": l1_max_calls,
        "search_env_file": l1_env_file,
    }

    # L2 Egress
    raw_l2 = _require_dict(raw_nr.get("l2_egress", {}), "network_research.l2_egress")
    _reject_unknown_keys(raw_l2, _L2_EGRESS_KEYS, "network_research.l2_egress")
    l2_enabled = (
        _require_bool(raw_l2["enabled"], "network_research.l2_egress.enabled")
        if "enabled" in raw_l2
        else is_live_mode
    )
    if is_research_offline and l2_enabled:
        raise ValueError("rsi_research_forbids_external_network: network_research.l2_egress.enabled must be false")
    if "allow_public" in raw_l2:
        l2_allow_public = _require_bool(raw_l2["allow_public"], "network_research.l2_egress.allow_public")
    elif "allowed_domains" in raw_l2:
        l2_allow_public = False
    else:
        l2_allow_public = bool(l2_enabled and is_live_mode)
    if is_research_offline and l2_allow_public:
        raise ValueError("rsi_research_forbids_external_network: network_research.l2_egress.allow_public must be false")
    l2_proxy_url = _opt_str(raw_l2.get("proxy_url"), "network_research.l2_egress.proxy_url")
    if l2_proxy_url is None and l2_enabled and l2_allow_public and "proxy_url" not in raw_l2:
        l2_proxy_url = DEFAULT_PROXY_URL
    if l2_proxy_url is not None:
        scheme, host, port = parse_proxy_url(l2_proxy_url)
        l2_proxy_url = format_proxy_url(scheme, host, port)
    l2_allowed = _require_str_list(raw_l2.get("allowed_domains", []), "network_research.l2_egress.allowed_domains")
    if l2_allowed:
        l2_allowed = list(_validate_domain_list(l2_allowed, "allowed domain"))
    l2_blocked = _require_str_list(raw_l2.get("blocked_domains", []), "network_research.l2_egress.blocked_domains")
    if l2_blocked:
        l2_blocked = list(_validate_domain_list(l2_blocked, "blocked domain"))
    raw_direct = raw_l2.get("direct_domains")
    if raw_direct is None:
        l2_direct = list(DEFAULT_DIRECT_DOMAINS)
    else:
        l2_direct = list(_validate_domain_list(_require_str_list(raw_direct, "network_research.l2_egress.direct_domains"), "direct domain"))
    raw_ports = raw_l2.get("ports", [80, 443])
    if not isinstance(raw_ports, list) or not raw_ports or not all(type(p) is int and 0 < p < 65536 for p in raw_ports):
        raise ValueError("network_research.l2_egress.ports must be a non-empty list of valid TCP ports")
    if set(raw_ports) & FORBIDDEN_PORTS:
        raise ValueError("network_research.l2_egress.ports contains a forbidden port")
    if l2_enabled and not l2_allow_public and not l2_allowed:
        raise ValueError(
            "network_research.l2_egress.enabled=true requires a non-empty allowed_domains allowlist (fail-closed)"
        )
    effective_blocked = list(dict.fromkeys((*DEFAULT_BLOCKED_DOMAINS, *l2_blocked)))
    l2_egress = {
        "enabled": l2_enabled,
        "allow_public": l2_allow_public,
        "proxy_url": l2_proxy_url,
        "allowed_domains": l2_allowed,
        "blocked_domains": l2_blocked,
        "effective_blocked_domains": effective_blocked,
        "direct_domains": l2_direct,
        "ports": sorted(set(raw_ports)),
    }

    # L3 Deep Research
    raw_l3 = _require_dict(raw_nr.get("l3_dr", {}), "network_research.l3_dr")
    _reject_unknown_keys(raw_l3, _L3_DR_KEYS, "network_research.l3_dr")
    l3_enabled = (
        _require_bool(raw_l3["enabled"], "network_research.l3_dr.enabled")
        if "enabled" in raw_l3
        else is_live_mode
    )
    if is_research_offline and l3_enabled:
        raise ValueError("rsi_research_forbids_external_network: network_research.l3_dr.enabled must be false")
    l3_default_provider, l3_allowed_providers = resolve_dr_providers(
        raw_l3.get("default_provider", LIVE_DEFAULT_DR_PROVIDER),
        _require_str_list(raw_l3.get("allowed_providers", list(DR_PROVIDERS)), "network_research.l3_dr.allowed_providers"),
    )
    l3_allow_follow_up = _require_bool(raw_l3.get("allow_follow_up", True), "network_research.l3_dr.allow_follow_up")
    l3_max_per_run = _require_int(
        raw_l3.get("max_per_run", DEFAULT_MAX_DR_PER_RUN),
        "network_research.l3_dr.max_per_run",
        min_val=0, max_val=50,
    )
    l3_max_per_day = _require_int(
        raw_l3.get("max_per_day", DEFAULT_MAX_DR_PER_DAY),
        "network_research.l3_dr.max_per_day",
        min_val=0,
    )
    l3_timeout = _require_float(raw_l3.get("timeout_sec", DEFAULT_JOB_TIMEOUT_SEC), "network_research.l3_dr.timeout_sec")
    if l3_timeout <= 0:
        raise ValueError("network_research.l3_dr.timeout_sec must be positive")
    l3_min_remaining = _require_float(
        raw_l3.get("min_remaining_sec", DEFAULT_MIN_REMAINING_SEC),
        "network_research.l3_dr.min_remaining_sec",
        min_val=0.0,
    )
    l3_health_url = _opt_str(raw_l3.get("health_url"), "network_research.l3_dr.health_url") or DEFAULT_GATEWAY_HEALTH_URL
    l3_effective = bool(is_live_mode and l3_enabled and l3_max_per_run > 0)
    l3_dr = {
        "enabled": l3_enabled,
        "effective_enabled": l3_effective,
        "adapter": "DeepResearchManager" if l3_effective else "DisabledDRAdapter",
        "default_provider": l3_default_provider,
        "allowed_providers": l3_allowed_providers,
        "allow_follow_up": l3_allow_follow_up,
        "max_per_run": l3_max_per_run,
        "max_per_day": l3_max_per_day,
        "timeout_sec": l3_timeout,
        "min_remaining_sec": l3_min_remaining,
        "health_url": l3_health_url,
        "web_research_bin": _opt_str(raw_l3.get("web_research_bin"), "network_research.l3_dr.web_research_bin"),
    }

    # Primary-source fetch & scholarly paper search
    raw_fetch = _require_dict(raw_nr.get("fetch", {}), "network_research.fetch")
    _reject_unknown_keys(raw_fetch, _FETCH_KEYS, "network_research.fetch")
    fetch_enabled = (
        _require_bool(raw_fetch["enabled"], "network_research.fetch.enabled")
        if "enabled" in raw_fetch
        else is_live_mode
    )
    if is_research_offline and fetch_enabled:
        raise ValueError("rsi_research_forbids_external_network: network_research.fetch.enabled must be false")
    fetch_cfg = {
        "enabled": bool(fetch_enabled and is_live_mode),
        "max_bytes": _require_int(raw_fetch.get("max_bytes", 2 * 1024 * 1024), "network_research.fetch.max_bytes", min_val=4096, max_val=10 * 1024 * 1024),
        "timeout_sec": _require_float(raw_fetch.get("timeout_sec", 25.0), "network_research.fetch.timeout_sec", min_val=1.0, max_val=60.0),
    }

    raw_paper = _require_dict(raw_nr.get("paper", {}), "network_research.paper")
    _reject_unknown_keys(raw_paper, _PAPER_KEYS, "network_research.paper")
    paper_enabled = (
        _require_bool(raw_paper["enabled"], "network_research.paper.enabled")
        if "enabled" in raw_paper
        else is_live_mode
    )
    if is_research_offline and paper_enabled:
        raise ValueError("rsi_research_forbids_external_network: network_research.paper.enabled must be false")
    paper_cfg = {
        "enabled": bool(paper_enabled and is_live_mode),
        "timeout_sec": _require_float(raw_paper.get("timeout_sec", 25.0), "network_research.paper.timeout_sec", min_val=1.0, max_val=60.0),
    }

    network_research = {
        "l1_search": l1_search,
        "l2_egress": l2_egress,
        "l3_dr": l3_dr,
        "fetch": fetch_cfg,
        "paper": paper_cfg,
    }

    # 7. submission
    raw_sub = _require_dict(doc["submission"], "submission")
    _reject_unknown_keys(raw_sub, _SUBMISSION_KEYS, "submission")
    sub_enabled = _require_bool(raw_sub.get("enabled", False), "submission.enabled")
    sub_disabled = _require_bool(
        raw_sub.get("platform_submissions_disabled", False),
        "submission.platform_submissions_disabled",
    )
    sub_enable_platform = _opt_bool(raw_sub.get("enable_platform"), "submission.enable_platform")
    sub_disabled_reason = _opt_str(
        raw_sub.get("platform_submissions_disabled_reason"),
        "submission.platform_submissions_disabled_reason",
    )
    if sub_disabled or sub_enable_platform is False:
        reason = sub_disabled_reason or "profile marks submission.platform_submissions_disabled=true / enable_platform=false"
        if sub_enabled:
            raise ValueError(f"platform_submissions_disabled_by_contract: {reason}")
    sub_ack = _require_bool(
        raw_sub.get("allow_main_account_explicit_ack", False),
        "submission.allow_main_account_explicit_ack",
    )
    submission = validate_submission_accounts(
        raw_sub.get("accounts", []),
        enabled=sub_enabled,
        allow_main_account_explicit_ack=sub_ack,
        line=line,
    )
    if raw_sub.get("allow_test_account_final") is not None:
        submission["allow_test_account_final"] = _require_bool(
            raw_sub["allow_test_account_final"], "submission.allow_test_account_final"
        )
    if sub_disabled or sub_enable_platform is False:
        submission["effective_enabled"] = False
        submission["enabled"] = False
        submission["accounts"] = []
        submission["platform_submissions_disabled"] = True
        submission["platform_submissions_disabled_reason"] = (
            sub_disabled_reason or "profile marks submission.platform_submissions_disabled=true / enable_platform=false"
        )
    if line == "kaggle-live" and submission["effective_enabled"] and not target["platform_config_path"]:
        raise ValueError("target.platform_config_path is required when submission.enabled=true and accounts is non-empty")

    # 8. post_run
    raw_pr = _require_dict(doc["post_run"], "post_run")
    _reject_unknown_keys(raw_pr, _POST_RUN_KEYS, "post_run")
    post_run = {
        "auto_u_local": _require_bool(raw_pr.get("auto_u_local", True), "post_run.auto_u_local"),
        "update_tree_if_uncontested": _require_bool(
            raw_pr.get("update_tree_if_uncontested", True),
            "post_run.update_tree_if_uncontested",
        ),
        "notify_on_complete": _require_bool(raw_pr.get("notify_on_complete", True), "post_run.notify_on_complete"),
    }

    extra = {}
    memory = normalize_memory(doc)
    if memory is not None:
        extra["memory"] = memory
        bindings = doc.get("memory_bindings", [])
        if not isinstance(bindings, list) or any(not isinstance(b, dict) for b in bindings) or (
            [b.get("source_id") for b in bindings] != [s["source_id"] for s in memory["sources"]]
        ):
            raise ValueError("memory_bindings must match selected sources in order")
        extra["memory_bindings"] = bindings
        if "memory_tree_path" in doc:
            extra["memory_tree_path"] = _require_str(doc["memory_tree_path"], "memory_tree_path")
    purity_tag, sp_warnings = compute_purity_tag(startpoint, memory=memory)
    startpoint["purity_tag"] = purity_tag
    profile_warnings.extend(sp_warnings)
    if "context" in doc:
        extra["context"] = normalize_context(doc["context"])
    if "save_assets" in raw_pr:
        post_run["save_assets"] = _require_bool(raw_pr["save_assets"], "post_run.save_assets")
        if post_run["save_assets"] and not post_run["auto_u_local"]:
            raise ValueError("save_assets requires auto_u_local")
    if "pool_routing" in doc and doc["pool_routing"] is not None:
        pr_parsed = parse_pool_routing_block(doc["pool_routing"], is_research_offline=is_research_offline)
        extra["pool_routing"] = pr_parsed
        if (
            "alt_worker" in pr_parsed["roles"]
            and "min_remaining_total_credits" not in raw_alt
            and "min_remaining_total_credits" not in raw_rl
        ):
            alt_worker["min_remaining_total_credits"] = int(pr_parsed["roles"]["alt_worker"]["reserve_credits"])
        elif (
            "min_remaining_total_credits" not in raw_alt
            and "min_remaining_total_credits" not in raw_rl
        ):
            alt_worker["min_remaining_total_credits"] = int(pr_parsed["personal_reserve_credits"])
    extra_keys_check = {k for k in extra if k != "pool_routing"}
    if (extra_keys_check or "save_assets" in raw_pr) and not (
        (line == "kaggle-live" and target_task == "kaggle" and target_mode == "live") or line == "darvin"
    ):
        raise ValueError("memory and context require a supported live target")
    return {
        **extra,
        "schema_version": SCHEMA_VERSION,
        "line": line,
        "profile_id": _opt_str(doc.get("profile_id"), "profile_id"),
        "run_id": _opt_str(doc.get("run_id"), "run_id"),
        "run_dir": _opt_str(doc.get("run_dir"), "run_dir"),
        "state_root": _opt_str(doc.get("state_root"), "state_root"),
        "notes": _opt_str(doc.get("notes"), "notes"),
        "asset_policy": _require_str(doc["asset_policy"], "asset_policy") if doc.get("asset_policy") is not None else None,
        "asset_controls": resolve_asset_controls(doc.get("asset_controls", {})),
        "batch_llm": resolve_batch_llm(doc.get("batch_llm", {})),
        "purity_tag": purity_tag,
        "warnings": profile_warnings,
        "target": target,
        "startpoint": startpoint,
        "resources": resources,
        "timing_budget": timing_budget,
        "model_routing": model_routing,
        "alt_worker": alt_worker,
        "network_research": network_research,
        "submission": submission,
        "post_run": post_run,
    }


def load_profile(
    path: str | Path,
    *,
    task_timeout_overrides: Mapping[str, Mapping[str, int]] | None = None,
    task_defaults: Mapping[str, Any] | None = None,
    frozen_timeouts: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"profile file not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"invalid JSON in profile {p}: {exc}") from None
    return parse_profile(
        raw,
        task_timeout_overrides=task_timeout_overrides,
        task_defaults=task_defaults,
        frozen_timeouts=frozen_timeouts,
    )


def redact_policy_for_output(obj: Any) -> Any:
    """Recursively strip any accidental secret-bearing keys (keeping file paths intact)."""
    if isinstance(obj, dict):
        cleaned = {}
        for k, v in obj.items():
            kl = str(k).lower()
            is_path_ref = kl.endswith(("_file", "_path", "_dir", "_var", "_url"))
            if kl != "max_tokens_per_run" and not (kl == "reset_context_tokens" and type(v) is int) and not is_path_ref and any(tok in kl for tok in _SECRET_FIELD_SUBSTRINGS):
                cleaned[k] = "[REDACTED]"
            else:
                cleaned[k] = redact_policy_for_output(v)
        return cleaned
    if isinstance(obj, list):
        return [redact_policy_for_output(x) for x in obj]
    return obj


def _normalize_for_resume_compare(policy: dict[str, Any]) -> dict[str, Any]:
    """Return canonical policy view for strict resume drift checks.

    On a profile-driven resume (`startpoint.mode='resume'`), the transition from initial startpoint
    mode (`warm`/`greenfield`) to `resume` is expected; every operational/security/budget/network/
    submission/writeback/isolation policy field MUST remain identical.
    Historical pre-Item-#145 `LAUNCH_POLICY.json` files lacking `gpu_borrow_mode`,
    `gpu_borrow_allow_idle_serving`, or `adapters.gpu_borrow` are normalized with legacy defaults
    (`dedicated` / `False`) so resuming older dedicated runs never triggers false drift errors.
    """
    copy = json.loads(json.dumps(policy))
    copy.setdefault("gpu_borrow_mode", "dedicated")
    copy.setdefault("gpu_borrow_allow_idle_serving", False)
    copy.setdefault("gpu_borrow_max_concurrent_jobs", 1)
    copy.setdefault("max_concurrent_subagents", DEFAULT_MAX_CONCURRENT_SUBAGENTS)
    if "gpu_borrow_share_scope" not in copy:
        copy["gpu_borrow_share_scope"] = (
            "idle_serving_only" if bool(copy.get("gpu_borrow_allow_idle_serving", False)) else "empty_only"
        )
    adapters = copy.get("adapters")
    if isinstance(adapters, dict) and "gpu_borrow" not in adapters:
        adapters = dict(adapters)
        adapters["gpu_borrow"] = "GpuJobRunner" if (copy.get("mode") == "live" and not copy.get("dry_run")) else "Disabled"
        copy["adapters"] = adapters
    if not (copy.get("batch_llm") or {}).get("enabled"):
        copy.pop("batch_llm", None)
    if "network_research" in copy:
        copy["network_research"] = _without_retired_tool_caps(copy["network_research"])
    network = copy.get("network_research") or {}
    dr = network.get("l3_dr")
    if isinstance(dr, dict):
        if dr.get("default_provider") == "chatgpt":
            dr["default_provider"] = LIVE_DEFAULT_DR_PROVIDER
        if dr.get("effective_enabled"):
            dr.setdefault("allowed_providers", ["chatgpt_dr", "chatgpt_pro", "gemini_chat"])
            dr["allowed_providers"].sort()
            dr.setdefault("allow_follow_up", False)
        else:
            dr.pop("allowed_providers", None)
            dr.pop("allow_follow_up", None)
    asset = copy.get("asset_policy")
    if isinstance(asset, dict) and asset.get("automatic"):
        asset.setdefault("allow_remote_fetch", False)
        if not asset["allow_remote_fetch"]:
            asset.pop("remote_cache_dir", None)
    alt = copy.get("alt_worker")
    if isinstance(alt, dict):
        copy["alt_worker"] = _without_retired_alt_worker_caps(alt)
    if copy.get("pool_routing") is None:
        copy.pop("pool_routing", None)
    sp = copy.get("startpoint")
    if isinstance(sp, dict):
        sp = dict(sp)
        sp.pop("mode", None)
        sp.pop("resume_run_dir", None)
        sp.pop("purity_tag", None)
        copy["startpoint"] = sp
    return copy


def validate_resume_policy(frozen: dict[str, Any], current: dict[str, Any]) -> None:
    """Fail-closed comparison between frozen LAUNCH_POLICY.json and current launch policy on --resume."""
    left = _normalize_for_resume_compare(frozen)
    right = _normalize_for_resume_compare(current)
    if left == right:
        return
    diffs: list[str] = []
    for key in sorted(set(left.keys()) | set(right.keys())):
        if left.get(key) != right.get(key):
            diffs.append(key)
    raise ValueError(
        "resume policy differs from the frozen launch (drifted field(s): " + ", ".join(diffs) + ")"
    )
