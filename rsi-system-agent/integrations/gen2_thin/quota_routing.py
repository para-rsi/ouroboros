"""Unified 3-pool quota-aware routing core (Personal 8789 / RSI API / Codex Subscription).

Pure-plumbing stdlib-only single source of truth shared by:
- gen2_thin ModelRelay (Director / Subagent / Alt-Worker)
- gen2_thin profile validation & gen2_run / darvin_service_runner
- Darvin Visual Judge (ConcurrentVLMGSBJudge / rubric_judge)
- 24020 Experiment Board compatibility matrix & quota caching
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from http import client as http_client
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable
from urllib.parse import urlsplit

from ._host import write_object

POOL_PERSONAL = "personal"
POOL_RSI_API = "rsi_api"
POOL_SUBSCRIPTION = "subscription"
VALID_POOLS: tuple[str, ...] = (POOL_PERSONAL, POOL_RSI_API, POOL_SUBSCRIPTION)

ROUTE_MODE_PERSONAL_THEN_RSI = "personal_then_rsi"
ROUTE_MODE_PERSONAL_THEN_SUBSCRIPTION = "personal_then_subscription"
ROUTE_MODE_PERSONAL_ONLY = "personal_only"
ROUTE_MODE_RSI_ONLY = "rsi_only"
ROUTE_MODE_SUBSCRIPTION_ONLY = "subscription_only"
ROUTE_MODES: tuple[str, ...] = (
    ROUTE_MODE_PERSONAL_THEN_RSI,
    ROUTE_MODE_PERSONAL_THEN_SUBSCRIPTION,
    ROUTE_MODE_PERSONAL_ONLY,
    ROUTE_MODE_RSI_ONLY,
    ROUTE_MODE_SUBSCRIPTION_ONLY,
)

ROLE_DIRECTOR = "director"
ROLE_SUBAGENT = "subagent"
ROLE_VISUAL_JUDGE = "visual_judge"
ROLE_ALT_WORKER = "alt_worker"
VALID_ROLES: tuple[str, ...] = (
    ROLE_DIRECTOR,
    ROLE_SUBAGENT,
    ROLE_VISUAL_JUDGE,
    ROLE_ALT_WORKER,
)

DEFAULT_PERSONAL_ORIGIN = "http://127.0.0.1:8789"
DEFAULT_PERSONAL_QUOTA_URL = "http://127.0.0.1:8789/v1/quota"
DEFAULT_PERSONAL_KEY_FILE = "~/.config/phanthy-local-api/api-key"
DEFAULT_PERSONAL_RESERVE_CREDITS = 8000
DEFAULT_PERSONAL_MONTHLY_RESERVE_CREDITS = 150_000
DEFAULT_PERSONAL_HYSTERESIS_CREDITS = 500
DEFAULT_QUOTA_CACHE_TTL_SEC = 60.0
DEFAULT_PERSONAL_DAILY_TOTAL_CREDITS = 35000
DEFAULT_PERSONAL_MONTHLY_TOTAL_CREDITS = 1_050_000
MAX_PERSONAL_RESERVE_CREDITS = 1_050_000
DEFAULT_MONTHLY_DAILY_PACING_ENABLED = True
DEFAULT_MONTHLY_DAILY_PACING_MULTIPLIER = 1.5
DEFAULT_MONTHLY_SPRINT_DAYS = 5
DEFAULT_PHANTHY_PACING_STATE_FILE = "~/.local/state/rsi-phanthy-pacing.json"
_CST_TZ = timezone(timedelta(hours=8))
DEFAULT_RSI_API_ORIGIN = "http://172.28.4.3:4000"
DEFAULT_RSI_KAGGLE_ENV_FILE = "~/.config/rsi-secrets/rsi-lab-kaggle-provider.env"
DEFAULT_RSI_RESEARCH_ENV_FILE = "~/.config/rsi-secrets/rsi-research-provider.env"

COOLDOWN_TRANSIENT_SEC = 60.0
COOLDOWN_AUTH_SEC = 300.0
COOLDOWN_QUOTA_MAX_SEC = 300.0
COOLDOWN_QUOTA_MIN_SEC = 30.0

POOL_SERVICE_LABELS: dict[str, str] = {
    POOL_PERSONAL: "phanthy_local_api",
    POOL_RSI_API: "phanrouter",
    POOL_SUBSCRIPTION: "openai_codex_subscription",
}

POOL_TELEMETRY_PROVIDERS: dict[str, str] = {
    POOL_PERSONAL: "phanthy_local_api",
    POOL_RSI_API: "phanrouter",
    POOL_SUBSCRIPTION: "openai-codex",
}

# Canonical model ID -> {pool_id: upstream_model_id}
POOL_MODEL_MAP: dict[str, dict[str, str]] = {
    "gpt-6.2-sol": {
        POOL_PERSONAL: "gpt-6.2-sol",
        POOL_RSI_API: "phanrouter-PR-O-6.2-sol",
        POOL_SUBSCRIPTION: "gpt-6.2-sol",
    },
    "deepseek-v4.1-flash-1017": {
        POOL_PERSONAL: "deepseek-v4.1-flash-1017",
        POOL_RSI_API: "phanrouter-deepseek-v4.1-flash-1017",
    },
    "gpt-6.2-astra": {
        POOL_PERSONAL: "gpt-6.2-astra",
        POOL_SUBSCRIPTION: "gpt-6.2-astra",
    },
    "gpt-6.3-astra": {
        POOL_PERSONAL: "gpt-6.3-astra",
        POOL_SUBSCRIPTION: "gpt-6.3-astra",
    },
    "claude-opus-5-5": {
        POOL_PERSONAL: "claude-opus-5-5",
    },
    "claude-fable-5-2": {
        POOL_PERSONAL: "claude-fable-5-2",
    },
    "claude-sonnet-5-5": {
        POOL_PERSONAL: "claude-sonnet-5-5",
    },
}

_MODEL_ALIASES: dict[str, str] = {
    "phanrouter-pr-o-6.2-sol": "gpt-6.2-sol",
    "pr-o-6.2-sol": "gpt-6.2-sol",
    "phanrouter-deepseek-v4.1-flash-1017": "deepseek-v4.1-flash-1017",
    "deepseek-v4-1-flash-261017": "deepseek-v4.1-flash-1017",
}

CUSTOM_MODEL_ALLOWED_ROUTE_MODES: dict[str, tuple[str, ...]] = {
    ROLE_DIRECTOR: (ROUTE_MODE_RSI_ONLY, ROUTE_MODE_PERSONAL_ONLY),
    ROLE_SUBAGENT: (ROUTE_MODE_RSI_ONLY, ROUTE_MODE_PERSONAL_ONLY),
    ROLE_VISUAL_JUDGE: (ROUTE_MODE_RSI_ONLY, ROUTE_MODE_PERSONAL_ONLY),
    ROLE_ALT_WORKER: (),
}

# Authoritative Role x Canonical Model -> Allowed Route Modes (exact UI & backend truth table)
ROLE_COMPAT_MATRIX: dict[str, dict[str, tuple[str, ...]]] = {
    ROLE_DIRECTOR: {
        "gpt-6.3-astra": (ROUTE_MODE_SUBSCRIPTION_ONLY,),
        "gpt-6.2-astra": (
            ROUTE_MODE_SUBSCRIPTION_ONLY,
            ROUTE_MODE_PERSONAL_THEN_SUBSCRIPTION,
            ROUTE_MODE_PERSONAL_ONLY,
        ),
        "gpt-6.2-sol": (
            ROUTE_MODE_PERSONAL_THEN_RSI,
            ROUTE_MODE_PERSONAL_THEN_SUBSCRIPTION,
            ROUTE_MODE_RSI_ONLY,
            ROUTE_MODE_PERSONAL_ONLY,
            ROUTE_MODE_SUBSCRIPTION_ONLY,
        ),
        "deepseek-v4.1-flash-1017": (
            ROUTE_MODE_PERSONAL_THEN_RSI,
            ROUTE_MODE_RSI_ONLY,
            ROUTE_MODE_PERSONAL_ONLY,
        ),
    },
    ROLE_SUBAGENT: {
        "gpt-6.2-sol": (
            ROUTE_MODE_PERSONAL_THEN_RSI,
            ROUTE_MODE_PERSONAL_THEN_SUBSCRIPTION,
            ROUTE_MODE_RSI_ONLY,
            ROUTE_MODE_PERSONAL_ONLY,
            ROUTE_MODE_SUBSCRIPTION_ONLY,
        ),
        "gpt-6.2-astra": (
            ROUTE_MODE_PERSONAL_THEN_SUBSCRIPTION,
            ROUTE_MODE_SUBSCRIPTION_ONLY,
            ROUTE_MODE_PERSONAL_ONLY,
        ),
        "deepseek-v4.1-flash-1017": (
            ROUTE_MODE_PERSONAL_THEN_RSI,
            ROUTE_MODE_RSI_ONLY,
            ROUTE_MODE_PERSONAL_ONLY,
        ),
    },
    ROLE_VISUAL_JUDGE: {
        "gpt-6.2-sol": (
            ROUTE_MODE_PERSONAL_THEN_RSI,
            ROUTE_MODE_RSI_ONLY,
            ROUTE_MODE_PERSONAL_ONLY,
        ),
        "deepseek-v4.1-flash-1017": (
            ROUTE_MODE_PERSONAL_THEN_RSI,
            ROUTE_MODE_RSI_ONLY,
            ROUTE_MODE_PERSONAL_ONLY,
        ),
        "claude-sonnet-5-5": (ROUTE_MODE_PERSONAL_ONLY,),
    },
    ROLE_ALT_WORKER: {
        "claude-opus-5-5": (ROUTE_MODE_PERSONAL_ONLY,),
        "claude-fable-5-2": (ROUTE_MODE_PERSONAL_ONLY,),
    },
}

AGY_FORBIDDEN_PATTERN = r"(?:antigravity|\bagy\b|agy[-_/]|[-_/]agy)"
_AGY_FORBIDDEN_RE = re.compile(AGY_FORBIDDEN_PATTERN, re.IGNORECASE)
_EXPLICIT_QUOTA_EXHAUSTED_RE = re.compile(
    r"(?:insufficient_quota|insufficient_credits|budget\s+has\s+been\s+exceeded|"
    r"exceeded\s+your\s+current\s+quota|credit\s+balance\s+is\s+too\s+low|"
    r"quota_exceeded|out\s+of\s+credits)",
    re.IGNORECASE,
)

_POOL_ROUTING_TOP_KEYS = frozenset({
    "personal_reserve_credits",
    "personal_hysteresis_credits",
    "quota_cache_ttl_sec",
    "monthly_daily_pacing_enabled",
    "monthly_daily_pacing_multiplier",
    "monthly_sprint_days",
    "roles",
})
_POOL_ROUTING_ROLE_KEYS = frozenset({
    "model",
    "route_mode",
    "reserve_credits",
})


def reject_agy_identifier(value: str | None, ctx: str = "routing") -> None:
    """Fail-closed guard: AGY / Antigravity must NEVER enter Gen 2 live routing."""
    if not value:
        return
    text = str(value).strip()
    if text and _AGY_FORBIDDEN_RE.search(text):
        raise ValueError(f"agy_forbidden_in_gen2: {ctx} must never use AGY/Antigravity ({text!r})")


def canonical_model_id(model: str | None) -> str:
    """Map router-prefixed aliases (e.g. phanrouter-PR-O-6.2-sol) to canonical model ID."""
    raw = str(model or "").strip()
    if not raw:
        return ""
    reject_agy_identifier(raw, "model")
    return _MODEL_ALIASES.get(raw.lower(), raw)


def upstream_model_for_pool(model: str, pool: str) -> str:
    """Resolve exact upstream model ID for (canonical or aliased model, pool)."""
    reject_agy_identifier(model, "model")
    reject_agy_identifier(pool, "pool")
    canon = canonical_model_id(model)
    mapping = POOL_MODEL_MAP.get(canon)
    if mapping is not None:
        if pool not in mapping:
            raise ValueError(f"model {canon!r} is not supported on pool {pool!r}")
        return mapping[pool]
    # Unlisted custom models are only allowed on single-pool passthrough routes.
    return str(model).strip()


def route_mode_pools(route_mode: str) -> tuple[str, ...]:
    """Return ordered pool chain for a route_mode."""
    mode = str(route_mode or "").strip()
    reject_agy_identifier(mode, "route_mode")
    if mode == ROUTE_MODE_PERSONAL_THEN_RSI:
        return (POOL_PERSONAL, POOL_RSI_API)
    if mode == ROUTE_MODE_PERSONAL_THEN_SUBSCRIPTION:
        return (POOL_PERSONAL, POOL_SUBSCRIPTION)
    if mode == ROUTE_MODE_PERSONAL_ONLY:
        return (POOL_PERSONAL,)
    if mode == ROUTE_MODE_RSI_ONLY:
        return (POOL_RSI_API,)
    if mode == ROUTE_MODE_SUBSCRIPTION_ONLY:
        return (POOL_SUBSCRIPTION,)
    raise ValueError(f"unsupported route_mode: {mode!r} (allowed: {', '.join(ROUTE_MODES)})")


def allowed_route_modes(role: str, model: str) -> tuple[str, ...]:
    """Return legal route modes for (role, model) per the compatibility truth table."""
    role_key = str(role or "").strip()
    if role_key not in ROLE_COMPAT_MATRIX:
        raise ValueError(f"unsupported routing role: {role_key!r}")
    canon = canonical_model_id(model)
    if not canon:
        return ()
    table = ROLE_COMPAT_MATRIX[role_key]
    if canon in table:
        return table[canon]
    if canon in POOL_MODEL_MAP:
        return ()
    # Custom non-matrix models (e.g. local/private gateway models) are permitted only on existing single-pool routes, excluding alt_worker.
    return CUSTOM_MODEL_ALLOWED_ROUTE_MODES[role_key]


def default_route_mode_for(role: str, model: str) -> str:
    """Return recommended default route_mode for (role, model)."""
    modes = allowed_route_modes(role, model)
    if not modes:
        raise ValueError(f"model {model!r} is not allowed for role {role!r}")
    if role == ROLE_SUBAGENT and ROUTE_MODE_PERSONAL_THEN_RSI in modes:
        return ROUTE_MODE_PERSONAL_THEN_RSI
    if role == ROLE_VISUAL_JUDGE and ROUTE_MODE_PERSONAL_THEN_RSI in modes:
        return ROUTE_MODE_PERSONAL_THEN_RSI
    return modes[0]


def resolve_route_legs(role: str, model: str, route_mode: str) -> list[dict[str, str]]:
    """Validate (role, model, route_mode) and return ordered declarative pool legs."""
    role_key = str(role or "").strip()
    if role_key not in ROLE_COMPAT_MATRIX:
        raise ValueError(f"unsupported routing role: {role_key!r}")
    raw_model = str(model or "").strip()
    if not raw_model:
        raise ValueError(f"{role_key}.model must be a non-empty string")
    reject_agy_identifier(raw_model, f"{role_key}.model")
    mode = str(route_mode or "").strip()
    reject_agy_identifier(mode, f"{role_key}.route_mode")
    if mode not in ROUTE_MODES:
        raise ValueError(f"{role_key}.route_mode must be one of {ROUTE_MODES}, got {mode!r}")

    canon = canonical_model_id(raw_model)
    allowed = allowed_route_modes(role_key, raw_model)
    if mode not in allowed:
        raise ValueError(
            f"incompatible_pool_route: role={role_key!r} model={canon!r} does not support route_mode={mode!r} "
            f"(allowed: {', '.join(allowed) or 'none'})"
        )

    legs: list[dict[str, str]] = []
    for pool in route_mode_pools(mode):
        up_model = upstream_model_for_pool(raw_model, pool)
        legs.append({
            "pool": pool,
            "upstream_model": up_model,
            "service_label": POOL_SERVICE_LABELS[pool],
        })
    return legs


def parse_pool_routing_block(
    raw: Any,
    *,
    is_research_offline: bool = False,
) -> dict[str, Any]:
    """Strictly parse and validate an optional declarative `pool_routing` profile block."""
    if not isinstance(raw, dict):
        raise ValueError("pool_routing must be a JSON object")
    unknown = sorted(set(raw.keys()) - _POOL_ROUTING_TOP_KEYS)
    if unknown:
        raise ValueError(f"pool_routing contains unknown field(s): {', '.join(unknown)}")

    reserve_explicit = ("personal_reserve_credits" in raw and raw.get("personal_reserve_credits") is not None)
    reserve_raw = raw.get("personal_reserve_credits", DEFAULT_PERSONAL_RESERVE_CREDITS)
    if reserve_raw is None:
        reserve_raw = DEFAULT_PERSONAL_RESERVE_CREDITS
    if type(reserve_raw) is not int or reserve_raw < 0 or reserve_raw > MAX_PERSONAL_RESERVE_CREDITS:
        raise ValueError(
            f"pool_routing.personal_reserve_credits must be an integer in [0, {MAX_PERSONAL_RESERVE_CREDITS}]"
        )

    hyst_raw = raw.get("personal_hysteresis_credits", DEFAULT_PERSONAL_HYSTERESIS_CREDITS)
    if type(hyst_raw) is not int or hyst_raw < 0 or hyst_raw > 10000:
        raise ValueError("pool_routing.personal_hysteresis_credits must be an integer in [0, 10000]")

    ttl_raw = raw.get("quota_cache_ttl_sec", DEFAULT_QUOTA_CACHE_TTL_SEC)
    if type(ttl_raw) not in (int, float) or not math.isfinite(ttl_raw) or not (1.0 <= float(ttl_raw) <= 600.0):
        raise ValueError("pool_routing.quota_cache_ttl_sec must be a finite number in [1, 600]")

    pacing_en_raw = raw.get("monthly_daily_pacing_enabled", DEFAULT_MONTHLY_DAILY_PACING_ENABLED)
    if type(pacing_en_raw) is not bool:
        raise ValueError("pool_routing.monthly_daily_pacing_enabled must be a boolean")

    pacing_mul_raw = raw.get("monthly_daily_pacing_multiplier", DEFAULT_MONTHLY_DAILY_PACING_MULTIPLIER)
    if (
        type(pacing_mul_raw) not in (int, float)
        or isinstance(pacing_mul_raw, bool)
        or not math.isfinite(float(pacing_mul_raw))
        or not (0.5 <= float(pacing_mul_raw) <= 10.0)
    ):
        raise ValueError("pool_routing.monthly_daily_pacing_multiplier must be a finite number in [0.5, 10.0]")

    sprint_days_raw = raw.get("monthly_sprint_days", DEFAULT_MONTHLY_SPRINT_DAYS)
    if type(sprint_days_raw) is not int or not (0 <= sprint_days_raw <= 31):
        raise ValueError("pool_routing.monthly_sprint_days must be an integer in [0, 31]")

    raw_roles = raw.get("roles")
    if raw_roles is None:
        raw_roles = {}
    if not isinstance(raw_roles, dict):
        raise ValueError("pool_routing.roles must be a JSON object")
    unknown_roles = sorted(set(raw_roles.keys()) - set(VALID_ROLES))
    if unknown_roles:
        raise ValueError(f"pool_routing.roles contains unknown role(s): {', '.join(unknown_roles)}")

    normalized_roles: dict[str, dict[str, Any]] = {}
    for role_name, spec in raw_roles.items():
        if spec is None:
            continue
        if not isinstance(spec, dict):
            raise ValueError(f"pool_routing.roles.{role_name} must be a JSON object")
        bad = sorted(set(spec.keys()) - _POOL_ROUTING_ROLE_KEYS)
        if bad:
            raise ValueError(f"pool_routing.roles.{role_name} contains unknown field(s): {', '.join(bad)}")
        model = str(spec.get("model") or "").strip()
        route_mode = str(spec.get("route_mode") or "").strip()
        if not model or not route_mode:
            raise ValueError(f"pool_routing.roles.{role_name} requires non-empty model and route_mode")
        if is_research_offline and role_name == ROLE_ALT_WORKER:
            raise ValueError("rsi_research_forbids_alt_worker: alt_worker must not appear in rsi-research pool_routing")
        role_reserve = spec.get("reserve_credits")
        if role_reserve is not None and (
            type(role_reserve) is not int or role_reserve < 0 or role_reserve > MAX_PERSONAL_RESERVE_CREDITS
        ):
            raise ValueError(
                f"pool_routing.roles.{role_name}.reserve_credits must be an integer in [0, {MAX_PERSONAL_RESERVE_CREDITS}]"
            )
        legs = resolve_route_legs(role_name, model, route_mode)
        normalized_roles[role_name] = {
            "model": canonical_model_id(model),
            "route_mode": route_mode,
            "reserve_credits": reserve_raw if role_reserve is None else role_reserve,
            "reserve_credits_explicit": (role_reserve is not None) or reserve_explicit,
            "legs": legs,
        }

    return {
        "personal_reserve_credits": int(reserve_raw),
        "personal_reserve_credits_explicit": bool(reserve_explicit),
        "personal_hysteresis_credits": int(hyst_raw),
        "quota_cache_ttl_sec": float(ttl_raw),
        "monthly_daily_pacing_enabled": bool(pacing_en_raw),
        "monthly_daily_pacing_multiplier": float(pacing_mul_raw),
        "monthly_sprint_days": int(sprint_days_raw),
        "roles": normalized_roles,
    }


def is_failover_trigger(
    status: int | None,
    summary: str | None = None,
    *,
    is_connection_error: bool = False,
) -> str | None:
    """Return sanitized pre-output failover trigger reason, or None if error must NOT failover."""
    if is_connection_error:
        return "upstream_connection_error"
    if status is None:
        return None
    code = int(status)
    if code == 402:
        return "http_402"
    if code == 401:
        return "http_401"
    if code == 429:
        return "http_429"
    if code in (502, 503, 504):
        return f"http_{code}"
    if code in (400, 403) and summary and _EXPLICIT_QUOTA_EXHAUSTED_RE.search(summary):
        return f"quota_exhausted_http_{code}"
    return None


def compute_failure_cooldown_sec(
    *,
    status: int | None = None,
    summary: str | None = None,
    is_connection_error: bool = False,
    resets_at_epoch: float | None = None,
    now: float | None = None,
) -> tuple[float, str] | None:
    """Return (cooldown_seconds, reason) for tiered pool cooldown, or None if not a failover trigger."""
    reason = is_failover_trigger(status, summary, is_connection_error=is_connection_error)
    if reason is None:
        return None
    now_ts = time.time() if now is None else float(now)
    if reason == "http_402" or reason.startswith("quota_exhausted_http_"):
        if resets_at_epoch is not None and math.isfinite(resets_at_epoch) and resets_at_epoch > now_ts:
            sec = min(COOLDOWN_QUOTA_MAX_SEC, max(COOLDOWN_QUOTA_MIN_SEC, float(resets_at_epoch) - now_ts))
        else:
            sec = COOLDOWN_QUOTA_MAX_SEC
        return (sec, reason)
    if reason == "http_401":
        return (COOLDOWN_AUTH_SEC, reason)
    return (COOLDOWN_TRANSIENT_SEC, reason)


def sanitize_cross_pool_responses_body(
    body: bytes,
    *,
    target_model: str | None = None,
    strip_encrypted_reasoning: bool = False,
) -> bytes:
    """Rewrite model ID and optionally drop foreign reasoning.encrypted_content items on /v1/responses."""
    doc = json.loads(body.decode("utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("request body must be a JSON object")
    changed = False
    if target_model and doc.get("model") != target_model:
        doc["model"] = target_model
        changed = True
    if strip_encrypted_reasoning and isinstance(doc.get("input"), list):
        filtered = []
        removed = False
        for item in doc["input"]:
            if isinstance(item, dict) and item.get("type") == "reasoning" and "encrypted_content" in item:
                removed = True
                continue
            filtered.append(item)
        if removed:
            doc["input"] = filtered
            changed = True
    if not changed:
        return body
    return json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _parse_iso_epoch(raw: Any) -> float | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _finite_numeric(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _parse_phanthy_quota_payload(doc: Any, *, fetched_at: float) -> dict[str, Any]:
    if not isinstance(doc, dict):
        raise ValueError("invalid quota response payload")
    total_remaining = 0
    total_credits = 0
    used_credits = 0
    pools_detail: dict[str, dict[str, Any]] = {}
    pools_simple: dict[str, int] = {}
    resets_at: str | None = None
    resets_epochs: list[float] = []
    window_kinds: list[str] = []

    raw_top_wk = doc.get("window_kind")
    top_window_kind = str(raw_top_wk).strip().lower() if isinstance(raw_top_wk, str) and raw_top_wk.strip() else None

    valid_bucket_count = 0
    env_quotas = doc.get("environment_quotas")
    if isinstance(env_quotas, dict) and env_quotas:
        for name, info in env_quotas.items():
            if not isinstance(info, dict):
                continue
            wk_raw = info.get("window_kind")
            wk = str(wk_raw).strip().lower() if isinstance(wk_raw, str) and wk_raw.strip() else None
            if wk:
                window_kinds.append(wk)
            r_str = info.get("resets_at") if isinstance(info.get("resets_at"), str) else None
            r_ep = _parse_iso_epoch(r_str)
            if r_str and resets_at is None:
                resets_at = r_str
            if r_ep is not None:
                resets_epochs.append(r_ep)
            rem_num = _finite_numeric(info.get("remaining_credits"))
            if rem_num is None:
                continue
            valid_bucket_count += 1
            rem = max(0, int(rem_num))
            tot_num = _finite_numeric(info.get("total_credits"))
            tot = max(0, int(tot_num)) if tot_num is not None else rem
            used_num = _finite_numeric(info.get("used_credits"))
            used = max(0, int(used_num)) if used_num is not None else max(0, tot - rem)
            pools_simple[str(name)] = rem
            pools_detail[str(name)] = {
                "remaining_credits": rem,
                "total_credits": tot,
                "used_credits": used,
                "resets_at": r_str,
                "window_kind": wk,
            }
            total_remaining += rem
            total_credits += tot
            used_credits += used

    has_valid_credits = valid_bucket_count > 0
    if not has_valid_credits:
        r_str = doc.get("resets_at") if isinstance(doc.get("resets_at"), str) else None
        if r_str and resets_at is None:
            resets_at = r_str
        ep = _parse_iso_epoch(r_str)
        if ep is not None:
            resets_epochs.append(ep)

        top_tot_rem = _finite_numeric(doc.get("total_remaining_credits"))
        top_balance = top_tot_rem if top_tot_rem is not None else _finite_numeric(doc.get("remaining_credits"))
        if top_balance is not None:
            has_valid_credits = True
            total_remaining = max(0, int(top_balance))
            raw_tot = doc.get("total_credits") if doc.get("total_credits") is not None else doc.get("total_limit_credits")
            tot_num = _finite_numeric(raw_tot)
            total_credits = max(total_remaining, int(tot_num)) if tot_num is not None else total_remaining
            used_credits = max(0, total_credits - total_remaining)
            if top_tot_rem is not None and isinstance(doc.get("pools"), dict):
                for k, v in doc["pools"].items():
                    v_num = _finite_numeric(v)
                    if v_num is not None:
                        pools_simple[str(k)] = int(v_num)

    wk_candidates = [w for w in (top_window_kind, *window_kinds) if w]
    if "monthly" in wk_candidates:
        resolved_window_kind: str | None = "monthly"
    elif wk_candidates:
        resolved_window_kind = wk_candidates[0]
    else:
        resolved_window_kind = None

    if not has_valid_credits:
        return {
            "available": None,
            "quota_state": "unknown",
            "window_kind": resolved_window_kind,
            "total_remaining_credits": None,
            "total_credits": None,
            "used_credits": None,
            "utilization_pct": None,
            "pools": {},
            "buckets": {},
            "resets_at": resets_at,
            "resets_at_epoch": min(resets_epochs) if resets_epochs else None,
            "fetched_at": round(fetched_at, 3),
            "error": "quota_missing_credit_fields",
        }

    util_pct = round(min(100.0, max(0.0, (used_credits / total_credits) * 100.0)), 1) if total_credits > 0 else 0.0
    return {
        "available": True,
        "quota_state": "ok",
        "window_kind": resolved_window_kind,
        "total_remaining_credits": total_remaining,
        "total_credits": total_credits,
        "used_credits": used_credits,
        "utilization_pct": util_pct,
        "pools": pools_simple,
        "buckets": pools_detail,
        "resets_at": resets_at,
        "resets_at_epoch": min(resets_epochs) if resets_epochs else None,
        "fetched_at": round(fetched_at, 3),
        "error": None,
    }


def fetch_phanthy_quota_raw(
    quota_url: str,
    key: str,
    *,
    timeout: float = 2.0,
) -> dict[str, Any]:
    """Direct local HTTP GET to Phanthy /v1/quota bypassing HTTP_PROXY/HTTPS_PROXY."""
    parsed = urlsplit(quota_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("invalid quota_probe_url")
    factory = http_client.HTTPSConnection if parsed.scheme == "https" else http_client.HTTPConnection
    conn = factory(parsed.hostname, parsed.port, timeout=timeout)
    path_q = (parsed.path or "/") + ("?" + parsed.query if parsed.query else "")
    try:
        conn.request(
            "GET",
            path_q,
            headers={"Authorization": f"Bearer {key}", "Connection": "close"},
        )
        with conn.getresponse() as resp:
            if resp.status != 200:
                err = OSError(f"quota probe returned HTTP {resp.status}")
                err.status = int(resp.status)  # type: ignore[attr-defined]
                raise err
            raw = resp.read(65536)
    finally:
        conn.close()
    return json.loads(raw.decode("utf-8", errors="replace"))


def default_reserve_for_window(window_kind: str | None) -> int:
    """Return default hard reserve floor: 150,000 for monthly pools, 8,000 for daily/unknown pools."""
    return (
        DEFAULT_PERSONAL_MONTHLY_RESERVE_CREDITS
        if str(window_kind or "").strip().lower() == "monthly"
        else DEFAULT_PERSONAL_RESERVE_CREDITS
    )


def _read_pacing_anchor(path: Path) -> dict[str, Any] | None:
    try:
        if not path.is_file():
            return None
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def _write_pacing_anchor(path: Path, anchor: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_object(path, anchor)
        os.chmod(path, 0o600)
    except OSError:
        return


def evaluate_monthly_daily_pacing(
    snap: dict[str, Any],
    *,
    now: float,
    state_path: Path | str | None = None,
    mem_anchor_holder: dict[str, Any] | None = None,
    enabled: bool = DEFAULT_MONTHLY_DAILY_PACING_ENABLED,
    multiplier: float = DEFAULT_MONTHLY_DAILY_PACING_MULTIPLIER,
    sprint_days: int = DEFAULT_MONTHLY_SPRINT_DAYS,
) -> dict[str, Any] | None:
    """Compute monthly non-sprint daily pacing soft cap (CST day + resets_at anchor, 0 extra HTTP)."""
    if not isinstance(snap, dict) or snap.get("available") is not True:
        return None
    if str(snap.get("window_kind") or "").strip().lower() != "monthly":
        return None
    rem_raw = snap.get("total_remaining_credits")
    used_raw = snap.get("used_credits") if snap.get("used_credits") is not None else snap.get("total_used_credits")
    if rem_raw is None or used_raw is None:
        return None
    rem_total = max(0, int(rem_raw))
    used_total = max(0, int(used_raw))
    resets_at = str(snap.get("resets_at") or "").strip()
    resets_ep = snap.get("resets_at_epoch")
    if resets_ep is None and resets_at:
        resets_ep = _parse_iso_epoch(resets_at)
    date_cst = datetime.fromtimestamp(float(now), _CST_TZ).strftime("%Y-%m-%d")

    disk_path = Path(state_path).expanduser() if state_path is not None else None
    anchor: dict[str, Any] | None = None
    if disk_path is not None:
        anchor = _read_pacing_anchor(disk_path)
    elif mem_anchor_holder is not None:
        raw_mem = mem_anchor_holder.get("anchor")
        anchor = raw_mem if isinstance(raw_mem, dict) else None

    if (
        not isinstance(anchor, dict)
        or str(anchor.get("date_cst") or "") != date_cst
        or str(anchor.get("resets_at") or "") != resets_at
        or anchor.get("day_start_used") is None
        or anchor.get("day_start_remaining") is None
    ):
        anchor = {
            "date_cst": date_cst,
            "resets_at": resets_at,
            "day_start_used": used_total,
            "day_start_remaining": rem_total,
            "locked_at": round(float(now), 3),
        }
        if disk_path is not None:
            _write_pacing_anchor(disk_path, anchor)
        elif mem_anchor_holder is not None:
            mem_anchor_holder["anchor"] = dict(anchor)

    day_start_used = max(0, int(anchor["day_start_used"]))
    day_start_rem = max(0, int(anchor["day_start_remaining"]))
    today_spent = max(0, used_total - day_start_used)

    days_left: int | None = None
    if isinstance(resets_ep, (int, float)):
        days_left = max(1, math.ceil((float(resets_ep) - float(now)) / 86400.0))

    in_sprint = bool(days_left is not None and days_left <= int(sprint_days))
    daily_soft_cap: int | None = None
    soft_capped = False
    if days_left is not None and not in_sprint:
        daily_soft_cap = int((day_start_rem / days_left) * float(multiplier))
        soft_capped = bool(enabled and today_spent >= daily_soft_cap)

    return {
        "enabled": bool(enabled),
        "in_sprint": in_sprint,
        "sprint_days": int(sprint_days),
        "multiplier": float(multiplier),
        "date_cst": date_cst,
        "resets_at": resets_at or None,
        "days_left": days_left,
        "day_start_used": day_start_used,
        "day_start_remaining": day_start_rem,
        "today_spent": today_spent,
        "daily_soft_cap": daily_soft_cap,
        "soft_capped": soft_capped,
    }


class PhanthyQuotaCache:
    """Thread-safe 60s singleflight cache + hysteresis + tiered cooldown tracker for Pool A (8789)."""

    def __init__(
        self,
        *,
        quota_url: str = DEFAULT_PERSONAL_QUOTA_URL,
        key: str | None = None,
        key_loader: Callable[[], str] | None = None,
        probe_fn: Callable[[], dict[str, Any]] | None = None,
        ttl_sec: float = DEFAULT_QUOTA_CACHE_TTL_SEC,
        timeout_sec: float = 2.0,
        clock: Callable[[], float] = time.time,
        pacing_state_path: Path | str | None = None,
        monthly_daily_pacing_enabled: bool = DEFAULT_MONTHLY_DAILY_PACING_ENABLED,
        monthly_daily_pacing_multiplier: float = DEFAULT_MONTHLY_DAILY_PACING_MULTIPLIER,
        monthly_sprint_days: int = DEFAULT_MONTHLY_SPRINT_DAYS,
    ) -> None:
        self.quota_url = quota_url
        self._key = key
        self._key_loader = key_loader
        self._probe_fn = probe_fn
        self.ttl_sec = max(1.0, float(ttl_sec))
        self.timeout_sec = max(0.2, float(timeout_sec))
        self.clock = clock
        self.monthly_daily_pacing_enabled = bool(monthly_daily_pacing_enabled)
        self.monthly_daily_pacing_multiplier = float(monthly_daily_pacing_multiplier)
        self.monthly_sprint_days = int(monthly_sprint_days)
        if pacing_state_path is not None:
            self._pacing_state_path: Path | None = Path(pacing_state_path).expanduser()
        elif probe_fn is None:
            self._pacing_state_path = Path(DEFAULT_PHANTHY_PACING_STATE_FILE).expanduser()
        else:
            self._pacing_state_path = None
        self._mem_pacing_holder: dict[str, Any] = {}

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._in_flight = False
        self._cached: dict[str, Any] | None = None
        self._cached_at: float = 0.0

        # Cooldown & per-route hysteresis state
        self._cooldown_until: float = 0.0
        self._cooldown_reason: str | None = None
        self._below_reserve_routes: set[str] = set()

    def _do_probe(self) -> dict[str, Any]:
        now_ts = self.clock()
        if callable(self._probe_fn):
            raw = self._probe_fn()
            return _parse_phanthy_quota_payload(raw, fetched_at=now_ts)
        key = self._key
        if not key and callable(self._key_loader):
            key = self._key_loader()
        if not key:
            raise ValueError("missing_phanthy_api_key")
        raw = fetch_phanthy_quota_raw(self.quota_url, key, timeout=self.timeout_sec)
        return _parse_phanthy_quota_payload(raw, fetched_at=now_ts)

    def get_quota(self, *, force_refresh: bool = False) -> dict[str, Any]:
        """Return cached or freshly probed Phanthy quota snapshot with singleflight deduplication."""
        with self._cond:
            now_ts = self.clock()
            if (
                not force_refresh
                and self._cached is not None
                and (now_ts - self._cached_at) < self.ttl_sec
            ):
                return dict(self._cached)

            if self._in_flight:
                while self._in_flight:
                    self._cond.wait(timeout=max(0.5, self.timeout_sec + 1.0))
                if self._cached is not None:
                    return dict(self._cached)
            self._in_flight = True

        try:
            snap = self._do_probe()
        except Exception as exc:
            err_status = getattr(exc, "status", None)
            err_code = f"http_{err_status}" if isinstance(err_status, int) else type(exc).__name__
            snap = {
                "available": False,
                "quota_state": "error",
                "window_kind": None,
                "total_remaining_credits": None,
                "total_credits": None,
                "used_credits": None,
                "utilization_pct": None,
                "pools": {},
                "buckets": {},
                "resets_at": None,
                "resets_at_epoch": None,
                "fetched_at": round(self.clock(), 3),
                "error": err_code,
            }
        finally:
            with self._cond:
                self._cached = dict(snap)
                self._cached_at = self.clock()
                self._in_flight = False
                self._cond.notify_all()
        return dict(snap)

    def cooldown_status(self) -> tuple[bool, str | None, float]:
        with self._lock:
            now_ts = self.clock()
            if now_ts < self._cooldown_until:
                return True, self._cooldown_reason, max(0.0, self._cooldown_until - now_ts)
            if self._cooldown_until:
                self._cooldown_until = 0.0
                self._cooldown_reason = None
            return False, None, 0.0

    def record_failure(
        self,
        *,
        status: int | None = None,
        summary: str | None = None,
        is_connection_error: bool = False,
    ) -> tuple[float, str] | None:
        with self._lock:
            resets_ep = (self._cached or {}).get("resets_at_epoch")
            now_ts = self.clock()
            res = compute_failure_cooldown_sec(
                status=status,
                summary=summary,
                is_connection_error=is_connection_error,
                resets_at_epoch=resets_ep,
                now=now_ts,
            )
            if res is None:
                return None
            cooldown_sec, reason = res
            self._cooldown_until = max(self._cooldown_until, now_ts + cooldown_sec)
            self._cooldown_reason = f"personal_{reason}"
            return cooldown_sec, self._cooldown_reason

    def clear_cooldown(self) -> None:
        with self._lock:
            self._cooldown_until = 0.0
            self._cooldown_reason = None

    def should_use_personal(
        self,
        *,
        reserve_credits: int | None = None,
        reserve_explicit: bool = True,
        hysteresis_credits: int = DEFAULT_PERSONAL_HYSTERESIS_CREDITS,
        route_key: str = "default",
        has_backup: bool = False,
    ) -> tuple[bool, str | None, dict[str, Any] | None]:
        """Decide whether Pool A (8789) is eligible now (cooldown, 60s cache, reserve + hysteresis, monthly pacing)."""
        in_cd, cd_reason, _ = self.cooldown_status()
        if in_cd:
            with self._lock:
                snap_copy = dict(self._cached) if self._cached else None
            return False, cd_reason or "personal_cooldown", snap_copy

        snap = self.get_quota()
        if snap.get("available") is not True or snap.get("total_remaining_credits") is None:
            return False, f"personal_quota_unavailable:{snap.get('error') or 'unknown'}", snap

        rem = int(snap["total_remaining_credits"])
        if reserve_credits is None or not reserve_explicit:
            reserve = default_reserve_for_window(snap.get("window_kind"))
        else:
            reserve = max(0, int(reserve_credits))
        hyst = max(0, int(hysteresis_credits))

        with self._lock:
            was_below = route_key in self._below_reserve_routes
            if was_below:
                if rem > reserve + hyst:
                    self._below_reserve_routes.discard(route_key)
                else:
                    return False, "quota_hysteresis_hold", snap
            elif rem <= reserve:
                self._below_reserve_routes.add(route_key)
                return False, "quota_below_reserve", snap

            if has_backup and str(snap.get("window_kind") or "").lower() == "monthly":
                pacing = evaluate_monthly_daily_pacing(
                    snap,
                    now=self.clock(),
                    state_path=self._pacing_state_path,
                    mem_anchor_holder=self._mem_pacing_holder,
                    enabled=self.monthly_daily_pacing_enabled,
                    multiplier=self.monthly_daily_pacing_multiplier,
                    sprint_days=self.monthly_sprint_days,
                )
                if pacing is not None:
                    snap = {**snap, "daily_pacing": pacing}
                    if pacing.get("soft_capped"):
                        return False, "monthly_daily_pacing_cap", snap
            return True, None, snap


@dataclass(frozen=True)
class PoolLegSpec:
    """Pure declarative leg specification before transport instantiation."""
    pool: str
    upstream_model: str
    service_label: str
