"""Three-pool quota routing, model relay/subagent/alt-worker assembly, skills staging, and Pi wiring."""

from contextlib import suppress
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import sys
from threading import Lock
import time
from types import SimpleNamespace

from integrations.gen2_ops._host import identifier, read_object, write_object
from integrations.gen2_ops.control_plane import auth_preflight, gpu16_only, private_file
from integrations.gen2_ops.research_tools import WebSearch
from integrations.gen2_ops.subscription_auth import TOKEN_STORE, Subscription, TokenStore
from integrations.gen2_thin.boundary import DISK4, local_private, private_directory
from integrations.gen2_thin.executor import (
    DEFAULT_GOAL_TEXT,
    DEFAULT_RUNTIME_EXTENSIONS,
    ENDPOINT,
    PI_EXTENSIONS_DIR,
    SUBAGENT_EXTENSION,
    Pi,
    is_vision_capable_model,
)
from integrations.gen2_thin.model_budget import Pricing, decimal, default_accepted_upstream_models
from integrations.gen2_thin.model_relay import (
    GatewayAuthFallback,
    GatewayTransport,
    ModelGatewayRoute,
    ModelRelay,
    PoolLeg,
    RequestBudget,
    read_single_line_key_file,
    serve,
)
from integrations.gen2_thin.profile import (
    ALLOWED_ALT_WORKER_MODELS,
    DEFAULT_ALT_WORKER_KEY_FILE,
    DEFAULT_ALT_WORKER_MAX_CALLS,
    DEFAULT_ALT_WORKER_MAX_CONCURRENT,
    DEFAULT_ALT_WORKER_MIN_CREDITS,
    DEFAULT_ALT_WORKER_MODEL,
    DEFAULT_ALT_WORKER_ORIGIN,
    DEFAULT_ALT_WORKER_QUOTA_URL,
    validate_alt_worker_key_file_path,
)
from integrations.gen2_thin.quota_routing import (
    DEFAULT_PERSONAL_HYSTERESIS_CREDITS,
    DEFAULT_PERSONAL_KEY_FILE,
    DEFAULT_PERSONAL_ORIGIN,
    DEFAULT_PERSONAL_QUOTA_URL,
    DEFAULT_PERSONAL_RESERVE_CREDITS,
    DEFAULT_QUOTA_CACHE_TTL_SEC,
    POOL_PERSONAL,
    POOL_RSI_API,
    POOL_SERVICE_LABELS,
    POOL_SUBSCRIPTION,
    ROLE_ALT_WORKER,
    ROLE_DIRECTOR,
    ROLE_SUBAGENT,
    ROUTE_MODE_PERSONAL_ONLY,
    PhanthyQuotaCache,
    canonical_model_id,
    parse_pool_routing_block,
    resolve_route_legs,
)
from integrations.gen2_thin.telemetry_export import default_telemetry_dir


KAGGLE_DEFAULT_ALT_WORKER_MODEL = "claude-opus-5-5"
assert KAGGLE_DEFAULT_ALT_WORKER_MODEL in ALLOWED_ALT_WORKER_MODELS
DEFAULT_KAGGLE_SUBAGENT_GATEWAY_ENV = Path("~/.config/rsi-secrets/rsi-lab-kaggle-provider.env")


class BoundedWebSearch:
    """Thread-safe call-limited wrapper over Host WebSearch (L1 research)."""

    def __init__(self, env_path, *, max_calls_per_run=None, fetch=None):
        self._inner = WebSearch(env_path, fetch=fetch)
        self.max_calls_per_run = int(max_calls_per_run) if max_calls_per_run is not None else None
        self._lock = Lock()
        self.calls = 0

    def search(self, provider, query, limit=5):
        with self._lock:
            if self.max_calls_per_run is not None and self.calls >= self.max_calls_per_run:
                return {
                    "ok": False,
                    "provider": provider,
                    "status": "search_quota_exhausted",
                    "error_code": "search_quota_exhausted",
                    "http_status": 429,
                    "message": f"L1 search call budget exhausted ({self.max_calls_per_run} calls/run)",
                    "results": [],
                }
            self.calls += 1
        return self._inner.search(provider, query, limit=limit)


def _validate_alt_worker_max_calls(val) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1 or val > 30:
        raise ValueError(f"alt_worker.max_calls_per_run must be an integer between 1 and 30, got {val!r}")
    return val


def _validate_alt_worker_model_disjoint(alt_worker_route, *, primary_model=None, subagent_model=None) -> None:
    """Prevent normal primary/subagent routing from colliding with director_only alt_worker model_gateways."""
    if alt_worker_route is None:
        return
    alt_model = str(alt_worker_route.get("model") or "").strip()
    if not alt_model:
        return
    if subagent_model and str(subagent_model).strip() == alt_model:
        raise ValueError(
            f"alt_worker_subagent_model_conflict: subagent_model {subagent_model!r} cannot share "
            f"director_only alt_worker model {alt_model!r}; choose a different --subagent-model or "
            f"--alt-worker-model, or disable alt_worker with --no-alt-worker"
        )
    if primary_model and str(primary_model).strip() == alt_model:
        raise ValueError(
            f"alt_worker_primary_model_conflict: primary model {primary_model!r} cannot share "
            f"director_only alt_worker model {alt_model!r}"
        )


def _enforce_locked_alt_worker_cfg(cfg: dict, *, check_key_dir: bool = True) -> dict:
    """Fail-closed enforcement of locked Phanthy 8789 alt-worker configuration."""
    out = dict(cfg or {})
    out.pop("max_turns_per_session", None)
    if isinstance(out.get("rate_limits"), dict) and "max_turns_per_session" in out["rate_limits"]:
        out["rate_limits"] = {k: v for k, v in out["rate_limits"].items() if k != "max_turns_per_session"}
    origin = str(out.get("origin") or DEFAULT_ALT_WORKER_ORIGIN).strip()
    if origin.rstrip("/") != DEFAULT_ALT_WORKER_ORIGIN.rstrip("/"):
        raise ValueError(
            f"alt_worker.origin is locked to controlled Phanthy 8789 gateway {DEFAULT_ALT_WORKER_ORIGIN!r}, got {origin!r}"
        )
    out["origin"] = DEFAULT_ALT_WORKER_ORIGIN
    upstream = str(out.get("upstream") or "gateway").strip()
    if upstream != "gateway":
        raise ValueError(f"alt_worker.upstream must be 'gateway', got {upstream!r}")
    out["upstream"] = "gateway"
    endpoint = str(out.get("endpoint") or "/v1/messages").strip()
    if endpoint != "/v1/messages":
        raise ValueError(f"alt_worker.endpoint must be '/v1/messages', got {endpoint!r}")
    out["endpoint"] = "/v1/messages"
    pi_api = str(out.get("pi_api") or "anthropic-messages").strip()
    if pi_api != "anthropic-messages":
        raise ValueError(f"alt_worker.pi_api must be 'anthropic-messages', got {pi_api!r}")
    out["pi_api"] = "anthropic-messages"
    model = str(out.get("model") or DEFAULT_ALT_WORKER_MODEL).strip()
    if model not in ALLOWED_ALT_WORKER_MODELS:
        raise ValueError(
            f"alt_worker.model is locked to controlled Phanthy models {ALLOWED_ALT_WORKER_MODELS!r} (never AGY/custom), got {model!r}"
        )
    out["model"] = model
    accepted = list(out.get("accepted_upstream_models") or [model])
    if any(str(m).strip() != model for m in accepted):
        raise ValueError(
            f"alt_worker.accepted_upstream_models is locked to [{model!r}], got {accepted!r}"
        )
    out["accepted_upstream_models"] = [model]
    quota_url = str(out.get("quota_probe_url") or DEFAULT_ALT_WORKER_QUOTA_URL).strip()
    if quota_url.rstrip("/") != DEFAULT_ALT_WORKER_QUOTA_URL.rstrip("/"):
        raise ValueError(
            f"alt_worker.quota_probe_url is locked to {DEFAULT_ALT_WORKER_QUOTA_URL!r}, got {quota_url!r}"
        )
    out["quota_probe_url"] = DEFAULT_ALT_WORKER_QUOTA_URL
    key_file = str(out.get("key_file") or DEFAULT_ALT_WORKER_KEY_FILE).strip()
    if check_key_dir:
        validate_alt_worker_key_file_path(key_file)
    elif Path(key_file).expanduser().is_symlink():
        raise ValueError(f"alt_worker.key_file must not be a symlink: {key_file}")
    out["key_file"] = key_file
    return out


def gateway(path, header):
    route = auth_preflight("gateway", path, header=header)
    return GatewayTransport(route.origin, route.key, route.header)


def fixture_budget():
    return {"max_requests": 12, "max_cost_usd": "1", "account": "local-probe",
            "account_max_cost_usd": "8", "max_in_flight": 2, "account_max_in_flight": 2,
            "pricing": {"model": "gen2-fixture", "context_window": 32000, "max_output_tokens": 2048,
                        "input_per_million": "2", "output_per_million": "10"}}


def _effective_pool_routing(args) -> dict | None:
    """Resolve optional unified pool_routing policy from profile or explicit CLI flags."""
    raw = getattr(args, "_pool_routing", None)
    if raw is None and isinstance(getattr(args, "_profile", None), dict):
        raw = args._profile.get("pool_routing")
    cli_sub_mode = getattr(args, "subagent_route_mode", None)
    cli_reserve = getattr(args, "personal_reserve_credits", None)
    if raw is None and cli_sub_mode is None and cli_reserve is None:
        return None
    doc = json.loads(json.dumps(raw)) if isinstance(raw, dict) else {"roles": {}}
    if cli_reserve is not None:
        doc["personal_reserve_credits"] = int(cli_reserve)
    if cli_sub_mode:
        sub_m = getattr(args, "subagent_model", None)
        if not sub_m:
            raise ValueError("--subagent-route-mode requires --subagent-model")
        roles = doc.setdefault("roles", {})
        roles[ROLE_SUBAGENT] = {"model": str(sub_m), "route_mode": str(cli_sub_mode)}
    # Strip derived 'legs' if already normalized so parse_pool_routing_block validates cleanly
    clean_roles = {}
    for rk, spec in (doc.get("roles") or {}).items():
        if isinstance(spec, dict):
            clean_roles[rk] = {k: v for k, v in spec.items() if k in ("model", "route_mode", "reserve_credits")}
    clean_doc = {
        k: v for k, v in doc.items()
        if k in ("personal_reserve_credits", "personal_hysteresis_credits", "quota_cache_ttl_sec")
    }
    clean_doc["roles"] = clean_roles
    is_res = bool(
        (isinstance(getattr(args, "_profile", None), dict) and args._profile.get("line") == "rsi-research")
        or getattr(args, "task", None) == "research"
    )
    return parse_pool_routing_block(clean_doc, is_research_offline=is_res)


def _zero_rate_pricing(base: Pricing, model_id: str) -> Pricing:
    return Pricing(
        model=model_id,
        context_window=base.context_window,
        max_output_tokens=base.max_output_tokens,
        input_per_million="0",
        output_per_million="0",
        cached_input_per_million="0",
        cache_write_per_million="0",
        image_tokens_upper=base.image_tokens_upper,
        max_body_bytes=base.max_body_bytes,
        accepted_models=(model_id,),
        service_tier=base.service_tier,
    )


def _build_personal_transport(key_file: str = DEFAULT_PERSONAL_KEY_FILE, *, auth_header: str = "bearer") -> GatewayTransport:
    key_path = validate_alt_worker_key_file_path(key_file)
    key = read_single_line_key_file(key_path)
    return GatewayTransport(DEFAULT_PERSONAL_ORIGIN, key, auth_header=auth_header)


def budget_route(args, run_id, until, config, *, fixture=None, subagent_route=None, alt_worker_route=None, alt_worker_token=None, warnings=None):
    account = private_directory(args.state_root / "_model-accounts")
    budget = RequestBudget(account / "budget.sqlite", run_id, until, **config)
    subscription, fallback, model_gateways = None, None, {}
    pool_routing = _effective_pool_routing(args)
    reserve_credits = int(pool_routing["personal_reserve_credits"]) if pool_routing else DEFAULT_PERSONAL_RESERVE_CREDITS
    hysteresis_credits = int(pool_routing["personal_hysteresis_credits"]) if pool_routing else DEFAULT_PERSONAL_HYSTERESIS_CREDITS
    cache_ttl_sec = float(pool_routing["quota_cache_ttl_sec"]) if pool_routing else DEFAULT_QUOTA_CACHE_TTL_SEC

    def _ensure_subscription():
        nonlocal subscription
        if subscription is not None:
            return subscription
        local_private(TOKEN_STORE)
        store = TokenStore()
        store.validate()
        subscription = Subscription(
            store,
            policy=getattr(args, "quota_policy", "pause") or "pause",
            used_percent_limit=getattr(args, "quota_limit", 0.0),
        )
        return subscription

    def _load_personal_key() -> str:
        key_path = validate_alt_worker_key_file_path(
            alt_worker_route["key_file"] if (alt_worker_route and alt_worker_route.get("key_file")) else DEFAULT_PERSONAL_KEY_FILE
        )
        return read_single_line_key_file(key_path)

    shared_qcache: PhanthyQuotaCache | None = None
    needs_personal = bool(alt_worker_route is not None)
    if pool_routing:
        for role_spec in (pool_routing.get("roles") or {}).values():
            if any(leg.get("pool") == POOL_PERSONAL for leg in (role_spec.get("legs") or ())):
                needs_personal = True
                break
    if isinstance(subagent_route, dict) and isinstance(subagent_route.get("pool_routing_role"), dict):
        if any(leg.get("pool") == POOL_PERSONAL for leg in (subagent_route["pool_routing_role"].get("legs") or ())):
            needs_personal = True
    if needs_personal and not fixture:
        shared_qcache = PhanthyQuotaCache(
            quota_url=DEFAULT_PERSONAL_QUOTA_URL,
            key_loader=_load_personal_key,
            ttl_sec=cache_ttl_sec,
            monthly_daily_pacing_enabled=bool(
                pool_routing.get("monthly_daily_pacing_enabled", True) if isinstance(pool_routing, dict) else True
            ),
            monthly_daily_pacing_multiplier=float(
                pool_routing.get("monthly_daily_pacing_multiplier", 1.5) if isinstance(pool_routing, dict) else 1.5
            ),
            monthly_sprint_days=int(
                pool_routing.get("monthly_sprint_days", 5) if isinstance(pool_routing, dict) else 5
            ),
        )

    director_pool_legs: tuple[PoolLeg, ...] = ()
    director_route_mode: str | None = None
    if fixture:
        transport = fixture
    elif args.auth_mode == "subscription":
        _ensure_subscription()
        transport = None
        if args.quota_policy == "fallback_gateway":
            fallback = gateway(args.fallback_gateway_env, args.auth_header)
    else:
        transport = gateway(args.gateway_env_file, args.auth_header)

    if not fixture and pool_routing and ROLE_DIRECTOR in (pool_routing.get("roles") or {}):
        dir_spec = pool_routing["roles"][ROLE_DIRECTOR]
        director_route_mode = dir_spec["route_mode"]
        built_dir_legs: list[PoolLeg] = []
        for leg_spec in dir_spec["legs"]:
            pool_id = leg_spec["pool"]
            up_model = leg_spec["upstream_model"]
            if pool_id == POOL_SUBSCRIPTION:
                built_dir_legs.append(PoolLeg(
                    pool=POOL_SUBSCRIPTION,
                    transport=_ensure_subscription(),
                    upstream_model=up_model,
                    pricing=_zero_rate_pricing(budget.pricing, up_model),
                    account=budget.account,
                    endpoint="/v1/responses",
                    service_label=POOL_SERVICE_LABELS[POOL_SUBSCRIPTION],
                    is_subscription=True,
                ))
            elif pool_id == POOL_PERSONAL:
                try:
                    p_tx = _build_personal_transport(DEFAULT_PERSONAL_KEY_FILE, auth_header="bearer")
                except (OSError, ValueError) as exc:
                    msg = f"director personal pool unavailable ({exc}); skipping personal leg"
                    if isinstance(warnings, list):
                        warnings.append(msg)
                    else:
                        print(f"[WARN] {msg}", file=sys.stderr)
                else:
                    built_dir_legs.append(PoolLeg(
                        pool=POOL_PERSONAL,
                        transport=p_tx,
                        upstream_model=up_model,
                        pricing=_zero_rate_pricing(budget.pricing, up_model),
                        account=budget.account,
                        service_label=POOL_SERVICE_LABELS[POOL_PERSONAL],
                        is_subscription=False,
                    ))
            elif pool_id == POOL_RSI_API:
                rsi_tx = transport if transport is not None else (
                    gateway(args.gateway_env_file, args.auth_header) if getattr(args, "gateway_env_file", None)
                    else gateway(DEFAULT_KAGGLE_SUBAGENT_GATEWAY_ENV, "bearer")
                )
                built_dir_legs.append(PoolLeg(
                    pool=POOL_RSI_API,
                    transport=rsi_tx,
                    upstream_model=up_model,
                    pricing=budget.pricing,
                    account=budget.account,
                    service_label=POOL_SERVICE_LABELS[POOL_RSI_API],
                    is_subscription=False,
                ))
        if (
            args.auth_mode == "subscription"
            and args.quota_policy == "fallback_gateway"
            and fallback is not None
            and not any(leg.pool == POOL_RSI_API for leg in built_dir_legs)
        ):
            built_dir_legs.append(PoolLeg(
                pool=POOL_RSI_API,
                transport=fallback,
                upstream_model=budget.pricing.model,
                pricing=budget.pricing,
                account=budget.fallback_account,
                endpoint=ENDPOINT[args.pi_api],
                service_label=POOL_SERVICE_LABELS[POOL_RSI_API],
                is_subscription=False,
            ))
        if built_dir_legs:
            director_pool_legs = tuple(built_dir_legs)

    if subagent_route is not None:
        pr_role = subagent_route.get("pool_routing_role")
        if isinstance(pr_role, dict) and pr_role.get("legs") and not fixture:
            built_sub_legs: list[PoolLeg] = []
            sub_base_pricing = subagent_route["pricing"]
            sub_ep = subagent_route["endpoint"]
            sub_acct = subagent_route["account"]
            for leg_spec in pr_role["legs"]:
                pool_id = leg_spec["pool"]
                up_model = leg_spec["upstream_model"]
                if pool_id == POOL_PERSONAL:
                    try:
                        p_tx = _build_personal_transport(DEFAULT_PERSONAL_KEY_FILE, auth_header="bearer")
                    except (OSError, ValueError) as exc:
                        msg = f"subagent personal pool key unavailable ({exc}); falling back to secondary pool if configured"
                        if isinstance(warnings, list):
                            warnings.append(msg)
                        else:
                            print(f"[WARN] {msg}", file=sys.stderr)
                        continue
                    built_sub_legs.append(PoolLeg(
                        pool=POOL_PERSONAL,
                        transport=p_tx,
                        upstream_model=up_model,
                        pricing=_zero_rate_pricing(sub_base_pricing, up_model),
                        account=sub_acct,
                        endpoint=sub_ep,
                        service_label=POOL_SERVICE_LABELS[POOL_PERSONAL],
                        is_subscription=False,
                    ))
                elif pool_id == POOL_RSI_API:
                    gw_env = subagent_route.get("gateway_env") or DEFAULT_KAGGLE_SUBAGENT_GATEWAY_ENV
                    rsi_tx = gateway(gw_env, subagent_route.get("auth_header") or "bearer")
                    built_sub_legs.append(PoolLeg(
                        pool=POOL_RSI_API,
                        transport=rsi_tx,
                        upstream_model=up_model,
                        pricing=sub_base_pricing,
                        account=sub_acct,
                        endpoint=sub_ep,
                        service_label=POOL_SERVICE_LABELS[POOL_RSI_API],
                        is_subscription=False,
                    ))
                elif pool_id == POOL_SUBSCRIPTION:
                    sub_tx = _ensure_subscription()
                    built_sub_legs.append(PoolLeg(
                        pool=POOL_SUBSCRIPTION,
                        transport=sub_tx,
                        upstream_model=up_model,
                        pricing=_zero_rate_pricing(sub_base_pricing, up_model),
                        account=sub_acct,
                        endpoint="/v1/responses",
                        service_label=POOL_SERVICE_LABELS[POOL_SUBSCRIPTION],
                        is_subscription=True,
                    ))
            if not built_sub_legs:
                raise ValueError(f"subagent pool_routing produced no available transport legs for route_mode={pr_role.get('route_mode')!r}")
            model_gateways[subagent_route["model"]] = ModelGatewayRoute(
                transport=built_sub_legs[0].transport,
                pricing=sub_base_pricing,
                account=sub_acct,
                endpoint=sub_ep,
                non_terminal_on_failure=True,
                role=ROLE_SUBAGENT,
                route_mode=pr_role.get("route_mode"),
                pool_legs=tuple(built_sub_legs),
                personal_reserve_credits=int(pr_role.get("reserve_credits", reserve_credits)),
                personal_reserve_explicit=bool(
                    pr_role.get(
                        "reserve_credits_explicit",
                        pool_routing.get("personal_reserve_credits_explicit", False) if isinstance(pool_routing, dict) else False,
                    )
                ),
                personal_hysteresis_credits=hysteresis_credits,
                quota_cache=shared_qcache,
            )
        else:
            sub_transport = fixture if fixture else gateway(subagent_route["gateway_env"], subagent_route["auth_header"])
            legacy_auth_fb = None
            raw_legacy_fb = subagent_route.get("legacy_auth_fallback")
            if isinstance(raw_legacy_fb, dict) and raw_legacy_fb.get("enabled") and not fixture:
                try:
                    fb_key_file = raw_legacy_fb.get("key_file") or DEFAULT_PERSONAL_KEY_FILE
                    fb_origin = str(raw_legacy_fb.get("origin") or DEFAULT_PERSONAL_ORIGIN)
                    fb_auth_header = str(raw_legacy_fb.get("auth_header") or "bearer")
                    fb_up_model = str(raw_legacy_fb.get("upstream_model") or "gpt-6.2-sol")
                    fb_ep = str(raw_legacy_fb.get("endpoint") or subagent_route["endpoint"])
                    fb_min_cred = int(raw_legacy_fb.get("min_remaining_total_credits") or 3000)
                    fb_qurl = str(raw_legacy_fb.get("quota_probe_url") or DEFAULT_PERSONAL_QUOTA_URL)
                    fb_key_path = validate_alt_worker_key_file_path(fb_key_file)
                    fb_key = read_single_line_key_file(fb_key_path)
                    fb_tx = GatewayTransport(fb_origin, fb_key, auth_header=fb_auth_header)
                    legacy_auth_fb = GatewayAuthFallback(
                        transport=fb_tx,
                        pricing=_zero_rate_pricing(subagent_route["pricing"], fb_up_model),
                        account=subagent_route["account"],
                        endpoint=fb_ep,
                        upstream_model=fb_up_model,
                        min_remaining_total_credits=fb_min_cred,
                        quota_probe_url=fb_qurl,
                        service_label=POOL_SERVICE_LABELS[POOL_PERSONAL],
                    )
                except (OSError, ValueError) as exc:
                    msg = f"legacy resumed subagent_auth_fallback unavailable ({exc}); continuing with primary gateway"
                    if isinstance(warnings, list):
                        warnings.append(msg)
                    else:
                        print(f"[WARN] {msg}", file=sys.stderr)
            model_gateways[subagent_route["model"]] = ModelGatewayRoute(
                transport=sub_transport,
                pricing=subagent_route["pricing"],
                account=subagent_route["account"],
                endpoint=subagent_route["endpoint"],
                service_label=POOL_SERVICE_LABELS[POOL_RSI_API],
                role=ROLE_SUBAGENT,
                auth_fallback=legacy_auth_fb,
                non_terminal_on_failure=bool(legacy_auth_fb is not None),
            )
    if alt_worker_route is not None:
        _validate_alt_worker_model_disjoint(
            alt_worker_route,
            primary_model=(config.get("pricing") or {}).get("model") if isinstance(config, dict) else None,
            subagent_model=subagent_route["model"] if subagent_route is not None else getattr(args, "subagent_model", None),
        )
        try:
            alt_key = read_single_line_key_file(alt_worker_route["key_file"])
            alt_transport = GatewayTransport(
                alt_worker_route["origin"],
                alt_key,
                auth_header=alt_worker_route["auth_header"],
            )
        except (OSError, ValueError) as exc:
            msg = f"alt_worker disabled (invalid key/origin for {alt_worker_route.get('key_file')}): {exc}"
            if isinstance(warnings, list):
                warnings.append(msg)
            else:
                print(f"[WARN] {msg}", file=sys.stderr)
        else:
            alt_reserve = int(alt_worker_route["min_remaining_total_credits"])
            alt_leg = PoolLeg(
                pool=POOL_PERSONAL,
                transport=alt_transport,
                upstream_model=alt_worker_route["model"],
                pricing=alt_worker_route["pricing"],
                account=alt_worker_route["account"],
                endpoint=alt_worker_route["endpoint"],
                service_label=POOL_SERVICE_LABELS[POOL_PERSONAL],
                is_subscription=False,
            )
            model_gateways[alt_worker_route["model"]] = ModelGatewayRoute(
                transport=alt_transport,
                pricing=alt_worker_route["pricing"],
                account=alt_worker_route["account"],
                endpoint=alt_worker_route["endpoint"],
                caller_scope=alt_worker_route["caller_scope"],
                max_calls_per_run=alt_worker_route["max_calls_per_run"],
                max_concurrent_calls=alt_worker_route["max_concurrent_calls"],
                min_remaining_total_credits=alt_reserve,
                quota_probe_url=alt_worker_route["quota_probe_url"],
                forbidden_endpoints=tuple(alt_worker_route["forbidden_endpoints"]),
                non_terminal_on_failure=True,
                is_alt_worker=True,
                director_token=alt_worker_token,
                role=ROLE_ALT_WORKER,
                route_mode=ROUTE_MODE_PERSONAL_ONLY,
                pool_legs=(alt_leg,),
                personal_reserve_credits=alt_reserve,
                personal_reserve_explicit=bool(
                    alt_worker_route.get("min_remaining_total_credits_explicit")
                    or (isinstance(pool_routing, dict) and pool_routing.get("personal_reserve_credits_explicit"))
                    or alt_reserve != DEFAULT_PERSONAL_RESERVE_CREDITS
                ),
                personal_hysteresis_credits=hysteresis_credits,
                quota_cache=shared_qcache,
            )
    args._relay_pool_extras = {
        "quota_cache": shared_qcache,
        "director_pool_legs": director_pool_legs,
        "director_route_mode": director_route_mode,
        "director_reserve_credits": reserve_credits,
        "director_reserve_explicit": bool(
            isinstance(pool_routing, dict) and pool_routing.get("personal_reserve_credits_explicit")
        ),
        "director_hysteresis_credits": hysteresis_credits,
        "pool_routing_meta": pool_routing,
    }
    return budget, transport, subscription, fallback, (model_gateways or None)


DEFAULT_SKILLS_2_0_ROOT = DISK4 / "runtimes/rsi-skills-2.0.2"
DEFAULT_SKILLS_2_0_DIR = DEFAULT_SKILLS_2_0_ROOT / "skills"
DEFAULT_SKILLS_1_0_DIR = DISK4 / "runtimes/rsi-skills-1.0.0/skills"
DEFAULT_PRIOR_ART_DIR = DEFAULT_SKILLS_2_0_ROOT / "tools/prior-art"
DEFAULT_DISCUSSIONS_2026_SQLITE = DISK4 / "prior-art-corpora/kaggle-medal-discussions-2026/index/kaggle_medal_discussions_2026.sqlite"
DEFAULT_GOAL_PATH = DEFAULT_SKILLS_2_0_ROOT / "GOAL.md"
DEFAULT_SKILLS_DIR = DEFAULT_SKILLS_2_0_DIR
DEFAULT_CORE_SKILLS_2_0 = (
    "rsi-breakthrough",
    "rsi-public-research",
    "rsi-verify-deliver",
)
DEFAULT_CORE_SKILLS_1_0 = (
    "entry/rsi-using-skills",
    "atomic/rsi-error-analysis",
    "atomic/rsi-experiment-review",
    "atomic/rsi-tabular-modeling",
    "atomic/rsi-validation-design",
    "atomic/rsi-artifact-check",
    "composite/rsi-improve-solution",
)
DEFAULT_CORE_SKILLS = DEFAULT_CORE_SKILLS_2_0


_UNSET = object()


def resolve_skill_paths(
    explicit_skills,
    *,
    default_skills_dir=_UNSET,
    use_default_skills=True,
    include_public_research=True,
):
    """Combine default core methodology skills (v2.0 auto-detected, v1.0 rollback compatible) with explicit --skill paths."""
    if default_skills_dir is _UNSET:
        default_skills_dir = DEFAULT_SKILLS_DIR
    resolved = []
    seen = set()
    if use_default_skills and default_skills_dir is not None:
        root = Path(default_skills_dir)
        if root.is_dir():
            has_v2 = any((root / rel / "SKILL.md").is_file() for rel in DEFAULT_CORE_SKILLS_2_0)
            core_list = DEFAULT_CORE_SKILLS_2_0 if has_v2 else DEFAULT_CORE_SKILLS_1_0
            for rel in core_list:
                if not include_public_research and Path(rel).name == "rsi-public-research":
                    continue
                cand = root / rel
                if (cand / "SKILL.md").is_file():
                    canon = cand.resolve()
                    if canon not in seen:
                        seen.add(canon)
                        resolved.append(canon)
    for raw in explicit_skills or ():
        canon = Path(raw).resolve(strict=True)
        skill_name = canon.parent.name if canon.is_file() and canon.name == "SKILL.md" else canon.name
        if not include_public_research and skill_name == "rsi-public-research":
            continue
        if canon not in seen:
            seen.add(canon)
            resolved.append(canon)
    return tuple(resolved)


def infer_frozen_default_skills_dir(frozen_policy_doc: dict | None) -> Path | None:
    """Infer the frozen default skills directory from LAUNCH_POLICY.json for --resume compatibility."""
    if not isinstance(frozen_policy_doc, dict):
        return None
    if frozen_policy_doc.get("default_skills") is False:
        return None
    raw_skills = frozen_policy_doc.get("skills")
    if not isinstance(raw_skills, list) or not raw_skills:
        return None
    for raw in raw_skills:
        if not isinstance(raw, str) or not raw.strip():
            continue
        p = Path(raw)
        if p.name in DEFAULT_CORE_SKILLS_2_0 and p.parent.is_dir():
            return p.parent
        rel_two = f"{p.parent.name}/{p.name}"
        if rel_two in DEFAULT_CORE_SKILLS_1_0 and p.parent.parent.is_dir():
            return p.parent.parent
    return None


def resolve_effective_default_skills_dir(args, frozen_policy_doc: dict | None = None) -> Path:
    """Resolve default skills dir: explicit CLI override > frozen resume binding > DEFAULT_SKILLS_DIR."""
    explicit_dir = getattr(args, "default_skills_dir", None)
    if explicit_dir is not None:
        return Path(explicit_dir)
    if not getattr(args, "no_default_skills", False) and frozen_policy_doc is not None:
        inferred = infer_frozen_default_skills_dir(frozen_policy_doc)
        if inferred is not None:
            return inferred
    return DEFAULT_SKILLS_DIR


def _skills_runtime_assets(default_skills_dir: Path) -> tuple[Path, Path]:
    """Return (goal_path, prior_art_dir) aligned with the active skills runtime when present."""
    root = default_skills_dir.parent if default_skills_dir.name == "skills" else DEFAULT_SKILLS_2_0_ROOT
    goal_path = (root / "GOAL.md") if (root / "GOAL.md").is_file() else DEFAULT_GOAL_PATH
    prior_art_dir = (root / "tools/prior-art") if (root / "tools/prior-art").is_dir() else DEFAULT_PRIOR_ART_DIR
    return goal_path, prior_art_dir


def _prior_notes_dir(tree: Path | None) -> Path | None:
    if tree is None:
        return None
    notes = tree.resolve().parent / "readonly_notes_bundle"
    return notes if (notes.is_dir() and not notes.is_symlink()) else None


def _prior_art_mounts(prior_art_dir: Path, *, public_research_allowed: bool) -> dict[str, Path]:
    if not public_research_allowed or not prior_art_dir.is_dir():
        return {}
    target = "/inputs/tools/prior-art"
    if not DEFAULT_DISCUSSIONS_2026_SQLITE.is_file():
        return {target: prior_art_dir}

    # A read-only parent bind prevents Docker from creating the database mount point.
    mounts = {}
    for source in sorted(prior_art_dir.iterdir()):
        if source.name == "data" and source.is_dir():
            mounts.update({f"{target}/data/{item.name}": item for item in sorted(source.iterdir())})
        elif source.name != "data":
            mounts[f"{target}/{source.name}"] = source
    mounts[f"{target}/data/discussions2026.sqlite"] = DEFAULT_DISCUSSIONS_2026_SQLITE
    return mounts


def is_using_skills_v2(resolved_skills) -> bool:
    for p in resolved_skills or ():
        path = Path(p)
        if any(part.startswith("rsi-skills-2.") for part in path.parts):
            return True
        name = path.parent.name if path.is_file() and path.name == "SKILL.md" else path.name
        if name in DEFAULT_CORE_SKILLS_2_0:
            return True
    return False


def load_goal_text(using_v2: bool, *, goal_path=_UNSET) -> str | None:
    if not using_v2:
        return None
    if goal_path is _UNSET:
        goal_path = DEFAULT_GOAL_PATH
    if goal_path.is_file():
        return goal_path.read_text(encoding="utf-8").strip()
    return DEFAULT_GOAL_TEXT.strip()


SUBAGENT_API_STYLES = {
    "auto": "openai-responses",
    "responses": "openai-responses",
    "completions": "openai-completions",
    "anthropic": "anthropic-messages",
}
DEFAULT_SUBAGENT_MAX_COST_USD = "25"
DEFAULT_SUBAGENT_GATEWAY_PRICING = {
    "input_per_million": "2.50",
    "output_per_million": "15.00",
    "cached_input_per_million": "0.25",
    "cache_write_per_million": "2.50",
}


def resolve_subagent_config(args, budget_config):
    """Resolve optional Pi subagent model & async extension (pure runtime wiring, zero steering)."""
    if getattr(args, "no_subagent", False):
        return None, None, (), ()
    sub_model = getattr(args, "subagent_model", None) or (
        budget_config.get("subagent_model") if isinstance(budget_config, dict) else None
    )
    if not sub_model:
        return None, None, (), ()
    sub_thinking = getattr(args, "subagent_thinking", None) or getattr(args, "thinking", "high")
    ext_path = Path(SUBAGENT_EXTENSION)
    extensions = (str(ext_path),) if ext_path.is_file() else ()
    extra_models = (sub_model,)
    return sub_model, sub_thinking, extra_models, extensions


def resolve_subagent_upstream(args, budget_config, *, primary_model, subagent_model, run_id=None):
    """Resolve dedicated gateway or unified 3-pool routing for the subagent model."""
    upstream = getattr(args, "subagent_upstream", "inherit") or "inherit"
    if upstream not in ("inherit", "gateway", "subscription", "pool_routing"):
        raise ValueError(f"unsupported --subagent-upstream: {upstream!r}")
    gateway_env = getattr(args, "subagent_gateway_env", None)
    explicit_cap = getattr(args, "subagent_max_cost_usd", None)
    pool_routing = _effective_pool_routing(args)
    pr_sub_role = (pool_routing.get("roles") or {}).get(ROLE_SUBAGENT) if isinstance(pool_routing, dict) else None
    if pr_sub_role is None and upstream == "subscription" and subagent_model:
        pr_sub_role = {
            "model": canonical_model_id(subagent_model),
            "route_mode": "subscription_only",
            "reserve_credits": int(pool_routing["personal_reserve_credits"]) if pool_routing else DEFAULT_PERSONAL_RESERVE_CREDITS,
            "legs": resolve_route_legs(ROLE_SUBAGENT, subagent_model, "subscription_only"),
        }

    if upstream == "inherit" and pr_sub_role is None:
        if gateway_env is not None:
            raise ValueError("--subagent-gateway-env requires --subagent-upstream gateway")
        if explicit_cap is not None:
            raise ValueError("--subagent-max-cost-usd requires --subagent-upstream gateway")
        return None
    if getattr(args, "no_subagent", False):
        raise ValueError("--subagent-upstream cannot be combined with --no-subagent")
    if not subagent_model:
        raise ValueError("--subagent-upstream requires --subagent-model")
    if upstream == "gateway" and subagent_model == primary_model:
        raise ValueError("--subagent-upstream gateway requires --subagent-model to differ from the primary model")

    needs_rsi = True
    if pr_sub_role is not None:
        needs_rsi = any(leg.get("pool") == POOL_RSI_API for leg in (pr_sub_role.get("legs") or ()))
        if needs_rsi and gateway_env is None and getattr(args, "task", None) == "kaggle" and getattr(args, "mode", None) == "live":
            gateway_env = DEFAULT_KAGGLE_SUBAGENT_GATEWAY_ENV
    if needs_rsi and gateway_env is None:
        raise ValueError("--subagent-upstream gateway requires --subagent-gateway-env")
    auth_header = getattr(args, "subagent_auth_header", "bearer") or "bearer"
    if auth_header not in ("bearer", "x-api-key"):
        raise ValueError(f"unsupported --subagent-auth-header: {auth_header!r}")
    api_style = getattr(args, "subagent_api_style", "auto") or "auto"
    if api_style not in SUBAGENT_API_STYLES:
        raise ValueError(f"unsupported --subagent-api-style: {api_style!r}")
    sub_api = SUBAGENT_API_STYLES[api_style]
    if pr_sub_role is not None and any(leg.get("pool") == POOL_SUBSCRIPTION for leg in (pr_sub_role.get("legs") or ())):
        sub_api = "openai-responses"
    sub_endpoint = ENDPOINT[sub_api]

    if explicit_cap is not None:
        if not isinstance(explicit_cap, (int, float)) or isinstance(explicit_cap, bool) or not math.isfinite(explicit_cap) or explicit_cap <= 0:
            raise ValueError("--subagent-max-cost-usd must be a positive finite number")
        sub_max_cost = decimal(str(explicit_cap))
    elif isinstance(budget_config, dict) and budget_config.get("subagent_max_cost_usd") is not None:
        sub_max_cost = decimal(budget_config["subagent_max_cost_usd"])
        if sub_max_cost <= 0:
            raise ValueError("subagent_max_cost_usd must be positive")
    elif isinstance(budget_config, dict) and decimal(budget_config.get("max_cost_usd", "0")) > 0:
        sub_max_cost = decimal(budget_config["max_cost_usd"])
    else:
        sub_max_cost = decimal(DEFAULT_SUBAGENT_MAX_COST_USD)

    primary_pricing = dict(budget_config["pricing"])
    explicit_pricing = budget_config.get("subagent_pricing") if isinstance(budget_config, dict) else None
    if isinstance(explicit_pricing, dict):
        pricing_doc = dict(explicit_pricing)
        pricing_doc.setdefault("model", subagent_model)
        if pricing_doc["model"] != subagent_model:
            raise ValueError("subagent_pricing.model must match --subagent-model")
        accepted = list(pricing_doc.get("accepted_models") or ())
        for alias in default_accepted_upstream_models(subagent_model):
            if alias not in accepted:
                accepted.append(alias)
        if accepted:
            pricing_doc["accepted_models"] = tuple(accepted)
    else:
        pricing_doc = {
            "model": subagent_model,
            "context_window": primary_pricing["context_window"],
            "max_output_tokens": primary_pricing["max_output_tokens"],
            "input_per_million": primary_pricing["input_per_million"],
            "output_per_million": primary_pricing["output_per_million"],
            "cached_input_per_million": primary_pricing.get("cached_input_per_million"),
            "cache_write_per_million": primary_pricing.get("cache_write_per_million"),
            "image_tokens_upper": primary_pricing.get("image_tokens_upper", 0),
            "max_body_bytes": primary_pricing.get("max_body_bytes", 16 * 1024 * 1024),
            "service_tier": primary_pricing.get("service_tier", "default"),
            "accepted_models": default_accepted_upstream_models(subagent_model),
        }
        if decimal(pricing_doc["input_per_million"]) == 0 and decimal(pricing_doc["output_per_million"]) == 0:
            pricing_doc.update(DEFAULT_SUBAGENT_GATEWAY_PRICING)
    sub_pricing = Pricing(**pricing_doc)

    if isinstance(budget_config, dict) and budget_config.get("subagent_account"):
        sub_account = str(budget_config["subagent_account"])
        sub_account_cap = str(budget_config.get("subagent_account_max_cost_usd", sub_max_cost))
    else:
        sub_account = f"subagent-gw:{run_id or 'run'}"
        sub_account_cap = str(sub_max_cost)

    route_doc = {
        "upstream": "pool_routing" if pr_sub_role is not None else upstream,
        "model": subagent_model,
        "gateway_env": Path(gateway_env).expanduser() if gateway_env is not None else None,
        "auth_header": auth_header,
        "api_style": api_style,
        "api": sub_api,
        "endpoint": sub_endpoint,
        "pricing": sub_pricing,
        "max_cost_usd": str(sub_max_cost),
        "account": sub_account,
        "account_max_cost_usd": sub_account_cap,
    }
    if pr_sub_role is not None:
        route_doc["pool_routing_role"] = pr_sub_role
    return route_doc


def _load_or_create_alt_worker_state(private: Path) -> tuple[Path, str]:
    """Persist per-run Director-only alt-worker token and call counters in 0600 private state."""
    state_path = private / "alt-worker-state.json"
    doc: dict = {}
    if state_path.is_file():
        with suppress(OSError, ValueError):
            parsed = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                doc = parsed
    token = doc.get("token")
    if not isinstance(token, str) or len(token) < 32:
        token = secrets.token_hex(24)
        doc["token"] = token
        if not isinstance(doc.get("calls"), dict):
            doc["calls"] = {}
        doc["updated_at"] = round(time.time(), 3)
        state_path.parent.mkdir(parents=True, exist_ok=True)
        write_object(state_path, doc)
        with suppress(OSError):
            os.chmod(state_path, 0o600)
    return state_path, token


def resolve_alt_worker_route(controls, *, run_id=None, warnings=None):
    """Resolve Director-only strictly rate-limited alt-worker route (controlled Phanthy gateway model).

    Gracefully returns None (with a warning, never crashing the main run) if the local key file
    is missing, empty, or malformed.
    """
    alt_cfg = (controls or {}).get("alt_worker") or {}
    if not alt_cfg.get("enabled"):
        return None
    alt_cfg = _enforce_locked_alt_worker_cfg(alt_cfg, check_key_dir=False)
    key_file = Path(str(alt_cfg.get("key_file") or DEFAULT_ALT_WORKER_KEY_FILE)).expanduser()
    try:
        read_single_line_key_file(key_file)
    except (OSError, ValueError) as exc:
        msg = f"alt_worker disabled gracefully: key_file unreadable or invalid ({key_file}): {exc}"
        if isinstance(warnings, list):
            warnings.append(msg)
        else:
            print(f"[WARN] {msg}", file=sys.stderr)
        return None
    model_id = str(alt_cfg.get("model") or DEFAULT_ALT_WORKER_MODEL).strip()
    ctx_win = int(alt_cfg.get("context_window") or 1000000)
    max_out = int(alt_cfg.get("max_output_tokens") or 16384)
    accepted = (model_id,)
    pricing = Pricing(
        model=model_id,
        context_window=ctx_win,
        max_output_tokens=max_out,
        input_per_million="0",
        output_per_million="0",
        cached_input_per_million="0",
        cache_write_per_million="0",
        accepted_models=accepted,
    )
    raw_max_calls = alt_cfg.get("max_calls_per_run", DEFAULT_ALT_WORKER_MAX_CALLS)
    max_calls_per_run = _validate_alt_worker_max_calls(
        DEFAULT_ALT_WORKER_MAX_CALLS if raw_max_calls is None else raw_max_calls
    )
    return {
        "enabled": True,
        "name": str(alt_cfg.get("name") or "alt-worker"),
        "caller_scope": "director_only",
        "upstream": str(alt_cfg.get("upstream") or "gateway"),
        "origin": str(alt_cfg.get("origin") or DEFAULT_ALT_WORKER_ORIGIN),
        "endpoint": str(alt_cfg.get("endpoint") or "/v1/messages"),
        "api": str(alt_cfg.get("pi_api") or "anthropic-messages"),
        "auth_header": str(alt_cfg.get("auth_header") or "x-api-key"),
        "key_file": key_file,
        "model": model_id,
        "effort": str(alt_cfg.get("effort") or "high"),
        "pricing": pricing,
        "account": f"alt-worker-gw:{run_id or 'run'}",
        "account_max_cost_usd": "0",
        "max_calls_per_run": max_calls_per_run,
        "max_concurrent_calls": int(alt_cfg.get("max_concurrent_calls") or DEFAULT_ALT_WORKER_MAX_CONCURRENT),
        "min_remaining_total_credits": int(alt_cfg.get("min_remaining_total_credits", DEFAULT_ALT_WORKER_MIN_CREDITS)),
        "quota_probe_url": str(alt_cfg.get("quota_probe_url") or DEFAULT_ALT_WORKER_QUOTA_URL),
        "forbidden_endpoints": list(alt_cfg.get("forbidden_endpoints") or ("/v1/messages/count_tokens",)),
    }


def prepare_hybrid_budget_config(budget_config, subagent_route, *, alt_worker_route=None):
    """Strip non-RequestBudget helper keys and register subagent / alt-worker gateway accounts."""
    clean = {k: v for k, v in budget_config.items() if k not in ("subagent_pricing", "subagent_max_cost_usd")}
    if subagent_route is not None:
        clean["subagent_account"] = subagent_route["account"]
        clean["subagent_account_max_cost_usd"] = subagent_route["account_max_cost_usd"]
        if decimal(clean.get("max_cost_usd", "0")) == 0:
            clean["max_cost_usd"] = subagent_route["max_cost_usd"]
    if alt_worker_route is not None:
        clean["alt_worker_model"] = alt_worker_route["model"]
        clean["alt_worker_account"] = alt_worker_route["account"]
        clean["alt_worker_account_max_cost_usd"] = alt_worker_route["account_max_cost_usd"]
    return clean


def _director(args, run):
    if getattr(args, "_context", None) is None:
        return None
    if args.task != "kaggle" or args.mode != "live":
        raise ValueError("Director requires Kaggle live")
    src = (Path(run) / "public-extensions" if args.resume else PI_EXTENSIONS_DIR) / "director.mjs"
    if not src.is_file():
        raise ValueError("missing Pi SDK director.mjs")
    return src


def resolve_runtime_extensions():
    """Return built-in repo-local headless Pi runtime extensions (async-runtime, truncation, compaction)."""
    return tuple(str(Path(p)) for p in DEFAULT_RUNTIME_EXTENSIONS if Path(p).is_file())


def preview_extension_container_paths(extension_paths, *, disk4=DISK4) -> tuple[str, ...]:
    """Compute deterministic container paths for extensions matching stage_extensions without writing disk."""
    runtimes_root = Path(disk4) / "runtimes"
    return tuple(
        str(Path(raw).resolve()) if Path(raw).resolve().is_relative_to(runtimes_root)
        else f"/inputs/pi-extensions/{Path(raw).name}"
        for raw in extension_paths
    )


def resolve_skills_and_extensions(
    args,
    *,
    frozen_lp=None,
    memory_skills=(),
    public_research_allowed: bool = False,
    subagent_extensions=(),
    alt_worker_route=None,
    disk4=DISK4,
    errors: list[str] | None = None,
) -> SimpleNamespace:
    """Resolve skills, GOAL.md, prior-art mounts, and Pi extension paths identically for preflight and launch."""
    sub_exts = tuple(subagent_extensions)
    if alt_worker_route is not None and not sub_exts and Path(SUBAGENT_EXTENSION).is_file():
        sub_exts = (str(Path(SUBAGENT_EXTENSION)),)
    eff_default_skills_dir = resolve_effective_default_skills_dir(args, frozen_lp)
    eff_goal_path, eff_prior_art_dir = _skills_runtime_assets(eff_default_skills_dir)
    try:
        resolved_skills = resolve_skill_paths(
            [*(args.skill or []), *memory_skills],
            default_skills_dir=eff_default_skills_dir,
            use_default_skills=not args.no_default_skills,
            include_public_research=public_research_allowed,
        )
    except (OSError, ValueError) as exc:
        if errors is None:
            raise
        errors.append(f"skills invalid: {exc}")
        resolved_skills = ()
    using_skills_v2 = is_using_skills_v2(resolved_skills)
    goal_text = load_goal_text(using_skills_v2, goal_path=eff_goal_path)
    prior_art_mounts = _prior_art_mounts(eff_prior_art_dir, public_research_allowed=public_research_allowed)
    runtime_extensions = resolve_runtime_extensions()
    all_ext_sources = tuple(dict.fromkeys((*runtime_extensions, *sub_exts)))
    return SimpleNamespace(
        eff_default_skills_dir=eff_default_skills_dir,
        resolved_skills=resolved_skills,
        using_skills_v2=using_skills_v2,
        goal_text=goal_text,
        prior_art_mounts=prior_art_mounts,
        has_prior_art=bool(prior_art_mounts),
        subagent_extensions=sub_exts,
        runtime_extensions=runtime_extensions,
        all_ext_sources=all_ext_sources,
        ext_container_paths=preview_extension_container_paths(all_ext_sources, disk4=disk4),
    )


def stage_extensions(extension_paths, run_dir):
    """Stage repo-local TypeScript extensions read-only into run_dir/public-extensions and return container paths."""
    if not extension_paths:
        return None, ()
    ext_root = None
    container_paths = []
    seen_names = set()
    for raw in extension_paths:
        src = Path(raw).resolve(strict=True)
        if not src.is_file():
            raise ValueError(f"Pi extension file not found: {src}")
        # Frozen extensions already inside shared disk4 Pi runtime can be referenced directly.
        if src.is_relative_to(DISK4 / "runtimes"):
            container_paths.append(str(src))
            continue
        if ext_root is None:
            ext_root = Path(run_dir) / "public-extensions"
            ext_root.mkdir(mode=0o755, parents=True, exist_ok=True)
        dest_name = src.name
        if dest_name in seen_names:
            dest_name = f"{len(seen_names):02d}-{src.name}"
        seen_names.add(dest_name)
        dest = ext_root / dest_name
        if not dest.exists():
            shutil.copy2(src, dest)
            dest.chmod(0o444)
        container_paths.append(f"/inputs/pi-extensions/{dest_name}")
    if ext_root is not None:
        ext_root.chmod(0o555)
    return ext_root, tuple(container_paths)


def stage_skills(skill_paths, run_dir):
    """Copy vetted SKILL.md files/directories read-only into run_dir/public-skills and return container paths."""
    if not skill_paths:
        return None, ()
    skills_root = run_dir / "public-skills"
    skills_root.mkdir(mode=0o755, parents=True, exist_ok=True)
    container_paths = []
    for idx, raw in enumerate(skill_paths):
        src = Path(raw).resolve(strict=True)
        if src.is_dir():
            if not (src / "SKILL.md").is_file():
                raise ValueError(f"skill directory missing SKILL.md: {src}")
            dest_name = f"{idx:02d}-{identifier(src.name)}"
            dest = skills_root / dest_name
            if not dest.exists():
                shutil.copytree(src, dest, symlinks=False)
                for item in (dest, *dest.rglob("*")):
                    item.chmod(0o555 if item.is_dir() else 0o444)
            container_paths.append(f"/inputs/skills/{dest_name}/SKILL.md")
        elif src.is_file():
            if src.name != "SKILL.md" and src.suffix.lower() != ".md":
                raise ValueError(f"skill file must be a Markdown SKILL.md file: {src}")
            dest_name = f"{idx:02d}-{identifier(src.parent.name if src.name == 'SKILL.md' else src.stem)}"
            dest_dir = skills_root / dest_name
            dest_dir.mkdir(mode=0o755, exist_ok=True)
            dest_file = dest_dir / src.name
            if not dest_file.exists():
                shutil.copy2(src, dest_file)
                dest_file.chmod(0o444)
                dest_dir.chmod(0o555)
            container_paths.append(f"/inputs/skills/{dest_name}/{src.name}")
        else:
            raise ValueError(f"invalid skill path: {src}")
    return skills_root, tuple(container_paths)


def resolve_vision(args, model, binding, *, subagent_model=None):
    if args.vision is not None:
        return bool(args.vision)
    if binding is not None and binding.task.vision_input:
        return True
    if isinstance(model, dict) and model.get("image_tokens_upper", 0) > 0:
        return True
    if isinstance(model, dict) and is_vision_capable_model(model.get("model")):
        return True
    if subagent_model and is_vision_capable_model(subagent_model):
        return True
    return False


def _build_pi(
    args, model, *, resolved_vision, subagent_model, subagent_thinking, subagent_route,
    alt_worker_route, extra_models=(), skills=(), extensions=(),
):
    return Pi(
        model["model"], args.pi_api or "openai-responses", model["context_window"], model["max_output_tokens"],
        resolved_vision, skills=skills, thinking=args.thinking, context=getattr(args, "_context", None),
        extra_models=extra_models, extensions=extensions,
        subagent_model=subagent_model, subagent_thinking=subagent_thinking,
        subagent_name=args.subagent_name,
        subagent_api=subagent_route["api"] if subagent_route else None,
        subagent_context_window=subagent_route["pricing"].context_window if subagent_route else None,
        subagent_max_output_tokens=subagent_route["pricing"].max_output_tokens if subagent_route else None,
        alt_worker_model=alt_worker_route["model"] if alt_worker_route else None,
        alt_worker_name=alt_worker_route["name"] if alt_worker_route else "alt-worker",
        alt_worker_api=alt_worker_route["api"] if alt_worker_route else None,
        alt_worker_context_window=alt_worker_route["pricing"].context_window if alt_worker_route else None,
        alt_worker_max_output_tokens=alt_worker_route["pricing"].max_output_tokens if alt_worker_route else None,
        alt_worker_thinking=alt_worker_route["effort"] if alt_worker_route else None,
        alt_worker_max_calls=alt_worker_route["max_calls_per_run"] if alt_worker_route else None,
    )


def relay_only(args):
    gpu16_only()
    account = private_directory(args.state_root / "_model-accounts")
    path = local_private(args.relay_socket)
    private_directory(path.parent)
    if path.exists():
        raise ValueError("model relay socket already exists")
    end = time.time() + args.seconds
    config = read_object(private_file(args.model_budget), "model budget")
    budget = RequestBudget(account / "budget.sqlite", identifier(args.relay_id), end, **config)
    with serve(ModelRelay(path, gateway(args.gateway_env_file, args.auth_header), path.with_suffix(".relay.jsonl"),
                          budget=budget, endpoint=ENDPOINT[args.pi_api or "openai-responses"],
                          telemetry_export_dir=default_telemetry_dir(),
                          run_id=args.relay_id)):
        try:
            while time.time() < end and not budget.status()["terminal"]:
                time.sleep(.5)
        finally:
            path.unlink(missing_ok=True)
