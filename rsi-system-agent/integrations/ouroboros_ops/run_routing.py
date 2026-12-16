"""Three-pool quota routing, model relay/subagent/alt-worker assembly, skills staging, and Pi wiring."""
from contextlib import suppress
import json, math, os, secrets, shutil, sys, time
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit
from types import SimpleNamespace
from integrations.ouroboros_ops import control_plane as _cp, research_tools as _rt, subscription_auth as _sa
from integrations.ouroboros_ops._host import identifier, read_object, write_object
from integrations.ouroboros_core import boundary as _bd, executor as _ex, model_budget as _mb, model_relay as _mr, profile as _pf, quota_routing as _qr, telemetry_export as _te
DISK4, KAGGLE_DEFAULT_ALT_WORKER_MODEL = _bd.DISK4, "claude-opus-5-5"
DEFAULT_KAGGLE_SUBAGENT_GATEWAY_ENV = Path("~/.config/rsi-secrets/rsi-lab-kaggle-provider.env")
SKILLS_DIR_ENV = "RSI_SKILLS_DIR"
DEFAULT_SKILLS_2_0_ROOT = DISK4 / "runtimes/rsi-skills-2.0.4"
DEFAULT_SKILLS_2_0_DIR = DEFAULT_SKILLS_DIR = DEFAULT_SKILLS_2_0_ROOT / "skills"
DEFAULT_PRIOR_ART_DIR, DEFAULT_GOAL_PATH = DEFAULT_SKILLS_2_0_ROOT / "tools/prior-art", DEFAULT_SKILLS_2_0_ROOT / "GOAL.md"
DEFAULT_DISCUSSIONS_2026_SQLITE = DISK4 / "prior-art-corpora/kaggle-medal-discussions-2026/index/kaggle_medal_discussions_2026.sqlite"
DEFAULT_CORE_SKILLS_2_0 = DEFAULT_CORE_SKILLS = ("rsi-breakthrough", "rsi-public-research", "rsi-verify-deliver")
SUBAGENT_API_STYLES = {"auto": "openai-responses", "responses": "openai-responses", "completions": "openai-completions", "anthropic": "anthropic-messages"}
DEFAULT_SUBAGENT_MAX_COST_USD, DEFAULT_SUBAGENT_GATEWAY_PRICING, _UNSET = "25", {"input_per_million": "2.50", "output_per_million": "15.00", "cached_input_per_million": "0.25", "cache_write_per_million": "2.50"}, object()
class BoundedWebSearch:
    def __init__(self, env_path, *, max_calls_per_run=None, fetch=None, audit_log=None):
        self._inner, self.max_calls_per_run, self._lock, self.calls, self.github_calls = _rt.WebSearch(env_path, fetch=fetch, audit_log=audit_log), (int(max_calls_per_run) if max_calls_per_run is not None else None), Lock(), 0, 0
    def search(self, provider, query, limit=5):
        if str(provider or "").strip().lower() == "github":
            with self._lock:
                self.github_calls += 1
            return self._inner.search(provider, query, limit=limit)
        with self._lock:
            if self.max_calls_per_run is not None and self.calls >= self.max_calls_per_run:
                return {"ok": False, "provider": provider, "status": "search_quota_exhausted", "error_code": "search_quota_exhausted", "http_status": 429, "message": f"L1 search budget exhausted ({self.max_calls_per_run})", "results": []}
            self.calls += 1
        return self._inner.search(provider, query, limit=limit)
def _validate_alt_worker_max_calls(val):
    if isinstance(val, bool) or not isinstance(val, int) or not 1 <= val <= 30:
        raise ValueError(f"alt_worker.max_calls_per_run must be 1..30, got {val!r}")
    return val
def _validate_alt_worker_model_disjoint(alt_worker_route, *, primary_model=None, subagent_model=None):
    if (am := str((alt_worker_route or {}).get("model") or "").strip()) and am in {str(x or "").strip() for x in (primary_model, subagent_model)}:
        raise ValueError(f"alt_worker_model_conflict: {am!r}")
def _enforce_locked_alt_worker_cfg(cfg, *, check_key_dir=True):
    out = {k: v for k, v in (cfg or {}).items() if k != "max_turns_per_session"}
    for k, exp in (("origin", _pf.DEFAULT_ALT_WORKER_ORIGIN), ("upstream", "gateway"), ("endpoint", "/v1/messages"), ("pi_api", "anthropic-messages"), ("quota_probe_url", _pf.DEFAULT_ALT_WORKER_QUOTA_URL)):
        if str(out.get(k) or exp).strip().rstrip("/") != exp.rstrip("/"):
            raise ValueError(f"alt_worker.{k} locked to {exp!r}")
        out[k] = exp
    m, kf = str(out.get("model") or _pf.DEFAULT_ALT_WORKER_MODEL).strip(), str(out.get("key_file") or _pf.DEFAULT_ALT_WORKER_KEY_FILE).strip()
    if m not in _pf.ALLOWED_ALT_WORKER_MODELS or any(str(x).strip() != m for x in (out.get("accepted_upstream_models") or [m])):
        raise ValueError(f"alt_worker.model invalid: {m!r}")
    _pf.validate_alt_worker_key_file_path(kf) if check_key_dir else (Path(kf).expanduser().is_symlink() and (_ for _ in ()).throw(ValueError(f"symlink forbidden: {kf}")))
    return {**out, "model": m, "accepted_upstream_models": [m], "key_file": kf}
gateway = lambda path, header: (r := _cp.auth_preflight("gateway", path, header=header)) and _mr.GatewayTransport(r.origin, r.key, r.header)
fixture_budget = lambda: {"max_requests": 12, "max_cost_usd": "1", "account": "local-probe", "account_max_cost_usd": "8", "max_in_flight": 2, "account_max_in_flight": 2, "pricing": {"model": "gen2-fixture", "context_window": 32000, "max_output_tokens": 2048, "input_per_million": "2", "output_per_million": "10"}}
def _effective_pool_routing(args):
    raw, csm, cres = getattr(args, "_pool_routing", None) or (args._profile.get("pool_routing") if isinstance(getattr(args, "_profile", None), dict) else None), getattr(args, "subagent_route_mode", None), getattr(args, "personal_reserve_credits", None)
    if raw is None and csm is None and cres is None:
        return None
    doc = json.loads(json.dumps(raw)) if isinstance(raw, dict) else {"roles": {}}
    if cres is not None:
        doc["personal_reserve_credits"] = int(cres)
    if csm:
        if not (sm := getattr(args, "subagent_model", None)):
            raise ValueError("--subagent-route-mode requires --subagent-model")
        doc.setdefault("roles", {})[_qr.ROLE_SUBAGENT] = {"model": str(sm), "route_mode": str(csm)}
    clean = {**{k: v for k, v in doc.items() if k in ("personal_reserve_credits", "personal_hysteresis_credits", "quota_cache_ttl_sec")}, "roles": {rk: {k: v for k, v in sp.items() if k in ("model", "route_mode", "reserve_credits")} for rk, sp in (doc.get("roles") or {}).items() if isinstance(sp, dict)}}
    return _qr.parse_pool_routing_block(clean, is_research_offline=bool((isinstance(getattr(args, "_profile", None), dict) and args._profile.get("line") == "rsi-research") or getattr(args, "task", None) == "research"))
_zero_rate = lambda base, mid: _mb.Pricing(model=mid, context_window=base.context_window, max_output_tokens=base.max_output_tokens, input_per_million="0", output_per_million="0", cached_input_per_million="0", cache_write_per_million="0", image_tokens_upper=base.image_tokens_upper, max_body_bytes=base.max_body_bytes, accepted_models=(mid,), service_tier=base.service_tier)
_personal_tx = lambda kf=_qr.DEFAULT_PERSONAL_KEY_FILE, *, ah="bearer": _mr.GatewayTransport(_qr.DEFAULT_PERSONAL_ORIGIN, _mr.read_single_line_key_file(_pf.validate_alt_worker_key_file_path(kf)), auth_header=ah)
_warn = lambda w, m: w.append(m) if isinstance(w, list) else print(f"[WARN] {m}", file=sys.stderr)
def _direct_rsi_legs(transport, pricing, account, endpoint=None):
    if _qr.canonical_model_id(pricing.model) != _qr.DS1214:
        return ()
    origin = urlsplit(getattr(transport, "origin", ""))
    shared = urlsplit(_qr.DEFAULT_RSI_API_ORIGIN)
    if (origin.hostname, origin.port) != (shared.hostname, shared.port):
        return ()
    return (_mr.PoolLeg(
        pool=_qr.POOL_RSI_API, transport=transport, pricing=pricing, account=account, endpoint=endpoint,
        upstream_model=_qr.upstream_model_for_pool(pricing.model, _qr.POOL_RSI_API),
        service_label=_qr.POOL_SERVICE_LABELS[_qr.POOL_RSI_API],
    ),)


def budget_route(args, run_id, until, config, *, fixture=None, subagent_route=None, alt_worker_route=None, alt_worker_token=None, alt_worker_state_path=None, alt_worker_audit_logs=(), warnings=None):
    budget, sub, fb, mgw, pr = _mr.RequestBudget(_bd.private_directory(args.state_root / "_model-accounts") / "budget.sqlite", run_id, until, **config), None, None, {}, _effective_pool_routing(args)
    res_c, hys_c, ttl_s = (int(pr["personal_reserve_credits"]) if pr else _qr.DEFAULT_PERSONAL_RESERVE_CREDITS), (int(pr["personal_hysteresis_credits"]) if pr else _qr.DEFAULT_PERSONAL_HYSTERESIS_CREDITS), (float(pr["quota_cache_ttl_sec"]) if pr else _qr.DEFAULT_QUOTA_CACHE_TTL_SEC)
    def _sub():
        nonlocal sub
        if sub is None:
            _bd.local_private(_sa.TOKEN_STORE)
            (st := _sa.TokenStore()).validate()
            sub = _sa.Subscription(st, policy=getattr(args, "quota_policy", "pause") or "pause", used_percent_limit=getattr(args, "quota_limit", 0.0))
        return sub
    def _legs(specs, base_pr, acct, ep, rsi_fn, label):
        out = []
        for ls in specs:
            pid, um = ls["pool"], ls["upstream_model"]
            try:
                tx_l, pr_l, ep_l = (_sub(), _zero_rate(base_pr, um), "/v1/responses") if pid == _qr.POOL_SUBSCRIPTION else ((_personal_tx(), _zero_rate(base_pr, um), ep) if pid == _qr.POOL_PERSONAL else (rsi_fn(), base_pr, ep))
                out.append(_mr.PoolLeg(pool=pid, transport=tx_l, upstream_model=um, pricing=pr_l, account=acct, endpoint=ep_l, service_label=_qr.POOL_SERVICE_LABELS[pid], is_subscription=(pid == _qr.POOL_SUBSCRIPTION)))
            except (OSError, ValueError) as exc:
                if pid != _qr.POOL_PERSONAL:
                    raise
                _warn(warnings, f"{label} personal pool unavailable ({exc})")
        return out
    need_p = bool(alt_worker_route) or any(lg.get("pool") == _qr.POOL_PERSONAL for rs in [*(pr.get("roles", {}).values() if pr else ()), *([subagent_route["pool_routing_role"]] if isinstance(subagent_route, dict) and isinstance(subagent_route.get("pool_routing_role"), dict) else ())] for lg in (rs.get("legs") or ()))
    kf = (alt_worker_route or {}).get("key_file") or _qr.DEFAULT_PERSONAL_KEY_FILE
    qcache = _qr.PhanthyQuotaCache(quota_url=_qr.DEFAULT_PERSONAL_QUOTA_URL, key_loader=lambda: _mr.read_single_line_key_file(_pf.validate_alt_worker_key_file_path(kf)), ttl_sec=ttl_s, monthly_daily_pacing_enabled=bool(pr.get("monthly_daily_pacing_enabled", True) if isinstance(pr, dict) else True), monthly_daily_pacing_multiplier=float(pr.get("monthly_daily_pacing_multiplier", 1.5) if isinstance(pr, dict) else 1.5), monthly_sprint_days=int(pr.get("monthly_sprint_days", 5) if isinstance(pr, dict) else 5)) if (need_p and not fixture) else None
    tx = fixture if fixture else (None if args.auth_mode == "subscription" else gateway(args.gateway_env_file, args.auth_header))
    if not fixture and args.auth_mode == "subscription":
        _sub()
        fb = gateway(args.fallback_gateway_env, args.auth_header) if args.quota_policy == "fallback_gateway" else None
    dir_legs, dir_rm = (), None
    if not fixture and pr and _qr.ROLE_DIRECTOR in (pr.get("roles") or {}):
        ds = pr["roles"][_qr.ROLE_DIRECTOR]
        dir_rm, legs = ds["route_mode"], _legs(ds["legs"], budget.pricing, budget.account, None, lambda: tx if tx is not None else gateway(getattr(args, "gateway_env_file", None) or DEFAULT_KAGGLE_SUBAGENT_GATEWAY_ENV, args.auth_header if getattr(args, "gateway_env_file", None) else "bearer"), "director")
        if args.auth_mode == "subscription" and args.quota_policy == "fallback_gateway" and fb and not any(l.pool == _qr.POOL_RSI_API for l in legs):
            legs.append(_mr.PoolLeg(pool=_qr.POOL_RSI_API, transport=fb, upstream_model=budget.pricing.model, pricing=budget.pricing, account=budget.fallback_account, endpoint=_ex.ENDPOINT[args.pi_api], service_label=_qr.POOL_SERVICE_LABELS[_qr.POOL_RSI_API], is_subscription=False))
        if not legs:
            raise ValueError(f"director pool_routing produced no available transport legs for {dir_rm}")
        dir_legs = tuple(legs)
    elif not fixture and tx:
        dir_legs = _direct_rsi_legs(tx, budget.pricing, budget.account)
        if dir_legs:
            dir_rm = _qr.ROUTE_MODE_RSI_ONLY
    if subagent_route is not None:
        prr = subagent_route.get("pool_routing_role")
        if isinstance(prr, dict) and prr.get("legs") and not fixture:
            if not (slegs := _legs(prr["legs"], subagent_route["pricing"], subagent_route["account"], subagent_route["endpoint"], lambda: gateway(subagent_route.get("gateway_env") or DEFAULT_KAGGLE_SUBAGENT_GATEWAY_ENV, subagent_route.get("auth_header") or "bearer"), "subagent")):
                raise ValueError(f"subagent pool_routing produced no legs for {prr.get('route_mode')!r}")
            mgw[subagent_route["model"]] = _mr.ModelGatewayRoute(transport=slegs[0].transport, pricing=subagent_route["pricing"], account=subagent_route["account"], endpoint=subagent_route["endpoint"], non_terminal_on_failure=True, role=_qr.ROLE_SUBAGENT, route_mode=prr.get("route_mode"), pool_legs=tuple(slegs), personal_reserve_credits=int(prr.get("reserve_credits", res_c)), personal_reserve_explicit=bool(prr.get("reserve_credits_explicit", pr.get("personal_reserve_credits_explicit", False) if isinstance(pr, dict) else False)), personal_hysteresis_credits=hys_c, quota_cache=qcache)
        else:
            sub_tx = fixture or gateway(subagent_route["gateway_env"], subagent_route["auth_header"])
            fields = {k: subagent_route[k] for k in ("pricing", "account", "endpoint")}
            direct = () if fixture else _direct_rsi_legs(sub_tx, **fields)
            mgw[subagent_route["model"]] = _mr.ModelGatewayRoute(
                transport=sub_tx, **fields, non_terminal_on_failure=True, role=_qr.ROLE_SUBAGENT,
                pool_legs=direct, route_mode=_qr.ROUTE_MODE_RSI_ONLY if direct else None,
            )
    shared_aw_budget = None
    if alt_worker_route is not None:
        atx = fixture if fixture else _mr.GatewayTransport(alt_worker_route["origin"], _mr.read_single_line_key_file(alt_worker_route["key_file"]), auth_header=alt_worker_route["auth_header"])
        aleg = _mr.PoolLeg(pool=_qr.POOL_PERSONAL, transport=atx, upstream_model=alt_worker_route["model"], pricing=alt_worker_route["pricing"], account=alt_worker_route["account"], endpoint=alt_worker_route["endpoint"], service_label=_qr.POOL_SERVICE_LABELS[_qr.POOL_PERSONAL], is_subscription=False)
        aw_reserve = int(alt_worker_route.get("min_remaining_total_credits", _pf.DEFAULT_ALT_WORKER_MIN_CREDITS))
        shared_aw_budget = _mb.SharedCallBudget(
            max_calls_per_run=int(alt_worker_route["max_calls_per_run"]),
            max_concurrent_calls=int(alt_worker_route["max_concurrent_calls"]),
            state_path=alt_worker_state_path,
            audit_logs=tuple(alt_worker_audit_logs or ()),
            route_keys=(alt_worker_route["model"],),
            quota_cache=qcache,
            personal_reserve_credits=aw_reserve,
            personal_reserve_explicit=True,
            personal_hysteresis_credits=hys_c,
            personal_route_key=alt_worker_route["model"],
        )
        mgw[alt_worker_route["model"]] = _mr.ModelGatewayRoute(transport=atx, pricing=alt_worker_route["pricing"], account=alt_worker_route["account"], endpoint=alt_worker_route["endpoint"], non_terminal_on_failure=True, role=_qr.ROLE_ALT_WORKER, route_mode=_qr.ROUTE_MODE_PERSONAL_ONLY, pool_legs=(aleg,), personal_reserve_credits=aw_reserve, personal_hysteresis_credits=hys_c, quota_cache=qcache, shared_budget=shared_aw_budget, caller_scope="director_only", director_token=alt_worker_token, max_calls_per_run=alt_worker_route["max_calls_per_run"], max_concurrent_calls=alt_worker_route["max_concurrent_calls"], forbidden_endpoints=tuple(alt_worker_route.get("forbidden_endpoints") or ()))
    args._relay_pool_extras = {"quota_cache": qcache, "director_pool_legs": dir_legs, "director_route_mode": dir_rm, "director_reserve_credits": res_c, "director_hysteresis_credits": hys_c, "pool_routing_meta": pr, "alt_worker_budget": shared_aw_budget}
    return budget, tx, sub, fb, mgw
def _normalize_skills_dir(raw, *, disk4=DISK4):
    p = Path(str(raw).strip()).expanduser()
    if not p.is_absolute() and not p.exists():
        cand = Path(disk4) / "runtimes" / p
        if cand.exists():
            p = cand
    if (p / "skills").is_dir() and not (p / "rsi-breakthrough" / "SKILL.md").is_file():
        p = p / "skills"
    return p
def resolve_default_skills_dir(*, disk4=DISK4):
    raw = os.environ.get(SKILLS_DIR_ENV, "").strip()
    return _normalize_skills_dir(raw, disk4=disk4) if raw else DEFAULT_SKILLS_DIR
def resolve_skill_paths(explicit, *, default_skills_dir=_UNSET, use_default_skills=True, include_public_research=True):
    d = resolve_default_skills_dir() if default_skills_dir is _UNSET else (_normalize_skills_dir(default_skills_dir) if default_skills_dir is not None else None)
    cands = [*((Path(d) / rel).resolve() for rel in DEFAULT_CORE_SKILLS_2_0 if use_default_skills and d is not None and (Path(d) / rel / "SKILL.md").is_file()), *(Path(r).resolve(strict=True) for r in (explicit or ()))]
    return tuple(dict.fromkeys(c for c in cands if include_public_research or (c.parent.name if c.is_file() and c.name == "SKILL.md" else c.name) != "rsi-public-research"))
infer_frozen_default_skills_dir = lambda flp: next((Path(raw).parent for raw in ((flp or {}).get("skills") or ()) if isinstance(raw, str) and Path(raw).name in DEFAULT_CORE_SKILLS_2_0 and Path(raw).parent.is_dir()), None) if isinstance(flp, dict) and flp.get("default_skills") is not False else None
resolve_effective_default_skills_dir = lambda args, flp=None: _normalize_skills_dir(args.default_skills_dir) if getattr(args, "default_skills_dir", None) is not None else (inf if not getattr(args, "no_default_skills", False) and (inf := infer_frozen_default_skills_dir(flp)) else resolve_default_skills_dir())
def _explicit_skills_source(args, frozen_lp=None):
    if (cli_raw := getattr(args, "default_skills_dir", None)) is not None:
        return "--default-skills-dir", cli_raw
    if not getattr(args, "no_default_skills", False) and infer_frozen_default_skills_dir(frozen_lp) is not None:
        return None, None
    if env_raw := os.environ.get(SKILLS_DIR_ENV, "").strip():
        return SKILLS_DIR_ENV, env_raw
    return None, None
def _validate_skills_runtime_dir(eds, *, source, raw):
    if not str(raw).strip():
        raise ValueError(f"{source} is empty")
    if not eds.is_dir():
        raise ValueError(f"{source}={raw!r} resolved to missing skills directory: {eds}")
    missing = [rel for rel in DEFAULT_CORE_SKILLS_2_0 if not (eds / rel / "SKILL.md").is_file()]
    if missing:
        raise ValueError(f"{source}={raw!r} missing core skill(s) ({', '.join(missing)}) under {eds}")
    root = eds.parent if eds.name == "skills" else eds
    if not (root / "GOAL.md").is_file():
        raise ValueError(f"{source}={raw!r} missing GOAL.md at {root / 'GOAL.md'}")
def _skills_runtime_assets(d):
    r = d.parent if d.name == "skills" else (d if (d / "GOAL.md").is_file() else DEFAULT_SKILLS_2_0_ROOT)
    return ((r / "GOAL.md") if (r / "GOAL.md").is_file() else DEFAULT_GOAL_PATH, (r / "tools/prior-art") if (r / "tools/prior-art").is_dir() else DEFAULT_PRIOR_ART_DIR)
_prior_notes_dir = lambda tree: n if tree is not None and (n := Path(tree).resolve().parent / "readonly_notes_bundle").is_dir() and not n.is_symlink() else None
resolve_prior_notes_mount = lambda tree: (({"/inputs/gen2/prior-notes": p}, True) if (p := _prior_notes_dir(tree)) is not None else ({}, False))
is_using_skills_v2 = lambda rsk: any(any(pt.startswith("rsi-skills-2.") for pt in pp.parts) or (pp.parent.name if pp.is_file() and pp.name == "SKILL.md" else pp.name) in DEFAULT_CORE_SKILLS_2_0 for pp in (Path(p) for p in (rsk or ())))
def load_goal_text(v2, *, goal_path=_UNSET):
    if not v2:
        return None
    gp = DEFAULT_GOAL_PATH if goal_path is _UNSET else goal_path
    return gp.read_text("utf-8").strip() if gp.is_file() else _ex.DEFAULT_GOAL_TEXT.strip()
_prior_art_mounts = lambda pad, *, public_research_allowed: {} if not (public_research_allowed and pad.is_dir()) else ({"/inputs/tools/prior-art": pad} if not DEFAULT_DISCUSSIONS_2026_SQLITE.is_file() else {**{f"/inputs/tools/prior-art/data/{i.name}" if s.name == "data" and s.is_dir() else f"/inputs/tools/prior-art/{s.name}": i if s.name == "data" and s.is_dir() else s for s in sorted(pad.iterdir()) for i in (sorted(s.iterdir()) if s.name == "data" and s.is_dir() else (s,))}, "/inputs/tools/prior-art/data/discussions2026.sqlite": DEFAULT_DISCUSSIONS_2026_SQLITE})
resolve_subagent_config = lambda args, bcfg: (None, None, (), ()) if not (sm := None if getattr(args, "no_subagent", False) else (getattr(args, "subagent_model", None) or (bcfg.get("subagent_model") if isinstance(bcfg, dict) else None))) else (sm, getattr(args, "subagent_thinking", None) or getattr(args, "thinking", "high"), (sm,), ((str(ep),) if (ep := Path(_ex.SUBAGENT_EXTENSION)).is_file() else ()))
def resolve_subagent_upstream(args, bcfg, *, primary_model, subagent_model, run_id=None):
    if (up := getattr(args, "subagent_upstream", "inherit") or "inherit") not in ("inherit", "gateway", "subscription", "pool_routing"):
        raise ValueError(f"unsupported --subagent-upstream: {up!r}")
    gw, cap, pr = getattr(args, "subagent_gateway_env", None), getattr(args, "subagent_max_cost_usd", None), _effective_pool_routing(args)
    prr = (pr.get("roles") or {}).get(_qr.ROLE_SUBAGENT) if isinstance(pr, dict) else None
    if prr is None and up == "subscription" and subagent_model:
        prr = {"model": _qr.canonical_model_id(subagent_model), "route_mode": "subscription_only", "reserve_credits": int(pr["personal_reserve_credits"]) if pr else _qr.DEFAULT_PERSONAL_RESERVE_CREDITS, "legs": _qr.resolve_route_legs(_qr.ROLE_SUBAGENT, subagent_model, "subscription_only")}
    if up == "inherit" and prr is None:
        if gw is not None or cap is not None:
            raise ValueError("--subagent-gateway-env/--subagent-max-cost-usd requires --subagent-upstream gateway")
        return None
    if getattr(args, "no_subagent", False) or not subagent_model or (up == "gateway" and subagent_model == primary_model):
        raise ValueError("--subagent-upstream requires valid --subagent-model != primary_model")
    needs_rsi = True if prr is None else any(l.get("pool") == _qr.POOL_RSI_API for l in (prr.get("legs") or ()))
    gw = DEFAULT_KAGGLE_SUBAGENT_GATEWAY_ENV if (prr is not None and needs_rsi and gw is None and getattr(args, "task", None) == "kaggle" and getattr(args, "mode", None) == "live") else gw
    ah, asty = getattr(args, "subagent_auth_header", "bearer") or "bearer", getattr(args, "subagent_api_style", "auto") or "auto"
    if (needs_rsi and gw is None) or ah not in ("bearer", "x-api-key") or asty not in SUBAGENT_API_STYLES or (cap is not None and (isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(cap) or cap <= 0)):
        raise ValueError("invalid subagent upstream configuration")
    sapi, bc = ("openai-responses" if (prr and any(l.get("pool") == _qr.POOL_SUBSCRIPTION for l in (prr.get("legs") or ()))) else SUBAGENT_API_STYLES[asty]), (bcfg if isinstance(bcfg, dict) else {})
    smc = _mb.decimal(str(cap)) if cap is not None else (_mb.decimal(bc["subagent_max_cost_usd"]) if bc.get("subagent_max_cost_usd") is not None else (_mb.decimal(bc["max_cost_usd"]) if _mb.decimal(bc.get("max_cost_usd", "0")) > 0 else _mb.decimal(DEFAULT_SUBAGENT_MAX_COST_USD)))
    pp, ep = dict(bc["pricing"]), bc.get("subagent_pricing")
    pd = ({"model": subagent_model, **ep, "accepted_models": tuple(dict.fromkeys([*(ep.get("accepted_models") or ()), *_mb.default_accepted_upstream_models(subagent_model)]))} if isinstance(ep, dict) else {"model": subagent_model, **{k: pp[k] for k in ("context_window", "max_output_tokens", "input_per_million", "output_per_million")}, "cached_input_per_million": pp.get("cached_input_per_million"), "cache_write_per_million": pp.get("cache_write_per_million"), "image_tokens_upper": pp.get("image_tokens_upper", 0), "max_body_bytes": pp.get("max_body_bytes", 16777216), "service_tier": pp.get("service_tier", "default"), "accepted_models": _mb.default_accepted_upstream_models(subagent_model)})
    if isinstance(ep, dict) and pd["model"] != subagent_model:
        raise ValueError("subagent_pricing.model mismatch")
    if not isinstance(ep, dict) and _mb.decimal(pd["input_per_million"]) == 0 and _mb.decimal(pd["output_per_million"]) == 0:
        pd.update(DEFAULT_SUBAGENT_GATEWAY_PRICING)
    sa = str(bc["subagent_account"]) if bc.get("subagent_account") else f"subagent-gw:{run_id or 'run'}"
    return {"upstream": "pool_routing" if prr else up, "model": subagent_model, "gateway_env": Path(gw).expanduser() if gw else None, "auth_header": ah, "api_style": asty, "api": sapi, "endpoint": _ex.ENDPOINT[sapi], "pricing": _mb.Pricing(**pd), "max_cost_usd": str(smc), "account": sa, "account_max_cost_usd": str(bc.get("subagent_account_max_cost_usd", smc)) if bc.get("subagent_account") else str(smc), **({"pool_routing_role": prr} if prr is not None else {})}
def _load_or_create_alt_worker_state(private):
    sp, doc = private / "alt-worker-state.json", {}
    with suppress(OSError, ValueError):
        doc = d if sp.is_file() and isinstance(d := json.loads(sp.read_text("utf-8")), dict) else {}
    if not isinstance(tok := doc.get("token"), str) or len(tok) < 32:
        tok = secrets.token_hex(24)
        sp.parent.mkdir(parents=True, exist_ok=True)
        write_object(sp, {**doc, "token": tok, "calls": doc.get("calls") if isinstance(doc.get("calls"), dict) else {}, "updated_at": round(time.time(), 3)})
        with suppress(OSError):
            os.chmod(sp, 0o600)
    return sp, tok
def resolve_alt_worker_route(controls, *, run_id=None, warnings=None):
    if not (ac := (controls or {}).get("alt_worker") or {}).get("enabled"):
        return None
    ac = _enforce_locked_alt_worker_cfg(ac, check_key_dir=False)
    kf = Path(str(ac.get("key_file") or _pf.DEFAULT_ALT_WORKER_KEY_FILE)).expanduser()
    try:
        _mr.read_single_line_key_file(kf)
    except (OSError, ValueError) as exc:
        _warn(warnings, f"alt_worker disabled gracefully: key_file unreadable ({kf}): {exc}")
        return None
    mid, rmc = str(ac.get("model") or _pf.DEFAULT_ALT_WORKER_MODEL).strip(), ac.get("max_calls_per_run", _pf.DEFAULT_ALT_WORKER_MAX_CALLS)
    pr = _mb.Pricing(model=mid, context_window=int(ac.get("context_window") or 1000000), max_output_tokens=int(ac.get("max_output_tokens") or 16384), input_per_million="0", output_per_million="0", cached_input_per_million="0", cache_write_per_million="0", accepted_models=(mid,))
    return {"enabled": True, "name": str(ac.get("name") or "alt-worker"), "caller_scope": "director_only", "upstream": str(ac.get("upstream") or "gateway"), "origin": str(ac.get("origin") or _pf.DEFAULT_ALT_WORKER_ORIGIN), "endpoint": str(ac.get("endpoint") or "/v1/messages"), "api": str(ac.get("pi_api") or "anthropic-messages"), "auth_header": str(ac.get("auth_header") or "x-api-key"), "key_file": kf, "model": mid, "effort": str(ac.get("effort") or "high"), "pricing": pr, "account": f"alt-worker-gw:{run_id or 'run'}", "account_max_cost_usd": "0", "max_calls_per_run": _validate_alt_worker_max_calls(_pf.DEFAULT_ALT_WORKER_MAX_CALLS if rmc is None else rmc), "max_concurrent_calls": int(ac.get("max_concurrent_calls") or _pf.DEFAULT_ALT_WORKER_MAX_CONCURRENT), "min_remaining_total_credits": int(ac.get("min_remaining_total_credits", _pf.DEFAULT_ALT_WORKER_MIN_CREDITS)), "quota_probe_url": str(ac.get("quota_probe_url") or _pf.DEFAULT_ALT_WORKER_QUOTA_URL), "forbidden_endpoints": list(ac.get("forbidden_endpoints") or ("/v1/messages/count_tokens",))}
prepare_hybrid_budget_config = lambda bcfg, sr, *, alt_worker_route=None: {**{k: v for k, v in bcfg.items() if k not in ("subagent_pricing", "subagent_max_cost_usd")}, **({"subagent_account": sr["account"], "subagent_account_max_cost_usd": sr["account_max_cost_usd"], **({"max_cost_usd": sr["max_cost_usd"]} if _mb.decimal(bcfg.get("max_cost_usd", "0")) == 0 else {})} if sr else {}), **({"alt_worker_model": alt_worker_route["model"], "alt_worker_account": alt_worker_route["account"], "alt_worker_account_max_cost_usd": alt_worker_route["account_max_cost_usd"]} if alt_worker_route else {})}
def _director(args, run):
    if getattr(args, "_context", None) is None:
        return None
    if args.task != "kaggle" or args.mode != "live" or not (src := (Path(run) / "public-extensions" if args.resume else _ex.PI_EXTENSIONS_DIR) / "director.mjs").is_file():
        raise ValueError("Director requires Kaggle live and director.mjs")
    return src
resolve_runtime_extensions = lambda: tuple(str(Path(p)) for p in _ex.DEFAULT_RUNTIME_EXTENSIONS if Path(p).is_file())
preview_extension_container_paths = lambda eps, *, disk4=DISK4: tuple(str(Path(r).resolve()) if Path(r).resolve().is_relative_to(Path(disk4) / "runtimes") else f"/inputs/pi-extensions/{Path(r).name}" for r in eps)
def resolve_skills_and_extensions(args, *, frozen_lp=None, memory_skills=(), public_research_allowed=False, subagent_extensions=(), alt_worker_route=None, disk4=DISK4, errors=None):
    se, eds = ((str(Path(_ex.SUBAGENT_EXTENSION)),) if (alt_worker_route is not None and not subagent_extensions and Path(_ex.SUBAGENT_EXTENSION).is_file()) else tuple(subagent_extensions)), resolve_effective_default_skills_dir(args, frozen_lp)
    gp, pad = _skills_runtime_assets(eds)
    try:
        if not getattr(args, "no_default_skills", False):
            src, raw = _explicit_skills_source(args, frozen_lp)
            if src is not None:
                _validate_skills_runtime_dir(eds, source=src, raw=raw)
        rsk = resolve_skill_paths([*(args.skill or []), *memory_skills], default_skills_dir=eds, use_default_skills=not args.no_default_skills, include_public_research=public_research_allowed)
    except (OSError, ValueError) as exc:
        if errors is None:
            raise
        errors.append(f"skills invalid: {exc}")
        rsk = ()
    v2, pam, rext = is_using_skills_v2(rsk), _prior_art_mounts(pad, public_research_allowed=public_research_allowed), resolve_runtime_extensions()
    all_e = tuple(dict.fromkeys((*rext, *se)))
    return SimpleNamespace(eff_default_skills_dir=eds, resolved_skills=rsk, using_skills_v2=v2, goal_text=load_goal_text(v2, goal_path=gp), prior_art_mounts=pam, has_prior_art=bool(pam), subagent_extensions=se, runtime_extensions=rext, all_ext_sources=all_e, ext_container_paths=preview_extension_container_paths(all_e, disk4=disk4))
def _ro_copy(src, dst):
    if not dst.exists():
        (shutil.copytree(src, dst, symlinks=False), [i.chmod(0o555 if i.is_dir() else 0o444) for i in (dst, *dst.rglob("*"))]) if src.is_dir() else (shutil.copy2(src, dst), dst.chmod(0o444))
def stage_extensions(extension_paths, run_dir):
    er, cps, seen = None, [], set()
    for raw in extension_paths or ():
        if not (src := Path(raw).resolve(strict=True)).is_file():
            raise ValueError(f"Pi extension not found: {src}")
        if src.is_relative_to(DISK4 / "runtimes"):
            cps.append(str(src))
            continue
        (er := er or Path(run_dir) / "public-extensions").mkdir(mode=0o755, parents=True, exist_ok=True)
        seen.add(dn := f"{len(seen):02d}-{src.name}" if src.name in seen else src.name)
        _ro_copy(src, er / dn), cps.append(f"/inputs/pi-extensions/{dn}")
    er is not None and er.chmod(0o555)
    return er, tuple(cps)
def stage_skills(skill_paths, run_dir):
    if not skill_paths:
        return None, ()
    (sr := run_dir / "public-skills").mkdir(mode=0o755, parents=True, exist_ok=True)
    cps = []
    for idx, raw in enumerate(skill_paths):
        src = Path(raw).resolve(strict=True)
        if src.is_dir() and (src / "SKILL.md").is_file():
            _ro_copy(src, sr / (dn := f"{idx:02d}-{identifier(src.name)}")), cps.append(f"/inputs/skills/{dn}/SKILL.md")
        elif src.is_file() and (src.name == "SKILL.md" or src.suffix.lower() == ".md"):
            (dd := sr / (dn := f"{idx:02d}-{identifier(src.parent.name if src.name == 'SKILL.md' else src.stem)}")).mkdir(mode=0o755, exist_ok=True)
            _ro_copy(src, dd / src.name), dd.chmod(0o555), cps.append(f"/inputs/skills/{dn}/{src.name}")
        else:
            raise ValueError(f"invalid skill path: {src}")
    return sr, tuple(cps)
resolve_vision = lambda args, model, binding, *, subagent_model=None: bool(args.vision) if args.vision is not None else bool((binding and binding.task.vision_input) or (isinstance(model, dict) and (model.get("image_tokens_upper", 0) > 0 or _ex.is_vision_capable_model(model.get("model")))) or (subagent_model and _ex.is_vision_capable_model(subagent_model)))
_build_pi = lambda args, model, *, resolved_vision, subagent_model, subagent_thinking, subagent_route, alt_worker_route, extra_models=(), skills=(), extensions=(): _ex.Pi(model["model"], args.pi_api or "openai-responses", model["context_window"], model["max_output_tokens"], resolved_vision, skills=skills, thinking=args.thinking, context=getattr(args, "_context", None), extra_models=extra_models, extensions=extensions, subagent_model=subagent_model, subagent_thinking=subagent_thinking, subagent_name=args.subagent_name, subagent_api=subagent_route["api"] if subagent_route else None, subagent_context_window=subagent_route["pricing"].context_window if subagent_route else None, subagent_max_output_tokens=subagent_route["pricing"].max_output_tokens if subagent_route else None, alt_worker_model=alt_worker_route["model"] if alt_worker_route else None, alt_worker_name=alt_worker_route["name"] if alt_worker_route else "alt-worker", alt_worker_api=alt_worker_route["api"] if alt_worker_route else None, alt_worker_context_window=alt_worker_route["pricing"].context_window if alt_worker_route else None, alt_worker_max_output_tokens=alt_worker_route["pricing"].max_output_tokens if alt_worker_route else None, alt_worker_thinking=alt_worker_route["effort"] if alt_worker_route else None, alt_worker_max_calls=alt_worker_route["max_calls_per_run"] if alt_worker_route else None)
def relay_only(args):
    _cp.gpu16_only()
    acct, p = _bd.private_directory(args.state_root / "_model-accounts"), _bd.local_private(args.relay_socket)
    _bd.private_directory(p.parent)
    if p.exists():
        raise ValueError("model relay socket already exists")
    end, bud = time.time() + args.seconds, _mr.RequestBudget(acct / "budget.sqlite", identifier(args.relay_id), time.time() + args.seconds, **read_object(_cp.private_file(args.model_budget), "model budget"))
    with _mr.serve(_mr.ModelRelay(p, gateway(args.gateway_env_file, args.auth_header), p.with_suffix(".relay.jsonl"), budget=bud, endpoint=_ex.ENDPOINT[args.pi_api or "openai-responses"], telemetry_export_dir=_te.default_telemetry_dir(), run_id=args.relay_id)):
        try:
            while time.time() < end and not bud.status()["terminal"]:
                time.sleep(0.5)
        finally:
            p.unlink(missing_ok=True)
