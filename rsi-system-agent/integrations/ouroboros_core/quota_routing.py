"""Unified 3-pool quota-aware routing core (Personal 8789 / RSI API / Codex Subscription)."""
from __future__ import annotations
from dataclasses import make_dataclass
from datetime import datetime, timedelta, timezone
import json, math, re, threading, time
from pathlib import Path
from typing import Any
from ._host import chk_num, http_json_req, read_json_safe, write_object

POOL_PERSONAL, POOL_RSI_API, POOL_SUBSCRIPTION = "personal", "rsi_api", "subscription"
VALID_POOLS = (POOL_PERSONAL, POOL_RSI_API, POOL_SUBSCRIPTION)
ROUTE_MODE_PERSONAL_THEN_RSI, ROUTE_MODE_PERSONAL_THEN_SUBSCRIPTION = "personal_then_rsi", "personal_then_subscription"
ROUTE_MODE_PERSONAL_ONLY, ROUTE_MODE_RSI_ONLY, ROUTE_MODE_SUBSCRIPTION_ONLY = "personal_only", "rsi_only", "subscription_only"
ROUTE_MODES = (ROUTE_MODE_PERSONAL_THEN_RSI, ROUTE_MODE_PERSONAL_THEN_SUBSCRIPTION, ROUTE_MODE_PERSONAL_ONLY, ROUTE_MODE_RSI_ONLY, ROUTE_MODE_SUBSCRIPTION_ONLY)
ROLE_DIRECTOR, ROLE_SUBAGENT, ROLE_VISUAL_JUDGE, ROLE_ALT_WORKER = "director", "subagent", "visual_judge", "alt_worker"
VALID_ROLES = (ROLE_DIRECTOR, ROLE_SUBAGENT, ROLE_VISUAL_JUDGE, ROLE_ALT_WORKER)
DEFAULT_PERSONAL_ORIGIN, DEFAULT_PERSONAL_QUOTA_URL, DEFAULT_PERSONAL_KEY_FILE = "http://127.0.0.1:8789", "http://127.0.0.1:8789/v1/quota", "~/.config/phanthy-local-api/api-key"
DEFAULT_PERSONAL_RESERVE_CREDITS, DEFAULT_PERSONAL_MONTHLY_RESERVE_CREDITS, DEFAULT_PERSONAL_HYSTERESIS_CREDITS = 8000, 150_000, 500
DEFAULT_QUOTA_CACHE_TTL_SEC, DEFAULT_PERSONAL_DAILY_TOTAL_CREDITS, DEFAULT_PERSONAL_MONTHLY_TOTAL_CREDITS, MAX_PERSONAL_RESERVE_CREDITS = 60.0, 35000, 1_050_000, 1_050_000
DEFAULT_MONTHLY_DAILY_PACING_ENABLED, DEFAULT_MONTHLY_DAILY_PACING_MULTIPLIER, DEFAULT_MONTHLY_SPRINT_DAYS = True, 1.5, 5
DEFAULT_PHANTHY_PACING_STATE_FILE, DEFAULT_RSI_API_ORIGIN = "~/.local/state/rsi-phanthy-pacing.json", "http://172.28.4.3:4000"
DEFAULT_RSI_KAGGLE_ENV_FILE, DEFAULT_RSI_RESEARCH_ENV_FILE = "~/.config/rsi-secrets/rsi-lab-kaggle-provider.env", "~/.config/rsi-secrets/rsi-research-provider.env"
COOLDOWN_TRANSIENT_SEC, COOLDOWN_AUTH_SEC, COOLDOWN_QUOTA_MAX_SEC, COOLDOWN_QUOTA_MIN_SEC, _CST_TZ = 60.0, 300.0, 300.0, 30.0, timezone(timedelta(hours=8))
POOL_SERVICE_LABELS = {POOL_PERSONAL: "phanthy_local_api", POOL_RSI_API: "phanrouter", POOL_SUBSCRIPTION: "openai_codex_subscription"}
POOL_TELEMETRY_PROVIDERS = {POOL_PERSONAL: "phanthy_local_api", POOL_RSI_API: "phanrouter", POOL_SUBSCRIPTION: "openai-codex"}
POOL_MODEL_MAP = {"gpt-6.2-sol": {POOL_PERSONAL: "gpt-6.2-sol", POOL_RSI_API: "phanrouter-PR-O-6.2-sol", POOL_SUBSCRIPTION: "gpt-6.2-sol"}, "deepseek-v4.1-flash-1017": {POOL_PERSONAL: "deepseek-v4.1-flash-1017", POOL_RSI_API: "phanrouter-deepseek-v4.1-flash-1017"}, "gpt-6.2-astra": {POOL_PERSONAL: "gpt-6.2-astra", POOL_SUBSCRIPTION: "gpt-6.2-astra"}, "gpt-6.3-astra": {POOL_PERSONAL: "gpt-6.3-astra", POOL_SUBSCRIPTION: "gpt-6.3-astra"}, "claude-opus-5-5": {POOL_PERSONAL: "claude-opus-5-5"}, "claude-fable-5-2": {POOL_PERSONAL: "claude-fable-5-2"}, "claude-sonnet-5-5": {POOL_PERSONAL: "claude-sonnet-5-5"}}
_MODEL_ALIASES = {"phanrouter-pr-o-6.2-sol": "gpt-6.2-sol", "pr-o-6.2-sol": "gpt-6.2-sol", "phanrouter-deepseek-v4.1-flash-1017": "deepseek-v4.1-flash-1017", "deepseek-v4-1-flash-261017": "deepseek-v4.1-flash-1017"}
_RP, _DS = (ROUTE_MODE_RSI_ONLY, ROUTE_MODE_PERSONAL_ONLY), (ROUTE_MODE_PERSONAL_THEN_RSI, ROUTE_MODE_RSI_ONLY, ROUTE_MODE_PERSONAL_ONLY)
_SOL = (ROUTE_MODE_PERSONAL_THEN_RSI, ROUTE_MODE_PERSONAL_THEN_SUBSCRIPTION, ROUTE_MODE_RSI_ONLY, ROUTE_MODE_PERSONAL_ONLY, ROUTE_MODE_SUBSCRIPTION_ONLY)
CUSTOM_MODEL_ALLOWED_ROUTE_MODES = {ROLE_DIRECTOR: _RP, ROLE_SUBAGENT: _RP, ROLE_VISUAL_JUDGE: _RP, ROLE_ALT_WORKER: ()}
ROLE_COMPAT_MATRIX = {ROLE_DIRECTOR: {"gpt-6.3-astra": (ROUTE_MODE_SUBSCRIPTION_ONLY,), "gpt-6.2-astra": (ROUTE_MODE_SUBSCRIPTION_ONLY, ROUTE_MODE_PERSONAL_THEN_SUBSCRIPTION, ROUTE_MODE_PERSONAL_ONLY), "gpt-6.2-sol": _SOL, "deepseek-v4.1-flash-1017": _DS}, ROLE_SUBAGENT: {"gpt-6.2-sol": _SOL, "gpt-6.2-astra": (ROUTE_MODE_PERSONAL_THEN_SUBSCRIPTION, ROUTE_MODE_SUBSCRIPTION_ONLY, ROUTE_MODE_PERSONAL_ONLY), "deepseek-v4.1-flash-1017": _DS}, ROLE_VISUAL_JUDGE: {"gpt-6.2-sol": _DS, "deepseek-v4.1-flash-1017": _DS, "claude-sonnet-5-5": (ROUTE_MODE_PERSONAL_ONLY,)}, ROLE_ALT_WORKER: {"claude-opus-5-5": (ROUTE_MODE_PERSONAL_ONLY,), "claude-fable-5-2": (ROUTE_MODE_PERSONAL_ONLY,)}}
AGY_FORBIDDEN_PATTERN = r"(?:antigravity|\bagy\b|agy[-_/]|[-_/]agy)"
_AGY_RE, _QUOTA_RE = re.compile(AGY_FORBIDDEN_PATTERN, re.IGNORECASE), re.compile(r"(?:insufficient_quota|insufficient_credits|budget\s+has\s+been\s+exceeded|exceeded\s+your\s+current\s+quota|credit\s+balance\s+is\s+too\s+low|quota_exceeded|out\s+of\s+credits)", re.IGNORECASE)
_TOP_KEYS = frozenset({"personal_reserve_credits", "personal_hysteresis_credits", "quota_cache_ttl_sec", "monthly_daily_pacing_enabled", "monthly_daily_pacing_multiplier", "monthly_sprint_days", "roles"})
_POOL_TBL = {ROUTE_MODE_PERSONAL_THEN_RSI: (POOL_PERSONAL, POOL_RSI_API), ROUTE_MODE_PERSONAL_THEN_SUBSCRIPTION: (POOL_PERSONAL, POOL_SUBSCRIPTION), ROUTE_MODE_PERSONAL_ONLY: (POOL_PERSONAL,), ROUTE_MODE_RSI_ONLY: (POOL_RSI_API,), ROUTE_MODE_SUBSCRIPTION_ONLY: (POOL_SUBSCRIPTION,)}
PoolLegSpec = make_dataclass("PoolLegSpec", [("pool", str), ("upstream_model", str), ("service_label", str)], frozen=True)
_num = lambda v: float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) else None
def reject_agy_identifier(value: str | None, ctx: str = "routing") -> None:
    if value and _AGY_RE.search(str(value).strip()):
        raise ValueError(f"agy_forbidden_in_gen2: {ctx} must never use AGY/Antigravity ({str(value).strip()!r})")
canonical_model_id = lambda model: _MODEL_ALIASES.get(raw.lower(), raw) if (raw := str(model or "").strip()) else ""
upstream_model_for_pool = lambda model, pool: POOL_MODEL_MAP.get(canonical_model_id(raw := str(model or "").strip()), {}).get(pool, raw)
DS1214 = "deepseek-v4.1-flash-1214"
DS1017 = "deepseek-v4.1-flash-1017"
POOL_MODEL_MAP[DS1214] = {POOL_PERSONAL: DS1214, POOL_RSI_API: POOL_MODEL_MAP[DS1017][POOL_RSI_API]}
_MODEL_ALIASES["phanrouter-" + DS1214] = DS1214
for role in (ROLE_DIRECTOR, ROLE_SUBAGENT, ROLE_VISUAL_JUDGE):
    ROLE_COMPAT_MATRIX[role][DS1214] = (ROUTE_MODE_PERSONAL_THEN_RSI, ROUTE_MODE_PERSONAL_ONLY, ROUTE_MODE_RSI_ONLY)

MODEL_SPECS = {
    model: {
        "context_window": context,
        "max_output_tokens": 128_000,
        "input_credits_per_million": 300,
        "output_credits_per_million": 1200,
        "cache_read_credits_per_million": 6,
        "reasoning_efforts": efforts,
        "default_reasoning_effort": "low",
    }
    for model, context, efforts in (
        (DS1214, 1_048_576, ("low", "high", "max")),
        (DS1017, 1_050_000, ("none", "low", "high", "max")),
    )
}


def get_model_spec(model):
    key = canonical_model_id(str(model or "").rsplit("/", 1)[-1])
    return MODEL_SPECS.get(key)


def allowed_reasoning_efforts(model):
    spec = get_model_spec(model)
    return tuple(spec["reasoning_efforts"]) if spec else None


def enforces_reasoning_effort(model):
    efforts = allowed_reasoning_efforts(model)
    return bool(efforts and "none" not in efforts)


def normalize_reasoning_effort(model, effort):
    if not effort or not enforces_reasoning_effort(model):
        return effort
    value = effort.strip().lower()
    if value == "xhigh":
        return "high"
    return value if value in allowed_reasoning_efforts(model) else "low"


def guard_effort(doc, model):
    if enforces_reasoning_effort(model):
        for obj, key in ((doc.get("reasoning"), "effort"), (doc, "reasoning_effort")):
            if isinstance(obj, dict) and isinstance(obj.get(key), str):
                obj[key] = normalize_reasoning_effort(model, obj[key])


def route_mode_pools(route_mode: str) -> tuple[str, ...]:
    if route_mode not in _POOL_TBL:
        raise ValueError(f"unsupported route_mode: {route_mode!r}")
    return _POOL_TBL[route_mode]
allowed_route_modes = lambda role, model: ROLE_COMPAT_MATRIX[role].get(canonical_model_id(model), CUSTOM_MODEL_ALLOWED_ROUTE_MODES.get(role, ())) if role in ROLE_COMPAT_MATRIX else ()
def default_route_mode_for(role: str, model: str) -> str:
    if not (modes := allowed_route_modes(role, model)):
        raise ValueError(f"no allowed route modes for role={role!r} model={model!r}")
    return modes[0]
def resolve_route_legs(role: str, model: str, route_mode: str) -> list[dict[str, str]]:
    rk, rm, mode = str(role or "").strip(), str(model or "").strip(), str(route_mode or "").strip()
    if rk not in ROLE_COMPAT_MATRIX or not rm:
        raise ValueError(f"invalid role/model: {rk!r}/{rm!r}")
    reject_agy_identifier(rm, f"{rk}.model")
    reject_agy_identifier(mode, f"{rk}.route_mode")
    if mode not in allowed_route_modes(rk, rm):
        raise ValueError(f"incompatible_pool_route: role={rk!r} model={canonical_model_id(rm)!r} route_mode={mode!r}")
    return [{"pool": p, "upstream_model": upstream_model_for_pool(rm, p), "service_label": POOL_SERVICE_LABELS[p]} for p in route_mode_pools(mode)]
def parse_pool_routing_block(raw: Any, *, is_research_offline: bool = False) -> dict[str, Any]:
    if not isinstance(raw, dict) or (set(raw) - _TOP_KEYS):
        raise ValueError("pool_routing invalid or has unknown fields")
    rexp = raw.get("personal_reserve_credits") is not None
    res, hyst, ttl = chk_num(raw["personal_reserve_credits"] if rexp else DEFAULT_PERSONAL_RESERVE_CREDITS, "reserve", 0, MAX_PERSONAL_RESERVE_CREDITS), chk_num(raw.get("personal_hysteresis_credits", DEFAULT_PERSONAL_HYSTERESIS_CREDITS), "hysteresis", 0, 10000), chk_num(raw.get("quota_cache_ttl_sec", DEFAULT_QUOTA_CACHE_TTL_SEC), "ttl", 1.0, 600.0, integer=False)
    p_en = raw.get("monthly_daily_pacing_enabled", DEFAULT_MONTHLY_DAILY_PACING_ENABLED)
    if type(p_en) is not bool:
        raise ValueError("pool_routing.monthly_daily_pacing_enabled must be bool")
    p_mul, s_days, raw_roles = chk_num(raw.get("monthly_daily_pacing_multiplier", DEFAULT_MONTHLY_DAILY_PACING_MULTIPLIER), "mult", 0.5, 10.0, integer=False), chk_num(raw.get("monthly_sprint_days", DEFAULT_MONTHLY_SPRINT_DAYS), "sprint_days", 0, 31), (raw.get("roles") or {})
    if not isinstance(raw_roles, dict) or (set(raw_roles) - set(VALID_ROLES)):
        raise ValueError("pool_routing.roles invalid")
    roles = {}
    for rn, sp in raw_roles.items():
        if sp is None:
            continue
        if not isinstance(sp, dict) or (set(sp) - {"model", "route_mode", "reserve_credits"}) or not (m := str(sp.get("model") or "").strip()) or not (rm := str(sp.get("route_mode") or "").strip()) or (is_research_offline and rn == ROLE_ALT_WORKER):
            raise ValueError(f"pool_routing.roles.{rn} invalid or forbidden")
        rr = chk_num(sp["reserve_credits"], f"roles.{rn}.reserve", 0, MAX_PERSONAL_RESERVE_CREDITS) if sp.get("reserve_credits") is not None else None
        roles[rn] = {"model": canonical_model_id(m), "route_mode": rm, "reserve_credits": res if rr is None else rr, "reserve_credits_explicit": (rr is not None) or rexp, "legs": resolve_route_legs(rn, m, rm)}
    return {"personal_reserve_credits": res, "personal_reserve_credits_explicit": rexp, "personal_hysteresis_credits": hyst, "quota_cache_ttl_sec": ttl, "monthly_daily_pacing_enabled": p_en, "monthly_daily_pacing_multiplier": p_mul, "monthly_sprint_days": s_days, "roles": roles}
def is_failover_trigger(status: int | None, summary: str | None = None, *, is_connection_error: bool = False) -> str | None:
    if is_connection_error or status is None:
        return "upstream_connection_error" if is_connection_error else None
    code = int(status)
    return f"http_{code}" if code in (401, 402, 429, 502, 503, 504) else (f"http_{code}_quota_exhausted" if (code in (400, 403) and summary and _QUOTA_RE.search(summary)) else None)
def compute_failure_cooldown_sec(*, status=None, summary=None, is_connection_error=False, resets_at_epoch=None, now=None):
    if (reason := is_failover_trigger(status, summary, is_connection_error=is_connection_error)) is None:
        return None
    if reason == "http_401":
        return COOLDOWN_AUTH_SEC, reason
    if reason in ("http_402", "http_429") or "quota" in reason:
        rem = (resets_at_epoch - (time.time() if now is None else float(now))) if resets_at_epoch else COOLDOWN_QUOTA_MAX_SEC
        return max(COOLDOWN_QUOTA_MIN_SEC, min(COOLDOWN_QUOTA_MAX_SEC, float(rem))), reason
    return COOLDOWN_TRANSIENT_SEC, reason
def sanitize_cross_pool_responses_body(body: bytes, *, target_model: str | None = None, strip_encrypted_reasoning: bool = False) -> bytes:
    try:
        doc = json.loads(body.decode("utf-8"))
    except Exception:
        return body
    if not isinstance(doc, dict):
        return body
    guard_effort(doc, doc.get("model"))
    guard_effort(doc, target_model)
    doc.pop("previous_response_id", None)
    if target_model:
        doc["model"] = target_model
    if strip_encrypted_reasoning and isinstance(doc.get("input"), list):
        doc["input"] = [{k: v for k, v in x.items() if k != "encrypted_content"} if isinstance(x, dict) else x for x in doc["input"]]
    return json.dumps(doc, ensure_ascii=False).encode("utf-8")
def _parse_iso_epoch(raw: Any) -> float | None:
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00")) if raw else None
        return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp() if dt else None
    except ValueError:
        return None
def _parse_phanthy_quota_payload(doc: Any, *, fetched_at: float) -> dict[str, Any]:
    if not isinstance(doc, dict):
        raise ValueError("invalid_quota_payload")
    rem, tot, used, ps, bkts, resets_at, eps, wks = 0, 0, 0, {}, {}, None, [], []
    for name, info in (doc.get("environment_quotas") or {}).items() if isinstance(doc.get("environment_quotas"), dict) else ():
        if not isinstance(info, dict):
            continue
        if wk := str(info.get("window_kind") or "").strip().lower() or None:
            wks.append(wk)
        rs = info.get("resets_at") if isinstance(info.get("resets_at"), str) else None
        resets_at = resets_at or rs
        if (ep := _parse_iso_epoch(rs)) is not None:
            eps.append(ep)
        if (rn := _num(info.get("remaining_credits"))) is None:
            continue
        ri, ti = max(0, int(rn)), (max(0, int(tn)) if (tn := _num(info.get("total_credits"))) is not None else max(0, int(rn)))
        ui = max(0, int(un)) if (un := _num(info.get("used_credits"))) is not None else max(0, ti - ri)
        ps[str(name)], bkts[str(name)], rem, tot, used = ri, {"remaining_credits": ri, "total_credits": ti, "used_credits": ui, "resets_at": rs, "window_kind": wk}, rem + ri, tot + ti, used + ui
    has_val = bool(bkts)
    if not has_val:
        resets_at = doc.get("resets_at") or doc.get("reset_at")
        if (ep := _parse_iso_epoch(resets_at)) is not None:
            eps.append(ep)
        if (rn := next((v for k in ("total_remaining_credits", "remaining_total_credits", "remaining_credits") if (v := _num(doc.get(k))) is not None), None)) is not None:
            has_val, rem = True, max(0, int(rn))
            tot = max(0, int(tn)) if (tn := _num(doc.get("total_credits") or doc.get("quota_total_credits"))) is not None else rem
            used = max(0, int(un)) if (un := _num(doc.get("used_credits"))) is not None else max(0, tot - rem)
    wk_out = str(doc.get("window_kind") or "").strip().lower() or (wks[0] if wks else ("monthly" if tot > 100_000 else ("daily" if has_val else None)))
    return {"available": has_val, "quota_state": "ok" if has_val else "unavailable", "window_kind": wk_out, "total_remaining_credits": rem if has_val else None, "total_credits": tot if has_val else None, "used_credits": used if has_val else None, "total_used_credits": used if has_val else None, "utilization_pct": round(100.0 * used / tot, 2) if (has_val and tot) else None, "pools": ps, "buckets": bkts, "resets_at": resets_at, "resets_at_epoch": min(eps) if eps else None, "fetched_at": round(fetched_at, 3), "error": None}
fetch_phanthy_quota_raw = lambda quota_url, key, *, timeout=2.0: http_json_req(quota_url, headers={"Authorization": f"Bearer {key}"} if key else {}, timeout=timeout)
default_reserve_for_window = lambda window_kind: DEFAULT_PERSONAL_MONTHLY_RESERVE_CREDITS if str(window_kind or "").lower() == "monthly" else DEFAULT_PERSONAL_RESERVE_CREDITS
def evaluate_monthly_daily_pacing(snap, *, now, state_path=None, mem_anchor_holder=None, enabled=DEFAULT_MONTHLY_DAILY_PACING_ENABLED, multiplier=DEFAULT_MONTHLY_DAILY_PACING_MULTIPLIER, sprint_days=DEFAULT_MONTHLY_SPRINT_DAYS):
    if not isinstance(snap, dict) or snap.get("available") is not True or str(snap.get("window_kind") or "").strip().lower() != "monthly":
        return None
    rem_raw, used_raw = snap.get("total_remaining_credits"), snap.get("used_credits") if snap.get("used_credits") is not None else snap.get("total_used_credits")
    if rem_raw is None or used_raw is None:
        return None
    rem_t, used_t, resets_at = max(0, int(rem_raw)), max(0, int(used_raw)), str(snap.get("resets_at") or "").strip()
    resets_ep, date_cst, dp = snap.get("resets_at_epoch") or (_parse_iso_epoch(resets_at) if resets_at else None), datetime.fromtimestamp(float(now), _CST_TZ).strftime("%Y-%m-%d"), (Path(state_path).expanduser() if state_path is not None else None)
    anc = read_json_safe(dp) if dp is not None else (mem_anchor_holder.get("anchor") if isinstance(mem_anchor_holder, dict) else None)
    if not isinstance(anc, dict) or str(anc.get("date_cst") or "") != date_cst or str(anc.get("resets_at") or "") != resets_at or anc.get("day_start_used") is None or anc.get("day_start_remaining") is None:
        anc = {"date_cst": date_cst, "resets_at": resets_at, "day_start_used": used_t, "day_start_remaining": rem_t, "locked_at": round(float(now), 3)}
        if dp is not None:
            write_object(dp, anc)
        elif isinstance(mem_anchor_holder, dict):
            mem_anchor_holder["anchor"] = dict(anc)
    d_used, d_rem = max(0, int(anc["day_start_used"])), max(0, int(anc["day_start_remaining"]))
    spent, dleft = max(0, used_t - d_used), (max(1, math.ceil((float(resets_ep) - float(now)) / 86400.0)) if isinstance(resets_ep, (int, float)) else None)
    sprint = bool(dleft is not None and dleft <= int(sprint_days))
    cap = int((d_rem / dleft) * float(multiplier)) if (dleft is not None and not sprint) else None
    return {"enabled": bool(enabled), "in_sprint": sprint, "sprint_days": int(sprint_days), "multiplier": float(multiplier), "date_cst": date_cst, "resets_at": resets_at or None, "days_left": dleft, "day_start_used": d_used, "day_start_remaining": d_rem, "today_spent": spent, "daily_soft_cap": cap, "soft_capped": bool(enabled and cap is not None and spent >= cap)}
class PhanthyQuotaCache:
    def __init__(self, *, quota_url=DEFAULT_PERSONAL_QUOTA_URL, key=None, key_loader=None, probe_fn=None, ttl_sec=DEFAULT_QUOTA_CACHE_TTL_SEC, timeout_sec=2.0, clock=time.time, pacing_state_path=None, monthly_daily_pacing_enabled=DEFAULT_MONTHLY_DAILY_PACING_ENABLED, monthly_daily_pacing_multiplier=DEFAULT_MONTHLY_DAILY_PACING_MULTIPLIER, monthly_sprint_days=DEFAULT_MONTHLY_SPRINT_DAYS):
        self.quota_url, self._key, self._key_loader, self._probe_fn, self.ttl_sec, self.timeout_sec, self.clock = quota_url, key, key_loader, probe_fn, max(1.0, float(ttl_sec)), max(0.2, float(timeout_sec)), clock
        self.monthly_daily_pacing_enabled, self.monthly_daily_pacing_multiplier, self.monthly_sprint_days = bool(monthly_daily_pacing_enabled), float(monthly_daily_pacing_multiplier), int(monthly_sprint_days)
        self._pacing_state_path = Path(pacing_state_path).expanduser() if pacing_state_path is not None else (Path(DEFAULT_PHANTHY_PACING_STATE_FILE).expanduser() if probe_fn is None else None)
        self._mem_pacing_holder, self._lock = {}, threading.Lock()
        self._cond, self._in_flight, self._cached, self._cached_at, self._cooldown_until, self._cooldown_reason, self._below_reserve_routes = threading.Condition(self._lock), False, None, 0.0, 0.0, None, set()
    def get_quota(self, *, force_refresh: bool = False) -> dict[str, Any]:
        with self._cond:
            if not force_refresh and self._cached is not None and (self.clock() - self._cached_at) < self.ttl_sec:
                return dict(self._cached)
            while self._in_flight:
                self._cond.wait(timeout=max(0.5, self.timeout_sec + 1.0))
                if self._cached is not None and not self._in_flight:
                    return dict(self._cached)
            self._in_flight = True
        try:
            raw = self._probe_fn() if callable(self._probe_fn) else fetch_phanthy_quota_raw(self.quota_url, self._key or (self._key_loader() if callable(self._key_loader) else ""), timeout=self.timeout_sec)
            snap = _parse_phanthy_quota_payload(raw, fetched_at=self.clock())
        except Exception as exc:
            st = getattr(exc, "status", None)
            snap = {"available": False, "quota_state": "error", "window_kind": None, "total_remaining_credits": None, "total_credits": None, "used_credits": None, "utilization_pct": None, "pools": {}, "buckets": {}, "resets_at": None, "resets_at_epoch": None, "fetched_at": round(self.clock(), 3), "error": f"http_{st}" if isinstance(st, int) else type(exc).__name__}
        finally:
            with self._cond:
                self._cached, self._cached_at, self._in_flight = dict(snap), self.clock(), False
                self._cond.notify_all()
        return dict(snap)
    def cooldown_status(self) -> tuple[bool, str | None, float]:
        with self._lock:
            if (now_ts := self.clock()) < self._cooldown_until:
                return True, self._cooldown_reason, max(0.0, self._cooldown_until - now_ts)
            self._cooldown_until, self._cooldown_reason = 0.0, None
            return False, None, 0.0
    def record_failure(self, *, status=None, summary=None, is_connection_error=False):
        with self._lock:
            now_ts = self.clock()
            if (res := compute_failure_cooldown_sec(status=status, summary=summary, is_connection_error=is_connection_error, resets_at_epoch=(self._cached or {}).get("resets_at_epoch"), now=now_ts)) is None:
                return None
            self._cooldown_until, self._cooldown_reason = max(self._cooldown_until, now_ts + res[0]), f"personal_{res[1]}"
            return res[0], self._cooldown_reason
    def clear_cooldown(self) -> None:
        with self._lock:
            self._cooldown_until, self._cooldown_reason = 0.0, None
    def should_use_personal(self, *, reserve_credits=None, reserve_explicit=True, hysteresis_credits=DEFAULT_PERSONAL_HYSTERESIS_CREDITS, route_key="default", has_backup=False):
        in_cd, cd_reason, _ = self.cooldown_status()
        if in_cd:
            with self._lock:
                return False, cd_reason or "personal_cooldown", (dict(self._cached) if self._cached else None)
        snap = self.get_quota()
        if snap.get("available") is not True or snap.get("total_remaining_credits") is None:
            return False, f"personal_quota_unavailable:{snap.get('error') or 'unknown'}", snap
        rem, reserve = int(snap["total_remaining_credits"]), (default_reserve_for_window(snap.get("window_kind")) if (reserve_credits is None or not reserve_explicit) else max(0, int(reserve_credits)))
        with self._lock:
            if route_key in self._below_reserve_routes:
                if rem > reserve + max(0, int(hysteresis_credits)):
                    self._below_reserve_routes.discard(route_key)
                else:
                    return False, "quota_hysteresis_hold", snap
            elif rem <= reserve:
                self._below_reserve_routes.add(route_key)
                return False, "quota_below_reserve", snap
            if has_backup and str(snap.get("window_kind") or "").lower() == "monthly":
                if (pacing := evaluate_monthly_daily_pacing(snap, now=self.clock(), state_path=self._pacing_state_path, mem_anchor_holder=self._mem_pacing_holder, enabled=self.monthly_daily_pacing_enabled, multiplier=self.monthly_daily_pacing_multiplier, sprint_days=self.monthly_sprint_days)) is not None:
                    snap = {**snap, "daily_pacing": pacing}
                    if pacing.get("soft_capped"):
                        return False, "monthly_daily_pacing_cap", snap
            return True, None, snap
