"""PhanthyCode quota cache (60s singleflight) and unified 3-pool routing matrix."""

from __future__ import annotations

import contextlib
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.error
import urllib.request

from board.config import atomic_write_json_secure, load_board_contract, parse_iso_epoch, read_json_dict_tolerant

_QR = load_board_contract()["quota_routing"]
POOL_PERSONAL, POOL_RSI_API, POOL_SUBSCRIPTION = "personal", "rsi_api", "subscription"
VALID_POOLS, VALID_ROUTE_MODES = tuple(_QR["valid_pools"]), tuple(_QR["route_modes"])
ROUTE_PERSONAL_THEN_RSI, ROUTE_PERSONAL_THEN_SUBSCRIPTION = "personal_then_rsi", "personal_then_subscription"
ROUTE_RSI_ONLY, ROUTE_PERSONAL_ONLY, ROUTE_SUBSCRIPTION_ONLY = "rsi_only", "personal_only", "subscription_only"
DEFAULT_PERSONAL_RESERVE_CREDITS, DEFAULT_PERSONAL_MONTHLY_RESERVE_CREDITS, MAX_PERSONAL_RESERVE_CREDITS = int(_QR["reserves"]["default_daily_or_unknown"]), int(_QR["reserves"]["default_monthly"]), int(_QR["reserves"]["max_reserve_credits"])
DEFAULT_MONTHLY_DAILY_PACING_ENABLED, DEFAULT_MONTHLY_DAILY_PACING_MULTIPLIER, DEFAULT_MONTHLY_SPRINT_DAYS = True, 1.5, 5
DEFAULT_PHANTHY_PACING_STATE_FILE, _CST_TZ = Path("~/.local/state/rsi-phanthy-pacing.json"), timezone(timedelta(hours=8))
DEFAULT_QUOTA_CACHE_TTL_SEC, DEFAULT_PERSONAL_QUOTA_URL, DEFAULT_PERSONAL_API_KEY_FILE = 60.0, "http://127.0.0.1:8789/v1/quota", Path("~/.config/phanthy-local-api/api-key")
POOL_LABELS = {POOL_PERSONAL: "池 A · 个人 PhanthyCode (8789 积分池)", POOL_RSI_API: "池 B · RSI API 共享网关 (GPU03)", POOL_SUBSCRIPTION: "池 C · Codex 订阅池"}
ROUTE_MODE_LABELS = {ROUTE_PERSONAL_THEN_RSI: "个人池优先 → RSI API 兜底（推荐）", ROUTE_PERSONAL_THEN_SUBSCRIPTION: "个人池优先 → 订阅池兜底", ROUTE_RSI_ONLY: "仅 RSI API 共享网关", ROUTE_PERSONAL_ONLY: "仅个人 PhanthyCode 池 (8789)", ROUTE_SUBSCRIPTION_ONLY: "仅 Codex 订阅池"}
POOL_MODEL_MAP: Dict[str, Dict[str, str]] = {str(m): {str(p): str(u) for p, u in pm.items()} for m, pm in _QR["pool_model_map"].items()}
_MODEL_ALIASES: Dict[str, str] = {**{m.lower(): m for m in POOL_MODEL_MAP}, **{str(k).lower(): str(v) for k, v in _QR["model_aliases"].items()}}
ROLE_COMPAT_MATRIX: Dict[str, Dict[str, Tuple[str, ...]]] = {str(r): {str(m): tuple(str(x) for x in ms) for m, ms in mm.items()} for r, mm in _QR["role_compat_matrix"].items()}
CUSTOM_MODEL_ALLOWED_ROUTE_MODES: Dict[str, Tuple[str, ...]] = {str(r): tuple(str(x) for x in ms) for r, ms in _QR["custom_model_allowed_route_modes"].items()}
_ROUTE_MODE_POOLS: Dict[str, Tuple[str, ...]] = {str(m): tuple(str(p) for p in ps) for m, ps in _QR["route_mode_pools"].items()}
_AGY_FORBIDDEN_RE = re.compile(str(_QR["agy_forbidden_regex"]), re.IGNORECASE)


def reject_agy_identifier(value: Optional[str], ctx: str = "routing") -> None:
    if (raw := str(value or "").strip()) and _AGY_FORBIDDEN_RE.search(raw):
        raise ValueError(f"agy_forbidden_in_gen2: {ctx} rejects AGY/Antigravity identifier {value!r}")


def canonical_model_id(model: Optional[str]) -> str:
    if not (raw := str(model or "").strip()):
        return ""
    reject_agy_identifier(raw, "model")
    return _MODEL_ALIASES.get(raw.lower(), raw)


MODEL_SPECS = _QR["model_specs"]
DS1214 = "deepseek-v4.1-flash-1214"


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


def allowed_route_modes(role: str, model: str) -> Tuple[str, ...]:
    canon, rmap = canonical_model_id(model), ROLE_COMPAT_MATRIX.get(r := str(role or "").strip().lower())
    return () if (not rmap or not canon) else (rmap[canon] if canon in rmap else (() if canon in POOL_MODEL_MAP else CUSTOM_MODEL_ALLOWED_ROUTE_MODES.get(r, ())))


def resolve_route_legs(role: str, model: str, route_mode: str) -> List[Dict[str, str]]:
    reject_agy_identifier(model, f"{role}.model")
    reject_agy_identifier(route_mode, f"{role}.route_mode")
    r, canon, mode = str(role or "").strip().lower(), canonical_model_id(model), str(route_mode or "").strip()
    if r not in ROLE_COMPAT_MATRIX or mode not in VALID_ROUTE_MODES or mode not in (allowed := allowed_route_modes(r, canon)):
        raise ValueError(f"unsupported_routing_role: {role!r}" if r not in ROLE_COMPAT_MATRIX else (f"unsupported_route_mode: {route_mode!r}" if mode not in VALID_ROUTE_MODES else f"unsupported_role_model_route: role={r!r} model={canon!r} route_mode={mode!r} (allowed={list(allowed)})"))
    mmap, legs = POOL_MODEL_MAP.get(canon), []
    for pool in _ROUTE_MODE_POOLS[mode]:
        if not (up := (mmap.get(pool) if mmap is not None else canon)):
            raise ValueError(f"pool_model_unavailable: model={canon!r} unsupported on pool={pool!r}")
        legs.append({"pool": pool, "upstream_model": up})
    return legs


def default_reserve_for_window(window_kind: Optional[str]) -> int:
    return DEFAULT_PERSONAL_MONTHLY_RESERVE_CREDITS if str(window_kind or "").strip().lower() == "monthly" else DEFAULT_PERSONAL_RESERVE_CREDITS


def export_pool_routing_catalog(*, window_kind: Optional[str] = None) -> Dict[str, Any]:
    wk = str(window_kind or "").strip().lower() or None
    return {"model_specs": MODEL_SPECS, "active_window_kind": wk, "default_reserve_credits": default_reserve_for_window(wk), "daily_default_reserve_credits": DEFAULT_PERSONAL_RESERVE_CREDITS, "monthly_default_reserve_credits": DEFAULT_PERSONAL_MONTHLY_RESERVE_CREDITS, "max_reserve_credits": MAX_PERSONAL_RESERVE_CREDITS, "quota_cache_ttl_sec": DEFAULT_QUOTA_CACHE_TTL_SEC, "monthly_daily_pacing_enabled": DEFAULT_MONTHLY_DAILY_PACING_ENABLED, "monthly_daily_pacing_multiplier": DEFAULT_MONTHLY_DAILY_PACING_MULTIPLIER, "monthly_sprint_days": DEFAULT_MONTHLY_SPRINT_DAYS, "pools": [{"value": p, "label": POOL_LABELS[p]} for p in VALID_POOLS], "route_modes": [{"value": m, "label": ROUTE_MODE_LABELS[m]} for m in VALID_ROUTE_MODES], "route_mode_labels": dict(ROUTE_MODE_LABELS), "pool_model_map": {m: dict(pm) for m, pm in POOL_MODEL_MAP.items()}, "model_aliases": dict(_MODEL_ALIASES), "role_compat": {r: {m: list(ms) for m, ms in mm.items()} for r, mm in ROLE_COMPAT_MATRIX.items()}, "custom_single_pool_modes": {r: list(ms) for r, ms in CUSTOM_MODEL_ALLOWED_ROUTE_MODES.items()}}


def _nonneg_int(val: Any) -> Optional[int]:
    if val is not None and not isinstance(val, bool):
        with contextlib.suppress(TypeError, ValueError):
            return int(round(fv)) if math.isfinite(fv := float(val)) and fv >= 0 else None
    return None


def _parse_bucket(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict) or (rem := _nonneg_int(raw["remaining_credits"] if raw.get("remaining_credits") is not None else raw.get("remaining"))) is None:
        return None
    lim = _nonneg_int(raw["total_credits"] if raw.get("total_credits") is not None else raw.get("limit"))
    lim_i = rem if lim is None else lim
    used = _nonneg_int(raw["used_credits"] if raw.get("used_credits") is not None else raw.get("used"))
    return {"remaining": rem, "limit": lim_i, "used": max(0, lim_i - rem) if used is None else used, "window_kind": raw["window_kind"].strip().lower() if isinstance(raw.get("window_kind"), str) and raw["window_kind"].strip() else None, "resets_at": raw["resets_at"].strip() if isinstance(raw.get("resets_at"), str) and raw["resets_at"].strip() else None}


def _evaluate_monthly_daily_pacing(*, window_kind: Optional[str], tot_rem: int, used_total: int, resets_at: Optional[str], now: float, state_path: Optional[Path] = None, mem_holder: Optional[Dict[str, Any]] = None, enabled: bool = DEFAULT_MONTHLY_DAILY_PACING_ENABLED, multiplier: float = DEFAULT_MONTHLY_DAILY_PACING_MULTIPLIER, sprint_days: int = DEFAULT_MONTHLY_SPRINT_DAYS) -> Optional[Dict[str, Any]]:
    if str(window_kind or "").strip().lower() != "monthly":
        return None
    date_cst, rkey = datetime.fromtimestamp(float(now), _CST_TZ).strftime("%Y-%m-%d"), str(resets_at or "").strip()
    anchor = read_json_dict_tolerant(state_path) if state_path is not None else (mem_holder.get("anchor") if mem_holder else None)
    if not isinstance(anchor, dict) or str(anchor.get("date_cst") or "") != date_cst or str(anchor.get("resets_at") or "") != rkey or anchor.get("day_start_used") is None or anchor.get("day_start_remaining") is None:
        anchor = {"date_cst": date_cst, "resets_at": rkey, "day_start_used": used_total, "day_start_remaining": tot_rem, "locked_at": round(float(now), 3)}
        if state_path is not None:
            with contextlib.suppress(OSError):
                atomic_write_json_secure(state_path, anchor, mode=0o600)
        elif mem_holder is not None:
            mem_holder["anchor"] = dict(anchor)
    d_used, d_rem, resets_ep = max(0, int(anchor["day_start_used"])), max(0, int(anchor["day_start_remaining"])), parse_iso_epoch(resets_at)
    today_spent, days_left = max(0, used_total - d_used), (max(1, math.ceil((resets_ep - float(now)) / 86400.0)) if resets_ep is not None else None)
    in_sprint = bool(days_left is not None and days_left <= int(sprint_days))
    soft_cap = int((d_rem / days_left) * float(multiplier)) if (days_left is not None and not in_sprint) else None
    return {"enabled": bool(enabled), "in_sprint": in_sprint, "sprint_days": int(sprint_days), "multiplier": float(multiplier), "date_cst": date_cst, "days_left": days_left, "day_start_used": d_used, "day_start_remaining": d_rem, "today_spent": today_spent, "daily_soft_cap": soft_cap, "soft_capped": bool(enabled and soft_cap is not None and today_spent >= soft_cap)}


class PhanthyQuotaService:
    def __init__(self, *, quota_url: str = DEFAULT_PERSONAL_QUOTA_URL, api_key_file: Optional[Path] = None, ttl_sec: float = DEFAULT_QUOTA_CACHE_TTL_SEC, timeout_sec: float = 2.0, probe_fn: Optional[Callable[[], Dict[str, Any]]] = None, clock: Callable[[], float] = time.time, pacing_state_path: Optional[Path] = None) -> None:
        self.quota_url, self.api_key_file = str(quota_url or DEFAULT_PERSONAL_QUOTA_URL).strip(), Path(api_key_file or DEFAULT_PERSONAL_API_KEY_FILE).expanduser()
        self.ttl_sec, self.timeout_sec, self._probe_fn, self._clock = max(1.0, float(ttl_sec)), max(0.2, float(timeout_sec)), probe_fn, clock
        self._pacing_state_path = Path(pacing_state_path).expanduser() if pacing_state_path is not None else (DEFAULT_PHANTHY_PACING_STATE_FILE.expanduser() if probe_fn is None else None)
        self._mem_pacing_holder, self._lock = {}, threading.Lock()
        self._inflight_cond, self._inflight, self._cached, self._cached_at = threading.Condition(self._lock), False, None, 0.0

    def _raw_probe(self) -> Dict[str, Any]:
        if self._probe_fn is not None:
            return self._probe_fn()
        key = ""
        with contextlib.suppress(OSError):
            if self.api_key_file.is_file():
                key = next((s for ln in self.api_key_file.read_text(encoding="utf-8", errors="ignore").splitlines() if (s := ln.strip()) and not s.startswith("#")), "")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(urllib.request.Request(self.quota_url, headers={"Accept": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}, method="GET"), timeout=self.timeout_sec) as r:
            doc = json.loads(r.read(65536).decode("utf-8", errors="replace"))
        if not isinstance(doc, dict):
            raise ValueError("invalid_quota_json")
        return doc

    @staticmethod
    def _snap(available: Optional[bool], state: str, fetched_at: float, **extra: Any) -> Dict[str, Any]:
        tot_lim = extra.get("total_credits")
        return {"available": available, "quota_state": state, "window_kind": None, "total_remaining_credits": None, "total_credits": tot_lim, "total_limit_credits": tot_lim, "total_used_credits": None, "utilization_pct": None, "cloud_desktop": None, "non_cloud": None, "buckets": {}, "resets_at": None, "default_reserve_credits": DEFAULT_PERSONAL_RESERVE_CREDITS, "below_default_reserve": None, "daily_pacing": None, "stale": False, "fetched_at": round(fetched_at, 3), "error": None, **extra}

    def _normalize_ok(self, doc: Dict[str, Any], fetched_at: float) -> Dict[str, Any]:
        env_q = doc.get("environment_quotas") if isinstance(doc.get("environment_quotas"), dict) else {}
        items = list(env_q.items()) if env_q else [(k, doc.get(k)) for k in ("cloud_desktop", "non_cloud")]
        buckets, wks, resets = {}, ([doc["window_kind"].strip().lower()] if isinstance(doc.get("window_kind"), str) and doc["window_kind"].strip() else []), []
        for name, raw in items:
            if isinstance(raw, dict):
                if isinstance(raw.get("window_kind"), str) and raw["window_kind"].strip():
                    wks.append(raw["window_kind"].strip().lower())
                if isinstance(raw.get("resets_at"), str) and raw["resets_at"].strip():
                    resets.append(raw["resets_at"].strip())
                if (pb := _parse_bucket(raw)) is not None:
                    buckets[str(name)] = pb
        wk = "monthly" if "monthly" in wks else (wks[0] if wks else None)
        def_res, resets_at = default_reserve_for_window(wk), ((doc["resets_at"].strip() if isinstance(doc.get("resets_at"), str) and doc["resets_at"].strip() else None) or (resets[0] if resets else None))
        tot_rem = sum(b["remaining"] for b in buckets.values()) if buckets else next((v for k in ("total_remaining_credits", "remaining_credits", "remaining") if (v := _nonneg_int(doc.get(k))) is not None), None)
        tot_lim = sum(b["limit"] for b in buckets.values()) if buckets else (tot_rem if (pl := _nonneg_int(next((doc.get(k) for k in ("total_credits", "total_limit_credits", "limit") if doc.get(k) is not None), None))) is None else pl)
        common = {"window_kind": wk, "cloud_desktop": buckets.get("cloud_desktop"), "non_cloud": buckets.get("non_cloud"), "buckets": buckets, "resets_at": resets_at, "default_reserve_credits": def_res}
        if tot_rem is None:
            return self._snap(None, "unknown", fetched_at, error="quota_payload_unknown", **common)
        lim_v = tot_lim if (tot_lim is not None and tot_lim > 0) else 0
        used_v = max(0, lim_v - tot_rem) if lim_v > 0 else 0
        pacing = _evaluate_monthly_daily_pacing(window_kind=wk, tot_rem=tot_rem, used_total=used_v, resets_at=resets_at, now=fetched_at, state_path=self._pacing_state_path, mem_holder=self._mem_pacing_holder)
        return self._snap(True, "ok", fetched_at, total_remaining_credits=tot_rem, total_credits=lim_v if lim_v > 0 else None, total_used_credits=used_v, utilization_pct=round(min(100.0, max(0.0, (used_v / lim_v) * 100.0)), 1) if lim_v > 0 else 0.0, below_default_reserve=tot_rem <= def_res, daily_pacing=pacing, **common)

    def get_snapshot(self, *, force_refresh: bool = False) -> Dict[str, Any]:
        now = self._clock()
        with self._inflight_cond:
            if not force_refresh and self._cached is not None and (now - self._cached_at) < self.ttl_sec:
                return {**self._cached, "cached": True, "age_sec": max(0.0, round(now - self._cached_at, 1))}
            while self._inflight:
                self._inflight_cond.wait(timeout=self.timeout_sec + 1.0)
                now = self._clock()
                if self._cached is not None and (now - self._cached_at) < self.ttl_sec:
                    return {**self._cached, "cached": True, "age_sec": max(0.0, round(now - self._cached_at, 1))}
            self._inflight = True
        fetched_at = self._clock()
        try:
            snap = self._normalize_ok(self._raw_probe(), fetched_at)
        except Exception as exc:
            snap = self._snap(False, "error", fetched_at, error=f"http_{exc.code}" if isinstance(exc, urllib.error.HTTPError) else (f"unreachable:{type(exc).__name__}" if isinstance(exc, (urllib.error.URLError, TimeoutError, OSError)) else f"probe_error:{type(exc).__name__}"))
        with self._inflight_cond:
            self._cached, self._cached_at, self._inflight = dict(snap), fetched_at, False
            self._inflight_cond.notify_all()
        return {**snap, "cached": False, "age_sec": 0.0}
