"""PhanthyCode quota cache (60s singleflight, monthly/daily compatible) and unified 3-pool routing matrix for 24020 Board.

Strictly synced with `gen2_thin.quota_routing`:
- Pool A (`personal`): 127.0.0.1:8789 free credits (monthly 1,050,000 = 900k cloud_desktop + 150k non_cloud, or daily 35,000 = 30k + 5k)
- Pool B (`rsi_api`): GPU03 shared gateway (`phanrouter-*`, address resolved from host secrets env)
- Pool C (`subscription`): Codex subscription pool (Director + compatible Subagents)
- AGY / Antigravity is strictly forbidden in Gen 2 live runs.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from board.contract import load_board_contract
from board.io_utils import atomic_write_json_secure

_CONTRACT_QR = load_board_contract()["quota_routing"]

POOL_PERSONAL = "personal"
POOL_RSI_API = "rsi_api"
POOL_SUBSCRIPTION = "subscription"
VALID_POOLS = tuple(_CONTRACT_QR["valid_pools"])

ROUTE_PERSONAL_THEN_RSI = "personal_then_rsi"
ROUTE_PERSONAL_THEN_SUBSCRIPTION = "personal_then_subscription"
ROUTE_RSI_ONLY = "rsi_only"
ROUTE_PERSONAL_ONLY = "personal_only"
ROUTE_SUBSCRIPTION_ONLY = "subscription_only"
VALID_ROUTE_MODES = tuple(_CONTRACT_QR["route_modes"])

DEFAULT_PERSONAL_RESERVE_CREDITS = int(_CONTRACT_QR["reserves"]["default_daily_or_unknown"])
DEFAULT_PERSONAL_MONTHLY_RESERVE_CREDITS = int(_CONTRACT_QR["reserves"]["default_monthly"])
MAX_PERSONAL_RESERVE_CREDITS = int(_CONTRACT_QR["reserves"]["max_reserve_credits"])
DEFAULT_MONTHLY_DAILY_PACING_ENABLED = True
DEFAULT_MONTHLY_DAILY_PACING_MULTIPLIER = 1.5
DEFAULT_MONTHLY_SPRINT_DAYS = 5
DEFAULT_PHANTHY_PACING_STATE_FILE = Path("~/.local/state/rsi-phanthy-pacing.json")
_CST_TZ = timezone(timedelta(hours=8))
DEFAULT_QUOTA_CACHE_TTL_SEC = 60.0
DEFAULT_PERSONAL_QUOTA_URL = "http://127.0.0.1:8789/v1/quota"
DEFAULT_PERSONAL_API_KEY_FILE = Path("~/.config/phanthy-local-api/api-key")

POOL_LABELS: Dict[str, str] = {
    POOL_PERSONAL: "池 A · 个人 PhanthyCode (8789 积分池)",
    POOL_RSI_API: "池 B · RSI API 共享网关 (GPU03)",
    POOL_SUBSCRIPTION: "池 C · Codex 订阅池",
}

ROUTE_MODE_LABELS: Dict[str, str] = {
    ROUTE_PERSONAL_THEN_RSI: "个人池优先 → RSI API 兜底（推荐）",
    ROUTE_PERSONAL_THEN_SUBSCRIPTION: "个人池优先 → 订阅池兜底",
    ROUTE_RSI_ONLY: "仅 RSI API 共享网关",
    ROUTE_PERSONAL_ONLY: "仅个人 PhanthyCode 池 (8789)",
    ROUTE_SUBSCRIPTION_ONLY: "仅 Codex 订阅池",
}

# Canonical model -> per-pool upstream model ID (omitted = unsupported on that pool)
POOL_MODEL_MAP: Dict[str, Dict[str, str]] = {
    str(model): {str(pool): str(up) for pool, up in pmap.items()}
    for model, pmap in _CONTRACT_QR["pool_model_map"].items()
}

_MODEL_ALIASES: Dict[str, str] = {
    **{str(m).lower(): str(m) for m in POOL_MODEL_MAP.keys()},
    **{str(k).lower(): str(v) for k, v in _CONTRACT_QR["model_aliases"].items()},
}

ROLE_COMPAT_MATRIX: Dict[str, Dict[str, Tuple[str, ...]]] = {
    str(role): {str(model): tuple(str(m) for m in modes) for model, modes in mmap.items()}
    for role, mmap in _CONTRACT_QR["role_compat_matrix"].items()
}

CUSTOM_MODEL_ALLOWED_ROUTE_MODES: Dict[str, Tuple[str, ...]] = {
    str(role): tuple(str(m) for m in modes)
    for role, modes in _CONTRACT_QR["custom_model_allowed_route_modes"].items()
}

_ROUTE_MODE_POOLS: Dict[str, Tuple[str, ...]] = {
    str(mode): tuple(str(p) for p in pools)
    for mode, pools in _CONTRACT_QR["route_mode_pools"].items()
}

_AGY_FORBIDDEN_RE = re.compile(str(_CONTRACT_QR["agy_forbidden_regex"]), re.IGNORECASE)


def reject_agy_identifier(value: Optional[str], ctx: str = "routing") -> None:
    """Fail-closed guard ensuring AGY/Antigravity NEVER enters Gen 2 live runs."""
    raw = str(value or "").strip()
    if not raw:
        return
    if _AGY_FORBIDDEN_RE.search(raw):
        raise ValueError(f"agy_forbidden_in_gen2: {ctx} rejects AGY/Antigravity identifier {value!r}")


def canonical_model_id(model: Optional[str]) -> str:
    raw = str(model or "").strip()
    if not raw:
        return ""
    reject_agy_identifier(raw, "model")
    return _MODEL_ALIASES.get(raw.lower(), raw)


def allowed_route_modes(role: str, model: str) -> Tuple[str, ...]:
    canon = canonical_model_id(model)
    r = str(role or "").strip().lower()
    role_map = ROLE_COMPAT_MATRIX.get(r)
    if not role_map or not canon:
        return ()
    if canon in role_map:
        return role_map[canon]
    if canon in POOL_MODEL_MAP:
        # Known model explicitly excluded from this role
        return ()
    # Custom model: only single-pool modes explicitly allowed by execution contract (never alt_worker)
    return CUSTOM_MODEL_ALLOWED_ROUTE_MODES.get(r, ())


def resolve_route_legs(role: str, model: str, route_mode: str) -> List[Dict[str, str]]:
    reject_agy_identifier(model, f"{role}.model")
    reject_agy_identifier(route_mode, f"{role}.route_mode")
    r = str(role or "").strip().lower()
    canon = canonical_model_id(model)
    mode = str(route_mode or "").strip()
    if r not in ROLE_COMPAT_MATRIX:
        raise ValueError(f"unsupported_routing_role: {role!r}")
    if mode not in VALID_ROUTE_MODES:
        raise ValueError(f"unsupported_route_mode: {route_mode!r}")
    allowed = allowed_route_modes(r, canon)
    if mode not in allowed:
        raise ValueError(
            f"unsupported_role_model_route: role={r!r} model={canon!r} route_mode={mode!r} "
            f"(allowed={list(allowed)})"
        )
    model_map = POOL_MODEL_MAP.get(canon)
    legs: List[Dict[str, str]] = []
    for pool in _ROUTE_MODE_POOLS[mode]:
        if model_map is not None:
            up = model_map.get(pool)
            if not up:
                raise ValueError(f"pool_model_unavailable: model={canon!r} unsupported on pool={pool!r}")
        else:
            # Custom model validated against CUSTOM_MODEL_ALLOWED_ROUTE_MODES (single-pool rsi_only/personal_only)
            up = canon
        legs.append({"pool": pool, "upstream_model": up})
    return legs


def default_reserve_for_window(window_kind: Optional[str]) -> int:
    """Return default hard reserve floor: 150,000 for monthly pools, 8,000 for daily/unknown pools."""
    return (
        DEFAULT_PERSONAL_MONTHLY_RESERVE_CREDITS
        if str(window_kind or "").strip().lower() == "monthly"
        else DEFAULT_PERSONAL_RESERVE_CREDITS
    )


def export_pool_routing_catalog(*, window_kind: Optional[str] = None) -> Dict[str, Any]:
    """Return JSON-serializable routing catalog for 24020 frontend & preflight UI."""
    norm_wk = str(window_kind or "").strip().lower() or None
    def_res = default_reserve_for_window(norm_wk)
    return {
        "active_window_kind": norm_wk,
        "default_reserve_credits": def_res,
        "daily_default_reserve_credits": DEFAULT_PERSONAL_RESERVE_CREDITS,
        "monthly_default_reserve_credits": DEFAULT_PERSONAL_MONTHLY_RESERVE_CREDITS,
        "max_reserve_credits": MAX_PERSONAL_RESERVE_CREDITS,
        "quota_cache_ttl_sec": DEFAULT_QUOTA_CACHE_TTL_SEC,
        "monthly_daily_pacing_enabled": DEFAULT_MONTHLY_DAILY_PACING_ENABLED,
        "monthly_daily_pacing_multiplier": DEFAULT_MONTHLY_DAILY_PACING_MULTIPLIER,
        "monthly_sprint_days": DEFAULT_MONTHLY_SPRINT_DAYS,
        "pools": [{"value": p, "label": POOL_LABELS[p]} for p in VALID_POOLS],
        "route_modes": [{"value": m, "label": ROUTE_MODE_LABELS[m]} for m in VALID_ROUTE_MODES],
        "route_mode_labels": dict(ROUTE_MODE_LABELS),
        "pool_model_map": {m: dict(pm) for m, pm in POOL_MODEL_MAP.items()},
        "model_aliases": dict(_MODEL_ALIASES),
        "role_compat": {
            role: {model: list(modes) for model, modes in mmap.items()}
            for role, mmap in ROLE_COMPAT_MATRIX.items()
        },
        "custom_single_pool_modes": {
            role: list(modes) for role, modes in CUSTOM_MODEL_ALLOWED_ROUTE_MODES.items()
        },
    }


def _read_api_key_safe(key_file: Optional[Path]) -> str:
    if key_file is None:
        return ""
    try:
        p = Path(key_file).expanduser()
        if not p.is_file():
            return ""
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                return s
    except OSError:
        return ""
    return ""


def _parse_iso_epoch(raw: Any) -> Optional[float]:
    if not isinstance(raw, str) or not raw.strip():
        return None
    txt = raw.strip()
    if txt.endswith("Z"):
        txt = txt[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(txt)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _parse_nonneg_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv) or fv < 0:
        return None
    return int(round(fv))


def _parse_bucket(raw: Any) -> Optional[Dict[str, Any]]:
    """Parse one quota bucket. Returns None if bucket has no valid numeric remaining credits."""
    if not isinstance(raw, dict):
        return None
    rem = raw.get("remaining_credits") if raw.get("remaining_credits") is not None else raw.get("remaining")
    rem_i = _parse_nonneg_int(rem)
    if rem_i is None:
        return None
    lim = raw.get("total_credits") if raw.get("total_credits") is not None else raw.get("limit")
    lim_i = _parse_nonneg_int(lim)
    if lim_i is None:
        lim_i = rem_i
    used = raw.get("used_credits") if raw.get("used_credits") is not None else raw.get("used")
    used_i = _parse_nonneg_int(used)
    if used_i is None:
        used_i = max(0, lim_i - rem_i)
    wk_raw = raw.get("window_kind")
    wk = str(wk_raw).strip().lower() if isinstance(wk_raw, str) and wk_raw.strip() else None
    r_at = str(raw["resets_at"]).strip() if isinstance(raw.get("resets_at"), str) and raw["resets_at"].strip() else None
    return {
        "remaining": rem_i,
        "limit": lim_i,
        "used": used_i,
        "window_kind": wk,
        "resets_at": r_at,
    }


def _evaluate_monthly_daily_pacing(
    *,
    window_kind: Optional[str],
    tot_rem: int,
    used_total: int,
    resets_at: Optional[str],
    now: float,
    state_path: Optional[Path] = None,
    mem_holder: Optional[Dict[str, Any]] = None,
    enabled: bool = DEFAULT_MONTHLY_DAILY_PACING_ENABLED,
    multiplier: float = DEFAULT_MONTHLY_DAILY_PACING_MULTIPLIER,
    sprint_days: int = DEFAULT_MONTHLY_SPRINT_DAYS,
) -> Optional[Dict[str, Any]]:
    if str(window_kind or "").strip().lower() != "monthly":
        return None
    date_cst = datetime.fromtimestamp(float(now), _CST_TZ).strftime("%Y-%m-%d")
    resets_key = str(resets_at or "").strip()
    anchor: Optional[Dict[str, Any]] = None
    if state_path is not None:
        try:
            if state_path.is_file():
                doc = json.loads(state_path.read_text(encoding="utf-8"))
                if isinstance(doc, dict):
                    anchor = doc
        except (OSError, ValueError, TypeError):
            anchor = None
    elif mem_holder is not None and isinstance(mem_holder.get("anchor"), dict):
        anchor = mem_holder["anchor"]

    if (
        not isinstance(anchor, dict)
        or str(anchor.get("date_cst") or "") != date_cst
        or str(anchor.get("resets_at") or "") != resets_key
        or anchor.get("day_start_used") is None
        or anchor.get("day_start_remaining") is None
    ):
        anchor = {
            "date_cst": date_cst,
            "resets_at": resets_key,
            "day_start_used": used_total,
            "day_start_remaining": tot_rem,
            "locked_at": round(float(now), 3),
        }
        if state_path is not None:
            try:
                atomic_write_json_secure(state_path, anchor, mode=0o600)
            except OSError:
                pass
        elif mem_holder is not None:
            mem_holder["anchor"] = dict(anchor)

    day_start_used = max(0, int(anchor["day_start_used"]))
    day_start_rem = max(0, int(anchor["day_start_remaining"]))
    today_spent = max(0, used_total - day_start_used)
    resets_ep = _parse_iso_epoch(resets_at)
    days_left = max(1, math.ceil((resets_ep - float(now)) / 86400.0)) if resets_ep is not None else None
    in_sprint = bool(days_left is not None and days_left <= int(sprint_days))
    daily_soft_cap: Optional[int] = None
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
        "days_left": days_left,
        "day_start_used": day_start_used,
        "day_start_remaining": day_start_rem,
        "today_spent": today_spent,
        "daily_soft_cap": daily_soft_cap,
        "soft_capped": soft_capped,
    }


class PhanthyQuotaService:
    """Thread-safe 60s singleflight cache for GET http://127.0.0.1:8789/v1/quota (zero secret echo)."""

    def __init__(
        self,
        *,
        quota_url: str = DEFAULT_PERSONAL_QUOTA_URL,
        api_key_file: Optional[Path] = None,
        ttl_sec: float = DEFAULT_QUOTA_CACHE_TTL_SEC,
        timeout_sec: float = 2.0,
        probe_fn: Optional[Callable[[], Dict[str, Any]]] = None,
        clock: Callable[[], float] = time.time,
        pacing_state_path: Optional[Path] = None,
    ) -> None:
        self.quota_url = str(quota_url or DEFAULT_PERSONAL_QUOTA_URL).strip()
        self.api_key_file = (
            Path(api_key_file).expanduser()
            if api_key_file is not None
            else DEFAULT_PERSONAL_API_KEY_FILE.expanduser()
        )
        self.ttl_sec = max(1.0, float(ttl_sec))
        self.timeout_sec = max(0.2, float(timeout_sec))
        self._probe_fn = probe_fn
        self._clock = clock
        if pacing_state_path is not None:
            self._pacing_state_path: Optional[Path] = Path(pacing_state_path).expanduser()
        elif probe_fn is None:
            self._pacing_state_path = DEFAULT_PHANTHY_PACING_STATE_FILE.expanduser()
        else:
            self._pacing_state_path = None
        self._mem_pacing_holder: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self._inflight_cond = threading.Condition(self._lock)
        self._inflight = False
        self._cached: Optional[Dict[str, Any]] = None
        self._cached_at: float = 0.0

    def _raw_probe(self) -> Dict[str, Any]:
        if self._probe_fn is not None:
            return self._probe_fn()
        api_key = _read_api_key_safe(self.api_key_file)
        headers = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(self.quota_url, headers=headers, method="GET")
        with opener.open(req, timeout=self.timeout_sec) as resp:
            raw = resp.read(65536).decode("utf-8", errors="replace")
        doc = json.loads(raw)
        if not isinstance(doc, dict):
            raise ValueError("invalid_quota_json")
        return doc

    @staticmethod
    def _build_snapshot(
        available: Optional[bool],
        quota_state: str,
        fetched_at: float,
        **extra: Any,
    ) -> Dict[str, Any]:
        tot_lim = extra.get("total_credits")
        return {
            "available": available,
            "quota_state": quota_state,
            "window_kind": None,
            "total_remaining_credits": None,
            "total_credits": tot_lim,
            "total_limit_credits": tot_lim,
            "total_used_credits": None,
            "utilization_pct": None,
            "cloud_desktop": None,
            "non_cloud": None,
            "buckets": {},
            "resets_at": None,
            "default_reserve_credits": DEFAULT_PERSONAL_RESERVE_CREDITS,
            "below_default_reserve": None,
            "daily_pacing": None,
            "stale": False,
            "fetched_at": round(fetched_at, 3),
            "error": None,
            **extra,
        }

    def _normalize_ok(self, doc: Dict[str, Any], fetched_at: float) -> Dict[str, Any]:
        env_q = doc.get("environment_quotas") if isinstance(doc.get("environment_quotas"), dict) else {}
        valid_buckets: Dict[str, Dict[str, Any]] = {}
        all_bucket_wks: List[str] = []
        all_bucket_resets: List[str] = []

        raw_bucket_items = (
            [(str(k), v) for k, v in env_q.items()]
            if env_q
            else [(k, doc.get(k)) for k in ("cloud_desktop", "non_cloud")]
        )
        for bname, braw in raw_bucket_items:
            if isinstance(braw, dict):
                bwk = braw.get("window_kind")
                if isinstance(bwk, str) and bwk.strip():
                    all_bucket_wks.append(bwk.strip().lower())
                brat = braw.get("resets_at")
                if isinstance(brat, str) and brat.strip():
                    all_bucket_resets.append(brat.strip())
                parsed_b = _parse_bucket(braw)
                if parsed_b is not None:
                    valid_buckets[bname] = parsed_b

        cd = valid_buckets.get("cloud_desktop")
        nc = valid_buckets.get("non_cloud")

        raw_wk = doc.get("window_kind")
        wk_candidates: List[str] = []
        if isinstance(raw_wk, str) and raw_wk.strip():
            wk_candidates.append(raw_wk.strip().lower())
        wk_candidates.extend(all_bucket_wks)
        # Conflict policy: monthly wins; otherwise first present window_kind or None
        window_kind = "monthly" if "monthly" in wk_candidates else (wk_candidates[0] if wk_candidates else None)
        def_reserve = default_reserve_for_window(window_kind)

        resets_at = (
            (str(doc["resets_at"]).strip() if isinstance(doc.get("resets_at"), str) and doc["resets_at"].strip() else None)
            or (all_bucket_resets[0] if all_bucket_resets else None)
        )

        # Strict precedence (no double counting):
        # 1) valid buckets sum  2) top-level total_remaining_credits  3) top-level remaining_credits / remaining
        tot_rem: Optional[int] = None
        tot_lim: Optional[int] = None
        if valid_buckets:
            tot_rem = sum(b["remaining"] for b in valid_buckets.values())
            tot_lim = sum(b["limit"] for b in valid_buckets.values())
        else:
            top_tot_rem = _parse_nonneg_int(doc.get("total_remaining_credits"))
            top_rem = (
                _parse_nonneg_int(doc.get("remaining_credits"))
                if doc.get("remaining_credits") is not None
                else _parse_nonneg_int(doc.get("remaining"))
            )
            if top_tot_rem is not None:
                tot_rem = top_tot_rem
            elif top_rem is not None:
                tot_rem = top_rem

            if tot_rem is not None:
                raw_tot_lim = (
                    doc.get("total_credits")
                    if doc.get("total_credits") is not None
                    else (
                        doc.get("total_limit_credits")
                        if doc.get("total_limit_credits") is not None
                        else doc.get("limit")
                    )
                )
                parsed_lim = _parse_nonneg_int(raw_tot_lim)
                tot_lim = parsed_lim if parsed_lim is not None else tot_rem

        # Missing valid numeric credits (e.g. {} or empty buckets) -> available=None (unknown for display, rejected for auth)
        if tot_rem is None:
            return self._build_snapshot(
                available=None,
                quota_state="unknown",
                fetched_at=fetched_at,
                window_kind=window_kind,
                cloud_desktop=cd,
                non_cloud=nc,
                buckets=valid_buckets,
                resets_at=resets_at,
                default_reserve_credits=def_reserve,
                error="quota_payload_unknown",
            )

        tot_lim_val = tot_lim if (tot_lim is not None and tot_lim > 0) else 0
        used_total = max(0, tot_lim_val - tot_rem) if tot_lim_val > 0 else 0
        util_pct = round(min(100.0, max(0.0, (used_total / tot_lim_val) * 100.0)), 1) if tot_lim_val > 0 else 0.0
        daily_pacing = _evaluate_monthly_daily_pacing(
            window_kind=window_kind,
            tot_rem=tot_rem,
            used_total=used_total,
            resets_at=resets_at,
            now=fetched_at,
            state_path=self._pacing_state_path,
            mem_holder=self._mem_pacing_holder,
        )
        return self._build_snapshot(
            available=True,
            quota_state="ok",
            fetched_at=fetched_at,
            window_kind=window_kind,
            total_remaining_credits=tot_rem,
            total_credits=tot_lim_val if tot_lim_val > 0 else None,
            total_used_credits=used_total,
            utilization_pct=util_pct,
            cloud_desktop=cd,
            non_cloud=nc,
            buckets=valid_buckets,
            resets_at=resets_at,
            default_reserve_credits=def_reserve,
            below_default_reserve=tot_rem <= def_reserve,
            daily_pacing=daily_pacing,
        )

    def get_snapshot(self, *, force_refresh: bool = False) -> Dict[str, Any]:
        """Return cached or freshly probed Phanthy quota snapshot (singleflight across threads)."""
        now = self._clock()
        with self._inflight_cond:
            if (
                not force_refresh
                and self._cached is not None
                and (now - self._cached_at) < self.ttl_sec
            ):
                age = max(0.0, round(now - self._cached_at, 1))
                return {**self._cached, "cached": True, "age_sec": age}
            while self._inflight:
                self._inflight_cond.wait(timeout=self.timeout_sec + 1.0)
                now = self._clock()
                if self._cached is not None and (now - self._cached_at) < self.ttl_sec:
                    age = max(0.0, round(now - self._cached_at, 1))
                    return {**self._cached, "cached": True, "age_sec": age}
            self._inflight = True

        snap: Dict[str, Any]
        fetched_at = self._clock()
        try:
            doc = self._raw_probe()
            snap = self._normalize_ok(doc, fetched_at)
        except Exception as exc:
            err_name = type(exc).__name__
            if isinstance(exc, urllib.error.HTTPError):
                err_txt = f"http_{exc.code}"
            elif isinstance(exc, (urllib.error.URLError, TimeoutError, OSError)):
                err_txt = f"unreachable:{err_name}"
            else:
                err_txt = f"probe_error:{err_name}"
            snap = self._build_snapshot(
                available=False,
                quota_state="error",
                fetched_at=fetched_at,
                error=err_txt,
            )

        with self._inflight_cond:
            self._cached = dict(snap)
            self._cached_at = fetched_at
            self._inflight = False
            self._inflight_cond.notify_all()
        return {**snap, "cached": False, "age_sec": 0.0}
