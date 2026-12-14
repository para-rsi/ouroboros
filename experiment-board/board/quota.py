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
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

POOL_PERSONAL = "personal"
POOL_RSI_API = "rsi_api"
POOL_SUBSCRIPTION = "subscription"
VALID_POOLS = (POOL_PERSONAL, POOL_RSI_API, POOL_SUBSCRIPTION)

ROUTE_PERSONAL_THEN_RSI = "personal_then_rsi"
ROUTE_PERSONAL_THEN_SUBSCRIPTION = "personal_then_subscription"
ROUTE_RSI_ONLY = "rsi_only"
ROUTE_PERSONAL_ONLY = "personal_only"
ROUTE_SUBSCRIPTION_ONLY = "subscription_only"
VALID_ROUTE_MODES = (
    ROUTE_PERSONAL_THEN_RSI,
    ROUTE_PERSONAL_THEN_SUBSCRIPTION,
    ROUTE_RSI_ONLY,
    ROUTE_PERSONAL_ONLY,
    ROUTE_SUBSCRIPTION_ONLY,
)

DEFAULT_PERSONAL_RESERVE_CREDITS = 8000
DEFAULT_PERSONAL_MONTHLY_RESERVE_CREDITS = 150_000
MAX_PERSONAL_RESERVE_CREDITS = 1_050_000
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

_MODEL_ALIASES: Dict[str, str] = {
    "phanrouter-pr-o-6.2-sol": "gpt-6.2-sol",
    "pr-o-6.2-sol": "gpt-6.2-sol",
    "gpt-6.2-sol": "gpt-6.2-sol",
    "gpt-6.2-astra": "gpt-6.2-astra",
    "gpt-6.3-astra": "gpt-6.3-astra",
    "phanrouter-deepseek-v4.1-flash-1017": "deepseek-v4.1-flash-1017",
    "deepseek-v4.1-flash-1017": "deepseek-v4.1-flash-1017",
    "deepseek-v4-1-flash-261017": "deepseek-v4.1-flash-1017",
    "claude-sonnet-5-5": "claude-sonnet-5-5",
    "claude-opus-5-5": "claude-opus-5-5",
    "claude-fable-5-2": "claude-fable-5-2",
}

ROLE_COMPAT_MATRIX: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "director": {
        "gpt-6.3-astra": (ROUTE_SUBSCRIPTION_ONLY,),
        "gpt-6.2-astra": (ROUTE_SUBSCRIPTION_ONLY, ROUTE_PERSONAL_THEN_SUBSCRIPTION, ROUTE_PERSONAL_ONLY),
        "gpt-6.2-sol": (
            ROUTE_PERSONAL_THEN_RSI,
            ROUTE_PERSONAL_THEN_SUBSCRIPTION,
            ROUTE_RSI_ONLY,
            ROUTE_PERSONAL_ONLY,
            ROUTE_SUBSCRIPTION_ONLY,
        ),
        "deepseek-v4.1-flash-1017": (ROUTE_PERSONAL_THEN_RSI, ROUTE_RSI_ONLY, ROUTE_PERSONAL_ONLY),
    },
    "subagent": {
        "gpt-6.2-sol": (
            ROUTE_PERSONAL_THEN_RSI,
            ROUTE_PERSONAL_THEN_SUBSCRIPTION,
            ROUTE_RSI_ONLY,
            ROUTE_PERSONAL_ONLY,
            ROUTE_SUBSCRIPTION_ONLY,
        ),
        "gpt-6.2-astra": (
            ROUTE_PERSONAL_THEN_SUBSCRIPTION,
            ROUTE_SUBSCRIPTION_ONLY,
            ROUTE_PERSONAL_ONLY,
        ),
        "deepseek-v4.1-flash-1017": (
            ROUTE_PERSONAL_THEN_RSI,
            ROUTE_RSI_ONLY,
            ROUTE_PERSONAL_ONLY,
        ),
    },
    "visual_judge": {
        "gpt-6.2-sol": (ROUTE_PERSONAL_THEN_RSI, ROUTE_RSI_ONLY, ROUTE_PERSONAL_ONLY),
        "deepseek-v4.1-flash-1017": (ROUTE_PERSONAL_THEN_RSI, ROUTE_RSI_ONLY, ROUTE_PERSONAL_ONLY),
        "claude-sonnet-5-5": (ROUTE_PERSONAL_ONLY,),
    },
    "alt_worker": {
        "claude-opus-5-5": (ROUTE_PERSONAL_ONLY,),
        "claude-fable-5-2": (ROUTE_PERSONAL_ONLY,),
    },
}

_ROUTE_MODE_POOLS: Dict[str, Tuple[str, ...]] = {
    ROUTE_PERSONAL_THEN_RSI: (POOL_PERSONAL, POOL_RSI_API),
    ROUTE_PERSONAL_THEN_SUBSCRIPTION: (POOL_PERSONAL, POOL_SUBSCRIPTION),
    ROUTE_RSI_ONLY: (POOL_RSI_API,),
    ROUTE_PERSONAL_ONLY: (POOL_PERSONAL,),
    ROUTE_SUBSCRIPTION_ONLY: (POOL_SUBSCRIPTION,),
}

_FORBIDDEN_AGY_TOKENS = ("antigravity", "agy")


def reject_agy_identifier(value: Optional[str], ctx: str = "routing") -> None:
    """Fail-closed guard ensuring AGY/Antigravity NEVER enters Gen 2 live runs."""
    raw = str(value or "").strip().lower()
    if not raw:
        return
    if any(
        raw == tok
        or raw.startswith(f"{tok}-")
        or raw.startswith(f"{tok}_")
        or raw.startswith(f"{tok}/")
        or f"-{tok}" in raw
        or f"_{tok}" in raw
        or f"/{tok}" in raw
        or "antigravity" in raw
        for tok in _FORBIDDEN_AGY_TOKENS
    ):
        raise ValueError(f"agy_forbidden_in_gen2: {ctx} rejects AGY/Antigravity identifier {value!r}")


def canonical_model_id(model: Optional[str]) -> str:
    raw = str(model or "").strip()
    if not raw:
        return ""
    reject_agy_identifier(raw, "model")
    return _MODEL_ALIASES.get(raw.lower(), raw)


def allowed_route_modes(role: str, model: str) -> Tuple[str, ...]:
    canon = canonical_model_id(model)
    role_map = ROLE_COMPAT_MATRIX.get(str(role or "").strip().lower())
    if not role_map:
        return ()
    return role_map.get(canon, ())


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
    model_map = POOL_MODEL_MAP.get(canon) or {}
    legs: List[Dict[str, str]] = []
    for pool in _ROUTE_MODE_POOLS[mode]:
        up = model_map.get(pool)
        if not up:
            raise ValueError(f"pool_model_unavailable: model={canon!r} unsupported on pool={pool!r}")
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


def _parse_bucket(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    rem = raw.get("remaining_credits") if raw.get("remaining_credits") is not None else raw.get("remaining")
    lim = raw.get("total_credits") if raw.get("total_credits") is not None else raw.get("limit")
    used = raw.get("used_credits") if raw.get("used_credits") is not None else raw.get("used")
    try:
        rem_i = max(0, int(round(float(rem)))) if rem is not None else 0
    except (TypeError, ValueError):
        rem_i = 0
    try:
        lim_i = max(0, int(round(float(lim)))) if lim is not None else rem_i
    except (TypeError, ValueError):
        lim_i = rem_i
    if used is not None:
        try:
            used_i = max(0, int(round(float(used))))
        except (TypeError, ValueError):
            used_i = max(0, lim_i - rem_i)
    else:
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
                state_path.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(prefix=".rsi-pacing-", suffix=".tmp", dir=str(state_path.parent))
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as fh:
                        json.dump(anchor, fh, ensure_ascii=False, indent=2)
                        fh.write("\n")
                    os.chmod(tmp_name, 0o600)
                    os.replace(tmp_name, state_path)
                except Exception:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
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

    def _normalize_ok(self, doc: Dict[str, Any], fetched_at: float) -> Dict[str, Any]:
        env_q = doc.get("environment_quotas") if isinstance(doc.get("environment_quotas"), dict) else {}
        raw_cd = env_q.get("cloud_desktop") if isinstance(env_q.get("cloud_desktop"), dict) else doc.get("cloud_desktop")
        raw_nc = env_q.get("non_cloud") if isinstance(env_q.get("non_cloud"), dict) else doc.get("non_cloud")
        cd = _parse_bucket(raw_cd)
        nc = _parse_bucket(raw_nc)
        tot_rem = (cd["remaining"] if cd else 0) + (nc["remaining"] if nc else 0)
        tot_lim = (cd["limit"] if cd else 0) + (nc["limit"] if nc else 0)
        if doc.get("total_remaining_credits") is not None:
            try:
                tot_rem = max(0, int(round(float(doc["total_remaining_credits"]))))
            except (TypeError, ValueError):
                pass
        raw_tot_lim = doc.get("total_credits") if doc.get("total_credits") is not None else doc.get("total_limit_credits")
        if raw_tot_lim is not None:
            try:
                tot_lim = max(1, int(round(float(raw_tot_lim))))
            except (TypeError, ValueError):
                pass
        used_total = max(0, tot_lim - tot_rem) if tot_lim > 0 else 0
        util_pct = round(min(100.0, max(0.0, (used_total / tot_lim) * 100.0)), 1) if tot_lim > 0 else 0.0
        resets_at = (
            doc.get("resets_at")
            or (cd or {}).get("resets_at")
            or (nc or {}).get("resets_at")
            or None
        )
        raw_wk = doc.get("window_kind")
        wk_candidates = [
            str(x).strip().lower()
            for x in (raw_wk, (cd or {}).get("window_kind"), (nc or {}).get("window_kind"))
            if isinstance(x, str) and x.strip()
        ]
        window_kind = "monthly" if "monthly" in wk_candidates else (wk_candidates[0] if wk_candidates else None)
        def_reserve = default_reserve_for_window(window_kind)
        daily_pacing = _evaluate_monthly_daily_pacing(
            window_kind=window_kind,
            tot_rem=tot_rem,
            used_total=used_total,
            resets_at=str(resets_at) if resets_at else None,
            now=fetched_at,
            state_path=self._pacing_state_path,
            mem_holder=self._mem_pacing_holder,
        )
        return {
            "available": True,
            "window_kind": window_kind,
            "total_remaining_credits": tot_rem,
            "total_credits": tot_lim if tot_lim > 0 else None,
            "total_limit_credits": tot_lim if tot_lim > 0 else None,
            "total_used_credits": used_total,
            "utilization_pct": util_pct,
            "cloud_desktop": cd,
            "non_cloud": nc,
            "resets_at": str(resets_at) if resets_at else None,
            "default_reserve_credits": def_reserve,
            "below_default_reserve": tot_rem <= def_reserve,
            "daily_pacing": daily_pacing,
            "stale": False,
            "fetched_at": round(fetched_at, 3),
            "error": None,
        }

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
            snap = {
                "available": False,
                "window_kind": None,
                "total_remaining_credits": None,
                "total_credits": None,
                "total_limit_credits": None,
                "total_used_credits": None,
                "utilization_pct": None,
                "cloud_desktop": None,
                "non_cloud": None,
                "resets_at": None,
                "default_reserve_credits": DEFAULT_PERSONAL_RESERVE_CREDITS,
                "below_default_reserve": None,
                "daily_pacing": None,
                "stale": False,
                "fetched_at": round(fetched_at, 3),
                "error": err_txt,
            }

        with self._inflight_cond:
            self._cached = dict(snap)
            self._cached_at = fetched_at
            self._inflight = False
            self._inflight_cond.notify_all()
        return {**snap, "cached": False, "age_sec": 0.0}
