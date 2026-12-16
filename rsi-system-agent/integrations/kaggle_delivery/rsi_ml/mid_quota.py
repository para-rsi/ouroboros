"""UTC-day mid-submission quota budget and live remaining checks."""
import time
from datetime import datetime, timezone
from rsi_ml.io import _exc_http_status, _extract_http_body, _field, _is_http_429, _is_transient_net_error, _iter_exc_chain, _net_retry_delays, _retry_net, format_api_error, utc_day_str
_ACTIVE_PHASES = {"staged", "kernel_push", "kernel_wait", "submitted", "score_wait"}
def compute_mid_budget(*, daily_limit, used_today=0, reserve_final=1, is_kernels_only=True, submissions_disabled=False, mid_cap=None, allow_zero_reserve=False):
    daily, used = max(0, int(daily_limit or 0)), max(0, int(used_today or 0))
    res, rem = (max(0, int(0 if reserve_final is None else reserve_final)) if allow_zero_reserve else max(1, int(reserve_final or 1))), max(0, daily - used)
    avail = 0 if submissions_disabled else max(0, rem - res)
    return {"daily_limit": daily, "used_today": used, "remaining_today": rem, "reserve_final": res, "available_for_mid": avail, "max_mid": min(avail, max(0, int(mid_cap))) if mid_cap is not None else avail, "is_kernels_only": bool(is_kernels_only), "submissions_disabled": bool(submissions_disabled), "reason": "submissions_disabled" if submissions_disabled else ("ok" if avail > 0 else "no_mid_quota")}
def _utc_date_from_value(val):
    if isinstance(val, datetime):
        return (val if val.tzinfo else val.replace(tzinfo=timezone.utc)).astimezone(timezone.utc).strftime("%Y-%m-%d")
    if not (s := str(val or "").strip()):
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).astimezone(timezone.utc).strftime("%Y-%m-%d")
    except ValueError:
        return s[:10] if len(s) >= 10 and s[4] == "-" and s[7] == "-" else None
count_utc_today_submissions = lambda subs, today_utc=None: sum(1 for s in (subs or []) if _utc_date_from_value(_field(s, "date", "date_submitted", "dateSubmitted")) == (utc_day_str() if today_utc is None else str(today_utc)[:10]))
def resolve_mid_quota(competition, *, api=None, settings=None, utc_today=None, api_factory=None):
    cfg, now = dict(settings or {}), time.time()
    if "enabled" in cfg and not cfg.get("enabled"):
        return {"status": "disabled", "competition": competition, "max_mid": 0, "reserve_final": int(cfg.get("reserve_final", 1) or 1), "source": "config", "checked_epoch": now}
    res, az = int(cfg.get("reserve_final", 1) if cfg.get("reserve_final") is not None else 1), bool(cfg.get("allow_zero_reserve", False) or cfg.get("reserve_final") == 0)
    if cfg.get("mode") == "fixed":
        if "daily_limit" in cfg:
            return {"status": "ready", "competition": competition, "source": "fixed_daily_limit", "checked_epoch": now, **compute_mid_budget(daily_limit=cfg["daily_limit"], used_today=cfg.get("used_today", 0), reserve_final=res, is_kernels_only=bool(cfg.get("is_kernels_only", True)), submissions_disabled=bool(cfg.get("submissions_disabled", False)), mid_cap=cfg.get("max_mid", cfg.get("mid_cap")), allow_zero_reserve=az)}
        return {"status": "ready", "competition": competition, "max_mid": max(0, int(cfg.get("max_mid", 0))), "reserve_final": res, "is_kernels_only": bool(cfg.get("is_kernels_only", True)), "source": "fixed_max_mid", "checked_epoch": now}
    if api is None:
        from rsi_ml.baseline_sources import host_kaggle_api
        api = api_factory() if callable(api_factory) else host_kaggle_api()
    fn = getattr(api, "competitions_list", None)
    comp = next((c for c in (_retry_net(fn, search=competition) or [] if callable(fn) else []) if (r := str(_field(c, "ref", "slug", "url", default="") or "").rstrip("/")) == competition or r.endswith(f"/{competition}")), None)
    lim, subs, day = (_field(comp, "max_daily_submissions", "maxDailySubmissions") if comp else None), (_retry_net(api.competition_submissions, competition) or []), (utc_day_str() if utc_today is None else str(utc_today)[:10])
    daily, want = (int(lim) if isinstance(lim, (int, float)) and int(lim) > 0 else int(cfg.get("fallback_daily_limit", 5))), set(cfg.get("claim_messages") or ())
    pairs = [(str(_field(s, "description", "message", default="") or ""), _utc_date_from_value(_field(s, "date", "date_submitted", "dateSubmitted"))) for s in subs]
    counted, claim_days = [m for m, sd in pairs if m in want and sd == day], {m: sd for m, sd in pairs if m in want and sd}
    return {"status": "ready", "competition": competition, "source": "live_kaggle_api", "checked_epoch": now, "counted_messages": counted, "claim_days": claim_days, **compute_mid_budget(daily_limit=daily, used_today=count_utc_today_submissions(subs, today_utc=day), reserve_final=res, is_kernels_only=bool(_field(comp, "is_kernels_only", "isKernelsOnly", default=cfg.get("is_kernels_only", False))), submissions_disabled=bool(_field(comp, "submissions_disabled", "submissionsDisabled", default=False)), mid_cap=cfg.get("mid_cap"), allow_zero_reserve=az)}
_owner_for_api = lambda api: str((api.get_config_value(getattr(api, "CONFIG_NAME_USER", "username")) if callable(getattr(api, "get_config_value", None)) else None) or getattr(api, "username", "") or "")
_live_remaining_before_submit = lambda api, comp, fallback_daily_limit=5: ((q := resolve_mid_quota(comp, api=api, settings={"reserve_final": 0, "allow_zero_reserve": True, "fallback_daily_limit": fallback_daily_limit}))["remaining_today"], q)
