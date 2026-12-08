"""Read-only competition benchmark store: My Public LB, Open-Source Best, Public LB #1.

Fully automatic, strictly read-only, zero external dependencies (Python stdlib only):
1. Live Kaggle REST API v1 (using ~/.kaggle/access_token or kaggle.json in memory only,
   never logged/cached/exposed) to automatically refresh:
   - My submissions & best Public LB score
   - Live Public Leaderboard CSV (Top-1, Top-10, total_teams, exact rank)
2. Live Kaggle public Code-list RPC (kernels.KernelsService/ListKernels) to automatically
   refresh Open-Source Best public notebook scores.
3. Live RSI mid_submissions / SUBMISSION_RECEIPTS merged on top for instant mid-run updates.
4. Local portfolio snapshots (KAGGLE_PORTFOLIO_TARGETS.html / KAGGLE_PORTFOLIO_DATA.json)
   and local PUBLIC_SCOPING_MANIFEST.json kept as zero-latency warm fallback.
"""

from __future__ import annotations

import base64
import csv
import http.client
import http.cookiejar
import io
import json
import math
import os
import re
import ssl
import statistics
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import unquote
from urllib.request import HTTPCookieProcessor, ProxyHandler, Request, build_opener

KAGGLE_BASE = "https://www.kaggle.com"
EGGUO_BASE = "https://kaggle.egguo.com"

_SLUG_ALIASES: Dict[str, str] = {
    "enveda": "enveda-CASMI26-molecule-id-mass-spectra",
    "gemma4": "gemma-4-developer-agent",
    "climx": "climx-main-track",
    "eeg-mi": "low-cost-motor-imagery-decoding-for-rehab-cross-subject",
    "smart-buildings": "neurips-2026-smart-buildings",
    "quantum": "google-verifiable-quantum-circuit-compilation",
    "squares": "squares-in-squares",
    "3lc": "the-3lc-low-light-detection-challenge",
    "memecoins": "memecoins-pump-or-dump",
}

_NON_KAGGLE_SLUGS = {"unknown", "archive", "phase1", "phase2", "rsi"}
_CST_TZ = timezone(timedelta(hours=8))
_TYPE_A_DETERMINISTIC_SLUGS = frozenset(
    {
        "squares-in-squares",
        "santa-2026",
        "google-verifiable-quantum-circuit-compilation",
        "one-dollar",
    }
)

# Group 1: User's primary leaderboard competitions (exact 13-competition board)
PRIMARY_BOARD_ORDER: Tuple[str, ...] = (
    "obscura",
    "gemma-4-developer-agent",
    "memecoins-pump-or-dump",
    "soil-grain-size-from-photos",
    "one-dollar",
    "enveda-CASMI26-molecule-id-mass-spectra",
    "climx-main-track",
    "name-that-llm",
    "neurips-2026-smart-buildings",
    "google-verifiable-quantum-circuit-compilation",
    "low-cost-motor-imagery-decoding-for-rehab-cross-subject",
    "low-cost-motor-imagery-decoding-for-rehab",
    "squares-in-squares",
)
PRIMARY_BOARD_SLUGS = set(PRIMARY_BOARD_ORDER)
_PRIMARY_BOARD_INDEX = {slug: idx for idx, slug in enumerate(PRIMARY_BOARD_ORDER)}

# Curated Competition Cohorts (non-destructive overlay; never mutates PRIMARY_BOARD_ORDER or standings groups)
DEC2026_MEDAL_POOL_ID = "dec2026_medal_pool"

CURATED_GROUPS: Tuple[Dict[str, Any], ...] = (
    {
        "id": DEC2026_MEDAL_POOL_ID,
        "name": "2026-12 精选奖牌新题库",
        "short_name": "精选奖牌新题库 (5+1)",
        "subtitle": "5 道全站正式奖牌活榜 + 1 道 $400K 特种备选（非奖牌独立隔离）",
        "catalog_date": "2026-12-03",
        "items": (
            {
                "competition": "generalist-gaming-agent",
                "title": "Generalist Gaming Agent",
                "category": "Research",
                "reward": "50,000 Usd",
                "prize_usd": 50000,
                "awards_points": True,
                "tier": "medal",
                "tier_label": "正式奖牌",
                "deadline": "2027-03-01 23:59",
                "merger_deadline": "2027-02-22",
                "team_count_fallback": 1365,
                "max_daily_submissions_fallback": 5,
                "kernels_only": True,
                "direction": "max",
                "metric": "Gaming generalist evaluation",
                "has_numeric_lb_default": True,
                "participation_default": "new",
                "status_badge_entered": "已参赛 · 推进中",
                "status_badge_new": "新引入 · 待侦察/未参赛",
                "closing_soon": False,
                "note": "全站唯一漏掉的真奖牌活榜；窗口最长（88天）、Agentic 游戏、已有公开核 0.360+（Top-1 0.588 / #10 0.420 / #20 0.382）与本地确定性游戏评测尺子。",
            },
            {
                "competition": "google-verifiable-quantum-circuit-compilation",
                "title": "Google Quantum AI - Verifiable Quantum Circuit Compilation",
                "category": "Featured",
                "reward": "150,000 Usd",
                "prize_usd": 150000,
                "awards_points": True,
                "tier": "medal",
                "tier_label": "正式奖牌",
                "deadline": "2027-01-20 23:59",
                "merger_deadline": "2027-01-13",
                "team_count_fallback": 4124,
                "max_daily_submissions_fallback": 5,
                "kernels_only": False,
                "direction": "max",
                "metric": "Google Quantum AI Metric",
                "has_numeric_lb_default": True,
                "participation_default": "entered",
                "status_badge_entered": "已参赛 · 守银冲金",
                "status_badge_new": "待侦察 / 未参赛",
                "closing_soon": False,
                "note": "Type A 文件赛；无缝关联现有实盘分数、排名、研究树与轮次，当前主线守银冲金。",
            },
            {
                "competition": "santa-2026",
                "title": "Santa 2026 - The Elf Calculator",
                "category": "Featured",
                "reward": "50,000 Usd",
                "prize_usd": 50000,
                "awards_points": True,
                "tier": "medal",
                "tier_label": "正式奖牌",
                "deadline": "2027-01-28 23:59",
                "merger_deadline": "2027-01-21",
                "team_count_fallback": 4248,
                "max_daily_submissions_fallback": 100,
                "kernels_only": False,
                "direction": "min",
                "metric": "Santa 2026 Metric",
                "has_numeric_lb_default": True,
                "participation_default": "entered",
                "status_badge_entered": "已参赛 · 补铜冲银",
                "status_badge_new": "待侦察 / 未参赛",
                "closing_soon": False,
                "note": "Type A 文件赛；日限 100/天，仅主号参赛零合规包袱，当前主线补铜冲银。",
            },
            {
                "competition": "name-that-llm",
                "title": "Name That LLM",
                "category": "Featured",
                "reward": "50,000 Usd",
                "prize_usd": 50000,
                "awards_points": True,
                "tier": "medal",
                "tier_label": "正式奖牌",
                "deadline": "2027-01-14 23:59",
                "merger_deadline": "2027-01-06",
                "team_count_fallback": 7893,
                "max_daily_submissions_fallback": 5,
                "kernels_only": True,
                "direction": "max",
                "metric": "Balanced Accuracy Score",
                "has_numeric_lb_default": True,
                "participation_default": "entered",
                "status_badge_entered": "已参赛 · 补银冲刺",
                "status_badge_new": "待侦察 / 未参赛",
                "closing_soon": False,
                "note": "Type C 代码赛；无缝关联现有实盘监控与多轮树，当前主线补银冲刺。",
            },
            {
                "competition": "enveda-CASMI26-molecule-id-mass-spectra",
                "title": "Enveda CASMI 2026 - Molecule ID From Mass Spectra",
                "category": "Featured",
                "reward": "50,000 Usd",
                "prize_usd": 50000,
                "awards_points": True,
                "tier": "medal",
                "tier_label": "正式奖牌",
                "deadline": "2026-12-14 23:59",
                "merger_deadline": "2026-12-07",
                "team_count_fallback": 6631,
                "max_daily_submissions_fallback": 5,
                "kernels_only": True,
                "direction": "max",
                "metric": "CASMI: Mean Average Precision",
                "has_numeric_lb_default": True,
                "participation_default": "entered",
                "status_badge_entered": "临近收尾 · 12-08 前",
                "status_badge_new": "临近收尾 · 12-08 前",
                "closing_soon": True,
                "note": "Type C 代码赛；合队 12-07、截榜 12-14，12-08 前临近收尾窗口，复用现有实盘监控。",
            },
            {
                "competition": "physical-engineerings-last-exam",
                "title": "Google - Agent Harness on Physical-Engineering's Last Exam",
                "category": "Featured",
                "reward": "400,000 Usd",
                "prize_usd": 400000,
                "awards_points": False,
                "tier": "special_non_medal",
                "tier_label": "$400K 特种 · 非奖牌",
                "deadline": "2027-01-05 23:59",
                "merger_deadline": "2027-01-05",
                "team_count_fallback": 162,
                "max_daily_submissions_fallback": 1,
                "kernels_only": False,
                "direction": "max",
                "metric": "Agent Harness / 确定性校验",
                "has_numeric_lb_default": False,
                "participation_default": "new",
                "status_badge_entered": "已参赛 · 特种备选",
                "status_badge_new": "新引入 · 待侦察/未参赛",
                "closing_soon": False,
                "note": "Google $400K 特种高奖金备选（非奖牌 awards_points=false，严禁混入正式奖牌赛计数）；Agent Harness / 确定性校验，日限 1/天。",
            },
        ),
    },
)

_CURATED_ITEM_BY_SLUG: Dict[str, Dict[str, Any]] = {}
_CURATED_GROUP_IDS_BY_SLUG: Dict[str, List[str]] = {}
for _cg in CURATED_GROUPS:
    _gid = str(_cg["id"])
    for _citem in _cg["items"]:
        _cslug = str(_citem["competition"])
        _CURATED_ITEM_BY_SLUG.setdefault(_cslug, _citem)
        _CURATED_GROUP_IDS_BY_SLUG.setdefault(_cslug, []).append(_gid)

CURATED_SLUGS = frozenset(_CURATED_ITEM_BY_SLUG.keys())
CURATED_NUMERIC_SLUGS = frozenset(
    slug for slug, spec in _CURATED_ITEM_BY_SLUG.items() if spec.get("has_numeric_lb_default", True)
)
_PRIORITY_SYNC_SLUGS = PRIMARY_BOARD_SLUGS | CURATED_NUMERIC_SLUGS


def canonical_comp_slug(slug: str) -> str:
    raw = (slug or "").strip()
    return _SLUG_ALIASES.get(raw.lower(), raw)


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _parse_float(val: Any) -> Optional[float]:
    if _is_finite_num(val):
        return float(val)
    if isinstance(val, str):
        s = val.strip()
        if not s or s.lower() in {"none", "nan", "null", "inf", "-inf"}:
            return None
        try:
            fv = float(s)
            return fv if math.isfinite(fv) else None
        except ValueError:
            return None
    return None


def compute_medal_ranks(
    total_teams: Optional[int],
) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """Return Kaggle Progression (gold_rank, silver_rank, bronze_rank) cutoffs (1-indexed, rounded down).

    Official Kaggle thresholds by team count N:
      0-99:    Gold floor(10%), Silver floor(20%), Bronze floor(40%)
      100-249: Gold Top 10,     Silver floor(20%), Bronze floor(40%)
      250-999: Gold 10+floor(0.2%), Silver Top 50, Bronze Top 100
      1000+:   Gold 10+floor(0.2%), Silver floor(5%), Bronze floor(10%)
    """
    if not isinstance(total_teams, int) or isinstance(total_teams, bool) or total_teams <= 0:
        return None, None, None
    n = total_teams
    if n < 100:
        gold = n // 10
        silver = (n * 20) // 100
        bronze = (n * 40) // 100
    elif n < 250:
        gold = 10
        silver = (n * 20) // 100
        bronze = (n * 40) // 100
    elif n < 1000:
        gold = 10 + (n // 500)
        silver = 50
        bronze = 100
    else:
        gold = 10 + (n // 500)
        silver = (n * 5) // 100
        bronze = (n * 10) // 100

    def _norm(r: int) -> Optional[int]:
        if r < 1:
            return None
        return min(r, n)

    return _norm(gold), _norm(silver), _norm(bronze)


def is_better_score(candidate: Optional[float], current: Optional[float], direction: str) -> bool:
    if not _is_finite_num(candidate):
        return False
    if not _is_finite_num(current):
        return True
    return float(candidate) < float(current) if direction == "min" else float(candidate) > float(current)


def _direction_from_order(order: Optional[str]) -> Optional[str]:
    text = str(order or "").strip().lower()
    if text in {"升序", "min", "lower", "asc"}:
        return "min"
    if text in {"降序", "max", "higher", "desc"}:
        return "max"
    return None


def _is_valid_against_top1(score: float, lb_top1: Optional[float], direction: str) -> bool:
    """Reject stale pre-reset notebook scores that appear impossibly better than live LB #1."""
    if not _is_finite_num(lb_top1):
        return True
    top1 = float(lb_top1)
    if direction == "min":
        return score >= top1 - 1e-6
    return score <= top1 + 1e-6


def _parse_deadline_epoch(deadline_str: Optional[str]) -> Optional[float]:
    if not deadline_str:
        return None
    text = str(deadline_str).strip().replace(" ", "T")
    if not text:
        return None
    try:
        if text.endswith("Z"):
            dt = datetime.fromisoformat(text[:-1] + "+00:00")
        elif re.search(r"[+-]\d\d:?\d\d$", text):
            dt = datetime.fromisoformat(text)
        else:
            dt = datetime.fromisoformat(text).replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _parse_submission_timestamp(raw_date: Any) -> Tuple[Optional[str], Optional[float]]:
    """Parse Kaggle submission ISO UTC timestamp into (YYYY-MM-DD, unix_epoch)."""
    if not raw_date:
        return None, None
    text = str(raw_date).strip()
    if not text:
        return None, None
    iso = text[:-1] + "+00:00" if text.endswith("Z") else text
    for candidate in (iso, iso.split(".")[0] + ("+00:00" if "+" not in iso and "-" not in iso[10:] else "")):
        try:
            dt = datetime.fromisoformat(candidate)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            dt_utc = dt.astimezone(timezone.utc)
            return dt_utc.date().isoformat(), dt_utc.timestamp()
        except ValueError:
            continue
    if len(text) >= 10 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", text[:10]):
        try:
            dt_utc = datetime.fromisoformat(text[:10] + "T00:00:00+00:00")
            return text[:10], dt_utc.timestamp()
        except ValueError:
            return text[:10], None
    return None, None


def _parse_iso_epoch(raw: Any) -> Optional[float]:
    """Parse ISO-8601 / space-separated UTC timestamp string (or numeric epoch) into unix epoch seconds."""
    if _is_finite_num(raw):
        return float(raw)
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    # Python 3.10 fromisoformat only accepts 3 or 6 fractional digits; pad/truncate to 6.
    norm = re.sub(
        r"\.(\d+)(?=(?:[+-]\d\d:?\d\d)?$)",
        lambda m: "." + (m.group(1) + "000000")[:6],
        text,
    )
    for candidate in (norm, text):
        try:
            dt = datetime.fromisoformat(candidate)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).timestamp()
        except ValueError:
            continue
    _, ep = _parse_submission_timestamp(raw)
    return ep


def _compute_submission_quota(
    *,
    now: float,
    daily_limit: Optional[int],
    recent_submissions: Optional[List[Dict[str, Any]]],
    subs_synced_at: Optional[float],
    deadline_str: Optional[str],
    is_past_deadline: bool,
    submissions_disabled: bool,
    num_scored_submissions: Optional[int],
    fallback_used_today: Optional[int],
    fallback_checked_epoch: Optional[float],
    active_mid: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute real-time UTC daily remaining submissions, 7d cadence, and deadline runway."""
    now_utc = datetime.fromtimestamp(now, tz=timezone.utc)
    utc_today = now_utc.date()
    utc_today_str = utc_today.isoformat()
    next_reset_dt = datetime(utc_today.year, utc_today.month, utc_today.day, tzinfo=timezone.utc) + timedelta(days=1)
    reset_in_seconds = max(0.0, round(next_reset_dt.timestamp() - now, 1))

    day_keys = [(utc_today - timedelta(days=offset)).isoformat() for offset in range(6, -1, -1)]
    day_labels = [d[5:] for d in day_keys]
    day_counts: Dict[str, int] = {d: 0 for d in day_keys}

    used_today: Optional[int] = None
    complete_today = 0
    pending_today = 0
    error_today = 0
    last_sub_epoch: Optional[float] = None
    last_sub_status: Optional[str] = None
    source: Optional[str] = None
    recent_out: List[Dict[str, Any]] = []

    if isinstance(recent_submissions, list):
        source = "kaggle_live"
        used_today = 0
        for row in recent_submissions:
            if not isinstance(row, dict):
                continue
            utc_day = str(row.get("utc_day") or "").strip()
            ep = _parse_float(row.get("epoch"))
            if not utc_day and row.get("date"):
                utc_day_p, ep_p = _parse_submission_timestamp(row.get("date"))
                utc_day = utc_day_p or ""
                if ep is None:
                    ep = ep_p
            st = str(row.get("status") or "").strip().lower() or "unknown"
            ps = _parse_float(row.get("public_score"))
            if ep is not None and (last_sub_epoch is None or ep > last_sub_epoch):
                last_sub_epoch = ep
                last_sub_status = st
            if utc_day in day_counts:
                day_counts[utc_day] += 1
            if utc_day == utc_today_str:
                used_today += 1
                if st == "complete":
                    complete_today += 1
                elif st == "pending":
                    pending_today += 1
                elif st in {"error", "failed"}:
                    error_today += 1
            if len(recent_out) < 8:
                recent_out.append(
                    {
                        "date": row.get("date"),
                        "utc_day": utc_day or None,
                        "epoch": ep,
                        "status": st,
                        "public_score": ps,
                    }
                )
    elif isinstance(fallback_used_today, int) and fallback_checked_epoch is not None:
        chk_day = datetime.fromtimestamp(fallback_checked_epoch, tz=timezone.utc).date().isoformat()
        if chk_day == utc_today_str:
            used_today = max(0, fallback_used_today)
            complete_today = used_today
            day_counts[utc_today_str] = used_today
            source = "mid_ledger"
        else:
            # UTC midnight has already rolled over since the ledger snapshot
            used_today = 0
            source = "mid_ledger_rolled"

    # Compute remaining today
    remaining_today: Optional[int] = None
    if is_past_deadline or submissions_disabled:
        remaining_today = 0
    elif isinstance(daily_limit, int) and daily_limit > 0 and isinstance(used_today, int):
        remaining_today = max(0, daily_limit - used_today)

    # Compute future UTC resets before deadline (each UTC 00:00 strictly before deadline grants daily_limit)
    dl_epoch = _parse_deadline_epoch(deadline_str)
    future_utc_days: Optional[int] = None
    total_remaining: Optional[int] = None
    if is_past_deadline or submissions_disabled:
        future_utc_days = 0
        total_remaining = 0
    elif dl_epoch is not None and dl_epoch > now:
        dl_last_sec_utc = datetime.fromtimestamp(dl_epoch - 1.0, tz=timezone.utc).date()
        future_utc_days = max(0, (dl_last_sec_utc - utc_today).days)
        if remaining_today is not None and isinstance(daily_limit, int) and daily_limit > 0:
            total_remaining = remaining_today + future_utc_days * daily_limit

    return {
        "daily_limit": daily_limit,
        "used_today": used_today,
        "remaining_today": remaining_today,
        "complete_today": complete_today,
        "pending_today": pending_today,
        "error_today": error_today,
        "future_utc_days": future_utc_days,
        "total_remaining_until_deadline": total_remaining,
        "num_scored_submissions": num_scored_submissions,
        "submissions_disabled": bool(submissions_disabled),
        "utc_day": utc_today_str,
        "reset_in_seconds": reset_in_seconds,
        "daily_7d": [day_counts[d] for d in day_keys],
        "daily_7d_labels": day_labels,
        "last_sub_epoch": last_sub_epoch,
        "last_sub_status": last_sub_status,
        "recent": recent_out,
        "source": source,
        "synced_at": subs_synced_at,
        "active_mid": active_mid,
    }


def _is_ended_deadline(deadline_str: Optional[str], now: float, grace_days: float = 3.0) -> bool:
    ep = _parse_deadline_epoch(deadline_str)
    if ep is None:
        return False
    return ep < (now - grace_days * 86400.0)


FINAL_SELECTION_WINDOW_SECONDS = 24.0 * 3600.0


def _safe_nonneg_int(val: Any) -> Optional[int]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        iv = int(val)
    except (TypeError, ValueError):
        return None
    return iv if iv >= 0 else None


def evaluate_final_selection_status(
    slug: str,
    *,
    deadline_str: Optional[str],
    now: float,
    has_submissions: bool,
    observed_accounts: Optional[List[str]] = None,
    receipt_dir: Optional[Path] = None,
    primary_owner: str = "zhitaoz",
    num_scored_submissions: Optional[int] = None,
    window_seconds: float = FINAL_SELECTION_WINDOW_SECONDS,
) -> Dict[str, Any]:
    """Evaluate pre-deadline FINAL_SELECTION_RECEIPT.json status for one competition (read-only)."""
    dl_epoch = _parse_deadline_epoch(deadline_str)
    seconds_to_deadline = (dl_epoch - float(now)) if dl_epoch is not None else None
    within_24h = bool(
        seconds_to_deadline is not None and 0.0 < seconds_to_deadline <= float(window_seconds)
    )
    receipt_path = (receipt_dir / slug / "FINAL_SELECTION_RECEIPT.json") if receipt_dir else None
    receipt: Dict[str, Any] = {}
    receipt_exists = False
    receipt_malformed = False
    if receipt_path is not None:
        try:
            if receipt_path.is_file():
                receipt_exists = True
                raw = json.loads(receipt_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    receipt = raw
                else:
                    receipt_malformed = True
        except (OSError, ValueError):
            receipt_malformed = True

    raw_obs = receipt.get("observed_accounts")
    obs_map = raw_obs if isinstance(raw_obs, dict) else {}
    req_seen: Dict[str, str] = {}
    malformed_obs_accounts: set[str] = set()
    for acct in observed_accounts or []:
        name = str(acct or "").strip()
        if name and name.lower() not in req_seen:
            req_seen[name.lower()] = name
    for acct, info in obs_map.items():
        name = str(acct or "").strip()
        if not name:
            continue
        if not isinstance(info, dict):
            req_seen.setdefault(name.lower(), name)
            malformed_obs_accounts.add(name.lower())
            continue
        raw_cnt = info.get("valid_submission_count")
        parsed_cnt = _safe_nonneg_int(raw_cnt)
        if raw_cnt is not None and parsed_cnt is None:
            req_seen.setdefault(name.lower(), name)
            malformed_obs_accounts.add(name.lower())
        elif (parsed_cnt or 0) > 0:
            req_seen.setdefault(name.lower(), name)
    if has_submissions and not req_seen and primary_owner:
        req_seen[primary_owner.lower()] = primary_owner
    required_accounts = list(req_seen.values())

    rec_max_slots = _safe_nonneg_int(receipt.get("max_selections"))
    eff_max_slots: Optional[int] = (
        int(num_scored_submissions)
        if isinstance(num_scored_submissions, int) and not isinstance(num_scored_submissions, bool) and num_scored_submissions > 0
        else (rec_max_slots if rec_max_slots and rec_max_slots > 0 else None)
    )
    slots_known = eff_max_slots is not None
    max_allowed = eff_max_slots if eff_max_slots is not None else 2

    raw_rec_accounts = receipt.get("accounts")
    rec_accounts = raw_rec_accounts if isinstance(raw_rec_accounts, dict) else {}
    if raw_rec_accounts is not None and not isinstance(raw_rec_accounts, dict):
        receipt_malformed = True
    if raw_obs is not None and not isinstance(raw_obs, dict):
        receipt_malformed = True

    confirmed_accounts: List[str] = []
    unconfirmed_accounts: List[str] = []
    issues: List[Dict[str, Any]] = []

    if receipt_malformed and required_accounts:
        issues.append({"account": required_accounts[0], "reason": "receipt_malformed"})

    for acct in required_accounts:
        acct_l = acct.lower()
        obs_info = None
        for ok, ov in obs_map.items():
            if not isinstance(ov, dict):
                continue
            if acct_l in {str(ok).lower(), str(ov.get("owner") or "").lower()}:
                obs_info = ov
                break
        entry = None
        for rk, rv in rec_accounts.items():
            if not isinstance(rv, dict):
                continue
            keys = {
                str(rk).lower(),
                str(rv.get("account") or "").lower(),
                str(rv.get("owner") or "").lower(),
            }
            if acct_l in keys or (obs_info and str(obs_info.get("owner") or "").lower() in keys):
                entry = rv
                break

        acct_issues: List[Dict[str, Any]] = []
        if acct_l in malformed_obs_accounts:
            acct_issues.append(
                {"account": acct, "reason": "malformed_receipt_field", "field": "observed_accounts"}
            )

        if entry is None:
            unconfirmed_accounts.append(acct)
            if receipt_malformed:
                reason = "receipt_malformed"
            elif not receipt_exists:
                reason = "receipt_missing"
            else:
                reason = "account_unconfirmed"
            acct_issues.append({"account": acct, "reason": reason})
            issues.extend(acct_issues)
            continue

        raw_refs = entry.get("confirmed_refs")
        if not isinstance(raw_refs, list):
            acct_issues.append({"account": acct, "reason": "malformed_confirmed_refs"})
            refs: List[str] = []
        else:
            refs = [str(r).strip() for r in raw_refs if r is not None and not isinstance(r, (dict, list)) and str(r).strip()]
            if not refs:
                acct_issues.append({"account": acct, "reason": "empty_refs"})
            elif len(set(refs)) != len(refs):
                acct_issues.append({"account": acct, "reason": "duplicate_ref", "refs": refs})
            elif len(refs) > max_allowed:
                acct_issues.append({"account": acct, "reason": "incomplete_selection", "refs": refs})

        valid_refs_set: Optional[set[str]] = None
        if isinstance(obs_info, dict) and obs_info.get("valid_refs") is not None:
            raw_vrefs = obs_info.get("valid_refs")
            if isinstance(raw_vrefs, list):
                valid_refs_set = {
                    str(r).strip()
                    for r in raw_vrefs
                    if r is not None and not isinstance(r, (dict, list)) and str(r).strip()
                }
            else:
                acct_issues.append({"account": acct, "reason": "malformed_receipt_field", "field": "valid_refs"})

        if valid_refs_set is not None and refs:
            expected_slots = min(max_allowed, len(valid_refs_set)) if slots_known else min(1, len(valid_refs_set))
            if len(refs) < expected_slots:
                acct_issues.append({"account": acct, "reason": "incomplete_selection", "refs": refs})
            bad_refs = [r for r in refs if r not in valid_refs_set]
            if bad_refs:
                acct_issues.append({"account": acct, "reason": "invalid_ref", "refs": bad_refs})

        fp_map: Dict[str, str] = {}
        if isinstance(obs_info, dict) and obs_info.get("ref_fingerprints") is not None:
            if isinstance(obs_info.get("ref_fingerprints"), dict):
                fp_map.update({str(k): str(v) for k, v in obs_info["ref_fingerprints"].items() if v})
            else:
                acct_issues.append({"account": acct, "reason": "malformed_receipt_field", "field": "ref_fingerprints"})
        if entry.get("confirmed_fingerprints") is not None:
            if isinstance(entry.get("confirmed_fingerprints"), dict):
                fp_map.update({str(k): str(v) for k, v in entry["confirmed_fingerprints"].items() if v})
            else:
                acct_issues.append({"account": acct, "reason": "malformed_receipt_field", "field": "confirmed_fingerprints"})

        seen_fps: Dict[str, List[str]] = {}
        for r in refs:
            fp = str(fp_map.get(r) or "").strip()
            if fp:
                seen_fps.setdefault(fp, []).append(r)
        for fp, dup_refs in seen_fps.items():
            if len(dup_refs) >= 2:
                acct_issues.append(
                    {"account": acct, "reason": "duplicate_fingerprint", "fingerprint": fp, "refs": dup_refs}
                )

        if acct_issues:
            unconfirmed_accounts.append(acct)
            issues.extend(acct_issues)
        else:
            confirmed_accounts.append(acct)

    needs_confirmation = bool(within_24h and required_accounts and (unconfirmed_accounts or issues))
    return {
        "within_24h": within_24h,
        "seconds_to_deadline": round(seconds_to_deadline, 1) if seconds_to_deadline is not None else None,
        "receipt_path": str(receipt_path) if receipt_path is not None else None,
        "receipt_exists": receipt_exists,
        "receipt_malformed": receipt_malformed,
        "max_selections": eff_max_slots,
        "selection_slots_known": slots_known,
        "required_accounts": required_accounts,
        "confirmed_accounts": confirmed_accounts,
        "unconfirmed_accounts": unconfirmed_accounts,
        "issues": issues,
        "needs_confirmation": needs_confirmation,
        "submissions_url": f"{KAGGLE_BASE}/competitions/{slug}/submissions",
    }


def _load_kaggle_auth_header() -> Optional[str]:
    """Read local Kaggle API token/key into Authorization header (in-memory only, never persisted)."""
    env_tok = (os.environ.get("KAGGLE_API_TOKEN") or "").strip()
    if env_tok:
        return f"Bearer {env_tok}"

    kaggle_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR") or (Path.home() / ".kaggle"))
    tok_path = kaggle_dir / "access_token"
    try:
        if tok_path.is_file():
            tok = tok_path.read_text(encoding="utf-8").strip()
            if tok:
                return f"Bearer {tok}"
    except OSError:
        pass

    json_path = kaggle_dir / "kaggle.json"
    try:
        if json_path.is_file():
            data = json.loads(json_path.read_text(encoding="utf-8"))
            user = str(data.get("username") or "").strip()
            key = str(data.get("key") or "").strip()
            if user and key:
                b64 = base64.b64encode(f"{user}:{key}".encode("utf-8")).decode("ascii")
                return f"Basic {b64}"
    except (OSError, json.JSONDecodeError, ValueError):
        pass
    return None


_UNSET_POOL_PATH = object()


def _load_kaggle_pool_accounts(
    pool_path: Optional[Path],
    primary_owner: str = "zhitaoz",
) -> List[Dict[str, Any]]:
    """Load enabled Kaggle test-pool accounts with in-memory auth headers; never log or persist tokens."""
    if pool_path is None:
        return []
    try:
        p = Path(pool_path).expanduser()
        if not p.is_file():
            return []
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return []
    if not isinstance(doc, dict) or not isinstance(doc.get("accounts"), list):
        return []

    pri_low = str(primary_owner or "zhitaoz").strip().lower()
    accounts_out: List[Dict[str, Any]] = []
    seen_owners: set[str] = set()
    for idx, acc in enumerate(doc["accounts"]):
        if not isinstance(acc, dict) or acc.get("enabled") is False:
            continue
        owner = str(acc.get("owner") or acc.get("name") or "").strip()
        if not owner or owner.lower() == pri_low or owner.lower() in seen_owners:
            continue
        tf = acc.get("token_file")
        if not tf:
            continue
        try:
            tp = Path(str(tf)).expanduser()
            if not tp.is_file():
                continue
            tok = tp.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if not tok:
            continue
        seen_owners.add(owner.lower())
        raw_excl = acc.get("exclude_competitions") or []
        excl = {str(x).strip().lower() for x in raw_excl if str(x or "").strip()}
        try:
            prio = int(acc.get("priority") if acc.get("priority") is not None else idx + 1)
        except (TypeError, ValueError):
            prio = idx + 1
        accounts_out.append(
            {
                "owner": owner,
                "name": str(acc.get("name") or owner).strip() or owner,
                "priority": prio,
                "auth_header": f"Bearer {tok}",
                "exclude_competitions": excl,
            }
        )
    accounts_out.sort(key=lambda a: (int(a["priority"]), str(a["owner"]).lower()))
    return accounts_out


def _estimate_rank_from_rows(
    rows: List[Dict[str, Any]],
    score: Optional[float],
    direction: str,
) -> Optional[int]:
    """Find expected 1-based LB rank from sorted Leaderboard CSV rows for an unmerged/newer score."""
    if not rows or not _is_finite_num(score):
        return None
    target = float(score)
    for idx, r in enumerate(rows, 1):
        row_sc = _parse_float(r.get("Score"))
        if row_sc is None:
            continue
        if not is_better_score(row_sc, target, direction):
            try:
                return int(str(r.get("Rank") or idx).strip())
            except ValueError:
                return idx
    return len(rows) + 1


_POOL_OWNERSHIP_SCHEMA_VERSION = 2
_OWN_POOL_DESC_PREFIXES: Tuple[str, ...] = (
    "rsi-mid ",
    "gen2-",
    "harvest ",
    "rsi-pb-",
    "rsi-u3",
    "rsi-v3",
)
_FOREIGN_POOL_DESC_MARKERS: Tuple[str, ...] = (
    "[rsi-opt:",
    "[medal-gold:",
    "kaggle-auto:",
    "medal-gpu2",
    "overnight rsi-gpu4",
)


def _is_owned_pool_submission(
    sub: Dict[str, Any],
    owned_refs: Optional[set[str]],
) -> bool:
    """Fail-closed check attributing shared test-pool submissions to Zeng Zhitao only."""
    if owned_refs is None:
        return True
    ref = str(sub.get("ref") or "").strip()
    if ref and ref in owned_refs:
        return True
    dl = str(sub.get("description") or "").strip().lower()
    if any(m in dl for m in _FOREIGN_POOL_DESC_MARKERS):
        return False
    return any(dl.startswith(p) for p in _OWN_POOL_DESC_PREFIXES)


def _collect_refs_from_obj(obj: Any, keys: Tuple[str, ...], out: set[str]) -> None:
    if isinstance(obj, dict):
        for k in keys:
            val = obj.get(k)
            if val is not None and not isinstance(val, bool):
                s = str(val).strip()
                if re.fullmatch(r"\d{6,}", s):
                    out.add(s)
        for v in obj.values():
            _collect_refs_from_obj(v, keys, out)
    elif isinstance(obj, list):
        for v in obj:
            _collect_refs_from_obj(v, keys, out)


def scan_owned_submission_refs(
    roots: List[str],
    *,
    gen2_state_dir: Optional[Path] = None,
    harvest_jobs_path: Optional[Path] = None,
) -> set[str]:
    """Collect Zeng Zhitao's own submission refs from local ledgers, outboxes, and receipts."""
    owned: set[str] = set()

    # 1. Gen 1 MID_LEDGER.json in discovered run dirs
    if roots:
        try:
            from board.discovery import discover_disk_runs

            for rd in discover_disk_runs(list(roots)):
                mp = Path(rd) / "control" / "MID_LEDGER.json"
                try:
                    if not mp.is_file():
                        continue
                    data = json.loads(mp.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError, ValueError):
                    continue
                items = data.get("items") if isinstance(data, dict) else None
                if isinstance(items, dict):
                    for it in items.values():
                        if isinstance(it, dict) and it.get("submission_ref") is not None:
                            s = str(it["submission_ref"]).strip()
                            if re.fullmatch(r"\d{6,}", s):
                                owned.add(s)
        except Exception:
            pass

    # 2. Gen 2 state directory (PUBLIC_LB.json, kaggle-outbox/items/*.json, BOARD_SUMMARY.json)
    if gen2_state_dir is not None:
        try:
            g2 = Path(gen2_state_dir).expanduser()
            if g2.is_dir():
                for pat in ("*/host/PUBLIC_LB.json", "*/kaggle-outbox/items/*.json", "*/BOARD_SUMMARY.json"):
                    for p in g2.glob(pat):
                        try:
                            if not p.is_file() or p.stat().st_size > 500_000:
                                continue
                            data = json.loads(p.read_text(encoding="utf-8"))
                        except (OSError, json.JSONDecodeError, ValueError):
                            continue
                        _collect_refs_from_obj(data, ("submission_ref", "ref"), owned)
        except OSError:
            pass

    # 3. Harvest jobs JSON
    if harvest_jobs_path is not None:
        try:
            hp = Path(harvest_jobs_path).expanduser()
            if hp.is_file():
                data = json.loads(hp.read_text(encoding="utf-8"))
                jobs = data.get("jobs") if isinstance(data, dict) else None
                if isinstance(jobs, dict):
                    for j in jobs.values():
                        if isinstance(j, dict) and j.get("submission_ref") is not None:
                            s = str(j["submission_ref"]).strip()
                            if re.fullmatch(r"\d{6,}", s):
                                owned.add(s)
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    # 4. Shallow manual submit/push receipts under workspace roots (never scrape TREE.md)
    skip_parts = {"venv", ".venv", "archive", "archive-gpu81", "cache", ".cache", "node_modules"}
    for root in roots or []:
        if not root:
            continue
        try:
            rp = Path(root)
            if not rp.is_dir():
                continue
        except OSError:
            continue
        for pat in ("*/*receipt*.json", "*/*/*receipt*.json"):
            try:
                matches = rp.glob(pat)
            except OSError:
                continue
            for p in matches:
                try:
                    if any(part in skip_parts for part in p.parts):
                        continue
                    if not p.is_file() or p.stat().st_size > 200_000:
                        continue
                    data = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError, ValueError):
                    continue
                _collect_refs_from_obj(data, ("submission_ref",), owned)

    return owned


def scan_competition_score_latencies(
    roots: List[str],
    *,
    gen2_state_dir: Optional[Path] = None,
    harvest_jobs_path: Optional[Path] = None,
) -> Dict[str, Dict[str, Any]]:
    """Collect clean, late-writeback-safe submission-to-score latency stats per competition slug."""
    # key: (slug, ref_or_synthetic) -> (priority, wait_s, total_s)
    # Priority order: 3 = modern MID_LEDGER w/ phase_timestamps["scored"], 2 = Gen 2 outbox,
    # 1 = legacy MID_LEDGER w/o phase_timestamps, 0 = live-polled harvest_jobs.
    collected: Dict[Tuple[str, str], Tuple[int, float, float]] = {}
    noref_idx = 0

    def _record(slug: str, ref: str, prio: int, wait_s: float, total_s: Optional[float]) -> None:
        nonlocal noref_idx
        if not slug or not math.isfinite(wait_s) or wait_s < 5.0 or wait_s > 172800.0:
            return
        eff_total = float(total_s) if (total_s is not None and math.isfinite(total_s) and 5.0 <= total_s <= 172800.0) else float(wait_s)
        if ref:
            key = (slug, ref)
        else:
            noref_idx += 1
            key = (slug, f"_noref_{noref_idx}")
        prev = collected.get(key)
        if prev is None or prio > prev[0]:
            collected[key] = (prio, float(wait_s), eff_total)

    # Source 1: Gen 1 MID_LEDGER.json discovered via board.discovery.discover_disk_runs
    if roots:
        try:
            from board.discovery import discover_disk_runs

            for rd in discover_disk_runs(list(roots)):
                rd_path = Path(rd)
                mp = rd_path / "control" / "MID_LEDGER.json"
                try:
                    if not mp.is_file():
                        continue
                    data = json.loads(mp.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError, ValueError):
                    continue
                if not isinstance(data, dict):
                    continue
                top_comp = str(data.get("competition") or "").strip()
                if not top_comp:
                    sp = rd_path / "STATE.json"
                    try:
                        if sp.is_file():
                            sdata = json.loads(sp.read_text(encoding="utf-8"))
                            if isinstance(sdata, dict):
                                top_comp = str(
                                    sdata.get("competition")
                                    or ((sdata.get("config") or {}).get("competition") if isinstance(sdata.get("config"), dict) else "")
                                    or ""
                                ).strip()
                    except (OSError, json.JSONDecodeError, ValueError):
                        pass
                raw_items = data.get("items")
                items_iter = (
                    raw_items.values()
                    if isinstance(raw_items, dict)
                    else (raw_items if isinstance(raw_items, list) else ())
                )
                for it in items_iter:
                    if not isinstance(it, dict):
                        continue
                    ph = str(it.get("phase") or it.get("status") or "").strip().lower()
                    if ph != "scored":
                        continue
                    slug = canonical_comp_slug(str(it.get("competition") or top_comp or ""))
                    if not slug:
                        continue
                    ref = str(it.get("submission_ref") or "").strip()
                    pt = it.get("phase_timestamps") if isinstance(it.get("phase_timestamps"), dict) else {}
                    cr = it.get("created_epoch")
                    up = it.get("updated_epoch")
                    sa = _parse_iso_epoch(it.get("scored_at"))

                    if pt:
                        # Case A: modern MID_LEDGER with explicit phase_timestamps["scored"]
                        if _is_finite_num(pt.get("scored")):
                            end_ts = float(pt["scored"])
                            if _is_finite_num(pt.get("score_wait")):
                                start_raw: Any = pt.get("score_wait")
                            elif _is_finite_num(it.get("score_wait_started_epoch")):
                                start_raw = it.get("score_wait_started_epoch")
                            elif _is_finite_num(pt.get("submit_pending")):
                                start_raw = pt.get("submit_pending")
                            else:
                                start_raw = cr
                            if _is_finite_num(start_raw) and end_ts > float(start_raw):
                                wait_s = end_ts - float(start_raw)
                                total_s = (end_ts - float(cr)) if (_is_finite_num(cr) and end_ts > float(cr)) else wait_s
                                _record(slug, ref, 3, wait_s, total_s)
                        # Case B: non-empty phase_timestamps WITHOUT "scored" -> skip stalled/late-writeback records
                        continue

                    # Case C: legacy MID_LEDGER without phase_timestamps
                    if (
                        _is_finite_num(cr)
                        and _is_finite_num(up)
                        and float(up) > float(cr)
                        and not str(it.get("error") or "").strip()
                        and (sa is None or abs(float(up) - sa) >= 5.0)
                    ):
                        if sa is not None and float(cr) - 10.0 <= sa <= float(up) - 5.0:
                            wait_s = float(up) - sa
                            total_s = float(up) - float(cr)
                        else:
                            wait_s = float(up) - float(cr)
                            total_s = wait_s
                        _record(slug, ref, 1, wait_s, total_s)
        except Exception:
            pass

    # Source 2: Gen 2 outbox items
    if gen2_state_dir is not None:
        try:
            g2 = Path(gen2_state_dir).expanduser()
            if g2.is_dir():
                for p in sorted(g2.glob("*/kaggle-outbox/items/*.json")):
                    try:
                        if not p.is_file() or p.stat().st_size > 500_000:
                            continue
                        it = json.loads(p.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError, ValueError):
                        continue
                    if not isinstance(it, dict):
                        continue
                    if str(it.get("phase") or "").strip().lower() != "scored":
                        continue
                    if not _is_finite_num(it.get("scored_at")):
                        continue
                    slug = canonical_comp_slug(str(it.get("competition") or ""))
                    if not slug:
                        continue
                    ref = str(it.get("ref") or it.get("submission_ref") or "").strip()
                    end_ts = float(it["scored_at"])
                    cr = it.get("created_at")
                    start_raw = it.get("submit_attempted") if _is_finite_num(it.get("submit_attempted")) else cr
                    if _is_finite_num(start_raw) and end_ts > float(start_raw):
                        wait_s = end_ts - float(start_raw)
                        total_s = (end_ts - float(cr)) if (_is_finite_num(cr) and end_ts > float(cr)) else wait_s
                        _record(slug, ref, 2, wait_s, total_s)
        except OSError:
            pass

    # Source 3: Harvest jobs JSON (strictly live-polled cr - 10 <= scored_at <= updated_epoch - 5)
    if harvest_jobs_path is not None:
        try:
            hp = Path(harvest_jobs_path).expanduser()
            if hp.is_file():
                data = json.loads(hp.read_text(encoding="utf-8"))
                jobs = data.get("jobs") if isinstance(data, dict) else None
                if isinstance(jobs, dict):
                    for j in jobs.values():
                        if not isinstance(j, dict):
                            continue
                        if str(j.get("phase") or "").strip().lower() != "scored":
                            continue
                        cr = j.get("created_epoch")
                        up = j.get("updated_epoch")
                        if not (_is_finite_num(cr) and _is_finite_num(up)):
                            continue
                        sa = _parse_iso_epoch(j.get("scored_at"))
                        if sa is None or not (float(cr) - 10.0 <= sa <= float(up) - 5.0):
                            continue
                        slug = canonical_comp_slug(str(j.get("competition") or ""))
                        if not slug:
                            continue
                        ref = str(j.get("submission_ref") or "").strip()
                        wait_s = float(up) - sa
                        total_s = (float(up) - float(cr)) if (sa - float(cr)) <= 7200.0 else wait_s
                        _record(slug, ref, 0, wait_s, total_s)
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    grouped: Dict[str, List[Tuple[float, float]]] = {}
    for (slug, _), (_, wait_s, total_s) in collected.items():
        grouped.setdefault(slug, []).append((wait_s, total_s))

    out: Dict[str, Dict[str, Any]] = {}
    for slug, pairs in grouped.items():
        waits = [w for w, _ in pairs]
        totals = [t for _, t in pairs]
        out[slug] = {
            "avg_seconds": round(statistics.mean(waits), 1),
            "median_seconds": round(statistics.median(waits), 1),
            "min_seconds": round(min(waits), 1),
            "max_seconds": round(max(waits), 1),
            "avg_total_seconds": round(statistics.mean(totals), 1),
            "sample_count": len(waits),
        }
    return out


def _open_bytes_with_retry(opener: Any, req: Request, timeout: float) -> bytes:
    last_err: Optional[Exception] = None
    for attempt in range(2):
        try:
            with opener.open(req, timeout=timeout) as resp:
                return resp.read()
        except (HTTPError, URLError, TimeoutError, OSError, ssl.SSLError, http.client.HTTPException) as exc:
            last_err = exc
            if isinstance(exc, HTTPError) and exc.code not in (502, 503, 504):
                break
            if attempt == 0:
                time.sleep(0.8)
    if last_err:
        raise last_err
    return b""


def _parse_portfolio_json(path: Path) -> Tuple[str, List[Dict[str, Any]]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return "", []
    if not isinstance(data, dict):
        return "", []
    items = data.get("items")
    if not isinstance(items, list):
        return "", []
    return str(data.get("updated_at") or ""), [it for it in items if isinstance(it, dict)]


def _parse_portfolio_html(path: Path) -> Tuple[str, List[Dict[str, Any]]]:
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "", []
    match = re.search(r"PORTFOLIO_DATA_START\s*\n(.*?)\n\s*//\s*PORTFOLIO_DATA_END", raw, re.S)
    if not match:
        return "", []
    block = match.group(1)
    brace = block.find("{")
    if brace < 0:
        return "", []
    payload_str = block[brace:].rstrip().rstrip(";")
    try:
        data = json.loads(payload_str)
    except (json.JSONDecodeError, ValueError):
        return "", []
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        return "", []
    return str(data.get("updated_at") or ""), [it for it in data["items"] if isinstance(it, dict)]


def load_portfolio_snapshot(portfolio_dir: Optional[Path]) -> Tuple[str, Dict[str, Dict[str, Any]]]:
    """Read KAGGLE_PORTFOLIO_DATA.json and KAGGLE_PORTFOLIO_TARGETS.html, preferring newer data."""
    if not portfolio_dir or not portfolio_dir.is_dir():
        return "", {}

    candidates: List[Tuple[str, List[Dict[str, Any]]]] = []
    json_path = portfolio_dir / "KAGGLE_PORTFOLIO_DATA.json"
    html_path = portfolio_dir / "KAGGLE_PORTFOLIO_TARGETS.html"
    if json_path.is_file():
        candidates.append(_parse_portfolio_json(json_path))
    if html_path.is_file():
        candidates.append(_parse_portfolio_html(html_path))

    candidates = [c for c in candidates if c[1]]
    candidates.sort(key=lambda c: c[0])
    if not candidates:
        return "", {}

    latest_ts = candidates[-1][0]
    by_slug: Dict[str, Dict[str, Any]] = {}
    for ts, items in candidates:
        for it in items:
            slug = canonical_comp_slug(str(it.get("slug") or ""))
            if not slug:
                continue
            direction = _direction_from_order(it.get("order"))
            best_score = float(it["best_score"]) if _is_finite_num(it.get("best_score")) else None
            baseline = float(it["baseline"]) if _is_finite_num(it.get("baseline")) else None
            top1 = float(it["top1"]) if _is_finite_num(it.get("top1")) else None
            top10 = float(it["top10"]) if _is_finite_num(it.get("top10")) else None
            rank = int(it["rank"]) if isinstance(it.get("rank"), int) else None
            total_teams = int(it["total_teams"]) if isinstance(it.get("total_teams"), int) else None
            subs = int(it["subs"]) if isinstance(it.get("subs"), int) else 0
            err_str = str(it.get("err") or "")
            has_numeric = direction is not None or top1 is not None or best_score is not None or baseline is not None

            by_slug[slug] = {
                "competition": slug,
                "title": str(it.get("title") or slug),
                "direction": direction or "max",
                "has_numeric_lb": has_numeric,
                "my_public_snapshot": best_score,
                "baseline_public": baseline,
                "lb_top1": top1,
                "lb_top10": top10,
                "rank": rank,
                "total_teams": total_teams,
                "subs": subs,
                "deadline": str(it.get("deadline") or "") or None,
                "reward": str(it.get("reward") or "") or None,
                "kernels_only": bool(it.get("kernels_only", False)),
                "unjoined_note": "未加入/无数值榜" if ("403" in err_str or not has_numeric) else None,
                "portfolio_updated_at": ts or latest_ts,
                "portfolio_order_id": int(it["id"]) if isinstance(it.get("id"), int) else 999,
                "egguo_tracked": True,
            }

    return latest_ts, by_slug


def load_egguo_registry(registry_path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    """Read kaggle.egguo.com BASELINE_REGISTRY.json snapshot (read-only)."""
    if not registry_path or not registry_path.is_file():
        return {}
    try:
        data = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return {}
    comps = data.get("competitions") if isinstance(data, dict) else None
    if not isinstance(comps, dict):
        return {}
    updated_at = str(data.get("updated_at") or "")
    out: Dict[str, Dict[str, Any]] = {}
    for raw_slug, rec in comps.items():
        if not isinstance(rec, dict):
            continue
        slug = canonical_comp_slug(str(rec.get("slug") or raw_slug or ""))
        if not slug:
            continue
        pipeline_state = str(rec.get("pipeline_state") or "")
        is_report_track = pipeline_state == "report_track"
        direction = _direction_from_order(rec.get("site_direction"))
        site_best = _parse_float(rec.get("site_best"))
        site_leader = _parse_float(rec.get("site_leader"))
        has_numeric = (not is_report_track) and (
            direction is not None or site_leader is not None or site_best is not None
        )
        top_cand = _parse_float(rec.get("top_public_candidate")) if has_numeric else None
        dl = str(rec.get("deadline") or "") or None
        if dl and "T" in dl:
            dl = dl.replace("T", " ")[:16]
        out[slug] = {
            "competition": slug,
            "title": slug,
            "direction": direction or "max",
            "has_numeric_lb": has_numeric,
            "my_public_snapshot": site_best,
            "baseline_public": top_cand,
            "lb_top1": site_leader,
            "lb_top10": None,
            "rank": None,
            "total_teams": None,
            "subs": 0,
            "deadline": dl,
            "reward": None,
            "kernels_only": False,
            "unjoined_note": None if has_numeric else "无数值榜/未加入",
            "portfolio_updated_at": updated_at or None,
            "portfolio_order_id": 950,
            "egguo_tracked": True,
            "egguo_site_status": str(rec.get("site_status") or "") or None,
        }
    return out


def scan_local_public_manifests(roots: List[str]) -> Dict[str, Dict[str, Any]]:
    """Shallow-scan <root>/*/public-refs and <root>/*/*/public-refs for PUBLIC_SCOPING_MANIFEST.json."""
    found: Dict[str, Tuple[str, List[Dict[str, Any]]]] = {}
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        try:
            lvl1 = list(os.scandir(root))
        except OSError:
            continue
        manifest_paths: List[str] = []
        for e1 in lvl1:
            if not e1.is_dir(follow_symlinks=False):
                continue
            p1 = os.path.join(e1.path, "public-refs", "PUBLIC_SCOPING_MANIFEST.json")
            if os.path.isfile(p1):
                manifest_paths.append(p1)
            try:
                for e2 in os.scandir(e1.path):
                    if not e2.is_dir(follow_symlinks=False):
                        continue
                    p2 = os.path.join(e2.path, "public-refs", "PUBLIC_SCOPING_MANIFEST.json")
                    if os.path.isfile(p2):
                        manifest_paths.append(p2)
                    p3 = os.path.join(e2.path, "common", "public-refs", "PUBLIC_SCOPING_MANIFEST.json")
                    if os.path.isfile(p3):
                        manifest_paths.append(p3)
            except OSError:
                continue

        for mp in manifest_paths:
            try:
                data = json.loads(Path(mp).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            slug = canonical_comp_slug(str(data.get("competition") or ""))
            if not slug:
                continue
            fetched_at = str(data.get("fetched_at") or "")
            sources = [
                {
                    "score": float(s["public_score"]),
                    "ref": str(s.get("ref") or ""),
                    "title": str(s.get("title") or "").strip(),
                }
                for s in (data.get("sources") or [])
                if isinstance(s, dict) and _is_finite_num(s.get("public_score"))
            ]
            if not sources:
                continue
            prev = found.get(slug)
            if prev is None or fetched_at >= prev[0]:
                found[slug] = (fetched_at, sources)

    return {slug: {"fetched_at": ts, "candidates": srcs} for slug, (ts, srcs) in found.items()}


def fetch_kaggle_public_notebooks(
    slug: str,
    direction: str,
    proxy_url: Optional[str] = None,
    timeout: float = 12.0,
) -> Optional[Dict[str, Any]]:
    """Read-only Kaggle Code-list fetch (pure stdlib) returning top scored public notebooks."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]+", slug):
        return None

    cj = http.cookiejar.CookieJar()
    handlers: List[Any] = [HTTPCookieProcessor(cj)]
    if proxy_url:
        handlers.append(ProxyHandler({"http": proxy_url, "https": proxy_url}))
    opener = build_opener(*handlers)

    try:
        _open_bytes_with_retry(
            opener,
            Request(f"{KAGGLE_BASE}/competitions/{slug}/code", headers={"User-Agent": "rsi-board/0.1"}),
            timeout,
        )
        xsrf = next((c.value for c in cj if c.name == "XSRF-TOKEN"), None)

        def _post(svc: str, body: Dict[str, Any]) -> Dict[str, Any]:
            headers = {
                "Content-Type": "application/json",
                "User-Agent": "rsi-board/0.1",
                "Origin": KAGGLE_BASE,
                "Referer": f"{KAGGLE_BASE}/competitions/{slug}/code",
            }
            if xsrf:
                headers["X-XSRFToken"] = unquote(xsrf)
            raw = _open_bytes_with_retry(
                opener,
                Request(
                    f"{KAGGLE_BASE}/api/i/{svc}",
                    data=json.dumps(body).encode("utf-8"),
                    headers=headers,
                ),
                timeout,
            )
            return json.loads(raw.decode("utf-8"))

        meta = _post("competitions.CompetitionService/GetCompetition", {"competitionName": slug})
        comp_id = meta.get("id")
        if not comp_id:
            return None
        is_max = (meta.get("evaluationAlgorithm") or {}).get("isMax")
        eff_dir = ("max" if is_max else "min") if isinstance(is_max, bool) else direction
        max_daily_raw = meta.get("maxDailySubmissions")
        max_daily_submissions = (
            int(max_daily_raw)
            if isinstance(max_daily_raw, int) and not isinstance(max_daily_raw, bool) and max_daily_raw > 0
            else None
        )
        num_scored_raw = meta.get("numScoredSubmissions")
        num_scored_submissions = (
            int(num_scored_raw)
            if isinstance(num_scored_raw, int) and not isinstance(num_scored_raw, bool) and num_scored_raw > 0
            else None
        )
        only_kernels_raw = meta.get("onlyAllowKernelSubmissions")
        only_allow_kernel_submissions = only_kernels_raw if isinstance(only_kernels_raw, bool) else None
        subs_disabled_raw = meta.get("submissionsDisabled")
        submissions_disabled = subs_disabled_raw if isinstance(subs_disabled_raw, bool) else None
        deadline_meta = str(meta.get("deadline") or "").strip() or None
        if deadline_meta and "T" in deadline_meta:
            deadline_meta = deadline_meta.replace("T", " ")[:16]

        page: Dict[str, Any] = {}
        kernels_ok = False
        try:
            page = _post(
                "kernels.KernelsService/ListKernels",
                {
                    "kernelFilterCriteria": {
                        "search": "",
                        "listRequest": {
                            "competitionId": comp_id,
                            "page": 1,
                            "pageSize": 25,
                            "sortBy": "SCORE_DESCENDING" if eff_dir == "max" else "SCORE_ASCENDING",
                            "group": "EVERYONE",
                            "excludeResultsFilesOutputs": False,
                            "wantOutputFiles": False,
                            "excludeNonAccessedDatasources": True,
                        },
                    },
                    "detailFilterCriteria": {
                        "deletedAccessBehavior": "RETURN_NOTHING",
                        "unauthorizedAccessBehavior": "RETURN_NOTHING",
                        "wantOutputFiles": False,
                    },
                    "readMask": "pinnedKernels",
                },
            )
            kernels_ok = True
        except Exception:
            page = {}
    except Exception:
        return None

    candidates: List[Dict[str, Any]] = []
    seen_refs = set()
    for row in (page.get("kernels") or []) + (page.get("pinnedKernels") or []):
        if not isinstance(row, dict):
            continue
        score = row.get("bestPublicScore")
        if not _is_finite_num(score):
            continue
        url = str(row.get("scriptUrl") or "")
        ref = url[len("/code/") :] if url.startswith("/code/") else url.lstrip("/")
        if ref in seen_refs:
            continue
        seen_refs.add(ref)
        candidates.append(
            {
                "score": float(score),
                "ref": ref,
                "title": str(row.get("title") or ref).strip(),
                "votes": int(row.get("totalVotes") or 0),
            }
        )

    candidates.sort(key=lambda x: (-x["score"] if eff_dir == "max" else x["score"]))
    return {
        "fetched_at": time.time(),
        "direction": eff_dir,
        "candidates": candidates[:10],
        "kernels_ok": kernels_ok,
        "max_daily_submissions": max_daily_submissions,
        "num_scored_submissions": num_scored_submissions,
        "only_allow_kernel_submissions": only_allow_kernel_submissions,
        "submissions_disabled": submissions_disabled,
        "deadline": deadline_meta,
    }


def fetch_kaggle_live_standings(
    slug: str,
    direction: str,
    proxy_url: Optional[str] = None,
    timeout: float = 15.0,
    *,
    pool_path: Any = _UNSET_POOL_PATH,
    primary_owner: str = "zhitaoz",
    owned_refs: Optional[set[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Read-only official Kaggle REST v1 fetch for my + test-pool submissions + Public LB standings.

    Uses ~/.kaggle/access_token (or kaggle.json) and optional test-pool tokens in memory only;
    never stores or exposes tokens or file paths in the returned dict.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]+", slug):
        return None
    auth_header = _load_kaggle_auth_header()

    if pool_path is None:
        eff_pool_path: Optional[Path] = None
    elif pool_path is _UNSET_POOL_PATH:
        env_pool = (
            os.environ.get("RSI_KAGGLE_ACCOUNT_POOL")
            or os.environ.get("RSI_BOARD_KAGGLE_POOL_PATH")
            or ""
        ).strip()
        eff_pool_path = Path(env_pool).expanduser() if env_pool else (Path.home() / ".config/kaggle-pool/pool.json")
    else:
        eff_pool_path = Path(pool_path).expanduser()

    pool_accounts_cfg = _load_kaggle_pool_accounts(eff_pool_path, primary_owner=primary_owner)
    if not auth_header and not pool_accounts_cfg:
        return None

    handlers: List[Any] = []
    if proxy_url:
        handlers.append(ProxyHandler({"http": proxy_url, "https": proxy_url}))
    opener = build_opener(*handlers)

    my_public: Optional[float] = None
    subs_count: Optional[int] = None
    subs_ok = False
    recent_submissions: Optional[List[Dict[str, Any]]] = None
    team_names: set[str] = set()
    got_any = False

    # 1. Fetch primary account submissions (GET /api/v1/competitions/submissions/list/{slug}?pageSize=50)
    if auth_header:
        headers = {
            "Authorization": auth_header,
            "Accept": "application/json",
            "User-Agent": "rsi-board/0.1",
        }
        try:
            raw = _open_bytes_with_retry(
                opener,
                Request(f"{KAGGLE_BASE}/api/v1/competitions/submissions/list/{slug}?pageSize=50", headers=headers),
                timeout,
            )
            subs = json.loads(raw.decode("utf-8"))
            if isinstance(subs, list):
                got_any = True
                subs_ok = True
                subs_count = len(subs)
                recent_list: List[Dict[str, Any]] = []
                for s in subs:
                    if not isinstance(s, dict):
                        continue
                    tn = str(s.get("teamName") or "").strip().lower()
                    if tn:
                        team_names.add(tn)
                    sb = str(s.get("submittedBy") or "").strip().lower()
                    if sb:
                        team_names.add(sb)
                    ps = _parse_float(s.get("publicScore"))
                    if is_better_score(ps, my_public, direction):
                        my_public = ps
                    raw_date = str(s.get("date") or "").strip() or None
                    utc_day, sub_epoch = _parse_submission_timestamp(raw_date)
                    st_str = str(s.get("status") or "").strip().lower() or "unknown"
                    if len(recent_list) < 50:
                        recent_list.append(
                            {
                                "date": raw_date,
                                "utc_day": utc_day,
                                "epoch": sub_epoch,
                                "status": st_str,
                                "public_score": ps,
                                "submission_ref": str(s.get("ref") or "").strip() or None,
                                "account": sb or tn or None,
                                "kernel": str(s.get("kernel") or s.get("kernelSlug") or "").strip() or None,
                                "kernel_version": s.get("kernelVersion") or s.get("kernel_version"),
                            }
                        )
                recent_submissions = recent_list
        except Exception:
            pass

    # 1b. Fetch enabled Kaggle test-pool accounts' submissions for the same competition
    pri_low = str(primary_owner or "zhitaoz").strip().lower()
    slug_low = slug.lower()
    pool_timeout = min(timeout, 10.0)
    pool_accts_state: List[Dict[str, Any]] = []
    pool_attempts = 0
    pool_success = 0
    for acc in pool_accounts_cfg:
        if slug_low in acc["exclude_competitions"]:
            continue
        pool_attempts += 1
        acc_headers = {
            "Authorization": acc["auth_header"],
            "Accept": "application/json",
            "User-Agent": "rsi-board/0.1",
        }
        try:
            raw = _open_bytes_with_retry(
                opener,
                Request(f"{KAGGLE_BASE}/api/v1/competitions/submissions/list/{slug}?pageSize=50", headers=acc_headers),
                pool_timeout,
            )
            psubs = json.loads(raw.decode("utf-8"))
        except Exception:
            psubs = None
        if not isinstance(psubs, list):
            continue
        pool_success += 1
        got_any = True
        acct_score: Optional[float] = None
        acct_names: set[str] = set()
        owner_low = str(acc["owner"]).strip().lower()
        for s in psubs:
            if not isinstance(s, dict):
                continue
            if not _is_owned_pool_submission(s, owned_refs):
                continue
            if owner_low and owner_low != pri_low:
                acct_names.add(owner_low)
            tn = str(s.get("teamName") or "").strip().lower()
            if tn and tn != pri_low:
                acct_names.add(tn)
            sb = str(s.get("submittedBy") or "").strip().lower()
            if sb and sb != pri_low:
                acct_names.add(sb)
            ps = _parse_float(s.get("publicScore"))
            if is_better_score(ps, acct_score, direction):
                acct_score = ps
        pool_accts_state.append(
            {
                "owner": acc["owner"],
                "priority": acc["priority"],
                "score": acct_score,
                "names": acct_names,
                "rank": None,
            }
        )

    # 2. Download Public Leaderboard CSV zip (GET /api/v1/competitions/{slug}/leaderboard/download)
    lb_top1: Optional[float] = None
    lb_top10: Optional[float] = None
    lb_gold: Optional[float] = None
    lb_silver: Optional[float] = None
    lb_bronze: Optional[float] = None
    lb_gold_rank: Optional[int] = None
    lb_silver_rank: Optional[int] = None
    lb_bronze_rank: Optional[int] = None
    total_teams: Optional[int] = None
    rank: Optional[int] = None
    inferred_dir: Optional[str] = None
    eff_d = direction

    lb_auth = auth_header or (pool_accounts_cfg[0]["auth_header"] if pool_accounts_cfg else None)
    rows: List[Dict[str, Any]] = []
    if lb_auth:
        try:
            zbytes = _open_bytes_with_retry(
                opener,
                Request(
                    f"{KAGGLE_BASE}/api/v1/competitions/{slug}/leaderboard/download",
                    headers={"Authorization": lb_auth, "User-Agent": "rsi-board/0.1"},
                ),
                timeout,
            )
            with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
                csv_name = next((n for n in zf.namelist() if n.endswith(".csv")), None)
                if csv_name:
                    text = zf.read(csv_name).decode("utf-8-sig", errors="replace")
                    rows = list(csv.DictReader(io.StringIO(text)))
                    if rows:
                        got_any = True
                        total_teams = len(rows)
                        lb_top1 = _parse_float(rows[0].get("Score"))
                        lb_top10 = _parse_float(rows[9].get("Score")) if len(rows) >= 10 else _parse_float(rows[-1].get("Score"))
                        lb_gold_rank, lb_silver_rank, lb_bronze_rank = compute_medal_ranks(total_teams)
                        lb_gold = _parse_float(rows[lb_gold_rank - 1].get("Score")) if lb_gold_rank else None
                        lb_silver = _parse_float(rows[lb_silver_rank - 1].get("Score")) if lb_silver_rank else None
                        lb_bronze = _parse_float(rows[lb_bronze_rank - 1].get("Score")) if lb_bronze_rank else None
                        last_sc = _parse_float(rows[-1].get("Score"))
                        if lb_top1 is not None and last_sc is not None and abs(lb_top1 - last_sc) > 1e-12:
                            inferred_dir = "min" if lb_top1 < last_sc else "max"
                        eff_d = inferred_dir or direction

                        for idx, r in enumerate(rows, 1):
                            tn = str(r.get("TeamName") or "").strip().lower()
                            if not tn:
                                continue
                            try:
                                row_rank = int(str(r.get("Rank") or idx).strip())
                            except ValueError:
                                row_rank = idx
                            lb_sc = _parse_float(r.get("Score"))
                            if rank is None and tn in team_names:
                                rank = row_rank
                                if is_better_score(lb_sc, my_public, eff_d) or my_public is None:
                                    my_public = lb_sc
                            for pa in pool_accts_state:
                                if pa["rank"] is None and tn in pa["names"]:
                                    cur_sc = pa["score"]
                                    if owned_refs is None:
                                        if is_better_score(lb_sc, cur_sc, eff_d) or cur_sc is None:
                                            pa["score"] = lb_sc
                                            pa["rank"] = row_rank
                                        elif cur_sc is not None and _is_finite_num(lb_sc) and abs(float(lb_sc) - float(cur_sc)) <= 1e-12:
                                            pa["rank"] = row_rank
                                    else:
                                        # Shared-pool ownership mode: never let unattributed LB CSV scores replace our owned submission score
                                        if cur_sc is not None and _is_finite_num(lb_sc) and abs(float(lb_sc) - float(cur_sc)) <= 1e-12:
                                            pa["rank"] = row_rank
        except Exception:
            pass

    pool_public: Optional[float] = None
    pool_account: Optional[str] = None
    pool_rank: Optional[int] = None
    pool_accounts_out: Dict[str, Dict[str, Any]] = {}
    for pa in pool_accts_state:
        sc = pa["score"]
        if not _is_finite_num(sc):
            continue
        if pa["rank"] is None and rows:
            pa["rank"] = _estimate_rank_from_rows(rows, sc, eff_d)
        rk = pa["rank"] if isinstance(pa["rank"], int) else None
        pool_accounts_out[pa["owner"]] = {"score": float(sc), "rank": rk}
        if is_better_score(sc, pool_public, eff_d):
            pool_public = float(sc)
            pool_account = pa["owner"]
            pool_rank = rk
        elif (
            pool_public is not None
            and abs(float(sc) - float(pool_public)) <= 1e-12
            and rk is not None
            and (pool_rank is None or rk < pool_rank)
        ):
            pool_account = pa["owner"]
            pool_rank = rk

    if not got_any:
        return None

    now_ts = time.time()
    return {
        "fetched_at": now_ts,
        "direction": inferred_dir or direction,
        "my_public": my_public,
        "subs": subs_count,
        "subs_ok": subs_ok,
        "subs_fetched_at": now_ts if subs_ok else None,
        "recent_submissions": recent_submissions,
        "lb_top1": lb_top1,
        "lb_top10": lb_top10,
        "lb_gold": lb_gold,
        "lb_silver": lb_silver,
        "lb_bronze": lb_bronze,
        "lb_gold_rank": lb_gold_rank,
        "lb_silver_rank": lb_silver_rank,
        "lb_bronze_rank": lb_bronze_rank,
        "rank": rank,
        "total_teams": total_teams,
        "pool_checked": bool(pool_accounts_cfg) and (pool_attempts == 0 or pool_success > 0),
        "pool_ownership_v": _POOL_OWNERSHIP_SCHEMA_VERSION if owned_refs is not None else 1,
        "pool_public": pool_public,
        "pool_account": pool_account,
        "pool_rank": pool_rank,
        "pool_accounts": pool_accounts_out,
    }


def _load_egguo_credentials() -> Optional[Tuple[str, str]]:
    """Read kaggle.egguo.com credentials from environment in memory only; never persist or log."""
    user = (os.environ.get("RSI_BOARD_EGGUO_USER") or os.environ.get("EGGUO_USER") or "").strip()
    pwd = (os.environ.get("RSI_BOARD_EGGUO_PASS") or os.environ.get("EGGUO_PASS") or "").strip()
    if user and pwd:
        return user, pwd
    return None


def _extract_kernel_ref_from_url(url: str) -> str:
    m = re.search(r"kaggle\.com/code/([^/?#]+/[^/?#]+)", str(url or ""))
    return m.group(1) if m else ""


def fetch_egguo_live_dashboard(
    proxy_url: Optional[str] = None,
    timeout: float = 25.0,
) -> Optional[Dict[str, Any]]:
    """Read-only live fetch of kaggle.egguo.com public dashboard competition catalog.

    Credentials, session cookies, CSRF tokens, and per-account scores/IDs stay strictly in memory
    and are NEVER returned or persisted. Only sanitized competition metadata is returned.
    """
    creds = _load_egguo_credentials()
    if not creds:
        return None
    username, password = creds

    handlers: List[Any] = []
    if proxy_url:
        handlers.append(ProxyHandler({"http": proxy_url, "https": proxy_url}))
    opener = build_opener(*handlers)
    ua = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"

    payload: Any = None
    for attempt in range(2):
        try:
            login_req = Request(
                f"{EGGUO_BASE}/api/auth/login",
                data=json.dumps({"username": username, "password": password}).encode("utf-8"),
                headers={"Content-Type": "application/json", "User-Agent": ua},
                method="POST",
            )
            with opener.open(login_req, timeout=timeout) as resp:
                if resp.status != 200:
                    raise URLError(f"login status {resp.status}")
                set_cookies = resp.headers.get_all("Set-Cookie") or []
                login_body = json.loads(resp.read().decode("utf-8", errors="replace"))
            csrf = str(login_body.get("csrf_token") or "")
            sess = ""
            for sc in set_cookies:
                if "kaggle_session=" in sc:
                    sess = sc.split("kaggle_session=", 1)[1].split(";", 1)[0]
                    break
            if not sess:
                return None

            dash_headers = {
                "Accept": "application/json",
                "User-Agent": ua,
                "Cookie": f"kaggle_session={sess}",
            }
            if csrf:
                dash_headers["X-CSRF-Token"] = csrf
            dash_req = Request(f"{EGGUO_BASE}/api/dashboard?board=public", headers=dash_headers)
            with opener.open(dash_req, timeout=timeout) as resp:
                if resp.status != 200:
                    raise URLError(f"dashboard status {resp.status}")
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            break
        except Exception:
            if attempt == 0:
                time.sleep(2.0)
                continue
            return None

    raw_comps = payload.get("competitions") if isinstance(payload, dict) else None
    if not isinstance(raw_comps, list):
        return None

    comps_out: Dict[str, Dict[str, Any]] = {}
    for c in raw_comps:
        if not isinstance(c, dict):
            continue
        slug = canonical_comp_slug(str(c.get("slug") or ""))
        if not slug:
            continue
        direction = _direction_from_order(c.get("direction"))
        leader_obj = c.get("leader") if isinstance(c.get("leader"), dict) else {}
        leader_score = _parse_float(leader_obj.get("score"))
        lb_obj = c.get("leaderboard") if isinstance(c.get("leaderboard"), dict) else {}
        lb_status = str(lb_obj.get("status") or "").lower()
        lb_total_raw = lb_obj.get("total")
        lb_total = int(lb_total_raw) if isinstance(lb_total_raw, int) and lb_total_raw > 0 else None
        status = str(c.get("status") or "").lower() or None
        dl = str(c.get("deadline") or "") or None
        if dl and "T" in dl:
            dl = dl.replace("T", " ")[:16]

        has_numeric = direction is not None or leader_score is not None or lb_status == "complete"
        eff_dir = direction or "max"

        os_cands: List[Dict[str, Any]] = []
        if has_numeric:
            for cand in c.get("candidates") or []:
                if not isinstance(cand, dict):
                    continue
                sv = cand.get("score_validation") if isinstance(cand.get("score_validation"), dict) else {}
                if str(sv.get("status") or "").lower() == "out_of_bound":
                    continue
                rep = cand.get("report") if isinstance(cand.get("report"), dict) else {}
                sc = _parse_float(rep.get("score"))
                if sc is None:
                    continue
                os_cands.append(
                    {
                        "score": sc,
                        "ref": _extract_kernel_ref_from_url(str(cand.get("url") or "")),
                        "title": str(cand.get("title") or "")[:120],
                    }
                )
            os_cands.sort(key=lambda x: (-x["score"] if eff_dir == "max" else x["score"]))

        comps_out[slug] = {
            "competition": slug,
            "title": str(c.get("title") or slug),
            "direction": direction,
            "has_numeric_lb": has_numeric,
            "egguo_status": status,
            "deadline": dl,
            "lb_top1": leader_score,
            "total_teams": lb_total,
            "open_source_candidates": os_cands[:5],
            "egguo_tracked": True,
        }

    return {
        "fetched_at": time.time(),
        "source_refreshed_at": str(payload.get("last_successful_refresh") or "") or None,
        "competitions": comps_out,
    }


def _pick_best_open_source(
    candidates: List[Dict[str, Any]],
    direction: str,
    lb_top1: Optional[float],
) -> Optional[Dict[str, Any]]:
    ordered = sorted(
        [c for c in candidates if _is_finite_num(c.get("score"))],
        key=lambda c: (-float(c["score"]) if direction == "max" else float(c["score"])),
    )
    for c in ordered:
        if _is_valid_against_top1(float(c["score"]), lb_top1, direction):
            return c
    return None


class BenchmarkStore:
    """Thread-safe, non-blocking cache of live Kaggle LB, My Submissions, and Open-Source Best."""

    def __init__(
        self,
        portfolio_dir: Optional[Path] = None,
        egguo_registry_path: Optional[Path] = None,
        roots: Optional[List[str]] = None,
        cache_path: Optional[Path] = None,
        history_path: Optional[Path] = None,
        proxy_url: Optional[str] = None,
        live_ttl_seconds: float = 1800.0,
        active_ttl_seconds: float = 600.0,
        enable_live_kaggle: bool = True,
        live_fetcher: Optional[Callable[[str, str, Optional[str], float], Optional[Dict[str, Any]]]] = None,
        standings_fetcher: Optional[Callable[[str, str, Optional[str], float], Optional[Dict[str, Any]]]] = None,
        egguo_fetcher: Optional[Callable[[Optional[str], float], Optional[Dict[str, Any]]]] = None,
        on_lb_refresh: Optional[Callable[[str, str, Dict[str, Any]], None]] = None,
        competition_memory_dir: Optional[Path] = None,
        kaggle_owner: str = "zhitaoz",
        kaggle_pool_path: Optional[Path] = None,
        gen2_state_dir: Optional[Path] = None,
        harvest_jobs_path: Optional[Path] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._portfolio_dir = portfolio_dir
        self._egguo_registry_path = egguo_registry_path
        self._roots = list(roots or [])
        self._cache_path = cache_path
        self._history_path = history_path
        self._proxy_url = proxy_url
        self._live_ttl = live_ttl_seconds
        self._active_ttl = active_ttl_seconds
        self._enable_live = enable_live_kaggle
        self._live_fetcher = live_fetcher or fetch_kaggle_public_notebooks
        self._standings_fetcher = standings_fetcher or fetch_kaggle_live_standings
        self._egguo_fetcher = egguo_fetcher or fetch_egguo_live_dashboard
        self._on_lb_refresh = on_lb_refresh
        self._competition_memory_dir = competition_memory_dir
        self._kaggle_owner = str(kaggle_owner or "zhitaoz").strip() or "zhitaoz"
        self._kaggle_pool_path = kaggle_pool_path
        self._gen2_state_dir = gen2_state_dir
        self._harvest_jobs_path = harvest_jobs_path
        self._custom_live_fetcher = live_fetcher is not None
        self._custom_standings_fetcher = standings_fetcher is not None
        self._custom_egguo_fetcher = egguo_fetcher is not None
        self._clock = clock
        self._lock = threading.RLock()

        self._portfolio_sig: Tuple[Tuple[str, int, int], ...] = ()
        self._portfolio_updated_at: str = ""
        self._portfolio_map: Dict[str, Dict[str, Any]] = {}

        self._manifest_at: float = 0.0
        self._manifest_map: Dict[str, Dict[str, Any]] = {}

        self._owned_refs_at: float = 0.0
        self._owned_refs: set[str] = set()
        self._score_latencies_at: float = 0.0
        self._score_latencies: Dict[str, Dict[str, Any]] = {}

        self._os_cache: Dict[str, Dict[str, Any]] = {}
        self._lb_cache: Dict[str, Dict[str, Any]] = {}
        self._egguo_cache: Dict[str, Any] = {}
        self._history_by_date: Dict[str, Dict[str, Any]] = {}
        self._refresh_in_flight: bool = False
        self._last_bg_attempt: float = 0.0

        self._load_disk_cache()
        self._load_standings_history()

    def _load_disk_cache(self) -> None:
        if not self._cache_path:
            return
        # Load unified live cache (plus legacy opensource_cache.json if upgrading cleanly)
        paths = [self._cache_path]
        legacy = self._cache_path.parent / "opensource_cache.json"
        if legacy != self._cache_path and legacy.is_file():
            paths.insert(0, legacy)

        for p in paths:
            if not p.is_file():
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            if "open_source" in data or "standings" in data or "egguo" in data:
                for slug, rec in (data.get("open_source") or {}).items():
                    if isinstance(rec, dict) and isinstance(rec.get("candidates"), list):
                        self._os_cache[canonical_comp_slug(slug)] = rec
                for slug, rec in (data.get("standings") or {}).items():
                    if isinstance(rec, dict) and _is_finite_num(rec.get("fetched_at")):
                        self._lb_cache[canonical_comp_slug(slug)] = rec
                eg = data.get("egguo")
                if isinstance(eg, dict) and isinstance(eg.get("competitions"), dict):
                    self._egguo_cache = eg
            else:
                for slug, rec in data.items():
                    if isinstance(rec, dict) and isinstance(rec.get("candidates"), list):
                        self._os_cache[canonical_comp_slug(slug)] = rec

    def _load_standings_history(self) -> None:
        """Load compact daily standings snapshots; seed once from local portfolio snapshots if absent."""
        loaded_any = False
        if self._history_path and self._history_path.is_file():
            try:
                for raw in self._history_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    raw = raw.strip()
                    if not raw:
                        continue
                    obj = json.loads(raw)
                    if isinstance(obj, dict) and isinstance(obj.get("date"), str) and isinstance(obj.get("comps"), dict):
                        self._history_by_date[obj["date"]] = obj
                        loaded_any = True
            except (OSError, json.JSONDecodeError, ValueError):
                pass
        if not loaded_any and self._portfolio_dir and self._portfolio_dir.is_dir():
            for name in ("KAGGLE_PORTFOLIO_DATA.json", "KAGGLE_PORTFOLIO_TARGETS.html"):
                p = self._portfolio_dir / name
                if not p.is_file():
                    continue
                try:
                    if name.endswith(".json"):
                        doc = json.loads(p.read_text(encoding="utf-8"))
                    else:
                        txt = p.read_text(encoding="utf-8", errors="replace")
                        m = re.search(
                            r"//\s*PORTFOLIO_DATA_START\s*const\s+PORTFOLIO_DATA\s*=\s*(\{.*?\});\s*//\s*PORTFOLIO_DATA_END",
                            txt,
                            re.S,
                        )
                        doc = json.loads(m.group(1)) if m else None
                except (OSError, json.JSONDecodeError, ValueError):
                    doc = None
                if not isinstance(doc, dict) or not isinstance(doc.get("items"), list):
                    continue
                upd = str(doc.get("updated_at") or "").strip()
                day = upd[:10] if len(upd) >= 10 and upd[4] == "-" else None
                if not day:
                    continue
                comps_map: Dict[str, Dict[str, Any]] = {}
                for it in doc["items"]:
                    if not isinstance(it, dict):
                        continue
                    slug = canonical_comp_slug(str(it.get("slug") or ""))
                    if not slug:
                        continue
                    rk = it.get("rank")
                    tot = it.get("total_teams")
                    if not (isinstance(rk, int) and isinstance(tot, int) and rk > 0 and tot > 0):
                        continue
                    comps_map[slug] = {
                        "rank": rk,
                        "total_teams": tot,
                        "my_public": _parse_float(it.get("best_score")),
                        "group": "board" if slug in PRIMARY_BOARD_SLUGS else "egguo_other",
                    }
                if comps_map:
                    self._history_by_date[day] = {"date": day, "source": "portfolio_seed", "comps": comps_map}

    def _save_standings_history_locked(self) -> None:
        if not self._history_path or not self._history_by_date:
            return
        try:
            self._history_path.parent.mkdir(parents=True, exist_ok=True)
            dates = sorted(self._history_by_date.keys())[-90:]
            lines = [
                json.dumps(self._history_by_date[d], ensure_ascii=False, separators=(",", ":"))
                for d in dates
            ]
            tmp = self._history_path.with_suffix(".jsonl.tmp")
            tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
            tmp.replace(self._history_path)
        except OSError:
            pass

    def _update_today_history_and_deltas(
        self,
        benchmarks: Dict[str, Dict[str, Any]],
        now: float,
    ) -> None:
        today = datetime.fromtimestamp(now, tz=_CST_TZ).date().isoformat()
        comps_today: Dict[str, Dict[str, Any]] = {}
        for slug, b in benchmarks.items():
            if slug != b.get("competition") or b.get("group") not in {"board", "egguo_other"}:
                continue
            rk = b.get("rank")
            tot = b.get("total_teams")
            if isinstance(rk, int) and isinstance(tot, int) and rk > 0 and tot > 0:
                comps_today[slug] = {
                    "rank": rk,
                    "total_teams": tot,
                    "my_public": b.get("my_public") if _is_finite_num(b.get("my_public")) else b.get("primary_public"),
                    "group": b.get("group"),
                }

        with self._lock:
            prev_dates = sorted(d for d in self._history_by_date.keys() if d < today)
            for slug, b in benchmarks.items():
                if slug != b.get("competition"):
                    continue
                cur_rk = b.get("rank")
                delta: Optional[int] = None
                delta_date: Optional[str] = None
                if isinstance(cur_rk, int) and cur_rk > 0:
                    for pd in reversed(prev_dates):
                        prec = (self._history_by_date[pd].get("comps") or {}).get(slug)
                        if isinstance(prec, dict) and isinstance(prec.get("rank"), int) and prec["rank"] > 0:
                            delta = int(prec["rank"]) - cur_rk
                            delta_date = pd
                            break
                b["rank_delta"] = delta
                b["rank_delta_date"] = delta_date

            if comps_today:
                existing = self._history_by_date.get(today)
                if not existing or existing.get("comps") != comps_today:
                    self._history_by_date[today] = {"date": today, "source": "live", "comps": comps_today}
                    self._save_standings_history_locked()

    def get_standings_history(self, limit_days: int = 60) -> List[Dict[str, Any]]:
        with self._lock:
            dates = sorted(self._history_by_date.keys())[-max(1, int(limit_days)) :]
            return [
                {
                    "date": d,
                    "comps": dict(self._history_by_date[d].get("comps") or {}),
                }
                for d in dates
            ]

    @staticmethod
    def _norm_harvest_path(raw: Any) -> str:
        text = str(raw or "").strip()
        if not text:
            return ""
        try:
            return str(Path(text).resolve())
        except OSError:
            return text

    def build_harvest_queue(
        self,
        benchmarks: Dict[str, Dict[str, Any]],
        all_runs: List[Dict[str, Any]],
        now: float,
        harvest_jobs: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Split unsynced winning candidates into `confirmed` (hard LB / Type A local) vs `pending_verify` (Type B/C local)."""
        confirmed_by_slug: Dict[str, Dict[str, Any]] = {}
        pending_by_slug: Dict[str, Dict[str, Any]] = {}
        recent_cutoff = now - 14 * 86400.0

        for r in all_runs:
            slug = canonical_comp_slug(str(r.get("competition") or ""))
            if not slug:
                continue
            bm = benchmarks.get(slug)
            if not bm or bm.get("ended"):
                continue
            direction = str(bm.get("direction") or r.get("metric_mode") or "max").lower()
            primary_pub = bm.get("primary_public")
            is_type_a = slug in _TYPE_A_DETERMINISTIC_SLUGS
            tol = 1e-9

            def _strictly_beats(cand_val: Optional[float], ref_val: Optional[float]) -> bool:
                if not _is_finite_num(cand_val) or not _is_finite_num(ref_val):
                    return False
                c, ref = float(cand_val), float(ref_val)
                return (c < ref - tol) if direction == "min" else (c > ref + tol)

            # 1a. Confirmed via MID pool public LB strictly beating primary zhitaoz score
            psub = r.get("best_public_submission") if "best_public_submission" in r else ({"public_score": r.get("best_public_score"), "candidate_id": r.get("best_public_candidate_id") or r.get("chosen_candidate_id"), "artifact_path": r.get("best_public_artifact_path"), "phase": "scored", "submission_status": "complete", "artifact_fingerprint": None} if r.get("best_public_artifact_path") else None); run_pub = psub.get("public_score") if isinstance(psub, dict) else None
            if isinstance(psub, dict) and psub.get("artifact_path") and ("best_public_submission" not in r or psub.get("artifact_fingerprint")) and _strictly_beats(run_pub, primary_pub):
                cand_score = float(run_pub)
                prev = confirmed_by_slug.get(slug)
                if prev is None or is_better_score(cand_score, prev["candidate_score"], direction):
                    confirmed_by_slug[slug] = {
                        "competition": slug,
                        "title": bm.get("title") or slug,
                        "direction": direction,
                        "source": "mid_public",
                        "primary_public": float(primary_pub),
                        "candidate_score": cand_score, "public_score": cand_score, "main_promotion_eligible": bool(psub.get("artifact_fingerprint")), "scored_record": {**psub, "source": "mid_public"}, "submission_ref": psub.get("submission_ref"), "kernel_version": psub.get("kernel_version"), "artifact_fingerprint": psub.get("artifact_fingerprint"),
                        "gain": round(abs(cand_score - float(primary_pub)), 8),
                        "run_id": r.get("run_id"),
                        "run_name": r.get("name"),
                        "candidate_id": psub.get("candidate_id"), "artifact_path": psub.get("artifact_path"),
                        "rank": bm.get("rank"),
                        "total_teams": bm.get("total_teams"),
                        "deadline": bm.get("deadline"),
                        "is_kernels_only": bool(bm.get("kernels_only") or r.get("is_kernels_only")),
                    }

            # 1b. Confirmed via deterministic Type A local deliverable score strictly beating primary_pub
            # Guard against mismatched metric direction (e.g. legacy invsqrt_cost mode=min on max comp)
            # and partial sub-slice runs (e.g. squares-slice20 scoring 0.45 vs full-set 22.08).
            run_deliv = r.get("best_deliverable_score")
            run_mode = str(r.get("metric_mode") or "").lower()
            run_name_low = str(r.get("name") or "").lower()
            metric_low = str(r.get("metric_name") or "").lower()
            is_slice_run = "slice" in run_name_low or "slice" in metric_low
            mode_matches = not run_mode or run_mode == direction
            scale_sane = True
            if _is_finite_num(run_deliv) and _is_finite_num(primary_pub):
                p_abs = abs(float(primary_pub))
                if p_abs > 1e-9 and abs(float(run_deliv) - float(primary_pub)) > p_abs * 0.5:
                    scale_sane = False
            if is_type_a and mode_matches and not is_slice_run and scale_sane and _strictly_beats(run_deliv, primary_pub):
                cand_score = float(run_deliv)
                prev = confirmed_by_slug.get(slug)
                if prev is None or is_better_score(cand_score, prev["candidate_score"], direction):
                    confirmed_by_slug[slug] = {
                        "competition": slug,
                        "title": bm.get("title") or slug,
                        "direction": direction,
                        "source": "type_a_local",
                        "primary_public": float(primary_pub),
                        "candidate_score": cand_score, "public_score": cand_score, "main_promotion_eligible": True, "scored_record": {"public_score": cand_score, "phase": "scored", "submission_status": "complete", "source": "type_a_local"},
                        "gain": round(abs(cand_score - float(primary_pub)), 8),
                        "run_id": r.get("run_id"),
                        "run_name": r.get("name"),
                        "candidate_id": r.get("best_deliverable_candidate_id"),
                        "artifact_path": r.get("best_deliverable_artifact_path"),
                        "rank": bm.get("rank"),
                        "total_teams": bm.get("total_teams"),
                        "deadline": bm.get("deadline"),
                        "is_kernels_only": bool(bm.get("kernels_only") or r.get("is_kernels_only")),
                    }

            # 2. Pending verify: recent Type B/C deliverable gain over run baseline not yet confirmed on Public LB
            act_ts = float(r.get("last_activity_epoch") or r.get("started_epoch") or 0.0)
            if (
                not is_type_a
                and act_ts >= recent_cutoff
                and bool(r.get("has_non_baseline_deliverable_gain"))
                and _is_finite_num(run_deliv)
                and not _strictly_beats(run_pub, primary_pub)
            ):
                prev_p = pending_by_slug.get(slug)
                if prev_p is None or act_ts > prev_p["activity_epoch"]:
                    pending_by_slug[slug] = {
                        "competition": slug,
                        "title": bm.get("title") or slug,
                        "direction": direction,
                        "primary_public": primary_pub,
                        "local_score": float(run_deliv),
                        "local_baseline": r.get("baseline_score"),
                        "local_delta": r.get("delta_deliverable_vs_baseline"),
                        "metric_name": r.get("metric_name"),
                        "run_id": r.get("run_id"),
                        "run_name": r.get("name"),
                        "candidate_id": r.get("best_deliverable_candidate_id"),
                        "artifact_path": r.get("best_deliverable_artifact_path"),
                        "deadline": bm.get("deadline"),
                        "is_kernels_only": bool(bm.get("kernels_only") or r.get("is_kernels_only")), "main_promotion_eligible": False, "calibration_only": True,
                        "activity_epoch": act_ts,
                    }

        for slug in list(pending_by_slug.keys()):
            if slug in confirmed_by_slug:
                del pending_by_slug[slug]

        # Exclude already-scored harvest candidates AFTER picking the latest run per slug
        # so older superseded runs in the 14-day window cannot resurface into pending_verify.
        if harvest_jobs:
            primary_owner = (getattr(self, "_kaggle_owner", "zhitaoz") or "zhitaoz").strip().lower() or "zhitaoz"
            scored_artifacts: set[Tuple[str, str]] = set()
            scored_candidates: set[Tuple[str, str, str]] = set()
            primary_scored_artifacts: set[Tuple[str, str]] = set()
            primary_scored_candidates: set[Tuple[str, str, str]] = set()
            primary_scored_fps: set[Tuple[str, str]] = set()
            for job in harvest_jobs:
                if not isinstance(job, dict) or str(job.get("phase") or "") != "scored":
                    continue
                j_slug = canonical_comp_slug(str(job.get("competition") or "")); bm_j = benchmarks.get(j_slug) or {}
                if j_slug and not bm_j.get("ended") and str(job.get("kaggle_owner") or "").strip().lower() not in ("", "zhitaoz") and _is_finite_num(job.get("public_score")) and _is_finite_num(bm_j.get("primary_public")) and is_better_score(float(job["public_score"]), float(bm_j["primary_public"]), str(bm_j.get("direction") or "max")) and (j_slug not in confirmed_by_slug or is_better_score(float(job["public_score"]), confirmed_by_slug[j_slug]["candidate_score"], str(bm_j.get("direction") or "max"))): confirmed_by_slug[j_slug] = {"competition": j_slug, "title": bm_j.get("title") or j_slug, "direction": str(bm_j.get("direction") or "max").lower(), "source": "mid_public", "primary_public": float(bm_j["primary_public"]), "candidate_score": float(job["public_score"]), "public_score": float(job["public_score"]), "main_promotion_eligible": bool(job.get("artifact_fingerprint")), "scored_record": {"public_score": float(job["public_score"]), "phase": "scored", "submission_status": job.get("submission_status") or "complete", "source": "mid_public", "submission_ref": job.get("submission_ref"), "kernel_version": job.get("kernel_version"), "artifact_fingerprint": job.get("artifact_fingerprint")}, "submission_ref": job.get("submission_ref"), "kernel_version": job.get("kernel_version"), "artifact_fingerprint": job.get("artifact_fingerprint"), "gain": round(abs(float(job["public_score"]) - float(bm_j["primary_public"])), 8), "run_id": job.get("run_id"), "run_name": job.get("run_name"), "candidate_id": job.get("candidate_id"), "artifact_path": job.get("artifact_path"), "deadline": bm_j.get("deadline"), "is_kernels_only": bool(job.get("is_kernels_only") or bm_j.get("kernels_only"))}; pending_by_slug.pop(j_slug, None)
                if not j_slug:
                    continue
                j_art = self._norm_harvest_path(job.get("artifact_path"))
                j_run = str(job.get("run_id") or "").strip()
                j_cand = str(job.get("candidate_id") or "").strip()
                j_fp = str(job.get("artifact_fingerprint") or "").strip()
                j_owner = str(job.get("kaggle_owner") or "").strip().lower()
                if j_art:
                    scored_artifacts.add((j_slug, j_art))
                if j_run:
                    scored_candidates.add((j_slug, j_run, j_cand))
                if j_owner in ("", primary_owner):
                    if j_art:
                        primary_scored_artifacts.add((j_slug, j_art))
                    if j_run:
                        primary_scored_candidates.add((j_slug, j_run, j_cand))
                    if j_fp:
                        primary_scored_fps.add((j_slug, j_fp))

            for slug, entry in list(confirmed_by_slug.items()):
                e_art = self._norm_harvest_path(entry.get("artifact_path"))
                e_run = str(entry.get("run_id") or "").strip()
                e_cand = str(entry.get("candidate_id") or "").strip()
                e_fp = str(entry.get("artifact_fingerprint") or "").strip()
                if (
                    (e_art and (slug, e_art) in primary_scored_artifacts)
                    or (e_fp and (slug, e_fp) in primary_scored_fps)
                    or (e_run and (slug, e_run, e_cand) in primary_scored_candidates)
                    or (e_run and (slug, e_run, "") in primary_scored_candidates)
                ):
                    del confirmed_by_slug[slug]

            for slug, entry in list(pending_by_slug.items()):
                e_art = self._norm_harvest_path(entry.get("artifact_path"))
                e_run = str(entry.get("run_id") or "").strip()
                e_cand = str(entry.get("candidate_id") or "").strip()
                if (
                    (e_art and (slug, e_art) in scored_artifacts)
                    or (e_run and (slug, e_run, e_cand) in scored_candidates)
                    or (e_run and (slug, e_run, "") in scored_candidates)
                ):
                    del pending_by_slug[slug]

        for entry in confirmed_by_slug.values():
            bm_e = benchmarks.get(entry["competition"]) or {}
            all_best = bm_e.get("my_public")
            e_dir = str(entry.get("direction") or bm_e.get("direction") or "max").lower()
            entry["all_accounts_best"] = float(all_best) if _is_finite_num(all_best) else None
            if entry.get("source") == "mid_public":
                entry["already_on_any_account"] = True
            else:
                c_sc = entry.get("candidate_score")
                beats_all = (
                    _is_finite_num(c_sc)
                    and _is_finite_num(all_best)
                    and ((float(c_sc) < float(all_best) - 1e-9) if e_dir == "min" else (float(c_sc) > float(all_best) + 1e-9))
                )
                entry["already_on_any_account"] = bool(_is_finite_num(all_best) and not beats_all)

        for entry in pending_by_slug.values():
            bm_e = benchmarks.get(entry["competition"]) or {}
            all_best = bm_e.get("my_public")
            entry["all_accounts_best"] = float(all_best) if _is_finite_num(all_best) else None

        confirmed = sorted(
            confirmed_by_slug.values(),
            key=lambda x: (0 if x["source"] == "mid_public" else 1, x.get("deadline") or "9999", x["competition"]),
        )
        pending = sorted(
            pending_by_slug.values(),
            key=lambda x: (x.get("deadline") or "9999", -x["activity_epoch"]),
        )
        return {"confirmed": confirmed, "pending_verify": pending}

    def _save_disk_cache(self) -> None:
        if not self._cache_path:
            return
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._cache_path.with_suffix(".tmp")
            payload = {
                "open_source": self._os_cache,
                "standings": self._lb_cache,
                "egguo": self._egguo_cache,
            }
            tmp.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp, self._cache_path)
        except OSError:
            pass

    def _portfolio_files_sig(self) -> Tuple[Tuple[str, int, int], ...]:
        sig = []
        if self._portfolio_dir:
            for name in ("KAGGLE_PORTFOLIO_DATA.json", "KAGGLE_PORTFOLIO_TARGETS.html"):
                p = self._portfolio_dir / name
                try:
                    st = p.stat()
                    sig.append((name, int(st.st_mtime_ns), int(st.st_size)))
                except OSError:
                    sig.append((name, 0, 0))
        if self._egguo_registry_path:
            try:
                st = self._egguo_registry_path.stat()
                sig.append(("BASELINE_REGISTRY.json", int(st.st_mtime_ns), int(st.st_size)))
            except OSError:
                sig.append(("BASELINE_REGISTRY.json", 0, 0))
        return tuple(sig)

    def _refresh_local_locked(self, now: float) -> None:
        sig = self._portfolio_files_sig()
        if sig != self._portfolio_sig:
            egguo_map = load_egguo_registry(self._egguo_registry_path)
            self._portfolio_updated_at, pf_map = load_portfolio_snapshot(self._portfolio_dir)
            merged = dict(egguo_map)
            for slug, pf_entry in pf_map.items():
                if slug in merged:
                    # Prefer newer portfolio snapshot fields, filling missing deadline/baseline from egguo
                    base = dict(merged[slug])
                    for k, v in pf_entry.items():
                        if v is not None or k in {"has_numeric_lb", "egguo_tracked", "kernels_only"}:
                            base[k] = v
                    merged[slug] = base
                else:
                    merged[slug] = pf_entry
            self._portfolio_map = merged
            self._portfolio_sig = sig

        if self._manifest_at == 0.0 or (now - self._manifest_at) >= 300.0:
            self._manifest_map = scan_local_public_manifests(self._roots)
            self._manifest_at = now

        if self._owned_refs_at == 0.0 or (now - self._owned_refs_at) >= 60.0:
            self._owned_refs = scan_owned_submission_refs(
                self._roots,
                gen2_state_dir=self._gen2_state_dir,
                harvest_jobs_path=self._harvest_jobs_path,
            )
            self._owned_refs_at = now

        if self._score_latencies_at == 0.0 or (now - self._score_latencies_at) >= 60.0:
            self._score_latencies = scan_competition_score_latencies(
                self._roots,
                gen2_state_dir=self._gen2_state_dir,
                harvest_jobs_path=self._harvest_jobs_path,
            )
            self._score_latencies_at = now

    def invalidate_live_competition(self, slug: str) -> None:
        """Mark a competition's cached live standings stale so the next poll refreshes it immediately."""
        canon = canonical_comp_slug(slug)
        if not canon:
            return
        with self._lock:
            rec = self._lb_cache.get(canon)
            if isinstance(rec, dict):
                rec["fetched_at"] = 0.0
            self._last_bg_attempt = 0.0

    def _maybe_trigger_bg_refresh_locked(
        self,
        targets: List[Tuple[str, str, bool, bool]],
        now: float,
    ) -> None:
        """targets: list of (slug, direction, is_active, is_ended)."""
        if not self._enable_live or self._refresh_in_flight:
            return
        if self._last_bg_attempt > 0.0 and (now - self._last_bg_attempt) < 90.0:
            return

        has_egguo_source = self._custom_egguo_fetcher or (_load_egguo_credentials() is not None)
        egguo_at = float(self._egguo_cache.get("fetched_at") or 0.0) if isinstance(self._egguo_cache, dict) else 0.0
        need_egguo = has_egguo_source and (egguo_at == 0.0 or (now - egguo_at) >= self._live_ttl)

        stale_lb: List[Tuple[str, str]] = []
        stale_os: List[Tuple[str, str]] = []
        for slug, direction, is_active, is_ended in targets:
            ttl = self._active_ttl if is_active else (6 * 3600.0 if is_ended else self._live_ttl)
            lb_rec = self._lb_cache.get(slug)
            lb_at = float(lb_rec.get("fetched_at") or 0.0) if isinstance(lb_rec, dict) else 0.0
            lb_missing_medals = (
                isinstance(lb_rec, dict)
                and _is_finite_num(lb_rec.get("lb_top1"))
                and "lb_gold" not in lb_rec
            )
            lb_missing_pool = bool(
                self._kaggle_pool_path is not None
                and not self._custom_standings_fetcher
                and isinstance(lb_rec, dict)
                and (
                    not lb_rec.get("pool_checked")
                    or int(lb_rec.get("pool_ownership_v") or 0) < _POOL_OWNERSHIP_SCHEMA_VERSION
                )
            )
            lb_needs_schema = (
                not isinstance(lb_rec, dict)
                or lb_missing_medals
                or lb_missing_pool
                or ((not is_ended) and "subs_ok" not in lb_rec)
            )
            if lb_at == 0.0 or lb_needs_schema or (now - lb_at) >= ttl:
                stale_lb.append((slug, direction))

            os_rec = self._os_cache.get(slug)
            os_at = float(os_rec.get("fetched_at") or 0.0) if isinstance(os_rec, dict) else 0.0
            os_ttl = 6 * 3600.0 if is_ended else self._live_ttl
            os_needs_schema = (not is_ended) and (not isinstance(os_rec, dict) or "max_daily_submissions" not in os_rec)
            if os_at == 0.0 or os_needs_schema or (now - os_at) >= os_ttl:
                stale_os.append((slug, direction))

        if not need_egguo and not stale_lb and not stale_os:
            return

        self._refresh_in_flight = True
        self._last_bg_attempt = now

        def _worker() -> None:
            try:
                updated = False
                lb_queue = list(stale_lb)
                os_queue = list(stale_os)

                if need_egguo:
                    try:
                        eg_res = self._egguo_fetcher(self._proxy_url, 25.0)
                    except Exception:
                        eg_res = None
                    if isinstance(eg_res, dict) and isinstance(eg_res.get("competitions"), dict):
                        with self._lock:
                            self._egguo_cache = eg_res
                            updated = True
                            seen_lb = {s for s, _ in lb_queue}
                            seen_os = {s for s, _ in os_queue}
                            for slug, rec in eg_res["competitions"].items():
                                if not isinstance(rec, dict) or not rec.get("has_numeric_lb"):
                                    continue
                                eff_dir = rec.get("direction") or "max"
                                if slug not in seen_lb:
                                    old_lb = self._lb_cache.get(slug)
                                    old_at = float(old_lb.get("fetched_at") or 0.0) if isinstance(old_lb, dict) else 0.0
                                    if old_at == 0.0:
                                        lb_queue.append((slug, eff_dir))
                                        seen_lb.add(slug)
                                if slug not in seen_os:
                                    old_os = self._os_cache.get(slug)
                                    old_at = float(old_os.get("fetched_at") or 0.0) if isinstance(old_os, dict) else 0.0
                                    if old_at == 0.0:
                                        os_queue.append((slug, eff_dir))
                                        seen_os.add(slug)

                def _merge_lb(old: Optional[Dict[str, Any]], new: Dict[str, Any]) -> Dict[str, Any]:
                    merged = dict(new)
                    if isinstance(old, dict):
                        if not merged.get("subs_ok"):
                            if old.get("recent_submissions") is not None:
                                merged["recent_submissions"] = old["recent_submissions"]
                                merged["subs_fetched_at"] = old.get("subs_fetched_at") or old.get("fetched_at")
                            if merged.get("subs") is None and old.get("subs") is not None:
                                merged["subs"] = old["subs"]
                            if merged.get("my_public") is None and old.get("my_public") is not None:
                                merged["my_public"] = old["my_public"]
                        if (
                            not merged.get("pool_checked")
                            and old.get("pool_checked")
                            and int(old.get("pool_ownership_v") or 0) >= _POOL_OWNERSHIP_SCHEMA_VERSION
                        ):
                            for pk in (
                                "pool_checked",
                                "pool_ownership_v",
                                "pool_public",
                                "pool_account",
                                "pool_rank",
                                "pool_accounts",
                            ):
                                if pk in old:
                                    merged[pk] = old[pk]
                        if merged.get("lb_top1") is None and old.get("lb_top1") is not None:
                            for k in (
                                "lb_top1",
                                "lb_top10",
                                "lb_gold",
                                "lb_silver",
                                "lb_bronze",
                                "lb_gold_rank",
                                "lb_silver_rank",
                                "lb_bronze_rank",
                                "rank",
                                "pool_rank",
                                "total_teams",
                            ):
                                if merged.get(k) is None and old.get(k) is not None:
                                    merged[k] = old[k]
                    return merged

                def _merge_os(old: Optional[Dict[str, Any]], new: Dict[str, Any]) -> Dict[str, Any]:
                    merged = dict(new)
                    if isinstance(old, dict):
                        if merged.get("kernels_ok") is False and not merged.get("candidates") and old.get("candidates"):
                            merged["candidates"] = old["candidates"]
                        for k in (
                            "max_daily_submissions",
                            "num_scored_submissions",
                            "only_allow_kernel_submissions",
                            "submissions_disabled",
                            "deadline",
                        ):
                            if merged.get(k) is None and old.get(k) is not None:
                                merged[k] = old[k]
                    return merged

                def _call_lb(slug: str, direction: str) -> Optional[Dict[str, Any]]:
                    if self._custom_standings_fetcher:
                        return self._standings_fetcher(slug, direction, self._proxy_url, 15.0)
                    time.sleep(0.35)
                    with self._lock:
                        owned_refs_snap = set(self._owned_refs) if self._kaggle_pool_path is not None else None
                    return fetch_kaggle_live_standings(
                        slug,
                        direction,
                        self._proxy_url,
                        15.0,
                        pool_path=self._kaggle_pool_path,
                        primary_owner=self._kaggle_owner,
                        owned_refs=owned_refs_snap,
                    )

                def _call_os(slug: str, direction: str) -> Optional[Dict[str, Any]]:
                    if not self._custom_live_fetcher:
                        time.sleep(0.25)
                    return self._live_fetcher(slug, direction, self._proxy_url, 12.0)

                def _run_batch(
                    pool: ThreadPoolExecutor,
                    lb_items: List[Tuple[str, str]],
                    os_items: List[Tuple[str, str]],
                ) -> bool:
                    batch_updated = False
                    lb_futs = [(slug, direction, pool.submit(_call_lb, slug, direction)) for slug, direction in lb_items]
                    for slug, direction, fut in lb_futs:
                        try:
                            res = fut.result(timeout=45.0)
                        except Exception:
                            res = None
                        if isinstance(res, dict):
                            with self._lock:
                                prev_pub = (self._lb_cache.get(slug) or {}).get("my_public"); self._lb_cache[slug] = _merge_lb(self._lb_cache.get(slug), res)
                                batch_updated = True
                            if self._on_lb_refresh is not None: self._on_lb_refresh(slug, direction, {**res, "_prev_my_public": prev_pub})

                    os_futs = [(slug, pool.submit(_call_os, slug, direction)) for slug, direction in os_items]
                    for slug, fut in os_futs:
                        try:
                            res = fut.result(timeout=30.0)
                        except Exception:
                            res = None
                        if isinstance(res, dict):
                            with self._lock:
                                self._os_cache[slug] = _merge_os(self._os_cache.get(slug), res)
                                batch_updated = True
                    return batch_updated

                primary_lb = [it for it in lb_queue if it[0] in _PRIORITY_SYNC_SLUGS]
                primary_os = [it for it in os_queue if it[0] in _PRIORITY_SYNC_SLUGS]
                other_lb = [it for it in lb_queue if it[0] not in _PRIORITY_SYNC_SLUGS]
                other_os = [it for it in os_queue if it[0] not in _PRIORITY_SYNC_SLUGS]

                with ThreadPoolExecutor(max_workers=2) as pool:
                    # Finish primary 13 board competitions (both LB/submissions and daily limits) first
                    if primary_lb or primary_os:
                        if _run_batch(pool, primary_lb, primary_os):
                            updated = True
                            with self._lock:
                                self._save_disk_cache()
                    if other_lb or other_os:
                        if _run_batch(pool, other_lb, other_os):
                            updated = True

                if updated:
                    with self._lock:
                        self._save_disk_cache()
            finally:
                with self._lock:
                    self._refresh_in_flight = False

        threading.Thread(target=_worker, name="rsi-board-kaggle-sync", daemon=True).start()

    def build_benchmarks(
        self,
        all_runs: List[Dict[str, Any]],
        active_statuses: set[str],
        harvest_jobs: Optional[List[Dict[str, Any]]] = None,
        gen2_runs: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
        """Return (benchmarks_by_slug, ordered_standings, sync_status) without blocking."""
        now = self._clock()
        observed_accounts_by_slug: Dict[str, List[str]] = {}
        harvest_pub_candidates: Dict[str, List[Tuple[float, str]]] = {}
        live_owned_refs: set[str] = set()
        for job in harvest_jobs or []:
            if not isinstance(job, dict):
                continue
            j_ref = str(job.get("submission_ref") or "").strip()
            if j_ref and re.fullmatch(r"\d{6,}", j_ref):
                live_owned_refs.add(j_ref)
            j_slug = canonical_comp_slug(str(job.get("competition") or ""))
            if not j_slug:
                continue
            if job.get("phase") == "scored" or _is_finite_num(job.get("public_score")):
                owner = str(job.get("kaggle_owner") or self._kaggle_owner).strip()
                if owner and owner not in observed_accounts_by_slug.setdefault(j_slug, []):
                    observed_accounts_by_slug[j_slug].append(owner)
                if job.get("phase") == "scored" and _is_finite_num(job.get("public_score")):
                    harvest_pub_candidates.setdefault(j_slug, []).append(
                        (float(job["public_score"]), owner or self._kaggle_owner)
                    )
        gen2_pub_candidates: Dict[str, List[Tuple[float, str]]] = {}
        for gr in gen2_runs or []:
            if not isinstance(gr, dict):
                continue
            plb = gr.get("public_lb_verified")
            if not isinstance(plb, dict) or not _is_finite_num(plb.get("score")):
                continue
            g_ref = str(plb.get("ref") or "").strip()
            if g_ref and re.fullmatch(r"\d{6,}", g_ref):
                live_owned_refs.add(g_ref)
            g_slug = canonical_comp_slug(str(gr.get("competition") or ""))
            if not g_slug:
                continue
            g_acct = str(plb.get("account") or "").strip()
            gen2_pub_candidates.setdefault(g_slug, []).append((float(plb["score"]), g_acct))
        with self._lock:
            self._refresh_local_locked(now)
            if live_owned_refs:
                self._owned_refs |= live_owned_refs
            portfolio = {k: dict(v) for k, v in self._portfolio_map.items()}
            manifests = {k: dict(v) for k, v in self._manifest_map.items()}
            live_os = {k: dict(v) for k, v in self._os_cache.items()}
            live_lb = {k: dict(v) for k, v in self._lb_cache.items()}
            score_latencies = {k: dict(v) for k, v in self._score_latencies.items()}
            egguo_fetched_at = float(self._egguo_cache.get("fetched_at") or 0.0) if isinstance(self._egguo_cache, dict) else 0.0
            live_egguo_comps = (
                {k: dict(v) for k, v in (self._egguo_cache.get("competitions") or {}).items() if isinstance(v, dict)}
                if isinstance(self._egguo_cache, dict)
                else {}
            )
            in_flight = self._refresh_in_flight

        for slug, eg in live_egguo_comps.items():
            if slug in portfolio:
                merged_pf = dict(portfolio[slug])
                for k in ("title", "direction", "egguo_status", "deadline", "open_source_candidates"):
                    if eg.get(k):
                        merged_pf[k] = eg[k]
                if "has_numeric_lb" in eg:
                    merged_pf["has_numeric_lb"] = bool(eg["has_numeric_lb"])
                if _is_finite_num(eg.get("lb_top1")):
                    merged_pf["lb_top1"] = float(eg["lb_top1"])
                if isinstance(eg.get("total_teams"), int) and eg["total_teams"] > 0:
                    merged_pf["total_teams"] = eg["total_teams"]
                merged_pf["egguo_tracked"] = True
                portfolio[slug] = merged_pf
            else:
                portfolio[slug] = {
                    "competition": slug,
                    "title": eg.get("title") or slug,
                    "direction": eg.get("direction") or "max",
                    "has_numeric_lb": bool(eg.get("has_numeric_lb")),
                    "egguo_status": eg.get("egguo_status"),
                    "my_public_snapshot": None,
                    "baseline_public": None,
                    "lb_top1": eg.get("lb_top1"),
                    "lb_top10": None,
                    "rank": None,
                    "total_teams": eg.get("total_teams"),
                    "subs": 0,
                    "deadline": eg.get("deadline"),
                    "reward": None,
                    "kernels_only": False,
                    "unjoined_note": None if eg.get("has_numeric_lb") else "未加入/无数值榜",
                    "open_source_candidates": eg.get("open_source_candidates") or [],
                    "portfolio_updated_at": None,
                    "portfolio_order_id": 900,
                    "egguo_tracked": True,
                }

        rsi_agg: Dict[str, Dict[str, Any]] = {}
        for r in all_runs:
            slug = canonical_comp_slug(str(r.get("competition") or ""))
            if not slug:
                continue
            agg = rsi_agg.setdefault(
                slug,
                {
                    "active_count": 0,
                    "non_mlebench_active": 0,
                    "total_runs": 0,
                    "mode": str(r.get("metric_mode") or "").lower() or None,
                    "metric_name": str(r.get("metric_name") or "") or None,
                    "live_public_best": None,
                    "live_public_account": None,
                    "active_local_best": None,
                    "active_local_delta": None,
                    "active_local_metric": None,
                    "active_local_mode": None,
                    "mid_daily_limit": None,
                    "mid_used_today": None,
                    "mid_checked_epoch": None,
                    "mid_submissions_disabled": None,
                    "active_mid": None,
                },
            )
            agg["total_runs"] += 1
            is_act = r.get("effective_status") in active_statuses
            if is_act:
                agg["active_count"] += 1
                if not r.get("is_mlebench"):
                    agg["non_mlebench_active"] += 1
                if r.get("metric_mode"):
                    agg["mode"] = str(r["metric_mode"]).lower()
                if r.get("metric_name"):
                    agg["metric_name"] = str(r["metric_name"])

            r_daily = r.get("daily_limit")
            r_chk = _parse_float(r.get("mid_quota_checked_epoch")) or _parse_float(r.get("last_activity_epoch")) or 0.0
            if isinstance(r_daily, int) and r_daily > 0:
                prev_chk = agg["mid_checked_epoch"] or 0.0
                if agg["mid_daily_limit"] is None or r_chk >= prev_chk:
                    agg["mid_daily_limit"] = r_daily
                    if isinstance(r.get("used_today"), int):
                        agg["mid_used_today"] = r.get("used_today")
                    agg["mid_checked_epoch"] = r_chk or None
                    if isinstance(r.get("submissions_disabled"), bool):
                        agg["mid_submissions_disabled"] = r.get("submissions_disabled")

            if is_act and r.get("mid_enabled"):
                prev_am = agg["active_mid"]
                if prev_am is None or r_chk >= (prev_am.get("_checked") or 0.0):
                    agg["active_mid"] = {
                        "run_id": r.get("run_id"),
                        "run_name": r.get("name"),
                        "used_mid": r.get("used_mid"),
                        "max_mid": r.get("max_mid"),
                        "remaining_mid": r.get("remaining_mid"),
                        "reserve_final": r.get("mid_reserve_final"),
                        "in_flight_phase": r.get("mid_in_flight_phase"),
                        "deduped_saved": r.get("mid_deduped_saved") or 0,
                        "_checked": r_chk,
                    }

            mode = agg["mode"] or portfolio.get(slug, {}).get("direction") or "max"
            pub = r.get("best_public_score")
            if is_better_score(pub, agg["live_public_best"], mode):
                agg["live_public_best"] = float(pub)
                psub_raw = r.get("best_public_submission") if isinstance(r.get("best_public_submission"), dict) else None
                agg["live_public_account"] = (
                    str((psub_raw or {}).get("kaggle_owner") or (psub_raw or {}).get("account") or r.get("best_public_account") or "").strip()
                    or None
                )

            loc = r.get("best_local_score")
            if is_act and is_better_score(loc, agg["active_local_best"], mode):
                agg["active_local_best"] = float(loc)
                agg["active_local_delta"] = r.get("delta_vs_baseline")
                agg["active_local_metric"] = r.get("metric_name")
                agg["active_local_mode"] = r.get("metric_mode")

        all_slugs = set(portfolio.keys()) | set(rsi_agg.keys()) | set(live_lb.keys()) | set(gen2_pub_candidates.keys())
        bg_targets: List[Tuple[str, str, bool, bool]] = []
        benchmarks: Dict[str, Dict[str, Any]] = {}
        latest_lb_sync: float = 0.0
        latest_os_sync: float = 0.0

        def _pick_best_score_account(
            cands: Optional[List[Tuple[float, str]]],
            eff_dir: str,
        ) -> Tuple[Optional[float], Optional[str]]:
            best_sc: Optional[float] = None
            best_acct: Optional[str] = None
            for sc, acct in cands or []:
                if is_better_score(sc, best_sc, eff_dir):
                    best_sc = float(sc)
                    best_acct = str(acct or "").strip() or None
            return best_sc, best_acct

        for slug in sorted(all_slugs):
            pf = portfolio.get(slug, {})
            ra = rsi_agg.get(slug, {})
            lb_rec = live_lb.get(slug) if isinstance(live_lb.get(slug), dict) else None
            os_rec = live_os.get(slug) if isinstance(live_os.get(slug), dict) else None

            cur_spec = _CURATED_ITEM_BY_SLUG.get(slug)

            direction = (
                (lb_rec.get("direction") if lb_rec else None)
                or pf.get("direction")
                or ra.get("mode")
                or (cur_spec.get("direction") if cur_spec else None)
                or "max"
            )

            # Live Kaggle LB takes precedence over portfolio snapshot whenever present
            lb_top1 = lb_rec.get("lb_top1") if (lb_rec and _is_finite_num(lb_rec.get("lb_top1"))) else pf.get("lb_top1")
            lb_top10 = lb_rec.get("lb_top10") if (lb_rec and _is_finite_num(lb_rec.get("lb_top10"))) else pf.get("lb_top10")
            lb_gold = lb_rec.get("lb_gold") if (lb_rec and _is_finite_num(lb_rec.get("lb_gold"))) else None
            lb_silver = lb_rec.get("lb_silver") if (lb_rec and _is_finite_num(lb_rec.get("lb_silver"))) else None
            lb_bronze = lb_rec.get("lb_bronze") if (lb_rec and _is_finite_num(lb_rec.get("lb_bronze"))) else None
            primary_rank = lb_rec.get("rank") if (lb_rec and isinstance(lb_rec.get("rank"), int)) else pf.get("rank")
            rank = primary_rank
            total_teams = lb_rec.get("total_teams") if (lb_rec and isinstance(lb_rec.get("total_teams"), int)) else pf.get("total_teams")
            if total_teams is None and cur_spec and isinstance(cur_spec.get("team_count_fallback"), int):
                total_teams = cur_spec["team_count_fallback"]
            gold_rank_calc, silver_rank_calc, bronze_rank_calc = compute_medal_ranks(total_teams)
            lb_gold_rank = lb_rec.get("lb_gold_rank") if (lb_rec and isinstance(lb_rec.get("lb_gold_rank"), int)) else gold_rank_calc
            lb_silver_rank = lb_rec.get("lb_silver_rank") if (lb_rec and isinstance(lb_rec.get("lb_silver_rank"), int)) else silver_rank_calc
            lb_bronze_rank = lb_rec.get("lb_bronze_rank") if (lb_rec and isinstance(lb_rec.get("lb_bronze_rank"), int)) else bronze_rank_calc
            subs = lb_rec.get("subs") if (lb_rec and isinstance(lb_rec.get("subs"), int)) else pf.get("subs", 0)
            lb_fetched_at = float(lb_rec.get("fetched_at") or 0.0) if lb_rec else 0.0
            if lb_fetched_at > latest_lb_sync:
                latest_lb_sync = lb_fetched_at

            baseline_pub = pf.get("baseline_public")
            pf_my_pub = pf.get("my_public_snapshot")
            kaggle_live_my = lb_rec.get("my_public") if (lb_rec and _is_finite_num(lb_rec.get("my_public"))) else None
            pool_live_pub = lb_rec.get("pool_public") if (lb_rec and _is_finite_num(lb_rec.get("pool_public"))) else None
            live_rsi_pub = ra.get("live_public_best")
            gen2_pub, gen2_acct = _pick_best_score_account(gen2_pub_candidates.get(slug), direction)
            hv_pub, hv_acct = _pick_best_score_account(harvest_pub_candidates.get(slug), direction)

            # Primary account remains strictly scoped for harvest queue / promotion guard comparisons
            primary_public: Optional[float] = None
            my_public: Optional[float] = None
            my_public_source: Optional[str] = None
            my_public_account: Optional[str] = None
            if kaggle_live_my is not None:
                primary_public = float(kaggle_live_my)
                my_public = float(kaggle_live_my)
                my_public_source = "kaggle_live"
                my_public_account = self._kaggle_owner
            elif pf_my_pub is not None:
                primary_public = float(pf_my_pub)
                my_public = float(pf_my_pub)
                my_public_source = "portfolio"
                my_public_account = self._kaggle_owner

            pool_rk = lb_rec.get("pool_rank") if lb_rec else None
            valid_pool_rk = isinstance(pool_rk, int) and not isinstance(pool_rk, bool) and pool_rk > 0
            pool_tied_better_rank = (
                _is_finite_num(pool_live_pub)
                and _is_finite_num(my_public)
                and abs(float(pool_live_pub) - float(my_public)) <= 1e-12
                and valid_pool_rk
                and (rank is None or pool_rk < rank)
            )
            if is_better_score(pool_live_pub, my_public, direction) or pool_tied_better_rank:
                my_public = float(pool_live_pub)
                my_public_source = "test_pool"
                my_public_account = str(lb_rec.get("pool_account") or "").strip() or None
                if valid_pool_rk:
                    rank = pool_rk

            if is_better_score(live_rsi_pub, my_public, direction):
                my_public = float(live_rsi_pub)
                my_public_source = "live_rsi"
                my_public_account = ra.get("live_public_account")

            if is_better_score(gen2_pub, my_public, direction):
                my_public = float(gen2_pub)
                my_public_source = "gen2_live"
                my_public_account = gen2_acct

            if is_better_score(hv_pub, my_public, direction):
                my_public = float(hv_pub)
                eff_acct = hv_acct or self._kaggle_owner
                my_public_account = eff_acct
                my_public_source = (
                    "kaggle_live" if eff_acct.lower() == self._kaggle_owner.lower() else "test_pool"
                )

            pool_accounts_clean: Dict[str, Dict[str, Any]] = {}
            if lb_rec and isinstance(lb_rec.get("pool_accounts"), dict):
                for owner_key, pa_val in lb_rec["pool_accounts"].items():
                    if not isinstance(pa_val, dict) or not _is_finite_num(pa_val.get("score")):
                        continue
                    pa_rk = pa_val.get("rank")
                    pool_accounts_clean[str(owner_key)] = {
                        "score": float(pa_val["score"]),
                        "rank": pa_rk if isinstance(pa_rk, int) and not isinstance(pa_rk, bool) else None,
                    }

            my_public_is_test_account = bool(
                my_public is not None
                and (
                    my_public_source == "test_pool"
                    or (my_public_account and my_public_account.lower() != self._kaggle_owner.lower())
                )
            )

            merged_accounts: Dict[str, Dict[str, Any]] = {}
            if primary_public is not None:
                merged_accounts[self._kaggle_owner.lower()] = {
                    "account": self._kaggle_owner,
                    "score": float(primary_public),
                    "rank": primary_rank if isinstance(primary_rank, int) and not isinstance(primary_rank, bool) else None,
                }
            for owner_key, pa_info in pool_accounts_clean.items():
                ok = owner_key.lower()
                sc = float(pa_info["score"])
                rk = pa_info.get("rank")
                prev = merged_accounts.get(ok)
                if (
                    prev is None
                    or is_better_score(sc, prev["score"], direction)
                    or (
                        abs(sc - prev["score"]) <= 1e-12
                        and isinstance(rk, int)
                        and (prev["rank"] is None or rk < prev["rank"])
                    )
                ):
                    merged_accounts[ok] = {"account": owner_key, "score": sc, "rank": rk}
            if my_public is not None and my_public_account:
                mk = my_public_account.lower()
                m_sc = float(my_public)
                m_rk = rank if isinstance(rank, int) and not isinstance(rank, bool) else None
                prev = merged_accounts.get(mk)
                if prev is None or is_better_score(m_sc, prev["score"], direction):
                    merged_accounts[mk] = {
                        "account": my_public_account,
                        "score": m_sc,
                        "rank": m_rk if prev is None else (m_rk or prev["rank"]),
                    }
            account_standings = sorted(
                merged_accounts.values(),
                key=lambda x: (
                    -x["score"] if direction == "max" else x["score"],
                    x["rank"] if isinstance(x["rank"], int) else 10**9,
                    str(x["account"]).lower(),
                ),
            )

            # Open-Source Best: live Kaggle public notebook > local manifest > portfolio baseline
            os_best: Optional[float] = None
            os_source: Optional[str] = None
            os_ref: Optional[str] = None
            os_title: Optional[str] = None
            os_fetched_at: Optional[float] = None

            if os_rec and os_rec.get("candidates"):
                pick = _pick_best_open_source(os_rec["candidates"], direction, lb_top1)
                if pick:
                    os_best = float(pick["score"])
                    os_source = "kaggle_notebook"
                    os_ref = pick.get("ref")
                    os_title = pick.get("title")
                    os_fetched_at = float(os_rec.get("fetched_at") or 0.0) or None
                    if os_fetched_at and os_fetched_at > latest_os_sync:
                        latest_os_sync = os_fetched_at

            if os_best is None and pf.get("open_source_candidates"):
                pick = _pick_best_open_source(pf["open_source_candidates"], direction, lb_top1)
                if pick:
                    os_best = float(pick["score"])
                    os_source = "kaggle_notebook"
                    os_ref = pick.get("ref")
                    os_title = pick.get("title")
                    os_fetched_at = egguo_fetched_at or None

            if os_best is None:
                man = manifests.get(slug)
                if isinstance(man, dict) and man.get("candidates"):
                    pick = _pick_best_open_source(man["candidates"], direction, lb_top1)
                    if pick:
                        os_best = float(pick["score"])
                        os_source = "manifest_notebook"
                        os_ref = pick.get("ref")
                        os_title = pick.get("title")

            if os_best is None and _is_finite_num(baseline_pub):
                os_best = float(baseline_pub)
                os_source = "baseline"

            is_active = ra.get("active_count", 0) > 0
            has_numeric_lb = bool(
                pf.get("has_numeric_lb")
                or lb_top1 is not None
                or my_public is not None
                or os_best is not None
                or slug in PRIMARY_BOARD_SLUGS
            )
            eff_deadline = (
                pf.get("deadline")
                or (os_rec.get("deadline") if os_rec else None)
                or (cur_spec.get("deadline") if cur_spec else None)
            )
            dl_epoch = _parse_deadline_epoch(eff_deadline)
            is_past_deadline = bool(dl_epoch is not None and dl_epoch < now) or (pf.get("egguo_status") == "closed")
            is_ended_frozen = _is_ended_deadline(eff_deadline, now, grace_days=3.0)
            is_egguo_tracked = bool(pf.get("egguo_tracked")) or slug in PRIMARY_BOARD_SLUGS
            group = "board" if slug in PRIMARY_BOARD_SLUGS else ("egguo_other" if is_egguo_tracked else "other")

            os_max_daily = os_rec.get("max_daily_submissions") if os_rec else None
            eff_daily_limit = (
                int(os_max_daily)
                if isinstance(os_max_daily, int) and os_max_daily > 0
                else (
                    ra.get("mid_daily_limit")
                    or (cur_spec.get("max_daily_submissions_fallback") if cur_spec else None)
                )
            )
            os_num_scored = os_rec.get("num_scored_submissions") if os_rec else None
            eff_num_scored = int(os_num_scored) if isinstance(os_num_scored, int) and os_num_scored > 0 else None
            eff_kernels_only = bool(
                pf.get("kernels_only")
                or (os_rec.get("only_allow_kernel_submissions") is True if os_rec else False)
                or (cur_spec.get("kernels_only") is True if cur_spec else False)
            )
            eff_subs_disabled = bool(
                (os_rec.get("submissions_disabled") is True if os_rec else False)
                or (ra.get("mid_submissions_disabled") is True)
            )
            active_mid_clean = None
            if isinstance(ra.get("active_mid"), dict):
                active_mid_clean = {k: v for k, v in ra["active_mid"].items() if k != "_checked"}

            sub_quota = _compute_submission_quota(
                now=now,
                daily_limit=eff_daily_limit,
                recent_submissions=lb_rec.get("recent_submissions") if lb_rec else None,
                subs_synced_at=(
                    float(lb_rec.get("subs_fetched_at") or lb_rec.get("fetched_at") or 0.0) or None
                    if lb_rec
                    else None
                ),
                deadline_str=eff_deadline,
                is_past_deadline=is_past_deadline,
                submissions_disabled=eff_subs_disabled,
                num_scored_submissions=eff_num_scored,
                fallback_used_today=ra.get("mid_used_today"),
                fallback_checked_epoch=ra.get("mid_checked_epoch"),
                active_mid=active_mid_clean,
            )

            is_real_kaggle = has_numeric_lb and (
                slug in portfolio
                or slug in PRIMARY_BOARD_SLUGS
                or (
                    ra.get("non_mlebench_active", 0) > 0
                    and slug.lower() not in _NON_KAGGLE_SLUGS
                    and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]+", slug))
                )
            )
            if is_real_kaggle:
                bg_targets.append((slug, direction, is_active, is_ended_frozen))

            if group == "other" and my_public is None and os_best is None and lb_top1 is None:
                continue

            track_status = (
                "在跑"
                if is_active
                else (
                    pf.get("unjoined_note")
                    if not has_numeric_lb
                    else ("已截榜" if is_past_deadline else "在赛")
                )
            )

            obs_accts = list(observed_accounts_by_slug.get(slug) or [])
            has_any_subs = bool(
                (isinstance(subs, int) and subs > 0)
                or primary_public is not None
                or my_public is not None
                or obs_accts
            )
            if (isinstance(subs, int) and subs > 0 or primary_public is not None) and self._kaggle_owner not in obs_accts:
                obs_accts.insert(0, self._kaggle_owner)
            final_selection_status = evaluate_final_selection_status(
                slug,
                deadline_str=eff_deadline,
                now=now,
                has_submissions=has_any_subs,
                observed_accounts=obs_accts,
                receipt_dir=self._competition_memory_dir,
                primary_owner=self._kaggle_owner,
                num_scored_submissions=eff_num_scored,
            )

            benchmarks[slug] = {
                "competition": slug,
                "title": pf.get("title") or (cur_spec.get("title") if cur_spec else None) or slug,
                "group": group,
                "has_numeric_lb": has_numeric_lb,
                "ended": is_past_deadline,
                "track_status": track_status,
                "direction": direction,
                "active_count": ra.get("active_count", 0),
                "total_runs": ra.get("total_runs", 0),
                "my_public": my_public,
                "primary_public": primary_public,
                "my_public_source": my_public_source,
                "my_public_account": my_public_account,
                "my_public_is_test_account": my_public_is_test_account,
                "primary_rank": primary_rank,
                "pool_accounts": pool_accounts_clean,
                "account_standings": account_standings,
                "open_source_best": os_best,
                "open_source_source": os_source,
                "open_source_ref": os_ref,
                "open_source_title": os_title,
                "open_source_fetched_at": os_fetched_at,
                "baseline_public": baseline_pub,
                "lb_top1": lb_top1,
                "lb_top10": lb_top10,
                "lb_gold": lb_gold,
                "lb_silver": lb_silver,
                "lb_bronze": lb_bronze,
                "lb_gold_rank": lb_gold_rank,
                "lb_silver_rank": lb_silver_rank,
                "lb_bronze_rank": lb_bronze_rank,
                "lb_fetched_at": lb_fetched_at or None,
                "rank": rank,
                "total_teams": total_teams,
                "subs": subs,
                "deadline": eff_deadline,
                "reward": pf.get("reward") or (cur_spec.get("reward") if cur_spec else None),
                "awards_points": bool(cur_spec["awards_points"]) if cur_spec is not None else None,
                "category": cur_spec.get("category") if cur_spec else None,
                "merger_deadline": cur_spec.get("merger_deadline") if cur_spec else None,
                "kaggle_url": f"{KAGGLE_BASE}/competitions/{slug}",
                "curated_groups": list(_CURATED_GROUP_IDS_BY_SLUG.get(slug, ())),
                "kernels_only": eff_kernels_only,
                "submission_quota": sub_quota,
                "score_latency": score_latencies.get(slug),
                "final_selection": final_selection_status,
                "my_local_best": ra.get("active_local_best"),
                "my_local_delta": ra.get("active_local_delta"),
                "my_local_metric": ra.get("active_local_metric"),
                "my_local_mode": ra.get("active_local_mode"),
                "portfolio_updated_at": pf.get("portfolio_updated_at") or self._portfolio_updated_at or None,
                "portfolio_order_id": pf.get("portfolio_order_id", 999),
            }

        self._update_today_history_and_deltas(benchmarks, now)

        for alias, target in _SLUG_ALIASES.items():
            if target in benchmarks and alias not in benchmarks:
                benchmarks[alias] = benchmarks[target]

        # Prioritize active, primary-board, and curated numeric-LB competitions first in background sync
        bg_targets.sort(
            key=lambda t: (
                0 if t[2] else 1,
                0 if t[0] in _PRIORITY_SYNC_SLUGS else 1,
                1 if t[3] else 0,
                t[0],
            )
        )
        with self._lock:
            self._maybe_trigger_bg_refresh_locked(bg_targets, now)

        standings = [
            b
            for slug, b in benchmarks.items()
            if slug == b["competition"] and b["group"] in {"board", "egguo_other"}
        ]
        standings.sort(
            key=lambda b: (
                0 if b["group"] == "board" else 1,
                0 if b["active_count"] > 0 else 1,
                -b["active_count"],
                0 if b["has_numeric_lb"] else 1,
                1 if b["ended"] else 0,
                _PRIMARY_BOARD_INDEX.get(b["competition"], b["portfolio_order_id"]),
                b["competition"],
            )
        )
        now_utc_dt = datetime.fromtimestamp(now, tz=timezone.utc)
        utc_today_date = now_utc_dt.date()
        next_utc_reset = datetime(
            utc_today_date.year, utc_today_date.month, utc_today_date.day, tzinfo=timezone.utc
        ) + timedelta(days=1)
        sync_status = {
            "live_enabled": self._enable_live,
            "has_kaggle_key": bool(_load_kaggle_auth_header()) if self._enable_live else False,
            "has_egguo_auth": bool(_load_egguo_credentials()) if self._enable_live else False,
            "in_flight": in_flight,
            "lb_synced_at": latest_lb_sync or None,
            "os_synced_at": latest_os_sync or None,
            "egguo_synced_at": egguo_fetched_at or None,
            "lb_live_count": len(live_lb),
            "os_live_count": len(live_os),
            "egguo_live_count": len(live_egguo_comps),
            "utc_day": utc_today_date.isoformat(),
            "utc_reset_in_seconds": max(0.0, round(next_utc_reset.timestamp() - now, 1)),
        }
        return benchmarks, standings, sync_status

    def build_curated_groups(
        self,
        benchmarks: Dict[str, Dict[str, Any]],
        all_runs: List[Dict[str, Any]],
        now: Optional[float] = None,
        competition_memory_dir: Optional[Path] = None,
    ) -> List[Dict[str, Any]]:
        """Build curated competition cohorts reusing live benchmark/run telemetry without altering `standings` groups."""
        now_ts = self._clock() if now is None else float(now)

        runs_by_slug: Dict[str, List[Dict[str, Any]]] = {}
        for r in all_runs:
            c = canonical_comp_slug(str(r.get("competition") or ""))
            if c:
                runs_by_slug.setdefault(c, []).append(r)

        def _days_left(deadline_str: Optional[str]) -> Optional[float]:
            ep = _parse_deadline_epoch(deadline_str)
            if ep is None:
                return None
            return round((ep - now_ts) / 86400.0, 1)

        def _find_tree_path(slug: str) -> Optional[str]:
            if competition_memory_dir is not None:
                cand = competition_memory_dir / slug
                try:
                    if cand.is_dir():
                        return str(cand)
                except OSError:
                    pass
            return None

        out_groups: List[Dict[str, Any]] = []
        for grp in CURATED_GROUPS:
            gid = str(grp["id"])
            items_out: List[Dict[str, Any]] = []
            medal_items: List[Dict[str, Any]] = []
            special_items: List[Dict[str, Any]] = []

            medal_entered = 0
            medal_new = 0
            medal_active_runs = 0
            medal_closing_soon = 0
            medal_prize_usd = 0
            special_prize_usd = 0
            medal_gold = 0
            medal_silver = 0
            medal_bronze = 0
            medal_ranked = 0

            for spec in grp["items"]:
                slug = str(spec["competition"])
                awards_points = bool(spec["awards_points"])
                tier = "medal" if awards_points else "special_non_medal"
                comp_runs = runs_by_slug.get(slug, [])
                latest_run_obj: Optional[Dict[str, Any]] = None
                if comp_runs:
                    newest = max(
                        comp_runs,
                        key=lambda r: (
                            1 if r.get("effective_status") in {"running", "closeout", "crashed"} else 0,
                            float(r.get("last_activity_epoch") or r.get("started_epoch") or 0.0),
                        ),
                    )
                    latest_run_obj = {
                        "run_id": newest.get("run_id"),
                        "name": newest.get("name"),
                        "effective_status": newest.get("effective_status"),
                        "best_local_score": newest.get("best_local_score"),
                        "best_public_score": newest.get("best_public_score"),
                        "last_activity_epoch": newest.get("last_activity_epoch"),
                    }

                existing = benchmarks.get(slug)
                if isinstance(existing, dict) and existing.get("competition") == slug:
                    item = dict(existing)
                    source_group = str(existing.get("group") or "other")
                else:
                    eff_dl = spec.get("deadline")
                    dl_ep = _parse_deadline_epoch(eff_dl)
                    is_ended = bool(dl_ep is not None and dl_ep < now_ts)
                    daily_lim = spec.get("max_daily_submissions_fallback")
                    sub_quota = _compute_submission_quota(
                        now=now_ts,
                        daily_limit=daily_lim if isinstance(daily_lim, int) else None,
                        recent_submissions=None,
                        subs_synced_at=None,
                        deadline_str=eff_dl,
                        is_past_deadline=is_ended,
                        submissions_disabled=False,
                        num_scored_submissions=None,
                        fallback_used_today=None,
                        fallback_checked_epoch=None,
                        active_mid=None,
                    )
                    active_cnt = sum(
                        1 for r in comp_runs if r.get("effective_status") in {"running", "closeout", "crashed"}
                    )
                    item = {
                        "competition": slug,
                        "title": spec["title"],
                        "group": "curated_only",
                        "has_numeric_lb": bool(spec.get("has_numeric_lb_default", True)),
                        "ended": is_ended,
                        "track_status": "在跑" if active_cnt > 0 else ("已截榜" if is_ended else "待侦察 / 未参赛"),
                        "direction": spec.get("direction") or "max",
                        "active_count": active_cnt,
                        "total_runs": len(comp_runs),
                        "my_public": None,
                        "primary_public": None,
                        "my_public_source": None,
                        "my_public_account": None,
                        "my_public_is_test_account": False,
                        "primary_rank": None,
                        "pool_accounts": {},
                        "account_standings": [],
                        "open_source_best": None,
                        "open_source_source": None,
                        "open_source_ref": None,
                        "open_source_title": None,
                        "open_source_fetched_at": None,
                        "baseline_public": None,
                        "lb_top1": None,
                        "lb_top10": None,
                        "lb_gold": None,
                        "lb_silver": None,
                        "lb_bronze": None,
                        "lb_gold_rank": None,
                        "lb_silver_rank": None,
                        "lb_bronze_rank": None,
                        "lb_fetched_at": None,
                        "rank": None,
                        "total_teams": spec.get("team_count_fallback"),
                        "subs": 0,
                        "deadline": eff_dl,
                        "reward": spec.get("reward"),
                        "kernels_only": bool(spec.get("kernels_only", False)),
                        "submission_quota": sub_quota,
                        "score_latency": None,
                        "my_local_best": None,
                        "my_local_delta": None,
                        "my_local_metric": None,
                        "my_local_mode": None,
                        "portfolio_updated_at": None,
                        "portfolio_order_id": 999,
                        "rank_delta": None,
                        "rank_delta_date": None,
                    }
                    source_group = "curated_only"

                # Ensure enriched curated metadata is always populated cleanly
                eff_deadline = item.get("deadline") or spec.get("deadline")
                merger_dl = spec.get("merger_deadline")
                days_left = _days_left(eff_deadline)
                merger_days_left = _days_left(f"{merger_dl} 23:59") if merger_dl else None
                sq = item.get("submission_quota") if isinstance(item.get("submission_quota"), dict) else {}
                eff_daily_limit = (
                    sq.get("daily_limit")
                    if isinstance(sq.get("daily_limit"), int) and sq["daily_limit"] > 0
                    else spec.get("max_daily_submissions_fallback")
                )
                has_entered = bool(
                    _is_finite_num(item.get("my_public"))
                    or (item.get("total_runs") or 0) > 0
                    or (item.get("subs") or 0) > 0
                )
                participation = "entered" if has_entered else str(spec.get("participation_default") or "new")
                closing_soon = bool(
                    spec.get("closing_soon")
                    or (merger_days_left is not None and 0 <= merger_days_left <= 7.0)
                )
                if (item.get("active_count") or 0) > 0:
                    status_badge = f"在跑 · {item['active_count']}路"
                elif participation == "entered":
                    status_badge = str(spec.get("status_badge_entered") or "已参赛")
                else:
                    status_badge = str(spec.get("status_badge_new") or "待侦察 / 未参赛")

                item.update(
                    {
                        "title": item.get("title") or spec["title"],
                        "category": spec["category"],
                        "reward": item.get("reward") or spec["reward"],
                        "prize_usd": int(spec.get("prize_usd") or 0),
                        "awards_points": awards_points,
                        "tier": tier,
                        "tier_label": str(spec["tier_label"]),
                        "deadline": eff_deadline,
                        "days_left": days_left,
                        "merger_deadline": merger_dl,
                        "merger_days_left": merger_days_left,
                        "total_teams": item.get("total_teams") or spec.get("team_count_fallback"),
                        "max_daily_submissions": eff_daily_limit,
                        "kernels_only": bool(item.get("kernels_only") or spec.get("kernels_only")),
                        "metric": spec.get("metric") or "",
                        "kaggle_url": f"{KAGGLE_BASE}/competitions/{slug}",
                        "participation": participation,
                        "status_badge": status_badge,
                        "closing_soon": closing_soon,
                        "curated_note": str(spec.get("note") or ""),
                        "curated_group_id": gid,
                        "in_primary_board": slug in PRIMARY_BOARD_SLUGS,
                        "source_group": source_group,
                        "tree_path": _find_tree_path(slug),
                        "latest_run": latest_run_obj,
                    }
                )
                if not has_entered and not item.get("ended") and not item.get("active_count"):
                    item["track_status"] = "待侦察 / 未参赛"

                items_out.append(item)
                if awards_points:
                    medal_items.append(item)
                    medal_prize_usd += int(spec.get("prize_usd") or 0)
                    medal_active_runs += int(item.get("active_count") or 0)
                    if participation == "entered":
                        medal_entered += 1
                    else:
                        medal_new += 1
                    if closing_soon:
                        medal_closing_soon += 1
                    rk = item.get("rank")
                    tot = item.get("total_teams")
                    if isinstance(rk, int) and isinstance(tot, int) and rk > 0 and tot > 0:
                        medal_ranked += 1
                        g_cut, s_cut, b_cut = compute_medal_ranks(tot)
                        if g_cut is not None and rk <= g_cut:
                            medal_gold += 1
                        elif s_cut is not None and rk <= s_cut:
                            medal_silver += 1
                        elif b_cut is not None and rk <= b_cut:
                            medal_bronze += 1
                else:
                    special_items.append(item)
                    special_prize_usd += int(spec.get("prize_usd") or 0)

            out_groups.append(
                {
                    "id": gid,
                    "name": str(grp["name"]),
                    "short_name": str(grp["short_name"]),
                    "subtitle": str(grp["subtitle"]),
                    "catalog_date": str(grp["catalog_date"]),
                    "counts": {
                        "total": len(items_out),
                        "medal_total": len(medal_items),
                        "special_non_medal_total": len(special_items),
                        "medal_entered": medal_entered,
                        "medal_new": medal_new,
                        "medal_active_runs": medal_active_runs,
                        "medal_closing_soon": medal_closing_soon,
                        "medal_ranked_count": medal_ranked,
                        "medal_gold": medal_gold,
                        "medal_silver": medal_silver,
                        "medal_bronze": medal_bronze,
                        "medal_won_total": medal_gold + medal_silver + medal_bronze,
                        "medal_total_prize_usd": medal_prize_usd,
                        "special_total_prize_usd": special_prize_usd,
                    },
                    "medal_items": medal_items,
                    "special_items": special_items,
                    "items": items_out,
                }
            )
        return out_groups
