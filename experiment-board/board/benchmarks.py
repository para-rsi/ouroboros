"""Read-only competition benchmark store: My Public LB, Open-Source Best, Public LB #1."""

from __future__ import annotations

import base64
import contextlib
import json
import math
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote
from urllib.request import ProxyHandler, Request, build_opener

from board.config import (
    finite_float as _pf, owned_doc as document, parse_iso_epoch as _parse_iso,
    platform_owned_records as platform_records, registered_owned_receipts as registered,
    safe_int, submission_complete as complete,
)

KAGGLE_BASE, EGGUO_BASE = "https://www.kaggle.com", "https://kaggle.egguo.com"
FINAL_SELECTION_WINDOW_SECONDS, DEC2026_MEDAL_POOL_ID = 86400.0, "dec2026_medal_pool"
_NON_KAGGLE_SLUGS = {"unknown", "archive", "phase1", "phase2", "rsi"}
_TYPE_A_SLUGS = frozenset({"squares-in-squares", "santa-2026", "google-verifiable-quantum-circuit-compilation", "one-dollar"})
_HOST_SEG_CAT = {1: "Featured", 2: "Research", 3: "Recruitment", 4: "Getting Started", 5: "Masters", 6: "Playground", 8: "Community"}
_SLUG_ALIASES = {"enveda": "enveda-CASMI26-molecule-id-mass-spectra", "gemma4": "gemma-4-developer-agent", "climx": "climx-main-track", "eeg-mi": "low-cost-motor-imagery-decoding-for-rehab-cross-subject", "smart-buildings": "neurips-2026-smart-buildings", "quantum": "google-verifiable-quantum-circuit-compilation", "squares": "squares-in-squares", "3lc": "the-3lc-low-light-detection-challenge", "memecoins": "memecoins-pump-or-dump", "rogii2": "rogii-2-wellbore-curve-tracing", "rogii-wellbore": "rogii-2-wellbore-curve-tracing", "ntl": "name-that-llm"}
_SHORT_SLUG = {v: k for k, v in _SLUG_ALIASES.items() if k != "rogii-wellbore"}
PRIMARY_BOARD_ORDER = ("obscura", "gemma-4-developer-agent", "memecoins-pump-or-dump", "soil-grain-size-from-photos", "one-dollar", "enveda-CASMI26-molecule-id-mass-spectra", "climx-main-track", "name-that-llm", "neurips-2026-smart-buildings", "google-verifiable-quantum-circuit-compilation", "low-cost-motor-imagery-decoding-for-rehab-cross-subject", "low-cost-motor-imagery-decoding-for-rehab", "squares-in-squares")
PRIMARY_BOARD_SLUGS, _PRIMARY_IDX = set(PRIMARY_BOARD_ORDER), {s: i for i, s in enumerate(PRIMARY_BOARD_ORDER)}

_CURATED_KEYS = ("competition", "title", "category", "reward", "prize_usd", "awards_points", "tier", "tier_label", "deadline", "merger_deadline", "team_count_fallback", "max_daily_submissions_fallback", "kernels_only", "direction", "metric", "has_numeric_lb_default", "participation_default", "status_badge_entered", "status_badge_new", "closing_soon", "note")
_CURATED_SPECS = (
    ("generalist-gaming-agent", "Generalist Gaming Agent", "Research", "50,000 Usd", 50000, True, "medal", "正式奖牌", "2027-03-01 23:59", "2027-02-22", 1365, 5, True, "max", "Gaming generalist evaluation", True, "new", "已参赛 · 推进中", "新引入 · 待侦察/未参赛", False, "全站唯一漏掉的真奖牌活榜；窗口最长（88天）、Agentic 游戏、已有公开核 0.360+（Top-1 0.588 / #10 0.420 / #20 0.382）与本地确定性游戏评测尺子。"),
    ("google-verifiable-quantum-circuit-compilation", "Google Quantum AI - Verifiable Quantum Circuit Compilation", "Featured", "150,000 Usd", 150000, True, "medal", "正式奖牌", "2027-01-20 23:59", "2027-01-13", 4124, 5, False, "max", "Google Quantum AI Metric", True, "entered", "已参赛 · 守银冲金", "待侦察 / 未参赛", False, "Type A 文件赛；无缝关联现有实盘分数、排名、研究树与轮次，当前主线守银冲金。"),
    ("santa-2026", "Santa 2026 - The Elf Calculator", "Featured", "50,000 Usd", 50000, True, "medal", "正式奖牌", "2027-01-28 23:59", "2027-01-21", 4248, 100, False, "min", "Santa 2026 Metric", True, "entered", "已参赛 · 补铜冲银", "待侦察 / 未参赛", False, "Type A 文件赛；日限 100/天，仅主号参赛零合规包袱，当前主线补铜冲银。"),
    ("name-that-llm", "Name That LLM", "Featured", "50,000 Usd", 50000, True, "medal", "正式奖牌", "2027-01-14 23:59", "2027-01-06", 7893, 5, True, "max", "Balanced Accuracy Score", True, "entered", "已参赛 · 补银冲刺", "待侦察 / 未参赛", False, "Type C 代码赛；无缝关联现有实盘监控与多轮树，当前主线补银冲刺。"),
    ("enveda-CASMI26-molecule-id-mass-spectra", "Enveda CASMI 2026 - Molecule ID From Mass Spectra", "Featured", "50,000 Usd", 50000, True, "medal", "正式奖牌", "2026-12-14 23:59", "2026-12-07", 6631, 5, True, "max", "CASMI: Mean Average Precision", True, "entered", "临近收尾 · 12-08 前", "临近收尾 · 12-08 前", True, "Type C 代码赛；合队 12-07、截榜 12-14，12-08 前临近收尾窗口，复用现有实盘监控。"),
    ("physical-engineerings-last-exam", "Google - Agent Harness on Physical-Engineering's Last Exam", "Featured", "400,000 Usd", 400000, False, "special_non_medal", "$400K 特种 · 非奖牌", "2027-01-05 23:59", "2027-01-05", 162, 1, False, "max", "Agent Harness / 确定性校验", False, "new", "已参赛 · 特种备选", "新引入 · 待侦察/未参赛", False, "Google $400K 特种高奖金备选（非奖牌 awards_points=false，严禁混入正式奖牌赛计数）；Agent Harness / 确定性校验，日限 1/天。"),
)
CURATED_GROUPS: Tuple[Dict[str, Any], ...] = ({"id": DEC2026_MEDAL_POOL_ID, "name": "2026-12 精选奖牌新题库", "short_name": "精选奖牌新题库 (5+1)", "subtitle": "5 道全站正式奖牌活榜 + 1 道 $400K 特种备选（非奖牌独立隔离）", "catalog_date": "2026-12-03", "items": tuple(dict(zip(_CURATED_KEYS, row)) for row in _CURATED_SPECS)},)
_CURATED_BY_SLUG, _CURATED_GIDS = {it["competition"]: it for g in CURATED_GROUPS for it in g["items"]}, {it["competition"]: [g["id"]] for g in CURATED_GROUPS for it in g["items"]}
CURATED_SLUGS = frozenset(_CURATED_BY_SLUG)


canonical_comp_slug = lambda slug: _SLUG_ALIASES.get((raw := (slug or "").strip()).lower(), raw)
_is_kaggle_gen2 = lambda gr: isinstance(gr, dict) and str(gr.get("line") or "kaggle").strip().lower() == "kaggle" and bool(canonical_comp_slug(str(gr.get("competition") or "")))
cross_gen_run_rank = lambda *epochs, is_gen2: (max((float(v) for v in epochs if _pf(v) is not None), default=0.0), 1 if is_gen2 else 0)
is_better_score = lambda cand, cur, direction: False if (c := _pf(cand)) is None else (True if (b := _pf(cur)) is None else ((c < b) if str(direction or "max").lower() == "min" else (c > b)))
scan_owned_submission_refs = lambda roots, state_dir=None, harvest_jobs_path=None: set(_scan_owned(roots, state_dir, harvest_jobs_path))


def short_comp_slug(slug: str, *, line: str = "kaggle") -> str:
    raw = (slug or "").strip()
    return raw.removeprefix("darvin:").strip() if line == "darvin" else _SHORT_SLUG.get(c := canonical_comp_slug(raw), c[:24] if len(c) > 24 else c)


def competition_alias_tokens(competition: str) -> List[str]:
    c = canonical_comp_slug(competition)
    return sorted(t for t in ({c.lower(), short_comp_slug(c).lower()} | {k for k, v in _SLUG_ALIASES.items() if v == c}) if t)


def aggregate_kaggle_competition_activity(all_runs: Sequence[Dict[str, Any]], gen2_runs: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    items = [(r, False) for r in (all_runs or ()) if isinstance(r, dict) and not r.get("is_mlebench")] + [(g, True) for g in (gen2_runs or ()) if _is_kaggle_gen2(g)]
    for r, is_g2 in items:
        if not (slug := canonical_comp_slug(str(r.get("competition") or ""))):
            continue
        a = out.setdefault(slug, {"active_count": 0, "running_count": 0, "crashed_count": 0, "non_mlebench_active": 0, "total_runs": 0, "latest_activity_epoch": None, "latest_run": None, "_rank": (-1.0, -1)})
        st = str(r.get("effective_status") or "").lower()
        a["total_runs"] += 1
        if (st == "running") if is_g2 else (st in ("running", "closeout")):
            a["running_count"], a["active_count"], a["non_mlebench_active"] = a["running_count"] + 1, a["active_count"] + 1, a["non_mlebench_active"] + 1
        elif st == "crashed":
            a["crashed_count"] += 1
        ep = (_pf(r.get("updated_at")) or _pf(r.get("heartbeat"))) if is_g2 else (_pf(r.get("last_activity_epoch")) or _pf(r.get("started_epoch")))
        if ep is not None and (a["latest_activity_epoch"] is None or ep > a["latest_activity_epoch"]):
            a["latest_activity_epoch"] = ep
        rk = cross_gen_run_rank(ep, is_gen2=True) if is_g2 else cross_gen_run_rank(r.get("last_activity_epoch"), r.get("started_epoch"), is_gen2=False)
        if rk > a["_rank"]:
            a["_rank"] = rk
            dc, plb = (r.get("dev_champion") if isinstance(r.get("dev_champion"), dict) else {}), (r.get("public_lb_verified") if isinstance(r.get("public_lb_verified"), dict) else {})
            a["latest_run"] = {"run_id": r.get("run_id"), "name": r.get("run_id") if is_g2 else r.get("name"), "effective_status": st, "is_gen2": is_g2, "last_activity_epoch": ep, "best_local_score": _pf(dc.get("dev_score")) if is_g2 else _pf(r.get("best_local_score")), "best_public_score": _pf(plb.get("score")) if is_g2 else _pf(r.get("best_public_score"))}
    for a in out.values():
        a.pop("_rank", None)
    return out


def compute_unified_running_summary(all_runs: Sequence[Dict[str, Any]], gen2_runs: Optional[Sequence[Dict[str, Any]]] = None, *, kaggle_activity: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, int]:
    ka = kaggle_activity if kaggle_activity is not None else aggregate_kaggle_competition_activity(all_runs, gen2_runs)
    kr = sum(int(v.get("running_count") or 0) for v in ka.values())
    nkr = sum(1 for r in (all_runs or ()) if isinstance(r, dict) and r.get("is_mlebench") and str(r.get("effective_status") or "").lower() in ("running", "closeout")) + sum(1 for gr in (gen2_runs or ()) if isinstance(gr, dict) and not _is_kaggle_gen2(gr) and str(gr.get("effective_status") or "").lower() == "running")
    return {"kaggle_running_count": kr, "non_kaggle_running_count": nkr, "total_running_count": kr + nkr}


def compute_medal_ranks(n: Optional[int]) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    if not isinstance(n, int) or n <= 0:
        return None, None, None
    if n < 100:
        return max(1, math.floor(n * 0.1)), max(1, math.floor(n * 0.2)), max(1, math.floor(n * 0.4))
    if n < 250:
        return 10, max(10, math.floor(n * 0.2)), max(10, math.floor(n * 0.4))
    return (10 + math.floor(n * 0.002), 50, max(50, math.floor(n * 0.1))) if n < 1000 else (10 + math.floor(n * 0.002), math.floor(n * 0.05), math.floor(n * 0.1))


def _compute_submission_quota(*, now: float, daily_limit: Optional[int], recent_submissions: Optional[List[Dict[str, Any]]], subs_synced_at: Optional[float], deadline_str: Optional[str], is_past_deadline: bool, submissions_disabled: bool, num_scored_submissions: Optional[int], fallback_used_today: Optional[int], fallback_checked_epoch: Optional[float], active_mid: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    u_day = datetime.fromtimestamp(now, tz=timezone.utc).date()
    day_s, rst = u_day.isoformat(), (datetime(u_day.year, u_day.month, u_day.day, tzinfo=timezone.utc) + timedelta(days=1)).timestamp()
    day_keys = [(u_day - timedelta(days=6 - i)).isoformat() for i in range(7)]
    day_counts, used, last_ep, last_st, src, recent_out, comp_t, pend_t, err_t = {k: 0 for k in day_keys}, None, None, None, None, [], 0, 0, 0
    if isinstance(recent_submissions, list):
        used, src = 0, "kaggle_live"
        for s in (x for x in recent_submissions if isinstance(x, dict)):
            ds, st = str(s.get("date") or "")[:10], str(s.get("status") or "").lower()
            if ds in day_counts:
                day_counts[ds] += 1
            if ds == day_s:
                used, comp_t, err_t, pend_t = used + 1, comp_t + int(complete(st)), err_t + int(not complete(st) and ("error" in st or "fail" in st)), pend_t + int(not complete(st) and "error" not in st and "fail" not in st)
            if (ep := _parse_iso(s.get("date"))) is not None and (last_ep is None or ep > last_ep):
                last_ep, last_st = ep, st
            recent_out.append(s)
    elif isinstance(fallback_used_today, int) and fallback_checked_epoch and datetime.fromtimestamp(fallback_checked_epoch, tz=timezone.utc).date() == u_day:
        used, src = fallback_used_today, "mid_cache"
    rem = max(0, daily_limit - used) if (isinstance(daily_limit, int) and daily_limit > 0 and isinstance(used, int)) else None
    dl_ep, blocked = _parse_iso(deadline_str), (is_past_deadline or submissions_disabled)
    fut_days = 0 if blocked else (max(0, (datetime.fromtimestamp(dl_ep - 1.0, tz=timezone.utc).date() - u_day).days) if (dl_ep is not None and dl_ep > now) else None)
    tot_rem = 0 if blocked else ((rem + fut_days * daily_limit) if (fut_days is not None and rem is not None and isinstance(daily_limit, int) and daily_limit > 0) else None)
    return {"daily_limit": daily_limit, "used_today": used, "remaining_today": rem, "complete_today": comp_t, "pending_today": pend_t, "error_today": err_t, "future_utc_days": fut_days, "total_remaining_until_deadline": tot_rem, "num_scored_submissions": num_scored_submissions, "submissions_disabled": bool(submissions_disabled), "utc_day": day_s, "reset_in_seconds": max(0.0, round(rst - now, 1)), "daily_7d": [day_counts[k] for k in day_keys], "daily_7d_labels": [k[5:] for k in day_keys], "last_sub_epoch": last_ep, "last_sub_status": last_st, "recent": recent_out[:10], "source": src, "synced_at": subs_synced_at, "active_mid": active_mid}


def evaluate_final_selection_status(slug: str, *, deadline_str: Optional[str], now: float, has_submissions: bool, observed_accounts: Sequence[str] = (), receipt_dir: Optional[Path] = None, primary_owner: str = "zhitaoz", num_scored_submissions: Optional[int] = None) -> Dict[str, Any]:
    rem = (dl_ep - now) if (dl_ep := _parse_iso(deadline_str)) is not None else None
    within_24h, rec_path = bool(rem is not None and 0.0 < rem <= FINAL_SELECTION_WINDOW_SECONDS), ((receipt_dir / slug / "FINAL_SELECTION_CONFIRMED.json") if receipt_dir else None)
    rec_exists = bool(rec_path and rec_path.is_file())
    rec = document(rec_path) if rec_exists else {}
    req_accts = list(dict.fromkeys(str(a).strip() for a in observed_accounts if str(a or "").strip())) or ([primary_owner] if has_submissions else [])
    slots_known, accts_doc = (isinstance(num_scored_submissions, int) and num_scored_submissions > 0), (rec.get("accounts") if isinstance(rec.get("accounts"), dict) else {})
    conf = [a for a in req_accts if rec.get("confirmed") is True or (isinstance(accts_doc.get(a), dict) and accts_doc[a].get("confirmed") is True)]
    unconf = [a for a in req_accts if a not in conf]
    issues = [{"account": a, "reason": "receipt_missing" if not rec_exists else "missing_confirmation"} for a in unconf]
    return {"within_24h": within_24h, "seconds_to_deadline": round(rem, 1) if rem is not None else None, "receipt_path": str(rec_path) if rec_path is not None else None, "receipt_exists": rec_exists, "receipt_malformed": bool(rec_exists and not rec), "max_selections": num_scored_submissions if slots_known else None, "selection_slots_known": slots_known, "required_accounts": req_accts, "confirmed_accounts": conf, "unconfirmed_accounts": unconf, "issues": issues, "needs_confirmation": bool(within_24h and req_accts and (unconf or issues)), "submissions_url": f"{KAGGLE_BASE}/competitions/{slug}/submissions"}


def _fetch_json(url: str, *, proxy_url: Optional[str] = None, headers: Optional[Dict[str, str]] = None, timeout: float = 15.0) -> Any:
    opener = build_opener(ProxyHandler({"http": proxy_url, "https": proxy_url}) if proxy_url else ProxyHandler({}))
    with opener.open(Request(url, headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0", **(headers or {})}), timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", errors="replace"))


def _load_kaggle_auth_header() -> Optional[str]:
    for p in (Path.home() / ".config/rsi-secrets/kaggle_api_token", Path.home() / ".kaggle/access_token"):
        with contextlib.suppress(OSError):
            if p.is_file() and (tok := p.read_text(encoding="utf-8").strip()):
                return f"Bearer {tok}"
    if (kp := Path.home() / ".kaggle/kaggle.json").is_file() and (doc := document(kp)).get("username") and doc.get("key"):
        return "Basic " + base64.b64encode(f"{doc['username']}:{doc['key']}".encode()).decode("ascii")
    return None


def _scan_owned(roots: Sequence[str], state_dir: Optional[Path] = None, harvest_jobs_path: Optional[Path] = None) -> Dict[Tuple[str, str, str], Any]:
    out: Dict[Tuple[str, str, str], Any] = {(s, str(rec.get("account") or "").lower(), str(rec["submission_ref"])): rec for rec in registered(list(roots), state_dir) if (s := canonical_comp_slug(str(rec.get("competition") or ""))) and rec.get("submission_ref")}
    if harvest_jobs_path and harvest_jobs_path.is_file():
        raw_j = document(harvest_jobs_path).get("jobs")
        for j in (raw_j.values() if isinstance(raw_j, dict) else (raw_j if isinstance(raw_j, list) else ())):
            if isinstance(j, dict) and (s := canonical_comp_slug(str(j.get("competition") or ""))) and j.get("submission_ref"):
                out.setdefault((s, str(j.get("kaggle_owner") or "").lower(), str(j["submission_ref"])), j)
    return out


def load_portfolio_snapshot(portfolio_dir: Optional[Path], egguo_registry_path: Optional[Path] = None) -> Tuple[Dict[str, Dict[str, Any]], str]:
    out, upd = {}, ""
    if portfolio_dir and (jp := portfolio_dir / "KAGGLE_PORTFOLIO_DATA.json").is_file():
        doc = document(jp)
        upd = str(doc.get("updated_at") or "")
        for idx, it in enumerate(doc.get("competitions") or ()):
            if isinstance(it, dict) and (slug := canonical_comp_slug(str(it.get("slug") or it.get("competition") or ""))):
                out[slug] = {"competition": slug, "title": it.get("title") or slug, "direction": str(it.get("direction") or "max").lower(), "has_numeric_lb": bool(it.get("has_numeric_lb", True)), "awards_medals": it.get("awards_medals") if isinstance(it.get("awards_medals"), bool) else None, "my_public_snapshot": _pf(it.get("my_score", it.get("best_score"))), "baseline_public": _pf(it.get("baseline_score")), "lb_top1": _pf(it.get("lb_top1")), "lb_top10": _pf(it.get("lb_top10")), "rank": safe_int(it.get("rank")), "total_teams": safe_int(it.get("total_teams")), "subs": safe_int(it.get("subs")) or 0, "deadline": it.get("deadline"), "reward": it.get("reward"), "kernels_only": bool(it.get("kernels_only")), "unjoined_note": it.get("unjoined_note"), "open_source_candidates": it.get("open_source_candidates") or [], "portfolio_updated_at": upd or None, "portfolio_order_id": idx}
    if egguo_registry_path and egguo_registry_path.is_file():
        for raw_s, info in (document(egguo_registry_path).get("competitions") or {}).items():
            if isinstance(info, dict) and (slug := canonical_comp_slug(str(raw_s))):
                out.setdefault(slug, {"competition": slug, "title": info.get("title") or slug, "direction": str(info.get("direction") or "max").lower(), "has_numeric_lb": bool(info.get("has_numeric_lb", True)), "awards_medals": info.get("awards_medals"), "my_public_snapshot": None, "baseline_public": None, "lb_top1": _pf(info.get("lb_top1")), "lb_top10": None, "rank": None, "total_teams": safe_int(info.get("total_teams")), "subs": 0, "deadline": info.get("deadline"), "reward": info.get("reward"), "kernels_only": False, "unjoined_note": None, "open_source_candidates": [], "portfolio_updated_at": upd or None, "portfolio_order_id": 850})["egguo_tracked"] = True
    return out, upd


def fetch_kaggle_public_notebooks(slug: str, direction: str, proxy_url: Optional[str] = None, timeout: float = 15.0) -> Optional[Dict[str, Any]]:
    with contextlib.suppress(Exception):
        rows = _fetch_json(f"{KAGGLE_BASE}/api/v1/kernels/list?competition={quote(slug)}&sortBy={'scoreAscending' if direction == 'min' else 'scoreDescending'}", proxy_url=proxy_url, headers={"Authorization": h} if (h := _load_kaggle_auth_header()) else None, timeout=timeout)
        return {"fetched_at": time.time(), "candidates": [{"score": sc, "ref": str(r.get("ref") or ""), "title": str(r.get("title") or "")} for r in (rows if isinstance(rows, list) else ()) if isinstance(r, dict) and (sc := _pf(r.get("bestPublicScore"))) is not None]}
    return None


def fetch_kaggle_competition_metadata(slugs: List[str], proxy_url: Optional[str] = None, timeout: float = 15.0) -> Dict[str, Dict[str, Any]]:
    if not (auth := _load_kaggle_auth_header()):
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for s in slugs[:12]:
        with contextlib.suppress(Exception):
            for c in (_fetch_json(f"{KAGGLE_BASE}/api/v1/competitions/list?search={quote(s)}", proxy_url=proxy_url, headers={"Authorization": auth}, timeout=timeout) or ()):
                if isinstance(c, dict) and str(c.get("ref") or "").endswith(f"/{s}"):
                    out[s] = {"fetched_at": time.time(), "title": c.get("title"), "reward": c.get("reward"), "deadline": c.get("deadline"), "team_count": safe_int(c.get("teamCount")), "max_daily_submissions": safe_int(c.get("maxDailySubmissions")), "awards_points": c.get("awardsPoints"), "category": _HOST_SEG_CAT.get(safe_int(c.get("hostSegmentId")) or 0) or c.get("category")}
                    break
    return out


def fetch_kaggle_live_standings(slug: str, direction: str, proxy_url: Optional[str] = None, timeout: float = 15.0, *, primary_owner: str = "zhitaoz", **_kw: Any) -> Optional[Dict[str, Any]]:
    if not (auth := _load_kaggle_auth_header()):
        return None
    hdrs, res = {"Authorization": auth}, {"fetched_at": time.time(), "direction": direction}
    with contextlib.suppress(Exception):
        if isinstance(subs := _fetch_json(f"{KAGGLE_BASE}/api/v1/competitions/submissions/list/{quote(slug)}?pageSize=50", proxy_url=proxy_url, headers=hdrs, timeout=timeout), list):
            rs = [{"submission_ref": str(x.get("ref") or ""), "date": str(x.get("date") or ""), "status": str(x.get("status") or "").lower(), "public_score": _pf(x.get("publicScore")), "account": primary_owner} for x in subs if isinstance(x, dict)]
            best = None
            for x in rs:
                if complete(x["status"]) and is_better_score(x["public_score"], best, direction):
                    best = x["public_score"]
            res.update({"subs": len(subs), "subs_fetched_at": time.time(), "recent_submissions": rs, "my_public": best})
    with contextlib.suppress(Exception):
        lb = _fetch_json(f"{KAGGLE_BASE}/api/v1/competitions/{quote(slug)}/leaderboard/view", proxy_url=proxy_url, headers=hdrs, timeout=timeout)
        if isinstance(rows := (lb.get("submissions") if isinstance(lb, dict) else None), list) and rows:
            res.update({"lb_top1": _pf(rows[0].get("score")), "total_teams": len(rows), **({"lb_top10": _pf(rows[9].get("score"))} if len(rows) >= 10 else {})})
            if rk := next((i for i, r in enumerate(rows, 1) if primary_owner.lower() in str(r.get("teamName") or "").lower()), None):
                res["rank"] = rk
    return res if ("my_public" in res or "lb_top1" in res) else None


def fetch_egguo_live_dashboard(proxy_url: Optional[str] = None, timeout: float = 25.0) -> Optional[Dict[str, Any]]:
    with contextlib.suppress(Exception):
        doc = _fetch_json(f"{EGGUO_BASE}/api/competitions", proxy_url=proxy_url, timeout=timeout)
        comps = {s: {"title": it.get("title"), "deadline": it.get("deadline"), "total_teams": safe_int(it.get("total_teams", it.get("teamCount"))), "lb_top1": _pf(it.get("lb_top1")), "has_numeric_lb": bool(it.get("has_numeric_lb", True)), "awards_medals": it.get("awards_medals")} for it in (doc if isinstance(doc, list) else (doc.get("competitions") or [] if isinstance(doc, dict) else [])) if isinstance(it, dict) and (s := canonical_comp_slug(str(it.get("slug") or it.get("ref") or "")))}
        return {"fetched_at": time.time(), "competitions": comps} if comps else None
    return None


def _pick_os(cands: List[Dict[str, Any]], direction: str, lb_top1: Optional[float]) -> Optional[Dict[str, Any]]:
    best = None
    for c in cands:
        if isinstance(c, dict) and (sc := _pf(c.get("score"))) is not None and not (lb_top1 is not None and ((direction == "min" and sc < lb_top1 - 1e-9) or (direction != "min" and sc > lb_top1 + 1e-9))) and (best is None or is_better_score(sc, best["score"], direction)):
            best = {**c, "score": sc}
    return best


class BenchmarkStore:
    def __init__(self, portfolio_dir: Optional[Path] = None, egguo_registry_path: Optional[Path] = None, roots: Optional[List[str]] = None, cache_path: Optional[Path] = None, history_path: Optional[Path] = None, proxy_url: Optional[str] = None, live_ttl_seconds: float = 1800.0, active_ttl_seconds: float = 600.0, enable_live_kaggle: bool = True, live_fetcher: Optional[Callable[..., Any]] = None, standings_fetcher: Optional[Callable[..., Any]] = None, egguo_fetcher: Optional[Callable[..., Any]] = None, meta_fetcher: Optional[Callable[..., Any]] = None, on_lb_refresh: Optional[Callable[..., Any]] = None, competition_memory_dir: Optional[Path] = None, kaggle_owner: str = "zhitaoz", kaggle_pool_path: Optional[Path] = None, gen2_state_dir: Optional[Path] = None, harvest_jobs_path: Optional[Path] = None, clock: Callable[[], float] = time.time) -> None:
        self._portfolio_dir, self._egguo_registry_path, self._roots, self._cache_path, self._history_path = portfolio_dir, egguo_registry_path, list(roots or []), cache_path, history_path
        self._proxy_url, self._live_ttl, self._active_ttl, self._enable_live = proxy_url, live_ttl_seconds, active_ttl_seconds, enable_live_kaggle
        self._live_fetcher, self._standings_fetcher, self._egguo_fetcher = live_fetcher or fetch_kaggle_public_notebooks, standings_fetcher or fetch_kaggle_live_standings, egguo_fetcher or fetch_egguo_live_dashboard
        self._meta_fetcher = meta_fetcher if meta_fetcher is not None else (None if any(x is not None for x in (live_fetcher, standings_fetcher, egguo_fetcher)) else fetch_kaggle_competition_metadata)
        self._on_lb_refresh, self._competition_memory_dir, self._kaggle_owner = on_lb_refresh, competition_memory_dir, str(kaggle_owner or "zhitaoz").strip() or "zhitaoz"
        self._kaggle_pool_path, self._gen2_state_dir, self._harvest_jobs_path = kaggle_pool_path, gen2_state_dir, harvest_jobs_path
        self._clock, self._lock, self._pf_sig, self._pf_upd, self._pf_map, self._owned_refs, self._owned_at = clock, threading.RLock(), (), "", {}, {}, 0.0
        self._os_cache, self._lb_cache, self._egguo_cache, self._meta_cache, self._history_by_date, self._in_flight, self._last_bg = {}, {}, {}, {}, {}, False, 0.0
        if cache_path and cache_path.is_file():
            data = document(cache_path)
            for k, dst in (("open_source", self._os_cache), ("standings", self._lb_cache), ("comp_meta", self._meta_cache)):
                dst.update({canonical_comp_slug(s): rec for s, rec in (data.get(k) or {}).items() if isinstance(rec, dict)} if isinstance(data.get(k), dict) else {})
            if isinstance(data.get("egguo"), dict):
                self._egguo_cache = data["egguo"]
        if history_path and history_path.is_file():
            with contextlib.suppress(OSError, ValueError):
                for raw in history_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    if raw.strip() and isinstance(obj := json.loads(raw), dict) and isinstance(obj.get("date"), str):
                        self._history_by_date[obj["date"]] = obj

    def _save_disk_cache(self) -> None:
        if self._cache_path:
            with contextlib.suppress(OSError):
                self._cache_path.parent.mkdir(parents=True, exist_ok=True)
                (tmp := self._cache_path.with_suffix(".tmp")).write_text(json.dumps({"open_source": self._os_cache, "standings": self._lb_cache, "egguo": self._egguo_cache, "comp_meta": self._meta_cache}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp, self._cache_path)

    def get_standings_history(self, limit_days: int = 60) -> List[Dict[str, Any]]:
        with self._lock:
            return [{"date": d, "comps": dict(self._history_by_date[d].get("comps") or {})} for d in sorted(self._history_by_date)[-max(1, int(limit_days)):]]

    def invalidate_live_competition(self, slug: str) -> None:
        if c := canonical_comp_slug(slug):
            with self._lock:
                if c in self._lb_cache:
                    self._lb_cache[c]["fetched_at"] = 0.0
                self._last_bg = 0.0

    def _refresh_local_locked(self, now: float) -> None:
        paths = ([self._portfolio_dir / "KAGGLE_PORTFOLIO_DATA.json"] if self._portfolio_dir else []) + ([self._egguo_registry_path] if self._egguo_registry_path else [])
        sig = tuple((str(p), int(st.st_mtime_ns), int(st.st_size)) if p.is_file() and (st := p.stat()) else (str(p), 0, 0) for p in paths)
        if sig != self._pf_sig:
            self._pf_map, self._pf_upd, self._pf_sig = *load_portfolio_snapshot(self._portfolio_dir, self._egguo_registry_path), sig
        if now - self._owned_at >= 60.0:
            self._owned_refs, self._owned_at = _scan_owned(self._roots, self._gen2_state_dir, self._harvest_jobs_path), now

    def _maybe_trigger_bg_locked(self, targets: List[Tuple[str, str, bool, bool]], now: float, meta_slugs: List[str]) -> None:
        if not self._enable_live or self._in_flight or (now - self._last_bg) < 30.0:
            return
        ttl = lambda a, e: self._active_ttl if a else (86400.0 if e else self._live_ttl)
        due_lb = [(s, d) for s, d, a, e in targets if now - float((self._lb_cache.get(s) or {}).get("fetched_at") or 0.0) >= ttl(a, e)]
        due_os = [(s, d) for s, d, a, e in targets if now - float((self._os_cache.get(s) or {}).get("fetched_at") or 0.0) >= ttl(a, e)]
        eg_due, meta_due = (now - float(self._egguo_cache.get("fetched_at") or 0.0)) >= self._live_ttl, bool(self._meta_fetcher) and any(now - float((self._meta_cache.get(s) or {}).get("fetched_at") or 0.0) >= self._live_ttl for s in meta_slugs)
        if not (due_lb or due_os or eg_due or meta_due):
            return
        self._in_flight, self._last_bg = True, now

        def _bg() -> None:
            dirty = False
            try:
                if eg_due and isinstance(eg := self._egguo_fetcher(self._proxy_url, 25.0), dict) and isinstance(eg.get("competitions"), dict):
                    with self._lock:
                        self._egguo_cache, dirty = eg, True
                if meta_due and self._meta_fetcher and isinstance(mm := self._meta_fetcher(meta_slugs, self._proxy_url, 15.0), dict) and mm:
                    with self._lock:
                        self._meta_cache.update(mm)
                        dirty = True
                for s, d in due_lb[:12]:
                    with contextlib.suppress(Exception):
                        if isinstance(res := self._standings_fetcher(s, d, self._proxy_url, 15.0), dict):
                            with self._lock:
                                self._lb_cache[s], dirty = {**(self._lb_cache.get(s) or {}), **res}, True
                            if self._on_lb_refresh:
                                with contextlib.suppress(Exception):
                                    self._on_lb_refresh(s, d, res)
                for s, d in due_os[:12]:
                    with contextlib.suppress(Exception):
                        if isinstance(res := self._live_fetcher(s, d, self._proxy_url, 15.0), dict):
                            with self._lock:
                                self._os_cache[s], dirty = res, True
                if dirty:
                    with self._lock:
                        self._save_disk_cache()
            finally:
                with self._lock:
                    self._in_flight = False

        threading.Thread(target=_bg, name="rsi-benchmark-sync", daemon=True).start()

    def build_benchmarks(self, all_runs: List[Dict[str, Any]], active_statuses: set[str] | frozenset[str], *, harvest_jobs: Optional[List[Dict[str, Any]]] = None, gen2_runs: Optional[List[Dict[str, Any]]] = None, kaggle_activity: Optional[Dict[str, Dict[str, Any]]] = None) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
        now, hv_cands, g2_cands, obs_accts, live_orefs = self._clock(), {}, {}, {}, {}
        for job in (j for j in (harvest_jobs or ()) if isinstance(j, dict)):
            if js := canonical_comp_slug(str(job.get("competition") or "")):
                own, jref = str(job.get("kaggle_owner") or "").strip(), str(job.get("submission_ref") or "").strip()
                if own and own not in obs_accts.setdefault(js, []):
                    obs_accts[js].append(own)
                if re.fullmatch(r"\d{6,}", jref):
                    live_orefs[js, own.lower(), jref] = None
                    if job.get("phase") == "scored" and complete(job.get("submission_status")) and _pf(job.get("public_score")) is not None:
                        hv_cands.setdefault(js, []).append((float(job["public_score"]), own or self._kaggle_owner))
        for gr in (g for g in (gen2_runs or ()) if isinstance(g, dict)):
            if isinstance(plb := gr.get("public_lb_verified"), dict) and _pf(plb.get("score")) is not None and ("status" not in plb or complete(plb["status"])):
                gref, gs, ga = str(plb.get("ref") or "").strip(), canonical_comp_slug(str(gr.get("competition") or "")), str(plb.get("account") or "").strip()
                if re.fullmatch(r"\d{6,}", gref) and gs and ga:
                    live_orefs[gs, ga.lower(), gref] = None
                    g2_cands.setdefault(gs, []).append((float(plb["score"]), ga))
        with self._lock:
            self._refresh_local_locked(now)
            for k, v in live_orefs.items():
                self._owned_refs.setdefault(k, v)
            claimed, pf_map = {s for s, _, _ in self._owned_refs}, {k: dict(v) for k, v in self._pf_map.items()}
            live_os, live_lb, live_meta, in_flight = dict(self._os_cache), dict(self._lb_cache), dict(self._meta_cache), self._in_flight
            eg_at = float(self._egguo_cache.get("fetched_at") or 0.0) if isinstance(self._egguo_cache, dict) else 0.0
            eg_comps = {k: dict(v) for k, v in (self._egguo_cache.get("competitions") or {}).items() if isinstance(v, dict)} if isinstance(self._egguo_cache, dict) else {}
        for slug, eg in eg_comps.items():
            base = dict(pf_map.get(slug) or {"competition": slug, "title": eg.get("title") or slug, "direction": eg.get("direction") or "max", "has_numeric_lb": bool(eg.get("has_numeric_lb")), "awards_medals": eg.get("awards_medals"), "my_public_snapshot": None, "baseline_public": None, "lb_top1": eg.get("lb_top1"), "lb_top10": None, "rank": None, "total_teams": eg.get("total_teams"), "subs": 0, "deadline": eg.get("deadline"), "reward": None, "kernels_only": False, "unjoined_note": None, "open_source_candidates": eg.get("open_source_candidates") or [], "portfolio_updated_at": None, "portfolio_order_id": 900})
            pf_map[slug] = {**base, **{k: eg[k] for k in ("title", "direction", "egguo_status", "deadline", "open_source_candidates") if eg.get(k)}, "egguo_tracked": True}
        proofs, kact = {s: platform_records(lb) for s, lb in live_lb.items()}, (kaggle_activity if kaggle_activity is not None else aggregate_kaggle_competition_activity(all_runs, gen2_runs))
        _blank_ra = {"active_count": 0, "running_count": 0, "crashed_count": 0, "non_mlebench_active": 0, "total_runs": 0, "latest_activity_epoch": None, **{k: None for k in ("mode", "metric_name", "live_public_best", "live_public_account", "active_local_best", "active_local_delta", "active_local_metric", "active_local_mode", "mid_daily_limit", "mid_used_today", "mid_checked_epoch", "mid_submissions_disabled", "active_mid")}}
        rsi_agg = {s: {**_blank_ra, **a} for s, a in kact.items()}
        for r in all_runs:
            if not (slug := canonical_comp_slug(str(r.get("competition") or ""))):
                continue
            a = rsi_agg.setdefault(slug, dict(_blank_ra))
            if r.get("is_mlebench"):
                a["total_runs"], a["active_count"] = a["total_runs"] + 1, a["active_count"] + int(r.get("effective_status") in active_statuses)
            a["mode"], a["metric_name"] = (str(r.get("metric_mode") or "").lower() or a["mode"]), (str(r.get("metric_name") or "") or a["metric_name"])
            mode, pub, rec = (a["mode"] or pf_map.get(slug, {}).get("direction") or "max"), r.get("best_public_score"), r.get("best_public_submission")
            if isinstance(rec, dict) and (("submission_status" in rec and not complete(rec["submission_status"])) or ("phase" in rec and rec["phase"] != "scored")):
                pub = None
            if isinstance(rec, dict) and rec.get("submission_ref"):
                prf, own = proofs.get(slug, {}).get(str(rec["submission_ref"])) or {}, rec.get("kaggle_owner") or rec.get("account")
                pub = prf.get("score") if (not own or own == prf.get("account")) else None
            if is_better_score(pub, a["live_public_best"], mode):
                a["live_public_best"], a["live_public_account"] = float(pub), (str((rec or {}).get("kaggle_owner") or (rec or {}).get("account") or r.get("best_public_account") or "").strip() or None if isinstance(rec, dict) else (str(r.get("best_public_account") or "").strip() or None))
            if r.get("effective_status") in ("running", "closeout") and is_better_score(r.get("best_local_score"), a["active_local_best"], mode):
                a["active_local_best"], a["active_local_delta"], a["active_local_metric"], a["active_local_mode"] = float(r["best_local_score"]), r.get("delta_vs_baseline"), r.get("metric_name"), r.get("metric_mode")
        bg_targets, meta_slugs, benchmarks, lat_lb, lat_os = [], [], {}, 0.0, 0.0
        for slug in sorted(set(pf_map) | set(rsi_agg) | set(live_lb) | set(g2_cands) | claimed):
            pf, ra, lb, osr, mr, cs = pf_map.get(slug, {}), rsi_agg.get(slug, {}), live_lb.get(slug), live_os.get(slug), live_meta.get(slug), _CURATED_BY_SLUG.get(slug)
            d = (lb or {}).get("direction") or pf.get("direction") or ra.get("mode") or (cs or {}).get("direction") or "max"
            t1 = lb["lb_top1"] if (lb and _pf(lb.get("lb_top1")) is not None) else pf.get("lb_top1")
            t10 = lb["lb_top10"] if (lb and _pf(lb.get("lb_top10")) is not None) else pf.get("lb_top10")
            rank = pri_rk = lb["rank"] if (lb and isinstance(lb.get("rank"), int)) else pf.get("rank")
            tot_t = (lb or {}).get("total_teams") or pf.get("total_teams") or (mr or {}).get("team_count") or (cs or {}).get("team_count_fallback")
            gr_c, sr_c, br_c = compute_medal_ranks(tot_t)
            subs, lb_at = (lb["subs"] if (lb and isinstance(lb.get("subs"), int)) else pf.get("subs", 0)), float((lb or {}).get("fetched_at") or 0.0)
            lat_lb, k_my = max(lat_lb, lb_at), (lb["my_public"] if (lb and _pf(lb.get("my_public")) is not None) else None)
            pri_pub = float(k_my) if k_my is not None else _pf(pf.get("my_public_snapshot"))
            my_pub, my_src, my_acct = pri_pub, ("kaggle_live" if k_my is not None else ("portfolio" if pri_pub is not None else None)), (self._kaggle_owner if pri_pub is not None else None)
            raw_pa = (lb or {}).get("pool_accounts")
            pool_accts = {str(ak): dict(av) for ak, av in (raw_pa.items() if isinstance(raw_pa, dict) else ()) if isinstance(av, dict) and _pf(av.get("score")) is not None}
            for ak, av in pool_accts.items():
                if is_better_score(sc := float(av["score"]), my_pub, d):
                    my_pub, my_src, my_acct = sc, ("kaggle_live" if ak.lower() == self._kaggle_owner.lower() else "test_pool"), ak
                    rank = int(av["rank"]) if isinstance(av.get("rank"), int) else rank
            if is_better_score(ra.get("live_public_best"), my_pub, d):
                my_pub, my_src, my_acct = float(ra["live_public_best"]), "live_rsi", ra.get("live_public_account")
            for cands, sname in ((g2_cands.get(slug), "gen2_live"), (hv_cands.get(slug), "harvest")):
                for sc, a_nm in cands or ():
                    if is_better_score(sc, my_pub, d):
                        my_pub, my_acct = float(sc), a_nm or self._kaggle_owner
                        my_src = sname if sname == "gen2_live" else ("kaggle_live" if my_acct.lower() == self._kaggle_owner.lower() else "test_pool")
            acct_st = [{"account": ak, "score": float(av["score"]), "rank": av.get("rank")} for ak, av in pool_accts.items()]
            if pri_pub is not None and not any(x["account"].lower() == self._kaggle_owner.lower() for x in acct_st):
                acct_st.append({"account": self._kaggle_owner, "score": pri_pub, "rank": pri_rk})
            acct_st.sort(key=lambda x: (x["score"] if d == "min" else -x["score"], x["account"]))
            os_best = os_src = os_ref = os_title = os_at = None
            for cands, fat in (((osr or {}).get("candidates"), float((osr or {}).get("fetched_at") or 0.0) or None), (pf.get("open_source_candidates"), eg_at or None)):
                if os_best is None and cands and (pk := _pick_os(cands, d, t1)):
                    os_best, os_src, os_ref, os_title, os_at, lat_os = float(pk["score"]), "kaggle_notebook", pk.get("ref"), pk.get("title"), fat, max(lat_os, fat or 0.0)
            if os_best is None and _pf(pf.get("baseline_public")) is not None:
                os_best, os_src = float(pf["baseline_public"]), "baseline"
            is_act, has_num = ra.get("active_count", 0) > 0, bool(pf.get("has_numeric_lb") or t1 is not None or my_pub is not None or os_best is not None or slug in PRIMARY_BOARD_SLUGS)
            eff_dl = pf.get("deadline") or (osr or {}).get("deadline") or (mr or {}).get("deadline") or (cs or {}).get("deadline")
            dl_ep = _parse_iso(eff_dl)
            is_past = bool(dl_ep is not None and dl_ep < now) or (pf.get("egguo_status") == "closed")
            grp = "board" if slug in PRIMARY_BOARD_SLUGS else ("egguo_other" if pf.get("egguo_tracked") else "other")
            eff_dlim = next((int(v) for v in ((osr or {}).get("max_daily_submissions"), ra.get("mid_daily_limit"), (mr or {}).get("max_daily_submissions"), (cs or {}).get("max_daily_submissions_fallback")) if isinstance(v, int) and v > 0), None)
            sub_q = _compute_submission_quota(now=now, daily_limit=eff_dlim, recent_submissions=(lb or {}).get("recent_submissions"), subs_synced_at=(lb_at or None), deadline_str=eff_dl, is_past_deadline=is_past, submissions_disabled=bool((osr or {}).get("submissions_disabled")), num_scored_submissions=safe_int((osr or {}).get("num_scored_submissions")), fallback_used_today=ra.get("mid_used_today"), fallback_checked_epoch=ra.get("mid_checked_epoch"), active_mid=None)
            if slug in claimed or (has_num and (slug in pf_map or slug in PRIMARY_BOARD_SLUGS or (ra.get("non_mlebench_active", 0) > 0 and slug.lower() not in _NON_KAGGLE_SLUGS))):
                bg_targets.append((slug, d, is_act, bool(dl_ep is not None and dl_ep < now - 259200.0)))
                if not is_past and slug.lower() not in _NON_KAGGLE_SLUGS:
                    meta_slugs.append(slug)
            if grp == "other" and my_pub is None and os_best is None and t1 is None:
                continue
            oa = list(obs_accts.get(slug) or ())
            if ((isinstance(subs, int) and subs > 0) or pri_pub is not None) and self._kaggle_owner not in oa:
                oa.insert(0, self._kaggle_owner)
            fs = evaluate_final_selection_status(slug, deadline_str=eff_dl, now=now, has_submissions=bool(subs or pri_pub is not None or my_pub is not None or oa), observed_accounts=oa, receipt_dir=self._competition_memory_dir, primary_owner=self._kaggle_owner)
            benchmarks[slug] = {"competition": slug, "title": pf.get("title") or (mr or {}).get("title") or (cs or {}).get("title") or slug, "group": grp, "has_numeric_lb": has_num, "ended": is_past, "track_status": "在跑" if is_act else (pf.get("unjoined_note") if not has_num else ("已截榜" if is_past else "在赛")), "direction": d, "active_count": ra.get("active_count", 0), "running_count": ra.get("running_count", 0), "crashed_count": ra.get("crashed_count", 0), "total_runs": ra.get("total_runs", 0), "latest_activity_epoch": ra.get("latest_activity_epoch"), "my_public": my_pub, "primary_public": pri_pub, "my_public_source": my_src, "my_public_account": my_acct, "my_public_is_test_account": bool(my_pub is not None and my_acct and my_acct.lower() != self._kaggle_owner.lower()), "primary_rank": pri_rk, "pool_accounts": pool_accts, "account_standings": acct_st or ([{"account": my_acct, "score": my_pub, "rank": rank}] if (my_pub is not None and my_acct) else []), "open_source_best": os_best, "open_source_source": os_src, "open_source_ref": os_ref, "open_source_title": os_title, "open_source_fetched_at": os_at, "baseline_public": pf.get("baseline_public"), "lb_top1": t1, "lb_top10": t10, "lb_gold": _pf((lb or {}).get("lb_gold")), "lb_silver": _pf((lb or {}).get("lb_silver")), "lb_bronze": _pf((lb or {}).get("lb_bronze")), "lb_gold_rank": safe_int((lb or {}).get("lb_gold_rank")) or gr_c, "lb_silver_rank": safe_int((lb or {}).get("lb_silver_rank")) or sr_c, "lb_bronze_rank": safe_int((lb or {}).get("lb_bronze_rank")) or br_c, "lb_fetched_at": lb_at or None, "rank": rank, "total_teams": tot_t, "subs": subs, "deadline": eff_dl, "reward": (mr or {}).get("reward") or pf.get("reward") or (cs or {}).get("reward"), "awards_points": next((v for v in ((mr or {}).get("awards_points"), pf.get("awards_medals"), (cs or {}).get("awards_points")) if isinstance(v, bool)), None), "category": (mr or {}).get("category") or (cs or {}).get("category"), "merger_deadline": (cs or {}).get("merger_deadline"), "kaggle_url": f"{KAGGLE_BASE}/competitions/{slug}", "curated_groups": list(_CURATED_GIDS.get(slug, ())), "kernels_only": bool(pf.get("kernels_only") or (cs or {}).get("kernels_only")), "submission_quota": sub_q, "score_latency": None, "final_selection": fs, "my_local_best": ra.get("active_local_best"), "my_local_delta": ra.get("active_local_delta"), "my_local_metric": ra.get("active_local_metric"), "my_local_mode": ra.get("active_local_mode"), "portfolio_updated_at": pf.get("portfolio_updated_at") or self._pf_upd or None, "portfolio_order_id": pf.get("portfolio_order_id", 999), "rank_delta": None, "rank_delta_date": None}
        for al, tgt in _SLUG_ALIASES.items():
            if tgt in benchmarks and al not in benchmarks:
                benchmarks[al] = benchmarks[tgt]
        with self._lock:
            self._maybe_trigger_bg_locked(bg_targets, now, meta_slugs)
        standings = sorted((b for s, b in benchmarks.items() if s == b["competition"] and b["group"] in {"board", "egguo_other"}), key=lambda b: (0 if b["group"] == "board" else 1, 0 if b["active_count"] > 0 else 1, -b["active_count"], 0 if b["has_numeric_lb"] else 1, 1 if b["ended"] else 0, _PRIMARY_IDX.get(b["competition"], b["portfolio_order_id"]), b["competition"]))
        u_day = datetime.fromtimestamp(now, tz=timezone.utc).date()
        u_rst = (datetime(u_day.year, u_day.month, u_day.day, tzinfo=timezone.utc) + timedelta(days=1)).timestamp()
        return benchmarks, standings, {"live_enabled": self._enable_live, "has_kaggle_key": bool(_load_kaggle_auth_header()) if self._enable_live else False, "has_egguo_auth": bool(self._enable_live), "in_flight": in_flight, "lb_synced_at": lat_lb or None, "os_synced_at": lat_os or None, "egguo_synced_at": eg_at or None, "lb_live_count": len(live_lb), "os_live_count": len(live_os), "egguo_live_count": len(eg_comps), "utc_day": u_day.isoformat(), "utc_reset_in_seconds": max(0.0, round(u_rst - now, 1))}

    def build_harvest_queue(self, benchmarks: Dict[str, Dict[str, Any]], all_runs: List[Dict[str, Any]], now: float, harvest_jobs: Optional[List[Dict[str, Any]]] = None) -> Dict[str, List[Dict[str, Any]]]:
        _ = harvest_jobs
        conf, pend, cutoff = {}, {}, now - 14 * 86400.0
        for r in all_runs:
            if not (slug := canonical_comp_slug(str(r.get("competition") or ""))) or not (bm := benchmarks.get(slug)) or bm.get("ended"):
                continue
            d, pri_p = str(bm.get("direction") or r.get("metric_mode") or "max").lower(), bm.get("primary_public")
            beats = lambda c, ref: (_pf(c) is not None and _pf(ref) is not None and ((float(c) < float(ref) - 1e-9) if d == "min" else (float(c) > float(ref) + 1e-9)))
            psub = r.get("best_public_submission") if isinstance(r.get("best_public_submission"), dict) else None
            rpub = (psub or {}).get("public_score")
            if psub and psub.get("artifact_path") and psub.get("artifact_fingerprint") and beats(rpub, pri_p) and (slug not in conf or is_better_score(float(rpub), conf[slug]["candidate_score"], d)):
                cs = float(rpub)
                conf[slug] = {"competition": slug, "title": bm.get("title") or slug, "direction": d, "source": "mid_public", "primary_public": float(pri_p), "candidate_score": cs, "public_score": cs, "main_promotion_eligible": True, "scored_record": {**psub, "source": "mid_public"}, "submission_ref": psub.get("submission_ref"), "kernel_version": psub.get("kernel_version"), "artifact_fingerprint": psub.get("artifact_fingerprint"), "gain": round(abs(cs - float(pri_p)), 8), "run_id": r.get("run_id"), "run_name": r.get("name"), "candidate_id": psub.get("candidate_id"), "artifact_path": psub.get("artifact_path"), "rank": bm.get("rank"), "total_teams": bm.get("total_teams"), "deadline": bm.get("deadline"), "is_kernels_only": bool(bm.get("kernels_only") or r.get("is_kernels_only")), "all_accounts_best": bm.get("my_public"), "already_on_any_account": True}
            rdel, act_ts = r.get("best_deliverable_score"), float(r.get("last_activity_epoch") or r.get("started_epoch") or 0.0)
            if slug not in _TYPE_A_SLUGS and act_ts >= cutoff and r.get("has_non_baseline_deliverable_gain") and _pf(rdel) is not None and not beats(rpub, pri_p) and slug not in conf and (slug not in pend or act_ts > pend[slug]["activity_epoch"]):
                pend[slug] = {"competition": slug, "title": bm.get("title") or slug, "direction": d, "primary_public": pri_p, "local_score": float(rdel), "local_baseline": r.get("baseline_score"), "local_delta": r.get("delta_deliverable_vs_baseline"), "metric_name": r.get("metric_name"), "run_id": r.get("run_id"), "run_name": r.get("name"), "candidate_id": r.get("best_deliverable_candidate_id"), "artifact_path": r.get("best_deliverable_artifact_path"), "deadline": bm.get("deadline"), "is_kernels_only": bool(bm.get("kernels_only") or r.get("is_kernels_only")), "main_promotion_eligible": False, "calibration_only": True, "activity_epoch": act_ts, "all_accounts_best": bm.get("my_public")}
        return {"confirmed": sorted(conf.values(), key=lambda x: (x.get("deadline") or "9999", x["competition"])), "pending_verify": sorted(pend.values(), key=lambda x: (x.get("deadline") or "9999", -x["activity_epoch"]))}

    def build_curated_groups(self, benchmarks: Dict[str, Dict[str, Any]], all_runs: List[Dict[str, Any]], now: Optional[float] = None, competition_memory_dir: Optional[Path] = None, gen2_runs: Optional[List[Dict[str, Any]]] = None, kaggle_activity: Optional[Dict[str, Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        now_ts = self._clock() if now is None else float(now)
        kact, dl_left, out_groups = (kaggle_activity if kaggle_activity is not None else aggregate_kaggle_competition_activity(all_runs, gen2_runs)), (lambda s: round((ep - now_ts) / 86400.0, 1) if (ep := _parse_iso(s)) is not None else None), []
        for grp in CURATED_GROUPS:
            gid, items_out, m_items, sp_items = str(grp["id"]), [], [], []
            cnts = {k: 0 for k in ("me", "mn", "ma", "mc", "mp", "sp", "mg", "ms", "mb", "mr")}
            for sp in grp["items"]:
                slug, ap, act, ex = str(sp["competition"]), bool(sp["awards_points"]), kact.get(str(sp["competition"])) or {}, benchmarks.get(str(sp["competition"]))
                if isinstance(ex, dict) and ex.get("competition") == slug:
                    it, sgrp = dict(ex), str(ex.get("group") or "other")
                else:
                    eff_dl = sp.get("deadline")
                    ended, rc, cc, tc = bool((de := _parse_iso(eff_dl)) is not None and de < now_ts), int(act.get("running_count") or 0), int(act.get("crashed_count") or 0), int(act.get("total_runs") or 0)
                    sq = _compute_submission_quota(now=now_ts, daily_limit=safe_int(sp.get("max_daily_submissions_fallback")), recent_submissions=None, subs_synced_at=None, deadline_str=eff_dl, is_past_deadline=ended, submissions_disabled=False, num_scored_submissions=None, fallback_used_today=None, fallback_checked_epoch=None, active_mid=None)
                    it, sgrp = {"competition": slug, "title": sp["title"], "group": "curated_only", "has_numeric_lb": bool(sp.get("has_numeric_lb_default", True)), "ended": ended, "track_status": "在跑" if rc > 0 else ("已截榜" if ended else "待侦察 / 未参赛"), "direction": sp.get("direction") or "max", "active_count": rc, "running_count": rc, "crashed_count": cc, "total_runs": tc, "latest_activity_epoch": act.get("latest_activity_epoch"), **{k: None for k in ("my_public", "primary_public", "my_public_source", "my_public_account", "primary_rank", "open_source_best", "open_source_source", "open_source_ref", "open_source_title", "open_source_fetched_at", "baseline_public", "lb_top1", "lb_top10", "lb_gold", "lb_silver", "lb_bronze", "lb_gold_rank", "lb_silver_rank", "lb_bronze_rank", "lb_fetched_at", "rank", "score_latency", "my_local_best", "my_local_delta", "my_local_metric", "my_local_mode", "portfolio_updated_at", "rank_delta", "rank_delta_date")}, "my_public_is_test_account": False, "pool_accounts": {}, "account_standings": [], "total_teams": sp.get("team_count_fallback"), "subs": 0, "deadline": eff_dl, "reward": sp.get("reward"), "kernels_only": bool(sp.get("kernels_only")), "submission_quota": sq, "portfolio_order_id": 999}, "curated_only"
                eff_dl, mdl = it.get("deadline") or sp.get("deadline"), sp.get("merger_deadline")
                md_left = dl_left(f"{mdl} 23:59") if mdl else None
                part = "entered" if (_pf(it.get("my_public")) is not None or (it.get("total_runs") or 0) > 0 or (it.get("subs") or 0) > 0) else str(sp.get("participation_default") or "new")
                csoon = bool(sp.get("closing_soon") or (md_left is not None and 0 <= md_left <= 7.0))
                badge = f"在跑 · {it['active_count']}路" if (it.get("active_count") or 0) > 0 else (str(sp.get("status_badge_entered") or "已参赛") if part == "entered" else str(sp.get("status_badge_new") or "待侦察 / 未参赛"))
                it.update({"title": it.get("title") or sp["title"], "category": sp["category"], "reward": it.get("reward") or sp["reward"], "prize_usd": int(sp.get("prize_usd") or 0), "awards_points": ap, "tier": "medal" if ap else "special_non_medal", "tier_label": str(sp["tier_label"]), "deadline": eff_dl, "days_left": dl_left(eff_dl), "merger_deadline": mdl, "merger_days_left": md_left, "total_teams": it.get("total_teams") or sp.get("team_count_fallback"), "max_daily_submissions": (it.get("submission_quota") or {}).get("daily_limit") or sp.get("max_daily_submissions_fallback"), "kernels_only": bool(it.get("kernels_only") or sp.get("kernels_only")), "metric": sp.get("metric") or "", "kaggle_url": f"{KAGGLE_BASE}/competitions/{slug}", "participation": part, "status_badge": badge, "closing_soon": csoon, "curated_note": str(sp.get("note") or ""), "curated_group_id": gid, "in_primary_board": slug in PRIMARY_BOARD_SLUGS, "source_group": sgrp, "tree_path": str(competition_memory_dir / slug) if (competition_memory_dir and (competition_memory_dir / slug).is_dir()) else None, "latest_run": act.get("latest_run")})
                items_out.append(it)
                if ap:
                    m_items.append(it)
                    cnts["mp"], cnts["ma"], cnts["mc"] = cnts["mp"] + int(sp.get("prize_usd") or 0), cnts["ma"] + int(it.get("active_count") or 0), cnts["mc"] + int(csoon)
                    cnts["me" if part == "entered" else "mn"] += 1
                else:
                    sp_items.append(it)
                    cnts["sp"] += int(sp.get("prize_usd") or 0)
            out_groups.append({"id": gid, "name": str(grp["name"]), "short_name": str(grp["short_name"]), "subtitle": str(grp["subtitle"]), "catalog_date": str(grp["catalog_date"]), "counts": {"total": len(items_out), "medal_total": len(m_items), "special_non_medal_total": len(sp_items), "medal_entered": cnts["me"], "medal_new": cnts["mn"], "medal_active_runs": cnts["ma"], "medal_closing_soon": cnts["mc"], "medal_ranked_count": cnts["mr"], "medal_gold": cnts["mg"], "medal_silver": cnts["ms"], "medal_bronze": cnts["mb"], "medal_won_total": cnts["mg"] + cnts["ms"] + cnts["mb"], "medal_total_prize_usd": cnts["mp"], "special_total_prize_usd": cnts["sp"]}, "medal_items": m_items, "special_items": sp_items, "items": items_out})
        return out_groups
