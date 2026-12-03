"""RSI self-evolution analytics: P-generation attribution, GPU/token spend ledger, and research library."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from board.benchmarks import canonical_comp_slug


def classify_p_generation(p_version: Optional[str], profile: Optional[str]) -> Tuple[str, str, int]:
    """Group raw `p_version` labels into canonical evolution generations for clean comparison."""
    raw = str(p_version or "").strip().lower()
    if "u3" in raw or raw.startswith("p3"):
        return "p3", "Comp P3 (U3)", 4
    if "u2" in raw or raw.startswith("p2"):
        return "p2", "Comp P2 (U2)", 3
    if "u1" in raw:
        return "p1_u1", "Comp P1+ (U1)", 2
    if "competition" in raw or "comp-v" in raw or str(profile or "").lower() == "competition":
        return "p1", "Comp P1", 1
    return "legacy", "Legacy 学术 P", 0


def _pct(num: int, den: int) -> Optional[float]:
    if den <= 0:
        return None
    return round((num * 100.0) / den, 1)


def _is_dual_tier(run: Dict[str, Any]) -> bool:
    tiers = run.get("executor_tiers")
    if not isinstance(tiers, dict):
        return False
    std = str(tiers.get("standard") or "").strip()
    frt = str(tiers.get("frontier") or "").strip()
    return bool(std and frt and std != frt)


def build_evolution_report(
    runs: List[Dict[str, Any]],
    benchmarks: Dict[str, Dict[str, Any]],
    window: str = "all",
) -> Dict[str, Any]:
    """Aggregate P-generation ROI, GPU/token spend ledger, tier comparison, and research library."""
    tot_gpu_s = 0.0
    tot_in_tok = 0
    tot_out_tok = 0
    tot_reqs = 0
    tot_pub_gain = 0
    tot_deliv_gain = 0
    tot_completed = 0
    tot_active = 0
    tot_deanchor_tasks = 0
    tot_nb_tasks = 0
    tot_deanchor_cands = 0
    tot_deanchor_wins = 0
    tot_collapse_runs = 0
    tot_research_reports = 0
    tot_research_cited = 0

    gen_buckets: Dict[str, Dict[str, Any]] = {}
    tier_buckets: Dict[str, Dict[str, Any]] = {
        "dual_tier": {
            "key": "dual_tier",
            "label": "双档路由 (Flash + Astra)",
            "runs": 0,
            "completed_runs": 0,
            "public_gain_runs": 0,
            "deliverable_gain_runs": 0,
            "gpu_seconds": 0.0,
            "total_tokens": 0,
        },
        "single_tier": {
            "key": "single_tier",
            "label": "单档模型",
            "runs": 0,
            "completed_runs": 0,
            "public_gain_runs": 0,
            "deliverable_gain_runs": 0,
            "gpu_seconds": 0.0,
            "total_tokens": 0,
        },
    }
    comp_buckets: Dict[str, Dict[str, Any]] = {}
    model_buckets: Dict[str, Dict[str, Any]] = {}
    research_library: List[Dict[str, Any]] = []

    for r in runs:
        eff_st = str(r.get("effective_status") or "").lower()
        is_active = eff_st in {"running", "closeout", "crashed"}
        is_completed = eff_st in {"completed", "stopped"}
        has_pub_gain = bool(r.get("has_public_gain_over_t0"))
        has_deliv_gain = bool(r.get("has_non_baseline_deliverable_gain"))
        gpu_s = float(r.get("gpu_charged_seconds") or 0.0)
        in_tok = int(r.get("input_tokens") or 0)
        out_tok = int(r.get("output_tokens") or 0)
        sum_tok = in_tok + out_tok
        reqs = int(r.get("model_requests") or 0)
        elapsed_s = float(r.get("elapsed_seconds") or 0.0)

        eh = r.get("exploration_health") if isinstance(r.get("exploration_health"), dict) else {}
        da_tasks = int(eh.get("deanchor_tasks") or 0)
        nb_tasks = int(eh.get("total_nb_tasks") or r.get("non_baseline_tasks") or 0)
        da_cands = int(eh.get("deanchor_candidates") or 0)
        da_wins = int(eh.get("deanchor_beat_baseline") or 0)
        cited_tasks = int(eh.get("research_cited_tasks") or 0)
        is_collapse = bool(eh.get("principle_collapse"))
        reports = r.get("research_reports") if isinstance(r.get("research_reports"), list) else []
        rep_cnt = len(reports)

        tot_gpu_s += gpu_s
        tot_in_tok += in_tok
        tot_out_tok += out_tok
        tot_reqs += reqs
        if has_pub_gain:
            tot_pub_gain += 1
        if has_deliv_gain:
            tot_deliv_gain += 1
        if is_completed:
            tot_completed += 1
        if is_active:
            tot_active += 1
        tot_deanchor_tasks += da_tasks
        tot_nb_tasks += nb_tasks
        tot_deanchor_cands += da_cands
        tot_deanchor_wins += da_wins
        if is_collapse:
            tot_collapse_runs += 1
        tot_research_reports += rep_cnt
        tot_research_cited += cited_tasks

        # 1. P generation bucket
        gen_id, gen_label, gen_order = classify_p_generation(r.get("p_version"), r.get("profile"))
        gb = gen_buckets.setdefault(
            gen_id,
            {
                "gen_id": gen_id,
                "label": gen_label,
                "order": gen_order,
                "runs": 0,
                "completed_runs": 0,
                "public_gain_runs": 0,
                "deliverable_gain_runs": 0,
                "elapsed_seconds_sum": 0.0,
                "elapsed_count": 0,
                "gpu_seconds": 0.0,
                "total_tokens": 0,
                "deanchor_tasks": 0,
                "total_nb_tasks": 0,
                "research_reports": 0,
                "raw_map": {},
            },
        )
        gb["runs"] += 1
        if is_completed:
            gb["completed_runs"] += 1
        if has_pub_gain:
            gb["public_gain_runs"] += 1
        if has_deliv_gain:
            gb["deliverable_gain_runs"] += 1
        if elapsed_s > 0:
            gb["elapsed_seconds_sum"] += elapsed_s
            gb["elapsed_count"] += 1
        gb["gpu_seconds"] += gpu_s
        gb["total_tokens"] += sum_tok
        gb["deanchor_tasks"] += da_tasks
        gb["total_nb_tasks"] += nb_tasks
        gb["research_reports"] += rep_cnt

        raw_pv = str(r.get("p_version") or "unspecified")
        rv = gb["raw_map"].setdefault(
            raw_pv,
            {"p_version": raw_pv, "runs": 0, "public_gain_runs": 0, "deliverable_gain_runs": 0, "gpu_seconds": 0.0},
        )
        rv["runs"] += 1
        if has_pub_gain:
            rv["public_gain_runs"] += 1
        if has_deliv_gain:
            rv["deliverable_gain_runs"] += 1
        rv["gpu_seconds"] += gpu_s

        # 2. Tier comparison bucket
        tkey = "dual_tier" if _is_dual_tier(r) else "single_tier"
        tb = tier_buckets[tkey]
        tb["runs"] += 1
        if is_completed:
            tb["completed_runs"] += 1
        if has_pub_gain:
            tb["public_gain_runs"] += 1
        if has_deliv_gain:
            tb["deliverable_gain_runs"] += 1
        tb["gpu_seconds"] += gpu_s
        tb["total_tokens"] += sum_tok

        # 3. Model-level routing tail aggregation
        rt = r.get("routing_tail") if isinstance(r.get("routing_tail"), dict) else {}
        for m in rt.get("by_model") or []:
            if not isinstance(m, dict):
                continue
            mname = str(m.get("model") or "").strip()
            if not mname:
                continue
            mb = model_buckets.setdefault(
                mname,
                {"model": mname, "requests": 0, "errors": 0, "runs": 0, "p50_sum": 0.0, "p50_cnt": 0},
            )
            mb["requests"] += int(m.get("requests") or 0)
            mb["errors"] += int(m.get("errors") or 0)
            mb["runs"] += 1
            if isinstance(m.get("p50_s"), (int, float)):
                mb["p50_sum"] += float(m["p50_s"])
                mb["p50_cnt"] += 1

        # 4. Competition spend & yield ledger
        slug = canonical_comp_slug(str(r.get("competition") or ""))
        if slug:
            cb = comp_buckets.setdefault(
                slug,
                {
                    "competition": slug,
                    "runs": 0,
                    "active_runs": 0,
                    "gpu_seconds": 0.0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "model_requests": 0,
                    "public_gain_runs": 0,
                    "deliverable_gain_runs": 0,
                    "deanchor_tasks": 0,
                    "deanchor_wins": 0,
                    "research_reports": 0,
                },
            )
            cb["runs"] += 1
            if is_active:
                cb["active_runs"] += 1
            cb["gpu_seconds"] += gpu_s
            cb["input_tokens"] += in_tok
            cb["output_tokens"] += out_tok
            cb["model_requests"] += reqs
            if has_pub_gain:
                cb["public_gain_runs"] += 1
            if has_deliv_gain:
                cb["deliverable_gain_runs"] += 1
            cb["deanchor_tasks"] += da_tasks
            cb["deanchor_wins"] += da_wins
            cb["research_reports"] += rep_cnt

        # 5. Cross-competition research library
        for rep in reports:
            if not isinstance(rep, dict) or not rep.get("filename"):
                continue
            research_library.append(
                {
                    "run_id": r.get("run_id"),
                    "run_name": r.get("name"),
                    "competition": slug or str(r.get("competition") or ""),
                    "filename": rep["filename"],
                    "title": rep.get("title") or rep["filename"],
                    "bytes": rep.get("bytes") or 0,
                    "mtime_epoch": rep.get("mtime_epoch") or 0.0,
                }
            )

    p_generations: List[Dict[str, Any]] = []
    for gb in sorted(gen_buckets.values(), key=lambda x: -x["order"]):
        raw_versions = sorted(
            [
                {
                    "p_version": rv["p_version"],
                    "runs": rv["runs"],
                    "public_gain_runs": rv["public_gain_runs"],
                    "deliverable_gain_runs": rv["deliverable_gain_runs"],
                    "gpu_hours": round(rv["gpu_seconds"] / 3600.0, 2),
                }
                for rv in gb["raw_map"].values()
            ],
            key=lambda x: (-x["runs"], x["p_version"]),
        )
        p_generations.append(
            {
                "gen_id": gb["gen_id"],
                "label": gb["label"],
                "runs": gb["runs"],
                "completed_runs": gb["completed_runs"],
                "public_gain_runs": gb["public_gain_runs"],
                "public_gain_rate_pct": _pct(gb["public_gain_runs"], gb["runs"]),
                "deliverable_gain_runs": gb["deliverable_gain_runs"],
                "deliverable_gain_rate_pct": _pct(gb["deliverable_gain_runs"], gb["runs"]),
                "avg_elapsed_min": round((gb["elapsed_seconds_sum"] / gb["elapsed_count"]) / 60.0, 1)
                if gb["elapsed_count"] > 0
                else None,
                "total_gpu_hours": round(gb["gpu_seconds"] / 3600.0, 2),
                "total_tokens": gb["total_tokens"],
                "deanchor_tasks": gb["deanchor_tasks"],
                "total_nb_tasks": gb["total_nb_tasks"],
                "deanchor_share_pct": _pct(gb["deanchor_tasks"], gb["total_nb_tasks"]),
                "research_reports": gb["research_reports"],
                "raw_versions": raw_versions,
            }
        )

    tier_rows: List[Dict[str, Any]] = []
    for key in ("dual_tier", "single_tier"):
        tb = tier_buckets[key]
        tier_rows.append(
            {
                "key": tb["key"],
                "label": tb["label"],
                "runs": tb["runs"],
                "completed_runs": tb["completed_runs"],
                "public_gain_runs": tb["public_gain_runs"],
                "public_gain_rate_pct": _pct(tb["public_gain_runs"], tb["runs"]),
                "deliverable_gain_runs": tb["deliverable_gain_runs"],
                "deliverable_gain_rate_pct": _pct(tb["deliverable_gain_runs"], tb["runs"]),
                "total_gpu_hours": round(tb["gpu_seconds"] / 3600.0, 2),
                "total_tokens": tb["total_tokens"],
                "avg_tokens_per_run": int(tb["total_tokens"] / tb["runs"]) if tb["runs"] > 0 else 0,
            }
        )

    by_model = sorted(
        [
            {
                "model": mb["model"],
                "requests": mb["requests"],
                "errors": mb["errors"],
                "runs": mb["runs"],
                "avg_p50_s": round(mb["p50_sum"] / mb["p50_cnt"], 1) if mb["p50_cnt"] > 0 else None,
            }
            for mb in model_buckets.values()
        ],
        key=lambda x: (-x["requests"], x["model"]),
    )[:12]

    comp_ledger: List[Dict[str, Any]] = []
    for slug, cb in comp_buckets.items():
        bm = benchmarks.get(slug) or {}
        gpu_h = round(cb["gpu_seconds"] / 3600.0, 2)
        tot_tok = cb["input_tokens"] + cb["output_tokens"]
        if cb["public_gain_runs"] > 0:
            eff_tag = "公榜涨分"
        elif cb["deliverable_gain_runs"] > 0:
            eff_tag = "本地涨分"
        elif gpu_h >= 6.0 or tot_tok >= 50_000_000:
            eff_tag = "高耗待破"
        else:
            eff_tag = "探索中"
        comp_ledger.append(
            {
                "competition": slug,
                "title": bm.get("title") or slug,
                "group": bm.get("group"),
                "runs": cb["runs"],
                "active_runs": cb["active_runs"],
                "gpu_hours": gpu_h,
                "input_tokens": cb["input_tokens"],
                "output_tokens": cb["output_tokens"],
                "total_tokens": tot_tok,
                "model_requests": cb["model_requests"],
                "public_gain_runs": cb["public_gain_runs"],
                "deliverable_gain_runs": cb["deliverable_gain_runs"],
                "deanchor_tasks": cb["deanchor_tasks"],
                "deanchor_wins": cb["deanchor_wins"],
                "research_reports": cb["research_reports"],
                "rank": bm.get("rank"),
                "total_teams": bm.get("total_teams"),
                "primary_public": bm.get("primary_public"),
                "deadline": bm.get("deadline"),
                "efficiency_tag": eff_tag,
            }
        )
    comp_ledger.sort(key=lambda x: (-x["gpu_hours"], -x["total_tokens"], x["competition"]))

    research_library.sort(key=lambda x: (-(float(x.get("mtime_epoch") or 0.0)), x["competition"], x["filename"]))

    return {
        "window": window,
        "totals": {
            "runs": len(runs),
            "completed_runs": tot_completed,
            "active_runs": tot_active,
            "total_gpu_hours": round(tot_gpu_s / 3600.0, 2),
            "total_input_tokens": tot_in_tok,
            "total_output_tokens": tot_out_tok,
            "total_tokens": tot_in_tok + tot_out_tok,
            "total_requests": tot_reqs,
            "public_gain_runs": tot_pub_gain,
            "public_gain_rate_pct": _pct(tot_pub_gain, len(runs)),
            "deliverable_gain_runs": tot_deliv_gain,
            "deliverable_gain_rate_pct": _pct(tot_deliv_gain, len(runs)),
            "deanchor_tasks": tot_deanchor_tasks,
            "total_nb_tasks": tot_nb_tasks,
            "deanchor_share_pct": _pct(tot_deanchor_tasks, tot_nb_tasks),
            "deanchor_candidates": tot_deanchor_cands,
            "deanchor_beat_baseline": tot_deanchor_wins,
            "principle_collapse_runs": tot_collapse_runs,
            "research_reports": tot_research_reports,
            "research_cited_tasks": tot_research_cited,
        },
        "p_generations": p_generations,
        "tier_comparison": tier_rows,
        "by_model": by_model,
        "competition_ledger": comp_ledger,
        "research_library": research_library[:200],
    }
