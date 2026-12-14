"""Non-blocking, change-triggered plain-language competition summary store.

Strictly read-only against RSI runs, research trees, and portfolio notes; writes
only its own display cache (.cache/comp_summaries.json).

Single-shot HTTP strategy (zero `agy` CLI invocations / zero conversation clutter):
1. Primary: local PhancyCode API (`127.0.0.1:8789`) using `phanthy.com/deepseek-v4`.
2. Automatic fallback: `deepseek-v4.1-flash-1017` via `127.0.0.1:8789`, then local
   `127.0.0.1:4003` LiteLLM gateway (`phanrouter/phanrouter-deepseek-v4.1-flash-1017`)
   if the primary model is unavailable or errors out.

All credentials / keys are read in memory only and never logged, cached, or exposed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.request import ProxyHandler, Request, build_opener

from board.benchmarks import canonical_comp_slug, is_better_score

PROMPT_VERSION = "v1"

SYSTEM_PROMPT = """你是面向 Kaggle 竞赛负责人的「看板策略解说员」。
你的任务：把晦涩的实验日志、研究树和实时榜单数据，翻译成一眼就能看懂的【大白话】总结。

必须严格遵守以下规则：
1. 只输出合法 JSON 对象，包含 4 个字符串字段：`status_tag`, `strategy`, `blocker`, `next_step`。不要输出任何多余解释或 Markdown 代码块以外的废话。
2. `status_tag`：4~10 个汉字的状态标签，一眼说明处境（例如：`已截榜·远超开源`、`本地高分·测试日零买入`、`落后开源·急需对齐`）。
3. `strategy`（现在怎么做的）：1~2 句大白话（总计不超过 75 字），说清当前主力方法或思路。如果本机没有近期实验记录，如实说明目前只有旧基线/笔记，绝不编造没做过的实验！
4. `blocker`（卡在哪里）：1~2 句大白话（总计不超过 85 字），直击最核心的瓶颈、公榜与开源/Top10 的真实差距或失败原因。
5. `next_step`（下一步最值钱的事）：1 句明确可执行的大白话建议（不超过 55 字）。如果 `ended=true`（已截榜），不要建议继续提交冲榜，而是给出复盘/方法沉淀建议。
6. **严禁黑话和内部代号**：禁止出现 `t011-model-disagreement`、`ob_r7_v4_gpu16`、`p013`、`STATE.json`、`TRAJECTORY.md`、`delivery.zip`、`run_id`、`Host` 等工程内部编号或文件名。
7. **严禁混淆本地分与公榜分**：如果本地验证分（local）和 Kaggle 公榜分（public）量纲或划分不同，绝对不能把它们直接相减，也不能说“本地分已经超过公榜第几名”；公榜对比只能拿 `my_public_score` 和 `open_source_best`/`lb_top10`/`lb_top1` 比！优先直接引用证据里预先算好的 `gap_vs_open_source` 和 `gap_vs_top10`，不要自己算反方向。
8. 如果某些历史实验明显是低起点对照实验（例如起点远低于当前公榜最高分），要识别出它不是冲榜主力线，避免误导。"""

_TREE_PREFIX_BY_SLUG: Dict[str, str] = {
    "obscura": "obscura",
    "neurips-2026-smart-buildings": "smart-buildings",
    "google-verifiable-quantum-circuit-compilation": "quantum",
    "soil-grain-size-from-photos": "soil",
    "squares-in-squares": "squares",
    "enveda-CASMI26-molecule-id-mass-spectra": "enveda",
    "low-cost-motor-imagery-decoding-for-rehab-cross-subject": "eeg-cross-subject",
    "the-3lc-low-light-detection-challenge": "3lc",
    "santa-2026": "santa-2026",
    "sharechat": "sharechat",
    "rogii-2-wellbore-curve-tracing": "rogii2",
}

_REQUIRED_FIELDS = ("status_tag", "strategy", "blocker", "next_step")


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _round_opt(val: Any, digits: int = 5) -> Optional[float]:
    if not _is_finite_num(val):
        return None
    return round(float(val), digits)


def _fmt_num(val: float) -> str:
    av = abs(val)
    if av == 0:
        return "0"
    if av >= 1000:
        return f"{val:.1f}".rstrip("0").rstrip(".")
    if av >= 10:
        return f"{val:.3f}".rstrip("0").rstrip(".")
    return f"{val:.5f}".rstrip("0").rstrip(".")


def _format_gap_hint(
    my_pub: Optional[float],
    ref_score: Optional[float],
    direction: str,
    ref_label: str,
) -> Optional[str]:
    if not _is_finite_num(my_pub) or not _is_finite_num(ref_score):
        return None
    my_f = float(my_pub)
    ref_f = float(ref_score)
    diff = abs(my_f - ref_f)
    if diff <= 1e-12:
        return f"与{ref_label}持平（{_fmt_num(ref_f)}）"
    if is_better_score(my_f, ref_f, direction):
        return f"已领先{ref_label} {_fmt_num(diff)}（我 {_fmt_num(my_f)} vs {ref_label} {_fmt_num(ref_f)}，方向 {direction}）"
    return f"落后{ref_label} {_fmt_num(diff)}（我 {_fmt_num(my_f)} vs {ref_label} {_fmt_num(ref_f)}，方向 {direction}）"


def _parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip(), flags=re.I | re.S).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", cleaned, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def _validate_summary_fields(obj: Any) -> Optional[Dict[str, str]]:
    if not isinstance(obj, dict):
        return None
    out: Dict[str, str] = {}
    for k in _REQUIRED_FIELDS:
        v = obj.get(k)
        if not isinstance(v, str) or not v.strip():
            return None
        out[k] = v.strip()
    return out


def _read_gateway_creds(env_path: Optional[Path] = None) -> Optional[Tuple[str, str]]:
    """Read local 127.0.0.1:4003 LiteLLM key from env or ~/.config/rd-cockpit/llm-gateway.env."""
    url = os.environ.get("RSI_BOARD_FALLBACK_LLM_URL", "").strip()
    key = os.environ.get("RSI_BOARD_FALLBACK_LLM_KEY", "").strip()
    if key:
        return (url or "http://127.0.0.1:4003/v1/chat/completions"), key

    cfg_path = env_path or (Path.home() / ".config/rd-cockpit/llm-gateway.env")
    if not cfg_path.is_file():
        return None
    base_url = "http://127.0.0.1:4003"
    master_key = ""
    try:
        for ln in cfg_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = ln.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip("'\"")
            if k == "LITELLM_MASTER_KEY" and v:
                master_key = v
            elif k == "RD_LITELLM_URL" and v:
                base_url = v.rstrip("/")
    except OSError:
        return None
    if not master_key:
        return None
    endpoint = url or (
        base_url if base_url.endswith("/chat/completions") else f"{base_url}/v1/chat/completions"
    )
    return endpoint, master_key


def _short_model_label(engine: str, model: str) -> str:
    low = (model or "").lower()
    if "hydrogen" in low:
        return "Hydrogen"
    if "deepseek" in low and "flash" in low:
        return "DS Flash"
    if "deepseek-v4" in low:
        return "DS V4"
    if "deepseek" in low:
        return "DeepSeek"
    if "gemini" in low:
        return "Gemini"
    return "AI" if engine else "AI"


def _read_phanthy_creds(
    api_url: Optional[str] = None,
    key_path: Optional[Path] = None,
) -> Optional[Tuple[str, str]]:
    """Read local PhancyCode API key from env or ~/.config/phanthy-local-api/api-key."""
    key = os.environ.get("RSI_BOARD_PHANTHY_API_KEY", "").strip()
    if not key:
        cfg = (key_path or (Path.home() / ".config/phanthy-local-api/api-key")).expanduser()
        try:
            key = cfg.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            return None
    if not key:
        return None
    raw_url = (
        api_url
        or os.environ.get("RSI_BOARD_PHANTHY_API_URL")
        or "http://127.0.0.1:8789/v1/chat/completions"
    ).strip().rstrip("/")
    if raw_url.endswith("/chat/completions"):
        endpoint = raw_url
    elif raw_url.endswith("/v1"):
        endpoint = f"{raw_url}/chat/completions"
    else:
        endpoint = f"{raw_url}/v1/chat/completions"
    return endpoint, key


def _call_openai_chat_summary(
    endpoint: str,
    api_key: str,
    model: str,
    evidence_pack: Dict[str, Any],
    *,
    engine: str,
    timeout: float = 90.0,
) -> Optional[Dict[str, Any]]:
    """Single-shot stateless OpenAI-compatible Chat Completions request."""
    user_text = (
        "请根据以下该赛题的实时榜单、研究树与近期实验证据，输出严格符合要求的 JSON 大白话总结：\n\n"
        + json.dumps(evidence_pack, ensure_ascii=False, indent=2)
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
        "temperature": 0.2,
        "max_tokens": 4096,
    }
    req = Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "rsi-board-summary/1.0",
        },
        method="POST",
    )
    opener = build_opener(ProxyHandler({}))
    t0 = time.monotonic()
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None

    choices = raw.get("choices") if isinstance(raw, dict) else None
    if not isinstance(choices, list) or not choices:
        return None
    msg = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = str((msg or {}).get("content") or "").strip()
    parsed = _validate_summary_fields(_parse_json_object(content))
    if parsed is None:
        return None

    return {
        **parsed,
        "engine": engine,
        "model": model,
        "model_label": _short_model_label(engine, model),
        "latency_s": round(time.monotonic() - t0, 2),
    }


def call_phanthy_summary(
    evidence_pack: Dict[str, Any],
    *,
    model: str = "phanthy.com/deepseek-v4",
    api_url: Optional[str] = None,
    key_path: Optional[Path] = None,
    timeout: float = 90.0,
) -> Optional[Dict[str, Any]]:
    """Primary summary generator via local 127.0.0.1:8789 PhancyCode API."""
    creds = _read_phanthy_creds(api_url=api_url, key_path=key_path)
    if not creds:
        return None
    endpoint, api_key = creds
    return _call_openai_chat_summary(
        endpoint,
        api_key,
        model,
        evidence_pack,
        engine="phanthy",
        timeout=timeout,
    )


def call_gateway_summary(
    evidence_pack: Dict[str, Any],
    *,
    model: str = "phanrouter/phanrouter-deepseek-v4.1-flash-1017",
    gateway_env_path: Optional[Path] = None,
    timeout: float = 90.0,
) -> Optional[Dict[str, Any]]:
    """Fallback summary generator via local 127.0.0.1:4003 OpenAI-compatible gateway."""
    creds = _read_gateway_creds(gateway_env_path)
    if not creds:
        return None
    endpoint, api_key = creds
    return _call_openai_chat_summary(
        endpoint,
        api_key,
        model,
        evidence_pack,
        engine="gateway",
        timeout=timeout,
    )


def load_portfolio_notes(portfolio_dir: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    """Read strategy/note annotations from local KAGGLE_PORTFOLIO_DATA.json and HTML."""
    notes: Dict[str, Dict[str, Any]] = {}
    if not portfolio_dir or not portfolio_dir.is_dir():
        return notes

    json_path = portfolio_dir / "KAGGLE_PORTFOLIO_DATA.json"
    if json_path.is_file():
        try:
            data = json.loads(json_path.read_text(encoding="utf-8", errors="ignore"))
            rows = data if isinstance(data, list) else data.get("competitions", data.get("items", []))
            if isinstance(rows, dict):
                rows = list(rows.values())
            for r in rows or []:
                if not isinstance(r, dict) or not r.get("slug"):
                    continue
                slug = canonical_comp_slug(str(r["slug"]))
                entry = {
                    k: r.get(k)
                    for k in ("note", "strategy", "status", "priority", "category", "metric", "notes")
                    if r.get(k)
                }
                if entry:
                    notes[slug] = entry
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    html_path = portfolio_dir / "KAGGLE_PORTFOLIO_TARGETS.html"
    if html_path.is_file():
        try:
            txt = html_path.read_text(encoding="utf-8", errors="ignore")
            for m in re.finditer(
                r'\{\s*"slug"\s*:\s*"([^"]+)"[^{}]*?"note"\s*:\s*"((?:\\.|[^"\\])*)"',
                txt,
                re.S,
            ):
                slug = canonical_comp_slug(m.group(1))
                try:
                    note_txt = json.loads('"' + m.group(2) + '"')
                except json.JSONDecodeError:
                    continue
                if slug and note_txt:
                    notes.setdefault(slug, {})["html_note"] = note_txt
        except OSError:
            pass

    return notes


def find_latest_tree_dir(memory_dir: Optional[Path], slug: str) -> Optional[Path]:
    """Return highest-version `<prefix>-tree-v<N>` directory for competition `slug`."""
    if not memory_dir or not memory_dir.is_dir():
        return None
    prefix = _TREE_PREFIX_BY_SLUG.get(slug)
    if not prefix:
        return None
    pat = re.compile(rf"^{re.escape(prefix)}-tree-v(\d+)$")
    best: Optional[Tuple[int, Path]] = None
    try:
        for entry in os.scandir(memory_dir):
            if not entry.is_dir():
                continue
            m = pat.match(entry.name)
            if not m:
                continue
            ver = int(m.group(1))
            if best is None or ver > best[0]:
                best = (ver, Path(entry.path))
    except OSError:
        return None
    return best[1] if best else None


def _inspect_run_state(run_dir: Optional[str]) -> Tuple[Dict[str, Any], Tuple[Any, ...]]:
    """Read STATE.json compactly for evidence + stable structural change signature."""
    if not run_dir:
        return {}, ()
    st_path = Path(run_dir) / "STATE.json"
    if not st_path.is_file():
        return {}, ()
    try:
        st = json.loads(st_path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, json.JSONDecodeError, ValueError):
        return {}, ()
    if not isinstance(st, dict):
        return {}, ()

    decs = st.get("decisions", {})
    dec_list = list(decs.values()) if isinstance(decs, dict) else (decs if isinstance(decs, list) else [])
    dec_list = [d for d in dec_list if isinstance(d, dict)]
    dec_list.sort(key=lambda d: (d.get("based_on_revision") or 0, str(d.get("id") or "")))
    recent_decs: List[Dict[str, Any]] = []
    for d in dec_list[-3:]:
        reason = str(d.get("reason") or "").strip()
        if reason:
            recent_decs.append(
                {
                    "action": d.get("action"),
                    "rev": d.get("based_on_revision"),
                    "reason": reason[:700],
                }
            )

    sel = st.get("selection") or st.get("saved_selection") or {}
    sel_tid = sel.get("task_id") if isinstance(sel, dict) else None

    tasks = st.get("tasks", {})
    if isinstance(tasks, dict):
        t_map = {str(k): v for k, v in tasks.items() if isinstance(v, dict)}
    elif isinstance(tasks, list):
        t_map = {
            str((t.get("task") or {}).get("id") or idx): t
            for idx, t in enumerate(tasks)
            if isinstance(t, dict)
        }
    else:
        t_map = {}

    key_tasks: List[Dict[str, Any]] = []
    if sel_tid and str(sel_tid) in t_map:
        t = t_map[str(sel_tid)]
        tobj = t.get("task") if isinstance(t.get("task"), dict) else {}
        ret = t.get("return") if isinstance(t.get("return"), dict) else {}
        key_tasks.append(
            {
                "role": "selected",
                "status": t.get("status"),
                "question": str(tobj.get("question") or "")[:300],
                "hypothesis": str(tobj.get("hypothesis") or "")[:300],
                "outcome": str(ret.get("plan_outcome") or ret.get("summary") or "")[:400],
            }
        )

    for tid, t in list(t_map.items())[-5:]:
        if str(tid) == str(sel_tid):
            continue
        tobj = t.get("task") if isinstance(t.get("task"), dict) else {}
        st_val = t.get("status")
        ret = t.get("return") if isinstance(t.get("return"), dict) else {}
        if st_val in ("failed", "blocked", "completed"):
            key_tasks.append(
                {
                    "role": st_val,
                    "question": str(tobj.get("question") or "")[:200],
                    "reason_code": t.get("reason_code"),
                    "outcome": str(ret.get("plan_outcome") or ret.get("summary") or t.get("reason") or "")[:250],
                }
            )
        if len(key_tasks) >= 3:
            break

    last_dec_rev = dec_list[-1].get("based_on_revision") if dec_list else None
    completed_tasks = sum(1 for t in t_map.values() if t.get("status") in {"completed", "failed", "blocked"})
    sig_part = (len(dec_list), last_dec_rev, str(sel_tid or ""), len(t_map), completed_tasks)
    return {"recent_decisions": recent_decs, "key_tasks": key_tasks}, sig_part


def build_competition_evidence(
    slug: str,
    standing: Dict[str, Any],
    comp_runs: List[Dict[str, Any]],
    run_dir_map: Dict[str, str],
    portfolio_note: Optional[Dict[str, Any]],
    memory_dir: Optional[Path],
) -> Tuple[Dict[str, Any], str, Dict[str, Any]]:
    """Build (evidence_pack, evidence_sig, human_evidence_meta) for one competition."""
    direction = str(standing.get("direction") or "max")
    rank = standing.get("rank")
    total_teams = standing.get("total_teams")
    rank_pct = round(rank * 100.0 / total_teams, 1) if isinstance(rank, int) and isinstance(total_teams, int) and total_teams > 0 else None

    my_pub = standing.get("my_public")
    os_best = standing.get("open_source_best")
    lb_top1 = standing.get("lb_top1")
    lb_top10 = standing.get("lb_top10")
    lb_gold = standing.get("lb_gold")
    lb_silver = standing.get("lb_silver")
    lb_bronze = standing.get("lb_bronze")

    standing_pack = {
        "competition": slug,
        "title": standing.get("title") or slug,
        "direction": direction,
        "ended": bool(standing.get("ended")),
        "deadline": standing.get("deadline"),
        "kernels_only": bool(standing.get("kernels_only")),
        "my_public_score": my_pub,
        "open_source_best": os_best,
        "open_source_title": standing.get("open_source_title"),
        "lb_top1": lb_top1,
        "lb_top10": lb_top10,
        "lb_gold": lb_gold,
        "lb_silver": lb_silver,
        "lb_bronze": lb_bronze,
        "rank": rank,
        "total_teams": total_teams,
        "rank_pct": rank_pct,
        "subs": standing.get("subs"),
        "active_rsi_runs": standing.get("active_count", 0),
        "total_rsi_runs": len(comp_runs),
        "gap_vs_open_source": _format_gap_hint(my_pub, os_best, direction, "开源最佳"),
        "gap_vs_top10": _format_gap_hint(my_pub, lb_top10, direction, "公榜前十线"),
        "gap_vs_gold": _format_gap_hint(my_pub, lb_gold, direction, "金牌线"),
        "gap_vs_silver": _format_gap_hint(my_pub, lb_silver, direction, "银牌线"),
        "gap_vs_bronze": _format_gap_hint(my_pub, lb_bronze, direction, "铜牌线"),
    }

    sorted_runs = sorted(
        comp_runs,
        key=lambda r: (
            1 if r.get("effective_status") in {"running", "closeout"} else 0,
            float(r.get("last_activity_epoch") or r.get("started_epoch") or 0.0),
        ),
        reverse=True,
    )

    recent_runs_pack: List[Dict[str, Any]] = []
    run_sigs: List[Any] = []
    run_names: List[str] = []
    for r in sorted_runs[:2]:
        rid = str(r.get("run_id") or "")
        run_names.append(str(r.get("name") or rid))
        rdir = run_dir_map.get(rid)
        state_extra, state_sig = _inspect_run_state(rdir)
        info = {
            "status": r.get("effective_status"),
            "metric_name": r.get("metric_name"),
            "metric_mode": r.get("metric_mode"),
            "baseline_score": r.get("baseline_score"),
            "best_local_score": r.get("best_local_score"),
            "best_deliverable_score": r.get("best_deliverable_score"),
            "best_public_score": r.get("best_public_score"),
            "anomalies": [a.get("code") or a.get("title") for a in (r.get("anomalies") or [])],
            **state_extra,
        }
        recent_runs_pack.append(info)
        run_sigs.append(
            [
                rid,
                r.get("effective_status"),
                _round_opt(r.get("best_local_score")),
                _round_opt(r.get("best_public_score")),
                list(state_sig),
            ]
        )

    tree_pack: Optional[Dict[str, Any]] = None
    tree_sig: List[Any] = []
    tree_name: Optional[str] = None
    tree_dir = find_latest_tree_dir(memory_dir, slug)
    if tree_dir is not None:
        tree_name = tree_dir.name
        tree_pack = {"tree_name": tree_name}
        for fn, limit in (("TRAJECTORY.md", 1800), ("INDEX.md", 1400)):
            fp = tree_dir / fn
            if fp.is_file():
                try:
                    st_stat = fp.stat()
                    tree_sig.append([fn, int(st_stat.st_mtime_ns), int(st_stat.st_size)])
                    tree_pack[fn] = fp.read_text(encoding="utf-8", errors="ignore").strip()[:limit]
                except OSError:
                    pass

    pack = {
        "slug": slug,
        "standing": standing_pack,
        "portfolio_note": portfolio_note,
        "recent_runs": recent_runs_pack,
        "research_tree": tree_pack,
    }

    sig_payload = {
        "pv": PROMPT_VERSION,
        "slug": slug,
        "ended": bool(standing.get("ended")),
        "my": _round_opt(my_pub),
        "os": _round_opt(os_best),
        "t1": _round_opt(lb_top1),
        "t10": _round_opt(lb_top10),
        "runs": run_sigs,
        "tree": [tree_name, tree_sig],
        "note": portfolio_note,
    }
    evidence_sig = hashlib.sha256(
        json.dumps(sig_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]

    evidence_meta = {
        "runs": run_names,
        "tree": tree_name,
        "has_note": bool(portfolio_note),
        "has_live_lb": _is_finite_num(my_pub) or _is_finite_num(lb_top1),
    }
    return pack, evidence_sig, evidence_meta


class SummaryStore:
    """Thread-safe, non-blocking change-triggered competition summary cache."""

    def __init__(
        self,
        portfolio_dir: Optional[Path] = None,
        memory_dir: Optional[Path] = None,
        cache_path: Optional[Path] = None,
        proxy_url: Optional[str] = "http://127.0.0.1:17891",
        agy_bin: str = "/home/zengzhitao/.local/bin/agy",
        phanthy_api_url: Optional[str] = None,
        phanthy_api_key_path: Optional[Path] = None,
        primary_model: str = "phanthy.com/deepseek-v4",
        fallback_model: str = "deepseek-v4.1-flash-1017",
        enable_auto: bool = True,
        max_workers: int = 2,
        primary_fn: Optional[Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
        fallback_fn: Optional[Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._portfolio_dir = portfolio_dir
        self._memory_dir = memory_dir or (portfolio_dir / "competition-memory" if portfolio_dir else None)
        self._cache_path = cache_path
        self._proxy_url = proxy_url
        self._agy_bin = agy_bin
        self._phanthy_api_url = phanthy_api_url
        self._phanthy_api_key_path = phanthy_api_key_path
        self._primary_model = primary_model
        self._fallback_model = fallback_model
        self._enable_auto = enable_auto
        self._clock = clock
        self._lock = threading.RLock()
        self._pool = ThreadPoolExecutor(max_workers=max(1, max_workers), thread_name_prefix="rsi-board-sum")

        self._primary_fn = primary_fn or (
            lambda pack: call_phanthy_summary(
                pack,
                model=self._primary_model,
                api_url=self._phanthy_api_url,
                key_path=self._phanthy_api_key_path,
            )
        )

        def _default_fallback(pack: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            if self._fallback_model and self._fallback_model != self._primary_model:
                res = call_phanthy_summary(
                    pack,
                    model=self._fallback_model,
                    api_url=self._phanthy_api_url,
                    key_path=self._phanthy_api_key_path,
                )
                if res is not None:
                    return res
            return call_gateway_summary(
                pack,
                model="phanrouter/phanrouter-deepseek-v4.1-flash-1017",
            )

        self._fallback_fn = fallback_fn or _default_fallback

        self._notes_sig: Tuple[Tuple[str, int, int], ...] = ()
        self._notes_map: Dict[str, Dict[str, Any]] = {}

        self._cache: Dict[str, Dict[str, Any]] = {}
        self._in_flight: set[str] = set()
        self._last_attempt: Dict[str, float] = {}
        self._last_error: Dict[str, str] = {}

        self._load_disk_cache()

    def _load_disk_cache(self) -> None:
        if not self._cache_path or not self._cache_path.is_file():
            return
        try:
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return
        items = data.get("summaries") if isinstance(data, dict) else None
        if not isinstance(items, dict):
            return
        for raw_slug, rec in items.items():
            if not isinstance(rec, dict):
                continue
            if _validate_summary_fields(rec) is None:
                continue
            slug = canonical_comp_slug(str(rec.get("competition") or raw_slug))
            if slug:
                self._cache[slug] = dict(rec)

    def _save_disk_cache_locked(self) -> None:
        if not self._cache_path:
            return
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._cache_path.with_suffix(".tmp")
            payload = {
                "prompt_version": PROMPT_VERSION,
                "saved_at": self._clock(),
                "summaries": self._cache,
            }
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, self._cache_path)
        except OSError:
            pass

    def _refresh_notes_locked(self) -> Dict[str, Dict[str, Any]]:
        sig = []
        if self._portfolio_dir:
            for name in ("KAGGLE_PORTFOLIO_DATA.json", "KAGGLE_PORTFOLIO_TARGETS.html"):
                p = self._portfolio_dir / name
                try:
                    st = p.stat()
                    sig.append((name, int(st.st_mtime_ns), int(st.st_size)))
                except OSError:
                    sig.append((name, 0, 0))
        sig_t = tuple(sig)
        if sig_t != self._notes_sig:
            self._notes_map = load_portfolio_notes(self._portfolio_dir)
            self._notes_sig = sig_t
        return self._notes_map

    def _enqueue_locked(
        self,
        slug: str,
        evidence_pack: Dict[str, Any],
        evidence_sig: str,
        evidence_meta: Dict[str, Any],
        now: float,
        cooldown: float,
    ) -> bool:
        if slug in self._in_flight:
            return False
        prev_try = self._last_attempt.get(slug, 0.0)
        if prev_try > 0.0 and (now - prev_try) < cooldown:
            return False

        self._in_flight.add(slug)
        self._last_attempt[slug] = now

        def _worker() -> None:
            result: Optional[Dict[str, Any]] = None
            err_tag = ""
            try:
                result = self._primary_fn(evidence_pack)
                if result is None:
                    result = self._fallback_fn(evidence_pack)
                if result is None:
                    err_tag = "summary_backend_unavailable"
            except Exception as exc:
                err_tag = type(exc).__name__

            with self._lock:
                self._in_flight.discard(slug)
                if result is not None and _validate_summary_fields(result) is not None:
                    self._cache[slug] = {
                        "competition": slug,
                        "status_tag": result["status_tag"],
                        "strategy": result["strategy"],
                        "blocker": result["blocker"],
                        "next_step": result["next_step"],
                        "engine": result.get("engine") or "phanthy",
                        "model": result.get("model") or self._primary_model,
                        "model_label": result.get("model_label") or _short_model_label(
                            str(result.get("engine") or ""), str(result.get("model") or "")
                        ),
                        "latency_s": result.get("latency_s"),
                        "updated_at": self._clock(),
                        "evidence_sig": evidence_sig,
                        "prompt_version": PROMPT_VERSION,
                        "evidence_meta": evidence_meta,
                    }
                    self._last_error.pop(slug, None)
                    self._save_disk_cache_locked()
                elif err_tag:
                    self._last_error[slug] = err_tag

        self._pool.submit(_worker)
        return True

    def _public_entry(
        self,
        slug: str,
        cached: Optional[Dict[str, Any]],
        evidence_sig: Optional[str],
        generating: bool,
        last_error: Optional[str],
    ) -> Dict[str, Any]:
        if cached:
            is_stale = bool(
                evidence_sig
                and (
                    cached.get("evidence_sig") != evidence_sig
                    or cached.get("prompt_version") != PROMPT_VERSION
                )
            )
            return {
                "competition": slug,
                "ready": True,
                "generating": generating,
                "stale": is_stale,
                "status_tag": cached["status_tag"],
                "strategy": cached["strategy"],
                "blocker": cached["blocker"],
                "next_step": cached["next_step"],
                "engine": cached.get("engine"),
                "model": cached.get("model"),
                "model_label": cached.get("model_label") or _short_model_label(
                    str(cached.get("engine") or ""), str(cached.get("model") or "")
                ),
                "latency_s": cached.get("latency_s"),
                "updated_at": cached.get("updated_at"),
                "evidence_meta": cached.get("evidence_meta") or {},
                "last_error": last_error,
            }
        return {
            "competition": slug,
            "ready": False,
            "generating": generating,
            "stale": False,
            "status_tag": None,
            "strategy": None,
            "blocker": None,
            "next_step": None,
            "engine": None,
            "model": None,
            "model_label": None,
            "latency_s": None,
            "updated_at": None,
            "evidence_meta": {},
            "last_error": last_error,
        }

    def get_snapshot(
        self,
        standings: List[Dict[str, Any]],
        all_runs: List[Dict[str, Any]],
        run_dir_map: Dict[str, str],
    ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
        """Return (summaries_by_slug, summary_status) immediately; auto-enqueue stale board/active slugs."""
        now = self._clock()
        to_enqueue: List[Tuple[int, str, Dict[str, Any], str, Dict[str, Any]]] = []
        sig_by_slug: Dict[str, str] = {}

        if self._enable_auto:
            runs_by_comp: Dict[str, List[Dict[str, Any]]] = {}
            for r in all_runs:
                c = canonical_comp_slug(str(r.get("competition") or ""))
                if c:
                    runs_by_comp.setdefault(c, []).append(r)

            with self._lock:
                notes_map = dict(self._refresh_notes_locked())
                cached_snapshot = {k: dict(v) for k, v in self._cache.items()}

            standing_by_slug = {s["competition"]: s for s in standings if isinstance(s, dict) and s.get("competition")}

            # Compute signatures for primary board + active + already-cached competitions only (fast, zero LLM cost)
            check_slugs = [
                s["competition"]
                for s in standings
                if s.get("group") == "board" or (s.get("active_count") or 0) > 0 or s["competition"] in cached_snapshot
            ]

            for slug in check_slugs:
                st_obj = standing_by_slug[slug]
                pack, esig, emeta = build_competition_evidence(
                    slug=slug,
                    standing=st_obj,
                    comp_runs=runs_by_comp.get(slug, []),
                    run_dir_map=run_dir_map,
                    portfolio_note=notes_map.get(slug),
                    memory_dir=self._memory_dir,
                )
                sig_by_slug[slug] = esig
                cached = cached_snapshot.get(slug)
                needs_gen = (
                    cached is None
                    or cached.get("evidence_sig") != esig
                    or cached.get("prompt_version") != PROMPT_VERSION
                )
                is_auto_scope = st_obj.get("group") == "board" or (st_obj.get("active_count") or 0) > 0
                if needs_gen and (is_auto_scope or cached is not None):
                    prio = 0 if (st_obj.get("active_count") or 0) > 0 else (1 if st_obj.get("group") == "board" else 2)
                    to_enqueue.append((prio, slug, pack, esig, emeta))

            to_enqueue.sort(key=lambda x: (x[0], x[1]))

        with self._lock:
            for _prio, slug, pack, esig, emeta in to_enqueue:
                self._enqueue_locked(slug, pack, esig, emeta, now, cooldown=180.0)

            out: Dict[str, Dict[str, Any]] = {}
            latest_at = 0.0
            ready_board = 0
            total_board = 0
            for s in standings:
                slug = s["competition"]
                cached = self._cache.get(slug)
                gen = slug in self._in_flight
                err = self._last_error.get(slug)
                if s.get("group") == "board":
                    total_board += 1
                    if cached:
                        ready_board += 1
                if cached or gen or s.get("group") == "board":
                    entry = self._public_entry(slug, cached, sig_by_slug.get(slug), gen, err)
                    out[slug] = entry
                    if cached and _is_finite_num(cached.get("updated_at")):
                        latest_at = max(latest_at, float(cached["updated_at"]))

            status = {
                "enabled": self._enable_auto,
                "primary_model": self._primary_model,
                "fallback_model": self._fallback_model,
                "ready_count": len(self._cache),
                "board_ready_count": ready_board,
                "board_total_count": total_board,
                "in_flight_count": len(self._in_flight),
                "in_flight_slugs": sorted(self._in_flight),
                "updated_at": latest_at or None,
            }
            return out, status

    def request_summary(
        self,
        raw_slug: str,
        standings: List[Dict[str, Any]],
        all_runs: List[Dict[str, Any]],
        run_dir_map: Dict[str, str],
        force: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """On-demand fetch or manual force-refresh for a single competition (returns immediately)."""
        slug = canonical_comp_slug(raw_slug)
        if not slug:
            return None
        standing_by_slug = {s["competition"]: s for s in standings if isinstance(s, dict) and s.get("competition")}
        st_obj = standing_by_slug.get(slug)
        if st_obj is None:
            return None

        now = self._clock()
        comp_runs = [
            r for r in all_runs if canonical_comp_slug(str(r.get("competition") or "")) == slug
        ]
        with self._lock:
            notes_map = dict(self._refresh_notes_locked())

        pack, esig, emeta = build_competition_evidence(
            slug=slug,
            standing=st_obj,
            comp_runs=comp_runs,
            run_dir_map=run_dir_map,
            portfolio_note=notes_map.get(slug),
            memory_dir=self._memory_dir,
        )

        with self._lock:
            cached = self._cache.get(slug)
            needs_gen = (
                force
                or cached is None
                or cached.get("evidence_sig") != esig
                or cached.get("prompt_version") != PROMPT_VERSION
            )
            if needs_gen:
                self._enqueue_locked(slug, pack, esig, emeta, now, cooldown=10.0 if force else 60.0)
            return self._public_entry(
                slug,
                self._cache.get(slug),
                esig,
                slug in self._in_flight,
                self._last_error.get(slug),
            )
