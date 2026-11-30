"""Prepare versioned public code and prior-art evidence for a competition run."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


PRIOR_ART_BRIEF_MAX_BYTES = 6144


PUBLIC_KERNELS_BRIEF_MAX_BYTES = 5120


DEFAULT_PUBLIC_PROXY = "http://127.0.0.1:17891"


def _copy_tree_clean(src: Path, dst: Path, *, ignore_names: tuple[str, ...] = ("__pycache__", ".pytest_cache")) -> None:
    """Copy a directory without symlinks or bytecode caches so director snapshot() stays clean."""
    def _ignore(_dir: str, names: list[str]) -> set[str]:
        return {n for n in names if n in ignore_names or n.endswith(".pyc")}

    shutil.copytree(src, dst, symlinks=False, ignore=_ignore)


def stage_p_with_prior_art_skill(p_path: Path, run_root: Path, prior_art_skill: Path | None) -> tuple[Path, bool]:
    """Bundle comp-prior-art-evolution into run_root/staged-p/skills/ without touching agent worktree or M."""
    if not prior_art_skill or not (prior_art_skill / "SKILL.md").is_file():
        return p_path, False
    skill_name = prior_art_skill.name
    if (p_path / "skills" / skill_name / "SKILL.md").is_file():
        return p_path, True
    staged_p = run_root / "staged-p"
    if staged_p.exists():
        shutil.rmtree(staged_p)
    _copy_tree_clean(p_path, staged_p)
    dst_skill = staged_p / "skills" / skill_name
    dst_skill.parent.mkdir(parents=True, exist_ok=True)
    dst_skill.mkdir(parents=True, exist_ok=True)
    shutil.copy2(prior_art_skill / "SKILL.md", dst_skill / "SKILL.md")
    for sub in ("references", "scripts"):
        sub_src = prior_art_skill / sub
        if sub_src.is_dir():
            _copy_tree_clean(sub_src, dst_skill / sub)
    return staged_p, True


def _derive_prior_art_query(competition: str, goal_md: Path, explicit_query: str = "") -> str:
    if explicit_query.strip():
        return explicit_query.strip()
    parts = [competition.replace("-", " ").replace("_", " ").strip()]
    if goal_md.is_file():
        for raw in goal_md.read_text(encoding="utf-8", errors="replace").splitlines():
            cleaned = raw.strip().lstrip("#>-* ").strip()
            if cleaned and not cleaned.startswith("```"):
                parts.append(cleaned)
            if len(" ".join(parts)) >= 200:
                break
    return " ".join(parts)[:240].strip()


def _truncate_utf8_lines(text: str, max_bytes: int, suffix: str) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    budget = max(512, max_bytes - len(suffix.encode("utf-8")) - 16)
    out_lines: list[str] = []
    used = 0
    for line in text.splitlines(keepends=True):
        b = len(line.encode("utf-8"))
        if used + b > budget:
            break
        out_lines.append(line)
        used += b
    return "".join(out_lines).rstrip() + "\n\n" + suffix.strip() + "\n"


def prepare_prior_art_brief(
    args,
    run_root: Path,
    prior_art_skill: Path | None,
    corpus_dir: Path | None,
) -> Path | None:
    """Stage PRIOR_FINDINGS_prior_art.md under run_root/prior-art/ so Director auto-inlines it at Turn 0."""
    out_dir = run_root / "prior-art"
    out_file = out_dir / "PRIOR_FINDINGS_prior_art.md"
    explicit_brief = str(getattr(args, "prior_art_brief", "") or "").strip()
    if explicit_brief:
        src = Path(explicit_brief)
        if not src.is_file():
            raise RuntimeError(f"Missing --prior-art-brief file: {src}")
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out_file)
        return out_dir

    if getattr(args, "no_auto_prior_art", False):
        return None
    if not prior_art_skill:
        return None
    script = prior_art_skill / "scripts" / "prior_art_search.py"
    if not script.is_file():
        return None
    if not corpus_dir or not corpus_dir.is_dir():
        return None

    query = _derive_prior_art_query(args.competition, Path(args.goal_md), getattr(args, "prior_art_query", "") or "")
    cmd = [
        sys.executable, "-B", str(script),
        "--query", query,
        "--top-deep", "3",
        "--top-gold", "5",
        "--markdown",
    ]
    kw_list = list(getattr(args, "prior_art_keywords", None) or [])
    if kw_list:
        cmd.extend(["--keywords", *kw_list])
    metric_hint = str(getattr(args, "prior_art_metric", "") or "").strip()
    if not metric_hint and args.metric not in ("dev_score", "delivery_valid", ""):
        metric_hint = args.metric
    if metric_hint:
        cmd.extend(["--metric", metric_hint])

    env = dict(os.environ)
    env["RSI_PRIZE_CORPUS_ROOT"] = str(corpus_dir / "original")
    env["RSI_FARID_SOLUTIONS_YML"] = str(corpus_dir / "farid-kaggle-solutions" / "competitions.yml")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20, env=env)
    if proc.returncode != 0 or not proc.stdout.strip():
        print(
            f"WARNING: auto prior_art_search.py failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()[:240]}",
            file=sys.stderr,
        )
        return None

    header = (
        "# 赛前跨赛先例与 7 阶段进化简报（自动离线检索，只读外部先验，不混入 M）\n\n"
        "> 完整技能与指标/CV 手册已原生挂载至 `.agents/skills/comp-prior-art-evolution/SKILL.md`"
        "（含离线双库脚本 `scripts/prior_art_search.py`、`references/metric-and-cv-playbook.md` 与 GitHub 排雷 `scripts/github_check.py`）。\n\n"
    )
    footer = (
        "> （已截断至 6 KB 前缀预算；赛中如需定向深查或指标速查，可直接运行 "
        "`.agents/skills/comp-prior-art-evolution/scripts/prior_art_search.py` 或阅读其 `references/metric-and-cv-playbook.md`。）"
    )
    body = _truncate_utf8_lines(header + proc.stdout.strip() + "\n", PRIOR_ART_BRIEF_MAX_BYTES, footer)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file.write_text(body, encoding="utf-8")
    return out_dir


_PUBLIC_SCORE_PATTERNS = (
    re.compile(
        r"(?:public\s+(?:lb|leaderboard|score|mcrmse|rmse|auc|f1|acc(?:uracy)?|log.?loss|mae|r2|smape|mape))"
        r"[^0-9\n]{0,16}\*{0,2}([0-9]+\.[0-9]{2,6})\*{0,2}",
        re.IGNORECASE,
    ),
    re.compile(
        r"\*{0,2}([0-9]+\.[0-9]{2,6})\*{0,2}\s*public\s+"
        r"(?:lb|leaderboard|score|mcrmse|rmse|auc|f1|acc(?:uracy)?|log.?loss|mae|r2|smape|mape)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<![a-z0-9_])lb(?:\s+score)?\s*(?:is|:|=|~|≈|\s){1,6}\*{0,2}([0-9]+\.[0-9]{2,6})\*{0,2}",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<![a-z0-9_])scored\s+\*{0,2}([0-9]+\.[0-9]{3,6})\*{0,2}",
        re.IGNORECASE,
    ),
)


def extract_reported_public_scores(
    text: str,
    lb_bounds: tuple[float, float] | None = None,
) -> list[float]:
    """Extract plausible self-reported public LB scores from notebook markdown/header text."""
    if not text:
        return []
    lo_bound, hi_bound = (None, None)
    if lb_bounds is not None:
        a, b = min(lb_bounds), max(lb_bounds)
        if b > 0:
            lo_bound = max(0.0, a * 0.5)
            hi_bound = b * 2.0
    found: list[float] = []
    seen: set[float] = set()
    for pat in _PUBLIC_SCORE_PATTERNS:
        for m in pat.finditer(text):
            try:
                val = float(m.group(1))
            except ValueError:
                continue
            if lo_bound is not None and hi_bound is not None and not (lo_bound <= val <= hi_bound):
                continue
            if val not in seen:
                seen.add(val)
                found.append(val)
    return found


def _score_better(cand: float, ref: float, mode: str) -> bool:
    return (cand < ref) if mode == "min" else (cand > ref)


def render_public_kernels_brief(
    competition: str,
    mode: str,
    payload: dict,
    t0_public_score: float | None = None,
) -> tuple[str, dict]:
    """Render concise Turn-0 live public kernel brief and detect best self-reported public SOTA."""
    lb_rows = payload.get("leaderboard_top") or []
    lb_scores = [float(r["score"]) for r in lb_rows if isinstance(r.get("score"), (int, float))]
    lb_bounds = (min(lb_scores), max(lb_scores)) if lb_scores else None

    kernels = payload.get("kernels") or []
    best_pub_score: float | None = None
    best_pub_ref: str | None = None
    enriched: list[dict] = []
    for k in kernels:
        raw_scores = list(k.get("reported_scores") or [])
        if not raw_scores and k.get("excerpt"):
            raw_scores = extract_reported_public_scores(str(k["excerpt"]), lb_bounds=lb_bounds)
        k_best = (min(raw_scores) if mode == "min" else max(raw_scores)) if raw_scores else None
        if k_best is not None and (best_pub_score is None or _score_better(k_best, best_pub_score, mode)):
            best_pub_score = k_best
            best_pub_ref = str(k.get("ref") or "")
        enriched.append({**k, "reported_scores": raw_scores, "best_reported": k_best})

    public_ahead = (
        best_pub_score is not None
        and t0_public_score is not None
        and _score_better(best_pub_score, float(t0_public_score), mode)
    )
    lines = [
        f"# 赛前实时公开核与榜单简报（`{competition}`, mode=`{mode}`, fetched=`{payload.get('fetched_at', 'unknown')}`）",
        "",
        "> 同时扫描 `score` + `voteCount` + `dateRun` Top 10 并提取首 Cell 自报公榜分与关联 `kernel_sources`（防止遵守规则不导出 CSV 的高分开源核漏检）。",
        "",
    ]
    if lb_rows:
        top1 = lb_rows[0]
        tail = lb_rows[-1]
        lines.append(
            f"- **实时 Public LB 锚点**: #1 `{top1.get('score')}` ({top1.get('team', '?')}) | "
            f"#{len(lb_rows)} `{tail.get('score')}` ({tail.get('team', '?')})"
        )
    if t0_public_score is not None or best_pub_score is not None:
        t0_txt = f"`{float(t0_public_score):.6g}`" if t0_public_score is not None else "`unknown`"
        pub_txt = (
            f"`{best_pub_score:.6g}` (`{best_pub_ref}`)"
            if best_pub_score is not None
            else "`未在公开核正文检测到自报分`"
        )
        lines.append(f"- **我方当前 T0 LB**: {t0_txt} | **公开核检测最好 LB**: {pub_txt}")
    if public_ahead:
        lines.extend([
            "",
            f"> **WARNING (PUBLIC_SOTA_AHEAD)**: 公开源码核 `{best_pub_ref}` 自报公榜分 `{best_pub_score:.6g}` "
            f"优于当前 T0 `{float(t0_public_score):.6g}`！Turn 0 必须先拉取核查其组件与关联库，优先复现公开 SOTA 做新底盘，再叠加正交增量。",
        ])
    lines.extend([
        "",
        "| ref | 列表命中 | 更新日 | votes | 正文自报分 | 关联 kernel_sources | 标题 |",
        "|---|---|---|---:|---|---|---|",
    ])
    for k in enriched[:12]:
        tags = ",".join(k.get("tags") or []) or "-"
        lrun = str(k.get("last_run") or "-")[:10]
        votes = k.get("votes")
        votes_s = str(votes) if votes is not None else "-"
        sc_list = k.get("reported_scores") or []
        sc_s = ", ".join(f"{v:.6g}" for v in sc_list[:3]) if sc_list else "-"
        ksrc = ", ".join(s for s in (k.get("kernel_sources") or []) if s) or "-"
        title = str(k.get("title") or "").replace("|", "/").strip()[:48]
        lines.append(f"| `{k.get('ref', '-')}` | {tags} | {lrun} | {votes_s} | {sc_s} | `{ksrc}` | {title} |")

    footer = "> （公开核简报已截断至 5 KB；需要完整源码或最新更新时直接调 `public_sources` / `kaggle_read` 拉取对应 slug 与 `kernel_sources`。）"
    body = _truncate_utf8_lines("\n".join(lines) + "\n", PUBLIC_KERNELS_BRIEF_MAX_BYTES, footer)
    meta = {
        "status": "ok",
        "fetched_at": payload.get("fetched_at"),
        "kernels_count": len(enriched),
        "best_public_score": best_pub_score,
        "best_public_ref": best_pub_ref,
        "public_ahead_of_t0": public_ahead,
    }
    return body, meta


def _pick_kaggle_python(args) -> str:
    # Prefer agent_python (rsi-system-agent/.venv has working kaggle SDK; host .venv may lack six).
    for cand in (getattr(args, "agent_python", None), getattr(args, "host_python", None), Path(sys.executable)):
        if cand and Path(cand).is_file():
            return str(cand)
    return sys.executable


def prepare_public_kernels_brief(
    args,
    run_root: Path,
    *,
    mode: str,
) -> tuple[Path | None, dict]:
    """Scout live Kaggle public kernels across score/votes/dateRun and stage PRIOR_FINDINGS_public_kernels.md."""
    out_dir = run_root / "prior-art"
    out_file = out_dir / "PRIOR_FINDINGS_public_kernels.md"
    explicit = str(getattr(args, "public_kernels_brief", "") or "").strip()
    if explicit:
        src = Path(explicit)
        if not src.is_file():
            raise RuntimeError(f"Missing --public-kernels-brief file: {src}")
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out_file)
        return out_dir, {"status": "explicit", "brief_path": str(out_file)}

    if getattr(args, "offline_dry_run", False) or getattr(args, "no_public_kernels_scout", False):
        return None, {"status": "skipped"}

    comp = str(getattr(args, "competition", "") or "").strip()
    if not comp:
        return None, {"status": "skipped"}

    score_sort = "scoreDescending" if mode == "max" else "scoreAscending"
    helper = (
        "import glob, json, os, tempfile, time\n"
        "from datetime import datetime, timezone\n"
        "from kaggle.api.kaggle_api_extended import KaggleApi\n"
        "comp, score_sort = os.environ['RSI_SCOUT_COMP'], os.environ['RSI_SCOUT_SCORE_SORT']\n"
        "api = KaggleApi()\n"
        "for i in range(3):\n"
        "    try:\n"
        "        api.authenticate(); break\n"
        "    except Exception:\n"
        "        if i == 2: raise\n"
        "        time.sleep(1.0)\n"
        "lb_top = []\n"
        "try:\n"
        "    for row in (api.competition_leaderboard_view(comp) or [])[:10]:\n"
        "        try: sc = float(row.score)\n"
        "        except Exception: sc = None\n"
        "        if sc is not None:\n"
        "            lb_top.append({'team': str(getattr(row, 'team_name', '') or ''), 'score': sc})\n"
        "except Exception:\n"
        "    pass\n"
        "by_ref = {}\n"
        "order_buckets = {'score': [], 'votes': [], 'recent': []}\n"
        "for label, sort_by in [('score', score_sort), ('votes', 'voteCount'), ('recent', 'dateRun')]:\n"
        "    try:\n"
        "        items = api.kernels_list(competition=comp, sort_by=sort_by, page_size=10) or []\n"
        "    except Exception:\n"
        "        items = []\n"
        "    for idx, k in enumerate(items, 1):\n"
        "        ref = str(getattr(k, 'ref', '') or '').strip()\n"
        "        if not ref: continue\n"
        "        order_buckets[label].append(ref)\n"
        "        rec = by_ref.setdefault(ref, {\n"
        "            'ref': ref,\n"
        "            'author': str(getattr(k, 'author', '') or ''),\n"
        "            'title': str(getattr(k, 'title', '') or ''),\n"
        "            'last_run': str(getattr(k, 'last_run_time', getattr(k, 'lastRunTime', '')) or ''),\n"
        "            'votes': getattr(k, 'total_votes', getattr(k, 'totalVotes', None)),\n"
        "            'tags': [], 'kernel_sources': [], 'dataset_sources': [], 'excerpt': '',\n"
        "        })\n"
        "        rec['tags'].append(f'{label}#{idx}')\n"
        "inspect_refs = []\n"
        "for ref in order_buckets['score'][:3] + order_buckets['votes'][:4] + order_buckets['recent'][:4]:\n"
        "    if ref not in inspect_refs:\n"
        "        inspect_refs.append(ref)\n"
        "    if len(inspect_refs) >= 8:\n"
        "        break\n"
        "with tempfile.TemporaryDirectory() as td:\n"
        "    for ref in inspect_refs:\n"
        "        sub = os.path.join(td, ref.replace('/', '__'))\n"
        "        os.makedirs(sub, exist_ok=True)\n"
        "        try:\n"
        "            api.kernels_pull(ref, path=sub, metadata=True)\n"
        "            mp = os.path.join(sub, 'kernel-metadata.json')\n"
        "            if os.path.isfile(mp):\n"
        "                m = json.load(open(mp, encoding='utf-8'))\n"
        "                by_ref[ref]['kernel_sources'] = [s for s in (m.get('kernel_sources') or []) if s]\n"
        "                by_ref[ref]['dataset_sources'] = [s for s in (m.get('dataset_sources') or []) if s]\n"
        "            chunks = []\n"
        "            for fp in sorted(glob.glob(os.path.join(sub, '*'))):\n"
        "                if fp.endswith('.ipynb'):\n"
        "                    nb = json.load(open(fp, encoding='utf-8', errors='replace'))\n"
        "                    md_n, code_n = 0, 0\n"
        "                    for c in nb.get('cells', []):\n"
        "                        src = ''.join(c.get('source', [])) if isinstance(c.get('source'), list) else str(c.get('source', ''))\n"
        "                        if c.get('cell_type') == 'markdown' and md_n < 4:\n"
        "                            chunks.append(src[:2000]); md_n += 1\n"
        "                        elif c.get('cell_type') == 'code' and code_n < 2:\n"
        "                            chunks.append(src[:1200]); code_n += 1\n"
        "                elif fp.endswith('.py'):\n"
        "                    chunks.append(open(fp, encoding='utf-8', errors='replace').read(2500))\n"
        "            by_ref[ref]['excerpt'] = '\\n'.join(chunks)[:8000]\n"
        "        except Exception:\n"
        "            continue\n"
        "ordered = [by_ref[r] for r in inspect_refs if r in by_ref] + [v for r, v in by_ref.items() if r not in inspect_refs]\n"
        "print(json.dumps({'fetched_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), 'leaderboard_top': lb_top, 'kernels': ordered}, ensure_ascii=False))\n"
    )
    env = dict(os.environ)
    env["RSI_SCOUT_COMP"] = comp
    env["RSI_SCOUT_SCORE_SORT"] = score_sort
    if not env.get("HTTP_PROXY") and not env.get("http_proxy"):
        env["HTTP_PROXY"] = DEFAULT_PUBLIC_PROXY
    if not env.get("HTTPS_PROXY") and not env.get("https_proxy"):
        env["HTTPS_PROXY"] = DEFAULT_PUBLIC_PROXY
    env.setdefault("NO_PROXY", "localhost,127.0.0.1")

    py_bin = _pick_kaggle_python(args)
    try:
        proc = subprocess.run(
            [py_bin, "-B", "-c", helper],
            capture_output=True,
            text=True,
            timeout=45,
            env=env,
        )
    except Exception as exc:
        print(f"WARNING: live public kernel scout skipped ({type(exc).__name__}: {exc})", file=sys.stderr)
        return None, {"status": "error", "error": str(exc)[:200]}

    if proc.returncode != 0 or not proc.stdout.strip():
        err_msg = (proc.stderr or proc.stdout or "").strip()[:240]
        print(f"WARNING: live public kernel scout failed (rc={proc.returncode}): {err_msg}", file=sys.stderr)
        return None, {"status": "error", "error": err_msg}

    try:
        # Kaggle CLI occasionally prints a version warning line before JSON.
        json_line = next(ln for ln in reversed(proc.stdout.splitlines()) if ln.strip().startswith("{"))
        payload = json.loads(json_line)
    except Exception as exc:
        print(f"WARNING: live public kernel scout returned unparseable payload: {exc}", file=sys.stderr)
        return None, {"status": "error", "error": str(exc)[:200]}

    t0_val = float(args.t0_public_score) if getattr(args, "t0_public_score", None) is not None else None
    body, meta = render_public_kernels_brief(comp, mode, payload, t0_public_score=t0_val)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file.write_text(body, encoding="utf-8")
    meta["brief_path"] = str(out_file)
    return out_dir, meta
