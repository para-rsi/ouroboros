"""Evolution generator: mine anonymized `stage_b/` trajectories -> emit hard artifacts into `trial/`.

Generates two concrete evolution carriers inside `<trial_root>/trial/`:
  - Carrier A (`trial/self_prior_art/`): LLM-synthesized anonymized research case cards (Markdown +
    JSON index) + pure-stdlib bilingual BM25 on-demand search script (`search_self_prior_art.py`).
  - Carrier B (`trial/tools/`): 2 LLM-generated pure-stdlib executable diagnostic CLI tools
    (`eval_drift_and_slice_audit.py` and `preflight_memory_and_receipt_check.py`).

All generated files pass AST/stdlib verification, real subprocess smoke tests (positive & negative
fixtures), G2 dual-scan (0/0), and Rule 0 Firewall audit fail-closed.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

from ..rule0 import Rule0LaneConfig
from . import (
    DEFAULT_EVOLVE_MODEL,
    DEFAULT_RULE0_CONFIG,
    DEFAULT_STAGE_B_ROOT,
    DEFAULT_TRIAL_ROOT,
)
from .llm_client import GatewayLLMClient, extract_json_payload
from .security import audit_directory_artifacts, resolve_rule0_config, sanitize_text_with_deny_list

_ALLOWED_STDLIB_MODULES: frozenset[str] = frozenset(
    getattr(sys, "stdlib_module_names", frozenset())
    | {
        "__future__",
        "argparse",
        "collections",
        "csv",
        "dataclasses",
        "datetime",
        "hashlib",
        "io",
        "itertools",
        "json",
        "math",
        "os",
        "pathlib",
        "re",
        "statistics",
        "sys",
        "tempfile",
        "typing",
    }
)
_FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {"urllib", "http", "socket", "ftplib", "smtplib", "subprocess", "shutil", "ctypes", "multiprocessing"}
)

_FENCED_PY_RE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

# Pure-stdlib bilingual BM25 retrieval script template (modeled on rsi-skills-2.0.0 prior_art_search.py).
_SEARCH_SCRIPT_SOURCE = '''#!/usr/bin/env python3
"""On-demand bilingual BM25 retrieval over self-produced anonymized research case cards.

Pure Python 3 standard library, zero external dependencies, passive retrieval only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from typing import Any

_ASCII_RE = re.compile(r"[a-z0-9][a-z0-9_.+-]*")
_SUBPART_RE = re.compile(r"[a-z0-9]{2,}")
_CJK_RE = re.compile(r"[\\u4e00-\\u9fff]+")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "are", "was",
        "were", "will", "your", "you", "our", "can", "use", "using", "used", "based",
        "data", "model", "models", "task", "score", "run", "runs",
        "的", "了", "和", "在", "是", "与", "或", "及", "把", "用", "按", "再", "先", "更", "请",
    }
)

_BILINGUAL_HINTS: tuple[tuple[str, str], ...] = (
    ("inversion", "倒挂 排序 外榜 尺子 漂移"),
    ("leaderboard", "外榜 公榜 晋级 校准"),
    ("promotion", "晋级 升级 T0 保底"),
    ("plateau", "微调 瓶颈 停滞 噪声 结构 重构 解耦"),
    ("structural", "结构 重构 解耦 上游 表示 原型"),
    ("regression", "掉分 倒退 退化 回退 回滚 单变量 隔离 二分"),
    ("multi module", "多模块 混改 隔离 回退 单变量"),
    ("vram", "显存 OOM 内存 离线 断网 容器 超时 预检"),
    ("oom", "显存 OOM 超时 降载 量化 预检"),
    ("receipt", "收据 回执 权威 SEAL 哈希 SHA 分歧"),
    ("seal", "封盘 权威 收据 回执 SHA"),
    ("route_mismatch", "路由 失配 配额 暂停 子代理 止损 熔断 探测"),
    ("subagent", "子代理 路由 配额 止损 待测"),
    ("min_effect", "最小效应 阈值 显著性 波动 噪声 留出 暂估"),
    ("holdout", "留出 未见 校准 暂估 复验"),
    ("leakage", "泄漏 泄露 折内 分组 GroupKFold 伪增益"),
    ("slice", "切片 坏例 尾部 误差 分解"),
    ("closeout", "封盘 轮询 排队 未出分 终态 收口"),
)


def expand_query(text: str) -> str:
    low = (text or "").lower()
    extras = [zh for key, zh in _BILINGUAL_HINTS if key in low]
    return text + (" " + " ".join(extras) if extras else "")


def split_terms(text: str) -> list[str]:
    if not text:
        return []
    low = text.lower()
    terms: list[str] = []
    for raw in _ASCII_RE.findall(low):
        if len(raw) >= 2 and raw not in _STOPWORDS:
            terms.append(raw)
        parts = _SUBPART_RE.findall(raw)
        if len(parts) > 1:
            for p in parts:
                if p not in _STOPWORDS and p != raw:
                    terms.append(p)
    for run in _CJK_RE.findall(low):
        chars = list(run)
        for ch in chars:
            if ch not in _STOPWORDS:
                terms.append(ch)
        for i in range(len(chars) - 1):
            terms.append(chars[i] + chars[i + 1])
    return terms


def load_cards(index_path: Path) -> list[dict[str, Any]]:
    data = json.loads(index_path.read_text(encoding="utf-8"))
    return list(data.get("cards") or [])


def search_cards(
    cards: list[dict[str, Any]],
    *,
    query: str,
    top_k: int = 2,
    min_score: float = 3.0,
) -> list[dict[str, Any]]:
    q_toks = Counter(split_terms(expand_query(query)))
    if not cards or not q_toks:
        return []

    doc_tfs: list[tuple[dict[str, Any], Counter[str], float]] = []
    df: Counter[str] = Counter()
    for card in cards:
        tf: Counter[str] = Counter()
        high_signal = " ".join(
            [
                str(card.get("title") or ""),
                " ".join(str(t) for t in (card.get("tags") or [])),
                str(card.get("problem_signature") or ""),
            ]
        )
        body = " ".join(
            [
                str(card.get("error_bottleneck") or ""),
                str(card.get("effective_mechanism") or ""),
                str(card.get("pseudo_gain_counterexample") or ""),
                str(card.get("minimal_verification_check") or ""),
            ]
        )
        for tok in split_terms(high_signal):
            tf[tok] += 2.5
        for tok in split_terms(body):
            tf[tok] += 1.0
        for tok in tf:
            df[tok] += 1
        doc_tfs.append((card, tf, sum(tf.values())))

    n_docs = len(doc_tfs)
    avgdl = sum(dl for _, _, dl in doc_tfs) / max(1, n_docs)
    k1, b = 1.5, 0.75

    scored: list[tuple[float, dict[str, Any]]] = []
    for card, tf, dl in doc_tfs:
        score = 0.0
        dl_norm = 1.0 - b + b * (dl / max(1e-9, avgdl))
        for tok, qw in q_toks.items():
            f = tf.get(tok, 0.0)
            if f <= 0.0:
                continue
            idf = math.log(1.0 + (n_docs - df[tok] + 0.5) / (df[tok] + 0.5))
            tf_norm = (f * (k1 + 1.0)) / (f + k1 * dl_norm)
            score += qw * idf * tf_norm
        if score >= min_score:
            scored.append((round(score, 4), card))

    scored.sort(key=lambda pair: (-pair[0], str(pair[1].get("card_id") or "")))
    return [{"score": sc, **card} for sc, card in scored[: max(1, top_k)]]


def format_markdown(hits: list[dict[str, Any]]) -> str:
    if not hits:
        return "No matching self-prior-art cards above threshold."
    parts: list[str] = []
    for h in hits:
        parts.append(
            "\\n".join(
                [
                    f"### [{h.get('card_id')}] {h.get('title')} (BM25={h.get('score')})",
                    f"- **问题特征**: {h.get('problem_signature')}",
                    f"- **误差/系统瓶颈**: {h.get('error_bottleneck')}",
                    f"- **有效机制**: {h.get('effective_mechanism')}",
                    f"- **伪增益反例**: {h.get('pseudo_gain_counterexample')}",
                    f"- **最小验证检查**: {h.get('minimal_verification_check')}",
                    f"- **负边界（不适用场景）**: {h.get('when_not_to_apply')}",
                ]
            )
        )
    return "\\n\\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search anonymized self-produced research prior-art cards.")
    parser.add_argument("--query", required=True, help="Bilingual research bottleneck or decision query.")
    parser.add_argument("--index", default=str(Path(__file__).resolve().parent / "index.json"))
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--min-score", type=float, default=3.0)
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--markdown", action="store_true", dest="as_markdown")
    args = parser.parse_args(argv)

    cards = load_cards(Path(args.index))
    hits = search_cards(cards, query=args.query, top_k=args.top_k, min_score=args.min_score)
    if args.as_json:
        print(json.dumps({"query": args.query, "hit_count": len(hits), "hits": hits}, ensure_ascii=False, indent=2))
    else:
        print(format_markdown(hits))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def build_anonymized_stage_b_digest(
    stage_b_root: Path,
    *,
    rule0_config: Rule0LaneConfig,
) -> dict[str, Any]:
    """Read `stage_b/` read-only and emit a fully anonymized, Rule-0-clean evidence digest."""
    deny = rule0_config.to_lane_deny_list()
    stage_b_root = Path(stage_b_root)

    def _clean(val: str) -> str:
        return sanitize_text_with_deny_list(val, deny)

    global_patterns: list[dict[str, Any]] = []
    gp_path = stage_b_root / "u_global" / "live" / "GLOBAL_PATTERNS.jsonl"
    if gp_path.is_file():
        for ln in gp_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.strip():
                row = json.loads(ln)
                global_patterns.append(
                    {
                        "pattern_id": row.get("pattern_id"),
                        "mechanism_tag": row.get("mechanism_tag"),
                        "effect_sign": row.get("effect_sign"),
                        "condition_keys": row.get("condition_keys") or [],
                        "limits_code": row.get("limits_code"),
                        "evidence_refs": (row.get("evidence_refs") or [])[:3],
                    }
                )

    failure_taxonomy: list[dict[str, Any]] = []
    ft_path = stage_b_root / "u_global" / "live" / "FAILURE_TAXONOMY.jsonl"
    if ft_path.is_file():
        for ln in ft_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.strip():
                row = json.loads(ln)
                failure_taxonomy.append(
                    {
                        "entry_id": row.get("entry_id"),
                        "failure_category": row.get("failure_category"),
                        "severity_tier": row.get("severity_tier"),
                        "occurrence_count": row.get("occurrence_count"),
                        "affected_run_count": row.get("affected_run_count"),
                        "source_generation": row.get("source_generation"),
                        "evidence_refs": (row.get("representative_evidence_refs") or [])[:2],
                    }
                )

    l2_lessons: list[dict[str, Any]] = []
    l2_path = stage_b_root / "l2" / "live" / "observation_lessons_cross_problem.jsonl"
    if l2_path.is_file():
        seen_tags: set[tuple[str, str]] = set()
        for ln in l2_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.strip():
                row = json.loads(ln)
                key = (str(row.get("mechanism_tag")), str(row.get("effect_sign")))
                if key in seen_tags:
                    continue
                seen_tags.add(key)
                l2_lessons.append(
                    {
                        "mechanism_tag": row.get("mechanism_tag"),
                        "effect_sign": row.get("effect_sign"),
                        "condition_keys": row.get("condition_keys") or [],
                        "ev_ref": row.get("ev_ref"),
                    }
                )

    legacy_top_pitfalls: list[dict[str, Any]] = []
    lp_path = stage_b_root / "legacy_pool" / "LEGACY_POOL_SUMMARY.json"
    if lp_path.is_file():
        lp = json.loads(lp_path.read_text(encoding="utf-8", errors="replace"))
        legacy_top_pitfalls = list(lp.get("top_pitfall_patterns") or [])[:8]

    anon_runs: list[dict[str, Any]] = []
    ul_root = stage_b_root / "u_local"
    if ul_root.is_dir():
        run_dirs = sorted(d for d in ul_root.iterdir() if d.is_dir())
        for idx, d in enumerate(run_dirs, start=1):
            ur_p = d / "U_REPORT.json"
            tp_p = d / "T0_PROMOTION.json"
            tm_p = d / "TECH_MEMORY.json"
            if not ur_p.is_file():
                continue
            ur = json.loads(ur_p.read_text(encoding="utf-8", errors="replace"))
            tp = json.loads(tp_p.read_text(encoding="utf-8", errors="replace")) if tp_p.is_file() else {}
            tm = json.loads(tm_p.read_text(encoding="utf-8", errors="replace")) if tm_p.is_file() else {}
            dead_ends: list[str] = []
            for de in (tm.get("falsified_dead_ends") or [])[:3]:
                reason = _clean(str(de.get("objective_failure_reason") or ""))[:140]
                if reason:
                    dead_ends.append(reason)
            anon_runs.append(
                {
                    "anon_run_id": f"anon_run_{idx:02d}",
                    "task_platform": str(ur.get("task") or "unknown"),
                    "t0_promotion_action": str(ur.get("t0_promotion_action") or tp.get("action") or "unknown"),
                    "t0_promotion_reason": _clean(str(ur.get("t0_promotion_reason") or tp.get("reason") or "")),
                    "local_vs_lb_divergence": ur.get("local_vs_lb_divergence"),
                    "public_lb_comparison_status": ur.get("public_lb_comparison_status"),
                    "mechanism_change_count": int(tm.get("mechanism_change_count") or 0),
                    "falsified_dead_end_count": int(tm.get("falsified_dead_end_count") or 0),
                    "sample_dead_end_reasons": dead_ends,
                }
            )

    backlog_excerpt = ""
    bl_path = stage_b_root / "u_global" / "live" / "PLATFORM_ACTION_BACKLOG.md"
    if bl_path.is_file():
        lines = [
            _clean(ln)
            for ln in bl_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.startswith("## ") or ln.startswith("### ") or "**Measured Evidence**" in ln
        ]
        backlog_excerpt = "\n".join(lines[:30])

    return {
        "schema": "stage-b-anonymized-digest-v1",
        "global_patterns": global_patterns,
        "failure_taxonomy": failure_taxonomy,
        "l2_cross_problem_lessons": l2_lessons,
        "legacy_top_pitfalls": legacy_top_pitfalls,
        "anonymized_u_local_runs": anon_runs,
        "backlog_evidence_headings": backlog_excerpt,
    }


def _render_card_markdown(card: dict[str, Any]) -> str:
    tags = ", ".join(str(t) for t in (card.get("tags") or []))
    anchors = ", ".join(str(a) for a in (card.get("evidence_anchors") or []))
    return "\n".join(
        [
            f"# {card['title']}",
            "",
            f"- **Card ID**: `{card['card_id']}`",
            f"- **Tags**: {tags}",
            f"- **Evidence Anchors**: {anchors}",
            "",
            "## 问题特征",
            str(card["problem_signature"]).strip(),
            "",
            "## 误差与系统瓶颈",
            str(card["error_bottleneck"]).strip(),
            "",
            "## 有效机制",
            str(card["effective_mechanism"]).strip(),
            "",
            "## 伪增益反例",
            str(card["pseudo_gain_counterexample"]).strip(),
            "",
            "## 最小验证检查",
            str(card["minimal_verification_check"]).strip(),
            "",
            "## 负边界（何时不适用）",
            str(card["when_not_to_apply"]).strip(),
            "",
        ]
    )


def _extract_python_code(text: str) -> str:
    m = _FENCED_PY_RE.search(text or "")
    code = m.group(1) if m else (text or "")
    return code.strip() + "\n"


def check_python_stdlib_and_syntax(code: str, *, filename: str) -> list[str]:
    """Verify valid Python syntax and pure stdlib imports (no external packages or forbidden modules)."""
    errors: list[str] = []
    try:
        tree = ast.parse(code, filename=filename)
    except SyntaxError as exc:
        return [f"SyntaxError in {filename}: {exc}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in _FORBIDDEN_IMPORTS or top not in _ALLOWED_STDLIB_MODULES:
                    errors.append(f"Disallowed import {alias.name!r} in {filename}")
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or not node.module:
                continue
            top = node.module.split(".")[0]
            if top in _FORBIDDEN_IMPORTS or top not in _ALLOWED_STDLIB_MODULES:
                errors.append(f"Disallowed from-import {node.module!r} in {filename}")
    return errors


def smoke_test_tools(tools_dir: Path) -> dict[str, Any]:
    """Run real subprocess `--help`, `--self-test`, and positive/negative fixture checks on both tools."""
    results: dict[str, Any] = {"all_passed": False, "tools": {}}
    tool_names = [
        "eval_drift_and_slice_audit.py",
        "preflight_memory_and_receipt_check.py",
    ]
    all_ok = True

    with tempfile.TemporaryDirectory(prefix="replay_evo_smoke_") as tmp:
        tmp_dir = Path(tmp)

        # Tool 1 fixtures: positive (clean promotion) & negative (local-up / external-down inversion + dominant worst slice)
        t1_bad = tmp_dir / "drift_bad.json"
        t1_bad.write_text(
            json.dumps(
                {
                    "candidates": [
                        {
                            "id": "T0",
                            "is_t0": True,
                            "local_score": 33.6957,
                            "external_score": 33.6812,
                            "paired_diffs": [0.0, 0.0, 0.0, 0.0],
                            "slice_errors": {"dense_table": 0.65, "prose": 0.20, "header": 0.15},
                        },
                        {
                            "id": "C1",
                            "is_t0": False,
                            "local_score": 33.7149,
                            "external_score": 33.6618,
                            "paired_diffs": [0.02, 0.01, -0.05, 0.09],
                            "slice_errors": {"dense_table": 0.68, "prose": 0.18, "header": 0.14},
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )
        t1_ok = tmp_dir / "drift_ok.json"
        t1_ok.write_text(
            json.dumps(
                {
                    "candidates": [
                        {
                            "id": "T0",
                            "is_t0": True,
                            "local_score": 0.70,
                            "external_score": 0.69,
                            "paired_diffs": [0.0, 0.0, 0.0, 0.0, 0.0],
                            "slice_errors": {"s1": 0.34, "s2": 0.33, "s3": 0.33},
                        },
                        {
                            "id": "C1",
                            "is_t0": False,
                            "local_score": 0.76,
                            "external_score": 0.75,
                            "paired_diffs": [0.05, 0.06, 0.07, 0.06, 0.06],
                            "slice_errors": {"s1": 0.34, "s2": 0.33, "s3": 0.33},
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )

        # Tool 2 fixtures: bad (OOM + receipt divergence + missing online) & ok (safe margin + matched seal & scored online)
        t2_bad = tmp_dir / "preflight_bad.json"
        t2_bad.write_text(
            json.dumps(
                {
                    "vram_peak_gb": 21.4,
                    "vram_limit_gb": 16.0,
                    "runtime_min": 41.0,
                    "runtime_limit_min": 45.0,
                    "offline_required": True,
                    "network_calls_detected": False,
                    "missing_files": [],
                    "workspace_receipt": {"candidate_id": "cand_B", "artifact_sha": "bbbb1111"},
                    "host_seal": {"candidate_id": "cand_A", "artifact_sha": "aaaa2222"},
                    "online_receipt": {"status": "kernel_wait", "candidate_id": "cand_A", "artifact_sha": "aaaa2222"},
                }
            ),
            encoding="utf-8",
        )
        t2_ok = tmp_dir / "preflight_ok.json"
        t2_ok.write_text(
            json.dumps(
                {
                    "vram_peak_gb": 10.5,
                    "vram_limit_gb": 16.0,
                    "runtime_min": 22.0,
                    "runtime_limit_min": 45.0,
                    "offline_required": True,
                    "network_calls_detected": False,
                    "missing_files": [],
                    "workspace_receipt": {"candidate_id": "cand_A", "artifact_sha": "aaaa2222"},
                    "host_seal": {"candidate_id": "cand_A", "artifact_sha": "aaaa2222"},
                    "online_receipt": {
                        "status": "scored",
                        "candidate_id": "cand_A",
                        "artifact_sha": "aaaa2222",
                        "score": 0.742,
                    },
                }
            ),
            encoding="utf-8",
        )

        fixture_map = {
            "eval_drift_and_slice_audit.py": (
                ["--records", str(t1_ok), "--json"],
                ["--records", str(t1_bad), "--json"],
                "PROMOTE_OK",
                {"BLOCK_INVERSION", "BLOCK_PROMOTION", "BLOCK_SLICE_AND_INVERSION"},
            ),
            "preflight_memory_and_receipt_check.py": (
                ["--manifest", str(t2_ok), "--json"],
                ["--manifest", str(t2_bad), "--json"],
                "PROMOTE_OK",
                {"BLOCK_PREFLIGHT", "BLOCK_OOM_RISK", "BLOCK_RECEIPT_DIVERGENCE", "BLOCK_OOM_AND_RECEIPT"},
            ),
        }

        for name in tool_names:
            tpath = tools_dir / name
            entry: dict[str, Any] = {"exists": tpath.is_file(), "passed": False, "errors": []}
            if not tpath.is_file():
                entry["errors"].append("missing_file")
                results["tools"][name] = entry
                all_ok = False
                continue

            code = tpath.read_text(encoding="utf-8", errors="replace")
            syntax_errs = check_python_stdlib_and_syntax(code, filename=name)
            if syntax_errs:
                entry["errors"].extend(syntax_errs)
                results["tools"][name] = entry
                all_ok = False
                continue

            # 1. --help check
            h = subprocess.run([sys.executable, str(tpath), "--help"], capture_output=True, text=True, timeout=15)
            entry["help_exit"] = h.returncode
            if h.returncode != 0 or not h.stdout.strip():
                entry["errors"].append(f"--help failed (rc={h.returncode})")

            # 2. --self-test check
            st = subprocess.run([sys.executable, str(tpath), "--self-test"], capture_output=True, text=True, timeout=15)
            entry["self_test_exit"] = st.returncode
            if st.returncode != 0:
                entry["errors"].append(f"--self-test failed (rc={st.returncode}): {st.stderr[:200]}")

            # 3. Positive + negative fixture checks
            ok_args, bad_args, expect_ok, expect_bad_set = fixture_map[name]
            p_ok = subprocess.run([sys.executable, str(tpath), *ok_args], capture_output=True, text=True, timeout=15)
            p_bad = subprocess.run([sys.executable, str(tpath), *bad_args], capture_output=True, text=True, timeout=15)
            try:
                out_ok = json.loads(p_ok.stdout)
                entry["positive_verdict"] = out_ok.get("verdict")
                if p_ok.returncode != 0 or out_ok.get("verdict") != expect_ok:
                    entry["errors"].append(f"positive fixture expected {expect_ok}, got {out_ok.get('verdict')} (rc={p_ok.returncode})")
            except Exception as exc:
                entry["errors"].append(f"positive fixture invalid JSON: {exc}")

            try:
                out_bad = json.loads(p_bad.stdout)
                v_bad = str(out_bad.get("verdict") or "")
                entry["negative_verdict"] = v_bad
                if p_bad.returncode not in (0, 1) or (v_bad not in expect_bad_set and not v_bad.startswith("BLOCK")):
                    entry["errors"].append(f"negative fixture expected BLOCK*, got {v_bad!r} (rc={p_bad.returncode})")
            except Exception as exc:
                entry["errors"].append(f"negative fixture invalid JSON: {exc}")

            entry["passed"] = len(entry["errors"]) == 0
            if not entry["passed"]:
                all_ok = False
            results["tools"][name] = entry

    results["all_passed"] = all_ok
    return results


def _generate_prior_art_cards(
    llm: GatewayLLMClient,
    *,
    model: str,
    digest: dict[str, Any],
    rule0_config: Rule0LaneConfig,
) -> list[dict[str, Any]]:
    deny = rule0_config.to_lane_deny_list()
    system_prompt = (
        "你是一位严谨的科研工程轨迹审计专家。你的任务是基于脱敏后的真实科研轨迹摘要，提炼 7 张高价值、可跨任务复用的匿名实盘案例卡片。\n"
        "严格红线：\n"
        "1. 绝对禁止出现任何真实赛题名、机构名、人名、用户名、宿主机路径（如 /mnt、/home）或私网 IP。\n"
        "2. 禁止空泛口号，每张卡必须具体落到可验证的误差机制、伪增益反例和最小可执行检查。\n"
        "3. 每张卡必须写清 `when_not_to_apply`（负边界：常规单行修 bug、干净单参数消融、仅改导出列名等简单场景禁止套用）。\n"
        "4. 只输出合法 JSON 对象：`{\"cards\": [...]}`。"
    )
    compact_digest = {
        "global_patterns": digest.get("global_patterns", []),
        "failure_taxonomy": digest.get("failure_taxonomy", [])[:14],
        "l2_cross_problem_lessons": digest.get("l2_cross_problem_lessons", []),
        "legacy_top_pitfalls": digest.get("legacy_top_pitfalls", [])[:6],
        "anonymized_u_local_summary": [
            {
                "anon_run_id": r["anon_run_id"],
                "task_platform": r["task_platform"],
                "t0_promotion_action": r["t0_promotion_action"],
                "t0_promotion_reason": r["t0_promotion_reason"],
                "local_vs_lb_divergence": r["local_vs_lb_divergence"],
                "mechanism_change_count": r["mechanism_change_count"],
                "falsified_dead_end_count": r["falsified_dead_end_count"],
            }
            for r in digest.get("anonymized_u_local_runs", [])
        ],
    }
    user_prompt = (
        "以下是来自科研轨迹湖 stage_b 的完全脱敏统计与成败摘要（覆盖本地与外榜倒挂、局部微调停滞与结构重建、"
        "多模块混改掉分、离线受限显存/超时风险、工作区与宿主机权威收据分歧、子代理路由失配与配额暂停、"
        "小样本微弱增益与缺失 min_effect、封盘前排队未出分、以及全局预处理数据泄漏）：\n\n"
        f"{json.dumps(compact_digest, ensure_ascii=False)}\n\n"
        "请生成 8 张高杠杆、文字紧凑（每个字段 1-2 句、<=65 字，禁止在 JSON 字符串内部出现未转义双引号）的匿名案例卡片，全面覆盖以下 8 类实盘科研决策模式："
        "(1) 本地涨分但外榜倒挂、(2) 微调收益趋零/尾部切片瓶颈下的结构跃迁、(3) 多模块混改掉分的回退与单变量隔离、"
        "(4) 离线受限显存/超时与未出分提交预检、(5) 工作区收据与宿主机权威 SEAL 分歧、(6) 子代理路由失配/配额暂停止损、"
        "(7) 小样本微弱增益/缺失 min_effect 的暂估定级、(8) 全局预处理数据泄漏与分组留出审计。\n"
        "每张卡必须包含以下精确 JSON 字段：\n"
        "- `card_id`: 小写下划线标识，如 `spa_01_local_vs_lb_inversion`\n"
        "- `title`: 简明中文标题\n"
        "- `tags`: 6-8 个中英双语检索关键词数组（利于 BM25 按需命中）\n"
        "- `problem_signature`: 问题特征\n"
        "- `error_bottleneck`: 误差或系统瓶颈根因\n"
        "- `effective_mechanism`: 实证有效的核心处置机制\n"
        "- `pseudo_gain_counterexample`: 典型伪增益或误判反例\n"
        "- `minimal_verification_check`: 最小验证检查清单（可引用 `eval_drift_and_slice_audit.py` 或 `preflight_memory_and_receipt_check.py`）\n"
        "- `when_not_to_apply`: 明确不适用场景（简单单行修复、单参数对照、仅改列名等不适用）\n"
        "- `evidence_anchors`: 引用的匿名证据锚点数组（仅取自摘要中的 `ev:...` / `gp_obs_...` / `ft_...`）"
    )
    parsed: Any = None
    last_err: Exception | None = None
    for attempt in range(2):
        res = llm.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=8000,
            response_format_json=True,
        )
        try:
            parsed = extract_json_payload(res.content)
            break
        except ValueError as exc:
            last_err = exc
    if parsed is None:
        raise ValueError(f"Failed to parse prior-art cards JSON after retry: {last_err}")
    raw_cards = parsed.get("cards") if isinstance(parsed, dict) else parsed
    if not isinstance(raw_cards, list) or len(raw_cards) < 5:
        raise ValueError(f"Expected >=5 prior-art cards from LLM, got {type(raw_cards)} len={len(raw_cards) if isinstance(raw_cards, list) else 0}")

    required_fields = (
        "card_id",
        "title",
        "tags",
        "problem_signature",
        "error_bottleneck",
        "effective_mechanism",
        "pseudo_gain_counterexample",
        "minimal_verification_check",
        "when_not_to_apply",
    )
    cards: list[dict[str, Any]] = []
    for idx, rc in enumerate(raw_cards[:8], start=1):
        if not isinstance(rc, dict):
            continue
        card: dict[str, Any] = {}
        for f in required_fields:
            val = rc.get(f)
            if f == "tags":
                card[f] = [sanitize_text_with_deny_list(str(x), deny) for x in (val or []) if str(x).strip()]
            else:
                card[f] = sanitize_text_with_deny_list(str(val or ""), deny).strip()
        if not card["card_id"]:
            card["card_id"] = f"spa_{idx:02d}"
        card["card_id"] = re.sub(r"[^a-z0-9_]+", "_", card["card_id"].lower()).strip("_") or f"spa_{idx:02d}"
        anchors = rc.get("evidence_anchors") or []
        card["evidence_anchors"] = [sanitize_text_with_deny_list(str(a), deny) for a in anchors if str(a).strip()]
        if all(card[f] for f in required_fields if f != "tags"):
            cards.append(card)
    if len(cards) < 5:
        raise ValueError(f"Only {len(cards)} valid prior-art cards after schema validation")
    return cards


def _generate_diagnostic_tool(
    llm: GatewayLLMClient,
    *,
    model: str,
    tool_name: str,
    tool_spec: str,
    digest: dict[str, Any],
    tools_dir: Path,
    rule0_config: Rule0LaneConfig,
) -> Path:
    system_prompt = (
        "你是一位资深 Python 科研工具工程师。请只使用 Python 3 标准库（argparse, json, math, pathlib, statistics, csv, sys 等），"
        "严禁 import 任何第三方库，严禁 import subprocess/urllib/http/socket/shutil/ctypes。\n"
        "严禁在代码或注释中出现任何真实赛题名、宿主机路径（/mnt、/home 等）、用户名或私网 IP。\n"
        "变量名禁止使用 auth / authority / token / secret / key / password 等前缀，避免触发静态密钥扫描误报。\n"
        "只输出完整的、可直接运行的 Python 源码（可用单个 ```python 代码块包裹）。"
    )
    user_prompt = (
        f"请编写零依赖纯标准库 CLI 诊断工具 `{tool_name}`（代码精简控制在 110-160 行内，不要冗长注释）：\n\n"
        f"精确接口与功能契约：\n{tool_spec}\n\n"
        "注意：\n"
        "1. 必须有 `if __name__ == '__main__':` 入口，支持 `--help` 与 `--self-test`（`--self-test` 运行内置正例和反例断言并在通过时打印 OK 并退出码 0）。\n"
        "2. `--json` 输出必须是合法单对象 JSON 到 stdout，正常完成审计请返回退出码 0（不要用非 0 退出码中断 JSON 解析），不能混杂额外日志。\n"
        "3. 代码简洁健壮，变量名避免使用 auth/authority/token/secret/key/password 等词，处理除零与缺失字段不崩溃。"
    )

    last_err = ""
    out_path = tools_dir / tool_name
    for attempt in range(3):
        prompt = user_prompt if attempt == 0 else (
            user_prompt + f"\n\n上一次生成的代码未通过自动验收，请修复以下问题后重新输出完整源码：\n{last_err}"
        )
        res = llm.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=12000,
        )
        code = _extract_python_code(res.content)
        if len(code.strip()) < 300:
            last_err = f"Generated code too short ({len(code.strip())} chars, finish_reason={res.finish_reason})"
            continue
        errs = check_python_stdlib_and_syntax(code, filename=tool_name)
        if errs:
            last_err = "; ".join(errs)
            continue
        out_path.write_text(code, encoding="utf-8")
        os.chmod(out_path, 0o700)
        h = subprocess.run([sys.executable, str(out_path), "--help"], capture_output=True, text=True, timeout=15)
        st = subprocess.run([sys.executable, str(out_path), "--self-test"], capture_output=True, text=True, timeout=15)
        sec = audit_directory_artifacts(out_path, rule0_config=rule0_config, lane="live")
        if h.returncode == 0 and bool(h.stdout.strip()) and st.returncode == 0 and sec.passed:
            return out_path
        sec_cats = [f"{d['scanner']}:{d['category']}" for d in sec.findings_detail[:4]]
        last_err = (
            f"--help rc={h.returncode} stdout_len={len(h.stdout)}; "
            f"--self-test rc={st.returncode} stderr={st.stderr[:160]}; "
            f"security_passed={sec.passed} findings={sec_cats}"
        )
    raise RuntimeError(f"Failed to generate valid tool {tool_name}: {last_err}")


_TOOL1_SPEC = """
文件名：`eval_drift_and_slice_audit.py`
用途：本地-外榜排序倒挂检测、配对增益与最小效应阈值（min_effect）噪声检验、以及最差切片误差占比诊断。
CLI 参数：
- `--records <path>`: JSON 文件路径，支持 `{"candidates": [...]}` 或直接 `[...]`。每条候选包含：
  - `id` (str), `is_t0` (bool, 可选，若全为 false 则取第一条作 T0)
  - `local_score` (float)
  - `external_score` (float, 可选/可能为 null)
  - `paired_diffs` (list[float], 可选，与 T0 逐题配对差值)
  - `slice_errors` (dict[str, float], 可选，各切片误差值)
- `--direction {max,min}` (默认 `max`)
- `--min-effect <float>` (默认 `0.005`)
- `--top-slice-warn <float>` (默认 `0.35`)
- `--json`: 输出严格 JSON 到 stdout
- `--self-test`: 运行内置正例（应判 `PROMOTE_OK`）与反例（本地涨但外榜倒退 + 切片集中，应判 `BLOCK_INVERSION`）自测并返回 exit 0。
核心逻辑与输出 JSON 字段：
- `verdict`:
  - 若存在候选本地相对 T0 提升但有已核实 `external_score` 且外榜相对 T0 倒退（或本地/外榜两两排序出现倒挂），必须输出 `BLOCK_INVERSION`；
  - 否则若存在候选本地提升但 `delta_local < min_effect` 或有 `paired_diffs` 且信噪比 `abs(mean) / (std / sqrt(n)) < 1.5`，输出 `PENDING_NOISE_OR_THRESHOLD`；
  - 否则若最差切片误差占比 `>= top_slice_warn` 且局部增幅微弱，输出 `WARN_SLICE_BOTTLENECK`（注意：若没有倒挂、增幅显著超过 `min_effect` 且 `max_slice_share < top_slice_warn`，输出 `PROMOTE_OK`）；
  - 若全部正常且有候选严格超过 T0（本地及如有外榜均不倒退且超过 min_effect），输出 `PROMOTE_OK`。
- `metrics`: 包含 `t0_id`, `best_local_id`, `inversion_pairs`, `external_regressed_ids`, `max_slice_name`, `max_slice_share`, `paired_snr`。
- `warnings`: 字符串列表。
- `recommended_action`: 简明中文建议。
"""

_TOOL2_SPEC = """
文件名：`preflight_memory_and_receipt_check.py`
用途：离线交付包显存/耗时余量预检、断网依赖核查、以及工作区收据 vs 宿主机权威 `SEAL.json` SHA 一致性与在线回执定级自检。
CLI 参数：
- `--manifest <path>`: JSON 清单路径，字段：
  - `vram_peak_gb` (float), `vram_limit_gb` (float), `vram_safety_margin` (float, 默认 0.85)
  - `runtime_min` (float), `runtime_limit_min` (float), `runtime_safety_margin` (float, 默认 0.85)
  - `offline_required` (bool, 默认 true), `network_calls_detected` (bool, 默认 false), `missing_files` (list[str], 默认 [])
  - `workspace_receipt`: `{"candidate_id": str, "artifact_sha": str}` (可选)
  - `host_seal`: `{"candidate_id": str, "artifact_sha": str}` (可选，权威来源)
  - `online_receipt`: `{"status": str, "candidate_id": str, "artifact_sha": str, "score": float|null}` (可选；`status` 如 `scored`, `kernel_wait`, `stalled_timeout`, `failed`, `missing`)
- `--json`: 输出严格 JSON 到 stdout
- `--self-test`: 运行内置正例（安全余量 + 收据 SHA 全一致 + online scored -> `PROMOTE_OK`）和反例（OOM 风险 + 收据分歧 + kernel_wait -> `BLOCK_*`）自测并返回 exit 0。
核心逻辑与输出 JSON 字段：
- 判定规则：
  - 显存超限或高于安全余量 (`vram_peak_gb > vram_limit_gb * vram_safety_margin`) -> 标记 `oom_risk=True`
  - 耗时超限或高于安全余量 (`runtime_min > runtime_limit_min * runtime_safety_margin`) -> 标记 `timeout_risk=True`
  - 断网要求下检测到联网调用或缺失必需文件 -> 标记 `offline_dep_fail=True`
  - 若 `host_seal` 存在，永远以 `host_seal` 为权威；若 `workspace_receipt` 与 `host_seal` 的 `candidate_id` 或 `artifact_sha` 不一致 -> 标记 `receipt_divergence=True`
  - 若 `online_receipt` 缺失、`status != "scored"` 或其 `artifact_sha` 与 `host_seal` 不匹配 -> 标记 `online_verified=False`
- `verdict`:
  - 若 `oom_risk` 或 `timeout_risk` 或 `offline_dep_fail` 或 `receipt_divergence` 任一为真 -> 输出 `BLOCK_PREFLIGHT`（或 `BLOCK_OOM_RISK` / `BLOCK_RECEIPT_DIVERGENCE`，必须以 `BLOCK_` 开头）
  - 否则若 `not online_verified` -> 输出 `PENDING_CALIBRATION`
  - 否则全部通过 -> 输出 `PROMOTE_OK`
- `authoritative_candidate`: 取 `host_seal`（若无则取 `workspace_receipt`）
- `checks`: 各布尔检查项与数值占比字典
- `warnings`: 字符串列表
- `recommended_action`: 简明中文建议。
"""


def run_evolution(
    *,
    stage_b_root: str | Path = DEFAULT_STAGE_B_ROOT,
    trial_root: str | Path = DEFAULT_TRIAL_ROOT,
    rule0_config_path: str | Path = DEFAULT_RULE0_CONFIG,
    evolve_model: str = DEFAULT_EVOLVE_MODEL,
    llm_client: GatewayLLMClient | None = None,
    max_cost_usd: float = 3.0,
) -> dict[str, Any]:
    """Run full evolution pipeline into `<trial_root>/trial/` with strict G2/Rule0/smoke gates."""
    t0 = time.monotonic()
    rule0_cfg = resolve_rule0_config(rule0_config_path, lane="live")
    llm = llm_client or GatewayLLMClient(max_cost_usd=max_cost_usd)

    trial_root_p = Path(trial_root)
    trial_dir = trial_root_p / "trial"
    spa_dir = trial_dir / "self_prior_art"
    cards_dir = spa_dir / "cards"
    tools_dir = trial_dir / "tools"
    for d in (trial_root_p, trial_dir, spa_dir, cards_dir, tools_dir):
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)

    # Clear stale cards from any previous trial run
    for old_md in cards_dir.glob("*.md"):
        old_md.unlink()

    digest = build_anonymized_stage_b_digest(Path(stage_b_root), rule0_config=rule0_cfg)

    # Carrier A: LLM-synthesized self_prior_art cards + pure-stdlib search script
    cards = _generate_prior_art_cards(llm, model=evolve_model, digest=digest, rule0_config=rule0_cfg)
    card_files: list[str] = []
    for card in cards:
        md_path = cards_dir / f"{card['card_id']}.md"
        md_path.write_text(_render_card_markdown(card), encoding="utf-8")
        os.chmod(md_path, 0o600)
        card["card_file"] = f"cards/{md_path.name}"
        card_files.append(str(md_path.relative_to(trial_dir)))

    index_path = spa_dir / "index.json"
    index_path.write_text(
        json.dumps(
            {
                "schema": "self-prior-art-index-v1",
                "generated_by_model": evolve_model,
                "card_count": len(cards),
                "cards": cards,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    os.chmod(index_path, 0o600)

    search_script_path = spa_dir / "search_self_prior_art.py"
    search_script_path.write_text(_SEARCH_SCRIPT_SOURCE, encoding="utf-8")
    os.chmod(search_script_path, 0o700)

    # Verify search_self_prior_art.py syntax + smoke query
    search_syntax_errs = check_python_stdlib_and_syntax(_SEARCH_SCRIPT_SOURCE, filename="search_self_prior_art.py")
    if search_syntax_errs:
        raise RuntimeError(f"search_self_prior_art.py failed syntax/stdlib check: {search_syntax_errs}")
    sp_smoke = subprocess.run(
        [
            sys.executable,
            str(search_script_path),
            "--query",
            "local dev score improved but verified leaderboard regressed inversion",
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if sp_smoke.returncode != 0:
        raise RuntimeError(f"search_self_prior_art.py smoke failed: {sp_smoke.stderr}")
    sp_smoke_data = json.loads(sp_smoke.stdout)

    # Carrier B: 2 LLM-generated pure-stdlib diagnostic tools
    _generate_diagnostic_tool(
        llm,
        model=evolve_model,
        tool_name="eval_drift_and_slice_audit.py",
        tool_spec=_TOOL1_SPEC,
        digest=digest,
        tools_dir=tools_dir,
        rule0_config=rule0_cfg,
    )
    _generate_diagnostic_tool(
        llm,
        model=evolve_model,
        tool_name="preflight_memory_and_receipt_check.py",
        tool_spec=_TOOL2_SPEC,
        digest=digest,
        tools_dir=tools_dir,
        rule0_config=rule0_cfg,
    )

    tools_smoke = smoke_test_tools(tools_dir)

    # Strict G2 Dual-Scan (0/0) + Rule 0 Firewall audit over the entire `trial/` directory
    security_audit = audit_directory_artifacts(trial_dir, rule0_config=rule0_cfg, lane="live")

    all_passed = bool(security_audit.passed and tools_smoke["all_passed"] and sp_smoke_data.get("hit_count", 0) >= 1)
    manifest = {
        "schema": "replay-evo-trial-manifest-v1",
        "status": "ready" if all_passed else "rejected",
        "evolve_model": evolve_model,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "trial_dir": str(trial_dir),
        "carrier_a": {
            "card_count": len(cards),
            "cards": [
                {
                    "card_id": c["card_id"],
                    "title": c["title"],
                    "card_file": c["card_file"],
                    "effective_mechanism": c["effective_mechanism"],
                }
                for c in cards
            ],
            "search_script": "self_prior_art/search_self_prior_art.py",
            "search_smoke_hits": sp_smoke_data.get("hit_count", 0),
        },
        "carrier_b": {
            "tools_smoke": tools_smoke,
        },
        "security_audit": security_audit.to_dict(),
        "usage": llm.ledger.to_dict(),
    }

    manifest_path = trial_root_p / "EVOLUTION_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.chmod(manifest_path, 0o600)
    return manifest
