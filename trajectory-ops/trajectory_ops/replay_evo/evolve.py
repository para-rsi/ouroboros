"""Evolution generator: mine anonymized `stage_b/` trajectories -> emit hard artifacts into `trial/`.

Generates two concrete evolution carriers inside `<trial_root>/trial/`:
  - Carrier A (`trial/self_prior_art/`): LLM-synthesized anonymized research case cards (Markdown +
    JSON index) + pure-stdlib bilingual BM25 on-demand search script (`search_self_prior_art.py`).
  - Carrier B (`trial/tools/`): 2 LLM-generated pure-stdlib executable diagnostic CLI tools
    (`eval_drift_and_slice_audit.py` and `preflight_memory_and_receipt_check.py`).

Security invariants:
  - Strict `lane == "live"` filtering when mining `stage_b/` (excludes `research_dev` / unlabeled).
  - Pre-outbound G2 dual-scan (0/0) + structured Rule 0 Firewall audit before every gateway call.
  - Audit-first, isolated-execute-second: model-generated scripts pass strict AST/stdlib allowlist,
    G2 dual-scan, and Rule 0 BEFORE isolated execution (`python -I`, minimal env, temp cwd, timeout,
    output cap); failed candidates never linger in `trial/`.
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

from ..redactor import LaneDenyList
from ..rule0 import Rule0LaneConfig
from . import (
    DEFAULT_EVOLVE_MODEL,
    DEFAULT_RULE0_CONFIG,
    DEFAULT_STAGE_B_ROOT,
    DEFAULT_TRIAL_ROOT,
)
from .llm_client import GatewayLLMClient, extract_json_payload
from .security import (
    SymlinkRejectedError,
    assert_outbound_clean,
    audit_directory_artifacts,
    resolve_rule0_config,
    sanitize_text_with_deny_list,
    sha256_directory_manifest,
    validate_output_trial_root,
)

# Strict stdlib allowlist for LLM-generated pure diagnostic CLI tools (zero OS/shell/network/exec).
_ALLOWED_STDLIB_MODULES: frozenset[str] = frozenset(
    {
        "__future__",
        "argparse",
        "collections",
        "csv",
        "dataclasses",
        "datetime",
        "decimal",
        "enum",
        "functools",
        "hashlib",
        "io",
        "itertools",
        "json",
        "math",
        "operator",
        "pathlib",
        "re",
        "statistics",
        "string",
        "sys",
        "typing",
    }
)
_FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "breakpoint",
        "input",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "memoryview",
    }
)
_FORBIDDEN_ATTR_NAMES: frozenset[str] = frozenset(
    {
        "__subclasses__",
        "__builtins__",
        "__globals__",
        "__import__",
        "__loader__",
        "__spec__",
        "__code__",
        "__class__",
        "__bases__",
        "__mro__",
        "__dict__",
        "write_text",
        "write_bytes",
        "unlink",
        "rmdir",
        "mkdir",
        "makedirs",
        "rename",
        "symlink_to",
        "hardlink_to",
        "chmod",
        "lchmod",
        "chown",
        "touch",
        "system",
        "popen",
        "fork",
        "kill",
        "remove",
        "putenv",
        "unsetenv",
    }
)
_READ_ONLY_OPEN_MODES: frozenset[str] = frozenset({"r", "rt", "rb"})
_ISOLATED_SUBPROCESS_ENV: dict[str, str] = {
    "PATH": "/usr/bin:/bin",
    "PYTHONNOUSERSITE": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONIOENCODING": "utf-8",
    "LANG": "C.UTF-8",
}
_MAX_SUBPROCESS_OUTPUT_BYTES = 262_144
_PLACEHOLDER_STRINGS: frozenset[str] = frozenset({"", "-", "n/a", "na", "none", "null", "tbd", "无"})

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


def _atomic_write_text(path: Path, content: str, *, mode: int) -> None:
    if path.is_symlink():
        raise SymlinkRejectedError(f"Refusing to write through symlink: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def sanitize_subprocess_output(
    text: str,
    *,
    rule0_config: Rule0LaneConfig | None = None,
    max_chars: int = 200,
) -> str:
    """Redact secrets/paths/IPs/deny-list terms and truncate subprocess stderr/stdout safely."""
    deny = rule0_config.to_lane_deny_list() if rule0_config is not None else LaneDenyList()
    clean = sanitize_text_with_deny_list(text or "", deny, lane=rule0_config.lane if rule0_config else "live")
    clean = re.sub(r"[\r\n\t]+", " ", clean).strip()
    if len(clean) > max_chars:
        return clean[:max_chars] + "...[truncated]"
    return clean


def _run_isolated_python(
    script_path: Path,
    args: list[str],
    *,
    cwd: Path,
    timeout_s: float = 15.0,
    max_output_bytes: int = _MAX_SUBPROCESS_OUTPUT_BYTES,
) -> tuple[int, str, str, str | None]:
    """Run a Python script in isolated mode (`-I`, minimal env, temp cwd, strict timeout & output cap)."""
    if script_path.is_symlink():
        raise SymlinkRejectedError(f"Refusing to execute symlinked script: {script_path}")
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(script_path), *args],
            cwd=str(cwd),
            env=dict(_ISOLATED_SUBPROCESS_ENV),
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return (-1, "", "", f"timeout after {timeout_s}s")
    raw_out = proc.stdout or b""
    raw_err = proc.stderr or b""
    if len(raw_out) > max_output_bytes or len(raw_err) > max_output_bytes:
        return (
            -2,
            raw_out[:4096].decode("utf-8", errors="replace"),
            raw_err[:4096].decode("utf-8", errors="replace"),
            f"output exceeded {max_output_bytes} bytes limit",
        )
    return (
        proc.returncode,
        raw_out.decode("utf-8", errors="replace"),
        raw_err.decode("utf-8", errors="replace"),
        None,
    )


def build_anonymized_stage_b_digest(
    stage_b_root: Path,
    *,
    rule0_config: Rule0LaneConfig,
) -> dict[str, Any]:
    """Read `stage_b/` read-only (strictly `lane == 'live'`) and emit a fully anonymized digest."""
    deny = rule0_config.to_lane_deny_list()
    stage_b_root = Path(stage_b_root)

    def _clean(val: str) -> str:
        return sanitize_text_with_deny_list(val, deny, lane="live")

    def _is_live_row(row: dict[str, Any]) -> bool:
        row_lane = row.get("lane")
        return row_lane is None or row_lane == "live"

    global_patterns: list[dict[str, Any]] = []
    gp_path = stage_b_root / "u_global" / "live" / "GLOBAL_PATTERNS.jsonl"
    if gp_path.is_file() and not gp_path.is_symlink():
        for ln in gp_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.strip():
                row = json.loads(ln)
                if not isinstance(row, dict) or not _is_live_row(row):
                    continue
                global_patterns.append(
                    {
                        "pattern_id": _clean(str(row.get("pattern_id") or "")),
                        "mechanism_tag": _clean(str(row.get("mechanism_tag") or "")),
                        "effect_sign": _clean(str(row.get("effect_sign") or "")),
                        "condition_keys": [_clean(str(k)) for k in (row.get("condition_keys") or [])],
                        "limits_code": _clean(str(row.get("limits_code") or "")),
                        "evidence_refs": [_clean(str(r)) for r in (row.get("evidence_refs") or [])[:3]],
                    }
                )

    failure_taxonomy: list[dict[str, Any]] = []
    ft_path = stage_b_root / "u_global" / "live" / "FAILURE_TAXONOMY.jsonl"
    if ft_path.is_file() and not ft_path.is_symlink():
        for ln in ft_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.strip():
                row = json.loads(ln)
                if not isinstance(row, dict) or not _is_live_row(row):
                    continue
                failure_taxonomy.append(
                    {
                        "entry_id": _clean(str(row.get("entry_id") or "")),
                        "failure_category": _clean(str(row.get("failure_category") or "")),
                        "severity_tier": _clean(str(row.get("severity_tier") or "")),
                        "occurrence_count": row.get("occurrence_count"),
                        "affected_run_count": row.get("affected_run_count"),
                        "source_generation": _clean(str(row.get("source_generation") or "")),
                        "evidence_refs": [_clean(str(r)) for r in (row.get("representative_evidence_refs") or [])[:2]],
                    }
                )

    l2_lessons: list[dict[str, Any]] = []
    l2_path = stage_b_root / "l2" / "live" / "observation_lessons_cross_problem.jsonl"
    if l2_path.is_file() and not l2_path.is_symlink():
        seen_tags: set[tuple[str, str]] = set()
        for ln in l2_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.strip():
                row = json.loads(ln)
                if not isinstance(row, dict) or not _is_live_row(row):
                    continue
                key = (str(row.get("mechanism_tag")), str(row.get("effect_sign")))
                if key in seen_tags:
                    continue
                seen_tags.add(key)
                l2_lessons.append(
                    {
                        "mechanism_tag": _clean(str(row.get("mechanism_tag") or "")),
                        "effect_sign": _clean(str(row.get("effect_sign") or "")),
                        "condition_keys": [_clean(str(k)) for k in (row.get("condition_keys") or [])],
                        "ev_ref": _clean(str(row.get("ev_ref") or "")),
                    }
                )

    legacy_top_pitfalls: list[dict[str, Any]] = []
    lp_path = stage_b_root / "legacy_pool" / "LEGACY_POOL_SUMMARY.json"
    if lp_path.is_file() and not lp_path.is_symlink():
        lp = json.loads(lp_path.read_text(encoding="utf-8", errors="replace"))
        for item in list(lp.get("top_pitfall_patterns") or [])[:8]:
            if isinstance(item, dict):
                legacy_top_pitfalls.append(
                    {
                        "pitfall_pattern": _clean(str(item.get("pitfall_pattern") or "")),
                        "count": item.get("count"),
                    }
                )

    # Strictly filter u_local to `lane == "live"` only (exclude `research_dev` or missing lane).
    anon_runs: list[dict[str, Any]] = []
    excluded_non_live_runs = 0
    ul_root = stage_b_root / "u_local"
    if ul_root.is_dir() and not ul_root.is_symlink():
        run_dirs = sorted(d for d in ul_root.iterdir() if d.is_dir() and not d.is_symlink())
        live_idx = 0
        for d in run_dirs:
            ur_p = d / "U_REPORT.json"
            tp_p = d / "T0_PROMOTION.json"
            tm_p = d / "TECH_MEMORY.json"
            if not ur_p.is_file() or ur_p.is_symlink():
                continue
            ur = json.loads(ur_p.read_text(encoding="utf-8", errors="replace"))
            if not isinstance(ur, dict) or ur.get("lane") != "live":
                excluded_non_live_runs += 1
                continue
            tp = (
                json.loads(tp_p.read_text(encoding="utf-8", errors="replace"))
                if tp_p.is_file() and not tp_p.is_symlink()
                else {}
            )
            tm = (
                json.loads(tm_p.read_text(encoding="utf-8", errors="replace"))
                if tm_p.is_file() and not tm_p.is_symlink()
                else {}
            )
            if (isinstance(tp, dict) and tp.get("lane") not in (None, "live")) or (
                isinstance(tm, dict) and tm.get("lane") not in (None, "live")
            ):
                excluded_non_live_runs += 1
                continue
            live_idx += 1
            dead_ends: list[str] = []
            for de in (tm.get("falsified_dead_ends") or [])[:3]:
                reason = _clean(str(de.get("objective_failure_reason") or ""))[:140]
                if reason:
                    dead_ends.append(reason)
            anon_runs.append(
                {
                    "anon_run_id": f"anon_run_{live_idx:02d}",
                    "lane": "live",
                    "task_platform": _clean(str(ur.get("task") or "unknown")),
                    "t0_promotion_action": _clean(str(ur.get("t0_promotion_action") or tp.get("action") or "unknown")),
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
    if bl_path.is_file() and not bl_path.is_symlink():
        lines = [
            _clean(ln)
            for ln in bl_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.startswith("## ") or ln.startswith("### ") or "**Measured Evidence**" in ln
        ]
        backlog_excerpt = "\n".join(lines[:30])

    return {
        "schema": "stage-b-anonymized-digest-v1",
        "lane": "live",
        "excluded_non_live_u_local_runs": excluded_non_live_runs,
        "global_patterns": global_patterns,
        "failure_taxonomy": failure_taxonomy,
        "l2_cross_problem_lessons": l2_lessons,
        "legacy_top_pitfalls": legacy_top_pitfalls,
        "anonymized_u_local_runs": anon_runs,
        "backlog_evidence_headings": backlog_excerpt,
    }


def _collect_valid_digest_anchors(digest: dict[str, Any]) -> set[str]:
    anchors: set[str] = set()
    for gp in digest.get("global_patterns") or []:
        if gp.get("pattern_id"):
            anchors.add(str(gp["pattern_id"]).strip())
        for ref in gp.get("evidence_refs") or []:
            if str(ref).strip():
                anchors.add(str(ref).strip())
    for ft in digest.get("failure_taxonomy") or []:
        if ft.get("entry_id"):
            anchors.add(str(ft["entry_id"]).strip())
        for ref in ft.get("evidence_refs") or []:
            if str(ref).strip():
                anchors.add(str(ref).strip())
    for l2 in digest.get("l2_cross_problem_lessons") or []:
        if l2.get("ev_ref"):
            anchors.add(str(l2["ev_ref"]).strip())
    for lp in digest.get("legacy_top_pitfalls") or []:
        if lp.get("pitfall_pattern"):
            anchors.add(str(lp["pitfall_pattern"]).strip())
    for r in digest.get("anonymized_u_local_runs") or []:
        if r.get("anon_run_id"):
            anchors.add(str(r["anon_run_id"]).strip())
    anchors.discard("")
    return anchors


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


def _check_open_call_readonly(node: ast.Call, *, filename: str) -> str | None:
    mode_arg: ast.expr | None = None
    if len(node.args) >= 2:
        mode_arg = node.args[1]
    for kw in node.keywords:
        if kw.arg == "mode":
            mode_arg = kw.value
    if mode_arg is None:
        return None
    if isinstance(mode_arg, ast.Constant) and isinstance(mode_arg.value, str):
        if mode_arg.value in _READ_ONLY_OPEN_MODES:
            return None
        return f"Disallowed non-readonly open mode {mode_arg.value!r} in {filename}"
    return f"Disallowed dynamic open mode expression in {filename}"


def check_python_stdlib_and_syntax(code: str, *, filename: str) -> list[str]:
    """Static AST security audit: syntax, strict stdlib allowlist, no dynamic exec/write/network/shell."""
    errors: list[str] = []
    try:
        tree = ast.parse(code, filename=filename)
    except SyntaxError as exc:
        return [f"SyntaxError in {filename}: {exc}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in _ALLOWED_STDLIB_MODULES:
                    errors.append(f"Disallowed import {alias.name!r} in {filename}")
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                errors.append(f"Disallowed relative import (level={node.level}) in {filename}")
                continue
            if not node.module:
                errors.append(f"Disallowed empty from-import in {filename}")
                continue
            top = node.module.split(".")[0]
            if top not in _ALLOWED_STDLIB_MODULES:
                errors.append(f"Disallowed from-import {node.module!r} in {filename}")
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_ATTR_NAMES:
                errors.append(f"Disallowed attribute access {node.attr!r} in {filename}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in _FORBIDDEN_CALL_NAMES:
                    errors.append(f"Disallowed call {node.func.id!r} in {filename}")
                elif node.func.id == "open":
                    err = _check_open_call_readonly(node, filename=filename)
                    if err:
                        errors.append(err)
            elif isinstance(node.func, ast.Attribute):
                is_re_compile = (
                    node.func.attr == "compile"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "re"
                )
                if node.func.attr in _FORBIDDEN_CALL_NAMES and not is_re_compile:
                    errors.append(f"Disallowed method call {node.func.attr!r} in {filename}")
                elif node.func.attr == "open":
                    err = _check_open_call_readonly(node, filename=filename)
                    if err:
                        errors.append(err)
                elif (
                    node.func.attr == "replace"
                    and isinstance(node.func.value, ast.Call)
                    and isinstance(node.func.value.func, ast.Name)
                    and node.func.value.func.id == "Path"
                ):
                    errors.append(f"Disallowed Path.replace call in {filename}")
    return errors


def _write_smoke_fixtures(tmp_dir: Path) -> dict[str, Path]:
    # Tool 1 fixtures:
    # - t1_ok: clean promotion (local + external both up > min_effect, balanced slices)
    # - t1_bad: local-up / external-down inversion + dominant worst slice
    # - t1_noise: tiny local gain < min_effect (0.001 < 0.005), no external regression -> PENDING_NOISE_OR_THRESHOLD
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
    t1_noise = tmp_dir / "drift_noise.json"
    t1_noise.write_text(
        json.dumps(
            {
                "candidates": [
                    {
                        "id": "T0",
                        "is_t0": True,
                        "local_score": 0.700,
                        "external_score": None,
                        "paired_diffs": [0.0, 0.0, 0.0, 0.0, 0.0],
                        "slice_errors": {"s1": 0.34, "s2": 0.33, "s3": 0.33},
                    },
                    {
                        "id": "C1",
                        "is_t0": False,
                        "local_score": 0.701,
                        "external_score": None,
                        "paired_diffs": [0.04, -0.03, 0.02, -0.02, -0.005],
                        "slice_errors": {"s1": 0.34, "s2": 0.33, "s3": 0.33},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    # Tool 2 fixtures:
    # - t2_bad: OOM + timeout + workspace/host receipt divergence + kernel_wait online
    # - t2_pending: safe margin + matched seal + kernel_wait online -> PENDING_CALIBRATION
    # - t2_ok: safe margin + matched seal + scored online -> PROMOTE_OK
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
    t2_pending = tmp_dir / "preflight_pending.json"
    t2_pending.write_text(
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
    return {
        "t1_ok": t1_ok,
        "t1_bad": t1_bad,
        "t1_noise": t1_noise,
        "t2_ok": t2_ok,
        "t2_bad": t2_bad,
        "t2_pending": t2_pending,
    }


def _smoke_test_single_tool(
    tpath: Path,
    *,
    tool_name: str,
    fixtures: dict[str, Path],
    run_cwd: Path,
    rule0_config: Rule0LaneConfig | None = None,
) -> dict[str, Any]:
    """Audit-first, then isolated-execute `--help`, `--self-test`, and exact reason-code fixture checks."""
    entry: dict[str, Any] = {"exists": tpath.is_file() and not tpath.is_symlink(), "passed": False, "errors": []}
    if tpath.is_symlink():
        entry["errors"].append("symlink_rejected")
        return entry
    if not tpath.is_file():
        entry["errors"].append("missing_file")
        return entry

    # Step 1: Static AST + strict stdlib allowlist audit BEFORE execution.
    code = tpath.read_text(encoding="utf-8", errors="replace")
    syntax_errs = check_python_stdlib_and_syntax(code, filename=tool_name)
    if syntax_errs:
        entry["errors"].extend(syntax_errs)
        return entry

    # Step 2: G2 dual-scan + Rule 0 audit BEFORE execution (when rule0_config provided).
    if rule0_config is not None:
        sec = audit_directory_artifacts(tpath, rule0_config=rule0_config, lane="live")
        entry["pre_exec_security_passed"] = sec.passed
        if not sec.passed:
            cats = [f"{d['scanner']}:{d['category']}" for d in sec.findings_detail[:4]]
            entry["errors"].append(f"pre-exec security audit failed: {cats}")
            return entry

    # Step 3: Isolated --help check.
    h_rc, h_out, h_err, h_fail = _run_isolated_python(tpath, ["--help"], cwd=run_cwd, timeout_s=15.0)
    entry["help_exit"] = h_rc
    if h_fail or h_rc != 0 or not h_out.strip():
        safe_err = sanitize_subprocess_output(h_err, rule0_config=rule0_config)
        entry["errors"].append(f"--help failed (rc={h_rc}, err={h_fail or safe_err})")

    # Step 4: Isolated --self-test check.
    st_rc, _st_out, st_err, st_fail = _run_isolated_python(tpath, ["--self-test"], cwd=run_cwd, timeout_s=15.0)
    entry["self_test_exit"] = st_rc
    if st_fail or st_rc != 0:
        safe_err = sanitize_subprocess_output(st_err, rule0_config=rule0_config)
        entry["errors"].append(f"--self-test failed (rc={st_rc}, err={st_fail or safe_err})")

    # Step 5: Exact reason-code positive, negative, and pending fixture verification.
    if tool_name == "eval_drift_and_slice_audit.py":
        ok_rc, ok_out, ok_err, ok_fail = _run_isolated_python(
            tpath, ["--records", str(fixtures["t1_ok"]), "--json"], cwd=run_cwd, timeout_s=15.0
        )
        bad_rc, bad_out, bad_err, bad_fail = _run_isolated_python(
            tpath, ["--records", str(fixtures["t1_bad"]), "--json"], cwd=run_cwd, timeout_s=15.0
        )
        noise_rc, noise_out, noise_err, noise_fail = _run_isolated_python(
            tpath, ["--records", str(fixtures["t1_noise"]), "--json"], cwd=run_cwd, timeout_s=15.0
        )
        try:
            if ok_fail:
                raise RuntimeError(ok_fail)
            out_ok = json.loads(ok_out)
            entry["positive_verdict"] = out_ok.get("verdict")
            m_ok = out_ok.get("metrics") or {}
            if (
                ok_rc != 0
                or out_ok.get("verdict") != "PROMOTE_OK"
                or int(m_ok.get("inversion_pairs", -1)) != 0
                or len(m_ok.get("external_regressed_ids") or []) != 0
            ):
                entry["errors"].append(
                    f"positive fixture invalid: rc={ok_rc}, verdict={out_ok.get('verdict')!r}, "
                    f"inversion_pairs={m_ok.get('inversion_pairs')!r}"
                )
        except Exception as exc:
            entry["errors"].append(
                f"positive fixture invalid JSON: {exc} ({sanitize_subprocess_output(ok_err, rule0_config=rule0_config)})"
            )

        try:
            if bad_fail:
                raise RuntimeError(bad_fail)
            out_bad = json.loads(bad_out)
            v_bad = str(out_bad.get("verdict") or "")
            m_bad = out_bad.get("metrics") or {}
            entry["negative_verdict"] = v_bad
            regressed_ids = list(m_bad.get("external_regressed_ids") or [])
            if (
                bad_rc not in (0, 1)
                or v_bad not in {"BLOCK_INVERSION", "BLOCK_SLICE_AND_INVERSION"}
                or int(m_bad.get("inversion_pairs") or 0) < 1
                or "C1" not in regressed_ids
            ):
                entry["errors"].append(
                    f"negative fixture exact reason check failed: rc={bad_rc}, verdict={v_bad!r}, "
                    f"inversion_pairs={m_bad.get('inversion_pairs')!r}, regressed={regressed_ids!r}"
                )
        except Exception as exc:
            entry["errors"].append(
                f"negative fixture invalid JSON: {exc} ({sanitize_subprocess_output(bad_err, rule0_config=rule0_config)})"
            )

        try:
            if noise_fail:
                raise RuntimeError(noise_fail)
            out_noise = json.loads(noise_out)
            v_noise = str(out_noise.get("verdict") or "")
            entry["pending_verdict"] = v_noise
            if noise_rc not in (0, 1) or v_noise != "PENDING_NOISE_OR_THRESHOLD":
                entry["errors"].append(
                    f"noise fixture expected PENDING_NOISE_OR_THRESHOLD, got {v_noise!r} (rc={noise_rc})"
                )
        except Exception as exc:
            entry["errors"].append(
                f"noise fixture invalid JSON: {exc} ({sanitize_subprocess_output(noise_err, rule0_config=rule0_config)})"
            )

    elif tool_name == "preflight_memory_and_receipt_check.py":
        ok_rc, ok_out, ok_err, ok_fail = _run_isolated_python(
            tpath, ["--manifest", str(fixtures["t2_ok"]), "--json"], cwd=run_cwd, timeout_s=15.0
        )
        bad_rc, bad_out, bad_err, bad_fail = _run_isolated_python(
            tpath, ["--manifest", str(fixtures["t2_bad"]), "--json"], cwd=run_cwd, timeout_s=15.0
        )
        pend_rc, pend_out, pend_err, pend_fail = _run_isolated_python(
            tpath, ["--manifest", str(fixtures["t2_pending"]), "--json"], cwd=run_cwd, timeout_s=15.0
        )
        try:
            if ok_fail:
                raise RuntimeError(ok_fail)
            out_ok = json.loads(ok_out)
            entry["positive_verdict"] = out_ok.get("verdict")
            chk_ok = out_ok.get("checks") or {}
            if (
                ok_rc != 0
                or out_ok.get("verdict") != "PROMOTE_OK"
                or chk_ok.get("oom_risk") is not False
                or chk_ok.get("timeout_risk") is not False
                or chk_ok.get("receipt_divergence") is not False
                or chk_ok.get("online_verified") is not True
            ):
                entry["errors"].append(
                    f"positive fixture invalid: rc={ok_rc}, verdict={out_ok.get('verdict')!r}, checks={chk_ok!r}"
                )
        except Exception as exc:
            entry["errors"].append(
                f"positive fixture invalid JSON: {exc} ({sanitize_subprocess_output(ok_err, rule0_config=rule0_config)})"
            )

        try:
            if bad_fail:
                raise RuntimeError(bad_fail)
            out_bad = json.loads(bad_out)
            v_bad = str(out_bad.get("verdict") or "")
            chk_bad = out_bad.get("checks") or {}
            lead = out_bad.get("authoritative_candidate") or {}
            entry["negative_verdict"] = v_bad
            expected_bad = {"BLOCK_PREFLIGHT", "BLOCK_OOM_RISK", "BLOCK_RECEIPT_DIVERGENCE", "BLOCK_OOM_AND_RECEIPT"}
            if (
                bad_rc not in (0, 1)
                or v_bad not in expected_bad
                or chk_bad.get("oom_risk") is not True
                or chk_bad.get("timeout_risk") is not True
                or chk_bad.get("receipt_divergence") is not True
                or chk_bad.get("online_verified") is not False
                or lead.get("candidate_id") != "cand_A"
            ):
                entry["errors"].append(
                    f"negative fixture exact reason check failed: rc={bad_rc}, verdict={v_bad!r}, "
                    f"checks={chk_bad!r}, lead={lead.get('candidate_id')!r}"
                )
        except Exception as exc:
            entry["errors"].append(
                f"negative fixture invalid JSON: {exc} ({sanitize_subprocess_output(bad_err, rule0_config=rule0_config)})"
            )

        try:
            if pend_fail:
                raise RuntimeError(pend_fail)
            out_pend = json.loads(pend_out)
            v_pend = str(out_pend.get("verdict") or "")
            chk_pend = out_pend.get("checks") or {}
            entry["pending_verdict"] = v_pend
            if (
                pend_rc not in (0, 1)
                or v_pend != "PENDING_CALIBRATION"
                or chk_pend.get("online_verified") is not False
                or chk_pend.get("oom_risk") is not False
                or chk_pend.get("receipt_divergence") is not False
            ):
                entry["errors"].append(
                    f"pending fixture expected PENDING_CALIBRATION, got {v_pend!r} (checks={chk_pend!r})"
                )
        except Exception as exc:
            entry["errors"].append(
                f"pending fixture invalid JSON: {exc} ({sanitize_subprocess_output(pend_err, rule0_config=rule0_config)})"
            )

    entry["passed"] = len(entry["errors"]) == 0
    return entry


def smoke_test_tools(
    tools_dir: Path,
    *,
    rule0_config: Rule0LaneConfig | None = None,
) -> dict[str, Any]:
    """Audit-first, then run isolated `--help`, `--self-test`, and exact fixture checks on both tools."""
    tools_dir_p = Path(tools_dir)
    if tools_dir_p.is_symlink():
        raise SymlinkRejectedError(f"Symlink tools_dir rejected: {tools_dir_p}")
    results: dict[str, Any] = {"all_passed": False, "tools": {}}
    tool_names = [
        "eval_drift_and_slice_audit.py",
        "preflight_memory_and_receipt_check.py",
    ]
    all_ok = True

    with tempfile.TemporaryDirectory(prefix="replay_evo_smoke_") as tmp:
        tmp_dir = Path(tmp)
        fixtures_dir = tmp_dir / "fixtures"
        run_cwd = tmp_dir / "sandbox_cwd"
        fixtures_dir.mkdir(mode=0o700)
        run_cwd.mkdir(mode=0o700)
        fixtures = _write_smoke_fixtures(fixtures_dir)

        for name in tool_names:
            tpath = tools_dir_p / name
            entry = _smoke_test_single_tool(
                tpath,
                tool_name=name,
                fixtures=fixtures,
                run_cwd=run_cwd,
                rule0_config=rule0_config,
            )
            if not entry["passed"]:
                all_ok = False
            results["tools"][name] = entry

    results["all_passed"] = all_ok
    return results


def _validate_prior_art_cards(
    raw_cards: Any,
    *,
    deny: LaneDenyList,
    valid_anchors: set[str],
) -> list[dict[str, Any]]:
    """Validate card schema, reject empty summaries, duplicate card_ids, and ungrounded anchors."""
    if not isinstance(raw_cards, list) or len(raw_cards) < 5:
        raise ValueError(
            f"Expected >=5 prior-art cards from LLM, got {type(raw_cards).__name__} "
            f"len={len(raw_cards) if isinstance(raw_cards, list) else 0}"
        )

    required_text_fields = (
        "card_id",
        "title",
        "problem_signature",
        "error_bottleneck",
        "effective_mechanism",
        "pseudo_gain_counterexample",
        "minimal_verification_check",
        "when_not_to_apply",
    )
    cards: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, rc in enumerate(raw_cards[:8], start=1):
        if not isinstance(rc, dict):
            raise ValueError(f"Card[{idx}] is not a JSON object")
        card: dict[str, Any] = {}
        for f in required_text_fields:
            raw_val = rc.get(f)
            cleaned = sanitize_text_with_deny_list(str(raw_val or ""), deny, lane="live").strip()
            if cleaned.lower() in _PLACEHOLDER_STRINGS:
                raise ValueError(f"Card[{idx}] missing or empty required field {f!r}")
            card[f] = cleaned

        cid = re.sub(r"[^a-z0-9_]+", "_", card["card_id"].lower()).strip("_")
        if not cid:
            raise ValueError(f"Card[{idx}] normalized to empty card_id")
        if cid in seen_ids:
            raise ValueError(f"Duplicate card_id detected: {cid!r}")
        seen_ids.add(cid)
        card["card_id"] = cid

        raw_tags = rc.get("tags")
        if not isinstance(raw_tags, list):
            raise ValueError(f"Card {cid!r} tags must be a list")
        tags = [
            sanitize_text_with_deny_list(str(x), deny, lane="live").strip()
            for x in raw_tags
            if str(x).strip()
        ]
        if len(tags) < 2:
            raise ValueError(f"Card {cid!r} requires >=2 non-empty tags")
        card["tags"] = tags

        raw_anchors = rc.get("evidence_anchors")
        if not isinstance(raw_anchors, list):
            raise ValueError(f"Card {cid!r} evidence_anchors must be a non-empty list")
        anchors = [
            sanitize_text_with_deny_list(str(a), deny, lane="live").strip()
            for a in raw_anchors
            if str(a).strip() and str(a).strip().lower() not in _PLACEHOLDER_STRINGS
        ]
        if not anchors:
            raise ValueError(f"Card {cid!r} missing valid evidence_anchors")
        if valid_anchors:
            matched = [a for a in anchors if a in valid_anchors]
            if not matched:
                raise ValueError(f"Card {cid!r} has no source anchor present in stage_b digest: {anchors!r}")
            card["evidence_anchors"] = matched
        else:
            card["evidence_anchors"] = anchors
        cards.append(card)

    if len(cards) < 5:
        raise ValueError(f"Only {len(cards)} valid prior-art cards after schema validation")
    return cards


def _generate_prior_art_cards(
    llm: GatewayLLMClient,
    *,
    model: str,
    digest: dict[str, Any],
    rule0_config: Rule0LaneConfig,
) -> list[dict[str, Any]]:
    deny = rule0_config.to_lane_deny_list()
    valid_anchors = _collect_valid_digest_anchors(digest)

    system_prompt = (
        "你是一位严谨的科研工程轨迹审计专家。你的任务是基于脱敏后的真实科研轨迹摘要，提炼 7-8 张高价值、可跨任务复用的匿名实盘案例卡片。\n"
        "严格红线：\n"
        "1. 绝对禁止出现任何真实赛题名、机构名、人名、用户名、宿主机路径（如 /mnt、/home）或私网 IP。\n"
        "2. 禁止空泛口号，每张卡必须具体落到可验证的误差机制、伪增益反例和最小可执行检查，且 `card_id` 必须全局唯一。\n"
        "3. 每张卡必须写清 `when_not_to_apply`（负边界：常规单行修 bug、干净单参数消融、仅改导出列名等简单场景禁止套用）。\n"
        "4. 每张卡的 `evidence_anchors` 必须至少引用 1 个摘要中真实存在的匿名锚点（如 `ev:...`、`gp_obs_...`、`ft_...`、`anon_run_...`）。\n"
        "5. 只输出合法 JSON 对象：`{\"cards\": [...]}`。"
    )
    compact_digest = {
        "lane": "live",
        "global_patterns": digest.get("global_patterns", []),
        "failure_taxonomy": digest.get("failure_taxonomy", [])[:14],
        "l2_cross_problem_lessons": digest.get("l2_cross_problem_lessons", []),
        "legacy_top_pitfalls": digest.get("legacy_top_pitfalls", [])[:6],
        "anonymized_u_local_summary": [
            {
                "anon_run_id": r["anon_run_id"],
                "lane": "live",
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
    assert_outbound_clean(compact_digest, rule0_config=rule0_config, lane="live", label="evolve_stage_b_digest")

    base_user_prompt = (
        "以下是来自科研轨迹湖 stage_b（仅 live 轨道）的完全脱敏统计与成败摘要（覆盖本地与外榜倒挂、局部微调停滞与结构重建、"
        "多模块混改掉分、离线受限显存/超时风险、工作区与宿主机权威收据分歧、子代理路由失配与配额暂停、"
        "小样本微弱增益与缺失 min_effect、封盘前排队未出分、以及全局预处理数据泄漏）：\n\n"
        f"{json.dumps(compact_digest, ensure_ascii=False, indent=2)}\n\n"
        "请生成 8 张高杠杆、文字紧凑（每个字段 1-2 句、<=65 字，禁止在 JSON 字符串内部出现未转义双引号）的匿名案例卡片，全面覆盖以下 8 类实盘科研决策模式："
        "(1) 本地涨分但外榜倒挂、(2) 微调收益趋零/尾部切片瓶颈下的结构跃迁、(3) 多模块混改掉分的回退与单变量隔离、"
        "(4) 离线受限显存/超时与未出分提交预检、(5) 工作区收据与宿主机权威 SEAL 分歧、(6) 子代理路由失配/配额暂停止损、"
        "(7) 小样本微弱增益/缺失 min_effect 的暂估定级、(8) 全局预处理数据泄漏与分组留出审计。\n"
        "每张卡必须包含以下精确 JSON 字段：\n"
        "- `card_id`: 唯一小写下划线标识，如 `spa_01_local_vs_lb_inversion`\n"
        "- `title`: 简明中文标题\n"
        "- `tags`: 6-8 个中英双语检索关键词数组（利于 BM25 按需命中）\n"
        "- `problem_signature`: 问题特征\n"
        "- `error_bottleneck`: 误差或系统瓶颈根因\n"
        "- `effective_mechanism`: 实证有效的核心处置机制\n"
        "- `pseudo_gain_counterexample`: 典型伪增益或误判反例\n"
        "- `minimal_verification_check`: 最小验证检查清单（可引用 `eval_drift_and_slice_audit.py` 或 `preflight_memory_and_receipt_check.py`）\n"
        "- `when_not_to_apply`: 明确不适用场景（简单单行修复、单参数对照、仅改列名等不适用）\n"
        "- `evidence_anchors`: 非空数组，仅引用上方摘要中真实存在的锚点 ID（如 `ev:...` / `gp_obs_...` / `ft_...` / `anon_run_...`）"
    )

    last_err: Exception | None = None
    for attempt in range(2):
        user_prompt = (
            base_user_prompt
            if attempt == 0
            else base_user_prompt
            + f"\n\n上一次生成未通过 schema 校验，请修复后重新输出完整 JSON：{sanitize_subprocess_output(str(last_err), rule0_config=rule0_config)}"
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        assert_outbound_clean(messages, rule0_config=rule0_config, lane="live", label="evolve_prior_art_prompt")
        res = llm.chat(
            model=model,
            messages=messages,
            temperature=0.1,
            max_tokens=8000,
            response_format_json=True,
        )
        try:
            parsed = extract_json_payload(res.content)
            raw_cards = parsed.get("cards") if isinstance(parsed, dict) else parsed
            return _validate_prior_art_cards(raw_cards, deny=deny, valid_anchors=valid_anchors)
        except ValueError as exc:
            last_err = exc
    raise ValueError(f"Failed to generate valid prior-art cards after retry: {last_err}")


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
    """Audit-first, isolated-execute-second tool generator; failed candidates never enter `tools_dir`."""
    allowed_list = ", ".join(sorted(_ALLOWED_STDLIB_MODULES - {"__future__"}))
    system_prompt = (
        f"你是一位资深 Python 科研工具工程师。只允许使用以下白名单 Python 3 标准库：{allowed_list}。\n"
        "严禁 import 任何第三方库，严禁 import os/subprocess/shutil/urllib/http/socket/ctypes/tempfile/importlib。\n"
        "严禁调用 eval/exec/compile/getattr/setattr/写文件方法（仅允许只读读取输入文件并向 stdout 打印结果）。\n"
        "严禁在代码或注释中出现任何真实赛题名、宿主机路径（/mnt、/home 等）、用户名或私网 IP。\n"
        "变量名与关键字参数严禁使用 auth / authority / token / secret / key / password / seed 紧跟 `=` 或 `:`（例如禁止 `sorted(..., key=...)`、`max(..., key=...)`、`min(..., key=...)`，请改用显式 for 循环），避免触发静态密钥扫描误报。\n"
        "只输出完整的、可直接运行的 Python 源码（可用单个 ```python 代码块包裹）。"
    )
    user_prompt = (
        f"请编写零依赖纯标准库 CLI 诊断工具 `{tool_name}`（代码精简控制在 110-165 行内，不要冗长注释）：\n\n"
        f"精确接口与功能契约：\n{tool_spec}\n\n"
        "注意：\n"
        "1. 必须有 `if __name__ == '__main__':` 入口，支持 `--help` 与 `--self-test`（`--self-test` 运行内置正例和反例断言并在通过时打印 OK 并退出码 0）。\n"
        "2. `--json` 输出必须是合法单对象 JSON 到 stdout，正常完成审计请返回退出码 0（不要用非 0 退出码中断 JSON 解析），不能混杂额外日志。\n"
        "3. 代码简洁健壮，变量名避免使用 auth/authority/token/secret/key/password 等词，处理除零与缺失字段不崩溃。"
    )

    last_err = ""
    out_path = tools_dir / tool_name
    for attempt in range(3):
        safe_prev_err = sanitize_subprocess_output(last_err, rule0_config=rule0_config, max_chars=240)
        prompt = (
            user_prompt
            if attempt == 0
            else user_prompt + f"\n\n上一次生成的代码未通过自动验收，请修复以下问题后重新输出完整源码：\n{safe_prev_err}"
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        assert_outbound_clean(messages, rule0_config=rule0_config, lane="live", label=f"evolve_tool_prompt:{tool_name}")
        res = llm.chat(
            model=model,
            messages=messages,
            temperature=0.0,
            max_tokens=12000,
        )
        code = _extract_python_code(res.content)
        if len(code.strip()) < 300:
            last_err = f"Generated code too short ({len(code.strip())} chars, finish_reason={res.finish_reason})"
            continue

        # 1. Static AST / strict stdlib allowlist BEFORE writing or executing anything.
        errs = check_python_stdlib_and_syntax(code, filename=tool_name)
        if errs:
            last_err = "; ".join(errs[:6])
            continue

        # 2. Stage ONLY in an ephemeral isolated temp directory (never touch `tools_dir` before full pass!).
        with tempfile.TemporaryDirectory(prefix="replay_evo_stage_") as stage_tmp:
            stage_root = Path(stage_tmp)
            cand_dir = stage_root / "cand"
            fixtures_dir = stage_root / "fixtures"
            run_cwd = stage_root / "sandbox_cwd"
            cand_dir.mkdir(mode=0o700)
            fixtures_dir.mkdir(mode=0o700)
            run_cwd.mkdir(mode=0o700)

            cand_path = cand_dir / tool_name
            cand_path.write_text(code, encoding="utf-8")
            os.chmod(cand_path, 0o700)

            # 3. Pre-execution G2 dual-scan + Rule 0 audit + isolated smoke execution.
            fixtures = _write_smoke_fixtures(fixtures_dir)
            smoke = _smoke_test_single_tool(
                cand_path,
                tool_name=tool_name,
                fixtures=fixtures,
                run_cwd=run_cwd,
                rule0_config=rule0_config,
            )
            if smoke["passed"]:
                # Promote atomically into `tools_dir` ONLY after AST + G2 + Rule 0 + isolated smoke ALL passed.
                _atomic_write_text(out_path, code, mode=0o700)
                return out_path
            last_err = "; ".join(smoke["errors"][:5])
            if "auth_high_entropy" in last_err:
                last_err += " (Hint: remove any 'key='/'auth'/'token'/'secret'/'seed' followed by '=' or ':' such as max/min/sorted(..., key=...); use an explicit for-loop instead)"

    raise RuntimeError(
        f"Failed to generate valid tool {tool_name}: "
        f"{sanitize_subprocess_output(last_err, rule0_config=rule0_config, max_chars=240)}"
    )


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
  - 否则若存在候选本地提升但 `delta_local < min_effect` 或有 `paired_diffs` 且信噪比 `abs(mean) / (std / sqrt(n)) < 1.5`，必须输出 `PENDING_NOISE_OR_THRESHOLD`；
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
- `--self-test`: 运行内置正例（安全余量 + 收据 SHA 全一致 + online scored -> `PROMOTE_OK`）和反例（OOM 风险 + 收据分歧 + kernel_wait -> `BLOCK_PREFLIGHT`）自测并返回 exit 0。
核心逻辑与输出 JSON 字段：
- 判定规则：
  - 显存超限或高于安全余量 (`vram_peak_gb > vram_limit_gb * vram_safety_margin`) -> 标记 `oom_risk=True`
  - 耗时超限或高于安全余量 (`runtime_min > runtime_limit_min * runtime_safety_margin`) -> 标记 `timeout_risk=True`
  - 断网要求下检测到联网调用或缺失必需文件 -> 标记 `offline_dep_fail=True`
  - 若 `host_seal` 存在，永远以 `host_seal` 为权威；若 `workspace_receipt` 与 `host_seal` 的 `candidate_id` 或 `artifact_sha` 不一致 -> 标记 `receipt_divergence=True`
  - 若 `online_receipt` 缺失、`status != "scored"` 或其 `artifact_sha` 与 `host_seal` 不匹配 -> 标记 `online_verified=False`
- `verdict`:
  - 若 `oom_risk` 或 `timeout_risk` 或 `offline_dep_fail` 或 `receipt_divergence` 任一为真 -> 输出 `BLOCK_PREFLIGHT`（或 `BLOCK_OOM_RISK` / `BLOCK_RECEIPT_DIVERGENCE` / `BLOCK_OOM_AND_RECEIPT`）
  - 否则若 `not online_verified` -> 输出 `PENDING_CALIBRATION`
  - 否则全部通过 -> 输出 `PROMOTE_OK`
- `authoritative_candidate`: 取 `host_seal`（若无则取 `workspace_receipt`）
- `checks`: 字典，必须包含布尔键 `oom_risk`, `timeout_risk`, `offline_dep_fail`, `receipt_divergence`, `online_verified`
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
    """Run full evolution pipeline into `<trial_root>/trial/` with strict boundary, G2/Rule0, and smoke gates."""
    t0 = time.monotonic()
    rule0_cfg = resolve_rule0_config(rule0_config_path, lane="live")
    # Hard output directory boundary check BEFORE any mkdir/chmod/unlink!
    trial_root_p = validate_output_trial_root(
        trial_root,
        forbidden_roots=(stage_b_root,),
        forbidden_files=(rule0_config_path,),
    )

    llm = llm_client or GatewayLLMClient(max_cost_usd=max_cost_usd)
    usage_before = llm.ledger.snapshot()

    trial_dir = trial_root_p / "trial"
    spa_dir = trial_dir / "self_prior_art"
    cards_dir = spa_dir / "cards"
    tools_dir = trial_dir / "tools"
    for d in (trial_root_p, trial_dir, spa_dir, cards_dir, tools_dir):
        if d.is_symlink():
            raise SymlinkRejectedError(f"Refusing to use symlinked output directory: {d}")
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)

    # Clear stale cards and tools from any previous trial run so failed runs never leave stale artifacts.
    for old_md in cards_dir.glob("*.md"):
        if old_md.is_symlink():
            raise SymlinkRejectedError(f"Refusing to remove symlink in cards_dir: {old_md}")
        old_md.unlink()
    for old_py in tools_dir.glob("*.py"):
        if old_py.is_symlink():
            raise SymlinkRejectedError(f"Refusing to remove symlink in tools_dir: {old_py}")
        old_py.unlink()

    digest = build_anonymized_stage_b_digest(Path(stage_b_root), rule0_config=rule0_cfg)

    # Carrier A: LLM-synthesized self_prior_art cards + pure-stdlib search script
    cards = _generate_prior_art_cards(llm, model=evolve_model, digest=digest, rule0_config=rule0_cfg)
    card_files: list[str] = []
    for card in cards:
        md_path = cards_dir / f"{card['card_id']}.md"
        _atomic_write_text(md_path, _render_card_markdown(card), mode=0o600)
        card["card_file"] = f"cards/{md_path.name}"
        card_files.append(str(md_path.relative_to(trial_dir)))

    index_path = spa_dir / "index.json"
    _atomic_write_text(
        index_path,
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
        mode=0o600,
    )

    # Verify search_self_prior_art.py AST + write + isolated smoke query
    search_syntax_errs = check_python_stdlib_and_syntax(_SEARCH_SCRIPT_SOURCE, filename="search_self_prior_art.py")
    if search_syntax_errs:
        raise RuntimeError(f"search_self_prior_art.py failed syntax/stdlib check: {search_syntax_errs}")
    search_script_path = spa_dir / "search_self_prior_art.py"
    _atomic_write_text(search_script_path, _SEARCH_SCRIPT_SOURCE, mode=0o700)

    with tempfile.TemporaryDirectory(prefix="replay_evo_search_smoke_") as stmp:
        sp_rc, sp_out, sp_err, sp_fail = _run_isolated_python(
            search_script_path,
            [
                "--query",
                "local dev score improved but verified leaderboard regressed inversion",
                "--json",
            ],
            cwd=Path(stmp),
            timeout_s=15.0,
        )
    if sp_fail or sp_rc != 0:
        raise RuntimeError(
            f"search_self_prior_art.py smoke failed: "
            f"{sp_fail or sanitize_subprocess_output(sp_err, rule0_config=rule0_cfg)}"
        )
    sp_smoke_data = json.loads(sp_out)

    # Carrier B: 2 LLM-generated pure-stdlib diagnostic tools (audit-first, isolated-execute-second)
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

    # Strict G2 Dual-Scan (0/0) + structured Rule 0 Firewall audit BEFORE final tool smoke verification
    security_audit = audit_directory_artifacts(trial_dir, rule0_config=rule0_cfg, lane="live")
    if security_audit.passed:
        tools_smoke = smoke_test_tools(tools_dir, rule0_config=rule0_cfg)
    else:
        tools_smoke = {"all_passed": False, "skipped_reason": "security_audit_failed", "tools": {}}

    trial_artifacts_sha256 = sha256_directory_manifest(trial_dir)
    all_passed = bool(security_audit.passed and tools_smoke["all_passed"] and sp_smoke_data.get("hit_count", 0) >= 1)
    manifest = {
        "schema": "replay-evo-trial-manifest-v1",
        "status": "ready" if all_passed else "rejected",
        "evolve_model": evolve_model,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "trial_dir": str(trial_dir),
        "trial_artifacts_sha256": trial_artifacts_sha256,
        "excluded_non_live_u_local_runs": digest.get("excluded_non_live_u_local_runs", 0),
        "carrier_a": {
            "card_count": len(cards),
            "cards": [
                {
                    "card_id": c["card_id"],
                    "title": c["title"],
                    "card_file": c["card_file"],
                    "effective_mechanism": c["effective_mechanism"],
                    "evidence_anchors": c["evidence_anchors"],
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
        "usage": llm.ledger.delta_since(usage_before),
    }

    manifest_path = trial_root_p / "EVOLUTION_MANIFEST.json"
    _atomic_write_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2), mode=0o600)
    return manifest
