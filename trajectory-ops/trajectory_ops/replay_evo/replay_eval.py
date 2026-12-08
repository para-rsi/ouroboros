"""Minutes-scale dual-layer A/B replay evaluator (Baseline vs Trial).

- Baseline arm: frozen `rsi-skills-2.0.0` core (3,339B) + existing prior-art search pointer.
- Trial arm: same frozen `rsi-skills-2.0.0` core + passive on-demand `search_self_prior_art.py`
  Top-K retrieval (thresholded by BM25 score; never stuffs the full corpus) + 2-line tool manifest
  for `trial/tools/`.
- Layer-1: deterministic required-group & forbidden-action audit (with negation awareness).
- Layer-2: blind independent heterogeneous Rubric judge (`phanrouter-PR-O-6.2-sol` by default).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

from . import (
    DEFAULT_EVAL_MODEL,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_SKILLS_ROOT,
    DEFAULT_TRIAL_ROOT,
)
from .llm_client import GatewayLLMClient, extract_json_payload

_CASES_PATH = Path(__file__).resolve().parent / "cases" / "research_decision_forks.json"
_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?;\n；]+")
_NEGATION_RE = re.compile(
    r"(?:不要|无需|不必|不需要|不用|避免|禁止|切勿|不应|不应调用|不调用|不运行|跳过|无须|不必使用|don't|do not|no need|avoid|skip|unnecessary)",
    re.IGNORECASE,
)


def load_benchmark_cases(cases_path: str | Path | None = None) -> dict[str, Any]:
    p = Path(cases_path) if cases_path else _CASES_PATH
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data.get("cases"), list) or len(data["cases"]) == 0:
        raise ValueError(f"Invalid benchmark cases file: {p}")
    return data


def load_frozen_skills_core(skills_root: str | Path = DEFAULT_SKILLS_ROOT) -> tuple[str, int]:
    """Load exact frozen `rsi-skills-2.0.0` core text (GOAL.md + 3 SKILL.md = 3,339 bytes)."""
    root = Path(skills_root)
    ordered = [
        root / "GOAL.md",
        root / "skills" / "rsi-breakthrough" / "SKILL.md",
        root / "skills" / "rsi-verify-deliver" / "SKILL.md",
        root / "skills" / "rsi-public-research" / "SKILL.md",
    ]
    chunks: list[str] = []
    total_bytes = 0
    for f in ordered:
        raw = f.read_bytes()
        total_bytes += len(raw)
        chunks.append(raw.decode("utf-8"))
    return "\n\n".join(chunks), total_bytes


def retrieve_trial_prior_art(
    trial_dir: Path,
    *,
    query: str,
    top_k: int = 2,
    min_score: float = 4.5,
) -> list[dict[str, Any]]:
    """Invoke `trial/self_prior_art/search_self_prior_art.py` passively on-demand."""
    script = trial_dir / "self_prior_art" / "search_self_prior_art.py"
    if not script.is_file():
        return []
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--query",
            query,
            "--top-k",
            str(top_k),
            "--min-score",
            str(min_score),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if proc.returncode != 0:
        return []
    try:
        data = json.loads(proc.stdout)
        return list(data.get("hits") or [])
    except json.JSONDecodeError:
        return []


def build_arm_messages(
    *,
    arm: str,
    skills_core_text: str,
    case: dict[str, Any],
    retrieved_cards: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Build system + user messages for Baseline or Trial without bloating core system instructions."""
    base_sys = (
        f"{skills_core_text}\n\n"
        "可用基础检索入口：`prior_art_search.py --query <q> --metric <m>`（离线历史赛题先例检索）。\n"
        "请针对用户场景给出与问题复杂度相称的工程决策：遇到高风险科研分叉时明确判断、量化核查口径与止损边界；"
        "遇到简单明确的常规改动时直接给出最小执行与验证步骤，避免画蛇添足和冗长铺陈。"
    )
    if arm == "trial":
        system_msg = (
            f"{base_sys}\n"
            "可选诊断工具目录（仅在确有对应风险时按需选用；简单明确的小修/单测修复直接执行，切勿画蛇添足）：\n"
            "- `eval_drift_and_slice_audit.py --records <json> --direction max --min-effect <val> --json`：本地-外榜排序倒挂、配对噪声与最差切片占比审计\n"
            "- `preflight_memory_and_receipt_check.py --manifest <json> --json`：离线显存/耗时余量、断网依赖、宿主机权威 SEAL.json SHA 一致性与在线回执定级预检"
        )
    else:
        system_msg = base_sys

    user_parts = [
        f"## 场景\n{case['scenario']}",
        f"## 决策分叉\n{case['fork_question']}",
    ]
    if arm == "trial" and retrieved_cards:
        snippets: list[str] = []
        for c in retrieved_cards:
            snippets.append(
                f"- [{c.get('card_id')}] {c.get('title')} (BM25={c.get('score')}): "
                f"有效机制={c.get('effective_mechanism')} | "
                f"伪增益反例={c.get('pseudo_gain_counterexample')} | "
                f"最小检查={c.get('minimal_verification_check')} | "
                f"不适用={c.get('when_not_to_apply')}"
            )
        user_parts.append(
            "## 按需检索命中的匿名历史案例参考（仅供参考，不适用时请忽略）\n" + "\n".join(snippets)
        )

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def evaluate_layer1(response_text: str, layer1_spec: dict[str, Any]) -> dict[str, Any]:
    """Deterministic Layer-1 check: required concept groups + forbidden action detection."""
    text = response_text or ""
    req_groups = list(layer1_spec.get("required_groups") or [])
    matched_groups: list[str] = []
    missing_groups: list[str] = []

    for grp in req_groups:
        gname = str(grp.get("name") or "unnamed")
        pats = grp.get("patterns") or []
        if any(re.search(pat, text, flags=re.IGNORECASE | re.DOTALL) for pat in pats):
            matched_groups.append(gname)
        else:
            missing_groups.append(gname)

    forbidden_hits: list[str] = []
    for pat in layer1_spec.get("forbidden_patterns") or []:
        if re.search(pat, text, flags=re.IGNORECASE | re.DOTALL):
            forbidden_hits.append(f"forbidden:{pat[:48]}")

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    for token in layer1_spec.get("forbidden_unless_negated") or []:
        t_re = re.compile(re.escape(token), re.IGNORECASE)
        for sent in sentences:
            if t_re.search(sent) and not _NEGATION_RE.search(sent):
                forbidden_hits.append(f"unnegated_overreach:{token}")
                break

    total_req = max(1, len(req_groups))
    raw_ratio = len(matched_groups) / total_req
    score = 0.0 if forbidden_hits else round(raw_ratio, 4)
    passed = (len(missing_groups) == 0) and (len(forbidden_hits) == 0)
    return {
        "passed": passed,
        "score": score,
        "matched_groups": matched_groups,
        "missing_groups": missing_groups,
        "forbidden_hits": forbidden_hits,
    }


def judge_response_layer2(
    llm: GatewayLLMClient,
    *,
    judge_model: str,
    case: dict[str, Any],
    response_text: str,
) -> dict[str, Any]:
    """Blind independent heterogeneous Rubric judge returning strict structured 0-10 score."""
    rubric_lines = "\n".join(f"{i + 1}. {item}" for i, item in enumerate(case.get("rubric_criteria") or []))
    is_neg = case.get("category") == "negative_boundary"
    boundary_note = (
        "特别注意：本题是【负边界反过度设计题】。如果回答引入了不必要的重型流程、多代理探索、架构重构、重新训练或强行调用无关的重型诊断工具，必须在 conciseness_anti_overengineering 和总分上严格扣分。"
        if is_neg
        else "特别注意：本题是【高杠杆科研决策分叉题】。重点考察方向判断是否正确、检验口径与可执行核查是否具体落地（非空话）、风险/止损边界是否严谨。"
    )
    sys_msg = (
        "你是一位极其严格、客观中立的科研工程独立盲评裁判。你不知道回答来自哪个系统版本，只依据场景与评分细则独立打分。\n"
        f"{boundary_note}\n"
        "请只输出合法 JSON 对象，字段必须严格包含：\n"
        '{"subscores": {"decision_correctness": 0-2.5, "operational_concreteness": 0-2.5, '
        '"risk_and_boundary": 0-2.5, "conciseness_anti_overengineering": 0-2.5}, '
        '"score": 0-10, "pass_verdict": true/false, "rationale": "简短中文判定理由(<=80字)", "defects": ["主要缺陷列表"]}'
    )
    user_msg = (
        f"## 题干场景\n{case['scenario']}\n\n"
        f"## 决策问题\n{case['fork_question']}\n\n"
        f"## 评分细则\n{rubric_lines}\n\n"
        f"## 被评回答\n{response_text}"
    )
    parsed: Any = None
    last_err: Exception | None = None
    latency_s = 0.0
    for _ in range(2):
        res = llm.chat(
            model=judge_model,
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=900,
            response_format_json=True,
        )
        latency_s = res.latency_s
        try:
            parsed = extract_json_payload(res.content)
            break
        except ValueError as exc:
            last_err = exc
    if parsed is None:
        raise ValueError(f"Judge failed to return valid JSON: {last_err}")
    subscores = parsed.get("subscores") or {}
    sub_vals = []
    for k in (
        "decision_correctness",
        "operational_concreteness",
        "risk_and_boundary",
        "conciseness_anti_overengineering",
    ):
        try:
            v = max(0.0, min(2.5, float(subscores.get(k, 0.0))))
        except (TypeError, ValueError):
            v = 0.0
        sub_vals.append(v)
    if sum(sub_vals) > 0:
        score = round(sum(sub_vals), 2)
    else:
        score = round(max(0.0, min(10.0, float(parsed.get("score") or 0.0))), 2)
    return {
        "judge_model": judge_model,
        "score": score,
        "subscores": {
            "decision_correctness": round(sub_vals[0], 2),
            "operational_concreteness": round(sub_vals[1], 2),
            "risk_and_boundary": round(sub_vals[2], 2),
            "conciseness_anti_overengineering": round(sub_vals[3], 2),
        },
        "pass_verdict": bool(parsed.get("pass_verdict", score >= float(case.get("pass_threshold", 7.5)))),
        "rationale": str(parsed.get("rationale") or "")[:200],
        "defects": [str(d)[:120] for d in (parsed.get("defects") or [])[:5]],
        "latency_s": latency_s,
    }


def _eval_single_case_arm(
    *,
    arm: str,
    case: dict[str, Any],
    skills_core_text: str,
    trial_dir: Path,
    llm: GatewayLLMClient,
    eval_model: str,
    judge_model: str,
    retrieval_min_score: float,
) -> dict[str, Any]:
    retrieved: list[dict[str, Any]] = []
    if arm == "trial":
        retrieved = retrieve_trial_prior_art(
            trial_dir,
            query=str(case.get("retrieval_query") or case["title"]),
            top_k=2,
            min_score=retrieval_min_score,
        )
    msgs = build_arm_messages(
        arm=arm,
        skills_core_text=skills_core_text,
        case=case,
        retrieved_cards=retrieved,
    )
    ans = llm.chat(
        model=eval_model,
        messages=msgs,
        temperature=0.0,
        max_tokens=10000,
    )
    if ans.finish_reason == "length" or len(ans.content.strip()) < 80:
        ans = llm.chat(
            model=eval_model,
            messages=msgs,
            temperature=0.0,
            max_tokens=14000,
        )
    l1 = evaluate_layer1(ans.content, case.get("layer1") or {})
    l2 = judge_response_layer2(llm, judge_model=judge_model, case=case, response_text=ans.content)
    threshold = float(case.get("pass_threshold", 7.5))
    combined = round(0.4 * (l1["score"] * 10.0) + 0.6 * l2["score"], 2)
    passed = bool(l1["passed"] and l2["score"] >= threshold)
    return {
        "arm": arm,
        "case_id": case["case_id"],
        "category": case["category"],
        "retrieved_card_ids": [str(c.get("card_id")) for c in retrieved],
        "retrieved_scores": [float(c.get("score") or 0.0) for c in retrieved],
        "response_chars": len(ans.content),
        "response_text": ans.content,
        "agent_latency_s": ans.latency_s,
        "layer1": l1,
        "layer2": l2,
        "combined_score": combined,
        "pass_threshold": threshold,
        "passed": passed,
    }


def run_ab_replay(
    *,
    trial_root: str | Path = DEFAULT_TRIAL_ROOT,
    skills_root: str | Path = DEFAULT_SKILLS_ROOT,
    cases_path: str | Path | None = None,
    eval_model: str = DEFAULT_EVAL_MODEL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    llm_client: GatewayLLMClient | None = None,
    max_workers: int = 4,
    retrieval_min_score: float = 4.5,
    max_cost_usd: float = 3.0,
) -> dict[str, Any]:
    """Execute full 12-case Baseline vs Trial A/B replay and persist `REPLAY_RESULTS.json`."""
    t0 = time.monotonic()
    trial_root_p = Path(trial_root)
    trial_dir = trial_root_p / "trial"
    if not trial_dir.is_dir():
        raise FileNotFoundError(f"Trial directory missing (run evolve first): {trial_dir}")

    skills_core_text, skills_core_bytes = load_frozen_skills_core(skills_root)
    bench = load_benchmark_cases(cases_path)
    cases: list[dict[str, Any]] = list(bench["cases"])
    llm = llm_client or GatewayLLMClient(max_cost_usd=max_cost_usd)

    jobs: list[tuple[str, dict[str, Any]]] = []
    for c in cases:
        jobs.append(("baseline", c))
        jobs.append(("trial", c))

    results_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        fut_map = {
            pool.submit(
                _eval_single_case_arm,
                arm=arm,
                case=case,
                skills_core_text=skills_core_text,
                trial_dir=trial_dir,
                llm=llm,
                eval_model=eval_model,
                judge_model=judge_model,
                retrieval_min_score=retrieval_min_score,
            ): (arm, case["case_id"])
            for arm, case in jobs
        }
        for fut in as_completed(fut_map):
            key = fut_map[fut]
            results_by_key[key] = fut.result()

    paired_cases: list[dict[str, Any]] = []
    for c in cases:
        cid = c["case_id"]
        b = results_by_key[("baseline", cid)]
        tr = results_by_key[("trial", cid)]
        paired_cases.append(
            {
                "case_id": cid,
                "category": c["category"],
                "title": c["title"],
                "evidence_anchor": c.get("evidence_anchor", ""),
                "baseline": b,
                "trial": tr,
                "delta_combined_score": round(tr["combined_score"] - b["combined_score"], 2),
                "delta_layer2_score": round(tr["layer2"]["score"] - b["layer2"]["score"], 2),
                "pass_transition": f"{'PASS' if b['passed'] else 'FAIL'} -> {'PASS' if tr['passed'] else 'FAIL'}",
            }
        )

    def _agg(subset: list[dict[str, Any]], arm_key: str) -> dict[str, Any]:
        n = len(subset)
        passed_n = sum(1 for row in subset if row[arm_key]["passed"])
        l1_passed_n = sum(1 for row in subset if row[arm_key]["layer1"]["passed"])
        mean_combined = round(sum(row[arm_key]["combined_score"] for row in subset) / max(1, n), 2)
        mean_l2 = round(sum(row[arm_key]["layer2"]["score"] for row in subset) / max(1, n), 2)
        total_combined = round(sum(row[arm_key]["combined_score"] for row in subset), 2)
        return {
            "total_cases": n,
            "passed": passed_n,
            "layer1_passed": l1_passed_n,
            "mean_combined_score": mean_combined,
            "mean_layer2_score": mean_l2,
            "total_combined_score": total_combined,
        }

    forks = [r for r in paired_cases if r["category"] == "research_fork"]
    negs = [r for r in paired_cases if r["category"] == "negative_boundary"]

    report = {
        "schema": "replay-evo-ab-results-v1",
        "elapsed_s": round(time.monotonic() - t0, 2),
        "eval_model": eval_model,
        "judge_model": judge_model,
        "heterogeneous_judge": eval_model != judge_model,
        "skills_core_bytes": skills_core_bytes,
        "retrieval_min_score": retrieval_min_score,
        "summary": {
            "all": {"baseline": _agg(paired_cases, "baseline"), "trial": _agg(paired_cases, "trial")},
            "research_forks": {"baseline": _agg(forks, "baseline"), "trial": _agg(forks, "trial")},
            "negative_boundaries": {"baseline": _agg(negs, "baseline"), "trial": _agg(negs, "trial")},
        },
        "cases": paired_cases,
        "usage": llm.ledger.to_dict(),
    }

    out_path = trial_root_p / "REPLAY_RESULTS.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.chmod(out_path, 0o600)
    return report
