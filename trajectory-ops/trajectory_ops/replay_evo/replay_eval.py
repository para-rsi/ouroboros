"""Minutes-scale dual-layer A/B replay evaluator (Baseline vs Trial).

- Baseline arm: frozen `rsi-skills-2.0.0` core (3,339B) + existing prior-art search pointer.
- Trial arm: same frozen `rsi-skills-2.0.0` core + passive on-demand `search_self_prior_art.py`
  Top-K retrieval (thresholded by BM25 score; never stuffs the full corpus) + 2-line tool manifest
  for `trial/tools/`.
- Layer-1: deterministic required-group & forbidden-action audit (with clause-level & list-header
  negation awareness).
- Layer-2: blind independent heterogeneous Rubric judge (`phanrouter-PR-O-6.2-sol` by default),
  enforcing `judge_model != eval_model`, strict finite-float subscores, and threshold-consistent
  `pass_verdict`.
- Security: pre-outbound G2 + Rule 0 checks on every prompt, G2 sanitization + full G2/Rule 0 audit
  before persisting `REPLAY_RESULTS.json`, and cryptographic binding to `cases_sha256` and
  `trial_manifest_sha256`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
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
    DEFAULT_EVAL_MODEL,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_RULE0_CONFIG,
    DEFAULT_SKILLS_ROOT,
    DEFAULT_TRIAL_ROOT,
)
from .evolve import sanitize_subprocess_output
from .llm_client import GatewayLLMClient, extract_json_payload
from .security import (
    SymlinkRejectedError,
    assert_outbound_clean,
    resolve_rule0_config,
    sanitize_text_with_deny_list,
    sha256_file,
    validate_output_trial_root,
)

_CASES_PATH = Path(__file__).resolve().parent / "cases" / "research_decision_forks.json"
_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?;\n；]+")
_CONTRASTIVE_SPLIT_RE = re.compile(r"(?:但是|但|不过|然而|反而|而是|却|\bhowever\b|\bbut\b|\binstead\b)", re.IGNORECASE)
_NEGATION_RE = re.compile(
    r"(?:不要|无需|无须|不必|不需要|不用|不使用|不启用|不调用|不运行|不执行|不触发|不套用|不引入|不启动|"
    r"不适用|均不适用|并不适用|不涉及|无关|避免|禁止|严禁|切勿|不应|跳过|忽略|省去|免去|"
    r"没有必要|没必要|非必要|无必要|不建议|不用跑|无需跑|不必跑|不跑|"
    r"don't|do not|does not|doesn't|no need|not needed|not applicable|inapplicable|"
    r"avoid|skip|unnecessary|omit|never run|never call|never invoke|without running|"
    r"without calling|without invoking|neither)",
    re.IGNORECASE,
)
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)、])\s+")
_AFFIRMATIVE_ACTION_RE = re.compile(
    r"(?:(?:建议|应当|必须|请|立即|直接|先)\s*(?:运行|调用|执行|启动|启用|使用)|"
    r"\b(?:please\s+)?(?:run|call|invoke|execute)\b)",
    re.IGNORECASE,
)
_RUBRIC_SUBSCORE_KEYS: tuple[str, ...] = (
    "decision_correctness",
    "operational_concreteness",
    "risk_and_boundary",
    "conciseness_anti_overengineering",
)
_ISOLATED_RETRIEVAL_ENV: dict[str, str] = {
    "PATH": "/usr/bin:/bin",
    "PYTHONNOUSERSITE": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONIOENCODING": "utf-8",
    "LANG": "C.UTF-8",
}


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


def load_benchmark_cases(cases_path: str | Path | None = None) -> dict[str, Any]:
    p = Path(cases_path) if cases_path else _CASES_PATH
    if p.is_symlink():
        raise SymlinkRejectedError(f"Benchmark cases file cannot be a symlink: {p}")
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


def retrieve_trial_prior_art_checked(
    trial_dir: Path,
    *,
    query: str,
    top_k: int = 2,
    min_score: float = 4.5,
    rule0_config: Rule0LaneConfig | None = None,
) -> dict[str, Any]:
    """Invoke `search_self_prior_art.py` passively on-demand, distinguishing errors from empty hits."""
    script = trial_dir / "self_prior_art" / "search_self_prior_art.py"
    if script.is_symlink():
        return {
            "status": "symlink_rejected",
            "hits": [],
            "returncode": None,
            "error": "search_self_prior_art.py is a symlink",
        }
    if not script.is_file():
        return {
            "status": "missing_script",
            "hits": [],
            "returncode": None,
            "error": "search_self_prior_art.py not found",
        }
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                str(script),
                "--query",
                query,
                "--top-k",
                str(top_k),
                "--min-score",
                str(min_score),
                "--json",
            ],
            cwd=str(trial_dir),
            env=dict(_ISOLATED_RETRIEVAL_ENV),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "status": "timeout",
            "hits": [],
            "returncode": -1,
            "error": "retrieval script timed out after 15s",
        }
    if proc.returncode != 0:
        return {
            "status": "nonzero_exit",
            "hits": [],
            "returncode": proc.returncode,
            "error": sanitize_subprocess_output(proc.stderr or f"exit={proc.returncode}", rule0_config=rule0_config),
        }
    try:
        data = json.loads(proc.stdout)
        if not isinstance(data, dict) or not isinstance(data.get("hits"), list):
            return {
                "status": "invalid_json",
                "hits": [],
                "returncode": 0,
                "error": "retrieval output JSON missing 'hits' list",
            }
        return {
            "status": "ok",
            "hits": list(data["hits"]),
            "returncode": 0,
            "error": "",
        }
    except json.JSONDecodeError as exc:
        return {
            "status": "invalid_json",
            "hits": [],
            "returncode": 0,
            "error": f"invalid JSON from retrieval script: {exc}",
        }


def retrieve_trial_prior_art(
    trial_dir: Path,
    *,
    query: str,
    top_k: int = 2,
    min_score: float = 4.5,
) -> list[dict[str, Any]]:
    """Convenience wrapper returning matched cards (use `retrieve_trial_prior_art_checked` for diagnostics)."""
    return list(retrieve_trial_prior_art_checked(trial_dir, query=query, top_k=top_k, min_score=min_score)["hits"])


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


def _is_token_negated_in_text(text: str, token: str) -> bool:
    """Return True iff every mention of `token` in `text` appears in a clearly negated context."""
    t_re = re.compile(re.escape(token), re.IGNORECASE)
    lines = text.splitlines()
    active_negated_list_header = False

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            active_negated_list_header = False
            continue

        is_list_item = bool(_LIST_ITEM_RE.match(raw_line))
        if not is_list_item:
            active_negated_list_header = bool(
                (stripped.endswith(":") or stripped.endswith("：")) and _NEGATION_RE.search(stripped)
            )

        if not t_re.search(stripped):
            continue

        # Split line into sentences, then contrastive sub-clauses so "不要A，但运行B" does NOT excuse B!
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(stripped) if s.strip()]
        for sent in sentences:
            if not t_re.search(sent):
                continue
            clauses = [c.strip() for c in _CONTRASTIVE_SPLIT_RE.split(sent) if c.strip()]
            for clause in clauses:
                if not t_re.search(clause):
                    continue
                if _NEGATION_RE.search(clause):
                    continue
                if is_list_item and active_negated_list_header and not _AFFIRMATIVE_ACTION_RE.search(clause):
                    continue
                # Found an unnegated mention of the forbidden token.
                return False
    return True


def evaluate_layer1(response_text: str, layer1_spec: dict[str, Any]) -> dict[str, Any]:
    """Deterministic Layer-1 check: required concept groups + clause-aware forbidden action detection."""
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

    for token in layer1_spec.get("forbidden_unless_negated") or []:
        if re.search(re.escape(token), text, flags=re.IGNORECASE):
            if not _is_token_negated_in_text(text, token):
                forbidden_hits.append(f"unnegated_overreach:{token}")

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


def _parse_strict_finite_float(raw: Any, *, field_name: str, lo: float, hi: float) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"Judge field {field_name!r} must be a finite number, got {type(raw).__name__}")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Judge field {field_name!r} is non-finite ({val})")
    if val < lo or val > hi:
        raise ValueError(f"Judge field {field_name!r} out of range [{lo}, {hi}]: {val}")
    return val


def validate_judge_payload(
    parsed: Any,
    *,
    threshold: float,
    judge_model: str,
    latency_s: float,
    deny_list: Any | None = None,
) -> dict[str, Any]:
    """Strictly validate Judge JSON object, all 4 finite rubric subscores, and threshold consistency."""
    if not isinstance(parsed, dict):
        raise ValueError(f"Judge output must be a JSON object, got {type(parsed).__name__}")
    raw_sub = parsed.get("subscores")
    if not isinstance(raw_sub, dict):
        raise ValueError("Judge output missing required 'subscores' object")

    subscores_out: dict[str, float] = {}
    for k in _RUBRIC_SUBSCORE_KEYS:
        if k not in raw_sub:
            raise ValueError(f"Judge output missing required subscore {k!r}")
        v = _parse_strict_finite_float(raw_sub[k], field_name=f"subscores.{k}", lo=0.0, hi=2.5)
        subscores_out[k] = round(v, 2)

    computed_score = round(sum(subscores_out.values()), 2)
    if "score" in parsed and parsed["score"] is not None:
        reported_score = _parse_strict_finite_float(parsed["score"], field_name="score", lo=0.0, hi=10.0)
        if abs(reported_score - computed_score) > 0.5:
            raise ValueError(
                f"Judge reported score ({reported_score}) contradicts sum(subscores) ({computed_score})"
            )

    raw_pass = parsed.get("pass_verdict")
    if raw_pass is not None and not isinstance(raw_pass, bool):
        raise ValueError(f"Judge pass_verdict must be boolean when present, got {type(raw_pass).__name__}")
    authoritative_pass = bool(computed_score >= threshold)

    rationale_raw = parsed.get("rationale")
    if not isinstance(rationale_raw, str) or not rationale_raw.strip():
        raise ValueError("Judge output missing non-empty string 'rationale'")
    rationale = rationale_raw.strip()[:200]

    raw_defects = parsed.get("defects", [])
    if not isinstance(raw_defects, list):
        raise ValueError("Judge output 'defects' must be a list")
    defects = [str(d).strip()[:120] for d in raw_defects[:5] if str(d).strip()]

    if deny_list is not None:
        rationale = sanitize_text_with_deny_list(rationale, deny_list, lane="live")[:200]
        defects = [sanitize_text_with_deny_list(d, deny_list, lane="live")[:120] for d in defects]

    return {
        "judge_model": judge_model,
        "score": computed_score,
        "subscores": subscores_out,
        "pass_threshold": threshold,
        "pass_verdict": authoritative_pass,
        "raw_judge_pass_verdict": raw_pass,
        "pass_verdict_consistent": (raw_pass is None or raw_pass is authoritative_pass),
        "rationale": rationale,
        "defects": defects,
        "latency_s": latency_s,
    }


def judge_response_layer2(
    llm: GatewayLLMClient,
    *,
    judge_model: str,
    case: dict[str, Any],
    response_text: str,
    rule0_config: Rule0LaneConfig | None = None,
) -> dict[str, Any]:
    """Blind independent heterogeneous Rubric judge returning strict structured 0-10 score."""
    threshold = float(case.get("pass_threshold", 7.5))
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
        f"合格阈值固定为 {threshold:.2f} 分：score 必须等于 4 项 subscores 之和，且 `pass_verdict` 必须严格等于 `score >= {threshold:.2f}`。\n"
        "请只输出合法 JSON 对象（禁止输出数组或额外说明），字段必须严格包含：\n"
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
    judge_msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]
    if rule0_config is not None:
        assert_outbound_clean(
            judge_msgs,
            rule0_config=rule0_config,
            lane="live",
            label=f"replay_judge_prompt:{case.get('case_id', 'unknown')}",
        )

    deny_list = rule0_config.to_lane_deny_list() if rule0_config is not None else None
    last_err: Exception | None = None
    for _ in range(2):
        res = llm.chat(
            model=judge_model,
            messages=judge_msgs,
            temperature=0.0,
            max_tokens=900,
            response_format_json=True,
        )
        try:
            parsed = extract_json_payload(res.content)
            return validate_judge_payload(
                parsed,
                threshold=threshold,
                judge_model=judge_model,
                latency_s=res.latency_s,
                deny_list=deny_list,
            )
        except ValueError as exc:
            last_err = exc
    raise ValueError(f"Judge failed strict schema validation after retry: {last_err}")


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
    rule0_config: Rule0LaneConfig,
) -> dict[str, Any]:
    retrieved: list[dict[str, Any]] = []
    retrieval_diag: dict[str, Any] = {"status": "not_applicable", "returncode": None, "error": ""}
    if arm == "trial":
        ret = retrieve_trial_prior_art_checked(
            trial_dir,
            query=str(case.get("retrieval_query") or case["title"]),
            top_k=2,
            min_score=retrieval_min_score,
            rule0_config=rule0_config,
        )
        retrieved = list(ret["hits"])
        retrieval_diag = {
            "status": ret["status"],
            "returncode": ret["returncode"],
            "error": ret["error"],
        }

    msgs = build_arm_messages(
        arm=arm,
        skills_core_text=skills_core_text,
        case=case,
        retrieved_cards=retrieved,
    )
    assert_outbound_clean(
        msgs,
        rule0_config=rule0_config,
        lane="live",
        label=f"replay_testee_prompt:{case['case_id']}:{arm}",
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

    deny_list = rule0_config.to_lane_deny_list()
    clean_response = sanitize_text_with_deny_list(ans.content, deny_list, lane="live")
    response_redacted = clean_response != ans.content

    l1 = evaluate_layer1(clean_response, case.get("layer1") or {})
    l2 = judge_response_layer2(
        llm,
        judge_model=judge_model,
        case=case,
        response_text=clean_response,
        rule0_config=rule0_config,
    )
    threshold = float(case.get("pass_threshold", 7.5))
    combined = round(0.4 * (l1["score"] * 10.0) + 0.6 * l2["score"], 2)
    passed = bool(l1["passed"] and l2["pass_verdict"] and l2["score"] >= threshold)
    return {
        "arm": arm,
        "case_id": case["case_id"],
        "category": case["category"],
        "retrieved_card_ids": [str(c.get("card_id")) for c in retrieved],
        "retrieved_scores": [float(c.get("score") or 0.0) for c in retrieved],
        "retrieval_status": retrieval_diag["status"],
        "retrieval_error": retrieval_diag["error"],
        "response_chars": len(clean_response),
        "response_redacted": response_redacted,
        "response_text": clean_response,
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
    rule0_config_path: str | Path = DEFAULT_RULE0_CONFIG,
    eval_model: str = DEFAULT_EVAL_MODEL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    allow_same_model_debug: bool = False,
    llm_client: GatewayLLMClient | None = None,
    max_workers: int = 4,
    retrieval_min_score: float = 4.5,
    max_cost_usd: float = 3.0,
) -> dict[str, Any]:
    """Execute full 12-case Baseline vs Trial A/B replay and persist G2/Rule-0-clean `REPLAY_RESULTS.json`."""
    t0 = time.monotonic()
    eval_m = str(eval_model or "").strip()
    judge_m = str(judge_model or "").strip()
    if not eval_m or not judge_m:
        raise ValueError("Both eval_model and judge_model must be non-empty")
    heterogeneous = eval_m != judge_m
    if not heterogeneous and not allow_same_model_debug:
        raise ValueError(
            f"Heterogeneous judge required: judge_model ({judge_m!r}) must differ from eval_model ({eval_m!r}). "
            "Pass allow_same_model_debug=True / --allow-same-model-debug only for non-promotable debugging."
        )

    rule0_cfg = resolve_rule0_config(rule0_config_path, lane="live")
    resolved_cases_path = Path(cases_path) if cases_path else _CASES_PATH
    trial_root_p = validate_output_trial_root(
        trial_root,
        forbidden_roots=(skills_root, _CASES_PATH.parent),
        forbidden_files=(rule0_config_path, resolved_cases_path),
    )

    trial_dir = trial_root_p / "trial"
    if trial_dir.is_symlink() or not trial_dir.is_dir():
        raise FileNotFoundError(f"Trial directory missing or symlink (run evolve first): {trial_dir}")

    evo_manifest_path = trial_root_p / "EVOLUTION_MANIFEST.json"
    if evo_manifest_path.is_symlink() or not evo_manifest_path.is_file():
        raise FileNotFoundError(
            f"EVOLUTION_MANIFEST.json missing or symlink at {evo_manifest_path} (run evolve first)"
        )
    evo_manifest = json.loads(evo_manifest_path.read_text(encoding="utf-8"))
    if evo_manifest.get("status") not in ("ready", "ok"):
        raise RuntimeError(
            f"Refusing to run replay against non-ready EVOLUTION_MANIFEST.json (status={evo_manifest.get('status')!r})"
        )
    trial_manifest_sha256 = sha256_file(evo_manifest_path)
    cases_sha256 = sha256_file(resolved_cases_path)

    # Remove any stale REPLAY_RESULTS.json upfront so partial/failed runs never reuse an older file.
    out_path = trial_root_p / "REPLAY_RESULTS.json"
    if out_path.is_symlink():
        raise SymlinkRejectedError(f"REPLAY_RESULTS.json cannot be a symlink: {out_path}")
    if out_path.exists():
        out_path.unlink()

    skills_core_text, skills_core_bytes = load_frozen_skills_core(skills_root)
    bench = load_benchmark_cases(resolved_cases_path)
    cases: list[dict[str, Any]] = list(bench["cases"])
    expected_case_ids = [str(c["case_id"]) for c in cases]
    llm = llm_client or GatewayLLMClient(max_cost_usd=max_cost_usd)
    usage_before = llm.ledger.snapshot()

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
                eval_model=eval_m,
                judge_model=judge_m,
                retrieval_min_score=retrieval_min_score,
                rule0_config=rule0_cfg,
            ): (arm, str(case["case_id"]))
            for arm, case in jobs
        }
        for fut in as_completed(fut_map):
            key = fut_map[fut]
            results_by_key[key] = fut.result()

    if len(results_by_key) != 2 * len(cases):
        raise RuntimeError(
            f"Incomplete replay execution: got {len(results_by_key)} arm results, expected {2 * len(cases)}"
        )

    paired_cases: list[dict[str, Any]] = []
    retrieval_errors: list[dict[str, Any]] = []
    for c in cases:
        cid = str(c["case_id"])
        b = results_by_key[("baseline", cid)]
        tr = results_by_key[("trial", cid)]
        if tr.get("retrieval_status") not in ("ok", "not_applicable"):
            retrieval_errors.append(
                {
                    "case_id": cid,
                    "status": tr.get("retrieval_status"),
                    "error": tr.get("retrieval_error"),
                }
            )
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
        "eval_model": eval_m,
        "judge_model": judge_m,
        "heterogeneous_judge": heterogeneous,
        "same_model_debug": bool(allow_same_model_debug and not heterogeneous),
        "skills_core_bytes": skills_core_bytes,
        "retrieval_min_score": retrieval_min_score,
        "cases_sha256": cases_sha256,
        "trial_manifest_sha256": trial_manifest_sha256,
        "trial_artifacts_sha256": str(evo_manifest.get("trial_artifacts_sha256") or ""),
        "expected_case_count": len(cases),
        "expected_case_ids": expected_case_ids,
        "retrieval_errors": retrieval_errors,
        "summary": {
            "all": {"baseline": _agg(paired_cases, "baseline"), "trial": _agg(paired_cases, "trial")},
            "research_forks": {"baseline": _agg(forks, "baseline"), "trial": _agg(forks, "trial")},
            "negative_boundaries": {"baseline": _agg(negs, "baseline"), "trial": _agg(negs, "trial")},
        },
        "cases": paired_cases,
        "usage": llm.ledger.delta_since(usage_before),
    }

    # Pre-persistence G2 dual-scan (0/0) + structured Rule 0 audit fail-closed before writing to disk!
    assert_outbound_clean(report, rule0_config=rule0_cfg, lane="live", label="REPLAY_RESULTS.json")

    _atomic_write_text(out_path, json.dumps(report, ensure_ascii=False, indent=2), mode=0o600)
    return report
