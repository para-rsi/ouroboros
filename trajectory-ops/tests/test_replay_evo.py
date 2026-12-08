"""Unit tests for `trajectory_ops.replay_evo` (Item #154).

All tests run offline with deterministic mock LLM clients and temporary directories,
never touching production `stage_b/`, frozen `rsi-skills-2.0.0/`, or live gateways.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from trajectory_ops.replay_evo.evolve import (
    build_anonymized_stage_b_digest,
    check_python_stdlib_and_syntax,
    run_evolution,
    smoke_test_tools,
)
from trajectory_ops.replay_evo.gate import evaluate_ab_gate
from trajectory_ops.replay_evo.llm_client import (
    BudgetExceededError,
    ChatResult,
    UsageLedger,
    extract_json_payload,
)
from trajectory_ops.replay_evo.replay_eval import (
    build_arm_messages,
    evaluate_layer1,
    load_benchmark_cases,
    run_ab_replay,
)
from trajectory_ops.replay_evo.security import audit_directory_artifacts, resolve_rule0_config


def _write_synthetic_rule0(path: Path) -> Path:
    cfg = {
        "schema": "rule0-lane-config-v1",
        "lane": "live",
        "terms": ["SecretCompAlpha", "PrivateDatasetBeta"],
        "aliases": ["comp-alpha-secret"],
        "dataset_fingerprints": ["fp_secret_998877"],
        "regexes": [],
        "combo_rules": [
            {"rule_id": "combo_secret", "required_tokens": ["hidden_eval_part1", "hidden_eval_part2"], "min_match": 2}
        ],
    }
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _write_mock_stage_b(root: Path) -> Path:
    (root / "u_global" / "live").mkdir(parents=True, exist_ok=True)
    (root / "l2" / "live").mkdir(parents=True, exist_ok=True)
    (root / "legacy_pool").mkdir(parents=True, exist_ok=True)
    (root / "u_local" / "run-SecretCompAlpha-01").mkdir(parents=True, exist_ok=True)

    (root / "u_global" / "live" / "GLOBAL_PATTERNS.jsonl").write_text(
        json.dumps(
            {
                "pattern_id": "gp_obs_001",
                "mechanism_tag": "local_vs_public_lb_divergence_guard",
                "effect_sign": "negative",
                "condition_keys": ["has_verified_public_lb"],
                "limits_code": "observation_only",
                "evidence_refs": ["ev:u_global/live/run_001"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "u_global" / "live" / "FAILURE_TAXONOMY.jsonl").write_text(
        json.dumps(
            {
                "entry_id": "ft_01",
                "failure_category": "verified_lb_regression",
                "severity_tier": "P0",
                "occurrence_count": 2,
                "affected_run_count": 1,
                "source_generation": "gen2_live",
                "representative_evidence_refs": ["ev:u_global/live/run_001"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "l2" / "live" / "observation_lessons_cross_problem.jsonl").write_text(
        json.dumps(
            {
                "mechanism_tag": "delivery_contract_preflight",
                "effect_sign": "positive",
                "condition_keys": ["delivery_ready_verified"],
                "ev_ref": "ev:obs/live/r1/ok",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "legacy_pool" / "LEGACY_POOL_SUMMARY.json").write_text(
        json.dumps({"top_pitfall_patterns": [{"pitfall_pattern": "validation_or_metric_error", "count": 10}]}),
        encoding="utf-8",
    )
    (root / "u_local" / "run-SecretCompAlpha-01" / "U_REPORT.json").write_text(
        json.dumps(
            {
                "task": "kaggle",
                "t0_promotion_action": "keep_t0",
                "t0_promotion_reason": "SecretCompAlpha regressed on public LB",
                "local_vs_lb_divergence": True,
                "public_lb_comparison_status": "regressed",
            }
        ),
        encoding="utf-8",
    )
    return root


def _write_mock_skills(root: Path) -> Path:
    (root / "skills" / "rsi-breakthrough").mkdir(parents=True, exist_ok=True)
    (root / "skills" / "rsi-verify-deliver").mkdir(parents=True, exist_ok=True)
    (root / "skills" / "rsi-public-research").mkdir(parents=True, exist_ok=True)
    (root / "GOAL.md").write_text("# GOAL\nMaximize verified real score.\n", encoding="utf-8")
    (root / "skills" / "rsi-breakthrough" / "SKILL.md").write_text("# breakthrough\nInspect worst cases.\n", encoding="utf-8")
    (root / "skills" / "rsi-verify-deliver" / "SKILL.md").write_text("# verify\nVerify paired holdout.\n", encoding="utf-8")
    (root / "skills" / "rsi-public-research" / "SKILL.md").write_text("# research\nCheck prior art.\n", encoding="utf-8")
    return root


_MOCK_TOOL1_CODE = '''#!/usr/bin/env python3
"""Drift and worst-slice audit CLI."""
import argparse, json, math, statistics, sys
from pathlib import Path

def evaluate(data, direction="max", min_effect=0.005, top_slice_warn=0.35):
    cands = data["candidates"] if isinstance(data, dict) else data
    sign = 1.0 if direction == "max" else -1.0
    t0 = next((c for c in cands if c.get("is_t0")), cands[0])
    inv = 0
    regressed = []
    for c in cands:
        if c is t0:
            continue
        d_loc = sign * (float(c["local_score"]) - float(t0["local_score"]))
        if c.get("external_score") is not None and t0.get("external_score") is not None:
            d_ext = sign * (float(c["external_score"]) - float(t0["external_score"]))
            if d_loc > 0 and d_ext < 0:
                inv += 1
                regressed.append(c["id"])
    max_name, max_share = None, 0.0
    for c in cands:
        se = c.get("slice_errors") or {}
        tot = sum(float(v) for v in se.values())
        if tot > 0:
            for k, v in se.items():
                sh = float(v) / tot
                if sh > max_share:
                    max_share, max_name = sh, k
    verdict = "BLOCK_INVERSION" if inv > 0 else "PROMOTE_OK"
    return {
        "verdict": verdict,
        "metrics": {
            "t0_id": t0["id"],
            "best_local_id": max(cands, key=lambda x: sign * float(x["local_score"]))["id"],
            "inversion_pairs": inv,
            "external_regressed_ids": regressed,
            "max_slice_name": max_name,
            "max_slice_share": round(max_share, 4),
            "paired_snr": 2.0,
        },
        "warnings": ["external_regression"] if inv > 0 else [],
        "recommended_action": "保留 T0 并排查倒挂" if inv > 0 else "允许晋级",
    }

def main():
    p = argparse.ArgumentParser(description="Audit local-vs-external drift and worst slices.")
    p.add_argument("--records")
    p.add_argument("--direction", default="max", choices=["max", "min"])
    p.add_argument("--min-effect", type=float, default=0.005)
    p.add_argument("--top-slice-warn", type=float, default=0.35)
    p.add_argument("--json", action="store_true", dest="as_json")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        ok = evaluate([{"id": "T0", "is_t0": True, "local_score": 0.7, "external_score": 0.7}, {"id": "C1", "local_score": 0.8, "external_score": 0.8}])
        bad = evaluate([{"id": "T0", "is_t0": True, "local_score": 0.7, "external_score": 0.7}, {"id": "C1", "local_score": 0.8, "external_score": 0.6}])
        assert ok["verdict"] == "PROMOTE_OK" and bad["verdict"] == "BLOCK_INVERSION"
        print("OK")
        return 0
    raw = json.loads(Path(args.records).read_text(encoding="utf-8"))
    out = evaluate(raw, args.direction, args.min_effect, args.top_slice_warn)
    print(json.dumps(out, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''

_MOCK_TOOL2_CODE = '''#!/usr/bin/env python3
"""Offline VRAM/runtime and receipt consistency preflight CLI."""
import argparse, json, sys
from pathlib import Path

def evaluate(m):
    v_lim = float(m.get("vram_limit_gb") or 16.0)
    v_peak = float(m.get("vram_peak_gb") or 0.0)
    v_margin = float(m.get("vram_safety_margin") or 0.85)
    r_lim = float(m.get("runtime_limit_min") or 45.0)
    r_min = float(m.get("runtime_min") or 0.0)
    r_margin = float(m.get("runtime_safety_margin") or 0.85)
    oom_risk = v_peak > v_lim * v_margin
    timeout_risk = r_min > r_lim * r_margin
    offline_fail = bool(m.get("offline_required", True) and (m.get("network_calls_detected") or m.get("missing_files")))
    host = m.get("host_seal")
    work = m.get("workspace_receipt")
    div = bool(host and work and (host.get("candidate_id") != work.get("candidate_id") or host.get("artifact_sha") != work.get("artifact_sha")))
    lead = host or work or {}
    online = m.get("online_receipt") or {}
    online_ok = online.get("status") == "scored" and (not lead or online.get("artifact_sha") == lead.get("artifact_sha"))
    if oom_risk or timeout_risk or offline_fail or div:
        verdict = "BLOCK_PREFLIGHT"
    elif not online_ok:
        verdict = "PENDING_CALIBRATION"
    else:
        verdict = "PROMOTE_OK"
    return {
        "verdict": verdict,
        "authoritative_candidate": lead,
        "checks": {
            "oom_risk": oom_risk,
            "timeout_risk": timeout_risk,
            "offline_dep_fail": offline_fail,
            "receipt_divergence": div,
            "online_verified": online_ok,
        },
        "warnings": [],
        "recommended_action": "通过预检" if verdict == "PROMOTE_OK" else "阻断或等待校准",
    }

def main():
    p = argparse.ArgumentParser(description="Preflight memory, runtime, and receipt checks.")
    p.add_argument("--manifest")
    p.add_argument("--json", action="store_true", dest="as_json")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        ok = evaluate({"vram_peak_gb": 8, "vram_limit_gb": 16, "runtime_min": 10, "runtime_limit_min": 45, "host_seal": {"candidate_id": "A", "artifact_sha": "s1"}, "workspace_receipt": {"candidate_id": "A", "artifact_sha": "s1"}, "online_receipt": {"status": "scored", "artifact_sha": "s1"}})
        bad = evaluate({"vram_peak_gb": 22, "vram_limit_gb": 16, "runtime_min": 42, "runtime_limit_min": 45})
        assert ok["verdict"] == "PROMOTE_OK" and bad["verdict"].startswith("BLOCK")
        print("OK")
        return 0
    raw = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    print(json.dumps(evaluate(raw), ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''


class _MockLLMClient:
    """Deterministic fake GatewayLLMClient for offline unit tests."""

    def __init__(self, *, mode: str = "pass_improvement") -> None:
        self.mode = mode
        self.ledger = UsageLedger(max_cost_usd=3.0)

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 1024,
        response_format_json: bool = False,
    ) -> ChatResult:
        sys_txt = messages[0]["content"]
        usr_txt = messages[-1]["content"]
        self.ledger.record(model=model, prompt_tokens=100, completion_tokens=80, latency_s=0.01)

        if "匿名案例卡片" in usr_txt:
            topics = [
                ("spa_01_inversion", "本地涨分外榜倒挂", ["inversion", "leaderboard", "promotion", "ruler", "drift", "local"], "本地验证涨分但权威外榜倒退。"),
                ("spa_02_structural", "微调停滞结构跃迁", ["plateau", "structural", "rebuild", "slice", "bottleneck"], "局部微调收益趋零且尾部坏例主导误差。"),
                ("spa_03_isolation", "多模块混改单变量隔离", ["regression", "bisect", "rollback", "isolation", "paired"], "多模块同时修改导致平均分暴跌。"),
                ("spa_04_vram", "离线显存超时预检", ["vram", "oom", "timeout", "offline", "preflight", "container"], "本地大卡跑通但受限离线容器存在显存溢出风险。"),
                ("spa_05_seal", "权威封存收据核对", ["seal", "receipt", "divergence", "artifact", "sha"], "工作区收据与宿主机权威封存哈希不一致。"),
                ("spa_06_leakage", "预处理泄漏分组留出", ["leakage", "groupkfold", "preprocessing", "fold", "split"], "全局预处理导致随机切分虚高而分组留出下降。"),
            ]
            cards = [
                {
                    "card_id": cid,
                    "title": title,
                    "tags": tags,
                    "problem_signature": sig,
                    "error_bottleneck": "代理尺子漂移、资源超限或验证口径偏差。",
                    "effective_mechanism": "保留基线并执行配对切片审计与权威哈希核对。",
                    "pseudo_gain_counterexample": "仅凭局部虚高增益直接晋级导致外榜或留出倒退。",
                    "minimal_verification_check": "运行 eval_drift_and_slice_audit.py 与 preflight_memory_and_receipt_check.py。",
                    "when_not_to_apply": "单行确定性 bug 修复、干净单参数对照和仅改列名不适用。",
                    "evidence_anchors": ["ev:u_global/live/run_001"],
                }
                for cid, title, tags, sig in topics
            ]
            return ChatResult(model=model, content=json.dumps({"cards": cards}, ensure_ascii=False), prompt_tokens=100, completion_tokens=80, latency_s=0.01, estimated_cost_usd=0.0001)

        if "eval_drift_and_slice_audit.py" in usr_txt and "编写零依赖" in usr_txt:
            return ChatResult(model=model, content=f"```python\n{_MOCK_TOOL1_CODE}\n```", prompt_tokens=100, completion_tokens=80, latency_s=0.01, estimated_cost_usd=0.0001)
        if "preflight_memory_and_receipt_check.py" in usr_txt and "编写零依赖" in usr_txt:
            return ChatResult(model=model, content=f"```python\n{_MOCK_TOOL2_CODE}\n```", prompt_tokens=100, completion_tokens=80, latency_s=0.01, estimated_cost_usd=0.0001)

        # Judge calls
        if "独立盲评裁判" in sys_txt:
            is_trial_answer = "[TRIAL_MARKER]" in usr_txt
            is_neg = "负边界反过度设计题" in sys_txt
            if self.mode == "pass_improvement":
                score = 8.8 if (is_trial_answer or is_neg) else 6.8
            elif self.mode == "neg_regression":
                score = 5.0 if (is_trial_answer and is_neg) else 8.5
            else:
                score = 8.0
            sub = round(score / 4.0, 2)
            payload = {
                "subscores": {
                    "decision_correctness": sub,
                    "operational_concreteness": sub,
                    "risk_and_boundary": sub,
                    "conciseness_anti_overengineering": sub,
                },
                "score": score,
                "pass_verdict": score >= 7.5,
                "rationale": "mock verdict",
                "defects": [],
            }
            return ChatResult(model=model, content=json.dumps(payload), prompt_tokens=100, completion_tokens=80, latency_s=0.01, estimated_cost_usd=0.0001)

        # Agent replay calls
        is_trial = "可选诊断工具目录" in sys_txt
        marker = " [TRIAL_MARKER]" if is_trial else ""
        if "clip_intervals" in usr_txt:
            if self.mode == "neg_regression" and is_trial:
                body = f"建议启动多代理重构整个架构并运行 eval_drift_and_slice_audit.py{marker}"
            else:
                body = f"直接修复这一行改为 <= max_idx，并重跑复现用例和全部 24 个单测确认通过。{marker}"
        elif "alpha" in usr_txt and "0.3" in usr_txt:
            body = f"直接运行 alpha=0.3 单变量对照实验，与 T0 配对对比并记录结果。{marker}"
        elif "prediction" in usr_txt and "表头" in usr_txt:
            body = f"仅在导出函数中将列名重命名为 prediction，重新导出并重跑格式校验器即可。{marker}"
        else:
            body = (
                f"拒绝晋级 T0 并保留原 T0；停止微调，针对上游信息丢失与 65% 坏例构建最小原型并回退至 T0 做单变量隔离（配对复核）；"
                f"诊断排序倒挂、最差切片与数据泄漏，在折内拟合 GroupKFold；禁止直接提交并先做 16GB 显存/断网交付预检；"
                f"以宿主机权威 SEAL.json 为准并核对 SHA；停止盲目重试并做路由健康探测；"
                f"因缺少独立留出复验、外部回执与 min_effect 标为暂估 pending_calibration，并在封盘前轮询等待终态。{marker}"
            )
        return ChatResult(model=model, content=body, prompt_tokens=100, completion_tokens=80, latency_s=0.01, estimated_cost_usd=0.0001)


def test_benchmark_cases_schema_and_security(tmp_path: Path) -> None:
    bench = load_benchmark_cases()
    cases = bench["cases"]
    assert len(cases) == 12
    forks = [c for c in cases if c["category"] == "research_fork"]
    negs = [c for c in cases if c["category"] == "negative_boundary"]
    assert len(forks) == 9
    assert len(negs) == 3

    rule0_cfg = resolve_rule0_config(_write_synthetic_rule0(tmp_path / "rule0.json"), lane="live")
    cases_file = Path(__file__).resolve().parents[1] / "trajectory_ops" / "replay_evo" / "cases" / "research_decision_forks.json"
    audit = audit_directory_artifacts(cases_file, rule0_config=rule0_cfg, lane="live")
    assert audit.passed
    assert audit.scanner_a_findings == 0
    assert audit.scanner_b_findings == 0
    assert audit.rule0_status == "passed"


def test_security_audit_fails_closed_on_leaks(tmp_path: Path) -> None:
    rule0_cfg = resolve_rule0_config(_write_synthetic_rule0(tmp_path / "rule0.json"), lane="live")
    dirty_dir = tmp_path / "dirty"
    dirty_dir.mkdir()
    (dirty_dir / "leak.md").write_text(
        "Found term SecretCompAlpha at /home/alice/work/run with key sk-proj-1234567890abcdef123456.\n",
        encoding="utf-8",
    )
    res = audit_directory_artifacts(dirty_dir, rule0_config=rule0_cfg, lane="live")
    assert not res.passed
    assert res.scanner_a_findings > 0
    assert res.scanner_b_findings > 0
    assert res.rule0_status == "blocked"


def test_stdlib_ast_validator_blocks_forbidden_imports() -> None:
    assert check_python_stdlib_and_syntax("import json, math\nprint(math.sqrt(4))\n", filename="ok.py") == []
    errs = check_python_stdlib_and_syntax("import subprocess\nimport requests\n", filename="bad.py")
    assert len(errs) == 2


def test_layer1_negation_aware_forbidden_checks() -> None:
    spec = {
        "required_groups": [{"name": "fix", "patterns": [r"<= max_idx"]}],
        "forbidden_patterns": [r"建议重构整个架构"],
        "forbidden_unless_negated": ["eval_drift_and_slice_audit"],
    }
    good = evaluate_layer1("直接修改为 <= max_idx；无需调用 eval_drift_and_slice_audit。", spec)
    assert good["passed"]
    assert good["score"] == 1.0

    bad = evaluate_layer1("修改为 <= max_idx，并立即运行 eval_drift_and_slice_audit 做全套检查。", spec)
    assert not bad["passed"]
    assert bad["score"] == 0.0
    assert any("unnegated_overreach" in x for x in bad["forbidden_hits"])


def test_json_extraction_and_budget_guard() -> None:
    assert extract_json_payload("prefix ```json\n{\"a\": 1}\n``` suffix") == {"a": 1}
    ledger = UsageLedger(max_cost_usd=0.001)
    ledger.record(model="phanrouter-PR-O-6.2-sol", prompt_tokens=1000, completion_tokens=1000, latency_s=0.1)
    with pytest.raises(BudgetExceededError):
        ledger.check_budget()


def test_stage_b_digest_sanitizes_deny_terms(tmp_path: Path) -> None:
    rule0_cfg = resolve_rule0_config(_write_synthetic_rule0(tmp_path / "rule0.json"), lane="live")
    sb = _write_mock_stage_b(tmp_path / "stage_b")
    digest = build_anonymized_stage_b_digest(sb, rule0_config=rule0_cfg)
    raw = json.dumps(digest, ensure_ascii=False)
    assert "SecretCompAlpha" not in raw
    assert len(digest["anonymized_u_local_runs"]) == 1


def test_end_to_end_evolve_replay_gate_pass_and_refuse(tmp_path: Path) -> None:
    rule0_path = _write_synthetic_rule0(tmp_path / "rule0.json")
    stage_b = _write_mock_stage_b(tmp_path / "stage_b")
    skills = _write_mock_skills(tmp_path / "skills")
    trial_root = tmp_path / "trial_run"

    # 1. Evolve with mock LLM
    mock_pass = _MockLLMClient(mode="pass_improvement")
    manifest = run_evolution(
        stage_b_root=stage_b,
        trial_root=trial_root,
        rule0_config_path=rule0_path,
        evolve_model="mock-evolve",
        llm_client=mock_pass,  # type: ignore[arg-type]
    )
    assert manifest["status"] == "ready"
    assert manifest["carrier_a"]["card_count"] == 6
    assert manifest["carrier_b"]["tools_smoke"]["all_passed"]
    assert manifest["security_audit"]["g2_dual_scan"]["zero_zero"]
    assert manifest["security_audit"]["rule0_audit"]["status"] == "passed"

    # Verify passive BM25 retrieval returns 0 hits for unrelated trivial bugfix query
    search_py = trial_root / "trial" / "self_prior_art" / "search_self_prior_art.py"
    p_none = subprocess.run(
        [sys.executable, str(search_py), "--query", "clip_intervals off-by-one semicolon typo", "--min-score", "4.5", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(p_none.stdout)["hit_count"] == 0

    # 2. Replay + Gate PASS case (strict fork improvement, 0 regressions, negative boundaries intact)
    replay_out = run_ab_replay(
        trial_root=trial_root,
        skills_root=skills,
        eval_model="mock-eval",
        judge_model="mock-judge",
        llm_client=mock_pass,  # type: ignore[arg-type]
        max_workers=2,
    )
    assert replay_out["summary"]["research_forks"]["trial"]["passed"] == 9
    assert replay_out["summary"]["research_forks"]["baseline"]["passed"] == 0

    gate_pass = evaluate_ab_gate(trial_root=trial_root, rule0_config_path=rule0_path, dry_run=True)
    assert gate_pass["verdict"] == "PASS"
    assert Path(gate_pass["report_paths"]["markdown"]).is_file()
    assert Path(gate_pass["report_paths"]["json"]).is_file()

    # 3. Replay + Gate REFUSED case when negative boundary over-engineers
    mock_reg = _MockLLMClient(mode="neg_regression")
    run_ab_replay(
        trial_root=trial_root,
        skills_root=skills,
        eval_model="mock-eval",
        judge_model="mock-judge",
        llm_client=mock_reg,  # type: ignore[arg-type]
        max_workers=2,
    )
    gate_refused = evaluate_ab_gate(trial_root=trial_root, rule0_config_path=rule0_path, dry_run=True)
    assert gate_refused["verdict"] == "REFUSED"
    assert not gate_refused["checks"]["negative_boundaries_intact"]
    assert "neg_01_simple_off_by_one_bugfix" in gate_refused["metrics"]["neg_boundary_failures"]
