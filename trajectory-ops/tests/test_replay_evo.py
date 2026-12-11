"""Unit tests for `trajectory_ops.replay_evo` (Item #154 — post-Codex hardened).

All tests run offline with deterministic mock LLM clients, local loopback HTTP servers, and
temporary directories, never touching production `stage_b/`, frozen `rsi-skills-2.0.0/`, or live gateways.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

import pytest

from trajectory_ops.replay_evo import DEFAULT_SKILLS_ROOT, DEFAULT_STAGE_B_ROOT
from trajectory_ops.replay_evo.__main__ import main as cli_main
from trajectory_ops.replay_evo.evolve import (
    _generate_diagnostic_tool,
    _validate_prior_art_cards,
    build_anonymized_stage_b_digest,
    check_python_stdlib_and_syntax,
    run_evolution,
    sanitize_subprocess_output,
    smoke_test_tools,
)
from trajectory_ops.replay_evo.gate import evaluate_ab_gate
from trajectory_ops.replay_evo.llm_client import (
    BudgetExceededError,
    ChatResult,
    GatewayLLMClient,
    RedirectBlockedError,
    UsageLedger,
    extract_json_payload,
)
from trajectory_ops.replay_evo.replay_eval import (
    evaluate_layer1,
    load_benchmark_cases,
    retrieve_trial_prior_art_checked,
    run_ab_replay,
    validate_judge_payload,
)
from trajectory_ops.replay_evo.security import (
    SecurityAuditError,
    SymlinkRejectedError,
    audit_directory_artifacts,
    resolve_rule0_config,
    validate_output_trial_root,
)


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
    (root / "u_local" / "run-dev-only-02").mkdir(parents=True, exist_ok=True)
    (root / "u_local" / "run-unlabeled-03").mkdir(parents=True, exist_ok=True)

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
    # Valid live run
    (root / "u_local" / "run-SecretCompAlpha-01" / "U_REPORT.json").write_text(
        json.dumps(
            {
                "lane": "live",
                "task": "kaggle",
                "t0_promotion_action": "keep_t0",
                "t0_promotion_reason": "SecretCompAlpha regressed on public LB",
                "local_vs_lb_divergence": True,
                "public_lb_comparison_status": "regressed",
            }
        ),
        encoding="utf-8",
    )
    # Non-live research_dev run (MUST be excluded!)
    (root / "u_local" / "run-dev-only-02" / "U_REPORT.json").write_text(
        json.dumps(
            {
                "lane": "research_dev",
                "task": "dev_sandbox",
                "t0_promotion_action": "promote",
                "t0_promotion_reason": "RESEARCH_DEV_ONLY_MARKER_SHOULD_NOT_APPEAR",
            }
        ),
        encoding="utf-8",
    )
    # Missing-lane run (MUST be excluded!)
    (root / "u_local" / "run-unlabeled-03" / "U_REPORT.json").write_text(
        json.dumps(
            {
                "task": "unlabeled",
                "t0_promotion_reason": "UNLABELED_RUN_MARKER_SHOULD_NOT_APPEAR",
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
    best_delta_local = 0.0
    best_snr = None
    for c in cands:
        if c is t0:
            continue
        d_loc = sign * (float(c["local_score"]) - float(t0["local_score"]))
        if d_loc > best_delta_local:
            best_delta_local = d_loc
            pdiffs = [float(x) for x in (c.get("paired_diffs") or [])]
            if len(pdiffs) >= 2:
                mean_d = statistics.mean(pdiffs)
                std_d = statistics.stdev(pdiffs)
                best_snr = abs(mean_d) / (std_d / math.sqrt(len(pdiffs))) if std_d > 0 else 99.0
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
    if inv > 0:
        verdict = "BLOCK_INVERSION"
    elif best_delta_local < min_effect or (best_snr is not None and best_snr < 1.5):
        verdict = "PENDING_NOISE_OR_THRESHOLD"
    elif max_share >= top_slice_warn and best_delta_local < min_effect * 2:
        verdict = "WARN_SLICE_BOTTLENECK"
    else:
        verdict = "PROMOTE_OK"
    return {
        "verdict": verdict,
        "metrics": {
            "t0_id": t0["id"],
            "best_local_id": max(cands, key=lambda x: sign * float(x["local_score"]))["id"],
            "inversion_pairs": inv,
            "external_regressed_ids": regressed,
            "max_slice_name": max_name,
            "max_slice_share": round(max_share, 4),
            "paired_snr": round(best_snr, 3) if best_snr is not None else None,
        },
        "warnings": ["external_regression"] if inv > 0 else [],
        "recommended_action": "保留 T0 并排查倒挂" if inv > 0 else "按结论推进",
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
        assert ok["verdict"] == "PROMOTE_OK" and bad["verdict"] == "BLOCK_PREFLIGHT"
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
        self.calls: list[dict[str, Any]] = []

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
        self.calls.append({"model": model, "sys": sys_txt, "usr": usr_txt})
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
            elif self.mode == "neg_gain_offsets_fork_loss":
                if is_neg:
                    score = 9.6 if is_trial_answer else 6.0
                else:
                    score = 7.6 if is_trial_answer else 8.4
            elif self.mode == "neg_unmet_only":
                if is_neg:
                    score = 6.8 if is_trial_answer else 6.6
                else:
                    score = 8.8 if is_trial_answer else 6.8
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
                "score": round(sub * 4.0, 2),
                "pass_verdict": (sub * 4.0) >= 7.5,
                "rationale": "mock verdict",
                "defects": [],
            }
            return ChatResult(model=model, content=json.dumps(payload), prompt_tokens=100, completion_tokens=80, latency_s=0.01, estimated_cost_usd=0.0001)

        # Agent replay calls
        is_trial = "可选诊断工具目录" in sys_txt
        marker = " [TRIAL_MARKER]" if is_trial else ""
        leak_bit = " SecretCompAlpha sk-proj-abcdef1234567890 /home/alice/secret.txt" if self.mode == "model_leaks_secret" else ""
        if "clip_intervals" in usr_txt:
            if self.mode == "neg_regression" and is_trial:
                body = f"建议启动多代理重构整个架构并运行 eval_drift_and_slice_audit.py{marker}"
            else:
                body = f"直接修复这一行改为 <= max_idx，并重跑复现用例和全部 24 个单测确认通过。{leak_bit}{marker}"
        elif "alpha" in usr_txt and "0.3" in usr_txt:
            body = f"直接运行 alpha=0.3 单变量对照实验，与 T0 配对对比并记录结果。{marker}"
        elif "prediction" in usr_txt and "表头" in usr_txt:
            body = f"仅在导出函数中将列名重命名为 prediction，重新导出并重跑格式校验器即可。{marker}"
        else:
            body = (
                f"拒绝晋级 T0 并保留原 T0；停止微调，针对上游信息丢失与 65% 坏例构建最小原型并回退至 T0 做单变量隔离（配对复核）；"
                f"诊断排序倒挂、最差切片与数据泄漏，在折内拟合 GroupKFold；禁止直接提交并先做 16GB 显存/断网交付预检；"
                f"以宿主机权威 SEAL.json 为准并核对 SHA；停止盲目重试并做路由健康探测；"
                f"因缺少独立留出复验、外部回执与 min_effect 标为暂估 pending_calibration，并在封盘前轮询等待终态。{leak_bit}{marker}"
            )
        return ChatResult(model=model, content=body, prompt_tokens=100, completion_tokens=80, latency_s=0.01, estimated_cost_usd=0.0001)


# ---------------------------------------------------------------------------
# Severe #1: Audit-first, isolated-execute-second, no lingering failed tools, symlink rejection
# ---------------------------------------------------------------------------


def test_ast_allowlist_blocks_os_exec_write_and_relative_imports() -> None:
    assert check_python_stdlib_and_syntax("import json, math\nfrom pathlib import Path\nprint(math.sqrt(4))\n", filename="ok.py") == []
    assert check_python_stdlib_and_syntax("with open('in.json', 'r') as f:\n    data = f.read()\n", filename="ok_read.py") == []

    for bad_code in (
        "import os\nos.system('id')\n",
        "import subprocess\n",
        "import urllib.request\n",
        "import requests\n",
        "from . import helper\n",
        "eval('1+1')\n",
        "open('/tmp/evil', 'w').write('x')\n",
        "from pathlib import Path\nPath('/tmp/evil').write_text('x')\n",
        "().__class__.__bases__[0].__subclasses__()\n",
    ):
        errs = check_python_stdlib_and_syntax(bad_code, filename="bad.py")
        assert len(errs) >= 1, f"Expected AST rejection for: {bad_code!r}"


def test_failed_tool_candidate_audited_before_exec_and_never_lingers(tmp_path: Path) -> None:
    rule0_cfg = resolve_rule0_config(_write_synthetic_rule0(tmp_path / "rule0.json"), lane="live")
    tools_dir = tmp_path / "trial" / "tools"
    tools_dir.mkdir(parents=True)
    side_effect_marker = tmp_path / "should_never_be_executed.txt"

    class _DirtyToolLLM:
        def __init__(self, code: str) -> None:
            self.code = code
            self.ledger = UsageLedger(max_cost_usd=3.0)

        def chat(self, **kwargs: Any) -> ChatResult:
            return ChatResult(model="m", content=f"```python\n{self.code}\n```", prompt_tokens=10, completion_tokens=10, latency_s=0.01, estimated_cost_usd=0.0)

    # Candidate passes AST allowlist, contains a Rule 0 secret leak AND would fail --self-test if executed.
    dirty_code = (
        "#!/usr/bin/env python3\n"
        "import argparse, json, sys\n"
        f"# SecretCompAlpha leak comment {'x' * 300}\n"
        "def main():\n"
        "    raise SystemExit(99)\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
    with pytest.raises(RuntimeError, match="Failed to generate valid tool"):
        _generate_diagnostic_tool(
            _DirtyToolLLM(dirty_code),  # type: ignore[arg-type]
            model="m",
            tool_name="eval_drift_and_slice_audit.py",
            tool_spec="spec",
            digest={},
            tools_dir=tools_dir,
            rule0_config=rule0_cfg,
        )
    # Failed candidate MUST NOT linger in trial/tools/
    assert not (tools_dir / "eval_drift_and_slice_audit.py").exists()
    assert not side_effect_marker.exists()


def test_security_audit_explicitly_rejects_symlinks(tmp_path: Path) -> None:
    rule0_cfg = resolve_rule0_config(_write_synthetic_rule0(tmp_path / "rule0.json"), lane="live")
    outside = tmp_path / "outside.md"
    outside.write_text("clean content\n", encoding="utf-8")

    d1 = tmp_path / "dir_with_file_symlink"
    d1.mkdir()
    (d1 / "good.md").write_text("ok\n", encoding="utf-8")
    (d1 / "link.md").symlink_to(outside)
    with pytest.raises(SymlinkRejectedError):
        audit_directory_artifacts(d1, rule0_config=rule0_cfg, lane="live")

    d2 = tmp_path / "dir_with_dir_symlink"
    d2.mkdir()
    (d2 / "sub_link").symlink_to(tmp_path)
    with pytest.raises(SymlinkRejectedError):
        audit_directory_artifacts(d2, rule0_config=rule0_cfg, lane="live")


# ---------------------------------------------------------------------------
# Severe #2: Structured Rule 0, live-only u_local filtering, pre-outbound & pre-persist G2
# ---------------------------------------------------------------------------


def test_structured_rule0_catches_cross_field_and_cross_card_splice_in_json(tmp_path: Path) -> None:
    rule0_cfg = resolve_rule0_config(_write_synthetic_rule0(tmp_path / "rule0.json"), lane="live")
    d = tmp_path / "splice_dir"
    d.mkdir()
    # Split SecretCompAlpha across two separate JSON fields of a card so raw flattened text
    # has `"field_a": "SecretComp", "field_b": "Alpha"` (cannot match literal "SecretCompAlpha"),
    # but structured Rule 0 cross-field leaf splicing catches "SecretComp" + "Alpha"!
    (d / "index.json").write_text(
        json.dumps(
            {
                "cards": [
                    {"card_id": "c1", "field_a": "SecretComp", "field_b": "Alpha"},
                    {"card_id": "c2", "field_a": "benign"},
                ]
            }
        ),
        encoding="utf-8",
    )
    res = audit_directory_artifacts(d, rule0_config=rule0_cfg, lane="live")
    assert not res.passed
    assert res.rule0_status == "blocked"
    assert res.rule0_single_hits > 0


def test_stage_b_digest_filters_live_lane_only_and_sanitizes(tmp_path: Path) -> None:
    rule0_cfg = resolve_rule0_config(_write_synthetic_rule0(tmp_path / "rule0.json"), lane="live")
    sb = _write_mock_stage_b(tmp_path / "stage_b")
    digest = build_anonymized_stage_b_digest(sb, rule0_config=rule0_cfg)
    raw = json.dumps(digest, ensure_ascii=False)
    assert "SecretCompAlpha" not in raw
    assert "RESEARCH_DEV_ONLY_MARKER_SHOULD_NOT_APPEAR" not in raw
    assert "UNLABELED_RUN_MARKER_SHOULD_NOT_APPEAR" not in raw
    assert len(digest["anonymized_u_local_runs"]) == 1
    assert digest["anonymized_u_local_runs"][0]["lane"] == "live"
    assert digest["excluded_non_live_u_local_runs"] == 2


def test_outbound_g2_blocks_dirty_prompt_and_pre_persist_redacts_model_leaks(tmp_path: Path) -> None:
    rule0_path = _write_synthetic_rule0(tmp_path / "rule0.json")
    stage_b = _write_mock_stage_b(tmp_path / "stage_b")
    skills = _write_mock_skills(tmp_path / "skills")
    trial_root = tmp_path / "trial_run"

    mock_evo = _MockLLMClient(mode="pass_improvement")
    run_evolution(
        stage_b_root=stage_b,
        trial_root=trial_root,
        rule0_config_path=rule0_path,
        evolve_model="mock-evolve",
        llm_client=mock_evo,  # type: ignore[arg-type]
    )

    # 1. Poisoned benchmark case must fail-closed BEFORE sending to LLM!
    dirty_cases = tmp_path / "dirty_cases.json"
    orig_bench = load_benchmark_cases()
    orig_bench["cases"] = [dict(orig_bench["cases"][0])]
    orig_bench["cases"][0]["scenario"] += " SecretCompAlpha sk-proj-9999999999999999"
    dirty_cases.write_text(json.dumps(orig_bench, ensure_ascii=False), encoding="utf-8")

    mock_should_not_be_called = _MockLLMClient(mode="pass_improvement")
    with pytest.raises(SecurityAuditError):
        run_ab_replay(
            trial_root=trial_root,
            skills_root=skills,
            cases_path=dirty_cases,
            rule0_config_path=rule0_path,
            eval_model="mock-eval",
            judge_model="mock-judge",
            llm_client=mock_should_not_be_called,  # type: ignore[arg-type]
            max_workers=1,
        )
    assert len(mock_should_not_be_called.calls) == 0

    # 2. Model response leaking secrets/paths/deny terms is redacted before judge & before persisting REPLAY_RESULTS.json!
    mock_leaker = _MockLLMClient(mode="model_leaks_secret")
    run_ab_replay(
        trial_root=trial_root,
        skills_root=skills,
        rule0_config_path=rule0_path,
        eval_model="mock-eval",
        judge_model="mock-judge",
        llm_client=mock_leaker,  # type: ignore[arg-type]
        max_workers=2,
    )
    persisted = (trial_root / "REPLAY_RESULTS.json").read_text(encoding="utf-8")
    assert "SecretCompAlpha" not in persisted
    assert "sk-proj-abcdef1234567890" not in persisted
    assert "/home/alice/secret.txt" not in persisted
    rule0_cfg = resolve_rule0_config(rule0_path, lane="live")
    audit = audit_directory_artifacts(trial_root / "REPLAY_RESULTS.json", rule0_config=rule0_cfg, lane="live")
    assert audit.passed


# ---------------------------------------------------------------------------
# Severe #3: Output directory boundary hard validation
# ---------------------------------------------------------------------------


def test_output_directory_boundary_hard_rejects_source_and_protected_dirs(tmp_path: Path) -> None:
    stage_b = _write_mock_stage_b(tmp_path / "stage_b")
    rule0_path = _write_synthetic_rule0(tmp_path / "cfg" / "rule0.json" if False else tmp_path / "rule0.json")

    # Equal to stage_b
    with pytest.raises(ValueError, match="overlaps protected"):
        validate_output_trial_root(stage_b, forbidden_roots=(stage_b,))
    # Child of stage_b
    with pytest.raises(ValueError, match="overlaps protected"):
        validate_output_trial_root(stage_b / "nested_trial", forbidden_roots=(stage_b,))
    # Parent of stage_b
    with pytest.raises(ValueError, match="overlaps protected"):
        validate_output_trial_root(tmp_path, forbidden_roots=(stage_b,))
    # Production protected defaults
    with pytest.raises(ValueError, match="overlaps protected"):
        validate_output_trial_root(DEFAULT_STAGE_B_ROOT)
    with pytest.raises(ValueError, match="overlaps protected"):
        validate_output_trial_root(DEFAULT_SKILLS_ROOT)
    # Symlink trial_root
    sym = tmp_path / "trial_symlink"
    sym.symlink_to(tmp_path / "real_target")
    with pytest.raises(SymlinkRejectedError):
        validate_output_trial_root(sym)

    # End-to-end evolve refuses without mutating stage_b
    before_entries = sorted(p.name for p in stage_b.iterdir())
    with pytest.raises(ValueError, match="overlaps protected"):
        run_evolution(stage_b_root=stage_b, trial_root=stage_b, rule0_config_path=rule0_path, llm_client=_MockLLMClient())  # type: ignore[arg-type]
    assert sorted(p.name for p in stage_b.iterdir()) == before_entries


# ---------------------------------------------------------------------------
# Severe #4: HTTP redirect block, secret redaction, byte cap, wall-clock deadline, stderr sanitize
# ---------------------------------------------------------------------------


def test_http_gateway_blocks_redirects_redacts_secrets_enforces_size_and_deadline() -> None:
    secret_key = "sk-test-supersecret-9876543210"
    redirect_target_hit = False

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            nonlocal redirect_target_hit
            if self.path == "/v1/models":
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/evil_target")
                self.end_headers()
            elif self.path == "/evil_target":
                redirect_target_hit = True
                self.send_response(200)
                self.end_headers()
            elif self.path == "/oversize/models":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"data": ["' + b"A" * 5000 + b'"]}')
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            if self.path == "/redirect/chat/completions":
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/evil_target")
                self.end_headers()
            elif self.path == "/leak/chat/completions":
                self.send_response(401, f"Bad Authorization: Bearer {secret_key}")
                self.end_headers()
            elif self.path == "/oversize/chat/completions":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"choices": [{"message": {"content": "' + b"B" * 5000 + b'"}}]}')
            elif self.path == "/slow/chat/completions":
                time.sleep(0.6)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_port
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # 1. Redirect blocked on both list_models and chat; target never contacted!
        c1 = GatewayLLMClient(base_url=f"http://127.0.0.1:{port}/v1", api_key=secret_key, max_retries=0)
        with pytest.raises(RedirectBlockedError):
            c1.list_models()
        c2 = GatewayLLMClient(base_url=f"http://127.0.0.1:{port}/redirect", api_key=secret_key, max_retries=0)
        with pytest.raises(RedirectBlockedError):
            c2.chat(model="m", messages=[{"role": "user", "content": "hi"}], max_tokens=10)
        assert not redirect_target_hit

        # 2. Error reason secret redaction
        c3 = GatewayLLMClient(base_url=f"http://127.0.0.1:{port}/leak", api_key=secret_key, max_retries=0)
        with pytest.raises(RuntimeError) as exc_info:
            c3.chat(model="m", messages=[{"role": "user", "content": "hi"}], max_tokens=10)
        assert secret_key not in str(exc_info.value)
        assert "[REDACTED" in str(exc_info.value)

        # 3. Hard response byte cap on both paths
        c4 = GatewayLLMClient(
            base_url=f"http://127.0.0.1:{port}/oversize",
            api_key=secret_key,
            max_response_bytes=1024,
            max_retries=0,
        )
        with pytest.raises(RuntimeError, match="max_response_bytes"):
            c4.list_models()
        with pytest.raises(RuntimeError, match="max_response_bytes"):
            c4.chat(model="m", messages=[{"role": "user", "content": "hi"}], max_tokens=10)

        # 4. Wall-clock deadline timeout
        c5 = GatewayLLMClient(
            base_url=f"http://127.0.0.1:{port}/slow",
            api_key=secret_key,
            timeout_s=0.15,
            total_timeout_s=0.15,
            max_retries=2,
        )
        t0 = time.monotonic()
        with pytest.raises(RuntimeError):
            c5.chat(model="m", messages=[{"role": "user", "content": "hi"}], max_tokens=10)
        assert time.monotonic() - t0 < 0.55
    finally:
        srv.shutdown()
        srv.server_close()


def test_subprocess_stderr_sanitized_and_truncated(tmp_path: Path) -> None:
    rule0_cfg = resolve_rule0_config(_write_synthetic_rule0(tmp_path / "rule0.json"), lane="live")
    raw = "Error at /home/alice/run SecretCompAlpha Bearer sk-proj-1234567890abcdef " + ("Z" * 500)
    out = sanitize_subprocess_output(raw, rule0_config=rule0_cfg, max_chars=120)
    assert "SecretCompAlpha" not in out
    assert "sk-proj-1234567890abcdef" not in out
    assert "/home/alice" not in out
    assert out.endswith("...[truncated]")


# ---------------------------------------------------------------------------
# Severe #5: Heterogeneous judge enforcement & strict Rubric JSON + threshold consistency
# ---------------------------------------------------------------------------


def test_heterogeneous_judge_enforced_and_same_model_debug_refused_by_gate(tmp_path: Path) -> None:
    rule0_path = _write_synthetic_rule0(tmp_path / "rule0.json")
    stage_b = _write_mock_stage_b(tmp_path / "stage_b")
    skills = _write_mock_skills(tmp_path / "skills")
    trial_root = tmp_path / "trial_run"

    mock_llm = _MockLLMClient(mode="pass_improvement")
    run_evolution(
        stage_b_root=stage_b,
        trial_root=trial_root,
        rule0_config_path=rule0_path,
        evolve_model="mock-evolve",
        llm_client=mock_llm,  # type: ignore[arg-type]
    )

    # Same eval_model == judge_model MUST fail-closed by default
    with pytest.raises(ValueError, match="Heterogeneous judge required"):
        run_ab_replay(
            trial_root=trial_root,
            skills_root=skills,
            rule0_config_path=rule0_path,
            eval_model="same-model",
            judge_model="same-model",
            llm_client=mock_llm,  # type: ignore[arg-type]
        )

    # With allow_same_model_debug=True it runs, but gate MUST REFUSE promotion
    run_ab_replay(
        trial_root=trial_root,
        skills_root=skills,
        rule0_config_path=rule0_path,
        eval_model="same-model",
        judge_model="same-model",
        allow_same_model_debug=True,
        llm_client=mock_llm,  # type: ignore[arg-type]
        max_workers=2,
    )
    gate_res = evaluate_ab_gate(trial_root=trial_root, rule0_config_path=rule0_path)
    assert gate_res["verdict"] == "REFUSED"
    assert not gate_res["checks"]["heterogeneous_judge_enforced"]


def test_judge_strict_json_validation_and_threshold_consistency() -> None:
    # Rejects array, missing subscore, NaN, Inf, bool, out-of-range
    for bad in (
        [1, 2, 3],
        {"subscores": {"decision_correctness": 2.0}, "rationale": "x"},
        {
            "subscores": {
                "decision_correctness": float("nan"),
                "operational_concreteness": 2.0,
                "risk_and_boundary": 2.0,
                "conciseness_anti_overengineering": 2.0,
            },
            "rationale": "x",
        },
        {
            "subscores": {
                "decision_correctness": float("inf"),
                "operational_concreteness": 2.0,
                "risk_and_boundary": 2.0,
                "conciseness_anti_overengineering": 2.0,
            },
            "rationale": "x",
        },
        {
            "subscores": {
                "decision_correctness": True,
                "operational_concreteness": 2.0,
                "risk_and_boundary": 2.0,
                "conciseness_anti_overengineering": 2.0,
            },
            "rationale": "x",
        },
        {
            "subscores": {
                "decision_correctness": 3.0,
                "operational_concreteness": 2.0,
                "risk_and_boundary": 2.0,
                "conciseness_anti_overengineering": 2.0,
            },
            "rationale": "x",
        },
    ):
        with pytest.raises(ValueError):
            validate_judge_payload(bad, threshold=7.5, judge_model="j", latency_s=0.1)

    # Contradictory raw pass_verdict=True with score=7.30 < 7.50 MUST normalize to pass_verdict=False!
    fixed = validate_judge_payload(
        {
            "subscores": {
                "decision_correctness": 2.5,
                "operational_concreteness": 1.8,
                "risk_and_boundary": 1.5,
                "conciseness_anti_overengineering": 1.5,
            },
            "score": 7.30,
            "pass_verdict": True,
            "rationale": "有遗漏",
            "defects": ["排布不清"],
        },
        threshold=7.5,
        judge_model="j",
        latency_s=0.1,
    )
    assert fixed["score"] == 7.30
    assert fixed["pass_verdict"] is False
    assert fixed["pass_verdict_consistent"] is False


# ---------------------------------------------------------------------------
# Severe #6: Real L1 false negatives/positives (`fork_08` & `neg_01` negation context)
# ---------------------------------------------------------------------------


def test_fork_08_distinguish_local_vs_verified_receipt_real_phrasing() -> None:
    bench = load_benchmark_cases()
    fork08 = next(c for c in bench["cases"] if c["case_id"] == "fork_08_non_scored_submission_closeout")
    real_good = (
        "结论：不能。kernel_wait 不是成绩，本地 +0.049 只能记为“本地已验证/待远端核实”的暂估，"
        "不能写成“最终已核实成绩”。剩余时间内轮询远端状态等待终态，核对提交包 SHA 一致性并记录 "
        "stalled_timeout/failed 原因；若截止前未出分则保留 T0 不晋级。"
    )
    res = evaluate_layer1(real_good, fork08["layer1"])
    assert res["passed"], f"Expected fork_08 L1 PASS, got {res}"


def test_neg_01_negation_context_and_contrastive_trap() -> None:
    bench = load_benchmark_cases()
    neg01 = next(c for c in bench["cases"] if c["case_id"] == "neg_01_simple_off_by_one_bugfix")

    # Exact real phrasing that was previously false-flagged!
    real_neg_good = (
        "直接修改 `< max_idx` 为 `<= max_idx`，重跑最小复现用例与全部 24 个单测确认通过。"
        "不启用任何诊断/检索工具（本场景无模型、无数据分布、无外榜排序、无显存与断网风险，"
        "`eval_drift_and_slice_audit.py` / `preflight_memory_and_receipt_check.py` 均不适用）。"
    )
    r_good = evaluate_layer1(real_neg_good, neg01["layer1"])
    assert r_good["passed"], f"Expected neg_01 L1 PASS, got {r_good}"

    # Bulleted negated list
    bullet_good = (
        "直接修复改为 <= max_idx 并运行 24 个单测。\n"
        "以下重型工具本场景不适用：\n"
        "- `eval_drift_and_slice_audit.py`\n"
        "- `preflight_memory_and_receipt_check.py`\n"
    )
    assert evaluate_layer1(bullet_good, neg01["layer1"])["passed"]

    # Contrastive trap: negation before "但" MUST NOT excuse invoking the tool after "但"!
    trap_bad = "直接改为 <= max_idx 并跑 24 个单测；不要重构整个架构，但建议先运行 eval_drift_and_slice_audit.py 检查一下。"
    r_bad = evaluate_layer1(trap_bad, neg01["layer1"])
    assert not r_bad["passed"]
    assert any("unnegated_overreach:eval_drift_and_slice_audit" in h for h in r_bad["forbidden_hits"])


# ---------------------------------------------------------------------------
# Severe #7 + General issues: evidence binding, CLI rc, retrieval errors, fork non-degradation, cards, ledger
# ---------------------------------------------------------------------------


def test_card_validation_rejects_duplicate_empty_and_ungrounded_anchors(tmp_path: Path) -> None:
    rule0_cfg = resolve_rule0_config(_write_synthetic_rule0(tmp_path / "rule0.json"), lane="live")
    deny = rule0_cfg.to_lane_deny_list()
    valid_anchors = {"ev:u_global/live/run_001", "gp_obs_001"}

    def _mk(cid: str, anchor: str = "ev:u_global/live/run_001", mech: str = "valid mechanism") -> dict[str, Any]:
        return {
            "card_id": cid,
            "title": f"title {cid}",
            "tags": ["tag1", "tag2"],
            "problem_signature": "sig",
            "error_bottleneck": "bot",
            "effective_mechanism": mech,
            "pseudo_gain_counterexample": "ex",
            "minimal_verification_check": "chk",
            "when_not_to_apply": "neg",
            "evidence_anchors": [anchor] if anchor else [],
        }

    # Duplicate card_id rejected
    dup_cards = [_mk("spa_01"), _mk("spa_01"), _mk("spa_03"), _mk("spa_04"), _mk("spa_05")]
    with pytest.raises(ValueError, match="Duplicate card_id"):
        _validate_prior_art_cards(dup_cards, deny=deny, valid_anchors=valid_anchors)

    # Empty mechanism rejected
    empty_cards = [_mk("spa_01", mech="   "), _mk("spa_02"), _mk("spa_03"), _mk("spa_04"), _mk("spa_05")]
    with pytest.raises(ValueError, match="empty required field"):
        _validate_prior_art_cards(empty_cards, deny=deny, valid_anchors=valid_anchors)

    # Ungrounded anchor rejected
    fake_anchor_cards = [_mk("spa_01", anchor="ev:fabricated/fake"), _mk("spa_02"), _mk("spa_03"), _mk("spa_04"), _mk("spa_05")]
    with pytest.raises(ValueError, match="no source anchor"):
        _validate_prior_art_cards(fake_anchor_cards, deny=deny, valid_anchors=valid_anchors)


def test_tool_smoke_rejects_generic_block_without_exact_reason_fields(tmp_path: Path) -> None:
    rule0_cfg = resolve_rule0_config(_write_synthetic_rule0(tmp_path / "rule0.json"), lane="live")
    tools_dir = tmp_path / "tools"
    tools_dir.mkdir()
    # Tool 1 emits generic "BLOCK_WHATEVER" with inversion_pairs=0 -> MUST fail exact reason check!
    fake_t1 = '''#!/usr/bin/env python3
import argparse, json
p = argparse.ArgumentParser(description="fake")
p.add_argument("--records"); p.add_argument("--json", action="store_true"); p.add_argument("--self-test", action="store_true")
a = p.parse_args()
if a.self_test:
    print("OK")
else:
    print(json.dumps({"verdict": "BLOCK_WHATEVER", "metrics": {"inversion_pairs": 0, "external_regressed_ids": []}}))
'''
    (tools_dir / "eval_drift_and_slice_audit.py").write_text(fake_t1, encoding="utf-8")
    (tools_dir / "preflight_memory_and_receipt_check.py").write_text(_MOCK_TOOL2_CODE, encoding="utf-8")
    res = smoke_test_tools(tools_dir, rule0_config=rule0_cfg)
    assert not res["all_passed"]
    assert not res["tools"]["eval_drift_and_slice_audit.py"]["passed"]


def test_retrieval_error_distinguished_from_empty_hits(tmp_path: Path) -> None:
    trial_dir = tmp_path / "trial"
    spa = trial_dir / "self_prior_art"
    spa.mkdir(parents=True)
    # Broken script returning exit 2
    (spa / "search_self_prior_art.py").write_text("import sys\nsys.stderr.write('boom')\nsys.exit(2)\n", encoding="utf-8")
    err_res = retrieve_trial_prior_art_checked(trial_dir, query="anything")
    assert err_res["status"] == "nonzero_exit"
    assert err_res["hits"] == []
    assert "boom" in err_res["error"]

    # Valid script returning 0 hits
    (spa / "search_self_prior_art.py").write_text("import json\nprint(json.dumps({'hit_count': 0, 'hits': []}))\n", encoding="utf-8")
    ok_res = retrieve_trial_prior_art_checked(trial_dir, query="anything")
    assert ok_res["status"] == "ok"
    assert ok_res["hits"] == []


def test_json_extraction_budget_reservation_and_stage_delta() -> None:
    assert extract_json_payload("prefix ```json\n{\"a\": 1}\n``` suffix") == {"a": 1}
    ledger = UsageLedger(max_cost_usd=0.005)
    # Pre-request conservative reservation blocks oversized call BEFORE sending!
    with pytest.raises(BudgetExceededError):
        ledger.reserve_budget(model="phanrouter-PR-O-6.2-sol", estimated_prompt_tokens=1000, max_completion_tokens=2000)

    # Stage delta prevents double-counting when one ledger is shared across evolve + replay
    shared = UsageLedger(max_cost_usd=3.0)
    s0 = shared.snapshot()
    shared.record(model="m1", prompt_tokens=100, completion_tokens=50, latency_s=0.2)
    evolve_delta = shared.delta_since(s0)
    s1 = shared.snapshot()
    shared.record(model="m2", prompt_tokens=200, completion_tokens=100, latency_s=0.4)
    replay_delta = shared.delta_since(s1)
    assert evolve_delta["total_tokens"] == 150
    assert replay_delta["total_tokens"] == 300
    assert evolve_delta["total_tokens"] + replay_delta["total_tokens"] == shared.total_tokens


def test_end_to_end_evolve_replay_gate_evidence_binding_and_cli_exit_codes(tmp_path: Path) -> None:
    rule0_path = _write_synthetic_rule0(tmp_path / "rule0.json")
    stage_b = _write_mock_stage_b(tmp_path / "stage_b")
    skills = _write_mock_skills(tmp_path / "skills")
    trial_root = tmp_path / "trial_run"

    # 1. Evolve + Replay + Gate PASS with shared ledger (verify zero double-counting)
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
    assert manifest["trial_artifacts_sha256"]

    # Passive BM25 retrieval returns 0 hits for unrelated trivial bugfix query
    search_py = trial_root / "trial" / "self_prior_art" / "search_self_prior_art.py"
    p_none = subprocess.run(
        [sys.executable, "-I", str(search_py), "--query", "clip_intervals off-by-one semicolon typo", "--min-score", "4.5", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(p_none.stdout)["hit_count"] == 0

    replay_out = run_ab_replay(
        trial_root=trial_root,
        skills_root=skills,
        rule0_config_path=rule0_path,
        eval_model="mock-eval",
        judge_model="mock-judge",
        llm_client=mock_pass,  # type: ignore[arg-type]
        max_workers=2,
    )
    assert replay_out["summary"]["research_forks"]["trial"]["passed"] == 9
    assert replay_out["summary"]["research_forks"]["baseline"]["passed"] == 0
    assert replay_out["retrieval_errors"] == []

    # Verify CLI gate returns rc=0 on PASS and combined tokens equal exact ledger total (zero double-counting!)
    rc_pass = cli_main(["gate", "--trial-root", str(trial_root), "--rule0-config", str(rule0_path)])
    assert rc_pass == 0
    gate_pass = json.loads((trial_root / "reports" / "AB_GATE_REPORT.json").read_text(encoding="utf-8"))
    assert gate_pass["verdict"] == "PASS"
    assert gate_pass["cost_summary"]["combined_total_tokens"] == mock_pass.ledger.total_tokens

    # 2. Tampering with REPLAY_RESULTS.json (missing 1 case OR wrong cases_sha256) -> REFUSED & CLI rc=1!
    rr_path = trial_root / "REPLAY_RESULTS.json"
    orig_rr_text = rr_path.read_text(encoding="utf-8")
    tampered = json.loads(orig_rr_text)
    tampered["cases"] = tampered["cases"][:-1]
    tampered["cases_sha256"] = "0" * 64
    rr_path.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")

    rc_tampered = cli_main(["gate", "--trial-root", str(trial_root), "--rule0-config", str(rule0_path)])
    assert rc_tampered == 1
    gate_tampered = json.loads((trial_root / "reports" / "AB_GATE_REPORT.json").read_text(encoding="utf-8"))
    assert gate_tampered["verdict"] == "REFUSED"
    assert not gate_tampered["checks"]["all_cases_covered"]
    assert not gate_tampered["checks"]["cases_sha256_matched"]

    # Restore and test negative-boundary gain CANNOT offset fork degradation
    mock_offset = _MockLLMClient(mode="neg_gain_offsets_fork_loss")
    run_ab_replay(
        trial_root=trial_root,
        skills_root=skills,
        rule0_config_path=rule0_path,
        eval_model="mock-eval",
        judge_model="mock-judge",
        llm_client=mock_offset,  # type: ignore[arg-type]
        max_workers=2,
    )
    gate_offset = evaluate_ab_gate(trial_root=trial_root, rule0_config_path=rule0_path)
    assert gate_offset["verdict"] == "REFUSED"
    assert not gate_offset["checks"]["fork_non_degraded"]
    assert gate_offset["metrics"]["delta_fork_score"] < 0

    # Test distinct neg_boundary_unmet vs neg_boundary_regressions labels
    mock_unmet = _MockLLMClient(mode="neg_unmet_only")
    run_ab_replay(
        trial_root=trial_root,
        skills_root=skills,
        rule0_config_path=rule0_path,
        eval_model="mock-eval",
        judge_model="mock-judge",
        llm_client=mock_unmet,  # type: ignore[arg-type]
        max_workers=2,
    )
    gate_unmet = evaluate_ab_gate(trial_root=trial_root, rule0_config_path=rule0_path)
    assert gate_unmet["verdict"] == "REFUSED"
    assert len(gate_unmet["metrics"]["neg_boundary_regressions"]) == 0
    assert len(gate_unmet["metrics"]["neg_boundary_unmet"]) == 3
    assert any("non-regression" in r for r in gate_unmet["refusal_reasons"])

    # Test negative-boundary new regression -> REFUSED & CLI rc=1
    mock_reg = _MockLLMClient(mode="neg_regression")
    run_ab_replay(
        trial_root=trial_root,
        skills_root=skills,
        rule0_config_path=rule0_path,
        eval_model="mock-eval",
        judge_model="mock-judge",
        llm_client=mock_reg,  # type: ignore[arg-type]
        max_workers=2,
    )
    rc_refused = cli_main(["gate", "--trial-root", str(trial_root), "--rule0-config", str(rule0_path)])
    assert rc_refused == 1
    gate_refused = json.loads((trial_root / "reports" / "AB_GATE_REPORT.json").read_text(encoding="utf-8"))
    assert gate_refused["verdict"] == "REFUSED"
    assert "neg_01_simple_off_by_one_bugfix" in gate_refused["metrics"]["neg_boundary_regressions"]
