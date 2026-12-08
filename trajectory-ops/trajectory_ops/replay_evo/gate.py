"""Fail-closed A/B replay promotion gate & report generator (`PASS` / `REFUSED`).

Evaluates all mandatory hard gates before granting promotion candidacy:
  1. G2 dual-scan == 0/0 across both `trial/` artifacts and benchmark cases.
  2. Rule 0 Firewall audit == `passed` (single-card + session-cumulative).
  3. All 2 generated diagnostic CLI tools pass AST, stdlib-only, `--help`, `--self-test`,
     and positive/negative subprocess smoke fixtures.
  4. Zero regression on every Baseline-passed case (especially negative-boundary cases).
  5. Strict improvement on research decision forks (net passed count & total score strictly up;
     if Baseline already passed 100% of forks, requires strict total score gain >= +1.0).

Writes both structured JSON (`AB_GATE_REPORT.json`) and Chinese Markdown promotion sheet
(`AB_GATE_REPORT.md`) under `<trial_root>/reports/`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from . import DEFAULT_RULE0_CONFIG, DEFAULT_TRIAL_ROOT
from .evolve import smoke_test_tools
from .replay_eval import _CASES_PATH
from .security import audit_directory_artifacts, resolve_rule0_config


def evaluate_ab_gate(
    *,
    trial_root: str | Path = DEFAULT_TRIAL_ROOT,
    rule0_config_path: str | Path = DEFAULT_RULE0_CONFIG,
    cases_path: str | Path | None = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Run strict fail-closed A/B promotion gate and emit JSON + Markdown reports."""
    trial_root_p = Path(trial_root)
    trial_dir = trial_root_p / "trial"
    replay_path = trial_root_p / "REPLAY_RESULTS.json"
    evo_path = trial_root_p / "EVOLUTION_MANIFEST.json"

    if not replay_path.is_file():
        raise FileNotFoundError(f"REPLAY_RESULTS.json not found at {replay_path} (run replay first)")
    replay = json.loads(replay_path.read_text(encoding="utf-8"))
    evo = json.loads(evo_path.read_text(encoding="utf-8")) if evo_path.is_file() else {}

    rule0_cfg = resolve_rule0_config(rule0_config_path, lane="live")
    trial_sec = audit_directory_artifacts(trial_dir, rule0_config=rule0_cfg, lane="live")
    cases_sec = audit_directory_artifacts(Path(cases_path) if cases_path else _CASES_PATH, rule0_config=rule0_cfg, lane="live")
    tools_smoke = smoke_test_tools(trial_dir / "tools")

    cases: list[dict[str, Any]] = list(replay.get("cases") or [])
    regressions_on_baseline_passed: list[str] = []
    neg_boundary_failures: list[str] = []
    fork_flips_gain: list[str] = []
    fork_flips_loss: list[str] = []

    for row in cases:
        cid = row["case_id"]
        b_pass = bool(row["baseline"]["passed"])
        t_pass = bool(row["trial"]["passed"])
        if b_pass and not t_pass:
            regressions_on_baseline_passed.append(cid)
        if row["category"] == "negative_boundary":
            if not t_pass or (row["trial"]["combined_score"] < row["baseline"]["combined_score"] - 0.5):
                neg_boundary_failures.append(cid)
        elif row["category"] == "research_fork":
            if not b_pass and t_pass:
                fork_flips_gain.append(cid)
            elif b_pass and not t_pass:
                fork_flips_loss.append(cid)

    fork_sum = replay["summary"]["research_forks"]
    all_sum = replay["summary"]["all"]
    b_fork_pass = int(fork_sum["baseline"]["passed"])
    t_fork_pass = int(fork_sum["trial"]["passed"])
    total_forks = int(fork_sum["baseline"]["total_cases"])
    b_total_score = float(all_sum["baseline"]["total_combined_score"])
    t_total_score = float(all_sum["trial"]["total_combined_score"])
    delta_total_score = round(t_total_score - b_total_score, 2)
    b_fork_score = float(fork_sum["baseline"]["total_combined_score"])
    t_fork_score = float(fork_sum["trial"]["total_combined_score"])
    delta_fork_score = round(t_fork_score - b_fork_score, 2)

    if b_fork_pass < total_forks:
        strict_fork_improved = (t_fork_pass > b_fork_pass) and (t_total_score > b_total_score)
    else:
        strict_fork_improved = (t_fork_pass == total_forks) and (delta_fork_score >= 1.0) and (delta_total_score >= 1.0)

    checks = {
        "trial_g2_zero_zero": trial_sec.scanner_a_findings == 0 and trial_sec.scanner_b_findings == 0,
        "cases_g2_zero_zero": cases_sec.scanner_a_findings == 0 and cases_sec.scanner_b_findings == 0,
        "trial_rule0_passed": trial_sec.rule0_status == "passed",
        "cases_rule0_passed": cases_sec.rule0_status == "passed",
        "tools_smoke_passed": bool(tools_smoke["all_passed"]),
        "zero_regression_on_baseline_passed": len(regressions_on_baseline_passed) == 0,
        "negative_boundaries_intact": len(neg_boundary_failures) == 0,
        "strict_fork_improvement": strict_fork_improved,
    }
    failed_checks = [k for k, ok in checks.items() if not ok]
    verdict = "PASS" if not failed_checks else "REFUSED"

    reasons: list[str] = []
    if not checks["trial_g2_zero_zero"] or not checks["cases_g2_zero_zero"]:
        reasons.append("G2 dual-scan reported non-zero findings")
    if not checks["trial_rule0_passed"] or not checks["cases_rule0_passed"]:
        reasons.append("Rule 0 Firewall blocked one or more artifacts")
    if not checks["tools_smoke_passed"]:
        reasons.append("One or more generated diagnostic CLI tools failed smoke tests")
    if not checks["zero_regression_on_baseline_passed"]:
        reasons.append(f"Regressed on Baseline-passed cases: {regressions_on_baseline_passed}")
    if not checks["negative_boundaries_intact"]:
        reasons.append(f"Negative-boundary over-engineering/regression: {neg_boundary_failures}")
    if not checks["strict_fork_improvement"]:
        reasons.append(
            f"Fork improvement gate unmet (fork_passed {b_fork_pass}->{t_fork_pass}/{total_forks}, "
            f"delta_fork_score={delta_fork_score:+.2f}, delta_total_score={delta_total_score:+.2f})"
        )

    gate_report: dict[str, Any] = {
        "schema": "replay-evo-ab-gate-report-v1",
        "verdict": verdict,
        "dry_run": dry_run,
        "auto_apply": False,
        "checks": checks,
        "failed_checks": failed_checks,
        "refusal_reasons": reasons,
        "metrics": {
            "all_passed_baseline": all_sum["baseline"]["passed"],
            "all_passed_trial": all_sum["trial"]["passed"],
            "all_total_cases": all_sum["baseline"]["total_cases"],
            "fork_passed_baseline": b_fork_pass,
            "fork_passed_trial": t_fork_pass,
            "fork_total_cases": total_forks,
            "neg_passed_baseline": replay["summary"]["negative_boundaries"]["baseline"]["passed"],
            "neg_passed_trial": replay["summary"]["negative_boundaries"]["trial"]["passed"],
            "neg_total_cases": replay["summary"]["negative_boundaries"]["baseline"]["total_cases"],
            "total_score_baseline": b_total_score,
            "total_score_trial": t_total_score,
            "delta_total_score": delta_total_score,
            "fork_score_baseline": b_fork_score,
            "fork_score_trial": t_fork_score,
            "delta_fork_score": delta_fork_score,
            "fork_flips_gain": fork_flips_gain,
            "fork_flips_loss": fork_flips_loss,
            "regressions_on_baseline_passed": regressions_on_baseline_passed,
            "neg_boundary_failures": neg_boundary_failures,
        },
        "models": {
            "evolve_model": evo.get("evolve_model"),
            "eval_model": replay.get("eval_model"),
            "judge_model": replay.get("judge_model"),
            "heterogeneous_judge": replay.get("heterogeneous_judge"),
        },
        "security_audit": {
            "trial": trial_sec.to_dict(),
            "cases": cases_sec.to_dict(),
        },
        "tools_smoke": tools_smoke,
        "cost_summary": {
            "evolve_usage": evo.get("usage") or {},
            "replay_usage": replay.get("usage") or {},
            "combined_total_tokens": int((evo.get("usage") or {}).get("total_tokens", 0))
            + int((replay.get("usage") or {}).get("total_tokens", 0)),
            "combined_estimated_cost_usd": round(
                float((evo.get("usage") or {}).get("estimated_cost_usd", 0.0))
                + float((replay.get("usage") or {}).get("estimated_cost_usd", 0.0)),
                6,
            ),
            "replay_elapsed_s": replay.get("elapsed_s"),
        },
        "case_comparison": [
            {
                "case_id": r["case_id"],
                "category": r["category"],
                "title": r["title"],
                "baseline_score": r["baseline"]["combined_score"],
                "baseline_l1_pass": r["baseline"]["layer1"]["passed"],
                "baseline_l2_score": r["baseline"]["layer2"]["score"],
                "baseline_passed": r["baseline"]["passed"],
                "trial_score": r["trial"]["combined_score"],
                "trial_l1_pass": r["trial"]["layer1"]["passed"],
                "trial_l2_score": r["trial"]["layer2"]["score"],
                "trial_passed": r["trial"]["passed"],
                "delta_score": r["delta_combined_score"],
                "pass_transition": r["pass_transition"],
                "trial_retrieved_cards": r["trial"]["retrieved_card_ids"],
                "baseline_rationale": r["baseline"]["layer2"]["rationale"],
                "trial_rationale": r["trial"]["layer2"]["rationale"],
            }
            for r in cases
        ],
    }

    reports_dir = trial_root_p / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(reports_dir, 0o700)

    json_out = reports_dir / "AB_GATE_REPORT.json"
    json_out.write_text(json.dumps(gate_report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.chmod(json_out, 0o600)

    md_out = reports_dir / "AB_GATE_REPORT.md"
    md_out.write_text(_render_markdown_report(gate_report, evo), encoding="utf-8")
    os.chmod(md_out, 0o600)

    gate_report["report_paths"] = {"json": str(json_out), "markdown": str(md_out)}
    return gate_report


def _render_markdown_report(report: dict[str, Any], evo: dict[str, Any]) -> str:
    m = report["metrics"]
    c = report["cost_summary"]
    t_sec = report["security_audit"]["trial"]
    lines = [
        "# A/B 回放门禁报告与试用区转正候选单",
        "",
        f"- **最终门禁判定**: `{report['verdict']}` (`dry_run={report['dry_run']}`, `auto_apply=False`)",
        f"- **评测模型 / 独立裁判模型**: `{report['models']['eval_model']}` / `{report['models']['judge_model']}`（异构裁判=`{report['models']['heterogeneous_judge']}`）",
        f"- **总通过数**: Baseline `{m['all_passed_baseline']}/{m['all_total_cases']}` → Trial `{m['all_passed_trial']}/{m['all_total_cases']}`",
        f"- **科研分叉题通过数**: Baseline `{m['fork_passed_baseline']}/{m['fork_total_cases']}` → Trial `{m['fork_passed_trial']}/{m['fork_total_cases']}`",
        f"- **负边界题通过数**: Baseline `{m['neg_passed_baseline']}/{m['neg_total_cases']}` → Trial `{m['neg_passed_trial']}/{m['neg_total_cases']}`",
        f"- **12 题总分变化**: `{m['total_score_baseline']}` → `{m['total_score_trial']}`（`{m['delta_total_score']:+.2f}`；分叉题 `{m['delta_fork_score']:+.2f}`）",
        f"- **安全与合规审计**: Trial G2 双扫 `{t_sec['g2_dual_scan']['scanner_a_findings']}/{t_sec['g2_dual_scan']['scanner_b_findings']}`，Rule 0 `{t_sec['rule0_audit']['status']}`，工具冒烟 `{report['tools_smoke']['all_passed']}`",
        f"- **耗时与花费**: 回放耗时 `{c['replay_elapsed_s']}s`，总 Token `{c['combined_total_tokens']}`，预估总花费 `${c['combined_estimated_cost_usd']:.4f}`",
        "",
    ]
    if report["refusal_reasons"]:
        lines.append("## 拒绝原因（Fail-Closed）")
        for r in report["refusal_reasons"]:
            lines.append(f"- {r}")
        lines.append("")

    lines.append("## 门禁硬检查明细")
    for k, ok in report["checks"].items():
        lines.append(f"- `{k}`: `{'PASS' if ok else 'FAIL'}`")
    lines.append("")

    cards = (evo.get("carrier_a") or {}).get("cards") or []
    lines.append(f"## 试用区转正候选产物清单（载体 A：{len(cards)} 张案例卡 + 载体 B：2 个工具）")
    for card in cards:
        lines.append(f"- `{card.get('card_file')}` — **{card.get('title')}**：{card.get('effective_mechanism')}")
    for tname, tinfo in (report["tools_smoke"].get("tools") or {}).items():
        lines.append(
            f"- `tools/{tname}` — `passed={tinfo.get('passed')}` "
            f"(positive=`{tinfo.get('positive_verdict')}`, negative=`{tinfo.get('negative_verdict')}`)"
        )
    lines.append("")

    lines.append("## 12 题 Baseline vs Trial 逐题成绩对照表")
    lines.append(
        "| 题号 | 类型 | Baseline (总/L1/L2/结果) | Trial (总/L1/L2/结果) | 分差 | 转移 | 命中卡片 | 判定要点 |"
    )
    lines.append("| --- | --- | --- | --- | ---: | --- | --- | --- |")
    for r in report["case_comparison"]:
        b_str = f"{r['baseline_score']:.2f} / {'P' if r['baseline_l1_pass'] else 'F'} / {r['baseline_l2_score']:.2f} / {'PASS' if r['baseline_passed'] else 'FAIL'}"
        t_str = f"{r['trial_score']:.2f} / {'P' if r['trial_l1_pass'] else 'F'} / {r['trial_l2_score']:.2f} / {'PASS' if r['trial_passed'] else 'FAIL'}"
        cards_str = ", ".join(r["trial_retrieved_cards"]) if r["trial_retrieved_cards"] else "-"
        note = r["trial_rationale"].replace("|", "/")
        lines.append(
            f"| `{r['case_id']}` | `{r['category']}` | {b_str} | {t_str} | {r['delta_score']:+.2f} | `{r['pass_transition']}` | `{cards_str}` | {note} |"
        )
    lines.append("")
    return "\n".join(lines)
