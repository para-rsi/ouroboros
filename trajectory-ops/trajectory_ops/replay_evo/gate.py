"""Fail-closed A/B replay promotion gate & report generator (`PASS` / `REFUSED`).

Evaluates all mandatory hard gates before granting promotion candidacy:
  1. Output directory boundary & symlink safety.
  2. G2 dual-scan == 0/0 and structured Rule 0 Firewall == `passed` across `trial/` and benchmark cases
     (audited BEFORE executing any generated tool script).
  3. All 2 generated diagnostic CLI tools pass AST/allowlist, G2/Rule 0, `--help`, `--self-test`,
     and exact reason-code positive/negative/pending isolated smoke fixtures.
  4. Full current-round evidence binding:
     - `EVOLUTION_MANIFEST.json` exists and `status in ("ready", "ok")`.
     - `heterogeneous_judge == True` (`judge_model != eval_model`, not `same_model_debug`).
     - `cases_sha256`, `trial_manifest_sha256`, and `trial_artifacts_sha256` match current disk state.
     - All N benchmark cases covered without gaps, duplicates, NaN/Inf, or `passed`/threshold contradictions.
     - Zero trial retrieval execution errors.
  5. Zero regression on every Baseline-passed case, intact negative boundaries (distinguishing
     new regressions vs threshold-unmet cases), and strict fork improvement without allowing
     negative-boundary gains to offset fork degradation.

Writes both structured JSON (`AB_GATE_REPORT.json`) and Chinese Markdown promotion sheet
(`AB_GATE_REPORT.md`) under `<trial_root>/reports/`.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

from . import DEFAULT_RULE0_CONFIG, DEFAULT_TRIAL_ROOT
from .evolve import smoke_test_tools
from .replay_eval import _CASES_PATH, _RUBRIC_SUBSCORE_KEYS, load_benchmark_cases
from .security import (
    SymlinkRejectedError,
    audit_directory_artifacts,
    resolve_rule0_config,
    sha256_directory_manifest,
    sha256_file,
    validate_output_trial_root,
)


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


def _is_valid_finite_number(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _validate_case_arm_integrity(arm_obj: Any, *, case_id: str, arm_name: str) -> list[str]:
    errs: list[str] = []
    if not isinstance(arm_obj, dict):
        return [f"{case_id}.{arm_name}: not an object"]
    l1 = arm_obj.get("layer1")
    l2 = arm_obj.get("layer2")
    if not isinstance(l1, dict) or not isinstance(l2, dict):
        return [f"{case_id}.{arm_name}: missing layer1/layer2"]
    if not _is_valid_finite_number(arm_obj.get("combined_score")):
        errs.append(f"{case_id}.{arm_name}: invalid combined_score")
    if not _is_valid_finite_number(l1.get("score")) or not isinstance(l1.get("passed"), bool):
        errs.append(f"{case_id}.{arm_name}: invalid layer1")
    if not _is_valid_finite_number(l2.get("score")):
        errs.append(f"{case_id}.{arm_name}: invalid layer2 score")
    sub = l2.get("subscores")
    if not isinstance(sub, dict):
        errs.append(f"{case_id}.{arm_name}: missing layer2 subscores")
    else:
        for k in _RUBRIC_SUBSCORE_KEYS:
            if k not in sub or not _is_valid_finite_number(sub[k]) or not (0.0 <= float(sub[k]) <= 2.5):
                errs.append(f"{case_id}.{arm_name}: invalid subscore {k}")
    threshold = arm_obj.get("pass_threshold", l2.get("pass_threshold", 7.5))
    if not _is_valid_finite_number(threshold):
        errs.append(f"{case_id}.{arm_name}: invalid pass_threshold")
    elif not errs:
        thr = float(threshold)
        l2_score = float(l2["score"])
        expected_l2_pass = l2_score >= thr
        if "pass_verdict" in l2 and l2["pass_verdict"] is not expected_l2_pass:
            errs.append(
                f"{case_id}.{arm_name}: layer2 pass_verdict ({l2['pass_verdict']}) contradicts score={l2_score} vs thr={thr}"
            )
        expected_passed = bool(l1["passed"] and expected_l2_pass)
        if arm_obj.get("passed") is not expected_passed:
            errs.append(
                f"{case_id}.{arm_name}: passed ({arm_obj.get('passed')}) contradicts l1={l1['passed']} & l2={l2_score}>={thr}"
            )
    return errs


def evaluate_ab_gate(
    *,
    trial_root: str | Path = DEFAULT_TRIAL_ROOT,
    rule0_config_path: str | Path = DEFAULT_RULE0_CONFIG,
    cases_path: str | Path | None = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Run strict fail-closed A/B promotion gate and emit JSON + Markdown reports."""
    cases_file = Path(cases_path) if cases_path else _CASES_PATH
    trial_root_p = validate_output_trial_root(
        trial_root,
        forbidden_roots=(_CASES_PATH.parent,),
        forbidden_files=(rule0_config_path, cases_file),
    )

    trial_dir = trial_root_p / "trial"
    replay_path = trial_root_p / "REPLAY_RESULTS.json"
    evo_path = trial_root_p / "EVOLUTION_MANIFEST.json"

    if replay_path.is_symlink():
        raise SymlinkRejectedError(f"REPLAY_RESULTS.json cannot be a symlink: {replay_path}")
    if not replay_path.is_file():
        raise FileNotFoundError(f"REPLAY_RESULTS.json not found at {replay_path} (run replay first)")
    if evo_path.is_symlink():
        raise SymlinkRejectedError(f"EVOLUTION_MANIFEST.json cannot be a symlink: {evo_path}")

    replay = json.loads(replay_path.read_text(encoding="utf-8"))
    evo = json.loads(evo_path.read_text(encoding="utf-8")) if evo_path.is_file() else {}

    bench = load_benchmark_cases(cases_file)
    expected_cases: list[dict[str, Any]] = list(bench["cases"])
    expected_case_ids = [str(c["case_id"]) for c in expected_cases]
    actual_cases_sha256 = sha256_file(cases_file)
    actual_manifest_sha256 = sha256_file(evo_path) if evo_path.is_file() else ""

    # Audit security BEFORE executing any generated tool scripts!
    rule0_cfg = resolve_rule0_config(rule0_config_path, lane="live")
    trial_sec = audit_directory_artifacts(trial_dir, rule0_config=rule0_cfg, lane="live")
    cases_sec = audit_directory_artifacts(cases_file, rule0_config=rule0_cfg, lane="live")
    actual_trial_artifacts_sha256 = sha256_directory_manifest(trial_dir)

    if trial_sec.passed:
        tools_smoke = smoke_test_tools(trial_dir / "tools", rule0_config=rule0_cfg)
    else:
        tools_smoke = {
            "all_passed": False,
            "skipped_reason": "trial_security_audit_failed",
            "tools": {},
        }

    # Evidence binding & completeness checks
    manifest_present_and_ready = bool(evo_path.is_file() and evo.get("status") in ("ready", "ok"))
    eval_m = str(replay.get("eval_model") or "").strip()
    judge_m = str(replay.get("judge_model") or "").strip()
    heterogeneous_judge_enforced = bool(
        replay.get("heterogeneous_judge") is True
        and eval_m
        and judge_m
        and eval_m != judge_m
        and not replay.get("same_model_debug")
    )
    cases_sha256_matched = bool(replay.get("cases_sha256")) and replay.get("cases_sha256") == actual_cases_sha256
    trial_manifest_sha256_matched = (
        bool(replay.get("trial_manifest_sha256"))
        and bool(actual_manifest_sha256)
        and replay.get("trial_manifest_sha256") == actual_manifest_sha256
    )
    evo_art_sha = str(evo.get("trial_artifacts_sha256") or "")
    rep_art_sha = str(replay.get("trial_artifacts_sha256") or "")
    trial_artifacts_integrity = bool(
        evo_art_sha
        and evo_art_sha == actual_trial_artifacts_sha256
        and (not rep_art_sha or rep_art_sha == actual_trial_artifacts_sha256)
    )

    raw_cases: list[dict[str, Any]] = list(replay.get("cases") or [])
    seen_case_ids: list[str] = []
    coverage_errors: list[str] = []
    retrieval_error_cases: list[str] = []

    for row in raw_cases:
        if not isinstance(row, dict) or not row.get("case_id"):
            coverage_errors.append("malformed_case_row")
            continue
        cid = str(row["case_id"])
        seen_case_ids.append(cid)
        coverage_errors.extend(_validate_case_arm_integrity(row.get("baseline"), case_id=cid, arm_name="baseline"))
        coverage_errors.extend(_validate_case_arm_integrity(row.get("trial"), case_id=cid, arm_name="trial"))
        tr_arm = row.get("trial") or {}
        if isinstance(tr_arm, dict) and tr_arm.get("retrieval_status") not in (None, "ok", "not_applicable"):
            retrieval_error_cases.append(f"{cid}:{tr_arm.get('retrieval_status')}")

    missing_case_ids = [cid for cid in expected_case_ids if cid not in seen_case_ids]
    extra_case_ids = [cid for cid in seen_case_ids if cid not in expected_case_ids]
    duplicate_case_ids = sorted({cid for cid in seen_case_ids if seen_case_ids.count(cid) > 1})
    if missing_case_ids:
        coverage_errors.append(f"missing_cases:{missing_case_ids}")
    if extra_case_ids:
        coverage_errors.append(f"extra_cases:{extra_case_ids}")
    if duplicate_case_ids:
        coverage_errors.append(f"duplicate_cases:{duplicate_case_ids}")

    all_cases_covered = len(coverage_errors) == 0 and len(seen_case_ids) == len(expected_case_ids)
    top_retrieval_errors = list(replay.get("retrieval_errors") or [])
    trial_retrieval_healthy = len(top_retrieval_errors) == 0 and len(retrieval_error_cases) == 0

    regressions_on_baseline_passed: list[str] = []
    neg_boundary_regressions: list[str] = []
    neg_boundary_unmet: list[str] = []
    fork_flips_gain: list[str] = []
    fork_flips_loss: list[str] = []

    # Recompute authoritative metrics directly from case rows (immune to summary drift).
    b_all_pass = t_all_pass = 0
    b_fork_pass = t_fork_pass = total_forks = 0
    b_neg_pass = t_neg_pass = total_negs = 0
    b_total_score = t_total_score = 0.0
    b_fork_score = t_fork_score = 0.0

    valid_rows = [r for r in raw_cases if isinstance(r, dict) and isinstance(r.get("baseline"), dict) and isinstance(r.get("trial"), dict)]
    for row in valid_rows:
        cid = str(row.get("case_id") or "")
        cat = str(row.get("category") or "")
        b_arm = row["baseline"]
        t_arm = row["trial"]
        b_pass = bool(b_arm.get("passed"))
        t_pass = bool(t_arm.get("passed"))
        b_sc = float(b_arm.get("combined_score") or 0.0) if _is_valid_finite_number(b_arm.get("combined_score")) else 0.0
        t_sc = float(t_arm.get("combined_score") or 0.0) if _is_valid_finite_number(t_arm.get("combined_score")) else 0.0

        b_all_pass += int(b_pass)
        t_all_pass += int(t_pass)
        b_total_score += b_sc
        t_total_score += t_sc

        if b_pass and not t_pass:
            regressions_on_baseline_passed.append(cid)

        if cat == "negative_boundary":
            total_negs += 1
            b_neg_pass += int(b_pass)
            t_neg_pass += int(t_pass)
            is_reg = (b_pass and not t_pass) or (t_sc < b_sc - 0.5)
            if is_reg:
                neg_boundary_regressions.append(cid)
            elif not t_pass:
                neg_boundary_unmet.append(cid)
        elif cat == "research_fork":
            total_forks += 1
            b_fork_pass += int(b_pass)
            t_fork_pass += int(t_pass)
            b_fork_score += b_sc
            t_fork_score += t_sc
            if not b_pass and t_pass:
                fork_flips_gain.append(cid)
            elif b_pass and not t_pass:
                fork_flips_loss.append(cid)

    b_total_score = round(b_total_score, 2)
    t_total_score = round(t_total_score, 2)
    delta_total_score = round(t_total_score - b_total_score, 2)
    b_fork_score = round(b_fork_score, 2)
    t_fork_score = round(t_fork_score, 2)
    delta_fork_score = round(t_fork_score - b_fork_score, 2)

    neg_boundary_failures = sorted(set(neg_boundary_regressions) | set(neg_boundary_unmet))

    # Strictly forbid negative-boundary gains from offsetting fork degradation:
    # BOTH fork passed count AND fork total score must never regress, and strict improvement
    # must hold on fork metrics as well as overall score!
    fork_non_degraded = (total_forks > 0) and (t_fork_pass >= b_fork_pass) and (t_fork_score >= b_fork_score)
    if total_forks == 0:
        strict_fork_improved = False
    elif b_fork_pass < total_forks:
        strict_fork_improved = (
            (t_fork_pass > b_fork_pass)
            and (t_fork_score > b_fork_score)
            and (t_total_score > b_total_score)
        )
    else:
        strict_fork_improved = (
            (t_fork_pass == total_forks)
            and (delta_fork_score >= 1.0)
            and (delta_total_score >= 1.0)
        )

    checks = {
        "manifest_present_and_ready": manifest_present_and_ready,
        "heterogeneous_judge_enforced": heterogeneous_judge_enforced,
        "cases_sha256_matched": cases_sha256_matched,
        "trial_manifest_sha256_matched": trial_manifest_sha256_matched,
        "trial_artifacts_integrity": trial_artifacts_integrity,
        "all_cases_covered": all_cases_covered,
        "trial_retrieval_healthy": trial_retrieval_healthy,
        "trial_g2_zero_zero": trial_sec.scanner_a_findings == 0 and trial_sec.scanner_b_findings == 0,
        "cases_g2_zero_zero": cases_sec.scanner_a_findings == 0 and cases_sec.scanner_b_findings == 0,
        "trial_rule0_passed": trial_sec.rule0_status == "passed",
        "cases_rule0_passed": cases_sec.rule0_status == "passed",
        "tools_smoke_passed": bool(tools_smoke["all_passed"]),
        "zero_regression_on_baseline_passed": len(regressions_on_baseline_passed) == 0,
        "negative_boundaries_intact": len(neg_boundary_regressions) == 0 and len(neg_boundary_unmet) == 0,
        "fork_non_degraded": fork_non_degraded,
        "strict_fork_improvement": strict_fork_improved,
    }
    failed_checks = [k for k, ok in checks.items() if not ok]
    verdict = "PASS" if not failed_checks else "REFUSED"

    reasons: list[str] = []
    if not checks["manifest_present_and_ready"]:
        reasons.append(f"EVOLUTION_MANIFEST.json missing or not ready (status={evo.get('status')!r})")
    if not checks["heterogeneous_judge_enforced"]:
        reasons.append(
            f"Heterogeneous judge requirement unmet (eval_model={eval_m!r}, judge_model={judge_m!r}, "
            f"same_model_debug={replay.get('same_model_debug')!r})"
        )
    if not checks["cases_sha256_matched"]:
        reasons.append("REPLAY_RESULTS.json cases_sha256 does not match current benchmark cases file")
    if not checks["trial_manifest_sha256_matched"]:
        reasons.append("REPLAY_RESULTS.json trial_manifest_sha256 does not match current EVOLUTION_MANIFEST.json")
    if not checks["trial_artifacts_integrity"]:
        reasons.append("trial/ artifact hash diverged from EVOLUTION_MANIFEST.json / REPLAY_RESULTS.json")
    if not checks["all_cases_covered"]:
        reasons.append(f"Incomplete or inconsistent replay case table: {coverage_errors[:6]}")
    if not checks["trial_retrieval_healthy"]:
        reasons.append(f"Trial retrieval script errors detected: {retrieval_error_cases or top_retrieval_errors}")
    if not checks["trial_g2_zero_zero"] or not checks["cases_g2_zero_zero"]:
        reasons.append("G2 dual-scan reported non-zero findings")
    if not checks["trial_rule0_passed"] or not checks["cases_rule0_passed"]:
        reasons.append("Rule 0 Firewall blocked one or more artifacts")
    if not checks["tools_smoke_passed"]:
        reasons.append("One or more generated diagnostic CLI tools failed smoke tests")
    if not checks["zero_regression_on_baseline_passed"]:
        reasons.append(f"Regressed on Baseline-passed cases: {regressions_on_baseline_passed}")
    if neg_boundary_regressions:
        reasons.append(f"Negative-boundary new regression: {neg_boundary_regressions}")
    if neg_boundary_unmet:
        reasons.append(f"Negative-boundary threshold unmet (non-regression): {neg_boundary_unmet}")
    if not checks["fork_non_degraded"]:
        reasons.append(
            f"Research fork degraded (fork_passed {b_fork_pass}->{t_fork_pass}/{total_forks}, "
            f"delta_fork_score={delta_fork_score:+.2f}; negative-boundary gains cannot offset fork loss)"
        )
    if not checks["strict_fork_improvement"]:
        reasons.append(
            f"Fork improvement gate unmet (fork_passed {b_fork_pass}->{t_fork_pass}/{total_forks}, "
            f"delta_fork_score={delta_fork_score:+.2f}, delta_total_score={delta_total_score:+.2f})"
        )

    evo_usage = evo.get("usage") or {}
    rep_usage = replay.get("usage") or {}
    combined_tokens = int(evo_usage.get("total_tokens", 0)) + int(rep_usage.get("total_tokens", 0))
    combined_cost = round(
        float(evo_usage.get("estimated_cost_usd", 0.0)) + float(rep_usage.get("estimated_cost_usd", 0.0)),
        6,
    )

    gate_report: dict[str, Any] = {
        "schema": "replay-evo-ab-gate-report-v1",
        "verdict": verdict,
        "dry_run": dry_run,
        "auto_apply": False,
        "checks": checks,
        "failed_checks": failed_checks,
        "refusal_reasons": reasons,
        "evidence_binding": {
            "cases_sha256_actual": actual_cases_sha256,
            "cases_sha256_replay": replay.get("cases_sha256"),
            "trial_manifest_sha256_actual": actual_manifest_sha256,
            "trial_manifest_sha256_replay": replay.get("trial_manifest_sha256"),
            "trial_artifacts_sha256_actual": actual_trial_artifacts_sha256,
            "trial_artifacts_sha256_manifest": evo_art_sha,
            "expected_case_count": len(expected_case_ids),
            "observed_case_count": len(seen_case_ids),
            "coverage_errors": coverage_errors,
            "retrieval_errors": top_retrieval_errors,
        },
        "metrics": {
            "all_passed_baseline": b_all_pass,
            "all_passed_trial": t_all_pass,
            "all_total_cases": len(valid_rows),
            "fork_passed_baseline": b_fork_pass,
            "fork_passed_trial": t_fork_pass,
            "fork_total_cases": total_forks,
            "neg_passed_baseline": b_neg_pass,
            "neg_passed_trial": t_neg_pass,
            "neg_total_cases": total_negs,
            "total_score_baseline": b_total_score,
            "total_score_trial": t_total_score,
            "delta_total_score": delta_total_score,
            "fork_score_baseline": b_fork_score,
            "fork_score_trial": t_fork_score,
            "delta_fork_score": delta_fork_score,
            "fork_flips_gain": fork_flips_gain,
            "fork_flips_loss": fork_flips_loss,
            "regressions_on_baseline_passed": regressions_on_baseline_passed,
            "neg_boundary_regressions": neg_boundary_regressions,
            "neg_boundary_unmet": neg_boundary_unmet,
            "neg_boundary_failures": neg_boundary_failures,
        },
        "models": {
            "evolve_model": evo.get("evolve_model"),
            "eval_model": replay.get("eval_model"),
            "judge_model": replay.get("judge_model"),
            "heterogeneous_judge": replay.get("heterogeneous_judge"),
            "same_model_debug": bool(replay.get("same_model_debug")),
        },
        "security_audit": {
            "trial": trial_sec.to_dict(),
            "cases": cases_sec.to_dict(),
        },
        "tools_smoke": tools_smoke,
        "cost_summary": {
            "evolve_usage": evo_usage,
            "replay_usage": rep_usage,
            "combined_total_tokens": combined_tokens,
            "combined_estimated_cost_usd": combined_cost,
            "replay_elapsed_s": replay.get("elapsed_s"),
        },
        "case_comparison": [
            {
                "case_id": r["case_id"],
                "category": r["category"],
                "title": r.get("title", ""),
                "baseline_score": r["baseline"]["combined_score"],
                "baseline_l1_pass": r["baseline"]["layer1"]["passed"],
                "baseline_l2_score": r["baseline"]["layer2"]["score"],
                "baseline_passed": r["baseline"]["passed"],
                "trial_score": r["trial"]["combined_score"],
                "trial_l1_pass": r["trial"]["layer1"]["passed"],
                "trial_l2_score": r["trial"]["layer2"]["score"],
                "trial_passed": r["trial"]["passed"],
                "delta_score": r.get("delta_combined_score", round(r["trial"]["combined_score"] - r["baseline"]["combined_score"], 2)),
                "pass_transition": r.get("pass_transition", ""),
                "trial_retrieved_cards": r["trial"].get("retrieved_card_ids") or [],
                "trial_retrieval_status": r["trial"].get("retrieval_status", "ok"),
                "baseline_rationale": r["baseline"]["layer2"].get("rationale", ""),
                "trial_rationale": r["trial"]["layer2"].get("rationale", ""),
            }
            for r in valid_rows
        ],
    }

    reports_dir = trial_root_p / "reports"
    if reports_dir.is_symlink():
        raise SymlinkRejectedError(f"Reports directory cannot be a symlink: {reports_dir}")
    reports_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(reports_dir, 0o700)

    json_out = reports_dir / "AB_GATE_REPORT.json"
    _atomic_write_text(json_out, json.dumps(gate_report, ensure_ascii=False, indent=2), mode=0o600)

    md_out = reports_dir / "AB_GATE_REPORT.md"
    _atomic_write_text(md_out, _render_markdown_report(gate_report, evo), mode=0o600)

    gate_report["report_paths"] = {"json": str(json_out), "markdown": str(md_out)}
    return gate_report


def _render_markdown_report(report: dict[str, Any], evo: dict[str, Any]) -> str:
    m = report["metrics"]
    c = report["cost_summary"]
    t_sec = report["security_audit"]["trial"]
    eb = report["evidence_binding"]
    lines = [
        "# A/B 回放门禁报告与试用区转正候选单",
        "",
        f"- **最终门禁判定**: `{report['verdict']}` (`dry_run={report['dry_run']}`, `auto_apply=False`)",
        f"- **评测模型 / 独立裁判模型**: `{report['models']['eval_model']}` / `{report['models']['judge_model']}`（异构裁判=`{report['models']['heterogeneous_judge']}`）",
        f"- **证据绑定**: `cases_sha256={str(eb['cases_sha256_actual'])[:12]}`, `manifest_sha256={str(eb['trial_manifest_sha256_actual'])[:12]}`, 覆盖题数=`{eb['observed_case_count']}/{eb['expected_case_count']}`",
        f"- **总通过数**: Baseline `{m['all_passed_baseline']}/{m['all_total_cases']}` → Trial `{m['all_passed_trial']}/{m['all_total_cases']}`",
        f"- **科研分叉题通过数**: Baseline `{m['fork_passed_baseline']}/{m['fork_total_cases']}` → Trial `{m['fork_passed_trial']}/{m['fork_total_cases']}`",
        f"- **负边界题通过数**: Baseline `{m['neg_passed_baseline']}/{m['neg_total_cases']}` → Trial `{m['neg_passed_trial']}/{m['neg_total_cases']}`（新增退化=`{len(m['neg_boundary_regressions'])}`，未达标非退化=`{len(m['neg_boundary_unmet'])}`）",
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
            f"(positive=`{tinfo.get('positive_verdict')}`, negative=`{tinfo.get('negative_verdict')}`, pending=`{tinfo.get('pending_verdict')}`)"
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
        note = str(r["trial_rationale"]).replace("|", "/")
        lines.append(
            f"| `{r['case_id']}` | `{r['category']}` | {b_str} | {t_str} | {r['delta_score']:+.2f} | `{r['pass_transition']}` | `{cards_str}` | {note} |"
        )
    lines.append("")
    return "\n".join(lines)
