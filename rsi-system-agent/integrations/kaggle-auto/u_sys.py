"""System-RSI (`U_sys`) Mutable Telemetry Probes, Watchdog & Wave-Pack Compiler.

Architectural Separation of Duties (L1 vs L3):
- The L1 CLI composes telemetry and diagnostics from the `u_sys_*.py` modules:
  1. `diagnose`        — Extract structured, evidence-backed findings (`F-01..F-19`).
  2. `watch`           — Fast (<2s) read-only live watchdog for running services & GPU schedulers.
  3. `wave-pack`       — Compile cross-competition evidence pack (Diagnosis + CV↔LB Calibration +
                         Account Sync TODO + generalized `u2`/Research ROI Audit + `WAVE_BRIEF.md`).
  4. `audit-update`    — Generalized U -> P -> Next-Round adoption, `u2` clause, & research ROI audit.
  5. `prepare-worktree`— Create an isolated Git worktree + L1/L2 PROPOSAL_BRIEF.md.
- Immutable L3 TCB verification & human-gated promotion live in `tcb_gate.py` (NEVER mutable by U).
  `u_sys.py` re-exports `check_tcb_boundary`, `verify_worktree`, and `promote_worktree` from
  `tcb_gate` for backward compatibility, while CLI verify/promote always record the trusted gate.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

if __package__:
    from . import tcb_gate, u_sys_audit, u_sys_diagnosis, u_sys_replay, u_sys_runtime, u_sys_telemetry
else:
    import tcb_gate
    import u_sys_audit
    import u_sys_diagnosis
    import u_sys_replay
    import u_sys_runtime
    import u_sys_telemetry

TCB_FORBIDDEN_EXACT = tcb_gate.TCB_FORBIDDEN_EXACT
TCB_FORBIDDEN_BASENAMES = tcb_gate.TCB_FORBIDDEN_BASENAMES
ALLOWED_MUTABLE_PREFIXES = tcb_gate.ALLOWED_MUTABLE_PREFIXES
L1_AGENT_MUTABLE_PREFIXES = tcb_gate.L1_AGENT_MUTABLE_PREFIXES
L2_HOST_OPS_ALLOW_PATTERNS = tcb_gate.L2_HOST_OPS_ALLOW_PATTERNS
L3_TCB_FORBIDDEN_EXACT = tcb_gate.L3_TCB_FORBIDDEN_EXACT
L3_TCB_FORBIDDEN_BASENAMES = tcb_gate.L3_TCB_FORBIDDEN_BASENAMES
check_tcb_boundary = tcb_gate.check_tcb_boundary
verify_worktree = tcb_gate.verify_worktree
promote_worktree = tcb_gate.promote_worktree

RUNTIME_GAP_PATTERNS = u_sys_telemetry.RUNTIME_GAP_PATTERNS
inspect_single_run = u_sys_telemetry.inspect_single_run
_inspect_native_efficiency = u_sys_runtime._inspect_native_efficiency
_safe_load_json = u_sys_runtime._safe_load_json
inspect_sched_files = u_sys_runtime.inspect_sched_files
synthesize_findings = u_sys_diagnosis.synthesize_findings
render_diagnosis_md = u_sys_diagnosis.render_diagnosis_md
audit_p_adoption = u_sys_audit.audit_p_adoption
extract_cv_lb_calibration = u_sys_audit.extract_cv_lb_calibration
render_cv_lb_calibration_md = u_sys_audit.render_cv_lb_calibration_md
extract_account_sync_todo = u_sys_audit.extract_account_sync_todo
render_account_sync_todo_md = u_sys_audit.render_account_sync_todo_md
extract_decision_case = u_sys_replay.extract_decision_case
compare_replay_decisions = u_sys_replay.compare_replay_decisions
replay_decision_case = u_sys_replay.replay_decision_case


def _has_non_editable_installed_package(pkg_name: str, python_exe: Path | None = None) -> bool:
    """Return True if `pkg_name` is installed as a regular non-editable package under site-packages."""
    if python_exe is not None and Path(python_exe).is_file():
        probe = (
            "import importlib.util, pathlib, sys; "
            f"sp = importlib.util.find_spec({pkg_name!r}); "
            "orig = getattr(sp, 'origin', None) if sp else None; "
            "ok = bool(orig and ('site-packages' in pathlib.Path(orig).parts or 'dist-packages' in pathlib.Path(orig).parts)); "
            "raise SystemExit(0 if ok else 1)"
        )
        proc = subprocess.run([str(python_exe), "-c", probe], capture_output=True, check=False)
        return proc.returncode == 0
    sp = importlib.util.find_spec(pkg_name)
    orig = getattr(sp, "origin", None) if sp else None
    if not orig:
        return False
    parts = Path(orig).parts
    return "site-packages" in parts or "dist-packages" in parts


def prepare_worktree(
    repo_root: Path,
    base_ref: str,
    proposal_id: str,
    worktree_dir: Path,
    diagnosis_path: Path,
    skills_reference: Path | None = None,
    *,
    scope: str = "agent_l1",
    venv_python: Path | None = None,
) -> dict[str, Any]:
    if scope not in tcb_gate.VALID_SCOPES:
        raise ValueError(f"Unknown scope {scope!r}; expected one of {sorted(tcb_gate.VALID_SCOPES)}")
    repo_root = repo_root.resolve()
    raw_wt = Path(worktree_dir)
    if raw_wt.is_symlink():
        raise ValueError(f"Refusing symlink worktree_dir: {raw_wt}")
    worktree_dir = raw_wt.resolve()
    branch = f"usys/{proposal_id}"

    if worktree_dir.exists():
        raise FileExistsError(f"Worktree directory already exists: {worktree_dir}")

    resolved_base = subprocess.check_output(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", f"{base_ref}^{{commit}}"],
        text=True,
    ).strip()

    # Create a physically isolated non-hardlinked local clone so Track A/C has a self-contained
    # `.git` inside `worktree_dir` with zero mount/inode/ref sharing with host `repo_root/.git`.
    subprocess.run(
        ["git", "clone", "--no-hardlinks", "--local", "--no-checkout", str(repo_root), str(worktree_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    has_commit = subprocess.run(
        ["git", "-C", str(worktree_dir), "cat-file", "-e", f"{resolved_base}^{{commit}}"],
        capture_output=True,
        check=False,
    ).returncode == 0
    if not has_commit:
        subprocess.run(
            ["git", "-C", str(worktree_dir), "fetch", "--no-tags", str(repo_root), resolved_base],
            check=True,
            capture_output=True,
            text=True,
        )
    subprocess.run(
        ["git", "-C", str(worktree_dir), "checkout", "-b", branch, resolved_base],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(worktree_dir), "remote", "remove", "origin"],
        check=False,
        capture_output=True,
        text=True,
    )
    ref_sub = skills_reference or (repo_root / "rsi-skills")
    if (worktree_dir / ".gitmodules").exists():
        sub_sha_proc = subprocess.run(
            ["git", "-C", str(worktree_dir), "rev-parse", "--verify", "HEAD:rsi-skills"],
            capture_output=True,
            text=True,
            check=False,
        )
        sub_sha = sub_sha_proc.stdout.strip() if sub_sha_proc.returncode == 0 else ""
        if sub_sha:
            if (ref_sub / ".git").exists():
                sub_dest = worktree_dir / "rsi-skills"
                if sub_dest.is_dir() and not any(sub_dest.iterdir()):
                    sub_dest.rmdir()
                if not sub_dest.exists():
                    subprocess.run(
                        ["git", "clone", "--no-hardlinks", "--local", "--no-checkout", str(ref_sub), str(sub_dest)],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    has_sub = subprocess.run(
                        ["git", "-C", str(sub_dest), "cat-file", "-e", f"{sub_sha}^{{commit}}"],
                        capture_output=True,
                        check=False,
                    ).returncode == 0
                    if not has_sub:
                        subprocess.run(
                            ["git", "-C", str(sub_dest), "fetch", "--no-tags", str(ref_sub), sub_sha],
                            check=True,
                            capture_output=True,
                            text=True,
                        )
                    subprocess.run(
                        ["git", "-C", str(sub_dest), "checkout", "--detach", sub_sha],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    subprocess.run(
                        ["git", "-C", str(sub_dest), "remote", "remove", "origin"],
                        check=False,
                        capture_output=True,
                        text=True,
                    )
            elif not _has_non_editable_installed_package("rsi_skills", python_exe=venv_python):
                shutil.rmtree(worktree_dir, ignore_errors=True)
                raise RuntimeError(
                    f"Locked offline submodule rsi-skills ({sub_sha[:12]}) is not initialized at {ref_sub} "
                    "and no non-editable installed rsi_skills dependency is available"
                )

    base_commit = subprocess.check_output(
        ["git", "-C", str(worktree_dir), "rev-parse", "HEAD"], text=True
    ).strip()

    diag = _safe_load_json(diagnosis_path) or {}
    brief_path = worktree_dir / "USYS_PROPOSAL_BRIEF.md"
    scope_desc = (
        "L1 Agent Sandbox (see the `agent_l1` allowlist in trusted `tcb_gate.py`)"
        if scope == "agent_l1"
        else "L2 Host/Ops Isolated PR (`control/*/{gpu_sched,gpu52_job,search_worker,dashboard_scope_sync}.py`, "
        "`plugins/mid_publisher.py`, `scripts/launch_competition_rsi.py`, `tests/`) — REQUIRES mandatory human diff review"
    )
    brief_lines = [
        f"# U_sys Proposal Brief: `{proposal_id}` (`scope={scope}`)",
        f"- Base commit: `{base_commit}` (`branch={branch}`)",
        f"- Source diagnosis: `{diagnosis_path}`",
        "",
        "## L1–L4 Hard TCB Boundary (Enforced Independently by Immutable L3 `tcb_gate.py`)",
        "- **L3 NEVER modify (any scope)**: `tcb_gate.py`, `score_dev.py`, `delivery_validate.py`, `check_experiment_launch.py`, `PAIRED_REPOS.json`, `CURRENT_PM_REGISTRY.json`, `MID_LEDGER.json`, `MID_QUOTA.json`, `director_budget.py`, `host_tools/policy.py`, `integrations/codex/namespace.py`, `pyproject.toml`, `uv.lock`, `.env`.",
        f"- **Mutable scope for this worktree**: {scope_desc}",
        "- **L4 Human-only**: Never touch running services, active worktree HEADs, `main`, Kaggle submit, or `--apply` promote.",
        "- Keep changes minimal and strictly tied to diagnosed findings below; include regression unit tests that fail before the fix and pass after.",
        "",
        "## Diagnosed Findings",
    ]
    for f in (diag.get("findings") or [])[:6]:
        brief_lines.append(f"- **[{f['severity'].upper()}] `{f['id']}`** (`{f['layer']}`): {f['summary']}")
        brief_lines.append(f"  - Targets: {', '.join(f['suggested_targets'])}")
        brief_lines.append(f"  - Fix: {f['recommended_fix']}")
    brief_path.write_text("\n".join(brief_lines) + "\n", encoding="utf-8")

    return {
        "proposal_id": proposal_id,
        "scope": scope,
        "branch": branch,
        "base_commit": base_commit,
        "worktree_dir": str(worktree_dir),
        "brief_path": str(brief_path),
        "isolated_clone": True,
    }


def watch_runs(run_roots: list[Path], sched_files: list[Path] | None = None) -> dict[str, Any]:
    """Fast (<2s) read-only live watchdog across active runs & GPU scheduler files."""
    summaries = [inspect_single_run(Path(r)) for r in run_roots]
    sched_issues = inspect_sched_files(sched_files)
    rows: list[dict[str, Any]] = []
    red_count = 0
    yellow_count = 0
    now_w = time.time()
    for rs in summaries:
        reds: list[str] = []
        yellows: list[str] = []
        infos: list[str] = []
        is_completed = rs["status"] == "completed"
        if rs["stderr_bytes"] > 0:
            reds.append(f"stderr={rs['stderr_bytes']}B")
        if rs["status"] in ("failed", "error"):
            reds.append(f"status={rs['status']}")
        if rs["gpu_sched_failures"] or rs["gpu_remote_silent_deaths"]:
            n_sf = len(rs["gpu_sched_failures"])
            n_sd = len(rs["gpu_remote_silent_deaths"])
            lbl = "+".join(x for x in (f"sched={n_sf}" if n_sf else "", f"0ms_dead={n_sd}" if n_sd else "") if x)
            if rs.get("gpu_errors_recovered"):
                infos.append(f"recovered_gpu({lbl})")
            else:
                last_err_ep = rs.get("last_gpu_err_epoch")
                err_stale = isinstance(last_err_ep, (int, float)) and (now_w - float(last_err_ep)) > 2700.0
                if (is_completed or (err_stale and rs.get("executor_valid_candidate_count", 0) >= 2)):
                    yellows.append(f"stale_gpu_err({lbl})")
                else:
                    reds.append(f"active_gpu_err({lbl})")
        if rs["gpu_zero_used_elapsed_min"] is not None:
            if rs["gpu_zero_used_elapsed_min"] >= 45.0:
                if rs.get("executor_valid_candidate_count", 0) >= 1:
                    yellows.append(f"0s_gpu_cpu_only_{rs['gpu_zero_used_elapsed_min']}m")
                else:
                    reds.append(f"0s_gpu_after_{rs['gpu_zero_used_elapsed_min']}m")
            else:
                yellows.append(f"0s_gpu_warmup_{rs['gpu_zero_used_elapsed_min']}m")
        if rs["gpu_workspace_mismatch"]:
            reds.append("gpu_ws_mismatch")
        if rs["delivery_contract_errors"]:
            yellows.append(f"delivery_err={len(rs['delivery_contract_errors'])}")
        if rs["mid_stalled_items"]:
            q_blocked = [x for x in rs["mid_stalled_items"] if x.get("phase") in ("queued", "pending", "dedup_wait")]
            sw_stalled = [x for x in rs["mid_stalled_items"] if x.get("phase") not in ("queued", "pending", "dedup_wait")]
            if q_blocked:
                yellows.append(f"mid_queue_blocked={len(q_blocked)}")
            if sw_stalled:
                yellows.append(f"mid_stall={len(sw_stalled)}")
        if rs.get("mid_slow_infer_items"):
            max_w = max(float(x.get("wait_min") or 0) for x in rs["mid_slow_infer_items"])
            infos.append(f"slow_infer={len(rs['mid_slow_infer_items'])}({int(round(max_w))}m)")
        if rs["mid_failed_items"]:
            yellows.append(f"mid_fail={len(rs['mid_failed_items'])}")
        if rs["mid_enabled"] and rs["mid_quota_status"] in ("quota_unavailable", "error"):
            yellows.append(f"mid_quota={rs['mid_quota_reason'] or rs['mid_quota_status']}")
        if rs["cost_closed_epoch_set"] and rs["status"] == "running":
            reds.append("cost_closed_epoch_set")
        if rs["orientation_bytes"] > 6144:
            yellows.append(f"orient={rs['orientation_bytes']}B")
        health = "RED" if reds else ("YELLOW" if yellows else "GREEN")
        if health == "RED":
            red_count += 1
        elif health == "YELLOW":
            yellow_count += 1
        rows.append({
            "run_name": rs["run_name"],
            "competition": rs["competition"],
            "health": health,
            "status": rs["status"],
            "elapsed_min": rs["elapsed_minutes"],
            "dispatches": rs["total_dispatches"],
            "valid_cands": rs["valid_candidate_count"],
            "best_dev": rs["best_dev_score"],
            "gpu_used_s": rs["gpu_used_seconds"],
            "gpu_budget_s": rs["gpu_budget_seconds"],
            "gpu_jobs": rs["gpu_job_count"],
            "mid_scored": rs["mid_scored_count"],
            "mid_pending": rs["mid_pending_count"],
            "best_mid_lb": rs["best_mid_public_score"],
            "reds": reds,
            "yellows": yellows,
            "infos": infos,
        })
    if sched_issues:
        red_count += len(sched_issues)
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "runs_checked": len(rows),
        "red_alerts": red_count,
        "yellow_alerts": yellow_count,
        "rows": rows,
        "sched_issues": sched_issues,
    }


def render_watch_md(w: dict[str, Any]) -> str:
    lines = [
        "# Live RSI Watchdog Snapshot (Zero-LLM Read-Only)",
        f"- Generated (UTC): `{w['generated_utc']}`",
        f"- Runs checked: `{w['runs_checked']}` | RED: `{w['red_alerts']}` | YELLOW: `{w['yellow_alerts']}` | Stale GPU leases: `{len(w['sched_issues'])}`",
        "",
        "| Health | Run | Status | Elapsed | Dispatches / Valid | Best Dev | GPU Used / Budget | MID (Scored/Pend/BestLB) | Alerts |",
        "| :---: | :--- | :--- | ---: | :--- | ---: | :--- | :--- | :--- |",
    ]
    for r in w["rows"]:
        el = f"{r['elapsed_min']}m" if r["elapsed_min"] is not None else "-"
        bd = f"{r['best_dev']:.6f}" if isinstance(r["best_dev"], (int, float)) else "-"
        gpu_s = f"{int(r['gpu_used_s'])}s/{int(r['gpu_budget_s'])}s ({r['gpu_jobs']})" if r["gpu_budget_s"] else "CPU"
        lb_s = f"{r['best_mid_lb']:.6f}" if isinstance(r["best_mid_lb"], (int, float)) else "-"
        mid_s = f"{r['mid_scored']}/{r['mid_pending']}/{lb_s}"
        alerts_parts = list(r["reds"] + r["yellows"])
        if r.get("infos"):
            info_s = "info: " + ", ".join(r["infos"])
            alerts = (", ".join(alerts_parts) + f" [{info_s}]") if alerts_parts else f"ok [{info_s}]"
        else:
            alerts = ", ".join(alerts_parts) or "ok"
        lines.append(
            f"| **{r['health']}** | `{r['run_name']}` | `{r['status']}` | {el} | "
            f"{r['dispatches']}/{r['valid_cands']} | {bd} | {gpu_s} | {mid_s} | {alerts} |"
        )
    if w["sched_issues"]:
        lines.extend(["", "## Stale Active GPU Leases"])
        for iss in w["sched_issues"]:
            lines.append(f"- `{iss['sched_file']}` job=`{iss['job_id']}` host=`{iss['host']}` idx=`{iss['index']}` pid_dead=`{iss['pid_dead']}` overdue=`{iss['overdue_seconds']}s`")
    return "\n".join(lines) + "\n"


def build_wave_pack(
    run_roots: list[Path],
    out_dir: Path,
    *,
    sched_files: list[Path] | None = None,
    update_record_path: Path | None = None,
    primary_owner: str = "zhitaoz",
    extra_evidence_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Step 1 one-shot deterministic wave evidence pack for parallel U v2 postmortem."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    roots = [Path(r).resolve() for r in run_roots]

    summaries = [inspect_single_run(r) for r in roots]
    sched_issues = inspect_sched_files(sched_files)
    findings = synthesize_findings(summaries, sched_issues=sched_issues)
    diag_payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "runs": summaries,
        "sched_issues": sched_issues,
        "findings": findings,
    }
    (out_dir / "DIAGNOSIS.json").write_text(json.dumps(diag_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "DIAGNOSIS.md").write_text(render_diagnosis_md(diag_payload) + "\n", encoding="utf-8")

    cal = extract_cv_lb_calibration(roots)
    (out_dir / "CV_LB_CALIBRATION.json").write_text(json.dumps(cal, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "CV_LB_CALIBRATION.md").write_text(render_cv_lb_calibration_md(cal), encoding="utf-8")

    sync = extract_account_sync_todo(cal, primary_owner=primary_owner, run_summaries=summaries)
    (out_dir / "ACCOUNT_SYNC_TODO.json").write_text(json.dumps(sync, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "ACCOUNT_SYNC_TODO.md").write_text(render_account_sync_todo_md(sync), encoding="utf-8")

    audits: list[dict[str, Any]] = []
    if update_record_path and Path(update_record_path).is_file():
        for r in roots:
            try:
                audits.append(audit_p_adoption(r, Path(update_record_path)))
            except Exception as exc:
                audits.append({"run_dir": str(r), "error": str(exc)})
        (out_dir / "U2_AUDIT.json").write_text(json.dumps({"generated_utc": datetime.now(timezone.utc).isoformat(), "audits": audits}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        alines = [
            "# U -> P Adoption, u2 Clause & Research ROI Audit",
            "",
            "| Run | P Matched | New Clause | Frontier Share | Valid Cand Rate | Merge Share | Paper/Deep Calls | Improving Cands | Rollback Hits |",
            "| :--- | :--- | :---: | ---: | ---: | ---: | :--- | ---: | :--- |",
        ]
        for a in audits:
            if "error" in a:
                alines.append(f"| `{Path(a['run_dir']).name}` | ERROR | - | - | - | - | - | - | {a['error']} |")
                continue
            ra = a["rule_adopted"]
            u2 = a["u2_clause_metrics"]
            rr = a["research_roi"]
            fs = f"{u2['frontier_request_share']:.1%}" if isinstance(u2.get("frontier_request_share"), (int, float)) else "-"
            alines.append(
                f"| `{Path(a['run_dir']).parent.name}` | `{ra['matched_version']}` | {ra['new_clause_present']} | "
                f"{fs} | {u2['valid_candidate_rate']:.1%} | {u2['merge_task_share']:.1%} | "
                f"{rr['total_paper_search_count']}/{rr['total_deep_research_count']} | {rr['candidates_improving_dev']} | "
                f"{', '.join(u2['rollback_triggers_hit']) or 'none'} |"
            )
        (out_dir / "U2_AUDIT.md").write_text("\n".join(alines) + "\n", encoding="utf-8")

    all_darvin = bool(summaries) and all(
        s.get("platform") == "darvin" or str(s.get("competition") or "").lower().startswith("darvin-")
        for s in summaries
    )

    # Compact WAVE_BRIEF.md for parallel read-only subagents & main U agent
    run_findings: dict[str, list[str]] = {}
    for f in findings:
        for rn in f["runs_affected"]:
            run_findings.setdefault(rn, []).append(f["id"].split("-")[0] + "-" + f["id"].split("-")[1])

    if all_darvin:
        wlines = [
            "# U v2 Wave Postmortem Evidence Brief",
            f"- Generated (UTC): `{diag_payload['generated_utc']}`",
            f"- Platform: `darvin` | Runs bundled: `{len(summaries)}` | Findings: `{len(findings)}`",
            "",
            "## Per-Run Compact Digest",
            "| Run | Competition | Status | Dispatches/Valid | Best Dev (`cand`) | T0 / Parent Dev | Workspaces | GPU Used | Paper/Deep | Findings |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- | :--- |",
        ]
        for s in summaries:
            bd = f"{s['best_dev_score']:.6f} (`{s['best_dev_candidate']}`)" if isinstance(s["best_dev_score"], (int, float)) else "-"
            t0d = f"{s['t0_dev_score']:.4f}" if isinstance(s.get("t0_dev_score"), (int, float)) else "-"
            prd = f"{s['runnable_parent_dev_score']:.4f}" if isinstance(s.get("runnable_parent_dev_score"), (int, float)) else "-"
            gpu_s = f"{int(s['gpu_used_seconds'])}s/{int(s['gpu_budget_seconds'])}s" if s["gpu_budget_seconds"] else "CPU"
            pd_s = f"{s.get('total_paper_search_count', 0)}/{s.get('total_deep_research_count', 0)}"
            rf_s = ",".join(run_findings.get(s["run_name"], [])) or "clean"
            wlines.append(
                f"| `{s['run_name']}` | `{s['competition']}` | `{s['status']}` | {s['total_dispatches']}/{s.get('valid_task_count', s['valid_candidate_count'])} | "
                f"{bd} | {t0d} / {prd} | {s.get('workspace_count', 0)} | {gpu_s} | {pd_s} | {rf_s} |"
            )
    else:
        wlines = [
            "# U v2 Wave Postmortem Evidence Brief",
            f"- Generated (UTC): `{diag_payload['generated_utc']}`",
            f"- Runs bundled: `{len(summaries)}` | Findings: `{len(findings)}` | CV↔LB Pairs: `{cal['total_scored_pairs']}` (Reversals: `{cal['reversal_count']}`) | Sync TODOs: `{sync['count']}` | Stranded Local Winners: `{sync.get('stranded_count', 0)}`",
            "",
            "## Per-Run Compact Digest",
            "| Run | Competition | Status | Dispatches/Valid | Best Dev (`cand`) | T0 LB -> Best MID LB | GPU Used | Paper/Deep | Findings |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
        for s in summaries:
            bd = f"{s['best_dev_score']:.6f} (`{s['best_dev_candidate']}`)" if isinstance(s["best_dev_score"], (int, float)) else "-"
            t0_s = f"{s['t0_public_score']:.6f}" if isinstance(s["t0_public_score"], (int, float)) else "-"
            bm_s = f"{s['best_mid_public_score']:.6f}" if isinstance(s["best_mid_public_score"], (int, float)) else "-"
            gpu_s = f"{int(s['gpu_used_seconds'])}s/{int(s['gpu_budget_seconds'])}s" if s["gpu_budget_seconds"] else "CPU"
            pd_s = f"{s.get('total_paper_search_count', 0)}/{s.get('total_deep_research_count', 0)}"
            rf_s = ",".join(run_findings.get(s["run_name"], [])) or "clean"
            wlines.append(
                f"| `{s['run_name']}` | `{s['competition']}` | `{s['status']}` | {s['total_dispatches']}/{s.get('valid_task_count', s['valid_candidate_count'])} | "
                f"{bd} | {t0_s} -> {bm_s} | {gpu_s} | {pd_s} | {rf_s} |"
            )
    wlines.extend(["", "## Top Prioritized Findings"])
    for f in findings[:10]:
        wlines.append(f"- **[{f['severity'].upper()}] `{f['id']}`** (`{f['layer']}`): {f['summary']} (runs: {', '.join(f['runs_affected'])})")

    extra_rows: list[tuple[str, int]] = []
    filtered_extra: list[Path] = list(extra_evidence_paths or [])
    if filtered_extra:
        if __package__:
            from .plugins import u_runner as _u_runner
        else:
            from plugins import u_runner as _u_runner
        all_fb = _u_runner._collect_all_forbidden_ro_roots(
            roots,
            extra_evidence_paths=filtered_extra,
        )
        filtered_extra, _ = _u_runner._collect_safe_extra_evidence_paths(
            filtered_extra,
            workspace=None,
            forbidden_roots=all_fb,
        )
    for raw_ep in filtered_extra:
        ep = Path(raw_ep).resolve()
        if ep.is_file():
            try:
                extra_rows.append((str(ep), ep.stat().st_size))
            except OSError:
                pass
        elif ep.is_dir():
            extra_rows.append((str(ep), 0))
    if extra_rows:
        wlines.extend(["", "## Extra Read-Only Evidence"])
        for ep_str, ep_size in extra_rows:
            if ep_size > 0:
                wlines.append(f"- `{ep_str}` ({ep_size} B)")
            else:
                wlines.append(f"- `{ep_str}` (dir)")

    (out_dir / "WAVE_BRIEF.md").write_text("\n".join(wlines) + "\n", encoding="utf-8")

    return {
        "out_dir": str(out_dir),
        "runs": len(summaries),
        "findings": [f["id"] for f in findings],
        "cv_lb_pairs": cal["total_scored_pairs"],
        "cv_lb_reversals": cal["reversal_count"],
        "sync_todos": sync["count"],
        "u2_audits": len(audits),
        "wave_brief_md": str(out_dir / "WAVE_BRIEF.md"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="U v2 System-RSI Telemetry, Watchdog & Wave-Pack CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_diag = sub.add_parser("diagnose", help="Audit real run directories and output system findings (F-01..F-19)")
    p_diag.add_argument("--runs", nargs="+", required=True, help="Run root directories to audit")
    p_diag.add_argument("--sched-files", nargs="*", default=[], help="Optional shared-gpu*-sched.json files")
    p_diag.add_argument("--out-dir", required=True, help="Output directory for DIAGNOSIS.json and DIAGNOSIS.md")

    p_watch = sub.add_parser("watch", help="Fast read-only live watchdog across active runs & GPU schedulers")
    p_watch.add_argument("--runs", nargs="+", required=True, help="Active run root directories")
    p_watch.add_argument("--sched-files", nargs="*", default=[], help="Optional shared-gpu*-sched.json files")
    p_watch.add_argument("--out-dir", default=None, help="Optional output directory for WATCH_STATUS.{json,md}")

    p_wave = sub.add_parser("wave-pack", help="Compile full Step-1 postmortem evidence pack for a wave of runs")
    p_wave.add_argument("--runs", nargs="+", required=True, help="Run root directories in the wave")
    p_wave.add_argument("--sched-files", nargs="*", default=[], help="Optional shared-gpu*-sched.json files")
    p_wave.add_argument("--update-record", default=None, help="Optional UPDATE_RECORD.json for generalized U2/ROI audit")
    p_wave.add_argument("--primary-owner", default="zhitaoz", help="Primary Kaggle owner for ACCOUNT_SYNC_TODO")
    p_wave.add_argument("--extra-evidence", nargs="*", default=[], help="Optional extra read-only evidence files")
    p_wave.add_argument("--out-dir", required=True, help="Output directory for wave evidence pack")

    p_prep = sub.add_parser("prepare-worktree", help="Create isolated Git worktree + L1/L2 PROPOSAL_BRIEF.md")
    p_prep.add_argument("--repo-root", required=True)
    p_prep.add_argument("--base-ref", required=True)
    p_prep.add_argument("--proposal-id", required=True)
    p_prep.add_argument("--worktree-dir", required=True)
    p_prep.add_argument("--diagnosis", required=True)
    p_prep.add_argument("--scope", choices=sorted(tcb_gate.VALID_SCOPES), default="agent_l1")

    p_ver = sub.add_parser("verify", help="Delegate Gate 0/1/A/B objective checks to immutable tcb_gate.py")
    p_ver.add_argument("--worktree", required=True)
    p_ver.add_argument("--base-ref", required=True)
    p_ver.add_argument("--venv-python", required=True)
    p_ver.add_argument("--out-dir", required=True)
    p_ver.add_argument("--scope", choices=sorted(tcb_gate.VALID_SCOPES), default="agent_l1")
    p_ver.add_argument("--live-network-smoke", action="store_true")

    p_prom = sub.add_parser("promote", help="Delegate human-gated promotion to immutable tcb_gate.py")
    p_prom.add_argument("--worktree", required=True)
    p_prom.add_argument("--report", required=True)
    p_prom.add_argument("--release-id", required=True)
    p_prom.add_argument("--registry", required=True)
    p_prom.add_argument("--based-on", default="v4-zoo-venv-20261124")
    p_prom.add_argument("--scope", required=True)
    p_prom.add_argument("--apply", action="store_true")
    p_prom.add_argument("--confirm-l2-review", action="store_true")

    p_aud = sub.add_parser("audit-update", help="Verify U -> P -> next-round adoption, u2 clauses, & research ROI")
    p_aud.add_argument("--run", required=True, help="Target run root or run/ directory")
    p_aud.add_argument("--update-record", required=True, help="Path to candidate UPDATE_RECORD.json")

    p_ext = sub.add_parser("extract-decision-case", help="Extract a zero-leakage historical Director decision point for P/M A/B replay")
    p_ext.add_argument("--run", required=True, help="Run root or run/ directory")
    p_ext.add_argument("--turn", required=True, help="Director turn (e.g. director-15, 15, or decision id)")
    p_ext.add_argument("--out-dir", required=True, help="Output directory for CASE.json, PROMPT_TEMPLATE.md, GROUND_TRUTH.json")
    p_ext.add_argument("--case-id", default=None, help="Optional stable case identifier")
    p_ext.add_argument("--focus-question", default="", help="Key decision question being tested")
    p_ext.add_argument("--expected-signal", default="", help="Observable behavioral shift indicating improvement")

    p_rep = sub.add_parser("replay-decision-case", help="Render matched A/B prompts for Base vs Candidate P/M and diff decisions")
    p_rep.add_argument("--case-dir", required=True, help="Extracted decision case directory")
    p_rep.add_argument("--out-dir", required=True, help="Output directory for BASE_PROMPT.md, CAND_PROMPT.md, REPLAY_SPEC/COMPARISON")
    p_rep.add_argument("--base-p", default=None, help="Optional base P file or dir (defaults to ORIGINAL_P.md)")
    p_rep.add_argument("--base-m", default=None, help="Optional base M file or dir (defaults to ORIGINAL_M.md)")
    p_rep.add_argument("--cand-p", default=None, help="Optional candidate P file or dir")
    p_rep.add_argument("--cand-m", default=None, help="Optional candidate M file or dir")
    p_rep.add_argument("--base-decision", default=None, help="Optional base DECISION.json (defaults to GROUND_TRUTH original_decision)")
    p_rep.add_argument("--cand-decision", default=None, help="Optional candidate DECISION.json to compare against base")

    p_run = sub.add_parser(
        "run-u",
        help="Self-hosted native U runner: auto-update competition tree + produce human-review PR packet for generic changes",
    )
    p_run.add_argument("--runs", nargs="+", required=True, help="Completed run directories in this round/wave")
    p_run.add_argument("--out-dir", required=True, help="Output directory for wave-pack, COST.json, tree receipt, and PR bundle")
    p_run.add_argument("--tree-path", default=None, help="Competition-specific trajectory tree file (e.g. OBSCURA_TREE.md) to auto-update")
    p_run.add_argument("--mode", choices=("full", "tree-only", "pr-only", "proposal-only"), default="full")
    p_run.add_argument("--repo-root", default=None, help="Git repository root for isolated PR worktree (default: current agent repo)")
    p_run.add_argument("--base-ref", default="HEAD", help="Git base ref for isolated PR worktree")
    p_run.add_argument("--scope", choices=sorted(tcb_gate.VALID_SCOPES), default="agent_l1")
    p_run.add_argument("--global-m", default="/mnt/disk1/zengzhitao/rsi-lab/memory/competition/INDEX.md", help="Read-only live Global M path")
    p_run.add_argument("--sched-files", nargs="*", default=[], help="Optional global GPU scheduler JSON files")
    p_run.add_argument("--extra-evidence", nargs="*", default=[], help="Optional extra receipt/summary files for tree grounding")
    p_run.add_argument("--competition", default=None, help="Optional explicit competition slug for earlier-trajectory discovery")
    p_run.add_argument("--history-root", action="append", default=None, help="Search root(s) for earlier historical runs of the same competition (default /mnt/disk3/zengzhitao)")
    p_run.add_argument("--no-earlier-runs", action="store_true", help="Disable automatic discovery of earlier historical runs for Track B tree")
    p_run.add_argument("--executor", choices=("codex", "claude"), default="codex")
    p_run.add_argument("--model", default=None, help="Override native U model name")
    p_run.add_argument("--auth-mode", choices=("gateway", "chatgpt"), default=None, help="Override U auth mode")
    p_run.add_argument("--host-source", default="/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host")
    p_run.add_argument("--host-python", default="/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host/.venv/bin/python")
    p_run.add_argument("--venv-python", default="/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/.venv/bin/python")
    p_run.add_argument("--proposal-id", default=None, help="Optional stable PR/proposal tag")
    p_run.add_argument("--tree-max-bytes", type=int, default=8192)
    p_run.add_argument("--timeout-seconds", type=int, default=1200)
    p_run.add_argument("--dry-run-tree", action="store_true", help="Compile & validate tree without overwriting --tree-path")

    p_hook = sub.add_parser(
        "post-round-hook",
        help="Idempotent multi-arm closeout trigger: waits for all sibling arms to finish, then runs run-u once",
    )
    p_hook.add_argument("--round-runs", nargs="+", required=True, help="All arm run directories belonging to the same round")
    p_hook.add_argument("--out-dir", required=True)
    p_hook.add_argument("--tree-path", default=None)
    p_hook.add_argument("--mode", choices=("full", "tree-only", "pr-only", "proposal-only"), default="full")
    p_hook.add_argument("--repo-root", default=None)
    p_hook.add_argument("--base-ref", default="HEAD")
    p_hook.add_argument("--scope", choices=sorted(tcb_gate.VALID_SCOPES), default="agent_l1")
    p_hook.add_argument("--global-m", default="/mnt/disk1/zengzhitao/rsi-lab/memory/competition/INDEX.md")
    p_hook.add_argument("--sched-files", nargs="*", default=[])
    p_hook.add_argument("--extra-evidence", nargs="*", default=[])
    p_hook.add_argument("--competition", default=None)
    p_hook.add_argument("--history-root", action="append", default=None)
    p_hook.add_argument("--no-earlier-runs", action="store_true")
    p_hook.add_argument("--executor", choices=("codex", "claude"), default="codex")
    p_hook.add_argument("--model", default=None)
    p_hook.add_argument("--auth-mode", choices=("gateway", "chatgpt"), default=None)
    p_hook.add_argument("--host-source", default="/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host")
    p_hook.add_argument("--host-python", default="/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host/.venv/bin/python")
    p_hook.add_argument("--venv-python", default="/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/.venv/bin/python")
    p_hook.add_argument("--proposal-id", default=None)
    p_hook.add_argument("--tree-max-bytes", type=int, default=8192)
    p_hook.add_argument("--timeout-seconds", type=int, default=1200)

    args = parser.parse_args(argv)
    if args.cmd == "diagnose":
        summaries = [inspect_single_run(Path(r)) for r in args.runs]
        sched_issues = inspect_sched_files([Path(s) for s in args.sched_files])
        findings = synthesize_findings(summaries, sched_issues=sched_issues)
        payload = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "runs": summaries,
            "sched_issues": sched_issues,
            "findings": findings,
        }
        out_dir = Path(args.out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "DIAGNOSIS.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (out_dir / "DIAGNOSIS.md").write_text(render_diagnosis_md(payload) + "\n", encoding="utf-8")
        print(json.dumps({"out_dir": str(out_dir), "runs": len(summaries), "findings": [f["id"] for f in findings]}, ensure_ascii=False))
        return 0

    if args.cmd == "watch":
        w = watch_runs([Path(r) for r in args.runs], [Path(s) for s in args.sched_files])
        md = render_watch_md(w)
        if args.out_dir:
            od = Path(args.out_dir).resolve()
            od.mkdir(parents=True, exist_ok=True)
            (od / "WATCH_STATUS.json").write_text(json.dumps(w, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            (od / "WATCH_STATUS.md").write_text(md, encoding="utf-8")
        print(md)
        return 1 if w["red_alerts"] > 0 else 0

    if args.cmd == "wave-pack":
        res = build_wave_pack(
            [Path(r) for r in args.runs],
            Path(args.out_dir),
            sched_files=[Path(s) for s in args.sched_files],
            update_record_path=Path(args.update_record) if args.update_record else None,
            primary_owner=args.primary_owner,
            extra_evidence_paths=[Path(e) for e in args.extra_evidence],
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "prepare-worktree":
        res = prepare_worktree(
            repo_root=Path(args.repo_root),
            base_ref=args.base_ref,
            proposal_id=args.proposal_id,
            worktree_dir=Path(args.worktree_dir),
            diagnosis_path=Path(args.diagnosis),
            scope=args.scope,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "verify":
        rep = verify_worktree(
            worktree=Path(args.worktree),
            base_ref=args.base_ref,
            venv_python=Path(args.venv_python),
            out_dir=Path(args.out_dir),
            live_network=args.live_network_smoke,
            scope=args.scope,
        )
        print(json.dumps({
            "all_gates_passed": rep["all_gates_passed"],
            "scope": rep["scope"],
            "review_level": rep["review_level"],
            "report_json": rep["report_json"],
            "review_bundle_md": rep["review_bundle_md"],
        }, indent=2, ensure_ascii=False))
        return 0 if rep["all_gates_passed"] else 1

    if args.cmd == "promote":
        res = promote_worktree(
            worktree=Path(args.worktree),
            report_path=Path(args.report),
            release_id=args.release_id,
            registry_path=Path(args.registry),
            scope=args.scope,
            based_on=args.based_on,
            apply=args.apply,
            confirm_l2_review=args.confirm_l2_review,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "audit-update":
        res = audit_p_adoption(Path(args.run), Path(args.update_record))
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "extract-decision-case":
        res = extract_decision_case(
            Path(args.run),
            args.turn,
            Path(args.out_dir),
            case_id=args.case_id,
            focus_question=args.focus_question,
            expected_signal=args.expected_signal,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "replay-decision-case":
        res = replay_decision_case(
            Path(args.case_dir),
            Path(args.out_dir),
            base_p=Path(args.base_p) if args.base_p else None,
            base_m=Path(args.base_m) if args.base_m else None,
            cand_p=Path(args.cand_p) if args.cand_p else None,
            cand_m=Path(args.cand_m) if args.cand_m else None,
            base_decision_path=Path(args.base_decision) if args.base_decision else None,
            cand_decision_path=Path(args.cand_decision) if args.cand_decision else None,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd in ("run-u", "post-round-hook"):
        if __package__:
            from .plugins import u_runner
        else:
            from plugins import u_runner

    if args.cmd == "run-u":
        res = u_runner.run_u_cycle(
            run_roots=[Path(r) for r in args.runs],
            out_dir=Path(args.out_dir),
            tree_path=Path(args.tree_path) if args.tree_path else None,
            mode=args.mode,
            repo_root=Path(args.repo_root) if args.repo_root else None,
            base_ref=args.base_ref,
            scope=args.scope,
            global_m_path=Path(args.global_m) if args.global_m else None,
            sched_files=[Path(s) for s in args.sched_files],
            extra_evidence_paths=[Path(e) for e in args.extra_evidence],
            include_earlier_runs=not bool(args.no_earlier_runs),
            history_roots=[Path(h) for h in args.history_root] if args.history_root else None,
            competition=args.competition,
            executor=args.executor,
            model_name=args.model,
            auth_mode=args.auth_mode,
            host_source=Path(args.host_source),
            host_python=Path(args.host_python),
            venv_python=Path(args.venv_python),
            proposal_id=args.proposal_id,
            tree_max_bytes=args.tree_max_bytes,
            timeout_seconds=args.timeout_seconds,
            dry_run_no_apply_tree=bool(args.dry_run_tree),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "post-round-hook":
        res = u_runner.post_round_hook(
            round_runs=[Path(r) for r in args.round_runs],
            out_dir=Path(args.out_dir),
            tree_path=Path(args.tree_path) if args.tree_path else None,
            mode=args.mode,
            repo_root=Path(args.repo_root) if args.repo_root else None,
            base_ref=args.base_ref,
            scope=args.scope,
            global_m_path=Path(args.global_m) if args.global_m else None,
            sched_files=[Path(s) for s in args.sched_files],
            extra_evidence_paths=[Path(e) for e in args.extra_evidence],
            include_earlier_runs=not bool(args.no_earlier_runs),
            history_roots=[Path(h) for h in args.history_root] if args.history_root else None,
            competition=args.competition,
            executor=args.executor,
            model_name=args.model,
            auth_mode=args.auth_mode,
            host_source=Path(args.host_source),
            host_python=Path(args.host_python),
            venv_python=Path(args.venv_python),
            proposal_id=args.proposal_id,
            tree_max_bytes=args.tree_max_bytes,
            timeout_seconds=args.timeout_seconds,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
