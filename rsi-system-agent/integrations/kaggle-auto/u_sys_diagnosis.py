"""Diagnose failures from collected run evidence and render the report."""
from __future__ import annotations

import json
from typing import Any


def synthesize_findings(
    run_summaries: list[dict[str, Any]],
    *,
    sched_issues: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate concrete cross-run failures/gaps into prioritized U_sys findings."""
    findings = [
        *_runtime_and_asset_findings(run_summaries),
        *_executor_findings(run_summaries),
        *_gpu_findings(run_summaries, sched_issues),
        *_delivery_findings(run_summaries),
        *_director_findings(run_summaries),
        *_research_outcome_findings(run_summaries),
    ]
    sev_rank = {"high": 0, "medium": 1, "low": 2}
    findings.sort(key=lambda f: (sev_rank.get(f["severity"], 9), f["id"]))
    return findings


def _runtime_and_asset_findings(run_summaries):
    findings = []

    # 1. GPU underutilization + missing torch/runtime dependency
    torch_hits: list[dict[str, Any]] = []
    for rs in run_summaries:
        hits = [h for h in rs["runtime_gap_hits"] if h["tag"] in ("missing_torch_runtime", "missing_python_module")]
        if hits:
            torch_hits.append({
                "run": rs["run_name"],
                "gpu_used_s": rs["gpu_used_seconds"],
                "gpu_budget_s": rs["gpu_budget_seconds"],
                "hits": hits,
            })
    if torch_hits:
        findings.append({
            "id": "F-01-GPU-RUNTIME-TORCH-GAP",
            "severity": "high",
            "category": "runtime_gap",
            "layer": "H_agent+P",
            "runs_affected": [x["run"] for x in torch_hits],
            "summary": "GPU-enabled runs hit missing torch/runtime dependencies inside python_venv or remote GPU runtime, leaving allocated GPUs underutilized.",
            "evidence": torch_hits,
            "suggested_targets": [
                "integrations/kaggle-auto/host_tools/assets_python.py",
                "skills/rsi-agent/SKILL.md",
                "tests/test_v4_zoo_venv.py",
            ],
            "recommended_fix": (
                "Add optional `inherit_gpu_torch_site` / explicit base-runtime capability reporting in `python_venv` "
                "(return `has_torch`, `torch_cuda`, `base_python_version` in the receipt so Executor immediately knows "
                "whether `torch` must be installed or inherited from a CUDA-capable base runtime), and document the exact "
                "pattern in `P`."
            ),
        })

    # 2. Failed or stuck public_asset downloads
    all_asset_issues = []
    for rs in run_summaries:
        for iss in rs["asset_issues"]:
            all_asset_issues.append({"run": rs["run_name"], **iss})
    if all_asset_issues:
        stuck_hf = [x for x in all_asset_issues if x["status"] == "running" and x["kind"].startswith("hf")]
        failed_other = [x for x in all_asset_issues if x["status"] == "failed"]
        findings.append({
            "id": "F-02-PUBLIC-ASSET-FAIL-OR-STALL",
            "severity": "high" if stuck_hf else "medium",
            "category": "public_asset_failure",
            "layer": "H_agent+P",
            "runs_affected": sorted({x["run"] for x in all_asset_issues}),
            "summary": f"Observed {len(all_asset_issues)} non-ready public_asset receipts ({len(stuck_hf)} stuck HF running, {len(failed_other)} failed).",
            "evidence": all_asset_issues[:12],
            "suggested_targets": [
                "integrations/kaggle-auto/host_tools/assets.py",
                "skills/rsi-agent/SKILL.md",
                "tests/test_v4_zoo_venv.py",
            ],
            "recommended_fix": (
                "Add bounded progress/timeout diagnostics & transient network retry (e.g. ConnectionResetError on GitHub/HF) "
                "in `host_tools/assets.py`, and report downloaded byte progress while status=='running'."
            ),
        })

    # 3. Unfiltered or overly broad HF weight downloads
    all_hf_broad = []
    for rs in run_summaries:
        for h in rs["hf_unfiltered"]:
            all_hf_broad.append({"run": rs["run_name"], **h})
    if all_hf_broad:
        findings.append({
            "id": "F-03-HF-BROAD-OR-UNFILTERED-DOWNLOAD",
            "severity": "medium",
            "category": "hf_unfiltered_download",
            "layer": "H_agent+P",
            "runs_affected": sorted({x["run"] for x in all_hf_broad}),
            "summary": f"Observed {len(all_hf_broad)} HF model downloads without tight shard filters (causing slow downloads or Executor moving on before weights land).",
            "evidence": all_hf_broad[:10],
            "suggested_targets": [
                "integrations/kaggle-auto/host_tools/assets_huggingface.py",
                "skills/rsi-agent/SKILL.md",
            ],
            "recommended_fix": (
                "Require/encourage exact filename globs in `allow_patterns` (e.g. `*regressor-v2*.ckpt` instead of `*.ckpt`) "
                "and expose lightweight `list_files` / `dry_run` preview in `public_asset(kind='hf')`."
            ),
        })

    # 4. Non-zero stderr, failed/blocked tasks, or Director native turn failures
    task_fail_runs = [
        {
            "run": rs["run_name"],
            "stderr_bytes": rs["stderr_bytes"],
            "stderr_tail": rs["stderr_tail"][:250],
            "director_native_failures": (rs.get("director_native_failures") or [])[-3:],
            "failed_or_blocked_tasks": rs["failed_or_blocked_tasks"],
        }
        for rs in run_summaries
        if rs["stderr_bytes"] > 0 or rs["failed_or_blocked_tasks"] or rs.get("director_native_failures")
    ]
    if task_fail_runs:
        has_dir_fail = any(bool(x.get("director_native_failures")) for x in task_fail_runs)
        findings.append({
            "id": "F-04-STDERR-OR-TASK-FAILURES",
            "severity": "high" if (has_dir_fail or any(x["stderr_bytes"] > 0 for x in task_fail_runs)) else "medium",
            "category": "stderr_or_task_failure",
            "layer": "H_agent",
            "runs_affected": [x["run"] for x in task_fail_runs],
            "summary": (
                f"Found Director native turn failures, stderr output, or failed/blocked tasks across {len(task_fail_runs)} run(s)."
                if has_dir_fail
                else f"Found stderr output or failed/blocked tasks across {len(task_fail_runs)} run(s)."
            ),
            "evidence": task_fail_runs,
            "suggested_targets": [
                "integrations/kaggle-auto/harnesses/base.py",
                "integrations/kaggle-auto/director.py",
                "integrations/kaggle-auto/director_turns.py",
                "integrations/kaggle-auto/director_native.py",
                "tests/",
            ],
            "recommended_fix": (
                "Inspect director_native_failures & task failure reasons; classify transient provider/proxy errors as provider_transport for backoff retry and preserve best verified selection on abnormal exit."
            ),
        })
    return findings


def _executor_findings(run_summaries):
    findings = []

    # 5. Model Zoo mounted (>=2 families) yet 0 hot-resumes
    zoo_unused = [
        {"run": rs["run_name"], "zoo_families": rs["zoo_family_count"], "dispatches": rs["total_dispatches"]}
        for rs in run_summaries
        if rs["zoo_family_count"] >= 2 and rs["total_dispatches"] >= 3 and len(rs["zoo_hot_resumes"]) == 0
    ]
    if zoo_unused:
        findings.append({
            "id": "F-05-ZOO-MOUNTED-BUT-UNUSED",
            "severity": "low",
            "category": "zoo_underused",
            "layer": "P",
            "runs_affected": [x["run"] for x in zoo_unused],
            "summary": "Multi-family Model Zoo was mounted (>=2 families) but Director dispatched 0 tasks using `inputs/zoo/<family>/workspace`.",
            "evidence": zoo_unused,
            "suggested_targets": ["skills/rsi-agent/SKILL.md"],
            "recommended_fix": "Clarify in P when Director should hot-resume from `inputs/zoo/<family>/workspace` vs fresh startpoint.",
        })

    # 6. P expects ERROR_ANATOMY.md but adoption < 80%
    ea_gaps = [
        {"run": rs["run_name"], "workspaces": rs["workspace_count"], "error_anatomy_count": rs["error_anatomy_count"]}
        for rs in run_summaries
        if rs["p_expects_error_anatomy"] and rs["workspace_count"] >= 2 and (rs["error_anatomy_count"] / rs["workspace_count"]) < 0.8
    ]
    if ea_gaps:
        findings.append({
            "id": "F-06-LOW-ERROR-ANATOMY-ADOPTION",
            "severity": "low",
            "category": "missing_error_anatomy",
            "layer": "P",
            "runs_affected": [x["run"] for x in ea_gaps],
            "summary": "Workspaces under P_v9 have <80% ERROR_ANATOMY.md compliance.",
            "evidence": ea_gaps,
            "suggested_targets": ["skills/rsi-agent/SKILL.md"],
            "recommended_fix": "Tighten the pre-modeling ERROR_ANATOMY.md gate in `P`.",
        })

    # 7. Output-length truncation storm (e.g. max_output_tokens=8192 choking reasoning_effort=max)
    trunc_runs = [
        {
            "run": rs["run_name"],
            "output_length_count": rs.get("output_length_count", 0),
            "total_returns": rs.get("total_returns", 0),
            "rate": rs.get("output_length_rate", 0.0),
            "max_output_tokens": rs.get("max_output_tokens"),
            "worker_model": rs.get("worker_model"),
        }
        for rs in run_summaries
        if rs.get("output_length_count", 0) >= 5 or (rs.get("total_returns", 0) >= 6 and rs.get("output_length_rate", 0.0) >= 0.15)
    ]
    if trunc_runs:
        findings.append({
            "id": "F-07-OUTPUT-LENGTH-TRUNCATION",
            "severity": "high",
            "category": "output_length_truncation",
            "layer": "H_agent+Config",
            "runs_affected": [x["run"] for x in trunc_runs],
            "summary": f"High native output_length truncation across {len(trunc_runs)} run(s); reasoning/code turns are clipped before RETURN.json.",
            "evidence": trunc_runs,
            "suggested_targets": [
                "integrations/kaggle-auto/harnesses/thin_loop_runtime.py",
                "integrations/kaggle-auto/u_sys_telemetry.py",
            ],
            "recommended_fix": "Raise budget.max_output_tokens (e.g. 32768 within gateway ceiling) and never log truncated runs as algorithmic dead ends.",
        })

    # 8. Exploration extremes: shallow 1-turn churn OR high [NO-OP] loop burn
    exp_extremes = []
    for rs in run_summaries:
        reasons = []
        if rs.get("total_dispatches", 0) >= 8 and rs.get("deanchor_rate", 0.0) >= 0.85 and 0 < rs.get("task_wall_median_min", 0.0) < 25.0:
            reasons.append(f"shallow_churn(deanchor={rs['deanchor_rate']:.0%}, wall_med={rs['task_wall_median_min']}m)")
        if rs.get("noop_count", 0) >= 5 or (rs.get("candidate_count", 0) >= 8 and rs.get("noop_rate", 0.0) >= 0.25):
            reasons.append(f"noop_burn(noop={rs['noop_count']}/{rs.get('candidate_count', 0)}, rate={rs.get('noop_rate', 0.0):.0%})")
        if reasons:
            exp_extremes.append({
                "run": rs["run_name"],
                "reasons": reasons,
                "deanchor_rate": rs.get("deanchor_rate", 0.0),
                "returns_per_task_median": rs.get("returns_per_task_median", 0.0),
                "task_wall_median_min": rs.get("task_wall_median_min", 0.0),
                "noop_count": rs.get("noop_count", 0),
            })
    if exp_extremes:
        findings.append({
            "id": "F-08-EXPLORATION-PENDULUM-OR-NOOP-BURN",
            "severity": "medium",
            "category": "exploration_pathology",
            "layer": "H_agent",
            "runs_affected": [x["run"] for x in exp_extremes],
            "summary": f"Detected exploration pendulum (shallow 1-turn churn or repeated [NO-OP] burn) in {len(exp_extremes)} run(s).",
            "evidence": exp_extremes,
            "suggested_targets": [
                "integrations/kaggle-auto/plugins/hard_gates.py",
                "integrations/kaggle-auto/director_views.py",
                "integrations/kaggle-auto/director_evaluation.py",
            ],
            "recommended_fix": "Surface diagnostics noop_streaks and anchor_no_gain_streak telemetry to Director (without hard auto-stop) and route frontier workers to deepen viable stepping stones.",
        })

    # 9. Worker tier collapse (standard==frontier Flash) or CPU/GPU compute mismatch
    mismatch_runs = []
    for rs in run_summaries:
        cm_hits = [h for h in rs.get("runtime_gap_hits", []) if h["tag"] == "compute_budget_mismatch"]
        flash_collapsed = bool(rs.get("tiers_collapsed") and "flash" in (rs.get("frontier_model") or "").lower())
        if cm_hits or flash_collapsed:
            mismatch_runs.append({
                "run": rs["run_name"],
                "worker_model": rs.get("worker_model"),
                "frontier_model": rs.get("frontier_model"),
                "tiers_collapsed": rs.get("tiers_collapsed"),
                "gpu_budget_s": rs.get("gpu_budget_seconds"),
                "compute_mismatch_hits": cm_hits[:3],
            })
    if mismatch_runs:
        findings.append({
            "id": "F-09-WORKER-TIER-OR-COMPUTE-MISMATCH",
            "severity": "high" if any(x["compute_mismatch_hits"] for x in mismatch_runs) else "medium",
            "category": "model_or_compute_mismatch",
            "layer": "Config+Routing",
            "runs_affected": [x["run"] for x in mismatch_runs],
            "summary": f"Detected collapsed Flash-only frontier tier or CPU/GPU compute mismatch in {len(mismatch_runs)} run(s).",
            "evidence": mismatch_runs,
            "suggested_targets": [
                "integrations/kaggle-auto/plugins/tier_routing.py",
                "integrations/kaggle-auto/u_sys_telemetry.py",
            ],
            "recommended_fix": "Assign a frontier reasoning model to executor_tiers.frontier (keep Flash for standard screening only) and unlock GPU pool for compute-bound search tasks.",
        })

    # 10. Frontier executor tier overuse when a distinct cheaper standard tier exists
    frt_overuse = [
        {
            "run": rs["run_name"],
            "frontier_model": rs.get("frontier_model"),
            "worker_model": rs.get("worker_model"),
            "frontier_request_count": rs.get("frontier_request_count", 0),
            "executor_request_count": rs.get("executor_request_count", 0),
            "frontier_request_share": rs.get("frontier_request_share"),
        }
        for rs in run_summaries
        if (
            not rs.get("tiers_collapsed")
            and rs.get("frontier_model")
            and rs.get("worker_model")
            and rs.get("frontier_model") != rs.get("worker_model")
            and rs.get("executor_request_count", 0) >= 50
            and (rs.get("frontier_request_share") or 0.0) >= 0.85
        )
    ]
    if frt_overuse:
        findings.append({
            "id": "F-10-FRONTIER-TIER-OVERUSE",
            "severity": "medium",
            "category": "tier_routing_skew",
            "layer": "H_agent+P",
            "runs_affected": [x["run"] for x in frt_overuse],
            "summary": f"Executor requests routed >=85% to frontier tier despite a distinct standard tier in {len(frt_overuse)} run(s).",
            "evidence": frt_overuse,
            "suggested_targets": [
                "integrations/kaggle-auto/plugins/tier_routing.py",
                "skills/rsi-agent-competition-u2/SKILL.md",
            ],
            "recommended_fix": "Surface live executor_tier_usage in Director context and route routine merge/certification/screening tasks to standard tier.",
        })

    # 17. Mechanical merge/splice/certify slot tax
    merge_tax = [
        {
            "run": rs["run_name"],
            "merge_tasks": rs.get("merge_tasks", []),
            "merge_task_share": rs.get("merge_task_share", 0.0),
        }
        for rs in run_summaries
        if len(rs.get("merge_tasks") or []) >= 2 and rs.get("merge_task_share", 0.0) >= 0.15
    ]
    if merge_tax:
        findings.append({
            "id": "F-17-MECHANICAL-MERGE-SLOT-TAX",
            "severity": "medium",
            "category": "mechanical_merge_slot_tax",
            "layer": "P+H_agent",
            "runs_affected": [x["run"] for x in merge_tax],
            "summary": f"Pure merge/splice/certify tasks consumed >=15% of task slots in {len(merge_tax)} run(s).",
            "evidence": merge_tax,
            "suggested_targets": [
                "skills/rsi-agent-competition-u2/SKILL.md",
                "integrations/kaggle-auto/director_workers.py",
            ],
            "recommended_fix": "Fold routine merges into active generator tasks or enforce a minimum remaining-gap gain threshold before dispatching dedicated merge slots.",
        })
    return findings


def _gpu_findings(run_summaries, sched_issues):
    findings = []

    # 11. GPU job fragmentation (many short 2-5 min jobs under a large GPU budget)
    gpu_frag = [
        {
            "run": rs["run_name"],
            "gpu_job_count": rs.get("gpu_job_count", 0),
            "gpu_job_median_seconds": rs.get("gpu_job_median_seconds"),
            "gpu_used_seconds": rs.get("gpu_used_seconds", 0.0),
            "gpu_budget_seconds": rs.get("gpu_budget_seconds", 0.0),
        }
        for rs in run_summaries
        if (
            rs.get("gpu_budget_seconds", 0.0) >= 7200.0
            and rs.get("gpu_job_count", 0) >= 10
            and rs.get("gpu_job_median_seconds") is not None
            and rs["gpu_job_median_seconds"] < 360.0
        )
    ]
    if gpu_frag:
        findings.append({
            "id": "F-11-GPU-JOB-FRAGMENTATION",
            "severity": "medium",
            "category": "gpu_job_fragmentation",
            "layer": "P+Runtime",
            "runs_affected": [x["run"] for x in gpu_frag],
            "summary": f"GPU compute was fragmented into >=10 short jobs (median <360s) across {len(gpu_frag)} run(s).",
            "evidence": gpu_frag,
            "suggested_targets": [
                "skills/rsi-agent-competition-u2/SKILL.md",
                "integrations/kaggle-auto/u_sys_runtime.py",
            ],
            "recommended_fix": "Reuse precompiled solvers and schedule longer single-target GPU runs (600-1800s) instead of repeated 2-5m probes.",
        })

    # 12. GPU pool failure, cross-round workspace mismatch, hung jobs, or Base64 smuggling
    gpu_pool_bad = []
    for rs in run_summaries:
        reasons = []
        if rs.get("gpu_workspace_mismatch"):
            reasons.append("workspace_mismatch")
        if rs.get("gpu_preflight_untested"):
            reasons.append("preflight_untested")
        if rs.get("gpu_hung_jobs", 0) > 0:
            reasons.append(f"hung_jobs={rs['gpu_hung_jobs']}")
        gpu_eval_n = rs.get("gpu_pool_jobs_evaluated", rs.get("gpu_pool_jobs_total", 0))
        if gpu_eval_n >= 3 and (rs.get("gpu_pool_success_rate") if rs.get("gpu_pool_success_rate") is not None else 1.0) < 0.7:
            stopped_n = rs.get("gpu_pool_jobs_stopped", 0)
            stopped_note = f" (excl. {stopped_n} stopped)" if stopped_n else ""
            reasons.append(f"low_success={rs['gpu_pool_jobs_ok']}/{gpu_eval_n}{stopped_note}")
        rcpt_tot = rs.get("gpu_receipt_total", 0)
        b64_cnt = rs.get("gpu_base64_smuggle_count", 0)
        if b64_cnt >= 5 and rcpt_tot > 0 and (b64_cnt / rcpt_tot) >= 0.2:
            reasons.append(f"base64_smuggle={b64_cnt}/{rcpt_tot}")
        if reasons:
            gpu_pool_bad.append({
                "run": rs["run_name"],
                "reasons": reasons,
                "gpu_workspace_mismatch": rs.get("gpu_workspace_mismatch", []),
                "gpu_pool_success_rate": rs.get("gpu_pool_success_rate"),
                "gpu_hung_jobs": rs.get("gpu_hung_jobs", 0),
                "gpu_base64_smuggle_count": b64_cnt,
            })
    if gpu_pool_bad:
        findings.append({
            "id": "F-12-GPU-POOL-FAILURE-OR-WORKSPACE-MISMATCH",
            "severity": "high",
            "category": "gpu_pool_infra_failure",
            "layer": "H_agent+Runtime",
            "runs_affected": [x["run"] for x in gpu_pool_bad],
            "summary": f"Detected severe remote GPU pool infra failure, cross-round workspace mismatch, or Base64 smuggling across {len(gpu_pool_bad)} run(s).",
            "evidence": gpu_pool_bad,
            "suggested_targets": [
                "integrations/kaggle-auto/tool_plugins/gpu_pool.py",
                "integrations/kaggle-auto/director_workers.py",
                "integrations/kaggle-auto/u_sys_runtime.py",
            ],
            "recommended_fix": "Isolate per-run RSI_REMOTE_BASE/RSI_GPU_EVIDENCE_ROOT at launch, fail-fast on cross-round workspace mismatch, and terminate deterministic remote control errors immediately.",
        })

    # 15. GPU scheduler deadlock, silent instant remote death, leaked active leases, or 0s GPU usage after >=25m
    gpu_silent_bad = []
    for rs in run_summaries:
        reasons = []
        sf = rs.get("gpu_sched_failures") or []
        sd = rs.get("gpu_remote_silent_deaths") or []
        gz = rs.get("gpu_zero_used_elapsed_min")
        if sf:
            reasons.append(f"sched_failures={len(sf)}")
        if sd:
            reasons.append(f"remote_silent_deaths={len(sd)}")
        if gz is not None:
            reasons.append(f"zero_gpu_after_{gz}m")
        if reasons:
            gpu_silent_bad.append({
                "run": rs["run_name"],
                "reasons": reasons,
                "sched_failures": sf[:4],
                "remote_silent_deaths": sd[:4],
                "gpu_zero_used_elapsed_min": gz,
            })
    if gpu_silent_bad or sched_issues:
        runs_aff = [x["run"] for x in gpu_silent_bad]
        if sched_issues:
            runs_aff.append("shared-gpu-sched")
        findings.append({
            "id": "F-15-GPU-SCHED-OR-REMOTE-SILENT-FAIL",
            "severity": "high",
            "category": "gpu_sched_or_remote_silent_fail",
            "layer": "L2_host_ops+Runtime",
            "runs_affected": runs_aff,
            "summary": f"Detected GPU scheduler deadlock/FileExistsError, silent 0ms remote job exit, stale active leases ({len(sched_issues or [])}), or >=25m zero GPU utilization.",
            "evidence": (gpu_silent_bad + (sched_issues or []))[:8],
            "suggested_targets": [
                "control/kaggle19-baseline-20261024/gpu_sched.py",
                "scripts/launch_competition_rsi.py",
                "integrations/kaggle-auto/tool_plugins/gpu_pool.py",
            ],
            "recommended_fix": "Ensure _local() wraps setup in try/finally release with exist_ok=True, verify gpu-runtime/python symlink before launch, and auto-reap overdue dead leases.",
        })
    return findings


def _delivery_findings(run_summaries):
    findings = []

    # 13. Refuted tasks that registered candidates yet received 0 Host evaluations
    refuted_unscored = [
        {"run": rs["run_name"], "tasks": rs.get("refuted_unscored_candidates", [])}
        for rs in run_summaries
        if rs.get("refuted_unscored_candidates")
    ]
    if refuted_unscored:
        findings.append({
            "id": "F-13-REFUTED-CANDIDATE-UNSCORED",
            "severity": "high",
            "category": "refuted_candidate_dropped",
            "layer": "H_agent",
            "runs_affected": [x["run"] for x in refuted_unscored],
            "summary": f"Honest status='refuted' tasks with registered candidates skipped Host evaluation in {len(refuted_unscored)} run(s).",
            "evidence": refuted_unscored,
            "suggested_targets": [
                "integrations/kaggle-auto/director_evaluation.py",
                "integrations/kaggle-auto/plugins/archive_lineage.py",
            ],
            "recommended_fix": "Allow status in ('completed', 'refuted') with candidate to enter Host evaluation and candidate archiving while keeping requeue restricted to completed.",
        })

    # 14. Graceful stop / interruption dropped selection despite valid delivery candidates
    dropped_sel = [
        {"run": rs["run_name"], "status": rs.get("status"), "valid_delivery_candidates": rs.get("valid_delivery_candidates", 0)}
        for rs in run_summaries
        if rs.get("interrupted_selection_dropped")
    ]
    if dropped_sel:
        findings.append({
            "id": "F-14-INTERRUPTED-SELECTION-DROPPED",
            "severity": "high",
            "category": "interrupted_selection_dropped",
            "layer": "H_agent",
            "runs_affected": [x["run"] for x in dropped_sel],
            "summary": f"RESULT.json recorded selection=null despite verified delivery-valid candidates in {len(dropped_sel)} run(s).",
            "evidence": dropped_sel,
            "suggested_targets": [
                "integrations/kaggle-auto/director.py",
                "tests/test_paradigm_break.py",
            ],
            "recommended_fix": "On graceful stop/SIGTERM, promote the best verified candidate into RESULT.json and run/selected/ while preserving status='stopped'.",
        })

    # 16. Delivery contract mismatch (UnicodeDecodeError / zip-vs-csv / repeated invalid deliveries)
    deliv_bad = [
        {
            "run": rs["run_name"],
            "delivery_invalid_count": rs.get("delivery_invalid_count", 0),
            "contract_errors": (rs.get("delivery_contract_errors") or [])[:4],
        }
        for rs in run_summaries
        if (rs.get("delivery_contract_errors") or []) or rs.get("delivery_invalid_count", 0) >= 2
    ]
    if deliv_bad:
        findings.append({
            "id": "F-16-DELIVERY-CONTRACT-MISMATCH",
            "severity": "high" if any(x["contract_errors"] for x in deliv_bad) else "medium",
            "category": "delivery_contract_mismatch",
            "layer": "H_agent+Config",
            "runs_affected": [x["run"] for x in deliv_bad],
            "summary": f"Detected delivery contract mismatch (e.g. UnicodeDecodeError/zip-vs-csv) or >=2 invalid deliveries across {len(deliv_bad)} run(s).",
            "evidence": deliv_bad,
            "suggested_targets": [
                "integrations/kaggle-auto/director_evaluation.py",
                "tests/test_comp_hardening.py",
            ],
            "recommended_fix": "For non-kernels CSV competitions, unwrap single-CSV delivery directories instead of zipping into delivery.zip before text delivery validation.",
        })

    # 19. MID quota unavailable, stalled score_wait (>45m), or failed MID submissions
    mid_bad = []
    for rs in run_summaries:
        reasons = []
        if rs.get("mid_enabled") and rs.get("mid_quota_status") in ("quota_unavailable", "error"):
            reasons.append(f"quota={rs['mid_quota_status']}({rs.get('mid_quota_reason')})")
        if rs.get("mid_stalled_items"):
            reasons.append(f"stalled_score_wait={len(rs['mid_stalled_items'])}")
        if rs.get("mid_failed_items"):
            reasons.append(f"failed_mid={len(rs['mid_failed_items'])}")
        if reasons:
            mid_bad.append({
                "run": rs["run_name"],
                "reasons": reasons,
                "stalled": rs.get("mid_stalled_items", [])[:4],
                "failed": rs.get("mid_failed_items", [])[:4],
            })
    if mid_bad:
        findings.append({
            "id": "F-19-MID-QUOTA-OR-SCORE-STALL",
            "severity": "medium",
            "category": "mid_quota_or_stall",
            "layer": "L2_host_ops+MID",
            "runs_affected": [x["run"] for x in mid_bad],
            "summary": f"Detected MID quota unavailability, score_wait stall (>45m), or failed MID submission in {len(mid_bad)} run(s).",
            "evidence": mid_bad,
            "suggested_targets": [
                "integrations/kaggle-auto/plugins/mid_publisher.py",
                "scripts/launch_competition_rsi.py",
            ],
            "recommended_fix": "Verify pool account competition enrollment pre-launch and surface actionable timeout/error diagnostics for stalled score_wait kernels.",
        })
    return findings


def _director_findings(run_summaries):
    findings = []

    # 18. Director context bloat / session rotation / duplicate inlined briefs / decision rejections
    ctx_bloat = []
    for rs in run_summaries:
        reasons = []
        if rs.get("session_rotated_count", 0) >= 2:
            reasons.append(f"session_rotated={rs['session_rotated_count']}")
        if rs.get("orientation_bytes", 0) > 3072:
            reasons.append(f"orientation={rs['orientation_bytes']}B")
        if rs.get("duplicate_briefs"):
            reasons.append(f"dup_briefs={rs['duplicate_briefs']}")
        if rs.get("decision_rejected_count", 0) >= 2:
            reasons.append(f"decision_rejected={rs['decision_rejected_count']}")
        if reasons:
            ctx_bloat.append({"run": rs["run_name"], "reasons": reasons})
    if ctx_bloat:
        findings.append({
            "id": "F-18-DIRECTOR-CONTEXT-BLOAT-OR-ROTATION",
            "severity": "medium",
            "category": "director_context_bloat",
            "layer": "H_agent",
            "runs_affected": [x["run"] for x in ctx_bloat],
            "summary": f"Detected Director context bloat, duplicate briefs, repeated rotations, or decision rejections in {len(ctx_bloat)} run(s).",
            "evidence": ctx_bloat,
            "suggested_targets": [
                "integrations/kaggle-auto/director_context.py",
                "integrations/kaggle-auto/director_turns.py",
                "integrations/kaggle-auto/director_inputs.py",
                "integrations/kaggle-auto/competition_director_role.md",
            ],
            "recommended_fix": "Deduplicate inlined prior-findings briefs by filename/sha256, cap ORIENTATION.md to <=2 KB, and resolve relative startpoint paths against run root.",
        })
    return findings


def _research_outcome_findings(run_summaries):
    """Deterministic research-outcome and plateau detectors (F-20..F-23).

    Decouples research-plateau diagnostics from engineering PR decisions (`NO_PR_NEEDED`).
    """
    findings = []

    # F-20: Selection regression — RESULT.selection is worse than a delivery-valid higher-scoring candidate
    sel_reg = [
        {"run": rs["run_name"], **rs["selection_regression"]}
        for rs in run_summaries
        if isinstance(rs.get("selection_regression"), dict)
    ]
    if sel_reg:
        findings.append({
            "id": "F-20-SELECTION-REGRESSION",
            "severity": "high",
            "category": "selection_regression",
            "layer": "H_agent",
            "runs_affected": [x["run"] for x in sel_reg],
            "summary": f"RESULT.selection regressed behind a higher-scoring delivery-valid candidate in {len(sel_reg)} run(s).",
            "evidence": sel_reg,
            "suggested_targets": [
                "integrations/kaggle-auto/director.py",
                "integrations/kaggle-auto/director_ranking.py",
            ],
            "recommended_fix": "Compare saved_selection against the full delivery-valid ranked candidate pool at closeout and auto-sync saved_selection when a higher verified candidate appears.",
        })

    # F-21: Startpoint replay gap — runnable parent / all new candidates stay below declared t0_dev, or t0_dev missing
    replay_gaps = []
    for rs in run_summaries:
        mode = str(rs.get("mode") or "max")
        sign = 1.0 if mode == "max" else -1.0
        t0_dev = rs.get("t0_dev_score")
        t0_lb = rs.get("t0_public_score")
        best_new_dev = rs.get("best_non_t0_dev_score")
        rp_dev = rs.get("runnable_parent_dev_score")
        if isinstance(t0_dev, (int, float)):
            gap_reasons = []
            if isinstance(rp_dev, (int, float)) and sign * (float(rp_dev) - float(t0_dev)) < -1e-9:
                gap_reasons.append(f"runnable_parent_dev({rp_dev:.6f}) < t0_dev({t0_dev:.6f})")
            if isinstance(best_new_dev, (int, float)) and sign * (float(best_new_dev) - float(t0_dev)) < -1e-9:
                gap_reasons.append(f"best_new_dev({best_new_dev:.6f}) < t0_dev({t0_dev:.6f})")
            if gap_reasons:
                replay_gaps.append({
                    "run": rs["run_name"],
                    "t0_dev": float(t0_dev),
                    "runnable_parent_dev": float(rp_dev) if isinstance(rp_dev, (int, float)) else None,
                    "best_new_dev": float(best_new_dev) if isinstance(best_new_dev, (int, float)) else None,
                    "gap_vs_t0_dev": round(sign * (float(best_new_dev) - float(t0_dev)), 6) if isinstance(best_new_dev, (int, float)) else None,
                    "reasons": gap_reasons,
                })
        elif isinstance(t0_lb, (int, float)) and int(rs.get("non_t0_dev_score_count") or 0) >= 1:
            replay_gaps.append({
                "run": rs["run_name"],
                "t0_dev": None,
                "t0_lb": float(t0_lb),
                "best_new_dev": float(best_new_dev) if isinstance(best_new_dev, (int, float)) else None,
                "reasons": ["missing_t0_dev_reference"],
            })
    if replay_gaps:
        findings.append({
            "id": "F-21-STARTPOINT-REPLAY-GAP",
            "severity": "high" if any(x.get("t0_dev") is not None for x in replay_gaps) else "medium",
            "category": "startpoint_replay_gap",
            "layer": "E_eval+T_startpoint",
            "runs_affected": [x["run"] for x in replay_gaps],
            "summary": f"Detected startpoint replay gap or missing same-protocol T0 dev reference in {len(replay_gaps)} run(s).",
            "evidence": replay_gaps,
            "suggested_targets": [
                "integrations/kaggle-auto/director_inputs.py",
                "integrations/kaggle-auto/director_views.py",
            ],
            "recommended_fix": "Register both historical_anchor and runnable_code_parent with same-protocol dev receipts in STARTPOINT_MANIFEST / CONFIG before launching deep research.",
        })

    # F-22: Post-SOTA zero original lift (research plateau decoupled from engineering PRs)
    plateaus = []
    for rs in run_summaries:
        mode = str(rs.get("mode") or "max")
        sign = 1.0 if mode == "max" else -1.0
        t0_lb = rs.get("t0_public_score")
        pub_sota = rs.get("public_sota_score")
        sota_vals = [float(v) for v in (t0_lb, pub_sota) if isinstance(v, (int, float))]
        if not sota_vals:
            continue
        sota_floor = max(sota_vals, key=lambda x: sign * x)
        best_mid = rs.get("best_mid_public_score")
        orig_lift = round(sign * (float(best_mid) - sota_floor), 6) if isinstance(best_mid, (int, float)) else None
        dispatches = int(rs.get("total_dispatches") or 0)
        depth_med = float(rs.get("returns_per_task_median") or 0.0)
        refuted_cnt = int(rs.get("refuted_count") or 0)
        is_terminal = str(rs.get("status") or "") in ("completed", "stopped", "budget_exhausted", "failed")
        no_original_lb_lift = orig_lift is None or orig_lift <= 1e-12
        shallow_or_refuted = (depth_med <= 1.0) or (dispatches > 0 and refuted_cnt >= max(1, dispatches // 2))
        if (is_terminal or dispatches >= 3) and dispatches >= 2 and no_original_lb_lift and shallow_or_refuted:
            plateaus.append({
                "run": rs["run_name"],
                "sota_floor_lb": sota_floor,
                "t0_public_score": t0_lb,
                "public_sota_score": pub_sota,
                "best_mid_public_score": best_mid,
                "original_net_lb_lift": orig_lift,
                "returns_per_task_median": depth_med,
                "dispatches": dispatches,
                "refuted_count": refuted_cnt,
                "research_plateau": True,
            })
    if plateaus:
        findings.append({
            "id": "F-22-POST-SOTA-ZERO-ORIGINAL-LIFT",
            "severity": "medium",
            "category": "research_plateau",
            "layer": "Research_Strategy+T",
            "research_plateau": True,
            "runs_affected": [x["run"] for x in plateaus],
            "summary": f"Zero verified original LB lift above max(t0_lb, public_sota_lb) with shallow iteration depth (<=1.0) or high refutation rate in {len(plateaus)} run(s).",
            "evidence": plateaus,
            "suggested_targets": [
                "skills/rsi-agent-competition-u3/SKILL.md",
                "memory/competition/INDEX.md",
            ],
            "recommended_fix": "Treat as a competition-level research plateau (decoupled from NO_PR_NEEDED): record structural ceilings in the competition TREE and pivot to representation/formulation changes on verified strong parents.",
        })

    # F-23: Late or missed non-T0 MID calibration at closeout
    late_mids = []
    for rs in run_summaries:
        if not rs.get("mid_enabled"):
            continue
        reasons = []
        pending_items = rs.get("mid_pending_items") or []
        pending_cnt = int(rs.get("mid_pending_count") or 0)
        scored_cnt = int(rs.get("mid_scored_count") or 0)
        non_t0_scored_cnt = int(
            rs["non_t0_mid_scored_count"]
            if rs.get("non_t0_mid_scored_count") is not None
            else scored_cnt
        )
        first_frac = rs.get("first_mid_elapsed_fraction")
        first_min = rs.get("first_mid_elapsed_min")
        elapsed_m = rs.get("elapsed_minutes")
        budget_m = rs.get("budget_wall_minutes")
        late_frac = float(rs.get("mid_late_window_fraction") or 0.50)
        is_terminal = str(rs.get("status") or "") in ("completed", "stopped", "budget_exhausted", "failed")
        elapsed_frac = (
            (float(elapsed_m) / float(budget_m))
            if isinstance(elapsed_m, (int, float)) and isinstance(budget_m, (int, float)) and float(budget_m) > 0
            else None
        )
        window_matured = bool(
            is_terminal
            or (elapsed_frac is not None and elapsed_frac >= 0.25)
            or (
                elapsed_frac is None
                and isinstance(elapsed_m, (int, float))
                and float(elapsed_m) > 0
                and int(rs.get("total_dispatches") or 0) >= 3
            )
        )
        if pending_cnt > 0:
            reasons.append(f"unresolved_pending_mid={pending_cnt}")
        if (
            isinstance(first_frac, (int, float))
            and float(first_frac) >= late_frac
            and window_matured
            and non_t0_scored_cnt == 0
        ):
            reasons.append(f"late_first_mid={first_min}m ({first_frac:.0%}_of_window)")
        elif non_t0_scored_cnt == 0 and int(rs.get("total_dispatches") or 0) >= 3 and window_matured:
            reasons.append("zero_non_t0_scored_mid_at_closeout")
        if reasons:
            late_mids.append({
                "run": rs["run_name"],
                "mid_scored_count": scored_cnt,
                "non_t0_mid_scored_count": non_t0_scored_cnt,
                "mid_pending_count": pending_cnt,
                "first_mid_elapsed_min": first_min,
                "first_mid_elapsed_fraction": first_frac,
                "pending_items": pending_items[:4],
                "reasons": reasons,
            })
    if late_mids:
        findings.append({
            "id": "F-23-LATE-OR-MISSED-MID-CALIBRATION",
            "severity": "medium",
            "category": "late_or_missed_mid_calibration",
            "layer": "P_schedule+MID",
            "runs_affected": [x["run"] for x in late_mids],
            "summary": f"Run closed with unresolved pending MID submissions or missed/late first MID calibration in {len(late_mids)} run(s).",
            "evidence": late_mids,
            "suggested_targets": [
                "integrations/kaggle-auto/plugins/mid_publisher.py",
                "skills/rsi-agent-competition-u3/SKILL.md",
            ],
            "recommended_fix": "Schedule earliest viable paired MID calibration in the first third of the run window (accounting for Type C/heavy evaluator latency) so scores return before closeout.",
        })

    return findings


def render_diagnosis_md(payload: dict[str, Any]) -> str:
    lines = [
        "# System-RSI (`U_sys`) Run Telemetry Diagnosis",
        f"- Generated (UTC): `{payload['generated_utc']}`",
        f"- Runs audited: `{len(payload['runs'])}`",
        f"- Actionable findings: `{len(payload['findings'])}`",
        "",
        "## 1. Per-Run System Telemetry Summary",
        "| Run | Status | Worker / MaxTok | OutLen Trunc | Depth / WallMed | NO-OP / Deanchor | GPU Used / Budget | Stderr | Gaps |",
        "| :--- | :--- | :--- | ---: | :--- | :--- | :--- | ---: | ---: |",
    ]
    for r in payload["runs"]:
        gpu_str = f"{r['gpu_used_seconds']}s / {int(r['gpu_budget_seconds'])}s" if r["gpu_budget_seconds"] else "CPU-only"
        if r.get("gpu_job_count"):
            gpu_str += f" ({r['gpu_job_count']} jobs, med={r['gpu_job_median_seconds']}s)"
        w_str = f"{r.get('worker_model') or '-'} / {r.get('max_output_tokens') or '-'}"
        if r.get("tiers_collapsed"):
            w_str += " (tier=collapsed)"
        elif r.get("frontier_request_share") is not None:
            w_str += f" (frt={r['frontier_request_share']:.0%})"
        tr_str = f"{r.get('output_length_count', 0)}/{r.get('total_returns', 0)} ({r.get('output_length_rate', 0.0):.0%})"
        dw_str = f"med={r.get('returns_per_task_median', 0.0):.1f} / {r.get('task_wall_median_min', 0.0):.1f}m"
        nd_str = f"noop={r.get('noop_count', 0)} / deanc={r.get('deanchor_count', 0)}/{r.get('total_dispatches', 0)}"
        lines.append(
            f"| `{r['run_name']}` | `{r['status']}` | `{w_str}` | {tr_str} | "
            f"{dw_str} | {nd_str} | {gpu_str} | {r['stderr_bytes']} B | {len(r['runtime_gap_hits'])} |"
        )
    lines.extend([
        "",
        "## 1b. Token Efficiency & Online Capability Guardrails",
        "| Run | Cache Hit | Dir STATE Reads/Turn | Dir Static Re-reads/Turn | Orient Calls Med | Repeat paper_search | Repeat deep_research | Dec Rejected | Valid Cand Rate |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in payload["runs"]:
        cr = f"{r['cache_read_ratio']:.1%}" if r.get("cache_read_ratio") is not None else "-"
        lines.append(
            f"| `{r['run_name']}` | {cr} | {r.get('director_state_reads_per_turn', 0.0):.2f} | "
            f"{r.get('director_static_rereads_per_turn', 0.0):.2f} | {r.get('orientation_calls_median', 0.0):.1f} | "
            f"{r.get('repeated_paper_search_count', 0)}/{r.get('total_paper_search_count', 0)} | "
            f"{r.get('repeated_deep_research_count', 0)}/{r.get('total_deep_research_count', 0)} | "
            f"{r.get('decision_rejected_count', 0)} | {r.get('valid_candidate_rate', 0.0):.1%} |"
        )

    lines.extend(["", "## 2. Prioritized System Findings (Failure-Driven)", ""])
    if not payload["findings"]:
        lines.append("_No actionable system bottlenecks detected across audited runs._")
    for f in payload["findings"]:
        lines.append(f"### [{f['severity'].upper()}] `{f['id']}` (`layer={f['layer']}`)")
        lines.append(f"- **Runs affected**: {', '.join(f'`{x}`' for x in f['runs_affected'])}")
        lines.append(f"- **Summary**: {f['summary']}")
        lines.append(f"- **Suggested mutable targets (TCB-checked)**: {', '.join(f'`{x}`' for x in f['suggested_targets'])}")
        lines.append(f"- **Recommended fix**: {f['recommended_fix']}")
        lines.append(f"- **Evidence snippet**: `{json.dumps(f['evidence'][:3], ensure_ascii=False)[:760]}`")
        lines.append("")
    return "\n".join(lines)
