"""Stage 1 System-RSI (U_sys) PR Machine:
1. `diagnose`        — Extract structured, evidence-backed system findings from completed/live RSI runs.
2. `prepare-worktree`— Create an isolated Git worktree + PROPOSAL_BRIEF.md with strict TCB guardrails.
3. `verify`          — Run Gate 0 (TCB boundary), Gate 1 (zero symlinks), Gate A (pytest), and Gate B (real smoke probes), outputting PR_REVIEW_BUNDLE.md.
4. `promote`         — Human-gated atomic registration into PAIRED_REPOS.json (never touches `main` or remotes).
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

# ---------------------------------------------------------------------------
# Immutable Trusted Computing Base (TCB) boundary — NEVER mutable by U_sys.
# ---------------------------------------------------------------------------
TCB_FORBIDDEN_EXACT = frozenset({
    "integrations/kaggle-auto/director_budget.py",
    "integrations/kaggle-auto/host_tools/policy.py",
    "integrations/kaggle-auto/plugins/mid_publisher.py",
    "integrations/codex/namespace.py",
    "pyproject.toml",
    "uv.lock",
    ".gitmodules",
})

TCB_FORBIDDEN_BASENAMES = frozenset({
    "score_dev.py",
    "delivery_validate.py",
    "check_experiment_launch.py",
    "PAIRED_REPOS.json",
    "CURRENT_PM_REGISTRY.json",
    "MID_LEDGER.json",
    "MID_QUOTA.json",
    ".env",
})

ALLOWED_MUTABLE_PREFIXES = (
    "integrations/kaggle-auto/host_tools/",
    "integrations/kaggle-auto/plugins/",
    "integrations/kaggle-auto/harnesses/",
    "integrations/kaggle-auto/tool_plugins/",
    "integrations/kaggle-auto/model_zoo.py",
    "integrations/kaggle-auto/comp_repo.py",
    "integrations/kaggle-auto/director.py",
    "integrations/kaggle-auto/director_outcomes.py",
    "integrations/kaggle-auto/director_native.py",
    "integrations/kaggle-auto/artifacts.py",
    "integrations/kaggle-auto/tools.py",
    "integrations/kaggle-auto/task-guide.md",
    "integrations/kaggle-auto/u_sys.py",
    "skills/",
    "tests/",
)

RUNTIME_GAP_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("missing_torch_runtime", re.compile(r"(no torch runtime|No module named ['\"]?torch|torch is not installed|CUDA not available)", re.I)),
    ("missing_python_module", re.compile(r"(ModuleNotFoundError|ImportError: No module named)\s+['\"]?([A-Za-z0-9_.\-]+)", re.I)),
    ("hf_download_stuck_or_empty", re.compile(r"(HF asset request stuck|stuck with 0 files|public_asset.*timed out)", re.I)),
    ("symlink_rejected", re.compile(r"(symlink.*reject|reject.*symlink|external symlink)", re.I)),
    ("cuda_oom", re.compile(r"(CUDA out of memory|OutOfMemoryError)", re.I)),
    ("compute_budget_mismatch", re.compile(r"(GPU[- ]?hours|exceeds? (?:the )?(?:pure )?CPU budget|out of CPU budget|CPU[- ]only.{0,40}(?:too slow|infeasible))", re.I)),
    ("output_length_truncated", re.compile(r"(Native output_length interrupted|max_output_tokens)", re.I)),
]


def _norm_rel(path_str: str) -> str:
    p = path_str.strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p


def check_tcb_boundary(changed_paths: list[str]) -> dict[str, Any]:
    """Deterministically enforce that U_sys touches ONLY non-TCB allowlisted paths."""
    allowed: list[str] = []
    violations: list[dict[str, str]] = []
    for raw in changed_paths:
        rel = _norm_rel(raw)
        if not rel:
            continue
        parts = rel.split("/")
        if rel.startswith("/") or ".." in parts:
            violations.append({"path": rel, "reason": "path_traversal_or_absolute"})
            continue
        basename = parts[-1]
        if rel in TCB_FORBIDDEN_EXACT or basename in TCB_FORBIDDEN_BASENAMES:
            violations.append({"path": rel, "reason": "tcb_immutable_forbidden"})
            continue
        if rel.startswith("rsi-research-host/") or "/rsi-research-host/" in f"/{rel}":
            violations.append({"path": rel, "reason": "host_tcb_forbidden"})
            continue
        if not any(rel == p or (p.endswith("/") and rel.startswith(p)) for p in ALLOWED_MUTABLE_PREFIXES):
            violations.append({"path": rel, "reason": "outside_usys_allowlist"})
            continue
        allowed.append(rel)
    return {
        "passed": len(violations) == 0,
        "checked_count": len(allowed) + len(violations),
        "allowed": sorted(set(allowed)),
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Step 1: Real Run Telemetry Collector & System Diagnosis
# ---------------------------------------------------------------------------
def _safe_load_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None


_RUN_CMD_RE = re.compile(
    r"(?:^|[;&|]\s*)(?:python3?|pytest|uv\s+run|torchrun|accelerate|bash\s+\S+\.sh|sh\s+\S+\.sh)"
    r"|(?:\btee\b|<<\s*['\"]?[A-Za-z_]|>>?\s*\S+\.(?:py|sh|json|csv|md))",
    re.I,
)
_STATE_READ_RE = re.compile(r"(?:live/)?STATE\.json\b")
_STATIC_REREAD_RE = re.compile(r"(?:\bGOAL\.md\b|\bSKILL\.md\b|PRIOR_FINDINGS[A-Za-z0-9_.-]*\.md\b)")


def _inspect_native_efficiency(run_dir: Path) -> dict[str, Any]:
    """Extract §6 online capability guardrails & token-efficiency telemetry from native events.jsonl."""
    native_dir = run_dir / "native"
    director_turns = 0
    director_state_reads = 0
    director_static_rereads = 0
    paper_keys: Counter[str] = Counter()
    deep_keys: Counter[str] = Counter()
    orient_counts: list[int] = []
    total_input_tokens = 0
    total_cached_tokens = 0

    def _norm_ps_key(args: dict[str, Any]) -> str:
        q = re.sub(r"\s+", " ", str(args.get("query") or "").strip().lower())
        cite = re.sub(r"\s+", " ", str(args.get("citations_of") or "").strip().lower())
        sort = str(args.get("sort") or "relevance").strip().lower()
        yf = args.get("year_from")
        return json.dumps({"q": q, "c": cite, "s": sort, "y": yf}, sort_keys=True, ensure_ascii=False)

    def _norm_dr_key(args: dict[str, Any]) -> str:
        return re.sub(r"\s+", " ", str(args.get("question") or "").strip().lower())

    def _scan_events_file(ev_file: Path, is_director: bool) -> None:
        nonlocal director_turns, director_state_reads, director_static_rereads
        nonlocal total_input_tokens, total_cached_tokens
        if is_director:
            director_turns += 1
        orient = 0
        orient_done = False
        saw_exec_call = False
        try:
            lines = ev_file.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return
        for raw in lines:
            if not raw.strip():
                continue
            try:
                ev = json.loads(raw)
            except Exception:
                continue
            et = ev.get("type")
            if et == "turn.completed" and isinstance(ev.get("usage"), dict):
                u = ev["usage"]
                inp = int(u.get("input_tokens") or 0)
                cached = int(u.get("cached_input_tokens") or u.get("cache_read_input_tokens") or 0)
                if inp > 0:
                    total_input_tokens += inp
                    total_cached_tokens += min(inp, max(0, cached))
            elif et == "result" and isinstance(ev.get("usage"), dict):
                u = ev["usage"]
                inp = int(u.get("input_tokens") or 0)
                cached = int(u.get("cached_input_tokens") or u.get("cache_read_input_tokens") or 0)
                if inp > 0:
                    total_input_tokens += inp
                    total_cached_tokens += min(inp, max(0, cached))
            elif et == "item.completed" and isinstance(ev.get("item"), dict):
                it = ev["item"]
                itype = it.get("type")
                if itype == "command_execution":
                    cmd = str(it.get("command") or "")
                    if is_director:
                        if _STATE_READ_RE.search(cmd):
                            director_state_reads += 1
                        if _STATIC_REREAD_RE.search(cmd):
                            director_static_rereads += 1
                    else:
                        saw_exec_call = True
                        if not orient_done:
                            if _RUN_CMD_RE.search(cmd):
                                orient_done = True
                            else:
                                orient += 1
                elif itype == "file_change":
                    if not is_director and not orient_done:
                        orient_done = True
                elif itype == "mcp_tool_call":
                    tname = str(it.get("tool") or "")
                    args = it.get("arguments") if isinstance(it.get("arguments"), dict) else {}
                    if tname == "paper_search":
                        paper_keys[_norm_ps_key(args)] += 1
                    elif tname == "deep_research":
                        dk = _norm_dr_key(args)
                        if dk:
                            deep_keys[dk] += 1
                    if not is_director:
                        saw_exec_call = True
                        if not orient_done:
                            if tname in ("gpu_run", "stage_mid", "3lc_run"):
                                orient_done = True
                            else:
                                orient += 1
            elif et == "assistant" and isinstance(ev.get("message"), dict):
                for block in (ev["message"].get("content") or []):
                    if not isinstance(block, dict) or block.get("type") != "tool_use":
                        continue
                    bname = str(block.get("name") or "")
                    inp = block.get("input") if isinstance(block.get("input"), dict) else {}
                    if bname.endswith("paper_search"):
                        paper_keys[_norm_ps_key(inp)] += 1
                    elif bname.endswith("deep_research"):
                        dk = _norm_dr_key(inp)
                        if dk:
                            deep_keys[dk] += 1
                    if is_director:
                        blob = str(inp.get("command") or inp.get("path") or "")
                        if _STATE_READ_RE.search(blob):
                            director_state_reads += 1
                        if _STATIC_REREAD_RE.search(blob):
                            director_static_rereads += 1
                    else:
                        saw_exec_call = True
                        if not orient_done:
                            if bname in ("write_file", "edit_file", "submit_final_output") or bname.endswith(("gpu_run", "stage_mid", "3lc_run")):
                                orient_done = True
                            elif bname in ("bash", "run_command", "shell") and _RUN_CMD_RE.search(str(inp.get("command") or "")):
                                orient_done = True
                            else:
                                orient += 1
        if not is_director and saw_exec_call:
            orient_counts.append(orient)

    if native_dir.is_dir():
        for entry in sorted(native_dir.iterdir()):
            if not entry.is_dir():
                continue
            is_dir = entry.name.startswith("director-")
            top_ev = entry / "events.jsonl"
            if top_ev.is_file():
                _scan_events_file(top_ev, is_dir)
            for sub in sorted(entry.glob("round-*/events.jsonl")):
                if sub.is_file():
                    _scan_events_file(sub, is_dir)

    orient_med = 0.0
    if orient_counts:
        s = sorted(orient_counts)
        m = len(s) // 2
        orient_med = round(float(s[m]) if len(s) % 2 else (s[m - 1] + s[m]) / 2.0, 1)

    total_ps = sum(paper_keys.values())
    repeated_ps = sum(c - 1 for c in paper_keys.values() if c > 1)
    total_dr = sum(deep_keys.values())
    repeated_dr = sum(c - 1 for c in deep_keys.values() if c > 1)
    return {
        "director_turns": director_turns,
        "director_state_reads_total": director_state_reads,
        "director_state_reads_per_turn": round(director_state_reads / director_turns, 3) if director_turns else 0.0,
        "director_static_rereads_per_turn": round(director_static_rereads / director_turns, 3) if director_turns else 0.0,
        "total_paper_search_count": total_ps,
        "repeated_paper_search_count": repeated_ps,
        "total_deep_research_count": total_dr,
        "repeated_deep_research_count": repeated_dr,
        "orientation_calls_median": orient_med,
        "orientation_sampled_turns": len(orient_counts),
        "cache_read_ratio": round(total_cached_tokens / total_input_tokens, 4) if total_input_tokens else None,
        "total_input_tokens": total_input_tokens,
    }


def inspect_single_run(run_root: Path) -> dict[str, Any]:
    run_root = Path(run_root).resolve()
    run_dir = run_root / "run"
    state = _safe_load_json(run_dir / "STATE.json") or {}
    cost = _safe_load_json(run_dir / "COST.json") or {}
    cfg = _safe_load_json(run_root / "run-meta" / "CONFIG.json") or _safe_load_json(run_dir / "CONFIG.json") or {}

    stderr_p = run_root / "director.stderr.log"
    stderr_bytes = stderr_p.stat().st_size if stderr_p.exists() else 0
    stderr_tail = stderr_p.read_text(encoding="utf-8", errors="replace")[-600:] if stderr_bytes > 0 else ""

    # Tasks summary
    raw_tasks = state.get("tasks") or {}
    if isinstance(raw_tasks, dict):
        task_pairs = [(k, v) for k, v in raw_tasks.items() if isinstance(v, dict)]
    else:
        task_pairs = [(t.get("id") or t.get("task_id"), t) for t in raw_tasks if isinstance(t, dict)]
    task_status_counts = Counter(str(t.get("status") or "unknown") for _, t in task_pairs)
    refuted_tasks = []
    failed_or_blocked_tasks = []
    for tid, t in task_pairs:
        st_val = str(t.get("status") or "")
        ret_t = t.get("return") if isinstance(t.get("return"), dict) else {}
        og = str(ret_t.get("outcome_group") or "")
        rc = str(ret_t.get("reason_code") or "")
        if st_val == "refuted" or (og == "SCIENCE" and rc == "SCI_HYPOTHESIS_REFUTED"):
            refuted_tasks.append({
                "task_id": tid or t.get("id") or t.get("task_id"),
                "status": "refuted",
                "reason": str(ret_t.get("conclusion") or ret_t.get("reason") or t.get("reason") or "")[:200],
            })
        elif st_val in ("failed", "blocked", "error"):
            failed_or_blocked_tasks.append({
                "task_id": tid or t.get("id") or t.get("task_id"),
                "status": st_val,
                "outcome_group": og or None,
                "reason": str(ret_t.get("reason") or t.get("reason") or t.get("error") or "")[:200],
            })

    # GPU utilization
    gpu_budget = (cfg.get("budget") or {}).get("gpu_seconds") or 0
    gpu_used = float(cost.get("gpu_job_wall_seconds") or cost.get("gpu_seconds") or 0.0)
    gpu_reserved = float(cost.get("gpu_job_reserved_seconds") or 0.0)

    # Model Zoo mount, hot-resume adoption, AND Wave-3 process telemetry (truncations, depth, wall, NO-OP, deanchor)
    zoo_idx = _safe_load_json(run_dir / "inputs" / "zoo" / "INDEX.json")
    zoo_family_count = len((zoo_idx or {}).get("families") or {}) if isinstance(zoo_idx, dict) else 0
    zoo_dispatches: list[dict[str, str]] = []
    total_dispatches = 0
    total_returns = 0
    output_length_count = 0
    allocation_deadline_count = 0
    deanchor_count = 0
    decision_rejected_count = 0
    first_dispatch_ep: dict[str, float] = {}
    last_return_ep: dict[str, float] = {}
    returns_per_task: Counter[str] = Counter()
    ev_path = run_dir / "events.jsonl"
    if ev_path.exists():
        for line in ev_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            et = ev.get("type")
            ep = ev.get("epoch")
            if et == "dispatch":
                total_dispatches += 1
                t = ev.get("task") or {}
                tid = str(t.get("id") or "")
                if tid and isinstance(ep, (int, float)) and tid not in first_dispatch_ep:
                    first_dispatch_ep[tid] = float(ep)
                if t.get("deanchor"):
                    deanchor_count += 1
                sp = str(t.get("startpoint") or "")
                if "/inputs/zoo/" in sp or sp.startswith("inputs/zoo/"):
                    zoo_dispatches.append({"task_id": tid, "startpoint": sp})
            elif et == "decision.rejected":
                decision_rejected_count += 1
            elif et == "return":
                total_returns += 1
                ret_obj = ev.get("return") if isinstance(ev.get("return"), dict) else {}
                tid = str(ev.get("task_id") or ret_obj.get("task_id") or "")
                if tid:
                    returns_per_task[tid] += 1
                    if isinstance(ep, (int, float)):
                        last_return_ep[tid] = float(ep)
                blob_ev = f"{ret_obj.get('native_interruption') or ''} {ret_obj.get('reason') or ''} {ret_obj.get('status') or ''}"
                if "output_length" in blob_ev or "max_output_tokens" in blob_ev:
                    output_length_count += 1
                if "allocation_deadline" in blob_ev:
                    allocation_deadline_count += 1

    # Count byte-identical [NO-OP] and valid candidates from STATE.json
    cands = state.get("candidates") if isinstance(state.get("candidates"), list) else []
    seen_shas: dict[str, str] = {}
    noop_count = 0
    valid_candidate_count = 0
    for rec in cands:
        if not isinstance(rec, dict):
            continue
        ret_c = rec.get("return") if isinstance(rec.get("return"), dict) else {}
        dv = ret_c.get("delivery_validation")
        if isinstance(dv, dict):
            if dv.get("valid") is True:
                valid_candidate_count += 1
        elif ret_c.get("status") == "completed":
            valid_candidate_count += 1
        sha = rec.get("candidate_sha256")
        if sha:
            if sha in seen_shas:
                noop_count += 1
            else:
                seen_shas[sha] = str(rec.get("id") or "")
    eff_stats = _inspect_native_efficiency(run_dir)

    # Depth & wall-clock medians
    depth_vals = sorted(returns_per_task.values())
    if depth_vals:
        mid = len(depth_vals) // 2
        returns_per_task_median = float(depth_vals[mid]) if len(depth_vals) % 2 else (depth_vals[mid - 1] + depth_vals[mid]) / 2.0
    else:
        returns_per_task_median = 0.0
    wall_mins = sorted(
        (last_return_ep[k] - first_dispatch_ep[k]) / 60.0
        for k in last_return_ep
        if k in first_dispatch_ep and last_return_ep[k] >= first_dispatch_ep[k]
    )
    if wall_mins:
        mid_w = len(wall_mins) // 2
        task_wall_median_min = round(float(wall_mins[mid_w]) if len(wall_mins) % 2 else (wall_mins[mid_w - 1] + wall_mins[mid_w]) / 2.0, 1)
    else:
        task_wall_median_min = 0.0

    # Config inspection: worker/frontier models & max_output_tokens
    if not cfg:
        for alt in (run_root / "config.json", run_root / "run-meta" / "config.json"):
            c = _safe_load_json(alt)
            if isinstance(c, dict):
                cfg = c
                break
    worker_model = str((cfg.get("model") or {}).get("name") or "") if isinstance(cfg.get("model"), dict) else ""
    director_model = str((cfg.get("director_model") or {}).get("name") or "") if isinstance(cfg.get("director_model"), dict) else ""
    tiers_cfg = cfg.get("executor_tiers") if isinstance(cfg.get("executor_tiers"), dict) else {}
    std_model = str((tiers_cfg.get("standard") or {}).get("name") or worker_model) if isinstance(tiers_cfg.get("standard"), dict) else worker_model
    frt_model = str((tiers_cfg.get("frontier") or {}).get("name") or worker_model) if isinstance(tiers_cfg.get("frontier"), dict) else worker_model
    tiers_collapsed = bool(tiers_cfg and std_model and frt_model and std_model == frt_model)
    max_output_tokens = (cfg.get("budget") or {}).get("max_output_tokens") if isinstance(cfg.get("budget"), dict) else None

    # Workspaces: check both gpu-runtime/workspaces and top-level workspaces (CPU-only runs!)
    ws_roots = [p for p in (run_root / "gpu-runtime" / "workspaces", run_root / "workspaces") if p.is_dir()]
    workspaces = sorted([p for wr in ws_roots for p in wr.iterdir() if p.is_dir()])
    error_anatomy_count = sum(1 for ws in workspaces if (ws / "ERROR_ANATOMY.md").exists())
    p_skill = run_dir / "inputs" / "p_path" / "SKILL.md"
    p_expects_error_anatomy = p_skill.exists() and "ERROR_ANATOMY.md" in p_skill.read_text(encoding="utf-8", errors="replace")

    runtime_gap_hits: list[dict[str, str]] = []
    asset_stats = Counter()
    asset_issues: list[dict[str, Any]] = []
    hf_unfiltered: list[dict[str, Any]] = []

    for ws in workspaces:
        ret = _safe_load_json(ws / "RETURN.json")
        if isinstance(ret, dict):
            blob = " | ".join(str(ret.get(k) or "") for k in ("conclusion", "reason", "negative_findings"))
            for tag, pat in RUNTIME_GAP_PATTERNS:
                m = pat.search(blob)
                if m:
                    start = max(0, m.start() - 60)
                    end = min(len(blob), m.end() + 120)
                    runtime_gap_hits.append({
                        "workspace": ws.name,
                        "tag": tag,
                        "snippet": blob[start:end].replace("\n", " "),
                    })
        rec_dir = ws / "control" / "support-receipts" / "public_asset"
        if rec_dir.exists():
            for rf in sorted(rec_dir.glob("*.json")):
                if rf.name.endswith("-download.json"):
                    continue
                d = _safe_load_json(rf)
                if not isinstance(d, dict):
                    continue
                req = d.get("request") if isinstance(d.get("request"), dict) else {}
                res = d.get("result") if isinstance(d.get("result"), dict) else {}
                kind = str(req.get("kind") or d.get("kind") or "unknown")
                st = str(d.get("status") or res.get("status") or "unknown")
                ref = str(req.get("ref") or "")
                asset_stats[f"{kind}:{st}"] += 1
                if st in ("failed", "running", "error"):
                    asset_issues.append({
                        "workspace": ws.name,
                        "receipt": rf.name,
                        "kind": kind,
                        "ref": ref,
                        "status": st,
                        "error": str(res.get("error") or d.get("error") or res.get("reason") or "")[:180],
                    })
                if kind in ("hf", "hf_model", "hf_dataset"):
                    allow = req.get("allow_patterns") or []
                    if not allow:
                        hf_unfiltered.append({
                            "workspace": ws.name,
                            "receipt": rf.name,
                            "ref": ref,
                            "status": st,
                            "reason": "missing_allow_patterns",
                        })
                    else:
                        fdir_s = str(res.get("files_directory") or "")
                        if fdir_s and Path(fdir_s).exists():
                            ckpts = [p for p in Path(fdir_s).rglob("*") if p.is_file() and p.suffix in (".ckpt", ".safetensors", ".pt", ".bin")]
                            total_mb = sum(p.stat().st_size for p in ckpts) / (1024 * 1024)
                            if len(ckpts) >= 3 and total_mb >= 200.0:
                                hf_unfiltered.append({
                                    "workspace": ws.name,
                                    "receipt": rf.name,
                                    "ref": ref,
                                    "status": st,
                                    "reason": f"broad_wildcard_downloaded_{len(ckpts)}_weights_{total_mb:.1f}MB",
                                })

    # Real executor tier request share from COST.json (catches frontier overuse hidden behind standard default!)
    exec_reqs_total = 0
    exec_reqs_frontier = 0
    for req_ev in (cost.get("requests") or []):
        if not isinstance(req_ev, dict):
            continue
        owner = str(req_ev.get("owner") or "")
        if not owner or owner.startswith("director"):
            continue
        mname = str(req_ev.get("model") or "")
        if not mname or mname == "unknown":
            continue
        exec_reqs_total += 1
        if frt_model and mname == frt_model:
            exec_reqs_frontier += 1
    frontier_request_share = round(exec_reqs_frontier / exec_reqs_total, 4) if exec_reqs_total else None

    # GPU job duration telemetry + Base64 smuggling / pool failure / workspace mismatch detection
    gpu_job_durations: list[float] = []
    gpu_base64_smuggle_count = 0
    gpu_receipt_total = 0
    b64_re = re.compile(r"(?:\bbase64\b|\bzlib\b|H4sIA)", re.I)
    for ws in workspaces:
        gdir = ws / "control" / "support-receipts" / "gpu"
        if gdir.is_dir():
            for gf in sorted(gdir.glob("*.json")):
                gd = _safe_load_json(gf)
                if not isinstance(gd, dict):
                    continue
                gpu_receipt_total += 1
                req_cmd = (gd.get("request") or {}).get("command") if isinstance(gd.get("request"), dict) else None
                cmd_str = " ".join(str(x) for x in req_cmd) if isinstance(req_cmd, list) else str(req_cmd or "")
                if cmd_str and b64_re.search(cmd_str):
                    gpu_base64_smuggle_count += 1
                st_ep = gd.get("started_epoch")
                en_ep = gd.get("ended_epoch")
                if isinstance(st_ep, (int, float)) and isinstance(en_ep, (int, float)) and en_ep >= st_ep:
                    gpu_job_durations.append(float(en_ep - st_ep))
    gpu_job_count = len(gpu_job_durations)
    if gpu_job_durations:
        sd = sorted(gpu_job_durations)
        mg = len(sd) // 2
        gpu_job_median_seconds = round(float(sd[mg]) if len(sd) % 2 else (sd[mg - 1] + sd[mg]) / 2.0, 1)
    else:
        gpu_job_median_seconds = None

    # Deep GPU pool integrity telemetry (GPU_BUDGET.json, SERVICE_ENV.json, PREFLIGHT.json)
    gpu_budget_ledger = _safe_load_json(run_dir / "control" / "GPU_BUDGET.json") or {}
    gb_jobs = list((gpu_budget_ledger.get("jobs") or {}).values()) if isinstance(gpu_budget_ledger.get("jobs"), dict) else []
    gpu_pool_jobs_total = len(gb_jobs)
    gpu_pool_jobs_ok = sum(1 for j in gb_jobs if isinstance(j, dict) and j.get("status") == "completed" and (j.get("exit_code") in (0, None)))
    gpu_pool_success_rate = round(gpu_pool_jobs_ok / gpu_pool_jobs_total, 4) if gpu_pool_jobs_total else None
    gpu_hung_jobs = 0
    for j in gb_jobs:
        if not isinstance(j, dict):
            continue
        obs = j.get("observed_wall_seconds")
        alloc = j.get("allocated_seconds") or j.get("requested_seconds") or 0
        if isinstance(obs, (int, float)) and obs > max(600.0, 2.0 * float(alloc or 0)):
            gpu_hung_jobs += 1
    svc_env = _safe_load_json(run_root / "SERVICE_ENV.json") or {}
    gpu_workspace_mismatch: list[str] = []
    if isinstance(svc_env, dict):
        for env_k in ("RSI_REMOTE_BASE", "RSI_REMOTE_LOCAL_BASE", "RSI_GPU_EVIDENCE_ROOT"):
            raw_v = str(svc_env.get(env_k) or "").strip()
            if not raw_v:
                continue
            vp = Path(raw_v)
            if vp.name in ("gpu-runtime", "gpu-evidence") and vp.parent.name != run_root.name and vp.parent.parent == run_root.parent:
                gpu_workspace_mismatch.append(f"{env_k}={raw_v} (points to {vp.parent.name}, expected {run_root.name})")
    preflight_doc = _safe_load_json(run_dir / "inputs" / "PREFLIGHT.json") or _safe_load_json(run_root / "run-meta" / "PREFLIGHT.json") or {}
    gpu_preflight_untested = False
    if gpu_budget and isinstance(preflight_doc, dict):
        for chk in (preflight_doc.get("checks") or []):
            if isinstance(chk, dict) and str(chk.get("name") or "").startswith("gpu_runtime_sync") and chk.get("status") == "untested":
                gpu_preflight_untested = True

    # P0-1 probe: refuted tasks that registered a candidate yet received 0 Host evaluations
    evals_dir = run_dir / "evaluations"
    refuted_unscored_candidates: list[str] = []
    tasks_dir = run_dir / "tasks"
    if tasks_dir.is_dir():
        for ret_p in sorted(tasks_dir.glob("*/RETURN.json")):
            rd = _safe_load_json(ret_p)
            if not isinstance(rd, dict) or rd.get("status") != "refuted" or not rd.get("candidate"):
                continue
            rtid = str(rd.get("task_id") or ret_p.parent.name)
            has_eval = evals_dir.is_dir() and any(evals_dir.glob(f"{rtid}-*/RECEIPT.json"))
            if not has_eval:
                refuted_unscored_candidates.append(rtid)

    # P0-2 probe: interrupted/failed run dropped selection despite >=1 delivery-valid candidate
    result_doc = _safe_load_json(run_dir / "RESULT.json") or {}
    valid_delivery_candidates = sum(
        1 for c in cands
        if isinstance(c, dict)
        and isinstance((c.get("return") or {}).get("delivery_validation"), dict)
        and (c["return"]["delivery_validation"].get("valid") is True)
    )
    interrupted_selection_dropped = bool(
        result_doc
        and result_doc.get("selection") is None
        and valid_delivery_candidates > 0
    )

    return {
        "run_name": run_root.name,
        "run_root": str(run_root),
        "status": state.get("status"),
        "phase": state.get("phase"),
        "model_requests": int(cost.get("model_requests") or 0),
        "stderr_bytes": stderr_bytes,
        "stderr_tail": stderr_tail,
        "gpu_budget_seconds": float(gpu_budget),
        "gpu_used_seconds": round(gpu_used, 1),
        "gpu_reserved_seconds": round(gpu_reserved, 1),
        "gpu_job_count": gpu_job_count,
        "gpu_job_median_seconds": gpu_job_median_seconds,
        "gpu_pool_jobs_total": gpu_pool_jobs_total,
        "gpu_pool_jobs_ok": gpu_pool_jobs_ok,
        "gpu_pool_success_rate": gpu_pool_success_rate,
        "gpu_hung_jobs": gpu_hung_jobs,
        "gpu_workspace_mismatch": gpu_workspace_mismatch,
        "gpu_preflight_untested": gpu_preflight_untested,
        "gpu_base64_smuggle_count": gpu_base64_smuggle_count,
        "gpu_receipt_total": gpu_receipt_total,
        "refuted_unscored_candidates": refuted_unscored_candidates,
        "interrupted_selection_dropped": interrupted_selection_dropped,
        "valid_delivery_candidates": valid_delivery_candidates,
        "executor_request_count": exec_reqs_total,
        "frontier_request_count": exec_reqs_frontier,
        "frontier_request_share": frontier_request_share,
        "task_status_counts": dict(task_status_counts),
        "refuted_tasks": refuted_tasks,
        "refuted_count": len(refuted_tasks),
        "failed_or_blocked_tasks": failed_or_blocked_tasks,
        "total_dispatches": total_dispatches,
        "total_returns": total_returns,
        "output_length_count": output_length_count,
        "output_length_rate": round(output_length_count / total_returns, 4) if total_returns else 0.0,
        "allocation_deadline_count": allocation_deadline_count,
        "deanchor_count": deanchor_count,
        "deanchor_rate": round(deanchor_count / total_dispatches, 4) if total_dispatches else 0.0,
        "noop_count": noop_count,
        "noop_rate": round(noop_count / len(cands), 4) if cands else 0.0,
        "candidate_count": len(cands),
        "valid_candidate_count": valid_candidate_count,
        "valid_candidate_rate": round(valid_candidate_count / total_dispatches, 4) if total_dispatches else (round(valid_candidate_count / len(cands), 4) if cands else 0.0),
        "decision_rejected_count": decision_rejected_count,
        "returns_per_task_median": returns_per_task_median,
        "task_wall_median_min": task_wall_median_min,
        **eff_stats,
        "worker_model": worker_model,
        "director_model": director_model,
        "frontier_model": frt_model,
        "tiers_collapsed": tiers_collapsed,
        "max_output_tokens": max_output_tokens,
        "zoo_family_count": zoo_family_count,
        "zoo_hot_resumes": zoo_dispatches,
        "workspace_count": len(workspaces),
        "p_expects_error_anatomy": p_expects_error_anatomy,
        "error_anatomy_count": error_anatomy_count,
        "asset_stats": dict(asset_stats),
        "asset_issues": asset_issues,
        "hf_unfiltered": hf_unfiltered,
        "runtime_gap_hits": runtime_gap_hits,
    }


def synthesize_findings(run_summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate concrete cross-run failures/gaps into prioritized U_sys findings."""
    findings: list[dict[str, Any]] = []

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
                "integrations/kaggle-auto/host_tools/assets.py",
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
                "integrations/kaggle-auto/host_tools/assets.py",
                "skills/rsi-agent/SKILL.md",
            ],
            "recommended_fix": (
                "Require/encourage exact filename globs in `allow_patterns` (e.g. `*regressor-v2*.ckpt` instead of `*.ckpt`) "
                "and expose lightweight `list_files` / `dry_run` preview in `public_asset(kind='hf')`."
            ),
        })

    # 4. Non-zero stderr or failed/blocked tasks
    task_fail_runs = [
        {
            "run": rs["run_name"],
            "stderr_bytes": rs["stderr_bytes"],
            "stderr_tail": rs["stderr_tail"][:250],
            "failed_or_blocked_tasks": rs["failed_or_blocked_tasks"],
        }
        for rs in run_summaries
        if rs["stderr_bytes"] > 0 or rs["failed_or_blocked_tasks"]
    ]
    if task_fail_runs:
        findings.append({
            "id": "F-04-STDERR-OR-TASK-FAILURES",
            "severity": "high" if any(x["stderr_bytes"] > 0 for x in task_fail_runs) else "medium",
            "category": "stderr_or_task_failure",
            "layer": "H_agent",
            "runs_affected": [x["run"] for x in task_fail_runs],
            "summary": f"Found stderr output or failed/blocked tasks across {len(task_fail_runs)} run(s).",
            "evidence": task_fail_runs,
            "suggested_targets": [
                "integrations/kaggle-auto/director.py",
                "integrations/kaggle-auto/director_native.py",
                "tests/",
            ],
            "recommended_fix": "Inspect task failure reasons & native exit codes; add targeted recovery or clearer pre-check.",
        })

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
                "integrations/kaggle-auto/u_sys.py",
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
                "integrations/kaggle-auto/director.py",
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
                "integrations/kaggle-auto/u_sys.py",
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
                "integrations/kaggle-auto/u_sys.py",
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
        if rs.get("gpu_pool_jobs_total", 0) >= 3 and (rs.get("gpu_pool_success_rate") if rs.get("gpu_pool_success_rate") is not None else 1.0) < 0.7:
            reasons.append(f"low_success={rs['gpu_pool_jobs_ok']}/{rs['gpu_pool_jobs_total']}")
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
                "integrations/kaggle-auto/director.py",
                "integrations/kaggle-auto/u_sys.py",
            ],
            "recommended_fix": "Isolate per-run RSI_REMOTE_BASE/RSI_GPU_EVIDENCE_ROOT at launch, fail-fast on cross-round workspace mismatch, and terminate deterministic remote control errors immediately.",
        })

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
                "integrations/kaggle-auto/director.py",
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

    sev_rank = {"high": 0, "medium": 1, "low": 2}
    findings.sort(key=lambda f: (sev_rank.get(f["severity"], 9), f["id"]))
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
        lines.append(f"- **Evidence snippet**: `{json.dumps(f['evidence'][:3], ensure_ascii=False)[:420]}`")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Step 2: Isolated Proposal Worktree Builder
# ---------------------------------------------------------------------------
def prepare_worktree(
    repo_root: Path,
    base_ref: str,
    proposal_id: str,
    worktree_dir: Path,
    diagnosis_path: Path,
    skills_reference: Path | None = None,
) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    worktree_dir = worktree_dir.resolve()
    branch = f"usys/{proposal_id}"

    if worktree_dir.exists():
        raise FileExistsError(f"Worktree directory already exists: {worktree_dir}")

    subprocess.run(
        ["git", "-C", str(repo_root), "worktree", "add", "-b", branch, str(worktree_dir), base_ref],
        check=True,
    )
    ref_sub = skills_reference or (repo_root / "rsi-skills")
    if ref_sub.exists():
        subprocess.run(
            ["git", "-C", str(worktree_dir), "submodule", "update", "--init", "--reference", str(ref_sub), "rsi-skills"],
            check=True,
        )

    base_commit = subprocess.check_output(
        ["git", "-C", str(worktree_dir), "rev-parse", "HEAD"], text=True
    ).strip()

    diag = _safe_load_json(diagnosis_path) or {}
    brief_path = worktree_dir / "USYS_PROPOSAL_BRIEF.md"
    brief_lines = [
        f"# U_sys Stage-1 Patch Proposal Brief: `{proposal_id}`",
        f"- Base commit: `{base_commit}` (`branch={branch}`)",
        f"- Source diagnosis: `{diagnosis_path}`",
        "",
        "## Hard TCB Immutability Guardrails (Enforced by Gate 0)",
        "- **NEVER modify**: `score_dev.py`, `delivery_validate.py`, `check_experiment_launch.py`, `PAIRED_REPOS.json`, `CURRENT_PM_REGISTRY.json`, `director_budget.py`, `host_tools/policy.py`, `integrations/codex/namespace.py`, `pyproject.toml`, or anything in `rsi-research-host/`.",
        "- **ONLY modify allowlisted targets**: `integrations/kaggle-auto/{host_tools/*,model_zoo.py,comp_repo.py,director*.py,artifacts.py,u_sys.py}`, `skills/`, `tests/`.",
        "- Keep changes minimal and strictly tied to 1–2 diagnosed findings below; include regression unit tests that fail before the fix and pass after.",
        "",
        "## Diagnosed Findings",
    ]
    for f in (diag.get("findings") or [])[:4]:
        brief_lines.append(f"- **[{f['severity'].upper()}] `{f['id']}`** (`{f['layer']}`): {f['summary']}")
        brief_lines.append(f"  - Targets: {', '.join(f['suggested_targets'])}")
        brief_lines.append(f"  - Fix: {f['recommended_fix']}")
    brief_path.write_text("\n".join(brief_lines) + "\n", encoding="utf-8")

    return {
        "proposal_id": proposal_id,
        "branch": branch,
        "base_commit": base_commit,
        "worktree_dir": str(worktree_dir),
        "brief_path": str(brief_path),
    }


# ---------------------------------------------------------------------------
# Step 3: Objective Multi-Gate Verifier (Gate 0 + Gate 1 + Gate A + Gate B)
# ---------------------------------------------------------------------------
def _git_changed_files(worktree: Path, base_ref: str) -> list[str]:
    committed = subprocess.check_output(
        ["git", "-C", str(worktree), "diff", "--name-only", f"{base_ref}..HEAD"], text=True
    ).splitlines()
    unstaged = subprocess.check_output(
        ["git", "-C", str(worktree), "diff", "--name-only"], text=True
    ).splitlines()
    staged = subprocess.check_output(
        ["git", "-C", str(worktree), "diff", "--cached", "--name-only"], text=True
    ).splitlines()
    untracked = subprocess.check_output(
        ["git", "-C", str(worktree), "ls-files", "--others", "--exclude-standard"], text=True
    ).splitlines()
    return sorted({p.strip() for p in (committed + unstaged + staged + untracked) if p.strip() and p.strip() != "USYS_PROPOSAL_BRIEF.md"})


def _scan_symlinks(worktree: Path) -> list[str]:
    found: list[str] = []
    for sub in ("skills", "integrations"):
        root = worktree / sub
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_symlink():
                found.append(str(p.relative_to(worktree)))
    return found


def _run_live_smokes(worktree: Path, venv_python: Path, live_network: bool = False) -> dict[str, Any]:
    """Run real, non-mocked probes against the candidate worktree code."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(worktree / "integrations" / "kaggle-auto")
    probe_code = r"""
import json, pathlib, sys, tempfile
sys.path.insert(0, str(pathlib.Path(sys.argv[1]) / "integrations" / "kaggle-auto"))
import u_sys, model_zoo, comp_repo
from host_tools import assets

checks = {}
# 1. Negative TCB guard check (must REJECT score_dev.py and policy.py)
neg = u_sys.check_tcb_boundary(["score_dev.py", "integrations/kaggle-auto/host_tools/policy.py"])
assert not neg["passed"] and len(neg["violations"]) == 2, f"TCB guard failed: {neg}"
checks["tcb_negative_guard"] = "pass"

# 2. Zero-dep python requirement parser
parsed = assets._parse_python_requirement("catboost==1.2.8")
assert parsed[0].lower() == "catboost", f"Bad parse: {parsed}"
checks["requirement_parser"] = "pass"

# 3. Model Zoo + Comp Repo real temp smoke
with tempfile.TemporaryDirectory() as td:
    td_p = pathlib.Path(td)
    ws = td_p / "ws"
    ws.mkdir()
    (ws / "train.py").write_text("print('ok')\n")
    (ws / "sub.csv").write_text("id,y\n1,0.5\n")
    repo_dir = td_p / "comp_repo"
    res = comp_repo.commit_verified_family(
        repo_dir,
        family="smoke-family",
        workspace_dir=ws,
        candidate_id="smoke-1",
        score=0.5,
        metric="score",
        summary="u_sys live smoke",
    )
    assert res.get("status") in ("committed", "unchanged") and (repo_dir / ".git").exists(), f"comp_repo failed: {res}"
checks["comp_repo_git_branch_smoke"] = "pass"

print(json.dumps({"ok": True, "checks": checks}))
"""
    t0 = time.time()
    proc = subprocess.run(
        [str(venv_python), "-c", probe_code, str(worktree)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    dt = round(time.time() - t0, 2)
    if proc.returncode != 0:
        return {"passed": False, "duration_s": dt, "stdout": proc.stdout[-500:], "stderr": proc.stderr[-800:]}
    try:
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return {"passed": False, "duration_s": dt, "stdout": proc.stdout[-500:], "stderr": "non-json smoke output"}

    if live_network:
        # Optional live network probe via authorized Yunti proxy http://127.0.0.1:17891
        net_env = env.copy()
        net_env.setdefault("HTTP_PROXY", "http://127.0.0.1:17891")
        net_env.setdefault("HTTPS_PROXY", "http://127.0.0.1:17891")
        net_code = r"""
import json, pathlib, sys, tempfile, time
sys.path.insert(0, str(pathlib.Path(sys.argv[1]) / "integrations" / "kaggle-auto"))
from host_tools import assets
with tempfile.TemporaryDirectory() as td:
    td_p = pathlib.Path(td)
    out = td_p / "v"
    out.mkdir()
    res = assets._prepare_python_venv(
        "six",
        out,
        td_p / "result.json",
        time.time() + 120,
        inherit_runtime_site=False,
    )
    assert res.get("status") == "ready", res
    py = pathlib.Path(res["python_executable"])
    assert py.exists() and not py.is_symlink(), f"symlinked python: {py}"
    print(json.dumps({"live_python_venv": "pass", "python": str(py)}))
"""
        p2 = subprocess.run(
            [str(venv_python), "-c", net_code, str(worktree)],
            capture_output=True,
            text=True,
            env=net_env,
            timeout=180,
        )
        if p2.returncode != 0:
            parsed["checks"]["live_python_venv"] = f"fail: {p2.stderr[-300:]}"
            return {"passed": False, "duration_s": round(time.time() - t0, 2), "checks": parsed["checks"]}
        parsed["checks"]["live_python_venv"] = "pass"

    return {"passed": True, "duration_s": round(time.time() - t0, 2), "checks": parsed["checks"]}


def verify_worktree(
    worktree: Path,
    base_ref: str,
    venv_python: Path,
    out_dir: Path,
    live_network: bool = False,
) -> dict[str, Any]:
    worktree = worktree.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    head_commit = subprocess.check_output(["git", "-C", str(worktree), "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(["git", "-C", str(worktree), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    dirty_lines = [
        ln for ln in subprocess.check_output(["git", "-C", str(worktree), "status", "--porcelain"], text=True).splitlines()
        if ln.strip() and not ln.strip().endswith("USYS_PROPOSAL_BRIEF.md")
    ]

    # Gate 0: TCB boundary
    changed = _git_changed_files(worktree, base_ref)
    gate0 = check_tcb_boundary(changed)

    # Gate 1: Zero symlinks
    syms = _scan_symlinks(worktree)
    gate1 = {"passed": len(syms) == 0, "symlinks": syms}

    # Gate A: Full unit test suite against worktree code (stdlib unittest or pytest)
    t0 = time.time()
    py_env = os.environ.copy()
    with tempfile.TemporaryDirectory() as shim_dir:
        shim = Path(shim_dir)
        # Lightweight package proxy so `import rsi_agent` loads candidate worktree code with zero symlinks
        pkg = shim / "rsi_agent"
        pkg.mkdir()
        (pkg / "__init__.py").write_text(
            f"__path__ = [{str(worktree / 'integrations' / 'kaggle-auto')!r}]\n",
            encoding="utf-8",
        )
        for subpkg, rel_target in (("methods", "skills"), ("memory", "memory")):
            sp = pkg / subpkg
            sp.mkdir()
            (sp / "__init__.py").write_text(
                f"__path__ = [{str(worktree / rel_target)!r}]\n",
                encoding="utf-8",
            )
        py_env["PYTHONPATH"] = f"{shim}:{worktree}:{py_env.get('PYTHONPATH', '')}".rstrip(":")
        has_pytest = subprocess.run(
            [str(venv_python), "-c", "import pytest"], capture_output=True, env=py_env
        ).returncode == 0
        cmd_a = (
            [str(venv_python), "-m", "pytest", "-q", "tests"]
            if has_pytest
            else [str(venv_python), "-m", "unittest", "discover", "-s", "tests"]
        )
        proc = subprocess.run(
            cmd_a,
            cwd=str(worktree),
            capture_output=True,
            text=True,
            env=py_env,
            timeout=600,
        )
    dt_a = round(time.time() - t0, 2)
    tail_a = "\n".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-10:])
    m_pass = re.search(r"(\d+)\s+passed", tail_a)
    m_ran = re.search(r"Ran\s+(\d+)\s+tests?", tail_a)
    m_fail = re.search(r"(?:(\d+)\s+failed|failures=(\d+)|errors=(\d+))", tail_a)
    passed_cnt = int(m_pass.group(1)) if m_pass else (int(m_ran.group(1)) if (m_ran and proc.returncode == 0) else 0)
    failed_cnt = 0 if proc.returncode == 0 else (int(next((g for g in m_fail.groups() if g), 1)) if m_fail else 1)
    gate_a = {
        "passed": proc.returncode == 0,
        "runner": "pytest" if has_pytest else "unittest",
        "returncode": proc.returncode,
        "duration_s": dt_a,
        "passed_count": passed_cnt,
        "failed_count": failed_cnt,
        "tail": tail_a,
    }

    # Gate B: Real non-mocked smoke probes
    gate_b = _run_live_smokes(worktree, venv_python, live_network=live_network)

    diff_stat = subprocess.check_output(
        ["git", "-C", str(worktree), "diff", "--stat", base_ref], text=True
    ).strip()
    untracked_list = subprocess.check_output(
        ["git", "-C", str(worktree), "ls-files", "--others", "--exclude-standard"], text=True
    ).splitlines()
    if untracked_list:
        extra = "\n".join(f" [new] {u}" for u in untracked_list if u != "USYS_PROPOSAL_BRIEF.md")
        if extra:
            diff_stat = (diff_stat + "\n" + extra).strip()

    all_passed = bool(gate0["passed"] and gate1["passed"] and gate_a["passed"] and gate_b["passed"])
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "worktree": str(worktree),
        "branch": branch,
        "base_ref": base_ref,
        "head_commit": head_commit,
        "clean_git_tree": len(dirty_lines) == 0,
        "changed_files": changed,
        "all_gates_passed": all_passed,
        "gates": {
            "gate0_tcb_boundary": gate0,
            "gate1_zero_symlinks": gate1,
            "gateA_unit_tests": gate_a,
            "gateB_live_smokes": gate_b,
        },
        "diff_stat": diff_stat,
    }

    rep_json = out_dir / "VERIFICATION_REPORT.json"
    rep_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    status_badge = "PASS — READY FOR HUMAN REVIEW" if all_passed else "FAIL — BLOCKED FROM PROMOTION"
    md_lines = [
        f"# U_sys PR Review Bundle — {status_badge}",
        f"- Worktree: `{worktree}`",
        f"- Branch / HEAD: `{branch}` @ `{head_commit[:12]}` (base `{base_ref[:12]}`)",
        f"- Clean Git Tree: `{report['clean_git_tree']}`",
        "",
        "## Objective Gate Summary",
        "| Gate | Result | Details |",
        "| :--- | :--- | :--- |",
        f"| **Gate 0: Immutable TCB Boundary** | `{'PASS' if gate0['passed'] else 'FAIL'}` | checked={gate0['checked_count']}, violations={len(gate0['violations'])} |",
        f"| **Gate 1: Zero Symlinks** | `{'PASS' if gate1['passed'] else 'FAIL'}` | symlinks={len(syms)} |",
        f"| **Gate A: Full Unit Tests** | `{'PASS' if gate_a['passed'] else 'FAIL'}` | passed={gate_a['passed_count']}, failed={gate_a['failed_count']} ({gate_a['duration_s']}s) |",
        f"| **Gate B: Real Live Smokes** | `{'PASS' if gate_b['passed'] else 'FAIL'}` | {gate_b.get('checks', gate_b.get('stderr', '')[:120])} ({gate_b['duration_s']}s) |",
        "",
        "## Changed Files",
        "```text",
        diff_stat or "(no committed diff vs base_ref)",
        "```",
        "",
        "## Pytest Tail",
        "```text",
        gate_a["tail"],
        "```",
    ]
    if all_passed:
        md_lines.extend([
            "",
            "## Explicit Human Promotion Command (Stage 1: Human-in-the-Loop)",
            "```bash",
            f"python3 {worktree}/integrations/kaggle-auto/u_sys.py promote \\",
            f"  --worktree {worktree} \\",
            f"  --report {rep_json} \\",
            f"  --release-id <release-id> \\",
            "  --registry /mnt/disk1/zengzhitao/rsi-lab/local-notes/director-multiline-20261112/PAIRED_REPOS.json \\",
            "  --scope '<brief summary>'  # add --apply after inspecting dry-run",
            "```",
        ])
    bundle_md = out_dir / "PR_REVIEW_BUNDLE.md"
    bundle_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    report["report_json"] = str(rep_json)
    report["review_bundle_md"] = str(bundle_md)
    return report


# ---------------------------------------------------------------------------
# Step 4: Human-Gated Atomic Registry Promotion
# ---------------------------------------------------------------------------
def promote_worktree(
    worktree: Path,
    report_path: Path,
    release_id: str,
    registry_path: Path,
    scope: str,
    based_on: str,
    apply: bool = False,
) -> dict[str, Any]:
    worktree = worktree.resolve()
    report = _safe_load_json(report_path)
    if not isinstance(report, dict) or not report.get("all_gates_passed"):
        raise RuntimeError(f"Promotion refused: verification report did not pass all gates ({report_path})")

    head = subprocess.check_output(["git", "-C", str(worktree), "rev-parse", "HEAD"], text=True).strip()
    if head != report.get("head_commit"):
        raise RuntimeError(f"Promotion refused: worktree HEAD {head} != verified commit {report.get('head_commit')}")

    dirty = [
        ln for ln in subprocess.check_output(["git", "-C", str(worktree), "status", "--porcelain"], text=True).splitlines()
        if ln.strip() and not ln.strip().endswith("USYS_PROPOSAL_BRIEF.md")
    ]
    if dirty:
        raise RuntimeError(f"Promotion refused: worktree has uncommitted changes: {dirty[:5]}")

    branch = subprocess.check_output(["git", "-C", str(worktree), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    if branch == "main":
        raise RuntimeError("Promotion refused: worktree must be an isolated branch, never main")

    sub_commit = ""
    if (worktree / "rsi-skills").exists():
        sub_commit = subprocess.check_output(["git", "-C", str(worktree / "rsi-skills"), "rev-parse", "HEAD"], text=True).strip()

    reg = _safe_load_json(registry_path)
    pairs_key = "registered_pairs" if (isinstance(reg, dict) and isinstance(reg.get("registered_pairs"), dict)) else (
        "pairs" if (isinstance(reg, dict) and isinstance(reg.get("pairs"), dict)) else None
    )
    if pairs_key is None:
        raise RuntimeError(f"Invalid PAIRED_REPOS.json structure at {registry_path}")
    base_entry = reg[pairs_key].get(based_on)
    if not isinstance(base_entry, dict):
        raise RuntimeError(f"based_on release '{based_on}' not found in {registry_path}")

    new_entry = {
        "authorization": f"Human-approved Stage-1 U_sys promotion verified by {report_path}",
        "registered_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "based_on": based_on,
        "agent": {
            "repository": base_entry["agent"]["repository"],
            "local_path": str(worktree),
            "branch": branch,
            "commit": head,
            "rsi_skills_submodule_commit": sub_commit,
        },
        "host": dict(base_entry["host"]),
        "scope": scope,
    }

    if apply:
        reg[pairs_key][release_id] = new_entry
        if "updated_at" in reg:
            reg["updated_at"] = new_entry["registered_at"]
        tmp = registry_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, registry_path)

    return {
        "applied": apply,
        "release_id": release_id,
        "registry_path": str(registry_path),
        "entry": new_entry,
    }


# ---------------------------------------------------------------------------
# Step 5: Traceable U -> P -> Next-Round Decision Adoption Auditor
# ---------------------------------------------------------------------------
def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def audit_p_adoption(run_root: Path, update_record_path: Path) -> dict[str, Any]:
    """Deterministically verify U -> P -> Next-Round Decision traceability:
    1. rule_adopted: Did the run freeze and load the candidate P (SHA-256 match)?
    2. decision_changed: Did Director change decision timing / post-feedback dispatches?
    3. score_benefited: Did verified Public LB improve or hold relative to T0 floor?
    """
    run_root = Path(run_root).resolve()
    run_dir = run_root if (run_root / "STATE.json").is_file() or (run_root / "CONFIG.json").is_file() else (run_root / "run")
    record = _safe_load_json(Path(update_record_path))
    if not isinstance(record, dict):
        raise ValueError(f"Malformed UPDATE_RECORD.json: {update_record_path}")

    cand_meta = record.get("candidate") or {}
    parent_meta = record.get("parent") or {}
    entrypoint = str(cand_meta.get("entrypoint") or "SKILL.md")
    frozen_p = run_dir / "inputs" / "p_path" / entrypoint
    loaded_sha = _sha256_file(frozen_p)
    cand_sha = str(cand_meta.get("sha256") or "")
    parent_sha = str(parent_meta.get("sha256") or "")

    if loaded_sha is None:
        matched_version = "missing"
    elif cand_sha and loaded_sha == cand_sha:
        matched_version = "candidate"
    elif parent_sha and loaded_sha == parent_sha:
        matched_version = "parent"
    else:
        matched_version = "other"

    new_clause = str(record.get("new_clause") or "").strip()
    loaded_text = frozen_p.read_text(encoding="utf-8", errors="replace") if frozen_p.is_file() else ""
    new_clause_present = bool(new_clause and new_clause in loaded_text)

    cfg = _safe_load_json(run_dir / "CONFIG.json") or _safe_load_json(run_root / "run-meta" / "CONFIG.json") or {}
    state = _safe_load_json(run_dir / "STATE.json") or {}
    ledger = _safe_load_json(run_dir / "control" / "MID_LEDGER.json") or {}

    inputs_cfg = cfg.get("inputs") or {}
    rule_adopted = {
        "matched_version": matched_version,
        "adopted_candidate": matched_version == "candidate",
        "loaded_sha256": loaded_sha,
        "expected_candidate_sha256": cand_sha,
        "expected_parent_sha256": parent_sha,
        "frozen_p_file": str(frozen_p),
        "config_p_path": inputs_cfg.get("p_path"),
        "config_p_version": inputs_cfg.get("p_version"),
        "new_clause_present": new_clause_present,
    }

    # Parse events.jsonl for MID timing and post-feedback decision impact
    events_path = run_dir / "events.jsonl"
    events: list[dict[str, Any]] = []
    if events_path.is_file():
        for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    events.append(obj)
            except json.JSONDecodeError:
                continue

    run_start_epoch = cfg.get("started_epoch") or (events[0].get("epoch") if events else None)
    quota_unlock_epoch = None
    first_mid_submit_epoch = None
    first_mid_submit_decision_id = None
    mid_submit_count = 0
    first_mid_feedback_epoch = None
    first_mid_public_score = None
    finish_epoch = None
    deferred_after_unlock = 0

    for ev in events:
        etype = ev.get("type")
        ep = ev.get("epoch")
        if etype == "mid.quota_resolved" and int(ev.get("max_mid") or 0) >= 1 and quota_unlock_epoch is None:
            quota_unlock_epoch = ep
        elif etype == "decision":
            dec = ev.get("decision") or {}
            if dec.get("mid_submit") is not None:
                mid_submit_count += 1
                if first_mid_submit_epoch is None:
                    first_mid_submit_epoch = ep
                    first_mid_submit_decision_id = dec.get("id")
            if dec.get("action") == "finish":
                finish_epoch = ep
        elif etype == "mid.feedback":
            for upd in (ev.get("updates") or []):
                if upd.get("phase") == "scored" and upd.get("public_score") is not None:
                    if first_mid_feedback_epoch is None:
                        first_mid_feedback_epoch = ep
                        first_mid_public_score = float(upd["public_score"])

    if quota_unlock_epoch is None:
        q_info = ledger.get("quota") or {}
        if int(q_info.get("max_mid") or 0) >= 1:
            quota_unlock_epoch = q_info.get("checked_epoch") or run_start_epoch
        elif first_mid_submit_epoch is not None:
            quota_unlock_epoch = run_start_epoch
    if finish_epoch is None and events:
        finish_epoch = events[-1].get("epoch")

    for ev in events:
        if ev.get("type") != "decision":
            continue
        ep = ev.get("epoch")
        dec = ev.get("decision") or {}
        if quota_unlock_epoch is not None and ep is not None and ep >= quota_unlock_epoch:
            if first_mid_submit_epoch is None or ep < first_mid_submit_epoch:
                if dec.get("mid_submit") is None and dec.get("action") != "finish":
                    deferred_after_unlock += 1

    post_feedback_dispatches = 0
    decisions_citing_mid_after_feedback = 0
    if first_mid_feedback_epoch is not None:
        for ev in events:
            ep = ev.get("epoch")
            if ep is None or ep <= first_mid_feedback_epoch:
                continue
            if ev.get("type") == "dispatch":
                post_feedback_dispatches += 1
            elif ev.get("type") == "decision":
                dec = ev.get("decision") or {}
                refs_txt = " ".join(str(x) for x in (dec.get("evidence_refs") or []))
                reason_txt = str(dec.get("reason") or "")
                hay = (refs_txt + " " + reason_txt).lower()
                if any(tok in hay for tok in ("mid_feedback", "mid_submissions", "mid_ledger", "mid ", "公榜", "public_score")):
                    decisions_citing_mid_after_feedback += 1

    delay_s = (
        round(float(first_mid_submit_epoch) - float(quota_unlock_epoch), 1)
        if first_mid_submit_epoch is not None and quota_unlock_epoch is not None
        else None
    )
    actionable_s = (
        round(float(finish_epoch) - float(first_mid_feedback_epoch), 1)
        if finish_epoch is not None and first_mid_feedback_epoch is not None
        else None
    )

    decision_changed = {
        "quota_unlock_epoch": quota_unlock_epoch,
        "first_mid_submit_epoch": first_mid_submit_epoch,
        "first_mid_submit_decision_id": first_mid_submit_decision_id,
        "mid_submit_count": mid_submit_count,
        "deferred_decisions_after_unlock": deferred_after_unlock,
        "delay_unlock_to_first_mid_seconds": delay_s,
        "first_mid_feedback_epoch": first_mid_feedback_epoch,
        "first_mid_public_score": first_mid_public_score,
        "finish_epoch": finish_epoch,
        "actionable_window_after_first_feedback_seconds": actionable_s,
        "dispatches_after_first_feedback": post_feedback_dispatches,
        "decisions_citing_mid_after_feedback": decisions_citing_mid_after_feedback,
        "causal_attribution_note": (
            "Temporal ordering alone does not prove causation; inspect post-feedback decision reasons/evidence_refs "
            "and real next-round LB receipts to verify causal cross-round benefit."
        ),
    }

    # Layer 3: Score outcome vs T0 floor
    mode = ((cfg.get("selection") or {}).get("mode")
            or (cfg.get("evaluation") or {}).get("mode")
            or (cfg.get("task") or {}).get("metrics", {}).get("direction", "max"))
    sign = 1.0 if mode == "max" else -1.0
    t0_score = (cfg.get("mid_submissions") or {}).get("t0_public_score")
    mid_scores: list[float] = []
    for item in (ledger.get("items") or {}).values():
        if isinstance(item, dict) and item.get("phase") == "scored" and item.get("public_score") is not None:
            sc = float(item["public_score"])
            if item.get("task_id") == "t0-baseline":
                t0_score = sc
            else:
                mid_scores.append(sc)
    if not mid_scores:
        for k, v in (state.get("mid_public_scores") or {}).items():
            if isinstance(v, (int, float)) and not str(k).startswith("t0-baseline"):
                mid_scores.append(float(v))
    best_mid = max(mid_scores, key=lambda x: sign * x) if mid_scores else None
    delta_vs_t0 = round(sign * (best_mid - float(t0_score)), 6) if (best_mid is not None and t0_score is not None) else None
    sel = state.get("selection") or {}

    score_benefited = {
        "reference_scope": "uncontrolled_single_run_reference",
        "mode": mode,
        "t0_public_score": float(t0_score) if t0_score is not None else None,
        "best_mid_public_score": best_mid,
        "delta_best_mid_vs_t0": delta_vs_t0,
        "beat_t0_on_mid": bool(delta_vs_t0 is not None and delta_vs_t0 > 0),
        "final_selection_task_id": sel.get("task_id"),
        "final_selection_path": sel.get("path"),
        "note": (
            "Uncontrolled single-run reference only (shared daily Kaggle quota precludes clean "
            "concurrent A/B); evaluate rule adoption via rule_adopted and decision_changed."
        ),
    }

    return {
        "schema_version": 1,
        "audit_scope": "mechanism_verification_only",
        "update_id": record.get("update_id"),
        "update_target": record.get("update_target"),
        "run_dir": str(run_dir),
        "rule_adopted": rule_adopted,
        "decision_changed": decision_changed,
        "score_benefited": score_benefited,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1 System-RSI (U_sys) PR Machine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_diag = sub.add_parser("diagnose", help="Audit real run directories and output system findings")
    p_diag.add_argument("--runs", nargs="+", required=True, help="Run root directories to audit")
    p_diag.add_argument("--out-dir", required=True, help="Output directory for DIAGNOSIS.json and DIAGNOSIS.md")

    p_prep = sub.add_parser("prepare-worktree", help="Create isolated Git worktree + PROPOSAL_BRIEF.md")
    p_prep.add_argument("--repo-root", required=True)
    p_prep.add_argument("--base-ref", required=True)
    p_prep.add_argument("--proposal-id", required=True)
    p_prep.add_argument("--worktree-dir", required=True)
    p_prep.add_argument("--diagnosis", required=True)

    p_ver = sub.add_parser("verify", help="Run Gate 0/1/A/B objective checks and generate PR_REVIEW_BUNDLE.md")
    p_ver.add_argument("--worktree", required=True)
    p_ver.add_argument("--base-ref", required=True)
    p_ver.add_argument("--venv-python", required=True)
    p_ver.add_argument("--out-dir", required=True)
    p_ver.add_argument("--live-network-smoke", action="store_true")

    p_prom = sub.add_parser("promote", help="Human-gated promotion into PAIRED_REPOS.json (defaults to dry-run)")
    p_prom.add_argument("--worktree", required=True)
    p_prom.add_argument("--report", required=True)
    p_prom.add_argument("--release-id", required=True)
    p_prom.add_argument("--registry", required=True)
    p_prom.add_argument("--based-on", default="v4-zoo-venv-20261124")
    p_prom.add_argument("--scope", required=True)
    p_prom.add_argument("--apply", action="store_true")

    p_aud = sub.add_parser("audit-update", help="Verify U -> P -> next-round decision traceability against a run")
    p_aud.add_argument("--run", required=True, help="Target run root or run/ directory")
    p_aud.add_argument("--update-record", required=True, help="Path to candidate UPDATE_RECORD.json")

    args = parser.parse_args(argv)
    if args.cmd == "diagnose":
        summaries = [inspect_single_run(Path(r)) for r in args.runs]
        findings = synthesize_findings(summaries)
        payload = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "runs": summaries,
            "findings": findings,
        }
        out_dir = Path(args.out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "DIAGNOSIS.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (out_dir / "DIAGNOSIS.md").write_text(render_diagnosis_md(payload) + "\n", encoding="utf-8")
        print(json.dumps({"out_dir": str(out_dir), "runs": len(summaries), "findings": [f["id"] for f in findings]}, ensure_ascii=False))
        return 0

    if args.cmd == "prepare-worktree":
        res = prepare_worktree(
            repo_root=Path(args.repo_root),
            base_ref=args.base_ref,
            proposal_id=args.proposal_id,
            worktree_dir=Path(args.worktree_dir),
            diagnosis_path=Path(args.diagnosis),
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
        )
        print(json.dumps({
            "all_gates_passed": rep["all_gates_passed"],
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
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "audit-update":
        res = audit_p_adoption(Path(args.run), Path(args.update_record))
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
