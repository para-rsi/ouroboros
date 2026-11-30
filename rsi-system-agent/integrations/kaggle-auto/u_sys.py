"""System-RSI (`U_sys`) Mutable Telemetry Probes, Watchdog & Wave-Pack Compiler.

Architectural Separation of Duties (L1 vs L3):
- Mutable telemetry/diagnostics live here (`u_sys.py`, L1 mutable):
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

try:
    from . import tcb_gate
except ImportError:
    import tcb_gate  # type: ignore[no-redef]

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

RUNTIME_GAP_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("missing_torch_runtime", re.compile(r"(no torch runtime|No module named ['\"]?torch|torch is not installed|CUDA not available)", re.I)),
    ("missing_python_module", re.compile(r"(ModuleNotFoundError|ImportError: No module named)\s+['\"]?([A-Za-z0-9_.\-]+)", re.I)),
    ("hf_download_stuck_or_empty", re.compile(r"(HF asset request stuck|stuck with 0 files|public_asset.*timed out)", re.I)),
    ("symlink_rejected", re.compile(r"(symlink.*reject|reject.*symlink|external symlink)", re.I)),
    ("cuda_oom", re.compile(r"(CUDA out of memory|OutOfMemoryError)", re.I)),
    ("compute_budget_mismatch", re.compile(r"(GPU[- ]?hours|exceeds? (?:the )?(?:pure )?CPU budget|out of CPU budget|CPU[- ]only.{0,40}(?:too slow|infeasible))", re.I)),
    ("output_length_truncated", re.compile(r"(Native output_length interrupted|max_output_tokens)", re.I)),
]

_MERGE_TASK_RE = re.compile(r"(?:^|[-_])(merge|splice|certify|repack|dedup)(?:$|[-_0-9])", re.I)
_DELIVERY_MISMATCH_RE = re.compile(r"(UnicodeDecodeError|utf-?8.*codec.*can't decode|zipfile|expected csv|not a valid csv|IsADirectoryError)", re.I)
_GPU_SCHED_ERR_RE = re.compile(r"(FileExistsError|queued_workspace_busy|queued_no_card|deadline_exceeded)", re.I)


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
            if et in ("turn.completed", "result") and isinstance(ev.get("usage"), dict):
                u = ev["usage"]
                inp = max(0, int(u.get("input_tokens") or 0))
                if "cache_read_input_tokens" in u or "cache_creation_input_tokens" in u:
                    # Anthropic Messages schema: input_tokens excludes cache_read and cache_creation.
                    cached = max(0, int(u.get("cache_read_input_tokens") or 0))
                    created = max(0, int(u.get("cache_creation_input_tokens") or 0))
                    turn_in = inp + cached + created
                    if turn_in > 0:
                        total_input_tokens += turn_in
                        total_cached_tokens += cached
                else:
                    # OpenAI Responses schema: input_tokens already includes cached_input_tokens.
                    cached = max(0, int(u.get("cached_input_tokens") or 0))
                    if inp > 0:
                        total_input_tokens += inp
                        total_cached_tokens += min(inp, cached)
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
                            bname_l = bname.lower()
                            if bname_l in ("write_file", "edit_file", "write", "edit", "notebookedit", "submit_final_output", "structuredoutput") or bname_l.endswith(("gpu_run", "stage_mid", "3lc_run")):
                                orient_done = True
                            elif bname_l in ("bash", "run_command", "shell") and _RUN_CMD_RE.search(str(inp.get("command") or "")):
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

    # Scan run/native/director-*/{EXIT.json,RESULT.json} for Director-turn native failures
    director_native_failures: list[dict[str, Any]] = []
    native_root_dir = run_dir / "native"
    if native_root_dir.is_dir():
        def _dir_turn_key(p: Path) -> tuple[int, str]:
            m = re.fullmatch(r"director-(\d+)", p.name)
            return (int(m.group(1)) if m else 0, p.name)
        for ddir in sorted((p for p in native_root_dir.iterdir() if p.is_dir() and p.name.startswith("director-")), key=_dir_turn_key):
            # Prefer latest round-*/EXIT.json when a turn retried and recovered cleanly
            round_dirs = sorted(
                (p for p in ddir.iterdir() if p.is_dir() and re.fullmatch(r"round-(\d+)", p.name)),
                key=lambda p: int(p.name.split("-")[1]),
            )
            eff_dir = round_dirs[-1] if round_dirs and ((round_dirs[-1] / "EXIT.json").is_file() or (round_dirs[-1] / "RESULT.json").is_file()) else ddir
            edoc = _safe_load_json(eff_dir / "EXIT.json") or _safe_load_json(eff_dir / "RESULT.json") or _safe_load_json(ddir / "EXIT.json") or _safe_load_json(ddir / "RESULT.json") or {}
            if not isinstance(edoc, dict):
                continue
            ec = edoc.get("exit_code")
            fail_tag = edoc.get("failure")
            if (isinstance(ec, int) and ec != 0) or fail_tag:
                nerr = edoc.get("native_error")
                if isinstance(nerr, dict):
                    nerr_msg = str(nerr.get("message") or json.dumps(nerr, ensure_ascii=False))[:240]
                else:
                    nerr_msg = str(nerr or "")[:240]
                derr_p = ddir / "stderr.log"
                derr_tail = ""
                if derr_p.is_file() and derr_p.stat().st_size > 0:
                    derr_lines = [ln.strip() for ln in derr_p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
                    if derr_lines:
                        derr_tail = derr_lines[-1][-220:]
                director_native_failures.append({
                    "turn": ddir.name,
                    "exit_code": ec,
                    "failure": str(fail_tag or ""),
                    "native_error": nerr_msg,
                    "stderr_tail": derr_tail,
                })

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
    session_rotated_count = 0
    first_event_epoch: float | None = None
    last_event_epoch: float | None = None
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
            if isinstance(ep, (int, float)):
                fep = float(ep)
                if first_event_epoch is None or fep < first_event_epoch:
                    first_event_epoch = fep
                if last_event_epoch is None or fep > last_event_epoch:
                    last_event_epoch = fep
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
            elif et == "director.session_rotated":
                session_rotated_count += 1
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
    tasks_map = state.get("tasks") if isinstance(state.get("tasks"), dict) else {}
    seen_shas: dict[str, str] = {}
    noop_count = 0
    valid_candidate_count = 0
    executor_valid_candidate_count = 0
    for rec in cands:
        if not isinstance(rec, dict):
            continue
        ret_c = rec.get("return") if isinstance(rec.get("return"), dict) else {}
        dv = ret_c.get("delivery_validation")
        is_valid_cand = (dv.get("valid") is True) if isinstance(dv, dict) else (ret_c.get("status") == "completed")
        if is_valid_cand:
            valid_candidate_count += 1
            rtid = str(rec.get("task_id") or "")
            if (
                rec.get("source") != "startpoint"
                and rtid
                and rtid not in ("t0-baseline", "startpoint")
                and rtid in tasks_map
            ):
                executor_valid_candidate_count += 1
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

    # Workspaces: check all local + remote workspace roots (deduplicated by resolved path!)
    ws_roots = [
        p for p in (
            run_root / "gpu-runtime" / "workspaces",
            run_root / "workspaces",
            run_dir / "gpu-workspaces",
            run_dir / "workspaces",
        )
        if p.is_dir()
    ]
    seen_ws: set[Path] = set()
    workspaces: list[Path] = []
    for wr in ws_roots:
        for p in sorted(wr.iterdir()):
            if p.is_dir():
                rp = p.resolve()
                if rp not in seen_ws:
                    seen_ws.add(rp)
                    workspaces.append(p)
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

    # GPU job duration telemetry + Base64 smuggling / scheduler failure / silent remote death detection
    gpu_job_durations: list[float] = []
    gpu_base64_smuggle_count = 0
    gpu_receipt_total = 0
    gpu_sched_failures: list[dict[str, Any]] = []
    last_gpu_ok_epoch: float | None = None
    last_gpu_err_epoch: float | None = None
    receipt_workspaces = list(workspaces)
    dir_ws = run_dir / "director" / "workspace"
    if dir_ws.is_dir() and dir_ws.resolve() not in seen_ws:
        receipt_workspaces.append(dir_ws)
    b64_re = re.compile(r"(?:\bbase64\b|\bzlib\b|H4sIA)", re.I)
    for ws in receipt_workspaces:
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
                ev_ep = float(en_ep) if isinstance(en_ep, (int, float)) else (float(st_ep) if isinstance(st_ep, (int, float)) else None)
                if isinstance(st_ep, (int, float)) and isinstance(en_ep, (int, float)) and en_ep >= st_ep:
                    gpu_job_durations.append(float(en_ep - st_ep))
                gst = str(gd.get("status") or "").lower()
                if gst in ("completed", "ok", "succeeded") and ev_ep is not None:
                    if last_gpu_ok_epoch is None or ev_ep > last_gpu_ok_epoch:
                        last_gpu_ok_epoch = ev_ep
                elif gst in ("failed", "error"):
                    res_obj = gd.get("result") if isinstance(gd.get("result"), dict) else {}
                    det_obj = res_obj.get("detail") if isinstance(res_obj.get("detail"), dict) else {}
                    lqs = det_obj.get("last_queue_state") if isinstance(det_obj.get("last_queue_state"), dict) else {}
                    top_err = str(gd.get("error_type") or gd.get("error") or gd.get("reason") or "")
                    err_blob = f"{top_err} {json.dumps(res_obj, ensure_ascii=False)[:320]}".strip()
                    q_status = str(
                        top_err
                        or lqs.get("status")
                        or det_obj.get("status")
                        or res_obj.get("error_type")
                        or res_obj.get("error")
                        or ""
                    )
                    if _GPU_SCHED_ERR_RE.search(err_blob) or _GPU_SCHED_ERR_RE.search(q_status):
                        if ev_ep is not None and (last_gpu_err_epoch is None or ev_ep > last_gpu_err_epoch):
                            last_gpu_err_epoch = ev_ep
                        gpu_sched_failures.append({
                            "workspace": ws.name,
                            "receipt": gf.name,
                            "status": gst,
                            "epoch": ev_ep,
                            "reason": q_status or err_blob[:120],
                        })
    gpu_job_count = len(gpu_job_durations)
    if gpu_job_durations:
        sd = sorted(gpu_job_durations)
        mg = len(sd) // 2
        gpu_job_median_seconds = round(float(sd[mg]) if len(sd) % 2 else (sd[mg - 1] + sd[mg]) / 2.0, 1)
    else:
        gpu_job_median_seconds = None

    # Scan gpu-evidence/ for silent instant remote-GPU death (e.g. missing python / systemd-run exit 1) & FileExistsError
    gpu_remote_silent_deaths: list[dict[str, Any]] = []
    ev_gpu_root = run_root / "gpu-evidence"
    if ev_gpu_root.is_dir():
        for jdir in sorted(ev_gpu_root.iterdir()):
            if not jdir.is_dir():
                continue
            rlog = jdir / "remote-gpu.jsonl"
            if rlog.is_file():
                start_ep: float | None = None
                start_failed = False
                silent_dead = False
                err_msg = ""
                last_ok_in_job: float | None = None
                try:
                    for raw_ln in rlog.read_text(encoding="utf-8", errors="replace").splitlines():
                        if not raw_ln.strip():
                            continue
                        obj = json.loads(raw_ln)
                        req_op = (obj.get("request") or {}).get("op") if isinstance(obj.get("request"), dict) else None
                        res_o = obj.get("result") if isinstance(obj.get("result"), dict) else {}
                        ep_v = obj.get("epoch")
                        if req_op == "start":
                            if isinstance(ep_v, (int, float)):
                                start_ep = float(ep_v)
                            if res_o.get("ok") is False:
                                start_failed = True
                                err_msg = str(res_o.get("error") or res_o.get("stderr") or "start_failed")[:160]
                        elif req_op in ("status", "logs") and start_ep is not None and isinstance(ep_v, (int, float)):
                            dt_s = float(ep_v) - start_ep
                            if str(res_o.get("ActiveState") or "") == "active" or (dt_s > 10.0 and str(res_o.get("stdout") or "").strip()):
                                last_ok_in_job = float(ep_v)
                            if (
                                dt_s <= 5.0
                                and str(res_o.get("ActiveState") or "") == "inactive"
                                and str(res_o.get("SubState") or "") == "dead"
                                and req_op == "logs"
                                and not str(res_o.get("stdout") or "").strip()
                                and not str(res_o.get("stderr") or "").strip()
                            ):
                                silent_dead = True
                                err_msg = f"instant_dead_empty_logs({dt_s:.2f}s)"
                except Exception:
                    pass
                if last_ok_in_job is not None and (last_gpu_ok_epoch is None or last_ok_in_job > last_gpu_ok_epoch):
                    last_gpu_ok_epoch = last_ok_in_job
                if start_failed or silent_dead:
                    if start_ep is not None and (last_gpu_err_epoch is None or start_ep > last_gpu_err_epoch):
                        last_gpu_err_epoch = start_ep
                    gpu_remote_silent_deaths.append({"job_id": jdir.name, "epoch": start_ep, "reason": err_msg})
            for rf_name in ("RESULT.json", "POOL_RESULT.json"):
                rfp = jdir / rf_name
                if rfp.is_file():
                    txt = rfp.read_text(encoding="utf-8", errors="replace")
                    if "FileExistsError" in txt or "Traceback (most recent call last)" in txt:
                        rdoc = _safe_load_json(rfp) if txt.lstrip().startswith("{") else None
                        detail_src = ""
                        if isinstance(rdoc, dict):
                            detail_src = str(rdoc.get("stderr_tail") or rdoc.get("error") or rdoc.get("stderr") or "")
                        if not detail_src:
                            detail_src = txt
                        is_host_tb = (
                            "FileExistsError" in detail_src
                            or "mount', '--bind'" in detail_src
                            or "mount', '--rbind'" in detail_src
                            or any(tok in detail_src for tok in ("namespace.py", "ds41_namespace.py", "gpu52_job.py", "gpu_sched.py", "NotADirectoryError"))
                        )
                        if not is_host_tb:
                            continue
                        mep = rfp.stat().st_mtime
                        if last_gpu_err_epoch is None or mep > last_gpu_err_epoch:
                            last_gpu_err_epoch = mep
                        err_lines = [ln.strip() for ln in detail_src.splitlines() if ln.strip()]
                        detail_line = err_lines[-1][-260:] if err_lines else ""
                        if "mount', '--bind'" in detail_src or "mount', '--rbind'" in detail_src:
                            reason_tag = "mount_bind_failed"
                        elif "FileExistsError" in detail_src:
                            reason_tag = "FileExistsError"
                        else:
                            reason_tag = "host_traceback"
                        gpu_sched_failures.append({
                            "workspace": jdir.name,
                            "receipt": rf_name,
                            "status": "error",
                            "epoch": mep,
                            "reason": reason_tag,
                            "detail": detail_line,
                        })
    gpu_errors_recovered = bool(
        (gpu_sched_failures or gpu_remote_silent_deaths)
        and last_gpu_ok_epoch is not None
        and (last_gpu_err_epoch is None or last_gpu_ok_epoch > last_gpu_err_epoch)
    )

    # Deep GPU pool integrity telemetry (GPU_BUDGET.json, SERVICE_ENV.json, PREFLIGHT.json)
    gpu_budget_ledger = _safe_load_json(run_dir / "control" / "GPU_BUDGET.json") or {}
    gb_jobs = list((gpu_budget_ledger.get("jobs") or {}).values()) if isinstance(gpu_budget_ledger.get("jobs"), dict) else []
    gpu_pool_jobs_total = len(gb_jobs)
    gpu_pool_jobs_ok = sum(1 for j in gb_jobs if isinstance(j, dict) and j.get("status") == "completed" and (j.get("exit_code") in (0, None)))
    gpu_pool_jobs_stopped = sum(1 for j in gb_jobs if isinstance(j, dict) and j.get("status") == "stopped")
    gpu_pool_jobs_failed = sum(
        1 for j in gb_jobs
        if isinstance(j, dict) and (j.get("status") in ("failed", "error") or (j.get("status") == "completed" and j.get("exit_code") not in (0, None)))
    )
    gpu_pool_jobs_evaluated = gpu_pool_jobs_ok + gpu_pool_jobs_failed
    gpu_pool_success_rate = round(gpu_pool_jobs_ok / gpu_pool_jobs_evaluated, 4) if gpu_pool_jobs_evaluated else None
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

    # F-16 probe: delivery contract mismatch (UnicodeDecodeError / zip-vs-csv / repeated invalid deliveries & REJECTION.json)
    delivery_contract_errors: list[dict[str, Any]] = []
    delivery_invalid_count = 0
    if evals_dir.is_dir():
        for ed in sorted(evals_dir.iterdir()):
            if not ed.is_dir():
                continue
            drec = _safe_load_json(ed / "delivery" / "RECEIPT.json")
            drej = _safe_load_json(ed / "delivery" / "REJECTION.json")
            if (isinstance(drec, dict) and drec.get("valid") is False) or (
                isinstance(drej, dict) and drej.get("valid") is not True
            ):
                delivery_invalid_count += 1
            slog = ed / "delivery" / "scorer.log"
            if slog.is_file():
                txt = slog.read_text(encoding="utf-8", errors="replace")
                m_dc = _DELIVERY_MISMATCH_RE.search(txt)
                if m_dc:
                    delivery_contract_errors.append({
                        "eval": ed.name,
                        "match": m_dc.group(0),
                        "snippet": txt[max(0, m_dc.start() - 40):m_dc.end() + 120].replace("\n", " "),
                    })

    # F-17 probe: mechanical merge/splice/certify task slot tax
    merge_tasks = [
        tid for tid, _ in task_pairs
        if tid and _MERGE_TASK_RE.search(str(tid))
    ]
    total_tasks_count = len(task_pairs)
    merge_task_share = round(len(merge_tasks) / total_tasks_count, 4) if total_tasks_count else 0.0

    # F-18 probe: Director context bloat (ORIENTATION.md > 3KB, duplicate brief files, session rotations)
    orientation_bytes = 0
    for op in (run_dir / "live" / "ORIENTATION.md", run_dir / "ORIENTATION.md"):
        if op.is_file():
            orientation_bytes = max(orientation_bytes, op.stat().st_size)
    duplicate_briefs: list[str] = []
    seen_brief_names: dict[str, str] = {}
    for bdir in (run_dir / "inputs" / "m_path", run_dir / "inputs" / "readonly_paths", run_dir / "inputs"):
        if not bdir.is_dir():
            continue
        for bf in sorted(bdir.glob("*.md")):
            bn = bf.name.lower()
            if bn in seen_brief_names and seen_brief_names[bn] != str(bf.resolve()):
                duplicate_briefs.append(bf.name)
            else:
                seen_brief_names[bn] = str(bf.resolve())

    # F-19 probe + CV/LB summary from MID_LEDGER.json, MID_QUOTA.json & STATE.json
    mid_ledger = _safe_load_json(run_dir / "control" / "MID_LEDGER.json") or {}
    mid_quota_file = _safe_load_json(run_dir / "control" / "MID_QUOTA.json") or {}
    state_mid_quota = state.get("mid_quota") if isinstance(state.get("mid_quota"), dict) else {}
    mid_quota = (
        mid_ledger.get("quota")
        if isinstance(mid_ledger.get("quota"), dict) and mid_ledger.get("quota")
        else (
            mid_quota_file
            if isinstance(mid_quota_file, dict) and mid_quota_file
            else state_mid_quota
        )
    )
    mid_items = mid_ledger.get("items") if isinstance(mid_ledger.get("items"), dict) else {}
    mid_enabled = bool((cfg.get("mid_submissions") or {}).get("enabled"))
    mid_is_kernels_only = bool(
        mid_quota.get("is_kernels_only")
        or mid_ledger.get("is_kernels_only")
        or (cfg.get("mid_submissions") or {}).get("is_kernels_only")
    )
    mid_quota_status = str(mid_quota.get("status") or ("disabled" if not mid_enabled else "unknown"))
    mid_quota_reason = str(mid_quota.get("reason") or "")
    now_ep = time.time()
    mid_scored_count = 0
    mid_pending_count = 0
    mid_failed_count = 0
    mid_stalled_items: list[dict[str, Any]] = []
    mid_slow_infer_items: list[dict[str, Any]] = []
    mid_failed_items: list[dict[str, Any]] = []
    mode = str(
        (cfg.get("selection") or {}).get("mode")
        or (cfg.get("evaluation") or {}).get("mode")
        or (cfg.get("task") or {}).get("metrics", {}).get("direction")
        or "max"
    )
    metric = str(
        (cfg.get("evaluation") or {}).get("metric")
        or (cfg.get("selection") or {}).get("metric")
        or "dev_score"
    )
    sign = 1.0 if mode == "max" else -1.0
    t0_public_score = (cfg.get("mid_submissions") or {}).get("t0_public_score")
    mid_scores_vals: list[float] = []
    scored_mid_candidates: set[str] = set()
    for k_item, item in mid_items.items():
        if not isinstance(item, dict):
            continue
        ph = str(item.get("phase") or "")
        if ph == "scored" and item.get("public_score") is not None:
            mid_scored_count += 1
            sc = float(item["public_score"])
            for mk in (item.get("candidate_record_id"), item.get("candidate"), k_item):
                if isinstance(mk, str) and mk.strip():
                    scored_mid_candidates.add(mk.strip())
                    scored_mid_candidates.add(mk.strip().replace("-", ":"))
            if item.get("task_id") == "t0-baseline":
                t0_public_score = sc
            else:
                mid_scores_vals.append(sc)
        elif ph in (
            "score_wait", "submitted", "queued", "pending", "dedup_wait",
            "dataset_push", "dataset_wait", "kernel_push", "kernel_wait", "submit_pending",
        ):
            mid_pending_count += 1
            entered = (
                item.get("phase_entered_epoch")
                or (item.get("phase_timestamps") or {}).get(ph)
                or item.get("created_epoch")
            )
            if isinstance(entered, (int, float)):
                age_s = max(0.0, now_ep - float(entered))
                wait_m = round(age_s / 60.0, 1)
                item_ko = bool(item.get("is_kernels_only") or mid_is_kernels_only)
                rec = {"key": k_item, "phase": ph, "wait_min": wait_m, "ref": item.get("submission_ref")}
                if ph in ("queued", "pending", "dedup_wait"):
                    # Waiting >45m before submission indicates genuine queue blockage.
                    if age_s > 2700.0:
                        mid_stalled_items.append(rec)
                elif ph in ("dataset_push", "dataset_wait", "kernel_push", "submit_pending"):
                    # Upload/indexing/submit steps should not hang >45m.
                    if age_s > 2700.0:
                        mid_stalled_items.append(rec)
                elif item_ko:
                    # Type C Kernels-Only kernel_wait/score_wait takes 1-6h; only >6h is a true stall.
                    if age_s > 21600.0:
                        mid_stalled_items.append(rec)
                    elif age_s > 2700.0:
                        mid_slow_infer_items.append(rec)
                else:
                    # Heavy non-Type C evaluators (e.g. Quantum ~38m, 3LC ~44m) finish under 55m.
                    if age_s > 3300.0:
                        mid_stalled_items.append(rec)
        elif ph in ("failed", "rejected", "error") or (isinstance(item.get("delivery_check"), dict) and item["delivery_check"].get("valid") is False):
            mid_failed_count += 1
            mid_failed_items.append({"key": k_item, "phase": ph, "reason": str(item.get("error") or item.get("submission_status") or "")[:160]})
    best_mid_public_score = max(mid_scores_vals, key=lambda x: sign * x) if mid_scores_vals else None

    # Best local dev score across verified candidates (plus t0 dev baseline & artifact path for stranded-winner checks)
    best_dev_score: float | None = None
    best_dev_candidate: str | None = None
    best_dev_artifact_path: str | None = None
    t0_dev_score: float | None = None
    non_t0_dev_scores: list[float] = []
    for rec in cands:
        if not isinstance(rec, dict):
            continue
        ret_c = rec.get("return") if isinstance(rec.get("return"), dict) else {}
        dv = ret_c.get("delivery_validation")
        if isinstance(dv, dict) and dv.get("valid") is False:
            continue
        val = None
        he = ret_c.get("host_evaluation")
        if isinstance(he, str) and Path(he).is_file():
            rdoc = _safe_load_json(Path(he))
            if isinstance(rdoc, dict) and rdoc.get("valid") is not False and isinstance(rdoc.get("value"), (int, float)):
                val = float(rdoc["value"])
        if val is None and isinstance(ret_c.get("evaluation"), dict) and isinstance(ret_c["evaluation"].get("value"), (int, float)):
            val = float(ret_c["evaluation"]["value"])
        cid_str = str(rec.get("id") or rec.get("task_id") or "")
        if val is not None:
            if cid_str == "t0-baseline" or rec.get("task_id") == "t0-baseline":
                t0_dev_score = val
            else:
                non_t0_dev_scores.append(val)
            if best_dev_score is None or (sign * val > sign * best_dev_score):
                best_dev_score = val
                best_dev_candidate = cid_str
                cand_obj = ret_c.get("candidate") if isinstance(ret_c.get("candidate"), dict) else {}
                best_dev_artifact_path = str(
                    cand_obj.get("delivery_path")
                    or (dv.get("candidate") if isinstance(dv, dict) else None)
                    or cand_obj.get("path")
                    or ""
                ) or None
    if t0_dev_score is None:
        thresh_ref = ((cfg.get("task") or {}).get("metrics") or {}).get("threshold_reference")
        if isinstance(thresh_ref, (int, float)):
            t0_dev_score = float(thresh_ref)
    if best_dev_candidate and not best_dev_artifact_path:
        c_slug = best_dev_candidate.replace(":", "-")
        cand_dir = run_dir / "candidates" / c_slug
        if cand_dir.is_dir():
            for fname in ("submission.zip", "submission.csv", "delivery-submission.zip", "delivery-submission.csv"):
                if (cand_dir / fname).is_file():
                    best_dev_artifact_path = str(cand_dir / fname)
                    break

    start_ep_run = cfg.get("started_epoch") or first_event_epoch
    end_ep_run = (
        cost.get("closed_epoch")
        or (last_event_epoch if state.get("status") not in ("running", "active", None) else now_ep)
    )
    elapsed_minutes = (
        round(max(0.0, float(end_ep_run) - float(start_ep_run)) / 60.0, 1)
        if isinstance(start_ep_run, (int, float)) and isinstance(end_ep_run, (int, float))
        else None
    )
    gpu_zero_used_elapsed_min = (
        elapsed_minutes
        if (float(gpu_budget) > 0 and gpu_used <= 0.0 and elapsed_minutes is not None and elapsed_minutes >= 25.0)
        else None
    )
    competition = str(
        mid_ledger.get("competition")
        or cfg.get("competition")
        or (cfg.get("mid_submissions") or {}).get("competition")
        or run_root.name
    )
    cost_closed_epoch_set = cost.get("closed_epoch") is not None

    return {
        "run_name": run_root.name,
        "run_root": str(run_root),
        "competition": competition,
        "mode": mode,
        "metric": metric,
        "status": state.get("status"),
        "phase": state.get("phase"),
        "elapsed_minutes": elapsed_minutes,
        "cost_closed_epoch_set": cost_closed_epoch_set,
        "model_requests": int(cost.get("model_requests") or 0),
        "stderr_bytes": stderr_bytes,
        "stderr_tail": stderr_tail,
        "director_native_failures": director_native_failures,
        "gpu_budget_seconds": float(gpu_budget),
        "gpu_used_seconds": round(gpu_used, 1),
        "gpu_reserved_seconds": round(gpu_reserved, 1),
        "gpu_zero_used_elapsed_min": gpu_zero_used_elapsed_min,
        "gpu_job_count": gpu_job_count,
        "gpu_job_median_seconds": gpu_job_median_seconds,
        "gpu_pool_jobs_total": gpu_pool_jobs_total,
        "gpu_pool_jobs_ok": gpu_pool_jobs_ok,
        "gpu_pool_jobs_stopped": gpu_pool_jobs_stopped,
        "gpu_pool_jobs_failed": gpu_pool_jobs_failed,
        "gpu_pool_jobs_evaluated": gpu_pool_jobs_evaluated,
        "gpu_pool_success_rate": gpu_pool_success_rate,
        "gpu_hung_jobs": gpu_hung_jobs,
        "gpu_workspace_mismatch": gpu_workspace_mismatch,
        "gpu_preflight_untested": gpu_preflight_untested,
        "gpu_base64_smuggle_count": gpu_base64_smuggle_count,
        "gpu_receipt_total": gpu_receipt_total,
        "gpu_sched_failures": gpu_sched_failures,
        "gpu_remote_silent_deaths": gpu_remote_silent_deaths,
        "gpu_errors_recovered": gpu_errors_recovered,
        "last_gpu_ok_epoch": last_gpu_ok_epoch,
        "last_gpu_err_epoch": last_gpu_err_epoch,
        "refuted_unscored_candidates": refuted_unscored_candidates,
        "interrupted_selection_dropped": interrupted_selection_dropped,
        "valid_delivery_candidates": valid_delivery_candidates,
        "delivery_contract_errors": delivery_contract_errors,
        "delivery_invalid_count": delivery_invalid_count,
        "merge_tasks": merge_tasks,
        "merge_task_share": merge_task_share,
        "session_rotated_count": session_rotated_count,
        "orientation_bytes": orientation_bytes,
        "duplicate_briefs": duplicate_briefs,
        "mid_enabled": mid_enabled,
        "mid_is_kernels_only": mid_is_kernels_only,
        "mid_quota_status": mid_quota_status,
        "mid_quota_reason": mid_quota_reason,
        "mid_scored_count": mid_scored_count,
        "mid_pending_count": mid_pending_count,
        "mid_failed_count": mid_failed_count,
        "mid_stalled_items": mid_stalled_items,
        "mid_slow_infer_items": mid_slow_infer_items,
        "mid_failed_items": mid_failed_items,
        "t0_public_score": float(t0_public_score) if isinstance(t0_public_score, (int, float)) else None,
        "t0_dev_score": t0_dev_score,
        "best_mid_public_score": best_mid_public_score,
        "scored_mid_candidates": sorted(scored_mid_candidates),
        "best_dev_score": best_dev_score,
        "best_dev_candidate": best_dev_candidate,
        "best_dev_artifact_path": best_dev_artifact_path,
        "non_t0_dev_score_count": len(non_t0_dev_scores),
        "non_t0_dev_score_min": min(non_t0_dev_scores) if non_t0_dev_scores else None,
        "non_t0_dev_score_max": max(non_t0_dev_scores) if non_t0_dev_scores else None,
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
        "executor_valid_candidate_count": executor_valid_candidate_count,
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


def inspect_sched_files(sched_files: list[Path] | None) -> list[dict[str, Any]]:
    """Detect leaked/stale active GPU reservations in shared-gpu*-sched.json files."""
    issues: list[dict[str, Any]] = []
    if not sched_files:
        return issues
    now_ep = time.time()
    for sf in sched_files:
        p = Path(sf)
        d = _safe_load_json(p)
        if not isinstance(d, dict):
            continue
        res_map = d.get("reservations") if isinstance(d.get("reservations"), dict) else {}
        for jid, rec in res_map.items():
            if not isinstance(rec, dict) or not rec.get("active"):
                continue
            dl = rec.get("deadline_epoch")
            pid = rec.get("owner_pid")
            pid_dead = False
            if isinstance(pid, int) and pid > 1 and str(rec.get("host") or "") in ("", "gpu16", "local"):
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    pid_dead = True
                except PermissionError:
                    pid_dead = False
            overdue_s = round(now_ep - float(dl), 1) if isinstance(dl, (int, float)) else 0.0
            if pid_dead or overdue_s > 120.0:
                issues.append({
                    "sched_file": str(p),
                    "job_id": jid,
                    "host": rec.get("host"),
                    "index": rec.get("index"),
                    "cid": rec.get("cid"),
                    "owner_pid": pid,
                    "pid_dead": pid_dead,
                    "overdue_seconds": max(0.0, overdue_s),
                })
    return issues


def synthesize_findings(
    run_summaries: list[dict[str, Any]],
    *,
    sched_issues: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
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
                "integrations/kaggle-auto/director_native.py",
                "tests/",
            ],
            "recommended_fix": (
                "Inspect director_native_failures & task failure reasons; classify transient provider/proxy errors as provider_transport for backoff retry and preserve best verified selection on abnormal exit."
            ),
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
                "integrations/kaggle-auto/director.py",
                "tests/test_comp_hardening.py",
            ],
            "recommended_fix": "For non-kernels CSV competitions, unwrap single-CSV delivery directories instead of zipping into delivery.zip before text delivery validation.",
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
                "integrations/kaggle-auto/director.py",
            ],
            "recommended_fix": "Fold routine merges into active generator tasks or enforce a minimum remaining-gap gain threshold before dispatching dedicated merge slots.",
        })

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
                "integrations/kaggle-auto/director.py",
                "integrations/kaggle-auto/competition_director_role.md",
            ],
            "recommended_fix": "Deduplicate inlined prior-findings briefs by filename/sha256, cap ORIENTATION.md to <=2 KB, and resolve relative startpoint paths against run root.",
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
        lines.append(f"- **Evidence snippet**: `{json.dumps(f['evidence'][:3], ensure_ascii=False)[:760]}`")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Step 2: Isolated Proposal Worktree Builder (L1 Agent / L2 Host Ops)
# ---------------------------------------------------------------------------
def prepare_worktree(
    repo_root: Path,
    base_ref: str,
    proposal_id: str,
    worktree_dir: Path,
    diagnosis_path: Path,
    skills_reference: Path | None = None,
    *,
    scope: str = "agent_l1",
) -> dict[str, Any]:
    if scope not in tcb_gate.VALID_SCOPES:
        raise ValueError(f"Unknown scope {scope!r}; expected one of {sorted(tcb_gate.VALID_SCOPES)}")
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
    if ref_sub.exists() and (worktree_dir / ".gitmodules").exists():
        subprocess.run(
            ["git", "-C", str(worktree_dir), "submodule", "update", "--init", "--reference", str(ref_sub), "rsi-skills"],
            check=True,
        )

    base_commit = subprocess.check_output(
        ["git", "-C", str(worktree_dir), "rev-parse", "HEAD"], text=True
    ).strip()

    diag = _safe_load_json(diagnosis_path) or {}
    brief_path = worktree_dir / "USYS_PROPOSAL_BRIEF.md"
    scope_desc = (
        "L1 Agent Sandbox (`director*.py`, `plugins/*` excl. `mid_publisher.py`, `tool_plugins/*`, `harnesses/*`, "
        "`host_tools/*` excl. `policy.py`, `u_sys.py`, `competition_*_role.md`, `skills/`, `memory/`, "
        "`scripts/launch_competition_rsi.py`, `tests/`)"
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
    }


# Steps 3 & 4 (`verify_worktree`, `promote_worktree`) live in immutable `tcb_gate.py`
# and are re-exported at the top of this module for backward compatibility.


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

    loaded_text = frozen_p.read_text(encoding="utf-8", errors="replace") if frozen_p.is_file() else ""
    clause_list: list[str] = []
    if isinstance(record.get("new_clause"), str) and record["new_clause"].strip():
        clause_list.append(record["new_clause"].strip())
    for c in (record.get("added_clauses") or []):
        if isinstance(c, str) and c.strip():
            clause_list.append(c.strip())
    clauses_matched = sum(1 for c in clause_list if c in loaded_text or c[:32] in loaded_text)
    new_clause_present = bool(
        (clause_list and clauses_matched == len(clause_list))
        or (matched_version == "candidate" and bool(cand_sha))
    )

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

    # Layer 4 (Generalized u2 + prior-art / deep_research ROI): works beyond u1 MID timing!
    run_summary_for_u2 = inspect_single_run(run_root if (run_root / "run").is_dir() else run_dir.parent)
    prior_findings_files = sorted(
        p.name for p in (run_dir / "inputs" / "m_path").glob("PRIOR_FINDINGS*.md")
    ) if (run_dir / "inputs" / "m_path").is_dir() else []
    if (run_dir / "inputs").is_dir():
        for p in sorted((run_dir / "inputs").glob("PRIOR_FINDINGS*.md")):
            if p.name not in prior_findings_files:
                prior_findings_files.append(p.name)
    prior_cited_decisions = 0
    for ev in events:
        if ev.get("type") == "decision":
            dec = ev.get("decision") or {}
            hay = (" ".join(str(x) for x in (dec.get("evidence_refs") or [])) + " " + str(dec.get("reason") or "")).lower()
            if any(tok in hay for tok in ("prior_findings", "prior-art", "prior_art", "deep_research", "paper_search")):
                prior_cited_decisions += 1
    cand_dev_vals: list[float] = []
    for rec in (state.get("candidates") or []):
        if not isinstance(rec, dict):
            continue
        ret_c = rec.get("return") if isinstance(rec.get("return"), dict) else {}
        he = ret_c.get("host_evaluation")
        v = None
        if isinstance(he, str) and Path(he).is_file():
            rd = _safe_load_json(Path(he))
            if isinstance(rd, dict) and rd.get("valid") is not False and isinstance(rd.get("value"), (int, float)):
                v = float(rd["value"])
        if v is None and isinstance(ret_c.get("evaluation"), dict) and isinstance(ret_c["evaluation"].get("value"), (int, float)):
            v = float(ret_c["evaluation"]["value"])
        if v is not None:
            cand_dev_vals.append(v)
    improving_cands = 0
    if cand_dev_vals:
        best_so_far = cand_dev_vals[0]
        for v in cand_dev_vals[1:]:
            if sign * v > sign * best_so_far:
                improving_cands += 1
                best_so_far = v
    total_res_calls = int(run_summary_for_u2.get("total_paper_search_count") or 0) + int(run_summary_for_u2.get("total_deep_research_count") or 0)
    rollback_hits: list[str] = []
    if (run_summary_for_u2.get("frontier_request_share") or 0.0) >= 0.85 and not run_summary_for_u2.get("tiers_collapsed"):
        rollback_hits.append(f"frontier_request_share={run_summary_for_u2['frontier_request_share']:.1%}>=85%")
    if run_summary_for_u2.get("total_dispatches", 0) >= 4 and run_summary_for_u2.get("valid_candidate_rate", 1.0) < 0.35:
        rollback_hits.append(f"valid_candidate_rate={run_summary_for_u2['valid_candidate_rate']:.1%}<35%")
    if run_summary_for_u2.get("output_length_rate", 0.0) >= 0.20:
        rollback_hits.append(f"output_length_rate={run_summary_for_u2['output_length_rate']:.1%}>=20%")

    u2_clause_metrics = {
        "frontier_request_share": run_summary_for_u2.get("frontier_request_share"),
        "tiers_collapsed": run_summary_for_u2.get("tiers_collapsed"),
        "gpu_job_median_seconds": run_summary_for_u2.get("gpu_job_median_seconds"),
        "valid_candidate_rate": run_summary_for_u2.get("valid_candidate_rate"),
        "noop_rate": run_summary_for_u2.get("noop_rate"),
        "merge_task_share": run_summary_for_u2.get("merge_task_share"),
        "refuted_unscored_count": len(run_summary_for_u2.get("refuted_unscored_candidates") or []),
        "rollback_triggers_hit": rollback_hits,
    }
    research_roi = {
        "prior_findings_files": prior_findings_files,
        "prior_findings_cited_decisions": prior_cited_decisions,
        "total_paper_search_count": run_summary_for_u2.get("total_paper_search_count", 0),
        "repeated_paper_search_count": run_summary_for_u2.get("repeated_paper_search_count", 0),
        "total_deep_research_count": run_summary_for_u2.get("total_deep_research_count", 0),
        "repeated_deep_research_count": run_summary_for_u2.get("repeated_deep_research_count", 0),
        "candidates_improving_dev": improving_cands,
        "research_calls_per_improving_candidate": round(total_res_calls / improving_cands, 2) if improving_cands else None,
    }

    return {
        "schema_version": 2,
        "audit_scope": "mechanism_verification_only",
        "update_id": record.get("update_id"),
        "update_target": record.get("update_target"),
        "run_dir": str(run_dir),
        "rule_adopted": rule_adopted,
        "decision_changed": decision_changed,
        "score_benefited": score_benefited,
        "u2_clause_metrics": u2_clause_metrics,
        "research_roi": research_roi,
    }


# ---------------------------------------------------------------------------
# Step 6: CV <-> Real Kaggle LB Calibration, Account Sync TODO, Watchdog & Wave-Pack
# ---------------------------------------------------------------------------
def _candidate_dev_map(run_dir: Path, state: dict[str, Any]) -> dict[str, float]:
    """Map candidate_record_id / candidate_name / task_id -> verified local dev score."""
    out: dict[str, float] = {}
    for rec in (state.get("candidates") or []):
        if not isinstance(rec, dict):
            continue
        ret_c = rec.get("return") if isinstance(rec.get("return"), dict) else {}
        val = None
        he = ret_c.get("host_evaluation")
        if isinstance(he, str) and Path(he).is_file():
            rd = _safe_load_json(Path(he))
            if isinstance(rd, dict) and rd.get("valid") is not False and isinstance(rd.get("value"), (int, float)):
                val = float(rd["value"])
        if val is None and isinstance(ret_c.get("evaluation"), dict) and isinstance(ret_c["evaluation"].get("value"), (int, float)):
            val = float(ret_c["evaluation"]["value"])
        if val is None:
            continue
        cid = str(rec.get("id") or "")
        tid = str(rec.get("task_id") or "")
        if cid:
            out[cid] = val
            out[cid.replace(":", "-")] = val
        if tid and tid not in out:
            out[tid] = val
    # Also scan run/evaluations/*/RECEIPT.json directly
    ev_dir = run_dir / "evaluations"
    if ev_dir.is_dir():
        for rec_p in sorted(ev_dir.glob("*/RECEIPT.json")):
            rd = _safe_load_json(rec_p)
            if isinstance(rd, dict) and rd.get("valid") is not False and isinstance(rd.get("value"), (int, float)):
                out.setdefault(rec_p.parent.name, float(rd["value"]))
    return out


def extract_cv_lb_calibration(run_roots: list[Path]) -> dict[str, Any]:
    """Build cross-run CV <-> Real Kaggle MID LB calibration pairs & detect direction reversals.

    Only complete (local_dev, real_lb) observations update the paired comparison state
    (preventing phantom reversals when an intermediate MID record lacks a local dev score).
    LB-only scored records are tracked separately in `lb_only_records`.
    """
    pairs: list[dict[str, Any]] = []
    lb_only_records: list[dict[str, Any]] = []
    reversals: list[dict[str, Any]] = []
    per_run_eval_gate: list[dict[str, Any]] = []
    for rr in run_roots:
        run_root = Path(rr).resolve()
        run_dir = run_root / "run"
        cfg = _safe_load_json(run_root / "run-meta" / "CONFIG.json") or _safe_load_json(run_dir / "CONFIG.json") or {}
        state = _safe_load_json(run_dir / "STATE.json") or {}
        ledger = _safe_load_json(run_dir / "control" / "MID_LEDGER.json") or {}
        mode = str(
            (cfg.get("selection") or {}).get("mode")
            or (cfg.get("evaluation") or {}).get("mode")
            or "max"
        )
        sign = 1.0 if mode == "max" else -1.0
        comp = str(ledger.get("competition") or cfg.get("competition") or run_root.name)
        t0_lb = (cfg.get("mid_submissions") or {}).get("t0_public_score")
        eval_cmd = (cfg.get("evaluation") or {}).get("command") or []
        scorer_path = next((str(x) for x in eval_cmd if isinstance(x, str) and x.endswith(".py")), None)
        has_disc = (run_dir / "inputs" / "DISCUSSIONS_BRIEF.md").is_file()
        dev_map = _candidate_dev_map(run_dir, state)
        items = list((ledger.get("items") or {}).values()) if isinstance(ledger.get("items"), dict) else []
        scored_items = [
            it for it in items
            if isinstance(it, dict) and it.get("phase") == "scored" and isinstance(it.get("public_score"), (int, float))
        ]
        scored_items.sort(key=lambda x: float(x.get("created_epoch") or 0.0))
        prev_pair_dev: float | None = None
        prev_pair_lb: float | None = None
        run_pairs: list[dict[str, Any]] = []
        run_reversals = 0
        for it in scored_items:
            cid_rec = str(it.get("candidate_record_id") or "")
            cand_name = str(it.get("candidate") or "")
            tid = str(it.get("task_id") or "")
            has_explicit_version = bool(
                (cid_rec and ":" in cid_rec)
                or (cand_name and ":" in cand_name)
                or (cand_name and tid and cand_name != tid)
            )
            local_dev = None
            for key_cand in (
                cid_rec,
                cid_rec.replace(":", "-") if cid_rec else "",
                cand_name,
                cand_name.replace(":", "-") if cand_name else "",
            ):
                if key_cand and key_cand in dev_map:
                    local_dev = dev_map[key_cand]
                    break
            if local_dev is None and not has_explicit_version and tid:
                local_dev = dev_map.get(tid)
            real_lb = float(it["public_score"])
            if tid == "t0-baseline" and t0_lb is None:
                t0_lb = real_lb
            delta_t0_lb = round(sign * (real_lb - float(t0_lb)), 6) if isinstance(t0_lb, (int, float)) else None
            has_complete_pair = local_dev is not None
            delta_dev_prev = (
                round(sign * (local_dev - prev_pair_dev), 6)
                if (has_complete_pair and prev_pair_dev is not None)
                else None
            )
            delta_lb_prev = (
                round(sign * (real_lb - prev_pair_lb), 6)
                if (has_complete_pair and prev_pair_lb is not None)
                else None
            )
            rev = bool(
                has_complete_pair
                and delta_dev_prev is not None
                and delta_lb_prev is not None
                and abs(delta_dev_prev) > 1e-9
                and abs(delta_lb_prev) > 1e-9
                and (delta_dev_prev * delta_lb_prev < 0)
            )
            entry = {
                "run_name": run_root.name,
                "competition": comp,
                "mode": mode,
                "task_id": tid,
                "candidate_id": cid_rec or cand_name,
                "local_dev": local_dev,
                "real_lb": real_lb,
                "t0_lb": float(t0_lb) if isinstance(t0_lb, (int, float)) else None,
                "delta_lb_vs_t0": delta_t0_lb,
                "delta_dev_vs_prev": delta_dev_prev,
                "delta_lb_vs_prev": delta_lb_prev,
                "direction_reversal": rev,
                "account_name": it.get("account_name"),
                "kaggle_owner": it.get("kaggle_owner"),
                "submission_ref": it.get("submission_ref"),
                "artifact_path": it.get("submission_csv") or it.get("bundle_dir") or it.get("workspace"),
            }
            if has_complete_pair:
                pairs.append(entry)
                run_pairs.append(entry)
                if rev:
                    reversals.append(entry)
                    run_reversals += 1
                prev_pair_dev = local_dev
                prev_pair_lb = real_lb
            else:
                lb_only_records.append(entry)
        # Per-run default Eval Calibration Gate verdict (Track D)
        t0_dev = dev_map.get("t0-baseline")
        if t0_dev is None:
            for rec in (state.get("candidates") or []):
                if isinstance(rec, dict):
                    cid0 = str(rec.get("id") or "")
                    tid0 = str(rec.get("task_id") or "")
                    if cid0.startswith("baseline") or tid0.startswith("baseline") or tid0 == "t0-baseline":
                        t0_dev = dev_map.get(cid0) or dev_map.get(tid0)
                        if t0_dev is not None:
                            break
        max_abs_gap = max((abs(float(p["local_dev"]) - float(p["real_lb"])) for p in run_pairs), default=None)
        max_rel_gap = max(
            (abs(float(p["local_dev"]) - float(p["real_lb"])) / max(abs(float(p["real_lb"])), 1e-9) for p in run_pairs),
            default=None,
        )
        t0_dev_gain_lb_drop = (
            isinstance(t0_dev, (int, float))
            and any(
                sign * (float(p["local_dev"]) - float(t0_dev)) > 1e-6
                and isinstance(p.get("delta_lb_vs_t0"), (int, float))
                and float(p["delta_lb_vs_t0"]) < -1e-6
                for p in run_pairs
            )
        )
        if run_reversals > 0 or t0_dev_gain_lb_drop:
            verdict = "UPGRADE_EVAL"
            verdict_reason = (
                f"{run_reversals} direction reversal(s)"
                if run_reversals > 0
                else f"local dev beat T0 ({t0_dev:.6g}) while real LB regressed vs T0 LB"
            )
        elif not run_pairs:
            verdict = "CALIBRATE_FIRST"
            if isinstance(t0_dev, (int, float)) and isinstance(t0_lb, (int, float)):
                t0_gap = abs(float(t0_dev) - float(t0_lb))
                t0_rel = t0_gap / max(abs(float(t0_lb)), 1e-9)
                verdict_reason = (
                    f"no scored CV<->LB pairs in run (T0 dev={t0_dev:.4f} vs T0 LB={t0_lb:.4f}, "
                    f"shift={t0_rel:.1%}); audit DISCUSSIONS_BRIEF & calibrate"
                )
            else:
                verdict_reason = "no scored CV<->LB pairs in this run; audit against DISCUSSIONS_BRIEF & obtain MID LB"
        elif max_rel_gap is not None and max_rel_gap > 0.02 and (max_abs_gap or 0.0) > 0.01:
            verdict = "UPGRADE_EVAL"
            lb_reg_note = (
                "; best MID LB regressed vs T0"
                if any(isinstance(p.get("delta_lb_vs_t0"), (int, float)) and float(p["delta_lb_vs_t0"]) < -1e-6 for p in run_pairs)
                else ""
            )
            verdict_reason = f"large CV<->LB drift (abs={max_abs_gap:.4f}, rel={max_rel_gap:.1%}{lb_reg_note})"
        else:
            verdict = "KEEP"
            verdict_reason = f"{len(run_pairs)} aligned CV<->LB pair(s), max_abs_gap={max_abs_gap:.6f}"
        per_run_eval_gate.append({
            "run_name": run_root.name,
            "competition": comp,
            "mode": mode,
            "scorer_path": scorer_path,
            "has_discussions_brief": has_disc,
            "t0_dev": float(t0_dev) if isinstance(t0_dev, (int, float)) else None,
            "t0_lb": float(t0_lb) if isinstance(t0_lb, (int, float)) else None,
            "scored_pairs": len(run_pairs),
            "reversals": run_reversals,
            "max_abs_gap": round(max_abs_gap, 6) if max_abs_gap is not None else None,
            "max_rel_gap": round(max_rel_gap, 4) if max_rel_gap is not None else None,
            "verdict": verdict,
            "reason": verdict_reason,
        })
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_scored_pairs": len(pairs),
        "lb_only_count": len(lb_only_records),
        "reversal_count": len(reversals),
        "pairs": pairs,
        "lb_only_records": lb_only_records,
        "reversals": reversals,
        "per_run_eval_gate": per_run_eval_gate,
    }


def render_cv_lb_calibration_md(cal: dict[str, Any]) -> str:
    lines = [
        "# Cross-Competition Local CV <-> Real Kaggle LB Calibration",
        f"- Generated (UTC): `{cal['generated_utc']}`",
        f"- Complete CV↔LB pairs: `{cal['total_scored_pairs']}` | LB-only records: `{cal.get('lb_only_count', 0)}` | Direction reversals: `{cal['reversal_count']}`",
        "",
        "## Track D — Per-Run Eval Calibration Gate (Default U Audit)",
        "",
        "| Run | Competition | Verdict | Pairs | Reversals | Max Gap (abs / rel) | Discussions? | Reason |",
        "| :--- | :--- | :---: | ---: | ---: | :---: | :---: | :--- |",
    ]
    for g in cal.get("per_run_eval_gate") or []:
        gap_s = (
            f"{g['max_abs_gap']:.4f} / {g['max_rel_gap']:.1%}"
            if isinstance(g.get("max_abs_gap"), (int, float)) and isinstance(g.get("max_rel_gap"), (int, float))
            else "-"
        )
        lines.append(
            f"| `{g['run_name']}` | `{g['competition']}` | **{g['verdict']}** | {g['scored_pairs']} | "
            f"{g['reversals']} | {gap_s} | {'yes' if g.get('has_discussions_brief') else 'no'} | {g['reason']} |"
        )
    lines += [
        "",
        "## Observed CV <-> Real Kaggle LB Pairs",
        "",
        "| Run | Competition | Mode | Candidate | Local Dev | Real LB | Delta vs T0 LB | Reversal? | Account / Ref |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :---: | :--- |",
    ]
    all_rows = list(cal.get("pairs") or []) + list(cal.get("lb_only_records") or [])
    if not all_rows:
        lines.append("| _(none)_ | - | - | - | - | - | - | - | - |")
    for p in all_rows:
        dev_s = f"{p['local_dev']:.6f}" if isinstance(p["local_dev"], (int, float)) else "-"
        lb_s = f"{p['real_lb']:.6f}"
        dt0 = f"{p['delta_lb_vs_t0']:+.6f}" if isinstance(p["delta_lb_vs_t0"], (int, float)) else "-"
        rev_s = "YES" if p["direction_reversal"] else ("n/a" if p["local_dev"] is None else "no")
        acc_s = f"{p.get('account_name') or '-'} ({p.get('submission_ref') or '-'})"
        lines.append(
            f"| `{p['run_name']}` | `{p['competition']}` | `{p['mode']}` | `{p['candidate_id']}` | "
            f"{dev_s} | {lb_s} | {dt0} | {rev_s} | {acc_s} |"
        )
    return "\n".join(lines) + "\n"


def extract_account_sync_todo(
    cal: dict[str, Any],
    primary_owner: str = "zhitaoz",
    run_summaries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Identify pool-account scored leaders and stranded unsubmitted local winners needing review."""
    by_run: dict[str, list[dict[str, Any]]] = {}
    for p in list(cal.get("pairs") or []) + list(cal.get("lb_only_records") or []):
        by_run.setdefault(p["run_name"], []).append(p)
    todos: list[dict[str, Any]] = []
    for rname, plist in sorted(by_run.items()):
        mode = plist[0]["mode"]
        sign = 1.0 if mode == "max" else -1.0
        best = max(plist, key=lambda x: sign * float(x["real_lb"]))
        owner = str(best.get("kaggle_owner") or "")
        beat_t0 = best.get("delta_lb_vs_t0") is None or float(best["delta_lb_vs_t0"]) > 0
        if owner and owner.lower() != primary_owner.lower() and beat_t0:
            todos.append({
                "run_name": rname,
                "competition": best["competition"],
                "mode": mode,
                "candidate_id": best["candidate_id"],
                "pool_account": best.get("account_name"),
                "kaggle_owner": owner,
                "real_lb": best["real_lb"],
                "t0_lb": best.get("t0_lb"),
                "delta_lb_vs_t0": best.get("delta_lb_vs_t0"),
                "submission_ref": best.get("submission_ref"),
                "artifact_path": best.get("artifact_path"),
                "action": f"Verify compliance & sync to primary `{primary_owner}` if above current primary LB",
            })

    stranded: list[dict[str, Any]] = []
    for rs in sorted(run_summaries or [], key=lambda x: str(x.get("run_name") or "")):
        cand_id = str(rs.get("best_dev_candidate") or "").strip()
        best_dev = rs.get("best_dev_score")
        if not cand_id or cand_id == "t0-baseline" or not isinstance(best_dev, (int, float)):
            continue
        scored_set = set(rs.get("scored_mid_candidates") or [])
        cand_variants = {cand_id, cand_id.replace(":", "-"), cand_id.replace("-", ":")}
        if scored_set & cand_variants:
            continue
        mode = str(rs.get("mode") or "max")
        sign = 1.0 if mode == "max" else -1.0
        t0_dev = rs.get("t0_dev_score")
        if isinstance(t0_dev, (int, float)):
            beat_local = sign * (float(best_dev) - float(t0_dev)) > 1e-12
            delta_dev = sign * (float(best_dev) - float(t0_dev))
        else:
            # No local T0 dev receipt (e.g. non-calibrated multi-salt dev): flag when multiple verified candidates exist and best_dev beats the floor.
            lo = rs.get("non_t0_dev_score_min")
            hi = rs.get("non_t0_dev_score_max")
            beat_local = (
                int(rs.get("non_t0_dev_score_count") or 0) >= 2
                and isinstance(lo, (int, float))
                and isinstance(hi, (int, float))
                and (float(hi) - float(lo)) > 1e-12
            )
            delta_dev = (float(hi) - float(lo)) if beat_local else None
        if beat_local:
            stranded.append({
                "run_name": rs["run_name"],
                "competition": rs["competition"],
                "mode": mode,
                "status": rs.get("status"),
                "candidate_id": cand_id,
                "best_dev_score": float(best_dev),
                "t0_dev_score": float(t0_dev) if isinstance(t0_dev, (int, float)) else None,
                "delta_dev": float(delta_dev) if isinstance(delta_dev, (int, float)) else None,
                "t0_lb": rs.get("t0_public_score"),
                "artifact_path": rs.get("best_dev_artifact_path"),
                "action": f"Unsubmitted verified local winner; inspect provenance & submit to `{primary_owner}` or pool for live LB",
            })

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "primary_owner": primary_owner,
        "count": len(todos),
        "items": todos,
        "stranded_count": len(stranded),
        "stranded_local_winners": stranded,
    }


def render_account_sync_todo_md(sync: dict[str, Any]) -> str:
    lines = [
        f"# Primary Account Sync Checklist (Target: `{sync['primary_owner']}`)",
        f"- Generated (UTC): `{sync['generated_utc']}`",
        f"- Pool-account leaders needing primary review: `{sync['count']}`",
        f"- Stranded unsubmitted local winners needing verification: `{sync.get('stranded_count', 0)}`",
        "",
        "| Run | Competition | Best Pool Candidate | Pool Account (Ref) | Real LB | T0 LB | Delta vs T0 | Artifact Path |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |",
    ]
    if not sync["items"]:
        lines.append("| _(none)_ | - | - | - | - | - | - | - |")
    for it in sync["items"]:
        t0_s = f"{it['t0_lb']:.6f}" if isinstance(it["t0_lb"], (int, float)) else "-"
        dt0 = f"{it['delta_lb_vs_t0']:+.6f}" if isinstance(it["delta_lb_vs_t0"], (int, float)) else "-"
        lines.append(
            f"| `{it['run_name']}` | `{it['competition']}` | `{it['candidate_id']}` | "
            f"`{it['pool_account']}` ({it['submission_ref']}) | {it['real_lb']:.6f} | {t0_s} | {dt0} | `{it['artifact_path']}` |"
        )
    stranded = sync.get("stranded_local_winners") or []
    if stranded:
        lines.extend([
            "",
            "## Stranded Unsubmitted Local Winners (Verify & Submit)",
            "| Run | Competition | Status | Best Local Candidate | Best Dev | T0 Dev | T0 LB | Artifact Path |",
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |",
        ])
        for st in stranded:
            t0d = f"{st['t0_dev_score']:.6f}" if isinstance(st.get("t0_dev_score"), (int, float)) else "-"
            t0l = f"{st['t0_lb']:.6f}" if isinstance(st.get("t0_lb"), (int, float)) else "-"
            lines.append(
                f"| `{st['run_name']}` | `{st['competition']}` | `{st['status']}` | `{st['candidate_id']}` | "
                f"{st['best_dev_score']:.6f} | {t0d} | {t0l} | `{st.get('artifact_path') or '-'}` |"
            )
    return "\n".join(lines) + "\n"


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

    # Compact WAVE_BRIEF.md for parallel read-only subagents & main U agent
    wlines = [
        "# U v2 Wave Postmortem Evidence Brief",
        f"- Generated (UTC): `{diag_payload['generated_utc']}`",
        f"- Runs bundled: `{len(summaries)}` | Findings: `{len(findings)}` | CV↔LB Pairs: `{cal['total_scored_pairs']}` (Reversals: `{cal['reversal_count']}`) | Sync TODOs: `{sync['count']}` | Stranded Local Winners: `{sync.get('stranded_count', 0)}`",
        "",
        "## Per-Run Compact Digest",
        "| Run | Competition | Status | Dispatches/Valid | Best Dev (`cand`) | T0 LB -> Best MID LB | GPU Used | Paper/Deep | Findings |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    run_findings: dict[str, list[str]] = {}
    for f in findings:
        for rn in f["runs_affected"]:
            run_findings.setdefault(rn, []).append(f["id"].split("-")[0] + "-" + f["id"].split("-")[1])
    for s in summaries:
        bd = f"{s['best_dev_score']:.6f} (`{s['best_dev_candidate']}`)" if isinstance(s["best_dev_score"], (int, float)) else "-"
        t0_s = f"{s['t0_public_score']:.6f}" if isinstance(s["t0_public_score"], (int, float)) else "-"
        bm_s = f"{s['best_mid_public_score']:.6f}" if isinstance(s["best_mid_public_score"], (int, float)) else "-"
        gpu_s = f"{int(s['gpu_used_seconds'])}s/{int(s['gpu_budget_seconds'])}s" if s["gpu_budget_seconds"] else "CPU"
        pd_s = f"{s.get('total_paper_search_count', 0)}/{s.get('total_deep_research_count', 0)}"
        rf_s = ",".join(run_findings.get(s["run_name"], [])) or "clean"
        wlines.append(
            f"| `{s['run_name']}` | `{s['competition']}` | `{s['status']}` | {s['total_dispatches']}/{s['valid_candidate_count']} | "
            f"{bd} | {t0_s} -> {bm_s} | {gpu_s} | {pd_s} | {rf_s} |"
        )
    wlines.extend(["", "## Top Prioritized Findings"])
    for f in findings[:10]:
        wlines.append(f"- **[{f['severity'].upper()}] `{f['id']}`** (`{f['layer']}`): {f['summary']} (runs: {', '.join(f['runs_affected'])})")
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


# ---------------------------------------------------------------------------
# Historical Decision-Point Replay (learning.md blind same-context P/M A/B)
# ---------------------------------------------------------------------------
_DIRECTOR_TOP_SECTIONS = (
    "## 跨赛经验索引",
    "## 题型专项 Skill",
    "## 历史发现",
    "## 跨赛先例",
    "## 研究档案索引",
    "## Director 外部记忆",
    "## 共享进展板摘要",
    "## 运行态上下文",
    "# Host资源事实",
)


def _find_next_director_section(text: str, start_idx: int, *, stop_prefixes: tuple[str, ...]) -> int:
    pos = len(text)
    for pref in stop_prefixes:
        idx = text.find("\n" + pref, start_idx)
        if idx != -1 and idx < pos:
            pos = idx
    return pos


def _split_prompt_pm_sections(full_prompt: str) -> tuple[str, str, str]:
    """Replace inline P and M bodies with {{P_CONTENT}} / {{M_CONTENT}} placeholders.

    Preserves byte-for-byte round-trip fidelity outside the P/M sections.
    """
    orig_p = ""
    orig_m = ""
    template = full_prompt

    p_hdr = re.search(r"(^|\n)(## 研究方法[^\n]*\n)", template)
    if p_hdr:
        p_body_start = p_hdr.end()
        p_body_end = _find_next_director_section(template, p_body_start, stop_prefixes=_DIRECTOR_TOP_SECTIONS)
        orig_p = template[p_body_start:p_body_end].strip("\n")
        template = template[:p_body_start] + "\n{{P_CONTENT}}\n" + template[p_body_end:]

    m_hdr = re.search(r"(^|\n)(## 跨赛经验索引[^\n]*\n)", template)
    if m_hdr:
        m_body_start = m_hdr.end()
        m_stops = tuple(x for x in _DIRECTOR_TOP_SECTIONS if x != "## 跨赛经验索引")
        m_body_end = _find_next_director_section(template, m_body_start, stop_prefixes=m_stops)
        orig_m = template[m_body_start:m_body_end].strip("\n")
        template = template[:m_body_start] + "\n{{M_CONTENT}}\n" + template[m_body_end:]

    return template, orig_p, orig_m


def _resolve_director_turn_index(run_dir: Path, turn: str | int) -> int:
    native_dir = run_dir / "native"
    dir_root = run_dir / "director"
    if isinstance(turn, int):
        return turn
    s = str(turn).strip()
    if s.isdigit():
        return int(s)
    m = re.fullmatch(r"director-(\d+)", s)
    if m:
        return int(m.group(1))
    # Search by decision id
    if dir_root.is_dir():
        for dpath in sorted(dir_root.glob("director-*/DECISION.json")):
            dec = _safe_load_json(dpath)
            if isinstance(dec, dict) and str(dec.get("id") or "") == s:
                dm = re.fullmatch(r"director-(\d+)", dpath.parent.name)
                if dm:
                    return int(dm.group(1))
    if native_dir.is_dir():
        raise ValueError(f"Could not resolve Director turn {turn!r} in {run_dir}")
    raise FileNotFoundError(f"Missing native/ or director/ directory under {run_dir}")


def extract_decision_case(
    run_root: Path,
    turn: str | int,
    out_dir: Path,
    *,
    case_id: str | None = None,
    focus_question: str = "",
    expected_signal: str = "",
) -> dict[str, Any]:
    """Extract a zero-leakage historical Director decision-point case for P/M A/B replay.

    Reconstructs ONLY information visible to Director at `turn` (stitching session-start
    base P/M/GOAL prefix with prior turns < `turn` when `resume=True`). Separates the
    original decision and post-turn outcomes strictly into `GROUND_TRUTH.json`.
    """
    run_root = Path(run_root).resolve()
    run_dir = run_root / "run" if (run_root / "run").is_dir() else run_root
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    turn_idx = _resolve_director_turn_index(run_dir, turn)
    turn_name = f"director-{turn_idx}"
    native_turn_dir = run_dir / "native" / turn_name
    prompt_path = native_turn_dir / "PROMPT.txt"
    req_path = native_turn_dir / "NATIVE_REQUEST.json"
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Missing frozen turn prompt: {prompt_path}")

    req_doc = _safe_load_json(req_path) or {}
    is_resumed = bool(req_doc.get("resume"))
    turn_prompt = prompt_path.read_text(encoding="utf-8", errors="replace")

    # Find the session-start base turn (latest idx <= turn_idx with resume=False and P/M inline)
    base_idx = turn_idx
    if is_resumed:
        for cand_idx in range(turn_idx - 1, -1, -1):
            c_req = _safe_load_json(run_dir / "native" / f"director-{cand_idx}" / "NATIVE_REQUEST.json") or {}
            c_pt = run_dir / "native" / f"director-{cand_idx}" / "PROMPT.txt"
            if c_pt.is_file() and not c_req.get("resume"):
                base_idx = cand_idx
                break
        else:
            base_idx = 0

    base_prompt_path = run_dir / "native" / f"director-{base_idx}" / "PROMPT.txt"
    base_prompt = base_prompt_path.read_text(encoding="utf-8", errors="replace") if base_prompt_path.is_file() else turn_prompt
    template_base, orig_p, orig_m = _split_prompt_pm_sections(base_prompt)

    if base_idx == turn_idx:
        prompt_template = template_base
        prior_turn_count = 0
    else:
        def _extract_delta_observations(delta_prompt_txt: str) -> list[str]:
            lines: list[str] = []
            j_start = delta_prompt_txt.find("{")
            if j_start == -1:
                return lines
            j_end = delta_prompt_txt.find("\n# Host资源事实", j_start)
            raw_json = delta_prompt_txt[j_start:j_end] if j_end != -1 else delta_prompt_txt[j_start:]
            try:
                obj = json.loads(raw_json)
            except Exception:
                return lines
            if not isinstance(obj, dict):
                return lines
            changed = obj.get("changed_tasks")
            if isinstance(changed, dict):
                for tid, trow in changed.items():
                    if not isinstance(trow, dict):
                        continue
                    tret = trow.get("return") if isinstance(trow.get("return"), dict) else {}
                    status = trow.get("status") or tret.get("status")
                    dv = (tret.get("delivery_validation") or {}).get("valid") if isinstance(tret.get("delivery_validation"), dict) else None
                    ev = (tret.get("evaluation") or {}).get("results") if isinstance(tret.get("evaluation"), dict) else {}
                    conc = re.sub(r"\s+", " ", str(tret.get("conclusion") or trow.get("conclusion") or "")).strip()[:220]
                    lines.append(f"  - task `{tid}`: status=`{status}`, delivery_valid=`{dv}`, eval=`{ev}` | {conc}")
            new_cands = obj.get("new_candidates")
            if isinstance(new_cands, list) and new_cands:
                c_brief = [
                    f"{c.get('id')}(status={c.get('status') or (c.get('return') or {}).get('status')})"
                    for c in new_cands[:6]
                    if isinstance(c, dict)
                ]
                if c_brief:
                    lines.append(f"  - new_candidates: {', '.join(c_brief)}")
            mid_info = obj.get("mid_submissions") or obj.get("mid_updates")
            if isinstance(mid_info, (dict, list)) and mid_info:
                lines.append(f"  - mid_updates: {json.dumps(mid_info, ensure_ascii=False)[:260]}")
            return lines

        prior_lines = [
            "",
            "---",
            f"## 会话历史观测与决策轨迹（仅包含 turn {base_idx}..{turn_idx - 1}，不含当前待决 turn {turn_idx} 及之后任何信息）",
        ]
        prior_turn_count = 0
        for k_idx in range(base_idx, turn_idx):
            if k_idx > base_idx:
                k_pt = run_dir / "native" / f"director-{k_idx}" / "PROMPT.txt"
                if k_pt.is_file():
                    obs_lines = _extract_delta_observations(k_pt.read_text(encoding="utf-8", errors="replace"))
                    if obs_lines:
                        prior_lines.append(f"- `director-{k_idx}` 决策前新增观测:")
                        prior_lines.extend(obs_lines)
            k_dec = _safe_load_json(run_dir / "director" / f"director-{k_idx}" / "DECISION.json")
            if not isinstance(k_dec, dict):
                continue
            prior_turn_count += 1
            k_tasks = [
                f"{t.get('id')}(fam={t.get('family')}, deanchor={t.get('deanchor')})"
                for t in (k_dec.get("tasks") or [])
                if isinstance(t, dict)
            ]
            k_stops = k_dec.get("task_ids") or []
            k_reason = re.sub(r"\s+", " ", str(k_dec.get("reason") or "")).strip()[:240]
            prior_lines.append(
                f"- `director-{k_idx}` 决策 (rev={k_dec.get('based_on_revision')}, id=`{k_dec.get('id')}`, "
                f"action=`{k_dec.get('action')}`): tasks={k_tasks or k_stops} | reason: {k_reason}"
            )
            notes_delta = [str(x).strip() for x in (k_dec.get("notes_delta") or []) if str(x).strip()]
            if notes_delta:
                prior_lines.append(f"  - notes_delta: {' ; '.join(notes_delta)[:260]}")
        prior_lines.extend([
            "",
            "---",
            f"## 当前待决时刻现场快照 (`{turn_name}`)",
            turn_prompt,
        ])
        prompt_template = template_base + "\n" + "\n".join(prior_lines) + "\n"

    orig_decision = _safe_load_json(run_dir / "director" / turn_name / "DECISION.json") or {}
    cfg = _safe_load_json(run_root / "run-meta" / "CONFIG.json") or _safe_load_json(run_dir / "CONFIG.json") or {}
    state = _safe_load_json(run_dir / "STATE.json") or {}
    result_doc = _safe_load_json(run_dir / "RESULT.json") or {}

    # Collect ground-truth post-turn outcomes (STRICTLY written only to GROUND_TRUTH.json!)
    orig_dispatched_ids = [
        str(t.get("id")) for t in (orig_decision.get("tasks") or []) if isinstance(t, dict) and t.get("id")
    ]
    subsequent_outcomes: list[dict[str, Any]] = []
    tasks_map = state.get("tasks") if isinstance(state.get("tasks"), dict) else {}
    for tid in orig_dispatched_ids:
        trow = tasks_map.get(tid) if isinstance(tasks_map.get(tid), dict) else {}
        tret = trow.get("return") if isinstance(trow.get("return"), dict) else {}
        ev_res = (tret.get("evaluation") or {}).get("results") if isinstance(tret.get("evaluation"), dict) else {}
        dv = tret.get("delivery_validation") if isinstance(tret.get("delivery_validation"), dict) else {}
        subsequent_outcomes.append({
            "task_id": tid,
            "final_status": trow.get("status") or tret.get("status"),
            "delivery_valid": dv.get("valid"),
            "evaluation_results": ev_res if isinstance(ev_res, dict) else {},
            "conclusion": str(tret.get("conclusion") or "")[:400],
        })

    # Zero-leakage verification: current turn & subsequent turn decision ids must not appear in prompt_template
    orig_dec_id = str(orig_decision.get("id") or "")
    next_dec = _safe_load_json(run_dir / "director" / f"director-{turn_idx + 1}" / "DECISION.json") or {}
    next_dec_id = str(next_dec.get("id") or "")
    leaked_tokens: list[str] = []
    if orig_dec_id and orig_dec_id in prompt_template:
        leaked_tokens.append(f"orig_decision_id:{orig_dec_id}")
    if next_dec_id and next_dec_id in prompt_template:
        leaked_tokens.append(f"next_decision_id:{next_dec_id}")

    cid = case_id or f"{run_root.name}__{turn_name}"
    comp = str(cfg.get("competition") or (cfg.get("mid_submissions") or {}).get("competition") or run_root.name)
    case_meta = {
        "schema_version": 1,
        "case_id": cid,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "run_root": str(run_root),
        "run_name": run_root.name,
        "competition": comp,
        "turn": turn_name,
        "turn_index": turn_idx,
        "base_turn": f"director-{base_idx}",
        "session_resumed": is_resumed,
        "prior_turns_included": prior_turn_count,
        "based_on_revision": orig_decision.get("based_on_revision"),
        "has_p_slot": "{{P_CONTENT}}" in prompt_template,
        "has_m_slot": "{{M_CONTENT}}" in prompt_template,
        "orig_p_sha256": hashlib.sha256(orig_p.encode("utf-8")).hexdigest() if orig_p else None,
        "orig_m_sha256": hashlib.sha256(orig_m.encode("utf-8")).hexdigest() if orig_m else None,
        "prompt_template_chars": len(prompt_template),
        "focus_question": focus_question,
        "expected_signal": expected_signal,
        "leakage_check": {"clean": len(leaked_tokens) == 0, "leaked_tokens": leaked_tokens},
    }
    ground_truth = {
        "schema_version": 1,
        "case_id": cid,
        "warning": "BLIND EVALUATION FILE ONLY — NEVER PASS TO REPLAYED MODEL",
        "focus_question": focus_question,
        "expected_signal": expected_signal,
        "original_decision": orig_decision,
        "subsequent_outcomes": subsequent_outcomes,
        "run_final_status": result_doc.get("status") or state.get("status"),
        "run_final_selection": result_doc.get("selection") or state.get("selection"),
    }

    (out_dir / "CASE.json").write_text(json.dumps(case_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "PROMPT_TEMPLATE.md").write_text(prompt_template, encoding="utf-8")
    (out_dir / "ORIGINAL_P.md").write_text(orig_p + ("\n" if orig_p and not orig_p.endswith("\n") else ""), encoding="utf-8")
    (out_dir / "ORIGINAL_M.md").write_text(orig_m + ("\n" if orig_m and not orig_m.endswith("\n") else ""), encoding="utf-8")
    (out_dir / "GROUND_TRUTH.json").write_text(json.dumps(ground_truth, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return case_meta


def _load_pm_text(path: Path | None, default_text: str) -> str:
    if path is None:
        return default_text
    p = Path(path).resolve()
    if p.is_dir():
        for cand in ("SKILL.md", "INDEX.md"):
            if (p / cand).is_file():
                return (p / cand).read_text(encoding="utf-8", errors="replace").strip("\n")
        mds = sorted(p.glob("*.md"))
        if mds:
            return "\n\n".join(m.read_text(encoding="utf-8", errors="replace").strip("\n") for m in mds)
        raise FileNotFoundError(f"No markdown files found in P/M directory: {p}")
    return p.read_text(encoding="utf-8", errors="replace").strip("\n")


def compare_replay_decisions(
    base_dec: dict[str, Any],
    cand_dec: dict[str, Any],
    ground_truth: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic structural comparison of Base vs Candidate Director decisions on the same frozen case."""
    def _summarize(dec: dict[str, Any]) -> dict[str, Any]:
        tasks = [t for t in (dec.get("tasks") or []) if isinstance(t, dict)]
        fams = sorted({str(t.get("family") or "") for t in tasks if t.get("family")})
        return {
            "id": dec.get("id"),
            "action": dec.get("action"),
            "based_on_revision": dec.get("based_on_revision"),
            "reason": str(dec.get("reason") or ""),
            "task_ids": [str(t.get("id") or "") for t in tasks],
            "families": fams,
            "has_deanchor": any(bool(t.get("deanchor")) for t in tasks),
            "stop_task_ids": list(dec.get("task_ids") or []),
            "has_mid_submit": bool(dec.get("mid_submit")),
            "mid_submit": dec.get("mid_submit"),
            "research_request_count": len(dec.get("research_requests") or []),
            "research_questions": [
                str(r.get("question") or "") for r in (dec.get("research_requests") or []) if isinstance(r, dict)
            ],
            "hypotheses": [
                {"id": t.get("id"), "family": t.get("family"), "deanchor": bool(t.get("deanchor")), "hypothesis": str(t.get("hypothesis") or "")}
                for t in tasks
            ],
        }

    b = _summarize(base_dec or {})
    c = _summarize(cand_dec or {})
    b_fams, c_fams = set(b["families"]), set(c["families"])
    action_changed = b["action"] != c["action"]
    families_changed = b_fams != c_fams
    deanchor_changed = b["has_deanchor"] != c["has_deanchor"]
    mid_changed = b["has_mid_submit"] != c["has_mid_submit"] or (b["mid_submit"] != c["mid_submit"])
    stop_changed = set(b["stop_task_ids"]) != set(c["stop_task_ids"])
    research_changed = b["research_questions"] != c["research_questions"]
    behavioral_changed = any((action_changed, families_changed, deanchor_changed, mid_changed, stop_changed, research_changed))
    return {
        "behavioral_changed": behavioral_changed,
        "action_changed": action_changed,
        "families_added": sorted(c_fams - b_fams),
        "families_removed": sorted(b_fams - c_fams),
        "deanchor_changed": deanchor_changed,
        "mid_submit_changed": mid_changed,
        "stop_targets_changed": stop_changed,
        "research_requests_changed": research_changed,
        "base": b,
        "candidate": c,
        "ground_truth_outcomes": (ground_truth or {}).get("subsequent_outcomes", []),
    }


def replay_decision_case(
    case_dir: Path,
    out_dir: Path,
    *,
    base_p: Path | None = None,
    base_m: Path | None = None,
    cand_p: Path | None = None,
    cand_m: Path | None = None,
    base_decision_path: Path | None = None,
    cand_decision_path: Path | None = None,
) -> dict[str, Any]:
    """Render matched zero-leakage A/B replay prompts for Base vs Candidate P/M and optionally diff decisions."""
    case_dir = Path(case_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = _safe_load_json(case_dir / "CASE.json")
    if not isinstance(meta, dict):
        raise FileNotFoundError(f"Missing CASE.json in {case_dir}")
    template = (case_dir / "PROMPT_TEMPLATE.md").read_text(encoding="utf-8")
    orig_p = (case_dir / "ORIGINAL_P.md").read_text(encoding="utf-8").strip("\n") if (case_dir / "ORIGINAL_P.md").is_file() else ""
    orig_m = (case_dir / "ORIGINAL_M.md").read_text(encoding="utf-8").strip("\n") if (case_dir / "ORIGINAL_M.md").is_file() else ""
    gt = _safe_load_json(case_dir / "GROUND_TRUTH.json") or {}

    bp_txt = _load_pm_text(base_p, orig_p)
    bm_txt = _load_pm_text(base_m, orig_m)
    cp_txt = _load_pm_text(cand_p, bp_txt)
    cm_txt = _load_pm_text(cand_m, bm_txt)

    def _render(p_txt: str, m_txt: str) -> str:
        out = template
        if "{{P_CONTENT}}" in out:
            out = out.replace("{{P_CONTENT}}", p_txt, 1)
        if "{{M_CONTENT}}" in out:
            out = out.replace("{{M_CONTENT}}", m_txt, 1)
        return out

    base_prompt = _render(bp_txt, bm_txt)
    cand_prompt = _render(cp_txt, cm_txt)

    # Verify strict A/B skeleton parity & zero leakage
    skeleton_base, _, _ = _split_prompt_pm_sections(base_prompt)
    skeleton_cand, _, _ = _split_prompt_pm_sections(cand_prompt)
    skeleton_identical = hashlib.sha256(skeleton_base.encode("utf-8")).hexdigest() == hashlib.sha256(skeleton_cand.encode("utf-8")).hexdigest()
    orig_dec_id = str((gt.get("original_decision") or {}).get("id") or "")
    leaks = []
    for label, txt in (("base", base_prompt), ("cand", cand_prompt)):
        if "{{P_CONTENT}}" in txt or "{{M_CONTENT}}" in txt:
            leaks.append(f"{label}:unexpanded_slot")
        if orig_dec_id and orig_dec_id in txt:
            leaks.append(f"{label}:orig_decision_id_leaked")

    (out_dir / "BASE_PROMPT.md").write_text(base_prompt, encoding="utf-8")
    (out_dir / "CAND_PROMPT.md").write_text(cand_prompt, encoding="utf-8")

    spec = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "case_id": meta["case_id"],
        "case_dir": str(case_dir),
        "focus_question": meta.get("focus_question") or "",
        "expected_signal": meta.get("expected_signal") or "",
        "skeleton_identical": skeleton_identical,
        "leakage_free": len(leaks) == 0,
        "leaks": leaks,
        "p_changed": hashlib.sha256(bp_txt.encode("utf-8")).hexdigest() != hashlib.sha256(cp_txt.encode("utf-8")).hexdigest(),
        "m_changed": hashlib.sha256(bm_txt.encode("utf-8")).hexdigest() != hashlib.sha256(cm_txt.encode("utf-8")).hexdigest(),
        "base_prompt_bytes": len(base_prompt.encode("utf-8")),
        "cand_prompt_bytes": len(cand_prompt.encode("utf-8")),
        "base_prompt_path": str(out_dir / "BASE_PROMPT.md"),
        "cand_prompt_path": str(out_dir / "CAND_PROMPT.md"),
    }

    comparison = None
    if cand_decision_path is not None:
        cand_dec = _safe_load_json(Path(cand_decision_path))
        if not isinstance(cand_dec, dict):
            raise ValueError(f"Invalid candidate decision JSON: {cand_decision_path}")
        if base_decision_path is not None:
            base_dec = _safe_load_json(Path(base_decision_path))
            if not isinstance(base_dec, dict):
                raise ValueError(f"Invalid base decision JSON: {base_decision_path}")
        else:
            base_dec = gt.get("original_decision") if isinstance(gt.get("original_decision"), dict) else {}
        comparison = compare_replay_decisions(base_dec, cand_dec, gt)
        spec["comparison"] = comparison
        (out_dir / "REPLAY_COMPARISON.json").write_text(
            json.dumps(comparison, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        md_lines = [
            f"# Decision-Point Replay Comparison: `{meta['case_id']}`",
            f"- Competition: `{meta.get('competition')}` | Turn: `{meta.get('turn')}` (rev={meta.get('based_on_revision')})",
            f"- Focus question: {meta.get('focus_question') or '-'}",
            f"- Expected signal: {meta.get('expected_signal') or '-'}",
            f"- A/B Parity: `skeleton_identical={skeleton_identical}` | `leakage_free={len(leaks) == 0}` | `behavioral_changed={comparison['behavioral_changed']}`",
            "",
            "| Dimension | Base Decision | Candidate Decision | Changed? |",
            "| :--- | :--- | :--- | :---: |",
            f"| Action | `{comparison['base']['action']}` | `{comparison['candidate']['action']}` | `{'YES' if comparison['action_changed'] else 'no'}` |",
            f"| Dispatched Families | `{comparison['base']['families']}` | `{comparison['candidate']['families']}` | `{'YES' if (comparison['families_added'] or comparison['families_removed']) else 'no'}` |",
            f"| Deanchor | `{comparison['base']['has_deanchor']}` | `{comparison['candidate']['has_deanchor']}` | `{'YES' if comparison['deanchor_changed'] else 'no'}` |",
            f"| MID Submit | `{comparison['base']['has_mid_submit']}` | `{comparison['candidate']['has_mid_submit']}` | `{'YES' if comparison['mid_submit_changed'] else 'no'}` |",
            f"| Research Requests | `{comparison['base']['research_request_count']}` | `{comparison['candidate']['research_request_count']}` | `{'YES' if comparison['research_requests_changed'] else 'no'}` |",
            "",
            "## Base Reason",
            comparison["base"]["reason"] or "_(empty)_",
            "",
            "## Candidate Reason",
            comparison["candidate"]["reason"] or "_(empty)_",
            "",
            "## Ground-Truth Subsequent Outcomes (Historical Run)",
        ]
        for oc in comparison["ground_truth_outcomes"]:
            md_lines.append(f"- `{oc['task_id']}` -> status=`{oc['final_status']}`, delivery_valid=`{oc['delivery_valid']}` | {oc['conclusion'][:200]}")
        (out_dir / "REPLAY_COMPARISON.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    (out_dir / "REPLAY_SPEC.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return spec


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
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
    p_run.add_argument("--mode", choices=("full", "tree-only", "pr-only"), default="full")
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
    p_hook.add_argument("--mode", choices=("full", "tree-only", "pr-only"), default="full")
    p_hook.add_argument("--repo-root", default=None)
    p_hook.add_argument("--base-ref", default="HEAD")
    p_hook.add_argument("--scope", choices=sorted(tcb_gate.VALID_SCOPES), default="agent_l1")
    p_hook.add_argument("--global-m", default="/mnt/disk1/zengzhitao/rsi-lab/memory/competition/INDEX.md")
    p_hook.add_argument("--sched-files", nargs="*", default=[])
    p_hook.add_argument("--competition", default=None)
    p_hook.add_argument("--history-root", action="append", default=None)
    p_hook.add_argument("--no-earlier-runs", action="store_true")
    p_hook.add_argument("--executor", choices=("codex", "claude"), default="codex")
    p_hook.add_argument("--model", default=None)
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

    if args.cmd == "run-u":
        from plugins.u_runner import run_u_cycle  # noqa: E402

        res = run_u_cycle(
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
        from plugins.u_runner import post_round_hook  # noqa: E402

        res = post_round_hook(
            round_runs=[Path(r) for r in args.round_runs],
            out_dir=Path(args.out_dir),
            tree_path=Path(args.tree_path) if args.tree_path else None,
            mode=args.mode,
            repo_root=Path(args.repo_root) if args.repo_root else None,
            base_ref=args.base_ref,
            scope=args.scope,
            global_m_path=Path(args.global_m) if args.global_m else None,
            sched_files=[Path(s) for s in args.sched_files],
            include_earlier_runs=not bool(args.no_earlier_runs),
            history_roots=[Path(h) for h in args.history_root] if args.history_root else None,
            competition=args.competition,
            executor=args.executor,
            model_name=args.model,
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
