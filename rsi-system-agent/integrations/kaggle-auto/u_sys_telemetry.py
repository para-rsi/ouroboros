"""Collect the per-run summary used by diagnosis, audits, and the watchdog."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any

if __package__:
    from .u_sys_runtime import _inspect_director_failures, _inspect_gpu_activity, _inspect_native_efficiency, _safe_load_json
else:
    from u_sys_runtime import _inspect_director_failures, _inspect_gpu_activity, _inspect_native_efficiency, _safe_load_json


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


def _safe_file_sha256(path: str | Path | None) -> str | None:
    if not path:
        return None
    try:
        p = Path(path)
        if not p.is_file():
            return None
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _infer_competition_and_run_name(run_root: Path, cfg: dict[str, Any], mid_competition: Any) -> tuple[str, str, str]:
    """Infer canonical competition ID, platform ('darvin'|'kaggle'), and readable run_name."""
    inferred = ""
    try:
        if __package__:
            from .plugins import u_runner as _u_runner
        else:
            from plugins import u_runner as _u_runner
        inferred = _u_runner._infer_run_competition(run_root) or ""
    except Exception:
        inferred = ""
    competition = str(
        mid_competition
        or inferred
        or cfg.get("competition")
        or (cfg.get("mid_submissions") or {}).get("competition")
        or run_root.name
    )
    platform = "darvin" if competition.lower().startswith("darvin-") else "kaggle"
    run_name = run_root.name
    if (
        run_root.name == "launch"
        and run_root.parent.name
        and ((run_root.parent / "DARVIN_CASE.json").is_file() or (run_root.parent / "ROUND.json").is_file())
    ):
        run_name = run_root.parent.name
    return competition, platform, run_name


def _load_darvin_round_doc(run_root: Path) -> dict[str, Any]:
    for cand in (run_root / "ROUND.json", run_root.parent / "ROUND.json"):
        doc = _safe_load_json(cand)
        if isinstance(doc, dict):
            return doc
    return {}


def _extract_darvin_reference_scores(run_root: Path, cfg: dict[str, Any]) -> tuple[float | None, float | None]:
    """Extract (t0_dev_score, runnable_parent_dev_score) from ROUND.json or T0_REFERENCE.json."""
    t0_ref: float | None = None
    parent_ref: float | None = None

    round_doc = _load_darvin_round_doc(run_root)
    if round_doc:
        for k in ("t0_dev_score", "t0_reference_score", "t0_reference"):
            if isinstance(round_doc.get(k), (int, float)):
                t0_ref = float(round_doc[k])
                break
        for k in ("runnable_parent_dev_score", "parent_dev_score", "baseline_dev_score", "startpoint_dev_score"):
            if isinstance(round_doc.get(k), (int, float)):
                parent_ref = float(round_doc[k])
                break
        sl = round_doc.get("startpoint_lineage")
        if isinstance(sl, dict):
            rp = sl.get("runnable_code_parent")
            if parent_ref is None and isinstance(rp, dict) and isinstance(rp.get("dev_score"), (int, float)):
                parent_ref = float(rp["dev_score"])
            ha = sl.get("historical_anchor")
            if t0_ref is None and isinstance(ha, dict) and isinstance(ha.get("dev_score"), (int, float)):
                t0_ref = float(ha["dev_score"])
        # Generic neutral text fallback in ROUND.json rules/question/hypothesis
        if t0_ref is None or parent_ref is None:
            chunks: list[str] = []
            for k in ("question", "hypothesis"):
                if isinstance(round_doc.get(k), str):
                    chunks.append(round_doc[k])
            if isinstance(round_doc.get("rules"), list):
                chunks.extend(str(r) for r in round_doc["rules"] if isinstance(r, str))
            blob = "\n".join(chunks)
            if t0_ref is None:
                m_t0 = re.search(r"T0_REFERENCE\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)", blob)
                if m_t0:
                    try:
                        t0_ref = float(m_t0.group(1))
                    except ValueError:
                        pass
            if parent_ref is None:
                m_par = re.search(
                    r"(?:已知基线|起点基线|startpoint baseline|runnable[_ ]parent[_ ]dev)\s*(?:为|[:=])?\s*([0-9]+(?:\.[0-9]+)?)",
                    blob,
                    re.I,
                )
                if m_par:
                    try:
                        parent_ref = float(m_par.group(1))
                    except ValueError:
                        pass

    if t0_ref is None:
        ref_candidates: list[Path] = []
        eval_cmd = (cfg.get("evaluation") or {}).get("command") or []
        if isinstance(eval_cmd, list):
            for idx, tok in enumerate(eval_cmd):
                if tok == "--reference" and idx + 1 < len(eval_cmd):
                    ref_candidates.append(Path(str(eval_cmd[idx + 1])))
        ref_candidates.extend([
            run_root / "host-only" / "T0_REFERENCE.json",
            run_root.parent / "host-only" / "T0_REFERENCE.json",
        ])
        for rp in ref_candidates:
            if not rp.is_file():
                continue
            rdoc = _safe_load_json(rp)
            if isinstance(rdoc, dict):
                for k in ("t0_dev_score", "case_mean_score", "dev_score", "score", "value"):
                    if isinstance(rdoc.get(k), (int, float)):
                        t0_ref = float(rdoc[k])
                        break
                if t0_ref is None:
                    ev_exp = (cfg.get("evaluation") or {}).get("expected") or {}
                    if isinstance(ev_exp, dict) and str(ev_exp.get("mode") or "").lower() == "gsb_pairwise":
                        t0_ref = 0.5
                if t0_ref is not None:
                    break
    return t0_ref, parent_ref


def _load_startpoint_lineage(run_dir: Path, cfg: dict[str, Any]) -> dict[str, Any] | None:
    lineage: dict[str, Any] = {}
    for fp in (
        run_dir / "inputs" / "manifest.json",
        run_dir / "inputs" / "startpoint" / "STARTPOINT_MANIFEST.json",
        run_dir / "inputs" / "STARTPOINT_MANIFEST.json",
        run_dir.parent / "STARTPOINT_MANIFEST.json",
        run_dir / "inputs" / "STARTPOINT.json",
    ):
        doc = _safe_load_json(fp)
        if isinstance(doc, dict):
            src = doc.get("startpoint_lineage") if isinstance(doc.get("startpoint_lineage"), dict) else doc
            for k in ("historical_anchor", "runnable_code_parent", "replay_gap", "eligibility_note"):
                if k in src and src[k] is not None and k not in lineage:
                    lineage[k] = src[k]
    for cfg_src in (cfg.get("startpoint_lineage"), (cfg.get("task") or {}).get("startpoint_lineage")):
        if isinstance(cfg_src, dict):
            for k in ("historical_anchor", "runnable_code_parent", "replay_gap", "eligibility_note"):
                if k in cfg_src and cfg_src[k] is not None:
                    lineage[k] = cfg_src[k]
    return lineage or None


def inspect_single_run(run_root: Path) -> dict[str, Any]:
    run_root = Path(run_root).resolve()
    run_dir = run_root / "run"
    state = _safe_load_json(run_dir / "STATE.json") or {}
    cost = _safe_load_json(run_dir / "COST.json") or {}
    cfg = _safe_load_json(run_root / "run-meta" / "CONFIG.json") or _safe_load_json(run_dir / "CONFIG.json") or {}

    stderr_p = run_root / "director.stderr.log"
    stderr_bytes = stderr_p.stat().st_size if stderr_p.exists() else 0
    stderr_tail = stderr_p.read_text(encoding="utf-8", errors="replace")[-600:] if stderr_bytes > 0 else ""

    director_native_failures = _inspect_director_failures(run_dir)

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

    first_event_epoch, last_event_epoch, events = _inspect_events(run_dir)

    # Count byte-identical [NO-OP] and valid candidates from STATE.json
    # Exclude t0-baseline/startpoint and deduplicate by task_id for valid_candidate_rate (never >100%).
    cands = state.get("candidates") if isinstance(state.get("candidates"), list) else []
    tasks_map = state.get("tasks") if isinstance(state.get("tasks"), dict) else {}
    seen_shas: dict[str, str] = {}
    noop_count = 0
    valid_candidate_count = 0
    executor_valid_candidate_count = 0
    valid_task_ids: set[str] = set()
    non_t0_candidate_task_ids: set[str] = set()
    for rec in cands:
        if not isinstance(rec, dict):
            continue
        rtid = str(rec.get("task_id") or "")
        rcid = str(rec.get("id") or "")
        is_baseline = (
            rec.get("source") in ("startpoint", "host_qualified_startpoint")
            or rtid in ("t0-baseline", "startpoint")
            or rcid == "t0-baseline"
        )
        if not is_baseline and rtid:
            non_t0_candidate_task_ids.add(rtid)
        ret_c = rec.get("return") if isinstance(rec.get("return"), dict) else {}
        dv = ret_c.get("delivery_validation")
        is_valid_cand = (dv.get("valid") is True) if isinstance(dv, dict) else (ret_c.get("status") == "completed")
        if is_valid_cand:
            valid_candidate_count += 1
            if not is_baseline and rtid:
                valid_task_ids.add(rtid)
                if rtid in tasks_map:
                    executor_valid_candidate_count += 1
        sha = rec.get("candidate_sha256")
        if sha:
            if sha in seen_shas:
                noop_count += 1
            else:
                seen_shas[sha] = str(rec.get("id") or "")
    valid_task_count = len(valid_task_ids)
    eff_stats = _inspect_native_efficiency(run_dir)
    total_dispatches = events["total_dispatches"]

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

    # Infer platform early so Darvin-only native workspace scan branches do not alter Kaggle F-06 denominator.
    _early_mid_comp = (_safe_load_json(run_dir / "control" / "MID_LEDGER.json") or {}).get("competition")
    _, _early_platform, _ = _infer_competition_and_run_name(run_root, cfg, _early_mid_comp)

    # Workspaces: check all local + remote workspace roots (deduplicated by resolved path!);
    # Darvin-only native task workspace scan branches are strictly scoped to platform == "darvin".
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
    if _early_platform == "darvin":
        tasks_dir = run_dir / "tasks"
        if tasks_dir.is_dir():
            for td in sorted(tasks_dir.iterdir()):
                ws_p = td / "workspace"
                if ws_p.is_dir():
                    rp = ws_p.resolve()
                    if rp not in seen_ws:
                        seen_ws.add(rp)
                        workspaces.append(ws_p)
        for _, t_obj in task_pairs:
            ws_raw = t_obj.get("workspace")
            if isinstance(ws_raw, str) and ws_raw.strip():
                ws_p = Path(ws_raw.strip())
                if ws_p.is_dir():
                    rp = ws_p.resolve()
                    if rp not in seen_ws:
                        seen_ws.add(rp)
                        workspaces.append(ws_p)
    assets = _inspect_assets(run_dir, workspaces)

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

    gpu = _inspect_gpu_activity(run_root, run_dir, gpu_budget, workspaces, seen_ws)

    delivery = _inspect_delivery(run_dir, cands)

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
    now_ep = time.time()
    start_ep_run = cfg.get("started_epoch") or first_event_epoch
    end_ep_run = (
        cost.get("closed_epoch")
        or (last_event_epoch if state.get("status") not in ("running", "active", None) else now_ep)
    )
    mid_competition, now_ep, mid = _inspect_mid(run_dir, state, cfg, sign, start_ep_run=start_ep_run, end_ep_run=end_ep_run)
    competition, platform, run_name = _infer_competition_and_run_name(run_root, cfg, mid_competition)
    sp_lineage = _load_startpoint_lineage(run_dir, cfg)
    darvin_t0_ref, darvin_parent_ref = (
        _extract_darvin_reference_scores(run_root, cfg) if platform == "darvin" else (None, None)
    )
    dev = _inspect_dev_scores(
        run_dir,
        cfg,
        cands,
        sign,
        startpoint_lineage=sp_lineage,
        fallback_t0_dev=darvin_t0_ref,
        fallback_parent_dev=darvin_parent_ref,
        platform=platform,
    )
    selection_audit_info = _inspect_selection_quality(run_dir, state, cfg, cands, mid, dev, sign)

    elapsed_minutes = (
        round(max(0.0, float(end_ep_run) - float(start_ep_run)) / 60.0, 1)
        if isinstance(start_ep_run, (int, float)) and isinstance(end_ep_run, (int, float))
        else None
    )
    deadline_ep_cfg = (cfg.get("budget") or {}).get("deadline_epoch")
    budget_wall_minutes = (
        round(max(0.0, float(deadline_ep_cfg) - float(start_ep_run)) / 60.0, 1)
        if isinstance(deadline_ep_cfg, (int, float))
        and isinstance(start_ep_run, (int, float))
        and float(deadline_ep_cfg) > float(start_ep_run)
        else None
    )
    gpu_zero_used_elapsed_min = (
        elapsed_minutes
        if (float(gpu_budget) > 0 and gpu_used <= 0.0 and elapsed_minutes is not None and elapsed_minutes >= 25.0)
        else None
    )
    cost_closed_epoch_set = cost.get("closed_epoch") is not None

    return {
        "run_name": run_name,
        "run_root": str(run_root),
        "competition": competition,
        "platform": platform,
        "mode": mode,
        "metric": metric,
        "status": state.get("status"),
        "phase": state.get("phase"),
        "elapsed_minutes": elapsed_minutes,
        "budget_wall_minutes": budget_wall_minutes,
        "cost_closed_epoch_set": cost_closed_epoch_set,
        "model_requests": int(cost.get("model_requests") or 0),
        "stderr_bytes": stderr_bytes,
        "stderr_tail": stderr_tail,
        "director_native_failures": director_native_failures,
        "gpu_budget_seconds": float(gpu_budget),
        "gpu_used_seconds": round(gpu_used, 1),
        "gpu_reserved_seconds": round(gpu_reserved, 1),
        "gpu_zero_used_elapsed_min": gpu_zero_used_elapsed_min,
        **gpu,
        **delivery,
        "merge_tasks": merge_tasks,
        "merge_task_share": merge_task_share,
        "session_rotated_count": events["session_rotated_count"],
        "orientation_bytes": orientation_bytes,
        "duplicate_briefs": duplicate_briefs,
        **mid,
        **dev,
        **selection_audit_info,
        "startpoint_lineage": sp_lineage,
        "executor_request_count": exec_reqs_total,
        "frontier_request_count": exec_reqs_frontier,
        "frontier_request_share": frontier_request_share,
        "task_status_counts": dict(task_status_counts),
        "refuted_tasks": refuted_tasks,
        "refuted_count": len(refuted_tasks),
        "failed_or_blocked_tasks": failed_or_blocked_tasks,
        "total_dispatches": events["total_dispatches"],
        "total_returns": events["total_returns"],
        "output_length_count": events["output_length_count"],
        "output_length_rate": events["output_length_rate"],
        "allocation_deadline_count": events["allocation_deadline_count"],
        "deanchor_count": events["deanchor_count"],
        "deanchor_rate": events["deanchor_rate"],
        "noop_count": noop_count,
        "noop_rate": round(noop_count / len(cands), 4) if cands else 0.0,
        "candidate_count": len(cands),
        "valid_candidate_count": valid_candidate_count,
        "valid_task_count": valid_task_count,
        "executor_valid_candidate_count": executor_valid_candidate_count,
        "valid_candidate_rate": (
            round(min(1.0, valid_task_count / total_dispatches), 4)
            if total_dispatches
            else (round(min(1.0, valid_task_count / len(non_t0_candidate_task_ids)), 4) if non_t0_candidate_task_ids else 0.0)
        ),
        "decision_rejected_count": events["decision_rejected_count"],
        "returns_per_task_median": events["returns_per_task_median"],
        "task_wall_median_min": events["task_wall_median_min"],
        **eff_stats,
        "worker_model": worker_model,
        "director_model": director_model,
        "frontier_model": frt_model,
        "tiers_collapsed": tiers_collapsed,
        "max_output_tokens": max_output_tokens,
        "zoo_family_count": events["zoo_family_count"],
        "zoo_hot_resumes": events["zoo_hot_resumes"],
        "workspace_count": len(workspaces),
        **assets,
    }


def _inspect_events(run_dir: Path):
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
    return first_event_epoch, last_event_epoch, {
        "total_dispatches": total_dispatches,
        "total_returns": total_returns,
        "output_length_count": output_length_count,
        "output_length_rate": round(output_length_count / total_returns, 4) if total_returns else 0.0,
        "allocation_deadline_count": allocation_deadline_count,
        "deanchor_count": deanchor_count,
        "deanchor_rate": round(deanchor_count / total_dispatches, 4) if total_dispatches else 0.0,
        "decision_rejected_count": decision_rejected_count,
        "returns_per_task_median": returns_per_task_median,
        "task_wall_median_min": task_wall_median_min,
        "session_rotated_count": session_rotated_count,
        "zoo_family_count": zoo_family_count,
        "zoo_hot_resumes": zoo_dispatches,
    }


def _inspect_assets(run_dir: Path, workspaces: list[Path]) -> dict[str, Any]:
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
    return {
        "p_expects_error_anatomy": p_expects_error_anatomy,
        "error_anatomy_count": error_anatomy_count,
        "asset_stats": dict(asset_stats),
        "asset_issues": asset_issues,
        "hf_unfiltered": hf_unfiltered,
        "runtime_gap_hits": runtime_gap_hits,
    }


def _inspect_delivery(run_dir: Path, cands: list) -> dict[str, Any]:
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
    return {
        "refuted_unscored_candidates": refuted_unscored_candidates,
        "interrupted_selection_dropped": interrupted_selection_dropped,
        "valid_delivery_candidates": valid_delivery_candidates,
        "delivery_contract_errors": delivery_contract_errors,
        "delivery_invalid_count": delivery_invalid_count,
    }


def _inspect_mid(run_dir: Path, state: dict, cfg: dict, sign: float, *, start_ep_run: float | None = None, end_ep_run: float | None = None):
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
    mid_cfg = cfg.get("mid_submissions") if isinstance(cfg.get("mid_submissions"), dict) else {}
    mid_enabled = bool(mid_cfg.get("enabled"))
    mid_is_kernels_only = bool(
        mid_quota.get("is_kernels_only")
        or mid_ledger.get("is_kernels_only")
        or mid_cfg.get("is_kernels_only")
    )
    queue_stall_s = float(mid_cfg.get("queue_stall_seconds") or 2700.0)
    kernels_stall_s = float(mid_cfg.get("kernels_stall_seconds") or 21600.0)
    kernels_slow_s = float(mid_cfg.get("kernels_slow_infer_seconds") or 2700.0)
    direct_stall_s = float(mid_cfg.get("direct_score_stall_seconds") or 3300.0)
    late_window_frac = float(mid_cfg.get("late_window_fraction") or 0.50)
    mid_quota_status = str(mid_quota.get("status") or ("disabled" if not mid_enabled else "unknown"))
    mid_quota_reason = str(mid_quota.get("reason") or "")
    now_ep = time.time()
    mid_scored_count = 0
    mid_pending_count = 0
    mid_failed_count = 0
    mid_stalled_items: list[dict[str, Any]] = []
    mid_slow_infer_items: list[dict[str, Any]] = []
    mid_pending_items: list[dict[str, Any]] = []
    mid_failed_items: list[dict[str, Any]] = []
    t0_public_score = (cfg.get("mid_submissions") or {}).get("t0_public_score")
    public_sota_score = (cfg.get("mid_submissions") or {}).get("public_sota_score")
    mid_scores_vals: list[float] = []
    scored_mid_candidates: set[str] = set()
    scored_mid_fingerprints: set[str] = set()
    scored_mid_by_fp: dict[str, float] = {}
    first_non_t0_mid_epoch: float | None = None
    for k_item, item in mid_items.items():
        if not isinstance(item, dict):
            continue
        ph = str(item.get("phase") or "")
        created_ep = item.get("created_epoch")
        if item.get("task_id") != "t0-baseline" and isinstance(created_ep, (int, float)):
            if first_non_t0_mid_epoch is None or float(created_ep) < first_non_t0_mid_epoch:
                first_non_t0_mid_epoch = float(created_ep)
        if ph == "scored" and item.get("public_score") is not None:
            mid_scored_count += 1
            sc = float(item["public_score"])
            for mk in (item.get("candidate_record_id"), item.get("candidate"), k_item):
                if isinstance(mk, str) and mk.strip():
                    scored_mid_candidates.add(mk.strip())
                    scored_mid_candidates.add(mk.strip().replace("-", ":"))
            fp = str(item.get("bundle_fingerprint") or "").strip().lower()
            if fp:
                scored_mid_fingerprints.add(fp)
                scored_mid_fingerprints.add(fp[:16])
                prev_fp_sc = scored_mid_by_fp.get(fp)
                if prev_fp_sc is None or sign * sc > sign * prev_fp_sc:
                    scored_mid_by_fp[fp] = sc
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
            ref_ep = float(end_ep_run) if isinstance(end_ep_run, (int, float)) else now_ep
            wait_m_close = round(max(0.0, ref_ep - float(entered)) / 60.0, 1) if isinstance(entered, (int, float)) else None
            mid_pending_items.append({
                "key": k_item,
                "phase": ph,
                "wait_min_at_close": wait_m_close,
                "ref": item.get("submission_ref"),
            })
            if isinstance(entered, (int, float)):
                age_s = max(0.0, now_ep - float(entered))
                wait_m = round(age_s / 60.0, 1)
                item_ko = bool(item.get("is_kernels_only") or mid_is_kernels_only)
                rec = {"key": k_item, "phase": ph, "wait_min": wait_m, "ref": item.get("submission_ref")}
                if ph in ("queued", "pending", "dedup_wait"):
                    if age_s > queue_stall_s:
                        mid_stalled_items.append(rec)
                elif ph in ("dataset_push", "dataset_wait", "kernel_push", "submit_pending"):
                    if age_s > queue_stall_s:
                        mid_stalled_items.append(rec)
                elif item_ko:
                    # Kernels-only remote execution runs longer than direct-file scoring.
                    if age_s > kernels_stall_s:
                        mid_stalled_items.append(rec)
                    elif age_s > kernels_slow_s:
                        mid_slow_infer_items.append(rec)
                else:
                    # Non-kernels direct-file scoring evaluators use a configurable stall threshold.
                    if age_s > direct_stall_s:
                        mid_stalled_items.append(rec)
        elif ph in ("failed", "rejected", "error") or (isinstance(item.get("delivery_check"), dict) and item["delivery_check"].get("valid") is False):
            mid_failed_count += 1
            mid_failed_items.append({"key": k_item, "phase": ph, "reason": str(item.get("error") or item.get("submission_status") or "")[:160]})
    best_mid_public_score = max(mid_scores_vals, key=lambda x: sign * x) if mid_scores_vals else None
    first_mid_elapsed_min = None
    first_mid_elapsed_fraction = None
    if isinstance(first_non_t0_mid_epoch, (int, float)) and isinstance(start_ep_run, (int, float)):
        first_mid_elapsed_min = round(max(0.0, first_non_t0_mid_epoch - float(start_ep_run)) / 60.0, 1)
        if isinstance(end_ep_run, (int, float)) and float(end_ep_run) > float(start_ep_run):
            first_mid_elapsed_fraction = round(
                max(0.0, first_non_t0_mid_epoch - float(start_ep_run)) / (float(end_ep_run) - float(start_ep_run)),
                4,
            )
    return mid_ledger.get("competition"), now_ep, {
        "mid_enabled": mid_enabled,
        "mid_is_kernels_only": mid_is_kernels_only,
        "mid_quota_status": mid_quota_status,
        "mid_quota_reason": mid_quota_reason,
        "mid_scored_count": mid_scored_count,
        "non_t0_mid_scored_count": len(mid_scores_vals),
        "mid_late_window_fraction": late_window_frac,
        "mid_pending_count": mid_pending_count,
        "mid_pending_items": mid_pending_items,
        "mid_failed_count": mid_failed_count,
        "mid_stalled_items": mid_stalled_items,
        "mid_slow_infer_items": mid_slow_infer_items,
        "mid_failed_items": mid_failed_items,
        "t0_public_score": float(t0_public_score) if isinstance(t0_public_score, (int, float)) else None,
        "public_sota_score": float(public_sota_score) if isinstance(public_sota_score, (int, float)) else None,
        "best_mid_public_score": best_mid_public_score,
        "scored_mid_candidates": sorted(scored_mid_candidates),
        "scored_mid_fingerprints": sorted(scored_mid_fingerprints),
        "scored_mid_by_fp": scored_mid_by_fp,
        "first_mid_elapsed_min": first_mid_elapsed_min,
        "first_mid_elapsed_fraction": first_mid_elapsed_fraction,
    }


def _inspect_dev_scores(
    run_dir: Path,
    cfg: dict,
    cands: list,
    sign: float,
    *,
    startpoint_lineage: dict[str, Any] | None = None,
    fallback_t0_dev: float | None = None,
    fallback_parent_dev: float | None = None,
    platform: str = "kaggle",
) -> dict[str, Any]:
    # Best local dev score across verified candidates (plus t0 dev baseline & artifact path for stranded-winner checks)
    best_dev_score: float | None = None
    best_dev_candidate: str | None = None
    best_dev_artifact_path: str | None = None
    best_dev_candidate_sha256: str | None = None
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
        if val is None and isinstance((ret_c.get("evaluation") or {}).get("results"), dict):
            metric_k = (cfg.get("evaluation") or {}).get("metric") or (cfg.get("selection") or {}).get("metric")
            if metric_k:
                rv = ret_c["evaluation"]["results"].get(metric_k)
                if isinstance(rv, (int, float)) and ret_c["evaluation"]["results"].get("valid") is not False:
                    val = float(rv)
        cid_str = str(rec.get("id") or rec.get("task_id") or "")
        if val is not None:
            if cid_str == "t0-baseline" or rec.get("task_id") == "t0-baseline" or rec.get("source") == "host_qualified_startpoint":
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
                best_dev_candidate_sha256 = (
                    (rec.get("delivery_identity") or {}).get("sha256")
                    if isinstance(rec.get("delivery_identity"), dict)
                    else None
                ) or rec.get("candidate_sha256")
    if t0_dev_score is None:
        thresh_ref = ((cfg.get("task") or {}).get("metrics") or {}).get("threshold_reference")
        if isinstance(thresh_ref, (int, float)):
            t0_dev_score = float(thresh_ref)
    if platform == "darvin":
        if t0_dev_score is None and isinstance(startpoint_lineage, dict):
            hist = startpoint_lineage.get("historical_anchor")
            if isinstance(hist, dict) and isinstance(hist.get("dev_score"), (int, float)):
                t0_dev_score = float(hist["dev_score"])
        if t0_dev_score is None and isinstance(fallback_t0_dev, (int, float)):
            t0_dev_score = float(fallback_t0_dev)
        if t0_dev_score is None and isinstance(startpoint_lineage, dict):
            rp_ref = startpoint_lineage.get("runnable_code_parent")
            if isinstance(rp_ref, dict) and isinstance(rp_ref.get("dev_score"), (int, float)):
                t0_dev_score = float(rp_ref["dev_score"])
    else:
        # Kaggle preserves original precedence: runnable_code_parent before historical_anchor.
        if t0_dev_score is None and isinstance(startpoint_lineage, dict):
            rp_ref = startpoint_lineage.get("runnable_code_parent")
            if isinstance(rp_ref, dict) and isinstance(rp_ref.get("dev_score"), (int, float)):
                t0_dev_score = float(rp_ref["dev_score"])
        if t0_dev_score is None and isinstance(startpoint_lineage, dict):
            hist = startpoint_lineage.get("historical_anchor")
            if isinstance(hist, dict) and isinstance(hist.get("dev_score"), (int, float)):
                t0_dev_score = float(hist["dev_score"])
        if t0_dev_score is None and isinstance(fallback_t0_dev, (int, float)):
            t0_dev_score = float(fallback_t0_dev)
    if best_dev_candidate and not best_dev_artifact_path:
        c_slug = best_dev_candidate.replace(":", "-")
        cand_dir = run_dir / "candidates" / c_slug
        if cand_dir.is_dir():
            for fname in ("submission.zip", "submission.csv", "delivery-submission.zip", "delivery-submission.csv"):
                if (cand_dir / fname).is_file():
                    best_dev_artifact_path = str(cand_dir / fname)
                    break
    best_dev_artifact_sha256 = _safe_file_sha256(best_dev_artifact_path) or (
        str(best_dev_candidate_sha256).lower() if best_dev_candidate_sha256 else None
    )
    runnable_parent_dev = None
    if isinstance(startpoint_lineage, dict):
        rp = startpoint_lineage.get("runnable_code_parent")
        if isinstance(rp, dict) and isinstance(rp.get("dev_score"), (int, float)):
            runnable_parent_dev = float(rp["dev_score"])
    if runnable_parent_dev is None and isinstance(fallback_parent_dev, (int, float)):
        runnable_parent_dev = float(fallback_parent_dev)
    best_non_t0_dev = max(non_t0_dev_scores, key=lambda x: sign * x) if non_t0_dev_scores else None
    return {
        "t0_dev_score": t0_dev_score,
        "runnable_parent_dev_score": runnable_parent_dev,
        "best_dev_score": best_dev_score,
        "best_non_t0_dev_score": best_non_t0_dev,
        "best_dev_candidate": best_dev_candidate,
        "best_dev_artifact_path": best_dev_artifact_path,
        "best_dev_artifact_sha256": best_dev_artifact_sha256,
        "non_t0_dev_score_count": len(non_t0_dev_scores),
        "non_t0_dev_score_min": min(non_t0_dev_scores) if non_t0_dev_scores else None,
        "non_t0_dev_score_max": max(non_t0_dev_scores) if non_t0_dev_scores else None,
    }


def _inspect_selection_quality(
    run_dir: Path,
    state: dict[str, Any],
    cfg: dict[str, Any],
    cands: list[Any],
    mid: dict[str, Any],
    dev: dict[str, Any],
    sign: float,
) -> dict[str, Any]:
    """Compare RESULT.selection against all delivery-valid scored candidates to detect selection regressions."""
    result_doc = _safe_load_json(run_dir / "RESULT.json") or {}
    sel = result_doc.get("selection") if isinstance(result_doc.get("selection"), dict) else state.get("selection")
    sel_cid = None
    sel_tid = None
    sel_pub = None
    sel_dev = None
    if isinstance(sel, dict):
        sel_tid = str(sel.get("task_id") or "") or None
        sel_cid = str(sel.get("candidate_id") or sel_tid or "") or None
        if sel_tid == "t0-baseline" or sel_cid == "t0-baseline":
            sel_pub = mid.get("t0_public_score")
            sel_dev = dev.get("t0_dev_score")
        else:
            ev_res = ((sel.get("evaluation") or {}).get("results") or {}) if isinstance(sel.get("evaluation"), dict) else {}
            metric_k = (cfg.get("evaluation") or {}).get("metric") or (cfg.get("selection") or {}).get("metric")
            if metric_k and isinstance(ev_res.get(metric_k), (int, float)):
                sel_dev = float(ev_res[metric_k])
            sel_sha = str(sel.get("scored_sha256") or "").lower()
            if not sel_sha:
                sel_sha = _safe_file_sha256(sel.get("delivery_source") or sel.get("path")) or ""
            if sel_sha and sel_sha in (mid.get("scored_mid_by_fp") or {}):
                sel_pub = float(mid["scored_mid_by_fp"][sel_sha])

    # Check if any delivery-valid candidate strictly beats the selected candidate on verified LB (or same-protocol dev).
    best_valid_lb = mid.get("t0_public_score")
    best_valid_lb_cand = "t0-baseline" if best_valid_lb is not None else None
    scored_by_fp = mid.get("scored_mid_by_fp") or {}
    mid_ledger = _safe_load_json(run_dir / "control" / "MID_LEDGER.json") or {}
    mid_items = (mid_ledger.get("items") or {}) if isinstance(mid_ledger.get("items"), dict) else {}
    scored_by_key: dict[str, float] = {}
    for k_item, item in mid_items.items():
        if isinstance(item, dict) and item.get("phase") == "scored" and isinstance(item.get("public_score"), (int, float)):
            sc = float(item["public_score"])
            for mk in (item.get("candidate_record_id"), item.get("candidate"), k_item):
                if isinstance(mk, str) and mk.strip():
                    scored_by_key[mk.strip()] = sc

    for rec in cands:
        if not isinstance(rec, dict):
            continue
        ret_c = rec.get("return") if isinstance(rec.get("return"), dict) else {}
        dv = ret_c.get("delivery_validation")
        if isinstance(dv, dict) and dv.get("valid") is not True:
            continue
        cid = str(rec.get("id") or rec.get("task_id") or "")
        tid = str(rec.get("task_id") or "")
        cand_obj = ret_c.get("candidate") if isinstance(ret_c.get("candidate"), dict) else {}
        cand_sha = (
            (rec.get("delivery_identity") or {}).get("sha256")
            if isinstance(rec.get("delivery_identity"), dict)
            else None
        ) or _safe_file_sha256(cand_obj.get("delivery_path") or cand_obj.get("path"))
        pub_v = None
        if cand_sha and cand_sha.lower() in scored_by_fp:
            pub_v = float(scored_by_fp[cand_sha.lower()])
        elif cid in scored_by_key:
            pub_v = float(scored_by_key[cid])
        elif cid.replace(":", "-") in scored_by_key:
            pub_v = float(scored_by_key[cid.replace(":", "-")])
        if pub_v is not None:
            if best_valid_lb is None or sign * (pub_v - float(best_valid_lb)) > 1e-12:
                best_valid_lb = pub_v
                best_valid_lb_cand = cid or tid

    selection_regression = None
    if sel_cid and best_valid_lb is not None and sel_pub is not None:
        if sign * (float(best_valid_lb) - float(sel_pub)) > 1e-9:
            selection_regression = {
                "dimension": "public_lb",
                "selected_candidate": sel_cid,
                "selected_score": float(sel_pub),
                "better_candidate": best_valid_lb_cand,
                "better_score": float(best_valid_lb),
                "loss": round(sign * (float(best_valid_lb) - float(sel_pub)), 6),
            }
    elif sel_cid and best_valid_lb is not None and sel_pub is None:
        selection_regression = {
            "dimension": "public_lb",
            "selected_candidate": sel_cid,
            "selected_score": None,
            "better_candidate": best_valid_lb_cand,
            "better_score": float(best_valid_lb),
            "loss": None,
        }
    elif (
        sel_cid
        and sel_pub is None
        and best_valid_lb is None
        and sel_dev is not None
        and isinstance(dev.get("best_dev_score"), (int, float))
        and sign * (float(dev["best_dev_score"]) - float(sel_dev)) > 1e-9
    ):
        selection_regression = {
            "dimension": "local_dev",
            "selected_candidate": sel_cid,
            "selected_score": float(sel_dev),
            "better_candidate": dev.get("best_dev_candidate"),
            "better_score": float(dev["best_dev_score"]),
            "loss": round(sign * (float(dev["best_dev_score"]) - float(sel_dev)), 6),
        }

    return {
        "selected_candidate_id": sel_cid,
        "selected_public_score": sel_pub,
        "selected_dev_score": sel_dev,
        "best_valid_public_score": best_valid_lb,
        "best_valid_public_candidate": best_valid_lb_cand,
        "selection_regression": selection_regression,
    }
