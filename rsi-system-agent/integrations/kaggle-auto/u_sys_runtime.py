"""Read runtime evidence from native turns, GPU jobs, and the scheduler."""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import re
import time
from typing import Any


def _safe_load_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None


_GPU_SCHED_ERR_RE = re.compile(r"(FileExistsError|queued_workspace_busy|queued_no_card|deadline_exceeded)", re.I)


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


def _inspect_director_failures(run_dir: Path) -> list[dict[str, Any]]:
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
    return director_native_failures


def _inspect_gpu_activity(run_root, run_dir, gpu_budget, workspaces, seen_ws):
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
    return {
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
