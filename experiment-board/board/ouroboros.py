"""Gen 2 run discovery/parsing, Darvin & RSI-Research lines, GPU leases, delivery guard, and bundle inspector."""

from __future__ import annotations

import contextlib
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from board.config import (
    as_dict, finite_float, is_within_root, read_json_dict_tolerant,
    read_regular_json_dict, resolve_default_skills_dir, safe_int,
)

GEN2_SCHEMA, HEARTBEAT_STALE_SECONDS = "gen2-thin-board-v1", 180.0
MAX_NOTES_BYTES, MAX_BUNDLE_FILE_BYTES = 128 * 1024, 256 * 1024
GEN2_ACTIVE_PHASES = _ACTIVE_PHASES = frozenset({"booting", "research", "running", "submission", "sealing", "closeout", "active"})
GEN2_TERMINAL_PHASES = _TERMINAL_PHASES = frozenset({"sealed", "completed", "done", "exited", "expired", "stopped", "aborted", "failed"})
_FORBIDDEN_NAMES = frozenset({".env", "kaggle.json", "access_token", "api-key", "pool.json", "secrets.json", "credentials.json"})
_READABLE_EXTS = frozenset({".md", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".py", ".sh", ".toml", ".cfg", ".ini", ".csv", ".log"})
_HEADING_RE, _RUN_ID_RE = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.M), re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,199}$")


def classify_gen2_line(run_id: Optional[str] = None, *, task: Optional[str] = None, competition: Optional[str] = None, run_dir: Optional[Path] = None, manifest: Optional[Dict[str, Any]] = None, explicit_line: Optional[str] = None) -> str:
    if (ln := str(explicit_line or (manifest or {}).get("line") or "").strip().lower()) in ("kaggle", "darvin", "rsi_research", "bench"):
        return ln
    toks = " ".join(str(x or "").lower() for x in (task, competition, run_id, str(run_dir or "")))
    return "darvin" if ("darvin" in toks or any(k in toks for k in ("word_329", "word329", "ppt322", "obstacle270", "action314", "asr277", "face255", "vop294"))) else ("rsi_research" if ("rsi-research" in toks or "mlebench" in toks) else "kaggle")


def _pid_alive(pid: Any) -> Optional[bool]:
    if (p := safe_int(pid)) is None or p <= 1:
        return None
    try:
        os.kill(p, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def _read_flock_writes(path: Path = Path("/proc/locks")) -> Optional[Set[Tuple[int, int, int]]]:
    with contextlib.suppress(OSError, ValueError):
        return {(int(a, 16), int(b, 16), int(ino)) for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if len(ps := ln.split()) >= 6 and ps[1] == "FLOCK" and ps[3] == "WRITE" and ":" in ps[5] for a, b, ino in [ps[5].split(":", 2)]}
    return None


def _writer_lock_held(pdir: Optional[Path], *, held_locks: Optional[Set[Tuple[int, int, int]]] = None) -> Optional[bool]:
    if pdir and held_locks is not None:
        for lp in (pdir / "writer.lock", pdir / "host" / "writer.lock"):
            if lp.is_file():
                with contextlib.suppress(OSError):
                    st = lp.stat()
                    return (os.major(st.st_dev), os.minor(st.st_dev), st.st_ino) in held_locks
    return None


def resolve_gen2_lifecycle(*, summary: Dict[str, Any], live: Dict[str, Any], state: Dict[str, Any], private_dir: Optional[Path] = None, now: Optional[float] = None, updated_at: Any = None, held_locks: Optional[Set[Tuple[int, int, int]]] = None) -> Dict[str, Any]:
    now_f = float(now if now is not None else time.time())
    lp, bp, rp = str(live.get("phase") or "").strip(), str(summary.get("phase") or "").strip(), str(state.get("phase") or "").strip()
    lts, bts = live.get("updated_at"), summary.get("heartbeat")
    b_newer = finite_float(bts) is not None and (finite_float(lts) is None or float(bts) > float(lts))
    phase = rp if (rp.lower() == "sealed" and (bp.lower() == "sealed" or not lp or lp.lower() in _ACTIVE_PHASES)) else (bp if (bp.lower() in _TERMINAL_PHASES and (rp.lower() in _TERMINAL_PHASES or b_newer)) else (rp if ((rp.lower() in _TERMINAL_PHASES and state.get("writer_exited_at") is not None) or rp.lower() == "fault") else (lp or bp or rp or "unknown")))
    pl, last_err = phase.lower(), str(live.get("last_error") if "last_error" in live else (summary.get("last_error") or state.get("last_error") or "")).strip() or None
    box_stopped = True if state.get("box_stopped") is True else next((s["box_stopped"] for s in (live, summary, state) if isinstance(s.get("box_stopped"), bool)), None)
    upd = finite_float(updated_at) if updated_at is not None else (finite_float(lts) or finite_float(bts))
    rem, w_exited = finite_float(live.get("remaining_sec") if live.get("remaining_sec") is not None else summary.get("remaining_sec")), state.get("writer_exited_at") or live.get("writer_exited_at")
    gl = as_dict(live.get("gpu_lease") or summary.get("gpu_lease") or (state.get("lease") if pl in _ACTIVE_PHASES else None))
    cpid = gl.get("controller_pid") or state.get("controller_pid") or state.get("host_pid") or live.get("controller_pid") or summary.get("controller_pid")
    l_until = finite_float(gl.get("lease_until") or gl.get("deadline_epoch"))
    r_dl = finite_float(live.get("submission_end") or summary.get("submission_end") or live.get("research_end") or summary.get("research_end")) or ((upd + max(0.0, rem)) if (upd is not None and rem is not None) else None)
    hb_age, stale = ((now_f - upd) if upd is not None else None), False
    if pl == "sealed":
        bad = bool(last_err and last_err != "budget_exhausted")
        eff, lstate, exp_st = ("completed_with_error" if bad else "completed"), "sealed", ("failed" if bad else "completed")
    elif pl in ("completed", "done"):
        eff = lstate = exp_st = "completed"
    elif pl in ("stopped", "aborted"):
        eff, lstate, exp_st = "stopped", "stopped", "cancelled"
    elif pl in ("failed", "expired", "crashed", "exited", "fault"):
        eff, lstate, exp_st = "crashed", "crashed", "failed"
    elif pl in _ACTIVE_PHASES:
        pid_ok, w_ok, stale = _pid_alive(cpid), _writer_lock_held(private_dir, held_locks=held_locks), bool(hb_age is not None and hb_age > HEARTBEAT_STALE_SECONDS)
        c_ph, c_rsn = (
            ("exited", "writer exited without sealing") if (w_exited is not None and w_ok is not True) else
            ("exited", f"controller_pid {cpid} exited without sealing") if (pid_ok is False and w_ok is not True) else
            ("exited", "writer.lock not held (controller exited without sealing)") if (w_ok is False) else
            ("expired", "gpu_lease expired without sealing") if (w_ok is not True and l_until is not None and now_f > l_until + 120.0 and hb_age is not None and hb_age > 600.0) else
            ("expired", "run deadline expired without sealing") if (w_ok is not True and pid_ok is not True and r_dl is not None and now_f > r_dl + 120.0 and hb_age is not None and hb_age > 600.0) else (None, None)
        )
        if c_ph:
            phase, eff, lstate, exp_st, rem, last_err = c_ph, "crashed", "crashed", "failed", None, (last_err or c_rsn)
        else:
            eff = lstate = exp_st = "running"
    else:
        eff = lstate = exp_st = "unknown"
    return {"phase": phase, "effective_status": eff, "lifecycle_state": lstate, "experiment_status": exp_st, "holds_gpu_lease": bool(gl and gl.get("active", True)) if eff in ("running", "crashed") and phase != "expired" and box_stopped is not True else False, "box_stopped": box_stopped, "heartbeat_stale": stale, "writer_exited_at": w_exited, "last_error": last_err, "remaining_sec": rem}


def resolve_verified_gen2_private_dir(run_dir: Path, run_id: str, state_dir: Optional[Path]) -> Tuple[Optional[Path], Dict[str, Any]]:
    _ = run_dir
    if state_dir and run_id and (cand := Path(state_dir) / run_id).is_dir() and not cand.is_symlink():
        return cand, (read_regular_json_dict(cand / "RUN.json") or read_regular_json_dict(cand / "STATE.json") or {})
    return None, {}


def _probe_gen2_dir(cur: Path) -> Tuple[bool, Optional[str]]:
    if cur.name.endswith(".meta"):
        return False, None
    found_id, ok = None, False
    for fn in ("RUN_MANIFEST.json", "LIVE_STATUS.json", "BOARD_SUMMARY.json"):
        if (doc := read_regular_json_dict(cur / fn)) is None:
            continue
        rid = str(doc.get("run_id") or "").strip()
        found_id = found_id or (rid or None)
        if str(doc.get("schema") or "").lower().startswith("gen2") or "protocol_version" in doc or (fn == "RUN_MANIFEST.json" and rid and (doc.get("competition") or doc.get("task"))) or (fn != "RUN_MANIFEST.json" and rid and "phase" in doc):
            ok = True
        if ok and found_id:
            return True, found_id
    return ok, found_id


def discover_gen2_run_dirs(roots: Sequence[str], *, state_dir: Optional[Path] = None, max_depth: int = 5) -> List[Tuple[Path, Optional[Path]]]:
    found, smap = {}, {}
    if state_dir and Path(state_dir).is_dir():
        with contextlib.suppress(OSError):
            for e in sorted(Path(state_dir).iterdir()):
                if not e.is_symlink() and e.is_dir() and not e.name.startswith("_"):
                    rj, re_p = read_regular_json_dict(e / "RUN.json") or {}, e.resolve()
                    rp = Path(rj["run_path"].strip()).resolve() if (isinstance(rj.get("run_path"), str) and rj["run_path"].strip() and Path(rj["run_path"].strip()).is_dir()) else None
                    if rp is not None:
                        found[rp] = re_p
                    smap[e.name] = (re_p, rp, str(rj.get("run_id") or "").strip())
    for raw in (r for r in (roots or ()) if r and os.path.isdir(r)):
        base_d = str(raw).rstrip("/").count(os.sep)
        for cur, dirs, files in os.walk(raw):
            p = Path(cur)
            is_g2, rid = _probe_gen2_dir(p) if any(m in files for m in ("RUN_MANIFEST.json", "LIVE_STATUS.json", "BOARD_SUMMARY.json")) else (False, None)
            if is_g2:
                rp, m = p.resolve(), smap.get(rid or "") or smap.get(p.name)
                pv = m[0] if (m and (not m[2] or m[2] == (rid or p.name)) and (m[1] is None or m[1] == rp)) else resolve_verified_gen2_private_dir(rp, rid or p.name, state_dir)[0]
                if rp not in found or (found[rp] is None and pv is not None):
                    found[rp] = pv
                dirs[:] = []
            elif p.name.endswith(".meta") or cur.rstrip("/").count(os.sep) - base_d >= max_depth:
                dirs[:] = []
            else:
                dirs[:] = [d for d in dirs if not d.startswith((".", "_", "state-", "kaggle-submit-staging-", "gen2-unified-alias-")) and not d.endswith(".meta") and d not in ("work", "eval_receipts", "trajectory", "__pycache__", ".venv")]
    return sorted(found.items(), key=lambda x: str(x[0]))


def parse_gen2_run(run_dir: Path, *, private_dir: Optional[Path] = None, now: Optional[float] = None, held_locks: Optional[Set[Tuple[int, int, int]]] = None) -> Dict[str, Any]:
    now_f = float(now if now is not None else time.time())
    bs, ls, mf = read_json_dict_tolerant(run_dir / "BOARD_SUMMARY.json") or {}, read_json_dict_tolerant(run_dir / "LIVE_STATUS.json") or {}, read_json_dict_tolerant(run_dir / "RUN_MANIFEST.json") or {}
    cs = read_json_dict_tolerant(run_dir / "COST_SUMMARY.json") or as_dict(bs.get("cost_summary")) or as_dict(ls.get("cost_summary"))
    fsr = read_json_dict_tolerant(run_dir / "FINAL_SELECTION_RECEIPT.json")
    st = (read_regular_json_dict(private_dir / "RUN.json") or read_regular_json_dict(private_dir / "STATE.json") or {}) if private_dir else {}
    rid, comp = str(mf.get("run_id") or bs.get("run_id") or ls.get("run_id") or run_dir.name), str(mf.get("competition") or bs.get("competition") or ls.get("competition") or "gen2")
    task = str(mf.get("task") or bs.get("task") or comp)
    line = classify_gen2_line(rid, task=task, competition=comp, run_dir=run_dir, manifest=mf)
    upd = finite_float(ls.get("updated_at")) or finite_float(bs.get("heartbeat"))
    if upd is None:
        for cand in (run_dir / "LIVE_STATUS.json", run_dir / "BOARD_SUMMARY.json", run_dir):
            with contextlib.suppress(OSError):
                if cand.exists():
                    upd = cand.stat().st_mtime
                    break
        upd = upd if upd is not None else now_f
    lc = resolve_gen2_lifecycle(summary=bs, live=ls, state=st, private_dir=private_dir, now=now_f, updated_at=upd, held_locks=held_locks)
    raw_dir, raw_dc = (bs.get("direction") if bs.get("direction") is not None else mf.get("direction")), as_dict(bs.get("dev_champion") or ls.get("dev_champion"))
    dc_del = as_dict(raw_dc.get("delivery"))
    dc_out = {"id": raw_dc.get("id"), "dev_score": finite_float(raw_dc.get("dev_score")), "delivery": raw_dc.get("delivery") if isinstance(raw_dc.get("delivery"), dict) else None, "delivery_probe_ok": dc_del.get("probe_ok"), "failure_reason": raw_dc.get("failure_reason"), "official_5fold_delivery": dc_del.get("official_5fold_delivery"), "proxy_score": finite_float(raw_dc.get("proxy_score")), "state": raw_dc.get("state")}
    hrs_dl = finite_float(ls.get("hours_to_competition_deadline") or bs.get("hours_to_competition_deadline"))
    cb = as_dict(bs.get("submit_circuit_breaker") or ls.get("submit_circuit_breaker") or (read_regular_json_dict(private_dir / "SUBMIT_CIRCUIT_BREAKER.json") if private_dir else None))
    shas, dedups = (fsr.get("artifact_sha256s") if isinstance(fsr, dict) else None), (fsr.get("deduplicated_candidates") if isinstance(fsr, dict) else None)
    dg_out = bs.get("delivery_guard") or ls.get("delivery_guard") or {"artifact_sha256_count": len(shas) if isinstance(shas, list) else 0, "circuit_breaker_open": bool(cb.get("open")), "circuit_breaker_reason": cb.get("reason"), "deduplicated_candidates_count": len(dedups) if isinstance(dedups, list) else 0, "deploy_probe_ok": dc_out["delivery_probe_ok"], "heterogeneous_pair_ok": True if (isinstance(shas, list) and len(set(shas)) >= 2) else None, "hours_to_deadline": hrs_dl, "manual_selection_status": "not_applicable" if line == "darvin" else "unknown", "overall_level": "ok"}
    fs_out = bs.get("final_selection") or ls.get("final_selection") or {"competition_deadline_utc": None, "confirmation_conflict": False, "confirmation_source": None, "confirmed": False, "confirmed_at_utc": None, "confirmed_submission_ids": [], "conflict": False, "deadline_missing": False if line == "darvin" else (hrs_dl is None), "hours_to_deadline": hrs_dl, "legacy_private_root_hint": False, "operator": None, "source": None, "status": "not_applicable" if line == "darvin" else "unknown", "warnings": [] if (line == "darvin" or hrs_dl is not None) else ["缺少 competition_deadline_utc，无法计算截榜倒计时"]}
    if isinstance(raw_notes := (bs.get("notes") or ls.get("notes")), dict):
        notes_out = raw_notes
    else:
        notes_out = {"age_sec": None, "exists": False, "latest_heading": None, "lines": 0, "relative_path": None, "size_bytes": 0}
        for nrel in ("work/NOTES.md", "trajectory/NOTES.md", "NOTES.md"):
            if (np := run_dir / nrel).is_file() and not np.is_symlink():
                with contextlib.suppress(OSError):
                    nst, ntxt = np.stat(), np.read_bytes()[:65536].decode("utf-8", errors="replace")
                    nh = _HEADING_RE.findall(ntxt)
                    notes_out = {"age_sec": max(0, int(now_f - nst.st_mtime)), "exists": True, "latest_heading": nh[-1].strip() if nh else None, "lines": len(ntxt.splitlines()), "relative_path": nrel, "size_bytes": nst.st_size}
                break
    raw_eq = as_dict(bs.get("eval_queue") or ls.get("eval_queue"))
    raw_prs = bs.get("pool_routing_stats") or ls.get("pool_routing_stats") or cs.get("pool_routing_stats")
    prs_out = None
    if isinstance(raw_prs, dict):
        prs_out = dict(raw_prs)
        if not isinstance(prs_out.get("calls_by_pool"), dict) and isinstance(raw_prs.get("by_pool"), dict):
            prs_out["calls_by_pool"] = {k: safe_int(v.get("requests")) or 0 for k, v in raw_prs["by_pool"].items() if isinstance(v, dict)}
        if isinstance(raw_prs.get("by_role"), dict):
            roles = [v for v in raw_prs["by_role"].values() if isinstance(v, dict)]
            fb = sum(safe_int(r.get("fallbacks")) or 0 for r in roles)
            prs_out.setdefault("fallbacks", fb)
            prs_out.setdefault("total_fallbacks", fb)
            if not prs_out.get("last_fallback_reason"):
                prs_out["last_fallback_reason"] = next((r.get("last_fallback_reason") for r in roles if r.get("last_fallback_reason")), None)
    return {"schema": str(bs.get("schema") or GEN2_SCHEMA), "run_id": rid, "line": line, "name": rid, "run_dir": str(run_dir), "competition": comp, "task": task, **{k: lc[k] for k in ("phase", "effective_status", "lifecycle_state", "experiment_status", "holds_gpu_lease", "box_stopped", "heartbeat_stale", "writer_exited_at", "remaining_sec", "last_error")}, "research_stop": ls.get("research_stop") or bs.get("research_stop"), "mode": str(mf.get("mode") or bs.get("mode") or ("live" if lc["effective_status"] == "running" else "replay")), "worker": mf.get("worker") or bs.get("worker"), "gpus": safe_int(mf.get("gpus") or bs.get("gpus")), "gpu_indices": mf.get("gpu_indices") if isinstance(mf.get("gpu_indices"), list) else bs.get("gpu_indices"), "image": mf.get("image") or bs.get("image"), "elapsed_sec": finite_float(ls.get("elapsed_sec") if ls.get("elapsed_sec") is not None else bs.get("elapsed_sec")), "container_id": ls.get("container_id") or st.get("container_id"), "container_name": ls.get("container_name") or st.get("container_name"), "gpu_lease": ls.get("gpu_lease") or bs.get("gpu_lease"), "updated_at": upd, "summary_text": str(bs.get("summary_text") or ls.get("summary_text") or lc["last_error"] or lc["phase"]), "direction": "min" if raw_dir in (-1, "-1", "min", "minimize") else "max", "cost_summary": {"upstream_mode": cs.get("upstream_mode"), "model": cs.get("model"), "requests": safe_int(cs.get("requests")), "errors": safe_int(cs.get("errors")) or 0, "input_tokens": safe_int(cs.get("input_tokens")), "output_tokens": safe_int(cs.get("output_tokens")), "cached_tokens": safe_int(cs.get("cached_tokens")), "usd_spent": finite_float(cs.get("usd_spent", cs.get("cost_usd"))), "usd_budget": finite_float(cs.get("usd_budget")), "rate_limit_headers": cs.get("rate_limit_headers") if isinstance(cs.get("rate_limit_headers"), dict) else {}}, "dev_champion": dc_out, "public_lb_verified": ls.get("public_lb_verified") or bs.get("public_lb_verified"), "public_lb_pending": as_dict(ls.get("public_lb_pending") or bs.get("public_lb_pending")), "eval_queue": ({k: safe_int(raw_eq.get(k)) or 0 for k in ("queued", "running", "scored", "failed")} if raw_eq else {}), "notes": notes_out, "recent_events": bs.get("recent_events") or ls.get("recent_events") or [], "tool_errors": te if isinstance(te := (bs.get("tool_errors") or ls.get("tool_errors")), dict) else {}, "diagnostics": bs.get("diagnostics") or ls.get("diagnostics") or [], "delivery_guard": dg_out, "final_selection": fs_out, "final_selection_receipt": {"exists": bool(fsr), "artifact_sha256s": shas, "deduplicated_candidates": dedups}, "final_selection_status": fs_out.get("status") or "unknown", "hours_to_competition_deadline": hrs_dl, "submit_circuit_breaker": {"open": False, "reason": None, "submission_id": None, "ts_utc": None, **cb}, "subscription_quota": {"low": False, "pause_until": None, "policy": None, "used_percent": None, **as_dict(bs.get("subscription_quota") or ls.get("subscription_quota"))}, "pool_routing": mf.get("pool_routing") or bs.get("pool_routing"), "pool_routing_stats": prs_out}


def load_gen2_runs(roots: Sequence[str], *, state_dir: Optional[Path] = None, now: Optional[float] = None) -> List[Dict[str, Any]]:
    now_f, locks = float(now if now is not None else time.time()), _read_flock_writes()
    runs = [parse_gen2_run(rdir, private_dir=pdir, now=now_f, held_locks=locks) for rdir, pdir in discover_gen2_run_dirs(roots, state_dir=state_dir)]
    return sorted(runs, key=lambda r: (0 if r["effective_status"] == "running" else 1, -float(r.get("updated_at") or 0.0), r["run_id"]))


def _resolve_gen2_dir(run_id: str, roots: Sequence[str], state_dir: Optional[Path] = None, known_run_dir: Optional[Path] = None) -> Tuple[Optional[Path], Optional[str]]:
    if not (rid := (run_id or "").strip()) or not _RUN_ID_RE.fullmatch(rid) or ".." in rid:
        return None, "invalid_run_id"
    rroots = [Path(r).resolve() for r in roots if r and os.path.isdir(r)]
    for c in ([known_run_dir] if known_run_dir else []) + [d for d, _ in discover_gen2_run_dirs(roots, state_dir=state_dir) if d.name == rid]:
        with contextlib.suppress(OSError):
            if (rp := Path(c).resolve()).is_dir() and (not rroots or any(rp.is_relative_to(rt) for rt in rroots)):
                return rp, None
    return None, "run_not_found"


def read_gen2_notes(run_id: str, roots: Sequence[str], *, state_dir: Optional[Path] = None, known_run_dir: Optional[Path] = None, max_bytes: int = MAX_NOTES_BYTES) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    rdir, err = _resolve_gen2_dir(run_id, roots, state_dir=state_dir, known_run_dir=known_run_dir)
    if err or rdir is None:
        return None, err or "run_not_found"
    for rel in ("work/NOTES.md", "trajectory/NOTES.md", "NOTES.md"):
        if (cand := rdir / rel).is_file() and not cand.is_symlink() and is_within_root(cand, rdir):
            try:
                raw = cand.read_bytes()
                txt = raw[:max_bytes].decode("utf-8", errors="replace")
                heads = _HEADING_RE.findall(txt)
                return {"run_id": run_id, "relative_path": rel, "size_bytes": len(raw), "truncated": len(raw) > max_bytes, "updated_at": cand.stat().st_mtime, "lines": len(txt.splitlines()), "latest_heading": heads[-1].strip() if heads else None, "content": txt}, None
            except OSError:
                return None, "read_error"
    return None, "notes_not_found"


def load_darvin_line(*, repo_dir: Optional[Path], run_dirs: Sequence[str], gen2_runs: Sequence[Dict[str, Any]] = (), now: Optional[float] = None) -> Dict[str, Any]:
    _ = run_dirs
    boards = [doc for d in sorted((Path(repo_dir) / "boards").iterdir()) if d.is_dir() and (rp := d / "board.json").is_file() and (doc := read_json_dict_tolerant(rp))] if (repo_dir and (Path(repo_dir) / "boards").is_dir()) else []
    g2 = [r for r in gen2_runs if any(k in str(r.get("competition") or "").lower() for k in ("ppt", "darvin", "action", "asr", "face", "obstacle", "vop"))]
    return {"generated_at": float(now if now is not None else time.time()), "board_count": len(boards), "boards": boards, "disk4_evidence": [], "gen2_runs": g2}


def load_rsi_research_line(*, research_dir: Optional[Path], mlebench_summary: Optional[Dict[str, Any]] = None, bench_ledger_summary: Optional[Dict[str, Any]] = None, now: Optional[float] = None) -> Dict[str, Any]:
    rdir = Path(research_dir) if (research_dir and Path(research_dir).is_dir()) else None
    camps = [{"id": d.name, "path": str(d)} for d in sorted((rdir / "campaigns").iterdir()) if d.is_dir()] if (rdir and (rdir / "campaigns").is_dir()) else []
    return {"generated_at": float(now if now is not None else time.time()), "campaign_count": len(camps), "campaigns": camps, "firewall": read_json_dict_tolerant(rdir / "FIREWALL.json") if rdir else None, "frozen_baselines": read_json_dict_tolerant(rdir / "FROZEN_BASELINES.json") if rdir else None, "mlebench_summary": mlebench_summary, "bench_ledger_summary": bench_ledger_summary}


def load_authoritative_gpu_leases(shared_sched_path: Optional[Path], *, gen2_runs: Sequence[Dict[str, Any]] = (), now: Optional[float] = None) -> Dict[str, Any]:
    _ = now
    src = Path(shared_sched_path) if shared_sched_path else None
    exists = bool(src and src.is_file())
    leases = ([{"lease_id": k, **v} for k, v in as_dict((read_json_dict_tolerant(src) or {}).get("leases")).items() if isinstance(v, dict)] if (exists and src) else []) + [{"lease_id": f"gen2:{r['run_id']}", "run_id": r["run_id"], "host": str(r.get("worker") or "local").lower(), "gpu_indices": list(r["gpu_indices"]), "source": "gen2"} for r in gen2_runs if r.get("holds_gpu_lease") and isinstance(r.get("gpu_indices"), list) and r["gpu_indices"]]
    return {"source_path": str(src) if src else None, "source_exists": exists, "active_count": len(leases), "leases": leases}


def enrich_gpu_machines_with_leases(machines: Sequence[Dict[str, Any]], gpu_leases_payload: Dict[str, Any], gen2_runs: Sequence[Dict[str, Any]] = ()) -> List[Dict[str, Any]]:
    _ = gen2_runs
    by_gpu: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for l in gpu_leases_payload.get("leases") or ():
        h = str(l.get("host") or "").lower()
        for gi in (x for x in (l.get("gpu_indices") or ()) if isinstance(x, int)):
            by_gpu.setdefault((h, gi), []).append(l)
    return [{**m, "gpus": [{**g, "leases": by_gpu.get((str(m.get("machine_id") or m.get("name") or "").lower(), int(g.get("index", -1))), [])} for g in m.get("gpus") or ()]} for m in machines]


def build_unified_delivery_guard(benchmarks: Dict[str, Dict[str, Any]], gen2_runs: Sequence[Dict[str, Any]], *, now: Optional[float] = None) -> Dict[str, Any]:
    _ = now
    from board.benchmarks import short_comp_slug
    items, by_comp, by_run, seen, g2_by_comp = [], {}, {}, {}, {}
    crit = warn = ok = cb_open = urg_man = 0
    for r in gen2_runs:
        dg = as_dict(r.get("delivery_guard"))
        cb_open += int(bool(dg.get("circuit_breaker_open")))
        by_run[str(r.get("run_id") or "")] = dg
        if c := str(r.get("competition") or "").strip():
            g2_by_comp.setdefault(c, []).append(r)
    for slug, bm in sorted(benchmarks.items()):
        if not isinstance(bm, dict):
            continue
        if (comp := str(bm.get("competition") or slug)) in seen:
            by_comp[slug] = seen[comp]
            continue
        short, fs = short_comp_slug(comp), as_dict(bm.get("final_selection"))
        hrs = round(secs / 3600.0, 1) if (secs := finite_float(fs.get("seconds_to_deadline"))) is not None else None
        raw_issues = [str(x.get("reason") or x) if isinstance(x, dict) else str(x) for x in (fs.get("issues") or ())]
        if fs.get("needs_confirmation"):
            mst, lvl, urg_man, crit = "urgent_manual_required", "crit", urg_man + 1, crit + 1
        else:
            mst, lvl, ok = ("pending_manual_confirmation" if raw_issues else ("confirmed" if fs.get("confirmed_accounts") else "not_applicable")), "ok", ok + 1
        g2s = g2_by_comp.get(comp, [])
        entry = {"scope": "competition", "id": short, "competition": short, "heterogeneous_pair_ok": True if any(len(as_dict(r.get("final_selection_receipt")).get("artifact_sha256s") or ()) >= 2 for r in g2s) else None, "manual_selection_status": mst, "deploy_probe_ok": True if any(as_dict(r.get("dev_champion")).get("delivery_probe_ok") is True for r in g2s) else None, "circuit_breaker_open": False, "circuit_breaker_reason": None, "hours_to_deadline": hrs, "issues": raw_issues, "submissions_url": fs.get("submissions_url"), "overall_level": lvl}
        seen[comp] = by_comp[slug] = by_comp[comp] = entry
        items.append(entry)
    for r in gen2_runs:
        if r.get("run_id") and str(r.get("competition") or "") not in seen:
            dg = as_dict(r.get("delivery_guard"))
            items.append({"scope": "gen2_run", "id": r["run_id"], "run_id": r["run_id"], "competition": short_comp_slug(str(r.get("competition") or ""), line=str(r.get("line") or "kaggle")), "heterogeneous_pair_ok": dg.get("heterogeneous_pair_ok"), "manual_selection_status": dg.get("manual_selection_status") or "unknown", "deploy_probe_ok": dg.get("deploy_probe_ok"), "circuit_breaker_open": bool(dg.get("circuit_breaker_open")), "circuit_breaker_reason": dg.get("circuit_breaker_reason"), "hours_to_deadline": dg.get("hours_to_deadline"), "issues": [], "submissions_url": None, "overall_level": dg.get("overall_level") or "ok"})
            ok += 1
    items.sort(key=lambda x: (0 if x["overall_level"] == "crit" else (1 if x["overall_level"] == "warn" else 2), x["hours_to_deadline"] if x["hours_to_deadline"] is not None else 1e9, str(x["id"])))
    return {"summary": {"total": len(items), "crit_count": crit, "warn_count": warn, "ok_count": ok, "circuit_breakers_open": cb_open, "duplicate_fp_count": 0, "urgent_manual_count": urg_man, "probe_failed_count": 0}, "items": items, "by_competition": by_comp, "by_gen2_run": by_run}


_is_forbidden = lambda name: (low := (name or "").lower()) in _FORBIDDEN_NAMES or low.endswith((".pem", ".key")) or "secret" in low or "token" in low
_sec = lambda sid, label, cat, enabled, summary, items, trunc=False: {"id": sid, "label": label, "category": cat, "enabled": enabled, "summary": summary, "truncated": trunc, "items": items}
resolve_gen2_experiment_status = lambda summary, state=None, live=None: resolve_gen2_lifecycle(summary=summary or {}, live=live or {}, state=state or {})["experiment_status"]


def _file_item(root: Path, fp: Path) -> Optional[Dict[str, Any]]:
    if fp.is_symlink() or _is_forbidden(fp.name) or not fp.is_file():
        return None
    with contextlib.suppress(OSError, ValueError):
        st, title = fp.stat(), None
        if fp.suffix.lower() == ".md":
            head = fp.read_bytes()[:4096].decode("utf-8", errors="replace")
            if fp.name == "SKILL.md" and (m := re.search(r"^name:\s*([^\n]+)", head, re.M)):
                quotes = "\"'"
                title = f"Skill: {m.group(1).strip().strip(quotes)}"
            elif m := re.search(r"^#\s+(.+?)\s*$", head, re.M):
                title = m.group(1).strip()[:120]
        return {"rel_path": fp.relative_to(root).as_posix(), "name": fp.name, "kind": "file", "size_bytes": st.st_size, "mtime": st.st_mtime, "readable": fp.suffix.lower() in _READABLE_EXTS or fp.name in ("Makefile", "Dockerfile"), "is_markdown": fp.suffix.lower() == ".md", "title": title}
    return None


def _scan_items(root: Path, *, max_depth: int = 4, max_items: int = 120) -> Tuple[List[Dict[str, Any]], bool]:
    if not root.is_dir() or root.is_symlink():
        return [], False
    items, base_d = [], len(root.parts)
    for cur, dirs, files in os.walk(root):
        cp = Path(cur)
        dirs[:] = [] if (len(cp.parts) - base_d >= max_depth) else sorted(d for d in dirs if not d.startswith(".") and d not in ("__pycache__", "node_modules", ".venv"))
        for fn in sorted(files):
            if it := _file_item(root, cp / fn):
                items.append(it)
                if len(items) >= max_items:
                    return items, True
    return items, False


def _read_safe_bundle_file(root: Path, rel_path: str, *, allowed_roots: Sequence[Path], max_bytes: int = MAX_BUNDLE_FILE_BYTES) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    rel = (rel_path or "").strip()
    if not rel or rel.startswith("/") or "\\" in rel or "\x00" in rel or ".." in Path(rel).parts or (cand := root / rel).is_symlink() or _is_forbidden(cand.name):
        return None, "forbidden_path"
    try:
        res = cand.resolve()
        if not res.is_relative_to(root.resolve()) or not any(res.is_relative_to(ar.resolve()) for ar in allowed_roots):
            return None, "forbidden_path"
        if not res.is_file():
            return None, "file_not_found"
        if b"\x00" in (raw := res.read_bytes())[:4096]:
            return None, "binary_file_not_readable"
        txt = raw[:max_bytes].decode("utf-8", errors="replace")
        return {"rel_path": rel, "name": res.name, "size_bytes": len(raw), "truncated": len(raw) > max_bytes, "updated_at": res.stat().st_mtime, "lines": len(txt.splitlines()), "is_markdown": res.suffix.lower() == ".md", "content": txt}, None
    except OSError:
        return None, "read_error"


def inspect_gen2_run_bundle(run_id: str, roots: Sequence[str], *, state_dir: Optional[Path] = None, known_run_dir: Optional[Path] = None) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    rdir, err = _resolve_gen2_dir(run_id, roots, state_dir=state_dir, known_run_dir=known_run_dir)
    if err or rdir is None:
        return None, err or "run_not_found"
    secs, skills, rc, tot = [], [], 0, 0
    for sid, lbl, cat, sdir in (("skills", "核心 Skills (public-skills)", "skills", rdir / "public-skills"), ("research", "深度调研 (dr)", "research", rdir / "dr"), ("facts", "公开事实与诊断 (public-facts)", "facts", rdir / "public-facts"), ("config", "上下文与配置 (public-config)", "config", rdir / "public-config"), ("extensions", "Pi 扩展 (public-extensions)", "extensions", rdir / "public-extensions")):
        if sdir.is_dir() and not sdir.is_symlink():
            items, tr = _scan_items(sdir)
            secs.append(_sec(sid, lbl, cat, True, f"{len(items)} 项", items, tr))
            tot += len(items)
            if sid == "skills":
                skills = [it["title"].removeprefix("Skill: ") for it in items if it["name"] == "SKILL.md" and it.get("title")]
            elif sid == "research":
                rc = len(items)
        else:
            secs.append(_sec(sid, lbl, cat, False, "该轮次未挂载或目录不存在", []))
    doc_rels = ([fp.relative_to(rdir).as_posix() for fp in sorted((rdir / "u-local").iterdir()) if fp.is_file() and fp.suffix.lower() == ".md"] if ((rdir / "u-local").is_dir() and not (rdir / "u-local").is_symlink()) else []) + [fp.relative_to(rdir).as_posix() for fp in sorted(rdir.iterdir()) if fp.is_file()] + [ex for ex in ("work/NOTES.md", "work/FALSIFIED.md", "trajectory/NOTES.md", "trajectory/SUMMARY.json", "trajectory/MEMORY_PATCH.md") if (rdir / ex).is_file()]
    doc_items = [it for rel in dict.fromkeys(doc_rels) if (it := _file_item(rdir, rdir / rel))]
    secs.append(_sec("run_docs", "运行文档与回执 (run_docs)", "docs", bool(doc_items), f"{len(doc_items)} 项" if doc_items else "无运行文档", doc_items))
    return {"mode": "run", "run_id": run_id, "title": run_id, "subtitle": str(rdir), "skills_detected": skills, "research_count": rc, "total_files": tot + len(doc_items), "sections": secs}, None


def read_gen2_run_bundle_file(run_id: str, section_id: str, rel_path: str, roots: Sequence[str], *, state_dir: Optional[Path] = None, known_run_dir: Optional[Path] = None, max_bytes: int = MAX_BUNDLE_FILE_BYTES) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    rdir, err = _resolve_gen2_dir(run_id, roots, state_dir=state_dir, known_run_dir=known_run_dir)
    if err or rdir is None:
        return None, err or "run_not_found"
    sid = (section_id or "").strip()
    sroot = {"skills": rdir / "public-skills", "research": rdir / "dr", "facts": rdir / "public-facts", "config": rdir / "public-config", "extensions": rdir / "public-extensions", "run_docs": rdir}.get(sid)
    if sroot is None or not sroot.is_dir() or (sid == "run_docs" and not (sroot / (rel_path or "").strip()).is_file()):
        return None, "forbidden_path"
    data, ferr = _read_safe_bundle_file(sroot, rel_path, allowed_roots=[rdir], max_bytes=max_bytes)
    return ({**data, "section": sid, "run_id": run_id}, None) if data else (None, ferr)


def _resolve_launcher_bundle(mgr: Any, *, target_id: str, startpoint_id: Optional[str] = None, default_skills: Optional[bool] = None, tree_enabled: Optional[bool] = None, dev_brief_id: Optional[str] = None, gen2_runs: Sequence[Dict[str, Any]] = (), default_skills_dir: Optional[Path] = None, **_kw: Any) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Tuple[Path, List[Path]]]], Optional[str]]:
    if not (tid := (target_id or "").strip()):
        return None, None, "missing_target_id"
    if (target := next((t for t in (mgr.get_catalog(gen2_runs=list(gen2_runs), probe_dr=False).get("targets") or ()) if t.get("id") == tid), None)) is None:
        return None, None, "target_not_found"
    sps = target.get("startpoints") or []
    sp = next((s for s in sps if s.get("id") == startpoint_id), None) if startpoint_id else (sps[0] if sps else None)
    secs, rmap, skills, rc, tot = [], {}, [], 0, 0
    if (True if default_skills is None else bool(default_skills)) and (sk_dir := resolve_default_skills_dir(target["line"], override=default_skills_dir)) and sk_dir.is_dir():
        items, tr = _scan_items(sk_dir)
        secs.append(_sec("skills", "核心方法论 Skills (default-skills)", "skills", True, f"{len(items)} 项", items, tr))
        rmap["skills"], tot = (sk_dir, [sk_dir]), tot + len(items)
        skills = [it["title"].removeprefix("Skill: ") for it in items if it["name"] == "SKILL.md" and it.get("title")]
    else:
        secs.append(_sec("skills", "核心方法论 Skills (default-skills)", "skills", False, "已关闭或目录不存在", []))
    t_on = bool(tree_enabled) if tree_enabled is not None else False
    secs.append(_sec("tree", "竞赛知识树 (TREE.md)", "tree", t_on, "已开启" if t_on else "已关闭 tree_enabled", []))
    briefs = target.get("dev_briefs") or []
    if dev_brief_id and (br := next((b for b in briefs if b.get("id") == dev_brief_id), None)) and br.get("path") and (bp := Path(br["path"])).is_file():
        it = _file_item(bp.parent, bp)
        secs.append(_sec("dev_brief", "外循环调研简报 (DEV_BRIEF)", "research", True, "1 份", [it] if it else []))
        rmap["dev_brief"], rc, tot = (bp.parent, [bp.parent]), 1, tot + (1 if it else 0)
    else:
        secs.append(_sec("dev_brief", "外循环调研简报 (DEV_BRIEF)", "research", False, f"未挂载（当前可选 {len(briefs)} 份历史简报）" if briefs else "未挂载", []))
    troot = getattr(mgr, "kaggle_tasks_dir", None) or getattr(mgr, "_kaggle_tasks_dir", None)
    raw_tdir = ((sp.get("task_dir") or sp.get("path") or sp.get("dir")) if sp else None) or (Path(troot) / str(sp["round_id"]) if (sp and sp.get("round_id") and troot) else None)
    if raw_tdir and (tdir := Path(str(raw_tdir))).is_dir():
        items, tr = _scan_items(tdir, max_depth=2, max_items=40)
        secs.append(_sec("task_contract", f"任务契约与评测 ({sp.get('round_id') or sp.get('id')})", "contract", True, f"{len(items)} 项（已脱敏过滤凭据与真值）", items, tr))
        rmap["task_contract"], tot = (tdir, [tdir]), tot + len(items)
    return {"mode": "launcher", "target_id": tid, "title": f"{target.get('slug') or target.get('label') or tid} · 发车资源包预览", "subtitle": f"{str(target.get('line') or 'kaggle').upper()} · 起点 {sp.get('id') if sp else '无'}", "skills_detected": skills, "research_count": rc, "total_files": tot, "sections": secs}, rmap, None


def inspect_launcher_bundle(launcher_mgr: Any, **kw: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    payload, _, err = _resolve_launcher_bundle(launcher_mgr, **kw)
    return (None, err) if err else (payload, None)


def read_launcher_bundle_file(launcher_mgr: Any, *, section_id: str, rel_path: str, max_bytes: int = MAX_BUNDLE_FILE_BYTES, **kw: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    payload, rmap, err = _resolve_launcher_bundle(launcher_mgr, **kw)
    if err or rmap is None or payload is None:
        return None, err or "target_not_found"
    if (entry := rmap.get((section_id or "").strip())) is None:
        return None, "forbidden_path"
    data, ferr = _read_safe_bundle_file(entry[0], rel_path, allowed_roots=entry[1], max_bytes=max_bytes)
    return ({**data, "section": section_id, "target_id": payload["target_id"]}, None) if data else (None, ferr)
