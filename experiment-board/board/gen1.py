"""Gen 1 archive reader, live discovery/parser fallback, anomalies, grouping, and evolution."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from board.config import (
    as_dict, finite_float, is_better_score, is_within_root,
    read_json_dict_tolerant, read_tail_bytes, safe_int, safe_stat,
)

SCHEMA_VERSION, DETAIL_SCHEMA_VERSION, MAX_ARCHIVE_BYTES = "rsi-gen1-archive-v1", "rsi-gen1-run-detail-v1", 16 * 1024 * 1024
GEN1_LIVE_RUNNING_STATUSES, ACTIVE_OR_CRASHED_STATUSES = frozenset({"running", "closeout"}), frozenset({"running", "closeout", "crashed"})
_LOG_SOURCES = {"events": "events.jsonl", "stdout": "stdout.log", "stderr": "stderr.log", "controller": "controller.log"}
_RESEARCH_MD_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.md$")
_ROW_KEYS = ("run_id", "name", "batch", "effective_status", "started_epoch", "last_activity_epoch", "elapsed_seconds", "cost_usd", "model_requests", "best_local_score", "best_deliverable_score", "best_public_score", "baseline_score", "p_version", "m_version")
_CFG_META_KEYS = ("profile", "condition", "u_enabled", "metric_name", "metric_mode", "chosen_candidate_id")


@dataclass(frozen=True)
class SystemdUnitInfo:
    unit_name: str
    active_state: str
    sub_state: str
    main_pid: int = 0
    working_dir: str = ""
    exec_start: str = ""
    started_epoch: Optional[float] = None


@dataclass(frozen=True)
class DiscoveredRun:
    run_id: str
    run_dir: str
    exp_dir: str
    batch: str
    name: str
    systemd_unit: Optional[SystemdUnitInfo] = None

    @property
    def systemd_active(self) -> str:
        return self.systemd_unit.active_state if self.systemd_unit else ""

    @property
    def systemd_sub(self) -> str:
        return self.systemd_unit.sub_state if self.systemd_unit else ""

    @property
    def systemd_pid(self) -> int:
        return self.systemd_unit.main_pid if self.systemd_unit else 0


def discover_systemd_runs(runner: Optional[Callable[..., Tuple[int, str, str]]] = None, timeout: float = 3.0) -> List[SystemdUnitInfo]:
    cmd = ["systemctl", "--user", "list-units", "--type=service", "--all", "--no-legend", "--no-pager", "rsi-*"]
    try:
        rc, out = runner(cmd, timeout)[:2] if runner else ((p := subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)).returncode, p.stdout or "")
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [SystemdUnitInfo(ps[0], ps[2], ps[3]) for ln in (out.splitlines() if rc == 0 else ()) if len(ps := ln.strip().split()) >= 4 and ps[0].endswith(".service")]


def discover_disk_runs(roots: Iterable[str], max_depth: int = 3) -> List[str]:
    found: List[str] = []
    for raw in roots:
        if not raw or not os.path.isdir(raw):
            continue
        bd = raw.rstrip("/").count(os.sep)
        for cur, dirs, files in os.walk(raw):
            if "STATE.json" in files or "CONFIG.json" in files:
                found.append(cur)
                dirs[:] = []
            else:
                dirs[:] = [] if cur.rstrip("/").count(os.sep) - bd >= max_depth else [d for d in dirs if not d.startswith(".") and d not in ("__pycache__", "work", "venv", ".venv")]
    return sorted(set(found))


def discover_runs(roots: Iterable[str], *, systemd_units: Sequence[SystemdUnitInfo] = (), disk_run_dirs: Sequence[str] = ()) -> List[DiscoveredRun]:
    _ = roots
    u_by_dir, out, seen = {os.path.realpath(u.working_dir): u for u in systemd_units if u.working_dir}, [], set()
    for rdir in disk_run_dirs:
        if (real := os.path.realpath(rdir)) not in seen:
            seen.add(real)
            p = Path(rdir)
            exp_dir = str(p.parent) if p.name == "run" else str(p)
            name, batch = Path(exp_dir).name, Path(exp_dir).parent.name
            out.append(DiscoveredRun(f"{batch}--{name}" if batch else name, rdir, exp_dir, batch, name, u_by_dir.get(real)))
    return out


def parse_shared_gpu_waiters(sched_path: str, now: float, stale_seconds: float = 3600.0) -> List[Dict[str, Any]]:
    doc = read_json_dict_tolerant(Path(sched_path)) if sched_path else None
    return [dict(w) for w in ((doc.get("waiters") or doc.get("queue") or ()) if isinstance(doc, dict) else ()) if isinstance(w, dict) and ((q := finite_float(w.get("queued_epoch"))) is None or (now - q) <= stale_seconds)]


def read_research_report(d: DiscoveredRun, filename: str, max_bytes: int = 262144) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not _RESEARCH_MD_RE.match(clean := (filename or "").strip()):
        return None, "invalid_research_filename"
    for base in (Path(d.run_dir) / "live" / "research", Path(d.run_dir) / "research", Path(d.exp_dir) / "research"):
        if (cand := base / clean).is_file() and not cand.is_symlink() and is_within_root(cand, base):
            try:
                return {"run_id": d.run_id, "filename": clean, "content": cand.read_bytes()[:max_bytes].decode("utf-8", errors="replace")}, None
            except OSError:
                return None, "read_error"
    return None, "report_not_found"


def read_log_tail(d: DiscoveredRun, source: str = "events", tail: int = 120) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if source not in _LOG_SOURCES:
        return None, "invalid_log_source"
    clamped, cand = max(1, min(int(tail), 500)), Path(d.run_dir) / _LOG_SOURCES[source]
    if not cand.is_file():
        return {"run_id": d.run_id, "source": source, "path_label": str(cand), "total_bytes": 0, "lines": []}, None
    raw, total = read_tail_bytes(cand, 131072)
    return {"run_id": d.run_id, "source": source, "path_label": f"run/{_LOG_SOURCES[source]}", "total_bytes": total, "lines": raw.decode("utf-8", errors="replace").splitlines()[-clamped:]}, None


def parse_run_summary(d: DiscoveredRun, now: float, cost_tail_bytes: int = 262144, prev_summary: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    _ = (now, cost_tail_bytes, prev_summary)
    st, cfg = read_json_dict_tolerant(Path(d.run_dir) / "STATE.json") or {}, read_json_dict_tolerant(Path(d.run_dir) / "CONFIG.json") or {}
    sel, inp, mid = as_dict(cfg.get("selection")), as_dict(cfg.get("inputs")), as_dict(cfg.get("mid_submissions"))
    m_name, m_mode = (cfg.get("metric_name") or sel.get("metric") or st.get("metric_name")), (cfg.get("metric_mode") or sel.get("mode") or st.get("metric_mode") or "max")
    best_loc = finite_float(st.get("best_local_score"))
    if best_loc is None and isinstance(st.get("candidates"), list) and m_name:
        for c in st["candidates"]:
            res = as_dict(as_dict(as_dict(c).get("return")).get("evaluation")).get("results")
            if isinstance(res, dict) and res.get("valid") is not False and (sc := finite_float(res.get(m_name))) is not None and is_better_score(sc, best_loc, m_mode):
                best_loc = sc
    raw_st, rst = str(st.get("status") or "unknown").lower(), safe_stat(d.run_dir)
    eff = "running" if (d.systemd_active == "active" and raw_st in ("running", "active", "unknown")) else raw_st
    reps = [{"filename": p.name, "size_bytes": p.stat().st_size, "mtime": p.stat().st_mtime} for base in (Path(d.run_dir) / "live" / "research", Path(d.run_dir) / "research") if base.is_dir() for p in sorted(base.iterdir()) if p.is_file() and _RESEARCH_MD_RE.match(p.name)]
    return {"run_id": d.run_id, "name": d.name, "batch": d.batch, "run_dir": d.run_dir, "competition": str(cfg.get("competition") or mid.get("competition") or st.get("competition") or d.name), "effective_status": eff, "is_mlebench": bool(cfg.get("is_mlebench") or "mlebench" in d.batch.lower()), "started_epoch": finite_float(st.get("started_epoch") or cfg.get("started_epoch")), "last_activity_epoch": finite_float(st.get("updated_epoch")) or (rst.st_mtime if rst else None), "elapsed_seconds": finite_float(st.get("elapsed_seconds")), "gpu_charged_seconds": finite_float(st.get("gpu_charged_seconds")) or 0.0, "cost_usd": finite_float(st.get("cost_usd")), "input_tokens": safe_int(st.get("input_tokens")) or 0, "output_tokens": safe_int(st.get("output_tokens")) or 0, "model_requests": safe_int(st.get("model_requests")) or 0, "metric_name": m_name, "metric_mode": m_mode, "best_local_score": best_loc, **{k: finite_float(st.get(k)) for k in ("best_deliverable_score", "best_public_score", "baseline_score", "delta_vs_baseline")}, "p_version": cfg.get("p_version") or inp.get("p_version"), "m_version": cfg.get("m_version") or inp.get("m_version"), "condition": cfg.get("condition"), "profile": cfg.get("profile"), "u_enabled": bool(cfg.get("u_enabled")), "anomalies": [], "research_reports": reps, "gpu_waiters": [], "gpu_binding": None}


def parse_run_detail(d: DiscoveredRun, summary: Dict[str, Any], cost_tail_bytes: int = 262144, native_tail_bytes: int = 65536) -> Dict[str, Any]:
    _ = (cost_tail_bytes, native_tail_bytes)
    st, m_name = read_json_dict_tolerant(Path(d.run_dir) / "STATE.json") or {}, summary.get("metric_name")
    cands = [c for c in (st.get("candidates") or ()) if isinstance(c, dict)]
    series = [{"id": c.get("id"), "epoch": finite_float(as_dict(c.get("return")).get("saved_epoch")), "score": sc} for c in cands if m_name and (sc := finite_float(as_dict(as_dict(as_dict(c.get("return")).get("evaluation")).get("results")).get(m_name))) is not None]
    decs = [{"id": k, **v} for k, v in as_dict(st.get("decisions")).items() if isinstance(v, dict)]
    tasks = [{"id": k, **v} for k, v in as_dict(st.get("tasks")).items() if isinstance(v, dict)]
    return {"run": dict(summary), "config_meta": {k: summary.get(k) for k in _CFG_META_KEYS}, "shared_board": None, "exploration_health": summary.get("exploration_health"), "routing_summary": summary.get("routing_tail"), "research_reports": list(summary.get("research_reports") or []), "tasks": tasks, "candidates": cands, "score_series": series, "public_submissions": [], "decisions": decs, "recent_http_errors": [], "available_logs": [k for k, fn in _LOG_SOURCES.items() if (Path(d.run_dir) / fn).is_file()]}


_safe_rel = lambda name: bool(name and not name.startswith("/") and "\\" not in name and ".." not in Path(name).parts and "\x00" not in name)


def _read_bounded_archive(path: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    try:
        if path.is_symlink() or path.stat().st_size > MAX_ARCHIVE_BYTES:
            return None, ("symlink_rejected" if path.is_symlink() else "archive_too_large")
        doc = json.loads(path.read_text(encoding="utf-8"))
        return (doc, None) if isinstance(doc, dict) else (None, "not_json_object")
    except FileNotFoundError:
        return None, "not_found"
    except (ValueError, OSError) as exc:
        return None, ("invalid_json" if isinstance(exc, ValueError) else "read_error")


class Gen1ArchiveReader:
    def __init__(self, *, status: str, path: Optional[Path], runs: Optional[List[Dict[str, Any]]] = None, discovered_by_id: Optional[Dict[str, DiscoveredRun]] = None, details_dir: Optional[Path] = None, detail_index: Optional[Dict[str, Dict[str, Any]]] = None, frozen_at: Any = None, frozen_at_iso: Any = None, competition_count: int = 0, missing_detail_run_ids: Optional[List[str]] = None, error: Optional[str] = None, warnings: Optional[List[str]] = None) -> None:
        self.status, self.path, self.frozen = status, path, status in ("complete", "partial", "summary_only")
        self.runs, self.discovered_by_id = list(runs or []), dict(discovered_by_id or {})
        self.details_dir, self.detail_index = details_dir, dict(detail_index or {})
        self.missing_detail_run_ids, self.error, self.warnings = list(missing_detail_run_ids or []), error, list(warnings or [])
        self.meta: Dict[str, Any] = {"frozen": self.frozen, "status": status, "schema": SCHEMA_VERSION if self.frozen else None, "path": str(path) if path is not None else None, "frozen_at": frozen_at, "frozen_at_iso": frozen_at_iso, "run_count": len(self.runs), "competition_count": competition_count, "details_dir": str(details_dir) if details_dir is not None else None, "missing_detail_count": len(self.missing_detail_run_ids), "missing_detail_run_ids": self.missing_detail_run_ids[:20], "live_scan_compat": not self.frozen, "error": error, "warnings": list(self.warnings)}

    def load_run_bundle(self, run_id: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        if not self.frozen or self.status == "summary_only" or self.details_dir is None:
            return None, ("archive_not_loaded" if not self.frozen else "summary_only")
        if not (fname := str(as_dict(self.detail_index.get(run_id)).get("file") or "").strip()):
            return None, "detail_missing"
        if not _safe_rel(fname):
            return None, "detail_corrupt"
        try:
            if self.details_dir.is_symlink() or not self.details_dir.is_dir():
                return None, "detail_missing"
            cand = self.details_dir / fname
            if cand.is_symlink() or not is_within_root(cand, self.details_dir):
                return None, "detail_corrupt"
            if not cand.is_file():
                return None, "detail_missing"
        except OSError:
            return None, "detail_missing"
        doc, err = _read_bounded_archive(cand)
        if err or doc is None:
            return None, "detail_missing" if err == "not_found" else "detail_corrupt"
        return (doc, None) if (doc.get("schema") == DETAIL_SCHEMA_VERSION and doc.get("run_id") == run_id) else (None, "detail_corrupt")

    def get_run_detail(self, run_id: str, summary: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        b, err = self.load_run_bundle(run_id)
        return (None, err) if (err or b is None) else (({**b["detail"], "run": dict(summary)}, None) if isinstance(b.get("detail"), dict) else (None, "detail_corrupt"))

    def get_run_logs(self, run_id: str, source: str, tail: int = 120) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        if source not in _LOG_SOURCES:
            return None, "invalid_log_source"
        b, err = self.load_run_bundle(run_id)
        if err or b is None:
            return None, err
        src = as_dict(b.get("logs")).get(source)
        if not isinstance(src, dict) or not isinstance(src.get("lines"), list):
            return None, "detail_corrupt"
        return {"run_id": run_id, "source": source, "path_label": str(src.get("path_label") or ""), "total_bytes": int(src.get("total_bytes") or 0), "lines": list(src["lines"][-max(1, min(int(tail), 500)):])}, None

    def get_run_research_report(self, run_id: str, filename: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        if not _RESEARCH_MD_RE.match(clean := (filename or "").strip()):
            return None, "invalid_research_filename"
        b, err = self.load_run_bundle(run_id)
        if err or b is None:
            return None, err
        if not isinstance(reps := b.get("research_reports_content"), dict):
            return None, "detail_corrupt"
        return (dict(reps[clean]), None) if isinstance(reps.get(clean), dict) else (None, "report_not_found" if b.get("research_reports_complete") is True else "report_missing_in_archive")

    def get_legacy_records(self, run_id: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        b, err = self.load_run_bundle(run_id)
        return (None, err) if (err or b is None) else ((dict(b["legacy_records"]), None) if isinstance(b.get("legacy_records"), dict) else (None, "detail_corrupt"))


def open_gen1_archive(path: Optional[Path]) -> Gen1ArchiveReader:
    if path is None:
        return Gen1ArchiveReader(status="unconfigured", path=None)
    p = Path(path)
    fail = lambda st, err, msg: Gen1ArchiveReader(status=st, path=p, error=err, warnings=[msg])
    doc, rerr = _read_bounded_archive(p)
    if rerr == "not_found":
        return fail("missing", "archive_not_found", "一代归档文件缺失，已保留最小按需兼容扫描")
    if rerr or doc is None or doc.get("schema") != SCHEMA_VERSION or not isinstance(doc.get("runs"), list):
        return fail("corrupt", rerr or "invalid_schema", "一代归档损坏或格式无效，已保留最小按需兼容扫描")
    runs, seen = [], set()
    for ent in doc["runs"]:
        if not isinstance(ent, dict) or not (rid := str(ent.get("run_id") or "").strip()) or rid in seen:
            return fail("corrupt", "invalid_run_entry", "一代归档索引含异常条目，已保留最小按需兼容扫描")
        seen.add(rid)
        runs.append(dict(ent))
    disc = {rid: DiscoveredRun(rid, rdir, str(it.get("exp_dir") or rdir), str(it.get("batch") or ""), str(it.get("name") or rid)) for it in (doc.get("discovered") if isinstance(doc.get("discovered"), list) else ()) if isinstance(it, dict) and (rid := str(it.get("run_id") or "").strip()) and (rdir := str(it.get("run_dir") or "").strip())}
    cc = doc.get("competition_count")
    comp_cnt = cc if isinstance(cc, int) and not isinstance(cc, bool) else len({str(r.get("competition") or "") for r in runs if r.get("competition")})
    didx = {str(k): dict(v) for k, v in as_dict(doc.get("detail_index")).items() if isinstance(v, dict)}
    raw_rel, ddir, miss = doc.get("details_dir"), None, []
    if isinstance(raw_rel, str) and raw_rel.strip() and _safe_rel(raw_rel.strip()):
        cand = p.resolve().parent / raw_rel.strip()
        if not cand.is_symlink() and cand.is_dir():
            ddir = cand
            miss = [rid for rid in seen if not (fn := str(as_dict(didx.get(rid)).get("file") or "").strip()) or not _safe_rel(fn) or not (ddir / fn).is_file()]
    return Gen1ArchiveReader(status=("complete" if (ddir and not miss) else ("partial" if ddir else "summary_only")), path=p, runs=runs, discovered_by_id=disc, details_dir=ddir, detail_index=didx, frozen_at=doc.get("frozen_at"), frozen_at_iso=doc.get("frozen_at_iso"), competition_count=comp_cnt, missing_detail_run_ids=miss)


def detect_deadline_selection_anomalies(benchmarks: Dict[str, Dict[str, Any]], now: float) -> List[Dict[str, Any]]:
    alerts, seen = [], set()
    for b in benchmarks.values():
        if isinstance(b, dict) and (slug := str(b.get("competition") or "")) and slug not in seen:
            seen.add(slug)
            if (fs := as_dict(b.get("final_selection"))).get("needs_confirmation"):
                hrs = round(float(fs["seconds_to_deadline"]) / 3600.0, 1) if isinstance(fs.get("seconds_to_deadline"), (int, float)) else None
                accts = ", ".join(fs.get("unconfirmed_accounts") or fs.get("required_accounts") or [])
                alerts.append({"run_id": f"deadline-selection::{slug}", "run_name": b.get("title") or slug, "batch": "deadline_guard", "competition": slug, "effective_status": "deadline_alert", "last_activity_epoch": now, "severity": "critical", "code": "FINAL_SELECTION_UNCONFIRMED", "message": f"距截榜仅剩 {hrs}h，账号 [{accts}] 尚未人工确认最终提交勾选"})
    return alerts


def group_runs_by_competition(runs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for r in runs:
        buckets.setdefault(str(r.get("competition") or "unknown"), []).append(r)
    groups = []
    for comp, cruns in buckets.items():
        ordered = sorted(cruns, key=lambda r: (r["started_epoch"] if r.get("started_epoch") is not None else (r.get("last_activity_epoch") or 0.0), str(r.get("run_id") or "")))
        m_name, m_mode = next(((str(r["metric_name"]), str(r.get("metric_mode") or "max")) for r in reversed(ordered) if r.get("metric_name")), ("score", "max"))
        bests: Dict[str, Optional[Dict[str, Any]]] = {k: None for k in ("best_local_score", "best_deliverable_score", "best_public_score")}
        rows = []
        for r in ordered:
            for k in bests:
                if isinstance(sc := r.get(k), (int, float)) and not isinstance(sc, bool) and (bests[k] is None or is_better_score(sc, bests[k]["score"], m_mode)):
                    bests[k] = {"score": sc, "run_id": r["run_id"], "name": r["name"]}
            rows.append({**{k: r.get(k) for k in _ROW_KEYS}, "u_enabled": bool(r.get("u_enabled")), "anomalies_count": len(r.get("anomalies") or [])})
        groups.append({"competition": comp, "metric_name": m_name, "metric_mode": m_mode, "active_count": sum(1 for r in ordered if r.get("effective_status") in ACTIVE_OR_CRASHED_STATUSES), "total_count": len(rows), "latest_activity_epoch": max((float(r.get("last_activity_epoch") or r.get("started_epoch") or 0.0) for r in ordered), default=0.0), "best_local": bests["best_local_score"], "best_deliverable": bests["best_deliverable_score"], "best_public": bests["best_public_score"], "runs": rows})
    return sorted(groups, key=lambda g: (0 if g["active_count"] > 0 else 1, -g["active_count"], -g["latest_activity_epoch"], g["competition"]))


def _p_gen_meta(r: Dict[str, Any]) -> Tuple[str, str, int]:
    pv = str(r.get("p_version") or "").strip().lower()
    if "u3" in pv or pv.startswith("p3"):
        return "p3", "Comp P3 (U3)", 4
    if "u2" in pv or pv.startswith("p2"):
        return "p2", "Comp P2 (U2)", 3
    if "u1" in pv:
        return "p1_u1", "Comp P1+ (U1)", 2
    return ("p1", "Comp P1", 1) if ("competition" in pv or "comp-v" in pv or str(r.get("profile") or "").lower() == "competition") else ("legacy", "Legacy 学术 P", 0)


def _bump(dst: Dict[str, Any], updates: Dict[str, Any]) -> None:
    for k, v in updates.items():
        dst[k] = dst.get(k, 0) + v


def build_evolution_report(runs: List[Dict[str, Any]], benchmarks: Dict[str, Dict[str, Any]], window: str = "all") -> Dict[str, Any]:
    from board.benchmarks import canonical_comp_slug
    pct = lambda n, d: round((n * 100.0) / d, 1) if d > 0 else None
    tot = {k: 0 for k in ("in_t", "out_t", "reqs", "pub", "deliv", "done", "act", "da_t", "nb_t", "da_c", "da_w", "col", "rep", "cit")}
    tot_gpu, gens, comps, models, lib = 0.0, {}, {}, {}, []
    tiers = {k: {"key": k, "label": lbl, "runs": 0, "completed_runs": 0, "public_gain_runs": 0, "deliverable_gain_runs": 0, "gpu_seconds": 0.0, "total_tokens": 0} for k, lbl in (("dual_tier", "双档路由 (Flash + Astra)"), ("single_tier", "单档模型"))}
    for r in runs:
        eff = str(r.get("effective_status") or "").lower()
        is_act, is_done, has_p, has_d = int(eff in ACTIVE_OR_CRASHED_STATUSES), int(eff in {"completed", "stopped"}), int(bool(r.get("has_public_gain_over_t0"))), int(bool(r.get("has_non_baseline_deliverable_gain")))
        gs, es, it, ot, rq = float(r.get("gpu_charged_seconds") or 0.0), float(r.get("elapsed_seconds") or 0.0), int(r.get("input_tokens") or 0), int(r.get("output_tokens") or 0), int(r.get("model_requests") or 0)
        eh = as_dict(r.get("exploration_health"))
        da_t, nb_t, da_c, da_w, cit = int(eh.get("deanchor_tasks") or 0), int(eh.get("total_nb_tasks") or r.get("non_baseline_tasks") or 0), int(eh.get("deanchor_candidates") or 0), int(eh.get("deanchor_beat_baseline") or 0), int(eh.get("research_cited_tasks") or 0)
        reps = r.get("research_reports") if isinstance(r.get("research_reports"), list) else []
        tot_gpu += gs
        _bump(tot, {"in_t": it, "out_t": ot, "reqs": rq, "pub": has_p, "deliv": has_d, "done": is_done, "act": is_act, "da_t": da_t, "nb_t": nb_t, "da_c": da_c, "da_w": da_w, "col": int(bool(eh.get("principle_collapse"))), "rep": len(reps), "cit": cit})
        gid, glbl, gord = _p_gen_meta(r)
        gb = gens.setdefault(gid, {"gen_id": gid, "label": glbl, "order": gord, "runs": 0, "completed_runs": 0, "public_gain_runs": 0, "deliverable_gain_runs": 0, "el_sum": 0.0, "el_cnt": 0, "gpu_seconds": 0.0, "total_tokens": 0, "deanchor_tasks": 0, "total_nb_tasks": 0, "research_reports": 0, "raw_map": {}})
        _bump(gb, {"runs": 1, "completed_runs": is_done, "public_gain_runs": has_p, "deliverable_gain_runs": has_d, "gpu_seconds": gs, "total_tokens": it + ot, "deanchor_tasks": da_t, "total_nb_tasks": nb_t, "research_reports": len(reps), **({"el_sum": es, "el_cnt": 1} if es > 0 else {})})
        pv = str(r.get("p_version") or "unspecified")
        _bump(gb["raw_map"].setdefault(pv, {"p_version": pv, "runs": 0, "public_gain_runs": 0, "deliverable_gain_runs": 0, "gpu_seconds": 0.0}), {"runs": 1, "public_gain_runs": has_p, "deliverable_gain_runs": has_d, "gpu_seconds": gs})
        et = as_dict(r.get("executor_tiers"))
        std, frt = str(et.get("standard") or "").strip(), str(et.get("frontier") or "").strip()
        _bump(tiers["dual_tier" if (std and frt and std != frt) else "single_tier"], {"runs": 1, "completed_runs": is_done, "public_gain_runs": has_p, "deliverable_gain_runs": has_d, "gpu_seconds": gs, "total_tokens": it + ot})
        for m in as_dict(r.get("routing_tail")).get("by_model") or ():
            if isinstance(m, dict) and (mn := str(m.get("model") or "").strip()):
                _bump(models.setdefault(mn, {"model": mn, "requests": 0, "errors": 0, "runs": 0, "p50_sum": 0.0, "p50_cnt": 0}), {"requests": int(m.get("requests") or 0), "errors": int(m.get("errors") or 0), "runs": 1, **({"p50_sum": float(m["p50_s"]), "p50_cnt": 1} if isinstance(m.get("p50_s"), (int, float)) else {})})
        if slug := canonical_comp_slug(str(r.get("competition") or "")):
            _bump(comps.setdefault(slug, {"competition": slug, "runs": 0, "active_runs": 0, "gpu_seconds": 0.0, "input_tokens": 0, "output_tokens": 0, "model_requests": 0, "public_gain_runs": 0, "deliverable_gain_runs": 0, "deanchor_tasks": 0, "deanchor_wins": 0, "research_reports": 0}), {"runs": 1, "active_runs": is_act, "gpu_seconds": gs, "input_tokens": it, "output_tokens": ot, "model_requests": rq, "public_gain_runs": has_p, "deliverable_gain_runs": has_d, "deanchor_tasks": da_t, "deanchor_wins": da_w, "research_reports": len(reps)})
        lib.extend({"run_id": r.get("run_id"), "run_name": r.get("name"), "competition": slug or str(r.get("competition") or ""), "filename": rep["filename"], "title": rep.get("title") or rep["filename"], "bytes": rep.get("bytes") or 0, "mtime_epoch": rep.get("mtime_epoch") or 0.0} for rep in reps if isinstance(rep, dict) and rep.get("filename"))
    p_gens = [{"gen_id": g["gen_id"], "label": g["label"], "runs": g["runs"], "completed_runs": g["completed_runs"], "public_gain_runs": g["public_gain_runs"], "public_gain_rate_pct": pct(g["public_gain_runs"], g["runs"]), "deliverable_gain_runs": g["deliverable_gain_runs"], "deliverable_gain_rate_pct": pct(g["deliverable_gain_runs"], g["runs"]), "avg_elapsed_min": round((g["el_sum"] / g["el_cnt"]) / 60.0, 1) if g["el_cnt"] > 0 else None, "total_gpu_hours": round(g["gpu_seconds"] / 3600.0, 2), "total_tokens": g["total_tokens"], "deanchor_tasks": g["deanchor_tasks"], "total_nb_tasks": g["total_nb_tasks"], "deanchor_share_pct": pct(g["deanchor_tasks"], g["total_nb_tasks"]), "research_reports": g["research_reports"], "raw_versions": sorted([{**{k: rv[k] for k in ("p_version", "runs", "public_gain_runs", "deliverable_gain_runs")}, "gpu_hours": round(rv["gpu_seconds"] / 3600.0, 2)} for rv in g["raw_map"].values()], key=lambda x: (-x["runs"], x["p_version"]))} for g in sorted(gens.values(), key=lambda x: -x["order"])]
    comp_ledger = []
    for slug, cb in comps.items():
        bm, gh, tt = (benchmarks.get(slug) or {}), round(cb["gpu_seconds"] / 3600.0, 2), cb["input_tokens"] + cb["output_tokens"]
        tag = "公榜涨分" if cb["public_gain_runs"] > 0 else ("本地涨分" if cb["deliverable_gain_runs"] > 0 else ("高耗待破" if (gh >= 6.0 or tt >= 50_000_000) else "探索中"))
        comp_ledger.append({**{k: cb[k] for k in ("competition", "runs", "active_runs", "input_tokens", "output_tokens", "model_requests", "public_gain_runs", "deliverable_gain_runs", "deanchor_tasks", "deanchor_wins", "research_reports")}, "title": bm.get("title") or slug, "group": bm.get("group"), "gpu_hours": gh, "total_tokens": tt, "rank": bm.get("rank"), "total_teams": bm.get("total_teams"), "primary_public": bm.get("primary_public"), "deadline": bm.get("deadline"), "efficiency_tag": tag})
    return {"window": window, "totals": {"runs": len(runs), "completed_runs": tot["done"], "active_runs": tot["act"], "total_gpu_hours": round(tot_gpu / 3600.0, 2), "total_input_tokens": tot["in_t"], "total_output_tokens": tot["out_t"], "total_tokens": tot["in_t"] + tot["out_t"], "total_requests": tot["reqs"], "public_gain_runs": tot["pub"], "public_gain_rate_pct": pct(tot["pub"], len(runs)), "deliverable_gain_runs": tot["deliv"], "deliverable_gain_rate_pct": pct(tot["deliv"], len(runs)), "deanchor_tasks": tot["da_t"], "total_nb_tasks": tot["nb_t"], "deanchor_share_pct": pct(tot["da_t"], tot["nb_t"]), "deanchor_candidates": tot["da_c"], "deanchor_beat_baseline": tot["da_w"], "principle_collapse_runs": tot["col"], "research_reports": tot["rep"], "research_cited_tasks": tot["cit"]}, "p_generations": p_gens, "tier_comparison": [{"key": t["key"], "label": t["label"], "runs": t["runs"], "completed_runs": t["completed_runs"], "public_gain_runs": t["public_gain_runs"], "public_gain_rate_pct": pct(t["public_gain_runs"], t["runs"]), "deliverable_gain_runs": t["deliverable_gain_runs"], "deliverable_gain_rate_pct": pct(t["deliverable_gain_runs"], t["runs"]), "total_gpu_hours": round(t["gpu_seconds"] / 3600.0, 2), "total_tokens": t["total_tokens"], "avg_tokens_per_run": int(t["total_tokens"] / t["runs"]) if t["runs"] > 0 else 0} for t in (tiers["dual_tier"], tiers["single_tier"])], "by_model": sorted([{"model": m["model"], "requests": m["requests"], "errors": m["errors"], "runs": m["runs"], "avg_p50_s": round(m["p50_sum"] / m["p50_cnt"], 1) if m["p50_cnt"] > 0 else None} for m in models.values()], key=lambda x: (-x["requests"], x["model"]))[:12], "competition_ledger": sorted(comp_ledger, key=lambda x: (-x["gpu_hours"], -x["total_tokens"], x["competition"])), "research_library": sorted(lib, key=lambda x: (-(float(x.get("mtime_epoch") or 0.0)), x["competition"], x["filename"]))[:200]}
