"""Freeze/archive snapshot exporter, verifier & lazy-read loader for historical Gen 1 RSI runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from board.anomalies import detect_anomalies
from board.config import DEFAULT_GEN1_ARCHIVE_PATH as DEFAULT_ARCHIVE_PATH
from board.discovery import DiscoveredRun, SystemdUnitInfo, discover_disk_runs, discover_runs, discover_systemd_runs
from board.experiment_records import extract_legacy_run_records
from board.io_utils import atomic_write_json_secure, is_within_root
from board.parser import (
    _RESEARCH_MD_RE,
    list_research_report_filenames,
    parse_run_detail,
    parse_run_summary,
    read_log_tail,
    read_research_report,
)

SCHEMA_VERSION = "rsi-gen1-archive-v1"
DETAIL_SCHEMA_VERSION = "rsi-gen1-run-detail-v1"
_LOG_SOURCES = ("events", "stderr", "stdout")
_MAX_JSON_BYTES = 32 * 1024 * 1024
_SAFE_FILE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _finite_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _is_better_score(cand: float, current: Optional[float], mode: str) -> bool:
    if current is None:
        return True
    return (cand < current) if str(mode or "max").strip().lower() == "min" else (cand > current)


def _strip_live_telemetry(summary: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(summary)
    gb = out.get("gpu_binding")
    if isinstance(gb, dict):
        gb_copy = dict(gb)
        if isinstance(gb_copy.get("slots"), list):
            gb_copy["slots"] = [
                {k: v for k, v in s.items() if k != "live"} if isinstance(s, dict) else s
                for s in gb_copy["slots"]
            ]
        out["gpu_binding"] = gb_copy
    return out


def _detail_filename(run_id: str) -> str:
    clean = _SAFE_FILE_RE.sub("_", str(run_id or "run")).strip("._")[:100] or "run"
    return f"{clean}--{hashlib.sha1(str(run_id).encode('utf-8')).hexdigest()[:8]}.json"


def _is_safe_rel(name: str) -> bool:
    return bool(name) and "/" not in name and "\\" not in name and ".." not in name


def _read_bounded_json(path: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    try:
        if path.is_symlink():
            return None, "symlink_rejected"
        if not path.is_file():
            return None, "not_found"
        with path.open("rb") as fh:
            raw = fh.read(_MAX_JSON_BYTES + 1)
        if len(raw) > _MAX_JSON_BYTES:
            return None, "file_too_large"
        doc = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        return None, "invalid_json"
    except OSError:
        return None, "read_error"
    return (doc, None) if isinstance(doc, dict) else (None, "not_json_object")


def _build_detail_bundle(
    d: DiscoveredRun, summary: Dict[str, Any], *, cost_tail_bytes: int, native_tail_bytes: int
) -> Dict[str, Any]:
    detail = {
        k: v
        for k, v in parse_run_detail(
            d, summary=summary, cost_tail_bytes=cost_tail_bytes, native_tail_bytes=native_tail_bytes
        ).items()
        if k != "run"
    }
    logs = {}
    for src in _LOG_SOURCES:
        log_doc, err = read_log_tail(d, source=src, tail=500)
        if err is None and isinstance(log_doc, dict):
            logs[src] = log_doc
    reports = {}
    missing_reports = []
    for fname in list_research_report_filenames(d.run_dir):
        rep_doc, err = read_research_report(d, fname)
        if err is None and isinstance(rep_doc, dict):
            reports[fname] = rep_doc
        else:
            missing_reports.append(fname)
    return {
        "schema": DETAIL_SCHEMA_VERSION,
        "run_id": d.run_id,
        "detail": detail,
        "logs": logs,
        "research_reports_content": reports,
        "research_reports_complete": not missing_reports,
        "missing_research_reports": missing_reports,
        "legacy_records": extract_legacy_run_records(Path(d.run_dir)),
    }


def export_gen1_archive(
    roots: Sequence[str],
    output_path: Path,
    *,
    systemd_discoverer: Optional[Callable[[], List[SystemdUnitInfo]]] = discover_systemd_runs,
    disk_discoverer: Optional[Callable[[Iterable[str]], List[str]]] = discover_disk_runs,
    now: Optional[float] = None,
    cost_tail_bytes: int = 262144,
    native_tail_bytes: int = 65536,
    stall_threshold_seconds: int = 1200,
    deadline_warning_seconds: int = 2700,
    include_details: bool = True,
    details_dir_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Scan Gen 1 roots once (strictly read-only) and write frozen JSON snapshot + lazy detail bundles."""
    now_ts = float(time.time() if now is None else now)
    out_path = Path(output_path)
    root_list = [str(r) for r in roots if str(r or "").strip()]
    discovered_runs = sorted(
        discover_runs(
            root_list,
            systemd_units=systemd_discoverer() if systemd_discoverer is not None else [],
            disk_run_dirs=disk_discoverer(root_list) if disk_discoverer is not None else [],
        ),
        key=lambda d: d.run_id,
    )

    rel_details_dir: Optional[str] = None
    details_dir_path: Optional[Path] = None
    if include_details:
        rel_details_dir = (details_dir_name or f"{out_path.stem}_details").strip()
        if not _is_safe_rel(rel_details_dir):
            raise ValueError(f"invalid details_dir_name: {rel_details_dir!r}")
        details_dir_path = out_path.parent / rel_details_dir
        details_dir_path.mkdir(parents=True, exist_ok=True)

    runs_out: List[Dict[str, Any]] = []
    discovered_out: List[Dict[str, str]] = []
    comp_stats: Dict[str, Dict[str, Any]] = {}
    detail_index: Dict[str, Dict[str, Any]] = {}

    for d in discovered_runs:
        summary = parse_run_summary(d, now=now_ts, cost_tail_bytes=cost_tail_bytes)
        summary["anomalies"] = detect_anomalies(
            summary,
            now=now_ts,
            stall_threshold_seconds=stall_threshold_seconds,
            deadline_warning_seconds=deadline_warning_seconds,
        )
        clean = _strip_live_telemetry(summary)
        runs_out.append(clean)
        discovered_out.append(
            {"run_id": d.run_id, "run_dir": d.run_dir, "exp_dir": d.exp_dir, "batch": d.batch, "name": d.name}
        )
        if include_details and details_dir_path is not None:
            bundle = _build_detail_bundle(d, clean, cost_tail_bytes=cost_tail_bytes, native_tail_bytes=native_tail_bytes)
            fname = _detail_filename(d.run_id)
            atomic_write_json_secure(details_dir_path / fname, bundle)
            detail_index[d.run_id] = {
                "file": fname,
                "log_sources": sorted(bundle["logs"].keys()),
                "research_report_count": len(bundle["research_reports_content"]),
                "research_reports_complete": bool(bundle["research_reports_complete"]),
            }
        slug = str(clean.get("competition") or "").strip()
        if slug:
            entry = comp_stats.setdefault(slug, {"run_count": 0, "latest_activity_epoch": None, "best_score": None})
            entry["run_count"] += 1
            act = _finite_float(clean.get("last_activity_epoch")) or _finite_float(clean.get("started_epoch"))
            if act is not None and (entry["latest_activity_epoch"] is None or act > entry["latest_activity_epoch"]):
                entry["latest_activity_epoch"] = act
            pub = _finite_float(clean.get("best_public_score"))
            if pub is not None and _is_better_score(pub, entry["best_score"], str(clean.get("metric_mode") or "max")):
                entry["best_score"] = pub

    payload: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "archive_mode": "complete" if include_details else "summary_only",
        "frozen_at": round(now_ts, 3),
        "frozen_at_iso": datetime.fromtimestamp(now_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "roots": root_list,
        "run_count": len(runs_out),
        "competition_count": len(comp_stats),
        "competitions": dict(sorted(comp_stats.items())),
        "discovered": discovered_out,
        "runs": runs_out,
    }
    if include_details and rel_details_dir is not None:
        payload["details_dir"] = rel_details_dir
        payload["detail_index"] = detail_index
    atomic_write_json_secure(out_path, payload)
    return payload


class Gen1ArchiveReader:
    """Read-only Gen 1 archive handle with explicit completeness state and lazy detail reading."""

    def __init__(
        self,
        *,
        status: str,
        path: Optional[Path],
        runs: Optional[List[Dict[str, Any]]] = None,
        discovered_by_id: Optional[Dict[str, DiscoveredRun]] = None,
        details_dir: Optional[Path] = None,
        detail_index: Optional[Dict[str, Dict[str, Any]]] = None,
        frozen_at: Any = None,
        frozen_at_iso: Any = None,
        competition_count: int = 0,
        missing_detail_run_ids: Optional[List[str]] = None,
        error: Optional[str] = None,
        warnings: Optional[List[str]] = None,
    ) -> None:
        self.status = status
        self.path = path
        self.frozen = status in ("complete", "partial", "summary_only")
        self.runs = list(runs or [])
        self.discovered_by_id = dict(discovered_by_id or {})
        self.details_dir = details_dir
        self.detail_index = dict(detail_index or {})
        self.missing_detail_run_ids = list(missing_detail_run_ids or [])
        self.error = error
        self.warnings = list(warnings or [])
        self.meta: Dict[str, Any] = {
            "frozen": self.frozen,
            "status": status,
            "schema": SCHEMA_VERSION if self.frozen else None,
            "path": str(path) if path is not None else None,
            "frozen_at": frozen_at,
            "frozen_at_iso": frozen_at_iso,
            "run_count": len(self.runs),
            "competition_count": competition_count,
            "details_dir": str(details_dir) if details_dir is not None else None,
            "missing_detail_count": len(self.missing_detail_run_ids),
            "missing_detail_run_ids": self.missing_detail_run_ids[:20],
            "live_scan_compat": not self.frozen,
            "error": error,
            "warnings": list(self.warnings),
        }

    def load_run_bundle(self, run_id: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        if not self.frozen:
            return None, "archive_not_loaded"
        if self.status == "summary_only" or self.details_dir is None:
            return None, "summary_only"
        fname = str((self.detail_index.get(run_id) or {}).get("file") or "").strip()
        if not fname:
            return None, "detail_missing"
        if not _is_safe_rel(fname):
            return None, "detail_corrupt"
        try:
            if self.details_dir.is_symlink() or not self.details_dir.is_dir():
                return None, "detail_missing"
            cand = self.details_dir / fname
            if cand.is_symlink():
                return None, "detail_corrupt"
            if not cand.is_file():
                return None, "detail_missing"
            if not is_within_root(cand, self.details_dir):
                return None, "detail_corrupt"
        except OSError:
            return None, "detail_missing"
        doc, err = _read_bounded_json(cand)
        if err or doc is None:
            return None, "detail_missing" if err == "not_found" else "detail_corrupt"
        if doc.get("schema") != DETAIL_SCHEMA_VERSION or doc.get("run_id") != run_id:
            return None, "detail_corrupt"
        return doc, None

    def get_run_detail(self, run_id: str, summary: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        bundle, err = self.load_run_bundle(run_id)
        if err or bundle is None:
            return None, err
        body = bundle.get("detail")
        return ({**body, "run": dict(summary)}, None) if isinstance(body, dict) else (None, "detail_corrupt")

    def get_run_logs(self, run_id: str, source: str, tail: int = 120) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        if source not in _LOG_SOURCES:
            return None, "invalid_log_source"
        bundle, err = self.load_run_bundle(run_id)
        if err or bundle is None:
            return None, err
        src_doc = (bundle.get("logs") or {}).get(source) if isinstance(bundle.get("logs"), dict) else None
        if not isinstance(src_doc, dict) or not isinstance(src_doc.get("lines"), list):
            return None, "detail_corrupt"
        clamped = max(1, min(int(tail), 500))
        return {
            "run_id": run_id,
            "source": source,
            "path_label": str(src_doc.get("path_label") or ""),
            "total_bytes": int(src_doc.get("total_bytes") or 0),
            "lines": list(src_doc["lines"][-clamped:]),
        }, None

    def get_run_research_report(self, run_id: str, filename: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        clean = (filename or "").strip()
        if not _RESEARCH_MD_RE.match(clean):
            return None, "invalid_research_filename"
        bundle, err = self.load_run_bundle(run_id)
        if err or bundle is None:
            return None, err
        reports = bundle.get("research_reports_content")
        if not isinstance(reports, dict):
            return None, "detail_corrupt"
        rep = reports.get(clean)
        if isinstance(rep, dict):
            return dict(rep), None
        if bundle.get("research_reports_complete") is True:
            return None, "report_not_found"
        return None, "report_missing_in_archive"

    def get_legacy_records(self, run_id: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        bundle, err = self.load_run_bundle(run_id)
        if err or bundle is None:
            return None, err
        rec = bundle.get("legacy_records")
        return (dict(rec), None) if isinstance(rec, dict) else (None, "detail_corrupt")


def open_gen1_archive(path: Optional[Path]) -> Gen1ArchiveReader:
    """Open a Gen 1 archive snapshot with explicit status reporting (never silent loss)."""
    if path is None:
        return Gen1ArchiveReader(status="unconfigured", path=None)
    p = Path(path)

    def _fail(status: str, err: str, msg: str) -> Gen1ArchiveReader:
        return Gen1ArchiveReader(status=status, path=p, error=err, warnings=[msg])

    doc, rerr = _read_bounded_json(p)
    if rerr == "not_found":
        return _fail("missing", "archive_not_found", "一代归档文件缺失，已保留最小按需兼容扫描")
    if rerr or doc is None:
        return _fail("corrupt", rerr or "invalid_json", f"一代归档损坏或不可读（{rerr or 'invalid_json'}），已保留最小按需兼容扫描")
    if doc.get("schema") != SCHEMA_VERSION or not isinstance(doc.get("runs"), list):
        err_code = "unsupported_schema" if doc.get("schema") != SCHEMA_VERSION else "invalid_runs_list"
        return _fail("corrupt", err_code, f"一代归档格式无效（{err_code}），已保留最小按需兼容扫描")

    runs: List[Dict[str, Any]] = []
    seen_rids = set()
    for entry in doc["runs"]:
        if not isinstance(entry, dict):
            return _fail("corrupt", "invalid_run_entry", "一代归档索引含残缺运行条目（invalid_run_entry），已保留最小按需兼容扫描")
        rid = str(entry.get("run_id") or "").strip()
        if not rid:
            return _fail("corrupt", "missing_run_id", "一代归档索引含缺失 run_id 条目（missing_run_id），已保留最小按需兼容扫描")
        if rid in seen_rids:
            return _fail("corrupt", "duplicate_run_id", "一代归档索引含重复 run_id（duplicate_run_id），已保留最小按需兼容扫描")
        seen_rids.add(rid)
        runs.append(dict(entry))

    if "run_count" in doc:
        rc = doc["run_count"]
        if isinstance(rc, bool) or not isinstance(rc, int) or rc != len(runs):
            return _fail("corrupt", "run_count_mismatch", "一代归档索引 run_count 与条目数不一致（run_count_mismatch），已保留最小按需兼容扫描")

    discovered_by_id: Dict[str, DiscoveredRun] = {}
    if "discovered" in doc:
        if not isinstance(doc["discovered"], list):
            return _fail("corrupt", "invalid_discovered_list", "一代归档索引 discovered 字段损坏（invalid_discovered_list），已保留最小按需兼容扫描")
        for item in doc["discovered"]:
            if not isinstance(item, dict):
                return _fail("corrupt", "invalid_discovered_entry", "一代归档索引 discovered 含残缺条目（invalid_discovered_entry），已保留最小按需兼容扫描")
            rid, rdir = str(item.get("run_id") or "").strip(), str(item.get("run_dir") or "").strip()
            if not rid or not rdir or rid in discovered_by_id:
                return _fail("corrupt", "invalid_discovered_entry", "一代归档索引 discovered 标识异常（invalid_discovered_entry），已保留最小按需兼容扫描")
            discovered_by_id[rid] = DiscoveredRun(
                run_id=rid, run_dir=rdir, exp_dir=str(item.get("exp_dir") or rdir),
                batch=str(item.get("batch") or ""), name=str(item.get("name") or rid), systemd=None,
            )
        if set(discovered_by_id) != seen_rids:
            return _fail("corrupt", "discovered_runs_mismatch", "一代归档索引 discovered 与 runs 集合不一致（discovered_runs_mismatch），已保留最小按需兼容扫描")

    comp_count = doc.get("competition_count")
    if isinstance(comp_count, bool) or not isinstance(comp_count, int):
        comp_count = len({str(r.get("competition") or "") for r in runs if r.get("competition")})

    resolved_path = p.resolve()
    detail_index = (
        {str(k): dict(v) for k, v in doc["detail_index"].items() if isinstance(v, dict)}
        if isinstance(doc.get("detail_index"), dict)
        else {}
    )
    all_rids = [str(r.get("run_id") or "").strip() for r in runs if r.get("run_id")]
    raw_rel = doc.get("details_dir")
    details_dir: Optional[Path] = None
    missing_ids: List[str] = []
    warnings: List[str] = []

    if isinstance(raw_rel, str) and raw_rel.strip():
        rel = raw_rel.strip()
        if not _is_safe_rel(rel) or (resolved_path.parent / rel).is_symlink() or not (resolved_path.parent / rel).is_dir():
            status, missing_ids = "partial", all_rids
            warnings.append("一代归档详情目录缺失或不合规，详情/日志/研究报告将按需回退原始目录")
        else:
            details_dir = resolved_path.parent / rel
            for rid in all_rids:
                idx_entry = detail_index.get(rid) or {}
                fname = str(idx_entry.get("file") or "").strip()
                f_path = details_dir / fname if _is_safe_rel(fname) else None
                if (
                    f_path is None
                    or f_path.is_symlink()
                    or not f_path.is_file()
                    or idx_entry.get("research_reports_complete") is False
                ):
                    missing_ids.append(rid)
            status = "partial" if missing_ids else "complete"
            if missing_ids:
                warnings.append(f"一代归档缺少 {len(missing_ids)} 轮详情文件，缺失轮次将按需回退原始目录")
    else:
        status, missing_ids = "summary_only", all_rids
        warnings.append("一代归档仅含摘要（v1），详情/日志/研究报告将按需回退原始目录")

    return Gen1ArchiveReader(
        status=status, path=resolved_path, runs=runs, discovered_by_id=discovered_by_id,
        details_dir=details_dir, detail_index=detail_index, frozen_at=doc.get("frozen_at"),
        frozen_at_iso=doc.get("frozen_at_iso"), competition_count=comp_count,
        missing_detail_run_ids=missing_ids, warnings=warnings,
    )


def load_gen1_archive(
    path: Optional[Path],
) -> Optional[Tuple[List[Dict[str, Any]], Dict[str, DiscoveredRun], Dict[str, Any]]]:
    """Load a frozen Gen 1 snapshot, returning (runs, discovered_by_id, meta) or None."""
    reader = open_gen1_archive(path)
    return (reader.runs, reader.discovered_by_id, reader.meta) if reader.frozen else None


def verify_gen1_archive(
    archive_path: Path,
    *,
    roots: Optional[Sequence[str]] = None,
    compare_live: bool = False,
    systemd_discoverer: Optional[Callable[[], List[SystemdUnitInfo]]] = None,
    disk_discoverer: Optional[Callable[[Iterable[str]], List[str]]] = discover_disk_runs,
) -> Dict[str, Any]:
    """Offline read-only integrity and cutover-readiness verifier for a Gen 1 archive."""
    reader = open_gen1_archive(archive_path)
    gaps = list(reader.warnings)
    if not reader.frozen:
        return {
            "ok": False, "cutover_ready": False, "status": reader.status, "path": str(archive_path),
            "error": reader.error, "run_count": 0, "complete_detail_count": 0,
            "missing_detail_run_ids": [], "corrupt_detail_run_ids": [], "gaps": gaps or [f"archive_{reader.status}"],
        }

    missing_ids, corrupt_ids, valid_detail_ids = [], [], set()
    missing_reports_by_run: Dict[str, List[str]] = {}
    archived_report_names: Dict[str, set] = {}
    for r in reader.runs:
        rid = str(r.get("run_id") or "").strip()
        if not rid:
            gaps.append("run_missing_run_id")
            continue
        bundle, err = reader.load_run_bundle(rid)
        if err == "detail_corrupt":
            corrupt_ids.append(rid)
        elif err is not None or bundle is None:
            missing_ids.append(rid)
        elif (
            isinstance(bundle.get("detail"), dict)
            and isinstance(bundle.get("logs"), dict)
            and all(isinstance(bundle["logs"].get(s), dict) for s in _LOG_SOURCES)
            and isinstance(bundle.get("research_reports_content"), dict)
            and isinstance(bundle.get("legacy_records"), dict)
        ):
            reports_map = bundle["research_reports_content"]
            archived_report_names[rid] = {k for k, v in reports_map.items() if isinstance(v, dict)}
            listed = {
                str(rep.get("filename") or "").strip()
                for rep in (bundle["detail"].get("research_reports") or [])
                if isinstance(rep, dict) and rep.get("filename")
            }
            missing_listed = sorted(listed - archived_report_names[rid])
            missing_recorded = [str(x) for x in (bundle.get("missing_research_reports") or []) if x]
            idx_count = int((reader.detail_index.get(rid) or {}).get("research_report_count") or 0)
            if (
                bundle.get("research_reports_complete") is not True
                or missing_listed
                or missing_recorded
                or len(archived_report_names[rid]) < idx_count
            ):
                missing_reports_by_run[rid] = sorted(set(missing_listed + missing_recorded)) or ["unverified_report_completeness"]
            else:
                valid_detail_ids.add(rid)
        else:
            corrupt_ids.append(rid)

    if corrupt_ids:
        gaps.append(f"corrupt_detail_bundles:{len(corrupt_ids)}")

    live_cmp: Optional[Dict[str, Any]] = None
    live_ok = True
    if compare_live:
        root_list = [str(r) for r in (roots or []) if str(r or "").strip()]
        live_discovered = discover_runs(
            root_list,
            systemd_units=systemd_discoverer() if systemd_discoverer is not None else [],
            disk_run_dirs=disk_discoverer(root_list) if disk_discoverer is not None else [],
        )
        live_by_id = {d.run_id: d for d in live_discovered}
        live_ids = set(live_by_id)
        arch_ids = {str(r.get("run_id") or "").strip() for r in reader.runs if r.get("run_id")}
        miss_live = sorted(live_ids - arch_ids)
        for rid, d in live_by_id.items():
            if rid in archived_report_names:
                live_reps = set(list_research_report_filenames(d.run_dir))
                diff_reps = sorted(live_reps - archived_report_names[rid])
                if diff_reps:
                    missing_reports_by_run[rid] = sorted(set(missing_reports_by_run.get(rid, []) + diff_reps))
        live_ok = not miss_live and not missing_reports_by_run
        if miss_live:
            gaps.append(f"missing_runs_vs_live:{len(miss_live)}")
        live_cmp = {
            "roots": root_list, "live_run_count": len(live_ids), "archive_run_count": len(arch_ids),
            "missing_in_archive": miss_live, "extra_in_archive": sorted(arch_ids - live_ids),
            "missing_research_reports": missing_reports_by_run, "parity_ok": live_ok,
        }

    if missing_reports_by_run:
        gaps.append(f"missing_research_reports:{len(missing_reports_by_run)}")
    complete_details = len(valid_detail_ids - set(missing_reports_by_run))

    eff_status = (
        "complete"
        if (reader.status == "complete" and not corrupt_ids and not missing_ids and not missing_reports_by_run)
        else ("partial" if reader.status == "complete" else reader.status)
    )
    ok = eff_status == "complete" and live_ok
    out: Dict[str, Any] = {
        "ok": ok, "cutover_ready": ok, "status": eff_status, "path": str(reader.path),
        "run_count": len(reader.runs), "competition_count": reader.meta["competition_count"],
        "complete_detail_count": complete_details, "missing_detail_run_ids": missing_ids,
        "corrupt_detail_run_ids": corrupt_ids, "missing_research_reports": missing_reports_by_run,
        "gaps": gaps,
    }
    if live_cmp is not None:
        out["live_comparison"] = live_cmp
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    from board.config import DEFAULT_SCAN_ROOTS, _parse_roots

    raw_args = list(sys.argv[1:] if argv is None else argv)
    cmd = raw_args.pop(0) if raw_args and raw_args[0] in ("export", "verify") else "export"
    p = argparse.ArgumentParser(description="Export or verify frozen Gen 1 RSI archive.")
    p.add_argument("--roots", default="", help="Comma-separated Gen 1 scan roots.")
    p.add_argument("--no-systemd", action="store_true", help="Skip systemd --user unit discovery.")
    if cmd == "verify":
        p.add_argument("--archive", default=str(DEFAULT_ARCHIVE_PATH), help="Archive index JSON path.")
        p.add_argument("--compare-live", action="store_true", help="Read-only live roots parity check.")
        a = p.parse_args(raw_args)
        roots = _parse_roots(a.roots.strip() or os.environ.get("RSI_BOARD_ROOTS"), DEFAULT_SCAN_ROOTS) if a.compare_live else None
        res = verify_gen1_archive(
            Path(a.archive).expanduser(), roots=roots, compare_live=a.compare_live,
            systemd_discoverer=None if (a.no_systemd or not a.compare_live) else discover_systemd_runs,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["ok"] else 1

    p.add_argument("--output", default=str(DEFAULT_ARCHIVE_PATH), help="Output JSON snapshot path.")
    p.add_argument("--summary-only", action="store_true", help="Export v1 summary-only snapshot.")
    a = p.parse_args(raw_args)
    roots = _parse_roots(a.roots.strip() or os.environ.get("RSI_BOARD_ROOTS"), DEFAULT_SCAN_ROOTS)
    payload = export_gen1_archive(
        roots, Path(a.output).expanduser(),
        systemd_discoverer=None if a.no_systemd else discover_systemd_runs,
        include_details=not a.summary_only,
    )
    print(json.dumps({
        "schema": payload["schema"], "archive_mode": payload.get("archive_mode"),
        "output": str(Path(a.output).expanduser()), "details_dir": payload.get("details_dir"),
        "run_count": payload["run_count"], "competition_count": payload["competition_count"],
        "frozen_at_iso": payload["frozen_at_iso"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
