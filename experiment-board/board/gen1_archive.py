"""Freeze/archive snapshot exporter & loader for historical Gen 1 RSI runs."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from board.anomalies import detect_anomalies
from board.discovery import DiscoveredRun, SystemdUnitInfo, discover_disk_runs, discover_runs, discover_systemd_runs
from board.parser import parse_run_summary

SCHEMA_VERSION = "rsi-gen1-archive-v1"
DEFAULT_ARCHIVE_PATH = Path(__file__).resolve().parent.parent / "archive" / "gen1_runs_snapshot.json"


def _finite_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _is_better_score(cand: float, current: Optional[float], mode: str) -> bool:
    if current is None:
        return True
    if str(mode or "max").strip().lower() == "min":
        return cand < current
    return cand > current


def _strip_live_telemetry(summary: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(summary)
    gpu_binding = out.get("gpu_binding")
    if isinstance(gpu_binding, dict):
        gb_copy = dict(gpu_binding)
        slots = gb_copy.get("slots")
        if isinstance(slots, list):
            clean_slots = []
            for slot in slots:
                if isinstance(slot, dict):
                    s_copy = dict(slot)
                    s_copy.pop("live", None)
                    clean_slots.append(s_copy)
                else:
                    clean_slots.append(slot)
            gb_copy["slots"] = clean_slots
        out["gpu_binding"] = gb_copy
    return out


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def export_gen1_archive(
    roots: Sequence[str],
    output_path: Path,
    *,
    systemd_discoverer: Optional[Callable[[], List[SystemdUnitInfo]]] = discover_systemd_runs,
    disk_discoverer: Optional[Callable[[Iterable[str]], List[str]]] = discover_disk_runs,
    now: Optional[float] = None,
    cost_tail_bytes: int = 262144,
    stall_threshold_seconds: int = 1200,
    deadline_warning_seconds: int = 2700,
) -> Dict[str, Any]:
    """Scan Gen 1 roots once and write a self-contained frozen JSON snapshot."""
    now_ts = float(time.time() if now is None else now)
    root_list = [str(r) for r in roots if str(r or "").strip()]
    systemd_units = systemd_discoverer() if systemd_discoverer is not None else []
    disk_dirs = disk_discoverer(root_list) if disk_discoverer is not None else []
    discovered_runs = discover_runs(
        root_list,
        systemd_units=systemd_units,
        disk_run_dirs=disk_dirs,
    )
    discovered_runs = sorted(discovered_runs, key=lambda d: d.run_id)

    runs_out: List[Dict[str, Any]] = []
    discovered_out: List[Dict[str, str]] = []
    comp_stats: Dict[str, Dict[str, Any]] = {}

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
            {
                "run_id": d.run_id,
                "run_dir": d.run_dir,
                "exp_dir": d.exp_dir,
                "batch": d.batch,
                "name": d.name,
            }
        )

        slug = str(clean.get("competition") or "").strip()
        if slug:
            entry = comp_stats.setdefault(
                slug,
                {"run_count": 0, "latest_activity_epoch": None, "best_score": None},
            )
            entry["run_count"] += 1
            act = _finite_float(clean.get("last_activity_epoch")) or _finite_float(clean.get("started_epoch"))
            if act is not None and (entry["latest_activity_epoch"] is None or act > entry["latest_activity_epoch"]):
                entry["latest_activity_epoch"] = act
            pub = _finite_float(clean.get("best_public_score"))
            if pub is not None and _is_better_score(pub, entry["best_score"], str(clean.get("metric_mode") or "max")):
                entry["best_score"] = pub

    frozen_iso = datetime.fromtimestamp(now_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "frozen_at": round(now_ts, 3),
        "frozen_at_iso": frozen_iso,
        "roots": root_list,
        "run_count": len(runs_out),
        "competition_count": len(comp_stats),
        "competitions": dict(sorted(comp_stats.items())),
        "discovered": discovered_out,
        "runs": runs_out,
    }
    _atomic_write_json(Path(output_path), payload)
    return payload


def load_gen1_archive(
    path: Optional[Path],
) -> Optional[Tuple[List[Dict[str, Any]], Dict[str, DiscoveredRun], Dict[str, Any]]]:
    """Load a frozen Gen 1 snapshot, returning (runs, discovered_by_id, meta) or None."""
    if path is None:
        return None
    p = Path(path)
    try:
        if p.is_symlink() or not p.is_file():
            return None
        doc = json.loads(p.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA_VERSION:
        return None
    raw_runs = doc.get("runs")
    if not isinstance(raw_runs, list):
        return None

    runs = [dict(r) for r in raw_runs if isinstance(r, dict)]
    discovered_by_id: Dict[str, DiscoveredRun] = {}
    raw_disc = doc.get("discovered")
    if isinstance(raw_disc, list):
        for item in raw_disc:
            if not isinstance(item, dict):
                continue
            rid = str(item.get("run_id") or "").strip()
            rdir = str(item.get("run_dir") or "").strip()
            if not rid or not rdir:
                continue
            discovered_by_id[rid] = DiscoveredRun(
                run_id=rid,
                run_dir=rdir,
                exp_dir=str(item.get("exp_dir") or rdir),
                batch=str(item.get("batch") or ""),
                name=str(item.get("name") or rid),
                systemd=None,
            )

    comp_count = doc.get("competition_count")
    if not isinstance(comp_count, int):
        comp_count = len({str(r.get("competition") or "") for r in runs if r.get("competition")})

    meta = {
        "frozen": True,
        "schema": SCHEMA_VERSION,
        "path": str(p.resolve()),
        "frozen_at": doc.get("frozen_at"),
        "frozen_at_iso": doc.get("frozen_at_iso"),
        "run_count": len(runs),
        "competition_count": comp_count,
    }
    return runs, discovered_by_id, meta


def main(argv: Optional[Sequence[str]] = None) -> int:
    from board.config import DEFAULT_SCAN_ROOTS, _parse_roots

    parser = argparse.ArgumentParser(description="Export frozen Gen 1 RSI run archive snapshot.")
    parser.add_argument("--output", default=str(DEFAULT_ARCHIVE_PATH), help="Output JSON snapshot path.")
    parser.add_argument(
        "--roots",
        default="",
        help="Comma-separated Gen 1 scan roots (defaults to RSI_BOARD_ROOTS or DEFAULT_SCAN_ROOTS).",
    )
    parser.add_argument("--no-systemd", action="store_true", help="Skip systemd --user unit discovery.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    roots = _parse_roots(args.roots.strip() or os.environ.get("RSI_BOARD_ROOTS"), DEFAULT_SCAN_ROOTS)
    payload = export_gen1_archive(
        roots,
        Path(args.output).expanduser(),
        systemd_discoverer=None if args.no_systemd else discover_systemd_runs,
    )
    print(
        json.dumps(
            {
                "schema": payload["schema"],
                "output": str(Path(args.output).expanduser()),
                "run_count": payload["run_count"],
                "competition_count": payload["competition_count"],
                "frozen_at_iso": payload["frozen_at_iso"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
