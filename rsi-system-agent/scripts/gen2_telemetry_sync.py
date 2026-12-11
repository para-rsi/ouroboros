#!/usr/bin/env python3
"""Idempotent backfill & live-sync CLI for Gen 2 unified Pi telemetry export.

Scans Host Gen 2 run directories (archived `trajectory/model-relay-summary.jsonl`,
Outer-U `.host-staging/outer-u-relay.jsonl`, and live/private
`~/.local/state/gen2-host/<run_id>/model-relay.jsonl`) and exports one deduplicated
Pi-compatible session JSONL per run into `<export_dir>/<safe_run_id>.jsonl`
(default: `/mnt/zt/disk4/.telemetry/pi-sessions`).

Safe to run repeatedly alongside live ModelRelay dual-writes: deterministic entry IDs
and advisory file locks guarantee zero duplicate rows and leave unchanged files untouched.
"""

from __future__ import annotations

import argparse
from contextlib import suppress
import json
import os
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from integrations.gen2_thin.telemetry_export import (
    DEFAULT_CWD_FALLBACK,
    default_telemetry_dir,
    iter_relay_jsonl_rows,
    safe_run_id,
    sync_relay_rows_to_pi_session,
)

DEFAULT_DISK4_ROOT = Path("/mnt/zt/disk4")
DEFAULT_STATE_ROOT = Path.home() / ".local/state/gen2-host"

_SKIP_DIR_NAMES = frozenset({
    "work",
    ".pi-scratch",
    "runtimes",
    "runtimes-manifests",
    "caches",
    ".telemetry",
    "candidate",
    "candidates",
    "evaluations",
    "node_modules",
    ".venv",
    ".git",
    "__pycache__",
    "scratch",
    "dr",
})


def _resolve_private_run_dir(private_run_dir: Path, run_id: str, disk4_roots: list[Path]) -> Path | None:
    """Resolve the host run_dir for a private state directory (for clean project attribution)."""
    run_json = private_run_dir / "RUN.json"
    if run_json.is_file():
        with suppress(OSError, ValueError):
            data = json.loads(run_json.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for key in ("run", "run_path"):
                    val = data.get(key)
                    if isinstance(val, str) and val.strip():
                        return Path(val.strip())
    for root in disk4_roots:
        for sub in ("rsi-competition-20261126", "rsi-replay-eval-20261205/traffic-flow/gen2-runs"):
            cand = root / sub / run_id
            if cand.is_dir():
                return cand
    return None


def discover_gen2_relay_sources(
    *,
    disk4_roots: list[Path],
    state_root: Path | None,
    max_depth: int = 5,
) -> dict[str, dict[str, Any]]:
    """Discover all Gen 2 relay JSONL sources grouped by canonical safe_run_id.

    Returns `{safe_run_id: {"run_dir": Path | None, "sources": [Path, ...]}}`.
    """
    runs: dict[str, dict[str, Any]] = {}

    def register(run_id: str, source_path: Path, run_dir: Path | None) -> None:
        rid = safe_run_id(run_id)
        entry = runs.setdefault(rid, {"run_dir": None, "sources": []})
        if source_path not in entry["sources"]:
            entry["sources"].append(source_path)
        if run_dir is not None and entry["run_dir"] is None:
            entry["run_dir"] = run_dir

    # 1. Scan disk4 roots (targeted os.walk avoiding massive work/runtime subtrees)
    for root in disk4_roots:
        if not root.is_dir():
            continue
        root_depth = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
            current = Path(dirpath)
            depth = len(current.parts) - root_depth
            if depth >= max_depth:
                dirnames[:] = []
            else:
                dirnames[:] = sorted(
                    d for d in dirnames
                    if d not in _SKIP_DIR_NAMES and not d.startswith("gen2-wave-b-")
                )
            if current.name == "trajectory" and "model-relay-summary.jsonl" in filenames:
                run_dir = current.parent
                register(run_dir.name, current / "model-relay-summary.jsonl", run_dir)
            elif current.name == ".host-staging" and "outer-u-relay.jsonl" in filenames:
                run_dir = current.parent
                register(run_dir.name, current / "outer-u-relay.jsonl", run_dir)

    # 2. Scan live/private Host state root (~/.local/state/gen2-host/<run_id>/model-relay.jsonl)
    if state_root is not None and state_root.is_dir():
        for child in sorted(state_root.iterdir()):
            if not child.is_dir() or child.name.startswith("_"):
                continue
            relay_file = child / "model-relay.jsonl"
            if relay_file.is_file():
                run_dir = _resolve_private_run_dir(child, child.name, disk4_roots)
                register(child.name, relay_file, run_dir)

    return runs


def sync_all_gen2_telemetry(
    *,
    export_dir: Path | None = None,
    disk4_roots: list[Path] | None = None,
    state_root: Path | None = DEFAULT_STATE_ROOT,
    dry_run: bool = False,
) -> dict[str, Any]:
    resolved_export = export_dir if export_dir is not None else default_telemetry_dir()
    roots = disk4_roots if disk4_roots is not None else [DEFAULT_DISK4_ROOT]
    discovered = discover_gen2_relay_sources(disk4_roots=roots, state_root=state_root)
    results: list[dict[str, Any]] = []
    totals = {"runs_discovered": len(discovered), "runs_exported": 0, "created": 0, "appended": 0, "unchanged": 0, "records_written": 0}

    for rid in sorted(discovered):
        info = discovered[rid]
        sources: list[Path] = info["sources"]
        run_dir = info["run_dir"] or Path(DEFAULT_CWD_FALLBACK)
        rows = iter_relay_jsonl_rows(sources)
        res = sync_relay_rows_to_pi_session(
            rid,
            rows,
            run_dir=run_dir,
            export_dir=resolved_export,
            dry_run=dry_run,
        )
        res["sources"] = [str(p) for p in sources]
        res["cwd"] = str(run_dir)
        results.append(res)
        action = res.get("action")
        if res.get("total_records", 0) > 0:
            totals["runs_exported"] += 1
        if action in ("created", "would_create"):
            totals["created"] += 1
        elif action in ("appended", "would_append"):
            totals["appended"] += 1
        elif action == "unchanged":
            totals["unchanged"] += 1
        totals["records_written"] += int(res.get("written") or 0)

    return {
        "export_dir": str(resolved_export) if resolved_export is not None else None,
        "dry_run": dry_run,
        "totals": totals,
        "runs": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backfill and incrementally sync Gen 2 relay telemetry to Pi JSONL.")
    parser.add_argument("--export-dir", type=Path, default=None, help="Target Pi sessions directory (default: $GEN2_TELEMETRY_PI_SESSIONS_DIR or /mnt/zt/disk4/.telemetry/pi-sessions)")
    parser.add_argument("--disk4-root", type=Path, action="append", dest="disk4_roots", help="Disk root to scan for Gen 2 runs (repeatable; default: /mnt/zt/disk4)")
    parser.add_argument("--state-root", type=Path, default=DEFAULT_STATE_ROOT, help="Host private state root (default: ~/.local/state/gen2-host)")
    parser.add_argument("--no-state-root", action="store_true", help="Skip scanning ~/.local/state/gen2-host")
    parser.add_argument("--dry-run", action="store_true", help="Inspect without writing files")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary to stdout")
    args = parser.parse_args(argv)

    summary = sync_all_gen2_telemetry(
        export_dir=args.export_dir,
        disk4_roots=args.disk4_roots if args.disk4_roots else [DEFAULT_DISK4_ROOT],
        state_root=None if args.no_state_root else args.state_root,
        dry_run=args.dry_run,
    )
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        t = summary["totals"]
        print(
            f"gen2_telemetry_sync: export_dir={summary['export_dir']} "
            f"runs={t['runs_exported']}/{t['runs_discovered']} "
            f"created={t['created']} appended={t['appended']} unchanged={t['unchanged']} "
            f"written={t['records_written']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
