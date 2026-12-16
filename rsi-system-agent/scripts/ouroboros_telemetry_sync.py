#!/usr/bin/env python3
"""Idempotent backfill & live-sync CLI for Gen 2 unified Pi telemetry export."""
from __future__ import annotations
import argparse, json, os, sys
from contextlib import suppress
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_ROOT)] if str(REPO_ROOT) not in sys.path else []
from integrations.ouroboros_core.telemetry_export import DEFAULT_CWD_FALLBACK, default_telemetry_dir, iter_relay_jsonl_rows, safe_run_id, sync_relay_rows_to_pi_session
DEFAULT_DISK4_ROOT, DEFAULT_STATE_ROOT = Path("/mnt/zt/disk4"), Path.home() / ".local/state/gen2-host"
_SKIP = frozenset({"work", ".pi-scratch", "runtimes", "runtimes-manifests", "caches", ".telemetry", "candidate", "candidates", "evaluations", "node_modules", ".venv", ".git", "__pycache__", "scratch", "dr"})
def _resolve_private_run_dir(priv, rid, roots):
    with suppress(OSError, ValueError):
        if (priv / "RUN.json").is_file() and isinstance(d := json.loads((priv / "RUN.json").read_text("utf-8")), dict):
            if (v := next((d[k].strip() for k in ("run", "run_path") if isinstance(d.get(k), str) and d[k].strip()), None)):
                return Path(v)
    return next((r / s / rid for r in roots for s in ("rsi-competition-20261126", "rsi-replay-eval-20261205/traffic-flow/gen2-runs") if (r / s / rid).is_dir()), None)
def discover_gen2_relay_sources(*, disk4_roots, state_root, max_depth=5):
    runs = {}
    def reg(rid, src, rdir):
        e = runs.setdefault(safe_run_id(rid), {"run_dir": None, "sources": []})
        src not in e["sources"] and e["sources"].append(src)
        e["run_dir"] = e["run_dir"] or rdir
    for root in (r for r in disk4_roots if r.is_dir()):
        for dp, dns, fns in os.walk(root, topdown=True, followlinks=False):
            cur = Path(dp)
            dns[:] = [] if len(cur.parts) - len(root.parts) >= max_depth else sorted(d for d in dns if d not in _SKIP and not d.startswith("gen2-wave-b-"))
            [reg(cur.parent.name, cur / fn, cur.parent) for folder, fn in (("trajectory", "model-relay-summary.jsonl"), (".host-staging", "outer-u-relay.jsonl")) if cur.name == folder and fn in fns]
    if state_root and state_root.is_dir():
        [reg(ch.name, ch / "model-relay.jsonl", _resolve_private_run_dir(ch, ch.name, disk4_roots)) for ch in sorted(state_root.iterdir()) if ch.is_dir() and not ch.name.startswith("_") and (ch / "model-relay.jsonl").is_file()]
    return runs
def sync_all_gen2_telemetry(*, export_dir=None, disk4_roots=None, state_root=DEFAULT_STATE_ROOT, dry_run=False):
    exp, disc = (export_dir if export_dir is not None else default_telemetry_dir()), discover_gen2_relay_sources(disk4_roots=disk4_roots or [DEFAULT_DISK4_ROOT], state_root=state_root)
    results, tot = [], {"runs_discovered": len(disc), "runs_exported": 0, "created": 0, "appended": 0, "unchanged": 0, "records_written": 0}
    for rid in sorted(disc):
        info, rdir = disc[rid], disc[rid]["run_dir"] or Path(DEFAULT_CWD_FALLBACK)
        res = {**sync_relay_rows_to_pi_session(rid, iter_relay_jsonl_rows(info["sources"]), run_dir=rdir, export_dir=exp, dry_run=dry_run), "sources": [str(p) for p in info["sources"]], "cwd": str(rdir)}
        results.append(res)
        tot["runs_exported"], tot["records_written"] = tot["runs_exported"] + int(res.get("total_records", 0) > 0), tot["records_written"] + int(res.get("written") or 0)
        for k, acts in (("created", ("created", "would_create")), ("appended", ("appended", "would_append")), ("unchanged", ("unchanged",))):
            tot[k] += int(res.get("action") in acts)
    return {"export_dir": str(exp) if exp is not None else None, "dry_run": dry_run, "totals": tot, "runs": results}
def main(argv=None):
    ap = argparse.ArgumentParser(description="Sync Gen 2 relay telemetry to Pi JSONL.")
    [ap.add_argument(fl, **kw) for fl, kw in (("--export-dir", {"type": Path, "default": None}), ("--disk4-root", {"type": Path, "action": "append", "dest": "disk4_roots"}), ("--state-root", {"type": Path, "default": DEFAULT_STATE_ROOT}), ("--no-state-root", {"action": "store_true"}), ("--dry-run", {"action": "store_true"}), ("--json", {"action": "store_true"}))]
    a = ap.parse_args(argv)
    s = sync_all_gen2_telemetry(export_dir=a.export_dir, disk4_roots=a.disk4_roots or [DEFAULT_DISK4_ROOT], state_root=None if a.no_state_root else a.state_root, dry_run=a.dry_run)
    t = s["totals"]
    print(json.dumps(s, ensure_ascii=False, indent=2) if a.json else f"gen2_telemetry_sync: export_dir={s['export_dir']} runs={t['runs_exported']}/{t['runs_discovered']} created={t['created']} appended={t['appended']} unchanged={t['unchanged']} written={t['records_written']}")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
