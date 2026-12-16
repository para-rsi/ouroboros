#!/usr/bin/env python3
"""Zero-token remote check (and optional resolve) CLI for RSI help requests."""
from __future__ import annotations
import argparse, datetime as dt, importlib.util, json, os, stat, sys, time
from pathlib import Path
HELP_REQUESTS_REL = Path("control") / "HELP_REQUESTS.jsonl"
_spec = importlib.util.spec_from_file_location("_rsi_help_protocol", Path(__file__).resolve().parent.parent / "integrations/ouroboros_ops/help_protocol.py")
_DH = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_DH)
_utc_iso = lambda ep=None: dt.datetime.fromtimestamp(time.time() if ep is None else float(ep), tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
_redact = lambda t, n=300: _DH.redact_credentials(t, max_len=n)
load_help_requests_strict = lambda p: _DH.load_help_requests(p, strict=True)
def discover_help_files(targets):
    if not targets:
        raise ValueError("At least one run/wave directory or HELP_REQUESTS.jsonl path is required")
    found, seen = [], set()
    for raw in targets:
        p, st = Path(raw), os.stat(Path(raw))
        cands = [p] if stat.S_ISREG(st.st_mode) else ([cand for base in [p, *(ch for ch in sorted(p.iterdir()) if not ch.name.startswith(".") and ch.name != "_source" and stat.S_ISDIR(os.stat(ch).st_mode))] for cand in (base / HELP_REQUESTS_REL, base / "run" / HELP_REQUESTS_REL) if cand.exists()] if stat.S_ISDIR(st.st_mode) else (_ for _ in ()).throw(ValueError(f"Unsupported target: {p}")))
        for cand in cands:
            if not stat.S_ISREG(os.stat(cand).st_mode):
                raise ValueError(f"Help requests path is not a regular file: {cand}")
            if (rp := cand.resolve(strict=True)) not in seen:
                seen.add(rp)
                found.append(rp)
    return found
def main(argv=None):
    ap = argparse.ArgumentParser(description="Check or resolve RSI blocked-task help requests.")
    ap.add_argument("paths", nargs="*")
    [ap.add_argument(f, action="store_true") for f in ("--json", "--boss-approved")]
    [ap.add_argument(f, default=d) for f, d in (("--resolve", None), ("--id", None), ("--resolution", ""), ("--by", "operator"), ("--resume-hint", ""))]
    ap.add_argument("--status", choices=("resolved", "dismissed"), default="resolved")
    try:
        a = ap.parse_args(argv)
    except SystemExit as exc:
        exc.code != 0 and print(f"[HELP_CHECK ERROR {_utc_iso()}] ArgumentError: code={exc.code}")
        return 0
    if a.resolve:
        try:
            if not a.id:
                raise ValueError("--id is required with --resolve")
            upd = _DH.resolve_help_request(a.resolve, a.id, resolution=a.resolution, resolved_by=a.by or "operator", resume_hint=a.resume_hint, status=a.status, boss_approved=bool(a.boss_approved))
            print(f"[HELP_RESOLVE OK] status={a.status} ids={','.join(str(r['request_id']) for r in upd)} file={_DH.resolve_jsonl_path(a.resolve)}")
            return 0
        except Exception as exc:
            print(f"[HELP_RESOLVE {'BLOCKED' if isinstance(exc, PermissionError) else f'ERROR] {type(exc).__name__}:'} {_redact(exc)}", file=sys.stderr)
            return 2
    now = _utc_iso()
    try:
        files, open_items, res_n, oth_n = discover_help_files(a.paths), [], 0, 0
        for fp in files:
            rd = fp.parent.parent
            lbl = rd.parent.name if rd.name == "run" and rd.parent.name else (rd.name or str(fp))
            for r in load_help_requests_strict(fp):
                if (st := str(r.get("status") or "").lower()) == "open":
                    open_items.append({"run": lbl, "file": str(fp), "request_id": r.get("request_id"), "task_id": r.get("task_id"), "line_id": r.get("line_id"), "action_owner": r.get("action_owner") or "operator_triage", "requires_boss_approval": bool(r.get("requires_boss_approval")), "created_at": r.get("created_at"), "blocker_summary": _redact(r.get("blocker_summary") or "", 220), "unblock_steps": _redact(r.get("unblock_steps") or "", 260), **({"boss_approval_missing": True} if r.get("boss_approval_missing") else {})})
                else:
                    res_n, oth_n = (res_n + 1, oth_n) if st == "resolved" else (res_n, oth_n + 1)
        payload = {"status": "open" if open_items else "none", "checked_at": now, "open_count": len(open_items), "resolved_count": res_n, "files_scanned": len(files), **({"open_requests": open_items} if open_items else {"other_count": oth_n})}
        print(json.dumps(payload, ensure_ascii=False) if a.json else (f"[HELP_CHECK OPEN {now}] open={len(open_items)} resolved={res_n} files={len(files)}\n" + "\n".join(f"  - [{x['run']}] {x['request_id']} task={x['task_id']} {x['blocker_summary']}" for x in open_items) if open_items else f"[HELP_CHECK NONE {now}] open=0 resolved={res_n} files={len(files)}"))
        return 0 if open_items else 1
    except Exception as exc:
        print(json.dumps({"status": "error", "checked_at": now, "error_type": type(exc).__name__, "error": _redact(exc)}, ensure_ascii=False) if a.json else f"[HELP_CHECK ERROR {now}] {type(exc).__name__}: {_redact(exc)}")
        return 0
if __name__ == "__main__":
    raise SystemExit(main())
