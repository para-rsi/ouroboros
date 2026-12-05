#!/usr/bin/env python3
"""Zero-token remote check (and optional resolve) CLI for RSI help requests.

Check mode exit codes (designed for Mac SSH pre-check automation):
  - 0: Wakeup needed — at least one `open` help request exists (including sensitive items
       missing `boss_approved: true`), OR an error/exception occurred (missing target path,
       ELOOP/ENOTDIR, non-regular log path, empty/truncated log, invalid status, malformed
       JSONL, unreadable file, unexpected exception).
  - 1: Healthy / no-op — all targets exist, parsed cleanly, and 0 `open` help requests remain.

Examples:
  python3 scripts/check_help_requests.py /path/to/wave-20261205
  python3 scripts/check_help_requests.py /path/to/enveda-r6/run /path/to/ntl-r5/run
  python3 scripts/check_help_requests.py --resolve /path/to/enveda-r6/run --id help-r6-t02-1 \\
      --resolution "Staged missing bundle and isolated scorer" --by "kaggle-session"
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import time

HELP_REQUESTS_REL = Path('control') / 'HELP_REQUESTS.jsonl'


def _load_director_help():
    module_path = Path(__file__).resolve().parent.parent / 'integrations' / 'kaggle-auto' / 'director_help.py'
    spec = importlib.util.spec_from_file_location('_rsi_director_help', module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Unable to load director_help module from {module_path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_DH = _load_director_help()


def _utc_iso(epoch: float | None = None) -> str:
    ts = time.time() if epoch is None else float(epoch)
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _redact(text: object, max_len: int = 300) -> str:
    return _DH.redact_credentials(text, max_len=max_len)


def load_help_requests_strict(jsonl_path: Path) -> list[dict]:
    """Read and fold HELP_REQUESTS.jsonl strictly using the shared director_help rules."""
    return _DH.load_help_requests(jsonl_path, strict=True)


def _probe_help_file(candidate: Path) -> Path | None:
    """Explicitly stat a candidate log path; only FileNotFoundError means 'not yet created'."""
    try:
        st = os.stat(candidate)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f'Help requests path is not a regular file: {candidate}')
    return candidate


def discover_help_files(targets: list[str]) -> list[Path]:
    """Discover HELP_REQUESTS.jsonl files under run dirs, competition dirs, wave dirs, or direct files."""
    if not targets:
        raise ValueError('At least one run/wave directory or HELP_REQUESTS.jsonl path is required')
    found: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        rp = p.resolve(strict=True)
        if rp not in seen:
            seen.add(rp)
            found.append(rp)

    for raw in targets:
        p = Path(raw)
        st = os.stat(p)
        if stat.S_ISREG(st.st_mode):
            _add(p)
            continue
        if not stat.S_ISDIR(st.st_mode):
            raise ValueError(f'Target path is neither regular file nor directory: {p}')

        for candidate in (p / HELP_REQUESTS_REL, p / 'run' / HELP_REQUESTS_REL):
            probed = _probe_help_file(candidate)
            if probed is not None:
                _add(probed)

        for child in sorted(p.iterdir()):
            if child.name.startswith('.') or child.name == '_source':
                continue
            child_st = os.stat(child)
            if not stat.S_ISDIR(child_st.st_mode):
                continue
            for candidate in (child / 'run' / HELP_REQUESTS_REL, child / HELP_REQUESTS_REL):
                probed = _probe_help_file(candidate)
                if probed is not None:
                    _add(probed)
    return found


def _run_label(jsonl_path: Path) -> str:
    # Typical layout: .../<comp>/run/control/HELP_REQUESTS.jsonl -> <comp>
    try:
        ctrl = jsonl_path.parent
        run_dir = ctrl.parent
        if run_dir.name == 'run' and run_dir.parent.name:
            return run_dir.parent.name
        return run_dir.name or str(jsonl_path)
    except Exception:
        return str(jsonl_path)


def _do_resolve(args: argparse.Namespace) -> int:
    try:
        updated = _DH.resolve_help_request(
            args.resolve,
            args.id,
            resolution=args.resolution,
            resolved_by=args.by or 'operator',
            resume_hint=args.resume_hint,
            status=args.status,
            boss_approved=bool(args.boss_approved),
        )
        ids = ','.join(str(r['request_id']) for r in updated)
        path = _DH.resolve_jsonl_path(args.resolve)
        print(f'[HELP_RESOLVE OK] status={args.status} ids={ids} file={path}')
        return 0
    except PermissionError as exc:
        print(f'[HELP_RESOLVE BLOCKED] {_redact(exc, 300)}', file=sys.stderr)
        return 2
    except Exception as exc:
        print(f'[HELP_RESOLVE ERROR] {type(exc).__name__}: {_redact(exc, 300)}', file=sys.stderr)
        return 2


def _do_check(targets: list[str], *, as_json: bool = False) -> int:
    now_utc = _utc_iso()
    try:
        files = discover_help_files(targets)
        open_items: list[dict] = []
        resolved_count = 0
        other_count = 0
        for fpath in files:
            records = load_help_requests_strict(fpath)
            run_lbl = _run_label(fpath)
            for rec in records:
                st = str(rec.get('status') or '').lower()
                if st == 'open':
                    item = {
                        'run': run_lbl,
                        'file': str(fpath),
                        'request_id': rec.get('request_id'),
                        'task_id': rec.get('task_id'),
                        'line_id': rec.get('line_id'),
                        'action_owner': rec.get('action_owner') or 'operator_triage',
                        'requires_boss_approval': bool(rec.get('requires_boss_approval')),
                        'created_at': rec.get('created_at'),
                        'blocker_summary': _redact(rec.get('blocker_summary') or '', 220),
                        'unblock_steps': _redact(rec.get('unblock_steps') or '', 260),
                    }
                    if rec.get('boss_approval_missing'):
                        item['boss_approval_missing'] = True
                    open_items.append(item)
                elif st == 'resolved':
                    resolved_count += 1
                else:
                    other_count += 1

        if open_items:
            if as_json:
                print(json.dumps({
                    'status': 'open',
                    'checked_at': now_utc,
                    'open_count': len(open_items),
                    'resolved_count': resolved_count,
                    'files_scanned': len(files),
                    'open_requests': open_items,
                }, ensure_ascii=False))
            else:
                boss_n = sum(1 for x in open_items if x['requires_boss_approval'])
                print(
                    f'[HELP_CHECK OPEN {now_utc}] open={len(open_items)} boss_approval={boss_n} '
                    f'resolved={resolved_count} files={len(files)}'
                )
                for item in open_items:
                    if item.get('boss_approval_missing'):
                        boss_tag = ' [BOSS_APPROVAL_MISSING]'
                    elif item['requires_boss_approval']:
                        boss_tag = ' [BOSS_APPROVAL]'
                    else:
                        boss_tag = ''
                    print(
                        f"  - [{item['run']}] {item['request_id']} task={item['task_id']} "
                        f"owner={item['action_owner']}{boss_tag} at={item['created_at']}"
                    )
                    print(f"    stuck: {item['blocker_summary']}")
                    if item['unblock_steps']:
                        print(f"    unblock: {item['unblock_steps']}")
                    print(f"    file: {item['file']}")
            return 0

        if as_json:
            print(json.dumps({
                'status': 'none',
                'checked_at': now_utc,
                'open_count': 0,
                'resolved_count': resolved_count,
                'other_count': other_count,
                'files_scanned': len(files),
            }, ensure_ascii=False))
        else:
            print(
                f'[HELP_CHECK NONE {now_utc}] open=0 resolved={resolved_count} '
                f'files={len(files)}'
            )
        return 1
    except Exception as exc:
        err_msg = _redact(exc, 300)
        if as_json:
            print(json.dumps({
                'status': 'error',
                'checked_at': now_utc,
                'error_type': type(exc).__name__,
                'error': err_msg,
            }, ensure_ascii=False))
        else:
            print(f'[HELP_CHECK ERROR {now_utc}] {type(exc).__name__}: {err_msg}')
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Check or resolve RSI blocked-task help requests.')
    parser.add_argument('paths', nargs='*', help='Run dirs, wave dirs, or HELP_REQUESTS.jsonl files to check.')
    parser.add_argument('--json', action='store_true', help='Emit JSON output in check mode.')
    parser.add_argument('--resolve', metavar='TARGET', help='Resolve an open request under TARGET (run dir or jsonl).')
    parser.add_argument('--id', help='Request ID or task ID to resolve (used with --resolve).')
    parser.add_argument('--resolution', default='', help='What was done to unblock the task.')
    parser.add_argument('--by', default='operator', help='Who resolved the request.')
    parser.add_argument('--resume-hint', default='', help='Optional hint passed to Director for resumption.')
    parser.add_argument('--status', choices=('resolved', 'dismissed'), default='resolved')
    parser.add_argument('--boss-approved', action='store_true', help='Confirm explicit boss approval for sensitive items.')
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        # In check mode, any invocation/argument error should wake (exit 0) unless --help succeeded.
        if exc.code == 0:
            return 0
        print(f'[HELP_CHECK ERROR {_utc_iso()}] ArgumentError: invalid CLI invocation (code={exc.code})')
        return 0

    if args.resolve:
        if not args.id:
            print('[HELP_RESOLVE ERROR] --id is required with --resolve', file=sys.stderr)
            return 2
        return _do_resolve(args)
    return _do_check(args.paths, as_json=args.json)


if __name__ == '__main__':
    raise SystemExit(main())
