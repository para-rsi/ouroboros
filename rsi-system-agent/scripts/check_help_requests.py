#!/usr/bin/env python3
"""Zero-token remote check (and optional resolve) CLI for RSI help requests.

Check mode exit codes (designed for Mac SSH pre-check automation):
  - 0: Wakeup needed — at least one `open` help request exists, OR an error/exception occurred
       (missing target path, unreadable file, malformed JSONL, unexpected exception).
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
import fcntl
import json
import os
from pathlib import Path
import re
import sys
import time

HELP_REQUESTS_REL = Path('control') / 'HELP_REQUESTS.jsonl'
HELP_REQUESTS_LOCK_NAME = 'HELP_REQUESTS.lock'

_CREDENTIAL_PATTERNS = (
    (re.compile(r'(?i)(authorization\s*[:=]\s*(?:bearer|basic|token)\s+)[^\s,;\]"\']+'), r'\1[REDACTED]'),
    (re.compile(r'(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{8,}'), r'\1[REDACTED]'),
    (re.compile(r'(https?://)([^/\s:@]+):([^/\s@]+)@'), r'\1[REDACTED]:[REDACTED]@'),
    (re.compile(r'\b(?:sk|pk)-[A-Za-z0-9_-]{12,}\b'), '[REDACTED]'),
    (re.compile(r'\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{12,}\b'), '[REDACTED]'),
    (re.compile(r'\bhf_[A-Za-z0-9]{12,}\b'), '[REDACTED]'),
    (re.compile(r'\bKGAT_[A-Za-z0-9_-]{8,}\b'), '[REDACTED]'),
    (re.compile(r'\bAIza[0-9A-Za-z_-]{20,}\b'), '[REDACTED]'),
    (
        re.compile(
            r'(?i)\b((?:kaggle_key|kaggle_token|api_key|apikey|access_token|auth_token|'
            r'secret_key|client_secret|password|passwd|pwd|private_key|token|secret)\s*[:=]\s*)'
            r'(?:"[^"]*"|\'[^\']*\'|[^\s,;\]}]+)'
        ),
        r'\1[REDACTED]',
    ),
)


def _utc_iso(epoch: float | None = None) -> str:
    ts = time.time() if epoch is None else float(epoch)
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _redact(text: object, max_len: int = 300) -> str:
    cleaned = '' if text is None else str(text)
    for pattern, repl in _CREDENTIAL_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    if max_len > 0 and len(cleaned) > max_len:
        cleaned = cleaned[: max(0, max_len - 3)].rstrip() + '...'
    return cleaned


def load_help_requests_strict(jsonl_path: Path) -> list[dict]:
    """Read and fold HELP_REQUESTS.jsonl strictly (raise ValueError on any malformed entry)."""
    text = jsonl_path.read_text(encoding='utf-8')
    by_id: dict[str, dict] = {}
    order: list[str] = []
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise ValueError(f'{jsonl_path}:{lineno}: invalid JSON: {exc}') from exc
        if not isinstance(obj, dict):
            raise ValueError(f'{jsonl_path}:{lineno}: expected JSON object')
        status = str(obj.get('status') or '').strip().lower()
        req_id = str(obj.get('request_id') or '').strip()
        tid = str(obj.get('task_id') or '').strip()
        if not status or (not req_id and not tid):
            raise ValueError(f'{jsonl_path}:{lineno}: missing status or request_id/task_id')

        if not req_id and tid:
            matched = [by_id[k] for k in order if by_id[k].get('task_id') == tid and by_id[k].get('status') == 'open']
            if matched and status != 'open':
                for rec in matched:
                    for key, val in obj.items():
                        if key == 'request_id':
                            continue
                        if val is not None or key == 'status':
                            rec[key] = val
                    rec['status'] = status
                continue
            req_id = f'help-{tid}'

        if req_id in by_id:
            rec = by_id[req_id]
            for key, val in obj.items():
                if val is not None or key == 'status':
                    rec[key] = val
            rec['status'] = status
        else:
            rec = dict(obj)
            rec['request_id'] = req_id
            rec['status'] = status
            by_id[req_id] = rec
            order.append(req_id)
    return [by_id[k] for k in order]


def discover_help_files(targets: list[str]) -> list[Path]:
    """Discover HELP_REQUESTS.jsonl files under run dirs, competition dirs, wave dirs, or direct files."""
    if not targets:
        raise ValueError('At least one run/wave directory or HELP_REQUESTS.jsonl path is required')
    found: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            found.append(rp)

    for raw in targets:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f'Target path does not exist: {p}')
        if p.is_file():
            _add(p)
            continue
        if not p.is_dir():
            raise ValueError(f'Target path is neither file nor directory: {p}')

        direct = p / HELP_REQUESTS_REL
        nested_run = p / 'run' / HELP_REQUESTS_REL
        if direct.is_file():
            _add(direct)
        if nested_run.is_file():
            _add(nested_run)

        for child in sorted(p.iterdir()):
            if not child.is_dir() or child.name.startswith('.') or child.name == '_source':
                continue
            c_run = child / 'run' / HELP_REQUESTS_REL
            c_dir = child / HELP_REQUESTS_REL
            if c_run.is_file():
                _add(c_run)
            elif c_dir.is_file():
                _add(c_dir)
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


def _resolve_target_jsonl(target: str) -> Path:
    p = Path(target)
    if p.is_file():
        return p
    if (p / HELP_REQUESTS_REL).is_file():
        return p / HELP_REQUESTS_REL
    if (p / 'run' / HELP_REQUESTS_REL).is_file():
        return p / 'run' / HELP_REQUESTS_REL
    raise FileNotFoundError(f'HELP_REQUESTS.jsonl not found under: {p}')


def _do_resolve(args: argparse.Namespace) -> int:
    try:
        path = _resolve_target_jsonl(args.resolve)
        lock_p = path.parent / HELP_REQUESTS_LOCK_NAME
        with lock_p.open('a', encoding='utf-8') as lock_fh:
            fcntl.flock(lock_fh, fcntl.LOCK_EX)
            try:
                records = load_help_requests_strict(path)
                matches = [
                    r for r in records
                    if r.get('status') == 'open'
                    and (r.get('request_id') == args.id or r.get('task_id') == args.id)
                ]
                if not matches:
                    print(f'[HELP_RESOLVE ERROR] No open help request matching {args.id!r} in {path}', file=sys.stderr)
                    return 2
                for rec in matches:
                    if rec.get('requires_boss_approval') and args.status == 'resolved' and not args.boss_approved:
                        print(
                            f"[HELP_RESOLVE BLOCKED] {rec['request_id']} ({rec.get('task_id')}) requires explicit "
                            f'boss approval; pass --boss-approved only after boss approves.',
                            file=sys.stderr,
                        )
                        return 2
                ts = time.time()
                iso = _utc_iso(ts)
                with path.open('a', encoding='utf-8') as fh:
                    for rec in matches:
                        patch = {
                            'schema_version': 1,
                            'request_id': rec['request_id'],
                            'task_id': rec.get('task_id'),
                            'status': args.status,
                            'resolution': _redact(args.resolution, 500) if args.resolution else None,
                            'resolved_by': _redact(args.by or 'operator', 80),
                            'resolved_at': iso,
                            'resolved_epoch': round(ts, 3),
                            'resume_hint': _redact(args.resume_hint, 400) if args.resume_hint else None,
                        }
                        if rec.get('requires_boss_approval') and args.boss_approved:
                            patch['boss_approved'] = True
                        fh.write(json.dumps(patch, ensure_ascii=False) + '\n')
                    fh.flush()
                    os.fsync(fh.fileno())
            finally:
                fcntl.flock(lock_fh, fcntl.LOCK_UN)
        ids = ','.join(str(r['request_id']) for r in matches)
        print(f'[HELP_RESOLVE OK] status={args.status} ids={ids} file={path}')
        return 0
    except Exception as exc:
        print(f'[HELP_RESOLVE ERROR] {type(exc).__name__}: {exc}', file=sys.stderr)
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
                    open_items.append({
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
                    })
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
                    boss_tag = ' [BOSS_APPROVAL]' if item['requires_boss_approval'] else ''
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
        if as_json:
            print(json.dumps({
                'status': 'error',
                'checked_at': now_utc,
                'error_type': type(exc).__name__,
                'error': str(exc),
            }, ensure_ascii=False))
        else:
            print(f'[HELP_CHECK ERROR {now_utc}] {type(exc).__name__}: {exc}')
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
