"""Director integration with the shared Host help channel."""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import time

from rsi_agent.bridge import write_json as _write_json_atomic
from rsi_agent.help_protocol import (
    BOSS_APPROVAL_POLICY_NOTE, HELP_REQUESTS_REL, OWNER_BOSS_APPROVAL, OWNER_HOST_DATA_OR_ENV,
    OWNER_HOST_EVAL_OR_TOOLING, OWNER_OPERATOR_TRIAGE, _help_file_path, append_help_request,
    build_help_request, classify_blocker, effective_requires_boss_approval, load_help_requests,
    redact_credentials, resolve_help_request,
)

LIVE_HELP_REQUESTS_REL = 'live/HELP_REQUESTS.json'
_IO_ERROR_LOG_INTERVAL_SECONDS = 30.0
_IO_ERROR_RETRY_INTERVAL_SECONDS = 1.0


def _can_redispatch_help(controller) -> bool:
    """Only Condition D during research phase can dispatch follow-up tasks for unblocked requests."""
    return (
        controller.config.get('condition') == 'D'
        and controller.state.get('phase') == 'research'
    )


def _resumable_startpoint(controller, rec: dict) -> str:
    ws = str(rec.get('workspace') or '').strip()
    if ws and Path(ws).is_dir():
        return ws
    tid = rec.get('task_id')
    if tid and tid in controller.state.get('tasks', {}):
        t_ws = str(controller.state['tasks'][tid].get('workspace') or '').strip()
        if t_ws and Path(t_ws).is_dir():
            return t_ws
    return str((controller.root / 'inputs/startpoint').resolve())


def _empty_live_payload(controller) -> dict:
    return {
        'schema_version': 1,
        'source': str(_help_file_path(controller.root)),
        'live_path': str(controller.root / LIVE_HELP_REQUESTS_REL),
        'generated_epoch': round(time.time(), 3),
        'can_redispatch': _can_redispatch_help(controller),
        'open': [],
        'resolved_pending_resume': [],
        'resumed': [],
    }


def _build_live_payload(controller, records: list[dict]) -> dict:
    resumed_map = controller.state.get('help_requests_resumed') or {}
    can_redispatch = _can_redispatch_help(controller)
    open_items = []
    resolved_pending = []
    resumed_items = []
    for rec in records:
        st = rec.get('status')
        req_id = rec.get('request_id')
        needs_boss = effective_requires_boss_approval(rec)
        if st == 'open':
            item = {
                'request_id': req_id,
                'task_id': rec.get('task_id'),
                'line_id': rec.get('line_id'),
                'status': 'open',
                'action_owner': rec.get('action_owner') or OWNER_OPERATOR_TRIAGE,
                'requires_boss_approval': needs_boss,
                'auto_action_allowed': False if needs_boss else bool(rec.get('auto_action_allowed', False)),
                'created_at': rec.get('created_at'),
                'blocker_summary': redact_credentials(rec.get('blocker_summary') or '', max_len=400),
                'unblock_steps': redact_credentials(rec.get('unblock_steps') or '', max_len=500),
            }
            if rec.get('boss_approval_missing'):
                item['boss_approval_missing'] = True
            open_items.append(item)
        elif st == 'resolved':
            if req_id in resumed_map:
                resumed_items.append({
                    'request_id': req_id,
                    'task_id': rec.get('task_id'),
                    'line_id': rec.get('line_id'),
                    'resumed_by_task_id': resumed_map[req_id].get('resumed_by_task_id'),
                    'resolved_at': rec.get('resolved_at'),
                })
            else:
                tid = rec.get('task_id') or 'task'
                res_clean = redact_credentials(rec.get('resolution'), max_len=500) if rec.get('resolution') else None
                hint_clean = redact_credentials(rec.get('resume_hint'), max_len=400) if rec.get('resume_hint') else None
                by_clean = redact_credentials(rec.get('resolved_by'), max_len=80) if rec.get('resolved_by') else None
                pending_item = {
                    'request_id': req_id,
                    'task_id': tid,
                    'line_id': rec.get('line_id') or tid,
                    'status': 'resolved_pending_resume' if can_redispatch else 'resolved',
                    'action_owner': rec.get('action_owner'),
                    'requires_boss_approval': needs_boss,
                    'resolved_at': rec.get('resolved_at'),
                    'resolved_by': by_clean,
                    'blocker_summary': redact_credentials(rec.get('blocker_summary') or '', max_len=400),
                    'resolution': res_clean,
                    'resume_hint': hint_clean,
                }
                if 'blocker_group' in rec:
                    pending_item['requires_request_id'] = True
                if can_redispatch:
                    pending_item['resumable_startpoint'] = _resumable_startpoint(controller, rec)
                    pending_item['action_hint'] = (
                        f'Unblocked by operator; re-dispatch with a new task_id (e.g. {tid}-resume) '
                        f'reusing line_id and startpoint=resumable_startpoint.'
                    )
                    if pending_item.get('requires_request_id'):
                        pending_item['action_hint'] += f' Set resumes_help_request_id={req_id}.'
                resolved_pending.append(pending_item)
    return {
        'schema_version': 1,
        'source': str(_help_file_path(controller.root)),
        'live_path': str(controller.root / LIVE_HELP_REQUESTS_REL),
        'generated_epoch': round(time.time(), 3),
        'can_redispatch': can_redispatch,
        'open': open_items,
        'resolved_pending_resume': resolved_pending,
        'resumed': resumed_items,
    }


def _emit_help_io_error(controller, op: str, exc: BaseException, *, sig: object = None, extra: dict | None = None) -> None:
    """Log a throttled, redacted help-channel diagnostic without interrupting the main loop."""
    now = time.time()
    err_type = type(exc).__name__
    err_msg = redact_credentials(str(exc), max_len=240)
    err_key = (op, sig, err_type, err_msg)
    last_key = getattr(controller, '_last_help_error_key', None)
    last_ts = float(getattr(controller, '_last_help_error_ts', 0.0) or 0.0)
    if err_key == last_key and (now - last_ts) < _IO_ERROR_LOG_INTERVAL_SECONDS:
        return
    controller._last_help_error_key = err_key
    controller._last_help_error_ts = now
    payload = {'op': op, 'error_type': err_type, 'error': err_msg}
    if extra:
        payload.update(extra)
    try:
        controller.event('help_request.io_error', payload)
    except Exception:
        pass


def _probe_and_load_snapshot(
    controller,
    *,
    op: str,
    force: bool = False,
) -> tuple[dict, object, bool, bool]:
    """Read and validate HELP_REQUESTS.jsonl strictly; on I/O/parse error retain last good snapshot.

    Returns (payload, sig, ok, has_records).
    """
    path = _help_file_path(controller.root)
    last_good_payload = getattr(controller, '_last_good_help_payload', None)
    last_good_sig = getattr(controller, '_last_good_help_sig', object())
    last_good_has_records = bool(getattr(controller, '_last_good_help_has_records', False))
    can_redispatch = _can_redispatch_help(controller)
    resumed_keys = tuple(sorted((controller.state.get('help_requests_resumed') or {}).keys()))
    view_state_key = (can_redispatch, resumed_keys)
    last_view_state_key = getattr(controller, '_last_good_help_view_key', None)

    try:
        st = os.stat(path)
    except FileNotFoundError:
        payload = _empty_live_payload(controller)
        controller._last_good_help_sig = None
        controller._last_good_help_payload = payload
        controller._last_good_help_has_records = False
        controller._last_good_help_view_key = view_state_key
        return payload, None, True, False
    except OSError as exc:
        _emit_help_io_error(controller, op, exc, sig='stat_error')
        fallback = last_good_payload if last_good_payload is not None else _empty_live_payload(controller)
        return fallback, None, False, last_good_has_records

    if not stat.S_ISREG(st.st_mode):
        exc = ValueError(f'{path}: help requests path is not a regular file')
        _emit_help_io_error(controller, op, exc, sig='not_reg')
        fallback = last_good_payload if last_good_payload is not None else _empty_live_payload(controller)
        return fallback, None, False, last_good_has_records

    sig = (st.st_ino, st.st_mtime_ns, st.st_size)
    if not force and sig == last_good_sig and view_state_key == last_view_state_key and last_good_payload is not None:
        return last_good_payload, sig, True, last_good_has_records

    # Avoid tight-loop re-reading an unchanged broken file at 20Hz; retry every 1s or immediately on stat change.
    last_bad_sig = getattr(controller, '_last_bad_help_sig', object())
    last_bad_ts = float(getattr(controller, '_last_bad_help_ts', 0.0) or 0.0)
    if not force and sig == last_bad_sig and (time.time() - last_bad_ts) < _IO_ERROR_RETRY_INTERVAL_SECONDS:
        fallback = last_good_payload if last_good_payload is not None else _empty_live_payload(controller)
        return fallback, sig, False, last_good_has_records

    try:
        records = load_help_requests(path, strict=True)
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        controller._last_bad_help_sig = sig
        controller._last_bad_help_ts = time.time()
        _emit_help_io_error(controller, op, exc, sig=sig)
        fallback = last_good_payload if last_good_payload is not None else _empty_live_payload(controller)
        return fallback, sig, False, last_good_has_records

    controller._last_bad_help_sig = object()
    payload = _build_live_payload(controller, records)
    has_records = bool(records)
    controller._last_good_help_sig = sig
    controller._last_good_help_payload = payload
    controller._last_good_help_has_records = has_records
    controller._last_good_help_view_key = view_state_key
    return payload, sig, True, has_records


def read_help_snapshot(controller, *, force: bool = False) -> dict:
    """Strictly read-only snapshot for views/BOARD/prompts (never mutates seen_resolved or revision)."""
    try:
        payload, _, _, _ = _probe_and_load_snapshot(controller, op='read_snapshot', force=force)
        return payload
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        _emit_help_io_error(controller, 'read_snapshot', exc)
        cached = getattr(controller, '_last_good_help_payload', None)
        return cached if cached is not None else _empty_live_payload(controller)


def record_blocked_help_request(controller, tid: str, entry: dict, result: dict) -> dict | None:
    """Emit a structured help request when an Executor returns status=blocked (fault-isolated)."""
    if not isinstance(result, dict) or result.get('status') != 'blocked':
        return None
    try:
        record = build_help_request(tid, entry, result, run_root=controller.root)
        saved, created = append_help_request(controller.root, record)
        if created:
            controller.event('help_request.opened', {
                'request_id': saved['request_id'],
                'task_id': saved['task_id'],
                'line_id': saved['line_id'],
                'action_owner': saved['action_owner'],
                'requires_boss_approval': saved['requires_boss_approval'],
                'file': str(_help_file_path(controller.root)),
            })
        sync_help_requests(controller, wake_director=False, force=True, save_state=False)
        return saved
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        _emit_help_io_error(controller, 'record_blocked', exc, extra={'task_id': str(tid)})
        return None


def sync_help_requests(controller, *, wake_director: bool = True, force: bool = False, save_state: bool = True) -> dict:
    """Poll control/HELP_REQUESTS.jsonl for status changes and wake Director on resolutions.

    Only consumes resolution events (updating help_requests_seen_resolved and bumping revision)
    when wake_director=True in Condition D research phase while status=='running'.
    All I/O and parse errors are isolated so the main research/closeout loop never crashes.
    """
    can_consume = (
        wake_director
        and controller.config.get('condition') == 'D'
        and controller.state.get('phase') == 'research'
        and controller.state.get('status') == 'running'
    )
    payload, sig, ok, has_records = _probe_and_load_snapshot(controller, op='sync_read', force=force)
    if not ok:
        return payload

    resumed_keys = tuple(sorted((controller.state.get('help_requests_resumed') or {}).keys()))
    sync_token = (sig, can_consume, payload.get('can_redispatch'), resumed_keys)
    last_sync_token = getattr(controller, '_last_help_sync_token', object())
    if not force and sync_token == last_sync_token:
        return payload

    newly_resolved = []
    if can_consume and payload['resolved_pending_resume']:
        seen_resolved = controller.state.setdefault('help_requests_seen_resolved', [])
        for item in payload['resolved_pending_resume']:
            req_id = item['request_id']
            if req_id not in seen_resolved:
                seen_resolved.append(req_id)
                newly_resolved.append(item)
                controller.event('help_request.resolved', {
                    'request_id': req_id,
                    'task_id': item['task_id'],
                    'line_id': item['line_id'],
                    'resolved_by': item.get('resolved_by'),
                    'resolution': item.get('resolution'),
                })

    summary = {
        'open_count': len(payload['open']),
        'resolved_pending_resume_count': len(payload['resolved_pending_resume']),
        'resumed_count': len(payload['resumed']),
        'open_ids': [r['request_id'] for r in payload['open']],
        'resolved_pending_resume_ids': [r['request_id'] for r in payload['resolved_pending_resume']],
    }
    prev_summary = controller.state.get('help_requests')
    state_changed = bool(newly_resolved) or (prev_summary != summary and (has_records or prev_summary is not None))
    live_written_ok = True
    if has_records or prev_summary is not None:
        controller.state['help_requests'] = summary
        try:
            live_p = controller.root / LIVE_HELP_REQUESTS_REL
            live_p.parent.mkdir(parents=True, exist_ok=True)
            _write_json_atomic(live_p, payload)
        except OSError as exc:
            live_written_ok = False
            _emit_help_io_error(controller, 'write_live', exc, sig=sig)

    if live_written_ok:
        controller._last_help_sync_token = sync_token

    if newly_resolved:
        if hasattr(controller, 'refresh_shared_board'):
            try:
                controller.refresh_shared_board()
            except OSError as exc:
                _emit_help_io_error(controller, 'refresh_board', exc, sig=sig)
        controller.state['revision'] += 1
        controller.state['deferred_director_wake'] = False
        if save_state:
            try:
                controller.save()
            except OSError as exc:
                _emit_help_io_error(controller, 'save_state', exc, sig=sig)
    elif state_changed and save_state:
        try:
            controller.save()
        except OSError as exc:
            _emit_help_io_error(controller, 'save_state', exc, sig=sig)
    return payload


def mark_help_requests_resumed(controller, task: dict, entry: dict) -> list[str]:
    """Mark matching resolved_pending_resume help requests as resumed when Director dispatches a task."""
    try:
        payload = read_help_snapshot(controller, force=True)
        pending = payload.get('resolved_pending_resume') or []
        if not pending:
            return []
        tid = str(task.get('id') or '')
        line_id = str(task.get('line_id') or '')
        explicit_req = str(task.get('resumes_help_request_id') or '').strip()
        try:
            src_resolved = str(Path(entry['source']).resolve()) if entry.get('source') else ''
        except OSError:
            src_resolved = str(entry.get('source') or '')

        resumed_map = controller.state.setdefault('help_requests_resumed', {})
        matched_ids: list[str] = []
        for item in pending:
            req_id = item['request_id']
            if req_id in resumed_map:
                continue
            item_line = str(item.get('line_id') or '')
            item_ws = ''
            raw_ws = str(item.get('resumable_startpoint') or '')
            if raw_ws:
                try:
                    item_ws = str(Path(raw_ws).resolve())
                except OSError:
                    item_ws = raw_ws
            # Avoid falsely matching the shared inputs/startpoint path alone.
            common_sp = str((controller.root / 'inputs/startpoint').resolve())
            ws_match = bool(src_resolved and item_ws and item_ws != common_sp and src_resolved == item_ws)
            line_match = bool(line_id and item_line and line_id == item_line)
            explicit_match = bool(explicit_req and explicit_req == req_id)
            if explicit_match or (not item.get('requires_request_id') and (line_match or ws_match)):
                resumed_map[req_id] = {
                    'resumed_by_task_id': tid,
                    'epoch': round(time.time(), 3),
                }
                matched_ids.append(req_id)
                controller.event('help_request.resumed', {
                    'request_id': req_id,
                    'blocked_task_id': item.get('task_id'),
                    'resumed_by_task_id': tid,
                })
        if matched_ids:
            sync_help_requests(controller, wake_director=False, force=True, save_state=False)
        return matched_ids
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        _emit_help_io_error(controller, 'mark_resumed', exc, extra={'task_id': str(task.get('id') or '')})
        return []


def director_help_context(controller) -> dict | None:
    """Return read-only Director-facing help request summary when open or resolved items exist."""
    payload = read_help_snapshot(controller)
    open_items = payload.get('open') or []
    pending_items = payload.get('resolved_pending_resume') or []
    if not open_items and not pending_items:
        return None
    return {
        'live_path': payload['live_path'],
        'can_redispatch': bool(payload.get('can_redispatch', _can_redispatch_help(controller))),
        'open': open_items,
        'resolved_pending_resume': pending_items,
    }


def render_help_brief_lines(help_ctx: dict | None) -> list[str]:
    """Render 1 compact line for the Two-Anchor Brief when active/unblocked help items exist."""
    if not isinstance(help_ctx, dict):
        return []
    open_items = help_ctx.get('open') or []
    pending = help_ctx.get('resolved_pending_resume') or []
    if not open_items and not pending:
        return []
    can_redispatch = bool(help_ctx.get('can_redispatch', True))
    parts = []
    if pending:
        tids = ','.join(str(x.get('task_id') or '-') for x in pending[:4])
        lbl = 'unblocked_ready' if can_redispatch else 'unblocked'
        parts.append(f'{lbl}={len(pending)}({tids})')
    if open_items:
        tids = ','.join(
            f"{x.get('task_id') or '-'}{'[BOSS]' if x.get('requires_boss_approval') else ''}"
            for x in open_items[:4]
        )
        parts.append(f'open={len(open_items)}({tids})')
    return [f"**HELP**: {' | '.join(parts)}"]


def render_help_markdown(help_ctx: dict | None) -> str:
    """Render concise, redacted Markdown for BOARD.md and Director prompts."""
    if not isinstance(help_ctx, dict):
        return ''
    open_items = help_ctx.get('open') or []
    pending = help_ctx.get('resolved_pending_resume') or []
    if not open_items and not pending:
        return ''
    can_redispatch = bool(help_ctx.get('can_redispatch', True))
    lines: list[str] = []
    if pending:
        if can_redispatch:
            lines.append('### Unblocked Tasks Ready to Resume (待续任务)')
            for item in pending:
                res_val = redact_credentials(item['resolution'], max_len=240) if item.get('resolution') else ''
                hint_val = redact_credentials(item['resume_hint'], max_len=200) if item.get('resume_hint') else ''
                res_txt = f' | resolution: {res_val}' if res_val else ''
                hint_txt = f' | hint: {hint_val}' if hint_val else ''
                lines.append(
                    f"- `{item['request_id']}` task=`{item['task_id']}` line=`{item['line_id']}` "
                    f"startpoint=`{item.get('resumable_startpoint') or '-'}`{res_txt}{hint_txt}"
                )
        else:
            lines.append('### Resolved Help Requests (已解封事实，当前阶段不再新派任务)')
            for item in pending:
                res_val = redact_credentials(item['resolution'], max_len=240) if item.get('resolution') else ''
                res_txt = f' | resolution: {res_val}' if res_val else ''
                lines.append(
                    f"- `{item['request_id']}` task=`{item['task_id']}` line=`{item['line_id']}` "
                    f"status=`resolved`{res_txt}"
                )
    if open_items:
        lines.append('### Open Help Requests (等待人工/主控端处理)')
        for item in open_items:
            if item.get('boss_approval_missing'):
                boss = ' [BOSS_APPROVAL_MISSING]'
            elif item.get('requires_boss_approval'):
                boss = ' [BOSS_APPROVAL_REQUIRED]'
            else:
                boss = ''
            summary = redact_credentials(item.get('blocker_summary') or '', max_len=160)
            lines.append(
                f"- `{item['request_id']}` task=`{item['task_id']}` owner=`{item['action_owner']}`{boss}: "
                f'{summary}'
            )
    return '\n'.join(lines)
