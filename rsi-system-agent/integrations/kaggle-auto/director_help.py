"""Real-time help request channel for blocked tasks and Director resumption."""

from __future__ import annotations

from contextlib import contextmanager
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import re
import time

from rsi_agent.bridge import write_json

HELP_REQUESTS_REL = 'control/HELP_REQUESTS.jsonl'
HELP_REQUESTS_LOCK_REL = 'control/HELP_REQUESTS.lock'
LIVE_HELP_REQUESTS_REL = 'live/HELP_REQUESTS.json'

OWNER_BOSS_APPROVAL = 'boss_approval'
OWNER_HOST_DATA_OR_ENV = 'host_data_or_env'
OWNER_HOST_EVAL_OR_TOOLING = 'host_eval_or_tooling'
OWNER_OPERATOR_TRIAGE = 'operator_triage'

BOSS_APPROVAL_POLICY_NOTE = (
    'Sensitive action (network whitelist / external access / account / policy): '
    'requires explicit boss approval; never auto-allow.'
)

_BOSS_APPROVAL_RE = re.compile(
    r'(?:'
    r'\b(?:http\s*)?403\b|返回\s*403|status[\s:=]+403|403\s*forbidden|'
    r'(?:http|https|socks|network|web|via|through|behind)\s+proxy|'
    r'proxy\s+(?:connect|403|error|blocked|auth|tunnel|server|port|denied|rejected|refused|whitelist)|'
    r'代理\s*(?:connect|403|拒绝|拦截|阻止|阶段|白名单|放行)|'
    r'connect\s*阶段|connect\s+tunnel|tunnel\s+connection\s+failed|'
    r'whitelist|白名单|firewall|防火墙|开放网络|放开网络|外网|联网权限|'
    r'internet\s*access|egress|outbound\s*network|url\s*blocked|network\s*policy|'
    r'主号|main\s*account|primary\s*account|kaggle\s*account|动用.*账号|换号|'
    r'credential|凭据|api[\s_-]?key|access[\s_-]?token|quota\s*override|extra\s*quota|提交权限|'
    r'老板批准|boss\s*approval|人工审批|特批|policy\s*override|rule\s*exception'
    r')',
    re.IGNORECASE,
)

_HOST_DATA_OR_ENV_RE = re.compile(
    r'(?:'
    r'未挂载|缺失|缺.*输入|缺.*数据|缺.*解释器|缺.*环境|缺.*权重|备料|原件|'
    r'\bmissing\b|\babsent\b|not\s+present|not\s+mounted|no\s+authorized\s+path|'
    r'\bmount(?:s|ed)?\b|\bmirror\b|\bvenv\b|\binterpreter\b|\bcheckpoint\b|'
    r'\bweights?\b|stage\s+the|stages\s+the|restore\s+/|dataset\s+sources?\s+(?:are\s+)?absent'
    r')',
    re.IGNORECASE,
)

_HOST_EVAL_OR_TOOLING_RE = re.compile(
    r'(?:'
    r'\bscorer\b|评分接口|评分权限|隔离评分|评估窗口|无.*评分|合同不匹配|'
    r'contract\s*mismatch|evaluation\s*window|timed[\s_-]?out|\btimeout\b|'
    r'save-candidate|host_qualified|\bvalidator\b|isolated\s*scor|host\s*evaluation\s*window|'
    r'formal\s+.*receipt|scoring\s+permission'
    r')',
    re.IGNORECASE,
)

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


def redact_credentials(text: object, *, max_len: int | None = None) -> str:
    """Strip common secret/credential shapes and normalize whitespace."""
    raw = '' if text is None else str(text)
    cleaned = raw
    for pattern, repl in _CREDENTIAL_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    if max_len is not None and max_len > 0 and len(cleaned) > max_len:
        cleaned = cleaned[: max(0, max_len - 3)].rstrip() + '...'
    return cleaned


def classify_blocker(reason: str, conclusion: str = '', next_plan: str = '') -> dict:
    """Classify a generic blocked task into an owner category and boss-approval guardrail."""
    combined = '\n'.join(part for part in (reason, conclusion, next_plan) if part)
    if _BOSS_APPROVAL_RE.search(combined):
        return {
            'action_owner': OWNER_BOSS_APPROVAL,
            'requires_boss_approval': True,
            'auto_action_allowed': False,
            'policy_note': BOSS_APPROVAL_POLICY_NOTE,
        }
    primary = reason or conclusion
    # Check if the primary blocker is purely a Host evaluation/scoring contract or window issue.
    if _HOST_EVAL_OR_TOOLING_RE.search(primary) and not _HOST_DATA_OR_ENV_RE.search(primary):
        return {
            'action_owner': OWNER_HOST_EVAL_OR_TOOLING,
            'requires_boss_approval': False,
            'auto_action_allowed': False,
            'policy_note': None,
        }
    if _HOST_DATA_OR_ENV_RE.search(combined):
        return {
            'action_owner': OWNER_HOST_DATA_OR_ENV,
            'requires_boss_approval': False,
            'auto_action_allowed': False,
            'policy_note': None,
        }
    if _HOST_EVAL_OR_TOOLING_RE.search(combined):
        return {
            'action_owner': OWNER_HOST_EVAL_OR_TOOLING,
            'requires_boss_approval': False,
            'auto_action_allowed': False,
            'policy_note': None,
        }
    return {
        'action_owner': OWNER_OPERATOR_TRIAGE,
        'requires_boss_approval': False,
        'auto_action_allowed': False,
        'policy_note': None,
    }


def _help_file_path(run_root: str | Path) -> Path:
    return Path(run_root) / HELP_REQUESTS_REL


def _lock_path_for(jsonl_path: Path) -> Path:
    return jsonl_path.parent / Path(HELP_REQUESTS_LOCK_REL).name


@contextmanager
def _help_lock(jsonl_path: Path):
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    lock_p = _lock_path_for(jsonl_path)
    with lock_p.open('a', encoding='utf-8') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def build_help_request(tid: str, entry: dict, result: dict, *, run_root: str | Path, now: float | None = None) -> dict:
    """Build a sanitized, structured help request record from a blocked RETURN.json."""
    ts = time.time() if now is None else float(now)
    invocation = int(entry.get('native_invocations') or 1)
    task = entry.get('task') if isinstance(entry.get('task'), dict) else {}
    line_id = str(task.get('line_id') or tid)
    reason_raw = str(result.get('reason') or '')
    conclusion_raw = str(result.get('conclusion') or '')
    next_plan_raw = str(result.get('next_plan') or '')
    plan_outcome = result.get('plan_outcome') if isinstance(result.get('plan_outcome'), dict) else {}
    decision_changed = str(plan_outcome.get('decision_changed') or '')

    classification = classify_blocker(reason_raw, conclusion_raw, next_plan_raw)
    blocker_summary = redact_credentials(reason_raw or conclusion_raw or 'Task reported status=blocked', max_len=400)
    unblock_src = next_plan_raw or decision_changed or reason_raw or conclusion_raw
    unblock_steps = redact_credentials(unblock_src, max_len=500)

    raw_refs: list[str] = []
    for src in (plan_outcome.get('evidence_refs'), result.get('raw_records'), result.get('artifacts')):
        if isinstance(src, list):
            for item in src:
                if isinstance(item, str) and item.strip():
                    clean = redact_credentials(item, max_len=160)
                    if clean and clean not in raw_refs:
                        raw_refs.append(clean)
                        if len(raw_refs) >= 6:
                            break
        if len(raw_refs) >= 6:
            break

    return {
        'schema_version': 1,
        'request_id': f'help-{tid}-{invocation}',
        'task_id': str(tid),
        'line_id': line_id,
        'workspace': str(entry.get('workspace') or ''),
        'return_path': str(Path(run_root) / 'tasks' / str(tid) / 'RETURN.json'),
        'status': 'open',
        'created_at': _utc_iso(ts),
        'created_epoch': round(ts, 3),
        'blocker_summary': blocker_summary,
        'unblock_steps': unblock_steps,
        'action_owner': classification['action_owner'],
        'requires_boss_approval': bool(classification['requires_boss_approval']),
        'auto_action_allowed': bool(classification['auto_action_allowed']),
        'policy_note': classification['policy_note'],
        'outcome_group': str(result.get('outcome_group') or 'BLOCKED'),
        'reason_code': str(result.get('reason_code') or 'REPORTED_RESOURCE_BLOCKER'),
        'evidence_refs': raw_refs,
        'resolution': None,
        'resolved_at': None,
        'resolved_epoch': None,
        'resolved_by': None,
        'resume_hint': None,
    }


def load_help_requests(jsonl_path: str | Path, *, strict: bool = False) -> list[dict]:
    """Read and fold HELP_REQUESTS.jsonl (supports append-only resolution lines AND in-place edits)."""
    path = Path(jsonl_path)
    if not path.exists():
        return []
    text = path.read_text(encoding='utf-8')
    by_id: dict[str, dict] = {}
    order: list[str] = []
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError as exc:
            if strict:
                raise ValueError(f'{path}:{lineno}: invalid JSON: {exc}') from exc
            continue
        if not isinstance(obj, dict):
            if strict:
                raise ValueError(f'{path}:{lineno}: expected JSON object')
            continue
        status = str(obj.get('status') or '').strip().lower()
        req_id = str(obj.get('request_id') or '').strip()
        tid = str(obj.get('task_id') or '').strip()
        if not status or (not req_id and not tid):
            if strict:
                raise ValueError(f'{path}:{lineno}: missing status or request_id/task_id')
            continue

        # Support task_id-only resolution lines (resolves matching open requests for that task).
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


def append_help_request(run_root: str | Path, record: dict) -> tuple[dict, bool]:
    """Idempotently append an open help request to control/HELP_REQUESTS.jsonl."""
    path = _help_file_path(run_root)
    with _help_lock(path):
        existing = load_help_requests(path, strict=False)
        for row in existing:
            if row.get('request_id') == record.get('request_id') and row.get('status') == 'open':
                return row, False
        with path.open('a', encoding='utf-8') as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + '\n')
            fh.flush()
            os.fsync(fh.fileno())
    return record, True


def resolve_jsonl_path(target: str | Path) -> Path:
    """Resolve a HELP_REQUESTS.jsonl file from a file path, run_root, or parent competition dir."""
    p = Path(target)
    if p.is_file() or p.suffix.lower() == '.jsonl':
        return p
    if (p / HELP_REQUESTS_REL).is_file():
        return p / HELP_REQUESTS_REL
    if (p / 'run' / HELP_REQUESTS_REL).is_file():
        return p / 'run' / HELP_REQUESTS_REL
    if (p / 'control').is_dir():
        return p / HELP_REQUESTS_REL
    if (p / 'run').is_dir():
        return p / 'run' / HELP_REQUESTS_REL
    return p / HELP_REQUESTS_REL


def resolve_help_request(
    target: str | Path,
    target_id: str,
    *,
    resolution: str = '',
    resolved_by: str = 'operator',
    resume_hint: str = '',
    status: str = 'resolved',
    boss_approved: bool = False,
    now: float | None = None,
) -> list[dict]:
    """Append a resolution record to HELP_REQUESTS.jsonl for matching open request(s)."""
    norm_status = str(status or 'resolved').strip().lower()
    if norm_status not in ('resolved', 'dismissed'):
        raise ValueError(f'Unsupported resolution status: {status!r}')
    path = resolve_jsonl_path(target)
    if not path.is_file():
        raise FileNotFoundError(f'Help requests file not found: {path}')
    ts = time.time() if now is None else float(now)
    iso = _utc_iso(ts)
    clean_res = redact_credentials(resolution, max_len=500) if resolution else ''
    clean_hint = redact_credentials(resume_hint, max_len=400) if resume_hint else ''
    clean_by = redact_credentials(resolved_by or 'operator', max_len=80)

    with _help_lock(path):
        records = load_help_requests(path, strict=True)
        matches = [
            r for r in records
            if r.get('status') == 'open' and (r.get('request_id') == target_id or r.get('task_id') == target_id)
        ]
        if not matches:
            raise KeyError(f'No open help request matching {target_id!r} in {path}')
        for rec in matches:
            if rec.get('requires_boss_approval') and norm_status == 'resolved' and not boss_approved:
                raise PermissionError(
                    f"Request {rec['request_id']} ({rec.get('task_id')}) requires explicit boss approval "
                    f'(pass boss_approved=True / --boss-approved after boss approval).'
                )
        updated: list[dict] = []
        with path.open('a', encoding='utf-8') as fh:
            for rec in matches:
                patch = {
                    'schema_version': 1,
                    'request_id': rec['request_id'],
                    'task_id': rec.get('task_id'),
                    'status': norm_status,
                    'resolution': clean_res or None,
                    'resolved_by': clean_by,
                    'resolved_at': iso,
                    'resolved_epoch': round(ts, 3),
                    'resume_hint': clean_hint or None,
                }
                if rec.get('requires_boss_approval') and boss_approved:
                    patch['boss_approved'] = True
                fh.write(json.dumps(patch, ensure_ascii=False) + '\n')
                merged = {**rec, **patch}
                updated.append(merged)
            fh.flush()
            os.fsync(fh.fileno())
    return updated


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


def _build_live_payload(controller, records: list[dict]) -> dict:
    resumed_map = controller.state.get('help_requests_resumed') or {}
    open_items = []
    resolved_pending = []
    resumed_items = []
    for rec in records:
        st = rec.get('status')
        req_id = rec.get('request_id')
        if st == 'open':
            open_items.append({
                'request_id': req_id,
                'task_id': rec.get('task_id'),
                'line_id': rec.get('line_id'),
                'status': 'open',
                'action_owner': rec.get('action_owner'),
                'requires_boss_approval': bool(rec.get('requires_boss_approval')),
                'auto_action_allowed': bool(rec.get('auto_action_allowed', False)),
                'created_at': rec.get('created_at'),
                'blocker_summary': rec.get('blocker_summary'),
                'unblock_steps': rec.get('unblock_steps'),
            })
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
                resolved_pending.append({
                    'request_id': req_id,
                    'task_id': tid,
                    'line_id': rec.get('line_id') or tid,
                    'status': 'resolved_pending_resume',
                    'action_owner': rec.get('action_owner'),
                    'requires_boss_approval': bool(rec.get('requires_boss_approval')),
                    'resolved_at': rec.get('resolved_at'),
                    'resolved_by': rec.get('resolved_by'),
                    'blocker_summary': rec.get('blocker_summary'),
                    'resolution': rec.get('resolution'),
                    'resume_hint': rec.get('resume_hint'),
                    'resumable_startpoint': _resumable_startpoint(controller, rec),
                    'action_hint': (
                        f'Unblocked by operator; re-dispatch with a new task_id (e.g. {tid}-resume) '
                        f'reusing line_id and startpoint=resumable_startpoint.'
                    ),
                })
    return {
        'schema_version': 1,
        'source': str(_help_file_path(controller.root)),
        'live_path': str(controller.root / LIVE_HELP_REQUESTS_REL),
        'generated_epoch': round(time.time(), 3),
        'open': open_items,
        'resolved_pending_resume': resolved_pending,
        'resumed': resumed_items,
    }


def record_blocked_help_request(controller, tid: str, entry: dict, result: dict) -> dict | None:
    """Emit a structured help request when an Executor returns status=blocked."""
    if not isinstance(result, dict) or result.get('status') != 'blocked':
        return None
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


def sync_help_requests(controller, *, wake_director: bool = True, force: bool = False, save_state: bool = True) -> dict:
    """Poll control/HELP_REQUESTS.jsonl for status changes and wake Director on resolutions."""
    path = _help_file_path(controller.root)
    try:
        st = path.stat()
        sig = (st.st_mtime_ns, st.st_size)
    except OSError:
        sig = None
    last_sig = getattr(controller, '_last_help_requests_sig', object())
    cached = getattr(controller, '_last_help_requests_payload', None)
    if not force and sig == last_sig and cached is not None:
        return cached

    records = load_help_requests(path, strict=False) if sig is not None else []
    payload = _build_live_payload(controller, records)
    seen_resolved = controller.state.setdefault('help_requests_seen_resolved', [])
    newly_resolved = []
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
    state_changed = bool(newly_resolved) or (prev_summary != summary and (records or prev_summary is not None))
    if records or prev_summary is not None:
        controller.state['help_requests'] = summary
        live_p = controller.root / LIVE_HELP_REQUESTS_REL
        live_p.parent.mkdir(parents=True, exist_ok=True)
        write_json(live_p, payload)

    controller._last_help_requests_sig = sig
    controller._last_help_requests_payload = payload

    if newly_resolved:
        if hasattr(controller, 'refresh_shared_board'):
            controller.refresh_shared_board()
        if (wake_director
                and controller.state.get('phase') == 'research'
                and controller.state.get('status') == 'running'):
            controller.state['revision'] += 1
            controller.state['deferred_director_wake'] = False
            if save_state:
                controller.save()
        elif save_state:
            controller.save()
    elif state_changed and save_state:
        controller.save()
    return payload


def mark_help_requests_resumed(controller, task: dict, entry: dict) -> list[str]:
    """Mark matching resolved_pending_resume help requests as resumed when Director dispatches a task."""
    payload = sync_help_requests(controller, wake_director=False, force=True, save_state=False)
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
        if explicit_match or line_match or ws_match:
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


def director_help_context(controller) -> dict | None:
    """Return Director-facing help request summary when open or pending-resume items exist."""
    payload = sync_help_requests(controller, wake_director=False)
    open_items = payload.get('open') or []
    pending_items = payload.get('resolved_pending_resume') or []
    if not open_items and not pending_items:
        return None
    return {
        'live_path': payload['live_path'],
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
    parts = []
    if pending:
        tids = ','.join(str(x.get('task_id') or '-') for x in pending[:4])
        parts.append(f'unblocked_ready={len(pending)}({tids})')
    if open_items:
        tids = ','.join(
            f"{x.get('task_id') or '-'}{'[BOSS]' if x.get('requires_boss_approval') else ''}"
            for x in open_items[:4]
        )
        parts.append(f'open={len(open_items)}({tids})')
    return [f"**HELP**: {' | '.join(parts)}"]


def render_help_markdown(help_ctx: dict | None) -> str:
    """Render concise Markdown for BOARD.md and Director prompts."""
    if not isinstance(help_ctx, dict):
        return ''
    open_items = help_ctx.get('open') or []
    pending = help_ctx.get('resolved_pending_resume') or []
    if not open_items and not pending:
        return ''
    lines: list[str] = []
    if pending:
        lines.append('### Unblocked Tasks Ready to Resume (待续任务)')
        for item in pending:
            res_txt = f" | resolution: {item['resolution']}" if item.get('resolution') else ''
            hint_txt = f" | hint: {item['resume_hint']}" if item.get('resume_hint') else ''
            lines.append(
                f"- `{item['request_id']}` task=`{item['task_id']}` line=`{item['line_id']}` "
                f"startpoint=`{item['resumable_startpoint']}`{res_txt}{hint_txt}"
            )
    if open_items:
        lines.append('### Open Help Requests (等待人工/主控端处理)')
        for item in open_items:
            boss = ' [BOSS_APPROVAL_REQUIRED]' if item.get('requires_boss_approval') else ''
            lines.append(
                f"- `{item['request_id']}` task=`{item['task_id']}` owner=`{item['action_owner']}`{boss}: "
                f"{str(item.get('blocker_summary') or '')[:160]}"
            )
    return '\n'.join(lines)
