"""Shared request, redaction and operator resolution protocol for Host help ledgers."""

from __future__ import annotations

from contextlib import contextmanager
import datetime as dt
import fcntl
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import stat
import tempfile
import time
import uuid

HELP_REQUESTS_REL = 'control/HELP_REQUESTS.jsonl'
HELP_REQUESTS_LOCK_REL = 'control/HELP_REQUESTS.lock'

ALLOWED_HELP_STATUSES = frozenset({'open', 'resolved', 'resumed', 'dismissed'})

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

# Unified credential redaction patterns (always applied BEFORE any truncation).
_CREDENTIAL_PATTERNS = (
    # The legacy kaggle.json stores its API key under a standalone JSON "key".
    (re.compile(r'("key"\s*:\s*)"(?:[^"\\]|\\.)*"'), r'\1"[REDACTED]"'),
    # HTTP Cookie / Set-Cookie headers or dict/JSON entries (supports multi-pair "k=v; k2=v2").
    (
        re.compile(
            r'(?i)\b((?:set-)?cookie["\']?\s*[:=]\s*)'
            r'(?:"[^"]*"|\'[^\']*\'|[^\s;,\r\n"\']+(?:\s*[;,]\s*[^\s;,=\r\n"\']+=[^\s;,\r\n"\']+)*;?)'
        ),
        r'\1[REDACTED]',
    ),
    # Authorization / Proxy-Authorization headers or dict/JSON entries.
    (
        re.compile(
            r'(?i)\b((?:proxy-)?authorization["\']?\s*[:=]\s*'
            r'(?:(?:bearer|basic|token|digest|aws4-hmac-sha256)\s+)?)'
            r'(?:"[^"]*"|\'[^\']*\'|[^\s,;\]}"\']+)'
        ),
        r'\1[REDACTED]',
    ),
    # Standalone Bearer / Basic auth tokens.
    (re.compile(r'(?i)\b((?:bearer|basic)\s+)[A-Za-z0-9._~+/=-]{8,}'), r'\1[REDACTED]'),
    # HTTP custom auth/API-key headers (x-api-key, x-auth-token, x-amz-security-token, etc.).
    (
        re.compile(
            r'(?i)\b((?:x-[a-z0-9_-]*(?:api[-_]?key|auth[-_]?token|access[-_]?token|'
            r'security[-_]?token|session[-_]?token|csrf[-_]?token|token|secret|key|credential)|'
            r'api[-_]?key)["\']?\s*[:=]\s*)'
            r'(?:"[^"]*"|\'[^\']*\'|[^\s,;\]}&"\']+)'
        ),
        r'\1[REDACTED]',
    ),
    # URLs with embedded user:pass@ or token@ authority credentials.
    (re.compile(r'([a-z][a-z0-9+.-]*://)([^/\s:@]+):([^/\s@]+)@', re.IGNORECASE), r'\1[REDACTED]:[REDACTED]@'),
    (re.compile(r'([a-z][a-z0-9+.-]*://)([^/\s@]{8,})@', re.IGNORECASE), r'\1[REDACTED]@'),
    # URLs with signed / credential query parameters (AWS/GCS/Azure SAS/generic auth params).
    (
        re.compile(
            r'(?i)([?&])((?:x-(?:amz|goog)-[a-z0-9_-]*(?:signature|credential|security-token|token|key)|'
            r'awsaccesskeyid|googleaccessid|signature|sig|token|access_token|id_token|auth_token|auth|'
            r'api_key|apikey|key|secret|password|passwd|session|jwt|ticket)=)([^&#\s"\'<>]+)'
        ),
        r'\1\2[REDACTED]',
    ),
    # Known provider secret prefixes & JWTs.
    (re.compile(r'\b(?:sk|pk)-[A-Za-z0-9_-]{12,}\b'), '[REDACTED]'),
    (re.compile(r'\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{12,}\b'), '[REDACTED]'),
    (re.compile(r'\bhf_[A-Za-z0-9]{12,}\b'), '[REDACTED]'),
    (re.compile(r'\bKGAT_[A-Za-z0-9_-]{8,}\b'), '[REDACTED]'),
    (re.compile(r'\bAIza[0-9A-Za-z_-]{20,}\b'), '[REDACTED]'),
    (re.compile(r'\b(?:AKIA|ASIA)[0-9A-Z]{16}\b'), '[REDACTED]'),
    (re.compile(r'\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b'), '[REDACTED]'),
    # Project & env secret assignments (e.g. KAGGLE_AUTO_API_KEY=..., OPENAI_API_KEY=..., HF_TOKEN=...).
    (
        re.compile(
            r'(?i)\b([a-z0-9_-]*(?:kaggle[-_]?auto[-_]?api[-_]?key|kaggle[-_]?key|kaggle[-_]?token|'
            r'api[-_]?key|apikey|access[-_]?key|access[-_]?token|auth[-_]?token|session[-_]?token|'
            r'security[-_]?token|refresh[-_]?token|id[-_]?token|bearer[-_]?token|secret[-_]?key|'
            r'client[-_]?secret|private[-_]?key|password|passwd|pwd|credential|signature|token|secret)["\']?\s*[:=]\s*)'
            r'(?:"[^"]*"|\'[^\']*\'|[^\s,;\]}&"\']+)'
        ),
        r'\1[REDACTED]',
    ),
)

def _utc_iso(epoch: float | None = None) -> str:
    ts = time.time() if epoch is None else float(epoch)
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text to path via same-dir temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def redact_credentials(text: object, *, max_len: int | None = None) -> str:
    """Strip common secret/credential shapes BEFORE normalizing whitespace and truncating."""
    raw = '' if text is None else str(text)
    cleaned = raw
    for pattern, repl in _CREDENTIAL_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    if max_len is not None and max_len > 0 and len(cleaned) > max_len:
        cleaned = cleaned[: max(0, max_len - 3)].rstrip() + '...'
    return cleaned


def classify_blocker(
    reason: str,
    conclusion: str = '',
    next_plan: str = '',
    decision_changed: str = '',
) -> dict:
    """Classify a generic blocked task into an owner category and boss-approval guardrail."""
    combined = '\n'.join(part for part in (reason, conclusion, next_plan, decision_changed) if part)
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


def effective_requires_boss_approval(rec: dict) -> bool:
    """Check whether a record requires explicit boss approval (cannot be downgraded by edits)."""
    if not isinstance(rec, dict):
        return False
    if rec.get('requires_boss_approval') is True:
        return True
    if str(rec.get('action_owner') or '').strip().lower() == OWNER_BOSS_APPROVAL:
        return True
    cls = classify_blocker(
        str(rec.get('blocker_summary') or ''),
        '',
        str(rec.get('unblock_steps') or ''),
    )
    return bool(cls['requires_boss_approval'])


def _help_file_path(run_root: str | Path) -> Path:
    return Path(run_root) / HELP_REQUESTS_REL


def _lock_path_for(jsonl_path: Path) -> Path:
    return jsonl_path.parent / Path(HELP_REQUESTS_LOCK_REL).name


def scoped_help_path(run_root: Path) -> Path:
    """Use only the control ledger under the Host's canonical run root."""
    if run_root.resolve() != run_root:
        raise ValueError('Help run root no longer resolves to the bound path')
    path = _help_file_path(run_root)
    for target, is_expected_type in (
        (run_root, stat.S_ISDIR), (path.parent, stat.S_ISDIR),
        (path, stat.S_ISREG), (_lock_path_for(path), stat.S_ISREG),
    ):
        try:
            mode = target.lstat().st_mode
        except FileNotFoundError:
            continue
        if not is_expected_type(mode):
            raise ValueError('Help ledger and lock must use regular paths inside the bound run')
    return path


@contextmanager
def _help_lock(jsonl_path: Path, *, scoped: bool = False):
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    lock_p = _lock_path_for(jsonl_path)
    flags = os.O_NOFOLLOW if scoped else 0
    fd = os.open(lock_p, os.O_CREAT | os.O_RDWR | flags, 0o600)
    with os.fdopen(fd, 'r+b') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield fh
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

    unblock_src = next_plan_raw or decision_changed or reason_raw or conclusion_raw
    # Classify using all displayed blocker/unblock text BEFORE redacting/truncating.
    classification = classify_blocker(
        reason_raw,
        conclusion_raw,
        next_plan_raw,
        decision_changed=decision_changed,
    )
    blocker_summary = redact_credentials(reason_raw or conclusion_raw or 'Task reported status=blocked', max_len=400)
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
        'workspace': redact_credentials(entry.get('workspace') or ''),
        'return_path': redact_credentials(str(Path(run_root) / 'tasks' / str(tid) / 'RETURN.json')),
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


def _merge_record_patch(rec: dict, obj: dict, status: str, *, skip_request_id: bool = False) -> None:
    """Fold a JSONL patch line onto an existing record while preserving boss-approval immutability."""
    was_boss = effective_requires_boss_approval(rec)
    for key, val in obj.items():
        if skip_request_id and key == 'request_id':
            continue
        if was_boss and key == 'requires_boss_approval' and val is not True:
            continue
        if was_boss and key == 'action_owner' and str(val or '').strip().lower() != OWNER_BOSS_APPROVAL:
            continue
        if val is not None or key == 'status':
            rec[key] = val
    rec['status'] = status


def _finalize_folded_record(rec: dict) -> dict:
    """Enforce boss-approval consumption guardrail and redact all output text fields."""
    needs_boss = effective_requires_boss_approval(rec)
    rec['requires_boss_approval'] = needs_boss
    if needs_boss:
        rec['action_owner'] = OWNER_BOSS_APPROVAL
        rec['auto_action_allowed'] = False
        if not rec.get('policy_note'):
            rec['policy_note'] = BOSS_APPROVAL_POLICY_NOTE

    # Severe #2: Sensitive items MUST have strict boss_approved is True before leaving open -> resolved.
    if rec.get('status') == 'resolved' and needs_boss and rec.get('boss_approved') is not True:
        rec['status'] = 'open'
        rec['boss_approval_missing'] = True
        rec['unapproved_status'] = 'resolved'
    else:
        rec.pop('boss_approval_missing', None)
        rec.pop('unapproved_status', None)

    if rec.get('superseded_by'):
        rec.update(status='dismissed', boss_approved=False, resume_hint=None)

    # Severe #1: Always redact on read (covers in-place manual edits) BEFORE any truncation.
    if rec.get('blocker_summary') is not None:
        rec['blocker_summary'] = redact_credentials(rec['blocker_summary'], max_len=400)
    if rec.get('unblock_steps') is not None:
        rec['unblock_steps'] = redact_credentials(rec['unblock_steps'], max_len=500)
    if rec.get('resolution') is not None:
        clean_res = redact_credentials(rec['resolution'], max_len=500)
        rec['resolution'] = clean_res or None
    if rec.get('resume_hint') is not None:
        clean_hint = redact_credentials(rec['resume_hint'], max_len=400)
        rec['resume_hint'] = clean_hint or None
    if rec.get('resolved_by') is not None:
        clean_by = redact_credentials(rec['resolved_by'], max_len=80)
        rec['resolved_by'] = clean_by or None
    if isinstance(rec.get('evidence_refs'), list):
        rec['evidence_refs'] = [
            redact_credentials(item, max_len=160)
            for item in rec['evidence_refs']
            if isinstance(item, str) and item.strip()
        ][:6]
    return rec


def load_help_requests(jsonl_path: str | Path, *, strict: bool = False) -> list[dict]:
    """Read and fold HELP_REQUESTS.jsonl (supports append-only resolution lines AND in-place edits).

    Only FileNotFoundError means 'no help requests yet' (returns []).
    Existing empty/whitespace files, non-regular files, ELOOP/ENOTDIR, truncated UTF-8,
    malformed JSON, or invalid statuses raise when strict=True.
    """
    path = Path(jsonl_path)
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return []
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f'{path}: help requests path is not a regular file')

    text = path.read_bytes().decode('utf-8')
    if not text.strip():
        if strict:
            raise ValueError(f'{path}: empty or truncated help requests log')
        return []

    by_id: dict[str, dict] = {}
    order: list[str] = []
    valid_lines = 0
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
        raw_status = obj.get('status')
        status = raw_status.strip().lower() if isinstance(raw_status, str) else ''
        req_id = str(obj.get('request_id') or '').strip()
        tid = str(obj.get('task_id') or '').strip()
        if status not in ALLOWED_HELP_STATUSES:
            if strict:
                raise ValueError(
                    f'{path}:{lineno}: invalid status {raw_status!r} '
                    f'(allowed: {",".join(sorted(ALLOWED_HELP_STATUSES))})'
                )
            continue
        if not req_id and not tid:
            if strict:
                raise ValueError(f'{path}:{lineno}: missing request_id/task_id')
            continue
        valid_lines += 1

        # Support task_id-only resolution lines (resolves matching open requests for that task).
        if not req_id and tid:
            matched = [
                rec for rec in by_id.values()
                if rec.get('task_id') == tid and rec.get('status') == 'open'
                and 'blocker_group' not in rec
            ]
            if matched and status != 'open':
                for rec in matched:
                    _merge_record_patch(rec, obj, status, skip_request_id=True)
                continue
            req_id = f'help-{tid}'

        if req_id in by_id:
            _merge_record_patch(by_id[req_id], obj, status)
        else:
            rec = dict(obj)
            rec['request_id'] = req_id
            rec['status'] = status
            by_id[req_id] = rec
            order.append(req_id)

    if strict and valid_lines == 0:
        raise ValueError(f'{path}: empty or truncated help requests log')

    return [_finalize_folded_record(by_id[k]) for k in order]


def _append_lines_atomic(path: Path, lines: list[str]) -> None:
    """Under caller-held lock, ensure trailing newline separation and atomically replace JSONL."""
    existing_text = ''
    try:
        existing_text = path.read_bytes().decode('utf-8')
    except FileNotFoundError:
        existing_text = ''
    if existing_text and not existing_text.endswith('\n'):
        existing_text += '\n'
    new_text = existing_text + ''.join(ln if ln.endswith('\n') else (ln + '\n') for ln in lines)
    _atomic_write_text(path, new_text)


def append_help_request(run_root: str | Path, record: dict) -> tuple[dict, bool]:
    """Idempotently append an open help request to control/HELP_REQUESTS.jsonl atomically."""
    path = _help_file_path(run_root)
    with _help_lock(path):
        existing: list[dict] = []
        try:
            existing = load_help_requests(path, strict=False)
        except (OSError, UnicodeError, ValueError):
            existing = []
        for row in existing:
            if row.get('request_id') == record.get('request_id') and row.get('status') == 'open':
                return row, False
        _append_lines_atomic(path, [json.dumps(record, ensure_ascii=False)])
    return record, True


def append_scoped_help_request(run_root: Path, record: dict, blocker: list) -> tuple[dict, bool]:
    """Replace the current blocker and its approval atomically when its full content changes."""
    path = scoped_help_path(run_root)
    with _help_lock(path, scoped=True) as lock:
        existing = load_help_requests(scoped_help_path(run_root), strict=True)
        # A private key in the shared lock lets us compare the full request across Host
        # restarts without retaining unbounded text or a guessable digest of credentials.
        key = lock.read()
        if not key:
            key = secrets.token_bytes(32)
            os.fchmod(lock.fileno(), 0o600)
            lock.write(key)
            lock.flush()
            os.fsync(lock.fileno())
        digest = hmac.digest(key, json.dumps(blocker).encode(), 'sha256').hex()
        group = record['request_id']
        previous = next(
            (row for row in reversed(existing) if row.get('blocker_group', row['request_id']) == group),
            None,
        )
        if previous is not None and previous.get('blocker_digest') == digest:
            return previous, False
        current = {**record, 'blocker_group': group, 'blocker_digest': digest, 'boss_approved': False}
        patches = []
        if previous is not None:
            current['request_id'] = f'help-{uuid.uuid4().hex}'
            patches.append({'request_id': previous['request_id'], 'status': 'dismissed',
                            'superseded_by': current['request_id']})
        _append_lines_atomic(path, [json.dumps(row, ensure_ascii=False) for row in (*patches, current)])
        return current, True


def resolve_jsonl_path(target: str | Path) -> Path:
    """Resolve a HELP_REQUESTS.jsonl file from a file path, run_root, or parent competition dir."""
    p = Path(target)
    try:
        st = os.stat(p)
    except FileNotFoundError:
        if p.suffix.lower() == '.jsonl':
            return p
        return p / HELP_REQUESTS_REL
    if stat.S_ISREG(st.st_mode):
        return p
    if not stat.S_ISDIR(st.st_mode):
        raise ValueError(f'Target path is neither regular file nor directory: {p}')
    for candidate in (p / HELP_REQUESTS_REL, p / 'run' / HELP_REQUESTS_REL):
        try:
            cst = os.stat(candidate)
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(cst.st_mode):
            raise ValueError(f'Help requests path is not a regular file: {candidate}')
        return candidate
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
    """Atomically append a resolution record to HELP_REQUESTS.jsonl for matching open request(s)."""
    norm_status = str(status or 'resolved').strip().lower()
    if norm_status not in ('resolved', 'dismissed'):
        raise ValueError(f'Unsupported resolution status: {status!r}')
    path = resolve_jsonl_path(target)
    st = os.stat(path)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f'Help requests path is not a regular file: {path}')
    ts = time.time() if now is None else float(now)
    iso = _utc_iso(ts)
    clean_res = redact_credentials(resolution, max_len=500) if resolution else ''
    clean_hint = redact_credentials(resume_hint, max_len=400) if resume_hint else ''
    clean_by = redact_credentials(resolved_by or 'operator', max_len=80)

    with _help_lock(path):
        records = load_help_requests(path, strict=True)
        matches = [
            r for r in records
            if r.get('status') == 'open' and (
                r.get('request_id') == target_id
                or ('blocker_group' not in r and r.get('task_id') == target_id)
            )
        ]
        if not matches:
            raise KeyError(f'No open help request matching {target_id!r} in {path}')
        for rec in matches:
            if effective_requires_boss_approval(rec) and norm_status == 'resolved' and boss_approved is not True:
                raise PermissionError(
                    f"Request {rec['request_id']} ({rec.get('task_id')}) requires explicit boss approval "
                    f'(pass boss_approved=True / --boss-approved after boss approval).'
                )
        updated: list[dict] = []
        new_lines: list[str] = []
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
            if effective_requires_boss_approval(rec) and boss_approved is True:
                patch['boss_approved'] = True
            new_lines.append(json.dumps(patch, ensure_ascii=False))
            merged = _finalize_folded_record({**rec, **patch})
            updated.append(merged)
        _append_lines_atomic(path, new_lines)
    return updated


def mark_help_resumed(run_root, request_id):
    path = scoped_help_path(run_root)
    with _help_lock(path, scoped=True):
        for record in load_help_requests(path, strict=True):
            if (record['request_id'] == request_id and record['status'] == 'resolved'
                    and (not effective_requires_boss_approval(record) or record.get('boss_approved') is True)):
                _append_lines_atomic(path, [json.dumps({'request_id': request_id, 'status': 'resumed'})])
                return
