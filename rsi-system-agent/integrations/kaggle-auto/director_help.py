"""Real-time help request channel for blocked tasks and Director resumption."""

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

try:
    from rsi_agent.bridge import write_json as _bridge_write_json
except ImportError:  # Allow standalone CLI import under system Python without venv.
    _bridge_write_json = None

HELP_REQUESTS_REL = 'control/HELP_REQUESTS.jsonl'
HELP_REQUESTS_LOCK_REL = 'control/HELP_REQUESTS.lock'
LIVE_HELP_REQUESTS_REL = 'live/HELP_REQUESTS.json'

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

_IO_ERROR_LOG_INTERVAL_SECONDS = 30.0
_IO_ERROR_RETRY_INTERVAL_SECONDS = 1.0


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


def _write_json_atomic(path: Path, payload: object) -> None:
    if _bridge_write_json is not None:
        _bridge_write_json(path, payload)
        return
    _atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + '\n')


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
