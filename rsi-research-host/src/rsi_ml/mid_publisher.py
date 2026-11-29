"""Dynamic MID quota resolution and asynchronous Host Kaggle MID publisher.

Reads competition submission limits dynamically from Kaggle metadata, enforces a
run-wide shared quota ledger across parallel Condition S/I/D lines, runs local
precheck/replay, handles both direct CSV and Kernels-only offline submissions,
and projects sanitized public feedback without leaking sealed/private fields.
"""
from contextlib import contextmanager
from datetime import date, datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import ssl
import subprocess
import time

from rsi_ml.io import load, save
from rsi_ml import kaggle_pool

NON_QUOTA_PHASES = {'rejected_quota', 'deduped_existing', 'dedup_wait'}
TERMINAL_PHASES = {'scored', 'failed', 'rejected_quota', 'deduped_existing'}
_TRANSIENT_NET_TOKENS = (
    'connectionreseterror',
    'connection reset',
    'connection aborted',
    'remotedisconnected',
    'sslerror',
    'ssleoferror',
    'unexpected_eof',
    'eof occurred',
    'timed out',
    'timeout',
    'temporarily unavailable',
    'maxretryerror',
    'protocolerror',
    'bad gateway',
    'service unavailable',
    'gateway timeout',
    '502',
    '503',
    '504',
)
EXCLUDED_BUNDLE_NAMES = {
    '.git', '.venv', '__pycache__', '.pytest_cache', '.mypy_cache',
    '.agent-home', '.agents', '.claude', '.codex', '.engine',
    'artifacts', 'control', 'RETURN.json', 'TASK.json', '.mcp.json', 'SAVE.json',
    'CANDIDATE_CHECKPOINT.json', 'CANDIDATE_CHECKPOINT.receipt.json',
    'MID.json', 'MID_FEEDBACK.json',
}
KAGGLE_SLUG_RE = re.compile(r'[^a-z0-9-]+')


def _slugify(value, max_len=36):
    cleaned = KAGGLE_SLUG_RE.sub('-', str(value or '').lower()).strip('-')
    return (cleaned[:max_len].strip('-') or 'item')


def _unique_slug(value, max_len=40):
    """Build a bounded collision-free slug preserving full candidate identity via SHA-256 suffix."""
    text = str(value or '')
    cleaned = KAGGLE_SLUG_RE.sub('-', text.lower()).strip('-')
    digest = hashlib.sha256(text.encode('utf-8')).hexdigest()[:8]
    head_len = max(1, max_len - len(digest) - 1)
    head = (cleaned[:head_len].strip('-') or 'item')
    return f'{head}-{digest}'


def _is_transient_net_error(exc):
    queue = [exc]
    seen = set()
    while queue:
        cur = queue.pop(0)
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        if isinstance(cur, (ConnectionError, TimeoutError, ssl.SSLError)):
            return True
        text = f'{type(cur).__name__}: {cur}'.lower()
        if any(tok in text for tok in _TRANSIENT_NET_TOKENS):
            return True
        for attr in ('__cause__', '__context__', 'reason'):
            nxt = getattr(cur, attr, None)
            if isinstance(nxt, BaseException):
                queue.append(nxt)
    return False


def _net_retry_delays():
    raw = os.environ.get('RSI_MID_NET_RETRY_DELAYS', '').strip()
    if raw:
        try:
            vals = tuple(max(0.0, float(x)) for x in raw.split(',') if x.strip())
            if vals:
                return vals
        except ValueError:
            pass
    return (0.5, 1.5)


def _retry_net(fn, *, delays=None):
    schedule = _net_retry_delays() if delays is None else tuple(delays)
    for attempt in range(len(schedule) + 1):
        try:
            return fn()
        except Exception as exc:
            if not _is_transient_net_error(exc) or attempt >= len(schedule):
                raise
            delay = schedule[attempt]
            if delay > 0:
                time.sleep(delay)


def compute_mid_budget(
    *,
    daily_limit,
    used_today=0,
    reserve_final=1,
    is_kernels_only=True,
    submissions_disabled=False,
    mid_cap=None,
    allow_zero_reserve=False,
):
    """Compute allowed mid submissions from daily quota while preserving final."""
    daily = max(0, int(daily_limit or 0))
    used = max(0, int(used_today or 0))
    if allow_zero_reserve:
        reserve = max(0, int(0 if reserve_final is None else reserve_final))
    else:
        reserve = max(1, int(reserve_final or 1))
    remaining_today = max(0, daily - used)
    available_for_mid = max(0, remaining_today - reserve)
    if submissions_disabled:
        return {
            'daily_limit': daily,
            'used_today': used,
            'remaining_today': remaining_today,
            'reserve_final': reserve,
            'available_for_mid': available_for_mid,
            'max_mid': 0,
            'is_kernels_only': bool(is_kernels_only),
            'submissions_disabled': True,
            'reason': 'submissions_disabled',
        }
    if available_for_mid <= 0:
        return {
            'daily_limit': daily,
            'used_today': used,
            'remaining_today': remaining_today,
            'reserve_final': reserve,
            'available_for_mid': 0,
            'max_mid': 0,
            'is_kernels_only': bool(is_kernels_only),
            'submissions_disabled': False,
            'reason': 'reserve_final_requires_remaining_quota',
        }
    if mid_cap is not None:
        policy_cap = max(0, int(mid_cap))
    elif is_kernels_only:
        policy_cap = max(1, daily // 2)
    else:
        policy_cap = min(2, max(1, daily // 3))
    max_mid = min(available_for_mid, policy_cap)
    return {
        'daily_limit': daily,
        'used_today': used,
        'remaining_today': remaining_today,
        'reserve_final': reserve,
        'available_for_mid': available_for_mid,
        'policy_cap': policy_cap,
        'max_mid': max_mid,
        'is_kernels_only': bool(is_kernels_only),
        'submissions_disabled': False,
        'reason': 'dynamic_quota_scaled' if mid_cap is None else 'dynamic_with_policy_cap',
    }


def _utc_date_from_value(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    if text.endswith('Z'):
        text = text[:-1] + '+00:00'
    for candidate in (text, text.split('.')[0]):
        try:
            dt = datetime.fromisoformat(candidate)
            dt = dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).date()
        except ValueError:
            continue
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def count_utc_today_submissions(submissions, utc_today=None):
    today = utc_today or datetime.now(timezone.utc).date()
    count = 0
    for row in submissions or ():
        raw_date = row.get('date') if isinstance(row, dict) else getattr(row, 'date', None)
        if _utc_date_from_value(raw_date) == today:
            count += 1
    return count


def _find_competition(api, slug):
    resp = api.competitions_list(search=slug)
    comps = getattr(resp, 'competitions', resp) or []
    for comp in comps:
        ref = comp.get('ref') if isinstance(comp, dict) else getattr(comp, 'ref', '')
        if str(ref).rstrip('/').split('/')[-1] == slug or str(ref) == slug:
            return comp
    raise LookupError(f'Competition metadata not found on Kaggle: {slug}')


def _field(obj, *names, default=None):
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def resolve_mid_quota(competition, *, api=None, settings=None, utc_today=None, api_factory=None):
    """Resolve dynamic or explicit MID quota from competition rules and daily usage."""
    cfg = dict(settings or {})
    if not cfg.get('enabled'):
        return {'status': 'disabled', 'competition': competition, 'max_mid': 0,
                'reserve_final': int(cfg.get('reserve_final', 1) or 1), 'source': 'config',
                'checked_epoch': time.time()}
    mode = cfg.get('mode', 'dynamic')
    reserve = max(1, int(cfg.get('reserve_final', 1) or 1))
    mid_cap = cfg.get('mid_cap')
    if mode == 'fixed':
        if 'daily_limit' in cfg:
            budget = compute_mid_budget(
                daily_limit=cfg['daily_limit'],
                used_today=cfg.get('used_today', 0),
                reserve_final=reserve,
                is_kernels_only=bool(cfg.get('is_kernels_only', True)),
                submissions_disabled=bool(cfg.get('submissions_disabled', False)),
                mid_cap=cfg.get('max_mid', mid_cap),
            )
            return {'status': 'ready', 'competition': competition, 'source': 'fixed_daily_limit',
                    'checked_epoch': time.time(), **budget}
        fixed = max(0, int(cfg.get('max_mid', 0)))
        return {'status': 'ready', 'competition': competition, 'max_mid': fixed,
                'reserve_final': reserve, 'is_kernels_only': bool(cfg.get('is_kernels_only', True)),
                'source': 'fixed_max_mid', 'checked_epoch': time.time()}
    pool_path = kaggle_pool.resolve_pool_path(cfg) if api is None else None
    if pool_path is not None:
        try:
            pool = kaggle_pool.KaggleAccountPool(pool_path, api_factory=api_factory, utc_today=utc_today)
            probed = pool.probe_all(
                competition,
                retry_net=_retry_net,
                find_competition=_find_competition,
                field_getter=_field,
                count_today=count_utc_today_submissions,
                utc_today=utc_today,
            )
            eligible = [r for r in probed if r.get('eligible')]
            ranked = pool.rank_candidates(probed)
            selected = ranked[0] if ranked else None
            is_k = bool(
                any(r.get('is_kernels_only') for r in eligible)
                if eligible else cfg.get('is_kernels_only', False)
            )
            sub_disabled = bool(eligible) and all(r.get('submissions_disabled') for r in eligible)
            total_daily = sum(int(r.get('daily_limit', 0) or 0) for r in eligible)
            total_used = sum(int(r.get('used_today', 0) or 0) for r in eligible)
            total_remaining = sum(int(r.get('remaining_today', 0) or 0) for r in eligible)
            total_avail = sum(int(r.get('effective_available', 0) or 0) for r in eligible)
            max_mid = min(total_avail, max(0, int(mid_cap))) if mid_cap is not None else total_avail
            safe_pool = [
                {
                    'name': r['name'],
                    'owner': r.get('owner') or '',
                    'eligible': bool(r.get('eligible')),
                    'daily_limit': int(r.get('daily_limit', 0) or 0),
                    'used_today': int(r.get('used_today', 0) or 0),
                    'remaining_today': int(r.get('remaining_today', 0) or 0),
                    'available_for_mid': int(r.get('available_for_mid', 0) or 0),
                    'effective_available': int(r.get('effective_available', 0) or 0),
                    'reserve_final': int(r.get('reserve_final', 0) or 0),
                    'reason': r.get('reason'),
                }
                for r in probed
            ]
            if not eligible:
                return {
                    'status': 'quota_unavailable',
                    'competition': competition,
                    'source': 'live_kaggle_account_pool',
                    'pool_mode': True,
                    'selected_account': None,
                    'selected_owner': None,
                    'daily_limit': 0,
                    'used_today': 0,
                    'remaining_today': 0,
                    'reserve_final': pool.default_reserve_final,
                    'available_for_mid': 0,
                    'max_mid': 0,
                    'is_kernels_only': is_k,
                    'submissions_disabled': sub_disabled,
                    'reason': 'no_eligible_pool_accounts',
                    'pool_accounts': safe_pool,
                    'checked_epoch': time.time(),
                }
            return {
                'status': 'ready',
                'competition': competition,
                'source': 'live_kaggle_account_pool',
                'pool_mode': True,
                'selected_account': selected['name'] if selected else None,
                'selected_owner': selected['owner'] if selected else None,
                'daily_limit': total_daily,
                'used_today': total_used,
                'remaining_today': total_remaining,
                'reserve_final': selected['reserve_final'] if selected else pool.default_reserve_final,
                'available_for_mid': total_avail,
                'max_mid': max_mid,
                'is_kernels_only': is_k,
                'submissions_disabled': sub_disabled,
                'reason': 'pool_quota_available' if max_mid > 0 else 'pool_quota_exhausted',
                'pool_accounts': safe_pool,
                'checked_epoch': time.time(),
            }
        except Exception as error:
            return {'status': 'quota_unavailable', 'competition': competition, 'max_mid': 0,
                    'reserve_final': reserve, 'is_kernels_only': bool(cfg.get('is_kernels_only', False)),
                    'source': 'live_kaggle_account_pool_error', 'pool_mode': True,
                    'error_type': type(error).__name__, 'error': str(error)[:240],
                    'checked_epoch': time.time()}
    try:
        if api is None:
            from rsi_ml.baseline_sources import host_kaggle_api
            api = _retry_net(host_kaggle_api)
        comp = _retry_net(lambda: _find_competition(api, competition))
        daily_limit = int(_field(comp, 'max_daily_submissions', 'maxDailySubmissions', default=0) or 0)
        is_kernels_only = bool(_field(comp, 'is_kernels_submissions_only', 'isKernelsSubmissionsOnly',
                                      default=cfg.get('is_kernels_only', False)))
        submissions_disabled = bool(_field(comp, 'submissions_disabled', 'submissionsDisabled', default=False))
        subs_resp = _retry_net(lambda: api.competition_submissions(competition, page_size=50))
        subs = getattr(subs_resp, 'submissions', subs_resp) or []
        used_today = count_utc_today_submissions(subs, utc_today=utc_today)
        budget = compute_mid_budget(
            daily_limit=daily_limit,
            used_today=used_today,
            reserve_final=reserve,
            is_kernels_only=is_kernels_only,
            submissions_disabled=submissions_disabled,
            mid_cap=mid_cap,
        )
        return {'status': 'ready', 'competition': competition, 'source': 'live_kaggle_api',
                'checked_epoch': time.time(), **budget}
    except Exception as error:
        fallback_daily = cfg.get('fallback_daily_submissions')
        if isinstance(fallback_daily, int) and not isinstance(fallback_daily, bool):
            budget = compute_mid_budget(
                daily_limit=fallback_daily,
                used_today=int(cfg.get('used_today', 0) or 0),
                reserve_final=reserve,
                is_kernels_only=bool(cfg.get('is_kernels_only', False)),
                mid_cap=mid_cap,
            )
            return {'status': 'ready', 'competition': competition, 'source': 'config_fallback',
                    'live_query_error': type(error).__name__, 'checked_epoch': time.time(), **budget}
        return {'status': 'quota_unavailable', 'competition': competition, 'max_mid': 0,
                'reserve_final': reserve, 'is_kernels_only': bool(cfg.get('is_kernels_only', False)),
                'source': 'live_kaggle_api_error', 'error_type': type(error).__name__,
                'error': str(error)[:240], 'checked_epoch': time.time()}


@contextmanager
def _ledger_lock(run_dir):
    control = Path(run_dir) / 'control'
    control.mkdir(parents=True, exist_ok=True)
    lock_path = control / 'MID_LEDGER.lock'
    with lock_path.open('a+') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _load_ledger(run_dir, settings, quota=None, *, api_factory=None):
    path = Path(run_dir) / 'control' / 'MID_LEDGER.json'
    if path.is_file():
        existing = load(path)
        if isinstance(quota, dict) and quota.get('pool_mode'):
            prev_q = existing.get('quota') if isinstance(existing.get('quota'), dict) else {}
            if float(quota.get('checked_epoch') or 0) > float(prev_q.get('checked_epoch') or 0):
                existing['quota'] = dict(quota)
                existing['max_mid'] = max(int(existing.get('max_mid', 0) or 0), int(quota.get('max_mid', 0) or 0))
        return existing
    resolved = dict(quota or {})
    if not resolved:
        resolved = resolve_mid_quota((settings or {}).get('competition', ''), settings=settings, api_factory=api_factory)
    return {
        'schema_version': 1,
        'competition': (settings or {}).get('competition'),
        'quota': resolved,
        'max_mid': int(resolved.get('max_mid', 0) or 0),
        'is_kernels_only': bool(resolved.get('is_kernels_only', (settings or {}).get('is_kernels_only', False))),
        'items': {},
        'updated_epoch': time.time(),
    }


def _quota_consumed_count(ledger):
    return sum(
        1 for item in (ledger.get('items') or {}).values()
        if item.get('phase') not in NON_QUOTA_PHASES
        and not (item.get('phase') == 'failed' and not item.get('quota_consumed'))
    )


def _discover_workspace_requests(run_dir, workspaces):
    found = []
    for task_id, ws in sorted((workspaces or {}).items()):
        root = Path(ws)
        candidates = []
        single = root / 'MID.json'
        if single.is_file():
            candidates.append((single, None))
        req_dir = root / 'control' / 'mid-requests'
        if req_dir.is_dir():
            for file in sorted(req_dir.glob('*.json')):
                candidates.append((file, file.stem))
        seen_names = set()
        for path, stem in candidates:
            try:
                payload = load(path)
            except (OSError, ValueError):
                continue
            if not isinstance(payload, dict):
                continue
            cand = str(payload.get('candidate') or stem or '').strip()
            if not cand or cand in seen_names:
                continue
            seen_names.add(cand)
            found.append({'task_id': task_id, 'workspace': str(root), 'candidate': cand,
                          'request': payload, 'source': 'workspace'})
    director_dir = Path(run_dir) / 'control' / 'mid-director-requests'
    if director_dir.is_dir():
        for file in sorted(director_dir.glob('*.json')):
            try:
                payload = load(file)
            except (OSError, ValueError):
                continue
            if not isinstance(payload, dict):
                continue
            task_id = str(payload.get('task_id') or '').strip()
            cand = str(payload.get('candidate') or file.stem).strip()
            ws = str((workspaces or {}).get(task_id) or payload.get('workspace') or '')
            if task_id and cand and ws:
                found.append({'task_id': task_id, 'workspace': ws, 'candidate': cand,
                              'request': payload, 'source': 'director'})
    return found


def sync_requests(run_dir, workspaces, settings, *, quota=None, api_factory=None):
    """Ingest workspace and Director MID requests into the run-wide ledger."""
    ledger = _load_ledger(run_dir, settings, quota=quota, api_factory=api_factory)
    items = ledger.setdefault('items', {})
    max_mid = int(ledger.get('max_mid', 0) or 0)
    precheck_failures = sum(1 for v in items.values() if v.get('phase') == 'failed' and not v.get('quota_consumed'))
    max_attempts = max(4, max_mid * 3)
    for req in _discover_workspace_requests(run_dir, workspaces):
        key = f"{req['task_id']}::{req['candidate']}"
        if key in items:
            if items[key].get('request') != req['request']:
                # Preserve the original staged payload without overwriting.
                items[key]['conflict_detected'] = True
            continue
        now = time.time()
        entry = {
            'key': key,
            'task_id': req['task_id'],
            'workspace': req['workspace'],
            'candidate': req['candidate'],
            'candidate_record_id': (req.get('request') or {}).get('candidate_record_id'),
            'request': req['request'],
            'source': req['source'],
            'is_kernels_only': bool(ledger.get('is_kernels_only')),
            'quota_consumed': False,
            'created_epoch': now,
            'phase_entered_epoch': now,
            'updated_epoch': now,
        }
        if _quota_consumed_count(ledger) >= max_mid or precheck_failures >= max_attempts:
            entry.update(phase='rejected_quota', error='Run-wide MID slot limit reached')
        else:
            entry['phase'] = 'queued'
        entry['phase_timestamps'] = {entry['phase']: now}
        items[key] = entry
    ledger['updated_epoch'] = time.time()
    save(Path(run_dir) / 'control' / 'MID_LEDGER.json', ledger)
    return ledger


def _resolve_owned(workspace, rel_or_abs, run_dir=None):
    if not rel_or_abs:
        return None
    ws = Path(workspace).resolve()
    allowed_roots = [ws]
    if run_dir is not None:
        run_root = Path(run_dir).resolve()
        for sub in ('candidates', 'evaluations', 'inputs'):
            candidate_root = (run_root / sub).resolve()
            if candidate_root not in allowed_roots:
                allowed_roots.append(candidate_root)
    p = Path(rel_or_abs)
    resolved = (ws / p).resolve() if not p.is_absolute() else p.resolve()
    if not any(resolved.is_relative_to(root) for root in allowed_roots):
        raise ValueError(f'Path must remain inside workspace: {rel_or_abs}')
    return resolved


def _is_external_symlink(entry, root_resolved):
    if not entry.is_symlink():
        return False
    try:
        return not entry.resolve(strict=False).is_relative_to(root_resolved)
    except OSError:
        return True


def _compute_bundle_fingerprint(bundle_dir):
    root = Path(bundle_dir).resolve()
    h = hashlib.sha256()
    for p in sorted(root.rglob('*')):
        rel_parts = p.relative_to(root).parts
        if any(part in EXCLUDED_BUNDLE_NAMES for part in rel_parts):
            continue
        if _is_external_symlink(p, root) or not p.is_file():
            continue
        h.update(p.relative_to(root).as_posix().encode('utf-8'))
        h.update(b'\0')
        with p.open('rb') as fh:
            while True:
                chunk = fh.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        h.update(b'\0')
    return h.hexdigest()


def _compute_file_fingerprint(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _has_custom_payload(bundle_dir, k_src, code_name):
    root = Path(bundle_dir).resolve()
    k_resolved = Path(k_src).resolve()
    skip_files = {(k_resolved / 'kernel-metadata.json').resolve(), (k_resolved / code_name).resolve()}
    for p in sorted(root.rglob('*')):
        rel_parts = p.relative_to(root).parts
        if any(part in EXCLUDED_BUNDLE_NAMES for part in rel_parts):
            continue
        if _is_external_symlink(p, root) or not p.is_file():
            continue
        if p.resolve() in skip_files:
            continue
        return True
    return False


def _run_local_check(item, settings, run_dir, ledger=None, delivery_validator=None, deadline_epoch=None):
    ws = Path(item['workspace']).resolve()
    req = item['request']
    is_kernels_only = bool(item.get('is_kernels_only'))
    raw_sub = req.get('submission_csv')
    sub_csv = _resolve_owned(ws, raw_sub, run_dir=run_dir) if raw_sub else None
    if not is_kernels_only and sub_csv is None:
        raise ValueError('submission_csv is required')
    bundle_dir = _resolve_owned(ws, req.get('bundle_dir'), run_dir=run_dir) if req.get('bundle_dir') else None
    if is_kernels_only and (not bundle_dir or not bundle_dir.is_dir()):
        raise ValueError('Kernels-only MID submission requires an existing bundle_dir')
    replay_argv = list(req.get('replay_argv') or [])
    if replay_argv:
        cwd = bundle_dir if (bundle_dir and bundle_dir.is_dir()) else ws
        timeout = 600
        if deadline_epoch:
            timeout = max(5, min(timeout, deadline_epoch - time.time()))
        env = dict(os.environ)
        env.setdefault('RSI_MID_PARITY', '1')
        proc = subprocess.run(replay_argv, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            raise RuntimeError('Local MID replay failed: ' + (proc.stderr or proc.stdout)[-300:])
    if sub_csv is not None and (not sub_csv.is_file() or sub_csv.stat().st_size == 0):
        raise ValueError('Missing or empty submission_csv after local precheck')
    dv_cfg = (settings or {}).get('delivery_validation')
    is_type_c_dv = (
        isinstance(dv_cfg, dict)
        and any('validate-type-c' in str(part) or 'type_c_validator' in str(part) for part in (dv_cfg.get('command') or []))
    )
    dv_target = bundle_dir if (is_kernels_only and bundle_dir is not None and (sub_csv is None or is_type_c_dv)) else (sub_csv if sub_csv is not None else bundle_dir)
    if delivery_validator is not None:
        dv_cfg = delivery_validator(dv_target, req, item)
    if isinstance(dv_cfg, dict) and dv_cfg.get('command'):
        from rsi_ml.candidate_evaluation import evaluate
        ev_dir = Path(run_dir) / 'mid-staging' / _unique_slug(item['key'], 48) / 'delivery-check'
        raw_dev = req.get('development_candidate')
        if not raw_dev:
            for cand_ev in (req.get('development_evidence') or []):
                if isinstance(cand_ev, str):
                    try:
                        p = _resolve_owned(ws, cand_ev, run_dir=run_dir)
                        if p and p.is_file():
                            raw_dev = str(p)
                            break
                    except ValueError:
                        continue
        if not raw_dev and sub_csv is not None:
            state_path = Path(run_dir) / 'STATE.json'
            if state_path.is_file():
                try:
                    st_data = json.loads(state_path.read_text(encoding='utf-8'))
                    cand_key = str(item.get('candidate') or '')
                    for rec in reversed(st_data.get('candidates') or []):
                        if not isinstance(rec, dict):
                            continue
                        rec_id = str(rec.get('id') or '')
                        c_obj = (rec.get('return') or {}).get('candidate')
                        if not isinstance(c_obj, dict):
                            continue
                        c_deliv = c_obj.get('delivery_path')
                        if rec_id == cand_key or _slugify(rec_id) == cand_key or (c_deliv and Path(c_deliv).resolve() == sub_csv.resolve()):
                            c_path = c_obj.get('path')
                            if isinstance(c_path, str) and c_path:
                                try:
                                    p = _resolve_owned(ws, c_path, run_dir=run_dir)
                                    if p and p.is_file() and p.resolve() != sub_csv.resolve():
                                        raw_dev = str(p)
                                        break
                                except ValueError:
                                    pass
                except (OSError, ValueError, TypeError):
                    pass
        if not raw_dev and sub_csv is not None:
            cands_root = (Path(run_dir) / 'candidates').resolve()
            cand_dir = sub_csv.parent.resolve()
            if cand_dir != cands_root and cand_dir.is_relative_to(cands_root):
                siblings = [p for p in sorted(cand_dir.iterdir()) if p.is_file() and p.resolve() != sub_csv.resolve() and p.suffix.lower() in ('.csv', '.parquet', '.json', '.npz')]
                if len(siblings) == 1:
                    raw_dev = str(siblings[0])
        dev_cand = _resolve_owned(ws, raw_dev, run_dir=run_dir) if raw_dev else None
        ev_req = {
            'scope': 'delivery',
            'workspace': str(ws),
            'candidate': str(dv_target),
            'development_candidate': str(dev_cand) if dev_cand else str(dv_target),
            'evaluation': dv_cfg,
            'evidence': str(ev_dir),
            'deadline_epoch': deadline_epoch or (time.time() + 120),
        }
        if (settings or {}).get('allow_readonly_symlinks'):
            ev_req['allow_readonly_symlinks'] = True
        if (settings or {}).get('forbidden_symlink_roots'):
            ev_req['forbidden_symlink_roots'] = list(settings['forbidden_symlink_roots'])
        receipt = evaluate(ev_req)
        if receipt.get('valid') is not True:
            raise ValueError('MID candidate failed delivery validation')
        item['delivery_check'] = {'valid': True, 'receipt': str(ev_dir / 'RECEIPT.json')}

    fp = _compute_bundle_fingerprint(bundle_dir) if is_kernels_only else _compute_file_fingerprint(sub_csv)
    item['bundle_fingerprint'] = fp
    dedup_enabled = bool((settings or {}).get('dedup_by_content', is_kernels_only))
    if dedup_enabled and isinstance(ledger, dict):
        for other_key, other in (ledger.get('items') or {}).items():
            if other_key == item.get('key'):
                continue
            if other.get('bundle_fingerprint') == fp and other.get('phase') not in ('failed', 'rejected_quota', 'deduped_existing', 'dedup_wait'):
                item['deduped_from'] = other_key
                item['quota_consumed'] = False
                if other.get('phase') == 'scored':
                    if other.get('public_score') is not None:
                        item['public_score'] = other['public_score']
                    return 'deduped_existing'
                return 'dedup_wait'

    if is_kernels_only:
        item['bundle_dir'] = str(bundle_dir)
        item['submission_csv'] = str(sub_csv) if sub_csv is not None else ''
        k_src = _find_kernel_dir(bundle_dir)
        orig_meta = load(k_src / 'kernel-metadata.json')
        code_name = orig_meta.get('code_file')
        if not code_name or not (k_src / code_name).is_file():
            raise ValueError('kernel-metadata.json code_file is missing inside bundle_dir')
        if _has_custom_payload(bundle_dir, k_src, code_name):
            return 'dataset_push'
        return 'kernel_push'
    item['submission_csv'] = str(sub_csv)
    return 'submit_pending'


def _find_kernel_dir(bundle_dir):
    root = Path(bundle_dir)
    if (root / 'kernel-metadata.json').is_file():
        return root
    sub = root / 'notebook'
    if (sub / 'kernel-metadata.json').is_file():
        return sub
    raise ValueError('bundle_dir lacks kernel-metadata.json (root or notebook/)')


def _stage_dataset_and_kernel(item, settings, run_dir, owner):
    comp = (settings or {}).get('competition') or ''
    prefix = _slugify((settings or {}).get('prefix') or comp[:12] or 'rsi', 16)
    tag = _unique_slug(item['key'], 22)
    staging = Path(run_dir) / 'mid-staging' / _unique_slug(item['key'], 48)
    upload = staging / 'upload'
    kernel = staging / 'kernel'
    if upload.exists():
        shutil.rmtree(upload)
    if kernel.exists():
        shutil.rmtree(kernel)
    upload.mkdir(parents=True, exist_ok=True)
    kernel.mkdir(parents=True, exist_ok=True)

    bundle_dir = Path(item['bundle_dir'])
    k_src = _find_kernel_dir(bundle_dir)
    orig_meta = load(k_src / 'kernel-metadata.json')
    code_name = orig_meta.get('code_file')
    if not code_name or not (k_src / code_name).is_file():
        raise ValueError('kernel-metadata.json code_file is missing inside bundle_dir')

    dataset_slug = f'{prefix}-{tag}-mid-assets'[:50].strip('-')
    kernel_slug = f'{prefix}-{tag}-mid-infer'[:50].strip('-')
    dataset_ref = f'{owner}/{dataset_slug}'
    kernel_ref = f'{owner}/{kernel_slug}'

    # Copy bundle payload except kernel metadata, workspace internals, and external read-only symlinks (recursively).
    bundle_root = bundle_dir.resolve()
    k_resolved = k_src.resolve()

    def _copytree_ignore(folder, names):
        base = Path(folder)
        ignored = set(EXCLUDED_BUNDLE_NAMES) & set(names)
        for n in names:
            if n in ignored:
                continue
            if _is_external_symlink(base / n, bundle_root):
                ignored.add(n)
        return ignored

    for child in sorted(bundle_root.iterdir()):
        if child.name in EXCLUDED_BUNDLE_NAMES or _is_external_symlink(child, bundle_root):
            continue
        if k_resolved == bundle_root and child.name in ('kernel-metadata.json', code_name):
            continue
        if child.resolve() == k_resolved:
            for sub in sorted(child.iterdir()):
                if sub.name in ('kernel-metadata.json', code_name) or sub.name in EXCLUDED_BUNDLE_NAMES:
                    continue
                if _is_external_symlink(sub, bundle_root):
                    continue
                dest = upload / sub.name
                if sub.is_dir():
                    shutil.copytree(sub, dest, ignore=_copytree_ignore)
                else:
                    shutil.copy2(sub, dest)
            continue
        dest = upload / child.name
        if child.is_dir():
            shutil.copytree(child, dest, ignore=_copytree_ignore)
        else:
            shutil.copy2(child, dest)

    has_payload = any(upload.iterdir())
    code_src = k_src / code_name
    code_dst = kernel / code_name
    ds_sources = [s for s in (orig_meta.get('dataset_sources') or []) if s and s != dataset_ref]

    if has_payload:
        save(upload / 'dataset-metadata.json', {
            'id': dataset_ref,
            'title': dataset_slug,
            'licenses': [{'name': 'other'}],
            'description': 'Private frozen MID inference assets from RSI run.',
        })
        setup = (
            "from pathlib import Path\n"
            "import os\n"
            f"_mid_mounts = [p for p in Path('/kaggle/input').rglob({dataset_slug!r}) if p.is_dir()]\n"
            "if _mid_mounts:\n"
            "    os.environ.setdefault('RSI_MID_ASSET_ROOT', str(_mid_mounts[0]))\n"
            "    for _item in _mid_mounts[0].iterdir():\n"
            "        _dst = Path.cwd() / _item.name\n"
            "        if not _dst.exists():\n"
            "            try: os.symlink(_item, _dst)\n"
            "            except OSError: pass\n"
        )
        if code_src.suffix == '.ipynb':
            nb = json.loads(code_src.read_text())
            nb.setdefault('cells', []).insert(0, {
                'id': 'rsi-mid-assets', 'cell_type': 'code', 'execution_count': None,
                'metadata': {}, 'outputs': [], 'source': setup,
            })
            save(code_dst, nb)
        else:
            code_dst.write_text(setup + '\n' + code_src.read_text())
        ds_sources.append(dataset_ref)
    else:
        shutil.copy2(code_src, code_dst)

    meta = {
        'id': kernel_ref,
        'title': kernel_slug,
        'code_file': code_name,
        'language': orig_meta.get('language', 'python'),
        'kernel_type': orig_meta.get('kernel_type', 'script' if code_src.suffix == '.py' else 'notebook'),
        'is_private': True,
        'enable_gpu': bool(orig_meta.get('enable_gpu', False)),
        'enable_tpu': False,
        'enable_internet': False,
        'dataset_sources': ds_sources,
        'model_sources': list(orig_meta.get('model_sources') or []),
        'competition_sources': [comp],
        'kernel_sources': list(orig_meta.get('kernel_sources') or []),
    }
    if meta['enable_gpu'] and orig_meta.get('machine_shape'):
        meta['machine_shape'] = orig_meta['machine_shape']
    if orig_meta.get('docker_image'):
        meta['docker_image'] = orig_meta['docker_image']
    save(kernel / 'kernel-metadata.json', meta)
    return (upload if has_payload else None), kernel, (dataset_ref if has_payload else None), kernel_ref


def _owner_for_api(api, settings, item=None):
    if isinstance(item, dict) and item.get('kaggle_owner'):
        return item['kaggle_owner']
    if (settings or {}).get('kaggle_owner'):
        return settings['kaggle_owner']
    cfg_user = getattr(api, 'get_config_value', lambda *_: None)(getattr(api, 'CONFIG_NAME_USER', 'username'))
    if cfg_user:
        return cfg_user
    raise ValueError('kaggle_owner could not be determined from settings or Kaggle credentials')


def _live_remaining_before_submit(api, competition, reserve_final, *, allow_zero_reserve=False, utc_today=None):
    try:
        comp = _retry_net(lambda: _find_competition(api, competition))
        daily = int(_field(comp, 'max_daily_submissions', 'maxDailySubmissions', default=0) or 0)
        subs_resp = _retry_net(lambda: api.competition_submissions(competition, page_size=50))
        subs = getattr(subs_resp, 'submissions', subs_resp) or []
        used = count_utc_today_submissions(subs, utc_today=utc_today)
        # Keep reserve_final slots untouched after this submission succeeds.
        min_reserve = 0 if allow_zero_reserve else 1
        needed = max(min_reserve, int(0 if reserve_final is None else reserve_final))
        return max(0, daily - used) > needed
    except Exception:
        # Let explicit API response fail cleanly if quota lookup fails transiently at submit time.
        return True


def _bind_pool_account(item, chosen):
    item['account_name'] = chosen['name']
    if chosen.get('owner'):
        item['kaggle_owner'] = chosen['owner']
    item['account_reserve_final'] = int(chosen.get('reserve_final', 0) or 0)


_ACTIVE_PHASES = frozenset({'dataset_push', 'dataset_wait', 'kernel_push', 'kernel_wait', 'submit_pending', 'score_wait'})
_DEFAULT_MAX_KERNEL_SOURCE_BYTES = 950_000
_DEFAULT_MAX_SCORE_WAIT_SECONDS = 5400


def _check_kernel_source_size(kernel_dir, settings):
    """Fail fast before Kaggle SaveKernel when script/notebook body exceeds 1MB cap."""
    limit = int((settings or {}).get('max_kernel_source_bytes', _DEFAULT_MAX_KERNEL_SOURCE_BYTES) or 0)
    if limit <= 0 or not kernel_dir:
        return
    kdir = Path(str(kernel_dir))
    meta_path = kdir / 'kernel-metadata.json'
    if not meta_path.is_file():
        return
    try:
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
    except Exception:
        return
    code_file = str(meta.get('code_file') or '').strip()
    if not code_file:
        return
    code_path = kdir / code_file
    if not code_path.is_file():
        return
    size = code_path.stat().st_size
    if size > limit:
        raise RuntimeError(
            f'Kernel source {code_file} is {size} bytes (> {limit} bytes Kaggle 1MB SaveKernel limit); '
            'move large weights/helpers/data into companion dataset payload'
        )


def _busy_type_c_accounts(ledger, *, exclude_key=None):
    return {
        str(other.get('account_name'))
        for k_other, other in (ledger.get('items') or {}).items()
        if k_other != exclude_key
        and isinstance(other, dict)
        and other.get('is_kernels_only')
        and other.get('phase') in _ACTIVE_PHASES
        and other.get('account_name')
    }


def _claim_key_for(run_dir, item):
    return f"{Path(run_dir).resolve()}::{item['key']}"


def _failover_item_account(item, settings, run_dir, pool, comp, *, exhausted=False, ineligible=False, reason='', utc_today=None, busy_accounts=()):
    if pool is None:
        return False
    old_acc = item.get('account_name')
    claim_key = _claim_key_for(run_dir, item)
    if old_acc:
        pool.mark_account_status(
            comp, old_acc, exhausted=exhausted, ineligible=ineligible,
            reason=reason, claim_key=claim_key, utc_today=utc_today,
        )
        tried = list(item.get('tried_accounts') or [])
        if old_acc not in tried:
            tried.append(old_acc)
        item['tried_accounts'] = tried
    max_failovers = (
        max(1, int((settings or {}).get('max_type_c_account_failovers', 2) or 2))
        if item.get('is_kernels_only')
        else max(1, len(pool.accounts))
    )
    if int(item.get('account_failovers', 0) or 0) >= max_failovers:
        return False
    chosen, probed = pool.claim_account(
        comp,
        claim_key,
        retry_net=_retry_net,
        find_competition=_find_competition,
        field_getter=_field,
        count_today=count_utc_today_submissions,
        exclude_accounts=set(item.get('tried_accounts') or ()) | set(busy_accounts or ()),
        utc_today=utc_today,
        type_c_exclusive=bool(item.get('is_kernels_only')),
    )
    if chosen is None:
        tried_set = set(item.get('tried_accounts') or ())
        busy_set = set(busy_accounts or ())
        has_busy_alt = any(
            r.get('name') not in tried_set
            and r.get('eligible')
            and int(r.get('effective_available', 0) or 0) > 0
            and (r.get('type_c_busy') or r.get('name') in busy_set)
            for r in (probed or ())
        )
        if has_busy_alt:
            for stale_key in (
                'account_name', 'account_owner', 'account_reserve_final',
                'submit_attempted', 'submit_message', 'submission_ref', 'submit_net_retries',
            ):
                item.pop(stale_key, None)
            if item.get('is_kernels_only'):
                for k_key in ('dataset', 'dataset_created', 'kernel', 'kernel_dir', 'kernel_version', 'upload_dir'):
                    item.pop(k_key, None)
            item['account_failovers'] = int(item.get('account_failovers', 0) or 0) + 1
            item.setdefault('failover_history', []).append({
                'from': old_acc,
                'to': None,
                'reason': ('deferred_all_busy:' + str(reason))[:240],
                'epoch': time.time(),
            })
            item['phase'] = 'queued'
            return 'deferred'
        return False
    _bind_pool_account(item, chosen)
    item['account_failovers'] = int(item.get('account_failovers', 0) or 0) + 1
    item.setdefault('failover_history', []).append({
        'from': old_acc,
        'to': chosen['name'],
        'reason': str(reason)[:240],
        'epoch': time.time(),
    })
    for stale_key in ('submit_attempted', 'submit_message', 'submission_ref', 'submit_net_retries'):
        item.pop(stale_key, None)
    if item.get('is_kernels_only'):
        for k_key in ('dataset', 'dataset_created', 'kernel', 'kernel_dir', 'kernel_version', 'upload_dir'):
            item.pop(k_key, None)
        bundle_dir = Path(str(item.get('bundle_dir') or ''))
        if bundle_dir.is_dir():
            k_src = _find_kernel_dir(bundle_dir)
            orig_meta = load(k_src / 'kernel-metadata.json')
            code_name = orig_meta.get('code_file')
            item['phase'] = 'dataset_push' if (code_name and _has_custom_payload(bundle_dir, k_src, code_name)) else 'kernel_push'
        else:
            item['phase'] = 'dataset_push'
    else:
        item['phase'] = 'submit_pending'
    return True


def _mid_submit_message(item, settings):
    existing = item.get('submit_message')
    if isinstance(existing, str) and existing:
        return existing
    prefix = _slugify((settings or {}).get('prefix') or 'rsi', 16)
    if item.get('is_kernels_only'):
        tag = f"kv{int(item.get('kernel_version', 0) or 0)}"
    else:
        sub_path = Path(str(item.get('submission_csv') or ''))
        if sub_path.is_file():
            tag = hashlib.sha256(sub_path.read_bytes()).hexdigest()[:10]
        else:
            tag = 'nofile'
    msg = f"rsi-mid {prefix} {item['task_id']} {item['candidate']} {tag}"[:120]
    item['submit_message'] = msg
    return msg


def _reconcile_submission_ref(api, competition, msg):
    subs_resp = _retry_net(lambda: api.competition_submissions(competition, page_size=30))
    subs = getattr(subs_resp, 'submissions', subs_resp) or []
    for sub in subs:
        desc = str(_field(sub, 'description', 'message', default='') or '')
        if desc == msg:
            ref = _field(sub, 'ref')
            if ref:
                return str(ref)
    return None


def _advance_item(item, settings, run_dir, ledger, api, delivery_validator=None, deadline_epoch=None, pool=None, utc_today=None):
    prev_phase = item['phase']
    if prev_phase in TERMINAL_PHASES:
        return item
    phase = prev_phase
    comp = ledger.get('competition') or (settings or {}).get('competition')
    reserve = int((ledger.get('quota') or {}).get('reserve_final', (settings or {}).get('reserve_final', 1)) or 1)
    claim_key = _claim_key_for(run_dir, item) if pool is not None else None
    active_phases = _ACTIVE_PHASES
    busy_type_c = _busy_type_c_accounts(ledger, exclude_key=item.get('key')) if item.get('is_kernels_only') else set()

    def _stamp_phase(it):
        now_ts = time.time()
        it['updated_epoch'] = now_ts
        if it.get('phase') != prev_phase:
            it['phase_entered_epoch'] = now_ts
            it.setdefault('phase_timestamps', {})[it['phase']] = now_ts
        elif 'phase_entered_epoch' not in it:
            it['phase_entered_epoch'] = it.get('created_epoch') or now_ts
        return it

    def _resolve_item_api():
        if api is not None:
            return api
        if pool is None:
            return None
        if not item.get('account_name'):
            chosen, probed = pool.claim_account(
                comp,
                claim_key,
                retry_net=_retry_net,
                find_competition=_find_competition,
                field_getter=_field,
                count_today=count_utc_today_submissions,
                exclude_accounts=set(item.get('tried_accounts') or ()) | busy_type_c,
                utc_today=utc_today,
                type_c_exclusive=bool(item.get('is_kernels_only')),
            )
            if chosen is None:
                tried_set = set(item.get('tried_accounts') or ())
                if any(
                    r.get('name') not in tried_set and str(r.get('reason') or '').startswith('probe_error:')
                    for r in (probed or ())
                ):
                    raise ConnectionError('Transient Kaggle pool probe error; retrying on next tick')
                raise RuntimeError('All pool accounts exhausted or ineligible for this competition')
            _bind_pool_account(item, chosen)
        return _retry_net(lambda: pool.get_api(item['account_name']))

    try:
        if phase == 'queued':
            cached_next = item.get('local_check_next_phase')
            if isinstance(cached_next, str) and cached_next in active_phases:
                next_phase = cached_next
            else:
                next_phase = _run_local_check(item, settings, run_dir, ledger, delivery_validator, deadline_epoch)
                if next_phase in active_phases:
                    item['local_check_next_phase'] = next_phase
            if next_phase in active_phases and pool is not None and api is None:
                tried_set = set(item.get('tried_accounts') or ())
                chosen, probed = pool.claim_account(
                    comp,
                    claim_key,
                    retry_net=_retry_net,
                    find_competition=_find_competition,
                    field_getter=_field,
                    count_today=count_utc_today_submissions,
                    exclude_accounts=tried_set | busy_type_c,
                    preferred_account=item.get('account_name'),
                    utc_today=utc_today,
                    type_c_exclusive=bool(item.get('is_kernels_only')),
                )
                if chosen is None:
                    has_busy_alt = any(
                        r.get('name') not in tried_set
                        and r.get('eligible')
                        and int(r.get('effective_available', 0) or 0) > 0
                        and (r.get('type_c_busy') or r.get('name') in busy_type_c)
                        for r in (probed or ())
                    )
                    probe_errs = [
                        str(r.get('reason') or '')
                        for r in (probed or ())
                        if r.get('name') not in tried_set and str(r.get('reason') or '').startswith('probe_error:')
                    ]
                    if has_busy_alt:
                        item['phase'] = 'queued'
                    elif probe_errs:
                        retries = int(item.get('pool_probe_retries', 0) or 0) + 1
                        max_probe = max(1, int((settings or {}).get('max_pool_probe_retries', 6) or 6))
                        item['pool_probe_retries'] = retries
                        item['last_transient_error'] = f'pool probe transient error ({probe_errs[0]})'
                        if retries <= max_probe:
                            item['phase'] = 'queued'
                        else:
                            item['phase'] = 'failed'
                            item['quota_consumed'] = False
                            item['error'] = f'Kaggle pool probe failed after {retries} attempts: {probe_errs[0]}'
                    else:
                        item['phase'] = 'rejected_quota'
                        item['quota_consumed'] = False
                        item['error'] = 'All pool accounts exhausted or ineligible for this competition'
                else:
                    item.pop('pool_probe_retries', None)
                    _bind_pool_account(item, chosen)
                    item['phase'] = next_phase
            else:
                item['phase'] = next_phase
        elif phase == 'dedup_wait':
            orig = (ledger.get('items') or {}).get(item.get('deduped_from'))
            if not orig or orig.get('phase') in ('failed', 'rejected_quota'):
                item.pop('deduped_from', None)
                item['phase'] = 'queued'
            elif orig.get('phase') == 'scored':
                if orig.get('public_score') is not None:
                    item['public_score'] = orig['public_score']
                item['quota_consumed'] = False
                item['phase'] = 'deduped_existing'
        elif phase == 'dataset_push':
            cur_api = _resolve_item_api()
            owner = _owner_for_api(cur_api, settings, item=item)
            upload, kernel_dir, dataset_ref, kernel_ref = _stage_dataset_and_kernel(item, settings, run_dir, owner)
            item.update(dataset=dataset_ref, kernel=kernel_ref, kernel_dir=str(kernel_dir),
                        upload_dir=str(upload) if upload is not None else None)
            if upload is None or dataset_ref is None:
                item['phase'] = 'kernel_push'
                return _stamp_phase(item)
            if item.get('dataset_created'):
                resp = cur_api.dataset_create_version(str(upload), f"mid {item['candidate']}", quiet=True,
                                                      convert_to_csv=False, dir_mode='zip')
            else:
                try:
                    resp = cur_api.dataset_create_new(str(upload), public=False, quiet=True,
                                                      convert_to_csv=False, dir_mode='zip')
                    item['dataset_created'] = True
                except Exception as exc:
                    if '409' in str(exc) or 'already exists' in str(exc).lower():
                        resp = cur_api.dataset_create_version(str(upload), f"mid {item['candidate']}", quiet=True,
                                                              convert_to_csv=False, dir_mode='zip')
                        item['dataset_created'] = True
                    else:
                        raise
            err = _field(resp, 'error')
            if err:
                raise RuntimeError(f'Dataset push error: {err}')
            item['phase'] = 'dataset_wait'
        elif phase == 'dataset_wait':
            cur_api = _resolve_item_api()
            try:
                st = str(_retry_net(lambda: cur_api.dataset_status(item['dataset']))).strip().lower()
            except Exception as ds_exc:
                err_txt = kaggle_pool.format_api_error(ds_exc, max_len=240).lower()
                is_prop_race = (
                    ('403' in err_txt and ('datasets.get' in err_txt or 'permission_denied' in err_txt or 'forbidden' in err_txt))
                    or ('404' in err_txt and 'not found' in err_txt)
                )
                if is_prop_race:
                    prop_retries = int(item.get('dataset_wait_prop_retries', 0) or 0) + 1
                    max_prop = max(1, int((settings or {}).get('max_dataset_propagation_retries', 8) or 8))
                    if prop_retries <= max_prop:
                        item['dataset_wait_prop_retries'] = prop_retries
                        item['last_transient_error'] = kaggle_pool.format_api_error(ds_exc, max_len=240)
                        item['updated_epoch'] = time.time()
                        return _stamp_phase(item)
                raise
            item.pop('dataset_wait_prop_retries', None)
            if 'ready' in st:
                item['phase'] = 'kernel_push'
            elif 'error' in st or 'fail' in st:
                raise RuntimeError(f'Dataset indexing failed: {st}')
        elif phase == 'kernel_push':
            cur_api = _resolve_item_api()
            if not item.get('kernel_dir') or not Path(str(item['kernel_dir'])).is_dir():
                owner = _owner_for_api(cur_api, settings, item=item)
                upload, kernel_dir, dataset_ref, kernel_ref = _stage_dataset_and_kernel(item, settings, run_dir, owner)
                item.update(dataset=dataset_ref, kernel=kernel_ref, kernel_dir=str(kernel_dir),
                            upload_dir=str(upload) if upload is not None else None)
            _check_kernel_source_size(item.get('kernel_dir'), settings)
            timeout = str((settings or {}).get('kernel_timeout_seconds', 3600))
            resp = cur_api.kernels_push(item['kernel_dir'], timeout=timeout)
            err = _field(resp, 'error')
            ver = int(_field(resp, 'version_number', 'versionNumber', default=0) or 0)
            if err or ver <= 0:
                raise RuntimeError(f'Kernel push failed: {err or "missing version_number"}')
            item['kernel_version'] = ver
            item['phase'] = 'kernel_wait'
        elif phase == 'kernel_wait':
            cur_api = _resolve_item_api()
            resp = _retry_net(lambda: cur_api.kernels_status(item['kernel']))
            raw_status = str(_field(resp, 'status', default='')).upper()
            if 'COMPLETE' in raw_status:
                sub_name = str((settings or {}).get('submission_filename') or 'submission.csv')
                out_dir = Path(run_dir) / 'mid-staging' / _unique_slug(item['key'], 48) / 'kernel-output'
                out_dir.mkdir(parents=True, exist_ok=True)
                _retry_net(lambda: cur_api.kernels_output(item['kernel'], str(out_dir),
                                                          file_pattern=rf'^{re.escape(sub_name)}$',
                                                          force=True, quiet=True, page_size=50))
                sub_out = out_dir / sub_name
                if not sub_out.is_file() or sub_out.stat().st_size == 0:
                    raise RuntimeError(f'Kaggle kernel completed without {sub_name} output')
                item['phase'] = 'submit_pending'
            elif 'ERROR' in raw_status or 'CANCEL' in raw_status:
                msg = _field(resp, 'failure_message', 'failureMessage', default=raw_status)
                raise RuntimeError(f'Kaggle kernel failed: {msg}')
        elif phase == 'submit_pending':
            max_attempts = (len(pool.accounts) + 1) if (pool is not None and not item.get('is_kernels_only')) else 1
            for _attempt in range(max_attempts):
                cur_api = _resolve_item_api()
                msg = _mid_submit_message(item, settings)
                if item.get('submit_attempted'):
                    try:
                        reconciled = _reconcile_submission_ref(cur_api, comp, msg)
                    except Exception as recon_exc:
                        if _is_transient_net_error(recon_exc):
                            item['quota_consumed'] = False
                            item['last_transient_error'] = str(recon_exc)[:240]
                            item['updated_epoch'] = time.time()
                            return item
                        raise
                    if reconciled:
                        item['submission_ref'] = reconciled
                        item['quota_consumed'] = True
                        item['score_wait_started_epoch'] = time.time()
                        item['phase'] = 'score_wait'
                        if pool is not None:
                            pool.release_claim(comp, item.get('account_name'), claim_key, utc_today=utc_today)
                        return _stamp_phase(item)
                has_acc_reserve = item.get('account_reserve_final') is not None
                item_reserve = int(item['account_reserve_final']) if has_acc_reserve else reserve
                if not _live_remaining_before_submit(cur_api, comp, item_reserve, allow_zero_reserve=has_acc_reserve, utc_today=utc_today):
                    fo_res = (
                        _failover_item_account(
                            item, settings, run_dir, pool, comp,
                            exhausted=True, reason='live_quota_exhausted', utc_today=utc_today,
                            busy_accounts=busy_type_c,
                        )
                        if pool is not None else False
                    )
                    if fo_res:
                        if fo_res == 'deferred' or item.get('is_kernels_only'):
                            return _stamp_phase(item)
                        continue
                    raise RuntimeError('Daily quota exhausted when reserving final submission slot')
                item['submit_attempted'] = True
                try:
                    if item.get('is_kernels_only'):
                        sub_name = str((settings or {}).get('submission_filename') or 'submission.csv')
                        resp = cur_api.competition_submit_code(
                            file_name=sub_name, message=msg, competition=comp,
                            kernel=item['kernel'], kernel_version=int(item['kernel_version']), quiet=True,
                        )
                    else:
                        resp = cur_api.competition_submit(
                            file_name=str(item['submission_csv']), message=msg, competition=comp, quiet=True,
                        )
                    ref = _field(resp, 'ref')
                    if not ref:
                        ref = _reconcile_submission_ref(cur_api, comp, msg)
                    if not ref:
                        raise RuntimeError('Kaggle submission returned no submission ref')
                    item['submission_ref'] = str(ref)
                    item['quota_consumed'] = True
                    item['score_wait_started_epoch'] = time.time()
                    item['phase'] = 'score_wait'
                    if pool is not None:
                        pool.release_claim(comp, item.get('account_name'), claim_key, utc_today=utc_today)
                    break
                except Exception as submit_exc:
                    if _is_transient_net_error(submit_exc):
                        delays = _net_retry_delays()
                        if delays and delays[0] > 0:
                            time.sleep(delays[0])
                        try:
                            reconciled = _reconcile_submission_ref(cur_api, comp, msg)
                        except Exception:
                            item['quota_consumed'] = False
                            item['last_transient_error'] = str(submit_exc)[:240]
                            item['phase'] = 'submit_pending'
                            item['updated_epoch'] = time.time()
                            return item
                        if reconciled:
                            item['submission_ref'] = reconciled
                            item['quota_consumed'] = True
                            item['score_wait_started_epoch'] = time.time()
                            item['phase'] = 'score_wait'
                            if pool is not None:
                                pool.release_claim(comp, item.get('account_name'), claim_key, utc_today=utc_today)
                        else:
                            retries = int(item.get('submit_net_retries', 0) or 0) + 1
                            item['submit_net_retries'] = retries
                            item['quota_consumed'] = False
                            item['last_transient_error'] = str(submit_exc)[:240]
                            max_retries = max(1, int((settings or {}).get('max_submit_net_retries', 3) or 3))
                            if retries <= max_retries:
                                item['phase'] = 'submit_pending'
                            else:
                                raise RuntimeError(
                                    f'Transient network error after {retries} submit attempts (quota preserved): {submit_exc}'
                                ) from submit_exc
                        break
                    is_q = kaggle_pool.is_quota_error(submit_exc)
                    is_e = kaggle_pool.is_eligibility_error(submit_exc)
                    if pool is not None and (is_q or is_e):
                        fo_res = _failover_item_account(
                            item, settings, run_dir, pool, comp,
                            exhausted=is_q, ineligible=is_e, reason=kaggle_pool.format_api_error(submit_exc, max_len=240), utc_today=utc_today,
                            busy_accounts=busy_type_c,
                        )
                        if fo_res:
                            if fo_res == 'deferred' or item.get('is_kernels_only'):
                                return _stamp_phase(item)
                            continue
                    raise
        elif phase == 'score_wait':
            started_wait = float(item.get('score_wait_started_epoch') or item.get('phase_updated_epoch') or item.get('updated_epoch') or time.time())
            item['score_wait_started_epoch'] = started_wait
            cur_api = _resolve_item_api()
            subs_resp = _retry_net(lambda: cur_api.competition_submissions(comp, page_size=50))
            subs = getattr(subs_resp, 'submissions', subs_resp) or []
            target = next((s for s in subs if str(_field(s, 'ref', default='')) == str(item['submission_ref'])), None)
            if target is not None:
                st = str(_field(target, 'status', default=''))
                err_desc = _field(target, 'error_description', default='') or ''
                raw_score = _field(target, 'public_score', 'publicScore', default=None)
                if 'COMPLETE' in st.upper():
                    try:
                        val = float(raw_score)
                        if not math.isfinite(val):
                            raise ValueError('non-finite public_score')
                    except (TypeError, ValueError) as exc:
                        raise RuntimeError(f'Completed submission lacked numeric public_score: {raw_score!r}') from exc
                    item['public_score'] = val
                    item['submission_status'] = st
                    item['phase'] = 'scored'
                elif 'ERROR' in st.upper() or err_desc:
                    item['submission_status'] = st
                    raise RuntimeError(f'Kaggle scoring error: {err_desc or st}')
            if item.get('phase') == 'score_wait':
                max_wait = float((settings or {}).get('max_score_wait_seconds', _DEFAULT_MAX_SCORE_WAIT_SECONDS) or 0)
                if max_wait > 0 and (time.time() - started_wait) > max_wait:
                    item['phase'] = 'stalled_timeout'
                    item['error'] = (
                        f'score_wait exceeded {int(max_wait)}s without completion '
                        f'(submission_ref={item.get("submission_ref")})'
                    )
                    if pool is not None:
                        pool.release_claim(comp, item.get('account_name'), claim_key, utc_today=utc_today, release_type_c=True)
    except Exception as error:
        retryable_push = (
            phase == 'dataset_push'
            or (phase == 'kernel_push' and not item.get('kernel_version'))
        )
        if (
            phase in ('dataset_wait', 'kernel_wait', 'score_wait')
            or retryable_push
            or (phase == 'submit_pending' and not item.get('submit_attempted'))
        ) and _is_transient_net_error(error):
            if phase == 'submit_pending' or retryable_push:
                retry_key = 'submit_net_retries' if phase == 'submit_pending' else 'push_net_retries'
                max_key = 'max_submit_net_retries' if phase == 'submit_pending' else 'max_push_net_retries'
                retries = int(item.get(retry_key, 0) or 0) + 1
                item[retry_key] = retries
                max_retries = max(1, int((settings or {}).get(max_key, 3) or 3))
                if retries > max_retries:
                    item['phase'] = 'failed'
                    item['error'] = kaggle_pool.format_api_error(error, max_len=400)
                    if pool is not None:
                        pool.release_claim(comp, item.get('account_name'), claim_key, utc_today=utc_today, release_type_c=True)
                else:
                    item['last_transient_error'] = str(error)[:240]
            else:
                item['last_transient_error'] = str(error)[:240]
        elif (
            pool is not None
            and phase in ('dataset_push', 'kernel_push')
            and (kaggle_pool.is_quota_error(error) or kaggle_pool.is_eligibility_error(error))
            and _failover_item_account(
                item, settings, run_dir, pool, comp,
                exhausted=kaggle_pool.is_quota_error(error),
                ineligible=kaggle_pool.is_eligibility_error(error),
                reason=kaggle_pool.format_api_error(error, max_len=240),
                utc_today=utc_today,
                busy_accounts=busy_type_c,
            )
        ):
            pass
        else:
            item['phase'] = 'failed'
            item['error'] = kaggle_pool.format_api_error(error, max_len=400)
            if pool is not None:
                pool.release_claim(comp, item.get('account_name'), claim_key, utc_today=utc_today, release_type_c=True)
    if pool is not None and item.get('phase') in TERMINAL_PHASES:
        pool.release_claim(comp, item.get('account_name'), claim_key, utc_today=utc_today, release_type_c=True)
    return _stamp_phase(item)


def sanitize_feedback(ledger, task_id=None):
    """Project safe public MID feedback (never exposes private_score or host secrets)."""
    items = list((ledger.get('items') or {}).values())
    if task_id is not None:
        items = [x for x in items if x.get('task_id') == task_id]
    safe_fields = ('task_id', 'candidate', 'candidate_record_id', 'phase', 'is_kernels_only', 'dataset', 'kernel',
                   'kernel_version', 'submission_ref', 'public_score', 'submission_status',
                   'account_name', 'account_failovers',
                   'deduped_from', 'error', 'quota_consumed', 'updated_epoch')
    used = _quota_consumed_count(ledger)
    max_mid = int(ledger.get('max_mid', 0) or 0)
    return {
        'schema_version': 1,
        'competition': ledger.get('competition'),
        'max_mid': max_mid,
        'used_mid': used,
        'remaining_mid': max(0, max_mid - used),
        'quota': ledger.get('quota'),
        'items': [{k: row.get(k) for k in safe_fields if row.get(k) is not None or k in ('task_id', 'candidate', 'phase')}
                  for row in sorted(items, key=lambda r: (r.get('created_epoch', 0), r.get('key', '')))],
        'updated_epoch': time.time(),
    }


def write_feedback(run_dir, ledger, workspaces=None):
    run_path = Path(run_dir)
    live_payload = sanitize_feedback(ledger)
    save(run_path / 'live' / 'MID_FEEDBACK.json', live_payload)
    ws_map = dict(workspaces or {})
    for item in (ledger.get('items') or {}).values():
        if item.get('workspace'):
            ws_map.setdefault(item['task_id'], item['workspace'])
    inputs_root = (run_path / 'inputs').resolve()
    for tid, ws in ws_map.items():
        if tid == 't0-baseline':
            continue
        ws_dir = Path(ws)
        if ws_dir.is_dir():
            try:
                if ws_dir.resolve().is_relative_to(inputs_root):
                    continue
            except OSError:
                pass
            save(ws_dir / 'MID_FEEDBACK.json', sanitize_feedback(ledger, task_id=tid))
    return live_payload


def step_once(
    run_dir,
    settings,
    workspaces,
    *,
    api=None,
    quota=None,
    delivery_validator=None,
    deadline_epoch=None,
    api_factory=None,
    utc_today=None,
):
    """Synchronize staged MID requests and advance all active items once."""
    run_path = Path(run_dir)
    with _ledger_lock(run_path):
        ledger = sync_requests(run_path, workspaces, settings, quota=quota, api_factory=api_factory)
        items = ledger.get('items') or {}
        active_phases = {'dataset_push', 'dataset_wait', 'kernel_push', 'kernel_wait', 'submit_pending', 'score_wait'}
        pool = None
        if api is None:
            pool_path = kaggle_pool.resolve_pool_path(settings)
            if pool_path is not None:
                pool = kaggle_pool.KaggleAccountPool(pool_path, api_factory=api_factory, utc_today=utc_today)
        needs_api = any(item.get('phase') in active_phases for item in items.values())
        if needs_api and api is None and pool is None:
            from rsi_ml.baseline_sources import host_kaggle_api
            api = _retry_net(host_kaggle_api)
        # First advance already active in-flight items and dedup_wait items.
        advanced_keys = set()
        for item in items.values():
            if deadline_epoch and time.time() >= deadline_epoch:
                break
            if item.get('phase') in active_phases or item.get('phase') == 'dedup_wait':
                advanced_keys.add(item.get('key'))
                _advance_item(item, settings, run_path, ledger, api,
                              delivery_validator=delivery_validator, deadline_epoch=deadline_epoch,
                              pool=pool, utc_today=utc_today)
        # Enforce max_in_flight: on Type C (kernels-only) with a multi-account pool,
        # allow up to one concurrent submission per eligible pool account so a slow
        # 4-6h inference notebook on one account never starves candidates queued for
        # other accounts; single-account Type C runs keep default_in_flight=1.
        if ledger.get('is_kernels_only'):
            if pool is not None and api is None:
                pool_accounts = (ledger.get('quota') or {}).get('pool_accounts') or []
                eligible_pool = sum(
                    1 for a in pool_accounts
                    if isinstance(a, dict) and a.get('eligible') and int(a.get('available_for_mid', 0) or 0) > 0
                )
                if eligible_pool == 0:
                    eligible_pool = len(getattr(pool, 'accounts', ()) or ())
                default_in_flight = max(1, min(int(ledger.get('max_mid', 1) or 1), eligible_pool))
            else:
                default_in_flight = 1
        else:
            default_in_flight = max(1, int(ledger.get('max_mid', 1) or 1))
        max_in_flight = max(1, int((settings or {}).get('max_in_flight', default_in_flight) or 1))
        in_flight = sum(1 for v in items.values() if v.get('phase') in active_phases)
        for item in items.values():
            if deadline_epoch and time.time() >= deadline_epoch:
                break
            if item.get('phase') == 'queued':
                if item.get('key') in advanced_keys:
                    continue
                if in_flight >= max_in_flight:
                    continue
                _advance_item(item, settings, run_path, ledger, api,
                              delivery_validator=delivery_validator, deadline_epoch=deadline_epoch,
                              pool=pool, utc_today=utc_today)
                if item.get('phase') in active_phases:
                    in_flight += 1
        # Re-check dedup_wait after any active item finished in this step.
        for item in items.values():
            if item.get('phase') == 'dedup_wait':
                _advance_item(item, settings, run_path, ledger, api,
                              delivery_validator=delivery_validator, deadline_epoch=deadline_epoch,
                              pool=pool, utc_today=utc_today)
        ledger['updated_epoch'] = time.time()
        save(run_path / 'control' / 'MID_LEDGER.json', ledger)
        return write_feedback(run_path, ledger, workspaces=workspaces)
