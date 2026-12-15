"""Resolve MID capacity and bind or rotate Kaggle pool accounts."""

from datetime import date, datetime, timezone
import os
from pathlib import Path
import ssl
import time

from rsi_ml import kaggle_pool
from rsi_ml.io import load
from rsi_ml.mid_delivery import _find_kernel_dir, _has_custom_payload

_TRANSIENT_NET_TOKENS = (
    'connectionreseterror',
    'connection reset',
    'connection aborted',
    'brokenpipeerror', 'broken pipe', 'connectionerror',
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


_ACTIVE_PHASES = frozenset({'dataset_push', 'dataset_wait', 'kernel_push', 'kernel_wait', 'submit_pending', 'score_wait'})


def _exc_http_status(exc):
    q, seen = [exc], set()
    while q:
        cur = q.pop(0)
        if cur is None or id(cur) in seen: continue
        seen.add(id(cur)); resp = getattr(cur, 'response', None)
        for c in (getattr(cur, 'status', None), getattr(cur, 'status_code', None), getattr(cur, 'code', None), getattr(resp, 'status', None), getattr(resp, 'status_code', None)):
            if isinstance(c, int) and not isinstance(c, bool): return c
        q.extend(nxt for a in ('__cause__', '__context__', 'reason') if isinstance((nxt := getattr(cur, a, None)), BaseException))
    return None
def _is_transient_net_error(exc):
    if (st := _exc_http_status(exc)) is not None: return st in (408, 502, 503, 504)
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


_HTTP_429_TOKENS = (
    'too many requests',
    'resource_exhausted',
    'http 429',
    '429 client error',
    '429 too many',
    '"code":429',
    '"code": 429',
)


def _is_http_429(exc):
    """Detect HTTP 429 / Too Many Requests even when status_code attribute is absent."""
    st = _exc_http_status(exc)
    if st is not None and 400 <= st <= 599:
        return st == 429
    queue = [exc]
    seen = set()
    while queue:
        cur = queue.pop(0)
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        text = f'{type(cur).__name__}: {cur}'.lower()
        body = kaggle_pool._extract_http_body(cur, max_len=400).lower()
        combined = f'{text} | {body}' if body else text
        if any(tok in combined for tok in _HTTP_429_TOKENS):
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


def count_utc_today_submissions(submissions, utc_today=None, *, claim_dates=None):
    today = utc_today or datetime.now(timezone.utc).date()
    count = 0
    for row in submissions or ():
        raw_date = row.get('date') if isinstance(row, dict) else getattr(row, 'date', None)
        submitted = _utc_date_from_value(raw_date)
        if claim_dates:
            message = _field(row, 'description', 'message')
            if message in claim_dates:
                claim_dates[message] = submitted.isoformat() if submitted else ''
        if submitted == today:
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
        # Prove inclusion against this quota snapshot, not a prior receipt lookup.
        claim_dates = dict.fromkeys(cfg.get('claim_messages') or ())
        today = utc_today or datetime.now(timezone.utc).date()
        used_today = count_utc_today_submissions(subs, utc_today=today, claim_dates=claim_dates)
        if not submissions_disabled and '' in claim_dates.values():
            return {'status': 'quota_unavailable', 'competition': competition, 'source': 'live_kaggle_api',
                    'checked_epoch': time.time()}
        budget = compute_mid_budget(
            daily_limit=daily_limit,
            used_today=used_today,
            reserve_final=reserve,
            is_kernels_only=is_kernels_only,
            submissions_disabled=submissions_disabled,
            mid_cap=mid_cap,
        )
        if claim_dates:
            budget['counted_messages'] = [msg for msg, day in claim_dates.items() if day == today.isoformat()]
            budget['claim_days'] = {msg: day for msg, day in claim_dates.items() if day}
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
        # Fail-closed: treat unknown quota check failure as transient rather than burning reserve_final.
        return None


def _bind_pool_account(item, chosen):
    item['account_name'] = chosen['name']
    if chosen.get('owner'):
        item['kaggle_owner'] = chosen['owner']
    item['account_reserve_final'] = int(chosen.get('reserve_final', 0) or 0)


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


def _failover_item_account(item, settings, run_dir, pool, comp, *, exhausted=False, ineligible=False, reason='', utc_today=None, busy_accounts=(), skip_probe_accounts=None):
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
        skip_probe_accounts=skip_probe_accounts,
    )
    if chosen is None:
        tried_set = set(item.get('tried_accounts') or ())
        busy_set = set(busy_accounts or ())
        has_busy_alt = any(
            r.get('name') not in tried_set
            and (r.get('reason') == 'rate_limit_backoff' or (r.get('eligible') and int(r.get('effective_available', 0) or 0) > 0 and (r.get('type_c_busy') or r.get('name') in busy_set)))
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
