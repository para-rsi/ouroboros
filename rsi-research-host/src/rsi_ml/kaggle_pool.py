"""Host-side Kaggle test account pool: idle-first selection, lease tracking, and failover.

Credentials stay strictly in host-only 0600 files referenced by RSI_KAGGLE_ACCOUNT_POOL
(or settings['account_pool_file']) and are never written to ledgers, receipts, or feedback.
"""
from contextlib import contextmanager
from datetime import date, datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import time

from rsi_ml.io import load, save

POOL_ENV_VAR = 'RSI_KAGGLE_ACCOUNT_POOL'
DEFAULT_CLAIM_TTL_SECONDS = 7200

_QUOTA_ERROR_TOKENS = (
    'daily submission limit',
    'maximum daily submissions',
    'max daily submissions',
    'submission limit',
    'too many submissions',
    'exceeded your daily',
    'quota exhausted',
    'reserving final submission slot',
    '429',
)
_ELIGIBILITY_ERROR_TOKENS = (
    'rulesacceptancerequired',
    'must accept',
    'accept this competition',
    'accept the rules',
    'competition rules',
    'phone verification',
    'verify your phone',
    'identity verification',
    'identity_verification',
    'must join',
    'not joined',
    'join the competition',
    'new entrant',
    'not entered',
    '403',
    'forbidden',
    'unauthorized',
    '401',
)


def utc_day_str(utc_today=None):
    if isinstance(utc_today, date) and not isinstance(utc_today, datetime):
        return utc_today.isoformat()
    if isinstance(utc_today, datetime):
        dt = utc_today if utc_today.tzinfo else utc_today.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).date().isoformat()
    if isinstance(utc_today, str) and utc_today.strip():
        return utc_today.strip()[:10]
    return datetime.now(timezone.utc).date().isoformat()


def resolve_pool_path(settings=None):
    raw = (settings or {}).get('account_pool_file') or os.environ.get(POOL_ENV_VAR, '')
    raw = str(raw or '').strip()
    if not raw:
        return None
    p = Path(raw).expanduser()
    return p if p.is_file() else None


def is_pool_configured(settings=None):
    return resolve_pool_path(settings) is not None


def _extract_http_body(exc, max_len=240):
    """Extract a short, safe HTTP error body snippet from requests/kagglesdk exceptions."""
    resp = getattr(exc, 'response', None)
    raw = None
    if resp is not None:
        raw = getattr(resp, 'text', None)
        if not raw:
            content = getattr(resp, 'content', None)
            if isinstance(content, (bytes, bytearray)):
                raw = content.decode('utf-8', errors='replace')
    if not raw:
        raw = getattr(exc, 'body', None)
    if not raw:
        return ''
    cleaned = ' '.join(str(raw).split())
    return cleaned[:max_len]


def format_api_error(exc, max_len=400):
    """Render exception message plus any HTTP error body (e.g., Kaggle 400 CreateSubmission reason)."""
    base = str(exc) or type(exc).__name__
    body = _extract_http_body(exc, max_len=240)
    if body and body.lower() not in base.lower():
        return f'{base} | body={body}'[:max_len]
    return base[:max_len]


def _error_text(exc):
    parts = []
    cur = exc
    seen = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        parts.append(f'{type(cur).__name__}: {cur}')
        body = _extract_http_body(cur, max_len=400)
        if body:
            parts.append(body)
        cur = getattr(cur, '__cause__', None) or getattr(cur, '__context__', None)
    return ' | '.join(parts).lower()


def is_quota_error(exc):
    text = _error_text(exc)
    return any(tok in text for tok in _QUOTA_ERROR_TOKENS)


def is_eligibility_error(exc):
    text = _error_text(exc)
    return any(tok in text for tok in _ELIGIBILITY_ERROR_TOKENS)


def load_pool_config(pool_path):
    path = Path(pool_path)
    data = load(path)
    if not isinstance(data, dict) or not isinstance(data.get('accounts'), list):
        raise ValueError(f'Invalid Kaggle account pool JSON: {path}')
    default_reserve = max(0, int(data.get('default_reserve_final', 0) or 0))
    claim_ttl = max(60, int(data.get('claim_ttl_seconds', DEFAULT_CLAIM_TTL_SECONDS) or DEFAULT_CLAIM_TTL_SECONDS))
    accounts = []
    seen = set()
    for idx, raw in enumerate(data['accounts']):
        if not isinstance(raw, dict):
            continue
        if raw.get('enabled', True) is False:
            continue
        name = str(raw.get('name') or '').strip()
        if not name or name in seen:
            continue
        seen.add(name)
        token_file = raw.get('token_file')
        if token_file:
            tf = Path(str(token_file)).expanduser()
            if not tf.is_absolute():
                tf = (path.parent / tf).resolve()
            token_file = str(tf)
        accounts.append({
            'name': name,
            'owner': str(raw.get('owner') or '').strip(),
            'token_file': token_file,
            'token_env': str(raw.get('token_env') or '').strip() or None,
            'priority': int(raw.get('priority', idx + 1) if raw.get('priority') is not None else idx + 1),
            'reserve_final': max(0, int(raw['reserve_final'])) if raw.get('reserve_final') is not None else default_reserve,
            'competitions': [str(c).strip() for c in (raw.get('competitions') or []) if str(c).strip()],
            'exclude_competitions': [str(c).strip() for c in (raw.get('exclude_competitions') or []) if str(c).strip()],
        })
    return {
        'path': path,
        'default_reserve_final': default_reserve,
        'claim_ttl_seconds': claim_ttl,
        'accounts': accounts,
    }


def _read_account_token(account):
    tf = account.get('token_file')
    if tf:
        p = Path(tf)
        if not p.is_file():
            raise FileNotFoundError(f"Missing token_file for pool account '{account['name']}': {p}")
        token = p.read_text(encoding='utf-8').strip()
        if not token:
            raise ValueError(f"Empty token_file for pool account '{account['name']}': {p}")
        return token
    env_name = account.get('token_env')
    if env_name:
        token = str(os.environ.get(env_name) or '').strip()
        if not token:
            raise ValueError(f"Empty env var {env_name} for pool account '{account['name']}'")
        return token
    raise ValueError(f"Pool account '{account['name']}' lacks token_file or token_env")


def build_api_for_account(account):
    """Instantiate an isolated KaggleApi authenticated for a single pool account."""
    from rsi_ml.baseline_sources import host_kaggle_api

    token = _read_account_token(account)
    prev_token = os.environ.get('KAGGLE_API_TOKEN')
    os.environ['KAGGLE_API_TOKEN'] = token
    try:
        api = host_kaggle_api()
    finally:
        if prev_token is None:
            os.environ.pop('KAGGLE_API_TOKEN', None)
        else:
            os.environ['KAGGLE_API_TOKEN'] = prev_token
    if not account.get('owner'):
        detected = getattr(api, 'get_config_value', lambda *_: None)(getattr(api, 'CONFIG_NAME_USER', 'username'))
        if detected:
            account['owner'] = str(detected)
    return api


class KaggleAccountPool:
    """Manages idle-first selection, cross-run leases, and failover across pool accounts."""

    def __init__(self, pool_path, *, api_factory=None, utc_today=None):
        cfg = load_pool_config(pool_path)
        self.pool_path = cfg['path']
        self.state_path = self.pool_path.with_name('pool_state.json')
        self.lock_path = self.pool_path.with_name('pool.lock')
        self.default_reserve_final = cfg['default_reserve_final']
        self.claim_ttl_seconds = cfg['claim_ttl_seconds']
        self.accounts = cfg['accounts']
        self._by_name = {a['name']: a for a in self.accounts}
        self._api_factory = api_factory or build_api_for_account
        self._apis = {}
        self._utc_today = utc_today

    def account_names(self):
        return [a['name'] for a in self.accounts]

    def get_account(self, name):
        return self._by_name.get(name)

    def get_api(self, name):
        if name in self._apis:
            return self._apis[name]
        acc = self._by_name.get(name)
        if acc is None:
            raise KeyError(f'Unknown Kaggle pool account: {name}')
        api = self._api_factory(acc)
        self._apis[name] = api
        return api

    @contextmanager
    def _state_lock(self):
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open('a+') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def _load_state_unlocked(self, today_str):
        if self.state_path.is_file():
            try:
                raw = load(self.state_path)
            except (OSError, ValueError):
                raw = {}
        else:
            raw = {}
        days = raw.get('days') if isinstance(raw, dict) and isinstance(raw.get('days'), dict) else {}
        # Keep only current UTC day so daily exhausted/ineligible flags reset automatically.
        cur_day = days.get(today_str) if isinstance(days.get(today_str), dict) else {}
        now = time.time()
        for comp_map in cur_day.values():
            if not isinstance(comp_map, dict):
                continue
            for entry in comp_map.values():
                if not isinstance(entry, dict):
                    continue
                claims = entry.get('claims')
                if isinstance(claims, dict):
                    entry['claims'] = {
                        k: ts for k, ts in claims.items()
                        if isinstance(ts, (int, float)) and (now - float(ts)) < self.claim_ttl_seconds
                    }
        # Persist Type C in-flight occupancy at top level so cross-midnight (00:00 UTC = 08:00 CST)
        # slow notebooks are never dropped on UTC day rollover; prune solely by 8h TTL.
        tc_ttl = max(float(self.claim_ttl_seconds), 28800.0)
        raw_tc = raw.get('type_c_inflight') if isinstance(raw, dict) and isinstance(raw.get('type_c_inflight'), dict) else {}
        clean_tc = {}
        for comp_name, acc_map in raw_tc.items():
            if not isinstance(acc_map, dict):
                continue
            comp_out = {}
            for acc_name, c_map in acc_map.items():
                if not isinstance(c_map, dict):
                    continue
                kept = {
                    k: ts for k, ts in c_map.items()
                    if isinstance(ts, (int, float)) and (now - float(ts)) < tc_ttl
                }
                if kept:
                    comp_out[acc_name] = kept
            if comp_out:
                clean_tc[comp_name] = comp_out
        return {'schema_version': 1, 'days': {today_str: cur_day}, 'type_c_inflight': clean_tc, 'updated_epoch': now}

    def _save_state_unlocked(self, state):
        state['updated_epoch'] = time.time()
        save(self.state_path, state)

    @staticmethod
    def _entry(state, today_str, competition, account_name):
        return (
            state.setdefault('days', {})
            .setdefault(today_str, {})
            .setdefault(competition, {})
            .setdefault(account_name, {'exhausted': False, 'ineligible': False, 'claims': {}})
        )

    @staticmethod
    def _tc_map(state, competition, account_name):
        return (
            state.setdefault('type_c_inflight', {})
            .setdefault(competition, {})
            .setdefault(account_name, {})
        )

    def _account_allowed_for_competition(self, acc, competition):
        if acc['competitions'] and competition not in acc['competitions']:
            return False, 'competition_not_in_allowlist'
        if competition in acc['exclude_competitions']:
            return False, 'competition_excluded'
        return True, None

    def probe_all(self, competition, *, retry_net, find_competition, field_getter, count_today, utc_today=None, skip_accounts=None):
        """Probe every enabled pool account for competition quota & idle status."""
        day = utc_day_str(utc_today or self._utc_today)
        with self._state_lock():
            state = self._load_state_unlocked(day)
            day_comp = dict(state.get('days', {}).get(day, {}).get(competition) or {})

        results = []
        state_updates = {}
        for acc in self.accounts:
            name = acc['name']
            reserve = int(acc['reserve_final'])
            if skip_accounts and name in skip_accounts:
                results.append({'name': name, 'owner': acc.get('owner') or '', 'priority': acc['priority'], 'eligible': False, 'reason': 'rate_limit_backoff', 'reserve_final': reserve, 'daily_limit': 0, 'used_today': 0, 'remaining_today': 0, 'available_for_mid': 0, 'effective_available': 0, 'in_flight_claims': 0})
                continue
            allowed, deny_reason = self._account_allowed_for_competition(acc, competition)
            if not allowed:
                results.append({
                    'name': name, 'owner': acc.get('owner') or '', 'priority': acc['priority'],
                    'eligible': False, 'reason': deny_reason, 'reserve_final': reserve,
                    'daily_limit': 0, 'used_today': 0, 'remaining_today': 0,
                    'available_for_mid': 0, 'effective_available': 0, 'in_flight_claims': 0,
                })
                continue

            st_entry = day_comp.get(name) if isinstance(day_comp.get(name), dict) else {}
            if st_entry.get('ineligible'):
                results.append({
                    'name': name, 'owner': acc.get('owner') or '', 'priority': acc['priority'],
                    'eligible': False, 'reason': st_entry.get('ineligible_reason') or 'ineligible_cached',
                    'reserve_final': reserve, 'daily_limit': 0, 'used_today': 0,
                    'remaining_today': 0, 'available_for_mid': 0, 'effective_available': 0,
                    'in_flight_claims': 0,
                })
                continue

            claims = st_entry.get('claims') if isinstance(st_entry.get('claims'), dict) else {}
            in_flight_count = len(claims)

            try:
                api = retry_net(lambda a=name: self.get_api(a))
                owner = acc.get('owner') or getattr(api, 'get_config_value', lambda *_: None)(
                    getattr(api, 'CONFIG_NAME_USER', 'username')
                ) or ''
                if owner and not acc.get('owner'):
                    acc['owner'] = str(owner)
                comp = retry_net(lambda a=api: find_competition(a, competition))
                daily_limit = int(field_getter(comp, 'max_daily_submissions', 'maxDailySubmissions', default=0) or 0)
                is_kernels_only = bool(field_getter(comp, 'is_kernels_submissions_only', 'isKernelsSubmissionsOnly', default=False))
                submissions_disabled = bool(field_getter(comp, 'submissions_disabled', 'submissionsDisabled', default=False))
                subs_resp = retry_net(lambda a=api: a.competition_submissions(competition, page_size=50))
                subs = getattr(subs_resp, 'submissions', subs_resp) or []
                used_today = count_today(subs, utc_today=utc_today or self._utc_today)
                remaining_today = max(0, daily_limit - used_today)
                available_for_mid = 0 if submissions_disabled else max(0, remaining_today - reserve)
                if st_entry.get('exhausted'):
                    effective_available = 0
                    reason = 'exhausted_today'
                else:
                    effective_available = max(0, available_for_mid - in_flight_count)
                    reason = (
                        'submissions_disabled' if submissions_disabled
                        else ('available' if effective_available > 0 else 'quota_exhausted_or_claimed')
                    )
                results.append({
                    'name': name,
                    'owner': str(owner),
                    'priority': acc['priority'],
                    'eligible': not submissions_disabled,
                    'reason': reason,
                    'reserve_final': reserve,
                    'daily_limit': daily_limit,
                    'used_today': used_today,
                    'remaining_today': remaining_today,
                    'available_for_mid': available_for_mid,
                    'effective_available': effective_available,
                    'in_flight_claims': in_flight_count,
                    'is_kernels_only': is_kernels_only,
                    'submissions_disabled': submissions_disabled,
                })
            except Exception as exc:
                if is_eligibility_error(exc):
                    state_updates[name] = ('ineligible', str(exc)[:160])
                    reason = 'ineligible_or_not_entered'
                else:
                    reason = f'probe_error:{type(exc).__name__}'
                results.append({
                    'name': name,
                    'owner': acc.get('owner') or '',
                    'priority': acc['priority'],
                    'eligible': False,
                    'reason': reason,
                    'error': str(exc)[:160],
                    'reserve_final': reserve,
                    'daily_limit': 0,
                    'used_today': 0,
                    'remaining_today': 0,
                    'available_for_mid': 0,
                    'effective_available': 0,
                    'in_flight_claims': in_flight_count,
                })

        if state_updates:
            with self._state_lock():
                state = self._load_state_unlocked(day)
                for name, (kind, detail) in state_updates.items():
                    entry = self._entry(state, day, competition, name)
                    if kind == 'ineligible':
                        entry['ineligible'] = True
                        entry['ineligible_reason'] = detail
                self._save_state_unlocked(state)

        return results

    @staticmethod
    def rank_candidates(probe_results, *, exclude_accounts=None):
        excluded = set(exclude_accounts or ())
        avail = [
            r for r in probe_results
            if r.get('eligible') and int(r.get('effective_available', 0) or 0) > 0 and r['name'] not in excluded
        ]
        avail.sort(key=lambda r: (
            0 if (int(r.get('used_today', 0) or 0) == 0 and int(r.get('in_flight_claims', 0) or 0) == 0) else 1,
            int(r.get('used_today', 0) or 0) + int(r.get('in_flight_claims', 0) or 0),
            -int(r.get('effective_available', 0) or 0),
            int(r.get('priority', 100) or 100),
            str(r.get('name', '')),
        ))
        return avail

    def claim_account(
        self,
        competition,
        claim_key,
        *,
        retry_net,
        find_competition,
        field_getter,
        count_today,
        exclude_accounts=None,
        preferred_account=None,
        utc_today=None,
        type_c_exclusive=False,
        skip_probe_accounts=None,
    ):
        """Atomically select and claim the best idle eligible account with remaining quota."""
        day = utc_day_str(utc_today or self._utc_today)
        probed = self.probe_all(
            competition,
            retry_net=retry_net,
            find_competition=find_competition,
            field_getter=field_getter,
            count_today=count_today,
            utc_today=utc_today,
            skip_accounts=skip_probe_accounts,
        )
        excluded = set(exclude_accounts or ())
        with self._state_lock():
            state = self._load_state_unlocked(day)
            # Recompute effective availability under the lock so parallel local runs never collide.
            adjusted = []
            tc_busy_names = set()
            for r in probed:
                entry = self._entry(state, day, competition, r['name'])
                claims = dict(entry.get('claims') or {})
                other_claims = sum(1 for k in claims if k != claim_key)
                tc_map = dict((state.get('type_c_inflight') or {}).get(competition, {}).get(r['name']) or {})
                other_tc = any(k != claim_key for k in tc_map)
                if other_tc:
                    tc_busy_names.add(r['name'])
                if entry.get('exhausted') or entry.get('ineligible') or not r.get('eligible'):
                    eff = 0
                else:
                    eff = max(0, int(r.get('available_for_mid', 0) or 0) - other_claims)
                adjusted.append({
                    **r,
                    'in_flight_claims': other_claims,
                    'effective_available': eff,
                    'type_c_busy': other_tc,
                })

            effective_excluded = excluded | (tc_busy_names if type_c_exclusive else set())
            ranked = self.rank_candidates(adjusted, exclude_accounts=effective_excluded)
            chosen = None
            if preferred_account:
                for cand in ranked:
                    if cand['name'] == preferred_account:
                        chosen = cand
                        break
            if chosen is None and ranked:
                chosen = ranked[0]
            if chosen is None:
                return None, adjusted

            entry = self._entry(state, day, competition, chosen['name'])
            now = time.time()
            entry.setdefault('claims', {})[claim_key] = now
            if type_c_exclusive:
                self._tc_map(state, competition, chosen['name'])[claim_key] = now
            self._save_state_unlocked(state)
            return chosen, adjusted

    def release_claim(self, competition, account_name, claim_key, *, utc_today=None, release_type_c=False):
        if not account_name or not claim_key:
            return
        day = utc_day_str(utc_today or self._utc_today)
        with self._state_lock():
            state = self._load_state_unlocked(day)
            entry = self._entry(state, day, competition, account_name)
            changed = False
            if claim_key in (entry.get('claims') or {}):
                entry['claims'].pop(claim_key, None)
                changed = True
            if release_type_c:
                tc_map = (state.get('type_c_inflight') or {}).get(competition, {}).get(account_name)
                if isinstance(tc_map, dict) and claim_key in tc_map:
                    tc_map.pop(claim_key, None)
                    changed = True
            if changed:
                self._save_state_unlocked(state)

    def mark_account_status(self, competition, account_name, *, exhausted=False, ineligible=False, reason='', claim_key=None, utc_today=None):
        if not account_name:
            return
        day = utc_day_str(utc_today or self._utc_today)
        with self._state_lock():
            state = self._load_state_unlocked(day)
            entry = self._entry(state, day, competition, account_name)
            if exhausted:
                entry['exhausted'] = True
                if reason:
                    entry['exhausted_reason'] = str(reason)[:160]
            if ineligible:
                entry['ineligible'] = True
                if reason:
                    entry['ineligible_reason'] = str(reason)[:160]
            if claim_key and claim_key in (entry.get('claims') or {}):
                entry['claims'].pop(claim_key, None)
            if claim_key:
                tc_map = (state.get('type_c_inflight') or {}).get(competition, {}).get(account_name)
                if isinstance(tc_map, dict) and claim_key in tc_map:
                    tc_map.pop(claim_key, None)
            self._save_state_unlocked(state)
