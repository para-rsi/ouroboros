"""Host Kaggle MID item state machine, privacy verification, and submission helpers.

Used by `integrations.gen2_ops.kaggle_account` (owner kernel metadata & privacy verification)
and `experiment-board/board/harvest_worker.py` (`_advance_item` and `_retry_net`).
"""
import hashlib
import math
from pathlib import Path
import re
import time

from rsi_ml.io import save
from rsi_ml import kaggle_pool
from rsi_ml.mid_delivery import (
    _check_kernel_source_size,
    _run_local_check,
    _slugify,
    _stage_dataset_and_kernel,
    _unique_slug,
)
from rsi_ml.mid_quota import (
    _ACTIVE_PHASES,
    _bind_pool_account,
    _busy_type_c_accounts,
    _claim_key_for,
    _exc_http_status,
    _failover_item_account,
    _field,
    _find_competition,
    _is_http_429,
    _is_transient_net_error,
    _live_remaining_before_submit,
    _net_retry_delays,
    _owner_for_api,
    _retry_net,
    count_utc_today_submissions,
)

NON_QUOTA_PHASES = {'rejected_quota', 'deduped_existing', 'dedup_wait'}
TERMINAL_PHASES = {'scored', 'failed', 'rejected_quota', 'deduped_existing', 'stalled_timeout'}
class _PermanentMidError(RuntimeError): pass


def _quota_consumed_count(ledger):
    return sum(
        1 for item in (ledger.get('items') or {}).values()
        if item.get('phase') not in NON_QUOTA_PHASES
        and not (item.get('phase') in ('failed', 'stalled_timeout') and not item.get('quota_consumed'))
    )


def _mark_score_wait_timeout(item, settings, started_wait=None):
    started, max_wait = float(started_wait if started_wait is not None else (item.get('score_wait_started_epoch') or item.get('updated_epoch') or time.time())), float((settings or {}).get('max_score_wait_seconds', _DEFAULT_MAX_SCORE_WAIT_SECONDS) or 0)
    if max_wait > 0 and (time.time() - started) > max_wait: item.update(phase='stalled_timeout', error=f'score_wait exceeded {int(max_wait)}s without completion (submission_ref={item.get("submission_ref")})'); return True
    return False
def _fetch_owner_kernel_metadata(api, kernel_ref):
    owner, _, slug = str(kernel_ref or '').partition('/')
    if not owner or not slug: raise _PermanentMidError(f'Invalid kernel ref for metadata check: {kernel_ref!r}')
    if hasattr(api, 'build_kaggle_client'):
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
        with api.build_kaggle_client() as client:
            req = ApiGetKernelRequest(); req.user_name, req.kernel_slug = owner, slug; return getattr(client.kernels.kernels_api_client.get_kernel(req), 'metadata', None)
    if hasattr(api, 'kernels_list'):
        return next((r for r in (api.kernels_list(mine=True, search=slug, page_size=20) or []) if str(_field(r, 'ref', 'slug', default='') or '').strip().lower() == f'{owner}/{slug}'.lower()), None)
    raise _PermanentMidError('Kaggle API client lacks read-only kernel metadata query')
def _verify_owner_kernel_private(api, kernel_ref, expected_version):
    meta = _retry_net(lambda: _fetch_owner_kernel_metadata(api, kernel_ref))
    if meta is None: raise _PermanentMidError(f'Kernel privacy check blocked submit: metadata not found for {kernel_ref}')
    ret_ref = str(_field(meta, 'ref', 'slug', default='') or '').strip()
    if not ret_ref or ret_ref.lower() != str(kernel_ref).strip().lower(): raise _PermanentMidError(f'Kernel privacy check blocked submit: ref mismatch ({ret_ref!r} != {kernel_ref!r})')
    ret_ver = _field(meta, 'currentVersionNumber', 'current_version_number', 'versionNumber', 'version_number', default=None)
    if ret_ver is None or isinstance(ret_ver, bool) or int(ret_ver) <= 0 or int(ret_ver) != int(expected_version): raise _PermanentMidError(f'Kernel privacy check blocked submit: version mismatch ({ret_ver!r} != {expected_version})')
    raw_priv = (meta.get('isPrivate') if 'isPrivate' in meta else meta.get('is_private')) if isinstance(meta, dict) else (getattr(meta, '_is_private') if hasattr(meta, '_is_private') else _field(meta, 'isPrivate', 'is_private', default=None))
    if raw_priv is not True: raise _PermanentMidError(f'Kernel privacy check blocked submit: kernel {kernel_ref} isPrivate={raw_priv!r}')
def _adopt_existing_remote(item, comp, cur_api):
    if isinstance(msg := item.get('submit_message'), str) and msg and (ref := _reconcile_submission_ref(cur_api, comp, msg)):
        item.update(submission_ref=ref, quota_consumed=True, score_wait_started_epoch=time.time(), phase='score_wait', adopted_existing='submission'); item.pop('retry_adopt_pending', None); return 'score_wait'
    if item.get('is_kernels_only') and item.get('kernel_push_attempted') and not item.get('kernel_version') and item.get('run_item_id') and item.get('kernel'):
        try: meta = _fetch_owner_kernel_metadata(cur_api, item['kernel'])
        except Exception as meta_exc:
            if _exc_http_status(meta_exc) != 404: raise
            meta = None
        ver = int(_field(meta, 'currentVersionNumber', 'current_version_number', 'versionNumber', 'version_number', default=0) or 0) if (meta is not None and str(_field(meta, 'ref', 'slug', default='') or '').strip().lower() == str(item['kernel']).strip().lower()) else 0
        if ver > 0: item.update(kernel_version=ver, phase='kernel_wait', adopted_existing='kernel'); item.pop('retry_adopt_pending', None); return 'kernel_wait'
    item.pop('retry_adopt_pending', None); return None


_DEFAULT_MAX_SCORE_WAIT_SECONDS = 5400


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
    msg = (' '.join(filter(None, ('rsi-mid', _unique_slug(item['run_item_id'], 12).rsplit('-', 1)[-1] if item.get('run_item_id') else '', tag, prefix, item['task_id'], item['candidate']))))[:120]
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
    backoff_accs = {str(o.get('account_name')) for o in (ledger.get('items') or {}).values() if o.get('account_name') and time.time() < float(o.get('next_poll_epoch') or 0)}
    in_adopt = False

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
                skip_probe_accounts=backoff_accs,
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
        if phase in ('dataset_push', 'kernel_push', 'submit_pending') and item.get('retry_adopt_pending'):
            if time.time() < float(item.get('next_poll_epoch') or 0) or (deadline_epoch and time.time() >= deadline_epoch): return _stamp_phase(item)
            in_adopt = True; adopted = _adopt_existing_remote(item, comp, _resolve_item_api()); in_adopt = False
            if adopted:
                if adopted == 'score_wait' and pool is not None: pool.release_claim(comp, item.get('account_name'), claim_key, utc_today=utc_today)
                return _stamp_phase(item)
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
                excl = ({a['name'] for a in pool.accounts if a['name'] != item.get('account_name')} if (item.get('retry_adopt_pending') and item.get('account_name')) else tried_set) | busy_type_c
                chosen, probed = pool.claim_account(
                    comp,
                    claim_key,
                    retry_net=_retry_net,
                    find_competition=_find_competition,
                    field_getter=_field,
                    count_today=count_utc_today_submissions,
                    exclude_accounts=excl,
                    preferred_account=item.get('account_name'),
                    utc_today=utc_today,
                    type_c_exclusive=bool(item.get('is_kernels_only')),
                    skip_probe_accounts=backoff_accs,
                )
                if chosen is None:
                    has_busy_alt = any(
                        r.get('name') not in tried_set
                        and (r.get('reason') == 'rate_limit_backoff' or (r.get('eligible') and int(r.get('available_for_mid', 0) or 0) > 0 and (r.get('type_c_busy') or r.get('name') in busy_type_c)))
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
            if not orig or orig.get('phase') in ('failed', 'rejected_quota') or (orig.get('phase') == 'stalled_timeout' and not orig.get('submission_ref')):
                item.pop('deduped_from', None)
                if _quota_consumed_count(ledger) >= int(ledger.get('max_mid', 0) or 0): item.update(phase='rejected_quota', quota_consumed=False, error='Run-wide MID slot limit reached')
                else: item['phase'] = 'queued'
            elif orig.get('phase') == 'scored':
                if orig.get('public_score') is not None:
                    item['public_score'] = orig['public_score']
                if orig.get('submission_ref'): item['submission_ref'] = orig['submission_ref']
                item['quota_consumed'] = False
                item['phase'] = 'deduped_existing'
            elif orig.get('phase') == 'stalled_timeout':
                item.update(submission_ref=orig['submission_ref'], quota_consumed=False, phase='stalled_timeout', error=orig.get('error') or f"Deduped source stalled_timeout (submission_ref={orig['submission_ref']})")
        elif phase == 'dataset_push':
            cur_api = _resolve_item_api()
            owner = _owner_for_api(cur_api, settings, item=item)
            upload, kernel_dir, dataset_ref, kernel_ref = _stage_dataset_and_kernel(item, settings, run_dir, owner)
            item.update(dataset=dataset_ref, kernel=kernel_ref, kernel_dir=str(kernel_dir),
                        upload_dir=str(upload) if upload is not None else None)
            if upload is None or dataset_ref is None:
                item['phase'] = 'kernel_push'
                return _stamp_phase(item)
            if deadline_epoch and time.time() >= deadline_epoch: return _stamp_phase(item)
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
                        if deadline_epoch and time.time() >= deadline_epoch: return _stamp_phase(item)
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
            if time.time() < float(item.get('next_poll_epoch') or 0): return _stamp_phase(item)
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
            item.pop('next_poll_epoch', None)
            item.pop('dataset_wait_prop_retries', None)
            if 'ready' in st:
                item['phase'] = 'kernel_push'
            elif 'error' in st or 'fail' in st:
                raise _PermanentMidError(f'Dataset indexing failed: {st}')
        elif phase == 'kernel_push':
            cur_api = _resolve_item_api()
            if not item.get('kernel_dir') or not Path(str(item['kernel_dir'])).is_dir() or (not item.get('kernel_push_attempted') and not item.get('run_item_id')):
                owner = _owner_for_api(cur_api, settings, item=item)
                upload, kernel_dir, dataset_ref, kernel_ref = _stage_dataset_and_kernel(item, settings, run_dir, owner)
                item.update(dataset=dataset_ref, kernel=kernel_ref, kernel_dir=str(kernel_dir),
                            upload_dir=str(upload) if upload is not None else None)
            try: _check_kernel_source_size(item.get('kernel_dir'), settings)
            except RuntimeError as sz_err: raise _PermanentMidError(str(sz_err)) from sz_err
            item.update(kernel_push_attempted=True, retry_adopt_pending=True); save(Path(run_dir) / 'control' / 'MID_LEDGER.json', ledger)
            if deadline_epoch and time.time() >= deadline_epoch: return _stamp_phase(item)
            timeout = str((settings or {}).get('kernel_timeout_seconds', 3600))
            resp = cur_api.kernels_push(item['kernel_dir'], timeout=timeout)
            err = _field(resp, 'error')
            ver = int(_field(resp, 'version_number', 'versionNumber', default=0) or 0)
            if err or ver <= 0:
                raise RuntimeError(f'Kernel push failed: {err or "missing version_number"}')
            item['kernel_version'] = ver
            item['phase'] = 'kernel_wait'
        elif phase == 'kernel_wait':
            if time.time() < float(item.get('next_poll_epoch') or 0): return _stamp_phase(item)
            cur_api = _resolve_item_api()
            resp = _retry_net(lambda: cur_api.kernels_status(item['kernel']))
            item.pop('next_poll_epoch', None)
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
                raise _PermanentMidError(f'Kaggle kernel failed: {msg}')
        elif phase == 'submit_pending':
            if time.time() < float(item.get('next_poll_epoch') or 0): return _stamp_phase(item)
            max_attempts = (len(pool.accounts) + 1) if (pool is not None and not item.get('is_kernels_only')) else 1
            for _attempt in range(max_attempts):
                cur_api = _resolve_item_api()
                msg = _mid_submit_message(item, settings)
                if item.get('submit_attempted'):
                    if time.time() < float(item.get('next_poll_epoch') or 0): return _stamp_phase(item)
                    try:
                        reconciled = _reconcile_submission_ref(cur_api, comp, msg)
                    except Exception as recon_exc:
                        if _is_http_429(recon_exc) or _is_transient_net_error(recon_exc):
                            if _is_http_429(recon_exc): item['next_poll_epoch'] = time.time() + 30.0
                            item.update(last_transient_error=kaggle_pool.format_api_error(recon_exc, max_len=240), updated_epoch=time.time()); return item
                        raise
                    if reconciled:
                        item.pop('next_poll_epoch', None)
                        item['submission_ref'] = reconciled
                        item['quota_consumed'] = True
                        item['score_wait_started_epoch'] = time.time()
                        item['phase'] = 'score_wait'
                        if pool is not None:
                            pool.release_claim(comp, item.get('account_name'), claim_key, utc_today=utc_today)
                        return _stamp_phase(item)
                has_acc_reserve = item.get('account_reserve_final') is not None
                item_reserve = int(item['account_reserve_final']) if has_acc_reserve else reserve
                rem_ok = _live_remaining_before_submit(cur_api, comp, item_reserve, allow_zero_reserve=has_acc_reserve, utc_today=utc_today)
                if rem_ok is None: item['last_transient_error'] = 'Live quota check unavailable; deferring submit'; return _stamp_phase(item)
                if not rem_ok:
                    fo_res = (
                        _failover_item_account(
                            item, settings, run_dir, pool, comp,
                            exhausted=True, reason='live_quota_exhausted', utc_today=utc_today,
                            busy_accounts=busy_type_c, skip_probe_accounts=backoff_accs,
                        )
                        if pool is not None else False
                    )
                    if fo_res:
                        if fo_res == 'deferred' or item.get('is_kernels_only'):
                            return _stamp_phase(item)
                        continue
                    raise RuntimeError('Daily quota exhausted when reserving final submission slot')
                if item.get('is_kernels_only'):
                    try:
                        _verify_owner_kernel_private(cur_api, item['kernel'], int(item['kernel_version']))
                    except Exception as priv_exc:
                        if _is_http_429(priv_exc):
                            item.update(
                                next_poll_epoch=time.time() + 30.0,
                                last_transient_error=kaggle_pool.format_api_error(priv_exc, max_len=240),
                                updated_epoch=time.time(),
                            )
                            return item
                        raise
                item.pop('next_poll_epoch', None)
                item.update(submit_attempted=True, staged_fingerprint=item.get('bundle_fingerprint')); save(Path(run_dir) / 'control' / 'MID_LEDGER.json', ledger)
                if deadline_epoch and time.time() >= deadline_epoch: return _stamp_phase(item)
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
                            busy_accounts=busy_type_c, skip_probe_accounts=backoff_accs,
                        )
                        if fo_res:
                            if fo_res == 'deferred' or item.get('is_kernels_only'):
                                return _stamp_phase(item)
                            continue
                    raise
        elif phase == 'score_wait':
            started_wait = float(item.get('score_wait_started_epoch') or item.get('phase_updated_epoch') or item.get('updated_epoch') or time.time())
            item['score_wait_started_epoch'] = started_wait
            if _mark_score_wait_timeout(item, settings, started_wait):
                if pool is not None and item.get('account_name') and not item.get('deduped_from'): pool.release_claim(comp, item.get('account_name'), claim_key, utc_today=utc_today, release_type_c=True)
                return _stamp_phase(item)
            if time.time() < float(item.get('next_poll_epoch') or 0): return _stamp_phase(item)
            cur_api = _resolve_item_api()
            if deadline_epoch and time.time() >= deadline_epoch: return _stamp_phase(item)
            subs_resp = _retry_net(lambda: cur_api.competition_submissions(comp, page_size=50))
            item.pop('next_poll_epoch', None)
            subs = getattr(subs_resp, 'submissions', subs_resp) or []
            target = next((s for s in subs if str(_field(s, 'ref', default='')) == str(item['submission_ref'])), None)
            if target is not None:
                st = str(_field(target, 'status', default=''))
                err_desc = str(_field(target, 'error_description', 'errorDescription', default='') or '').strip()
                raw_score = _field(target, 'public_score', 'publicScore', default=None)
                if 'COMPLETE' in st.upper():
                    try:
                        val = float(raw_score)
                        if not math.isfinite(val):
                            raise ValueError('non-finite public_score')
                    except (TypeError, ValueError):
                        item.update(phase='failed', failed_phase='score_wait', retryable_push_error=False, submission_status=st, error=f"Kaggle submission completed without score: {err_desc or f'status={st} public_score={raw_score!r}'}"[:400])
                        if err_desc: item['error_description'] = err_desc
                    else:
                        item['public_score'] = val
                        item['submission_status'] = st
                        item['phase'] = 'scored'
                elif 'ERROR' in st.upper() or err_desc:
                    item.update(phase='failed', failed_phase='score_wait', retryable_push_error=False, submission_status=st, error=f'Kaggle scoring error: {err_desc or st}'[:400])
                    if err_desc: item['error_description'] = err_desc
            if item.get('phase') == 'score_wait':
                _mark_score_wait_timeout(item, settings, started_wait)
    except Exception as error:
        retryable_push = (
            phase == 'dataset_push'
            or (phase == 'kernel_push' and not item.get('kernel_version'))
        )
        st_code = _exc_http_status(error)
        is_429 = _is_http_429(error)
        if isinstance(error, _PermanentMidError) or (phase == 'score_wait' and st_code in (401, 403, 404)):
            item.update(phase='failed', failed_phase=phase, retryable_push_error=False, error=kaggle_pool.format_api_error(error, max_len=400))
        elif is_429 and (phase in ('score_wait', 'dataset_wait', 'kernel_wait') or bool(item.get('submission_ref'))):
            if phase != 'score_wait' or not _mark_score_wait_timeout(item, settings):
                item.update(next_poll_epoch=time.time() + 30.0, last_transient_error=kaggle_pool.format_api_error(error, max_len=240))
        elif (
            phase in ('dataset_wait', 'kernel_wait', 'score_wait')
            or retryable_push
            or (phase == 'submit_pending' and not item.get('submit_attempted'))
            or in_adopt
        ) and (_is_transient_net_error(error) or (in_adopt and is_429)):
            if phase == 'submit_pending' or retryable_push or in_adopt:
                item['retry_adopt_pending'] = True
                retry_key = 'submit_net_retries' if phase == 'submit_pending' else 'push_net_retries'
                max_key = 'max_submit_net_retries' if phase == 'submit_pending' else 'max_push_net_retries'
                retries = int(item.get(retry_key, 0) or 0) + 1
                item[retry_key] = retries
                max_retries = max(1, int((settings or {}).get(max_key, 3) or 3))
                if retries > max_retries:
                    item.update(phase='failed', failed_phase=phase, retryable_push_error=True, error=kaggle_pool.format_api_error(error, max_len=400))
                else:
                    item['last_transient_error'] = kaggle_pool.format_api_error(error, max_len=240)
                    if in_adopt and is_429: item['next_poll_epoch'] = time.time() + 30.0
            else:
                item['last_transient_error'] = str(error)[:240]
        elif (
            pool is not None
            and phase in ('dataset_push', 'kernel_push') and not in_adopt
            and (kaggle_pool.is_quota_error(error) or kaggle_pool.is_eligibility_error(error))
            and _failover_item_account(
                item, settings, run_dir, pool, comp,
                exhausted=kaggle_pool.is_quota_error(error),
                ineligible=kaggle_pool.is_eligibility_error(error),
                reason=kaggle_pool.format_api_error(error, max_len=240),
                utc_today=utc_today,
                busy_accounts=busy_type_c, skip_probe_accounts=backoff_accs,
            )
        ):
            pass
        else:
            is_retryable_err = bool((retryable_push or (phase == 'submit_pending' and not item.get('submission_ref'))) and _is_transient_net_error(error))
            item.update(phase='failed', failed_phase=phase, retryable_push_error=is_retryable_err, error=kaggle_pool.format_api_error(error, max_len=400))
    if pool is not None and item.get('phase') in TERMINAL_PHASES and item.get('account_name') and not item.get('deduped_from'):
        pool.release_claim(comp, item.get('account_name'), claim_key, utc_today=utc_today, release_type_c=True)
    return _stamp_phase(item)
