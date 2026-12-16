"""Freeze Kaggle deliveries and reconcile a durable GPU16 submission outbox."""
from contextlib import suppress
from datetime import datetime, timezone
from hashlib import sha256
import json, shutil, tempfile, time
from math import isfinite
from pathlib import Path
from types import SimpleNamespace
from ouroboros_harness.contracts import artifact_hash, digest, local_path, stored_path, verify_delivery
from integrations.ouroboros_core.boundary import private_directory
from ._host import identifier, locked, read_object, write_object
from .kaggle_task import DIRECTIONS, utc_epoch
STAGES, TERMINAL = {'queued': 3600, 'dataset_wait': 7200, 'kernel_wait': 39600, 'submit': 3600, 'score_wait': 21600}, {'scored', 'failed'}
MAX_PUSH_KERNEL_ATTEMPTS = MAX_CREATE_DATASET_ATTEMPTS = 3
PUSH_KERNEL_RETRY_BASE_SEC = CREATE_DATASET_RETRY_BASE_SEC = 30.0
_RANK = {'scored': 0, 'score_wait': 1, 'submit': 2, 'reconcile_pending': 3, 'stalled_timeout': 4, 'kernel_wait': 5, 'dataset_wait': 6, 'queued': 7}
_SFIELDS = ('id', 'candidate_id', 'account', 'action', 'artifact_sha', 'phase', 'phase_started_at', 'ref', 'public_score', 'scored_at', 'blocked_reason', 'failure', 'failure_detail', 'last_poll_error', 'kernel_version', 'kernel_id', 'dataset_id', 'dataset_confirmed', 'create_dataset_attempts', 'push_kernel_attempts', 'submit_attempted', 'reused_ref', 'reused_from_id', 'failed_pre_create', 'reconcile_pending', 'upload_binding_released')
_SEEDS = ('submit_attempted', 'reconcile_pending', 'ref', 'dataset_ref', 'dataset_dir', 'dataset_id', 'dataset_confirmed', 'create_dataset_attempts', 'create_dataset_attempted', 'create_dataset_write_unknown', 'kernel_ref', 'kernel_dir', 'kernel_dir_sha', 'kernel_version', 'kernel_id', 'push_kernel_attempts', 'push_kernel_attempted', 'sources', 'public_score', 'scored_at', 'submission_status')
class PlatformRejected(ValueError):
    def __init__(self, code, *, public_detail=None):
        super().__init__(str(code))
        self.code, self.public_detail = str(code), str(public_detail) if public_detail else None
class PlatformUnavailable(RuntimeError):
    def __init__(self, *args, precheck_only=False):
        super().__init__(*args)
        self.precheck_only = bool(precheck_only)
_StageTimedOut = type('_StageTimedOut', (Exception,), {})
_attempt_count = lambda r, ck, mk: r[ck] if (type(r.get(ck)) is int and r[ck] >= 0) else (1 if r.get(mk) else 0)
is_unattempted_mid = lambda r: isinstance(r, dict) and r.get('action') == 'mid' and r.get('phase') in ('queued', 'dataset_wait', 'kernel_wait', 'submit') and not r.get('submit_attempted') and not r.get('reconcile_pending') and not r.get('ref')
dataset_upload_not_started = lambda r: False if r.get('dataset_confirmed') else ((not r['create_dataset_write_unknown']) if type(r.get('create_dataset_write_unknown')) is bool else ((att := _attempt_count(r, 'create_dataset_attempts', 'create_dataset_attempted')) == 0 or (att == 1 and 'kaggle_create_dataset_precheck_unavailable' in str(r.get('last_create_dataset_error') or ''))))
def normalize_quota(raw, comp, acct, reserve_final):
    acct = acct.lower()
    v = {'competition': comp, 'account_name': acct, 'selected_account': acct, 'reserve_final': reserve_final, 'source': raw.get('source'), 'submissions_disabled': raw.get('submissions_disabled') is True, 'status': 'quota_unavailable', 'remaining_today': None}
    rows = [r for r in raw.get('pool_accounts', []) if str(r.get('name', '')).lower() == acct] if (raw.get('competition') == comp and raw.get('pool_mode') is True and raw.get('source') == 'live_kaggle_account_pool') else []
    sel = rows[0] if len(rows) == 1 else (raw if (raw.get('competition') == comp and raw.get('source') == 'live_kaggle_api' and str(raw.get('account_name') or raw.get('selected_account') or acct).lower() == acct) else None)
    if sel is None:
        return v
    v['submissions_disabled'] |= sel.get('submissions_disabled') is True
    if v['submissions_disabled']:
        v['status'] = 'submissions_disabled'
    elif raw.get('status') == 'ready' and sel.get('eligible') is not False and type(sel.get('remaining_today')) is int and sel['remaining_today'] >= 0:
        v.update(status='ready', remaining_today=sel['remaining_today'])
    v.update({f: sel[f] for f in ('daily_limit', 'used_today', 'max_mid') if type(sel.get(f)) is int and sel[f] >= 0}, **({'is_kernels_only': raw['is_kernels_only']} if type(raw.get('is_kernels_only')) is bool else {}))
    return v
class KaggleBridge:
    is_unattempted_mid, _attempt_count = staticmethod(is_unattempted_mid), staticmethod(_attempt_count)
    def __init__(self, run, binding, platform, *, approvals=None, account_state=None, clock=time.time, allow_test_account_final=False, allow_main_account_explicit_ack=False, research_end=None, submission_end=None, write_blocked=None, outbox=None, enable_final_confirm=True, task=None):
        self.run, self.binding, self.platform, self.clock = Path(run).resolve(), binding, platform, clock
        self.host, self.task, self.policy = self.run / 'host', (task if task is not None else binding.task), None
        self.policy, self.enable_final_confirm, self.write_blocked = self.task.accounts, bool(enable_final_confirm), write_blocked
        self.allow_test_account_final, self.allow_main_account_explicit_ack, self.active_op_deadline = bool(allow_test_account_final), bool(allow_main_account_explicit_ack), None
        self.research_end, self.submission_end = (min(self.task.research_end, float(research_end)) if research_end is not None else self.task.research_end), (min(self.task.submission_end, float(submission_end)) if submission_end is not None else self.task.submission_end)
        self.outbox, self.approvals = (Path(outbox).resolve() if outbox is not None else (self.run / 'kaggle-outbox')), (Path(approvals) if approvals else None)
        self.jobs, self.account_state, self.timeouts = self.outbox / 'items', Path(account_state or self.outbox / 'accounts'), {**STAGES, **(self.task.timeouts or {})}
        self.jobs.mkdir(mode=0o700, parents=True, exist_ok=True), self.enable_final_confirm and self.host.mkdir(mode=0o700, exist_ok=True)
        if self.timeouts.keys() != STAGES.keys() or any(type(x) not in (int, float) or not isfinite(x) or x <= 0 for x in self.timeouts.values()):
            raise ValueError('invalid Kaggle stage timeouts')
    @classmethod
    def for_manual(cls, outbox, platform, *, competition, account, role='test', kind='csv', filename='submission.csv', direction='maximize', account_state=None, approvals=None, clock=time.time, reserve_final=0, allow_main_account_explicit_ack=False, submission_end=None, timeouts=None):
        if not (acct := str(account or '').strip().lower()) or role not in ('main', 'test'):
            raise PermissionError('account_outside_policy')
        dl, op = (float(submission_end) if submission_end is not None else float(clock()) + 31536000.0), Path(outbox).resolve()
        task = SimpleNamespace(competition=str(competition), type=str(kind), direction='minimize' if str(direction or '').strip().lower() in ('min', 'minimize') else 'maximize', round_id='manual', submission_filename=str(filename or 'submission.csv'), accounts=SimpleNamespace(accounts={acct: role}, selected_account=acct, reserve_final=max(0, int(reserve_final or 0))), research_end=dl, submission_end=dl, timeouts=timeouts)
        return cls(op.parent, None, platform, approvals=approvals, account_state=account_state, clock=clock, allow_main_account_explicit_ack=allow_main_account_explicit_ack, research_end=dl, submission_end=dl, outbox=op, enable_final_confirm=False, task=task)
    def _canonical_account(self, account, *, strict=False):
        if callable(fn := getattr(self.platform, 'resolved_owner', None) if (raw := str(account or '').strip().lower()) else None):
            try:
                if isinstance(v := fn(raw), str) and v.strip():
                    return v.strip().lower()
            except Exception:
                if strict:
                    raise
        return raw
    def _acct_dir(self, c, o):
        return self.account_state / c / o
    def _account_file(self, c, o, d):
        return self._acct_dir(c, o) / f'{d}.json'
    def _utc_day(self, ts=None):
        return datetime.fromtimestamp(self.clock() if ts is None else float(ts), timezone.utc).date().isoformat()
    def _rows(self):
        return [read_object(p, 'Kaggle outbox item') for p in sorted(self.jobs.glob('*.json'))]
    def _target_paths(self, iid=None):
        if iid is None:
            return sorted(self.jobs.glob('*.json'))
        p = self.jobs / f'{identifier(iid)}.json'
        return [p] if p.is_file() else []
    def _final_started(self, ow):
        return any(r['action'] == 'final' and r['competition'] == self.task.competition and r['round_id'] == self.task.round_id and (r.get('owner') or r['account']) == ow and (r.get('submit_attempted') or r.get('ref') or r.get('reconcile_pending')) for r in self._rows())
    def _active_reserve(self, c, o):
        rows = read_object(rf, 'reserve') if (rf := self._acct_dir(c, o) / 'reserve.json').is_file() else {}
        return max((int(v.get('reserve_final') or 0) for v in rows.values() if isinstance(v, dict) and float(v.get('submission_end') or 0) > self.clock()), default=0)
    def _record_reserve(self, comp, ow):
        if self.policy.reserve_final > 0 and self.enable_final_confirm:
            private_directory(self.account_state), self._acct_dir(comp, ow).mkdir(mode=0o700, parents=True, exist_ok=True)
            rf = self._acct_dir(comp, ow) / 'reserve.json'
            write_object(rf, {**(read_object(rf, 'reserve') if rf.is_file() else {}), str(self.run): {'reserve_final': int(self.policy.reserve_final), 'submission_end': float(self.submission_end)}})
    def _capture(self, key, fname, src, sha):
        (tgt := self.outbox / key / fname).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.stage-', dir=tgt.parent) as td:
            shutil.copyfile(src, st := Path(td) / tgt.name)
            if digest(st) != sha:
                raise ValueError('frozen submission file changed during capture')
            st.replace(tgt)
        return tgt
    def _source(self, cand, ident, pred_ref):
        verify_delivery(art := stored_path(self.host, cand, ident), ident)
        if self.task.type == 'type_c':
            if not art.is_dir():
                raise ValueError('Type C requires frozen delivery directory')
            return art, ident['sha256']
        if self.task.type == 'direct_zip':
            return (s := self.binding.resolve_zip(art, ident.get('entry'))), digest(s)
        s = local_path(self.host, pred_ref) if pred_ref else (local_path(art, self.task.submission_filename) if art.is_dir() else art)
        if pred_ref and s.parent != self.host / 'evidence' / cand:
            raise ValueError('submission predictions must belong to frozen candidate')
        self.binding.schema.check(s, development=False, submission=True)
        return s, digest(s)
    def find_same_account_attempt(self, acct, sha, *, exclude_id=None, ignore_unattempted_mid=False):
        a = self._canonical_account(acct)
        ms = [o for o in self._rows() if o['id'] != exclude_id and self._canonical_account(o.get('owner') or o['account']) == a and o['competition'] == self.task.competition and o['artifact_sha'] == sha and o['phase'] != 'failed' and not (o['phase'] == 'stalled_timeout' and not o.get('submit_attempted') and not o.get('reconcile_pending') and not o.get('ref')) and not (ignore_unattempted_mid and is_unattempted_mid(o))]
        return min(ms, key=lambda r: (1 if is_unattempted_mid(r) else 0, _RANK.get(r['phase'], 9), r.get('created_at', 0.0))) if ms else None
    def find_failed_attempt_with_ref(self, acct, sha, *, exclude_id=None):
        a = self._canonical_account(acct)
        ms = [o for o in self._rows() if o['id'] != exclude_id and self._canonical_account(o.get('owner') or o['account']) == a and o['competition'] == self.task.competition and o['artifact_sha'] == sha and o['phase'] == 'failed' and bool(o.get('ref'))]
        return max(ms, key=lambda r: r.get('created_at', 0.0)) if ms else None
    def retire_unattempted_mid(self, item_id, *, failure='superseded_by_final'):
        if not (p := self.jobs / f'{identifier(item_id)}.json').is_file():
            return False
        with locked(self.outbox / 'enqueue.lock'), locked(p.with_suffix('.lock')):
            if not is_unattempted_mid(row := read_object(p, 'Kaggle outbox item')) or row.get('type') == 'type_c':
                return False
            self._phase(row, 'failed', failure=str(failure or 'superseded_by_final'))
            write_object(p, row)
        self.enable_final_confirm and write_object(self.host / 'PUBLIC_LB.json', self.public_results())
        return True
    def resolve_final_account(self, candidate_id, identity, prediction_ref, eligible):
        """Prefer a prior attempt across authorized accounts before scheduling a final."""
        _, sha = self._source(candidate_id, identity, prediction_ref)
        for account in eligible:
            prior = self.find_same_account_attempt(account, sha)
            if is_unattempted_mid(prior) and self.task.type != 'type_c':
                self.retire_unattempted_mid(prior['id'])
                prior = self.find_same_account_attempt(account, sha)
            if prior:
                return account
        for account in eligible:
            failed = self.find_failed_attempt_with_ref(account, sha)
            if failed:
                raise PermissionError(f"skipped_existing_failed_submission:{failed['id']}")
        return eligible[0]

    def enqueue(self, candidate_id, kind, identity, prediction_ref=None, *, account=None):
        if callable(self.write_blocked) and self.write_blocked():
            raise PermissionError('submit_circuit_breaker_open')
        cand, acct, now = identifier(candidate_id), (account or self.policy.selected_account).lower(), self.clock()
        if acct not in self.policy.accounts or kind not in ('mid', 'final') or now >= self.submission_end or (kind == 'mid' and now >= self.research_end):
            raise PermissionError('Kaggle account, action, or window outside policy')
        if kind == 'final' and (cand not in (rec := read_object(self.host / 'FINAL_SELECTION_RECEIPT.json', 'local seal receipt'))['refs'] or rec['seats'][cand] != identity):
            raise PermissionError('final delivery requires frozen local seal')
        src, sha = self._source(cand, identity, prediction_ref)
        did = sha256(json.dumps([str(self.run), self.task.round_id, self.task.competition, acct, kind, sha], separators=(',', ':')).encode()).hexdigest()[:32]
        path, ow = self.jobs / f'{did}.json', self._canonical_account(acct)
        with locked(self.outbox / 'enqueue.lock'), locked(path.with_suffix('.lock')):
            takeover = kind == 'final' and self.task.type == 'type_c'
            ex = self.find_same_account_attempt(acct, sha, ignore_unattempted_mid=(kind == 'final' and not takeover))
            if takeover and is_unattempted_mid(ex):
                with locked((mp := self.jobs / f"{ex['id']}.json").with_suffix('.lock')):
                    if is_unattempted_mid(ex := read_object(mp, 'Kaggle outbox item')):
                        if ex['round_id'] != self.task.round_id or ex['type'] != 'type_c' or (ex.get('owner') or ex['account']) != self._canonical_account(acct, strict=True):
                            raise PermissionError('final_staging_identity_mismatch')
                        fin = {**ex, 'action': 'final', 'account': acct, 'candidate_id': cand}
                        self._approval(fin)
                        self._verify_frozen(fin)
                        fin.pop('blocked_reason', None)
                        write_object(mp, fin)
                        return {'status': 'queued', 'id': fin['id'], 'candidate_id': cand, 'artifact_sha': sha}
            if ex is not None:
                sk = ex['action'] == kind
                return {'status': 'already_queued' if sk else 'reused_existing', 'id': ex['id'], 'candidate_id': ex['candidate_id'], 'artifact_sha': sha, 'existing_action': ex['action'], 'phase': ex['phase'], 'ref': ex.get('ref'), 'reused_existing': not sk}
            if path.exists():
                pr = read_object(path, 'Kaggle outbox item')
                return {'status': 'already_queued', 'id': did, 'candidate_id': pr.get('candidate_id', cand), 'artifact_sha': sha, 'phase': pr.get('phase'), 'ref': pr.get('ref')}
            src = self._capture(did, self.task.submission_filename, src, sha) if self.task.type in ('csv', 'direct_zip') else src
            self._record_reserve(self.task.competition, ow)
            write_object(path, dict(id=did, candidate_id=cand, account=acct, owner=ow, competition=self.task.competition, round_id=self.task.round_id, action=kind, type=self.task.type, artifact_sha=sha, artifact_path=str(src), filename=self.task.submission_filename, message=f'gen2-{did}', created_at=now, phase='queued', phase_started_at=now))
        return {'status': 'queued', 'id': did, 'candidate_id': cand, 'artifact_sha': sha}
    def enqueue_manual(self, *, item_id, candidate_id, account, artifact_path, message, owner=None, filename=None, kind=None, seed_state=None, allow_duplicate_retry=False):
        if (acct := str(account or self.policy.selected_account).strip().lower()) not in self.policy.accounts:
            raise PermissionError('account_outside_policy')
        key, ow, itype, fname, now = identifier(item_id), str(owner or self._canonical_account(acct)).strip().lower() or acct, str(kind or self.task.type), str(filename or self.task.submission_filename or 'submission.csv'), self.clock()
        path, seed = self.jobs / f'{key}.json', (dict(seed_state) if isinstance(seed_state, dict) else {})
        with locked(self.outbox / 'enqueue.lock'), locked(path.with_suffix('.lock')):
            if path.exists():
                pr = read_object(path, 'Kaggle outbox item')
                return {'status': 'already_queued', 'id': key, 'candidate_id': pr.get('candidate_id', str(candidate_id)), 'artifact_sha': pr.get('artifact_sha'), 'phase': pr.get('phase'), 'ref': pr.get('ref')}
            src = Path(str(artifact_path)).resolve() if artifact_path else None
            if not (sha := (digest(src) if itype in ('csv', 'direct_zip') else artifact_hash(src)) if (src and src.exists()) else str(seed.get('artifact_sha') or '')):
                raise ValueError('manual artifact_path missing')
            if not allow_duplicate_retry and (ex := self.find_same_account_attempt(ow, sha)) is not None:
                return {'status': 'reused_existing', 'id': ex['id'], 'candidate_id': ex['candidate_id'], 'artifact_sha': sha, 'phase': ex['phase'], 'ref': ex.get('ref'), 'reused_existing': True}
            stored = str(self._capture(key, fname, src, sha)) if (itype in ('csv', 'direct_zip') and src and src.is_file()) else str(src or artifact_path or '')
            row = {**{k: seed[k] for k in _SEEDS if seed.get(k) is not None}, 'id': key, 'candidate_id': str(candidate_id or key), 'account': acct, 'owner': ow, 'competition': self.task.competition, 'round_id': self.task.round_id, 'action': 'manual', 'type': itype, 'artifact_sha': sha, 'artifact_path': stored, 'filename': fname, 'message': str(message or f'hv-{key}'), 'created_at': float(seed.get('created_at') or now), 'phase': str(seed.get('phase') or 'queued'), 'phase_started_at': float(seed.get('phase_started_at') or now)}
            write_object(path, row)
        return {'status': 'queued', 'id': key, 'candidate_id': row['candidate_id'], 'artifact_sha': sha}
    def _approval(self, row):
        if (role := self.policy.accounts.get(row['account'])) is None:
            raise PermissionError('account_outside_policy')
        if (role == 'test' and (row['action'] in ('mid', 'manual') or (row['action'] == 'final' and self.allow_test_account_final))) or (role == 'main' and self.allow_main_account_explicit_ack and row['action'] in ('mid', 'final', 'manual')) or (self.approvals and self.approvals.is_file() and any(isinstance(rec, dict) and all(rec.get(f) == row[f] for f in ('artifact_sha', 'competition', 'account', 'action', 'round_id')) and utc_epoch(rec.get('expires_at', '')) > self.clock() for rec in read_object(self.approvals, 'approvals').get('approvals', []))):
            return
        raise PermissionError('round_approval_required')
    def quota_status(self, account=None, *, claim_messages=None):
        if (name := account or self.policy.selected_account) not in self.policy.accounts:
            raise PermissionError('account_outside_policy')
        raw = self.platform.call('quota', dict(account=name, competition=self.task.competition, reserve_final=self.policy.reserve_final, type=self.task.type, claim_messages=list(claim_messages or ())))
        q = normalize_quota(raw, self.task.competition, name, self.policy.reserve_final)
        if claim_messages and q['status'] == 'ready':
            q['claim_days'], today = raw.get('claim_days', {}), self._utc_day()
            unc = {m for m in (claim_messages.keys() - raw.get('counted_messages', ())) if not (claim_messages[m] is None and q['claim_days'].get(m, today) < today)}
            if any(claim_messages[m] or m in q['claim_days'] for m in unc):
                q.update(status='quota_unavailable', remaining_today=None)
            q['pending'] = len(unc)
        return q
    def _check_write(self, row, *, claim_messages=None, reserve_override=None):
        if (wb := callable(self.write_blocked) and self.write_blocked()) or self.clock() >= self.submission_end:
            raise PermissionError('submit_circuit_breaker_open' if wb else 'submission_deadline_elapsed')
        self._approval(row)
        self._verify_frozen(row)
        if (q := self.quota_status(row['account'], claim_messages=claim_messages))['status'] != 'ready':
            raise PermissionError(q['status'])
        if q.get('is_kernels_only', row['type'] == 'type_c') != (row['type'] == 'type_c'):
            raise PermissionError('competition_type_does_not_match_platform')
        ow = row.get('owner') or self._canonical_account(row['account'])
        base = int(reserve_override) if reserve_override is not None else (self.policy.reserve_final if row['action'] == 'mid' else 0)
        if q['remaining_today'] - q.get('pending', 0) <= (base if row['action'] == 'final' else max(base, self._active_reserve(row['competition'], ow))):
            raise PermissionError('submission_quota_or_final_reserve')
    def _verify_frozen(self, row):
        art = Path(row['artifact_path']) if row.get('artifact_path') else None
        if art is None or not art.exists() or (digest(art) if row['type'] in ('csv', 'direct_zip') else artifact_hash(art)) != row['artifact_sha']:
            raise PlatformRejected('frozen_delivery_changed')
        if any(row.get(n) and row.get(n + '_sha') and artifact_hash(Path(row[n])) != row[n + '_sha'] for n in ('dataset_dir', 'kernel_dir')):
            raise PlatformRejected('staged_delivery_changed')
    def _phase(self, row, phase, **fields):
        row.update(phase=phase, phase_started_at=self.clock(), **fields)
        [row.pop(k, None) for k in ('blocked_reason', 'last_poll_error', 'last_poll_error_detail', *(('reconcile_pending',) if phase in ('score_wait', 'scored', 'failed') else ())) if not (phase == 'failed' and k.startswith('last_poll'))]
    def _write_payload(self, r, op):
        return {**r, '_write_timeout_sec': max(5.0, self.submission_end - self.clock())}
    def _wait_stage(self, path, row, is_ds, *, stalled, readonly):
        op, sop, idk = ('create_dataset', 'dataset_status', 'dataset_id') if is_ds else ('push_kernel', 'kernel_status', 'kernel_id')
        if _attempt_count(row, op + '_attempts', op + '_attempted') == 0:
            if stalled or readonly:
                return self._phase(row, 'failed', failure=f'{op}_stalled') if stalled else None
            self._check_write(row)
            row.update({op + '_attempted': self.clock(), op + '_attempts': 1, **({'create_dataset_write_unknown': True} if is_ds else {})})
            write_object(path, row)
            res = self.platform.call(op, self._write_payload(row, op))
            if isinstance(res, dict):
                row.update({**({idk: res[idk]} if res.get(idk) else {}), **({'dataset_confirmed': self.clock()} if is_ds else ({'kernel_version': res['version']} if type(res.get('version')) is int and res['version'] > 0 else {}))})
            is_ds and row.pop('create_dataset_write_unknown', None)
            write_object(path, row)
        res = self.platform.call(sop, row)
        if is_ds and res.get('status') == 'ready':
            row.setdefault('dataset_confirmed', self.clock())
            return self._phase(row, 'failed' if stalled else 'kernel_wait', **({'failure': 'dataset_wait_stalled'} if stalled else {}))
        if not is_ds and type(res.get('version')) is int and res['version'] > 0:
            row.setdefault('kernel_version', res['version'])
            if res.get('status') == 'ready' and res.get('filename') == row['filename']:
                return self._phase(row, 'failed' if stalled else 'submit', **({'failure': 'kernel_wait_stalled'} if stalled else {}))
        if res.get('status') == 'failed':
            raise PlatformRejected('dataset_failed' if is_ds else 'kernel_failed')
    def _tick(self, path, row, *, readonly=False):
        if (ph := row['phase']) in TERMINAL:
            return
        if not (stalled := ph == 'stalled_timeout') and self.clock() - row['phase_started_at'] >= self.timeouts[ph]:
            return self._phase(row, 'stalled_timeout', reconcile_phase=ph)
        if (ph := row['reconcile_phase'] if stalled else ph) == 'queued':
            if stalled or readonly or self.clock() >= self.submission_end:
                return self._phase(row, 'failed', failure='queued_stalled') if stalled else None
            if row['type'] in ('csv', 'direct_zip'):
                return self._phase(row, 'submit')
            self._approval(row)
            self._verify_frozen(row)
            if not row.get('kernel_dir'):
                lp = read_object(lp_p, 'launch policy') if (lp_p := self.run / 'LAUNCH_POLICY.json').is_file() else None
                pl = {**self._write_payload(row, 'stage'), **({'require_baseline_sources': bool(lp.get('type_c_require_baseline_sources', True))} if isinstance(lp, dict) else {})}
                staged = dict(self.platform.stage(pl, self.binding))
                row.update({**staged, **{n + '_sha': artifact_hash(Path(staged[n])) for n in ('dataset_dir', 'kernel_dir') if staged.get(n)}})
            if self.platform.call('visibility', self._write_payload(row, 'visibility')).get('status') != 'ready':
                raise PlatformRejected('external_source_inaccessible')
            self._phase(row, 'dataset_wait' if row.get('dataset_ref') else 'kernel_wait')
        elif ph in ('dataset_wait', 'kernel_wait'):
            self._wait_stage(path, row, ph == 'dataset_wait', stalled=stalled, readonly=readonly)
        elif ph == 'submit':
            self._submit(path, row, readonly=stalled or readonly, stalled=stalled)
        elif ph == 'score_wait':
            self._score(row)
    def _submit(self, path, row, *, readonly=False, stalled=False):
        if row.get('submit_attempted'):
            (ref := self.platform.call('reconcile', row).get('ref')) and self._phase(row, 'score_wait', ref=str(ref))
            return
        if stalled or readonly:
            return self._phase(row, 'failed', failure='submit_stalled_before_attempt') if stalled else None
        self._approval(row)
        ow = row['owner'] = self._canonical_account(row['account'], strict=True)
        if (reused := self.find_same_account_attempt(row['account'], row['artifact_sha'], exclude_id=row['id'], ignore_unattempted_mid=(row.get('action') == 'final'))) is not None and reused.get('ref'):
            self._verify_frozen(row)
            return self._phase(row, 'scored' if reused['phase'] == 'scored' else 'score_wait', ref=str(reused['ref']), reused_ref=True, reused_from_id=reused['id'], **({k: reused[k] for k in ('public_score', 'scored_at')} if reused['phase'] == 'scored' else {}))
        if (fwr := self.find_failed_attempt_with_ref(row['account'], row['artifact_sha'], exclude_id=row['id'])) is not None:
            return self._phase(row, 'failed', failure='duplicate_of_failed_submission_with_ref', failure_detail=f"existing_id={fwr['id']} ref={fwr.get('ref')}", reused_from_id=fwr['id'])
        private_directory(self.account_state)
        self._acct_dir(row['competition'], ow).mkdir(mode=0o700, parents=True, exist_ok=True)
        with locked(self._acct_dir(row['competition'], ow) / 'submit.lock'):
            while True:
                day, af = self._utc_day(), self._account_file(row['competition'], ow, self._utc_day())
                claims = read_object(af, 'daily Kaggle claims') if af.exists() else {}
                if is_unattempted_mid(row) and self._final_started(ow):
                    return self._phase(row, 'failed', failure='superseded_by_final')
                vis, shared_ref = {}, None
                for cl in claims.values():
                    if isinstance(cl, dict):
                        r = cl.get('ref') or self.platform.call('reconcile', {**row, 'message': cl['message']}).get('ref')
                        vis[cl['message']] = bool(r)
                        if r and not cl.get('visible'):
                            cl.update(ref=str(r), visible=True)
                            write_object(af, claims)
                        shared_ref = shared_ref or (str(r) if r and cl.get('artifact_sha') == row['artifact_sha'] else None)
                if shared_ref:
                    self._verify_frozen(row)
                    return self._phase(row, 'score_wait', ref=shared_ref, reused_ref=True)
                try:
                    self._check_write(row, claim_messages=vis, reserve_override=(0 if row['action'] == 'final' else self.policy.reserve_final))
                except PermissionError:
                    if day != self._utc_day():
                        continue
                    raise
                if row['type'] == 'type_c' and self.platform.call('kernel_status', row).get('status') != 'ready':
                    raise PlatformUnavailable('kernel_output_not_ready_for_submit')
                if self._utc_day(att := self.clock()) != day:
                    continue
                claims[row['id']], row['submit_attempted'] = {k: row[k] for k in ('message', 'artifact_sha', 'type')}, att
                write_object(af, claims), write_object(path, row)
                res = self.platform.call('submit', self._write_payload(row, 'submit'))
                if res.get('status') == 'failed_pre_create' or res.get('pre_create_failed') is True:
                    claims.pop(row['id'], None), row.pop('submit_attempted', None), write_object(af, claims)
                    return self._phase(row, 'failed', failure=str(res.get('reason') or 'failed_pre_create'), failed_pre_create=True)
                if res.get('ref'):
                    claims[row['id']]['ref'] = str(res['ref'])
                    write_object(af, claims)
                    return self._phase(row, 'score_wait', ref=str(res['ref']))
                row['reconcile_pending'] = True
                return
    def _score(self, row):
        res = self.platform.call('score', row)
        if str(res.get('ref')) != row['ref']:
            return
        if res.get('status') == 'failed':
            raise PlatformRejected('scoring_failed', public_detail=str(res.get('error_description') or '').strip() or None)
        if res.get('status') == 'scored':
            if type(sc := res.get('public_score')) not in (float, int) or not isfinite(sc):
                raise PlatformRejected('platform_score_not_finite')
            self._phase(row, 'scored', public_score=sc, scored_at=self.clock())
    def _sweep(self, item_id, fn, *, catch_perm=True):
        for p in self._target_paths(item_id):
            with locked(p.with_suffix('.lock')):
                row, before = (r := read_object(p, 'Kaggle outbox item')), r.copy()
                try:
                    fn(p, row)
                except PermissionError as e:
                    if not catch_perm:
                        raise
                    row['blocked_reason'] = str(e)
                except PlatformRejected as e:
                    self._phase(row, 'failed', failure=str(e), failure_detail=e.public_detail or str(e))
                except (PlatformUnavailable, OSError, TimeoutError) as e:
                    row.update(last_poll_error='platform_or_storage_unavailable', last_poll_error_detail=str(e))
                row != before and write_object(p, row)
        if self.enable_final_confirm:
            write_object(self.host / 'PUBLIC_LB.json', self.public_results()), self.confirm_final()
    def tick(self, *, readonly=False, item_id=None):
        ro = bool(readonly) or (callable(self.write_blocked) and bool(self.write_blocked()))
        self._sweep(item_id, lambda pa, rw: self._tick(pa, rw, readonly=ro), catch_perm=True)
    def reconcile_only(self, *, item_id=None):
        def _step(p, rw):
            if rw['phase'] not in TERMINAL and rw.get('submit_attempted'):
                if not rw.get('ref'):
                    self._submit(p, rw, readonly=True)
                if rw.get('ref'):
                    self._score(rw)
        self._sweep(item_id, _step, catch_perm=False)
    def release_pending_upload(self, item_id):
        if not (path := self.jobs / f'{identifier(item_id)}.json').is_file():
            raise ValueError('unknown_outbox_item')
        with locked(path.with_suffix('.lock')):
            row = read_object(path, 'Kaggle outbox item')
            if row['phase'] in TERMINAL or row.get('ref') or not row.get('submit_attempted') or not row.get('message'):
                raise ValueError('only_unconfirmed_pending_upload_can_be_released')
            ow = str(row.get('owner') or self._canonical_account(row['account']) or row['account']).strip().lower()
            with locked(self._acct_dir(row['competition'], ow) / 'submit.lock'):
                if not isinstance(res := self.platform.call('reconcile', row), dict):
                    raise ValueError('platform_reconcile_response_invalid')
                if res.get('ref'):
                    self._phase(row, 'score_wait', ref=str(res['ref']))
                    write_object(path, row)
                    raise ValueError('pending_upload_already_confirmed_on_platform')
                if res.get('status') != 'absent' or not (ps := str(res.get('proof_source') or '').strip()):
                    raise ValueError('platform_must_confirm_absent_before_release')
                if res.get('quota_consumed') is not False:
                    raise ValueError('platform_must_confirm_quota_unconsumed_before_release')
                for d in dict.fromkeys((self._utc_day(row['submit_attempted']), self._utc_day())):
                    if (af := self._account_file(row['competition'], ow, d)).exists() and (cl := read_object(af, 'daily Kaggle claims')).pop(row['id'], None) is not None:
                        write_object(af, cl)
                row.pop('submit_attempted', None), self._phase(row, 'failed', failure='pending_upload_released', upload_binding_released=True, release_proof_source=ps, released_at=self.clock()), write_object(path, row)
        return {'status': 'released', 'id': row['id'], 'candidate_id': row['candidate_id'], 'account': row['account'], 'proof_source': ps}
    def submission_status(self, cid=None):
        return {'items': [{k: r[k] for k in _SFIELDS if k in r} for r in self._rows() if cid is None or r['candidate_id'] == cid]}
    def public_results(self):
        res, d = {}, DIRECTIONS[self.task.direction]
        for r in self._rows():
            v = res.setdefault(r['candidate_id'], {'public_lb_pending': [], 'public_lb_verified': None})
            if r['phase'] == 'scored':
                ver = dict(score=r['public_score'], ref=r['ref'], account=r['account'], artifact_sha=r['artifact_sha'], observed_at=r['scored_at'])
                if not v['public_lb_verified'] or d * ver['score'] > d * v['public_lb_verified']['score']:
                    v['public_lb_verified'] = ver
            elif r['phase'] != 'failed':
                v['public_lb_pending'].append(dict(id=r['id'], ref=r.get('ref'), phase=r['phase']))
        return res
    def confirm_final(self):
        if not (path := self.host / 'FINAL_SELECTION_RECEIPT.json').is_file():
            return
        seats, rows, accounts = read_object(path, 'local final selection')['refs'], self._rows(), []
        for name in self.policy.accounts:
            cands = [r for r in rows if r['account'] == name and r['phase'] == 'scored' and r['candidate_id'] in seats]
            if not cands and name != self.policy.selected_account:
                continue
            conf, obs, sel = set(), [], {}
            if cands:
                with suppress(PlatformUnavailable, PlatformRejected, OSError, ValueError):
                    sel = self.platform.call('selection', {'account': name, 'competition': self.task.competition})
                for r in cands:
                    if r['ref'] in sel.get('confirmed_refs', []) and r['ref'] not in conf:
                        conf.add(r['ref'])
                        obs.append(dict(ref=r['ref'], candidate_id=r['candidate_id'], public_score=r['public_score'], observed_scored_at=r['scored_at'], confirmed_at=sel['confirmed_at'], evidence=sel['evidence']))
            miss = [cid for cid in seats if not any(r['candidate_id'] == cid for r in obs)]
            accounts.append(dict(account=name, confirmed_refs=sorted(conf), unconfirmed_seats=miss, observations=obs, status='unconfirmed' if miss else 'confirmed'))
        write_object(self.host / 'PLATFORM_FINAL_CONFIRMATION.json', dict(competition=self.task.competition, accounts=accounts))
