"""Freeze Kaggle deliveries and reconcile a durable GPU16 submission outbox."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import shutil
import tempfile
import time
from types import SimpleNamespace

from gen2_harness.contracts import artifact_hash, digest, local_path, stored_path, verify_delivery

from integrations.gen2_thin.boundary import private_directory

from ._host import identifier, locked, read_object, write_object
from .kaggle_task import DIRECTIONS, utc_epoch

STAGES = {'queued': 3600, 'dataset_wait': 7200, 'kernel_wait': 39600, 'submit': 3600, 'score_wait': 21600}
TERMINAL = {'scored', 'failed'}
MAX_PUSH_KERNEL_ATTEMPTS = 3
PUSH_KERNEL_RETRY_BASE_SEC = 30.0
MAX_CREATE_DATASET_ATTEMPTS = 3
CREATE_DATASET_RETRY_BASE_SEC = 30.0


class PlatformRejected(ValueError):
    """A platform or trusted delivery check returned a definitive rejection."""

    def __init__(self, code: str, *, public_detail: str | None = None):
        stable = str(code)
        super().__init__(stable)
        self.code = stable
        self.public_detail = str(public_detail) if public_detail else None


class PlatformUnavailable(RuntimeError):
    """An operation did not complete with an authoritative result."""

    def __init__(self, *args, precheck_only: bool = False):
        super().__init__(*args)
        self.precheck_only = bool(precheck_only)


def _attempt_count(row, count_key, marker_key):
    raw = row.get(count_key)
    if type(raw) is int and raw >= 0:
        return raw
    return 1 if row.get(marker_key) else 0


def dataset_upload_not_started(row) -> bool:
    """Return True only when no prior create_dataset attempt could have issued an upload/POST."""
    if row.get('dataset_confirmed'):
        return False
    write_unknown = row.get('create_dataset_write_unknown')
    if type(write_unknown) is bool:
        return not write_unknown
    attempts = _attempt_count(row, 'create_dataset_attempts', 'create_dataset_attempted')
    if attempts == 0:
        return True
    if attempts == 1 and 'kaggle_create_dataset_precheck_unavailable' in str(
        row.get('last_create_dataset_error') or ''
    ):
        return True
    return False


def normalize_quota(raw, competition, account, reserve_final):
    account = account.lower()
    view = {'competition': competition, 'account_name': account, 'selected_account': account,
            'reserve_final': reserve_final, 'source': raw.get('source'),
            'submissions_disabled': raw.get('submissions_disabled') is True,
            'status': 'quota_unavailable', 'remaining_today': None}
    if raw.get('competition') != competition:
        return view
    source = raw.get('source')
    if raw.get('pool_mode') is True and source == 'live_kaggle_account_pool':
        rows = [row for row in raw.get('pool_accounts', []) if str(row.get('name', '')).lower() == account]
        if len(rows) != 1:
            return view
        selected = rows[0]
    elif source == 'live_kaggle_api' and str(raw.get('account_name') or raw.get('selected_account') or account).lower() == account:
        selected = raw
    else:
        return view
    view['submissions_disabled'] |= selected.get('submissions_disabled') is True
    if view['submissions_disabled']:
        view['status'] = 'submissions_disabled'
    elif raw.get('status') == 'ready' and selected.get('eligible') is not False:
        remaining = selected.get('remaining_today')
        if type(remaining) is int and remaining >= 0:
            view.update(status='ready', remaining_today=remaining)
    for field in ('daily_limit', 'used_today', 'max_mid'):
        value = selected.get(field)
        if type(value) is int and value >= 0:
            view[field] = value
    if type(raw.get('is_kernels_only')) is bool:
        view['is_kernels_only'] = raw['is_kernels_only']
    return view


class _StageTimedOut(Exception):
    """Internal signal that the current stage exceeded its timeout before a write started."""


def is_unattempted_mid(row) -> bool:
    """No competition submit yet. Type C staging may already have side effects."""
    return (
        isinstance(row, dict)
        and row.get('action') == 'mid'
        and row.get('phase') in ('queued', 'dataset_wait', 'kernel_wait', 'submit')
        and not row.get('submit_attempted')
        and not row.get('reconcile_pending')
        and not row.get('ref')
    )


class KaggleBridge:
    def __init__(self, run, binding, platform, *, approvals=None, account_state=None, clock=time.time,
                 allow_test_account_final=False, allow_main_account_explicit_ack=False,
                 research_end=None, submission_end=None, write_blocked=None,
                 outbox=None, enable_final_confirm=True, task=None):
        self.run = Path(run).resolve()
        self.host = self.run / 'host'
        self.binding = binding
        self.task = task if task is not None else binding.task
        self.platform = platform
        self.policy, self.clock = self.task.accounts, clock
        self.allow_test_account_final = bool(allow_test_account_final)
        self.allow_main_account_explicit_ack = bool(allow_main_account_explicit_ack)
        self.enable_final_confirm = bool(enable_final_confirm)
        self.write_blocked = write_blocked
        self.active_op_deadline = None
        self._reserve_initialized = False
        self.research_end = (
            min(self.task.research_end, float(research_end))
            if research_end is not None else self.task.research_end
        )
        self.submission_end = (
            min(self.task.submission_end, float(submission_end))
            if submission_end is not None else self.task.submission_end
        )
        self.outbox = Path(outbox).resolve() if outbox is not None else (self.run / 'kaggle-outbox')
        self.jobs = self.outbox / 'items'
        self.jobs.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.enable_final_confirm:
            self.host.mkdir(mode=0o700, exist_ok=True)
        self.approvals = Path(approvals) if approvals else None
        self.account_state = Path(account_state or self.outbox / 'accounts')
        self.timeouts = {**STAGES, **(self.task.timeouts or {})}
        if self.timeouts.keys() != STAGES.keys() or any(type(x) not in (int, float) or not isfinite(x) or x <= 0
                                                       for x in self.timeouts.values()):
            raise ValueError('invalid Kaggle stage timeouts')

    @classmethod
    def for_manual(
        cls,
        outbox,
        platform,
        *,
        competition,
        account,
        role='test',
        kind='csv',
        filename='submission.csv',
        direction='maximize',
        account_state=None,
        approvals=None,
        clock=time.time,
        reserve_final=0,
        allow_main_account_explicit_ack=False,
        submission_end=None,
        timeouts=None,
    ):
        acct = str(account or '').strip().lower()
        if not acct or role not in ('main', 'test'):
            raise PermissionError('account_outside_policy')
        norm_dir = 'minimize' if str(direction or '').strip().lower() in ('min', 'minimize') else 'maximize'
        now = float(clock())
        deadline = float(submission_end) if submission_end is not None else (now + 86400.0 * 365.0)
        policy = SimpleNamespace(
            accounts={acct: role},
            selected_account=acct,
            reserve_final=max(0, int(reserve_final or 0)),
        )
        task = SimpleNamespace(
            competition=str(competition),
            type=str(kind),
            direction=norm_dir,
            round_id='manual',
            submission_filename=str(filename or 'submission.csv'),
            accounts=policy,
            research_end=deadline,
            submission_end=deadline,
            timeouts=timeouts,
        )
        outbox_path = Path(outbox).resolve()
        return cls(
            outbox_path.parent,
            None,
            platform,
            approvals=approvals,
            account_state=account_state,
            clock=clock,
            allow_test_account_final=False,
            allow_main_account_explicit_ack=allow_main_account_explicit_ack,
            research_end=deadline,
            submission_end=deadline,
            outbox=outbox_path,
            enable_final_confirm=False,
            task=task,
        )

    def _canonical_account(self, account, *, strict=False):
        raw = str(account or '').strip().lower()
        if not raw:
            return ''
        resolver = getattr(self.platform, 'resolved_owner', None)
        if callable(resolver):
            try:
                resolved = resolver(raw)
                if isinstance(resolved, str) and resolved.strip():
                    return resolved.strip().lower()
            except PlatformRejected:
                if strict:
                    raise
            except Exception:
                if strict:
                    raise
        return raw

    def _prepare_account(self, competition, owner):
        # mkdir(parents=True) applies mode only to the leaf. Manual Harvest can
        # precede the first runner, which requires a private shared root.
        private_directory(self.account_state)
        contest = self.account_state / competition
        contest.mkdir(mode=0o700, exist_ok=True)
        (contest / owner).mkdir(mode=0o700, exist_ok=True)

    def _final_started(self, owner):
        return any(
            r['action'] == 'final' and r['competition'] == self.task.competition
            and r['round_id'] == self.task.round_id
            and (r.get('owner') or r['account']) == owner
            and (r.get('submit_attempted') or r.get('ref') or r.get('reconcile_pending'))
            for r in self._rows()
        )

    def _account_file(self, competition, owner, day):
        return self.account_state / competition / owner / f'{day}.json'

    def _reserves_file(self, competition, owner):
        return self.account_state / competition / owner / 'reserves.json'

    def _reserve_key(self):
        return f'{self.task.round_id}::{self.run}'

    def _sync_final_reserve(self, competition, owner, *, register=False, clear=False):
        """Read/update shared active-round final reserves under a leaf lock on reserves.json."""
        reserves_file = self._reserves_file(competition, owner)
        now = self.clock()
        key = self._reserve_key()
        with locked(reserves_file.with_suffix('.lock')):
            if register and self._final_started(owner):
                register, clear = False, True
            raw = read_object(reserves_file, 'daily Kaggle final reserves') if reserves_file.exists() else {}
            active = {
                k: v for k, v in raw.items()
                if isinstance(v, dict)
                and type(v.get('expires_at')) in (int, float)
                and float(v['expires_at']) > now
                and type(v.get('reserve_final')) is int
                and v['reserve_final'] > 0
            }
            changed = len(active) != len(raw)
            if register and self.policy.reserve_final > 0:
                entry = {'reserve_final': int(self.policy.reserve_final), 'expires_at': float(self.submission_end)}
                if active.get(key) != entry:
                    active[key] = entry
                    changed = True
            if clear and key in active:
                del active[key]
                changed = True
            if changed and (active or reserves_file.exists()):
                write_object(reserves_file, active)
            return max((int(v['reserve_final']) for v in active.values()), default=0)

    def _publish_host_state(self):
        if self.enable_final_confirm:
            write_object(self.host / 'PUBLIC_LB.json', self.public_results())
            self.confirm_final()

    def _source(self, candidate, identity, prediction_ref):
        artifact = stored_path(self.host, candidate, identity)
        verify_delivery(artifact, identity)
        if self.task.type == 'type_c':
            if not artifact.is_dir():
                raise ValueError('Type C requires a frozen delivery directory')
            return artifact, identity['sha256']
        if self.task.type == 'direct_zip':
            source = self.binding.resolve_zip(artifact, identity.get('entry'))
            return source, digest(source)
        if prediction_ref:
            source = local_path(self.host, prediction_ref)
            if source.parent != self.host / 'evidence' / candidate:
                raise ValueError('submission predictions must belong to the frozen candidate')
        else:
            source = local_path(artifact, self.task.submission_filename) if artifact.is_dir() else artifact
        self.binding.schema.check(source, development=False, submission=True)
        return source, digest(source)

    is_unattempted_mid = staticmethod(is_unattempted_mid)

    def find_same_account_attempt(self, account, artifact_sha, *, exclude_id=None, ignore_unattempted_mid=False):
        """Find an existing active or submitted same-account attempt (mid or final) for identical content bytes."""
        acct = self._canonical_account(account)
        matches = [
            other for other in self._rows()
            if other['id'] != exclude_id
            and self._canonical_account(other.get('owner') or other['account']) == acct
            and other['competition'] == self.task.competition
            and other['artifact_sha'] == artifact_sha
            and other['phase'] != 'failed'
            and not (
                other['phase'] == 'stalled_timeout'
                and not other.get('submit_attempted')
                and not other.get('reconcile_pending')
                and not other.get('ref')
            )
            and not (ignore_unattempted_mid and self.is_unattempted_mid(other))
        ]
        if not matches:
            return None
        rank = {
            'scored': 0,
            'score_wait': 1,
            'submit': 2,
            'uploading': 2,
            'reconcile_pending': 3,
            'stalled_timeout': 4,
            'kernel_wait': 5,
            'dataset_wait': 6,
            'queued': 7,
        }
        matches.sort(key=lambda r: (1 if self.is_unattempted_mid(r) else 0, rank.get(r['phase'], 9), r.get('created_at', 0.0)))
        return matches[0]

    def find_failed_attempt_with_ref(self, account, artifact_sha, *, exclude_id=None):
        """Find an existing failed same-account attempt for identical content bytes that already obtained a platform ref."""
        acct = self._canonical_account(account)
        matches = [
            other for other in self._rows()
            if other['id'] != exclude_id
            and self._canonical_account(other.get('owner') or other['account']) == acct
            and other['competition'] == self.task.competition
            and other['artifact_sha'] == artifact_sha
            and other['phase'] == 'failed'
            and bool(other.get('ref'))
        ]
        if not matches:
            return None
        matches.sort(key=lambda r: r.get('created_at', 0.0), reverse=True)
        return matches[0]

    def retire_unattempted_mid(self, item_id, *, failure='superseded_by_final') -> bool:
        """Atomically retire an unattempted mid item so a closeout final submission can proceed."""
        key = identifier(item_id)
        path = self.jobs / f'{key}.json'
        if not path.is_file():
            return False
        with locked(self.outbox / 'enqueue.lock'), locked(path.with_suffix('.lock')):
            row = read_object(path, 'Kaggle outbox item')
            if not self.is_unattempted_mid(row) or row.get('type') == 'type_c':
                return False
            self._phase(row, 'failed', failure=str(failure or 'superseded_by_final'))
            write_object(path, row)
        if self.enable_final_confirm:
            write_object(self.host / 'PUBLIC_LB.json', self.public_results())
        return True

    def _ensure_writes_allowed(self):
        if callable(self.write_blocked) and self.write_blocked():
            raise PermissionError('submit_circuit_breaker_open')

    def enqueue(self, candidate_id, submission_kind, identity, prediction_ref=None, *, account=None):
        self._ensure_writes_allowed()
        candidate = identifier(candidate_id)
        account = (account or self.policy.selected_account).lower()
        if account not in self.policy.accounts or submission_kind not in ('mid', 'final'):
            raise PermissionError('Kaggle account or action is outside the round policy')
        now = self.clock()
        if now >= self.submission_end or (submission_kind == 'mid' and now >= self.research_end):
            raise PermissionError('submission window closed')
        if submission_kind == 'final':
            receipt = read_object(self.host / 'FINAL_SELECTION_RECEIPT.json', 'local seal receipt')
            if candidate not in receipt['refs'] or receipt['seats'][candidate] != identity:
                raise PermissionError('final delivery requires the frozen local seal')
        source, sha = self._source(candidate, identity, prediction_ref)
        sent = [str(self.run), self.task.round_id, self.task.competition, account, submission_kind, sha]
        delivery_id = sha256(json.dumps(sent, separators=(',', ':')).encode()).hexdigest()[:32]
        path = self.jobs / f'{delivery_id}.json'
        with locked(self.outbox / 'enqueue.lock'), locked(path.with_suffix('.lock')):
            takeover = submission_kind == 'final' and self.task.type == 'type_c'
            existing = self.find_same_account_attempt(
                account, sha, ignore_unattempted_mid=(submission_kind == 'final' and not takeover)
            )
            if takeover and self.is_unattempted_mid(existing):
                # Preserve the operation ID, stage proofs and retry history. A consumer
                # may have advanced the MID since lookup, so re-read under its lock.
                mid_path = self.jobs / f"{existing['id']}.json"
                with locked(mid_path.with_suffix('.lock')):
                    existing = read_object(mid_path, 'Kaggle outbox item')
                    if self.is_unattempted_mid(existing):
                        owner = self._canonical_account(account, strict=True)
                        if (existing['round_id'] != self.task.round_id or existing['type'] != 'type_c'
                                or (existing.get('owner') or existing['account']) != owner):
                            raise PermissionError('final_staging_identity_mismatch')
                        final = dict(existing, action='final', account=account, candidate_id=candidate)
                        self._approval(final)
                        self._verify_frozen(final)
                        final.pop('blocked_reason', None)
                        write_object(mid_path, final)
                        return {'status': 'queued', 'id': final['id'], 'candidate_id': candidate, 'artifact_sha': sha}
            if existing is not None:
                same_kind = existing['action'] == submission_kind
                return {
                    'status': 'already_queued' if same_kind else 'reused_existing',
                    'id': existing['id'],
                    'candidate_id': existing['candidate_id'],
                    'artifact_sha': sha,
                    'existing_action': existing['action'],
                    'phase': existing['phase'],
                    'ref': existing.get('ref'),
                    'reused_existing': not same_kind,
                }
            if path.exists():
                prior = read_object(path, 'Kaggle outbox item')
                reply = {
                    'status': 'already_queued',
                    'id': delivery_id,
                    'candidate_id': prior.get('candidate_id', candidate),
                    'artifact_sha': sha,
                    'phase': prior.get('phase'),
                    'ref': prior.get('ref'),
                }
                if prior.get('failure'):
                    reply['failure'] = prior['failure']
                return reply
            if self.task.type in ('csv', 'direct_zip'):
                target = self.outbox / delivery_id / self.task.submission_filename
                target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix='.stage-', dir=target.parent) as folder:
                    staged = Path(folder) / target.name
                    shutil.copyfile(source, staged)
                    if digest(staged) != sha:
                        raise ValueError('frozen submission file changed during capture')
                    staged.replace(target)
                source = target
            owner = self._canonical_account(account)
            row = dict(id=delivery_id, candidate_id=candidate, account=account, owner=owner,
                       competition=self.task.competition,
                       round_id=self.task.round_id, action=submission_kind, type=self.task.type,
                       artifact_sha=sha, artifact_path=str(source), filename=self.task.submission_filename,
                       message=f'gen2-{delivery_id}', created_at=now, phase='queued', phase_started_at=now)
            write_object(path, row)
            if submission_kind == 'mid' and self.policy.reserve_final > 0:
                self._prepare_account(self.task.competition, owner)
                self._sync_final_reserve(self.task.competition, owner, register=True)
        return {'status': 'queued', 'id': delivery_id, 'candidate_id': candidate, 'artifact_sha': sha}

    def enqueue_manual(
        self,
        *,
        item_id,
        candidate_id,
        account,
        artifact_path,
        message,
        owner=None,
        filename=None,
        kind=None,
        seed_state=None,
        allow_duplicate_retry=False,
    ):
        """Enqueue or adopt a manual Harvest item into this private Bridge outbox."""
        key = identifier(item_id)
        acct = str(account or self.policy.selected_account).strip().lower()
        if acct not in self.policy.accounts:
            raise PermissionError('account_outside_policy')
        canon_owner = str(owner or self._canonical_account(acct)).strip().lower() or acct
        item_type = str(kind or self.task.type)
        fname = str(filename or self.task.submission_filename or 'submission.csv')
        now = self.clock()
        path = self.jobs / f'{key}.json'
        seed = dict(seed_state) if isinstance(seed_state, dict) else {}
        is_legacy = bool(seed.get('legacy_adopted'))

        with locked(self.outbox / 'enqueue.lock'), locked(path.with_suffix('.lock')):
            if path.exists():
                prior = read_object(path, 'Kaggle outbox item')
                return {
                    'status': 'already_queued',
                    'id': key,
                    'candidate_id': prior.get('candidate_id', str(candidate_id)),
                    'artifact_sha': prior.get('artifact_sha'),
                    'phase': prior.get('phase'),
                    'ref': prior.get('ref'),
                }
            src = Path(str(artifact_path)).resolve() if artifact_path else None
            if src is not None and src.exists():
                sha = digest(src) if item_type in ('csv', 'direct_zip') else artifact_hash(src)
            elif is_legacy and seed.get('artifact_sha'):
                sha = str(seed['artifact_sha'])
            else:
                raise ValueError('manual artifact_path missing')

            if not is_legacy and not allow_duplicate_retry:
                existing = self.find_same_account_attempt(canon_owner, sha)
                if existing is not None:
                    return {
                        'status': 'reused_existing',
                        'id': existing['id'],
                        'candidate_id': existing['candidate_id'],
                        'artifact_sha': sha,
                        'phase': existing['phase'],
                        'ref': existing.get('ref'),
                        'reused_existing': True,
                    }

            stored_artifact = str(src) if src is not None else str(artifact_path or '')
            if not is_legacy and item_type in ('csv', 'direct_zip') and src is not None and src.is_file():
                target = self.outbox / key / fname
                target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix='.stage-', dir=target.parent) as folder:
                    staged = Path(folder) / target.name
                    shutil.copyfile(src, staged)
                    if digest(staged) != sha:
                        raise ValueError('frozen submission file changed during capture')
                    staged.replace(target)
                stored_artifact = str(target)

            row = dict(
                id=key,
                candidate_id=str(candidate_id or key),
                account=acct,
                owner=canon_owner,
                competition=self.task.competition,
                round_id=self.task.round_id,
                action='manual',
                type=item_type,
                artifact_sha=sha,
                artifact_path=stored_artifact,
                filename=fname,
                message=str(message or f'hv-{key}'),
                created_at=float(seed.get('created_at') or now),
                phase=str(seed.get('phase') or 'queued'),
                phase_started_at=float(seed.get('phase_started_at') or now),
            )
            for extra_key in (
                'legacy_adopted', 'submit_attempted', 'reconcile_pending', 'ref',
                'dataset_ref', 'dataset_dir', 'dataset_id', 'dataset_confirmed',
                'create_dataset_attempts', 'create_dataset_attempted', 'create_dataset_write_unknown',
                'kernel_ref', 'kernel_dir', 'kernel_dir_sha', 'kernel_version', 'kernel_id',
                'push_kernel_attempts', 'push_kernel_attempted', 'sources',
                'public_score', 'scored_at', 'submission_status',
            ):
                if extra_key in seed and seed[extra_key] is not None:
                    row[extra_key] = seed[extra_key]
            write_object(path, row)
        return {'status': 'queued', 'id': key, 'candidate_id': row['candidate_id'], 'artifact_sha': sha}

    def _rows(self):
        return [read_object(path, 'Kaggle outbox item') for path in sorted(self.jobs.glob('*.json'))]

    def _approval(self, row):
        role = self.policy.accounts.get(row['account'])
        if role is None:
            raise PermissionError('account_outside_policy')
        if role == 'test':
            if row['action'] in ('mid', 'manual'):
                return
            if row['action'] == 'final' and self.allow_test_account_final:
                return
        if role == 'main' and self.allow_main_account_explicit_ack and row['action'] in ('mid', 'final', 'manual'):
            return
        if self.approvals and self.approvals.is_file():
            rows = read_object(self.approvals, 'round approval receipts').get('approvals', [])
            for receipt in rows:
                if not isinstance(receipt, dict) or any(receipt.get(field) != row[field] for field in
                        ('artifact_sha', 'competition', 'account', 'action', 'round_id')):
                    continue
                try:
                    if utc_epoch(receipt['expires_at']) > self.clock():
                        return
                except (ValueError, KeyError, OverflowError):
                    continue
        raise PermissionError('round_approval_required')

    def quota_status(self, account=None, *, claim_messages=None):
        name = account or self.policy.selected_account
        if name not in self.policy.accounts:
            raise PermissionError('account_outside_policy')
        raw = self.platform.call('quota', dict(account=name, competition=self.task.competition,
                                              reserve_final=self.policy.reserve_final, type=self.task.type,
                                              claim_messages=list(claim_messages or ())))
        quota = normalize_quota(raw, self.task.competition, name, self.policy.reserve_final)
        if claim_messages and quota['status'] == 'ready':
            quota['claim_days'] = raw.get('claim_days', {})
            uncounted = claim_messages.keys() - raw.get('counted_messages', ())
            # None marks an unresolved earlier ledger. A dated charge before
            # today settles it without spending another slot today.
            today = self._utc_day()
            for msg, charged in quota['claim_days'].items():
                if claim_messages[msg] is None and charged < today:
                    uncounted.discard(msg)
            if any(claim_messages[msg] or msg in quota['claim_days'] for msg in uncounted):
                # A receipt seen by reconcile disappeared from this quota snapshot.
                quota.update(status='quota_unavailable', remaining_today=None)
            quota['pending'] = len(uncounted)
        return quota

    def _utc_day(self):
        return datetime.fromtimestamp(self.clock(), timezone.utc).date().isoformat()

    def _check_write(self, row, *, claim_messages=None, reserve_override=None, ledgers=None):
        self._ensure_writes_allowed()
        if self.clock() >= self.submission_end:
            raise PermissionError('submission_deadline_elapsed')
        self._approval(row)
        self._verify_frozen(row)
        quota = self.quota_status(row['account'], claim_messages=claim_messages)
        if ledgers and quota.get('claim_days'):
            for ledger, records in ledgers.items():
                changed = False
                for claim in records.values():
                    if isinstance(claim, dict) and not claim.get('charged_day'):
                        charged = quota['claim_days'].get(claim['message'])
                        if charged:
                            claim['charged_day'] = charged
                            changed = True
                if changed:
                    write_object(ledger, records)
        if quota['status'] != 'ready':
            raise PermissionError(quota['status'])
        if quota.get('is_kernels_only', row['type'] == 'type_c') != (row['type'] == 'type_c'):
            raise PermissionError('competition_type_does_not_match_platform')
        if reserve_override is not None:
            reserve = int(reserve_override)
        else:
            reserve = self.policy.reserve_final if row['action'] == 'mid' else 0
        if quota['remaining_today'] - quota.get('pending', 0) <= reserve:
            raise PermissionError('submission_quota_or_final_reserve')

    def _verify_frozen(self, row):
        if row.get('legacy_adopted') and row['type'] == 'type_c':
            try:
                self._verify_artifacts(row)
            except (PlatformRejected, OSError, ValueError) as error:
                raise PermissionError('legacy_stage_manual_review_required') from error
            return
        self._verify_artifacts(row)

    def _verify_artifacts(self, row):
        artifact = Path(row['artifact_path']) if row.get('artifact_path') else None
        if row.get('legacy_adopted') and row['type'] != 'type_c' and (artifact is None or not artifact.exists()):
            return
        if artifact is None or not artifact.exists() or (digest(artifact) if row['type'] in ('csv', 'direct_zip') else artifact_hash(artifact)) != row['artifact_sha']:
            raise PlatformRejected('frozen_delivery_changed')
        for name in ('dataset_dir', 'kernel_dir'):
            if row.get(name):
                expected_sha = row.get(name + '_sha')
                if not expected_sha:
                    if row.get('phase') == 'queued':
                        continue
                    raise PlatformRejected('staged_delivery_sha_missing')
                if artifact_hash(Path(row[name])) != expected_sha:
                    raise PlatformRejected('staged_delivery_changed')

    def _phase(self, row, phase, **fields):
        row.update(phase=phase, phase_started_at=self.clock(), **fields)
        row.pop('blocked_reason', None)
        row.pop('create_dataset_next_retry_at', None)
        row.pop('push_kernel_next_retry_at', None)
        if phase != 'failed':
            row.pop('last_poll_error', None)
            row.pop('last_poll_error_detail', None)
        if phase != 'stalled_timeout':
            row.pop('reconcile_phase', None)
        if phase in ('score_wait', 'scored', 'failed'):
            row.pop('reconcile_pending', None)

    _attempt_count = staticmethod(_attempt_count)

    @staticmethod
    def _retry_delay(attempts, base_sec):
        return float(base_sec) * (2 ** max(0, attempts - 1))

    def _stage_timed_out(self, row, stage):
        return self.clock() - row['phase_started_at'] >= self.timeouts[stage]

    def _write_payload(self, row, operation):
        remaining = max(5.0, self.submission_end - self.clock())
        payload = {**row, '_write_timeout_sec': remaining}
        if operation == 'submit':
            payload['_submit_timeout_sec'] = remaining
        return payload

    def _track_op(self, operation, payload, call):
        timeout_fn = getattr(self.platform, '_timeout_for', None)
        if callable(timeout_fn):
            est = float(timeout_fn(operation, payload))
            self.active_op_deadline = self.clock() + est
        try:
            return call()
        finally:
            self.active_op_deadline = None

    def _call_tracked(self, operation, payload):
        return self._track_op(operation, payload, lambda: self.platform.call(operation, payload))

    def _stage_tracked(self, row):
        payload = self._write_payload(row, 'stage')
        lp_path = self.run / 'LAUNCH_POLICY.json'
        if lp_path.is_file():
            try:
                lp_doc = read_object(lp_path, 'launch policy')
            except ValueError:
                lp_doc = {}
            payload['require_baseline_sources'] = bool(lp_doc.get('type_c_require_baseline_sources', True))
        return self._track_op('stage', payload, lambda: dict(self.platform.stage(payload, self.binding)))

    def _record_write_failure(self, row, *, attempts, max_attempts, base_sec, error_key, retry_key,
                              error_text, poll_error=True):
        row[error_key] = error_text
        if poll_error:
            row['last_poll_error'] = 'platform_or_storage_unavailable'
            row['last_poll_error_detail'] = error_text
        else:
            row.pop('last_poll_error', None)
            row.pop('last_poll_error_detail', None)
        if attempts < max_attempts:
            row[retry_key] = self.clock() + self._retry_delay(attempts, base_sec)
        else:
            # Keep a confirmation grace floor so post-timeout invisibility does not fail prematurely.
            row[retry_key] = self.clock() + float(base_sec)

    def _mutate(self, path, row, operation, *, max_attempts=1, base_sec=None, stage=None):
        marker = operation + '_attempted'
        count_key = operation + '_attempts'
        attempts = self._attempt_count(row, count_key, marker)
        if attempts >= max_attempts:
            raise RuntimeError('platform write already attempted')
        self._check_write(row)
        if self.clock() >= self.submission_end:
            raise PermissionError('submission_deadline_elapsed')
        if stage and self._stage_timed_out(row, stage):
            self._phase(row, 'stalled_timeout', reconcile_phase=stage)
            raise _StageTimedOut
        prior_write_unknown = (not dataset_upload_not_started(row)) if operation == 'create_dataset' else False
        now = self.clock()
        next_attempt = attempts + 1
        row[marker] = now
        row[count_key] = next_attempt
        if base_sec is not None:
            delay = self._retry_delay(next_attempt, base_sec) if next_attempt < max_attempts else float(base_sec)
            row[operation + '_next_retry_at'] = now + delay
        else:
            row.pop(operation + '_next_retry_at', None)
        row.pop('blocked_reason', None)
        if operation == 'create_dataset':
            row.pop('last_create_dataset_error', None)
            row['create_dataset_write_unknown'] = True
        write_object(path, row)
        payload = self._write_payload(row, operation)
        if operation == 'create_dataset':
            payload['allow_precheck_403_absent'] = not prior_write_unknown
        try:
            return self._call_tracked(operation, payload)
        except PlatformUnavailable as error:
            if operation == 'create_dataset' and getattr(error, 'precheck_only', False) and not prior_write_unknown:
                row['create_dataset_write_unknown'] = False
            raise

    def _attempt_create_dataset(self, path, row, *, next_attempt):
        try:
            create_res = self._mutate(
                path,
                row,
                'create_dataset',
                max_attempts=MAX_CREATE_DATASET_ATTEMPTS,
                base_sec=CREATE_DATASET_RETRY_BASE_SEC,
                stage='dataset_wait',
            )
        except _StageTimedOut:
            return False
        except PermissionError:
            raise
        except (PlatformUnavailable, OSError, TimeoutError) as error:
            self._record_write_failure(
                row,
                attempts=next_attempt,
                max_attempts=MAX_CREATE_DATASET_ATTEMPTS,
                base_sec=CREATE_DATASET_RETRY_BASE_SEC,
                error_key='last_create_dataset_error',
                retry_key='create_dataset_next_retry_at',
                error_text=f'{type(error).__name__}: {error}',
            )
            return False
        row['dataset_confirmed'] = self.clock()
        row.pop('create_dataset_write_unknown', None)
        if isinstance(create_res, dict) and create_res.get('dataset_id'):
            row['dataset_id'] = create_res['dataset_id']
        row.pop('last_create_dataset_error', None)
        row.pop('create_dataset_next_retry_at', None)
        write_object(path, row)
        return True

    def _attempt_push_kernel(self, path, row, *, next_attempt, clear_poll_error=False):
        try:
            push_result = self._mutate(
                path,
                row,
                'push_kernel',
                max_attempts=MAX_PUSH_KERNEL_ATTEMPTS,
                base_sec=PUSH_KERNEL_RETRY_BASE_SEC,
                stage='kernel_wait',
            )
        except _StageTimedOut:
            return False
        except PermissionError:
            raise
        except (PlatformUnavailable, OSError, TimeoutError) as error:
            self._record_write_failure(
                row,
                attempts=next_attempt,
                max_attempts=MAX_PUSH_KERNEL_ATTEMPTS,
                base_sec=PUSH_KERNEL_RETRY_BASE_SEC,
                error_key='last_push_error',
                retry_key='push_kernel_next_retry_at',
                error_text=f'{type(error).__name__}: {error}',
            )
            return False
        if isinstance(push_result, dict) and push_result.get('kernel_id'):
            row['kernel_id'] = push_result['kernel_id']
        pushed_version = push_result.get('version') if isinstance(push_result, dict) else None
        if type(pushed_version) is int and pushed_version > 0:
            row['kernel_version'] = pushed_version
            row.pop('last_push_error', None)
            row.pop('push_kernel_next_retry_at', None)
            if clear_poll_error:
                row.pop('last_poll_error', None)
                row.pop('last_poll_error_detail', None)
            write_object(path, row)
            return True
        self._record_write_failure(
            row,
            attempts=next_attempt,
            max_attempts=MAX_PUSH_KERNEL_ATTEMPTS,
            base_sec=PUSH_KERNEL_RETRY_BASE_SEC,
            error_key='last_push_error',
            retry_key='push_kernel_next_retry_at',
            error_text='push_kernel_returned_no_version',
            poll_error=False,
        )
        return False

    def _handle_dataset_wait(self, path, row, *, stalled, readonly=False):
        attempts = self._attempt_count(row, 'create_dataset_attempts', 'create_dataset_attempted')
        just_created = False
        if attempts == 0:
            if stalled:
                self._phase(row, 'failed', failure='dataset_wait_stalled_before_create')
                return
            if readonly:
                return
            if not self._attempt_create_dataset(path, row, next_attempt=1):
                return
            attempts = 1
            just_created = True

        result = self.platform.call('dataset_status', row)
        status = result['status']
        if isinstance(result, dict) and result.get('dataset_id'):
            row['dataset_id'] = result['dataset_id']
        if status == 'failed':
            raise PlatformRejected('dataset_failed')
        if status == 'ready':
            row['dataset_confirmed'] = row.get('dataset_confirmed') or self.clock()
            row.pop('create_dataset_write_unknown', None)
            row.pop('last_create_dataset_error', None)
            row.pop('create_dataset_next_retry_at', None)
            if stalled:
                self._phase(row, 'failed', failure='dataset_wait_stalled_before_kernel_push')
                return
            self._phase(row, 'kernel_wait')
            return
        if status == 'pending':
            if not row.get('dataset_confirmed'):
                row['dataset_confirmed'] = self.clock()
            row.pop('create_dataset_write_unknown', None)
            row.pop('last_create_dataset_error', None)
            row.pop('create_dataset_next_retry_at', None)
            row.pop('last_poll_error', None)
            row.pop('last_poll_error_detail', None)
            write_object(path, row)
            return
        if status != 'absent':
            return
        if row.get('dataset_confirmed'):
            # Positive evidence already confirmed creation; do not overwrite with negative probe or recreate.
            return

        row.pop('last_poll_error', None)
        row.pop('last_poll_error_detail', None)
        probe_reason = str(result.get('reason') or 'dataset_not_found')
        if stalled:
            last_err = row.get('last_create_dataset_error') or probe_reason
            self._phase(
                row,
                'failed',
                failure='dataset_wait_stalled_absent',
                failure_detail=f'attempts={attempts}; remote={probe_reason}; last_error={last_err}',
            )
            return
        if just_created:
            row['last_create_dataset_error'] = probe_reason
            if attempts < MAX_CREATE_DATASET_ATTEMPTS:
                row['create_dataset_next_retry_at'] = self.clock() + self._retry_delay(
                    attempts, CREATE_DATASET_RETRY_BASE_SEC
                )
            return
        next_retry_at = row.get('create_dataset_next_retry_at')
        if attempts >= MAX_CREATE_DATASET_ATTEMPTS:
            if type(next_retry_at) in (int, float) and self.clock() < next_retry_at:
                row['last_create_dataset_error'] = row.get('last_create_dataset_error') or probe_reason
                return
            last_err = row.get('last_create_dataset_error') or probe_reason
            self._phase(
                row,
                'failed',
                failure='dataset_create_exhausted',
                failure_detail=f'attempts={attempts}; remote={probe_reason}; last_error={last_err}',
            )
            return
        if readonly:
            return
        if type(next_retry_at) in (int, float) and self.clock() < next_retry_at:
            row['last_create_dataset_error'] = row.get('last_create_dataset_error') or probe_reason
            return
        self._attempt_create_dataset(path, row, next_attempt=attempts + 1)

    def _handle_kernel_wait(self, path, row, *, stalled, readonly=False):
        attempts = self._attempt_count(row, 'push_kernel_attempts', 'push_kernel_attempted')
        if attempts == 0:
            if stalled:
                self._phase(row, 'failed', failure='kernel_wait_stalled_before_push')
                return
            if readonly:
                return
            if not self._attempt_push_kernel(path, row, next_attempt=1):
                return
            attempts = 1

        result = self.platform.call('kernel_status', row)
        if isinstance(result, dict) and result.get('kernel_id'):
            row['kernel_id'] = result['kernel_id']
        status = result.get('status')
        version = result.get('version')
        if type(version) is int and version > 0:
            if row.setdefault('kernel_version', version) != version:
                raise PlatformRejected('platform_kernel_version_changed')
            row.pop('last_push_error', None)
            row.pop('push_kernel_next_retry_at', None)
            row.pop('last_poll_error', None)
            row.pop('last_poll_error_detail', None)
            write_object(path, row)
            if status == 'failed':
                raise PlatformRejected('kernel_failed')
            if status == 'ready' and result.get('filename') == row['filename']:
                if stalled:
                    self._phase(row, 'failed', failure='kernel_wait_stalled_before_submit')
                    return
                self._phase(row, 'submit')
            return

        if status not in ('absent', 'unversioned'):
            return
        if row.get('kernel_version'):
            return

        row.pop('last_poll_error', None)
        row.pop('last_poll_error_detail', None)
        probe_reason = str(result.get('reason') or (
            'kernel_draft_no_version' if status == 'unversioned' else 'kernel_not_found'
        ))
        if stalled:
            last_err = row.get('last_push_error') or probe_reason
            self._phase(
                row,
                'failed',
                failure='kernel_wait_stalled_no_version',
                failure_detail=f'attempts={attempts}; remote={probe_reason}; last_error={last_err}',
            )
            return
        next_retry_at = row.get('push_kernel_next_retry_at')
        if attempts >= MAX_PUSH_KERNEL_ATTEMPTS:
            if status == 'absent' and type(next_retry_at) in (int, float) and self.clock() < next_retry_at:
                row['last_push_error'] = row.get('last_push_error') or probe_reason
                return
            last_err = row.get('last_push_error') or probe_reason
            self._phase(
                row,
                'failed',
                failure='kernel_push_exhausted_no_version',
                failure_detail=f'attempts={attempts}; remote={probe_reason}; last_error={last_err}',
            )
            return
        if readonly:
            return
        if type(next_retry_at) in (int, float) and self.clock() < next_retry_at:
            row['last_push_error'] = row.get('last_push_error') or probe_reason
            return
        self._attempt_push_kernel(path, row, next_attempt=attempts + 1, clear_poll_error=True)

    def _tick(self, path, row, *, readonly=False):
        phase = row['phase']
        if phase in TERMINAL or row.get('blocked_reason') == 'legacy_stage_manual_review_required':
            return
        stalled = phase == 'stalled_timeout'
        if not stalled and self._stage_timed_out(row, phase):
            self._phase(row, 'stalled_timeout', reconcile_phase=phase)
            return
        if stalled:
            phase = row['reconcile_phase']
        if phase == 'queued':
            if stalled:
                self._phase(row, 'failed', failure='queued_stalled_before_upload')
                return
            if readonly or self.clock() >= self.submission_end:
                return
            self._ensure_writes_allowed()
            if row['type'] in ('csv', 'direct_zip'):
                self._phase(row, 'submit')
            else:
                self._approval(row)
                self._verify_frozen(row)
                needs_stage = (
                    not row.get('kernel_dir')
                    or not row.get('kernel_dir_sha')
                    or row.get('sources') is None
                    or (row.get('dataset_dir') and not row.get('dataset_dir_sha'))
                )
                if needs_stage:
                    staged = self._stage_tracked(row)
                    for name in ('dataset_dir', 'kernel_dir'):
                        if staged.get(name):
                            staged[name + '_sha'] = artifact_hash(Path(staged[name]))
                    row.update(staged)
                if self._call_tracked('visibility', self._write_payload(row, 'visibility')).get('status') != 'ready':
                    raise PlatformRejected('external_source_inaccessible')
                if self._stage_timed_out(row, 'queued'):
                    self._phase(row, 'stalled_timeout', reconcile_phase='queued')
                    return
                self._phase(row, 'dataset_wait' if row.get('dataset_ref') else 'kernel_wait')
        elif phase == 'dataset_wait':
            self._handle_dataset_wait(path, row, stalled=stalled, readonly=readonly)
        elif phase == 'kernel_wait':
            self._handle_kernel_wait(path, row, stalled=stalled, readonly=readonly)
        elif phase == 'submit':
            self._submit(path, row, readonly=stalled or readonly, stalled=stalled)
        elif phase == 'score_wait':
            self._score(row)

    def _reconcile_claims(self, account_file, claims, row, ledgers):
        """Under the owner/day lock, separate receipt identity from pending quota."""
        # Map today's operation messages to whether reconciliation has seen a receipt.
        visible = {}
        changed = False
        duplicate = None
        for key, claim in tuple(claims.items()):
            # Legacy entries carry only the operation message, never a content identity.
            legacy = isinstance(claim, str)
            message = claim if legacy else claim['message']
            if legacy or not claim.get('visible'):
                ref = self.platform.call('reconcile', {**row, 'message': message}).get('ref')
                visible[message] = bool(ref)
                if ref and not legacy:
                    claim.update(ref=str(ref), visible=True)
                    changed = True
            else:
                visible[message] = True
            if not legacy and claim['artifact_sha'] == row['artifact_sha'] and claim['type'] == row['type']:
                duplicate = key, claim
        if changed:
            write_object(account_file, claims)
        if duplicate:
            return visible, duplicate

        # A submit started yesterday may have reached Kaggle today. The
        # authenticated quota snapshot determines its actual UTC charge date.
        for previous in sorted(account_file.parent.glob('????-??-??.json'), reverse=True):
            if previous.name >= account_file.name:
                continue
            records = read_object(previous, 'daily Kaggle claims')
            for key, claim in records.items():
                if isinstance(claim, str):
                    visible[claim] = None
                    continue
                if claim.get('charged_day', account_file.stem) >= account_file.stem:
                    visible[claim['message']] = None
                    ledgers[previous] = records
                if claim['artifact_sha'] == row['artifact_sha'] and claim['type'] == row['type']:
                    if not claim.get('ref'):
                        claim['ref'] = self.platform.call('reconcile', {**row, 'message': claim['message']}).get('ref')
                    duplicate = key, claim
        return visible, duplicate

    def _submit(self, path, row, *, readonly=False, stalled=False):
        if row.get('submit_attempted'):
            existing = self.platform.call('reconcile', row)
            if existing.get('ref'):
                self._phase(row, 'score_wait', ref=str(existing['ref']))
            return
        if stalled:
            self._phase(row, 'failed', failure='submit_stalled_before_attempt')
            return
        if readonly:
            return
        self._approval(row)
        owner = self._canonical_account(row['account'], strict=True)
        row['owner'] = owner
        reused = self.find_same_account_attempt(
            row['account'],
            row['artifact_sha'],
            exclude_id=row['id'],
            ignore_unattempted_mid=(row.get('action') == 'final'),
        )
        if reused is not None:
            self._verify_frozen(row)
            if reused['phase'] == 'scored':
                self._phase(row, 'scored', **{key: reused[key] for key in ('ref', 'public_score', 'scored_at')},
                            reused_ref=True, reused_from_id=reused['id'])
                return
            if reused.get('ref'):
                self._phase(row, 'score_wait', ref=str(reused['ref']), reused_ref=True, reused_from_id=reused['id'])
                return
            # Another same-account attempt for identical bytes is still in-flight without a ref yet; do not double-upload.
            row['reused_from_id'] = reused['id']
            return
        failed_with_ref = self.find_failed_attempt_with_ref(
            row['account'], row['artifact_sha'], exclude_id=row['id']
        )
        if failed_with_ref is not None:
            self._phase(
                row,
                'failed',
                failure='duplicate_of_failed_submission_with_ref',
                failure_detail=(
                    f"existing_id={failed_with_ref['id']} ref={failed_with_ref.get('ref')} "
                    f"prior_failure={failed_with_ref.get('failure')}"
                ),
                reused_from_id=failed_with_ref['id'],
            )
            return
        self._prepare_account(row['competition'], owner)
        # Keep one writer per canonical owner even across UTC midnight.
        with locked(self.account_state / row['competition'] / owner / 'submit.lock'):
            self._submit_locked(path, row, owner)

    def _submit_locked(self, path, row, owner):
        while True:
            day = self._utc_day()
            account_file = self._account_file(row['competition'], owner, day)
            claims = read_object(account_file, 'daily Kaggle claims') if account_file.exists() else {}
            if self.is_unattempted_mid(row) and self._final_started(owner):
                self._sync_final_reserve(row['competition'], owner, clear=True)
                self._phase(row, 'failed', failure='superseded_by_final')
                return
            ledgers = {account_file: claims}
            visible, duplicate = self._reconcile_claims(account_file, claims, row, ledgers)
            if duplicate and duplicate[1].get('ref'):
                self._verify_frozen(row)
                self._phase(row, 'score_wait', ref=duplicate[1]['ref'], reused_ref=True, reused_from_id=duplicate[0])
                if row['action'] == 'final':
                    write_object(path, row)
                    self._sync_final_reserve(row['competition'], owner, clear=True)
                return
            if owner != row['account']:
                legacy_file = self._account_file(row['competition'], row['account'], day)
                if legacy_file.exists():
                    legacy_claims = read_object(legacy_file, 'daily Kaggle claims')
                    for key, message in tuple(legacy_claims.items()):
                        if key == row['id']:
                            continue
                        if isinstance(message, dict):
                            message = message['message']
                        visible[message] = bool(self.platform.call('reconcile', {**row, 'message': message}).get('ref'))
            shared_reserve = self._sync_final_reserve(
                row['competition'],
                owner,
                register=(row['action'] == 'mid' and self.policy.reserve_final > 0),
            )
            effective_reserve = 0 if row['action'] == 'final' else max(int(self.policy.reserve_final or 0), shared_reserve)
            try:
                self._check_write(row, claim_messages=visible, reserve_override=effective_reserve, ledgers=ledgers)
            except PermissionError:
                if day != self._utc_day():
                    continue
                raise
            if duplicate:
                row['reused_from_id'] = duplicate[0]
                raise PermissionError('same_artifact_pending_reconciliation')
            if row['type'] == 'type_c':
                result = self.platform.call('kernel_status', row)
                version = result.get('version')
                status = result.get('status')
                if type(version) is int and version > 0 and version != row['kernel_version']:
                    raise PlatformRejected('platform_kernel_version_changed')
                if status == 'failed':
                    raise PlatformRejected('kernel_failed')
                if status == 'ready':
                    if result.get('filename') != row['filename']:
                        raise PlatformRejected('specific_kernel_output_unavailable')
                else:
                    raise PlatformUnavailable('kernel_output_not_ready_for_submit')
            self._approval(row)
            if self.clock() >= self.submission_end:
                raise PermissionError('submission_deadline_elapsed')
            if self._stage_timed_out(row, 'submit'):
                self._phase(row, 'stalled_timeout', reconcile_phase='submit')
                return
            attempted = self.clock()
            if datetime.fromtimestamp(attempted, timezone.utc).date().isoformat() != day:
                continue
            claims[row['id']] = {k: row[k] for k in ('message', 'artifact_sha', 'type')}
            write_object(account_file, claims)
            row['submit_attempted'] = attempted
            write_object(path, row)
            if row['action'] == 'final':
                self._sync_final_reserve(row['competition'], owner, clear=True)
            # The reserve lock can itself have blocked across midnight. No
            # transport call has started, so undo only this local preparation.
            if day != self._utc_day():
                row.pop('submit_attempted')
                write_object(path, row)
                del claims[row['id']]
                write_object(account_file, claims)
                continue
            submit_payload = self._write_payload(row, 'submit')
            result = self._call_tracked('submit', submit_payload)
            if result.get('status') == 'failed_pre_create' or result.get('pre_create_failed') is True:
                claims.pop(row['id'], None)
                write_object(account_file, claims)
                row.pop('submit_attempted', None)
                self._phase(
                    row,
                    'failed',
                    failure=str(result.get('reason') or 'failed_pre_create'),
                    failed_pre_create=True,
                )
                return
            if result.get('ref'):
                claims[row['id']]['ref'] = str(result['ref'])
                write_object(account_file, claims)
                self._phase(row, 'score_wait', ref=str(result['ref']))
            else:
                row['reconcile_pending'] = True
            return

    def _score(self, row):
        result = self.platform.call('score', row)
        if str(result.get('ref')) != row['ref']:
            return
        if result.get('raw_status'):
            row['submission_status'] = str(result['raw_status'])
        if result.get('status') == 'failed':
            err_desc = str(result.get('error_description') or '').strip()
            raise PlatformRejected('scoring_failed', public_detail=err_desc or None)
        if result.get('status') == 'scored':
            score = result.get('public_score')
            if type(score) not in (float, int) or not isfinite(score):
                raise PlatformRejected('platform_score_not_finite')
            self._phase(row, 'scored', public_score=score, scored_at=self.clock())

    def _target_paths(self, item_id=None):
        if item_id is None:
            return sorted(self.jobs.glob('*.json'))
        path = self.jobs / f'{identifier(item_id)}.json'
        return [path] if path.is_file() else []

    def tick(self, *, readonly=False, item_id=None):
        effective_readonly = bool(readonly) or (callable(self.write_blocked) and bool(self.write_blocked()))
        # The active consumer ticks before the first intent. Construction and
        # reconciliation also serve query-only callers and must not reserve.
        if (not effective_readonly and not self._reserve_initialized and self.enable_final_confirm
                and self.policy.reserve_final > 0
                and self.clock() < self.submission_end and not (self.host / 'FINAL_SELECTION_RECEIPT.json').exists()):
            account = self.policy.selected_account
            role = self.policy.accounts[account]
            if ((role == 'test' and self.allow_test_account_final)
                    or (role == 'main' and self.allow_main_account_explicit_ack)):
                owner = self._canonical_account(account, strict=True)
                self._prepare_account(self.task.competition, owner)
                self._sync_final_reserve(self.task.competition, owner, register=True)
                self._reserve_initialized = True
        for path in self._target_paths(item_id):
            with locked(path.with_suffix('.lock')):
                row = read_object(path, 'Kaggle outbox item')
                before = row.copy()
                try:
                    self._tick(path, row, readonly=effective_readonly)
                except PermissionError as error:
                    row['blocked_reason'] = str(error)
                except PlatformRejected as error:
                    detail = error.public_detail or f'{type(error).__name__}: {error}'
                    self._phase(row, 'failed', failure=str(error), failure_detail=detail)
                except (PlatformUnavailable, OSError, TimeoutError) as error:
                    row['last_poll_error'] = 'platform_or_storage_unavailable'
                    row['last_poll_error_detail'] = f'{type(error).__name__}: {error}'
                except (KeyError, TypeError, ValueError) as error:
                    self._phase(row, 'failed', failure='invalid_delivery_or_platform_response',
                                failure_detail=f'{type(error).__name__}: {error}')
                if row != before:
                    write_object(path, row)
        self._publish_host_state()

    def reconcile_only(self, *, item_id=None):
        """Read previously attempted submissions after the platform write window."""
        for path in self._target_paths(item_id):
            with locked(path.with_suffix('.lock')):
                row = read_object(path, 'Kaggle outbox item')
                if row['phase'] in TERMINAL or not row.get('submit_attempted'):
                    continue
                before = row.copy()
                try:
                    if not row.get('ref'):
                        self._submit(path, row, readonly=True)
                    if row.get('ref'):
                        self._score(row)
                except PlatformRejected as error:
                    detail = error.public_detail or f'{type(error).__name__}: {error}'
                    self._phase(row, 'failed', failure=str(error), failure_detail=detail)
                except (PlatformUnavailable, OSError, TimeoutError) as error:
                    row['last_poll_error'] = 'platform_or_storage_unavailable'
                    row['last_poll_error_detail'] = f'{type(error).__name__}: {error}'
                if before != row:
                    write_object(path, row)
        self._publish_host_state()

    def release_pending_upload(self, item_id):
        """Unbind a pending unconfirmed upload ONLY with same-operation platform proof of absence and unconsumed quota.

        Enforces HOST_CONTRACT.md: empty/unmatched/in-flight/truncated/unknown status, transport failure,
        confirmed ref, consumed or unknown quota, or missing/mismatched proof provenance must never
        release the binding and must never trigger a resend.
        """
        key = identifier(item_id)
        path = self.jobs / f'{key}.json'
        if not path.is_file():
            raise ValueError('unknown_outbox_item')
        with locked(path.with_suffix('.lock')):
            row = read_object(path, 'Kaggle outbox item')
            if row['phase'] in TERMINAL or row.get('ref') or not row.get('submit_attempted') or not row.get('message'):
                raise ValueError('only_unconfirmed_pending_upload_can_be_released')
            owner = str(row.get('owner') or self._canonical_account(row['account'], strict=False) or row['account']).strip().lower()
            attempted_ts = float(row['submit_attempted'])
            days = list(dict.fromkeys((
                datetime.fromtimestamp(attempted_ts, timezone.utc).date().isoformat(),
                datetime.fromtimestamp(self.clock(), timezone.utc).date().isoformat(),
            )))
            primary_account_file = self._account_file(row['competition'], owner, days[0])
            with locked(primary_account_file.parent / 'submit.lock'):
                result = self.platform.call('reconcile', row)
                if not isinstance(result, dict):
                    raise ValueError('platform_reconcile_response_invalid')
                if result.get('ref'):
                    row.pop('reconcile_pending', None)
                    self._phase(row, 'score_wait', ref=str(result['ref']))
                    write_object(path, row)
                    if self.enable_final_confirm:
                        write_object(self.host / 'PUBLIC_LB.json', self.public_results())
                    raise ValueError('pending_upload_already_confirmed_on_platform')
                if result.get('status') != 'absent':
                    raise ValueError('platform_must_confirm_absent_before_release')
                if result.get('quota_consumed') is True:
                    raise ValueError('pending_upload_quota_already_consumed')
                if result.get('quota_consumed') is not False:
                    raise ValueError('platform_must_confirm_quota_unconsumed_before_release')
                proof_source = result.get('proof_source')
                if not isinstance(proof_source, str) or not proof_source.strip():
                    raise ValueError('platform_absence_proof_source_required')
                if (
                    result.get('message') != row['message']
                    or result.get('competition') != row['competition']
                    or result.get('account') not in {row['account'], owner}
                ):
                    raise ValueError('platform_absence_proof_mismatch')
                def _drop_claim(acc_file):
                    claims = read_object(acc_file, 'daily Kaggle claims')
                    if claims.pop(row['id'], None) is not None:
                        write_object(acc_file, claims)

                claim_owners = list(dict.fromkeys((owner, row['account'])))
                for c_owner in claim_owners:
                    for day in days:
                        acc_file = self._account_file(row['competition'], c_owner, day)
                        if not acc_file.exists():
                            continue
                        _drop_claim(acc_file)
                row.pop('reconcile_pending', None)
                row.pop('submit_attempted', None)
                self._phase(
                    row,
                    'failed',
                    failure='pending_upload_released',
                    upload_binding_released=True,
                    release_proof_source=proof_source.strip(),
                    released_at=self.clock(),
                )
                write_object(path, row)
        if self.enable_final_confirm:
            write_object(self.host / 'PUBLIC_LB.json', self.public_results())
        return {
            'status': 'released',
            'id': row['id'],
            'candidate_id': row['candidate_id'],
            'account': row['account'],
            'proof_source': proof_source.strip(),
        }

    def submission_status(self, candidate_id=None):
        rows = self._rows()
        fields = ('id', 'candidate_id', 'account', 'action', 'artifact_sha', 'phase', 'phase_started_at',
                  'ref', 'public_score', 'scored_at', 'blocked_reason', 'failure', 'failure_detail',
                  'last_poll_error', 'last_poll_error_detail', 'reconcile_phase',
                  'kernel_version', 'kernel_id', 'dataset_id', 'dataset_confirmed',
                  'push_kernel_attempts', 'last_push_error', 'push_kernel_next_retry_at',
                  'create_dataset_attempts', 'last_create_dataset_error', 'create_dataset_next_retry_at',
                  'create_dataset_write_unknown',
                  'submit_attempted', 'reused_ref', 'reused_from_id', 'failed_pre_create',
                  'reconcile_pending', 'upload_binding_released')
        return {'items': [{key: row[key] for key in fields if key in row} for row in rows
                          if candidate_id is None or row['candidate_id'] == candidate_id]}

    def public_results(self):
        result = {}
        direction = DIRECTIONS[self.task.direction]
        for row in self._rows():
            value = result.setdefault(row['candidate_id'], {'public_lb_pending': [], 'public_lb_verified': None})
            if row['phase'] == 'scored':
                verified = dict(score=row['public_score'], ref=row['ref'], account=row['account'],
                                artifact_sha=row['artifact_sha'], observed_at=row['scored_at'])
                old = value['public_lb_verified']
                if not old or direction * verified['score'] > direction * old['score']:
                    value['public_lb_verified'] = verified
            elif row['phase'] != 'failed':
                value['public_lb_pending'].append(dict(id=row['id'], ref=row.get('ref'), phase=row['phase']))
        return result

    def confirm_final(self):
        path = self.host / 'FINAL_SELECTION_RECEIPT.json'
        if not path.is_file():
            return
        seal = read_object(path, 'local final selection')
        seats = seal['refs']
        seat_shas = seal.get('artifact_sha256s') or {}
        sha_to_seats = {}
        for cid in seats:
            sha = seat_shas.get(cid)
            if sha:
                sha_to_seats.setdefault(sha, []).append(cid)
        receipt_path = self.host / 'PLATFORM_FINAL_CONFIRMATION.json'
        previous = read_object(receipt_path, 'platform confirmation')['accounts'] if receipt_path.is_file() else []
        rows = self._rows()
        accounts = []
        for name in self.policy.accounts:
            candidates = [
                row for row in rows
                if row['account'] == name and row['phase'] == 'scored'
                and (row['candidate_id'] in seats or row.get('artifact_sha') in sha_to_seats)
            ]
            if not candidates and name != self.policy.selected_account:
                continue
            confirmed, observations = set(), []
            selection = {}
            if candidates:
                try:
                    selection = self.platform.call('selection', {'account': name, 'competition': self.task.competition})
                except (PlatformUnavailable, PlatformRejected, OSError, ValueError):
                    selection = {}
                for row in candidates:
                    if row['ref'] in selection.get('confirmed_refs', []) and row['ref'] not in confirmed:
                        confirmed.add(row['ref'])
                        matched_cid = row['candidate_id'] if row['candidate_id'] in seats else sha_to_seats[row['artifact_sha']][0]
                        observations.append(dict(ref=row['ref'], candidate_id=matched_cid,
                                                 public_score=row['public_score'], observed_scored_at=row['scored_at'],
                                                 confirmed_at=selection['confirmed_at'], evidence=selection['evidence']))
            if 'confirmed_refs' not in selection:
                known = {row['ref'] for row in candidates}
                prior = next((record for record in previous if record['account'] == name), {})
                observations = [row for row in prior.get('observations', []) if row['ref'] in known]
                confirmed.update(row['ref'] for row in observations)
            missing = [cid for cid in seats if not any(row['candidate_id'] == cid for row in observations)]
            accounts.append(dict(account=name, confirmed_refs=sorted(confirmed), unconfirmed_seats=missing,
                                 observations=observations, status='unconfirmed' if missing else 'confirmed'))
        write_object(receipt_path,
                     dict(competition=self.task.competition, accounts=accounts))
