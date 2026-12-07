"""Freeze Kaggle deliveries and reconcile a durable GPU16 submission outbox."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import shutil
import tempfile
import time

from gen2_harness.contracts import artifact_hash, digest, local_path, stored_path, verify_delivery

from ._host import identifier, locked, read_object, write_object
from .kaggle_task import DIRECTIONS, utc_epoch

STAGES = {'queued': 3600, 'dataset_wait': 7200, 'kernel_wait': 39600, 'submit': 3600, 'score_wait': 21600}
TERMINAL = {'scored', 'failed'}


class PlatformRejected(ValueError):
    """A platform or trusted delivery check returned a definitive rejection."""


class PlatformUnavailable(RuntimeError):
    """An operation did not complete with an authoritative result."""


def normalize_quota(raw, competition, account, reserve_final):
    account = account.lower()
    view = {'competition': competition, 'account_name': account, 'selected_account': account,
            'reserve_final': reserve_final, 'source': raw.get('source'),
            'submissions_disabled': raw.get('submissions_disabled') is True,
            'status': 'quota_unavailable', 'remaining_today': 0}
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


class KaggleBridge:
    def __init__(self, run, binding, platform, *, approvals=None, account_state=None, clock=time.time,
                 allow_test_account_final=False, research_end=None, submission_end=None):
        self.run = Path(run).resolve()
        self.host = self.run / 'host'
        self.binding, self.task, self.platform = binding, binding.task, platform
        self.policy, self.clock = self.task.accounts, clock
        self.allow_test_account_final = bool(allow_test_account_final)
        self.research_end = (
            min(self.task.research_end, float(research_end))
            if research_end is not None else self.task.research_end
        )
        self.submission_end = (
            min(self.task.submission_end, float(submission_end))
            if submission_end is not None else self.task.submission_end
        )
        self.outbox = self.run / 'kaggle-outbox'
        self.jobs = self.outbox / 'items'
        self.jobs.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.host.mkdir(mode=0o700, exist_ok=True)
        self.approvals = Path(approvals) if approvals else None
        self.account_state = Path(account_state or self.outbox / 'accounts')
        self.timeouts = {**STAGES, **(self.task.timeouts or {})}
        if self.timeouts.keys() != STAGES.keys() or any(type(x) not in (int, float) or not isfinite(x) or x <= 0
                                                       for x in self.timeouts.values()):
            raise ValueError('invalid Kaggle stage timeouts')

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

    def find_same_account_attempt(self, account, artifact_sha, *, exclude_id=None):
        """Find an existing non-failed same-account submission (mid or final) for identical content bytes."""
        acct = str(account).lower()
        matches = [
            other for other in self._rows()
            if other['id'] != exclude_id
            and other['account'] == acct
            and other['competition'] == self.task.competition
            and other['artifact_sha'] == artifact_sha
            and other['phase'] != 'failed'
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
        matches.sort(key=lambda r: (rank.get(r['phase'], 9), r.get('created_at', 0.0)))
        return matches[0]

    def enqueue(self, candidate_id, submission_kind, identity, prediction_ref=None, *, account=None):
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
            existing = self.find_same_account_attempt(account, sha)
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
                return {'status': 'already_queued', 'id': delivery_id, 'candidate_id': candidate, 'artifact_sha': sha}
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
            row = dict(id=delivery_id, candidate_id=candidate, account=account, competition=self.task.competition,
                       round_id=self.task.round_id, action=submission_kind, type=self.task.type,
                       artifact_sha=sha, artifact_path=str(source), filename=self.task.submission_filename,
                       message=f'gen2-{delivery_id}', created_at=now, phase='queued', phase_started_at=now)
            write_object(path, row)
        return {'status': 'queued', 'id': delivery_id, 'candidate_id': candidate, 'artifact_sha': sha}

    def _rows(self):
        return [read_object(path, 'Kaggle outbox item') for path in sorted(self.jobs.glob('*.json'))]

    def _approval(self, row):
        role = self.policy.accounts[row['account']]
        if role == 'test':
            if row['action'] == 'mid':
                return
            if row['action'] == 'final' and self.allow_test_account_final:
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

    def quota_status(self, account=None):
        name = account or self.policy.selected_account
        if name not in self.policy.accounts:
            raise PermissionError('account_outside_policy')
        raw = self.platform.call('quota', dict(account=name, competition=self.task.competition,
                                              reserve_final=self.policy.reserve_final, type=self.task.type))
        return normalize_quota(raw, self.task.competition, name, self.policy.reserve_final)

    def _check_write(self, row, *, pending=0):
        if self.clock() >= self.submission_end:
            raise PermissionError('submission_deadline_elapsed')
        self._approval(row)
        self._verify_frozen(row)
        quota = self.quota_status(row['account'])
        if quota['status'] != 'ready':
            raise PermissionError(quota['status'])
        if quota.get('is_kernels_only', row['type'] == 'type_c') != (row['type'] == 'type_c'):
            raise PermissionError('competition_type_does_not_match_platform')
        reserve = self.policy.reserve_final if row['action'] == 'mid' else 0
        if quota['remaining_today'] - pending <= reserve:
            raise PermissionError('submission_quota_or_final_reserve')

    def _verify_frozen(self, row):
        artifact = Path(row['artifact_path'])
        if (digest(artifact) if row['type'] in ('csv', 'direct_zip') else artifact_hash(artifact)) != row['artifact_sha']:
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
        if phase != 'failed':
            row.pop('last_poll_error', None)
            row.pop('last_poll_error_detail', None)
        if phase != 'stalled_timeout':
            row.pop('reconcile_phase', None)
        if phase in ('score_wait', 'scored', 'failed'):
            row.pop('reconcile_pending', None)

    def _mutate(self, path, row, operation):
        marker = operation + '_attempted'
        if row.get(marker):
            raise RuntimeError('platform write already attempted')
        self._check_write(row)
        row[marker] = self.clock()
        write_object(path, row)
        return self.platform.call(operation, row)

    def _tick(self, path, row):
        phase = row['phase']
        if phase in TERMINAL:
            return
        stalled = phase == 'stalled_timeout'
        if not stalled and self.clock() - row['phase_started_at'] >= self.timeouts[phase]:
            self._phase(row, 'stalled_timeout', reconcile_phase=phase)
            return
        if stalled:
            phase = row['reconcile_phase']
        if phase == 'queued':
            if stalled or self.clock() >= self.submission_end:
                return
            if row['type'] in ('csv', 'direct_zip'):
                self._phase(row, 'submit')
            else:
                self._approval(row)
                self._verify_frozen(row)
                needs_stage = (
                    not row.get('kernel_dir')
                    or not row.get('kernel_dir_sha')
                    or not row.get('sources')
                    or (row.get('dataset_dir') and not row.get('dataset_dir_sha'))
                )
                if needs_stage:
                    staged = dict(self.platform.stage(row, self.binding))
                    for name in ('dataset_dir', 'kernel_dir'):
                        if staged.get(name):
                            staged[name + '_sha'] = artifact_hash(Path(staged[name]))
                    row.update(staged)
                if self.platform.call('visibility', row).get('status') != 'ready':
                    raise PlatformRejected('external_source_inaccessible')
                self._phase(row, 'dataset_wait' if row.get('dataset_ref') else 'kernel_wait')
        elif phase == 'dataset_wait':
            if not row.get('create_dataset_attempted') and not stalled:
                self._mutate(path, row, 'create_dataset')
            if row.get('create_dataset_attempted'):
                result = self.platform.call('dataset_status', row)
                if result['status'] == 'failed':
                    raise PlatformRejected('dataset_failed')
                if result['status'] == 'ready':
                    self._phase(row, 'kernel_wait')
        elif phase == 'kernel_wait':
            if not row.get('push_kernel_attempted') and not stalled:
                result = self._mutate(path, row, 'push_kernel')
                if type(result.get('version')) is int and result['version'] > 0:
                    row['kernel_version'] = result['version']
                    write_object(path, row)
            if row.get('push_kernel_attempted'):
                result = self.platform.call('kernel_status', row)
                version = result.get('version')
                if type(version) is not int or version <= 0:
                    return
                if row.setdefault('kernel_version', version) != version:
                    raise PlatformRejected('platform_kernel_version_changed')
                if result['status'] == 'failed':
                    raise PlatformRejected('kernel_failed')
                if result['status'] == 'ready' and result.get('filename') == row['filename']:
                    self._phase(row, 'submit')
        elif phase == 'submit':
            self._submit(path, row, readonly=stalled)
        elif phase == 'score_wait':
            self._score(row)

    def _submit(self, path, row, *, readonly=False):
        if row.get('submit_attempted'):
            existing = self.platform.call('reconcile', row)
            if existing.get('ref'):
                self._phase(row, 'score_wait', ref=str(existing['ref']))
            return
        if readonly:
            return
        reused = self.find_same_account_attempt(row['account'], row['artifact_sha'], exclude_id=row['id'])
        if reused is not None:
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
        day = datetime.fromtimestamp(self.clock(), timezone.utc).date().isoformat()
        account_file = self.account_state / row['competition'] / row['account'] / f'{day}.json'
        with locked(account_file.with_suffix('.lock')):
            claims = read_object(account_file, 'daily Kaggle claims') if account_file.exists() else {}
            for key, message in tuple(claims.items()):
                if self.platform.call('reconcile', {**row, 'message': message}).get('ref'):
                    del claims[key]
            self._check_write(row, pending=len(claims.keys() - {row['id']}))
            if row['type'] == 'type_c':
                result = self.platform.call('kernel_status', row)
                if (result.get('version'), result.get('status'), result.get('filename')) != (
                        row['kernel_version'], 'ready', row['filename']):
                    raise PlatformRejected('specific_kernel_output_unavailable')
            self._approval(row)
            if self.clock() >= self.submission_end:
                raise PermissionError('submission_deadline_elapsed')
            claims[row['id']] = row['message']
            write_object(account_file, claims)
            row['submit_attempted'] = self.clock()
            write_object(path, row)
            submit_payload = {**row, '_submit_timeout_sec': max(5.0, self.submission_end - self.clock())}
            result = self.platform.call('submit', submit_payload)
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
                self._phase(row, 'score_wait', ref=str(result['ref']))
            else:
                row['reconcile_pending'] = True

    def _score(self, row):
        result = self.platform.call('score', row)
        if str(result.get('ref')) != row['ref']:
            return
        if result.get('status') == 'failed':
            raise PlatformRejected('scoring_failed')
        if result.get('status') == 'scored':
            score = result.get('public_score')
            if type(score) not in (float, int) or not isfinite(score):
                raise PlatformRejected('platform_score_not_finite')
            self._phase(row, 'scored', public_score=score, scored_at=self.clock())

    def tick(self):
        for path in sorted(self.jobs.glob('*.json')):
            with locked(path.with_suffix('.lock')):
                row = read_object(path, 'Kaggle outbox item')
                before = row.copy()
                try:
                    self._tick(path, row)
                except PermissionError as error:
                    row['blocked_reason'] = str(error)
                except PlatformRejected as error:
                    self._phase(row, 'failed', failure=str(error),
                                failure_detail=f'{type(error).__name__}: {error}')
                except (PlatformUnavailable, OSError, TimeoutError) as error:
                    row['last_poll_error'] = 'platform_or_storage_unavailable'
                    row['last_poll_error_detail'] = f'{type(error).__name__}: {error}'
                except (KeyError, TypeError, ValueError) as error:
                    self._phase(row, 'failed', failure='invalid_delivery_or_platform_response',
                                failure_detail=f'{type(error).__name__}: {error}')
                if row != before:
                    write_object(path, row)
        write_object(self.host / 'PUBLIC_LB.json', self.public_results())
        self.confirm_final()

    def reconcile_only(self):
        """Read previously attempted submissions after the platform write window."""
        for path in sorted(self.jobs.glob('*.json')):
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
                    self._phase(row, 'failed', failure=str(error),
                                failure_detail=f'{type(error).__name__}: {error}')
                except (PlatformUnavailable, OSError, TimeoutError) as error:
                    row['last_poll_error'] = 'platform_or_storage_unavailable'
                    row['last_poll_error_detail'] = f'{type(error).__name__}: {error}'
                if before != row:
                    write_object(path, row)
        write_object(self.host / 'PUBLIC_LB.json', self.public_results())
        self.confirm_final()

    def submission_status(self, candidate_id=None):
        rows = self._rows()
        fields = ('id', 'candidate_id', 'account', 'action', 'artifact_sha', 'phase', 'phase_started_at',
                  'ref', 'public_score', 'scored_at', 'blocked_reason', 'failure', 'failure_detail',
                  'last_poll_error', 'last_poll_error_detail', 'reconcile_phase',
                  'kernel_version', 'reused_ref', 'reused_from_id', 'failed_pre_create', 'reconcile_pending')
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
