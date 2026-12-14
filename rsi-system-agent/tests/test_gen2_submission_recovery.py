"""Recovery across ambiguous Kaggle submission operations on the live KaggleBridge & CLI (HOST_CONTRACT.md)."""
from collections import Counter
import dataclasses
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from integrations.gen2_ops import kaggle_runtime
from integrations.gen2_ops._host import write_object
from integrations.gen2_ops.kaggle_account import _sdk
from integrations.gen2_ops.kaggle_bridge import KaggleBridge, PlatformUnavailable
from integrations.gen2_thin.board import publish_board
from integrations.gen2_thin.platform import Submissions
from scripts import gen2_run
from test_gen2_thin_ops import fixture_task, setup_delivery, stamp


class _StubPlatform:
    def __init__(self, *, remaining_today: int = 3, lose_submit: bool = False, submit_persists: bool = True):
        self.remaining_today = remaining_today
        self.lose_submit = lose_submit
        self.submit_persists = submit_persists
        self.calls = Counter()
        self.submitted_messages: dict[str, str] = {}
        self.reconcile_override = None
        self.score_value = 0.9123

    def resolved_owner(self, account: str) -> str:
        return account

    def call(self, op: str, payload: dict):
        self.calls[op] += 1
        if op == 'quota':
            return {
                'source': 'live_kaggle_api',
                'status': 'ready',
                'competition': payload['competition'],
                'account_name': payload['account'],
                'selected_account': payload['account'],
                'used_today': max(0, 5 - self.remaining_today),
                'remaining_today': self.remaining_today,
                'daily_limit': 5,
            }
        if op == 'submit':
            msg = payload['message']
            if self.submit_persists:
                self.submitted_messages[msg] = f'ref-{len(self.submitted_messages) + 1}'
            if self.lose_submit:
                raise PlatformUnavailable('fixture lost submit response')
            return {'ref': self.submitted_messages.get(msg)}
        if op == 'reconcile':
            if callable(self.reconcile_override):
                return self.reconcile_override(payload)
            ref = self.submitted_messages.get(payload['message'])
            return {'ref': ref} if ref else {'ref': None, 'status': 'unknown'}
        if op == 'score':
            return {'ref': payload['ref'], 'status': 'scored', 'public_score': self.score_value}
        if op == 'selection':
            return {'confirmed_refs': list(self.submitted_messages.values()), 'confirmed_at': 1.0, 'evidence': 'stub'}
        raise AssertionError(f'unexpected op: {op}')


def test_submit_timeout_reconciles_once_without_resending(tmp_path):
    """After a lost submit response, KaggleBridge reconciles via platform instead of double-submitting."""
    binding = fixture_task(tmp_path)
    run, identity = setup_delivery(tmp_path, binding)
    platform = _StubPlatform(remaining_today=3, lose_submit=True, submit_persists=True)
    bridge = KaggleBridge(run, binding, platform)
    item = bridge.enqueue('candidate', 'mid', identity)

    bridge.tick()  # queued -> submit
    bridge.tick()  # submit raises PlatformUnavailable after recording submit_attempted + claim
    assert platform.calls['submit'] == 1
    row = bridge.submission_status('candidate')['items'][0]
    assert row['phase'] == 'submit' and row.get('submit_attempted')

    # Next tick reconciles existing ref without calling submit again.
    bridge.tick()
    assert platform.calls['submit'] == 1
    assert platform.calls['reconcile'] == 1
    row = bridge.submission_status('candidate')['items'][0]
    assert row['phase'] == 'score_wait' and row['ref'] == 'ref-1'

    # Releasing an already confirmed upload must fail closed.
    with pytest.raises(ValueError, match='only_unconfirmed_pending_upload_can_be_released'):
        bridge.release_pending_upload(item['id'])


def test_release_pending_upload_requires_authoritative_absent_and_unconsumed_quota(tmp_path):
    """HOST_CONTRACT.md: unbind ONLY on same-operation absent proof with quota_consumed is False and proof_source."""
    now = 1_796_480_000.0
    day = datetime.fromtimestamp(now, timezone.utc).date().isoformat()
    binding = fixture_task(tmp_path)
    run, identity = setup_delivery(tmp_path, binding)
    platform = _StubPlatform(remaining_today=3, lose_submit=True, submit_persists=False)
    bridge = KaggleBridge(run, binding, platform, clock=lambda: now)
    item = bridge.enqueue('candidate', 'mid', identity)
    bridge.tick()  # queued -> submit
    bridge.tick()  # submit raises PlatformUnavailable, claim & submit_attempted persisted

    outbox_file = bridge.jobs / f"{item['id']}.json"
    claim_file = run / 'kaggle-outbox' / 'accounts' / 'contest' / 'approved-test' / f'{day}.json'
    before_outbox = json.loads(outbox_file.read_text(encoding='utf-8'))
    before_claims = json.loads(claim_file.read_text(encoding='utf-8'))
    assert item['id'] in before_claims and before_outbox.get('submit_attempted')

    # Negative matrix: every non-authoritative or incomplete response MUST refuse and leave ledger untouched.
    refusals = [
        ({'status': 'unknown'}, 'platform_must_confirm_absent_before_release'),
        ({'ref': None, 'status': 'pending', 'reason': 'matched_submission_without_ref'}, 'platform_must_confirm_absent_before_release'),
        ({'ref': None}, 'platform_must_confirm_absent_before_release'),
        # Missing / None / non-bool / True quota_consumed MUST be refused even if status=='absent'!
        ({'ref': None, 'status': 'absent'}, 'platform_must_confirm_quota_unconsumed_before_release'),
        ({'ref': None, 'status': 'absent', 'quota_consumed': None}, 'platform_must_confirm_quota_unconsumed_before_release'),
        ({'ref': None, 'status': 'absent', 'quota_consumed': 0}, 'platform_must_confirm_quota_unconsumed_before_release'),
        ({'ref': None, 'status': 'absent', 'quota_consumed': True}, 'pending_upload_quota_already_consumed'),
        # Missing or empty proof_source MUST be refused!
        (
            {
                'ref': None, 'status': 'absent', 'quota_consumed': False,
                'message': before_outbox['message'], 'competition': 'contest', 'account': 'approved-test',
            },
            'platform_absence_proof_source_required',
        ),
        (
            {
                'ref': None, 'status': 'absent', 'quota_consumed': False, 'proof_source': '   ',
                'message': before_outbox['message'], 'competition': 'contest', 'account': 'approved-test',
            },
            'platform_absence_proof_source_required',
        ),
        # Mismatched operation metadata (message / competition / account) MUST be refused!
        (
            {
                'ref': None, 'status': 'absent', 'quota_consumed': False, 'proof_source': 'platform_operation_receipt',
                'message': 'different-message', 'competition': 'contest', 'account': 'approved-test',
            },
            'platform_absence_proof_mismatch',
        ),
        (
            {
                'ref': None, 'status': 'absent', 'quota_consumed': False, 'proof_source': 'platform_operation_receipt',
                'message': before_outbox['message'], 'competition': 'other-comp', 'account': 'approved-test',
            },
            'platform_absence_proof_mismatch',
        ),
        (
            {
                'ref': None, 'status': 'absent', 'quota_consumed': False, 'proof_source': 'platform_operation_receipt',
                'message': before_outbox['message'], 'competition': 'contest', 'account': 'other-acct',
            },
            'platform_absence_proof_mismatch',
        ),
    ]
    for reply, expected_err in refusals:
        platform.reconcile_override = lambda _row, r=reply: r
        with pytest.raises(ValueError, match=expected_err):
            bridge.release_pending_upload(item['id'])
        assert json.loads(claim_file.read_text(encoding='utf-8')) == before_claims
        assert json.loads(outbox_file.read_text(encoding='utf-8')) == before_outbox

    bridge.tick()
    assert platform.calls['submit'] == 1

    # Positive case: authoritative same-operation absent proof with quota_consumed is False and explicit proof_source.
    platform.reconcile_override = lambda row: {
        'ref': None,
        'status': 'absent',
        'quota_consumed': False,
        'message': row['message'],
        'competition': row['competition'],
        'account': row['account'],
        'proof_source': 'platform_operation_receipt',
    }
    released = bridge.release_pending_upload(item['id'])
    assert released == {
        'status': 'released',
        'id': item['id'],
        'candidate_id': 'candidate',
        'account': 'approved-test',
        'proof_source': 'platform_operation_receipt',
    }
    assert item['id'] not in json.loads(claim_file.read_text(encoding='utf-8'))
    row = bridge.submission_status('candidate')['items'][0]
    assert row['phase'] == 'failed'
    assert row['failure'] == 'pending_upload_released'
    assert row['upload_binding_released'] is True

    # Subsequent tick must never resend a released item.
    bridge.tick()
    assert platform.calls['submit'] == 1


def test_release_pending_upload_promotes_to_score_wait_when_platform_confirms_ref(tmp_path):
    """If reconcile returns an existing platform ref during release attempt, refuse release and bind to score_wait."""
    binding = fixture_task(tmp_path)
    run, identity = setup_delivery(tmp_path, binding)
    platform = _StubPlatform(remaining_today=3, lose_submit=True, submit_persists=True)
    bridge = KaggleBridge(run, binding, platform)
    item = bridge.enqueue('candidate', 'mid', identity)
    bridge.tick()
    bridge.tick()
    assert platform.calls['submit'] == 1

    with pytest.raises(ValueError, match='pending_upload_already_confirmed_on_platform'):
        bridge.release_pending_upload(item['id'])
    row = bridge.submission_status('candidate')['items'][0]
    assert row['phase'] == 'score_wait' and row['ref'] == 'ref-1'
    bridge.tick()
    assert platform.calls['submit'] == 1
    assert bridge.submission_status('candidate')['items'][0]['phase'] == 'scored'


def test_mid_preserves_final_slot_and_main_approval_enforced(tmp_path):
    """MID blocks when remaining_today <= reserve_final and main account requires explicit approval."""
    binding = fixture_task(tmp_path, account='zhitaoz')
    run, identity = setup_delivery(tmp_path, binding)
    approvals = tmp_path / 'approvals.json'
    platform = _StubPlatform(remaining_today=1, lose_submit=False, submit_persists=True)
    bridge = KaggleBridge(run, binding, platform, approvals=approvals)
    queued = bridge.enqueue('candidate', 'mid', identity)

    bridge.tick()  # queued -> submit
    bridge.tick()
    assert platform.calls['submit'] == 0

    write_object(
        approvals,
        {
            'approvals': [
                {
                    'artifact_sha': queued['artifact_sha'],
                    'competition': 'contest',
                    'account': 'zhitaoz',
                    'action': 'mid',
                    'round_id': 'fixture-1',
                    'expires_at': stamp(10_000),
                }
            ]
        },
    )
    bridge.tick()
    assert platform.calls['submit'] == 0
    assert bridge.submission_status('candidate')['items'][0]['blocked_reason'] == 'submission_quota_or_final_reserve'

    platform.remaining_today = 2
    bridge.tick()
    assert platform.calls['submit'] == 1
    bridge.tick()
    assert bridge.submission_status('candidate')['items'][0]['phase'] == 'scored'


def test_kaggle_account_sdk_reconcile_never_fabricates_absent(monkeypatch):
    """Live kaggle_account._sdk reconcile returns {'ref': ref} on confirmed hit and unknown/pending otherwise."""
    row_base = {'competition': 'cup', 'account': 'tester', 'expected_owner': 'tester', 'type': 'csv'}

    def _run_sdk(api_obj, message='msg-target'):
        monkeypatch.setitem(sys.modules, 'kaggle', SimpleNamespace(api=api_obj))
        return _sdk('reconcile', {**row_base, 'message': message})

    class _BaseApi:
        CONFIG_NAME_USER = 'username'

        def authenticate(self):
            return None

        def get_config_value(self, key):
            return 'tester' if key == self.CONFIG_NAME_USER else None

    # 1. Confirmed hit with ref -> preserves exact {'ref': ...} contract.
    class _HitApi(_BaseApi):
        def competition_submissions(self, comp, page_token=None, page_size=50, page_number=1):
            return [SimpleNamespace(description='msg-hit', ref='sub-42')] if page_number == 1 else []

    assert _run_sdk(_HitApi(), 'msg-hit') == {'ref': 'sub-42'}

    # 2. Unmatched message on non-empty list -> unknown (NEVER absent).
    unmatched = _run_sdk(_HitApi(), 'msg-missing')
    assert unmatched['ref'] is None and unmatched['status'] == 'unknown'
    assert 'quota_consumed' not in unmatched

    # 3. Empty list [] -> unknown (NEVER absent).
    class _EmptyApi(_BaseApi):
        def competition_submissions(self, comp, page_token=None, page_size=50, page_number=1):
            return []

    empty_res = _run_sdk(_EmptyApi())
    assert empty_res['ref'] is None and empty_res['status'] == 'unknown'

    # 4. None page -> unknown (submission_list_incomplete:none_page).
    class _NoneApi(_BaseApi):
        def competition_submissions(self, comp, page_token=None, page_size=50, page_number=1):
            return None

    none_res = _run_sdk(_NoneApi())
    assert none_res == {'ref': None, 'status': 'unknown', 'reason': 'submission_list_incomplete:none_page'}

    # 5. Object missing submissions field -> unknown (submission_list_incomplete:missing_submissions_field).
    class _MalformedObjApi(_BaseApi):
        def competition_submissions(self, comp, page_token=None, page_size=50, page_number=1):
            return SimpleNamespace(next_page_token=None)

    malformed_res = _run_sdk(_MalformedObjApi())
    assert malformed_res == {'ref': None, 'status': 'unknown', 'reason': 'submission_list_incomplete:missing_submissions_field'}

    # 6. Page 2 TypeError truncation -> unknown (submission_list_incomplete:page_number_unsupported).
    class _Page2TypeErrApi(_BaseApi):
        def competition_submissions(self, comp, page_token=None, page_size=50):
            return [SimpleNamespace(ref=i, description=f'old-{i}') for i in range(50)]

    trunc_res = _run_sdk(_Page2TypeErrApi())
    assert trunc_res == {'ref': None, 'status': 'unknown', 'reason': 'submission_list_incomplete:page_number_unsupported'}

    # 7. Repeated page 1 (server ignores page_number) -> unknown (submission_list_incomplete:repeated_page).
    class _RepeatPageApi(_BaseApi):
        def competition_submissions(self, comp, page_token=None, page_size=50, page_number=1):
            return [SimpleNamespace(ref=i, description=f'old-{i}') for i in range(50)]

    repeat_res = _run_sdk(_RepeatPageApi())
    assert repeat_res == {'ref': None, 'status': 'unknown', 'reason': 'submission_list_incomplete:repeated_page'}

    # 8. 50-page cap reached with next_page_token still set -> unknown (submission_list_incomplete:page_cap_reached).
    class _Cap50Api(_BaseApi):
        def competition_submissions(self, comp, page_token=None, page_size=50):
            idx = 0 if page_token is None else int(page_token)
            return SimpleNamespace(
                submissions=[SimpleNamespace(ref=idx * 50 + i, description=f'old-{idx}-{i}') for i in range(50)],
                next_page_token=str(idx + 1),
            )

    cap_res = _run_sdk(_Cap50Api())
    assert cap_res == {'ref': None, 'status': 'unknown', 'reason': 'submission_list_incomplete:page_cap_reached'}

    # 9. In-flight / complete record matching message WITHOUT ref -> pending (NEVER absent).
    class _MissingRefApi(_BaseApi):
        def competition_submissions(self, comp, page_token=None, page_size=50, page_number=1):
            return [SimpleNamespace(description='msg-target', status='PENDING', ref=None)] if page_number == 1 else []

    pending_res = _run_sdk(_MissingRefApi())
    assert pending_res == {'ref': None, 'status': 'pending', 'reason': 'matched_submission_without_ref'}


def _setup_sealed_reconcile_run(tmp_path: Path, binding, platform, *, now: float):
    """Build a stopped, sealed Gen 2 run directory matching reconcile_platform's frozen policy contract."""
    state_root = tmp_path / 'state'
    run_id = 'run-rec-1'
    private = state_root / run_id
    run_path = tmp_path / 'public-run'
    private.mkdir(parents=True)
    run_path.mkdir(parents=True)
    (state_root / '_kaggle-accounts').mkdir(parents=True)

    run_dir_delivery, identity = setup_delivery(tmp_path, binding)
    # Mirror promoted artifact under private/host/promoted/candidate so KaggleBridge uses private as host root.
    promoted_src = run_dir_delivery / 'host' / 'promoted'
    promoted_dst = private / 'host' / 'promoted'
    promoted_dst.parent.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copytree(promoted_src, promoted_dst)

    def _serialize(obj):
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, dict):
            return {k: _serialize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_serialize(v) for v in obj]
        return obj

    write_object(private / 'RUN.json', {
        'run_id': run_id,
        'phase': 'sealed',
        'writer_exited_at': now - 10.0,
        'box_stopped': True,
        'run_path': str(run_path),
        'research_end': now + 3600.0,
        'submission_end': now + 7200.0,
        'direction': 1,
    })
    kaggle_doc = _serialize(dataclasses.asdict(binding.task))
    kaggle_doc['env_root'] = '/mnt/zt/local/runtimes/ml-py311'
    write_object(private / 'JUDGE.json', {
        'task': 'kaggle',
        'kaggle': kaggle_doc,
        'platform': {'allow_test_account_final': False},
    })
    write_object(private / 'LAUNCH_POLICY.json', {
        'platform': True,
        'submission': {'accounts': ['approved-test']},
    })
    board_init = {'phase': 'sealed', 'run_id': run_id, 'heartbeat': now - 10.0, 'eval_queue': {'scored': 0}}
    publish_board(private / 'BOARD_SUMMARY.json', board_init)
    publish_board(run_path / 'BOARD_SUMMARY.json', board_init)

    bridge = KaggleBridge(
        private, binding, platform,
        account_state=state_root / '_kaggle-accounts',
        clock=lambda: now,
    )
    item = bridge.enqueue('candidate', 'mid', identity)
    sub_mgr = Submissions(private, None, now + 3600.0, now + 7200.0, bridge=bridge)
    write_object(sub_mgr.intents / f"{item['id']}.json", {
        'id': item['id'], 'candidate_id': 'candidate', 'action': 'mid',
        'account': 'approved-test', 'platform_job_id': item['id'], 'phase': 'submit',
    })
    bridge.tick()  # queued -> submit
    bridge.tick()  # submit raises PlatformUnavailable, records submit_attempted & daily claim
    return state_root, run_id, private, run_path, item, bridge.jobs / f"{item['id']}.json"


def test_cli_reconcile_platform_release_pending_upload_e2e_with_real_sdk(tmp_path, monkeypatch):
    """F01+F02 E2E: CLI/reconcile_platform -> KaggleBridge -> real kaggle_account._sdk adapter."""
    now = 1_796_480_000.0
    day = datetime.fromtimestamp(now, timezone.utc).date().isoformat()

    # 1. CLI parser rejects --release-pending-upload without --reconcile-platform.
    with pytest.raises(SystemExit):
        gen2_run.parse_and_validate_args(['--release-pending-upload', 'abc123'])

    _, args_default = gen2_run.parse_and_validate_args(['--reconcile-platform', 'run-rec-1'])
    assert args_default.reconcile_platform == 'run-rec-1'
    assert args_default.release_pending_upload is None

    binding = fixture_task(tmp_path)

    class _SdkAdapterPlatform(_StubPlatform):
        def __init__(self):
            super().__init__(remaining_today=3, lose_submit=True, submit_persists=False)
            self.fake_api = None

        def call(self, op: str, payload: dict):
            if op == 'reconcile' and self.fake_api is not None:
                self.calls[op] += 1
                monkeypatch.setitem(sys.modules, 'kaggle', SimpleNamespace(api=self.fake_api))
                res = _sdk('reconcile', {**payload, 'expected_owner': payload['account']})
                if res.get('unavailable'):
                    raise PlatformUnavailable(res['unavailable'])
                return res
            return super().call(op, payload)

    platform = _SdkAdapterPlatform()
    state_root, run_id, private, run_path, item, outbox_file = _setup_sealed_reconcile_run(tmp_path, binding, platform, now=now)
    claim_file = state_root / '_kaggle-accounts' / 'contest' / 'approved-test' / f'{day}.json'
    before_outbox = json.loads(outbox_file.read_text(encoding='utf-8'))
    before_claims = json.loads(claim_file.read_text(encoding='utf-8'))
    assert platform.calls['submit'] == 1
    assert item['id'] in before_claims

    monkeypatch.setattr('integrations.gen2_ops.control_plane.current_host', lambda: 'gpu16')
    monkeypatch.setattr(kaggle_runtime, 'private_directory', lambda p: Path(p))
    monkeypatch.setattr(kaggle_runtime, 'kaggle_platform', lambda *_a, **_kw: platform)
    monkeypatch.setattr('integrations.gen2_ops.kaggle_account.time.sleep', lambda _: None)

    # 2. Default --reconcile-platform RUN_ID NEVER releases and NEVER resends, even if platform would allow absent.
    platform.reconcile_override = lambda row: {
        'ref': None, 'status': 'absent', 'quota_consumed': False,
        'message': row['message'], 'competition': row['competition'],
        'account': row['account'], 'proof_source': 'platform_operation_receipt',
    }
    _, default_args = gen2_run.parse_and_validate_args([
        '--state-root', str(state_root), '--reconcile-platform', run_id,
    ])
    default_summary = kaggle_runtime.reconcile_platform(run_id, default_args)
    assert 'release_pending_upload' not in default_summary
    assert json.loads(claim_file.read_text(encoding='utf-8')) == before_claims
    assert json.loads(outbox_file.read_text(encoding='utf-8'))['phase'] == 'submit'
    assert platform.calls['submit'] == 1

    # 3. Explicit --release-pending-upload through REAL _sdk('reconcile') MUST fail closed for all ambiguous SDK outcomes.
    _, release_args = gen2_run.parse_and_validate_args([
        '--state-root', str(state_root),
        '--reconcile-platform', run_id,
        '--release-pending-upload', item['id'],
    ])

    class _BaseSdkApi:
        CONFIG_NAME_USER = 'username'

        def get_config_value(self, key):
            return 'approved-test' if key == self.CONFIG_NAME_USER else None

    class _EmptyApi(_BaseSdkApi):
        def competition_submissions(self, comp, page_token=None, page_size=50, page_number=1):
            return []

    class _TruncApi(_BaseSdkApi):
        def competition_submissions(self, comp, page_token=None, page_size=50):
            return [SimpleNamespace(ref=i, description=f'other-{i}') for i in range(50)]

    class _NoRefApi(_BaseSdkApi):
        def competition_submissions(self, comp, page_token=None, page_size=50, page_number=1):
            return [SimpleNamespace(ref=None, status='PENDING', description=before_outbox['message'])]

    class _TimeoutApi(_BaseSdkApi):
        def competition_submissions(self, comp, page_token=None, page_size=50, page_number=1):
            raise TimeoutError('read timed out')

    for api_obj, exc_cls in [
        (_EmptyApi(), ValueError),
        (_TruncApi(), ValueError),
        (_NoRefApi(), ValueError),
        (_TimeoutApi(), PlatformUnavailable),
    ]:
        platform.fake_api = api_obj
        with pytest.raises(exc_cls):
            kaggle_runtime.reconcile_platform(run_id, release_args)
        assert json.loads(claim_file.read_text(encoding='utf-8')) == before_claims
        assert json.loads(outbox_file.read_text(encoding='utf-8')) == before_outbox
        assert platform.calls['submit'] == 1

    # 4. Authoritative same-operation absent proof (quota_consumed=False + explicit proof_source) succeeds via CLI path.
    platform.fake_api = None
    release_summary = kaggle_runtime.reconcile_platform(run_id, release_args)
    assert release_summary['release_pending_upload'] == {
        'status': 'released',
        'id': item['id'],
        'candidate_id': 'candidate',
        'account': 'approved-test',
        'proof_source': 'platform_operation_receipt',
    }
    assert item['id'] not in json.loads(claim_file.read_text(encoding='utf-8'))
    released_row = json.loads(outbox_file.read_text(encoding='utf-8'))
    assert released_row['phase'] == 'failed'
    assert released_row['failure'] == 'pending_upload_released'
    assert released_row['upload_binding_released'] is True
    assert released_row['release_proof_source'] == 'platform_operation_receipt'
    assert platform.calls['submit'] == 1
    # Board summary refreshed in both private and public run_path.
    pub_board = json.loads((run_path / 'BOARD_SUMMARY.json').read_text(encoding='utf-8'))
    job_row = pub_board['submissions']['jobs'][0]
    assert job_row['phase'] == 'failed' and job_row['failure'] == 'pending_upload_released'


def test_cli_reconcile_platform_release_promotes_and_refreshes_board_when_confirmed(tmp_path, monkeypatch):
    """If real SDK confirms ref during --release-pending-upload, refuse release, promote to score_wait, and refresh board."""
    now = 1_796_480_000.0
    binding = fixture_task(tmp_path)
    platform = _StubPlatform(remaining_today=3, lose_submit=True, submit_persists=True)
    state_root, run_id, private, run_path, item, _outbox_file = _setup_sealed_reconcile_run(tmp_path, binding, platform, now=now)

    monkeypatch.setattr('integrations.gen2_ops.control_plane.current_host', lambda: 'gpu16')
    monkeypatch.setattr(kaggle_runtime, 'private_directory', lambda p: Path(p))
    monkeypatch.setattr(kaggle_runtime, 'kaggle_platform', lambda *_a, **_kw: platform)

    _, release_args = gen2_run.parse_and_validate_args([
        '--state-root', str(state_root),
        '--reconcile-platform', run_id,
        '--release-pending-upload', item['id'],
    ])
    with pytest.raises(ValueError, match='pending_upload_already_confirmed_on_platform'):
        kaggle_runtime.reconcile_platform(run_id, release_args)

    assert platform.calls['submit'] == 1
    pub_board = json.loads((run_path / 'BOARD_SUMMARY.json').read_text(encoding='utf-8'))
    row = pub_board['submissions']['jobs'][0]
    assert row['stage'] == 'score_wait' and row['ref'] == 'ref-1'
