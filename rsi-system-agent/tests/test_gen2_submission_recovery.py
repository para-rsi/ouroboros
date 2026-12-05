"""Recovery across ambiguous Kaggle/Darvin operations with a local platform."""
from collections import Counter
import json

import pytest

from gen2_harness.contracts import LaunchConfig, digest
from gen2_harness.host_tools_server import HostToolsServer
from gen2_harness.ops_wiring import LiveOps, OpsConfig
from integrations.gen2_ops.live_quota_and_submit import AccountAuthority, SubmissionGate
from test_gen2_host_tools import Judge, candidate, request
from test_gen2_unified_integration import case, write_json


class Platform:
    def __init__(self, *, account='tester', lose=None):
        self.account, self.credential_ref = account, f'{account}-credential'
        self.lose = lose
        self.effects, self.calls = {}, Counter()
        self.remaining = 2

    def _act(self, phase, request, result):
        key = (request['send_id'], phase)
        self.calls[phase] += 1
        assert key not in self.effects
        self.effects[key] = result
        if self.lose == phase:
            raise ConnectionError('fixture lost the platform response')
        return result

    def push_kernel(self, request, artifact):
        assert request['targets']['notebook']['is_private'] is True
        assert artifact.is_file() and not artifact.stat().st_mode & 0o222
        return self._act('pushed_version', request, {'kernel': request['targets']['notebook']['ref'],
                                                     'kernel_version': 12})

    def consume_budget(self, request):
        assert self.remaining > request['reserve_final']
        self.remaining -= 1
        return self._act('quota_consumed', request, True)

    def submit(self, request, artifact):
        assert request['kernel_version'] == 12
        return self._act('platform_submission_id', request, {'send_id': request['send_id'],
                                                              'receipt_ref': 'fixture-kaggle-submission-9'})

    def reconcile(self, send_id, phase, request):
        assert request['account'] == self.account
        key = (send_id, phase)
        return ({'status': 'confirmed', 'result': self.effects[key]} if key in self.effects else {'status': 'absent'})


def validation(control, candidate_id, artifact):
    return write_json(control / f'validated/{candidate_id}.json', {
        'competition': 'cup', 'candidate_id': candidate_id, 'artifact_filename': artifact.name,
        'artifact_sha256': digest(artifact), 'valid': True, 'blacklisted': False, 'compliance': 'passed',
        'artifact_type': 'type_c', 'targets': {'notebook': {'ref': 'fixture/private', 'is_private': True}},
    })


def authority():
    return AccountAuthority({'tester': 'test', 'main': 'main', 'alternate': 'test'},
                            {f'{acct}-credential': acct for acct in ('tester', 'main', 'alternate')})


def approve(control, candidate_id, artifact, kind):
    suffix = '.mid' if kind == 'mid' else ''
    write_json(control / f'approvals/{candidate_id}{suffix}.json', {
        'candidate_id': candidate_id, 'competition': 'cup', 'artifact_sha256': digest(artifact),
        'account': 'main', 'account_role': 'main', 'submission_kind': kind, 'approved': True,
    })


@pytest.mark.parametrize('phase', ('pushed_version', 'quota_consumed', 'platform_submission_id'))
def test_each_platform_stage_reconciles_once_after_process_restart(tmp_path, phase):
    control, delivery = tmp_path / 'control', tmp_path / 'delivery'
    artifact = delivery / 'candidate' / 'bundle.zip'
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b'offline bundle bytes')
    validation(control, 'candidate', artifact)

    def open_gate():
        return SubmissionGate(competition='cup', account='tester', authority=authority(),
                              control_root=control, delivery_root=delivery)

    platform = Platform(lose=phase)
    open_gate().request_submission('candidate')
    kwargs = dict(platform=platform, send_id='stable-send')
    with pytest.raises(ConnectionError):
        open_gate().consume_staged_request('candidate', **kwargs)
    path = control / 'submit/candidate/stable-send.json'
    assert json.loads(path.read_text())['pending'] == phase
    assert open_gate().consume_staged_request('candidate', **kwargs)['receipt_ref'] == 'fixture-kaggle-submission-9'
    progress = json.loads(path.read_text())
    assert (progress['pushed_version'], progress['quota_consumed'], progress['platform_submission_id']) == (
        12, True, 'fixture-kaggle-submission-9')
    assert 'pending' not in progress and all(count == 1 for count in platform.calls.values())
    assert len(platform.calls) == 3 and platform.remaining == 1
    with pytest.raises(ValueError, match='cannot change'):
        open_gate().consume_staged_request('candidate', platform=Platform(account='alternate'), send_id='stable-send')
    with pytest.raises(ValueError, match='Only an unconfirmed'):
        open_gate().consume_staged_request('candidate', release_if_absent=True, **kwargs)


def test_upload_binding_requires_platform_confirmation_of_absence(tmp_path, monkeypatch):
    artifact = tmp_path / 'delivery/candidate/bundle.zip'
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b'fixture')
    control = tmp_path / 'control'
    validation(control, 'candidate', artifact)
    gate = SubmissionGate(competition='cup', account='tester', authority=authority(),
                          control_root=control, delivery_root=artifact.parents[1])
    gate.request_submission('candidate')
    first, alternate = Platform(), Platform(account='alternate')
    monkeypatch.setattr(first, 'push_kernel', lambda *_: (_ for _ in ()).throw(ConnectionError()))
    with pytest.raises(ConnectionError):
        gate.consume_staged_request('candidate', platform=first, send_id='send')
    monkeypatch.setattr(first, 'reconcile', lambda *_: {'status': 'unknown'})
    with pytest.raises(ValueError, match='no effect'):
        gate.consume_staged_request('candidate', platform=first, send_id='send', release_if_absent=True)
    with pytest.raises(ValueError, match='cannot change'):
        gate.consume_staged_request('candidate', platform=alternate, send_id='send')
    monkeypatch.setattr(first, 'reconcile', lambda *_: {'status': 'absent'})
    assert gate.consume_staged_request('candidate', platform=first, send_id='send',
                                       release_if_absent=True)['status'] == 'released'
    assert gate.consume_staged_request('candidate', platform=alternate, send_id='send')['send_id'] == 'send'


def test_live_socket_mid_preserves_final_slot_and_main_approval(case):
    launch, work, root = case
    now = 1_796_480_000
    targets = write_json(root / 'target.json', {'gpu': {'name': 'T4', 'count': 1, 'vram_mib_each': 16000},
                                                'packages': {}})
    quota = root / 'quota.json'
    snapshot = {'competition': 'cup', 'checked_epoch': now - 1, 'account_name': 'main',
                'used_today': 3, 'remaining_today': 1}
    write_json(quota, snapshot)
    ops = OpsConfig(mode='live', live=LiveOps('cup', 'main', authority(), targets, quota))
    host, seed_id = launch(ops, LaunchConfig('gateway', require_judge_probe=True), clock=lambda: now)
    judge = Judge(host.lock)
    assert host.judge(seed_id, judge, timeout=5)['probe_ok']
    brief = root / 'briefs'
    brief.mkdir()
    platform = Platform(account='main')
    tools = HostToolsServer(host, judge, work, brief, 2, host.records[seed_id], platform=platform)
    tools.begin_turn('fixture', None, 30, None)
    item = tools.evaluate(candidate(work))
    cid = item['candidate_id']
    control = host.root / 'control'
    artifact = host.root / 'artifacts' / cid / 'first.zip'
    validation(control, cid, artifact)
    approve(control, cid, artifact, 'final')
    with tools.serve() as socket:
        mid = {'candidate_id': cid, 'submission_kind': 'mid'}
        assert request(socket, '/tools/submit_candidate', mid)[0] == 409
        assert not platform.calls
        approve(control, cid, artifact, 'mid')
        assert request(socket, '/tools/submit_candidate', mid)[0] == 409
        assert not platform.calls
        write_json(quota, {**snapshot, 'remaining_today': 2})
        malformed = {'candidate_id': cid, 'submission_kind': 'mid', 'account': 'alternate'}
        assert request(socket, '/tools/submit_candidate', malformed)[0] == 400
        status, receipt = request(socket, '/tools/submit_candidate', mid)
        assert status == 200 and receipt['submission_kind'] == 'mid' and platform.remaining == 1
        assert request(socket, '/tools/submit_candidate', mid)[1] == receipt
        assert request(socket, '/tools/submit_candidate', {**mid, 'submission_kind': 'final'})[0] == 409
        assert len(platform.calls) == 3 and sum(platform.calls.values()) == 3
