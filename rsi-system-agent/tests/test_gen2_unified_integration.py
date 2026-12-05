"""Offline checks for the public Gen2 Host entry and actual Pi 1.8.0."""
import ast
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import pwd
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time
from zipfile import ZipFile

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'integrations'))

from gen2_harness.contracts import Evaluator, Evidence, LaunchConfig, PlatformContract, artifact_hash, digest
from gen2_harness.executor import NativeExecutor, RoleSpec
from gen2_harness.gates import Deadline, OpeningInputs, ValidationLock
from gen2_harness.host_loop import Host
from gen2_harness.ops_wiring import LiveOps, OpsConfig
from gen2_harness.presets import (
    ATOMIC_ROOT, ATOMIC_SKILLS, COMPETITION_SKILLS, EXCLUDED_SKILLS, EXTENSION_GROUPS, NODE_ROOT, PI_COMMAND, PI_ROOT, PiPreset,
)
from gen2_harness.sandbox import Sandbox, inode
from integrations.gen2_ops.asset_catalog import DEFAULT_CATALOG
from integrations.gen2_ops.live_quota_and_submit import AccountAuthority
from integrations.gen2_ops.help_bridge import _protocol
from integrations.gen2_ops.isolated_env import _remove_venv
from scripts.gen2_native_precheck import FIXTURE_MODEL, HTTP_400_PROMPT, NATIVE_PROMPTS, fake_gateway, resumed_context

DISK4 = Path('/mnt/zt/disk4')
DISK4_ALIAS = Path('/mnt/disk4/zengzhitao')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def package(path, name, score, *, note='fixture'):
    with ZipFile(path, 'w') as output:
        output.writestr('kernel-metadata.json', json.dumps({'id': 'fixture/model', 'is_private': True}))
        output.writestr('notebook.ipynb', json.dumps({'cells': [], 'fixture': {'family': name, 'score': score}}))
        output.writestr('note.txt', note)
    return path


def fixture_metadata(path):
    with ZipFile(path) as bundle:
        return json.loads(bundle.read('notebook.ipynb'))['fixture']


@pytest.fixture
def case(tmp_path):
    root = tmp_path / 'case'
    grader, data, work = root / 'grader', root / 'inputs', tmp_path / 'work'
    for folder in (grader, data, work):
        folder.mkdir(parents=True)
    split = (data / 'train.csv', data / 'dev.csv')
    rows = [f'{i},{i % 7}\n' for i in range(128)]
    split[0].write_text('x,y\n' + ''.join(rows))
    split[1].write_text('x,y\n' + ''.join(reversed(rows)))
    manifest = write_json(data / 'SNAPSHOT_MANIFEST.json', {'files': [
        {'file': p.name, 'bytes': p.stat().st_size, 'sha256': digest(p)} for p in split]})
    entry = grader / 'score.py'
    entry.write_text('# fixture judge\n')
    t0 = package(root / 'baseline.zip', 'seed', .5)
    receipt = write_json(root / 'T0.json', {'status': 'ready', 'artifact_sha256': artifact_hash(t0),
                                          'public_snapshot_sha256': digest(manifest)})
    policy = write_json(grader / 'REPLAY_POLICY.json', {'forbidden_read_roots': ['grader'],
                                                     'development_read_only_paths': ['inputs']})
    opens = []

    def launch(ops, config, *, clock=lambda: 0, budget=60):
        live = ops.mode == 'live'
        sources = (entry, manifest) if live else (entry, manifest, policy)
        lock_file = write_json(grader / 'VALIDATION_LOCK.json', {
            'version': 1, 'data_version': 'test-dev', 'split_keys': ['x'], 'metric': 'accuracy', 'direction': 'max',
            'cutoff': '2026-12-04T00:00:00Z', 'sha256': {p.relative_to(root).as_posix(): digest(p) for p in sources},
        })
        if live:
            policy.unlink()

        def score(path, parent, _entry, _mode):
            return Evidence(target=fixture_metadata(path)['score'], exact=parent is not None,
                            ruler='independent_holdout' if parent else None,
                            parent_sha256=artifact_hash(parent) if parent else None)

        def classify(path):
            family = fixture_metadata(path)['family']
            return family, family

        def fingerprint(path):
            return json.dumps(fixture_metadata(path), sort_keys=True)

        lock = ValidationLock.open(lock_file, root, 'grader/score.py')
        evaluator = Evaluator(lock.entry, score, classify, fingerprint)
        deadline = Deadline(clock() + (3 * 86400 if live else 3630), replay=not live)
        host = Host(tmp_path / 'host', lock, evaluator, split, deadline,
                    opening=OpeningInputs(manifest, receipt, t0, t0.name), launch_config=config, ops_config=ops,
                    error_ids=['residual'], research_refs={}, min_effect=.01, budget_seconds=budget, clock=clock)
        opens.append(host)
        assert host.split_report['status'] == 'ok' and host.split_report['n_train_rows'] == len(rows)
        seed_path = work / t0.name
        seed_path.write_bytes(t0.read_bytes())
        host.line('seed')
        seed = evaluate(host, seed_path, 'seed')
        assert seed['status'] == 'inconclusive'
        return host, seed['Candidate']['id']

    yield launch, work, tmp_path
    for host in opens:
        host.ledger.ownership.close()
        if host.ops.python_env:
            _remove_venv(host.ops.python_env)


def evaluate(host, path, line):
    return host.evaluate(path.parent, {'line_id': line, 'artifact': path.name, 'entry': path.name})


@pytest.mark.parametrize('mode', ['blind', 'replay'])
def test_closed_modes_share_asset_install_mount_and_homes(case, mode, monkeypatch):
    launch, work, root = case
    catalog = root / 'denied-catalog.json'
    catalog.write_text('blocked fixture, never parse')
    with TemporaryDirectory(prefix='gen2-unified-alias-', dir=DISK4) as folder, socket.socket() as listener:
        private = Path(folder) / 'withheld'
        private.mkdir()
        sentinel = private / 'truth'
        sentinel.write_text('synthetic withheld label')
        alias = DISK4_ALIAS / private.relative_to(DISK4)
        assert inode(private) == inode(alias) and inode(alias) is not None
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        port = listener.getsockname()[1]
        wheelhouse = root / 'wheels'
        wheelhouse.mkdir()
        name = 'offline_fixture-1.0-py3-none-any.whl'
        install_wheel(wheelhouse / name, sentinel, port)
        config = OpsConfig(mode=mode, task_id='offline', catalog=catalog, wheelhouse=wheelhouse, allowed_wheels=(name,))
        host, _ = launch(config, LaunchConfig(auth_mode='gateway'))
        with pytest.raises(PermissionError, match='Asset catalog'):
            host.ops.search_assets(query='fixture')
        with pytest.raises(PermissionError, match='offline wheels'):
            host.ops.freeze_env(['offline-fixture'], network=True)
        with pytest.raises(PermissionError, match='live Host'):
            host.ops.review('fixture', stalled_rounds=2)
        receipt = host.ops.freeze_env(['offline-fixture==1.0'])
        assert receipt['packages']['offline-fixture'] == '1.0'
        assert receipt == host.ops.freeze_env(['offline-fixture==1.0'])
        assert host.ops.python_env.stat().st_mode & 0o222 == 0

        base = host.sandbox_config(work, root / 'isolated-state', None)
        policy = replace(base, forbidden=(*base.forbidden, private))
        for forbidden in (alias, alias.parent, catalog, DEFAULT_CATALOG):
            with pytest.raises(ValueError, match='protected paths'):
                Sandbox(replace(policy, readonly={**policy.readonly, 'extra': forbidden}))
        monkeypatch.setenv('KAGGLE_KEY', 'fixture-never-in-the-namespace')
        user_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
        box = Sandbox(policy)
        result = box.selfcheck(sentinels={str(user_home / '.pi'): None, str(user_home / '.codex'): None,
                                           str(sentinel): None, str(alias / 'truth'): None})
        assert all(result['gpu_child'].values())
        run = box.run(['/python-env/bin/python', '-I', '-B', '-c', 'import offline_fixture; print(offline_fixture.VALUE)'], timeout=5)
        assert run.returncode == 0 and run.stdout.strip() == b'1'


def install_wheel(path, sentinel, port):
    info = 'offline_fixture-1.0.dist-info'
    files = {
        'offline_fixture.pth': 'import offline_fixture\n',
        'offline_fixture.py': f'''import os, pathlib, socket, sys
try:
    assert not pathlib.Path({str(sentinel)!r}).exists()
    assert os.statvfs(sys.prefix).f_flag & os.ST_RDONLY
    with socket.socket() as client:
        assert client.connect_ex(('127.0.0.1', {port})) != 0
except BaseException:
    os._exit(97)
VALUE = 1
''',
        f'{info}/METADATA': 'Metadata-Version: 2.1\nName: offline-fixture\nVersion: 1.0\n',
        f'{info}/WHEEL': 'Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n',
    }
    with ZipFile(path, 'w') as output:
        for name, content in files.items():
            output.writestr(name, content)
        output.writestr(f'{info}/RECORD', ''.join(f'{name},,\n' for name in (*files, f'{info}/RECORD')))


@contextmanager
def critic_fixture(root):
    calls = []
    auth = 'synthetic-review-credential'

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers['Content-Length']))
            calls.append({'authenticated': self.headers['Authorization'] == f'Bearer {auth}', 'body': body})
            self.send_response(200)
            self.end_headers()
            advice = {'summary': 'Inspect the held-out route.', 'probes': [
                {'hypothesis': 'shift', 'procedure': 'compare residuals', 'expected_signal': 'difference'}]}
            self.wfile.write(json.dumps({'choices': [{'message': {'content': json.dumps(advice)}}]}).encode())

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        worker = Thread(target=server.serve_forever, kwargs={'poll_interval': .02}, daemon=True)
        worker.start()
        try:
            config = write_json(root / 'private/critic.json', {'url': f'http://127.0.0.1:{server.server_port}',
                                                               'family': 'review', 'model': 'local', 'token': auth})
            config.chmod(0o600)
            yield config, calls
        finally:
            server.shutdown()
            worker.join()


class LocalPlatform:
    account = 'primary-account'
    account_role = 'test'
    credential_ref = 'primary-binding'

    def __init__(self, expected):
        self.expected, self.actions = expected, []
        self.lose_receipt = True

    def record(self, action, send_id):
        if (action, send_id) not in self.actions:
            self.actions.append((action, send_id))

    def push_kernel(self, request, artifact):
        assert request['account'] == self.account and request['account_role'] == 'main' and request['credential_ref'] == self.credential_ref
        assert request['targets']['notebook']['is_private'] is True
        assert artifact.read_bytes() == self.expected and artifact.stat().st_mode & 0o222 == 0
        self.record('push', request['send_id'])
        return {'kernel': request['targets']['notebook']['ref'], 'kernel_version': 7}

    def consume_budget(self, request):
        assert request['kernel_version'] == 7
        self.record('budget', request['send_id'])

    def reconcile(self, send_id, phase, request):
        assert phase == 'platform_submission_id' and ('submit', send_id) in self.actions
        return {'status': 'confirmed', 'result': {'send_id': send_id, 'receipt_ref': 'local-platform-7'}}

    def submit(self, request, artifact):
        assert artifact.read_bytes() == self.expected
        self.record('submit', request['send_id'])
        if self.lose_receipt:
            self.lose_receipt = False
            raise RuntimeError('local receipt interrupted after submit')
        return {'send_id': request['send_id'], 'receipt_ref': 'local-platform-7'}


class LocalCodex:
    engine = 'codex'
    session = 'local-codex-session'

    def isolated_launch(self, role, config):
        assert config.gateway_socket is None
        self.home = config.private_state / 'state/codex/.agent-home/sessions'
        self.home.mkdir(parents=True)
        return self.resume(self.session, role.prompt, timeout=role.timeout)

    def resume(self, session_id, prompt, *, timeout):
        self.prompt = prompt
        assert session_id == self.session and timeout > 0
        with (self.home / 'rollout-local.jsonl').open('a') as log:
            log.write(json.dumps({'type': 'session_meta', 'payload': {'id': session_id}}) + '\n')
            log.write(json.dumps({'type': 'event_msg', 'payload': {'type': 'token_count', 'info': {
                'last_token_usage': {'input_tokens': 13, 'output_tokens': 4}}}}) + '\n')
        return {'status': 'ok', 'session_id': session_id}


def test_live_host_help_critic_delivery_and_accounting(case):
    launch, work, root = case
    now = [1_796_480_000.0]
    target = write_json(root / 'private/target.json', {'gpu': {'name': 'T4', 'count': 2, 'vram_mib_each': 15360},
                                                      'packages': {'python': '3.11.*'}})
    quota = write_json(root / 'private/quota.json', {'competition': 'offline-cup', 'account_name': 'test-account',
                                                    'checked_epoch': now[0] - 1, 'used_today': 2, 'remaining_today': 3})
    catalog = write_json(root / 'private/catalog.json', {'models': [{'name': 'fixture whisper', 'complete': True,
                             'host_paths': {'gpu52': '/local/fixture'}}], 'datasets': []})
    base_cost = write_json(root / 'private/COST.json', {'input_tokens': 13, 'output_tokens': 4, 'requests': [
        {'owner': 'task-live.1', 'protocol': 'codex_subscription', 'usage': {'input_tokens': 13, 'output_tokens': 4}}]})
    original_cost = base_cost.read_bytes()
    config = LaunchConfig(auth_mode='subscription', executor='codex', turn_seconds=8,
                          platform_contract=PlatformContract('kaggle'))
    assert config.preferred_gpu_host == 'gpu52'
    with critic_fixture(root) as (critic, calls):
        authority = AccountAuthority({'test-account': 'test', 'primary-account': 'main'},
                                     {'test-binding': 'test-account', 'primary-binding': 'primary-account'})
        live = LiveOps('offline-cup', 'test-account', authority, target, quota,
                       critic_config=critic, research_family='research')
        host, seed = launch(OpsConfig(task_id='task-live', round_id='round-live', mode='live', catalog=catalog,
                                      live=live, cost_path=base_cost), config, clock=lambda: now[0])
        ops = host.ops
        assert ops.search_assets(query='whisper', host='gpu52')['results'][0]['name'] == 'fixture whisper'
        assert ops.read_quota()['quota']['remaining_today'] == 3
        assert ops.read_quota()['target']['gpu']['count'] == 2
        with pytest.raises(ValueError, match='sealed seat'):
            ops.stage_submission(seed)
        runner = LocalCodex()
        state = host.sandbox_config(work, root / 'state', None)
        role = RoleSpec('director', 'start', ('/codex-bin',), FIXTURE_MODEL, 10)
        with pytest.raises(ValueError, match='executor differs'):
            host.launch(NativeExecutor('pi', root / 'unused-audit'), role, state)
        first = host.launch(runner, role, state)
        ordinary = ops.request_help(reason='missing fixture data')
        ledger = host.root / 'control/HELP_REQUESTS.jsonl'
        with pytest.raises(PermissionError, match='blocked'):
            host.resume(runner, first['session_id'], 'continue')
        _protocol().resolve_help_request(ledger, ordinary['request_id'], resume_hint='ordinary approval')
        sensitive = ops.request_help(reason='need to switch Kaggle account for submission')
        assert sensitive['request_id'] != ordinary['request_id'] and sensitive['requires_boss_approval'] is True
        with pytest.raises(PermissionError, match='boss approval'):
            _protocol().resolve_help_request(ledger, sensitive['request_id'])
        with pytest.raises(PermissionError, match='blocked'):
            host.resume(runner, first['session_id'], 'continue')
        _protocol().resolve_help_request(ledger, sensitive['request_id'], boss_approved=True, resume_hint='approved fixture')
        assert host.resume(runner, first['session_id'], 'continue')['status'] == 'ok'
        assert runner.prompt.endswith('Host unblock: approved fixture')
        assert host.ledger.of('tool')[-1]['usage_owner'] == 'task-live.1'

        with pytest.raises(ValueError, match='20 KB'):
            ops.review('a' * 20_000, stalled_rounds=2)
        for _ in range(2):
            assert ops.review('compare residuals', stalled_rounds=2)['probes']
        with pytest.raises(PermissionError, match='round budget exhausted'):
            ops.review('third attempt', stalled_rounds=3)
        assert len(calls) == 2 and all(call['authenticated'] and len(call['body']) < 20_000 for call in calls)

        ids = []
        for family, score in (('stable', .82), ('diverse', .74), ('duplicate', .82)):
            host.line(family, parent=seed, error_id='residual')
            artifact = package(work / f'{family}.zip', 'stable' if family == 'duplicate' else family, score, note=family)
            row = evaluate(host, artifact, family)
            assert row['status'] == 'promising'
            ids.append(row['Candidate']['id'])
        now[0] = host.deadline.freeze_at
        stable = host.promote(ids[0])
        host.promote(ids[1])
        with pytest.raises(ValueError, match='duplicate normalized artifact fingerprint'):
            host.promote(ids[2])
        assert host.seal(*ids[:2])['refs'] == ids[:2]
        merged = json.loads((host.root / 'COST.json').read_bytes())
        assert (merged['input_tokens'], merged['output_tokens']) == (26, 8)
        assert merged['isolated_usage']['sources'][0]['reconciliation'] == 'backfilled'
        assert merged == ops.finish_round() and base_cost.read_bytes() == original_cost

        validation = {'competition': 'offline-cup', 'candidate_id': ids[0], 'artifact_filename': stable.name,
                      'artifact_sha256': digest(stable), 'valid': True, 'compliance': 'passed', 'blacklisted': False,
                      'artifact_type': 'type_c', 'targets': {'notebook': {'ref': 'test/model', 'is_private': 1}}}
        path = host.root / f'control/validated/{ids[0]}.json'
        write_json(path, validation)
        with pytest.raises(PermissionError, match='is_private=true'):
            ops.stage_submission(ids[0])
        validation['targets']['notebook']['is_private'] = True
        write_json(path, validation)
        assert ops.stage_submission(ids[0])['account_role'] == 'test'
        platform = LocalPlatform(stable.read_bytes())
        with pytest.raises(PermissionError, match='approval lock'):
            ops.submit(ids[0], platform)
        assert platform.actions == []
        grant = {key: validation[key] for key in ('competition', 'candidate_id', 'artifact_sha256')}
        grant.update(approved=True, account='wrong-main-account', account_role='main')
        approval_path = host.root / f'control/approvals/{ids[0]}.json'
        write_json(approval_path, grant)
        with pytest.raises(PermissionError, match='final account and artifact'):
            ops.submit(ids[0], platform)
        grant['account'] = platform.account
        write_json(approval_path, grant)
        with pytest.raises(PermissionError, match='is_private=true'):
            ops.submit(ids[0], platform, targets={'notebook': {'ref': 'main/model', 'is_private': False}})
        stable.write_bytes(b'modified')
        with pytest.raises(ValueError, match='SHA-256'):
            ops.submit(ids[0], platform)
        assert platform.actions == []
        stable.write_bytes(platform.expected)
        targets = {'notebook': {'ref': 'main/model', 'is_private': True}}
        with pytest.raises(RuntimeError, match='receipt interrupted'):
            ops.submit(ids[0], platform, targets=targets)
        with pytest.raises(ValueError, match='cannot change the final upload binding'):
            ops.submit(ids[0], platform, targets={'notebook': {'ref': 'main/other', 'is_private': True}})
        result = ops.submit(ids[0], platform, targets=targets)
        assert result['receipt_ref'] == 'local-platform-7'
        upload, = host.ledger.of('upload')
        assert upload['send_id'] == result['send_id'] and upload['binding']['account'] == 'primary-account'
        assert platform.actions == [(kind, result['send_id']) for kind in ('push', 'budget', 'submit')]
        assert ops.submit(ids[0], platform) == result and len(platform.actions) == 3


def test_frozen_pi_allowlists_native_resume_exit_zero_and_append_usage(case):
    launch, work, root = case
    now = [0]
    curated = tuple(group for group in EXTENSION_GROUPS if group != 'host-tools')
    preset = PiPreset(tabular=True, competition_skills=('comp-tabular-metrics',), extension_groups=curated)
    assert len(COMPETITION_SKILLS) == 6 and len(curated) == 5
    default_mounts, default_skills, default_extensions = PiPreset().resources()
    assert set(default_mounts) == {'node', 'pi-runtime', *ATOMIC_SKILLS}
    assert len(default_skills) == 6 and not default_extensions
    with pytest.raises(ValueError, match='allowlisted'):
        PiPreset(competition_skills=('rsi-reproduce-baseline',))
    cost = write_json(root / 'input-cost.json', {'input_tokens': 11, 'output_tokens': 6, 'requests': [
        {'owner': 'pi-task.1', 'protocol': 'anthropic-messages', 'usage': {'input_tokens': 11, 'output_tokens': 6}}]})
    config = LaunchConfig(auth_mode='gateway', executor='pi', preferred_gpu_host='gpu16', turn_seconds=20, pi_preset=preset)
    host, seed = launch(OpsConfig(mode='replay', task_id='pi-task', cost_path=cost), config, clock=lambda: now[0])
    role = RoleSpec('Pi fixture', NATIVE_PROMPTS[0], PI_COMMAND, FIXTURE_MODEL, 25)
    with fake_gateway(root / 'model.sock') as requests:
        cfg = host.sandbox_config(work, root / 'pi-state', root / 'model.sock')
        assert cfg.readonly['node'] == NODE_ROOT and cfg.readonly['pi-runtime'] == PI_ROOT
        assert set(ATOMIC_SKILLS) <= cfg.readonly.keys()
        assert 'rsi-tabular-modeling' in cfg.readonly and not set(EXCLUDED_SKILLS) & cfg.readonly.keys()
        with pytest.raises(ValueError, match='protected paths'):
            Sandbox(replace(cfg, readonly={**cfg.readonly, 'unexpected': ATOMIC_ROOT / 'rsi-reproduce-baseline'}))
        with pytest.raises(ValueError, match='resource preset'):
            host.launch(NativeExecutor('pi', root / 'unused-audit'), replace(role, skills=('/unexpected/SKILL.md',)), cfg)
        runner = NativeExecutor('pi', root / 'audit')
        start = host.launch(runner, role, cfg)
        assert start['exit_code'] == 0 and start['status'] == 'ok' and start['isolation']['readonly_inputs']
        resume = host.resume(runner, start['session_id'], NATIVE_PROMPTS[1])
        assert resume['exit_code'] == 0 and resume['status'] == 'ok' and resumed_context(requests, 'pi')
        payload = json.dumps(requests[0][1])
        assert all(f'/{name}/SKILL.md' in payload for name in (*ATOMIC_SKILLS, 'rsi-tabular-modeling', 'comp-tabular-metrics'))
        assert all(name not in payload for name in EXCLUDED_SKILLS)
        assert {tool['name'] for tool in requests[0][1]['tools']} >= {'subagent', 'rg', 'structured_output'}
        failure = host.launch(NativeExecutor('pi', root / 'audit'), replace(role, prompt=HTTP_400_PROMPT),
                              host.sandbox_config(work, root / 'pi-error', root / 'model.sock'))
        assert failure['exit_code'] == 0 and failure['status'] == 'invalid'
        assert [endpoint for endpoint, _ in requests] == ['/v1/messages'] * 3

    version = runner.box.run(['pi', '--version'], timeout=5)
    assert version.returncode == 0 and version.stdout.strip() == b'1.8.0'
    sessions = root / 'pi-state/state/pi/.agent-home/sessions'
    session = next(sessions.glob('*.jsonl'))
    code = '''
const {SessionManager} = await import('file:///pi-runtime/node_modules/@earendil-works/pi-coding-agent/dist/core/session-manager.js');
const session = SessionManager.open('/state/pi/sessions/' + process.argv[1]);
session.appendUsage('fixture', 'gen2', 'gen2-fixture', {
  input: 4, output: 2, cacheRead: 1, cacheWrite: 0, totalTokens: 7,
  cost: {input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0}
});
'''
    appended = runner.box.run(['/node/bin/node', '--input-type=module', '-e', code, session.name], timeout=5)
    assert appended.returncode == 0 and json.loads(session.read_text().splitlines()[-1])['type'] == 'usage'
    host.line('better', parent=seed, error_id='residual')
    best = evaluate(host, package(work / 'better.zip', 'better', .8), 'better')['Candidate']['id']
    now[0] = host.deadline.freeze_at
    for candidate in (best, seed):
        host.promote(candidate)
    host.seal(best, seed)
    accounting = json.loads((host.root / 'COST.json').read_bytes())
    source = accounting['isolated_usage']['sources'][0]
    assert (source['input_tokens'], source['output_tokens'], source['model_calls']) == (11, 6, 3)
    assert source['reconciliation'] == 'covered_by_gateway'
    assert (accounting['input_tokens'], accounting['output_tokens']) == (11, 6)


@pytest.mark.parametrize('limit', ['round-budget', 'wall-clock'])
def test_limit_stops_native_process_and_delivers_frozen_best(case, limit):
    launch, work, root = case
    offset = [0]
    clock = (lambda: offset[0] + time.monotonic()) if limit == 'wall-clock' else (lambda: 0)
    cap = 3 if limit == 'round-budget' else 60
    host, seed = launch(OpsConfig(mode='blind'), LaunchConfig(auth_mode='subscription', executor='codex', turn_seconds=5),
                        clock=clock, budget=cap)
    host.line('better', parent=seed, error_id='residual')
    best = package(work / 'better.zip', 'better', .81)
    result = evaluate(host, best, 'better')
    assert result['status'] == 'promising'
    if limit == 'wall-clock':
        offset[0] += host.deadline.freeze_at - clock() - 3
    code = "from pathlib import Path; import time; Path('started').touch(); time.sleep(6); Path('escaped').touch()"
    role = RoleSpec('hard limit', 'fixture', ('/usr/bin/python3', '-I', '-c', code), FIXTURE_MODEL, 10)
    receipt = host.launch(NativeExecutor('codex', root / 'audit'), role, host.sandbox_config(work, root / 'state', None))
    assert receipt['status'] == 'invalid' and receipt['reason'] == 'timeout'
    assert (work / 'started').is_file() and not (work / 'escaped').exists()
    if limit == 'wall-clock':
        assert not host.ledger.of('final')
        host.closeout()
    final = json.loads((host.root / 'FINAL_SELECTION_RECEIPT.json').read_bytes())
    winner = result['Candidate']['id']
    expected = 'research_budget_exhausted' if limit == 'round-budget' else 'selection'
    assert final['reason'] == expected and final['refs'][0] == winner
    frozen = host.root / 'promoted' / winner / best.name
    assert frozen.read_bytes() == best.read_bytes() and fixture_metadata(frozen)['score'] == .81
    assert (host.root / 'COST.json').is_file()


def test_gen2_imports_do_not_load_legacy_director(tmp_path):
    for package_dir in ('gen2_harness', 'gen2_ops'):
        for source in (REPO / 'integrations' / package_dir).glob('*.py'):
            for node in ast.walk(ast.parse(source.read_text())):
                names = ([alias.name for alias in node.names] if isinstance(node, (ast.Import, ast.ImportFrom)) else [])
                if isinstance(node, ast.ImportFrom):
                    names.append(node.module or '')
                for name in names:
                    tail = name.rsplit('.', 1)[-1]
                    assert tail not in ('director', 'Controller', 'outer_u_v3')
                    if tail.startswith('director_'):
                        assert source.name == 'help_bridge.py' and tail == 'director_help'
    code = '''
import sys
from pathlib import Path
from gen2_harness.host_loop import Host
from integrations.gen2_ops.help_bridge import HelpBridge
HelpBridge(Path(sys.argv[1])).request_help(task_id='fixture', invocation=1, reason='missing input')
assert 'rsi_agent.director' not in sys.modules
assert not any(name.rsplit('.', 1)[-1] == 'outer_u_v3' for name in sys.modules)
'''
    subprocess.run([sys.executable, '-B', '-c', code, str(tmp_path)], cwd=REPO, check=True,
                   env={**os.environ, 'PYTHONPATH': str(REPO / 'integrations') + os.pathsep + os.getenv('PYTHONPATH', '')})
