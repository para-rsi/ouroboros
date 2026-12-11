"""Offline tests for the online Host tool boundary and native Pi loop."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from http.client import HTTPConnection
import json
from pathlib import Path
import socket
from threading import Event
from types import SimpleNamespace

import pytest

from test_gen2_unified_integration import case, package
from test_gen2_gpu_switch import mock_smi
from gen2_harness import gpu_switch, resources
from gen2_harness import contracts
from gen2_harness.contracts import LaunchConfig
from gen2_harness.executor import PI_COMMAND, PI_COMPLETE, NativeExecutor, RoleSpec
from gen2_harness.gpu_switch import GpuSwitch
from gen2_harness.host_tools_server import MAX_REQUEST, HostToolsServer
from gen2_harness.ops_wiring import OpsConfig
from gen2_harness.presets import GpuPolicy, PiPreset
from gen2_harness.sandbox import Sandbox, SandboxConfig
from scripts.gen2_native_precheck import FIXTURE_MODEL, fake_gateway
from scripts.gen2_traffic_run import TRAFFIC_RUNTIME, research


def request(path, endpoint, body=None, *, method='POST', raw=None, headers=None):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(5)
        conn.connect(str(path))
        client = HTTPConnection('localhost')
        client.sock = conn
        client.request(method, endpoint, body=raw if raw is not None else json.dumps(body or {}), headers=headers or {})
        reply = client.getresponse()
        data = reply.read()
        return reply.status, json.loads(data) if data else None


class Judge:
    def __init__(self, lock):
        self.lock = lock

    def run(self, path, identity, mode, _root):
        assert path.is_file()
        return dict(source='sealed-judge', verified=True, lock=self.lock.version, entry=self.lock.entry,
                    mode=mode, identity=identity, queue_prefix_invariant=True)


@pytest.fixture
def start_tools(case):
    launch, work, root = case
    (root / 'briefs').mkdir()

    def start(*, pi=False, gpu=None, relay_audit=None):
        config = LaunchConfig('gateway', executor='pi' if pi else None, require_judge_probe=True,
                              pi_preset=PiPreset(extension_groups=('host-tools',) if pi else ()),
                              gpu_policy=GpuPolicy('single_gpu_passthrough', gpu.index) if gpu else GpuPolicy(),
                              runtime_contract=TRAFFIC_RUNTIME if gpu else '')
        host, t0 = launch(OpsConfig(mode='replay', relay_path=relay_audit), config)
        judge = Judge(host.lock)
        assert host.judge(t0, judge, timeout=5)['status'] == 'ok'
        return HostToolsServer(host, judge, work, root / 'briefs', 5, host.records[t0], 'residual', gpu=gpu)

    return start, work, root


def candidate(work, name='first.zip', score=.75):
    package(work / name, name, score)
    return {'artifact': name, 'entry': name}


def test_routes_request_size_budget_and_feedback(start_tools):
    start, work, root = start_tools
    tools = start()
    params = candidate(work)
    (work / 'oof.csv').write_text('key,score\n1,0.7\n')
    with tools.serve() as path:
        assert path.stat().st_mode & 0o777 == 0o600
        # These requests are rejected from their headers before the server reads any body.
        for method in ('GET', 'PUT', 'HEAD', 'DELETE', 'PATCH', 'CONNECT', 'TRACE'):
            assert request(path, '/tools/budget_status', method=method, raw='')[0] == 403
        for target in ('/tools/budget_status?alias=1', '//tools/budget_status', '/v1/responses'):
            assert request(path, target, raw='')[0] == 403
        assert request(path, '/tools/budget_status', {'unused': 1})[0] == 400
        assert request(path, '/tools/budget_status', raw=b'{}' + b' ' * (MAX_REQUEST - 2))[0] == 200
        assert request(path, '/tools/budget_status', raw='', headers={'Content-Length': str(MAX_REQUEST + 1)})[0] == 413
        assert request(path, '/tools/evaluate_candidate', {**params, 'line_id': 'untrusted'})[0] == 400
        status, before = request(path, '/tools/budget_status')
        assert status == 200 and before['best_s_state'] == .5 and before['evaluations_count'] == 0
        _, feedback = request(path, '/tools/evaluate_candidate',
                              {**params, 'hypothesis': 'changes score', 'competing_explanation': 'noise',
                               'revisit_when': 'a new split', 'oof_path': 'oof.csv'})
        assert feedback['status'] == 'promising' and feedback['judge_status'] == 'ok'
        assert feedback['development_s_state'] == feedback['best_s_state'] == .75
        assert feedback['delta_vs_best'] == .25 and feedback['stalled_evals'] == 0 and feedback['error'] is None
        assert feedback['diff_path'] == f"/briefs/diffs/{feedback['candidate_id']}.diff"
        assert (root / 'briefs/ENTRY.diff').read_bytes() == (root / feedback['diff_path'].lstrip('/')).read_bytes()
        row = tools.host.records[feedback['candidate_id']]
        assert row['hypothesis'] == 'changes score' and row['competing_explanation'] == 'noise'
        assert (tools.host.root / row['Candidate']['oof_path']).read_text() == (work / 'oof.csv').read_text()
        tools.reserve = tools.host.remaining()
        _, exhausted = request(path, '/tools/evaluate_candidate', params)
        assert exhausted['status'] == 'budget_exhausted' and exhausted['remaining_research_seconds'] == 0
        assert exhausted['evaluations_count'] == 1
    assert not path.exists()
    assert len(tools.host.ledger.of('evaluate')) == 2


@pytest.mark.parametrize('score,probe_ok,status', ((.505, True, 'minor_gain'), (.495, True, 'refuted'),
                                                  (.505, False, 'refuted')))
def test_minor_gain_feedback_preserves_ledger_verdict(start_tools, monkeypatch, score, probe_ok, status):
    start, work, _ = start_tools
    tools = start()
    if not probe_ok:
        def reject(*args):
            raise ValueError('fixture queue probe failed')

        monkeypatch.setattr(tools.judge, 'run', reject)
    with tools.serve() as path:
        code, feedback = request(path, '/tools/evaluate_candidate', candidate(work, score=score))
        assert code == 200
        assert feedback['status'] == status and feedback['probe_ok'] is probe_ok
        assert feedback['delta_vs_best'] == pytest.approx(score - .5)
        _, budget = request(path, '/tools/budget_status')
        assert budget['last_evaluation']['status'] == status
    assert tools.host.records[feedback['candidate_id']]['status'] == 'refuted'
    assert tools.host.ledger.of('candidate_feedback')[-1]['status'] == 'refuted'


@pytest.mark.parametrize('field', ('artifact', 'entry', 'oof_path', 'test_pred_path'))
def test_workspace_paths_and_symlinks_are_rejected(start_tools, field):
    start, work, root = start_tools
    tools = start()
    bundle = work / 'bundle'
    bundle.mkdir()
    (bundle / 'run.py').write_text('pass')
    sentinel = root / 'outside.txt'
    sentinel.write_text('private')
    (work / 'alias').symlink_to(sentinel)
    (bundle / 'alias').symlink_to(sentinel)
    params = {'artifact': 'bundle', 'entry': 'run.py'}
    with tools.serve() as path:
        for forbidden in (str(sentinel), '../outside.txt', 'alias'):
            status, reply = request(path, '/tools/evaluate_candidate', {**params, field: forbidden})
            assert status == 200 and reply['status'] == 'invalid' and reply['error'] == 'contract'
            assert reply['candidate_id'] is None and 'private' not in json.dumps(reply)
    assert len(tools.host.records) == 1


def test_live_copy_revalidates_after_the_initial_path_check(start_tools, monkeypatch):
    start, work, root = start_tools
    tools = start()
    params = candidate(work)
    outside = package(root / 'outside.zip', 'private-score', .99)
    original = contracts.copy_live_artifact

    def replace_source(workspace, relative, target, deadline):
        path = workspace / relative
        path.unlink()
        path.symlink_to(outside)
        original(workspace, relative, target, deadline)

    monkeypatch.setattr(contracts, 'copy_live_artifact', replace_source)
    with tools.serve() as path:
        _, result = request(path, '/tools/evaluate_candidate', params)
    assert result['status'] == 'invalid' and result['error'] == 'contract'
    assert result['development_s_state'] is None and len(tools.host.records) == 1


def test_serial_evaluations_keep_budget_status_available(start_tools, monkeypatch):
    start, work, _ = start_tools
    tools = start()
    first, second = candidate(work), candidate(work, 'second.zip', .9)
    entered, release = Event(), Event()
    original = tools.host.evaluate

    def pause(workspace, params, **kwargs):
        if params['artifact'] == first['artifact']:
            entered.set()
            assert release.wait(5)
        return original(workspace, params, **kwargs)

    monkeypatch.setattr(tools.host, 'evaluate', pause)
    with tools.serve() as path, ThreadPoolExecutor() as pool:
        fut1 = pool.submit(request, path, '/tools/evaluate_candidate', first)
        assert entered.wait(3)
        fut2 = pool.submit(request, path, '/tools/evaluate_candidate', second)
        try:
            assert request(path, '/tools/budget_status')[1]['evaluations_count'] == 0
            assert not fut2.done()
        finally:
            release.set()
        _, result1 = fut1.result()
        _, result2 = fut2.result()
    assert result1['best_s_state'] == .75 and result2['best_s_state'] == .9
    assert tools.host.records[result2['candidate_id']]['Candidate']['parent'] == result1['candidate_id']


def test_readonly_tools_socket_and_original_selfcheck(start_tools):
    start, work, root = start_tools
    tools = start()
    sentinel = root / 'host-secret'
    sentinel.write_text('testing only')
    with tools.serve() as path:
        cfg = SandboxConfig(work, root / 'state', {}, tools_socket=path, forbidden=(sentinel,))
        with pytest.raises(ValueError, match='separate UNIX socket'):
            Sandbox(replace(cfg, gateway_socket=path))
        with pytest.raises(ValueError, match='separate UNIX socket'):
            Sandbox(replace(cfg, tools_socket=sentinel))
        plain = Sandbox(SandboxConfig(work, root / 'plain', {}, forbidden=(sentinel,))).selfcheck()
        box = Sandbox(cfg)
        assert box.selfcheck(sentinels={str(sentinel): None}) == plain
        script = r'''
import os, socket
path = '/host-tools.sock'
for mutate in (lambda: os.unlink(path), lambda: os.chmod(path, 0o777)):
    try:
        mutate()
    except OSError:
        pass
    else:
        raise AssertionError('socket mount can be modified')
assert not os.path.exists('/model.sock')
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
    conn.connect(path)
    conn.sendall(b'POST /tools/budget_status HTTP/1.0\r\nContent-Length: 2\r\n\r\n{}')
    assert conn.recv(256).startswith(b'HTTP/1.0 200')
'''
        done = box.run(['/usr/bin/python3', '-I', '-B', '-c', script], timeout=5)
        assert done.returncode == 0, done.stderr
        assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize('cold', (False, True))
def test_real_pi_180_online_evaluates_twice_inside_one_session(start_tools, cold):
    start, work, root = start_tools
    tools = start(pi=True)
    host = tools.host
    attempts = [candidate(work, f'v{version}.zip', score)
                for version, score in enumerate((.4, .45) if cold else (.75, .9), 1)]
    steps = [('budget_status', {}), *(('evaluate_candidate', params) for params in attempts)]
    model_socket = root / 'model.sock'
    role = RoleSpec('offline Pi 1.8.0', 'Run the offline tool test.', PI_COMMAND, FIXTURE_MODEL, 35,
                    pi_api='openai-responses')
    checks = []

    def restart(tokens, baseline):
        stalled = tools.budget_status()['stalled_evals']
        checks.append((tokens, baseline, stalled))
        return stalled >= 2 and tokens > 1.5 * baseline

    with tools.serve() as path, fake_gateway(model_socket, steps=steps, terminal_text=PI_COMPLETE,
                                            token_counts=(3, 3, 9), relay_audit=root / 'relay.jsonl') as requests:
        executor = NativeExecutor('pi', root / 'native', restart_stream=restart)
        turn = host.launch(executor, role, host.sandbox_config(work, root / 'state', model_socket, tools_socket=path))
        assert executor.box.run(['pi', '--version'], timeout=5).stdout.strip() == b'1.8.0'
    assert all(endpoint == '/v1/responses' for endpoint, _ in requests)
    assert {'budget_status', 'evaluate_candidate'} <= set(turn['tools']['used'])
    assert turn['isolation']['readonly_inputs'] and turn['isolation']['network_closed']
    evaluations = host.ledger.of('candidate_feedback')
    assert len(evaluations) == 2 and all(row['judge_status'] == 'ok' for row in evaluations)
    assert checks[:3] == [(3, 3, 0), (3, 3, int(cold)), (9, 3, 2 * int(cold))]
    first, second = (row['candidate_id'] for row in evaluations)
    assert first != second and host.records[first]['Artifact']['sha256'] != host.records[second]['Artifact']['sha256']
    receipt, = host.ledger.of('tool')
    assert receipt['session_id'] and receipt['overlap_seconds'] > 0
    logs = [json.loads(line) for line in Path(receipt['transcript']).read_text().splitlines() if line.startswith('{')]
    assert [event['toolName'] for event in logs if event.get('type') == 'tool_execution_start'] == [
        'budget_status', 'evaluate_candidate', 'evaluate_candidate']
    seal = host.closeout()
    if cold:
        assert turn['reason'] == 'cold_restart' and not turn['research_complete']
        assert seal['selected_primary'] not in (first, second)
    else:
        assert len(requests) == 4 and turn['status'] == 'ok' and turn['research_complete']
        assert first in json.dumps(requests[2][1]) and second in json.dumps(requests[3][1])
        assert seal['selected_primary'] == second


def test_real_pi_180_keeps_context_and_scratch_across_gpu_switch(start_tools, mock_smi, monkeypatch, tmp_path):
    start, work, root = start_tools
    (work / 'candidate').mkdir()
    (work / 'candidate/replay.py').write_text('pass\n')
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    mounted = []

    def devices(policy):
        mounted.append(policy.index)
        return ()  # The real Pi process runs in a CPU-only fixture namespace.

    monkeypatch.setattr(GpuPolicy, 'devices', devices)
    monkeypatch.setattr(gpu_switch, 'sandbox_pids', lambda root: {222} if root else set())
    monkeypatch.setattr(resources, '_scope_limits', lambda _: (False, False))
    monkeypatch.setenv('RSI_GPU_ALLOWED_INDICES', '0,2')
    audit = root / 'audit.relay.jsonl'
    params = dict(session_mode='stream', executor='pi', dry_run=False, pi_api='openai-responses', model=FIXTURE_MODEL)
    model = root / 'model.sock'
    args = SimpleNamespace(**params)
    steps = [('budget_status', {}), ('evaluate_candidate', candidate(work)),
             ('bash', {'command': 'echo checkpoint >/scratch/features; echo work >/work/progress'}),
             ('request_gpu_switch', {'reason': 'Saved checkpoint after GPU contention'}), None,
             ('bash', {'command': 'test "$(cat /scratch/features)" = checkpoint && test -f /work/progress && '
                                   'test "$CUDA_VISIBLE_DEVICES" = GPU-card2 && '
                                   'echo resumed >/scratch/resumed'}),
             ('evaluate_candidate', candidate(work, 'second.zip', .9))]
    with GpuSwitch(0, 'gpu52', leases=tmp_path / 'leases', scheduler=tmp_path / 'reservations') as gpu:
        tools = start(pi=True, gpu=gpu, relay_audit=audit)
        with tools.serve() as socket, fake_gateway(model, steps=steps, terminal_text=PI_COMPLETE,
                                                 relay_audit=audit) as requests:
            research(args, root, scratch, model, socket, tools, None)
        assert gpu.index == 2
    host = tools.host
    first, second = host.ledger.of('tool')
    assert first['session_id'] == second['session_id']
    assert first['gpu_index'] == 0 and second['gpu_index'] == 2
    assert mounted == sorted(mounted) and set(mounted) == {0, 2}
    assert first['usage_owner'] == second['usage_owner']
    receipts = [json.loads(Path(turn['transcript']).with_name('EXECUTION.json').read_text()) for turn in (first, second)]
    assert set(receipts[0]['resources']['cpu_affinity']).isdisjoint(receipts[1]['resources']['cpu_affinity'])
    assert [turn['execution_id'] for turn in receipts] == [first['execution_id'], second['execution_id']]
    assert (scratch / 'resumed').read_text().strip() == 'resumed'
    assert 'switch_scheduled' in json.dumps(requests[4][1])
    resumed = json.dumps(requests[5][1])
    assert 'GPU 0 to GPU 2' in resumed and 'Improve Task 1 TrafficFlowBench' in resumed
    assert resumed.count('Improve Task 1 TrafficFlowBench') == 2
    assert 'traffic-judge-py310' in resumed
    assert [row['execution_id'] for row in host.ledger.of('candidate_feedback')] == [
        first['execution_id'], second['execution_id']]
    seal = host.closeout()
    assert seal['selected_primary_score'] == .9
    report = json.loads((host.root / 'COST.json').read_text())
    assert report['request_count'] == len(requests) == 8
    assert report['input_tokens'] == 24 and report['output_tokens'] == 16
    assert {row['session_id'] for row in report['requests']} == {first['session_id']}
    assert report['isolated_usage']['sources'][0]['reconciliation'] == 'reconciled_zero_tariff'
