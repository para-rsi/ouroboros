"""Check native recovery and the Traffic feedback path with local fixtures."""
from dataclasses import replace
import json
import os
from pathlib import Path
import time

import pytest

from test_gen2_harness import inputs, run
from gen2_harness.contracts import artifact_hash
from gen2_harness.executor import NativeExecutor, RoleSpec
from gen2_harness.host_tools_server import DIFF_LIMIT, HostToolsServer, entry_diff, judge_timeout
from gen2_harness.sandbox import Sandbox
from scripts.gen2_traffic_run import salvage_return


class Probe:
    def __init__(self, lock):
        self.lock = lock

    def run(self, path, identity, mode, _root):
        assert path.is_dir()
        return dict(source='sealed-judge', verified=True, lock=self.lock.version, entry=self.lock.entry,
                    mode=mode, identity=identity, queue_prefix_invariant=True)


@pytest.fixture
def setup_recovery(run, tmp_path):
    host, work, _, _, seed = run
    brief_dir = tmp_path / 'briefs'
    brief_dir.mkdir()
    probe = Probe(host.lock)
    assert host.judge(seed, probe, timeout=5)['probe_ok']
    tools = HostToolsServer(host, probe, work, brief_dir, 200, host.records[seed])
    root = work / 'candidate'
    root.mkdir()
    (root / 'model').mkdir()
    (root / 'mechanism.txt').write_text('A new')
    return tools, root


def revision(root, score, code):
    content = json.dumps(dict(target=score, exact=True))
    (root / 'replay.py').write_text(content)
    (root / 'main').write_text(content)  # This synthetic scorer's normalized fingerprint also reads main.
    (root / 'model/predict.py').write_text(code)


@pytest.mark.parametrize('outer_alarm', (True, False))
def test_timeout_writes_receipt_salvages_fresh_return_and_can_resume(setup_recovery, monkeypatch, tmp_path, outer_alarm):
    tools, candidate = setup_recovery
    host, work = tools.host, tools.work
    revision(candidate, .8, 'first revision\n')
    if outer_alarm:
        original_run = Sandbox.run

        def delayed_local_timer(self, command, *, timeout, **kwargs):
            return original_run(self, command, timeout=timeout + 10 if kwargs.get('transcript') else timeout, **kwargs)

        monkeypatch.setattr(Sandbox, 'run', delayed_local_timer)
    code = """
import json, sys, time
from pathlib import Path
emit = lambda event: print(json.dumps(event), flush=True)
emit(dict(type='thread.started', thread_id='recoverable-thread'))
if 'resume' in sys.argv:
    emit(dict(type='turn.completed', usage=dict(input_tokens=104, output_tokens=12)))
else:
    Path('RETURN.json').write_text(json.dumps(dict(artifact='candidate', entry='replay.py', line_id='turn-1')))
    emit(dict(type='item.completed', usage=dict(input_tokens=71, output_tokens=9)))
    time.sleep(15)
"""
    executor = NativeExecutor('codex', tmp_path / 'audit')
    timeout = 2
    role = RoleSpec('fixture', 'recover completed work', ('/usr/bin/python3', '-I', '-u', '-c', code), 'fixture', timeout)
    tools.begin_turn('interrupted', executor, timeout, f'sha256:{artifact_hash(candidate)}')
    started_ns = time.time_ns()
    result = host.launch(executor, role, host.sandbox_config(work, tmp_path / 'state', None), execution_id='interrupted')
    tools.end_turn()
    assert (result['status'], result['exit_code'], result['session_id']) == ('invalid', 124, 'recoverable-thread')
    assert result['latest_usage'] == {'input_tokens': 71, 'output_tokens': 9}
    native_log = Path(result['transcript'])
    recovered = json.loads(native_log.with_name('EXECUTION.json').read_bytes())
    assert recovered['execution_id'] == native_log.parent.name == result['execution_id']
    assert recovered['session_id'] == result['session_id'] and recovered['input_tokens'] == 71
    assert salvage_return(tools, 'turn-1', result, time.time_ns()) is None
    scored = salvage_return(tools, 'turn-1', result, started_ns)
    assert scored['salvage'] and scored['probe_ok'] and scored['delivery_ready'] is False
    assert scored['development_s_state'] == .8
    row = host.records[scored['candidate_id']]
    assert row['salvage'] and row['execution_id'] == 'interrupted'
    assert row['parent'] != row['workspace_base'] and row['workspace_base'].startswith('sha256:')
    resumed = host.resume(executor, result['session_id'], 'continue the same session', timeout=5)
    assert resumed['status'] == 'ok' and resumed['session_id'] == result['session_id']
    assert host.closeout()['selected_primary'] == scored['candidate_id']


def test_dedup_salvage_and_archived_diff_provenance(setup_recovery):
    tools, candidate = setup_recovery
    host = tools.host
    original_parent = tools.incumbent[0]
    revision(candidate, .52, 'first code\n')
    before = f'sha256:{artifact_hash(candidate)}'
    tools.begin_turn('online', None, 20, before)
    first = tools.evaluate(dict(artifact='candidate', entry='replay.py'))
    assert first['workspace_base'] == before and first['parent'] == original_parent
    revision(candidate, .53, 'second code\n')
    second = tools.evaluate(dict(artifact='candidate', entry='replay.py', error_id='E02'))
    assert second['workspace_base'] == second['parent'] == first['candidate_id']
    archive = tools.brief_dir / 'diffs'
    first_diff = (archive / (first['candidate_id'] + '.diff')).read_bytes()
    second_diff = (archive / (second['candidate_id'] + '.diff')).read_bytes()
    assert b'+first code' in first_diff and b'+second code' not in first_diff
    assert b'-first code' in second_diff and b'+second code' in second_diff
    assert (tools.brief_dir / 'ENTRY.diff').read_bytes() == second_diff
    assert host.lines['online-2']['error_id'] == 'E02' and host.lines['online-1']['error_id'] is None
    assert tools.reserve == 60 and judge_timeout(90) == 270 and judge_timeout(6) == 180
    host.ledger.log('tool', execution_id='online', workspace=str(tools.work), status='invalid', seconds=0, slot_id=None)
    tools.end_turn()
    now = time.time_ns()
    path = tools.work / 'RETURN.json'
    path.write_text(json.dumps(dict(artifact='candidate', entry='replay.py', line_id='turn-1')))
    os.utime(path, ns=(now + 1, now + 1))
    before = len(host.ledger.of('evaluate')), len(host.ledger.of('judge'))
    assert salvage_return(tools, 'turn-1', dict(status='invalid', execution_id='online'), now)['status'] == 'already_evaluated'
    assert (len(host.ledger.of('evaluate')), len(host.ledger.of('judge'))) == before


def test_retry_transient_infrastructure_and_return_small_gain(setup_recovery):
    tools, candidate = setup_recovery
    host = tools.host
    host.launch_config = replace(host.launch_config, distinct_seat_families=False, require_judge_probe=True)
    revision(candidate, .505, 'small gain\n')
    measure = host.evaluator.measure
    broken = True

    def flaky(*args):
        if broken:
            raise RuntimeError('σ' * 900 + ' replay worker unavailable')
        return measure(*args)

    host.evaluator = replace(host.evaluator, measure=flaky)
    request = dict(artifact='candidate', entry='replay.py')
    first = tools.evaluate(request, line='retry')
    assert (first['status'], first['error_stage'], first['error']) == ('invalid', 'development', 'infrastructure')
    assert 'replay worker unavailable' in first['stderr'] and len(first['stderr'].encode()) <= 1024
    broken = False
    second = tools.evaluate(request, line='retry')
    assert second['status'] == 'refuted' and second['probe_ok'] and second['candidate_id'] != first['candidate_id']
    assert second['best_s_state'] == .505
    seal = host.closeout()
    assert len(seal['refs']) == 2 and 'different fingerprints' in seal['seats_why']
    assert seal['seat_acceptance'][second['candidate_id']] == dict(probe_ok=True, delivery_ready=False)


def test_diff_size_and_ingest_diagnostics(tmp_path, setup_recovery):
    tools, current = setup_recovery
    revision(current, .6, 'π' * (DIFF_LIMIT + 1))
    previous = tmp_path / 'previous'
    previous.mkdir()
    (previous / 'replay.py').write_text('pass\n')
    diff = entry_diff(previous, current, 'replay.py', 'replay.py')
    assert len(diff) == DIFF_LIMIT and b'candidate/model/predict.py' in diff
    assert diff.endswith(b'[Diff truncated at 32 KiB]\n')
    path = tools.work / 'RETURN.json'
    path.write_text('{')
    feedback = salvage_return(tools, 'broken', dict(execution_id='broken', status='invalid'), 0)
    assert feedback['salvage'] and feedback['error_stage'] == 'ingest' and feedback['stderr']
