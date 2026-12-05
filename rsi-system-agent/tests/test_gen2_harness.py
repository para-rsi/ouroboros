import json
import os
from dataclasses import replace
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integrations'))

from gen2_harness import contracts
from gen2_harness.briefs import turn_telemetry, write_briefs
from gen2_harness.contracts import Evaluator, Evidence, LaunchConfig, PlatformContract, artifact_hash, check_return, digest
from gen2_harness.executor import RoleSpec
from gen2_harness.gates import Deadline, OpeningInputs, ValidationLock, check_split
from gen2_harness.host_loop import Host
from gen2_harness.hooks import host_tool, record_submission, request_help
from gen2_harness.ledger import Ledger
from gen2_harness.sandbox import SandboxConfig
from scripts import adversarial_split_check


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    locked = tmp_path / 'ruler'
    locked.mkdir()
    for name in ('score.py', 'dependency.py'):
        (locked / name).write_text(name)
    dev, t0 = locked / 'inputs', locked / 'baseline'
    dev.mkdir()
    t0.mkdir()
    for i in range(3):
        (dev / f'{i}.csv').write_text(f'value\n{i}\n')
    manifest = dev / 'manifest.json'
    manifest.write_text(json.dumps({'files': [dict(file=p.name, bytes=p.stat().st_size, sha256=digest(p))
                                              for p in sorted(dev.glob('*.csv'))]}))
    (t0 / 'mechanism.txt').write_text('A seed')
    (t0 / 'main').write_text(json.dumps({'target': .5, 'proxy': .5}))
    (locked / 'T0.json').write_text(json.dumps(dict(status='ready', artifact_sha256=artifact_hash(t0),
                                                  public_snapshot_sha256=digest(manifest))))
    doc = {'version': 1, 'data_version': '2026-dev', 'split_keys': ['time', 'group'],
           'metric': 'raw', 'direction': 'max', 'cutoff': '2026-01-02T00:00:00Z',
           'sha256': {name: digest(locked / name) for name in ('score.py', 'dependency.py', 'inputs/manifest.json')}}
    file = locked / 'VALIDATION_LOCK.json'
    file.write_text(json.dumps(doc))
    monkeypatch.setattr(adversarial_split_check, 'run_adversarial_split_check',
                        lambda *a, **kw: {'status': 'ok', 'auc': .52})
    return locked, file, doc


def opening_options(root, now, **options):
    split = tuple(root / 'inputs' / f'{index}.csv' for index in range(2))
    defaults = dict(opening=OpeningInputs(root / 'inputs/manifest.json', root / 'T0.json', root / 'baseline', 'main'),
                    launch_config=LaunchConfig(auth_mode='gateway'), error_ids=['E01', 'E02'], research_refs={'R1': 'E01'},
                    min_effect=.01, budget_seconds=300, clock=lambda: now[0])
    return split, {**defaults, **options}


@pytest.fixture
def run(tmp_path, inputs):
    root, file, _ = inputs
    now = [0]
    work = tmp_path / 'work'
    work.mkdir()

    def classify(path):
        return tuple((path / 'mechanism.txt').read_text().split()) if path.is_dir() else ('file', 'file-entry')

    def evaluate(path, parent, entry, mode):
        spec = json.loads((path / entry if path.is_dir() else path).read_text())
        if spec.pop('timeout', False):
            raise subprocess.TimeoutExpired('judge-fixture', 1)
        if marker := spec.pop('after_delay', None):
            subprocess.run([sys.executable, '-c', 'import sys,time;from pathlib import Path;'
                            'time.sleep(.8);Path(sys.argv[1]).touch()', marker], check=True)
        if mode == 're-measure':
            spec['interval'] = [.02, .04]
        if parent and (spec.get('exact') or spec.get('interval') is not None):
            spec.setdefault('parent_sha256', artifact_hash(parent))
            spec.setdefault('ruler', 'independent_holdout' if 'target' in spec else 'local_proxy')
        return Evidence(**spec)

    def normalize(path):
        fields = (path / 'main').read_text() if path.is_dir() else path.read_text()
        return ' '.join(classify(path)) + json.dumps(json.loads(fields), sort_keys=True)

    lock = ValidationLock.open(file, root, 'score.py')
    evaluator = Evaluator('score.py', evaluate, classify, normalize)
    split, options = opening_options(root, now)
    host = Host(tmp_path / 'host', lock, evaluator, split, Deadline(7200), **options)

    def submit(name, *, line=None, family='A', mech=None, revision_of=None, execution_id=None, **scores):
        art = work / name
        art.mkdir()
        (art / 'mechanism.txt').write_text(f'{family} {mech or name}')
        (art / 'main').write_text(json.dumps(scores))
        return host.evaluate(work, {'artifact': name, 'entry': 'main', 'line_id': line or name},
                             revision_of=revision_of, execution_id=execution_id)

    host.line('seed')
    shutil.copytree(options['opening'].t0_artifact, work / 'seed')
    baseline = host.evaluate(work, {'artifact': 'seed', 'entry': 'main', 'line_id': 'seed'})['Candidate']['id']
    yield host, work, now, submit, baseline
    host.ledger.ownership.close()


@pytest.mark.parametrize('key,value', [('direction', 'bigger'), ('cutoff', '2026-01-01'),
                                       ('split_keys', []), ('data_version', ''), ('sha256', {})])
def test_incomplete_validation_lock_fails(inputs, key, value):
    root, file, doc = inputs
    file.write_text(json.dumps({**doc, key: value}))
    with pytest.raises(ValueError):
        ValidationLock.open(file, root, 'score.py')


@pytest.mark.parametrize('name', ['score.py', 'dependency.py', 'VALIDATION_LOCK.json'])
def test_locked_bytes_checked_at_use(inputs, name):
    root, file, _ = inputs
    lock = ValidationLock.open(file, root, 'score.py')
    with (root / name).open('a') as fh:
        fh.write('changed')
    with pytest.raises(ValueError, match='changed'):
        lock.verify()


@pytest.mark.parametrize('status,auc', [('blocked', .99), ('timeout', None), ('error', None), ('ok', float('nan'))])
def test_split_failure_is_closed(monkeypatch, status, auc):
    monkeypatch.setattr(adversarial_split_check, 'run_adversarial_split_check', lambda *a, **kw: {'status': status, 'auc': auc})
    with pytest.raises(ValueError, match='split check failed'):
        check_split(Path('train'), Path('dev'))


def test_deadline_live_and_replay():
    assert Deadline(7200).phase(3599) == 'research'
    assert Deadline(7200).phase(3600) == 'sealed'
    assert Deadline(7200).phase(7200) == 'expired'
    live = Deadline(28_800, replay=False, seal_window=1800, competition_end=500_000)
    assert live.freeze_at == 27_000 and live.phase(0) == 'research'
    assert live.phase(27_000) == 'sealed' and live.phase(28_800) == 'expired'
    assert live.final_phase(28_800) == 'research' and live.final_phase(500_000 - 48 * 3600) == 'sealed'
    assert live.final_phase(500_000) == 'expired'
    assert Deadline(28_800, replay=False).seal_window == 1800
    with pytest.raises(ValueError, match='competition freeze'):
        Deadline(28_800, replay=False, final_freeze_window=24 * 3600)


@pytest.mark.parametrize('patch', [{'score': .9}, {'parent': 'spoof'}, {'entry_sha256': 'fake'},
                                  {'artifact': '../ruler'}, {'entry': '/etc/passwd'}, {'evidence': ['../ruler/score.py']},
                                  {'oof_path': '../ruler/score.py'}, {'test_pred_path': 'missing.csv'},
                                  {'oof_path': 'seed'}, {'revisit_when': ['more rows']}])
def test_agent_cannot_write_authority_fields_or_escape(run, patch):
    host, work, _, _, _ = run
    row = host.evaluate(work, {**{'artifact': 'seed', 'entry': 'main', 'line_id': 'seed'}, **patch})
    assert row['status'] == 'invalid' and row['Candidate'] is None
    assert row['Evidence']['invalid'] == 'contract'


def test_symlink_is_rejected_by_shared_cli(run):
    _, work, _, _, _ = run
    (work / 'seed' / 'outside').symlink_to('/etc/passwd')
    request = {'artifact': 'seed', 'entry': 'main', 'line_id': 'seed'}
    (work / 'RETURN.json').write_text(json.dumps(request))
    with pytest.raises(ValueError, match='regular files'):
        check_return(work, request)
    result = subprocess.run([sys.executable, '-m', 'gen2_harness.selfcheck', str(work)], capture_output=True,
                            env={'PYTHONPATH': str(Path(__file__).resolve().parents[1] / 'integrations')})
    assert result.returncode == 1 and b'regular files' in result.stderr
    (work / 'seed' / 'outside').unlink()
    result = subprocess.run([sys.executable, '-m', 'gen2_harness.selfcheck', str(work)], capture_output=True,
                            env={'PYTHONPATH': str(Path(__file__).resolve().parents[1] / 'integrations')})
    assert result.returncode == 0 and json.loads(result.stdout)['entry_sha256'] == digest(work / 'seed/main')


def test_own_parent_interval_attribution_and_remeasurement(run):
    host, _, _, submit, t0 = run
    host.line('public', parent=t0, error_id='E01', origin='public', source='frozen publication')
    public = submit('public', target=.45, proxy=.46, exact=True)
    parent = public['Candidate']['id']
    assert public['status'] == 'refuted' and public['attribution']['public_absorption_delta'] == pytest.approx(-.05)
    host.line('internal', parent=parent, error_id='E01', ablation=True)
    tried = submit('internal', target=.48, proxy=.48, interval=[-.02, .05])
    identifier = tried['Candidate']['id']
    assert tried['status'] == 'inconclusive' and tried['delta_from_own_parent'] == pytest.approx(.03)
    assert tried['attribution'] == {'internal_ablation_delta': pytest.approx(.03),
                                   'matched_parent_sha256': public['Artifact']['sha256']}
    with pytest.raises(ValueError, match='different actions'):
        host.remeasure(identifier, if_positive='keep', if_negative=' keep ')
    again = host.remeasure(identifier, if_positive='promote', if_negative='drop')
    assert again['status'] == 'inconclusive' and again['mode'] == 're-measure'
    assert again['Artifact'] == tried['Artifact'] and again['Candidate'] == tried['Candidate']
    assert tuple(again['measurement']['interval']) == (.02, .04)
    assert again['Evidence']['interval'] == (-.02, .05)
    host.remeasure(identifier, if_positive='promote', if_negative='drop')
    with pytest.raises(ValueError, match='re-measurement limit'):
        host.remeasure(identifier, if_positive='promote', if_negative='drop')
    assert len([row for row in host.ledger.of('evaluate') if row['Candidate']['id'] == identifier]) == 3
    refined = submit('revision', line='internal', target=.49, exact=True, revision_of=identifier)
    assert refined['mode'] == 'refine' and refined['Candidate']['parent'] == parent


def test_invalid_infrastructure_does_not_refute_or_count_as_conversion(run):
    host, _, _, submit, t0 = run
    host.line('bad', parent=t0, error_id='E01', refs=[{'id': 'R1', 'error_id': 'E01'}])
    exc = submit('bad', timeout=True)
    assert exc['status'] == 'invalid' and exc['Evidence']['invalid'] == 'infrastructure'
    assert exc['delta_from_own_parent'] is None and exc['attribution'] is None
    canaries = host.ledger.canaries()
    assert canaries['harness_friction'] == {'failures': 1, 'attempts': 2, 'rate': .5}
    assert canaries['research_conversion']['validation_rate'] == 0
    assert json.loads((host.root / 'CANARIES.json').read_text()) == canaries


def test_exploration_target_lineage_actual_mechanism_and_expiration(run):
    host, work, now, submit, t0 = run
    with pytest.raises(ValueError, match='residual'):
        host.line('madeup', parent=t0, error_id='invented')
    with pytest.raises(ValueError, match='does not address'):
        host.line('bad-ref', parent=t0, error_id='E02', refs=[{'id': 'R1', 'error_id': 'E02'}])
    host.line('slot', parent=t0, error_id='E01')
    host.line('second', parent=t0, error_id='E02')
    with pytest.raises(ValueError, match='ancestor'):
        host.explore('slot', 'seed', 're-run baseline', seconds=5)
    with pytest.raises(ValueError, match='affordable'):
        host.explore('slot', 'orthogonal', 'too large', seconds=500)
    slot = host.explore('slot', 'orthogonal', 'paired dev', seconds=5)
    with pytest.raises(ValueError, match='in use'):
        host.explore('second', 'other', 'another', seconds=2)
    trial, executor = run_turn(host, work, slot)
    assert executor.timeout <= 5 and trial['slot_id'] == slot['id']
    assert submit('tiny_tweak', line='slot', mech='seed', target=.51, execution_id=trial['execution_id'])['status'] == 'invalid'
    now[0] = 5
    assert host.active_exploration() is None
    with pytest.raises(ValueError, match='same parent'):
        host.explore('second', 'orthogonal', 'rename probe', seconds=10)
    host.explore('second', 'other', 'orthogonal slice', seconds=100)
    host.ledger.log('tool', status='ok', seconds=300)
    assert host.active_exploration() is None
    assert host.ledger.canaries()['research_conversion']['opportunities'] == 2


@pytest.mark.parametrize('agree,warning,allowed', [(True, False, True), (False, True, False)])
def test_calibration_uses_eight_distinct_same_parent_pairs(run, agree, warning, allowed):
    host, _, now, submit, t0 = run
    for index in range(8):
        line = f'pair{index}'
        host.line(line, parent=t0, error_id='E01')
        submit(line, target=.6, proxy=.6 if agree else .4, exact=True)
        if index == 6:
            assert host.ledger.calibration(t0, host.records)['status'] == 'uncalibrated'
    report = host.ledger.calibration(t0, host.records)
    assert report['pairs'] == 8 and report['warning'] is warning
    assert report['agreement'] == float(agree)
    host.line('proxy', parent=t0, error_id='E01')
    proxy = submit('proxy', proxy=.7, exact=True)['Candidate']['id']
    now[0] = 3600
    if allowed:
        assert host.promote(proxy).is_dir()
    else:
        with pytest.raises(ValueError, match='calibrated proxy'):
            host.promote(proxy)


def test_hash_portfolio_and_freeze(run):
    host, work, now, submit, t0 = run
    ids = {}
    for line, family, mechanism, score in [('stable', 'A', 'core', .8), ('alias', 'A', 'core', .8),
                                           ('same_family', 'A', 'variant', .7), ('diverse', 'B', 'new', .6)]:
        host.line(line, parent=t0, error_id='E01')
        row = submit(line, family=family, mech=mechanism, target=score, proxy=score, exact=True)
        ids[line] = row['Candidate']['id']
    with pytest.raises(ValueError, match='sealed window'):
        host.promote(ids['stable'])
    now[0] = 3600
    with pytest.raises(ValueError, match='research window'):
        host.line('late', parent=t0, error_id='E01')
    (work / 'alias/main').write_text((work / 'alias/main').read_text() + '\n')
    with pytest.raises(ValueError, match='SHA-256 differ'):
        host.promote(ids['stable'], work / 'alias')
    promoted = host.promote(ids['stable'])
    with pytest.raises(ValueError, match='fingerprint'):
        host.promote(ids['alias'])
    host.promote(ids['same_family'])
    host.promote(ids['diverse'])
    with pytest.raises(ValueError, match='distinct verified families'):
        host.seal(ids['stable'], ids['same_family'])
    with pytest.raises(ValueError, match='best eligible'):
        host.seal(ids['diverse'], ids['stable'])
    (promoted / 'main').write_text('tampered')
    with pytest.raises(ValueError, match='promoted artifact changed'):
        host.seal(ids['stable'], ids['diverse'])
    shutil.copy2(host._frozen(host.records[ids['stable']]) / 'main', promoted / 'main')
    final = host.seal(ids['stable'], ids['diverse'])
    assert final['refs'] == [ids['stable'], ids['diverse']]
    assert json.loads((host.root / 'FINAL_SELECTION_RECEIPT.json').read_text()) == final
    with pytest.raises(ValueError, match='sealed window'):
        host.promote(ids['stable'])


def test_selection_loss_retains_best_valid_score_seen(run):
    host, _, _, submit, t0 = run
    host.line('uncertain', parent=t0, error_id='E01')
    best = submit('uncertain', target=.90)
    assert best['status'] == 'inconclusive'
    host.line('verified', parent=t0, error_id='E01')
    selected = submit('verified', family='B', target=.75, exact=True)
    host.line('other-ruler', parent=t0, error_id='E01')
    submit('other-ruler', proxy=.99, exact=True)
    final = host.closeout()
    assert final['best_seen_candidate'] == best['Candidate']['id']
    assert final['selected_primary'] == selected['Candidate']['id'] == final['refs'][0]
    assert final['selection_loss'] == pytest.approx(.15)


def test_selection_loss_minimizes_only_probe_accepted_scores(tmp_path):
    ledger = Ledger(tmp_path / 'host')
    for ref, score, probe in [('invalid-delivery', .1, 'invalid'), ('best', .2, 'ok'), ('selected', .3, 'ok')]:
        ledger.log('evaluate', Candidate={'id': ref}, Evidence={'target': score}, status='inconclusive', opportunities=[])
        ledger.log('judge', candidate_id=ref, mode='probe', status=probe)
    result = ledger.selection_accounting(dict(ref='selected', ruler='target', public_score=.3), -1, require_probe=True)
    assert result['best_seen_candidate'] == 'best'
    assert result['selection_loss'] == pytest.approx(.1)
    ledger.ownership.close()


def test_help_plugin_and_measured_brief(tmp_path):
    case = tmp_path / 'case'
    brief = write_briefs(case, [('north', 2), ('north', -4), ('less', 1), ('less', float('nan'))], source='development')
    assert brief == {'E01': ('north', 2, -1, 3), 'E02': ('less', 1, 1, 1)}
    assert 'north | 2 | -1.0000' in (case / 'DEV_BRIEF.md').read_text()
    events = []
    fn = host_tool('gen2_harness.hooks', 'request_help')
    help_record = fn(case, 'job', 'line', 'score tool timed out', hook=events.append)
    assert events == [help_record] and help_record['status'] == 'open' and help_record['task_id'] == 'job'
    assert json.loads((case / 'control/HELP_REQUESTS.jsonl').read_text()) == help_record
    assert fn is request_help


def test_host_reopens_same_run_with_lineage(run):
    host, _, now, _, t0 = run
    split, options = opening_options(host.lock.root, now)
    args = (host.root, host.lock, host.evaluator, split, host.deadline)
    with pytest.raises(BlockingIOError):
        Host(*args, **options)
    host.ledger.ownership.close()
    opened = Host(*args, **options)
    try:
        assert opened.records[t0]['Candidate']['line_id'] == 'seed'
        assert opened.lines['seed']['parent'] is None
    finally:
        opened.ledger.ownership.close()


def test_seed_line_is_frozen_and_agent_evidence_is_copied(run):
    host, work, _, submit, t0 = run
    spoof = submit('replacement', line='seed', target=.99, exact=True)
    assert spoof['status'] == 'invalid' and 'sealed artifact' in spoof['Evidence']['diagnostic']
    host.line('legit', parent=t0, error_id='E01')
    candidate = work / 'legit'
    candidate.mkdir()
    (candidate / 'mechanism.txt').write_text('B honest')
    (candidate / 'main').write_text('{"target":0.66,"exact":true}')
    (work / 'notes.md').write_text('paired residual observations')
    receipt = host.evaluate(work, {'line_id': 'legit', 'artifact': 'legit', 'entry': 'main', 'evidence': ['notes.md']})
    (work / 'notes.md').write_text('edited after return')
    assert (host.root / receipt['Candidate']['agent_evidence'][0]).read_text() == 'paired residual observations'


def test_experiment_notes_and_predictions_survive_workspace_edits(run):
    host, work, _, _, t0 = run
    host.line('trial', parent=t0, error_id='E01', competing_explanation='calendar', revisit_when='more weekdays')
    assert host.ledger.of('line')[-1]['competing_explanation'] == 'calendar'
    request = dict(line_id='trial', artifact='candidate.py', entry='candidate.py', oof_path='valid.csv',
                   test_pred_path='test.csv', competing_explanation='station mix', revisit_when='new time fold')
    failed = host.evaluate(work, request)
    assert failed['status'] == 'invalid' and failed['revisit_when'] == 'new time fold'
    (work / 'candidate.py').write_text('{"target":0.77}')
    (work / 'valid.csv').write_text('fold,id,pred\n2,17,0.1\n')
    (work / 'test.csv').write_text('id,pred\n18,0.2\n')
    (work / 'linked.csv').symlink_to(work / 'valid.csv')
    assert host.evaluate(work, {**request, 'oof_path': 'linked.csv'})['status'] == 'invalid'
    receipt = host.evaluate(work, request)
    assert receipt['status'] == 'inconclusive'
    for key in ('oof_path', 'test_pred_path'):
        source = work / request[key]
        original = source.read_bytes()
        source.unlink()
        assert (host.root / receipt['Candidate'][key]).read_bytes() == original
    assert host.ledger.of('evaluate')[-1]['competing_explanation'] == 'station mix'
    assert host.ledger.of('line')[-1]['revisit_when'] == 'more weekdays'
    assert host.ledger.of('evaluate')[-1]['revisit_when'] == 'new time fold'


def test_platform_confirmation_counts_once_after_seal(run):
    host, _, now, submit, t0 = run
    host.line('next', parent=t0, error_id='E01', refs=[{'id': 'R1', 'error_id': 'E01'}])
    new = submit('next', family='B', target=.61, exact=True)['Candidate']['id']
    sends = []

    def deliver(path, identity, send_id):
        assert path.is_relative_to(host.root / 'promoted')
        assert identity['sha256'] == artifact_hash(path)
        sends.append(send_id)
        return dict(send_id=send_id, receipt_ref='platform-id')

    with pytest.raises(ValueError, match='sealed seat'):
        record_submission(host.ledger, new, deliver)
    now[0] = 3600
    host.promote(new)
    host.promote(t0)
    host.seal(new, t0)
    assert host.ledger.canaries()['research_conversion']['submitted'] == 0
    with pytest.raises(ValueError, match='trusted sender'):
        record_submission(host.ledger, new, 'platform-id')
    with pytest.raises(ValueError, match='this Host send'):
        record_submission(host.ledger, new, lambda *_: {'send_id': 'wrong', 'receipt_ref': 'forged'})
    confirmed = record_submission(host.ledger, new, deliver)
    assert record_submission(host.ledger, new, deliver) == confirmed
    assert confirmed['send_id'] == host.ledger.of('send')[0]['send_id'] == sends[0] and len(sends) == 1
    assert len(host.ledger.of('submission')) == 1
    assert host.ledger.canaries()['research_conversion']['submitted'] == 1
    with pytest.raises(ValueError, match='different candidate'):
        record_submission(host.ledger, t0, deliver)


def test_research_refs_can_bind_new_development_findings(run):
    host, _, _, _, t0 = run
    host.line('discovery', parent=t0, error_id='E01',
              refs=[{'id': 'trial-notebook', 'error_id': 'E01', 'source': 'sealed public notebook'}])
    host.line('reuse', parent=t0, error_id='E01', refs=[{'id': 'trial-notebook', 'error_id': 'E01'}])
    with pytest.raises(ValueError, match='does not address'):
        host.line('misbound', parent=t0, error_id='E02',
                  refs=[{'id': 'trial-notebook', 'error_id': 'E02', 'source': 'different source'}])
    assert host.ledger.canaries()['research_conversion']['opportunities'] == 1


@pytest.mark.parametrize('change', ['split-selection', 'split-options', 'split-bytes', 'manifest', 't0-receipt', 't0-bytes',
                                    't0-entry', 'auth'])
def test_opening_receipt_rejects_drift_on_resume(run, change):
    host, _, now, _, _ = run
    root = host.lock.root
    split, options = opening_options(root, now)
    binding = host.ledger.of('start')[0]['binding']
    assert binding['inputs']['t0_receipt_sha256'] == digest(root / 'T0.json')
    assert binding['inputs']['split'][0]['files'] == {'0.csv': digest(split[0])}
    if change == 'split-selection':
        split = (split[0], split[1].with_name('2.csv'))
    if change == 'split-options':
        options['split_options'] = {'seed': 7}
    if change == 'split-bytes':
        split[0].write_text('value\n9\n')
    if change == 'manifest':
        (root / 'inputs/manifest.json').write_text('{}')
    if change == 't0-receipt':
        path = root / 'T0.json'
        path.write_text(path.read_text() + '\n')
    if change == 't0-bytes':
        (root / 'baseline/main').write_text('{}')
    if change == 't0-entry':
        options['opening'] = replace(options['opening'], t0_entry='mechanism.txt')
    if change == 'auth':
        options['launch_config'] = LaunchConfig(auth_mode='subscription')
    host.ledger.ownership.close()
    with pytest.raises(ValueError, match='changed|differ|cannot change'):
        Host(host.root, host.lock, host.evaluator, split, host.deadline, **options)


def test_explicit_launch_config_keeps_platform_hooks_optional():
    cfg = LaunchConfig(auth_mode='subscription', platform_contract=PlatformContract('darvin', evidence='judge:v1'))
    assert cfg.preferred_gpu_host == 'gpu52' and cfg.platform_contract.evidence == 'judge:v1'
    assert LaunchConfig(auth_mode='gateway', preferred_gpu_host='gpu16').preferred_gpu_host == 'gpu16'
    with pytest.raises(TypeError):
        LaunchConfig()
    with pytest.raises(ValueError, match='auth mode'):
        LaunchConfig(auth_mode='unknown')


class StubTurn:
    def __init__(self, delay=0):
        self.session_id = uuid4().hex
        self.delay = delay

    def isolated_launch(self, role, config):
        self.timeout = role.timeout
        time.sleep(self.delay)
        return {'status': 'ok', 'session_id': self.session_id}

    def resume(self, session_id, prompt, *, timeout):
        assert session_id == self.session_id
        self.timeout = timeout
        return {'status': 'ok', 'session_id': session_id}


def run_turn(host, work, slot=None, delay=0):
    runner = StubTurn(delay)
    receipt = host.launch(runner, RoleSpec('probe', 'CPU fixture', ('/usr/bin/true',), 'fixture', 5),
                          SandboxConfig(work, work.parent / 'fixture-state', {}), slot_id=slot['id'] if slot else None)
    return receipt, runner


def test_exploration_binds_turn_resume_and_valid_receipt(run):
    host, work, now, submit, t0 = run
    host.line('probe', parent=t0, error_id='E01')
    slot = host.explore('probe', 'new', 'one paired probe', seconds=3)
    launch, runner = run_turn(host, work, slot)
    now[0] = 1
    with pytest.raises(ValueError, match='original Host slot'):
        host.resume(runner, launch['session_id'], 'invalid')
    resume = host.resume(runner, launch['session_id'], 'measure', slot_id=slot['id'])
    assert runner.timeout <= 2 and resume['slot_id'] == slot['id']
    row = submit('valid', line='probe', mech='new', target=.7, exact=True, execution_id=resume['execution_id'])
    assert row['status'] == 'promising' and row['slot_id'] == slot['id']
    assert row['execution_id'] == resume['execution_id'] and row['opportunities'] == slot['opportunities']
    assert host.active_exploration() is None
    assert host.ledger.canaries()['research_conversion']['validated'] == 1


def test_late_exploration_return_cannot_convert(run):
    host, work, now, submit, t0 = run
    host.line('probe', parent=t0, error_id='E01')
    slot = host.explore('probe', 'new', 'one paired probe', seconds=3)
    turn, _ = run_turn(host, work, slot)
    now[0] = slot['until']
    late = submit('late', line='probe', mech='new', target=.7, exact=True, execution_id=turn['execution_id'])
    assert late['status'] == 'invalid' and late['slot_id'] == slot['id'] and late['opportunities'] == []
    assert host.active_exploration() is None
    assert host.ledger.canaries()['research_conversion']['validated'] == 0


def test_exploration_cannot_repeat_same_frozen_parent_via_another_id(run):
    host, _, now, submit, t0 = run
    parents = []
    for name in ('prior-a', 'prior-b'):
        host.line(name, parent=t0, error_id='E01')
        parents.append(submit(name, mech='shared', target=.55, exact=True))
    assert parents[0]['Artifact'] == parents[1]['Artifact'] and parents[0]['Candidate']['id'] != parents[1]['Candidate']['id']
    host.line('probe-a', parent=parents[0]['Candidate']['id'], error_id='E01')
    host.line('probe-b', parent=parents[1]['Candidate']['id'], error_id='E01')
    slot = host.explore('probe-a', 'new', 'measure', seconds=3)
    now[0] = slot['until']
    with pytest.raises(ValueError, match='same parent'):
        host.explore('probe-b', 'new', 'same probe', seconds=3)


def test_same_line_reuses_normalized_receipt_with_and_without_revision(run):
    host, _, _, submit, t0 = run
    host.line('line', parent=t0, error_id='E01')
    original = submit('original', line='line', mech='same', target=.52, interval=[-.02, .04])
    ref = original['Candidate']['id']
    equivalent = submit('equivalent', line='line', mech='same', interval=[-.02, .04], target=.52)
    revision = submit('revision', line='line', mech='same', target=.52, interval=[-.02, .04], revision_of=ref)
    assert equivalent == revision == original
    assert len(host.ledger.of('evaluate')) == 2 and len(host.ledger.of('reuse')) == 2
    assert host.remeasure(ref, if_positive='keep', if_negative='drop')['status'] == 'inconclusive'


@pytest.mark.parametrize('operation', ['native', 'judge'])
def test_budget_timeout_invalidates_and_auto_seals_best_verified_artifact(run, operation):
    host, work, _, submit, t0 = run
    host.line('best', parent=t0, error_id='E01')
    best = submit('best', target=.8, exact=True)['Candidate']['id']
    host.budget = host.budget - host.remaining() + .25
    started = time.monotonic()
    marker = work / 'judge-child-finished'
    if operation == 'native':
        result, _ = run_turn(host, work, delay=2)
    else:
        host.line('slow', parent=t0, error_id='E01')
        result = submit('slow', target=.99, exact=True, after_delay=str(marker))
        assert result['Evidence']['invalid'] == 'budget'
    assert time.monotonic() - started < 1.0 and result['status'] == 'invalid'
    final = host.ledger.of('final')[-1]
    assert final['reason'] == 'research_budget_exhausted' and final['refs'] == [best]
    assert final['seats'][best]['sha256'] == artifact_hash(host.root / 'promoted' / best)
    if operation == 'judge':
        time.sleep(.85)
        assert not marker.exists()


def test_expiry_falls_back_to_t0_when_no_candidate_is_better(run):
    host, work, _, _, t0 = run
    host.budget = host.budget - host.remaining() + .06
    result, _ = run_turn(host, work, delay=1)
    assert result['status'] == 'invalid'
    assert host.ledger.of('final')[-1]['refs'] == [t0]


@pytest.mark.parametrize('interval,exact', [([.02, .04], False), (None, True)])
def test_proxy_uncertainty_cannot_classify_target_evidence(run, interval, exact):
    host, _, now, submit, t0 = run
    host.line('wrong-ruler', parent=t0, error_id='E01')
    receipt = submit('wrong-ruler', proxy=.53, target=.49, interval=interval, exact=exact, ruler='local_proxy')
    assert receipt['status'] == 'promising' and receipt['ruler'] == 'proxy'
    assert receipt['delta_from_own_parent'] == pytest.approx(.03) and not host._eligible(receipt, 'target')
    now[0] = 3600
    with pytest.raises(ValueError, match='promotion requires'):
        host.promote(receipt['Candidate']['id'])


def test_comparison_against_wrong_frozen_parent_is_invalid(run):
    host, _, _, submit, t0 = run
    host.line('wrong-parent', parent=t0, error_id='E01')
    row = submit('wrong-parent', target=.9, exact=True, parent_sha256='different')
    assert row['status'] == 'invalid' and 'frozen parent' in row['Evidence']['diagnostic']


def test_calibration_discards_dual_ties_penalizes_one_sided_ties_and_dedups(run):
    host, _, _, submit, t0 = run
    for index in range(8):
        line = f'tie{index}'
        host.line(line, parent=t0, error_id='E01')
        submit(line, target=.5, proxy=.5, exact=True)
    assert host.ledger.calibration(t0, host.records) == dict(pairs=0, agreement=None, warning=False, status='uncalibrated')
    for index in range(9):
        line = f'delta{index}'
        host.line(line, parent=t0, error_id='E01')
        submit(line, mech=f'delta{min(index, 7)}', target=.6, proxy=.5 if index < 3 else .6, exact=True)
    report = host.ledger.calibration(t0, host.records)
    assert report == dict(pairs=8, agreement=5/8, warning=True, status='uncalibrated')


def test_artifact_type_empty_directory_and_staging_entry_are_bound(run):
    host, work, now, _, t0 = run
    t0_path = host._frozen(host.records[t0])
    copy = work / 'copy'
    shutil.copytree(t0_path, copy)
    assert artifact_hash(copy) == artifact_hash(t0_path)
    (copy / 'empty').mkdir()
    assert artifact_hash(copy) != artifact_hash(t0_path)
    # This standalone file reproduced the old untyped directory digest.
    serialized = json.dumps([(p.name, digest(p), p.stat().st_mode & 0o111)
                             for p in sorted(t0_path.iterdir())], separators=(',', ':'))
    payload = work / 'standalone'
    payload.write_text(serialized)
    assert artifact_hash(payload) != artifact_hash(t0_path)

    host.line('file', parent=t0, error_id='E01')
    payload = work / 'result.py'
    payload.write_text('{"target":0.7,"exact":true}')
    row = host.evaluate(work, {'artifact': payload.name, 'entry': payload.name, 'line_id': 'file'})
    new = row['Candidate']['id']
    now[0] = 3600
    with pytest.raises(ValueError, match='SHA-256 differ'):
        host.promote(t0, copy)
    with pytest.raises(ValueError, match='artifact type'):
        host.promote(t0, payload)
    staged = host.promote(new)
    host.promote(t0)
    seal = host.seal(new, t0)
    assert staged.name == 'result.py'
    assert seal['seats'][new] == dict(kind='file', entry='result.py', sha256=artifact_hash(staged),
                                      entry_sha256=digest(staged))
    staged.write_text('changed after seal')
    with pytest.raises(ValueError, match='SHA-256 differ'):
        record_submission(host.ledger, new, lambda *_: pytest.fail('drifted staging file sent'))


def test_trusted_judge_rejects_forgery_and_only_releases_after_both_arms_seal(run):
    host, _, now, submit, t0 = run
    host.line('alternate', parent=t0, error_id='E01')
    ref = submit('alternate', family='B', target=.7, exact=True)['Candidate']['id']

    class Judge:
        lock = host.lock
        source = 'sealed-judge'

        def run(self, path, identity, mode, root):
            assert path.is_relative_to(root / ('promoted' if mode == 'final' else 'artifacts'))
            receipt = dict(source=self.source, verified=True, lock=self.lock.version, mode=mode,
                           entry=self.lock.entry, identity=identity)
            if mode == 'final':
                receipt['score'] = .42
            return receipt

    judge = Judge()
    probe = host.judge(ref, judge, timeout=2)
    assert probe['status'] == 'ok' and 'score' not in probe['receipt']
    judge.source = 'synthetic'
    assert host.judge(ref, judge, timeout=2)['status'] == 'invalid'
    judge.source = 'sealed-judge'
    peer = host.root / 'peer-final.json'
    with pytest.raises(ValueError, match='embargo'):
        host.judge(ref, judge, timeout=2, peer_final=peer, reveal_at=3601)
    now[0] = 3600
    host.promote(ref)
    host.promote(t0)
    final = host.seal(ref, t0)
    with pytest.raises(ValueError, match='embargo'):
        host.judge(ref, judge, timeout=2, peer_final=peer, reveal_at=3601)
    now[0] = 3601
    peer.write_text(json.dumps(final))
    with pytest.raises(ValueError, match='other arm'):
        host.judge(ref, judge, timeout=2, peer_final=peer, reveal_at=3601)
    peer.write_text(json.dumps(dict(kind='final', lock=host.lock.version, seats={'peer-seat': final['seats'][t0]})))
    result = host.judge(ref, judge, timeout=2, peer_final=peer, reveal_at=3601)
    assert result['status'] == 'ok' and result['receipt']['score'] == .42
    assert result['identity'] == final['seats'][ref]


def test_exploration_cannot_use_a_different_workspace_or_finish_after_its_limit(run):
    host, work, _, submit, t0 = run
    host.line('probe', parent=t0, error_id='E01')
    slot = host.explore('probe', 'new', 'bounded comparison', seconds=.35)
    other_work = work.parent / 'other-work'
    other_work.mkdir()
    wrong, _ = run_turn(host, other_work, slot)
    correct, _ = run_turn(host, work, slot)
    rejected = submit('misbound', line='probe', mech='new', target=.9, exact=True, execution_id=wrong['execution_id'])
    assert rejected['status'] == 'invalid' and 'own workspace' in rejected['Evidence']['diagnostic']
    marker = work / 'late-judge'
    late = submit('slow-probe', line='probe', mech='new', target=.9, exact=True, after_delay=str(marker),
                  execution_id=correct['execution_id'])
    assert late['status'] == 'invalid' and late['Evidence']['invalid'] == 'budget' and late['slot_id'] == slot['id']
    assert not late['opportunities'] and not host.ledger.of('final')


def test_host_builds_mounts_from_locked_replay_policy(run):
    host, work, now, _, _ = run
    root = host.lock.root
    policy = root / 'REPLAY_POLICY.json'
    policy.write_text(json.dumps(dict(forbidden_read_roots=[str(root / 'score.py')], development_read_only_paths=['inputs'])))
    lock_file = root / 'VALIDATION_LOCK.json'
    doc = json.loads(lock_file.read_bytes())
    doc['sha256'][policy.name] = digest(policy)
    lock_file.write_text(json.dumps(doc))
    lock = ValidationLock.open(lock_file, root, 'score.py')
    split, options = opening_options(root, now)
    replay = Host(work.parent / 'replay-host', lock, host.evaluator, split, host.deadline, **options)
    try:
        replay.line('seed')
        assert replay.evaluate(work, {'artifact': 'seed', 'entry': 'main', 'line_id': 'seed'})['status'] != 'invalid'
        cfg = replay.sandbox_config(work, work.parent / 'state', None)
        assert cfg.readonly == {'inputs': root / 'inputs'} and root / 'score.py' in cfg.forbidden
        role = RoleSpec('replay', 'test', ('/usr/bin/true',), 'fixture', 2)
        with pytest.raises(ValueError, match='sealed Host policy'):
            replay.launch(StubTurn(), role, SandboxConfig(work, cfg.private_state, {'other': root / 'inputs'}))
        assert replay.launch(StubTurn(), role, cfg)['status'] == 'ok'
    finally:
        replay.ledger.ownership.close()


def test_executor_runtime_error_consumes_one_invocation(run):
    host, work, _, _, _ = run

    class Unavailable:
        engine = 'codex'

        def isolated_launch(self, role, config):
            raise RuntimeError('fixture stopped')

    invocation = host.ops.invocation
    before = host.remaining()
    with pytest.raises(RuntimeError, match='fixture stopped'):
        host.launch(Unavailable(), RoleSpec('fixture', 'start', ('/codex-bin',), 'fixture', 3),
                    host.sandbox_config(work, work.parent / 'failed-state', None))
    row = host.ledger.of('tool')[-1]
    assert row['invocation'] == invocation and host.ops.invocation == invocation + 1
    assert row['status'] == 'invalid' and row['reason'] == 'RuntimeError'
    assert row['seconds'] > 0 and host.remaining() < before


def test_partial_ledger_line_recovers_and_next_append_is_durable(tmp_path, caplog, monkeypatch):
    fsync = os.fsync
    syncs = []

    def record(fd):
        syncs.append(fd)
        fsync(fd)

    monkeypatch.setattr('gen2_harness.ledger.os.fsync', record)
    first = Ledger(tmp_path)
    first.log('checkpoint', id=1)
    first.ownership.close()
    with first.path.open('ab') as stream:
        stream.write(b'{"kind":"broken","partial":"\xe4')
    recovered = Ledger(tmp_path)
    try:
        assert recovered.events == [{'kind': 'checkpoint', 'id': 1}]
        assert 'incomplete ledger entry' in caplog.text
        recovered.log('checkpoint', id=2)
        assert [json.loads(line)['id'] for line in recovered.path.read_bytes().splitlines()] == [1, 2]
    finally:
        recovered.ownership.close()
    assert len(syncs) == 3


@pytest.mark.parametrize('limit', ['MAX_ARTIFACT_BYTES', 'MAX_ARTIFACT_FILES'])
def test_hash_and_staging_reject_oversize_artifacts(tmp_path, monkeypatch, limit):
    candidate = tmp_path / 'candidate'
    candidate.mkdir()
    (candidate / 'replay.py').write_text('small entry')
    monkeypatch.setattr(contracts, limit, 1)
    with pytest.raises(ValueError, match='total byte or file count'):
        artifact_hash(candidate)
    with pytest.raises(ValueError, match='total byte or file count'), contracts.stage_artifact(candidate, tmp_path, 'replay.py'):
        pytest.fail('oversize candidate staged')
    assert not list(tmp_path.glob('.stage-*'))


def test_reserved_replay_window_keeps_portfolio_audit_before_seal(run, monkeypatch):
    host, _, now, submit, seed = run
    host.deadline = Deadline(600, window_seconds=90)
    host.line('alternative', parent=seed, error_id='E01')
    alternative = submit('alternative', family='B', target=.8, exact=True)['Candidate']['id']
    checked = []
    from gen2_harness import host_loop
    audit = host_loop.check_portfolio

    def record(*args, **kwargs):
        checked.append(args[:2])
        return audit(*args, **kwargs)

    monkeypatch.setattr(host_loop, 'check_portfolio', record)
    now[0] = host.deadline.freeze_at
    host._fallback()
    assert not host.ledger.of('final')
    assert host.closeout()['refs'] == [alternative, seed]
    assert checked == [(alternative, seed)]


def test_telemetry_handoff_carries_objective_fields_and_stall_count():
    turn = {'exit_code': 0, 'reason': None, 'seconds': .4, 'transcript': 'private-chain-of-thought'}
    feedback = dict(development_s_state=.78, evaluation_seconds=.7, diff_path='/briefs/diff', probe_ok=True)
    telemetry = turn_telemetry(1, turn, feedback)
    assert telemetry == {'stalled_rounds': 2, 'exit_code': 0, 'error_code': None, 'turn_seconds': .4,
                         'evaluation_seconds': .7, 'development_s_state': .78, 'probe_ok': True,
                         'diff_path': '/briefs/diff', 'error_stage': None, 'stderr': None}
    assert turn_telemetry(2, turn, None, improved=True)['stalled_rounds'] == 0


def test_cold_restart_requires_stall_and_strict_growth_when_metered(run):
    host, _, _, _, _ = run
    turn = {'seconds': .4, 'input_tokens': 100, 'transcript': 'private'}
    first = turn_telemetry(0, turn, None)
    assert first['baseline_input_tokens'] == 100 and not host.cold_restart(first)
    capped = turn_telemetry(1, {**turn, 'input_tokens': 150}, None, baseline_input_tokens=100)
    assert not host.cold_restart(capped)
    bloated = turn_telemetry(2, {**turn, 'input_tokens': 151}, None, baseline_input_tokens=100)
    assert not host.cold_restart({**bloated, 'stalled_rounds': 1})
    assert host.cold_restart(bloated)
    assert 'transcript' not in host.ledger.of('cold_restart')[-1]
    assert host.cold_restart({'stalled_rounds': 2})
