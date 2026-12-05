import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integrations'))

from gen2_harness.briefs import write_briefs
from gen2_harness.contracts import Evaluator, Evidence, check_return, digest
from gen2_harness.gates import Deadline, ValidationLock, check_split
from gen2_harness.host_loop import Host
from gen2_harness.hooks import host_tool, record_submission, request_help
from scripts import adversarial_split_check


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    locked = tmp_path / 'ruler'
    locked.mkdir()
    for name in ('score.py', 'dependency.py'):
        (locked / name).write_text(name)
    doc = {'version': 1, 'data_version': '2026-dev', 'split_keys': ['time', 'group'],
           'metric': 'raw', 'direction': 'max', 'cutoff': '2026-01-02T00:00:00Z',
           'sha256': {name: digest(locked / name) for name in ('score.py', 'dependency.py')}}
    file = locked / 'VALIDATION_LOCK.json'
    file.write_text(json.dumps(doc))
    monkeypatch.setattr(adversarial_split_check, 'run_adversarial_split_check',
                        lambda *a, **kw: {'status': 'ok', 'auc': .52})
    return locked, file, doc


@pytest.fixture
def run(tmp_path, inputs):
    root, file, _ = inputs
    now = [0]
    work = tmp_path / 'work'
    work.mkdir()

    def classify(path):
        return tuple((path / 'mechanism.txt').read_text().split())

    def evaluate(path, parent, entry, mode):
        spec = json.loads((path / entry).read_text())
        if spec.pop('timeout', False):
            raise subprocess.TimeoutExpired('judge-fixture', 1)
        if mode == 're-measure':
            spec['interval'] = [.02, .04]
        return Evidence(**spec)

    def normalize(path):
        return (path / 'mechanism.txt').read_text() + (path / 'main').read_text().strip()

    lock = ValidationLock.open(file, root, 'score.py')
    evaluator = Evaluator('score.py', evaluate, classify, normalize)
    host = Host(tmp_path / 'host', lock, evaluator, (work, work), Deadline(7200), error_ids=['E01', 'E02'],
                research_refs={'R1': 'E01'}, min_effect=.01, budget_seconds=300, clock=lambda: now[0])

    def submit(name, *, line=None, family='A', mech=None, revision_of=None, **scores):
        art = work / name
        art.mkdir()
        (art / 'mechanism.txt').write_text(f'{family} {mech or name}')
        (art / 'main').write_text(json.dumps(scores))
        return host.evaluate(work, {'artifact': name, 'entry': 'main', 'line_id': line or name}, revision_of=revision_of)

    host.line('seed')
    baseline = submit('seed', target=.5, proxy=.5, exact=True)['Candidate']['id']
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
    assert Deadline(500_000, replay=False).window_seconds == 48 * 3600
    assert Deadline(500_000, replay=False, window_seconds=72 * 3600).window_seconds == 259_200
    with pytest.raises(ValueError, match='closeout'):
        Deadline(500_000, replay=False, window_seconds=24 * 3600)


@pytest.mark.parametrize('patch', [{'score': .9}, {'parent': 'spoof'}, {'entry_sha256': 'fake'},
                                  {'artifact': '../ruler'}, {'entry': '/etc/passwd'}, {'evidence': ['../ruler/score.py']}])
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
    assert again['status'] == 'promising' and again['mode'] == 're-measure'
    assert again['Artifact'] == tried['Artifact'] and again['Candidate'] == tried['Candidate']
    with pytest.raises(ValueError, match='inconclusive'):
        host.remeasure(identifier, if_positive='promote', if_negative='drop')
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
    host, _, now, submit, t0 = run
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
    host.explore('slot', 'orthogonal', 'paired dev', seconds=5)
    with pytest.raises(ValueError, match='in use'):
        host.explore('second', 'other', 'another', seconds=2)
    assert submit('tiny_tweak', line='slot', mech='seed', target=.51)['status'] == 'invalid'
    now[0] = 5
    assert host.active_exploration() is None
    with pytest.raises(ValueError, match='same parent'):
        host.explore('second', 'orthogonal', 'rename probe', seconds=10)
    host.explore('second', 'other', 'orthogonal slice', seconds=100)
    host.ledger.log('tool', status='ok', seconds=250)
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
    host, work, now, _, t0 = run
    args = (host.root, host.lock, host.evaluator, (work, work), host.deadline)
    options = dict(error_ids=['E01', 'E02'], research_refs={'R1': 'E01'}, min_effect=.01, budget_seconds=300,
                   clock=lambda: now[0])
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
    assert spoof['status'] == 'invalid' and 'already frozen' in spoof['Evidence']['diagnostic']
    host.line('legit', parent=t0, error_id='E01')
    candidate = work / 'legit'
    candidate.mkdir()
    (candidate / 'mechanism.txt').write_text('B honest')
    (candidate / 'main').write_text('{"target":0.66,"exact":true}')
    (work / 'notes.md').write_text('paired residual observations')
    receipt = host.evaluate(work, {'line_id': 'legit', 'artifact': 'legit', 'entry': 'main', 'evidence': ['notes.md']})
    (work / 'notes.md').write_text('edited after return')
    assert (host.root / receipt['Candidate']['agent_evidence'][0]).read_text() == 'paired residual observations'


def test_platform_confirmation_counts_once_after_seal(run):
    host, _, now, submit, t0 = run
    host.line('next', parent=t0, error_id='E01', refs=[{'id': 'R1', 'error_id': 'E01'}])
    new = submit('next', family='B', target=.61, exact=True)['Candidate']['id']
    with pytest.raises(ValueError, match='sealed seat'):
        record_submission(host.ledger, new, 'platform-id')
    now[0] = 3600
    host.promote(new)
    host.promote(t0)
    host.seal(new, t0)
    assert host.ledger.canaries()['research_conversion']['submitted'] == 0
    record_submission(host.ledger, new, 'platform-id')
    record_submission(host.ledger, new, 'platform-id')
    assert len(host.ledger.of('submission')) == 1
    assert host.ledger.canaries()['research_conversion']['submitted'] == 1
    with pytest.raises(ValueError, match='different candidate'):
        record_submission(host.ledger, t0, 'platform-id')


def test_research_refs_can_bind_new_development_findings(run):
    host, _, _, _, t0 = run
    host.line('discovery', parent=t0, error_id='E01',
              refs=[{'id': 'trial-notebook', 'error_id': 'E01', 'source': 'sealed public notebook'}])
    host.line('reuse', parent=t0, error_id='E01', refs=[{'id': 'trial-notebook', 'error_id': 'E01'}])
    with pytest.raises(ValueError, match='does not address'):
        host.line('misbound', parent=t0, error_id='E02',
                  refs=[{'id': 'trial-notebook', 'error_id': 'E02', 'source': 'different source'}])
    assert host.ledger.canaries()['research_conversion']['opportunities'] == 1
