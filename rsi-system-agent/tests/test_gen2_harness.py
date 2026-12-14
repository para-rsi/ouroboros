"""Core unit tests for active gen2_harness foundation modules (gates, contracts) and HelpBridge."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integrations'))

from gen2_harness.contracts import artifact_hash, digest
from gen2_harness.gates import Deadline, ValidationLock
from integrations.gen2_ops.help_bridge import HelpBridge
from integrations.gen2_thin import _contracts as thin_contracts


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
    return locked, file, doc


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


def test_help_bridge_records_scoped_help_request(tmp_path):
    case = tmp_path / 'case'
    help_record, created = HelpBridge(case).record_help(
        task_id='job', invocation=1, line_id='line', reason='score tool timed out',
    )
    assert created is True and help_record['status'] == 'open' and help_record['task_id'] == 'job'
    assert json.loads((case / 'control/HELP_REQUESTS.jsonl').read_text()) == help_record


@pytest.mark.parametrize('limit', ['MAX_ARTIFACT_BYTES', 'MAX_ARTIFACT_FILES'])
def test_hash_rejects_oversize_artifacts(tmp_path, monkeypatch, limit):
    candidate = tmp_path / 'candidate'
    candidate.mkdir()
    (candidate / 'replay.py').write_text('small entry')
    monkeypatch.setattr(thin_contracts, limit, 1)
    with pytest.raises(ValueError, match='total byte or file count'):
        artifact_hash(candidate)
