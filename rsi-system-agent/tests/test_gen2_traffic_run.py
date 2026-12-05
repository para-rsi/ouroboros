"""The production driver uses the real replay boundary without external services."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'integrations'))

from gen2_harness.contracts import artifact_hash, digest
from gen2_harness.predictions import check_finite_predictions
from gen2_harness.presets import traffic_site
from scripts.gen2_traffic_judge import TrafficJudge, case_inputs, traffic_scratch
from scripts.gen2_traffic_run import DATA_CONTRACT, ingest, write_briefs
from scripts import gen2_traffic_run as driver


def test_traffic_evaluator_runs_candidate_only_in_a_fresh_namespace(tmp_path):
    lock, _, _, _ = case_inputs(traffic_site().case)
    judge = TrafficJudge(lock)
    development = judge.development(tmp_path / 'development')
    candidate = tmp_path / 'candidate'
    candidate.mkdir()
    sentinel = tmp_path / 'host-only'
    sentinel.write_text('synthetic')
    host_ns = os.readlink('/proc/self/ns/user')
    (candidate / 'replay.py').write_text(
        f"""import argparse, os
from pathlib import Path
import pandas as pd
assert os.readlink('/proc/self/ns/user') != {host_ns!r}
assert not Path({str(sentinel)!r}).exists()
assert not Path('/grader').exists()
assert os.getenv('CUDA_VISIBLE_DEVICES') == ''
cli = argparse.ArgumentParser()
cli.add_argument('task')
cli.add_argument('--data', type=Path)
cli.add_argument('--out', type=Path)
args = cli.parse_args()
pd.read_parquet(args.data / 'key.parquet').assign(speed_kmh=40., flow_vph=500.).to_parquet(args.out)
""")
    assert development.classify(candidate) == ('traffic-replay', 'traffic-replay')
    evidence = development.measure(candidate, None, 'replay.py', 'initial')
    assert 0 <= evidence.target < 1 and evidence.invalid is None
    assert sentinel.read_text() == 'synthetic'


def test_finite_prediction_contract_counts_invalid_values_and_missing_columns():
    predictions = {'flow_vph': [0, -1, float('nan'), float('inf'), float('-inf')]}
    with pytest.raises(ValueError, match='speed_kmh: missing column .*flow_vph: NaN=1, Inf=2, negative=1'):
        check_finite_predictions(predictions, ['speed_kmh', 'flow_vph'], expected_rows=5)


@pytest.mark.parametrize('missing', [False, True])
def test_traffic_probe_enforces_blackout_predictions(tmp_path, missing):
    lock, _, _, _ = case_inputs(traffic_site().case)
    candidate = tmp_path / 'candidate'
    candidate.mkdir()
    entry = candidate / 'replay.py'
    entry.write_text(f'''import sys
from pathlib import Path
import pandas as pd
task, _, data, _, out = sys.argv[1:]
if task == 'queue':
    pd.read_csv(Path(data) / 'keys.csv').assign(queue_pred=0).to_csv(out, index=False)
else:
    keys = pd.read_parquet(Path(data) / 'key.parquet')
    assert keys.timestamp.nunique() == 5
    for path in Path(data).glob('corridors/*/target/*/*/*.parquet'):
        frame = pd.read_parquet(path)
        blind = frame.timestamp.isin(keys.timestamp)
        sensors = list(frame.columns.intersection(['speed_kmh', 'flow_vph']))
        assert blind.any() and frame.loc[blind, sensors].isna().all().all()
    keys.assign(speed_kmh=40., flow_vph=float('nan') if {missing!r} else 500.).to_parquet(out)
''')
    identity = dict(kind='directory', entry='replay.py', sha256=artifact_hash(candidate), entry_sha256=digest(entry))
    judge = TrafficJudge(lock)
    if missing:
        with pytest.raises(ValueError, match=r'flow_vph: NaN=[1-9][0-9]*, Inf=0, negative=0'):
            judge.run(candidate, identity, 'probe', tmp_path)
    else:
        receipt = judge.run(candidate, identity, 'probe', tmp_path)
        assert receipt['probe_ok'] and receipt['queue_prefix_invariant']
        assert receipt['blackout_slots_checked'] == 5 and receipt['blackout_rows_checked'] > 0


def test_driver_dry_run_refuses_gpu_before_creating_run(tmp_path):
    root = tmp_path / 'forbidden-gpu-run'
    result = subprocess.run([sys.executable, str(REPO / 'scripts/gen2_traffic_run.py'), '--dry-run',
                             '--gpu-policy', 'single_gpu_passthrough', '--gpu-index', '7',
                             '--run-dir', str(root)], capture_output=True, text=True, timeout=15)
    assert result.returncode == 1 and 'dry-run requires cpu_only' in result.stderr
    assert not root.exists()


def test_driver_ingests_only_current_replay_return(tmp_path):
    path = tmp_path / 'RETURN.json'
    request = {'line_id': 'current', 'entry': 'replay.py', 'artifact': 'candidate'}
    path.write_text(json.dumps(request))
    assert ingest(tmp_path, 'current') == request
    with pytest.raises(ValueError, match='current Host line'):
        ingest(tmp_path, 'previous')
    path.write_text('x' * (64 * 1024 + 1))
    with pytest.raises(ValueError, match='small regular file'):
        ingest(tmp_path, 'current')


def test_traffic_scratch_allows_only_run_descendants_in_the_case(tmp_path):
    case = tmp_path / 'traffic-flow'
    case.mkdir()
    assert traffic_scratch(case / 'gen2-runs/trial/development', case)
    assert traffic_scratch(tmp_path / 'scratch', case)
    for name in ('.', 'gen2-runs', 'inputs/output', 'grader/output', 't0_baseline/output'):
        assert not traffic_scratch(case / name, case)
    (case / 'gen2-runs').symlink_to(case / 'grader')
    assert not traffic_scratch(case / 'gen2-runs/trial', case)


def test_traffic_opening_brief_renders_contract_and_gm(tmp_path):
    write_briefs(tmp_path, [('group', 1)], source='fixture', data_contract=DATA_CONTRACT)
    rendered = (tmp_path / 'DEV_BRIEF.md').read_text()
    assert all(f'`{field}`' in rendered and answer in rendered for field, answer in DATA_CONTRACT.items())
    assert '教师模型、外部伪标签、特征拟合、校准器、二阶段元模型均须折隔离' in rendered
    memo = (tmp_path / 'GM_MEMO.md').read_text()
    assert '数据截点' in memo and all(term not in memo for term in ('RealMLP', 'TabM', 'MRR'))


def test_streaming_prompt_encourages_cpu_iteration_with_time_remaining():
    prompt = driver.research_prompt('opening', 1200, 1200, {}, True, True, None)
    assert 'more than 15 minutes' in prompt and 'using CPU when GPUs are busy' in prompt
    assert 'more than 15 minutes' not in driver.research_prompt('opening', 1200, 1200, {}, True, False, None)


def test_traffic_cli_resources_and_opt_in_preset(tmp_path, monkeypatch):
    config = []
    site = SimpleNamespace(runtimes=tmp_path, competition_skills=tmp_path)
    monkeypatch.setattr(driver, 'site_from_args', lambda args: site)
    monkeypatch.setattr(driver, 'run', lambda args, site, root: config.append(
        (driver.traffic_limits(args), driver.traffic_preset(args, site))) or {})
    command = ['gen2', '--run-dir', str(tmp_path / 'run')]
    monkeypatch.setattr(sys, 'argv', command)
    driver.main()
    limits, preset = config[-1]
    assert (limits.cpu_cores, limits.memory_gib, limits.shm_gib, limits.root_gib) == (16, 64, 16, 16)
    assert preset.competition_skills == ('comp-timeseries-control',)
    monkeypatch.setattr(sys, 'argv', [*command, '--dry-run', '--cpu-cores', '6', '--memory-gib', '12',
                                     '--shm-gib', '2', '--root-gib', '3', '--tabular', '--extension-group',
                                     'custom-compaction', '--competition-skill', 'comp-timeseries-control',
                                     '--competition-skill', 'comp-tabular-metrics'])
    driver.main()
    limits, preset = config[-1]
    assert (limits.cpu_cores, limits.memory_gib, limits.shm_gib, limits.root_gib) == (6, 12, 2, 3)
    assert preset.tabular and preset.competition_skills == ('comp-timeseries-control', 'comp-tabular-metrics')
    assert set(preset.extension_groups) == {'custom-compaction', 'host-tools'}
    assert not any('trigger-compact' in ext for ext in preset.resources()[2])


def test_driver_preserves_absolute_deadline_even_on_startup_failure(tmp_path, monkeypatch):
    case = tmp_path / 'case'
    case.mkdir()
    site = SimpleNamespace(case=case, disk4=tmp_path, aliases=(), hostname='gpu16')
    args = SimpleNamespace(session_mode='stream', executor='pi', budget_seconds=600, replay_window_seconds=60,
                           turn_seconds=120, gpu_policy='cpu_only', gpu_index=None, cuda_root=None,
                           dry_run=True, preferred_gpu_host='gpu52')
    scratch = []

    def fail(args, site, root, deadline, path, policy, gpu):
        saved = json.loads((root / 'RUN_DEADLINE.json').read_bytes())
        assert saved['research_end_at'] == deadline.freeze_at and saved['end_at'] == deadline.end
        assert saved['end_at'] - saved['started_at'] == 600 and saved['end_at'] - saved['research_end_at'] == 60
        scratch.append(path)
        raise ValueError('startup failed')

    monkeypatch.setattr(driver, 'run_traffic', fail)
    run_dir = tmp_path / 'new-run'
    with pytest.raises(ValueError, match='startup failed'):
        driver.run(args, site, run_dir)
    assert (run_dir / 'RUN_DEADLINE.json').is_file() and not scratch[0].exists()
