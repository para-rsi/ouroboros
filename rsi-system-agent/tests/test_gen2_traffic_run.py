"""The production driver uses the real replay boundary without external services."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'integrations'))

from gen2_harness.presets import traffic_site
from scripts.gen2_traffic_judge import TrafficJudge, case_inputs
from scripts.gen2_traffic_run import ingest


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
    assert development.classify(candidate) == ('other-python', 'other-python')
    evidence = development.measure(candidate, None, 'replay.py', 'initial')
    assert 0 <= evidence.target < 1 and evidence.invalid is None
    assert sentinel.read_text() == 'synthetic'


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
