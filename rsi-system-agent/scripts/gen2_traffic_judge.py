"""Host interface to the Traffic scorer and replay namespaces."""
import ast
from dataclasses import dataclass
from datetime import date, timedelta
import json
from math import isfinite
import os
from pathlib import Path
import subprocess
import tempfile

from gen2_harness.contracts import Evaluator, Evidence, artifact_hash, digest, verify_delivery
from gen2_harness.gates import OpeningInputs, ValidationLock, require
from gen2_harness.resources import ResourceLimits, limited_command
from gen2_harness.sandbox import HERE, intersects

SCORER = 'grader/score_dev.py'
RULER = 'traffic-public-development-s-state'
SYSTEM_PYTHON = Path('/usr/bin/python3.10')
WORKER = Path(__file__).with_name('gen2_traffic_worker.py').resolve()
RUNS_SUBDIR = 'gen2-runs'


def traffic_scratch(path, case, aliases=()):
    path = path.resolve()
    return case / RUNS_SUBDIR in path.parents or not intersects(path, case, aliases)


def case_inputs(case):
    lock = ValidationLock.open(case / 'grader/VALIDATION_LOCK.json', case, SCORER)
    opening = OpeningInputs(case / 'inputs/SNAPSHOT_MANIFEST.json', case / 'T0_START_RECEIPT.json',
                            case / 't0_baseline', 'replay.py')
    receipt = json.loads(opening.t0_receipt.read_bytes())
    require(receipt['offline_reconstruction_passed'] is True and receipt['queue_prefix_invariance_passed'] is True,
            'T0 lacks its sealed delivery acceptance')
    split_root = case / 'inputs/history/corridors/D12_I5_S/train/mainline_states_masked/mask_regime=R3'
    split = tuple(split_root / f'synthetic_mainline_{day}.parquet' for day in ('2030_10_29', '2030_11_29'))
    return lock, opening, receipt, split


def shared_residuals(case):
    import pandas as pd

    keys = ['station_id', 'link_id', 'slot']
    observations = []
    for panel in ('D12_I5_S', 'D12_I5_N'):
        train = case / 'inputs/history/corridors' / panel / 'train'
        def load(path, date, columns):
            frame = pd.read_parquet(path / f'synthetic_mainline_{date}.parquet', columns=columns)
            return frame.assign(slot=frame.timestamp.str.slice(11, 19)).drop(columns=['timestamp'])

        raw = train / 'mainline_states/year_month=2030-11'
        fields = ['station_id', 'link_id', 'timestamp', 'speed_kmh']
        for regime in ('R1', 'R2', 'R3'):
            dates = train / 'mainline_states_masked' / f'mask_regime={regime}'
            day = max(dates.glob('synthetic_mainline_2030_11_*.parquet')).stem.removeprefix('synthetic_mainline_')
            previous = date.fromisoformat(day.replace('_', '-')) - timedelta(days=1)
            past = load(raw, previous.strftime('%Y_%m_%d'), fields).rename(columns={'speed_kmh': 'prior_speed'})
            truth = load(raw, day, fields).merge(past, on=keys, validate='one_to_one')
            masks = load(dates, day, fields)
            cells = truth.merge(masks[masks.speed_kmh.isna()][keys], on=keys, validate='one_to_one')
            observations.extend((f'{panel} / {regime} / {day}', residual)
                                for residual in cells.speed_kmh - cells.prior_speed)
    return observations


@dataclass(frozen=True)
class TrafficJudge:
    lock: ValidationLock
    full_lock: bool = False
    python: Path = SYSTEM_PYTHON

    def __post_init__(self):
        python = self.python.resolve(strict=True)
        expected = json.loads(self.lock.path.read_bytes())['runtime']['interpreter_sha256']
        require(digest(python) == expected, 'judge Python differs from sealed runtime; supply --judge-python')
        object.__setattr__(self, 'python', python)

    def _worker(self, mode, output, *args):
        require(traffic_scratch(output, self.lock.root), 'Traffic outputs require Host scratch or gen2-runs')
        grader = self.lock.root / 'grader'
        env = {'PATH': '/usr/sbin:/usr/bin', 'LANG': 'C.UTF-8', 'HOME': str(output),
               'PYTHONPATH': f'{grader / "runtime"}:{grader}', 'PYTHONNOUSERSITE': '1',
               'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
               'CUDA_VISIBLE_DEVICES': '', 'NVIDIA_VISIBLE_DEVICES': 'void', 'GEN2_LOCKED_PYTHON': str(self.python),
               'GEN2_NAMESPACE': str(HERE / 'namespace.sh'), 'GEN2_RUNTIME': str(HERE / 'namespace_runtime.py'),
               **{key: os.environ[key] for key in ('XDG_RUNTIME_DIR', 'DBUS_SESSION_BUS_ADDRESS') if key in os.environ}}
        command = [str(self.python), '-B', str(WORKER), mode,
                   'full' if self.full_lock and mode in ('probe', 'final') else 'quick', str(output),
                   *map(str, args)]
        command, resources = limited_command(command, ResourceLimits(), 3600)
        env['GEN2_PIN_CPU'] = '1' if resources.get('cpu_affinity_locked') else '0'
        subprocess.run(command, check=True, cwd=output, env=env, stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return {**json.loads((output / 'GEN2_JUDGE.json').read_bytes()), 'resources': resources}

    def run(self, candidate, identity, mode, host_root):
        require(self.lock.entry == SCORER and identity['kind'] == 'directory' and
                identity['entry'] == 'replay.py', 'Traffic judge requires the sealed replay entry')
        verify_delivery(candidate, identity)
        with tempfile.TemporaryDirectory(prefix='traffic-judge-', dir=host_root) as folder:
            receipt = self._worker(mode, Path(folder), candidate)
        require(receipt['queue_prefix_invariant'] is True and (mode != 'final' or receipt['delivery_valid'] is True),
                'sealed Traffic judge did not accept the replay')
        return {**receipt, 'source': 'sealed-judge', 'verified': True, 'lock': self.lock.version, 'entry': self.lock.entry,
                'identity': identity, 'mode': mode}

    def development(self, directory):
        directory.mkdir(mode=0o700)
        receipt = self._worker('prepare', directory)
        require(receipt['rows'] > 0, 'Traffic development has no licensed target keys')
        return Evaluator(SCORER, TrafficMeasure(self, directory), classify, target_ruler=RULER)


def classify(path):
    entry = path / 'replay.py'
    require(entry.is_file() and entry.stat().st_size <= 1024**2, 'expected a Traffic replay.py under 1 MiB')
    tree = ast.parse(entry.read_bytes())
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(name.name.split('.')[0] for name in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            imports.add(node.module.split('.')[0])
    libraries = imports & {'lightgbm', 'xgboost', 'catboost', 'torch', 'tensorflow', 'jax', 'sklearn'}
    family = '+'.join(sorted(libraries)) or 'other-python'
    return family, family


@dataclass(frozen=True)
class TrafficMeasure:
    judge: TrafficJudge
    dev: Path

    def __call__(self, candidate, parent, entry, mode):
        require(entry == 'replay.py' and candidate.is_dir(), 'Traffic evaluation requires a replay directory')
        with tempfile.TemporaryDirectory(prefix='traffic-development-', dir=self.dev.parent) as folder:
            receipt = self.judge._worker('development', Path(folder), candidate, self.dev)
        score = receipt['score']
        require(type(score) in (float, int) and isfinite(score) and 0 <= score <= 1 and receipt['rows'] > 0,
                'invalid Traffic development score receipt')
        return Evidence(target=score, exact=parent is not None, ruler=RULER if parent else None,
                        parent_sha256=artifact_hash(parent) if parent else None)
