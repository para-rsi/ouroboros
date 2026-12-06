"""Kaggle task and fixed-prediction scoring contracts."""
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
import re
import subprocess
import sys

from gen2_harness.contracts import Evidence, Evaluator, artifact_hash, digest, local_path
from gen2_harness.gates import Deadline, ValidationLock, require

from ._host import identifier, read_object
from .gpu_ledger import GpuContract

LOCAL = Path('/mnt/zt/local')
DIRECTIONS = {"maximize": 1, "minimize": -1}
LIVE_FIELDS = {'web_search', 'asset_search', 'asset_request'}


def utc_epoch(value):
    if not isinstance(value, str):
        raise ValueError('deadline or approval expiry must be an ISO UTC timestamp')
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None or stamp.utcoffset() != timezone.utc.utcoffset(stamp):
        raise ValueError('deadline or approval expiry must be UTC')
    return stamp.timestamp()


@dataclass(frozen=True)
class AccountPolicy:
    accounts: dict
    selected_account: str
    reserve_final: int = 1

    def __post_init__(self):
        normalized = {identifier(name.lower()): role for name, role in self.accounts.items()}
        require(len(normalized) == len(self.accounts) and set(normalized.values()) <= {'main', 'test'},
                'invalid Kaggle account policy')
        require(normalized.get('zhitaoz') == 'main', 'zhitaoz must be locked to the main account')
        selected = self.selected_account.lower()
        require(selected in normalized, 'selected account is outside the approved account policy')
        require(type(self.reserve_final) is int and self.reserve_final >= 1, 'reserve at least one final slot')
        object.__setattr__(self, 'accounts', normalized)
        object.__setattr__(self, 'selected_account', selected)


def load_contract(path):
    path = Path(path)
    if path.suffix.lower() in {'.yml', '.yaml'}:
        import yaml
        try:
            raw = yaml.safe_load(path.read_text())
        except yaml.YAMLError:
            raise ValueError('invalid Kaggle task YAML') from None
        if not isinstance(raw, dict):
            raise ValueError('expected a structured Kaggle task')
        for name in ('research_deadline', 'submission_deadline'):
            if isinstance(raw.get(name), datetime):
                raw[name] = raw[name].isoformat()
        return raw
    return read_object(path, 'Kaggle task contract')


@dataclass(frozen=True)
class KaggleTask:
    competition: str
    type: str
    metric: str
    direction: str
    validation_root: str
    fixed_split: str
    scorer_entrypoint: str
    t0_mount: str
    t0_entry: str
    env_root: str
    auth_mode: str
    research_deadline: str
    submission_deadline: str
    seal_buffer_sec: int
    account_policy: dict
    gpu: dict
    model: str
    model_budget: dict
    round_id: str
    submission_filename: str = 'submission.csv'
    context_window: int = 200000
    vision_input: bool = False
    pi_api: str = 'anthropic-messages'
    online_tools: tuple = ()
    readonly: dict | None = None
    type_c: dict | None = None
    timeouts: dict | None = None
    min_effect: float = 0.000001
    expose_val_residuals: bool = False
    full_test_samples: int | None = None
    full_test_scale: float | None = None
    inference_budget_sec: float | None = None

    def __post_init__(self):
        identifier(self.competition)
        identifier(self.round_id)
        identifier(self.submission_filename)
        require(self.type in ('csv', 'type_c') and self.direction in DIRECTIONS and self.metric.strip(),
                'expected competition type, metric, and scoring direction')
        require(self.auth_mode in ('gateway', 'subscription') and self.model.strip(), 'expected model and auth mode')
        require(type(self.seal_buffer_sec) is int and self.seal_buffer_sec > 0 and
                self.research_end + self.seal_buffer_sec <= self.submission_end,
                'research deadline leaves less than the requested seal buffer')
        require(type(self.min_effect) in (int, float) and isfinite(self.min_effect) and self.min_effect > 0,
                'invalid minimum effect')
        require(isinstance(self.online_tools, (tuple, list)) and set(self.online_tools) <= LIVE_FIELDS,
                'invalid explicit live tools')
        require(bool(self.type_c) == (self.type == 'type_c'), 'Type C requires a staged smoke contract')
        self.accounts
        self.gpu_contract

    @property
    def accounts(self):
        return AccountPolicy(**self.account_policy)

    @property
    def gpu_contract(self):
        return GpuContract(**self.gpu)

    @property
    def research_end(self):
        return utc_epoch(self.research_deadline)

    @property
    def submission_end(self):
        return utc_epoch(self.submission_deadline)

    @property
    def deadline(self):
        return Deadline(self.research_end + self.seal_buffer_sec, replay=False, seal_window=self.seal_buffer_sec,
                        competition_end=self.submission_end)

    def binding(self, *, validate_private, local=LOCAL):
        root = Path(self.validation_root).resolve(strict=True)
        validate_private(root)
        env = Path(self.env_root).resolve()
        require(env != local.resolve() and env.is_relative_to(local.resolve()), 'env_root must be on worker-local NVMe')
        lock = ValidationLock.open(root / 'VALIDATION_LOCK.json', root, self.scorer_entrypoint)
        lock_doc = read_object(lock.path, 'validation lock')
        metric = lock_doc.get('primary', lock_doc)
        require(metric.get('metric') == self.metric and lock.direction == DIRECTIONS[self.direction],
                'task metric or direction differs from the validation lock')
        fixed_split = local_path(root, self.fixed_split)
        require(self.fixed_split in dict(lock.files), 'fixed split must be in the validation lock')
        schema = PredictionSchema.open(fixed_split, lock)
        t0 = local_path(root, self.t0_mount)
        require(artifact_hash(t0) == schema.document['t0_sha256'], 'trusted T0 differs from the frozen split')
        if t0.is_dir():
            require(local_path(t0, self.t0_entry).is_file(), 'trusted T0 entry is missing')
        else:
            require(t0.name == self.t0_entry, 'trusted T0 entry differs from the file name')
        return TaskBinding(self, root, env, lock, schema, t0)


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames
        if not header or len(set(header)) != len(header):
            raise ValueError('CSV columns are missing or duplicated')
        yield header
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError('CSV row width differs from the header')
            yield row


@dataclass(frozen=True)
class PredictionSchema:
    path: Path
    document: dict
    development_keys: Path
    test_keys: Path

    @classmethod
    def open(cls, path, lock):
        spec = read_object(path, 'fixed split')
        for member in ('development_keys', 'test_keys', 't0_oof', 't0_test_pred'):
            require(spec.get(member) in dict(lock.files), f'{member} must be bound by the validation lock')
        columns = spec.get('key_columns'), spec.get('prediction_columns')
        require(all(isinstance(group, list) and group and all(isinstance(name, str) and name for name in group)
                    for group in columns), 'split needs key and prediction columns')
        keys, preds = columns
        fold = spec.get('fold_column')
        require(fold and len(set([*keys, *preds, fold])) == len(keys) + len(preds) + 1,
                'prediction keys, fold and value columns must be distinct')
        require(type(spec.get('fold')) in (int, str) and type(spec.get('seed')) is int,
                'split needs a fixed fold and seed')
        require(set(spec.get('numeric_columns', preds)) <= set(preds), 'unknown numeric prediction column')
        return cls(path, spec, local_path(lock.root, spec['development_keys']), local_path(lock.root, spec['test_keys']))

    def check(self, path, *, development, expected=None, minimum=1, limit=None, submission=False):
        spec = self.document
        keys = spec['key_columns']
        fold = spec['fold_column']
        wanted = [*keys, *([fold] if development else []), *spec['prediction_columns']]
        reference = csv_rows(expected or (self.development_keys if development else self.test_keys))
        require(set(keys) <= set(next(reference)), 'fixed split lacks prediction key columns')
        expected_keys = [tuple(row[key] for key in keys) for row in reference]
        require(len(expected_keys) >= minimum and len(expected_keys) == len(set(expected_keys)) and
                (limit is None or len(expected_keys) <= limit), 'fixed split keys are empty, duplicated or outside bounds')
        rows = csv_rows(Path(path))
        require(next(rows) == wanted, 'prediction columns or order differ from the fixed split')
        pending = set(expected_keys)
        for index, row in enumerate(rows):
            key = tuple(row[name] for name in keys)
            require(key in pending, 'prediction key is unknown or duplicated')
            if submission:
                require(key == expected_keys[index], 'submission rows differ from the official key order')
            pending.remove(key)
            if development:
                require(row[fold] == str(spec['fold']), 'prediction has the wrong fold')
            for name in spec.get('numeric_columns', spec['prediction_columns']):
                try:
                    number = float(row[name])
                except ValueError:
                    raise ValueError('prediction contains a nonnumeric value') from None
                require(isfinite(number), 'prediction contains NaN or infinity')
        require(not pending, 'prediction is missing fixed split rows')
        return len(expected_keys)


@dataclass(frozen=True)
class TaskBinding:
    task: KaggleTask
    root: Path
    env_root: Path
    lock: ValidationLock
    schema: PredictionSchema
    t0: Path

    def bind(self, lock, split):
        return dict(t0_sha256=self.schema.document['t0_sha256'], t0_entry=self.task.t0_entry,
                    split_sha256=digest(self.schema.path), scorer_sha256=dict(lock.files)[self.task.scorer_entrypoint])

    def check_split(self, *_):
        doc = self.schema.document
        return dict(status='fixed_split', fold=doc['fold'], seed=doc['seed'],
                    development_keys=dict(self.lock.files)[doc['development_keys']],
                    test_keys=dict(self.lock.files)[doc['test_keys']])

    def evaluator(self):
        schema, task = self.schema, self.task

        def measure(candidate, parent, entry, mode, *, oof_path=None, test_pred_path=None):
            require(oof_path is not None and test_pred_path is not None, 'Kaggle evaluation requires archived OOF and test predictions')
            schema.check(oof_path, development=True)
            schema.check(test_pred_path, development=False)
            done = subprocess.run([sys.executable, '-I', '-B', str(self.root / task.scorer_entrypoint),
                                   '--oof', str(oof_path), '--test-pred', str(test_pred_path),
                                   '--fixed-split', str(schema.path), '--metric', task.metric,
                                   '--fold', str(schema.document['fold']), '--seed', str(schema.document['seed'])],
                                  cwd=self.root, env={'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8',
                                                      'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1'},
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=True)
            scored = json.loads(done.stdout)
            require(type(scored['dev_score']) in (int, float) and isfinite(scored['dev_score']),
                    'invalid development score')
            return Evidence(target=scored['dev_score'], proxy=scored.get('proxy_score'), exact=parent is not None,
                            ruler='development' if parent else None,
                            parent_sha256=artifact_hash(parent) if parent else None)

        return Evaluator(task.scorer_entrypoint, measure, lambda _: ('kaggle', 'fixed-fold predictions'),
                         target_ruler='development')
