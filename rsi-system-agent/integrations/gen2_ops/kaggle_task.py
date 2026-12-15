"""Kaggle task and fixed-prediction scoring contracts."""
from collections.abc import Mapping
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any
import zipfile

from gen2_harness.contracts import Evidence, Evaluator, artifact_hash, digest, local_path
from gen2_harness.gates import Deadline, ValidationLock, require

from ._host import identifier, read_object
from integrations.gen2_thin._gpu import GpuContract
from integrations.gen2_thin.eval_queue import ALLOWED_SLICE_METRICS, ScoreSchemaError, sanitize_breakdown
from integrations.gen2_thin.profile import validate_timeout_seconds

LOCAL = Path('/mnt/zt/local')
DIRECTIONS = {"maximize": 1, "minimize": -1}
LIVE_FIELDS = {'web_search', 'asset_search', 'asset_request'}
DIRECT_ZIP_TRACK_FIELDS = (
    'status', 'valid', 'score', 'num_qubits', 'toffoli_count', 'rotation_count',
    'worst_error_over_tolerance', 'repetition_factor', 'value_errors',
    'phase_errors', 'lambda_eff', 'metrics', 'resources',
)
DIRECT_ZIP_TRACK_METRICS = frozenset(
    field for field in DIRECT_ZIP_TRACK_FIELDS if field not in ('status', 'valid', 'metrics', 'resources')
) | ALLOWED_SLICE_METRICS
DIRECT_ZIP_DELIVERY_FIELDS = (
    'valid', 'members', 'compressed_bytes', 'uncompressed_required_bytes',
    'solution_kind', 'findings', 'warnings',
)
_DATA_READY_OK_STATUSES = frozenset({'complete', 'completed', 'ok', 'ready'})
CONTRACT_EVAL_TIMEOUT_FIELDS: tuple[str, ...] = ('score_timeout', 'delivery_timeout')


def extract_contract_eval_timeouts(doc: Mapping[str, Any]) -> dict[str, int]:
    """Strictly validate and extract per-field eval timeouts (eval_timeouts > top-level, never stage timeouts)."""
    eval_to = doc.get('eval_timeouts')
    extracted: dict[str, int] = {}
    if eval_to is not None:
        require(isinstance(eval_to, Mapping), 'eval_timeouts must be a JSON object')
        unknown_et = sorted(set(eval_to.keys()) - set(CONTRACT_EVAL_TIMEOUT_FIELDS))
        require(not unknown_et, f'eval_timeouts contains unknown field(s): {", ".join(unknown_et)}')
        for field_name in CONTRACT_EVAL_TIMEOUT_FIELDS:
            if field_name in eval_to and eval_to[field_name] is not None:
                extracted[field_name] = int(validate_timeout_seconds(eval_to[field_name], f'eval_timeouts.{field_name}'))
    for field_name in CONTRACT_EVAL_TIMEOUT_FIELDS:
        if field_name in doc and doc[field_name] is not None:
            validated = int(validate_timeout_seconds(doc[field_name], field_name))
            extracted.setdefault(field_name, validated)
    return extracted


def check_data_ready_sentinel(sentinel_path: str | None) -> tuple[bool, str | None]:
    """Verify an optional declarative data-ready sentinel file exists, is non-empty, and reports complete."""
    if not sentinel_path:
        return True, None
    raw = str(sentinel_path).strip()
    if not raw or any(ch in raw for ch in ('\x00', '\n', '\r')) or '..' in Path(raw).parts:
        return False, f'data_ready_sentinel_invalid: {raw}'
    p = Path(raw)
    if not p.is_absolute() or p.is_symlink() or not p.is_file():
        return False, f'data_ready_sentinel_missing: {raw}'
    try:
        if p.stat().st_size <= 0:
            return False, f'data_ready_sentinel_missing: {raw} (empty)'
        if p.suffix.lower() == '.json':
            doc = json.loads(p.read_text(encoding='utf-8'))
            if not isinstance(doc, dict):
                return False, f'data_ready_sentinel_invalid: {raw} (expected JSON object)'
            if 'status' in doc and str(doc['status']).strip().lower() not in _DATA_READY_OK_STATUSES:
                return False, f"data_ready_sentinel_missing: status={doc['status']!r} ({raw})"
    except (OSError, ValueError) as exc:
        return False, f'data_ready_sentinel_invalid: {raw} ({exc})'
    return True, None


def validate_zip_file(path: Path) -> Path:
    candidate = Path(path)
    require(candidate.is_file() and candidate.stat().st_size > 0, 'candidate archive must be a non-empty file')
    try:
        with zipfile.ZipFile(candidate) as zf:
            require(bool(zf.namelist()), 'candidate zip archive is empty')
    except (zipfile.BadZipFile, OSError):
        raise ValueError('candidate archive is not a valid zip file') from None
    return candidate


def _sanitize_direct_zip_breakdown(
    scored: dict,
    *,
    extra_metrics=(),
    allowed_salts=None,
) -> dict | None:
    """Keep strictly aggregate non-leaky per-salt / per-track or flat top-level metrics from a direct_zip scorer."""
    allowed = DIRECT_ZIP_TRACK_METRICS | frozenset(str(m) for m in (extra_metrics or ()) if isinstance(m, str))
    samples = scored.get('samples')
    if isinstance(samples, list) and samples and allowed_salts:
        normalized_samples = []
        for entry in samples[:32]:
            if not isinstance(entry, dict):
                continue
            item = {}
            if 'salt' in entry:
                item['salt'] = entry['salt']
            if isinstance(entry.get('valid'), bool):
                item['valid'] = entry['valid']
            if 'score' in entry:
                item['score'] = entry['score']
            tracks = {
                str(key): value
                for key, value in entry.items()
                if key not in ('salt', 'valid', 'score') and isinstance(value, dict)
            }
            if tracks:
                item['tracks'] = tracks
            if item:
                normalized_samples.append(item)
        if normalized_samples:
            cleaned = sanitize_breakdown(
                {'samples': normalized_samples},
                allowed_metrics=allowed,
                allowed_salts=allowed_salts,
            )
            if cleaned is not None:
                return cleaned
    raw_breakdown = scored.get('breakdown')
    if isinstance(raw_breakdown, dict) and raw_breakdown:
        # Fallback breakdown only permits flat allowlisted scalar aggregates; never nested samples.
        return sanitize_breakdown(raw_breakdown, allowed_metrics=allowed, allowed_salts=None)
    return None


def task_allowed_telemetry_salts(task_or_binding) -> tuple[str, ...]:
    """Return contract-approved scalar salt identifiers for aggregate direct_zip breakdown telemetry."""
    if task_or_binding is None:
        return ()
    raw_salts = None
    schema = getattr(task_or_binding, 'schema', None)
    if isinstance(schema, DirectZipSchema):
        raw_salts = schema.document.get('salts')
    task = getattr(task_or_binding, 'task', task_or_binding)
    if raw_salts is None and getattr(task, 'type', None) == 'direct_zip':
        cfg = getattr(task, 'direct_zip', None)
        if isinstance(cfg, dict):
            raw_salts = cfg.get('salts')
    if not isinstance(raw_salts, (list, tuple)):
        return ()
    out: list[str] = []
    seen: set[str] = set()
    for raw in raw_salts:
        if isinstance(raw, bool):
            continue
        if isinstance(raw, int):
            norm = str(raw)
        elif isinstance(raw, str):
            norm = raw.strip()
        else:
            continue
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return tuple(out)


def task_allowed_telemetry_metrics(task: 'KaggleTask | None') -> tuple[str, ...]:
    """Return adapter-authorized extra aggregate metric keys for Host eval telemetry."""
    if task is None:
        return ()
    metrics: set[str] = set()
    if task.type == 'direct_zip':
        metrics.update(DIRECT_ZIP_TRACK_METRICS - ALLOWED_SLICE_METRICS)
        cfg = task.direct_zip if isinstance(task.direct_zip, dict) else {}
        extra = cfg.get('allowed_breakdown_metrics')
        if isinstance(extra, (list, tuple)):
            metrics.update(str(m) for m in extra if isinstance(m, str) and m.strip())
    return tuple(sorted(metrics))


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
    fixed_split: str | None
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
    eval_timeouts: dict | None = None
    score_timeout: int | None = None
    delivery_timeout: int | None = None
    min_effect: float = 0.000001
    expose_val_residuals: bool = False
    full_test_samples: int | None = None
    full_test_scale: float | None = None
    inference_budget_sec: float | None = None
    direct_zip: dict | None = None
    t0_dev_score: float | None = None
    t0_verified_lb: float | None = None
    platform_submissions_disabled: bool = False
    online_submit_allowed: bool | None = None
    enable_platform: bool | None = None
    platform_submissions_disabled_reason: str | None = None
    max_concurrent_subagents: int | None = None
    workspace_snapshot: str | None = None
    gpu_borrow_exclude: list[str] | None = None
    data_ready_sentinel: str | None = None

    def __post_init__(self):
        if self.data_ready_sentinel is not None:
            require(isinstance(self.data_ready_sentinel, str) and bool(self.data_ready_sentinel.strip()),
                    'data_ready_sentinel must be a non-empty path string')
        if self.gpu_borrow_exclude is not None:
            require(isinstance(self.gpu_borrow_exclude, list) and all(
                isinstance(item, str) and re.fullmatch(r"[a-z0-9_-]+:[0-9]+", item)
                for item in self.gpu_borrow_exclude), "expected host:index GPU exclusions")
        identifier(self.competition)
        identifier(self.round_id)
        identifier(self.submission_filename)
        require(self.type in ('csv', 'type_c', 'direct_zip') and self.direction in DIRECTIONS and self.metric.strip(),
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
        require(bool(self.direct_zip) == (self.type == 'direct_zip'), 'Direct ZIP requires a direct_zip contract')
        if self.max_concurrent_subagents is not None:
            require(type(self.max_concurrent_subagents) is int and 1 <= self.max_concurrent_subagents <= 64,
                    'max_concurrent_subagents must be an integer between 1 and 64')
        require(type(self.platform_submissions_disabled) is bool, 'platform_submissions_disabled must be a boolean')
        if self.online_submit_allowed is not None:
            require(type(self.online_submit_allowed) is bool, 'online_submit_allowed must be a boolean or null')
        if self.enable_platform is not None:
            require(type(self.enable_platform) is bool, 'enable_platform must be a boolean or null')
        if self.platform_submissions_disabled_reason is not None:
            require(isinstance(self.platform_submissions_disabled_reason, str), 'platform_submissions_disabled_reason must be a string')
        if self.t0_dev_score is not None:
            require(type(self.t0_dev_score) in (int, float) and isfinite(self.t0_dev_score), 'invalid t0_dev_score')
        if self.t0_verified_lb is not None:
            require(type(self.t0_verified_lb) in (int, float) and isfinite(self.t0_verified_lb), 'invalid t0_verified_lb')
        if isinstance(self.direct_zip, dict) and self.direct_zip.get('t0_dev_score') is not None:
            raw_t0 = self.direct_zip['t0_dev_score']
            require(type(raw_t0) in (int, float) and isfinite(raw_t0), 'invalid direct_zip t0_dev_score')
        if isinstance(self.direct_zip, dict) and self.direct_zip.get('t0_verified_lb') is not None:
            raw_lb = self.direct_zip['t0_verified_lb']
            require(type(raw_lb) in (int, float) and isfinite(raw_lb), 'invalid direct_zip t0_verified_lb')
        if isinstance(self.type_c, dict) and self.type_c.get('t0_verified_lb') is not None:
            raw_lb = self.type_c['t0_verified_lb']
            require(type(raw_lb) in (int, float) and isfinite(raw_lb), 'invalid type_c t0_verified_lb')
        if self.type != 'direct_zip':
            require(isinstance(self.fixed_split, str) and bool(self.fixed_split.strip()),
                    'fixed split is required for csv and type_c tasks')
        extract_contract_eval_timeouts({
            'eval_timeouts': self.eval_timeouts,
            'score_timeout': self.score_timeout,
            'delivery_timeout': self.delivery_timeout,
        })
        self.accounts
        self.gpu_contract

    @property
    def accounts(self):
        return AccountPolicy(**self.account_policy)

    @property
    def verified_t0_dev_score(self) -> float | None:
        val = self.t0_dev_score
        if val is None and isinstance(self.direct_zip, dict):
            val = self.direct_zip.get('t0_dev_score')
        if val is None:
            return None
        return float(val)

    @property
    def verified_t0_lb(self) -> float | None:
        val = self.t0_verified_lb
        if val is None and isinstance(self.direct_zip, dict):
            val = self.direct_zip.get('t0_verified_lb')
        if val is None and isinstance(self.type_c, dict):
            val = self.type_c.get('t0_verified_lb')
        if val is None:
            return None
        return float(val)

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

    def validation_lock(self, *, validate_private):
        root = Path(self.validation_root).resolve(strict=True)
        validate_private(root)
        lock = ValidationLock.open(root / 'VALIDATION_LOCK.json', root, self.scorer_entrypoint)
        lock_doc = read_object(lock.path, 'validation lock')
        metric = lock_doc.get('primary', lock_doc)
        require(metric.get('metric') == self.metric and lock.direction == DIRECTIONS[self.direction],
                'task metric or direction differs from the validation lock')
        return lock, lock_doc

    def locked_type_c_t0(self, lock_doc) -> float | None:
        baseline = lock_doc.get('t0_baseline')
        if baseline is None and self.t0_dev_score is None:
            return None
        score = baseline.get('dev_score') if isinstance(baseline, dict) else None
        require(type(score) in (int, float) and isfinite(score),
                'Type C T0 needs a finite t0_baseline.dev_score in VALIDATION_LOCK.json')
        require(self.t0_dev_score is None or self.t0_dev_score == score,
                f'Type C t0_dev_score {self.t0_dev_score} differs from the validation lock T0 {score}')
        return float(score)

    def binding(self, *, validate_private, local=LOCAL, reconcile_only=False):
        env = Path(self.env_root).resolve()
        require(env != local.resolve() and env.is_relative_to(local.resolve()), 'env_root must be on worker-local NVMe')
        lock, lock_doc = self.validation_lock(validate_private=validate_private)
        root = lock.root
        # Historical receipt polling does not score or promote a candidate.
        locked_t0_score = self.locked_type_c_t0(lock_doc) if self.type == 'type_c' and not reconcile_only else None
        if self.type == 'direct_zip':
            cfg = self.direct_zip
            require(isinstance(cfg, dict), 'Direct ZIP requires a configuration mapping')
            delivery_entry = cfg.get('delivery_entrypoint')
            require(isinstance(delivery_entry, str) and delivery_entry in dict(lock.files),
                    'direct_zip delivery_entrypoint must be bound by the validation lock')
            scorer_py = Path(cfg.get('scorer_python') or sys.executable)
            delivery_py = Path(cfg.get('delivery_python') or sys.executable)
            require(scorer_py.is_file(), 'direct_zip scorer_python does not exist')
            require(delivery_py.is_file(), 'direct_zip delivery_python does not exist')
            if self.fixed_split:
                split_path = local_path(root, self.fixed_split)
                require(self.fixed_split in dict(lock.files), 'fixed split must be in the validation lock')
                doc = read_object(split_path, 'direct_zip split manifest')
            else:
                split_path = lock.path
                doc = dict(cfg)
            t0 = local_path(root, self.t0_mount)
            t0_sha = doc.get('t0_sha256') or cfg.get('t0_sha256')
            require(isinstance(t0_sha, str) and artifact_hash(t0) == t0_sha,
                    'trusted T0 differs from the frozen direct_zip lock')
            if t0.is_dir():
                t0_zip = local_path(t0, self.t0_entry)
                require(t0_zip.is_file(), 'trusted T0 entry is missing')
            else:
                require(t0.name == self.t0_entry, 'trusted T0 entry differs from the file name')
                t0_zip = t0
            validate_zip_file(t0_zip)
            norm_doc = {
                't0_sha256': t0_sha,
                'fold': doc.get('fold', cfg.get('fold', 'direct_zip')),
                'seed': doc.get('seed', cfg.get('seed', 0)),
            }
            if doc.get('salts', cfg.get('salts')) is not None:
                norm_doc['salts'] = doc.get('salts', cfg.get('salts'))
            if self.verified_t0_dev_score is not None:
                norm_doc['t0_dev_score'] = self.verified_t0_dev_score
            schema = DirectZipSchema(
                path=split_path,
                document=norm_doc,
                delivery_entrypoint=delivery_entry,
                scorer_python=scorer_py,
                delivery_python=delivery_py,
            )
            return TaskBinding(self, root, env, lock, schema, t0)
        fixed_split = local_path(root, self.fixed_split)
        require(self.fixed_split in dict(lock.files), 'fixed split must be in the validation lock')
        schema = PredictionSchema.open(fixed_split, lock)
        t0 = local_path(root, self.t0_mount)
        require(artifact_hash(t0) == schema.document['t0_sha256'], 'trusted T0 differs from the frozen split')
        if t0.is_dir():
            require(local_path(t0, self.t0_entry).is_file(), 'trusted T0 entry is missing')
        else:
            require(t0.name == self.t0_entry, 'trusted T0 entry differs from the file name')
        return TaskBinding(self, root, env, lock, schema, t0, locked_t0_score)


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
class DirectZipSchema:
    path: Path
    document: dict
    delivery_entrypoint: str
    scorer_python: Path
    delivery_python: Path

    def check(self, path, *, development=False, expected=None, minimum=1, limit=None, submission=False):
        validate_zip_file(Path(path))
        return 1


@dataclass(frozen=True)
class TaskBinding:
    task: KaggleTask
    root: Path
    env_root: Path
    lock: ValidationLock
    schema: PredictionSchema | DirectZipSchema
    t0: Path
    locked_t0_dev_score: float | None = None

    @property
    def t0_dev_score(self) -> float | None:
        if self.task.type == 'type_c':
            return self.locked_t0_dev_score
        return self.task.verified_t0_dev_score

    def bind(self, lock, split):
        return dict(t0_sha256=self.schema.document['t0_sha256'], t0_entry=self.task.t0_entry,
                    split_sha256=digest(self.schema.path), scorer_sha256=dict(lock.files)[self.task.scorer_entrypoint])

    def check_split(self, *_):
        doc = self.schema.document
        if isinstance(self.schema, DirectZipSchema):
            return dict(status='direct_zip', fold=doc['fold'], seed=doc['seed'],
                        salts=doc.get('salts'))
        return dict(status='fixed_split', fold=doc['fold'], seed=doc['seed'],
                    development_keys=dict(self.lock.files)[doc['development_keys']],
                    test_keys=dict(self.lock.files)[doc['test_keys']])

    def resolve_zip(self, artifact: Path, entry: str | None = None) -> Path:
        artifact = Path(artifact)
        if artifact.is_dir():
            target_name = entry or self.task.submission_filename
            candidate = local_path(artifact, target_name)
        else:
            candidate = artifact
        return validate_zip_file(candidate)

    def _direct_zip_env(self) -> dict[str, str]:
        return {
            'PATH': '/usr/bin:/bin',
            'LANG': 'C.UTF-8',
            'CUDA_VISIBLE_DEVICES': '',
            'OMP_NUM_THREADS': '1',
            'OPENBLAS_NUM_THREADS': '1',
            'MKL_NUM_THREADS': '1',
            'TMPDIR': '/tmp',
            'HOME': '/tmp',
        }

    def score_direct_zip(self, artifact: Path, entry: str | None = None) -> dict:
        require(isinstance(self.schema, DirectZipSchema), 'score_direct_zip requires a direct_zip binding')
        zip_path = self.resolve_zip(artifact, entry)
        with tempfile.TemporaryDirectory(prefix='gen2-zip-score-', dir='/tmp') as tmp:
            out_json = Path(tmp) / 'score_output.json'
            done = subprocess.run(
                [str(self.schema.scorer_python), '-B', str(self.root / self.task.scorer_entrypoint),
                 '--candidate', str(zip_path), '--output', str(out_json)],
                cwd=self.root, env=self._direct_zip_env(),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False,
            )
            if done.returncode != 0:
                reason = None
                if out_json.is_file():
                    try:
                        err_doc = read_object(out_json, 'direct_zip scorer output')
                        reason = err_doc.get('reason') or err_doc.get('error')
                    except ValueError:
                        pass
                raise ValueError(f'direct_zip scorer failed (rc={done.returncode}): {reason or "invalid candidate"}')
            try:
                scored = read_object(out_json, 'direct_zip scorer output')
            except (OSError, ValueError):
                raise ScoreSchemaError('invalid direct_zip score output') from None
        if scored.get('valid') is False:
            raise ValueError('direct_zip candidate failed verification')
        dev_score = scored.get('dev_score')
        if type(dev_score) not in (int, float) or not isfinite(dev_score):
            raise ScoreSchemaError('invalid development score')
        proxy = scored.get('proxy_score')
        if proxy is not None and (type(proxy) not in (int, float) or not isfinite(proxy)):
            raise ScoreSchemaError('invalid proxy score')
        result = {'dev_score': float(dev_score), 'proxy_score': float(proxy) if proxy is not None else None}
        if isinstance(scored.get('samples'), list) and scored['samples']:
            result['sample_count'] = len(scored['samples'])
        extra_metrics = ()
        if isinstance(self.task.direct_zip, dict):
            raw_extra = self.task.direct_zip.get('allowed_breakdown_metrics')
            if isinstance(raw_extra, (list, tuple)):
                extra_metrics = tuple(str(m) for m in raw_extra if isinstance(m, str))
        breakdown = _sanitize_direct_zip_breakdown(
            scored,
            extra_metrics=extra_metrics,
            allowed_salts=task_allowed_telemetry_salts(self),
        )
        if breakdown is not None:
            result['breakdown'] = breakdown
        return result

    def validate_direct_zip_delivery(self, artifact: Path, entry: str | None = None) -> dict:
        require(isinstance(self.schema, DirectZipSchema), 'validate_direct_zip_delivery requires a direct_zip binding')
        zip_path = self.resolve_zip(artifact, entry)
        with tempfile.TemporaryDirectory(prefix='gen2-zip-delivery-', dir='/tmp') as tmp:
            out_json = Path(tmp) / 'delivery_output.json'
            done = subprocess.run(
                [str(self.schema.delivery_python), '-B', str(self.root / self.schema.delivery_entrypoint),
                 '--candidate', str(zip_path), '--output', str(out_json)],
                cwd=self.root, env=self._direct_zip_env(),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False,
            )
            doc = read_object(out_json, 'direct_zip delivery output') if out_json.is_file() else {}
        valid = (done.returncode == 0 and doc.get('valid') is not False and doc.get('delivery_valid') not in (0, False))
        if not valid:
            from .kaggle_bridge import PlatformRejected
            raise PlatformRejected('direct_zip_delivery_rejected', public_detail='direct_zip_delivery_rejected')
        result = {'delivery_ready': True, 'delivery_valid': True}
        for key in DIRECT_ZIP_DELIVERY_FIELDS:
            if key in doc:
                result[key] = doc[key]
        return result

    def evaluator(self):
        schema, task = self.schema, self.task
        if task.type == 'direct_zip':
            def measure_zip(candidate, parent, entry, mode, *, oof_path=None, test_pred_path=None):
                scored = self.score_direct_zip(candidate, entry)
                return Evidence(target=scored['dev_score'], proxy=scored.get('proxy_score'), exact=parent is not None,
                                ruler='development' if parent else None,
                                parent_sha256=artifact_hash(parent) if parent else None)

            return Evaluator(task.scorer_entrypoint, measure_zip, lambda _: ('kaggle', 'direct-zip artifact'),
                             target_ruler='development')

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
            try:
                scored = json.loads(done.stdout)
            except ValueError:
                raise ScoreSchemaError('invalid score output') from None
            if not isinstance(scored, dict):
                raise ScoreSchemaError('invalid score output')
            dev_score = scored.get('dev_score')
            if type(dev_score) not in (int, float) or not isfinite(dev_score):
                raise ScoreSchemaError('invalid development score')
            proxy = scored.get('proxy_score')
            if proxy is not None and (type(proxy) not in (int, float) or not isfinite(proxy)):
                raise ScoreSchemaError('invalid proxy score')
            return Evidence(target=dev_score, proxy=proxy, exact=parent is not None,
                            ruler='development' if parent else None,
                            parent_sha256=artifact_hash(parent) if parent else None)

        return Evaluator(task.scorer_entrypoint, measure, lambda _: ('kaggle', 'fixed-fold predictions'),
                         target_ruler='development')
