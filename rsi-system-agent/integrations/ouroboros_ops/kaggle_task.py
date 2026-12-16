"""Kaggle task and fixed-prediction scoring contracts."""
from collections.abc import Mapping
import csv, json, subprocess, sys, tempfile, zipfile
from dataclasses import dataclass, make_dataclass
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from typing import Any
from ouroboros_harness.contracts import Evidence, Evaluator, artifact_hash, local_path
from ouroboros_harness.gates import Deadline, ValidationLock, require
from ._host import identifier, read_object
from integrations.ouroboros_core._gpu import GpuContract
from integrations.ouroboros_core.eval_queue import ALLOWED_SLICE_METRICS, ScoreSchemaError, sanitize_breakdown
from integrations.ouroboros_core.profile import validate_timeout_seconds
LOCAL, DIRECTIONS, LIVE_FIELDS = Path('/mnt/zt/local'), {'maximize': 1, 'minimize': -1}, {'web_search', 'asset_search', 'asset_request'}
DIRECT_ZIP_TRACK_FIELDS = ('status', 'valid', 'score', 'num_qubits', 'toffoli_count', 'rotation_count', 'worst_error_over_tolerance', 'repetition_factor', 'value_errors', 'phase_errors', 'lambda_eff', 'metrics', 'resources')
DIRECT_ZIP_TRACK_METRICS = frozenset(f for f in DIRECT_ZIP_TRACK_FIELDS if f not in ('status', 'valid', 'metrics', 'resources')) | ALLOWED_SLICE_METRICS
DIRECT_ZIP_DELIVERY_FIELDS = ('valid', 'members', 'compressed_bytes', 'uncompressed_required_bytes', 'solution_kind', 'findings', 'warnings')
_DATA_READY_OK, CONTRACT_EVAL_TIMEOUT_FIELDS = frozenset({'complete', 'completed', 'ok', 'ready'}), ('score_timeout', 'delivery_timeout')
_ZIP_ENV = {'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8', 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'TMPDIR': '/tmp', 'HOME': '/tmp'}
def extract_contract_eval_timeouts(doc):
    et = doc.get('eval_timeouts')
    et is not None and require(isinstance(et, Mapping) and not (set(et) - set(CONTRACT_EVAL_TIMEOUT_FIELDS)), 'invalid eval_timeouts')
    return {f: int(validate_timeout_seconds(v, f)) for f in CONTRACT_EVAL_TIMEOUT_FIELDS if (v := (et.get(f) if isinstance(et, Mapping) and et.get(f) is not None else doc.get(f))) is not None}
def check_data_ready_sentinel(sentinel_path):
    if not sentinel_path:
        return True, None
    raw = str(sentinel_path).strip()
    if not raw or any(c in raw for c in ('\x00', '\n', '\r')) or '..' in Path(raw).parts:
        return False, f'data_ready_sentinel_invalid: {raw}'
    if not (p := Path(raw)).is_absolute() or p.is_symlink() or not p.is_file() or p.stat().st_size <= 0:
        return False, f'data_ready_sentinel_missing: {raw}'
    if p.suffix.lower() == '.json':
        try:
            if not isinstance(doc := json.loads(p.read_text('utf-8')), dict) or ('status' in doc and str(doc['status']).strip().lower() not in _DATA_READY_OK):
                return False, f'data_ready_sentinel_missing: {raw}'
        except (OSError, ValueError) as exc:
            return False, f'data_ready_sentinel_invalid: {raw} ({exc})'
    return True, None
def validate_zip_file(path):
    require((c := Path(path)).is_file() and c.stat().st_size > 0, 'candidate archive must be non-empty')
    try:
        with zipfile.ZipFile(c) as zf:
            require(bool(zf.namelist()), 'candidate zip archive is empty')
    except (zipfile.BadZipFile, OSError):
        raise ValueError('candidate archive is not a valid zip file') from None
    return c
def _sanitize_direct_zip_breakdown(scored, *, extra_metrics=(), allowed_salts=None):
    allowed = DIRECT_ZIP_TRACK_METRICS | frozenset(str(m) for m in (extra_metrics or ()) if isinstance(m, str))
    if isinstance(samples := scored.get('samples'), list) and samples and allowed_salts:
        norm = [x for e in samples[:32] if isinstance(e, dict) and (x := {**{k: e[k] for k in ('salt', 'score') if k in e}, **({'valid': e['valid']} if isinstance(e.get('valid'), bool) else {}), **({'tracks': tr} if (tr := {str(k): v for k, v in e.items() if k not in ('salt', 'valid', 'score') and isinstance(v, dict)}) else {})})]
        if norm and (cleaned := sanitize_breakdown({'samples': norm}, allowed_metrics=allowed, allowed_salts=allowed_salts)) is not None:
            return cleaned
    return sanitize_breakdown(rb, allowed_metrics=allowed, allowed_salts=None) if isinstance(rb := scored.get('breakdown'), dict) and rb else None
def task_allowed_telemetry_salts(obj):
    if obj is None:
        return ()
    sc, tk = getattr(obj, 'schema', None), getattr(obj, 'task', obj)
    raw = sc.document.get('salts') if isinstance(sc, DirectZipSchema) else ((tk.direct_zip or {}).get('salts') if getattr(tk, 'type', None) == 'direct_zip' and isinstance(getattr(tk, 'direct_zip', None), dict) else None)
    return tuple(dict.fromkeys(str(x) if isinstance(x, int) and not isinstance(x, bool) else x.strip() for x in (raw if isinstance(raw, (list, tuple)) else ()) if (isinstance(x, int) and not isinstance(x, bool)) or (isinstance(x, str) and x.strip())))
task_allowed_telemetry_metrics = lambda task: () if (task is None or task.type != 'direct_zip') else tuple(sorted((DIRECT_ZIP_TRACK_METRICS - ALLOWED_SLICE_METRICS) | {str(x) for x in ((task.direct_zip or {}).get('allowed_breakdown_metrics') or ()) if isinstance(x, str) and x.strip()}))
def utc_epoch(value):
    require(isinstance(value, str), 'timestamp must be ISO UTC')
    st = datetime.fromisoformat(value)
    require(st.tzinfo is not None and st.utcoffset() == timezone.utc.utcoffset(st), 'timestamp must be UTC')
    return st.timestamp()
def _check_score(sc):
    ds, px = (sc.get('dev_score'), sc.get('proxy_score')) if isinstance(sc, dict) else (None, None)
    if type(ds) not in (int, float) or not isfinite(ds) or (px is not None and (type(px) not in (int, float) or not isfinite(px))):
        raise ScoreSchemaError('invalid score output')
    return float(ds), (float(px) if px is not None else None)
@dataclass(frozen=True)
class AccountPolicy:
    accounts: dict
    selected_account: str
    reserve_final: int = 1
    def __post_init__(self):
        norm, sel = {identifier(n.lower()): r for n, r in self.accounts.items()}, self.selected_account.lower()
        require(len(norm) == len(self.accounts) and set(norm.values()) <= {'main', 'test'} and norm.get('zhitaoz') == 'main' and sel in norm and type(self.reserve_final) is int and self.reserve_final >= 1, 'invalid Kaggle account policy')
        object.__setattr__(self, 'accounts', norm), object.__setattr__(self, 'selected_account', sel)
def load_contract(path):
    if (p := Path(path)).suffix.lower() not in {'.yml', '.yaml'}:
        return read_object(p, 'Kaggle task contract')
    import yaml
    try:
        raw = yaml.safe_load(p.read_text())
    except yaml.YAMLError:
        raise ValueError('invalid Kaggle task YAML') from None
    require(isinstance(raw, dict), 'expected structured Kaggle task')
    return {**raw, **{k: raw[k].isoformat() for k in ('research_deadline', 'submission_deadline') if isinstance(raw.get(k), datetime)}}
_KT_REQ = ('competition', 'type', 'metric', 'direction', 'validation_root', 'fixed_split', 'scorer_entrypoint', 't0_mount', 't0_entry', 'env_root', 'auth_mode', 'research_deadline', 'submission_deadline', 'seal_buffer_sec', 'account_policy', 'gpu', 'model', 'model_budget', 'round_id')
_KT_OPT = (('submission_filename', str, 'submission.csv'), ('context_window', int, 200000), ('vision_input', bool, False), ('pi_api', str, 'anthropic-messages'), ('online_tools', tuple, ()), ('readonly', Any, None), ('type_c', Any, None), ('timeouts', Any, None), ('eval_timeouts', Any, None), ('score_timeout', Any, None), ('delivery_timeout', Any, None), ('min_effect', float, 1e-6), ('expose_val_residuals', bool, False), ('full_test_samples', Any, None), ('full_test_scale', Any, None), ('inference_budget_sec', Any, None), ('direct_zip', Any, None), ('t0_dev_score', Any, None), ('t0_verified_lb', Any, None), ('platform_submissions_disabled', bool, False), ('online_submit_allowed', Any, None), ('enable_platform', Any, None), ('platform_submissions_disabled_reason', Any, None), ('max_concurrent_subagents', Any, None), ('workspace_snapshot', Any, None), ('gpu_borrow_exclude', Any, None), ('data_ready_sentinel', Any, None))
class _KaggleTaskMethods:
    def __post_init__(self):
        [identifier(s) for s in (self.competition, self.round_id, self.submission_filename)]
        require(self.type in ('csv', 'type_c', 'direct_zip') and self.direction in DIRECTIONS and self.metric.strip() and self.auth_mode in ('gateway', 'subscription') and self.model.strip() and type(self.seal_buffer_sec) is int and self.seal_buffer_sec > 0 and self.research_end + self.seal_buffer_sec <= self.submission_end and bool(self.type_c) == (self.type == 'type_c') and bool(self.direct_zip) == (self.type == 'direct_zip') and (self.type == 'direct_zip' or (isinstance(self.fixed_split, str) and bool(self.fixed_split.strip()))), 'invalid Kaggle task contract')
        extract_contract_eval_timeouts({'eval_timeouts': self.eval_timeouts, 'score_timeout': self.score_timeout, 'delivery_timeout': self.delivery_timeout})
        _ = (self.accounts, self.gpu_contract)
    accounts, gpu_contract = property(lambda s: AccountPolicy(**s.account_policy)), property(lambda s: GpuContract(**s.gpu))
    research_end, submission_end = property(lambda s: utc_epoch(s.research_deadline)), property(lambda s: utc_epoch(s.submission_deadline))
    deadline = property(lambda s: Deadline(s.research_end + s.seal_buffer_sec, replay=False, seal_window=s.seal_buffer_sec, competition_end=s.submission_end))
    verified_t0_dev_score = property(lambda s: float(v) if (v := s.t0_dev_score if s.t0_dev_score is not None else (s.direct_zip.get('t0_dev_score') if isinstance(s.direct_zip, dict) else None)) is not None else None)
    verified_t0_lb = property(lambda s: next((float(v) for v in (s.t0_verified_lb, (s.direct_zip or {}).get('t0_verified_lb'), (s.type_c or {}).get('t0_verified_lb')) if v is not None), None))
    def validation_lock(self, *, validate_private):
        validate_private(root := Path(self.validation_root).resolve(strict=True))
        lock = ValidationLock.open(root / 'VALIDATION_LOCK.json', root, self.scorer_entrypoint)
        doc = read_object(lock.path, 'validation lock')
        require(doc.get('primary', doc).get('metric') == self.metric and lock.direction == DIRECTIONS[self.direction], 'metric or direction differs from lock')
        return lock, doc
    def locked_type_c_t0(self, lock_doc):
        if (base := lock_doc.get('t0_baseline')) is None and self.t0_dev_score is None:
            return None
        sc = base.get('dev_score') if isinstance(base, dict) else None
        require(type(sc) in (int, float) and isfinite(sc) and (self.t0_dev_score is None or self.t0_dev_score == sc), 'invalid Type C T0 score')
        return float(sc)
    def binding(self, *, validate_private, local=LOCAL, reconcile_only=False):
        require((env := Path(self.env_root).resolve()) != local.resolve() and env.is_relative_to(local.resolve()), 'env_root must be on worker-local NVMe')
        lock, lock_doc = self.validation_lock(validate_private=validate_private)
        root, locked_t0 = lock.root, (self.locked_type_c_t0(lock_doc) if self.type == 'type_c' and not reconcile_only else None)
        if self.type == 'direct_zip':
            cfg = self.direct_zip
            spy, dpy = Path(cfg.get('scorer_python') or sys.executable), Path(cfg.get('delivery_python') or sys.executable)
            require(isinstance(cfg, dict) and isinstance(cfg.get('delivery_entrypoint'), str) and cfg['delivery_entrypoint'] in dict(lock.files) and spy.is_file() and dpy.is_file(), 'invalid direct_zip config')
            sp, t0 = (local_path(root, self.fixed_split) if self.fixed_split else lock.path), local_path(root, self.t0_mount)
            doc = read_object(sp, 'direct_zip split') if self.fixed_split else dict(cfg)
            t0_sha = doc.get('t0_sha256') or cfg.get('t0_sha256')
            require(isinstance(t0_sha, str) and artifact_hash(t0) == t0_sha, 'trusted T0 invalid')
            validate_zip_file(local_path(t0, self.t0_entry) if t0.is_dir() else t0)
            nd = {'t0_sha256': t0_sha, 'fold': doc.get('fold', cfg.get('fold', 'direct_zip')), 'seed': doc.get('seed', cfg.get('seed', 0)), **({'salts': doc.get('salts', cfg.get('salts'))} if doc.get('salts', cfg.get('salts')) is not None else {}), **({'t0_dev_score': self.verified_t0_dev_score} if self.verified_t0_dev_score is not None else {})}
            return TaskBinding(self, root, env, lock, DirectZipSchema(sp, nd, cfg['delivery_entrypoint'], spy, dpy), t0)
        require(self.fixed_split in dict(lock.files), 'fixed split must be in lock')
        schema, t0 = PredictionSchema.open(local_path(root, self.fixed_split), lock), local_path(root, self.t0_mount)
        require(artifact_hash(t0) == schema.document['t0_sha256'], 'trusted T0 differs from frozen split')
        return TaskBinding(self, root, env, lock, schema, t0, locked_t0)
KaggleTask = make_dataclass('KaggleTask', [*((n, Any) for n in _KT_REQ), *_KT_OPT], bases=(_KaggleTaskMethods,), frozen=True)
def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as fh:
        rd = csv.DictReader(fh, strict=True)
        require(bool(rd.fieldnames) and len(set(rd.fieldnames)) == len(rd.fieldnames), 'CSV columns missing or duplicated')
        yield rd.fieldnames
        for row in rd:
            require(None not in row and all(v is not None for v in row.values()), 'CSV row width differs')
            yield row
@dataclass(frozen=True)
class PredictionSchema:
    path: Path
    document: dict
    development_keys: Path
    test_keys: Path
    @classmethod
    def open(cls, path, lock):
        sp = read_object(path, 'fixed split')
        require(all(sp.get(m) in dict(lock.files) for m in ('development_keys', 'test_keys', 't0_oof', 't0_test_pred')) and bool(sp.get('key_columns')) and bool(sp.get('prediction_columns')) and bool(sp.get('fold_column')), 'bad split schema')
        return cls(path, sp, local_path(lock.root, sp['development_keys']), local_path(lock.root, sp['test_keys']))
    def check(self, path, *, development, expected=None, minimum=1, limit=None, submission=False):
        sp, ks, fold = self.document, self.document['key_columns'], self.document['fold_column']
        wanted, ref = [*ks, *([fold] if development else []), *sp['prediction_columns']], csv_rows(expected or (self.development_keys if development else self.test_keys))
        require(set(ks) <= set(next(ref)), 'fixed split lacks key columns')
        exp_ks = [tuple(r[k] for k in ks) for r in ref]
        require(len(exp_ks) >= minimum and len(exp_ks) == len(set(exp_ks)) and (limit is None or len(exp_ks) <= limit), 'bad fixed split keys')
        rows, pending = csv_rows(Path(path)), set(exp_ks)
        require(next(rows) == wanted, 'prediction columns or order differ')
        for idx, r in enumerate(rows):
            key = tuple(r[k] for k in ks)
            require(key in pending and (not submission or key == exp_ks[idx]) and (not development or r[fold] == str(sp['fold'])), 'prediction key or fold invalid')
            pending.remove(key)
            [require(isfinite(float(r[c])), 'NaN or infinity in prediction') for c in sp.get('numeric_columns', sp['prediction_columns'])]
        require(not pending, 'missing fixed split rows')
        return len(exp_ks)
DirectZipSchema = make_dataclass('DirectZipSchema', [('path', Path), ('document', dict), ('delivery_entrypoint', str), ('scorer_python', Path), ('delivery_python', Path)], namespace={'check': lambda self, path, *, development=False, expected=None, minimum=1, limit=None, submission=False: (validate_zip_file(Path(path)), 1)[1]}, frozen=True)
@dataclass(frozen=True)
class TaskBinding:
    task: Any
    root: Path
    env_root: Path
    lock: ValidationLock
    schema: Any
    t0: Path
    locked_t0_dev_score: float | None = None
    @property
    def t0_dev_score(self):
        return self.locked_t0_dev_score if self.locked_t0_dev_score is not None else self.task.verified_t0_dev_score
    def resolve_zip(self, a, entry=None):
        return validate_zip_file(local_path(a, entry or self.task.submission_filename) if Path(a).is_dir() else Path(a))
    def _run_zip(self, py, entry, zip_path, prefix, out_name):
        with tempfile.TemporaryDirectory(prefix=prefix, dir='/tmp') as tmp:
            out = Path(tmp) / out_name
            done = subprocess.run([str(py), '-B', str(self.root / entry), '--candidate', str(zip_path), '--output', str(out)], cwd=self.root, env=_ZIP_ENV, capture_output=True, text=True, check=False)
            return done.returncode, (read_object(out, out_name) if out.is_file() else None)
    def score_direct_zip(self, artifact, entry=None):
        require(isinstance(self.schema, DirectZipSchema), 'requires direct_zip binding')
        rc, sc = self._run_zip(self.schema.scorer_python, self.task.scorer_entrypoint, self.resolve_zip(artifact, entry), 'gen2-zip-score-', 'score_output.json')
        if rc != 0 or not isinstance(sc, dict) or sc.get('valid') is False:
            raise ValueError(f'direct_zip scorer failed (rc={rc})')
        ds, px = _check_score(sc)
        bd = _sanitize_direct_zip_breakdown(sc, extra_metrics=tuple(str(m) for m in ((self.task.direct_zip or {}).get('allowed_breakdown_metrics') or ()) if isinstance(m, str)), allowed_salts=task_allowed_telemetry_salts(self))
        return {'dev_score': ds, 'proxy_score': px, **({'sample_count': len(sc['samples'])} if isinstance(sc.get('samples'), list) and sc['samples'] else {}), **({'breakdown': bd} if bd is not None else {})}
    def validate_direct_zip_delivery(self, artifact, entry=None):
        require(isinstance(self.schema, DirectZipSchema), 'requires direct_zip binding')
        rc, doc = self._run_zip(self.schema.delivery_python, self.schema.delivery_entrypoint, self.resolve_zip(artifact, entry), 'gen2-zip-delivery-', 'delivery_output.json')
        if rc != 0 or (doc or {}).get('valid') is False or (doc or {}).get('delivery_valid') in (0, False):
            from .kaggle_bridge import PlatformRejected
            raise PlatformRejected('direct_zip_delivery_rejected', public_detail='direct_zip_delivery_rejected')
        return {'delivery_ready': True, 'delivery_valid': True, **{k: doc[k] for k in DIRECT_ZIP_DELIVERY_FIELDS if k in (doc or {})}}
    def evaluator(self):
        schema, task = self.schema, self.task
        if task.type == 'direct_zip':
            return Evaluator(task.scorer_entrypoint, lambda c, p, e, m, **_: Evidence(target=(s := self.score_direct_zip(c, e))['dev_score'], proxy=s.get('proxy_score'), exact=p is not None, ruler='development' if p else None, parent_sha256=artifact_hash(p) if p else None), lambda _: ('kaggle', 'direct-zip artifact'), target_ruler='development')
        def measure(cand, parent, entry, mode, *, oof_path=None, test_pred_path=None):
            require(oof_path is not None and test_pred_path is not None, 'requires archived OOF and test predictions')
            schema.check(oof_path, development=True), schema.check(test_pred_path, development=False)
            done = subprocess.run([sys.executable, '-I', '-B', str(self.root / task.scorer_entrypoint), '--oof', str(oof_path), '--test-pred', str(test_pred_path), '--fixed-split', str(schema.path), '--metric', task.metric, '--fold', str(schema.document['fold']), '--seed', str(schema.document['seed'])], cwd=self.root, env={k: _ZIP_ENV[k] for k in ('PATH', 'LANG', 'CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS')}, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=True)
            ds, px = _check_score(json.loads(done.stdout))
            return Evidence(target=ds, proxy=px, exact=parent is not None, ruler='development' if parent else None, parent_sha256=artifact_hash(parent) if parent else None)
        return Evaluator(task.scorer_entrypoint, measure, lambda _: ('kaggle', 'fixed-fold predictions'), target_ruler='development')
