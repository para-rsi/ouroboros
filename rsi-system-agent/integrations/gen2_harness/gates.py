"""The validation lock and final-selection boundary."""
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from inspect import Parameter, signature
from math import isfinite
import json
from pathlib import Path
import re

from .contracts import artifact_hash, artifact_items, digest, local_path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class ValidationLock:
    root: Path
    path: Path
    version: str
    direction: int
    files: tuple[tuple[str, str], ...]
    entry: str

    @classmethod
    def open(cls, path: Path, root: Path, entry: str):
        root, path = root.resolve(strict=True), path.resolve(strict=True)
        require(path.name == 'VALIDATION_LOCK.json' and path.is_relative_to(root), 'expected Host validation lock')
        raw = path.read_bytes()
        doc = json.loads(raw)
        primary = doc.get('primary', doc)
        split = doc.get('split_keys', doc.get('task1_group_keys'))
        cutoff = doc.get('cutoff', doc.get('initial_training', {}).get('end_exclusive'))
        require(doc.get('version') and isinstance(doc.get('data_version'), str) and doc['data_version'].strip()
                and isinstance(primary.get('metric'), str) and primary['metric'].strip()
                and isinstance(split, list) and split and all(isinstance(key, str) and key for key in split)
                and len(set(split)) == len(split), 'lock is missing data version, metric or split keys')
        require(isinstance(cutoff, str) and datetime.fromisoformat(cutoff).utcoffset() is not None,
                'lock requires a timezone-aware data cutoff')
        directions = {'max': 1, 'maximize': 1, 'min': -1, 'minimize': -1}
        require(primary.get('direction') in directions, 'invalid metric direction')
        files = doc.get('sha256', {})
        require(isinstance(files, dict) and entry in files and len(files) >= 2
                and all(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) for value in files.values()),
                'lock must bind score entry and dependencies by SHA-256')
        lock = cls(root, path, sha256(raw).hexdigest(), directions[primary['direction']], tuple(files.items()), entry)
        lock.verify()
        return lock

    def verify(self) -> None:
        require(digest(self.path) == self.version, 'validation lock changed')
        for name, expected in self.files:
            require(digest(local_path(self.root, name)) == expected, f'locked file changed: {name}')


def check_split(train: Path, test: Path, **options) -> dict:
    from scripts.adversarial_split_check import run_adversarial_split_check

    report = run_adversarial_split_check(train, test, **options)
    require(report['status'] in {'ok', 'warning', 'acknowledged'} and isfinite(report['auc']),
            f"adversarial split check failed: {report['status']}")
    return report


def split_configuration(options):
    from scripts.adversarial_split_check import run_adversarial_split_check

    defaults = {name: param.default for name, param in signature(run_adversarial_split_check).parameters.items()
                if param.kind is Parameter.KEYWORD_ONLY and param.default is not Parameter.empty}
    return json.loads(json.dumps({**defaults, **(options or {})}, default=str, allow_nan=False))


@dataclass(frozen=True)
class OpeningInputs:
    manifest: Path
    t0_receipt: Path
    t0_artifact: Path
    t0_entry: str

    def bind(self, lock, split) -> dict:
        from scripts.adversarial_split_check import _resolve_tabular_source

        manifest, receipt, t0 = (path.absolute() for path in (self.manifest, self.t0_receipt, self.t0_artifact))
        for path in (manifest, receipt, t0):
            local_path(lock.root, path.relative_to(lock.root).as_posix())
        locked = dict(lock.files)
        manifest_sha = digest(manifest)
        require(locked.get(manifest.relative_to(lock.root).as_posix()) == manifest_sha,
                'input manifest must be bound by the validation lock')
        rows = {row['file']: row for row in json.loads(manifest.read_bytes())['files']}
        views = []
        for path in split:
            path = Path(path).absolute()
            local_path(manifest.parent, path.relative_to(manifest.parent).as_posix())
            _, files, _ = _resolve_tabular_source(path)
            require(files, 'split must select files from the sealed input manifest')
            used = {}
            for file in files:
                name = file.relative_to(manifest.parent).as_posix()
                expected = rows.get(name, {})
                source = local_path(manifest.parent, name)
                require(source.stat().st_size == expected.get('bytes') and digest(source) == expected.get('sha256'),
                        'split input differs from the sealed manifest')
                used[name] = expected['sha256']
            views.append(dict(path=str(path), files=used))
        require(len(views) == 2 and not views[0]['files'].keys() & views[1]['files'].keys(),
                'train and development split must use distinct sealed inputs')

        receipt_bytes = receipt.read_bytes()
        trust = json.loads(receipt_bytes)
        t0_sha = artifact_hash(t0)
        entry = local_path(t0, self.t0_entry) if t0.is_dir() else t0
        require(entry.is_file() and (t0.is_dir() or self.t0_entry == t0.name) and
                trust.get('entry', self.t0_entry) == self.t0_entry, 'T0 entry differs from its receipt')
        require(trust['status'] == 'ready' and trust['public_snapshot_sha256'] == manifest_sha,
                'T0 start receipt and sealed inputs differ')
        if 'package_sha256' in trust:
            bundle_file = t0 / 'BUNDLE_MANIFEST.json'
            require(locked.get(bundle_file.relative_to(lock.root).as_posix()) == digest(bundle_file),
                    'T0 package manifest must be bound by the validation lock')
            bundle = json.loads(bundle_file.read_bytes())
            actual = {file.relative_to(t0).as_posix(): (file.stat().st_size, digest(file))
                      for file in artifact_items(t0) if file.is_file() and file != bundle_file}
            require(trust['package_sha256'] == bundle['package_sha256'] and actual == {
                row['file']: (row['bytes'], row['sha256']) for row in bundle['files']}, 'T0 package differs from its receipt')
        else:
            require(trust.get('artifact_sha256') == t0_sha, 'T0 artifact differs from its receipt')
        return dict(manifest=str(manifest), manifest_sha256=manifest_sha, split=views,
                    t0_receipt=str(receipt), t0_receipt_sha256=sha256(receipt_bytes).hexdigest(), t0_sha256=t0_sha,
                    t0_entry=self.t0_entry)


@dataclass(frozen=True, init=False)
class Deadline:
    run_end: float
    seal_window: float
    replay: bool
    competition_end: float | None
    final_freeze_window: float

    def __init__(self, run_end, replay=True, window_seconds=None, *, seal_window=None,
                 competition_end=None, final_freeze_window=48 * 3600):
        require(window_seconds is None or seal_window is None, 'provide one run seal window')
        window = seal_window if seal_window is not None else window_seconds
        if window is None:
            window = 3600 if replay else 1800
        require(isfinite(run_end) and isfinite(window) and window > 0, 'invalid run seal window')
        require((competition_end is None or isfinite(competition_end)) and
                48 * 3600 <= final_freeze_window <= 72 * 3600, 'invalid competition freeze window')
        for name, value in dict(run_end=run_end, seal_window=window, replay=replay,
                                competition_end=competition_end, final_freeze_window=final_freeze_window).items():
            object.__setattr__(self, name, value)

    @property
    def end(self):
        return self.run_end

    @property
    def window_seconds(self):
        return self.seal_window

    @property
    def freeze_at(self):
        return self.run_end - self.seal_window

    def phase(self, now: float) -> str:
        return 'expired' if now >= self.run_end else 'sealed' if now >= self.freeze_at else 'research'

    def final_phase(self, now: float) -> str:
        if self.competition_end is None:
            return 'sealed'
        if now >= self.competition_end:
            return 'expired'
        return 'sealed' if now >= self.competition_end - self.final_freeze_window else 'research'


def check_portfolio(stable: str, diverse: str, choices: list[dict], direction: int, ruler: str, *, distinct_families=True) -> None:
    from scripts.pre_deadline_selection_audit import select_recommended_top2, validate_confirmed_refs

    refs = [stable, diverse]
    issues = validate_confirmed_refs('gen2', refs, choices, max_selections=2)
    require(not issues, f"final selection audit failed: {[issue['reason'] for issue in issues]}")
    by_ref = {row['ref']: row for row in choices}
    if distinct_families:
        require(by_ref[stable]['family'] != by_ref[diverse]['family'], 'final seats require distinct verified families')
    comparable = [row for row in choices if row['ruler'] == ruler]
    best = select_recommended_top2(comparable, direction='max' if direction == 1 else 'min', max_selections=1)
    require(by_ref[stable]['ruler'] == ruler and by_ref[stable]['public_score'] == best[0]['public_score'],
            'stable seat must match the best eligible score')
