"""The validation lock and final-selection boundary."""
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from math import isfinite
import json
from pathlib import Path
import re

from .contracts import digest, local_path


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


@dataclass(frozen=True)
class Deadline:
    end: float
    replay: bool = True
    window_seconds: float | None = None

    def __post_init__(self):
        window = self.window_seconds if self.window_seconds is not None else (3600 if self.replay else 48 * 3600)
        require(isfinite(self.end) and isfinite(window) and
                (window > 0 if self.replay else 48 * 3600 <= window <= 72 * 3600), 'invalid closeout window')
        object.__setattr__(self, 'window_seconds', window)

    @property
    def freeze_at(self) -> float:
        return self.end - self.window_seconds

    def phase(self, now: float) -> str:
        return 'expired' if now >= self.end else 'sealed' if now >= self.freeze_at else 'research'


def check_portfolio(stable: str, diverse: str, choices: list[dict], direction: int, ruler: str) -> None:
    from scripts.pre_deadline_selection_audit import select_recommended_top2, validate_confirmed_refs

    refs = [stable, diverse]
    issues = validate_confirmed_refs('gen2', refs, choices, max_selections=2)
    require(not issues, f"final selection audit failed: {[issue['reason'] for issue in issues]}")
    by_ref = {row['ref']: row for row in choices}
    require(by_ref[stable]['family'] != by_ref[diverse]['family'], 'final seats require distinct verified families')
    comparable = [row for row in choices if row['ruler'] == ruler]
    best = select_recommended_top2(comparable, direction='max' if direction == 1 else 'min', max_selections=1)
    require(by_ref[stable]['ruler'] == ruler and by_ref[stable]['public_score'] == best[0]['public_score'],
            'stable seat must match the best eligible score')
