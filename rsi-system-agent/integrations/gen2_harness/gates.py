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
