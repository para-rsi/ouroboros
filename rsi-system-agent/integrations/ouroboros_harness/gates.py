"""Validation lock and run/competition deadlines."""
from datetime import datetime
from hashlib import sha256
import json, re
from math import isfinite
from pathlib import Path
from .contracts import digest, local_path
def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)
class ValidationLock:
    def __init__(self, root, path, version, direction, files, entry):
        self.root, self.path, self.version, self.direction, self.files, self.entry = root, path, version, direction, files, entry
    @classmethod
    def open(cls, path: Path, root: Path, entry: str):
        root, path = root.resolve(strict=True), path.resolve(strict=True)
        require(path.name == 'VALIDATION_LOCK.json' and path.is_relative_to(root), 'expected Host validation lock')
        raw = path.read_bytes()
        doc = json.loads(raw)
        pri, split = doc.get('primary', doc), doc.get('split_keys', doc.get('task1_group_keys'))
        cutoff = doc.get('cutoff', doc.get('initial_training', {}).get('end_exclusive'))
        ok_s = isinstance(split, list) and bool(split) and all(isinstance(k, str) and k for k in split) and len(set(split)) == len(split)
        require(bool(doc.get('version')) and isinstance(doc.get('data_version'), str) and bool(doc['data_version'].strip())
                and isinstance(pri.get('metric'), str) and bool(pri['metric'].strip()) and ok_s, 'lock missing required fields')
        require(isinstance(cutoff, str) and datetime.fromisoformat(cutoff).utcoffset() is not None, 'lock requires timezone-aware cutoff')
        dirs = {'max': 1, 'maximize': 1, 'min': -1, 'minimize': -1}
        files = doc.get('sha256', {})
        require(pri.get('direction') in dirs and isinstance(files, dict) and entry in files and len(files) >= 2
                and all(isinstance(v, str) and re.fullmatch('[0-9a-f]{64}', v) for v in files.values()), 'invalid direction or sha256')
        lock = cls(root, path, sha256(raw).hexdigest(), dirs[pri['direction']], tuple(files.items()), entry)
        lock.verify()
        return lock
    def verify(self) -> None:
        require(digest(self.path) == self.version, 'validation lock changed')
        for name, exp in self.files:
            require(digest(local_path(self.root, name)) == exp, f'locked file changed: {name}')
class Deadline:
    def __init__(self, run_end, replay=True, window_seconds=None, *, seal_window=None, competition_end=None, final_freeze_window=48 * 3600):
        require(window_seconds is None or seal_window is None, 'provide one run seal window')
        win = seal_window if seal_window is not None else (window_seconds if window_seconds is not None else (3600 if replay else 1800))
        require(isfinite(run_end) and isfinite(win) and win > 0 and (competition_end is None or isfinite(competition_end))
                and 48 * 3600 <= final_freeze_window <= 72 * 3600, 'invalid run or competition freeze window')
        self.run_end, self.seal_window, self.replay, self.competition_end, self.final_freeze_window = run_end, win, replay, competition_end, final_freeze_window
    end = property(lambda self: self.run_end)
    window_seconds = property(lambda self: self.seal_window)
    freeze_at = property(lambda self: self.run_end - self.seal_window)
    def phase(self, now: float) -> str:
        return 'expired' if now >= self.run_end else ('sealed' if now >= self.freeze_at else 'research')
    def final_phase(self, now: float) -> str:
        if self.competition_end is None:
            return 'sealed'
        return 'expired' if now >= self.competition_end else ('sealed' if now >= self.competition_end - self.final_freeze_window else 'research')
