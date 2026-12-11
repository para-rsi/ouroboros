"""The request is agent-owned. The four receipt sections are Host-owned."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from math import isfinite
import os
from pathlib import Path
import shutil
import stat
import tempfile
import time
from typing import Callable, Literal

from .budget import BudgetExpired
from .presets import GpuPolicy, PiPreset
from .resources import ResourceLimits

MAX_ARTIFACT_BYTES = 8 * 1024**3
MAX_ARTIFACT_FILES = 16_384  # Count directory entries as well as regular files.


def capture_checkpoint(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise BudgetExpired('artifact capture or verification exceeded Host budget')


def digest(path: Path, *, deadline=None) -> str:
    with path.open('rb') as stream:
        if deadline is None:
            return file_digest(stream, 'sha256').hexdigest()
        hashed = sha256()
        while True:
            capture_checkpoint(deadline)
            chunk = stream.read(1024**2)
            if not chunk:
                return hashed.hexdigest()
            hashed.update(chunk)


def artifact_items(path: Path, *, deadline=None) -> list[Path]:
    if path.is_symlink():
        raise ValueError('symbolic link is outside the artifact contract')
    items = []
    size = 0
    pending = [path]
    while pending:
        capture_checkpoint(deadline)
        item = pending.pop()
        info = item.lstat()
        directory = stat.S_ISDIR(info.st_mode)
        if not directory and not stat.S_ISREG(info.st_mode):
            raise ValueError('artifact must contain only regular files and directories')
        size += 0 if directory else info.st_size
        items.append(item)
        if size > MAX_ARTIFACT_BYTES:
            raise ValueError('artifact exceeds the total byte or file count limit')
        if directory:
            with os.scandir(item) as entries:
                for child in entries:
                    pending.append(Path(child.path))
                    if len(items) + len(pending) > MAX_ARTIFACT_FILES:
                        raise ValueError('artifact exceeds the total byte or file count limit')
    return sorted(items)


def artifact_hash(path: Path, *, deadline=None) -> str:
    items = artifact_items(path, deadline=deadline)
    if not any(item.is_file() for item in items):
        raise ValueError('empty artifact')
    kind = artifact_kind(path)
    inventory = [(item.relative_to(path).as_posix(), artifact_kind(item), item.stat().st_mode & 0o777,
                  digest(item, deadline=deadline) if item.is_file() else None) for item in items]
    return sha256(kind.encode() + b'\0' + json.dumps(inventory, separators=(',', ':')).encode()).hexdigest()


def artifact_kind(path: Path) -> str:
    return 'directory' if path.is_dir() else 'file'


def verify_delivery(path: Path, identity: dict, *, deadline=None) -> None:
    if artifact_kind(path) != identity['kind']:
        raise ValueError('delivery artifact type differs')
    if artifact_hash(path, deadline=deadline) != identity['sha256']:
        raise ValueError('validated and delivery SHA-256 differ')
    entry = local_path(path, identity['entry']) if path.is_dir() else path
    if not entry.is_file() or digest(entry, deadline=deadline) != identity['entry_sha256']:
        raise ValueError('delivery entry differs')


def stored_path(root: Path, candidate_id: str, identity: dict, *, area='promoted') -> Path:
    path = root / area / candidate_id
    return path / identity['entry'] if identity['kind'] == 'file' else path


def copy_artifact(source: Path, destination: Path, *, into_empty_dir=False) -> None:
    artifact_items(source)
    if source.is_dir():
        shutil.copytree(source, destination, symlinks=True, dirs_exist_ok=into_empty_dir)
    else:
        shutil.copy2(source, destination, follow_symlinks=False)


def copy_live_artifact(workspace, relative, destination, deadline):
    """Freeze a live workspace without following renamed or substituted symlinks."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    size = count = 0

    def copy(fd, target):
        nonlocal size, count
        capture_checkpoint(deadline)
        info = os.fstat(fd)
        directory = stat.S_ISDIR(info.st_mode)
        if not (directory or stat.S_ISREG(info.st_mode)):
            raise ValueError('artifact must contain only regular files and directories')
        count += 1
        size += 0 if directory else info.st_size
        if count > MAX_ARTIFACT_FILES or size > MAX_ARTIFACT_BYTES:
            raise ValueError('artifact exceeds the total byte or file count limit')
        if directory:
            target.mkdir(exist_ok=True)
            with os.scandir(fd) as entries:
                for entry in entries:
                    child = os.open(entry.name, flags, dir_fd=fd)
                    try:
                        copy(child, target / entry.name)
                    finally:
                        os.close(child)
        else:
            remaining = info.st_size
            with open(fd, 'rb', closefd=False) as reader, target.open('xb') as writer:
                while remaining:
                    capture_checkpoint(deadline)
                    chunk = reader.read(min(remaining, 1024**2))
                    if not chunk:
                        raise ValueError('artifact changed during capture')
                    writer.write(chunk)
                    remaining -= len(chunk)
        target.chmod(info.st_mode & 0o777)

    with ExitStack() as opened:
        fd = os.open(workspace, flags | os.O_DIRECTORY)
        opened.callback(os.close, fd)
        for name in relative.parts:
            fd = os.open(name, flags, dir_fd=fd)
            opened.callback(os.close, fd)
        copy(fd, destination)


@contextmanager
def stage_artifact(source, parent, entry, *, live_workspace=None, deadline=float('inf')):
    with tempfile.TemporaryDirectory(prefix='.stage-', dir=parent) as temporary:
        root = Path(temporary)
        path = root if source.is_dir() else root / entry
        if live_workspace is None:
            copy_artifact(source, path, into_empty_dir=source.is_dir())
        else:
            copy_live_artifact(live_workspace, source.relative_to(live_workspace), path, deadline)
        yield root, path


def local_path(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or Path(name).is_absolute() or '..' in Path(name).parts:
        raise ValueError('expected a workspace-relative path')
    candidate = root / name
    if candidate.resolve(strict=True) != candidate:
        raise ValueError('symbolic links are outside the candidate contract')
    return candidate


NOTE_FIELDS = ('hypothesis', 'competing_explanation', 'revisit_when')
PREDICTION_FIELDS = ('oof_path', 'test_pred_path')


def experiment_notes(row):
    notes = {key: row[key] for key in NOTE_FIELDS if row.get(key) is not None}
    if any(not isinstance(value, str) for value in notes.values()):
        raise ValueError('experiment notes must be strings')
    return notes


def check_return(workspace: Path, request: dict, *, live=False) -> tuple[Path, Path]:
    fields = {'artifact', 'entry', 'line_id', 'evidence', 'error_id', 'workspace_base', *NOTE_FIELDS, *PREDICTION_FIELDS}
    if not isinstance(request, dict) or set(request) - fields:
        raise ValueError('return contains unsupported fields')
    experiment_notes(request)
    if not isinstance(request.get('line_id'), str) or not request['line_id'].strip():
        raise ValueError('a Host line_id is required')
    evidence = request.get('evidence', [])
    if not isinstance(evidence, list) or any(not local_path(workspace, item).is_file() for item in evidence):
        raise ValueError('evidence must list local files')
    for key in PREDICTION_FIELDS:
        if request.get(key) is not None and not local_path(workspace, request[key]).is_file():
            raise ValueError(f'{key} must name a workspace file')
    artifact = local_path(workspace, request.get('artifact'))
    entry = local_path(artifact, request.get('entry')) if artifact.is_dir() else artifact
    if not entry.is_file() or (artifact.is_file() and request.get('entry') != artifact.name):
        raise ValueError('entry must name a file in the artifact')
    if not live:
        artifact_items(artifact)
    return artifact, entry


def freeze_evidence(workspace, names, host_root, candidate_id, *, live=False, deadline=float('inf')):
    if not names:
        return []
    vault = host_root / 'evidence' / candidate_id
    vault.mkdir(parents=True)
    refs = []
    for index, name in enumerate(names):
        source = local_path(workspace, name)
        dest = vault / f'{index}-{source.name}'
        if live:
            copy_live_artifact(workspace, source.relative_to(workspace), dest, deadline)
        else:
            copy_artifact(source, dest)
        refs.append(dest.relative_to(host_root).as_posix())
    return refs


@dataclass(frozen=True)
class Candidate:
    id: str
    line_id: str
    parent: str | None
    lock_version: str
    entry_sha256: str
    entry: str
    agent_evidence: list[str]
    oof_path: str | None = None
    test_pred_path: str | None = None


@dataclass(frozen=True)
class Artifact:
    kind: str
    sha256: str
    fingerprint: str


@dataclass(frozen=True)
class Evidence:
    target: float | None = None
    proxy: float | None = None
    interval: tuple[float, float] | None = None  # Directional delta against the stated parent.
    exact: bool = False
    ruler: str | None = None
    parent_sha256: str | None = None
    diagnostic: str = ''
    invalid: str | None = None


@dataclass(frozen=True)
class Evaluator:
    entry: str  # Relative to the trusted validation root.
    measure: Callable[[Path, Path | None, str, str], Evidence]
    classify: Callable[[Path], tuple[str, str]]  # Family and mechanism from the frozen artifact.
    fingerprint: Callable[[Path], str] = artifact_hash
    target_ruler: str = 'independent_holdout'
    proxy_ruler: str = 'local_proxy'
    source: Literal['development', 'synthetic'] = 'development'


@dataclass(frozen=True)
class PlatformContract:
    platform: Literal['kaggle', 'darvin', 'research'] = 'research'
    candidate: str | None = None
    artifact: str | None = None
    evaluator: str | None = None
    evidence: str | None = None

    def __post_init__(self):
        if self.platform not in {'kaggle', 'darvin', 'research'}:
            raise ValueError('unknown Gen2 platform')


@dataclass(frozen=True)
class LaunchConfig:
    auth_mode: Literal['subscription', 'gateway']
    preferred_gpu_host: str = 'gpu52'
    platform_contract: PlatformContract = PlatformContract()
    executor: Literal['codex', 'pi'] | None = None
    turn_seconds: float | None = None
    pi_preset: PiPreset = PiPreset()
    gpu_policy: GpuPolicy = GpuPolicy()
    require_judge_probe: bool = False
    python_env: Path | None = None
    resources: ResourceLimits = ResourceLimits()
    runtime_contract: str = ''
    distinct_seat_families: bool = True

    def __post_init__(self):
        if self.auth_mode not in {'subscription', 'gateway'} or not self.preferred_gpu_host.strip():
            raise ValueError('launch requires an auth mode and GPU host preference')
        if self.executor not in {None, 'codex', 'pi'}:
            raise ValueError('unknown launch executor')
        if self.turn_seconds is not None and not (isfinite(self.turn_seconds) and self.turn_seconds > 0):
            raise ValueError('turn wall limit must be finite and positive')
        if type(self.require_judge_probe) is not bool:
            raise ValueError('judge probe setting must be a boolean')
