"""The request is agent-owned. The four receipt sections are Host-owned."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path
import shutil
from typing import Callable


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def artifact_files(path: Path) -> list[Path]:
    if path.is_symlink():
        raise ValueError('symbolic link is outside the artifact contract')
    items = [path, *sorted(path.rglob('*'))] if path.is_dir() else [path]
    if any(item.is_symlink() or not (item.is_file() or item.is_dir()) for item in items):
        raise ValueError('artifact must contain only regular files and directories')
    return [item for item in items if item.is_file()]


def artifact_hash(path: Path) -> str:
    files = artifact_files(path)
    if not files:
        raise ValueError('empty artifact')
    if path.is_file():
        return digest(path)
    inventory = [(item.relative_to(path).as_posix(), digest(item), item.stat().st_mode & 0o111)
                 for item in files]
    return sha256(json.dumps(inventory, separators=(',', ':')).encode()).hexdigest()


def copy_artifact(source: Path, destination: Path) -> None:
    artifact_files(source)
    if source.is_dir():
        shutil.copytree(source, destination, symlinks=True)
    else:
        shutil.copy2(source, destination, follow_symlinks=False)


def local_path(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or Path(name).is_absolute() or '..' in Path(name).parts:
        raise ValueError('expected a workspace-relative path')
    candidate = root / name
    if candidate.resolve(strict=True) != candidate:
        raise ValueError('symbolic links are outside the candidate contract')
    return candidate


def check_return(workspace: Path, request: dict) -> tuple[Path, Path]:
    if not isinstance(request, dict) or set(request) - {'artifact', 'entry', 'line_id', 'evidence'}:
        raise ValueError('return accepts artifact, entry, line_id and evidence only')
    if not isinstance(request.get('line_id'), str) or not request['line_id'].strip():
        raise ValueError('a Host line_id is required')
    evidence = request.get('evidence', [])
    if not isinstance(evidence, list) or any(not local_path(workspace, item).is_file() for item in evidence):
        raise ValueError('evidence must list local files')
    artifact = local_path(workspace, request.get('artifact'))
    entry = local_path(artifact, request.get('entry')) if artifact.is_dir() else artifact
    if not entry.is_file() or (artifact.is_file() and request.get('entry') != artifact.name):
        raise ValueError('entry must name a file in the artifact')
    artifact_files(artifact)
    return artifact, entry


def freeze_evidence(workspace, names, host_root, candidate_id):
    if not names:
        return []
    vault = host_root / 'evidence' / candidate_id
    vault.mkdir(parents=True)
    refs = []
    for index, name in enumerate(names):
        source = local_path(workspace, name)
        dest = vault / f'{index}-{source.name}'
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


@dataclass(frozen=True)
class Artifact:
    sha256: str
    fingerprint: str


@dataclass(frozen=True)
class Evidence:
    target: float | None = None
    proxy: float | None = None
    interval: tuple[float, float] | None = None  # Paired directional delta on the reported ruler.
    exact: bool = False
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
