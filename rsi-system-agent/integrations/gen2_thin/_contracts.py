"""Pure-plumbing artifact hashing, path confinement, and live snapshot capture."""

from __future__ import annotations

from contextlib import ExitStack
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import shutil
import stat
import time

MAX_ARTIFACT_BYTES = 8 * 1024**3
MAX_ARTIFACT_FILES = 16_384


class BudgetExpired(TimeoutError):
    """Raised when artifact capture or verification exceeds the host deadline."""


def capture_checkpoint(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise BudgetExpired("artifact capture or verification exceeded Host budget")


def digest(path: Path, *, deadline: float | None = None) -> str:
    with Path(path).open("rb") as stream:
        if deadline is None:
            return file_digest(stream, "sha256").hexdigest()
        hashed = sha256()
        while True:
            capture_checkpoint(deadline)
            chunk = stream.read(1024**2)
            if not chunk:
                return hashed.hexdigest()
            hashed.update(chunk)


def artifact_items(path: Path, *, deadline: float | None = None) -> list[Path]:
    path = Path(path)
    if path.is_symlink():
        raise ValueError("symbolic link is outside the artifact contract")
    items = []
    size = 0
    pending = [path]
    while pending:
        capture_checkpoint(deadline)
        item = pending.pop()
        info = item.lstat()
        directory = stat.S_ISDIR(info.st_mode)
        if not directory and not stat.S_ISREG(info.st_mode):
            raise ValueError("artifact must contain only regular files and directories")
        size += 0 if directory else info.st_size
        items.append(item)
        if size > MAX_ARTIFACT_BYTES:
            raise ValueError("artifact exceeds the total byte or file count limit")
        if directory:
            with os.scandir(item) as entries:
                for child in entries:
                    pending.append(Path(child.path))
                    if len(items) + len(pending) > MAX_ARTIFACT_FILES:
                        raise ValueError("artifact exceeds the total byte or file count limit")
    return sorted(items)


def artifact_kind(path: Path) -> str:
    return "directory" if Path(path).is_dir() else "file"


def local_path(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("expected a workspace-relative path")
    root_path = Path(root)
    candidate = root_path / name
    if candidate.resolve(strict=True) != candidate:
        raise ValueError("symbolic links are outside the candidate contract")
    return candidate


def artifact_hash(path: Path, *, deadline: float | None = None, captured_digests: dict[Path, str] | None = None) -> str:
    path = Path(path)
    items = artifact_items(path, deadline=deadline)
    if not any(item.is_file() for item in items):
        raise ValueError("empty artifact")
    kind = artifact_kind(path)
    inventory = [
        (
            item.relative_to(path).as_posix(),
            artifact_kind(item),
            item.stat().st_mode & 0o777,
            (captured_digests[item] if captured_digests is not None else digest(item, deadline=deadline))
            if item.is_file() else None,
        )
        for item in items
    ]
    return sha256(kind.encode() + b"\0" + json.dumps(inventory, separators=(",", ":")).encode()).hexdigest()


def verify_delivery(path: Path, identity: dict, *, deadline: float | None = None) -> None:
    path = Path(path)
    if artifact_kind(path) != identity["kind"]:
        raise ValueError("delivery artifact type differs")
    if artifact_hash(path, deadline=deadline) != identity["sha256"]:
        raise ValueError("validated and delivery SHA-256 differ")
    entry = local_path(path, identity["entry"]) if path.is_dir() else path
    if not entry.is_file() or digest(entry, deadline=deadline) != identity["entry_sha256"]:
        raise ValueError("delivery entry differs")


def stored_path(root: Path, candidate_id: str, identity: dict, *, area: str = "promoted") -> Path:
    path = Path(root) / area / candidate_id
    return path / identity["entry"] if identity["kind"] == "file" else path


def copy_artifact(source: Path, destination: Path, *, into_empty_dir: bool = False) -> None:
    source = Path(source)
    destination = Path(destination)
    artifact_items(source)
    if source.is_dir():
        shutil.copytree(source, destination, symlinks=True, dirs_exist_ok=into_empty_dir)
    else:
        shutil.copy2(source, destination, follow_symlinks=False)


def copy_live_artifact(workspace: Path, relative: Path, destination: Path, deadline: float | None) -> tuple[dict[Path, str], int]:
    """Freeze a live workspace and hash the bytes written to private storage."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    size = count = 0
    digests = {}

    def copy(fd: int, target: Path) -> None:
        nonlocal size, count
        capture_checkpoint(deadline)
        info = os.fstat(fd)
        directory = stat.S_ISDIR(info.st_mode)
        if not (directory or stat.S_ISREG(info.st_mode)):
            raise ValueError("artifact must contain only regular files and directories")
        count += 1
        size += 0 if directory else info.st_size
        if count > MAX_ARTIFACT_FILES or size > MAX_ARTIFACT_BYTES:
            raise ValueError("artifact exceeds the total byte or file count limit")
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
            hashed = sha256()
            with open(fd, "rb", closefd=False) as reader, target.open("xb") as writer:
                while remaining:
                    capture_checkpoint(deadline)
                    chunk = reader.read(min(remaining, 1024**2))
                    if not chunk:
                        raise ValueError("artifact changed during capture")
                    writer.write(chunk)
                    hashed.update(chunk)
                    remaining -= len(chunk)
            after = os.fstat(fd)
            if (after.st_size, after.st_mtime_ns) != (info.st_size, info.st_mtime_ns):
                raise ValueError("artifact changed during capture")
            digests[target] = hashed.hexdigest()
        target.chmod(info.st_mode & 0o777)

    with ExitStack() as opened:
        fd = os.open(workspace, flags | os.O_DIRECTORY)
        opened.callback(os.close, fd)
        for name in Path(relative).parts:
            fd = os.open(name, flags, dir_fd=fd)
            opened.callback(os.close, fd)
        copy(fd, Path(destination))
    return digests, size
