"""Delivery artifact hashing, path validation, and safe checkpoint copy helpers."""
from hashlib import sha256
from pathlib import Path
import json, os, shutil, stat, time

MAX_ARTIFACT_BYTES, MAX_ARTIFACT_FILES = 8 * 1024**3, 16_384
class BudgetExpired(RuntimeError):
    pass
def _chk_dl(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() > deadline:
        raise BudgetExpired("artifact budget expired")
def digest(path: Path, *, deadline: float | None = None) -> str:
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            _chk_dl(deadline)
            h.update(chunk)
    return h.hexdigest()
def local_path(root: Path, relative: str) -> Path:
    base = Path(root).resolve()
    p = (base / str(relative)).resolve()
    if not p.is_relative_to(base):
        raise ValueError(f"path escapes root: {relative}")
    return p
def artifact_kind(path: Path) -> str:
    p = Path(path)
    if p.is_symlink():
        raise ValueError("artifact must not be a symlink")
    if p.is_file() or p.is_dir():
        return "file" if p.is_file() else "directory"
    raise ValueError(f"artifact not found: {p}")
def artifact_items(path: Path, *, deadline: float | None = None) -> list[Path]:
    p = Path(path)
    if p.is_symlink():
        raise ValueError("symbolic link is outside the artifact contract")
    items, total, pending = [], 0, [p]
    while pending:
        _chk_dl(deadline)
        item = pending.pop()
        info = item.lstat()
        is_dir = stat.S_ISDIR(info.st_mode)
        if not is_dir and not stat.S_ISREG(info.st_mode):
            raise ValueError("artifact must contain only regular files and directories")
        total += 0 if is_dir else info.st_size
        items.append(item)
        if total > MAX_ARTIFACT_BYTES:
            raise ValueError("artifact exceeds the total byte or file count limit")
        if is_dir:
            with os.scandir(item) as entries:
                for ch in entries:
                    pending.append(Path(ch.path))
                    if len(items) + len(pending) > MAX_ARTIFACT_FILES:
                        raise ValueError("artifact exceeds the total byte or file count limit")
    return sorted(items)
def artifact_hash(path: Path, *, deadline: float | None = None, captured_digests: dict[Path, str] | None = None) -> str:
    p = Path(path)
    items = artifact_items(p, deadline=deadline)
    if not any(c.is_file() for c in items):
        raise ValueError("empty artifact")
    kind = artifact_kind(p)
    inv = [(c.relative_to(p).as_posix(), artifact_kind(c), c.stat().st_mode & 0o777, (captured_digests[c] if captured_digests is not None else digest(c, deadline=deadline)) if c.is_file() else None) for c in items]
    return sha256(kind.encode() + b"\0" + json.dumps(inv, separators=(",", ":")).encode()).hexdigest()
def verify_delivery(path: Path, identity: dict | str | None = None, *, deadline: float | None = None) -> dict:
    p, kind, sha = Path(path), artifact_kind(path), artifact_hash(path, deadline=deadline)
    if isinstance(identity, dict):
        if kind != identity["kind"] or sha != identity["sha256"]:
            raise ValueError("delivery artifact type or SHA-256 differs")
        entry = local_path(p, identity["entry"]) if p.is_dir() else p
        if not entry.is_file() or digest(entry, deadline=deadline) != identity["entry_sha256"]:
            raise ValueError("delivery entry differs")
    elif isinstance(identity, str) and identity and sha != identity:
        raise ValueError("artifact sha256 mismatch")
    return {"ok": True, "kind": kind, "sha256": sha, "bytes": p.stat().st_size if kind == "file" else sum(c.stat().st_size for c in artifact_items(p) if c.is_file())}
stored_path = lambda root, cid, identity="artifact", *, area="promoted": (Path(root) / area / str(cid) / identity["entry"] if identity.get("kind") == "file" else Path(root) / area / str(cid)) if isinstance(identity, dict) else (Path(root) / area / str(cid) / str(identity))
def copy_artifact(source: Path, destination: Path, *, into_empty_dir: bool = False) -> str:
    s, d, sha = Path(source), Path(destination), artifact_hash(source)
    d.parent.mkdir(parents=True, exist_ok=True)
    if s.is_file():
        shutil.copy2(s, d)
    else:
        d.exists() and not into_empty_dir and shutil.rmtree(d)
        shutil.copytree(s, d, symlinks=False, dirs_exist_ok=into_empty_dir)
    return sha
copy_live_artifact = copy_artifact
def capture_checkpoint(src: Path, dst_root: Path, name: str = "artifact") -> dict:
    sha = artifact_hash(src)
    target = stored_path(dst_root, sha, name, area="checkpoints")
    not target.exists() and copy_artifact(src, target)
    return {"sha256": sha, "path": str(target), "kind": artifact_kind(src)}
