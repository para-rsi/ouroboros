"""Frozen read-only Host code snapshot for long Gen 2 runs."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tarfile
import tempfile
import time


def _utc_iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _git_info(repo_root: Path) -> tuple[str | None, bool]:
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        ).strip()
        return sha or None, bool(status)
    except (OSError, subprocess.SubprocessError):
        return None, True


def _snapshot_tree_sha256(snapshot_dir: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(snapshot_dir.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(snapshot_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(_file_sha256(path).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def _set_files_readonly(snapshot_dir: Path) -> None:
    """Make all code files inside snapshot read-only (a-w) while keeping directories removable."""
    for path in snapshot_dir.rglob("*"):
        if path.is_symlink():
            continue
        if path.is_file():
            mode = path.stat().st_mode
            path.chmod(mode & ~0o222)


def remove_snapshot(snapshot_dir: Path) -> None:
    """Safely remove a read-only host snapshot directory."""
    snapshot_dir = Path(snapshot_dir)
    if not snapshot_dir.exists():
        return
    for root, dirs, files in os.walk(snapshot_dir, topdown=False):
        root_p = Path(root)
        for name in files:
            p = root_p / name
            if not p.is_symlink():
                p.chmod(p.stat().st_mode | stat.S_IWUSR)
        for name in dirs:
            p = root_p / name
            if not p.is_symlink():
                p.chmod(p.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
    snapshot_dir.chmod(snapshot_dir.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
    shutil.rmtree(snapshot_dir)


def create_host_snapshot(repo_root: Path, run_dir: Path, *, now: float | None = None) -> dict:
    """Snapshot runner code into <run_dir>/_host_snapshot/ without mutating repo_root."""
    repo_root = Path(repo_root).resolve()
    run_dir = Path(run_dir).resolve()
    dest = run_dir / "_host_snapshot"
    if dest.exists() and (repo_root == dest or repo_root.is_relative_to(dest)):
        meta_path = dest / "SNAPSHOT_META.json"
        if meta_path.is_file():
            try:
                existing = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(existing, dict):
                    return existing
            except (OSError, ValueError):
                pass
        return {
            "snapshot_path": str(dest),
            "source_repo": str(repo_root),
            "tree_sha256": _snapshot_tree_sha256(dest),
            "reused_existing_snapshot": True,
        }
    run_dir.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        remove_snapshot(dest)

    git_sha, git_dirty = _git_info(repo_root)
    with tempfile.TemporaryDirectory(prefix=".host-snap-", dir=run_dir) as tmp:
        staged = Path(tmp) / "snapshot"
        staged.mkdir(parents=True, exist_ok=True)
        used_archive = False
        if git_sha and not git_dirty:
            tar_path = Path(tmp) / "archive.tar"
            proc = subprocess.run(
                ["git", "-C", str(repo_root), "archive", "--format=tar", "-o", str(tar_path), "HEAD"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0 and tar_path.is_file():
                with tarfile.open(tar_path, "r") as tf:
                    tf.extractall(staged, filter="data")
                used_archive = True

        if not used_archive:
            # Deterministic snapshot of tracked + non-ignored worktree files (never mutating repo_root)
            listed = subprocess.run(
                ["git", "-C", str(repo_root), "ls-files", "-co", "--exclude-standard", "-z"],
                capture_output=True,
                timeout=30,
                check=False,
            )
            if listed.returncode == 0:
                rel_paths = [p.decode("utf-8", errors="surrogateescape") for p in listed.stdout.split(b"\0") if p]
            else:
                rel_paths = [
                    p.relative_to(repo_root).as_posix()
                    for p in repo_root.rglob("*")
                    if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts
                ]
            for rel in sorted(set(rel_paths)):
                src = repo_root / rel
                if not src.exists() or src.is_dir():
                    continue
                if src.is_symlink():
                    continue
                if "__pycache__" in Path(rel).parts or Path(rel).suffix == ".pyc":
                    continue
                out = staged / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, out)

        snap_sha = _snapshot_tree_sha256(staged)
        _set_files_readonly(staged)
        staged.replace(dest)

    return {
        "host_git_sha": git_sha,
        "host_git_dirty": git_dirty,
        "snapshot_method": "git_archive" if (git_sha and not git_dirty) else "worktree_copy",
        "snapshot_path": str(dest),
        "snapshot_sha256": snap_sha,
        "created_at_utc": _utc_iso(now),
    }


def snapshot_env(snapshot_dir: Path, meta: dict, base_env: dict | None = None) -> dict[str, str]:
    """Build subprocess environment running strictly from the frozen snapshot."""
    env = dict(os.environ if base_env is None else base_env)
    snap = str(Path(snapshot_dir).resolve())
    integ = str((Path(snapshot_dir) / "integrations").resolve())
    existing = env.get("PYTHONPATH", "")
    parts = [snap, integ]
    if existing:
        parts.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["GEN2_FROZEN_SNAPSHOT_ACTIVE"] = "1"
    env["GEN2_FROZEN_SNAPSHOT_PATH"] = snap
    env["GEN2_FROZEN_SNAPSHOT_META"] = json.dumps(meta, ensure_ascii=False, separators=(",", ":"))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env
