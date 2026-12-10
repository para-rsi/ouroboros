"""Separate the GPU16 authority directory from public work and box mounts."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile

from ._host import identifier

STATE = Path.home() / ".local/state/gen2-host"
LOCAL = Path("/mnt/zt/local")
DISK4 = Path("/mnt/zt/disk4")
PYTHON_ENV = LOCAL / "runtimes/ml-py311"
PYTHON_ENV_FULL = LOCAL / "runtimes/ml-py311-full"
PI = DISK4 / "runtimes/pi-1.8.0"
CATALOG = DISK4 / "asset-catalog/ASSET_CATALOG.json"
CUDA = Path("/usr/local/cuda-12.9")
SHARED_CUDA = DISK4 / "runtimes/gen2-cuda-12.9-devel"
GPU16_NFS_ROOTS: tuple[Path, ...] = (
    Path("/mnt/zt/disk4"),
    Path("/mnt/disk4"),
    Path("/mnt/disk1"),
    Path("/mnt/disk2"),
    Path("/mnt/disk3"),
    Path("/mnt/zengzhitao/disk1"),
    Path("/mnt/zengzhitao/disk2"),
    Path("/mnt/zengzhitao/disk3"),
)


def is_gpu16_nfs_path(path) -> bool:
    """Pure lexical check whether path targets a GPU16-exported NFS root (zero syscalls)."""
    raw = os.path.normpath(os.fspath(path))
    for root in GPU16_NFS_ROOTS:
        root_s = str(root)
        if raw == root_s or raw.startswith(root_s + "/"):
            return True
    return False


def local_private(path):
    path = Path(path).resolve()
    local = path.is_relative_to(LOCAL)
    # The local NVMe bind is disjoint from the exported subtree on the same device.
    if not (local or path.is_relative_to(Path.home().resolve()) or path.is_relative_to(Path("/tmp"))):
        raise ValueError("private state requires the GPU16 home filesystem or local NVMe")
    ancestor = next(parent for parent in (path, *path.parents) if parent.exists())
    fs = subprocess.check_output(["findmnt", "-nT", str(ancestor), "-o", "FSTYPE"], text=True).strip()
    if fs not in {"ext4", "xfs", "btrfs", "tmpfs"}:
        raise ValueError("private state is not on a GPU16 local filesystem")
    for source in (Path("/etc/exports"), *Path("/etc/exports.d").glob("*.exports")):
        if not source.exists():
            continue
        for line in source.read_text().splitlines():
            fields = line.split("#", 1)[0].split()
            if fields and fields[0].startswith("/") and path.is_relative_to(Path(fields[0]).resolve()):
                raise ValueError("private state is under an NFS export")
    return path


def private_directory(path):
    path = local_private(path)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("GPU16 private directory must be owned by the runner with mode 0700")
    return path


def private_directory_readonly(path):
    """Read-only private directory check for --preflight-only: never creates directories."""
    path = local_private(path)
    if not path.is_dir():
        raise ValueError(f"GPU16 private directory not found: {path}")
    info = path.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("GPU16 private directory must be owned by the runner with mode 0700")
    return path


def disjoint(*paths):
    roots = [Path(path).resolve() for path in paths]
    for i, root in enumerate(roots):
        if any(root.is_relative_to(other) or other.is_relative_to(root) for other in roots[i + 1:]):
            raise ValueError("public work, input, scratch and private state must be disjoint")


@contextmanager
def writer(path):
    with (path / "writer.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("run has an active writer") from None
        yield


def run_paths(run, state_base):
    run = Path(run).resolve()
    private = private_directory(Path(state_base) / identifier(run.name))
    disjoint(run, private)
    work = run / "work"
    if work.is_symlink():
        raise ValueError("work must be a run-owned directory")
    return run, work, private


def mount_arg(source, target, read_only=True, *, recursive_readonly=True):
    source = str(source)
    if not source.startswith("/") or "," in source or "\n" in source:
        raise ValueError("invalid bind source")
    if not read_only:
        return f"type=bind,source={source},target={target}"
    ro_opts = ",readonly,bind-propagation=rprivate" + (",bind-recursive=readonly" if recursive_readonly else "")
    return f"type=bind,source={source},target={target}{ro_opts}"


def notes_health(work, now):
    try:
        st = (work / "NOTES.md").lstat()
        if stat.S_ISREG(st.st_mode):
            return {"exists": True, "size_bytes": st.st_size, "age_sec": round(max(now - st.st_mtime, 0))}
    except FileNotFoundError:
        pass
    return {"exists": False, "size_bytes": 0, "age_sec": None}


def atomic_line(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".summary-", delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
