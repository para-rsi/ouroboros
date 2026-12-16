"""Filesystem boundaries, run directories, mount syntax, and private dir checks."""
from contextlib import contextmanager
import fcntl, os, time
from pathlib import Path
from ._host import atomic_text, identifier

STATE, LOCAL, DISK4 = Path.home() / ".local/state/gen2-host", Path("/mnt/zt/local"), Path("/mnt/zt/disk4")
PYTHON_ENV, PYTHON_ENV_FULL = LOCAL / "runtimes/ml-py311", LOCAL / "runtimes/ml-py311-full"
PI_RUNTIME_ENV = "RSI_PI_RUNTIME_DIR"
DEFAULT_PI = DISK4 / "runtimes/pi-1.10.0"
resolve_pi_runtime = lambda: Path(v).expanduser() if (v := os.environ.get(PI_RUNTIME_ENV, "").strip()) else DEFAULT_PI
PI, CATALOG, CUDA, SHARED_CUDA = resolve_pi_runtime(), DISK4 / "asset-catalog/ASSET_CATALOG.json", Path("/usr/local/cuda-12.9"), DISK4 / "runtimes/gen2-cuda-12.9-devel"
GPU16_NFS_ROOTS = ("/mnt/zt/disk4", "/mnt/disk4", "/mnt/disk1", "/mnt/disk2", "/mnt/disk3", "/mnt/zengzhitao/disk1", "/mnt/zengzhitao/disk2")
is_gpu16_nfs_path = lambda path: any((s := str(Path(path).resolve())) == r or s.startswith(r + "/") for r in GPU16_NFS_ROOTS)
def local_private(path: Path | str) -> Path:
    p = Path(path).resolve()
    if is_gpu16_nfs_path(p) or Path(path).is_symlink():
        raise ValueError(f"private path must be local non-symlink: {path}")
    return p
def _verify_priv(path: Path | str, *, create: bool) -> Path:
    p = local_private(path)
    if create:
        p.mkdir(mode=0o700, parents=True, exist_ok=True)
    elif not p.is_dir():
        raise ValueError(f"GPU16 private directory not found: {p}")
    info = p.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("GPU16 private directory must be owned by the runner with mode 0700")
    return p
private_directory = lambda path: _verify_priv(path, create=True)
private_directory_readonly = lambda path: _verify_priv(path, create=False)
def disjoint(*paths) -> None:
    roots = [Path(p).resolve() for p in paths]
    if any(r.is_relative_to(o) or o.is_relative_to(r) for i, r in enumerate(roots) for o in roots[i + 1:]):
        raise ValueError("public work, input, scratch and private state must be disjoint")
@contextmanager
def writer(path: Path):
    (p := Path(path)).mkdir(parents=True, exist_ok=True)
    with (p / "writer.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("run has an active writer") from None
        yield
def run_paths(run: Path | str, state_base: Path | str = STATE):
    rd = Path(run).resolve()
    pd = private_directory(Path(state_base) / identifier(rd.name, "run_id"))
    disjoint(rd, pd)
    if (work := rd / "work").is_symlink():
        raise ValueError("work must be a run-owned directory")
    return rd, work, pd
def mount_arg(source: Path | str, target: str, read_only: bool = True, *, recursive_readonly: bool = True) -> str:
    if not (src := str(source)).startswith("/") or "," in src or "\n" in src:
        raise ValueError("invalid bind source")
    return f"type=bind,source={src},target={target}" + ("" if not read_only else ",readonly,bind-propagation=rprivate" + (",bind-recursive=readonly" if recursive_readonly else ""))
def notes_health(work: Path, now: float | None = None) -> dict:
    if not (p := Path(work) / "NOTES.md").is_file():
        return {"exists": False, "age_sec": None, "bytes": 0}
    st = p.stat()
    return {"exists": True, "age_sec": max(0.0, round((time.time() if now is None else now) - st.st_mtime, 1)), "bytes": st.st_size}
atomic_line = lambda path, value: atomic_text(path, str(value).rstrip("\n") + "\n", mode=0o644)
