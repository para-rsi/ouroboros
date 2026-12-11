"""Shared low-level helpers: secure 0700/0600 atomic I/O, locking, path confinement, SHA256, worker site map."""

from __future__ import annotations

import ctypes
import ctypes.util
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import tempfile
from typing import Any, Iterator

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
VALID_LANES: frozenset[str] = frozenset({"live", "research_dev"})


@dataclass(frozen=True)
class WorkerSite:
    hostname: str
    ip: str
    user: str = "zengzhitao"

    def ssh_options_cmd(self, *, connect_timeout: int = 10) -> list[str]:
        return [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            f"ConnectTimeout={connect_timeout}",
        ]

    def ssh_base_cmd(self, *, connect_timeout: int = 10) -> list[str]:
        return [*self.ssh_options_cmd(connect_timeout=connect_timeout), f"{self.user}@{self.ip}"]


WORKER_SITES: dict[str, WorkerSite] = {
    "gpu16": WorkerSite("gpu16", "172.28.4.16"),
    "gpu03": WorkerSite("gpu03", "172.28.4.3"),
    "gpu52": WorkerSite("gpu52", "172.28.4.52"),
    "gpu81": WorkerSite("gpu81", "172.28.4.81"),
    "gpu224": WorkerSite("gpu224", "172.27.128.224"),
}

DEFAULT_STATE_ROOT = Path.home() / ".local/state/gen2-host"
DEFAULT_LIVE_LAKE_ROOT = Path("/mnt/zt/disk4/trajectory-lake")
DEFAULT_RESEARCH_LAKE_ROOT = Path("/mnt/disk3/zengzhitao/rsi-research/trajectory-lake")
DEFAULT_ALLOWED_SCRATCH_ROOTS: tuple[Path, ...] = (Path("/mnt/zt/local"),)


def validate_single_segment(value: str, label: str = "identifier") -> str:
    """Validate strict single-segment path component (forbids '/', '..', globs, control chars, leading '.')."""
    if not isinstance(value, str) or not value or ".." in value or not _SAFE_SEGMENT_RE.fullmatch(value):
        raise ValueError(f"Invalid single-segment {label}: {value!r}")
    return value


def validate_lane(lane: str) -> str:
    if lane not in VALID_LANES:
        raise ValueError(f"Unsupported lane: {lane!r}")
    return lane


def detect_local_host_key(sites: dict[str, WorkerSite] | None = None) -> str | None:
    """Detect current host's worker site key from OS hostname/FQDN (e.g. `ucloud-wlcb-gpu-016` -> `gpu16`); never guesses."""
    site_map = sites if sites is not None else WORKER_SITES
    if not site_map:
        return None
    raw_names: set[str] = set()
    for candidate in (socket.gethostname(), socket.getfqdn()):
        if isinstance(candidate, str) and candidate.strip():
            low = candidate.strip().lower()
            raw_names.add(low)
            raw_names.add(low.split(".", 1)[0])
            for m in re.finditer(r"(?:^|[^a-z0-9])gpu-?0*(\d+)(?:$|[^a-z0-9])", low):
                num = int(m.group(1))
                raw_names.add(f"gpu{num}")
                raw_names.add(f"gpu{num:02d}")
    for key in site_map:
        if key.lower() in raw_names:
            return key
    return None


def validate_no_symlink_ancestors(path: Path, *, stop_at: Path | None = None) -> None:
    """Walk EVERY path component from `/` (or `stop_at`) down to `path` and fail-closed on any symlink."""
    p = Path(path)
    if not p.is_absolute():
        raise ValueError(f"Path must be absolute for ancestor symlink check: {p}")
    if ".." in p.parts:
        raise ValueError(f"Refusing parent-traversal '..' component in path: {p}")
    stop_norm = Path(os.path.normpath(str(stop_at))) if stop_at is not None else None
    walk = Path("/")
    for part in p.parts[1:]:
        walk = walk / part
        if stop_norm is not None and not walk.is_relative_to(stop_norm) and walk != stop_norm:
            continue
        if walk.is_symlink():
            raise ValueError(f"Symlink component rejected at: {walk}")


def assert_confined_to(target: Path, root: Path, *, allow_missing_leaf: bool = True) -> Path:
    """Ensure `target` resolves strictly inside `root` with zero `..` escapes and zero symlink components."""
    root_resolved = Path(root).resolve()
    target_path = Path(target)
    if ".." in target_path.parts:
        raise ValueError(f"Refusing parent-traversal '..' component in path: {target_path}")
    if target_path.is_symlink():
        raise ValueError(f"Refusing symlink target: {target_path}")
    if allow_missing_leaf:
        # Walk up to nearest existing parent to check confinement and no symlink escape
        cur = target_path
        rel_parts: list[str] = []
        while not cur.exists():
            if cur.is_symlink():
                raise ValueError(f"Refusing symlink component: {cur}")
            if cur.name in ("", ".", ".."):
                raise ValueError(f"Refusing unsafe missing path segment {cur.name!r} in {target_path}")
            rel_parts.append(cur.name)
            if cur.parent == cur:
                break
            cur = cur.parent
        if cur.is_symlink():
            raise ValueError(f"Refusing symlink ancestor: {cur}")
        resolved_base = cur.resolve(strict=True)
        candidate_resolved = Path(os.path.normpath(str(resolved_base.joinpath(*reversed(rel_parts)))))
    else:
        candidate_resolved = target_path.resolve(strict=True)

    if not candidate_resolved.is_relative_to(root_resolved):
        raise ValueError(f"Path escapes confined root {root_resolved}: {target_path}")

    # Verify no existing component below root_resolved is a symlink
    rel = candidate_resolved.relative_to(root_resolved)
    walk = root_resolved
    for part in rel.parts:
        if part in ("", ".", ".."):
            raise ValueError(f"Unsafe relative component {part!r} in {target_path}")
        walk = walk / part
        if walk.is_symlink():
            raise ValueError(f"Symlink component inside confined root: {walk}")
    return candidate_resolved


def paths_overlap(path_a: Path, path_b: Path) -> bool:
    """Return True if path_a and path_b are equal or one is an ancestor of the other."""
    ra = Path(os.path.normpath(str(Path(path_a).resolve())))
    rb = Path(os.path.normpath(str(Path(path_b).resolve())))
    return ra == rb or ra.is_relative_to(rb) or rb.is_relative_to(ra)


def ensure_private_dir(path: Path, *, confined_root: Path | None = None) -> Path:
    """Create directory and enforce strict 0700 on it and any newly created parents."""
    target = Path(path)
    if confined_root is not None:
        assert_confined_to(target, confined_root, allow_missing_leaf=True)
    missing: list[Path] = []
    cur = target
    stop_resolved = Path(confined_root).resolve() if confined_root is not None else None
    while not cur.exists():
        missing.append(cur)
        parent = cur.parent
        if parent == cur or (stop_resolved is not None and parent.resolve() == stop_resolved):
            break
        cur = parent
    target.mkdir(mode=0o700, parents=True, exist_ok=True)
    for d in reversed(missing):
        os.chmod(d, 0o700)
    os.chmod(target, 0o700)
    return target


@contextmanager
def file_lock(lock_path: Path, *, confined_root: Path | None = None) -> Iterator[None]:
    """Exclusive persistent fcntl.flock lock with 0700 parent dir and 0600 lock file."""
    lp = Path(lock_path)
    ensure_private_dir(lp.parent, confined_root=confined_root)
    if confined_root is not None:
        assert_confined_to(lp, confined_root, allow_missing_leaf=True)
    fd = os.open(lp, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        os.fchmod(fd, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


@contextmanager
def shared_file_lock(lock_path: Path, *, confined_root: Path | None = None) -> Iterator[None]:
    """Shared persistent fcntl.flock (LOCK_SH) for consistent same-generation reads."""
    lp = Path(lock_path)
    ensure_private_dir(lp.parent, confined_root=confined_root)
    if confined_root is not None:
        assert_confined_to(lp, confined_root, allow_missing_leaf=True)
    fd = os.open(lp, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        os.fchmod(fd, 0o600)
        fcntl.flock(fd, fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def chmod_tree_private(root: Path) -> None:
    """Enforce 0700 on all directories and 0600 on all regular files under root (reject symlinks)."""
    root = Path(root)
    if root.is_symlink():
        raise ValueError(f"Refusing to chmod symlink: {root}")
    if root.is_dir():
        os.chmod(root, 0o700)
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dp = Path(dirpath)
            os.chmod(dp, 0o700)
            for dname in dirnames:
                sub = dp / dname
                if sub.is_symlink():
                    raise ValueError(f"Unexpected symlink directory: {sub}")
                os.chmod(sub, 0o700)
            for fname in filenames:
                fp = dp / fname
                if fp.is_symlink():
                    raise ValueError(f"Unexpected symlink file: {fp}")
                os.chmod(fp, 0o600)
    elif root.is_file():
        os.chmod(root, 0o600)


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant forbidden: {token!r}")


def strict_json_loads(raw: str) -> Any:
    """Strict RFC-8259 JSON parser rejecting NaN, Infinity, and -Infinity (Quick-Fix #1)."""
    return json.loads(raw, parse_constant=_reject_json_constant)


def read_json_object(path: Path) -> dict[str, Any]:
    raw = Path(path).read_text(encoding="utf-8")
    obj = strict_json_loads(raw)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return obj


_AT_FDCWD = -100
_RENAME_EXCHANGE = 2
_LIBC_RENAMEAT2 = None


def _get_libc_renameat2():
    global _LIBC_RENAMEAT2
    if _LIBC_RENAMEAT2 is None:
        libc_name = ctypes.util.find_library("c") or "libc.so.6"
        libc = ctypes.CDLL(libc_name, use_errno=True)
        fn = libc.renameat2
        fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        _LIBC_RENAMEAT2 = fn
    return _LIBC_RENAMEAT2


def _renameat2_exchange(src: Path, dst: Path) -> None:
    """Single-syscall Linux atomic directory exchange via renameat2(..., RENAME_EXCHANGE)."""
    fn = _get_libc_renameat2()
    rc = fn(_AT_FDCWD, os.fsencode(src), _AT_FDCWD, os.fsencode(dst), _RENAME_EXCHANGE)
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(src), None, str(dst))


def _fsync_dir(directory: Path) -> None:
    try:
        dfd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass


def publish_directory_generation(
    staging_dir: Path,
    target_dir: Path,
    *,
    confined_root: Path | None = None,
    required_existing_marker: str | None = None,
    expected_marker_identity: dict[str, Any] | None = None,
) -> Path:
    """Atomically swap a complete, 0700/0600-verified staging directory into `target_dir` (Must-Fix #8 & #13).

    Uses a persistent `flock` lock and single-syscall Linux `renameat2(..., RENAME_EXCHANGE)` when
    `target_dir` already exists, eliminating any missing-target window between generations. When
    `required_existing_marker` is set, refuses to replace a pre-existing directory lacking that marker file;
    when `expected_marker_identity` is also set, verifies the existing marker JSON matches every `(key, value)`
    inside the publish lock before swapping!
    """
    staging = Path(staging_dir)
    target = Path(target_dir)
    if confined_root is not None:
        assert_confined_to(staging, confined_root, allow_missing_leaf=False)
        assert_confined_to(target, confined_root, allow_missing_leaf=True)
    ensure_private_dir(target.parent, confined_root=confined_root)
    chmod_tree_private(staging)

    lock_path = target.parent / f".{target.name}.publish.lock"
    with file_lock(lock_path, confined_root=confined_root):
        if target.is_symlink():
            raise ValueError(f"Refusing to replace symlink target_dir: {target}")
        if target.exists():
            if not target.is_dir():
                raise ValueError(f"Refusing to replace non-directory target: {target}")
            if required_existing_marker is not None:
                marker_path = target / required_existing_marker
                if not marker_path.is_file() or marker_path.is_symlink():
                    raise ValueError(
                        f"Refusing to overwrite existing directory without marker {required_existing_marker!r}: {target}"
                    )
                if expected_marker_identity:
                    try:
                        existing_doc = read_json_object(marker_path)
                    except Exception as exc:
                        raise ValueError(
                            f"Refusing to overwrite existing directory with unreadable marker {required_existing_marker!r}"
                        ) from exc
                    for id_key, expected_val in expected_marker_identity.items():
                        if existing_doc.get(id_key) != expected_val:
                            raise ValueError(
                                f"Refusing to overwrite existing directory: marker identity mismatch on {id_key!r}"
                            )
            # Single-syscall zero-window atomic exchange: staging <-> target
            _renameat2_exchange(staging, target)
            _fsync_dir(target.parent)
            # `staging` now holds the previous generation; remove it cleanly
            shutil.rmtree(staging, ignore_errors=True)
        else:
            os.rename(staging, target)
            _fsync_dir(target.parent)
    return target


def verify_run_sealed_exit(state_dir: Path, run_doc: dict[str, Any], judge_doc: dict[str, Any] | None = None) -> tuple[bool, str | None]:
    """Fail-closed check that a run has exited & sealed before U-Local / L1 / L2 reads trajectory artifacts (Must-Fix #8)."""
    import math

    if run_doc.get("box_stopped") is not True:
        return False, "run_box_not_stopped"
    wexit = run_doc.get("writer_exited_at")
    if not isinstance(wexit, (int, float)) or isinstance(wexit, bool) or not math.isfinite(wexit) or wexit <= 0:
        return False, "missing_valid_writer_exited_at"
    phase = str(run_doc.get("phase") or "")
    run_path_raw = run_doc.get("run_path")
    if not isinstance(run_path_raw, str) or not run_path_raw:
        return False, "missing_run_path"
    run_path = Path(run_path_raw)
    host_dir = Path(state_dir) / "host"
    task = str((judge_doc or {}).get("task") or "")

    if task == "kaggle":
        required_files = ("SEAL.json", "FINAL_CLOSEOUT.json", "DELIVERY.json")
    elif task == "darvin":
        required_files = ("RESULT.json",)
    elif task == "rsi_research":
        required_files = ("SEAL.json", "RESULT.json")
    else:
        required_files = ("SEAL.json",)

    has_receipts = all(
        (host_dir / fn).is_file() and not (host_dir / fn).is_symlink() and (run_path / fn).is_file() and not (run_path / fn).is_symlink()
        for fn in required_files
    )
    if not has_receipts:
        return False, f"missing_required_sealed_receipts:{','.join(required_files)}"
    if phase != "sealed" and task != "darvin":
        return False, f"run_phase_not_sealed:{phase or 'empty'}"
    return True, None


def extract_darvin_judge_config(judge_doc: dict[str, Any]) -> dict[str, Any]:
    """Return the Darvin task configuration section from JUDGE.json (fail-closed on ambiguity).

    Supports both standard `judge_doc["darvin"]` and task-named single-section Darvin JUDGE.json
    layouts (e.g. `{"task": "darvin", "<task_key>": {...}}`) without hardcoding problem names.
    """
    if isinstance(judge_doc.get("darvin"), dict):
        return judge_doc["darvin"]
    dict_sections = [
        v
        for k, v in judge_doc.items()
        if k not in ("task", "platform") and isinstance(v, dict)
    ]
    if len(dict_sections) == 1:
        return dict_sections[0]
    return {}


def atomic_write_json(
    path: Path,
    payload: Any,
    *,
    mode: int = 0o600,
    confined_root: Path | None = None,
) -> None:
    """Atomically write JSON with fsync and 0600 permissions."""
    target = Path(path)
    ensure_private_dir(target.parent, confined_root=confined_root)
    if confined_root is not None:
        assert_confined_to(target, confined_root, allow_missing_leaf=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        os.chmod(target, mode)
    finally:
        tmp_path.unlink(missing_ok=True)


def atomic_write_text(
    path: Path,
    content: str,
    *,
    mode: int = 0o600,
    confined_root: Path | None = None,
) -> None:
    """Atomically write UTF-8 text with fsync and strict 0600 permissions."""
    target = Path(path)
    ensure_private_dir(target.parent, confined_root=confined_root)
    if confined_root is not None:
        assert_confined_to(target, confined_root, allow_missing_leaf=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        os.chmod(target, mode)
    finally:
        tmp_path.unlink(missing_ok=True)


def atomic_write_jsonl(
    path: Path,
    records: list[Any],
    *,
    mode: int = 0o600,
    confined_root: Path | None = None,
) -> None:
    """Atomically write JSONL (sort_keys=True, allow_nan=False) with fsync and 0600 permissions."""
    lines = [json.dumps(rec, ensure_ascii=False, sort_keys=True, allow_nan=False) for rec in records]
    payload = ("\n".join(lines) + "\n") if lines else ""
    atomic_write_text(path, payload, mode=mode, confined_root=confined_root)


def infer_lane(run_id: str, judge_doc: dict[str, Any] | None = None, run_doc: dict[str, Any] | None = None) -> str:
    """Determine physical lane ('live' vs 'research_dev') without mixing tracks."""
    if isinstance(judge_doc, dict) and judge_doc.get("task") == "rsi_research":
        return "research_dev"
    run_path = str((run_doc or {}).get("run_path") or "")
    if run_id.startswith("rsi-research-") or "/rsi-research/" in run_path:
        return "research_dev"
    return "live"
