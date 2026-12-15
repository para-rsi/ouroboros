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
import time
from typing import Any, Iterator

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
VALID_LANES: frozenset[str] = frozenset({"live", "research_dev"})
U_LOCAL_LAUNCH_SCHEMA = "u-local-launch-context-v1"
U_LOCAL_EXIT_SCHEMA = "u-local-exit-fact-v1"
VALID_GENERATION_PROTOCOLS: frozenset[str] = frozenset({"shared_v2", "legacy", "unknown"})
VALID_LAUNCH_STATUSES: frozenset[str] = frozenset(
    {"pending_start", "launched", "exited", "failed", "start_unknown"}
)
AUTHORIZED_LAUNCH_STATUSES: frozenset[str] = frozenset({"launched", "exited"})
LAUNCH_CFG_DIGEST_KEYS: tuple[str, ...] = (
    "schema",
    "run_id",
    "attempt_id",
    "lane",
    "line",
    "task",
    "target_id",
    "target_slug",
    "tech_memory_mode",
    "explicit_prior_mode",
    "prior_u_local_dirs",
    "prior_sources",
    "frozen_tree_path",
    "frozen_tree_sha256",
    "frozen_memory_manifest_path",
    "frozen_memory_manifest_sha256",
    "auto_u_local",
    "save_assets",
    "update_tree_if_uncontested",
    "tree_writeback_reserved",
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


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


def _prepare_lock_parent(
    parent: Path,
    *,
    confined_root: Path | None = None,
    chmod_parent: bool = True,
) -> Path:
    """Prepare a lock file's parent directory.

    When `chmod_parent=False`, never chmods an already-existing parent directory (e.g. an existing
    `run_dir`), only setting `0700` on newly created missing directory segments.
    """
    target = Path(parent)
    if chmod_parent:
        return ensure_private_dir(target, confined_root=confined_root)
    if confined_root is not None:
        assert_confined_to(target, confined_root, allow_missing_leaf=True)
    if target.is_symlink():
        raise ValueError(f"Refusing symlink lock parent directory: {target}")
    if target.exists():
        if not target.is_dir():
            raise ValueError(f"Lock parent is not a directory: {target}")
        return target
    missing: list[Path] = []
    cur = target
    stop_resolved = Path(confined_root).resolve() if confined_root is not None else None
    while not cur.exists():
        if cur.is_symlink():
            raise ValueError(f"Refusing symlink ancestor for lock parent: {cur}")
        missing.append(cur)
        par = cur.parent
        if par == cur or (stop_resolved is not None and par.resolve() == stop_resolved):
            break
        cur = par
    target.mkdir(mode=0o700, parents=True, exist_ok=True)
    for d in reversed(missing):
        os.chmod(d, 0o700)
    return target


def publish_lock_path(target_dir: Path) -> Path:
    """Canonical per-directory publish lock path (`<parent>/.<name>.publish.lock`)."""
    t = Path(target_dir)
    return t.parent / f".{t.name}.publish.lock"


def _open_lock_fd(
    lock_path: Path,
    *,
    confined_root: Path | None = None,
    chmod_parent: bool = True,
) -> int:
    lp = Path(lock_path)
    _prepare_lock_parent(lp.parent, confined_root=confined_root, chmod_parent=chmod_parent)
    if confined_root is not None:
        assert_confined_to(lp, confined_root, allow_missing_leaf=True)
    fd = os.open(lp, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        os.fchmod(fd, 0o600)
    except Exception:
        os.close(fd)
        raise
    return fd


@contextmanager
def _flock_guard(
    lock_path: Path,
    lock_op: int,
    *,
    confined_root: Path | None = None,
    chmod_parent: bool = True,
) -> Iterator[None]:
    fd = _open_lock_fd(lock_path, confined_root=confined_root, chmod_parent=chmod_parent)
    try:
        fcntl.flock(fd, lock_op)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


@contextmanager
def file_lock(
    lock_path: Path,
    *,
    confined_root: Path | None = None,
    chmod_parent: bool = True,
) -> Iterator[None]:
    """Exclusive persistent fcntl.flock lock with 0600 lock file."""
    with _flock_guard(lock_path, fcntl.LOCK_EX, confined_root=confined_root, chmod_parent=chmod_parent):
        yield


@contextmanager
def shared_file_lock(
    lock_path: Path,
    *,
    confined_root: Path | None = None,
    chmod_parent: bool = True,
) -> Iterator[None]:
    """Shared persistent fcntl.flock (LOCK_SH) for consistent same-generation reads."""
    with _flock_guard(lock_path, fcntl.LOCK_SH, confined_root=confined_root, chmod_parent=chmod_parent):
        yield


@contextmanager
def bounded_file_lock(
    lock_path: Path,
    *,
    timeout_sec: float,
    confined_root: Path | None = None,
    chmod_parent: bool = False,
    poll_interval_sec: float = 0.05,
) -> Iterator[bool]:
    """Bounded exclusive persistent fcntl.flock lock using monotonic deadline; yields True if acquired else False."""
    fd = _open_lock_fd(lock_path, confined_root=confined_root, chmod_parent=chmod_parent)
    acquired = False
    try:
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    acquired = False
                    break
                time.sleep(min(poll_interval_sec, remaining))
        yield acquired
    finally:
        if acquired:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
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
    already_locked: bool = False,
    chmod_parent: bool = True,
) -> Path:
    """Atomically swap a complete, 0700/0600-verified staging directory into `target_dir` (Must-Fix #8 & #13).

    Uses a persistent `flock` lock and single-syscall Linux `renameat2(..., RENAME_EXCHANGE)` when
    `target_dir` already exists, eliminating any missing-target window between generations. When
    `required_existing_marker` is set, refuses to replace a pre-existing directory lacking that marker file;
    when `expected_marker_identity` is also set, verifies the existing marker JSON matches every `(key, value)`
    inside the publish lock before swapping!
    When `already_locked=True`, assumes the caller already holds `target.parent / f".{target.name}.publish.lock"`
    exclusively and avoids re-acquiring it. When `chmod_parent=False`, does not chmod an existing `target.parent`.
    """
    from contextlib import nullcontext

    staging = Path(staging_dir)
    target = Path(target_dir)
    if confined_root is not None:
        assert_confined_to(staging, confined_root, allow_missing_leaf=False)
        assert_confined_to(target, confined_root, allow_missing_leaf=True)
    _prepare_lock_parent(target.parent, confined_root=confined_root, chmod_parent=chmod_parent)
    chmod_tree_private(staging)

    lock_ctx = (
        nullcontext()
        if already_locked
        else file_lock(publish_lock_path(target), confined_root=confined_root, chmod_parent=chmod_parent)
    )
    with lock_ctx:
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
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    atomic_write_text(path, serialized, mode=mode, confined_root=confined_root)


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


def norm_abs_path_str(val: Path | str) -> str:
    return os.path.normpath(os.path.abspath(str(val)))


def normalize_launch_context_subset(doc: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize the 20-key business subset of `u_local_launch.json` (missing != empty/false)."""
    if not isinstance(doc, dict):
        raise ValueError("launch_context_not_object")
    for key in LAUNCH_CFG_DIGEST_KEYS:
        if key not in doc:
            raise ValueError(f"missing_required_launch_key:{key}")

    if doc["schema"] != U_LOCAL_LAUNCH_SCHEMA:
        raise ValueError("invalid_launch_context_schema")

    run_id = validate_single_segment(doc["run_id"], "run_id")
    attempt_id = validate_single_segment(doc["attempt_id"], "attempt_id")
    lane = validate_lane(doc["lane"])

    line = doc["line"]
    if not isinstance(line, str) or line not in ("kaggle", "darvin", "research"):
        raise ValueError("invalid_launch_line")
    task = doc["task"]
    if not isinstance(task, str) or task not in ("kaggle", "darvin", "rsi_research"):
        raise ValueError("invalid_launch_task")
    for skey in ("target_id", "target_slug", "tech_memory_mode"):
        sv = doc[skey]
        if not isinstance(sv, str) or not sv.strip():
            raise ValueError(f"invalid_launch_str:{skey}")

    for bkey in (
        "explicit_prior_mode",
        "auto_u_local",
        "save_assets",
        "update_tree_if_uncontested",
        "tree_writeback_reserved",
    ):
        if not isinstance(doc[bkey], bool):
            raise ValueError(f"invalid_launch_bool:{bkey}")

    raw_pdirs = doc["prior_u_local_dirs"]
    if not isinstance(raw_pdirs, list):
        raise ValueError("invalid_launch_prior_u_local_dirs")
    norm_pdirs: list[str] = []
    for item in raw_pdirs:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("invalid_launch_prior_u_local_dir_entry")
        norm_pdirs.append(norm_abs_path_str(item))

    raw_psources = doc["prior_sources"]
    norm_psources: list[dict[str, Any]] | None
    if raw_psources is None:
        norm_psources = None
    elif isinstance(raw_psources, list):
        norm_psources = []
        for entry in raw_psources:
            if not isinstance(entry, dict):
                raise ValueError("invalid_launch_prior_source_entry")
            sid = entry.get("source_id")
            parts = entry.get("parts")
            udir = entry.get("u_local_dir")
            if not isinstance(sid, str) or not sid.strip():
                raise ValueError("invalid_launch_prior_source_id")
            if not isinstance(parts, list) or not all(isinstance(p, str) and p.strip() for p in parts):
                raise ValueError("invalid_launch_prior_source_parts")
            if udir is not None and (not isinstance(udir, str) or not udir.strip()):
                raise ValueError("invalid_launch_prior_source_dir")
            norm_psources.append(
                {
                    "source_id": sid,
                    "parts": list(parts),
                    "u_local_dir": norm_abs_path_str(udir) if isinstance(udir, str) else None,
                }
            )
    else:
        raise ValueError("invalid_launch_prior_sources")

    def _opt_path(k: str) -> str | None:
        v = doc[k]
        if v is None:
            return None
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"invalid_launch_opt_path:{k}")
        return norm_abs_path_str(v)

    def _opt_sha(k: str) -> str | None:
        v = doc[k]
        if v is None:
            return None
        if not isinstance(v, str) or not _HEX64_RE.fullmatch(v):
            raise ValueError(f"invalid_launch_opt_sha:{k}")
        return v

    return {
        "schema": U_LOCAL_LAUNCH_SCHEMA,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "lane": lane,
        "line": line,
        "task": task,
        "target_id": doc["target_id"],
        "target_slug": doc["target_slug"],
        "tech_memory_mode": doc["tech_memory_mode"],
        "explicit_prior_mode": doc["explicit_prior_mode"],
        "prior_u_local_dirs": norm_pdirs,
        "prior_sources": norm_psources,
        "frozen_tree_path": _opt_path("frozen_tree_path"),
        "frozen_tree_sha256": _opt_sha("frozen_tree_sha256"),
        "frozen_memory_manifest_path": _opt_path("frozen_memory_manifest_path"),
        "frozen_memory_manifest_sha256": _opt_sha("frozen_memory_manifest_sha256"),
        "auto_u_local": doc["auto_u_local"],
        "save_assets": doc["save_assets"],
        "update_tree_if_uncontested": doc["update_tree_if_uncontested"],
        "tree_writeback_reserved": doc["tree_writeback_reserved"],
    }


def compute_launch_cfg_digest(doc: dict[str, Any]) -> str:
    """Compute canonical SHA256 digest over the 20-key business subset of `u_local_launch.json`."""
    subset = normalize_launch_context_subset(doc)
    return sha256_bytes(canonical_json_bytes(subset))


def validate_launch_context(
    doc: dict[str, Any],
    *,
    expected_run_id: str | None = None,
    expected_lane: str | None = None,
    expected_task: str | None = None,
    expected_run_dir: Path | None = None,
    require_authorized_status: bool = True,
    verify_frozen_files: bool = True,
) -> tuple[bool, str | None, str | None]:
    """Validate `u_local_launch.json`, recompute `launch_cfg_digest`, and check launch authorization status."""
    try:
        subset = normalize_launch_context_subset(doc)
    except ValueError as exc:
        return False, str(exc), None

    digest = sha256_bytes(canonical_json_bytes(subset))
    recorded_digest = doc.get("launch_cfg_digest")
    if not isinstance(recorded_digest, str) or recorded_digest != digest:
        return False, "launch_cfg_digest_mismatch", digest

    launch_status = doc.get("launch_status")
    if not isinstance(launch_status, str) or launch_status not in VALID_LAUNCH_STATUSES:
        return False, "invalid_launch_status", digest
    if require_authorized_status and launch_status not in AUTHORIZED_LAUNCH_STATUSES:
        return False, f"unauthorized_launch_status:{launch_status}", digest

    if expected_run_id is not None and subset["run_id"] != expected_run_id:
        return False, "launch_run_id_mismatch", digest
    if expected_lane is not None and subset["lane"] != expected_lane:
        return False, "launch_lane_mismatch", digest
    if expected_task is not None and subset["task"] != expected_task:
        return False, "launch_task_mismatch", digest

    if expected_run_dir is not None:
        raw_rd = doc.get("run_dir")
        if not isinstance(raw_rd, str) or not raw_rd.strip():
            return False, "launch_missing_run_dir", digest
        if norm_abs_path_str(raw_rd) != norm_abs_path_str(expected_run_dir):
            return False, "launch_run_dir_mismatch", digest

    if verify_frozen_files:
        for path_key, sha_key, err_prefix in (
            ("frozen_tree_path", "frozen_tree_sha256", "frozen_tree"),
            ("frozen_memory_manifest_path", "frozen_memory_manifest_sha256", "frozen_memory_manifest"),
        ):
            fp = subset[path_key]
            fsha = subset[sha_key]
            if fp is not None:
                p = Path(fp)
                if p.is_symlink() or not p.is_file():
                    return False, f"{err_prefix}_missing_or_symlink", digest
                if fsha is None or sha256_file(p) != fsha:
                    return False, f"{err_prefix}_sha256_mismatch", digest
            elif fsha is not None:
                return False, f"{err_prefix}_sha_without_path", digest

    return True, None, digest


def parse_exit_fact_protocol(doc: dict[str, Any]) -> str:
    """Return normalized `generation_protocol` (`shared_v2` | `legacy` | `unknown`); missing/invalid -> `unknown`."""
    if not isinstance(doc, dict):
        return "unknown"
    raw = doc.get("generation_protocol")
    if isinstance(raw, str) and raw in VALID_GENERATION_PROTOCOLS:
        return raw
    return "unknown"


def validate_exit_fact(
    doc: dict[str, Any],
    *,
    expected_run_id: str | None = None,
    expected_attempt_id: str | None = None,
    expected_launch_cfg_digest: str | None = None,
    expected_run_dir: Path | None = None,
    expected_writer_exited_at: float | None = None,
    allowed_protocols: frozenset[str] | None = frozenset({"shared_v2"}),
) -> tuple[bool, str | None]:
    """Validate `u_local_exit.json` written by the post-run hook before generation/publish."""
    import math

    if not isinstance(doc, dict):
        return False, "exit_fact_not_object"
    if doc.get("schema") != U_LOCAL_EXIT_SCHEMA:
        return False, "invalid_exit_fact_schema"
    try:
        rid = validate_single_segment(doc.get("run_id"), "run_id")
        aid = validate_single_segment(doc.get("attempt_id"), "attempt_id")
    except ValueError:
        return False, "invalid_exit_fact_identity"
    if expected_run_id is not None and rid != expected_run_id:
        return False, "exit_fact_run_id_mismatch"
    if expected_attempt_id is not None and aid != expected_attempt_id:
        return False, "exit_fact_attempt_id_mismatch"
    if expected_launch_cfg_digest is not None:
        if doc.get("launch_cfg_digest") != expected_launch_cfg_digest:
            return False, "exit_fact_launch_cfg_digest_mismatch"
    if expected_run_dir is not None:
        raw_rd = doc.get("run_dir")
        if not isinstance(raw_rd, str) or norm_abs_path_str(raw_rd) != norm_abs_path_str(expected_run_dir):
            return False, "exit_fact_run_dir_mismatch"

    raw_proto = doc.get("generation_protocol")
    if raw_proto is not None and (not isinstance(raw_proto, str) or raw_proto not in VALID_GENERATION_PROTOCOLS):
        return False, "exit_fact_invalid_generation_protocol"
    proto = parse_exit_fact_protocol(doc)
    if allowed_protocols is not None and proto not in allowed_protocols:
        return False, f"exit_fact_generation_protocol_rejected:{proto}"

    svc_result = str(doc.get("service_result") or "")
    exit_code = str(doc.get("exit_code") or "")
    exit_status = str(doc.get("exit_status") or "")
    exit_ok_strict = svc_result == "success" and exit_status in ("", "0") and exit_code in ("", "exited")
    if doc.get("status") != "completed" or doc.get("exit_ok") is not True or not exit_ok_strict:
        return False, f"exit_fact_not_completed:{doc.get('status') or 'unknown'}"
    if doc.get("verified_sealed") is not True:
        return False, "exit_fact_not_verified_sealed"

    wexit = doc.get("writer_exited_at")
    if not isinstance(wexit, (int, float)) or isinstance(wexit, bool) or not math.isfinite(float(wexit)) or float(wexit) <= 0:
        return False, "exit_fact_invalid_writer_exited_at"
    if expected_writer_exited_at is not None and abs(float(wexit) - float(expected_writer_exited_at)) > 1e-3:
        return False, "exit_fact_writer_exited_at_mismatch"
    return True, None
