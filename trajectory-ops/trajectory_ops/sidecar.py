"""Module 1: External subagent archive sidecar (P0-1 / P0-2 / G1, hardened post-Codex review).

Strictly read-only on source scratches and active live runs.
- Strict exit_proof: ONLY (1) bound terminal closeout receipt + writer_exited_at + box_stopped=True, OR
  (2) downstream resumed_from superseding + locatable container_id/container_name live-verified absent.
- Zero Docker list caching: live per-run container verification before pull.
- Strict single-segment path validation, scratch root & lake root confinement, symlink rejection,
  reserved ARCHIVED.json source ban, NUL-delimited whitelist rsync (--no-recursive --from0 --files-from),
  exact file-set verification.
- Persistent fcntl.flock locks for per-job single-rename atomic publish (zero .orphan double-rename;
  conflicts preserve existing and write conflict audit) and global RESCUE_MANIFEST.json serialization.
- Tier B truncated tail ONLY when the final bad JSONL line lacks a trailing newline (\\n/\\r).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import argparse
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import secrets
import shlex
import shutil
import stat
import subprocess
import tempfile
import time
from typing import Any

from .common import (
    DEFAULT_ALLOWED_SCRATCH_ROOTS,
    DEFAULT_LIVE_LAKE_ROOT,
    DEFAULT_RESEARCH_LAKE_ROOT,
    DEFAULT_STATE_ROOT,
    WORKER_SITES,
    WorkerSite,
    assert_confined_to,
    atomic_write_json,
    chmod_tree_private,
    detect_local_host_key,
    ensure_private_dir,
    file_lock,
    infer_lane,
    read_json_object,
    sha256_file,
    validate_lane,
    validate_no_symlink_ancestors,
    validate_single_segment,
)

CORE_SUBAGENT_FILES: tuple[str, ...] = (
    "session.jsonl",
    "events.jsonl",
    "stderr.log",
    "meta.json",
)
ALLOWED_SUBAGENT_FILES: frozenset[str] = frozenset(
    {
        "session.jsonl",
        "events.jsonl",
        "stderr.log",
        "meta.json",
        "summary.json",
        "system-prompt.md",
        "INBOX.md",
        "steering.jsonl",
    }
)
EXCLUDED_SUBAGENT_SECRET_FILES: frozenset[str] = frozenset(
    {
        "models.json",
        "alt-worker-state.json",
        "alt_worker_state.json",
    }
)
IGNORED_SUBAGENT_CONFIG_DIRS: frozenset[str] = frozenset({"agent-dir"})
JSONL_SUBAGENT_FILES: tuple[str, ...] = ("session.jsonl", "events.jsonl")
RESERVED_ARCHIVE_FILENAME = "ARCHIVED.json"
TERMINAL_SUBAGENT_STATUSES: frozenset[str] = frozenset(
    {"completed", "failed", "stopped", "cancelled", "canceled", "timed_out", "timeout", "error"}
)
ARCHIVE_SCHEMA_VERSION = "subagent-archive-receipt-v1"
RESCUE_MANIFEST_SCHEMA_VERSION = "subagent-rescue-manifest-v1"


class SidecarError(RuntimeError):
    """Base error for sidecar archival operations."""


class TransportError(SidecarError):
    """Retryable transport / SSH / rsync failure (source untouched, nothing published)."""


class TransportVerificationError(SidecarError):
    """Received bytes, file set, path confinement, or SHA256 failed verification."""


class ArchiveConflictError(SidecarError):
    """Published destination already exists with conflicting content (existing preserved)."""


@dataclass(frozen=True)
class SourceFileSpec:
    name: str
    size: int
    sha256: str


@dataclass(frozen=True)
class SourceJobSpec:
    job_id: str
    files: dict[str, SourceFileSpec]


@dataclass(frozen=True)
class ScratchScanResult:
    exists: bool
    has_subagents_dir: bool
    jobs: dict[str, SourceJobSpec]
    error: str | None = None
    extra_top_level_entries: tuple[str, ...] = ()
    extra_subagents_entries: tuple[str, ...] = ()
    non_regular_job_entries: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass
class RunDiscoveryRecord:
    run_id: str
    state_dir: Path
    run_path: Path | None
    host: str | None
    lane: str
    scratch: str | None
    phase: str | None
    box_stopped: bool | None
    writer_exited_at: float | None
    container_name: str | None
    container_id: str | None
    status: str  # "verified_exited" | "skipped_active" | "pending_verification"
    exit_proof: str | None  # "sealed_closeout" | "superseded_and_stopped" | None
    exit_proof_details: dict[str, Any] = field(default_factory=dict)
    skip_reason: str | None = None


class WorkerTransport(ABC):
    """Read-only worker transport interface (abstracted for offline G1 fault injection)."""

    @abstractmethod
    def list_running_containers(self, host: str) -> set[str] | None:
        """Live (uncached) running container names and IDs on host, or None if check failed."""

    @abstractmethod
    def container_is_running(self, host: str, container_ref: str) -> bool | None:
        """Live (uncached) check whether a specific container name or ID is running; None on error."""

    def list_container_mount_sources(self, host: str) -> dict[str, set[str]] | None:
        """Live (uncached) map of running container ID/name -> mounted host source paths, or None on error."""
        return {}

    @abstractmethod
    def inspect_scratch_jobs(self, host: str, scratch_path: str) -> ScratchScanResult:
        """Read-only confined scan of `<scratch>/subagents/<job_id>/*` returning sizes and SHA256s."""

    @abstractmethod
    def pull_job_to_staging(
        self,
        host: str,
        scratch_path: str,
        job_id: str,
        staging_dir: Path,
        file_names: list[str],
    ) -> None:
        """Copy ONLY the exact validated regular files in `file_names` read-only into staging_dir."""


def _validate_scratch_path_lexical(scratch_path: str, allowed_roots: tuple[Path, ...]) -> Path:
    if not isinstance(scratch_path, str) or not scratch_path:
        raise TransportVerificationError("Empty scratch path")
    p = Path(scratch_path)
    if not p.is_absolute() or ".." in p.parts:
        raise TransportVerificationError(f"Scratch path must be absolute without '..': {scratch_path!r}")
    norm = Path(os.path.normpath(scratch_path))
    for root in allowed_roots:
        r_norm = Path(os.path.normpath(str(root)))
        if norm.is_relative_to(r_norm) and norm != r_norm:
            return norm
    raise TransportVerificationError(
        f"Scratch path escapes allowed roots {[str(r) for r in allowed_roots]}: {scratch_path!r}"
    )


def _check_local_no_symlink_escape(target: Path, allowed_roots: tuple[Path, ...]) -> Path:
    """Verify `target` and EVERY ancestor component from `/` down to `target` have zero symlinks (MF #3)."""
    norm = _validate_scratch_path_lexical(str(target), allowed_roots)
    matched_root: Path | None = None
    for root in allowed_roots:
        r_norm = Path(os.path.normpath(str(root)))
        if norm.is_relative_to(r_norm) and norm != r_norm:
            matched_root = r_norm
            break
    assert matched_root is not None
    try:
        validate_no_symlink_ancestors(norm)
    except ValueError as exc:
        raise TransportVerificationError(f"Symlink component in scratch path: {exc}") from exc
    root_real = matched_root.resolve()
    resolved = norm.resolve()
    if not resolved.is_relative_to(root_real):
        raise TransportVerificationError(f"Resolved scratch path escapes allowed root: {resolved}")
    return resolved


_REMOTE_SCAN_SCRIPT = r"""
import hashlib, json, os, stat, sys

scratch = sys.argv[1]
allowed_roots = json.loads(sys.argv[2])
allowed_subagent_files = set(json.loads(sys.argv[3]))
excluded_secret_files = set(json.loads(sys.argv[4]))
reserved_archive_filename = sys.argv[5]
ignored_config_dirs = set(json.loads(sys.argv[6]))

def is_under(path, root):
    rp = os.path.normpath(path)
    rr = os.path.normpath(root)
    return rp.startswith(rr.rstrip("/") + "/")

matched_root = None
for r in allowed_roots:
    if is_under(scratch, r):
        matched_root = os.path.normpath(r)
        break
if matched_root is None:
    print(json.dumps({"exists": False, "has_subagents_dir": False, "jobs": {}, "error": "scratch_outside_allowed_roots"}))
    sys.exit(0)

# Reject symlinks at EVERY ancestor component from `/` down to scratch (MF #3)
norm_scratch = os.path.normpath(scratch)
walk = "/"
for part in [p for p in norm_scratch.split(os.sep) if p]:
    walk = os.path.join(walk, part)
    if os.path.islink(walk):
        print(json.dumps({"exists": False, "has_subagents_dir": False, "jobs": {}, "error": "scratch_symlink_rejected"}))
        sys.exit(0)

if not os.path.exists(norm_scratch):
    print(json.dumps({"exists": False, "has_subagents_dir": False, "jobs": {}}))
    sys.exit(0)

root_real = os.path.realpath(matched_root)
scratch_real = os.path.realpath(norm_scratch)
if not is_under(scratch_real, root_real) or not os.path.isdir(scratch_real):
    print(json.dumps({"exists": False, "has_subagents_dir": False, "jobs": {}, "error": "scratch_realpath_escape"}))
    sys.exit(0)

top_entries = sorted(os.listdir(scratch_real))
extra_top = [e for e in top_entries if e != "subagents"]

sub_dir = os.path.join(scratch_real, "subagents")
if os.path.islink(sub_dir):
    print(json.dumps({"exists": True, "has_subagents_dir": False, "jobs": {}, "extra_top_level_entries": extra_top, "error": "subagents_symlink_rejected"}))
    sys.exit(0)
if not os.path.isdir(sub_dir):
    print(json.dumps({"exists": True, "has_subagents_dir": False, "jobs": {}, "extra_top_level_entries": extra_top}))
    sys.exit(0)
if not is_under(os.path.realpath(sub_dir), scratch_real):
    print(json.dumps({"exists": True, "has_subagents_dir": False, "jobs": {}, "extra_top_level_entries": extra_top, "error": "subagents_realpath_escape"}))
    sys.exit(0)

jobs = {}
extra_sub = []
non_reg_by_job = {}
for entry in sorted(os.listdir(sub_dir)):
    jdir = os.path.join(sub_dir, entry)
    if os.path.islink(jdir) or not os.path.isdir(jdir):
        extra_sub.append(entry)
        continue
    if not is_under(os.path.realpath(jdir), scratch_real):
        extra_sub.append(entry)
        continue
    files = {}
    non_reg = []
    for fname in sorted(os.listdir(jdir)):
        fpath = os.path.join(jdir, fname)
        try:
            st = os.lstat(fpath)
        except OSError:
            non_reg.append(fname)
            continue
        if fname in ignored_config_dirs and stat.S_ISDIR(st.st_mode):
            # Real ephemeral v0.1.2 subagent config dir (e.g. agent-dir/models.json); NEVER a symlink!
            continue
        if fname in excluded_secret_files and stat.S_ISREG(st.st_mode):
            continue
        if not stat.S_ISREG(st.st_mode):
            non_reg.append(fname)
            continue
        if fname != reserved_archive_filename and fname not in allowed_subagent_files:
            non_reg.append(fname)
            continue
        h = hashlib.sha256()
        with open(fpath, "rb") as fh:
            while True:
                buf = fh.read(1048576)
                if not buf:
                    break
                h.update(buf)
        files[fname] = {"name": fname, "size": st.st_size, "sha256": h.hexdigest()}
    if non_reg:
        non_reg_by_job[entry] = non_reg
    jobs[entry] = files
print(json.dumps({
    "exists": True,
    "has_subagents_dir": True,
    "jobs": jobs,
    "extra_top_level_entries": extra_top,
    "extra_subagents_entries": extra_sub,
    "non_regular_job_entries": non_reg_by_job,
}))
""".strip()


class LocalAndSshTransport(WorkerTransport):
    """Production read-only transport: uncached live Docker checks + low-priority NUL-whitelist rsync/copy."""

    def __init__(
        self,
        *,
        local_host: str | None = None,
        sites: dict[str, WorkerSite] | None = None,
        allowed_scratch_roots: tuple[Path, ...] = DEFAULT_ALLOWED_SCRATCH_ROOTS,
        bwlimit_kbps: int = 50000,
        ssh_timeout_sec: int = 15,
        scan_timeout_sec: int = 300,
        rsync_timeout_sec: int = 600,
    ) -> None:
        self.sites = sites if sites is not None else dict(WORKER_SITES)
        self.local_host = local_host if local_host is not None else detect_local_host_key(self.sites)
        self.allowed_scratch_roots = tuple(Path(r) for r in allowed_scratch_roots)
        self.bwlimit_kbps = int(bwlimit_kbps)
        self.ssh_timeout_sec = int(ssh_timeout_sec)
        self.scan_timeout_sec = int(scan_timeout_sec)
        self.rsync_timeout_sec = int(rsync_timeout_sec)

    def _is_local(self, host: str) -> bool:
        return bool(self.local_host is not None and host == self.local_host)

    def _site(self, host: str) -> WorkerSite:
        if host not in self.sites:
            raise TransportError(f"Unknown worker host: {host}")
        return self.sites[host]

    def _low_prio_prefix(self) -> list[str]:
        prefix: list[str] = []
        if shutil.which("ionice"):
            prefix.extend(["ionice", "-c3"])
        if shutil.which("nice"):
            prefix.extend(["nice", "-n", "15"])
        return prefix

    def _run_host_cmd(self, host: str, cmd: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
        if self._is_local(host):
            full_cmd = [*self._low_prio_prefix(), *cmd]
        else:
            site = self._site(host)
            remote_cmd = f"ionice -c3 nice -n 15 {shlex.join(cmd)}"
            full_cmd = [*site.ssh_base_cmd(connect_timeout=self.ssh_timeout_sec), remote_cmd]
        try:
            return subprocess.run(
                full_cmd,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise TransportError(f"Command timed out on {host}: {exc}") from exc
        except OSError as exc:
            raise TransportError(f"OS error running command on {host}: {exc}") from exc

    def list_running_containers(self, host: str) -> set[str] | None:
        """Uncached live docker ps query (never reuses stale container list)."""
        try:
            proc = self._run_host_cmd(
                host,
                ["docker", "ps", "--no-trunc", "--format", "{{.ID}} {{.Names}}"],
                timeout=30,
            )
        except TransportError:
            return None
        if proc.returncode != 0:
            return None
        found: set[str] = set()
        for line in proc.stdout.splitlines():
            for tok in line.strip().split():
                if tok:
                    found.add(tok)
                    if len(tok) >= 12:
                        found.add(tok[:12])
        return found

    def container_is_running(self, host: str, container_ref: str) -> bool | None:
        """Live uncached check whether container_name or container_id is running on host."""
        if not container_ref:
            return None
        running = self.list_running_containers(host)
        if running is None:
            return None
        if container_ref in running or (len(container_ref) >= 12 and container_ref[:12] in running):
            return True
        # Also run exact docker filter check for container name when not a 64-hex container_id
        if len(container_ref) != 64:
            try:
                proc = self._run_host_cmd(
                    host,
                    ["docker", "ps", "-q", "--filter", f"name=^/{container_ref}$"],
                    timeout=30,
                )
            except TransportError:
                return None
            if proc.returncode != 0:
                return None
            return bool(proc.stdout.strip())
        return False

    def list_container_mount_sources(self, host: str) -> dict[str, set[str]] | None:
        """Live uncached `docker inspect` of all running containers returning {container_ref: {mount_source_paths}}."""
        try:
            proc_ids = self._run_host_cmd(host, ["docker", "ps", "-q", "--no-trunc"], timeout=30)
        except TransportError:
            return None
        if proc_ids.returncode != 0:
            return None
        cids = [ln.strip() for ln in proc_ids.stdout.splitlines() if ln.strip()]
        if not cids:
            return {}
        try:
            proc_insp = self._run_host_cmd(
                host,
                ["docker", "inspect", "--format", "{{json .}}", *cids],
                timeout=30,
            )
        except TransportError:
            return None
        if proc_insp.returncode != 0:
            return None
        mounts_map: dict[str, set[str]] = {}
        for line in proc_insp.stdout.splitlines():
            ls = line.strip()
            if not ls:
                continue
            try:
                doc = json.loads(ls)
            except ValueError:
                return None
            if not isinstance(doc, dict):
                return None
            cid = str(doc.get("Id") or "")
            cname = str(doc.get("Name") or "").lstrip("/")
            srcs: set[str] = set()
            for m in doc.get("Mounts") or []:
                if isinstance(m, dict):
                    src = m.get("Source")
                    if isinstance(src, str) and src.strip():
                        srcs.add(os.path.normpath(src.strip()))
            if cid:
                mounts_map[cid] = srcs
            if cname:
                mounts_map[cname] = srcs
        return mounts_map

    def inspect_scratch_jobs(self, host: str, scratch_path: str) -> ScratchScanResult:
        try:
            _validate_scratch_path_lexical(scratch_path, self.allowed_scratch_roots)
        except TransportVerificationError as exc:
            return ScratchScanResult(exists=False, has_subagents_dir=False, jobs={}, error=str(exc))

        if self._is_local(host):
            try:
                validate_no_symlink_ancestors(Path(os.path.normpath(scratch_path)))
            except ValueError as exc:
                return ScratchScanResult(exists=False, has_subagents_dir=False, jobs={}, error=f"scratch_symlink_rejected:{exc}")
            if not Path(scratch_path).exists():
                return ScratchScanResult(exists=False, has_subagents_dir=False, jobs={})
            try:
                scratch_real = _check_local_no_symlink_escape(Path(scratch_path), self.allowed_scratch_roots)
            except TransportVerificationError as exc:
                return ScratchScanResult(exists=False, has_subagents_dir=False, jobs={}, error=str(exc))
            if not scratch_real.is_dir():
                return ScratchScanResult(exists=False, has_subagents_dir=False, jobs={})
            try:
                extra_top = tuple(sorted(p.name for p in scratch_real.iterdir() if p.name != "subagents"))
            except OSError as exc:
                raise TransportError(f"Local scratch top-level scan OSError on {host}: {exc}") from exc
            sub_dir = scratch_real / "subagents"
            if sub_dir.is_symlink():
                return ScratchScanResult(
                    exists=True,
                    has_subagents_dir=False,
                    jobs={},
                    error="subagents_symlink_rejected",
                    extra_top_level_entries=extra_top,
                )
            if not sub_dir.is_dir():
                return ScratchScanResult(
                    exists=True,
                    has_subagents_dir=False,
                    jobs={},
                    extra_top_level_entries=extra_top,
                )
            if not sub_dir.resolve().is_relative_to(scratch_real):
                return ScratchScanResult(
                    exists=True,
                    has_subagents_dir=False,
                    jobs={},
                    error="subagents_realpath_escape",
                    extra_top_level_entries=extra_top,
                )
            jobs: dict[str, SourceJobSpec] = {}
            extra_sub: list[str] = []
            non_reg_by_job: dict[str, tuple[str, ...]] = {}
            try:
                for entry in sorted(sub_dir.iterdir(), key=lambda p: p.name):
                    if entry.is_symlink() or not entry.is_dir():
                        extra_sub.append(entry.name)
                        continue
                    if not entry.resolve().is_relative_to(scratch_real):
                        extra_sub.append(entry.name)
                        continue
                    files: dict[str, SourceFileSpec] = {}
                    non_reg: list[str] = []
                    for fp in sorted(entry.iterdir(), key=lambda p: p.name):
                        st = fp.lstat()
                        if fp.name in IGNORED_SUBAGENT_CONFIG_DIRS and stat.S_ISDIR(st.st_mode):
                            # Real ephemeral v0.1.2 subagent config dir (e.g. agent-dir/models.json); NEVER a symlink!
                            continue
                        if fp.name in EXCLUDED_SUBAGENT_SECRET_FILES and stat.S_ISREG(st.st_mode):
                            continue
                        if not stat.S_ISREG(st.st_mode):
                            non_reg.append(fp.name)
                            continue
                        if fp.name != RESERVED_ARCHIVE_FILENAME and fp.name not in ALLOWED_SUBAGENT_FILES:
                            non_reg.append(fp.name)
                            continue
                        files[fp.name] = SourceFileSpec(
                            name=fp.name,
                            size=st.st_size,
                            sha256=sha256_file(fp),
                        )
                    if non_reg:
                        non_reg_by_job[entry.name] = tuple(non_reg)
                    jobs[entry.name] = SourceJobSpec(job_id=entry.name, files=files)
            except OSError as exc:
                raise TransportError(f"Local scratch scan OSError on {host}: {exc}") from exc
            return ScratchScanResult(
                exists=True,
                has_subagents_dir=True,
                jobs=jobs,
                extra_top_level_entries=extra_top,
                extra_subagents_entries=tuple(extra_sub),
                non_regular_job_entries=non_reg_by_job,
            )

        proc = self._run_host_cmd(
            host,
            [
                "python3",
                "-c",
                _REMOTE_SCAN_SCRIPT,
                scratch_path,
                json.dumps([str(r) for r in self.allowed_scratch_roots]),
                json.dumps(sorted(ALLOWED_SUBAGENT_FILES)),
                json.dumps(sorted(EXCLUDED_SUBAGENT_SECRET_FILES)),
                RESERVED_ARCHIVE_FILENAME,
                json.dumps(sorted(IGNORED_SUBAGENT_CONFIG_DIRS)),
            ],
            timeout=self.scan_timeout_sec,
        )
        if proc.returncode != 0:
            return ScratchScanResult(
                exists=False,
                has_subagents_dir=False,
                jobs={},
                error=f"remote_scan_failed(rc={proc.returncode}): {proc.stderr.strip()[:240]}",
            )
        try:
            payload = json.loads(proc.stdout)
        except ValueError as exc:
            return ScratchScanResult(
                exists=False,
                has_subagents_dir=False,
                jobs={},
                error=f"remote_scan_invalid_json: {exc}",
            )
        if payload.get("error"):
            return ScratchScanResult(
                exists=bool(payload.get("exists")),
                has_subagents_dir=bool(payload.get("has_subagents_dir")),
                jobs={},
                error=str(payload["error"]),
                extra_top_level_entries=tuple(str(x) for x in (payload.get("extra_top_level_entries") or [])),
            )
        jobs_out: dict[str, SourceJobSpec] = {}
        for jid, fdict in (payload.get("jobs") or {}).items():
            fspecs = {
                fname: SourceFileSpec(name=finfo["name"], size=int(finfo["size"]), sha256=str(finfo["sha256"]))
                for fname, finfo in fdict.items()
            }
            jobs_out[jid] = SourceJobSpec(job_id=jid, files=fspecs)
        non_reg_out = {
            str(k): tuple(str(x) for x in v)
            for k, v in (payload.get("non_regular_job_entries") or {}).items()
            if isinstance(v, list)
        }
        return ScratchScanResult(
            exists=bool(payload.get("exists")),
            has_subagents_dir=bool(payload.get("has_subagents_dir")),
            jobs=jobs_out,
            extra_top_level_entries=tuple(str(x) for x in (payload.get("extra_top_level_entries") or [])),
            extra_subagents_entries=tuple(str(x) for x in (payload.get("extra_subagents_entries") or [])),
            non_regular_job_entries=non_reg_out,
        )

    def pull_job_to_staging(
        self,
        host: str,
        scratch_path: str,
        job_id: str,
        staging_dir: Path,
        file_names: list[str],
    ) -> None:
        validate_single_segment(job_id, "job_id")
        validated_files = [validate_single_segment(fn, "file_name") for fn in file_names]
        if RESERVED_ARCHIVE_FILENAME in validated_files:
            raise TransportVerificationError(f"Source contains reserved filename: {RESERVED_ARCHIVE_FILENAME}")
        for fn in validated_files:
            if fn in EXCLUDED_SUBAGENT_SECRET_FILES or fn not in ALLOWED_SUBAGENT_FILES:
                raise TransportVerificationError(f"Refusing non-whitelisted or secret subagent file: {fn}")
        _validate_scratch_path_lexical(scratch_path, self.allowed_scratch_roots)
        ensure_private_dir(staging_dir)

        if self._is_local(host):
            scratch_real = _check_local_no_symlink_escape(Path(scratch_path), self.allowed_scratch_roots)
            sub_dir = scratch_real / "subagents"
            if sub_dir.is_symlink() or not sub_dir.is_dir():
                raise TransportVerificationError(f"Invalid subagents dir: {sub_dir}")
            src_job = sub_dir / job_id
            if src_job.is_symlink() or not src_job.is_dir() or not src_job.resolve().is_relative_to(scratch_real):
                raise TransportVerificationError(f"Invalid or symlinked job dir: {src_job}")
            for fname in validated_files:
                src = src_job / fname
                try:
                    st_pre = os.lstat(src)
                except OSError as exc:
                    raise TransportVerificationError(f"Cannot lstat source file {src}: {exc}") from exc
                if stat.S_ISLNK(st_pre.st_mode) or not stat.S_ISREG(st_pre.st_mode):
                    raise TransportVerificationError(f"Non-regular or symlink source file: {src}")
                fd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                try:
                    st = os.fstat(fd)
                    if not stat.S_ISREG(st.st_mode):
                        raise TransportVerificationError(f"Non-regular source file: {src}")
                    dst = staging_dir / fname
                    with os.fdopen(fd, "rb") as rfh:
                        fd = -1
                        with dst.open("wb") as wfh:
                            shutil.copyfileobj(rfh, wfh, length=1024 * 1024)
                            wfh.flush()
                            os.fsync(wfh.fileno())
                    os.chmod(dst, 0o600)
                finally:
                    if fd >= 0:
                        os.close(fd)
            return

        if not validated_files:
            return

        site = self._site(host)
        ssh_cmd = shlex.join(site.ssh_options_cmd(connect_timeout=self.ssh_timeout_sec))
        src_dir = f"{site.user}@{site.ip}:{scratch_path.rstrip('/')}/subagents/{job_id}/"

        # Explicit NUL-delimited whitelist of regular files only (NO recursive directory copy!)
        fd_list, list_path = tempfile.mkstemp(prefix=".rsync-files-", suffix=".nul", dir=str(staging_dir.parent))
        try:
            os.fchmod(fd_list, 0o600)
            with os.fdopen(fd_list, "wb") as fh:
                fh.write(("\0".join(validated_files) + "\0").encode("utf-8"))
                fh.flush()
            rsync_cmd = [
                *self._low_prio_prefix(),
                "rsync",
                "--from0",
                f"--files-from={list_path}",
                "--no-relative",
                "--no-recursive",
                "--no-links",
                "--no-devices",
                "--no-specials",
                "--times",
                "--perms",
                "--chmod=F600,D700",
                f"--bwlimit={self.bwlimit_kbps}",
                "--rsync-path=ionice -c3 nice -n 15 rsync",
                "-e",
                ssh_cmd,
                src_dir,
                f"{str(staging_dir).rstrip('/')}/",
            ]
            try:
                proc = subprocess.run(
                    rsync_cmd,
                    capture_output=True,
                    text=True,
                    stdin=subprocess.DEVNULL,
                    timeout=self.rsync_timeout_sec,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise TransportError(f"rsync timed out for {host}:{job_id}: {exc}") from exc
            except OSError as exc:
                raise TransportError(f"rsync OS error for {host}:{job_id}: {exc}") from exc
            if proc.returncode != 0:
                raise TransportError(
                    f"rsync failed for {host}:{job_id} (rc={proc.returncode}): {proc.stderr.strip()[:240]}"
                )
        finally:
            Path(list_path).unlink(missing_ok=True)


SEALED_READY_MARKER_FILENAME = "SEALED_READY_FOR_RESCUE.json"
SEALED_READY_MARKER_SCHEMA = "sealed-ready-v0.1.2"
_RECOGNIZED_CLOSEOUT_KEYS: frozenset[str] = frozenset(
    {
        "refs",
        "seats",
        "beats_t0",
        "dev_score",
        "winner_id",
        "final_action",
        "seal",
        "closeout",
        "official_grade",
        "run_id",
    }
)


def _find_bound_sealed_ready_marker(
    run_id: str,
    run_path: Path | None,
    state_dir: Path,
    *,
    expected_writer_exited_at: float | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Detect future v0.1.2 `SEALED_READY_FOR_RESCUE.json` marker with strict schema, ready=True, run_id & exit match (MF #5)."""
    candidates: list[tuple[str, Path]] = [
        (f"state/{SEALED_READY_MARKER_FILENAME}", state_dir / SEALED_READY_MARKER_FILENAME),
        (f"host/{SEALED_READY_MARKER_FILENAME}", state_dir / "host" / SEALED_READY_MARKER_FILENAME),
    ]
    if run_path is not None and run_path.is_dir():
        candidates.append((f"root/{SEALED_READY_MARKER_FILENAME}", run_path / SEALED_READY_MARKER_FILENAME))

    for label, fp in candidates:
        if not fp.is_file() or fp.is_symlink():
            continue
        try:
            doc = read_json_object(fp)
        except Exception:
            continue
        if doc.get("schema") != SEALED_READY_MARKER_SCHEMA:
            continue
        if doc.get("ready") is not True:
            continue
        if doc.get("run_id") != run_id:
            continue
        m_exit = doc.get("writer_exited_at")
        if not isinstance(m_exit, (int, float)) or isinstance(m_exit, bool) or not math.isfinite(m_exit) or m_exit <= 0:
            continue
        if expected_writer_exited_at is not None and abs(float(m_exit) - float(expected_writer_exited_at)) > 1e-3:
            continue
        return label, doc
    return None


def _find_bound_closeout_receipts(run_id: str, run_path: Path | None, state_dir: Path) -> list[str]:
    """Return list of valid structured JSON closeout receipts bound to `run_id` (rejects stray/unrelated JSON, MF #5)."""
    receipts: list[str] = []
    candidates: list[tuple[str, str, Path]] = []
    if run_path is not None and run_path.is_dir():
        for name in ("SEAL.json", "FINAL_CLOSEOUT.json", "DELIVERY.json", "RESULT.json"):
            candidates.append((f"root/{name}", name, run_path / name))
    host_dir = state_dir / "host"
    if host_dir.is_dir():
        for name in ("SEAL.json", "FINAL_CLOSEOUT.json", "DELIVERY.json", "RESULT.json"):
            candidates.append((f"host/{name}", name, host_dir / name))

    for label, name, fp in candidates:
        if not fp.is_file() or fp.is_symlink():
            continue
        try:
            doc = read_json_object(fp)
        except Exception:
            continue
        if not doc or not (set(doc.keys()) & _RECOGNIZED_CLOSEOUT_KEYS):
            continue
        doc_run_id = doc.get("run_id")
        if doc_run_id is not None:
            if not isinstance(doc_run_id, str) or doc_run_id != run_id:
                continue
        elif name == "RESULT.json" and not (label.startswith("host/") and ("official_grade" in doc or "seal" in doc)):
            # Stray RESULT.json without run_id binding is rejected!
            continue
        receipts.append(label)
    return receipts


def _read_static_manifest(run_path: Path | None) -> dict[str, Any] | None:
    if run_path is None:
        return None
    mp = run_path / "RUN_MANIFEST.json"
    if not mp.is_file() or mp.is_symlink():
        return None
    try:
        return read_json_object(mp)
    except Exception:
        return None


def _count_existing_l0_jobs(lake_root: Path, lane: str, run_id: str) -> int:
    try:
        validate_lane(lane)
        validate_single_segment(run_id, "run_id")
    except ValueError:
        return 0
    rdir = lake_root / "l0/subagents" / lane / run_id
    if not rdir.is_dir() or rdir.is_symlink():
        return 0
    return sum(1 for p in rdir.iterdir() if p.is_dir() and not p.is_symlink() and (p / RESERVED_ARCHIVE_FILENAME).is_file())


def discover_runs(
    state_root: Path = DEFAULT_STATE_ROOT,
    *,
    transport: WorkerTransport,
    protected_run_ids: set[str] | frozenset[str] = frozenset(),
) -> list[RunDiscoveryRecord]:
    """Discover gen2-host runs with STRICT proof-based exit verification (zero weak-proof bypasses)."""
    state_root = Path(state_root)
    raw_entries: list[dict[str, Any]] = []
    manifests_by_run: dict[str, dict[str, Any]] = {}

    for child in sorted(state_root.iterdir(), key=lambda p: p.name):
        if not child.is_dir() or child.is_symlink() or child.name.startswith("_"):
            continue
        # Must-Fix #9: Filter explicitly protected runs BEFORE reading RUN.json / JUDGE.json / RUN_MANIFEST.json!
        if child.name in protected_run_ids:
            raw_entries.append(
                {
                    "dir_name": child.name,
                    "state_dir": child,
                    "run_id": child.name,
                    "run_doc": None,
                    "judge_doc": None,
                    "run_path": None,
                    "manifest": None,
                    "early_protected": True,
                }
            )
            continue
        rj = child / "RUN.json"
        jj = child / "JUDGE.json"
        run_doc = None
        judge_doc = None
        if rj.is_file() and not rj.is_symlink():
            try:
                run_doc = read_json_object(rj)
            except Exception:
                run_doc = None
        if jj.is_file() and not jj.is_symlink():
            try:
                judge_doc = read_json_object(jj)
            except Exception:
                judge_doc = None
        run_id = str((run_doc or {}).get("run_id") or child.name)
        if run_id in protected_run_ids:
            raw_entries.append(
                {
                    "dir_name": child.name,
                    "state_dir": child,
                    "run_id": run_id,
                    "run_doc": None,
                    "judge_doc": None,
                    "run_path": None,
                    "manifest": None,
                    "early_protected": True,
                }
            )
            continue
        run_path = Path(run_doc["run_path"]) if (run_doc and run_doc.get("run_path")) else None
        manifest = _read_static_manifest(run_path)
        if manifest is not None:
            manifests_by_run[run_id] = manifest
        raw_entries.append(
            {
                "dir_name": child.name,
                "state_dir": child,
                "run_id": run_id,
                "run_doc": run_doc,
                "judge_doc": judge_doc,
                "run_path": run_path,
                "manifest": manifest,
                "early_protected": False,
            }
        )

    # Build superseding graph strictly from downstream RUN_MANIFEST.json `resumed_from`
    superseded_by: dict[str, list[dict[str, Any]]] = {}
    session_to_runs: dict[str, list[tuple[float, str]]] = {}
    for entry in raw_entries:
        rid = entry["run_id"]
        manifest = entry["manifest"] or {}
        run_doc = entry["run_doc"] or {}
        created_at = float(manifest.get("created_at") or manifest.get("started_at") or 0.0)
        resumed = manifest.get("resumed_from")
        if isinstance(resumed, dict):
            prior_id = resumed.get("prior_run_id")
            if isinstance(prior_id, str) and prior_id and prior_id != rid:
                superseded_by.setdefault(prior_id, []).append(
                    {"by_run_id": rid, "evidence": "resumed_from.prior_run_id"}
                )
            rsid = resumed.get("resumed_session_id")
            if isinstance(rsid, str) and rsid:
                session_to_runs.setdefault(rsid, []).append((created_at, rid))
        sid = run_doc.get("session_id")
        if isinstance(sid, str) and sid:
            session_to_runs.setdefault(sid, []).append((created_at, rid))

    for rsid, chain in session_to_runs.items():
        dedup: dict[str, float] = {}
        for ts, rid in chain:
            dedup[rid] = max(dedup.get(rid, 0.0), ts)
        if len(dedup) < 2:
            continue
        ordered = sorted(dedup.items(), key=lambda kv: (kv[1], kv[0]))
        latest_rid, latest_ts = ordered[-1]
        for rid, ts in ordered[:-1]:
            if rid != latest_rid and latest_ts > ts and manifests_by_run.get(latest_rid, {}).get("resumed_from"):
                superseded_by.setdefault(rid, []).append(
                    {
                        "by_run_id": latest_rid,
                        "evidence": "resumed_session_chain",
                        "resumed_session_id": rsid,
                    }
                )

    records: list[RunDiscoveryRecord] = []
    for entry in raw_entries:
        rid = entry["run_id"]
        state_dir: Path = entry["state_dir"]
        run_doc = entry["run_doc"]
        judge_doc = entry["judge_doc"]
        run_path = entry["run_path"]
        lane = infer_lane(rid, judge_doc, run_doc)

        # Reject invalid single-segment run_id fail-closed
        try:
            validate_single_segment(rid, "run_id")
            validate_lane(lane)
        except ValueError as exc:
            records.append(
                RunDiscoveryRecord(
                    run_id=rid,
                    state_dir=state_dir,
                    run_path=None,
                    host=None,
                    lane="live",
                    scratch=None,
                    phase=None,
                    box_stopped=None,
                    writer_exited_at=None,
                    container_name=None,
                    container_id=None,
                    status="pending_verification",
                    exit_proof=None,
                    skip_reason=f"invalid_run_id_or_lane:{exc}",
                )
            )
            continue

        if entry.get("early_protected"):
            records.append(
                RunDiscoveryRecord(
                    run_id=rid,
                    state_dir=state_dir,
                    run_path=None,
                    host=None,
                    lane=infer_lane(rid, None, None),
                    scratch=None,
                    phase=None,
                    box_stopped=None,
                    writer_exited_at=None,
                    container_name=None,
                    container_id=None,
                    status="skipped_active",
                    exit_proof=None,
                    skip_reason="explicitly_protected_active_run",
                )
            )
            continue

        if run_doc is None:
            records.append(
                RunDiscoveryRecord(
                    run_id=rid,
                    state_dir=state_dir,
                    run_path=None,
                    host=None,
                    lane=lane,
                    scratch=None,
                    phase=None,
                    box_stopped=None,
                    writer_exited_at=None,
                    container_name=None,
                    container_id=None,
                    status="pending_verification",
                    exit_proof=None,
                    skip_reason="missing_or_invalid_run_json",
                )
            )
            continue

        host = str(run_doc.get("host") or "") or None
        scratch = str(run_doc.get("scratch") or "") or None
        phase = str(run_doc.get("phase") or "") or None
        box_stopped = run_doc.get("box_stopped") if isinstance(run_doc.get("box_stopped"), bool) else None
        raw_exit = run_doc.get("writer_exited_at")
        writer_exited_at = (
            float(raw_exit)
            if isinstance(raw_exit, (int, float)) and not isinstance(raw_exit, bool) and math.isfinite(raw_exit) and raw_exit > 0
            else None
        )
        container_name = str(run_doc.get("container_name") or "") or None
        container_id = str(run_doc.get("container_id") or "") or None

        base_kwargs = dict(
            run_id=rid,
            state_dir=state_dir,
            run_path=run_path,
            host=host,
            lane=lane,
            scratch=scratch,
            phase=phase,
            box_stopped=box_stopped,
            writer_exited_at=writer_exited_at,
            container_name=container_name,
            container_id=container_id,
        )

        if rid in protected_run_ids:
            records.append(
                RunDiscoveryRecord(
                    **base_kwargs,
                    status="skipped_active",
                    exit_proof=None,
                    skip_reason="explicitly_protected_active_run",
                )
            )
            continue

        if not host or not scratch:
            records.append(
                RunDiscoveryRecord(
                    **base_kwargs,
                    status="pending_verification",
                    exit_proof=None,
                    skip_reason="missing_host_or_scratch",
                )
            )
            continue

        # Live uncached container check on target host
        running_set = transport.list_running_containers(host)
        if running_set is None:
            records.append(
                RunDiscoveryRecord(
                    **base_kwargs,
                    status="pending_verification",
                    exit_proof=None,
                    skip_reason=f"docker_ps_unavailable_on_{host}",
                )
            )
            continue

        is_running = bool(
            (container_name and container_name in running_set)
            or (container_id and (container_id in running_set or container_id[:12] in running_set))
        )
        if is_running:
            records.append(
                RunDiscoveryRecord(
                    **base_kwargs,
                    status="skipped_active",
                    exit_proof=None,
                    exit_proof_details={"running_container": container_name or container_id},
                    skip_reason="container_currently_running",
                )
            )
            continue

        closeout_receipts = _find_bound_closeout_receipts(rid, run_path, state_dir)
        sealed_ready = _find_bound_sealed_ready_marker(
            rid,
            run_path,
            state_dir,
            expected_writer_exited_at=writer_exited_at,
        )

        # STRICT Rule 0 (future v0.1.2): SEALED_READY_FOR_RESCUE.json (schema + ready=True + run_id + exit_ts match)
        # + box_stopped=True + locatable container live-verified absent (MF #5)!
        if sealed_ready is not None and box_stopped is True and writer_exited_at is not None:
            marker_label, marker_doc = sealed_ready
            locatable_ref = container_name or container_id
            container_absent_ok = False
            if locatable_ref:
                ref_running = transport.container_is_running(host, locatable_ref)
                if ref_running is False:
                    container_absent_ok = True
            if container_absent_ok:
                records.append(
                    RunDiscoveryRecord(
                        **base_kwargs,
                        status="verified_exited",
                        exit_proof="sealed_ready_for_rescue",
                        exit_proof_details={
                            "phase": phase,
                            "box_stopped": True,
                            "writer_exited_at": writer_exited_at,
                            "marker": marker_label,
                            "marker_schema": marker_doc.get("schema"),
                            "container_filter_verified_absent": locatable_ref,
                            "closeout_receipts": closeout_receipts,
                        },
                    )
                )
                continue

        # STRICT Rule 1: sealed_closeout
        # Requires box_stopped=True + valid writer_exited_at + phase=="sealed" + bound terminal closeout receipt
        if box_stopped is True and writer_exited_at is not None and phase == "sealed" and bool(closeout_receipts):
            records.append(
                RunDiscoveryRecord(
                    **base_kwargs,
                    status="verified_exited",
                    exit_proof="sealed_closeout",
                    exit_proof_details={
                        "phase": phase,
                        "box_stopped": True,
                        "writer_exited_at": writer_exited_at,
                        "closeout_receipts": closeout_receipts,
                    },
                )
            )
            continue

        # STRICT Rule 2: superseded_and_stopped
        # Requires downstream resumed_from superseding AND a locatable container_name/container_id live-verified absent!
        if rid in superseded_by:
            locatable_ref = container_name or container_id
            if not locatable_ref:
                records.append(
                    RunDiscoveryRecord(
                        **base_kwargs,
                        status="pending_verification",
                        exit_proof=None,
                        exit_proof_details={"superseded_by": superseded_by[rid]},
                        skip_reason="superseded_but_missing_locatable_container_identity",
                    )
                )
                continue
            ref_running = transport.container_is_running(host, locatable_ref)
            if ref_running is None:
                records.append(
                    RunDiscoveryRecord(
                        **base_kwargs,
                        status="pending_verification",
                        exit_proof=None,
                        skip_reason="superseded_but_docker_filter_check_failed",
                    )
                )
                continue
            if ref_running:
                records.append(
                    RunDiscoveryRecord(
                        **base_kwargs,
                        status="skipped_active",
                        exit_proof=None,
                        skip_reason="superseded_but_container_still_running",
                    )
                )
                continue
            records.append(
                RunDiscoveryRecord(
                    **base_kwargs,
                    status="verified_exited",
                    exit_proof="superseded_and_stopped",
                    exit_proof_details={
                        "superseded_by": superseded_by[rid],
                        "container_filter_verified_absent": locatable_ref,
                    },
                )
            )
            continue

        # Fail-closed: NEVER auto-approve box_stopped=True without bound closeout receipt,
        # nor missing writer_exited_at, nor missing locatable container identity!
        records.append(
            RunDiscoveryRecord(
                **base_kwargs,
                status="pending_verification",
                exit_proof=None,
                exit_proof_details={
                    "box_stopped": box_stopped,
                    "phase": phase,
                    "writer_exited_at": writer_exited_at,
                    "closeout_receipts": closeout_receipts,
                    "container_name": container_name,
                    "container_id": container_id,
                },
                skip_reason="insufficient_exit_proof_fail_closed",
            )
        )

    return records


def validate_jsonl_file(path: Path) -> dict[str, Any]:
    """Validate every line of a JSONL file.

    Quick-Fix #4: ONLY a bad final non-empty line LACKING a trailing newline (\\n/\\r)
    is classified as recoverable `truncated_tail_line` (Tier B). A bad final line that
    already ends with \\n/\\r is classified in `corrupt_middle_lines` (Tier incomplete).
    """
    total_lines = 0
    valid_lines = 0
    non_empty_indices: list[tuple[int, int, bytes]] = []

    offset = 0
    with Path(path).open("rb") as fh:
        for line_no, raw in enumerate(fh, start=1):
            total_lines += 1
            if raw.strip():
                non_empty_indices.append((line_no, offset, raw))
            offset += len(raw)

    truncated_tail: dict[str, Any] | None = None
    corrupt_lines: list[dict[str, Any]] = []
    last_idx = len(non_empty_indices) - 1

    for idx, (line_no, line_offset, raw) in enumerate(non_empty_indices):
        try:
            text = raw.decode("utf-8")
            json.loads(text)
            valid_lines += 1
        except (UnicodeDecodeError, ValueError) as exc:
            has_trailing_nl = raw.endswith((b"\n", b"\r"))
            err_info = {
                "line_number": line_no,
                "byte_offset": line_offset,
                "byte_length": len(raw),
                "has_trailing_newline": has_trailing_nl,
                "error": str(exc)[:200],
            }
            if idx == last_idx and line_no == total_lines and not has_trailing_nl:
                truncated_tail = err_info
            else:
                corrupt_lines.append(err_info)

    return {
        "total_lines": total_lines,
        "non_empty_lines": len(non_empty_indices),
        "valid_lines": valid_lines,
        "truncated_tail_line": truncated_tail,
        "corrupt_middle_lines": corrupt_lines,
    }


def _find_parent_session_files(run_path: Path | None) -> list[Path]:
    if run_path is None or not run_path.is_dir():
        return []
    traj_session = run_path / "trajectory/pi-session.jsonl"
    if traj_session.is_file() and not traj_session.is_symlink():
        return [traj_session]
    work_sessions = run_path / "work/.pi/sessions"
    if work_sessions.is_dir() and not work_sessions.is_symlink():
        found = [
            p for p in sorted(work_sessions.rglob("*.jsonl")) if p.is_file() and not p.is_symlink()
        ]
        if found:
            return found
    return []


def index_parent_session_links(run_path: Path | None) -> dict[str, Any]:
    """Scan parent session JSONL read-only for subagent_start toolCall/toolResult and subagent_done."""
    session_files = _find_parent_session_files(run_path)
    if not session_files:
        return {"session_files": [], "starts": {}, "dones": {}}

    start_tool_calls: dict[str, dict[str, Any]] = {}
    starts_by_job: dict[str, dict[str, Any]] = {}
    dones_by_job: dict[str, dict[str, Any]] = {}

    for sf in session_files:
        try:
            with sf.open("rb") as fh:
                for line_no, raw in enumerate(fh, start=1):
                    if not raw.strip():
                        continue
                    try:
                        rec = json.loads(raw.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError):
                        continue
                    if not isinstance(rec, dict):
                        continue
                    rtype = rec.get("type")
                    if rtype == "custom_message" and rec.get("customType") == "subagent_done":
                        details = rec.get("details")
                        if isinstance(details, dict) and isinstance(details.get("job_id"), str):
                            jid = details["job_id"]
                            dones_by_job[jid] = {
                                "session_file": str(sf),
                                "line_number": line_no,
                                "status": details.get("status"),
                                "exit_code": details.get("exit_code"),
                            }
                        continue

                    msg = rec.get("message")
                    if not isinstance(msg, dict):
                        continue
                    role = msg.get("role")
                    if role == "assistant" and isinstance(msg.get("content"), list):
                        for item in msg["content"]:
                            if (
                                isinstance(item, dict)
                                and item.get("type") == "toolCall"
                                and item.get("name") == "subagent_start"
                                and isinstance(item.get("id"), str)
                            ):
                                start_tool_calls[item["id"]] = {
                                    "session_file": str(sf),
                                    "line_number": line_no,
                                    "toolCallId": item["id"],
                                }
                    elif role == "toolResult":
                        tcid = msg.get("toolCallId")
                        tname = msg.get("toolName")
                        details = msg.get("details")
                        if (
                            (tname == "subagent_start" or (isinstance(tcid, str) and tcid in start_tool_calls))
                            and isinstance(details, dict)
                            and isinstance(details.get("job_id"), str)
                        ):
                            jid = details["job_id"]
                            starts_by_job[jid] = {
                                "session_file": str(sf),
                                "result_line_number": line_no,
                                "toolCallId": tcid,
                                "call_found": isinstance(tcid, str) and tcid in start_tool_calls,
                                "call_line_number": (
                                    start_tool_calls[tcid]["line_number"]
                                    if isinstance(tcid, str) and tcid in start_tool_calls
                                    else None
                                ),
                            }
        except OSError:
            continue

    return {
        "session_files": [str(p) for p in session_files],
        "starts": starts_by_job,
        "dones": dones_by_job,
    }


def _verify_exact_directory_fileset(directory: Path, expected_names: set[str]) -> None:
    """Assert `directory` contains ONLY regular non-symlink files matching `expected_names` exactly."""
    actual_names: set[str] = set()
    for entry in directory.iterdir():
        st = entry.lstat()
        if not stat.S_ISREG(st.st_mode):
            raise TransportVerificationError(
                f"Unexpected non-regular entry in {directory.name}: {entry.name}"
            )
        actual_names.add(entry.name)
    if actual_names != expected_names:
        extra = sorted(actual_names - expected_names)
        missing = sorted(expected_names - actual_names)
        raise TransportVerificationError(
            f"Exact file set mismatch in {directory.name}: extra={extra}, missing={missing}"
        )


def _check_existing_archived_job(
    final_job_dir: Path,
    source_job: SourceJobSpec,
) -> dict[str, Any] | None:
    """Return existing valid ARCHIVED.json ONLY if exact file set + sizes + SHA256s match disk AND source."""
    if not final_job_dir.is_dir() or final_job_dir.is_symlink():
        return None
    receipt_path = final_job_dir / RESERVED_ARCHIVE_FILENAME
    if not receipt_path.is_file() or receipt_path.is_symlink():
        return None
    try:
        receipt = read_json_object(receipt_path)
    except Exception:
        return None
    if receipt.get("schema") != ARCHIVE_SCHEMA_VERSION:
        return None
    recorded_files = receipt.get("files")
    if not isinstance(recorded_files, dict):
        return None
    if set(recorded_files.keys()) != set(source_job.files.keys()):
        return None
    expected_on_disk = set(source_job.files.keys()) | {RESERVED_ARCHIVE_FILENAME}
    try:
        _verify_exact_directory_fileset(final_job_dir, expected_on_disk)
    except TransportVerificationError:
        return None
    for fname, src_spec in source_job.files.items():
        rec_f = recorded_files.get(fname)
        if not isinstance(rec_f, dict):
            return None
        if rec_f.get("sha256") != src_spec.sha256 or int(rec_f.get("size", -1)) != src_spec.size:
            return None
        fp = final_job_dir / fname
        if fp.stat().st_size != src_spec.size or sha256_file(fp) != src_spec.sha256:
            return None
    return receipt


def _lake_root_for_lane(
    lane: str,
    *,
    live_lake_root: Path,
    research_lake_root: Path,
) -> Path:
    validate_lane(lane)
    if lane == "research_dev":
        return research_lake_root
    return live_lake_root


def archive_single_job(
    *,
    run_rec: RunDiscoveryRecord,
    source_job: SourceJobSpec,
    transport: WorkerTransport,
    lake_root: Path,
    parent_index: dict[str, Any],
) -> dict[str, Any]:
    """Pull, strictly verify exact file set + SHA256, lock, and atomically publish via single rename."""
    assert run_rec.host is not None and run_rec.scratch is not None
    validate_lane(run_rec.lane)
    validate_single_segment(run_rec.run_id, "run_id")
    job_id = validate_single_segment(source_job.job_id, "job_id")

    for fname in source_job.files:
        validate_single_segment(fname, "source_file_name")
        if fname == RESERVED_ARCHIVE_FILENAME:
            raise TransportVerificationError(
                f"source_contains_reserved_filename:{RESERVED_ARCHIVE_FILENAME} in {job_id}"
            )

    filtered_files = {
        fname: fspec
        for fname, fspec in source_job.files.items()
        if fname in ALLOWED_SUBAGENT_FILES and fname not in EXCLUDED_SUBAGENT_SECRET_FILES
    }
    source_job = SourceJobSpec(job_id=job_id, files=filtered_files)

    ensure_private_dir(lake_root)
    l0_run_dir = ensure_private_dir(
        lake_root / "l0/subagents" / run_rec.lane / run_rec.run_id,
        confined_root=lake_root,
    )
    final_job_dir = l0_run_dir / job_id
    assert_confined_to(final_job_dir, lake_root, allow_missing_leaf=True)
    lock_path = lake_root / ".locks" / f"job_{run_rec.run_id}__{job_id}.lock"

    # Fast-path idempotent check under lock before transferring bytes
    with file_lock(lock_path, confined_root=lake_root):
        if final_job_dir.exists():
            existing = _check_existing_archived_job(final_job_dir, source_job)
            if existing is not None:
                pl = existing.get("parent_link") if isinstance(existing.get("parent_link"), dict) else {}
                mpd = bool(pl.get("missing_parent_done", False))
                ctp = pl.get("child_terminal_proof") if isinstance(pl.get("child_terminal_proof"), dict) else {}
                bound_ok = ctp.get("job_id_bound")
                if bound_ok is None:
                    bound_ok = bool(existing.get("meta_valid"))
                corrob = bool(mpd and pl.get("child_terminal_corroborated") is True and bound_ok)
                return {
                    "job_id": job_id,
                    "action": "skipped_already_archived",
                    "tier": existing.get("tier"),
                    "sha_all_matched": True,
                    "total_bytes": existing.get("total_bytes", 0),
                    "core_bytes": existing.get("core_bytes", 0),
                    "receipt_path": str(final_job_dir / RESERVED_ARCHIVE_FILENAME),
                    "missing_parent_done": mpd,
                    "corroborated_terminal": corrob,
                }

    staging_parent = ensure_private_dir(lake_root / ".staging", confined_root=lake_root)
    staging_dir = staging_parent / f"{run_rec.run_id}__{job_id}__{os.getpid()}_{secrets.token_hex(4)}"
    ensure_private_dir(staging_dir, confined_root=lake_root)

    try:
        file_names = sorted(source_job.files.keys())
        transport.pull_job_to_staging(
            run_rec.host,
            run_rec.scratch,
            job_id,
            staging_dir,
            file_names,
        )

        # Strict exact file-set verification (no extra files, no subdirs, no symlinks, no special files!)
        _verify_exact_directory_fileset(staging_dir, set(file_names))

        # Verify every file's size and SHA256 against source manifest
        verified_files: dict[str, dict[str, Any]] = {}
        total_bytes = 0
        core_bytes = 0
        for fname in file_names:
            src_spec = source_job.files[fname]
            staged_fp = staging_dir / fname
            recv_size = staged_fp.stat().st_size
            recv_sha = sha256_file(staged_fp)
            if recv_size != src_spec.size or recv_sha != src_spec.sha256:
                raise TransportVerificationError(
                    f"SHA/size mismatch on {job_id}/{fname}: "
                    f"src=({src_spec.size},{src_spec.sha256[:12]}) recv=({recv_size},{recv_sha[:12]})"
                )
            verified_files[fname] = {
                "size": recv_size,
                "sha256": recv_sha,
                "source_sha256": src_spec.sha256,
                "sha_verified": True,
            }
            total_bytes += recv_size
            if fname in CORE_SUBAGENT_FILES:
                core_bytes += recv_size

        # Check core 4 files, meta.json identity, and JSONL line integrity
        missing_core = [f for f in CORE_SUBAGENT_FILES if f not in verified_files]
        meta_obj: dict[str, Any] | None = None
        meta_valid = False
        meta_error: str | None = None
        if "meta.json" in verified_files:
            try:
                meta_obj = read_json_object(staging_dir / "meta.json")
                if meta_obj.get("job_id") == job_id:
                    meta_valid = True
                else:
                    meta_error = f"meta_job_id_mismatch:{meta_obj.get('job_id')!r}"
            except Exception as exc:
                meta_error = f"meta_parse_error:{exc}"
        else:
            meta_error = "missing_meta_json"

        summary_obj: dict[str, Any] | None = None
        if "summary.json" in verified_files:
            try:
                summary_obj = read_json_object(staging_dir / "summary.json")
            except Exception:
                summary_obj = None

        jsonl_checks: dict[str, dict[str, Any]] = {}
        has_truncated_tail = False
        has_corrupt_line = False
        for jf in JSONL_SUBAGENT_FILES:
            if jf in verified_files:
                res = validate_jsonl_file(staging_dir / jf)
                jsonl_checks[jf] = res
                if res["truncated_tail_line"] is not None:
                    has_truncated_tail = True
                if res["corrupt_middle_lines"]:
                    has_corrupt_line = True

        if missing_core or not meta_valid or has_corrupt_line:
            tier = "incomplete"
        elif has_truncated_tail:
            tier = "B"
        else:
            tier = "A"

        start_info = parent_index["starts"].get(job_id)
        done_info = parent_index["dones"].get(job_id)

        # Strictly bind child terminal corroboration via job_id in summary.json / meta.json
        summary_job_id_bound = bool(summary_obj is not None and summary_obj.get("job_id") == job_id)
        summary_job_id_mismatch = bool(summary_obj is not None and summary_obj.get("job_id") != job_id)
        meta_job_id_bound = bool(meta_valid and meta_obj is not None and meta_obj.get("job_id") == job_id)

        child_source_name: str | None = None
        child_src: dict[str, Any] = {}
        child_job_id_bound = False
        if summary_job_id_bound and summary_obj is not None:
            child_source_name = "summary.json"
            child_src = summary_obj
            child_job_id_bound = True
        elif not summary_job_id_mismatch and meta_job_id_bound and meta_obj is not None:
            child_source_name = "meta.json"
            child_src = meta_obj
            child_job_id_bound = True

        child_status = child_src.get("status")
        child_exit_code = child_src.get("exit_code")
        child_finished_at = child_src.get("finished_at")
        child_terminal_ok = bool(
            child_job_id_bound
            and (
                (isinstance(child_status, str) and child_status.lower() in TERMINAL_SUBAGENT_STATUSES)
                or child_exit_code is not None
            )
        )
        missing_parent_done = done_info is None
        corroborated_terminal = bool(missing_parent_done and child_terminal_ok)
        parent_link = {
            "parent_session_files": parent_index["session_files"],
            "found_start": start_info is not None,
            "start_info": start_info,
            "found_done": done_info is not None,
            "done_info": done_info,
            "missing_parent_done": missing_parent_done,
            "child_terminal_corroborated": child_terminal_ok if missing_parent_done else None,
            "child_terminal_proof": {
                "source": child_source_name,
                "job_id_bound": child_job_id_bound,
                "summary_job_id_mismatch": summary_job_id_mismatch,
                "status": child_status,
                "exit_code": child_exit_code,
                "finished_at": child_finished_at,
            },
        }

        receipt = {
            "schema": ARCHIVE_SCHEMA_VERSION,
            "archived_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "lane": run_rec.lane,
            "run_id": run_rec.run_id,
            "job_id": job_id,
            "source_host": run_rec.host,
            "source_scratch": run_rec.scratch,
            "exit_proof": run_rec.exit_proof,
            "exit_proof_details": run_rec.exit_proof_details,
            "tier": tier,
            "missing_core_files": missing_core,
            "meta_valid": meta_valid,
            "meta_error": meta_error,
            "jsonl_integrity": jsonl_checks,
            "parent_link": parent_link,
            "files": verified_files,
            "total_bytes": total_bytes,
            "core_bytes": core_bytes,
            "sha_all_matched": True,
        }

        chmod_tree_private(staging_dir)
        atomic_write_json(
            staging_dir / RESERVED_ARCHIVE_FILENAME,
            receipt,
            mode=0o600,
            confined_root=lake_root,
        )

        # Serialized single-rename atomic publication under persistent per-job flock (ZERO .orphan double-rename!)
        with file_lock(lock_path, confined_root=lake_root):
            if final_job_dir.exists():
                existing = _check_existing_archived_job(final_job_dir, source_job)
                if existing is not None:
                    pl = existing.get("parent_link") if isinstance(existing.get("parent_link"), dict) else {}
                    mpd = bool(pl.get("missing_parent_done", False))
                    ctp = pl.get("child_terminal_proof") if isinstance(pl.get("child_terminal_proof"), dict) else {}
                    bound_ok = ctp.get("job_id_bound")
                    if bound_ok is None:
                        bound_ok = bool(existing.get("meta_valid"))
                    corrob = bool(mpd and pl.get("child_terminal_corroborated") is True and bound_ok)
                    return {
                        "job_id": job_id,
                        "action": "skipped_already_archived",
                        "tier": existing.get("tier"),
                        "sha_all_matched": True,
                        "total_bytes": existing.get("total_bytes", 0),
                        "core_bytes": existing.get("core_bytes", 0),
                        "receipt_path": str(final_job_dir / RESERVED_ARCHIVE_FILENAME),
                        "missing_parent_done": mpd,
                        "corroborated_terminal": corrob,
                    }
                # Conflict: NEVER delete or overwrite existing published dir! Write conflict audit and fail-closed.
                conflict_dir = ensure_private_dir(lake_root / ".conflicts", confined_root=lake_root)
                conflict_path = conflict_dir / f"{run_rec.run_id}__{job_id}__{int(time.time())}.json"
                atomic_write_json(
                    conflict_path,
                    {
                        "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "lane": run_rec.lane,
                        "run_id": run_rec.run_id,
                        "job_id": job_id,
                        "existing_dir": str(final_job_dir),
                        "action_taken": "preserved_existing_untouched",
                        "incoming_files": verified_files,
                    },
                    mode=0o600,
                    confined_root=lake_root,
                )
                raise ArchiveConflictError(
                    f"Existing published job conflicts with incoming files (preserved existing; audit={conflict_path})"
                )

            os.rename(staging_dir, final_job_dir)

        return {
            "job_id": job_id,
            "action": "archived",
            "tier": tier,
            "sha_all_matched": True,
            "total_bytes": total_bytes,
            "core_bytes": core_bytes,
            "receipt_path": str(final_job_dir / RESERVED_ARCHIVE_FILENAME),
            "missing_parent_done": missing_parent_done,
            "corroborated_terminal": corroborated_terminal,
        }
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def run_sidecar_archive(
    *,
    state_root: Path = DEFAULT_STATE_ROOT,
    live_lake_root: Path = DEFAULT_LIVE_LAKE_ROOT,
    research_lake_root: Path = DEFAULT_RESEARCH_LAKE_ROOT,
    transport: WorkerTransport | None = None,
    protected_run_ids: set[str] | frozenset[str] = frozenset(),
    lane_filter: str | None = None,
    dry_run: bool = False,
    write_manifest: bool = True,
) -> dict[str, Any]:
    """Run full strict discovery + live pre-pull re-check + serial low-priority archival + lane-isolated RESCUE_MANIFEST."""
    if lane_filter is not None:
        validate_lane(lane_filter)
    tx = transport if transport is not None else LocalAndSshTransport()
    discovered = discover_runs(state_root, transport=tx, protected_run_ids=protected_run_ids)
    if lane_filter is not None:
        discovered = [r for r in discovered if r.lane == lane_filter]

    by_host: dict[str, list[RunDiscoveryRecord]] = {}
    skipped_active: list[dict[str, Any]] = []
    pending_verification: list[dict[str, Any]] = []

    for rec in discovered:
        if rec.status == "verified_exited":
            assert rec.host is not None
            by_host.setdefault(rec.host, []).append(rec)
        elif rec.status == "skipped_active":
            skipped_active.append(
                {
                    "run_id": rec.run_id,
                    "host": rec.host,
                    "lane": rec.lane,
                    "skip_reason": rec.skip_reason,
                    "details": rec.exit_proof_details,
                }
            )
        else:
            lake_for_lane = _lake_root_for_lane(
                rec.lane,
                live_lake_root=live_lake_root,
                research_lake_root=research_lake_root,
            )
            preserved_l0 = _count_existing_l0_jobs(lake_for_lane, rec.lane, rec.run_id)
            entry: dict[str, Any] = {
                "run_id": rec.run_id,
                "host": rec.host,
                "lane": rec.lane,
                "skip_reason": rec.skip_reason,
                "strict_exit_proof_status": (
                    "weak_exit_legacy_preserved" if preserved_l0 > 0 else "pending_verification"
                ),
                "preserved_l0_jobs": preserved_l0,
                "details": rec.exit_proof_details,
            }
            pending_verification.append(entry)

    host_summaries: dict[str, dict[str, Any]] = {}
    run_results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    totals = {
        "verified_roots": 0,
        "roots_with_subagents": 0,
        "total_jobs_discovered": 0,
        "archived_ok": 0,
        "skipped_already_archived": 0,
        "conflict_preserved_existing": 0,
        "tier_A": 0,
        "tier_B": 0,
        "tier_incomplete": 0,
        "failed_retryable": 0,
        "sha_verified_jobs": 0,
        "total_bytes": 0,
        "core_bytes": 0,
        "missing_parent_done_jobs": 0,
        "corroborated_terminal_jobs": 0,
        "uncorroborated_missing_parent_done_jobs": 0,
        "skipped_active_runs": len(skipped_active),
        "pending_verification_runs": len(pending_verification),
        "weak_exit_legacy_preserved_runs": sum(
            1 for x in pending_verification if x["strict_exit_proof_status"] == "weak_exit_legacy_preserved"
        ),
        "weak_exit_legacy_preserved_jobs": sum(x["preserved_l0_jobs"] for x in pending_verification),
    }

    for host in sorted(by_host.keys()):
        host_runs = by_host[host]
        h_stat = {
            "verified_roots": 0,
            "roots_with_subagents": 0,
            "jobs_discovered": 0,
            "archived_ok": 0,
            "skipped_already_archived": 0,
            "conflict_preserved_existing": 0,
            "tier_A": 0,
            "tier_B": 0,
            "tier_incomplete": 0,
            "failed_retryable": 0,
            "missing_parent_done_jobs": 0,
            "corroborated_terminal_jobs": 0,
            "uncorroborated_missing_parent_done_jobs": 0,
            "total_bytes": 0,
            "core_bytes": 0,
        }

        for rec in host_runs:
            # Must-Fix #1: Live uncached container re-verification immediately before scanning/pulling each run!
            live_running = tx.list_running_containers(host)
            if live_running is None:
                pending_verification.append(
                    {
                        "run_id": rec.run_id,
                        "host": host,
                        "lane": rec.lane,
                        "skip_reason": f"pre_pull_docker_ps_unavailable_on_{host}",
                        "strict_exit_proof_status": "pending_verification",
                        "preserved_l0_jobs": 0,
                        "details": rec.exit_proof_details,
                    }
                )
                totals["pending_verification_runs"] += 1
                continue
            restarted = bool(
                (rec.container_name and rec.container_name in live_running)
                or (rec.container_id and (rec.container_id in live_running or rec.container_id[:12] in live_running))
            )
            if restarted:
                skipped_active.append(
                    {
                        "run_id": rec.run_id,
                        "host": host,
                        "lane": rec.lane,
                        "skip_reason": "container_reappeared_on_pre_pull_recheck",
                        "details": {"container": rec.container_name or rec.container_id},
                    }
                )
                totals["skipped_active_runs"] += 1
                continue

            h_stat["verified_roots"] += 1
            totals["verified_roots"] += 1
            assert rec.scratch is not None
            try:
                scan = tx.inspect_scratch_jobs(host, rec.scratch)
            except (TransportError, OSError) as exc:
                scan = ScratchScanResult(
                    exists=False,
                    has_subagents_dir=False,
                    jobs={},
                    error=f"transport_error_during_scan:{exc}",
                )
            if scan.error:
                h_stat["failed_retryable"] += 1
                totals["failed_retryable"] += 1
                err_entry = {
                    "run_id": rec.run_id,
                    "host": host,
                    "lane": rec.lane,
                    "scratch": rec.scratch,
                    "error": scan.error,
                    "retryable": True,
                }
                errors.append(err_entry)
                run_results.append(
                    {
                        "run_id": rec.run_id,
                        "host": host,
                        "lane": rec.lane,
                        "exit_proof": rec.exit_proof,
                        "scratch": rec.scratch,
                        "scan_error": scan.error,
                        "jobs": [],
                    }
                )
                continue

            job_ids = sorted(scan.jobs.keys())
            if job_ids:
                h_stat["roots_with_subagents"] += 1
                totals["roots_with_subagents"] += 1
            h_stat["jobs_discovered"] += len(job_ids)
            totals["total_jobs_discovered"] += len(job_ids)

            if dry_run:
                run_job_bytes = sum(
                    f.size
                    for j in scan.jobs.values()
                    for fname, f in j.files.items()
                    if fname in ALLOWED_SUBAGENT_FILES and fname not in EXCLUDED_SUBAGENT_SECRET_FILES
                )
                run_core_bytes = sum(
                    f.size
                    for j in scan.jobs.values()
                    for fname, f in j.files.items()
                    if fname in CORE_SUBAGENT_FILES
                )
                h_stat["total_bytes"] += run_job_bytes
                h_stat["core_bytes"] += run_core_bytes
                totals["total_bytes"] += run_job_bytes
                totals["core_bytes"] += run_core_bytes
                run_results.append(
                    {
                        "run_id": rec.run_id,
                        "host": host,
                        "lane": rec.lane,
                        "exit_proof": rec.exit_proof,
                        "scratch": rec.scratch,
                        "job_count": len(job_ids),
                        "total_bytes": run_job_bytes,
                        "core_bytes": run_core_bytes,
                        "jobs": [{"job_id": jid, "action": "dry_run"} for jid in job_ids],
                    }
                )
                continue

            parent_index = (
                index_parent_session_links(rec.run_path)
                if job_ids
                else {"session_files": [], "starts": {}, "dones": {}}
            )
            lake_root = _lake_root_for_lane(
                rec.lane,
                live_lake_root=live_lake_root,
                research_lake_root=research_lake_root,
            )

            job_outcomes: list[dict[str, Any]] = []
            for jid in job_ids:
                source_job = scan.jobs[jid]
                try:
                    outcome = archive_single_job(
                        run_rec=rec,
                        source_job=source_job,
                        transport=tx,
                        lake_root=lake_root,
                        parent_index=parent_index,
                    )
                    job_outcomes.append(outcome)
                    if outcome["action"] == "archived":
                        h_stat["archived_ok"] += 1
                        totals["archived_ok"] += 1
                    elif outcome["action"] == "skipped_already_archived":
                        h_stat["skipped_already_archived"] += 1
                        totals["skipped_already_archived"] += 1
                    tier = outcome.get("tier")
                    if tier == "A":
                        h_stat["tier_A"] += 1
                        totals["tier_A"] += 1
                    elif tier == "B":
                        h_stat["tier_B"] += 1
                        totals["tier_B"] += 1
                    elif tier == "incomplete":
                        h_stat["tier_incomplete"] += 1
                        totals["tier_incomplete"] += 1
                    if outcome.get("sha_all_matched"):
                        totals["sha_verified_jobs"] += 1
                    if outcome.get("missing_parent_done"):
                        h_stat["missing_parent_done_jobs"] += 1
                        totals["missing_parent_done_jobs"] += 1
                        if outcome.get("corroborated_terminal"):
                            h_stat["corroborated_terminal_jobs"] += 1
                            totals["corroborated_terminal_jobs"] += 1
                        else:
                            h_stat["uncorroborated_missing_parent_done_jobs"] += 1
                            totals["uncorroborated_missing_parent_done_jobs"] += 1
                    h_stat["total_bytes"] += int(outcome.get("total_bytes") or 0)
                    h_stat["core_bytes"] += int(outcome.get("core_bytes") or 0)
                    totals["total_bytes"] += int(outcome.get("total_bytes") or 0)
                    totals["core_bytes"] += int(outcome.get("core_bytes") or 0)
                except ArchiveConflictError as exc:
                    h_stat["conflict_preserved_existing"] += 1
                    totals["conflict_preserved_existing"] += 1
                    err_info = {
                        "run_id": rec.run_id,
                        "host": host,
                        "lane": rec.lane,
                        "job_id": jid,
                        "error": str(exc),
                        "retryable": False,
                        "conflict": True,
                    }
                    errors.append(err_info)
                    job_outcomes.append({"job_id": jid, "action": "conflict_preserved_existing", "error": str(exc)})
                except (SidecarError, ValueError, OSError) as exc:
                    h_stat["failed_retryable"] += 1
                    totals["failed_retryable"] += 1
                    err_info = {
                        "run_id": rec.run_id,
                        "host": host,
                        "lane": rec.lane,
                        "job_id": jid,
                        "error": str(exc),
                        "retryable": True,
                    }
                    errors.append(err_info)
                    job_outcomes.append({"job_id": jid, "action": "failed_retryable", "error": str(exc)})

            run_results.append(
                {
                    "run_id": rec.run_id,
                    "host": host,
                    "lane": rec.lane,
                    "exit_proof": rec.exit_proof,
                    "exit_proof_details": rec.exit_proof_details,
                    "scratch": rec.scratch,
                    "job_count": len(job_ids),
                    "jobs": job_outcomes,
                }
            )

        host_summaries[host] = h_stat

    manifest = {
        "schema": RESCUE_MANIFEST_SCHEMA_VERSION,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dry_run": dry_run,
        "state_root": str(state_root),
        "live_lake_root": str(live_lake_root),
        "research_lake_root": str(research_lake_root),
        "totals": totals,
        "by_host": host_summaries,
        "runs": run_results,
        "skipped_active": skipped_active,
        "pending_verification": pending_verification,
        "errors": errors,
    }

    if not dry_run and write_manifest:
        # Must-Fix #9: Write strictly lane-isolated manifests (ZERO research paths in live lake manifest!)
        def _build_lane_manifest(target_lane: str, lake_root: Path) -> dict[str, Any]:
            l_runs = [r for r in run_results if r.get("lane") == target_lane]
            l_skip = [s for s in skipped_active if s.get("lane") == target_lane]
            l_pend = [p for p in pending_verification if p.get("lane") == target_lane]
            l_errs = [e for e in errors if e.get("lane") == target_lane]
            return {
                "schema": RESCUE_MANIFEST_SCHEMA_VERSION,
                "generated_at_utc": manifest["generated_at_utc"],
                "lane": target_lane,
                "dry_run": dry_run,
                "state_root": str(state_root),
                "lake_root": str(lake_root),
                "runs": l_runs,
                "skipped_active": l_skip,
                "pending_verification": l_pend,
                "errors": l_errs,
                "summary": {
                    "verified_roots": len(l_runs),
                    "skipped_active_runs": len(l_skip),
                    "pending_verification_runs": len(l_pend),
                    "error_count": len(l_errs),
                },
            }

        for t_lane, t_lake in (("live", live_lake_root), ("research_dev", research_lake_root)):
            if lane_filter is not None and lane_filter != t_lane:
                continue
            lane_doc = _build_lane_manifest(t_lane, t_lake)
            if t_lane == "research_dev" and not (
                lane_doc["runs"] or lane_doc["skipped_active"] or lane_doc["pending_verification"] or lane_doc["errors"]
            ):
                continue
            ensure_private_dir(t_lake)
            manifest_lock = t_lake / ".locks/rescue_manifest.lock"
            with file_lock(manifest_lock, confined_root=t_lake):
                manifest_dir = ensure_private_dir(t_lake / "l0/subagents", confined_root=t_lake)
                atomic_write_json(
                    manifest_dir / "RESCUE_MANIFEST.json",
                    lane_doc,
                    mode=0o600,
                    confined_root=t_lake,
                )
                atomic_write_json(
                    manifest_dir / f"RESCUE_MANIFEST_{t_lane}.json",
                    lane_doc,
                    mode=0o600,
                    confined_root=t_lake,
                )

    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="External subagent archive sidecar (P0-1/P0-2/G1)")
    p.add_argument("--state-root", type=Path, default=DEFAULT_STATE_ROOT)
    p.add_argument("--live-lake-root", type=Path, default=DEFAULT_LIVE_LAKE_ROOT)
    p.add_argument("--research-lake-root", type=Path, default=DEFAULT_RESEARCH_LAKE_ROOT)
    p.add_argument("--dry-run", action="store_true", help="Discover and scan read-only without copying")
    p.add_argument("--bwlimit", type=int, default=50000, help="rsync --bwlimit in KB/s (default 50000 = 50 MB/s)")
    p.add_argument(
        "--protect-run-id",
        action="append",
        default=[],
        help="Explicitly protect a run_id from being inspected or archived (repeatable)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    tx = LocalAndSshTransport(bwlimit_kbps=args.bwlimit)
    manifest = run_sidecar_archive(
        state_root=args.state_root,
        live_lake_root=args.live_lake_root,
        research_lake_root=args.research_lake_root,
        transport=tx,
        protected_run_ids=set(args.protect_run_id),
        dry_run=args.dry_run,
    )
    print(
        json.dumps(
            {
                "dry_run": manifest["dry_run"],
                "totals": manifest["totals"],
                "by_host": manifest["by_host"],
                "skipped_active": [x["run_id"] for x in manifest["skipped_active"]],
                "pending_verification": [
                    {
                        "run_id": x["run_id"],
                        "reason": x["skip_reason"],
                        "strict_exit_proof_status": x["strict_exit_proof_status"],
                        "preserved_l0_jobs": x["preserved_l0_jobs"],
                    }
                    for x in manifest["pending_verification"]
                ],
                "error_count": len(manifest["errors"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if not manifest["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
