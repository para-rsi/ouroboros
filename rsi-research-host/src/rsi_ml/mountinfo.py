"""Fail-closed /proc/self/mountinfo parsing and storage anchor verification."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import socket
import stat
from typing import Mapping, Sequence

DEFAULT_LOCAL_ROOT = "/mnt/zt/local"
DEFAULT_DISK4_ROOT = "/mnt/zt/disk4"
DEFAULT_NFS_SERVER = "172.28.4.16"
NFS_FSTYPES = frozenset({"nfs", "nfs4"})
AUTOFS_FSTYPES = frozenset({"autofs"})
LOCAL_FSTYPES = frozenset({"ext4", "xfs", "btrfs", "zfs"})
GPU16_BIND_FSTYPES = frozenset({"ext4", "xfs"})
PRESERVED_VFS_MOUNT_FLAGS = (
    "nosuid",
    "nodev",
    "noexec",
    "noatime",
    "nodiratime",
    "relatime",
    "strictatime",
    "nosymfollow",
)

_OCTAL_ESCAPE_RE = re.compile(r"\\([0-7]{3})")


@dataclass(frozen=True)
class MountEntry:
    mount_id: int
    parent_id: int
    dev: str
    root: str
    mount_point: str
    mount_options: tuple[str, ...]
    fs_type: str
    mount_source: str
    super_options: tuple[str, ...]
    mount_scope: str = "scoped"

    @property
    def is_ro(self) -> bool:
        return "ro" in self.mount_options

    @property
    def is_rw(self) -> bool:
        return "rw" in self.mount_options and "ro" not in self.mount_options


def unescape_mountinfo_field(raw: str) -> str:
    """Decode single-pass Linux mountinfo octal escapes (e.g. \\040, \\011, \\012, \\134)."""
    return _OCTAL_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 8)), raw)


def norm_abs_path(path: str | Path) -> str:
    raw = str(path)
    if not raw or not raw.startswith("/") or "\x00" in raw:
        raise ValueError(f"Expected absolute path without NUL bytes: {path!r}")
    return os.path.normpath("/" + raw.lstrip("/"))


def norm_nfs_source(source: str) -> str:
    """Normalize an NFS mount source (`host:/path/`) by stripping trailing slashes on export path."""
    raw = str(source or "").strip()
    if ":" not in raw:
        return raw.rstrip("/") or "/"
    host, exp = raw.split(":", 1)
    if exp.startswith("/"):
        exp = os.path.normpath("/" + exp.lstrip("/"))
    return f"{host.strip()}:{exp}"


def detect_host_label(explicit: str | None = None, env: Mapping[str, str] | None = None) -> str:
    """Resolve canonical host label ('gpu16', 'gpu52', 'gpu03', 'gpu81', or '') without guessing whole-disk compat."""
    src = os.environ if env is None else env
    raw = str(explicit or src.get("RSI_HOST_LABEL") or "").strip().lower()
    if raw:
        tail = raw.rsplit("@", 1)[-1]
        return {
            "172.28.4.16": "gpu16", "gpu16": "gpu16",
            "172.28.4.52": "gpu52", "gpu52": "gpu52",
            "172.28.4.3": "gpu03", "gpu03": "gpu03", "gpu3": "gpu03",
            "172.28.4.81": "gpu81", "gpu81": "gpu81",
        }.get(tail, raw)
    try:
        hn = socket.gethostname().strip().lower()
    except OSError:
        return ""
    for pattern, label in (
        (r"(?:^|-)gpu-?0*16(?:$|-|\.)", "gpu16"),
        (r"(?:^|-)gpu-?0*52(?:$|-|\.)", "gpu52"),
        (r"(?:^|-)gpu-?0*3(?:$|-|\.)", "gpu03"),
        (r"(?:^|-)gpu-?0*81(?:$|-|\.)", "gpu81"),
    ):
        if re.search(pattern, hn):
            return label
    return ""


def resolve_local_root(env: Mapping[str, str] | None = None) -> Path:
    src = os.environ if env is None else env
    raw = str(src.get("RSI_LOCAL_ROOT") or DEFAULT_LOCAL_ROOT).strip() or DEFAULT_LOCAL_ROOT
    return Path(norm_abs_path(raw))


def local_runtime_paths(env: Mapping[str, str] | None = None) -> dict[str, Path]:
    local_root = resolve_local_root(env)
    runtimes_dir = local_root / "runtimes"
    return {
        "local_root": local_root,
        "runtimes_dir": runtimes_dir,
        "wrapper": runtimes_dir / "bin" / "ml-py311-python",
        "venv": runtimes_dir / "ml-py311",
    }


def parse_mountinfo(text: str) -> list[MountEntry]:
    """Parse /proc/self/mountinfo lines into structured MountEntry records."""
    entries: list[MountEntry] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        left, sep, right = line.partition(" - ")
        if not sep:
            continue
        left_parts = left.split(" ")
        right_parts = right.split(" ")
        if len(left_parts) < 6 or len(right_parts) < 2:
            continue
        try:
            mount_id = int(left_parts[0])
            parent_id = int(left_parts[1])
        except ValueError:
            continue
        dev = left_parts[2]
        root = unescape_mountinfo_field(left_parts[3])
        mount_point = norm_abs_path(unescape_mountinfo_field(left_parts[4]))
        mount_options = tuple(opt for opt in left_parts[5].split(",") if opt)
        fs_type = unescape_mountinfo_field(right_parts[0])
        mount_source = unescape_mountinfo_field(right_parts[1])
        super_options = tuple(opt for opt in right_parts[2].split(",") if opt) if len(right_parts) > 2 else ()
        entries.append(
            MountEntry(
                mount_id=mount_id,
                parent_id=parent_id,
                dev=dev,
                root=root,
                mount_point=mount_point,
                mount_options=mount_options,
                fs_type=fs_type,
                mount_source=mount_source,
                super_options=super_options,
            )
        )
    return entries


def read_mountinfo(mountinfo_path: str | Path = "/proc/self/mountinfo") -> list[MountEntry]:
    text = Path(mountinfo_path).read_text(encoding="utf-8", errors="replace")
    entries = parse_mountinfo(text)
    if not entries:
        raise RuntimeError(f"Mountinfo is empty or unreadable: {mountinfo_path}")
    return entries


def _is_same_or_under(path: str, prefix: str) -> bool:
    if prefix == "/":
        return path.startswith("/")
    return path == prefix or path.startswith(prefix + "/")


def find_mount_for_path(
    path: str | Path,
    entries: Sequence[MountEntry],
    *,
    resolve_symlinks: bool = False,
) -> MountEntry | None:
    """Return the active (longest-prefix, last-overmount) MountEntry covering `path`."""
    target = norm_abs_path(os.path.realpath(str(path)) if resolve_symlinks else str(path))
    best: MountEntry | None = None
    best_len = -1
    for entry in entries:
        mp = entry.mount_point
        if _is_same_or_under(target, mp):
            mp_len = 0 if mp == "/" else len(mp)
            if mp_len >= best_len:
                best = entry
                best_len = mp_len
    return best


def descendant_mounts(
    prefix: str | Path,
    entries: Sequence[MountEntry],
    *,
    include_self: bool = True,
) -> list[MountEntry]:
    """Return latest MountEntry for each mountpoint equal to or strictly under `prefix`."""
    norm = norm_abs_path(prefix)
    latest_by_mp: dict[str, MountEntry] = {}
    for entry in entries:
        mp = entry.mount_point
        if mp == norm and include_self:
            latest_by_mp[mp] = entry
        elif norm == "/" and mp != "/":
            latest_by_mp[mp] = entry
        elif norm != "/" and mp.startswith(norm + "/"):
            latest_by_mp[mp] = entry
    return list(latest_by_mp.values())


def preserved_remount_flags(mount_options: Sequence[str]) -> list[str]:
    """Return locked VFS flags to preserve across rootless remount,bind,ro."""
    opts = set(mount_options)
    return [flag for flag in PRESERVED_VFS_MOUNT_FLAGS if flag in opts]


def _check_path_accessible(path: str, *, require_dir: bool = False) -> None:
    try:
        st = os.stat(path)
    except PermissionError as exc:
        raise RuntimeError(f"Anchor path permission denied: {path}") from exc
    except FileNotFoundError as exc:
        raise RuntimeError(f"Anchor path does not exist: {path}") from exc
    except OSError as exc:
        raise RuntimeError(f"Anchor path stat failed ({path}): {exc}") from exc
    is_dir = stat.S_ISDIR(st.st_mode)
    if require_dir and not is_dir:
        raise RuntimeError(f"Anchor path is not a directory: {path}")
    need_mode = (os.R_OK | os.X_OK) if is_dir else os.R_OK
    if not os.access(path, need_mode):
        raise RuntimeError(
            f"Anchor path is not accessible (mode={oct(stat.S_IMODE(st.st_mode))}): {path}"
        )


def _with_scope(entry: MountEntry, scope: str) -> MountEntry:
    return MountEntry(
        mount_id=entry.mount_id,
        parent_id=entry.parent_id,
        dev=entry.dev,
        root=entry.root,
        mount_point=entry.mount_point,
        mount_options=entry.mount_options,
        fs_type=entry.fs_type,
        mount_source=entry.mount_source,
        super_options=entry.super_options,
        mount_scope=scope,
    )


def validate_anchor(
    path: str | Path,
    *,
    role: str,
    entries: Sequence[MountEntry] | None = None,
    mountinfo_path: str | Path = "/proc/self/mountinfo",
    check_access: bool = True,
    require_dir: bool = False,
    expected_mountpoint: str | Path | None = None,
    expected_source: str | None = None,
    expected_root: str | None = None,
    allow_whole_disk_gpu52_compat: bool = False,
    resolve_symlinks: bool = False,
) -> MountEntry:
    """Fail-closed mountinfo + accessibility validation for a storage anchor.

    Always parses /proc/self/mountinfo BEFORE any stat/access call so autofs is never triggered.
    """
    norm = norm_abs_path(path)
    parsed = list(entries) if entries is not None else read_mountinfo(mountinfo_path)
    # Never resolve symlinks via filesystem before rejecting autofs on the logical path.
    entry = find_mount_for_path(norm, parsed, resolve_symlinks=False)
    if entry is None:
        raise RuntimeError(f"No mountinfo entry found for anchor {norm}")
    if entry.fs_type in AUTOFS_FSTYPES:
        raise RuntimeError(
            f"Anchor {norm} resolved to autofs placeholder at {entry.mount_point} (fail-closed)"
        )
    if resolve_symlinks:
        entry = find_mount_for_path(norm, parsed, resolve_symlinks=True)
        if entry is None:
            raise RuntimeError(f"No mountinfo entry found for resolved anchor {norm}")
        if entry.fs_type in AUTOFS_FSTYPES:
            raise RuntimeError(
                f"Resolved anchor {norm} hit autofs placeholder at {entry.mount_point} (fail-closed)"
            )
    if entry.mount_point == "/":
        raise RuntimeError(
            f"Anchor {norm} is NOT mounted (fell back to root '/' fstype={entry.fs_type}; possible nofail empty directory)"
        )

    mount_scope = "scoped"
    if role == "remote_nfs":
        if entry.fs_type not in NFS_FSTYPES:
            raise RuntimeError(
                f"Remote NFS anchor {norm} has unexpected fstype={entry.fs_type!r} at {entry.mount_point} (expected nfs/nfs4)"
            )
        actual_src = norm_nfs_source(entry.mount_source)
        exp_mp = norm_abs_path(expected_mountpoint) if expected_mountpoint is not None else None
        exp_src = norm_nfs_source(expected_source) if expected_source is not None else None
        matched_scoped = (exp_mp is None or entry.mount_point == exp_mp) and (exp_src is None or actual_src == exp_src)
        matched_gpu52_compat = (
            allow_whole_disk_gpu52_compat
            and exp_mp == "/mnt/disk3/zengzhitao"
            and entry.mount_point == "/mnt/disk3"
            and actual_src == f"{DEFAULT_NFS_SERVER}:/mnt/disk3"
        )
        if matched_scoped:
            mount_scope = "scoped"
        elif matched_gpu52_compat:
            mount_scope = "whole_disk_gpu52_compat"
        else:
            raise RuntimeError(
                f"Remote NFS anchor {norm} mismatch: got mountpoint={entry.mount_point!r} source={actual_src!r} "
                f"(expected mountpoint={exp_mp!r} source={exp_src!r}"
                + (" or gpu52 whole-disk /mnt/disk3" if allow_whole_disk_gpu52_compat else "")
                + ")"
            )
    elif role == "remote_local":
        if entry.fs_type not in LOCAL_FSTYPES:
            raise RuntimeError(
                f"Remote local anchor {norm} has disallowed fstype={entry.fs_type!r} at {entry.mount_point} "
                f"(expected one of {sorted(LOCAL_FSTYPES)})"
            )
        if expected_mountpoint is not None:
            exp_mp = norm_abs_path(expected_mountpoint)
            if entry.mount_point != exp_mp:
                raise RuntimeError(
                    f"Remote local anchor {norm} resolved to {entry.mount_point} instead of dedicated mountpoint {exp_mp}"
                )
    elif role == "gpu16_bind":
        if entry.fs_type not in GPU16_BIND_FSTYPES:
            raise RuntimeError(
                f"GPU16 bind anchor {norm} has unexpected fstype={entry.fs_type!r} at {entry.mount_point} (expected ext4/xfs)"
            )
        exp_mp = norm_abs_path(expected_mountpoint or norm)
        if entry.mount_point != exp_mp:
            raise RuntimeError(
                f"GPU16 bind anchor {norm} is not independently mounted at {exp_mp} (resolved to {entry.mount_point})"
            )
        if expected_root is not None:
            actual_root = norm_abs_path(entry.root) if entry.root.startswith("/") else entry.root
            exp_r = norm_abs_path(expected_root)
            if actual_root != exp_r:
                raise RuntimeError(
                    f"GPU16 bind anchor {norm} has wrong mountinfo root={entry.root!r} (expected {exp_r!r})"
                )
    elif role == "local_disk":
        if entry.fs_type not in LOCAL_FSTYPES:
            raise RuntimeError(
                f"Local disk anchor {norm} has unexpected fstype={entry.fs_type!r} at {entry.mount_point} (expected local fs)"
            )
        if expected_mountpoint is not None:
            exp_mp = norm_abs_path(expected_mountpoint)
            if entry.mount_point != exp_mp:
                raise RuntimeError(
                    f"Local disk anchor {norm} resolved to {entry.mount_point} instead of {exp_mp}"
                )
    else:
        raise ValueError(f"Unknown anchor role: {role!r}")

    if check_access:
        _check_path_accessible(norm, require_dir=require_dir)
    return _with_scope(entry, mount_scope)


def classify_anchor_spec(
    path: str | Path,
    *,
    is_remote: bool,
    host_label: str | None = None,
    local_root: str | Path | None = None,
    disk4_root: str | Path | None = None,
) -> dict | None:
    """Return exact expected mountinfo policy dict for a `/mnt/...` path, or None for non-/mnt paths."""
    norm = norm_abs_path(path)
    lr = norm_abs_path(local_root or resolve_local_root())
    d4 = norm_abs_path(disk4_root or os.environ.get("RSI_DISK4_ROOT") or DEFAULT_DISK4_ROOT)
    hlabel = detect_host_label(host_label) if is_remote else "gpu16"

    if _is_same_or_under(norm, lr):
        if is_remote:
            return {"role": "remote_local", "expected_mountpoint": lr}
        return {
            "role": "gpu16_bind",
            "expected_mountpoint": lr,
            "expected_root": "/zengzhitao-local" if lr == DEFAULT_LOCAL_ROOT else None,
        }
    if _is_same_or_under(norm, d4):
        if is_remote:
            return {
                "role": "remote_nfs",
                "expected_mountpoint": d4,
                "expected_source": f"{DEFAULT_NFS_SERVER}:/mnt/disk4/zengzhitao",
            }
        return {
            "role": "gpu16_bind",
            "expected_mountpoint": d4,
            "expected_root": "/zengzhitao" if d4 == DEFAULT_DISK4_ROOT else None,
        }
    if _is_same_or_under(norm, "/mnt/disk3/zengzhitao"):
        if is_remote:
            return {
                "role": "remote_nfs",
                "expected_mountpoint": "/mnt/disk3/zengzhitao",
                "expected_source": f"{DEFAULT_NFS_SERVER}:/mnt/disk3/zengzhitao",
                "allow_whole_disk_gpu52_compat": hlabel == "gpu52",
            }
        return {"role": "local_disk", "expected_mountpoint": "/mnt/disk3"}
    if _is_same_or_under(norm, "/mnt/disk2/zengzhitao/local-gpu03"):
        return {"role": "remote_local" if is_remote else "local_disk"}
    if _is_same_or_under(norm, "/mnt/disk1/zengzhitao"):
        if is_remote:
            return {"role": "remote_nfs"}
        return {"role": "local_disk", "expected_mountpoint": "/mnt/disk1"}
    if _is_same_or_under(norm, "/mnt/disk2/zengzhitao"):
        if is_remote:
            return {"role": "remote_nfs"}
        return {"role": "local_disk", "expected_mountpoint": "/mnt/disk2"}
    if norm.startswith("/mnt/"):
        return {"role": "remote_local" if is_remote else "local_disk"}
    return None


def classify_anchor_role(
    path: str | Path,
    *,
    is_remote: bool,
    local_root: str | Path | None = None,
) -> tuple[str | None, str | None]:
    spec = classify_anchor_spec(path, is_remote=is_remote, local_root=local_root)
    if spec is None:
        return None, None
    return spec["role"], spec.get("expected_mountpoint")


def validate_path_anchor(
    path: str | Path,
    *,
    is_remote: bool,
    host_label: str | None = None,
    entries: Sequence[MountEntry] | None = None,
    mountinfo_path: str | Path = "/proc/self/mountinfo",
    check_access: bool = True,
    require_dir: bool = False,
    local_root: str | Path | None = None,
    disk4_root: str | Path | None = None,
) -> MountEntry | None:
    """Validate `/mnt/...` path against exact host mountinfo policy; no-op for non-/mnt temp paths."""
    spec = classify_anchor_spec(
        path,
        is_remote=is_remote,
        host_label=host_label,
        local_root=local_root,
        disk4_root=disk4_root,
    )
    if spec is None:
        if check_access:
            _check_path_accessible(norm_abs_path(path), require_dir=require_dir)
        return None
    return validate_anchor(
        path,
        role=spec["role"],
        entries=entries,
        mountinfo_path=mountinfo_path,
        check_access=check_access,
        require_dir=require_dir,
        expected_mountpoint=spec.get("expected_mountpoint"),
        expected_source=spec.get("expected_source"),
        expected_root=spec.get("expected_root"),
        allow_whole_disk_gpu52_compat=bool(spec.get("allow_whole_disk_gpu52_compat", False)),
    )
