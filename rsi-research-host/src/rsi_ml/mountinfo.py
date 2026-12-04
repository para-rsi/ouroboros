"""Fail-closed /proc/self/mountinfo parsing and storage anchor verification."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import stat
from typing import Mapping, Sequence

DEFAULT_LOCAL_ROOT = "/mnt/zt/local"
DEFAULT_DISK4_ROOT = "/mnt/zt/disk4"
NFS_FSTYPES = frozenset({"nfs", "nfs4"})
AUTOFS_FSTYPES = frozenset({"autofs"})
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


def validate_anchor(
    path: str | Path,
    *,
    role: str,
    entries: Sequence[MountEntry] | None = None,
    mountinfo_path: str | Path = "/proc/self/mountinfo",
    check_access: bool = True,
    require_dir: bool = False,
    expected_mountpoint: str | Path | None = None,
    resolve_symlinks: bool = False,
) -> MountEntry:
    """Fail-closed mountinfo + accessibility validation for a storage anchor.

    Supported roles:
    - 'remote_nfs': remote shared NFS mount (fstype in {'nfs', 'nfs4'}, mountpoint != '/', not autofs).
    - 'remote_local': remote independent local mount (mountpoint != '/', fstype not NFS/autofs).
    - 'gpu16_bind': GPU16 local ext4 non-recursive bind mount with its own mountpoint (!= '/').
    - 'local_disk': mounted non-root, non-autofs filesystem (e.g. /mnt/disk{1..4} on GPU16).
    """
    norm = norm_abs_path(path)
    parsed = list(entries) if entries is not None else read_mountinfo(mountinfo_path)
    entry = find_mount_for_path(norm, parsed, resolve_symlinks=resolve_symlinks)
    if entry is None:
        raise RuntimeError(f"No mountinfo entry found for anchor {norm}")
    if entry.fs_type in AUTOFS_FSTYPES:
        raise RuntimeError(
            f"Anchor {norm} resolved to autofs placeholder at {entry.mount_point} (fail-closed)"
        )
    if entry.mount_point == "/":
        raise RuntimeError(
            f"Anchor {norm} is NOT mounted (fell back to root '/' fstype={entry.fs_type}; possible nofail empty directory)"
        )

    if role == "remote_nfs":
        if entry.fs_type not in NFS_FSTYPES:
            raise RuntimeError(
                f"Remote NFS anchor {norm} has unexpected fstype={entry.fs_type!r} at {entry.mount_point} (expected nfs/nfs4)"
            )
    elif role == "remote_local":
        if entry.fs_type in NFS_FSTYPES:
            raise RuntimeError(
                f"Remote local anchor {norm} resolved to NFS ({entry.fs_type} at {entry.mount_point}); expected independent local filesystem"
            )
        if expected_mountpoint is not None:
            exp_mp = norm_abs_path(expected_mountpoint)
            if entry.mount_point != exp_mp:
                raise RuntimeError(
                    f"Remote local anchor {norm} resolved to {entry.mount_point} instead of dedicated mountpoint {exp_mp}"
                )
    elif role == "gpu16_bind":
        if entry.fs_type != "ext4":
            raise RuntimeError(
                f"GPU16 bind anchor {norm} has unexpected fstype={entry.fs_type!r} at {entry.mount_point} (expected ext4)"
            )
        exp_mp = norm_abs_path(expected_mountpoint or norm)
        if entry.mount_point != exp_mp:
            raise RuntimeError(
                f"GPU16 bind anchor {norm} is not independently mounted at {exp_mp} (resolved to {entry.mount_point})"
            )
    elif role == "local_disk":
        if entry.fs_type in NFS_FSTYPES:
            raise RuntimeError(
                f"Local disk anchor {norm} resolved to NFS ({entry.fs_type} at {entry.mount_point})"
            )
    else:
        raise ValueError(f"Unknown anchor role: {role!r}")

    if check_access:
        _check_path_accessible(norm, require_dir=require_dir)
    return entry


def classify_anchor_role(
    path: str | Path,
    *,
    is_remote: bool,
    local_root: str | Path | None = None,
) -> tuple[str | None, str | None]:
    """Return (role, expected_mountpoint) for known /mnt storage anchors, or (None, None) for non-/mnt paths."""
    norm = norm_abs_path(path)
    lr = norm_abs_path(local_root or resolve_local_root())
    d4 = norm_abs_path(os.environ.get("RSI_DISK4_ROOT") or DEFAULT_DISK4_ROOT)

    if _is_same_or_under(norm, lr):
        return ("remote_local" if is_remote else "gpu16_bind"), lr
    if _is_same_or_under(norm, d4):
        return ("remote_nfs" if is_remote else "gpu16_bind"), d4
    if _is_same_or_under(norm, "/mnt/disk3/zengzhitao"):
        return ("remote_nfs" if is_remote else "local_disk"), None
    if norm.startswith("/mnt/"):
        return ("remote_local" if is_remote else "local_disk"), None
    return None, None


def validate_path_anchor(
    path: str | Path,
    *,
    is_remote: bool,
    entries: Sequence[MountEntry] | None = None,
    mountinfo_path: str | Path = "/proc/self/mountinfo",
    check_access: bool = True,
    require_dir: bool = False,
    local_root: str | Path | None = None,
) -> MountEntry | None:
    """Validate `/mnt/...` path against its expected mountinfo anchor policy; no-op for non-/mnt temp paths."""
    role, exp_mp = classify_anchor_role(path, is_remote=is_remote, local_root=local_root)
    if role is None:
        if check_access:
            _check_path_accessible(norm_abs_path(path), require_dir=require_dir)
        return None
    return validate_anchor(
        path,
        role=role,
        entries=entries,
        mountinfo_path=mountinfo_path,
        check_access=check_access,
        require_dir=require_dir,
        expected_mountpoint=exp_mp,
    )
