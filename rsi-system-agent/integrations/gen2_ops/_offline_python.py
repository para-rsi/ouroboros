"""Enter a minimal filesystem inside the installer user, mount, PID and network namespaces."""

import os
from pathlib import Path
import subprocess
import sys


def _mount(*args: str) -> None:
    subprocess.run(["/usr/bin/mount", *args], check=True)


def _bind(root: Path, source: Path, *, readonly: bool) -> None:
    target = root / source.relative_to("/")
    if source.is_dir():
        target.mkdir(parents=True, exist_ok=True)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    _mount("--bind", str(source), str(target))
    if readonly:
        _mount("-o", "remount,bind,ro,nosuid", str(target))


def main() -> None:
    root, venv, wheelhouse, access, *command = sys.argv[1:]
    root = Path(root)
    _mount("-t", "tmpfs", "-o", "nosuid,nodev,mode=0755", "tmpfs", str(root))
    system = [Path(path) for path in ("/usr", "/bin", "/lib", "/lib64", "/dev/null", "/dev/urandom")]
    for path in system:
        if path.exists():
            _bind(root, path, readonly=True)
    (root / "tmp").mkdir()
    (root / "proc").mkdir()
    _mount("-t", "tmpfs", "-o", "nosuid,nodev,mode=1777", "tmpfs", str(root / "tmp"))
    _mount("-t", "proc", "-o", "ro,nosuid,nodev,noexec", "proc", str(root / "proc"))
    prefix = Path(sys.base_prefix).resolve()
    if not any(prefix.is_relative_to(path) for path in system):
        _bind(root, prefix, readonly=True)
    if wheelhouse:
        _bind(root, Path(wheelhouse), readonly=True)
    _bind(root, Path(venv), readonly=access == "ro")
    _mount("-o", "remount,bind,ro,nosuid,nodev", str(root))

    os.chroot(root)
    os.chdir("/tmp")
    env = {**os.environ, "HOME": "/tmp", "TMPDIR": "/tmp"}
    os.execve("/usr/bin/setpriv", [
        "setpriv", "--no-new-privs", "--bounding-set=-all", "--inh-caps=-all",
        "--ambient-caps=-all", "--", *command,
    ], env)


if __name__ == "__main__":
    main()
