"""Enter a minimal filesystem inside the installer user, mount, PID and network namespaces."""

import os
from pathlib import Path
import select
import socket
import socketserver
import subprocess
import sys

PORT = 18736


def relay_stream(left, right):
    peers = {left: right, right: left}
    while True:
        for source in select.select(list(peers), [], [])[0]:
            data = source.recv(65536)
            if not data:
                return
            peers[source].sendall(data)


class PackageRelay(socketserver.BaseRequestHandler):
    def handle(self):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as upstream:
            upstream.connect('/pip-proxy.sock')
            relay_stream(self.request, upstream)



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
    root, venv, wheelhouse, access, cache, proxy, base_venv, *command = sys.argv[1:]
    root = Path(root)
    _mount("-t", "tmpfs", "-o", "nosuid,nodev,mode=0755,size=2G,nr_inodes=65536", "tmpfs", str(root))
    system = [Path(path) for path in ("/usr", "/bin", "/lib", "/lib64", "/dev/null", "/dev/urandom",
                                     "/etc/ssl/certs")]
    for path in system:
        if path.exists():
            _bind(root, path, readonly=True)
    (root / "tmp").mkdir()
    (root / "proc").mkdir()
    _mount("-t", "tmpfs", "-o", "nosuid,nodev,mode=1777,size=2G,nr_inodes=65536", "tmpfs", str(root / "tmp"))
    _mount("-t", "proc", "-o", "ro,nosuid,nodev,noexec", "proc", str(root / "proc"))
    prefix = Path(sys.base_prefix).resolve()
    if not any(prefix.is_relative_to(path) for path in system):
        _bind(root, prefix, readonly=True)
    if base_venv:
        _bind(root, Path(base_venv), readonly=True)
    if wheelhouse:
        _bind(root, Path(wheelhouse), readonly=True)
    if cache:
        _bind(root, Path(cache), readonly=False)
    if proxy:
        target = root / 'pip-proxy.sock'
        target.touch()
        _mount('--bind', proxy, str(target))
        _mount('-o', 'remount,bind,ro,nosuid,nodev', str(target))
        subprocess.run(['/usr/bin/ip', 'link', 'set', 'lo', 'up'], check=True)
    _bind(root, Path(venv), readonly=access == "ro")
    _mount("-o", "remount,bind,ro,nosuid,nodev", str(root))

    os.chroot(root)
    os.chdir("/tmp")
    env = {**os.environ, "HOME": "/tmp", "TMPDIR": "/tmp"}
    if proxy:
        with socketserver.ThreadingTCPServer(('127.0.0.1', PORT), PackageRelay) as relay:
            if os.fork() == 0:
                relay.serve_forever()
                os._exit(0)
        env['HTTPS_PROXY'] = f'http://127.0.0.1:{PORT}'
    os.execve("/usr/bin/setpriv", [
        "setpriv", "--no-new-privs", "--bounding-set=-all", "--inh-caps=-all",
        "--ambient-caps=-all", "--", *command,
    ], env)


if __name__ == "__main__":
    main()
