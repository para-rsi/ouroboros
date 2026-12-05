"""Build a fresh mount and network namespace for each research turn or local job."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import pwd
import re
import subprocess
import tempfile

from .gates import require
from .namespace_runtime import PORT

HERE = Path(__file__).resolve().parent
GATEWAY_URL = f'http://127.0.0.1:{PORT}'


@dataclass(frozen=True)
class SandboxConfig:
    workspace: Path
    private_state: Path
    readonly: dict[str, Path]
    gateway_socket: Path | None = None
    forbidden: tuple[Path, ...] = ()


class Sandbox:
    def __init__(self, config: SandboxConfig, *, protected: tuple[Path, ...] = ()):
        self.work, self.home = config.workspace.resolve(strict=True), config.private_state.resolve()
        self.mounts = {name: source.resolve(strict=True) for name, source in config.readonly.items()}
        home = Path(pwd.getpwuid(os.getuid()).pw_dir)
        self.denied = tuple(path.resolve() for path in (*config.forbidden, *protected,
                            *(home / name for name in ('.codex', '.claude', '.agents', '.config', '.pi', '.funes', '.kaggle'))))
        for name in self.mounts:
            require(re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', name) and name not in
                    {'work', 'state', 'policy', 'usr', 'bin', 'lib', 'lib64', 'dev', 'proc', 'etc', 'tmp'},
                    f'invalid sandbox mount name: {name}')
        self.check_protected()
        self.gateway = config.gateway_socket.resolve(strict=True) if config.gateway_socket else None
        require(self.gateway is None or self.gateway.is_socket(), 'model gateway must be a dedicated UNIX socket')
        self.home.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name in ('state', 'policy'):
            (self.home / name).mkdir()
        for name in ('home', 'codex', 'claude', 'pi'):
            (self.home / 'state' / name).mkdir()

    def check_protected(self, *extra: Path) -> None:
        paths = [self.work, self.home, *self.mounts.values()]
        system = tuple(Path(base) for base in ('/etc', '/proc', '/sys', '/dev', '/run'))
        require(self.work.is_dir(), 'sandbox workspace must be a directory')
        for path in paths:
            for denied in (*self.denied, *system, *(item.resolve() for item in extra), *[p for p in paths if p != path]):
                require(not path.is_relative_to(denied) and not denied.is_relative_to(path),
                        'sandbox sources must be disjoint from other mounts, state and protected paths')
        require(len(set(paths)) == len(paths), 'sandbox mount sources must be distinct')
        require(all(path.is_dir() or path.is_file() for path in self.mounts.values()), 'invalid read-only source')

    def run(self, command, *, timeout: float, input: bytes | None = None, stdout=subprocess.PIPE, stderr=subprocess.PIPE):
        with tempfile.TemporaryDirectory(prefix='gen2-ns-') as root:
            mounts = [str(item) for name, path in self.mounts.items() for item in (path, name)]
            argv = ['/usr/bin/unshare', '--user', '--map-root-user', '--mount', '--net', '--pid',
                    '--fork', '--kill-child=KILL', '/bin/bash', str(HERE / 'namespace.sh'), root,
                    str(self.work), str(self.home / 'state'), str(self.home / 'policy'),
                    str(HERE / 'namespace_runtime.py'), str(self.gateway or '-'), *mounts, '--', *command]
            return subprocess.run(argv, cwd='/', env={'PATH': '/usr/sbin:/usr/bin', 'LANG': 'C.UTF-8'},
                                  input=input if input is not None else b'', stdout=stdout, stderr=stderr, timeout=timeout)

    def selfcheck(self, *, timeout: float = 30) -> dict:
        spec = {'denied': [str(path) for path in self.denied], 'readable': list(self.mounts),
                'namespaces': {ns: os.readlink('/proc/self/ns/' + ns) for ns in ('user', 'mnt', 'pid', 'net')}}
        done = self.run(['/usr/bin/python3', '-I', '-B', '/namespace_runtime.py', 'probe', json.dumps(spec)],
                        timeout=timeout)
        require(done.returncode == 0, f'isolation probe failed (exit {done.returncode})')
        return json.loads(done.stdout)
