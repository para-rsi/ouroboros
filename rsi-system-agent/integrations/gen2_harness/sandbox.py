"""Build a fresh mount and network namespace for each research turn or local job."""
from dataclasses import dataclass
from itertools import combinations
import json
import os
from pathlib import Path
import pwd
import re
import subprocess
import sys
import tempfile

from .contracts import local_path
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
    forbidden_patterns: tuple[str, ...] = ()
    python_env: Path | None = None


@dataclass(frozen=True)
class MountPolicy:
    readonly: dict[str, Path]
    forbidden: tuple[Path, ...]
    patterns: tuple[str, ...]

    @classmethod
    def replay(cls, case, policy, extras=None):
        allowed = {Path(name).stem: local_path(case, name) for name in policy['development_read_only_paths']}
        require(len(allowed) == len(policy['development_read_only_paths']) and not allowed.keys() & (extras or {}).keys(),
                'duplicate names in replay mounts')
        patterns = tuple(policy['forbidden_read_roots'])
        denied = [case / name for name in patterns]
        for path in tuple(denied):
            if path.name.endswith('-'):
                denied.extend(sorted(path.parent.glob(path.name + '*')))
        return cls({**allowed, **(extras or {})}, tuple(dict.fromkeys(denied)), patterns)


def inode(path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_dev, stat.st_ino


def intersects(left, right):
    if left.is_relative_to(right) or right.is_relative_to(left):
        return True
    return any(identity is not None and any(identity == inode(path) for path in (other, *other.parents))
               for identity, other in ((inode(left), right), (inode(right), left)))


class Sandbox:
    def __init__(self, config: SandboxConfig, *, protected: tuple[Path, ...] = ()):
        self.work, self.home = config.workspace.resolve(strict=True), config.private_state.resolve()
        self.mounts = {name: source.resolve(strict=True) for name, source in config.readonly.items()}
        self.forbidden_patterns = config.forbidden_patterns
        home = Path(pwd.getpwuid(os.getuid()).pw_dir)
        self.denied = tuple(path.resolve() for path in (*config.forbidden, *protected,
                            *(home / name for name in ('.codex', '.claude', '.agents', '.config', '.pi', '.funes', '.kaggle'))))
        for name in self.mounts:
            require(re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', name) and name not in
                    {'work', 'state', 'policy', 'usr', 'bin', 'lib', 'lib64', 'dev', 'proc', 'etc', 'tmp', 'python-env'},
                    f'invalid sandbox mount name: {name}')
        if config.python_env is not None:
            self.bind_python_env(config.python_env)
        self.check_protected()
        self.gateway = config.gateway_socket.resolve(strict=True) if config.gateway_socket else None
        require(self.gateway is None or self.gateway.is_socket(), 'model gateway must be a dedicated UNIX socket')
        self.home.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name in ('state', 'policy'):
            (self.home / name).mkdir()
        for name in ('home', 'codex', 'claude', 'pi'):
            (self.home / 'state' / name).mkdir()
        for name in ('codex', 'pi'):
            (self.home / 'state' / name / '.agent-home').mkdir()

    def bind_python_env(self, venv: Path) -> None:
        venv = venv.resolve(strict=True)
        if self.mounts.get('python-env') == venv:
            return
        require('python-env' not in self.mounts, 'cannot change the frozen Python environment')
        self.mounts['python-env'] = venv
        prefix = Path(sys.base_prefix).resolve()
        if prefix != Path('/usr'):
            name = prefix.relative_to('/').as_posix()
            require(name not in self.mounts, 'duplicate Python runtime mount')
            self.mounts[name] = prefix
        self.check_protected()

    def check_protected(self, *extra: Path) -> None:
        paths = [self.work, self.home, *self.mounts.values()]
        system = tuple(Path(base) for base in ('/etc', '/proc', '/sys', '/dev', '/run'))
        require(self.work.is_dir(), 'sandbox workspace must be a directory')
        denied = (*self.denied, *system, *(item.resolve() for item in extra))
        protected = any(any(fragment in str(path) for fragment in self.forbidden_patterns) or
                        any(intersects(path, root) for root in denied) for path in paths)
        require(not protected and not any(intersects(left, right) for left, right in combinations(paths, 2)),
                'sandbox sources must be disjoint from other mounts, state and protected paths')
        require(all(path.is_dir() or path.is_file() for path in self.mounts.values()), 'invalid read-only source')

    def readonly_file(self, name):
        path = Path(name)
        require(path.is_absolute() and len(path.parts) >= 2 and '..' not in path.parts
                and path.parts[1] in self.mounts, 'Pi resource must be inside an approved read-only mount')
        root = self.mounts[path.parts[1]]
        resource = local_path(root, Path(*path.parts[2:]).as_posix()) if len(path.parts) > 2 else root
        require(resource.is_file(), 'Pi resource must be a file')
        return resource

    def run(self, command, *, timeout: float, input: bytes | None = None, stdout=subprocess.PIPE, stderr=subprocess.PIPE):
        self.check_protected()
        with tempfile.TemporaryDirectory(prefix='gen2-ns-') as root:
            mounts = [str(item) for name, path in self.mounts.items() for item in (path, name)]
            argv = ['/usr/bin/unshare', '--user', '--map-root-user', '--mount', '--net', '--pid',
                    '--fork', '--kill-child=KILL', '/bin/bash', str(HERE / 'namespace.sh'), root,
                    str(self.work), str(self.home / 'state'), str(self.home / 'policy'),
                    str(HERE / 'namespace_runtime.py'), str(self.gateway or '-'), *mounts, '--', *command]
            return subprocess.run(argv, cwd='/', env={'PATH': '/usr/sbin:/usr/bin', 'LANG': 'C.UTF-8'},
                                  input=input if input is not None else b'', stdout=stdout, stderr=stderr, timeout=timeout)

    def selfcheck(self, *, timeout: float = 30, sentinels=None) -> dict:
        spec = {'denied': [str(path) for path in self.denied],
                'readable': {name: inode(path) for name, path in self.mounts.items()}, 'sentinels': sentinels or {},
                'namespaces': {ns: os.readlink('/proc/self/ns/' + ns) for ns in ('user', 'mnt', 'pid', 'net')}}
        done = self.run(['/usr/bin/python3', '-I', '-B', '/namespace_runtime.py', 'probe', json.dumps(spec)],
                        timeout=timeout)
        require(done.returncode == 0, f'isolation probe failed (exit {done.returncode})')
        return json.loads(done.stdout)
