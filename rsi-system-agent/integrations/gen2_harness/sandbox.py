"""Build a fresh mount and network namespace for each research turn or local job."""
from dataclasses import dataclass, replace
from itertools import combinations
import json
import os
from pathlib import Path
import pwd
import re
import selectors
import socket
import subprocess
import sys
import tempfile
import time

from .contracts import local_path
from .gates import require
from .gpu_switch import card_inventory
from .ledger import write_json
from .namespace_runtime import PORT
from .presets import GpuPolicy
from .resources import ResourceLimits, limited_command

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
    home_allowlist: tuple[Path, ...] = ()
    mount_aliases: tuple[Path, ...] = ()
    gpu_policy: GpuPolicy = GpuPolicy()
    limits: ResourceLimits = ResourceLimits()
    tools_socket: Path | None = None
    scratch: Path | None = None
    runtime_contract: str = ''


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


def intersects(left, right, aliases=()):
    if left.is_relative_to(right) or right.is_relative_to(left):
        return True
    for alias in aliases:
        if left.is_relative_to(alias):
            relative = left.relative_to(alias)
            if any((root / relative).is_relative_to(right) or right.is_relative_to(root / relative)
                   for root in aliases):
                return True
    return any(identity is not None and any(identity == inode(path) for path in (other, *other.parents))
               for identity, other in ((inode(left), right), (inode(right), left)))


class Sandbox:
    def __init__(self, config: SandboxConfig, *, protected: tuple[Path, ...] = ()):
        self.work, self.home = config.workspace.resolve(strict=True), config.private_state.resolve()
        self.mounts = {name: source.resolve(strict=True) for name, source in config.readonly.items()}
        self.forbidden_patterns = config.forbidden_patterns
        account_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
        self.host_homes = tuple({account_home.resolve(), Path(os.environ.get('HOME', account_home)).resolve()})
        self.home_allowlist = tuple(path.resolve(strict=True) for path in config.home_allowlist)
        self.aliases = tuple(path.resolve(strict=True) for path in config.mount_aliases)
        self.gpu, self.limits = config.gpu_policy, config.limits
        self.scratch = config.scratch.resolve(strict=True) if config.scratch else None
        self.runtime_contract = config.runtime_contract
        self.cuda_root = self.gpu.cuda_root.resolve(strict=True) if self.gpu.cuda_root else None
        self.resource_policy = self.card = self.pid = None
        credentials = ('.codex', '.claude', '.agents', '.config', '.pi', '.funes', '.kaggle',
                       '.ssh', '.netrc', '.docker', '.git-credentials', '.aws', '.huggingface', '.cache/huggingface')
        self.denied = tuple(path.resolve() for path in (*config.forbidden, *protected,
                            *(home / name for home in self.host_homes for name in credentials)))
        for name in self.mounts:
            require(re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', name) and name not in
                    {'work', 'state', 'policy', 'usr', 'bin', 'lib', 'lib64', 'dev', 'proc', 'etc', 'tmp', 'scratch',
                     'python-env', 'cuda'},
                    f'invalid sandbox mount name: {name}')
        self.gateway = config.gateway_socket.resolve(strict=True) if config.gateway_socket else None
        require(self.gateway is None or self.gateway.is_socket(), 'model gateway must be a dedicated UNIX socket')
        self.tools_socket = config.tools_socket.resolve(strict=True) if config.tools_socket else None
        require(self.tools_socket is None or (self.tools_socket.is_socket() and
                (self.gateway is None or not self.tools_socket.samefile(self.gateway))),
                'Host tools must use a separate UNIX socket')
        if config.python_env is not None:
            self.bind_python_env(config.python_env)
        self.check_protected()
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
        self.home_allowlist += (venv,)
        prefix = Path(sys.base_prefix).resolve()
        if prefix != Path('/usr'):
            name = prefix.relative_to('/').as_posix()
            require(name not in self.mounts, 'duplicate Python runtime mount')
            self.mounts[name] = prefix
            self.home_allowlist += (prefix,)
        self.check_protected()

    def check_protected(self, *extra: Path) -> None:
        paths = [self.work, self.home, *self.mounts.values(), *([self.cuda_root] if self.cuda_root else [])]
        if self.scratch:
            paths.append(self.scratch)
        if self.tools_socket:
            paths.append(self.tools_socket)
        system = tuple(Path(base) for base in ('/etc', '/proc', '/sys', '/dev', '/run'))
        require(self.work.is_dir(), 'sandbox workspace must be a directory')
        denied = (*self.denied, *system, *(item.resolve() for item in extra))
        def crosses_home(path, home):
            return path == home or home.is_relative_to(path) or (
                intersects(path, home, self.aliases) and not any(
                    allowed != home and allowed.is_relative_to(home) and path.is_relative_to(allowed)
                    for allowed in self.home_allowlist))

        protected = any(any(fragment in str(path) for fragment in self.forbidden_patterns) or
                        any(crosses_home(path, home) for home in self.host_homes) or
                        any(intersects(path, root, self.aliases) for root in denied) for path in paths)
        require(not protected and not any(intersects(left, right, self.aliases) for left, right in combinations(paths, 2)),
                'sandbox sources must be disjoint from other mounts, state and protected paths')
        require(all(path.is_dir() or path.is_file() for path in self.mounts.values()), 'invalid read-only source')
        require(self.cuda_root is None or self.cuda_root.is_dir(), 'CUDA runtime must be a read-only directory')
        require(self.scratch is None or self.scratch.is_dir(), 'scratch must be a directory')

    def readonly_file(self, name):
        path = Path(name)
        require(path.is_absolute() and len(path.parts) >= 2 and '..' not in path.parts
                and path.parts[1] in self.mounts, 'Pi resource must be inside an approved read-only mount')
        root = self.mounts[path.parts[1]]
        resource = local_path(root, Path(*path.parts[2:]).as_posix()) if len(path.parts) > 2 else root
        require(resource.is_file(), 'Pi resource must be a file')
        return resource

    def bind_gpu(self, index):
        require(self.gpu.policy == 'single_gpu_passthrough', 'GPU changes require a single-card sandbox')
        self.gpu = replace(self.gpu, index=index)
        self.card = None

    @property
    def cuda_visible(self):
        if self.gpu.index is None:
            return ''
        return self.card.uuid if self.card else str(self.gpu.index)

    def prepare_runtime(self, timeout):
        prefix, self.resource_policy = limited_command([], self.limits, timeout, self.gpu.index)
        if self.gpu.index is not None and self.card is None:
            self.card = card_inventory().get(self.gpu.index)
        cpu = len(self.resource_policy.get('cpu_affinity', ())) or min(
            self.limits.cpu_cores, len(os.sched_getaffinity(0)))
        info = {**self.resource_policy, 'cpu_cores': cpu, 'gpu_index': self.gpu.index,
                'gpu_model': self.card.model if self.card else None,
                'gpu_total_mib': self.card.total_mib if self.card else None,
                'shm_gib': self.limits.shm_gib, 'root_tmpfs_gib': self.limits.root_gib,
                'scratch': '/scratch' if self.scratch else None,
                'python_env': '/python-env/bin/python' if 'python-env' in self.mounts else None,
                'contract': self.runtime_contract}
        write_json(self.home / 'policy/RUNTIME_ENV.json', info)
        return prefix, info

    def run(self, command, *, timeout: float, input: bytes | None = None, transcript: Path | None = None,
            stop_on_output=None, runtime=None):
        self.check_protected()
        started = time.monotonic()
        prefix, resources = runtime or self.prepare_runtime(timeout)
        with tempfile.TemporaryDirectory(prefix='gen2-ns-') as root:
            mounts = [str(item) for name, path in self.mounts.items() for item in (path, name)]
            devices = self.gpu.devices()
            if self.cuda_root:
                mounts.extend((str(self.cuda_root), 'cuda'))
            argv = ['/usr/bin/unshare', '--user', '--map-root-user', '--mount', '--net', '--pid',
                    '--fork', '--kill-child=KILL', '/bin/bash', str(HERE / 'namespace.sh'), root,
                    str(self.work), str(self.home / 'state'), str(self.home / 'policy'),
                    str(HERE / 'namespace_runtime.py'), str(self.gateway or '-'), str(self.tools_socket or '-'),
                    str(self.limits.root_gib),
                    str(self.limits.root_inodes), str(self.limits.shm_gib),
                    self.cuda_visible, *(str(path) for path in devices), '--', *mounts, '--', *command]
            argv = [*prefix, *argv]
            env = {'PATH': '/usr/sbin:/usr/bin', 'LANG': 'C.UTF-8', **{
                key: os.environ[key] for key in ('XDG_RUNTIME_DIR', 'DBUS_SESSION_BUS_ADDRESS') if key in os.environ}}
            env['GEN2_PIN_CPU'] = '1' if resources.get('cpu_affinity_locked') else '0'
            env['GEN2_CPU_THREADS'] = str(resources['cpu_cores'])
            if self.scratch:
                env['GEN2_SCRATCH_PATH'] = str(self.scratch)
            remaining = max(0, timeout - (time.monotonic() - started))
            if transcript is not None:
                return self._capture(argv, env, remaining, input or b'', transcript, stop_on_output)
            return subprocess.run(argv, cwd='/', env=env, input=input or b'', capture_output=True, timeout=remaining)

    def _capture(self, argv, env, timeout, prompt, transcript, stop_on_output):
        end = time.monotonic() + timeout
        # A socket-backed pipe keeps inherited stdio usable and cannot be reopened through /proc/*/fd.
        receiver, sender = socket.socketpair()
        with receiver, sender, tempfile.TemporaryFile() as stdin, transcript.open('wb') as log:
            stdin.write(prompt)
            stdin.seek(0)
            with subprocess.Popen(argv, cwd='/', env=env, stdin=stdin, stdout=sender,
                                  stderr=subprocess.STDOUT) as process:
                self.pid = process.pid
                try:
                    sender.close()
                    with selectors.DefaultSelector() as poll:
                        poll.register(receiver, selectors.EVENT_READ)
                        while poll.select(max(0, end - time.monotonic())):
                            chunk = receiver.recv(65536)
                            if not chunk:
                                return subprocess.CompletedProcess(
                                    argv, process.wait(timeout=max(0, end - time.monotonic())))
                            log.write(chunk)
                            if stop_on_output and stop_on_output(chunk):
                                process.kill()
                                return subprocess.CompletedProcess(argv, process.wait())
                            if time.monotonic() >= end:
                                break
                        raise subprocess.TimeoutExpired(argv, timeout)
                except BaseException:
                    process.kill()
                    raise
                finally:
                    self.pid = None

    def selfcheck(self, *, timeout: float = 30, sentinels=None, fresh_homes=True) -> dict:
        runtime = self.prepare_runtime(timeout)
        readable = {name: inode(path) for name, path in self.mounts.items()}
        readable['policy'] = inode(self.home / 'policy')
        if self.tools_socket:
            readable['host-tools.sock'] = inode(self.tools_socket)
        spec = {'denied': [str(path) for path in self.denied],
                'host_homes': {str(path): inode(path) for path in self.host_homes},
                'readable': readable, 'sentinels': sentinels or {},
                'devices': [path.name for path in self.gpu.devices()], 'cuda_runtime': self.cuda_root is not None,
                'cuda_visible': self.cuda_visible, 'scratch': inode(self.scratch) if self.scratch else None,
                'fresh_homes': fresh_homes, 'cpu_threads': str(runtime[1]['cpu_cores']),
                'root_bytes': self.limits.root_gib * 1024**3, 'root_inodes': self.limits.root_inodes,
                'shm_bytes': self.limits.shm_gib * 1024**3,
                'namespaces': {ns: os.readlink('/proc/self/ns/' + ns) for ns in ('user', 'mnt', 'pid', 'net')}}
        done = self.run(['/usr/bin/python3', '-I', '-B', '/namespace_runtime.py', 'probe', json.dumps(spec)],
                        timeout=timeout, runtime=runtime)
        require(done.returncode == 0, f'isolation probe failed (exit {done.returncode}): '
                f'{done.stdout.decode(errors="replace") or done.stderr.decode(errors="replace")[:300]}')
        return json.loads(done.stdout)
