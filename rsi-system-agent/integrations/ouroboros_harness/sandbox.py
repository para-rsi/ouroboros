"""Minimal mount/network namespace sandbox for local smoke runs."""
from itertools import combinations
import os, pwd, re, subprocess, tempfile
from pathlib import Path
from .contracts import local_path
from .gates import require
from .namespace_runtime import PORT
from .presets import GpuPolicy
from .resources import ResourceLimits, limited_command
HERE, GATEWAY_URL = Path(__file__).resolve().parent, f'http://127.0.0.1:{PORT}'
NVIDIA_MODULE_STATE = {n: Path('/') / n for n in ('sys/module/nvidia/initstate', 'sys/module/nvidia_uvm/initstate')}
_CREDS = ('.codex', '.claude', '.agents', '.config', '.pi', '.kaggle', '.ssh', '.netrc', '.docker', '.aws', '.huggingface')
class SandboxConfig:
    def __init__(self, workspace, private_state, readonly, gateway_socket=None, forbidden=(), **kw):
        self.workspace, self.private_state, self.readonly, self.gateway_socket, self.forbidden = workspace, private_state, readonly, gateway_socket, forbidden
        self.home_allowlist, self.gpu_policy, self.limits = kw.get('home_allowlist', ()), kw.get('gpu_policy', GpuPolicy()), kw.get('limits', ResourceLimits())
        self.__dict__.update(kw)
class MountPolicy:
    def __init__(self, readonly, forbidden, patterns):
        self.readonly, self.forbidden, self.patterns = readonly, forbidden, patterns
    @classmethod
    def replay(cls, case, policy, extras=None):
        al = {Path(n).stem: local_path(case, n) for n in policy['development_read_only_paths']}
        pats = tuple(policy['forbidden_read_roots'])
        return cls({**al, **(extras or {})}, tuple(dict.fromkeys(case / n for n in pats)), pats)
def inode(path):
    try:
        st = path.stat()
        return st.st_dev, st.st_ino
    except FileNotFoundError:
        return None
def intersects(left, right, aliases=()):
    return left.is_relative_to(right) or right.is_relative_to(left) or any(
        i is not None and any(i == inode(p) for p in (o, *o.parents)) for i, o in ((inode(left), right), (inode(right), left)))
class Sandbox:
    def __init__(self, cfg: SandboxConfig, *, protected=(), reuse_state=False):
        self.work, self.home = cfg.workspace.resolve(strict=True), cfg.private_state.resolve()
        self.mounts = {n: s.resolve(strict=True) for n, s in cfg.readonly.items()}
        self.gpu, self.limits, self.gateway, self.resource_policy = cfg.gpu_policy, cfg.limits, cfg.gateway_socket, None
        self.home_allowlist = tuple(p.resolve(strict=True) for p in cfg.home_allowlist)
        ah = Path(pwd.getpwuid(os.getuid()).pw_dir)
        self.host_homes = tuple({ah.resolve(), Path(os.environ.get('HOME', ah)).resolve()})
        self.denied = tuple(p.resolve() for p in (*cfg.forbidden, *protected, *(h / n for h in self.host_homes for n in _CREDS)))
        for n in self.mounts:
            require(bool(re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', n)), f'invalid sandbox mount name: {n}')
        self.check_protected()
        (self.home / 'state/home').mkdir(mode=0o700, parents=True, exist_ok=True)
    def check_protected(self, *extra: Path) -> None:
        paths = [self.work, self.home, *self.mounts.values()]
        denied = (*self.denied, *(Path(b) for b in ('/etc', '/proc', '/sys', '/dev', '/run')), *(x.resolve() for x in extra))
        bad = any(any(intersects(p, h) and not any(a != h and a.is_relative_to(h) and p.is_relative_to(a) for a in self.home_allowlist) for h in self.host_homes) or any(intersects(p, r) for r in denied) for p in paths)
        require(self.work.is_dir() and not bad and not any(intersects(l, r) for l, r in combinations(paths, 2)), 'protected paths')
    def run(self, command, *, timeout: float, input: bytes | None = None, **_unused):
        self.check_protected()
        prefix, self.resource_policy = limited_command([], self.limits, timeout, self.gpu.index)
        with tempfile.TemporaryDirectory(prefix='gen2-ns-') as root:
            mounts = [str(x) for n, p in self.mounts.items() for x in (p, n)]
            argv = [*prefix, '/usr/bin/unshare', '--user', '--map-root-user', '--mount', '--net', '--pid', '--fork', '--kill-child=KILL',
                    '/bin/bash', str(HERE / 'namespace.sh'), root, str(self.work), str(self.home / 'state'), str(HERE / 'namespace_runtime.py'), str(self.gateway or '-'), *mounts, '--', *command]
            return subprocess.run(argv, cwd='/', env={'PATH': '/usr/sbin:/usr/bin', 'LANG': 'C.UTF-8'}, input=input or b'', capture_output=True, timeout=timeout)
