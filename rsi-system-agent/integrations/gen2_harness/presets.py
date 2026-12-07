"""Frozen runtime mounts and opt-in Pi resources."""
from dataclasses import dataclass
from pathlib import Path
import re
import socket

DISK4 = Path('/mnt/zt/disk4')
DISK4_ALIAS = Path('/mnt/disk4/zengzhitao')
RUNTIMES = DISK4 / 'runtimes'
PI_ROOT = RUNTIMES / 'pi-1.8.0'
NODE_ROOT = RUNTIMES / 'node-v24.21.0'
ATOMIC_ROOT = RUNTIMES / 'rsi-skills-1.0.0/skills/atomic'
COMPETITION_ROOT = Path('/mnt/disk1/zengzhitao/rsi-lab/memory/competition/skills')
PI_COMMAND = ('/node/bin/node', '/pi-runtime/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js')
HOST_TOOLS_EXTENSION = '/gen2-extensions/host_tools.mjs'
ATOMIC_SKILLS = (
    'rsi-validation-design', 'rsi-error-analysis', 'rsi-experiment-review',
    'rsi-artifact-check', 'rsi-input-snapshot', 'rsi-submission-contract-audit',
)
EXCLUDED_SKILLS = (
    'rsi-iterative-optimize', 'rsi-reproduce-baseline', 'rsi-solve-tabular-task', 'rsi-improve-solution',
)
COMPETITION_SKILLS = (
    'comp-combinatorial-search', 'comp-nlp-signal-agent', 'comp-retrieval-codecomp',
    'comp-tabular-metrics', 'comp-timeseries-control', 'comp-vision-geometry',
)
EXTENSION_GROUPS = {
    'custom-compaction': ('custom-compaction.ts',),
    'subagent': ('subagent/index.ts',),
    'truncated-tool': ('truncated-tool.ts',),
    'structured-output': ('structured-output.ts',),
    'protected-paths': ('protected-paths.ts', 'permission-gate.ts'),
    'host-tools': (HOST_TOOLS_EXTENSION,),
}
EXTENSION_TOOLS = {
    '/pi-runtime/curated-extensions/subagent/index.ts': ('subagent',),
    '/pi-runtime/curated-extensions/truncated-tool.ts': ('rg',),
    '/pi-runtime/curated-extensions/structured-output.ts': ('structured_output',),
    HOST_TOOLS_EXTENSION: ('evaluate_candidate', 'budget_status', 'request_gpu_switch'),
}


HOST_ALIASES = {'m7-model-gpu16': 'gpu224'}


def current_host():
    hostname = socket.gethostname().split('.')[0].lower()
    if hostname in HOST_ALIASES:
        return HOST_ALIASES[hostname]
    match = re.search(r'(?:^|-)gpu-?0*(\d+)$', hostname)
    return f'gpu{int(match[1]):02d}' if match else hostname


@dataclass(frozen=True)
class TrafficSite:
    hostname: str
    disk4: Path
    aliases: tuple[Path, ...]
    case: Path
    arm_a_host: Path
    runtimes: Path
    competition_skills: Path


def traffic_site(*, hostname=None, disk4=DISK4, aliases=None, case=None, arm_a_host=None,
                 runtimes=None, competition_skills=COMPETITION_ROOT):
    host = current_host()
    if hostname is not None and hostname != host:
        raise ValueError(f'expected execution host {hostname}, found {host}')
    disk4 = disk4.resolve(strict=True)
    if aliases is None:
        aliases = (DISK4_ALIAS,) if DISK4_ALIAS.exists() and disk4.samefile(DISK4_ALIAS) else ()
    aliases = tuple(path.resolve(strict=True) for path in aliases)
    if any(not path.is_dir() for path in (disk4, *aliases)):
        raise ValueError('disk4 mount paths must be directories')
    return TrafficSite(host, disk4, tuple(dict.fromkeys(path for path in aliases if path != disk4)),
                       (case or disk4 / 'rsi-replay-eval-20261205/traffic-flow').resolve(strict=True),
                       (arm_a_host or COMPETITION_ROOT.parents[2] / 'rsi-research-host').resolve(),
                       (runtimes or disk4 / 'runtimes').resolve(strict=True), competition_skills.resolve())


def add_site_arguments(parser):
    parser.add_argument('--hostname', help='Expected local hostname, for example gpu16 or gpu52')
    parser.add_argument('--disk4', type=Path, default=DISK4, help='Local root for shared replay storage')
    parser.add_argument('--mount-alias', type=Path, action='append', help='Additional mount of the same storage')
    parser.add_argument('--case-dir', type=Path, help='Sealed TrafficFlowBench case directory')
    parser.add_argument('--arm-a-host', type=Path, help='Host checkout for the legacy control arm')
    parser.add_argument('--runtimes', type=Path, help='Root of the frozen Pi, Node and atomic skill bundles')
    parser.add_argument('--competition-skills', type=Path, default=COMPETITION_ROOT)


def site_from_args(args):
    return traffic_site(hostname=args.hostname, disk4=args.disk4, aliases=args.mount_alias, case=args.case_dir,
                        arm_a_host=args.arm_a_host, runtimes=args.runtimes, competition_skills=args.competition_skills)


@dataclass(frozen=True)
class GpuPolicy:
    policy: str = 'cpu_only'
    index: int | None = None
    cuda_root: Path | None = None

    def __post_init__(self):
        if self.policy == 'cpu_only' and self.index is None and self.cuda_root is None:
            return
        if self.policy != 'single_gpu_passthrough' or type(self.index) is not int or self.index < 0:
            raise ValueError('single_gpu_passthrough requires one non-negative physical GPU index')

    def devices(self, dev=Path('/dev')):
        if self.policy == 'cpu_only':
            return ()
        required = tuple(dev / name for name in (f'nvidia{self.index}', 'nvidiactl', 'nvidia-uvm'))
        optional = (*sorted(dev.glob('nvidia-uvm*')), dev / 'nvidia-modeset')
        if not all(path.is_char_device() for path in required):
            raise ValueError('selected NVIDIA device, control device, or UVM device is unavailable')
        return (*required, *(path for path in optional if path not in required and path.is_char_device()))


@dataclass(frozen=True)
class PiPreset:
    tabular: bool = False
    competition_skills: tuple[str, ...] = ()
    extension_groups: tuple[str, ...] = ()
    runtimes: Path = RUNTIMES
    competition_root: Path = COMPETITION_ROOT

    def __post_init__(self):
        if type(self.tabular) is not bool:
            raise ValueError('Pi tabular selection must be boolean')
        for field, allowed in (('competition_skills', COMPETITION_SKILLS), ('extension_groups', EXTENSION_GROUPS)):
            selected = getattr(self, field)
            if isinstance(selected, str) or any(name not in allowed for name in selected) or len(set(selected)) != len(selected):
                raise ValueError(f'Pi {field} must contain distinct allowlisted names')
            object.__setattr__(self, field, tuple(selected))

    def resources(self):
        atomic = ATOMIC_SKILLS + (('rsi-tabular-modeling',) if self.tabular else ())
        atomic_root = self.runtimes / 'rsi-skills-1.0.0/skills/atomic'
        mounts = {'node': self.runtimes / 'node-v24.21.0', 'pi-runtime': self.runtimes / 'pi-1.8.0',
                  **{name: atomic_root / name for name in atomic},
                  **{name: self.competition_root / name for name in self.competition_skills}}
        skills = tuple(f'/{name}/SKILL.md' for name in (*atomic, *self.competition_skills))
        extensions = tuple(entry if entry.startswith('/') else f'/pi-runtime/curated-extensions/{entry}'
                           for group in self.extension_groups
                           for entry in EXTENSION_GROUPS[group])
        if HOST_TOOLS_EXTENSION in extensions:
            mounts['gen2-extensions'] = Path(__file__).resolve().with_name('extensions')
        return mounts, skills, extensions

    def excluded_roots(self):
        atomic_root = self.runtimes / 'rsi-skills-1.0.0/skills/atomic'
        return (atomic_root / 'rsi-reproduce-baseline', atomic_root.parent / 'composite',
                *((atomic_root / 'rsi-tabular-modeling',) if not self.tabular else ()),
                *(self.competition_root / name for name in COMPETITION_SKILLS if name not in self.competition_skills))
