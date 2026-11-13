"""Run an existing command inside one kernel-enforced whole-task resource unit.

systemd owns the processes and resource limits. The payload runs as the
specified ordinary user; this module does not launch agents or copy budgets.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def cpu_set(value):
    result = set()
    for part in value.strip().split(','):
        if not part:
            continue
        ends = part.split('-')
        result.update(range(int(ends[0]), int(ends[-1]) + 1))
    return result


def validate(spec):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', spec['unit']):
        raise ValueError('Use a simple task-owned transient unit name')
    for name in ['uid', 'gid', 'cpu_count', 'memory_gib', 'wall_seconds']:
        if type(spec.get(name)) is not int or spec[name] <= 0:
            raise ValueError('Explicit positive resource/user setting required: ' + name)
    cpus = spec['cpus']
    if not cpus or any(type(x) is not int or x < 0 for x in cpus) or spec['cpu_count'] > len(set(cpus)):
        raise ValueError('The CPU quota must fit the explicit available CPU set')
    if not spec.get('command') or not all(isinstance(x, str) for x in spec['command']):
        raise ValueError('Provide the existing payload command as argv')
    partitions = spec.get('partitions', [])
    if partitions:
        used = set()
        for index, part in enumerate(partitions):
            if part['cpu_count'] != len(part['cpus']) or set(part['cpus']) & used:
                raise ValueError('Fixed partitions require disjoint CPU sets')
            used.update(part['cpus'])
            if part['memory_gib'] <= 0:
                raise ValueError('Fixed partitions require positive memory limits')
        if used != set(cpus) or sum(p['cpu_count'] for p in partitions) != spec['cpu_count']:
            raise ValueError('Fixed partitions must divide the whole CPU allocation')
        if sum(p['memory_gib'] for p in partitions) != spec['memory_gib']:
            raise ValueError('Fixed partitions must divide the whole memory allocation')
    return spec


def command(spec, request_path):
    """System-manager units avoid undelegated CPU controllers in user slices."""
    validate(spec)
    argv = ['sudo', '-n']
    argv += ['systemd-run', '--quiet', '--wait', '--pipe', '--collect',
        '--unit=' + spec['unit'], '--property=User=' + str(spec['uid']),
        '--property=Group=' + str(spec['gid']), '--property=CPUQuota=' + str(spec['cpu_count'] * 100) + '%',
        '--property=MemoryMax=' + str(spec['memory_gib'] * 1024**3),
        '--property=AllowedCPUs=' + ','.join(str(x) for x in sorted(set(spec['cpus']))),
        '--property=RuntimeMaxSec=' + str(spec['wall_seconds']),
        '--property=WorkingDirectory=' + spec['working_directory']]
    if spec.get('partitions'):
        argv.append('--property=Delegate=cpu cpuset memory')
    for key, value in spec.get('environment', {}).items():
        argv.append('--setenv=' + key + '=' + value)
    # Named caller values travel over --pipe stdin, never argv or a new file.
    # systemd249 does not accept --setenv=NAME without an explicit value.
    return argv + [sys.executable, str(ROOT / 'rsi-host'), 'resource-scope',
                   '--inside', '--request', str(Path(request_path).resolve())]


def observe(spec, root=None):
    """Check the actual controllers before the existing command can start."""
    validate(spec)
    if root is None:
        relative = Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')
        root = Path('/sys/fs/cgroup') / relative
    else:
        root = Path(root)
    try:
        quota, period = (root / 'cpu.max').read_text().split()
        memory = int((root / 'memory.max').read_text())
        cpus = cpu_set((root / 'cpuset.cpus.effective').read_text())
    except (OSError, ValueError) as error:
        raise RuntimeError('Actual CPU/memory controllers are missing or unbounded in this group') from error
    if quota == 'max' or int(quota) != spec['cpu_count'] * int(period):
        raise RuntimeError('The actual group CPU quota differs from the task contract')
    if memory != spec['memory_gib'] * 1024**3 or cpus != set(spec['cpus']):
        raise RuntimeError('The actual group memory or CPU set differs from the task contract')
    if os.getuid() != spec['uid']:
        raise RuntimeError('The resource-scoped payload must run as the registered ordinary user')
    return {'uid': os.getuid(), 'cgroup': str(root), 'cpu_max': [int(quota), int(period)],
            'memory_max': memory, 'cpuset': sorted(cpus),
            'cpu_affinity': sorted(os.sched_getaffinity(0))}


def prepare_partitions(spec, group):
    """Delegate only this task's cgroup; systemd still owns its lifetime/caps."""
    if not spec.get('partitions'):
        return {}
    root = Path(group['cgroup'])
    control = root / 'control'
    control.mkdir()
    (control / 'cgroup.procs').write_text(str(os.getpid()))
    (root / 'cgroup.subtree_control').write_text('+cpu +cpuset +memory')
    paths = {}
    for slot, part in enumerate(spec['partitions']):
        leaf = root / ('slot-' + str(slot))
        leaf.mkdir()
        (leaf / 'cpu.max').write_text(str(part['cpu_count'] * 100000) + ' 100000')
        (leaf / 'memory.max').write_text(str(part['memory_gib'] * 1024**3))
        (leaf / 'cpuset.cpus').write_text(','.join(str(x) for x in part['cpus']))
        paths[str(slot)] = str(leaf)
    return paths


def enter_partition(native):
    """Move the Host role before it starts any CLI or owned tool services."""
    paths = json.loads(os.environ.get('RSI_HOST_CPU_PARTITIONS', '{}'))
    if not paths:
        return None
    slot = str(native['cpu_slot'])
    root = Path(paths[slot])
    (root / 'cgroup.procs').write_text(str(os.getpid()))
    quota, period = (root / 'cpu.max').read_text().split()
    cpus = cpu_set((root / 'cpuset.cpus.effective').read_text())
    memory = int((root / 'memory.max').read_text())
    if int(quota) != native['threads'] * int(period) or memory != native['memory_gib'] * 1024**3:
        raise RuntimeError('Actual role partition differs from the native contract')
    if len(cpus) != native['threads']:
        raise RuntimeError('Actual role CPU set differs from the native contract')
    return {'slot': slot, 'cgroup': str(root), 'cpu_max': [int(quota), int(period)],
            'memory_max': memory, 'cpuset': sorted(cpus)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--inside', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--describe', action='store_true', help='Print the exact command without starting it')
    args = parser.parse_args(argv)
    spec = validate(json.loads(args.request.read_text()))
    if args.describe:
        print(json.dumps(command(spec, args.request)))
        return 0
    if args.inside:
        observed = observe(spec)
        partitions = prepare_partitions(spec, observed)
        if partitions:
            observed['partitions'] = partitions
            os.environ['RSI_HOST_CPU_PARTITIONS'] = json.dumps(partitions)
        if spec.get('receipt'):
            Path(spec['receipt']).write_text(json.dumps(observed, indent=2) + '\n')
        if spec.get('inherit_environment'):
            inherited = json.loads(sys.stdin.readline())
            for name in spec['inherit_environment']:
                os.environ[name] = inherited[name]
        os.execvpe(spec['command'][0], spec['command'], dict(os.environ))
    missing = [name for name in spec.get('inherit_environment', []) if name not in os.environ]
    if missing:
        raise ValueError('Load the registered caller environment variables before launch: ' + ', '.join(missing))
    inherited = {name: os.environ[name] for name in spec.get('inherit_environment', [])}
    payload = json.dumps(inherited)+'\n' if inherited else None
    return subprocess.run(command(spec, args.request), input=payload, text=True).returncode


if __name__ == '__main__':
    raise SystemExit(main())
