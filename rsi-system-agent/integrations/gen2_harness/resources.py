"""Apply and report the Host resource policy for a local child process."""
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, isfinite
import os
from pathlib import Path
import shutil
import subprocess
from contextlib import contextmanager
from tempfile import TemporaryDirectory


@dataclass(frozen=True)
class ResourceLimits:
    root_gib: int = 2
    root_inodes: int = 65_536
    shm_gib: int = 1
    memory_gib: int = 16
    cpu_cores: int = 4

    def __post_init__(self):
        if any(type(value) is not int or value <= 0 for value in vars(self).values()):
            raise ValueError('sandbox resource limits must be positive integers')
        if self.root_gib + self.shm_gib >= self.memory_gib:
            raise ValueError('memory limit must leave room beyond the sandbox tmpfs mounts')


def _scope(limits):
    return ['/usr/bin/systemd-run', '--user', '--scope', '--quiet',
            '-p', f'MemoryMax={limits.memory_gib}G', '-p', f'CPUQuota={100 * limits.cpu_cores}%', '--']


@lru_cache(maxsize=16)
def _scope_limits(limits):
    try:
        result = subprocess.run(
            [*_scope(limits), '/bin/sh', '-ec',
             'IFS=: read -r version controllers group </proc/self/cgroup; test "$version" = 0; '
             'cat "/sys/fs/cgroup$group/memory.max"; '
             'if test -r "/sys/fs/cgroup$group/cpu.max"; then cat "/sys/fs/cgroup$group/cpu.max"; fi'],
            check=True, capture_output=True, text=True, timeout=4,
        )
        memory, *cpu = result.stdout.split()
    except (OSError, ValueError, subprocess.SubprocessError):
        return False, False
    memory_ok = memory == str(limits.memory_gib * 1024**3)
    cpu_ok = len(cpu) == 2 and cpu[0].isdigit() and int(cpu[0]) == limits.cpu_cores * int(cpu[1])
    return memory_ok, cpu_ok


def limited_command(argv, limits, timeout, gpu_index: int | None = None):
    memory = limits.memory_gib * 1024**3
    scope_memory, scope_cpu = _scope_limits(limits)
    if scope_memory and scope_cpu and gpu_index is None:
        return [*_scope(limits), *argv], dict(strategy='systemd-user-scope', memory_max_bytes=memory,
                                            cpu_quota_percent=100 * limits.cpu_cores)
    available = sorted(os.sched_getaffinity(0))
    lanes = max(1, len(available) // limits.cpu_cores)
    offset = ((gpu_index or 0) % lanes) * limits.cpu_cores
    cpus = available[offset:offset + limits.cpu_cores]
    affinity = ['/usr/bin/taskset', '-c', ','.join(map(str, cpus))]
    if scope_memory:
        return [*_scope(limits), *affinity, *argv], dict(strategy='systemd-user-scope+taskset',
                                                        memory_max_bytes=memory, cpu_affinity=cpus,
                                                        cpu_affinity_locked=True)
    cpu_seconds = max(1, ceil(timeout * len(cpus))) if isfinite(timeout) else 3600
    return [*affinity, '/usr/bin/prlimit',
            f'--as={memory}', f'--cpu={cpu_seconds}', '--', *argv], dict(
                strategy='taskset-prlimit', address_space_bytes_per_process=memory,
                cpu_affinity=cpus, cpu_affinity_locked=True, cpu_seconds_per_process=cpu_seconds)


@contextmanager
def run_scratch(run_id, local=Path('/mnt/zt/local'), fallback=Path('/tmp')):
    preferred = local / 'gen2-scratch'
    path = preferred / run_id
    try:
        # Do not create the mount itself if this host lacks local NVMe.
        preferred.mkdir(mode=0o700, exist_ok=True)
        path.mkdir(mode=0o700)
    except OSError:
        with TemporaryDirectory(prefix=f'gen2-scratch-{run_id}-', dir=fallback) as folder:
            yield Path(folder)
    else:
        try:
            yield path
        finally:
            shutil.rmtree(path)
