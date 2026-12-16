"""Host resource limits and per-run scratch directory."""
from contextlib import contextmanager
from math import ceil, isfinite
import os, shutil
from pathlib import Path
from tempfile import TemporaryDirectory
class ResourceLimits:
    def __init__(self, root_gib=2, root_inodes=65_536, shm_gib=1, memory_gib=16, cpu_cores=4):
        self.root_gib, self.root_inodes, self.shm_gib, self.memory_gib, self.cpu_cores = root_gib, root_inodes, shm_gib, memory_gib, cpu_cores
        if any(type(v) is not int or v <= 0 for v in vars(self).values()) or root_gib + shm_gib >= memory_gib:
            raise ValueError('invalid sandbox resource limits')
def _scope_limits(lim):
    return False, False
def limited_command(argv, limits, timeout, gpu_index=None):
    mem, avail = limits.memory_gib * 1024**3, sorted(os.sched_getaffinity(0))
    off = ((gpu_index or 0) % max(1, len(avail) // limits.cpu_cores)) * limits.cpu_cores
    cpus = avail[off:off + limits.cpu_cores]
    cpu_s = max(1, ceil(timeout * len(cpus))) if isfinite(timeout) else 3600
    cmd = ['/usr/bin/taskset', '-c', ','.join(map(str, cpus)), '/usr/bin/prlimit', f'--as={mem}', f'--cpu={cpu_s}', '--', *argv]
    return cmd, dict(strategy='taskset-prlimit', address_space_bytes_per_process=mem,
                     cpu_affinity=cpus, cpu_affinity_locked=True, cpu_seconds_per_process=cpu_s)
@contextmanager
def run_scratch(run_id, local=Path('/mnt/zt/local'), fallback=Path('/tmp')):
    path = local / 'gen2-scratch' / run_id
    try:
        path.parent.mkdir(mode=0o700, exist_ok=True)
        path.mkdir(mode=0o700)
    except OSError:
        with TemporaryDirectory(prefix=f'gen2-scratch-{run_id}-', dir=fallback) as folder:
            yield Path(folder)
        return
    try:
        yield path
    finally:
        shutil.rmtree(path)
