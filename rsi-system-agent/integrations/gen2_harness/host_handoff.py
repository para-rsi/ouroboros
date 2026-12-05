"""Choose and record another machine for a run on shared storage."""
from dataclasses import dataclass
import json
from math import ceil, floor, inf
from pathlib import Path
import subprocess
from urllib.request import ProxyHandler, build_opener

from integrations.gen2_ops._host import read_object, write_object

from .cluster_probe import COCKPIT, query_supervisor
from .gpu_switch import IDLE_MIB, MIN_FREE_MIB, GpuSwitch
from .presets import DISK4, current_host

HANDOFF_EXIT = 75
TARGET_BUSY_EXIT = 76


@dataclass(frozen=True)
class Site:
    hostname: str
    ip: str
    cuda: str
    python_env: Path = Path('/mnt/zt/local/runtimes/ml-py311')

    @property
    def cuda_root(self):
        return Path(f'/usr/local/cuda-{self.cuda}')

    @property
    def ssh(self):
        return ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=4', f'zengzhitao@{self.ip}']


SITES = {name: Site(name, f'172.28.4.{number}', cuda) for name, number, cuda in (
    ('gpu52', 52, '13.2'), ('gpu16', 16, '12.9'), ('gpu03', 3, '13.2'), ('gpu81', 81, '13.2'),
)}


def cockpit_probe(url):
    with build_opener(ProxyHandler({})).open(url, timeout=3) as response:
        payload = json.load(response)
    machines = payload.get('machines') if isinstance(payload, dict) else payload
    if not isinstance(machines, list):
        raise ValueError('Expected a cluster machine inventory')
    inventory = {}
    for row in machines:
        if not isinstance(row, dict):
            continue
        # Cockpit calls the machine serving this API "local" and reports its site name separately.
        host = next((name.lower() for name in (row.get('machine_id'), row.get('name'), row.get('hostname'))
                     if isinstance(name, str) and name.lower() in SITES), None)
        if host is None:
            continue
        gpus = row.get('gpus')
        if gpus is None:
            probe = row.get('last_probe')
            gpus = probe.get('gpus') if isinstance(probe, dict) and probe.get('status') == 'online' else None
        if isinstance(gpus, list):
            inventory[host] = list(_cockpit_gpus(gpus))
    return inventory


def _cockpit_gpus(gpus):
    for gpu in gpus:
        if not isinstance(gpu, dict) or type(gpu.get('index')) is not int:
            continue
        if 'used_mib' in gpu and 'free_mib' in gpu:
            yield gpu
            continue
        used, total = gpu.get('memory_used_mb'), gpu.get('memory_total_mb')
        if type(used) in (int, float) and type(total) in (int, float) and 0 <= used <= total < inf:
            yield dict(index=gpu['index'], model=gpu.get('name'), used_mib=ceil(used), free_mib=floor(total - used),
                       reserved=gpu.get('reserved', False))


def site_probe(source):
    """Read the other machines from the supervisor or an SSH-capable Host."""
    smi = ['nvidia-smi', '--query-gpu=index,name,memory.used,memory.free', '--format=csv,noheader,nounits']
    local = current_host()
    for name, site in SITES.items():
        if name == source:
            continue
        if name == local:
            if not (site.python_env / 'bin/python').is_file() or not site.cuda_root.is_dir():
                continue
            command = smi
        else:
            command = [*site.ssh, f'test -x {site.python_env}/bin/python && test -d {site.cuda_root} && ' + ' '.join(smi)]
        try:
            result = subprocess.check_output(command, text=True, timeout=5, stdin=subprocess.DEVNULL,
                                             stderr=subprocess.DEVNULL)
            yield name, [dict(index=int(index), model=model.strip(), used_mib=int(used), free_mib=int(free))
                         for index, model, used, free in (row.split(',') for row in result.splitlines())]
        except (ValueError, OSError, subprocess.SubprocessError):
            continue


class HostHandoff:
    def __init__(self, run_dir, hostname, gpu_index, *, probe=None, url=COCKPIT, shared_root=DISK4, supervised=False):
        self.root = Path(run_dir).resolve()
        self.path = self.root / 'host/HANDOFF_REQUEST.json'
        self.hostname, self.index = hostname, gpu_index
        self.probe = probe if probe is not None else lambda: self._probe(url, supervised)
        self.enabled = hostname in SITES and gpu_index is not None and self.root.is_relative_to(shared_root.resolve())
        self.pending = None

    def _probe(self, url, supervised):
        try:
            if cards := cockpit_probe(url):
                return cards
        except (OSError, ValueError):
            pass
        if supervised:
            return query_supervisor(self.root, self.hostname)
        return dict(site_probe(self.hostname))

    def request(self, reason):
        if self.pending is None and self.enabled:
            cards = self.probe()
            targets = []
            for name, site in SITES.items():
                if name == self.hostname:
                    continue
                gpu = GpuSwitch(None, name)
                reservations = gpu._reservations()
                if reservations is None:
                    continue
                for row in sorted(cards.get(name, ()), key=lambda row: row.get('index', -1)):
                    index, used, free = (row.get(key) for key in ('index', 'used_mib', 'free_mib'))
                    if (row.get('reserved') or not all(type(value) is int and value >= 0 for value in (index, used, free))
                            or used >= IDLE_MIB or free < MIN_FREE_MIB or any(
                                item.get('active') and item.get('host') == name and item.get('index') == index
                                for item in reservations)):
                        continue
                    targets.append(dict(target_host=name, target_gpu_index=index, gpu_model=row.get('model'),
                                        cuda=site.cuda))
            if targets:
                self.pending = {**targets[0], 'alternatives': targets[1:], 'reason': reason}
        if self.pending is None:
            return dict(status='no_free_gpu_in_cluster', available_free_gpus=[])
        return dict(status='handoff_scheduled', **{k: self.pending[k] for k in ('target_host', 'target_gpu_index')},
                    instruction='Checkpoint to shared /work and finish this response. /scratch stays on this host.')

    def write_request(self, session_id, source_gpu_index):
        if not self.pending:
            return None
        if not session_id:
            raise ValueError('Cluster handoff requires a persisted native session')
        request = {**self.pending, 'session_id': session_id, 'run_dir': str(self.root),
                   'source_host': self.hostname, 'source_gpu_index': source_gpu_index}
        write_object(self.path, request)
        return request

    def arrival(self, session_id, index):
        if not self.path.is_file():
            return None
        request = read_object(self.path, 'handoff request')
        if (request['target_host'], request['target_gpu_index'], request['session_id'], request['run_dir']) != (
                self.hostname, index, session_id, str(self.root)):
            raise ValueError('Launch does not match the pending handoff, GPU and session')
        return request


def handoff_notice(request):
    return (
        f"The Host switched from {request['source_host']} GPU {request['source_gpu_index']} to "
        f"{request['target_host']} GPU {request['target_gpu_index']} ({request.get('gpu_model') or 'GPU'}, "
        f"CUDA {request['cuda']}). Shared /work and the native session were preserved. "
        'Rebuild local /scratch caches as needed.'
    )
