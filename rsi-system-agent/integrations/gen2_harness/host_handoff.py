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
    gpu_model: str = 'NVIDIA A100-SXM4-80GB'
    gpu_count: int = 8
    vram_gib: int = 80
    vram_tier: str = '80g'
    shared_cuda_root: Path = DISK4 / 'runtimes/gen2-cuda-12.9-devel'

    @property
    def cuda_root(self):
        return Path(f'/usr/local/cuda-{self.cuda}')

    @property
    def ssh(self):
        return ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=4', f'zengzhitao@{self.ip}']


# Default priority preserves H100 (gpu52) -> A100 (gpu16/gpu03/gpu81) before 24G RTX 3090 (gpu224).
SITES = {
    'gpu52': Site('gpu52', '172.28.4.52', '13.2', gpu_model='NVIDIA H100', gpu_count=6, vram_gib=80, vram_tier='80g'),
    'gpu16': Site('gpu16', '172.28.4.16', '12.9', gpu_model='NVIDIA A100-SXM4-80GB', gpu_count=7, vram_gib=80, vram_tier='80g'),
    'gpu03': Site('gpu03', '172.28.4.3', '13.2', gpu_model='NVIDIA A100-SXM4-80GB', gpu_count=8, vram_gib=80, vram_tier='80g'),
    'gpu81': Site('gpu81', '172.28.4.81', '13.2', gpu_model='NVIDIA A100-SXM4-80GB', gpu_count=8, vram_gib=80, vram_tier='80g'),
    'gpu224': Site('gpu224', '172.27.128.224', '12.4', gpu_model='NVIDIA GeForce RTX 3090', gpu_count=6, vram_gib=24, vram_tier='24g'),
}
DEFAULT_WORKER_ORDER = ('gpu52', 'gpu81', 'gpu16', 'gpu03', 'gpu224')


def site_matches_gpu_contract(site, *, min_free_gib=0, gpu_model_allowlist=(), gpu_count=1):
    """Return True if the static site tier/model/count can satisfy the requested GPU contract."""
    if min_free_gib and site.vram_gib < float(min_free_gib):
        return False
    if gpu_count and site.gpu_count < int(gpu_count):
        return False
    if gpu_model_allowlist and not any(
        model.casefold() in site.gpu_model.casefold() for model in gpu_model_allowlist
    ):
        return False
    return True


def select_worker_sites(*, min_free_gib=0, gpu_model_allowlist=(), gpu_count=1,
                        preferred_order=DEFAULT_WORKER_ORDER):
    """List registered sites eligible for a GPU contract in default H100 -> A100 -> 24G order."""
    ordered = []
    seen = set()
    for name in (*preferred_order, *SITES):
        if name in seen or name not in SITES:
            continue
        seen.add(name)
        site = SITES[name]
        if site_matches_gpu_contract(site, min_free_gib=min_free_gib,
                                     gpu_model_allowlist=gpu_model_allowlist, gpu_count=gpu_count):
            ordered.append(site)
    return ordered


def choose_worker_site(inventory, *, min_free_gib=16, gpu_count=1, gpu_model_allowlist=(),
                       reservations=(), preferred_order=DEFAULT_WORKER_ORDER, gpu=True):
    """Pick the highest-priority eligible worker with enough idle unreserved GPUs (or online for CPU)."""
    candidates = select_worker_sites(
        min_free_gib=min_free_gib if gpu else 0,
        gpu_model_allowlist=gpu_model_allowlist if gpu else (),
        gpu_count=gpu_count if gpu else 0,
        preferred_order=preferred_order,
    )
    if not gpu:
        for site in candidates:
            if site.hostname in inventory:
                return site.hostname
        return candidates[0].hostname if candidates else None

    min_mib = int(float(min_free_gib) * 1024)
    for site in candidates:
        rows = inventory.get(site.hostname, ())
        free_cards = []
        for row in sorted(rows, key=lambda r: r.get('index', -1)):
            index, used, free = (row.get(key) for key in ('index', 'used_mib', 'free_mib'))
            model = str(row.get('model') or site.gpu_model)
            if (row.get('reserved') or not all(type(value) is int and value >= 0 for value in (index, used, free))
                    or used >= IDLE_MIB or free < min_mib):
                continue
            if gpu_model_allowlist and not any(m.casefold() in model.casefold() for m in gpu_model_allowlist):
                continue
            if any(
                (item['active'] if 'active' in item else bool(item.get('slot_id') or item.get('status') in ('active', 'cleanup_unverified')))
                and str(item.get('host') or '').lower() == site.hostname.lower()
                and (item.get('index') == index or item.get('gpu_index') == index)
                for item in reservations
            ):
                continue
            free_cards.append(index)
        if len(free_cards) >= gpu_count:
            return site.hostname
    return None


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
            if not (site.python_env / 'bin/python').is_file() or not (site.cuda_root.is_dir() or site.shared_cuda_root.is_dir()):
                continue
            command = smi
        else:
            cuda_check = f'(test -d {site.cuda_root} || test -d {site.shared_cuda_root})'
            command = [*site.ssh, f'test -x {site.python_env}/bin/python && {cuda_check} && ' + ' '.join(smi)]
        try:
            result = subprocess.check_output(command, text=True, timeout=5, stdin=subprocess.DEVNULL,
                                             stderr=subprocess.DEVNULL)
            yield name, [dict(index=int(index), model=model.strip(), used_mib=int(used), free_mib=int(free))
                         for index, model, used, free in (row.split(',') for row in result.splitlines())]
        except (ValueError, OSError, subprocess.SubprocessError):
            continue


class HostHandoff:
    def __init__(self, run_dir, hostname, gpu_index, *, probe=None, url=COCKPIT, shared_root=DISK4, supervised=False,
                 min_free_gib=None, gpu_model_allowlist=()):
        self.root = Path(run_dir).resolve()
        self.path = self.root / 'host/HANDOFF_REQUEST.json'
        self.hostname, self.index = hostname, gpu_index
        self.probe = probe if probe is not None else lambda: self._probe(url, supervised)
        self.enabled = hostname in SITES and gpu_index is not None and self.root.is_relative_to(shared_root.resolve())
        self.min_free_gib = min_free_gib
        self.gpu_model_allowlist = tuple(gpu_model_allowlist)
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
            source_vram = SITES[self.hostname].vram_gib
            required_tier_gib = self.min_free_gib if self.min_free_gib is not None else source_vram
            for name, site in SITES.items():
                if name == self.hostname:
                    continue
                if not site_matches_gpu_contract(site, min_free_gib=required_tier_gib,
                                                 gpu_model_allowlist=self.gpu_model_allowlist):
                    continue
                gpu = GpuSwitch(None, name)
                reservations = gpu._reservations()
                if reservations is None:
                    continue
                required_free_mib = (
                    int(float(self.min_free_gib) * 1024)
                    if self.min_free_gib is not None
                    else min(MIN_FREE_MIB, max(0, site.vram_gib * 1024 - IDLE_MIB))
                )
                for row in sorted(cards.get(name, ()), key=lambda row: row.get('index', -1)):
                    index, used, free = (row.get(key) for key in ('index', 'used_mib', 'free_mib'))
                    model = str(row.get('model') or site.gpu_model)
                    if (row.get('reserved') or not all(type(value) is int and value >= 0 for value in (index, used, free))
                            or used >= IDLE_MIB or free < required_free_mib
                            or (self.gpu_model_allowlist and not any(
                                m.casefold() in model.casefold() for m in self.gpu_model_allowlist))
                            or any(
                                (item['active'] if 'active' in item else bool(item.get('slot_id') or item.get('status') in ('active', 'cleanup_unverified')))
                                and str(item.get('host') or '').lower() == name.lower()
                                and (item.get('index') == index or item.get('gpu_index') == index)
                                for item in reservations)):
                        continue
                    targets.append(dict(target_host=name, target_gpu_index=index, gpu_model=row.get('model'),
                                        cuda=site.cuda, vram_tier=site.vram_tier))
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
