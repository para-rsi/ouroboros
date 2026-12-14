"""Worker site registry (re-exported from gen2_thin._gpu) and cluster GPU probing helpers."""
import json
from math import ceil, floor, inf
import subprocess
from urllib.request import ProxyHandler, build_opener

from integrations.gen2_thin._gpu import (
    DEFAULT_WORKER_ORDER,
    IDLE_MIB,
    SITES,
    Site,
    select_worker_sites,
    site_matches_gpu_contract,
)

from .presets import current_host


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
