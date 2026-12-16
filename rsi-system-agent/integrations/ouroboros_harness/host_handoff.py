"""Worker site registry and cluster GPU probing helpers."""
import json, subprocess
from math import ceil, floor, inf
from urllib.request import ProxyHandler, build_opener
from integrations.ouroboros_core._gpu import DEFAULT_WORKER_ORDER, IDLE_MIB, SITES, Site, select_worker_sites, site_matches_gpu_contract
from .presets import current_host
def choose_worker_site(inventory, *, min_free_gib=16, gpu_count=1, gpu_model_allowlist=(), reservations=(), preferred_order=DEFAULT_WORKER_ORDER, gpu=True):
    cands = select_worker_sites(min_free_gib=min_free_gib if gpu else 0, gpu_model_allowlist=gpu_model_allowlist if gpu else (),
                                gpu_count=gpu_count if gpu else 0, preferred_order=preferred_order)
    if not gpu:
        return next((s.hostname for s in cands if s.hostname in inventory), cands[0].hostname if cands else None)
    min_mib = int(float(min_free_gib) * 1024)
    res = {(str(it.get('host') or '').lower(), it.get('index', it.get('gpu_index'))) for it in reservations
           if (it['active'] if 'active' in it else bool(it.get('slot_id') or it.get('status') in ('active', 'cleanup_unverified')))}
    for s in cands:
        hl, free = s.hostname.lower(), 0
        for r in sorted(inventory.get(s.hostname, ()), key=lambda x: x.get('index', -1)):
            idx, used, fm, model = r.get('index'), r.get('used_mib'), r.get('free_mib'), str(r.get('model') or s.gpu_model)
            if (not r.get('reserved') and all(type(v) is int and v >= 0 for v in (idx, used, fm))
                    and used < IDLE_MIB and fm >= min_mib and (hl, idx) not in res
                    and (not gpu_model_allowlist or any(m.casefold() in model.casefold() for m in gpu_model_allowlist))):
                free += 1
        if free >= gpu_count:
            return s.hostname
    return None
def cockpit_probe(url):
    with build_opener(ProxyHandler({})).open(url, timeout=3) as resp:
        payload = json.load(resp)
    machines = payload.get('machines') if isinstance(payload, dict) else payload
    if not isinstance(machines, list):
        raise ValueError('Expected a cluster machine inventory')
    inv = {}
    for row in (r for r in machines if isinstance(r, dict)):
        host = next((n.lower() for n in (row.get('machine_id'), row.get('name'), row.get('hostname')) if isinstance(n, str) and n.lower() in SITES), None)
        probe = row.get('last_probe')
        gpus = row.get('gpus') if row.get('gpus') is not None else (probe.get('gpus') if isinstance(probe, dict) and probe.get('status') == 'online' else None)
        if host and isinstance(gpus, list):
            inv[host] = [
                g if ('used_mib' in g and 'free_mib' in g) else
                dict(index=g['index'], model=g.get('name'), used_mib=ceil(g['memory_used_mb']),
                     free_mib=floor(g['memory_total_mb'] - g['memory_used_mb']), reserved=g.get('reserved', False))
                for g in gpus if isinstance(g, dict) and type(g.get('index')) is int and (
                    ('used_mib' in g and 'free_mib' in g) or (
                        type(g.get('memory_used_mb')) in (int, float) and type(g.get('memory_total_mb')) in (int, float)
                        and 0 <= g['memory_used_mb'] <= g['memory_total_mb'] < inf))
            ]
    return inv
def site_probe(source):
    smi, local = ['nvidia-smi', '--query-gpu=index,name,memory.used,memory.free', '--format=csv,noheader,nounits'], current_host()
    for name, s in SITES.items():
        if name == source or (name == local and (not (s.python_env / 'bin/python').is_file() or not (s.cuda_root.is_dir() or s.shared_cuda_root.is_dir()))):
            continue
        cmd = smi if name == local else [*s.ssh, f'test -x {s.python_env}/bin/python && (test -d {s.cuda_root} || test -d {s.shared_cuda_root}) && ' + ' '.join(smi)]
        try:
            out = subprocess.check_output(cmd, text=True, timeout=5, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            yield name, [dict(index=int(i), model=m.strip(), used_mib=int(u), free_mib=int(f)) for i, m, u, f in (r.split(',') for r in out.splitlines())]
        except (ValueError, OSError, subprocess.SubprocessError):
            continue
