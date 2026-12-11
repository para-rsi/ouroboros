#!/usr/bin/env python3
"""Manage the shared dynamic RSI GPU pool (policy hot-reload, status, and runtime bootstrap)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time

SCRIPT_PATH = Path(__file__).resolve()
_REPO_CANDIDATE = SCRIPT_PATH.parents[2] if len(SCRIPT_PATH.parents) >= 3 else Path('/')
DEFAULT_HOST_SOURCE = (
    _REPO_CANDIDATE
    if (_REPO_CANDIDATE / 'control/kaggle19-baseline-20261024/gpu_sched.py').is_file()
    else Path('/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host')
)
POOL_DIR = Path('/mnt/disk3/zengzhitao/rsi-gpu-pool')
DEFAULT_POLICY = Path(os.environ.get('RSI_GPU_POOL_POLICY') or str(POOL_DIR / 'pool-policy.json'))
DEFAULT_LEDGER = Path(os.environ.get('GPU_SCHED_STATE') or '/mnt/disk3/zengzhitao/rsi-global-gpu-sched.json')
DEFAULT_LEASES_DIR = Path(os.environ.get('RSI_GPU_LEASES_DIR') or '/mnt/disk3/zengzhitao/rsi-gpu-leases')

SHARED_BOOT_PYTHON = Path('/mnt/disk3/zengzhitao/gemma4-shared-assets/host-python312')
LEGACY_SHARED_NFS_RUNTIME = Path('/mnt/disk2/zengzhitao/data/unified-rsi-ml-mvp-20261015/model-backend-ab-20261106/runtime')
DEFAULT_LOCAL_ROOT = '/mnt/zt/local'
CST = timezone(timedelta(hours=8))


def _resolve_local_root() -> Path:
    raw = str(os.environ.get('RSI_LOCAL_ROOT') or DEFAULT_LOCAL_ROOT).strip() or DEFAULT_LOCAL_ROOT
    return Path(os.path.normpath('/' + raw.lstrip('/')))


def _resolve_host_endpoint(hp: dict) -> str:
    return str(hp.get('ssh') or hp.get('host') or hp.get('ssh_target') or '').strip()


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def _load_policy(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f'Policy file not found: {path}')
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or not isinstance(data.get('hosts'), dict):
        raise SystemExit(f'Invalid policy JSON (missing hosts map): {path}')
    return data


def _save_policy(path: Path, data: dict) -> None:
    data['updated_at'] = datetime.now(CST).isoformat(timespec='seconds')
    _atomic_write_json(path, data)


def _load_sched(host_source: Path, policy: dict, policy_path: Path, ledger_path: Path):
    sched_path = host_source / 'control/kaggle19-baseline-20261024/gpu_sched.py'
    if not sched_path.is_file():
        raise SystemExit(f'gpu_sched.py not found under {host_source}')
    remote_pools = {}
    for label, hp in policy.get('hosts', {}).items():
        if not isinstance(hp, dict):
            continue
        entry = {'indices': []}
        endpoint = _resolve_host_endpoint(hp)
        if endpoint:
            entry['host'] = endpoint
            entry['base'] = str(hp.get('base') or POOL_DIR)
        remote_pools[label] = entry
    env = {
        'RSI_GPU_REMOTE_POOLS': json.dumps(remote_pools),
        'RSI_GPU_SCAN_HOSTS': ','.join(policy.get('hosts', {}).keys()),
        'RSI_GPU_POOL_POLICY': str(policy_path),
        'GPU_SCHED_STATE': str(ledger_path),
    }
    old_env = {k: os.environ.get(k) for k in env}
    try:
        os.environ.update(env)
        spec = importlib.util.spec_from_file_location('rsi_pool_ctl_sched', sched_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _inspect_lease_locks(leases_dir: Path) -> list[dict]:
    """Strictly read-only inspection of per-card flock files under rsi-gpu-leases/ (zero disk writes)."""
    if not leases_dir.is_dir():
        return []
    rows = []
    for p in sorted(leases_dir.glob('*.lock')):
        try:
            st = p.stat()
        except OSError:
            continue
        held = False
        fd = None
        try:
            fd = os.open(str(p), os.O_RDONLY)
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                fcntl.flock(fd, fcntl.LOCK_UN)
            except BlockingIOError:
                held = True
        except OSError:
            held = False
        finally:
            if fd is not None:
                os.close(fd)
        rows.append({
            'file': p.name,
            'path': str(p),
            'size': st.st_size,
            'mtime_epoch': st.st_mtime,
            'mtime_iso': datetime.fromtimestamp(st.st_mtime, CST).isoformat(timespec='seconds'),
            'held_exclusive_flock': held,
        })
    return rows


def cmd_status(args: argparse.Namespace) -> int:
    policy = _load_policy(args.policy)
    sched = _load_sched(args.host_source, policy, args.policy, args.ledger)
    old_pol = os.environ.get('RSI_GPU_POOL_POLICY')
    try:
        os.environ['RSI_GPU_POOL_POLICY'] = str(args.policy)
        cards = [] if args.no_scan else sched.scan()
    finally:
        if old_pol is None:
            os.environ.pop('RSI_GPU_POOL_POLICY', None)
        else:
            os.environ['RSI_GPU_POOL_POLICY'] = old_pol
    state = sched._load()
    active_leases = [r for r in state.get('reservations', {}).values() if r.get('active')]
    waiters = list((state.get('waiters') or {}).values())
    lease_locks = _inspect_lease_locks(args.leases_dir)
    if args.json:
        print(json.dumps({
            'policy': policy,
            'ledger': str(args.ledger),
            'leases_dir': str(args.leases_dir),
            'host_source': str(args.host_source),
            'cards': cards,
            'active_leases': active_leases,
            'waiters': waiters,
            'lease_locks': lease_locks,
        }, indent=2, ensure_ascii=False))
        return 0

    print(f"Policy: {args.policy} (updated: {policy.get('updated_at', '?')})")
    print(f"Ledger: {args.ledger}")
    print(f"LeasesDir: {args.leases_dir} ({len(lease_locks)} lock file(s))")
    print(f"HostSource: {args.host_source}")
    print(f"Prefer: {', '.join(policy.get('prefer_hosts') or []) or '(default)'}")
    print()
    print('Host policy:')
    for label, hp in policy.get('hosts', {}).items():
        en = 'ENABLED ' if hp.get('enabled', True) else 'DISABLED'
        idx = hp.get('indices')
        exc = hp.get('exclude_indices') or []
        ep = _resolve_host_endpoint(hp) or '(local)'
        print(f"  {label:6s}  {en}  endpoint={ep}  indices={idx}  exclude={exc}")
    if not args.no_scan:
        print()
        print('Live cards in enabled pool:')
        for c in cards:
            if 'error' in c:
                print(f"  {c['host']:6s}  ERROR: {c['error']}")
                continue
            leased = [r for r in active_leases if sched._same_card(r, c['host'], c['index'], c.get('uuid'))]
            idle = sched._card_is_idle(c) and not leased
            tag = 'FREE-IDLE' if idle else ('LEASED   ' if leased else 'BUSY     ')
            lease_note = f" lease={leased[0]['job_id']}({leased[0].get('cid','')[:22]})" if leased else ''
            procs = len(c.get('processes') or [])
            print(
                f"  {c['host']}:{c['index']}  {tag}  "
                f"used={c['used_mib']:5d}M  free={c['free_mib']:5d}M  util={c['utilization_percent']:3d}%  "
                f"procs={procs}{lease_note}"
            )
    print()
    print(f"Active leases: {len(active_leases)} | Queued waiters: {len(waiters)} | Flock files: {len(lease_locks)}")
    now = time.time()
    for r in active_leases:
        rem = int(max(0, r.get('deadline_epoch', 0) - now))
        print(f"  LEASE  {r['job_id']}  {r['host']}:{r['index']}  {r['mib']}M  cid={r.get('cid')}  rem={rem}s")
    for w in sorted(waiters, key=lambda x: (x.get('queued_epoch', 0), x.get('job_id', ''))):
        waited = int(max(0, now - w.get('queued_epoch', now)))
        print(f"  WAIT   {w['job_id']}  mib={w['mib']}M  hosts={w.get('host') or w.get('hosts') or 'any'}  waited={waited}s")
    for lk in lease_locks:
        state_tag = 'HELD' if lk['held_exclusive_flock'] else 'idle'
        print(f"  FLOCK  {lk['file']}  state={state_tag}  mtime={lk['mtime_iso']}")
    return 0


def cmd_reap(args: argparse.Namespace) -> int:
    policy = _load_policy(args.policy)
    sched = _load_sched(args.host_source, policy, args.policy, args.ledger)
    with sched._locked():
        state = sched._load()
        before_r = sum(1 for r in state.get('reservations', {}).values() if r.get('active'))
        before_w = len(state.get('waiters') or {})
        sched._reap_finished(state)
        after_r = sum(1 for r in state.get('reservations', {}).values() if r.get('active'))
        after_w = len(state.get('waiters') or {})
    print(f'Reaped leases: {before_r - after_r} (active: {after_r}); reaped waiters: {before_w - after_w} (queued: {after_w})')
    return 0


def cmd_toggle_host(args: argparse.Namespace, enabled: bool) -> int:
    policy = _load_policy(args.policy)
    if args.host not in policy['hosts']:
        raise SystemExit(f'Unknown host in policy: {args.host}')
    policy['hosts'][args.host]['enabled'] = enabled
    _save_policy(args.policy, policy)
    print(f"{args.host}: enabled={enabled}")
    return 0


def cmd_exclude(args: argparse.Namespace) -> int:
    policy = _load_policy(args.policy)
    if args.host not in policy['hosts']:
        raise SystemExit(f'Unknown host in policy: {args.host}')
    hp = policy['hosts'][args.host]
    cur = set(hp.get('exclude_indices') or [])
    cur.update(args.indices)
    hp['exclude_indices'] = sorted(cur)
    _save_policy(args.policy, policy)
    print(f"{args.host}: exclude_indices={hp['exclude_indices']}")
    return 0


def cmd_include(args: argparse.Namespace) -> int:
    policy = _load_policy(args.policy)
    if args.host not in policy['hosts']:
        raise SystemExit(f'Unknown host in policy: {args.host}')
    hp = policy['hosts'][args.host]
    cur = set(hp.get('exclude_indices') or [])
    cur.difference_update(args.indices)
    hp['exclude_indices'] = sorted(cur)
    if 'indices' in hp and hp['indices'] is not None:
        inc = set(hp['indices'])
        inc.update(args.indices)
        hp['indices'] = sorted(inc)
    _save_policy(args.policy, policy)
    print(f"{args.host}: indices={hp.get('indices')} exclude_indices={hp['exclude_indices']}")
    return 0


def cmd_set_indices(args: argparse.Namespace) -> int:
    policy = _load_policy(args.policy)
    if args.host not in policy['hosts']:
        raise SystemExit(f'Unknown host in policy: {args.host}')
    policy['hosts'][args.host]['indices'] = sorted(set(args.indices))
    _save_policy(args.policy, policy)
    print(f"{args.host}: indices={policy['hosts'][args.host]['indices']}")
    return 0


def cmd_set_prefer(args: argparse.Namespace) -> int:
    policy = _load_policy(args.policy)
    unknown = [h for h in args.hosts if h not in policy['hosts']]
    if unknown:
        raise SystemExit(f'Unknown hosts in policy: {unknown}')
    policy['prefer_hosts'] = list(args.hosts)
    _save_policy(args.policy, policy)
    print(f"prefer_hosts={policy['prefer_hosts']}")
    return 0


def build_default_mounts(*, local_root: Path | None = None, legacy_fallback: bool = False) -> list:
    lr = local_root or _resolve_local_root()
    runtimes_dir = lr / 'runtimes'
    wrapper = runtimes_dir / 'bin' / 'ml-py311-python'
    if not legacy_fallback:
        return [
            str(runtimes_dir),
            {'source': str(wrapper), 'target': '/opt/rsi/python'},
            {'source': str(wrapper), 'target': '/opt/rsi/python3'},
        ]
    return [
        str(SHARED_BOOT_PYTHON),
        {'source': str(LEGACY_SHARED_NFS_RUNTIME / 'python'), 'target': str(LEGACY_SHARED_NFS_RUNTIME / 'python'), 'optional': True},
        {'source': str(LEGACY_SHARED_NFS_RUNTIME / 'site-packages'), 'target': str(LEGACY_SHARED_NFS_RUNTIME / 'site-packages'), 'optional': True},
        {'source': str(LEGACY_SHARED_NFS_RUNTIME / 'deps'), 'target': str(LEGACY_SHARED_NFS_RUNTIME / 'deps'), 'optional': True},
        {'source': str(LEGACY_SHARED_NFS_RUNTIME / 'extra-deps'), 'target': str(LEGACY_SHARED_NFS_RUNTIME / 'extra-deps'), 'optional': True},
        {'source': '/mnt/disk3/zengzhitao/rsi-competition-20261126/gpu03-wave-20261128/shared-runtime/enveda-gpu03-python', 'target': '/opt/rsi/python'},
        {'source': '/mnt/disk3/zengzhitao/rsi-competition-20261126/gpu03-wave-20261128/shared-runtime/enveda-gpu03-python', 'target': '/opt/rsi/python3'},
    ]


def cmd_init_runtime(args: argparse.Namespace) -> int:
    policy = _load_policy(args.policy)
    rt = Path(args.runtime_dir).resolve()
    rt.mkdir(parents=True, exist_ok=True)
    (rt / 'workspaces').mkdir(exist_ok=True)
    (rt / 'data').mkdir(exist_ok=True)
    for name in ('gpu52_job.py', 'namespace.py'):
        src = args.host_source / 'remote-runtime' / name
        if not src.is_file():
            raise SystemExit(f'Missing {src}')
        shutil.copyfile(src, rt / name)
    py_link = rt / 'python'
    target_py = Path(args.boot_python)
    if not (target_py / 'bin' / 'python3.12').is_file():
        raise SystemExit(f'Boot Python missing python3.12 under {target_py}')
    if py_link.is_symlink() or py_link.exists():
        if py_link.resolve() != target_py.resolve():
            py_link.unlink()
            py_link.symlink_to(target_py)
    else:
        py_link.symlink_to(target_py)

    mounts = build_default_mounts(legacy_fallback=bool(args.legacy_fallback))
    for extra in args.extra_mount or []:
        if extra not in mounts:
            mounts.append(extra)
    _atomic_write_json(rt / 'mounts.json', mounts)

    hosts = args.hosts or list(policy.get('prefer_hosts') or policy['hosts'].keys())
    remote_pools = {}
    for h in hosts:
        hp = policy['hosts'].get(h, {})
        entry = {
            'base': str(rt),
            'local_base': str(rt),
            'shared_workspace': True,
            'indices': [],
            'python_bin': '/opt/rsi',
        }
        ep = _resolve_host_endpoint(hp)
        if ep:
            entry['host'] = ep
        remote_pools[h] = entry

    env_snippet = {
        'GPU_SCHED_STATE': str(args.ledger),
        'RSI_GPU_POOL_POLICY': str(args.policy),
        'RSI_GPU_SCAN_HOSTS': ','.join(hosts),
        'RSI_GPU_REMOTE_POOLS': json.dumps(remote_pools),
        'RSI_GPU_SHARED_WORKSPACE': '1',
        'RSI_REMOTE_BASE': str(rt),
        'RSI_REMOTE_LOCAL_BASE': str(rt),
        'RSI_GPU_EVIDENCE_ROOT': str(rt.parent / 'gpu-evidence'),
    }
    print(f'Initialized cross-host NFS gpu-runtime at: {rt}')
    print('\n--- SERVICE_ENV.json GPU block ---')
    print(json.dumps(env_snippet, indent=2, ensure_ascii=False))
    print('\n--- CONFIG.json mcp.binding GPU hosts ---')
    print(json.dumps({'gpu_hosts': hosts, 'gpu_avoid_shared': True}, indent=2, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Dynamic RSI GPU pool controller')
    ap.add_argument('--policy', type=Path, default=DEFAULT_POLICY)
    ap.add_argument('--ledger', type=Path, default=DEFAULT_LEDGER)
    ap.add_argument('--leases-dir', type=Path, default=DEFAULT_LEASES_DIR)
    ap.add_argument('--host-source', type=Path, default=DEFAULT_HOST_SOURCE)
    sub = ap.add_subparsers(dest='cmd', required=True)

    p_st = sub.add_parser('status', help='Show live GPU cards, policy, active leases, flock files, and FIFO waiters')
    p_st.add_argument('--json', action='store_true')
    p_st.add_argument('--no-scan', action='store_true', help='Skip live nvidia-smi SSH probes and read ledger/policy/leases only')

    sub.add_parser('reap', help='Reap dead leases and stale waiters in shared ledger')

    p_en = sub.add_parser('enable-host', help='Enable a host in pool-policy.json (live hot-reload)')
    p_en.add_argument('host')

    p_dis = sub.add_parser('disable-host', help='Disable a host in pool-policy.json (live hot-reload)')
    p_dis.add_argument('host')

    p_exc = sub.add_parser('exclude', help='Exclude card index(es) on a host (live hot-reload)')
    p_exc.add_argument('host')
    p_exc.add_argument('indices', type=int, nargs='+')

    p_inc = sub.add_parser('include', help='Re-include card index(es) on a host (live hot-reload)')
    p_inc.add_argument('host')
    p_inc.add_argument('indices', type=int, nargs='+')

    p_set = sub.add_parser('set-indices', help='Replace allowed indices list on a host (live hot-reload)')
    p_set.add_argument('host')
    p_set.add_argument('indices', type=int, nargs='*')

    p_pref = sub.add_parser('set-prefer', help='Set host tie-break priority order (live hot-reload)')
    p_pref.add_argument('hosts', nargs='+')

    p_init = sub.add_parser('init-runtime', help='Bootstrap a unified cross-host NFS gpu-runtime directory')
    p_init.add_argument('runtime_dir', type=Path)
    p_init.add_argument('--hosts', nargs='+', help='Subset/order of hosts to include (default: policy hosts)')
    p_init.add_argument('--extra-mount', action='append', default=[], help='Additional NFS read-only mount path(s)')
    p_init.add_argument('--boot-python', type=Path, default=SHARED_BOOT_PYTHON, help='Shared boot Python 3.12 directory')
    p_init.add_argument('--legacy-fallback', action='store_true', help='Use legacy NFS runtime mounts instead of /mnt/zt/local/runtimes')

    args = ap.parse_args(argv)
    if args.cmd == 'status':
        return cmd_status(args)
    if args.cmd == 'reap':
        return cmd_reap(args)
    if args.cmd == 'enable-host':
        return cmd_toggle_host(args, True)
    if args.cmd == 'disable-host':
        return cmd_toggle_host(args, False)
    if args.cmd == 'exclude':
        return cmd_exclude(args)
    if args.cmd == 'include':
        return cmd_include(args)
    if args.cmd == 'set-indices':
        return cmd_set_indices(args)
    if args.cmd == 'set-prefer':
        return cmd_set_prefer(args)
    if args.cmd == 'init-runtime':
        return cmd_init_runtime(args)
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
