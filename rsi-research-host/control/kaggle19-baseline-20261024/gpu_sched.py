#!/usr/bin/env python3
"""Bounded jobs on explicitly registered GPU hosts; reuse the existing leases."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
STATE = Path(os.environ.get('GPU_SCHED_STATE', ROOT / 'control/kaggle19-baseline-20261024/gpu_sched.json'))
LOCK = STATE.with_suffix('.lock')
EVIDENCE_ROOT = Path(os.environ.get('RSI_GPU_EVIDENCE_ROOT', ROOT / 'campaigns/gpu-pool-jobs-20261026'))
GPU52 = os.environ.get('RSI_GPU_REMOTE_HOST', '')
LOCAL_BASE = Path(os.environ.get('RSI_REMOTE_LOCAL_BASE', str(ROOT / 'var/remote-runtime')))
GPU52_BASE = os.environ.get('RSI_REMOTE_BASE', str(LOCAL_BASE))
CUDA_PYTHON = os.environ.get('RSI_CUDA_PYTHON', sys.executable)
REMOTE_LABEL = os.environ.get('RSI_GPU_REMOTE_LABEL', 'gpu52')
SCAN_HOSTS = tuple(os.environ.get('RSI_GPU_SCAN_HOSTS', 'gpu16,gpu52').split(','))
ALLOWED_INDICES = {int(i) for i in os.environ.get('RSI_GPU_ALLOWED_INDICES', '').split(',') if i}
SHARED_WORKSPACE = os.environ.get('RSI_GPU_SHARED_WORKSPACE') == '1'
LOGIN_USER = os.environ.get('RSI_GPU_LOGIN_USER', '')
REMOTE_POOLS = json.loads(os.environ.get('RSI_GPU_REMOTE_POOLS', '{}'))
POOL_POLICY = os.environ.get('RSI_GPU_POOL_POLICY', '').strip()
if REMOTE_POOLS and 'RSI_GPU_SCAN_HOSTS' not in os.environ:
    SCAN_HOSTS = tuple(REMOTE_POOLS)
SAFETY_MARGIN_MIB = 2048
IDLE_VRAM_THRESHOLD_MIB = 512
WAITER_STALE_SECONDS = 30.0
DEFAULT_LOCAL_ROOT = '/mnt/zt/local'


def _mountinfo_mod():
    src_dir = str(ROOT / 'src')
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from rsi_ml import mountinfo
    return mountinfo


def _resolve_local_root(env=None):
    return _mountinfo_mod().resolve_local_root(env)


def _validate_anchor_path(path, *, is_remote=False, host_label=None, mountinfo_path='/proc/self/mountinfo', check_access=True, local_root=None):
    """Fail-closed /proc/self/mountinfo + accessibility check for /mnt storage anchors."""
    p_str = str(path)
    if not p_str.startswith('/mnt/'):
        return None
    mi = _mountinfo_mod()
    return mi.validate_path_anchor(
        p_str,
        is_remote=is_remote,
        host_label=host_label,
        mountinfo_path=mountinfo_path,
        check_access=check_access,
        local_root=local_root,
    )


def _normalize_deployment_endpoint(cfg):
    if not isinstance(cfg, dict):
        return cfg
    endpoint = str(cfg.get('ssh') or cfg.get('host') or cfg.get('ssh_target') or '').strip()
    if endpoint and cfg.get('host') != endpoint:
        return {**cfg, 'host': endpoint}
    return cfg


def _policy_path():
    if POOL_POLICY:
        return str(POOL_POLICY).strip()
    return os.environ.get('RSI_GPU_POOL_POLICY', '').strip()


def _load_pool_policy():
    path_str = _policy_path()
    if not path_str:
        return None
    try:
        data = json.loads(Path(path_str).read_text())
        if not isinstance(data, dict) or not isinstance(data.get('hosts'), dict):
            return {'_error': 'MalformedPoolPolicy'}
        return data
    except (OSError, ValueError, TypeError) as error:
        return {'_error': type(error).__name__}


def _host_policy_filter(host, policy):
    """Return (enabled, allowed_set_or_None, excluded_set) for one host."""
    if host in REMOTE_POOLS:
        raw = REMOTE_POOLS[host].get('indices')
        exp_allowed = {int(i) for i in raw} if raw else None
    else:
        exp_allowed = set(ALLOWED_INDICES) if ALLOWED_INDICES else None
    if policy is None:
        return True, exp_allowed, set()
    if '_error' in policy:
        return False, set(), set()
    hp = policy['hosts'].get(host)
    if not isinstance(hp, dict) or not hp.get('enabled', True):
        return False, set(), set()
    pol_exc = {int(i) for i in (hp.get('exclude_indices') or [])}
    if 'indices' in hp and hp['indices'] is not None:
        pol_inc = {int(i) for i in hp['indices']}
    else:
        pol_inc = None
    if exp_allowed is not None and pol_inc is not None:
        allowed = (exp_allowed & pol_inc) - pol_exc
    elif pol_inc is not None:
        allowed = pol_inc - pol_exc
    elif exp_allowed is not None:
        allowed = exp_allowed - pol_exc
    else:
        allowed = None
    if allowed is not None and not allowed:
        return False, set(), pol_exc
    return True, allowed, pol_exc


def _same_card(reservation, host, index, card_uuid=None):
    r_uuid = reservation.get('uuid')
    if r_uuid and card_uuid:
        return r_uuid == card_uuid
    return (reservation.get('host'), reservation.get('index')) == (host, index)


def _card_is_idle(card):
    return (not card.get('processes')
            and card.get('utilization_percent', 0) == 0
            and card.get('used_mib', 0) < IDLE_VRAM_THRESHOLD_MIB)


def _host_priority(card_host, prefer_hosts):
    if not prefer_hosts:
        return 0
    if card_host in prefer_hosts:
        return -prefer_hosts.index(card_host)
    return -(len(prefer_hosts) + 1)

def deployment(label, reservation=None):
    base_dep = (reservation or {}).get('remote_deployment') or REMOTE_POOLS.get(label)
    if base_dep:
        return _normalize_deployment_endpoint(base_dep)
    policy = _load_pool_policy()
    if isinstance(policy, dict) and '_error' not in policy:
        hp = policy.get('hosts', {}).get(label)
        if isinstance(hp, dict):
            endpoint = str(hp.get('ssh') or hp.get('host') or hp.get('ssh_target') or '').strip()
            if endpoint:
                return {
                    'host': endpoint,
                    'base': str(hp.get('base') or GPU52_BASE),
                    'login_user': str(hp.get('login_user') or LOGIN_USER),
                    'shared_workspace': bool(hp.get('shared_workspace', SHARED_WORKSPACE)),
                    'local_base': str(hp.get('local_base') or hp.get('base') or LOCAL_BASE),
                }
    return {
        'host':GPU52,'base':GPU52_BASE,'login_user':LOGIN_USER,
        'shared_workspace':SHARED_WORKSPACE,'local_base':str(LOCAL_BASE)}

def remote_command(reservation=None):
    target=deployment((reservation or {}).get('host',REMOTE_LABEL),reservation)
    base=target['base']
    login=target.get('login_user','')
    host=target['host']
    command = ['/usr/bin/python3', base + '/gpu52_job.py']
    if login:
        command = ['sudo', '-n', 'su', '-', login, '-c', shlex.join(command)]
    return ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', host, shlex.join(command)]

SNAPSHOT = r'''
import json,os,subprocess
from pathlib import Path
def query(fields,apps=False):
    flag='--query-compute-apps=' if apps else '--query-gpu='
    return subprocess.check_output(['nvidia-smi',flag+fields,'--format=csv,noheader,nounits'],text=True)
processes={}
for line in query('gpu_uuid,pid,used_memory',True).splitlines():
    parts=[x.strip() for x in line.split(',')]
    if len(parts)<3: continue
    gpu,pid_s,mem_s=parts[:3]
    try: pid=int(pid_s)
    except ValueError: continue
    try: mem=int(mem_s);mem_unknown=False
    except ValueError: mem=0;mem_unknown=True
    try: group=Path('/proc/'+str(pid)+'/cgroup').read_text()
    except OSError: group=''
    try: pgid=os.getpgid(pid)
    except OSError: pgid=None
    processes.setdefault(gpu,[]).append(dict(pid=pid,mib=mem,mem_unknown=mem_unknown,cgroup=group,pgid=pgid))
cards=[]
for line in query('index,uuid,name,memory.used,memory.total,memory.free,utilization.gpu').splitlines():
    index,gpu,name,used,total,free,utilization=[x.strip() for x in line.split(',')]
    cards.append(dict(index=int(index),uuid=gpu,name=name,used_mib=int(used),
                      total_mib=int(total),free_mib=int(free),utilization_percent=int(utilization),processes=processes.get(gpu,[])))
print(json.dumps(cards))
'''

def _nvidia(host):
    command = ['/usr/bin/python3', '-c', SNAPSHOT]
    if host != 'gpu16':
        target=deployment(host)
        if not target['host'] or (REMOTE_POOLS and host not in REMOTE_POOLS):
            raise RuntimeError('Register this GPU host in RSI_GPU_REMOTE_POOLS')
        command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', target['host'], shlex.join(command)]
    last_err = None
    for attempt in range(2 if host != 'gpu16' else 1):
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=40, check=True)
            cards = json.loads(result.stdout)
            for card in cards:
                card['host'] = host
                card['free_mib'] = max(0, card['free_mib'] - SAFETY_MARGIN_MIB)
            return cards
        except (OSError, ValueError, subprocess.SubprocessError) as err:
            last_err = err
            if attempt == 0 and host != 'gpu16':
                time.sleep(0.5)
                continue
            raise
    raise last_err

def scan():
    policy = _load_pool_policy()
    if policy is not None and '_error' in policy:
        return [{'host': 'pool-policy', 'error': policy['_error']}]
    cards = []
    for host in SCAN_HOSTS:
        enabled, allowed, excluded = _host_policy_filter(host, policy)
        if not enabled:
            continue
        try:
            cards.extend(
                c for c in _nvidia(host)
                if (allowed is None or c['index'] in allowed) and c['index'] not in excluded
            )
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            cards.append({'host': host, 'error': type(error).__name__})
    return cards

def _load():
    return json.loads(STATE.read_text()) if STATE.exists() else {'reservations': {}}

def _save(state):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATE.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, indent=2) + '\n')
    temporary.replace(STATE)

@contextmanager
def _locked():
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield

def _owns(reservation, process):
    if reservation.get('unit'):
        return reservation['unit'] in process.get('cgroup', '')
    if reservation.get('pgid'):
        return reservation['pgid'] == process.get('pgid')
    return bool(reservation.get('local_pid') and reservation['local_pid'] == process.get('pid'))

def _project_reserved(state, host, index, card_used_mib=0, card_proc_mib=None, processes=(), card_uuid=None):
    pending = 0
    for reservation in state['reservations'].values():
        if not reservation.get('active') or not _same_card(reservation, host, index, card_uuid):
            continue
        actual = sum(p['mib'] for p in processes if _owns(reservation, p))
        pending += max(0, reservation['mib'] - actual)
    return pending

def _available(card, state):
    return card['free_mib'] - _project_reserved(
        state, card['host'], card['index'], processes=card.get('processes', ()), card_uuid=card.get('uuid'))

def _card_eligible(card, state, mib, avoid_shared=False, host=None, hosts=None):
    if 'error' in card:
        return False
    if host and card['host'] != host:
        return False
    if hosts is not None and card['host'] not in hosts:
        return False
    if _available(card, state) < mib:
        return False
    active_on_card = [
        r for r in state['reservations'].values()
        if r.get('active') and _same_card(r, card['host'], card['index'], card.get('uuid'))
    ]
    if any(r.get('exclusive') for r in active_on_card):
        return False
    if avoid_shared and (active_on_card or not _card_is_idle(card)):
        return False
    return True

def _alive(pid):
    if not pid: return False
    try:
        text = Path('/proc/' + str(pid) + '/stat').read_text()
        return text.rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError: return False
    except PermissionError: return True

def _remote_state(row):
    payload = {'op': 'status', 'cid': row['cid'], 'name': row['job_id']}
    result = subprocess.run(
        remote_command(row),
        input=json.dumps(payload), capture_output=True, text=True, timeout=30, check=True)
    return json.loads(result.stdout)

def _reap_finished(state):
    changed = False
    for row in state['reservations'].values():
        if (row.get('active') and row.get('host') == 'gpu16' and row.get('owner_pid')
                and not _alive(row['owner_pid']) and not _alive(row.get('local_pid'))):
            row.update(active=False, released_epoch=time.time(),
                       ended={'kind': 'local', 'rc': 1, 'reason': 'controller_exited'})
            changed = True
        elif (row.get('active') and row.get('host') != 'gpu16' and row.get('owner_pid')
              and (not _alive(row['owner_pid']) or row.get('retained_unknown') or time.time() >= row.get('deadline_epoch',float('inf')))
              and row.get('unit') and row.get('cid')):
            try:
                remote = _remote_state(row)
                if remote.get('ok') and remote.get('ActiveState') in ('inactive', 'failed'):
                    row.update(active=False, released_epoch=time.time(),
                               ended={'kind': row['host'], 'rc': int(remote.get('ExecMainStatus', 1)),
                                      'reason': 'remote_finished_after_controller_exit'})
                    changed = True
                elif (remote.get('error','').startswith('Unknown job;')
                      and time.time() >= row['deadline_epoch']):
                    row.update(active=False,released_epoch=time.time(),
                               ended={'kind':row['host'],'rc':124,'reason':'not_started_before_deadline'})
                    changed=True
            except (OSError, ValueError, subprocess.SubprocessError):
                pass  # Unknown remote state retains its reservation; it is not safe to reuse it.
    waiters = state.get('waiters')
    if isinstance(waiters, dict):
        now = time.time()
        stale = [
            jid for jid, row in waiters.items()
            if not _alive(row.get('owner_pid')) or now >= row.get('deadline_epoch', 0)
        ]
        for jid in stale:
            waiters.pop(jid, None)
            changed = True
    if changed: _save(state)

def _unregister_waiter(job_id):
    if not STATE.exists():
        return
    with _locked():
        state = _load()
        waiters = state.get('waiters')
        if isinstance(waiters, dict) and job_id in waiters:
            waiters.pop(job_id, None)
            _save(state)

def _workspace_busy(state, cid, resource_owner):
    if not cid:
        return []
    return [
        r for r in state['reservations'].values()
        if r.get('active') and (
            r.get('cid') == cid
            or (resource_owner and (r.get('resource_owner') or r.get('cid')) == resource_owner)
        )
    ]

def allocate(job_id, mib, deadline_epoch, avoid_shared=False, prefer_whole=True, host=None, cid=None, resource_owner=None,threads=None,memory_gib=None, hosts=None, queued_epoch=None):
    if not re.fullmatch(r'[a-z0-9-]{1,24}', job_id or '') or mib <= 0:
        raise ValueError('Use a 1..24 character lowercase job ID and a positive MiB request')
    allowed_hosts = tuple(hosts) if hosts is not None else None
    with _locked():
        state = _load()
        _reap_finished(state)
        if time.time() >= deadline_epoch:
            if isinstance(state.get('waiters'), dict) and state['waiters'].pop(job_id, None) is not None:
                _save(state)
            return {'status': 'deadline_exceeded'}
        old = state['reservations'].get(job_id)
        if old:
            if old.get('active') and old['mib'] == mib:
                if isinstance(state.get('waiters'), dict) and state['waiters'].pop(job_id, None) is not None:
                    _save(state)
                return old
            raise ValueError('Job ID already used; preserve its result and use a new ID')
        # The existing remote controller accounts per workspace. Independent workspaces may run concurrently.
        blockers = _workspace_busy(state, cid, resource_owner)
        if blockers:
            return {'status': 'queued_workspace_busy',
                    'blocking_jobs': [r['job_id'] for r in blockers],
                    'detail': 'An owned job is still using this workspace; this is not a GPU capacity failure.'}
        now = time.time()
        waiter_dirty = False
        if queued_epoch is not None:
            waiters = state.setdefault('waiters', {})
            waiters[job_id] = dict(
                job_id=job_id, queued_epoch=queued_epoch, heartbeat_epoch=now,
                deadline_epoch=deadline_epoch, owner_pid=os.getpid(),
                mib=mib, avoid_shared=bool(avoid_shared), prefer_whole=bool(prefer_whole),
                host=host, hosts=list(allowed_hosts) if allowed_hosts is not None else None,
                cid=cid, resource_owner=resource_owner,
            )
            waiter_dirty = True
        policy = _load_pool_policy()
        prefer_hosts = list(policy.get('prefer_hosts') or []) if isinstance(policy, dict) and '_error' not in policy else []
        scanned = scan()
        scan_errors = [
            {'host': c.get('host'), 'error': c.get('error')}
            for c in scanned
            if 'error' in c
            and (not host or c.get('host') in (host, 'pool-policy'))
            and (allowed_hosts is None or c.get('host') in allowed_hosts or c.get('host') == 'pool-policy')
        ]
        cards = [c for c in scanned if 'error' not in c
                 and (not host or c['host'] == host)
                 and (allowed_hosts is None or c['host'] in allowed_hosts)]
        if time.time() >= deadline_epoch:
            if isinstance(state.get('waiters'), dict) and state['waiters'].pop(job_id, None) is not None:
                _save(state)
            return {'status': 'deadline_exceeded'}
        eligible = [c for c in cards if _card_eligible(c, state, mib, avoid_shared=avoid_shared, host=host, hosts=allowed_hosts)]
        if not eligible:
            if waiter_dirty:
                _save(state)
            resp = {'status': 'queued_no_card', 'checked_at': time.time(), 'cards_seen': len(cards)}
            if scan_errors:
                resp['scan_errors'] = scan_errors
            return resp
        my_order = (queued_epoch if queued_epoch is not None else now, job_id)
        older_waiters = [
            w for jid, w in (state.get('waiters') or {}).items()
            if jid != job_id
            and (w.get('queued_epoch', 0), jid) < my_order
            and (now - w.get('heartbeat_epoch', w.get('queued_epoch', 0))) <= WAITER_STALE_SECONDS
            and not _workspace_busy(state, w.get('cid'), w.get('resource_owner'))
        ]
        remaining = list(eligible)
        for w in sorted(older_waiters, key=lambda item: (item.get('queued_epoch', 0), item['job_id'])):
            w_hosts = tuple(w['hosts']) if w.get('hosts') is not None else None
            w_cards = [
                c for c in remaining
                if _card_eligible(c, state, w['mib'], avoid_shared=w.get('avoid_shared', False),
                                  host=w.get('host'), hosts=w_hosts)
            ]
            if w_cards:
                claimed = max(w_cards, key=lambda c: (
                    (_card_is_idle(c) if w.get('prefer_whole', True) else False),
                    _host_priority(c['host'], prefer_hosts),
                    _available(c, state),
                ))
                remaining.remove(claimed)
                if not remaining:
                    break
        if not remaining:
            if waiter_dirty:
                _save(state)
            return {'status': 'queued_fifo', 'checked_at': time.time()}
        card = max(remaining, key=lambda c: (
            (_card_is_idle(c) if prefer_whole else False),
            _host_priority(c['host'], prefer_hosts),
            _available(c, state),
        ))
        fresh = next((c for c in _nvidia(card['host']) if c['uuid'] == card['uuid']), None)
        if fresh is None or not _card_eligible(fresh, state, mib, avoid_shared=avoid_shared, host=host, hosts=allowed_hosts):
            if waiter_dirty:
                _save(state)
            return {'status': 'raced_out'}
        allocation = dict(status='reserved', job_id=job_id, host=card['host'], index=card['index'],
                          uuid=card['uuid'], mib=mib, active=True, cid=cid, resource_owner=resource_owner,
                          exclusive=bool(avoid_shared),
                          allocated_epoch=time.time(), deadline_epoch=deadline_epoch,
                          owner_pid=os.getpid())
        if threads is not None:allocation.update(threads=threads,memory_gib=memory_gib,cpu_slot=None)
        if card['host']!='gpu16':
            allocation['remote_deployment']=dict(deployment(card['host']))
        elif 'gpu16' in REMOTE_POOLS:
            allocation['local_deployment']=dict(REMOTE_POOLS['gpu16'])
        if allocation.get('remote_deployment',{}).get('shared_workspace') and cid:
            allocation['unit']='rsi-g52-'+cid+'-'+job_id+'.service'
        state['reservations'][job_id] = allocation
        if isinstance(state.get('waiters'), dict):
            state['waiters'].pop(job_id, None)
        _save(state)
        return allocation

def _mark_started(job_id, **fields):
    with _locked():
        state = _load()
        state['reservations'][job_id].update(fields)
        _save(state)

def binding(job_id):
    return _load()['reservations'].get(job_id)

def release(job_id, ended=None, **unused):
    if not ended or not isinstance(ended.get('rc'), int):
        return {'status': 'refused_no_evidence'}
    with _locked():
        state = _load()
        row = state['reservations'].get(job_id)
        if not row or not row.get('active'): return {'status': 'not_active'}
        expected = 'local' if row['host'] == 'gpu16' else row['host']
        if ended.get('kind') != expected: return {'status': 'refused_bad_evidence'}
        row.update(active=False, released_epoch=time.time(), ended=ended)
        _save(state)
        return {'status': 'released', 'job_id': job_id}

def wait_alloc(job_id, mib, deadline_epoch, poll=5, cancel_path=None, **kwargs):
    result = None
    queued = time.time()
    try:
        while time.time() < deadline_epoch:
            if cancel_path and Path(cancel_path).exists():return {'status':'stopped_while_queued','job_id':job_id}
            result = allocate(job_id, mib, deadline_epoch, queued_epoch=queued, **kwargs)
            if result['status'] == 'reserved':
                _mark_started(job_id, queue_started_epoch=queued,
                              waited_seconds=max(0,time.time()-queued))
                return binding(job_id)
            time.sleep(min(poll, max(0, deadline_epoch - time.time())))
        return {'status': 'deadline_exceeded', 'last_queue_state': result,
                'detail': 'Queue time used the original request window; the task clock is unchanged.'}
    finally:
        if not (isinstance(result, dict) and result.get('status') == 'reserved'):
            _unregister_waiter(job_id)

def _runtime():
    sys.path.insert(0, str(ROOT / 'control/housing-v3-ds41-20261023'))
    import ds41_runtime
    return ds41_runtime

def _data_path(workspace, data_view):
    if data_view:
        path = Path(str(data_view))
        if not path.is_absolute(): path = workspace / path
    else:
        path = workspace / 'data'
    if data_view and str(path).startswith('/mnt/'):
        _validate_anchor_path(path, is_remote=False, check_access=True)
    path = path.resolve()
    if data_view and str(path).startswith('/mnt/'):
        _validate_anchor_path(path, is_remote=False, check_access=True)
    if data_view and not path.exists(): raise ValueError('Data view is missing: ' + str(path))
    return path

def _shared_data_view(workspace, data, target=None):
    """Bind the actual task input, without a competition-specific JOB.case field."""
    target=target or deployment(REMOTE_LABEL)
    local_base=Path(target.get('local_base',str(LOCAL_BASE)))
    if workspace != local_base / 'workspaces' / workspace.name:
        raise ValueError('Shared deployment requires an exact workspace path')
    if not data.is_dir():
        raise ValueError('Shared data view is missing: ' + str(data))
    view = local_base / 'data' / workspace.name
    view.parent.mkdir(parents=True, exist_ok=True)
    if view.exists() or view.is_symlink():
        if view.resolve() != data:
            raise ValueError('Existing shared data view differs from this task input')
    else:
        view.symlink_to(data, target_is_directory=True)
    return target['base'] + '/data/' + workspace.name

def _publish_workspace_logs(workspace, job, stdout_text, stderr_text):
    src_dir = str(ROOT / 'src')
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from rsi_ml.baseline_gpu_control import sanitize_log
    clean_out = sanitize_log(stdout_text, 65536)
    clean_err = sanitize_log(stderr_text, 65536)
    folder = Path(workspace) / 'artifacts' / ('gpujob-' + job)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'stdout.log').write_text(clean_out + ('\n' if clean_out else ''))
    (folder / 'stderr.log').write_text(clean_err + ('\n' if clean_err else ''))
    return {'workspace_logs': 'artifacts/gpujob-' + job,
            'stdout_tail': clean_out[-4000:],
            'stderr_tail': clean_err[-4000:]}

def _local(job, allocation, command, workspace, evidence, deadline, data_view):
    proc = None
    rc = 1
    peak = 0
    reason = None
    timer = None
    try:
        runtime = _runtime()
        evidence.mkdir(parents=True, exist_ok=True)
        rootfs = evidence / 'rootfs'
        rootfs.mkdir(exist_ok=True)
        shell = evidence / 'bash'
        shell.write_text('#!/usr/bin/python3\nimport os,sys\na=[x for x in sys.argv[1:] if x not in ["-l","--login"]]\na=["-c" if x=="-lc" else x for x in a]\nos.execv("/opt/rsi/real-bash",["bash","--noprofile","--norc",*a])\n')
        shell.chmod(0o700)
        (workspace / 'artifacts/tmp').mkdir(parents=True, exist_ok=True)
        readonly = [str(p) for p in (runtime.PYTHON, runtime.ENV, runtime.EXTRA_ENV, runtime.UV) if Path(p).exists()]
        for executable in [Path(sys.executable), runtime.ENV / 'bin/python', runtime.EXTRA_ENV / 'bin/python']:
            if executable.is_symlink():
                link = executable.readlink()
                link = link if link.is_absolute() else executable.parent / link
                prefix = link.parent.parent.absolute()
                if prefix.exists() and str(prefix) not in readonly:
                    readonly.append(str(prefix))
        resource_binding = workspace / 'control/RESOURCE_BINDING.json'
        if resource_binding.is_file():
            reg_path = Path(json.loads(resource_binding.read_text()).get('registry_path', ''))
            if reg_path.is_file():
                reg = json.loads(reg_path.read_text())
                local_names = {'gpu16', 'local', reg.get('local_host', 'local'), None}
                for env_item in reg.get('execution_environments', []):
                    if env_item.get('host') not in local_names:
                        continue
                    py = Path(env_item.get('python', ''))
                    if py.exists() and py.parent.name == 'bin':
                        for cand in [py.parent.parent, *( [ (py.readlink() if py.readlink().is_absolute() else py.parent / py.readlink()).parent.parent ] if py.is_symlink() else [] )]:
                            if cand.exists() and str(cand.absolute()) not in readonly:
                                readonly.append(str(cand.absolute()))
                    for overlay in env_item.get('pythonpath', []):
                        if Path(overlay).exists() and str(Path(overlay).resolve()) not in readonly:
                            readonly.append(str(Path(overlay).resolve()))
        local_dep = allocation.get('local_deployment') or REMOTE_POOLS.get('gpu16') or {}
        local_base = local_dep.get('local_base') or local_dep.get('base')
        if local_base:
            mounts_file = Path(local_base) / 'mounts.json'
            if mounts_file.is_file():
                for entry in json.loads(mounts_file.read_text()):
                    if isinstance(entry, dict):
                        src = Path(entry['source'])
                        if entry.get('optional') and not src.exists():
                            continue
                        if str(src).startswith('/mnt/'):
                            _validate_anchor_path(src, is_remote=False, check_access=True)
                        norm = {'source': entry['source'], 'target': entry.get('target', entry['source'])}
                        if src.exists() and norm not in readonly:
                            readonly.append(norm)
                    else:
                        if str(entry).startswith('/mnt/'):
                            _validate_anchor_path(entry, is_remote=False, check_access=True)
                        if Path(entry).exists() and entry not in readonly:
                            readonly.append(entry)
        resource_mounts = workspace/'control/RESOURCE_MOUNTS.json'
        if resource_mounts.is_file():
            readonly += json.loads(resource_mounts.read_text())
        for name in ('control', '.agents', 'artifacts/deps', 'artifacts/extra-deps'):
            if (workspace / name).exists(): readonly.append(str((workspace / name).resolve()))
        data_target = (workspace / 'data').resolve()
        data = _data_path(workspace, data_view)
        if data.exists():
            readonly.append({'source': str(data), 'target': str(data_target)})
        contract = json.loads((workspace / 'control/JOB.json').read_text()) if (workspace / 'control/JOB.json').is_file() else {}
        threads = int(allocation.get('threads') or contract.get('threads', 4))
        memory_gib = allocation.get('memory_gib') or contract.get('memory_gib')
        cpu_slot = allocation['cpu_slot'] if 'cpu_slot' in allocation else contract.get('cpu_slot')
        python_bin = local_dep.get('python_bin') or contract.get('python_bin') or str(runtime.ENV / 'bin')
        config = dict(rootfs=str(rootfs), workspace=str(workspace), config='/tmp/empty-codex',
                      python_bin=str(python_bin), threads=threads, cpu_slot=cpu_slot, seed=20261026,
                      gpu=str(allocation['index']), readonly=readonly, writable=[str(workspace)],
                      socket=None, bash=str(shell), command=command, prompt='')
        if memory_gib:
            config['tool_memory_gib'] = int(memory_gib)
        path = evidence / 'namespace.json'
        path.write_text(json.dumps(config, indent=2) + '\n')
        launch = ['setpriv', '--pdeathsig', 'KILL', 'unshare', '--user', '--map-root-user', '--mount', '--net', '--pid', '--fork',
                  '--kill-child', str(runtime.ENV / 'bin/python'), str(runtime.HERE / 'ds41_namespace.py'), str(path)]
        def expire():
            nonlocal reason
            if proc is not None and proc.poll() is None:
                reason = 'deadline'
                # The payload is PID 1 in a PID namespace and can ignore default SIGTERM.
                # A hard task deadline must stop the entire owned namespace immediately.
                try: os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError: pass
        with (evidence / 'stdout.log').open('w') as out, (evidence / 'stderr.log').open('w') as err:
            proc = subprocess.Popen(launch, stdout=out, stderr=err, start_new_session=True)
            _mark_started(job, local_pid=proc.pid, pgid=proc.pid, evidence=str(evidence))
            timer = threading.Timer(max(0, deadline - time.time()), expire)
            timer.daemon = True
            timer.start()
            while proc.poll() is None:
                if time.time() >= deadline:
                    reason = 'deadline'
                    break
                cards = _nvidia('gpu16')
                card = next((c for c in cards if c['uuid'] == allocation['uuid']), None)
                used = sum(p['mib'] for p in (card or {}).get('processes', ())
                           if p.get('pgid') == proc.pid)
                peak = max(peak, used)
                with (evidence / 'gpu-resources.jsonl').open('a') as resources:
                    resources.write(json.dumps({'epoch': time.time(), 'own_mib': used}) + '\n')
                if used > allocation['mib']:
                    reason = 'gpu_memory_limit'
                    break
                if proc.poll() is None:
                    time.sleep(min(2, max(0, deadline - time.time())))
            if reason:
                try: os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                rc = 124 if reason == 'deadline' else 137
            else:
                rc = proc.wait()
    finally:
        if timer is not None: timer.cancel()
        if proc is not None and proc.poll() is None:
            try: os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError: pass
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        rel = release(job, ended={'kind': 'local', 'pid': proc.pid if proc else None, 'rc': rc})
    out_text = (evidence / 'stdout.log').read_text(errors='replace')[-65536:] if (evidence / 'stdout.log').is_file() else ''
    err_text = (evidence / 'stderr.log').read_text(errors='replace')[-65536:] if (evidence / 'stderr.log').is_file() else ''
    log_summary = _publish_workspace_logs(workspace, job, out_text, err_text)
    result = dict(local=dict(rc=rc, peak_mib_sampled=peak, stop_reason=reason,
                             stdout_path=str(evidence / 'stdout.log'),
                             stderr_path=str(evidence / 'stderr.log')),
                  terminal=True,
                  allocation=allocation, release=rel, **log_summary)
    (evidence / 'RESULT.json').write_text(json.dumps(result, indent=2) + '\n')
    return result

def _remote(job, allocation, command, workspace, evidence, deadline, data_view, push_paths, outputs):
    runtime = _runtime()
    argv = [str(Path(x).relative_to(workspace)) if str(x).startswith(str(workspace) + '/') else x
            for x in command]
    folder = workspace / 'artifacts' / ('gpujob-' + job)
    folder.mkdir(parents=True, exist_ok=True)
    data = _data_path(workspace, data_view)
    target=deployment(allocation['host'],allocation)
    settings = dict(host=target['host'], base=target['base'], gpu=str(allocation['index']),
                    gpu_limit_mib=allocation['mib'], deadline_epoch=deadline, cpu_slot=0,
                    accounting_start_epoch=time.time())
    if REMOTE_POOLS or target.get('shared_workspace'):
        from rsi_ml.remote_gpu import execution_path
        settings['cpu_slot'] = None
        settings.update(shared_workspace=target.get('shared_workspace',False),login_user=target.get('login_user',''),
                        local_base=str(target.get('local_base',LOCAL_BASE)),
                        push_paths=list(push_paths),outputs=list(outputs))
        if target.get('python_bin'):
            settings['python_bin'] = target['python_bin']
        contract_path = workspace / 'control/JOB.json'
        contract = json.loads(contract_path.read_text()) if contract_path.exists() else {}
        settings['resource_owner'] = allocation.get('resource_owner') or contract.get('resource_owner', workspace.name)
        settings.update({k: contract[k] for k in ('threads','memory_gib','cpu_slot','python_bin') if k in contract})
        settings.update({k:allocation[k] for k in ('threads','memory_gib','cpu_slot') if k in allocation})
        resource_mounts=workspace/'control/RESOURCE_MOUNTS.json'
        turn_ro_mounts=workspace/'control/TURN_READONLY_MOUNTS.json'
        combined_ro_mounts=[]
        if resource_mounts.is_file():
            combined_ro_mounts.extend(json.loads(resource_mounts.read_text()))
        if turn_ro_mounts.is_file():
            for tm in json.loads(turn_ro_mounts.read_text()):
                if isinstance(tm, dict):
                    src_s = str(tm.get('source') or '')
                    if src_s.endswith('/kaggle-prize-corpus-202611') and 'optional' not in tm:
                        tm = {**tm, 'optional': True}
                elif isinstance(tm, str) and tm.rstrip('/').endswith('/kaggle-prize-corpus-202611'):
                    tm = {'source': tm, 'target': tm, 'optional': True}
                combined_ro_mounts.append(tm)
        if combined_ro_mounts:
            settings['readonly_paths']=[]
            seen_ro_targets=set()
            for mount in combined_ro_mounts:
                source=mount['source'] if isinstance(mount,dict) else mount
                target_p=mount.get('target',source) if isinstance(mount,dict) else source
                opt_flag=bool(mount.get('optional')) if isinstance(mount,dict) else False
                if Path(source).is_relative_to(workspace) and not settings['shared_workspace']:
                    relative=str(Path(source).relative_to(workspace))
                    if relative not in settings['push_paths']:settings['push_paths'].append(relative)
                    remote=str(Path(target['base'])/'workspaces'/workspace.name/relative)
                elif settings['shared_workspace'] and Path(source).is_relative_to(Path(settings['local_base'])):
                    remote=str(Path(target['base'])/Path(source).relative_to(Path(settings['local_base'])))
                else:remote=execution_path(source,target.get('path_mappings',[]))
                if target_p not in seen_ro_targets:
                    entry={'source':remote,'target':target_p}
                    if opt_flag:entry['optional']=True
                    settings['readonly_paths'].append(entry)
                    seen_ro_targets.add(target_p)
                if remote!=source and remote not in seen_ro_targets:
                    settings['readonly_paths'].append({'source':remote,'target':remote,'optional':True} if opt_flag else remote)
                    seen_ro_targets.add(remote)
        if not settings['shared_workspace']:
            public_assets = workspace / 'artifacts/public-assets'
            if public_assets.is_dir():
                if 'artifacts/public-assets' not in settings['push_paths']:
                    settings['push_paths'].append('artifacts/public-assets')
                remote_pub = str(Path(target['base']) / 'workspaces' / workspace.name / 'artifacts/public-assets')
                local_pub = str(public_assets.resolve())
                if remote_pub != local_pub:
                    settings.setdefault('readonly_paths', []).append({'source': remote_pub, 'target': local_pub})
            refs_path = workspace / 'control/RESOURCE_REFERENCES.json'
            if refs_path.is_file():
                raw_refs = json.loads(refs_path.read_text())
                for ref in (raw_refs.values() if isinstance(raw_refs, dict) else raw_refs):
                    if isinstance(ref, dict) and ref.get('source_path') and ref.get('workspace_path'):
                        remote_src = execution_path(ref['source_path'], target.get('path_mappings', []))
                        remote_alias = str(Path(target['base']) / 'workspaces' / workspace.name / ref['workspace_path'])
                        settings.setdefault('readonly_paths', []).append({'source': remote_src, 'target': remote_alias})
        if settings['shared_workspace']:
            if data_view is not None or data.is_dir():
                settings['data_view'] = _shared_data_view(workspace, data, target)
        else:
            remote_data=str(data)
            for mapping in target.get('path_mappings',[]):
                if data.is_relative_to(Path(mapping['source'])):
                    remote_data=str(Path(mapping['target'])/data.relative_to(mapping['source']))
                    break
            settings['data_view']=target.get('data_view',remote_data)
        return _shared_remote(job, allocation, argv, workspace, evidence, deadline, settings)
    if data.exists():
        target = str(data)
        view_name = 'pool-' + job
        view = LOCAL_BASE / 'data' / view_name
        view.symlink_to(target, target_is_directory=True)
        settings['data_view'] = GPU52_BASE + '/data/' + view_name
    config = dict(job=job, command=argv, push_paths=list(push_paths), outputs=list(outputs), deadline=deadline)
    (folder / 'request.json').write_text(json.dumps(config) + '\n')
    import shutil
    shutil.copyfile(ROOT / 'control/gpu-pool-acceptance-20261026/remote_client.py', folder / 'client.py')
    bridge = runtime.RemoteGPU(settings, workspace, evidence)
    def event(item, unused):
        if item.get('stage') == 'started':
            _mark_started(job, unit=item['receipt']['unit'], cid=workspace.name, evidence=str(evidence))
    turn = None
    ended = None
    try:
        turn = runtime.run_turn(workspace, evidence, 'Fixed GPU job; no model invocation',
                                str(uuid.uuid4()), False, deadline, threads=4, cpu_slot=0,
                                remote_settings=settings, on_event=event,
                                command_override=[str(runtime.ENV / 'bin/python'), str(folder / 'client.py'),
                                                  str(folder / 'request.json')])
    finally:
        try:
            status = bridge.request({'op': 'status', 'name': job})
            if status.get('ok') and status.get('ActiveState') in ('active', 'activating'):
                status = bridge.request({'op': 'stop', 'name': job})
            if status.get('ok') and status.get('ActiveState') not in ('active', 'activating'):
                ended = {'kind': allocation['host'], 'unit': binding(job).get('unit'),
                         'rc': int(status.get('ExecMainStatus', 1))}
            elif not status.get('ok') and 'not started' in status.get('error', ''):
                ended = {'kind': allocation['host'], 'rc': 1, 'not_started': True}
        except (OSError, ValueError, subprocess.SubprocessError, RuntimeError): pass
        rel = release(job, ended=ended)
    result = dict(allocation=allocation, turn=turn, release=rel)
    (evidence / 'POOL_RESULT.json').write_text(json.dumps(result, indent=2) + '\n')
    return result

def _shared_remote(job, allocation, argv, workspace, evidence, deadline, settings):
    from rsi_ml.remote_gpu import RemoteGPU
    evidence.mkdir(parents=True, exist_ok=True)
    if not re.fullmatch('[a-z0-9-]{1,65}',workspace.name):
        # This local validation precedes any remote admission. A rejected
        # identity is a definite non-start, not an unknown running job.
        result={'turn':{'completed':False},'terminal':True,
                'remote':{'ok':False,'error':'Invalid campaign ID','not_started':True},
                'release':release(job,{'kind':allocation['host'],'rc':1,'not_started':True})}
        (evidence/'POOL_RESULT.json').write_text(json.dumps(result,indent=2))
        return result
    setup_started = time.time()
    bridge = RemoteGPU(settings, workspace, evidence)
    collect_only = bool(allocation.get('_collect_only') or allocation.get('active') is False)
    if not collect_only:
        # A controller may die after remote admission. Inspect its deterministic job
        # identity before issuing start, including when the start reply was lost.
        _mark_started(job, unit='rsi-g52-'+workspace.name+'-'+job+'.service',
                      cid=workspace.name, owner_pid=os.getpid(), evidence=str(evidence))
    receipt = bridge.handle({'op':'status','name':job})
    if not receipt.get('ok') and receipt.get('error','').startswith('Unknown job;'):
        if collect_only:
            ended_info = allocation.get('ended') if isinstance(allocation.get('ended'), dict) else {}
            result={'allocation':allocation,'turn':{'completed':False},'terminal':True,'remote':receipt,
                    'release':{'status':'already_released','ended':ended_info}}
            (evidence/'POOL_RESULT.json').write_text(json.dumps(result,indent=2))
            return result
        if time.time() >= deadline:
            result={'turn':{'completed':False},'terminal':True,
                    'release':release(job,{'kind':allocation['host'],'rc':124,'not_started':True})}
            (evidence/'POOL_RESULT.json').write_text(json.dumps(result,indent=2))
            return result
        if settings.get('push_paths'):
            pushed=bridge.handle({'op':'push','paths':settings['push_paths']})
            if not pushed.get('ok'):
                result={'turn':{'completed':False},'terminal':True,'remote':pushed,
                    'release':release(job,{'kind':allocation['host'],'rc':1,'not_started':True})}
                (evidence/'POOL_RESULT.json').write_text(json.dumps(result,indent=2))
                return result
        setup_overhead = max(0.0, min(60.0, time.time() - setup_started))
        if setup_overhead >= 1.0:
            hard_cap = None
            bs_path = workspace / 'control/BASELINE_SUPPORT.json'
            if bs_path.is_file():
                try:
                    hard_cap = json.loads(bs_path.read_text()).get('deadline_epoch')
                except (OSError, ValueError):
                    hard_cap = None
            adjusted = deadline + setup_overhead
            if isinstance(hard_cap, (int, float)):
                adjusted = min(adjusted, float(hard_cap))
            if adjusted > deadline:
                deadline = adjusted
                bridge.settings['deadline_epoch'] = deadline
        receipt = bridge.handle({'op':'start','name':job,'command':argv})
        if receipt.get('not_started'):
            err_msg = str(receipt.get('error') or 'Remote job failed to start')
            ns_rc = 124 if 'deadline' in err_msg.lower() else 1
            (evidence/'stderr.log').write_text(err_msg + '\n', encoding='utf-8')
            result={'turn':{'completed':False,'returncode':ns_rc},'terminal':True,'remote':receipt,
                    'stderr_tail':err_msg[-400:],
                    'release':release(job,{'kind':allocation['host'],'rc':ns_rc,'not_started':True})}
            (evidence/'POOL_RESULT.json').write_text(json.dumps(result,indent=2))
            return result
        if not receipt.get('ok'):
            receipt = bridge.handle({'op':'status','name':job})
    if not receipt.get('ok'):
        if not collect_only:
            _mark_started(job, retained_unknown=True)
        result={'turn':{'completed':False},'status':'unknown','remote':receipt,
                'terminal':False,'release':{'status':'already_released' if collect_only else 'retained_unknown'}}
    else:
        status = receipt
        transient_status_errs = 0
        while True:
            st_val = status.get('ActiveState')
            now = time.time()
            if st_val in ('active','activating'):
                if now >= deadline:
                    break
                time.sleep(min(3, max(0, deadline - now)))
            elif st_val == 'deactivating':
                if now >= deadline + 15.0:
                    break
                time.sleep(min(1.5, max(0.1, deadline + 15.0 - now)))
            else:
                break
            polled = bridge.handle({'op':'status','name':job})
            if not polled.get('ok'):
                err_low = str(polled.get('error') or '').lower()
                is_transient = any(tok in err_low for tok in ('timed out', 'timeout', 'ssh', 'connection', 'reset', 'eof'))
                transient_status_errs += 1
                if is_transient and transient_status_errs <= 3 and time.time() < deadline + 15.0:
                    time.sleep(min(2.0, max(0.1, deadline + 15.0 - time.time())))
                    continue
                status = polled
                break
            transient_status_errs = 0
            status = polled
        if status.get('ActiveState') in ('active','activating'):
            status = bridge.handle({'op':'stop','name':job})
        if status.get('ok') and status.get('ActiveState') == 'deactivating':
            grace_until = time.time() + 15.0
            while status.get('ok') and status.get('ActiveState') == 'deactivating' and time.time() < grace_until:
                time.sleep(min(1.5, max(0.1, grace_until - time.time())))
                status = bridge.handle({'op':'status','name':job})
        if not status.get('ok') or status.get('ActiveState') not in ('inactive','failed'):
            if not collect_only:
                _mark_started(job, retained_unknown=True)
            result={'allocation':allocation,'turn':{'completed':False},'status':'unknown',
                    'terminal':False,'remote':status,'release':{'status':'already_released' if collect_only else 'retained_unknown'}}
            (evidence/'POOL_RESULT.json').write_text(json.dumps(result,indent=2))
            return result
        logs = bridge.handle({'op':'logs','name':job})
        out_text = logs.get('stdout','')
        err_text = logs.get('stderr','')
        (evidence/'stdout.log').write_text(out_text)
        (evidence/'stderr.log').write_text(err_text)
        log_summary = _publish_workspace_logs(workspace, job, out_text, err_text)
        rc = int(status.get('ExecMainStatus',1))
        transferred=bridge.handle({'op':'pull','paths':settings['outputs']}) if settings.get('outputs') else {'ok':True}
        rel_info = (
            {'status': 'already_released', 'ended': allocation.get('ended')}
            if collect_only
            else release(job,{'kind':allocation['host'],'rc':rc})
        )
        result = {'allocation':allocation,'turn':{'completed':rc==0 and transferred.get('ok',False)},'remote':status,
                  'outputs':transferred,'terminal':True,'release':rel_info,
                  **log_summary}
    (evidence/'POOL_RESULT.json').write_text(json.dumps(result,indent=2))
    return result

def route(job_id, mib, command, deadline_epoch=None, *, workdir=None, workspace=None,
          data_view=None, host=None, hosts=None, args=None, script_rel=None, push_paths=(), outputs=(),
          avoid_shared=False, prefer_whole=True,threads=None,memory_gib=None):
    """Execute exact argv in an isolated GPU16/GPU52/GPU03 workspace.
    Remote input/output files are explicit workspace-relative paths.
    Existing per-workspace serialization is retained; different workspaces may share a card.
    """
    deadline = deadline_epoch if deadline_epoch is not None else time.time() + 3600
    ws = Path(workspace or workdir or '.').resolve()
    data = _data_path(ws, data_view)
    resumable=SHARED_WORKSPACE or bool(REMOTE_POOLS)
    if SHARED_WORKSPACE and not REMOTE_POOLS and (data_view is not None or data.is_dir()):
        # Bind and validate before reserving a card; malformed task inputs must
        # not leave an unstarted GPU lease behind.
        _shared_data_view(ws, data)
    argv = list(command) if isinstance(command, (list, tuple)) else [CUDA_PYTHON, str(command)]
    argv.extend(str(x) for x in (args or ()))
    if not argv or not all(isinstance(x, str) for x in argv): raise ValueError('A command argument list is required')
    evidence = EVIDENCE_ROOT / job_id
    request = dict(job_id=job_id,mib=mib,command=argv,workspace=str(ws),data_view=str(data_view) if data_view is not None else None,
                   deadline_epoch=deadline,host=host,push_paths=list(push_paths),
                   outputs=list(outputs),avoid_shared=avoid_shared,prefer_whole=prefer_whole)
    if hosts is not None:
        request['hosts'] = list(hosts)
    if threads is not None:request.update(threads=threads,memory_gib=memory_gib)
    recovered = None
    if evidence.exists():
        declared=evidence/'REQUEST.json'
        if not resumable or not declared.is_file() or json.loads(declared.read_text())!=request:
            raise ValueError('Evidence already exists for different or non-resumable work')
        local_result=evidence/'RESULT.json'
        if local_result.is_file():
            local_payload=json.loads(local_result.read_text())
            if isinstance(local_payload, dict) and (local_payload.get('terminal') or 'local' in local_payload):
                return local_payload
        result=evidence/'POOL_RESULT.json'
        if result.is_file() and json.loads(result.read_text()).get('terminal'):
            return json.loads(result.read_text())
        cand_binding=binding(job_id)
        if isinstance(cand_binding, dict) and cand_binding.get('status') == 'reserved':
            if cand_binding.get('active') is True:
                recovered=cand_binding
            elif cand_binding.get('host') != 'gpu16':
                # Remote job was already confirmed finished and released before POOL_RESULT.json
                # was written; recover in read-only collection mode to fetch logs and outputs.
                recovered=dict(cand_binding, _collect_only=True)
            else:
                # Local GPU16 job already ended and released its lease before RESULT.json was written;
                # never re-run on the released lease or collide in allocate() with "Job ID already used".
                ended_info = cand_binding.get('ended') if isinstance(cand_binding.get('ended'), dict) else {}
                out_text = (evidence / 'stdout.log').read_text(errors='replace')[-65536:] if (evidence / 'stdout.log').is_file() else ''
                err_text = (evidence / 'stderr.log').read_text(errors='replace')[-65536:] if (evidence / 'stderr.log').is_file() else ''
                log_summary = _publish_workspace_logs(ws, job_id, out_text, err_text)
                local_terminal = dict(
                    local=dict(
                        rc=int(ended_info.get('rc', 1)),
                        peak_mib_sampled=0,
                        stop_reason=ended_info.get('reason') or 'already_released',
                        stdout_path=str(evidence / 'stdout.log'),
                        stderr_path=str(evidence / 'stderr.log'),
                    ),
                    terminal=True,
                    allocation=cand_binding,
                    release={'status': 'already_released', 'ended': ended_info},
                    **log_summary,
                )
                (evidence / 'RESULT.json').write_text(json.dumps(local_terminal, indent=2) + '\n')
                return local_terminal
    if resumable:
        evidence.mkdir(parents=True,exist_ok=True)
        (evidence/'REQUEST.json').write_text(json.dumps(request,indent=2)+'\n')
    contract = json.loads((ws/'control/JOB.json').read_text()) if resumable and (ws/'control/JOB.json').exists() else {}
    allocation = recovered or wait_alloc(job_id, mib, deadline, avoid_shared=avoid_shared,
                            prefer_whole=prefer_whole, host=host, hosts=hosts, cid=ws.name,
                            resource_owner=contract.get('resource_owner',ws.name) if resumable else None,threads=threads,memory_gib=memory_gib,
                            cancel_path=ws/'control/gpu-stop-requests'/(job_id+'.json'))
    if allocation.get('status') != 'reserved': return {'error': 'allocation', 'detail': allocation}
    if allocation['host'] == 'gpu16':
        return _local(job_id, allocation, argv, ws, evidence, deadline, data_view)
    paths = list(push_paths)
    if script_rel and script_rel not in paths: paths.append(script_rel)
    for arg in argv:
        path = Path(arg)
        if not path.is_absolute() and arg.startswith('artifacts/') and (ws / path).is_file() and arg not in paths:
            paths.append(arg)
    return _remote(job_id, allocation, argv, ws, evidence, deadline, data_view, paths, outputs)

def status():
    return {'cards': scan(), 'state': _load()}

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['scan', 'status', 'alloc', 'bind'])
    parser.add_argument('--job')
    parser.add_argument('--mib', type=int, default=20000)
    parser.add_argument('--deadline', type=float, default=time.time() + 3600)
    parser.add_argument('--host', choices=SCAN_HOSTS)
    cli = parser.parse_args()
    if cli.action == 'scan': answer = scan()
    elif cli.action == 'status': answer = status()
    elif cli.action == 'bind': answer = binding(cli.job)
    else: answer = allocate(cli.job, cli.mib, cli.deadline, host=cli.host)
    print(json.dumps(answer, indent=2))
