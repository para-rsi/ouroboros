"""One existing GPU job-wall ledger, shared by explicitly bound workspaces."""
from contextlib import contextmanager
import fcntl
from pathlib import Path
import time

from rsi_ml.io import load, save


def ledger_path(workspace, binding):
    return Path(binding.get('gpu_budget_path') or Path(workspace) / 'control/GPU_BUDGET.json')


@contextmanager
def locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def usage(value, owner=None):
    jobs = [row for row in value.get('jobs', {}).values()
            if owner is None or row.get('owner', owner) == owner]
    return sum(row.get('charged_seconds', 0) + row.get('reserved_seconds', 0) for row in jobs)


def reserve(workspace, binding, job, seconds, explicit=True,resources=None):
    path = ledger_path(workspace, binding)
    owner = binding.get('gpu_budget_owner', Path(workspace).name)
    limit = binding['gpu_seconds_budget']
    owner_limit = binding.get('gpu_owner_seconds_budget', limit)
    with locked(path):
        value = load(path) if path.exists() else {
            'limit_seconds': limit, 'jobs': {},
            'accounting': 'GPU job wall window, including queueing; accelerator busy time is unknown'}
        if value['limit_seconds'] != limit:
            raise ValueError('GPU group time budget changed during the task')
        old = value['jobs'].get(job)
        if old:
            if old.get('owner', owner) != owner or old.get('workspace', str(workspace)) != str(workspace):
                raise ValueError('GPU budget job belongs to another line')
            return old['allocated_seconds']
        remaining = max(0, min(limit - usage(value), owner_limit - usage(value, owner)))
        if not explicit:
            seconds = min(seconds, remaining)
        if seconds <= 0 or seconds > remaining:
            raise ValueError('GPU time request exceeds remaining group/line job-wall budget: ' + str(remaining))
        resources=resources or {}
        for name,group_key,owner_key in [('threads','gpu_job_threads_budget','gpu_owner_threads_budget'),('memory_gib','gpu_job_memory_gib_budget','gpu_owner_memory_gib_budget')]:
            if group_key not in binding:continue
            used=sum(row.get('reserved_resources',{}).get(name,0) for row in value['jobs'].values())
            own=sum(row.get('reserved_resources',{}).get(name,0) for row in value['jobs'].values() if row.get('owner')==owner)
            if resources[name]>min(binding[group_key]-used,binding.get(owner_key,binding[group_key])-own):
                raise ValueError('GPU job exceeds remaining group/line '+name)
        value['jobs'][job] = {'owner': owner, 'workspace': str(workspace), 'owner_limit_seconds': owner_limit,
            'reserved_seconds': seconds, 'charged_seconds': 0, 'allocated_seconds': seconds,
            'started_epoch': time.time(),'reserved_resources':resources,'allocated_resources':dict(resources)}
        save(path, value)
    return seconds


def settle(workspace, binding, job, status, result=None):
    path = ledger_path(workspace, binding)
    with locked(path):
        value = load(path)
        item = value.get('jobs', {}).get(job)
        if item is None:
            return
        if item.get('status') and item.get('reserved_seconds')==0:
            return  # A recovered terminal receipt does not charge later downtime again.
        elapsed = max(0, time.time() - item['started_epoch'])
        item.update(reserved_seconds=0, charged_seconds=min(item['allocated_seconds'], elapsed),
                    observed_wall_seconds=elapsed, status=status,reserved_resources={})
        allocation = (result or {}).get('allocation') or {}
        item['allocation'] = {k: allocation[k] for k in ('host', 'index', 'remote_deployment') if k in allocation}
        save(path, value)


def snapshot(workspace, binding):
    path = ledger_path(workspace, binding)
    with locked(path):
        return load(path) if path.exists() else {}
