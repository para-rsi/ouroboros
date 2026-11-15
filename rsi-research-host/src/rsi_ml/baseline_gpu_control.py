"""Inspect or stop an owned GPU job while its execution request is still running."""
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

from rsi_ml.io import load, save
from rsi_ml.baseline_requests import policy, _begin


def scheduler():
    import sys
    directory = str(Path(__file__).resolve().parents[2] / 'control/kaggle19-baseline-20261024')
    if directory not in sys.path:
        sys.path.insert(0, directory)
    import gpu_sched
    return gpu_sched


def remote_operation(backend, row, op):
    result = subprocess.run(
        backend.remote_command(row),
        input=json.dumps({'op': op, 'cid': row['cid'], 'name': row['job_id']}),
        capture_output=True, text=True, timeout=30, check=True)
    value = json.loads(result.stdout)
    if not value.get('ok'):
        if op=='status' and value.get('error','').startswith('Unknown job;'):
            return value  # An allocation can precede the remote start operation.
        raise RuntimeError('Owned GPU backend operation failed')
    return value


def safe_tail(text):
    lines = []
    for line in text.splitlines():
        if re.search(r'authorization:|bearer\s|api[_-]?key\s*[=:]|token=', line, re.I):
            lines.append('[credential-like log line omitted]')
        else:
            lines.append(re.sub(r'https?://[^\s]+\?[^\s]+', '[URL query omitted]', line))
    return '\n'.join(lines)[-8000:]


def file_view(root, relative):
    path = Path(relative)
    if path.is_absolute() or not path.parts or path.parts[0] != 'artifacts' or '..' in path.parts:
        raise ValueError('Inspect paths relative to this workspace under artifacts/')
    target = (root / path).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError('Requested file leaves the owned GPU workspace')
    if not target.exists():
        return {'path': relative, 'exists': False}
    if target.is_dir():
        return {'path': relative, 'exists': True, 'children': [p.name for p in sorted(target.iterdir())[:40]]}
    stat = target.stat()
    with target.open('rb') as stream:
        stream.seek(max(0, stat.st_size - 8000))
        tail = stream.read().decode('utf-8', errors='replace')
    return {'path': relative, 'exists': True, 'bytes': stat.st_size,
            'mtime_epoch': stat.st_mtime, 'tail': safe_tail(tail)}


def close_owned_jobs(workspace, backend=None, remote=remote_operation):
    """Reconcile this closed workspace's GPU jobs, including after its deadline.

    The caller must stop its native workers first. This only inspects/stops
    existing job identities; it never starts work or renews an allocation.
    Unknown remote state keeps its resource reservation.
    """
    from rsi_ml import gpu_budget
    workspace=Path(workspace).resolve()
    binding_path=workspace/'control/BASELINE_SUPPORT.json'
    if not binding_path.exists():return []
    binding=load(binding_path)
    if binding.get('gpu_seconds_budget') is None:return []
    jobs=gpu_budget.snapshot(workspace,binding).get('jobs',{})
    pending={job:item for job,item in jobs.items()
             if item.get('workspace')==str(workspace) and item.get('reserved_seconds',0)>0}
    if not pending:return []
    backend=backend or scheduler();reports=[]
    for job,item in pending.items():
        report={'job_id':job,'workspace':str(workspace),'status':'unknown'}
        try:
            # Cancel a queued intent before examining its existing allocation.
            save(workspace/'control/gpu-stop-requests'/(job+'.json'),
                 {'job_id':job,'requested_epoch':time.time(),'reason':'controller_closed'})
            row=backend.binding(job);result={};stopped=False
            if row is not None:
                if row.get('cid')!=workspace.name:
                    raise ValueError('GPU job belongs to another workspace')
                result['allocation']=row
                if row['host']=='gpu16':
                    if backend._alive(row.get('local_pid')):
                        if os.getpgid(row['local_pid'])!=row['pgid']:
                            raise ValueError('Owned GPU process group differs from recorded group')
                        os.killpg(row['pgid'],signal.SIGKILL);stopped=True
                    live={'ok':True,'ActiveState':'inactive','ExecMainStatus':(137 if stopped else 0)}
                else:
                    live=remote(backend,row,'status')
                    if (not live.get('ok') and live.get('error','').startswith('Unknown job;') and
                            row.get('owner_pid') and not backend._alive(row['owner_pid'])):
                        live={'ok':True,'ActiveState':'inactive','ExecMainStatus':124,
                              'observation':'No remote job exists after its local controller exited'}
                        stopped=True
                    if live.get('ok') and live.get('ActiveState') in ('active','activating'):
                        remote(backend,row,'stop');stopped=True
                        live=remote(backend,row,'status')
                    if not live.get('ok') or live.get('ActiveState') not in ('inactive','failed'):
                        report['remote']=live;reports.append(report);continue
                result['remote']=live
                result['release']=backend.release(job,ended={
                    'kind':row['host'],'rc':int(live.get('ExecMainStatus',1)),
                    'reason':'controller_closed'})
                status='stopped' if stopped else 'completed' if str(live.get('ExecMainStatus'))=='0' else 'failed'
            else:
                status='stopped'  # Cancelled before allocation; no native worker remains to launch it.
            gpu_budget.settle(workspace,binding,job,status,result)
            # Preserve partial results while making the final observation visible.
            for record in (workspace/'control/support-receipts/gpu').glob('*.json'):
                receipt=load(record)
                if receipt.get('job_id')!=job:continue
                receipt.update(status=status,ended_epoch=time.time(),
                               terminal_observation={'reason':'controller_closed','result':result})
                save(record,receipt)
                response=workspace/'GPU_RESPONSE.json'
                if response.exists() and load(response).get('job_id')==job:save(response,receipt)
            report.update(status=status,result=result)
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as error:
            report.update(error_type=type(error).__name__,reason=str(error)[:300])
        reports.append(report)
    return reports


def process_control(workspace, backend=None, remote=remote_operation):
    workspace = Path(workspace).resolve()
    policy(workspace)
    pending = _begin(workspace, 'GPU_CONTROL')
    if pending is None:
        return None
    request, record, response_path, receipt = pending
    backend = backend or scheduler()
    try:
        job_id = request['job_id']
        row = backend.binding(job_id)
        if row is None:
            current = load(workspace / 'GPU_RESPONSE.json')
            if current.get('job_id') != job_id:
                raise ValueError('Unknown GPU job for this workspace')
            receipt.update(status='observed', job_stage='waiting_allocation')
            if request.get('action')=='stop':
                save(workspace/'control/gpu-stop-requests'/(job_id+'.json'),
                     {'job_id':job_id,'request_id':request['id'],'requested_epoch':time.time()})
                receipt['stop']='requested_while_queued'
        else:
            if row.get('cid') != workspace.name:
                raise ValueError('GPU job belongs to another workspace')
            action = request.get('action', 'status')
            if action not in ('status', 'logs', 'stop'):
                raise ValueError('Use status, logs or stop')
            view = {k: row.get(k) for k in ('job_id', 'host', 'index', 'mib', 'active', 'deadline_epoch')}
            started = bool(row.get('unit') if row['host'] != 'gpu16' else row.get('local_pid'))
            live = None
            if row['host'] != 'gpu16' and started:
                live = remote(backend, row, 'logs' if action == 'logs' else 'status')
                if not live.get('ok'):
                    raise RuntimeError('Owned GPU job has not reached an observable remote state')
                view.update({k: live.get(k) for k in ('ActiveState', 'SubState', 'ExecMainStatus', 'Result')})
                if action == 'logs':
                    view.update(stdout=safe_tail(live.get('stdout', '')), stderr=safe_tail(live.get('stderr', '')))
            elif row['host'] == 'gpu16':
                view['process_alive'] = backend._alive(row.get('local_pid'))
                if action == 'logs' and row.get('evidence'):
                    for name in ('stdout.log', 'stderr.log'):
                        path = Path(row['evidence']) / name
                        if path.exists():
                            with path.open('rb') as stream:
                                stream.seek(max(0, path.stat().st_size - 8000))
                                view[name] = safe_tail(stream.read().decode('utf-8', errors='replace'))
            if action == 'logs':
                source = backend.LOCAL_BASE / 'workspaces' / workspace.name if row['host'] != 'gpu16' else workspace
                view['files'] = [file_view(source, p) for p in request.get('paths', [])[:8]]
                view['file_scope'] = 'Current owned workspace files; later jobs may replace shared names. Not an immutable job snapshot.'
            if action == 'stop':
                running = (live or {}).get('ActiveState') in ('active', 'activating') if row['host'] != 'gpu16' else view.get('process_alive')
                if not running:
                    view['stop'] = 'no_running_process'
                else:
                    save(workspace / 'control/gpu-stop-requests' / (job_id + '.json'),
                         {'job_id': job_id, 'request_id': request['id'], 'requested_epoch': time.time()})
                    if row['host'] != 'gpu16':
                        remote(backend, row, 'stop')
                    else:
                        if os.getpgid(row['local_pid']) != row['pgid']:
                            raise ValueError('Owned GPU process group differs from the recorded group')
                        # The owned payload is PID1 in its namespace and can ignore
                        # SIGTERM. Match the scheduler's hard deadline termination.
                        os.killpg(row['pgid'], signal.SIGKILL)
                    view['stop'] = 'requested'
            receipt.update(status='observed', job=view)
    except Exception as error:
        receipt.update(status='failed', error_type=type(error).__name__)
        if isinstance(error, ValueError):
            receipt['detail'] = str(error)
    receipt['ended_epoch'] = time.time()
    save(record, receipt)
    save(response_path, receipt)
    return receipt
