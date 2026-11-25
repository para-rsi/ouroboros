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


def remote_operation(backend, row, op, extra=None):
    payload = {'op': op, 'cid': row['cid'], 'name': row['job_id'], **(extra or {})}
    result = subprocess.run(
        backend.remote_command(row),
        input=json.dumps(payload),
        capture_output=True, text=True, timeout=30, check=True)
    value = json.loads(result.stdout)
    if not value.get('ok'):
        if op=='status' and value.get('error','').startswith('Unknown job;'):
            return value  # An allocation can precede the remote start operation.
        raise RuntimeError('Owned GPU backend operation failed')
    return value


def sanitize_log(text, limit=65536):
    lines = []
    for line in (text or '').splitlines():
        if re.search(r'authorization:|bearer\s|api[_-]?key\s*[=:]|token=', line, re.I):
            lines.append('[credential-like log line omitted]')
        else:
            lines.append(re.sub(r'https?://[^\s]+\?[^\s]+', '[URL query omitted]', line))
    return '\n'.join(lines)[-limit:]


def safe_tail(text):
    return sanitize_log(text, 8000)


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
                        os.killpg(row['pgid'],signal.SIGKILL);stopped=True;rc=137
                    elif row.get('local_pid') is None:
                        stopped=True;rc=124
                    else:
                        recorded=(row.get('ended') or {}).get('rc')
                        if recorded is None and row.get('evidence') and (Path(row['evidence'])/'RESULT.json').is_file():
                            recorded=load(Path(row['evidence'])/'RESULT.json').get('local',{}).get('rc')
                        rc=int(recorded) if isinstance(recorded,int) and not isinstance(recorded,bool) else 1
                    live={'ok':True,'ActiveState':'inactive','ExecMainStatus':rc}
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
                kind='local' if row['host']=='gpu16' else row['host']
                rel=backend.release(job,ended={
                    'kind':kind,'rc':int(live.get('ExecMainStatus',1)),
                    'reason':'controller_closed'})
                result['release']=rel
                if isinstance(rel,dict) and rel.get('status') not in ('released','not_active'):
                    report['remote']=live;report['result']=result;reports.append(report);continue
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


def process_control(workspace, backend=None, remote=remote_operation, *, poll_interval=15.0):
    workspace = Path(workspace).resolve()
    binding = policy(workspace)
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
            raw_wait = request.get('wait_seconds', 0)
            wait_sec = 0.0
            if action == 'status' and raw_wait:
                if not isinstance(raw_wait, (int, float)) or isinstance(raw_wait, bool) or raw_wait < 0:
                    raise ValueError('wait_seconds must be a non-negative number')
                wait_sec = min(float(raw_wait), 900.0)
            wait_end = min(
                float(binding.get('deadline_epoch', time.time() + wait_sec)) - 15.0,
                float(row.get('deadline_epoch') or (time.time() + wait_sec)) + 10.0,
                time.time() + wait_sec,
            ) if wait_sec > 0 else 0.0
            wait_started = time.time()
            poll_count = 0
            while True:
                poll_count += 1
                view = {k: row.get(k) for k in ('job_id', 'host', 'index', 'mib', 'active', 'deadline_epoch')}
                started = bool(row.get('unit') if row['host'] != 'gpu16' else row.get('local_pid'))
                live = None
                if row['host'] != 'gpu16' and started:
                    paths = request.get('paths', [])[:8] if action == 'logs' else []
                    for p in paths:
                        rel = Path(p)
                        if rel.is_absolute() or not rel.parts or rel.parts[0] != 'artifacts' or '..' in rel.parts:
                            raise ValueError('Inspect paths relative to this workspace under artifacts/')
                    import inspect
                    params = list(inspect.signature(remote).parameters.values())
                    accepts_extra = len(params) >= 4 or any(p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) for p in params)
                    live = (remote(backend, row, 'logs', {'paths': paths})
                            if action == 'logs' and paths and accepts_extra
                            else remote(backend, row, 'logs' if action == 'logs' else 'status'))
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
                still_running = (
                    ((live or {}).get('ActiveState') in ('active', 'activating') if started else bool(row.get('active')))
                    if row['host'] != 'gpu16'
                    else (bool(view.get('process_alive')) if row.get('local_pid') is not None else bool(row.get('active')))
                )
                stop_requested = (workspace / 'control/gpu-stop-requests' / (job_id + '.json')).is_file()
                if action != 'status' or wait_sec <= 0 or not still_running or stop_requested or time.time() >= wait_end:
                    # On quiet-wait terminal exit, attach compact stdout/stderr tails to save an extra logs roundtrip.
                    if action == 'status' and wait_sec > 0 and not still_running:
                        if row['host'] != 'gpu16' and started:
                            try:
                                tail_live = remote(backend, row, 'logs')
                                if isinstance(tail_live, dict) and tail_live.get('ok'):
                                    view['stdout_tail'] = sanitize_log(tail_live.get('stdout', ''), 2000)
                                    view['stderr_tail'] = sanitize_log(tail_live.get('stderr', ''), 2000)
                            except Exception:
                                pass
                        elif row['host'] == 'gpu16' and row.get('evidence'):
                            for src_name, dst_key in (('stdout.log', 'stdout_tail'), ('stderr.log', 'stderr_tail')):
                                p = Path(row['evidence']) / src_name
                                if p.exists():
                                    with p.open('rb') as stream:
                                        stream.seek(max(0, p.stat().st_size - 2000))
                                        view[dst_key] = sanitize_log(stream.read().decode('utf-8', errors='replace'), 2000)
                    if wait_sec > 0:
                        view['waited_seconds'] = round(max(0.0, time.time() - wait_started), 2)
                        view['wait_polls'] = poll_count
                    break
                time.sleep(min(float(poll_interval), max(0.05, wait_end - time.time())))
                refreshed = backend.binding(job_id)
                if refreshed is not None:
                    row = refreshed
            if action == 'logs':
                if isinstance((live or {}).get('files'), list):
                    view['files'] = [{**f, **({'tail': safe_tail(f['tail'])} if 'tail' in f else {})}
                                     for f in live['files']]
                else:
                    if row['host'] == 'gpu16':
                        source = workspace
                    else:
                        target = backend.deployment(row['host'], row) if hasattr(backend, 'deployment') else {}
                        local_base = Path(target.get('local_base', str(getattr(backend, 'LOCAL_BASE', workspace.parent.parent))))
                        shared_ws = local_base / 'workspaces' / workspace.name
                        source = shared_ws if shared_ws.exists() else workspace
                    view['files'] = [file_view(source, p) for p in request.get('paths', [])[:8]]
                view['file_scope'] = 'Current owned workspace files; later jobs may replace shared names. Not an immutable job snapshot.'
            if action == 'stop':
                running = (live or {}).get('ActiveState') in ('active', 'activating') if row['host'] != 'gpu16' else view.get('process_alive')
                if not running:
                    view['stop'] = 'no_running_process'
                    if (row.get('active') and row['host'] != 'gpu16' and hasattr(backend, 'release')
                            and (live or {}).get('ok') and live.get('ActiveState') in ('inactive', 'failed')):
                        rel = backend.release(job_id, ended={'kind': row['host'], 'rc': int(live.get('ExecMainStatus', 1)),
                                                             'reason': 'released_inactive_on_stop'})
                        view['release'] = rel
                        if (rel or {}).get('status') == 'released':
                            view['active'] = False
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
