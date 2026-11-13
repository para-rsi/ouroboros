"""Host file bridge for the existing research worker and GPU scheduler.

Requests live at the writable root; host limits live in read-only control.
No model key or platform credential is exposed to the researcher.
"""
from pathlib import Path
import os
import time
import uuid
from rsi_ml.io import load, save
from rsi_ml.baseline_sources import prepare_sources


def configure(workspace, binding):
    """Bind an explicitly budgeted task, without starting research or a worker."""
    workspace = Path(workspace).resolve()
    if binding['direction'] not in ('higher', 'lower') or binding['deadline_epoch'] <= time.time():
        raise ValueError('Use the verified direction and an unexpired original deadline')
    if binding['gpu_mib'] < 0:
        raise ValueError('GPU MiB must be nonnegative')
    target = workspace / 'control/BASELINE_SUPPORT.json'
    if target.exists() and load(target) != binding:
        raise ValueError('Existing task binding differs; do not renew its clock or overwrite it')
    from rsi_ml.baseline_m0 import required_for
    if binding.get('baseline_mode') == 'fixed-p-empty-m-v1' or required_for(workspace):
        from rsi_ml.baseline_m0 import validate
        validate(workspace)
    save(target, binding)
    template = Path(__file__).resolve().parents[2] / 'control/kaggle19-baseline-20261024/HOST_SUPPORT.md'
    (workspace / 'control/HOST_SUPPORT.md').write_text(template.read_text())
    return target


def policy(workspace):
    value = load(Path(workspace) / 'control/BASELINE_SUPPORT.json')
    if time.time() >= value['deadline_epoch']:
        raise TimeoutError('Original support deadline exhausted')
    return value


def process_research(workspace, answerer):
    workspace = Path(workspace)
    policy(workspace)
    # Historical locations contain real requests; new writes use the root.
    requests = [workspace / 'RESEARCH_REQUEST.md', workspace / 'artifacts/notes/RESEARCH_REQUEST.md',
                workspace / 'control/RESEARCH_REQUEST.md']
    state_path = workspace / 'control/research-support-state.json'
    state = load(state_path) if state_path.exists() else {}
    for request in requests:
        if not request.is_file():
            continue
        key = str(request.relative_to(workspace))
        modified = request.stat().st_mtime_ns
        if state.get(key, {}).get('mtime_ns') == modified:
            continue
        state[key] = {'mtime_ns': modified, 'status': 'running', 'started_epoch': time.time()}
        save(state_path, state)
        try:
            text, code = answerer(request.read_text())
            ok = code == 0 and bool(text.strip())
            response = {'status': 'answered' if ok else 'failed', 'exit_code': code,
                        'answer': text, 'request_path': key, 'checked_epoch': time.time()}
        except Exception as error:
            response = {'status': 'failed', 'error_type': type(error).__name__, 'request_path': key}
        save(workspace / 'RESEARCH_RESPONSE.json', response)
        (workspace / 'RESEARCH_ASSIST.md').write_text(
            '# Host research response\n\nStatus: ' + response['status'] + '\n\n' + response.get('answer', '') + '\n')
        state[key].update(status=response['status'], ended_epoch=time.time())
        save(state_path, state)
        return response
    return None


def _begin(workspace, kind):
    request_path = workspace / (kind + '_REQUEST.json')
    if not request_path.exists():
        return None
    request = load(request_path)
    request_id = request.get('id')
    if not isinstance(request_id, str) or not request_id or not all(c.isalnum() or c in '-_' for c in request_id):
        raise ValueError('A short request id is required')
    record = workspace / 'control/support-receipts' / kind.lower() / (request_id + '.json')
    response_path = workspace / (kind + '_RESPONSE.json')
    if record.exists():
        # Unknown/running work is reconciled by job ID, never silently relaunched.
        previous=load(record)
        if previous.get('request') != request:
            raise ValueError('The request ID already belongs to different work')
        owner=previous.get('controller_pid')
        alive=False
        if owner:
            try:os.kill(owner,0);alive=True
            except ProcessLookupError:pass
            except PermissionError:alive=True
        recover=(kind in ('GPU','RESOURCE') and previous.get('status')=='running'
                 and (owner is not None and not alive)
                 and time.time()>=previous.get('next_check_epoch',0))
        if recover:
            previous.update(controller_pid=os.getpid(),recovered_epoch=time.time(),
                            recovery_count=previous.get('recovery_count',0)+1)
            save(record,previous);save(response_path,previous)
            return request,record,response_path,previous
        save(response_path, previous)
        return None
    receipt = {'id': request_id, 'status': 'running', 'request': request,
               'started_epoch': time.time()}
    if kind in ('GPU','RESOURCE'):receipt['controller_pid']=os.getpid()
    save(record, receipt)
    save(response_path, receipt)
    return request, record, response_path, receipt


def process_sources(workspace, prepare=prepare_sources):
    workspace = Path(workspace)
    binding = policy(workspace)
    pending = _begin(workspace, 'PUBLIC_SOURCE')
    if pending is None:
        return None
    request, record, response_path, receipt = pending
    try:
        result = prepare(binding['competition'], workspace / 'control/public-sources',
                         direction=binding['direction'], limit=binding.get('source_limit', 3))
        receipt.update(status=result['status'], result=result)
    except Exception as error:
        receipt.update(status='failed', error_type=type(error).__name__)
    receipt['ended_epoch'] = time.time()
    save(record, receipt)
    save(response_path, receipt)
    return receipt


def gpu_route(*args, **kwargs):
    import sys
    root = Path(__file__).resolve().parents[2]
    directory = str(root / 'control/kaggle19-baseline-20261024')
    if directory not in sys.path:
        sys.path.insert(0, directory)
    import gpu_sched
    return gpu_sched.route(*args, **kwargs)


def process_gpu(workspace, route=gpu_route):
    workspace = Path(workspace)
    binding = policy(workspace)
    pending = _begin(workspace, 'GPU')
    if pending is None:
        return None
    request, record, response_path, receipt = pending
    job = receipt.get('job_id') or 'base-' + uuid.uuid4().hex[:16]
    receipt['job_id'] = job
    save(record, receipt)
    save(response_path, receipt)
    gpu_budget = None
    try:
        limit = int(binding.get('gpu_mib', 0))
        requested = int(request.get('mib', limit))
        if limit <= 0 or not 0 < requested <= limit:
            raise ValueError('GPU request exceeds the registered resource binding')
        command = request['command']
        if not isinstance(command, list) or not command or not all(isinstance(x, str) for x in command):
            raise ValueError('GPU command must be an argument list')
        seconds = float(request.get('seconds', binding['deadline_epoch'] - time.time()))
        if seconds <= 0:
            raise ValueError('GPU seconds must be positive')
        if binding.get('gpu_seconds_budget') is not None:
            budget_path = workspace/'control/GPU_BUDGET.json'
            gpu_budget = load(budget_path) if budget_path.exists() else {
                'limit_seconds': binding['gpu_seconds_budget'], 'jobs': {},
                'accounting': 'GPU job wall window, including queueing; actual accelerator busy time remains unknown'}
            if gpu_budget['limit_seconds'] != binding['gpu_seconds_budget']:
                raise ValueError('GPU time budget changed during the task')
            jobs = gpu_budget['jobs']
            if job not in jobs:
                used = sum(x.get('charged_seconds',0) + x.get('reserved_seconds',0) for x in jobs.values())
                remaining = max(0, gpu_budget['limit_seconds']-used)
                if 'seconds' not in request:
                    seconds = min(seconds, remaining)
                if seconds <= 0 or seconds > remaining:
                    raise ValueError('GPU time request exceeds remaining job-wall budget: '+str(remaining))
                jobs[job] = {'reserved_seconds': seconds, 'charged_seconds': 0,
                             'started_epoch': time.time(), 'allocated_seconds': seconds}
                save(budget_path, gpu_budget)
        deadline = receipt.get('deadline_epoch')
        if deadline is None:
            deadline = min(binding['deadline_epoch'], time.time() + seconds)
            receipt['deadline_epoch']=deadline
            save(record,receipt);save(response_path,receipt)
        push_paths = list(dict.fromkeys(binding.get('gpu_push_paths', []) + request.get('push_paths', [])))
        result = route(job, requested, command, deadline_epoch=deadline, workspace=workspace,
                       data_view=str((workspace / 'data').resolve()),
                       host=binding.get('gpu_host'), push_paths=push_paths,
                       outputs=request.get('outputs', []),
                       avoid_shared=bool(binding.get('gpu_avoid_shared',False)))
        passed = (result.get('local', {}).get('rc') == 0 or result.get('turn', {}).get('completed') is True)
        stopped = workspace / 'control/gpu-stop-requests' / (job + '.json')
        receipt.update(status='stopped' if stopped.exists() else 'completed' if passed
                       else 'running' if result.get('status')=='unknown' else 'failed',result=result)
        if receipt['status']=='running':
            receipt.update(controller_pid=0,next_check_epoch=time.time()+5)
        if stopped.exists():
            receipt['stop_request'] = load(stopped)
    except Exception as error:
        receipt.update(status='failed', error_type=type(error).__name__)
        if isinstance(error, ValueError):
            receipt['detail'] = str(error)[:300]
    if receipt['status']=='running':
        receipt['checked_epoch']=time.time()
        receipt.pop('ended_epoch',None)
    else:
        receipt['ended_epoch'] = time.time()
    if gpu_budget is not None and job in gpu_budget['jobs'] and receipt['status'] != 'running':
        item = gpu_budget['jobs'][job]
        elapsed = max(0, time.time()-item['started_epoch'])
        item.update(reserved_seconds=0, charged_seconds=min(item['allocated_seconds'],elapsed),
                    observed_wall_seconds=elapsed,status=receipt['status'])
        save(workspace/'control/GPU_BUDGET.json',gpu_budget)
    save(record, receipt)
    save(response_path, receipt)
    return receipt


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Prepare one explicitly budgeted baseline support binding; no model call')
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--competition', required=True)
    parser.add_argument('--direction', choices=['higher', 'lower'], required=True)
    parser.add_argument('--deadline', type=float, required=True, help='Original absolute epoch, not a duration')
    parser.add_argument('--gpu-mib', type=int, required=True)
    parser.add_argument('--gpu-host', choices=['gpu16', os.environ.get('RSI_GPU_REMOTE_LABEL','gpu52')])
    parser.add_argument('--gpu-avoid-shared',action='store_true',
                        help='Cooperative whole-card lease within the registered shared pool')
    args = parser.parse_args()
    value = {'competition': args.competition, 'direction': args.direction,
             'deadline_epoch': args.deadline, 'gpu_mib': args.gpu_mib}
    if args.gpu_host:
        value['gpu_host'] = args.gpu_host
    if args.gpu_avoid_shared:
        value['gpu_avoid_shared']=True
    print(configure(args.workspace, value))


if __name__ == '__main__':
    main()
