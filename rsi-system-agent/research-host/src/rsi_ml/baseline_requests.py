"""Host file bridge for the existing research worker and GPU scheduler.

Requests live at the writable root; host limits live in read-only control.
No model key or platform credential is exposed to the researcher.
"""
from pathlib import Path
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
        save(response_path, load(record))
        return None
    receipt = {'id': request_id, 'status': 'running', 'request': request,
               'started_epoch': time.time()}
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
    job = 'base-' + uuid.uuid4().hex[:16]
    receipt['job_id'] = job
    save(record, receipt)
    save(response_path, receipt)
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
        deadline = min(binding['deadline_epoch'], time.time() + seconds)
        push_paths = list(dict.fromkeys(binding.get('gpu_push_paths', []) + request.get('push_paths', [])))
        result = route(job, requested, command, deadline_epoch=deadline, workspace=workspace,
                       data_view=str((workspace / 'data').resolve()),
                       host=binding.get('gpu_host'), push_paths=push_paths,
                       outputs=request.get('outputs', []))
        passed = (result.get('local', {}).get('rc') == 0 or result.get('turn', {}).get('completed') is True)
        stopped = workspace / 'control/gpu-stop-requests' / (job + '.json')
        receipt.update(status='stopped' if stopped.exists() else 'completed' if passed else 'failed', result=result)
        if stopped.exists():
            receipt['stop_request'] = load(stopped)
    except Exception as error:
        receipt.update(status='failed', error_type=type(error).__name__)
    receipt['ended_epoch'] = time.time()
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
    parser.add_argument('--gpu-host', choices=['gpu16', 'gpu52'])
    args = parser.parse_args()
    value = {'competition': args.competition, 'direction': args.direction,
             'deadline_epoch': args.deadline, 'gpu_mib': args.gpu_mib}
    if args.gpu_host:
        value['gpu_host'] = args.gpu_host
    print(configure(args.workspace, value))


if __name__ == '__main__':
    main()
