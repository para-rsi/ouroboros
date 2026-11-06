"""Bounded host-side operations through the unmodified official 3LC plugin."""
import asyncio
import contextlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time

from rsi_ml.io import load, save

ROOT = Path(__file__).resolve().parents[2]
SETUP = Path(os.environ.get('RSI_3LC_SETUP', str(ROOT / 'var/3lc-setup')))


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', value):
        raise ValueError('Use a1..64 character request/data ID with letters, digits, - or _')
    return value


def owned_url(value, binding, kind):
    path = Path(value).resolve()
    root = (Path(binding['project_root']) / binding['project_name'] / kind).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError('3LC object does not belong to this study')
    return str(path)


def table_url(binding, data_id, split):
    identifier(data_id)
    return str(Path(binding['project_root']) / binding['project_name'] / 'datasets' /
               ('exdark_' + split) / 'tables' / data_id)


def prepare_candidate(workspace, request, binding, folder):
    workspace, folder = Path(workspace).resolve(), Path(folder)
    original = workspace / 'data/starter_kit'
    edits = []
    if request.get('edits_file'):
        path = (workspace / request['edits_file']).resolve()
        if not path.is_relative_to(workspace / 'artifacts'):
            raise ValueError('Edits must be a JSON file in this workspace artifacts')
        edits = load(path)
        if not isinstance(edits, list):
            raise ValueError('Edits must be a list of image_id and replacement YOLO boxes')
        valid = {p.stem for p in (original / 'images/train').iterdir() if p.is_file()}
        for edit in edits:
            if edit.get('split', 'train') != 'train' or edit.get('image_id') not in valid:
                raise ValueError('Only known training-image labels can be edited; validation stays fixed')
            if not isinstance(edit.get('boxes'), list):
                raise ValueError('boxes must be a list; [] removes all boxes for that image')
            for box in edit['boxes']:
                if (len(box) != 5 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in box)
                        or int(box[0]) != box[0] or not 0 <= box[0] < 12
                        or not all(0 <= x <= 1 for x in box[1:]) or box[3] <= 0 or box[4] <= 0):
                    raise ValueError('YOLO boxes require class0..11 and normalized finite cx,cy,w,h')
    target = folder / 'starter_kit'
    target.mkdir(parents=True, exist_ok=False)
    # Images are immutable; labels must have new inodes before any edit.
    shutil.copytree(original / 'images', target / 'images', copy_function=os.link)
    shutil.copytree(original / 'labels', target / 'labels', copy_function=shutil.copy2)
    for edit in edits:
        text = ''.join(' '.join(str(x) for x in box) + '\n' for box in edit['boxes'])
        (target / 'labels/train' / (edit['image_id'] + '.txt')).write_text(text)
    path = target / 'dataset.yaml'
    config, count = re.subn(r'(?m)^path:.*$', 'path: ' + json.dumps(str(target.resolve())),
                            (original / 'dataset.yaml').read_text())
    if count != 1:
        raise ValueError('Official starter YAML must have one path field')
    path.write_text(config)
    save(folder / 'DATA_EDITS.json', {'edits': edits, 'validation_labels_unchanged': True})
    return str(path)


def training_parameters(request, binding, allocation, folder):
    data_id = identifier(request.get('data_id', 'original'))
    params = dict(request.get('parameters') or {})
    extra = str(params.get('extra_args', ''))
    if re.search(r'(?:^|[\s,{])(?:device|project|name|save_dir|data|resume)\s*[:=]', extra):
        raise ValueError('Host controls device/project/name/data/resume; extra_args may only tune training')
    params.update(project_name=binding['project_name'], run_name=identifier(request['id']),
                  train_table_url=table_url(binding, data_id, 'train'),
                  val_table_url=table_url(binding, data_id, 'val'),
                  # Ultralytics overwrites CUDA_VISIBLE_DEVICES from this value.
                  device=str(allocation['index']), save_root=str(folder / 'training'))
    params.setdefault('workers', 0)
    return params


def completed_receipt(workspace, request_id, operation):
    path = Path(workspace) / 'control/support-receipts/threelc' / (identifier(request_id) + '.json')
    receipt = load(path)
    if receipt.get('status') != 'completed' or receipt['request'].get('operation') != operation:
        raise ValueError('Referenced own3LC operation did not complete successfully')
    return receipt['result']


def plugin_job_id(binding, request):
    return 'rsi-' + binding['project_name'] + '-' + request['operation'] + '-' + request['id']


async def execute(workspace, request, binding, folder, deadline, unit):
    from _tlc_auth_state import _get_api_key_file_candidates
    from tlc_compute.plugins.worker_spec import build_venv_registration
    from tlc_compute.plugins.supervisor import WorkerSupervisor
    workspace, folder = Path(workspace).resolve(), Path(folder).resolve()
    op = request['operation']
    if op not in ('import', 'train', 'predict'):
        raise ValueError('3LC operation must be import, train or predict; no research-time platform writes')
    identifier(request['id'])
    home = Path(binding['home'])
    home.mkdir(parents=True, exist_ok=True)
    checkpoint = home / '.3lc-kaggle-plugin/checkpoints/yolo11n.pt'
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if not checkpoint.exists():
        shutil.copy2(load(SETUP / 'PUBLIC_CHECKPOINT.json')['path'], checkpoint)
    key_file = next((p for p in _get_api_key_file_candidates() if Path(p).is_file()), None)
    if key_file is None:
        raise RuntimeError('3LC approved credential store is not available on the host')
    os.environ['TLC_COMPUTE_PLUGIN_VENV_KAGGLE_EXDARK'] = str(SETUP / 'kaggle-worker/.venv/bin/python')
    os.environ['TLC_PROJECT_ROOT_URL'] = binding['project_root']
    _, spec = build_venv_registration(SETUP / 'official-kaggle-plugin/src/tlc_plugin_kaggle')
    spec.cwd = str(home)
    spec.state_root = str(home / '.sdk-state')
    spec.env = {'HOME': str(home), 'TLC_PROJECT_ROOT_URL': binding['project_root'],
                'TLC_API_KEY': key_file, 'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4',
                'MKL_NUM_THREADS': '4', 'KAGGLE_CONFIG_DIR': str(Path.home() / '.kaggle')}
    supervisor = WorkerSupervisor('/tmp/rsi3lc-' + str(os.getpid()), startup_timeout=90)
    sys.path.insert(0, str(ROOT / 'control/kaggle19-baseline-20261024'))
    import gpu_sched
    allocation, tasks = None, []
    outcome = {'operation': op, 'id': request['id'], 'started_epoch': time.time()}

    async def rpc(method, path, data=None):
        code, _, body = await supervisor.forward(spec, method, path,
            headers={'Content-Type': 'application/json'}, content=json.dumps(data).encode() if data is not None else b'', timeout=120)
        if code != 200:
            raise ValueError(f'Official plugin returned HTTP{code}: ' + body.decode(errors='replace')[:600])
        return json.loads(body)

    async def dispatch(params):
        job_id = plugin_job_id(binding, request)
        outcome['plugin_job_id'] = job_id
        async for event in supervisor.dispatch(spec, job_id, {'kind': op, **params}):
            with (folder / 'events.jsonl').open('a') as stream:
                stream.write(json.dumps(event, ensure_ascii=False) + '\n')
            if event.get('event') == 'error':
                raise RuntimeError(str(event.get('message', 'Official plugin job failed')))
        job = await rpc('GET', '/jobs/' + job_id)
        if job.get('status') != 'completed':
            raise RuntimeError('Official plugin job did not complete')
        result = job['result']
        outcome.update(result, plugin_job=job)
        if op == 'train':
            checks = result.get('provenance') or []
            if len(checks) != 4 or not all(c['ok'] for c in checks) or not result.get('weights_exists'):
                raise ValueError('Training lacks verified official provenance or usable weights')
            owned_url(result['run_url'], binding, 'runs')
        if op == 'predict':
            path = Path(result['csv_path']).resolve()
            if not path.is_relative_to(folder):
                raise ValueError('Official prediction output is outside its own job folder')
            output = workspace / 'artifacts/3lc' / request['id'] / 'submission.csv'
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, output)
            outcome['workspace_csv'] = str(output.relative_to(workspace))

    async def watch():
        while time.time() < deadline:
            if allocation:
                cards = await asyncio.to_thread(gpu_sched._nvidia, 'gpu16')
                own = [(c, p) for c in cards for p in c.get('processes', []) if unit in p.get('cgroup', '')]
                if any(c['uuid'] != allocation['uuid'] for c, _ in own):
                    raise RuntimeError('3LC worker used a GPU outside its pool allocation')
                used = sum(p['mib'] for _, p in own)
                with (folder / 'gpu-resources.jsonl').open('a') as stream:
                    stream.write(json.dumps({'epoch': time.time(), 'own_mib': used, 'gpu_index': allocation['index']}) + '\n')
                if used > allocation['mib']:
                    raise RuntimeError('3LC worker exceeded its registered GPU memory allocation')
            await asyncio.sleep(min(2, max(0, deadline - time.time())))
        raise TimeoutError('Original operation deadline reached')

    try:
        if op != 'import':
            mib = int(request.get('mib', 12288))
            if not 0 < mib <= binding['gpu_mib']:
                raise ValueError('3LC GPU request exceeds the study limit')
            allocation = await asyncio.to_thread(gpu_sched.wait_alloc, '3lc-' + os.urandom(6).hex(), mib,
                                                deadline, host='gpu16', cid=binding['project_name'])
            if allocation['status'] != 'reserved':
                raise TimeoutError('No GPU available before the original deadline')
            gpu_sched._mark_started(allocation['job_id'], unit=unit, evidence=str(folder))
            spec.env['CUDA_VISIBLE_DEVICES'] = allocation['uuid']
            outcome['allocation'] = allocation
        else:
            spec.env['CUDA_VISIBLE_DEVICES'] = ''
        if op == 'import':
            params = {'project_name': binding['project_name'], 'table_name': request['id'],
                      'dataset_yaml': prepare_candidate(workspace, request, binding, folder)}
        elif op == 'train':
            completed_receipt(workspace, request.get('data_id', 'original'), 'import')
            params = training_parameters(request, binding, allocation, folder)
        else:
            trained = completed_receipt(workspace, request['train_id'], 'train')
            owned_url(trained['run_url'], binding, 'runs')
            # The plugin prunes its job cache after50records. Restore only the exact
            # completed own native record from the durable host receipt when needed.
            native = trained['plugin_job']
            native_path = home / '.3lc-kaggle-plugin/jobs' / (native['id'] + '.json')
            if not native_path.exists():
                save(native_path, native)
            completed_receipt(workspace, request.get('data_id', 'original'), 'import')
            params = {'train_job_id': native['id'], 'test_table_url': table_url(binding, request.get('data_id', 'original'), 'test'),
                      'device': str(allocation['index']), 'conf': float(request.get('conf', .25)),
                      'run_name': request['id'], 'save_root': str(folder / 'predictions')}
            if not 0 < params['conf'] < 1:
                raise ValueError('Prediction confidence must lie in(0,1)')
        outcome['parameters'] = params
        await rpc('POST', '/validate/' + op, params)
        tasks = [asyncio.create_task(dispatch(params)), asyncio.create_task(watch())]
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
        if not tasks[0].done():
            raise TimeoutError('3LC operation did not finish')
        outcome['status'] = 'completed'
    except Exception as error:
        outcome.update(status='failed', error_type=type(error).__name__, error=str(error)[:1200])
        raise
    finally:
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        await supervisor.shutdown()
        if allocation and allocation.get('status') == 'reserved':
            gpu_sched.release(allocation['job_id'], ended={'kind': 'local', 'rc': 0 if outcome.get('status') == 'completed' else 1})
        outcome['ended_epoch'] = time.time()
        save(folder / 'RESULT.json', outcome)
    return outcome


def main():
    import argparse
    parser = argparse.ArgumentParser()
    for flag in ('workspace', 'request', 'binding', 'folder', 'unit'):
        parser.add_argument('--' + flag, required=True)
    parser.add_argument('--deadline', type=float, required=True)
    args = parser.parse_args()
    asyncio.run(execute(args.workspace, load(args.request), load(args.binding), args.folder, args.deadline, args.unit))


if __name__ == '__main__':
    main()
