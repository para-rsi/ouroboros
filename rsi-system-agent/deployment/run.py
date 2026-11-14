#!/usr/bin/env python3
"""Launch prepared new research tasks through CURRENT; resume their bound version."""
from pathlib import Path
import argparse
from datetime import datetime
import fcntl
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def failure_result(path, code):
    if not Path(path).exists():
        save(path, {'engine_protocol_version': 1, 'status': 'failed', 'error': {'code': code}})


def binding(profile):
    deployment = read(profile)
    engine_path = deployment.get('research_engine_descriptor', deployment['engine_descriptor'])
    return {'deployment': deployment, 'engine': read(engine_path),
            'runtime': read(deployment['runtime_environment'])}


def organizer(bound):
    path = Path(bound['deployment']['organizer_entry'])
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location('default_tree_organizer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reconcile(bound, workspace, task, env):
    """Observe own registered jobs; never start, stop, release or replace them."""
    deployment = bound['deployment']
    registry = read(deployment['resource_registry'])
    ledger_path = registry.get('gpu_ledger')
    ledger = read(ledger_path) if ledger_path and Path(ledger_path).is_file() else {}
    owner = task['run_id']
    job = workspace / 'control/JOB.json'
    if job.exists():
        owner = read(job).get('resource_owner', owner)
    rows = [r for r in ledger.get('reservations', {}).values()
            if r.get('resource_owner') == owner and r.get('active')]
    if not rows:
        save(workspace / '.deployment/RESUME_JOB_STATUS.json',
             {'checked_epoch': time.time(), 'resource_owner': owner, 'jobs': []})
        return
    code = '''import json,os,sys
from pathlib import Path
from rsi_ml.remote_gpu import RemoteGPU
rows=json.loads(sys.argv[1]);workspace=Path(sys.argv[2]);out=[]
for row in rows:
 target=row.get('remote_deployment') or {'host':os.environ['RSI_GPU_REMOTE_HOST'],'login_user':os.environ.get('RSI_GPU_LOGIN_USER',''),'base':os.environ['RSI_REMOTE_BASE'],'shared_workspace':True}
 bridge=RemoteGPU({**target,'gpu':str(row['index']),'gpu_limit_mib':row['mib'],'deadline_epoch':row['deadline_epoch']},workspace,workspace/'.deployment/gpu-read')
 status=bridge.request({'op':'status','name':row['job_id']})
 if not status.get('ok'):raise RuntimeError('Existing job status unavailable')
 out.append({'job_id':row['job_id'],'status':status})
print(json.dumps(out))
'''
    deadline = datetime.fromisoformat(task['deadline_at'].replace('Z', '+00:00')).timestamp()
    result = subprocess.run([str(Path(deployment['host_source']) / '.venv/bin/python'),
                             '-c', code, json.dumps(rows), str(workspace)],
                            env=env, capture_output=True, text=True,
                            timeout=max(.1, min(30, deadline - time.time())))
    if result.returncode:
        raise RuntimeError('Existing job status unavailable; no resume started')
    save(workspace / '.deployment/RESUME_JOB_STATUS.json',
         {'checked_epoch': time.time(), 'resource_owner': owner,
          'jobs': json.loads(result.stdout)})


def run(profile, task_path, result_path, workspace, resume=False):
    workspace = Path(workspace).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    state = workspace / '.deployment'
    state.mkdir(exist_ok=True)
    with (state / 'lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 1
        task = read(task_path)
        recorded = state / 'BOUND.json'
        if recorded.exists():
            if not resume:
                raise ValueError('Existing task requires --resume')
            bound = read(recorded)
            if read(state / 'TASK.json') != task:
                raise ValueError('Resume task differs from original contract')
        else:
            if resume or (workspace / '.engine/checkpoint.json').exists():
                raise ValueError('Use the original launcher for a task without this binding')
            bound = binding(profile)
            if task['strategy_version'] != bound['engine']['strategy_version']:
                raise ValueError('Task strategy differs from selected deployment')
            if not bound['deployment'].get('formal_submissions_allowed', False):
                if any(task.get('task', {}).get(k, 0) for k in ('authorized_mid', 'authorized_final')):
                    raise ValueError('This deployment has no submission allowance')
            save(state / 'TASK.json', task)
            save(recorded, bound)
        deadline = datetime.fromisoformat(task['deadline_at'].replace('Z', '+00:00')).timestamp()
        engine_command = bound['engine']['command']
        if '--delivery-reserve-seconds' in engine_command:
            deadline -= float(engine_command[engine_command.index('--delivery-reserve-seconds') + 1])
        if result_path.exists() and read(result_path).get('status') == 'completed':
            return 0
        if time.time() >= deadline:
            save(state / 'STATUS.json', {'state': 'interrupted', 'reason': 'original_deadline_reached'})
            failure_result(result_path, 'DEADLINE_REACHED')
            return 1
        selected_task = Path(task_path).resolve()
        tree = None
        if task.get('task', {}).get('research_tree'):
            tree = organizer(bound)
            selected_task = state / 'DERIVED_TASK.json'
            prepared = tree.prepare_research_tree(task, workspace,
                         resume=(workspace / '.tree/PREPARATION.json').exists(),
                         research_deadline=deadline)
            save(selected_task, prepared)
        env = dict(os.environ, **bound['runtime'])
        credential = bound['deployment'].get('credential_binding')
        if not env.get('KAGGLE_AUTO_API_KEY') and credential:
            for line in Path(credential['file']).read_text().splitlines():
                line = line.strip().removeprefix('export ')
                if line.startswith(credential['variable'] + '='):
                    values = shlex.split(line.split('=', 1)[1], comments=True)
                    if values:
                        env['KAGGLE_AUTO_API_KEY'] = values[0]
                        break
        attempts_path = state / 'ATTEMPTS.json'
        attempts = read(attempts_path) if attempts_path.exists() else []
        for attempt in range(3):
            if result_path.exists() and read(result_path).get('status') == 'completed':
                return 0
            if time.time() >= deadline:
                save(state / 'STATUS.json', {'state': 'interrupted', 'reason': 'original_deadline_reached'})
                failure_result(result_path, 'DEADLINE_REACHED')
                return 1
            continuing = (workspace / '.engine/checkpoint.json').exists()
            if continuing:
                reconcile(bound, workspace, task, env)
            env['KAGGLE_AUTO_RESUME'] = str(int(continuing))
            command = list(bound['engine']['command']) + [
                '--task', str(selected_task), '--result', str(result_path),
                '--workspace', str(workspace)]
            if (workspace / 'control/BASELINE_SUPPORT.json').exists():
                command += ['--resource-registry', bound['deployment']['resource_registry'],
                            '--resource-service-python',
                            str(Path(bound['deployment']['host_source']) / '.venv/bin/python')]
            process = subprocess.Popen(command, env=env, cwd=workspace)
            save(state / 'PROCESS.json', {'pid': process.pid, 'command': command,
                                         'original_deadline_at': task['deadline_at']})
            rc = process.wait()
            value = read(result_path) if result_path.exists() else {}
            attempts.append({'at': time.time(), 'exit_code': rc,
                             'error': value.get('error'), 'original_deadline_at': task['deadline_at']})
            save(attempts_path, attempts)
            if rc != 75 or not value.get('error', {}).get('resumable'):
                if tree:
                    tree.return_research(workspace, read(selected_task))
                return rc
            if attempt < 2:
                time.sleep(min(2, max(0, deadline - time.time())))
        if tree:
            tree.return_research(workspace, read(selected_task))
        return 75


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deployment', type=Path, default=HERE / 'CURRENT.json')
    parser.add_argument('--describe', action='store_true')
    parser.add_argument('--task', type=Path)
    parser.add_argument('--result', type=Path)
    parser.add_argument('--workspace', type=Path)
    parser.add_argument('--resume', action='store_true',
                        default=os.environ.get('KAGGLE_AUTO_RESUME') == '1')
    args = parser.parse_args()
    if args.describe:
        print(json.dumps(read(read(args.deployment)['engine_descriptor'])))
        return 0
    if not all((args.task, args.result, args.workspace)):
        parser.error('--task, --result and --workspace are required')
    try:
        old_binding = args.workspace / '.deployment/BOUND.json'
        selected = (read(old_binding)['deployment'] if args.resume and old_binding.exists()
                    else read(args.deployment))
        launcher = selected.get('launcher')
        if launcher and Path(launcher).resolve() != Path(__file__).resolve():
            forwarded = list(sys.argv[1:])
            if not any(x == '--deployment' or x.startswith('--deployment=') for x in forwarded):
                forwarded += ['--deployment', str(args.deployment.resolve())]
            os.execv(sys.executable, [sys.executable, launcher, *forwarded])
        return run(args.deployment, args.task, args.result.resolve(), args.workspace, args.resume)
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError):
        save(args.workspace / '.deployment/STATUS.json',
             {'state': 'interrupted', 'reason': 'deployment_preparation_or_reconciliation_failed'})
        failure_result(args.result.resolve(), 'DEPLOYMENT_PREPARATION_FAILED')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
