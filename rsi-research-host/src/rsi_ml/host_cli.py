"""Small entry point for the existing host implementations; no new task loop."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from rsi_ml.io import save

ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT / 'control/baseline-completion-20261026'
SCRIPTS = {
    'pipeline': 'control/skills/kaggle-baseline-pipeline/scripts/pipeline.py',
    'worker': 'control/kaggle19-baseline-20261024/search_worker.py',
    'read': 'control/kaggle19-baseline-20261024/kaggle_discussions.py',
    'code': 'control/kaggle19-baseline-20261024/kaggle_code.py',
    'web-read': 'control/kaggle19-baseline-20261024/kaggle_read.py',
    'assets': 'src/rsi_ml/baseline_assets.py',
    'resources': 'src/rsi_ml/resources.py',
    'launch': 'control/baseline-completion-20261026/admit_and_launch.py',
    'run': 'control/baseline-completion-20261026/runner.py',
    'inspect': 'control/meta/inspect_public_notebook.py',
    'runtime': 'control/baseline-completion-20261026/model_runtime_prepare.py',
}
RUNTIME_SNAPSHOT_FILES = {
    'native': {
        'ds41_namespace.py': 'control/housing-v3-ds41-20261023/ds41_namespace.py',
        'host_proxy.py': 'src/rsi_ml/proxy.py',
        'host_native_execution.py': 'src/rsi_ml/native_execution.py',
        'host_ds41_runtime.py': 'control/housing-v3-ds41-20261023/ds41_runtime.py',
    },
    'evaluation': {
        'host_candidate_evaluation.py': 'src/rsi_ml/candidate_evaluation.py',
    },
}


def _selected_snapshot_files(scope):
    if scope == 'all':
        return {**RUNTIME_SNAPSHOT_FILES['native'], **RUNTIME_SNAPSHOT_FILES['evaluation']}
    if scope in RUNTIME_SNAPSHOT_FILES:
        return dict(RUNTIME_SNAPSHOT_FILES[scope])
    raise ValueError('Unsupported snapshot scope: ' + str(scope))


def _implementation_snapshot_output(directory, scope):
    from rsi_ml.native_execution import source_revision

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    for target, relative in _selected_snapshot_files(scope).items():
        source = ROOT / relative
        shutil.copyfile(source, directory / target)
        files[target] = hashlib.sha256(source.read_bytes()).hexdigest()
    payload = {
        'schema_version': 1,
        'scope': scope,
        'host_source': str(ROOT),
        'host_commit': source_revision(),
        'readonly_helper_paths': [str(p) for p in (ROOT / 'src', ROOT / 'rsi-host') if p.exists()],
        'files': files,
    }
    save(directory / 'HOST_IMPLEMENTATION.json', payload)
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def _implementation_snapshot_verify(directory):
    directory = Path(directory)
    manifest_path = directory / 'HOST_IMPLEMENTATION.json'
    if not manifest_path.is_file():
        print('Host implementation snapshot manifest missing', file=sys.stderr)
        return 1
    manifest = json.loads(manifest_path.read_text())
    scope = manifest.get('scope')
    recorded = manifest.get('files')
    if scope not in ('native', 'evaluation', 'all') or not isinstance(recorded, dict):
        print('Malformed Host implementation snapshot manifest', file=sys.stderr)
        return 1
    selected = _selected_snapshot_files(scope)
    if set(recorded) != set(selected):
        print('Host implementation snapshot file list differs from scope', file=sys.stderr)
        return 1
    for target, relative in selected.items():
        frozen = directory / target
        source = ROOT / relative
        if not frozen.is_file() or not source.is_file():
            print('Missing Host implementation file: ' + target, file=sys.stderr)
            return 1
        frozen_bytes = frozen.read_bytes()
        if hashlib.sha256(frozen_bytes).hexdigest() != recorded[target]:
            print('Host implementation snapshot modified: ' + target, file=sys.stderr)
            return 1
        if frozen_bytes != source.read_bytes():
            print('Host implementation changed since startup: ' + target, file=sys.stderr)
            return 1
    return 0


def _handle_terminate_tree(arguments):
    ap = argparse.ArgumentParser(description='Terminate one process and its local descendants')
    ap.add_argument('--pid', type=int, required=True)
    value = ap.parse_args(arguments)
    from rsi_ml.native_execution import terminate_tree
    terminate_tree(value.pid)
    return 0


def _handle_candidate_gains(arguments):
    ap = argparse.ArgumentParser(description='Compute candidate gains from receipt and startpoint manifest')
    ap.add_argument('--receipt', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--output', type=Path)
    value = ap.parse_args(arguments)
    from rsi_ml.candidate_evaluation import gain_report
    report = gain_report(
        json.loads(value.receipt.read_text()),
        json.loads(value.manifest.read_text()),
    )
    if value.output:
        save(value.output, report)
    print(json.dumps(report, ensure_ascii=False))
    return 0


def _handle_implementation_snapshot(arguments):
    ap = argparse.ArgumentParser(description='Export or verify frozen Host implementation files')
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--output', type=Path)
    mode.add_argument('--verify', type=Path)
    ap.add_argument('--scope', choices=('native', 'evaluation', 'all'), default='native')
    value = ap.parse_args(arguments)
    if value.output:
        return _implementation_snapshot_output(value.output, value.scope)
    return _implementation_snapshot_verify(value.verify)


def _handle_gpu_job_status(arguments):
    ap = argparse.ArgumentParser(description='Query active RemoteGPU reservation statuses once')
    ap.add_argument('--rows-json', type=Path, required=True)
    ap.add_argument('--workspace', type=Path, required=True)
    ap.add_argument('--output', type=Path)
    value = ap.parse_args(arguments)
    from rsi_ml.remote_gpu import RemoteGPU

    rows = json.loads(value.rows_json.read_text())
    if not isinstance(rows, list):
        raise ValueError('Reservation rows JSON must contain a list')
    workspace = value.workspace
    out = []
    for row in rows:
        target = row.get('remote_deployment') or {
            'host': os.environ['RSI_GPU_REMOTE_HOST'],
            'login_user': os.environ.get('RSI_GPU_LOGIN_USER', ''),
            'base': os.environ['RSI_REMOTE_BASE'],
            'shared_workspace': True,
        }
        bridge = RemoteGPU(
            {
                **target,
                'gpu': str(row['index']),
                'gpu_limit_mib': row['mib'],
                'deadline_epoch': row['deadline_epoch'],
            },
            workspace,
            workspace / '.deployment/gpu-read',
        )
        status = bridge.request({'op': 'status', 'name': row['job_id']})
        if not status.get('ok'):
            print('Existing job status unavailable for ' + str(row.get('job_id')), file=sys.stderr)
            return 1
        out.append({'job_id': row['job_id'], 'status': status})
    payload = {'checked_epoch': time.time(), 'jobs': out}
    if value.output:
        save(value.output, payload)
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def initialize():
    """Create empty, local-only ledgers; never replace an existing deployment."""
    records = {
        CONTROL / 'WORKSPACES.json': [],
        CONTROL / 'M0_WORKSPACES.json': {'workspaces': []},
        CONTROL / 'BUDGETS.json': {'tasks': []},
        CONTROL / 'STARTED.json': {'runs': []},
        CONTROL / 'LAUNCH_HOLD.json': {
            'new_launches_allowed': False, 'admitted_workspaces': [],
            'reason': 'Register and admit an authorized task before launch.'},
        CONTROL / 'PUBLIC_ASSET_CACHE.json': {},
        ROOT / 'control/kaggle19-baseline-20261024/BASELINE_REGISTRY.json': {'competitions': {}},
    }
    created = []
    for path, value in records.items():
        if not path.exists():
            save(path, value)
            created.append(str(path.relative_to(ROOT)))
    return {'created': created, 'existing_records_preserved': True}


def local_check():
    modules = ['rsi_ml.baseline_requests', 'rsi_ml.baseline_sources',
               'rsi_ml.baseline_assets', 'rsi_ml.baseline_learning',
               'rsi_ml.baseline_gpu_control', 'rsi_ml.baseline_3lc']
    for name in modules:
        __import__(name)
    return {
        'root': str(ROOT), 'imports': modules, 'source_tree': True,
        'skill': 'p007.1-candidate / u004-candidate',
        'kaggle_sdk_installed': importlib.util.find_spec('kaggle') is not None,
        'model_key_configured': bool(os.environ.get('RSI_MODEL_API_KEY') or os.environ.get('RSI_KAGGLE_PROVIDER_KEY_FILE')),
        'external_services_tested': False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['init', 'check', 'memory', 'turn', 'native-turn', 'resource-scope',
                                            'evaluate-candidate', 'prepare-startpoint', 'save-candidate',
                                            'publish-shared', 'close-gpu-jobs', 'mid-quota', 'mid-step',
                                            'validate-type-c', 'terminate-tree', 'candidate-gains',
                                            'implementation-snapshot', 'gpu-job-status', *SCRIPTS])
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.operation == 'validate-type-c':
        from rsi_ml.type_c_validator import main as validate_type_c_main
        return validate_type_c_main(args.arguments)
    if args.operation == 'terminate-tree':
        return _handle_terminate_tree(args.arguments)
    if args.operation == 'candidate-gains':
        return _handle_candidate_gains(args.arguments)
    if args.operation == 'implementation-snapshot':
        return _handle_implementation_snapshot(args.arguments)
    if args.operation == 'gpu-job-status':
        return _handle_gpu_job_status(args.arguments)
    if args.operation == 'resources':
        from rsi_ml.resources import main as resources_main
        return resources_main(args.arguments) or 0
    if args.operation == 'mid-quota':
        mq = argparse.ArgumentParser(description='Resolve dynamic Kaggle MID quota for one run')
        mq.add_argument('--competition', required=True)
        mq.add_argument('--settings-json', type=Path, required=True)
        mq.add_argument('--environment-file', type=Path)
        mq.add_argument('--output', type=Path, required=True)
        value = mq.parse_args(args.arguments)
        if value.environment_file and value.environment_file.is_file():
            os.environ.update(json.loads(value.environment_file.read_text()))
        from rsi_ml.mid_publisher import resolve_mid_quota
        result = resolve_mid_quota(value.competition, settings=json.loads(value.settings_json.read_text()))
        save(value.output, result)
        return 0
    if args.operation == 'mid-step':
        ms = argparse.ArgumentParser(description='Synchronize and advance authorized MID submissions once')
        ms.add_argument('--run-dir', type=Path, required=True)
        ms.add_argument('--settings-json', type=Path, required=True)
        ms.add_argument('--workspaces-json', type=Path, required=True)
        ms.add_argument('--environment-file', type=Path)
        ms.add_argument('--quota-json', type=Path)
        ms.add_argument('--deadline-epoch', type=float)
        ms.add_argument('--output', type=Path)
        value = ms.parse_args(args.arguments)
        if value.environment_file and value.environment_file.is_file():
            os.environ.update(json.loads(value.environment_file.read_text()))
        from rsi_ml.mid_publisher import step_once
        quota = json.loads(value.quota_json.read_text()) if value.quota_json and value.quota_json.is_file() else None
        result = step_once(
            value.run_dir,
            json.loads(value.settings_json.read_text()),
            json.loads(value.workspaces_json.read_text()),
            quota=quota,
            deadline_epoch=value.deadline_epoch,
        )
        if value.output:
            save(value.output, result)
        return 0
    if args.operation=='close-gpu-jobs':
        close=argparse.ArgumentParser(description='Stop/reconcile only existing jobs of closed workspaces')
        close.add_argument('--workspace',type=Path,action='append',required=True)
        close.add_argument('--environment-file',type=Path)
        close.add_argument('--output',type=Path,required=True)
        value=close.parse_args(args.arguments)
        if value.environment_file:
            os.environ.update(json.loads(value.environment_file.read_text()))
        from rsi_ml.baseline_gpu_control import close_owned_jobs
        rows=[item for workspace in value.workspace for item in close_owned_jobs(workspace)]
        result={'checked_epoch':time.time(),'jobs':rows,'unknown_jobs':sum(r['status']=='unknown' for r in rows)}
        save(value.output,result)
        return int(result['unknown_jobs']>0)
    if args.operation in ('evaluate-candidate', 'prepare-startpoint', 'save-candidate', 'publish-shared'):
        from rsi_ml.candidate_evaluation import main as evaluate
        return evaluate(args.operation, args.arguments)
    if args.operation == 'resource-scope':
        from rsi_ml.resource_scope import main as resource_scope
        return resource_scope(args.arguments)
    if args.operation == 'native-turn':
        from rsi_ml.native_execution import main as native_turn
        return native_turn(args.arguments)
    if args.operation == 'init':
        print(json.dumps(initialize(), ensure_ascii=False))
        return 0
    if args.operation == 'check' and args.arguments:
        from rsi_ml.preflight import main as preflight
        return preflight(args.arguments)
    if args.operation == 'check':
        print(json.dumps(local_check(), ensure_ascii=False))
        return 0
    if args.operation == 'turn':
        turn = argparse.ArgumentParser(description='Call the original native runtime with an explicit original deadline.')
        turn.add_argument('--workspace', type=Path, required=True)
        turn.add_argument('--evidence', type=Path, required=True)
        turn.add_argument('--prompt-file', type=Path, required=True)
        turn.add_argument('--session', required=True)
        turn.add_argument('--deadline', type=float, required=True)
        turn.add_argument('--resume', action='store_true')
        turn.add_argument('--threads', type=int, default=8)
        turn.add_argument('--memory-gib', type=int, default=32)
        turn.add_argument('--max-turns', type=int, default=64)
        turn.add_argument('--readonly', type=Path, action='append', default=[])
        turn.add_argument('--command-json', type=Path, help='Frozen command argv instead of a model call')
        value = turn.parse_args(args.arguments)
        if value.deadline <= time.time():
            turn.error('The original deadline has expired')
        command = json.loads(value.command_json.read_text()) if value.command_json else None
        if command is not None and (not isinstance(command, list) or not command or not all(isinstance(x, str) for x in command)):
            turn.error('--command-json must contain a nonempty argv array')
        sys.path.insert(0, str(ROOT / 'control/housing-v3-ds41-20261023'))
        from ds41_runtime import run_turn
        result = run_turn(value.workspace, value.evidence, value.prompt_file.read_text(),
                          value.session, value.resume, value.deadline, threads=value.threads,
                          memory_gib=value.memory_gib, max_turns=value.max_turns,
                          readonly_extra=value.readonly, command_override=command)
        print(json.dumps({'exit_code': result['exit_code'], 'seconds': result['seconds'],
                          'evidence': str(value.evidence), 'model_call': command is None}))
        return result['exit_code']
    if args.operation == 'assets':
        assets = argparse.ArgumentParser(description='Download one public asset into an explicit local directory.')
        assets.add_argument('kind', choices=['dataset', 'model', 'kernel_output', 'kernel', 'hf', 'github', 'imagenet'])
        assets.add_argument('ref')
        assets.add_argument('output', type=Path)
        assets.add_argument('result_path', type=Path)
        value = assets.parse_args(args.arguments)
        args.arguments = [value.kind, value.ref, str(value.output), str(value.result_path)]
    if args.operation == 'runtime':
        runtime = argparse.ArgumentParser(description='Prepare an explicitly registered task/model runtime.')
        runtime.add_argument('task')
        runtime.add_argument('model')
        value = runtime.parse_args(args.arguments)
        args.arguments = [value.task, value.model]
    environment = dict(os.environ)
    environment['PYTHONPATH'] = str(ROOT / 'src') + os.pathsep + environment.get('PYTHONPATH', '')
    if args.operation == 'memory':
        command = [sys.executable, '-m', 'rsi_ml.baseline_learning', *args.arguments]
    else:
        command = [sys.executable, str(ROOT / SCRIPTS[args.operation]), *args.arguments]
    return subprocess.run(command, cwd=ROOT, env=environment).returncode


if __name__ == '__main__':
    raise SystemExit(main())
