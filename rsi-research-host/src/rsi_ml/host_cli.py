"""Small entry point for the existing host implementations; no new task loop."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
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
                                            'close-gpu-jobs', 'mid-quota', 'mid-step', *SCRIPTS])
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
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
    if args.operation in ('evaluate-candidate', 'prepare-startpoint', 'save-candidate'):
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
